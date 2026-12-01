/* r3d_dflash_markov_bf16.hip -- DSpark's full-vocabulary greedy Markov walk on gfx1100.
 *
 * Ported from libhalo/halo_dflash_markov_bf16.hip (itself libr4d's, renamed): the device math is
 * unchanged and the launcher's geometry checks are libhalo's. The libhalo->libr3d port replaces
 * the halo_ argument helpers with libr3d's (r3d_opt/r3d_contig/r3d_numel/r3d_row_pitch/
 * r3d_geti_or/R3D_NO/R3DH_RAW), wave_sum with r3d_common.h's wave_sum (the same butterflies,
 * in the same order) and the launch with R3D_KLAUNCH.
 *
 * The op: add the learned bigram bias to every draft-head logit at each of `steps` positions and
 * take the vocabulary-wide greedy argmax (lower id breaks a tie); the pick becomes the next
 * position's predecessor. Unlike dflash_select's candidate lattice walk this touches the whole
 * vocabulary, so each 64-id tile writes its exact local winner (tile_scores / tile_tokens) and a
 * second kernel reduces the tile winners before the next dependent position starts.
 *
 * Two entry points: bf16 base logits (`dflash_markov_greedy`) and f32 (`_f32`); the codebooks are
 * bf16 in both. */
#include <hip/hip_runtime.h>
#include <climits>
#include "r3d_args.h"
#include "r3dh_gdn_args.h"
#include "r3d_launch.h"
#include "r3d_dflash_conv_body.h"  // r3d_bf2f, r3d_u16
#include "r3d_common.h"            // wave_sum

namespace {
constexpr int kThreads = 256;
constexpr int kMkWave = 32;
constexpr int kWarps = kThreads / kMkWave;
constexpr int kCandidatesPerTile = 64;
constexpr int kCandidatesPerWarp = kCandidatesPerTile / kWarps;
constexpr int kMaxRank = 512;

// The device computes element offsets in signed long; reject a row span that would overflow.
bool rows_fit(long long rows, long long pitch, long long width, int element_bytes) {
  const long long limit = LLONG_MAX / element_bytes;
  return rows > 0 && width > 0 && width <= limit && pitch >= width &&
         (rows == 1 || pitch <= (limit - (width - 1)) / (rows - 1));
}

// One CTA scans 64 vocabulary rows, eight at a time (one warp per row). The rank reduction is
// parallel across the warp and codebook loads remain contiguous. Each CTA writes its exact local
// argmax; a second kernel reduces those tile winners before the next dependent position starts.
template<typename Logit>
__device__ float load_logit(Logit x);
template<> __device__ float load_logit<r3d_u16>(r3d_u16 x) { return r3d_bf2f(x); }
template<> __device__ float load_logit<float>(float x) { return x; }

template<typename Logit>
__global__ __launch_bounds__(kThreads) void markov_score_tiles(
    const Logit* __restrict__ logits, long logits_pitch,
    const int* __restrict__ anchor, long anchor_stride,
    const r3d_u16* __restrict__ pred, const r3d_u16* __restrict__ succ,
    float* __restrict__ tile_scores, long scores_pitch,
    int* __restrict__ tile_tokens, long tokens_pitch,
    const int* __restrict__ out, long out_pitch,
    int step, int steps, int rank, int vocab, int n_tiles) {
  const int seq = blockIdx.y;
  const int tile = blockIdx.x;
  const int tid = threadIdx.x;
  const int lane = tid & (kMkWave - 1);
  const int warp = tid / kMkWave;
  const int prev = step == 0 ? anchor[(long)seq * anchor_stride]
                             : out[(long)seq * out_pitch + step - 1];
  const bool prev_ok = prev >= 0 && prev < vocab;

  __shared__ float s_pred[kMaxRank];
  __shared__ float s_best[kWarps];
  __shared__ int s_token[kWarps];
  for (int r = tid; r < rank; r += kThreads)
    s_pred[r] = prev_ok ? r3d_bf2f(pred[(long)prev * rank + r]) : 0.0f;
  __syncthreads();

  float warp_best = -INFINITY;
  int warp_token = tile * kCandidatesPerTile + warp;
#pragma unroll
  for (int j = 0; j < kCandidatesPerWarp; ++j) {
    const int token = tile * kCandidatesPerTile + warp + j * kWarps;
    if (token < vocab) {
      float dot = 0.0f;
#pragma unroll 8
      for (int r = lane; r < rank; r += kMkWave)
        dot += s_pred[r] * r3d_bf2f(succ[(long)token * rank + r]);
      dot = wave_sum(dot);
      if (lane == 0) {
        const float score = load_logit(logits[(long)seq * steps * logits_pitch +
                                              (long)step * logits_pitch + token]) + dot;
        if (score > warp_best || (score == warp_best && token < warp_token)) {
          warp_best = score;
          warp_token = token;
        }
      }
    }
  }
  if (lane == 0) {
    s_best[warp] = warp_best;
    s_token[warp] = warp_token;
  }
  __syncthreads();
  if (tid == 0) {
    float best = -INFINITY;
    int best_token = tile * kCandidatesPerTile;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      const float score = s_best[w];
      const int token = s_token[w];
      if (score > best || (score == best && token < best_token)) {
        best = score;
        best_token = token;
      }
    }
    tile_scores[(long)seq * scores_pitch + tile] = best;
    tile_tokens[(long)seq * tokens_pitch + tile] = best_token;
  }
}

__global__ __launch_bounds__(kThreads) void markov_reduce_tiles(
    const float* __restrict__ tile_scores, long scores_pitch,
    const int* __restrict__ tile_tokens, long tokens_pitch,
    int* __restrict__ out, long out_pitch, int step, int n_tiles) {
  const int seq = blockIdx.x;
  const int tid = threadIdx.x;
  __shared__ float s_best[kThreads];
  __shared__ int s_token[kThreads];

  float best = -INFINITY;
  int best_token = INT_MAX;
  for (int tile = tid; tile < n_tiles; tile += kThreads) {
    const float score = tile_scores[(long)seq * scores_pitch + tile];
    const int token = tile_tokens[(long)seq * tokens_pitch + tile];
    if (score > best || (score == best && token < best_token)) {
      best = score;
      best_token = token;
    }
  }
  s_best[tid] = best;
  s_token[tid] = best_token;
  __syncthreads();
  for (int stride = kThreads / 2; stride > 0; stride >>= 1) {
    if (tid < stride) {
      const float score = s_best[tid + stride];
      const int token = s_token[tid + stride];
      if (score > s_best[tid] || (score == s_best[tid] && token < s_token[tid])) {
        s_best[tid] = score;
        s_token[tid] = token;
      }
    }
    __syncthreads();
  }
  if (tid == 0) out[(long)seq * out_pitch + step] = s_token[0];
}

template<typename Logit>
int markov_emit(const Logit* logits, long logits_pitch, const int* anchor, long anchor_stride,
                const r3d_u16* pred, const r3d_u16* succ, float* tile_scores, long scores_pitch,
                int* tile_tokens, long tokens_pitch, int* out, long out_pitch,
                int sequences, int steps, int rank, int vocab,
                int n_tiles, RadStream stream) {
  for (int step = 0; step < steps; ++step) {
    R3D_KLAUNCH(R3D_KNAME((markov_score_tiles<Logit>)), dim3(n_tiles, sequences), dim3(kThreads),
                (hipStream_t)stream, logits, logits_pitch, anchor, anchor_stride, pred, succ,
                tile_scores, scores_pitch, tile_tokens, tokens_pitch, out, out_pitch, step, steps,
                rank, vocab, n_tiles);
    R3D_KLAUNCH(markov_reduce_tiles, dim3(sequences), dim3(kThreads), (hipStream_t)stream,
                tile_scores, scores_pitch, tile_tokens, tokens_pitch, out, out_pitch, step,
                n_tiles);
  }
  return (int)hipGetLastError();
}

}  // namespace
template<typename Logit>
static int markov_launch(const RadArgs* a, RadStream stream, uint32_t logits_dtype) {
  constexpr int LOGITS = 0, ANCHOR = 1, PRED = 2, SUCC = 3;
  constexpr int TILE_SCORE = 4, TILE_TOKEN = 5, OUT = 6;
  const RadTensor* logits = r3d_opt(a, LOGITS);
  const RadTensor* anchor = r3d_opt(a, ANCHOR);
  const RadTensor* pred = r3d_opt(a, PRED);
  const RadTensor* succ = r3d_opt(a, SUCC);
  const RadTensor* scores = r3d_opt(a, TILE_SCORE);
  const RadTensor* tokens = r3d_opt(a, TILE_TOKEN);
  const RadTensor* out = r3d_opt(a, OUT);
  if (!logits || !anchor || !pred || !succ || !scores || !tokens || !out)
    return R3D_NO(RAD_E_INVAL);

  const long long steps = r3d_geti_or(a, "steps", 0);
  const long long rank = r3d_geti_or(a, "rank", 0);
  const long long vocab = r3d_geti_or(a, "n_vocab", 0);
  const long long anchor_stride = r3d_geti_or(a, "anchor_stride", 1);
  if (steps <= 0 || steps > INT_MAX || rank < kMkWave || rank > kMaxRank || rank % kMkWave ||
      vocab <= 0 || vocab > INT_MAX - kCandidatesPerTile || anchor_stride <= 0)
    return R3D_NO(RAD_E_INVAL);

  if (out->dtype != RAD_I32 || out->rank != 2 || out->shape[1] < steps)
    return R3D_NO(RAD_E_SHAPE);
  const long long sequences = out->shape[0];
  const long long out_pitch = r3d_row_pitch(out);
  const long long logits_pitch = r3d_row_pitch(logits);
  // blockIdx.y is limited to 65535, and all kernel loop indices are int.
  if (sequences <= 0 || sequences > 65535 || sequences > LLONG_MAX / steps ||
      (sequences - 1) > (LLONG_MAX - 1) / anchor_stride ||
      !rows_fit(sequences, out_pitch, steps, sizeof(int)) || logits->dtype != logits_dtype ||
      logits->rank != 2 || logits->shape[0] < sequences * steps || logits->shape[1] < vocab ||
      !rows_fit(sequences * steps, logits_pitch, vocab, sizeof(Logit)))
    return R3D_NO(RAD_E_SHAPE);

  if (anchor->dtype != RAD_I32 || !r3d_contig(anchor) ||
      r3d_numel(anchor) < (sequences - 1) * anchor_stride + 1)
    return R3D_NO(RAD_E_SHAPE);
  if (pred->dtype != RAD_BF16 || succ->dtype != RAD_BF16 || !r3d_contig(pred) ||
      !r3d_contig(succ) || r3d_numel(pred) < vocab * rank || r3d_numel(succ) < vocab * rank)
    return R3D_NO(RAD_E_SHAPE);

  const long long n_tiles = (vocab + kCandidatesPerTile - 1) / kCandidatesPerTile;
  if (scores->dtype != RAD_F32 || tokens->dtype != RAD_I32 || scores->rank != 2 ||
      tokens->rank != 2 || scores->shape[0] < sequences || tokens->shape[0] < sequences ||
      scores->shape[1] < n_tiles || tokens->shape[1] < n_tiles ||
      !rows_fit(sequences, r3d_row_pitch(scores), n_tiles, sizeof(float)) ||
      !rows_fit(sequences, r3d_row_pitch(tokens), n_tiles, sizeof(int)))
    return R3D_NO(RAD_E_SHAPE);

  return R3DH_RAW(markov_emit((const Logit*)logits->data, (long)logits_pitch,
                             (const int*)anchor->data, (long)anchor_stride,
                             (const r3d_u16*)pred->data, (const r3d_u16*)succ->data,
                             (float*)scores->data, (long)r3d_row_pitch(scores),
                             (int*)tokens->data, (long)r3d_row_pitch(tokens), (int*)out->data,
                             (long)out_pitch, (int)sequences, (int)steps, (int)rank,
                             (int)vocab, (int)n_tiles, stream));
}

extern "C" int r3d_rad_dflash_markov_greedy(const RadArgs* a, RadStream stream) {
  return markov_launch<r3d_u16>(a, stream, RAD_BF16);
}

extern "C" int r3d_rad_dflash_markov_greedy_f32(const RadArgs* a, RadStream stream) {
  return markov_launch<float>(a, stream, RAD_F32);
}
