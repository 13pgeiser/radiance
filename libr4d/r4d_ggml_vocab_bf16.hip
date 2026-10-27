// r4d_ggml_vocab_bf16.hip - llama.cpp's Q8_0, Q4_K and Q6_K vocabulary tables over the stored rows
// of r4d_ggml_rows.h, gfx1201. The planes are read as the core's affine decode reads them:
//
//   Q8_0   v = code * d
//   Q4_K   v = ((code * sc) * d) - (m * dmin)
//   Q6_K   v = (code * sc) * d
//
// Every product has at most 24 significant bits (a 4-8 bit code, a 6 or 8 bit scale, an f16), so
// all but the subtraction are exact in f32.
//
// The gather (embed_lookup, the row embed_lookup_ggml_bf16) writes x = bf16(v), libref's gather to
// the bit -- kbench holds embed_lookup to a tolerance of 0.0. With `mult` != 1 the gathered bf16 is
// scaled and rounded once more, bf16(bf16(v) * mult), as the plain table's row does. One block a
// token, eight values a thread: eight is within one scale group at every form (16 at Q6_K) and a
// whole number of bytes of every plane's bit stream, so a thread's codes are one 32-bit load (Q4_K,
// Q8_0 twice) or six bytes (Q6_K) and its scale one value of each plane.
//
// The head (logits_gemm, the row logits_gemm_ggml) reads the gather's rows, so an embedding tied to
// its head is one stored table. One wave a vocabulary row: lane l decodes values 8l .. 8l+7 of
// every 256 of K as the gather does, once a pass, and multiplies them into up to eight bf16
// activation rows, f32 throughout; the lanes' partials meet in the wave's butterfly and leave as
// f32 logits. M is taken eight rows a pass, so the row has no band, and a row's logits are the same
// bits whatever M and the rows beside it. SIMT and not the f16 WMMA of gemm_nt_q: bf16 widens to
// f32 exactly, so no activation has to fit f16, and any n_vocab is served. The sums run in another
// order than libref's, so the head is held to logits_gemm's tolerance, not to the bit. Untuned: one
// correct variant, as the bf16 head's (r4d_model_bf16.hip).
//
// Each row has a chained form (r4d_chain.h), which a launch at decode heights takes where the row
// resolved with `chain`.
//
// Written for tests/r4d_emu: f16 through r4d_ggml.h's bit casts rather than hip_fp16.h, and
// launches through R4D_EMIT.
#include "r4d.h"
#include "r4d_chain.h"
#include "r4d_common.h"
#include "r4d_emit.h"
#include "r4d_launch.h"
#include "r4d_ggml.h"
#include "r4d_ggml_rows.h"
#include <cstdint>

namespace rows = r4d_ggml_rows;

#define R4D_GV_THREADS 256
#define R4D_GV_VALUES  8                                   // values a thread decodes
#define R4D_GV_WAVE    32
#define R4D_GV_WAVES   (R4D_GV_THREADS / R4D_GV_WAVE)      // the head's vocabulary rows a block
#define R4D_GV_ROWS    8                                   // the head's activation rows a pass
#define R4D_GV_SPAN    (R4D_GV_WAVE * R4D_GV_VALUES)       // K a wave of the head decodes a step

// The f16 at element i of segment s of a stored row.
template <int F>
__device__ __forceinline__ float gv_f16(const uint8_t* row, int K, int s, int i) {
  return ggml_h2f(ldg_u16((const uint16_t*)(row + rows::seg_off(F, s, K)) + i));
}

// Group j of superblock sb in a u6 segment: a superblock's eight u6 are the six bytes
// [6 sb, 6 sb + 6) of the plane's row.
template <int F>
__device__ __forceinline__ float gv_u6(const uint8_t* row, int K, int s, int sb, int j) {
  const uint16_t* w = (const uint16_t*)(row + rows::seg_off(F, s, K)) + 3 * sb;
  return (float)ggml_u6(ldg_u16(w) | (ldg_u16(w + 1) << 16), ldg_u16(w + 2), j);
}

// Eight consecutive values of a stored row, from k (a multiple of eight), in f32.
template <int F> struct GgRow;

template <> struct GgRow<r4d_ggml::Q8_0> {
  static __device__ __forceinline__ void decode8(const uint8_t* row, int K, int k, float* v) {
    const uint32_t* c = (const uint32_t*)(row + k);
    const float d = gv_f16<r4d_ggml::Q8_0>(row, K, 1, k / 32);
#pragma unroll
    for (int e = 0; e < 8; ++e) v[e] = (float)(int8_t)(c[e / 4] >> (8 * (e % 4))) * d;
  }
};

template <> struct GgRow<r4d_ggml::Q4_K> {
  static __device__ __forceinline__ void decode8(const uint8_t* row, int K, int k, float* v) {
    const int sb = k / 256, j = k % 256 / 32;
    const uint32_t c = *(const uint32_t*)(row + k / 2);
    const float s = gv_u6<r4d_ggml::Q4_K>(row, K, 1, sb, j);
    const float d = gv_f16<r4d_ggml::Q4_K>(row, K, 2, sb);
    const float o = gv_u6<r4d_ggml::Q4_K>(row, K, 3, sb, j) * gv_f16<r4d_ggml::Q4_K>(row, K, 4, sb);
#pragma unroll
    for (int e = 0; e < 8; ++e) v[e] = (float)((c >> (4 * e)) & 15u) * s * d - o;
  }
};

template <> struct GgRow<r4d_ggml::Q6_K> {
  static __device__ __forceinline__ void decode8(const uint8_t* row, int K, int k, float* v) {
    // eight 6-bit codes are the six bytes [3k/4, 3k/4 + 6), lowest bits first
    const uint16_t* c = (const uint16_t*)(row + 3 * k / 4);
    const uint64_t bits = (uint64_t)ldg_u16(c) | ((uint64_t)ldg_u16(c + 1) << 16) |
                          ((uint64_t)ldg_u16(c + 2) << 32);
    const float s = (float)(int8_t)row[rows::seg_off(r4d_ggml::Q6_K, 1, K) + k / 16];
    const float d = gv_f16<r4d_ggml::Q6_K>(row, K, 2, k / 256);
#pragma unroll
    for (int e = 0; e < 8; ++e)
      v[e] = (float)((int)(((bits >> (6 * e)) & 63u) ^ 32u) - 32) * s * d;
  }
};

// ================================================================================ the gather

// bf16(v), and for a `mult` other than one the gathered bf16 scaled and rounded again: libref
// multiplies the bf16 it read, in f32, and stores the product narrowed.
__device__ __forceinline__ uint16_t gv_narrow(float v, float mult) {
  uint32_t b = bf16_hi_rne_nan(v) >> 16;
  if (mult != 1.0f) b = bf16_hi_rne_nan(bf16_to_f32((uint16_t)b) * mult) >> 16;
  return (uint16_t)b;
}

// The body; the kernel and its chained form wrap it (a zero row's block returns early).
template <int F>
__device__ __forceinline__ void gv_embed_body(
    const int32_t* __restrict__ tok, const uint8_t* __restrict__ table, uint16_t* __restrict__ x,
    uint32_t n_embd, int32_t n_vocab, int32_t vocab_off, uint32_t x_ld, float mult) {
  const uint32_t m = blockIdx.x;
  const int32_t id = tok[m] - vocab_off;
  uint16_t* __restrict__ dst = x + (size_t)m * x_ld;
  if (id < 0 || id >= n_vocab) {
    for (uint32_t i = threadIdx.x; i < n_embd; i += R4D_GV_THREADS) dst[i] = 0;
    return;
  }
  const uint8_t* row = table + (size_t)id * (size_t)rows::row_bytes(F, n_embd);
  for (uint32_t k = threadIdx.x * R4D_GV_VALUES; k < n_embd; k += R4D_GV_THREADS * R4D_GV_VALUES) {
    float v[R4D_GV_VALUES];
    GgRow<F>::decode8(row, (int)n_embd, (int)k, v);
#pragma unroll
    for (int e = 0; e < R4D_GV_VALUES; ++e) dst[k + e] = gv_narrow(v[e], mult);
  }
}

#define R4D_GV_EMBED_PARAMS                                                                     \
  const int32_t* __restrict__ tok, const uint8_t* __restrict__ table, uint16_t* __restrict__ x, \
      uint32_t n_embd, int32_t n_vocab, int32_t vocab_off, uint32_t x_ld, float mult
template <int F>
__global__ __launch_bounds__(R4D_GV_THREADS) void r4d_ggml_vocab_embed_kernel(R4D_GV_EMBED_PARAMS) {
  gv_embed_body<F>(tok, table, x, n_embd, n_vocab, vocab_off, x_ld, mult);
}
template <int F>
__global__ __launch_bounds__(R4D_GV_THREADS) void r4dchain_ggml_vocab_embed(R4D_GV_EMBED_PARAMS) {
  r4d_chain_wait();
  gv_embed_body<F>(tok, table, x, n_embd, n_vocab, vocab_off, x_ld, mult);
  r4d_chain_done();
}
#undef R4D_GV_EMBED_PARAMS

// The plugin entry and r4d.h's entry share this body; only the plugin entry chains.
static int gv_embed_emit(long tok, long table, long x, int M, int n_embd, int n_vocab,
                         int vocab_off, int x_ld, float mult, int form, RadStream st, bool chain) {
  if (!tok || !table || !x) return RAD_E_INVAL;
  if (form < 0 || form >= r4d_ggml::kNumForms) return RAD_E_DTYPE;
  if (M <= 0 || n_vocab <= 0 || vocab_off < 0 || n_embd <= 0 || n_embd % rows::block(form))
    return RAD_E_SHAPE;
  if (!x_ld) x_ld = n_embd;
  if (x_ld < n_embd) return RAD_E_SHAPE;
  const int32_t* Tp = (const int32_t*)(uintptr_t)tok;
  const uint8_t* Wp = (const uint8_t*)(uintptr_t)table;
  uint16_t* Xp = (uint16_t*)(uintptr_t)x;
  const dim3 grid((unsigned)M), block(R4D_GV_THREADS);
#define GV_EMBED(F)                                                                              \
  (chain ? R4D_EMIT(st, r4dchain_ggml_vocab_embed<F>, grid, block, 0, Tp, Wp, Xp,                \
                    (uint32_t)n_embd, n_vocab, vocab_off, (uint32_t)x_ld, mult)                  \
         : R4D_EMIT(st, r4d_ggml_vocab_embed_kernel<F>, grid, block, 0, Tp, Wp, Xp,              \
                    (uint32_t)n_embd, n_vocab, vocab_off, (uint32_t)x_ld, mult))
  switch (form) {
    case r4d_ggml::Q8_0: return GV_EMBED(r4d_ggml::Q8_0);
    case r4d_ggml::Q4_K: return GV_EMBED(r4d_ggml::Q4_K);
    case r4d_ggml::Q6_K: return GV_EMBED(r4d_ggml::Q6_K);
    default:             return RAD_E_DTYPE;
  }
#undef GV_EMBED
}

extern "C" int r4d_embed_lookup_ggml_bf16(long tok, long table, long x, int M, int n_embd,
                                          int n_vocab, int vocab_off, int x_ld, float mult,
                                          int form, long stream) {
  return gv_embed_emit(tok, table, x, M, n_embd, n_vocab, vocab_off, x_ld, mult, form,
                       (RadStream)(uintptr_t)stream, false);
}

// ================================================================================ the head

// The body; the kernel and its chained form wrap it (a wave past n_vocab returns early).
template <int F>
__device__ __forceinline__ void gv_logits_body(
    const uint16_t* __restrict__ x, const uint8_t* __restrict__ head, float* __restrict__ y,
    uint32_t M, uint32_t n_embd, uint32_t n_vocab, uint32_t x_ld, uint32_t y_ld) {
  const uint32_t lane = threadIdx.x % R4D_GV_WAVE;
  const uint32_t j = blockIdx.x * R4D_GV_WAVES + threadIdx.x / R4D_GV_WAVE;
  if (j >= n_vocab) return;
  const uint8_t* row = head + (size_t)j * (size_t)rows::row_bytes(F, n_embd);
  for (uint32_t r0 = 0; r0 < M; r0 += R4D_GV_ROWS) {
    const uint32_t nr = M - r0 < R4D_GV_ROWS ? M - r0 : R4D_GV_ROWS;
    const uint16_t* xr = x + (size_t)r0 * x_ld;
    float acc[R4D_GV_ROWS];
#pragma unroll
    for (uint32_t i = 0; i < R4D_GV_ROWS; ++i) acc[i] = 0.0f;
    for (uint32_t k = lane * R4D_GV_VALUES; k < n_embd; k += R4D_GV_SPAN) {
      float v[R4D_GV_VALUES];
      GgRow<F>::decode8(row, (int)n_embd, (int)k, v);
#pragma unroll
      for (uint32_t i = 0; i < R4D_GV_ROWS; ++i) {
        if (i >= nr) break;
        const uint16_t* xi = xr + (size_t)i * x_ld + k;
        float s = 0.0f;
#pragma unroll
        for (int e = 0; e < R4D_GV_VALUES; ++e) s += bf16w_lo(ldg_u16(xi + e)) * v[e];
        acc[i] += s;
      }
    }
    // Lane i keeps row i's sum, so a pass stores once a lane.
    float out = 0.0f;
#pragma unroll
    for (uint32_t i = 0; i < R4D_GV_ROWS; ++i) {
      if (i >= nr) break;
      const float t = r4d_wave_sum(acc[i]);
      if (lane == i) out = t;
    }
    if (lane < nr) y[(size_t)(r0 + lane) * y_ld + j] = out;
  }
}

#define R4D_GV_LOGITS_PARAMS                                                                    \
  const uint16_t* __restrict__ x, const uint8_t* __restrict__ head, float* __restrict__ y,      \
      uint32_t M, uint32_t n_embd, uint32_t n_vocab, uint32_t x_ld, uint32_t y_ld
template <int F>
__global__ __launch_bounds__(R4D_GV_THREADS) void r4d_ggml_vocab_logits_kernel(
    R4D_GV_LOGITS_PARAMS) {
  gv_logits_body<F>(x, head, y, M, n_embd, n_vocab, x_ld, y_ld);
}
template <int F>
__global__ __launch_bounds__(R4D_GV_THREADS) void r4dchain_ggml_vocab_logits(R4D_GV_LOGITS_PARAMS) {
  r4d_chain_wait();
  gv_logits_body<F>(x, head, y, M, n_embd, n_vocab, x_ld, y_ld);
  r4d_chain_done();
}
#undef R4D_GV_LOGITS_PARAMS

static int gv_logits_emit(long x, long head, long y, int M, int n_embd, int n_vocab, int x_ld,
                          int y_ld, int form, RadStream st, bool chain) {
  if (!x || !head || !y) return RAD_E_INVAL;
  if (form < 0 || form >= r4d_ggml::kNumForms) return RAD_E_DTYPE;
  if (M <= 0 || n_vocab <= 0 || n_embd <= 0 || n_embd % rows::block(form)) return RAD_E_SHAPE;
  if (!x_ld) x_ld = n_embd;
  if (!y_ld) y_ld = n_vocab;
  if (x_ld < n_embd || y_ld < n_vocab) return RAD_E_SHAPE;
  const uint16_t* Xp = (const uint16_t*)(uintptr_t)x;
  const uint8_t* Wp = (const uint8_t*)(uintptr_t)head;
  float* Yp = (float*)(uintptr_t)y;
  const dim3 grid((unsigned)((n_vocab + R4D_GV_WAVES - 1) / R4D_GV_WAVES)), block(R4D_GV_THREADS);
#define GV_LOGITS(F)                                                                             \
  (chain ? R4D_EMIT(st, r4dchain_ggml_vocab_logits<F>, grid, block, 0, Xp, Wp, Yp, (uint32_t)M,  \
                    (uint32_t)n_embd, (uint32_t)n_vocab, (uint32_t)x_ld, (uint32_t)y_ld)         \
         : R4D_EMIT(st, r4d_ggml_vocab_logits_kernel<F>, grid, block, 0, Xp, Wp, Yp,             \
                    (uint32_t)M, (uint32_t)n_embd, (uint32_t)n_vocab, (uint32_t)x_ld,            \
                    (uint32_t)y_ld))
  switch (form) {
    case r4d_ggml::Q8_0: return GV_LOGITS(r4d_ggml::Q8_0);
    case r4d_ggml::Q4_K: return GV_LOGITS(r4d_ggml::Q4_K);
    case r4d_ggml::Q6_K: return GV_LOGITS(r4d_ggml::Q6_K);
    default:             return RAD_E_DTYPE;
  }
#undef GV_LOGITS
}

extern "C" int r4d_logits_gemm_ggml(long x, long head, long y, int M, int n_embd, int n_vocab,
                                    int x_ld, int y_ld, int form, long stream) {
  return gv_logits_emit(x, head, y, M, n_embd, n_vocab, x_ld, y_ld, form,
                        (RadStream)(uintptr_t)stream, false);
}

// ============================================================== the plugin ABI entry points
//
// The table's form is its dtype, which the layout hook sets (r4d_layout.cpp, ggml).

// embed_lookup's operands [tokens, wte, x]. The row count is the output's, never the `M`
// parameter, which holds the band's upper bound.
enum { GV_TOK = 0, GV_WTE, GV_X };

extern "C" int r4d_rad_embed_lookup_ggml(const RadArgs* a, RadStream s) {
  const RadTensor* tok = r4d_opt(a, GV_TOK);
  const RadTensor* wte = r4d_opt(a, GV_WTE);
  const RadTensor* x   = r4d_opt(a, GV_X);
  if (!tok || !wte || !x) return R4D_NO(RAD_E_INVAL);
  const int form = rows::form_of(wte->dtype);
  if (form < 0 || (tok->dtype != RAD_I32 && tok->dtype != RAD_U32) || x->dtype != RAD_BF16)
    return R4D_NO(RAD_E_DTYPE);
  if (!r4d_contig(tok) || !r4d_contig(wte)) return R4D_NO(RAD_E_STRIDE);
  /* A row starts on a multiple of 16 from the table's base. */
  if (!r4d_aligned(wte->data, 16)) return R4D_NO(RAD_E_ALIGN);

  const long long n_embd = r4d_geti_or(a, "n_embd", r4d_dim(wte, (int)wte->rank - 1));
  const long long n_vocab = r4d_geti_or(a, "n_vocab", r4d_dim(wte, (int)wte->rank - 2));
  const long long voff = r4d_geti_or(a, "vocab_offset", 0);
  if (n_embd <= 0 || n_vocab <= 0 || voff < 0 || n_embd % rows::block(form))
    return R4D_NO(RAD_E_SHAPE);
  if (r4d_numel(wte) < n_vocab * n_embd) return R4D_NO(RAD_E_SHAPE);

  long long M = 0;
  const long long x_ld = r4d_rows_pitch(x, n_embd, &M);
  if (x_ld < 0) return R4D_NO(RAD_E_STRIDE);
  if (M <= 0 || r4d_numel(tok) < M) return R4D_NO(RAD_E_SHAPE);

  /* The chained form at decode heights, where the row resolved with `chain`. */
  const bool ch = r4d_geti_or(a, "chain", 0) != 0 && M <= 64;
  const int rc = gv_embed_emit(r4d_addr(tok), r4d_addr(wte), r4d_addr(x), (int)M, (int)n_embd,
                               (int)n_vocab, (int)voff, (int)x_ld,
                               (float)r4d_getf(a, "mult", 1.0), form, s, ch);
  return rc == RAD_OK ? RAD_OK : R4D_NO(rc);
}

// logits_gemm's operands [x, lm_head, logits]. The rows are the activation's; `M` holds the
// band's upper bound.
enum { GL_X = 0, GL_W, GL_Y };

extern "C" int r4d_rad_logits_gemm_ggml(const RadArgs* a, RadStream s) {
  const RadTensor* x = r4d_opt(a, GL_X);
  const RadTensor* w = r4d_opt(a, GL_W);
  const RadTensor* y = r4d_opt(a, GL_Y);
  if (!x || !w || !y) return R4D_NO(RAD_E_INVAL);
  const int form = rows::form_of(w->dtype);
  if (form < 0 || x->dtype != RAD_BF16 || y->dtype != RAD_F32) return R4D_NO(RAD_E_DTYPE);
  if (!r4d_contig(w)) return R4D_NO(RAD_E_STRIDE);
  if (!r4d_aligned(w->data, 16)) return R4D_NO(RAD_E_ALIGN);

  const long long n_vocab = r4d_geti_or(a, "n_vocab", r4d_dim(w, 0));
  const long long n_embd = r4d_geti_or(a, "n_embd", r4d_dim(w, 1));
  if (n_vocab <= 0 || n_embd <= 0 || n_embd % rows::block(form)) return R4D_NO(RAD_E_SHAPE);
  /* The declared shape: core/runtime/ctx.cpp builds a weight's tensor from it, [n_vocab][n_embd],
   * while the stored rows are r4d_ggml_rows.h's, which the layout hook's tag vouches for. */
  if (w->rank != 2 || w->shape[0] != n_vocab || w->shape[1] != n_embd)
    return R4D_NO(RAD_E_SHAPE);

  long long M = 0, My = 0;
  const long long x_ld = r4d_rows_pitch(x, n_embd, &M);
  const long long y_ld = r4d_rows_pitch(y, n_vocab, &My);
  if (x_ld < 0 || y_ld < 0) return R4D_NO(RAD_E_STRIDE);
  if (M <= 0 || My < M) return R4D_NO(RAD_E_SHAPE);

  /* The chained form at decode heights, where the row resolved with `chain`. */
  const bool ch = r4d_geti_or(a, "chain", 0) != 0 && M <= 64;
  const int rc = gv_logits_emit(r4d_addr(x), r4d_addr(w), r4d_addr(y), (int)M, (int)n_embd,
                                (int)n_vocab, (int)x_ld, (int)y_ld, form, s, ch);
  return rc == RAD_OK ? RAD_OK : R4D_NO(rc);
}
