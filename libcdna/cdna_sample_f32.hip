/* cdna_sample_f32.hip -- sampler stages on AMD CDNA (gfx908, Instinct MI100, Wave64).
 *
 * Implements the exact contract of libref/ref_sample.cpp (operands, RadSampleParams, and
 * tie-break rules).
 */

#include <hip/hip_runtime.h>
#include <math.h>
#include <stdint.h>

#include "cdna_plugin.h"
#include "cdna_common.h"
#include "cdna_args.h"
#include "cdna_launch.h"
#include "rad_sample.h"
#include "cdna_topk.h"

namespace {

enum : int {
    kBlock = 256,
    kWaves = kBlock / kWave,   /* 4 waves of 64 */
    kMaxK  = 1024
};

struct Pair {
    float   v;
    int32_t i;
};

__device__ __forceinline__ bool pair_better(Pair a, Pair b)
{
    if (a.i < 0) return false;
    if (b.i < 0) return true;
    if (a.v > b.v) return true;
    if (a.v < b.v) return false;
    return a.i < b.i;
}

__device__ __forceinline__ Pair wave_argmax(Pair p)
{
#pragma unroll
    for (int mask = 32; mask >= 1; mask >>= 1) {
        Pair o;
        o.v = __uint_as_float(__builtin_amdgcn_ds_bpermute(
            (int)(((threadIdx.x & 63u) ^ (uint32_t)mask) << 2), (int)__float_as_uint(p.v)));
        o.i = __builtin_amdgcn_ds_bpermute(
            (int)(((threadIdx.x & 63u) ^ (uint32_t)mask) << 2), p.i);
        if (pair_better(o, p)) p = o;
    }
    return p;
}

__device__ __forceinline__ float uniform01_dev(uint64_t seed, int32_t pos)
{
    uint64_t z = seed * 0x9e3779b97f4a7c15ULL + (uint64_t)pos;
    z += 0x9e3779b97f4a7c15ULL;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    z = z ^ (z >> 31);
    return (float)(uint32_t)(z >> 40) * (1.0f / 16777216.0f);
}

/* ---- sample_temp: logits [M, n_vocab] INOUT, params [M] ------------------------------------ */
__global__ void __launch_bounds__(kBlock)
sample_temp_kernel(float* __restrict__ logits, const RadSampleParams* __restrict__ params,
                   int n_vocab, long long l_ld)
{
    const int m = (int)blockIdx.y;
    const float t = params[m].temp;
    if (!(t > 0.0f) || t == 1.0f) return;
    const float inv = 1.0f / t;
    const int c = (int)blockIdx.x * kBlock + (int)threadIdx.x;
    if (c < n_vocab)
        logits[(long long)m * l_ld + c] *= inv;
}

/* ---- sample_mask: logits [M, n_vocab] INOUT, params [M], bitmask [mask_rows, words] -------- */
__global__ void __launch_bounds__(kBlock)
sample_mask_kernel(float* __restrict__ logits, const RadSampleParams* __restrict__ params,
                   const uint32_t* __restrict__ bitmask, int n_vocab, int mask_rows,
                   long long l_ld, long long bm_ld)
{
    const int m = (int)blockIdx.y;
    const RadSampleParams sp = params[m];
    if (!(sp.flags & RAD_SP_MASK)) return;
    const int row = sp.mask_row;
    if (row < 0 || row >= mask_rows) return;
    const int c = (int)blockIdx.x * kBlock + (int)threadIdx.x;
    if (c >= n_vocab) return;

    const uint32_t word = bitmask[(long long)row * bm_ld + (c >> 5)];
    if (!((word >> (c & 31)) & 1u))
        logits[(long long)m * l_ld + c] = -INFINITY;
}

/* ---- sample_argmax: logits [M, n_vocab], params [M], token [M] ----------------------------- */
/* One 1024-thread block a row, 16-byte loads four in flight (cdna_topk::for_each_f32). A thread
 * sees its indices out of order, so it keeps the lower index on a tie explicitly. */
__global__ void __launch_bounds__(1024)
sample_argmax_kernel(const float* __restrict__ logits, int32_t* __restrict__ token,
                     int n_vocab, long long l_ld)
{
    __shared__ Pair smem[1024 / kWave];
    const int m = (int)blockIdx.x;
    const float* row = logits + (long long)m * l_ld;
    const bool vec = ((n_vocab & 3) == 0) && ((l_ld & 3) == 0) && ((((uintptr_t)row) & 15) == 0);

    Pair best{-INFINITY, -1};
    cdna_topk::for_each_f32(row, n_vocab, vec, [&](int c, float v) {
        if (best.i < 0 || v > best.v || (v == best.v && c < best.i)) best = Pair{v, c};
    });
    best = wave_argmax(best);
    const int lane = (int)threadIdx.x & (kWave - 1), wid = (int)threadIdx.x / kWave;
    if (lane == 0) smem[wid] = best;
    __syncthreads();
    if (threadIdx.x == 0) {
        Pair w = smem[0];
        for (int i = 1; i < 1024 / kWave; ++i) if (pair_better(smem[i], w)) w = smem[i];
        token[m] = w.i >= 0 ? w.i : 0;
    }
}

/* ---- sample_topk: logits, params, cand_idx, cand_val, [pairs] -------------------------------
 * Radix select (cdna_topk.h), one 1024-thread block a row: about 0.3 ms at top_k 64 over a 262K
 * vocabulary on an MI100, where k full-vocabulary passes took 22 ms (350 ms at top_k 0). */
constexpr int kTopkBlock = cdna_topk::kBlock;

__global__ void __launch_bounds__(kTopkBlock)
sample_topk_kernel(const float* __restrict__ logits, const RadSampleParams* __restrict__ params,
                   int32_t* __restrict__ cand_idx, float* __restrict__ cand_val,
                   uint32_t* __restrict__ pairs, int n_vocab, int n_cand, int vocab_off,
                   long long l_ld, long long id_ld, long long v_ld, long long p_ld)
{
    __shared__ cdna_topk::Smem S;

    const int m   = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const float* row   = logits   + (long long)m * l_ld;
    int32_t*     id_r  = cand_idx + (long long)m * id_ld;
    float*       val_r = cand_val + (long long)m * v_ld;
    uint32_t*    pr_r  = pairs ? (pairs + (long long)m * p_ld) : nullptr;

    int k = params[m].top_k;
    if (k <= 0 || k > n_cand) k = n_cand;
    if (params[m].flags & RAD_SP_GREEDY) k = 0;
    if (k > n_vocab) k = n_vocab;
    const bool vec = ((n_vocab & 3) == 0) && ((l_ld & 3) == 0) && ((((uintptr_t)row) & 15) == 0);

    if (k > 0) {
        cdna_topk::select(S, k, n_vocab,
                          [&](auto&& f) { cdna_topk::for_each_f32(row, n_vocab, vec, f); },
                          [&](int c) { return row[c]; });
        for (int r = tid; r < k; r += kTopkBlock) {
            const uint64_t e = S.cand[r];
            const int32_t  i = cdna_topk::cand_idx(e);
            const float    v = cdna_topk::cand_val(e);
            id_r[r]  = i;
            val_r[r] = v;
            if (pr_r) {
                pr_r[2 * r]     = (uint32_t)(i + vocab_off);
                pr_r[2 * r + 1] = __float_as_uint(v);
            }
        }
    }
    for (int r = k + tid; r < n_cand; r += kTopkBlock) {
        id_r[r]  = -1;
        val_r[r] = -INFINITY;
        if (pr_r) {
            pr_r[2 * r]     = 0xffffffffu;
            pr_r[2 * r + 1] = __float_as_uint(-INFINITY);
        }
    }
}

/* ---- sample_logprobs: logits, [params], stats [M, 2 + 2*k] ---------------------------------
 * The k largest come from the radix select (about six passes, where k + 2 argmax passes made it
 * 7-12 ms a step); the max is their first; the sum of exp(l - max) is in double, as libref's. */
__global__ void __launch_bounds__(kTopkBlock)
sample_logprobs_kernel(const float* __restrict__ logits, const RadSampleParams* __restrict__ params,
                       float* __restrict__ stats, int n_vocab, int k, int vocab_off,
                       long long l_ld, long long s_ld)
{
    __shared__ cdna_topk::Smem S;
    __shared__ double s_d[cdna_topk::kWaves];
    __shared__ float  s_f[cdna_topk::kWaves];

    const int m = (int)blockIdx.x;
    if (params && !(params[m].flags & RAD_SP_LOGPROBS)) return;

    const int tid  = (int)threadIdx.x;
    const int lane = tid & (kWave - 1);
    const int wid  = tid / kWave;
    const float* row = logits + (long long)m * l_ld;
    float*       dst = stats  + (long long)m * s_ld;
    const bool vec = ((n_vocab & 3) == 0) && ((l_ld & 3) == 0) && ((((uintptr_t)row) & 15) == 0);
    auto fe = [&](auto&& f) { cdna_topk::for_each_f32(row, n_vocab, vec, f); };

    const int kk = k < n_vocab ? k : n_vocab;
    cdna_topk::select(S, kk, n_vocab, fe, [&](int c) { return row[c]; });

    float rmax = cdna_topk::cand_val(S.cand[0]);
    if (isnan(rmax)) {
        /* NaN keys sort above +inf; libref's std::max skips them. */
        float lm = -INFINITY;
        fe([&](int, float v) { if (v > lm) lm = v; });
        lm = wave_max(lm);
        if (lane == 0) s_f[wid] = lm;
        __syncthreads();
        rmax = -INFINITY;
        for (int w = 0; w < cdna_topk::kWaves; ++w) rmax = fmaxf(rmax, s_f[w]);
    }

    double lsum = 0.0;
    fe([&](int, float v) { lsum += exp((double)v - (double)rmax); });
#pragma unroll
    for (int o = kWave / 2; o >= 1; o >>= 1) lsum += __shfl_xor(lsum, o, kWave);
    if (lane == 0) s_d[wid] = lsum;
    __syncthreads();

    if (tid == 0) {
        double t = 0.0;
        for (int w = 0; w < cdna_topk::kWaves; ++w) t += s_d[w];
        dst[0] = rmax;
        dst[1] = (float)t;
    }
    for (int j = tid; j < k; j += kTopkBlock) {
        const bool ok = j < kk;
        const uint64_t e = ok ? S.cand[j] : 0ull;
        dst[2 + 2 * j]     = ok ? (float)(cdna_topk::cand_idx(e) + vocab_off) : -1.0f;
        dst[2 + 2 * j + 1] = ok ? cdna_topk::cand_val(e) : -INFINITY;
    }
}

/* ---- narrowing stages: cand_idx [M, n_cand] INOUT, cand_val [M, n_cand] INOUT, params [M] ---
 * One 256-thread block a row. The elementwise work (exp, log, the probability products) is spread
 * over the block into LDS; the sums whose rounding depends on order (the normaliser, top-p's running
 * mass, the entropy) stay sequential in candidate order on one thread, reading LDS, so the result is
 * the reference's arithmetic. Typical-p's mass for every candidate distance (O(n^2)) is split over
 * the threads, each candidate's sum still in index order. */
enum NarrowKind : int { NR_TOPP = 0, NR_MINP = 1, NR_TYPICAL = 2, NR_XTC = 3 };

struct NarrowSmem {
    __align__(16) float t[kMaxK];   /* exp(v - mx), then the probability q */
    __align__(16) float d[kMaxK];   /* typical: |surprisal - H|; pick: finite flag */
    uint8_t live[kMaxK];
    float   red[1024 / kWave];
    float   f0, f1;
    int     i0;
};

/* Stages the row's live mask and exp(v - mx) into LDS; returns mx (block-uniform), -inf for a row
 * with no live candidate. */
template <int NT>
__device__ __forceinline__ float narrow_stage(NarrowSmem& S, const int32_t* r_id, const float* r_v,
                                              int n_cand)
{
    const int tid = (int)threadIdx.x;
    float lm = -INFINITY;
    for (int i = tid; i < n_cand; i += NT) {
        const bool lv = r_id[i] >= 0;
        const float v = r_v[i];
        S.live[i] = lv ? 1 : 0;
        S.t[i]    = v;
        if (lv && v > lm) lm = v;
    }
    const float mx = block_max<NT>(lm, S.red);
    if (mx == -INFINITY) return mx;
    for (int i = tid; i < n_cand; i += NT)
        S.t[i] = S.live[i] ? expf(S.t[i] - mx) : 0.0f;
    __syncthreads();
    return mx;
}

/* In-order f32 sum of a[0..n) on one thread: 8 values read from LDS ahead of their adds, so the
 * dependent chain does not wait on every read. */
__device__ __forceinline__ float seq_sum(const float* a, int n)
{
    float sum = 0.0f;
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        const float4 x = *(const float4*)(a + i), y = *(const float4*)(a + i + 4);
        sum += x.x; sum += x.y; sum += x.z; sum += x.w;
        sum += y.x; sum += y.y; sum += y.z; sum += y.w;
    }
    for (; i < n; ++i) sum += a[i];
    return sum;
}

/* 1 / (sequential sum of the live exp terms), 0 when the sum is 0. Dead slots hold +0, which
 * leaves an f32 sum unchanged. */
template <int NT>
__device__ __forceinline__ float narrow_inv(NarrowSmem& S, int n_cand)
{
    if (threadIdx.x == 0) {
        const float sum = seq_sum(S.t, n_cand);
        S.f0 = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
    }
    __syncthreads();
    return S.f0;
}

/* First i with the in-order running sum of a[0..i] >= p (dead slots hold +0 and never reach it
 * first, since a +0 add leaves the sum where it was below p), or n. */
__device__ __forceinline__ int seq_reach(const float* a, int n, float p)
{
    float cum = 0.0f;
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        const float4 x = *(const float4*)(a + i), y = *(const float4*)(a + i + 4);
        const float v[8] = { x.x, x.y, x.z, x.w, y.x, y.y, y.z, y.w };
#pragma unroll
        for (int j = 0; j < 8; ++j) { cum += v[j]; if (cum >= p) return i + j; }
    }
    for (; i < n; ++i) { cum += a[i]; if (cum >= p) return i; }
    return n;
}

template <int WHICH, int NT>
__global__ void __launch_bounds__(NT)
sample_narrow_kernel(int32_t* __restrict__ cand_idx, float* __restrict__ cand_val,
                     const RadSampleParams* __restrict__ params, int n_cand,
                     long long id_ld, long long v_ld)
{
    __shared__ NarrowSmem S;
    const int m   = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const RadSampleParams sp = params[m];
    if (sp.flags & RAD_SP_GREEDY) return;
    if constexpr (WHICH == NR_MINP)    { if (!(sp.min_p > 0.0f)) return; }
    if constexpr (WHICH == NR_TOPP)    { if (!(sp.top_p < 1.0f) || !(sp.top_p > 0.0f)) return; }
    if constexpr (WHICH == NR_TYPICAL) { if (!(sp.typical_p < 1.0f) || !(sp.typical_p > 0.0f)) return; }
    if constexpr (WHICH == NR_XTC) {
        if (!(sp.xtc_probability > 0.0f) || !(sp.xtc_threshold > 0.0f)) return;
        if (uniform01_dev(sp.seed ^ RAD_SAMPLE_KEY_XTC, sp.pos) >= sp.xtc_probability) return;
    }

    int32_t* r_id = cand_idx + (long long)m * id_ld;
    float*   r_v  = cand_val + (long long)m * v_ld;
    auto drop = [&](int i) { r_id[i] = -1; r_v[i] = -INFINITY; };

    if constexpr (WHICH == NR_MINP) {
        /* Elementwise: exp(v - max) < p drops, the max always survives. */
        float lm = -INFINITY;
        for (int i = tid; i < n_cand; i += NT)
            if (r_id[i] >= 0 && r_v[i] > lm) lm = r_v[i];
        const float mx = block_max<NT>(lm, S.red);
        if (mx == -INFINITY) return;
        for (int i = tid; i < n_cand; i += NT) {
            if (r_id[i] < 0) continue;
            const float v = r_v[i];
            if (v != mx && expf(v - mx) < sp.min_p) drop(i);
        }
        return;
    }

    const float mx = narrow_stage<NT>(S, r_id, r_v, n_cand);
    if (mx == -INFINITY) return;
    const float inv = narrow_inv<NT>(S, n_cand);
    for (int i = tid; i < n_cand; i += NT) S.t[i] = __fmul_rn(S.t[i], inv);   /* q */
    __syncthreads();

    if constexpr (WHICH == NR_TOPP) {
        /* The shortest prefix (in candidate order) whose running mass reaches p, at least one. */
        if (tid == 0) S.i0 = seq_reach(S.t, n_cand, sp.top_p);
        __syncthreads();
        const int cut = S.i0;
        for (int i = cut + 1 + tid; i < n_cand; i += NT)
            if (S.live[i]) drop(i);
        return;
    }

    if constexpr (WHICH == NR_TYPICAL) {
        /* d = |-log q - H| for q > 0; keep every candidate at or below the smallest distance whose
         * mass (summed in index order) reaches p. */
        for (int i = tid; i < n_cand; i += NT) {
            const float q = S.t[i];
            S.d[i] = (q > 0.0f) ? __fmul_rn(q, logf(q)) : 0.0f;
        }
        __syncthreads();
        if (tid == 0) {
            /* H -= q log q in index order; q == 0 slots hold 0 and leave H unchanged. */
            float H = 0.0f;
            int i = 0;
            for (; i + 8 <= n_cand; i += 8) {
                const float4 x = *(const float4*)(S.d + i), y = *(const float4*)(S.d + i + 4);
                H -= x.x; H -= x.y; H -= x.z; H -= x.w; H -= y.x; H -= y.y; H -= y.z; H -= y.w;
            }
            for (; i < n_cand; ++i) H -= S.d[i];
            S.f1 = H;
        }
        __syncthreads();
        const float H = S.f1;
        for (int i = tid; i < n_cand; i += NT) {
            const float q = S.t[i];
            S.d[i] = (q > 0.0f) ? fabsf(-logf(q) - H) : 0.0f;
        }
        __syncthreads();
        float cut = INFINITY;
        for (int c = tid; c < n_cand; c += NT) {
            if (!(S.t[c] > 0.0f)) continue;
            const float dc = S.d[c];
            float mass = 0.0f;
            for (int i = 0; i < n_cand; ++i) {
                const float q = S.t[i];
                if (q > 0.0f && S.d[i] <= dc) mass += q;
            }
            if (mass >= sp.typical_p && dc < cut) cut = dc;
        }
        cut = -block_max<NT>(-cut, S.red);
        if (cut == INFINITY) return;                     /* no distance reaches p */
        for (int i = tid; i < n_cand; i += NT)
            if (S.live[i] && (!(S.t[i] > 0.0f) || S.d[i] > cut)) drop(i);
        return;
    }

    if constexpr (WHICH == NR_XTC) {
        /* Drop every candidate at or above the threshold except the last of them, when there are
         * at least two. */
        float n_above = 0.0f, last = -1.0f;
        for (int i = tid; i < n_cand; i += NT)
            if (S.live[i] && S.t[i] >= sp.xtc_threshold) { n_above += 1.0f; last = (float)i; }
        n_above = block_sum<NT>(n_above, S.red);
        last    = block_max<NT>(last, S.red);
        if (n_above < 2.0f) return;
        const int la = (int)last;
        for (int i = tid; i < n_cand; i += NT)
            if (S.live[i] && i != la && S.t[i] >= sp.xtc_threshold) drop(i);
    }
}

/* ---- sample_pick: cand_idx, cand_val, params, token ----------------------------------------
 * Inverse CDF in candidate order: the probabilities are formed by the block, the running sum by
 * one thread over LDS. */
__global__ void __launch_bounds__(kBlock)
sample_pick_kernel(const int32_t* __restrict__ cand_idx, const float* __restrict__ cand_val,
                   const RadSampleParams* __restrict__ params, int32_t* __restrict__ token,
                   int n_cand, long long id_ld, long long v_ld)
{
    __shared__ NarrowSmem S;
    __shared__ int32_t s_id[kMaxK];
    const int m   = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const RadSampleParams sp = params[m];
    if (sp.flags & RAD_SP_GREEDY) return;

    const int32_t* r_id = cand_idx + (long long)m * id_ld;
    const float*   r_v  = cand_val + (long long)m * v_ld;
    for (int i = tid; i < n_cand; i += kBlock) s_id[i] = r_id[i];
    const float mx = narrow_stage<kBlock>(S, r_id, r_v, n_cand);
    if (mx == -INFINITY) { if (tid == 0) token[m] = -1; return; }
    const float inv = narrow_inv<kBlock>(S, n_cand);
    /* `last` is the last live candidate above -inf: its exp term is > 0 or its value is finite. */
    for (int i = tid; i < n_cand; i += kBlock) {
        const bool fin = S.live[i] && r_v[i] > -INFINITY;
        S.t[i] = __fmul_rn(S.t[i], inv);
        S.d[i] = fin ? 1.0f : 0.0f;
    }
    __syncthreads();
    if (tid == 0) {
        const float u = uniform01_dev(sp.seed ^ RAD_SAMPLE_KEY_PICK, sp.pos);
        /* u < cum is cum > u: the first index the running sum passes u. Dead slots add +0. */
        const float un = __uint_as_float(__float_as_uint(u) + 1u);   /* next float above u (u < 1) */
        const int ci = seq_reach(S.t, n_cand, un);
        int32_t tokv = -1;
        if (ci < n_cand) {
            tokv = s_id[ci];
        } else {
            for (int i = n_cand - 1; i >= 0; --i)
                if (S.d[i] != 0.0f) { tokv = s_id[i]; break; }
        }
        token[m] = tokv;
    }
}

/* ---- sample_merge_topk: gathered, params, cand_idx, cand_val ------------------------------- */
__global__ void __launch_bounds__(kWave)
sample_merge_topk_kernel(const uint32_t* __restrict__ gathered,
                         const RadSampleParams* __restrict__ params,
                         int32_t* __restrict__ cand_idx, float* __restrict__ cand_val,
                         int n_cand, int n_in, long long g_ld, long long id_ld, long long v_ld)
{
    const int m = (int)blockIdx.x;
    if (threadIdx.x != 0) return;

    const uint32_t* g_row = gathered + (long long)m * g_ld;
    int32_t*        r_id  = cand_idx + (long long)m * id_ld;
    float*          r_v   = cand_val + (long long)m * v_ld;

    const int32_t tk = params[m].top_k;
    const int keep = (params[m].flags & RAD_SP_GREEDY) ? 0
                   : (tk > 0 && tk < n_cand) ? tk : n_cand;

    float taken_v   = INFINITY;
    int32_t taken_i = -1;
    for (int r = 0; r < n_cand; ++r) {
        if (r >= keep) {
            r_id[r] = -1;
            r_v [r] = -INFINITY;
            continue;
        }
        float best = -INFINITY;
        int32_t best_id = -1;
        for (int j = 0; j < n_in; ++j) {
            const int32_t id = (int32_t)g_row[2 * j];
            const float   v  = __uint_as_float(g_row[2 * j + 1]);
            if (id < 0) continue;
            const bool after = (v < taken_v) || (v == taken_v && id > taken_i);
            if (!after) continue;
            if (best_id < 0 || v > best || (v == best && id < best_id)) {
                best    = v;
                best_id = id;
            }
        }
        r_id[r] = best_id;
        r_v [r] = best_id >= 0 ? best : -INFINITY;
        if (best_id >= 0) {
            taken_v = best;
            taken_i = best_id;
        }
    }
}

bool check_params_tensor(const RadTensor* pr, long long M)
{
    if (!pr || !pr->data) return false;
    if (pr->dtype != RAD_U32 && pr->dtype != RAD_I32 && pr->dtype != RAD_F32) return false;
    return cdna_numel(pr) * 4 >= M * (long long)sizeof(RadSampleParams);
}

}  // namespace

extern "C" int cdna_rad_sample_temp(const RadArgs* a, RadStream stream)
{
    const RadTensor* L  = cdna_opt(a, 0);
    const RadTensor* Pr = cdna_opt(a, 1);
    if (!L || !Pr) return CDNA_NO(RAD_E_INVAL);
    if (L->dtype != RAD_F32) return CDNA_NO(RAD_E_DTYPE);
    const long long n_vocab = cdna_geti_or(a, "n_vocab", cdna_dim(L, (int)L->rank - 1));
    if (n_vocab <= 0) return CDNA_NO(RAD_E_SHAPE);
    long long M = 0;
    const long long l_ld = cdna_rows_pitch(L, n_vocab, &M);
    if (l_ld < 0 || M <= 0 || !check_params_tensor(Pr, M)) return CDNA_NO(RAD_E_SHAPE);

    const dim3 grid((unsigned)((n_vocab + kBlock - 1) / kBlock), (unsigned)M), block(kBlock);
    CDNA_KLAUNCH(sample_temp_kernel, grid, block, (hipStream_t)(uintptr_t)stream,
                 (float*)cdna_p(L), (const RadSampleParams*)cdna_p(Pr), (int)n_vocab, l_ld);
    return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
}

extern "C" int cdna_rad_sample_mask(const RadArgs* a, RadStream stream)
{
    const RadTensor* L  = cdna_opt(a, 0);
    const RadTensor* Pr = cdna_opt(a, 1);
    const RadTensor* BM = cdna_opt(a, 2);
    if (!L || !Pr || !BM) return CDNA_NO(RAD_E_INVAL);
    if (L->dtype != RAD_F32 || (BM->dtype != RAD_U32 && BM->dtype != RAD_I32))
        return CDNA_NO(RAD_E_DTYPE);

    const long long n_vocab = cdna_geti_or(a, "n_vocab", cdna_dim(L, (int)L->rank - 1));
    if (n_vocab <= 0) return CDNA_NO(RAD_E_SHAPE);
    long long M = 0;
    const long long l_ld = cdna_rows_pitch(L, n_vocab, &M);
    if (l_ld < 0 || M <= 0 || !check_params_tensor(Pr, M)) return CDNA_NO(RAD_E_SHAPE);

    const long long words = (n_vocab + 31) / 32;
    long long mask_rows = 0;
    const long long bm_ld = cdna_rows_pitch(BM, words, &mask_rows);
    if (bm_ld < 0 || mask_rows <= 0) return CDNA_NO(RAD_E_SHAPE);

    const dim3 grid((unsigned)((n_vocab + kBlock - 1) / kBlock), (unsigned)M), block(kBlock);
    CDNA_KLAUNCH(sample_mask_kernel, grid, block, (hipStream_t)(uintptr_t)stream,
                 (float*)cdna_p(L), (const RadSampleParams*)cdna_p(Pr),
                 (const uint32_t*)cdna_p(BM), (int)n_vocab, (int)mask_rows, l_ld, bm_ld);
    return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
}

extern "C" int cdna_rad_sample_argmax(const RadArgs* a, RadStream stream)
{
    const RadTensor* L   = cdna_opt(a, 0);
    const RadTensor* Out = cdna_opt(a, 2);
    if (!L || !Out) return CDNA_NO(RAD_E_INVAL);
    if (L->dtype != RAD_F32 || Out->dtype != RAD_I32) return CDNA_NO(RAD_E_DTYPE);

    const long long n_vocab = cdna_geti_or(a, "n_vocab", cdna_dim(L, (int)L->rank - 1));
    if (n_vocab <= 0) return CDNA_NO(RAD_E_SHAPE);
    long long M = 0;
    const long long l_ld = cdna_rows_pitch(L, n_vocab, &M);
    if (l_ld < 0 || M <= 0 || cdna_numel(Out) < M) return CDNA_NO(RAD_E_SHAPE);

    CDNA_KLAUNCH(sample_argmax_kernel, dim3((unsigned)M), dim3(1024), (hipStream_t)(uintptr_t)stream,
                 (const float*)cdna_p(L), (int32_t*)cdna_p(Out), (int)n_vocab, l_ld);
    return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
}

extern "C" int cdna_rad_sample_topk(const RadArgs* a, RadStream stream)
{
    const RadTensor* L     = cdna_opt(a, 0);
    const RadTensor* Pr    = cdna_opt(a, 1);
    const RadTensor* Ids   = cdna_opt(a, 2);
    const RadTensor* Val   = cdna_opt(a, 3);
    const RadTensor* Pairs = cdna_opt(a, 4);
    if (!L || !Pr || !Ids || !Val) return CDNA_NO(RAD_E_INVAL);
    if (L->dtype != RAD_F32 || Ids->dtype != RAD_I32 || Val->dtype != RAD_F32)
        return CDNA_NO(RAD_E_DTYPE);

    const long long n_vocab   = cdna_geti_or(a, "n_vocab", cdna_dim(L, (int)L->rank - 1));
    const long long vocab_off = cdna_geti_or(a, "vocab_off", 0);
    if (n_vocab <= 0) return CDNA_NO(RAD_E_SHAPE);

    long long M = 0, mi = 0, mv = 0;
    const long long l_ld = cdna_rows_pitch(L, n_vocab, &M);
    if (l_ld < 0 || M <= 0 || !check_params_tensor(Pr, M)) return CDNA_NO(RAD_E_SHAPE);
    const long long n_cand = Ids->rank >= 2 ? cdna_dim(Ids, (int)Ids->rank - 1) : cdna_numel(Ids) / M;
    if (n_cand <= 0 || n_cand > kMaxK) return CDNA_NO(RAD_E_SHAPE);
    const long long id_ld = cdna_rows_pitch(Ids, n_cand, &mi);
    const long long v_ld  = cdna_rows_pitch(Val, n_cand, &mv);
    if (id_ld < 0 || v_ld < 0 || mi != M || mv != M) return CDNA_NO(RAD_E_SHAPE);
    if (Pairs && cdna_numel(Pairs) < M * 2 * n_cand) return CDNA_NO(RAD_E_SHAPE);

    CDNA_KLAUNCH(sample_topk_kernel, dim3((unsigned)M), dim3(kTopkBlock), (hipStream_t)(uintptr_t)stream,
                 (const float*)cdna_p(L), (const RadSampleParams*)cdna_p(Pr),
                 (int32_t*)cdna_p(Ids), (float*)cdna_p(Val),
                 Pairs ? (uint32_t*)cdna_p(Pairs) : nullptr,
                 (int)n_vocab, (int)n_cand, (int)vocab_off, l_ld, id_ld, v_ld, 2 * n_cand);
    return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
}

extern "C" int cdna_rad_sample_logprobs(const RadArgs* a, RadStream stream)
{
    const RadTensor* L  = cdna_opt(a, 0);
    const RadTensor* Pr = cdna_opt(a, 1);
    const RadTensor* St = cdna_opt(a, 2);
    if (!L || !St) return CDNA_NO(RAD_E_INVAL);
    if (L->dtype != RAD_F32 || St->dtype != RAD_F32) return CDNA_NO(RAD_E_DTYPE);

    const long long n_vocab   = cdna_geti_or(a, "n_vocab", cdna_dim(L, (int)L->rank - 1));
    const long long k         = cdna_geti_or(a, "k", 0);
    const long long vocab_off = cdna_geti_or(a, "vocab_off", 0);
    if (n_vocab <= 0 || k <= 0 || k > 64) return CDNA_NO(RAD_E_SHAPE);

    long long M = 0, ms = 0;
    const long long l_ld = cdna_rows_pitch(L, n_vocab, &M);
    const long long s_ld = cdna_rows_pitch(St, 2 + 2 * k, &ms);
    if (l_ld < 0 || s_ld < 0 || M <= 0 || ms != M) return CDNA_NO(RAD_E_SHAPE);
    if (Pr && !check_params_tensor(Pr, M)) return CDNA_NO(RAD_E_SHAPE);

    CDNA_KLAUNCH(sample_logprobs_kernel, dim3((unsigned)M), dim3(kTopkBlock), (hipStream_t)(uintptr_t)stream,
                 (const float*)cdna_p(L), Pr ? (const RadSampleParams*)cdna_p(Pr) : nullptr,
                 (float*)cdna_p(St), (int)n_vocab, (int)k, (int)vocab_off, l_ld, s_ld);
    return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
}

static int launch_narrow(const RadArgs* a, RadStream stream, int which)
{
    const RadTensor* Ids = cdna_opt(a, 0);
    const RadTensor* Val = cdna_opt(a, 1);
    const RadTensor* Pr  = cdna_opt(a, 2);
    if (!Ids || !Val || !Pr) return CDNA_NO(RAD_E_INVAL);
    if (Ids->dtype != RAD_I32 || Val->dtype != RAD_F32) return CDNA_NO(RAD_E_DTYPE);

    const long long n_cand = cdna_geti_or(a, "n_cand", cdna_dim(Ids, (int)Ids->rank - 1));
    if (n_cand <= 0 || n_cand > kMaxK) return CDNA_NO(RAD_E_SHAPE);
    long long M = 0, mv = 0;
    const long long id_ld = cdna_rows_pitch(Ids, n_cand, &M);
    const long long v_ld  = cdna_rows_pitch(Val, n_cand, &mv);
    if (id_ld < 0 || v_ld < 0 || M <= 0 || mv != M || !check_params_tensor(Pr, M))
        return CDNA_NO(RAD_E_SHAPE);

    hipStream_t s = (hipStream_t)(uintptr_t)stream;
    const dim3 grid((unsigned)M), block(kBlock), block_typ(1024);
    if      (which == NR_TOPP)    CDNA_KLAUNCH(CDNA_KNAME((sample_narrow_kernel<NR_TOPP, kBlock>)),    grid, block, s, (int32_t*)cdna_p(Ids), (float*)cdna_p(Val), (const RadSampleParams*)cdna_p(Pr), (int)n_cand, id_ld, v_ld);
    else if (which == NR_MINP)    CDNA_KLAUNCH(CDNA_KNAME((sample_narrow_kernel<NR_MINP, kBlock>)),    grid, block, s, (int32_t*)cdna_p(Ids), (float*)cdna_p(Val), (const RadSampleParams*)cdna_p(Pr), (int)n_cand, id_ld, v_ld);
    else if (which == NR_TYPICAL) CDNA_KLAUNCH(CDNA_KNAME((sample_narrow_kernel<NR_TYPICAL, 1024>)), grid, block_typ, s, (int32_t*)cdna_p(Ids), (float*)cdna_p(Val), (const RadSampleParams*)cdna_p(Pr), (int)n_cand, id_ld, v_ld);
    else                          CDNA_KLAUNCH(CDNA_KNAME((sample_narrow_kernel<NR_XTC, kBlock>)),     grid, block, s, (int32_t*)cdna_p(Ids), (float*)cdna_p(Val), (const RadSampleParams*)cdna_p(Pr), (int)n_cand, id_ld, v_ld);
    return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
}

extern "C" int cdna_rad_sample_topp   (const RadArgs* a, RadStream s) { return launch_narrow(a, s, NR_TOPP); }
extern "C" int cdna_rad_sample_minp   (const RadArgs* a, RadStream s) { return launch_narrow(a, s, NR_MINP); }
extern "C" int cdna_rad_sample_typical(const RadArgs* a, RadStream s) { return launch_narrow(a, s, NR_TYPICAL); }
extern "C" int cdna_rad_sample_xtc    (const RadArgs* a, RadStream s) { return launch_narrow(a, s, NR_XTC); }

extern "C" int cdna_rad_sample_pick(const RadArgs* a, RadStream stream)
{
    const RadTensor* Ids = cdna_opt(a, 0);
    const RadTensor* Val = cdna_opt(a, 1);
    const RadTensor* Pr  = cdna_opt(a, 2);
    const RadTensor* Tok = cdna_opt(a, 3);
    if (!Ids || !Val || !Pr || !Tok) return CDNA_NO(RAD_E_INVAL);
    if (Ids->dtype != RAD_I32 || Val->dtype != RAD_F32 || Tok->dtype != RAD_I32)
        return CDNA_NO(RAD_E_DTYPE);

    const long long n_cand = cdna_geti_or(a, "n_cand", cdna_dim(Ids, (int)Ids->rank - 1));
    if (n_cand <= 0 || n_cand > kMaxK) return CDNA_NO(RAD_E_SHAPE);
    long long M = 0, mv = 0;
    const long long id_ld = cdna_rows_pitch(Ids, n_cand, &M);
    const long long v_ld  = cdna_rows_pitch(Val, n_cand, &mv);
    if (id_ld < 0 || v_ld < 0 || M <= 0 || mv != M || cdna_numel(Tok) < M || !check_params_tensor(Pr, M))
        return CDNA_NO(RAD_E_SHAPE);

    CDNA_KLAUNCH(sample_pick_kernel, dim3((unsigned)M), dim3(kBlock), (hipStream_t)(uintptr_t)stream,
                 (const int32_t*)cdna_p(Ids), (const float*)cdna_p(Val),
                 (const RadSampleParams*)cdna_p(Pr), (int32_t*)cdna_p(Tok),
                 (int)n_cand, id_ld, v_ld);
    return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
}

extern "C" int cdna_rad_sample_merge_topk(const RadArgs* a, RadStream stream)
{
    const RadTensor* G   = cdna_opt(a, 0);
    const RadTensor* Pr  = cdna_opt(a, 1);
    const RadTensor* Ids = cdna_opt(a, 2);
    const RadTensor* Val = cdna_opt(a, 3);
    if (!G || !Pr || !Ids || !Val) return CDNA_NO(RAD_E_INVAL);
    if ((G->dtype != RAD_U32 && G->dtype != RAD_I32) || Ids->dtype != RAD_I32 || Val->dtype != RAD_F32)
        return CDNA_NO(RAD_E_DTYPE);

    const long long n_cand = cdna_geti_or(a, "n_cand", cdna_dim(Ids, (int)Ids->rank - 1));
    if (n_cand <= 0 || n_cand > kMaxK) return CDNA_NO(RAD_E_SHAPE);
    long long M = 0, mv = 0;
    const long long id_ld = cdna_rows_pitch(Ids, n_cand, &M);
    const long long v_ld  = cdna_rows_pitch(Val, n_cand, &mv);
    if (id_ld < 0 || v_ld < 0 || M <= 0 || mv != M || !check_params_tensor(Pr, M))
        return CDNA_NO(RAD_E_SHAPE);
    const long long per_row = cdna_numel(G) / M;
    const long long n_in    = per_row / 2;
    if (n_in <= 0) return CDNA_NO(RAD_E_SHAPE);

    CDNA_KLAUNCH(sample_merge_topk_kernel, dim3((unsigned)M), dim3(kWave), (hipStream_t)(uintptr_t)stream,
                 (const uint32_t*)cdna_p(G), (const RadSampleParams*)cdna_p(Pr),
                 (int32_t*)cdna_p(Ids), (float*)cdna_p(Val),
                 (int)n_cand, (int)n_in, per_row, id_ld, v_ld);
    return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
}
