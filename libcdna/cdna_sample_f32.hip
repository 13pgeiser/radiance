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

__device__ __forceinline__ Pair block_argmax(Pair p, Pair* smem)
{
    p = wave_argmax(p);
    const int lane = (int)threadIdx.x & (kWave - 1);
    const int wid  = (int)threadIdx.x / kWave;
    if (lane == 0) smem[wid] = p;
    __syncthreads();
    if (wid == 0) {
        Pair w = (lane < kWaves) ? smem[lane] : Pair{-INFINITY, -1};
#pragma unroll
        for (int mask = kWaves >> 1; mask >= 1; mask >>= 1) {
            Pair o;
            o.v = __uint_as_float(__builtin_amdgcn_ds_bpermute(
                (int)(((threadIdx.x & 63u) ^ (uint32_t)mask) << 2), (int)__float_as_uint(w.v)));
            o.i = __builtin_amdgcn_ds_bpermute(
                (int)(((threadIdx.x & 63u) ^ (uint32_t)mask) << 2), w.i);
            if (pair_better(o, w)) w = o;
        }
        if (lane == 0) smem[0] = w;
    }
    __syncthreads();
    return smem[0];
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
__global__ void __launch_bounds__(kBlock)
sample_argmax_kernel(const float* __restrict__ logits, int32_t* __restrict__ token,
                     int n_vocab, long long l_ld)
{
    __shared__ Pair smem[kWaves];
    const int m = (int)blockIdx.x;
    const float* row = logits + (long long)m * l_ld;

    Pair best{-INFINITY, -1};
    for (int c = (int)threadIdx.x; c < n_vocab; c += kBlock) {
        const float v = row[c];
        if (best.i < 0 || v > best.v) best = Pair{v, c};
    }
    best = block_argmax(best, smem);
    if (threadIdx.x == 0) token[m] = best.i >= 0 ? best.i : 0;
}

/* ---- sample_topk: logits, params, cand_idx, cand_val, [pairs] -------------------------------
 * Radix select, one 1024-thread block a row. The k largest logits in the reference's order (value
 * descending, ties by the lower index first) are found in about six passes over the row instead of
 * one full pass a candidate (k passes: 22 ms a step at top_k 64 and 350 ms at top_k 0 over a 262K
 * vocabulary on an MI100):
 *   1. Logits map to order-preserving u32 keys (-0 folded into +0, as the float compare has it).
 *   2. Four 8-bit histogram passes narrow the key prefix to the exact k-th largest key T, and
 *      leave `rem`, how many keys equal to T the top k takes.
 *   3. Keys above T are gathered in any order; ties at T are taken lowest index first (a chunked
 *      pass with a block scan, skipped in the common case where every tie is taken).
 *   4. A bitonic sort of the <= 1024 candidates on (key, ~index) gives the reference's order.
 */
enum : int { kTopkBlock = 1024, kTopkWaves = kTopkBlock / kWave };

__device__ __forceinline__ uint32_t topk_key(float v)
{
    uint32_t f = __float_as_uint(v);
    if (f == 0x80000000u) f = 0u;                       /* -0 ties +0, as v == pv does */
    return (f & 0x80000000u) ? ~f : (f | 0x80000000u);
}

__device__ __forceinline__ float topk_val(uint32_t key)
{
    return __uint_as_float((key & 0x80000000u) ? (key & 0x7fffffffu) : ~key);
}

/* Exclusive prefix sum over the block of one value a thread (kTopkBlock threads). */
__device__ __forceinline__ uint32_t topk_block_exscan(uint32_t v, uint32_t* s_wave, uint32_t* total)
{
    const int lane = (int)threadIdx.x & (kWave - 1);
    const int wid  = (int)threadIdx.x / kWave;
    uint32_t inc = v;
#pragma unroll
    for (int o = 1; o < kWave; o <<= 1) {
        const uint32_t t = __shfl_up(inc, o, kWave);
        if (lane >= o) inc += t;
    }
    if (lane == kWave - 1) s_wave[wid] = inc;
    __syncthreads();
    if (wid == 0) {
        uint32_t w = (lane < kTopkWaves) ? s_wave[lane] : 0u;
        uint32_t wi = w;
#pragma unroll
        for (int o = 1; o < kTopkWaves; o <<= 1) {
            const uint32_t t = __shfl_up(wi, o, kWave);
            if (lane >= o) wi += t;
        }
        if (lane < kTopkWaves) s_wave[lane] = wi - w;  /* exclusive wave offsets */
        if (lane == kTopkWaves - 1) s_wave[kTopkWaves] = wi;
    }
    __syncthreads();
    const uint32_t r = s_wave[wid] + inc - v;
    *total = s_wave[kTopkWaves];
    __syncthreads();
    return r;
}

/* Calls f(index, logit) for every element of a row: 16-byte loads, four in flight a thread, when the
 * row allows it (each pass of the radix select is otherwise one dependent scalar load at a time). */
template <typename F>
__device__ __forceinline__ void topk_for_each(const float* __restrict__ row, int n_vocab, bool vec, F&& f)
{
    const int tid = (int)threadIdx.x;
    if (vec) {
        const float4* r4 = (const float4*)row;
        const int n4 = n_vocab >> 2;
        int i = tid;
        for (; i + 3 * kTopkBlock < n4; i += 4 * kTopkBlock) {
            float4 v[4];
#pragma unroll
            for (int u = 0; u < 4; ++u) v[u] = r4[i + u * kTopkBlock];
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int c = (i + u * kTopkBlock) << 2;
                f(c, v[u].x); f(c + 1, v[u].y); f(c + 2, v[u].z); f(c + 3, v[u].w);
            }
        }
        for (; i < n4; i += kTopkBlock) {
            const float4 v = r4[i];
            const int c = i << 2;
            f(c, v.x); f(c + 1, v.y); f(c + 2, v.z); f(c + 3, v.w);
        }
    } else {
        for (int c = tid; c < n_vocab; c += kTopkBlock) f(c, row[c]);
    }
}

__global__ void __launch_bounds__(kTopkBlock)
sample_topk_kernel(const float* __restrict__ logits, const RadSampleParams* __restrict__ params,
                   int32_t* __restrict__ cand_idx, float* __restrict__ cand_val,
                   uint32_t* __restrict__ pairs, int n_vocab, int n_cand, int vocab_off,
                   long long l_ld, long long id_ld, long long v_ld, long long p_ld)
{
    __shared__ uint32_t s_whist[kTopkWaves][256];        /* a histogram a wave: logits crowd a few
                                                            buckets, and one shared copy serialises
                                                            1024 threads on the same LDS atomics */
    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_wave[kTopkWaves + 1];
    __shared__ uint64_t s_cand[kMaxK];
    __shared__ uint32_t s_sel[3];                        /* bucket, count above it, its count */
    __shared__ uint32_t s_cnt;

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
        /* 2. Radix select of the k-th largest key, most significant digit first. */
        uint32_t prefix = 0u, mask = 0u, rem = (uint32_t)k, tie_total = 0u;
        for (int shift = 24; shift >= 0; shift -= 8) {
            uint32_t* wh = s_whist[tid / kWave];
            for (int i = tid; i < kTopkWaves * 256; i += kTopkBlock) (&s_whist[0][0])[i] = 0u;
            __syncthreads();
            topk_for_each(row, n_vocab, vec, [&](int, float v) {
                const uint32_t key = topk_key(v);
                if ((key & mask) == prefix) atomicAdd(&wh[(key >> shift) & 0xffu], 1u);
            });
            __syncthreads();
            for (int i = tid; i < 256; i += kTopkBlock) {
                uint32_t t = 0u;
#pragma unroll
                for (int w = 0; w < kTopkWaves; ++w) t += s_whist[w][i];
                s_hist[i] = t;
            }
            __syncthreads();
            if (tid < kWave) {
                /* Lane l holds buckets 255-4l .. 252-4l, so lanes run from the top bucket down. */
                uint32_t h[4], loc = 0u;
#pragma unroll
                for (int j = 0; j < 4; ++j) { h[j] = s_hist[255 - 4 * tid - j]; loc += h[j]; }
                uint32_t inc = loc;
#pragma unroll
                for (int o = 1; o < kWave; o <<= 1) {
                    const uint32_t t = __shfl_up(inc, o, kWave);
                    if (tid >= o) inc += t;
                }
                const uint32_t before = inc - loc;      /* keys in the buckets above this lane's */
                if (before < rem && rem <= inc) {
                    uint32_t above = before;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        if (above + h[j] >= rem) {
                            s_sel[0] = (uint32_t)(255 - 4 * tid - j);
                            s_sel[1] = above;
                            s_sel[2] = h[j];
                            break;
                        }
                        above += h[j];
                    }
                }
            }
            __syncthreads();
            prefix |= s_sel[0] << shift;
            mask   |= 0xffu << shift;
            rem    -= s_sel[1];
            tie_total = s_sel[2];
            __syncthreads();
        }
        const uint32_t T = prefix;
        const uint32_t n_gt = (uint32_t)k - rem;

        /* 3. Gather. Every tie taken (the usual case) -> one unordered pass over key >= T. */
        if (tid == 0) s_cnt = 0u;
        __syncthreads();
        const bool all_ties = (rem == tie_total);
        topk_for_each(row, n_vocab, vec, [&](int c, float v) {
            const uint32_t key = topk_key(v);
            if (key > T || (all_ties && key == T)) {
                const uint32_t slot = atomicAdd(&s_cnt, 1u);
                s_cand[slot] = ((uint64_t)key << 32) | (uint64_t)(~(uint32_t)c);
            }
        });
        if (!all_ties) {
            /* The rem lowest-index ties: contiguous chunks a thread, offsets from a block scan. */
            const int chunk = (n_vocab + kTopkBlock - 1) / kTopkBlock;
            const int lo = tid * chunk;
            const int hi = (lo + chunk < n_vocab) ? (lo + chunk) : n_vocab;
            uint32_t ct = 0u;
            for (int c = lo; c < hi; ++c) ct += (topk_key(row[c]) == T) ? 1u : 0u;
            uint32_t total;
            uint32_t off = topk_block_exscan(ct, s_wave, &total);
            for (int c = lo; c < hi && off < rem; ++c) {
                if (topk_key(row[c]) == T) {
                    s_cand[n_gt + off] = ((uint64_t)T << 32) | (uint64_t)(~(uint32_t)c);
                    ++off;
                }
            }
        }
        __syncthreads();

        /* 4. Bitonic sort, descending, of k candidates padded to a power of two with zeros
         * (key 0 is below every real key, which maps to at least 0x007fffff). */
        int P = 1;
        while (P < k) P <<= 1;
        for (int i = k + tid; i < P; i += kTopkBlock) s_cand[i] = 0ull;
        __syncthreads();
        for (int size = 2; size <= P; size <<= 1) {
            for (int stride = size >> 1; stride > 0; stride >>= 1) {
                for (int i = tid; i < P; i += kTopkBlock) {
                    const int j = i ^ stride;
                    if (j > i) {
                        const uint64_t a = s_cand[i], b = s_cand[j];
                        const bool desc = ((i & size) == 0);
                        if (desc ? (a < b) : (a > b)) { s_cand[i] = b; s_cand[j] = a; }
                    }
                }
                __syncthreads();
            }
        }

        for (int r = tid; r < k; r += kTopkBlock) {
            const uint64_t e = s_cand[r];
            const int32_t  i = (int32_t)(~(uint32_t)(e & 0xffffffffull));
            const float    v = topk_val((uint32_t)(e >> 32));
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

/* ---- sample_logprobs: logits, [params], stats [M, 2 + 2*k] --------------------------------- */
__global__ void __launch_bounds__(kBlock)
sample_logprobs_kernel(const float* __restrict__ logits, const RadSampleParams* __restrict__ params,
                       float* __restrict__ stats, int n_vocab, int k, int vocab_off,
                       long long l_ld, long long s_ld)
{
    __shared__ float fmem[kWaves];
    __shared__ Pair  pmem[kWaves];
    __shared__ float s_pv;
    __shared__ int32_t s_pi;

    const int m = (int)blockIdx.x;
    if (params && !(params[m].flags & RAD_SP_LOGPROBS)) return;

    const int tid = (int)threadIdx.x;
    const float* row = logits + (long long)m * l_ld;
    float*       dst = stats  + (long long)m * s_ld;

    float lm = -INFINITY;
    for (int c = tid; c < n_vocab; c += kBlock) lm = fmaxf(lm, row[c]);
    const float rmax = block_max<kBlock>(lm, fmem);

    /* Accumulate sum of exp in double per thread, then sum across block. */
    double lsum = 0.0;
    for (int c = tid; c < n_vocab; c += kBlock)
        lsum += exp((double)row[c] - (double)rmax);
    const float rsum = block_sum<kBlock>((float)lsum, fmem);

    if (tid == 0) {
        dst[0] = rmax;
        dst[1] = rsum;
        s_pv   = INFINITY;
        s_pi   = -1;
    }
    __syncthreads();

    for (int j = 0; j < k; ++j) {
        const float   pv = s_pv;
        const int32_t pi = s_pi;
        Pair best{-INFINITY, -1};
        for (int c = tid; c < n_vocab; c += kBlock) {
            const float v = row[c];
            if (v > pv) continue;
            if (v == pv && c <= pi) continue;
            if (best.i < 0 || v > best.v) best = Pair{v, c};
        }
        best = block_argmax(best, pmem);
        if (tid == 0) {
            const bool ok = (best.i >= 0);
            dst[2 + 2 * j]     = ok ? (float)(best.i + vocab_off) : -1.0f;
            dst[2 + 2 * j + 1] = ok ? best.v : -INFINITY;
            if (ok) { s_pv = best.v; s_pi = best.i; }
            else    { s_pv = -INFINITY; s_pi = n_vocab; }
        }
        __syncthreads();
    }
}

/* ---- narrowing stages: cand_idx [M, n_cand] INOUT, cand_val [M, n_cand] INOUT, params [M] --- */
enum NarrowKind : int { NR_TOPP = 0, NR_MINP = 1, NR_TYPICAL = 2, NR_XTC = 3 };

template <int WHICH>
__global__ void __launch_bounds__(kWave)
sample_narrow_kernel(int32_t* __restrict__ cand_idx, float* __restrict__ cand_val,
                     const RadSampleParams* __restrict__ params, int n_cand,
                     long long id_ld, long long v_ld)
{
    const int m = (int)blockIdx.x;
    if (threadIdx.x != 0) return;
    const RadSampleParams sp = params[m];
    if (sp.flags & RAD_SP_GREEDY) return;

    int32_t* r_id = cand_idx + (long long)m * id_ld;
    float*   r_v  = cand_val + (long long)m * v_ld;

    auto drop = [&](int i) { r_id[i] = -1; r_v[i] = -INFINITY; };
    auto live = [&](int i) { return r_id[i] >= 0; };

    float mx = -INFINITY;
    for (int i = 0; i < n_cand; ++i)
        if (live(i) && r_v[i] > mx) mx = r_v[i];
    if (mx == -INFINITY) return;

    if constexpr (WHICH == NR_MINP) {
        const float p = sp.min_p;
        if (!(p > 0.0f)) return;
        for (int i = 0; i < n_cand; ++i) {
            if (!live(i)) continue;
            const float v = r_v[i];
            if (v == mx) continue;
            if (expf(v - mx) < p) drop(i);
        }
        return;
    }

    float sum = 0.0f;
    for (int i = 0; i < n_cand; ++i)
        if (live(i)) sum += expf(r_v[i] - mx);
    const float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;

    if constexpr (WHICH == NR_TOPP) {
        const float p = sp.top_p;
        if (!(p < 1.0f) || !(p > 0.0f)) return;
        float cum = 0.0f;
        bool done = false;
        for (int i = 0; i < n_cand; ++i) {
            if (!live(i)) continue;
            if (done) { drop(i); continue; }
            cum += expf(r_v[i] - mx) * inv;
            if (cum >= p) done = true;
        }
        return;
    }

    if constexpr (WHICH == NR_TYPICAL) {
        const float p = sp.typical_p;
        if (!(p < 1.0f) || !(p > 0.0f)) return;
        float q[kMaxK], d[kMaxK];
        const int lim = n_cand <= kMaxK ? n_cand : kMaxK;
        float H = 0.0f;
        for (int i = 0; i < lim; ++i) {
            q[i] = 0.0f; d[i] = 0.0f;
            if (!live(i)) continue;
            q[i] = expf(r_v[i] - mx) * inv;
            if (q[i] > 0.0f) H -= q[i] * logf(q[i]);
        }
        for (int i = 0; i < lim; ++i)
            if (q[i] > 0.0f) d[i] = fabsf(-logf(q[i]) - H);

        float cut = 0.0f;
        bool have_cut = false;
        for (int c = 0; c < lim; ++c) {
            if (!(q[c] > 0.0f)) continue;
            float mass = 0.0f;
            for (int i = 0; i < lim; ++i)
                if (q[i] > 0.0f && d[i] <= d[c]) mass += q[i];
            if (mass >= p && (!have_cut || d[c] < cut)) {
                cut = d[c];
                have_cut = true;
            }
        }
        if (!have_cut) return;
        for (int i = 0; i < lim; ++i)
            if (live(i) && (!(q[i] > 0.0f) || d[i] > cut)) drop(i);
        return;
    }

    if constexpr (WHICH == NR_XTC) {
        if (!(sp.xtc_probability > 0.0f) || !(sp.xtc_threshold > 0.0f)) return;
        if (uniform01_dev(sp.seed ^ RAD_SAMPLE_KEY_XTC, sp.pos) >= sp.xtc_probability) return;
        int last_above = -1, n_above = 0;
        for (int i = 0; i < n_cand; ++i) {
            if (!live(i)) continue;
            if (expf(r_v[i] - mx) * inv >= sp.xtc_threshold) {
                last_above = i;
                ++n_above;
            }
        }
        if (n_above < 2) return;
        for (int i = 0; i < n_cand; ++i) {
            if (!live(i) || i == last_above) continue;
            if (expf(r_v[i] - mx) * inv >= sp.xtc_threshold) drop(i);
        }
    }
}

/* ---- sample_pick: cand_idx, cand_val, params, token ---------------------------------------- */
__global__ void __launch_bounds__(kWave)
sample_pick_kernel(const int32_t* __restrict__ cand_idx, const float* __restrict__ cand_val,
                   const RadSampleParams* __restrict__ params, int32_t* __restrict__ token,
                   int n_cand, long long id_ld, long long v_ld)
{
    const int m = (int)blockIdx.x;
    if (threadIdx.x != 0) return;
    const RadSampleParams sp = params[m];
    if (sp.flags & RAD_SP_GREEDY) return;

    const int32_t* r_id = cand_idx + (long long)m * id_ld;
    const float*   r_v  = cand_val + (long long)m * v_ld;

    float mx = -INFINITY;
    for (int i = 0; i < n_cand; ++i) {
        if (r_id[i] < 0) continue;
        if (r_v[i] > mx) mx = r_v[i];
    }
    if (mx == -INFINITY) { token[m] = -1; return; }

    float sum = 0.0f;
    for (int i = 0; i < n_cand; ++i) {
        if (r_id[i] < 0) continue;
        sum += expf(r_v[i] - mx);
    }
    const float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
    const float u   = uniform01_dev(sp.seed ^ RAD_SAMPLE_KEY_PICK, sp.pos);

    float cum = 0.0f;
    int32_t chosen = -1, last = -1;
    for (int i = 0; i < n_cand; ++i) {
        const int32_t id = r_id[i];
        if (id < 0) continue;
        const float v = r_v[i];
        if (v > -INFINITY) last = id;
        cum += expf(v - mx) * inv;
        if (u < cum) { chosen = id; break; }
    }
    token[m] = chosen >= 0 ? chosen : last;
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

    CDNA_KLAUNCH(sample_argmax_kernel, dim3((unsigned)M), dim3(kBlock), (hipStream_t)(uintptr_t)stream,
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

    CDNA_KLAUNCH(sample_logprobs_kernel, dim3((unsigned)M), dim3(kBlock), (hipStream_t)(uintptr_t)stream,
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
    const dim3 grid((unsigned)M), block(kWave);
    if      (which == NR_TOPP)    CDNA_KLAUNCH(CDNA_KNAME((sample_narrow_kernel<NR_TOPP>)),    grid, block, s, (int32_t*)cdna_p(Ids), (float*)cdna_p(Val), (const RadSampleParams*)cdna_p(Pr), (int)n_cand, id_ld, v_ld);
    else if (which == NR_MINP)    CDNA_KLAUNCH(CDNA_KNAME((sample_narrow_kernel<NR_MINP>)),    grid, block, s, (int32_t*)cdna_p(Ids), (float*)cdna_p(Val), (const RadSampleParams*)cdna_p(Pr), (int)n_cand, id_ld, v_ld);
    else if (which == NR_TYPICAL) CDNA_KLAUNCH(CDNA_KNAME((sample_narrow_kernel<NR_TYPICAL>)), grid, block, s, (int32_t*)cdna_p(Ids), (float*)cdna_p(Val), (const RadSampleParams*)cdna_p(Pr), (int)n_cand, id_ld, v_ld);
    else                          CDNA_KLAUNCH(CDNA_KNAME((sample_narrow_kernel<NR_XTC>)),     grid, block, s, (int32_t*)cdna_p(Ids), (float*)cdna_p(Val), (const RadSampleParams*)cdna_p(Pr), (int)n_cand, id_ld, v_ld);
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
    if (n_cand <= 0) return CDNA_NO(RAD_E_SHAPE);
    long long M = 0, mv = 0;
    const long long id_ld = cdna_rows_pitch(Ids, n_cand, &M);
    const long long v_ld  = cdna_rows_pitch(Val, n_cand, &mv);
    if (id_ld < 0 || v_ld < 0 || M <= 0 || mv != M || cdna_numel(Tok) < M || !check_params_tensor(Pr, M))
        return CDNA_NO(RAD_E_SHAPE);

    CDNA_KLAUNCH(sample_pick_kernel, dim3((unsigned)M), dim3(kWave), (hipStream_t)(uintptr_t)stream,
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
