/* v20_sample_f32.hip -- wave64 FP32 sampler spine for Vega 20 (MI60, gfx906):
 *   sample_argmax, sample_temp, sample_topk, sample_merge_topk,
 *   sample_topp, sample_minp, sample_typical, sample_xtc, sample_pick.
 *
 * Strictly wave64 (kWave = 64, 6-stage XOR butterflies 32..1, DPP 4-row prefix/suffix scans,
 * block sizes multiples of 64). Matches libref/ref_sample.cpp arithmetic and tie-breaking:
 *   - Descending value, ties to lower token id; NaN first element rule for argmax/topk.
 *   - MI60 has 1:2 native FP64, so ref_exp / ref_log use (float)exp((double)x) / log((double)x),
 *     matching libref's libm bit-for-bit, with serial index-order accumulation for CDF/sums.
 *   - Radix select + LDS bitonic sort for sample_topk / sample_merge_topk (low VGPR footprint,
 *     no register spilling on MI60's 256-VGPR file, handles n_cand up to 4096).
 */
#include "v20_args.h"
#include "v20_common.h"
#include "v20_plugin.h"

#include "rad_sample.h"

#include <cmath>
#include <cstdint>

namespace {

constexpr uint32_t kThreads       = 256; /* 4 wave64s */
constexpr uint32_t kWaves         = kThreads / kWave;
constexpr uint32_t kArgmaxThreads = 1024; /* 16 wave64s */
constexpr uint32_t kArgmaxWaves   = kArgmaxThreads / kWave;
constexpr uint32_t kTopkThreads   = 1024; /* 16 wave64s */
constexpr uint32_t kTopkWaves     = kTopkThreads / kWave;
constexpr uint32_t kMaxCand       = 4096;

/* ================================================================== device maths & wave64 helpers */

__device__ __forceinline__ float ref_exp(float x) { return (float)exp((double)x); }
__device__ __forceinline__ float ref_log(float x) { return (float)log((double)x); }

__device__ __forceinline__ uint64_t splitmix64(uint64_t z) {
    z += 0x9E3779B97F4A7C15ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

__device__ __forceinline__ float uniform01(uint64_t seed, uint64_t pos) {
    const uint64_t z = splitmix64(seed * 0x9E3779B97F4A7C15ull + pos);
    return (float)(uint32_t)(z >> 40) * (1.0f / 16777216.0f);
}

/* Order-preserving u32 key for non-NaN IEEE f32. Canonicalises -0.0f to +0.0f so ties between
 * +0.0f and -0.0f break by lower token id, matching libref. Every non-NaN float maps to
 * [0x007FFFFF (-inf), 0xFF800000 (+inf)], strictly above 0 (the padding/hole sentinel). */
__device__ __forceinline__ uint32_t fkey(float f) {
    if (f == 0.0f) f = 0.0f;
    const uint32_t u = bits_of(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__device__ __forceinline__ float fkey_inv(uint32_t key) {
    return float_of((key & 0x80000000u) ? (key & 0x7fffffffu) : ~key);
}

__device__ __forceinline__ unsigned long long wave_max_u64(unsigned long long b) {
    unsigned long long o;
    o = v20_xor_lane_u64<32>(b); if (o > b) b = o;
    o = v20_xor_lane_u64<16>(b); if (o > b) b = o;
    o = v20_xor_lane_u64<8>(b);  if (o > b) b = o;
    o = v20_xor_lane_u64<4>(b);  if (o > b) b = o;
    o = v20_xor_lane_u64<2>(b);  if (o > b) b = o;
    o = v20_xor_lane_u64<1>(b);  if (o > b) b = o;
    return b;
}

__device__ __forceinline__ float wave_min_f32(float v) {
    v = fminf(v, v20_xor_lane<32>(v));
    v = fminf(v, v20_xor_lane<16>(v));
    v = fminf(v, v20_xor_lane<8>(v));
    v = fminf(v, v20_xor_lane<4>(v));
    v = fminf(v, v20_xor_lane<2>(v));
    v = fminf(v, v20_xor_lane<1>(v));
    return v;
}

__device__ __forceinline__ int32_t wave_max_i32(int32_t v) {
    int32_t o;
    o = (int32_t)v20_xor_lane_u32<32>((uint32_t)v); if (o > v) v = o;
    o = (int32_t)v20_xor_lane_u32<16>((uint32_t)v); if (o > v) v = o;
    o = (int32_t)v20_xor_lane_u32<8>((uint32_t)v);  if (o > v) v = o;
    o = (int32_t)v20_xor_lane_u32<4>((uint32_t)v);  if (o > v) v = o;
    o = (int32_t)v20_xor_lane_u32<2>((uint32_t)v);  if (o > v) v = o;
    o = (int32_t)v20_xor_lane_u32<1>((uint32_t)v);  if (o > v) v = o;
    return v;
}

template <int NTHREADS>
__device__ __forceinline__ float block_min_f32(float v, float* lds) {
    static_assert(NTHREADS >= kWave && (NTHREADS % kWave) == 0, "whole wave64s");
    constexpr int NWAVES = NTHREADS / kWave;
    const uint32_t lane = threadIdx.x & (kWave - 1);
    const uint32_t w = threadIdx.x / kWave;
    v = wave_min_f32(v);
    if (lane == 0) lds[w] = v;
    __syncthreads();
    float t = lds[0];
#pragma unroll
    for (int i = 1; i < NWAVES; ++i) t = fminf(t, lds[i]);
    return t;
}

template <int NTHREADS>
__device__ __forceinline__ int32_t block_sum_i32(int32_t v, int32_t* lds) {
    static_assert(NTHREADS >= kWave && (NTHREADS % kWave) == 0, "whole wave64s");
    constexpr int NWAVES = NTHREADS / kWave;
    const uint32_t lane = threadIdx.x & (kWave - 1);
    const uint32_t w = threadIdx.x / kWave;
    v = wave_sum_i32(v);
    if (lane == 0) lds[w] = v;
    __syncthreads();
    int32_t t = lds[0];
#pragma unroll
    for (int i = 1; i < NWAVES; ++i) t += lds[i];
    return t;
}

template <int NTHREADS>
__device__ __forceinline__ int32_t block_max_i32(int32_t v, int32_t* lds) {
    static_assert(NTHREADS >= kWave && (NTHREADS % kWave) == 0, "whole wave64s");
    constexpr int NWAVES = NTHREADS / kWave;
    const uint32_t lane = threadIdx.x & (kWave - 1);
    const uint32_t w = threadIdx.x / kWave;
    v = wave_max_i32(v);
    if (lane == 0) lds[w] = v;
    __syncthreads();
    int32_t t = lds[0];
#pragma unroll
    for (int i = 1; i < NWAVES; ++i) if (lds[i] > t) t = lds[i];
    return t;
}

/* Inclusive suffix sum across all 64 lanes (4 rows of 16). Mirror of wave_prefix_u32.
 * Every lane of the wave64 must be active. */
__device__ __forceinline__ uint32_t wave_suffix_u32(uint32_t x, int lane) {
    x += (uint32_t)__builtin_amdgcn_update_dpp(0, (int)x, 0x101, 0xF, 0xF, true); /* row_shl:1 */
    x += (uint32_t)__builtin_amdgcn_update_dpp(0, (int)x, 0x102, 0xF, 0xF, true); /* row_shl:2 */
    x += (uint32_t)__builtin_amdgcn_update_dpp(0, (int)x, 0x104, 0xF, 0xF, true); /* row_shl:4 */
    x += (uint32_t)__builtin_amdgcn_update_dpp(0, (int)x, 0x108, 0xF, 0xF, true); /* row_shl:8 */
    const uint32_t r1 = (uint32_t)__builtin_amdgcn_readlane((int)x, 16);
    const uint32_t r2 = (uint32_t)__builtin_amdgcn_readlane((int)x, 32);
    const uint32_t r3 = (uint32_t)__builtin_amdgcn_readlane((int)x, 48);
    if (lane < 16) return x + r1 + r2 + r3;
    if (lane < 32) return x + r2 + r3;
    if (lane < 48) return x + r3;
    return x;
}

/* ================================================================== sample_argmax */

struct Best {
    float    v;
    uint32_t i;
};

__device__ __forceinline__ Best best_take(Best a, Best b) {
    const bool better = (a.i == 0xffffffffu) || (b.v > a.v) || (b.v == a.v && b.i < a.i);
    return (b.i != 0xffffffffu && better) ? b : a;
}

__device__ __forceinline__ void best_consider(Best& b, float v, uint32_t col) {
    if (v != v) return; /* skip NaN; thread 0 checks row[0] for NaN seed rule */
    if (b.i == 0xffffffffu || v > b.v || (v == b.v && col < b.i)) {
        b.v = v;
        b.i = col;
    }
}

template <bool VEC>
__global__ __launch_bounds__(kArgmaxThreads) void sample_argmax_kernel(
    const float* __restrict__ lg, int32_t* __restrict__ tok, uint32_t n_vocab, uint32_t lg_ld) {
    __shared__ float    red_v[kArgmaxWaves];
    __shared__ uint32_t red_i[kArgmaxWaves];

    const uint32_t row = blockIdx.x;
    const float* __restrict__ lr = lg + (size_t)row * lg_ld;

    Best b{ -INFINITY, 0xffffffffu };
    if constexpr (VEC) {
        const uint32_t n4 = n_vocab >> 2;
        const float4* __restrict__ r4 = reinterpret_cast<const float4*>(lr);
        for (uint32_t j = threadIdx.x; j < n4; j += kArgmaxThreads) {
            const float4 f = r4[j];
            const uint32_t c0 = j << 2;
            best_consider(b, f.x, c0 + 0u);
            best_consider(b, f.y, c0 + 1u);
            best_consider(b, f.z, c0 + 2u);
            best_consider(b, f.w, c0 + 3u);
        }
        for (uint32_t c = (n4 << 2) + threadIdx.x; c < n_vocab; c += kArgmaxThreads)
            best_consider(b, ldg_f32(lr + c), c);
    } else {
        for (uint32_t c = threadIdx.x; c < n_vocab; c += kArgmaxThreads)
            best_consider(b, ldg_f32(lr + c), c);
    }

#define V20_BEST_XOR(M)                                                                            \
    do {                                                                                           \
        const Best o{ v20_xor_lane<M>(b.v), v20_xor_lane_u32<M>(b.i) };                            \
        b = best_take(b, o);                                                                       \
    } while (0)
    V20_BEST_XOR(32);
    V20_BEST_XOR(16);
    V20_BEST_XOR(8);
    V20_BEST_XOR(4);
    V20_BEST_XOR(2);
    V20_BEST_XOR(1);
#undef V20_BEST_XOR

    const uint32_t lane = threadIdx.x & (kWave - 1);
    const uint32_t wave = threadIdx.x / kWave;
    if (lane == 0) {
        red_v[wave] = b.v;
        red_i[wave] = b.i;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        Best t{ red_v[0], red_i[0] };
#pragma unroll
        for (uint32_t w = 1; w < kArgmaxWaves; ++w) t = best_take(t, Best{ red_v[w], red_i[w] });
        const float x0 = ldg_f32(lr);
        tok[row] = (int32_t)((x0 != x0 || t.i == 0xffffffffu) ? 0u : t.i);
    }
}

/* ================================================================== sample_temp */

__global__ __launch_bounds__(kThreads) void sample_temp_kernel(
    float* __restrict__ lg, const RadSampleParams* __restrict__ pr, uint32_t n_vocab,
    uint32_t lg_ld) {
    const uint32_t row = blockIdx.x;
    const float t = pr[row].temp;
    if (!(t > 0.0f) || t == 1.0f) return;
    const float inv = 1.0f / t;
    float* __restrict__ lr = lg + (size_t)row * lg_ld;
    const uint32_t stride = kThreads * gridDim.y;
    for (uint32_t c = threadIdx.x + blockIdx.y * kThreads; c < n_vocab; c += stride) {
        lr[c] = ldg_f32(lr + c) * inv;
    }
}

/* ================================================================== sample_topk (radix + bitonic) */

/* Wave64 256-bin radix select (4 wave64s cover 256 bins). Skips NaN logits.
 * DESC=true  selects the rank-th largest fkey(row[i]).
 * DESC=false selects the rank-th smallest index i among elements with fkey(row[i]) == gate. */
template <bool DESC>
__device__ uint32_t radix_select(const float* __restrict__ row, uint32_t n, uint32_t gate,
                                 uint32_t rank, uint32_t* hist, uint32_t* scan, uint32_t* wt,
                                 uint32_t* remaining_out, uint32_t* tie_out) {
    const uint32_t t = threadIdx.x;
    const int lane = (int)(t & (kWave - 1));
    const int wave = (int)(t / kWave);
    constexpr int kHistWaves = 256 / kWave; /* 4 wave64s */
    const bool v4 = ((uintptr_t)row & 15u) == 0u;
    uint32_t prefix = 0u, mask = 0u, remaining = rank;

    for (int shift = 24; shift >= 0; shift -= 8) {
        if (t < 256u) hist[t] = 0u;
        __syncthreads();

        auto count = [&](float f, uint32_t i) {
            if (f != f) return;
            const uint32_t key = fkey(f);
            if (!DESC && key != gate) return;
            const uint32_t v = DESC ? key : i;
            if ((v & mask) != prefix) return;
            atomicAdd(&hist[(v >> shift) & 0xffu], 1u);
        };

        if (v4) {
            const uint32_t n4 = n >> 2;
            const float4* __restrict__ r4 = reinterpret_cast<const float4*>(row);
            for (uint32_t j = t; j < n4; j += kTopkThreads) {
                const float4 f = r4[j];
                const uint32_t i0 = j << 2;
                count(f.x, i0 + 0u);
                count(f.y, i0 + 1u);
                count(f.z, i0 + 2u);
                count(f.w, i0 + 3u);
            }
            for (uint32_t i = (n4 << 2) + t; i < n; i += kTopkThreads) count(ldg_f32(row + i), i);
        } else {
            for (uint32_t i = t; i < n; i += kTopkThreads) count(ldg_f32(row + i), i);
        }
        __syncthreads();

        uint32_t x = 0u;
        if (t < 256u) {
            x = DESC ? wave_suffix_u32(hist[t], lane) : wave_prefix_u32(hist[t], lane);
            if (lane == (DESC ? 0 : (int)kWave - 1)) wt[wave] = x;
        }
        __syncthreads();

        if (t < 256u) {
            uint32_t add = 0u;
            if constexpr (DESC) {
#pragma unroll
                for (int w = 0; w < kHistWaves; ++w)
                    if (w > wave) add += wt[w];
            } else {
#pragma unroll
                for (int w = 0; w < kHistWaves; ++w)
                    if (w < wave) add += wt[w];
            }
            scan[t] = x + add;
        }
        __syncthreads();

        if (t < 256u) {
            const uint32_t before = DESC ? (t < 255u ? scan[t + 1] : 0u)
                                         : (t > 0u ? scan[t - 1] : 0u);
            if (scan[t] >= remaining && before < remaining) {
                hist[256] = t;
                hist[257] = before;
            }
        }
        if (t == 0u) {
            const uint32_t total = DESC ? scan[0] : scan[255];
            hist[258] = total;
            if (total < remaining) {
                hist[256] = DESC ? 0u : 255u;
                hist[257] = total;
            }
        }
        __syncthreads();

        /* Fewer than `rank` non-NaN elements in the entire row: take all of them (key > 0). */
        if (DESC && shift == 24 && hist[258] < remaining) {
            *remaining_out = 0u;
            if (tie_out) *tie_out = 0u;
            return 0u;
        }

        const uint32_t b = hist[256], cum = hist[257];
        if (tie_out) *tie_out = hist[b];
        remaining -= cum;
        prefix |= b << shift;
        mask |= 0xffu << shift;
        __syncthreads();
    }

    *remaining_out = remaining;
    return prefix;
}

__global__ __launch_bounds__(kTopkThreads) void sample_topk_kernel(
    const float* __restrict__ lg, const RadSampleParams* __restrict__ pr,
    int32_t* __restrict__ ci, float* __restrict__ cv, uint32_t* __restrict__ pairs,
    uint32_t n_vocab, uint32_t n_cand, uint32_t lg_ld, uint32_t ci_ld, uint32_t cv_ld,
    uint32_t pr_ld, int32_t vocab_off, uint32_t pad) {
    extern __shared__ unsigned long long shared_cand[];
    __shared__ uint32_t hist[260];
    __shared__ uint32_t scan[256];
    __shared__ uint32_t wt[256 / kWave];
    __shared__ uint32_t fill;
    __shared__ float    sh_x0;
    __shared__ unsigned long long lds_u64[kTopkWaves];

    const uint32_t m = blockIdx.x;
    const float* __restrict__ row = lg + (size_t)m * lg_ld;
    int32_t* __restrict__ oi = ci + (size_t)m * ci_ld;
    float*   __restrict__ ov = cv + (size_t)m * cv_ld;
    uint32_t* __restrict__ op = pairs ? pairs + (size_t)m * pr_ld : nullptr;

    const RadSampleParams& sp = pr[m];
    if (sp.flags & RAD_SP_GREEDY) {
        const uint32_t ninf_bits = bits_of(-INFINITY);
        for (uint32_t r = threadIdx.x; r < n_cand; r += kTopkThreads) {
            oi[r] = -1;
            ov[r] = -INFINITY;
            if (op) {
                op[2 * r]     = 0xffffffffu;
                op[2 * r + 1] = ninf_bits;
            }
        }
        return;
    }

    uint32_t k = (uint32_t)(sp.top_k > 0 ? sp.top_k : (int32_t)n_cand);
    if (k > n_cand) k = n_cand;
    if (k > n_vocab) k = n_vocab;

    /* libref topk_next seed rule: a NaN at column 0 yields k identical (0, NaN) entries. */
    if (threadIdx.x == 0u) sh_x0 = ldg_f32(row);
    __syncthreads();
    if (sh_x0 != sh_x0) {
        const uint32_t x0_bits = bits_of(sh_x0);
        const uint32_t ninf_bits = bits_of(-INFINITY);
        for (uint32_t r = threadIdx.x; r < n_cand; r += kTopkThreads) {
            if (r < k) {
                oi[r] = 0;
                ov[r] = sh_x0;
                if (op) {
                    op[2 * r]     = (uint32_t)vocab_off;
                    op[2 * r + 1] = x0_bits;
                }
            } else {
                oi[r] = -1;
                ov[r] = -INFINITY;
                if (op) {
                    op[2 * r]     = 0xffffffffu;
                    op[2 * r + 1] = ninf_bits;
                }
            }
        }
        return;
    }

    uint32_t got = 0u;
    if (k == 1u) {
        unsigned long long best = 0ull;
        const bool v4 = ((uintptr_t)row & 15u) == 0u;
        if (v4) {
            const uint32_t n4 = n_vocab >> 2;
            const float4* __restrict__ r4 = reinterpret_cast<const float4*>(row);
            for (uint32_t j = threadIdx.x; j < n4; j += kTopkThreads) {
                const float4 f = r4[j];
                const uint32_t i0 = j << 2;
                const float fs[4] = { f.x, f.y, f.z, f.w };
#pragma unroll
                for (uint32_t c = 0u; c < 4u; ++c) {
                    if (fs[c] != fs[c]) continue;
                    const unsigned long long e =
                        ((unsigned long long)fkey(fs[c]) << 32) | (unsigned long long)(~(i0 + c));
                    if (e > best) best = e;
                }
            }
            for (uint32_t i = (n4 << 2) + threadIdx.x; i < n_vocab; i += kTopkThreads) {
                const float f = ldg_f32(row + i);
                if (f != f) continue;
                const unsigned long long e =
                    ((unsigned long long)fkey(f) << 32) | (unsigned long long)(~i);
                if (e > best) best = e;
            }
        } else {
            for (uint32_t i = threadIdx.x; i < n_vocab; i += kTopkThreads) {
                const float f = ldg_f32(row + i);
                if (f != f) continue;
                const unsigned long long e =
                    ((unsigned long long)fkey(f) << 32) | (unsigned long long)(~i);
                if (e > best) best = e;
            }
        }
        best = wave_max_u64(best);
        const uint32_t lane = threadIdx.x & (kWave - 1);
        const uint32_t wave = threadIdx.x / kWave;
        if (lane == 0u) lds_u64[wave] = best;
        __syncthreads();
        if (threadIdx.x == 0u) {
            unsigned long long b = lds_u64[0];
#pragma unroll
            for (uint32_t w = 1u; w < kTopkWaves; ++w)
                if (lds_u64[w] > b) b = lds_u64[w];
            shared_cand[0] = b;
        }
        __syncthreads();
        got = shared_cand[0] != 0ull ? 1u : 0u;
    } else {
        uint32_t n_eq = 0u, dummy = 0u, n_tie = 0u;
        const uint32_t T = radix_select<true>(row, n_vocab, 0u, k, hist, scan, wt, &n_eq, &n_tie);
        const uint32_t idx_cut = (n_tie <= n_eq)
                                     ? 0xffffffffu
                                     : radix_select<false>(row, n_vocab, T, n_eq, hist, scan, wt,
                                                           &dummy, &n_tie);

        if (threadIdx.x == 0u) fill = 0u;
        __syncthreads();

        auto collect = [&](float f, uint32_t i) {
            if (f != f) return;
            const uint32_t key = fkey(f);
            if (!(key > T || (key == T && i <= idx_cut))) return;
            const uint32_t slot = atomicAdd(&fill, 1u);
            if (slot < pad)
                shared_cand[slot] = ((unsigned long long)key << 32) | (unsigned long long)(~i);
        };

        if (((uintptr_t)row & 15u) == 0u) {
            const uint32_t n4 = n_vocab >> 2;
            const float4* __restrict__ r4 = reinterpret_cast<const float4*>(row);
            for (uint32_t j = threadIdx.x; j < n4; j += kTopkThreads) {
                const float4 f = r4[j];
                const uint32_t i0 = j << 2;
                collect(f.x, i0 + 0u);
                collect(f.y, i0 + 1u);
                collect(f.z, i0 + 2u);
                collect(f.w, i0 + 3u);
            }
            for (uint32_t i = (n4 << 2) + threadIdx.x; i < n_vocab; i += kTopkThreads)
                collect(ldg_f32(row + i), i);
        } else {
            for (uint32_t i = threadIdx.x; i < n_vocab; i += kTopkThreads)
                collect(ldg_f32(row + i), i);
        }
        __syncthreads();

        got = fill < pad ? fill : pad;
        uint32_t sn = 1u;
        while (sn < got) sn <<= 1;
        for (uint32_t i = got + threadIdx.x; i < sn; i += kTopkThreads) shared_cand[i] = 0ull;
        __syncthreads();

        for (uint32_t sz = 2u; sz <= sn; sz <<= 1) {
            for (uint32_t st = sz >> 1; st > 0u; st >>= 1) {
                for (uint32_t t = threadIdx.x; t < sn; t += kTopkThreads) {
                    const uint32_t partner = t ^ st;
                    if (partner <= t) continue;
                    const bool desc = (t & sz) == 0u;
                    const unsigned long long a = shared_cand[t], b = shared_cand[partner];
                    if (desc ? (a < b) : (a > b)) {
                        shared_cand[t] = b;
                        shared_cand[partner] = a;
                    }
                }
                __syncthreads();
            }
        }
    }

    const uint32_t ninf_bits = bits_of(-INFINITY);
    for (uint32_t r = threadIdx.x; r < n_cand; r += kTopkThreads) {
        const bool live = (r < got) && (r < k) && (shared_cand[r] != 0ull);
        const unsigned long long e = live ? shared_cand[r] : 0ull;
        const uint32_t loc = (uint32_t)(~(uint32_t)(e & 0xffffffffull));
        const float val = live ? ldg_f32(row + loc) : -INFINITY;
        oi[r] = live ? (int32_t)loc : -1;
        ov[r] = val;
        if (op) {
            op[2 * r]     = live ? (uint32_t)((int32_t)loc + vocab_off) : 0xffffffffu;
            op[2 * r + 1] = live ? bits_of(val) : ninf_bits;
        }
    }
}

/* ================================================================== sample_merge_topk */

__global__ __launch_bounds__(kTopkThreads) void sample_merge_topk_kernel(
    const uint32_t* __restrict__ gt, const RadSampleParams* __restrict__ pr,
    int32_t* __restrict__ ci, float* __restrict__ cv, uint32_t n_in, uint32_t n_cand,
    uint32_t gt_ld, uint32_t ci_ld, uint32_t cv_ld, uint32_t pad) {
    extern __shared__ unsigned long long shared_cand[];
    const uint32_t m = blockIdx.x;
    const uint32_t* __restrict__ g = gt + (size_t)m * gt_ld;
    int32_t* __restrict__ oi = ci + (size_t)m * ci_ld;
    float*   __restrict__ ov = cv + (size_t)m * cv_ld;

    const RadSampleParams& sp = pr[m];
    if (sp.flags & RAD_SP_GREEDY) {
        for (uint32_t r = threadIdx.x; r < n_cand; r += kTopkThreads) {
            oi[r] = -1;
            ov[r] = -INFINITY;
        }
        return;
    }

    for (uint32_t j = threadIdx.x; j < pad; j += kTopkThreads) {
        if (j >= n_in) {
            shared_cand[j] = 0ull;
            continue;
        }
        const uint32_t id = ldg_u32(g + 2u * j);
        const float v = float_of(ldg_u32(g + 2u * j + 1u));
        if ((int32_t)id < 0 || v != v) {
            shared_cand[j] = 0ull;
        } else {
            shared_cand[j] = ((unsigned long long)fkey(v) << 32) | (unsigned long long)(~id);
        }
    }
    __syncthreads();

    /* Full bitonic sort from sz = 2 to pad: works for both sorted and unsorted gathered runs. */
    for (uint32_t sz = 2u; sz <= pad; sz <<= 1) {
        for (uint32_t st = sz >> 1; st > 0u; st >>= 1) {
            for (uint32_t t = threadIdx.x; t < pad; t += kTopkThreads) {
                const uint32_t partner = t ^ st;
                if (partner <= t) continue;
                const bool desc = (t & sz) == 0u;
                const unsigned long long a = shared_cand[t], b = shared_cand[partner];
                if (desc ? (a < b) : (a > b)) {
                    shared_cand[t] = b;
                    shared_cand[partner] = a;
                }
            }
            __syncthreads();
        }
    }

    const int32_t tk = sp.top_k;
    const uint32_t keep = (tk > 0 && (uint32_t)tk < n_cand) ? (uint32_t)tk : n_cand;
    for (uint32_t r = threadIdx.x; r < n_cand; r += kTopkThreads) {
        const unsigned long long e = (r < pad && r < keep) ? shared_cand[r] : 0ull;
        if (e == 0ull) {
            oi[r] = -1;
            ov[r] = -INFINITY;
        } else {
            const uint32_t key = (uint32_t)(e >> 32);
            oi[r] = (int32_t)(~(uint32_t)(e & 0xffffffffull));
            ov[r] = fkey_inv(key);
        }
    }
}

/* ================================================================== narrowing stages & pick */

enum { ST_TOPP = 0, ST_MINP = 1, ST_TYPICAL = 2, ST_XTC = 3, ST_PICK = 4 };

template <int STAGE>
__global__ __launch_bounds__(kThreads) void narrow_kernel(
    int32_t* __restrict__ ci_p, float* __restrict__ cv_p, const RadSampleParams* __restrict__ pr,
    int32_t* __restrict__ tok, uint32_t n_cand, uint32_t ci_ld, uint32_t cv_ld) {
    extern __shared__ float smem[];
    __shared__ float    red[kWaves];
    __shared__ int32_t  red_i[kWaves];
    __shared__ float    st[4];
    __shared__ uint32_t su[4];

    const uint32_t row = blockIdx.x;
    const RadSampleParams& sp = pr[row];
    if (sp.flags & RAD_SP_GREEDY) return;

    int32_t* __restrict__ oi = ci_p + (size_t)row * ci_ld;
    float*   __restrict__ ov = cv_p + (size_t)row * cv_ld;

    /* Strict '>' max over live candidates from -INFINITY (keeps NaN out, matches libref). */
    float mine = -INFINITY;
    for (uint32_t i = threadIdx.x; i < n_cand; i += kThreads) {
        if (oi[i] >= 0) {
            const float v = ov[i];
            if (v > mine) mine = v;
        }
    }
    const float mx = block_max<kThreads>(mine, red);
    __syncthreads();
    if (mx == -INFINITY) {
        if constexpr (STAGE == ST_PICK) {
            if (threadIdx.x == 0u) tok[row] = -1;
        }
        return;
    }

    if constexpr (STAGE == ST_MINP) {
        const float p = sp.min_p;
        if (!(p > 0.0f)) return;
        for (uint32_t i = threadIdx.x; i < n_cand; i += kThreads) {
            if (oi[i] < 0) continue;
            const float v = ov[i];
            if (v == mx) continue; /* the maximum always survives */
            if (ref_exp(v - mx) < p) {
                oi[i] = -1;
                ov[i] = -INFINITY;
            }
        }
        return;
    } else {
        float* s_ev = smem;
        for (uint32_t i = threadIdx.x; i < n_cand; i += kThreads)
            s_ev[i] = (oi[i] >= 0) ? ref_exp(ov[i] - mx) : 0.0f;
        __syncthreads();

        if (threadIdx.x == 0u) {
            float sum = 0.0f;
            for (uint32_t i = 0u; i < n_cand; ++i) sum += s_ev[i];
            st[0] = sum > 0.0f ? 1.0f / sum : 0.0f;
        }
        __syncthreads();
        const float inv = st[0];

        if constexpr (STAGE == ST_TOPP) {
            const float p = sp.top_p;
            if (!(p < 1.0f) || !(p > 0.0f)) return;
            if (threadIdx.x == 0u) {
                float cum = 0.0f;
                uint32_t cut = n_cand;
                for (uint32_t i = 0u; i < n_cand; ++i) {
                    if (oi[i] < 0) continue;
                    cum += s_ev[i] * inv;
                    if (cum >= p) {
                        cut = i + 1u;
                        break;
                    }
                }
                su[0] = cut;
            }
            __syncthreads();
            const uint32_t cut = su[0];
            for (uint32_t i = cut + threadIdx.x; i < n_cand; i += kThreads) {
                if (oi[i] >= 0) {
                    oi[i] = -1;
                    ov[i] = -INFINITY;
                }
            }
            return;
        } else if constexpr (STAGE == ST_XTC) {
            const float pq = sp.xtc_probability, th = sp.xtc_threshold;
            if (!(pq > 0.0f) || !(th > 0.0f)) return;
            if (threadIdx.x == 0u)
                su[1] = uniform01(sp.seed ^ RAD_SAMPLE_KEY_XTC, sp.pos) >= pq ? 1u : 0u;
            __syncthreads();
            if (su[1]) return;

            int32_t cnt = 0;
            int32_t last = -1;
            for (uint32_t i = threadIdx.x; i < n_cand; i += kThreads) {
                if (oi[i] < 0) continue;
                if (s_ev[i] * inv >= th) {
                    ++cnt;
                    last = (int32_t)i;
                }
            }
            const int32_t n_above = block_sum_i32<kThreads>(cnt, red_i);
            __syncthreads();
            const int32_t keep = block_max_i32<kThreads>(last, red_i);
            if (n_above < 2) return;
            for (uint32_t i = threadIdx.x; i < n_cand; i += kThreads) {
                if (oi[i] < 0 || (int32_t)i == keep) continue;
                if (s_ev[i] * inv >= th) {
                    oi[i] = -1;
                    ov[i] = -INFINITY;
                }
            }
            return;
        } else if constexpr (STAGE == ST_TYPICAL) {
            const float p = sp.typical_p;
            if (!(p < 1.0f) || !(p > 0.0f)) return;
            float* s_q = smem + n_cand;
            float* s_d = smem + 2u * n_cand;
            for (uint32_t i = threadIdx.x; i < n_cand; i += kThreads) {
                const float q = (oi[i] >= 0) ? s_ev[i] * inv : 0.0f;
                s_q[i] = q;
                s_ev[i] = (q > 0.0f) ? ref_log(q) : 0.0f;
            }
            __syncthreads();
            if (threadIdx.x == 0u) {
                float H = 0.0f;
                for (uint32_t i = 0u; i < n_cand; ++i)
                    if (s_q[i] > 0.0f) H -= s_q[i] * s_ev[i];
                st[1] = H;
            }
            __syncthreads();
            const float H = st[1];
            for (uint32_t i = threadIdx.x; i < n_cand; i += kThreads)
                s_d[i] = (s_q[i] > 0.0f) ? fabsf(-s_ev[i] - H) : 0.0f;
            __syncthreads();

            float cut = INFINITY;
            for (uint32_t c = threadIdx.x; c < n_cand; c += kThreads) {
                if (!(s_q[c] > 0.0f)) continue;
                const float dc = s_d[c];
                float mass = 0.0f;
                for (uint32_t i = 0u; i < n_cand; ++i)
                    if (s_q[i] > 0.0f && s_d[i] <= dc) mass += s_q[i];
                if (mass >= p && dc < cut) cut = dc;
            }
            const float cuth = block_min_f32<kThreads>(cut, red);
            if (cuth == INFINITY) return;
            for (uint32_t i = threadIdx.x; i < n_cand; i += kThreads) {
                if (oi[i] < 0) continue;
                if (!(s_q[i] > 0.0f) || s_d[i] > cuth) {
                    oi[i] = -1;
                    ov[i] = -INFINITY;
                }
            }
            return;
        } else if constexpr (STAGE == ST_PICK) {
            if (threadIdx.x == 0u) {
                const float u = uniform01(sp.seed ^ RAD_SAMPLE_KEY_PICK, sp.pos);
                float cum = 0.0f;
                int32_t chosen = -1, last = -1;
                for (uint32_t i = 0u; i < n_cand; ++i) {
                    const int32_t id = oi[i];
                    if (id < 0) continue;
                    const float v = ov[i];
                    if (v > -INFINITY) last = id;
                    cum += s_ev[i] * inv;
                    if (u < cum) {
                        chosen = id;
                        break;
                    }
                }
                tok[row] = chosen >= 0 ? chosen : last;
            }
            return;
        }
    }
}

/* ================================================================== host helpers */

static inline uint32_t host_pow2(uint32_t v) {
    uint32_t p = 1u;
    while (p < v) p <<= 1;
    return p;
}

static inline int sp_is_word(const RadTensor* t) {
    return t && (t->dtype == RAD_U32 || t->dtype == RAD_I32 || t->dtype == RAD_F32);
}

static inline int sp_is_i32_or_u32(const RadTensor* t) {
    return t && (t->dtype == RAD_I32 || t->dtype == RAD_U32);
}

static inline int params_ok(const RadTensor* t, long long M) {
    if (!v20_has(t)) return RAD_E_INVAL;
    if (!sp_is_word(t)) return RAD_E_DTYPE;
    if (!v20_contig(t)) return RAD_E_STRIDE;
    if (v20_numel(t) * 4 < M * (long long)sizeof(RadSampleParams)) return RAD_E_SHAPE;
    if (!v20_aligned(v20_p(t), 8)) return RAD_E_ALIGN;
    return RAD_OK;
}

static inline int logits_ok(const RadTensor* t) {
    if (!v20_has(t)) return RAD_E_INVAL;
    if (!v20_is_f32(t)) return RAD_E_DTYPE;
    if (!v20_aligned(v20_p(t), 4)) return RAD_E_ALIGN;
    return RAD_OK;
}

static inline int logits_rows(const RadArgs* a, const RadTensor* lg, long long* n_vocab,
                              long long* rows, long long* lg_ld) {
    *n_vocab = v20_geti_or(a, "n_vocab", lg->rank >= 2 ? v20_dim(lg, (int)lg->rank - 1) : 0);
    if (*n_vocab <= 0 || *n_vocab > 0x7fffffffLL) return RAD_E_SHAPE;
    *lg_ld = v20_rows_pitch(lg, *n_vocab, rows);
    if (*lg_ld < 0) return RAD_E_STRIDE;
    if (*rows <= 0 || *rows > 0x7fffffffLL) return RAD_E_SHAPE;
    return RAD_OK;
}

struct CandGeom {
    long long n_cand;
    long long rows;
    long long ci_ld;
    long long cv_ld;
};

static inline int cand_geom_ok(const RadArgs* a, const RadTensor* ci, const RadTensor* cv,
                               const RadTensor* pr, CandGeom* g) {
    if (!v20_has(ci) || !v20_has(cv)) return RAD_E_INVAL;
    if (!sp_is_i32_or_u32(ci)) return RAD_E_DTYPE;
    if (!v20_is_f32(cv)) return RAD_E_DTYPE;
    if (!v20_aligned(v20_p(ci), 4) || !v20_aligned(v20_p(cv), 4)) return RAD_E_ALIGN;

    const long long n_cand = v20_geti_or(a, "n_cand", v20_dim(ci, (int)ci->rank - 1));
    if (n_cand <= 0 || n_cand > (long long)kMaxCand) return RAD_E_SHAPE;

    long long cirows = 0, cvrows = 0;
    const long long ci_ld = v20_rows_pitch(ci, n_cand, &cirows);
    const long long cv_ld = v20_rows_pitch(cv, n_cand, &cvrows);
    if (ci_ld < 0 || cv_ld < 0) return RAD_E_STRIDE;
    if (cirows <= 0 || cirows > 0x7fffffffLL || cvrows < cirows) return RAD_E_SHAPE;
    if (v20_numel(cv) < cirows * n_cand) return RAD_E_SHAPE;

    const int ps = params_ok(pr, cirows);
    if (ps != RAD_OK) return ps;

    g->n_cand = n_cand;
    g->rows   = cirows;
    g->ci_ld  = ci_ld;
    g->cv_ld  = cv_ld;
    return RAD_OK;
}

template <int STAGE>
int narrow_dispatch(const RadArgs* a, RadStream stream, const RadTensor* tok) {
    const RadTensor* ci = v20_opt(a, 0);
    const RadTensor* cv = v20_opt(a, 1);
    const RadTensor* pr = v20_opt(a, 2);
    CandGeom g{};
    const int st = cand_geom_ok(a, ci, cv, pr, &g);
    if (st != RAD_OK) return V20_NO(st);

    int32_t* tok_p = nullptr;
    if constexpr (STAGE == ST_PICK) {
        if (!v20_has(tok)) return V20_NO(RAD_E_INVAL);
        if (!sp_is_i32_or_u32(tok)) return V20_NO(RAD_E_DTYPE);
        if (!v20_contig(tok)) return V20_NO(RAD_E_STRIDE);
        if (!v20_aligned(v20_p(tok), 4)) return V20_NO(RAD_E_ALIGN);
        if (v20_numel(tok) < g.rows) return V20_NO(RAD_E_SHAPE);
        tok_p = static_cast<int32_t*>(v20_wp(tok));
    }

    size_t lds_bytes = 0u;
    if constexpr (STAGE == ST_TOPP || STAGE == ST_XTC || STAGE == ST_PICK)
        lds_bytes = (size_t)g.n_cand * sizeof(float);
    else if constexpr (STAGE == ST_TYPICAL)
        lds_bytes = 3u * (size_t)g.n_cand * sizeof(float);

    hipLaunchKernelGGL(
        (narrow_kernel<STAGE>), dim3((uint32_t)g.rows), dim3(kThreads), lds_bytes,
        reinterpret_cast<hipStream_t>(stream),
        static_cast<int32_t*>(v20_wp(ci)),
        static_cast<float*>(v20_wp(cv)),
        static_cast<const RadSampleParams*>(v20_p(pr)),
        tok_p, (uint32_t)g.n_cand, (uint32_t)g.ci_ld, (uint32_t)g.cv_ld);
    return hipGetLastError() == hipSuccess ? RAD_OK : V20_NO(RAD_E_DEVICE);
}

}  /* namespace */

#define V20_NEED(expr) do { const int _s = (expr); if (_s != RAD_OK) return V20_NO(_s); } while (0)

/* ================================================================== exported C ABI (9 ops) */

extern "C" int v20_rad_sample_argmax(const RadArgs* a, RadStream stream) {
    const RadTensor* lg = v20_opt(a, 0);
    const RadTensor* pr = v20_opt(a, 1);
    const RadTensor* tk = v20_opt(a, 2);
    V20_NEED(logits_ok(lg));
    if (!v20_has(tk)) return V20_NO(RAD_E_INVAL);
    if (!sp_is_i32_or_u32(tk)) return V20_NO(RAD_E_DTYPE);
    if (!v20_contig(tk)) return V20_NO(RAD_E_STRIDE);
    if (!v20_aligned(v20_p(tk), 4)) return V20_NO(RAD_E_ALIGN);

    long long n_vocab = 0, rows = 0, lg_ld = 0;
    V20_NEED(logits_rows(a, lg, &n_vocab, &rows, &lg_ld));
    if (v20_numel(tk) < rows) return V20_NO(RAD_E_SHAPE);
    if (v20_has(pr)) V20_NEED(params_ok(pr, rows));

    const bool vec = v20_aligned(v20_p(lg), 16) && ((lg_ld & 3LL) == 0LL);
    hipStream_t st = reinterpret_cast<hipStream_t>(stream);
    if (vec) {
        hipLaunchKernelGGL(
            (sample_argmax_kernel<true>), dim3((uint32_t)rows), dim3(kArgmaxThreads), 0, st,
            static_cast<const float*>(v20_p(lg)), static_cast<int32_t*>(v20_wp(tk)),
            (uint32_t)n_vocab, (uint32_t)lg_ld);
    } else {
        hipLaunchKernelGGL(
            (sample_argmax_kernel<false>), dim3((uint32_t)rows), dim3(kArgmaxThreads), 0, st,
            static_cast<const float*>(v20_p(lg)), static_cast<int32_t*>(v20_wp(tk)),
            (uint32_t)n_vocab, (uint32_t)lg_ld);
    }
    return hipGetLastError() == hipSuccess ? RAD_OK : V20_NO(RAD_E_DEVICE);
}

extern "C" int v20_rad_sample_temp(const RadArgs* a, RadStream stream) {
    const RadTensor* lg = v20_opt(a, 0);
    const RadTensor* pr = v20_opt(a, 1);
    V20_NEED(logits_ok(lg));
    long long n_vocab = 0, rows = 0, lg_ld = 0;
    V20_NEED(logits_rows(a, lg, &n_vocab, &rows, &lg_ld));
    V20_NEED(params_ok(pr, rows));

    const uint32_t gy = ((uint32_t)n_vocab + kThreads - 1u) / kThreads;
    hipLaunchKernelGGL(
        sample_temp_kernel, dim3((uint32_t)rows, gy > 256u ? 256u : gy), dim3(kThreads), 0,
        reinterpret_cast<hipStream_t>(stream),
        static_cast<float*>(v20_wp(lg)),
        static_cast<const RadSampleParams*>(v20_p(pr)),
        (uint32_t)n_vocab, (uint32_t)lg_ld);
    return hipGetLastError() == hipSuccess ? RAD_OK : V20_NO(RAD_E_DEVICE);
}

extern "C" int v20_rad_sample_topk(const RadArgs* a, RadStream stream) {
    const RadTensor* lg = v20_opt(a, 0);
    const RadTensor* pr = v20_opt(a, 1);
    const RadTensor* ci = v20_opt(a, 2);
    const RadTensor* cv = v20_opt(a, 3);
    const RadTensor* pp = v20_opt(a, 4);
    V20_NEED(logits_ok(lg));
    if (!v20_has(ci) || !v20_has(cv)) return V20_NO(RAD_E_INVAL);
    if (!sp_is_i32_or_u32(ci)) return V20_NO(RAD_E_DTYPE);
    if (!v20_is_f32(cv)) return V20_NO(RAD_E_DTYPE);
    if (!v20_aligned(v20_p(ci), 4) || !v20_aligned(v20_p(cv), 4)) return V20_NO(RAD_E_ALIGN);

    long long n_vocab = 0, rows = 0, lg_ld = 0;
    V20_NEED(logits_rows(a, lg, &n_vocab, &rows, &lg_ld));
    V20_NEED(params_ok(pr, rows));

    const long long n_cand = ci->rank >= 2 ? v20_dim(ci, (int)ci->rank - 1) : v20_numel(ci) / rows;
    if (n_cand <= 0 || n_cand > (long long)kMaxCand) return V20_NO(RAD_E_SHAPE);

    long long cirows = 0, cvrows = 0;
    const long long ci_ld = v20_rows_pitch(ci, n_cand, &cirows);
    const long long cv_ld = v20_rows_pitch(cv, n_cand, &cvrows);
    if (ci_ld < 0 || cv_ld < 0) return V20_NO(RAD_E_STRIDE);
    if (cirows < rows || cvrows < rows || v20_numel(cv) < rows * n_cand) return V20_NO(RAD_E_SHAPE);

    uint32_t* pairs_p = nullptr;
    long long pr_ld = 2 * n_cand;
    if (v20_has(pp)) {
        if (!sp_is_i32_or_u32(pp)) return V20_NO(RAD_E_DTYPE);
        if (!v20_aligned(v20_p(pp), 4)) return V20_NO(RAD_E_ALIGN);
        long long prows = 0;
        pr_ld = v20_rows_pitch(pp, 2 * n_cand, &prows);
        if (pr_ld < 0) return V20_NO(RAD_E_STRIDE);
        if (prows < rows || v20_numel(pp) < rows * 2 * n_cand) return V20_NO(RAD_E_SHAPE);
        pairs_p = static_cast<uint32_t*>(v20_wp(pp));
    }

    const int32_t vocab_off = (int32_t)v20_geti_or(a, "vocab_off", 0);
    const uint32_t pad = host_pow2((uint32_t)n_cand);
    hipLaunchKernelGGL(
        sample_topk_kernel, dim3((uint32_t)rows), dim3(kTopkThreads),
        (size_t)pad * sizeof(unsigned long long), reinterpret_cast<hipStream_t>(stream),
        static_cast<const float*>(v20_p(lg)),
        static_cast<const RadSampleParams*>(v20_p(pr)),
        static_cast<int32_t*>(v20_wp(ci)),
        static_cast<float*>(v20_wp(cv)),
        pairs_p, (uint32_t)n_vocab, (uint32_t)n_cand, (uint32_t)lg_ld, (uint32_t)ci_ld,
        (uint32_t)cv_ld, (uint32_t)pr_ld, vocab_off, pad);
    return hipGetLastError() == hipSuccess ? RAD_OK : V20_NO(RAD_E_DEVICE);
}

extern "C" int v20_rad_sample_merge_topk(const RadArgs* a, RadStream stream) {
    const RadTensor* gt = v20_opt(a, 0);
    const RadTensor* pr = v20_opt(a, 1);
    const RadTensor* ci = v20_opt(a, 2);
    const RadTensor* cv = v20_opt(a, 3);
    if (!v20_has(gt) || !v20_has(pr) || !v20_has(ci) || !v20_has(cv)) return V20_NO(RAD_E_INVAL);
    if (!sp_is_i32_or_u32(gt)) return V20_NO(RAD_E_DTYPE);
    if (!v20_contig(gt)) return V20_NO(RAD_E_STRIDE);
    if (!v20_aligned(v20_p(gt), 4)) return V20_NO(RAD_E_ALIGN);

    CandGeom g{};
    V20_NEED(cand_geom_ok(a, ci, cv, pr, &g));

    const long long per_row = v20_numel(gt) / g.rows;
    const long long n_in = per_row / 2;
    if (per_row <= 0 || (per_row & 1LL) != 0 || n_in <= 0 || n_in > (long long)kMaxCand)
        return V20_NO(RAD_E_SHAPE);

    const uint32_t pad = host_pow2((uint32_t)n_in);
    hipLaunchKernelGGL(
        sample_merge_topk_kernel, dim3((uint32_t)g.rows), dim3(kTopkThreads),
        (size_t)pad * sizeof(unsigned long long), reinterpret_cast<hipStream_t>(stream),
        static_cast<const uint32_t*>(v20_p(gt)),
        static_cast<const RadSampleParams*>(v20_p(pr)),
        static_cast<int32_t*>(v20_wp(ci)),
        static_cast<float*>(v20_wp(cv)),
        (uint32_t)n_in, (uint32_t)g.n_cand, (uint32_t)per_row, (uint32_t)g.ci_ld,
        (uint32_t)g.cv_ld, pad);
    return hipGetLastError() == hipSuccess ? RAD_OK : V20_NO(RAD_E_DEVICE);
}

extern "C" int v20_rad_sample_topp(const RadArgs* a, RadStream stream) {
    return narrow_dispatch<ST_TOPP>(a, stream, nullptr);
}

extern "C" int v20_rad_sample_minp(const RadArgs* a, RadStream stream) {
    return narrow_dispatch<ST_MINP>(a, stream, nullptr);
}

extern "C" int v20_rad_sample_typical(const RadArgs* a, RadStream stream) {
    return narrow_dispatch<ST_TYPICAL>(a, stream, nullptr);
}

extern "C" int v20_rad_sample_xtc(const RadArgs* a, RadStream stream) {
    return narrow_dispatch<ST_XTC>(a, stream, nullptr);
}

extern "C" int v20_rad_sample_pick(const RadArgs* a, RadStream stream) {
    return narrow_dispatch<ST_PICK>(a, stream, v20_opt(a, 3));
}
