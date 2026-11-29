/* v20_sample_pre_f32.hip -- wave64 FP32 sampler pre-filters & logprobs for Vega 20 (MI60, gfx906):
 *   sample_penalties, sample_mask, sample_logprobs, sample_dry, sample_ngram_ban.
 *
 * Strictly wave64 (kWave = 64, 6-stage XOR butterflies 32..1, DPP 4-row prefix/suffix scans,
 * block sizes multiples of 64). Matches libref/ref_sample.cpp arithmetic and edge cases:
 *   - sample_logprobs uses wave64 radix_select + LDS bitonic sort (< 40 VGPRs, no spilling) and
 *     native MI60 1:2 FP64 accumulation for sum(exp(l - max)) with 6-stage wave64 FP64 butterfly.
 *   - sample_penalties, sample_dry, sample_ngram_ban match llama.cpp / libref windowing, tie rules,
 *     and vocab_off sharding; sample_dry uses fast LDS repeat-length caching up to hmax <= 16384
 *     with an unbounded LDS-free fallback above it.
 *   - sample_mask supports shared bitmask planes shorter than M (mask_rows >= 1).
 */
#include "v20_args.h"
#include "v20_common.h"
#include "v20_plugin.h"

#include "rad_sample.h"

#include <cfloat>
#include <cmath>
#include <cstdint>

namespace {

constexpr uint32_t kThreads     = 256;   /* 4 wave64s */
constexpr uint32_t kPreThreads  = 256;   /* 4 wave64s */
constexpr uint32_t kLpThreads   = 1024;  /* 16 wave64s */
constexpr uint32_t kLpWaves     = kLpThreads / kWave;
constexpr uint32_t kMaxLogprobs = 64;
constexpr uint32_t kDryLdsMax   = 16384; /* 32 KiB uint16_t repeat-length cache */

/* ================================================================== device helpers */

__device__ __forceinline__ int32_t ldg_i32(const int32_t* p) {
    return (int32_t)ldg_u32(reinterpret_cast<const uint32_t*>(p));
}

__device__ __forceinline__ uint32_t ldg_u8(const uint8_t* p) {
    return *(const __attribute__((address_space(1))) uint8_t*)p;
}

__device__ __forceinline__ double dexp(double x) { return exp(x); }

/* Bit-exact wave64 6-stage XOR sum of FP64 values (no value-truncating integer casts). */
__device__ __forceinline__ double wave_sum_f64(double d) {
    auto step = [](double x, auto fn) -> double {
        const unsigned long long b = __builtin_bit_cast(unsigned long long, x);
        const unsigned long long o = fn(b);
        return x + __builtin_bit_cast(double, o);
    };
    d = step(d, [](unsigned long long v) { return v20_xor_lane_u64<32>(v); });
    d = step(d, [](unsigned long long v) { return v20_xor_lane_u64<16>(v); });
    d = step(d, [](unsigned long long v) { return v20_xor_lane_u64<8>(v); });
    d = step(d, [](unsigned long long v) { return v20_xor_lane_u64<4>(v); });
    d = step(d, [](unsigned long long v) { return v20_xor_lane_u64<2>(v); });
    d = step(d, [](unsigned long long v) { return v20_xor_lane_u64<1>(v); });
    return d;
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

__device__ __forceinline__ uint32_t fkey(float f) {
    if (f == 0.0f) f = 0.0f;
    const uint32_t u = bits_of(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

/* Inclusive suffix sum across all 64 lanes (4 rows of 16). Mirror of wave_prefix_u32. */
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

__device__ __forceinline__ bool hist_window(const RadSampleParams& sp, int32_t last_n, int64_t hmax,
                                            int64_t* ho_out, int64_t* hl_out) {
    if (last_n == 0) return false;
    int64_t hl = sp.hist_len;
    int64_t ho = sp.hist_off < 0 ? 0 : sp.hist_off;
    if (ho > hmax) ho = hmax;
    if (hl > hmax - ho) hl = hmax - ho;
    if (last_n > 0 && hl > last_n) {
        ho += hl - last_n;
        hl = last_n;
    }
    *ho_out = ho;
    *hl_out = hl;
    return hl > 0;
}

__device__ __forceinline__ float dry_penalty(float multiplier, float base, int64_t e) {
    float pen = multiplier;
    if (base == 1.0f) return pen;
    const float lim = FLT_MAX / base;
    for (int64_t i = 0; i < e; ++i) {
        if (pen > lim) break;
        pen *= base;
    }
    return pen;
}

/* ================================================================== sample_logprobs */

template <bool DESC>
__device__ uint32_t lp_radix_select(const float* __restrict__ row, uint32_t n, uint32_t gate,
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
            for (uint32_t j = t; j < n4; j += kLpThreads) {
                const float4 f = r4[j];
                const uint32_t i0 = j << 2;
                count(f.x, i0 + 0u);
                count(f.y, i0 + 1u);
                count(f.z, i0 + 2u);
                count(f.w, i0 + 3u);
            }
            for (uint32_t i = (n4 << 2) + t; i < n; i += kLpThreads) count(ldg_f32(row + i), i);
        } else {
            for (uint32_t i = t; i < n; i += kLpThreads) count(ldg_f32(row + i), i);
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

__global__ __launch_bounds__(kLpThreads) void sample_logprobs_kernel(
    const float* __restrict__ lg, const RadSampleParams* __restrict__ pr,
    float* __restrict__ st, uint32_t n_vocab, uint32_t k, uint32_t lg_ld, uint32_t st_ld,
    int32_t vocab_off) {
    __shared__ unsigned long long cand[kMaxLogprobs];
    __shared__ unsigned long long lds_u64[kLpWaves];
    __shared__ uint32_t hist[260];
    __shared__ uint32_t scan[256];
    __shared__ uint32_t wt[256 / kWave];
    __shared__ uint32_t fill;
    __shared__ double   red_sum[kLpWaves];

    const uint32_t m = blockIdx.x;
    if (pr && !(pr[m].flags & RAD_SP_LOGPROBS)) return;

    const float* __restrict__ row = lg + (size_t)m * lg_ld;
    float* __restrict__ out = st + (size_t)m * st_ld;
    const uint32_t kk = k < n_vocab ? k : n_vocab;
    const bool v4 = ((uintptr_t)row & 15u) == 0u;

    uint32_t got = 0u;
    if (kk == 1u) {
        unsigned long long best = 0ull;
        if (v4) {
            const uint32_t n4 = n_vocab >> 2;
            const float4* __restrict__ r4 = reinterpret_cast<const float4*>(row);
            for (uint32_t j = threadIdx.x; j < n4; j += kLpThreads) {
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
            for (uint32_t i = (n4 << 2) + threadIdx.x; i < n_vocab; i += kLpThreads) {
                const float f = ldg_f32(row + i);
                if (f != f) continue;
                const unsigned long long e =
                    ((unsigned long long)fkey(f) << 32) | (unsigned long long)(~i);
                if (e > best) best = e;
            }
        } else {
            for (uint32_t i = threadIdx.x; i < n_vocab; i += kLpThreads) {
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
            for (uint32_t w = 1u; w < kLpWaves; ++w)
                if (lds_u64[w] > b) b = lds_u64[w];
            cand[0] = b;
        }
        __syncthreads();
        got = cand[0] != 0ull ? 1u : 0u;
    } else {
        uint32_t n_eq = 0u, dummy = 0u, n_tie = 0u;
        const uint32_t T = lp_radix_select<true>(row, n_vocab, 0u, kk, hist, scan, wt, &n_eq, &n_tie);
        const uint32_t idx_cut = (n_tie <= n_eq)
                                     ? 0xffffffffu
                                     : lp_radix_select<false>(row, n_vocab, T, n_eq, hist, scan, wt,
                                                              &dummy, &n_tie);
        if (threadIdx.x == 0u) fill = 0u;
        __syncthreads();

        auto collect = [&](float f, uint32_t i) {
            if (f != f) return;
            const uint32_t key = fkey(f);
            if (!(key > T || (key == T && i <= idx_cut))) return;
            const uint32_t slot = atomicAdd(&fill, 1u);
            if (slot < kMaxLogprobs)
                cand[slot] = ((unsigned long long)key << 32) | (unsigned long long)(~i);
        };

        if (v4) {
            const uint32_t n4 = n_vocab >> 2;
            const float4* __restrict__ r4 = reinterpret_cast<const float4*>(row);
            for (uint32_t j = threadIdx.x; j < n4; j += kLpThreads) {
                const float4 f = r4[j];
                const uint32_t i0 = j << 2;
                collect(f.x, i0 + 0u);
                collect(f.y, i0 + 1u);
                collect(f.z, i0 + 2u);
                collect(f.w, i0 + 3u);
            }
            for (uint32_t i = (n4 << 2) + threadIdx.x; i < n_vocab; i += kLpThreads)
                collect(ldg_f32(row + i), i);
        } else {
            for (uint32_t i = threadIdx.x; i < n_vocab; i += kLpThreads)
                collect(ldg_f32(row + i), i);
        }
        __syncthreads();

        got = fill < kk ? fill : kk;
        uint32_t sn = 1u;
        while (sn < got) sn <<= 1;
        for (uint32_t i = got + threadIdx.x; i < sn; i += kLpThreads) cand[i] = 0ull;
        __syncthreads();

        for (uint32_t sz = 2u; sz <= sn; sz <<= 1) {
            for (uint32_t stp = sz >> 1; stp > 0u; stp >>= 1) {
                const uint32_t t = threadIdx.x;
                if (t < sn) {
                    const uint32_t partner = t ^ stp;
                    if (partner > t) {
                        const bool desc = (t & sz) == 0u;
                        const unsigned long long a = cand[t], b = cand[partner];
                        if (desc ? (a < b) : (a > b)) {
                            cand[t] = b;
                            cand[partner] = a;
                        }
                    }
                }
                __syncthreads();
            }
        }
    }

    const float mx = (got > 0u) ? ldg_f32(row + (~(uint32_t)(cand[0] & 0xffffffffull))) : -INFINITY;
    const double dmx = (double)mx;
    double s = 0.0;
    if (v4) {
        const uint32_t n4 = n_vocab >> 2;
        const float4* __restrict__ r4 = reinterpret_cast<const float4*>(row);
        for (uint32_t j = threadIdx.x; j < n4; j += kLpThreads) {
            const float4 f = r4[j];
            s += dexp((double)f.x - dmx);
            s += dexp((double)f.y - dmx);
            s += dexp((double)f.z - dmx);
            s += dexp((double)f.w - dmx);
        }
        for (uint32_t i = (n4 << 2) + threadIdx.x; i < n_vocab; i += kLpThreads)
            s += dexp((double)ldg_f32(row + i) - dmx);
    } else {
        for (uint32_t i = threadIdx.x; i < n_vocab; i += kLpThreads)
            s += dexp((double)ldg_f32(row + i) - dmx);
    }

    s = wave_sum_f64(s);
    const uint32_t lane = threadIdx.x & (kWave - 1);
    const uint32_t wave = threadIdx.x / kWave;
    if (lane == 0u) red_sum[wave] = s;
    __syncthreads();

    if (threadIdx.x == 0u) {
        double sum = 0.0;
#pragma unroll
        for (uint32_t w = 0u; w < kLpWaves; ++w) sum += red_sum[w];
        out[0] = mx;
        out[1] = (float)sum;
    }

    for (uint32_t r = threadIdx.x; r < k; r += kLpThreads) {
        const bool live = (r < got) && (cand[r] != 0ull);
        const uint32_t loc = live ? ~(uint32_t)(cand[r] & 0xffffffffull) : 0u;
        out[2u + 2u * r] = live ? (float)((int32_t)loc + vocab_off) : -1.0f;
        out[3u + 2u * r] = live ? ldg_f32(row + loc) : -INFINITY;
    }
}

/* ================================================================== sample_penalties */

__global__ __launch_bounds__(kPreThreads) void sample_penalties_kernel(
    float* __restrict__ lg, const RadSampleParams* __restrict__ pr,
    const int32_t* __restrict__ hist, uint32_t n_vocab, uint32_t lg_ld, uint32_t hmax,
    int32_t voff) {
    const uint32_t row = blockIdx.x;
    const RadSampleParams& sp = pr[row];
    if (!(sp.flags & RAD_SP_PENALTY)) return;
    const float rep = sp.rep_penalty, freq = sp.freq_penalty, pres = sp.pres_penalty;
    if (rep == 1.0f && freq == 0.0f && pres == 0.0f) return;

    int64_t ho = 0, hl = 0;
    if (!hist_window(sp, sp.penalty_last_n, (int64_t)hmax, &ho, &hl)) return;

    const int32_t* __restrict__ hr = hist + (size_t)row * hmax + ho;
    float* __restrict__ lr = lg + (size_t)row * lg_ld;
    for (int64_t i = (int64_t)threadIdx.x; i < hl; i += (int64_t)kPreThreads) {
        const int32_t tok = ldg_i32(hr + i);
        const int64_t col = (int64_t)tok - voff;
        if (tok < 0 || col < 0 || col >= (int64_t)n_vocab) continue;
        bool first = true;
        int64_t count = 0;
        for (int64_t j = 0; j < hl; ++j) {
            if (ldg_i32(hr + j) != tok) continue;
            if (j < i) {
                first = false;
                break;
            }
            ++count;
        }
        if (!first) continue;
        float v = lr[col];
        v = v > 0.0f ? v / rep : v * rep;
        v -= (float)count * freq;
        v -= pres;
        lr[col] = v;
    }
}

/* ================================================================== sample_dry */

/* Fast 2-phase LDS kernel for hmax <= 16384 (<= 32 KiB LDS). */
__global__ __launch_bounds__(kPreThreads) void sample_dry_lds_kernel(
    float* __restrict__ lg, const RadSampleParams* __restrict__ pr,
    const int32_t* __restrict__ hist, const uint8_t* __restrict__ brk, uint32_t n_vocab,
    uint32_t lg_ld, uint32_t hmax, int32_t voff) {
    extern __shared__ uint16_t len[];
    const uint32_t row = blockIdx.x;
    const RadSampleParams& sp = pr[row];
    if (!(sp.flags & RAD_SP_DRY) || !(sp.dry_multiplier > 0.0f)) return;
    const int64_t allowed = sp.dry_allowed_length > 0 ? sp.dry_allowed_length : 2;

    int64_t ho = 0, hl = 0;
    if (!hist_window(sp, sp.dry_penalty_last_n, (int64_t)hmax, &ho, &hl)) return;
    if (hl <= allowed) return;
    const int64_t cap = sp.dry_rep_limit > 0 && sp.dry_rep_limit < hl ? sp.dry_rep_limit : hl;
    if (cap < allowed) return;

    const int32_t* __restrict__ hr = hist + (size_t)row * hmax + ho;
    const uint8_t* __restrict__ br = brk ? brk + (size_t)row * hmax + ho : nullptr;
    float* __restrict__ lr = lg + (size_t)row * lg_ld;

    for (int64_t j = (int64_t)threadIdx.x; j + 1 < hl; j += (int64_t)kPreThreads) {
        const int64_t lim = (j + 1 < cap) ? (j + 1) : cap;
        int64_t m = 0;
        while (m < lim && ldg_i32(hr + (j - m)) == ldg_i32(hr + (hl - 1 - m))) ++m;
        const int32_t next = ldg_i32(hr + j + 1);
        const int64_t col = (int64_t)next - voff;
        const bool skip = (br && ldg_u8(br + j + 1) != 0u) || next < 0 || col < 0 ||
                          col >= (int64_t)n_vocab;
        len[j] = skip ? (uint16_t)0 : (uint16_t)m;
    }
    __syncthreads();

    const float base = sp.dry_base > 0.0f ? sp.dry_base : 1.75f;
    for (int64_t j = (int64_t)threadIdx.x; j + 1 < hl; j += (int64_t)kPreThreads) {
        const int64_t m = (int64_t)len[j];
        if (m < allowed) continue;
        const int32_t next = ldg_i32(hr + j + 1);
        bool rep = true;
        for (int64_t j2 = 0; j2 + 1 < hl; ++j2) {
            if (j2 == j || ldg_i32(hr + j2 + 1) != next) continue;
            const int64_t m2 = (int64_t)len[j2];
            if (m2 > m || (m2 == m && j2 < j)) {
                rep = false;
                break;
            }
        }
        if (!rep) continue;
        const int64_t col = (int64_t)next - voff;
        lr[col] -= dry_penalty(sp.dry_multiplier, base, m - allowed);
    }
}

/* Unbounded LDS-free fallback kernel for hmax > 16384. */
__global__ __launch_bounds__(kPreThreads) void sample_dry_nolim_kernel(
    float* __restrict__ lg, const RadSampleParams* __restrict__ pr,
    const int32_t* __restrict__ hist, const uint8_t* __restrict__ brk, uint32_t n_vocab,
    uint32_t lg_ld, uint32_t hmax, int32_t voff) {
    const uint32_t row = blockIdx.x;
    const RadSampleParams& sp = pr[row];
    if (!(sp.flags & RAD_SP_DRY) || !(sp.dry_multiplier > 0.0f)) return;
    const int64_t allowed = sp.dry_allowed_length > 0 ? sp.dry_allowed_length : 2;

    int64_t ho = 0, hl = 0;
    if (!hist_window(sp, sp.dry_penalty_last_n, (int64_t)hmax, &ho, &hl)) return;
    if (hl <= allowed) return;
    const int64_t cap = sp.dry_rep_limit > 0 && sp.dry_rep_limit < hl ? sp.dry_rep_limit : hl;
    if (cap < allowed) return;

    const int32_t* __restrict__ hr = hist + (size_t)row * hmax + ho;
    const uint8_t* __restrict__ br = brk ? brk + (size_t)row * hmax + ho : nullptr;
    float* __restrict__ lr = lg + (size_t)row * lg_ld;
    const auto tok_at = [&](int64_t i) { return ldg_i32(hr + i); };
    const auto exempt = [&](int64_t i) { return br && ldg_u8(br + i) != 0u; };
    const float base = sp.dry_base > 0.0f ? sp.dry_base : 1.75f;

    for (int64_t j = (int64_t)threadIdx.x; j + 1 < hl; j += (int64_t)kPreThreads) {
        const int64_t lim = (j + 1 < cap) ? (j + 1) : cap;
        int64_t m = 0;
        while (m < lim && tok_at(j - m) == tok_at(hl - 1 - m)) ++m;
        if (m < allowed || exempt(j + 1)) continue;
        const int32_t tok = tok_at(j + 1);
        const int64_t col = (int64_t)tok - voff;
        if (tok < 0 || col < 0 || col >= (int64_t)n_vocab) continue;

        int64_t longest = m;
        bool first = true;
        for (int64_t q = 0; q + 1 < hl; ++q) {
            if (tok_at(q + 1) != tok) continue;
            const int64_t limq = (q + 1 < cap) ? (q + 1) : cap;
            int64_t mq = 0;
            while (mq < limq && tok_at(q - mq) == tok_at(hl - 1 - mq)) ++mq;
            if (mq < allowed || exempt(q + 1)) continue;
            if (mq > longest) longest = mq;
            if (q < j) {
                first = false;
                break;
            }
        }
        if (!first) continue;
        lr[col] -= dry_penalty(sp.dry_multiplier, base, longest - allowed);
    }
}

/* ================================================================== sample_ngram_ban */

__global__ __launch_bounds__(kPreThreads) void sample_ngram_ban_kernel(
    float* __restrict__ lg, const RadSampleParams* __restrict__ pr,
    const int32_t* __restrict__ hist, const int32_t* __restrict__ ngram,
    const uint32_t* __restrict__ wl, uint32_t n_vocab, uint32_t lg_ld, uint32_t hmax,
    uint32_t words, int32_t voff) {
    const uint32_t row = blockIdx.x;
    const RadSampleParams& sp = pr[row];
    const int32_t* __restrict__ nr = ngram + (size_t)row * 2u;
    const int64_t nn = ldg_i32(nr);
    const int64_t win_req = ldg_i32(nr + 1);
    if (nn <= 0) return;

    int64_t ho = 0, hl = 0;
    if (!hist_window(sp, -1, (int64_t)hmax, &ho, &hl)) return;
    if (hl < nn) return;
    const int64_t win = (win_req > 0 && win_req < hl) ? win_req : hl;
    const int64_t search_start = hl - win;
    const int64_t search_end = hl - nn + 1;
    if (search_end <= search_start) return;

    const int32_t* __restrict__ hr = hist + (size_t)row * hmax + ho;
    const uint32_t* __restrict__ wr = wl ? wl + (size_t)row * words : nullptr;
    float* __restrict__ lr = lg + (size_t)row * lg_ld;
    const auto tok_at = [&](int64_t i) { return ldg_i32(hr + i); };
    const auto exempt = [&](int64_t col) {
        if (!wr) return false;
        const uint32_t word = ldg_u32(wr + (col >> 5));
        return ((word >> (uint32_t)(col & 31)) & 1u) != 0u;
    };
    const int64_t plen = nn - 1, p0 = hl - plen;

    for (int64_t idx = search_start + (int64_t)threadIdx.x; idx < search_end;
         idx += (int64_t)kPreThreads) {
        bool match = true;
        for (int64_t j = 0; j < plen; ++j) {
            if (tok_at(idx + j) != tok_at(p0 + j)) {
                match = false;
                break;
            }
        }
        if (!match) continue;
        const int32_t tok = tok_at(idx + plen);
        const int64_t col = (int64_t)tok - voff;
        if (tok < 0 || col < 0 || col >= (int64_t)n_vocab) continue;
        if (exempt(col)) continue;
        lr[col] = -INFINITY;
    }
}

/* ================================================================== sample_mask */

__global__ __launch_bounds__(kThreads) void sample_mask_kernel(
    float* __restrict__ lg, const RadSampleParams* __restrict__ pr,
    const uint32_t* __restrict__ bm, uint32_t n_vocab, uint32_t lg_ld, uint32_t words,
    uint32_t mask_rows) {
    const uint32_t row = blockIdx.x;
    const RadSampleParams& sp = pr[row];
    if (!(sp.flags & RAD_SP_MASK)) return;
    const int64_t mrow = sp.mask_row;
    if (mrow < 0 || (uint64_t)mrow >= mask_rows) return;

    const uint32_t* __restrict__ br = bm + (size_t)mrow * words;
    float* __restrict__ lr = lg + (size_t)row * lg_ld;
    const uint32_t stride = kThreads * gridDim.y;
    for (uint32_t w = threadIdx.x + blockIdx.y * kThreads; w < words; w += stride) {
        const uint32_t bits = ldg_u32(br + w);
        if (bits == 0xffffffffu) continue;
        const uint32_t c0 = w << 5;
        const uint32_t cnt = (n_vocab - c0 < 32u) ? (n_vocab - c0) : 32u;
        if (bits == 0u) {
            for (uint32_t c = 0u; c < cnt; ++c) lr[c0 + c] = -INFINITY;
            continue;
        }
        for (uint32_t c = 0u; c < cnt; ++c)
            if (((bits >> c) & 1u) == 0u) lr[c0 + c] = -INFINITY;
    }
}

/* ================================================================== host helpers */

static inline int sp_is_word(const RadTensor* t) {
    return t && (t->dtype == RAD_U32 || t->dtype == RAD_I32 || t->dtype == RAD_F32);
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

static inline int hist_ok(const RadTensor* t, long long M, long long* hmax) {
    if (!v20_has(t)) return RAD_E_INVAL;
    if (!v20_is_i32(t)) return RAD_E_DTYPE;
    if (!v20_contig(t)) return RAD_E_STRIDE;
    if (!v20_aligned(v20_p(t), 4)) return RAD_E_ALIGN;
    const long long w = v20_numel(t) / M;
    if (w <= 0 || w > 0x7fffffffLL) return RAD_E_SHAPE;
    *hmax = w;
    return RAD_OK;
}

}  /* namespace */

#define V20_NEED(expr) do { const int _s = (expr); if (_s != RAD_OK) return V20_NO(_s); } while (0)

/* ================================================================== exported C ABI (5 ops) */

extern "C" int v20_rad_sample_logprobs(const RadArgs* a, RadStream stream) {
    const RadTensor* lg = v20_opt(a, 0);
    const RadTensor* pr = v20_opt(a, 1);
    const RadTensor* st = v20_opt(a, 2);
    V20_NEED(logits_ok(lg));
    const long long k = v20_geti_or(a, "k", 0);
    if (k <= 0) return V20_NO(RAD_E_SHAPE);
    if (k > (long long)kMaxLogprobs) return V20_NO(RAD_E_UNSUPPORTED);

    long long n_vocab = 0, rows = 0, lg_ld = 0;
    V20_NEED(logits_rows(a, lg, &n_vocab, &rows, &lg_ld));
    if (v20_has(pr)) V20_NEED(params_ok(pr, rows));

    if (!v20_has(st)) return V20_NO(RAD_E_INVAL);
    if (!v20_is_f32(st)) return V20_NO(RAD_E_DTYPE);
    if (!v20_aligned(v20_p(st), 4)) return V20_NO(RAD_E_ALIGN);
    long long srows = 0;
    const long long st_ld = v20_rows_pitch(st, 2 + 2 * k, &srows);
    if (st_ld < 0) return V20_NO(RAD_E_STRIDE);
    if (srows < rows) return V20_NO(RAD_E_SHAPE);

    const int32_t voff = (int32_t)v20_geti_or(a, "vocab_off", 0);
    hipLaunchKernelGGL(
        sample_logprobs_kernel, dim3((uint32_t)rows), dim3(kLpThreads), 0,
        reinterpret_cast<hipStream_t>(stream),
        static_cast<const float*>(v20_p(lg)),
        v20_has(pr) ? static_cast<const RadSampleParams*>(v20_p(pr)) : nullptr,
        static_cast<float*>(v20_wp(st)),
        (uint32_t)n_vocab, (uint32_t)k, (uint32_t)lg_ld, (uint32_t)st_ld, voff);
    return hipGetLastError() == hipSuccess ? RAD_OK : V20_NO(RAD_E_DEVICE);
}

extern "C" int v20_rad_sample_penalties(const RadArgs* a, RadStream stream) {
    const RadTensor* lg = v20_opt(a, 0);
    const RadTensor* pr = v20_opt(a, 1);
    const RadTensor* hi = v20_opt(a, 2);
    V20_NEED(logits_ok(lg));
    long long n_vocab = 0, rows = 0, lg_ld = 0;
    V20_NEED(logits_rows(a, lg, &n_vocab, &rows, &lg_ld));
    V20_NEED(params_ok(pr, rows));
    long long hmax = 0;
    V20_NEED(hist_ok(hi, rows, &hmax));

    const int32_t voff = (int32_t)v20_geti_or(a, "vocab_off", 0);
    hipLaunchKernelGGL(
        sample_penalties_kernel, dim3((uint32_t)rows), dim3(kPreThreads), 0,
        reinterpret_cast<hipStream_t>(stream),
        static_cast<float*>(v20_wp(lg)),
        static_cast<const RadSampleParams*>(v20_p(pr)),
        static_cast<const int32_t*>(v20_p(hi)),
        (uint32_t)n_vocab, (uint32_t)lg_ld, (uint32_t)hmax, voff);
    return hipGetLastError() == hipSuccess ? RAD_OK : V20_NO(RAD_E_DEVICE);
}

extern "C" int v20_rad_sample_dry(const RadArgs* a, RadStream stream) {
    const RadTensor* lg  = v20_opt(a, 0);
    const RadTensor* pr  = v20_opt(a, 1);
    const RadTensor* hi  = v20_opt(a, 2);
    const RadTensor* brk = v20_opt(a, 3);
    V20_NEED(logits_ok(lg));
    long long n_vocab = 0, rows = 0, lg_ld = 0;
    V20_NEED(logits_rows(a, lg, &n_vocab, &rows, &lg_ld));
    V20_NEED(params_ok(pr, rows));
    long long hmax = 0;
    V20_NEED(hist_ok(hi, rows, &hmax));

    const uint8_t* brk_p = nullptr;
    if (v20_has(brk)) {
        if (brk->dtype != RAD_U8 && brk->dtype != RAD_I8 && brk->dtype != RAD_BOOL)
            return V20_NO(RAD_E_DTYPE);
        if (!v20_contig(brk)) return V20_NO(RAD_E_STRIDE);
        if (v20_numel(brk) < rows * hmax) return V20_NO(RAD_E_SHAPE);
        brk_p = static_cast<const uint8_t*>(v20_p(brk));
    }

    const int32_t voff = (int32_t)v20_geti_or(a, "vocab_off", 0);
    hipStream_t st = reinterpret_cast<hipStream_t>(stream);
    if (hmax <= (long long)kDryLdsMax) {
        hipLaunchKernelGGL(
            sample_dry_lds_kernel, dim3((uint32_t)rows), dim3(kPreThreads),
            (size_t)hmax * sizeof(uint16_t), st,
            static_cast<float*>(v20_wp(lg)),
            static_cast<const RadSampleParams*>(v20_p(pr)),
            static_cast<const int32_t*>(v20_p(hi)),
            brk_p, (uint32_t)n_vocab, (uint32_t)lg_ld, (uint32_t)hmax, voff);
    } else {
        hipLaunchKernelGGL(
            sample_dry_nolim_kernel, dim3((uint32_t)rows), dim3(kPreThreads), 0, st,
            static_cast<float*>(v20_wp(lg)),
            static_cast<const RadSampleParams*>(v20_p(pr)),
            static_cast<const int32_t*>(v20_p(hi)),
            brk_p, (uint32_t)n_vocab, (uint32_t)lg_ld, (uint32_t)hmax, voff);
    }
    return hipGetLastError() == hipSuccess ? RAD_OK : V20_NO(RAD_E_DEVICE);
}

extern "C" int v20_rad_sample_ngram_ban(const RadArgs* a, RadStream stream) {
    const RadTensor* lg = v20_opt(a, 0);
    const RadTensor* pr = v20_opt(a, 1);
    const RadTensor* hi = v20_opt(a, 2);
    const RadTensor* ng = v20_opt(a, 3);
    const RadTensor* wl = v20_opt(a, 4);
    V20_NEED(logits_ok(lg));
    long long n_vocab = 0, rows = 0, lg_ld = 0;
    V20_NEED(logits_rows(a, lg, &n_vocab, &rows, &lg_ld));
    V20_NEED(params_ok(pr, rows));
    long long hmax = 0;
    V20_NEED(hist_ok(hi, rows, &hmax));

    if (!v20_has(ng)) return V20_NO(RAD_E_INVAL);
    if (!v20_is_i32(ng)) return V20_NO(RAD_E_DTYPE);
    if (!v20_contig(ng)) return V20_NO(RAD_E_STRIDE);
    if (!v20_aligned(v20_p(ng), 4)) return V20_NO(RAD_E_ALIGN);
    if (v20_numel(ng) < 2 * rows) return V20_NO(RAD_E_SHAPE);

    const long long words = (n_vocab + 31) / 32;
    const uint32_t* wl_p = nullptr;
    if (v20_has(wl)) {
        if (wl->dtype != RAD_I32 && wl->dtype != RAD_U32) return V20_NO(RAD_E_DTYPE);
        if (!v20_contig(wl)) return V20_NO(RAD_E_STRIDE);
        if (!v20_aligned(v20_p(wl), 4)) return V20_NO(RAD_E_ALIGN);
        if (v20_numel(wl) < rows * words) return V20_NO(RAD_E_SHAPE);
        wl_p = static_cast<const uint32_t*>(v20_p(wl));
    }

    const int32_t voff = (int32_t)v20_geti_or(a, "vocab_off", 0);
    hipLaunchKernelGGL(
        sample_ngram_ban_kernel, dim3((uint32_t)rows), dim3(kPreThreads), 0,
        reinterpret_cast<hipStream_t>(stream),
        static_cast<float*>(v20_wp(lg)),
        static_cast<const RadSampleParams*>(v20_p(pr)),
        static_cast<const int32_t*>(v20_p(hi)),
        static_cast<const int32_t*>(v20_p(ng)),
        wl_p, (uint32_t)n_vocab, (uint32_t)lg_ld, (uint32_t)hmax, (uint32_t)words, voff);
    return hipGetLastError() == hipSuccess ? RAD_OK : V20_NO(RAD_E_DEVICE);
}

extern "C" int v20_rad_sample_mask(const RadArgs* a, RadStream stream) {
    const RadTensor* lg = v20_opt(a, 0);
    const RadTensor* pr = v20_opt(a, 1);
    const RadTensor* bm = v20_opt(a, 2);
    V20_NEED(logits_ok(lg));
    long long n_vocab = 0, rows = 0, lg_ld = 0;
    V20_NEED(logits_rows(a, lg, &n_vocab, &rows, &lg_ld));
    V20_NEED(params_ok(pr, rows));

    if (!v20_has(bm)) return V20_NO(RAD_E_INVAL);
    if (bm->dtype != RAD_I32 && bm->dtype != RAD_U32) return V20_NO(RAD_E_DTYPE);
    if (!v20_contig(bm)) return V20_NO(RAD_E_STRIDE);
    if (!v20_aligned(v20_p(bm), 4)) return V20_NO(RAD_E_ALIGN);

    const long long words = (n_vocab + 31) / 32;
    if (words <= 0) return V20_NO(RAD_E_SHAPE);
    /* Bitmask plane may be shorter than M: constrained and unconstrained sequences share it. */
    const long long mask_rows = v20_numel(bm) / words;
    if (mask_rows <= 0 || mask_rows > 0x7fffffffLL) return V20_NO(RAD_E_SHAPE);

    const uint32_t gy = ((uint32_t)words + kThreads - 1u) / kThreads;
    hipLaunchKernelGGL(
        sample_mask_kernel, dim3((uint32_t)rows, gy > 256u ? 256u : gy), dim3(kThreads), 0,
        reinterpret_cast<hipStream_t>(stream),
        static_cast<float*>(v20_wp(lg)),
        static_cast<const RadSampleParams*>(v20_p(pr)),
        static_cast<const uint32_t*>(v20_p(bm)),
        (uint32_t)n_vocab, (uint32_t)lg_ld, (uint32_t)words, (uint32_t)mask_rows);
    return hipGetLastError() == hipSuccess ? RAD_OK : V20_NO(RAD_E_DEVICE);
}
