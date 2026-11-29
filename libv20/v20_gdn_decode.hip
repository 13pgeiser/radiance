/* v20_gdn_decode.hip -- Gated Delta Net (Qwen3.8-27B / Qwen3.5) decode kernels for
 * Vega 20 (MI60, gfx906, strictly wave64, 0 VGPR spills, -ffp-contract=off).
 *
 * Exports four plugin ABI entry points:
 *   v20_rad_gdn_conv_update                -- rolling-window width-4 causal conv + SiLU
 *   v20_rad_gdn_recurrent_update           -- recurrent delta-rule update + optional fused
 *                                             gated RMSNorm + optional i8/fp8 quant epilogue
 *   v20_rad_gdn_conv_recurrent_update      -- fused conv_update + recurrent_update + gated RMSNorm
 *   v20_rad_gdn_conv_recurrent_update_had  -- hot decode kernel: fused conv + recurrent + gated
 *                                             RMSNorm + bf16 round + FWHT-128 + row-major i8
 *                                             quant (group=128 and wide group=256)
 *
 * Architectural notes (gfx906 / wave64):
 *   - Hot recurrent kernel runs 512 threads (8 wave64s) per (seq, V-head): 4 threads per V-row,
 *     32 K-elements/thread striped in 8-element contiguous blocks (64 B in f16 / 128 B in f32 ->
 *     100% coalesced HBM2 cache-line loads/stores).
 *   - State S[128, 128] takes only 32 VGPRs/thread (vs 64+128 in wave32 designs), keeping total
 *     VGPRs well under MI60's 256 VGPR/SIMD limit -> 0 VGPR spills, high occupancy.
 *   - Per-V-row dot products close in 2 DPP instructions (v20_xor_sum<4>) with zero LDS.
 *   - Supports both RAD_F32 and RAD_F16 state caches, both "per_candidate" and "anchor" state
 *     forms (bit-compatible with libref & libr4d), 1D/2D state_idx, padded strides, and cu[0] > 0.
 *   - Race-free conv_state writeback for shared K-head Q/K channels uses a lazily-allocated
 *     zeroed device counter block per (device, stream, out) (just like libr4d; cannot live in
 *     a->scratch because other ops overwrite scratch), so no RadScratchFn hook is required.
 */
#include "v20_common.h"
#include "v20_fwht.h"
#include "v20_args.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <map>
#include <mutex>
#include <type_traits>

namespace {

constexpr int kGdnK     = 128;
constexpr int kGdnV     = 128;
constexpr int kGdnConvW = 4;
constexpr int kGdnConvS = kGdnConvW - 1;
constexpr int kCuMaxT   = 8;

/* Anchor state layout matching abi/rad_gdn_anchor.h, libref, and libr4d:
 *   groups = 4 (32-row groups of V=128)
 *   fstr   = 4 * 128 + 128 + 8 = 648 elements per token record
 *   tmax   = 16 records, shift marker at 16 * 648 = 10368. */
constexpr int kRuTmax    = 16;
constexpr int kRuFstr    = 4 * kGdnK + kGdnV + 8;
constexpr int kRuMarkOff = kRuTmax * kRuFstr;

/* Arrival counters per (device, stream, out):
 *   [0 .. kRuPairCtr)        : (seq, kh) conv_state writeback arrival counters
 *   [kRuPairCtr .. kMaxCtr)  : (seq, hv/2) wide group=256 FWHT pair arrival counters */
constexpr uint32_t kRuPairCtr  = 2048u;
constexpr uint32_t kMaxConvCtr = 4096u;

typedef float    v20_f32x4 __attribute__((ext_vector_type(4)));
typedef _Float16 v20_f16x8 __attribute__((ext_vector_type(8)));

/* ================================================================== arrival counter pool */

struct CtrKey {
    int         dev;
    const void* stream;
    const void* out;
    bool operator<(const CtrKey& o) const {
        if (dev != o.dev) return dev < o.dev;
        if (stream != o.stream) return stream < o.stream;
        return out < o.out;
    }
};

static uint32_t* get_conv_ctr(RadStream stream, const void* out) {
    static std::mutex mu;
    static std::map<CtrKey, uint32_t*> pool;

    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess) return nullptr;
    const CtrKey key{ dev, stream, out };

    {
        std::lock_guard<std::mutex> lk(mu);
        auto it = pool.find(key);
        if (it != pool.end()) return it->second;
    }

    /* Allocate and zero synchronously off-stream so one-time init never injects an extra
     * dispatch into a recorded AQL command stream (which must see identical dispatch counts
     * on first record and every subsequent replay). */
    const size_t bytes = (size_t)kMaxConvCtr * sizeof(uint32_t);
    uint32_t* p = nullptr;
    if (hipMalloc((void**)&p, bytes) != hipSuccess || !p) return nullptr;
    if (hipMemset(p, 0, bytes) != hipSuccess || hipStreamSynchronize(nullptr) != hipSuccess) {
        (void)hipFree(p);
        return nullptr;
    }

    std::lock_guard<std::mutex> lk(mu);
    auto res = pool.emplace(key, p);
    if (!res.second) {
        (void)hipFree(p);
        return res.first->second;
    }
    return p;
}

/* ================================================================== device helpers */

__device__ __forceinline__ int32_t ldg_i32(const int32_t* p) {
    return *(const __attribute__((address_space(1))) int32_t*)p;
}

__device__ __forceinline__ float gdn_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float gdn_silu(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float gdn_act(float z, int kind) {
    const float s = 1.0f / (1.0f + expf(-z));
    return kind ? s : z * s;
}

__device__ __forceinline__ float gdn_softplus(float x, float thr) {
    if (x > thr) return x;
    return (x > 0.0f) ? (x + logf(1.0f + expf(-x))) : logf(1.0f + expf(x));
}

/* IEEE-754 E4M3FN (OCP FP8, bias 7, max 448.0, RTNE) for optional fp8 epilogue. */
__device__ __forceinline__ uint8_t f32_to_e4m3_rtne(float f) {
    if (!(f == f)) return 0x7Fu;
    if (f >  448.0f) f =  448.0f;
    if (f < -448.0f) f = -448.0f;
    const uint32_t u = bits_of(f);
    const uint32_t s = (u >> 24) & 0x80u;
    const uint32_t a = u & 0x7fffffffu;
    if (a < 0x3a800000u) return (uint8_t)s;  /* < 2^-10 rounds to 0 */
    const int e = (int)(a >> 23) - 127;
    uint32_t m = a & 0x7fffffu;
    if (e < -6) {
        const int sh = -6 - e + 20;
        m |= 0x800000u;
        uint32_t q = m >> sh;
        const uint32_t rem  = m & ((1u << sh) - 1u);
        const uint32_t half = 1u << (sh - 1);
        if (rem > half || (rem == half && (q & 1u))) ++q;
        return (uint8_t)(s | q);
    }
    uint32_t fe = (uint32_t)(e + 7);
    uint32_t q  = m >> 20;
    const uint32_t rem = m & 0xfffffu;
    if (rem > 0x80000u || (rem == 0x80000u && (q & 1u))) ++q;
    if (q == 8u) { q = 0u; ++fe; }
    if (fe > 15u || (fe == 15u && q > 6u)) { fe = 15u; q = 6u; }
    return (uint8_t)(s | (fe << 3) | q);
}

template <int ABF16>
__device__ __forceinline__ float gdn_load_ab(const void* p, size_t idx) {
    if constexpr (ABF16) {
        return bf16_to_f32((uint16_t)ldg_u16((const uint16_t*)p + idx));
    } else {
        return ldg_f32((const float*)p + idx);
    }
}

template <typename WT>
__device__ __forceinline__ float gdn_load_tap(const WT* p, size_t idx);

template <>
__device__ __forceinline__ float gdn_load_tap<uint16_t>(const uint16_t* p, size_t idx) {
    return bf16_to_f32((uint16_t)ldg_u16(p + idx));
}

template <>
__device__ __forceinline__ float gdn_load_tap<float>(const float* p, size_t idx) {
    return ldg_f32(p + idx);
}

__device__ __forceinline__ float gdn_load_bias(const void* b, int b_f32, size_t idx) {
    if (!b) return 0.0f;
    return b_f32 ? ldg_f32((const float*)b + idx)
                 : bf16_to_f32((uint16_t)ldg_u16((const uint16_t*)b + idx));
}

template <int SDT> struct RuStateType { using T = float; };
template <>        struct RuStateType<1> { using T = _Float16; };

template <int SDT>
__device__ __forceinline__ void ru_load8(float* d, const typename RuStateType<SDT>::T* p) {
    if constexpr (SDT) {
        const v20_f16x8 v = *(const __attribute__((address_space(1))) v20_f16x8*)p;
#pragma unroll
        for (int e = 0; e < 8; ++e) d[e] = (float)v[e];
    } else {
        const v20_f32x4* q = (const v20_f32x4*)p;
        const v20_f32x4 a = *(const __attribute__((address_space(1))) v20_f32x4*)q;
        const v20_f32x4 b = *(const __attribute__((address_space(1))) v20_f32x4*)(q + 1);
        d[0] = a[0]; d[1] = a[1]; d[2] = a[2]; d[3] = a[3];
        d[4] = b[0]; d[5] = b[1]; d[6] = b[2]; d[7] = b[3];
    }
}

template <int SDT>
__device__ __forceinline__ void ru_store8(typename RuStateType<SDT>::T* p, const float* d) {
    if constexpr (SDT) {
        v20_f16x8 v;
#pragma unroll
        for (int e = 0; e < 8; ++e) v[e] = (_Float16)d[e];
        *(v20_f16x8*)p = v;
    } else {
        v20_f32x4* q = (v20_f32x4*)p;
        q[0] = v20_f32x4{ d[0], d[1], d[2], d[3] };
        q[1] = v20_f32x4{ d[4], d[5], d[6], d[7] };
    }
}

/* ================================================================== host helpers */

static inline int gdn_seqs_of(const RadTensor* cu, int* out) {
    if (!cu || cu->rank != 1 || cu->shape[0] < 2) return RAD_E_SHAPE;
    if (cu->dtype != RAD_I32 && cu->dtype != RAD_U32) return RAD_E_DTYPE;
    if (!v20_contig(cu)) return RAD_E_STRIDE;
    *out = (int)(cu->shape[0] - 1);
    return RAD_OK;
}

static inline int gdn_act_code(const RadArgs* a, const char* key, const char* alt, int dflt) {
    if (const char* s = v20_gets(a, key)) {
        if (!std::strcmp(s, "silu") || !std::strcmp(s, "swish")) return 0;
        if (!std::strcmp(s, "sigmoid")) return 1;
        return -1;
    }
    long long v = 0;
    if (alt && v20_geti(a, alt, &v)) return (v == 0 || v == 1) ? (int)v : -1;
    return dflt;
}

static inline int gdn_state_form(const RadArgs* a) {
    const char* sf = v20_gets(a, "state_form");
    if (!sf || std::strcmp(sf, "per_candidate") == 0) return 0;
    return std::strcmp(sf, "anchor") == 0 ? 1 : -1;
}

/* Row pitch between consecutive tokens for a [T, width] or [T, H, V] (possibly pitched) view. */
static inline long long gdn_token_pitch(const RadTensor* t, long long width) {
    if (!t || t->rank < 1 || width <= 0) return -1;
    if (t->rank == 2 && t->shape[1] == width && t->stride[1] == 1) return t->stride[0];
    if (t->rank >= 2) {
        long long trail = 1;
        for (uint32_t i = 1; i < t->rank; ++i) trail *= t->shape[i];
        if (trail == width) return v20_row_pitch(t);
    }
    return v20_contig(t) ? width : -1;
}

/* ================================================================== 1. gdn_conv_update
 *
 * Wave64 mapping:
 *   - 1 wave64 per 128-dim head unit -> 2 channels/lane (kDpl = 2).
 *   - HPB waves per block (HPB in {1, 2, 4}), grid = (N, (2*Hg + H) / HPB).
 *   - Reads rolling history from conv_state[slot, c, off + 0..2] (off = num_accepted[n] - 1),
 *     convolves with width-4 filter + SiLU -> q/k/v (bf16), rewrites conv_state shifted by 1.
 */
template <int HPB, typename WT>
__global__ __launch_bounds__(HPB * kWave) void gdn_conv_update_kernel(
    const uint16_t* __restrict__ x, int64_t xpitch,
    const WT* __restrict__ wgt,
    const void* __restrict__ bias, int b_f32,
    uint16_t* __restrict__ cstate,
    int64_t cs_seq, int64_t cs_dim, int64_t cs_tok, int state_len_max,
    const int32_t* __restrict__ sidx, int64_t ci_stride,
    const int32_t* __restrict__ nacc,
    uint16_t* __restrict__ q, uint16_t* __restrict__ k, uint16_t* __restrict__ v,
    const int32_t* __restrict__ cu, int H, int Hg) {
    constexpr int kDpl = kGdnK / kWave;  /* 2 channels per lane */
    const int tid  = (int)threadIdx.x;
    const int lane = tid & (kWave - 1);
    const int wave = tid / kWave;
    const int n    = (int)blockIdx.x;

    const int bos  = ldg_i32(cu + n);
    const int slen = ldg_i32(cu + n + 1) - bos;
    if (slen <= 0) return;

    const int slot = sidx ? ldg_i32(sidx + (size_t)n * (size_t)ci_stride) : n;
    if (slot < 0) return;

    const int off = nacc ? (ldg_i32(nacc + n) - 1) : 0;
    const int unit = (int)blockIdx.y * HPB + wave;
    const int d0   = unit * kGdnK + lane * kDpl;

    float wt[kGdnConvW][kDpl];
    float bs[kDpl];
#pragma unroll
    for (int c = 0; c < kDpl; ++c) {
        const size_t ch = (size_t)(d0 + c);
#pragma unroll
        for (int i = 0; i < kGdnConvW; ++i) {
            wt[i][c] = gdn_load_tap<WT>(wgt, ch * (size_t)kGdnConvW + (size_t)i);
        }
        bs[c] = gdn_load_bias(bias, b_f32, ch);
    }

    const uint16_t* const xrow = x + (size_t)bos * (size_t)xpitch + (size_t)d0;
    uint16_t xb0[kCuMaxT], xb1[kCuMaxT];
    const bool xpre = (slen <= kCuMaxT);
#pragma unroll
    for (int t = 0; t < kCuMaxT; ++t) {
        if (xpre && t < slen) {
            const uint16_t* xr = xrow + (size_t)t * (size_t)xpitch;
            xb0[t] = (uint16_t)ldg_u16(xr);
            xb1[t] = (uint16_t)ldg_u16(xr + 1);
        }
    }

    uint16_t* const sp = cstate + (size_t)slot * (size_t)cs_seq + (size_t)d0 * (size_t)cs_dim;
    float win[kGdnConvW][kDpl];
    uint16_t hist[kGdnConvS][kDpl];
    {
        const uint16_t* hp = sp + (size_t)off * (size_t)cs_tok;
#pragma unroll
        for (int i = 0; i < kGdnConvS; ++i) {
#pragma unroll
            for (int c = 0; c < kDpl; ++c) {
                const uint16_t raw = (uint16_t)ldg_u16(hp + (size_t)c * (size_t)cs_dim + (size_t)i * (size_t)cs_tok);
                hist[i][c] = raw;
                win[i][c]  = bf16_to_f32(raw);
            }
        }
    }

    const int region = (unit < Hg) ? 0 : ((unit < 2 * Hg) ? 1 : 2);
    const int head_i = (region == 0) ? unit : ((region == 1) ? (unit - Hg) : (unit - 2 * Hg));
    uint16_t* op = (region == 2)
        ? (v + ((size_t)bos * (size_t)H + (size_t)head_i) * (size_t)kGdnV + (size_t)(lane * kDpl))
        : ((region ? k : q) + ((size_t)bos * (size_t)Hg + (size_t)head_i) * (size_t)kGdnK + (size_t)(lane * kDpl));
    const size_t ostep = (region == 2) ? ((size_t)H * (size_t)kGdnV) : ((size_t)Hg * (size_t)kGdnK);

#define V20_CU_STEP(R0, R1)                                                                        \
    do {                                                                                           \
        win[kGdnConvW - 1][0] = bf16_to_f32((R0));                                                 \
        win[kGdnConvW - 1][1] = bf16_to_f32((R1));                                                 \
        float acc0 = bs[0], acc1 = bs[1];                                                          \
        _Pragma("unroll")                                                                          \
        for (int i = 0; i < kGdnConvW; ++i) {                                                      \
            acc0 += wt[i][0] * win[i][0];                                                          \
            acc1 += wt[i][1] * win[i][1];                                                          \
        }                                                                                          \
        op[0] = f32_to_bf16(gdn_silu(acc0));                                                       \
        op[1] = f32_to_bf16(gdn_silu(acc1));                                                       \
        op += ostep;                                                                               \
        _Pragma("unroll")                                                                          \
        for (int i = 0; i < kGdnConvW - 1; ++i) {                                                  \
            win[i][0] = win[i + 1][0];                                                             \
            win[i][1] = win[i + 1][1];                                                             \
        }                                                                                          \
    } while (0)

    if (xpre) {
#pragma unroll
        for (int t = 0; t < kCuMaxT; ++t) {
            if (t < slen) V20_CU_STEP(xb0[t], xb1[t]);
        }
    } else {
        for (int t = 0; t < slen; ++t) {
            const uint16_t* xr = xrow + (size_t)t * (size_t)xpitch;
            V20_CU_STEP((uint16_t)ldg_u16(xr), (uint16_t)ldg_u16(xr + 1));
        }
    }
#undef V20_CU_STEP

    /* Rewrite rolling window shifted down by 1: hist[1..2], then this step's raw x[0..slen-1]. */
    constexpr int kNh = kGdnConvW - 2;  /* 2 */
#pragma unroll
    for (int c = 0; c < kDpl; ++c) {
        uint16_t* dst = sp + (size_t)c * (size_t)cs_dim;
#pragma unroll
        for (int i = 0; i < kNh; ++i) {
            if (i < state_len_max) dst[(size_t)i * (size_t)cs_tok] = hist[i + 1][c];
        }
        if (xpre) {
#pragma unroll
            for (int t = 0; t < kCuMaxT; ++t) {
                const int idx = t + kNh;
                if (t < slen && idx < state_len_max) {
                    dst[(size_t)idx * (size_t)cs_tok] = (c == 0) ? xb0[t] : xb1[t];
                }
            }
        } else {
            for (int t = 0; t < slen; ++t) {
                const int idx = t + kNh;
                if (idx < state_len_max) {
                    dst[(size_t)idx * (size_t)cs_tok] =
                        (uint16_t)ldg_u16(xrow + (size_t)t * (size_t)xpitch + (size_t)c);
                }
            }
        }
    }
}

/* ================================================================== 2-4. recurrent & fused conv+rec
 *
 * 512 threads (8 wave64s) per (seq n, V-head hv):
 *   - row = tid >> 2 (0..127), seg = tid & 3 (0..3), grp = row >> 5 (0..3, wave-uniform).
 *   - State S[128, 128] held in float h[32] per thread:
 *     h[g * 8 + e] = S[row, g * 32 + seg * 8 + e] for g in 0..3, e in 0..7.
 *   - Normalized q and k staged in LDS s.sq[128], s.sk[128] (bank-conflict-free!).
 *   - CV == 0: unfused gdn_recurrent_update (reads q, k, v from global memory).
 *   - CV == 1 (bf16 conv_w) / CV == 2 (f32 conv_w): fused conv_update in prologue:
 *       tid in [0, 128)   -> Q channels of hk
 *       tid in [128, 256) -> K channels of hk
 *       tid in [256, 384) -> V channels of hv (exclusively owned -> immediate rewrite)
 *       tid in [384, 512) -> stages a, b, and z gate rows
 *     Q/K conv_state rewrite is executed by the last arriving V-head of (n, hk).
 *   - NORM:
 *       0 = no norm, no quant (bf16 o only)
 *       1 = gated RMSNorm + optional FP8 E4M3 quant (group=128)
 *       2 = gated RMSNorm + optional int8 quant (group=128)
 *       3 = gated RMSNorm + bf16 round + FWHT-128 + row-major int8 quant (group=128)
 *       4 = gated RMSNorm + bf16 round + paired FWHT-128 + row-major int8 quant (group=256)
 */
constexpr int kRuThr   = 512;
constexpr int kRuWaves = kRuThr / kWave;  /* 8 */
constexpr int kRuKpt   = 32;              /* K elements per thread */
constexpr int kRotB    = 8;               /* tokens batched per FWHT-128 flush */

struct RuConvArgs {
    const uint16_t* x;
    int64_t         xpitch;
    const void*     w;
    const void*     b;
    int             b_f32;
    uint16_t*       cs;
    int64_t         cs_seq;
    int64_t         cs_dim;
    int64_t         cs_tok;
    int             state_len_max;
    const int32_t*  cidx;
    int64_t         ci_stride;
    uint32_t*       ctr;
};

template <int CV, int NORM>
struct RuSmem {
    float    sq[kGdnK];
    float    sk[kGdnK];
    float    sg_cur;
    float    seg_cur;
    float    sbt_cur;
    float    wsum[kRuWaves];
    float    wmax[kRuWaves];
    uint32_t pair;
    int      cvlast;
    uint16_t srot[NORM == 3 ? kRotB : 1][NORM == 3 ? kGdnV : 1];
    uint16_t cvq[CV ? kCuMaxT * kGdnK : 1];
    uint16_t cvk[CV ? kCuMaxT * kGdnK : 1];
    uint16_t cvv[CV ? kCuMaxT * kGdnV : 1];
    uint16_t cvh[CV ? (kGdnConvS - 1 + kCuMaxT) * 256 : 1];
    float    sab[CV ? 2 * kCuMaxT : 1];
    uint16_t szg[CV ? kCuMaxT * kGdnV : 1];
};

template <int ABF16, int NORM, int ANC, int SDT, int CV>
__global__ __launch_bounds__(kRuThr) void gdn_recurrent_update_kernel(
    const uint16_t* __restrict__ q,
    const uint16_t* __restrict__ k,
    const uint16_t* __restrict__ v,
    const void* __restrict__ av, int64_t a_stride,
    const void* __restrict__ bv, int64_t b_stride,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    typename RuStateType<SDT>::T* __restrict__ state,
    int64_t st_slot, int64_t st_head,
    uint16_t* __restrict__ o,
    uint8_t* __restrict__ oq,
    float* __restrict__ os,
    int64_t oq_pitch, int64_t os_ld,
    const int32_t* __restrict__ cu,
    const int32_t* __restrict__ sidx, int64_t sidx_stride, int sidx_cols,
    const int32_t* __restrict__ naccept,
    const uint16_t* __restrict__ zg, int64_t zg_pitch,
    const float* __restrict__ nw, float neps, int nact,
    int H, int Hg, float scale, float l2_eps, float sp_thr,
    RuConvArgs cv) {
    using ST = typename RuStateType<SDT>::T;
    __shared__ RuSmem<CV, NORM> s;

    const int n    = (int)blockIdx.x;
    const int hv   = (int)blockIdx.y;
    const int tid  = (int)threadIdx.x;
    const int lane = tid & (kWave - 1);
    const int wave = tid / kWave;
    const int row  = tid >> 2;
    const int seg  = tid & 3;
    const int grp  = __builtin_amdgcn_readfirstlane(row >> 5);
    const int G    = H / Hg;
    const int hk   = hv / G;

    const int bos   = ldg_i32(cu + n);
    const int T     = ldg_i32(cu + n + 1) - bos;
    const bool empty = (T <= 0);

    /* Uniform early exits BEFORE any state/conv_state writes or arrival counters. */
    if (empty && !ANC) return;
    if constexpr (CV != 0) {
        if (!empty && T > kCuMaxT) return;
    }

    const int nacc = naccept ? ldg_i32(naccept + n) : 1;

    int sa0 = 0, sa1 = 0, sa2 = 0, sf0 = 0, sf = 0, sf2 = 0;
    int si  = 0;
    if constexpr (ANC) {
        sa0 = ldg_i32(sidx + (size_t)n * (size_t)sidx_stride + 0);
        sa1 = ldg_i32(sidx + (size_t)n * (size_t)sidx_stride + 1);
        sa2 = ldg_i32(sidx + (size_t)n * (size_t)sidx_stride + 2);
        sf0 = ldg_i32(sidx + (size_t)n * (size_t)sidx_stride + 3);
        sf  = ldg_i32(sidx + (size_t)n * (size_t)sidx_stride + 4);
        sf2 = ldg_i32(sidx + (size_t)n * (size_t)sidx_stride + 5);
        if (sa0 < 0 || sa1 < 0 || sa2 < 0 || sf0 < 0 || sf < 0 || sf2 < 0) return;
    } else {
        const int rd  = (nacc > 0) ? (nacc - 1) : 0;
        const int col = (rd < sidx_cols) ? rd : (sidx_cols - 1);
        si = sidx ? ldg_i32(sidx + (size_t)n * (size_t)sidx_stride + (size_t)col) : n;
        if (si < 0) return;
    }

    int cslot = 0;
    if constexpr (CV != 0) {
        if (!empty) {
            cslot = cv.cidx ? ldg_i32(cv.cidx + (size_t)n * (size_t)cv.ci_stride) : n;
            if (cslot < 0) return;
        }
    }

    const float a_log_h = ldg_f32(A_log + hv);
    const float dtb     = ldg_f32(dt_bias + hv);
    const float nwr     = (NORM >= 1 && nw) ? ldg_f32(nw + row) : 1.0f;

    /* ---- Anchor resolution & state load ---- */
    ST* fb  = nullptr;
    ST* fb0 = nullptr;
    ST* fb2 = nullptr;
    bool dup_f = false;
    if constexpr (ANC) {
        fb    = state + (size_t)sf  * (size_t)st_slot + (size_t)hv * (size_t)st_head;
        fb0   = state + (size_t)sf0 * (size_t)st_slot + (size_t)hv * (size_t)st_head;
        fb2   = state + (size_t)sf2 * (size_t)st_slot + (size_t)hv * (size_t)st_head;
        dup_f = (sf0 != sf || sf2 != sf);
        const int m    = (int)((float)fb[kRuMarkOff] + 0.5f) - 1;
        const int mrk  = (m >= 0 && m <= 2) ? m : 1;
        const int acol = 3 - mrk;
        si = ldg_i32(sidx + (size_t)n * (size_t)sidx_stride + (size_t)acol);
    }

    float h[kRuKpt];
    {
        const ST* hp = state + (size_t)si * (size_t)st_slot + (size_t)hv * (size_t)st_head
                     + (size_t)row * (size_t)kGdnK;
#pragma unroll
        for (int g_ = 0; g_ < 4; ++g_) {
            ru_load8<SDT>(&h[g_ * 8], hp + g_ * 32 + seg * 8);
        }
    }

    /* ---- Anchor replay of accepted tokens & anchor publication ---- */
    if constexpr (ANC) {
        for (int t = 0; t < nacc; ++t) {
            const ST* f = fb + (size_t)t * (size_t)kRuFstr;
            const float vv = (float)f[4 * kGdnK + row];
            const float eg = expf((float)f[4 * kGdnK + kGdnV + 2 * grp]);
            const float bt = (float)f[4 * kGdnK + kGdnV + 2 * grp + 1];
            float kk[kRuKpt];
            float dot = 0.0f;
#pragma unroll
            for (int g_ = 0; g_ < 4; ++g_) {
                const int kb = g_ * 32 + seg * 8;
                ru_load8<SDT>(&kk[g_ * 8], f + (size_t)grp * (size_t)kGdnK + (size_t)kb);
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const float hj = h[g_ * 8 + e] * eg;
                    h[g_ * 8 + e] = hj;
                    dot += hj * kk[g_ * 8 + e];
                }
            }
            dot = v20_xor_sum<4>(dot);
            const float u = (vv - dot) * bt;
#pragma unroll
            for (int j = 0; j < kRuKpt; ++j) h[j] += u * kk[j];
        }
        ST* dst = state + (size_t)sa2 * (size_t)st_slot + (size_t)hv * (size_t)st_head
                + (size_t)row * (size_t)kGdnK;
#pragma unroll
        for (int g_ = 0; g_ < 4; ++g_) {
            ru_store8<SDT>(dst + g_ * 32 + seg * 8, &h[g_ * 8]);
        }
        __syncthreads();
        if (tid == 0) {
            fb0[kRuMarkOff] = (ST)1.0f;
            fb[kRuMarkOff]  = (ST)2.0f;
            fb2[kRuMarkOff] = (ST)3.0f;
        }
    }
    if (empty) return;

    /* ---- Fused decode convolution prologue (CV != 0) ----
     *   tid in [0, 128)   : Q channel of hk  (stored to s.cvq, history parked in s.cvh)
     *   tid in [128, 256) : K channel of hk  (stored to s.cvk, history parked in s.cvh)
     *   tid in [256, 384) : V channel of hv  (stored to s.cvv, conv_state rewritten immediately)
     *   tid in [384, 512) : stages a, b -> s.sab and z gate -> s.szg
     */
    uint16_t* spa = nullptr;
    uint32_t arrived = 0u;
    if constexpr (CV != 0) {
        using CWT = typename std::conditional<CV == 2, float, uint16_t>::type;
        const CWT* const cw = (const CWT*)cv.w;
        const int off = naccept ? (nacc - 1) : 0;
        const uint16_t* const xr = cv.x + (size_t)bos * (size_t)cv.xpitch;

        if (tid < 384) {
            int ch;
            uint16_t* cv_dst;
            if (tid < 128) {
                ch = hk * kGdnK + tid;
                cv_dst = s.cvq + tid;
            } else if (tid < 256) {
                ch = (Hg + hk) * kGdnK + (tid - 128);
                cv_dst = s.cvk + (tid - 128);
            } else {
                ch = (2 * Hg + hv) * kGdnV + (tid - 256);
                cv_dst = s.cvv + (tid - 256);
            }

            float wt[kGdnConvW];
#pragma unroll
            for (int i = 0; i < kGdnConvW; ++i) {
                wt[i] = gdn_load_tap<CWT>(cw, (size_t)ch * (size_t)kGdnConvW + (size_t)i);
            }
            const float bs = gdn_load_bias(cv.b, cv.b_f32, (size_t)ch);

            uint16_t cx[kCuMaxT];
#pragma unroll
            for (int t = 0; t < kCuMaxT; ++t) {
                cx[t] = (t < T) ? (uint16_t)ldg_u16(xr + (size_t)t * (size_t)cv.xpitch + (size_t)ch)
                                : 0u;
            }

            uint16_t* sp = cv.cs + (size_t)cslot * (size_t)cv.cs_seq + (size_t)ch * (size_t)cv.cs_dim;
            if (tid < 256) spa = sp;

            uint16_t chist[kGdnConvS];
            float win[kGdnConvW];
#pragma unroll
            for (int i = 0; i < kGdnConvS; ++i) {
                const uint16_t raw = (uint16_t)ldg_u16(sp + (size_t)(off + i) * (size_t)cv.cs_tok);
                chist[i] = raw;
                win[i]   = bf16_to_f32(raw);
            }

#pragma unroll
            for (int t = 0; t < kCuMaxT; ++t) {
                if (t < T) {
                    win[kGdnConvW - 1] = bf16_to_f32(cx[t]);
                    float acc = bs;
#pragma unroll
                    for (int i = 0; i < kGdnConvW; ++i) acc += wt[i] * win[i];
                    cv_dst[t * kGdnK] = f32_to_bf16(gdn_silu(acc));
#pragma unroll
                    for (int i = 0; i < kGdnConvW - 1; ++i) win[i] = win[i + 1];
                }
            }

            if (tid < 256) {
#pragma unroll
                for (int i = 1; i < kGdnConvS; ++i) s.cvh[(i - 1) * 256 + tid] = chist[i];
#pragma unroll
                for (int t = 0; t < kCuMaxT; ++t) {
                    if (t < T) s.cvh[(kGdnConvS - 1 + t) * 256 + tid] = cx[t];
                }
            } else {
                /* V channels are exclusively owned by this V-head -> rewrite immediately. */
                constexpr int kNh = kGdnConvW - 2;
#pragma unroll
                for (int i = 0; i < kNh; ++i) {
                    if (i < cv.state_len_max) sp[(size_t)i * (size_t)cv.cs_tok] = chist[i + 1];
                }
#pragma unroll
                for (int t = 0; t < kCuMaxT; ++t) {
                    const int idx = t + kNh;
                    if (t < T && idx < cv.state_len_max) sp[(size_t)idx * (size_t)cv.cs_tok] = cx[t];
                }
            }
        } else {
            const int lt = tid - 384;  /* 0..127 */
            if (lt < 2 * T) {
                s.sab[lt] = (lt < T)
                    ? gdn_load_ab<ABF16>(av, (size_t)(bos + lt) * (size_t)a_stride + (size_t)hv)
                    : gdn_load_ab<ABF16>(bv, (size_t)(bos + lt - T) * (size_t)b_stride + (size_t)hv);
            }
            if (zg) {
#pragma unroll
                for (int t = 0; t < kCuMaxT; ++t) {
                    if (t < T) {
                        s.szg[t * kGdnV + lt] = (uint16_t)ldg_u16(
                            zg + (size_t)(bos + t) * (size_t)zg_pitch + (size_t)hv * (size_t)kGdnV + (size_t)lt);
                    }
                }
            }
        }

        __syncthreads();
        if (G > 1 && tid == 0) {
            arrived = __hip_atomic_fetch_add(cv.ctr + (size_t)n * (size_t)Hg + (size_t)hk,
                                             1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        }
    }

    const float alog = expf(a_log_h);

    /* ---- Main recurrent token loop ---- */
    for (int t = 0; t < T; ++t) {
        const int tok = bos + t;

        /* Step 1: Wave 0 L2-norms q (* scale), Wave 1 L2-norms k, thread 128 computes g/eg/bt. */
        if (wave == 0) {
            const uint16_t* qp = CV
                ? (s.cvq + t * kGdnK + lane * 2)
                : (q + ((size_t)tok * (size_t)Hg + (size_t)hk) * (size_t)kGdnK + (size_t)(lane * 2));
            const float q0 = bf16_to_f32(CV ? qp[0] : (uint16_t)ldg_u16(qp));
            const float q1 = bf16_to_f32(CV ? qp[1] : (uint16_t)ldg_u16(qp + 1));
            const float sq = wave_sum(q0 * q0 + q1 * q1);
            const float qs = (1.0f / sqrtf(sq + l2_eps)) * scale;
            s.sq[lane * 2 + 0] = q0 * qs;
            s.sq[lane * 2 + 1] = q1 * qs;
        } else if (wave == 1) {
            const uint16_t* kp = CV
                ? (s.cvk + t * kGdnK + lane * 2)
                : (k + ((size_t)tok * (size_t)Hg + (size_t)hk) * (size_t)kGdnK + (size_t)(lane * 2));
            const float k0 = bf16_to_f32(CV ? kp[0] : (uint16_t)ldg_u16(kp));
            const float k1 = bf16_to_f32(CV ? kp[1] : (uint16_t)ldg_u16(kp + 1));
            const float sk = wave_sum(k0 * k0 + k1 * k1);
            const float ks = 1.0f / sqrtf(sk + l2_eps);
            s.sk[lane * 2 + 0] = k0 * ks;
            s.sk[lane * 2 + 1] = k1 * ks;
        } else if (tid == 128) {
            const float ra = CV ? s.sab[t]     : gdn_load_ab<ABF16>(av, (size_t)tok * (size_t)a_stride + (size_t)hv);
            const float rb = CV ? s.sab[T + t] : gdn_load_ab<ABF16>(bv, (size_t)tok * (size_t)b_stride + (size_t)hv);
            const float g_ = -alog * gdn_softplus(ra + dtb, sp_thr);
            s.sg_cur  = g_;
            s.seg_cur = expf(g_);
            s.sbt_cur = gdn_sigmoid(rb);
        }
        __syncthreads();

        /* Step 2: Decay state and compute dot = (exp(g) * S) k. */
        const float eg = s.seg_cur;
        const float bt = s.sbt_cur;
        float dot = 0.0f;
#pragma unroll
        for (int g_ = 0; g_ < 4; ++g_) {
            const int kb = g_ * 32 + seg * 8;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float hj = h[g_ * 8 + e] * eg;
                h[g_ * 8 + e] = hj;
                dot += hj * s.sk[kb + e];
            }
        }
        dot = v20_xor_sum<4>(dot);

        const float vraw = bf16_to_f32(CV
            ? s.cvv[t * kGdnV + row]
            : (uint16_t)ldg_u16(v + ((size_t)tok * (size_t)H + (size_t)hv) * (size_t)kGdnV + (size_t)row));
        const float u = (vraw - dot) * bt;

        /* Step 3: Under anchor state, record token t's replay factors. */
        if constexpr (ANC) {
            ST* f  = fb  + (size_t)t * (size_t)kRuFstr;
            ST* f0 = fb0 + (size_t)t * (size_t)kRuFstr;
            ST* f2 = fb2 + (size_t)t * (size_t)kRuFstr;
            if ((row & 31) == 0) {
#pragma unroll
                for (int g_ = 0; g_ < 4; ++g_) {
                    const int kb = g_ * 32 + seg * 8;
                    float kn[8];
#pragma unroll
                    for (int e = 0; e < 8; ++e) kn[e] = s.sk[kb + e];
                    const size_t koff = (size_t)grp * (size_t)kGdnK + (size_t)kb;
                    ru_store8<SDT>(f + koff, kn);
                    if (dup_f) {
                        ru_store8<SDT>(f0 + koff, kn);
                        ru_store8<SDT>(f2 + koff, kn);
                    }
                }
                if (seg == 0) {
                    const float gv = s.sg_cur;
                    const size_t goff = (size_t)(4 * kGdnK + kGdnV + 2 * grp);
                    f[goff]     = (ST)gv;
                    f[goff + 1] = (ST)bt;
                    if (dup_f) {
                        f0[goff]     = (ST)gv;
                        f0[goff + 1] = (ST)bt;
                        f2[goff]     = (ST)gv;
                        f2[goff + 1] = (ST)bt;
                    }
                }
            }
            if (seg == 0) {
                const size_t voff = (size_t)(4 * kGdnK + row);
                f[voff] = (ST)vraw;
                if (dup_f) {
                    f0[voff] = (ST)vraw;
                    f2[voff] = (ST)vraw;
                }
            }
        }

        /* Step 4: Rank-1 state update S += u k^T and output projection on = S q. */
        float on = 0.0f;
#pragma unroll
        for (int g_ = 0; g_ < 4; ++g_) {
            const int kb = g_ * 32 + seg * 8;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float hj = h[g_ * 8 + e] + u * s.sk[kb + e];
                h[g_ * 8 + e] = hj;
                on += hj * s.sq[kb + e];
            }
        }
        on = v20_xor_sum<4>(on);

        /* Step 5: Optional fused gated RMSNorm (plain w, no +1) + bf16 store + quant epilogue. */
        if constexpr (NORM >= 1) {
            float sq = (seg == 0) ? (on * on) : 0.0f;
            sq = wave_sum(sq);
            if (lane == 0) s.wsum[wave] = sq;
            __syncthreads();
            float tot = s.wsum[0] + s.wsum[1] + s.wsum[2] + s.wsum[3]
                      + s.wsum[4] + s.wsum[5] + s.wsum[6] + s.wsum[7];
            const float sc = 1.0f / sqrtf(tot * (1.0f / (float)kGdnV) + neps);
            if (seg == 0) {
                float r = on * sc * nwr;
                if (zg) {
                    const uint16_t zr = CV
                        ? s.szg[t * kGdnV + row]
                        : (uint16_t)ldg_u16(zg + (size_t)tok * (size_t)zg_pitch
                                            + (size_t)hv * (size_t)kGdnV + (size_t)row);
                    r *= gdn_act(bf16_to_f32(zr), nact);
                }
                on = r;
            }
        }

        const uint16_t ob = f32_to_bf16(on);
        if (seg == 0) o[((size_t)tok * (size_t)H + (size_t)hv) * (size_t)kGdnV + (size_t)row] = ob;

        if constexpr (NORM == 3) {
            /* Round gated RMSNorm output to bf16 FIRST, then FWHT-128 -> amax/127 -> i8 RTNE. */
            if (oq) {
                const int tb = t & (kRotB - 1);
                if (seg == 0) s.srot[tb][row] = ob;
                if (tb == kRotB - 1 || t == T - 1) {
                    __syncthreads();
                    if (wave <= tb) {
                        const int rtok = tok - tb + wave;
                        float rv[2] = {
                            bf16_to_f32(s.srot[wave][2 * lane + 0]),
                            bf16_to_f32(s.srot[wave][2 * lane + 1])
                        };
                        v20_fwht128_wave64(rv, lane);
                        float m = fmaxf(fabsf(rv[0]), fabsf(rv[1]));
                        m = wave_max(m);
                        const float qs = (m > 0.0f) ? (m * (1.0f / 127.0f)) : 1.0f;
                        if (lane == 0) os[(size_t)rtok * (size_t)os_ld + (size_t)hv] = qs;
                        const float inv = 1.0f / qs;
                        int8_t* dst = (int8_t*)oq + (size_t)rtok * (size_t)oq_pitch
                                    + (size_t)hv * (size_t)kGdnV + (size_t)(2 * lane);
                        dst[0] = f32_to_i8_sym_rtne(rv[0] * inv);
                        dst[1] = f32_to_i8_sym_rtne(rv[1] * inv);
                    }
                    __syncthreads();
                }
            }
        } else if constexpr (NORM == 1 || NORM == 2) {
            if (oq) {
                const float ov = bf16_to_f32(ob);
                float mv = (seg == 0) ? fabsf(ov) : 0.0f;
                mv = wave_max(mv);
                if (lane == 0) s.wmax[wave] = mv;
                __syncthreads();
                const float m01 = fmaxf(fmaxf(s.wmax[0], s.wmax[1]), fmaxf(s.wmax[2], s.wmax[3]));
                const float m23 = fmaxf(fmaxf(s.wmax[4], s.wmax[5]), fmaxf(s.wmax[6], s.wmax[7]));
                const float amax = fmaxf(m01, m23);
                const float top  = (NORM == 2) ? 127.0f : 448.0f;
                const float qs   = (amax > 0.0f) ? (amax * (1.0f / top)) : 1.0f;
                if (tid == 0) os[(size_t)tok * (size_t)os_ld + (size_t)hv] = qs;
                if (seg == 0) {
                    const float inv = 1.0f / qs;
                    const size_t qoff = (size_t)tok * (size_t)oq_pitch
                                      + (size_t)hv * (size_t)kGdnV + (size_t)row;
                    if constexpr (NORM == 2) {
                        ((int8_t*)oq)[qoff] = f32_to_i8_sym_rtne(ov * inv);
                    } else {
                        oq[qoff] = f32_to_e4m3_rtne(ov * inv);
                    }
                }
                __syncthreads();
            }
        }

        if constexpr (NORM == 0) {
            if (t + 1 < T) __syncthreads();
        } else if constexpr (NORM == 4) {
            if (t + 1 < T) __syncthreads();
        } else {
            /* NORM 1/2 with !oq, or NORM 3 mid-batch: ensure all threads read s.wsum before
             * next iteration writes s.sq/s.sk/s.wsum. */
            if (!oq && t + 1 < T) __syncthreads();
        }

        /* Step 6: Under per_candidate, write this candidate token's updated state slot. */
        if constexpr (!ANC) {
            const int col = (t < sidx_cols) ? t : (sidx_cols - 1);
            const int so  = sidx ? ldg_i32(sidx + (size_t)n * (size_t)sidx_stride + (size_t)col) : n;
            if (so >= 0) {
                ST* dst = state + (size_t)so * (size_t)st_slot + (size_t)hv * (size_t)st_head
                        + (size_t)row * (size_t)kGdnK;
#pragma unroll
                for (int g_ = 0; g_ < 4; ++g_) {
                    ru_store8<SDT>(dst + g_ * 32 + seg * 8, &h[g_ * 8]);
                }
            }
        }
    }

    /* ---- Wide group=256 paired FWHT-128 epilogue (NORM == 4) ---- */
    if constexpr (NORM == 4) {
        if (oq) {
            __syncthreads();
            __threadfence();
            uint32_t* const pc = cv.ctr + kRuPairCtr + (size_t)n * (size_t)(H / 2) + (size_t)(hv >> 1);
            if (tid == 0) {
                s.pair = __hip_atomic_fetch_add(pc, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
            }
            __syncthreads();
            if (s.pair == 1u) {
                if (tid == 0) {
                    __hip_atomic_store(pc, 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
                }
                __threadfence();
                const int hp = hv & ~1;
                for (int t = 0; t < T; ++t) {
                    const int tok = bos + t;
                    float rv[2] = { 0.0f, 0.0f };
                    if (wave < 2) {
                        /* Volatile global loads emit GLC on gfx906, bypassing L1 to read partner
                         * workgroup's flushed bf16 output from coherent L2. */
                        const volatile uint16_t* src =
                            o + ((size_t)tok * (size_t)H + (size_t)(hp + wave)) * (size_t)kGdnV
                              + (size_t)(2 * lane);
                        rv[0] = bf16_to_f32(src[0]);
                        rv[1] = bf16_to_f32(src[1]);
                        v20_fwht128_wave64(rv, lane);
                        float m = wave_max(fmaxf(fabsf(rv[0]), fabsf(rv[1])));
                        if (lane == 0) s.wmax[wave] = m;
                    }
                    __syncthreads();
                    if (wave < 2) {
                        const float m  = fmaxf(s.wmax[0], s.wmax[1]);
                        const float qs = (m > 0.0f) ? (m * (1.0f / 127.0f)) : 1.0f;
                        if (tid == 0) os[(size_t)tok * (size_t)os_ld + (size_t)(hp >> 1)] = qs;
                        const float inv = 1.0f / qs;
                        int8_t* dst = (int8_t*)oq + (size_t)tok * (size_t)oq_pitch
                                    + (size_t)(hp + wave) * (size_t)kGdnV + (size_t)(2 * lane);
                        dst[0] = f32_to_i8_sym_rtne(rv[0] * inv);
                        dst[1] = f32_to_i8_sym_rtne(rv[1] * inv);
                    }
                    __syncthreads();
                }
            }
        }
    }

    /* ---- Fused conv_state writeback for shared K-head Q and K channels (CV != 0) ---- */
    if constexpr (CV != 0) {
        if (G > 1) {
            if (tid == 0) {
                s.cvlast = (arrived == (uint32_t)(G - 1)) ? 1 : 0;
                if (s.cvlast) {
                    __hip_atomic_store(cv.ctr + (size_t)n * (size_t)Hg + (size_t)hk,
                                       0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
                }
            }
            __syncthreads();
            if (!s.cvlast) return;
        }
        if (tid < 256) {
            constexpr int kNh = kGdnConvW - 2;  /* 2 */
#pragma unroll
            for (int i = 0; i < kNh; ++i) {
                if (i < cv.state_len_max) {
                    spa[(size_t)i * (size_t)cv.cs_tok] = s.cvh[i * 256 + tid];
                }
            }
#pragma unroll
            for (int t = 0; t < kCuMaxT; ++t) {
                const int idx = t + kNh;
                if (t < T && idx < cv.state_len_max) {
                    spa[(size_t)idx * (size_t)cv.cs_tok] = s.cvh[(kNh + t) * 256 + tid];
                }
            }
        }
    }
}

/* ================================================================== launch dispatchers */

static int launch_recurrent_unfused(
    const void* q, const void* k, const void* v,
    const void* av, int64_t a_stride, const void* bv, int64_t b_stride, int ab_is_bf16,
    const void* alog, const void* dtb,
    void* state, int64_t st_slot, int64_t st_head,
    void* o, void* oq, void* os, int64_t oq_pitch, int64_t os_ld,
    const void* cu, const void* sidx, int64_t sidx_stride, int sidx_cols,
    const void* nacc, const void* zg, int64_t zg_pitch, const void* nw,
    float neps, int nact, int N, int H, int Hg,
    float scale, float l2_eps, float sp_thr, int state_fp16, int norm_mode, bool anc,
    hipStream_t hs) {
    const dim3 grid((uint32_t)N, (uint32_t)H);
    const dim3 blk((uint32_t)kRuThr);
    const RuConvArgs empty_cv{};

#define V20_RU_LAUNCH(AB, NM, ANCC, SDTC)                                                          \
    hipLaunchKernelGGL((gdn_recurrent_update_kernel<AB, NM, ANCC, SDTC, 0>), grid, blk, 0, hs,     \
                       (const uint16_t*)q, (const uint16_t*)k, (const uint16_t*)v,                 \
                       av, a_stride, bv, b_stride,                                                 \
                       (const float*)alog, (const float*)dtb,                                      \
                       (RuStateType<SDTC>::T*)state, st_slot, st_head,                             \
                       (uint16_t*)o, (uint8_t*)oq, (float*)os, oq_pitch, os_ld,                    \
                       (const int32_t*)cu, (const int32_t*)sidx, sidx_stride, sidx_cols,           \
                       (const int32_t*)nacc, (const uint16_t*)zg, zg_pitch,                        \
                       (const float*)nw, neps, nact, H, Hg, scale, l2_eps, sp_thr, empty_cv)
#define V20_RU_NM(AB, ANCC, SDTC)                                                                  \
    do {                                                                                           \
        if (norm_mode == 2)      V20_RU_LAUNCH(AB, 2, ANCC, SDTC);                                 \
        else if (norm_mode == 1) V20_RU_LAUNCH(AB, 1, ANCC, SDTC);                                 \
        else                     V20_RU_LAUNCH(AB, 0, ANCC, SDTC);                                 \
    } while (0)
#define V20_RU_AB(ANCC, SDTC)                                                                      \
    do {                                                                                           \
        if (ab_is_bf16) V20_RU_NM(1, ANCC, SDTC);                                                  \
        else            V20_RU_NM(0, ANCC, SDTC);                                                  \
    } while (0)
#define V20_RU_ANC(SDTC)                                                                           \
    do {                                                                                           \
        if (anc) V20_RU_AB(1, SDTC);                                                               \
        else     V20_RU_AB(0, SDTC);                                                               \
    } while (0)

    if (state_fp16) V20_RU_ANC(1);
    else            V20_RU_ANC(0);

#undef V20_RU_ANC
#undef V20_RU_AB
#undef V20_RU_NM
#undef V20_RU_LAUNCH
    return hipGetLastError() == hipSuccess ? RAD_OK : V20_NO(RAD_E_DEVICE);
}

static int launch_conv_recurrent(
    const RuConvArgs& cv, bool w_f32,
    const void* av, int64_t a_stride, const void* bv, int64_t b_stride, int ab_is_bf16,
    const void* alog, const void* dtb,
    void* state, int64_t st_slot, int64_t st_head,
    void* o, void* oq, void* os, int64_t oq_pitch, int64_t os_ld,
    const void* cu, const void* sidx, int64_t sidx_stride, int sidx_cols,
    const void* nacc, const void* zg, int64_t zg_pitch, const void* nw,
    float neps, int nact, int N, int H, int Hg,
    float scale, float l2_eps, float sp_thr, int state_fp16, int norm_mode, bool anc,
    hipStream_t hs) {
    const dim3 grid((uint32_t)N, (uint32_t)H);
    const dim3 blk((uint32_t)kRuThr);

#define V20_CR_LAUNCH(AB, NM, ANCC, SDTC, CVC)                                                     \
    hipLaunchKernelGGL((gdn_recurrent_update_kernel<AB, NM, ANCC, SDTC, CVC>), grid, blk, 0, hs,   \
                       nullptr, nullptr, nullptr,                                                  \
                       av, a_stride, bv, b_stride,                                                 \
                       (const float*)alog, (const float*)dtb,                                      \
                       (RuStateType<SDTC>::T*)state, st_slot, st_head,                             \
                       (uint16_t*)o, (uint8_t*)oq, (float*)os, oq_pitch, os_ld,                    \
                       (const int32_t*)cu, (const int32_t*)sidx, sidx_stride, sidx_cols,           \
                       (const int32_t*)nacc, (const uint16_t*)zg, zg_pitch,                        \
                       (const float*)nw, neps, nact, H, Hg, scale, l2_eps, sp_thr, cv)
#define V20_CR_NM(AB, ANCC, SDTC, CVC)                                                             \
    do {                                                                                           \
        if (norm_mode == 4)      V20_CR_LAUNCH(AB, 4, ANCC, SDTC, CVC);                            \
        else if (norm_mode == 3) V20_CR_LAUNCH(AB, 3, ANCC, SDTC, CVC);                            \
        else if (norm_mode == 2) V20_CR_LAUNCH(AB, 2, ANCC, SDTC, CVC);                            \
        else                     V20_CR_LAUNCH(AB, 1, ANCC, SDTC, CVC);                            \
    } while (0)
#define V20_CR_AB(ANCC, SDTC, CVC)                                                                 \
    do {                                                                                           \
        if (ab_is_bf16) V20_CR_NM(1, ANCC, SDTC, CVC);                                             \
        else            V20_CR_NM(0, ANCC, SDTC, CVC);                                             \
    } while (0)
#define V20_CR_ANC(SDTC, CVC)                                                                      \
    do {                                                                                           \
        if (anc) V20_CR_AB(1, SDTC, CVC);                                                          \
        else     V20_CR_AB(0, SDTC, CVC);                                                          \
    } while (0)
#define V20_CR_SDT(CVC)                                                                            \
    do {                                                                                           \
        if (state_fp16) V20_CR_ANC(1, CVC);                                                        \
        else            V20_CR_ANC(0, CVC);                                                        \
    } while (0)

    if (w_f32) V20_CR_SDT(2);
    else       V20_CR_SDT(1);

#undef V20_CR_SDT
#undef V20_CR_ANC
#undef V20_CR_AB
#undef V20_CR_NM
#undef V20_CR_LAUNCH
    return hipGetLastError() == hipSuccess ? RAD_OK : V20_NO(RAD_E_DEVICE);
}

/* Shared ABI entry point for gdn_conv_recurrent_update and gdn_conv_recurrent_update_had. */
enum {
    OPD_CR_X = 0, OPD_CR_CW, OPD_CR_CB, OPD_CR_CSTATE, OPD_CR_CIDX, OPD_CR_A, OPD_CR_B,
    OPD_CR_ALOG, OPD_CR_DTB, OPD_CR_STATE, OPD_CR_SIDX, OPD_CR_NACC, OPD_CR_CU, OPD_CR_Z,
    OPD_CR_NORMW, OPD_CR_O, OPD_CR_OQ, OPD_CR_OS
};

static int gdn_conv_recurrent_entry(const RadArgs* a, RadStream stream, bool had) {
    const RadTensor* x     = v20_opt(a, OPD_CR_X);
    const RadTensor* cw    = v20_opt(a, OPD_CR_CW);
    const RadTensor* cb    = v20_opt(a, OPD_CR_CB);
    const RadTensor* cst   = v20_opt(a, OPD_CR_CSTATE);
    const RadTensor* cidx  = v20_opt(a, OPD_CR_CIDX);
    const RadTensor* ta    = v20_opt(a, OPD_CR_A);
    const RadTensor* tb    = v20_opt(a, OPD_CR_B);
    const RadTensor* alog  = v20_opt(a, OPD_CR_ALOG);
    const RadTensor* dtb   = v20_opt(a, OPD_CR_DTB);
    const RadTensor* state = v20_opt(a, OPD_CR_STATE);
    const RadTensor* sidx  = v20_opt(a, OPD_CR_SIDX);
    const RadTensor* nacc  = v20_opt(a, OPD_CR_NACC);
    const RadTensor* cu    = v20_opt(a, OPD_CR_CU);
    const RadTensor* z     = v20_opt(a, OPD_CR_Z);
    const RadTensor* nw    = v20_opt(a, OPD_CR_NORMW);
    const RadTensor* o     = v20_opt(a, OPD_CR_O);
    const RadTensor* oq    = v20_opt(a, OPD_CR_OQ);
    const RadTensor* os    = v20_opt(a, OPD_CR_OS);

    if (!x || !cw || !cst || !cidx || !ta || !tb || !alog || !dtb || !state || !sidx || !cu ||
        !z || !nw || !o)
        return V20_NO(RAD_E_INVAL);
    if ((oq != nullptr) != (os != nullptr)) return V20_NO(RAD_E_INVAL);
    if (had && (!oq || !v20_is_i8(oq))) return V20_NO(RAD_E_INVAL);

    if (x->rank < 2 || cst->rank != 3 || o->rank != 3 || ta->rank != 2 || tb->rank != 2)
        return V20_NO(RAD_E_SHAPE);
    if (state->rank < 2 || sidx->rank < 1 || cidx->rank < 1) return V20_NO(RAD_E_SHAPE);

    int N = 0;
    const int rc = gdn_seqs_of(cu, &N);
    if (rc != RAD_OK) return V20_NO(rc);
    if (sidx->shape[0] < N || cidx->shape[0] < N) return V20_NO(RAD_E_SHAPE);

    const long long T = o->shape[0];
    const long long H = o->shape[1];
    const long long V = o->shape[2];
    const long long K = v20_geti_or(a, "head_k", kGdnK);
    if (T <= 0 || K != kGdnK || V != kGdnV || v20_geti_or(a, "head_v", kGdnV) != kGdnV)
        return V20_NO(RAD_E_UNSUPPORTED);
    if (x->shape[0] < T) return V20_NO(RAD_E_SHAPE);

    const long long conv_dim = x->shape[x->rank - 1];
    if (H <= 0 || conv_dim <= H * V || (conv_dim - H * V) % (2 * K) != 0)
        return V20_NO(RAD_E_SHAPE);
    const long long Hg = (conv_dim - H * V) / (2 * K);
    if (Hg <= 0 || H % Hg != 0) return V20_NO(RAD_E_SHAPE);
    const long long nhv = v20_geti_or(a, "n_head_v", 0);
    if (nhv > 0 && nhv != H) return V20_NO(RAD_E_SHAPE);

    if ((long long)N * Hg > (long long)kRuPairCtr) return V20_NO(RAD_E_UNSUPPORTED);
    const long long qgrp = v20_geti_or(a, "group", kGdnV);
    const bool wide = had && (qgrp == 2 * kGdnV);
    if (qgrp != kGdnV && !wide) return V20_NO(RAD_E_UNSUPPORTED);
    if (wide && ((H & 1) != 0 || (long long)N * (H / 2) > (long long)kRuPairCtr))
        return V20_NO(RAD_E_UNSUPPORTED);

    if (v20_geti_or(a, "conv_width", kGdnConvW) != kGdnConvW) return V20_NO(RAD_E_UNSUPPORTED);
    const long long mql = cst->shape[2] - (kGdnConvW - 2);
    if (mql < 1) return V20_NO(RAD_E_SHAPE);
    if (mql > kCuMaxT) return V20_NO(RAD_E_UNSUPPORTED);

    const long long xpitch = v20_row_pitch(x);
    if (xpitch < 0) return V20_NO(RAD_E_STRIDE);
    if (!v20_contig(cw) || !v20_contig(o) || !v20_contig(alog) || !v20_contig(dtb) ||
        !v20_contig(nw))
        return V20_NO(RAD_E_STRIDE);
    if (cb && !v20_contig(cb)) return V20_NO(RAD_E_STRIDE);

    const long long a_stride = v20_row_pitch(ta);
    const long long b_stride = v20_row_pitch(tb);
    if (a_stride < 0 || b_stride < 0) return V20_NO(RAD_E_STRIDE);
    if (ta->dtype != tb->dtype) return V20_NO(RAD_E_DTYPE);
    int ab_is_bf16 = 1;
    if (v20_is_bf16(ta)) ab_is_bf16 = 1;
    else if (v20_is_f32(ta)) ab_is_bf16 = 0;
    else return V20_NO(RAD_E_DTYPE);

    if (!v20_is_bf16(x) || !v20_is_bf16(cst) || !v20_is_bf16(o) || !v20_is_bf16(z))
        return V20_NO(RAD_E_DTYPE);
    if (!v20_is_f32(alog) || !v20_is_f32(dtb) || !v20_is_f32(nw)) return V20_NO(RAD_E_DTYPE);
    if (!v20_is_bf16(cw) && !v20_is_f32(cw)) return V20_NO(RAD_E_DTYPE);
    if (cb && !v20_is_bf16(cb) && !v20_is_f32(cb)) return V20_NO(RAD_E_DTYPE);
    if (!v20_is_f32(state) && !v20_is_f16(state)) return V20_NO(RAD_E_DTYPE);
    if (sidx->dtype != RAD_I32 && sidx->dtype != RAD_U32) return V20_NO(RAD_E_DTYPE);
    if (cidx->dtype != RAD_I32 && cidx->dtype != RAD_U32) return V20_NO(RAD_E_DTYPE);
    if (nacc && nacc->dtype != RAD_I32 && nacc->dtype != RAD_U32) return V20_NO(RAD_E_DTYPE);
    if (sidx->stride[sidx->rank - 1] != 1) return V20_NO(RAD_E_STRIDE);

    const long long st_slot = state->stride[0];
    const long long st_head = state->stride[1];
    if (state->rank >= 4 && (state->stride[state->rank - 1] != 1 ||
                             state->stride[state->rank - 2] != K))
        return V20_NO(RAD_E_STRIDE);
    if (!v20_aligned(state->data, 16) || (st_slot & 7) != 0 || (st_head & 7) != 0)
        return V20_NO(RAD_E_ALIGN);

    const int anc = gdn_state_form(a);
    if (anc < 0) return V20_NO(RAD_E_UNSUPPORTED);
    const int sidx_cols = (sidx->rank >= 2) ? (int)sidx->shape[1] : 1;
    if (anc && sidx_cols < 6) return V20_NO(RAD_E_SHAPE);
    if (anc && (long long)kRuMarkOff + 1 > st_head) return V20_NO(RAD_E_SHAPE);

    long long oq_pitch = 0, os_ld = 0;
    if (oq) {
        if (oq->dtype != RAD_I8 && oq->dtype != RAD_F8E4M3) return V20_NO(RAD_E_DTYPE);
        if (!v20_is_f32(os)) return V20_NO(RAD_E_DTYPE);
        oq_pitch = gdn_token_pitch(oq, H * V);
        os_ld    = gdn_token_pitch(os, wide ? (H / 2) : H);
        if (oq_pitch < 0 || os_ld < 0) return V20_NO(RAD_E_STRIDE);
    }

    const long long z_pitch = gdn_token_pitch(z, H * V);
    if (z_pitch < 0) return V20_NO(RAD_E_STRIDE);

    const float scale  = (float)v20_getf(a, "scale", 1.0);
    const float thr    = (float)v20_getf(a, "softplus_thr", 20.0);
    const float neps   = (float)v20_getf(a, "eps", 1e-6);
    const float l2_eps = (float)v20_getf(a, "l2_eps", 1e-6);
    const int nact     = gdn_act_code(a, "act", "norm_act", 0);
    if (nact < 0) return V20_NO(RAD_E_INVAL);

    uint32_t* ctr = get_conv_ctr(stream, o->data);
    if (!ctr) return V20_NO(RAD_E_NOMEM);

    RuConvArgs cv{};
    cv.x             = (const uint16_t*)x->data;
    cv.xpitch        = (int64_t)xpitch;
    cv.w             = cw->data;
    cv.b             = cb ? cb->data : nullptr;
    cv.b_f32         = (cb && v20_is_f32(cb)) ? 1 : 0;
    cv.cs            = (uint16_t*)cst->data;
    cv.cs_seq        = (int64_t)cst->stride[0];
    cv.cs_dim        = (int64_t)cst->stride[1];
    cv.cs_tok        = (int64_t)cst->stride[2];
    cv.state_len_max = (int)cst->shape[2];
    cv.cidx          = (const int32_t*)cidx->data;
    cv.ci_stride     = (int64_t)cidx->stride[0];
    cv.ctr           = ctr;

    const int norm_mode = wide ? 4 : (had ? 3 : ((oq && v20_is_i8(oq)) ? 2 : 1));
    return launch_conv_recurrent(
        cv, v20_is_f32(cw) != 0,
        ta->data, (int64_t)a_stride, tb->data, (int64_t)b_stride, ab_is_bf16,
        alog->data, dtb->data,
        state->data, (int64_t)st_slot, (int64_t)st_head,
        o->data, oq ? oq->data : nullptr, os ? os->data : nullptr,
        (int64_t)oq_pitch, (int64_t)os_ld,
        cu->data, sidx->data, (int64_t)sidx->stride[0], sidx_cols,
        nacc ? nacc->data : nullptr, z->data, (int64_t)z_pitch, nw->data,
        neps, nact, N, (int)H, (int)Hg, scale, l2_eps, thr,
        v20_is_f16(state) ? 1 : 0, norm_mode, anc != 0, (hipStream_t)stream);
}

}  /* namespace */

/* ================================================================== plugin ABI entry points */

enum { CUP_X = 0, CUP_W, CUP_B, CUP_CSTATE, CUP_SIDX, CUP_NACC, CUP_CU, CUP_Q, CUP_K, CUP_V };

extern "C" int v20_rad_gdn_conv_update(const RadArgs* a, RadStream stream) {
    const RadTensor* x    = v20_opt(a, CUP_X);
    const RadTensor* w    = v20_opt(a, CUP_W);
    const RadTensor* b    = v20_opt(a, CUP_B);
    const RadTensor* cst  = v20_opt(a, CUP_CSTATE);
    const RadTensor* sidx = v20_opt(a, CUP_SIDX);
    const RadTensor* nacc = v20_opt(a, CUP_NACC);
    const RadTensor* cu   = v20_opt(a, CUP_CU);
    const RadTensor* q    = v20_opt(a, CUP_Q);
    const RadTensor* k    = v20_opt(a, CUP_K);
    const RadTensor* v    = v20_opt(a, CUP_V);

    if (!x || !w || !cst || !cu || !q || !k || !v) return V20_NO(RAD_E_INVAL);
    if (x->rank < 2 || cst->rank != 3 || q->rank != 3 || k->rank != 3 || v->rank != 3)
        return V20_NO(RAD_E_SHAPE);
    if (sidx && sidx->rank < 1) return V20_NO(RAD_E_SHAPE);

    int N = 0;
    const int rc = gdn_seqs_of(cu, &N);
    if (rc != RAD_OK) return V20_NO(rc);

    const long long xpitch = v20_row_pitch(x);
    if (xpitch < 0) return V20_NO(RAD_E_STRIDE);
    if (!v20_contig(q) || !v20_contig(k) || !v20_contig(v) || !v20_contig(w))
        return V20_NO(RAD_E_STRIDE);
    if (b && !v20_contig(b)) return V20_NO(RAD_E_STRIDE);

    const long long T  = q->shape[0];
    const long long Hg = q->shape[1];
    const long long K  = q->shape[2];
    const long long H  = v->shape[1];
    const long long V  = v->shape[2];
    if (T <= 0 || K != kGdnK || V != kGdnV) return V20_NO(RAD_E_UNSUPPORTED);
    if (H <= 0 || Hg <= 0 || H % Hg != 0) return V20_NO(RAD_E_SHAPE);
    if (k->shape[0] != T || k->shape[1] != Hg || k->shape[2] != K || v->shape[0] != T)
        return V20_NO(RAD_E_SHAPE);

    const long long width = v20_geti_or(a, "conv_width", kGdnConvW);
    if (width != kGdnConvW) return V20_NO(RAD_E_UNSUPPORTED);
    const long long state_len_max = cst->shape[2];
    if (state_len_max < kGdnConvS) return V20_NO(RAD_E_SHAPE);

    if (!v20_is_bf16(x) || !v20_is_bf16(cst) || !v20_is_bf16(q) || !v20_is_bf16(k) || !v20_is_bf16(v))
        return V20_NO(RAD_E_DTYPE);
    if (!v20_is_bf16(w) && !v20_is_f32(w)) return V20_NO(RAD_E_DTYPE);
    if (b && !v20_is_bf16(b) && !v20_is_f32(b)) return V20_NO(RAD_E_DTYPE);
    if (sidx && sidx->dtype != RAD_I32 && sidx->dtype != RAD_U32) return V20_NO(RAD_E_DTYPE);
    if (nacc && nacc->dtype != RAD_I32 && nacc->dtype != RAD_U32) return V20_NO(RAD_E_DTYPE);

    const int units = (int)(2 * Hg + H);
    int hpb = 4;
    while (hpb > 1 && (Hg % hpb != 0 || H % hpb != 0)) hpb >>= 1;
    while (hpb > 1 && (long long)N * (units / hpb) < 256) hpb >>= 1;

    const dim3 grid((uint32_t)N, (uint32_t)(units / hpb));
    const dim3 blk((uint32_t)(hpb * kWave));
    const hipStream_t hs = (hipStream_t)stream;
    const int b_f32 = (b && v20_is_f32(b)) ? 1 : 0;

#define V20_CU_LAUNCH(P, WT)                                                                       \
    hipLaunchKernelGGL((gdn_conv_update_kernel<P, WT>), grid, blk, 0, hs,                          \
                       (const uint16_t*)x->data, (int64_t)xpitch, (const WT*)w->data,              \
                       b ? b->data : nullptr, b_f32,                                               \
                       (uint16_t*)cst->data, (int64_t)cst->stride[0], (int64_t)cst->stride[1],     \
                       (int64_t)cst->stride[2], (int)state_len_max,                                \
                       sidx ? (const int32_t*)sidx->data : nullptr,                                \
                       sidx ? (int64_t)sidx->stride[0] : 0,                                        \
                       nacc ? (const int32_t*)nacc->data : nullptr,                                \
                       (uint16_t*)q->data, (uint16_t*)k->data, (uint16_t*)v->data,                 \
                       (const int32_t*)cu->data, (int)H, (int)Hg)
#define V20_CU_SWITCH(WT)                                                                          \
    do {                                                                                           \
        if (hpb == 4)      V20_CU_LAUNCH(4, WT);                                                   \
        else if (hpb == 2) V20_CU_LAUNCH(2, WT);                                                   \
        else               V20_CU_LAUNCH(1, WT);                                                   \
    } while (0)

    if (v20_is_f32(w)) V20_CU_SWITCH(float);
    else               V20_CU_SWITCH(uint16_t);

#undef V20_CU_SWITCH
#undef V20_CU_LAUNCH
    return hipGetLastError() == hipSuccess ? RAD_OK : V20_NO(RAD_E_DEVICE);
}

/* ------------------------------------------------------------------ recurrent update */

enum {
    OPD_RU_Q = 0, OPD_RU_K, OPD_RU_V, OPD_RU_A, OPD_RU_B, OPD_RU_ALOG, OPD_RU_DTB,
    OPD_RU_STATE, OPD_RU_SIDX, OPD_RU_NACC, OPD_RU_CU, OPD_RU_Z, OPD_RU_NORMW,
    OPD_RU_O, OPD_RU_OQ, OPD_RU_OS
};

extern "C" int v20_rad_gdn_recurrent_update(const RadArgs* a, RadStream stream) {
    const RadTensor* q     = v20_opt(a, OPD_RU_Q);
    const RadTensor* k     = v20_opt(a, OPD_RU_K);
    const RadTensor* v     = v20_opt(a, OPD_RU_V);
    const RadTensor* ta    = v20_opt(a, OPD_RU_A);
    const RadTensor* tb    = v20_opt(a, OPD_RU_B);
    const RadTensor* alog  = v20_opt(a, OPD_RU_ALOG);
    const RadTensor* dtb   = v20_opt(a, OPD_RU_DTB);
    const RadTensor* state = v20_opt(a, OPD_RU_STATE);
    const RadTensor* sidx  = v20_opt(a, OPD_RU_SIDX);
    const RadTensor* nacc  = v20_opt(a, OPD_RU_NACC);
    const RadTensor* cu    = v20_opt(a, OPD_RU_CU);
    const RadTensor* z     = v20_opt(a, OPD_RU_Z);
    const RadTensor* nw    = v20_opt(a, OPD_RU_NORMW);
    const RadTensor* o     = v20_opt(a, OPD_RU_O);
    const RadTensor* oq    = v20_opt(a, OPD_RU_OQ);
    const RadTensor* os    = v20_opt(a, OPD_RU_OS);

    if (!q || !k || !v || !ta || !tb || !alog || !dtb || !state || !cu || !o)
        return V20_NO(RAD_E_INVAL);
    if (q->rank != 3 || k->rank != 3 || v->rank != 3 || o->rank != 3) return V20_NO(RAD_E_SHAPE);
    if (state->rank < 2 || ta->rank != 2 || tb->rank != 2) return V20_NO(RAD_E_SHAPE);
    if (sidx && sidx->rank < 1) return V20_NO(RAD_E_SHAPE);

    int N = 0;
    const int rc = gdn_seqs_of(cu, &N);
    if (rc != RAD_OK) return V20_NO(rc);
    if (sidx && sidx->shape[0] < N) return V20_NO(RAD_E_SHAPE);

    const long long a_stride = v20_row_pitch(ta);
    const long long b_stride = v20_row_pitch(tb);
    if (a_stride < 0 || b_stride < 0) return V20_NO(RAD_E_STRIDE);
    if (!v20_contig(q) || !v20_contig(k) || !v20_contig(v) || !v20_contig(o) ||
        !v20_contig(alog) || !v20_contig(dtb))
        return V20_NO(RAD_E_STRIDE);
    if (nw && !v20_contig(nw)) return V20_NO(RAD_E_STRIDE);

    const long long T  = q->shape[0];
    const long long Hg = q->shape[1];
    const long long K  = q->shape[2];
    const long long H  = v->shape[1];
    const long long V  = v->shape[2];
    if (T <= 0 || K != kGdnK || V != kGdnV) return V20_NO(RAD_E_UNSUPPORTED);
    if (H <= 0 || Hg <= 0 || H % Hg != 0) return V20_NO(RAD_E_SHAPE);
    if (k->shape[0] != T || k->shape[1] != Hg || k->shape[2] != K) return V20_NO(RAD_E_SHAPE);
    if (v->shape[0] != T || o->shape[0] != T || o->shape[1] != H || o->shape[2] != V)
        return V20_NO(RAD_E_SHAPE);
    const long long nhv = v20_geti_or(a, "n_head_v", 0);
    if (nhv > 0 && nhv != H) return V20_NO(RAD_E_SHAPE);

    if (!v20_is_bf16(q) || !v20_is_bf16(k) || !v20_is_bf16(v) || !v20_is_bf16(o))
        return V20_NO(RAD_E_DTYPE);
    if (z && !v20_is_bf16(z)) return V20_NO(RAD_E_DTYPE);
    if (!v20_is_f32(state) && !v20_is_f16(state)) return V20_NO(RAD_E_DTYPE);
    if (!v20_is_f32(alog) || !v20_is_f32(dtb)) return V20_NO(RAD_E_DTYPE);
    if (nw && !v20_is_f32(nw)) return V20_NO(RAD_E_DTYPE);
    if (ta->dtype != tb->dtype) return V20_NO(RAD_E_DTYPE);
    int ab_is_bf16 = 1;
    if (v20_is_bf16(ta)) ab_is_bf16 = 1;
    else if (v20_is_f32(ta)) ab_is_bf16 = 0;
    else return V20_NO(RAD_E_DTYPE);
    if (sidx && sidx->dtype != RAD_I32 && sidx->dtype != RAD_U32) return V20_NO(RAD_E_DTYPE);
    if (sidx && sidx->stride[sidx->rank - 1] != 1) return V20_NO(RAD_E_STRIDE);
    if (nacc && nacc->dtype != RAD_I32 && nacc->dtype != RAD_U32) return V20_NO(RAD_E_DTYPE);

    const long long st_slot = state->stride[0];
    const long long st_head = state->stride[1];
    if (state->rank >= 4 && (state->stride[state->rank - 1] != 1 ||
                             state->stride[state->rank - 2] != K))
        return V20_NO(RAD_E_STRIDE);
    if (!v20_aligned(state->data, 16) || (st_slot & 7) != 0 || (st_head & 7) != 0)
        return V20_NO(RAD_E_ALIGN);

    const int anc = gdn_state_form(a);
    if (anc < 0) return V20_NO(RAD_E_UNSUPPORTED);
    const int sidx_cols = sidx ? ((sidx->rank >= 2) ? (int)sidx->shape[1] : 1) : 1;
    if (anc && (!sidx || sidx_cols < 6)) return V20_NO(RAD_E_SHAPE);
    if (anc && (long long)kRuMarkOff + 1 > st_head) return V20_NO(RAD_E_SHAPE);

    if ((oq != nullptr) != (os != nullptr)) return V20_NO(RAD_E_INVAL);
    const bool has_norm = (z != nullptr || nw != nullptr);
    long long oq_pitch = 0, os_ld = 0;
    if (oq) {
        if (!has_norm) return V20_NO(RAD_E_UNSUPPORTED);
        if (oq->dtype != RAD_I8 && oq->dtype != RAD_F8E4M3) return V20_NO(RAD_E_DTYPE);
        if (!v20_is_f32(os)) return V20_NO(RAD_E_DTYPE);
        oq_pitch = gdn_token_pitch(oq, H * V);
        os_ld    = gdn_token_pitch(os, H);
        if (oq_pitch < 0 || os_ld < 0) return V20_NO(RAD_E_STRIDE);
    }

    const long long z_pitch = z ? gdn_token_pitch(z, H * V) : 0;
    if (z && z_pitch < 0) return V20_NO(RAD_E_STRIDE);

    const float scale  = (float)v20_getf(a, "scale", 1.0);
    const float thr    = (float)v20_getf(a, "softplus_thr", 20.0);
    const float neps   = (float)v20_getf(a, "eps", 1e-6);
    const float l2_eps = (float)v20_getf(a, "l2_eps", 1e-6);
    const int nact     = gdn_act_code(a, "act", "norm_act", 0);
    if (nact < 0) return V20_NO(RAD_E_INVAL);

    const int norm_mode = has_norm ? ((oq && v20_is_i8(oq)) ? 2 : 1) : 0;

    return launch_recurrent_unfused(
        q->data, k->data, v->data,
        ta->data, (int64_t)a_stride, tb->data, (int64_t)b_stride, ab_is_bf16,
        alog->data, dtb->data,
        state->data, (int64_t)st_slot, (int64_t)st_head,
        o->data, oq ? oq->data : nullptr, os ? os->data : nullptr,
        (int64_t)oq_pitch, (int64_t)os_ld,
        cu->data, sidx ? sidx->data : nullptr,
        sidx ? (int64_t)sidx->stride[0] : 1, sidx_cols,
        nacc ? nacc->data : nullptr, z ? z->data : nullptr, (int64_t)z_pitch,
        nw ? nw->data : nullptr,
        neps, nact, N, (int)H, (int)Hg, scale, l2_eps, thr,
        v20_is_f16(state) ? 1 : 0, norm_mode, anc != 0, (hipStream_t)stream);
}

/* ------------------------------------------------------------------ fused conv + recurrent */

extern "C" int v20_rad_gdn_conv_recurrent_update(const RadArgs* a, RadStream stream) {
    return gdn_conv_recurrent_entry(a, stream, false);
}

extern "C" int v20_rad_gdn_conv_recurrent_update_had(const RadArgs* a, RadStream stream) {
    return gdn_conv_recurrent_entry(a, stream, true);
}
