/* v20_gemm_iqr.hip -- IQR-V4 (MAD Trellis) and plain row-major i8a8/i8a8h GEMMs for Vega 20
 * (MI60, gfx906, strictly wave64, 0 VGPR spills, -ffp-contract=off).
 *
 * Exports:
 *   - v20_rad_gemm_iqr  : MAD Trellis (kTrellisMad, L in {15,16}, B in {2..7}, any lrun >= 4,
 *                         scale in {kRowF32, kBf16, kE4m3Tensor}) with i8 [M, K] + f32 [M, K/128]
 *                         activations and bf16 [M, N] output.
 *   - v20_rad_gemm_i8a8 : plain row-major i8 [N, K] + bf16 [N, K/128] weights (e.g. MTP blk.64.*)
 *                         with plain row-major i8 [M, K] + f32 [M, K/128] activations -> bf16 [M, N].
 *
 * Hardware instructions used on gfx906:
 *   - v_dot4_i32_i8 (__builtin_amdgcn_sdot4 via sdot4_i8x4)
 *   - v_mul_u32_u24 (__umul24)
 *   - v_alignbit_b32 (__builtin_amdgcn_alignbit), v_perm_b32 (__builtin_amdgcn_perm)
 *   - __builtin_nontemporal_load for weight streaming at decode (M <= 4)
 */

#include "v20_common.h"
#include "v20_args.h"
#include "v20_iqr.h"
#include "v20_fwht.h"

namespace {

using namespace v20_iqr;

constexpr uint32_t kBlock = V20_ACT_GROUP; /* 128 columns per scale group */

/* ================================================================== bitfield & MAD helpers */

template <uint32_t KIND_, uint32_t B_, uint32_t LV_, uint32_t L_, uint32_t LRB_, uint32_t SC_>
struct IqrFormT {
    static constexpr uint32_t KIND = KIND_, B = B_, LV = LV_, L = L_, LRB = LRB_, SC = SC_;
    static constexpr uint32_t kWord =
        v20_iqr::word(Form{ KIND, B, LV, L, LRB, SC, 0, 0 });
    static constexpr Form kForm{ KIND, B, LV, L, LRB, SC, 0, 0 };
};

__device__ __forceinline__ uint32_t pack2(uint32_t lo, uint32_t hi) {
    return __builtin_amdgcn_perm(hi, lo, 0x0c0c0400u);
}

__device__ __forceinline__ uint32_t pack4(uint32_t p01, uint32_t p23) {
    return __builtin_amdgcn_perm(p23, p01, 0x05040100u);
}

/* Extract n <= 32 bits from bit offset o of little-endian dword array d[ND] (o, n compile-time). */
template <uint32_t ND>
__device__ __forceinline__ uint32_t field_bits(const uint32_t (&d)[ND], uint32_t o, uint32_t n) {
    const uint32_t q = o >> 5;
    const uint32_t s = o & 31u;
    const uint32_t m = (n == 32u) ? 0xFFFFFFFFu : ((1u << n) - 1u);
    if (s + n <= 32u) return (d[q] >> s) & m;
    const uint32_t hi = (q + 1u < ND) ? d[q + 1u] : 0u;
    return __builtin_amdgcn_alignbit(hi, d[q], s) & m;
}

/* Vectorised load of ND = 2*B dwords with strict natural alignment:
 *   - Even B (ND % 4 == 0, lane_bytes = 8*B is 16B-aligned): v20_u32x4 loads.
 *   - Odd  B (ND % 4 == 2, lane_bytes = 8*B is  8B-aligned): v20_u32x2 loads. */
template <uint32_t ND, bool NT_LOAD>
__device__ __forceinline__ void load_dw_aligned(uint32_t (&d)[ND], const uint8_t* p, bool live) {
    static_assert((ND % 2u) == 0u, "trellis lane segment is an even number of dwords");
    if (!live) {
#pragma unroll
        for (uint32_t i = 0; i < ND; ++i) d[i] = 0u;
        return;
    }
    if constexpr ((ND % 4u) == 0u) {
#pragma unroll
        for (uint32_t i = 0; i < ND; i += 4u) {
            const v20_u32x4 v = NT_LOAD
                ? __builtin_nontemporal_load((const v20_u32x4*)(p + 4u * i))
                : *(const __attribute__((address_space(1))) v20_u32x4*)(p + 4u * i);
            d[i + 0u] = v.x;
            d[i + 1u] = v.y;
            d[i + 2u] = v.z;
            d[i + 3u] = v.w;
        }
    } else {
#pragma unroll
        for (uint32_t i = 0; i < ND; i += 2u) {
            const v20_u32x2 v = NT_LOAD
                ? __builtin_nontemporal_load((const v20_u32x2*)(p + 4u * i))
                : *(const __attribute__((address_space(1))) v20_u32x2*)(p + 4u * i);
            d[i + 0u] = v.x;
            d[i + 1u] = v.y;
        }
    }
}

template <uint32_t B, uint32_t L>
struct MadDec {
    static constexpr uint32_t ND        = 2u * B;
    static constexpr uint32_t CB        = 16u * B;
    static constexpr uint32_t NC_D      = B / 2u;         /* full 16B code chunks per unit */
    static constexpr size_t   UNIT_B    = 256u * (B + 1u);

    struct Raw {
        uint32_t d[ND];
        uint32_t p[2]; /* p[0] = tail(0) | (tail(1) << 16), p[1] = tail(2) | (tail(3) << 16) */
    };

    /* Zero-LDS, zero-barrier coalesced 32-lane SOA load directly into registers. */
    template <bool NT_LOAD, bool NEED_P = true>
    __device__ __forceinline__ static Raw fetch_soa(
        const uint8_t* W, uint32_t nkb, uint32_t rt, uint32_t kb, uint32_t sub) {
        Raw r;
        const uint8_t* unit = W + ((size_t)rt * nkb + kb) * UNIT_B;
        const v20_u32x4* u4 = (const v20_u32x4*)unit;
#pragma unroll
        for (uint32_t c = 0; c < NC_D; ++c) {
            const v20_u32x4 v = NT_LOAD
                ? __builtin_nontemporal_load(u4 + c * 32u + sub)
                : *(const __attribute__((address_space(1))) v20_u32x4*)(u4 + c * 32u + sub);
            r.d[c * 4u + 0u] = v.x;
            r.d[c * 4u + 1u] = v.y;
            r.d[c * 4u + 2u] = v.z;
            r.d[c * 4u + 3u] = v.w;
        }
        if constexpr ((B & 1u) != 0u) {
            const v20_u32x4 v = NT_LOAD
                ? __builtin_nontemporal_load(u4 + NC_D * 32u + sub)
                : *(const __attribute__((address_space(1))) v20_u32x4*)(u4 + NC_D * 32u + sub);
            r.d[NC_D * 4u + 0u] = v.x;
            r.d[NC_D * 4u + 1u] = v.y;
            r.p[0] = NEED_P ? v.z : 0u;
            r.p[1] = NEED_P ? v.w : 0u;
        } else {
            if constexpr (NEED_P) {
                const v20_u32x2* u2 = (const v20_u32x2*)(unit + (size_t)NC_D * 512u);
                const v20_u32x2 pv = NT_LOAD
                    ? __builtin_nontemporal_load(u2 + sub)
                    : *(const __attribute__((address_space(1))) v20_u32x2*)(u2 + sub);
                r.p[0] = pv.x;
                r.p[1] = pv.y;
            } else {
                r.p[0] = 0u;
                r.p[1] = 0u;
            }
        }
        return r;
    }

    __device__ __forceinline__ static uint32_t state(const Raw& r, uint32_t q, uint32_t e) {
        const uint32_t pos = e * CB + q * B;
        const uint32_t own = CB - q * B;
        if (L <= own) return field_bits<ND>(r.d, pos, L);
        const uint32_t tail = (r.p[e >> 1] >> ((e & 1u) * 16u)) & ((1u << (L - own)) - 1u);
        return field_bits<ND>(r.d, pos, own) | (tail << own);
    }

    /* Decode row (15 - q)'s four columns into a packed signed int8x4 dword. */
    __device__ __forceinline__ static uint32_t row_i8x4(const Raw& r, uint32_t mA, uint32_t mB,
                                                        uint32_t q) {
        uint32_t t[4];
#pragma unroll
        for (uint32_t e = 0; e < 4u; ++e) {
            const uint32_t st = state(r, q, e);
            const uint32_t h  = (__umul24(st, mA) + mB) & 0x3F3F3F3Fu;
            t[e] = (uint32_t)sdot4_i8x4(h, 0x01010101u, -126);
        }
        return pack4(pack2(t[0], t[1]), pack2(t[2], t[3]));
    }
};

/* Scale lookup helpers matching libr4d/r4d_iqr_dec.h bit-for-bit. */
template <class F>
__device__ __forceinline__ float iqr_fold_f32(const uint8_t* S, uint32_t N, uint32_t nkb,
                                              uint32_t r, uint32_t kb) {
    if constexpr (F::SC == kRowF32) {
        (void)r;
        const float* cf = (const float*)(S + cf_off(F::kForm, N, (int64_t)nkb * kBlock));
        return ldg_f32(cf + kb);
    } else if constexpr (F::SC == kBf16) {
        const size_t idx = ((size_t)(r / 16u) * nkb + kb) * 16u + (r & 15u);
        return bf16_to_f32((uint16_t)ldg_u16((const uint16_t*)S + idx));
    } else {
        const size_t idx = ((size_t)(r / 16u) * nkb + kb) * 16u + (r & 15u);
        const float* s2  = (const float*)(S + s2_off(F::kForm, N, (int64_t)nkb * kBlock));
        const float lv2  = ldg_f32(s2 + (F::SC == kE4m3Row ? r : 0u));
        return bf16_to_f32(f32_to_bf16(lv2 * e4m3_to_f32(S[idx])));
    }
}

template <class F>
__device__ __forceinline__ float iqr_row_scale(const uint8_t* S, uint32_t r) {
    if constexpr (F::SC == kRowF32) return ldg_f32((const float*)S + r);
    else { (void)S; (void)r; return 1.0f; }
}

/* ================================================================== IQR decode kernel (M <= 4)
 *
 * Wave64 dual-half NT streaming MAD trellis GEMV:
 *   - One block owns one 16-row tile (rt = blockIdx.x) with KW wave64s (2*KW halves across K).
 *   - Within each wave64: half = lane >> 5 (0 or 1), sub = lane & 31 (0..31 = 32 lane segments).
 *   - Two consecutive 128-K blocks are processed simultaneously per wave64 via NT vector loads.
 *   - MT == 1 uses the MAD hash-dot trick: broadcast each byte of xv with v_perm_b32 and run
 *     4 sdot4_i8x4(h, xs[e], d) directly against the masked hash (zero weight packing!).
 *   - MT in {2, 4} unpacks each row's 4 weights once into signed int8x4 and dots with all MT
 *     activations via sdot4_i8x4 (halves VALU work and keeps VGPRs well below 128 -> 0 spills).
 */
template <class F, uint32_t MT, uint32_t KW>
__global__ __launch_bounds__(KW * kWave) void iqr_decode_kernel(
    const uint8_t* __restrict__ W, const uint8_t* __restrict__ S,
    const int8_t* __restrict__ A, const float* __restrict__ AS,
    uint16_t* __restrict__ Y, uint32_t M, uint32_t N, uint32_t nkb,
    uint32_t run_tiles, uint32_t a_ld, uint32_t sa_ld, uint32_t y_ld) {
    (void)run_tiles;
    using D = MadDec<F::B, F::L>;
    __shared__ float s_red[KW][16u * MT];

    const uint32_t tid  = (uint32_t)threadIdx.x;
    const uint32_t lane = tid & (kWave - 1u);
    const uint32_t wave = tid >> 6;
    const uint32_t half = lane >> 5;           /* 0 or 1: two kb blocks in parallel per wave64 */
    const uint32_t sub  = lane & 31u;          /* 0..31 : lane segment (4 columns of block kb) */
    const uint32_t rt   = (uint32_t)blockIdx.x;
    const uint32_t row0 = rt * 16u;

    const uint32_t* ab = (const uint32_t*)(W + aux_off(F::kForm, N, (int64_t)nkb * kBlock));
    const uint32_t mA  = ldg_u32(ab + 0u);
    const uint32_t mB  = ldg_u32(ab + 1u);

    float lv2_tensor = 1.0f;
    if constexpr (F::SC == kE4m3Tensor) {
        lv2_tensor = ldg_f32((const float*)(S + s2_off(F::kForm, N, (int64_t)nkb * kBlock)));
    }

    float acc[16][MT];
#pragma unroll
    for (uint32_t q = 0; q < 16u; ++q)
#pragma unroll
        for (uint32_t m = 0; m < MT; ++m) acc[q][m] = 0.0f;

    const uint32_t kb_init = wave * 2u + half;
    const uint32_t kb_step = KW * 2u;

    for (uint32_t kb = kb_init; kb < nkb; kb += kb_step) {
        const typename D::Raw cur = D::template fetch_soa<true, true>(W, nkb, rt, kb, sub);

        uint32_t xv[MT];
        float as[MT];
#pragma unroll
        for (uint32_t m = 0; m < MT; ++m) {
            const uint32_t mr = (m < M) ? m : (M - 1u);
            xv[m] = ldg_u32((const uint32_t*)(A + (size_t)mr * a_ld + (size_t)kb * kBlock + 4u * sub));
            as[m] = ldg_f32(AS + (size_t)mr * sa_ld + kb);
        }

        /* Vectorised tile-scale load (uniform across all 32 lanes of the half-wave). */
        float fs_shared = 1.0f;
        uint32_t sc_bf[8];
        uint32_t sc_e4[4];
        if constexpr (F::SC == kRowF32) {
            fs_shared = iqr_fold_f32<F>(S, N, nkb, row0, kb);
        } else if constexpr (F::SC == kBf16) {
            const v20_u32x4* sp = (const v20_u32x4*)(S + ((size_t)rt * nkb + kb) * 32u);
            const v20_u32x4 v0  = *(const __attribute__((address_space(1))) v20_u32x4*)(sp + 0u);
            const v20_u32x4 v1  = *(const __attribute__((address_space(1))) v20_u32x4*)(sp + 1u);
            sc_bf[0] = v0.x; sc_bf[1] = v0.y; sc_bf[2] = v0.z; sc_bf[3] = v0.w;
            sc_bf[4] = v1.x; sc_bf[5] = v1.y; sc_bf[6] = v1.z; sc_bf[7] = v1.w;
        } else {
            const v20_u32x4 v0 = *(const __attribute__((address_space(1))) v20_u32x4*)(
                S + ((size_t)rt * nkb + kb) * 16u);
            sc_e4[0] = v0.x; sc_e4[1] = v0.y; sc_e4[2] = v0.z; sc_e4[3] = v0.w;
        }

        auto tile_wscale = [&](uint32_t rq) -> float {
            if constexpr (F::SC == kRowF32) {
                return fs_shared;
            } else if constexpr (F::SC == kBf16) {
                const uint32_t dw = sc_bf[rq >> 1];
                return (rq & 1u) ? bf16w_hi(dw) : bf16w_lo(dw);
            } else {
                const uint8_t b = (uint8_t)((sc_e4[rq >> 2] >> (8u * (rq & 3u))) & 0xFFu);
                return bf16_to_f32(f32_to_bf16(lv2_tensor * e4m3_to_f32(b)));
            }
        };

        if constexpr (MT == 1u) {
            uint32_t xs[4];
#pragma unroll
            for (uint32_t e = 0; e < 4u; ++e)
                xs[e] = __builtin_amdgcn_perm(0u, xv[0], e * 0x01010101u);
            const int32_t xsum = sdot4_i8x4(xv[0], 0x7E7E7E7Eu, 0);
            const float sa_shared = fs_shared * as[0];

#pragma unroll
            for (uint32_t q = 0; q < 16u; ++q) {
                const uint32_t rq = 15u - q;
                int32_t d = -xsum;
#pragma unroll
                for (uint32_t e = 0; e < 4u; ++e) {
                    const uint32_t st = D::state(cur, q, e);
                    const uint32_t h  = (__umul24(st, mA) + mB) & 0x3F3F3F3Fu;
                    d = sdot4_i8x4(h, xs[e], d);
                }
                const float sf = (F::SC == kRowF32) ? sa_shared : (tile_wscale(rq) * as[0]);
                acc[rq][0] = __builtin_fmaf((float)d, sf, acc[rq][0]);
            }
        } else {
#pragma unroll
            for (uint32_t q = 0; q < 16u; ++q) {
                const uint32_t rq  = 15u - q;
                const uint32_t wq  = D::row_i8x4(cur, mA, mB, q);
                const float wscale = tile_wscale(rq);
#pragma unroll
                for (uint32_t m = 0; m < MT; ++m) {
                    const int32_t d = sdot4_i8x4(wq, xv[m], 0);
                    acc[rq][m] = __builtin_fmaf((float)d, wscale * as[m], acc[rq][m]);
                }
            }
        }
    }

    /* Sum all 64 lanes via zero-LDS DPP reduction (both 32-lane halves = both kb streams). */
#pragma unroll
    for (uint32_t q = 0; q < 16u; ++q) {
#pragma unroll
        for (uint32_t m = 0; m < MT; ++m) {
            const float s = wave_sum_dpp(acc[q][m]);
            if (lane == 0u) s_red[wave][q * MT + m] = s;
        }
    }
    __syncthreads();

    if (tid < 16u * MT) {
        const uint32_t q = tid / MT;
        const uint32_t m = tid % MT;
        if (m < M) {
            float v = 0.0f;
#pragma unroll
            for (uint32_t w = 0; w < KW; ++w) v = v + s_red[w][tid];
            v = v * iqr_row_scale<F>(S, row0 + q);
            Y[(size_t)m * y_ld + row0 + q] = f32_to_bf16(v);
        }
    }
}

/* ================================================================== IQR tiled kernel (M > 4)
 *
 * 256 threads = 4 wave64s arranged as 16x16 (tr = tid >> 4, tc = tid & 15).
 * Block tile: TM in {16, 64} tokens, TN = 64 weight rows (4 tiles of 16), K step = 128.
 *   - Decode phase: wave w (0..3) decodes tile rt0 + w (16 x 128) into sB[64][33].
 *     Half 0 (lanes 0..31) decodes q = 0..7 (no continuation needed!); Half 1 (lanes 32..63)
 *     decodes q = 8..15. Each q loop is 8 compile-time iterations -> 0 dynamic indexing -> 0 spills.
 *   - Compute phase: strided 16x16 threads compute (TM/16) x 4 outputs via sdot4_i8x4.
 *   - Peak VGPRs: ~56 (TM=64) / ~36 (TM=16) -> V20_WAVES(2), 0 spills.
 */
constexpr uint32_t kIqrTileThreads = 256;
constexpr uint32_t kIqrTN          = 64;
constexpr uint32_t kIqrPad         = 33; /* 32 dwords (128 bytes) + 1 dword bank pad */

template <class F, uint32_t TM>
__global__ __launch_bounds__(kIqrTileThreads) V20_WAVES(2) void iqr_tiled_kernel(
    const uint8_t* __restrict__ W, const uint8_t* __restrict__ S,
    const int8_t* __restrict__ A, const float* __restrict__ AS,
    uint16_t* __restrict__ Y, uint32_t M, uint32_t N, uint32_t nkb,
    uint32_t run_tiles, uint32_t a_ld, uint32_t sa_ld, uint32_t y_ld) {
    static_assert(TM == 16u || TM == 64u, "TM must be 16 or 64");
    constexpr uint32_t MI = TM / 16u;
    using D = MadDec<F::B, F::L>;

    __shared__ uint32_t sA[TM][kIqrPad];
    __shared__ uint32_t sB[kIqrTN][kIqrPad];

    const uint32_t tid  = (uint32_t)threadIdx.x;
    const uint32_t tr   = tid >> 4;             /* 0..15 */
    const uint32_t tc   = tid & 15u;            /* 0..15 */
    const uint32_t wave = tid >> 6;             /* 0..3: which 16-row tile of sB */
    const uint32_t lane = tid & (kWave - 1u);   /* 0..63 */
    const uint32_t half = (tid >> 5) & 1u;      /* 0 -> q=0..7, 1 -> q=8..15 */
    const uint32_t sub  = tid & 31u;            /* 0..31: columns 4*sub..4*sub+3 */

    const uint32_t m0  = (uint32_t)blockIdx.y * TM;
    const uint32_t n0  = (uint32_t)blockIdx.x * kIqrTN;
    const uint32_t rt0 = n0 / 16u;

    const uint32_t* ab = (const uint32_t*)(W + aux_off(F::kForm, N, (int64_t)nkb * kBlock));
    const uint32_t mA  = ldg_u32(ab + 0u);
    const uint32_t mB  = ldg_u32(ab + 1u);

    float acc[MI][4];
    int32_t sub_i[MI][4];
#pragma unroll
    for (uint32_t i = 0; i < MI; ++i) {
#pragma unroll
        for (uint32_t j = 0; j < 4u; ++j) {
            acc[i][j]   = 0.0f;
            sub_i[i][j] = 0;
        }
    }

    const uint32_t a_row_base = tid >> 5;       /* 0..7 (8 rows staged per pass) */
    const uint32_t a_col_dw   = tid & 31u;      /* 0..31 (all 32 dwords of a 128B block) */
    const uint32_t rt         = rt0 + wave;
    const bool tile_live      = (rt * 16u < N);

    for (uint32_t kb = 0; kb < nkb; ++kb) {
        /* 1. Stage TM x 128 activation block into sA (coalesced 32-lane dword loads). */
#pragma unroll
        for (uint32_t r = a_row_base; r < TM; r += 8u) {
            const uint32_t am = m0 + r;
            sA[r][a_col_dw] = (am < M)
                ? ldg_u32((const uint32_t*)(A + (size_t)am * a_ld + (size_t)kb * kBlock + 4u * a_col_dw))
                : 0u;
        }

        /* 2. Decode 4 consecutive tiles of 16 x 128 MAD trellis weights into sB via zero-LDS
         *    coalesced 32-lane SOA loads (both halves of each wave hit L1 on the shared unit). */
        (void)run_tiles;
        (void)lane;
        if (tile_live) {
            if (half == 0u) {
                const typename D::Raw cur = D::template fetch_soa<false, false>(W, nkb, rt, kb, sub);
#pragma unroll
                for (uint32_t q = 0; q < 8u; ++q)
                    sB[wave * 16u + (15u - q)][sub] = D::row_i8x4(cur, mA, mB, q);
            } else {
                const typename D::Raw cur = D::template fetch_soa<false, true>(W, nkb, rt, kb, sub);
#pragma unroll
                for (uint32_t q = 8u; q < 16u; ++q)
                    sB[wave * 16u + (15u - q)][sub] = D::row_i8x4(cur, mA, mB, q);
            }
        } else {
#pragma unroll
            for (uint32_t q = 0; q < 8u; ++q)
                sB[wave * 16u + half * 8u + q][sub] = 0u;
        }
        __syncthreads();

        /* 3. Exact int32 sdot4 accumulation over 32 dwords (= 128 columns). */
#pragma unroll 1
        for (uint32_t kc = 0; kc < 32u; ++kc) {
            uint32_t af[MI], bf[4];
#pragma unroll
            for (uint32_t i = 0; i < MI; ++i) af[i] = sA[tr + i * 16u][kc];
#pragma unroll
            for (uint32_t j = 0; j < 4u; ++j) bf[j] = sB[tc + j * 16u][kc];
#pragma unroll
            for (uint32_t i = 0; i < MI; ++i) {
#pragma unroll
                for (uint32_t j = 0; j < 4u; ++j)
                    sub_i[i][j] = sdot4_i8x4(af[i], bf[j], sub_i[i][j]);
            }
        }

        /* 4. Close block kb: fold exact int32 sums into f32 with (token, kb) and (row, kb) scales. */
        float sa[MI], sb[4];
#pragma unroll
        for (uint32_t i = 0; i < MI; ++i) {
            const uint32_t m = m0 + tr + i * 16u;
            sa[i] = (m < M) ? ldg_f32(AS + (size_t)m * sa_ld + kb) : 0.0f;
        }
        if constexpr (F::SC == kRowF32) {
            const float f = iqr_fold_f32<F>(S, N, nkb, 0u, kb);
#pragma unroll
            for (uint32_t j = 0; j < 4u; ++j) sb[j] = f;
        } else {
#pragma unroll
            for (uint32_t j = 0; j < 4u; ++j) {
                const uint32_t n = n0 + tc + j * 16u;
                sb[j] = (n < N) ? iqr_fold_f32<F>(S, N, nkb, n, kb) : 0.0f;
            }
        }
#pragma unroll
        for (uint32_t i = 0; i < MI; ++i) {
#pragma unroll
            for (uint32_t j = 0; j < 4u; ++j) {
                acc[i][j]   = acc[i][j] + (float)sub_i[i][j] * (sb[j] * sa[i]);
                sub_i[i][j] = 0;
            }
        }
        __syncthreads();
    }

    float rs[4];
#pragma unroll
    for (uint32_t j = 0; j < 4u; ++j) {
        const uint32_t n = n0 + tc + j * 16u;
        rs[j] = (n < N) ? iqr_row_scale<F>(S, n) : 0.0f;
    }

#pragma unroll
    for (uint32_t i = 0; i < MI; ++i) {
        const uint32_t m = m0 + tr + i * 16u;
        if (m >= M) continue;
#pragma unroll
        for (uint32_t j = 0; j < 4u; ++j) {
            const uint32_t n = n0 + tc + j * 16u;
            if (n < N) Y[(size_t)m * y_ld + n] = f32_to_bf16(acc[i][j] * rs[j]);
        }
    }
}

template <class F>
int iqr_dispatch_form(const uint8_t* W, const uint8_t* S, const int8_t* A, const float* AS,
                      uint16_t* Y, uint32_t M, uint32_t N, uint32_t nkb, uint32_t run_tiles,
                      uint32_t a_ld, uint32_t sa_ld, uint32_t y_ld, hipStream_t st) {
    if (M <= 4u) {
        const dim3 grid(N / 16u);
        const bool use_kw2 = (nkb < 8u);
#define V20_IQR_DEC(MT_, KW_)                                                                     \
        iqr_decode_kernel<F, MT_, KW_><<<grid, dim3(KW_ * kWave), 0, st>>>(                       \
            W, S, A, AS, Y, M, N, nkb, run_tiles, a_ld, sa_ld, y_ld)
#define V20_IQR_DEC_M(MT_)                                                                        \
        do { if (use_kw2) V20_IQR_DEC(MT_, 2u); else V20_IQR_DEC(MT_, 4u); } while (0)
        if (M == 1u)      V20_IQR_DEC_M(1u);
        else if (M <= 2u) V20_IQR_DEC_M(2u);
        else              V20_IQR_DEC_M(4u);
#undef V20_IQR_DEC_M
#undef V20_IQR_DEC
    } else if (M <= 16u) {
        const dim3 grid((N + kIqrTN - 1u) / kIqrTN, 1u);
        iqr_tiled_kernel<F, 16u><<<grid, dim3(kIqrTileThreads), 0, st>>>(
            W, S, A, AS, Y, M, N, nkb, run_tiles, a_ld, sa_ld, y_ld);
    } else {
        const dim3 grid((N + kIqrTN - 1u) / kIqrTN, (M + 63u) / 64u);
        iqr_tiled_kernel<F, 64u><<<grid, dim3(kIqrTileThreads), 0, st>>>(
            W, S, A, AS, Y, M, N, nkb, run_tiles, a_ld, sa_ld, y_ld);
    }
    return hipGetLastError() == hipSuccess ? RAD_OK : V20_NO(RAD_E_DEVICE);
}

/* ================================================================== IQR gated epilogue (M <= 16)
 *
 * Reads L2-hot [M, 2*n_half] bf16 gate_up scratch produced by the full-grid iqr_dispatch_form
 * (zero 60-CU tail imbalance!) and fuses SiLU(gate)*up + FWHT-128 + symmetric i8g quantisation.
 * Grid: ((ngrp + 1)/2, M), block: 64 (1 wave64 = 2 half-waves32 = 2 groups of 128 columns).
 */
__global__ __launch_bounds__(kWave) void iqr_gated_epilogue_kernel(
    const uint16_t* __restrict__ gu, uint8_t* __restrict__ Q, float* __restrict__ QS,
    uint16_t* __restrict__ O, uint32_t n_half, uint32_t ngrp,
    uint32_t gu_ld, uint32_t q_ld, uint32_t qs_ld, uint32_t o_ld, int q_align4) {
    const uint32_t half  = (uint32_t)threadIdx.x >> 5;
    const uint32_t hlane = (uint32_t)threadIdx.x & 31u;
    const uint32_t grp   = (uint32_t)blockIdx.x * 2u + half;
    const uint32_t m     = (uint32_t)blockIdx.y;
    if (grp >= ngrp) return;

    const uint16_t* gr = gu + (size_t)m * gu_ld;
    uint16_t*       orow = O ? (O + (size_t)m * o_ld) : nullptr;
    const uint32_t  c0 = grp * kBlock + hlane * 4u;

    const v20_u32x2 graw = *(const __attribute__((address_space(1))) v20_u32x2*)(gr + c0);
    const v20_u32x2 uraw = *(const __attribute__((address_space(1))) v20_u32x2*)(gr + n_half + c0);
    const uint16_t gs[4] = { (uint16_t)(graw.x & 0xffffu), (uint16_t)(graw.x >> 16),
                             (uint16_t)(graw.y & 0xffffu), (uint16_t)(graw.y >> 16) };
    const uint16_t us[4] = { (uint16_t)(uraw.x & 0xffffu), (uint16_t)(uraw.x >> 16),
                             (uint16_t)(uraw.y & 0xffffu), (uint16_t)(uraw.y >> 16) };

    float v[4];
    uint16_t hs[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float gf = bf16_to_f32(gs[j]);
        const float uf = bf16_to_f32(us[j]);
        hs[j] = f32_to_bf16((gf / (1.0f + expf(-gf))) * uf);
        v[j]  = bf16_to_f32(hs[j]);
    }
    if (orow) {
        orow[c0 + 0u] = hs[0]; orow[c0 + 1u] = hs[1];
        orow[c0 + 2u] = hs[2]; orow[c0 + 3u] = hs[3];
    }

    v20_fwht128_half32(v, (int)hlane);
    float am = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    am = v20_xor_max<32>(am);
    const float sc = (am > 0.0f) ? (am * (1.0f / 127.0f)) : 1.0f;
    if (hlane == 0u) QS[(size_t)m * qs_ld + grp] = sc;
    const float inv = 1.0f / sc;
    const uint32_t b0 = (uint32_t)(uint8_t)f32_to_i8_sym_rtne(v[0] * inv);
    const uint32_t b1 = (uint32_t)(uint8_t)f32_to_i8_sym_rtne(v[1] * inv);
    const uint32_t b2 = (uint32_t)(uint8_t)f32_to_i8_sym_rtne(v[2] * inv);
    const uint32_t b3 = (uint32_t)(uint8_t)f32_to_i8_sym_rtne(v[3] * inv);
    const uint32_t pk = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    uint8_t* dst = Q + (size_t)m * q_ld + c0;
    if (q_align4) {
        *(uint32_t*)dst = pk;
    } else {
        dst[0] = (uint8_t)b0; dst[1] = (uint8_t)b1; dst[2] = (uint8_t)b2; dst[3] = (uint8_t)b3;
    }
}

/* ================================================================== plain i8a8 / i8a8h kernels
 *
 * Row-major i8 weights [N, K] + bf16 [N, K/128] scales (container bytes directly, no relayout),
 * plain row-major i8 activations [M, K] + f32 [M, K/128] scales -> bf16 [M, N].
 */

constexpr int kI8StreamThreads = 256; /* 4 wave64s */
constexpr int kI8StreamWaves   = kI8StreamThreads / kWave;
constexpr int kI8StreamNR      = 2;
constexpr int kI8StreamRowsBlk = kI8StreamWaves * kI8StreamNR; /* 8 weight rows/block */

template <bool ALIGNED16, bool NT_LOAD>
__device__ __forceinline__ v20_u32x4 load_i8x16(const int8_t* __restrict__ p) {
    if constexpr (ALIGNED16) {
        if constexpr (NT_LOAD) return __builtin_nontemporal_load((const v20_u32x4*)p);
        else return *(const __attribute__((address_space(1))) v20_u32x4*)p;
    } else {
        const uint32_t* q = (const uint32_t*)p;
        if constexpr (NT_LOAD) {
            return v20_u32x4{
                __builtin_nontemporal_load(q + 0), __builtin_nontemporal_load(q + 1),
                __builtin_nontemporal_load(q + 2), __builtin_nontemporal_load(q + 3)
            };
        } else {
            return v20_u32x4{ ldg_u32(q + 0), ldg_u32(q + 1), ldg_u32(q + 2), ldg_u32(q + 3) };
        }
    }
}

/* Zero-LDS wave64 NT streaming decode for plain i8a8 (M <= 4):
 * 8 lanes per 128B group (16B/lane) x 8 groups/wave64 = 1024B contiguous per wave64! */
template <int MT, bool A_ALIGN16, bool B_ALIGN16>
__global__ __launch_bounds__(kI8StreamThreads) void i8a8_stream_nt_kernel(
    const int8_t* __restrict__ A, const float* __restrict__ AS,
    const int8_t* __restrict__ B, const uint16_t* __restrict__ BS,
    uint16_t* __restrict__ Y, int M, int N, int G,
    int a_ld, int sa_ld, int b_ld, int sb_ld, int y_ld) {
    const int tid  = (int)threadIdx.x;
    const int lane = tid & (kWave - 1);
    const int wave = tid >> 6;
    const int q    = lane >> 3;          /* 0..7: group offset within 8-group stride */
    const int kl   = lane & 7;           /* 0..7: 16B word within 128B group */

    const int n0 = (int)blockIdx.x * kI8StreamRowsBlk + wave * kI8StreamNR;
    if (n0 >= N) return;
    const int n1 = (n0 + 1 < N) ? (n0 + 1) : n0;

    float acc0[MT], acc1[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; }

    const int8_t*   b0_base  = B  + (size_t)n0 * b_ld + (size_t)kl * 16;
    const int8_t*   b1_base  = B  + (size_t)n1 * b_ld + (size_t)kl * 16;
    const uint16_t* bs0_base = BS + (size_t)n0 * sb_ld;
    const uint16_t* bs1_base = BS + (size_t)n1 * sb_ld;

    for (int g = q; g < G; g += 8) {
        const v20_u32x4 b0 = load_i8x16<B_ALIGN16, true>(b0_base + (size_t)g * kBlock);
        const v20_u32x4 b1 = load_i8x16<B_ALIGN16, true>(b1_base + (size_t)g * kBlock);
        const float sb0 = (kl == 0) ? bf16_to_f32((uint16_t)ldg_u16(bs0_base + g)) : 0.0f;
        const float sb1 = (kl == 0) ? bf16_to_f32((uint16_t)ldg_u16(bs1_base + g)) : 0.0f;
        const size_t k_off = (size_t)g * kBlock + (size_t)kl * 16;

#pragma unroll
        for (int m = 0; m < MT; ++m) {
            const int mr = (m < M) ? m : (M - 1);
            const v20_u32x4 av = load_i8x16<A_ALIGN16, false>(A + (size_t)mr * a_ld + k_off);
            int32_t s0 = 0, s1 = 0;
            s0 = sdot4_i8x4(av.x, b0.x, s0);
            s0 = sdot4_i8x4(av.y, b0.y, s0);
            s0 = sdot4_i8x4(av.z, b0.z, s0);
            s0 = sdot4_i8x4(av.w, b0.w, s0);
            s1 = sdot4_i8x4(av.x, b1.x, s1);
            s1 = sdot4_i8x4(av.y, b1.y, s1);
            s1 = sdot4_i8x4(av.z, b1.z, s1);
            s1 = sdot4_i8x4(av.w, b1.w, s1);
            const int32_t tot0 = v20_xor_sum_i32<8>(s0);
            const int32_t tot1 = v20_xor_sum_i32<8>(s1);
            if (kl == 0) {
                const float sa = ldg_f32(AS + (size_t)mr * sa_ld + g);
                acc0[m] = acc0[m] + ((float)tot0 * sa) * sb0;
                acc1[m] = acc1[m] + ((float)tot1 * sa) * sb1;
            }
        }
    }

    /* Reduce the 8 group leaders (lanes 0, 8, 16, ..., 56) across the wave64. */
#pragma unroll
    for (int m = 0; m < MT; ++m) {
        float v0 = (kl == 0) ? acc0[m] : 0.0f;
        v0 = v0 + v20_xor_lane<8>(v0);
        v0 = v0 + v20_xor_lane<16>(v0);
        v0 = v0 + v20_xor_lane<32>(v0);
        if (lane == 0 && m < M) Y[(size_t)m * y_ld + n0] = f32_to_bf16(v0);

        float v1 = (kl == 0) ? acc1[m] : 0.0f;
        v1 = v1 + v20_xor_lane<8>(v1);
        v1 = v1 + v20_xor_lane<16>(v1);
        v1 = v1 + v20_xor_lane<32>(v1);
        if (lane == 0 && m < M && n0 + 1 < N) Y[(size_t)m * y_ld + n0 + 1] = f32_to_bf16(v1);
    }
}

/* Fast tiled plain i8a8 kernel for 5 <= M <= 16:
 *   - TM = 16, TN in {32, 64}, KC = 64 (two halves per group of 128).
 *   - Stride-18 dword LDS rows (72B, 8-byte aligned) enable bank-conflict-free v20_u32x2
 *     ds_read_b64 with #pragma unroll over kc = 0..14 step 2 and hardware sdot4_i8x4.
 *   - NT loads for B (single M-tile -> B read once, avoids thrashing L2 with weight matrices).
 *   - TN = 32 (128 thr = 2 wave64s, V20_WAVES(4)) for N <= 8192 to saturate MI60's 60 CUs.
 *   - TN = 64 (256 thr = 4 wave64s, V20_WAVES(4)) for N > 8192.
 *   - Exact ascending-group f32 scaling matching libref bit-for-bit, 0 VGPR spills.
 */
constexpr int kI8M16Pad = 18; /* 16 dwords (64B) + 2 dwords: 8B-aligned, 0-conflict ds_read_b64 */

template <int TN, bool A_ALIGN16, bool B_ALIGN16>
__global__ __launch_bounds__(TN * 4) V20_WAVES(4) void i8a8_tiled_m16_kernel(
    const int8_t* __restrict__ A, const float* __restrict__ AS,
    const int8_t* __restrict__ B, const uint16_t* __restrict__ BS,
    uint16_t* __restrict__ Y, int M, int N, int G,
    int a_ld, int sa_ld, int b_ld, int sb_ld, int y_ld) {
    static_assert(TN == 32 || TN == 64, "TN must be 32 or 64");
    constexpr int NSTEP  = TN / 4;             /* 8 for TN=32, 16 for TN=64 */
    constexpr int CSHIFT = (TN == 32) ? 3 : 4; /* tr = tid >> CSHIFT, tc = tid & (NSTEP - 1) */

    __shared__ __align__(16) uint32_t sA[16][kI8M16Pad];
    __shared__ __align__(16) uint32_t sB[TN][kI8M16Pad];

    const int tid    = (int)threadIdx.x;
    const int tr     = tid >> CSHIFT;          /* 0..15 */
    const int tc     = tid & (NSTEP - 1);      /* 0..7 (TN=32) or 0..15 (TN=64) */
    const int n0     = (int)blockIdx.x * TN;
    const int st_row = tid >> 2;               /* 0..31 (TN=32) or 0..63 (TN=64) */
    const int st_stp = tid & 3;                /* 0..3 (four 16B steps across KC=64) */

    float acc[4]   = { 0.0f, 0.0f, 0.0f, 0.0f };
    int32_t sub[4] = { 0, 0, 0, 0 };

    for (int g = 0; g < G; ++g) {
#pragma unroll 1
        for (int half = 0; half < 2; ++half) {
            const size_t k_base = (size_t)g * kBlock + (size_t)half * 64;

            if (st_row < 16) {
                v20_u32x4 av{ 0u, 0u, 0u, 0u };
                if (st_row < M) {
                    av = load_i8x16<A_ALIGN16, false>(
                        A + (size_t)st_row * a_ld + k_base + (size_t)st_stp * 16);
                }
                *(v20_u32x2*)(&sA[st_row][st_stp * 4 + 0]) = v20_u32x2{ av.x, av.y };
                *(v20_u32x2*)(&sA[st_row][st_stp * 4 + 2]) = v20_u32x2{ av.z, av.w };
            }

            const int bn = n0 + st_row;
            v20_u32x4 bv{ 0u, 0u, 0u, 0u };
            if (bn < N) {
                bv = load_i8x16<B_ALIGN16, true>(
                    B + (size_t)bn * b_ld + k_base + (size_t)st_stp * 16);
            }
            *(v20_u32x2*)(&sB[st_row][st_stp * 4 + 0]) = v20_u32x2{ bv.x, bv.y };
            *(v20_u32x2*)(&sB[st_row][st_stp * 4 + 2]) = v20_u32x2{ bv.z, bv.w };

            __syncthreads();

#pragma unroll
            for (int kc = 0; kc < 16; kc += 2) {
                const v20_u32x2 af = *(const v20_u32x2*)(&sA[tr][kc]);
                v20_u32x2 bf[4];
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    bf[j] = *(const v20_u32x2*)(&sB[tc + j * NSTEP][kc]);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    sub[j] = sdot4_i8x4(af.x, bf[j].x, sub[j]);
                    sub[j] = sdot4_i8x4(af.y, bf[j].y, sub[j]);
                }
            }
            __syncthreads();
        }

        const float sa = (tr < M) ? ldg_f32(AS + (size_t)tr * sa_ld + g) : 0.0f;
        float sb[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int n = n0 + tc + j * NSTEP;
            sb[j] = (n < N) ? bf16_to_f32((uint16_t)ldg_u16(BS + (size_t)n * sb_ld + g)) : 0.0f;
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc[j] = acc[j] + ((float)sub[j] * sa) * sb[j];
            sub[j] = 0;
        }
    }

    if (tr < M) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int n = n0 + tc + j * NSTEP;
            if (n < N) Y[(size_t)tr * y_ld + n] = f32_to_bf16(acc[j]);
        }
    }
}

/* Tiled plain i8a8 kernel (M > 4): TM in {16, 64}, TN = 64, KC = 64 (two halves per group of 128). */
constexpr int kI8TileThreads = 256;
constexpr int kI8TN          = 64;
constexpr int kI8TilePad     = 17; /* 16 dwords (64B) + 1 dword bank pad */

template <int TM, bool A_ALIGN16, bool B_ALIGN16>
__global__ __launch_bounds__(kI8TileThreads) V20_WAVES(2) void i8a8_tiled_kernel(
    const int8_t* __restrict__ A, const float* __restrict__ AS,
    const int8_t* __restrict__ B, const uint16_t* __restrict__ BS,
    uint16_t* __restrict__ Y, int M, int N, int G,
    int a_ld, int sa_ld, int b_ld, int sb_ld, int y_ld) {
    static_assert(TM == 16 || TM == 64, "TM must be 16 or 64");
    constexpr int MI = TM / 16;

    __shared__ uint32_t sA[TM][kI8TilePad];
    __shared__ uint32_t sB[kI8TN][kI8TilePad];

    const int tid    = (int)threadIdx.x;
    const int tr     = tid >> 4;
    const int tc     = tid & 15;
    const int m0     = (int)blockIdx.y * TM;
    const int n0     = (int)blockIdx.x * kI8TN;
    const int st_row = tid >> 2; /* 0..63 */
    const int st_stp = tid & 3;  /* 0..3 (four 16B steps across KC=64) */

    float acc[MI][4];
    int32_t sub[MI][4];
#pragma unroll
    for (int i = 0; i < MI; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) { acc[i][j] = 0.0f; sub[i][j] = 0; }
    }

    for (int g = 0; g < G; ++g) {
#pragma unroll 1
        for (int half = 0; half < 2; ++half) {
            const size_t k_base = (size_t)g * kBlock + (size_t)half * 64;

            if (st_row < TM) {
                const int am = m0 + st_row;
                if (am < M) {
                    const v20_u32x4 av = load_i8x16<A_ALIGN16, false>(
                        A + (size_t)am * a_ld + k_base + (size_t)st_stp * 16);
                    sA[st_row][st_stp * 4 + 0] = av.x;
                    sA[st_row][st_stp * 4 + 1] = av.y;
                    sA[st_row][st_stp * 4 + 2] = av.z;
                    sA[st_row][st_stp * 4 + 3] = av.w;
                } else {
                    sA[st_row][st_stp * 4 + 0] = 0u;
                    sA[st_row][st_stp * 4 + 1] = 0u;
                    sA[st_row][st_stp * 4 + 2] = 0u;
                    sA[st_row][st_stp * 4 + 3] = 0u;
                }
            }

            const int bn = n0 + st_row;
            if (bn < N) {
                const v20_u32x4 bv = load_i8x16<B_ALIGN16, false>(
                    B + (size_t)bn * b_ld + k_base + (size_t)st_stp * 16);
                sB[st_row][st_stp * 4 + 0] = bv.x;
                sB[st_row][st_stp * 4 + 1] = bv.y;
                sB[st_row][st_stp * 4 + 2] = bv.z;
                sB[st_row][st_stp * 4 + 3] = bv.w;
            } else {
                sB[st_row][st_stp * 4 + 0] = 0u;
                sB[st_row][st_stp * 4 + 1] = 0u;
                sB[st_row][st_stp * 4 + 2] = 0u;
                sB[st_row][st_stp * 4 + 3] = 0u;
            }
            __syncthreads();

#pragma unroll 1
            for (int kc = 0; kc < 16; ++kc) {
                uint32_t af[MI], bf[4];
#pragma unroll
                for (int i = 0; i < MI; ++i) af[i] = sA[tr + i * 16][kc];
#pragma unroll
                for (int j = 0; j < 4; ++j) bf[j] = sB[tc + j * 16][kc];
#pragma unroll
                for (int i = 0; i < MI; ++i) {
#pragma unroll
                    for (int j = 0; j < 4; ++j) sub[i][j] = sdot4_i8x4(af[i], bf[j], sub[i][j]);
                }
            }
            __syncthreads();
        }

        float sa[MI], sb[4];
#pragma unroll
        for (int i = 0; i < MI; ++i) {
            const int m = m0 + tr + i * 16;
            sa[i] = (m < M) ? ldg_f32(AS + (size_t)m * sa_ld + g) : 0.0f;
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int n = n0 + tc + j * 16;
            sb[j] = (n < N) ? bf16_to_f32((uint16_t)ldg_u16(BS + (size_t)n * sb_ld + g)) : 0.0f;
        }
#pragma unroll
        for (int i = 0; i < MI; ++i) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                acc[i][j] = acc[i][j] + ((float)sub[i][j] * sa[i]) * sb[j];
                sub[i][j] = 0;
            }
        }
    }

#pragma unroll
    for (int i = 0; i < MI; ++i) {
        const int m = m0 + tr + i * 16;
        if (m >= M) continue;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int n = n0 + tc + j * 16;
            if (n < N) Y[(size_t)m * y_ld + n] = f32_to_bf16(acc[i][j]);
        }
    }
}

}  /* namespace */

/* ================================================================== exported entry points */

extern "C" int v20_rad_gemm_iqr(const RadArgs* a, RadStream stream) {
    if (!a) return V20_NO(RAD_E_INVAL);
    const char* dt = v20_gets(a, "dtype");
    if (dt && std::strcmp(dt, "i8a8h") != 0 && std::strcmp(dt, "i8a8") != 0)
        return V20_NO(RAD_E_DTYPE);

    const RadTensor* A    = v20_opt(a, 0);
    const RadTensor* AS   = v20_opt(a, 1);
    const RadTensor* B    = v20_opt(a, 2);
    const RadTensor* BS   = v20_opt(a, 3);
    const RadTensor* Y    = v20_opt(a, 4);
    const RadTensor* ASUM = v20_opt(a, 5);
    const RadTensor* BREF = v20_opt(a, 6);
    if (!A || !AS || !B || !BS || !Y) return V20_NO(RAD_E_INVAL);
    if (v20_has(ASUM) || v20_has(BREF)) return V20_NO(RAD_E_DTYPE);

    if (!v20_is_i8(A) || !v20_is_f32(AS) || !v20_is_bf16(Y)) return V20_NO(RAD_E_DTYPE);
    if (!is_weight_dtype(B->dtype) || !is_scale_dtype(BS->dtype)) return V20_NO(RAD_E_DTYPE);
    const uint32_t wword = B->dtype & kWordMask;
    if ((BS->dtype & kWordMask) != wword) return V20_NO(RAD_E_DTYPE);
    if (B->rank != 2 || A->rank < 2 || AS->rank != 2 || Y->rank < 2) return V20_NO(RAD_E_SHAPE);

    const long long N = B->shape[0];
    const long long K = B->shape[1];
    if (N < 16 || (N % 16) != 0 || K < (long long)kBlock || (K % (long long)kBlock) != 0)
        return V20_NO(RAD_E_SHAPE);
    const long long gp = v20_geti_or(a, "group", 0);
    if (gp > 0 && gp != (long long)kBlock) return V20_NO(RAD_E_SHAPE);

    const long long ynel = v20_numel(Y);
    if (ynel < N || (ynel % N) != 0) return V20_NO(RAD_E_SHAPE);
    const long long M   = ynel / N;
    const long long nkb = K / (long long)kBlock;
    if (M < 1 || M > 0x7fffffffLL || N > 0x7fffffffLL || K > 0x7fffffffLL)
        return V20_NO(RAD_E_SHAPE);
    if (v20_numel(A) < M * K || AS->shape[0] < M || AS->shape[1] != nkb)
        return V20_NO(RAD_E_SHAPE);

    long long arows = 0, sarows = 0, yrows = 0;
    const long long a_ld  = v20_rows_pitch(A, K, &arows);
    const long long sa_ld = v20_rows_pitch(AS, nkb, &sarows);
    const long long y_ld  = v20_rows_pitch(Y, N, &yrows);
    if (a_ld < K || (a_ld % 4) != 0 || sa_ld < nkb || y_ld < N) return V20_NO(RAD_E_STRIDE);
    if (arows < M || sarows < M || yrows < M) return V20_NO(RAD_E_SHAPE);
    if (!v20_aligned(v20_p(A), 4) || !v20_aligned(v20_p(B), 256) || !v20_aligned(v20_p(BS), 16))
        return V20_NO(RAD_E_ALIGN);

    const Form f = form(wword);
    if (is_trellis(f.kind) && (f.lrun < 4u || (N % ((long long)1 << f.lrun)) != 0))
        return V20_NO(RAD_E_SHAPE);

    const uint32_t run_tiles = is_trellis(f.kind) ? ((1u << f.lrun) / 16u) : 1u;
    const uint32_t kw        = kernel_word(wword);
    const hipStream_t st     = (hipStream_t)stream;

    const uint8_t* Wp  = (const uint8_t*)v20_p(B);
    const uint8_t* Sp  = (const uint8_t*)v20_p(BS);
    const int8_t*  Ap  = (const int8_t*)v20_p(A);
    const float*   ASp = (const float*)v20_p(AS);
    uint16_t*      Yp  = (uint16_t*)v20_wp(Y);

#define V20_IQR_DISPATCH(k, b, lv, l, lrb, sc)                                                    \
    if (kw == IqrFormT<k, b, lv, l, lrb, sc>::kWord)                                              \
        return iqr_dispatch_form<IqrFormT<k, b, lv, l, lrb, sc>>(                                 \
            Wp, Sp, Ap, ASp, Yp, (uint32_t)M, (uint32_t)N, (uint32_t)nkb, run_tiles,              \
            (uint32_t)a_ld, (uint32_t)sa_ld, (uint32_t)y_ld, st);
    V20_IQR_FORMS(V20_IQR_DISPATCH)
#undef V20_IQR_DISPATCH
    return V20_NO(RAD_E_UNSUPPORTED);
}

extern "C" int64_t v20_rad_gemm_iqr_gated_scratch(const RadArgs* a) {
    if (!a) return 0;
    long long M = v20_geti_or(a, "M", 0);
    long long N = v20_geti_or(a, "N", 0);
    const RadTensor* B = v20_opt(a, 2);
    const RadTensor* Q = v20_opt(a, 4);
    if (N <= 0 && B && B->rank == 2) N = B->shape[0];
    if (M <= 0 && Q && N > 0) M = v20_numel(Q) / (N / 2);
    if (M <= 0 || N <= 0) return 0;
    return ((M * N * 2LL) + 255LL) & ~255LL;
}

extern "C" int v20_rad_gemm_iqr_gated(const RadArgs* a, RadStream stream) {
    if (!a) return V20_NO(RAD_E_INVAL);
    const char* dt = v20_gets(a, "dtype");
    if (dt && std::strcmp(dt, "i8a8h") != 0) return V20_NO(RAD_E_DTYPE);
    const char* act = v20_gets(a, "act");
    if (act && std::strcmp(act, "silu") != 0) return V20_NO(RAD_E_INVAL);

    const RadTensor* A  = v20_opt(a, 0);
    const RadTensor* AS = v20_opt(a, 1);
    const RadTensor* B  = v20_opt(a, 2);
    const RadTensor* BS = v20_opt(a, 3);
    const RadTensor* Q  = v20_opt(a, 4);
    const RadTensor* QS = v20_opt(a, 5);
    const RadTensor* O  = v20_opt(a, 6);
    if (!A || !AS || !B || !BS || !Q || !QS) return V20_NO(RAD_E_INVAL);

    if (!v20_is_i8(A) || !v20_is_f32(AS) || !v20_is_i8(Q) || !v20_is_f32(QS))
        return V20_NO(RAD_E_DTYPE);
    if (v20_has(O) && !v20_is_bf16(O)) return V20_NO(RAD_E_DTYPE);
    if (!is_weight_dtype(B->dtype) || !is_scale_dtype(BS->dtype)) return V20_NO(RAD_E_DTYPE);
    const uint32_t wword = B->dtype & kWordMask;
    if ((BS->dtype & kWordMask) != wword) return V20_NO(RAD_E_DTYPE);
    if (B->rank != 2 || A->rank < 2 || AS->rank != 2 || Q->rank < 2 || QS->rank != 2)
        return V20_NO(RAD_E_SHAPE);

    const long long N = B->shape[0];
    const long long K = B->shape[1];
    if (N < 256 || (N % 256) != 0 || K < 256 || (K % 256) != 0) return V20_NO(RAD_E_SHAPE);
    const long long gp = v20_geti_or(a, "group", 0);
    if (gp > 0 && gp != (long long)kBlock) return V20_NO(RAD_E_SHAPE);

    const long long n_half = N / 2;
    const long long ngrp   = n_half / (long long)kBlock;
    const long long nkb    = K / (long long)kBlock;
    const long long qnel   = v20_numel(Q);
    if (qnel < n_half || (qnel % n_half) != 0) return V20_NO(RAD_E_SHAPE);
    const long long M = qnel / n_half;
    if (M < 1 || M > 16 || N > 0x7fffffffLL || K > 0x7fffffffLL) return V20_NO(RAD_E_SHAPE);
    if (v20_numel(A) < M * K || AS->shape[0] < M || AS->shape[1] != nkb ||
        QS->shape[0] < M || QS->shape[1] != ngrp)
        return V20_NO(RAD_E_SHAPE);

    const long long need = ((M * N * 2LL) + 255LL) & ~255LL;
    if (!a->scratch || a->scratch_bytes < need) return V20_NO(RAD_E_SCRATCH);

    long long arows = 0, sarows = 0, qrows = 0, qsrows = 0, orows = 0;
    const long long a_ld  = v20_rows_pitch(A, K, &arows);
    const long long sa_ld = v20_rows_pitch(AS, nkb, &sarows);
    const long long q_ld  = v20_rows_pitch(Q, n_half, &qrows);
    const long long qs_ld = v20_rows_pitch(QS, ngrp, &qsrows);
    const long long o_ld  = v20_has(O) ? v20_rows_pitch(O, n_half, &orows) : n_half;
    if (a_ld < K || (a_ld % 4) != 0 || sa_ld < nkb || q_ld < n_half || qs_ld < ngrp ||
        (v20_has(O) && (o_ld < n_half || orows < M)))
        return V20_NO(RAD_E_STRIDE);
    if (arows < M || sarows < M || qrows < M || qsrows < M) return V20_NO(RAD_E_SHAPE);
    if (!v20_aligned(v20_p(A), 4) || !v20_aligned(v20_p(B), 256) || !v20_aligned(v20_p(BS), 16))
        return V20_NO(RAD_E_ALIGN);

    const Form f = form(wword);
    if (is_trellis(f.kind) && (f.lrun < 4u || (N % ((long long)1 << f.lrun)) != 0))
        return V20_NO(RAD_E_SHAPE);

    const uint32_t run_tiles = is_trellis(f.kind) ? ((1u << f.lrun) / 16u) : 1u;
    const uint32_t kw        = kernel_word(wword);
    const hipStream_t st     = (hipStream_t)stream;

    const uint8_t* Wp  = (const uint8_t*)v20_p(B);
    const uint8_t* Sp  = (const uint8_t*)v20_p(BS);
    const int8_t*  Ap  = (const int8_t*)v20_p(A);
    const float*   ASp = (const float*)v20_p(AS);
    uint16_t*      Yp  = (uint16_t*)a->scratch;

    int rc = RAD_E_UNSUPPORTED;
#define V20_IQR_GATED_DISPATCH(k, b, lv, l, lrb, sc)                                                  else if (kw == IqrFormT<k, b, lv, l, lrb, sc>::kWord)                                                 rc = iqr_dispatch_form<IqrFormT<k, b, lv, l, lrb, sc>>(                                               Wp, Sp, Ap, ASp, Yp, (uint32_t)M, (uint32_t)N, (uint32_t)nkb, run_tiles,                          (uint32_t)a_ld, (uint32_t)sa_ld, (uint32_t)N, st);
    if (false) {}
    V20_IQR_FORMS(V20_IQR_GATED_DISPATCH)
#undef V20_IQR_GATED_DISPATCH
    if (rc != RAD_OK) return V20_NO(rc);

    uint8_t*  Qp  = (uint8_t*)v20_wp(Q);
    float*    QSp = (float*)v20_wp(QS);
    uint16_t* Op  = v20_has(O) ? (uint16_t*)v20_wp(O) : nullptr;
    const int q_align4 = (v20_aligned(Qp, 4) && ((q_ld % 4) == 0)) ? 1 : 0;

    const dim3 egrid((unsigned)((ngrp + 1) / 2), (unsigned)M);
    iqr_gated_epilogue_kernel<<<egrid, dim3(kWave), 0, st>>>(
        Yp, Qp, QSp, Op, (uint32_t)n_half, (uint32_t)ngrp,
        (uint32_t)N, (uint32_t)q_ld, (uint32_t)qs_ld, (uint32_t)o_ld, q_align4);
    return hipGetLastError() == hipSuccess ? RAD_OK : V20_NO(RAD_E_DEVICE);
}

extern "C" int v20_rad_gemm_i8a8(const RadArgs* a, RadStream stream) {
    if (!a) return V20_NO(RAD_E_INVAL);
    const char* dt = v20_gets(a, "dtype");
    if (dt && std::strcmp(dt, "i8a8") != 0 && std::strcmp(dt, "i8a8h") != 0)
        return V20_NO(RAD_E_DTYPE);

    const RadTensor* A    = v20_opt(a, 0);
    const RadTensor* AS   = v20_opt(a, 1);
    const RadTensor* B    = v20_opt(a, 2);
    const RadTensor* BS   = v20_opt(a, 3);
    const RadTensor* Y    = v20_opt(a, 4);
    const RadTensor* ASUM = v20_opt(a, 5);
    const RadTensor* BREF = v20_opt(a, 6);
    if (!A || !AS || !B || !BS || !Y) return V20_NO(RAD_E_INVAL);
    if (v20_has(ASUM) || v20_has(BREF)) return V20_NO(RAD_E_DTYPE);

    if (!v20_is_i8(A) || !v20_is_f32(AS) || !v20_is_i8(B) || !v20_is_bf16(BS) || !v20_is_bf16(Y))
        return V20_NO(RAD_E_DTYPE);

    const long long N = v20_geti_or(a, "N", B->rank >= 2 ? v20_dim(B, (int)B->rank - 2) : 0);
    const long long K = v20_geti_or(a, "K", B->rank >= 2 ? v20_dim(B, (int)B->rank - 1) : 0);
    if (N < 1 || K < (long long)kBlock || (K % (long long)kBlock) != 0)
        return V20_NO(RAD_E_SHAPE);
    const long long gp = v20_geti_or(a, "group", 0);
    if (gp > 0 && gp != (long long)kBlock) return V20_NO(RAD_E_SHAPE);

    const long long ynel = v20_numel(Y);
    if (ynel < N || (ynel % N) != 0) return V20_NO(RAD_E_SHAPE);
    const long long M = ynel / N;
    const long long G = K / (long long)kBlock;
    if (M < 1 || M > 0x7fffffffLL || N > 0x7fffffffLL || K > 0x7fffffffLL)
        return V20_NO(RAD_E_SHAPE);
    if (v20_numel(A) < M * K || v20_numel(AS) < M * G || v20_numel(B) < N * K ||
        v20_numel(BS) < N * G)
        return V20_NO(RAD_E_SHAPE);

    long long arows = 0, sarows = 0, brows = 0, sbrows = 0, yrows = 0;
    const long long a_ld  = v20_rows_pitch(A, K, &arows);
    const long long sa_ld = v20_rows_pitch(AS, G, &sarows);
    const long long b_ld  = v20_rows_pitch(B, K, &brows);
    const long long sb_ld = v20_rows_pitch(BS, G, &sbrows);
    const long long y_ld  = v20_rows_pitch(Y, N, &yrows);
    if (a_ld < K || (a_ld % 4) != 0 || sa_ld < G || b_ld < K || (b_ld % 4) != 0 ||
        sb_ld < G || y_ld < N)
        return V20_NO(RAD_E_STRIDE);
    if (arows < M || sarows < M || brows < N || sbrows < N || yrows < M)
        return V20_NO(RAD_E_SHAPE);
    if (!v20_aligned(v20_p(A), 4) || !v20_aligned(v20_p(B), 4)) return V20_NO(RAD_E_ALIGN);

    const bool a_al16 = v20_aligned(v20_p(A), 16) && ((a_ld % 16) == 0);
    const bool b_al16 = v20_aligned(v20_p(B), 16) && ((b_ld % 16) == 0);
    const hipStream_t st = (hipStream_t)stream;

    const int8_t*   Ap  = (const int8_t*)v20_p(A);
    const float*    ASp = (const float*)v20_p(AS);
    const int8_t*   Bp  = (const int8_t*)v20_p(B);
    const uint16_t* BSp = (const uint16_t*)v20_p(BS);
    uint16_t*       Yp  = (uint16_t*)v20_wp(Y);

    if (M <= 4) {
        const dim3 grid((unsigned)((N + kI8StreamRowsBlk - 1) / kI8StreamRowsBlk));
        const dim3 block(kI8StreamThreads);
#define V20_I8_STRM_AL(MTV, AA, BA)                                                               \
        i8a8_stream_nt_kernel<MTV, AA, BA><<<grid, block, 0, st>>>(                               \
            Ap, ASp, Bp, BSp, Yp, (int)M, (int)N, (int)G,                                         \
            (int)a_ld, (int)sa_ld, (int)b_ld, (int)sb_ld, (int)y_ld)
#define V20_I8_STRM(MTV)                                                                          \
        do {                                                                                      \
            if (a_al16 && b_al16)      V20_I8_STRM_AL(MTV, true, true);                           \
            else if (a_al16)           V20_I8_STRM_AL(MTV, true, false);                          \
            else if (b_al16)           V20_I8_STRM_AL(MTV, false, true);                          \
            else                       V20_I8_STRM_AL(MTV, false, false);                         \
        } while (0)
        if (M == 1)      V20_I8_STRM(1);
        else if (M <= 2) V20_I8_STRM(2);
        else             V20_I8_STRM(4);
#undef V20_I8_STRM
#undef V20_I8_STRM_AL
    } else if (M <= 16) {
#define V20_I8_M16_AL(TNV, AA, BA)                                                                \
        i8a8_tiled_m16_kernel<TNV, AA, BA><<<grid, block, 0, st>>>(                               \
            Ap, ASp, Bp, BSp, Yp, (int)M, (int)N, (int)G,                                         \
            (int)a_ld, (int)sa_ld, (int)b_ld, (int)sb_ld, (int)y_ld)
#define V20_I8_M16(TNV)                                                                           \
        do {                                                                                      \
            const dim3 grid((unsigned)((N + (TNV) - 1) / (TNV)), 1u);                             \
            const dim3 block((unsigned)((TNV) * 4));                                              \
            if (a_al16 && b_al16)      V20_I8_M16_AL(TNV, true, true);                            \
            else if (a_al16)           V20_I8_M16_AL(TNV, true, false);                           \
            else if (b_al16)           V20_I8_M16_AL(TNV, false, true);                           \
            else                       V20_I8_M16_AL(TNV, false, false);                          \
        } while (0)
        if (N <= 8192) V20_I8_M16(32);
        else           V20_I8_M16(64);
#undef V20_I8_M16
#undef V20_I8_M16_AL
    } else {
        const dim3 grid((unsigned)((N + kI8TN - 1) / kI8TN), (unsigned)((M + 63) / 64));
        const dim3 block(kI8TileThreads);
#define V20_I8_TILE_AL(TMV, AA, BA)                                                               \
        i8a8_tiled_kernel<TMV, AA, BA><<<grid, block, 0, st>>>(                                   \
            Ap, ASp, Bp, BSp, Yp, (int)M, (int)N, (int)G,                                         \
            (int)a_ld, (int)sa_ld, (int)b_ld, (int)sb_ld, (int)y_ld)
#define V20_I8_TILE(TMV)                                                                          \
        do {                                                                                      \
            if (a_al16 && b_al16)      V20_I8_TILE_AL(TMV, true, true);                           \
            else if (a_al16)           V20_I8_TILE_AL(TMV, true, false);                          \
            else if (b_al16)           V20_I8_TILE_AL(TMV, false, true);                          \
            else                       V20_I8_TILE_AL(TMV, false, false);                         \
        } while (0)
        V20_I8_TILE(64);
#undef V20_I8_TILE
#undef V20_I8_TILE_AL
    }

    return hipGetLastError() == hipSuccess ? RAD_OK : V20_NO(RAD_E_DEVICE);
}
