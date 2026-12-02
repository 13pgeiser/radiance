/* v20_logits_i8.hip -- int8 logits GEMM (logits_gemm, i8 weight + tail bf16 scales) for Vega 20
 * (MI60, gfx906, strictly wave64, 0 VGPR spills).
 *
 *   logits[M, n_vocab] = x[M, n_embd] @ dequant(lm_head)[n_vocab, n_embd]^T, f32 out.
 *
 * Stored weight layout (tag "v20.i8lm.r128", v20_rad_layout_logits_i8):
 *   Each vocab row occupies w_stride = ((K + 2 * (K / 128) + 15) & ~15LL) bytes:
 *     [0 .. K-1]                  : K signed int8 codes (K % 128 == 0)
 *     [K .. K + 2*(K/128) - 1]    : K/128 bf16 per-group scales
 *     [K + 2*(K/128) .. w_stride-1]: zero alignment pad to 16 bytes
 *
 * ABI note: at launch, w->dtype == RAD_I8 and w->shape arrives as declared {n_vocab, n_embd}
 * even though the stored row pitch is w_stride bytes (derived from K = n_embd).
 *
 * Exact arithmetic:
 *   For each group g = 0 .. K/128 - 1:
 *     float sub = sum_{k=g*128 .. g*128+127} bf16_to_f32(x[m, k]) * (float)(int8_t)w_row[k]
 *     acc = acc + sub * bf16_to_f32(s_row[g])
 *   logits[m, n] = acc
 *
 * Kernel tiers (size_t byte offsets for > 2 GiB vocab tables):
 *   - M <= 4:   persistent wave64 NT streaming (1024B contiguous W/wave64); single-stage LDS
 *               cache of full X[MT, K] when X fits in <= 60 KiB (keeps X on-chip for M=1..4).
 *   - 5 <= M <= 16: TM=16, TN=64, KC=64 tiled split-int8 sdot4 kernel (on-the-fly 15-bit
 *               split-int8 quantization of X per 128-col group + 16B NT W loads, V20_WAVES(4)),
 *               0 VGPR spills.
 *   - M > 16:   64x64 tiled wave64 kernel (KC=32, pre-widened float LDS tiles, float2 ds_read_b64,
 *               V20_WAVES(2), NT W loads when M <= 64), 0 VGPR spills.
 */

#include "v20_common.h"
#include "v20_args.h"
#include "v20_plugin.h"

namespace {

constexpr int kGroup = V20_ACT_GROUP; /* 128 weights per bf16 scale */

typedef float v20_f32x2 __attribute__((ext_vector_type(2)));

inline long long lm_i8_row_bytes(long long K) {
    const long long used = K + 2 * (K / kGroup);
    return (used + 15) & ~15LL;
}

template <bool ALIGNED16>
__device__ __forceinline__ v20_u32x4 load_bf16x8(const uint16_t* __restrict__ p) {
    if constexpr (ALIGNED16) {
        return *(const __attribute__((address_space(1))) v20_u32x4*)p;
    } else {
        uint32_t d[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t lo = ldg_u16(p + 2 * i + 0);
            const uint32_t hi = ldg_u16(p + 2 * i + 1);
            d[i] = lo | (hi << 16);
        }
        return v20_u32x4{ d[0], d[1], d[2], d[3] };
    }
}

__device__ __forceinline__ void unpack_i8x4_f32(uint32_t u,
                                                float& f0, float& f1, float& f2, float& f3) {
    f0 = (float)(int8_t)(u & 0xFFu);
    f1 = (float)(int8_t)((u >> 8) & 0xFFu);
    f2 = (float)(int8_t)((u >> 16) & 0xFFu);
    f3 = (float)(int8_t)((u >> 24) & 0xFFu);
}

__device__ __forceinline__ void unpack_i8x16_f32(const v20_u32x4& wv, float wf[16]) {
    unpack_i8x4_f32(wv.x, wf[0],  wf[1],  wf[2],  wf[3]);
    unpack_i8x4_f32(wv.y, wf[4],  wf[5],  wf[6],  wf[7]);
    unpack_i8x4_f32(wv.z, wf[8],  wf[9],  wf[10], wf[11]);
    unpack_i8x4_f32(wv.w, wf[12], wf[13], wf[14], wf[15]);
}

__device__ __forceinline__ float dot_bf16x16_wf16(const v20_u32x4& x0, const v20_u32x4& x1,
                                                  const float wf[16]) {
    float sub = 0.0f;
    sub = __builtin_fmaf(bf16w_lo(x0.x), wf[0],  sub);
    sub = __builtin_fmaf(bf16w_hi(x0.x), wf[1],  sub);
    sub = __builtin_fmaf(bf16w_lo(x0.y), wf[2],  sub);
    sub = __builtin_fmaf(bf16w_hi(x0.y), wf[3],  sub);
    sub = __builtin_fmaf(bf16w_lo(x0.z), wf[4],  sub);
    sub = __builtin_fmaf(bf16w_hi(x0.z), wf[5],  sub);
    sub = __builtin_fmaf(bf16w_lo(x0.w), wf[6],  sub);
    sub = __builtin_fmaf(bf16w_hi(x0.w), wf[7],  sub);
    sub = __builtin_fmaf(bf16w_lo(x1.x), wf[8],  sub);
    sub = __builtin_fmaf(bf16w_hi(x1.x), wf[9],  sub);
    sub = __builtin_fmaf(bf16w_lo(x1.y), wf[10], sub);
    sub = __builtin_fmaf(bf16w_hi(x1.y), wf[11], sub);
    sub = __builtin_fmaf(bf16w_lo(x1.z), wf[12], sub);
    sub = __builtin_fmaf(bf16w_hi(x1.z), wf[13], sub);
    sub = __builtin_fmaf(bf16w_lo(x1.w), wf[14], sub);
    sub = __builtin_fmaf(bf16w_hi(x1.w), wf[15], sub);
    return sub;
}

/* ================================================================== streaming decode (M <= 4)
 *
 * Persistent wave64 NT streaming kernels: 8 lanes per 128B group (16B/lane) x 8 groups/wave64
 * = 1024B contiguous W per wave64 via __builtin_nontemporal_load.
 * When X[MT, K] fits in <= 60 KiB, logits_i8_stream_nt_lds_kernel stages all of X in LDS once
 * at block entry across 8 wave64s (512 threads), eliminating global X traffic across all rows.
 */
constexpr int kStreamThreads    = 256; /* 4 wave64s/block (fallback when X > 60 KiB) */
constexpr int kStreamLdsThreads = 512; /* 8 wave64s/block (full LDS-cached X for M=1..4) */

template <int MT, bool X_ALIGN16>
__global__ __launch_bounds__(kStreamLdsThreads) void logits_i8_stream_nt_lds_kernel(
    const uint16_t* __restrict__ X, const uint8_t* __restrict__ W,
    float* __restrict__ Y, int M, int N, int K, int G,
    int x_ld, int w_stride, int y_ld) {
    extern __shared__ __align__(16) v20_u32x4 sX4[];
    const int tid       = (int)threadIdx.x;
    const int lane      = tid & (kWave - 1);
    const int wave      = tid >> 6;
    const int waves_blk = kStreamLdsThreads >> 6;
    const int q         = lane >> 3; /* 0..7: group index within 8-group stride */
    const int kl        = lane & 7;  /* 0..7: 16-elem chunk within 128-elem group */
    const int K8        = K >> 3;    /* K / 8 (number of 16B bf16x8 vectors per row) */

    const int total4 = MT * K8;
    for (int idx = tid; idx < total4; idx += kStreamLdsThreads) {
        const int r  = idx / K8;
        const int k8 = idx - r * K8;
        const int rr = (r < M) ? r : (M - 1);
        sX4[idx] = load_bf16x8<X_ALIGN16>(X + (size_t)rr * x_ld + (size_t)k8 * 8);
    }
    __syncthreads();

    for (int n = (int)blockIdx.x * waves_blk + wave; n < N; n += (int)gridDim.x * waves_blk) {
        const uint8_t*  w_row = W + (size_t)n * (size_t)w_stride;
        const uint16_t* s_row = (const uint16_t*)(w_row + K);

        float acc[MT];
#pragma unroll
        for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

        for (int g = q; g < G; g += 8) {
            const v20_u32x4 wv = __builtin_nontemporal_load(
                (const v20_u32x4*)(w_row + (size_t)g * kGroup + (size_t)kl * 16));
            const float sb = (kl == 0) ? bf16_to_f32((uint16_t)ldg_u16(s_row + g)) : 0.0f;

            float wf[16];
            unpack_i8x16_f32(wv, wf);

            const int x_off = (g << 4) + (kl << 1);
#pragma unroll
            for (int m = 0; m < MT; ++m) {
                const v20_u32x4 x0 = sX4[m * K8 + x_off + 0];
                const v20_u32x4 x1 = sX4[m * K8 + x_off + 1];
                const float sub = dot_bf16x16_wf16(x0, x1, wf);
                const float tot = v20_xor_sum<8>(sub);
                if (kl == 0) acc[m] = acc[m] + tot * sb;
            }
        }

#pragma unroll
        for (int m = 0; m < MT; ++m) {
            float v = (kl == 0) ? acc[m] : 0.0f;
            v = v + v20_xor_lane<8>(v);
            v = v + v20_xor_lane<16>(v);
            v = v + v20_xor_lane<32>(v);
            if (lane == 0 && m < M) Y[(size_t)m * y_ld + n] = v;
        }
    }
}

template <int MT, bool X_ALIGN16>
__global__ __launch_bounds__(kStreamThreads) void logits_i8_stream_nt_kernel(
    const uint16_t* __restrict__ X, const uint8_t* __restrict__ W,
    float* __restrict__ Y, int M, int N, int K, int G,
    int x_ld, int w_stride, int y_ld) {
    const int tid       = (int)threadIdx.x;
    const int lane      = tid & (kWave - 1);
    const int wave      = tid >> 6;
    const int waves_blk = kStreamThreads >> 6;
    const int q         = lane >> 3;
    const int kl        = lane & 7;

    for (int n = (int)blockIdx.x * waves_blk + wave; n < N; n += (int)gridDim.x * waves_blk) {
        const uint8_t*  w_row = W + (size_t)n * (size_t)w_stride;
        const uint16_t* s_row = (const uint16_t*)(w_row + K);

        float acc[MT];
#pragma unroll
        for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

        for (int g = q; g < G; g += 8) {
            const v20_u32x4 wv = __builtin_nontemporal_load(
                (const v20_u32x4*)(w_row + (size_t)g * kGroup + (size_t)kl * 16));
            const float sb = (kl == 0) ? bf16_to_f32((uint16_t)ldg_u16(s_row + g)) : 0.0f;

            float wf[16];
            unpack_i8x16_f32(wv, wf);

            const size_t k_off = (size_t)g * kGroup + (size_t)kl * 16;
#pragma unroll
            for (int m = 0; m < MT; ++m) {
                const int mr = (m < M) ? m : (M - 1);
                const uint16_t* xp = X + (size_t)mr * x_ld + k_off;
                const v20_u32x4 x0 = load_bf16x8<X_ALIGN16>(xp);
                const v20_u32x4 x1 = load_bf16x8<X_ALIGN16>(xp + 8);
                const float sub = dot_bf16x16_wf16(x0, x1, wf);
                const float tot = v20_xor_sum<8>(sub);
                if (kl == 0) acc[m] = acc[m] + tot * sb;
            }
        }

#pragma unroll
        for (int m = 0; m < MT; ++m) {
            float v = (kl == 0) ? acc[m] : 0.0f;
            v = v + v20_xor_lane<8>(v);
            v = v + v20_xor_lane<16>(v);
            v = v + v20_xor_lane<32>(v);
            if (lane == 0 && m < M) Y[(size_t)m * y_ld + n] = v;
        }
    }
}

/* ================================================================== medium-M sdot4 (5 <= M <= 16)
 *
 * 256 threads = 4 wave64s arranged as 16x16 (tr = tid >> 4, tc = tid & 15).
 * Block tile: TM = 16, TN = 64, KC = 64 (two KC halves per 128-col group), V20_WAVES(4).
 *
 * On-the-fly split-int8 quantization of X[0..M-1, g*128..g*128+127] once per K-group g:
 *   - 16 threads/row (all 16 lie within one 16-lane wave64 quarter -> 4-step XOR max via
 *     v20_xor_max<16> with zero LDS syncs), each handling 8 contiguous bf16 columns.
 *   - High byte qh = rne(x / s_hi), low byte ql = rne((x - qh * s_hi) / s_lo) with
 *     s_hi = amax / 127, s_lo = s_hi / 127 (~15-bit precision -> rel_l2 < 1e-5 vs exact f32).
 *   - Hardware v_dot4_i32_i8 (sdot4) against 16B NT-loaded int8 weights in sB[64][18].
 *   - Total LDS: 2176 + 2176 + 4608 + 128 = 9,088 B (~8.9 KiB), 0 VGPR spills.
 */
constexpr int kSdotM16Threads = 256;
constexpr int kSdotM16TM      = 16;
constexpr int kSdotM16TN      = 64;
constexpr int kSdotM16PadA    = 34; /* 32 dwords (128B) + 2 dwords: 8B-aligned */
constexpr int kSdotM16PadB    = 18; /* 16 dwords (64B)  + 2 dwords: 8B-aligned, 0-conflict b64 */

template <bool X_ALIGN16>
__global__ __launch_bounds__(kSdotM16Threads) V20_WAVES(2) void logits_i8_sdot4_m16_kernel(
    const uint16_t* __restrict__ X, const uint8_t* __restrict__ W,
    float* __restrict__ Y, int M, int N, int K, int G,
    int x_ld, int w_stride, int y_ld) {
    __shared__ __align__(16) uint32_t sA_hi[kSdotM16TM][kSdotM16PadA];
    __shared__ __align__(16) uint32_t sA_lo[kSdotM16TM][kSdotM16PadA];
    __shared__ __align__(16) uint32_t sB[kSdotM16TN][kSdotM16PadB];
    __shared__ __align__(16) float    sSA_hi[kSdotM16TM];
    __shared__ __align__(16) float    sSA_lo[kSdotM16TM];

    const int tid    = (int)threadIdx.x;
    const int tr     = tid >> 4; /* 0..15: M row */
    const int tc     = tid & 15; /* 0..15: sublane within row / N sub-tile col */
    const int n0     = (int)blockIdx.x * kSdotM16TN;
    const int st_row = tid >> 2; /* 0..63: N row for cooperative sB load */
    const int st_stp = tid & 3;  /* 0..3:  four 16B steps across KC=64 */

    float acc[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[j] = 0.0f;

    for (int g = 0; g < G; ++g) {
        /* 1. Cooperatively quantize X[0..M-1, g*128..g*128+127] into split-int8 (sA_hi, sA_lo). */
        {
            float xf[8];
            if (tr < M) {
                const size_t x_off = (size_t)tr * (size_t)x_ld
                                   + (size_t)g * kGroup + (size_t)tc * 8;
                const v20_u32x4 xv = load_bf16x8<X_ALIGN16>(X + x_off);
                xf[0] = bf16w_lo(xv.x);
                xf[1] = bf16w_hi(xv.x);
                xf[2] = bf16w_lo(xv.y);
                xf[3] = bf16w_hi(xv.y);
                xf[4] = bf16w_lo(xv.z);
                xf[5] = bf16w_hi(xv.z);
                xf[6] = bf16w_lo(xv.w);
                xf[7] = bf16w_hi(xv.w);
            } else {
#pragma unroll
                for (int k = 0; k < 8; ++k) xf[k] = 0.0f;
            }

            float local_amax = 0.0f;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                local_amax = fmaxf(local_amax, fabsf(xf[k]));
            }
            const float amax = v20_xor_max<16>(local_amax);

            const bool finite_a = (bits_of(amax) < 0x7f800000u);
            const bool ok_hi    = finite_a && (amax >= 1e-36f);
            const bool ok_lo    = finite_a && (amax >= 1e-33f);
            const float s_hi    = ok_hi ? (amax * (1.0f / 127.0f)) : 0.0f;
            const float inv_hi  = ok_hi ? (127.0f / amax)          : 0.0f;
            const float s_lo    = ok_lo ? (s_hi * (1.0f / 127.0f)) : 0.0f;
            const float inv_lo  = ok_lo ? (127.0f * inv_hi)        : 0.0f;

            uint32_t hi0 = 0u, hi1 = 0u, lo0 = 0u, lo1 = 0u;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int qh = (int)fminf(fmaxf(rintf(xf[k] * inv_hi), -127.0f), 127.0f);
                const float rem = __builtin_fmaf(-(float)qh, s_hi, xf[k]);
                const int ql = (int)fminf(fmaxf(rintf(rem * inv_lo), -127.0f), 127.0f);
                hi0 |= ((uint32_t)qh & 0xFFu) << (8 * k);
                lo0 |= ((uint32_t)ql & 0xFFu) << (8 * k);
            }
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int qh = (int)fminf(fmaxf(rintf(xf[4 + k] * inv_hi), -127.0f), 127.0f);
                const float rem = __builtin_fmaf(-(float)qh, s_hi, xf[4 + k]);
                const int ql = (int)fminf(fmaxf(rintf(rem * inv_lo), -127.0f), 127.0f);
                hi1 |= ((uint32_t)qh & 0xFFu) << (8 * k);
                lo1 |= ((uint32_t)ql & 0xFFu) << (8 * k);
            }
            *(v20_u32x2*)(&sA_hi[tr][tc * 2]) = v20_u32x2{ hi0, hi1 };
            *(v20_u32x2*)(&sA_lo[tr][tc * 2]) = v20_u32x2{ lo0, lo1 };
            if (tc == 0) {
                sSA_hi[tr] = s_hi;
                sSA_lo[tr] = s_lo;
            }
        }

        int32_t sub_hi[4] = { 0, 0, 0, 0 };
        int32_t sub_lo[4] = { 0, 0, 0, 0 };

        /* 2. Two KC=64 halves per 128-element group. */
#pragma unroll 1
        for (int half = 0; half < 2; ++half) {
            const size_t k_base = (size_t)g * kGroup + (size_t)half * 64;
            const int bn = n0 + st_row;
            v20_u32x4 bv{ 0u, 0u, 0u, 0u };
            if (bn < N) {
                const uint8_t* wp = W + (size_t)bn * (size_t)w_stride
                                  + k_base + (size_t)st_stp * 16;
                bv = __builtin_nontemporal_load((const v20_u32x4*)wp);
            }
            *(v20_u32x2*)(&sB[st_row][st_stp * 4 + 0]) = v20_u32x2{ bv.x, bv.y };
            *(v20_u32x2*)(&sB[st_row][st_stp * 4 + 2]) = v20_u32x2{ bv.z, bv.w };
            __syncthreads();

#pragma unroll 1
            for (int kc = 0; kc < 16; kc += 2) {
                const v20_u32x2 ah = *(const v20_u32x2*)(&sA_hi[tr][half * 16 + kc]);
                const v20_u32x2 al = *(const v20_u32x2*)(&sA_lo[tr][half * 16 + kc]);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const v20_u32x2 bw = *(const v20_u32x2*)(&sB[tc + j * 16][kc]);
                    sub_hi[j] = sdot4_i8x4(ah.x, bw.x, sub_hi[j]);
                    sub_hi[j] = sdot4_i8x4(ah.y, bw.y, sub_hi[j]);
                    sub_lo[j] = sdot4_i8x4(al.x, bw.x, sub_lo[j]);
                    sub_lo[j] = sdot4_i8x4(al.y, bw.y, sub_lo[j]);
                }
            }
            if (half == 0) __syncthreads();
        }

        /* 3. Close group g: apply split activation scales and per-(row, 128) weight bf16 scale. */
        float sb[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int n = n0 + tc + j * 16;
            if (n < N) {
                const uint16_t* s_row = (const uint16_t*)(W + (size_t)n * (size_t)w_stride + (size_t)K);
                sb[j] = bf16_to_f32((uint16_t)ldg_u16(s_row + g));
            } else {
                sb[j] = 0.0f;
            }
        }
        const float sa_hi = sSA_hi[tr];
        const float sa_lo = sSA_lo[tr];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc[j] = __builtin_fmaf(
                __builtin_fmaf((float)sub_hi[j], sa_hi, (float)sub_lo[j] * sa_lo),
                sb[j], acc[j]);
        }
        if (g + 1 < G) __syncthreads();
    }

    if (tr < M) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int n = n0 + tc + j * 16;
            if (n < N) Y[(size_t)tr * (size_t)y_ld + (size_t)n] = acc[j];
        }
    }
}

/* ================================================================== tiled kernel (M > 16)
 *
 * 256 threads = 4 wave64s arranged as 16x16 (tr = tid >> 4, tc = tid & 15).
 * Block tile: TM = 64, TN = 64, KC = 32 (4 KC chunks per 128-element scale group).
 * Both sX[64][34] and sW[64][34] store pre-widened float values (17.4 KiB LDS total):
 *   - Stride 34 floats (136B, 8-byte aligned): 34 * (0..15) mod 32 hits all 16 even banks,
 *     so float2 ds_read_b64 has 0 bank conflicts on sW and 100% broadcast on sX.
 *   - Inner compute loop runs pure f32 FMAs with zero dtype conversion overhead.
 *   - ~60 VGPRs/lane -> V20_WAVES(2), 0 VGPR spills.
 */
constexpr int kTileThreads = 256;


/* Split-int8 sdot4 tiled GEMM for M > 16 (TM=32 WAVES=3 for 17<=M<=32, TM=64 WAVES=2 for M>32),
 * TN=64, KC=64, post-barrier 1-half software prefetch for HBM2 weight loads (zero vmcnt stall). */
template <int TM, int WAVES, bool X_ALIGN16, bool W_NT>
__global__ __launch_bounds__(kTileThreads) V20_WAVES(WAVES) void logits_i8_sdot4_tiled_kernel(
    const uint16_t* __restrict__ X, const uint8_t* __restrict__ W,
    float* __restrict__ Y, int M, int N, int K, int G,
    int x_ld, int w_stride, int y_ld) {
    static_assert(TM == 32 || TM == 64, "TM must be 32 or 64");
    constexpr int MI = TM / 16;

    __shared__ __align__(16) uint32_t sA_hi[TM][kSdotM16PadA];
    __shared__ __align__(16) uint32_t sA_lo[TM][kSdotM16PadA];
    __shared__ __align__(16) uint32_t sB[kSdotM16TN][kSdotM16PadB];
    __shared__ __align__(16) float    sSA_hi[TM];
    __shared__ __align__(16) float    sSA_lo[TM];

    const int tid    = (int)threadIdx.x;
    const int tr     = tid >> 4; /* 0..15 */
    const int tc     = tid & 15; /* 0..15 */
    const int m0     = (int)blockIdx.y * TM;
    const int n0     = (int)blockIdx.x * kSdotM16TN;
    const int st_row = tid >> 2; /* 0..63 */
    const int st_stp = tid & 3;  /* 0..3 */
    const int bn     = n0 + st_row;
    const bool bn_ok = (bn < N);
    const uint8_t* w_base = bn_ok ? (W + (size_t)bn * (size_t)w_stride + (size_t)st_stp * 16) : nullptr;

    float acc[MI][4];
#pragma unroll
    for (int i = 0; i < MI; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;
    }

    /* Prefetch (g=0, half=0) weight vector from HBM2. */
    v20_u32x4 bv_cur{ 0u, 0u, 0u, 0u };
    if (G > 0 && bn_ok) {
        bv_cur = W_NT ? __builtin_nontemporal_load((const v20_u32x4*)w_base)
                      : *(const __attribute__((address_space(1))) v20_u32x4*)w_base;
    }

    for (int g = 0; g < G; ++g) {
        /* 1. Cooperatively quantize X[m0..m0+TM-1, g*128..g*128+127] into split-int8. */
#pragma unroll
        for (int i = 0; i < MI; ++i) {
            const int r  = tr + i * 16;
            const int xm = m0 + r;
            float xf[8];
            if (xm < M) {
                const size_t x_off = (size_t)xm * (size_t)x_ld
                                   + (size_t)g * kGroup + (size_t)tc * 8;
                const v20_u32x4 xv = load_bf16x8<X_ALIGN16>(X + x_off);
                xf[0] = bf16w_lo(xv.x); xf[1] = bf16w_hi(xv.x);
                xf[2] = bf16w_lo(xv.y); xf[3] = bf16w_hi(xv.y);
                xf[4] = bf16w_lo(xv.z); xf[5] = bf16w_hi(xv.z);
                xf[6] = bf16w_lo(xv.w); xf[7] = bf16w_hi(xv.w);
            } else {
#pragma unroll
                for (int k = 0; k < 8; ++k) xf[k] = 0.0f;
            }

            float local_amax = 0.0f;
#pragma unroll
            for (int k = 0; k < 8; ++k) local_amax = fmaxf(local_amax, fabsf(xf[k]));
            const float amax = v20_xor_max<16>(local_amax);

            const bool finite_a = (bits_of(amax) < 0x7f800000u);
            const bool ok_hi    = finite_a && (amax >= 1e-36f);
            const bool ok_lo    = finite_a && (amax >= 1e-33f);
            const float s_hi    = ok_hi ? (amax * (1.0f / 127.0f)) : 0.0f;
            const float inv_hi  = ok_hi ? (127.0f / amax)          : 0.0f;
            const float s_lo    = ok_lo ? (s_hi * (1.0f / 127.0f)) : 0.0f;
            const float inv_lo  = ok_lo ? (127.0f * inv_hi)        : 0.0f;

            uint32_t hi0 = 0u, hi1 = 0u, lo0 = 0u, lo1 = 0u;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int qh = (int)fminf(fmaxf(rintf(xf[k] * inv_hi), -127.0f), 127.0f);
                const float rem = __builtin_fmaf(-(float)qh, s_hi, xf[k]);
                const int ql = (int)fminf(fmaxf(rintf(rem * inv_lo), -127.0f), 127.0f);
                hi0 |= ((uint32_t)qh & 0xFFu) << (8 * k);
                lo0 |= ((uint32_t)ql & 0xFFu) << (8 * k);
            }
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int qh = (int)fminf(fmaxf(rintf(xf[4 + k] * inv_hi), -127.0f), 127.0f);
                const float rem = __builtin_fmaf(-(float)qh, s_hi, xf[4 + k]);
                const int ql = (int)fminf(fmaxf(rintf(rem * inv_lo), -127.0f), 127.0f);
                hi1 |= ((uint32_t)qh & 0xFFu) << (8 * k);
                lo1 |= ((uint32_t)ql & 0xFFu) << (8 * k);
            }
            *(v20_u32x2*)(&sA_hi[r][tc * 2]) = v20_u32x2{ hi0, hi1 };
            *(v20_u32x2*)(&sA_lo[r][tc * 2]) = v20_u32x2{ lo0, lo1 };
            if (tc == 0) {
                sSA_hi[r] = s_hi;
                sSA_lo[r] = s_lo;
            }
        }

        int32_t sub_hi[MI][4];
        int32_t sub_lo[MI][4];
#pragma unroll
        for (int i = 0; i < MI; ++i) {
#pragma unroll
            for (int j = 0; j < 4; ++j) { sub_hi[i][j] = 0; sub_lo[i][j] = 0; }
        }

        /* 2. Two KC=64 halves per 128-element group.
         * Prefetch of next half is issued AFTER __syncthreads() so the barrier never stalls
         * on vmcnt(0) for the upcoming HBM2 load! */
#pragma unroll 1
        for (int half = 0; half < 2; ++half) {
            *(v20_u32x2*)(&sB[st_row][st_stp * 4 + 0]) = v20_u32x2{ bv_cur.x, bv_cur.y };
            *(v20_u32x2*)(&sB[st_row][st_stp * 4 + 2]) = v20_u32x2{ bv_cur.z, bv_cur.w };
            __syncthreads();

            if (bn_ok) {
                const int nxt_g = g + half;
                const int nxt_h = 1 - half;
                if (nxt_g < G) {
                    const uint8_t* wp = w_base + (size_t)nxt_g * kGroup + (size_t)nxt_h * 64;
                    bv_cur = W_NT ? __builtin_nontemporal_load((const v20_u32x4*)wp)
                                  : *(const __attribute__((address_space(1))) v20_u32x4*)wp;
                }
            }

#pragma unroll 1
            for (int kc = 0; kc < 16; kc += 2) {
                v20_u32x2 bw[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    bw[j] = *(const v20_u32x2*)(&sB[tc + j * 16][kc]);
                }
#pragma unroll
                for (int i = 0; i < MI; ++i) {
                    const v20_u32x2 ah = *(const v20_u32x2*)(&sA_hi[tr + i * 16][half * 16 + kc]);
                    const v20_u32x2 al = *(const v20_u32x2*)(&sA_lo[tr + i * 16][half * 16 + kc]);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        sub_hi[i][j] = sdot4_i8x4(ah.x, bw[j].x, sub_hi[i][j]);
                        sub_hi[i][j] = sdot4_i8x4(ah.y, bw[j].y, sub_hi[i][j]);
                        sub_lo[i][j] = sdot4_i8x4(al.x, bw[j].x, sub_lo[i][j]);
                        sub_lo[i][j] = sdot4_i8x4(al.y, bw[j].y, sub_lo[i][j]);
                    }
                }
            }
            if (half == 0) __syncthreads();
        }

        /* 3. Close group g. */
        float sb[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int n = n0 + tc + j * 16;
            if (n < N) {
                const uint16_t* s_row = (const uint16_t*)(W + (size_t)n * (size_t)w_stride + (size_t)K);
                sb[j] = bf16_to_f32((uint16_t)ldg_u16(s_row + g));
            } else {
                sb[j] = 0.0f;
            }
        }
#pragma unroll
        for (int i = 0; i < MI; ++i) {
            const float sha = sSA_hi[tr + i * 16];
            const float sla = sSA_lo[tr + i * 16];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float gdot = __builtin_fmaf((float)sub_hi[i][j], sha, (float)sub_lo[i][j] * sla);
                acc[i][j] = __builtin_fmaf(gdot, sb[j], acc[i][j]);
            }
        }
        if (g + 1 < G) __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < MI; ++i) {
        const int xm = m0 + tr + i * 16;
        if (xm >= M) continue;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int n = n0 + tc + j * 16;
            if (n < N) Y[(size_t)xm * (size_t)y_ld + n] = acc[i][j];
        }
    }
}

}  /* namespace */

/* 3-operand logits_gemm schema: [x (bf16), lm_head (i8 + tail bf16 scales), logits (f32)]. */
extern "C" int v20_rad_logits_gemm_i8(const RadArgs* a, RadStream stream) {
    if (!a) return V20_NO(RAD_E_INVAL);

    const RadTensor* X = v20_opt(a, 0);
    const RadTensor* W = v20_opt(a, 1);
    const RadTensor* Y = v20_opt(a, 2);
    if (!X || !W || !Y) return V20_NO(RAD_E_INVAL);
    if (!v20_is_bf16(X) || !v20_is_i8(W) || !v20_is_f32(Y)) return V20_NO(RAD_E_DTYPE);
    if (!v20_contig(W)) return V20_NO(RAD_E_STRIDE);

    const long long N = v20_geti_or(a, "n_vocab", W->rank >= 2 ? v20_dim(W, 0) : 0);
    const long long K = v20_geti_or(a, "n_embd",  W->rank >= 2 ? v20_dim(W, 1) : 0);
    if (N < 1 || K < kGroup || (K % kGroup) != 0 || N > 0x7fffffffLL || K > 0x7fffffffLL)
        return V20_NO(RAD_E_SHAPE);

    const long long stride = lm_i8_row_bytes(K);
    /* Runtime ctx.cpp passes declared shape {n_vocab, n_embd}; also accept {n_vocab, stride}. */
    if (W->rank != 2 || W->shape[0] != N || (W->shape[1] != K && W->shape[1] != stride))
        return V20_NO(RAD_E_SHAPE);

    long long M = 0, My = 0;
    const long long x_ld = v20_rows_pitch(X, K, &M);
    const long long y_ld = v20_rows_pitch(Y, N, &My);
    if (x_ld < K || y_ld < N) return V20_NO(RAD_E_STRIDE);
    if (M < 1 || M > 0x7fffffffLL || My < M) return V20_NO(RAD_E_SHAPE);
    if (!v20_aligned(v20_p(W), 16)) return V20_NO(RAD_E_ALIGN);

    const bool x_al16 = v20_aligned(v20_p(X), 16) && ((x_ld % 8) == 0);
    const long long G = K / kGroup;
    const hipStream_t st = (hipStream_t)stream;

    const uint16_t* Xp = (const uint16_t*)v20_p(X);
    const uint8_t*  Wp = (const uint8_t*)v20_p(W);
    float*          Yp = (float*)v20_wp(Y);

    if (M <= 4) {
        const int mt = (M == 1) ? 1 : ((M <= 2) ? 2 : 4);
        const size_t x_bytes = (size_t)mt * (size_t)K * sizeof(uint16_t);
        if (x_bytes <= 60 * 1024) {
            constexpr int kWBlk = kStreamLdsThreads / kWave;
            const unsigned max_blk = (unsigned)((N + kWBlk - 1) / kWBlk);
            const unsigned nb = (max_blk < 512u) ? max_blk : 512u;
            const dim3 grid(nb);
            const dim3 block(kStreamLdsThreads);
#define V20_LGI8_SLDS(MTV)                                                                      \
            do {                                                                                \
                if (x_al16) {                                                                   \
                    logits_i8_stream_nt_lds_kernel<MTV, true><<<grid, block, x_bytes, st>>>(    \
                        Xp, Wp, Yp, (int)M, (int)N, (int)K, (int)G,                             \
                        (int)x_ld, (int)stride, (int)y_ld);                                     \
                } else {                                                                        \
                    logits_i8_stream_nt_lds_kernel<MTV, false><<<grid, block, x_bytes, st>>>(   \
                        Xp, Wp, Yp, (int)M, (int)N, (int)K, (int)G,                             \
                        (int)x_ld, (int)stride, (int)y_ld);                                     \
                }                                                                               \
            } while (0)
            if (mt == 1)      V20_LGI8_SLDS(1);
            else if (mt == 2) V20_LGI8_SLDS(2);
            else              V20_LGI8_SLDS(4);
#undef V20_LGI8_SLDS
        } else {
            constexpr int kWBlk = kStreamThreads / kWave;
            const unsigned max_blk = (unsigned)((N + kWBlk - 1) / kWBlk);
            const unsigned nb = (max_blk < 1024u) ? max_blk : 1024u;
            const dim3 grid(nb);
            const dim3 block(kStreamThreads);
#define V20_LGI8_STRM(MTV)                                                                      \
            do {                                                                                \
                if (x_al16) {                                                                   \
                    logits_i8_stream_nt_kernel<MTV, true><<<grid, block, 0, st>>>(              \
                        Xp, Wp, Yp, (int)M, (int)N, (int)K, (int)G,                             \
                        (int)x_ld, (int)stride, (int)y_ld);                                     \
                } else {                                                                        \
                    logits_i8_stream_nt_kernel<MTV, false><<<grid, block, 0, st>>>(             \
                        Xp, Wp, Yp, (int)M, (int)N, (int)K, (int)G,                             \
                        (int)x_ld, (int)stride, (int)y_ld);                                     \
                }                                                                               \
            } while (0)
            if (mt == 1)      V20_LGI8_STRM(1);
            else if (mt == 2) V20_LGI8_STRM(2);
            else              V20_LGI8_STRM(4);
#undef V20_LGI8_STRM
        }
    } else if (M <= 16) {
        const dim3 grid((unsigned)((N + kSdotM16TN - 1) / kSdotM16TN), 1u);
        const dim3 block(kSdotM16Threads);
        if (x_al16) {
            logits_i8_sdot4_m16_kernel<true><<<grid, block, 0, st>>>(
                Xp, Wp, Yp, (int)M, (int)N, (int)K, (int)G,
                (int)x_ld, (int)stride, (int)y_ld);
        } else {
            logits_i8_sdot4_m16_kernel<false><<<grid, block, 0, st>>>(
                Xp, Wp, Yp, (int)M, (int)N, (int)K, (int)G,
                (int)x_ld, (int)stride, (int)y_ld);
        }
    } else if (M <= 32) {
        const dim3 grid((unsigned)((N + kSdotM16TN - 1) / kSdotM16TN), 1u);
        const dim3 block(kTileThreads);
        if (x_al16) {
            logits_i8_sdot4_tiled_kernel<32, 3, true, true><<<grid, block, 0, st>>>(
                Xp, Wp, Yp, (int)M, (int)N, (int)K, (int)G,
                (int)x_ld, (int)stride, (int)y_ld);
        } else {
            logits_i8_sdot4_tiled_kernel<32, 3, false, true><<<grid, block, 0, st>>>(
                Xp, Wp, Yp, (int)M, (int)N, (int)K, (int)G,
                (int)x_ld, (int)stride, (int)y_ld);
        }
    } else {
        const dim3 grid((unsigned)((N + kSdotM16TN - 1) / kSdotM16TN), (unsigned)((M + 63) / 64));
        const dim3 block(kTileThreads);
        const bool w_nt = (M <= 64);
        if (x_al16 && w_nt) {
            logits_i8_sdot4_tiled_kernel<64, 2, true, true><<<grid, block, 0, st>>>(
                Xp, Wp, Yp, (int)M, (int)N, (int)K, (int)G,
                (int)x_ld, (int)stride, (int)y_ld);
        } else if (x_al16) {
            logits_i8_sdot4_tiled_kernel<64, 2, true, false><<<grid, block, 0, st>>>(
                Xp, Wp, Yp, (int)M, (int)N, (int)K, (int)G,
                (int)x_ld, (int)stride, (int)y_ld);
        } else if (w_nt) {
            logits_i8_sdot4_tiled_kernel<64, 2, false, true><<<grid, block, 0, st>>>(
                Xp, Wp, Yp, (int)M, (int)N, (int)K, (int)G,
                (int)x_ld, (int)stride, (int)y_ld);
        } else {
            logits_i8_sdot4_tiled_kernel<64, 2, false, false><<<grid, block, 0, st>>>(
                Xp, Wp, Yp, (int)M, (int)N, (int)K, (int)G,
                (int)x_ld, (int)stride, (int)y_ld);
        }
    }

    return hipGetLastError() == hipSuccess ? RAD_OK : V20_NO(RAD_E_DEVICE);
}

/* ================================================================== logit_rerank (i8 head)
 *
 * Rescores R <= 64 candidate global ids per row against the stored v20.i8lm.r128 head rows,
 * sorts descending by f32 score (ties to lower global id, pads id=-1 val=-inf last), and writes
 * idx, val, and optional f32 pairs ([id_bits, val]). Safe when idx aliases idx_in.
 */
constexpr int kRerankMaxR = 64;

template <bool X_ALIGN16>
__global__ __launch_bounds__(256) void logit_rerank_i8_kernel(
    const uint16_t* __restrict__ X, const uint8_t* __restrict__ W,
    const int32_t* IN, int32_t* IDX,
    float* __restrict__ VAL, float* __restrict__ PAIRS,
    int M, int R, int K, int G, long long voff, long long NV,
    int x_ld, long long w_stride, int in_ld, int idx_ld, int val_ld, int pr_ld) {
    __shared__ int32_t s_id[kRerankMaxR];
    __shared__ float   s_val[kRerankMaxR];

    const int m    = (int)blockIdx.x;
    if (m >= M) return;
    const int tid  = (int)threadIdx.x;
    const int lane = tid & (kWave - 1);
    const int wave = tid >> 6; /* 0..3 */
    const int q    = lane >> 3; /* 0..7: 8 groups in parallel */
    const int kl   = lane & 7;  /* 0..7: 16 elems/lane */

    const uint16_t* x_row = X + (size_t)m * x_ld;
    const int32_t*  in_row = IN + (size_t)m * in_ld;

    for (int r = wave; r < R; r += 4) {
        const long long g_id = (long long)in_row[r];
        const long long loc  = g_id - voff;
        if (g_id < 0 || loc < 0 || loc >= NV) {
            if (lane == 0) {
                s_id[r]  = -1;
                s_val[r] = -INFINITY;
            }
            continue;
        }
        const uint8_t*  w_row = W + (size_t)loc * (size_t)w_stride;
        const uint16_t* s_row = (const uint16_t*)(w_row + (size_t)K);

        float acc = 0.0f;
        for (int g = q; g < G; g += 8) {
            const size_t k_off = (size_t)g * kGroup + (size_t)kl * 16u;
            const v20_u32x4 x0 = load_bf16x8<X_ALIGN16>(x_row + k_off);
            const v20_u32x4 x1 = load_bf16x8<X_ALIGN16>(x_row + k_off + 8u);
            const v20_u32x4 wv = *(const __attribute__((address_space(1))) v20_u32x4*)(w_row + k_off);
            float wf[16];
            unpack_i8x16_f32(wv, wf);
            const float sub = dot_bf16x16_wf16(x0, x1, wf);
            const float sc  = bf16_to_f32((uint16_t)ldg_u16(s_row + g));
            acc = __builtin_fmaf(sub, sc, acc);
        }
        acc = v20_xor_sum<64>(acc);
        if (lane == 0) {
            s_id[r]  = (int32_t)g_id;
            s_val[r] = acc;
        }
    }
    __syncthreads();

    if (tid == 0) {
        uint64_t used_mask = 0ull;
        int32_t* idx_row = IDX + (size_t)m * idx_ld;
        float*   val_row = VAL + (size_t)m * val_ld;
        float*   pr_row  = PAIRS ? (PAIRS + (size_t)m * pr_ld) : nullptr;

        for (int o = 0; o < R; ++o) {
            int best = -1;
            int32_t bid = -1;
            float   bv  = -INFINITY;
            for (int c = 0; c < R; ++c) {
                if ((used_mask >> c) & 1ull) continue;
                const int32_t cid = s_id[c];
                if (cid < 0) continue;
                const float cv = s_val[c];
                if (best < 0 || cv > bv || (cv == bv && cid < bid)) {
                    best = c;
                    bid  = cid;
                    bv   = cv;
                }
            }
            if (best >= 0) used_mask |= (1ull << best);
            const int32_t oid = (best >= 0) ? bid : -1;
            const float   ov  = (best >= 0) ? bv  : -INFINITY;
            idx_row[o] = oid;
            val_row[o] = ov;
            if (pr_row) {
                pr_row[2 * o + 0] = __int_as_float(oid);
                pr_row[2 * o + 1] = ov;
            }
        }
    }
}

extern "C" int v20_rad_logit_rerank_i8(const RadArgs* a, RadStream stream) {
    if (!a) return V20_NO(RAD_E_INVAL);
    const char* dt = v20_gets(a, "dtype");
    if (dt && std::strcmp(dt, "bf16") != 0) return V20_NO(RAD_E_DTYPE);

    const RadTensor* X   = v20_opt(a, 0);
    const RadTensor* W   = v20_opt(a, 1);
    const RadTensor* IN  = v20_opt(a, 2);
    const RadTensor* IDX = v20_opt(a, 3);
    const RadTensor* VAL = v20_opt(a, 4);
    const RadTensor* PR  = v20_opt(a, 5);
    if (!X || !W || !IN || !IDX || !VAL) return V20_NO(RAD_E_INVAL);
    if (!v20_is_bf16(X) || !v20_is_i8(W) || !v20_is_i32(IN) ||
        !v20_is_i32(IDX) || !v20_is_f32(VAL))
        return V20_NO(RAD_E_DTYPE);
    if (v20_has(PR) && !v20_is_f32(PR)) return V20_NO(RAD_E_DTYPE);

    const long long R    = v20_geti_or(a, "R", 0);
    const long long NV   = v20_geti_or(a, "n_vocab", 0);
    const long long K    = v20_geti_or(a, "n_embd", 0);
    const long long voff = v20_geti_or(a, "vocab_off", 0);
    if (R < 1 || R > kRerankMaxR || NV < 1 || K < kGroup || (K % kGroup) != 0)
        return V20_NO(RAD_E_SHAPE);

    const long long xnel = v20_numel(X);
    if (xnel < K || (xnel % K) != 0) return V20_NO(RAD_E_SHAPE);
    const long long M = xnel / K;
    if (M < 1 || M > 0x7fffffffLL) return V20_NO(RAD_E_SHAPE);

    long long xrows = 0, inrows = 0, idxrows = 0, valrows = 0, prrows = 0;
    const long long x_ld   = v20_rows_pitch(X, K, &xrows);
    const long long in_ld  = v20_rows_pitch(IN, R, &inrows);
    const long long idx_ld = v20_rows_pitch(IDX, R, &idxrows);
    const long long val_ld = v20_rows_pitch(VAL, R, &valrows);
    const long long pr_ld  = v20_has(PR) ? v20_rows_pitch(PR, R * 2, &prrows) : 0;
    if (x_ld < K || in_ld < R || idx_ld < R || val_ld < R) return V20_NO(RAD_E_STRIDE);
    if (xrows < M || inrows < M || idxrows < M || valrows < M) return V20_NO(RAD_E_SHAPE);
    if (v20_has(PR) && (pr_ld < R * 2 || prrows < M)) return V20_NO(RAD_E_SHAPE);
    if (!v20_contig(W)) return V20_NO(RAD_E_STRIDE);
    if (!v20_aligned(v20_p(W), 16)) return V20_NO(RAD_E_ALIGN);

    const long long w_stride = lm_i8_row_bytes(K);
    if (W->rank != 2 || W->shape[0] != NV || (W->shape[1] != K && W->shape[1] != w_stride))
        return V20_NO(RAD_E_SHAPE);
    const bool x_al16 = ((((uintptr_t)v20_p(X)) & 15u) == 0u) && ((x_ld & 7LL) == 0LL);
    const hipStream_t st = (hipStream_t)stream;

    const uint16_t* Xp   = (const uint16_t*)v20_p(X);
    const uint8_t*  Wp   = (const uint8_t*)v20_p(W);
    const int32_t*  INp  = (const int32_t*)v20_p(IN);
    int32_t*        IDXp = (int32_t*)v20_wp(IDX);
    float*          VALp = (float*)v20_wp(VAL);
    float*          PRp  = v20_has(PR) ? (float*)v20_wp(PR) : nullptr;

    if (x_al16) {
        logit_rerank_i8_kernel<true><<<dim3((unsigned)M), dim3(256u), 0, st>>>(
            Xp, Wp, INp, IDXp, VALp, PRp, (int)M, (int)R, (int)K, (int)(K / kGroup),
            voff, NV, (int)x_ld, w_stride, (int)in_ld, (int)idx_ld, (int)val_ld, (int)pr_ld);
    } else {
        logit_rerank_i8_kernel<false><<<dim3((unsigned)M), dim3(256u), 0, st>>>(
            Xp, Wp, INp, IDXp, VALp, PRp, (int)M, (int)R, (int)K, (int)(K / kGroup),
            voff, NV, (int)x_ld, w_stride, (int)in_ld, (int)idx_ld, (int)val_ld, (int)pr_ld);
    }
    return hipGetLastError() == hipSuccess ? RAD_OK : V20_NO(RAD_E_DEVICE);
}
