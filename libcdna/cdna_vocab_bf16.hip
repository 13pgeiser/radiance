/* cdna_vocab_bf16.hip -- the lm_head projection (`logits_gemm`) and the same tiling under
 * `gemm_nt` at prefill sizes, for AMD CDNA (gfx908, Instinct MI100, Wave64).
 *
 *   y[M,N] = x[M,K] @ w[N,K]^T, f32 accumulate, k ascending.
 *
 * Supports:
 *   - plain bf16 head (no layout hook)
 *   - joined rad.planes quantised head: E4M3 or int8 codes with bf16, f16, or f32 scale on a
 *     {128, 128} block OR a {1, 128} / {1, 256} per-row group block (Gemma 4 and IQ8R).
 */

#include <hip/hip_runtime.h>
#include <cstring>

#include "cdna_plugin.h"
#include "cdna_common.h"
#include "cdna_codecs.h"
#include "cdna_fp8_dequant.h"
#include "cdna_tiling.h"
#include "cdna_args.h"
#include "cdna_launch.h"
#include "rad_planes.h"

namespace {

constexpr int kBlockThreads = 256;
constexpr int kTM           = 128;                     /* activation rows a block */
constexpr int kTN           = 128;                     /* weight rows a block */
constexpr int kKC           = 32;                      /* codes a tile step */
constexpr int kSkinnyMax    = 16;                      /* the MT ceiling of the decode arm */
constexpr int kChunkK       = 128;                     /* the decode arm's activation chunk */

#if defined(__has_builtin)
#  if __has_builtin(__builtin_nontemporal_load)
#    define CDNA_HAS_NT 1
#  endif
#endif
#ifndef CDNA_HAS_NT
#  define CDNA_HAS_NT 0
#endif

__device__ __forceinline__ uint4 widen8(uint4 w)
{
    return make_uint4(bf16x2_to_f16x2(w.x), bf16x2_to_f16x2(w.y), bf16x2_to_f16x2(w.z),
                      bf16x2_to_f16x2(w.w));
}

struct HeadQ {
    const uint8_t* joined_base;
    const uint8_t* codes;        /* [N][K] */
    const uint8_t* scale;        /* [ceil(N / (1 << s_row_shift))][ceil(K / (1 << s_col_shift))] */
    long long code_row;          /* bytes a codes row */
    long long scale_row;         /* bytes a scale row */
    int sdt;                     /* scale dtype: 0 bf16, 1 f16, 2 f32 */
    int cdt;                     /* codes dtype: 0 E4M3, 1 int8 */
    int s_row_shift;             /* 0 for per-row (block[0] == 1), 7 for 128-row blocks */
    int s_col_shift;             /* 7 for 128-col groups, 8 for 256-col groups */
};

__device__ __forceinline__ bool hq_role_eq(const char* a, const char* b)
{
    for (int i = 0; i < RAD_ENC_STR; ++i) {
        if (a[i] != b[i]) return false;
        if (a[i] == '\0') return true;
    }
    return true;
}

__device__ __forceinline__ void hq_resolve_dev(HeadQ& h)
{
    if (!h.joined_base) return;
    const uint8_t* base = h.joined_base;
    const RadPlanesHeader* ph = (const RadPlanesHeader*)base;
    if (ph->magic != RAD_PLANES_MAGIC || ph->n_planes < 1 || ph->n_planes > RAD_ENC_MAX_PLANES)
        return;
    const RadPlanesEntry* entries = (const RadPlanesEntry*)(base + sizeof(RadPlanesHeader));
    for (int i = 0; i < ph->n_planes; ++i) {
        const RadPlanesEntry& e = entries[i];
        const uint8_t* ptr = base + e.offset;
        if (hq_role_eq(e.role, "codes")) {
            h.codes    = ptr;
            h.code_row = e.row_bytes;
            h.cdt      = (e.dtype == RAD_I8) ? 1 : 0;
        } else if (hq_role_eq(e.role, "scale")) {
            h.scale       = ptr;
            h.scale_row   = e.row_bytes;
            h.s_row_shift = (e.block[0] == 128) ? 7 : 0;
            h.s_col_shift = (e.block[1] == 256) ? 8 : 7;
            if      (e.dtype == RAD_BF16) h.sdt = 0;
            else if (e.dtype == RAD_F16)  h.sdt = 1;
            else                          h.sdt = 2;
        }
    }
}

__device__ __forceinline__ float scale_at(const HeadQ h, int n, int k)
{
    const uint8_t* p = h.scale + (long long)(n >> h.s_row_shift) * h.scale_row
                     + (long long)(k >> h.s_col_shift) * (h.sdt == 2 ? 4 : 2);
    if (h.sdt == 2) { float f; __builtin_memcpy(&f, p, 4); return f; }
    const uint16_t u = *(const uint16_t*)p;
    return h.sdt == 1 ? f16_to_f32(u) : bf16_to_f32(u);
}

template <int ALU>
__device__ __forceinline__ void codes8_to_f16x4(const uint2 c, int cdt, const uint16_t* tbl,
                                                uint32_t* w)
{
    const uint32_t d[2] = { c.x, c.y };
    if (!cdt) {
        cdna_e4m3x8_decode<ALU>(tbl, c, w);
        return;
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t pair = (d[j >> 1] >> (16 * (j & 1))) & 0xffffu;
        w[j] = i8x2_to_f16x2(pair);
    }
}

__device__ __forceinline__ uint32_t scale_pair(uint32_t w, float sc)
{
#if defined(__HIP_DEVICE_COMPILE__)
    const uint16_t lo16 = (uint16_t)(w & 0xffffu), hi16 = (uint16_t)(w >> 16);
    const _Float16 a = __builtin_bit_cast(_Float16, lo16);
    const _Float16 b = __builtin_bit_cast(_Float16, hi16);
    const _Float16 s = (_Float16)sc;
    const _Float16 rl = a * s, rh = b * s;
    return (uint32_t)__builtin_bit_cast(uint16_t, rl) |
           ((uint32_t)__builtin_bit_cast(uint16_t, rh) << 16);
#else
    return (uint32_t)f32_to_f16(f16_to_f32((uint16_t)(w & 0xffffu)) * sc) |
           ((uint32_t)f32_to_f16(f16_to_f32((uint16_t)(w >> 16)) * sc) << 16);
#endif
}

template <int NT>
__device__ __forceinline__ uint4 loadw8(const uint16_t* p)
{
#if CDNA_HAS_NT
    if (NT) {
        typedef unsigned int v4u __attribute__((ext_vector_type(4)));
        const v4u t = __builtin_nontemporal_load((const v4u*)p);
        uint4 r;
        __builtin_memcpy(&r, &t, 16);
        return r;
    }
#else
    (void)NT;
#endif
    return *(const uint4*)p;
}

template <int NT>
__device__ __forceinline__ uint2 loadc8(const uint8_t* p)
{
#if CDNA_HAS_NT
    if (NT) {
        typedef unsigned int v2u __attribute__((ext_vector_type(2)));
        const v2u t = __builtin_nontemporal_load((const v2u*)p);
        uint2 r;
        __builtin_memcpy(&r, &t, 8);
        return r;
    }
#else
    (void)NT;
#endif
    return *(const uint2*)p;
}

/* ============================================================ the prefill arm, M > 16 */
template <bool YF32, bool WQ, int ALU>
__global__ void __launch_bounds__(kBlockThreads) CDNA_WAVES(2)
gemm_tiled_kernel(const uint16_t* __restrict__ a, const uint16_t* __restrict__ b, HeadQ h,
                  void* __restrict__ y, int M, int N, int K, int a_ld, int y_ld)
{
    (void)b;
    __shared__ __align__(16) uint16_t sA[kTM * kKC];
    __shared__ __align__(16) uint16_t sB[kTN * kKC];

    const int tid = (int)threadIdx.x;
    __shared__ __align__(16) uint16_t sTbl[CDNA_E4M3_TBL];
    if (WQ && !ALU) cdna_e4m3_f16_init(sTbl, tid, kBlockThreads);
    const uint16_t* const tbl = (WQ && !ALU) ? sTbl : (const uint16_t*)nullptr;
    const int m0 = (int)blockIdx.y * kTM;
    const int n0 = (int)blockIdx.x * kTN;
    const int rg = tid >> 4, cg = tid & 15;
    if (WQ) hq_resolve_dev(h);

    float acc[8][8];
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[i][j] = 0.0f;

    const int m_r = m0 + rg * 8, n_c = n0 + cg * 8;

    for (int k0 = 0; k0 < K; k0 += kKC) {
#pragma unroll
        for (int j = tid; j < kTM * (kKC / 8); j += kBlockThreads) {
            const int mm = j / (kKC / 8), c8 = j % (kKC / 8);
            const int m = m0 + mm, k = k0 + c8 * 8;
            uint4 w = make_uint4(0, 0, 0, 0);
            if (m < M && k + 8 <= K) {
                w = *(const uint4*)(a + (long long)m * a_ld + k);
            } else if (m < M && k < K) {
                uint16_t tmp[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                for (int e = 0; e < 8 && k + e < K; ++e) tmp[e] = a[(long long)m * a_ld + k + e];
                __builtin_memcpy(&w, tmp, 16);
            }
            *(uint4*)&sA[srow(mm, c8, kKC)] = widen8(w);
        }
#pragma unroll
        for (int j = tid; j < kTN * (kKC / 8); j += kBlockThreads) {
            const int nn = j / (kKC / 8), c8 = j % (kKC / 8);
            const int n = n0 + nn, k = k0 + c8 * 8;
            uint4 staged = make_uint4(0, 0, 0, 0);
            if (n < N && k < K) {
                if (WQ) {
                    const uint2 c = *(const uint2*)(h.codes + (long long)n * h.code_row + k);
                    uint32_t w[4];
                    codes8_to_f16x4<ALU>(c, h.cdt, tbl, w);
                    const float sc = scale_at(h, n, k);
                    staged = make_uint4(scale_pair(w[0], sc), scale_pair(w[1], sc),
                                        scale_pair(w[2], sc), scale_pair(w[3], sc));
                } else if (k + 8 <= K) {
                    staged = widen8(*(const uint4*)(b + (long long)n * K + k));
                } else {
                    uint16_t tmp[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                    for (int e = 0; e < 8 && k + e < K; ++e) tmp[e] = b[(long long)n * K + k + e];
                    uint4 raw;
                    __builtin_memcpy(&raw, tmp, 16);
                    staged = widen8(raw);
                }
            }
            *(uint4*)&sB[srow(nn, c8, kKC)] = staged;
        }
        __syncthreads();

#pragma unroll
        for (int kc = 0; kc < kKC; kc += 2) {
            uint32_t af[8], bf[8];
#pragma unroll
            for (int i = 0; i < 8; ++i)
                af[i] = *(const uint32_t*)&sA[srow_pair(rg * 8 + i, kc, kKC)];
#pragma unroll
            for (int j = 0; j < 8; ++j)
                bf[j] = *(const uint32_t*)&sB[srow_pair(cg * 8 + j, kc, kKC)];
#pragma unroll
            for (int i = 0; i < 8; ++i)
#pragma unroll
                for (int j = 0; j < 8; ++j) acc[i][j] = dot2_f16x2(af[i], bf[j], acc[i][j]);
        }
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int m = m_r + i;
        if (m >= M) break;
        if (n_c + 8 <= N) {
            if (YF32) {
                float* row = (float*)y + (long long)m * y_ld;
#pragma unroll
                for (int j = 0; j < 8; j += 4)
                    *(uint4*)(row + n_c + j) =
                        make_uint4(__float_as_uint(acc[i][j]), __float_as_uint(acc[i][j + 1]),
                                   __float_as_uint(acc[i][j + 2]), __float_as_uint(acc[i][j + 3]));
            } else {
                uint16_t* row = (uint16_t*)y + (long long)m * y_ld;
                uint32_t p[4];
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    p[j] = (uint32_t)f32_to_bf16(acc[i][2 * j]) |
                           ((uint32_t)f32_to_bf16(acc[i][2 * j + 1]) << 16);
                *(uint4*)(row + n_c) = make_uint4(p[0], p[1], p[2], p[3]);
            }
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                if (n_c + j < N) {
                    if (YF32) ((float*)y)[(long long)m * y_ld + n_c + j] = acc[i][j];
                    else ((uint16_t*)y)[(long long)m * y_ld + n_c + j] = f32_to_bf16(acc[i][j]);
                }
            }
        }
    }
}

/* ============================================================ the decode arm, M <= 16 */
template <int MT, bool YF32, int NT, bool WQ, int ALU>
__global__ void __launch_bounds__(kBlockThreads) CDNA_WAVES(4)
logits_skinny_kernel(const uint16_t* __restrict__ x, const uint16_t* __restrict__ w, HeadQ h,
                     void* __restrict__ y, int M, int N, int K, int x_ld, int y_ld)
{
    /* 16 lanes in each DPP row (klane = 0..15) collaborate on ONE vocabulary row `n` across K:
     *   - Each lane reads 8 elements (8 bytes of codes or 16 bytes of bf16) at `k0 + klane * 8`,
     *     so 16 lanes read 128 contiguous K elements (128 or 256 bytes) in one coalesced load.
     *   - A 64-lane wave covers 4 vocabulary rows (subrow = lane >> 4 in 0..3), and 4 waves cover
     *     16 vocabulary rows per block.
     *   - All `MT` query rows (1..16) are accumulated in registers simultaneously from one weight
     *     read, then reduced across the 16 lanes of the DPP row by `cdna_xor_sum<16>`. */
    constexpr int STEPS = MT * (kChunkK / 8);

    __shared__ __align__(16) uint16_t sX[MT * kChunkK];
    __shared__ __align__(16) uint16_t sTbl[CDNA_E4M3_TBL];
    if (WQ && !ALU) cdna_e4m3_f16_init(sTbl, (int)threadIdx.x, kBlockThreads);
    const uint16_t* const tbl = (WQ && !ALU) ? sTbl : (const uint16_t*)nullptr;

    const int lane   = (int)threadIdx.x & (kWave - 1);
    const int warp   = (int)threadIdx.x / kWave;
    const int subrow = lane >> 4;          /* 0..3 within wave */
    const int klane  = lane & 15;          /* 0..15 within 128-K group */
    const int n      = (int)blockIdx.x * 16 + warp * 4 + subrow;
    const bool live  = (n < N);
    if (WQ) hq_resolve_dev(h);

    const uint16_t* wrow = w + (long long)(live ? n : N - 1) * K;
    const int nsteps = M < MT ? M : MT;
    float acc[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    const int kc = klane * 8;
    for (int k0 = 0; k0 < K; k0 += kChunkK) {
        for (int j = (int)threadIdx.x; j < STEPS; j += kBlockThreads) {
            const int r = j / (kChunkK / 8), c8 = j % (kChunkK / 8);
            const int k = k0 + c8 * 8;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (r < nsteps && k + 8 <= K) {
                v = *(const uint4*)(x + (long long)r * x_ld + k);
            } else if (r < nsteps && k < K) {
                uint16_t tmp[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                for (int e = 0; e < 8 && k + e < K; ++e) tmp[e] = x[(long long)r * x_ld + k + e];
                __builtin_memcpy(&v, tmp, 16);
            }
            *(uint4*)&sX[srow(r, c8, kChunkK)] = widen8(v);
        }
        __syncthreads();

        if (live && k0 + kc < K) {
            uint32_t w0, w1, w2, w3;
            float sc = 1.0f;
            if (WQ) {
                const uint8_t* cp = h.codes + (long long)n * h.code_row + k0 + kc;
                sc = scale_at(h, n, k0 + kc);
                uint32_t q[4];
                codes8_to_f16x4<ALU>(loadc8<NT>(cp), h.cdt, tbl, q);
                w0 = q[0]; w1 = q[1]; w2 = q[2]; w3 = q[3];
            } else {
                const uint4 wv = loadw8<NT>(wrow + k0 + kc);
                w0 = bf16x2_to_f16x2(wv.x); w1 = bf16x2_to_f16x2(wv.y);
                w2 = bf16x2_to_f16x2(wv.z); w3 = bf16x2_to_f16x2(wv.w);
            }
#pragma unroll
            for (int m = 0; m < MT; ++m) {
                if (m < nsteps) {
                    const int s = srow_pair(m, kc, kChunkK);
                    float p = 0.0f;
                    p = dot2_f16x2(*(const uint32_t*)&sX[s],     w0, p);
                    p = dot2_f16x2(*(const uint32_t*)&sX[s + 2], w1, p);
                    p = dot2_f16x2(*(const uint32_t*)&sX[s + 4], w2, p);
                    p = dot2_f16x2(*(const uint32_t*)&sX[s + 6], w3, p);
                    acc[m] += WQ ? (p * sc) : p;
                }
            }
        }
        __syncthreads();
    }

    if (live) {
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            if (m < nsteps) {
                const float v = cdna_xor_sum<16>(acc[m]);
                if (klane == 0) {
                    if (YF32) ((float*)y)[(long long)m * y_ld + n] = v;
                    else      ((uint16_t*)y)[(long long)m * y_ld + n] = f32_to_bf16(v);
                }
            }
        }
    }
}

template <bool YF32>
int gemm_launch(long xv, long wv, long yv, int M, int N, int K, int x_ld, int y_ld, int sk, int kb,
                int nt, long stream, const HeadQ* hq = nullptr, int alu = 1)
{
    if (!xv || !wv || !yv) return -1;
    if (M < 1 || N < 1 || K < 1) return -2;
    if (sk > 1) return -2;
    if (kb == 0) kb = kKC;
    if (kb != kKC) return -2;
    if (nt < 0 || nt > 1) return -2;
    if (hq && (K % kKC)) return -2;
    if (K % 8) return -3;
    if (!x_ld) x_ld = K;
    if (!y_ld) y_ld = N;
    if (x_ld % 8) return -3;
    if (y_ld % (YF32 ? 4 : 8)) return -3;
    if (x_ld < K || y_ld < N) return -3;
    if ((xv & 15) || (wv & 15) || (yv & 15)) return -5;

    const uint16_t* x = (const uint16_t*)(uintptr_t)xv;
    const uint16_t* w = (const uint16_t*)(uintptr_t)wv;
    void* y = (void*)(uintptr_t)yv;
    hipStream_t s = (hipStream_t)(uintptr_t)stream;

    HeadQ h;
    std::memset(&h, 0, sizeof h);
    const int wq = hq != nullptr;
    if (hq) {
        h = *hq;
        if (!h.joined_base && (!h.codes || !h.scale)) return -1;
    }

    if (M <= kSkinnyMax) {
#define CDNA_SKINNY(MTV, NTV, WQV, ALUV)                                                         \
    do {                                                                                         \
        const dim3 grid((unsigned)((N + 15) / 16)), block(kBlockThreads);                        \
        CDNA_KLAUNCH(CDNA_KNAME((logits_skinny_kernel<MTV, YF32, NTV, WQV, ALUV>)), grid, block, s, x, w, \
                     h, y, M, N, K, x_ld, y_ld);                                                 \
    } while (0)
#define CDNA_SKINNY_MT(MTV)                                                                      \
    do {                                                                                         \
        if (wq) {                                                                                \
            if (alu) { if (nt) CDNA_SKINNY(MTV, 1, 1, 1); else CDNA_SKINNY(MTV, 0, 1, 1); }      \
            else     { if (nt) CDNA_SKINNY(MTV, 1, 1, 0); else CDNA_SKINNY(MTV, 0, 1, 0); }      \
        } else {                                                                                 \
            if (nt) CDNA_SKINNY(MTV, 1, 0, 0); else CDNA_SKINNY(MTV, 0, 0, 0);                   \
        }                                                                                        \
    } while (0)
        if (M == 1) CDNA_SKINNY_MT(1);
        else if (M <= 2) CDNA_SKINNY_MT(2);
        else if (M <= 4) CDNA_SKINNY_MT(4);
        else if (M <= 8) CDNA_SKINNY_MT(8);
        else CDNA_SKINNY_MT(16);
#undef CDNA_SKINNY_MT
#undef CDNA_SKINNY
    } else {
        const dim3 grid((unsigned)((N + kTN - 1) / kTN), (unsigned)((M + kTM - 1) / kTM));
        const dim3 block(kBlockThreads);
        if (wq) {
            if (alu)
                CDNA_KLAUNCH(CDNA_KNAME((gemm_tiled_kernel<YF32, true, 1>)), grid, block, s, x, w, h, y, M,
                             N, K, x_ld, y_ld);
            else
                CDNA_KLAUNCH(CDNA_KNAME((gemm_tiled_kernel<YF32, true, 0>)), grid, block, s, x, w, h, y, M,
                             N, K, x_ld, y_ld);
        } else
            CDNA_KLAUNCH(CDNA_KNAME((gemm_tiled_kernel<YF32, false, 0>)), grid, block, s, x, w, h, y, M,
                         N, K, x_ld, y_ld);
    }
    return hipGetLastError() == hipSuccess ? 0 : -4;
}

bool float_scale_dt(uint32_t dt)
{
    return dt == RAD_BF16 || dt == RAD_F16 || dt == RAD_F32;
}

/* Admits both untransformed affine ("affine", transform="") AND fwht-rotated IQ8R heads if ever
 * passed, though Gemma 4's output.weight is untransformed "affine" with block {1, 128} and
 * MiniCPM5-bf16's is {128, 128}. */
bool enc_scaled_rows(const RadEncoding* enc, const int* sel, int n)
{
    if (!rad_enc_is(enc, "affine") || enc->transform[0] || enc->n_planes != 2) return false;
    if (n != 2 || !sel) return false;
    const char* want[2] = { "codes", "scale" };
    for (int i = 0; i < 2; ++i) {
        if (sel[i] < 0 || sel[i] >= enc->n_planes) return false;
        if (std::strncmp(enc->plane[sel[i]].role, want[i], RAD_ENC_STR) != 0) return false;
    }
    const RadEncPlane& c = enc->plane[sel[0]];
    const RadEncPlane& sc = enc->plane[sel[1]];
    const bool valid_sblock = (sc.block[0] == 128 || sc.block[0] == 1) &&
                              (sc.block[1] == 128 || sc.block[1] == 256);
    return c.kind == RAD_PLANE_TILED && c.block[0] == 1 && c.block[1] == 1 &&
           (c.dtype == RAD_F8E4M3 || c.dtype == RAD_I8) && sc.kind == RAD_PLANE_TILED &&
           valid_sblock && float_scale_dt(sc.dtype);
}

int rad_gemm_run(const RadArgs* a, RadStream s, int y_is_f32, const char* nkey, const char* kkey, int alu)
{
    if (a->n_t < 3 || !a->t[0].data || !a->t[1].data || !a->t[2].data)
        return CDNA_NO(RAD_E_INVAL);
    const RadTensor* x = &a->t[0];
    const RadTensor* w = &a->t[1];
    const RadTensor* y = &a->t[2];

    HeadQ h;
    std::memset(&h, 0, sizeof h);
    int joined = 0;

    const bool plain = w->dtype == RAD_BF16 && w->rank >= 2;
    if (!plain) {
        if (!y_is_f32) return CDNA_NO(RAD_E_DTYPE);
        if (w->dtype != RAD_F8E4M3 && w->dtype != RAD_I8)
            return CDNA_NO(RAD_E_DTYPE);
        h.joined_base = (const uint8_t*)cdna_p(w);
        joined = 1;
    }
    if (x->dtype != RAD_BF16) return CDNA_NO(RAD_E_DTYPE);
    if (y->dtype != (y_is_f32 ? (uint32_t)RAD_F32 : (uint32_t)RAD_BF16)) return CDNA_NO(RAD_E_DTYPE);

    long long N = cdna_geti_or(a, nkey, 0);
    long long K = cdna_geti_or(a, kkey, 0);
    if (N <= 0) N = cdna_dim(w, 0);
    if (K <= 0) K = cdna_dim(w, 1);
    if (N <= 0 || K <= 0) return CDNA_NO(RAD_E_SHAPE);

    long long M = 0, x_rows = 0;
    const long long y_pitch = cdna_rows_pitch(y, N, &M);
    if (y_pitch < N || M <= 0) return CDNA_NO(RAD_E_STRIDE);
    const long long x_pitch = cdna_rows_pitch(x, K, &x_rows);
    if (x_pitch < K || x_rows < M) return CDNA_NO(RAD_E_STRIDE);
    if (cdna_numel(w) < N * K) return CDNA_NO(RAD_E_SHAPE);
    if (!cdna_contig(w)) return CDNA_NO(RAD_E_STRIDE);
    if (M > (long long)1 << 24 || N > (long long)1 << 28 || K > (long long)1 << 28)
        return CDNA_NO(RAD_E_SHAPE);
    if (!cdna_aligned(cdna_p(x), 16) || !cdna_aligned(cdna_p(w), 16) || !cdna_aligned(cdna_p(y), 16))
        return CDNA_NO(RAD_E_ALIGN);

    const int sk = 1, kb = 0, nt = 0;
    const HeadQ* hp = joined ? &h : nullptr;
    const int e = y_is_f32
        ? gemm_launch<true>(cdna_addr(x), cdna_addr(w), cdna_addr(y), (int)M, (int)N, (int)K,
                            (int)x_pitch, (int)y_pitch, sk, kb, nt, (long)(uintptr_t)s, hp, alu)
        : gemm_launch<false>(cdna_addr(x), cdna_addr(w), cdna_addr(y), (int)M, (int)N, (int)K,
                             (int)x_pitch, (int)y_pitch, sk, kb, nt, (long)(uintptr_t)s, hp, alu);
    if (e == 0) return RAD_OK;
    return CDNA_NO(e == -1 ? RAD_E_INVAL : e == -2 ? RAD_E_SHAPE
                           : e == -3 ? RAD_E_STRIDE : e == -5 ? RAD_E_ALIGN : RAD_E_DEVICE);
}

}  // namespace

extern "C" int cdna_rad_logits_gemm_bf16(const RadArgs* a, RadStream s)
{
    CdnaGemmCfg c;
    cdna_cfg_gemm(a, &c);
    return rad_gemm_run(a, s, 1, "n_vocab", "n_embd", c.impl);
}

extern "C" int cdna_rad_gemm_nt_bf16_tiled(const RadArgs* a, RadStream s)
{
    CdnaGemmCfg c;
    cdna_cfg_gemm(a, &c);
    return rad_gemm_run(a, s, 0, "N", "K", c.impl);
}

extern "C" int cdna_relayout_logits_head(const RadParam* p, int n_p, int operand,
                                         const RadEncoding* enc, const int* sel,
                                         const RadTensor* planes, int n_planes, void* dst,
                                         int64_t dst_bytes)
{
    (void)p; (void)n_p;
    if (operand != 1) return CDNA_NO(RAD_E_UNSUPPORTED);
    return rad_planes_relayout(enc, sel, planes, n_planes, dst, dst_bytes);
}

extern "C" int cdna_layout_logits_head(const RadParam* p, int n_p, int operand,
                                       const RadEncoding* enc, const int* sel,
                                       const RadTensor* planes, int n, RadLayout* out)
{
    (void)p; (void)n_p;
    if (n < 2 || operand != 1) return RAD_E_UNSUPPORTED;
    if (!enc_scaled_rows(enc, sel, n)) return RAD_E_DTYPE;
    return rad_planes_layout(enc, sel, planes, n, out);
}
