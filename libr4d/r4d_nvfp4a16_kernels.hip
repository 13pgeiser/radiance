// r4d_nvfp4a16_kernels.hip -- the NVFP4 (W4A16) kernels for the gemm_nvfp4a16 row, gfx1201.
//
// Weight as NVIDIA (ModelOpt) stores it, planes:
//   codes  e2m1  U8 [N, K/2]   two codes per byte, the even k in the LOW nibble
//   scale  e4m3  U8 [N, K/16]  one block scale per 16 of K
//   global f32   scalar         one per tensor; multiplies the e4m3 scale
//   dequant w[n,k] = e2m1(code) * (e4m3(scale[n, k/16]) * global)
//
// Launches (the f32 global is a DEVICE pointer, loaded in the kernel):
//   void r4d_nvfp4_gemv(const uint8_t* codes, const uint8_t* scale_e4m3, const float* global,
//                       const __hip_bfloat16* x, __hip_bfloat16* y, int M, int N, int K, hipStream_t s);
//       y[m,n] = *global * sum_k (e2m1 * e4m3)[n,k] * x[m,k];  M = 1..64, K % 256 == 0, N % 16 == 0,
//       f32 accumulate: the full-line WMMA below (two launches above 32 rows).
//   void r4d_nvfp4_dequant_bf16(const uint8_t* codes, const uint8_t* scale_e4m3, const float* global,
//                               __hip_bfloat16* w, int N, int K, hipStream_t s);
//       w[n,k] = bf16(e2m1 * e4m3 * *global) for the prefill's bf16 gemm_nt.

#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <cstdint>
#include <cstddef>

namespace r4d {

// ---- quant formats --------------------------------------------------------
// e2m1 code (0..15) -> float. magnitude {0,.5,1,1.5,2,3,4,6}, sign bit 8.
__host__ __device__ __forceinline__ float e2m1f(int c) {
    static const float m[8] = { 0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f };
    const float v = m[c & 7];
    return (c & 8) ? -v : v;
}
// e4m3 byte -> float. 1 sign, 4 exp (bias 7), 3 mantissa; 0x7f/0xff (NaN) -> 0.
__host__ __device__ __forceinline__ float e4m3f(unsigned b) {
    if (b == 0x7f || b == 0xff) return 0.f;
    const int s = (b >> 7) & 1, e = (b >> 3) & 0xf, mm = b & 7;
    const float v = (e == 0) ? (float)mm / 512.f : ldexpf(1.f + (float)mm / 8.f, e - 7);
    return s ? -v : v;
}
// ---- dequant NVFP4 -> bf16 (prefill) ---------------------------------------
// w[n,k] = bf16(e2m1 * e4m3 * global). Reads codes (uint4 = 32 codes) + scale
// (uint16 = 2), writes 32 bf16 (4 x uint4). One thread per 32-element unit.
__global__ void dequant_nvfp4(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ scale,
                              const float* __restrict__ global, __hip_bfloat16* __restrict__ w, int N, int K) {
    const int unit = blockIdx.x * blockDim.x + threadIdx.x;
    const int units = N * (K / 32);
    if (unit >= units) return;
    const float gl = *global;
    const int n = unit / (K / 32), u = unit % (K / 32);
    const uint8_t* c  = codes + (size_t)n * (K / 2) + (size_t)u * 16;
    const uint8_t* sc = scale + (size_t)n * (K / 16) + (size_t)u * 2;
    uint4 ca  = *reinterpret_cast<const uint4*>(c);
    uint16_t sb = *reinterpret_cast<const uint16_t*>(sc);
    const float s0 = e4m3f((unsigned)(sb & 0xffu)) * gl;
    const float s1 = e4m3f((unsigned)(sb >> 8)) * gl;
    __hip_bfloat16 o[32];
#pragma unroll
    for (int j = 0; j < 8; ++j) { o[j]      = __float2bfloat16(e2m1f((ca.x >> (j << 2)) & 0xfu) * s0);
                                  o[8 + j]  = __float2bfloat16(e2m1f((ca.y >> (j << 2)) & 0xfu) * s0);
                                  o[16 + j] = __float2bfloat16(e2m1f((ca.z >> (j << 2)) & 0xfu) * s1);
                                  o[24 + j] = __float2bfloat16(e2m1f((ca.w >> (j << 2)) & 0xfu) * s1); }
    uint4* dst = reinterpret_cast<uint4*>(w + (size_t)n * K + (size_t)u * 32);
#pragma unroll
    for (int j = 0; j < 4; ++j) dst[j] = *reinterpret_cast<const uint4*>(&o[j * 8]);
}

// ---- GEMM M = 1..32: full-line bf16 WMMA, the weight as the B operand ---------
// One block is one 16-column tile (16 weight rows n) and 8 waves that split K. The unit of work
// is a super-chunk of 256 k (128 code bytes of a row): lane (n = lane % 16, half h = lane / 16)
// loads 64 contiguous code bytes of its row, so the two lanes of a row read one whole 128-byte
// line. Half 0 holds the chunks 0,1 of the super-chunk, half 1 the chunks 2,3, both k-halves of
// each 16-k group. Eight permlanex16 swaps give each lane the k-half words it needs from the
// other half's chunks. A group's 8 codes decode to bf16 exactly (v_perm tables, no rounding),
// one WMMA a group with C = 0, and the group's e4m3 scale folds into the f32 accumulator with
// an FMA: in the D fragment the 8 values of a lane share the column n, so a lane needs one
// scale a group. The 8 waves meet once in LDS; the global multiplies once in f32.
// Sum order: super-chunks wave, wave + 8, ..., then chunk, then group. It depends on K alone,
// so a row's bits are the same at every M (a verify step's row 0 equals a plain decode of it).
// Needs K % 256 == 0 and N % 16 == 0. MT 16-row token tiles; MR rows a lane folds (MR < 8 only
// when M <= MR, the other rows are zero).
typedef float r4d_v4f __attribute__((ext_vector_type(4)));   // an A/B fragment: 8 bf16
typedef float r4d_v8f_ __attribute__((ext_vector_type(8)));   // a C/D fragment
typedef unsigned r4d_u4_ __attribute__((ext_vector_type(4)));
#define R4D_NV4L_KW 8

__device__ __forceinline__ unsigned r4d_nv4l_swap16(unsigned v) {
    return (unsigned)__builtin_amdgcn_permlanex16((int)v, (int)v, 0x76543210, (int)0xfedcba98, false, false);
}
// 8 e2m1 codes (k = 0..7; byte b holds k = 2b in the low nibble, 2b+1 in the high) -> 8 bf16.
// e2m1 magnitudes 0..7 = 0, .5, 1, 1.5, 2, 3, 4, 6 are exact in bf16: two 8-entry byte tables.
__device__ __forceinline__ r4d_v4f r4d_nv4l_dec8(unsigned w) {
    const unsigned ml = w & 0x07070707u, mh = (w >> 4) & 0x07070707u;
    unsigned hl = __builtin_amdgcn_perm(0x40404040u, 0x3F3F3F00u, ml);   // high bytes
    unsigned hh = __builtin_amdgcn_perm(0x40404040u, 0x3F3F3F00u, mh);
    const unsigned ll = __builtin_amdgcn_perm(0xC0804000u, 0xC0800000u, ml);   // low bytes
    const unsigned lh = __builtin_amdgcn_perm(0xC0804000u, 0xC0800000u, mh);
    hl |= (w << 4) & 0x80808080u;   // the sign bits
    hh |= w & 0x80808080u;
    const unsigned L01 = __builtin_amdgcn_perm(hl, ll, 0x05010400u);   // k0, k2
    const unsigned L23 = __builtin_amdgcn_perm(hl, ll, 0x07030602u);   // k4, k6
    const unsigned H01 = __builtin_amdgcn_perm(hh, lh, 0x05010400u);   // k1, k3
    const unsigned H23 = __builtin_amdgcn_perm(hh, lh, 0x07030602u);   // k5, k7
    r4d_u4_ o;
    o.x = __builtin_amdgcn_perm(H01, L01, 0x05040100u);   // k0, k1
    o.y = __builtin_amdgcn_perm(H01, L01, 0x07060302u);   // k2, k3
    o.z = __builtin_amdgcn_perm(H23, L23, 0x05040100u);   // k4, k5
    o.w = __builtin_amdgcn_perm(H23, L23, 0x07060302u);   // k6, k7
    return __builtin_bit_cast(r4d_v4f, o);
}
template <int MT, int MR>
__global__ __launch_bounds__(R4D_NV4L_KW * 32) void r4d_nv4l(const uint8_t* __restrict__ codes,
        const uint8_t* __restrict__ scale, const float* __restrict__ global,
        const __hip_bfloat16* __restrict__ x, __hip_bfloat16* __restrict__ y, int M, int N, int K) {
    constexpr int KW = R4D_NV4L_KW;
    __shared__ float sP[KW][MT][16][16];
    const int lane = threadIdx.x & 31;
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
    const int c = lane & 15, h = lane >> 4;
    const int n = blockIdx.x * 16 + c;
    const int sch = K >> 8;
    const r4d_u4_* __restrict__ cp = (const r4d_u4_*)(codes + (size_t)n * (K >> 1)) + 4 * h;  // + 8 a super-chunk
    const r4d_u4_* __restrict__ sp = (const r4d_u4_*)(scale + (size_t)n * (K >> 4));          // + 1 a super-chunk
    r4d_v8f_ acc[MT];
#pragma unroll
    for (int t = 0; t < MT; ++t)
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[t][j] = 0.f;
    const r4d_v8f_ zero = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    r4d_u4_ wv[4], sv = {0u, 0u, 0u, 0u};
#pragma unroll
    for (int i = 0; i < 4; ++i) wv[i] = r4d_u4_{0u, 0u, 0u, 0u};
    if (wave < sch) {
#pragma unroll
        for (int i = 0; i < 4; ++i) wv[i] = __builtin_nontemporal_load(cp + 8 * wave + i);
        sv = sp[wave];
    }
    for (int si = wave; si < sch; si += KW) {
        r4d_u4_ cur[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) cur[i] = wv[i];
        const r4d_u4_ cs = sv;
        if (si + KW < sch) {   // the next super-chunk is in flight while this one computes
#pragma unroll
            for (int i = 0; i < 4; ++i) wv[i] = __builtin_nontemporal_load(cp + 8 * (si + KW) + i);
            sv = sp[si + KW];
        }
        unsigned own[4][2], rcv[4][2];   // own: this half's k-half words; rcv: the other half's
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            own[i][0] = h ? cur[i].y : cur[i].x;
            own[i][1] = h ? cur[i].w : cur[i].z;
            rcv[i][0] = r4d_nv4l_swap16(h ? cur[i].x : cur[i].y);
            rcv[i][1] = r4d_nv4l_swap16(h ? cur[i].z : cur[i].w);
        }
        const unsigned scw[4] = {cs.x, cs.y, cs.z, cs.w};
#pragma unroll
        for (int q = 0; q < 4; ++q) {          // chunk (64 k) of the super-chunk
#pragma unroll
            for (int g = 0; g < 4; ++g) {      // 16-k group of the chunk
                const int i = (q & 1) * 2 + (g >> 1), j = g & 1;
                const r4d_v4f b = r4d_nv4l_dec8(((q >> 1) == h) ? own[i][j] : rcv[i][j]);
                const float sc = __builtin_amdgcn_cvt_f32_fp8((int)(scw[q] >> (8 * g)), 0);
                const int k0 = si * 256 + q * 64 + g * 16 + h * 8;
#pragma unroll
                for (int t = 0; t < MT; ++t) {
                    const int m = t * 16 + c;
                    r4d_v4f a = {0.f, 0.f, 0.f, 0.f};
                    if (m < M) a = *(const r4d_v4f*)(x + (size_t)m * K + k0);
                    const r4d_v8f_ d = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, zero);
#pragma unroll
                    for (int jj = 0; jj < MR; ++jj) acc[t][jj] = __builtin_fmaf(d[jj], sc, acc[t][jj]);
                }
            }
        }
    }
#pragma unroll
    for (int t = 0; t < MT; ++t)
#pragma unroll
        for (int j = 0; j < 8; ++j) sP[wave][t][h * 8 + j][c] = acc[t][j];
    __syncthreads();
    const float gl = *global;
    for (int e = threadIdx.x; e < MT * 256; e += KW * 32) {
        const int t = e >> 8, r = (e >> 4) & 15, cc = e & 15;
        const int m = t * 16 + r;
        if (m >= M) continue;
        float sum = 0.f;
#pragma unroll
        for (int w = 0; w < KW; ++w) sum += sP[w][t][r][cc];
        y[(size_t)m * N + blockIdx.x * 16 + cc] = __float2bfloat16(sum * gl);
    }
}
// M = 1..32 in one launch. Rows a lane folds: M itself up to 8 (rounded up), else 8.
static void r4d_nv4l_launch(const uint8_t* codes, const uint8_t* scale, const float* global,
                            const __hip_bfloat16* x, __hip_bfloat16* y, int M, int N, int K,
                            hipStream_t s) {
    const dim3 g(N / 16), b(R4D_NV4L_KW * 32);
    if (M == 1)       r4d_nv4l<1, 1><<<g, b, 0, s>>>(codes, scale, global, x, y, M, N, K);
    else if (M <= 2)  r4d_nv4l<1, 2><<<g, b, 0, s>>>(codes, scale, global, x, y, M, N, K);
    else if (M <= 4)  r4d_nv4l<1, 4><<<g, b, 0, s>>>(codes, scale, global, x, y, M, N, K);
    else if (M <= 16) r4d_nv4l<1, 8><<<g, b, 0, s>>>(codes, scale, global, x, y, M, N, K);
    else              r4d_nv4l<2, 8><<<g, b, 0, s>>>(codes, scale, global, x, y, M, N, K);
}

// ---- launch ----------------------------------------------------------------
void r4d_nvfp4_gemv(const uint8_t* codes, const uint8_t* scale_e4m3, const float* global,
                    const __hip_bfloat16* x, __hip_bfloat16* y, int M, int N, int K, hipStream_t s) {
    if (M <= 32) { r4d_nv4l_launch(codes, scale_e4m3, global, x, y, M, N, K, s); return; }
    r4d_nv4l_launch(codes, scale_e4m3, global, x, y, 32, N, K, s);
    r4d_nv4l_launch(codes, scale_e4m3, global, x + (size_t)32 * K, y + (size_t)32 * N, M - 32, N, K, s);
}

void r4d_nvfp4_dequant_bf16(const uint8_t* codes, const uint8_t* scale_e4m3, const float* global,
                            __hip_bfloat16* w, int N, int K, hipStream_t s) {
    const int units = N * (K / 32), thr = 256;
    dequant_nvfp4<<<(units + thr - 1) / thr, thr, 0, s>>>(codes, scale_e4m3, global, w, N, K);
}

}  // namespace r4d
