/* exl3dense_wmma.hip -- the prefill band of exl3_dense on the matrix cores.
 *
 * WHY. The VALU prefill (exl3_linear_kernel<32>) is one thread an output column, scalar mul + add, and it
 * decodes each 128x128 trellis block and rotates its activation rows again for every row tile: at the 512-row
 * chunks the evaluation runs, about 12 positions a second. A prefill GEMM wants the opposite: decode a weight
 * fragment ONCE, feed it to many activation row blocks, and let WMMA do the arithmetic.
 *
 * HOW. Three launches over the same operands as the VALU row:
 *   1. wmma_prep_kernel     xr[m][k] = f16(had128(f16(a[m][k] * suh[k]))): the very code of the VALU kernel's
 *                           step 1, so xr is bit-identical to what it rotated, written ONCE into the scratch the
 *                           scratch hook sized (M_cap * K * 2 bytes).
 *   2. wmma_gemm_kernel     a workgroup is 128 output columns (8 tiles of 16) x 16*MTX activation rows; four
 *                           waves, two column tiles a wave. A wave walks K in 16-steps: per step it decodes its
 *                           two weight tiles straight from the tile-stream record into WMMA A fragments
 *                           (decode_frag) and multiplies each with MTX activation fragments
 *                           (v_wmma_f32_16x16x16_f16, f32 accumulation): one decoded fragment feeds MTX WMMAs.
 *   3. the epilogue         the accumulators' n-Hadamard (in-lane + lane pair for a tile's 16 n, then the 8
 *                           tiles of the 128-block through LDS), x 1/sqrt(128), x svh, one bf16 (or f32) store:
 *                           the VALU kernel's step 3 with another association of the same sums.
 *
 * NUMERICS. The decode, the f16 rotation, the f32 accumulation and the final rounding are the VALU row's; what
 * differs is the ORDER of the f32 sums (a WMMA reduces 16 k-terms inside the matrix core, the VALU row adds one
 * at a time), so the bits differ in the last place of an f32 sum, and now and then a bf16 rounds the other way.
 * tests/gpu_linear_test.hip states the bound.
 *
 * The decode (Plan, decode_run, decode_frag) and the Hadamard fragments are radiance-exl3's (Dylan Johnston,
 * Apache-2.0; kernels/exl3r4d/exl3r4d_common.hip.h), adopted settings fixed: packed-pair state hash, K = 4 byte
 * shuffle. The mul1 codebook only (the container's), K = 2..7.
 */
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#include "exl3dense.h"
#include "exl3dense_linear.h"
#include "exl3dense_device.hip.h"
#include "rad_plugin.h"

using namespace exl3dense_kernel;

namespace {

typedef _Float16 v8h __attribute__((ext_vector_type(8)));
typedef _Float16 v2h __attribute__((ext_vector_type(2)));
typedef float v8f __attribute__((ext_vector_type(8)));
typedef float v4f __attribute__((ext_vector_type(4)));
typedef unsigned v2u __attribute__((ext_vector_type(2)));
typedef const __attribute__((address_space(1))) unsigned long long* gu64;

#define WAVE32 32

__device__ __forceinline__ void lds_barrier() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

__device__ __forceinline__ float swap16(float x) { return __shfl_xor(x, 16, 32); }

/* ------------------------------------------------------------------ the mul1 trellis decode */

__device__ __forceinline__ unsigned state_hash(unsigned x) { return x * 0x83DCD12Du; }
__device__ __forceinline__ unsigned sad_lo(unsigned x, unsigned acc) { return __builtin_amdgcn_sad_u8(x, 0u, acc); }
__device__ __forceinline__ unsigned sad_hi(unsigned x, unsigned acc) { return __builtin_amdgcn_sad_hi_u8(x, 0u, acc); }

/* Two states -> one dword of two fp16 weights, exllamav3's mul1 codebook: fp16(1024 + bytesum(state *
 * 0x83DCD12D)) * K_INV + K_BIAS, one fp16 FMA each. */
__device__ __forceinline__ unsigned codebook_pair(unsigned s0, unsigned s1) {
    unsigned acc = sad_lo(state_hash(s0), 0x64006400u);
    acc = sad_hi(state_hash(s1), acc);
    const _Float16 kinv = __builtin_bit_cast(_Float16, (unsigned short)0x1EEE);
    const _Float16 kbias = __builtin_bit_cast(_Float16, (unsigned short)0xC931);
    const v2h r = __builtin_elementwise_fma(__builtin_bit_cast(v2h, acc), (v2h){kinv, kinv}, (v2h){kbias, kbias});
    return __builtin_bit_cast(unsigned, r);
}

template <int BITS>
struct Plan {
    static constexpr int WORDS = 8 * BITS;        /* u32 a tile */
    static constexpr int NW = BITS == 7 ? 3 : 2;  /* words a run of four positions touches */
    int woff[2][NW];
    unsigned shift[2];

    __device__ __forceinline__ explicit Plan(int lane) {
        const int n = lane & 15, h = lane >> 4;
        const int base = 32 * (n & 7) + 4 * (n >> 3) + 16 * h;
#pragma unroll
        for (int r = 0; r < 2; r++) {
            const int e3 = (base + 8 * r + 4) * BITS;
            const int de = (e3 - 1) >> 5;
            shift[r] = (unsigned)(32 * (de + 1) - e3);
#pragma unroll
            for (int x = 0; x < NW; x++) woff[r][x] = (de - (NW - 1) + x + WORDS) % WORDS;
        }
    }
};

/* The run's four positions -> two dwords of fp16 pairs. */
template <int BITS, int NW>
__device__ __forceinline__ void decode_run(const unsigned (&w)[NW], unsigned s, unsigned& p01, unsigned& p23) {
    const unsigned lo = __builtin_amdgcn_alignbit(w[NW - 2], w[NW - 1], s);   /* 32 stream bits ending at e3 */
    unsigned mid = 0;
    if constexpr (3 * BITS + 16 > 32) {
        const unsigned hi = NW == 3 ? __builtin_amdgcn_alignbit(w[0], w[1], s) : (w[0] >> s);
        mid = __builtin_amdgcn_alignbit(hi, lo, 16);
    }
    unsigned st[4];
#pragma unroll
    for (int i = 0; i < 4; i++) {
        const int off = (3 - i) * BITS;
        st[i] = off + 16 <= 32 ? __builtin_amdgcn_ubfe(lo, off, 16) : __builtin_amdgcn_ubfe(mid, off - 16, 16);
    }
    p01 = codebook_pair(st[0], st[1]);
    p23 = codebook_pair(st[2], st[3]);
}

/* The lane's A fragment of one tile: element e is W_hat[k = 8 (e >> 2) + 4 h + (e & 3)][n = lane % 16]. */
template <int BITS, int NW>
__device__ __forceinline__ v8h decode_frag(const unsigned (&w)[2][NW], const unsigned (&shift)[2]) {
    union { unsigned u[4]; v8h f; } x;
    decode_run<BITS, NW>(w[0], shift[0], x.u[0], x.u[2]);
    decode_run<BITS, NW>(w[1], shift[1], x.u[1], x.u[3]);
    return x.f;
}

__device__ __forceinline__ v8h frag_a8(const unsigned char* base, unsigned off) {
    union { unsigned long long w[2]; v8h f; } x;
    x.w[0] = *(const unsigned long long*)(base + off);
    x.w[1] = *(const unsigned long long*)(base + off + 16);
    return x.f;
}

__device__ __forceinline__ v8f mma(v8h wf, v8h af, v8f c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(wf, af, c);
}

/* ------------------------------------------------------------------ the output Hadamard fragments */

__device__ __forceinline__ void had8(float (&v)[8]) {   /* unnormalised natural-order 8-point */
#pragma unroll
    for (int s = 1; s < 8; s <<= 1)
#pragma unroll
        for (int e = 0; e < 8; e++)
            if (!(e & s)) {
                const float a = v[e], b = v[e + s];
                v[e] = a + b;
                v[e + s] = a - b;
            }
}

/* In-lane over e, then over h (the lane pair): the tile's 16-point transform. */
__device__ __forceinline__ void had16_lane(float (&v)[8], float sgn_h) {
    had8(v);
#pragma unroll
    for (int e = 0; e < 8; e++) v[e] = v[e] * sgn_h + swap16(v[e]);
}

__device__ __forceinline__ void lds_put(float* dst, const float (&v)[8]) {
    *(v4f*)dst = (v4f){v[0], v[1], v[2], v[3]};
    *(v4f*)(dst + 4) = (v4f){v[4], v[5], v[6], v[7]};
}

/* The 8-point transform over tiles: out = sum over t2 of (-1)^popcount(t & t2) * tile t2. */
__device__ __forceinline__ void had_tiles(const float* xs, int t, int lane, float (&out)[8]) {
#pragma unroll
    for (int e = 0; e < 8; e++) out[e] = 0.f;
#pragma unroll
    for (int t2 = 0; t2 < 8; t2++) {
        const float sg = (__builtin_popcount(t & t2) & 1) ? -1.f : 1.f;
        const v4f a = *(const v4f*)(xs + t2 * 256 + lane * 8);
        const v4f b = *(const v4f*)(xs + t2 * 256 + lane * 8 + 4);
#pragma unroll
        for (int e = 0; e < 4; e++) {
            out[e] = out[e] + sg * a[e];
            out[4 + e] = out[4 + e] + sg * b[e];
        }
    }
}

/* ------------------------------------------------------------------ launch 1: rotate the activations */

__global__ __launch_bounds__(128) void wmma_prep_kernel(
    const unsigned short* __restrict__ a, int a_bf16, long long a_pitch,
    const unsigned short* __restrict__ suh, unsigned short* __restrict__ xr, long long K) {
    __shared__ float col[128];
    const int tid = (int)threadIdx.x;
    const long long k0 = (long long)blockIdx.x * 128;
    const long long m = blockIdx.y;
    const unsigned short* arow = a + m * a_pitch + k0;
    const float av = a_bf16 ? bf16_to_float(arow[tid]) : half_to_float(arow[tid]);
    col[tid] = half_to_float(f32_to_f16(av * half_to_float(suh[k0 + tid])));
    __syncthreads();
    had128_shared(col, tid);
    xr[m * K + k0 + tid] = f32_to_f16(col[tid]);
}

/* ------------------------------------------------------------------ launch 2: the WMMA GEMM */

/* One workgroup: 128 output columns x 16*MTX rows. 4 waves, NPW = 2 column tiles each. */
template <int BITS, int MTX>
__global__ __launch_bounds__(128) void wmma_gemm_kernel(
    const unsigned* __restrict__ rec, const unsigned short* __restrict__ xr,
    const unsigned short* __restrict__ svh, void* __restrict__ y, int y_f32, long long y_pitch,
    long long M, long long N, long long K) {
    constexpr int NPW = 2;
    constexpr int NW = Plan<BITS>::NW;
    constexpr int WORDS = Plan<BITS>::WORDS;
    const float kRS = kHadScale;                   /* the VALU kernel's 1/sqrt(128), the same constant */
    __shared__ float xs[8 * 256];                  /* the 8 tiles of one row block, 32 lanes x 8 */

    const int lane = (int)(threadIdx.x & 31);
    const int wave = __builtin_amdgcn_readfirstlane((int)(threadIdx.x >> 5));
    const int h = lane >> 4;
    const long long cb = blockIdx.x;                       /* the 128-column block */
    const long long m0 = (long long)blockIdx.y * 16 * MTX;
    const long long nt = N / 16;                           /* tiles along n: the record's tile stride */
    const long long kt_n = K / 16;

    Plan<BITS> plan(lane);
    const unsigned* tb[NPW];                               /* this wave's tile column bases, k step 0 */
#pragma unroll
    for (int j = 0; j < NPW; j++) tb[j] = rec + (cb * 8 + wave * NPW + j) * WORDS;

    /* The activation row each fragment reads: clamped, rows past M compute and are never stored. */
    const unsigned char* arow[MTX];
#pragma unroll
    for (int r = 0; r < MTX; r++) {
        long long row = m0 + 16 * r + (lane & 15);
        row = row < M ? row : M - 1;
        arow[r] = (const unsigned char*)(xr + row * K) + 8 * h;
    }

    v8f acc[NPW][MTX];
#pragma unroll
    for (int j = 0; j < NPW; j++)
#pragma unroll
        for (int r = 0; r < MTX; r++) acc[j][r] = (v8f){0, 0, 0, 0, 0, 0, 0, 0};

    for (long long kt = 0; kt < kt_n; ++kt) {
        v8h wf[NPW];
#pragma unroll
        for (int j = 0; j < NPW; j++) {
            const unsigned* t = tb[j] + kt * nt * WORDS;
            unsigned w[2][NW];
#pragma unroll
            for (int r = 0; r < 2; r++)
#pragma unroll
                for (int x = 0; x < NW; x++) w[r][x] = t[plan.woff[r][x]];
            wf[j] = decode_frag<BITS, NW>(w, plan.shift);
        }
#pragma unroll
        for (int r = 0; r < MTX; r++) {
            const v8h af = frag_a8(arow[r], (unsigned)(kt * 32));
#pragma unroll
            for (int j = 0; j < NPW; j++) acc[j][r] = mma(wf[j], af, acc[j][r]);
        }
    }

    /* the epilogue, one 16-row block at a time */
    const float sgn_h = h ? -1.f : 1.f;
#pragma unroll
    for (int r = 0; r < MTX; r++) {
#pragma unroll
        for (int j = 0; j < NPW; j++) {
            float v[8];
#pragma unroll
            for (int e = 0; e < 8; e++) v[e] = acc[j][r][e];
            had16_lane(v, sgn_h);
            lds_put(xs + (wave * NPW + j) * 256 + lane * 8, v);
        }
        lds_barrier();
        const long long row = m0 + 16 * r + (lane & 15);
#pragma unroll
        for (int o = 0; o < NPW; o++) {
            const int t = wave * NPW + o;
            float out[8];
            had_tiles(xs, t, lane, out);
            const long long n0 = cb * 128 + 16 * t + 8 * h;
            if (row < M) {
#pragma unroll
                for (int e = 0; e < 8; e++) {
                    const float val = (out[e] * kRS) * half_to_float(svh[n0 + e]);
                    const long long at = row * y_pitch + n0 + e;
                    if (y_f32) ((float*)y)[at] = val;
                    else       ((unsigned short*)y)[at] = f32_to_bf16(val);
                }
            }
        }
        lds_barrier();
    }
}

template <int BITS, int MTX>
int launch_gemm(const Exl3LinearCall& c, const unsigned short* xr, hipStream_t s) {
    const dim3 grid((unsigned)(c.N / 128), (unsigned)((c.M + 16 * MTX - 1) / (16 * MTX)));
    hipLaunchKernelGGL((wmma_gemm_kernel<BITS, MTX>), grid, dim3(128), 0, s,
                       (const unsigned*)c.codes, xr, c.svh, (void*)c.y, c.y_f32, (long long)c.y_pitch,
                       (long long)c.M, (long long)c.N, (long long)c.K);
    return hipPeekAtLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}

#ifndef EXL3DENSE_WMMA_MTX
#define EXL3DENSE_WMMA_MTX 4
#endif

}  /* namespace */

extern "C" int64_t exl3dense_wmma_scratch(const RadArgs* a) {
    const int64_t M = rad_args_geti_or(a, "M", 0);
    const int64_t K = rad_args_geti_or(a, "K", 0);
    if (M <= 0 || K <= 0) return 0;
    return ((M * K * 2) + 255) & ~(int64_t)255;
}

extern "C" int exl3dense_wmma_launch(const RadArgs* a, RadStream stream) {
    Exl3LinearCall c{};
    const int rc = exl3dense_linear_args(a, &c);
    if (rc != RAD_OK) return rc;
    if (c.bits < 2 || c.bits > 7 || c.codebook != EXL3_CB_MUL1) return RAD_E_DTYPE;
    /* `M` is the band's CAPACITY (RAD_PROLE_CAPACITY), which the scratch was sized for; the rows are
     * the operands' and may exceed it (the KL mode's lm_head issues a row a prompt position plus a
     * row a sequence). The rotated activations of one pass fit the scratch, so a larger step is
     * served in passes of as many rows as it holds. */
    const int64_t pass_rows = a->scratch ? a->scratch_bytes / (c.K * 2) : 0;
    if (pass_rows < 1) return RAD_E_SCRATCH;
    hipStream_t s = (hipStream_t)stream;
    unsigned short* xr = (unsigned short*)a->scratch;
    constexpr int MTX = EXL3DENSE_WMMA_MTX;

    for (int64_t m0 = 0; m0 < c.M; m0 += pass_rows) {
        Exl3LinearCall p = c;
        p.M = c.M - m0 < pass_rows ? c.M - m0 : pass_rows;
        p.a = (const unsigned short*)c.a + m0 * c.a_pitch;
        p.y = c.y_f32 ? (uint16_t*)((float*)c.y + m0 * c.y_pitch) : c.y + m0 * c.y_pitch;

        hipLaunchKernelGGL(wmma_prep_kernel, dim3((unsigned)(p.K / 128), (unsigned)p.M), dim3(128), 0, s,
                           (const unsigned short*)p.a, p.a_dtype == RAD_BF16 ? 1 : 0, (long long)p.a_pitch,
                           p.suh, xr, (long long)p.K);
        if (hipPeekAtLastError() != hipSuccess) return RAD_E_DEVICE;

        int r = RAD_E_DTYPE;
        switch (p.bits) {
        case 2: r = launch_gemm<2, MTX>(p, xr, s); break;
        case 3: r = launch_gemm<3, MTX>(p, xr, s); break;
        case 4: r = launch_gemm<4, MTX>(p, xr, s); break;
        case 5: r = launch_gemm<5, MTX>(p, xr, s); break;
        case 6: r = launch_gemm<6, MTX>(p, xr, s); break;
        case 7: r = launch_gemm<7, MTX>(p, xr, s); break;
        default: break;
        }
        if (r != RAD_OK) return r;
    }
    return RAD_OK;
}
