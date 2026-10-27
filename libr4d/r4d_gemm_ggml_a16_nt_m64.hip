// r4d_gemm_ggml_a16_nt_m64.hip - r4d_gemm_ggml_a16_nt_m64: llama.cpp's Q8_0, Q4_K and Q6_K against
// an f16 activation for M up to 64, gfx1201. C[M,N] = A[M,K] @ W[N,K]^T, bf16 C, fp32 accumulate,
// W the planes libquant's ggml quantiser writes, stored by r4d_layout.cpp's "ggml" section.
//
// The decomposition of r4d_gemm_w4a16_nt_m64 with one row tile and one column tile a block: grid x
// is the 16-row n-tile, grid y the 16-row m-tile, and SK waves split K, each a whole number of the
// form's units (a superblock of 256 K, or 64 K at Q8_0); the partials are reduced in LDS in a fixed
// split order. One body serves the three forms; what differs is a policy of r4d_ggml.h.
//
// f16 rather than int8: every code of the three forms is exact in f16 and the WMMA's products are
// exact, so the only roundings are the f32 sums and the bf16 store. The f16 WMMA is also the one
// tests/r4d_emu emulates, so the kernel is checked there as it runs here.
//
// The scale is applied to the f32 accumulator, once per group of GS K (32, or 16 at Q6_K): each
// group runs its own WMMA chain from zero, folded in with the group's d * sc. Folded into the B
// fragment instead, d * sc * q would leave f16's exact integers (sc * q reaches 4096 at Q6_K).
//
// Q4_K's weight is d * sc * q - dmin * m, so a group adds S * sum(a * q) - O * sum(a). sum(a) is a
// second WMMA of the same activation fragment against a fragment of ones: it lands in the
// accumulator's own layout (n = lane % 16, m = 8 * (lane / 16) + e), where the lane's weight row
// supplies O. The activation side needs no other operand, so the row reads A as the other f16
// GEMMs do.
#include "r4d.h"
#include "r4d_gemm_args.h"
#include "r4d_common.h"
#include "r4d_emit.h"
#include "r4d_launch.h"
#include "r4d_ggml.h"
#include <cstdint>

#define R4D_GG_MAX_M     64
#define R4D_GG_MAX_BLOCK 1024

typedef __attribute__((address_space(1))) const unsigned long long* gg_gu8;

// The lane's A fragment for k step s: row m0 + lane % 16, from a pointer already at the lane's
// half-K (r4d_gdn_wmma.h's layout, k = 8*(e>>2) + 4*(lane>>4) + (e&3)).
__device__ __forceinline__ ggml_v8h gg_fragA(gg_gu8 p, int s) {
  union { unsigned long long w[2]; ggml_v8h f; } x;
  x.w[0] = p[4 * s];
  x.w[1] = p[4 * s + 2];
  return x.f;
}

template <int F>
__global__ __launch_bounds__(R4D_GG_MAX_BLOCK) void r4d_gemm_ggml_a16_nt_m64_kernel(
    const uint16_t* __restrict__ A, const void* __restrict__ Wq, const void* __restrict__ Ws,
    uint16_t* __restrict__ C, int M, int K, int N, int SK) {
  typedef GgmlPolicy<F> P;
  R4D_DYN_LDS(float, red);              // SK * 256 floats: one 16x16 partial a split
  const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
  const int t = blockIdx.x, mt = blockIdx.y;
  const int Ks = K / SK, k0 = wave * Ks;

  // Activation rows past M are clamped, not masked: their results are never stored.
  int row = mt * 16 + (lane & 15);
  row = row < M ? row : M - 1;
  gg_gu8 pa = (gg_gu8)(const unsigned long long*)(A + (size_t)row * K + k0 + 4 * (lane >> 4));
  const typename P::W w = P::at(Wq, Ws, N, K, t, k0, lane);
  const ggml_v8h ones = (ggml_v8h)((_Float16)1.0f);

  v8f acc = (v8f)(0.f), gacc = acc, asum = acc;
  const int units = Ks / P::UNIT;
  for (int u = 0; u < units; ++u) {
    const typename P::Rec r = P::rec(w, u);
#pragma unroll
    for (int b = 0; b < P::UNIT / P::KPB; ++b) {
      const typename P::Codes c = P::codes(w, u, b);
#pragma unroll
      for (int s = 0; s < P::KPB / 16; ++s) {
        const int kin = b * P::KPB + s * 16;
        const bool first = kin % P::GS == 0;
        const ggml_v8h af = gg_fragA(pa, kin / 16);
        const ggml_v8h bf = P::bfrag(c, s);
        gacc = first ? ggml_mma(af, bf, (v8f)(0.f)) : ggml_mma(af, bf, gacc);
        if constexpr (P::MIN)
          asum = first ? ggml_mma(af, ones, (v8f)(0.f)) : ggml_mma(af, ones, asum);
        if ((kin + 16) % P::GS == 0) {
          const int j = kin / P::GS;
          const float sc = P::S(r, j);
#pragma unroll
          for (int e = 0; e < 8; ++e) acc[e] = fmaf(gacc[e], sc, acc[e]);
          if constexpr (P::MIN) {
            const float o = P::O(r, j);
#pragma unroll
            for (int e = 0; e < 8; ++e) acc[e] = fmaf(asum[e], -o, acc[e]);
          }
        }
      }
    }
    pa += P::UNIT / 16 * 4;
  }

  // Split-K reduction as in r4d_gemm_w4a16_nt_m64, splits summed in order from zero.
#pragma unroll
  for (int e = 0; e < 8; ++e) red[wave * 256 + e * 32 + lane] = acc[e];
  __syncthreads();
  for (int idx = tid; idx < 256; idx += SK * 32) {
    float v = 0.f;
    for (int s = 0; s < SK; ++s) v += red[s * 256 + idx];
    const int l = idx & 31;
    const int n = t * 16 + (l & 15), m = mt * 16 + 8 * (l >> 4) + (idx >> 5);
    if (m < M) C[(size_t)m * N + n] = (uint16_t)(bf16_hi_rne_nan(v) >> 16);
  }
}

extern "C" int r4d_gemm_ggml_a16_nt_m64(long a, long wq, long ws, long c, int M, int K, int N,
                                        int form, int SK, long stream) {
  const int unit = r4d_ggml::unit(form);
  if (!unit) return RAD_E_DTYPE;
  if (M < 1 || M > R4D_GG_MAX_M || N < 16 || N % 16 || K < unit || SK < 1 ||
      SK * 32 > R4D_GG_MAX_BLOCK || K % (SK * unit))
    return RAD_E_SHAPE;
  const dim3 grid((unsigned)(N / 16), (unsigned)((M + 15) / 16)), block((unsigned)(SK * 32));
  const uint32_t lds = (uint32_t)SK * 256 * sizeof(float);
  const uint16_t* Ap = (const uint16_t*)(uintptr_t)a;
  const void* Wp = (const void*)(uintptr_t)wq;
  const void* Sp = (const void*)(uintptr_t)ws;
  uint16_t* Cp = (uint16_t*)(uintptr_t)c;
  const RadStream st = (RadStream)(uintptr_t)stream;
  switch (form) {
    case r4d_ggml::Q8_0:
      return R4D_EMIT(st, r4d_gemm_ggml_a16_nt_m64_kernel<r4d_ggml::Q8_0>, grid, block, lds, Ap, Wp,
                      Sp, Cp, M, K, N, SK);
    case r4d_ggml::Q4_K:
      return R4D_EMIT(st, r4d_gemm_ggml_a16_nt_m64_kernel<r4d_ggml::Q4_K>, grid, block, lds, Ap, Wp,
                      Sp, Cp, M, K, N, SK);
    case r4d_ggml::Q6_K:
      return R4D_EMIT(st, r4d_gemm_ggml_a16_nt_m64_kernel<r4d_ggml::Q6_K>, grid, block, lds, Ap, Wp,
                      Sp, Cp, M, K, N, SK);
    default:
      return RAD_E_DTYPE;
  }
}

// ============================================================== the plugin ABI entry point
//
// One shim for the three rows; `dtype` picks the form. The split is pick_sk's (r4d_gemm_args.h)
// over the form's unit, at a 1024-thread bound.
extern "C" int r4d_rad_gemm_ggml_a16_m64(const RadArgs* a, RadStream s) {
  const int form = r4d_ggml::form_of(r4d_gets(a, "dtype"));
  if (form < 0) return R4D_NO(RAD_E_DTYPE);
  GemmOps g;
  int rc = gemm_ops(a, &g, 1);
  if (rc != RAD_OK) return rc;
  /* Any other dtype would read plausible but wrong numbers. */
  if (g.a->dtype != RAD_F16 || g.y->dtype != RAD_BF16) return R4D_NO(RAD_E_DTYPE);
  const int unit = r4d_ggml::unit(form);
  if (g.M > R4D_GG_MAX_M || g.N % 16 || g.K % unit) return R4D_NO(RAD_E_SHAPE);
  /* The K-quants read b_scale as 16-byte records. */
  if (!r4d_aligned(g.bscale->data, 16)) return R4D_NO(RAD_E_ALIGN);
  const int sk = pick_sk(g.N / 16, g.K, unit, 1, R4D_GG_MAX_BLOCK);
  rc = r4d_gemm_ggml_a16_nt_m64(r4d_addr(g.a), r4d_addr(g.b), r4d_addr(g.bscale), r4d_addr(g.y),
                                (int)g.M, (int)g.K, (int)g.N, form, sk, (long)(uintptr_t)s);
  return rc == RAD_OK ? RAD_OK : R4D_NO(rc);
}
