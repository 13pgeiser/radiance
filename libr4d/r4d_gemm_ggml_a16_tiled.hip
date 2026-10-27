// r4d_gemm_ggml_a16_tiled.hip - r4d_gemm_ggml_a16_tiled: llama.cpp's Q8_0, Q4_K and Q6_K against
// an f16 activation at prefill row counts, gfx1201. C[M,N] = A[M,K] @ W[N,K]^T, bf16 C, fp32
// accumulate, W the planes as r4d_layout.cpp's "ggml" section stores them: the decode row's
// operands, unchanged.
//
// The decode kernel reads the activation per 16-row n-tile, so at a prefill chunk it is read N/16
// times. Here a block of eight waves, two over M and four over N, covers 64 x 64 of C (the 64 x 64
// arm of r4d_gemm_bf16_nt_tiled), and only the activation goes through LDS: a 64-deep slab of 64
// rows, staged once and read by the four waves along N. The weight is not staged. Its codes are
// already in fragment order, so each wave reads its own n-tile's codes and scale records straight
// from global memory through the decode kernel's policies (r4d_ggml.h), one load feeding the WMMA
// of the wave's two m-tiles; the two waves on one n-tile meet in the cache.
//
// The arithmetic is the decode kernel's. A block walks all of K with no split, so the two rows sum
// in different orders: tests hold both to an f64 decode, never to each other.
//
// The staged slab is in dynamic LDS (R4D_DYN_LDS), which tests/r4d_emu poisons per block, so a
// missing barrier shows; no scheduling-group barriers.
#include "r4d.h"
#include "r4d_gemm_args.h"
#include "r4d_common.h"
#include "r4d_emit.h"
#include "r4d_launch.h"
#include "r4d_ggml.h"
#include <cstdint>

#define R4D_GGT_BK    64                  // K per staged slab: four WMMA k steps
// sA's row pitch in f16, 144 bytes, as in r4d_gemm_bf16_nt_tiled: a fragment read's sixteen rows
// land on distinct bank pairs, and a staged chunk is one aligned 16-byte store.
#define R4D_GGT_PITCH (R4D_GGT_BK + 8)
#define R4D_GGT_WM    2                   // waves over M
#define R4D_GGT_WN    4                   // waves over N
#define R4D_GGT_MT    2                   // 16-row m-tiles a wave
#define R4D_GGT_BM    (R4D_GGT_WM * R4D_GGT_MT * 16)
#define R4D_GGT_BN    (R4D_GGT_WN * 16)
#define R4D_GGT_NTHR  (R4D_GGT_WM * R4D_GGT_WN * 32)
#define R4D_GGT_MIN_M 65                  // the rows' band; the decode rows serve up to 64
#define R4D_GGT_MAX_M 65536

// The lane's A fragment from sA, the pointer at the lane's row and half-K: elements 0-3 at k 0-3
// and 4-7 at k 8-11 (fragP's reads, r4d_gdn_wmma.h), one 8-byte read each.
__device__ __forceinline__ ggml_v8h ggt_fragS(const uint16_t* p) {
  const unsigned long long* q = (const unsigned long long*)p;
  union { unsigned long long w[2]; ggml_v8h f; } x;
  x.w[0] = q[0];
  x.w[1] = q[2];
  return x.f;
}

template <int F>
__global__ __launch_bounds__(R4D_GGT_NTHR) void r4d_gemm_ggml_a16_tiled_kernel(
    const uint16_t* __restrict__ A, const void* __restrict__ Wq, const void* __restrict__ Ws,
    uint16_t* __restrict__ C, int M, int K, int N) {
  typedef GgmlPolicy<F> P;
  constexpr int BK = R4D_GGT_BK, PITCH = R4D_GGT_PITCH, MT = R4D_GGT_MT, NTHR = R4D_GGT_NTHR;
  constexpr int CPR = BK / 8;                     // 16-byte chunks a staged row
  constexpr int AL = R4D_GGT_BM * CPR / NTHR;     // chunks a thread stages
  constexpr int SPU = P::UNIT / BK;               // slabs a scale record covers
  constexpr int LPS = BK / P::KPB;                // code loads a slab
  constexpr int SPL = P::KPB / 16;                // k steps a code load
  static_assert(AL * NTHR == R4D_GGT_BM * CPR && SPU * BK == P::UNIT && LPS * P::KPB == BK &&
                    BK % P::GS == 0,
                "a slab is whole chunks a thread, whole code loads and whole groups, a unit whole "
                "slabs");
  R4D_DYN_LDS(ggml_u4, lds);                        // sA: BM rows of PITCH f16
  uint16_t* const sA = (uint16_t*)lds;

  const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
  const int wm = wave / R4D_GGT_WN, wn = wave % R4D_GGT_WN;
  // Blocks in groups of eight activation bands, M fastest within a group, as r4d_gemm_bf16_nt_tiled
  // orders them: the blocks in flight share weight tiles, so a weight past the MALL is read once a
  // group rather than once a band.
  constexpr unsigned kGroupM = 8;
  const unsigned per = kGroupM * gridDim.x, lin = blockIdx.y * gridDim.x + blockIdx.x;
  const unsigned band0 = lin / per * kGroupM, pos = lin % per, left = gridDim.y - band0;
  const unsigned gm = left < kGroupM ? left : kGroupM;
  const int m0 = (int)(band0 + pos % gm) * R4D_GGT_BM, n0 = (int)(pos / gm) * R4D_GGT_BN;

  // N is whole n-tiles but not whole blocks: a wave past it reads the last tile, reaching every
  // barrier, and stores nothing.
  const int tiles = N / 16, nt = n0 / 16 + wn;
  const typename P::W w = P::at(Wq, Ws, N, K, nt < tiles ? nt : tiles - 1, 0, lane);

  // Staging: chunk c = tid + NTHR * i is row c / CPR, elements (c % CPR) * 8. Rows past M re-read
  // the last one; their results are never stored.
  ggml_gu4 asrc[AL];
  ggml_u4* adst[AL];
#pragma unroll
  for (int i = 0; i < AL; ++i) {
    const int c = tid + NTHR * i, r = c / CPR, e = (c % CPR) * 8;
    const int gr = m0 + r < M ? m0 + r : M - 1;
    asrc[i] = (ggml_gu4)(const ggml_u4*)(A + (size_t)gr * K + e);
    adst[i] = (ggml_u4*)(sA + r * PITCH + e);
  }
  const uint16_t* const fa = sA + (wm * MT * 16 + (lane & 15)) * PITCH + 4 * (lane >> 4);

  ggml_u4 ra[AL];                                   // the next slab, in registers
#pragma unroll
  for (int i = 0; i < AL; ++i) ra[i] = asrc[i][0];

  const ggml_v8h ones = (ggml_v8h)((_Float16)1.0f);
  v8f acc[MT], gacc[MT], asum[MT];
#pragma unroll
  for (int i = 0; i < MT; ++i) acc[i] = gacc[i] = asum[i] = (v8f)(0.f);

  const int units = K / P::UNIT;
  for (int u = 0; u < units; ++u) {
    const typename P::Rec r = P::rec(w, u);
    // Not unrolled: unrolled, the prefetch branch ends a basic block per slab and machine sinking
    // moves every slab's folds into the unit's last one, so all of a unit's group results are live
    // at once (254 VGPRs at Q4_K, scratch at Q6_K).
#pragma unroll 1
    for (int sl = 0; sl < SPU; ++sl) {
      typename P::Codes c[LPS];
#pragma unroll
      for (int b = 0; b < LPS; ++b) c[b] = P::codes(w, u, sl * LPS + b);
      lds_barrier();                              // the previous slab's fragments are all read
#pragma unroll
      for (int i = 0; i < AL; ++i) *adst[i] = ra[i];
      lds_barrier();
      const int kn = (u * SPU + sl + 1) * BK;
      if (kn < K) {
#pragma unroll
        for (int i = 0; i < AL; ++i) ra[i] = asrc[i][kn / 8];
      }
#pragma unroll
      for (int b = 0; b < LPS; ++b)
#pragma unroll
        for (int s = 0; s < SPL; ++s) {
          const int ks = (b * SPL + s) * 16;      // K into the slab, so a group's ends are constant
          const bool first = ks % P::GS == 0;
          const ggml_v8h bf = P::bfrag(c[b], s);
#pragma unroll
          for (int i = 0; i < MT; ++i) {
            const ggml_v8h af = ggt_fragS(fa + i * 16 * PITCH + ks);
            gacc[i] = first ? ggml_mma(af, bf, (v8f)(0.f)) : ggml_mma(af, bf, gacc[i]);
            if constexpr (P::MIN)
              asum[i] = first ? ggml_mma(af, ones, (v8f)(0.f)) : ggml_mma(af, ones, asum[i]);
          }
          if ((ks + 16) % P::GS == 0) {
            // The one index the loop leaves to run time, where a unit is several slabs: S and O
            // take it as a shift and as a lane of the record's vector, both selected in registers.
            const int j = (sl * BK + ks) / P::GS;
            const float sc = P::S(r, j);
#pragma unroll
            for (int i = 0; i < MT; ++i)
#pragma unroll
              for (int e = 0; e < 8; ++e) acc[i][e] = fmaf(gacc[i][e], sc, acc[i][e]);
            if constexpr (P::MIN) {
              const float o = P::O(r, j);
#pragma unroll
              for (int i = 0; i < MT; ++i)
#pragma unroll
                for (int e = 0; e < 8; ++e) acc[i][e] = fmaf(asum[i][e], -o, acc[i][e]);
            }
          }
        }
    }
  }

  // Lane l holds column l % 16 of its n-tile and rows 8 (l / 16) + e of each m-tile.
  if (nt < tiles) {
    const int n = nt * 16 + (lane & 15);
#pragma unroll
    for (int i = 0; i < MT; ++i) {
      const int mb = m0 + (wm * MT + i) * 16 + 8 * (lane >> 4);
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int m = mb + e;
        if (m < M) C[(size_t)m * N + n] = (uint16_t)(bf16_hi_rne_nan(acc[i][e]) >> 16);
      }
    }
  }
}

extern "C" int r4d_gemm_ggml_a16_tiled(long a, long wq, long ws, long c, int M, int K, int N,
                                       int form, long stream) {
  const int unit = r4d_ggml::unit(form);
  if (!unit) return RAD_E_DTYPE;
  if (M < 1 || M > R4D_GGT_MAX_M || N < 16 || N % 16 || K < unit || K % unit) return RAD_E_SHAPE;
  const dim3 grid((unsigned)((N + R4D_GGT_BN - 1) / R4D_GGT_BN),
                  (unsigned)((M + R4D_GGT_BM - 1) / R4D_GGT_BM)),
      block((unsigned)R4D_GGT_NTHR);
  const uint32_t lds = (uint32_t)(R4D_GGT_BM * R4D_GGT_PITCH * sizeof(uint16_t));
  const uint16_t* Ap = (const uint16_t*)(uintptr_t)a;
  const void* Wp = (const void*)(uintptr_t)wq;
  const void* Sp = (const void*)(uintptr_t)ws;
  uint16_t* Cp = (uint16_t*)(uintptr_t)c;
  const RadStream st = (RadStream)(uintptr_t)stream;
  switch (form) {
    case r4d_ggml::Q8_0:
      return R4D_EMIT(st, r4d_gemm_ggml_a16_tiled_kernel<r4d_ggml::Q8_0>, grid, block, lds, Ap, Wp,
                      Sp, Cp, M, K, N);
    case r4d_ggml::Q4_K:
      return R4D_EMIT(st, r4d_gemm_ggml_a16_tiled_kernel<r4d_ggml::Q4_K>, grid, block, lds, Ap, Wp,
                      Sp, Cp, M, K, N);
    case r4d_ggml::Q6_K:
      return R4D_EMIT(st, r4d_gemm_ggml_a16_tiled_kernel<r4d_ggml::Q6_K>, grid, block, lds, Ap, Wp,
                      Sp, Cp, M, K, N);
    default:
      return RAD_E_DTYPE;
  }
}

// ============================================================== the plugin ABI entry point
//
// One shim for the three prefill rows, the decode shim's checks at the prefill band; `dtype` picks
// the form. No split and no scratch.
extern "C" int r4d_rad_gemm_ggml_a16_tiled(const RadArgs* a, RadStream s) {
  const int form = r4d_ggml::form_of(r4d_gets(a, "dtype"));
  if (form < 0) return R4D_NO(RAD_E_DTYPE);
  GemmOps g;
  int rc = gemm_ops(a, &g, 1);
  if (rc != RAD_OK) return rc;
  /* Any other dtype would read plausible but wrong numbers. */
  if (g.a->dtype != RAD_F16 || g.y->dtype != RAD_BF16) return R4D_NO(RAD_E_DTYPE);
  const int unit = r4d_ggml::unit(form);
  if (g.M < R4D_GGT_MIN_M || g.M > R4D_GGT_MAX_M || g.N % 16 || g.K % unit)
    return R4D_NO(RAD_E_SHAPE);
  /* The K-quants read b_scale as 16-byte records. */
  if (!r4d_aligned(g.bscale->data, 16)) return R4D_NO(RAD_E_ALIGN);
  rc = r4d_gemm_ggml_a16_tiled(r4d_addr(g.a), r4d_addr(g.b), r4d_addr(g.bscale), r4d_addr(g.y),
                               (int)g.M, (int)g.K, (int)g.N, form, (long)(uintptr_t)s);
  return rc == RAD_OK ? RAD_OK : R4D_NO(rc);
}
