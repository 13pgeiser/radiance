// r4d_gemm_bf16_nt_tiled.hip - r4d_gemm_bf16_nt_tiled: the bf16 GEMM at prefill row counts, gfx1201.
//
// C[M,N] = A[M,K] @ W[N,K]^T, bf16 in and out, fp32 accumulate: gemm_bf16_nt_m64's arithmetic in a
// block shape that reuses what it loads.
//
// The skinny kernel reads every fragment from global memory and re-reads the whole activation per
// N tile: right at decode, where the weight is the cost, but at a 2048-row prefill chunk the
// activation is read N/16 times and no configuration reaches 50 TF/s.
//
// Here a block of eight waves stages a BM x 64 activation tile and a BN x 64 weight tile through
// LDS, and each wave computes a (BM/2) x (BN/4) patch, so each staged fragment feeds TM or TN WMMA.
// The next K tile is loaded into registers while the current one is computed.
//
// Contract: byte-identical to gemm_bf16_nt_m64. Both accumulate each of SK slices from zero with
// one WMMA per 16 K in ascending order, using the same fragment layout, and sum the slices in
// ascending order from 0.f. SK comes from the same rule (cfg_for), so an op moving between the two
// rows changes no output bit.
//
// Fragment rows are clamped as in the skinny kernel: rows past M or N re-read the last valid row
// and their results are never stored.
#include "r4d.h"
#include "r4d_gemm_args.h"
#include "r4d_common.h"
#include "r4d_gdn_wmma.h"
#include <hip/hip_bf16.h>
#include <cstdint>

#define BT_BK 64                // K per staged tile: four WMMA k steps
// LDS row pitch in elements (144 bytes). A fragment read is sixteen lanes on sixteen rows, 8 bytes
// each; at 36 dwords per row they land on distinct bank pairs, and the upper half-wave's +2 dwords
// fall between them. 144 is a multiple of 16, so a staged chunk is one aligned ds_store_b128.
#define BT_PITCH (BT_BK + 8)
#define BT_WM 2                 // waves over M
#define BT_WN 4                 // waves over N

// TM x TN WMMA tiles a wave; BM = 2*TM*16, BN = 4*TN*16. SPLIT carries the slice sum.
template <int TM, int TN, bool SPLIT>
__global__ __launch_bounds__(256) void r4d_gemm_bf16_nt_tiled_kernel(
    const unsigned short* __restrict__ A, const unsigned short* __restrict__ W,
    __hip_bfloat16* __restrict__ C, int M, int K, int N, int spk) {
  constexpr int BM = BT_WM * TM * 16, BN = BT_WN * TN * 16;
  constexpr int CPR = BT_BK / 8;                  // 16-byte chunks a staged row
  constexpr int AL = BM * CPR / 256, WL = BN * CPR / 256;
  static_assert(AL >= 1 && WL >= 1 && BM * CPR % 256 == 0 && BN * CPR % 256 == 0,
                "a tile is whole 16-byte chunks for every thread");
  __shared__ __attribute__((aligned(16))) unsigned short sA[BM * BT_PITCH];
  __shared__ __attribute__((aligned(16))) unsigned short sW[BN * BT_PITCH];

  const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
  const int wm = wave / BT_WN, wn = wave % BT_WN;
  // Blocks are remapped into groups of 8 activation bands, M fastest within a group. Blocks
  // dispatch in flattened-id order; x-fastest order would read the whole weight once per 128 rows,
  // which halves the rate once the weight exceeds the 64 MB MALL. A group shares weight tiles among
  // blocks in flight and reads the weight once per group; with fewer bands than a group the order
  // is plain M-fastest.
  constexpr unsigned kGroupM = 8;
  const unsigned per = kGroupM * gridDim.x, lin = blockIdx.y * gridDim.x + blockIdx.x;
  const unsigned first = lin / per * kGroupM, r = lin % per;
  const unsigned gm = min(gridDim.y - first, kGroupM);
  const int m0 = (int)(first + r % gm) * BM, n0 = (int)(r / gm) * BN;

  // Staging: chunk c = tid + 256 i is row c / CPR, elements (c % CPR) * 8. Eight threads cover a
  // row's 128 bytes, so a wave's loads are four whole lines.
  unsigned aoff[AL], woff[WL];
  unsigned short* adst[AL];
  unsigned short* wdst[WL];
#pragma unroll
  for (int i = 0; i < AL; ++i) {
    const int c = tid + 256 * i, r = c / CPR, e = (c % CPR) * 8;
    const int gr = m0 + r < M ? m0 + r : M - 1;
    aoff[i] = (unsigned)gr * (unsigned)K + (unsigned)e;
    adst[i] = sA + r * BT_PITCH + e;
  }
#pragma unroll
  for (int i = 0; i < WL; ++i) {
    const int c = tid + 256 * i, r = c / CPR, e = (c % CPR) * 8;
    const int gr = n0 + r < N ? n0 + r : N - 1;
    woff[i] = (unsigned)gr * (unsigned)K + (unsigned)e;
    wdst[i] = sW + r * BT_PITCH + e;
  }

  // Fragment sources: this lane's row of each tile at its half-K offset, as in rowP.
  const unsigned short* fa = sA + (wm * TM * 16 + (lane & 15)) * BT_PITCH + 4 * (lane >> 4);
  const unsigned short* fw = sW + (wn * TN * 16 + (lane & 15)) * BT_PITCH + 4 * (lane >> 4);

  v8f acc[TM][TN], tot[SPLIT ? TM : 1][SPLIT ? TN : 1];
#pragma unroll
  for (int i = 0; i < TM; ++i)
#pragma unroll
    for (int j = 0; j < TN; ++j) acc[i][j] = (v8f)(0.f);
  if constexpr (SPLIT) {
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
      for (int j = 0; j < TN; ++j) tot[i][j] = (v8f)(0.f);
  }

  r4d_u32x4 ra[AL], rw[WL];                       // registers; uint4 would sit in scratch
#pragma unroll
  for (int i = 0; i < AL; ++i) ra[i] = *(const r4d_u32x4*)(A + aoff[i]);
#pragma unroll
  for (int i = 0; i < WL; ++i) rw[i] = *(const r4d_u32x4*)(W + woff[i]);

  const int nk = K / BT_BK;
  int left = spk;                                 // k steps to the end of this split slice
  for (int kt = 0; kt < nk; ++kt) {
    __syncthreads();                              // the previous tile's fragments are all read
#pragma unroll
    for (int i = 0; i < AL; ++i) *(r4d_u32x4*)adst[i] = ra[i];
#pragma unroll
    for (int i = 0; i < WL; ++i) *(r4d_u32x4*)wdst[i] = rw[i];
    __syncthreads();
    if (kt + 1 < nk) {
      const unsigned k1 = (unsigned)(kt + 1) * BT_BK;
#pragma unroll
      for (int i = 0; i < AL; ++i) ra[i] = *(const r4d_u32x4*)(A + aoff[i] + k1);
#pragma unroll
      for (int i = 0; i < WL; ++i) rw[i] = *(const r4d_u32x4*)(W + woff[i] + k1);
    }
#pragma unroll
    for (int s = 0; s < BT_BK / 16; ++s) {
      v8bf af[TM], bf[TN];
#pragma unroll
      for (int i = 0; i < TM; ++i) af[i] = fragP(fa + i * 16 * BT_PITCH + s * 16);
#pragma unroll
      for (int j = 0; j < TN; ++j) bf[j] = fragP(fw + j * 16 * BT_PITCH + s * 16);
#pragma unroll
      for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = mma(af[i], bf[j], acc[i][j]);
      /* Schedule each k step's fragment reads, then its products. Otherwise the compiler spreads
       * LDS reads among the previous step's WMMAs and waits on them early; grouping is 6-9% faster
       * on the 128 x 128 tile at M 384..2048, K 2560. */
      __builtin_amdgcn_sched_group_barrier(0x100, TM + TN, 0);    /* DS reads */
      __builtin_amdgcn_sched_group_barrier(0x008, TM * TN, 0);    /* WMMA */
      if constexpr (SPLIT) {
        if (--left == 0) {
          left = spk;
#pragma unroll
          for (int i = 0; i < TM; ++i)
#pragma unroll
            for (int j = 0; j < TN; ++j) {
              tot[i][j] += acc[i][j];
              acc[i][j] = (v8f)(0.f);
            }
        }
      }
    }
  }

  // The skinny kernel's store: lane l holds column (l & 15) of a tile and rows 8 (l >> 4) + e.
#pragma unroll
  for (int i = 0; i < TM; ++i)
#pragma unroll
    for (int j = 0; j < TN; ++j) {
      const int n = n0 + (wn * TN + j) * 16 + (lane & 15);
      const int mb = m0 + (wm * TM + i) * 16 + 8 * (lane >> 4);
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        float v = 0.f;
        if constexpr (SPLIT) v = tot[i][j][e];
        else v += acc[i][j][e];
        const int m = mb + e;
        if (n < N && m < M) C[(size_t)m * N + n] = (__hip_bfloat16)v;
      }
    }
}

// ============================================================== the wide-tile arms (gfx1200)
// r4d_gemm_bf16_nt_tiled_kernel's arithmetic -- the same WMMA chain per output element, the same
// slice sums -- in three changes that reach 63-70 TF/s on the RX 9060 XT where the kernel above
// holds 54-56 (the part's sustained WMMA ceiling is ~77):
//
//  - 64 x 64 wave patches (TM = TN = 4): 8 fragment reads feed 16 WMMA instead of 6 feeding 8, so
//    the LDS traffic per product falls by a third. The block is 256 x 128 or 128 x 256.
//  - A whole 16-k group per thread, staged permuted, so a lane's fragment (k 4h..4h+3 and
//    8+4h..8+4h+3 for half h) is 16 contiguous bytes: one ds_load_b128 per fragment, not two b64.
//  - The product transposed, mma(W, A): D's lane index is then the activation row and its eight
//    elements eight adjacent columns, one 16-byte store where the [M][N] layout above takes eight
//    2-byte ones. WMMA forms D[i][j] and D[j][i] from the same products in the same order, so the
//    output bits do not change (checked bit for bit against the kernel above over M 3..8192,
//    N 128..21504, K 64..10752, SK 1..4).
//
// The 64 x 64 patch holds 128 accumulator registers; a split's slice totals would double that and
// spill, so the wide arms serve SK = 1 and a split takes the 128 x 128 arm (TM = 4, TN = 2).
//
// The short-prompt arms run the same kernel deeper in K. Below ~128 rows the product is cheap and
// the weight read is the whole cost; a 64-deep tile reads 128 bytes of each weight row per barrier,
// which from cold memory streams at ~200 GB/s. 128 or 256 deep reads 256 or 512 contiguous bytes a
// row and reaches 260-285 GB/s of the part's ~307 (a 17..64-row gate_up, N = 21504: 455 -> 305 us).
template <int WM, int WN, int TM, int TN, int BW_BK, bool SPLIT>
__global__ __launch_bounds__(WM * WN * 32) void r4d_gemm_bf16_nt_wide_kernel(
    const unsigned short* __restrict__ A, const unsigned short* __restrict__ W,
    __hip_bfloat16* __restrict__ C, int M, int K, int N, int spk, int vec) {
  // Rows of BW_BK + 8 elements: 16 bytes past a multiple of 128, so the eight lanes of a b128
  // quarter-wave land on distinct banks.
  constexpr int BW_PITCH = BW_BK + 8;
  constexpr int NT = WM * WN * 32;
  constexpr int BM = WM * TM * 16, BN = WN * TN * 16;
  constexpr int GPR = BW_BK / 16;                 // 16-k groups a staged row
  constexpr int AL = BM * GPR / NT, WL = BN * GPR / NT;
  static_assert(AL >= 1 && WL >= 1 && BM * GPR % NT == 0 && BN * GPR % NT == 0,
                "a tile is whole 16-k groups for every thread");
  __shared__ __attribute__((aligned(16))) unsigned short smem[(BM + BN) * BW_PITCH];
  unsigned short* const sA = smem;
  unsigned short* const sW = smem + BM * BW_PITCH;

  const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
  const int wm = wave / WN, wn = wave % WN;
  // Grouped as above, four bands a group: at 256-row bands eight would keep more of a K = 10752
  // activation in flight than the 32 MB MALL holds (27 TF/s against 69 at N = 2048).
  constexpr unsigned kGroupM = 4;
  const unsigned per = kGroupM * gridDim.x, lin = blockIdx.y * gridDim.x + blockIdx.x;
  const unsigned first = lin / per * kGroupM, r = lin % per;
  const unsigned gm = min(gridDim.y - first, kGroupM);
  const int m0 = (int)(first + r % gm) * BM, n0 = (int)(r / gm) * BN;

  // Staging: group c = tid + NT i is row c / GPR, elements (c % GPR) * 16, read as two b128.
  unsigned aoff[AL], woff[WL], adst[AL], wdst[WL];
#pragma unroll
  for (int i = 0; i < AL; ++i) {
    const int c = tid + NT * i, rr = c / GPR, e = (c % GPR) * 16;
    const int gr = m0 + rr < M ? m0 + rr : M - 1;
    aoff[i] = (unsigned)gr * (unsigned)K + (unsigned)e;
    adst[i] = rr * BW_PITCH + e;
  }
#pragma unroll
  for (int i = 0; i < WL; ++i) {
    const int c = tid + NT * i, rr = c / GPR, e = (c % GPR) * 16;
    const int gr = n0 + rr < N ? n0 + rr : N - 1;
    woff[i] = (unsigned)gr * (unsigned)K + (unsigned)e;
    wdst[i] = rr * BW_PITCH + e;
  }
  const unsigned fa = (wm * TM * 16 + (lane & 15)) * BW_PITCH + 8 * (lane >> 4);
  const unsigned fw = (wn * TN * 16 + (lane & 15)) * BW_PITCH + 8 * (lane >> 4);

  v8f acc[TM][TN], tot[SPLIT ? TM : 1][SPLIT ? TN : 1];
#pragma unroll
  for (int i = 0; i < TM; ++i)
#pragma unroll
    for (int j = 0; j < TN; ++j) acc[i][j] = (v8f)(0.f);
  if constexpr (SPLIT) {
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
      for (int j = 0; j < TN; ++j) tot[i][j] = (v8f)(0.f);
  }

  r4d_u32x4 ra[AL][2], rw[WL][2];
#pragma unroll
  for (int i = 0; i < AL; ++i) {
    ra[i][0] = *(const r4d_u32x4*)(A + aoff[i]);
    ra[i][1] = *(const r4d_u32x4*)(A + aoff[i] + 8);
  }
#pragma unroll
  for (int i = 0; i < WL; ++i) {
    rw[i][0] = *(const r4d_u32x4*)(W + woff[i]);
    rw[i][1] = *(const r4d_u32x4*)(W + woff[i] + 8);
  }

  const int nk = K / BW_BK;
  int left = spk;
  for (int kt = 0; kt < nk; ++kt) {
    __syncthreads();                              // the previous tile's fragments are all read
    // k 0..7 in x, 8..15 in y: half 0 takes {x0 x1 y0 y1}, half 1 {x2 x3 y2 y3}.
#pragma unroll
    for (int i = 0; i < AL; ++i) {
      const r4d_u32x4 x = ra[i][0], y = ra[i][1];
      *(r4d_u32x4*)(sA + adst[i])     = r4d_u32x4{x[0], x[1], y[0], y[1]};
      *(r4d_u32x4*)(sA + adst[i] + 8) = r4d_u32x4{x[2], x[3], y[2], y[3]};
    }
#pragma unroll
    for (int i = 0; i < WL; ++i) {
      const r4d_u32x4 x = rw[i][0], y = rw[i][1];
      *(r4d_u32x4*)(sW + wdst[i])     = r4d_u32x4{x[0], x[1], y[0], y[1]};
      *(r4d_u32x4*)(sW + wdst[i] + 8) = r4d_u32x4{x[2], x[3], y[2], y[3]};
    }
    __syncthreads();
    if (kt + 1 < nk) {
      const unsigned k1 = (unsigned)(kt + 1) * BW_BK;
#pragma unroll
      for (int i = 0; i < AL; ++i) {
        ra[i][0] = *(const r4d_u32x4*)(A + aoff[i] + k1);
        ra[i][1] = *(const r4d_u32x4*)(A + aoff[i] + k1 + 8);
      }
#pragma unroll
      for (int i = 0; i < WL; ++i) {
        rw[i][0] = *(const r4d_u32x4*)(W + woff[i] + k1);
        rw[i][1] = *(const r4d_u32x4*)(W + woff[i] + k1 + 8);
      }
    }
#pragma unroll
    for (int s = 0; s < BW_BK / 16; ++s) {
      v8bf af[TM], bf[TN];
#pragma unroll
      for (int i = 0; i < TM; ++i) {
        union { r4d_u32x4 v; v8bf f; } u;
        u.v = *(const r4d_u32x4*)(sA + fa + i * 16 * BW_PITCH + s * 16);
        af[i] = u.f;
      }
#pragma unroll
      for (int j = 0; j < TN; ++j) {
        union { r4d_u32x4 v; v8bf f; } u;
        u.v = *(const r4d_u32x4*)(sW + fw + j * 16 * BW_PITCH + s * 16);
        bf[j] = u.f;
      }
#pragma unroll
      for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = mma(bf[j], af[i], acc[i][j]);
      __builtin_amdgcn_sched_group_barrier(0x100, TM + TN, 0);    /* DS reads */
      __builtin_amdgcn_sched_group_barrier(0x008, TM * TN, 0);    /* WMMA */
      if constexpr (SPLIT) {
        if (--left == 0) {
          left = spk;
#pragma unroll
          for (int i = 0; i < TM; ++i)
#pragma unroll
            for (int j = 0; j < TN; ++j) {
              tot[i][j] += acc[i][j];
              acc[i][j] = (v8f)(0.f);
            }
        }
      }
    }
  }

  // Lane l holds row (l & 15) of a tile and columns 8 (l >> 4) + e.
#pragma unroll
  for (int i = 0; i < TM; ++i)
#pragma unroll
    for (int j = 0; j < TN; ++j) {
      const int m = m0 + (wm * TM + i) * 16 + (lane & 15);
      const int nb = n0 + (wn * TN + j) * 16 + 8 * (lane >> 4);
      union { __hip_bfloat16 h[8]; r4d_u32x4 v; } u;
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        float v = 0.f;
        if constexpr (SPLIT) v = tot[i][j][e];
        else v += acc[i][j][e];
        u.h[e] = (__hip_bfloat16)v;
      }
      if (m >= M) continue;
      __hip_bfloat16* row = C + (size_t)m * N;
      if (vec && nb + 8 <= N) *(r4d_u32x4*)(row + nb) = u.v;
      else
#pragma unroll
        for (int e = 0; e < 8; ++e)
          if (nb + e < N) row[nb + e] = u.h[e];
    }
}

// Tile choice. A block walks all of K alone, so its time is a floor (~40 us at K = 2560), and a
// grid too small to fill the part leaves CUs idle (M = 200, N = 512 is eight 128 x 128 blocks).
// At K = 2560 the 128 x 128 tile wins once its grid reaches 32 blocks (half the CUs) and loses by
// less than the 64 x 64 tile does below that. 64 x 128 and 128 x 64 gain only a few percent.
//
// The wide arms, chosen from cold-weight timings on the RX 9060 XT (K 2048..10752, N 2048..21504;
// a layer's weight is never in the MALL when its GEMM starts, so warm timings mislead below ~512
// rows):
//   M   17..64   6 = 64 x 32, 256 deep: the weight read alone; 1.2-2x the 64-deep arms
//   M   65..128  7 = 128 x 64, 128 deep: one band, the weight read once
//   M  129..256  5 (128 x 128) where N is wide and K short, else 3 (256 x 128); both within ~6%
//   M  257..447  5: 256-row bands would pad by more than an eighth
//   M  448..     3 (256 x 128)
// 6 and 7 need K in whole 256- and 128-element tiles and fall back 6 -> 7 -> the 64-deep arms. A
// split (SK > 1) never takes 3 or 4: their 64 x 64 patches' slice totals spill.
enum { kBtLargeGrid = 32, kBwGrid = 16 };

int r4d_gemm_bf16_nt_tiled_arm(int M, int N, int K, int SK) {
  const long long g = (long long)((N + 127) / 128) * ((M + 127) / 128);
  if (M <= 64  && K % 256 == 0) return 6;
  if (M <= 128 && K % 128 == 0) return 7;
  if (M >= 129) {
    const long long rows = (M + 255) / 256 * 256;
    const bool band = SK == 1 && 8 * (rows - M) <= rows;   // 256-row bands pad by at most 1/8
    if (M <= 256) {
      const bool wide_short = N > 2048 && K <= 2048;
      if (band && !wide_short) return 3;
      return g >= kBwGrid ? 5 : 1;
    }
    if (M >= 448 && band && (long long)((N + 127) / 128) * ((M + 255) / 256) >= kBwGrid) return 3;
    if (g >= kBwGrid) return 5;
  }
  return g >= kBtLargeGrid ? 1 : 2;
}

// `tile` (M x N): 1 = 128 x 128, 2 = 64 x 64; the wide arms 3 = 256 x 128, 4 = 128 x 256 (both
// SK = 1 only), 5 = 128 x 128 transposed, 6 = 64 x 32 256 deep (K a multiple of 256), 7 = 128 x 64
// 128 deep (K a multiple of 128).
int r4d_gemm_bf16_nt_tiled(long a, long w, long c, int M, int K, int N, int SK, int tile,
                           long stream) {
  if (M < 1 || N < 1 || K < BT_BK || K % BT_BK) return -1;
  if (SK < 1 || K % (SK * 16)) return -1;
  if (tile < 1 || tile > 7) return -1;
  if ((tile == 3 || tile == 4) && SK > 1) return -1;
  if ((tile == 6 && K % 256) || (tile == 7 && K % 128)) return -1;
  // 32-bit element offsets: the last row of either operand has to be addressable.
  if ((long long)M * K >= (1ll << 32) || (long long)N * K >= (1ll << 32)) return -1;
  const int spk = K / SK / 16;
  auto Ap = (const unsigned short*)a; auto Wp = (const unsigned short*)w;
  auto Cp = (__hip_bfloat16*)c;
  hipStream_t st = (hipStream_t)stream;
  const bool split = SK > 1;
  if (tile >= 3) {
    // The 16-byte store needs every output row 16-byte aligned.
    const int vec = (N % 8 == 0 && ((uintptr_t)c & 15) == 0) ? 1 : 0;
    static const int kBm[8] = { 0, 0, 0, 256, 128, 128, 64, 128 };
    static const int kBn[8] = { 0, 0, 0, 128, 256, 128, 32, 64 };
    const int bm = kBm[tile], bn = kBn[tile];
    dim3 grid((N + bn - 1) / bn, (M + bm - 1) / bm);
#define WIDE(WM, WN, TM, TN, BK, S)                                                              \
    hipLaunchKernelGGL((r4d_gemm_bf16_nt_wide_kernel<WM, WN, TM, TN, BK, S>), grid,           \
                       dim3(WM * WN * 32), 0, st, Ap, Wp, Cp, M, K, N, spk, vec)
    switch (tile) {
      case 3:  WIDE(4, 2, 4, 4, 64, false); break;
      case 4:  WIDE(2, 4, 4, 4, 64, false); break;
      case 5:  if (split) WIDE(2, 4, 4, 2, 64, true);  else WIDE(2, 4, 4, 2, 64, false);  break;
      case 6:  if (split) WIDE(2, 2, 2, 1, 256, true); else WIDE(2, 2, 2, 1, 256, false); break;
      default: if (split) WIDE(2, 4, 4, 1, 128, true); else WIDE(2, 4, 4, 1, 128, false); break;
    }
#undef WIDE
    return (int)hipGetLastError();
  }
  const int bt = tile == 1 ? 128 : 64;
  dim3 grid((N + bt - 1) / bt, (M + bt - 1) / bt), block(256);
#define LAUNCH(TM, TN, S) hipLaunchKernelGGL((r4d_gemm_bf16_nt_tiled_kernel<TM, TN, S>), grid, \
                                             block, 0, st, Ap, Wp, Cp, M, K, N, spk)
  if (tile == 1) { if (split) LAUNCH(4, 2, true); else LAUNCH(4, 2, false); }
  else           { if (split) LAUNCH(2, 1, true); else LAUNCH(2, 1, false); }
#undef LAUNCH
  return (int)hipGetLastError();
}

// ============================================================== the plugin ABI entry point
extern "C" int r4d_rad_gemm_bf16_tiled(const RadArgs* a, RadStream s) {
  GemmOps g;
  int rc = gemm_ops(a, &g, 0);
  if (rc != RAD_OK) return rc;
  // The skinny row's split rule with the same arguments keeps the two rows' outputs identical.
  Cfg c;
  rc = cfg_for(a, g.K, g.M, 16, BR_FLAT, &c, (g.N + 15) / 16);
  if (rc != RAD_OK) return rc;
  int tile = (int)r4d_geti_or(a, "tile", 0);
  if (tile == 0) tile = r4d_gemm_bf16_nt_tiled_arm((int)g.M, (int)g.N, (int)g.K, c.sk);
  // A tuned arm meeting a shape it refuses (a tuning taken at another M or K, or another split
  // rule) runs the nearest arm that takes it, with the same bits.
  if ((tile == 3 || tile == 4) && c.sk > 1) tile = 5;
  if (tile == 6 && g.K % 256) tile = 7;
  if (tile == 7 && g.K % 128) tile = 5;
  const int e = r4d_gemm_bf16_nt_tiled(r4d_addr(g.a), r4d_addr(g.b), r4d_addr(g.y), (int)g.M,
                                       (int)g.K, (int)g.N, c.sk, tile, (long)(uintptr_t)s);
  return e == 0 ? RAD_OK : R4D_NO(e < 0 ? RAD_E_SHAPE : RAD_E_DEVICE);
}
