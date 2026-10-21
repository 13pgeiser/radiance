// r4d_gemm_mxfp4a8_gemv.hip - r4d_gemm_mxfp4a8_gemv: the OCP-MXFP4 x fp8 GEMM for one to eight rows
// (and, its WMMA form alone, up to 64: the gemv_wide row), gfx1201. C[M,N] = A[M,K] @
// dequant(Wq)[N,K]^T with the operands, weight layout and fold of r4d_gemm_mxfp4a8_decode (and
// _nt_m64, _tiled).
//
// At one stream's decode (M = 1, or 1 + the draft depth) the GEMM is a pure weight stream, and the
// decode kernel's WMMA tile spends its time staging the weight through LDS between two barriers a
// slab, which leaves narrow projections at a third to two thirds of DRAM bandwidth. This kernel
// keeps the weight out of LDS altogether: every lane loads the weight words it multiplies, folds
// them to e4m3 in registers by r4d_mxfp4_unpack8 exactly as the other MXFP4 kernels fold them (the
// same weight bytes in every M band), and the block's waves split K and meet once in LDS at the end.
//
// Two forms, chosen from K alone so that a row's output bits do not depend on how many rows the
// step carries (a verify step's first row is bit-identical to a plain decode of it):
//
// - K a multiple of 128: the WMMA form. One 16-column tile a block (two from 25 rows where N >= 4096,
//   K >= 3072 and the tile count is even), eight waves on
//   its K in chunks of one 128 block, and up to four 16-row tiles (M <= 64), each weight word
//   multiplied with every row tile's fragment once it is loaded. A lane loads its own B-fragment word of each k-step straight
//   from the fragment-order weight (the order is the fragment's), the rows sit in the A fragments
//   (rows >= M zero), and v_wmma_f32_16x16x16_fp8_fp8 multiplies. The per-(row, 128) activation scale is
//   applied to each chunk's partial. At M = 1 the WMMA does sixteen times the work it needs, which
//   costs nothing next to the weight stream; from M = 2 up it is what keeps the kernel on the
//   stream (the dot form pays a dot per row).
// - Otherwise (K = 64 mod 128): the dot form. A lane loads 16 bytes -- four columns' eight codes of
//   one k-step -- so a wave reads four k-steps, 512 contiguous bytes, from each of its TN tiles, and
//   multiplies with v_dot4_f32_fp8_fp8; the activation a lane reads (eight k of each row) serves its
//   four columns in all TN tiles. A k-step group (64 of K) lies in one 128 block, so the activation
//   scale is applied as each partial is made. The lanes holding the same columns are summed by
//   shuffles. TN only widens a block; the sum order of a column is fixed by KW, which is constant.
//
// The column's 2^(ref - 127) is applied once, as in the decode kernel's epilogue. No scratch and no
// counters: there is no split across blocks (the gated fold at the end of the file has both).
#include "r4d.h"
#include "r4d_gemm_args.h"
#include "r4d_common.h"
#include "r4d_mxfp4.h"
#include "r4d_q8.h"

#include <hip/hip_bf16.h>
#include <cstdint>
#include <cstring>
#include <map>
#include <mutex>
#include <stdexcept>
#include <utility>

#define R4D_MXG_MAX_M 8
#define R4D_MXG_WMMA_MAX_M 64   // the WMMA form's bound: four 16-row tiles a wave
#define R4D_MXG_KW 8     // waves on a block's K, both forms; a constant, so the sum order is too
#define R4D_MXGG_MAX_GROUPS 1024   // the gated fold's counter block: a gated width up to 131072

typedef unsigned mxg_u4 __attribute__((ext_vector_type(4)));
typedef unsigned mxg_u2 __attribute__((ext_vector_type(2)));
typedef float mxg_v8f __attribute__((ext_vector_type(8)));
typedef int   mxg_v2i __attribute__((ext_vector_type(2)));

// The dot form: TN 16-column tiles a block, MT >= M rows. Needs K % 64 == 0.
template <int MT, int TN, bool ABLK>
__global__ __launch_bounds__(R4D_MXG_KW * 32)
void r4d_gemm_mxfp4a8_gemv_kernel(
    const unsigned char* __restrict__ A, const float* __restrict__ As,
    const unsigned char* __restrict__ W, const unsigned char* __restrict__ Ws,
    const unsigned char* __restrict__ Wref, __hip_bfloat16* __restrict__ C, int M, int K,
    int as_rs, int lda, int ldws, int ldc) {
  constexpr int KW = R4D_MXG_KW;
  __shared__ float sP[KW][MT][16 * TN];
  const int lane = threadIdx.x & 31;
  const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);   // uniform: scalar loads
  const int nt0 = blockIdx.x * TN;               // the block's first 16-column tile
  const int g = lane & 7, j = lane >> 3;         // the slot quad in a k-step; the k-step of four
  const int khalf = g >> 2, cq = (g * 4) & 15;   // this lane's k half and first of its four columns
  const int ksteps = K >> 4, groups = K >> 6;
  const mxg_u4* __restrict__ Wv = (const mxg_u4*)W;

  int ref[TN][4];
#pragma unroll
  for (int t = 0; t < TN; ++t) {
    const unsigned r4 = *(const unsigned*)(Wref + (nt0 + t) * 16 + cq);
#pragma unroll
    for (int c = 0; c < 4; ++c) ref[t][c] = (int)((r4 >> (8 * c)) & 0xFFu);
  }

  float acc[MT][TN][4];
#pragma unroll
  for (int m = 0; m < MT; ++m)
#pragma unroll
    for (int t = 0; t < TN; ++t)
#pragma unroll
      for (int c = 0; c < 4; ++c) acc[m][t][c] = 0.f;

#pragma unroll 4
  for (int gi = wave; gi < groups; gi += KW) {
    const int kstep = gi * 4 + j;
    const int k0 = kstep * 16 + khalf * 8;
    const int kb = gi >> 1;                      // the wave's 128 block (a group is 64 of K)
    mxg_u4 wv[TN];
    unsigned e4[TN];
#pragma unroll
    for (int t = 0; t < TN; ++t) {
      wv[t] = __builtin_nontemporal_load(&Wv[((size_t)(nt0 + t) * ksteps + kstep) * 8 + g]);
      e4[t] = *(const unsigned*)(Ws + (size_t)(k0 >> 5) * ldws + (nt0 + t) * 16 + cq);
    }
    unsigned lo[TN][4], hi[TN][4];
#pragma unroll
    for (int t = 0; t < TN; ++t)
#pragma unroll
      for (int c = 0; c < 4; ++c)
        r4d_mxfp4_unpack8(wv[t][c], r4d_mxfp4_fold_d(ref[t][c], (int)((e4[t] >> (8 * c)) & 0xFFu)),
                          &lo[t][c], &hi[t][c]);
#pragma unroll
    for (int m = 0; m < MT; ++m) {
      if (m < M) {
        const mxg_u2 av = *(const mxg_u2*)(A + (size_t)m * lda + k0);
        const float sc = ABLK ? As[(size_t)m * as_rs + kb] : 1.f;
#pragma unroll
        for (int t = 0; t < TN; ++t)
#pragma unroll
          for (int c = 0; c < 4; ++c) {
            float d = __builtin_amdgcn_dot4_f32_fp8_fp8(lo[t][c], av.x, 0.f);
            d = __builtin_amdgcn_dot4_f32_fp8_fp8(hi[t][c], av.y, d);
            acc[m][t][c] = ABLK ? fmaf(d, sc, acc[m][t][c]) : acc[m][t][c] + d;
          }
      }
    }
  }

  // The lanes with the same columns: the other k half (lane ^ 4) and the other k-steps (^ 8, ^ 16).
#pragma unroll
  for (int m = 0; m < MT; ++m)
#pragma unroll
    for (int t = 0; t < TN; ++t)
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        float v = acc[m][t][c];
        v += __shfl_xor(v, 4, 32);
        v += __shfl_xor(v, 8, 32);
        v += __shfl_xor(v, 16, 32);
        acc[m][t][c] = v;
      }
  if (lane < 4) {
#pragma unroll
    for (int m = 0; m < MT; ++m)
#pragma unroll
      for (int t = 0; t < TN; ++t)
#pragma unroll
        for (int c = 0; c < 4; ++c) sP[wave][m][t * 16 + cq + c] = acc[m][t][c];
  }
  __syncthreads();
  for (int idx = threadIdx.x; idx < MT * 16 * TN; idx += KW * 32) {
    const int m = idx / (16 * TN), cc = idx % (16 * TN);
    if (m < M) {
      float sum = 0.f;
#pragma unroll
      for (int w = 0; w < KW; ++w) sum += sP[w][m][cc];
      const int col = nt0 * 16 + cc;
      const float rf = __int_as_float((int)Wref[col] << 23);
      C[(size_t)m * ldc + col] = (__hip_bfloat16)(ABLK ? sum * rf : sum * rf * As[(size_t)m * as_rs]);
    }
  }
}

// The WMMA form: TN 16-column tiles a block, RT 16-row tiles (M <= 16 RT). Needs K % 128 == 0 (a
// chunk is a whole 128 block; a tail would be dropped); the launcher guarantees it and picks RT and TN.
// A wave loads each weight word of a chunk once and runs one WMMA chain per row tile over it, so the
// weight streams once whatever M is, and a row's sum is its tile's chain alone -- the same at every RT
// and TN.
//
// TN: the activation is read per block, so one column tile a block reads all of it N/16 times (356 MB
// from L2 at M = 64 on a 27B's 17408-row gate_up, against its 47 MB weight). Two tiles a block load
// each activation fragment once for both. r4d_selftest --perfmxd, clocks warmed, TN 1 -> 2: 17408 x 5120
// at 32 rows 125 -> 85 us, at 64 157 -> 122; 5120 x 8704 75 -> 56, 95 -> 75; 21504 x 5376 154 -> 111,
// 183 -> 150; at 16 to 24 rows within a few percent either way. Four tiles spill past 32 rows.
// Narrow or shallow weights lose with two (fewer blocks than the part has units, a short K a wave):
// at 32..64 rows 1024 x 2048 +7..30 %, 2048 x 2048 +6..28 %, 2048 x 4096 +4..37 %, 6144 x 1536 at 32
// rows +14..30 % (two repetitions each), so the launcher takes two from N 4096 and K 3072 only, where
// every measured shape gained or held (4096 x 2048 even, 14336 x 4096 64 rows 120 -> 90 us,
// 4096 x 7168 67 -> 55).
template <bool ABLK, int RT, int TN = 1>
__global__ __launch_bounds__(R4D_MXG_KW * 32)
void r4d_gemm_mxfp4a8_gemvw_kernel(
    const unsigned char* __restrict__ A, const float* __restrict__ As,
    const unsigned char* __restrict__ W, const unsigned char* __restrict__ Ws,
    const unsigned char* __restrict__ Wref, __hip_bfloat16* __restrict__ C, int M, int K,
    int as_rs, int lda, int ldws, int ldc) {
  constexpr int KW = R4D_MXG_KW;
  __shared__ float sP[KW][16 * RT][16];
  const int lane = threadIdx.x & 31;
  const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
  const int nt0 = blockIdx.x * TN;
  const int col = lane & 15, khalf = lane >> 4;  // B fragment: this lane's column and k half
  const int ksteps = K >> 4, chunks = K >> 7;
  const unsigned* __restrict__ Wp = (const unsigned*)W;
  int ref[TN];
#pragma unroll
  for (int t = 0; t < TN; ++t) ref[t] = (int)Wref[(nt0 + t) * 16 + col];
  mxg_v8f tot[RT][TN];
#pragma unroll
  for (int r = 0; r < RT; ++r)
#pragma unroll
    for (int t = 0; t < TN; ++t) tot[r][t] = (mxg_v8f)(0.f);
  for (int ch = wave; ch < chunks; ch += KW) {
    unsigned wv[TN][8];
#pragma unroll
    for (int t = 0; t < TN; ++t)
#pragma unroll
      for (int s = 0; s < 8; ++s)
        wv[t][s] = __builtin_nontemporal_load(&Wp[((size_t)(nt0 + t) * ksteps + ch * 8 + s) * 32 + lane]);
    int e8[TN][4];
#pragma unroll
    for (int t = 0; t < TN; ++t)
#pragma unroll
      for (int q = 0; q < 4; ++q) e8[t][q] = (int)Ws[(size_t)(ch * 4 + q) * ldws + (nt0 + t) * 16 + col];
    mxg_v2i wf[TN][8];
#pragma unroll
    for (int t = 0; t < TN; ++t)
#pragma unroll
      for (int s = 0; s < 8; ++s) {
        unsigned lo, hi;
        r4d_mxfp4_unpack8(wv[t][s], r4d_mxfp4_fold_d(ref[t], e8[t][s >> 1]), &lo, &hi);
        wf[t][s][0] = (int)lo; wf[t][s][1] = (int)hi;
      }
#pragma unroll
    for (int r = 0; r < RT; ++r) {
      const int row = r * 16 + col;               // A fragment: this lane's row in tile r
      const bool live = row < M;
      mxg_v2i af[8];
#pragma unroll
      for (int s = 0; s < 8; ++s) {
        if (live) {
          const unsigned* pa = (const unsigned*)(A + (size_t)row * lda + (ch * 8 + s) * 16 + khalf * 8);
          af[s][0] = (int)pa[0]; af[s][1] = (int)pa[1];
        } else {
          af[s][0] = 0; af[s][1] = 0;
        }
      }
      const float sc = ABLK ? (live ? As[(size_t)row * as_rs + ch] : 0.f) : 1.f;
#pragma unroll
      for (int t = 0; t < TN; ++t) {
        mxg_v8f acc = (mxg_v8f)(0.f);
#pragma unroll
        for (int s = 0; s < 8; ++s)
          acc = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(wf[t][s], af[s], acc);
        // acc[e]: row (lane & 15) of tile r, column (lane >> 4) * 8 + e -- as the decode epilogue reads it.
#pragma unroll
        for (int e = 0; e < 8; ++e) tot[r][t][e] = fmaf(acc[e], sc, tot[r][t][e]);
      }
    }
  }
  // One column tile at a time through sP (TN of them would not fit in LDS at four row tiles).
#pragma unroll
  for (int t = 0; t < TN; ++t) {
    if (t) __syncthreads();
#pragma unroll
    for (int r = 0; r < RT; ++r)
#pragma unroll
      for (int e = 0; e < 8; ++e) sP[wave][r * 16 + col][khalf * 8 + e] = tot[r][t][e];
    __syncthreads();
    for (int idx = threadIdx.x; idx < 16 * RT * 16; idx += KW * 32) {
      const int m = idx >> 4, c = idx & 15;
      if (m < M) {
        float sum = 0.f;
#pragma unroll
        for (int w = 0; w < KW; ++w) sum += sP[w][m][c];
        const int cc = (nt0 + t) * 16 + c;
        const float rf = __int_as_float((int)Wref[cc] << 23);
        C[(size_t)m * ldc + cc] = (__hip_bfloat16)(ABLK ? sum * rf : sum * rf * As[(size_t)m * as_rs]);
      }
    }
  }
}

namespace {
void mxg_launch(long a, long ascale, long wq, long ws, long wref, long c, int M, int K, int N,
                int as_group, int as_rs, long stream, int lda, int ldws, int ldc) {
  if (M < 1 || M > (K % 128 == 0 ? R4D_MXG_WMMA_MAX_M : R4D_MXG_MAX_M))
    throw std::runtime_error("r4d gemm_mxfp4a8_gemv: M must be 1..8, or 1..64 when K % 128 == 0");
  if (N < 16 || N % 16) throw std::runtime_error("r4d gemm_mxfp4a8_gemv: N must be a multiple of 16");
  if (K < 64 || K % 64) throw std::runtime_error("r4d gemm_mxfp4a8_gemv: K must be a multiple of 64");
  if (as_group != 0 && as_group != 128)
    throw std::runtime_error("r4d gemm_mxfp4a8_gemv: the activation scale is per row or per 128 of K");
  const bool ablk = as_group == 128;
  const int tiles = N / 16;
  hipStream_t st = (hipStream_t)stream;
  auto Ap = (const unsigned char*)a;
  auto Sp = (const float*)ascale;
  auto Wp = (const unsigned char*)wq;
  auto Zp = (const unsigned char*)ws;
  auto Rp = (const unsigned char*)wref;
  auto Cp = (__hip_bfloat16*)c;
  const dim3 block(R4D_MXG_KW * 32);
  if (K % 128 == 0) {
    const int rt = (M + 15) / 16;
    // Two column tiles a block from 25 rows on a wide and deep enough weight (see the kernel); an
    // odd tile count keeps one.
    const bool tn2 = M > 24 && tiles % 2 == 0 && N >= 4096 && K >= 3072;
#define MXW_L(AB_, RT_, TN_) hipLaunchKernelGGL((r4d_gemm_mxfp4a8_gemvw_kernel<AB_, RT_, TN_>), \
                                                dim3(tiles / TN_), block, 0, st, Ap, Sp, Wp, Zp, Rp, \
                                                Cp, M, K, as_rs, lda, ldws, ldc)
#define MXW_TN(AB_, RT_) { if (tn2) MXW_L(AB_, RT_, 2); else MXW_L(AB_, RT_, 1); }
#define MXW_AB(RT_) { if (ablk) MXW_TN(true, RT_) else MXW_TN(false, RT_) }
    // One row tile is at most 16 rows, below the two-column threshold.
    if (rt <= 1) { if (ablk) MXW_L(true, 1, 1); else MXW_L(false, 1, 1); }
    else if (rt == 2) MXW_AB(2) else if (rt == 3) MXW_AB(3) else MXW_AB(4)
#undef MXW_AB
#undef MXW_TN
#undef MXW_L
    return;
  }
  // Tiles a block carries: enough to amortise the activation loads at several rows, the widest that
  // divides the tile count.
  int tn = M >= 3 ? 4 : (M == 2 ? 2 : 1);
  while (tn > 1 && tiles % tn) tn >>= 1;
  const dim3 grid(tiles / tn);
#define MXG_L(MT_, TN_, AB_)                                                                   \
  hipLaunchKernelGGL((r4d_gemm_mxfp4a8_gemv_kernel<MT_, TN_, AB_>), grid, block, 0, st, Ap, Sp, \
                     Wp, Zp, Rp, Cp, M, K, as_rs, lda, ldws, ldc)
#define MXG_AB(MT_, TN_) { if (ablk) MXG_L(MT_, TN_, true); else MXG_L(MT_, TN_, false); }
#define MXG_TN(MT_) { if (tn == 4) MXG_AB(MT_, 4) else if (tn == 2) MXG_AB(MT_, 2) else MXG_AB(MT_, 1) }
  if (M == 1) MXG_AB(1, 1)
  else if (M == 2) { if (tn == 2) MXG_AB(2, 2) else MXG_AB(2, 1) }
  else if (M <= 4) MXG_TN(4)
  else MXG_TN(8)
#undef MXG_TN
#undef MXG_AB
#undef MXG_L
}
}  // namespace

// ============================================================== the plugin ABI entry point
extern "C" int r4d_rad_gemm_mxfp4a8_gemv(const RadArgs* a, RadStream s) {
    GemmOps g;
    int rc = gemm_ops(a, &g, 1, /*parts=*/1);
    if (rc != RAD_OK) return rc;
    if (g.N < 16 || g.N % 16) return R4D_NO(RAD_E_SHAPE);
    if (!g.ascale || !g.bref) return R4D_NO(RAD_E_INVAL);
    /* The dot form reads four columns' exponents and references as one word. */
    if (!r4d_aligned((const void*)r4d_addr(g.bscale), 4) || !r4d_aligned((const void*)r4d_addr(g.bref), 4))
        return R4D_NO(RAD_E_ALIGN);
    MxParts mp;
    rc = mx_parts(a, &g, &mp);
    if (rc != RAD_OK) return rc;
    if (g.K % 64) return R4D_NO(RAD_E_SHAPE);
    if (g.M > (g.K % 128 == 0 ? R4D_MXG_WMMA_MAX_M : R4D_MXG_MAX_M)) return R4D_NO(RAD_E_SHAPE);
    int as_group = 0, as_rs = 1;
    rc = mx_ascale_grid(g, &as_group, &as_rs, mp.n);
    if (rc != RAD_OK) return rc;
    const long long kb = (g.K + 127) / 128;
    for (int p = 0; p < mp.n; ++p) {
        const long long n0 = mp.n0[p], np = mp.n1[p] - mp.n0[p];
        R4D_TRY("gemm_mxfp4a8_gemv",
            mxg_launch(r4d_addr(g.a) + p * g.K, r4d_addr(g.ascale) + (long)(p * kb * 4),
                       r4d_addr(g.b) + n0 * g.K / 2, r4d_addr(g.bscale) + n0,
                       r4d_addr(g.bref) + n0, r4d_addr(g.y) + n0 * 2,
                       (int)g.M, (int)g.K, (int)np, as_group, as_rs, (long)(uintptr_t)s,
                       (int)(mp.lda ? mp.lda : g.K), (int)g.N, (int)g.N));
    }
    return RAD_OK;
}

// ============================================================== the gated form (gemm_nt_q_gated_mx)
//
// The gate_up GEMM with gated_quant_fp8's pass in its epilogue, so the [M, 2n] bf16 product is never
// written and the quantiser is not a launch of its own. A block is one 16-column tile of the gated
// output: sixteen waves, the WMMA form's eight K waves over the gate tile (weight rows 16 j ..) and
// eight over the up tile (rows n + 16 j ..), each tile's partials met in LDS in that form's order.
// The block forms silu(gate) * up in bf16 for its sixteen columns and each row's amax over them. The
// quantiser's scale is per 128 columns (one activation scale group of the down projection's input),
// so the eight blocks of a group leave their products and amaxes in the op's scratch, and the last
// to arrive (an agent-scope counter per group, keyed on the output as the decode row's) takes the
// group's amax and writes its codes and scales.
//
// Why a tile pair a block: one block a 128-column group, each wave running every K partial of one of
// its sixteen tiles, left the grid at n / 128 blocks, 68 at Qwen's per-rank gate_up on 32 WGPs, so a
// few WGPs ran a third block while the rest idled, and the fold (97..101 us) lost to the gemv row and
// gated_quant_fp8 it replaces (78 + 7 us). Splitting K across a group's blocks instead moved an fp32
// partial of the whole product per split through memory (4.4 MB at eight rows; 106 us). A tile pair
// a block is the gemv row's own grid and K order; what crosses blocks is the bf16 product and the
// amaxes, M * n * 2 bytes and n / 16 * M floats: Qwen 78..81 us, TranslateGemma 99 (as before), at
// TP1 148 against the pair's 152 (r4d_selftest --perfmxd). End to end the gain is smaller, since a
// replayed step overlaps the old fold's idle WGPs with other work: Qwen without speculation x1 / x4 /
// x8 +1.4 / +1.8 / +1.5 % (three alternating rounds).
//
// Byte-identical to the WMMA form above followed by gated_quant_fp8. Wave v of a tile runs what wave
// v of that form runs (partial v sums chunks v, v + KW, .. in order), and the partials are added
// v = 0, 1, .. from zero, as that form's epilogue adds its waves' rows of sP. The scaled sum is
// rounded to bf16 by the same conversion, and from there the arithmetic is r4d_fused_quant_fp8.hip's
// gated_quant_fp8_kernel: silu(gate) * up rounded to bf16, the group's amax (a max, so the blocks'
// order does not matter), scale amax / 448, codes through q8_pack4. ACT 1 is the GeGLU form: gelu_mul's
// tanh GELU with its constants (r4d_model_bf16.hip), the product rounded to bf16 as gelu_mul stores
// it, then quant_act_fp8's quantiser, which is the same arithmetic as gated_quant_fp8's.
namespace {
__device__ __forceinline__ float mxg_bf2f(uint16_t h) { return __uint_as_float((uint32_t)h << 16); }
__device__ __forceinline__ uint16_t mxg_f2bf(float f) {   // as r4d_fused_quant_fp8.hip's f2bf
  const uint32_t u = __float_as_uint(f);
  return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
}  // namespace

template <bool ABLK, int ACT>
__global__ __launch_bounds__(2 * R4D_MXG_KW * 32)
void r4d_gemm_mxfp4a8_gated_kernel(
    const unsigned char* __restrict__ A, const float* __restrict__ As,
    const unsigned char* __restrict__ W, const unsigned char* __restrict__ Ws,
    const unsigned char* __restrict__ Wref, uint8_t* __restrict__ Q, float* __restrict__ S,
    uint16_t* __restrict__ Y, uint16_t* __restrict__ H, float* __restrict__ X,
    unsigned* __restrict__ cnt, int M, int K, int n, int as_rs, int lda, int ldws, int q_ld,
    int s_ld, int y_ld) {
  constexpr int KW = R4D_MXG_KW;
  __shared__ float sP[2][KW][R4D_MXG_MAX_M][16];   // gate (0) and up (1) partials, a K wave each
  __shared__ unsigned s_last;
  const int lane = threadIdx.x & 31;
  const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
  const int half = wave >> 3, kv = wave & 7;       // gate or up, and this wave's K partial
  const int j = blockIdx.x;                        // the gated output's 16-column tile
  const int nt = half * (n >> 4) + j;              // this wave's weight tile
  const int col = lane & 15, khalf = lane >> 4;
  const int row = col;
  const bool live = row < M;
  const int ksteps = K >> 4, chunks = K >> 7;
  const unsigned* __restrict__ Wp = (const unsigned*)W;
  const int ref = (int)Wref[nt * 16 + col];
  mxg_v8f tot = (mxg_v8f)(0.f);
  for (int ch = kv; ch < chunks; ch += KW) {
    unsigned wv[8];
#pragma unroll
    for (int s = 0; s < 8; ++s)
      wv[s] = __builtin_nontemporal_load(&Wp[((size_t)nt * ksteps + ch * 8 + s) * 32 + lane]);
    int e8[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) e8[q] = (int)Ws[(size_t)(ch * 4 + q) * ldws + nt * 16 + col];
    mxg_v2i af[8];
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      if (live) {
        const unsigned* pa = (const unsigned*)(A + (size_t)row * lda + (ch * 8 + s) * 16 + khalf * 8);
        af[s][0] = (int)pa[0]; af[s][1] = (int)pa[1];
      } else {
        af[s][0] = 0; af[s][1] = 0;
      }
    }
    mxg_v8f acc = (mxg_v8f)(0.f);
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      unsigned lo, hi;
      r4d_mxfp4_unpack8(wv[s], r4d_mxfp4_fold_d(ref, e8[s >> 1]), &lo, &hi);
      mxg_v2i wf;
      wf[0] = (int)lo; wf[1] = (int)hi;
      acc = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(wf, af[s], acc);
    }
    const float sc = ABLK ? (live ? As[(size_t)row * as_rs + ch] : 0.f) : 1.f;
#pragma unroll
    for (int e = 0; e < 8; ++e) tot[e] = fmaf(acc[e], sc, tot[e]);
  }
  // tot[e]: row (lane & 15), column khalf * 8 + e of the tile.
  if (live) {
#pragma unroll
    for (int e = 0; e < 8; ++e) sP[half][kv][row][khalf * 8 + e] = tot[e];
  }
  __syncthreads();
  // The tile pair's product: a thread a (row, column), sixteen lanes a row, so a row's amax is a
  // shuffle within its sixteen.
  const int g = j >> 3;                            // the 128-column group
  const int tid = threadIdx.x;
  if (tid < M * 16) {
    const int m = tid >> 4, c = tid & 15;
    float sg = 0.f, su = 0.f;
#pragma unroll
    for (int w = 0; w < KW; ++w) sg += sP[0][w][m][c];
#pragma unroll
    for (int w = 0; w < KW; ++w) su += sP[1][w][m][c];
    const int cg = j * 16 + c, cu = n + j * 16 + c;
    const float rg = __int_as_float((int)Wref[cg] << 23), ru = __int_as_float((int)Wref[cu] << 23);
    const float am = ABLK ? 1.f : As[(size_t)m * as_rs];
    const __hip_bfloat16 hg = (__hip_bfloat16)(ABLK ? sg * rg : sg * rg * am);
    const __hip_bfloat16 hu = (__hip_bfloat16)(ABLK ? su * ru : su * ru * am);
    const float gv = mxg_bf2f(*(const uint16_t*)&hg);
    const float a = ACT == 0 ? gv / (1.0f + expf(-gv))
                             : 0.5f * gv * (1.0f + tanhf(0.7978845608028654f * (gv + 0.044715f * gv * gv * gv)));
    const uint16_t h = mxg_f2bf(a * mxg_bf2f(*(const uint16_t*)&hu));
    if (Y) Y[(size_t)m * y_ld + cg] = h;
    H[(size_t)m * n + cg] = h;
    float mx = fabsf(mxg_bf2f(h));
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor(mx, o, 16));
    if (c == 0) X[(size_t)j * M + m] = mx;
  }
  // Every thread's stores are ordered before the counter; then the group's last arriver quantises.
  __threadfence();
  __syncthreads();
  if (tid == 0)
    s_last = __hip_atomic_fetch_add(&cnt[g], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
  __syncthreads();
  if (s_last != 7u) return;
  if (tid == 0) cnt[g] = 0u;                       // reset for the next launch
  __threadfence();                                 // acquire, before reading the other blocks'
  // gated_quant_fp8: one wave a row, a lane four consecutive columns of the group.
  if (wave < M) {
    const int m = wave, c0 = lane * 4;
    const size_t gcol = (size_t)g * 128 + c0;
    float mx = 0.f;
#pragma unroll
    for (int t = 0; t < 8; ++t) mx = fmaxf(mx, X[(size_t)(g * 8 + t) * M + m]);
    float vq[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) vq[i] = mxg_bf2f(H[(size_t)m * n + gcol + i]);
    const float sc = mx > 0.0f ? mx * (1.0f / q8_top<false>()) : 1.0f;
    if (lane == 0) S[(size_t)m * s_ld + g] = sc;
    const float inv = 1.0f / sc;
    *(uint32_t*)(Q + (size_t)m * q_ld + gcol) = q8_pack4<false>(vq[0], vq[1], vq[2], vq[3], inv);
  }
}

namespace {
// The arrival counters, one block per output buffer, as the decode row's (mxd_out_ctr): not in the
// scratch, which other ops overwrite, since they must be zero at entry. One allocation per (device,
// output), kept zero by the reducer and never freed (a recorded pass replays the pointer).
unsigned* mxgg_out_ctr(const void* out) {
  static std::mutex mu;
  static std::map<std::pair<int, const void*>, unsigned*> blocks;
  int dev = 0;
  if (hipGetDevice(&dev) != hipSuccess) return nullptr;
  std::lock_guard<std::mutex> lk(mu);
  const auto key = std::make_pair(dev, out);
  if (auto it = blocks.find(key); it != blocks.end()) return it->second;
  unsigned* p = nullptr;
  if (hipMalloc((void**)&p, R4D_MXGG_MAX_GROUPS * sizeof(unsigned)) != hipSuccess) return nullptr;
  // Zero before any launch reads it: the memset is on the null stream, which the engine's streams
  // need not wait for, so wait here (as mxd_out_ctr and r4d_moe.hip's router counters do).
  if (hipMemset(p, 0, R4D_MXGG_MAX_GROUPS * sizeof(unsigned)) != hipSuccess ||
      hipDeviceSynchronize() != hipSuccess) {
    (void)hipFree(p);
    return nullptr;
  }
  blocks.emplace(key, p);
  return p;
}

// The scratch: the bf16 product [M, n], then each tile's per-row amax [n / 16][M] fp32.
long long mxgg_h_bytes(long long M, long long n) { return (M * n * 2 + 255) / 256 * 256; }
long long mxgg_scratch_bytes(long long M, long long n) {
  return mxgg_h_bytes(M, n) + (n / 16) * M * (long long)sizeof(float);
}

void mxgg_launch(bool ablk, int act, const void* a, const void* as, const void* w, const void* ws,
                 const void* wr, void* q, void* s, void* y, void* scratch, unsigned* cnt, int M,
                 int K, int n, int as_rs, int lda, int ldws, int q_ld, int s_ld, int y_ld,
                 RadStream stream) {
  const dim3 grid((uint32_t)(n / 16)), block(2 * R4D_MXG_KW * 32);
  hipStream_t st = (hipStream_t)stream;
  uint16_t* h = (uint16_t*)scratch;
  float* x = (float*)((char*)scratch + mxgg_h_bytes(M, n));
#define MXGG_L(AB_, ACT_)                                                                         \
  hipLaunchKernelGGL((r4d_gemm_mxfp4a8_gated_kernel<AB_, ACT_>), grid, block, 0, st,             \
                     (const unsigned char*)a, (const float*)as, (const unsigned char*)w,          \
                     (const unsigned char*)ws, (const unsigned char*)wr, (uint8_t*)q, (float*)s,  \
                     (uint16_t*)y, h, x, cnt, M, K, n, as_rs, lda, ldws, q_ld, s_ld, y_ld)
  if (act == 0) { if (ablk) MXGG_L(true, 0); else MXGG_L(false, 0); }
  else          { if (ablk) MXGG_L(true, 1); else MXGG_L(false, 1); }
#undef MXGG_L
}
}  // namespace

/* The gated GEMM's shim. Operand indices are `gemm_nt_q_gated_mx`'s (oGemmNtQGatedMx in
 * r4d_rows.cpp): gemm_nt_q_gated's with the per-row reference `b_ref` after `b_scale`. The weight
 * is one [N, K] plane, gate rows then up rows, N = 2 * the gated width; no parts. */
enum { MXGG_A = 0, MXGG_AS = 1, MXGG_B = 2, MXGG_BS = 3, MXGG_BR = 4, MXGG_Q = 5, MXGG_S = 6,
       MXGG_Y = 7 };

extern "C" int r4d_rad_gemm_mxfp4a8_gated(const RadArgs* a, RadStream s) {
    const RadTensor* x  = r4d_opt(a, MXGG_A);
    const RadTensor* xs = r4d_opt(a, MXGG_AS);
    const RadTensor* w  = r4d_opt(a, MXGG_B);
    const RadTensor* ws = r4d_opt(a, MXGG_BS);
    const RadTensor* wr = r4d_opt(a, MXGG_BR);
    const RadTensor* q  = r4d_opt(a, MXGG_Q);
    const RadTensor* sc = r4d_opt(a, MXGG_S);
    const RadTensor* y  = r4d_opt(a, MXGG_Y);
    if (!x || !xs || !w || !ws || !wr || !q || !sc) return R4D_NO(RAD_E_INVAL);
    if (x->dtype != RAD_F8E4M3 || xs->dtype != RAD_F32 || q->dtype != RAD_F8E4M3 ||
        sc->dtype != RAD_F32 || (y && y->dtype != RAD_BF16))
        return R4D_NO(RAD_E_DTYPE);
    if (q->rank != 2 || sc->rank != 2 || x->rank != 2) return R4D_NO(RAD_E_SHAPE);
    if (y && y->rank != 2) return R4D_NO(RAD_E_SHAPE);
    if (r4d_geti_or(a, "group", 32) != 32) return R4D_NO(RAD_E_SHAPE);
    /* silu (the SwiGLU MLP) or gelu_tanh (GeGLU, gelu_mul's). The GeGLU chain's bf16 plane is
     * gelu_mul's output, which the fold's replaces-hook cannot hand to the optional `out_bf16`, so
     * that form writes none. */
    const char* act = r4d_gets(a, "act");
    const int actm = !act ? -1 : !std::strcmp(act, "silu") ? 0 : !std::strcmp(act, "gelu_tanh") ? 1 : -1;
    if (actm < 0) return R4D_NO(RAD_E_UNSUPPORTED);
    if (actm == 1 && y) return R4D_NO(RAD_E_UNSUPPORTED);

    /* The gated width from `q`, the buffer written; N and K from the op's parameters, since the
     * weight operands are packed bytes. */
    const long long M = q->shape[0], nout = q->shape[1];
    const long long N = r4d_geti_or(a, "N", 0), K = r4d_geti_or(a, "K", 0);
    if (M < 1 || M > R4D_MXG_MAX_M || nout < 128 || nout % 128 || nout / 128 > R4D_MXGG_MAX_GROUPS)
        return R4D_NO(RAD_E_SHAPE);
    if (N != 2 * nout || K < 128 || K % 128) return R4D_NO(RAD_E_SHAPE);
    if (x->shape[0] != M || r4d_numel(x) != M * K) return R4D_NO(RAD_E_SHAPE);
    if (sc->shape[0] != M || sc->shape[1] != nout / 128) return R4D_NO(RAD_E_SHAPE);
    if (y && (y->shape[0] != M || y->shape[1] != nout)) return R4D_NO(RAD_E_SHAPE);
    /* The activation scale grid as the gemm_nt_q rows read it (mx_ascale_grid), so the fold and the
     * GEMM it replaces take every scale plane the same way. */
    GemmOps go{};
    go.ascale = xs; go.M = M; go.K = K;
    int as_group = 0, as_rs_i = 1;
    if (mx_ascale_grid(go, &as_group, &as_rs_i) != RAD_OK) return R4D_NO(RAD_E_SHAPE);
    const bool ablk = as_group == 128;
    const long long as_rs = as_rs_i;
    /* Row pitches; r4d_row_pitch is -1 for a tensor not contiguous past its leading axis. A is read
     * a dword at a time. */
    const long long lda = r4d_row_pitch(x), qp = r4d_row_pitch(q), sp = r4d_row_pitch(sc);
    const long long yp = y ? r4d_row_pitch(y) : 0;
    if (lda < K || lda % 4 || qp < nout || sp < nout / 128 || (y && yp < nout))
        return R4D_NO(RAD_E_STRIDE);
    if (!r4d_aligned(x->data, 16) || !r4d_aligned(w->data, 16) || !r4d_aligned(q->data, 4) ||
        !r4d_aligned(ws->data, 4) || !r4d_aligned(wr->data, 4) || qp % 4)
        return R4D_NO(RAD_E_ALIGN);
    /* The cross-block product and amaxes are the op's scratch (sized by the hook below); a
     * shorter one is refused. */
    if (!a->scratch || a->scratch_bytes < mxgg_scratch_bytes(M, nout)) return R4D_NO(RAD_E_SCRATCH);
    unsigned* cnt = mxgg_out_ctr(q->data);
    if (!cnt) return R4D_NO(RAD_E_NOMEM);

    R4D_TRY("gemm_mxfp4a8_gated",
        mxgg_launch(ablk, actm, x->data, xs->data, w->data, ws->data, wr->data, q->data, sc->data,
                    y ? y->data : nullptr, a->scratch, cnt, (int)M, (int)K, (int)nout, (int)as_rs,
                    (int)lda, (int)N, (int)qp, (int)sp, (int)yp, s));
    return RAD_OK;
}

/* The op's scratch: the product and amaxes at the band's widest M, from N (twice the gated
 * width). */
extern "C" int64_t r4d_rad_gemm_mxfp4a8_gated_scratch(const RadArgs* a) {
    const long long M = r4d_geti_or(a, "M", 0), N = r4d_geti_or(a, "N", 0);
    if (M < 1 || M > R4D_MXG_MAX_M || N < 256 || N % 256) return 0;
    return (int64_t)mxgg_scratch_bytes(M, N / 2);
}
