// r4d_gemm_iqr_body.h -- the IQR GEMMs' kernels and launchers, included by the family units
// (r4d_gemm_iqr.hip and r4d_gemm_iqr_f1..f6.hip, and their f32-output twins r4d_gemm_iqr_o32.hip and
// r4d_gemm_iqr_o32_f1..f6.hip), each with R4D_IQR_FAM set: a unit builds the forms of its family
// (iqr_family_rule) only. Every form times every kernel variant is several thousand
// kernels, and a unit's device code is generated at its link on one thread (41-44 min as one unit);
// split by family the links run side by side. -flto-partitions is no substitute: the linked code
// object keeps one partition's kernel metadata.
#ifndef R4D_IQR_FAM
#error "r4d_gemm_iqr_body.h is included by a family unit, which sets R4D_IQR_FAM"
#endif
// gemm_nt_q over the IQR weights (r4d_iqr.h), decoded from their codes where they are read; VRAM
// holds a B-bit weight in B bits. Two rows, as the int8 family's (r4d_gemm_fp8a8.hip):
//
//   gemm_iqr_nt_m64   M <= 64 (decode and speculative verify). At M <= 8 a GEMV: a wave a 16-row
//                     tile, its lanes across K, each lane's decoded values one sudot4 against the
//                     activation. Above, the i8a8 narrow tile with each 128-K block's weight decoded
//                     and transposed into fragment order through LDS just before its WMMA steps.
//   gemm_iqr_tiled    any M (prefill). The i8a8 prefill tile over the int8 fragment plane in the
//                     caller's scratch, which the tile's blocks decode as they arrive, each value
//                     once.
//
// The narrow and prefill tiles compute what the int8 tiles compute over the same int8 values (their
// split, staging, accumulation order and fold), so a weight decoded here and the same weight's int8
// values in the int8 kernels give the same output bytes. The GEMV folds per lane and then sums
// across lanes: the product within f32 rounding.
//
// Every kernel takes its output's element as `OT`: uint16_t, bf16 as gemm_nt_q stores it, or float
// for gemm_nt_q_f32's twins (gemm_iqr_nt_m64_f32, gemm_iqr_tiled_f32), the f32 value the bf16 store
// rounds. Only the stores differ, so bf16 of an f32 output is the bf16 row's byte. A unit builds one
// of the two: R4D_IQR_O32 1 (r4d_gemm_iqr_o32*.hip) the f32 forms, else the bf16 ones, so the f32
// kernels' links run beside the bf16 units' rather than doubling theirs.
#ifndef R4D_IQR_O32
#define R4D_IQR_O32 0
#endif

#include "r4d.h"
#include "r4d_args.h"
#include "r4d_emit.h"
#include "r4d_fp8_wmma.h"
#include "r4d_iqr.h"
#include "r4d_iqr_dec.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>

/* The i8a8 narrow tile's grid and split rules and its finisher counters (r4d_gemm_fp8a8.hip): a
 * split here sums each output as the int8 tile's does. */
uint32_t r4d_8a8_narrow_mw(uint32_t n, uint32_t m);
uint32_t r4d_8a8_narrow_ksplit(uint32_t N, uint32_t K, uint32_t M, uint32_t* ck, uint32_t target);
unsigned int* r4d_8a8_split_ctr(RadStream s, const void* out);


namespace {

using namespace r4d_fp8;
using namespace r4d_iqr;
using namespace r4d_iqr_dev;

constexpr uint32_t kWave = 32, kBlock = 128, kFK = 256;

/* The waves the narrow tile's K split aims for: four times the int8 tile's 128. A wave here decodes
 * each unit and transposes it through LDS before its WMMA steps, so a weight N = 5120 rows wide
 * (down, the attention and delta-net outputs: 320 waves) left unsplit keeps about one wave a SIMD
 * and stalls on its own decode. At 8 tokens, 2 / 4 / 6 bits: down (K = 8704) 74 -> 54 / 56 / 66 us,
 * the outputs (K = 3072) 29 -> 24 / 25 / 30 us; 1024 and more lose on the outputs. */
constexpr uint32_t kIqrSplitWaves = 512;

#include "r4d_gemm_8a8_prefill.h"

/* ---- the GEMV: M <= 8 ----------------------------------------------------------------------
 *
 * A wave a 16-row tile, its lanes across K: lane l takes columns 4l .. 4l + 3 of each 128-K block,
 * so its decoded values of a row are one sudot4 against the activation's four bytes there, and a
 * row's sum is folded into f32 with the (row, block) and (token, block) scales a block at a time,
 * in each lane, then summed across the wave once at the end. The weight stream is the codes' own
 * bytes, fetched a block ahead; the work a value is its decode, a quarter sudot4 a token and half
 * an f32 fold. Split over K into partial planes when the tiles alone leave the card idle; the last
 * z block of a column of blocks sums them in ascending z.
 *
 * The fold order differs from the WMMA tile's (per lane, then across lanes), so the output is the
 * product within f32 rounding rather than the int8 tile's bytes.
 *
 * AG32 (dtype i8a8h32): the activation's scale per (token, 32 K); a lane's four columns lie in its
 * block's group lane / 8, so it folds with that group's scale and nothing else changes. TWO (dtype
 * i8a8h32x2, or i8a8hx2 at a scale per 128): the lo codes K columns on and their scales K / 32 (K / 128) on; each
 * decoded value is dotted with both, so the weight is decoded once for the two passes. R4 (dtype i8a8h32r4): the lo codes
 * four bits a value K bytes on (r4_byte's order), at a 16th of the hi scale, dotted as TWO's. */
constexpr uint32_t kGW = 8;   /* waves a block */
/* This unit's output element, the kernels' OT (R4D_IQR_O32). */
#if R4D_IQR_O32
typedef float IqrOut;
#else
typedef uint16_t IqrOut;
#endif
/* An output, as the bf16 store rounds it or (OT float) the f32 value itself. */
template <class OT>
__device__ __forceinline__ void out_store(OT* __restrict__ p, size_t i, float v) {
    if constexpr (sizeof(OT) == 4) p[i] = v;
    else p[i] = f32_to_bf16(v);
}
template <class F, uint32_t MT, bool AG32 = false, bool TWO = false, bool R4 = false, class OT = uint16_t>
__global__ __launch_bounds__(kGW * kWave) R4D_WAVES(6)
void iqr_gemv_kernel(Ctx c0, const int8_t* __restrict__ X, const float* __restrict__ XS,
                     float* __restrict__ part, OT* __restrict__ Y,
                     unsigned int* __restrict__ Ctr, uint32_t N, uint32_t x_ld, uint32_t xs_ld,
                     uint32_t kbs) {
    static_assert(!R4 || !TWO, "the four-bit residual is one pass's");
    constexpr bool LO = TWO || R4;   /* a second code a value */
    using D = Dec<F, true>;
    __shared__ __attribute__((aligned(16))) int8_t s_tab[D::kTab];
    const uint32_t tid = threadIdx.x, lane = tid & (kWave - 1);
    const uint32_t wave = __builtin_amdgcn_readfirstlane(tid / kWave);
    Ctx c = c0;
    c.tab = s_tab;
    D::stage(s_tab, c, tid, kGW * kWave);
    __syncthreads();

    const uint32_t rt = blockIdx.x * kGW + wave;
    const bool alive = rt * 16u < N;
    const uint32_t kb0 = blockIdx.z * kbs, kb1 = min(c.nkb, kb0 + kbs);
    const uint32_t myrow = rt * 16u + (lane & 15u);

    float acc[16][MT];
#pragma unroll
    for (uint32_t q = 0; q < 16; ++q)
#pragma unroll
        for (uint32_t m = 0; m < MT; ++m) acc[q][m] = 0.0f;

    typename D::Raw cur = D::fetch(c, rt, kb0, lane, alive && kb0 < kb1), nxt;
    for (uint32_t kb = kb0; kb < kb1; ++kb) {
        if (kb + 1u < kb1) nxt = D::fetch(c, rt, kb + 1u, lane, alive);
        uint32_t xv[MT];
        float as[MT];
        [[maybe_unused]] uint32_t xl[MT];   /* TWO: the lo codes and their scales */
        [[maybe_unused]] float al[MT];
#pragma unroll
        for (uint32_t m = 0; m < MT; ++m) {
            const int8_t* const xr = X + (size_t)m * x_ld + kb * kBlock + 4u * lane;
            xv[m] = *(const uint32_t*)xr;
            as[m] = XS[(size_t)m * xs_ld + (AG32 ? kb * 4u + lane / 8u : kb)];
            if constexpr (TWO) {
                xl[m] = *(const uint32_t*)(xr + (size_t)c.nkb * kBlock);
                al[m] = XS[(size_t)m * xs_ld + (AG32 ? (c.nkb + kb) * 4u + lane / 8u : c.nkb + kb)];
            }
            if constexpr (R4) {   /* the lane's four residual codes, at a 16th of its scale */
                const uint32_t h = *(const uint16_t*)(X + (size_t)m * x_ld + (size_t)c.nkb * kBlock +
                                                      (kb * kBlock + (lane / 8u) * 32u) / 2u + r4_byte((lane % 8u) * 4u));
                xl[m] = r4_bytes4(h);
                al[m] = as[m] * 0.0625f;
            }
        }
        /* Row (lane & 15)'s fold scale and ratio, read by every lane through readlane. */
        const float fs = alive ? fold_f32<F>(c, myrow, kb) : 0.0f;
        const float ratio = alive ? rb_ratio<F>(c, myrow, kb) : 0.0f;
        uint32_t w[16];
        /* A computed trellis off the tcq_rb grid decodes each value as its byte sum, the value
         * plus 126: one sudot4 of the unsigned sums less 126 times the lane's activation sum. */
        constexpr bool UNS = D::MAD && F::LRB == 0;
        [[maybe_unused]] int xsum[MT], lsum[MT];
        if constexpr (UNS) {
#pragma unroll
            for (uint32_t m = 0; m < MT; ++m) {
                xsum[m] = 126 * __builtin_amdgcn_sudot4(true, (int)xv[m], false, 0x01010101, 0, false);
                if constexpr (LO)
                    lsum[m] = 126 * __builtin_amdgcn_sudot4(true, (int)xl[m], false, 0x01010101, 0, false);
            }
        }
        if constexpr (UNS && MT == 1) {
            /* One token: each value's hash dotted with its activation byte in every byte lane
             * sums the value's bytes and multiplies in one instruction, nothing packed. */
            uint32_t h[16][4];
            D::hashes(cur, c, h);
            uint32_t xs[4];
            [[maybe_unused]] uint32_t ls[4];
#pragma unroll
            for (uint32_t e = 0; e < 4; ++e) {
                xs[e] = ((xv[0] >> (8u * e)) & 0xFFu) * 0x01010101u;
                if constexpr (LO) ls[e] = ((xl[0] >> (8u * e)) & 0xFFu) * 0x01010101u;
            }
#pragma unroll
            for (uint32_t q = 0; q < 16; ++q) {
                const float wsq = __builtin_bit_cast(float, __builtin_amdgcn_readlane(__float_as_int(fs), q));
                int d = -xsum[0];
#pragma unroll
                for (uint32_t e = 0; e < 4; ++e)
                    d = __builtin_amdgcn_sudot4(false, (int)h[q][e], true, (int)xs[e], d, false);
                acc[q][0] = fmaf((float)d, wsq * as[0], acc[q][0]);
                if constexpr (LO) {
                    int dl = -lsum[0];
#pragma unroll
                    for (uint32_t e = 0; e < 4; ++e)
                        dl = __builtin_amdgcn_sudot4(false, (int)h[q][e], true, (int)ls[e], dl, false);
                    acc[q][0] = fmaf((float)dl, wsq * al[0], acc[q][0]);
                }
            }
        } else {
            D::template rows<UNS>(cur, c, ratio, w);
            D::unzero(c, rt, kb, w);
#pragma unroll
            for (uint32_t q = 0; q < 16; ++q) {
                const float wsq = __builtin_bit_cast(float, __builtin_amdgcn_readlane(__float_as_int(fs), q));
#pragma unroll
                for (uint32_t m = 0; m < MT; ++m) {
                    int d = __builtin_amdgcn_sudot4(!UNS, (int)w[q], true, (int)xv[m], 0, false);
                    if constexpr (UNS) d -= xsum[m];
                    acc[q][m] = fmaf((float)d, wsq * as[m], acc[q][m]);
                    if constexpr (LO) {
                        int dl = __builtin_amdgcn_sudot4(!UNS, (int)w[q], true, (int)xl[m], 0, false);
                        if constexpr (UNS) dl -= lsum[m];
                        acc[q][m] = fmaf((float)dl, wsq * al[m], acc[q][m]);
                    }
                }
            }
        }
        cur = nxt;
    }
#pragma unroll
    for (uint32_t q = 0; q < 16; ++q)
#pragma unroll
        for (uint32_t m = 0; m < MT; ++m) acc[q][m] = r4d_wave_sum(acc[q][m]);
    if constexpr (F::SC == kRowF32) {
        /* each row's own scale, after its blocks' sums (lane q's row q; a split's partials are
         * linear in it) */
        const float rs = alive ? row_scale<F>(c, rt * 16u + (lane & 15u)) : 0.0f;
#pragma unroll
        for (uint32_t q = 0; q < 16; ++q) {
            const float rq = __builtin_bit_cast(float, __builtin_amdgcn_readlane(__float_as_int(rs), q));
#pragma unroll
            for (uint32_t m = 0; m < MT; ++m) acc[q][m] *= rq;
        }
    }
    if (lane < 16u && alive) {
        /* lane q stores row q: the sums are wave-uniform, picked by a constant index */
#pragma unroll
        for (uint32_t q = 0; q < 16; ++q)
            if (lane == q) {
#pragma unroll
                for (uint32_t m = 0; m < MT; ++m) {
                    const size_t o = (size_t)m * N + rt * 16u + q;
                    if (gridDim.z > 1u) part[(size_t)blockIdx.z * MT * N + o] = acc[q][m];
                    else out_store(Y, out_at(c, m, rt * 16u + q, N), acc[q][m]);
                }
            }
    }
    if (gridDim.z > 1u) {
        __threadfence();
        __syncthreads();
        __shared__ unsigned int s_arrived;
        if (tid == 0)
            s_arrived = __hip_atomic_fetch_add(&Ctr[blockIdx.x], 1u, __ATOMIC_ACQ_REL,
                                               __HIP_MEMORY_SCOPE_AGENT);
        __syncthreads();
        if (s_arrived + 1u == gridDim.z) {
            if (tid == 0)
                __hip_atomic_store(&Ctr[blockIdx.x], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __threadfence();
            const uint32_t r0 = blockIdx.x * kGW * 16u, nr = min(kGW * 16u, N - r0);
            for (uint32_t i = tid; i < nr * MT; i += kGW * kWave) {
                const size_t o = (size_t)(i / nr) * N + r0 + i % nr;
                float v = 0.0f;
                for (uint32_t z = 0; z < gridDim.z; ++z) v += part[(size_t)z * MT * N + o];
                out_store(Y, out_at(c, i / nr, r0 + i % nr, N), v);
            }
        }
    }
}

/* ---- the narrow tile: 8 < M <= 64 -----------------------------------------------------------
 *
 * r4d_gemm_fp8a8.hip's gemm_fp8a8_body at I8, unfused: MW waves a block, a wave one 16-row weight
 * tile against NT 16-token tiles staged through LDS, split-K over the caller's scratch with the
 * last z block reducing. Only the weight operand's source differs: each 128-K block's unit is
 * decoded and transposed into fragment order through the wave's LDS tile (r4d_iqr_dec.h), its two
 * supertiles just before their eight WMMA steps. The int8 tile's arithmetic, so its bytes.
 *
 * AG32 (dtype i8a8h32): each 32-column group's two k steps fold with the token's scale of that
 * group, from a zero accumulator, as the prefill tile's AG32 fold. TWO (dtype i8a8h32x2): the lo
 * codes are staged beside the hi ones and each decoded half-block is used by both, in the prefill
 * tile's order (hi then lo of the first 64 columns, then of the second), so without a split the
 * output is that tile's bytes. R4 (dtype i8a8h32r4): the lo codes four bits a value, widened to
 * bytes as they are staged and folded at a 16th of the hi scale: TWO's loop over the exact weight. */
template <class F, uint32_t NT, uint32_t MW, bool AG32 = false, bool TWO = false, bool R4 = false,
          class OT = uint16_t>
__global__ __launch_bounds__(MW * kWave) R4D_WAVES(MW >= 8u ? 4u : 6u)
void iqr_m64_kernel(Ctx c0, const uint8_t* __restrict__ Bp, const float* __restrict__ Sb,
                    void* __restrict__ Y, OT* __restrict__ C, unsigned int* __restrict__ Ctr,
                    uint32_t rows, uint32_t cols, uint32_t nb, uint32_t b_ld, uint32_t sb_ld,
                    uint32_t ck) {
    static_assert(!R4 || !TWO, "the four-bit residual is one pass's");
    constexpr bool LO = TWO || R4;   /* a second code a value, staged as a second int8 plane */
    using D = Dec<F>;
    constexpr uint32_t FK = kFK, FN = NT * 16, FM = MW * 16, kU = FK / kBlock;
    constexpr uint32_t kPlane = FN * lds_pitch<FK>(), kPlanes = LO ? 2u : 1u;
    __shared__ uint8_t s_b[kPlanes * kPlane];
    __shared__ __attribute__((aligned(16))) int8_t s_tab[D::kTab];
    __shared__ __attribute__((aligned(16))) uint8_t s_tr[MW * kTrBytes];

    const uint32_t tid = threadIdx.x, lane = tid & (kWave - 1), wave = tid / kWave;
    const uint32_t kbeg = ck ? blockIdx.z * ck : 0u;
    const uint32_t kend = ck ? min(cols, kbeg + ck) : cols;
    if (kbeg >= kend) return;

    Ctx c = c0;
    c.tab = s_tab;
    uint8_t* const tr = s_tr + wave * kTrBytes;
    D::stage(s_tab, c, tid, MW * kWave);

    const uint32_t m0 = blockIdx.x * FM, n0 = blockIdx.y * FN;
    const uint32_t wrow0 = m0 + wave * 16u;

    f8v raw[NT], out[NT];
#pragma unroll
    for (uint32_t j = 0; j < NT; ++j) { raw[j] = acc_zero(); out[j] = acc_zero(); }

    /* The activation's staging: the int8 narrow tile's (kTPR threads a row). */
    constexpr uint32_t kSeg = 32, kTPR = FK / kSeg, kRPP = (MW * kWave) / kTPR;
    constexpr uint32_t kBP = (FN + kRPP - 1) / kRPP;
    const uint32_t sn = tid / kTPR, sk = (tid % kTPR) * kSeg;
    const uint32_t brow0 = n0 + frag_c(lane);
    const uint8_t* bsrc = Bp + (size_t)(n0 + sn) * b_ld + sk;
    const uint32_t arow = wrow0 / 16u;
    const bool alive = wrow0 < rows;
    const bool k_live = kbeg + sk + kSeg <= cols;

    Stage8 pb[kBP];
    [[maybe_unused]] Stage8 pl[LO ? kBP : 1u];   /* the lo codes: K columns on (TWO), or four bits a value K bytes on (R4) */
    /* R4: a thread's 32 columns are one group, its 16 bytes at half the column */
    auto lo_load = [&](const uint8_t* rowp, uint32_t col, bool live) {
        if constexpr (R4) {
            uint4 g = make_uint4(0, 0, 0, 0);
            if (live) g = *(const uint4*)(rowp + cols + col / 2u);
            return r4_group8(g);
        } else {
            return stage8_load(rowp + cols + col, live);
        }
    };
#pragma unroll
    for (uint32_t p = 0; p < kBP; ++p) {
        const uint32_t r = sn + p * kRPP;
        pb[p] = stage8_load(bsrc + (size_t)p * kRPP * b_ld + kbeg, k_live && r < FN && n0 + r < nb);
        if constexpr (LO)
            pl[p] = lo_load(bsrc - sk + (size_t)p * kRPP * b_ld, kbeg + sk, k_live && r < FN && n0 + r < nb);
    }
    typename D::Raw pf[kU], pfn[kU];
#pragma unroll
    for (uint32_t p = 0; p < kU; ++p) {
        const uint32_t kb = kbeg / kBlock + p;
        pf[p] = D::fetch(c, arow, kb, lane, alive && kb < c.nkb);
    }
    __syncthreads();   /* the table */

    for (uint32_t c0k = kbeg; c0k < kend; c0k += FK) {
#pragma unroll
        for (uint32_t p = 0; p < kBP; ++p) {
            const uint32_t r = sn + p * kRPP;
            if (r < FN) {
                stage8_store<FK>(s_b, r, sk, pb[p]);
                if constexpr (LO) stage8_store<FK>(s_b + kPlane, r, sk, pl[p]);
            }
        }
        __syncthreads();
        const uint32_t c1 = c0k + FK;
        if (c1 < kend) {
            const bool live = c1 + sk + kSeg <= cols;
#pragma unroll
            for (uint32_t p = 0; p < kBP; ++p) {
                const uint32_t r = sn + p * kRPP;
                if (r < FN) pb[p] = stage8_load(bsrc + (size_t)p * kRPP * b_ld + c1, live && n0 + r < nb);
                if constexpr (LO)
                    if (r < FN) pl[p] = lo_load(bsrc - sk + (size_t)p * kRPP * b_ld, c1 + sk, live && n0 + r < nb);
            }
#pragma unroll
            for (uint32_t p = 0; p < kU; ++p) {
                const uint32_t kb = c1 / kBlock + p;
                pfn[p] = D::fetch(c, arow, kb, lane, alive && kb < c.nkb);
            }
        }

#pragma unroll
        for (uint32_t p = 0; p < kU; ++p) {
            const uint32_t kbu = c0k / kBlock + p;
            uint32_t w[16];
            D::rows(pf[p], c, alive ? rb_ratio<F>(c, wrow0 + (lane & 15u), kbu) : 0.0f, w);
            D::unzero(c, arow, kbu, w);
            Stage8 a8[2];
            frag(w, tr, lane, a8);
            if constexpr (AG32 || LO) {   /* LO at a scale per 128 (i8a8hr4): each group at the block's scale */
                /* the block's weight factors, as the fold below reads them */
                float wsr[8];
                if constexpr (F::SC == kRowF32) {
                    const float f = alive ? fold_f32<F>(c, wrow0, kbu) : 0.0f;
#pragma unroll
                    for (uint32_t t = 0; t < 8; ++t) wsr[t] = f;
                } else {
#pragma unroll
                    for (uint32_t t = 0; t < 8; ++t)
                        wsr[t] = alive ? fold_f32<F>(c, wrow0 + acc_row(lane, t), kbu) : 0.0f;
                }
                /* The planes stay a loop: unrolled with the halves and k steps, the two-pass and residual
                 * tiles of 17-64 tokens kept 230-950 more VGPRs live than 256 and spilled them to scratch. */
#pragma unroll
                for (uint32_t h = 0; h < 2u; ++h)
#pragma unroll 1
                    for (uint32_t pp = 0; pp < kPlanes; ++pp)
#pragma unroll
                        for (uint32_t k4 = 0; k4 < 4u; ++k4) {
                            const uint32_t ks = p * kBlock + (h * 4u + k4) * kK;
                            const i2v af = frag_of(a8[h], k4);
                            i2v bf[NT];
#pragma unroll
                            for (uint32_t j = 0; j < NT; ++j) bf[j] = frag<FK>(s_b + pp * kPlane, j * 16, ks, lane);
#pragma unroll
                            for (uint32_t j = 0; j < NT; ++j)
                                raw[j] = mma8<true>(af, bf[j], k4 % 2u == 0u ? acc_zero() : raw[j]);
                            if (k4 % 2u == 1u) {   /* a 32-column group's two k steps are done: fold it */
                                /* TWO: the lo scales K / 32 on; R4: the hi scale's 16th */
                                const uint32_t g = AG32 ? ((R4 ? 0u : pp) * c.nkb + kbu) * 4u + h * 2u + k4 / 2u
                                                        : (TWO ? pp * c.nkb : 0u) + kbu;
#pragma unroll
                                for (uint32_t j = 0; j < NT; ++j) {
                                    const uint32_t tok = brow0 + j * 16;
                                    const float s = tok < nb ? Sb[(size_t)tok * sb_ld + g] * (R4 && pp ? 0.0625f : 1.0f) : 0.0f;
#pragma unroll
                                    for (uint32_t t = 0; t < 8; ++t)
                                        out[j][t] = __builtin_fmaf(acc_val<true>(raw[j][t]), wsr[t] * s, out[j][t]);
                                }
                            }
                        }
                continue;
            }
#pragma unroll
            for (uint32_t kk = 0; kk < kBlock / kK; ++kk) {
                const uint32_t ks = p * kBlock + kk * kK;
                const i2v af = frag_of(a8[kk / 4u], kk % 4u);
                i2v bf[NT];
#pragma unroll
                for (uint32_t j = 0; j < NT; ++j) bf[j] = frag<FK>(s_b, j * 16, ks, lane);
#pragma unroll
                for (uint32_t j = 0; j < NT; ++j) raw[j] = mma8<true>(af, bf[j], raw[j]);
            }
            /* The unit's 128-K block is done: fold its sums. Units are 128-K aligned and a split's
             * slice is a whole number of FK chunks (narrow_ksplit), so every block ends here. */
            {
                const uint32_t kb = kbu;
                /* A lane's eight accumulator rows, consecutive rows of the wave's tile; under one
                 * f32 scale a row the block's factor is the same for all of them. */
                float wsr[8];
                if constexpr (F::SC == kRowF32) {
                    const float f = alive ? fold_f32<F>(c, wrow0, kb) : 0.0f;
#pragma unroll
                    for (uint32_t t = 0; t < 8; ++t) wsr[t] = f;
                } else {
#pragma unroll
                    for (uint32_t t = 0; t < 8; ++t)
                        wsr[t] = alive ? fold_f32<F>(c, wrow0 + acc_row(lane, t), kb) : 0.0f;
                }
#pragma unroll
                for (uint32_t j = 0; j < NT; ++j) {
                    const uint32_t tok = brow0 + j * 16;
                    const float s = tok < nb ? Sb[(size_t)tok * sb_ld + kb] : 0.0f;
                    if constexpr (F::SC == kRowF32) {
                        const float ws = wsr[0] * s;
#pragma unroll
                        for (uint32_t t = 0; t < 8; ++t) {
                            out[j][t] += acc_val<true>(raw[j][t]) * ws;
                            raw[j][t] = 0.0f;
                        }
                    } else {
#pragma unroll
                        for (uint32_t t = 0; t < 8; ++t) {
                            out[j][t] += acc_val<true>(raw[j][t]) * (wsr[t] * s);
                            raw[j][t] = 0.0f;
                        }
                    }
                }
            }
        }
#pragma unroll
        for (uint32_t p = 0; p < kU; ++p) pf[p] = pfn[p];
        __syncthreads();
    }

    /* The int8 narrow tile's store: eight consecutive weight rows of one token a lane a tile, one
     * 16-byte write (rows is a multiple of 16), into the split's partial plane or C. */
    float* const part = ck ? (float*)Y + (size_t)blockIdx.z * rows * nb : nullptr;
    const uint32_t cl = frag_c(lane);
#pragma unroll
    for (uint32_t j = 0; j < NT; ++j) {
        const uint32_t col = n0 + j * 16 + cl;
        const uint32_t r0 = wrow0 + acc_row(lane, 0);
        if (col >= nb || r0 >= rows) continue;
        f8v ov = out[j];
        if constexpr (F::SC == kRowF32)
#pragma unroll
            for (uint32_t t = 0; t < 8; ++t) ov[t] *= row_scale<F>(c, r0 + t);
        const size_t o = (size_t)col * rows + r0;
        if (ck) {
            __attribute__((aligned(16))) float pv[8];
#pragma unroll
            for (uint32_t t = 0; t < 8; ++t) pv[t] = ov[t];
            *(uint4*)(part + o) = *(const uint4*)pv;
            *(uint4*)(part + o + 4) = *(const uint4*)(pv + 4);
        } else if (c.omap) {   /* a row slab: each row to its column */
            if constexpr (sizeof(OT) == 4) {
#pragma unroll
                for (uint32_t t = 0; t < 8; ++t) C[out_at(c, col, r0 + t, rows)] = ov[t];
            } else {
#pragma unroll
                for (uint32_t t = 0; t < 8; t += 2) {
                    const uint32_t p = bf16x2_rne(ov[t], ov[t + 1]);
                    C[out_at(c, col, r0 + t, rows)] = (uint16_t)(p & 0xFFFFu);
                    C[out_at(c, col, r0 + t + 1, rows)] = (uint16_t)(p >> 16);
                }
            }
        } else if constexpr (sizeof(OT) == 4) {   /* the eight f32 values, two 16-byte stores */
            *(float4*)(C + o) = make_float4(ov[0], ov[1], ov[2], ov[3]);
            *(float4*)(C + o + 4) = make_float4(ov[4], ov[5], ov[6], ov[7]);
        } else {
            *(uint4*)(C + o) = make_uint4(bf16x2_rne(ov[0], ov[1]), bf16x2_rne(ov[2], ov[3]),
                                          bf16x2_rne(ov[4], ov[5]), bf16x2_rne(ov[6], ov[7]));
        }
    }

    /* The int8 narrow tile's split finisher: the last z block of a column sums the partials in
     * ascending z, so the bytes are those of the separate reduce. */
    if (ck && Ctr) {
        __threadfence();
        __syncthreads();
        __shared__ unsigned int s_arrived;
        if (tid == 0)
            s_arrived = __hip_atomic_fetch_add(&Ctr[blockIdx.x], 1u, __ATOMIC_ACQ_REL,
                                               __HIP_MEMORY_SCOPE_AGENT);
        __syncthreads();
        if (s_arrived + 1u == gridDim.z) {
            if (tid == 0)
                __hip_atomic_store(&Ctr[blockIdx.x], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __threadfence();
            const uint32_t rlo = m0, rhi = min(m0 + FM, rows);
            const float* const w0 = (const float*)Y;
            for (uint32_t idx = tid; idx < (rhi - rlo) * nb; idx += MW * kWave) {
                const uint32_t r = rlo + idx / nb, col = idx % nb;
                const size_t o = (size_t)col * rows + r;
                float acc = 0.0f;
                for (uint32_t z = 0; z < gridDim.z; ++z) acc += w0[(size_t)z * rows * nb + o];
                out_store(C, out_at(c, col, r, rows), acc);
            }
        }
    }
}

/* The split's separate reduce, for a split with no counter block (r4d_gemm_fp8a8.hip's). */
template <class OT = uint16_t>
__global__ void iqr_splitk_reduce(const float* __restrict__ ws, OT* __restrict__ y,
                                  uint32_t n_out, uint32_t ksplit, Ctx c, uint32_t rows) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_out) return;
    float acc = 0.0f;
    for (uint32_t z = 0; z < ksplit; ++z) acc += ws[(size_t)z * n_out + i];
    out_store(y, out_at(c, (uint32_t)(i / rows), (uint32_t)(i % rows), rows), acc);
}

/* ---- the prefill: 64 < M ---------------------------------------------------------------------
 *
 * The int8 prefill tile (r4d_gemm_8a8_prefill.h) over the int8 fragment plane in the caller's
 * scratch, which the tile's own blocks decode as they arrive. The blocks of one 128-row N tile are
 * consecutive in the tile's raster order (its M bands within a group); each claims one of the N
 * tile's eight 16-row tiles at a time, decodes it into the plane (and its fold scales, where the
 * scale buffer is not already the int8 tile's), and once all eight are decoded every block of the
 * N tile runs the K loop over them. A block claims until none is left before it waits, so it never
 * waits on a block that has not started: no deadlock whatever the dispatch order. Later groups'
 * blocks find the N tile decoded and go straight to the K loop; the last block of the N tile
 * resets its three counters (claimed, decoded, finished), so they are zero for the next call.
 *
 * The decode is each value's once, overlapped with the other blocks' K loops, and the K loop is
 * the int8 tile's, so the output is its bytes. */
/* Eight int8 values (two dwords, low byte first) as eight nibbles: each rint(w / 16) in -8..7. */
__device__ __forceinline__ uint32_t r4_nib8(uint32_t a, uint32_t b) {
    uint32_t r = 0;
#pragma unroll
    for (uint32_t e = 0; e < 8; ++e) {
        const int v = (int)(int8_t)(((e < 4u ? a : b) >> (8u * (e % 4u))) & 0xFFu);
        const int n = min(max((int)rintf((float)v * 0.0625f), -8), 7);
        r |= ((uint32_t)n & 0xFu) << (4u * e);
    }
    return r;
}

template <class F>
struct IqrPre {
    Ctx c;
    uint8_t* fragp;
    uint16_t* sc;          /* the fold scales the tile reads, or null where the scale buffer is */
    uint8_t* w4p;          /* i8a8h32r4: the weight's nibbles (r4d_gemm_8a8_prefill.h R4), or null */
    unsigned int* ctl;     /* three counters an N tile */
    uint32_t nbm;          /* the M bands: blocks an N tile */

    __device__ void begin(uint32_t bm, uint32_t bn, uint8_t* lds) const {
        (void)bm;
        using D = Dec<F>;
        static_assert(kPWaves * kTrBytes <= kPrefillLds, "a wave's transpose tile in the staging LDS");
        __shared__ __attribute__((aligned(16))) int8_t s_tab[D::kTab];
        __shared__ uint32_t s_part;
        const uint32_t tid = threadIdx.x, lane = tid & (kWave - 1), wave = tid / kWave;
        unsigned int* const claimed = ctl + 3u * bn;
        unsigned int* const decoded = claimed + 1;
        Ctx cc = c;
        cc.tab = s_tab;
        uint8_t* const tr = lds + wave * kTrBytes;
        const uint32_t ksuper = c.nkb * 2u;
        bool staged = false;
        for (;;) {
            if (tid == 0)
                s_part = __hip_atomic_load(decoded, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) >= 8u
                             ? 8u
                             : __hip_atomic_fetch_add(claimed, 1u, __ATOMIC_RELAXED,
                                                      __HIP_MEMORY_SCOPE_AGENT);
            __syncthreads();
            const uint32_t part = s_part;
            __syncthreads();
            if (part >= 8u) break;
            if (!staged) {
                D::stage(s_tab, cc, tid, kPWaves * kWave);
                __syncthreads();
                staged = true;
            }
            const uint32_t rt = bn * 8u + part;
            /* A unit's codes are fetched a unit ahead of its decode, so a wave's units do not
             * each wait out a memory round trip. */
            typename D::Raw cur = D::fetch(cc, rt, wave, lane, wave < c.nkb), nxt;
            for (uint32_t kb = wave; kb < c.nkb; kb += kPWaves) {
                if (kb + kPWaves < c.nkb) nxt = D::fetch(cc, rt, kb + kPWaves, lane, true);
                uint32_t w[16];
                D::rows(cur, cc, rb_ratio<F>(cc, rt * 16u + (lane & 15u), kb), w);
                cur = nxt;
                D::unzero(cc, rt, kb, w);
                Stage8 s8[2];
                frag(w, tr, lane, s8);
#pragma unroll
                for (uint32_t h = 0; h < 2; ++h) {
                    uint8_t* d = fragp + ((size_t)rt * ksuper + 2u * kb + h) * kTileBytes +
                                 lane * kLaneBytes;
                    *(uint4*)d = s8[h].v;
                    *(uint4*)(d + 16) = s8[h].w;
                    if (w4p)   /* a fragment's eight values as eight nibbles; a group's two fragments a lane's eight bytes */
                        *(uint4*)(w4p + ((size_t)rt * ksuper + 2u * kb + h) * (kTileBytes / 2u) + lane * 16u) =
                            make_uint4(r4_nib8(s8[h].v.x, s8[h].v.y), r4_nib8(s8[h].v.z, s8[h].v.w),
                                       r4_nib8(s8[h].w.x, s8[h].w.y), r4_nib8(s8[h].w.z, s8[h].w.w));
                }
            }
            if (sc)
                for (uint32_t i = tid; i < 16u * c.nkb; i += kPWaves * kWave) {
                    const uint32_t kb = i / 16u;
                    sc[((size_t)rt * c.nkb + kb) * 16u + i % 16u] =
                        (uint16_t)fold_scale<F>(cc, rt * 16u + i % 16u, kb);
                }
            __threadfence();
            __syncthreads();
            if (tid == 0)
                __hip_atomic_fetch_add(decoded, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        }
        if (tid == 0)
            while (__hip_atomic_load(decoded, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) < 8u)
                __builtin_amdgcn_s_sleep(2);
        __syncthreads();
    }

    __device__ const int32_t* omap() const { return c.omap; }
    __device__ uint32_t ldy() const { return c.ldy; }

    __device__ void end(uint32_t bn) const {
        if (threadIdx.x != 0) return;
        unsigned int* const claimed = ctl + 3u * bn;
        if (__hip_atomic_fetch_add(claimed + 2, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1u ==
            nbm) {
            __hip_atomic_store(claimed, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(claimed + 1, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(claimed + 2, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
    }
};

template <class F, int RB, bool AG32 = false, bool TWO = false, bool R4 = false, class OT = uint16_t>
__global__ __launch_bounds__(kPWaves * kWave) R4D_WAVES(6)
void iqr_prefill_kernel(IqrPre<F> pre, const uint8_t* __restrict__ A, const float* __restrict__ Sa,
                        const uint8_t* __restrict__ W, const uint16_t* __restrict__ Sw,
                        OT* __restrict__ C, uint32_t M, uint32_t K, uint32_t N, uint32_t a_ld,
                        uint32_t sa_ld, uint32_t sw_ld) {
    if constexpr (F::SC == kRowF32) {
        /* the rows' scales as the buffer holds them (f32, or halves under rs16), then the blocks' factors */
        const uint8_t* const sb = pre.c.S;
        gemm_8a8_prefill_body<true, 32, IqrPre<F>, true, AG32, false, TWO, R4>(
            A, Sa, W, Sw, C, M, K, N, a_ld, sa_ld, sw_ld, pre, (const float*)sb,
            row_cf(sb, N, pre.c.rs16), pre.w4p, pre.c.rs16);
    } else {
        gemm_8a8_prefill_body<true, RB, IqrPre<F>, false, AG32, false, TWO, R4>(A, Sa, W, Sw, C, M, K, N, a_ld,
                                                                           sa_ld, sw_ld, pre, nullptr, nullptr, pre.w4p);
    }
}

/* ---- the forms built: r4d_iqr.h's list ------------------------------------------------ */

#define R4D_IQR_T(k, b, lv, l, lrb, sc) FormT<k, b, lv, l, lrb, sc>

struct Operands {
    const RadTensor *a, *as, *b, *bs, *y;
    long long M, N, K, nkb, a_ld, sa_ld;
    uint32_t word;
    /* `b_ref` (operand 6): a row slab's output map, the inverted gather index of the linear the
     * slab is one of (r4d_iqr_layout.cpp), from `slab_off`: y is the linear's [M, ldy] */
    const int32_t* omap = nullptr;
    long long ldy = 0;
    bool ag32;     /* dtype i8a8h32: the activation's scale per (row, 32 K) */
    bool two;      /* dtype i8a8h32x2 / i8a8hx2: and its hi and lo codes, [M][2K] and [M][2 K/32] / [M][2 K/128] */
    bool r4;       /* dtype i8a8h32r4 / i8a8hr4: the hi codes and a four-bit residual, [M][K + K/2], and
                    * the scales [M][K/32] / [M][K/128] */
};

int operands(const RadArgs* a, Operands* g) {
    g->a = r4d_opt(a, 0);
    g->as = r4d_opt(a, 1);
    g->b = r4d_opt(a, 2);
    g->bs = r4d_opt(a, 3);
    g->y = r4d_opt(a, 4);
    if (!g->a || !g->as || !g->b || !g->bs || !g->y) return R4D_NO(RAD_E_INVAL);
    if (!is_weight_dtype(g->b->dtype) || !is_scale_dtype(g->bs->dtype)) return R4D_NO(RAD_E_DTYPE);
    g->word = g->b->dtype & kWordMask;
    if ((g->bs->dtype & kWordMask) != g->word) return R4D_NO(RAD_E_DTYPE);
    /* `y` bf16, or f32 in an R4D_IQR_O32 unit (the gemm_nt_q_f32 rows) */
    if (g->a->dtype != RAD_I8 || g->as->dtype != RAD_F32 || g->y->dtype != (R4D_IQR_O32 ? RAD_F32 : RAD_BF16))
        return R4D_NO(RAD_E_DTYPE);
    if (g->b->rank != 2 || g->y->rank < 2 || g->a->rank < 2 || g->as->rank != 2)
        return R4D_NO(RAD_E_SHAPE);
    g->M = g->y->shape[0];
    if (g->M < 1 || r4d_numel(g->y) % g->M) return R4D_NO(RAD_E_SHAPE);
    g->N = r4d_numel(g->y) / g->M;
    g->K = g->b->shape[1];
    if (const RadTensor* m = r4d_opt(a, 6)) {   /* a row slab, written into its linear's output */
        if (m->dtype != RAD_I32 || !m->data) return R4D_NO(RAD_E_DTYPE);
        const long long nf = r4d_numel(m), off = r4d_geti_or(a, "slab_off", 0);
        if (g->N != nf || off < 0 || off + g->b->shape[0] > nf) return R4D_NO(RAD_E_SHAPE);
        g->omap = (const int32_t*)m->data + off;
        g->ldy = nf;
        g->N = g->b->shape[0];
    }
    if (g->b->shape[0] != g->N || g->N % 16 || g->K % kFK) return R4D_NO(RAD_E_SHAPE);
    g->nkb = g->K / kBlock;
    {
        const char* dt = r4d_gets(a, "dtype");
        const bool two128 = dt && std::strcmp(dt, "i8a8hx2") == 0;
        g->two = two128 || (dt && std::strcmp(dt, "i8a8h32x2") == 0);
        const bool r4_32 = dt && std::strcmp(dt, "i8a8h32r4") == 0;
        g->r4 = r4_32 || (dt && std::strcmp(dt, "i8a8hr4") == 0);
        g->ag32 = (g->two && !two128) || r4_32 || (dt && std::strcmp(dt, "i8a8h32") == 0);
    }
    if (g->a->shape[0] != g->M ||
        r4d_numel(g->a) != g->M * (g->two ? 2 * g->K : g->r4 ? g->K + g->K / 2 : g->K))
        return R4D_NO(RAD_E_SHAPE);
    if (g->as->shape[0] != g->M || g->as->shape[1] != (g->ag32 ? (g->two ? 8 : 4) * g->nkb : (g->two ? 2 : 1) * g->nkb))
        return R4D_NO(RAD_E_SHAPE);
    g->a_ld = r4d_row_pitch(g->a);
    g->sa_ld = r4d_row_pitch(g->as);
    if (g->a_ld < 0 || g->sa_ld < 0 || r4d_row_pitch(g->y) != (g->omap ? g->ldy : g->N))
        return R4D_NO(RAD_E_STRIDE);
    if (!r4d_aligned(g->a->data, 16) || !r4d_aligned(g->b->data, 256)) return R4D_NO(RAD_E_ALIGN);
    /* an f32 `y` takes eight outputs as two 16-byte stores */
    if (R4D_IQR_O32 && !r4d_aligned(g->y->data, 16)) return R4D_NO(RAD_E_ALIGN);
    const Form f = form(g->word);
    if (is_trellis(f.kind) && g->N % ((long long)1 << f.lrun)) return R4D_NO(RAD_E_SHAPE);
    return RAD_OK;
}

Ctx ctx_of(const Operands& g) {
    Ctx c{};
    c.W = (const uint8_t*)g.b->data;
    c.S = (const uint8_t*)g.bs->data;
    c.N = (uint32_t)g.N;
    c.nkb = (uint32_t)g.nkb;
    const Form f = form(g.word);
    c.run_tiles = is_trellis(f.kind) ? (1u << f.lrun) / 16u : 1u;
    c.omap = g.omap;
    c.ldy = (uint32_t)g.ldy;
    c.rs16 = f.rs16;
    return c;
}

/* The GEMV's K split: enough waves to keep the card's memory busy (2048 tiles' worth), each split at
 * least four blocks. A function of N and K alone. */
constexpr uint32_t kGemvMaxM = 8;
uint32_t gemv_ksplit(uint32_t N, uint32_t nkb) {
    const uint32_t tiles = N / 16u;
    uint32_t ks = std::min((2048u + tiles - 1u) / tiles, std::max(1u, nkb / 4u));
    const uint32_t kbs = (nkb + ks - 1u) / ks;
    return (nkb + kbs - 1u) / kbs;
}

template <class F, bool AG32 = false, bool TWO = false, bool R4 = false>
int gemv_launch(const Operands& g, void* scratch, long long scratch_bytes, RadStream stream) {
    const uint32_t N = (uint32_t)g.N, M = (uint32_t)g.M, nkb = (uint32_t)g.nkb;
    uint32_t ks = gemv_ksplit(N, nkb);
    const uint32_t gx = (N / 16u + kGW - 1u) / kGW;
    unsigned int* ctr = nullptr;
    if (ks > 1u) {
        ctr = gx <= 8192u ? r4d_8a8_split_ctr(stream, g.y->data) : nullptr;
        if (!ctr || !scratch || scratch_bytes < (long long)ks * kGemvMaxM * N * 4) ks = 1u;
    }
    const uint32_t kbs = (nkb + ks - 1u) / ks;
    const Ctx c = ctx_of(g);
    const dim3 grid(gx, 1, ks);
    int rc = RAD_E_SHAPE;
#define R4D_IQR_GV(mt_)                                                                              rc = R4D_EMIT(stream, (iqr_gemv_kernel<F, mt_, AG32, TWO, R4, IqrOut>), grid, dim3(kGW * kWave), 0, c,                                (const int8_t*)g.a->data, (const float*)g.as->data, (float*)scratch,                              (IqrOut*)g.y->data, ctr, N, (uint32_t)g.a_ld, (uint32_t)g.sa_ld, kbs)
    /* only the token counts m64_launch sends here: four on a computed trellis (half the kernels) */
    constexpr uint32_t gmax = F::KIND == kTrellisMad ? 4u : kGemvMaxM;
    switch (M) {
        case 1u: R4D_IQR_GV(1u); break;
        case 2u: R4D_IQR_GV(2u); break;
        case 3u: R4D_IQR_GV(3u); break;
        case 4u: R4D_IQR_GV(4u); break;
        case 5u: if constexpr (gmax >= 5u) { R4D_IQR_GV(5u); } break;
        case 6u: if constexpr (gmax >= 6u) { R4D_IQR_GV(6u); } break;
        case 7u: if constexpr (gmax >= 7u) { R4D_IQR_GV(7u); } break;
        case 8u: if constexpr (gmax >= 8u) { R4D_IQR_GV(8u); } break;
        default: return R4D_NO(RAD_E_SHAPE);
    }
#undef R4D_IQR_GV
    return rc == RAD_OK && hipGetLastError() == hipSuccess ? RAD_OK : R4D_NO(RAD_E_DEVICE);
}

template <class F, bool AG32 = false, bool TWO = false, bool R4 = false>
int m64_launch(const Operands& g, void* scratch, long long scratch_bytes, int split_n,
               RadStream stream) {
    const uint32_t N = (uint32_t)g.N, K = (uint32_t)g.K, M = (uint32_t)g.M;
    /* A computed trellis's GEMV pays its decode in VALU work beside every token's dot and fold;
     * from five tokens the narrow tile, which decodes a unit once for all of them, is faster
     * (gate_up at 4 bits: GEMV 120 / 136 / 186 us at 3 / 4 / 8 tokens, the tile 151 / 154 / 157). */
    constexpr uint32_t gemv_max = F::KIND == kTrellisMad ? 4u : kGemvMaxM;
    if (M <= gemv_max) return gemv_launch<F, AG32, TWO, R4>(g, scratch, scratch_bytes, stream);
    /* At most eight waves a block: each has its own transpose tile in LDS. The wave count changes
     * no output bit (r4d_gemm_fp8a8.hip's narrow_mw). The 32-column forms are built at eight only
     * (every small-M variant is a kernel a form; the link is single-threaded). */
    constexpr bool SMALL8 = AG32 || TWO || R4;   /* built at eight waves only */
    const uint32_t mw = SMALL8 ? 8u : std::min(r4d_8a8_narrow_mw(N, M), 8u);
    const uint32_t gx = (N + mw * 16u - 1) / (mw * 16u);
    uint32_t ck = 0;
    uint32_t ksplit = r4d_8a8_narrow_ksplit(split_n > 0 ? (uint32_t)split_n : N, K, M, &ck,
                                            kIqrSplitWaves);
    const long long need = ksplit > 1 ? (long long)ksplit * M * N * 4 : 0;
    if (need && (!scratch || scratch_bytes < need)) { ksplit = 1; ck = 0; }
    const uint32_t nt = M > 48 ? 4u : M > 32 ? 3u : M > 16 ? 2u : 1u;
    unsigned int* const ctr =
        ksplit > 1 && gx <= 8192u ? r4d_8a8_split_ctr(stream, g.y->data) : nullptr;
    void* const dst = ksplit > 1 ? scratch : g.y->data;
    const Ctx c = ctx_of(g);
    const dim3 grid(gx, 1, ksplit);
    int rc = RAD_E_SHAPE;
#define R4D_IQR_M64(mw_, nt_)                                                                    \
    rc = R4D_EMIT(stream, (iqr_m64_kernel<F, nt_, mw_, AG32, TWO, R4, IqrOut>), grid, dim3(mw_ * kWave), 0, c,  \
                  (const uint8_t*)g.a->data, (const float*)g.as->data, dst, (IqrOut*)g.y->data,   \
                  ctr, N, K, M, (uint32_t)g.a_ld, (uint32_t)g.sa_ld, ck)
#define R4D_IQR_M64_NT(mw_)                                                                      \
    do { if (nt == 4u) R4D_IQR_M64(mw_, 4u); else if (nt == 3u) R4D_IQR_M64(mw_, 3u);           \
         else if (nt == 2u) R4D_IQR_M64(mw_, 2u); else R4D_IQR_M64(mw_, 1u); } while (0)
    if constexpr (!SMALL8) {
        if (mw == 4u) R4D_IQR_M64_NT(4u);
        else if (mw == 8u) R4D_IQR_M64_NT(8u);
        else return R4D_NO(RAD_E_SHAPE);
    } else {
        R4D_IQR_M64_NT(8u);
    }
#undef R4D_IQR_M64_NT
#undef R4D_IQR_M64
    if (rc != RAD_OK || hipGetLastError() != hipSuccess) return R4D_NO(RAD_E_DEVICE);
    if (ksplit > 1 && !ctr) {
        const uint32_t n = M * N;
        if (R4D_EMIT(stream, iqr_splitk_reduce<IqrOut>, dim3((n + 255) / 256), dim3(256), 0,
                     (const float*)scratch, (IqrOut*)g.y->data, n, ksplit, c, N) != RAD_OK)
            return R4D_NO(RAD_E_DEVICE);
    }
    return RAD_OK;
}

template <class F>
int tiled_launch(const Operands& g, void* scratch, long long scratch_bytes, RadStream stream);

/* i8a8h32x2 and i8a8h32r4 at M <= 64: built for the computed trellis under the scales the prefill
 * tile takes them on (kRowF32, the trunk's, and a bf16 scale a (row, 128)); any other form runs the
 * prefill tile at these M as it did before (the row's scratch covers it). The tables' forms are
 * left out: a 12-bit grid's 16 KiB table and the two staged planes pass the 64 KiB of LDS. */
template <class F>
int m64_go(const Operands& g, void* scratch, long long scratch_bytes, int split_n, RadStream s) {
    if (!g.ag32 && !g.r4 && !g.two) return m64_launch<F>(g, scratch, scratch_bytes, split_n, s);
    /* i8a8h32 alone (no entry runs it) stays on the prefill tile: the row does not take it */
    if (g.ag32 && !g.two && !g.r4) return R4D_NO(RAD_E_UNSUPPORTED);
    if constexpr (F::KIND == kTrellisMad && (F::SC == kRowF32 || (F::SC == kBf16 && F::LRB == 0))) {
        if (g.two) return g.ag32 ? m64_launch<F, true, true>(g, scratch, scratch_bytes, split_n, s)
                                 : m64_launch<F, false, true>(g, scratch, scratch_bytes, split_n, s);   /* i8a8hx2 */
        if (g.ag32) return m64_launch<F, true, false, true>(g, scratch, scratch_bytes, split_n, s);
        return m64_launch<F, false, false, true>(g, scratch, scratch_bytes, split_n, s);   /* i8a8hr4 */
    } else {
        return tiled_launch<F>(g, scratch, scratch_bytes, s);
    }
}

/* The prefill's scratch: the int8 fragment plane, then (unless the scale buffer already is the
 * int8 tile's) its bf16 tile-major scales. */
bool own_scales_serve(const Form& f) {
    return (f.scale == kBf16 && f.lrb == 0) || f.scale == kRowF32;   /* kRowF32: read in place */
}
long long tiled_scratch(const Form& f, long long N, long long K, bool r4 = false) {
    return align256(N * K) + (own_scales_serve(f) ? 0 : align256(N * (K / kBlock) * 2)) +
           (r4 ? align256(N * K / 2) : 0);   /* i8a8h32r4: and the weight's nibbles */
}

template <class F>
int tiled_launch(const Operands& g, void* scratch, long long scratch_bytes, RadStream stream) {
    const Form f = form(g.word);
    if (!scratch || scratch_bytes < tiled_scratch(f, g.N, g.K, g.r4)) return R4D_NO(RAD_E_SHAPE);
    if (g.N % kPBN || (uintptr_t)g.y->data & 15u) return R4D_NO(RAD_E_SHAPE);
    unsigned int* const ctl = r4d_8a8_split_ctr(stream, g.y->data);
    if (!ctl || 3u * (uint32_t)(g.N / kPBN) > 8192u) {
        static std::atomic<int> said{0};
        if (said.fetch_add(1) == 0)
            fprintf(stderr, "libr4d: gemm_iqr_tiled N=%lld K=%lld M=%lld: %s\n", g.N, g.K, g.M,
                    ctl ? "more N tiles than one counter block holds" : "no split-counter block (see the split counters line)");
        return R4D_NO(RAD_E_DEVICE);
    }
    IqrPre<F> pre;
    pre.c = ctx_of(g);
    pre.fragp = (uint8_t*)scratch;
    pre.sc = own_scales_serve(f) ? nullptr : (uint16_t*)(pre.fragp + align256(g.N * g.K));
    pre.w4p = g.r4 ? pre.fragp + tiled_scratch(f, g.N, g.K) : nullptr;
    pre.ctl = ctl;
    const dim3 grid((uint32_t)((g.M + kPBM - 1) / kPBM), (uint32_t)(g.N / kPBN), 1);
    pre.nbm = grid.x;
    const uint16_t* const ws = pre.sc ? pre.sc : (const uint16_t*)g.bs->data;
    int rc;
#define R4D_IQR_PF(rb_)                                                                          \
    rc = R4D_EMIT(stream, (iqr_prefill_kernel<F, rb_, false, false, false, IqrOut>), grid,       \
                  dim3(kPWaves * kWave), 0, pre,                                                 \
                  (const uint8_t*)g.a->data, (const float*)g.as->data, (const uint8_t*)pre.fragp, \
                  ws, (IqrOut*)g.y->data, (uint32_t)g.M, (uint32_t)g.K, (uint32_t)g.N,            \
                  (uint32_t)g.a_ld, (uint32_t)g.sa_ld, (uint32_t)g.nkb)
    if (g.ag32) {
        /* i8a8h32: built for the row-scaled forms (kRowF32, the trunk's) and a bf16 scale a (row, 128) */
        if constexpr (F::SC == kRowF32) {
            rc = g.r4 ? R4D_EMIT(stream, (iqr_prefill_kernel<F, 32, true, false, true, IqrOut>), grid, dim3(kPWaves * kWave), 0,
                          pre, (const uint8_t*)g.a->data, (const float*)g.as->data,
                          (const uint8_t*)pre.fragp, ws, (IqrOut*)g.y->data, (uint32_t)g.M,
                          (uint32_t)g.K, (uint32_t)g.N, (uint32_t)g.a_ld, (uint32_t)g.sa_ld,
                          (uint32_t)g.nkb)
               : g.two ? R4D_EMIT(stream, (iqr_prefill_kernel<F, 32, true, true, false, IqrOut>), grid, dim3(kPWaves * kWave), 0,
                          pre, (const uint8_t*)g.a->data, (const float*)g.as->data,
                          (const uint8_t*)pre.fragp, ws, (IqrOut*)g.y->data, (uint32_t)g.M,
                          (uint32_t)g.K, (uint32_t)g.N, (uint32_t)g.a_ld, (uint32_t)g.sa_ld,
                          (uint32_t)g.nkb)
               : R4D_EMIT(stream, (iqr_prefill_kernel<F, 32, true, false, false, IqrOut>), grid, dim3(kPWaves * kWave), 0,
                          pre, (const uint8_t*)g.a->data, (const float*)g.as->data,
                          (const uint8_t*)pre.fragp, ws, (IqrOut*)g.y->data, (uint32_t)g.M,
                          (uint32_t)g.K, (uint32_t)g.N, (uint32_t)g.a_ld, (uint32_t)g.sa_ld,
                          (uint32_t)g.nkb);
        } else if constexpr (F::SC == kBf16 && F::LRB == 0) {
            /* a bf16 scale a (row, 128) (the head-fed projections): the int8 grid's fold, each row's own
             * scale a block with the activation's per 32 columns, as an int8 weight's */
            rc = g.r4 ? R4D_EMIT(stream, (iqr_prefill_kernel<F, 0, true, false, true, IqrOut>), grid, dim3(kPWaves * kWave), 0,
                          pre, (const uint8_t*)g.a->data, (const float*)g.as->data,
                          (const uint8_t*)pre.fragp, ws, (IqrOut*)g.y->data, (uint32_t)g.M,
                          (uint32_t)g.K, (uint32_t)g.N, (uint32_t)g.a_ld, (uint32_t)g.sa_ld,
                          (uint32_t)g.nkb)
               : g.two ? R4D_EMIT(stream, (iqr_prefill_kernel<F, 0, true, true, false, IqrOut>), grid, dim3(kPWaves * kWave), 0,
                          pre, (const uint8_t*)g.a->data, (const float*)g.as->data,
                          (const uint8_t*)pre.fragp, ws, (IqrOut*)g.y->data, (uint32_t)g.M,
                          (uint32_t)g.K, (uint32_t)g.N, (uint32_t)g.a_ld, (uint32_t)g.sa_ld,
                          (uint32_t)g.nkb)
               : R4D_EMIT(stream, (iqr_prefill_kernel<F, 0, true, false, false, IqrOut>), grid, dim3(kPWaves * kWave), 0,
                          pre, (const uint8_t*)g.a->data, (const float*)g.as->data,
                          (const uint8_t*)pre.fragp, ws, (IqrOut*)g.y->data, (uint32_t)g.M,
                          (uint32_t)g.K, (uint32_t)g.N, (uint32_t)g.a_ld, (uint32_t)g.sa_ld,
                          (uint32_t)g.nkb);
        } else {
            return R4D_NO(RAD_E_UNSUPPORTED);
        }
    } else if (g.two) {
        /* i8a8hx2: the two passes at a scale per 128, the one-pass loop over the 2K activation columns */
        if constexpr (F::SC == kRowF32) {
            rc = R4D_EMIT(stream, (iqr_prefill_kernel<F, 32, false, true, false, IqrOut>), grid, dim3(kPWaves * kWave), 0,
                          pre, (const uint8_t*)g.a->data, (const float*)g.as->data, (const uint8_t*)pre.fragp, ws,
                          (IqrOut*)g.y->data, (uint32_t)g.M, (uint32_t)g.K, (uint32_t)g.N, (uint32_t)g.a_ld,
                          (uint32_t)g.sa_ld, (uint32_t)g.nkb);
        } else if constexpr (F::SC == kBf16 && F::LRB == 0) {
            rc = R4D_EMIT(stream, (iqr_prefill_kernel<F, 0, false, true, false, IqrOut>), grid, dim3(kPWaves * kWave), 0,
                          pre, (const uint8_t*)g.a->data, (const float*)g.as->data, (const uint8_t*)pre.fragp, ws,
                          (IqrOut*)g.y->data, (uint32_t)g.M, (uint32_t)g.K, (uint32_t)g.N, (uint32_t)g.a_ld,
                          (uint32_t)g.sa_ld, (uint32_t)g.nkb);
        } else {
            return R4D_NO(RAD_E_UNSUPPORTED);
        }
    } else if (g.r4) {
        /* i8a8hr4: one pass at a scale per 128 with the residual's int4 step, the row-scaled and bf16 forms */
        if constexpr (F::SC == kRowF32) {
            rc = R4D_EMIT(stream, (iqr_prefill_kernel<F, 32, false, false, true, IqrOut>), grid, dim3(kPWaves * kWave), 0,
                          pre, (const uint8_t*)g.a->data, (const float*)g.as->data, (const uint8_t*)pre.fragp, ws,
                          (IqrOut*)g.y->data, (uint32_t)g.M, (uint32_t)g.K, (uint32_t)g.N, (uint32_t)g.a_ld,
                          (uint32_t)g.sa_ld, (uint32_t)g.nkb);
        } else if constexpr (F::SC == kBf16 && F::LRB == 0) {
            rc = R4D_EMIT(stream, (iqr_prefill_kernel<F, 0, false, false, true, IqrOut>), grid, dim3(kPWaves * kWave), 0,
                          pre, (const uint8_t*)g.a->data, (const float*)g.as->data, (const uint8_t*)pre.fragp, ws,
                          (IqrOut*)g.y->data, (uint32_t)g.M, (uint32_t)g.K, (uint32_t)g.N, (uint32_t)g.a_ld,
                          (uint32_t)g.sa_ld, (uint32_t)g.nkb);
        } else {
            return R4D_NO(RAD_E_UNSUPPORTED);
        }
    } else if (f.lrb >= 5) R4D_IQR_PF(32);
    else if (f.lrb >= 3) R4D_IQR_PF(8);
    else R4D_IQR_PF(0);
#undef R4D_IQR_PF
    const hipError_t le = hipGetLastError();
    if (rc != RAD_OK || le != hipSuccess) {
        static std::atomic<int> said{0};
        if (said.fetch_add(1) == 0)
            fprintf(stderr, "libr4d: gemm_iqr_tiled N=%lld K=%lld M=%lld: launch rc %d, %s\n", g.N, g.K, g.M, rc,
                    hipGetErrorString(le));
        return R4D_NO(RAD_E_DEVICE);
    }
    return RAD_OK;
}


/* The families a form's kernels are built in (one unit each): 0 the tables, grids and E4M3-scaled
 * trellises; the computed trellis under a row's f32 scale at 2^15-2^16 states (1: up to four bits,
 * 2: five and more) and at 2^20 (3, 4); under a bf16 scale a (row, 128) (5: 2^16 and 2^20 at four
 * bits, 6: 2^20 at five and more). */
template <class K, class S>
R4D_IQR_HD constexpr int iqr_family_rule(K kind, uint32_t bits, uint32_t lstates, S scale) {
    if (kind != kTrellisMad || (scale != kRowF32 && scale != kBf16)) return 0;
    if (scale == kBf16) return lstates == 20 && bits >= 5 ? 6 : 5;
    if (lstates == 20) return bits <= 4 ? 3 : 4;
    return bits <= 4 ? 1 : 2;
}
template <class F> constexpr int iqr_family() { return iqr_family_rule(F::KIND, F::B, F::L, F::SC); }
inline int iqr_family_of(uint32_t kw) {
    const Form f = form(kw);
    return iqr_family_rule(f.kind, f.bits, f.L, f.scale);
}
constexpr int kIqrNotMine = -0x5149;   /* a family unit's "not this family's form" (no RadStatus) */

/* This unit's share: a form of its family runs, any other is not this unit's to build. */
template <class F>
int m64_fam(const Operands& g, void* scratch, long long scratch_bytes, int split_n, RadStream s) {
    if constexpr (iqr_family<F>() == R4D_IQR_FAM) return m64_go<F>(g, scratch, scratch_bytes, split_n, s);
    else return kIqrNotMine;
}
template <class F>
int tiled_fam(const Operands& g, void* scratch, long long scratch_bytes, RadStream s) {
    if constexpr (iqr_family<F>() == R4D_IQR_FAM) return tiled_launch<F>(g, scratch, scratch_bytes, s);
    else return kIqrNotMine;
}

}  // namespace

#define R4D_IQR_CAT2(a, b) a##b
#define R4D_IQR_CAT(a, b) R4D_IQR_CAT2(a, b)
/* An f32 unit's entry points are r4d_iqr_m64_o32_f<fam> and r4d_iqr_tiled_o32_f<fam>. */
#if R4D_IQR_O32
#define R4D_IQR_M64_ENTRY R4D_IQR_CAT(r4d_iqr_m64_o32_f, R4D_IQR_FAM)
#define R4D_IQR_TILED_ENTRY R4D_IQR_CAT(r4d_iqr_tiled_o32_f, R4D_IQR_FAM)
#else
#define R4D_IQR_M64_ENTRY R4D_IQR_CAT(r4d_iqr_m64_f, R4D_IQR_FAM)
#define R4D_IQR_TILED_ENTRY R4D_IQR_CAT(r4d_iqr_tiled_f, R4D_IQR_FAM)
#endif

/* gemm_iqr_nt_m64 and gemm_iqr_tiled over this unit's family (their _f32 twins in an f32 unit);
 * r4d_gemm_iqr.hip's entry points pick the family from the weight's form word. */
int R4D_IQR_M64_ENTRY(const RadArgs* a, RadStream s) {
    Operands g;
    const int rc = operands(a, &g);
    if (rc != RAD_OK) return rc;
    if (g.M > 64) return R4D_NO(RAD_E_SHAPE);
    const uint32_t kw = kernel_word(g.word);
    const int sn = (int)r4d_geti_or(a, "split_n", 0);
#define R4D_IQR_GO(...)                                                                          \
    if (kw == R4D_IQR_T(__VA_ARGS__)::word())                                                    \
        return m64_fam<R4D_IQR_T(__VA_ARGS__)>(g, a->scratch, (long long)a->scratch_bytes, sn, s);
    R4D_IQR_FORMS(R4D_IQR_GO)
#undef R4D_IQR_GO
    return R4D_NO(RAD_E_UNSUPPORTED);
}

int R4D_IQR_TILED_ENTRY(const RadArgs* a, RadStream s) {
    Operands g;
    const int rc = operands(a, &g);
    if (rc != RAD_OK) return rc;
    if (g.N % kBlock) return R4D_NO(RAD_E_SHAPE);
    const uint32_t kw = kernel_word(g.word);
#define R4D_IQR_GO(...)                                                                          \
    if (kw == R4D_IQR_T(__VA_ARGS__)::word())                                                    \
        return tiled_fam<R4D_IQR_T(__VA_ARGS__)>(g, a->scratch, (long long)a->scratch_bytes, s);
    R4D_IQR_FORMS(R4D_IQR_GO)
#undef R4D_IQR_GO
    return R4D_NO(RAD_E_UNSUPPORTED);
}
