/* Ported from libhalo/halo_gemm_iqr.hip (the GEMM rows; the gated fold is ticket 20e), verbatim but for the halo_ -> r3dh_ rename. */
/* Derived from libr4d/r4d_gemm_iqr.hip by the libhalo rename transform (2026-11-17), then ported
 * to gfx1151; see libhalo/README.md. */
// r3dh_gemm_iqr.hip -- gemm_nt_q over IQR weights (r3dh_iqr.h), decoded from their codes where they
// are read; memory holds a B-bit weight in B bits. Two rows, as libr4d's:
//
//   gemm_iqr_nt_m64   M <= 64 (decode and speculative verify)
//   gemm_iqr_tiled    any M (prefill)
//
// Both run one launcher. At one token (two for 2- and 3-bit codes) a GEMV, libr4d's unchanged: a
// block a 16-row tile, its waves across K, each lane's decoded values one sudot4 against the
// activation -- no matrix instruction, so it ports as it is. Above, the 16-token tile, libr4d's
// iqr_m16_kernel moved to gfx11's fragments (r3dh_wmma.h): each 128-K unit is decoded once, written
// row by row into the wave's LDS tile and read back as eight A fragments (a lane's sixteen
// consecutive k of row lane & 15, one 16-byte read); the activation's B fragment is a lane's token's
// sixteen consecutive bytes, read from global memory where the M x K activation sits in L2; and
// accumulator slot t is weight row 2t + (lane >> 4) of token lane & 15. A block serves up to four
// token tiles (64 tokens) against its decoded unit, and grid.y takes further groups of 64 tokens,
// so the prefill row is the same kernel over more groups: each group decodes the weight again,
// which at a 2048-token chunk is 32 decodes a unit -- the cost libr4d's int8 prefill tile avoids
// by decoding into a scratch plane once. Not ported (yet): that tile, the 16 < M <= 64 narrow tile
// and the gated fold; libhalo's minimal IQR-V4 port serves the computed trellis under one f32 scale
// a row (r3dh_iqr.h's R3DH_IQR_FORMS), the trunk form of IQR-V4.
//
// One schedule was measured and dropped here: 51a's single-buffer unit pipeline (one LDS tile a
// wave, the next unit decoded while this unit's WMMAs run) won 6-13 % on the direct bench at
// M = 2..16 but cost ~1.0 ms/step on every e2e category, so it is not in this tree
// (reports/51a-iqr-tile-single-buffer.md). Its narrow-shape rows are no evidence either way:
// 5120x1024 at M = 1 is the GEMV arm (gemv_max<F>() is 1 for these forms), not this kernel, and
// at KW = 8 the M = 2 and M = 8 tile lines were 7 % and 6 % faster.
//
// Every product is the one libr4d's tiles compute from the same int8 values (the unit's int32 sums
// biased so one fma folds them, flushed every kRbFlush units, the waves' partials summed through LDS
// in ascending order): the output is the product within f32 rounding.

#include "r3dh_args.h"
#include "r3dh_chain.h"
#include "r3dh_common.h"
#include "r3dh_emit.h"
#include "r3dh_fp8_wmma.h"
#include "r3dh_iqr.h"
#include "r3dh_iqr_dec.h"
#include "r3dh_fwht.h"
#include "r3dh_q8.h"

#include <hip/hip_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
extern "C" int r3dh_rad_gated_had_quant_i8g(const RadArgs*, RadStream);   /* r3dh_gated_quant.hip */

namespace {

using namespace r3dh_fp8;
using namespace r3dh_iqr;
using namespace r3dh_iqr_dev;

typedef int v4i_t __attribute__((ext_vector_type(4)));
typedef int v8i_t __attribute__((ext_vector_type(8)));
typedef float v8f_t __attribute__((ext_vector_type(8)));

constexpr uint32_t kWave = 32, kBlock = 128, kFK = 256;
/* The biased fold under one scale a row (libr4d's r4d_gemm_8a8_prefill.h): a unit's int32 sums
 * start at 0x4B400000, so a slot read as an f32 is 12582912 plus its sum and one fma folds it;
 * 12582912 times the folded factors leaves every kRbFlush units and at the store. */
constexpr int kRbBias = 0x4B400000;
constexpr float kRbBiasF = 12582912.0f;
constexpr uint32_t kRbFlush = 8;

__device__ __forceinline__ float pick(bool c, float x, float y) { return c ? x : y; }
/* Sixteen values a lane, each summed over the wave (libr4d's red16): lane l ends with the wave's
 * sum of value red16_row(l). */
__device__ __forceinline__ float red16(float (&a)[16], uint32_t lane) {
    const bool l1 = lane & 1u, l2 = lane & 2u, l4 = lane & 4u, l8 = lane & 8u;
    float b[8], c[4], d[2];
#pragma unroll
    for (uint32_t q = 0; q < 16; ++q) a[q] = r3dh_dpp_xor_add<0x161>(a[q]);
#pragma unroll
    for (uint32_t j = 0; j < 8; ++j) b[j] = r3dh_dpp_xor_add<0x162>(pick(l1, a[8 + j], a[j]));
#pragma unroll
    for (uint32_t j = 0; j < 4; ++j) c[j] = r3dh_dpp_xor_add<0x164>(pick(l2, b[4 + j], b[j]));
#pragma unroll
    for (uint32_t j = 0; j < 2; ++j) d[j] = r3dh_dpp_xor_add<0x168>(pick(l4, c[2 + j], c[j]));
    const float v = pick(l8, d[1], d[0]);
    return v + __shfl_xor(v, 16, 32);
}
__device__ __forceinline__ uint32_t red16_row(uint32_t lane) {
    return (lane & 1u) << 3 | (lane & 2u) << 1 | (lane & 4u) >> 1 | (lane & 8u) >> 3;
}

/* R3D_T117: `s_setprio` takes an immediate, never an SGPR (r3d_attn_paged_h128.hip:87), so each
 * call is a literal: 1 = this wave is served first by the SPI, 0 = the default. One SALU inst. */
__device__ __forceinline__ void prio_hi() { __builtin_amdgcn_s_setprio(1); }
__device__ __forceinline__ void prio_lo() { __builtin_amdgcn_s_setprio(0); }

/* ---- the gated fold (gemm_nt_q_gated at i8a8h; libr4d's, r4d_gemm_iqr.hip)
 *
 * gate_up's GEMM with gated_had_quant_i8g's pass in its epilogue. A block computes one 16-column
 * tile of the gated output: the gate rows' tile and the up rows' tile, each with the waves and K
 * order of the plain kernel at the full weight's N, so their bf16 values are the plain kernel's.
 * It writes silu(gate) * up, rounded as gated_quant_fp8_kernel rounds it, into the op's scratch
 * (and `out_bf16`), and the last of a 128-column group's eight blocks to arrive rotates and
 * quantises the group, a wave a token, as that kernel does: so the codes and scales are the
 * pair's bytes. */
struct GatedOut {
    uint16_t* H;            /* [M][n] the bf16 product, scratch */
    int8_t* Q;              /* [M][q_ld] int8 codes */
    float* S;               /* [M][s_ld] a scale per (token, 128 columns) */
    uint16_t* Yb;           /* [M][y_ld] the unrotated bf16 product, or null */
    unsigned int* cnt;      /* an arrival counter per 128-column group, from iqr_gated_ctr */
    uint32_t n, q_ld, s_ld, y_ld;
    uint32_t teal = 0;      /* R3D_T123: the plain tile kernel's code cut (never set with a gated fold) */
    uint32_t pad_ = 0;      /* explicit: the launch arguments are compared byte for byte by the tape */
    float* SK = nullptr;    /* R3D_T114: the striped GEMV's K-part partials (never set with a gated fold) */
};

/* r3dh_gated_quant.hip's wave_max, verbatim: the unfused kernel's reduction. */
__device__ __forceinline__ float gated_wave_max(float v) {
    v = fmaxf(v, r3dh_xor_lane<16>(v));
    v = fmaxf(v, r3dh_xor_lane<8>(v));
    v = fmaxf(v, r3dh_xor_lane<4>(v));
    v = fmaxf(v, r3dh_xor_lane<2>(v));
    v = fmaxf(v, r3dh_xor_lane<1>(v));
    return v;
}

/* Token m's gated value at column `col` from the gate and up rows' f32 sums (row scale applied). */
__device__ __forceinline__ void gated_put(const GatedOut& go, uint32_t m, uint32_t col, float vg,
                                          float vu) {
    const float gv = bf16_to_f32(f32_to_bf16(vg));
    const float a = gv / (1.0f + expf(-gv));
    const uint16_t h = f32_to_bf16(a * bf16_to_f32(f32_to_bf16(vu)));
    go.H[(size_t)m * go.n + col] = h;
    if (go.Yb) go.Yb[(size_t)m * go.y_ld + col] = h;
}

/* After every thread's gated_put: the group's last arriver quantises it, NW waves. No block returns
 * early: a chained kernel's every block must reach r3dh_chain_done (r3dh_chain.h). M <= 16, so
 * the token loop is unrolled to a fixed pass count: the DPP exchanges (fwht, wave_max) must not
 * sit in a loop body (miscompiles on gfx1102). */
template <uint32_t NW>
__device__ __forceinline__ void gated_tail(const GatedOut& go, uint32_t M) {
    __shared__ unsigned int s_last;
    const uint32_t tid = threadIdx.x, lane = tid & (kWave - 1), wave = tid / kWave;
    const uint32_t g = blockIdx.x / 8u;
    __threadfence();
    __syncthreads();
    if (tid == 0)
        s_last = __hip_atomic_fetch_add(&go.cnt[g], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
    __syncthreads();
    if (s_last == 7u) {
    if (tid == 0) __hip_atomic_store(&go.cnt[g], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    __threadfence();
#pragma unroll
    for (uint32_t pass = 0; pass < (16u + NW - 1u) / NW; ++pass) {
        const uint32_t m = wave + pass * NW;
        if (m < M) {
            const uint32_t c0 = g * 128u + lane * 4u;
            float v[4];
#pragma unroll
            for (uint32_t j = 0; j < 4; ++j) v[j] = bf16_to_f32(go.H[(size_t)m * go.n + c0 + j]);
            r3dh_fwht_wave<(int)kBlock>(v, (int)lane);
            const float mx = gated_wave_max(fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))));
            const float sc = mx > 0.0f ? mx * (1.0f / q8_top<true>()) : 1.0f;
            if (lane == 0) go.S[(size_t)m * go.s_ld + g] = sc;
            *(uint32_t*)(go.Q + (size_t)m * go.q_ld + c0) = q8_pack4<true>(v[0], v[1], v[2], v[3], 1.0f / sc);
        }
    }    }
}
/* 114: the striped (stream-K) M=1 form. R3D_T114 = the number of K parts: 0 (unset) = the old launch, 2 or 3 =
 * that many blocks a row tile. Read once, as R3DH_VOCAB_GEMV is (r3dh_logits_vocab.hip:584). Whether it pays on a
 * shape is what the ticket measures; a default-on rule is a later ticket's, from these numbers. */
static int iqr_parts_switch() {
    static const int v = [] { const char* p = std::getenv("R3D_T114"); return p ? std::atoi(p) : 0; }();
    return (v == 2 || v == 3) ? v : 0;
}
/* The parts pool: file scope, grown only, so a call never syncs the stream (r3d_gemm_w4a16_nt_m64.hip:443-450). */
static float* s_iqr_parts = nullptr;
static size_t s_iqr_parts_sz = 0;

/* ---- the GEMV: one token, or two at 2 and 3 bits (libr4d's iqr_gemv_kernel, its computed
 * trellis under one f32 scale a row: each value's masked hash dotted with its column's activation
 * byte in every byte lane sums the value's bytes and multiplies in one instruction). */
/* The GEMV's register budget (the `vgpr` tune axis): amdgpu_num_vgpr takes a literal, so the
 * budget travels as a waves-per-EU minimum (the attribute accepts a template-dependent value).
 * gfx11 has 1536 VGPRs a SIMD at granule 8: 12 waves is <= 128 VGPR, 8 waves <= 192. The default
 * is a one-wave floor, i.e. unconstrained: it reproduces the pre-axis object exactly (a floor of
 * 8 waves, the 192-VGPR budget, moves the down-proj GEMV from 115 to 120 VGPR and reschedules
 * it, measured on gfx1100 -- the allocator reads the floor as a target, not just a cap). */
#define R3DH_IQR_DEF_WAVES 1

template <class F, uint32_t MT, uint32_t KW, uint32_t VG, bool GATED, class CH, uint32_t PART = 1u>
__global__ __launch_bounds__((GATED ? 2u : 1u) * KW * kWave) __attribute__((amdgpu_waves_per_eu(VG == 128u ? 12 : (VG == 192u ? 8 : R3DH_IQR_DEF_WAVES))))
void iqr_gemv_kernel(Ctx c0, const int8_t* __restrict__ X, const float* __restrict__ XS,
                     uint16_t* __restrict__ Y, uint32_t N, uint32_t x_ld, uint32_t xs_ld, GatedOut go) {
    using D = Dec<F, true>;
    static_assert(D::MAD && F::LRB == 0 && (F::SC == kRowF32 || (F::SC == kBf16 && MT == 1)),
                  "the computed trellis under a scale a row, or a bf16 scale a (row, 128) at one token");
    static_assert(PART == 1u || (MT == 1u && !GATED), "the striped form is the one-token, ungated form");
    constexpr bool ROWF = F::SC == kRowF32;
    constexpr uint32_t NW = (GATED ? 2u : 1u) * KW;
    __shared__ float s_red[NW][16 * MT];
    const uint32_t tid = threadIdx.x, lane = tid & (kWave - 1);
    const uint32_t wave = __builtin_amdgcn_readfirstlane(tid / kWave);
    const Ctx c = c0;
    /* Gated, waves KW and up take the up rows' tile, n rows below the gate rows'. */
    const uint32_t half = GATED ? wave / KW : 0u, wv = GATED ? wave % KW : wave;
    const uint32_t rt = blockIdx.x + half * (N / 32u);
    const uint32_t part = PART == 1u ? 0u : blockIdx.y;
    const uint32_t k0 = part * KW, kstep = KW * PART;

    float acc[16][MT];
#pragma unroll
    for (uint32_t q = 0; q < 16; ++q)
#pragma unroll
        for (uint32_t m = 0; m < MT; ++m) acc[q][m] = 0.0f;
    float fsum[MT];
#pragma unroll
    for (uint32_t m = 0; m < MT; ++m) fsum[m] = 0.0f;
    uint32_t nflush = 0;

    /* The weights are read-only: no predecessor writes them, so their first fetches go up before
     * the chain wait. X and XS are the predecessor's, so they are read after it. */
    if (c.prio) prio_hi();
    typename D::Raw cur = D::fetch(c, rt, k0 + wv, lane, k0 + wv < c.nkb, nullptr, c.nt);
    typename D::Raw nxt = D::fetch(c, rt, k0 + wv + kstep, lane, k0 + wv + kstep < c.nkb, nullptr, c.nt);
    if (c.prio) prio_lo();
    if (CH::on) r3dh_chain_wait();      /* weights are in flight; X and XS are read after it */
    for (uint32_t kb = k0 + wv; kb < c.nkb; kb += kstep) {
        if (c.prio) prio_hi();
        if (kb != k0 + wv && kb + kstep < c.nkb) nxt = D::fetch(c, rt, kb + kstep, lane, true, nullptr, c.nt);
        uint32_t xv[MT];
        float as[MT];
#pragma unroll
        for (uint32_t m = 0; m < MT; ++m) {
            xv[m] = *(const uint32_t*)(X + (size_t)m * x_ld + kb * kBlock + 4u * lane);
            as[m] = XS[(size_t)m * xs_ld + kb];
        }
        if (c.prio) prio_lo();
        uint32_t h[16][4];
        D::hashes(cur, c, h);
        if constexpr (!ROWF) {
            /* A bf16 scale a (row, 128) (libr4d's UNS one-token form): each row's sum folded with
             * its own scale, the activation's bias sum taken off in the dot. */
            uint32_t xs[4];
#pragma unroll
            for (uint32_t e = 0; e < 4; ++e) xs[e] = __builtin_amdgcn_perm(0u, xv[0], e * 0x01010101u);
            const int xsum = __builtin_amdgcn_sudot4(true, (int)xv[0], false, 0x7E7E7E7E, 0, false);
            const uint16_t* sp = (const uint16_t*)c.S + ((size_t)rt * c.nkb + kb) * 16u;
#pragma unroll
            for (uint32_t q = 0; q < 16; ++q) {
                const float wsq = bscale(sp[q]);
                int d = -xsum;
#pragma unroll
                for (uint32_t e = 0; e < 4; ++e)
                    d = __builtin_amdgcn_sudot4(false, (int)h[q][e], true, (int)xs[e], d, false);
                acc[q][0] = fmaf((float)d, wsq * as[0], acc[q][0]);
            }
            cur = nxt;
            continue;
        }
        const float fs = fold_f32<F>(c, 0u, kb);
#pragma unroll
        for (uint32_t m = 0; m < MT; ++m) {
            uint32_t xs[4];
#pragma unroll
            for (uint32_t e = 0; e < 4; ++e) xs[e] = __builtin_amdgcn_perm(0u, xv[m], e * 0x01010101u);
            const float s = fs * as[m];
            fsum[m] += s;
            const int b0 = kRbBias - __builtin_amdgcn_sudot4(true, (int)xv[m], false, 0x7E7E7E7E, 0, false);
#pragma unroll
            for (uint32_t q = 0; q < 16; ++q) {
                int d = b0;
#pragma unroll
                for (uint32_t e = 0; e < 4; ++e)
                    d = __builtin_amdgcn_sudot4(false, (int)h[q][e], true, (int)xs[e], d, false);
                acc[q][m] = fmaf(__int_as_float(d), s, acc[q][m]);
            }
        }
        if (++nflush == kRbFlush) {
#pragma unroll
            for (uint32_t m = 0; m < MT; ++m) {
#pragma unroll
                for (uint32_t q = 0; q < 16; ++q) acc[q][m] = fmaf(-kRbBiasF, fsum[m], acc[q][m]);
                fsum[m] = 0.0f;
            }
            nflush = 0;
        }
        cur = nxt;
    }
    float rv[MT];
#pragma unroll
    for (uint32_t m = 0; m < MT; ++m) {
        float a16[16];
#pragma unroll
        for (uint32_t q = 0; q < 16; ++q) a16[q] = fmaf(-kRbBiasF, fsum[m], acc[q][m]);
        rv[m] = red16(a16, lane);
    }
    if (lane < 16u) {
#pragma unroll
        for (uint32_t m = 0; m < MT; ++m) s_red[wave][lane * MT + m] = rv[m];
    }
    __syncthreads();
    if constexpr (GATED) {
        if (tid < 16u * MT) {
            const uint32_t q = red16_row(tid / MT), m = tid % MT;
            float vg = 0.0f, vu = 0.0f;
#pragma unroll
            for (uint32_t w = 0; w < KW; ++w) vg += s_red[w][tid];
#pragma unroll
            for (uint32_t w = 0; w < KW; ++w) vu += s_red[KW + w][tid];
            vg *= row_scale<F>(c, blockIdx.x * 16u + q);
            vu *= row_scale<F>(c, (blockIdx.x + N / 32u) * 16u + q);
            gated_put(go, m, blockIdx.x * 16u + q, vg, vu);
        }
        gated_tail<NW>(go, MT);
    } else if (tid < 16u * MT) {
        const uint32_t q = red16_row(tid / MT), m = tid % MT;
        float v = 0.0f;
#pragma unroll
        for (uint32_t w = 0; w < KW; ++w) v += s_red[w][tid];
        v *= row_scale<F>(c, rt * 16u + q);
        if constexpr (PART == 1u) Y[(size_t)m * N + rt * 16u + q] = f32_to_bf16(v);
        else go.SK[(size_t)(rt * PART + part) * 16u + q] = v;   /* pre-narrow: the merge sums then narrows */
    }
    if (CH::on) r3dh_chain_done();
}

/* 114: the striped M=1 GEMV's parts, summed in fixed part order (0 first) and narrowed once. One thread an output;
 * a block never returns early, so the chained form's done() stays one a block. */
template <class CH>
__global__ void iqr_gemv_merge_kernel(const float* __restrict__ SK, uint16_t* __restrict__ Y,
                                      uint32_t N, uint32_t parts) {
    if (CH::on) r3dh_chain_wait();
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        const uint32_t rt = idx >> 4u, q = idx & 15u;
        float v = 0.0f;
        for (uint32_t p = 0; p < parts; ++p) v += SK[(size_t)(rt * parts + p) * 16u + q];
        Y[idx] = f32_to_bf16(v);
    }
    if (CH::on) r3dh_chain_done();
}

/* R3D_T103: the same one-token GEMV over a PAIR of consecutive 16-row tiles (block b owns tiles 2b and 2b+1), so the second
 * tile's trellis continuation is the dword of the first tile's lane segment this wave already loaded (r3dh_iqr_dec.h:279-291)
 * instead of four strided global loads: 4 continuation loads per pair, not 8. Bits are the GEMV's own: tile 2b+1's rp is 2b for
 * every run (run_tiles = 2^lrun/16 >= 16 is even, so an odd tile never opens a run), and prev->d[pdw(e)] is exactly the dword
 * the load returns. Same units, same order: the output is bit-identical. */
template <class F, uint32_t MT, uint32_t KW, class CH>
__global__ __launch_bounds__(KW * kWave) __attribute__((amdgpu_waves_per_eu(R3DH_IQR_DEF_WAVES)))
void iqr_walk_kernel(Ctx c0, const int8_t* __restrict__ X, const float* __restrict__ XS,
                     uint16_t* __restrict__ Y, uint32_t N, uint32_t x_ld, uint32_t xs_ld) {
    using D = Dec<F, true>;
    static_assert(D::MAD && F::LRB == 0 && F::SC == kRowF32 && MT == 1u,
                  "the walk is the one-token computed trellis under one f32 scale a row");
    __shared__ float s_red[2][KW][16 * MT];
    const uint32_t tid = threadIdx.x, lane = tid & (kWave - 1);
    const uint32_t wave = __builtin_amdgcn_readfirstlane(tid / kWave);
    const Ctx c = c0;
    const uint32_t rt = blockIdx.x * 2u;      /* the pair's first tile */

    float acc[2][16][MT];
#pragma unroll
    for (uint32_t j = 0; j < 2; ++j)
#pragma unroll
        for (uint32_t q = 0; q < 16; ++q)
#pragma unroll
            for (uint32_t m = 0; m < MT; ++m) acc[j][q][m] = 0.0f;
    float fsum[2][MT];
#pragma unroll
    for (uint32_t j = 0; j < 2; ++j)
#pragma unroll
        for (uint32_t m = 0; m < MT; ++m) fsum[j][m] = 0.0f;
    uint32_t nflush = 0;

    typename D::Raw a = D::fetch(c, rt, wave, lane, wave < c.nkb);
    typename D::Raw b = D::fetch(c, rt + 1u, wave, lane, wave < c.nkb, &a);
    if (CH::on) r3dh_chain_wait();
    for (uint32_t kb = wave; kb < c.nkb; kb += KW) {
        uint32_t xv[MT];
        float as[MT];
#pragma unroll
        for (uint32_t m = 0; m < MT; ++m) {
            xv[m] = *(const uint32_t*)(X + (size_t)m * x_ld + kb * kBlock + 4u * lane);
            as[m] = XS[(size_t)m * xs_ld + kb];
        }
        const float fs = fold_f32<F>(c, 0u, kb);
        uint32_t h[16][4];
#pragma unroll
        for (uint32_t j = 0; j < 2; ++j) {
            const typename D::Raw& cur = (j == 0u) ? a : b;
            D::hashes(cur, c, h);
#pragma unroll
            for (uint32_t m = 0; m < MT; ++m) {
                uint32_t xs[4];
#pragma unroll
                for (uint32_t e = 0; e < 4; ++e)
                    xs[e] = __builtin_amdgcn_perm(0u, xv[m], e * 0x01010101u);
                const float s = fs * as[m];
                fsum[j][m] += s;
                const int b0 = kRbBias - __builtin_amdgcn_sudot4(true, (int)xv[m], false, 0x7E7E7E7E, 0, false);
#pragma unroll
                for (uint32_t q = 0; q < 16; ++q) {
                    int d = b0;
#pragma unroll
                    for (uint32_t e = 0; e < 4; ++e)
                        d = __builtin_amdgcn_sudot4(false, (int)h[q][e], true, (int)xs[e], d, false);
                    acc[j][q][m] = fmaf(__int_as_float(d), s, acc[j][q][m]);
                }
            }
        }
        if (++nflush == kRbFlush) {
#pragma unroll
            for (uint32_t j = 0; j < 2; ++j)
#pragma unroll
                for (uint32_t m = 0; m < MT; ++m) {
#pragma unroll
                    for (uint32_t q = 0; q < 16; ++q)
                        acc[j][q][m] = fmaf(-kRbBiasF, fsum[j][m], acc[j][q][m]);
                    fsum[j][m] = 0.0f;
                }
            nflush = 0;
        }
        if (kb + KW < c.nkb) {
            typename D::Raw an = D::fetch(c, rt, kb + KW, lane, true);
            b = D::fetch(c, rt + 1u, kb + KW, lane, true, &an);
            a = an;
        }
    }
    float rv[2][MT];
#pragma unroll
    for (uint32_t j = 0; j < 2; ++j)
#pragma unroll
        for (uint32_t m = 0; m < MT; ++m) {
            float a16[16];
#pragma unroll
            for (uint32_t q = 0; q < 16; ++q) a16[q] = fmaf(-kRbBiasF, fsum[j][m], acc[j][q][m]);
            rv[j][m] = red16(a16, lane);
        }
    if (lane < 16u) {
#pragma unroll
        for (uint32_t j = 0; j < 2; ++j)
#pragma unroll
            for (uint32_t m = 0; m < MT; ++m) s_red[j][wave][lane * MT + m] = rv[j][m];
    }
    __syncthreads();
    if (tid < 32u * MT) {
        const uint32_t j = tid / (16u * MT), t = tid % (16u * MT);
        const uint32_t q = red16_row(t / MT), m = t % MT;
        float v = 0.0f;
#pragma unroll
        for (uint32_t w = 0; w < KW; ++w) v += s_red[j][w][t];
        v *= row_scale<F>(c, (rt + j) * 16u + q);
        Y[(size_t)m * N + (rt + j) * 16u + q] = f32_to_bf16(v);
    }
    if (CH::on) r3dh_chain_done();
}

/* ---- the token tiles: a block a 16-row weight tile and up to four 16-token tiles (grid.y the
 * groups of 64 tokens), its KW waves across K. */
template <class F, uint32_t KW, uint32_t NT, bool GATED, class CH, bool TL = false>
__global__ __launch_bounds__((GATED ? 2u : 1u) * KW * kWave)
void iqr_tile_kernel(Ctx c0, const int8_t* __restrict__ X, const float* __restrict__ XS,
                     uint16_t* __restrict__ Y, uint32_t N, uint32_t M, uint32_t x_ld,
                     uint32_t xs_ld, GatedOut go) {
    static_assert(!GATED || NT == 1u, "the gated form serves one token tile");
    constexpr uint32_t NW = (GATED ? 2u : 1u) * KW;
    if (CH::on) r3dh_chain_wait();
    using D = Dec<F>;
    static_assert(D::MAD && F::LRB == 0 && (F::SC == kRowF32 || F::SC == kBf16),
                  "the computed trellis under a scale a row or a bf16 scale a (row, 128)");
    /* Under one f32 scale a row a unit's sums start biased and one fma folds them (BIAS); a bf16
     * scale a (row, 128) folds each converted sum with its row's scale. */
    constexpr bool BIAS = F::SC == kRowF32;
    __shared__ __attribute__((aligned(16))) uint8_t s_tr[NW * kTrBytes];
    __shared__ float s_red[NW][NT][8u * kWave];
    const uint32_t tid = threadIdx.x, lane = tid & (kWave - 1);
    const uint32_t wave0 = __builtin_amdgcn_readfirstlane(tid / kWave);
    Ctx c = c0;
    /* The GEMV-only switches are constants here (the tile's fetch is a plain load); a runtime
     * branch on them in this loop cost the plain tile 8-12 %. */
    c.saddr = false; c.prio = false; c.nt = false; c.self_cont = 0u;
    uint8_t* const tr = s_tr + wave0 * kTrBytes;
    /* Gated, waves KW and up take the up rows' tile, n rows below the gate rows'. */
    const uint32_t half = GATED ? wave0 / KW : 0u, wave = GATED ? wave0 % KW : wave0;
    const uint32_t rt = blockIdx.x + half * (N / 32u), row0 = rt * 16u;
    const uint32_t m0 = blockIdx.y * 16u * NT;
    const uint32_t mg = M - m0 < 16u * NT ? M - m0 : 16u * NT;
    /* Token tile j is the group's tokens 16 j .. 16 j + 15; a column past the group reads its last
     * token, and its outputs are not stored. */
    uint32_t tok[NT];
    const int8_t* xrow[NT];
#pragma unroll
    for (uint32_t j = 0; j < NT; ++j) {
        const uint32_t tj = j * 16u + (lane & 15u);
        tok[j] = m0 + (tj < mg ? tj : mg - 1u);
        xrow[j] = X + (size_t)tok[j] * x_ld;
    }
    v8f_t out[NT];
    float corr[NT];
#pragma unroll
    for (uint32_t j = 0; j < NT; ++j) {
        out[j] = v8f_t(0.0f);
        corr[j] = 0.0f;
    }
    uint32_t nflush = 0;
    typename D::Raw cur = D::fetch(c, rt, wave, lane, wave < c.nkb), nxt;
    for (uint32_t kb = wave; kb < c.nkb; kb += KW) {
        if (kb + KW < c.nkb) nxt = D::fetch(c, rt, kb + KW, lane, true);
        uint32_t w[16];
        D::rows(cur, c, 1.0f, w);
        /* the unit through the wave's LDS tile: row q's four bytes of each lane, then each lane's
         * row (lane & 15) sixteen bytes a k step */
#pragma unroll
        for (uint32_t q = 0; q < 16; ++q) *(uint32_t*)(tr + q * kTrPitch + 4u * lane) = w[q];
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront", "local");
        __builtin_amdgcn_wave_barrier();
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront", "local");
        v4i_t a[8];
#pragma unroll
        for (uint32_t ks = 0; ks < 8; ++ks)
            a[ks] = *(const v4i_t*)(tr + (lane & 15u) * kTrPitch + ks * 16u);
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront", "local");
        __builtin_amdgcn_wave_barrier();
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront", "local");
        const float sbw = BIAS ? fold_f32<F>(c, row0, kb) : 0.0f;
        float wsr[8];   /* !BIAS: the lane's eight rows' (row, block) scales */
        if constexpr (!BIAS) {
#pragma unroll
            for (uint32_t t = 0; t < 8; ++t) wsr[t] = fold_f32<F>(c, row0 + 2u * t + (lane >> 4), kb);
        }
#pragma unroll
        for (uint32_t j = 0; j < NT; ++j) {
            if (j * 16u < mg) {
                v8i_t raw = v8i_t(BIAS ? kRbBias : 0);
                if constexpr (TL) {   /* issue 123: TEAL gate, its own instantiation so the plain tile's loop carries no branch */
#pragma unroll
                    for (uint32_t ks = 0; ks < 8; ++ks) {
                        union { v4i_t v; signed char b8[16]; } bf;
                        bf.v = *(const v4i_t*)(xrow[j] + kb * kBlock + ks * 16u);
#pragma unroll
                        for (int e = 0; e < 16; ++e) {
                            const int m = bf.b8[e] < 0 ? -bf.b8[e] : bf.b8[e];
                            if (m < (int)go.teal) bf.b8[e] = 0;
                        }
                        raw = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a[ks], true, bf.v, raw, false);
                    }
                } else {
#pragma unroll
                    for (uint32_t ks = 0; ks < 8; ++ks) {
                        const v4i_t b = *(const v4i_t*)(xrow[j] + kb * kBlock + ks * 16u);
                        raw = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a[ks], true, b, raw, false);
                    }
                }
                const float as = XS[(size_t)tok[j] * xs_ld + kb];
                if constexpr (BIAS) {
                    const float sb = sbw * as;
                    corr[j] += sb;
#pragma unroll
                    for (uint32_t t = 0; t < 8; ++t)
                        out[j][t] = __builtin_fmaf(__int_as_float(raw[t]), sb, out[j][t]);
                } else {
#pragma unroll
                    for (uint32_t t = 0; t < 8; ++t)
                        out[j][t] = __builtin_fmaf((float)raw[t], wsr[t] * as, out[j][t]);
                }
            }
        }
        if (BIAS && ++nflush == kRbFlush) {
#pragma unroll
            for (uint32_t j = 0; j < NT; ++j) {
#pragma unroll
                for (uint32_t t = 0; t < 8; ++t) out[j][t] = __builtin_fmaf(-kRbBiasF, corr[j], out[j][t]);
                corr[j] = 0.0f;
            }
            nflush = 0;
        }
        cur = nxt;
    }
#pragma unroll
    for (uint32_t j = 0; j < NT; ++j)
#pragma unroll
        for (uint32_t t = 0; t < 8; ++t)
            s_red[wave0][j][t * kWave + lane] = __builtin_fmaf(-kRbBiasF, corr[j], out[j][t]);
    __syncthreads();
    if constexpr (GATED) {
        if (wave0 == 0) {
            const uint32_t h = lane >> 4, tj = lane & 15u;
            const uint32_t row0u = (blockIdx.x + N / 32u) * 16u, row0g = blockIdx.x * 16u;
            if (tj < M) {
#pragma unroll
                for (uint32_t t = 0; t < 8; ++t) {
                    float ag = 0.0f, au = 0.0f;
#pragma unroll
                    for (uint32_t w = 0; w < KW; ++w) ag += s_red[w][0][t * kWave + lane];
#pragma unroll
                    for (uint32_t w = 0; w < KW; ++w) au += s_red[KW + w][0][t * kWave + lane];
                    ag *= row_scale<F>(c, row0g + 2u * t + h);
                    au *= row_scale<F>(c, row0u + 2u * t + h);
                    gated_put(go, tj, row0g + 2u * t + h, ag, au);
                }
            }
        }
        gated_tail<NW>(go, M);
    } else if (wave == 0) {
        const uint32_t h = lane >> 4;
        float rs[8];
#pragma unroll
        for (uint32_t t = 0; t < 8; ++t) rs[t] = row_scale<F>(c, row0 + 2u * t + h);
#pragma unroll
        for (uint32_t j = 0; j < NT; ++j) {
            const uint32_t tj = j * 16u + (lane & 15u);
            if (tj >= mg) continue;
            uint16_t* yr = Y + (size_t)(m0 + tj) * N + row0;
#pragma unroll
            for (uint32_t t = 0; t < 8; ++t) {
                float a = 0.0f;
#pragma unroll
                for (uint32_t w = 0; w < KW; ++w) a += s_red[w][j][t * kWave + lane];
                yr[2u * t + h] = f32_to_bf16(a * rs[t]);
            }
        }
    }
    if (CH::on) r3dh_chain_done();
}

/* ---- 139a: the narrow band (16 < M <= 64), split over K. The tile kernel above makes every wave
 * read its own B fragments from global memory (L2): at 64 tokens that is 8 KiB of activation a
 * 1 KiB weight unit, which caps it near 56 TOPS. Here a block is MW waves, each one 16-row weight
 * tile over the block's whole K slice; the NT token tiles of the activation are staged once a
 * 128-K unit into LDS (double buffered, one barrier a unit) and every wave reads its fragments
 * from there. Blocks over z take K slices of whole 128-K units; each writes its f32 partial
 * (before the row scale) to the scratch, and nar_reduce sums the slices in ascending z, scales and
 * rounds. gated by R3D_T139A / R3D_T139a, default off. */
constexpr uint32_t kNarPitch = 144;   /* LDS bytes a token row: 128 + 16, 16-byte aligned, conflict free */
bool t139a_on() {
    static const bool on = [] {
        const char* e = std::getenv("R3D_T139A");
        if (!e || !*e) e = std::getenv("R3D_T139a");
        return e && *e && *e != '0';
    }();
    return on;
}
static int nar_env(const char* k, int d) { const char* e = std::getenv(k); return e && *e ? std::atoi(e) : d; }
constexpr uint32_t kNarMaxSplit = 8, kNarMinUnits = 8;
inline uint32_t nar_mw() { return (uint32_t)nar_env("R3D_T139_MW", 4); }
/* Slices a block count short of the card's waves: blocks = N / (16 MW), want ~ 3 blocks a CU. The
 * split has to stay under the partials' round trip, so it is zero once the weight alone fills it. */
inline uint32_t nar_split(uint32_t N, uint32_t K, uint32_t* per) {
    const uint32_t nkb = K / kBlock, blocks = N / (16u * nar_mw());
    const uint32_t want = (uint32_t)nar_env("R3D_T139_WANT", 288);
    uint32_t s = nar_env("R3D_T139_KS", 0) ? (uint32_t)nar_env("R3D_T139_KS", 0) : (blocks >= want ? 1u : (want + blocks - 1u) / blocks);
    s = std::min(s, std::min(kNarMaxSplit, std::max(1u, nkb / kNarMinUnits)));
    *per = (nkb + s - 1u) / s;
    return (nkb + *per - 1u) / *per;
}

template <class F, uint32_t MW, uint32_t NT, class CH>
__global__ __launch_bounds__(MW * kWave)
void iqr_nar_kernel(Ctx c0, const int8_t* __restrict__ X, const float* __restrict__ XS,
                    uint16_t* __restrict__ Y, float* __restrict__ P, uint32_t N, uint32_t M,
                    uint32_t x_ld, uint32_t xs_ld, uint32_t per) {
    if (CH::on) r3dh_chain_wait();
    using D = Dec<F>;
    static_assert(D::MAD && F::LRB == 0 && (F::SC == kRowF32 || F::SC == kBf16), "as iqr_tile_kernel");
    constexpr bool BIAS = F::SC == kRowF32;
    constexpr uint32_t FN = NT * 16u, kChunks = FN * 8u, kPer = (kChunks + MW * kWave - 1u) / (MW * kWave);
    __shared__ __attribute__((aligned(16))) uint8_t s_tr[MW * kTrBytes];
    __shared__ __attribute__((aligned(16))) uint8_t s_x[2][FN * kNarPitch];
    const uint32_t tid = threadIdx.x, lane = tid & (kWave - 1);
    const uint32_t wave = __builtin_amdgcn_readfirstlane(tid / kWave);
    const Ctx c = c0;
    uint8_t* const tr = s_tr + wave * kTrBytes;
    const uint32_t rt = blockIdx.x * MW + wave, row0 = rt * 16u;
    const uint32_t kbeg = blockIdx.z * per, kend = min(c.nkb, kbeg + per);
    uint32_t tok[NT];
#pragma unroll
    for (uint32_t j = 0; j < NT; ++j) {
        const uint32_t tj = j * 16u + (lane & 15u);
        tok[j] = tj < M ? tj : M - 1u;
    }
    /* the staging: chunk q = tid + p MW 32 is 16 bytes of token row q / 8, byte (q % 8) 16 */
    const int8_t* xs_src[kPer];
    uint32_t xs_dst[kPer];
#pragma unroll
    for (uint32_t p = 0; p < kPer; ++p) {
        const uint32_t q = tid + p * MW * kWave, r = q / 8u;
        const uint32_t tk = r < M ? r : M - 1u;
        xs_src[p] = X + (size_t)tk * x_ld + (q % 8u) * 16u;
        xs_dst[p] = r * kNarPitch + (q % 8u) * 16u;
    }
    uint4 pre[kPer];
#pragma unroll
    for (uint32_t p = 0; p < kPer; ++p)
        if (tid + p * MW * kWave < kChunks) pre[p] = *(const uint4*)(xs_src[p] + (size_t)kbeg * kBlock);
#pragma unroll
    for (uint32_t p = 0; p < kPer; ++p)
        if (tid + p * MW * kWave < kChunks) *(uint4*)(s_x[0] + xs_dst[p]) = pre[p];
    v8f_t out[NT];
    float corr[NT];
#pragma unroll
    for (uint32_t j = 0; j < NT; ++j) { out[j] = v8f_t(0.0f); corr[j] = 0.0f; }
    uint32_t nflush = 0;
    typename D::Raw cur = D::fetch(c, rt, kbeg, lane, true), nxt;
    __syncthreads();
    uint32_t buf = 0;
    for (uint32_t kb = kbeg; kb < kend; ++kb) {
        const bool more = kb + 1u < kend;
        if (more) {
            nxt = D::fetch(c, rt, kb + 1u, lane, true);
#pragma unroll
            for (uint32_t p = 0; p < kPer; ++p)
                if (tid + p * MW * kWave < kChunks) pre[p] = *(const uint4*)(xs_src[p] + (size_t)(kb + 1u) * kBlock);
        }
        uint32_t w[16];
        D::rows(cur, c, 1.0f, w);
#pragma unroll
        for (uint32_t q = 0; q < 16; ++q) *(uint32_t*)(tr + q * kTrPitch + 4u * lane) = w[q];
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront", "local");
        __builtin_amdgcn_wave_barrier();
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront", "local");
        v4i_t a[8];
#pragma unroll
        for (uint32_t ks = 0; ks < 8; ++ks)
            a[ks] = *(const v4i_t*)(tr + (lane & 15u) * kTrPitch + ks * 16u);
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront", "local");
        __builtin_amdgcn_wave_barrier();
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront", "local");
        const float sbw = BIAS ? fold_f32<F>(c, row0, kb) : 0.0f;
        float wsr[8];
        if constexpr (!BIAS) {
#pragma unroll
            for (uint32_t t = 0; t < 8; ++t) wsr[t] = fold_f32<F>(c, row0 + 2u * t + (lane >> 4), kb);
        }
#pragma unroll
        for (uint32_t j = 0; j < NT; ++j) {
            v8i_t raw = v8i_t(BIAS ? kRbBias : 0);
            const uint8_t* bp = s_x[buf] + (j * 16u + (lane & 15u)) * kNarPitch;
#pragma unroll
            for (uint32_t ks = 0; ks < 8; ++ks) {
                const v4i_t b = *(const v4i_t*)(bp + ks * 16u);
                raw = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a[ks], true, b, raw, false);
            }
            const float as = XS[(size_t)tok[j] * xs_ld + kb];
            if constexpr (BIAS) {
                const float sb = sbw * as;
                corr[j] += sb;
#pragma unroll
                for (uint32_t t = 0; t < 8; ++t) out[j][t] = __builtin_fmaf(__int_as_float(raw[t]), sb, out[j][t]);
            } else {
#pragma unroll
                for (uint32_t t = 0; t < 8; ++t) out[j][t] = __builtin_fmaf((float)raw[t], wsr[t] * as, out[j][t]);
            }
        }
        if (BIAS && ++nflush == kRbFlush) {
#pragma unroll
            for (uint32_t j = 0; j < NT; ++j) {
#pragma unroll
                for (uint32_t t = 0; t < 8; ++t) out[j][t] = __builtin_fmaf(-kRbBiasF, corr[j], out[j][t]);
                corr[j] = 0.0f;
            }
            nflush = 0;
        }
        if (more) {
#pragma unroll
            for (uint32_t p = 0; p < kPer; ++p)
                if (tid + p * MW * kWave < kChunks) *(uint4*)(s_x[buf ^ 1u] + xs_dst[p]) = pre[p];
        }
        __syncthreads();
        buf ^= 1u;
        cur = nxt;
    }
    /* partial a (z, token, row), the biased fold's remainder taken off, row scale left to the reduce */
    const uint32_t h = lane >> 4;
#pragma unroll
    for (uint32_t j = 0; j < NT; ++j) {
        const uint32_t tj = j * 16u + (lane & 15u);
        if (tj >= M) continue;
        if (!P) {
            uint16_t* yr = Y + (size_t)tj * N + row0;
#pragma unroll
            for (uint32_t t = 0; t < 8; ++t)
                yr[2u * t + h] = f32_to_bf16(__builtin_fmaf(-kRbBiasF, corr[j], out[j][t]) * row_scale<F>(c, row0 + 2u * t + h));
            continue;
        }
        float* pr = P + ((size_t)blockIdx.z * M + tj) * N + row0;
#pragma unroll
        for (uint32_t t = 0; t < 8; ++t) pr[2u * t + h] = __builtin_fmaf(-kRbBiasF, corr[j], out[j][t]);
    }
    if (CH::on) r3dh_chain_done();
}

template <class F>
__global__ __launch_bounds__(256)
void iqr_nar_reduce(Ctx c, const float* __restrict__ P, uint16_t* __restrict__ Y, uint32_t N, uint32_t n, uint32_t ks) {
    const uint32_t i = blockIdx.x * 256u + threadIdx.x;
    if (i >= n) return;
    float a = 0.0f;
    for (uint32_t z = 0; z < ks; ++z) a += P[(size_t)z * n + i];
    Y[i] = f32_to_bf16(a * row_scale<F>(c, i % N));
}

struct Operands {
    const RadTensor *a, *as, *b, *bs, *y;
    long long M, N, K, nkb, a_ld, sa_ld;
    uint32_t word;
    bool chain;   /* the chained forms (r3dh_chain.h): the engine resolved the row with chain = 1 */
    int kw, vgpr; /* the GEMV's tune axes (both 0 = the compiled-in rule) */
    void* scratch; long long scratch_bytes;   /* 139a: the split partials */
};

int operands(const RadArgs* a, Operands* g) {
    g->a = r3dh_opt(a, 0);
    g->as = r3dh_opt(a, 1);
    g->b = r3dh_opt(a, 2);
    g->bs = r3dh_opt(a, 3);
    g->y = r3dh_opt(a, 4);
    g->chain = r3dh_geti_or(a, "chain", 0) != 0;   /* used at decode heights (launch_form) */
    g->scratch = a->scratch; g->scratch_bytes = a->scratch_bytes;
    g->kw = (int)r3dh_geti_or(a, "kw", 0);
    g->vgpr = (int)r3dh_geti_or(a, "vgpr", 0);
    if ((g->kw != 0 && g->kw != 4 && g->kw != 8 && g->kw != 16) || (g->vgpr != 0 && g->vgpr != 128 && g->vgpr != 192))
        return R3DH_NO(RAD_E_INVAL);
    if (!g->a || !g->as || !g->b || !g->bs || !g->y) return R3DH_NO(RAD_E_INVAL);
    if (!is_weight_dtype(g->b->dtype) || !is_scale_dtype(g->bs->dtype)) return R3DH_NO(RAD_E_DTYPE);
    g->word = g->b->dtype & kWordMask;
    if ((g->bs->dtype & kWordMask) != g->word) return R3DH_NO(RAD_E_DTYPE);
    if (g->a->dtype != RAD_I8 || g->as->dtype != RAD_F32 || g->y->dtype != RAD_BF16)
        return R3DH_NO(RAD_E_DTYPE);
    if (g->b->rank != 2 || g->y->rank < 2 || g->a->rank < 2 || g->as->rank != 2)
        return R3DH_NO(RAD_E_SHAPE);
    g->M = g->y->shape[0];
    if (g->M < 1 || r3dh_numel(g->y) % g->M) return R3DH_NO(RAD_E_SHAPE);
    g->N = r3dh_numel(g->y) / g->M;
    g->K = g->b->shape[1];
    if (g->b->shape[0] != g->N || g->N % 16 || g->K % kFK) return R3DH_NO(RAD_E_SHAPE);
    g->nkb = g->K / kBlock;
    if (g->a->shape[0] != g->M || r3dh_numel(g->a) != g->M * g->K) return R3DH_NO(RAD_E_SHAPE);
    if (g->as->shape[0] != g->M || g->as->shape[1] != g->nkb) return R3DH_NO(RAD_E_SHAPE);
    g->a_ld = r3dh_row_pitch(g->a);
    g->sa_ld = r3dh_row_pitch(g->as);
    if (g->a_ld < 0 || g->sa_ld < 0 || r3dh_row_pitch(g->y) != g->N) return R3DH_NO(RAD_E_STRIDE);
    if (!r3dh_aligned(g->a->data, 16) || !r3dh_aligned(g->b->data, 256)) return R3DH_NO(RAD_E_ALIGN);
    if (g->a_ld % 16) return R3DH_NO(RAD_E_ALIGN);   /* the B fragment's 16-byte reads */
    const Form f = form(g->word);
    if (is_trellis(f.kind) && g->N % ((long long)1 << f.lrun)) return R3DH_NO(RAD_E_SHAPE);
    return RAD_OK;
}

Ctx ctx_of(const Operands& g) {
    static const bool self_cont_on = [] { const char* p = std::getenv("R3D_T104"); return p && p[0] == '1'; }();
    static const bool wide_cont_on = [] { const char* p = std::getenv("R3D_T64B"); return p && p[0] == '1'; }();
    Ctx c{};
    c.W = (const uint8_t*)g.b->data;
    c.S = (const uint8_t*)g.bs->data;
    c.N = (uint32_t)g.N;
    c.nkb = (uint32_t)g.nkb;
    const Form f = form(g.word);
    c.run_tiles = is_trellis(f.kind) ? (1u << f.lrun) / 16u : 1u;
    /* R3D_T64BT: the wide continuation load only on the tile (M >= 2) path, where 64b wins at M = 4 and loses at M = 1. */
    static const bool wide_tile_on = [] { const char* p = std::getenv("R3D_T64BT"); return p && p[0] == '1'; }();
    c.wide_cont = (wide_cont_on || (wide_tile_on && g.M >= 2)) && is_trellis(f.kind) ? 1u : 0u;
    c.self_cont = self_cont_on && is_trellis(f.kind) && c.run_tiles == 1u ? 1u : 0u;
    return c;
}

/* issue 123 (the TEAL accuracy gate): R3D_T123 = the code cut; 0 = the old path, numerics unchanged. */
int teal_cut() {
    static const int cut = [] { const char* s = std::getenv("R3D_T123"); return s ? std::atoi(s) : 0; }();
    return cut;
}
/* The achieved sparsity, once a (K, N), appended to /tmp/opencode/123-sparsity.log by steps 9-10.
 * The count runs on the card: the engine's activation buffers are not HIP-tracked, so a host
 * hipMemcpy from one faults inside libamdhip64 (issue 123, seen at the first prefill shape). */
__global__ void teal_zero_kernel(const int8_t* __restrict__ x, long long ld, int K, int M, int cut,
                                 unsigned long long* out) {
    unsigned long long z = 0;
    for (int r = blockIdx.x; r < M; r += gridDim.x) {
        const int8_t* row = x + (long long)r * ld;
        for (int c = (int)threadIdx.x; c < K; c += (int)blockDim.x) {
            const int v = row[c];
            if (v > -cut && v < cut) ++z;
        }
    }
    if (z) atomicAdd(out, z);
}
void teal_count(const Operands& g, int cut, RadStream stream) {
    static long long seen[16][2] = {};
    static int n = 0;
    for (int i = 0; i < n; ++i)
        if (seen[i][0] == g.K && seen[i][1] == g.N) return;
    if (n >= 16) return;
    seen[n][0] = g.K; seen[n][1] = g.N; ++n;
    static unsigned long long* cnt = nullptr;
    if (!cnt && hipMalloc(&cnt, sizeof(*cnt)) != hipSuccess) return;
    const unsigned long long zero = 0;
    if (hipMemcpy(cnt, &zero, sizeof zero, hipMemcpyHostToDevice) != hipSuccess) return;
    const int nb = g.M < 1024 ? (int)g.M : 1024;
    teal_zero_kernel<<<nb, 256, 0, (hipStream_t)stream>>>(
        (const int8_t*)g.a->data, g.a_ld, (int)g.K, (int)g.M, cut, cnt);
    if (hipStreamSynchronize((hipStream_t)stream) != hipSuccess) return;
    unsigned long long z = 0;
    if (hipMemcpy(&z, cnt, sizeof z, hipMemcpyDeviceToHost) != hipSuccess) return;
    if (FILE* f = std::fopen("/tmp/opencode/123-sparsity.log", "a")) {
        std::fprintf(f, "teal cut=%d K=%lld N=%lld M=%lld zero=%.4f\n", cut, g.K, g.N, g.M,
                     (double)z / (double)(g.M * g.K));
        std::fclose(f);
    }
}

/* libr4d's measurement: the GEMV wins at one token on every width and at two on 2- and 3-bit
 * codes; from there the tile. */
template <class F>
constexpr uint32_t gemv_max() { return F::B <= 3u && F::SC == kRowF32 ? 2u : 1u; }

/* R3D_T109: the decode GEMV's unit loads take an SGPR base plus a 32-bit VGPR offset (the saddr form)
 * instead of a 64-bit address pair. Unset or 0 = today's code. Read once. */
inline bool saddr_units() {
    static const bool on = [] { const char* p = std::getenv("R3D_T109"); return p && p[0] == '1'; }();
    return on;
}

/* Ticket 110: 43b's geometry on the IQR GEMV — one wave a 16-row tile over all of K (KW = 1).
 * Off by default; `R3D_T110=1` enables it. See issues/110-43b-geometry-iqr-gemv.medium.md. */
inline bool r3d_t110() {
    static const bool on = [] { const char* p = std::getenv("R3D_T110"); return p && p[0] == '1'; }();
    return on;
}

/* Target waves a SIMD for the decode GEMV: 384 = 96 CUs x 4 SIMD on the 7900 XTX. The M = 1 K-split
 * is the smallest wave count whose product with the 16-wide tiles reaches that, capped at 16. */
constexpr uint32_t kGemvWaves = 3u;   /* 12-03 pinned-clock sweep: kw=4 best at N>=5120 (down 76.2 vs 79.0 us at kw=8) */
inline uint32_t gemv_kw(uint32_t N) {
    const uint32_t want = 384u * kGemvWaves, tiles = N / 16u;
    return tiles * 4u >= want ? 4u : tiles * 8u >= want ? 8u : 16u;
}

/* R3D_T103: the M=1 GEMV over a pair of tiles, the odd one's trellis continuation taken from the even one's loaded
 * segment (one load per pair instead of two). Unset or 0 = the single-tile GEMV, byte-identical to today. Read once. */
inline bool iqr_walk_on() {
    static const bool on = [] { const char* p = std::getenv("R3D_T103"); return p && p[0] == '1'; }();
    return on;
}
/* R3D_T103U4: the walk only on 4-bit forms (B == 4: attn_qg -5.5%, attn_kv -2%); the 5-bit form loses with it. */
inline bool iqr_walk_u4_on() {
    static const bool on = [] { const char* p = std::getenv("R3D_T103U4"); return p && p[0] == '1'; }();
    return on;
}

/* R3D_T117: raise a GEMV wave's priority while it issues its weight and activation loads, so a
 * wave that is loading is served ahead of one in the trellis decode. Unset or 0 = today's code.
 * Read once, as r3dh_logits_vocab.hip:584 does. */
inline bool prio_on() {
    static const bool on = [] { const char* p = std::getenv("R3D_T117"); return p && p[0] == '1'; }();
    return on;
}

/* R3D_T108: the decode GEMV's weight units are read once a token, so stream them (slc dlc) instead
 * of caching them. Unset or 0 = the plain loads every other IQR row keeps. Read once. */
inline bool nt_units() {
    static const bool on = [] { const char* p = std::getenv("R3D_T108"); return p && p[0] == '1'; }();
    return on;
}

template <class F>
int launch_body(const Operands& g, RadStream stream, const GatedOut* go = nullptr) {
    const uint32_t N = (uint32_t)g.N, M = (uint32_t)g.M;
    Ctx c = ctx_of(g);
    const int8_t* x = (const int8_t*)g.a->data;
    const float* xs = (const float*)g.as->data;
    uint16_t* y = (uint16_t*)g.y->data;
    const uint32_t a_ld = (uint32_t)g.a_ld, sa_ld = (uint32_t)g.sa_ld;
    const GatedOut gz = go ? *go : GatedOut{};
    int rc = RAD_E_SHAPE;
    const int teal = teal_cut();
    GatedOut gt = gz;   /* R3D_T123: the TEAL cut rides in the gated-fold argument slot of the plain tile launch */
    gt.teal = (uint32_t)teal;
    /* The K-split is chosen by occupancy: the 64a sweep measured the GEMV short of waves at
     * N = 5120 (3.3 against the 13 a 110-VGPR kernel fits), so four waves a tile once the tiles
     * alone carry the card and 8 or 16 on narrower weights. Only the M = 1 GEMV takes 16; the
     * M = 2 form keeps 4 or 8. */
    const bool wide = N >= 2048u;
    const uint32_t kw_auto = wide ? gemv_kw(N) : 8u;
    const uint32_t kwsel = g.kw ? (uint32_t)g.kw : kw_auto;   /* the `kw` axis */
    Operands gc = g;
    gc.chain = g.chain && M <= 64u;   /* r3dh_chain.h's decode heights */
    /* R3D_T103: the pair walk needs a trellis under one f32 scale a row, a whole number of 16-row pairs, and the
     * compiled register budget (the walker is not instantiated on the vgpr axis). */
    constexpr bool kCanWalk = !F::LM && is_trellis(F::KIND) && F::LRB == 0 && F::SC == kRowF32;
    const bool walk = kCanWalk && (iqr_walk_on() || (iqr_walk_u4_on() && F::B == 4u)) && g.vgpr == 0 && N % 32u == 0u && c.run_tiles % 2u == 0u &&
                      (kwsel == 4u || kwsel == 8u);
    if (M <= gemv_max<F>()) {
        c.saddr = saddr_units();
        c.prio = prio_on();   /* R3D_T117: the GEMV only */
        c.nt = nt_units();
        /* 114: the striped form. kw forced to 4 -- the point is many one-wave blocks, not a tall block -- and only
         * when neither tune axis pins the launch, so 47b/64a's axes keep their meaning. Every part must own a whole
         * wave of K units, so a shape with nkb < parts*4 keeps the old launch. */
        const uint32_t want = (uint32_t)iqr_parts_switch();
        const uint32_t parts = (M == 1u && g.vgpr == 0 && g.kw == 0 && want > 1u &&
                                (uint32_t)c.nkb >= want * 4u) ? want : 1u;
        float* sk = nullptr;
        if (parts > 1u) {
            const size_t bytes = (size_t)(N / 16u) * parts * 16u * sizeof(float);
            if (bytes > s_iqr_parts_sz) {
                /* The pointer is a launch argument, so a regrow between a pass's recording and its replay makes the
                 * replay differ ("arguments differ at byte 39"). First allocation is 16 MiB (N = 1.3M at 3 parts),
                 * so the pool never moves for any real model. */
                const size_t want_bytes = bytes > ((size_t)16 << 20) ? bytes : ((size_t)16 << 20);
                if (s_iqr_parts) hipFree(s_iqr_parts);
                if (hipMalloc(&s_iqr_parts, want_bytes) != hipSuccess) return R3DH_NO(RAD_E_DEVICE);
                s_iqr_parts_sz = want_bytes;
            }
            sk = s_iqr_parts;
        }
        GatedOut gk = gz;   /* R3D_T114: the partials pool rides in the gated-fold argument slot, unused by the plain GEMV */
        gk.SK = sk;
#define R3DH_IQR_GVP(pt_, ch_)                                                                    \
        rc = R3DH_EMIT(stream, (iqr_gemv_kernel<F, 1u, 4u, 0u, false, ch_, pt_>), dim3(N / 16u, pt_), \
                       dim3(4u * kWave), 0, c, x, xs, y, N, a_ld, sa_ld, gk)
#define R3DH_IQR_WALK(kw_)                                                                        \
        rc = gc.chain                                                                              \
           ? R3DH_EMIT(stream, (iqr_walk_kernel<F, 1u, kw_, r4dchain>), dim3(N / 32u),            \
                       dim3(kw_ * kWave), 0, c, x, xs, y, N, a_ld, sa_ld)                           \
           : R3DH_EMIT(stream, (iqr_walk_kernel<F, 1u, kw_, HaloUnchained>), dim3(N / 32u),        \
                       dim3(kw_ * kWave), 0, c, x, xs, y, N, a_ld, sa_ld)
#define R3DH_IQR_GV(mt_, kw_, vg_)                                                                \
        rc = gc.chain                                                                              \
           ? R3DH_EMIT(stream, (iqr_gemv_kernel<F, mt_, kw_, vg_, false, r4dchain>), dim3(N / 16u), \
                       dim3(kw_ * kWave), 0, c, x, xs, y, N, a_ld, sa_ld, gz)                     \
           : R3DH_EMIT(stream, (iqr_gemv_kernel<F, mt_, kw_, vg_, false, HaloUnchained>), dim3(N / 16u), \
                       dim3(kw_ * kWave), 0, c, x, xs, y, N, a_ld, sa_ld, gz)
        /* The macro's `vg_` must be a literal (the attribute's argument is a template value). */
#define R3DH_IQR_GV_VG(mt_, kw_)                                                                  \
        if (g.vgpr == 128) R3DH_IQR_GV(mt_, kw_, 128u);                                            \
        else if (g.vgpr == 192) R3DH_IQR_GV(mt_, kw_, 192u);                                       \
        else R3DH_IQR_GV(mt_, kw_, 0u)
        /* The gated fold (gated_launch): a block a 32-row gate/up pair, twice the waves; the default
         * register budget only. */
#define R3DH_IQR_GG(kw_)                                                                          \
        rc = gc.chain                                                                              \
           ? R3DH_EMIT(stream, (iqr_gemv_kernel<F, 1u, kw_, 0u, true, r4dchain>), dim3(N / 32u),  \
                       dim3(2u * kw_ * kWave), 0, c, x, xs, y, N, a_ld, sa_ld, gz)                \
           : R3DH_EMIT(stream, (iqr_gemv_kernel<F, 1u, kw_, 0u, true, HaloUnchained>), dim3(N / 32u), \
                       dim3(2u * kw_ * kWave), 0, c, x, xs, y, N, a_ld, sa_ld, gz)
        if (go) {
            if (M != 1u) return R3DH_NO(RAD_E_SHAPE);
            if (kwsel == 4u) R3DH_IQR_GG(4u); else R3DH_IQR_GG(8u);
        } else if (M == 1u && N >= 34816u && F::SC == kRowF32 && r3d_t110()) {
            R3DH_IQR_GV_VG(1u, 1u);
        } else
        if (M == 1u && walk) {
            if constexpr (kCanWalk) { if (kwsel == 4u) R3DH_IQR_WALK(4u); else R3DH_IQR_WALK(8u); }
        } else if (M == 1u && parts > 1u) {
            /* R3D_T114: only where no other M = 1 switch (T110, T103's walk) already owns the launch */
            if (parts == 2u) { if (gc.chain) R3DH_IQR_GVP(2u, r4dchain); else R3DH_IQR_GVP(2u, HaloUnchained); }
            else { if (gc.chain) R3DH_IQR_GVP(3u, r4dchain); else R3DH_IQR_GVP(3u, HaloUnchained); }
            rc = gc.chain
               ? R3DH_EMIT(stream, (iqr_gemv_merge_kernel<r4dchain>), dim3((N + 255u) / 256u), dim3(256), 0, sk, y, N, parts)
               : R3DH_EMIT(stream, (iqr_gemv_merge_kernel<HaloUnchained>), dim3((N + 255u) / 256u), dim3(256), 0, sk, y, N, parts);
        } else if (M == 1u) { if (kwsel == 4u) R3DH_IQR_GV_VG(1u, 4u); else if (kwsel == 8u) R3DH_IQR_GV_VG(1u, 8u); else R3DH_IQR_GV_VG(1u, 16u); }
        else if constexpr (gemv_max<F>() >= 2u) {
            const uint32_t kw2 = kwsel == 16u ? 8u : kwsel;
            if (kw2 == 4u) R3DH_IQR_GV_VG(2u, 4u); else R3DH_IQR_GV_VG(2u, 8u);
        }
#undef R3DH_IQR_GG
#undef R3DH_IQR_GVP
#undef R3DH_IQR_GV_VG
#undef R3DH_IQR_WALK
#undef R3DH_IQR_GV
    } else {
        /* Eight 16-token tiles a block where the row takes them: one decoded weight unit then
         * serves 128 tokens, so a 2048-token prefill chunk is 16 groups of 128 instead of 32 of
         * 64. Measured on the 27B: -6 % on the prefill IQR rows, much less than the halved
         * decode count suggests, so the LDS/WMMA path, not the decode, is most of their time.
         * Shares and cuts are as they were, so each output's sum keeps its order. */
        if (M > 16u && M <= 64u && t139a_on() && N % (16u * nar_mw()) == 0u) {
            uint32_t per = 0;
            const uint32_t ks = nar_split(N, (uint32_t)g.K, &per);
            const long long need = (long long)ks * M * N * 4;
            const uint32_t ntn = (M + 15u) / 16u;
            if (ks == 1u || (g.scratch && g.scratch_bytes >= need)) {
                float* P = ks == 1u ? nullptr : (float*)g.scratch;
                const dim3 gr(N / (16u * nar_mw()), 1, ks);
#define R3DH_NAR(mw_, nt_)                                                                        \
                rc = gc.chain                                                                      \
                   ? R3DH_EMIT(stream, (iqr_nar_kernel<F, mw_, nt_, r4dchain>), gr, dim3(mw_ * kWave), 0, \
                               c, x, xs, y, P, N, M, a_ld, sa_ld, per)                            \
                   : R3DH_EMIT(stream, (iqr_nar_kernel<F, mw_, nt_, HaloUnchained>), gr, dim3(mw_ * kWave), 0, \
                               c, x, xs, y, P, N, M, a_ld, sa_ld, per)
#define R3DH_NAR_NT(mw_) do { if (ntn == 2u) R3DH_NAR(mw_, 2u); else if (ntn == 3u) R3DH_NAR(mw_, 3u); else R3DH_NAR(mw_, 4u); } while (0)
                if (nar_mw() == 8u) R3DH_NAR_NT(8u); else R3DH_NAR_NT(4u);
#undef R3DH_NAR_NT
#undef R3DH_NAR
                if (rc == RAD_OK && ks > 1u)
                    rc = R3DH_EMIT(stream, iqr_nar_reduce<F>, dim3((M * N + 255u) / 256u), dim3(256), 0, c,
                                   (const float*)P, y, N, M * N, ks);
                return rc == RAD_OK && hipGetLastError() == hipSuccess ? RAD_OK : R3DH_NO(RAD_E_DEVICE);
            }
        }
        uint32_t nt = (M + 15u) / 16u;
        if (nt > 8u) nt = 8u;
        /* Eight waves of eight token tiles is 8 x (8 x 8 x 32 f32 + 2.3 KiB) = 84 KiB of LDS,
         * over the 64 KiB a workgroup has: the narrow rows keep four tiles. */
        if (!wide && nt > 4u) nt = 4u;
        const dim3 grid(N / 16u, (M + 16u * nt - 1u) / (16u * nt));
#define R3DH_IQR_T(kw_, nt_)                                                                      \
        rc = teal ? (gc.chain                                                                      \
           ? R3DH_EMIT(stream, (iqr_tile_kernel<F, kw_, nt_, false, r4dchain, true>), grid, dim3(kw_ * kWave), \
                       0, c, x, xs, y, N, M, a_ld, sa_ld, gt)                                     \
           : R3DH_EMIT(stream, (iqr_tile_kernel<F, kw_, nt_, false, HaloUnchained, true>), grid,  \
                       dim3(kw_ * kWave), 0, c, x, xs, y, N, M, a_ld, sa_ld, gt))                 \
           : (gc.chain                                                                             \
           ? R3DH_EMIT(stream, (iqr_tile_kernel<F, kw_, nt_, false, r4dchain>), grid, dim3(kw_ * kWave), \
                       0, c, x, xs, y, N, M, a_ld, sa_ld, gt)                                     \
           : R3DH_EMIT(stream, (iqr_tile_kernel<F, kw_, nt_, false, HaloUnchained>), grid,        \
                       dim3(kw_ * kWave), 0, c, x, xs, y, N, M, a_ld, sa_ld, gt))
#define R3DH_IQR_TK(nt_) do { if (wide) R3DH_IQR_T(4u, nt_); else R3DH_IQR_T(8u, nt_); } while (0)
#define R3DH_IQR_TG(kw_)                                                                          \
        rc = gc.chain                                                                              \
           ? R3DH_EMIT(stream, (iqr_tile_kernel<F, kw_, 1u, true, r4dchain>), dim3(N / 32u, 1),   \
                       dim3(2u * kw_ * kWave), 0, c, x, xs, y, N, M, a_ld, sa_ld, gz)             \
           : R3DH_EMIT(stream, (iqr_tile_kernel<F, kw_, 1u, true, HaloUnchained>), dim3(N / 32u, 1), \
                       dim3(2u * kw_ * kWave), 0, c, x, xs, y, N, M, a_ld, sa_ld, gz)
        if (go) {
            if (nt != 1u) return R3DH_NO(RAD_E_SHAPE);
            if (wide) R3DH_IQR_TG(4u); else R3DH_IQR_TG(8u);
        } else
        switch (nt) {
            case 1u: R3DH_IQR_TK(1u); break;
            case 2u: R3DH_IQR_TK(2u); break;
            case 3u: R3DH_IQR_TK(3u); break;
            case 4u: R3DH_IQR_TK(4u); break;
            /* The 128-token groups run on the four-wave row only (nt is clamped to 4 when the
             * row is narrow): eight waves of eight tiles would not fit LDS, so instantiating
             * that pair would fail the link, and no geometry asks for it. */
            case 5u: R3DH_IQR_T(4u, 5u); break;
            case 6u: R3DH_IQR_T(4u, 6u); break;
            case 7u: R3DH_IQR_T(4u, 7u); break;
            default: R3DH_IQR_T(4u, 8u); break;
        }
#undef R3DH_IQR_TG
#undef R3DH_IQR_TK
#undef R3DH_IQR_T
    }
    if (teal > 0 && rc == RAD_OK) teal_count(g, teal, stream);
    return rc == RAD_OK && hipGetLastError() == hipSuccess ? RAD_OK : R3DH_NO(RAD_E_DEVICE);
}

/* ticket 105: R3D_T105 picks the load-major instantiation; the other is the one that always was. */
template <class F>
int launch_form(const Operands& g, RadStream stream, const GatedOut* go = nullptr) {
    constexpr Form ff{ F::KIND, F::B, F::LV, F::L, F::LRB, F::SC, 0 };
    if (load_major(ff))
        return launch_body<FormT<F::KIND, F::B, F::LV, F::L, F::LRB, F::SC, true>>(g, stream, go);
    return launch_body<F>(g, stream, go);
}

int iqr_launch(const RadArgs* a, RadStream stream, const GatedOut* go = nullptr) {
    Operands g{};
    int rc = operands(a, &g);
    if (rc != RAD_OK) return rc;
    const uint32_t kw = kernel_word(g.word);
#define R3DH_IQR_F(k, b, lv, l, lrb, sc)                                                          \
    if (kw == FormT<k, b, lv, l, lrb, sc>::word())                                                \
        return launch_form<FormT<k, b, lv, l, lrb, sc>>(g, stream, go);
    R3DH_IQR_FORMS(R3DH_IQR_F)
#undef R3DH_IQR_F
    return R3DH_NO(RAD_E_UNSUPPORTED);
}

/* R3D_T111: fold gated_had_quant_i8g into the gated IQR GEMM's epilogue, as libr4d does: one
 * kernel, the gate and up row tiles in one 32-row block, silu in situ, and the last of a
 * 128-column group's eight blocks rotating and quantising it. Unset or 0 = the two launches the
 * row was wired as (r3dh_gated_quant.hip). Read once. R3D_T111=1 fuses M == 1; =2 also M <= 16. */
inline int fused_gated_mode() {
    static const int mode = [] { const char* p = std::getenv("R3D_T111"); return p && (p[0] == '1' || p[0] == '2') ? p[0] - '0' : 0; }();
    return mode;
}
/* 1 fuses the one-token GEMV arm only (the tile arm measured 1-4 % slower, 2 fuses it too). */
inline bool fused_gated(long long M) { return fused_gated_mode() >= 2 || (fused_gated_mode() == 1 && M == 1); }

/* The gated fold's arrival counters, one per 128-column group (libr4d's cap). libr3d has no keyed
 * allocator; this is r3d_gdn_tree_fold.hip's ru_conv_ctr pattern: one block per stream, zeroed once
 * at first use (hipMemset + hipDeviceSynchronize: HIP's null-stream memset is not waited for by a
 * non-blocking stream), and every group's last arriver resets its own counter to 0. One block a
 * stream is enough because a stream orders its own launches; two launches sharing a block must
 * never overlap, and here they cannot (one stream, the chained form keeps that order). */
constexpr unsigned kIqrGatedCtr = 8192;
std::mutex g_iqr_gated_mu;
std::map<RadStream, unsigned int*> g_iqr_gated;
unsigned int* iqr_gated_ctr(RadStream s) {
    std::lock_guard<std::mutex> lk(g_iqr_gated_mu);
    if (auto it = g_iqr_gated.find(s); it != g_iqr_gated.end()) return it->second;
    void* p = nullptr;
    if (hipMalloc(&p, (size_t)kIqrGatedCtr * sizeof(unsigned int)) != hipSuccess) return nullptr;
    if (hipMemset(p, 0, (size_t)kIqrGatedCtr * sizeof(unsigned int)) != hipSuccess ||
        hipDeviceSynchronize() != hipSuccess) {
        (void)hipFree(p);
        return nullptr;
    }
    g_iqr_gated.emplace(s, (unsigned int*)p);
    return (unsigned int*)p;
}

/* gemm_nt_q_gated at i8a8h over an IQR [2n, K] gate_up plane: [0] a [1] a_scale [2] b [3] b_scale
 * [4] q [5] scale [6] out_bf16. The GEMM into the op's scratch ([M, 2n] bf16), then
 * gated_had_quant_i8g over it: the pair the op is defined as (libr4d folds the quantiser into the
 * GEMM's epilogue, saving the launch and the [M, 2n] round trip). */
int gated_launch(const RadArgs* a, RadStream stream) {
    const RadTensor* q = r3dh_opt(a, 4);
    const RadTensor* sc = r3dh_opt(a, 5);
    const RadTensor* yb = r3dh_opt(a, 6);
    const RadTensor* b = r3dh_opt(a, 2);
    const RadTensor* x = r3dh_opt(a, 0);
    if (!q || !sc || !b || !x || b->rank != 2 || x->rank < 2) return R3DH_NO(RAD_E_INVAL);
    const long long M = x->shape[0], N = b->shape[0];
    if (M < 1 || N % 256) return R3DH_NO(RAD_E_SHAPE);
    if (!a->scratch || a->scratch_bytes < align256(M * N * 2)) return R3DH_NO(RAD_E_SCRATCH);
    RadTensor y{};
    y.data = a->scratch;
    y.dtype = RAD_BF16;
    y.rank = 2;
    y.shape[0] = M;
    y.shape[1] = N;
    y.stride[0] = N;
    y.stride[1] = 1;
    RadTensor t[5] = { a->t[0], a->t[1], a->t[2], a->t[3], y };
    RadArgs g = *a;
    g.t = t;
    g.n_t = 5;
    if (fused_gated(M) && M <= 16 && N / 2 / kBlock <= kIqrGatedCtr && r3dh_geti_or(a, "vgpr", 0) == 0) {
        const char* act = r3dh_gets(a, "act");
        unsigned int* cnt = (!act || 0 == std::strcmp(act, "silu")) ? iqr_gated_ctr(stream) : nullptr;
        if (cnt && q->dtype == RAD_I8 && sc->dtype == RAD_F32 && (!yb || yb->dtype == RAD_BF16)) {
            const long long qp = r3dh_row_pitch(q), sp = r3dh_row_pitch(sc), yp = yb ? r3dh_row_pitch(yb) : 0;
            if (qp < 0 || sp < 0 || yp < 0) return R3DH_NO(RAD_E_STRIDE);
            GatedOut go{};
            go.H = (uint16_t*)a->scratch;
            go.Q = (int8_t*)q->data;
            go.S = (float*)sc->data;
            go.Yb = yb ? (uint16_t*)yb->data : nullptr;
            go.cnt = cnt;
            go.n = (uint32_t)(N / 2);
            go.q_ld = (uint32_t)qp;
            go.s_ld = (uint32_t)sp;
            go.y_ld = (uint32_t)yp;
            return iqr_launch(&g, stream, &go);
        }
    }
    int rc = iqr_launch(&g, stream);
    if (rc != RAD_OK) return rc;
    RadTensor u[4] = { y, *q, *sc, RadTensor{} };
    if (yb) u[3] = *yb;
    RadArgs h = *a;
    h.t = u;
    h.n_t = yb ? 4 : 3;
    h.scratch = nullptr;
    h.scratch_bytes = 0;
    return r3dh_rad_gated_had_quant_i8g(&h, stream);
}
}  // namespace

extern "C" int r3dh_rad_gemm_iqr_m64(const RadArgs* a, RadStream s) { return iqr_launch(a, s); }
extern "C" int r3dh_rad_gemm_iqr_tiled(const RadArgs* a, RadStream s) { return iqr_launch(a, s); }
extern "C" int64_t r3dh_rad_gemm_iqr_scratch(const RadArgs* a) {
    if (!t139a_on()) return 0;
    const long long M = r3dh_geti_or(a, "M", 0), N = r3dh_geti_or(a, "N", 0), K = r3dh_geti_or(a, "K", 0);
    if (M <= 16 || M > 64 || N < 128 || K < 256 || N % (16 * nar_mw())) return 0;
    uint32_t per = 0;
    const uint32_t ks = nar_split((uint32_t)N, (uint32_t)K, &per);
    return ks > 1u ? (int64_t)align256((long long)ks * M * N * 4) : 0;
}
extern "C" int r3dh_rad_gemm_iqr_gated(const RadArgs* a, RadStream s) { return gated_launch(a, s); }
extern "C" int64_t r3dh_rad_gemm_iqr_gated_scratch(const RadArgs* a) {
    const long long M = r3dh_geti_or(a, "M", 0), N = r3dh_geti_or(a, "N", 0);
    if (M < 1 || N < 2) return 0;
    return (int64_t)align256(M * N * 2);
}
