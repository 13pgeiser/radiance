// exl3i_4a4.hip.h -- exl3i's A4 prefill tile (W4A4: int4-grid weights x int4 activations, one activation scale a
// (row, G inputs), G 64 or 128), for the A4 path (A4.md). Radiance has no 4a4 tile; this one is the A8 tile
// (exl3i_8a8.hip.h, radiance's i8a8 prefill tile with EXL3's store) at the byte level, unchanged: the block (128
// weight rows x 128 activation rows, 4 x 2 waves, a wave 2 x 4 tiles of 16 x 16), the weight straight from its
// fragment-order plane into registers (32 bytes a lane a 16-row tile and staged chunk), the activation staged through
// LDS (64 bytes a row a stage, double-buffered, one barrier a stage), the raster grouping and the epilogue. Every
// byte now holds two inputs, so a stage is 128 inputs, four v_wmma_i32_16x16x32_iu4 a tile instead of four iu8.
//
// What differs:
// (1) the fold. Each group of G inputs (G / 32 WMMA steps) is summed in int32 and folded into the f32 accumulators
//     with the row's (row, group) activation scale. Variants (template FOLD, the bench times them all):
//       kFoldBias  the A8 tile's biased-int fold: a group's sums start at 0x4B400000 (the WMMA's C operand), one FMA
//                  a slot with the scale, the bias removed every RBF groups and at the end. Exact integer sums, but
//                  the f32 accumulator carries RBF x 1.5 x 2^23 x scale, so each FMA rounds at ~RBF x scale / 2:
//                  that is ~1 unit of an int4 x int4 group sum per group at RBF 1 (two FMAs a slot), several at 8.
//       kFoldSub   biased sums as kFoldBias, the bias subtracted from each sum before its FMA (exact: the sum and
//                  the bias are in one binade): two VALU a slot, both dual-issuable (v_dual_sub / v_dual_fmac).
//       kFoldCvt   int32 sums from 0, v_cvt_f32_i32 then one FMA a slot (two VALU a slot, exact sums).
//       kFoldInt   integer scales: the scale of (row, group) is u_row x c, c an integer 1..255 (a scale format of
//                  its own, see A4.md); sums from 0, one v_mad_i32_i24 a slot into int32 accumulators, x u_row at
//                  the end. Exact.
//       kFoldNone  no fold (the int32 sums over all of K, x 1 at the end): the tile's ceiling, timing only.
// (2) the weight's half step. The i4 grid's values are half-integers (q + 1/2) x st, q in -8..7 (the plane stores
//     q); so x . w = st (x . q + 1/2 sum x). The second term is the same for every output row of a 128-row block:
//     the natural-order Hadamard sends it to the block's row 0 alone, + 64 x R[m] there, R[m] = sum over the
//     row's groups of scale x (the group's int4 sum), which the activation quantiser writes.
// (3) C = st / sqrt(128) (the grid step instead of the int8 one).
// The weight plane: [nc / 16 row tiles][K / 128 supertiles][32 lanes][32 bytes]; lane l's byte 8 t + j holds
// W[16 rt + (l & 15)][128 ks + 32 t + 16 (l >> 4) + 2 j + nibble] (low nibble the even input): exl3i_i4plane_off. The
// activation: int4 [mats][M][K / 2], byte b of a row inputs 2 b (low nibble) and 2 b + 1. A lane's WMMA fragment is
// its 8 bytes at 16 t + 8 (l >> 4) of the 64-byte stage for both operands, so whatever order the hardware sums a
// fragment's 32 inputs in, the products pair the same inputs and a group (G / 32 whole WMMA steps) is exact.
#pragma once
#include "exl3i_8a8.hip.h"

namespace exl3i_4a4 {

using exl3i_8a8::f8v;
using exl3i_8a8::i2v;
using exl3i_8a8::i8v;
using exl3i_8a8::f4v;
using exl3i_8a8::Stage8;
using exl3i_8a8::kWave;
using exl3i_8a8::kK;
using exl3i_8a8::kSuperK;
using exl3i_8a8::kTileBytes;
using exl3i_8a8::kLaneBytes;
using exl3i_8a8::kPTW;
using exl3i_8a8::kPTA;
using exl3i_8a8::kPWW;
using exl3i_8a8::kPWA;
using exl3i_8a8::kPBN;
using exl3i_8a8::kPBM;
using exl3i_8a8::kPWaves;
using exl3i_8a8::kPFK;
using exl3i_8a8::kGroupM;
using exl3i_8a8::kRbBias;
using exl3i_8a8::kRbBiasF;

enum { kFoldNone = 0, kFoldBias = 1, kFoldCvt = 2, kFoldInt = 3, kFoldSub = 4 };
constexpr uint32_t kInStage = 2u * kPFK;   // inputs a staged chunk (64 bytes)

__device__ __forceinline__ f8v mma4(i2v a, i2v b, f8v c) {   // v_wmma_i32_16x16x32_iu4, both signed
    return __builtin_bit_cast(f8v, __builtin_amdgcn_wmma_i32_16x16x32_iu4_w32_gfx12(
                                       true, a, true, b, __builtin_bit_cast(i8v, c), false));
}

// What one launch covers: one column chunk of the weight (its int4 plane), every row.
struct Tile {
    const uint8_t* A;    // int4 [mats][M][K / 2]
    const float* Sa;     // f32 [mats][M][K / G] (kFoldInt: the int32 multipliers c, as their bits)
    const float* Ua;     // kFoldInt: f32 [mats][M], the row's unit u (else unused)
    const float* Ra;     // f32 [mats][M]: sum over groups of scale x the group's int4 sum (the half step's term)
    const uint8_t* W;    // the chunk's plane
    const uint16_t* svh; // f16 [N]
    void* y;             // [M][y_pitch]
    uint32_t M, K, N;    // N: the whole weight's (the seam, svh)
    uint32_t c0;         // the chunk's first column
    uint32_t mats;
    uint32_t y_pitch;    // elements
    uint32_t y_dt;       // 0 bf16, 1 f32, 2 f16
    float C;             // st / sqrt(128)
};

// G inputs a scale (64 or 128), FOLD (above), RBF groups between the biased fold's flushes (kFoldBias only), DB sets of
// group sums (2: a stage's two groups in their own registers, so one group's fold can overlap the next one's WMMAs;
// +64 VGPRs).
template <uint32_t G, int FOLD, uint32_t RBF, uint32_t DB = 1>
__device__ __forceinline__ void exl3_4a4_body(const Tile& p) {
#pragma clang fp contract(off)   // kFoldInt's x u must not fuse into the Hadamard's adds (the emulation's order)
    using namespace exl3i_8a8;
    static_assert(G == 64 || G == 128, "a group is one or two WMMA pairs, whole within a stage");
    constexpr uint32_t GPS = kInStage / G;   // groups a stage
    constexpr uint32_t KSG = G / 32u;        // WMMA steps a group
    constexpr uint32_t P = lds_pitch<kPFK>();
    static_assert(kPBM * 2u == kPWaves * kWave, "two threads stage an activation row");
    __shared__ __attribute__((aligned(16))) uint8_t s_a[2][kPBM * P];
    __shared__ float s_as[2][GPS][kPBM];
    static_assert(kPWaves * kPTW * kWave * 8u * 4u <= sizeof(s_a), "the epilogue's exchange in the staging LDS");

    const uint32_t tid = threadIdx.x, lane = tid % kWave;
    const uint32_t wave = __builtin_amdgcn_readfirstlane(tid / kWave);
    const uint32_t ww = wave % kPWW, wa = wave / kPWW;
    const uint32_t M = p.M, K = p.K;

    uint32_t bm = blockIdx.x, bn = blockIdx.y;
    if (gridDim.x > kGroupM) {
        const uint32_t per = kGroupM * gridDim.y;
        const uint32_t lin = blockIdx.y * gridDim.x + blockIdx.x;
        const uint32_t first = (lin / per) * kGroupM, r = lin % per;
        const uint32_t gm = min(gridDim.x - first, kGroupM);
        bm = first + r % gm;
        bn = r / gm;
    }
    const uint32_t m0 = bm * kPBM, n0 = bn * kPBN, nabs = p.c0 + n0;
    const uint32_t Kb = K / 2u, nst = K / kInStage, ngr = K / G;   // bytes a row, stages (even), groups
    const uint32_t mat = (p.mats == 2u && nabs >= p.N / 2u) ? 1u : 0u;
    const uint8_t* const A = p.A + (size_t)mat * M * Kb;
    const float* const Sa = p.Sa + (size_t)mat * M * ngr;

    const uint32_t sr = tid / 2u, sc = (tid % 2u) * 32u;
    const uint8_t* const asrc = A + (size_t)min(m0 + sr, M - 1u) * Kb + sc;
    // the scales: G 64, two threads a row (one group each); G 128, the A8 tile's row tid % 128
    const uint32_t s_row = GPS == 2u ? tid / 2u : tid % kPBM, s_g = GPS == 2u ? tid % 2u : 0u;
    const float* const ssrc = Sa + (size_t)min(m0 + s_row, M - 1u) * ngr + s_g;
    const uint32_t wt0 = n0 / 16u + ww * kPTW;
    const uint8_t* const wsrc = p.W + (size_t)wt0 * nst * kTileBytes + lane * kLaneBytes;
    const uint32_t arow = wa * kPTA * 16u;

    static_assert(DB == 1 || (DB == 2 && GPS == 2 && FOLD != kFoldNone), "two sets: one a group of a stage");
    f8v raws[DB][kPTW][kPTA], out[kPTW][kPTA];
    float corr[kPTA];
#pragma unroll
    for (uint32_t i = 0; i < kPTW; ++i)
#pragma unroll
        for (uint32_t j = 0; j < kPTA; ++j) {
            out[i][j] = acc_zero();
#pragma unroll
            for (uint32_t d = 0; d < DB; ++d) raws[d][i][j] = acc_zero();
        }
#pragma unroll
    for (uint32_t j = 0; j < kPTA; ++j) corr[j] = 0.0f;
    const f8v init = (FOLD == kFoldBias || FOLD == kFoldSub) ? __builtin_bit_cast(f8v, (i8v)(kRbBias)) : acc_zero();

    Stage8 pa = stage8_load(asrc, true);
    Stage8 w0[kPTW], w1[kPTW];
#pragma unroll
    for (uint32_t i = 0; i < kPTW; ++i) w0[i] = stage8_load(wsrc + (size_t)i * nst * kTileBytes, true);
    float scn = FOLD != kFoldNone ? ssrc[0] : 0.0f;

    auto fold = [&](uint32_t gi, const float* __restrict__ sbuf, f8v (&raw)[kPTW][kPTA]) {
        if constexpr (FOLD == kFoldBias) {
            if (RBF == 1u || (gi % RBF == 0u && gi)) {   // the last RBF groups' bias, before this fold (RBF 1: no branch)
#pragma unroll
                for (uint32_t i = 0; i < kPTW; ++i)
#pragma unroll
                    for (uint32_t j = 0; j < kPTA; ++j)
#pragma unroll
                        for (uint32_t t = 0; t < 8; ++t) out[i][j][t] = __builtin_fmaf(-kRbBiasF, corr[j], out[i][j][t]);
#pragma unroll
                for (uint32_t j = 0; j < kPTA; ++j) corr[j] = 0.0f;
            }
        }
#pragma unroll
        for (uint32_t j = 0; j < kPTA; ++j) {
            const float as = sbuf[arow + j * 16u + frag_c(lane)];
            if constexpr (FOLD == kFoldBias) corr[j] += as;
#pragma unroll
            for (uint32_t i = 0; i < kPTW; ++i) {
                // whole-vector bit casts only: this compiler reads an ext_vector element's bit cast from element 0
                // (TWOPASS.md, card results)
                if constexpr (FOLD == kFoldBias) {
#pragma unroll
                    for (uint32_t t = 0; t < 8; ++t) out[i][j][t] = __builtin_fmaf(raw[i][j][t], as, out[i][j][t]);
                } else if constexpr (FOLD == kFoldSub) {
#pragma unroll
                    for (uint32_t t = 0; t < 8; ++t) out[i][j][t] = __builtin_fmaf(raw[i][j][t] - kRbBiasF, as, out[i][j][t]);
                } else if constexpr (FOLD == kFoldCvt) {
                    const i8v r = __builtin_bit_cast(i8v, raw[i][j]);
#pragma unroll
                    for (uint32_t t = 0; t < 8; ++t) out[i][j][t] = __builtin_fmaf((float)r[t], as, out[i][j][t]);
                } else {   // kFoldInt
                    const i8v r = __builtin_bit_cast(i8v, raw[i][j]);
                    i8v o = __builtin_bit_cast(i8v, out[i][j]);
                    const int c = __builtin_bit_cast(int, as);
#pragma unroll
                    for (uint32_t t = 0; t < 8; ++t) o[t] += __mul24(r[t], c);
                    out[i][j] = __builtin_bit_cast(f8v, o);
                }
            }
        }
    };

    auto stage = [&](uint32_t hs, Stage8 (&cur)[kPTW], Stage8 (&nxt)[kPTW]) {
        const uint32_t b = hs % 2u;
        stage8_store<kPFK>(s_a[b], sr, sc, pa);
        if constexpr (FOLD != kFoldNone) s_as[b][s_g][s_row] = scn;
        lds_barrier();
        const uint32_t c1 = min((hs + 1u) * kPFK, Kb - kPFK);
        pa = stage8_load(asrc + c1, true);
#pragma unroll
        for (uint32_t i = 0; i < kPTW; ++i)
            nxt[i] = stage8_load(wsrc + ((size_t)i * nst + c1 / kSuperK) * kTileBytes, true);
        if constexpr (FOLD != kFoldNone) scn = ssrc[min(hs + 1u, nst - 1u) * GPS];
#pragma unroll
        for (uint32_t ks = 0; ks < kPFK / kK; ++ks) {
            i2v bf[kPTA];
#pragma unroll
            for (uint32_t j = 0; j < kPTA; ++j) bf[j] = frag<kPFK>(s_a[b], arow + j * 16u, ks * kK, lane);
#pragma unroll
            for (uint32_t i = 0; i < kPTW; ++i) {
                const i2v af = frag_of(cur[i], ks);
                f8v (&raw)[kPTW][kPTA] = raws[(ks / KSG) % DB];
#pragma unroll
                for (uint32_t j = 0; j < kPTA; ++j) {
                    if constexpr (FOLD == kFoldNone) raw[i][j] = mma4(af, bf[j], raw[i][j]);
                    else raw[i][j] = mma4(af, bf[j], ks % KSG == 0u ? init : raw[i][j]);
                }
            }
            if constexpr (FOLD != kFoldNone)
                if (ks % KSG == KSG - 1u) fold(hs * GPS + ks / KSG, s_as[b][ks / KSG], raws[(ks / KSG) % DB]);
        }
    };

    for (uint32_t hs = 0; hs < nst; hs += 2u) {
        stage(hs, w0, w1);
        stage(hs + 1u, w1, w0);
    }

    // ---- EXL3's store, as the A8 tile's (slot t of tile i: weight row n0 + 32 ww + 16 i + 8 h + t, activation row
    // m0 + arow + 16 j + (lane & 15)), after the fold's own last step; then + 64 R[m] at the block's row 0.
    const float sgn_h = (lane & 16u) ? -1.0f : 1.0f;
    float* const xs = (float*)&s_a[0][0];   // [kPWA][kPWW][kPTW][32 lanes][8]
    const float* const Ra = p.Ra + (size_t)mat * M;
    lds_barrier();                          // every wave is past its last staged-tile read
#pragma unroll
    for (uint32_t j = 0; j < kPTA; ++j) {
        const uint32_t m = m0 + arow + j * 16u + frag_c(lane), mc = min(m, M - 1u);
        float u = 1.0f;
        if constexpr (FOLD == kFoldInt) u = p.Ua[(size_t)mat * M + mc];
#pragma unroll
        for (uint32_t i = 0; i < kPTW; ++i) {
            f8v& v = out[i][j];
            if constexpr (FOLD == kFoldInt || FOLD == kFoldNone) {
                const i8v r = __builtin_bit_cast(i8v, FOLD == kFoldInt ? out[i][j] : raws[0][i][j]);
#pragma unroll
                for (uint32_t t = 0; t < 8; ++t) v[t] = FOLD == kFoldInt ? (float)r[t] * u : (float)r[t];
            }
#pragma unroll
            for (uint32_t t = 0; t < 8; ++t)
                if constexpr (FOLD == kFoldBias) v[t] = __builtin_fmaf(-kRbBiasF, corr[j], v[t]);
#pragma unroll
            for (uint32_t s = 1; s < 8; s <<= 1)   // bits 0-2: the slot
#pragma unroll
                for (uint32_t t = 0; t < 8; ++t)
                    if (!(t & s)) {
                        const float a = v[t], b = v[t + s];
                        v[t] = a + b;
                        v[t + s] = a - b;
                    }
#pragma unroll
            for (uint32_t t = 0; t < 8; ++t) v[t] = __builtin_fmaf(v[t], sgn_h, x16(v[t]));   // bit 3: lane ^ 16
        }
#pragma unroll
        for (uint32_t t = 0; t < 8; ++t) {   // bit 4: the wave's two tiles
            const float a = out[0][j][t], b = out[1][j][t];
            out[0][j][t] = a + b;
            out[1][j][t] = a - b;
        }
#pragma unroll
        for (uint32_t i = 0; i < kPTW; ++i) {
            float* const d = xs + (((wa * kPWW + ww) * kPTW + i) * kWave + lane) * 8u;
            *(f4v*)d = (f4v){ out[i][j][0], out[i][j][1], out[i][j][2], out[i][j][3] };
            *(f4v*)(d + 4) = (f4v){ out[i][j][4], out[i][j][5], out[i][j][6], out[i][j][7] };
        }
        lds_barrier();
        const float rm = Ra[mc];
#pragma unroll
        for (uint32_t i = 0; i < kPTW; ++i) {
            float r[8];
#pragma unroll
            for (uint32_t t = 0; t < 8; ++t) r[t] = 0.0f;
#pragma unroll
            for (uint32_t w2 = 0; w2 < kPWW; ++w2) {   // bits 5-6: the four weight waves, summed in wave order
                const float sg = (__builtin_popcount(ww & w2) & 1) ? -1.0f : 1.0f;
                const float* const s = xs + (((wa * kPWW + w2) * kPTW + i) * kWave + lane) * 8u;
                const f4v a = *(const f4v*)s, b = *(const f4v*)(s + 4);
#pragma unroll
                for (uint32_t t = 0; t < 4; ++t) {
                    r[t] = __builtin_fmaf(sg, a[t], r[t]);
                    r[4 + t] = __builtin_fmaf(sg, b[t], r[4 + t]);
                }
            }
            if (i == 0u && ww == 0u && lane < 16u) r[0] = __builtin_fmaf(64.0f, rm, r[0]);   // the half step
            if (m < M) exl3_store(p, m, nabs + (ww * kPTW + i) * 16u + acc_row(lane, 0), r);
        }
        lds_barrier();   // the exchange is rewritten for the next j
    }
}

}  // namespace exl3i_4a4
