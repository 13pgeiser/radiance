// r4d_fused_quant_fp8.hip - producers that already hold an activation row in registers, fused with
// r4d_quant_act_fp8's per-(row, 128) E4M3 quantisation.
//
// The fp8a8 GEMMs need a quantised activation before every linear (`activation_scheme: dynamic`,
// so no shipped scale). A decode step issues ~300 quantisers; each costs a launch, a grid fill and
// a second pass over a row another kernel just had in registers, not bandwidth. Fused producers:
//
//   rmsnorm -> quant   the input of every attention, GDN and MLP linear
//   silu_mul -> quant  down_proj's input
//
// A GEMM output feeding the next linear stays a separate launch. The int8 path has the same fusion
// (r4d_rmsnorm_had_quant_i8, r4d_gated_had_quant_i8), where the rotation is required to survive one
// scale per row; a 128-wide block scale does not need it.
//
// Bit-identical to the unfused pair it replaces (generated text is compared byte for byte across
// builds). The pair writes a bf16 norm output and the quantiser reads it back, so amax and codes
// are taken over bf16-rounded values; these kernels round to bf16 first and quantise the
// round-tripped float.
//
// The norm re-reads its row for the second pass, with or without the residual. Unlike
// r4d_rmsnorm_had_quant_i8 (which normalises the f32 sum), the sum is rounded to bf16 and stored
// first, matching `add` writing a bf16 residual that `rmsnorm` reads back; the re-read is L1-hot.
//
// The `_r32` forms (rmsnorm_had_quant_i8g_r32, ar_rmsnorm_had_quant_i8g_r32) are the exception, and
// are not the pair's bytes by design: the residual stream also lives in an f32 copy (`res32`, the
// kernels' `sh`), the sum accumulates there unrounded, `res` receives its bf16 rounding for every
// other reader, and the norm is taken of the f32 value. A norm without a residual (a model's first
// block) seeds the copy from its input.
//
// So is gated_had_quant_i8g_f32, the rotated gated product with its int8 codes taken of the f32
// product instead of its bf16 rounding (`out_bf16` still receives the rounding), and
// gated_had_quant_i8g_f32in, the same over an f32 gate_up (an f32 GEMM output, gemm_nt_q_f32).
//
// The residual may alias `out_bf16`, and every caller here does so: a block reads the previous
// block's delta from the shared `h` buffer and writes its norm output back into it. Pass one reads
// every `x` element before the block_sum barrier and pass two writes `y` after it, so they never
// race.
//
// `wadd` is added to every gain in f32 (see r4d_rmsnorm_had_quant_i8): Qwen3.5's GemmaRMSNorm uses
// a zero-centred gamma, and forming `1 + w` in bf16 is a systematic 0.3% error. Pass 0 for a plain
// RMS norm.
//
// Returns a negative code rather than throwing, for the reason given in r4d_gemm_fp8a8.hip.

#include "r4d.h"
#include "r4d_ar_seq.h"   // the all-reduce sequence step the fused all-reduce + norm takes
#include "r4d_fp8_args.h"
#include "r4d_emit.h"
#include "r4d_common.h"   // r4d_act_threads: the workgroup width, shared with the int8 path
#include "r4d_fwht.h"     // the in-register rotation the `_had_` forms put before the absmax
#include "r4d_q8.h"       // the 8-bit codes: E4M3, or int8 for an int8 trunk linear

#include <stdlib.h>       // getenv: RADIANCE_QF32 (qf32_env)

namespace {

constexpr uint32_t kWave = 32;
constexpr uint32_t kGroup = 128;

__device__ __forceinline__ float bf2f(uint16_t h) { return __uint_as_float((uint32_t)h << 16); }

// Round-to-nearest-even, as every bf16 store in this library rounds.
__device__ __forceinline__ uint16_t f2bf(float f) {
    const uint32_t u = __float_as_uint(f);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

// Both reductions use DPP and permlanex16 (r4d_xor_lane, r4d_wave_sum) rather than `__shfl_xor`,
// which gfx1201 lowers to ds_bpermute_b32, an LDS round trip per stage. Same partners in the same
// order, so the same bits.
__device__ __forceinline__ float wave_max(float v) {
    v = fmaxf(v, r4d_xor_lane<16>(v));
    v = fmaxf(v, r4d_xor_lane<8>(v));
    v = fmaxf(v, r4d_xor_lane<4>(v));
    v = fmaxf(v, r4d_xor_lane<2>(v));
    v = fmaxf(v, r4d_xor_lane<1>(v));
    return v;
}

template <uint32_t NW>
__device__ __forceinline__ float block_sum(float v, float* lds) {
    v = r4d_wave_sum(v);
    const uint32_t lane = threadIdx.x & (kWave - 1), wave = threadIdx.x / kWave;
    if (lane == 0) lds[wave] = v;
    __syncthreads();
    float s = 0.0f;
#pragma unroll
    for (uint32_t w = 0; w < NW; ++w) s += lds[w];
    return s;
}

// A row's sum of squares in the standalone norm's partition (kR4dSumLanes, r4d_common.h): lane
// v < 256 adds columns v, v + 256, ... of `row` in order and the lanes past it add nothing, so a
// row's bits do not depend on the block's width. When the block's threads stored `row`, the
// caller issues the barrier first, as add_rmsnorm does.
__device__ __forceinline__ float lanes_sumsq(const uint16_t* row, uint32_t n) {
    return r4d_lanes_sumsq(row, n, [](uint16_t h) { return bf2f(h); });
}
__device__ __forceinline__ float lanes_sumsq(const float* row, uint32_t n) {   // the `_r32` forms'
    return r4d_lanes_sumsq(row, n, [](float f) { return f; });
}

// Quantise one 128-column group from the four bf16-rounded values a lane owns. The clamp in
// q8_pack4 is required (see r4d_q8.h): v_cvt_pk_fp8_f32 returns NaN out of range, and
// `amax * (1/scale)` can land an ulp above 448.
//
// I8 writes int8 codes at amax / 127 instead (r4d_q8.h), the same codes quant_act_i8g produces.
//
// The int8 variants of r4d_quant_act_fp8.hip's rotated quantiser, so a fused producer writes the
// bytes its standalone twin would (I8 only): AG32 (had_quant_act_i8g32) one scale per 32 columns,
// the amax of the eight lanes that own them, four a group at s[s_row + 4 kb + lane / 8]; LO 1
// (i8g32x2, with AG32) each value's residual as a second int8 code at s / 254, in [n, 2n) of the row,
// its scales 4 nkb on, or (i8gx2, without AG32) at a scale per 128, nkb on; LO 2 (i8g32r4 / i8gr4) the residual
// in four bits at s / 16, two a byte in
// [n, n + n/2) of the row in q8_r4_byte's order, its scale implied. `kb` is the 128-column group.
template <bool I8 = false, bool AG32 = false, int LO = 0>
__device__ __forceinline__ void quant_group(const float v[4], float* __restrict__ s,
                                            uint8_t* __restrict__ q, size_t s_row, uint32_t kb,
                                            uint32_t nkb, uint32_t c0, uint32_t n, uint32_t lane) {
    static_assert((!AG32 && !LO) || I8, "the 32-column and residual forms are the int8 quantiser's");
    float m = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    if constexpr (AG32) {
        m = fmaxf(m, r4d_xor_lane<4>(m));
        m = fmaxf(m, r4d_xor_lane<2>(m));
        m = fmaxf(m, r4d_xor_lane<1>(m));
    } else {
        m = wave_max(m);
    }
    const float sc = m > 0.0f ? m * (1.0f / q8_top<I8>()) : 1.0f;
    if constexpr (AG32) {
        if ((lane & 7u) == 0u) {
            s[s_row + kb * 4u + lane / 8u] = sc;
            if constexpr (LO == 1) s[s_row + nkb * 4u + kb * 4u + lane / 8u] = sc * (1.0f / 254.0f);
        }
    } else {
        if (lane == 0) {
            s[s_row + kb] = sc;
            if constexpr (LO == 1) s[s_row + nkb + kb] = sc * (1.0f / 254.0f);
        }
    }
    const float inv = 1.0f / sc;
    const uint32_t pk = q8_pack4<I8>(v[0], v[1], v[2], v[3], inv);
    // A ragged last group is written zero-padded, as in r4d_quant_act_fp8; the caller owns `n`
    // rounded up to 4 bytes of `q`.
    if (c0 < n) *(uint32_t*)(q + c0) = pk;
    if constexpr (LO != 0) {   /* the residual, as r4d_quant_act_fp8.hip's TWO / R4 forms */
        uint32_t lo = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float t = v[j] * inv;
            const int c = (int)rintf(fminf(fmaxf(t, -127.0f), 127.0f));
            if constexpr (LO == 1) {
                const int l = (int)rintf(fminf(fmaxf((t - (float)c) * 254.0f, -127.0f), 127.0f));
                lo |= ((uint32_t)l & 0xFFu) << (8 * j);
            } else {
                const int l = (int)rintf(fminf(fmaxf((t - (float)c) * 16.0f, -8.0f), 7.0f));
                lo |= ((uint32_t)l & 0xFu) << (4 * j);
            }
        }
        if (c0 < n) {
            if constexpr (LO == 1) *(uint32_t*)(q + n + c0) = lo;
            else *(uint16_t*)(q + n + (kb * kGroup + (lane / 8u) * 32u) / 2u + q8_r4_byte((lane % 8u) * 4u)) = (uint16_t)lo;
        }
    }
}

// Pass two of every norm kernel here: each wave takes a 128-column group and each lane four
// consecutive columns, so the group's amax is a wave reduction and the store a single dword. `nr`
// is the row the norm is taken of, already in memory (see the bit-identity note above). Shared so
// the fused all-reduce cannot drift from the standalone norm.
//
// HI8 is had_quant_act_i8g's form (the `_had_quant_i8g` ops): the width-128 Hadamard between the
// bf16-rounded norm output and the absmax, then int8 codes, as gated_quant_fp8_kernel's ROT and I8
// together. r4d_quant_act_fp8's kernel has the same mapping, rotation and rounding, so the codes
// are the norm + had_quant_act_i8g pair's bytes. `y` still receives the unrotated norm output.
// The launchers require n % 128 == 0, so no rotated group contains padding.
//
// `qf32 & 1` (the `_r32` ops' `f32 & 1`, or RADIANCE_QF32=1 on the plain ones, an experiment):
// the codes are taken of the f32 norm output instead of its bf16 rounding; `y` still receives the
// bf16. Not the unfused pair's bytes, so off by default.
//
// `shr` (the `_r32` forms): the row is read from the residual stream's f32 copy instead of `nr`.
template <bool WF32, uint32_t THR, bool HI8 = false, bool AG32 = false, int LO = 0>
__device__ __forceinline__ void norm_quant_row(
    const uint16_t* __restrict__ nr, const void* __restrict__ w, uint16_t* __restrict__ yr,
    uint8_t* __restrict__ qr, float* __restrict__ s, size_t s_row, uint32_t n, uint32_t nkb,
    float rs, float wadd, uint32_t qf32, const float* __restrict__ shr = nullptr) {
    const uint32_t lane = threadIdx.x & (kWave - 1), wave = threadIdx.x / kWave;
    for (uint32_t kb = wave; kb < nkb; kb += THR / kWave) {
        const uint32_t c0 = kb * kGroup + lane * 4u;
        float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        // One branch for all four columns: every launcher requires n % 4 == 0, so a lane's columns
        // are all in or all out. Per-column guards would serialise the loads.
        if (c0 < n) {
            float g[4];
            float x[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                g[j] = WF32 ? ((const float*)w)[c0 + j] : bf2f(((const uint16_t*)w)[c0 + j]);
                x[j] = shr ? shr[c0 + j] : bf2f(nr[c0 + j]);
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                // The bf16 round trip is deliberate: the unfused quantiser reads these bytes.
                const float f = x[j] * rs * (g[j] + wadd);
                const uint16_t h = f2bf(f);
                if (yr) yr[c0 + j] = h;
                v[j] = (qf32 & 1u) ? f : bf2f(h);
            }
        }
        if constexpr (HI8) r4d_fwht_wave<(int)kGroup>(v, (int)lane);
        quant_group<HI8, AG32, LO>(v, s, qr, s_row, kb, nkb, c0, n, lane);
    }
}

// ---------------------------------------------------------------------------- rmsnorm -> quant
// One block per row. Pass one is the block-wide sum of squares; pass two is norm_quant_row.
template <bool WF32, bool RES, uint32_t THR, bool HI8 = false, bool AG32 = false, int LO = 0>
__global__ __launch_bounds__(THR) void rmsnorm_quant_fp8_kernel(
    const uint16_t* __restrict__ x, uint16_t* __restrict__ res, const void* __restrict__ w,
    uint16_t* __restrict__ y, uint8_t* __restrict__ q, float* __restrict__ s, uint32_t n,
    uint32_t nkb, float eps, float wadd, uint32_t x_ld, uint32_t r_ld, uint32_t y_ld,
    uint32_t q_ld, uint32_t s_ld, uint32_t qf32, float* __restrict__ sh) {
    __shared__ float lds[THR / kWave];
    const uint32_t row = blockIdx.x;
    const uint16_t* __restrict__ xr = x + (size_t)row * x_ld;
    uint16_t* __restrict__ rr = RES ? res + (size_t)row * r_ld : nullptr;
    // The norm is taken of the residual when there is one, else of the input.
    const uint16_t* __restrict__ nr = RES ? rr : xr;
    // The `_r32` forms: the residual stream's f32 copy, [rows][n]. With a residual the sum is kept
    // there unrounded (the bf16 `res` still gets its rounding, for every other reader); without one
    // (the first block's norm) the input seeds it.
    float* __restrict__ shr = sh ? sh + (size_t)row * n : nullptr;

    // Four strides are loaded before any is used, avoiding one round trip per stride. A stride past
    // the row reloads this thread's first column and is skipped below. At 256 threads the sum is
    // folded in that loop, whose order is kR4dSumLanes' partition; a wider block folds the stored
    // row in lanes_sumsq behind a barrier.
    constexpr uint32_t kU = 4;
    float ss = 0.0f;
    for (uint32_t i0 = threadIdx.x; i0 < n; i0 += kU * THR) {
        uint16_t xa[kU], ra[kU];
#pragma unroll
        for (uint32_t u = 0; u < kU; ++u) {
            const uint32_t i = i0 + u * THR < n ? i0 + u * THR : i0;
            xa[u] = xr[i];
            if (RES) ra[u] = rr[i];
        }
#pragma unroll
        for (uint32_t u = 0; u < kU; ++u) {
            const uint32_t i = i0 + u * THR;
            if (i < n) {
                float v;
                if (RES) {
                    if (shr) {
                        const float f = shr[i] + bf2f(xa[u]);
                        shr[i] = f;
                        rr[i] = f2bf(f);
                        v = f;
                    } else {
                        const uint16_t h = f2bf(bf2f(ra[u]) + bf2f(xa[u]));
                        rr[i] = h;
                        v = bf2f(h);
                    }
                } else {
                    v = bf2f(xa[u]);
                    if (shr) shr[i] = v;
                }
                if constexpr (THR == kR4dSumLanes) ss += v * v;
                else (void)v;
            }
        }
    }
    if constexpr (THR != kR4dSumLanes) {
        if (RES || shr) __syncthreads();   // the residual row, stored across the block's threads
        ss = shr ? lanes_sumsq((const float*)shr, n) : lanes_sumsq(nr, n);
    }
    const float rs = rsqrtf(block_sum<THR / kWave>(ss, lds) / (float)n + eps);

    norm_quant_row<WF32, THR, HI8, AG32, LO>(nr, w, y ? y + (size_t)row * y_ld : nullptr,
                                             q + (size_t)row * q_ld, s, (size_t)row * s_ld, n, nkb, rs, wadd,
                                             qf32, shr);
}

// ---------------------------------------------------------------------------- gate -> quant
// silu(gate) * up or sigmoid(gate) * up, then the same quantiser. No row reduction, so no first
// pass and no barrier: one wave per group.
//
// ROT inserts the width-128 Hadamard between the product and the absmax, in registers, since this
// mapping (one wave per group, four values per lane) is r4d_fwht_wave<128>'s. `y` still receives
// the unrotated product: it is for a bf16 consumer, and the rotation belongs to the quantised pair
// only.
//
// The launcher sizes the workgroup to the row's groups (capped at r4d_act_threads' width) and the
// kernel reads the width from blockDim, so a narrow row does not leave most waves idle.
//
// `qf32 & 1` (gated_had_quant_i8g_f32, or RADIANCE_QF32=1 on the other entry points): the codes are
// taken of the f32 product instead of its bf16 rounding, as norm_quant_row's; `y` still receives
// the bf16.
//
// GT float (gated_had_quant_i8g_f32in, always with `qf32` 1): the gate and up halves are f32, an
// f32 gate_up GEMM's output (gemm_nt_q_f32), read as they are where the bf16 form widens its bf16
// values; the rest is the bf16 form's. On bf16-representable inputs, its bytes.
__device__ __forceinline__ float gu_val(uint16_t h) { return bf2f(h); }
__device__ __forceinline__ float gu_val(float f) { return f; }
template <int ACT, bool ROT = false, bool I8 = false, bool AG32 = false, int LO = 0, class GT = uint16_t>
__global__ __launch_bounds__(1024) void gated_quant_fp8_kernel(
    const GT* __restrict__ gu, uint16_t* __restrict__ y, uint8_t* __restrict__ q,
    float* __restrict__ s, uint32_t n, uint32_t nkb, uint32_t gu_ld, uint32_t y_ld,
    uint32_t q_ld, uint32_t s_ld, uint32_t qf32) {
    const uint32_t row = blockIdx.x;
    const uint32_t lane = threadIdx.x & (kWave - 1), wave = threadIdx.x / kWave;
    const GT* __restrict__ gr = gu + (size_t)row * gu_ld;
    uint16_t* __restrict__ yr = y ? y + (size_t)row * y_ld : nullptr;
    uint8_t*  __restrict__ qr = q + (size_t)row * q_ld;

    for (uint32_t kb = wave; kb < nkb; kb += blockDim.x / kWave) {
        const uint32_t c0 = kb * kGroup + lane * 4u;
        float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        // One branch for all four columns; see norm_quant_row.
        if (c0 < n) {
            GT gb[4], ub[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                gb[j] = gr[c0 + j];
                ub[j] = gr[n + c0 + j];
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float g = gu_val(gb[j]);
                const float a = ACT == 0 ? g / (1.0f + expf(-g)) : 1.0f / (1.0f + expf(-g));
                const float f = a * gu_val(ub[j]);
                const uint16_t h = f2bf(f);
                if (yr) yr[c0 + j] = h;
                v[j] = (qf32 & 1u) ? f : bf2f(h);   // qf32: see norm_quant_row
            }
        }
        // The rotated launcher requires n % 128 == 0, so no rotated group contains padding.
        if constexpr (ROT) r4d_fwht_wave<(int)kGroup>(v, (int)lane);
        quant_group<I8, AG32, LO>(v, s, qr, (size_t)row * s_ld, kb, nkb, c0, n, lane);
    }
}

// -------------------------------------------------- gate . x -> quant, two source buffers
//
// The same epilogue with the gate in a separate buffer. For gated attention, `x` is the attention
// output [T, n_head * head_dim] and the gate is a column slice of the [q|gate] projection,
// [T * n_head, 2 * head_dim] with the gate half at `g_off`. A row is a (token, head) pair: `x` is
// then contiguous, the gate a fixed stride apart, and the scale plane [T * n_head, head_dim / 128]
// is byte-identical to the [T, n_head * head_dim / 128] the out projection reads. Replaces three
// launches (sigmoid, multiply, quantise) per attention layer.
//
// ACT 2 is the product with no activation: the unfused pair is `mul` then the quantiser, so the
// gate is not rounded on its own and the product is rounded once, as mul_bf16 does.
template <int ACT, bool I8 = false>
__global__ __launch_bounds__(1024) void gate_quant_fp8_kernel(
    const uint16_t* __restrict__ g, const uint16_t* __restrict__ x, uint16_t* __restrict__ y,
    uint8_t* __restrict__ q, float* __restrict__ s, uint32_t n, uint32_t nkb, uint32_t g_ld,
    uint32_t x_ld, uint32_t y_ld, uint32_t q_ld, uint32_t s_ld) {
    const uint32_t row = blockIdx.x;
    const uint32_t lane = threadIdx.x & (kWave - 1), wave = threadIdx.x / kWave;
    const uint16_t* __restrict__ gr = g + (size_t)row * g_ld;
    const uint16_t* __restrict__ xr = x + (size_t)row * x_ld;
    uint16_t* __restrict__ yr = y ? y + (size_t)row * y_ld : nullptr;
    uint8_t*  __restrict__ qr = q + (size_t)row * q_ld;

    for (uint32_t kb = wave; kb < nkb; kb += blockDim.x / kWave) {
        const uint32_t c0 = kb * kGroup + lane * 4u;
        float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        // One branch for all four columns; see norm_quant_row.
        if (c0 < n) {
            uint16_t gb[4], xb[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                gb[j] = gr[c0 + j];
                xb[j] = xr[c0 + j];
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint16_t h;
                if (ACT == 2) {
                    h = f2bf(bf2f(gb[j]) * bf2f(xb[j]));
                } else {
                    const float gv = bf2f(gb[j]);
                    // The activation is rounded to bf16 before the multiply, unlike gated_quant_fp8:
                    // the unfused reference here is `sigmoid` then `mul` with a bf16 buffer between
                    // them (silu_mul_bf16 keeps f32). Skipping the round trip changes the output.
                    const uint16_t ab =
                        f2bf(ACT == 0 ? gv / (1.0f + expf(-gv)) : 1.0f / (1.0f + expf(-gv)));
                    h = f2bf(bf2f(ab) * bf2f(xb[j]));
                }
                if (yr) yr[c0 + j] = h;
                v[j] = bf2f(h);
            }
        }
        quant_group<I8>(v, s, qr, (size_t)row * s_ld, kb, nkb, c0, n, lane);
    }
}

// -------------------------------------------------------- all-reduce -> rmsnorm -> quant
//
// The same norm with the tensor-parallel all-reduce that always precedes it folded in (o_proj,
// out_proj and down_proj outputs are all-reduced, then normalised). Saves a launch, a dispatch gap
// and a round trip through memory. The int8 path has the same fusion (r4d_ar_ln_had_quant_i8).
//
// Partitioned by row: r4d_ar_oneshot_2rank_exact gives block b a contiguous range of 16B words with
// its own flag and no grid barrier, but a sum of squares needs whole rows. Rows are contiguous, so a
// row range is a word range; both ranks derive it from (M, gridDim.x), keeping the handshake
// per block.
//
// Bit-identical to the pair it replaces. Pass two is norm_quant_row. Pass one reproduces the
// all-reduce's arithmetic (an f32 sum stored as bf16, as in r4d_ar_oneshot_2rank_exact's vadd) and
// stores it back into `x`, as the replaced kernel did, so other readers of `x` see the same bytes.
// Both sum the squares in the standalone norm's partition (lanes_sumsq).
//
// Both wires are served. Above --tp-wire-min-kb the message is sent 6-bit rotated; a step carries
// n_seq * (1 + n_spec) rows, so it crosses that floor from the second concurrent sequence on, and
// an exact-wire-only fusion would rarely apply.
//
// The compressed wire is r4d_ar_oneshot_2rank_wht6's format (orthonormal Walsh-Hadamard over 64,
// amax-scaled, 6 uniform bits plus a bf16 scale) packed in chunks of 512 elements instead of 2048.
// Rotation and amax close over a 64-element group, so the bytes are identical; the chunk size only
// sets ownership. A chunk may not straddle a row (both ranks must agree on a block's bytes), and a
// wave owns a whole chunk, so a smaller chunk employs more waves (see r4d_ar_ln_had_quant_i8.hip).
// A row of whole 64-element groups that is not whole chunks (TranslateGemma's 5376 = 10.5 chunks)
// ends in a partial chunk: its missing groups go out as zeros and are not stored back. Every real
// group is the same 64 elements as in the flat message, so its bytes, and the sum, are the
// standalone wire's; with whole chunks the mapping is the flat one.
//
// The reduced row goes back to global `x`, not LDS: unlike the int8 twin this norm needs no
// in-place rotation, and pass two re-reads the row L1-hot as the standalone norm does.
//
// This rank's own packed half also goes to global, in the standalone kernel's side buffer
// (`loc_pack`). LDS (64 KiB) holds only ~15 rows of ~4 KiB packed halves at n = 5120, while one op
// serves M = 8 through a 2048-row prefill chunk; a refused launch would abort the step. The side
// buffer costs 0.75 bytes per element, written and read back from L2.
#define R4D_ARQ_SPIN_MAX 4000000000ULL

#define ARQ_GROUP 64
#define ARQ_BITS 6
#define ARQ_EPL 8
#define ARQ_LPG (ARQ_GROUP / ARQ_EPL)                    /* 8 lanes span one group */
#define ARQ_WV 32
#define ARQ_GPW (ARQ_WV * ARQ_EPL / ARQ_GROUP)           /* 4 groups a wave-iteration */
#define ARQ_CG 8                                         /* groups a chunk */
#define ARQ_CE (ARQ_CG * ARQ_GROUP)                      /* 512 elements a chunk */
#define ARQ_ITERS (ARQ_CE / (ARQ_WV * ARQ_EPL))          /* 2 iterations to cover a chunk */
#define ARQ_NWORD (ARQ_ITERS * ARQ_EPL * ARQ_BITS / 32)  /* 3 dwords a lane holds for a chunk */
#define ARQ_CBYTES (ARQ_CE * ARQ_BITS / 8)               /* 384 wire bytes a chunk */
#define ARQ_QMAX ((1 << (ARQ_BITS - 1)) - 1)
#define ARQ_QMIN (-(1 << (ARQ_BITS - 1)))
#define ARQ_MASK ((1u << ARQ_BITS) - 1u)

// `lo ? (v + o) : (o - v)` written as `o + (lo ? v : -v)`: the sign flip is one XOR with a mask
// uniform over the stage, removing the select. Bit-identical, since IEEE negation is exact.
template <int M>
__device__ __forceinline__ void arq_xstage(float* v, int lig) {
    const unsigned int sm = (lig & M) ? 0x80000000u : 0u;
#pragma unroll
    for (int i = 0; i < ARQ_EPL; ++i) {
        const float o = r4d_xor_lane<M>(v[i]);
        v[i] = __int_as_float(__float_as_int(v[i]) ^ sm) + o;
    }
}

// Orthonormal Walsh-Hadamard over one group; its own inverse, so this also undoes it.
__device__ __forceinline__ void arq_wht(float* v, int lig) {
    static_assert(ARQ_LPG == 8, "the cross-lane stages are unrolled for a group of 8 lanes");
#pragma unroll
    for (int h = 1; h < ARQ_EPL; h <<= 1)
#pragma unroll
        for (int i = 0; i < ARQ_EPL; ++i)
            if ((i & h) == 0) { const float a = v[i], c = v[i ^ h]; v[i] = a + c; v[i ^ h] = a - c; }
    arq_xstage<1>(v, lig);
    arq_xstage<2>(v, lig);
    arq_xstage<4>(v, lig);
    const float nrm = rsqrtf((float)ARQ_GROUP);
#pragma unroll
    for (int i = 0; i < ARQ_EPL; ++i) v[i] *= nrm;
}

__device__ __forceinline__ void arq_store_rel(unsigned int* p, unsigned int v) {
    __hip_atomic_store(p, v, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}
__device__ __forceinline__ unsigned int arq_load_acq(const unsigned int* p) {
    return __hip_atomic_load(p, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
}

// POST: a sandwich-norm junction (Gemma 3): the reduced sum is post-normed against `wp` before the
// residual add, `v = bf16(sum * s1 * (wp + wadd))` with s1 the sum's own rms, as rmsnorm_quant_i8's
// POST computes it. `x` still receives the reduced sum. Either wire (the compressed one has already
// stored the sum into `x`); a residual only.
//
// HI8: ar_rmsnorm_had_quant_i8g, pass two in norm_quant_row's rotated int8 form. The reduction and
// the norm are untouched, so `x`, the residual and `y` are ar_rmsnorm_quant_fp8's bytes.
// `sh` (ar_rmsnorm_had_quant_i8g_r32, not with POST): the residual stream's f32 copy, as in
// rmsnorm_quant_fp8_kernel. `qf32 & 2` adds the pair's f32 sum into it rather than the sum's
// bf16 rounding (`x` still receives the rounding); on the compressed wire the reduced sum exists
// only as stored to `x`, so that rounding is what is added. Without a residual the copy is seeded
// with `x`'s bytes (the embedding's reduction sums disjoint rows, so they are the f32 sum).
// PAD (wire 6 only): the row is whole 64-element groups but not whole chunks, so its last chunk is
// padded and a chunk's elements are found by (row, chunk in row). Without it, for a row of whole
// chunks, the flat chunk index gives the element offset.
template <bool WF32, bool RES, uint32_t THR, int WIRE, bool POST = false, bool HI8 = false,
          bool PAD = false, bool AG32 = false, int LO = 0>
__global__ __launch_bounds__(THR) void ar_rmsnorm_quant_fp8_kernel(
    uint16_t* __restrict__ x, uint16_t* __restrict__ res, const void* __restrict__ w,
    const void* __restrict__ wp,
    uint16_t* __restrict__ y, uint8_t* __restrict__ q, float* __restrict__ s,
    int4* peer_base, const int4* my_base, unsigned int* peer_flags, unsigned int* my_flags,
    unsigned int* seq_ctrs, char* loc_pack, long loc_scale_off, int M, uint32_t n, uint32_t nkb,
    float eps, float wadd, uint32_t r_ld, uint32_t y_ld, uint32_t q_ld, uint32_t s_ld,
    int slot_stride16, int drain, int acq, unsigned int nbw, long stage, uint32_t qf32, float* sh) {
    __shared__ float lds[THR / kWave];
    __shared__ unsigned int s_seq, s_slot;
    const int b = (int)blockIdx.x, nb = (int)gridDim.x;
    const uint32_t tid = threadIdx.x;
    /* Integer arithmetic only, so both ranks land on the same split. */
    const int r0 = (int)(((long)b * M) / nb), r1 = (int)(((long)(b + 1) * M) / nb);
    /* Chunks per row and this block's window into the global chunk numbering, derived identically
     * on both ranks from (M, nb, n). */
    const int cpr = WIRE ? (int)(PAD ? (n + ARQ_CE - 1) / ARQ_CE : n / ARQ_CE) : 0;
    const int gpr = (int)(n / ARQ_GROUP);   /* the real groups a row has; the rest of its last chunk pads */
    (void)gpr;
    const int c00 = r0 * cpr, cpb = (r1 - r0) * cpr;
    const uint32_t lane = tid & (ARQ_WV - 1), wave = tid / ARQ_WV;
    const int lig = (int)(lane & (ARQ_LPG - 1)), gw = (int)(lane / ARQ_LPG);

    r4d_ar_seq_take(seq_ctrs, nbw, s_seq, s_slot);   /* device-resident, replay-safe */
    const unsigned int sq = s_seq;
    int4* const ps = peer_base + (size_t)s_slot * slot_stride16;
    const int4* ms = my_base + (size_t)s_slot * slot_stride16;
    const long md = r4d_archk_md(stage, my_base);   // the host mailbox's VRAM mirror (r4d_ar_seq.h)
    /* The slot is split as in the standalone compressed all-reduce: packed symbols from the base,
     * bf16 group scales from half way up. Group indices are global over the [M][n] message. */
    char* const p_pay = (char*)ps;
    const char* m_pay = (const char*)ms;
    unsigned short* const p_sc =
        (unsigned short*)((char*)ps + (size_t)(slot_stride16 >> 1) * 16);
    const unsigned short* m_sc =
        (const unsigned short*)((const char*)ms + (size_t)(slot_stride16 >> 1) * 16);
    /* This rank's own packed half, laid out like the peer slot (symbols from the base, scales from
     * `loc_scale_off`) and indexed by global chunk and group, so blocks never overlap. */
    unsigned int* const Lpk = (unsigned int*)loc_pack;
    float* const Lsc = (float*)(loc_pack + loc_scale_off);

    unsigned int hck = 0u;   // the push check (r4d_ar_seq.h)
    if constexpr (WIRE == 0) {
        /* Push my rows into the peer's slot. `x` is a tight [M][n] of bf16 (the launcher refuses a
         * pitched one), so a row range is a 16B-word range. */
        const int wpr = (int)(n >> 3);
        const int wend = r1 * wpr;
        const int4* const in4 = (const int4*)x;
        for (int k = r0 * wpr + (int)tid; k < wend; k += (int)THR) {
            const int4 v = in4[k];
            ps[k] = v;
            hck += r4d_archk_u4(v, 4u * (unsigned)k);
        }
    } else {
        /* Rotate, amax, quantise and pack straight into the peer's slot. A wave owns whole chunks,
         * so every lane emits ARQ_NWORD dwords per chunk and the flush is lane-uniform. No group is
         * partial (n is whole groups, a block owns whole rows), so every cross-lane stage is fully
         * active; a group past the row's end (a partial last chunk) packs zeros. */
        for (int ci = (int)wave; ci < cpb; ci += (int)(THR / ARQ_WV)) {
            const int c = c00 + ci;
            unsigned int acc[ARQ_NWORD];
#pragma unroll
            for (int wi = 0; wi < ARQ_NWORD; ++wi) acc[wi] = 0u;
#pragma unroll
            for (int t = 0; t < ARQ_ITERS; ++t) {
                const int g = c * ARQ_CG + t * ARQ_GPW + gw;
                float v[ARQ_EPL];
                if constexpr (PAD) {
                    const int cr = c / cpr, gr = (c - cr * cpr) * ARQ_CG + t * ARQ_GPW + gw;
                    const bool live = gr < gpr;
                    const long off = (long)cr * n + (long)gr * ARQ_GROUP + (long)lig * ARQ_EPL;
#pragma unroll
                    for (int i = 0; i < ARQ_EPL; ++i) v[i] = live ? bf2f(x[off + i]) : 0.0f;
                } else {
                    const long off = (long)g * ARQ_GROUP + (long)lig * ARQ_EPL;
#pragma unroll
                    for (int i = 0; i < ARQ_EPL; ++i) v[i] = bf2f(x[off + i]);
                }
                arq_wht(v, lig);
                float a = 0.0f;
#pragma unroll
                for (int i = 0; i < ARQ_EPL; ++i) a = fmaxf(a, fabsf(v[i]));
                a = fmaxf(a, r4d_xor_lane<1>(a));
                a = fmaxf(a, r4d_xor_lane<2>(a));
                a = fmaxf(a, r4d_xor_lane<4>(a));
                float sc = (a > 0.0f) ? bf2f(f2bf(a * (1.0f / (float)ARQ_QMAX))) : 1.0f;
                if (!(sc > 0.0f)) sc = 1.0f;
                if (lig == 0) {
                    const unsigned short sc16 = (unsigned short)(__float_as_uint(sc) >> 16);
                    p_sc[g] = sc16;
                    Lsc[g] = sc;
                    hck += r4d_archk_mix(sc16, R4D_ARCHK_U16 + (unsigned)g);
                }
                const float inv = 1.0f / sc;
#pragma unroll
                for (int i = 0; i < ARQ_EPL; ++i) {
                    const unsigned int sym = (unsigned int)(
                        min(max((int)rintf(v[i] * inv), ARQ_QMIN), ARQ_QMAX) - ARQ_QMIN);
                    const int bit = (t * ARQ_EPL + i) * ARQ_BITS, wi = bit >> 5, bo = bit & 31;
                    acc[wi] |= sym << bo;
                    if (bo + ARQ_BITS > 32) acc[wi + 1] |= sym >> (32 - bo);
                }
            }
            /* Flush lane-contiguously, widest region first, so each is one coalesced store. */
            char* const pb = p_pay + (size_t)c * ARQ_CBYTES;
            const unsigned int cd = (unsigned)c * (ARQ_CBYTES / 4);   // the chunk's first dword
#pragma unroll
            for (int w4 = 0; w4 + 4 <= ARQ_NWORD; w4 += 4) {
                *(uint4*)(pb + w4 * 4 * ARQ_WV + lane * 16) =
                    make_uint4(acc[w4], acc[w4 + 1], acc[w4 + 2], acc[w4 + 3]);
                hck += r4d_archk_u4(make_uint4(acc[w4], acc[w4 + 1], acc[w4 + 2], acc[w4 + 3]),
                                    cd + (unsigned)(w4 * ARQ_WV) + lane * 4u);
            }
            if constexpr (ARQ_NWORD % 4 >= 2) {
                *(uint2*)(pb + (ARQ_NWORD & ~3) * 4 * ARQ_WV + lane * 8) =
                    make_uint2(acc[ARQ_NWORD & ~3], acc[(ARQ_NWORD & ~3) + 1]);
                const unsigned int e = cd + (unsigned)((ARQ_NWORD & ~3) * ARQ_WV) + lane * 2u;
                hck += r4d_archk_mix(acc[ARQ_NWORD & ~3], e) +
                       r4d_archk_mix(acc[(ARQ_NWORD & ~3) + 1], e + 1u);
            }
            if constexpr (ARQ_NWORD % 2 == 1) {
                *(unsigned int*)(pb + (ARQ_NWORD - 1) * 4 * ARQ_WV + lane * 4) =
                    acc[ARQ_NWORD - 1];
                hck += r4d_archk_mix(acc[ARQ_NWORD - 1],
                                     cd + (unsigned)((ARQ_NWORD - 1) * ARQ_WV) + lane);
            }
#pragma unroll
            for (int wi = 0; wi < ARQ_NWORD; ++wi)
                Lpk[((size_t)c * ARQ_NWORD + wi) * ARQ_WV + lane] = acc[wi];
        }
    }
    r4d_archk_put(hck, peer_flags, nbw, s_slot, (unsigned)b, sq);
    /* The drain modes are r4d_ar_oneshot_2rank_exact's, selected by the same variant table. */
    if (drain == 1) __threadfence_system();
    else if (drain == 3) asm volatile("s_wait_storecnt 0x0" ::: "memory");
    __syncthreads();
    if (tid == 0) {
        if (drain == 2) __threadfence_system();
        arq_store_rel(&peer_flags[b], sq);
        unsigned long long z = 0;
        /* A handshake that cannot complete is a lockstep violation; trap rather than sum a slot the
         * peer never filled. */
        while (r4d_ar_seq_behind(arq_load_acq(&my_flags[b]), sq)) {
            if (++z > R4D_ARQ_SPIN_MAX) __builtin_trap();
        }
    }
    __syncthreads();
    if (acq) __threadfence_system();
    r4d_archk_wait(my_flags, nbw, s_slot, (unsigned)b, sq, [&](unsigned int& h) {
        if constexpr (WIRE == 0) {
            const int wpr = (int)(n >> 3);
            const int4* const m4 = (const int4*)ms;
            for (int k = r0 * wpr + (int)tid; k < r1 * wpr; k += (int)THR)
                h += r4d_archk_u4(r4d_archk_keep(&m4[k], md), 4u * (unsigned)k);
        } else {
            for (int ci = (int)wave; ci < cpb; ci += (int)(THR / ARQ_WV)) {
                const int c = c00 + ci;
                const char* const pb = m_pay + (size_t)c * ARQ_CBYTES;
                const unsigned int cd = (unsigned)c * (ARQ_CBYTES / 4);
#pragma unroll
                for (int w4 = 0; w4 + 4 <= ARQ_NWORD; w4 += 4)
                    h += r4d_archk_u4(
                        r4d_archk_keep((const uint4*)(pb + w4 * 4 * ARQ_WV + lane * 16), md),
                        cd + (unsigned)(w4 * ARQ_WV) + lane * 4u);
                if constexpr (ARQ_NWORD % 4 >= 2) {
                    const uint2 u = r4d_archk_keep(
                        (const uint2*)(pb + (ARQ_NWORD & ~3) * 4 * ARQ_WV + lane * 8), md);
                    const unsigned int e = cd + (unsigned)((ARQ_NWORD & ~3) * ARQ_WV) + lane * 2u;
                    h += r4d_archk_mix(u.x, e) + r4d_archk_mix(u.y, e + 1u);
                }
                if constexpr (ARQ_NWORD % 2 == 1)
                    h += r4d_archk_mix(
                        r4d_archk_keep((const unsigned int*)(pb + (ARQ_NWORD - 1) * 4 * ARQ_WV +
                                                             lane * 4), md),
                        cd + (unsigned)((ARQ_NWORD - 1) * ARQ_WV) + lane);
#pragma unroll
                for (int t = 0; t < ARQ_ITERS; ++t) {
                    const int g = c * ARQ_CG + t * ARQ_GPW + gw;
                    if (lig == 0)
                        h += r4d_archk_mix(r4d_archk_keep(&m_sc[g], md),
                                           R4D_ARCHK_U16 + (unsigned)g);
                }
            }
        }
    });
    ms = r4d_archk_moved(ms, md);
    m_pay = r4d_archk_moved(m_pay, md);
    m_sc = r4d_archk_moved(m_sc, md);

    if constexpr (WIRE == 6) {
        /* Reduce: unpack both halves of every chunk this block owns, add in fp32, inverse-rotate,
         * and store the bf16 sum into `x`, as the standalone compressed all-reduce does. */
        for (int ci = (int)wave; ci < cpb; ci += (int)(THR / ARQ_WV)) {
            const int c = c00 + ci;
            const char* const pb = m_pay + (size_t)c * ARQ_CBYTES;
            unsigned int pac[ARQ_NWORD], lac[ARQ_NWORD];
#pragma unroll
            for (int w4 = 0; w4 + 4 <= ARQ_NWORD; w4 += 4) {
                const uint4 pq = *(const uint4*)(pb + w4 * 4 * ARQ_WV + lane * 16);
                pac[w4] = pq.x; pac[w4 + 1] = pq.y; pac[w4 + 2] = pq.z; pac[w4 + 3] = pq.w;
            }
            if constexpr (ARQ_NWORD % 4 >= 2) {
                const uint2 pu = *(const uint2*)(pb + (ARQ_NWORD & ~3) * 4 * ARQ_WV + lane * 8);
                pac[ARQ_NWORD & ~3] = pu.x; pac[(ARQ_NWORD & ~3) + 1] = pu.y;
            }
            if constexpr (ARQ_NWORD % 2 == 1)
                pac[ARQ_NWORD - 1] =
                    *(const unsigned int*)(pb + (ARQ_NWORD - 1) * 4 * ARQ_WV + lane * 4);
#pragma unroll
            for (int wi = 0; wi < ARQ_NWORD; ++wi)
                lac[wi] = Lpk[((size_t)c * ARQ_NWORD + wi) * ARQ_WV + lane];
#pragma unroll
            for (int t = 0; t < ARQ_ITERS; ++t) {
                const int gl = t * ARQ_GPW + gw;
                const int g = c * ARQ_CG + gl;
                const float psc = __uint_as_float((unsigned int)m_sc[g] << 16);
                const float lsc = Lsc[g];
                float v[ARQ_EPL];
#pragma unroll
                for (int i = 0; i < ARQ_EPL; ++i) {
                    const int bit = (t * ARQ_EPL + i) * ARQ_BITS, wi = bit >> 5, bo = bit & 31;
                    unsigned int psy = pac[wi] >> bo, lsy = lac[wi] >> bo;
                    if (bo + ARQ_BITS > 32) {
                        psy |= pac[wi + 1] << (32 - bo);
                        lsy |= lac[wi + 1] << (32 - bo);
                    }
                    /* The two ranks add the pair in opposite order; fp32 add commutes exactly, so
                     * they agree bit for bit as long as neither product is contracted into an FMA
                     * (libr4d/CMakeLists.txt passes -ffp-contract=off for this). */
                    v[i] = (float)((int)(psy & ARQ_MASK) + ARQ_QMIN) * psc
                         + (float)((int)(lsy & ARQ_MASK) + ARQ_QMIN) * lsc;
                }
                arq_wht(v, lig);
                if constexpr (PAD) {
                    const int cr = c / cpr, gr = (c - cr * cpr) * ARQ_CG + gl;
                    if (gr < gpr) {
                        const long off = (long)cr * n + (long)gr * ARQ_GROUP + (long)lig * ARQ_EPL;
#pragma unroll
                        for (int i = 0; i < ARQ_EPL; ++i) x[off + i] = f2bf(v[i]);
                    }
                } else {
                    const long off = (long)g * ARQ_GROUP + (long)lig * ARQ_EPL;
#pragma unroll
                    for (int i = 0; i < ARQ_EPL; ++i) x[off + i] = f2bf(v[i]);
                }
            }
        }
        /* Pass two reads all of `x`'s row; each wave wrote only its own chunks. */
        __syncthreads();
    }

    /* WIRE == 0: the peer's rows are now in this rank's scratch, in x's [M][n] layout. */
    const uint16_t* __restrict__ P = (const uint16_t*)ms;

    for (int row = r0; row < r1; ++row) {
        uint16_t* __restrict__ xr = x + (size_t)row * n;
        const uint16_t* __restrict__ pr = P + (size_t)row * n;
        uint16_t* __restrict__ rr = RES ? res + (size_t)row * r_ld : nullptr;
        const uint16_t* __restrict__ nr = RES ? rr : xr;
        // The stream's f32 copy, as in rmsnorm_quant_fp8_kernel (not with POST)
        float* __restrict__ shr = (!POST && sh) ? sh + (size_t)row * n : nullptr;

        (void)pr;
        float ss = 0.0f;
        if constexpr (POST && RES) {
            /* Pass one reduces and takes the sum's sum of squares; pass two post-norms it, adds it
             * into the stream and takes the stream's. Each thread reads back only its own columns. */
            float s1s = 0.0f;
            for (uint32_t i = tid; i < n; i += THR) {
                uint16_t a;
                if constexpr (WIRE == 0) { a = f2bf(bf2f(xr[i]) + bf2f(pr[i])); xr[i] = a; }
                else                     { a = xr[i]; }
                if constexpr (THR == kR4dSumLanes) { const float av = bf2f(a); s1s += av * av; }
            }
            if constexpr (THR != kR4dSumLanes) { __syncthreads(); s1s = lanes_sumsq(xr, n); }
            const float s1 = rsqrtf(block_sum<THR / kWave>(s1s, lds) / (float)n + eps);
            __syncthreads();   // lds is reused by the second sum
            for (uint32_t i = tid; i < n; i += THR) {
                const float g = WF32 ? ((const float*)wp)[i] : bf2f(((const uint16_t*)wp)[i]);
                const uint16_t pv = f2bf(bf2f(xr[i]) * s1 * (g + wadd));
                const uint16_t h = f2bf(bf2f(rr[i]) + bf2f(pv));
                rr[i] = h;
                if constexpr (THR == kR4dSumLanes) { const float v = bf2f(h); ss += v * v; }
            }
        } else
        for (uint32_t i = tid; i < n; i += THR) {
            /* The exact wire reduces here, in the norm's first pass; the compressed one already
             * reduced into `x`. */
            uint16_t a;
            float af;   // the pair's sum before its bf16 rounding (WIRE 0), for `qf32 & 2`
            if constexpr (WIRE == 0) { af = bf2f(xr[i]) + bf2f(pr[i]); a = f2bf(af); xr[i] = a; }
            else                     { a = xr[i]; af = bf2f(a); }
            float v;
            if (RES) {
                if (shr) {
                    const float f = shr[i] + ((qf32 & 2u) ? af : bf2f(a));
                    shr[i] = f; rr[i] = f2bf(f); v = f;
                }
                else     { const uint16_t h = f2bf(bf2f(rr[i]) + bf2f(a)); rr[i] = h; v = bf2f(h); }
            } else {
                v = bf2f(a);
                if (shr) shr[i] = v;
            }
            if constexpr (THR == kR4dSumLanes) ss += v * v;
            else (void)v;
        }
        if constexpr (THR != kR4dSumLanes) {
            __syncthreads();
            ss = shr ? lanes_sumsq((const float*)shr, n) : lanes_sumsq(nr, n);
        }
        /* block_sum's barrier is also what publishes pass one's stores to pass two's reads. */
        const float rs = rsqrtf(block_sum<THR / kWave>(ss, lds) / (float)n + eps);
        norm_quant_row<WF32, THR, HI8, AG32, LO>(nr, w, y ? y + (size_t)row * y_ld : nullptr,
                                                 q + (size_t)row * q_ld, s, (size_t)row * s_ld, n, nkb, rs,
                                                 wadd, qf32, shr);
        /* lds is reused by this block's next row; without the barrier a thread still reading it
         * would race the next row's write. */
        __syncthreads();
    }
}

}  // namespace

// RADIANCE_QF32=1 (an experiment on the scorer's numerics floor): the plain norm and gate
// quantisers take their codes from the f32 value (norm_quant_row's `qf32 & 1`). Read once per
// process. The `_r32` ops carry that bit, and the all-reduce's `qf32 & 2`, in their own `f32`
// parameter, gated_had_quant_i8g_f32 always sets it, and none of them reads it.
static uint32_t qf32_env() {
    static const uint32_t v = [] {
        const char* e = getenv("RADIANCE_QF32");
        return (uint32_t)(e && e[0] == '1');
    }();
    return v;
}

// `w` is the norm gain, f32 when `w_f32` and bf16 otherwise (see r4d_model_bf16's rmsnorm). `y`
// may be null when nothing reads the bf16 post-norm tensor; every current caller has a reader (the
// fp8a16 matvec at M = 1).
//
// `res`, when given, is the fused_add_rms_norm form: `res += x` in f32, rounded to bf16 and stored,
// and the norm is taken of the stored value, bit-identical to `add` + `rmsnorm`. Pass 0 for the
// plain form. It may alias `y`; see the note at the top of the file.
//
//   x    [M][n]              bf16, `x_ld` elements a row (0 = n)
//   res  [M][n]              bf16, `r_ld` elements a row (0 = n), optional, read and written
//   w    [n]                 f32 or bf16
//   y    [M][n]              bf16, `y_ld` elements a row (0 = n), optional
//   q    [M][n]              E4M3 (rotated int8 when `hi8`), `q_ld` bytes a row (0 = n), rounded
//                            up to 4
//   s    [M][ceil(n/128)]    f32,  `s_ld` elements a row (0 = ceil(n/128))
//   sh   [M][n]              f32, tight, optional, read and written (the `_r32` forms)
//
// `hi8` additionally requires n % 128 == 0, as gated_quant_fp8_launch's `rot`. `sh` is the
// residual stream's f32 copy (see the note at the top of the file); with `res` the sum
// accumulates there and `res` receives its bf16 rounding, without one `x` seeds it. `qf` is the
// kernel's `qf32`.
static int rmsnorm_quant_launch(long x, long res, long w, long y, long q, long s, int M, int n,
                                float eps, float wadd, int w_f32, int x_ld, int r_ld, int y_ld,
                                int q_ld, int s_ld, long stream, bool hi8, int var, long sh,
                                uint32_t qf) {
    const bool ag32 = var & 4;
    const int lo = var & 3;
    if (var && !hi8) return -6;   // the variants are the rotated int8 form's (r4d_q8_variant)
    if (qf & ~3u) return -7;
    if (!x || !w || !q || !s) return -1;
    if (M <= 0 || n <= 0) return -2;
    if (n % 4) return -3;              // a lane owns four columns; see the kernel
    if (hi8 && (n % (int)kGroup)) return -6;
    if (!x_ld) x_ld = n;
    if (!r_ld) r_ld = n;
    if (!y_ld) y_ld = n;
    if (!q_ld) q_ld = lo == 1 ? 2 * n : lo == 2 ? n + n / 2 : n;
    const int nkb = (n + (int)kGroup - 1) / (int)kGroup;
    if (!s_ld) s_ld = ag32 ? (lo == 1 ? 8 : 4) * nkb : (lo == 1 ? 2 : 1) * nkb;

    // One workgroup per row, so a decode batch is 8-72 workgroups and the kernel is latency bound;
    // the workgroup width is the parallelism knob (crossover table in r4d_act_threads). The sum of
    // squares is folded in kR4dSumLanes' partition at every width, as rmsnorm_bf16 folds it.
    const int thr = r4d_act_threads(M, n);
#define R4D_RQ_V(wf, rs, T, H, AG, L)                                                         \
    hipLaunchKernelGGL((rmsnorm_quant_fp8_kernel<wf, rs, T, H, AG, L>), dim3((uint32_t)M), dim3(T), 0, \
                       (hipStream_t)stream, (const uint16_t*)x, (uint16_t*)res, (const void*)w,  \
                       (uint16_t*)y, (uint8_t*)q, (float*)s, (uint32_t)n, (uint32_t)nkb, eps,    \
                       wadd, (uint32_t)x_ld, (uint32_t)r_ld, (uint32_t)y_ld, (uint32_t)q_ld,     \
                       (uint32_t)s_ld, qf, (float*)sh)
#define R4D_RQ_H(wf, rs, T, H) R4D_RQ_V(wf, rs, T, H, false, 0)
#define R4D_RQ_T(wf, rs, T)                                                                     \
    do { if (!hi8) R4D_RQ_H(wf, rs, T, false);                                                  \
         else if (var == 0) R4D_RQ_H(wf, rs, T, true);                                          \
         else if (var == 1) R4D_RQ_V(wf, rs, T, true, false, 1);                                \
         else if (var == 2) R4D_RQ_V(wf, rs, T, true, false, 2);                                \
         else if (var == 4) R4D_RQ_V(wf, rs, T, true, true, 0);                                 \
         else if (var == 5) R4D_RQ_V(wf, rs, T, true, true, 1);                                 \
         else R4D_RQ_V(wf, rs, T, true, true, 2); } while (0)
#define R4D_RQ(wf, rs)                                                                          \
    do { if (thr == 1024)     R4D_RQ_T(wf, rs, 1024);                                           \
         else if (thr == 512) R4D_RQ_T(wf, rs, 512);                                            \
         else                 R4D_RQ_T(wf, rs, 256); } while (0)
    if (w_f32) { if (res) R4D_RQ(true, true);  else R4D_RQ(true, false); }
    else       { if (res) R4D_RQ(false, true); else R4D_RQ(false, false); }
#undef R4D_RQ
#undef R4D_RQ_T
#undef R4D_RQ_H
#undef R4D_RQ_V
    return hipGetLastError() == hipSuccess ? 0 : -4;
}

extern "C" int r4d_rmsnorm_quant_fp8(long x, long res, long w, long y, long q, long s, int M, int n,
                                     float eps, float wadd, int w_f32, int x_ld, int r_ld,
                                     int y_ld, int q_ld, int s_ld, long stream) {
    return rmsnorm_quant_launch(x, res, w, y, q, s, M, n, eps, wadd, w_f32, x_ld, r_ld, y_ld,
                                q_ld, s_ld, stream, false, 0, 0, qf32_env());
}

// The same norm with had_quant_act_i8g's quantiser on its pass: the width-128 Hadamard, then int8
// codes at amax / 127 per (row, 128). For a rotated int8 linear (dtype i8a8h); `q` is int8.
extern "C" int r4d_rmsnorm_had_quant_i8g(long x, long res, long w, long y, long q, long s, int M,
                                         int n, float eps, float wadd, int w_f32, int x_ld,
                                         int r_ld, int y_ld, int q_ld, int s_ld, long stream) {
    return rmsnorm_quant_launch(x, res, w, y, q, s, M, n, eps, wadd, w_f32, x_ld, r_ld, y_ld,
                                q_ld, s_ld, stream, true, 0, 0, qf32_env());
}

// ... with the residual stream in f32 (rmsnorm_had_quant_i8g_r32): `sh` is its copy, [M][n] f32
// with tight rows, read and written; `var` the int8 variant (r4d_q8_variant); `flags & 1` takes the
// codes from the f32 norm output (`flags & 2` is the all-reduce twin's and changes nothing here).
extern "C" int r4d_rmsnorm_had_quant_i8g_r32(long x, long res, long w, long y, long q, long s,
                                             int M, int n, float eps, float wadd, int w_f32,
                                             int x_ld, int r_ld, int y_ld, int q_ld, int s_ld,
                                             long stream, int var, long sh, int flags) {
    if (!sh) return -1;
    if (flags & ~3) return -7;
    return rmsnorm_quant_launch(x, res, w, y, q, s, M, n, eps, wadd, w_f32, x_ld, r_ld, y_ld,
                                q_ld, s_ld, stream, true, var, sh, (uint32_t)flags);
}

// `mode` is 0 for silu (down_proj's input) and 1 for sigmoid (a gated attention o_proj's), as in
// r4d_gated_had_quant_i8.
//
//   gu [M][2n]             bf16, gate first then up, `gu_ld` elements a row (0 = 2n)
//   y  [M][n]              bf16, `y_ld` elements a row (0 = n), optional
//   q  [M][n]              E4M3 (int8 when `i8`), `q_ld` bytes a row (0 = n), rounded up to 4
//   s  [M][ceil(n/128)]    f32,  `s_ld` elements a row (0 = ceil(n/128))
//
// `rot` additionally requires n % 128 == 0: a ragged last group is fine unrotated (zero-padded,
// masked by the GEMM) but a butterfly mixing real values with padding has no matching weight block.
// `rot` with `i8` is had_quant_act_i8g's form (gated_had_quant_i8g), for a rotated int8 down
// projection; `rot` alone pairs with a rotated four-bit expert, which reads E4M3. `var` is the int8
// variant (r4d_q8_variant), and `qf` the kernel's `qf32`: 1 takes the codes from the f32 product
// (gated_had_quant_i8g_f32 passes it; the other entry points RADIANCE_QF32's, qf32_env).
// `f32in` (gated_had_quant_i8g_f32in, with `rot`, `i8` and `qf` 1): gu is f32, `gu_ld` in its
// elements, the kernel's GT float.
static int gated_quant_fp8_launch(long gu, long y, long q, long s, int M, int n, int mode,
                                  int gu_ld, int y_ld, int q_ld, int s_ld, RadStream stream,
                                  bool rot, bool i8, int var, uint32_t qf, bool f32in = false) {
    int emit_rc = RAD_OK;
    const bool ag32 = var & 4;
    const int lo = var & 3;
    if (var && !(rot && i8)) return -6;   // the variants are the rotated int8 form's
    if (qf & ~1u) return -7;
    if (f32in && !(rot && i8 && qf == 1u)) return -7;   // the f32 input is the f32-codes form's
    if (!gu || !q || !s) return -1;
    if (M <= 0 || n <= 0) return -2;
    if (n % 4) return -3;
    if (mode != 0 && mode != 1) return -5;
    if (rot && (n % (int)kGroup)) return -6;
    if (!gu_ld) gu_ld = 2 * n;
    if (!y_ld) y_ld = n;
    if (!q_ld) q_ld = lo == 1 ? 2 * n : lo == 2 ? n + n / 2 : n;
    const int nkb = (n + (int)kGroup - 1) / (int)kGroup;
    if (!s_ld) s_ld = ag32 ? (lo == 1 ? 8 : 4) * nkb : (lo == 1 ? 2 : 1) * nkb;
    // One wave per group, capped at r4d_act_threads' width. The width does not affect the numerics:
    // there is no cross-row reduction and the rotation is wave-local (r4d_fwht.h).
    const int thr = std::min(nkb, r4d_act_threads(M, n) / (int)kWave) * (int)kWave;
#define R4D_GQ_V(a, R, I, AG, L)                                                                \
    emit_rc = R4D_EMIT(stream, (gated_quant_fp8_kernel<a, R, I, AG, L>), dim3((uint32_t)M), dim3(thr), \
                       0, (const uint16_t*)gu, (uint16_t*)y, (uint8_t*)q,                      \
                       (float*)s, (uint32_t)n, (uint32_t)nkb, (uint32_t)gu_ld, (uint32_t)y_ld,  \
                       (uint32_t)q_ld, (uint32_t)s_ld, qf)
#define R4D_GQ_R(a, R, I) R4D_GQ_V(a, R, I, false, 0)
#define R4D_GQ(a)                                                                               \
    do { if (rot && i8 && var == 1) R4D_GQ_V(a, true, true, false, 1);                          \
         else if (rot && i8 && var == 2) R4D_GQ_V(a, true, true, false, 2);                     \
         else if (rot && i8 && var == 4) R4D_GQ_V(a, true, true, true, 0);                      \
         else if (rot && i8 && var == 5) R4D_GQ_V(a, true, true, true, 1);                      \
         else if (rot && i8 && var == 6) R4D_GQ_V(a, true, true, true, 2);                      \
         else if (rot && i8) R4D_GQ_R(a, true, true);                                           \
         else if (rot) R4D_GQ_R(a, true, false);                                                \
         else if (i8) R4D_GQ_R(a, false, true);                                                 \
         else R4D_GQ_R(a, false, false); } while (0)
    /* f32in: the rotated int8 variants only, over the f32 gate_up */
#define R4D_GQF_V(a, AG, L)                                                                     \
    emit_rc = R4D_EMIT(stream, (gated_quant_fp8_kernel<a, true, true, AG, L, float>), dim3((uint32_t)M), \
                       dim3(thr), 0, (const float*)gu, (uint16_t*)y, (uint8_t*)q,              \
                       (float*)s, (uint32_t)n, (uint32_t)nkb, (uint32_t)gu_ld, (uint32_t)y_ld,  \
                       (uint32_t)q_ld, (uint32_t)s_ld, qf)
#define R4D_GQF(a)                                                                              \
    do { if (var == 1) R4D_GQF_V(a, false, 1);                                                  \
         else if (var == 2) R4D_GQF_V(a, false, 2);                                             \
         else if (var == 4) R4D_GQF_V(a, true, 0);                                              \
         else if (var == 5) R4D_GQF_V(a, true, 1);                                              \
         else if (var == 6) R4D_GQF_V(a, true, 2);                                              \
         else R4D_GQF_V(a, false, 0); } while (0)
    if (f32in) {
        if (mode == 0) R4D_GQF(0);
        else           R4D_GQF(1);
    } else {
        if (mode == 0) R4D_GQ(0);
        else           R4D_GQ(1);
    }
#undef R4D_GQF
#undef R4D_GQF_V
#undef R4D_GQ
#undef R4D_GQ_R
#undef R4D_GQ_V
    if (emit_rc != RAD_OK) return -4;
    return (hipGetLastError() != hipSuccess) ? -4 : 0;
}

extern "C" int r4d_gated_quant_fp8(long gu, long y, long q, long s, int M, int n, int mode,
                                   int gu_ld, int y_ld, int q_ld, int s_ld, long stream) {
    return gated_quant_fp8_launch(gu, y, q, s, M, n, mode, gu_ld, y_ld, q_ld, s_ld,
                                  (RadStream)(uintptr_t)stream, false, false, 0, qf32_env());
}

extern "C" int r4d_gated_had_quant_fp8(long gu, long y, long q, long s, int M, int n, int mode,
                                       int gu_ld, int y_ld, int q_ld, int s_ld, long stream) {
    return gated_quant_fp8_launch(gu, y, q, s, M, n, mode, gu_ld, y_ld, q_ld, s_ld,
                                  (RadStream)(uintptr_t)stream, true, false, 0, qf32_env());
}

// The same product with had_quant_act_i8g's quantiser: `q` is int8.
extern "C" int r4d_gated_had_quant_i8g(long gu, long y, long q, long s, int M, int n, int mode,
                                       int gu_ld, int y_ld, int q_ld, int s_ld, long stream) {
    return gated_quant_fp8_launch(gu, y, q, s, M, n, mode, gu_ld, y_ld, q_ld, s_ld,
                                  (RadStream)(uintptr_t)stream, true, true, 0, qf32_env());
}

// ... with the codes taken of the f32 product (gated_had_quant_i8g_f32), whatever RADIANCE_QF32
// says: `y` still receives its bf16 rounding. `var` is the int8 variant (r4d_q8_variant).
extern "C" int r4d_gated_had_quant_i8g_f32(long gu, long y, long q, long s, int M, int n,
                                           int mode, int gu_ld, int y_ld, int q_ld, int s_ld,
                                           long stream, int var) {
    return gated_quant_fp8_launch(gu, y, q, s, M, n, mode, gu_ld, y_ld, q_ld, s_ld,
                                  (RadStream)(uintptr_t)stream, true, true, var, 1u);
}

// ... over an f32 gate_up (gated_had_quant_i8g_f32in): `gu` [M][2n] f32, `gu_ld` in f32 elements;
// the codes, scales and `y` as r4d_gated_had_quant_i8g_f32's, of the product formed from the f32
// values (on bf16-representable inputs, that entry's bytes).
extern "C" int r4d_gated_had_quant_i8g_f32in(long gu, long y, long q, long s, int M, int n,
                                             int mode, int gu_ld, int y_ld, int q_ld, int s_ld,
                                             long stream, int var) {
    return gated_quant_fp8_launch(gu, y, q, s, M, n, mode, gu_ld, y_ld, q_ld, s_ld,
                                  (RadStream)(uintptr_t)stream, true, true, var, 1u, true);
}

// act . x with the gate and x in separate buffers; see the kernel for why a row is a (token, head)
// pair and why the activation is rounded to bf16 before the product. `mode` as in
// r4d_gated_quant_fp8.
//
//   g  [M][.]              bf16, `g_ld` elements a row; the gate starts at element 0 of the row,
//                          so a caller with a [q|gate] projection passes g already offset
//   x  [M][n]              bf16, `x_ld` elements a row (0 = n)
//   y  [M][n]              bf16, `y_ld` elements a row (0 = n), optional
//   q  [M][n]              E4M3 (int8 when `i8`), `q_ld` bytes a row (0 = n), rounded up to 4
//   s  [M][ceil(n/128)]    f32,  `s_ld` elements a row (0 = ceil(n/128))
static int gate_quant_fp8_emit(long g, long x, long y, long q, long s, int M, int n, int mode,
                               int g_ld, int x_ld, int y_ld, int q_ld, int s_ld,
                               RadStream stream, bool i8 = false) {
    int emit_rc = RAD_OK;
    if (!g || !x || !q || !s) return -1;
    if (M <= 0 || n <= 0) return -2;
    if (n % 4) return -3;
    if (mode < 0 || mode > 2) return -5;
    if (!g_ld) g_ld = n;
    if (!x_ld) x_ld = n;
    if (!y_ld) y_ld = n;
    if (!q_ld) q_ld = n;
    const int nkb = (n + (int)kGroup - 1) / (int)kGroup;
    if (!s_ld) s_ld = nkb;
    // A wave a group, capped at r4d_act_threads' width, as gated_quant_fp8 above.
    const int thr = std::min(nkb, r4d_act_threads(M, n) / (int)kWave) * (int)kWave;
#define R4D_GTQ_I(a, I)                                                                         \
    emit_rc = R4D_EMIT(stream, (gate_quant_fp8_kernel<a, I>), dim3((uint32_t)M), dim3(thr), 0,  \
                       (const uint16_t*)g, (const uint16_t*)x,                                 \
                       (uint16_t*)y, (uint8_t*)q, (float*)s, (uint32_t)n, (uint32_t)nkb,        \
                       (uint32_t)g_ld, (uint32_t)x_ld, (uint32_t)y_ld, (uint32_t)q_ld,          \
                       (uint32_t)s_ld)
#define R4D_GTQ(a) do { if (i8) R4D_GTQ_I(a, true); else R4D_GTQ_I(a, false); } while (0)
    if (mode == 0) R4D_GTQ(0);
    else if (mode == 1) R4D_GTQ(1);
    else R4D_GTQ(2);
#undef R4D_GTQ
#undef R4D_GTQ_I
    if (emit_rc != RAD_OK) return -4;
    return (hipGetLastError() != hipSuccess) ? -4 : 0;
}

extern "C" int r4d_gate_quant_fp8(long g, long x, long y, long q, long s, int M, int n, int mode,
                                  int g_ld, int x_ld, int y_ld, int q_ld, int s_ld, long stream) {
    return gate_quant_fp8_emit(g, x, y, q, s, M, n, mode, g_ld, x_ld, y_ld, q_ld, s_ld,
                               (RadStream)(uintptr_t)stream);
}

// The fused all-reduce. The IPC arguments are r4d_ar_oneshot_2rank_exact's (double-buffered
// scratch, per-block flags, device-resident sequence counters); the rest are r4d_rmsnorm_quant_fp8's,
// except:
//
//   * `x` has no pitch: it is also the all-reduce message, pushed as a range of 16B words, and a
//     pitch would make the ranks disagree about a block's bytes.
//   * `nblocks` is clamped to M, since a block owns whole rows.
//
// `res` behaves as in r4d_rmsnorm_quant_fp8. Returns 0, or a negative code for an unserved shape.
extern "C" int r4d_ar_rmsnorm_quant_fp8_chunk_elems(void) { return ARQ_CE; }

// `hi8` is the rotated int8 form (ar_rmsnorm_had_quant_i8g): `q` is int8, n % 128 == 0, and there
// is no post-norm. `sh` and `qf` are rmsnorm_quant_launch's (ar_rmsnorm_had_quant_i8g_r32),
// `qf & 2` adding the pair's unrounded sum into `sh`; the kernel keeps no f32 copy behind a
// post-norm.
static int ar_rmsnorm_quant_launch(long peer_scratch, long my_scratch, long peer_flags,
                                   long my_flags, long seq_ctrs, long slot_stride16,
                                   long x, long res, long w, long y, long q, long s,
                                   int M, int n, float eps, float wadd, int w_f32,
                                   int r_ld, int y_ld, int q_ld, int s_ld, long stream,
                                   int nblocks, int nthreads, int drain, int acq, int wire,
                                   long loc_pack, long loc_scale_off, long wp, bool hi8,
                                   long stage, int var, long sh, uint32_t qf) {
    if (!x || !w || !q || !s) return -1;
    const bool ag32 = var & 4;
    const int lo = var & 3;
    if (var && !hi8) return -13;   // the variants are the rotated int8 form's
    if (wp && !res) return -10;                  // a post-norm needs the stream
    if (hi8 && wp) return -11;
    if (sh && wp) return -11;
    if (qf & ~3u) return -14;
    if (hi8 && (n % (int)kGroup)) return -12;
    if (!peer_scratch || !my_scratch || !peer_flags || !my_flags || !seq_ctrs) return -1;
    if (M <= 0 || n <= 0) return -2;
    // n % 8: n bf16 is a whole number of 16B words (see the push), which also gives every lane its
    // four columns (see norm_quant_row).
    if (n % 8) return -5;
    if (wire != 0 && wire != 6) return -7;
    // A group may not straddle a row, or the ranks would disagree about a block's bytes; a row's
    // last chunk may be partial (its missing groups go out as zeros).
    if (wire == 6 && (n % ARQ_GROUP)) return -8;
    if (wire == 6 && (!loc_pack || loc_scale_off <= 0)) return -9;
    if (!r_ld) r_ld = n;
    if (!y_ld) y_ld = n;
    if (!q_ld) q_ld = lo == 1 ? 2 * n : lo == 2 ? n + n / 2 : n;
    const int nkb = (n + (int)kGroup - 1) / (int)kGroup;
    if (!s_ld) s_ld = ag32 ? (lo == 1 ? 8 : 4) * nkb : (lo == 1 ? 2 : 1) * nkb;

    int nb = nblocks < 1 ? 1 : nblocks;
    if (nb > M) nb = M;
    const int nbw = r4d_ar_max_blocks();       // the counter capacity; see r4d_ar_seq.h
    if (nb > nbw) nb = nbw;
    // The standalone norm's width; the sums fold in kR4dSumLanes' partition at any of the three.
    const int thr = nthreads ? nthreads : r4d_act_threads(M, n);
    if (thr != 256 && thr != 512 && thr != 1024) return -6;
    const bool pad = wire == 6 && (n % ARQ_CE) != 0;
#define R4D_ARQ_HPV(wf, rs, T, W, PO, H, PD, AG, L)                                              \
    hipLaunchKernelGGL((ar_rmsnorm_quant_fp8_kernel<wf, rs, T, W, PO, H, PD, AG, L>), dim3((uint32_t)nb), \
                       dim3(T), 0,                                                               \
                       (hipStream_t)stream, (uint16_t*)x, (uint16_t*)res, (const void*)w,        \
                       (const void*)wp,                                                          \
                       (uint16_t*)y, (uint8_t*)q, (float*)s, (int4*)peer_scratch,                \
                       (const int4*)my_scratch, (unsigned int*)peer_flags,                       \
                       (unsigned int*)my_flags, (unsigned int*)seq_ctrs, (char*)loc_pack,        \
                       (long)loc_scale_off, M, (uint32_t)n,                                      \
                       (uint32_t)nkb, eps, wadd, (uint32_t)r_ld, (uint32_t)y_ld, (uint32_t)q_ld, \
                       (uint32_t)s_ld, (int)slot_stride16, drain, acq, (unsigned)nbw, stage, qf, \
                       (float*)sh)
#define R4D_ARQ_HV(wf, rs, T, W, PO, H, AG, L)                                                   \
    do { if (pad) R4D_ARQ_HPV(wf, rs, T, W, PO, H, (W == 6), AG, L);                             \
         else R4D_ARQ_HPV(wf, rs, T, W, PO, H, false, AG, L); } while (0)
#define R4D_ARQ_H(wf, rs, T, W, PO, H) R4D_ARQ_HV(wf, rs, T, W, PO, H, false, 0)
#define R4D_ARQ_P(wf, rs, T, W, PO) R4D_ARQ_H(wf, rs, T, W, PO, false)
#define R4D_ARQ_T(wf, rs, T, W)                                                                  \
    do { if (!hi8) R4D_ARQ_P(wf, rs, T, W, false);                                               \
         else if (var == 0) R4D_ARQ_H(wf, rs, T, W, false, true);                                \
         else if (var == 1) R4D_ARQ_HV(wf, rs, T, W, false, true, false, 1);                     \
         else if (var == 2) R4D_ARQ_HV(wf, rs, T, W, false, true, false, 2);                     \
         else if (var == 4) R4D_ARQ_HV(wf, rs, T, W, false, true, true, 0);                      \
         else if (var == 5) R4D_ARQ_HV(wf, rs, T, W, false, true, true, 1);                      \
         else R4D_ARQ_HV(wf, rs, T, W, false, true, true, 2); } while (0)
#define R4D_ARQ_W(wf, rs, T)                                                                     \
    do { if (wire == 6 && rs && wp) R4D_ARQ_P(wf, rs, T, 6, true);                               \
         else if (wire == 6) R4D_ARQ_T(wf, rs, T, 6);                                            \
         else if (rs && wp) R4D_ARQ_P(wf, rs, T, 0, true);                                       \
         else R4D_ARQ_T(wf, rs, T, 0); } while (0)
#define R4D_ARQ(wf, rs)                                                                          \
    do { if (thr == 1024)     R4D_ARQ_W(wf, rs, 1024);                                           \
         else if (thr == 512) R4D_ARQ_W(wf, rs, 512);                                            \
         else                 R4D_ARQ_W(wf, rs, 256); } while (0)
    if (w_f32) { if (res) R4D_ARQ(true, true);  else R4D_ARQ(true, false); }
    else       { if (res) R4D_ARQ(false, true); else R4D_ARQ(false, false); }
#undef R4D_ARQ
#undef R4D_ARQ_W
#undef R4D_ARQ_T
#undef R4D_ARQ_P
#undef R4D_ARQ_H
#undef R4D_ARQ_HP
#undef R4D_ARQ_HV
#undef R4D_ARQ_HPV
    return hipGetLastError() == hipSuccess ? 0 : -4;
}

extern "C" int r4d_ar_rmsnorm_quant_fp8(long peer_scratch, long my_scratch, long peer_flags,
                                        long my_flags, long seq_ctrs, long slot_stride16,
                                        long x, long res, long w, long y, long q, long s,
                                        int M, int n, float eps, float wadd, int w_f32,
                                        int r_ld, int y_ld, int q_ld, int s_ld, long stream,
                                        int nblocks, int nthreads, int drain, int acq, int wire,
                                        long loc_pack, long loc_scale_off, long wp, long stage) {
    return ar_rmsnorm_quant_launch(peer_scratch, my_scratch, peer_flags, my_flags, seq_ctrs,
                                   slot_stride16, x, res, w, y, q, s, M, n, eps, wadd, w_f32,
                                   r_ld, y_ld, q_ld, s_ld, stream, nblocks, nthreads, drain, acq,
                                   wire, loc_pack, loc_scale_off, wp, false, stage, 0, 0,
                                   qf32_env());
}

// The same with had_quant_act_i8g's quantiser on the norm's pass (no post-norm).
extern "C" int r4d_ar_rmsnorm_had_quant_i8g(long peer_scratch, long my_scratch, long peer_flags,
                                            long my_flags, long seq_ctrs, long slot_stride16,
                                            long x, long res, long w, long y, long q, long s,
                                            int M, int n, float eps, float wadd, int w_f32,
                                            int r_ld, int y_ld, int q_ld, int s_ld, long stream,
                                            int nblocks, int nthreads, int drain, int acq,
                                            int wire, long loc_pack, long loc_scale_off,
                                            long stage) {
    return ar_rmsnorm_quant_launch(peer_scratch, my_scratch, peer_flags, my_flags, seq_ctrs,
                                   slot_stride16, x, res, w, y, q, s, M, n, eps, wadd, w_f32,
                                   r_ld, y_ld, q_ld, s_ld, stream, nblocks, nthreads, drain, acq,
                                   wire, loc_pack, loc_scale_off, 0, true, stage, 0, 0,
                                   qf32_env());
}

/* ... with the int8 variant (r4d_q8_variant), from the entry's operand widths. */
extern "C" int r4d_ar_rmsnorm_had_quant_i8g_v(long peer_scratch, long my_scratch, long peer_flags,
                                            long my_flags, long seq_ctrs, long slot_stride16,
                                            long x, long res, long w, long y, long q, long s,
                                            int M, int n, float eps, float wadd, int w_f32,
                                            int r_ld, int y_ld, int q_ld, int s_ld, long stream,
                                            int nblocks, int nthreads, int drain, int acq,
                                            int wire, long loc_pack, long loc_scale_off,
                                            long stage, int var) {
    return ar_rmsnorm_quant_launch(peer_scratch, my_scratch, peer_flags, my_flags, seq_ctrs,
                                   slot_stride16, x, res, w, y, q, s, M, n, eps, wadd, w_f32,
                                   r_ld, y_ld, q_ld, s_ld, stream, nblocks, nthreads, drain, acq,
                                   wire, loc_pack, loc_scale_off, 0, true, stage, var, 0,
                                   qf32_env());
}

/* ... with the residual stream in f32 (ar_rmsnorm_had_quant_i8g_r32): `sh` and `flags` as in
 * r4d_rmsnorm_had_quant_i8g_r32, `flags & 2` adding the pair's unrounded sum into `sh` (the exact
 * wire's; the compressed wire's sum exists only rounded, in `x`). */
extern "C" int r4d_ar_rmsnorm_had_quant_i8g_r32(long peer_scratch, long my_scratch,
                                                long peer_flags, long my_flags, long seq_ctrs,
                                                long slot_stride16, long x, long res, long w,
                                                long y, long q, long s, int M, int n, float eps,
                                                float wadd, int w_f32, int r_ld, int y_ld,
                                                int q_ld, int s_ld, long stream, int nblocks,
                                                int nthreads, int drain, int acq, int wire,
                                                long loc_pack, long loc_scale_off, long stage,
                                                int var, long sh, int flags) {
    if (!sh) return -1;
    if (flags & ~3) return -14;
    return ar_rmsnorm_quant_launch(peer_scratch, my_scratch, peer_flags, my_flags, seq_ctrs,
                                   slot_stride16, x, res, w, y, q, s, M, n, eps, wadd, w_f32,
                                   r_ld, y_ld, q_ld, s_ld, stream, nblocks, nthreads, drain, acq,
                                   wire, loc_pack, loc_scale_off, 0, true, stage, var, sh,
                                   (uint32_t)flags);
}

// ============================================================== the plugin ABI entry points
//
// The shared operand reader is r4d_fp8_args.h; see libr4d/r4d_args.h.
/* ================================================================== the two fused quantisers
 *
 * The standalone quantiser's shape rules, applied to the operand that produces the row. The bf16
 * output is optional so a layer without a bf16 consumer skips the store. */

/* `hi8`: rmsnorm_had_quant_i8g, whose codes are int8 and whose row is whole 128s (the rotation's
 * width). Separate ops for the reason given at r4d_rad_gated_had_quant_fp8. */
/* The int8 activation variant a rotated quantising producer writes, from its operands' widths
 * (`K` the row's): codes K, 2K or K + K/2 and scales K/128, 2K/128, K/32 or 2K/32 make 0 (had_quant_act_i8g),
 * 1 (i8gx2), 2 (i8gr4), 4 (i8g32), 5 (i8g32x2) or 6 (i8g32r4) -- bit 2 a scale per 32, bits 0-1 the second
 * code (1 two-pass, 2 the four-bit residual) -- or -1 for none. */
extern "C" int r4d_q8_variant(long long K, long long qw, long long sw) {
    if (K <= 0 || K % 128) return -1;
    if (sw == K / 128) return qw == K ? 0 : qw == K + K / 2 ? 2 : -1;
    if (sw == 2 * (K / 128) && qw == 2 * K) return 1;
    if (sw == K / 32) return qw == K ? 4 : qw == K + K / 2 ? 6 : -1;
    if (sw == 2 * (K / 32) && qw == 2 * K) return 5;
    return -1;
}

/* `r32` (with `hi8`): rmsnorm_had_quant_i8g_r32, the same with the residual stream's f32 copy as a
 * seventh operand, read and written, and its `f32` bits (r4d_rmsnorm_had_quant_i8g_r32). The plain
 * ops take RADIANCE_QF32's (qf32_env). */
static int rad_rmsnorm_quant(const RadArgs* a, RadStream s, bool hi8, bool r32 = false) {
    const RadTensor* x  = r4d_opt(a, RQ_X);
    const RadTensor* rs = r4d_opt(a, RQ_RES);
    const RadTensor* w  = r4d_opt(a, RQ_W);
    const RadTensor* q  = r4d_opt(a, RQ_Q);
    const RadTensor* sc = r4d_opt(a, RQ_S);
    const RadTensor* y  = r4d_opt(a, RQ_Y);
    const RadTensor* sh = r32 ? r4d_opt(a, RQ_R32) : nullptr;
    if (!x || !w || !q || !sc || (r32 && !sh)) return R4D_NO(RAD_E_INVAL);
    if (q->dtype != (hi8 ? RAD_I8 : RAD_F8E4M3)) return R4D_NO(RAD_E_DTYPE);
    /* Rank 2 on the input too, unlike the standalone quantiser: a norm has one gain per channel,
     * and folding trailing dims would spread a gain across heads. */
    if (x->rank != 2 || q->rank != 2 || sc->rank != 2) return R4D_NO(RAD_E_SHAPE);
    if (y && y->rank != 2) return R4D_NO(RAD_E_SHAPE);
    const long long M = x->shape[0], K = x->shape[1];
    const long long grp = r4d_quant_act_fp8_group();
    const long long nkb = (K + grp - 1) / grp;
    if (r4d_geti_or(a, "group", grp) != grp) return R4D_NO(RAD_E_SHAPE);
    if (r4d_numel(w) != K) return R4D_NO(RAD_E_SHAPE);
    if (w->dtype != RAD_F32 && w->dtype != RAD_BF16) return R4D_NO(RAD_E_DTYPE);
    /* hi8: the codes' and scales' widths pick the int8 variant (r4d_q8_variant) */
    const int var = hi8 ? r4d_q8_variant(K, q->shape[1], sc->shape[1]) : (q->shape[1] == K && sc->shape[1] == nkb ? 0 : -1);
    if (q->shape[0] != M || var < 0) return R4D_NO(RAD_E_SHAPE);
    if (sc->shape[0] != M) return R4D_NO(RAD_E_SHAPE);
    if (y && (y->shape[0] != M || y->shape[1] != K)) return R4D_NO(RAD_E_SHAPE);
    if (hi8 && K % grp) return R4D_NO(RAD_E_SHAPE);
    /* The residual has the input's extent and is read and written. It may alias `out_bf16` (see
     * the note at the top of the file). */
    if (rs && (rs->rank != 2 || rs->shape[0] != M || rs->shape[1] != K)) return R4D_NO(RAD_E_SHAPE);
    const long long xp = r4d_row_pitch(x), qp = r4d_row_pitch(q), sp = r4d_row_pitch(sc);
    const long long yp = y ? r4d_row_pitch(y) : 0, rp = rs ? r4d_row_pitch(rs) : 0;
    if (xp < 0 || qp < 0 || sp < 0 || yp < 0 || rp < 0) return R4D_NO(RAD_E_STRIDE);
    /* r32: the stream's copy is f32 at the input's extent, rows tight (the kernel steps it by K),
     * and the planes it mirrors are bf16. `f32` & 1 takes the codes from the f32 norm output; & 2
     * is the all-reduce twin's, accepted so both ops take one value. */
    long long fl = 0;
    if (r32) {
        if (sh->dtype != RAD_F32 || x->dtype != RAD_BF16 || (rs && rs->dtype != RAD_BF16) ||
            (y && y->dtype != RAD_BF16))
            return R4D_NO(RAD_E_DTYPE);
        if (sh->rank != 2 || sh->shape[0] != M || sh->shape[1] != K) return R4D_NO(RAD_E_SHAPE);
        if (r4d_row_pitch(sh) != K) return R4D_NO(RAD_E_STRIDE);
        fl = r4d_geti_or(a, "f32", 3);
        if (fl & ~3LL) return R4D_NO(RAD_E_INVAL);
    }
    const int e = rmsnorm_quant_launch(r4d_addr(x), rs ? r4d_addr(rs) : 0, r4d_addr(w),
                                       y ? r4d_addr(y) : 0, r4d_addr(q), r4d_addr(sc),
                                       (int)M, (int)K,
                                       (float)r4d_getf(a, "eps", 1e-6), (float)r4d_getf(a, "wadd", 0.0),
                                       w->dtype == RAD_F32, (int)xp, (int)rp, (int)yp, (int)qp,
                                       (int)sp, (long)(uintptr_t)s, hi8, var,
                                       r32 ? r4d_addr(sh) : 0, r32 ? (uint32_t)fl : qf32_env());
    return e == 0 ? RAD_OK : RAD_E_SHAPE;
}

extern "C" int r4d_rad_rmsnorm_quant_fp8(const RadArgs* a, RadStream s) {
    return rad_rmsnorm_quant(a, s, false);
}

extern "C" int r4d_rad_rmsnorm_had_quant_i8g(const RadArgs* a, RadStream s) {
    return rad_rmsnorm_quant(a, s, true);
}

/* Its own op rather than a seventh operand on rmsnorm_had_quant_i8g, whose schema is
 * rmsnorm_quant_fp8's: every caller of that op issues six. */
extern "C" int r4d_rad_rmsnorm_had_quant_i8g_r32(const RadArgs* a, RadStream s) {
    return rad_rmsnorm_quant(a, s, true, true);
}

/* The gate's activation: `act` by name overrides `mode` (libr4d's integer: 0 silu, 1 sigmoid) when
 * both are given, as for r4d_gated_had_quant_i8. Returns -1 for an unknown name. */
static int act_mode(const RadArgs* a, int dflt) {
    const char* act = r4d_gets(a, "act");
    if (!act) return (int)r4d_geti_or(a, "mode", dflt);
    if (!std::strcmp(act, "silu")) return 0;
    if (!std::strcmp(act, "sigmoid")) return 1;
    if (!std::strcmp(act, "none")) return 2;
    return -1;
}

/* `hi8` (with `rot`): gated_had_quant_i8g, int8 codes only. `f32` (with `hi8`):
 * gated_had_quant_i8g_f32, the same with the codes taken of the f32 product. The other ops take
 * RADIANCE_QF32's (qf32_env). `f32in` (with `f32`): gated_had_quant_i8g_f32in, `gate_up` f32. */
static int rad_gated_quant_fp8(const RadArgs* a, RadStream stream, bool rot, bool hi8 = false,
                               bool f32 = false, bool f32in = false) {
    const RadTensor* gu = r4d_opt(a, GQ_GU);
    const RadTensor* q  = r4d_opt(a, GQ_Q);
    const RadTensor* sc = r4d_opt(a, GQ_S);
    const RadTensor* y  = r4d_opt(a, GQ_Y);
    if (!gu || !q || !sc) return R4D_NO(RAD_E_INVAL);
    /* the f32 input's op reads f32 and writes a bf16 `out_bf16`; the others' input is not checked */
    if (f32in && (gu->dtype != RAD_F32 || (y && y->dtype != RAD_BF16))) return R4D_NO(RAD_E_DTYPE);
    /* The codes' dtype picks the quantiser: E4M3, or int8 for an int8 down projection. The two
     * rotated ops each take one: E4M3 for a four-bit expert, int8 for a rotated int8 weight. */
    if (q->dtype != RAD_F8E4M3 && q->dtype != RAD_I8) return R4D_NO(RAD_E_DTYPE);
    if (rot && q->dtype != (hi8 ? RAD_I8 : RAD_F8E4M3)) return R4D_NO(RAD_E_DTYPE);
    if (gu->rank != 2 || q->rank != 2 || sc->rank != 2) return R4D_NO(RAD_E_SHAPE);
    if (y && y->rank != 2) return R4D_NO(RAD_E_SHAPE);
    /* The gated operand is [M][2K], gate then up, as the fused gate_up projection writes it: K is
     * its half (the codes may be wider: hi8's variants, r4d_q8_variant). */
    const long long M = gu->shape[0], K = gu->shape[1] / 2;
    const long long grp = r4d_quant_act_fp8_group();
    const long long nkb = (K + grp - 1) / grp;
    if (r4d_geti_or(a, "group", grp) != grp) return R4D_NO(RAD_E_SHAPE);
    if (gu->shape[1] != 2 * K) return R4D_NO(RAD_E_SHAPE);
    const int var = (rot && q->dtype == RAD_I8) ? r4d_q8_variant(K, q->shape[1], sc->shape[1])
                                              : (q->shape[1] == K && sc->shape[1] == nkb ? 0 : -1);
    if (q->shape[0] != M || var < 0) return R4D_NO(RAD_E_SHAPE);
    if (sc->shape[0] != M) return R4D_NO(RAD_E_SHAPE);
    if (y && (y->shape[0] != M || y->shape[1] != K)) return R4D_NO(RAD_E_SHAPE);
    const long long gp = r4d_row_pitch(gu), qp = r4d_row_pitch(q), sp = r4d_row_pitch(sc);
    const long long yp = y ? r4d_row_pitch(y) : 0;
    if (gp < 0 || qp < 0 || sp < 0 || yp < 0) return R4D_NO(RAD_E_STRIDE);
    const int mode = act_mode(a, 0);                 /* silu: the gated MLP */
    if (mode < 0) return R4D_NO(RAD_E_UNSUPPORTED);
    const int e = gated_quant_fp8_launch(r4d_addr(gu), y ? r4d_addr(y) : 0, r4d_addr(q),
                                         r4d_addr(sc), (int)M, (int)K, mode, (int)gp, (int)yp,
                                         (int)qp, (int)sp, stream, rot, q->dtype == RAD_I8, var,
                                         f32 ? 1u : qf32_env(), f32in);
    return e == 0 ? RAD_OK : RAD_E_SHAPE;
}

extern "C" int r4d_rad_gated_quant_fp8(const RadArgs* a, RadStream stream) {
    return rad_gated_quant_fp8(a, stream, false);
}

/* The rotated form is a separate op for the same reason as had_quant_act_fp8 (different codes in
 * the same shape). It pairs only with a down-projection weight stored at dtype w4a8h. */
extern "C" int r4d_rad_gated_had_quant_fp8(const RadArgs* a, RadStream stream) {
    return rad_gated_quant_fp8(a, stream, true);
}

/* Its int8 twin, had_quant_act_i8g's codes: pairs only with a weight stored at dtype i8a8h. */
extern "C" int r4d_rad_gated_had_quant_i8g(const RadArgs* a, RadStream stream) {
    return rad_gated_quant_fp8(a, stream, true, true);
}

/* ... with the codes taken of the f32 product rather than its bf16 rounding. Its own op, as
 * rmsnorm_had_quant_i8g_r32 is: not the pair's bytes, and gated_had_quant_i8g's schema is
 * gated_quant_fp8's, which has no parameter for it. */
extern "C" int r4d_rad_gated_had_quant_i8g_f32(const RadArgs* a, RadStream stream) {
    return rad_gated_quant_fp8(a, stream, true, true, true);
}

/* ... over an f32 gate_up, an f32 gate_up GEMM's output (gemm_nt_q_f32): its own op because the
 * input's element is the schema's, and gated_had_quant_i8g_f32's callers declare bf16. */
extern "C" int r4d_rad_gated_had_quant_i8g_f32in(const RadArgs* a, RadStream stream) {
    return rad_gated_quant_fp8(a, stream, true, true, true, true);
}

/* Elements between consecutive `width`-wide rows, as r4d_gdn.cpp's gn_row_pitch: a
 * [.., heads, width] operand steps by the stride of the second-to-last axis; a flattened one is
 * contiguous and steps by `width`. This reads a column view of an interleaved projection (a gated
 * attention's gate). */
static long long tq_pitch(const RadTensor* t, long long width) {
    if (!t || t->rank < 1) return -1;
    if (t->shape[t->rank - 1] != width) return r4d_contig(t) ? width : -1;
    if (t->stride[t->rank - 1] != 1) return -1;
    if (t->rank == 1) return width;
    /* Rows must also be uniformly spaced: a [T, n_head, head_dim] column view flattens to
     * T * n_head rows only if T's stride is n_head of them, which fails if an outer axis was also
     * sliced. Refuse otherwise; a wrong pitch would read the next head's gate. */
    for (int i = (int)t->rank - 2; i >= 1; --i)
        if (t->stride[i - 1] != t->shape[i] * t->stride[i]) return -1;
    return t->stride[t->rank - 2];
}

/* Two-operand form of gated_quant_fp8 for gated attention: `x` is the attention output and the
 * gate a column view of the [q|gate] projection. The gate offset comes from the view, so there is
 * no `gate_offset` parameter. */
extern "C" int r4d_rad_gate_quant_fp8(const RadArgs* a, RadStream stream) {
    const RadTensor* g  = r4d_opt(a, TQ_G);
    const RadTensor* x  = r4d_opt(a, TQ_X);
    const RadTensor* q  = r4d_opt(a, TQ_Q);
    const RadTensor* sc = r4d_opt(a, TQ_S);
    const RadTensor* y  = r4d_opt(a, TQ_Y);
    if (!g || !x || !q || !sc) return R4D_NO(RAD_E_INVAL);
    if (q->dtype != RAD_F8E4M3 && q->dtype != RAD_I8) return R4D_NO(RAD_E_DTYPE);
    /* M is numel(x) / n. The `M` parameter is the band's declared maximum, not this issue's, and
     * shape[0] counts tokens while a row here is a (token, head) pair. */
    const long long K = r4d_geti_or(a, "n", 0);
    const long long grp = r4d_quant_act_fp8_group();
    if (K <= 0 || r4d_numel(x) % K) return R4D_NO(RAD_E_SHAPE);
    const long long M = r4d_numel(x) / K;
    if (M <= 0) return R4D_NO(RAD_E_SHAPE);
    const long long nkb = (K + grp - 1) / grp;
    if (r4d_geti_or(a, "group", grp) != grp) return R4D_NO(RAD_E_SHAPE);
    if (r4d_numel(g) < M * K) return R4D_NO(RAD_E_SHAPE);
    if (r4d_numel(q) < M * K || r4d_numel(sc) < M * nkb) return R4D_NO(RAD_E_SHAPE);
    if (y && r4d_numel(y) < M * K) return R4D_NO(RAD_E_SHAPE);
    const long long gp = tq_pitch(g, K), xp = tq_pitch(x, K);
    const long long qp = tq_pitch(q, K), sp = tq_pitch(sc, nkb);
    const long long yp = y ? tq_pitch(y, K) : 0;
    if (gp < 0 || xp < 0 || qp < 0 || sp < 0 || yp < 0) return R4D_NO(RAD_E_STRIDE);
    const int mode = act_mode(a, 1);                 /* sigmoid: gated attention */
    if (mode < 0) return R4D_NO(RAD_E_UNSUPPORTED);
    const int e = gate_quant_fp8_emit(r4d_addr(g), r4d_addr(x), y ? r4d_addr(y) : 0,
                                      r4d_addr(q), r4d_addr(sc), (int)M, (int)K, mode,
                                      (int)gp, (int)xp, (int)yp, (int)qp, (int)sp, stream,
                                      q->dtype == RAD_I8);
    return e == 0 ? RAD_OK : RAD_E_SHAPE;
}

