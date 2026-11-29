/* v20_quant_i8.hip -- per-row symmetric int8 activation quantiser for Vega 20 (MI60, gfx906, wave64).
 *
 * Contract (matches libref/ref_quant.cpp:ref_quant_act_i8 bit-for-bit):
 *   x    [rows, n]       bf16, element row pitch x_ld >= n
 *   q    [rows, n]       i8, dense, stored in step order (`i8_step_pos`, swaps bits 2 and 3), n % 16 == 0
 *   s    [rows]          f32, one scale per row at pitch s_ld >= 1:
 *                          scale = fmaxf(amax, 1e-8f) / 127.0f
 *                          q[i8_step_pos(c)] = f32_to_i8_rtne(x[c] * (1.0f / scale))
 *   asum [n/group, Mpad] f32, optional, group-major, Mpad = ceil(rows/16)*16 (rows M..Mpad-1 untouched)
 */

#include "v20_common.h"
#include "v20_args.h"
#include "v20_plugin.h"

namespace {

constexpr uint32_t kThreads     = 256;            /* 4 wave64s */
constexpr uint32_t kWaves       = kThreads / kWave;
constexpr uint32_t kColsPerLane = 4;              /* one dword of i8 codes per lane */
constexpr uint32_t kI8MaxGroups = 512;            /* LDS code-sum capacity (up to K = 65536 @ g=128) */

constexpr float kTopI8   = 127.0f;
constexpr float kI8Floor = 1e-8f;

/* Self-inverse step-order permutation: swaps bits 2 and 3 (middle two dwords of each 16-byte step).
 * Preserves c % 4, so a lane's four columns stay one aligned 32-bit store. */
__device__ __forceinline__ uint32_t i8_step_pos(uint32_t c) {
    return (c & ~12u) | ((c & 4u) << 1) | ((c & 8u) >> 1);
}

template <bool ALIGNED8>
__device__ __forceinline__ void load_bf16x4(const uint16_t* __restrict__ xr, uint32_t c,
                                            float& v0, float& v1, float& v2, float& v3) {
    if constexpr (ALIGNED8) {
        const v20_u32x2 p = *(const __attribute__((address_space(1))) v20_u32x2*)(xr + c);
        v0 = bf16w_lo(p.x);
        v1 = bf16w_hi(p.x);
        v2 = bf16w_lo(p.y);
        v3 = bf16w_hi(p.y);
    } else {
        v0 = bf16_to_f32((uint16_t)ldg_u16(xr + c + 0));
        v1 = bf16_to_f32((uint16_t)ldg_u16(xr + c + 1));
        v2 = bf16_to_f32((uint16_t)ldg_u16(xr + c + 2));
        v3 = bf16_to_f32((uint16_t)ldg_u16(xr + c + 3));
    }
}

template <bool ASUM, bool ALIGNED8>
__global__ __launch_bounds__(kThreads) V20_WAVES(4) void quant_act_i8_kernel(
    const uint16_t* __restrict__ x, uint8_t* __restrict__ q, float* __restrict__ s,
    float* __restrict__ asum, uint32_t n, uint32_t group, uint32_t x_ld, uint32_t s_ld,
    uint32_t mpad) {
    __shared__ float red[kWaves];
    __shared__ int gs[ASUM ? kI8MaxGroups : 1];

    const uint32_t row = blockIdx.x;
    const uint16_t* __restrict__ xr = x + (size_t)row * x_ld;
    uint8_t* __restrict__ qr = q + (size_t)row * n;
    const uint32_t ngrp = ASUM ? (n / group) : 0u;

    if constexpr (ASUM) {
        for (uint32_t g = threadIdx.x; g < ngrp; g += kThreads) gs[g] = 0;
    }

    /* Pass 1: row absmax (n % 16 == 0, so c..c+3 are always in bounds). */
    float am = 0.0f;
    for (uint32_t c = threadIdx.x * kColsPerLane; c < n; c += kThreads * kColsPerLane) {
        float v0, v1, v2, v3;
        load_bf16x4<ALIGNED8>(xr, c, v0, v1, v2, v3);
        am = fmaxf(am, fabsf(v0));
        am = fmaxf(am, fabsf(v1));
        am = fmaxf(am, fabsf(v2));
        am = fmaxf(am, fabsf(v3));
    }

    /* block_max issues __syncthreads(), which also synchronises gs[] zeroing above. */
    const float scale = fmaxf(block_max<kThreads>(am, red), kI8Floor) / kTopI8;
    const float inv = 1.0f / scale;
    if (threadIdx.x == 0) s[(size_t)row * s_ld] = scale;

    /* Pass 2: quantise with RTNE and write step-ordered dwords. */
    for (uint32_t c = threadIdx.x * kColsPerLane; c < n; c += kThreads * kColsPerLane) {
        float v0, v1, v2, v3;
        load_bf16x4<ALIGNED8>(xr, c, v0, v1, v2, v3);
        const int8_t c0 = f32_to_i8_rtne(v0 * inv);
        const int8_t c1 = f32_to_i8_rtne(v1 * inv);
        const int8_t c2 = f32_to_i8_rtne(v2 * inv);
        const int8_t c3 = f32_to_i8_rtne(v3 * inv);
        const uint32_t w = (uint32_t)(uint8_t)c0
                         | ((uint32_t)(uint8_t)c1 << 8)
                         | ((uint32_t)(uint8_t)c2 << 16)
                         | ((uint32_t)(uint8_t)c3 << 24);
        *(uint32_t*)(qr + i8_step_pos(c)) = w;
        if constexpr (ASUM) {
            /* group % 4 == 0 and n % group == 0: all four columns share one group. */
            const int sum4 = (int)c0 + (int)c1 + (int)c2 + (int)c3;
            atomicAdd(&gs[c / group], sum4);
        }
    }

    if constexpr (ASUM) {
        __syncthreads();
        for (uint32_t g = threadIdx.x; g < ngrp; g += kThreads)
            asum[(size_t)g * mpad + row] = (float)gs[g];
    }
}

}  /* namespace */

enum { QAI_X = 0, QAI_Q, QAI_S, QAI_ASUM };

extern "C" int v20_rad_quant_act_i8(const RadArgs* a, RadStream stream) {
    if (!a) return V20_NO(RAD_E_INVAL);
    const RadTensor* x  = v20_opt(a, QAI_X);
    const RadTensor* q  = v20_opt(a, QAI_Q);
    const RadTensor* sc = v20_opt(a, QAI_S);
    const RadTensor* as = v20_opt(a, QAI_ASUM);
    if (!x || !q || !sc) return V20_NO(RAD_E_INVAL);

    if (!v20_is_bf16(x) || !v20_is_i8(q) || !v20_is_f32(sc)) return V20_NO(RAD_E_DTYPE);
    if (v20_has(as) && !v20_is_f32(as)) return V20_NO(RAD_E_DTYPE);

    const long long n = v20_geti_or(a, "n", x->rank >= 1 ? v20_dim(x, (int)x->rank - 1) : 0);
    if (n <= 0 || (n % 16) != 0 || n > 0x7fffffffLL) return V20_NO(RAD_E_SHAPE);

    long long rows = 0, qrows = 0, srows = 0;
    const long long x_ld = v20_rows_pitch(x, n, &rows);
    const long long q_ld = v20_rows_pitch(q, n, &qrows);
    const long long s_ld = v20_rows_pitch(sc, 1, &srows);
    if (x_ld < n || s_ld < 1) return V20_NO(RAD_E_STRIDE);
    if (rows <= 0 || rows > 0x7fffffffLL) return V20_NO(RAD_E_SHAPE);
    if (q_ld != n || qrows < rows || v20_numel(q) < rows * n) return V20_NO(RAD_E_SHAPE);
    if (srows < rows || v20_numel(sc) < rows) return V20_NO(RAD_E_SHAPE);
    if (!v20_aligned(v20_p(q), 4) || !v20_aligned(v20_p(sc), 4)) return V20_NO(RAD_E_ALIGN);

    uint32_t group = (uint32_t)n;
    uint32_t mpad = 0;
    if (v20_has(as)) {
        const long long g = v20_geti_or(a, "group", V20_ACT_GROUP);
        if (g < (long long)kColsPerLane || (g % kColsPerLane) != 0 || (n % g) != 0)
            return V20_NO(RAD_E_SHAPE);
        if (n / g > (long long)kI8MaxGroups) return V20_NO(RAD_E_SHAPE);
        if (!v20_contig(as)) return V20_NO(RAD_E_STRIDE);
        const long long mp = ((rows + 15) / 16) * 16;
        if (v20_numel(as) < (n / g) * mp) return V20_NO(RAD_E_SHAPE);
        group = (uint32_t)g;
        mpad = (uint32_t)mp;
    }

    const bool aligned8 = v20_aligned(v20_p(x), 8) && ((x_ld % 4) == 0);
    const hipStream_t st = (hipStream_t)stream;
    const dim3 grid((unsigned)rows), block(kThreads);

    if (v20_has(as)) {
        if (aligned8) {
            quant_act_i8_kernel<true, true><<<grid, block, 0, st>>>(
                (const uint16_t*)v20_p(x), (uint8_t*)v20_wp(q), (float*)v20_wp(sc),
                (float*)v20_wp(as), (uint32_t)n, group, (uint32_t)x_ld,
                (uint32_t)s_ld, mpad);
        } else {
            quant_act_i8_kernel<true, false><<<grid, block, 0, st>>>(
                (const uint16_t*)v20_p(x), (uint8_t*)v20_wp(q), (float*)v20_wp(sc),
                (float*)v20_wp(as), (uint32_t)n, group, (uint32_t)x_ld,
                (uint32_t)s_ld, mpad);
        }
    } else {
        if (aligned8) {
            quant_act_i8_kernel<false, true><<<grid, block, 0, st>>>(
                (const uint16_t*)v20_p(x), (uint8_t*)v20_wp(q), (float*)v20_wp(sc),
                (float*)nullptr, (uint32_t)n, group, (uint32_t)x_ld,
                (uint32_t)s_ld, mpad);
        } else {
            quant_act_i8_kernel<false, false><<<grid, block, 0, st>>>(
                (const uint16_t*)v20_p(x), (uint8_t*)v20_wp(q), (float*)v20_wp(sc),
                (float*)nullptr, (uint32_t)n, group, (uint32_t)x_ld,
                (uint32_t)s_ld, mpad);
        }
    }

    return hipGetLastError() == hipSuccess ? RAD_OK : V20_NO(RAD_E_DEVICE);
}
