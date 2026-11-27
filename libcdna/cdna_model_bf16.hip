/* cdna_model_bf16.hip -- norms, elementwise, activations, RoPE, KV store, and row gathers for
 * AMD CDNA (gfx908, Instinct MI100, Wave64).
 */

#include <hip/hip_runtime.h>
#include <math.h>
#include <stdlib.h>
#include <stdint.h>

#include "cdna_plugin.h"
#include "cdna_common.h"
#include "cdna_codecs.h"
#include "cdna_args.h"
#include "cdna_launch.h"
#include "rad_yarn.h"

namespace {

enum : int { kNThreads = 256, kNWaves = kNThreads / kWave };

__device__ __forceinline__ float dt_load(const uint16_t* p, int f16)
{
    const uint16_t v = *p;
    return f16 ? f16_to_f32(v) : bf16_to_f32(v);
}

__device__ __forceinline__ void dt_store(uint16_t* p, float x, int f16)
{
    *p = f16 ? f32_to_f16(x) : f32_to_bf16(x);
}

__device__ __forceinline__ float w_load(const void* w, int i, int wf, int f16)
{
    if (wf == 1) return ((const float*)w)[i];
    if (wf == 2) return f16_to_f32(((const uint16_t*)w)[i]);
    if (wf == 3) return bf16_to_f32(((const uint16_t*)w)[i]);
    return dt_load((const uint16_t*)w + i, f16);
}

/* ============================================================================ rmsnorm & rmsnorm_p */

template <int F16, int WF>
__global__ void __launch_bounds__(kNThreads)
rmsnorm_kernel(const uint16_t* __restrict__ x, const void* __restrict__ w,
               uint16_t* __restrict__ y, int n, long long x_ld, long long y_ld,
               float eps, float wadd, float mult)
{
    __shared__ float smem[kNWaves];
    const int row = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const uint16_t* xr = x + (long long)row * x_ld;
    uint16_t*       yr = y + (long long)row * y_ld;

    float sq = 0.0f;
    for (int i = tid; i < n; i += kNThreads) {
        const float v = dt_load(xr + i, F16);
        sq += v * v;
    }
    const float sum = block_sum<kNThreads>(sq, smem);
    const float s   = rsqrtf(sum / (float)n + eps) * mult;

    for (int i = tid; i < n; i += kNThreads) {
        const float v  = dt_load(xr + i, F16);
        const float wi = w ? (w_load(w, i, WF, F16) + wadd) : 1.0f;
        dt_store(yr + i, v * s * wi, F16);
    }
}

/* ========================================================================== rmsnorm_quant_fp8 */

template <int GROUP, bool HAS_RES, bool HAS_OUT, int WF>
__global__ void __launch_bounds__(kNThreads)
rmsnorm_quant_fp8_kernel(const uint16_t* __restrict__ x, uint16_t* __restrict__ res,
                         const void* __restrict__ w, uint8_t* __restrict__ q,
                         float* __restrict__ scale, uint16_t* __restrict__ out_bf16,
                         int n, long long x_ld, long long r_ld, long long q_ld,
                         long long s_ld, long long o_ld, float eps, float wadd)
{
    static_assert(GROUP % 4 == 0 && GROUP <= 512, "bad group");
    constexpr int kColsPerLane = 4;
    constexpr int kWaveCols    = kWave * kColsPerLane;          /* 256 on Wave64 */
    constexpr int kSub         = GROUP >= kWaveCols ? GROUP / kWaveCols : 1;
    constexpr int kPer         = GROUP <  kWaveCols ? kWaveCols / GROUP : 1;
    constexpr int kLanes       = GROUP <  kWaveCols ? GROUP / kColsPerLane : (int)kWave;
    constexpr int kGroupsWave  = kPer;                          /* 2 when GROUP=128 */
    constexpr int kGroupsPass  = kNWaves * kGroupsWave;         /* 8 groups = 1024 cols per pass */

    __shared__ float smem[kNWaves];
    const int row  = (int)blockIdx.x;
    const int tid  = (int)threadIdx.x;
    const int lane = tid & (kWave - 1);
    const int wid  = tid / kWave;

    const uint16_t* xr = x + (long long)row * x_ld;
    uint16_t*       rr = HAS_RES ? (res + (long long)row * r_ld) : nullptr;
    uint8_t*        qr = q + (long long)row * q_ld;
    float*          sr = scale + (long long)row * s_ld;
    uint16_t*       orow = HAS_OUT ? (out_bf16 + (long long)row * o_ld) : nullptr;

    float sq = 0.0f;
    for (int i = tid; i < n; i += kNThreads) {
        float v = bf16_to_f32(xr[i]);
        if constexpr (HAS_RES) {
            v += bf16_to_f32(rr[i]);
            const uint16_t rb = f32_to_bf16(v);
            rr[i] = rb;
            v = bf16_to_f32(rb);
        }
        sq += v * v;
    }
    const float sum = block_sum<kNThreads>(sq, smem);
    const float s   = rsqrtf(sum / (float)n + eps);

    const int ng = (n + GROUP - 1) / GROUP;
    for (int g_base = 0; g_base < ng; g_base += kGroupsPass) {
        const int g0 = g_base + wid * kGroupsWave;
        if (g0 >= ng) break;

        float vals[kSub][4];
        float amax = 0.0f;

#pragma unroll
        for (int sg = 0; sg < kSub; ++sg) {
            const int c0 = g0 * GROUP + sg * kWaveCols + lane * kColsPerLane;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c = c0 + j;
                float y = 0.0f;
                if (c < n) {
                    const float xv = HAS_RES ? bf16_to_f32(rr[c]) : bf16_to_f32(xr[c]);
                    const float wi = w_load(w, c, WF, 0) + wadd;
                    const uint16_t yb = f32_to_bf16(xv * s * wi);
                    if constexpr (HAS_OUT) orow[c] = yb;
                    y = bf16_to_f32(yb);
                }
                vals[sg][j] = y;
                amax = fmaxf(amax, fabsf(y));
            }
        }

        amax = cdna_xor_max<kLanes>(amax);
        const float sc  = (amax > 0.0f) ? (amax * (1.0f / 448.0f)) : 1.0f;
        const float inv = (amax > 0.0f) ? (1.0f / sc) : 0.0f;
        const int g = g0 + (kPer > 1 ? lane / kLanes : 0);
        if ((lane & (kLanes - 1)) == 0 && g < ng)
            sr[g] = sc;

#pragma unroll
        for (int sg = 0; sg < kSub; ++sg) {
            const int c0 = g0 * GROUP + sg * kWaveCols + lane * kColsPerLane;
            if (c0 < n) {
                const uint8_t b0 = f32_to_e4m3(vals[sg][0] * inv);
                const uint8_t b1 = (c0 + 1 < n) ? f32_to_e4m3(vals[sg][1] * inv) : 0;
                const uint8_t b2 = (c0 + 2 < n) ? f32_to_e4m3(vals[sg][2] * inv) : 0;
                const uint8_t b3 = (c0 + 3 < n) ? f32_to_e4m3(vals[sg][3] * inv) : 0;
                *(uint32_t*)(qr + c0) = (uint32_t)b0 | ((uint32_t)b1 << 8) |
                                        ((uint32_t)b2 << 16) | ((uint32_t)b3 << 24);
            }
        }
    }
}

/* ========================================================================== rmsnorm_quant_i8g */

template <bool HAS_RES, bool HAS_POST, bool HAS_SCL, bool HAS_OUT, int WF>
__global__ void __launch_bounds__(kNThreads)
rmsnorm_quant_i8g_kernel(const uint16_t* __restrict__ x, uint16_t* __restrict__ res,
                         const void* __restrict__ w, const void* __restrict__ wp,
                         const void* __restrict__ sc_ptr, int sc_f32,
                         int8_t* __restrict__ q, float* __restrict__ scale,
                         uint16_t* __restrict__ out_bf16, int n,
                         long long x_ld, long long r_ld, long long o_ld,
                         float eps, float wadd)
{
    constexpr int GROUP        = 128;
    constexpr int kColsPerLane = 4;
    constexpr int kWaveCols    = kWave * kColsPerLane; /* 256 on Wave64 */
    constexpr int kPer         = kWaveCols / GROUP;    /* 2 groups per Wave64 wave */
    constexpr int kLanes       = GROUP / kColsPerLane; /* 32 lanes per group */
    constexpr int kGroupsPass  = kNWaves * kPer;       /* 8 groups = 1024 cols per pass */

    __shared__ float smem1[kNWaves], smem2[kNWaves];
    const int row  = (int)blockIdx.x;
    const int tid  = (int)threadIdx.x;
    const int lane = tid & (kWave - 1);
    const int wid  = tid / kWave;

    const uint16_t* xr   = x + (long long)row * x_ld;
    uint16_t*       rr   = HAS_RES ? (res + (long long)row * r_ld) : nullptr;
    int8_t*         qr   = q + (long long)row * n;
    float*          sr   = scale + (long long)row * (n / GROUP);
    uint16_t*       orow = HAS_OUT ? (out_bf16 + (long long)row * o_ld) : nullptr;

    float s1 = 0.0f;
    if constexpr (HAS_POST) {
        float sq1 = 0.0f;
        for (int i = tid; i < n; i += kNThreads) {
            const float v = bf16_to_f32(xr[i]);
            sq1 += v * v;
        }
        s1 = rsqrtf(block_sum<kNThreads>(sq1, smem1) / (float)n + eps);
    }

    const float sv = HAS_SCL
        ? (sc_f32 ? ((const float*)sc_ptr)[0] : bf16_to_f32(((const uint16_t*)sc_ptr)[0]))
        : 1.0f;

    float sq2 = 0.0f;
    for (int i = tid; i < n; i += kNThreads) {
        uint16_t vb = xr[i];
        if constexpr (HAS_RES) {
            if constexpr (HAS_POST) {
                const float wi = w_load(wp, i, WF, 0) + wadd;
                vb = f32_to_bf16(bf16_to_f32(vb) * s1 * wi);
            }
            vb = f32_to_bf16(bf16_to_f32(rr[i]) + bf16_to_f32(vb));
            if constexpr (HAS_SCL) {
                vb = f32_to_bf16(bf16_to_f32(vb) * sv);
            }
            rr[i] = vb;
        }
        const float vf = bf16_to_f32(vb);
        sq2 += vf * vf;
    }
    const float s2 = rsqrtf(block_sum<kNThreads>(sq2, smem2) / (float)n + eps);

    const int ng = n / GROUP;
    for (int g_base = 0; g_base < ng; g_base += kGroupsPass) {
        const int g0 = g_base + wid * kPer;
        if (g0 >= ng) break;

        float vals[4];
        float amax = 0.0f;
        const int c0 = g0 * GROUP + lane * kColsPerLane;

#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int c = c0 + j;
            float y = 0.0f;
            if (c < n) {
                const float xv = HAS_RES ? bf16_to_f32(rr[c]) : bf16_to_f32(xr[c]);
                const float wi = w_load(w, c, WF, 0) + wadd;
                const uint16_t yb = f32_to_bf16(xv * s2 * wi);
                if constexpr (HAS_OUT) orow[c] = yb;
                y = bf16_to_f32(yb);
            }
            vals[j] = y;
            amax = fmaxf(amax, fabsf(y));
        }

        amax = cdna_xor_max<kLanes>(amax);
        const float sc  = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 1.0f;
        const float inv = (amax > 0.0f) ? (1.0f / sc) : 0.0f;
        const int g = g0 + (lane / kLanes);
        if ((lane & (kLanes - 1)) == 0 && g < ng)
            sr[g] = sc;

        if (c0 < n) {
            const uint8_t b0 = (uint8_t)f32_to_i8_rne(vals[0] * inv);
            const uint8_t b1 = (uint8_t)f32_to_i8_rne(vals[1] * inv);
            const uint8_t b2 = (uint8_t)f32_to_i8_rne(vals[2] * inv);
            const uint8_t b3 = (uint8_t)f32_to_i8_rne(vals[3] * inv);
            *(uint32_t*)(qr + c0) = (uint32_t)b0 | ((uint32_t)b1 << 8) |
                                    ((uint32_t)b2 << 16) | ((uint32_t)b3 << 24);
        }
    }
}

/* Fast register-cached `rmsnorm_quant_i8g` for `n <= 1024 * EPT` (e.g. n = 5376 with 1024 threads,
 * EPT = 6): loads `x`, `res`, `wp`, and `w` into registers ONCE at the top of the kernel, keeps
 * them in registers across the reductions, stages the normalized bf16 row in LDS `ybuf`, and
 * quantizes all 128-column groups in 1-2 passes across 16 Wave64 waves (32 half-waves). */
template <int EPT, bool HAS_RES, bool HAS_POST, bool HAS_SCL, bool HAS_OUT, int WF>
__global__ void __launch_bounds__(1024)
rmsnorm_quant_i8g_reg_kernel(const uint16_t* __restrict__ x, uint16_t* __restrict__ res,
                             const void* __restrict__ w, const void* __restrict__ wp,
                             const void* __restrict__ sc_ptr, int sc_f32,
                             int8_t* __restrict__ q, float* __restrict__ scale,
                             uint16_t* __restrict__ out_bf16, int n,
                             long long x_ld, long long r_ld, long long o_ld,
                             float eps, float wadd)
{
    constexpr int THR          = 1024;
    constexpr int NWAVES       = THR / kWave; /* 16 waves of 64 */
    constexpr int GROUP        = 128;
    constexpr int kColsPerLane = 4;
    constexpr int kWaveCols    = kWave * kColsPerLane; /* 256 */
    constexpr int kPer         = kWaveCols / GROUP;    /* 2 groups per Wave64 wave */
    constexpr int kLanes       = GROUP / kColsPerLane; /* 32 lanes per group */
    constexpr int kGroupsPass  = NWAVES * kPer;        /* 32 groups = 4096 cols per pass */

    extern __shared__ uint16_t ybuf[];
    __shared__ float smem1[NWAVES], smem2[NWAVES];

    const int row  = (int)blockIdx.x;
    const int tid  = (int)threadIdx.x;
    const int lane = tid & (kWave - 1);
    const int wid  = tid / kWave;

    const uint16_t* xr   = x + (long long)row * x_ld;
    uint16_t*       rr   = HAS_RES ? (res + (long long)row * r_ld) : nullptr;
    int8_t*         qr   = q + (long long)row * n;
    float*          sr   = scale + (long long)row * (n / GROUP);
    uint16_t*       orow = HAS_OUT ? (out_bf16 + (long long)row * o_ld) : nullptr;

    uint16_t xv[EPT], rv[EPT];
    float g_wp[EPT], g_w[EPT];
#pragma unroll
    for (int e = 0; e < EPT; ++e) {
        const int i = tid + e * THR;
        xv[e] = 0; rv[e] = 0; g_wp[e] = 0.0f; g_w[e] = 0.0f;
        if (i < n) {
            xv[e] = xr[i];
            if constexpr (HAS_RES)  rv[e]   = rr[i];
            if constexpr (HAS_POST) g_wp[e] = w_load(wp, i, WF, 0) + wadd;
            g_w[e] = w_load(w, i, WF, 0) + wadd;
        }
    }

    float s1 = 0.0f;
    if constexpr (HAS_POST) {
        float sq1 = 0.0f;
#pragma unroll
        for (int e = 0; e < EPT; ++e) {
            if (tid + e * THR < n) {
                const float v = bf16_to_f32(xv[e]);
                sq1 += v * v;
            }
        }
        s1 = rsqrtf(block_sum<THR>(sq1, smem1) / (float)n + eps);
    }

    const float sv = HAS_SCL
        ? (sc_f32 ? ((const float*)sc_ptr)[0] : bf16_to_f32(((const uint16_t*)sc_ptr)[0]))
        : 1.0f;

    float sq2 = 0.0f;
#pragma unroll
    for (int e = 0; e < EPT; ++e) {
        const int i = tid + e * THR;
        if (i < n) {
            uint16_t vb = xv[e];
            if constexpr (HAS_RES) {
                if constexpr (HAS_POST) {
                    vb = f32_to_bf16(bf16_to_f32(vb) * s1 * g_wp[e]);
                }
                vb = f32_to_bf16(bf16_to_f32(rv[e]) + bf16_to_f32(vb));
                if constexpr (HAS_SCL) {
                    vb = f32_to_bf16(bf16_to_f32(vb) * sv);
                }
                rr[i] = vb;
            }
            xv[e] = vb;
            const float vf = bf16_to_f32(vb);
            sq2 += vf * vf;
        }
    }
    const float s2 = rsqrtf(block_sum<THR>(sq2, smem2) / (float)n + eps);

#pragma unroll
    for (int e = 0; e < EPT; ++e) {
        const int i = tid + e * THR;
        if (i < n) {
            const uint16_t yb = f32_to_bf16(bf16_to_f32(xv[e]) * s2 * g_w[e]);
            ybuf[i] = yb;
            if constexpr (HAS_OUT) orow[i] = yb;
        }
    }
    __syncthreads();

    const int ng = n / GROUP;
    for (int g_base = 0; g_base < ng; g_base += kGroupsPass) {
        const int g0 = g_base + wid * kPer;
        if (g0 >= ng) break;
        const int c0 = g0 * GROUP + lane * kColsPerLane;
        float vals[4];
        float amax = 0.0f;
        if (c0 < n) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float y = bf16_to_f32(ybuf[c0 + j]);
                vals[j] = y;
                amax = fmaxf(amax, fabsf(y));
            }
        }
        amax = cdna_xor_max<kLanes>(amax);
        const float sc  = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 1.0f;
        const float inv = (amax > 0.0f) ? (1.0f / sc) : 0.0f;
        const int g = g0 + (lane / kLanes);
        if ((lane & (kLanes - 1)) == 0 && g < ng)
            sr[g] = sc;

        if (c0 < n) {
            const uint8_t b0 = (uint8_t)f32_to_i8_rne(vals[0] * inv);
            const uint8_t b1 = (uint8_t)f32_to_i8_rne(vals[1] * inv);
            const uint8_t b2 = (uint8_t)f32_to_i8_rne(vals[2] * inv);
            const uint8_t b3 = (uint8_t)f32_to_i8_rne(vals[3] * inv);
            *(uint32_t*)(qr + c0) = (uint32_t)b0 | ((uint32_t)b1 << 8) |
                                    ((uint32_t)b2 << 16) | ((uint32_t)b3 << 24);
        }
    }
}

__device__ __forceinline__ void fwht128_wave64_norm(float& v0, float& v1, int lane)
{
    {
        const float a = v0, b = v1;
        v0 = a + b;
        v1 = a - b;
    }
    #define FWHT_STAGE(MASK)                                        \
        do {                                                        \
            const float p0 = cdna_xor_lane<MASK>(v0);               \
            const float p1 = cdna_xor_lane<MASK>(v1);               \
            const bool  hi = (lane & (MASK)) != 0;                  \
            v0 = hi ? (p0 - v0) : (v0 + p0);                        \
            v1 = hi ? (p1 - v1) : (v1 + p1);                        \
        } while (0)
    FWHT_STAGE(1);
    FWHT_STAGE(2);
    FWHT_STAGE(4);
    FWHT_STAGE(8);
    FWHT_STAGE(16);
    FWHT_STAGE(32);
    #undef FWHT_STAGE
}

template <int GROUP, bool HAS_RES, bool HAS_OUT, int WF>
__global__ void __launch_bounds__(kNThreads)
rmsnorm_had_quant_i8g_kernel(const uint16_t* __restrict__ x, uint16_t* __restrict__ res,
                             const void* __restrict__ w, int8_t* __restrict__ q,
                             float* __restrict__ scale, uint16_t* __restrict__ out_bf16,
                             int n, long long x_ld, long long r_ld, long long q_ld,
                             long long s_ld, long long o_ld, float eps, float wadd)
{
    static_assert(GROUP == 128 || GROUP == 256, "GROUP must be 128 or 256");
    constexpr int kBlocks = GROUP / 128;

    __shared__ float smem[kNWaves];
    const int row  = (int)blockIdx.x;
    const int tid  = (int)threadIdx.x;
    const int lane = tid & (kWave - 1);
    const int wid  = tid / kWave;

    const uint16_t* xr   = x + (long long)row * x_ld;
    uint16_t*       rr   = HAS_RES ? (res + (long long)row * r_ld) : nullptr;
    int8_t*         qr   = q + (long long)row * q_ld;
    float*          sr   = scale + (long long)row * s_ld;
    uint16_t*       orow = HAS_OUT ? (out_bf16 + (long long)row * o_ld) : nullptr;

    float sq = 0.0f;
    for (int i = tid; i < n; i += kNThreads) {
        float v = bf16_to_f32(xr[i]);
        if constexpr (HAS_RES) {
            v += bf16_to_f32(rr[i]);
            const uint16_t rb = f32_to_bf16(v);
            rr[i] = rb;
            v = bf16_to_f32(rb);
        }
        sq += v * v;
    }
    const float sum = block_sum<kNThreads>(sq, smem);
    const float s   = rsqrtf(sum / (float)n + eps);

    const int ng = n / GROUP;
    for (int g = wid; g < ng; g += kNWaves) {
        float v0[kBlocks], v1[kBlocks];
        float amax = 0.0f;

#pragma unroll
        for (int b = 0; b < kBlocks; ++b) {
            const int c = g * GROUP + b * 128 + 2 * lane;
            const float xv0 = HAS_RES ? bf16_to_f32(rr[c])     : bf16_to_f32(xr[c]);
            const float xv1 = HAS_RES ? bf16_to_f32(rr[c + 1]) : bf16_to_f32(xr[c + 1]);
            const float wi0 = w_load(w, c,     WF, 0) + wadd;
            const float wi1 = w_load(w, c + 1, WF, 0) + wadd;
            const uint16_t yb0 = f32_to_bf16(xv0 * s * wi0);
            const uint16_t yb1 = f32_to_bf16(xv1 * s * wi1);
            if constexpr (HAS_OUT) {
                orow[c]     = yb0;
                orow[c + 1] = yb1;
            }
            v0[b] = bf16_to_f32(yb0);
            v1[b] = bf16_to_f32(yb1);
            fwht128_wave64_norm(v0[b], v1[b], lane);
            amax = fmaxf(amax, fmaxf(fabsf(v0[b]), fabsf(v1[b])));
        }

        amax = wave_max(amax);
        const float sc  = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 1.0f;
        const float inv = (amax > 0.0f) ? (1.0f / sc) : 0.0f;
        if (lane == 0)
            sr[g] = sc;

#pragma unroll
        for (int b = 0; b < kBlocks; ++b) {
            const int c = g * GROUP + b * 128 + 2 * lane;
            const uint8_t q0 = (uint8_t)f32_to_i8_rne(v0[b] * inv);
            const uint8_t q1 = (uint8_t)f32_to_i8_rne(v1[b] * inv);
            *(uint16_t*)(qr + c) = (uint16_t)q0 | ((uint16_t)q1 << 8);
        }
    }
}

/* ================================================================================== layernorm */

template <int F16>
__global__ void __launch_bounds__(kNThreads)
layernorm_kernel(const uint16_t* __restrict__ x, const void* __restrict__ w,
                 const void* __restrict__ b, uint16_t* __restrict__ y,
                 int n, long long x_ld, long long y_ld, float eps, int wf, int bf)
{
    __shared__ float smem[kNWaves];
    const int row = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const uint16_t* xr = x + (long long)row * x_ld;
    uint16_t*       yr = y + (long long)row * y_ld;

    float s = 0.0f;
    for (int i = tid; i < n; i += kNThreads) s += dt_load(xr + i, F16);
    const float mean = block_sum<kNThreads>(s, smem) / (float)n;

    float sq = 0.0f;
    for (int i = tid; i < n; i += kNThreads) {
        const float d = dt_load(xr + i, F16) - mean;
        sq += d * d;
    }
    const float rstd = rsqrtf(block_sum<kNThreads>(sq, smem) / (float)n + eps);

    for (int i = tid; i < n; i += kNThreads) {
        const float d  = dt_load(xr + i, F16) - mean;
        const float wi = w_load(w, i, wf, F16);
        const float bi = b ? w_load(b, i, bf, F16) : 0.0f;
        dt_store(yr + i, d * rstd * wi + bi, F16);
    }
}

/* ============================================================================ elementwise ops */

enum : int {
    OP_ADD = 0, OP_MUL = 1,
    OP_SILU = 0, OP_GELU = 1, OP_SIGMOID = 2,
    OP_SILU_MUL = 0, OP_GELU_MUL = 1, OP_SIGMOID_MUL = 2
};

__device__ __forceinline__ float act_eval(int op, float x)
{
    if (op == OP_SILU)    return x / (1.0f + expf(-x));
    if (op == OP_SIGMOID) return 1.0f / (1.0f + expf(-x));
    return 0.5f * x * (1.0f + erff(x * 0.70710678118654752440f));
}

__device__ __forceinline__ float gelu_tanh_f(float x)
{
    return 0.5f * x * (1.0f + tanhf(0.7978845608028654f * (x + 0.044715f * x * x * x)));
}

template <int F16, int OP>
__global__ void __launch_bounds__(kNThreads)
binary_kernel(const uint16_t* __restrict__ a, const uint16_t* __restrict__ b,
              uint16_t* __restrict__ y, long long M, long long n,
              long long a_ld, long long b_ld, long long y_ld, int b_bcast, float div_inv)
{
    const long long idx = (long long)blockIdx.x * kNThreads + threadIdx.x;
    const long long tot = M * n;
    if (idx >= tot) return;
    const long long r = idx / n, c = idx % n;
    const float av = dt_load(a + r * a_ld + c, F16);
    const float bv = dt_load(b + (b_bcast ? c : (r * b_ld + c)), F16);
    float rv = (OP == OP_ADD) ? (av + bv) : (av * bv);
    if (OP == OP_ADD && div_inv != 1.0f) {
        /* docs/OPS.md: y = rd(rd(a + b) / div) */
        const uint16_t tmp = F16 ? f32_to_f16(rv) : f32_to_bf16(rv);
        rv = (F16 ? f16_to_f32(tmp) : bf16_to_f32(tmp)) * div_inv;
    }
    dt_store(y + r * y_ld + c, rv, F16);
}

template <int OP>
__global__ void __launch_bounds__(kNThreads)
binary_f32_kernel(const float* __restrict__ a, const float* __restrict__ b,
                  float* __restrict__ y, long long M, long long n,
                  long long a_ld, long long b_ld, long long y_ld, int b_bcast, float div_inv)
{
    const long long idx = (long long)blockIdx.x * kNThreads + threadIdx.x;
    const long long tot = M * n;
    if (idx >= tot) return;
    const long long r = idx / n, c = idx % n;
    const float av = a[r * a_ld + c];
    const float bv = b[b_bcast ? c : (r * b_ld + c)];
    float rv = (OP == OP_ADD) ? (av + bv) : (av * bv);
    if (OP == OP_ADD && div_inv != 1.0f) rv *= div_inv;
    y[r * y_ld + c] = rv;
}

template <int F16, int SF>
__global__ void __launch_bounds__(kNThreads)
scale_kernel(const uint16_t* __restrict__ x, const void* __restrict__ s_ptr,
             uint16_t* __restrict__ y, long long M, long long n,
             long long x_ld, long long y_ld)
{
    const long long idx = (long long)blockIdx.x * kNThreads + threadIdx.x;
    if (idx >= M * n) return;
    const long long r = idx / n, c = idx % n;
    const float s = w_load(s_ptr, 0, SF, F16);
    dt_store(y + r * y_ld + c, dt_load(x + r * x_ld + c, F16) * s, F16);
}

/* Integer casts bypass f32 (ids above 2^24 survive); narrowing truncates, as libref's st_int. */
template <typename TF, typename TT>
__global__ void __launch_bounds__(kNThreads)
int_cast_kernel(const TF* __restrict__ x, TT* __restrict__ y, long long M, long long n,
                long long x_ld, long long y_ld)
{
    const long long idx = (long long)blockIdx.x * kNThreads + threadIdx.x;
    if (idx >= M * n) return;
    const long long r = idx / n, c = idx % n;
    y[r * y_ld + c] = (TT)x[r * x_ld + c];
}

template <typename T>
__global__ void __launch_bounds__(kNThreads)
fill_kernel(T* __restrict__ y, long long M, long long n, long long y_ld, T val)
{
    const long long idx = (long long)blockIdx.x * kNThreads + threadIdx.x;
    if (idx >= M * n) return;
    const long long r = idx / n, c = idx % n;
    y[r * y_ld + c] = val;
}

template <int F16, int OP>
__global__ void __launch_bounds__(kNThreads)
unary_kernel(const uint16_t* __restrict__ x, uint16_t* __restrict__ y,
             long long M, long long n, long long x_ld, long long y_ld)
{
    const long long idx = (long long)blockIdx.x * kNThreads + threadIdx.x;
    if (idx >= M * n) return;
    const long long r = idx / n, c = idx % n;
    const float v = dt_load(x + r * x_ld + c, F16);
    dt_store(y + r * y_ld + c, act_eval(OP, v), F16);
}

template <int F16, int OP>
__global__ void __launch_bounds__(kNThreads)
act_mul_kernel(const uint16_t* __restrict__ a, const uint16_t* __restrict__ b,
               uint16_t* __restrict__ y, long long M, long long n,
               long long a_ld, long long b_ld, long long y_ld, int b_bcast)
{
    const long long idx = (long long)blockIdx.x * kNThreads + threadIdx.x;
    if (idx >= M * n) return;
    const long long r = idx / n, c = idx % n;
    const float av = dt_load(a + r * a_ld + c, F16);
    const float bv = dt_load(b + (b_bcast ? c : (r * b_ld + c)), F16);
    /* docs/OPS.md: the activation is rounded to y's dtype before the product */
    float act;
    if constexpr (OP == 3) act = gelu_tanh_f(av);
    else if constexpr (OP == 4) {
        /* quick_gelu as libref: sigmoid of a * bf16(1.702), that product rounded to y's dtype
         * (the unfused mul-then-act_mul pair it replaces). */
        const float t = av * 1.703125f;
        act = 1.0f / (1.0f + expf(-(F16 ? f16_to_f32(f32_to_f16(t)) : bf16_to_f32(f32_to_bf16(t)))));
    } else act = act_eval(OP, av);
    const uint16_t ar = F16 ? f32_to_f16(act) : f32_to_bf16(act);
    const float af = F16 ? f16_to_f32(ar) : bf16_to_f32(ar);
    dt_store(y + r * y_ld + c, af * bv, F16);
}

template <int F16, int OP>
__global__ void __launch_bounds__(kNThreads)
gated_kernel(const uint16_t* __restrict__ gu, uint16_t* __restrict__ y,
             long long M, long long n, long long gu_ld, long long y_ld)
{
    const long long idx = (long long)blockIdx.x * kNThreads + threadIdx.x;
    if (idx >= M * n) return;
    const long long r = idx / n, c = idx % n;
    const uint16_t* row = gu + r * gu_ld;
    const float g = dt_load(row + c,     F16);
    const float u = dt_load(row + n + c, F16);
    const float a = (OP == OP_SILU_MUL) ? (g / (1.0f + expf(-g))) : gelu_tanh_f(g);
    dt_store(y + r * y_ld + c, a * u, F16);
}

template <int DT> /* 0 bf16, 1 f16, 2 f32 */
__global__ void __launch_bounds__(kNThreads)
softcap_kernel(void* __restrict__ x, const void* __restrict__ in,
               long long M, long long n, long long in_ld, long long y_ld, float cap, float inv_cap)
{
    const long long idx = (long long)blockIdx.x * kNThreads + threadIdx.x;
    if (idx >= M * n) return;
    const long long r = idx / n, c = idx % n;
    if constexpr (DT == 2) {
        const float v = ((const float*)in)[r * in_ld + c];
        ((float*)x)[r * y_ld + c] = cap * tanhf(v * inv_cap);
    } else {
        const float v = dt_load((const uint16_t*)in + r * in_ld + c, DT == 1);
        dt_store((uint16_t*)x + r * y_ld + c, cap * tanhf(v * inv_cap), DT == 1);
    }
}

template <int DT> /* 0 bf16, 1 f16, 2 f32 */
__global__ void __launch_bounds__(kNThreads)
softmax_kernel(const void* __restrict__ x, void* __restrict__ y,
               int n, long long x_ld, long long y_ld)
{
    __shared__ float smem[kNWaves];
    const int row = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;

    auto ld = [&](int i) -> float {
        if constexpr (DT == 2) return ((const float*)x)[(long long)row * x_ld + i];
        else return dt_load((const uint16_t*)x + (long long)row * x_ld + i, DT == 1);
    };
    auto st = [&](int i, float v) {
        if constexpr (DT == 2) ((float*)y)[(long long)row * y_ld + i] = v;
        else dt_store((uint16_t*)y + (long long)row * y_ld + i, v, DT == 1);
    };

    float m = -INFINITY;
    for (int i = tid; i < n; i += kNThreads) m = fmaxf(m, ld(i));
    const float rmax = block_max<kNThreads>(m, smem);

    float s = 0.0f;
    for (int i = tid; i < n; i += kNThreads) s += expf(ld(i) - rmax);
    const float rsum = block_sum<kNThreads>(s, smem);
    const float inv  = 1.0f / rsum;

    for (int i = tid; i < n; i += kNThreads) st(i, expf(ld(i) - rmax) * inv);
}

/* ---- cast ----------------------------------------------------------------------------------- */

template <int FROM, int TO> /* 0 bf16, 1 f16, 2 f32 */
__global__ void __launch_bounds__(kNThreads)
cast_kernel(const void* __restrict__ x, void* __restrict__ y,
            long long M, long long n, long long x_ld, long long y_ld)
{
    const long long idx = (long long)blockIdx.x * kNThreads + threadIdx.x;
    if (idx >= M * n) return;
    const long long r = idx / n, c = idx % n;
    float v;
    if constexpr (FROM == 0) v = bf16_to_f32(((const uint16_t*)x)[r * x_ld + c]);
    if constexpr (FROM == 1) v = f16_to_f32 (((const uint16_t*)x)[r * x_ld + c]);
    if constexpr (FROM == 2) v = ((const float*)x)[r * x_ld + c];
    if constexpr (TO   == 0) ((uint16_t*)y)[r * y_ld + c] = f32_to_bf16(v);
    if constexpr (TO   == 1) ((uint16_t*)y)[r * y_ld + c] = f32_to_f16(v);
    if constexpr (TO   == 2) ((float*)   y)[r * y_ld + c] = v;
}

/* ======================================================================================= rope */

enum : int { ROPE_NEOX = 0, ROPE_GPTJ = 1, ROPE_MROPE = 2, ROPE_IMROPE = 3, ROPE_AXIAL = 4 };

/* Up to 8 position sections (mrope/axial): section c owns frequencies [start[c], start[c+1]). */
struct RopeSec {
    int n;
    int start[9];
};

template <int F16, int MODE, int POS64>
__global__ void __launch_bounds__(kNThreads)
rope_kernel(uint16_t* __restrict__ qkv, const void* __restrict__ pos,
            int M, int head_dim, int n_rot_heads, int pair_span, int nfreq, int ladder_dim,
            long long row_stride, float theta, float scale,
            int s0, int s1, int s2, long long pos_c_stride,
            RadYarn y, RadLlama3 l3, RopeSec sec)
{
    const int half = pair_span >> 1;
    const long long tot = (long long)M * n_rot_heads * nfreq;
    const long long idx = (long long)blockIdx.x * kNThreads + threadIdx.x;
    if (idx >= tot) return;

    const int p = (int)(idx % nfreq);
    const int h = (int)((idx / nfreq) % n_rot_heads);
    const int m = (int)(idx / ((long long)nfreq * n_rot_heads));

    auto read_pos = [&](int comp) -> float {
        const long long off = (long long)comp * pos_c_stride + m;
        const float raw = (POS64 == 1) ? (float)((const int64_t*)pos)[off]
                        : (POS64 == 2) ? ((const float*)pos)[off]
                                       : (float)((const int32_t*)pos)[off];
        return (scale != 0.0f) ? (raw / scale) : raw;
    };

    int comp = 0;
    if constexpr (MODE == ROPE_MROPE || MODE == ROPE_AXIAL) {
        while (comp + 1 < sec.n && p >= sec.start[comp + 1]) ++comp;
    } else if constexpr (MODE == ROPE_IMROPE) {
        const int c = p % 3;
        if (c == 1 && p < 3 * s1) comp = 1;
        else if (c == 2 && p < 3 * s2) comp = 2;
    }
    (void)s0;

    const float position = read_pos(comp);
    float freq;
    if constexpr (MODE == ROPE_AXIAL) {
        /* Each section on its own ladder theta^(-2j / (2 * s_c)). */
        const int j  = p - sec.start[comp];
        const int sc = sec.start[comp + 1] - sec.start[comp];
        freq = 1.0f / (float)pow((double)theta, (double)((float)(2 * j) / (float)(2 * sc)));
    } else {
        const float inv = 1.0f / (float)pow((double)theta, (double)((float)(2 * p) / (float)ladder_dim));
        freq = l3.frequency(y.frequency(inv, p));
    }
    const float angle = position * freq;
    const float cs = cosf(angle) * y.magnitude;
    const float sn = sinf(angle) * y.magnitude;

    uint16_t* head = qkv + (long long)m * row_stride + (long long)h * head_dim;
    int i0, i1;
    if constexpr (MODE == ROPE_GPTJ) {
        i0 = 2 * p;
        i1 = 2 * p + 1;
    } else {
        i0 = p;
        i1 = p + half;
    }
    const float x0 = dt_load(head + i0, F16);
    const float x1 = dt_load(head + i1, F16);
    dt_store(head + i0, x0 * cs - x1 * sn, F16);
    dt_store(head + i1, x0 * sn + x1 * cs, F16);
}

/* grid_embed: x += the side x side position table resampled bilinearly (corners aligned, edge taps
 * clamped) to each row's grid, the four taps summed in f32 and rounded to x's dtype before the add
 * (libref's ref_grid_embed). coord is [4, M]: row, column, grid height, grid width. */
template <int XF16, int TF>   /* TF: 0 bf16, 1 f16, 2 f32 table */
__global__ void __launch_bounds__(kNThreads)
grid_embed_kernel(uint16_t* __restrict__ x, const void* __restrict__ tab, const int32_t* __restrict__ crd,
                  int rows, int n, int side, long long x_ld, long long t_ld, long long cs, long long ms)
{
    const int r = (int)blockIdx.x;
    if (r >= rows) return;
    const int gr = crd[0 * cs + (long long)r * ms], gc = crd[1 * cs + (long long)r * ms];
    const int gh = crd[2 * cs + (long long)r * ms], gw = crd[3 * cs + (long long)r * ms];
    int th[2], tw[2];
    float wh[2], ww[2];
    auto axis = [&](int idx, int size, int* t, float* w) {
        const float src = (float)idx * (float)(side - 1) / (float)(size - 1 > 1 ? size - 1 : 1);
        const float fl = floorf(src);
        for (int k = 0; k < 2; ++k) {
            const int tap = (int)fl + k;
            t[k] = tap < 0 ? 0 : (tap > side - 1 ? side - 1 : tap);
            const float d = fabsf(src - fl - (float)k);
            w[k] = 1.0f - d > 0.0f ? 1.0f - d : 0.0f;
        }
    };
    axis(gr, gh, th, wh);
    axis(gc, gw, tw, ww);
    auto ld = [&](long long row, int i) -> float {
        if constexpr (TF == 2) return ((const float*)tab)[row * t_ld + i];
        else return dt_load((const uint16_t*)tab + row * t_ld + i, TF == 1);
    };
    uint16_t* xr = x + (long long)r * x_ld;
    for (int i = (int)threadIdx.x; i < n; i += kNThreads) {
        float acc = 0.0f;
        for (int ki = 0; ki < 2; ++ki)
            for (int kj = 0; kj < 2; ++kj)
                acc += ld((long long)th[ki] * side + tw[kj], i) * (wh[ki] * ww[kj]);
        const float pe = XF16 ? f16_to_f32(f32_to_f16(acc)) : bf16_to_f32(f32_to_bf16(acc));
        dt_store(xr + i, dt_load(xr + i, XF16) + pe, XF16);
    }
}

/* rope_table: cos/sin for the positions a step names, at each position's own row of a [rows, rot]
 * plane, cos in the first half and sin in the second; `rope`'s angles exactly (libref's
 * ref_rope_table). A negative or out-of-range position writes nothing. */
template <int DT> /* 0 bf16, 1 f16, 2 f32 */
__global__ void __launch_bounds__(kNThreads)
rope_table_kernel(const void* __restrict__ pos, int pos_kind, void* __restrict__ cs, int M, int rot,
                  long long rows, int den, float theta, float scale, RadYarn y)
{
    const int half = rot >> 1;
    const long long idx = (long long)blockIdx.x * kNThreads + threadIdx.x;
    if (idx >= (long long)M * half) return;
    const int m = (int)(idx / half), i = (int)(idx % half);
    const long long pp = (pos_kind == 1) ? ((const int64_t*)pos)[m] : (long long)((const int32_t*)pos)[m];
    if (pp < 0 || pp >= rows) return;
    const float p   = (float)pp / (scale != 0.0f ? scale : 1.0f);
    const float inv = y.frequency(1.0f / (float)pow((double)theta, (double)((float)(2 * i) / (float)den)), i);
    const float ang = p * inv;
    const float c = cosf(ang) * y.magnitude, s = sinf(ang) * y.magnitude;
    const long long o = pp * rot + i;
    if constexpr (DT == 2) { ((float*)cs)[o] = c; ((float*)cs)[o + half] = s; }
    else { dt_store((uint16_t*)cs + o, c, DT == 1); dt_store((uint16_t*)cs + o + half, s, DT == 1); }
}

/* =================================================================================== kv_store */

template <int IN_F16, int KV_KIND> /* KV_KIND: 0 bf16, 1 f16, 2 fp8_e4m3 */
__global__ void __launch_bounds__(kNThreads)
kv_store_kernel(const uint16_t* __restrict__ k, const uint16_t* __restrict__ v,
                const int32_t* __restrict__ slots, void* __restrict__ cache,
                int M, int kv_heads, int head_dim, int block_size, long long n_slots,
                long long k_ld, long long v_ld,
                long long cb_nb0, long long cb_nb1, long long cb_nb2,
                float k_inv_scale, float v_inv_scale)
{
    const int row_elems = kv_heads * head_dim;
    const long long tot = (long long)M * row_elems;
    const long long idx = (long long)blockIdx.x * kNThreads + threadIdx.x;
    if (idx >= tot) return;

    const int m  = (int)(idx / row_elems);
    const int rem = (int)(idx % row_elems);
    const int h  = rem / head_dim;
    const int d  = rem % head_dim;

    const int32_t slot = slots[m];
    if (slot < 0 || slot >= n_slots) return;

    const int blk = slot / block_size;
    const int off = slot % block_size;
    const long long base = (long long)blk * cb_nb0 + (long long)h * cb_nb1 + (long long)off * cb_nb2;

    const float kv = dt_load(k + (long long)m * k_ld + rem, IN_F16);
    const float vv = dt_load(v + (long long)m * v_ld + rem, IN_F16);

    if constexpr (KV_KIND == 0) {
        uint16_t* dst = (uint16_t*)cache + base;
        dst[d]            = f32_to_bf16(kv);
        dst[head_dim + d] = f32_to_bf16(vv);
    } else if constexpr (KV_KIND == 1) {
        uint16_t* dst = (uint16_t*)cache + base;
        dst[d]            = f32_to_f16(kv);
        dst[head_dim + d] = f32_to_f16(vv);
    } else {
        uint8_t* dst = (uint8_t*)cache + base;
        dst[d]            = f32_to_e4m3(kv * k_inv_scale);
        dst[head_dim + d] = f32_to_e4m3(vv * v_inv_scale);
    }
}

template <int IN_F16>
__global__ void __launch_bounds__(kWave)
kv_store_i8_kernel(const uint16_t* __restrict__ k, const uint16_t* __restrict__ v,
                   const int32_t* __restrict__ slot_mapping, int8_t* __restrict__ cache,
                   int M, int kv_heads, int head_dim, int block_size, long long n_slots,
                   long long k_ld, long long v_ld,
                   long long cb_nb0, long long cb_nb1, long long cb_nb2)
{
    /* One 64-lane wave per (m, h) head: computes absmax over K and V, stores the two f16 scales at
     * `2 * head_dim` and `2 * head_dim + 2`, and writes the int8 codes at `0 .. 2*head_dim - 1`. */
    const int mh = (int)blockIdx.x;
    if (mh >= M * kv_heads) return;
    const int m = mh / kv_heads;
    const int h = mh % kv_heads;
    const int32_t slot = slot_mapping[m];
    if (slot < 0 || slot >= n_slots) return;

    const int lane = (int)threadIdx.x;
    const int blk  = slot / block_size;
    const int off  = slot % block_size;
    int8_t* dst    = cache + (long long)blk * cb_nb0 + (long long)h * cb_nb1 + (long long)off * cb_nb2;
    const uint16_t* kr = k + (long long)m * k_ld + (long long)h * head_dim;
    const uint16_t* vr = v + (long long)m * v_ld + (long long)h * head_dim;

    float kam = 0.0f, vam = 0.0f;
    for (int d = lane; d < head_dim; d += kWave) {
        kam = fmaxf(kam, fabsf(dt_load(kr + d, IN_F16)));
        vam = fmaxf(vam, fabsf(dt_load(vr + d, IN_F16)));
    }
    kam = wave_max(kam);
    vam = wave_max(vam);

    const uint16_t kh = f32_to_f16(fminf(kam * (1.0f / 127.0f), 515.0f));
    const uint16_t vh = f32_to_f16(fminf(vam * (1.0f / 127.0f), 515.0f));
    const float ksc   = f16_to_f32(kh);
    const float vsc   = f16_to_f32(vh);
    const float kinv  = (ksc > 0.0f) ? (1.0f / ksc) : 0.0f;
    const float vinv  = (vsc > 0.0f) ? (1.0f / vsc) : 0.0f;

    for (int d = lane; d < head_dim; d += kWave) {
        dst[d]            = f32_to_i8_rne(dt_load(kr + d, IN_F16) * kinv);
        dst[head_dim + d] = f32_to_i8_rne(dt_load(vr + d, IN_F16) * vinv);
    }
    if (lane == 0) {
        __builtin_memcpy(dst + 2 * head_dim,     &kh, 2);
        __builtin_memcpy(dst + 2 * head_dim + 2, &vh, 2);
    }
}

/* ===================================================== embed_lookup, gather_rows, scatter_rows */

template <int F16>
__global__ void __launch_bounds__(kNThreads)
embed_lookup_kernel(const int32_t* __restrict__ tok, const uint16_t* __restrict__ wte,
                    uint16_t* __restrict__ x, int M, int n_embd, int n_vocab, int vocab_offset,
                    long long w_ld, long long x_ld, float wscale, int has_wscale,
                    uint16_t mult_bits, int has_mult)
{
    const long long tot = (long long)M * n_embd;
    const long long idx = (long long)blockIdx.x * kNThreads + threadIdx.x;
    if (idx >= tot) return;

    const int m = (int)(idx / n_embd);
    const int c = (int)(idx % n_embd);
    const int32_t id = tok[m] - vocab_offset;
    uint16_t out = 0;
    if (id >= 0 && id < n_vocab) {
        out = wte[(long long)id * w_ld + c];
        if (has_wscale) {
            const float v = dt_load(&out, F16) * wscale;
            dt_store(&out, v, F16);
        }
        if (has_mult) {
            const float v = dt_load(&out, F16) * dt_load(&mult_bits, F16);
            dt_store(&out, v, F16);
        }
    }
    x[(long long)m * x_ld + c] = out;
}

template <int F16>
__global__ void __launch_bounds__(kNThreads)
embed_lookup_q_kernel(const int32_t* __restrict__ tok, const uint8_t* __restrict__ codes,
                      const uint8_t* __restrict__ scale, int sdt, int cdt, int s_col_shift,
                      uint16_t* __restrict__ x, int M, int n_embd, int n_vocab, int vocab_offset,
                      long long code_row, long long scale_row, long long x_ld,
                      uint16_t mult_bits, int has_mult)
{
    const long long tot = (long long)M * n_embd;
    const long long idx = (long long)blockIdx.x * kNThreads + threadIdx.x;
    if (idx >= tot) return;

    const int m = (int)(idx / n_embd);
    const int c = (int)(idx % n_embd);
    const int32_t id = tok[m] - vocab_offset;
    uint16_t out = 0;
    if (id >= 0 && id < n_vocab) {
        const uint8_t raw = codes[(long long)id * code_row + c];
        const float cv = (cdt == 1) ? (float)(int8_t)raw : e4m3_to_f32(raw);
        const uint8_t* sp = scale + (long long)id * scale_row
                          + (long long)(c >> s_col_shift) * (sdt == 2 ? 4 : 2);
        float sv;
        if (sdt == 2) { __builtin_memcpy(&sv, sp, 4); }
        else {
            const uint16_t u = *(const uint16_t*)sp;
            sv = (sdt == 1) ? f16_to_f32(u) : bf16_to_f32(u);
        }
        dt_store(&out, cv * sv, F16);
        if (has_mult) {
            const float v = dt_load(&out, F16) * dt_load(&mult_bits, F16);
            dt_store(&out, v, F16);
        }
    }
    x[(long long)m * x_ld + c] = out;
}

template <typename T>
__global__ void __launch_bounds__(kNThreads)
gather_rows_kernel(const T* __restrict__ x, const int32_t* __restrict__ idx_arr,
                   T* __restrict__ y, int M, int n, int n_src, long long x_ld, long long y_ld)
{
    const long long tot = (long long)M * n;
    const long long tid = (long long)blockIdx.x * kNThreads + threadIdx.x;
    if (tid >= tot) return;
    const int m = (int)(tid / n);
    const int c = (int)(tid % n);
    const int32_t row = idx_arr[m];
    y[(long long)m * y_ld + c] = (row >= 0 && row < n_src) ? x[(long long)row * x_ld + c] : (T)0;
}

template <typename T>
__global__ void __launch_bounds__(kNThreads)
scatter_rows_kernel(T* __restrict__ x, const int32_t* __restrict__ idx_arr,
                    const T* __restrict__ v, int M, int n, int n_dst, long long x_ld, long long v_ld)
{
    const long long tot = (long long)M * n;
    const long long tid = (long long)blockIdx.x * kNThreads + threadIdx.x;
    if (tid >= tot) return;
    const int m = (int)(tid / n);
    const int c = (int)(tid % n);
    const int32_t row = idx_arr[m];
    if (row >= 0 && row < n_dst)
        x[(long long)row * x_ld + c] = v[(long long)m * v_ld + c];
}

__global__ void __launch_bounds__(64)
kv_len_trim_kernel(const int32_t* __restrict__ seqused, int32_t* __restrict__ out,
                   int n_seq, int trim)
{
    const int s = (int)threadIdx.x;
    if (s >= n_seq) return;
    const int v = seqused[s] - trim;
    out[s] = v > 0 ? v : 0;
}

template <typename TX, typename TW, typename TY>
__global__ void __launch_bounds__(kNThreads)
mul_weight_kernel(const TX* __restrict__ x, const TW* __restrict__ w, TY* __restrict__ y,
                  long long M, long long n, long long x_ld, long long y_ld, int w_bcast)
{
    const long long idx = (long long)blockIdx.x * kNThreads + threadIdx.x;
    if (idx >= M * n) return;
    const long long r = idx / n, c = idx % n;
    float xv;
    if constexpr (sizeof(TX) == 2) xv = bf16_to_f32((uint16_t)x[r * x_ld + c]);
    else                           xv = (float)x[r * x_ld + c];
    float wv;
    const long long wc = w_bcast ? c : 0;
    if constexpr (sizeof(TW) == 2) wv = bf16_to_f32((uint16_t)w[wc]);
    else                           wv = (float)w[wc];
    const float prod = xv * wv;
    if constexpr (sizeof(TY) == 2) y[r * y_ld + c] = (TY)f32_to_bf16(prod);
    else                           y[r * y_ld + c] = (TY)prod;
}

__global__ void __launch_bounds__(kNThreads)
pool_rows_kernel(const uint16_t* __restrict__ x, uint16_t* __restrict__ y,
                 int rows, int n, int k, float mult, long long x_ld, long long y_ld)
{
    const long long idx = (long long)blockIdx.x * kNThreads + threadIdx.x;
    if (idx >= (long long)rows * n) return;
    const int r = (int)(idx / n);
    const int c = (int)(idx % n);
    float acc = 0.0f;
    for (int j = 0; j < k; ++j)
        acc += bf16_to_f32(x[(long long)(r * k + j) * x_ld + c]);
    const float mean = bf16_to_f32(f32_to_bf16(acc * (1.0f / (float)k)));
    y[(long long)r * y_ld + c] = f32_to_bf16(mean * mult);
}

struct CdnaQkBlocks {
    int n;
    int sec[8];
    int comp[8];
};

__device__ __forceinline__ float qk_pos_load(const void* p, int pos_f32, long long idx)
{
    return pos_f32 ? ((const float*)p)[idx] : (float)((const int32_t*)p)[idx];
}

__device__ __forceinline__ float qk_gain_load(const void* w, int idx, int w_f32, float wadd)
{
    if (!w) return 1.0f;
    const float g = w_f32 ? ((const float*)w)[idx] : bf16_to_f32(((const uint16_t*)w)[idx]);
    return g + wadd;
}

/* Wave64 qk_norm_rope kernel supporting neox (0), gptj (1), blocks (2), gptj_blocks (3),
 * imrope (4), axial (5), and rotary_dim == 0 (norm alone). One 64-lane wave per head. */
__global__ void __launch_bounds__(kNThreads)
qk_norm_rope_any_kernel(uint16_t* __restrict__ qkv, const void* __restrict__ pos,
                        const void* __restrict__ qw, const void* __restrict__ kw,
                        int head_dim, int n_head, int n_head_kv, int rot, int v_norm,
                        float theta, float eps, float rscale, float wadd, long long ld,
                        CdnaQkBlocks blk, long long pplane, int mode, int w_f32, int pos_f32)
{
    constexpr int kMaxHalf = 512;
    __shared__ float cs_s[kMaxHalf], sn_s[kMaxHalf];
    __shared__ int   pa_s[kMaxHalf], pb_s[kMaxHalf];

    const int m      = (int)blockIdx.x;
    const int n_rope = n_head + n_head_kv;
    const int n_norm = n_rope + (v_norm ? n_head_kv : 0);
    const int half   = rot / 2;
    uint16_t* row    = qkv + (long long)m * ld;
    const float div  = (rscale != 0.0f) ? rscale : 1.0f;

    for (int i = (int)threadIdx.x; i < half; i += kNThreads) {
        if (mode == 0 || mode == 1) {
            const float p = qk_pos_load(pos, pos_f32, m) / div;
            const float inv = 1.0f / powf(theta, (float)(2 * i) / (float)rot);
            sincosf(p * inv, &sn_s[i], &cs_s[i]);
            if (mode == 1) { pa_s[i] = 2 * i; pb_s[i] = 2 * i + 1; }
            else           { pa_s[i] = i;     pb_s[i] = i + half; }
        } else if (mode == 4) {
            int c = 0;
            if (i % 3 == 1 && i < 3 * blk.sec[1]) c = 1;
            else if (i % 3 == 2 && i < 3 * blk.sec[2]) c = 2;
            const float p = qk_pos_load(pos, pos_f32, (long long)c * pplane + m) / div;
            const float inv = 1.0f / powf(theta, (float)(2 * i) / (float)rot);
            sincosf(p * inv, &sn_s[i], &cs_s[i]);
            pa_s[i] = i;
            pb_s[i] = i + half;
        } else if (mode == 5) {
            int c = 0, s0 = 0;
            while (c + 1 < blk.n && i >= s0 + blk.sec[c]) { s0 += blk.sec[c]; ++c; }
            const float p = qk_pos_load(pos, pos_f32, (long long)c * pplane + m) / div;
            const float inv = 1.0f / powf(theta, (float)(2 * (i - s0)) / (float)(2 * blk.sec[c]));
            sincosf(p * inv, &sn_s[i], &cs_s[i]);
            pa_s[i] = i;
            pb_s[i] = i + half;
        } else {
            int c = 0, s0 = 0;
            while (c + 1 < blk.n && i >= s0 + blk.sec[c]) { s0 += blk.sec[c]; ++c; }
            const float p = qk_pos_load(pos, pos_f32, (long long)blk.comp[c] * pplane + m) / div;
            const float inv = 1.0f / powf(theta, (float)(i - s0) / (float)blk.sec[c]);
            sincosf(p * inv, &sn_s[i], &cs_s[i]);
            if (mode == 3) {
                pa_s[i] = 2 * i;
                pb_s[i] = 2 * i + 1;
            } else {
                pa_s[i] = 2 * s0 + (i - s0);
                pb_s[i] = pa_s[i] + blk.sec[c];
            }
        }
    }
    __syncthreads();

    const int lane  = (int)threadIdx.x & (kWave - 1);
    const int wave  = (int)threadIdx.x / kWave;
    const int nwaves = kNThreads / kWave;

    for (int hh = wave; hh < n_norm; hh += nwaves) {
        uint16_t* h = row + (long long)hh * head_dim;
        float ss = 0.0f;
        for (int e = lane; e < head_dim; e += kWave) {
            const float v = bf16_to_f32(h[e]);
            ss += v * v;
        }
        ss = cdna_xor_sum<64>(ss);
        const float sc = rsqrtf(ss / (float)head_dim + eps);
        const bool is_v = hh >= n_rope;
        const void* w = (hh < n_head) ? qw : kw;

        auto nrm = [&](int e) -> float {
            const float g = is_v ? 1.0f : qk_gain_load(w, e, w_f32, wadd);
            return bf16_to_f32(f32_to_bf16(bf16_to_f32(h[e]) * sc * g));
        };

        if (is_v || rot == 0) {
            for (int e = lane; e < head_dim; e += kWave)
                h[e] = f32_to_bf16(nrm(e));
            continue;
        }
        for (int i = lane; i < half; i += kWave) {
            const int a = pa_s[i], b = pb_s[i];
            const float x0 = nrm(a), x1 = nrm(b);
            h[a] = f32_to_bf16(x0 * cs_s[i] - x1 * sn_s[i]);
            h[b] = f32_to_bf16(x0 * sn_s[i] + x1 * cs_s[i]);
        }
        for (int e = rot + lane; e < head_dim; e += kWave)
            h[e] = f32_to_bf16(nrm(e));
    }
}

/* =================================================== qkv_norm_rope & qkv_norm_rope_kv_store */

template <uint32_t HD>
__device__ __forceinline__ float qnr_head_ss(const uint16_t* __restrict__ x, uint32_t P, float* lds)
{
    float ss = 0.0f;
    if (threadIdx.x < P)
        for (uint32_t i = threadIdx.x; i < HD; i += P) {
            const float v = bf16_to_f32(x[i]);
            ss += v * v;
        }
    ss = wave_sum(ss);
    const uint32_t lane = threadIdx.x & (kWave - 1), wave = threadIdx.x / kWave;
    if (lane == 0) lds[wave] = ss;
    __syncthreads();
    float s = 0.0f;
#pragma unroll
    for (uint32_t w = 0; w < HD / kWave; ++w) s += lds[w];
    return s;
}

template <uint32_t HD>
__device__ __forceinline__ void qnr_rotate(const uint16_t* __restrict__ nb,
                                           uint16_t* __restrict__ out,
                                           float p0, uint32_t rot, uint32_t nfreq, int den,
                                           float theta, uint16_t* __restrict__ st)
{
    const uint32_t half = rot / 2, t = threadIdx.x;
    if (t < half) {
        float inv = 1.0f / (float)pow((double)theta, (double)((float)(2 * t) / (float)den));
        if (t >= nfreq) inv = 0.0f;
        const float ang = p0 * inv;
        const float c   = cosf(ang);
        const float s   = sinf(ang);
        const float x0  = bf16_to_f32(nb[t]), x1 = bf16_to_f32(nb[t + half]);
        const uint16_t y0 = f32_to_bf16(x0 * c - x1 * s);
        const uint16_t y1 = f32_to_bf16(x0 * s + x1 * c);
        out[t]        = y0;
        out[t + half] = y1;
        if (st) { st[t] = y0; st[t + half] = y1; }
    }
    for (uint32_t i = rot + t; i < HD; i += HD) {
        out[i] = nb[i];
        if (st) st[i] = nb[i];
    }
}

template <uint32_t HD, int KV> /* KV: 1 = i8, 2 = bf16 */
__device__ __forceinline__ void qnr_kv_put(void* __restrict__ kv, size_t off, size_t soff,
                                           const uint16_t* __restrict__ src, float* red)
{
    const uint32_t t = threadIdx.x;
    if constexpr (KV == 1) {
        const float f = bf16_to_f32(src[t]);
        float am = wave_max(fabsf(f));
        if ((t & (kWave - 1)) == 0u) red[t / kWave] = am;
        __syncthreads();
        am = 0.0f;
#pragma unroll
        for (uint32_t w = 0; w < HD / kWave; ++w) am = fmaxf(am, red[w]);
        const uint16_t s16 = f32_to_f16(fminf(am * (1.0f / 127.0f), 515.0f));
        const float sc     = f16_to_f32(s16);
        const float inv    = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        ((int8_t*)kv)[off + t] = f32_to_i8_rne(f * inv);
        if (t == 0u) *(uint16_t*)((uint8_t*)kv + soff) = s16;
    } else if constexpr (KV == 2) {
        for (uint32_t i = t; i < HD; i += HD) ((uint16_t*)kv)[off + i] = src[i];
    }
}

template <uint32_t HD, bool WF32, bool VK, int KV>
__global__ void __launch_bounds__(HD)
qkv_norm_rope_kernel(uint16_t* __restrict__ q, uint16_t* __restrict__ k, uint16_t* __restrict__ v,
                     const int32_t* __restrict__ pos, const void* __restrict__ qw,
                     const void* __restrict__ kw, uint32_t nq, uint32_t nkv,
                     uint32_t pq, uint32_t pk, uint32_t pv,
                     uint32_t q_ld, uint32_t k_ld, uint32_t v_ld,
                     float eps, float wadd, uint32_t rot, uint32_t nfreq, int den,
                     float theta, float rscale, uint32_t n_pos, uint32_t m_rows,
                     const int32_t* __restrict__ slot, void* __restrict__ kvc, uint32_t n_slot,
                     uint32_t block_size, uint32_t n_blocks, uint32_t vnorm)
{
    __shared__ float l1[HD / kWave], l2[HD / kWave];
    __shared__ uint16_t nb[HD];
    __shared__ uint16_t sb[KV ? HD : 1];
    __shared__ uint16_t vb[(KV && VK) ? HD : 1];

    const uint32_t m = blockIdx.x, hh = blockIdx.y, t = threadIdx.x;
    if (m >= m_rows) return;
    const float div = (rscale != 0.0f) ? rscale : 1.0f;
    const float p0  = (m < n_pos) ? ((float)pos[m] / div) : 0.0f;

    constexpr size_t ROW = (KV == 1) ? (2 * HD + 4) : (2 * HD);
    size_t base = 0;
    bool put = false;
    if (KV && m < n_slot) {
        const int32_t sl = slot[m];
        if (sl >= 0 && (uint32_t)sl / block_size < n_blocks) {
            put  = true;
            base = ((size_t)((uint32_t)sl / block_size) * nkv * block_size +
                    (size_t)((uint32_t)sl % block_size)) * ROW;
        }
    }
    const size_t head_step = (size_t)block_size * ROW;

    if (hh >= nq + nkv) {
        const uint32_t h = hh - nq - nkv;
        uint16_t* __restrict__ x = v + (size_t)m * v_ld + (size_t)h * HD;
        if (vnorm) {
            const float s = rsqrtf(qnr_head_ss<HD>(x, pv, l1) / (float)HD + eps);
            __syncthreads();
            for (uint32_t i = t; i < HD; i += HD) {
                const uint16_t y = f32_to_bf16(bf16_to_f32(x[i]) * s);
                x[i] = y;
                if (KV) sb[i] = y;
            }
        } else if (KV) {
            for (uint32_t i = t; i < HD; i += HD) sb[i] = x[i];
        }
        if (KV && put) {
            __syncthreads();
            const size_t r0 = base + (size_t)h * head_step;
            qnr_kv_put<HD, KV>(kvc, r0 + HD, r0 + 2 * HD + 2, sb, l1);
        }
        return;
    }

    const bool isq = (hh < nq);
    const uint32_t h = isq ? hh : (hh - nq);
    uint16_t* __restrict__ x = isq ? (q + (size_t)m * q_ld + (size_t)h * HD)
                                   : (k + (size_t)m * k_ld + (size_t)h * HD);
    const void* __restrict__ w = isq ? qw : kw;

    if (VK && !isq) {
        uint16_t* __restrict__ vo = v + (size_t)m * v_ld + (size_t)h * HD;
        const float sv = rsqrtf(qnr_head_ss<HD>(x, pv, l2) / (float)HD + eps);
        for (uint32_t i = t; i < HD; i += HD) {
            const uint16_t y = f32_to_bf16(bf16_to_f32(x[i]) * sv);
            vo[i] = y;
            if (KV && VK) vb[i] = y;
        }
    }
    const float s = rsqrtf(qnr_head_ss<HD>(x, isq ? pq : pk, l1) / (float)HD + eps);
    for (uint32_t i = t; i < HD; i += HD) {
        const float g = WF32 ? ((const float*)w)[i] : bf16_to_f32(((const uint16_t*)w)[i]);
        nb[i] = f32_to_bf16(bf16_to_f32(x[i]) * s * (g + wadd));
    }
    __syncthreads();
    uint16_t* const st = (KV && !isq) ? sb : nullptr;
    if (m < n_pos) {
        qnr_rotate<HD>(nb, x, p0, rot, nfreq, den, theta, st);
    } else {
        for (uint32_t i = t; i < HD; i += HD) {
            x[i] = nb[i];
            if (st) st[i] = nb[i];
        }
    }
    if (KV && !isq && put) {
        __syncthreads();
        const size_t r0 = base + (size_t)h * head_step;
        qnr_kv_put<HD, KV>(kvc, r0, r0 + 2 * HD, sb, l1);
        if (VK) qnr_kv_put<HD, KV>(kvc, r0 + HD, r0 + 2 * HD + 2, vb, l2);
    }
}

/* ---- helper: weight format code for rmsnorm/layernorm/scale --------------------------------- */
int weight_fmt(uint32_t dt, int act_f16)
{
    if (dt == RAD_F32)  return 1;
    if (dt == RAD_F16)  return act_f16 ? 0 : 2;
    if (dt == RAD_BF16) return act_f16 ? 3 : 0;
    return -1;
}

}  // namespace

/* ============================================================================ RadLaunchFn shims */

extern "C" int cdna_rad_rmsnorm(const RadArgs* a, RadStream stream)
{
    const RadTensor* X = cdna_opt(a, 0);
    const RadTensor* W = cdna_opt(a, 1);
    const RadTensor* Y = cdna_opt(a, 2);
    if (!X || !Y) return CDNA_NO(RAD_E_INVAL);
    if (X->dtype != Y->dtype || (X->dtype != RAD_BF16 && X->dtype != RAD_F16))
        return CDNA_NO(RAD_E_DTYPE);
    const int f16 = (X->dtype == RAD_F16);
    const int wf  = W ? weight_fmt(W->dtype, f16) : 0;
    if (wf < 0) return CDNA_NO(RAD_E_DTYPE);

    const long long n = cdna_geti_or(a, "n", cdna_dim(X, (int)X->rank - 1));
    if (n <= 0) return CDNA_NO(RAD_E_SHAPE);
    if (W && (cdna_numel(W) < n || !cdna_contig(W))) return CDNA_NO(RAD_E_SHAPE);
    long long M = 0, my = 0;
    const long long x_ld = cdna_rows_pitch(X, n, &M);
    const long long y_ld = cdna_rows_pitch(Y, n, &my);
    if (x_ld < 0 || y_ld < 0) return CDNA_NO(RAD_E_STRIDE);
    if (M <= 0 || my != M) return CDNA_NO(RAD_E_SHAPE);

    const float eps  = (float)cdna_getf_or(a, "eps", 1e-6);
    const float wadd = (float)cdna_getf_or(a, "wadd", 0.0);
    const float mult = (float)cdna_getf_or(a, "mult", 1.0);
    if (!W && wadd != 0.0f) return CDNA_NO(RAD_E_INVAL);
    const void* wp = W ? cdna_p(W) : nullptr;
    hipStream_t s = (hipStream_t)(uintptr_t)stream;
    const dim3 grid((unsigned)M), block(kNThreads);

#define LAUNCH_RMS(F16V, WFV) \
    CDNA_KLAUNCH(CDNA_KNAME((rmsnorm_kernel<F16V, WFV>)), grid, block, s, \
                 (const uint16_t*)cdna_p(X), wp, (uint16_t*)cdna_p(Y), (int)n, x_ld, y_ld, eps, wadd, mult)
    if (!f16) {
        if      (wf == 0) LAUNCH_RMS(0, 0);
        else if (wf == 1) LAUNCH_RMS(0, 1);
        else              LAUNCH_RMS(0, 2);
    } else {
        if      (wf == 0) LAUNCH_RMS(1, 0);
        else if (wf == 1) LAUNCH_RMS(1, 1);
        else              LAUNCH_RMS(1, 3);
    }
#undef LAUNCH_RMS
    return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
}

extern "C" int cdna_rad_rmsnorm_p(const RadArgs* a, RadStream stream)
{
    const RadTensor* X = cdna_opt(a, 0);
    const RadTensor* Y = cdna_opt(a, 1);
    if (!X || !Y) return CDNA_NO(RAD_E_INVAL);
    if (X->dtype != Y->dtype || (X->dtype != RAD_BF16 && X->dtype != RAD_F16))
        return CDNA_NO(RAD_E_DTYPE);
    const int f16 = (X->dtype == RAD_F16);
    const long long n = cdna_geti_or(a, "n", cdna_dim(X, (int)X->rank - 1));
    if (n <= 0) return CDNA_NO(RAD_E_SHAPE);
    long long M = 0, my = 0;
    const long long x_ld = cdna_rows_pitch(X, n, &M);
    const long long y_ld = cdna_rows_pitch(Y, n, &my);
    if (x_ld < 0 || y_ld < 0) return CDNA_NO(RAD_E_STRIDE);
    if (M <= 0 || my != M) return CDNA_NO(RAD_E_SHAPE);

    const float eps = (float)cdna_getf_or(a, "eps", 1e-6);
    hipStream_t s = (hipStream_t)(uintptr_t)stream;
    const dim3 grid((unsigned)M), block(kNThreads);
    if (!f16)
        CDNA_KLAUNCH(CDNA_KNAME((rmsnorm_kernel<0, 0>)), grid, block, s,
                     (const uint16_t*)cdna_p(X), nullptr, (uint16_t*)cdna_p(Y), (int)n, x_ld, y_ld, eps, 0.0f, 1.0f);
    else
        CDNA_KLAUNCH(CDNA_KNAME((rmsnorm_kernel<1, 0>)), grid, block, s,
                     (const uint16_t*)cdna_p(X), nullptr, (uint16_t*)cdna_p(Y), (int)n, x_ld, y_ld, eps, 0.0f, 1.0f);
    return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
}

extern "C" int cdna_rad_rmsnorm_quant_fp8(const RadArgs* a, RadStream stream)
{
    const RadTensor* X   = cdna_opt(a, 0);
    const RadTensor* Res = cdna_opt(a, 1);
    const RadTensor* W   = cdna_opt(a, 2);
    const RadTensor* Q   = cdna_opt(a, 3);
    const RadTensor* S   = cdna_opt(a, 4);
    const RadTensor* Out = cdna_opt(a, 5);
    if (!X || !W || !Q || !S) return CDNA_NO(RAD_E_INVAL);
    if (X->dtype != RAD_BF16 || Q->dtype != RAD_F8E4M3 || S->dtype != RAD_F32)
        return CDNA_NO(RAD_E_DTYPE);
    if (Res && Res->dtype != RAD_BF16) return CDNA_NO(RAD_E_DTYPE);
    if (Out && Out->dtype != RAD_BF16) return CDNA_NO(RAD_E_DTYPE);
    const int wf = weight_fmt(W->dtype, 0);
    if (wf < 0) return CDNA_NO(RAD_E_DTYPE);

    const long long n     = cdna_geti_or(a, "n", cdna_dim(X, (int)X->rank - 1));
    const long long group = cdna_geti_or(a, "group", 128);
    if (n <= 0 || (n % 4) != 0 || group != 128) return CDNA_NO(RAD_E_SHAPE);
    if (cdna_numel(W) < n || !cdna_contig(W)) return CDNA_NO(RAD_E_SHAPE);
    const long long ng = (n + group - 1) / group;

    long long M = 0, mr = 0, mq = 0, ms = 0, mo = 0;
    const long long x_ld = cdna_rows_pitch(X, n, &M);
    const long long r_ld = Res ? cdna_rows_pitch(Res, n, &mr) : n;
    const long long q_ld = cdna_rows_pitch(Q, n, &mq);
    const long long s_ld = cdna_rows_pitch(S, ng, &ms);
    const long long o_ld = Out ? cdna_rows_pitch(Out, n, &mo) : n;
    if (x_ld < 0 || r_ld < 0 || q_ld < 0 || s_ld < 0 || o_ld < 0) return CDNA_NO(RAD_E_STRIDE);
    if (M <= 0 || mq != M || ms != M || (Res && mr != M) || (Out && mo != M))
        return CDNA_NO(RAD_E_SHAPE);
    if (!cdna_aligned(cdna_p(Q), 4) || (q_ld % 4) != 0) return CDNA_NO(RAD_E_ALIGN);

    const float eps  = (float)cdna_getf_or(a, "eps", 1e-6);
    const float wadd = (float)cdna_getf_or(a, "wadd", 0.0);
    hipStream_t s = (hipStream_t)(uintptr_t)stream;
    const dim3 grid((unsigned)M), block(kNThreads);

#define LAUNCH_RQ(HR, HO, WFV) \
    CDNA_KLAUNCH(CDNA_KNAME((rmsnorm_quant_fp8_kernel<128, HR, HO, WFV>)), grid, block, s, \
                 (const uint16_t*)cdna_p(X), Res ? (uint16_t*)cdna_p(Res) : nullptr, cdna_p(W), \
                 (uint8_t*)cdna_p(Q), (float*)cdna_p(S), Out ? (uint16_t*)cdna_p(Out) : nullptr, \
                 (int)n, x_ld, r_ld, q_ld, s_ld, o_ld, eps, wadd)
#define LAUNCH_RQ_WF(HR, HO) \
    do { if (wf == 0) LAUNCH_RQ(HR, HO, 0); else if (wf == 1) LAUNCH_RQ(HR, HO, 1); else LAUNCH_RQ(HR, HO, 2); } while (0)
    if (Res) {
        if (Out) LAUNCH_RQ_WF(true, true);
        else     LAUNCH_RQ_WF(true, false);
    } else {
        if (Out) LAUNCH_RQ_WF(false, true);
        else     LAUNCH_RQ_WF(false, false);
    }
#undef LAUNCH_RQ_WF
#undef LAUNCH_RQ
    return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
}

extern "C" int cdna_rad_rmsnorm_quant_i8g(const RadArgs* a, RadStream stream)
{
    const RadTensor* X   = cdna_opt(a, 0);
    const RadTensor* Res = cdna_opt(a, 1);
    const RadTensor* W   = cdna_opt(a, 2);
    const RadTensor* Q   = cdna_opt(a, 3);
    const RadTensor* S   = cdna_opt(a, 4);
    const RadTensor* Out = cdna_opt(a, 5);
    const RadTensor* Wp  = cdna_opt(a, 6);
    const RadTensor* Sc  = cdna_opt(a, 7);
    if (!X || !W || !Q || !S) return CDNA_NO(RAD_E_INVAL);
    if ((Wp || Sc) && !Res) return CDNA_NO(RAD_E_INVAL);
    if (X->dtype != RAD_BF16 || Q->dtype != RAD_I8 || S->dtype != RAD_F32)
        return CDNA_NO(RAD_E_DTYPE);
    if (Res && Res->dtype != RAD_BF16) return CDNA_NO(RAD_E_DTYPE);
    if (Out && Out->dtype != RAD_BF16) return CDNA_NO(RAD_E_DTYPE);
    if (W->dtype != RAD_BF16 && W->dtype != RAD_F32) return CDNA_NO(RAD_E_DTYPE);
    const int wf = weight_fmt(W->dtype, 0);
    if (wf < 0) return CDNA_NO(RAD_E_DTYPE);

    const long long n = cdna_geti_or(a, "n", cdna_dim(X, (int)X->rank - 1));
    if (n <= 0 || (n % 128) != 0) return CDNA_NO(RAD_E_SHAPE);
    long long M = 0;
    const long long x_ld = cdna_rows_pitch(X, n, &M);
    if (x_ld < 0) return CDNA_NO(RAD_E_STRIDE);
    if (M <= 0) return CDNA_NO(RAD_E_SHAPE);
    if (cdna_numel(W) != n || !cdna_contig(W)) return CDNA_NO(RAD_E_SHAPE);
    if (Wp && (cdna_numel(Wp) != n || Wp->dtype != W->dtype || !cdna_contig(Wp)))
        return CDNA_NO(RAD_E_SHAPE);
    if (Sc && (cdna_numel(Sc) != 1 || (Sc->dtype != RAD_BF16 && Sc->dtype != RAD_F32)))
        return CDNA_NO(RAD_E_SHAPE);

    const long long ng = n / 128;
    if (cdna_numel(Q) != M * n || !cdna_contig(Q)) return CDNA_NO(RAD_E_SHAPE);
    if (cdna_numel(S) != M * ng || !cdna_contig(S)) return CDNA_NO(RAD_E_SHAPE);
    if (Res && cdna_numel(Res) != M * n) return CDNA_NO(RAD_E_SHAPE);
    if (Out && cdna_numel(Out) != M * n) return CDNA_NO(RAD_E_SHAPE);

    long long mr = 0, mo = 0;
    const long long r_ld = Res ? cdna_rows_pitch(Res, n, &mr) : n;
    const long long o_ld = Out ? cdna_rows_pitch(Out, n, &mo) : n;
    if (r_ld < 0 || o_ld < 0) return CDNA_NO(RAD_E_STRIDE);
    if ((Res && mr != M) || (Out && mo != M)) return CDNA_NO(RAD_E_SHAPE);
    if (!cdna_aligned(cdna_p(Q), 4)) return CDNA_NO(RAD_E_ALIGN);

    const float eps  = (float)cdna_getf_or(a, "eps", 1e-6);
    const float wadd = (float)cdna_getf_or(a, "wadd", 0.0);
    const int sc_f32 = (Sc && Sc->dtype == RAD_F32) ? 1 : 0;
    hipStream_t s = (hipStream_t)(uintptr_t)stream;
    const dim3 grid((unsigned)M);
    const size_t lds = (size_t)n * sizeof(uint16_t);
    const int ept = (n <= 4096) ? 4 : (n <= 6144) ? 6 : (n <= 8192) ? 8 : 0;

#define LAUNCH_RQI8G(HR, HP, HS, HO, WFV)                                                         \
    do {                                                                                          \
        if (ept == 4)                                                                             \
            hipLaunchKernelGGL(CDNA_KNAME((rmsnorm_quant_i8g_reg_kernel<4, HR, HP, HS, HO, WFV>)),\
                               grid, dim3(1024), lds, s,                                          \
                               (const uint16_t*)cdna_p(X), Res ? (uint16_t*)cdna_p(Res) : nullptr,\
                               cdna_p(W), Wp ? cdna_p(Wp) : nullptr, Sc ? cdna_p(Sc) : nullptr,   \
                               sc_f32, (int8_t*)cdna_p(Q), (float*)cdna_p(S),                     \
                               Out ? (uint16_t*)cdna_p(Out) : nullptr,                            \
                               (int)n, x_ld, r_ld, o_ld, eps, wadd);                              \
        else if (ept == 6)                                                                        \
            hipLaunchKernelGGL(CDNA_KNAME((rmsnorm_quant_i8g_reg_kernel<6, HR, HP, HS, HO, WFV>)),\
                               grid, dim3(1024), lds, s,                                          \
                               (const uint16_t*)cdna_p(X), Res ? (uint16_t*)cdna_p(Res) : nullptr,\
                               cdna_p(W), Wp ? cdna_p(Wp) : nullptr, Sc ? cdna_p(Sc) : nullptr,   \
                               sc_f32, (int8_t*)cdna_p(Q), (float*)cdna_p(S),                     \
                               Out ? (uint16_t*)cdna_p(Out) : nullptr,                            \
                               (int)n, x_ld, r_ld, o_ld, eps, wadd);                              \
        else if (ept == 8)                                                                        \
            hipLaunchKernelGGL(CDNA_KNAME((rmsnorm_quant_i8g_reg_kernel<8, HR, HP, HS, HO, WFV>)),\
                               grid, dim3(1024), lds, s,                                          \
                               (const uint16_t*)cdna_p(X), Res ? (uint16_t*)cdna_p(Res) : nullptr,\
                               cdna_p(W), Wp ? cdna_p(Wp) : nullptr, Sc ? cdna_p(Sc) : nullptr,   \
                               sc_f32, (int8_t*)cdna_p(Q), (float*)cdna_p(S),                     \
                               Out ? (uint16_t*)cdna_p(Out) : nullptr,                            \
                               (int)n, x_ld, r_ld, o_ld, eps, wadd);                              \
        else                                                                                      \
            CDNA_KLAUNCH(CDNA_KNAME((rmsnorm_quant_i8g_kernel<HR, HP, HS, HO, WFV>)),             \
                         grid, dim3(kNThreads), s,                                                \
                         (const uint16_t*)cdna_p(X), Res ? (uint16_t*)cdna_p(Res) : nullptr,      \
                         cdna_p(W), Wp ? cdna_p(Wp) : nullptr, Sc ? cdna_p(Sc) : nullptr, sc_f32, \
                         (int8_t*)cdna_p(Q), (float*)cdna_p(S),                                   \
                         Out ? (uint16_t*)cdna_p(Out) : nullptr,                                  \
                         (int)n, x_ld, r_ld, o_ld, eps, wadd);                                    \
    } while (0)
#define LAUNCH_RQI8G_HO(HR, HP, HS, WFV)                                                          \
    do { if (Out) LAUNCH_RQI8G(HR, HP, HS, true, WFV); else LAUNCH_RQI8G(HR, HP, HS, false, WFV); } while (0)
#define LAUNCH_RQI8G_CFG(WFV)                                                                     \
    do {                                                                                          \
        if (!Res)              LAUNCH_RQI8G_HO(false, false, false, WFV);                         \
        else if (!Wp && !Sc)   LAUNCH_RQI8G_HO(true,  false, false, WFV);                         \
        else if (Wp && !Sc)    LAUNCH_RQI8G_HO(true,  true,  false, WFV);                         \
        else if (Wp && Sc)     LAUNCH_RQI8G_HO(true,  true,  true,  WFV);                         \
        else                   LAUNCH_RQI8G_HO(true,  false, true,  WFV);                         \
    } while (0)
    if (wf == 0) LAUNCH_RQI8G_CFG(0);
    else         LAUNCH_RQI8G_CFG(1);
#undef LAUNCH_RQI8G_CFG
#undef LAUNCH_RQI8G_HO
#undef LAUNCH_RQI8G
    return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
}

extern "C" int cdna_rad_rmsnorm_had_quant_i8g(const RadArgs* a, RadStream stream)
{
    const RadTensor* X   = cdna_opt(a, 0);
    const RadTensor* Res = cdna_opt(a, 1);
    const RadTensor* W   = cdna_opt(a, 2);
    const RadTensor* Q   = cdna_opt(a, 3);
    const RadTensor* S   = cdna_opt(a, 4);
    const RadTensor* Out = cdna_opt(a, 5);
    if (!X || !W || !Q || !S) return CDNA_NO(RAD_E_INVAL);
    if (X->dtype != RAD_BF16 || Q->dtype != RAD_I8 || S->dtype != RAD_F32)
        return CDNA_NO(RAD_E_DTYPE);
    if (Res && Res->dtype != RAD_BF16) return CDNA_NO(RAD_E_DTYPE);
    if (Out && Out->dtype != RAD_BF16) return CDNA_NO(RAD_E_DTYPE);
    const int wf = weight_fmt(W->dtype, 0);
    if (wf < 0) return CDNA_NO(RAD_E_DTYPE);

    const long long n     = cdna_geti_or(a, "n", cdna_dim(X, (int)X->rank - 1));
    const long long group = cdna_geti_or(a, "group", 128);
    if (n <= 0 || (group != 128 && group != 256) || (n % group) != 0)
        return CDNA_NO(RAD_E_SHAPE);
    if (cdna_numel(W) < n || !cdna_contig(W)) return CDNA_NO(RAD_E_SHAPE);
    const long long ng = n / group;

    long long M = 0, mr = 0, mq = 0, ms = 0, mo = 0;
    const long long x_ld = cdna_rows_pitch(X, n, &M);
    const long long r_ld = Res ? cdna_rows_pitch(Res, n, &mr) : n;
    const long long q_ld = cdna_rows_pitch(Q, n, &mq);
    const long long s_ld = cdna_rows_pitch(S, ng, &ms);
    const long long o_ld = Out ? cdna_rows_pitch(Out, n, &mo) : n;
    if (x_ld < 0 || r_ld < 0 || q_ld < 0 || s_ld < 0 || o_ld < 0) return CDNA_NO(RAD_E_STRIDE);
    if (M <= 0 || mq != M || ms != M || (Res && mr != M) || (Out && mo != M))
        return CDNA_NO(RAD_E_SHAPE);
    if (!cdna_aligned(cdna_p(Q), 2) || (q_ld % 2) != 0) return CDNA_NO(RAD_E_ALIGN);

    const float eps  = (float)cdna_getf_or(a, "eps", 1e-6);
    const float wadd = (float)cdna_getf_or(a, "wadd", 0.0);
    hipStream_t s = (hipStream_t)(uintptr_t)stream;
    const dim3 grid((unsigned)M), block(kNThreads);

#define LAUNCH_RHQ(G, HR, HO, WFV) \
    CDNA_KLAUNCH(CDNA_KNAME((rmsnorm_had_quant_i8g_kernel<G, HR, HO, WFV>)), grid, block, s, \
                 (const uint16_t*)cdna_p(X), Res ? (uint16_t*)cdna_p(Res) : nullptr, cdna_p(W), \
                 (int8_t*)cdna_p(Q), (float*)cdna_p(S), Out ? (uint16_t*)cdna_p(Out) : nullptr, \
                 (int)n, x_ld, r_ld, q_ld, s_ld, o_ld, eps, wadd)
#define LAUNCH_RHQ_WF(G, HR, HO) \
    do { if (wf == 0) LAUNCH_RHQ(G, HR, HO, 0); else if (wf == 1) LAUNCH_RHQ(G, HR, HO, 1); else LAUNCH_RHQ(G, HR, HO, 2); } while (0)
#define LAUNCH_RHQ_G(G)                         \
    do {                                        \
        if (Res) {                              \
            if (Out) LAUNCH_RHQ_WF(G, true, true);  \
            else     LAUNCH_RHQ_WF(G, true, false); \
        } else {                                \
            if (Out) LAUNCH_RHQ_WF(G, false, true); \
            else     LAUNCH_RHQ_WF(G, false, false);\
        }                                       \
    } while (0)
    if (group == 128) LAUNCH_RHQ_G(128);
    else              LAUNCH_RHQ_G(256);
#undef LAUNCH_RHQ_G
#undef LAUNCH_RHQ_WF
#undef LAUNCH_RHQ
    return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
}

extern "C" int cdna_rad_layernorm(const RadArgs* a, RadStream stream)
{
    const RadTensor* X = cdna_opt(a, 0);
    const RadTensor* W = cdna_opt(a, 1);
    const RadTensor* B = cdna_opt(a, 2);
    const RadTensor* Y = cdna_opt(a, 3);
    if (!X || !W || !Y) return CDNA_NO(RAD_E_INVAL);
    if (X->dtype != Y->dtype || (X->dtype != RAD_BF16 && X->dtype != RAD_F16))
        return CDNA_NO(RAD_E_DTYPE);
    const int f16 = (X->dtype == RAD_F16);
    const int wf  = weight_fmt(W->dtype, f16);
    const int bf  = B ? weight_fmt(B->dtype, f16) : 0;
    if (wf < 0 || bf < 0) return CDNA_NO(RAD_E_DTYPE);

    const long long n = cdna_geti_or(a, "n", cdna_dim(X, (int)X->rank - 1));
    if (n <= 0 || cdna_numel(W) < n || !cdna_contig(W)) return CDNA_NO(RAD_E_SHAPE);
    if (B && (cdna_numel(B) < n || !cdna_contig(B))) return CDNA_NO(RAD_E_SHAPE);
    long long M = 0, my = 0;
    const long long x_ld = cdna_rows_pitch(X, n, &M);
    const long long y_ld = cdna_rows_pitch(Y, n, &my);
    if (x_ld < 0 || y_ld < 0) return CDNA_NO(RAD_E_STRIDE);
    if (M <= 0 || my != M) return CDNA_NO(RAD_E_SHAPE);

    const float eps = (float)cdna_getf_or(a, "eps", 1e-5);
    hipStream_t s = (hipStream_t)(uintptr_t)stream;
    const dim3 grid((unsigned)M), block(kNThreads);

    if (!f16)
        CDNA_KLAUNCH(CDNA_KNAME((layernorm_kernel<0>)), grid, block, s,
                     (const uint16_t*)cdna_p(X), cdna_p(W), B ? cdna_p(B) : nullptr,
                     (uint16_t*)cdna_p(Y), (int)n, x_ld, y_ld, eps, wf, bf);
    else
        CDNA_KLAUNCH(CDNA_KNAME((layernorm_kernel<1>)), grid, block, s,
                     (const uint16_t*)cdna_p(X), cdna_p(W), B ? cdna_p(B) : nullptr,
                     (uint16_t*)cdna_p(Y), (int)n, x_ld, y_ld, eps, wf, bf);
    return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
}

static int launch_binary(const RadArgs* a, RadStream stream, int op)
{
    const RadTensor* A = cdna_opt(a, 0);
    const RadTensor* B = cdna_opt(a, 1);
    const RadTensor* Y = cdna_opt(a, 2);
    if (!A || !B || !Y) return CDNA_NO(RAD_E_INVAL);
    if (A->dtype != B->dtype || A->dtype != Y->dtype) return CDNA_NO(RAD_E_DTYPE);
    if (A->dtype != RAD_BF16 && A->dtype != RAD_F16 && A->dtype != RAD_F32)
        return CDNA_NO(RAD_E_DTYPE);

    const long long n = cdna_geti_or(a, "n", cdna_dim(A, (int)A->rank - 1));
    if (n <= 0) return CDNA_NO(RAD_E_SHAPE);
    long long M = 0, mb = 0, my = 0;
    const long long a_ld = cdna_rows_pitch(A, n, &M);
    const long long b_ld = cdna_rows_pitch(B, n, &mb);
    const long long y_ld = cdna_rows_pitch(Y, n, &my);
    if (a_ld < 0 || b_ld < 0 || y_ld < 0) return CDNA_NO(RAD_E_STRIDE);
    if (M <= 0 || my != M || (mb != M && mb != 1)) return CDNA_NO(RAD_E_SHAPE);

    const int b_bcast = (mb == 1 && M > 1) ? 1 : 0;
    const double div_v = cdna_getf_or(a, "div", 1.0);
    const float div_inv = (div_v != 0.0 && div_v != 1.0) ? (float)(1.0 / div_v) : 1.0f;

    const long long tot = M * n;
    const dim3 grid((unsigned)((tot + kNThreads - 1) / kNThreads)), block(kNThreads);
    hipStream_t s = (hipStream_t)(uintptr_t)stream;

    if (A->dtype == RAD_F32) {
        if (op == OP_ADD)
            CDNA_KLAUNCH(CDNA_KNAME((binary_f32_kernel<OP_ADD>)), grid, block, s,
                         (const float*)cdna_p(A), (const float*)cdna_p(B), (float*)cdna_p(Y),
                         M, n, a_ld, b_ld, y_ld, b_bcast, div_inv);
        else
            CDNA_KLAUNCH(CDNA_KNAME((binary_f32_kernel<OP_MUL>)), grid, block, s,
                         (const float*)cdna_p(A), (const float*)cdna_p(B), (float*)cdna_p(Y),
                         M, n, a_ld, b_ld, y_ld, b_bcast, 1.0f);
    } else if (A->dtype == RAD_BF16) {
        if (op == OP_ADD)
            CDNA_KLAUNCH(CDNA_KNAME((binary_kernel<0, OP_ADD>)), grid, block, s,
                         (const uint16_t*)cdna_p(A), (const uint16_t*)cdna_p(B), (uint16_t*)cdna_p(Y),
                         M, n, a_ld, b_ld, y_ld, b_bcast, div_inv);
        else
            CDNA_KLAUNCH(CDNA_KNAME((binary_kernel<0, OP_MUL>)), grid, block, s,
                         (const uint16_t*)cdna_p(A), (const uint16_t*)cdna_p(B), (uint16_t*)cdna_p(Y),
                         M, n, a_ld, b_ld, y_ld, b_bcast, 1.0f);
    } else {
        if (op == OP_ADD)
            CDNA_KLAUNCH(CDNA_KNAME((binary_kernel<1, OP_ADD>)), grid, block, s,
                         (const uint16_t*)cdna_p(A), (const uint16_t*)cdna_p(B), (uint16_t*)cdna_p(Y),
                         M, n, a_ld, b_ld, y_ld, b_bcast, div_inv);
        else
            CDNA_KLAUNCH(CDNA_KNAME((binary_kernel<1, OP_MUL>)), grid, block, s,
                         (const uint16_t*)cdna_p(A), (const uint16_t*)cdna_p(B), (uint16_t*)cdna_p(Y),
                         M, n, a_ld, b_ld, y_ld, b_bcast, 1.0f);
    }
    return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
}

extern "C" int cdna_rad_add(const RadArgs* a, RadStream s) { return launch_binary(a, s, OP_ADD); }
extern "C" int cdna_rad_mul(const RadArgs* a, RadStream s) { return launch_binary(a, s, OP_MUL); }

extern "C" int cdna_rad_scale(const RadArgs* a, RadStream stream)
{
    const RadTensor* X = cdna_opt(a, 0);
    const RadTensor* S = cdna_opt(a, 1);
    const RadTensor* Y = cdna_opt(a, 2);
    if (!X || !S || !Y) return CDNA_NO(RAD_E_INVAL);
    if (X->dtype != Y->dtype || (X->dtype != RAD_BF16 && X->dtype != RAD_F16))
        return CDNA_NO(RAD_E_DTYPE);
    const int f16 = (X->dtype == RAD_F16);
    const int sf  = weight_fmt(S->dtype, f16);
    if (sf < 0 || cdna_numel(S) < 1) return CDNA_NO(RAD_E_DTYPE);

    const long long n = cdna_geti_or(a, "n", cdna_dim(X, (int)X->rank - 1));
    if (n <= 0) return CDNA_NO(RAD_E_SHAPE);
    long long M = 0, my = 0;
    const long long x_ld = cdna_rows_pitch(X, n, &M);
    const long long y_ld = cdna_rows_pitch(Y, n, &my);
    if (x_ld < 0 || y_ld < 0) return CDNA_NO(RAD_E_STRIDE);
    if (M <= 0 || my != M) return CDNA_NO(RAD_E_SHAPE);

    const long long tot = M * n;
    const dim3 grid((unsigned)((tot + kNThreads - 1) / kNThreads)), block(kNThreads);
    hipStream_t s = (hipStream_t)(uintptr_t)stream;

    if (!f16) {
        if      (sf == 0) CDNA_KLAUNCH(CDNA_KNAME((scale_kernel<0, 0>)), grid, block, s, (const uint16_t*)cdna_p(X), cdna_p(S), (uint16_t*)cdna_p(Y), M, n, x_ld, y_ld);
        else if (sf == 1) CDNA_KLAUNCH(CDNA_KNAME((scale_kernel<0, 1>)), grid, block, s, (const uint16_t*)cdna_p(X), cdna_p(S), (uint16_t*)cdna_p(Y), M, n, x_ld, y_ld);
        else              CDNA_KLAUNCH(CDNA_KNAME((scale_kernel<0, 2>)), grid, block, s, (const uint16_t*)cdna_p(X), cdna_p(S), (uint16_t*)cdna_p(Y), M, n, x_ld, y_ld);
    } else {
        if      (sf == 0) CDNA_KLAUNCH(CDNA_KNAME((scale_kernel<1, 0>)), grid, block, s, (const uint16_t*)cdna_p(X), cdna_p(S), (uint16_t*)cdna_p(Y), M, n, x_ld, y_ld);
        else if (sf == 1) CDNA_KLAUNCH(CDNA_KNAME((scale_kernel<1, 1>)), grid, block, s, (const uint16_t*)cdna_p(X), cdna_p(S), (uint16_t*)cdna_p(Y), M, n, x_ld, y_ld);
        else              CDNA_KLAUNCH(CDNA_KNAME((scale_kernel<1, 3>)), grid, block, s, (const uint16_t*)cdna_p(X), cdna_p(S), (uint16_t*)cdna_p(Y), M, n, x_ld, y_ld);
    }
    return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
}

extern "C" int cdna_rad_fill(const RadArgs* a, RadStream stream)
{
    const RadTensor* Y = cdna_opt(a, 0);
    if (!Y) return CDNA_NO(RAD_E_INVAL);
    const long long n = cdna_geti_or(a, "n", cdna_dim(Y, (int)Y->rank - 1));
    if (n <= 0) return CDNA_NO(RAD_E_SHAPE);
    long long M = 0;
    const long long y_ld = cdna_rows_pitch(Y, n, &M);
    if (y_ld < 0 || M <= 0) return CDNA_NO(RAD_E_STRIDE);

    const float val = (float)cdna_getf_or(a, "value", 0.0);
    const long long tot = M * n;
    const dim3 grid((unsigned)((tot + kNThreads - 1) / kNThreads)), block(kNThreads);
    hipStream_t s = (hipStream_t)(uintptr_t)stream;

    if (Y->dtype == RAD_BF16)
        CDNA_KLAUNCH(fill_kernel<uint16_t>, grid, block, s, (uint16_t*)cdna_p(Y), M, n, y_ld, f32_to_bf16(val));
    else if (Y->dtype == RAD_F16)
        CDNA_KLAUNCH(fill_kernel<uint16_t>, grid, block, s, (uint16_t*)cdna_p(Y), M, n, y_ld, f32_to_f16(val));
    else if (Y->dtype == RAD_F32)
        CDNA_KLAUNCH(fill_kernel<float>, grid, block, s, (float*)cdna_p(Y), M, n, y_ld, val);
    else if (Y->dtype == RAD_I32)
        CDNA_KLAUNCH(fill_kernel<int32_t>, grid, block, s, (int32_t*)cdna_p(Y), M, n, y_ld, (int32_t)val);
    else if (Y->dtype == RAD_I64)
        CDNA_KLAUNCH(fill_kernel<int64_t>, grid, block, s, (int64_t*)cdna_p(Y), M, n, y_ld, (int64_t)val);
    else
        return CDNA_NO(RAD_E_DTYPE);
    return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
}

extern "C" int cdna_rad_cast(const RadArgs* a, RadStream stream)
{
    const RadTensor* X = cdna_opt(a, 0);
    const RadTensor* Y = cdna_opt(a, 1);
    if (!X || !Y) return CDNA_NO(RAD_E_INVAL);
    auto dt_code = [](uint32_t dt) -> int {
        if (dt == RAD_BF16) return 0;
        if (dt == RAD_F16)  return 1;
        if (dt == RAD_F32)  return 2;
        return -1;
    };
    const int from = dt_code(X->dtype), to = dt_code(Y->dtype);
    const bool xi = X->dtype == RAD_I32 || X->dtype == RAD_I64;
    const bool yi = Y->dtype == RAD_I32 || Y->dtype == RAD_I64;
    if ((from < 0 && !xi) || (to < 0 && !yi && Y->dtype != RAD_F32)) return CDNA_NO(RAD_E_DTYPE);

    const long long n = cdna_geti_or(a, "n", cdna_dim(X, (int)X->rank - 1));
    if (n <= 0) return CDNA_NO(RAD_E_SHAPE);
    long long M = 0, my = 0;
    const long long x_ld = cdna_rows_pitch(X, n, &M);
    const long long y_ld = cdna_rows_pitch(Y, n, &my);
    if (x_ld < 0 || y_ld < 0) return CDNA_NO(RAD_E_STRIDE);
    if (M <= 0 || my != M) return CDNA_NO(RAD_E_SHAPE);

    const long long tot = M * n;
    const dim3 grid((unsigned)((tot + kNThreads - 1) / kNThreads)), block(kNThreads);
    hipStream_t s = (hipStream_t)(uintptr_t)stream;

    if (xi) {
#define LAUNCH_ICAST(TF, TT) \
    CDNA_KLAUNCH(CDNA_KNAME((int_cast_kernel<TF, TT>)), grid, block, s, (const TF*)cdna_p(X), (TT*)cdna_p(Y), M, n, x_ld, y_ld)
        const bool x64 = X->dtype == RAD_I64;
        if      (Y->dtype == RAD_F32) { if (x64) LAUNCH_ICAST(int64_t, float);   else LAUNCH_ICAST(int32_t, float); }
        else if (Y->dtype == RAD_I64) { if (x64) LAUNCH_ICAST(int64_t, int64_t); else LAUNCH_ICAST(int32_t, int64_t); }
        else if (Y->dtype == RAD_I32) { if (x64) LAUNCH_ICAST(int64_t, int32_t); else LAUNCH_ICAST(int32_t, int32_t); }
        else return CDNA_NO(RAD_E_DTYPE);
#undef LAUNCH_ICAST
        return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
    }
    if (yi || from < 0 || to < 0) return CDNA_NO(RAD_E_DTYPE);

#define LAUNCH_CAST(FV, TV) \
    CDNA_KLAUNCH(CDNA_KNAME((cast_kernel<FV, TV>)), grid, block, s, cdna_p(X), cdna_p(Y), M, n, x_ld, y_ld)
    if      (from == 0 && to == 0) LAUNCH_CAST(0, 0);
    else if (from == 0 && to == 1) LAUNCH_CAST(0, 1);
    else if (from == 0 && to == 2) LAUNCH_CAST(0, 2);
    else if (from == 1 && to == 0) LAUNCH_CAST(1, 0);
    else if (from == 1 && to == 1) LAUNCH_CAST(1, 1);
    else if (from == 1 && to == 2) LAUNCH_CAST(1, 2);
    else if (from == 2 && to == 0) LAUNCH_CAST(2, 0);
    else if (from == 2 && to == 1) LAUNCH_CAST(2, 1);
    else                           LAUNCH_CAST(2, 2);
#undef LAUNCH_CAST
    return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
}

static int launch_unary(const RadArgs* a, RadStream stream, int op)
{
    const RadTensor* X = cdna_opt(a, 0);
    const RadTensor* Y = cdna_opt(a, 1);
    if (!X || !Y) return CDNA_NO(RAD_E_INVAL);
    if (X->dtype != Y->dtype || (X->dtype != RAD_BF16 && X->dtype != RAD_F16))
        return CDNA_NO(RAD_E_DTYPE);

    const long long n = cdna_geti_or(a, "n", cdna_dim(X, (int)X->rank - 1));
    if (n <= 0) return CDNA_NO(RAD_E_SHAPE);
    long long M = 0, my = 0;
    const long long x_ld = cdna_rows_pitch(X, n, &M);
    const long long y_ld = cdna_rows_pitch(Y, n, &my);
    if (x_ld < 0 || y_ld < 0) return CDNA_NO(RAD_E_STRIDE);
    if (M <= 0 || my != M) return CDNA_NO(RAD_E_SHAPE);

    const long long tot = M * n;
    const dim3 grid((unsigned)((tot + kNThreads - 1) / kNThreads)), block(kNThreads);
    hipStream_t s = (hipStream_t)(uintptr_t)stream;
    const int f16 = (X->dtype == RAD_F16);

    if (!f16) {
        if      (op == OP_SILU)    CDNA_KLAUNCH(CDNA_KNAME((unary_kernel<0, OP_SILU>)),    grid, block, s, (const uint16_t*)cdna_p(X), (uint16_t*)cdna_p(Y), M, n, x_ld, y_ld);
        else if (op == OP_GELU)    CDNA_KLAUNCH(CDNA_KNAME((unary_kernel<0, OP_GELU>)),    grid, block, s, (const uint16_t*)cdna_p(X), (uint16_t*)cdna_p(Y), M, n, x_ld, y_ld);
        else                       CDNA_KLAUNCH(CDNA_KNAME((unary_kernel<0, OP_SIGMOID>)), grid, block, s, (const uint16_t*)cdna_p(X), (uint16_t*)cdna_p(Y), M, n, x_ld, y_ld);
    } else {
        if      (op == OP_SILU)    CDNA_KLAUNCH(CDNA_KNAME((unary_kernel<1, OP_SILU>)),    grid, block, s, (const uint16_t*)cdna_p(X), (uint16_t*)cdna_p(Y), M, n, x_ld, y_ld);
        else if (op == OP_GELU)    CDNA_KLAUNCH(CDNA_KNAME((unary_kernel<1, OP_GELU>)),    grid, block, s, (const uint16_t*)cdna_p(X), (uint16_t*)cdna_p(Y), M, n, x_ld, y_ld);
        else                       CDNA_KLAUNCH(CDNA_KNAME((unary_kernel<1, OP_SIGMOID>)), grid, block, s, (const uint16_t*)cdna_p(X), (uint16_t*)cdna_p(Y), M, n, x_ld, y_ld);
    }
    return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
}

extern "C" int cdna_rad_silu   (const RadArgs* a, RadStream s) { return launch_unary(a, s, OP_SILU); }
extern "C" int cdna_rad_gelu   (const RadArgs* a, RadStream s) { return launch_unary(a, s, OP_GELU); }
extern "C" int cdna_rad_sigmoid(const RadArgs* a, RadStream s) { return launch_unary(a, s, OP_SIGMOID); }

extern "C" int cdna_rad_act_mul(const RadArgs* a, RadStream stream)
{
    const RadTensor* A = cdna_opt(a, 0);
    const RadTensor* B = cdna_opt(a, 1);
    const RadTensor* Y = cdna_opt(a, 2);
    if (!A || !B || !Y) return CDNA_NO(RAD_E_INVAL);
    if (A->dtype != B->dtype || A->dtype != Y->dtype || (A->dtype != RAD_BF16 && A->dtype != RAD_F16))
        return CDNA_NO(RAD_E_DTYPE);

    const char* act = cdna_gets(a, "act");
    int op = OP_SILU;
    if (!act || !std::strcmp(act, "silu")) op = OP_SILU;
    else if (!std::strcmp(act, "gelu")) op = OP_GELU;
    else if (!std::strcmp(act, "sigmoid")) op = OP_SIGMOID;
    else if (!std::strcmp(act, "gelu_tanh")) op = 3;
    else if (!std::strcmp(act, "quick_gelu")) op = 4;
    else return CDNA_NO(RAD_E_INVAL);

    const long long n = cdna_geti_or(a, "n", cdna_dim(A, (int)A->rank - 1));
    if (n <= 0) return CDNA_NO(RAD_E_SHAPE);
    long long M = 0, mb = 0, my = 0;
    const long long a_ld = cdna_rows_pitch(A, n, &M);
    const long long b_ld = cdna_rows_pitch(B, n, &mb);
    const long long y_ld = cdna_rows_pitch(Y, n, &my);
    if (a_ld < 0 || b_ld < 0 || y_ld < 0) return CDNA_NO(RAD_E_STRIDE);
    if (M <= 0 || my != M || (mb != M && mb != 1)) return CDNA_NO(RAD_E_SHAPE);

    const int b_bcast = (mb == 1 && M > 1) ? 1 : 0;
    const long long tot = M * n;
    const dim3 grid((unsigned)((tot + kNThreads - 1) / kNThreads)), block(kNThreads);
    hipStream_t s = (hipStream_t)(uintptr_t)stream;
    const int f16 = (A->dtype == RAD_F16);

    if (!f16) {
        if      (op == OP_SILU)    CDNA_KLAUNCH(CDNA_KNAME((act_mul_kernel<0, OP_SILU>)),    grid, block, s, (const uint16_t*)cdna_p(A), (const uint16_t*)cdna_p(B), (uint16_t*)cdna_p(Y), M, n, a_ld, b_ld, y_ld, b_bcast);
        else if (op == OP_GELU)    CDNA_KLAUNCH(CDNA_KNAME((act_mul_kernel<0, OP_GELU>)),    grid, block, s, (const uint16_t*)cdna_p(A), (const uint16_t*)cdna_p(B), (uint16_t*)cdna_p(Y), M, n, a_ld, b_ld, y_ld, b_bcast);
        else if (op == OP_SIGMOID) CDNA_KLAUNCH(CDNA_KNAME((act_mul_kernel<0, OP_SIGMOID>)), grid, block, s, (const uint16_t*)cdna_p(A), (const uint16_t*)cdna_p(B), (uint16_t*)cdna_p(Y), M, n, a_ld, b_ld, y_ld, b_bcast);
        else if (op == 3)          CDNA_KLAUNCH(CDNA_KNAME((act_mul_kernel<0, 3>)),          grid, block, s, (const uint16_t*)cdna_p(A), (const uint16_t*)cdna_p(B), (uint16_t*)cdna_p(Y), M, n, a_ld, b_ld, y_ld, b_bcast);
        else                       CDNA_KLAUNCH(CDNA_KNAME((act_mul_kernel<0, 4>)),          grid, block, s, (const uint16_t*)cdna_p(A), (const uint16_t*)cdna_p(B), (uint16_t*)cdna_p(Y), M, n, a_ld, b_ld, y_ld, b_bcast);
    } else {
        if      (op == OP_SILU)    CDNA_KLAUNCH(CDNA_KNAME((act_mul_kernel<1, OP_SILU>)),    grid, block, s, (const uint16_t*)cdna_p(A), (const uint16_t*)cdna_p(B), (uint16_t*)cdna_p(Y), M, n, a_ld, b_ld, y_ld, b_bcast);
        else if (op == OP_GELU)    CDNA_KLAUNCH(CDNA_KNAME((act_mul_kernel<1, OP_GELU>)),    grid, block, s, (const uint16_t*)cdna_p(A), (const uint16_t*)cdna_p(B), (uint16_t*)cdna_p(Y), M, n, a_ld, b_ld, y_ld, b_bcast);
        else if (op == OP_SIGMOID) CDNA_KLAUNCH(CDNA_KNAME((act_mul_kernel<1, OP_SIGMOID>)), grid, block, s, (const uint16_t*)cdna_p(A), (const uint16_t*)cdna_p(B), (uint16_t*)cdna_p(Y), M, n, a_ld, b_ld, y_ld, b_bcast);
        else if (op == 3)          CDNA_KLAUNCH(CDNA_KNAME((act_mul_kernel<1, 3>)),          grid, block, s, (const uint16_t*)cdna_p(A), (const uint16_t*)cdna_p(B), (uint16_t*)cdna_p(Y), M, n, a_ld, b_ld, y_ld, b_bcast);
        else                       CDNA_KLAUNCH(CDNA_KNAME((act_mul_kernel<1, 4>)),          grid, block, s, (const uint16_t*)cdna_p(A), (const uint16_t*)cdna_p(B), (uint16_t*)cdna_p(Y), M, n, a_ld, b_ld, y_ld, b_bcast);
    }
    return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
}

static int launch_gated(const RadArgs* a, RadStream stream, int op)
{
    const RadTensor* GU = cdna_opt(a, 0);
    const RadTensor* Y  = cdna_opt(a, 1);
    if (!GU || !Y) return CDNA_NO(RAD_E_INVAL);
    if (GU->dtype != Y->dtype || (GU->dtype != RAD_BF16 && GU->dtype != RAD_F16))
        return CDNA_NO(RAD_E_DTYPE);

    const long long n = cdna_geti_or(a, "n", cdna_dim(Y, (int)Y->rank - 1));
    if (n <= 0) return CDNA_NO(RAD_E_SHAPE);
    long long M = 0, my = 0;
    const long long gu_ld = cdna_rows_pitch(GU, 2 * n, &M);
    const long long y_ld  = cdna_rows_pitch(Y, n, &my);
    if (gu_ld < 0 || y_ld < 0) return CDNA_NO(RAD_E_STRIDE);
    if (M <= 0 || my != M) return CDNA_NO(RAD_E_SHAPE);

    const long long tot = M * n;
    const dim3 grid((unsigned)((tot + kNThreads - 1) / kNThreads)), block(kNThreads);
    hipStream_t s = (hipStream_t)(uintptr_t)stream;
    const int f16 = (GU->dtype == RAD_F16);

    if (!f16) {
        if (op == OP_SILU_MUL)
            CDNA_KLAUNCH(CDNA_KNAME((gated_kernel<0, OP_SILU_MUL>)), grid, block, s, (const uint16_t*)cdna_p(GU), (uint16_t*)cdna_p(Y), M, n, gu_ld, y_ld);
        else
            CDNA_KLAUNCH(CDNA_KNAME((gated_kernel<0, OP_GELU_MUL>)), grid, block, s, (const uint16_t*)cdna_p(GU), (uint16_t*)cdna_p(Y), M, n, gu_ld, y_ld);
    } else {
        if (op == OP_SILU_MUL)
            CDNA_KLAUNCH(CDNA_KNAME((gated_kernel<1, OP_SILU_MUL>)), grid, block, s, (const uint16_t*)cdna_p(GU), (uint16_t*)cdna_p(Y), M, n, gu_ld, y_ld);
        else
            CDNA_KLAUNCH(CDNA_KNAME((gated_kernel<1, OP_GELU_MUL>)), grid, block, s, (const uint16_t*)cdna_p(GU), (uint16_t*)cdna_p(Y), M, n, gu_ld, y_ld);
    }
    return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
}

extern "C" int cdna_rad_silu_mul(const RadArgs* a, RadStream s) { return launch_gated(a, s, OP_SILU_MUL); }
extern "C" int cdna_rad_gelu_mul(const RadArgs* a, RadStream s) { return launch_gated(a, s, OP_GELU_MUL); }

extern "C" int cdna_rad_logit_softcap(const RadArgs* a, RadStream stream)
{
    const RadTensor* X = cdna_opt(a, 0);
    const RadTensor* Y = cdna_opt(a, 1);
    if (!X || !Y) return CDNA_NO(RAD_E_INVAL);
    if (X->dtype != Y->dtype || (X->dtype != RAD_BF16 && X->dtype != RAD_F16 && X->dtype != RAD_F32))
        return CDNA_NO(RAD_E_DTYPE);

    const float cap = (float)cdna_getf_or(a, "cap", 30.0);
    if (!(cap > 0.0f)) return CDNA_NO(RAD_E_INVAL);
    const long long n = cdna_geti_or(a, "n", cdna_dim(X, (int)X->rank - 1));
    if (n <= 0) return CDNA_NO(RAD_E_SHAPE);
    long long M = 0, my = 0;
    const long long x_ld = cdna_rows_pitch(X, n, &M);
    const long long y_ld = cdna_rows_pitch(Y, n, &my);
    if (x_ld < 0 || y_ld < 0) return CDNA_NO(RAD_E_STRIDE);
    if (M <= 0 || my != M) return CDNA_NO(RAD_E_SHAPE);

    const long long tot = M * n;
    const dim3 grid((unsigned)((tot + kNThreads - 1) / kNThreads)), block(kNThreads);
    hipStream_t s = (hipStream_t)(uintptr_t)stream;

    if (X->dtype == RAD_BF16)
        CDNA_KLAUNCH(CDNA_KNAME((softcap_kernel<0>)), grid, block, s, cdna_p(Y), cdna_p(X), M, n, x_ld, y_ld, cap, 1.0f / cap);
    else if (X->dtype == RAD_F16)
        CDNA_KLAUNCH(CDNA_KNAME((softcap_kernel<1>)), grid, block, s, cdna_p(Y), cdna_p(X), M, n, x_ld, y_ld, cap, 1.0f / cap);
    else
        CDNA_KLAUNCH(CDNA_KNAME((softcap_kernel<2>)), grid, block, s, cdna_p(Y), cdna_p(X), M, n, x_ld, y_ld, cap, 1.0f / cap);
    return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
}

extern "C" int cdna_rad_softmax(const RadArgs* a, RadStream stream)
{
    const RadTensor* X = cdna_opt(a, 0);
    const RadTensor* Y = cdna_opt(a, 1);
    if (!X || !Y) return CDNA_NO(RAD_E_INVAL);
    if (X->dtype != Y->dtype || (X->dtype != RAD_BF16 && X->dtype != RAD_F16 && X->dtype != RAD_F32))
        return CDNA_NO(RAD_E_DTYPE);

    const long long n = cdna_geti_or(a, "n", cdna_dim(X, (int)X->rank - 1));
    if (n <= 0) return CDNA_NO(RAD_E_SHAPE);
    long long M = 0, my = 0;
    const long long x_ld = cdna_rows_pitch(X, n, &M);
    const long long y_ld = cdna_rows_pitch(Y, n, &my);
    if (x_ld < 0 || y_ld < 0) return CDNA_NO(RAD_E_STRIDE);
    if (M <= 0 || my != M) return CDNA_NO(RAD_E_SHAPE);

    const dim3 grid((unsigned)M), block(kNThreads);
    hipStream_t s = (hipStream_t)(uintptr_t)stream;

    if (X->dtype == RAD_BF16)
        CDNA_KLAUNCH(CDNA_KNAME((softmax_kernel<0>)), grid, block, s, cdna_p(X), cdna_p(Y), (int)n, x_ld, y_ld);
    else if (X->dtype == RAD_F16)
        CDNA_KLAUNCH(CDNA_KNAME((softmax_kernel<1>)), grid, block, s, cdna_p(X), cdna_p(Y), (int)n, x_ld, y_ld);
    else
        CDNA_KLAUNCH(CDNA_KNAME((softmax_kernel<2>)), grid, block, s, cdna_p(X), cdna_p(Y), (int)n, x_ld, y_ld);
    return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
}

extern "C" int cdna_rad_grid_embed(const RadArgs* a, RadStream stream)
{
    const RadTensor* X = cdna_opt(a, 0);
    const RadTensor* T = cdna_opt(a, 1);
    const RadTensor* C = cdna_opt(a, 2);
    if (!X || !T || !C) return CDNA_NO(RAD_E_INVAL);
    if ((X->dtype != RAD_BF16 && X->dtype != RAD_F16) || (C->dtype != RAD_I32)) return CDNA_NO(RAD_E_DTYPE);
    const int tf = (T->dtype == RAD_F32) ? 2 : (T->dtype == RAD_F16) ? 1 : (T->dtype == RAD_BF16) ? 0 : -1;
    if (tf < 0) return CDNA_NO(RAD_E_DTYPE);
    const long long n    = cdna_geti_or(a, "n", cdna_dim(T, (int)T->rank - 1));
    const long long side = cdna_geti_or(a, "side", 0);
    if (n <= 0 || side <= 0 || cdna_numel(T) < side * side * n) return CDNA_NO(RAD_E_SHAPE);
    long long rows = 0, trows = 0;
    const long long x_ld = cdna_rows_pitch(X, n, &rows);
    const long long t_ld = cdna_rows_pitch(T, n, &trows);
    if (x_ld < 0 || t_ld < 0 || rows <= 0 || trows < side * side) return CDNA_NO(RAD_E_STRIDE);
    if (C->rank != 2 || C->shape[0] < 4 || C->shape[1] < rows) return CDNA_NO(RAD_E_SHAPE);
    hipStream_t s = (hipStream_t)(uintptr_t)stream;
    const int xf = (X->dtype == RAD_F16);
#define LAUNCH_GE(XV, TV) CDNA_KLAUNCH(CDNA_KNAME((grid_embed_kernel<XV, TV>)), dim3((unsigned)rows), dim3(kNThreads), s, \
        (uint16_t*)cdna_p(X), cdna_p(T), (const int32_t*)cdna_p(C), (int)rows, (int)n, (int)side, x_ld, t_ld, \
        C->stride[0], C->stride[1])
    if (xf) { if (tf == 0) LAUNCH_GE(1, 0); else if (tf == 1) LAUNCH_GE(1, 1); else LAUNCH_GE(1, 2); }
    else    { if (tf == 0) LAUNCH_GE(0, 0); else if (tf == 1) LAUNCH_GE(0, 1); else LAUNCH_GE(0, 2); }
#undef LAUNCH_GE
    return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
}

extern "C" int cdna_rad_rope_table(const RadArgs* a, RadStream stream)
{
    const RadTensor* Pos = cdna_opt(a, 0);
    const RadTensor* CS  = cdna_opt(a, 1);
    if (!Pos || !CS) return CDNA_NO(RAD_E_INVAL);
    if ((Pos->dtype != RAD_I32 && Pos->dtype != RAD_I64) || !cdna_contig(Pos) || !cdna_contig(CS))
        return CDNA_NO(RAD_E_DTYPE);
    const int dt = (CS->dtype == RAD_F32) ? 2 : (CS->dtype == RAD_F16) ? 1 : (CS->dtype == RAD_BF16) ? 0 : -1;
    if (dt < 0) return CDNA_NO(RAD_E_DTYPE);
    const long long rot = cdna_geti_or(a, "rot", 0);
    const long long hd  = cdna_geti_or(a, "head_dim", 0);
    if (rot < 2 || (rot & 1)) return CDNA_NO(RAD_E_SHAPE);
    long long den = rot;
    const char* lad = cdna_gets(a, "ladder");
    if (lad && !std::strcmp(lad, "head")) { if (hd <= 0) return CDNA_NO(RAD_E_SHAPE); den = hd; }
    else if (lad && std::strcmp(lad, "rotary") != 0) return CDNA_NO(RAD_E_UNSUPPORTED);
    const long long M = cdna_numel(Pos);
    if (M <= 0 || cdna_numel(CS) % rot) return CDNA_NO(RAD_E_SHAPE);
    const long long rows = cdna_numel(CS) / rot;
    const float theta = (float)cdna_getf_or(a, "theta", 10000.0);
    const float scale = (float)cdna_getf_or(a, "scale", 1.0);
    const RadYarn y = rad_yarn_args(a);
    if (!rad_yarn_valid(y) || (y.factor != 0.0f && scale != 1.0f)) return CDNA_NO(RAD_E_INVAL);
    const long long tot = M * (rot / 2);
    const dim3 grid((unsigned)((tot + kNThreads - 1) / kNThreads)), block(kNThreads);
    hipStream_t s = (hipStream_t)(uintptr_t)stream;
    const int pk = (Pos->dtype == RAD_I64) ? 1 : 0;
#define LAUNCH_RT(D) CDNA_KLAUNCH(CDNA_KNAME((rope_table_kernel<D>)), grid, block, s, cdna_p(Pos), pk, cdna_p(CS), \
                                  (int)M, (int)rot, rows, (int)den, theta, scale, y)
    if (dt == 2) LAUNCH_RT(2); else if (dt == 1) LAUNCH_RT(1); else LAUNCH_RT(0);
#undef LAUNCH_RT
    return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
}

extern "C" int cdna_rad_rope(const RadArgs* a, RadStream stream)
{
    const RadTensor* QKV = cdna_opt(a, 0);
    const RadTensor* Pos = cdna_opt(a, 1);
    if (!QKV || !Pos) return CDNA_NO(RAD_E_INVAL);
    if (QKV->dtype != RAD_BF16 && QKV->dtype != RAD_F16) return CDNA_NO(RAD_E_DTYPE);
    int pos_kind = 0;
    if      (Pos->dtype == RAD_I32) pos_kind = 0;
    else if (Pos->dtype == RAD_I64) pos_kind = 1;
    else if (Pos->dtype == RAD_F32) pos_kind = 2;
    else return CDNA_NO(RAD_E_DTYPE);

    const int head_dim  = (int)cdna_geti_or(a, "head_dim", 0);
    const int n_head    = (int)cdna_geti_or(a, "n_head", 0);
    const int n_head_kv = (int)cdna_geti_or(a, "n_head_kv", 0);
    const int rot_dim   = (int)cdna_geti_or(a, "rotary_dim", head_dim);
    const float theta   = (float)cdna_getf_or(a, "theta", 10000.0);
    const float scale   = (float)cdna_getf_or(a, "scale", 1.0);
    /* rotary_offset and inverse: only the defaults are served. */
    if (cdna_geti_or(a, "rotary_offset", 0) != 0 || cdna_geti_or(a, "inverse", 0) != 0)
        return CDNA_NO(RAD_E_UNSUPPORTED);
    if (head_dim <= 0 || (head_dim & 1) || n_head < 0 || n_head_kv < 0) return CDNA_NO(RAD_E_SHAPE);
    const int n_rot = n_head + n_head_kv;
    if (n_rot <= 0 || rot_dim <= 0 || (rot_dim & 1) || rot_dim > head_dim)
        return CDNA_NO(RAD_E_SHAPE);

    const char* ladder_s = cdna_gets(a, "ladder");
    int ladder_dim = rot_dim;
    if (ladder_s && *ladder_s) {
        if (!std::strcmp(ladder_s, "head")) ladder_dim = head_dim;
        else if (!std::strcmp(ladder_s, "rotary")) ladder_dim = rot_dim;
        else return CDNA_NO(RAD_E_INVAL);
    }

    const char* mode_s = cdna_gets(a, "mode");
    int mode = ROPE_NEOX;
    if (mode_s && *mode_s) {
        if      (!std::strcmp(mode_s, "neox"))   mode = ROPE_NEOX;
        else if (!std::strcmp(mode_s, "gptj"))   mode = ROPE_GPTJ;
        else if (!std::strcmp(mode_s, "mrope"))  mode = ROPE_MROPE;
        else if (!std::strcmp(mode_s, "imrope")) mode = ROPE_IMROPE;
        else if (!std::strcmp(mode_s, "axial"))  mode = ROPE_AXIAL;
        else return CDNA_NO(RAD_E_INVAL);
    }

    const long long min_cols = (long long)n_rot * head_dim;
    const int last = (int)QKV->rank - 1;
    if (QKV->rank == 0 || QKV->shape[last] < min_cols) return CDNA_NO(RAD_E_SHAPE);
    long long M = 0;
    const long long row_stride = cdna_rows_pitch(QKV, QKV->shape[last], &M);
    if (row_stride < min_cols || M <= 0) return CDNA_NO(RAD_E_STRIDE);

    /* Sections as libref reads them ("11 11 10" or "11,11,10", up to 8, each positive). */
    const int nfreq = rot_dim >> 1;
    RopeSec sec{};
    {
        const char* v = cdna_gets(a, "sections");
        while (v && *v && sec.n < 8) {
            while (*v == ',' || *v == ' ') ++v;
            if (!*v) break;
            char* end = nullptr;
            const long x = std::strtol(v, &end, 10);
            if (end == v || x <= 0) return CDNA_NO(RAD_E_SHAPE);
            sec.start[sec.n + 1] = sec.start[sec.n] + (int)x;
            ++sec.n;
            v = end;
        }
    }
    /* Positions [M] carry one component (mrope/imrope/axial reduce to neox, as in libref);
     * [C, M] carry C components, component-major, and need sections. */
    const bool multi = Pos->rank >= 2;
    long long pos_c_stride = 0;
    int s0 = nfreq, s1 = 0, s2 = 0;
    int kmode = mode;
    if (multi) {
        if (mode == ROPE_NEOX || mode == ROPE_GPTJ || sec.n <= 0) return CDNA_NO(RAD_E_SHAPE);
        const int need = (mode == ROPE_IMROPE) ? 3 : sec.n;
        if (Pos->shape[0] < need || Pos->shape[0] > 8 || Pos->shape[1] < M) return CDNA_NO(RAD_E_SHAPE);
        if ((mode == ROPE_MROPE || mode == ROPE_AXIAL) && sec.start[sec.n] != nfreq) return CDNA_NO(RAD_E_SHAPE);
        if (mode == ROPE_IMROPE) {
            if (sec.n < 3) return CDNA_NO(RAD_E_SHAPE);
            s0 = sec.start[1]; s1 = sec.start[2] - sec.start[1]; s2 = sec.start[3] - sec.start[2];
        }
        if (Pos->stride[1] != 1) return CDNA_NO(RAD_E_STRIDE);
        pos_c_stride = Pos->stride[0];
    } else {
        if (cdna_numel(Pos) < M || !cdna_contig(Pos)) return CDNA_NO(RAD_E_SHAPE);
        if (mode != ROPE_GPTJ) kmode = ROPE_NEOX;
    }

    RadYarn y = rad_yarn_args(a);
    if (!rad_yarn_valid(y)) return CDNA_NO(RAD_E_INVAL);
    if (y.factor != 0.0f && (mode == ROPE_AXIAL || scale != 1.0f)) return CDNA_NO(RAD_E_UNSUPPORTED);
    const RadLlama3 l3 = rad_llama3_args(a);
    if (!rad_llama3_valid(l3) || (l3.factor != 0.0f && y.factor != 0.0f)) return CDNA_NO(RAD_E_INVAL);
    if (l3.factor != 0.0f && (mode == ROPE_AXIAL || multi)) return CDNA_NO(RAD_E_UNSUPPORTED);

    const int pair_span = (ladder_dim == head_dim && rot_dim < head_dim && !multi && mode == ROPE_NEOX)
                        ? head_dim
                        : rot_dim;
    mode = kmode;

    const long long tot = M * (long long)n_rot * nfreq;
    const dim3 grid((unsigned)((tot + kNThreads - 1) / kNThreads)), block(kNThreads);
    hipStream_t s = (hipStream_t)(uintptr_t)stream;
    const int f16 = (QKV->dtype == RAD_F16);

#define LAUNCH_ROPE(F16V, MV, PK) \
    CDNA_KLAUNCH(CDNA_KNAME((rope_kernel<F16V, MV, PK>)), grid, block, s, \
                 (uint16_t*)cdna_p(QKV), cdna_p(Pos), (int)M, head_dim, n_rot, pair_span, nfreq, ladder_dim, \
                 row_stride, theta, scale, s0, s1, s2, pos_c_stride, y, l3, sec)
#define LAUNCH_ROPE_M(F16V, MV) \
    do { if (pos_kind == 0) LAUNCH_ROPE(F16V, MV, 0); else if (pos_kind == 1) LAUNCH_ROPE(F16V, MV, 1); else LAUNCH_ROPE(F16V, MV, 2); } while (0)
    if (!f16) {
        if      (mode == ROPE_NEOX)   LAUNCH_ROPE_M(0, ROPE_NEOX);
        else if (mode == ROPE_GPTJ)   LAUNCH_ROPE_M(0, ROPE_GPTJ);
        else if (mode == ROPE_MROPE)  LAUNCH_ROPE_M(0, ROPE_MROPE);
        else if (mode == ROPE_IMROPE) LAUNCH_ROPE_M(0, ROPE_IMROPE);
        else                          LAUNCH_ROPE_M(0, ROPE_AXIAL);
    } else {
        if      (mode == ROPE_NEOX)   LAUNCH_ROPE_M(1, ROPE_NEOX);
        else if (mode == ROPE_GPTJ)   LAUNCH_ROPE_M(1, ROPE_GPTJ);
        else if (mode == ROPE_MROPE)  LAUNCH_ROPE_M(1, ROPE_MROPE);
        else if (mode == ROPE_IMROPE) LAUNCH_ROPE_M(1, ROPE_IMROPE);
        else                          LAUNCH_ROPE_M(1, ROPE_AXIAL);
    }
#undef LAUNCH_ROPE_M
#undef LAUNCH_ROPE
    return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
}

extern "C" int cdna_rad_kv_store(const RadArgs* a, RadStream stream)
{
    const RadTensor* K     = cdna_opt(a, 0);
    const RadTensor* V     = cdna_opt(a, 1);
    const RadTensor* Slots = cdna_opt(a, 2);
    const RadTensor* Cache = cdna_opt(a, 3);
    if (!K || !V || !Slots || !Cache) return CDNA_NO(RAD_E_INVAL);
    if (K->dtype != V->dtype || (K->dtype != RAD_BF16 && K->dtype != RAD_F16))
        return CDNA_NO(RAD_E_DTYPE);
    if (Slots->dtype != RAD_I32 || !cdna_contig(Slots)) return CDNA_NO(RAD_E_DTYPE);

    int kv_kind = -1;
    if      (Cache->dtype == RAD_BF16)   kv_kind = 0;
    else if (Cache->dtype == RAD_F16)    kv_kind = 1;
    else if (Cache->dtype == RAD_F8E4M3) kv_kind = 2;
    else if (Cache->dtype == RAD_I8)     kv_kind = 3;
    else return CDNA_NO(RAD_E_DTYPE);

    const int head_dim   = (int)cdna_geti_or(a, "head_dim", 0);
    const int block_size = (int)cdna_geti_or(a, "block_size", 16);
    if (head_dim <= 0 || block_size <= 0 || Cache->rank != 4) return CDNA_NO(RAD_E_SHAPE);
    const int kv_heads = (int)Cache->shape[1];
    const long long want_d3 = (kv_kind == 3) ? (2LL * head_dim + 4) : (2LL * head_dim);
    if (kv_heads <= 0 || Cache->shape[2] != block_size || Cache->shape[3] != want_d3 || Cache->stride[3] != 1)
        return CDNA_NO(RAD_E_SHAPE);

    const long long row_elems = (long long)kv_heads * head_dim;
    long long M = 0, mv = 0;
    const long long k_ld = cdna_rows_pitch(K, row_elems, &M);
    const long long v_ld = cdna_rows_pitch(V, row_elems, &mv);
    if (k_ld < 0 || v_ld < 0) return CDNA_NO(RAD_E_STRIDE);
    /* Rows come from slot_mapping (as in libref): k/v may carry padding rows past it. */
    if (M <= 0 || mv != M) return CDNA_NO(RAD_E_SHAPE);
    const long long nslot = cdna_numel(Slots);
    if (nslot <= 0 || nslot > M) return CDNA_NO(RAD_E_SHAPE);
    M = nslot;
    /* Out-of-range slots are skipped on device (the slot values live there). */
    const long long n_slots = Cache->shape[0] * (long long)block_size;

    hipStream_t s = (hipStream_t)(uintptr_t)stream;
    const int in_f16 = (K->dtype == RAD_F16);

    if (kv_kind == 3) {
        const dim3 grid((unsigned)(M * kv_heads)), block(kWave);
        if (!in_f16)
            CDNA_KLAUNCH(CDNA_KNAME((kv_store_i8_kernel<0>)), grid, block, s,
                         (const uint16_t*)cdna_p(K), (const uint16_t*)cdna_p(V),
                         (const int32_t*)cdna_p(Slots), (int8_t*)cdna_p(Cache),
                         (int)M, kv_heads, head_dim, block_size, n_slots, k_ld, v_ld,
                         Cache->stride[0], Cache->stride[1], Cache->stride[2]);
        else
            CDNA_KLAUNCH(CDNA_KNAME((kv_store_i8_kernel<1>)), grid, block, s,
                         (const uint16_t*)cdna_p(K), (const uint16_t*)cdna_p(V),
                         (const int32_t*)cdna_p(Slots), (int8_t*)cdna_p(Cache),
                         (int)M, kv_heads, head_dim, block_size, n_slots, k_ld, v_ld,
                         Cache->stride[0], Cache->stride[1], Cache->stride[2]);
        return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
    }

    const double ks = cdna_getf_or(a, "k_scale", 1.0);
    const double vs = cdna_getf_or(a, "v_scale", 1.0);
    const float k_inv = (ks != 0.0) ? (float)(1.0 / ks) : 1.0f;
    const float v_inv = (vs != 0.0) ? (float)(1.0 / vs) : 1.0f;

    const long long tot = M * row_elems;
    const dim3 grid((unsigned)((tot + kNThreads - 1) / kNThreads)), block(kNThreads);

    if (!in_f16) {
        if      (kv_kind == 0) CDNA_KLAUNCH(CDNA_KNAME((kv_store_kernel<0, 0>)), grid, block, s, (const uint16_t*)cdna_p(K), (const uint16_t*)cdna_p(V), (const int32_t*)cdna_p(Slots), cdna_p(Cache), (int)M, kv_heads, head_dim, block_size, n_slots, k_ld, v_ld, Cache->stride[0], Cache->stride[1], Cache->stride[2], k_inv, v_inv);
        else if (kv_kind == 1) CDNA_KLAUNCH(CDNA_KNAME((kv_store_kernel<0, 1>)), grid, block, s, (const uint16_t*)cdna_p(K), (const uint16_t*)cdna_p(V), (const int32_t*)cdna_p(Slots), cdna_p(Cache), (int)M, kv_heads, head_dim, block_size, n_slots, k_ld, v_ld, Cache->stride[0], Cache->stride[1], Cache->stride[2], k_inv, v_inv);
        else                   CDNA_KLAUNCH(CDNA_KNAME((kv_store_kernel<0, 2>)), grid, block, s, (const uint16_t*)cdna_p(K), (const uint16_t*)cdna_p(V), (const int32_t*)cdna_p(Slots), cdna_p(Cache), (int)M, kv_heads, head_dim, block_size, n_slots, k_ld, v_ld, Cache->stride[0], Cache->stride[1], Cache->stride[2], k_inv, v_inv);
    } else {
        if      (kv_kind == 0) CDNA_KLAUNCH(CDNA_KNAME((kv_store_kernel<1, 0>)), grid, block, s, (const uint16_t*)cdna_p(K), (const uint16_t*)cdna_p(V), (const int32_t*)cdna_p(Slots), cdna_p(Cache), (int)M, kv_heads, head_dim, block_size, n_slots, k_ld, v_ld, Cache->stride[0], Cache->stride[1], Cache->stride[2], k_inv, v_inv);
        else if (kv_kind == 1) CDNA_KLAUNCH(CDNA_KNAME((kv_store_kernel<1, 1>)), grid, block, s, (const uint16_t*)cdna_p(K), (const uint16_t*)cdna_p(V), (const int32_t*)cdna_p(Slots), cdna_p(Cache), (int)M, kv_heads, head_dim, block_size, n_slots, k_ld, v_ld, Cache->stride[0], Cache->stride[1], Cache->stride[2], k_inv, v_inv);
        else                   CDNA_KLAUNCH(CDNA_KNAME((kv_store_kernel<1, 2>)), grid, block, s, (const uint16_t*)cdna_p(K), (const uint16_t*)cdna_p(V), (const int32_t*)cdna_p(Slots), cdna_p(Cache), (int)M, kv_heads, head_dim, block_size, n_slots, k_ld, v_ld, Cache->stride[0], Cache->stride[1], Cache->stride[2], k_inv, v_inv);
    }
    return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
}

extern "C" int cdna_rad_embed_lookup(const RadArgs* a, RadStream stream)
{
    const RadTensor* Tok = cdna_opt(a, 0);
    const RadTensor* Wte = cdna_opt(a, 1);
    const RadTensor* X   = cdna_opt(a, 2);
    const RadTensor* Ws  = cdna_opt(a, 3);
    if (!Tok || !Wte || !X) return CDNA_NO(RAD_E_INVAL);
    if (Tok->dtype != RAD_I32 || !cdna_contig(Tok)) return CDNA_NO(RAD_E_DTYPE);
    if (X->dtype != RAD_BF16 && X->dtype != RAD_F16) return CDNA_NO(RAD_E_DTYPE);

    const int n_embd  = (int)cdna_geti_or(a, "n_embd", cdna_dim(X, (int)X->rank - 1));
    const int n_vocab = (int)cdna_geti_or(a, "n_vocab", cdna_dim(Wte, 0));
    const int v_off   = (int)cdna_geti_or(a, "vocab_offset", 0);
    if (n_embd <= 0 || n_vocab <= 0) return CDNA_NO(RAD_E_SHAPE);

    long long M = 0;
    const long long x_ld = cdna_rows_pitch(X, n_embd, &M);
    if (x_ld < 0 || M <= 0 || cdna_numel(Tok) < M) return CDNA_NO(RAD_E_SHAPE);

    double wscale_d = 1.0;
    const int has_wscale = cdna_getf(a, "wscale", &wscale_d) ? 1 : 0;
    const float wscale = (float)wscale_d;
    double mult_d = 1.0;
    const int has_mult = cdna_getf(a, "mult", &mult_d) ? 1 : 0;
    const int f16 = (X->dtype == RAD_F16);
    const uint16_t mult_bits = f16 ? f32_to_f16((float)mult_d) : f32_to_bf16((float)mult_d);

    const long long tot = M * n_embd;
    const dim3 grid((unsigned)((tot + kNThreads - 1) / kNThreads)), block(kNThreads);
    hipStream_t s = (hipStream_t)(uintptr_t)stream;

    if (Ws) {
        if ((Wte->dtype != RAD_I8 && Wte->dtype != RAD_F8E4M3) || !cdna_contig(Wte) || !cdna_contig(Ws))
            return CDNA_NO(RAD_E_DTYPE);
        int sdt = -1;
        if      (Ws->dtype == RAD_BF16) sdt = 0;
        else if (Ws->dtype == RAD_F16)  sdt = 1;
        else if (Ws->dtype == RAD_F32)  sdt = 2;
        else return CDNA_NO(RAD_E_DTYPE);
        const int cdt = (Wte->dtype == RAD_I8) ? 1 : 0;
        const long long s_cols = cdna_dim(Ws, 1);
        const long long group  = s_cols > 0 ? (n_embd + s_cols - 1) / s_cols : n_embd;
        int shift = 7;
        while ((1 << shift) < group && shift < 20) ++shift;
        const long long code_row  = n_embd;
        const long long scale_row = s_cols * (sdt == 2 ? 4 : 2);
        if (!f16)
            CDNA_KLAUNCH(CDNA_KNAME((embed_lookup_q_kernel<0>)), grid, block, s,
                         (const int32_t*)cdna_p(Tok), (const uint8_t*)cdna_p(Wte), (const uint8_t*)cdna_p(Ws),
                         sdt, cdt, shift, (uint16_t*)cdna_p(X), (int)M, n_embd, n_vocab, v_off,
                         code_row, scale_row, x_ld, mult_bits, has_mult);
        else
            CDNA_KLAUNCH(CDNA_KNAME((embed_lookup_q_kernel<1>)), grid, block, s,
                         (const int32_t*)cdna_p(Tok), (const uint8_t*)cdna_p(Wte), (const uint8_t*)cdna_p(Ws),
                         sdt, cdt, shift, (uint16_t*)cdna_p(X), (int)M, n_embd, n_vocab, v_off,
                         code_row, scale_row, x_ld, mult_bits, has_mult);
    } else {
        if (Wte->dtype != X->dtype) return CDNA_NO(RAD_E_DTYPE);
        long long nw = 0;
        const long long w_ld = cdna_rows_pitch(Wte, n_embd, &nw);
        if (w_ld < 0 || nw < n_vocab) return CDNA_NO(RAD_E_SHAPE);
        if (!f16)
            CDNA_KLAUNCH(CDNA_KNAME((embed_lookup_kernel<0>)), grid, block, s,
                         (const int32_t*)cdna_p(Tok), (const uint16_t*)cdna_p(Wte), (uint16_t*)cdna_p(X),
                         (int)M, n_embd, n_vocab, v_off, w_ld, x_ld, wscale, has_wscale, mult_bits, has_mult);
        else
            CDNA_KLAUNCH(CDNA_KNAME((embed_lookup_kernel<1>)), grid, block, s,
                         (const int32_t*)cdna_p(Tok), (const uint16_t*)cdna_p(Wte), (uint16_t*)cdna_p(X),
                         (int)M, n_embd, n_vocab, v_off, w_ld, x_ld, wscale, has_wscale, mult_bits, has_mult);
    }
    return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
}

extern "C" int cdna_rad_gather_rows(const RadArgs* a, RadStream stream)
{
    const RadTensor* X   = cdna_opt(a, 0);
    const RadTensor* Idx = cdna_opt(a, 1);
    const RadTensor* Y   = cdna_opt(a, 2);
    if (!X || !Idx || !Y) return CDNA_NO(RAD_E_INVAL);
    if (X->dtype != Y->dtype || Idx->dtype != RAD_I32 || !cdna_contig(Idx))
        return CDNA_NO(RAD_E_DTYPE);

    const long long n = cdna_geti_or(a, "n", cdna_dim(X, (int)X->rank - 1));
    if (n <= 0) return CDNA_NO(RAD_E_SHAPE);
    long long n_src = 0, M = 0;
    const long long x_ld = cdna_rows_pitch(X, n, &n_src);
    const long long y_ld = cdna_rows_pitch(Y, n, &M);
    if (x_ld < 0 || y_ld < 0 || M <= 0 || n_src <= 0 || cdna_numel(Idx) < M)
        return CDNA_NO(RAD_E_SHAPE);

    const long long tot = M * n;
    const dim3 grid((unsigned)((tot + kNThreads - 1) / kNThreads)), block(kNThreads);
    hipStream_t s = (hipStream_t)(uintptr_t)stream;

    if (X->dtype == RAD_BF16 || X->dtype == RAD_F16)
        CDNA_KLAUNCH(gather_rows_kernel<uint16_t>, grid, block, s,
                     (const uint16_t*)cdna_p(X), (const int32_t*)cdna_p(Idx), (uint16_t*)cdna_p(Y),
                     (int)M, (int)n, (int)n_src, x_ld, y_ld);
    else if (X->dtype == RAD_F32)
        CDNA_KLAUNCH(gather_rows_kernel<float>, grid, block, s,
                     (const float*)cdna_p(X), (const int32_t*)cdna_p(Idx), (float*)cdna_p(Y),
                     (int)M, (int)n, (int)n_src, x_ld, y_ld);
    else
        return CDNA_NO(RAD_E_DTYPE);
    return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
}

extern "C" int cdna_rad_scatter_rows(const RadArgs* a, RadStream stream)
{
    const RadTensor* V   = cdna_opt(a, 0);
    const RadTensor* Idx = cdna_opt(a, 1);
    const RadTensor* X   = cdna_opt(a, 2);
    if (!X || !Idx || !V) return CDNA_NO(RAD_E_INVAL);
    if (X->dtype != V->dtype || Idx->dtype != RAD_I32 || !cdna_contig(Idx))
        return CDNA_NO(RAD_E_DTYPE);

    const long long n = cdna_geti_or(a, "n", cdna_dim(V, (int)V->rank - 1));
    if (n <= 0) return CDNA_NO(RAD_E_SHAPE);
    long long n_dst = 0, M = 0;
    const long long x_ld = cdna_rows_pitch(X, n, &n_dst);
    const long long v_ld = cdna_rows_pitch(V, n, &M);
    if (x_ld < 0 || v_ld < 0 || M <= 0 || n_dst <= 0 || cdna_numel(Idx) < M)
        return CDNA_NO(RAD_E_SHAPE);

    const long long tot = M * n;
    const dim3 grid((unsigned)((tot + kNThreads - 1) / kNThreads)), block(kNThreads);
    hipStream_t s = (hipStream_t)(uintptr_t)stream;

    if (X->dtype == RAD_BF16 || X->dtype == RAD_F16)
        CDNA_KLAUNCH(scatter_rows_kernel<uint16_t>, grid, block, s,
                     (uint16_t*)cdna_p(X), (const int32_t*)cdna_p(Idx), (const uint16_t*)cdna_p(V),
                     (int)M, (int)n, (int)n_dst, x_ld, v_ld);
    else if (X->dtype == RAD_F32)
        CDNA_KLAUNCH(scatter_rows_kernel<float>, grid, block, s,
                     (float*)cdna_p(X), (const int32_t*)cdna_p(Idx), (const float*)cdna_p(V),
                     (int)M, (int)n, (int)n_dst, x_ld, v_ld);
    else
        return CDNA_NO(RAD_E_DTYPE);
    return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
}

extern "C" int cdna_rad_kv_len_trim(const RadArgs* a, RadStream stream)
{
    const RadTensor* Seq  = cdna_opt(a, 0);
    const RadTensor* Tail = cdna_opt(a, 1);
    const RadTensor* Out  = cdna_opt(a, 2);
    if (!Seq || !Out) return CDNA_NO(RAD_E_INVAL);
    if (Seq->dtype != RAD_I32 || Out->dtype != RAD_I32) return CDNA_NO(RAD_E_DTYPE);
    if (!cdna_contig(Seq) || !cdna_contig(Out)) return CDNA_NO(RAD_E_STRIDE);

    const long long n_seq = cdna_numel(Out);
    if (n_seq <= 0 || n_seq > 64 || cdna_numel(Seq) < n_seq) return CDNA_NO(RAD_E_SHAPE);
    long long trim = cdna_geti_or(a, "trim", 0);
    if (Tail) trim = cdna_dim(Tail, 0);
    if (trim < 0) return CDNA_NO(RAD_E_INVAL);

    hipStream_t s = (hipStream_t)(uintptr_t)stream;
    CDNA_KLAUNCH(kv_len_trim_kernel, dim3(1), dim3(64), s,
                 (const int32_t*)cdna_p(Seq), (int32_t*)cdna_p(Out), (int)n_seq, (int)trim);
    return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
}

extern "C" int cdna_rad_mul_weight(const RadArgs* a, RadStream stream)
{
    const RadTensor* X = cdna_opt(a, 0);
    const RadTensor* W = cdna_opt(a, 1);
    const RadTensor* Y = cdna_opt(a, 2);
    if (!X || !W || !Y) return CDNA_NO(RAD_E_INVAL);
    const bool y_f32 = (Y->dtype == RAD_F32);
    if (!y_f32 && Y->dtype != RAD_BF16) return CDNA_NO(RAD_E_DTYPE);
    if (y_f32 ? (X->dtype != RAD_BF16 && X->dtype != RAD_F32) : (X->dtype != RAD_BF16))
        return CDNA_NO(RAD_E_DTYPE);
    if (W->dtype != RAD_BF16 && W->dtype != RAD_F32) return CDNA_NO(RAD_E_DTYPE);

    const long long n = cdna_geti_or(a, "n", cdna_dim(Y, (int)Y->rank - 1));
    if (n <= 0) return CDNA_NO(RAD_E_SHAPE);
    long long M = 0, mx = 0;
    const long long y_ld = cdna_rows_pitch(Y, n, &M);
    const long long x_ld = cdna_rows_pitch(X, n, &mx);
    if (y_ld < 0 || x_ld < 0) return CDNA_NO(RAD_E_STRIDE);
    if (M <= 0 || mx < M) return CDNA_NO(RAD_E_SHAPE);

    int w_bcast = 0;
    if (cdna_numel(W) == 1) w_bcast = 0;
    else if (cdna_numel(W) == n && cdna_contig(W)) w_bcast = 1;
    else return CDNA_NO(RAD_E_SHAPE);

    const long long tot = M * n;
    const dim3 grid((unsigned)((tot + kNThreads - 1) / kNThreads)), block(kNThreads);
    hipStream_t s = (hipStream_t)(uintptr_t)stream;
    const bool xf = (X->dtype == RAD_F32);
    const bool wf = (W->dtype == RAD_F32);

#define LAUNCH_MW(TX, TW, TY)                                                                     \
    CDNA_KLAUNCH(CDNA_KNAME((mul_weight_kernel<TX, TW, TY>)), grid, block, s,                     \
                 (const TX*)cdna_p(X), (const TW*)cdna_p(W), (TY*)cdna_p(Y),                      \
                 M, n, x_ld, y_ld, w_bcast)
    if (y_f32) {
        if      (xf && wf) LAUNCH_MW(float,    float,    float);
        else if (xf)       LAUNCH_MW(float,    uint16_t, float);
        else if (wf)       LAUNCH_MW(uint16_t, float,    float);
        else               LAUNCH_MW(uint16_t, uint16_t, float);
    } else {
        if (wf) LAUNCH_MW(uint16_t, float,    uint16_t);
        else    LAUNCH_MW(uint16_t, uint16_t, uint16_t);
    }
#undef LAUNCH_MW
    return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
}

extern "C" int cdna_rad_pool_rows(const RadArgs* a, RadStream stream)
{
    const RadTensor* X = cdna_opt(a, 0);
    const RadTensor* Y = cdna_opt(a, 1);
    if (!X || !Y) return CDNA_NO(RAD_E_INVAL);
    if (X->dtype != RAD_BF16 || Y->dtype != RAD_BF16) return CDNA_NO(RAD_E_DTYPE);

    const long long n = cdna_geti_or(a, "n", 0);
    const long long k = cdna_geti_or(a, "k", 0);
    if (n <= 0 || k <= 0) return CDNA_NO(RAD_E_SHAPE);
    long long mx = 0, my = 0;
    const long long x_ld = cdna_rows_pitch(X, n, &mx);
    const long long y_ld = cdna_rows_pitch(Y, n, &my);
    if (x_ld < 0 || y_ld < 0) return CDNA_NO(RAD_E_STRIDE);
    if (mx <= 0 || (mx % k) != 0 || my < mx / k) return CDNA_NO(RAD_E_SHAPE);

    const long long rows = mx / k;
    const float mult = (float)cdna_getf_or(a, "mult", 1.0);
    const long long tot = rows * n;
    const dim3 grid((unsigned)((tot + kNThreads - 1) / kNThreads)), block(kNThreads);
    hipStream_t s = (hipStream_t)(uintptr_t)stream;
    CDNA_KLAUNCH(pool_rows_kernel, grid, block, s,
                 (const uint16_t*)cdna_p(X), (uint16_t*)cdna_p(Y),
                 (int)rows, (int)n, (int)k, mult, x_ld, y_ld);
    return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
}

static int cdna_parse_ints(const char* v, int* out, int max_n)
{
    int n = 0;
    while (v && *v && n < max_n) {
        char* end = nullptr;
        const long x = std::strtol(v, &end, 10);
        if (end == v) break;
        out[n++] = (int)x;
        v = end;
    }
    return n;
}

extern "C" int cdna_rad_qk_norm_rope(const RadArgs* a, RadStream stream)
{
    const RadTensor* qkv = cdna_opt(a, 0);
    const RadTensor* pos = cdna_opt(a, 1);
    const RadTensor* qw  = cdna_opt(a, 2);
    const RadTensor* kw  = cdna_opt(a, 3);
    if (!qkv || qkv->dtype != RAD_BF16) return CDNA_NO(RAD_E_INVAL);

    const RadTensor* w0 = qw ? qw : kw;
    if (w0 && ((w0->dtype != RAD_BF16 && w0->dtype != RAD_F32) ||
               (qw && kw && kw->dtype != qw->dtype)))
        return CDNA_NO(RAD_E_DTYPE);
    if ((qw && !cdna_contig(qw)) || (kw && !cdna_contig(kw))) return CDNA_NO(RAD_E_STRIDE);

    const long long hd  = cdna_geti_or(a, "head_dim", 0);
    const long long nh  = cdna_geti_or(a, "n_head", 0);
    const long long nkv = cdna_geti_or(a, "n_head_kv", 0);
    const long long rot = cdna_geti_or(a, "rotary_dim", hd);
    if (hd <= 0 || nh <= 0 || nkv <= 0 || hd > 1024 || rot < 0 || rot > hd || (rot & 1))
        return CDNA_NO(RAD_E_SHAPE);
    if ((qw && cdna_numel(qw) < hd) || (kw && cdna_numel(kw) < hd))
        return CDNA_NO(RAD_E_SHAPE);
    if (rot > 0 && !pos) return CDNA_NO(RAD_E_INVAL);
    if (pos && pos->dtype != RAD_I32 && pos->dtype != RAD_F32) return CDNA_NO(RAD_E_DTYPE);
    if (pos && (pos->rank == 2 ? pos->stride[1] != 1 : !cdna_contig(pos)))
        return CDNA_NO(RAD_E_STRIDE);
    const int pos_f32 = (pos && pos->dtype == RAD_F32) ? 1 : 0;

    const char* mode = cdna_gets(a, "mode");
    int md = 0;
    if      (mode && !std::strcmp(mode, "gptj"))        md = 1;
    else if (mode && !std::strcmp(mode, "blocks"))      md = 2;
    else if (mode && !std::strcmp(mode, "gptj_blocks")) md = 3;
    else if (mode && !std::strcmp(mode, "imrope"))      md = 4;
    else if (mode && !std::strcmp(mode, "axial"))       md = 5;
    else if (mode && std::strcmp(mode, "neox") != 0)    return CDNA_NO(RAD_E_UNSUPPORTED);

    CdnaQkBlocks blk{};
    long long M = 0, pplane = 0;
    if (rot == 0) {
        M = !pos ? 0 : (pos->rank == 2 ? pos->shape[1] : cdna_numel(pos));
    } else if (md == 5) {
        blk.n = cdna_parse_ints(cdna_gets(a, "sections"), blk.sec, 8);
        if (blk.n <= 0) return CDNA_NO(RAD_E_SHAPE);
        int total = 0;
        for (int c = 0; c < blk.n; ++c) { if (blk.sec[c] <= 0) return CDNA_NO(RAD_E_SHAPE); total += blk.sec[c]; }
        if (2 * total != rot) return CDNA_NO(RAD_E_SHAPE);
        if (pos->rank == 2) {
            if (pos->shape[0] < blk.n) return CDNA_NO(RAD_E_SHAPE);
            M = pos->shape[1];
            pplane = pos->stride[0];
        } else {
            M = cdna_numel(pos);
        }
    } else if (md == 4) {
        blk.n = cdna_parse_ints(cdna_gets(a, "sections"), blk.sec, 8);
        if (blk.n < 3 || pos->rank != 2 || pos->shape[0] < 3) return CDNA_NO(RAD_E_SHAPE);
        int total = 0;
        for (int c = 0; c < blk.n; ++c) { if (blk.sec[c] <= 0) return CDNA_NO(RAD_E_SHAPE); total += blk.sec[c]; }
        if (2 * total != rot) return CDNA_NO(RAD_E_SHAPE);
        M = pos->shape[1];
        pplane = pos->stride[0];
    } else if (md >= 2) {
        blk.n = cdna_parse_ints(cdna_gets(a, "sections"), blk.sec, 8);
        if (blk.n <= 0) return CDNA_NO(RAD_E_SHAPE);
        int total = 0;
        for (int c = 0; c < blk.n; ++c) {
            if (blk.sec[c] <= 0) return CDNA_NO(RAD_E_SHAPE);
            total += blk.sec[c];
            blk.comp[c] = c;
        }
        if (2 * total != rot) return CDNA_NO(RAD_E_SHAPE);
        if (const char* cs = cdna_gets(a, "comps"))
            if (cdna_parse_ints(cs, blk.comp, 8) != blk.n) return CDNA_NO(RAD_E_SHAPE);
        if (pos->rank != 2) return CDNA_NO(RAD_E_SHAPE);
        for (int c = 0; c < blk.n; ++c)
            if (blk.comp[c] < 0 || blk.comp[c] >= pos->shape[0]) return CDNA_NO(RAD_E_SHAPE);
        M = pos->shape[1];
        pplane = pos->stride[0];
    } else {
        if (pos->rank >= 2 && pos->shape[0] != 1 && pos->shape[pos->rank - 1] != 1)
            return CDNA_NO(RAD_E_SHAPE);
        M = cdna_numel(pos);
    }

    const long long width = (nh + 2 * nkv) * hd;
    long long mq = 0;
    const long long ld = cdna_rows_pitch(qkv, width, &mq);
    if (ld < 0) return CDNA_NO(RAD_E_STRIDE);
    if (rot == 0 && !pos) M = mq;
    if (M <= 0 || mq < M) return CDNA_NO(RAD_E_SHAPE);

    hipStream_t s = (hipStream_t)(uintptr_t)stream;
    CDNA_KLAUNCH(qk_norm_rope_any_kernel, dim3((unsigned)M), dim3(kNThreads), s,
                 (uint16_t*)cdna_p(qkv), pos ? cdna_p(pos) : nullptr,
                 qw ? cdna_p(qw) : nullptr, kw ? cdna_p(kw) : nullptr,
                 (int)hd, (int)nh, (int)nkv, (int)rot, (int)cdna_geti_or(a, "v_norm", 0),
                 (float)cdna_getf_or(a, "theta", 10000.0),
                 (float)cdna_getf_or(a, "eps", 1e-6),
                 (float)cdna_getf_or(a, "scale", 1.0),
                 (float)cdna_getf_or(a, "wadd", 0.0),
                 ld, blk, pplane, md, (w0 && w0->dtype == RAD_F32) ? 1 : 0, pos_f32);
    return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
}

static int launch_qkv_norm_rope(const RadArgs* a, RadStream stream, bool store)
{
    const RadTensor* q  = cdna_opt(a, 0);
    const RadTensor* k  = cdna_opt(a, 1);
    const RadTensor* v  = cdna_opt(a, 2);
    const RadTensor* ps = cdna_opt(a, 3);
    const RadTensor* qw = cdna_opt(a, 4);
    const RadTensor* kw = cdna_opt(a, 5);
    if (!q || !k || !v || !ps || !qw || !kw) return CDNA_NO(RAD_E_INVAL);
    if (q->dtype != RAD_BF16 || k->dtype != RAD_BF16 || v->dtype != RAD_BF16)
        return CDNA_NO(RAD_E_DTYPE);
    if (ps->dtype != RAD_I32 || ps->rank != 1 || !cdna_contig(ps))
        return CDNA_NO(RAD_E_SHAPE);
    if (qw->dtype != kw->dtype || (qw->dtype != RAD_BF16 && qw->dtype != RAD_F32))
        return CDNA_NO(RAD_E_DTYPE);

    const long long hd  = cdna_geti_or(a, "head_dim", 0);
    const long long nq  = cdna_geti_or(a, "n_head", 0);
    const long long nkv = cdna_geti_or(a, "n_head_kv", 0);
    const long long rot = cdna_geti_or(a, "rotary_dim", hd);
    const long long vk  = cdna_geti_or(a, "v_from_k", 0);
    const long long vn  = cdna_geti_or(a, "v_norm", 1);
    if (hd != 128 && hd != 256 && hd != 384 && hd != 512) return CDNA_NO(RAD_E_SHAPE);
    if (vk && !vn) return CDNA_NO(RAD_E_INVAL);
    if (nq < 0 || nkv <= 0 || rot < 0 || rot > hd || (rot & 1)) return CDNA_NO(RAD_E_SHAPE);
    if (cdna_numel(qw) != hd || cdna_numel(kw) != hd || !cdna_contig(qw) || !cdna_contig(kw))
        return CDNA_NO(RAD_E_SHAPE);

    const char* mode = cdna_gets(a, "mode");
    if (mode && std::strcmp(mode, "neox") != 0) return CDNA_NO(RAD_E_UNSUPPORTED);
    if (cdna_getf_or(a, "yarn_factor", 0.0) != 0.0) return CDNA_NO(RAD_E_UNSUPPORTED);

    const char* lad = cdna_gets(a, "ladder");
    long long den = rot;
    if (lad && *lad) {
        if (!std::strcmp(lad, "head")) den = hd;
        else if (std::strcmp(lad, "rotary") != 0) return CDNA_NO(RAD_E_UNSUPPORTED);
    }
    const long long nfreq = rot / 2;
    const long long rot_l = (den == hd && rot < hd) ? hd : rot;

    long long M = 0, Mk = 0, Mv = 0;
    const long long q_ld = nq ? cdna_rows_pitch(q, nq * hd, &M) : 0;
    const long long k_ld = cdna_rows_pitch(k, nkv * hd, &Mk);
    const long long v_ld = cdna_rows_pitch(v, nkv * hd, &Mv);
    if (q_ld < 0 || k_ld < 0 || v_ld < 0) return CDNA_NO(RAD_E_STRIDE);
    if (!nq) M = Mk;
    const long long Mp = cdna_numel(ps);
    if (Mp <= 0 || M < Mp || Mk != M || Mv != M) return CDNA_NO(RAD_E_SHAPE);

    const uint32_t pq = nq ? (uint32_t)(hd < 256 ? hd : 256) : (uint32_t)hd;
    const uint32_t pk = (uint32_t)(hd < 256 ? hd : 256);
    const uint32_t pv = (uint32_t)(hd < 256 ? hd : 256);
    const float eps   = (float)cdna_getf_or(a, "eps", 1e-6);
    const float wadd  = (float)cdna_getf_or(a, "wadd", 0.0);
    const float theta = (float)cdna_getf_or(a, "theta", 10000.0);
    const float rsc   = (float)cdna_getf_or(a, "scale", 1.0);
    const uint32_t heads = (uint32_t)(nq + nkv + ((vk || (!vn && !store)) ? 0 : nkv));
    const dim3 grid((uint32_t)M, heads);

    int kvw = 0; /* 0 none, 1 i8, 2 bf16 */
    const RadTensor* sm = nullptr;
    const RadTensor* kv = nullptr;
    long long bs = 0, nblk = 0, nslot = 0;
    if (store) {
        sm = cdna_opt(a, 6);
        kv = cdna_opt(a, 7);
        if (!sm || !kv) return CDNA_NO(RAD_E_INVAL);
        if (sm->dtype != RAD_I32 || !cdna_contig(sm) || !cdna_contig(kv))
            return CDNA_NO(RAD_E_STRIDE);
        if      (kv->dtype == RAD_I8)   kvw = 1;
        else if (kv->dtype == RAD_BF16) kvw = 2;
        else return CDNA_NO(RAD_E_DTYPE);
        bs = cdna_geti_or(a, "block_size", 0);
        if (bs <= 0 || kv->rank != 4 || kv->shape[1] != nkv || kv->shape[2] != bs ||
            kv->shape[3] != (kvw == 1 ? 2 * hd + 4 : 2 * hd))
            return CDNA_NO(RAD_E_SHAPE);
        nblk  = kv->shape[0];
        nslot = cdna_numel(sm);
        if (nslot <= 0 || nslot > M) return CDNA_NO(RAD_E_SHAPE);
    }

    hipStream_t s = (hipStream_t)(uintptr_t)stream;

#define LAUNCH_QNR_K(HD, WF, VK, KV)                                                              \
    CDNA_KLAUNCH(CDNA_KNAME((qkv_norm_rope_kernel<HD, WF, VK, KV>)), grid, dim3(HD), s,           \
                 (uint16_t*)cdna_p(q), (uint16_t*)cdna_p(k), (uint16_t*)cdna_p(v),                \
                 (const int32_t*)cdna_p(ps), cdna_p(qw), cdna_p(kw),                              \
                 (uint32_t)nq, (uint32_t)nkv, pq, pk, pv,                                         \
                 (uint32_t)q_ld, (uint32_t)k_ld, (uint32_t)v_ld, eps, wadd,                       \
                 (uint32_t)rot_l, (uint32_t)nfreq, (int)den, theta, rsc,                          \
                 (uint32_t)Mp, (uint32_t)M,                                                       \
                 sm ? (const int32_t*)cdna_p(sm) : nullptr, kv ? cdna_p(kv) : nullptr,            \
                 (uint32_t)nslot, (uint32_t)bs, (uint32_t)nblk, (uint32_t)(vn ? 1 : 0))
#define LAUNCH_QNR_KV(HD, WF, VK)                                                                 \
    do { if (kvw == 1) LAUNCH_QNR_K(HD, WF, VK, 1);                                               \
         else if (kvw == 2) LAUNCH_QNR_K(HD, WF, VK, 2);                                          \
         else LAUNCH_QNR_K(HD, WF, VK, 0); } while (0)
#define LAUNCH_QNR(HD)                                                                            \
    do { if (qw->dtype == RAD_F32) { if (vk) LAUNCH_QNR_KV(HD, true,  true); else LAUNCH_QNR_KV(HD, true,  false); } \
         else                      { if (vk) LAUNCH_QNR_KV(HD, false, true); else LAUNCH_QNR_KV(HD, false, false); } } while (0)
    if      (hd == 128) LAUNCH_QNR(128);
    else if (hd == 256) LAUNCH_QNR(256);
    else if (hd == 384) LAUNCH_QNR(384);
    else                LAUNCH_QNR(512);
#undef LAUNCH_QNR
#undef LAUNCH_QNR_KV
#undef LAUNCH_QNR_K
    return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
}

extern "C" int cdna_rad_qkv_norm_rope(const RadArgs* a, RadStream stream)
{
    return launch_qkv_norm_rope(a, stream, false);
}

extern "C" int cdna_rad_qkv_norm_rope_kv_store(const RadArgs* a, RadStream stream)
{
    return launch_qkv_norm_rope(a, stream, true);
}
