/* v20_model_bf16.hip -- core non-GEMM ops, KV store, and RoPE for Vega 20 (MI60, gfx906, wave64).
 *
 * Implements every libv20 entry point declared for this unit in v20_plugin.h:
 *   v20_rad_embed_lookup, v20_rad_rmsnorm, v20_rad_rmsnorm_p, v20_rad_gelu_mul, v20_rad_add,
 *   v20_rad_scale, v20_rad_cast, v20_rad_logit_softcap, v20_rad_gather_rows_u8,
 *   v20_rad_scatter_rows_u8, v20_rad_gather_rows_bf16, v20_rad_rope, v20_rad_kv_store.
 *
 * Numeric contract:
 *   - Compiled with -ffp-contract=off; f32 accumulation, IEEE RTNE bf16/f16 rounding (v20_codecs.h).
 *   - Accurate expf/tanhf/sincosf and FP64 pow for RoPE frequency ladders (matching libref).
 *   - Strictly wave64 (kWave == 64); no RDNA-only DPP ROW_XMASK, permlanex16, or WMMA.
 *   - KV cache layouts match libr4d and libref byte-for-byte for both bf16 and i8 caches so
 *     gfx1201 R9700 prefill KVParcels import directly into gfx906 MI60 decode.
 */
#include "v20_plugin.h"
#include "v20_args.h"
#include "v20_common.h"
#include "rad_yarn.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <type_traits>

namespace {

constexpr uint32_t kThreads = 256;          /* four wave64s */
constexpr uint32_t kWaves   = kThreads / kWave;

/* ================================================================== address-space helpers */
typedef uint32_t __attribute__((address_space(1))) *v20_gu32;
typedef float    __attribute__((address_space(1))) *v20_gf32;
typedef int32_t  __attribute__((address_space(1))) *v20_gi32;
typedef int64_t  __attribute__((address_space(1))) *v20_gi64;

__device__ __forceinline__ uint16_t ldg_u16_at(const uint16_t* p, size_t i) {
    return (uint16_t)ldg_u16(p + i);
}
__device__ __forceinline__ int32_t ldg_i32(const int32_t* p) {
    return *(const __attribute__((address_space(1))) int32_t*)p;
}
__device__ __forceinline__ int64_t ldg_i64(const int64_t* p) {
    return *(const __attribute__((address_space(1))) int64_t*)p;
}
__device__ __forceinline__ void stg_u32(void* p, uint32_t v) { *(v20_gu32)p = v; }
__device__ __forceinline__ void stg_f32(float* p, float v) { *(v20_gf32)p = v; }
__device__ __forceinline__ void stg_i32(int32_t* p, int32_t v) { *(v20_gi32)p = v; }
__device__ __forceinline__ void stg_i64(int64_t* p, int64_t v) { *(v20_gi64)p = v; }

/* ================================================================== host helpers */
static inline int dt_bf16(const RadTensor* t) { return v20_is_bf16(t) ? RAD_OK : RAD_E_DTYPE; }
static inline int dt_i32(const RadTensor* t) {
    return (t && (t->dtype == RAD_I32 || t->dtype == RAD_U32)) ? RAD_OK : RAD_E_DTYPE;
}
static inline int dt_u8(const RadTensor* t) {
    return (t && (t->dtype == RAD_U8 || t->dtype == RAD_I8)) ? RAD_OK : RAD_E_DTYPE;
}

#define V20_NEED(x) do { const int _s = (x); if (_s != RAD_OK) return V20_NO(_s); } while (0)

static inline int row_count_ok(long long M) { return M > 0 && M <= 0x7fffffffLL; }

static inline long long default_row_width(const RadTensor* t) {
    if (!t || t->rank < 1) return 0;
    if (t->rank == 1) return t->shape[0];
    if (v20_row_pitch(t) >= 0) {
        long long trail = 1;
        for (uint32_t i = 1; i < t->rank; ++i) trail *= t->shape[i];
        return trail;
    }
    return t->shape[t->rank - 1];
}

static inline uint32_t row_grid_y(uint32_t n, uint32_t elems_per_block, uint32_t max_y = 64u) {
    uint32_t b = (n + elems_per_block - 1u) / elems_per_block;
    if (b < 1u) b = 1u;
    if (b > max_y) b = max_y;
    return b;
}

/* ================================================================== generic dtype codecs (cast) */
__device__ __forceinline__ float sat_round(float v, float lo, float hi) {
    if (v != v) return 0.0f;
    const float r = rintf(v);
    return r < lo ? lo : (r > hi ? hi : r);
}

__host__ __device__ __forceinline__ int dt_elem_bytes(uint32_t dt) {
    switch (dt) {
        case RAD_BF16: case RAD_F16:  return 2;
        case RAD_F32:  case RAD_I32: case RAD_U32: return 4;
        case RAD_I64:  return 8;
        case RAD_U8:   case RAD_I8:   return 1;
        default:       return 0;
    }
}

__host__ __device__ __forceinline__ bool is_int_dt(uint32_t dt) {
    return dt == RAD_I32 || dt == RAD_U32 || dt == RAD_I64 || dt == RAD_I8 || dt == RAD_U8;
}

__device__ __forceinline__ float ld_any_f32(uint32_t dt, const void* p, size_t i) {
    switch (dt) {
        case RAD_BF16: return bf16_to_f32(ldg_u16_at((const uint16_t*)p, i));
        case RAD_F16:  return f16_to_f32(ldg_u16_at((const uint16_t*)p, i));
        case RAD_F32:  return ldg_f32((const float*)p + i);
        case RAD_I32:  return (float)ldg_i32((const int32_t*)p + i);
        case RAD_U32:  return (float)(uint32_t)ldg_i32((const int32_t*)p + i);
        case RAD_I64:  return (float)ldg_i64((const int64_t*)p + i);
        case RAD_I8:   return (float)((const int8_t*)p)[i];
        case RAD_U8:   return (float)((const uint8_t*)p)[i];
        default:       return 0.0f;
    }
}

__device__ __forceinline__ void st_any_f32(uint32_t dt, void* p, size_t i, float v) {
    switch (dt) {
        case RAD_BF16: ((uint16_t*)p)[i] = f32_to_bf16(v); break;
        case RAD_F16:  ((uint16_t*)p)[i] = f32_to_f16(v); break;
        case RAD_F32:  stg_f32((float*)p + i, v); break;
        case RAD_I8:   ((int8_t*)p)[i] = (int8_t)sat_round(v, -128.0f, 127.0f); break;
        case RAD_U8:   ((uint8_t*)p)[i] = (uint8_t)sat_round(v, 0.0f, 255.0f); break;
        case RAD_I32: {
            const float r = sat_round(v, -0x1p31f, 0x1p31f);
            stg_i32((int32_t*)p + i, r >= 0x1p31f ? INT32_MAX : (int32_t)r);
            break;
        }
        case RAD_U32: {
            const float r = sat_round(v, 0.0f, 0x1p32f);
            stg_u32((uint32_t*)p + i, r >= 0x1p32f ? UINT32_MAX : (uint32_t)r);
            break;
        }
        case RAD_I64: {
            const float r = sat_round(v, -0x1p63f, 0x1p63f);
            stg_i64((int64_t*)p + i, r >= 0x1p63f ? INT64_MAX : (int64_t)r);
            break;
        }
        default: break;
    }
}

__device__ __forceinline__ int64_t ld_any_int(uint32_t dt, const void* p, size_t i) {
    switch (dt) {
        case RAD_I32: return (int64_t)ldg_i32((const int32_t*)p + i);
        case RAD_U32: return (int64_t)(uint32_t)ldg_i32((const int32_t*)p + i);
        case RAD_I64: return ldg_i64((const int64_t*)p + i);
        case RAD_I8:  return (int64_t)((const int8_t*)p)[i];
        case RAD_U8:  return (int64_t)((const uint8_t*)p)[i];
        default:      return 0;
    }
}

__device__ __forceinline__ void st_any_int(uint32_t dt, void* p, size_t i, int64_t v) {
    switch (dt) {
        case RAD_I32: stg_i32((int32_t*)p + i, (int32_t)v); break;
        case RAD_U32: stg_u32((uint32_t*)p + i, (uint32_t)v); break;
        case RAD_I64: stg_i64((int64_t*)p + i, v); break;
        case RAD_I8:  ((int8_t*)p)[i] = (int8_t)v; break;
        case RAD_U8:  ((uint8_t*)p)[i] = (uint8_t)v; break;
        default:      break;
    }
}

/* ================================================================== embed_lookup */
template <int PAIR>
__global__ __launch_bounds__(kThreads) void embed_lookup_bf16_kernel(
    const int32_t* __restrict__ tok, const uint16_t* __restrict__ wte, uint16_t* __restrict__ x,
    uint32_t n_embd, int32_t n_vocab, int32_t vocab_off, float mult, uint32_t x_ld,
    int64_t w_ld) {
    const uint32_t m = blockIdx.x;
    const int32_t id = ldg_i32(tok + m) - vocab_off;
    uint16_t* __restrict__ dst = x + (size_t)m * x_ld;

    if (id < 0 || id >= n_vocab) {
        if constexpr (PAIR) {
            const uint32_t n2 = n_embd >> 1;
            uint32_t* __restrict__ d2 = (uint32_t*)dst;
            for (uint32_t i = blockIdx.y * kThreads + threadIdx.x; i < n2; i += gridDim.y * kThreads)
                stg_u32(d2 + i, 0u);
        } else {
            for (uint32_t i = blockIdx.y * kThreads + threadIdx.x; i < n_embd; i += gridDim.y * kThreads)
                dst[i] = 0u;
        }
        return;
    }

    const uint16_t* __restrict__ src = wte + (int64_t)id * w_ld;
    if (mult == 1.0f) {
        if constexpr (PAIR) {
            const uint32_t n2 = n_embd >> 1;
            const uint32_t* __restrict__ s2 = (const uint32_t*)src;
            uint32_t* __restrict__ d2 = (uint32_t*)dst;
            for (uint32_t i = blockIdx.y * kThreads + threadIdx.x; i < n2; i += gridDim.y * kThreads)
                stg_u32(d2 + i, ldg_u32(s2 + i));
        } else {
            for (uint32_t i = blockIdx.y * kThreads + threadIdx.x; i < n_embd; i += gridDim.y * kThreads)
                dst[i] = ldg_u16_at(src, i);
        }
        return;
    }

    if constexpr (PAIR) {
        const uint32_t n2 = n_embd >> 1;
        const uint32_t* __restrict__ s2 = (const uint32_t*)src;
        uint32_t* __restrict__ d2 = (uint32_t*)dst;
        for (uint32_t i = blockIdx.y * kThreads + threadIdx.x; i < n2; i += gridDim.y * kThreads) {
            const uint32_t w = ldg_u32(s2 + i);
            stg_u32(d2 + i, bf16x2_rne(bf16w_lo(w) * mult, bf16w_hi(w) * mult));
        }
    } else {
        for (uint32_t i = blockIdx.y * kThreads + threadIdx.x; i < n_embd; i += gridDim.y * kThreads)
            dst[i] = f32_to_bf16(bf16_to_f32(ldg_u16_at(src, i)) * mult);
    }
}

/* ================================================================== rmsnorm & rmsnorm_p
 * Two widths:
 *   1. Short rows (n <= 512: QK-norm heads 64..512, Gemma4 global V norm): 1 wave64 per row,
 *      4 rows per 256-thread block. Zero LDS, zero __syncthreads(), single global read of x
 *      (holds up to 8 floats/lane in registers).
 *   2. Wide rows (n > 512: hidden state 2048..5376): 1 block of 256 threads (4 wave64s) per row,
 *      block_sum<256> over LDS, two passes over x.
 */
enum : int { RMS_W_NONE = 0, RMS_W_BF16 = 1, RMS_W_F32 = 2 };

template <int WDT, int XF32, int YF32>
__global__ __launch_bounds__(kThreads) void rmsnorm_wave_kernel(
    const void* __restrict__ x, const void* __restrict__ w, void* __restrict__ y,
    uint32_t M, uint32_t n, float eps, float wadd, float mult, uint32_t x_ld, uint32_t y_ld) {
    const uint32_t lane = threadIdx.x & (kWave - 1);
    const uint32_t wave = threadIdx.x / kWave;
    const uint32_t m = blockIdx.x * kWaves + wave;
    if (m >= M) return;

    const uint16_t* __restrict__ x16 = (const uint16_t*)x + (size_t)m * x_ld;
    const float*    __restrict__ x32 = (const float*)x + (size_t)m * x_ld;
    uint16_t*       __restrict__ y16 = (uint16_t*)y + (size_t)m * y_ld;
    float*          __restrict__ y32 = (float*)y + (size_t)m * y_ld;

    constexpr uint32_t kMaxChunks = 8; /* 8 * 64 = 512 */
    float xv[kMaxChunks];
    float ss = 0.0f;
#pragma unroll
    for (uint32_t c = 0; c < kMaxChunks; ++c) {
        const uint32_t i = lane + c * kWave;
        if (i < n) {
            const float v = XF32 ? ldg_f32(x32 + i) : bf16_to_f32(ldg_u16_at(x16, i));
            xv[c] = v;
            ss += v * v;
        }
    }
    ss = wave_sum(ss);
    const float s = 1.0f / sqrtf(ss / (float)n + eps);

    const uint16_t* __restrict__ w16 = (const uint16_t*)w;
    const float*    __restrict__ w32 = (const float*)w;
#pragma unroll
    for (uint32_t c = 0; c < kMaxChunks; ++c) {
        const uint32_t i = lane + c * kWave;
        if (i < n) {
            const float g = (WDT == RMS_W_NONE) ? 1.0f
                          : ((WDT == RMS_W_F32 ? ldg_f32(w32 + i)
                                               : bf16_to_f32(ldg_u16_at(w16, i))) + wadd);
            const float out = xv[c] * s * g * mult;
            if constexpr (YF32) stg_f32(y32 + i, out);
            else                y16[i] = f32_to_bf16(out);
        }
    }
}

template <int WDT, int XF32, int YF32>
__global__ __launch_bounds__(kThreads) void rmsnorm_block_kernel(
    const void* __restrict__ x, const void* __restrict__ w, void* __restrict__ y,
    uint32_t n, float eps, float wadd, float mult, uint32_t x_ld, uint32_t y_ld, int pair) {
    __shared__ float lds[kWaves];
    const uint32_t m = blockIdx.x;
    const uint16_t* __restrict__ x16 = (const uint16_t*)x + (size_t)m * x_ld;
    const float*    __restrict__ x32 = (const float*)x + (size_t)m * x_ld;
    uint16_t*       __restrict__ y16 = (uint16_t*)y + (size_t)m * y_ld;
    float*          __restrict__ y32 = (float*)y + (size_t)m * y_ld;

    auto ld_x = [&](uint32_t i) -> float {
        return XF32 ? ldg_f32(x32 + i) : bf16_to_f32(ldg_u16_at(x16, i));
    };

    float ss = 0.0f;
    for (uint32_t i = threadIdx.x; i < n; i += kThreads) {
        const float v = ld_x(i);
        ss += v * v;
    }
    ss = block_sum<kThreads>(ss, lds);
    const float s = 1.0f / sqrtf(ss / (float)n + eps);

    const uint16_t* __restrict__ w16 = (const uint16_t*)w;
    const float*    __restrict__ w32 = (const float*)w;
    auto eval = [&](uint32_t i) -> float {
        const float g = (WDT == RMS_W_NONE) ? 1.0f
                      : ((WDT == RMS_W_F32 ? ldg_f32(w32 + i)
                                           : bf16_to_f32(ldg_u16_at(w16, i))) + wadd);
        return ld_x(i) * s * g * mult;
    };

    if constexpr (!YF32) {
        if (pair) {
            for (uint32_t i = 2u * threadIdx.x; i < n; i += 2u * kThreads)
                stg_u32(y16 + i, bf16x2_rne(eval(i), eval(i + 1)));
            return;
        }
    }
    for (uint32_t i = threadIdx.x; i < n; i += kThreads) {
        const float out = eval(i);
        if constexpr (YF32) stg_f32(y32 + i, out);
        else                y16[i] = f32_to_bf16(out);
    }
}

static int launch_rmsnorm(const void* x, const void* w, void* y, int M, int n, float eps,
                          float wadd, float mult, int x_ld, int y_ld, int wdt, int xf32, int yf32,
                          hipStream_t stream) {
    const int pair = (!yf32 && ((n & 1) == 0) && ((x_ld & 1) == 0) && ((y_ld & 1) == 0) &&
                      (((uintptr_t)y & 3) == 0)) ? 1 : 0;
#define V20_RMS_LAUNCH(W, XF, YF)                                                               \
    do {                                                                                        \
        if (n <= 512) {                                                                         \
            const dim3 grid(((uint32_t)M + kWaves - 1u) / kWaves);                              \
            hipLaunchKernelGGL((rmsnorm_wave_kernel<W, XF, YF>), grid, dim3(kThreads), 0,       \
                               stream, x, w, y, (uint32_t)M, (uint32_t)n, eps, wadd, mult,      \
                               (uint32_t)x_ld, (uint32_t)y_ld);                                 \
        } else {                                                                                \
            hipLaunchKernelGGL((rmsnorm_block_kernel<W, XF, YF>), dim3((uint32_t)M),            \
                               dim3(kThreads), 0, stream, x, w, y, (uint32_t)n, eps, wadd,      \
                               mult, (uint32_t)x_ld, (uint32_t)y_ld, pair);                     \
        }                                                                                       \
    } while (0)
#define V20_RMS_W(XF, YF)                                                                       \
    do {                                                                                        \
        if (wdt == RMS_W_F32)       V20_RMS_LAUNCH(RMS_W_F32, XF, YF);                          \
        else if (wdt == RMS_W_BF16) V20_RMS_LAUNCH(RMS_W_BF16, XF, YF);                         \
        else                        V20_RMS_LAUNCH(RMS_W_NONE, XF, YF);                         \
    } while (0)
    if (xf32 && yf32)      V20_RMS_W(1, 1);
    else if (xf32)         V20_RMS_W(1, 0);
    else                   V20_RMS_W(0, 0);
#undef V20_RMS_W
#undef V20_RMS_LAUNCH
    return hipGetLastError() == hipSuccess ? RAD_OK : V20_NO(RAD_E_DEVICE);
}

/* ================================================================== gelu_mul */
__device__ __forceinline__ float gelu_tanh_f32(float x) {
    const float k0 = 0.7978845608028654f;
    const float k1 = 0.044715f;
    return 0.5f * x * (1.0f + tanhf(k0 * (x + k1 * x * x * x)));
}

template <int PAIR>
__global__ __launch_bounds__(kThreads) void gelu_mul_bf16_kernel(
    const uint16_t* __restrict__ gu, uint16_t* __restrict__ y, uint32_t n, uint32_t gu_ld,
    uint32_t y_ld) {
    const uint32_t m = blockIdx.x;
    const uint16_t* __restrict__ gr = gu + (size_t)m * gu_ld;
    uint16_t* __restrict__ yr = y + (size_t)m * y_ld;

    if constexpr (PAIR) {
        const uint32_t n2 = n >> 1;
        const uint32_t* __restrict__ g2 = (const uint32_t*)gr;
        const uint32_t* __restrict__ u2 = (const uint32_t*)(gr + n);
        uint32_t* __restrict__ y2 = (uint32_t*)yr;
        for (uint32_t i = blockIdx.y * kThreads + threadIdx.x; i < n2; i += gridDim.y * kThreads) {
            const uint32_t gw = ldg_u32(g2 + i);
            const uint32_t uw = ldg_u32(u2 + i);
            const float lo = gelu_tanh_f32(bf16w_lo(gw)) * bf16w_lo(uw);
            const float hi = gelu_tanh_f32(bf16w_hi(gw)) * bf16w_hi(uw);
            stg_u32(y2 + i, bf16x2_rne(lo, hi));
        }
    } else {
        for (uint32_t i = blockIdx.y * kThreads + threadIdx.x; i < n; i += gridDim.y * kThreads) {
            const float g = bf16_to_f32(ldg_u16_at(gr, i));
            const float u = bf16_to_f32(ldg_u16_at(gr, n + i));
            yr[i] = f32_to_bf16(gelu_tanh_f32(g) * u);
        }
    }
}

/* ================================================================== silu_mul */
__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

template <int PAIR>
__global__ __launch_bounds__(kThreads) void silu_mul_bf16_kernel(
    const uint16_t* __restrict__ gu, uint16_t* __restrict__ y, uint32_t n, uint32_t gu_ld,
    uint32_t y_ld) {
    const uint32_t m = blockIdx.x;
    const uint16_t* __restrict__ gr = gu + (size_t)m * gu_ld;
    uint16_t* __restrict__ yr = y + (size_t)m * y_ld;

    if constexpr (PAIR) {
        const uint32_t n2 = n >> 1;
        const uint32_t* __restrict__ g2 = (const uint32_t*)gr;
        const uint32_t* __restrict__ u2 = (const uint32_t*)(gr + n);
        uint32_t* __restrict__ y2 = (uint32_t*)yr;
        for (uint32_t i = blockIdx.y * kThreads + threadIdx.x; i < n2; i += gridDim.y * kThreads) {
            const uint32_t gw = ldg_u32(g2 + i);
            const uint32_t uw = ldg_u32(u2 + i);
            const float lo = silu_f32(bf16w_lo(gw)) * bf16w_lo(uw);
            const float hi = silu_f32(bf16w_hi(gw)) * bf16w_hi(uw);
            stg_u32(y2 + i, bf16x2_rne(lo, hi));
        }
    } else {
        for (uint32_t i = blockIdx.y * kThreads + threadIdx.x; i < n; i += gridDim.y * kThreads) {
            const float g = bf16_to_f32(ldg_u16_at(gr, i));
            const float u = bf16_to_f32(ldg_u16_at(gr, n + i));
            yr[i] = f32_to_bf16(silu_f32(g) * u);
        }
    }
}

/* ================================================================== add */
template <int PAIR>
__global__ __launch_bounds__(kThreads) void add_bf16_kernel(
    const uint16_t* __restrict__ a, const uint16_t* __restrict__ b, uint16_t* __restrict__ y,
    uint32_t n, uint32_t a_ld, uint32_t b_ld, uint32_t y_ld, float div) {
    const uint32_t m = blockIdx.x;
    const uint16_t* __restrict__ ar = a + (size_t)m * a_ld;
    const uint16_t* __restrict__ br = b + (size_t)m * b_ld;
    uint16_t* __restrict__ yr = y + (size_t)m * y_ld;

    auto eval = [div](float u, float v) -> float {
        float r = u + v;
        if (div != 1.0f) r = bf16_to_f32(f32_to_bf16(r)) / div;
        return r;
    };

    if constexpr (PAIR) {
        const uint32_t n2 = n >> 1;
        const uint32_t* __restrict__ a2 = (const uint32_t*)ar;
        const uint32_t* __restrict__ b2 = (const uint32_t*)br;
        uint32_t* __restrict__ y2 = (uint32_t*)yr;
        for (uint32_t i = blockIdx.y * kThreads + threadIdx.x; i < n2; i += gridDim.y * kThreads) {
            const uint32_t aw = ldg_u32(a2 + i);
            const uint32_t bw = ldg_u32(b2 + i);
            stg_u32(y2 + i, bf16x2_rne(eval(bf16w_lo(aw), bf16w_lo(bw)),
                                       eval(bf16w_hi(aw), bf16w_hi(bw))));
        }
    } else {
        for (uint32_t i = blockIdx.y * kThreads + threadIdx.x; i < n; i += gridDim.y * kThreads) {
            const float u = bf16_to_f32(ldg_u16_at(ar, i));
            const float v = bf16_to_f32(ldg_u16_at(br, i));
            yr[i] = f32_to_bf16(eval(u, v));
        }
    }
}

__global__ __launch_bounds__(kThreads) void add_f32_kernel(
    const float* __restrict__ a, const float* __restrict__ b, float* y,
    uint32_t n, uint32_t a_ld, uint32_t b_ld, uint32_t y_ld, float div) {
    const uint32_t m = blockIdx.x;
    const float* __restrict__ ar = a + (size_t)m * a_ld;
    const float* __restrict__ br = b + (size_t)m * b_ld;
    float* yr = y + (size_t)m * y_ld;
    for (uint32_t i = blockIdx.y * kThreads + threadIdx.x; i < n; i += gridDim.y * kThreads) {
        float r = ldg_f32(ar + i) + ldg_f32(br + i);
        if (div != 1.0f) r = r / div;
        stg_f32(yr + i, r);
    }
}

__global__ __launch_bounds__(kThreads) void add_i32_kernel(
    const int32_t* __restrict__ a, const int32_t* __restrict__ b, int32_t* y,
    uint32_t n, uint32_t a_ld, uint32_t b_ld, uint32_t y_ld, float div) {
    const uint32_t m = blockIdx.x;
    const int32_t* __restrict__ ar = a + (size_t)m * a_ld;
    const int32_t* __restrict__ br = b + (size_t)m * b_ld;
    int32_t* yr = y + (size_t)m * y_ld;
    for (uint32_t i = blockIdx.y * kThreads + threadIdx.x; i < n; i += gridDim.y * kThreads) {
        float r = (float)ldg_i32(ar + i) + (float)ldg_i32(br + i);
        if (div != 1.0f) r = sat_round(r, -0x1p31f, 0x1p31f) / div;
        const float q = sat_round(r, -0x1p31f, 0x1p31f);
        stg_i32(yr + i, q >= 0x1p31f ? INT32_MAX : (int32_t)q);
    }
}

/* ================================================================== scale */
template <int PAIR, int F32>
__global__ __launch_bounds__(kThreads) void scale_kernel(
    const void* __restrict__ x, const void* __restrict__ sp, void* __restrict__ y,
    uint32_t n, int s_f32, uint32_t x_ld, uint32_t y_ld) {
    const uint32_t m = blockIdx.x;
    const float sv = s_f32 ? ldg_f32((const float*)sp)
                           : bf16_to_f32((uint16_t)ldg_u16((const uint16_t*)sp));
    if constexpr (F32) {
        const float* __restrict__ xr = (const float*)x + (size_t)m * x_ld;
        float* __restrict__ yr = (float*)y + (size_t)m * y_ld;
        for (uint32_t i = blockIdx.y * kThreads + threadIdx.x; i < n; i += gridDim.y * kThreads)
            stg_f32(yr + i, ldg_f32(xr + i) * sv);
    } else if constexpr (PAIR) {
        const uint32_t n2 = n >> 1;
        const uint32_t* __restrict__ x2 = (const uint32_t*)((const uint16_t*)x + (size_t)m * x_ld);
        uint32_t* __restrict__ y2 = (uint32_t*)((uint16_t*)y + (size_t)m * y_ld);
        for (uint32_t i = blockIdx.y * kThreads + threadIdx.x; i < n2; i += gridDim.y * kThreads) {
            const uint32_t xw = ldg_u32(x2 + i);
            stg_u32(y2 + i, bf16x2_rne(bf16w_lo(xw) * sv, bf16w_hi(xw) * sv));
        }
    } else {
        const uint16_t* __restrict__ xr = (const uint16_t*)x + (size_t)m * x_ld;
        uint16_t* __restrict__ yr = (uint16_t*)y + (size_t)m * y_ld;
        for (uint32_t i = blockIdx.y * kThreads + threadIdx.x; i < n; i += gridDim.y * kThreads)
            yr[i] = f32_to_bf16(bf16_to_f32(ldg_u16_at(xr, i)) * sv);
    }
}

/* ================================================================== cast */
template <int VEC>
__global__ __launch_bounds__(kThreads) void copy_rows_2d_kernel(
    const uint8_t* __restrict__ x, uint8_t* __restrict__ y,
    uint32_t nb, uint32_t x_ld_b, uint32_t y_ld_b) {
    const uint32_t m = blockIdx.x;
    const uint8_t* __restrict__ xr = x + (size_t)m * x_ld_b;
    uint8_t* __restrict__ yr = y + (size_t)m * y_ld_b;
    if constexpr (VEC == 16) {
        const uint32_t n16 = nb >> 4;
        const v20_u32x4* __restrict__ s = (const v20_u32x4*)xr;
        v20_u32x4* __restrict__ d = (v20_u32x4*)yr;
        for (uint32_t i = blockIdx.y * kThreads + threadIdx.x; i < n16; i += gridDim.y * kThreads)
            d[i] = s[i];
    } else if constexpr (VEC == 4) {
        const uint32_t n4 = nb >> 2;
        const uint32_t* __restrict__ s = (const uint32_t*)xr;
        uint32_t* __restrict__ d = (uint32_t*)yr;
        for (uint32_t i = blockIdx.y * kThreads + threadIdx.x; i < n4; i += gridDim.y * kThreads)
            stg_u32(d + i, ldg_u32(s + i));
    } else if constexpr (VEC == 2) {
        const uint32_t n2 = nb >> 1;
        const uint16_t* __restrict__ s = (const uint16_t*)xr;
        uint16_t* __restrict__ d = (uint16_t*)yr;
        for (uint32_t i = blockIdx.y * kThreads + threadIdx.x; i < n2; i += gridDim.y * kThreads)
            d[i] = ldg_u16_at(s, i);
    } else {
        for (uint32_t i = blockIdx.y * kThreads + threadIdx.x; i < nb; i += gridDim.y * kThreads)
            yr[i] = xr[i];
    }
}

__global__ __launch_bounds__(kThreads) void cast_generic_kernel(
    const void* __restrict__ x, void* __restrict__ y, uint32_t n, uint32_t x_ld, uint32_t y_ld,
    uint32_t from_dt, uint32_t to_dt, int intp) {
    const uint32_t m = blockIdx.x;
    const char* __restrict__ xr = (const char*)x + (size_t)m * x_ld * (size_t)dt_elem_bytes(from_dt);
    char* __restrict__ yr = (char*)y + (size_t)m * y_ld * (size_t)dt_elem_bytes(to_dt);
    for (uint32_t i = blockIdx.y * kThreads + threadIdx.x; i < n; i += gridDim.y * kThreads) {
        if (intp) st_any_int(to_dt, yr, i, ld_any_int(from_dt, xr, i));
        else      st_any_f32(to_dt, yr, i, ld_any_f32(from_dt, xr, i));
    }
}

/* ================================================================== logit_softcap */
__global__ __launch_bounds__(kThreads) void logit_softcap_f32_kernel(
    const float* __restrict__ x, float* __restrict__ y,
    uint32_t n, float cap, uint32_t x_ld, uint32_t y_ld) {
    const uint32_t m = blockIdx.x;
    const float* __restrict__ xr = x + (size_t)m * x_ld;
    float* __restrict__ yr = y + (size_t)m * y_ld;
    for (uint32_t i = blockIdx.y * kThreads + threadIdx.x; i < n; i += gridDim.y * kThreads)
        stg_f32(yr + i, cap * tanhf(ldg_f32(xr + i) / cap));
}

__global__ __launch_bounds__(kThreads) void logit_softcap_bf16_kernel(
    const uint16_t* __restrict__ x, uint16_t* __restrict__ y,
    uint32_t n, float cap, uint32_t x_ld, uint32_t y_ld) {
    const uint32_t m = blockIdx.x;
    const uint16_t* __restrict__ xr = x + (size_t)m * x_ld;
    uint16_t* __restrict__ yr = y + (size_t)m * y_ld;
    for (uint32_t i = blockIdx.y * kThreads + threadIdx.x; i < n; i += gridDim.y * kThreads)
        yr[i] = f32_to_bf16(cap * tanhf(bf16_to_f32(ldg_u16_at(xr, i)) / cap));
}

/* ================================================================== gather_rows & scatter_rows */
template <int VEC>
__global__ __launch_bounds__(kThreads) void gather_rows_bytes_kernel(
    const uint8_t* __restrict__ x, const int32_t* __restrict__ idx, uint8_t* __restrict__ y,
    uint32_t nb, int64_t src_rows, uint32_t x_ld_b, uint32_t y_ld_b) {
    const uint32_t m = blockIdx.x;
    const int32_t r = ldg_i32(idx + m);
    uint8_t* __restrict__ dst = y + (size_t)m * y_ld_b;

    if (r < 0 || (int64_t)r >= src_rows) {
        if constexpr (VEC == 16) {
            const uint32_t n16 = nb >> 4;
            const v20_u32x4 z = { 0u, 0u, 0u, 0u };
            v20_u32x4* __restrict__ d = (v20_u32x4*)dst;
            for (uint32_t i = threadIdx.x; i < n16; i += kThreads) d[i] = z;
        } else if constexpr (VEC == 4) {
            const uint32_t n4 = nb >> 2;
            uint32_t* __restrict__ d = (uint32_t*)dst;
            for (uint32_t i = threadIdx.x; i < n4; i += kThreads) stg_u32(d + i, 0u);
        } else if constexpr (VEC == 2) {
            const uint32_t n2 = nb >> 1;
            uint16_t* __restrict__ d = (uint16_t*)dst;
            for (uint32_t i = threadIdx.x; i < n2; i += kThreads) d[i] = 0u;
        } else {
            for (uint32_t i = threadIdx.x; i < nb; i += kThreads) dst[i] = 0u;
        }
        return;
    }

    const uint8_t* __restrict__ src = x + (size_t)r * x_ld_b;
    if constexpr (VEC == 16) {
        const uint32_t n16 = nb >> 4;
        const v20_u32x4* __restrict__ s = (const v20_u32x4*)src;
        v20_u32x4* __restrict__ d = (v20_u32x4*)dst;
        for (uint32_t i = threadIdx.x; i < n16; i += kThreads) d[i] = s[i];
    } else if constexpr (VEC == 4) {
        const uint32_t n4 = nb >> 2;
        const uint32_t* __restrict__ s = (const uint32_t*)src;
        uint32_t* __restrict__ d = (uint32_t*)dst;
        for (uint32_t i = threadIdx.x; i < n4; i += kThreads) stg_u32(d + i, ldg_u32(s + i));
    } else if constexpr (VEC == 2) {
        const uint32_t n2 = nb >> 1;
        const uint16_t* __restrict__ s = (const uint16_t*)src;
        uint16_t* __restrict__ d = (uint16_t*)dst;
        for (uint32_t i = threadIdx.x; i < n2; i += kThreads) d[i] = ldg_u16_at(s, i);
    } else {
        for (uint32_t i = threadIdx.x; i < nb; i += kThreads) dst[i] = src[i];
    }
}

template <int VEC>
__global__ __launch_bounds__(kThreads) void scatter_rows_bytes_kernel(
    const uint8_t* __restrict__ v, const int32_t* __restrict__ idx, uint8_t* __restrict__ x,
    uint32_t nb, int64_t dst_rows, uint32_t v_ld_b, uint32_t x_ld_b) {
    const uint32_t m = blockIdx.x;
    const int32_t r = ldg_i32(idx + m);
    if (r < 0 || (int64_t)r >= dst_rows) return;

    const uint8_t* __restrict__ src = v + (size_t)m * v_ld_b;
    uint8_t* __restrict__ dst = x + (size_t)r * x_ld_b;
    if constexpr (VEC == 16) {
        const uint32_t n16 = nb >> 4;
        const v20_u32x4* __restrict__ s = (const v20_u32x4*)src;
        v20_u32x4* __restrict__ d = (v20_u32x4*)dst;
        for (uint32_t i = threadIdx.x; i < n16; i += kThreads) d[i] = s[i];
    } else if constexpr (VEC == 4) {
        const uint32_t n4 = nb >> 2;
        const uint32_t* __restrict__ s = (const uint32_t*)src;
        uint32_t* __restrict__ d = (uint32_t*)dst;
        for (uint32_t i = threadIdx.x; i < n4; i += kThreads) stg_u32(d + i, ldg_u32(s + i));
    } else if constexpr (VEC == 2) {
        const uint32_t n2 = nb >> 1;
        const uint16_t* __restrict__ s = (const uint16_t*)src;
        uint16_t* __restrict__ d = (uint16_t*)dst;
        for (uint32_t i = threadIdx.x; i < n2; i += kThreads) d[i] = ldg_u16_at(s, i);
    } else {
        for (uint32_t i = threadIdx.x; i < nb; i += kThreads) dst[i] = src[i];
    }
}

static int launch_gather_bytes(const void* x, const int32_t* idx, void* y, int M,
                               uint32_t nb, int64_t src_rows, uint32_t x_ld_b, uint32_t y_ld_b,
                               hipStream_t stream) {
    const uintptr_t bits = (uintptr_t)x | (uintptr_t)y | (uintptr_t)nb |
                           (uintptr_t)x_ld_b | (uintptr_t)y_ld_b;
    if ((bits & 15u) == 0u)
        hipLaunchKernelGGL(gather_rows_bytes_kernel<16>, dim3((uint32_t)M), dim3(kThreads), 0,
                           stream, (const uint8_t*)x, idx, (uint8_t*)y, nb, src_rows, x_ld_b, y_ld_b);
    else if ((bits & 3u) == 0u)
        hipLaunchKernelGGL(gather_rows_bytes_kernel<4>, dim3((uint32_t)M), dim3(kThreads), 0,
                           stream, (const uint8_t*)x, idx, (uint8_t*)y, nb, src_rows, x_ld_b, y_ld_b);
    else if ((bits & 1u) == 0u)
        hipLaunchKernelGGL(gather_rows_bytes_kernel<2>, dim3((uint32_t)M), dim3(kThreads), 0,
                           stream, (const uint8_t*)x, idx, (uint8_t*)y, nb, src_rows, x_ld_b, y_ld_b);
    else
        hipLaunchKernelGGL(gather_rows_bytes_kernel<1>, dim3((uint32_t)M), dim3(kThreads), 0,
                           stream, (const uint8_t*)x, idx, (uint8_t*)y, nb, src_rows, x_ld_b, y_ld_b);
    return hipGetLastError() == hipSuccess ? RAD_OK : V20_NO(RAD_E_DEVICE);
}

static int launch_scatter_bytes(const void* v, const int32_t* idx, void* x, int M,
                                uint32_t nb, int64_t dst_rows, uint32_t v_ld_b, uint32_t x_ld_b,
                                hipStream_t stream) {
    const uintptr_t bits = (uintptr_t)v | (uintptr_t)x | (uintptr_t)nb |
                           (uintptr_t)v_ld_b | (uintptr_t)x_ld_b;
    if ((bits & 15u) == 0u)
        hipLaunchKernelGGL(scatter_rows_bytes_kernel<16>, dim3((uint32_t)M), dim3(kThreads), 0,
                           stream, (const uint8_t*)v, idx, (uint8_t*)x, nb, dst_rows, v_ld_b, x_ld_b);
    else if ((bits & 3u) == 0u)
        hipLaunchKernelGGL(scatter_rows_bytes_kernel<4>, dim3((uint32_t)M), dim3(kThreads), 0,
                           stream, (const uint8_t*)v, idx, (uint8_t*)x, nb, dst_rows, v_ld_b, x_ld_b);
    else if ((bits & 1u) == 0u)
        hipLaunchKernelGGL(scatter_rows_bytes_kernel<2>, dim3((uint32_t)M), dim3(kThreads), 0,
                           stream, (const uint8_t*)v, idx, (uint8_t*)x, nb, dst_rows, v_ld_b, x_ld_b);
    else
        hipLaunchKernelGGL(scatter_rows_bytes_kernel<1>, dim3((uint32_t)M), dim3(kThreads), 0,
                           stream, (const uint8_t*)v, idx, (uint8_t*)x, nb, dst_rows, v_ld_b, x_ld_b);
    return hipGetLastError() == hipSuccess ? RAD_OK : V20_NO(RAD_E_DEVICE);
}

/* ================================================================== rope
 * Matches ref_rope:
 *   - neox, gptj, mrope (mode 2), imrope (mode 3), axial (mode 4)
 *   - ladder: "rotary" (den = rot) or "head" (den = head_dim, Gemma4 global proportional RoPE
 *     where rot is widened to head_dim for NeoX pairing (i, i + head_dim/2) and frequencies
 *     i >= rotary_dim/2 are zeroed)
 *   - FP64 pow for frequency ladder (exact match to libref's ref_pow even at pos = 262144;
 *     gfx906 has native 1:2 FP64 hardware)
 *   - YaRN and Llama 3 static scaling via rad_yarn.h
 */
__device__ __forceinline__ int rope_comp(int mode, uint32_t i, const int* sec, int n_sec,
                                         uint32_t* j) {
    *j = i;
    if (mode == 3) {
        if (i % 3u == 1u && (int)i < 3 * sec[1]) return 1;
        if (i % 3u == 2u && (int)i < 3 * sec[2]) return 2;
        return 0;
    }
    int c = 0, start = 0;
    while (c + 1 < n_sec && (int)i >= start + sec[c]) { start += sec[c]; ++c; }
    *j = i - (uint32_t)start;
    return c;
}

__device__ __forceinline__ void rope_angle(
    uint32_t m, uint32_t i, uint32_t nfreq, uint32_t den, float theta, float div,
    const int32_t* __restrict__ pos, int mode, const int* sec, int n_sec, uint32_t plane,
    RadYarn yarn, RadLlama3 l3, float* out_c, float* out_s) {
    float p = (float)ldg_i32(pos + m) / div;
    float inv = 0.0f;
    if (i < nfreq) {
        if (plane) {
            uint32_t j = i;
            const int c = rope_comp(mode, i, sec, n_sec, &j);
            p = (float)ldg_i32(pos + (size_t)c * plane + m) / div;
            if (mode == 4)
                inv = 1.0f / (float)pow((double)theta, (double)((float)(2u * j) / (float)(2 * sec[c])));
            else
                inv = 1.0f / (float)pow((double)theta, (double)((float)(2u * i) / (float)den));
        } else {
            inv = 1.0f / (float)pow((double)theta, (double)((float)(2u * i) / (float)den));
        }
        inv = yarn.frequency(inv, (int)i);
        inv = l3.frequency(inv);
    }
    float sn, cs;
    sincosf(p * inv, &sn, &cs);
    if (yarn.factor != 0.0f) { cs *= yarn.magnitude; sn *= yarn.magnitude; }
    *out_c = cs;
    *out_s = sn;
}

/* Per-(token, head, pair) kernel: spreads single-token decode/MTP across CUs. */
__global__ __launch_bounds__(kThreads) void rope_decode_kernel(
    uint16_t* __restrict__ qkv, const int32_t* __restrict__ pos, uint32_t head_dim,
    uint32_t n_rope_heads, uint32_t rot, uint32_t nfreq, uint32_t den, int gptj,
    float theta, float rscale, uint32_t row_pitch, int mode, int s0, int s1, int s2, int n_sec,
    uint32_t plane, RadYarn yarn, RadLlama3 l3) {
    const uint32_t m = blockIdx.x;
    const uint32_t half = rot >> 1;
    const float div = rscale != 0.0f ? rscale : 1.0f;
    const int sec[3] = { s0, s1, s2 };
    const uint32_t total = n_rope_heads * half;

    for (uint32_t t = blockIdx.y * kThreads + threadIdx.x; t < total; t += gridDim.y * kThreads) {
        const uint32_t h = t / half;
        const uint32_t i = t - h * half;
        float cs, sn;
        rope_angle(m, i, nfreq, den, theta, div, pos, mode, sec, n_sec, plane, yarn, l3, &cs, &sn);
        uint16_t* __restrict__ hd = qkv + (size_t)m * row_pitch + (size_t)h * head_dim;
        const uint32_t i0 = gptj ? 2u * i : i;
        const uint32_t i1 = gptj ? 2u * i + 1u : i + half;
        const float x0 = bf16_to_f32(ldg_u16_at(hd, i0));
        const float x1 = bf16_to_f32(ldg_u16_at(hd, i1));
        hd[i0] = f32_to_bf16(x0 * cs - x1 * sn);
        hd[i1] = f32_to_bf16(x0 * sn + x1 * cs);
    }
}

/* Per-(token, pair) kernel for multi-token prefill: computes pow + sincosf once across all heads. */
__global__ __launch_bounds__(kThreads) void rope_prefill_kernel(
    uint16_t* __restrict__ qkv, const int32_t* __restrict__ pos, uint32_t M,
    uint32_t head_dim, uint32_t n_rope_heads, uint32_t rot, uint32_t nfreq, uint32_t den, int gptj,
    float theta, float rscale, uint32_t row_pitch, int mode, int s0, int s1, int s2, int n_sec,
    uint32_t plane, RadYarn yarn, RadLlama3 l3) {
    const uint32_t half = rot >> 1;
    const uint32_t rpb = kThreads / half;
    const uint32_t m = blockIdx.x * rpb + threadIdx.x / half;
    const uint32_t i = threadIdx.x % half;
    if (threadIdx.x >= rpb * half || m >= M) return;

    const float div = rscale != 0.0f ? rscale : 1.0f;
    const int sec[3] = { s0, s1, s2 };
    float cs, sn;
    rope_angle(m, i, nfreq, den, theta, div, pos, mode, sec, n_sec, plane, yarn, l3, &cs, &sn);

    const uint32_t i0 = gptj ? 2u * i : i;
    const uint32_t i1 = gptj ? 2u * i + 1u : i + half;
    uint16_t* __restrict__ row = qkv + (size_t)m * row_pitch;
    for (uint32_t h = 0; h < n_rope_heads; ++h) {
        uint16_t* __restrict__ hd = row + (size_t)h * head_dim;
        const float x0 = bf16_to_f32(ldg_u16_at(hd, i0));
        const float x1 = bf16_to_f32(ldg_u16_at(hd, i1));
        hd[i0] = f32_to_bf16(x0 * cs - x1 * sn);
        hd[i1] = f32_to_bf16(x0 * sn + x1 * cs);
    }
}

/* ================================================================== kv_store
 * Exact shared paged layout with libr4d and libref:
 *   kv_cache[num_blocks, n_head_kv, block_size, row_elems]
 *   - bf16: row_elems >= 2 * head_dim (uint16_t), K at [0..hd-1], V at [hd..2*hd-1].
 *   - i8:   row_elems == 2 * head_dim + 4 (int8_t),
 *           K codes at [0..hd-1], V codes at [hd..2*hd-1],
 *           K scale (f16) at [2*hd..2*hd+1], V scale (f16) at [2*hd+2..2*hd+3].
 */
__global__ __launch_bounds__(kThreads) void kv_store_bf16_kernel(
    const uint16_t* __restrict__ k, const uint16_t* __restrict__ v,
    const int32_t* __restrict__ slot, uint16_t* __restrict__ kv,
    uint32_t head_dim, uint32_t kv_heads, uint32_t block_size, uint32_t n_blocks,
    uint32_t k_ld, uint32_t v_ld, int64_t sb, int64_t sh, int64_t so) {
    const uint32_t t = blockIdx.x;
    const int32_t s = ldg_i32(slot + t);
    if (s < 0) return;
    const uint32_t blk = (uint32_t)s / block_size;
    if (blk >= n_blocks) return;
    const uint32_t off = (uint32_t)s - blk * block_size;

    const uint32_t total = kv_heads * head_dim;
    const uint16_t* __restrict__ kr = k + (size_t)t * k_ld;
    const uint16_t* __restrict__ vr = v + (size_t)t * v_ld;
    const int64_t base_bo = (int64_t)blk * sb + (int64_t)off * so;

    for (uint32_t j = threadIdx.x; j < total; j += kThreads) {
        const uint32_t h = j / head_dim;
        const uint32_t d = j - h * head_dim;
        uint16_t* __restrict__ c = kv + base_bo + (int64_t)h * sh;
        c[d]            = ldg_u16_at(kr, j);
        c[head_dim + d] = ldg_u16_at(vr, j);
    }
}

/* Wave64 per (token, kv_head) int8 KV store for head_dim <= 512:
 * single global read of K/V, zero LDS, zero __syncthreads(), exact IEEE RTNE f16 scale. */
__global__ __launch_bounds__(kWave) void kv_store_i8_wave_kernel(
    const uint16_t* __restrict__ k, const uint16_t* __restrict__ v,
    const int32_t* __restrict__ slot, int8_t* __restrict__ kv,
    uint32_t head_dim, uint32_t block_size, uint32_t n_blocks,
    uint32_t k_ld, uint32_t v_ld, int64_t sb, int64_t sh, int64_t so) {
    const uint32_t t = blockIdx.x;
    const int32_t s = ldg_i32(slot + t);
    if (s < 0) return;
    const uint32_t blk = (uint32_t)s / block_size;
    if (blk >= n_blocks) return;
    const uint32_t off = (uint32_t)s - blk * block_size;
    const uint32_t h = blockIdx.y;
    const uint32_t lane = threadIdx.x;

    const uint16_t* __restrict__ kh = k + (size_t)t * k_ld + (size_t)h * head_dim;
    const uint16_t* __restrict__ vh = v + (size_t)t * v_ld + (size_t)h * head_dim;

    constexpr uint32_t kMaxChunks = 8; /* 8 * 64 = 512 */
    float kf[kMaxChunks], vf[kMaxChunks];
    float km = 0.0f, vm = 0.0f;
#pragma unroll
    for (uint32_t c = 0; c < kMaxChunks; ++c) {
        const uint32_t d = lane + c * kWave;
        if (d < head_dim) {
            const float kv0 = bf16_to_f32(ldg_u16_at(kh, d));
            const float vv0 = bf16_to_f32(ldg_u16_at(vh, d));
            kf[c] = kv0;
            vf[c] = vv0;
            km = fmaxf(km, fabsf(kv0));
            vm = fmaxf(vm, fabsf(vv0));
        }
    }
    km = wave_max(km);
    vm = wave_max(vm);

    const uint16_t k16 = f32_to_f16(fminf(km / 127.0f, 515.0f));
    const uint16_t v16 = f32_to_f16(fminf(vm / 127.0f, 515.0f));
    const float ksc = f16_to_f32(k16);
    const float vsc = f16_to_f32(v16);

    int8_t* __restrict__ row = kv + (int64_t)blk * sb + (int64_t)h * sh + (int64_t)off * so;
#pragma unroll
    for (uint32_t c = 0; c < kMaxChunks; ++c) {
        const uint32_t d = lane + c * kWave;
        if (d < head_dim) {
            const float kr = ksc > 0.0f ? rintf(kf[c] / ksc) : 0.0f;
            const float vr = vsc > 0.0f ? rintf(vf[c] / vsc) : 0.0f;
            row[d]            = (int8_t)(int)fminf(fmaxf(kr, -127.0f), 127.0f);
            row[head_dim + d] = (int8_t)(int)fminf(fmaxf(vr, -127.0f), 127.0f);
        }
    }
    if (lane == 0u) {
        uint8_t* __restrict__ sc = (uint8_t*)(row + 2u * head_dim);
        sc[0] = (uint8_t)(k16 & 0xffu);
        sc[1] = (uint8_t)(k16 >> 8);
        sc[2] = (uint8_t)(v16 & 0xffu);
        sc[3] = (uint8_t)(v16 >> 8);
    }
}

/* Two-pass wave64 fallback for arbitrary head_dim > 512. */
__global__ __launch_bounds__(kWave) void kv_store_i8_wide_kernel(
    const uint16_t* __restrict__ k, const uint16_t* __restrict__ v,
    const int32_t* __restrict__ slot, int8_t* __restrict__ kv,
    uint32_t head_dim, uint32_t block_size, uint32_t n_blocks,
    uint32_t k_ld, uint32_t v_ld, int64_t sb, int64_t sh, int64_t so) {
    const uint32_t t = blockIdx.x;
    const int32_t s = ldg_i32(slot + t);
    if (s < 0) return;
    const uint32_t blk = (uint32_t)s / block_size;
    if (blk >= n_blocks) return;
    const uint32_t off = (uint32_t)s - blk * block_size;
    const uint32_t h = blockIdx.y;
    const uint32_t lane = threadIdx.x;

    const uint16_t* __restrict__ kh = k + (size_t)t * k_ld + (size_t)h * head_dim;
    const uint16_t* __restrict__ vh = v + (size_t)t * v_ld + (size_t)h * head_dim;

    float km = 0.0f, vm = 0.0f;
    for (uint32_t d = lane; d < head_dim; d += kWave) {
        km = fmaxf(km, fabsf(bf16_to_f32(ldg_u16_at(kh, d))));
        vm = fmaxf(vm, fabsf(bf16_to_f32(ldg_u16_at(vh, d))));
    }
    km = wave_max(km);
    vm = wave_max(vm);

    const uint16_t k16 = f32_to_f16(fminf(km / 127.0f, 515.0f));
    const uint16_t v16 = f32_to_f16(fminf(vm / 127.0f, 515.0f));
    const float ksc = f16_to_f32(k16);
    const float vsc = f16_to_f32(v16);

    int8_t* __restrict__ row = kv + (int64_t)blk * sb + (int64_t)h * sh + (int64_t)off * so;
    for (uint32_t d = lane; d < head_dim; d += kWave) {
        const float kf = bf16_to_f32(ldg_u16_at(kh, d));
        const float vf = bf16_to_f32(ldg_u16_at(vh, d));
        const float kr = ksc > 0.0f ? rintf(kf / ksc) : 0.0f;
        const float vr = vsc > 0.0f ? rintf(vf / vsc) : 0.0f;
        row[d]            = (int8_t)(int)fminf(fmaxf(kr, -127.0f), 127.0f);
        row[head_dim + d] = (int8_t)(int)fminf(fmaxf(vr, -127.0f), 127.0f);
    }
    if (lane == 0u) {
        uint8_t* __restrict__ sc = (uint8_t*)(row + 2u * head_dim);
        sc[0] = (uint8_t)(k16 & 0xffu);
        sc[1] = (uint8_t)(k16 >> 8);
        sc[2] = (uint8_t)(v16 & 0xffu);
        sc[3] = (uint8_t)(v16 >> 8);
    }
}

}  /* namespace */

/* ================================================================== plugin ABI entry points */

/* ------------------------------------------------------------------ embed_lookup */
extern "C" int v20_rad_embed_lookup(const RadArgs* a, RadStream stream) {
    const RadTensor* tok = v20_opt(a, 0);
    const RadTensor* wte = v20_opt(a, 1);
    const RadTensor* x   = v20_opt(a, 2);
    if (!tok || !wte || !x) return V20_NO(RAD_E_INVAL);
    V20_NEED(dt_i32(tok));
    V20_NEED(dt_bf16(wte));
    V20_NEED(dt_bf16(x));
    if (!v20_contig(tok)) return V20_NO(RAD_E_STRIDE);

    const long long n_embd  = v20_geti_or(a, "n_embd", v20_dim(wte, (int)wte->rank - 1));
    const long long n_vocab = v20_geti_or(a, "n_vocab", v20_dim(wte, (int)wte->rank - 2));
    const long long voff    = v20_geti_or(a, "vocab_offset", 0);
    if (n_embd <= 0 || n_vocab <= 0 || voff < 0) return V20_NO(RAD_E_SHAPE);
    if (v20_numel(wte) < n_vocab * n_embd) return V20_NO(RAD_E_SHAPE);

    long long w_ld = n_embd;
    if (wte->rank >= 2) {
        if (wte->stride[wte->rank - 1] != 1) return V20_NO(RAD_E_STRIDE);
        w_ld = wte->stride[wte->rank - 2];
        if (w_ld < n_embd) return V20_NO(RAD_E_STRIDE);
    } else if (!v20_contig(wte)) {
        return V20_NO(RAD_E_STRIDE);
    }

    long long M = 0;
    const long long x_ld = v20_rows_pitch(x, n_embd, &M);
    if (x_ld < 0) return V20_NO(RAD_E_STRIDE);
    if (!row_count_ok(M) || v20_numel(tok) < M) return V20_NO(RAD_E_SHAPE);

    const float mult = (float)v20_getf(a, "mult", 1.0);
    const bool pair = ((n_embd & 1) == 0) && ((x_ld & 1) == 0) && ((w_ld & 1) == 0) &&
                      v20_aligned(wte->data, 4) && v20_aligned(x->data, 4);
    const uint32_t gy = row_grid_y((uint32_t)n_embd, kThreads * (pair ? 4u : 2u), 16u);
    if (pair) {
        hipLaunchKernelGGL(embed_lookup_bf16_kernel<1>, dim3((uint32_t)M, gy), dim3(kThreads), 0,
                           (hipStream_t)stream, (const int32_t*)tok->data,
                           (const uint16_t*)wte->data, (uint16_t*)x->data, (uint32_t)n_embd,
                           (int32_t)n_vocab, (int32_t)voff, mult, (uint32_t)x_ld, (int64_t)w_ld);
    } else {
        hipLaunchKernelGGL(embed_lookup_bf16_kernel<0>, dim3((uint32_t)M, gy), dim3(kThreads), 0,
                           (hipStream_t)stream, (const int32_t*)tok->data,
                           (const uint16_t*)wte->data, (uint16_t*)x->data, (uint32_t)n_embd,
                           (int32_t)n_vocab, (int32_t)voff, mult, (uint32_t)x_ld, (int64_t)w_ld);
    }
    return hipGetLastError() == hipSuccess ? RAD_OK : V20_NO(RAD_E_DEVICE);
}

/* ------------------------------------------------------------------ rmsnorm */
extern "C" int v20_rad_rmsnorm(const RadArgs* a, RadStream stream) {
    const RadTensor* x = v20_opt(a, 0);
    const RadTensor* w = v20_opt(a, 1);
    const RadTensor* y = v20_opt(a, 2);
    if (!x || !y) return V20_NO(RAD_E_INVAL);

    const bool xf32 = v20_is_f32(x);
    const bool yf32 = v20_is_f32(y);
    if (!xf32 && !v20_is_bf16(x)) return V20_NO(RAD_E_DTYPE);
    if (!yf32 && !v20_is_bf16(y)) return V20_NO(RAD_E_DTYPE);
    if (!xf32 && yf32) return V20_NO(RAD_E_DTYPE);

    const float eps  = (float)v20_getf(a, "eps", 1e-6);
    const float wadd = (float)v20_getf(a, "wadd", 0.0);
    const float mult = (float)v20_getf(a, "mult", 1.0);
    if (!w && wadd != 0.0f) return V20_NO(RAD_E_INVAL);

    int wdt = RMS_W_NONE;
    if (w) {
        if (v20_is_bf16(w))      wdt = RMS_W_BF16;
        else if (v20_is_f32(w))  wdt = RMS_W_F32;
        else                     return V20_NO(RAD_E_DTYPE);
        if (!v20_contig(w))      return V20_NO(RAD_E_STRIDE);
    }

    const long long n = v20_geti_or(a, "n", w ? v20_dim(w, (int)w->rank - 1)
                                              : v20_dim(y, (int)y->rank - 1));
    if (n <= 0) return V20_NO(RAD_E_SHAPE);
    if (w && v20_numel(w) < n) return V20_NO(RAD_E_SHAPE);

    long long M = 0, My = 0;
    const long long x_ld = v20_rows_pitch(x, n, &M);
    const long long y_ld = v20_rows_pitch(y, n, &My);
    if (x_ld < 0 || y_ld < 0) return V20_NO(RAD_E_STRIDE);
    if (!row_count_ok(M) || My < M) return V20_NO(RAD_E_SHAPE);

    return launch_rmsnorm(x->data, w ? w->data : nullptr, y->data, (int)M, (int)n, eps, wadd,
                          mult, (int)x_ld, (int)y_ld, wdt, xf32 ? 1 : 0, yf32 ? 1 : 0,
                          (hipStream_t)stream);
}

/* ------------------------------------------------------------------ rmsnorm_p */
extern "C" int v20_rad_rmsnorm_p(const RadArgs* a, RadStream stream) {
    const RadTensor* x = v20_opt(a, 0);
    const RadTensor* y = v20_opt(a, 1);
    if (!x || !y) return V20_NO(RAD_E_INVAL);
    V20_NEED(dt_bf16(x));
    V20_NEED(dt_bf16(y));

    const long long n = v20_geti_or(a, "n", v20_dim(x, (int)x->rank - 1));
    if (n <= 0) return V20_NO(RAD_E_SHAPE);

    long long M = 0, My = 0;
    const long long x_ld = v20_rows_pitch(x, n, &M);
    const long long y_ld = v20_rows_pitch(y, n, &My);
    if (x_ld < 0 || y_ld < 0) return V20_NO(RAD_E_STRIDE);
    if (!row_count_ok(M) || My < M) return V20_NO(RAD_E_SHAPE);

    const float eps = (float)v20_getf(a, "eps", 1e-6);
    return launch_rmsnorm(x->data, nullptr, y->data, (int)M, (int)n, eps, 0.0f, 1.0f,
                          (int)x_ld, (int)y_ld, RMS_W_NONE, 0, 0, (hipStream_t)stream);
}

/* ------------------------------------------------------------------ gelu_mul */
extern "C" int v20_rad_gelu_mul(const RadArgs* a, RadStream stream) {
    const RadTensor* gu = v20_opt(a, 0);
    const RadTensor* y  = v20_opt(a, 1);
    if (!gu || !y) return V20_NO(RAD_E_INVAL);
    V20_NEED(dt_bf16(gu));
    V20_NEED(dt_bf16(y));

    const long long n = v20_geti_or(a, "n", v20_dim(y, (int)y->rank - 1));
    if (n <= 0) return V20_NO(RAD_E_SHAPE);
    long long M = 0, Mg = 0;
    const long long y_ld  = v20_rows_pitch(y, n, &M);
    const long long gu_ld = v20_rows_pitch(gu, 2 * n, &Mg);
    if (y_ld < 0 || gu_ld < 0) return V20_NO(RAD_E_STRIDE);
    if (!row_count_ok(M) || Mg < M) return V20_NO(RAD_E_SHAPE);

    const bool pair = ((n & 1) == 0) && ((gu_ld & 1) == 0) && ((y_ld & 1) == 0) &&
                      v20_aligned(gu->data, 4) && v20_aligned(y->data, 4);
    const uint32_t gy = row_grid_y((uint32_t)n, kThreads * (pair ? 4u : 2u), 32u);
    if (pair) {
        hipLaunchKernelGGL(gelu_mul_bf16_kernel<1>, dim3((uint32_t)M, gy), dim3(kThreads), 0,
                           (hipStream_t)stream, (const uint16_t*)gu->data, (uint16_t*)y->data,
                           (uint32_t)n, (uint32_t)gu_ld, (uint32_t)y_ld);
    } else {
        hipLaunchKernelGGL(gelu_mul_bf16_kernel<0>, dim3((uint32_t)M, gy), dim3(kThreads), 0,
                           (hipStream_t)stream, (const uint16_t*)gu->data, (uint16_t*)y->data,
                           (uint32_t)n, (uint32_t)gu_ld, (uint32_t)y_ld);
    }
    return hipGetLastError() == hipSuccess ? RAD_OK : V20_NO(RAD_E_DEVICE);
}

/* ------------------------------------------------------------------ add */
extern "C" int v20_rad_add(const RadArgs* a, RadStream stream) {
    const RadTensor* A = v20_opt(a, 0);
    const RadTensor* B = v20_opt(a, 1);
    const RadTensor* Y = v20_opt(a, 2);
    if (!A || !B || !Y) return V20_NO(RAD_E_INVAL);

    const bool f32 = v20_is_f32(Y);
    const bool i32 = v20_is_i32(Y);
    const uint32_t dt = f32 ? (uint32_t)RAD_F32 : i32 ? (uint32_t)RAD_I32 : (uint32_t)RAD_BF16;
    if (A->dtype != dt || B->dtype != dt || Y->dtype != dt) return V20_NO(RAD_E_DTYPE);

    const double div = v20_getf(a, "div", 1.0);
    if (!(div != 0.0) || !std::isfinite(div)) return V20_NO(RAD_E_INVAL);

    const long long n = v20_geti_or(a, "n", default_row_width(Y));
    if (n <= 0) return V20_NO(RAD_E_SHAPE);

    long long M = 0, Ma = 0;
    const long long y_ld = v20_rows_pitch(Y, n, &M);
    const long long a_ld = v20_rows_pitch(A, n, &Ma);
    if (y_ld < 0 || a_ld < 0) return V20_NO(RAD_E_STRIDE);
    if (!row_count_ok(M) || Ma < M) return V20_NO(RAD_E_SHAPE);

    long long b_ld = 0;
    if (v20_numel(B) == n && M > 1) {
        if (!v20_contig(B)) return V20_NO(RAD_E_STRIDE);
        b_ld = 0;
    } else {
        long long Mb = 0;
        b_ld = v20_rows_pitch(B, n, &Mb);
        if (b_ld < 0) return V20_NO(RAD_E_STRIDE);
        if (Mb < M) return V20_NO(RAD_E_SHAPE);
    }

    if (f32) {
        const uint32_t gy = row_grid_y((uint32_t)n, kThreads * 4u, 32u);
        hipLaunchKernelGGL(add_f32_kernel, dim3((uint32_t)M, gy), dim3(kThreads), 0,
                           (hipStream_t)stream, (const float*)A->data, (const float*)B->data,
                           (float*)Y->data, (uint32_t)n, (uint32_t)a_ld, (uint32_t)b_ld,
                           (uint32_t)y_ld, (float)div);
    } else if (i32) {
        const uint32_t gy = row_grid_y((uint32_t)n, kThreads * 4u, 32u);
        hipLaunchKernelGGL(add_i32_kernel, dim3((uint32_t)M, gy), dim3(kThreads), 0,
                           (hipStream_t)stream, (const int32_t*)A->data, (const int32_t*)B->data,
                           (int32_t*)Y->data, (uint32_t)n, (uint32_t)a_ld, (uint32_t)b_ld,
                           (uint32_t)y_ld, (float)div);
    } else {
        const bool pair = ((n & 1) == 0) && ((a_ld & 1) == 0) && ((b_ld & 1) == 0) &&
                          ((y_ld & 1) == 0) && v20_aligned(A->data, 4) &&
                          v20_aligned(B->data, 4) && v20_aligned(Y->data, 4);
        const uint32_t gy = row_grid_y((uint32_t)n, kThreads * (pair ? 4u : 2u), 32u);
        if (pair) {
            hipLaunchKernelGGL(add_bf16_kernel<1>, dim3((uint32_t)M, gy), dim3(kThreads), 0,
                               (hipStream_t)stream, (const uint16_t*)A->data,
                               (const uint16_t*)B->data, (uint16_t*)Y->data, (uint32_t)n,
                               (uint32_t)a_ld, (uint32_t)b_ld, (uint32_t)y_ld, (float)div);
        } else {
            hipLaunchKernelGGL(add_bf16_kernel<0>, dim3((uint32_t)M, gy), dim3(kThreads), 0,
                               (hipStream_t)stream, (const uint16_t*)A->data,
                               (const uint16_t*)B->data, (uint16_t*)Y->data, (uint32_t)n,
                               (uint32_t)a_ld, (uint32_t)b_ld, (uint32_t)y_ld, (float)div);
        }
    }
    return hipGetLastError() == hipSuccess ? RAD_OK : V20_NO(RAD_E_DEVICE);
}

/* ------------------------------------------------------------------ scale */
extern "C" int v20_rad_scale(const RadArgs* a, RadStream stream) {
    const RadTensor* x  = v20_opt(a, 0);
    const RadTensor* sc = v20_opt(a, 1);
    const RadTensor* y  = v20_opt(a, 2);
    if (!x || !sc || !y) return V20_NO(RAD_E_INVAL);

    const bool f32 = v20_is_f32(x) && v20_is_f32(y);
    if (!f32) {
        V20_NEED(dt_bf16(x));
        V20_NEED(dt_bf16(y));
    }
    if (!v20_is_bf16(sc) && !v20_is_f32(sc)) return V20_NO(RAD_E_DTYPE);
    if (v20_numel(sc) < 1) return V20_NO(RAD_E_SHAPE);

    const long long n = v20_geti_or(a, "n", default_row_width(y));
    if (n <= 0) return V20_NO(RAD_E_SHAPE);
    long long M = 0, Mx = 0;
    const long long y_ld = v20_rows_pitch(y, n, &M);
    const long long x_ld = v20_rows_pitch(x, n, &Mx);
    if (x_ld < 0 || y_ld < 0) return V20_NO(RAD_E_STRIDE);
    if (!row_count_ok(M) || Mx < M) return V20_NO(RAD_E_SHAPE);

    const int s_f32 = v20_is_f32(sc) ? 1 : 0;
    if (f32) {
        const uint32_t gy = row_grid_y((uint32_t)n, kThreads * 4u, 32u);
        hipLaunchKernelGGL((scale_kernel<0, 1>), dim3((uint32_t)M, gy), dim3(kThreads), 0,
                           (hipStream_t)stream, x->data, sc->data, y->data, (uint32_t)n, s_f32,
                           (uint32_t)x_ld, (uint32_t)y_ld);
    } else {
        const bool pair = ((n & 1) == 0) && ((x_ld & 1) == 0) && ((y_ld & 1) == 0) &&
                          v20_aligned(x->data, 4) && v20_aligned(y->data, 4);
        const uint32_t gy = row_grid_y((uint32_t)n, kThreads * (pair ? 4u : 2u), 32u);
        if (pair) {
            hipLaunchKernelGGL((scale_kernel<1, 0>), dim3((uint32_t)M, gy), dim3(kThreads), 0,
                               (hipStream_t)stream, x->data, sc->data, y->data, (uint32_t)n, s_f32,
                               (uint32_t)x_ld, (uint32_t)y_ld);
        } else {
            hipLaunchKernelGGL((scale_kernel<0, 0>), dim3((uint32_t)M, gy), dim3(kThreads), 0,
                               (hipStream_t)stream, x->data, sc->data, y->data, (uint32_t)n, s_f32,
                               (uint32_t)x_ld, (uint32_t)y_ld);
        }
    }
    return hipGetLastError() == hipSuccess ? RAD_OK : V20_NO(RAD_E_DEVICE);
}

/* ------------------------------------------------------------------ cast */
extern "C" int v20_rad_cast(const RadArgs* a, RadStream stream) {
    const RadTensor* x = v20_opt(a, 0);
    const RadTensor* y = v20_opt(a, 1);
    if (!x || !y) return V20_NO(RAD_E_INVAL);

    const int fs = dt_elem_bytes(x->dtype);
    const int ts = dt_elem_bytes(y->dtype);
    if (!fs || !ts) return V20_NO(RAD_E_DTYPE);

    const long long n = v20_geti_or(a, "n", default_row_width(y));
    if (n <= 0) return V20_NO(RAD_E_SHAPE);
    long long M = 0, Mx = 0;
    const long long y_ld = v20_rows_pitch(y, n, &M);
    const long long x_ld = v20_rows_pitch(x, n, &Mx);
    if (y_ld < 0 || x_ld < 0) return V20_NO(RAD_E_STRIDE);
    if (!row_count_ok(M) || Mx < M) return V20_NO(RAD_E_SHAPE);

    if (x->dtype == y->dtype) {
        const uint32_t nb     = (uint32_t)(n * fs);
        const uint32_t x_ld_b = (uint32_t)(x_ld * fs);
        const uint32_t y_ld_b = (uint32_t)(y_ld * fs);
        const uintptr_t bits = (uintptr_t)x->data | (uintptr_t)y->data |
                               (uintptr_t)nb | (uintptr_t)x_ld_b | (uintptr_t)y_ld_b;
        if ((bits & 15u) == 0u) {
            const uint32_t gy = row_grid_y(nb >> 4, kThreads * 4u, 32u);
            hipLaunchKernelGGL(copy_rows_2d_kernel<16>, dim3((uint32_t)M, gy), dim3(kThreads), 0,
                               (hipStream_t)stream, (const uint8_t*)x->data, (uint8_t*)y->data,
                               nb, x_ld_b, y_ld_b);
        } else if ((bits & 3u) == 0u) {
            const uint32_t gy = row_grid_y(nb >> 2, kThreads * 4u, 32u);
            hipLaunchKernelGGL(copy_rows_2d_kernel<4>, dim3((uint32_t)M, gy), dim3(kThreads), 0,
                               (hipStream_t)stream, (const uint8_t*)x->data, (uint8_t*)y->data,
                               nb, x_ld_b, y_ld_b);
        } else if ((bits & 1u) == 0u) {
            const uint32_t gy = row_grid_y(nb >> 1, kThreads * 4u, 32u);
            hipLaunchKernelGGL(copy_rows_2d_kernel<2>, dim3((uint32_t)M, gy), dim3(kThreads), 0,
                               (hipStream_t)stream, (const uint8_t*)x->data, (uint8_t*)y->data,
                               nb, x_ld_b, y_ld_b);
        } else {
            const uint32_t gy = row_grid_y(nb, kThreads * 4u, 32u);
            hipLaunchKernelGGL(copy_rows_2d_kernel<1>, dim3((uint32_t)M, gy), dim3(kThreads), 0,
                               (hipStream_t)stream, (const uint8_t*)x->data, (uint8_t*)y->data,
                               nb, x_ld_b, y_ld_b);
        }
        return hipGetLastError() == hipSuccess ? RAD_OK : V20_NO(RAD_E_DEVICE);
    }

    const int intp = (is_int_dt(x->dtype) && is_int_dt(y->dtype)) ? 1 : 0;
    const uint32_t gy = row_grid_y((uint32_t)n, kThreads * 4u, 32u);
    hipLaunchKernelGGL(cast_generic_kernel, dim3((uint32_t)M, gy), dim3(kThreads), 0,
                       (hipStream_t)stream, x->data, y->data, (uint32_t)n, (uint32_t)x_ld,
                       (uint32_t)y_ld, x->dtype, y->dtype, intp);
    return hipGetLastError() == hipSuccess ? RAD_OK : V20_NO(RAD_E_DEVICE);
}

/* ------------------------------------------------------------------ logit_softcap */
extern "C" int v20_rad_logit_softcap(const RadArgs* a, RadStream stream) {
    const RadTensor* x = v20_opt(a, 0);
    const RadTensor* y = v20_opt(a, 1);
    if (!x || !y) return V20_NO(RAD_E_INVAL);

    const bool leg_f32  = v20_is_f32(x) && v20_is_f32(y);
    const bool leg_bf16 = v20_is_bf16(x) && v20_is_bf16(y);
    if (!leg_f32 && !leg_bf16) return V20_NO(RAD_E_DTYPE);

    const float cap = (float)v20_getf(a, "cap", 30.0);
    if (!(cap > 0.0f) || !std::isfinite(cap)) return V20_NO(RAD_E_INVAL);

    const long long n = v20_geti_or(a, "n", default_row_width(y));
    if (n <= 0) return V20_NO(RAD_E_SHAPE);
    long long M = 0, Mx = 0;
    const long long y_ld = v20_rows_pitch(y, n, &M);
    const long long x_ld = v20_rows_pitch(x, n, &Mx);
    if (x_ld < 0 || y_ld < 0) return V20_NO(RAD_E_STRIDE);
    if (!row_count_ok(M) || Mx < M) return V20_NO(RAD_E_SHAPE);

    const uint32_t gy = row_grid_y((uint32_t)n, kThreads * 8u, 64u);
    if (leg_f32) {
        hipLaunchKernelGGL(logit_softcap_f32_kernel, dim3((uint32_t)M, gy), dim3(kThreads), 0,
                           (hipStream_t)stream, (const float*)x->data, (float*)y->data,
                           (uint32_t)n, cap, (uint32_t)x_ld, (uint32_t)y_ld);
    } else {
        hipLaunchKernelGGL(logit_softcap_bf16_kernel, dim3((uint32_t)M, gy), dim3(kThreads), 0,
                           (hipStream_t)stream, (const uint16_t*)x->data, (uint16_t*)y->data,
                           (uint32_t)n, cap, (uint32_t)x_ld, (uint32_t)y_ld);
    }
    return hipGetLastError() == hipSuccess ? RAD_OK : V20_NO(RAD_E_DEVICE);
}

/* ------------------------------------------------------------------ gather_rows_u8 */
extern "C" int v20_rad_gather_rows_u8(const RadArgs* a, RadStream stream) {
    const RadTensor* x   = v20_opt(a, 0);
    const RadTensor* idx = v20_opt(a, 1);
    const RadTensor* y   = v20_opt(a, 2);
    if (!x || !idx || !y) return V20_NO(RAD_E_INVAL);
    V20_NEED(dt_u8(x));
    V20_NEED(dt_i32(idx));
    V20_NEED(dt_u8(y));
    if (!v20_contig(idx)) return V20_NO(RAD_E_STRIDE);

    const long long n = v20_geti_or(a, "n", v20_dim(y, (int)y->rank - 1));
    if (n <= 0) return V20_NO(RAD_E_SHAPE);
    long long M = 0, src = 0;
    const long long y_ld = v20_rows_pitch(y, n, &M);
    const long long x_ld = v20_rows_pitch(x, n, &src);
    if (y_ld < 0 || x_ld < 0) return V20_NO(RAD_E_STRIDE);
    if (!row_count_ok(M) || src <= 0 || v20_numel(idx) < M) return V20_NO(RAD_E_SHAPE);

    return launch_gather_bytes(x->data, (const int32_t*)idx->data, y->data, (int)M,
                               (uint32_t)n, (int64_t)src, (uint32_t)x_ld, (uint32_t)y_ld,
                               (hipStream_t)stream);
}

/* ------------------------------------------------------------------ scatter_rows_u8 */
extern "C" int v20_rad_scatter_rows_u8(const RadArgs* a, RadStream stream) {
    const RadTensor* v   = v20_opt(a, 0);
    const RadTensor* idx = v20_opt(a, 1);
    const RadTensor* x   = v20_opt(a, 2);
    if (!v || !idx || !x) return V20_NO(RAD_E_INVAL);
    V20_NEED(dt_u8(v));
    V20_NEED(dt_i32(idx));
    V20_NEED(dt_u8(x));
    if (!v20_contig(idx)) return V20_NO(RAD_E_STRIDE);

    const long long n = v20_geti_or(a, "n", v20_dim(v, (int)v->rank - 1));
    if (n <= 0) return V20_NO(RAD_E_SHAPE);
    long long M = 0, dst = 0;
    const long long v_ld = v20_rows_pitch(v, n, &M);
    const long long x_ld = v20_rows_pitch(x, n, &dst);
    if (v_ld < 0 || x_ld < 0) return V20_NO(RAD_E_STRIDE);
    if (!row_count_ok(M) || dst <= 0 || v20_numel(idx) < M) return V20_NO(RAD_E_SHAPE);

    return launch_scatter_bytes(v->data, (const int32_t*)idx->data, x->data, (int)M,
                                (uint32_t)n, (int64_t)dst, (uint32_t)v_ld, (uint32_t)x_ld,
                                (hipStream_t)stream);
}

/* ------------------------------------------------------------------ gather_rows_bf16 */
extern "C" int v20_rad_gather_rows_bf16(const RadArgs* a, RadStream stream) {
    const RadTensor* x   = v20_opt(a, 0);
    const RadTensor* idx = v20_opt(a, 1);
    const RadTensor* y   = v20_opt(a, 2);
    if (!x || !idx || !y) return V20_NO(RAD_E_INVAL);
    V20_NEED(dt_bf16(x));
    V20_NEED(dt_i32(idx));
    V20_NEED(dt_bf16(y));
    if (!v20_contig(idx)) return V20_NO(RAD_E_STRIDE);

    const long long n = v20_geti_or(a, "n", v20_dim(y, (int)y->rank - 1));
    if (n <= 0) return V20_NO(RAD_E_SHAPE);
    long long M = 0, src = 0;
    const long long y_ld = v20_rows_pitch(y, n, &M);
    const long long x_ld = v20_rows_pitch(x, n, &src);
    if (y_ld < 0 || x_ld < 0) return V20_NO(RAD_E_STRIDE);
    if (!row_count_ok(M) || src <= 0 || v20_numel(idx) < M) return V20_NO(RAD_E_SHAPE);

    return launch_gather_bytes(x->data, (const int32_t*)idx->data, y->data, (int)M,
                               (uint32_t)(2 * n), (int64_t)src, (uint32_t)(2 * x_ld),
                               (uint32_t)(2 * y_ld), (hipStream_t)stream);
}

/* ------------------------------------------------------------------ rope */
extern "C" int v20_rad_rope(const RadArgs* a, RadStream stream) {
    const RadTensor* qkv = v20_opt(a, 0);
    const RadTensor* pos = v20_opt(a, 1);
    if (!qkv || !pos) return V20_NO(RAD_E_INVAL);
    V20_NEED(dt_bf16(qkv));
    V20_NEED(dt_i32(pos));
    if (pos->rank == 2 ? pos->stride[1] != 1 : pos->stride[0] != 1)
        return V20_NO(RAD_E_STRIDE);

    const long long head_dim  = v20_geti_or(a, "head_dim", 0);
    const long long n_head    = v20_geti_or(a, "n_head", 0);
    const long long n_head_kv = v20_geti_or(a, "n_head_kv", 0);
    const long long rot       = v20_geti_or(a, "rotary_dim", head_dim);
    if (head_dim <= 0 || (head_dim & 1) || n_head <= 0 || n_head_kv < 0)
        return V20_NO(RAD_E_SHAPE);
    if (rot <= 0 || rot > head_dim || (rot & 1)) return V20_NO(RAD_E_SHAPE);
    if (v20_geti_or(a, "rotary_offset", 0) != 0 || v20_geti_or(a, "inverse", 0) != 0)
        return V20_NO(RAD_E_UNSUPPORTED);

    const char* lad = v20_gets(a, "ladder");
    long long den = rot;
    if (lad) {
        if (!std::strcmp(lad, "head")) den = head_dim;
        else if (std::strcmp(lad, "rotary")) return V20_NO(RAD_E_UNSUPPORTED);
    }

    const char* mode_s = v20_gets(a, "mode");
    int gptj = 0, mc = 0;
    if (mode_s) {
        if (!std::strcmp(mode_s, "gptj")) gptj = 1;
        else if (!std::strcmp(mode_s, "mrope")) mc = 2;
        else if (!std::strcmp(mode_s, "imrope")) mc = 3;
        else if (!std::strcmp(mode_s, "axial")) mc = 4;
        else if (std::strcmp(mode_s, "neox")) return V20_NO(RAD_E_UNSUPPORTED);
    }

    int sec[3] = { 0, 0, 0 }, n_sec = 0;
    for (const char* v = v20_gets(a, "sections"); v && *v;) {
        char* e = nullptr;
        const long x = std::strtol(v, &e, 10);
        if (e == v) break;
        if (x <= 0 || n_sec >= 3) return V20_NO(RAD_E_SHAPE);
        sec[n_sec++] = (int)x;
        v = e;
    }

    const long long row_w = (n_head + 2 * n_head_kv) * head_dim;
    long long M = 0;
    const long long pitch = v20_rows_pitch(qkv, row_w, &M);
    if (pitch < 0) return V20_NO(RAD_E_STRIDE);

    const bool multi = pos->rank >= 2;
    const long long Mp = multi ? pos->shape[1] : v20_numel(pos);
    if (!row_count_ok(Mp) || M < Mp) return V20_NO(RAD_E_SHAPE);

    uint32_t plane = 0;
    if (multi) {
        if (!mc || n_sec == 0) return V20_NO(RAD_E_SHAPE);
        if (pos->shape[0] < (mc == 3 ? 3 : n_sec)) return V20_NO(RAD_E_SHAPE);
        if (mc == 3 && n_sec != 3) return V20_NO(RAD_E_SHAPE);
        if (mc != 3) {
            int tot = 0;
            for (int c = 0; c < n_sec; ++c) tot += sec[c];
            if (tot != (int)(rot / 2)) return V20_NO(RAD_E_SHAPE);
        }
        plane = (uint32_t)(pos->stride[0] >= pos->shape[1] ? pos->stride[0] : pos->shape[1]);
    }

    const float theta  = (float)v20_getf(a, "theta", 10000.0);
    const float rscale = (float)v20_getf(a, "scale", 1.0);
    if (!(theta > 0.0f) || !std::isfinite(theta)) return V20_NO(RAD_E_INVAL);

    const RadYarn yarn = rad_yarn_args(a);
    if (!rad_yarn_valid(yarn)) return V20_NO(RAD_E_INVAL);
    if (yarn.factor != 0.0f && (mc == 4 || rscale != 1.0f)) return V20_NO(RAD_E_UNSUPPORTED);

    const RadLlama3 l3 = rad_llama3_args(a);
    if (!rad_llama3_valid(l3) || (l3.factor != 0.0f && yarn.factor != 0.0f))
        return V20_NO(RAD_E_INVAL);
    if (l3.factor != 0.0f && (mc == 4 || multi)) return V20_NO(RAD_E_UNSUPPORTED);

    /* Proportional ladder ("head") under NeoX: pair (i, i + head_dim/2), zero freq past rot/2. */
    long long rot_l = rot;
    const long long nfreq = rot / 2;
    if (den == head_dim && rot < head_dim && !multi && !gptj && mc == 0)
        rot_l = head_dim;

    const uint32_t n_rope_heads = (uint32_t)(n_head + n_head_kv);
    const uint32_t half = (uint32_t)(rot_l / 2);

    if (Mp >= 32 && n_rope_heads >= 4u && half <= kThreads) {
        const uint32_t rpb = kThreads / half;
        const dim3 grid(((uint32_t)Mp + rpb - 1u) / rpb);
        hipLaunchKernelGGL(rope_prefill_kernel, grid, dim3(kThreads), 0, (hipStream_t)stream,
                           (uint16_t*)qkv->data, (const int32_t*)pos->data, (uint32_t)Mp,
                           (uint32_t)head_dim, n_rope_heads, (uint32_t)rot_l, (uint32_t)nfreq,
                           (uint32_t)den, gptj, theta, rscale, (uint32_t)pitch, mc,
                           sec[0], sec[1], sec[2], n_sec, plane, yarn, l3);
    } else {
        const uint32_t pairs = n_rope_heads * half;
        const uint32_t gy = (pairs + kThreads - 1u) / kThreads;
        hipLaunchKernelGGL(rope_decode_kernel, dim3((uint32_t)Mp, gy), dim3(kThreads), 0,
                           (hipStream_t)stream, (uint16_t*)qkv->data, (const int32_t*)pos->data,
                           (uint32_t)head_dim, n_rope_heads, (uint32_t)rot_l, (uint32_t)nfreq,
                           (uint32_t)den, gptj, theta, rscale, (uint32_t)pitch, mc,
                           sec[0], sec[1], sec[2], n_sec, plane, yarn, l3);
    }
    return hipGetLastError() == hipSuccess ? RAD_OK : V20_NO(RAD_E_DEVICE);
}

/* ------------------------------------------------------------------ kv_store */
extern "C" int v20_rad_kv_store(const RadArgs* a, RadStream stream) {
    const RadTensor* k  = v20_opt(a, 0);
    const RadTensor* v  = v20_opt(a, 1);
    const RadTensor* sm = v20_opt(a, 2);
    const RadTensor* kv = v20_opt(a, 3);
    if (!k || !v || !sm || !kv) return V20_NO(RAD_E_INVAL);
    V20_NEED(dt_bf16(k));
    V20_NEED(dt_bf16(v));
    V20_NEED(dt_i32(sm));
    if (!v20_contig(sm)) return V20_NO(RAD_E_STRIDE);

    const bool is_i8   = v20_is_i8(kv);
    const bool is_bf16 = v20_is_bf16(kv);
    if (!is_i8 && !is_bf16) return V20_NO(RAD_E_DTYPE);

    if (kv->rank != 4 || kv->stride[3] != 1) return V20_NO(RAD_E_SHAPE);
    const long long head_dim   = v20_geti_or(a, "head_dim", v20_dim(k, (int)k->rank - 1));
    const long long block_size = v20_geti_or(a, "block_size", kv->shape[2]);
    const long long kv_heads   = v20_geti_or(a, "n_head_kv", kv->shape[1]);
    if (head_dim <= 0 || block_size <= 0 || kv_heads <= 0) return V20_NO(RAD_E_SHAPE);
    if (kv->shape[1] != kv_heads || kv->shape[2] != block_size) return V20_NO(RAD_E_SHAPE);
    if (is_i8) {
        if (kv->shape[3] != 2 * head_dim + 4 || (head_dim & 3)) return V20_NO(RAD_E_SHAPE);
    } else {
        if (kv->shape[3] < 2 * head_dim) return V20_NO(RAD_E_SHAPE);
    }

    const long long n_blocks = kv->shape[0];
    if (n_blocks <= 0) return V20_NO(RAD_E_SHAPE);

    const long long lane_w = kv_heads * head_dim;
    long long Mk = 0, Mv = 0;
    const long long k_ld = v20_rows_pitch(k, lane_w, &Mk);
    const long long v_ld = v20_rows_pitch(v, lane_w, &Mv);
    if (k_ld < 0 || v_ld < 0) return V20_NO(RAD_E_STRIDE);

    const long long T = v20_numel(sm);
    if (!row_count_ok(T) || Mk < T || Mv < T) return V20_NO(RAD_E_SHAPE);

    const int64_t sb = kv->stride[0];
    const int64_t sh = kv->stride[1];
    const int64_t so = kv->stride[2];

    if (is_i8) {
        if (head_dim <= 512) {
            hipLaunchKernelGGL(kv_store_i8_wave_kernel,
                               dim3((uint32_t)T, (uint32_t)kv_heads), dim3(kWave), 0,
                               (hipStream_t)stream, (const uint16_t*)k->data,
                               (const uint16_t*)v->data, (const int32_t*)sm->data,
                               (int8_t*)kv->data, (uint32_t)head_dim, (uint32_t)block_size,
                               (uint32_t)n_blocks, (uint32_t)k_ld, (uint32_t)v_ld, sb, sh, so);
        } else {
            hipLaunchKernelGGL(kv_store_i8_wide_kernel,
                               dim3((uint32_t)T, (uint32_t)kv_heads), dim3(kWave), 0,
                               (hipStream_t)stream, (const uint16_t*)k->data,
                               (const uint16_t*)v->data, (const int32_t*)sm->data,
                               (int8_t*)kv->data, (uint32_t)head_dim, (uint32_t)block_size,
                               (uint32_t)n_blocks, (uint32_t)k_ld, (uint32_t)v_ld, sb, sh, so);
        }
    } else {
        hipLaunchKernelGGL(kv_store_bf16_kernel, dim3((uint32_t)T), dim3(kThreads), 0,
                           (hipStream_t)stream, (const uint16_t*)k->data,
                           (const uint16_t*)v->data, (const int32_t*)sm->data,
                           (uint16_t*)kv->data, (uint32_t)head_dim, (uint32_t)kv_heads,
                           (uint32_t)block_size, (uint32_t)n_blocks, (uint32_t)k_ld,
                           (uint32_t)v_ld, sb, sh, so);
    }
    return hipGetLastError() == hipSuccess ? RAD_OK : V20_NO(RAD_E_DEVICE);
}

/* ------------------------------------------------------------------ silu_mul */
extern "C" int v20_rad_silu_mul(const RadArgs* a, RadStream stream) {
    const RadTensor* gu = v20_opt(a, 0);
    const RadTensor* y  = v20_opt(a, 1);
    if (!gu || !y) return V20_NO(RAD_E_INVAL);
    V20_NEED(dt_bf16(gu));
    V20_NEED(dt_bf16(y));

    const long long n = v20_geti_or(a, "n", v20_dim(y, (int)y->rank - 1));
    if (n <= 0) return V20_NO(RAD_E_SHAPE);
    long long M = 0, Mg = 0;
    const long long y_ld  = v20_rows_pitch(y, n, &M);
    const long long gu_ld = v20_rows_pitch(gu, 2 * n, &Mg);
    if (y_ld < 0 || gu_ld < 0) return V20_NO(RAD_E_STRIDE);
    if (!row_count_ok(M) || Mg < M) return V20_NO(RAD_E_SHAPE);

    const bool pair = ((n & 1) == 0) && ((gu_ld & 1) == 0) && ((y_ld & 1) == 0) &&
                      v20_aligned(gu->data, 4) && v20_aligned(y->data, 4);
    const uint32_t gy = row_grid_y((uint32_t)n, kThreads * (pair ? 4u : 2u), 32u);
    if (pair) {
        hipLaunchKernelGGL(silu_mul_bf16_kernel<1>, dim3((uint32_t)M, gy), dim3(kThreads), 0,
                           (hipStream_t)stream, (const uint16_t*)gu->data, (uint16_t*)y->data,
                           (uint32_t)n, (uint32_t)gu_ld, (uint32_t)y_ld);
    } else {
        hipLaunchKernelGGL(silu_mul_bf16_kernel<0>, dim3((uint32_t)M, gy), dim3(kThreads), 0,
                           (hipStream_t)stream, (const uint16_t*)gu->data, (uint16_t*)y->data,
                           (uint32_t)n, (uint32_t)gu_ld, (uint32_t)y_ld);
    }
    return hipGetLastError() == hipSuccess ? RAD_OK : V20_NO(RAD_E_DEVICE);
}


/* ------------------------------------------------------------------ rope_table */
__global__ __launch_bounds__(kWave) void v20_rope_table_kernel(
    const void* __restrict__ pos, void* __restrict__ cs, int64_t rows, int rot, int den,
    float theta, float rscale, int cs_f32, int pos_i64, RadYarn yarn) {
    const int m = (int)blockIdx.x;
    const int64_t pp = pos_i64 ? ((const int64_t*)pos)[m] : (int64_t)((const int32_t*)pos)[m];
    if (pp < 0 || pp >= rows) return;
    const int half = rot >> 1;
    const float p = (float)pp / (rscale != 0.0f ? rscale : 1.0f);
    const size_t o = (size_t)pp * (size_t)rot;
    for (int i = (int)threadIdx.x; i < half; i += kWave) {
        const float inv = yarn.frequency(1.0f / (float)pow((double)theta, (double)((float)(2 * i) / (float)den)), i);
        float c, s;
        sincosf(p * inv, &s, &c);
        if (yarn.factor != 0.0f) { c *= yarn.magnitude; s *= yarn.magnitude; }
        if (cs_f32) {
            ((float*)cs)[o + i]        = c;
            ((float*)cs)[o + half + i] = s;
        } else {
            ((uint16_t*)cs)[o + i]        = f32_to_bf16(c);
            ((uint16_t*)cs)[o + half + i] = f32_to_bf16(s);
        }
    }
}

extern "C" int v20_rad_rope_table(const RadArgs* a, RadStream stream) {
    const RadTensor* po = v20_opt(a, 0);
    const RadTensor* cs = v20_opt(a, 1);
    if (!po || !cs) return V20_NO(RAD_E_INVAL);
    if (!v20_contig(po) || !v20_contig(cs)) return V20_NO(RAD_E_STRIDE);
    if (!v20_is_f32(cs) && !v20_is_bf16(cs)) return V20_NO(RAD_E_DTYPE);
    if (po->dtype != RAD_I32 && po->dtype != RAD_I64) return V20_NO(RAD_E_DTYPE);

    const long long M   = v20_numel(po);
    const long long rot = v20_geti_or(a, "rot", 0);
    if (M < 1 || rot < 2 || (rot & 1)) return V20_NO(RAD_E_SHAPE);
    if ((v20_numel(cs) % rot) != 0) return V20_NO(RAD_E_SHAPE);

    const long long head_dim = v20_geti_or(a, "head_dim", 0);
    const char* lad = v20_gets(a, "ladder");
    long long den = rot;
    if (lad) {
        if (std::strcmp(lad, "head") == 0) {
            if (head_dim <= 0) return V20_NO(RAD_E_SHAPE);
            den = head_dim;
        } else if (std::strcmp(lad, "rotary") != 0) {
            return V20_NO(RAD_E_UNSUPPORTED);
        }
    }

    const float theta  = (float)v20_getf(a, "theta", 10000.0);
    const float rscale = (float)v20_getf(a, "scale", 1.0);
    const RadYarn yarn = rad_yarn_args(a);
    if (!rad_yarn_valid(yarn) || (yarn.factor != 0.0f && rscale != 1.0f)) return V20_NO(RAD_E_INVAL);

    hipLaunchKernelGGL(v20_rope_table_kernel, dim3((uint32_t)M), dim3(kWave), 0,
                       (hipStream_t)stream, v20_p(po), v20_wp(cs),
                       (int64_t)(v20_numel(cs) / rot), (int)rot, (int)den, theta, rscale,
                       v20_is_f32(cs) ? 1 : 0, po->dtype == RAD_I64 ? 1 : 0, yarn);
    return hipGetLastError() == hipSuccess ? RAD_OK : V20_NO(RAD_E_DEVICE);
}