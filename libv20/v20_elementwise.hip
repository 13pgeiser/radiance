/* v20_elementwise.hip -- elementwise utility kernels for Vega 20 (MI60, gfx906, wave64).
 *
 * Exports:
 *   - v20_fill(const RadArgs*, RadStream)
 */
#include "v20_plugin.h"
#include "v20_args.h"
#include "v20_common.h"

#include <cstdint>
#include <cstring>

namespace {

constexpr uint32_t kFillThreads = 256; /* 4 wave64s */

static inline uint32_t fill_grid_y(uint32_t n_units, uint32_t units_per_blk, uint32_t max_y = 64u) {
    uint32_t b = (n_units + units_per_blk - 1u) / units_per_blk;
    if (b < 1u) b = 1u;
    if (b > max_y) b = max_y;
    return b;
}

template <typename T>
__global__ __launch_bounds__(kFillThreads) void v20_fill_kernel(
    T* __restrict__ y, uint32_t n, uint32_t y_ld, T v) {
    T* __restrict__ yr = y + (size_t)blockIdx.x * (size_t)y_ld;
    const uint32_t stride = gridDim.y * kFillThreads;
    for (uint32_t i = blockIdx.y * kFillThreads + threadIdx.x; i < n; i += stride)
        yr[i] = v;
}

}  /* namespace */

/* ================================================================== exported entry points */

extern "C" int v20_fill(const RadArgs* a, RadStream stream) {
    if (!a) return V20_NO(RAD_E_INVAL);
    const RadTensor* y = v20_opt(a, 0);
    if (!y || !y->data) return V20_NO(RAD_E_INVAL);
    if (y->dtype != RAD_BF16 && y->dtype != RAD_F32) return V20_NO(RAD_E_DTYPE);

    const char* dt = v20_gets(a, "dtype");
    if (dt) {
        if (std::strcmp(dt, "bf16") == 0) {
            if (y->dtype != RAD_BF16) return V20_NO(RAD_E_DTYPE);
        } else if (std::strcmp(dt, "f32") == 0) {
            if (y->dtype != RAD_F32) return V20_NO(RAD_E_DTYPE);
        } else {
            return V20_NO(RAD_E_DTYPE);
        }
    }

    const long long n = v20_geti_or(a, "n", v20_dim(y, (int)y->rank - 1));
    if (n <= 0 || n > 0x7fffffffLL) return V20_NO(RAD_E_SHAPE);

    long long M = 0;
    const long long y_ld = v20_rows_pitch(y, n, &M);
    if (y_ld < 0 || y_ld > 0x7fffffffLL) return V20_NO(RAD_E_STRIDE);
    if (M <= 0 || M > 0x7fffffffLL) return V20_NO(RAD_E_SHAPE);

    const float val = (float)v20_getf(a, "value", 0.0);
    const hipStream_t hs = (hipStream_t)stream;

    if (y->dtype == RAD_F32) {
        const uint32_t bits = bits_of(val);
        const uint32_t gy = fill_grid_y((uint32_t)n, kFillThreads * 4u);
        hipLaunchKernelGGL(v20_fill_kernel<uint32_t>, dim3((uint32_t)M, gy), dim3(kFillThreads),
                           0, hs, (uint32_t*)v20_wp(y), (uint32_t)n, (uint32_t)y_ld, bits);
    } else {
        const uint16_t b16 = f32_to_bf16(val);
        if (((n & 1) == 0) && ((y_ld & 1) == 0) && v20_aligned(y->data, 4)) {
            const uint32_t pair = (uint32_t)b16 | ((uint32_t)b16 << 16);
            const uint32_t n2   = (uint32_t)(n >> 1);
            const uint32_t ld2  = (uint32_t)(y_ld >> 1);
            const uint32_t gy   = fill_grid_y(n2, kFillThreads * 4u);
            hipLaunchKernelGGL(v20_fill_kernel<uint32_t>, dim3((uint32_t)M, gy),
                               dim3(kFillThreads), 0, hs, (uint32_t*)v20_wp(y), n2, ld2, pair);
        } else {
            const uint32_t gy = fill_grid_y((uint32_t)n, kFillThreads * 4u);
            hipLaunchKernelGGL(v20_fill_kernel<uint16_t>, dim3((uint32_t)M, gy),
                               dim3(kFillThreads), 0, hs, (uint16_t*)v20_wp(y), (uint32_t)n,
                               (uint32_t)y_ld, b16);
        }
    }

    return hipGetLastError() == hipSuccess ? RAD_OK : V20_NO(RAD_E_DEVICE);
}
