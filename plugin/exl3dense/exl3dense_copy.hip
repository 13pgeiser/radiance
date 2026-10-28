/* exl3dense_copy.hip -- the gfx1201 row of exl3dense_copy_cols.
 *
 * One workgroup a row, 128 threads sweeping the row's N elements: it is a copy, so the only thing
 * worth saying about the shape is that a row is the unit (no tile, no band split) and that the
 * destination's pitch and column offset come from the operands. `M` is a capacity, so the grid is
 * built from the rows the operands carry.
 */
#include <hip/hip_runtime.h>

#include "exl3dense_copy.h"
#include "exl3dense_device.hip.h"   /* f32_to_bf16: the same integer RNE the linear rows store with */

namespace {

__global__ __launch_bounds__(128) void copy_cols_kernel(
    const void* __restrict__ src, int src_f32, long long src_pitch,
    unsigned short* __restrict__ dst, long long dst_pitch, long long dst_col, long long N) {
    const long long m = blockIdx.x;
    unsigned short* d = dst + m * dst_pitch + dst_col;
    if (src_f32) {
        const float* s = (const float*)src + m * src_pitch;
        for (long long n = threadIdx.x; n < N; n += blockDim.x) d[n] = exl3dense_kernel::f32_to_bf16(s[n]);
    } else {
        const unsigned short* s = (const unsigned short*)src + m * src_pitch;
        for (long long n = threadIdx.x; n < N; n += blockDim.x) d[n] = s[n];
    }
}

}  /* namespace */

int exl3dense_copy_device_launch(const RadArgs* a, RadStream stream) {
    Exl3CopyCall c{};
    const int rc = exl3dense_copy_args(a, &c);
    if (rc != RAD_OK) return rc;
    if (c.rows > 65535 || c.N > 0x7FFFFFFF) return RAD_E_SHAPE;
    hipLaunchKernelGGL(copy_cols_kernel, dim3((unsigned)c.rows), dim3(128), 0,
                       (hipStream_t)stream, c.src, c.src_f32, (long long)c.src_pitch, c.y,
                       (long long)c.dst_pitch, (long long)c.dst_col, (long long)c.N);
    return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}
