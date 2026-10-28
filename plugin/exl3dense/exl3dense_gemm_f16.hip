/* exl3dense_gemm_f16.hip -- the gfx1201 row of exl3dense_gemm_f16.
 *
 * One workgroup a row, 128 threads over the row's N output columns, each thread walking its
 * column's K ascending in one fp32 accumulator: no tile, no k-block, no shared memory. The
 * projection is 48x5120 -- small enough that the shape worth stating is only that a row is the unit
 * and that `M` is a capacity, so the grid comes from the rows the operands carry.
 *
 * The accumulation is exl3dense_linear_ref.cpp's: `s = s + a * w` over k ascending with
 * -ffp-contract=off, plus the integer RNE store, so the host reference and this row are bit-exact.
 */
#include <hip/hip_runtime.h>

#include "exl3dense_gemm_f16.h"
#include "exl3dense_device.hip.h"   /* bf16_to_float, half_to_float, f32_to_bf16 */

namespace {

__global__ __launch_bounds__(128) void gemm_f16_kernel(
    const unsigned short* __restrict__ a, long long a_pitch,
    const unsigned short* __restrict__ w,
    void* __restrict__ y, int y_f32, long long y_pitch,
    long long N, long long K) {
    const long long m = blockIdx.x;
    const unsigned short* arow = a + m * a_pitch;
    for (long long n = threadIdx.x; n < N; n += blockDim.x) {
        const unsigned short* wrow = w + n * K;
        float s = 0.0f;
        for (long long k = 0; k < K; ++k)
            s = s + exl3dense_kernel::bf16_to_float(arow[k]) *
                        exl3dense_kernel::half_to_float(wrow[k]);
        const long long at = m * y_pitch + n;
        if (y_f32) ((float*)y)[at] = s;
        else       ((unsigned short*)y)[at] = exl3dense_kernel::f32_to_bf16(s);
    }
}

}  /* namespace */

int exl3dense_gemm_f16_device_launch(const RadArgs* a, RadStream stream) {
    Exl3GemmF16Call c{};
    const int rc = exl3dense_gemm_f16_args(a, &c);
    if (rc != RAD_OK) return rc;
    if (c.rows > 65535 || c.N > 0x7FFFFFFF || c.K > 0x7FFFFFFF) return RAD_E_SHAPE;
    hipLaunchKernelGGL(gemm_f16_kernel, dim3((unsigned)c.rows), dim3(128), 0,
                       (hipStream_t)stream, (const unsigned short*)c.a, (long long)c.a_pitch,
                       (const unsigned short*)c.w, c.y, c.y_f32, (long long)c.y_pitch,
                       (long long)c.N, (long long)c.K);
    return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}
