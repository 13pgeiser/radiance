/* exl3dense.hip -- the plugin-side launch adapter for the exl3_dequant_bf16 device kernel.
 *
 * The kernel itself is exl3dense_kernel.hip.h so the standalone device test runs the same
 * instructions. This file only validates RadArgs through exl3dense_args and sizes the grid: one
 * workgroup per 128x128 output tile.
 */
#include <hip/hip_runtime.h>

#include "exl3dense.h"
#include "exl3dense_kernel.hip.h"

int exl3dense_device_launch(const RadArgs* a, RadStream stream) {
    Exl3DenseCall c{};
    const int rc = exl3dense_args(a, &c);
    if (rc != RAD_OK) return rc;
    if (c.N > 0x7FFFFFFF || c.K > 0x7FFFFFFF) return RAD_E_SHAPE;
    const unsigned gx = (unsigned)(c.N / 128), gy = (unsigned)(c.K / 128);
    if (gx == 0 || gy == 0 || gx > 65535 || gy > 65535) return RAD_E_SHAPE;
    hipLaunchKernelGGL(exl3dense_kernel::exl3_dequant_kernel, dim3(gx, gy), dim3(128), 0,
                       (hipStream_t)stream, c.codes, (long long)c.codes_row_bytes, c.suh, c.svh,
                       c.suh1, c.y, (long long)c.N, (long long)c.K, c.bits, c.codebook);
    return RAD_OK;
}
