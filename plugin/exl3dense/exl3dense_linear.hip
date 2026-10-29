/* exl3dense_linear.hip -- the plugin-side launch adapters for exl3_dense.
 *
 * Two rows, two bands, one kernel: the decode band picks the smallest MT in {1,2,4,8,16} that holds
 * the pass's row count, the prefill band tiles the rows in 32s. Both validate RadArgs through the
 * same exl3dense_linear_args, so they refuse the same things. A row count above the decode band's
 * tile is tiled too (grid.y), because the band's `M` is a capacity and not the row count: a step
 * can issue more rows than the band's bound. The weight is one pointer per plane (codes, suh,
 * svh), each read where the container stores it.
 */
#include <hip/hip_runtime.h>

#include "exl3dense_linear.h"
#include "exl3dense_linear_kernel.hip.h"

namespace {

/* The launch both bands share, at a given row tile. */
template <int MT>
int launch_tile(const Exl3LinearCall& c, hipStream_t stream) {
    const unsigned gx = (unsigned)(c.N / 128);
    const long long tiles = (c.M + MT - 1) / MT;
    if (gx == 0 || gx > 65535 || tiles <= 0 || tiles > 65535) return RAD_E_SHAPE;
    hipLaunchKernelGGL(exl3dense_kernel::exl3_linear_kernel<MT>,
                       dim3(gx, (unsigned)tiles), dim3(128), 0, stream,
                       c.codes, (long long)(c.N / 16), c.suh, c.svh,
                       (const unsigned short*)c.a, c.a_dtype == RAD_BF16, (long long)c.a_pitch,
                       (void*)c.y, c.y_f32, (long long)c.y_pitch, (long long)c.M, (long long)c.N,
                       (long long)c.K, c.bits, c.codebook);
    return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}

}  /* namespace */

int exl3dense_linear_decode_launch(const RadArgs* a, RadStream stream) {
    Exl3LinearCall c{};
    const int rc = exl3dense_linear_args(a, &c);
    if (rc != RAD_OK) return rc;
    /* No bound on the rows here: `M` is the band's capacity, the rows are the operands', and a
     * step may carry more of them than the band's bound (see exl3dense_linear_args). The ladder's
     * last step tiles them, so nothing above MT rows is refused. */
    hipStream_t s = (hipStream_t)stream;
    if (c.M <= 1)  return launch_tile<1>(c, s);
    if (c.M <= 2)  return launch_tile<2>(c, s);
    if (c.M <= 4)  return launch_tile<4>(c, s);
    if (c.M <= 8)  return launch_tile<8>(c, s);
    return launch_tile<EXL3DENSE_LINEAR_DECODE_M>(c, s);
}

int exl3dense_linear_prefill_launch(const RadArgs* a, RadStream stream) {
    Exl3LinearCall c{};
    const int rc = exl3dense_linear_args(a, &c);
    if (rc != RAD_OK) return rc;
    return launch_tile<EXL3DENSE_LINEAR_PREFILL_M>(c, (hipStream_t)stream);
}
