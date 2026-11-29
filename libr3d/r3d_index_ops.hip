/* r3d_index_ops.hip -- integer index sequences on the card: iota's arithmetic range over i32
 * elements (start + i * step, positions restarting every `period`), so a model's fixed layout is
 * described without a host fill. Bit-identical to libref's ref_iota. */

#include <hip/hip_runtime.h>

#include "r3d.h"
#include "r3d_args.h"
#include "r3d_launch.h"

#include <cstdint>

namespace {

constexpr int kT = 256;
inline unsigned blocks_for(int64_t n) { return (unsigned)((n + kT - 1) / kT); }
inline int st_of(hipError_t e) { return e == hipSuccess ? RAD_OK : R3D_NO(RAD_E_DEVICE); }
inline bool is_i32(const RadTensor* t) { return t && t->dtype == RAD_I32; }

// y[i] = start + i step, or with `period` > 0 start + (i % period) step: positions that restart
// every `period` rows.
__global__ __launch_bounds__(kT) void iota_kernel(int* __restrict__ y, int n, int start, int step,
                                                  int period) {
    const int i = blockIdx.x * kT + threadIdx.x;
    if (i < n) y[i] = start + (period > 0 ? i % period : i) * step;
}
}  // namespace

extern "C" int r3d_rad_iota(const RadArgs* a, RadStream s) {
    const RadTensor* y = r3d_opt(a, 0);
    if (!y) return R3D_NO(RAD_E_INVAL);
    if (!is_i32(y)) return R3D_NO(RAD_E_DTYPE);
    if (!r3d_contig(y)) return R3D_NO(RAD_E_STRIDE);
    const long long n = r3d_numel(y), period = r3d_geti_or(a, "period", 0);
    if (n <= 0 || period < 0) return R3D_NO(RAD_E_SHAPE);
    R3D_KLAUNCH(iota_kernel, dim3(blocks_for(n)), dim3(kT), (hipStream_t)s, (int*)y->data,
                       (int)n, (int)r3d_geti_or(a, "start", 0), (int)r3d_geti_or(a, "step", 1),
                       (int)period);
    return st_of(hipGetLastError());
}

