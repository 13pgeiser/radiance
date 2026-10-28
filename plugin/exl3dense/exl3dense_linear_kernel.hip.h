/* exl3dense_linear_kernel.hip.h -- the device implementation of exl3_linear.
 *
 * Shared by the plugin's launch adapter (exl3dense_linear.hip) and the standalone device test, so
 * the test runs exactly the instructions the plugin serves.
 *
 * One workgroup per (128 output rows, MT activation rows), MT the band's row tile. It is the same
 * workgroup the dequant kernel uses, with the GEMM in place of the decode's store: per 128-column
 * k-block it decodes the 64 trellis tiles into fp16 W_hat in LDS (exl3_decode_what_rows' gather),
 * rotates MT activation rows into f16 (step 1), and accumulates this thread's output column over
 * k ascending in f32 (step 2). The n-Hadamard, svh and the one f16 store follow the k loop
 * (step 3). Both Hadamards are the 128-block rotation, so no workgroup needs a neighbour: the tile
 * is exactly one block of each.
 *
 * The decode band (M <= 16) runs MT = the smallest of 1, 2, 4, 8, 16 that holds M -- a decode step
 * pays for its own rows, not for a full tile. The prefill band runs MT = 32 over a grid.y of row
 * tiles. Both accumulate in the same order, so the two bands give the same bits for the same
 * operands (the device test checks this at the boundary).
 *
 * The prologue rotates rows one at a time through one shared 128-vector: a prefill block therefore
 * repeats the rotation of its MT rows for every N tile. That is the decode-side arithmetic
 * restated, not a second spelling, and it is the first thing to optimise if the op is ever tuned.
 *
 * No hostcall, no dynamic stack, no dynamic LDS, no host synchronisation. Static LDS is 32 KiB of
 * W_hat + MT*256 B of rotated activation + 512 B of rotation vector + 256 B of tile symbols.
 */
#ifndef EXL3DENSE_LINEAR_KERNEL_HIP_H
#define EXL3DENSE_LINEAR_KERNEL_HIP_H

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#include "exl3dense.h"
#include "exl3dense_linear.h"
#include "exl3dense_device.hip.h"

namespace exl3dense_kernel {

/* One (128 output rows x MT activation rows) tile, over the whole K. */
template <int MT>
__global__ __launch_bounds__(128) void exl3_linear_kernel(
    const unsigned char* __restrict__ codes, long long codes_rb,
    const unsigned short* __restrict__ suh, const unsigned short* __restrict__ suh1,
    const unsigned short* __restrict__ svh, const unsigned short* __restrict__ a, int a_bf16,
    long long a_pitch, unsigned short* __restrict__ y, int y_bf16, int y_f32, long long M,
    long long N, long long K, int bits, int codebook) {
    __shared__ unsigned short what[128 * 128];
    __shared__ unsigned char  sym[EXL3_TILE_POS];
    __shared__ unsigned short xr[MT * 128];
    __shared__ float          col[128];

    const int tid = (int)threadIdx.x;
    const long long n0 = (long long)blockIdx.x * 128;
    const long long m0 = (long long)blockIdx.y * MT;
    const long long left = M - m0;
    const int mr = (int)(left < MT ? left : MT);
    /* suh1 is the stacked gate_up's up half and N % 256 when present, so N/2 is a block edge. */
    const unsigned short* su = (suh1 && n0 >= N / 2) ? suh1 : suh;

    float acc[MT];
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    for (long long k0 = 0; k0 < K; k0 += 128) {
        decode_what_block(codes, codes_rb, bits, codebook, n0, k0, sym, what);

        /* step 1: x[m][k] = f16(had128(f16(a[m][k] * s[k]))) for this block's rows */
        for (int m = 0; m < mr; ++m) {
            const unsigned short* arow = a + (m0 + m) * a_pitch + k0;
            const float av = a_bf16 ? bf16_to_float(arow[tid]) : half_to_float(arow[tid]);
            col[tid] = half_to_float(f32_to_f16(av * half_to_float(su[k0 + tid])));
            __syncthreads();
            had128_shared(col, tid);                 /* ends with the scale and a barrier */
            xr[m * 128 + tid] = f32_to_f16(col[tid]);
        }
        /* Every row's last store is past had128_shared's barrier, so the GEMM below needs one of
         * its own: without it a thread can read a row another has not written yet. */
        __syncthreads();

        /* step 2: acc[m] += sum over this block's k, ascending, fp32, no FMA */
        const unsigned short* w = what + tid * 128;
        for (int m = 0; m < mr; ++m) {
            const unsigned short* x = xr + m * 128;
            float s = acc[m];
            for (int k = 0; k < 128; ++k) s = s + half_to_float(x[k]) * half_to_float(w[k]);
            acc[m] = s;
        }
        /* The next block's sym fill is the barrier that protects `what` and `xr` from this pass. */
    }

    /* step 3: one n-Hadamard, x svh, one rounding (f16 or bf16 per the y buffer's dtype) */
    for (int m = 0; m < mr; ++m) {
        col[tid] = acc[m];
        __syncthreads();
        had128_shared(col, tid);
        float v = col[tid] * half_to_float(svh[n0 + tid]);
        if (y_f32) ((float*)y)[(m0 + m) * N + n0 + tid] = v;
        else y[(m0 + m) * N + n0 + tid] = y_bf16 ? f32_to_bf16(v) : f32_to_f16(v);
    }
}

}  /* namespace exl3dense_kernel */

#endif  /* EXL3DENSE_LINEAR_KERNEL_HIP_H */
