/* exl3dense_kernel.hip.h -- the device implementation of exl3_dequant_bf16.
 *
 * Shared by the plugin's launch adapter (exl3dense.hip) and the standalone device test
 * (tests/gpu_vector_test.hip), so the test runs exactly the instructions the plugin serves.
 *
 * One workgroup per 128x128 output tile. That tile is exactly the unit the arithmetic decomposes
 * into: the k-Hadamard is block-diagonal over 128 columns, and the n-Hadamard is block-diagonal
 * over 128 rows, so no workgroup needs a neighbour's data.
 *
 * Phase 1 decodes the 64 16x16 trellis tiles of the block into fp16 W_hat in LDS, using the
 * canonical codes plane exactly as exl3_decode.c does (MSB-first state windows, codebook value
 * one rounding). Phase 2 gives each thread one output row: Hadamard over k in f32, x suh (or
 * suh1 for a stacked gate_up's up half), then the column Hadamard through one shared 128-vector
 * per column, x svh, and one bf16 RNE store. The stage order and the (float)(1/sqrt(128)) scale
 * are exl3_had128's.
 *
 * No hostcall, no dynamic stack, no dynamic LDS, no host synchronisation. Static LDS is 32 KiB for
 * W_hat + 512 B for the column vector + 256 B of tile symbols.
 */
#ifndef EXL3DENSE_KERNEL_HIP_H
#define EXL3DENSE_KERNEL_HIP_H

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#include "exl3dense.h"
#include "exl3dense_device.hip.h"

namespace exl3dense_kernel {

__global__ __launch_bounds__(128) void exl3_dequant_kernel(
    const unsigned char* __restrict__ codes, long long code_row_bytes,
    const unsigned short* __restrict__ suh, const unsigned short* __restrict__ svh,
    const unsigned short* __restrict__ suh1, unsigned short* __restrict__ y,
    long long N, long long K, int bits, int codebook) {
    __shared__ unsigned short what[128 * 128];
    __shared__ unsigned char  sym[EXL3_TILE_POS];
    __shared__ float          col[128];

    const int tid = (int)threadIdx.x;
    const long long n0 = (long long)blockIdx.x * 128;
    const long long k0 = (long long)blockIdx.y * 128;

    /* ---- phase 1: the 64 trellis tiles -> W_hat fp16 in LDS */
    decode_what_block(codes, code_row_bytes, bits, codebook, n0, k0, sym, what);

    /* ---- phase 2: k-Hadamard, suh, n-Hadamard, svh, bf16 */
    const long long n = n0 + tid;
    float x[128];
    for (int j = 0; j < 128; ++j) x[j] = half_to_float(what[tid * 128 + j]);
    had128_row(x);

    const unsigned short* su = (suh1 && n >= N / 2) ? suh1 : suh;
    for (int j = 0; j < 128; ++j) x[j] *= half_to_float(su[k0 + j]);

    for (int j = 0; j < 128; ++j) {
        col[tid] = x[j];
        __syncthreads();
        had128_shared(col, tid);
        x[j] = col[tid];
    }

    const float s = half_to_float(svh[n]);
    unsigned short* out = y + n * K + k0;
    for (int j = 0; j < 128; ++j) out[j] = f32_to_bf16(x[j] * s);
}

}  /* namespace exl3dense_kernel */

#endif  /* EXL3DENSE_KERNEL_HIP_H */
