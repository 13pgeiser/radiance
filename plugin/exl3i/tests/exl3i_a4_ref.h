/* exl3i_a4_ref.h -- the C reference of exl3i's A4 path (exl3i_a4.h): plain C99, slow and readable, every byte a device
 * pass writes defined here from the oracle (common/exl3i_decode.h) and the two-pass reference's rotation
 * (exl3i_twopass_ref.h). Used by the host test (tests/exl3i_twopass_host_test.c, section I) and the device test
 * (tests/test_a4.hip), which compares the device's scratch and output with these byte for byte. Build with
 * -ffp-contract=off. */
#ifndef EXL3I_A4_REF_H
#define EXL3I_A4_REF_H

#include <stdint.h>
#include "exl3i_decode.h"

#ifdef __cplusplus
extern "C" {
#endif

/* An int4 nibble's value (-8..7). */
static inline int exl3i_ref_nib(const uint8_t* base, int64_t off, int nib) {
    const int v = (base[off] >> (4 * nib)) & 15;
    return v >= 8 ? v - 16 : v;
}

/* W_hat's int4 grid indices q of rows [c0, c0 + nc) of a mul1i4 weight in the int4 plane: [nc/16][K/128][1024] bytes,
 * exl3i_i4plane_off, each q recovered from the oracle's fp16 value (exl3i_ref_i4q). 0, or -1 (arguments). */
int exl3i_ref_i4plane(const Exl3iView* v, int64_t c0, int64_t nc, uint8_t* out);

/* The A4 activation planes of rows [0, M) (exl3i_a4.h actq4): aq int4 [mats][M][K / 2] (the nibble order), sa f32
 * [mats][M][K / group], ra f32 [mats][M]; x [M][x_pitch] (16-bit), suh / suh1 f16 [K], group 64 or 128. */
void exl3i_ref_actq4(const uint16_t* x, int64_t x_pitch, int x_bf16, const uint16_t* suh, const uint16_t* suh1,
                     int mats, int64_t M, int64_t K, int64_t group, uint8_t* aq, float* sa, float* ra);

/* The A4 GEMM in double over the quantised operands: y[m][n] = svh[n] x 1/sqrt(128) x sum_n' H[n][n'] x ST4 x
 * sum_g sa[m][g] x sum_{k in g} aq[m][k] (W4[n'][k] + 1/2), n' over n's 128-row block, the activation plane of n's
 * half (mats = 2). W4 the whole weight's int4 plane. out double [M][N]. */
void exl3i_ref_a4_gemm(const uint8_t* aq, const float* sa, const uint8_t* w4, const uint16_t* svh, int mats, int64_t M,
                       int64_t N, int64_t K, int64_t group, double* out);

/* The same GEMM as the device computes it (exl3i_4a4.hip.h, kFoldBias), operation for operation: each group's exact
 * int sum read as f32 12582912 + sum, folded with one FMA by the group's scale, the bias times the summed scales taken
 * out every rbf groups (rbf 1: before every group) and at the end, the output Hadamard in the epilogue's order (bits
 * 0-4 butterflies, then bits 5-6 as one signed sum over the four weight waves in wave order), + 64 ra[m] (one FMA) at
 * each block's row 0, x C = f32(ST4 x f32(1/sqrt(128))), x svh, then y_dt 0 bf16 (RNE), 1 f32, 2 f16 (RNE) into
 * y [M][y_pitch]. */
void exl3i_ref_a4_gemm_dev(const uint8_t* aq, const float* sa, const float* ra, const uint8_t* w4, const uint16_t* svh,
                           int mats, int64_t M, int64_t N, int64_t K, int64_t group, int rbf, int y_dt, void* y,
                           int64_t y_pitch);

#ifdef __cplusplus
}  /* extern "C" */
#endif

#endif /* EXL3I_A4_REF_H */
