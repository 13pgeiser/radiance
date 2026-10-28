/* exl3dense_gemm_f16.h -- `exl3dense_gemm_f16`: one plain f16 weight times a bf16 activation.
 *
 * The GDN block's `in_proj_a` / `in_proj_b` weights are plain F16 tensors in the container, and the
 * engine's `gemm_nt` requires the weight's dtype to be its `dtype` parameter: declared F16 it
 * cannot be given the graph's bf16 activation, declared F32 it zeroes the result, and either way the
 * op lands on the host. So this projection, and only this projection, is done here: two small
 * tensors (N = 48, K = 5120), read where the container stores them.
 *
 *   params   M (a capacity, like every banded op's row count), N, K
 *   operands a (in, bf16 [rows, K] matrix view), w (weight, f16 [N, K], dense rows),
 *            y (out, bf16 or f32 [rows, N] matrix view at y[m * y_pitch + n])
 *
 *   y[m,n] = sum over k ascending of float(a[m,k]) * float(w[n,k])      -- fp32, no FMA
 *
 * one bf16 RNE store (or the exact f32 value when y is f32). That is exl3dense_linear_ref.cpp's
 * accumulation, minus the trellis: k ascending, fp32, `-ffp-contract=off`, so the device row and
 * the host reference give the same bits. Neither N nor K needs an alignment: each thread walks one
 * output column's whole K in a single ascending loop, so there is no k-block to divide.
 */
#ifndef EXL3DENSE_GEMM_F16_H
#define EXL3DENSE_GEMM_F16_H

#include "rad_abi.h"

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define EXL3DENSE_GEMM_F16_OP "exl3dense_gemm_f16"

enum { EXL3DENSE_G_A = 0, EXL3DENSE_G_W, EXL3DENSE_G_Y, EXL3DENSE_G_N_OPD };

/* One launch's operands. `a` is bf16, rows `a_pitch` elements apart (a view may be wider than K);
 * `w` is f16 [N, K], rows exactly K elements apart (dense); `y` is bf16 bits, or the f32 values
 * themselves when y_f32, at y[m * y_pitch + n]. */
typedef struct Exl3GemmF16Call {
    const uint16_t* a;
    int64_t         a_pitch;
    const uint16_t* w;
    void*           y;              /* bf16 bits, or an f32 array when y_f32 */
    int             y_f32;
    int64_t         y_pitch;
    int64_t         rows, N, K;
} Exl3GemmF16Call;

/* Read and validate the call from RadArgs. RAD_OK, or a negative RAD_E_* naming the refusal: a
 * wrong dtype (a not bf16, w not f16, y neither bf16 nor f32), a non-contiguous a or w, an
 * activation row pitch below K, more rows than the band's M, shapes or strides that disagree with
 * N/K, and the grid extent the device row can reach. */
int exl3dense_gemm_f16_args(const RadArgs* a, Exl3GemmF16Call* out);

/* The host reference: one output column at a time, k ascending, fp32, no FMA. Pure; no allocation
 * and no scratch. */
int exl3dense_gemm_f16_host(const Exl3GemmF16Call* c);

/* The schema and the two rows (device, host reference). */
int                exl3dense_gemm_f16_schema_count(void);
const RadOpSchema* exl3dense_gemm_f16_schema_at(int i);
int                exl3dense_gemm_f16_shape(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int                exl3dense_gemm_f16_ref_launch(const RadArgs* a, RadStream stream);
int                exl3dense_gemm_f16_device_launch(const RadArgs* a, RadStream stream);

#ifdef __cplusplus
}
#endif

#endif  /* EXL3DENSE_GEMM_F16_H */
