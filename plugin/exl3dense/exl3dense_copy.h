/* exl3dense_copy.h -- `exl3dense_copy_cols`: a contiguous block into a column window of a wider
 * buffer.
 *
 * The GDN block's `a` and `b` projections are written as their own contiguous [T, 48] targets (a
 * `gemm_nt` must write contiguous) and then land in the tail of the fused [q|k|v|a|b] buffer, whose
 * rows are `dst_pitch` wide. The engine's `gemm_nt` refuses a strided output, so this op does the
 * scatter: one bf16 copy, no arithmetic and nothing to round.
 *
 *   params   M (a capacity, like every banded op's row count), N, dst_pitch, dst_col
 *   operands src (in, bf16 [rows, N], contiguous rows), y (out, bf16, the column view)
 *
 * y is the wider buffer's window: its row pitch is the destination pitch (read from the operand, as
 * `exl3_dense` reads `y_pitch`) and its last axis is contiguous. Every element outside the window is
 * left exactly as it was -- the four projections before `a` and `b` already wrote it.
 *
 *   y[m * pitch + dst_col + n] = src[m * N + n]        for m < rows, n < N
 */
#ifndef EXL3DENSE_COPY_H
#define EXL3DENSE_COPY_H

#include "rad_abi.h"

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define EXL3DENSE_COPY_OP "exl3dense_copy_cols"

enum { EXL3DENSE_C_SRC = 0, EXL3DENSE_C_Y, EXL3DENSE_C_N_OPD };

/* One launch's operands. `src` is bf16 (or f32 when src_f32) [rows, N] with rows `src_pitch` elements apart (== N: the
 * block is contiguous); `y` is bf16 with rows `dst_pitch` elements apart, the window starting at
 * column `dst_col`. */
typedef struct Exl3CopyCall {
    const void*     src;          /* bf16 or f32 bits, by src_f32 */
    int             src_f32;      /* 1: the source holds f32, converted to bf16 on the way out */
    int64_t         src_pitch;
    uint16_t*       y;
    int64_t         dst_pitch;
    int64_t         dst_col;
    int64_t         rows, N;
} Exl3CopyCall;

/* Read and validate the call from RadArgs: the capacity bound, the source's contiguity and extent,
 * the destination's pitch (which must be the declared `dst_pitch` and hold the window), and the
 * grid extent the device row can reach. RAD_OK or a negative RAD_E_*. */
int exl3dense_copy_args(const RadArgs* a, Exl3CopyCall* out);

/* The host reference: one row at a time, a plain copy. Pure; no allocation. */
int exl3dense_copy_host(const Exl3CopyCall* c);

/* The schema and the two rows (device, host reference). */
int                exl3dense_copy_schema_count(void);
const RadOpSchema* exl3dense_copy_schema_at(int i);
int                exl3dense_copy_shape(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int                exl3dense_copy_ref_launch(const RadArgs* a, RadStream stream);
int                exl3dense_copy_device_launch(const RadArgs* a, RadStream stream);

#ifdef __cplusplus
}
#endif

#endif  /* EXL3DENSE_COPY_H */
