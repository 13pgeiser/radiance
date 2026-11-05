/* exl3i_a8_dev.h -- what exl3i's host side (nt.c) hands the A8 path's device side (exl3i_a8_prep.hip,
 * exl3i_a8_gemm.hip): one plain argument block, passed by value (< 768 B), and the three launches (exl3i_a8.h has
 * the path). No radiance types cross this line. */
#ifndef EXL3I_A8_DEV_H
#define EXL3I_A8_DEV_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct Exl3iA8Args {
    const void*  x;         /* a [M][x_pitch] f16 | bf16 */
    const void*  codes;     /* the record in tile order (k-major, nt.c's relayout) */
    const void*  suh;       /* f16 [K] */
    const void*  suh1;      /* f16 [K], the up half's (stacked gate_up), or null */
    const void*  svh;       /* f16 [N] */
    void*        y;         /* [M][y_pitch] of y_dt */
    int8_t*      aq;        /* the arena (exl3i_a8.h Exl3iA8Plan at M): int8 [mats][M][K] */
    float*       sa;        /* f32 [mats][M][K / 128] */
    int8_t*      wq;        /* the chunk's int8 plane [nc / 16][K / 64][1024] */
    int64_t      x_pitch, y_pitch;   /* elements */
    int32_t      M, N, K;   /* real rows; the weight [N, K] */
    int32_t      m;         /* rate m / 16 */
    int32_t      group;     /* inputs an activation scale (128 .. K, dividing K) */
    int32_t      mats;      /* 2 with suh1, else 1 */
    int32_t      x_bf16;    /* a is bf16 (else f16) */
    int32_t      y_dt;      /* 0 bf16, 1 f32, 2 f16 */
    int32_t      c0, nc;    /* the current column chunk [c0, c0 + nc), both multiples of 128 */
} Exl3iA8Args;

/* RAD_OK or a negative RAD_E_* (RAD_E_DEVICE a failed launch, RAD_E_SHAPE a geometry the kernels do not take); stream-
 * ordered, never allocate or synchronise. actq: the rows into aq / sa. wdec8: chunk [c0, c0 + nc) into wq (mul1i8
 * only: the codebook the int8 plane exists for). gemm: the chunk's output columns. */
int exl3i_a8_actq(const Exl3iA8Args* a, void* stream);
int exl3i_a8_wdec8(const Exl3iA8Args* a, void* stream);
int exl3i_a8_gemm(const Exl3iA8Args* a, void* stream);

#ifdef __cplusplus
}  /* extern "C" */
#endif

#endif /* EXL3I_A8_DEV_H */
