/* exl3i_dev.h -- what exl3i's host side (nt.c) hands its device side (exl3i_nt_cb*.hip): exl3r4d's argument block
 * (exl3r4d_dev.h, the dense op's fields exactly as exl3r4d fills them) and the rate. Passed by value (< 768 B). */
#ifndef EXL3I_DEV_H
#define EXL3I_DEV_H

#include "exl3r4d_dev.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct Exl3iGemm {
    Exl3r4dGemm g;   /* cls[0] the weight: codes = the record in tile order (k-major, nt.c's relayout) */
    int32_t     m;   /* rate m / 16 */
    int32_t     cb;  /* EXL3I_CB_* */
    /* KS (decode, T <= 16): the K split across workgroups. ksn slices (1: off), grid.z the slice; each workgroup writes
     * its raw f32 sums [ksn][T][N] to part (scratch past the GSCR region), the last of a column block's ksn to arrive
     * (ctr, the launch's stream's counter block, zero at entry and reset by that workgroup) sums them in slice order and
     * runs the epilogue. nt.c sets ksn and part (exl3i_ks_slices), the device side's launch kctr. */
    int32_t     ksn;
    float*      part;
    unsigned*   kctr;
    int32_t     r16;   /* the weight's rows in R16 order: output s is stored at row exl3i_r16_row(s, N) (nt.c, the layout dtype) */
} Exl3iGemm;

/* One launch per codebook translation unit (compiled in parallel). RAD_OK or a negative RAD_E_*; never allocates or
 * synchronises. npw: column tiles a wave (1, 2, 4). */
int exl3i_launch_nt_mul1(const Exl3iGemm* a, int npw, void* stream);
int exl3i_launch_nt_mul1i8(const Exl3iGemm* a, int npw, void* stream);
int exl3i_launch_nt_mul1i4(const Exl3iGemm* a, int npw, void* stream);

#ifdef __cplusplus
}  /* extern "C" */
#endif

#endif /* EXL3I_DEV_H */
