// r4d_gemm_iqr_o32.hip -- the IQR GEMMs of form family 0 with an f32 output (gemm_nt_q_f32's
// gemm_iqr_nt_m64_f32 and gemm_iqr_tiled_f32; r4d_gemm_iqr_body.h's R4D_IQR_O32), a unit of their
// own so their device link runs beside the bf16 units'. r4d_gemm_iqr.hip holds the entry points.
#define R4D_IQR_FAM 0
#define R4D_IQR_O32 1
#include "r4d_gemm_iqr_body.h"
