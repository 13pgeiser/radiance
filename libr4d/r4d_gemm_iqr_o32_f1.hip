// r4d_gemm_iqr_o32_f1.hip -- the IQR GEMMs of form family 1 with an f32 output (r4d_gemm_iqr_o32.hip),
// a unit of their own so its device link runs beside the other families'.
#define R4D_IQR_FAM 1
#define R4D_IQR_O32 1
#include "r4d_gemm_iqr_body.h"
