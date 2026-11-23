// r4d_gemm_iqr_o32_f4.hip -- the IQR GEMMs of form family 4 with an f32 output (r4d_gemm_iqr_o32.hip),
// a unit of their own so its device link runs beside the other families'.
#define R4D_IQR_FAM 4
#define R4D_IQR_O32 1
#include "r4d_gemm_iqr_body.h"
