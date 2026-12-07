/* r2d_plugin.h -- C entry-point declarations shared by libr2d's row table and HIP units. */
#ifndef R2D_PLUGIN_H
#define R2D_PLUGIN_H

#include "rad_abi.h"

#ifdef __cplusplus
extern "C" {
#endif

/* --- GEMM (r2d_gemm_bf16.hip) --- */
int r2d_rad_gemm_bf16(const RadArgs*, RadStream);
int r2d_shape_gemm_bf16(const RadParam*, int, int, RadOpdDesc*);

/* --- paged attention (r2d_attn_paged.hip) --- */
int r2d_rad_attn_paged(const RadArgs*, RadStream);
int r2d_shape_attn_paged(const RadParam*, int, int, RadOpdDesc*);

#ifdef __cplusplus
}
#endif

#endif /* R2D_PLUGIN_H */
