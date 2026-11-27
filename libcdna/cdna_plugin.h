/* cdna_plugin.h -- declarations shared between cdna_rows.cpp, cdna_shapes.cpp, and the .hip shims.
 *
 * Host C++ only: does not include hip_runtime.h.
 */
#ifndef CDNA_PLUGIN_H
#define CDNA_PLUGIN_H

#include "rad_abi.h"
#include "rad_plugin.h"

#ifdef __cplusplus
extern "C" {
#endif

enum {
    CDNA_PRIO_ONLY            = 10,
    CDNA_PRIO_ATTN_PREFILL    = 10,
    CDNA_PRIO_ATTN_DECODE     = 20,
    CDNA_PRIO_GEMM_TILED      = 10,
    CDNA_PRIO_GEMM_M16        = 20,
    CDNA_PRIO_GEMM_SKINNY     = 20,
    CDNA_PRIO_GEMM_FP8_TILED  = 10,
    CDNA_PRIO_GEMM_FP8_M16    = 20,
};

enum {
    CDNA_FP8_BLOCK     = 128,
    CDNA_I8_GROUP_WIDE = 256,
    CDNA_W2_GROUP      = 128,
    CDNA_W4_GROUP      = 128,
};

struct CdnaGemmCfg  { int sk, kb, nt, impl; };
struct CdnaSplitCfg { int splits; };
struct CdnaMvCfg    { int rb; };

void cdna_cfg_gemm (const RadArgs* a, CdnaGemmCfg*  out);
void cdna_cfg_split(const RadArgs* a, CdnaSplitCfg* out);
void cdna_cfg_mv   (const RadArgs* a, CdnaMvCfg*    out);

/* ---- RadLaunchFn / RadScratchFn / RadLayoutFn / RadRelayoutFn entry points ------------------ */

/* cdna_model_bf16.hip */
int cdna_rad_rmsnorm              (const RadArgs*, RadStream);
int cdna_rad_rmsnorm_p            (const RadArgs*, RadStream);
int cdna_rad_rmsnorm_quant_fp8    (const RadArgs*, RadStream);
int cdna_rad_rmsnorm_quant_i8g    (const RadArgs*, RadStream);
int cdna_rad_rmsnorm_had_quant_i8g(const RadArgs*, RadStream);
int cdna_rad_layernorm        (const RadArgs*, RadStream);
int cdna_rad_add              (const RadArgs*, RadStream);
int cdna_rad_mul              (const RadArgs*, RadStream);
int cdna_rad_scale            (const RadArgs*, RadStream);
int cdna_rad_fill             (const RadArgs*, RadStream);
int cdna_rad_cast             (const RadArgs*, RadStream);
int cdna_rad_silu             (const RadArgs*, RadStream);
int cdna_rad_gelu             (const RadArgs*, RadStream);
int cdna_rad_sigmoid          (const RadArgs*, RadStream);
int cdna_rad_act_mul          (const RadArgs*, RadStream);
int cdna_rad_silu_mul         (const RadArgs*, RadStream);
int cdna_rad_gelu_mul         (const RadArgs*, RadStream);
int cdna_rad_logit_softcap    (const RadArgs*, RadStream);
int cdna_rad_softmax          (const RadArgs*, RadStream);
int cdna_rad_rope             (const RadArgs*, RadStream);
int cdna_rad_rope_table           (const RadArgs*, RadStream);
int cdna_rad_grid_embed           (const RadArgs*, RadStream);
/* cdna_gdn_*.hip */
int cdna_rad_gdn_conv_prep        (const RadArgs*, RadStream);
int cdna_rad_gdn_conv_update      (const RadArgs*, RadStream);
int cdna_rad_gdn_gated_rmsnorm    (const RadArgs*, RadStream);
int cdna_rad_gdn_kkt_solve        (const RadArgs*, RadStream);
int cdna_rad_gdn_chunk_scan       (const RadArgs*, RadStream);
int cdna_rad_gdn_recurrent_update (const RadArgs*, RadStream);
int cdna_rad_gdn_conv_recurrent_update (const RadArgs*, RadStream);
int64_t cdna_rad_gdn_conv_recurrent_update_scratch(const RadArgs*);
int cdna_rad_kv_store         (const RadArgs*, RadStream);
int cdna_rad_embed_lookup     (const RadArgs*, RadStream);
int cdna_rad_gather_rows      (const RadArgs*, RadStream);
int cdna_rad_scatter_rows     (const RadArgs*, RadStream);
int cdna_rad_kv_len_trim      (const RadArgs*, RadStream);
int cdna_rad_mul_weight       (const RadArgs*, RadStream);
int cdna_rad_pool_rows              (const RadArgs*, RadStream);
int cdna_rad_qk_norm_rope           (const RadArgs*, RadStream);
int cdna_rad_qkv_norm_rope          (const RadArgs*, RadStream);
int cdna_rad_qkv_norm_rope_kv_store (const RadArgs*, RadStream);

/* cdna_sample_f32.hip & cdna_sample_pre_f32.hip & cdna_dflash_f32.hip */
int cdna_rad_sample_penalties (const RadArgs*, RadStream);
int cdna_rad_sample_dry       (const RadArgs*, RadStream);
int cdna_rad_sample_ngram_ban (const RadArgs*, RadStream);
int cdna_rad_sample_temp      (const RadArgs*, RadStream);
int cdna_rad_sample_mask      (const RadArgs*, RadStream);
int cdna_rad_sample_topk      (const RadArgs*, RadStream);
int cdna_rad_sample_argmax    (const RadArgs*, RadStream);
int cdna_rad_sample_logprobs  (const RadArgs*, RadStream);
int cdna_rad_sample_topp      (const RadArgs*, RadStream);
int cdna_rad_sample_minp      (const RadArgs*, RadStream);
int cdna_rad_sample_typical   (const RadArgs*, RadStream);
int cdna_rad_sample_xtc       (const RadArgs*, RadStream);
int cdna_rad_sample_pick      (const RadArgs*, RadStream);
int cdna_rad_sample_merge_topk(const RadArgs*, RadStream);
int cdna_rad_dflash_select    (const RadArgs*, RadStream);
int cdna_rad_row_topk         (const RadArgs*, RadStream);
int cdna_rad_row_topk_merge   (const RadArgs*, RadStream);

/* cdna_quant.hip */
int cdna_rad_quant_act_fp8      (const RadArgs*, RadStream);
int cdna_rad_quant_act_i8       (const RadArgs*, RadStream);
int cdna_rad_quant_act_i8g      (const RadArgs*, RadStream);
int cdna_rad_gated_quant_fp8    (const RadArgs*, RadStream);
int cdna_rad_gelu_mul_quant_i8g (const RadArgs*, RadStream);
int cdna_rad_had_quant_act_i8g  (const RadArgs*, RadStream);
int cdna_rad_gated_had_quant_i8g(const RadArgs*, RadStream);
int cdna_rad_dequant            (const RadArgs*, RadStream);
int cdna_layout_dequant         (const RadParam*, int, int, const RadEncoding*, const int*,
                                 const RadTensor*, int, RadLayout*);
int cdna_relayout_dequant       (const RadParam*, int, int, const RadEncoding*, const int*,
                                 const RadTensor*, int, void*, int64_t);

/* cdna_vocab_bf16.hip & cdna_gemm_bf16.hip */
int cdna_rad_logits_gemm_bf16  (const RadArgs*, RadStream);
int cdna_rad_gemm_nt_bf16_m16  (const RadArgs*, RadStream);
int cdna_rad_gemm_nt_bf16_tiled(const RadArgs*, RadStream);
int cdna_rad_gemm_nt_f32       (const RadArgs*, RadStream);
int cdna_rad_gemm_nt_bias      (const RadArgs*, RadStream);
int64_t cdna_rad_gemm_nt_bf16_m16_scratch(const RadArgs*);
int cdna_layout_logits_head    (const RadParam*, int, int, const RadEncoding*, const int*,
                                const RadTensor*, int, RadLayout*);
int cdna_relayout_logits_head  (const RadParam*, int, int, const RadEncoding*, const int*,
                                const RadTensor*, int, void*, int64_t);

/* cdna_gemm_q.hip */
int cdna_rad_gemm_nt_q_fp8a16_m1  (const RadArgs*, RadStream);
int cdna_rad_gemm_nt_q_fp8a8_m16  (const RadArgs*, RadStream);
int cdna_rad_gemm_nt_q_fp8a8_tiled(const RadArgs*, RadStream);
int cdna_rad_gemm_nt_q_i8a8_m16   (const RadArgs*, RadStream);
int cdna_rad_gemm_nt_q_i8a8_tiled (const RadArgs*, RadStream);
int cdna_rad_gemm_nt_q_w4a16_m64  (const RadArgs*, RadStream);
int cdna_rad_gemm_nt_q_w4a8i8     (const RadArgs*, RadStream);
int cdna_rad_gemm_nt_q_w2a8       (const RadArgs*, RadStream);
int cdna_rad_gemm_nt_q_mxfp4a8   (const RadArgs*, RadStream);
int cdna_layout_gemm_nt_q_mxfp4  (const RadParam*, int, int, const RadEncoding*, const int*,
                                  const RadTensor*, int, RadLayout*);
int cdna_rad_dflash_conv         (const RadArgs*, RadStream);
int64_t cdna_rad_gemm_nt_q_fp8a8_m16_scratch(const RadArgs*);
int cdna_layout_gemm_nt_q_fp8_rowmajor  (const RadParam*, int, int, const RadEncoding*, const int*,
                                         const RadTensor*, int, RadLayout*);
int cdna_layout_gemm_nt_q_i8_rowmajor   (const RadParam*, int, int, const RadEncoding*, const int*,
                                         const RadTensor*, int, RadLayout*);
int cdna_relayout_gemm_nt_q_i8_rowmajor (const RadParam*, int, int, const RadEncoding*, const int*,
                                         const RadTensor*, int, void*, int64_t);
int cdna_layout_gemm_nt_q_w4            (const RadParam*, int, int, const RadEncoding*, const int*,
                                         const RadTensor*, int, RadLayout*);
int cdna_relayout_gemm_nt_q_w4          (const RadParam*, int, int, const RadEncoding*, const int*,
                                         const RadTensor*, int, void*, int64_t);

/* cdna_vae2d.hip */
int cdna_rad_conv2d_nhwc (const RadArgs*, RadStream);
int cdna_rad_d2s_add     (const RadArgs*, RadStream);
int cdna_rad_s2d_avg_add (const RadArgs*, RadStream);
int cdna_rad_group_norm  (const RadArgs*, RadStream);
int cdna_shape_conv2d_nhwc(const RadParam*, int, int, RadOpdDesc*);
int cdna_shape_d2s_add    (const RadParam*, int, int, RadOpdDesc*);
int cdna_shape_s2d_avg_add(const RadParam*, int, int, RadOpdDesc*);
int cdna_shape_group_norm (const RadParam*, int, int, RadOpdDesc*);

/* cdna_attn_cross.hip */
int cdna_rad_attn_cross(const RadArgs*, RadStream);
int cdna_rad_attn_dense_mfma(const RadArgs*, RadStream);
/* cdna_shapes.cpp */
int cdna_shape_attn_cross         (const RadParam*, int, int, RadOpdDesc*);


/* cdna_anima_ops.hip */
int cdna_rad_gather_rows2   (const RadArgs*, RadStream);
int cdna_rad_timestep_embed(const RadArgs*, RadStream);
int cdna_rad_rms_mod       (const RadArgs*, RadStream);
int cdna_rad_gate_add      (const RadArgs*, RadStream);
int cdna_rad_chan_affine   (const RadArgs*, RadStream);
int cdna_rad_l2norm_chan   (const RadArgs*, RadStream);
int cdna_rad_to_rgba8      (const RadArgs*, RadStream);
int cdna_rad_lane_gather   (const RadArgs*, RadStream);
int cdna_rad_lane_store    (const RadArgs*, RadStream);
int cdna_rad_randn_lanes   (const RadArgs*, RadStream);
int cdna_rad_flow_euler    (const RadArgs*, RadStream);
int cdna_rad_iota          (const RadArgs*, RadStream);
int cdna_rad_cu_repeat     (const RadArgs*, RadStream);

/* cdna_gemm_iqr.hip */
int cdna_rad_gemm_nt_q_iqr        (const RadArgs*, RadStream);
int64_t cdna_rad_gemm_nt_q_iqr_scratch(const RadArgs*);
int cdna_layout_gemm_nt_q_iqr     (const RadParam*, int, int, const RadEncoding*, const int*,
                                   const RadTensor*, int, RadLayout*);
int cdna_relayout_gemm_nt_q_iqr   (const RadParam*, int, int, const RadEncoding*, const int*,
                                   const RadTensor*, int, void*, int64_t);
int cdna_unrelayout_gemm_nt_q_iqr (const RadParam*, int, int, const RadEncoding*, const int*,
                                   const void*, int64_t, const RadTensor*, int);
int cdna_rad_embed_lookup_iqr     (const RadArgs*, RadStream);
int cdna_layout_embed_iqr         (const RadParam*, int, int, const RadEncoding*, const int*,
                                   const RadTensor*, int, RadLayout*);
int cdna_relayout_embed_iqr       (const RadParam*, int, int, const RadEncoding*, const int*,
                                   const RadTensor*, int, void*, int64_t);
int cdna_unrelayout_embed_iqr     (const RadParam*, int, int, const RadEncoding*, const int*,
                                   const void*, int64_t, const RadTensor*, int);
int cdna_rad_logits_gemm_vocab_iqr(const RadArgs*, RadStream);
int cdna_rad_gemm_nt_q_gated_iqr  (const RadArgs*, RadStream);
int64_t cdna_rad_gemm_nt_q_gated_iqr_scratch(const RadArgs*);
int64_t cdna_rad_logits_gemm_vocab_iqr_scratch(const RadArgs*);
int cdna_layout_vocab_iqr         (const RadParam*, int, int, const RadEncoding*, const int*,
                                   const RadTensor*, int, RadLayout*);
int cdna_relayout_vocab_iqr       (const RadParam*, int, int, const RadEncoding*, const int*,
                                   const RadTensor*, int, void*, int64_t);
int cdna_unrelayout_vocab_iqr     (const RadParam*, int, int, const RadEncoding*, const int*,
                                   const void*, int64_t, const RadTensor*, int);

/* cdna_attn_paged.hip */
#define CDNA_WIN_DECL(hd, gqa)                                                                 \
    int     cdna_rad_attn_win_h##hd##_gqa##gqa        (const RadArgs*, RadStream);             \
    int     cdna_rad_attn_qrow_h##hd##_gqa##gqa       (const RadArgs*, RadStream);             \
    int     cdna_rad_attn_ahead_h##hd##_gqa##gqa      (const RadArgs*, RadStream);             \
    int     cdna_rad_attn_qrow_ahead_h##hd##_gqa##gqa (const RadArgs*, RadStream);             \
    int64_t cdna_rad_attn_win_h##hd##_gqa##gqa##_scratch(const RadArgs*);

CDNA_WIN_DECL(128, 1)
CDNA_WIN_DECL(128, 2)
CDNA_WIN_DECL(128, 4)
CDNA_WIN_DECL(128, 8)
CDNA_WIN_DECL(128, 6)
CDNA_WIN_DECL(128, 12)
CDNA_WIN_DECL(128, 16)
CDNA_WIN_DECL(256, 1)
CDNA_WIN_DECL(256, 2)
CDNA_WIN_DECL(256, 4)
CDNA_WIN_DECL(256, 8)
CDNA_WIN_DECL(256, 6)
CDNA_WIN_DECL(256, 12)
CDNA_WIN_DECL(256, 16)
CDNA_WIN_DECL(512, 1)
CDNA_WIN_DECL(512, 2)
CDNA_WIN_DECL(512, 4)
CDNA_WIN_DECL(512, 8)
CDNA_WIN_DECL(512, 16)

#undef CDNA_WIN_DECL

int cdna_rad_attn_dense(const RadArgs*, RadStream);

/* ---- RadShapeFn declarations (cdna_shapes.cpp) ---------------------------------------------- */
int cdna_shape_rmsnorm              (const RadParam*, int, int, RadOpdDesc*);
int cdna_shape_rmsnorm_p            (const RadParam*, int, int, RadOpdDesc*);
int cdna_shape_rmsnorm_quant_fp8    (const RadParam*, int, int, RadOpdDesc*);
int cdna_shape_rmsnorm_quant_i8g    (const RadParam*, int, int, RadOpdDesc*);
int cdna_shape_rmsnorm_had_quant_i8g(const RadParam*, int, int, RadOpdDesc*);
int cdna_shape_layernorm          (const RadParam*, int, int, RadOpdDesc*);
int cdna_shape_binary             (const RadParam*, int, int, RadOpdDesc*);
int cdna_shape_scale              (const RadParam*, int, int, RadOpdDesc*);
int cdna_shape_fill               (const RadParam*, int, int, RadOpdDesc*);
int cdna_shape_unary              (const RadParam*, int, int, RadOpdDesc*);
int cdna_shape_cast               (const RadParam*, int, int, RadOpdDesc*);
int cdna_shape_gate_up            (const RadParam*, int, int, RadOpdDesc*);
int cdna_shape_rope               (const RadParam*, int, int, RadOpdDesc*);
int cdna_shape_rope_table         (const RadParam*, int, int, RadOpdDesc*);
int cdna_shape_grid_embed         (const RadParam*, int, int, RadOpdDesc*);
int cdna_shape_gdn_gated_rmsnorm  (const RadParam*, int, int, RadOpdDesc*);
int cdna_shape_kv_store           (const RadParam*, int, int, RadOpdDesc*);
int cdna_shape_embed_lookup       (const RadParam*, int, int, RadOpdDesc*);
int cdna_shape_gather_rows        (const RadParam*, int, int, RadOpdDesc*);
int cdna_shape_scatter_rows       (const RadParam*, int, int, RadOpdDesc*);
int cdna_shape_kv_len_trim        (const RadParam*, int, int, RadOpdDesc*);
int cdna_shape_mul_weight         (const RadParam*, int, int, RadOpdDesc*);
int cdna_shape_pool_rows              (const RadParam*, int, int, RadOpdDesc*);
int cdna_shape_qk_norm_rope           (const RadParam*, int, int, RadOpdDesc*);
int cdna_shape_qkv_norm_rope          (const RadParam*, int, int, RadOpdDesc*);
int cdna_shape_qkv_norm_rope_kv_store (const RadParam*, int, int, RadOpdDesc*);
int cdna_shape_gelu_mul_quant_i8g     (const RadParam*, int, int, RadOpdDesc*);
int cdna_shape_gemm_nt_bias       (const RadParam*, int, int, RadOpdDesc*);
int cdna_shape_attn_dense         (const RadParam*, int, int, RadOpdDesc*);
int cdna_shape_sample_penalties   (const RadParam*, int, int, RadOpdDesc*);
int cdna_shape_sample_dry         (const RadParam*, int, int, RadOpdDesc*);
int cdna_shape_sample_ngram_ban   (const RadParam*, int, int, RadOpdDesc*);
int cdna_shape_sample_temp        (const RadParam*, int, int, RadOpdDesc*);
int cdna_shape_sample_mask        (const RadParam*, int, int, RadOpdDesc*);
int cdna_shape_sample_topk        (const RadParam*, int, int, RadOpdDesc*);
int cdna_shape_sample_argmax      (const RadParam*, int, int, RadOpdDesc*);
int cdna_shape_sample_logprobs    (const RadParam*, int, int, RadOpdDesc*);
int cdna_shape_sample_narrow      (const RadParam*, int, int, RadOpdDesc*);
int cdna_shape_sample_pick        (const RadParam*, int, int, RadOpdDesc*);
int cdna_shape_dflash_select      (const RadParam*, int, int, RadOpdDesc*);
int cdna_shape_row_topk           (const RadParam*, int, int, RadOpdDesc*);
int cdna_shape_quant_act_fp8      (const RadParam*, int, int, RadOpdDesc*);
int cdna_shape_quant_act_i8       (const RadParam*, int, int, RadOpdDesc*);
int cdna_shape_quant_act_i8g      (const RadParam*, int, int, RadOpdDesc*);
int cdna_shape_gated_quant_fp8    (const RadParam*, int, int, RadOpdDesc*);
int cdna_shape_gated_had_quant_i8g(const RadParam*, int, int, RadOpdDesc*);
int cdna_shape_dequant            (const RadParam*, int, int, RadOpdDesc*);
int cdna_shape_logits_gemm        (const RadParam*, int, int, RadOpdDesc*);
int cdna_shape_gemm_nt            (const RadParam*, int, int, RadOpdDesc*);
int cdna_shape_gemm_nt_f32        (const RadParam*, int, int, RadOpdDesc*);
int cdna_shape_gemm_nt_q_fp8      (const RadParam*, int, int, RadOpdDesc*);
int cdna_shape_gemm_nt_q_i8a8     (const RadParam*, int, int, RadOpdDesc*);
int cdna_shape_attn_paged         (const RadParam*, int, int, RadOpdDesc*);

#ifdef __cplusplus
}
#endif

#endif /* CDNA_PLUGIN_H */
