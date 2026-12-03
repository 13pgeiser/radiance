/* v20_plugin.h -- C entry-point declarations shared by libv20's row table and HIP units. */
#ifndef V20_PLUGIN_H
#define V20_PLUGIN_H

#include "rad_abi.h"

#ifdef __cplusplus
extern "C" {
#endif

/* --- Core non-GEMM ops & KV/RoPE (v20_model_bf16.hip) --- */
int v20_rad_embed_lookup(const RadArgs*, RadStream);
int v20_rad_rmsnorm(const RadArgs*, RadStream);
int v20_rad_rmsnorm_p(const RadArgs*, RadStream);
int v20_rad_gelu_mul(const RadArgs*, RadStream);
int v20_rad_silu_mul(const RadArgs*, RadStream);
int v20_rad_add(const RadArgs*, RadStream);
int v20_rad_scale(const RadArgs*, RadStream);
int v20_rad_cast(const RadArgs*, RadStream);
int v20_rad_logit_softcap(const RadArgs*, RadStream);
int v20_rad_gather_rows_u8(const RadArgs*, RadStream);
int v20_rad_scatter_rows_u8(const RadArgs*, RadStream);
int v20_rad_gather_rows_bf16(const RadArgs*, RadStream);
int v20_rad_rope(const RadArgs*, RadStream);
int v20_rad_rope_table(const RadArgs*, RadStream);
int v20_rad_kv_store(const RadArgs*, RadStream);

/* --- Elementwise fill (v20_elementwise.hip) --- */
int v20_fill(const RadArgs*, RadStream);

/* --- Paged attention (v20_attn_paged.hip) --- */
int v20_rad_attn_paged(const RadArgs*, RadStream);
int v20_attn_paged_tree(const RadArgs*, RadStream);
int v20_attn_paged_gate_had_quant(const RadArgs*, RadStream);
int v20_attn_paged_quant_i8(const RadArgs*, RadStream);
int64_t v20_attn_scratch(const RadArgs*);

/* --- DFlash2 conv, chain selector, and best-first tree (v20_dflash.hip) --- */
int v20_rad_dflash_conv(const RadArgs*, RadStream);
int v20_rad_dflash_select(const RadArgs*, RadStream);
int v20_rad_dflash_tree(const RadArgs*, RadStream);

/* --- Gemma 4 & Qwen3.8 decode fusions (v20_gemma4_fused.hip, v20_qk_fuse.hip) --- */
int v20_rad_qkv_norm_rope(const RadArgs*, RadStream);
int v20_rad_qkv_norm_rope_kv_store(const RadArgs*, RadStream);
int v20_rad_q_norm_rope(const RadArgs*, RadStream);
int v20_rad_qk_norm_rope_gate(const RadArgs*, RadStream);
int v20_rad_qk_norm_rope_gate_kv_store(const RadArgs*, RadStream);
int v20_rad_gelu_mul_quant_i8(const RadArgs*, RadStream);
int v20_rad_rmsnorm_quant_i8(const RadArgs*, RadStream);

/* --- FWHT-128 & rotated i8g quant/fusions (v20_had_quant_i8g.hip) --- */
int v20_rad_had_quant_act_i8g(const RadArgs*, RadStream);
int v20_rad_rmsnorm_had_quant_i8g(const RadArgs*, RadStream);
int v20_rad_gated_had_quant_i8g(const RadArgs*, RadStream);
int v20_rad_gate_had_quant_i8g(const RadArgs*, RadStream);

/* --- IQR-V4 GEMM, embed, vocab-weighted head, MTP U2 & row_topk --- */
int v20_rad_gemm_iqr(const RadArgs*, RadStream);
int64_t v20_rad_gemm_iqr_gated_scratch(const RadArgs*);
int v20_rad_gemm_iqr_gated(const RadArgs*, RadStream);
int v20_rad_gemm_i8a8(const RadArgs*, RadStream);
int v20_rad_embed_lookup_iqr(const RadArgs*, RadStream);
int64_t v20_rad_logits_gemm_vocab_scratch(const RadArgs*);
int v20_rad_logits_gemm_vocab_iqr(const RadArgs*, RadStream);
int v20_rad_gemm_w2a8(const RadArgs*, RadStream);
int64_t v20_rad_rowtopk_scratch(const RadArgs*);
int v20_rad_rowtopk_bf16(const RadArgs*, RadStream);
int v20_row_topk_merge(const RadArgs*, RadStream);

int v20_rad_layout_iqr(const RadParam*, int, int, const RadEncoding*, const int*, const RadTensor*, int, RadLayout*);
int v20_rad_relayout_iqr(const RadParam*, int, int, const RadEncoding*, const int*, const RadTensor*, int, void*, int64_t);
int v20_rad_unrelayout_iqr(const RadParam*, int, int, const RadEncoding*, const int*, const void*, int64_t, const RadTensor*, int);
int v20_rad_layout_iqr_embed(const RadParam*, int, int, const RadEncoding*, const int*, const RadTensor*, int, RadLayout*);
int v20_rad_relayout_iqr_embed(const RadParam*, int, int, const RadEncoding*, const int*, const RadTensor*, int, void*, int64_t);
int v20_rad_layout_iqr_vocab(const RadParam*, int, int, const RadEncoding*, const int*, const RadTensor*, int, RadLayout*);
int v20_rad_relayout_iqr_vocab(const RadParam*, int, int, const RadEncoding*, const int*, const RadTensor*, int, void*, int64_t);
int v20_rad_unrelayout_iqr_vocab(const RadParam*, int, int, const RadEncoding*, const int*, const void*, int64_t, const RadTensor*, int);
int v20_rad_layout_embed_bf16(const RadParam*, int, int, const RadEncoding*, const int*, const RadTensor*, int, RadLayout*);
int v20_rad_layout_i8_rowmajor(const RadParam*, int, int, const RadEncoding*, const int*, const RadTensor*, int, RadLayout*);
int v20_rad_layout_w8a8_rowmajor(const RadParam*, int, int, const RadEncoding*, const int*, const RadTensor*, int, RadLayout*);
int v20_rad_layout_logits_i8(const RadParam*, int, int, const RadEncoding*, const int*, const RadTensor*, int, RadLayout*);
int v20_rad_relayout_logits_i8(const RadParam*, int, int, const RadEncoding*, const int*, const RadTensor*, int, void*, int64_t);
int v20_rad_unrelayout_logits_i8(const RadParam*, int, int, const RadEncoding*, const int*, const void*, int64_t, const RadTensor*, int);
int v20_rad_layout_w2a8(const RadParam*, int, int, const RadEncoding*, const int*, const RadTensor*, int, RadLayout*);
int v20_rad_relayout_w2a8(const RadParam*, int, int, const RadEncoding*, const int*, const RadTensor*, int, void*, int64_t);
int v20_rad_unrelayout_w2a8(const RadParam*, int, int, const RadEncoding*, const int*, const void*, int64_t, const RadTensor*, int);

/* --- Gated DeltaNet (v20_gdn_prefill.hip, v20_gdn_decode.hip) --- */
int v20_rad_gdn_conv_prep(const RadArgs*, RadStream);
int v20_rad_gdn_kkt_solve(const RadArgs*, RadStream);
int v20_rad_gdn_chunk_scan(const RadArgs*, RadStream);
int v20_rad_gdn_gated_rmsnorm(const RadArgs*, RadStream);
int v20_rad_gdn_conv_update(const RadArgs*, RadStream);
int v20_rad_gdn_recurrent_update(const RadArgs*, RadStream);
int v20_rad_gdn_conv_recurrent_update(const RadArgs*, RadStream);
int v20_rad_gdn_conv_recurrent_update_had(const RadArgs*, RadStream);
int v20_rad_gdn_conv_recurrent_update_tree(const RadArgs*, RadStream);
int v20_rad_gdn_conv_recurrent_update_had_tree(const RadArgs*, RadStream);

/* --- Activation quantisation & GEMM / logits (v20_quant_i8.hip, v20_gemm_*.hip, v20_vocab_bf16.hip, v20_logits_i8.hip) --- */
int v20_rad_quant_act_i8(const RadArgs*, RadStream);
int v20_rad_gemm_w4a8(const RadArgs*, RadStream);
int v20_rad_gemm_w8a8(const RadArgs*, RadStream);
int v20_rad_gemm_bf16(const RadArgs*, RadStream);
int v20_rad_logits_gemm_bf16(const RadArgs*, RadStream);
int v20_rad_logits_gemm_i8(const RadArgs*, RadStream);
int v20_rad_logit_rerank_i8(const RadArgs*, RadStream);

/* --- TP collectives (v20_collectives.hip) --- */
int v20_ar_init(const RadParam*, int, int, int, void**);
int v20_ar_host_init(const RadParam*, int, int, int, void**);
int v20_ar_ln_init(const RadParam*, int, int, int, void**);
int v20_ar_ln_host_init(const RadParam*, int, int, int, void**);
void v20_ar_fini(void*);
int v20_rad_all_reduce_bf16(const RadArgs*, RadStream);
int v20_rad_all_gather_f32(const RadArgs*, RadStream);
int v20_rad_ar_rmsnorm_quant_i8(const RadArgs*, RadStream);
int v20_rad_ar_rmsnorm_had_quant_i8g(const RadArgs*, RadStream);
int v20_rad_ar_rmsnorm(const RadArgs*, RadStream);
int v20_rad_ar_sandwich_rmsnorm(const RadArgs*, RadStream);
void v20_collectives_close(void);

/* --- Sampler (v20_sample_f32.hip, v20_sample_pre_f32.hip) --- */
int v20_rad_sample_argmax(const RadArgs*, RadStream);
int v20_rad_sample_topk(const RadArgs*, RadStream);
int v20_rad_sample_merge_topk(const RadArgs*, RadStream);
int v20_rad_sample_pick(const RadArgs*, RadStream);
int v20_rad_sample_temp(const RadArgs*, RadStream);
int v20_rad_sample_topp(const RadArgs*, RadStream);
int v20_rad_sample_minp(const RadArgs*, RadStream);
int v20_rad_sample_penalties(const RadArgs*, RadStream);
int v20_rad_sample_mask(const RadArgs*, RadStream);
int v20_rad_sample_logprobs(const RadArgs*, RadStream);
int v20_rad_sample_dry(const RadArgs*, RadStream);
int v20_rad_sample_ngram_ban(const RadArgs*, RadStream);
int v20_rad_sample_typical(const RadArgs*, RadStream);
int v20_rad_sample_xtc(const RadArgs*, RadStream);

/* --- Shape hooks (v20_shapes.cpp) --- */
int v20_shape_embed_lookup(const RadParam*, int, int, RadOpdDesc*);
int v20_shape_rmsnorm(const RadParam*, int, int, RadOpdDesc*);
int v20_shape_rmsnorm_p(const RadParam*, int, int, RadOpdDesc*);
int v20_shape_gelu_mul(const RadParam*, int, int, RadOpdDesc*);
int v20_shape_add(const RadParam*, int, int, RadOpdDesc*);
int v20_shape_scale(const RadParam*, int, int, RadOpdDesc*);
int v20_shape_cast(const RadParam*, int, int, RadOpdDesc*);
int v20_shape_logit_softcap(const RadParam*, int, int, RadOpdDesc*);
int v20_shape_gather_rows(const RadParam*, int, int, RadOpdDesc*);
int v20_shape_scatter_rows(const RadParam*, int, int, RadOpdDesc*);
int v20_shape_rope(const RadParam*, int, int, RadOpdDesc*);
int v20_shape_kv_store(const RadParam*, int, int, RadOpdDesc*);
int v20_shape_attn_paged(const RadParam*, int, int, RadOpdDesc*);
int v20_shape_quant_act_i8(const RadParam*, int, int, RadOpdDesc*);
int v20_shape_gemm_w4a8(const RadParam*, int, int, RadOpdDesc*);
int v20_shape_gemm_bf16(const RadParam*, int, int, RadOpdDesc*);
int v20_shape_logits_gemm(const RadParam*, int, int, RadOpdDesc*);

#ifdef __cplusplus
}
#endif

#endif /* V20_PLUGIN_H */
