// R4D attention at TWO queries per KV head, head_dim 128 -- Qwen3-1.7B's 16 query heads over 8 KV
// heads, which is the decoder of Qwen3-ASR (arch/qwen3asr_bf16).
//
// The geometry and the dispatch only, as r4d_attn_paged_h256_gqa4.hip is: r4d_attn_paged_gqa8.hip
// is the parameterised body and its kernels are templates on `gqa`. What the ratio changes is the
// two bounds, and both are in the ROW table rather than here:
//
//   the decode verify width   64 / gqa = 32, against 8 at gqa 8. A workgroup holds 64 (query,
//                             head) rows and carries q_len * gqa of them.
//   a prefill block's width   384 / gqa = 192 query positions, against 48 at gqa 8.
//
// NO head_dim 256 LEG. Nothing in scope is gqa 2 at 256 through a paged cache, and an
// instantiation nothing resolves is a kernel nobody has run: R4D_ATTN_H256 leaves those entry
// points out of this unit. The page is the body's default 16.
#define R4D_ATTN_GQA  2
#define R4D_ATTN_H128 1
#define R4D_ATTN_H256 0

#include "r4d_attn_paged_gqa8.hip"
