// R4D attention at eight queries per KV head, head_dim 256, 4-token page: Qwen4-35B-A3B's QSA
// layers (16 query heads over 2 KV heads, so 8 a KV head at one or two ranks). Geometry only;
// r4d_attn_paged_gqa8.hip is the body, the same ratio as its 16-token unit (Qwen3.6-35B-A3B).
//
// The page is the QSA indexer's block, as in the gqa12 and gqa6-bs4 units; the rows must say
// C_EQ("block_size", 4). The entry points are named `..._gqa8_bs4_...` so they link beside the
// 16-token unit's `..._gqa8_...`.
#define R4D_ATTN_GQA  8
#define R4D_ATTN_H128 0
#define GQ_NAME       8_bs4
#define G8_BLOCK_SIZE 4

#include "r4d_attn_paged_gqa8.hip"
