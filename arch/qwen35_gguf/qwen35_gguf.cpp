/* qwen35_gguf -- Qwen3.5 / 3.6 / 3.8 dense from llama.cpp's Q4_K_M GGUF, its Q8_0, Q4_K and Q6_K
 * weights served as stored.
 *
 * This is arch/qwen35_fp8/qwen35_fp8.cpp built again, as qwen35_w8a8 is: the same gated
 * attention, gated delta net, MLP, layer schedule and rope. rad-convert imports the GGUF without a
 * recipe, each block tensor as its planes, and a linear's encoding makes it a ggml GEMM
 * (arch/common/rad_fp8.h: LinearFP8, gemm_nt_q at q8_0a16, q4_ka16 or q6_ka16 over an f16 copy of
 * its input). What llama.cpp's conversion changed is undone at conversion by the name maps:
 * the value heads it tiled and the A_log it stored as -exp(A_log) (rad_block_gdn_fp8.h, a GGUF
 * source); the 1 it added to the norm weights is kept, and the norms add none. The places this
 * build differs are behind `#if QWEN35_GGUF` in that file.
 *
 * A plugin of its own because the quantisation descriptor is half of the selection key
 * (spec §2.4): rad-convert names a GGUF of file type 15 `gguf_ftype_15`.
 */
#define QWEN35_GGUF    1
#define QWEN35_NS      qwen35_gguf
#define QWEN35_ARCH_ID "qwen35"

#include "../qwen35_fp8/qwen35_fp8.cpp"
