/* qwen35moe_exl3.cpp -- the routed translation unit of this plugin.
 *
 * One source builds two translation units, the engine's own way (arch/qwen35moe_fp8/ to
 * arch/qwen35_fp8/): the (arch_id, quant) pair is the selection key, matched exactly with no
 * fallback, and one .so cannot claim both ids -- so the routed build of qwen35_exl3.cpp is this
 * unit, with its own ids, everything else carried by the macros the source reads. It serves
 * Ornith-1.5-35B-A3B and the family: arch qwen35moe, the routed feed-forward the installed
 * stock block (MoeFP8) reads at expert_exl3i, format 14 -- the two ops
 * moe_exl3_gate_up / moe_exl3_down, the routed experts whole on their rank, the shared expert
 * the stock's own dense arm over plain bf16 weights. Slice 1: one rank, the plain
 * softmax router, the stock vision tower when the container carries one (the media path is
 * the shared declare's), and no drafter. */
#define QWEN35_EXL3_MOE 1
#define QWEN35_EXL3_NS qwen35moe_exl3
#define QWEN35_EXL3_PLUGIN_NAME "qwen35moe_exl3"
#define QWEN35_EXL3_ARCH_ID "qwen35moe"
#define QWEN35_EXL3_DESC "Qwen3.5 routed (Ornith, qwen35moe) architecture plugin with EXL3 block code"
#include "qwen35_exl3.cpp"
