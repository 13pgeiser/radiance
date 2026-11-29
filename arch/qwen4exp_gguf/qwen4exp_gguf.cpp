/* qwen4exp_gguf -- the GGUF variant of qwen4exp_fp8.
 *
 * The family implementation is shared; this plugin differs in the selection key (a GGUF
 * `general.file_type` descriptor rather than the empty descriptor of a recipe-built container)
 * and, in the source mapping it needs, in reading llama.cpp's `blk.N.*` tensor names instead of
 * the Hugging Face names the recipe path declares. 15 is Q4_K_M.
 *
 * The split reader in core/text/gguf.cpp already presents a split release's tensor shards as one
 * tensor directory; this is the plugin-side half: claim the file type and declare its tensors.
 *
 * The exports are written here rather than by including the family's RAD_ARCH_PLUGIN block,
 * because that macro stringifies its namespace argument: a `#define qwen4exp_fp8 qwen4exp_gguf`
 * renames the namespace but not the exported plugin name, and the loader refuses two plugins with
 * one name. RAD_ARCH_NO_EXPORTS suppresses the family's block; the namespace is still renamed so
 * the implementation is one.
 */
#define RAD_ARCH_NO_EXPORTS
#define qwen4exp_fp8 qwen4exp_gguf
#define QWEN4EXP_QUANT "gguf_ftype_15"
#include "../qwen4exp_fp8/qwen4exp_fp8.cpp"

RAD_ARCH_PROBE(qwen4exp_gguf)
RAD_ARCH_MULTI_INSTANCE()
RAD_ARCH_PLUGIN(qwen4exp_gguf, "qwen4exp", "gguf_ftype_15", "0.1.0",
                "Qwen4-Exp (Qwen3.8-Flash-Next) from a GGUF split, starting with Unsloth's "
                "UD-Q4_K_XL (Q4_K_M)")
RAD_ARCH_SERVES_IMPORTS(0)
extern "C" uint64_t rad_arch_pass_key(RadCtx* c, const RadBatch* batch,
                                      const int32_t* used_max_h) {
    return qwen4exp_gguf::pass_key(c, batch, used_max_h);
}
