/* exports.cpp -- exl3dense's plugin export block.
 *
 * Two ops: `exl3_linear` (the fused dense EXL3 projection: decode inside the GEMM, exllamav3's
 * rounding order) and `exl3_dequant_bf16` (the canonical weight as bf16, kept for callers that want
 * the weight itself). Each has a host reference row beside its device rows (`rad_kernel_reference`),
 * so a card-less machine can check the shape and run the oracle while the engine refuses a
 * reference row for serving. `rad_plugin_reference` stays 0 because the library is mixed, as
 * spechub's is.
 *
 * The two device rows of `exl3_linear` are the bands: M <= 16 is the decode band (one workgroup per
 * 128 output rows, the row tile as small as the pass allows) and M >= 17 the prefill band (32-row
 * tiles, grid.y over the row count). Both give the same bits; the split is dispatch only.
 */
#include "exl3dense.h"
#include "exl3dense_linear.h"
#include "embed_tq.h"
#include "embed_exl3i.h"
#include "rad_abi_layout.h"

namespace {

const RadConstraint kLinearConstraints[] = {
    RAD_CDIV("N", 128),
    RAD_CDIV("K", 128),
    RAD_CIN("dtype", "exl3k1 exl3k2 exl3k3 exl3k4 exl3k5 exl3k6 exl3k7 exl3k8"),
    RAD_CIN("codebook", "mul1 mcg 3inst"),
    RAD_CIN("act", "f16"),
};

const RadConstraint kLinearDecodeConstraints[] = {
    RAD_CLE("M", EXL3DENSE_LINEAR_DECODE_M),
    RAD_CDIV("N", 128),
    RAD_CDIV("K", 128),
    RAD_CIN("dtype", "exl3k1 exl3k2 exl3k3 exl3k4 exl3k5 exl3k6 exl3k7 exl3k8"),
    RAD_CIN("codebook", "mul1 mcg 3inst"),
    RAD_CIN("act", "f16"),
};

const RadConstraint kLinearPrefillConstraints[] = {
    RAD_CGE("M", EXL3DENSE_LINEAR_DECODE_M + 1),
    RAD_CDIV("N", 128),
    RAD_CDIV("K", 128),
    RAD_CIN("dtype", "exl3k1 exl3k2 exl3k3 exl3k4 exl3k5 exl3k6 exl3k7 exl3k8"),
    RAD_CIN("codebook", "mul1 mcg 3inst"),
    RAD_CIN("act", "f16"),
};

const RadConstraint kConstraints[] = {
    RAD_CDIV("N", 128),
    RAD_CDIV("K", 128),
    RAD_CIN("dtype", "exl3k1 exl3k2 exl3k3 exl3k4 exl3k5 exl3k6 exl3k7 exl3k8"),
    RAD_CIN("codebook", "mul1 mcg 3inst"),
};

const RadPluginInfo kInfo = {
    RAD_PLUGIN_KERNEL, "exl3dense", "0.2.0",
    "canonical EXL3 dense linears: the fused projection (decode inside the GEMM, exllamav3's "
    "rounding order) and the weight as bf16",
#ifdef EXL3DENSE_WITH_DEVICE
    "gfx1201",
#else
    "host",
#endif
};

const RadKernelInfo kLinearDecode = {
    "exl3_dense_gemv", EXL3DENSE_LINEAR_OP, "gemm",
    "y[m,n] = f16(had128(sum_k f16(had128(f16(a[m,k] * s[k]))) * What[n,k])[n%128] * svh[n]); the "
    "trellis decoded in LDS per 128-column block, fp32 sums over k ascending",
    "M <= 16; N%128==0, K%128==0, K_bits 1..8",
    "f16 or bf16 a, exl3k1..exl3k8, mul1|mcg|3inst, f16 y",
    RAD_DOMAIN_DEVICE, 50,
    kLinearDecodeConstraints,
    (int)(sizeof kLinearDecodeConstraints / sizeof kLinearDecodeConstraints[0]),
    nullptr, 0, nullptr,
    nullptr, nullptr,
    exl3dense_linear_decode_launch,
    nullptr, exl3dense_linear_layout, nullptr,
    exl3dense_linear_shape,
    nullptr, nullptr,
};

const RadKernelInfo kLinearPrefill = {
    "exl3_dense_tiled", EXL3DENSE_LINEAR_OP, "gemm",
    "the same bits at prefill row counts: a 32-row activation tile a workgroup, the trellis decoded "
    "in LDS once per (row tile, N tile, 128-column block)",
    "M > 16; N%128==0, K%128==0, K_bits 1..8",
    "f16 or bf16 a, exl3k1..exl3k8, mul1|mcg|3inst, f16 y",
    RAD_DOMAIN_DEVICE, 40,
    kLinearPrefillConstraints,
    (int)(sizeof kLinearPrefillConstraints / sizeof kLinearPrefillConstraints[0]),
    nullptr, 0, nullptr,
    nullptr, nullptr,
    exl3dense_linear_prefill_launch,
    nullptr, exl3dense_linear_layout, nullptr,
    exl3dense_linear_shape,
    nullptr, nullptr,
};

const RadKernelInfo kLinearRef = {
    "ref_exl3_dense", EXL3DENSE_LINEAR_OP, "gemm",
    "the host reference: the same prologue, fp32 sums over k ascending, output rotation and svh, "
    "one RNE f16 store",
    "N%128==0, K%128==0, K_bits 1..8, any M the grid reaches",
    "f16 or bf16 a, exl3k1..exl3k8, mul1|mcg|3inst, f16 y",
    RAD_DOMAIN_HOST, 0,
    kLinearConstraints,
    (int)(sizeof kLinearConstraints / sizeof kLinearConstraints[0]),
    nullptr, 0, nullptr,
    exl3dense_linear_ref_init, exl3dense_linear_ref_fini,
    exl3dense_linear_ref_launch,
    nullptr, exl3dense_linear_layout, nullptr,
    exl3dense_linear_shape,
    nullptr, nullptr,
};

const RadKernelInfo kDevice = {
    "exl3_dequant_bf16", EXL3DENSE_OP, "quant",
    "y[n,k] = bf16(full EXL3 decode) in exl3_decode_rows' operation order",
    "N%128==0, K%128==0, K_bits 1..8",
    "exl3k1..exl3k8, mul1|mcg|3inst",
    RAD_DOMAIN_DEVICE, 50,
    kConstraints, (int)(sizeof kConstraints / sizeof kConstraints[0]),
    nullptr, 0, nullptr,
    nullptr, nullptr,
    exl3dense_device_launch,
    nullptr, nullptr, nullptr,
    exl3dense_shape,
    nullptr, nullptr,
};

const RadKernelInfo kRef = {
    "ref_exl3_dequant_bf16", EXL3DENSE_OP, "quant",
    "the host oracle: exl3_decode.c's decode, both h128 transforms, one RNE bf16 conversion",
    "N%128==0, K%128==0, K_bits 1..8",
    "exl3k1..exl3k8, mul1|mcg|3inst",
    RAD_DOMAIN_HOST, 0,
    kConstraints, (int)(sizeof kConstraints / sizeof kConstraints[0]),
    nullptr, 0, nullptr,
    exl3dense_ref_init, exl3dense_ref_fini,
    exl3dense_ref_launch,
    nullptr, nullptr, nullptr,
    exl3dense_shape,
    nullptr, nullptr,
};

/* embed_tq (embed_tq.h): the token table quantised by rtn with a codebook under fwht128. */
const RadConstraint kEmbedTqConstraints[] = {
    RAD_CDIV("n_embd", 128),
};

const RadKernelInfo kEmbedTqDevice = {
    "embed_tq_gather", EMBED_TQ_OP, "vocab",
    "x[m] = bf16(H128(table[code] * scale)) of row tokens[m], one workgroup a token, the core's decode order",
    "n_embd % 128 == 0, bits 1..8; an id outside [0, n_vocab) writes a zero row",
    "i32 tokens, uB codes, bf16 scale per 128, f32 table, bf16 x",
    RAD_DOMAIN_DEVICE, 50,
    kEmbedTqConstraints, (int)(sizeof kEmbedTqConstraints / sizeof kEmbedTqConstraints[0]),
    nullptr, 0, nullptr,
    nullptr, nullptr,
    embed_tq_device_launch,
    nullptr, embed_tq_layout, nullptr,
    embed_tq_shape,
    nullptr, nullptr,
};

const RadKernelInfo kEmbedTqHost = {
    "ref_embed_tq", EMBED_TQ_OP, "vocab",
    "the host row: the same decode, products and butterfly in the same order",
    "n_embd % 128 == 0, bits 1..8",
    "i32 tokens, uB codes, bf16 scale per 128, f32 table, bf16 x",
    RAD_DOMAIN_HOST, 0,
    kEmbedTqConstraints, (int)(sizeof kEmbedTqConstraints / sizeof kEmbedTqConstraints[0]),
    nullptr, 0, nullptr,
    nullptr, nullptr,
    embed_tq_host_launch,
    nullptr, embed_tq_layout, nullptr,
    embed_tq_shape,
    nullptr, nullptr,
};

/* embed_exl3i (embed_exl3i.h): the token table as an exl3i trellis, gathered from the stored record. */
const RadConstraint kEmbedExl3iConstraints[] = {
    RAD_CDIV("n_embd", 128),
    RAD_CDIV("n_vocab", 128),
};

const RadKernelInfo kEmbedExl3iDevice = {
    "embed_exl3i_gather", EMBED_EXL3I_OP, "vocab",
    "x[m] = the exl3i table's row tokens[m]: a workgroup a (token, 128 columns) decodes its block's 64 tiles from the "
    "stored record, folds the 128 rows with the token's Hadamard signs, rotates, scales; the host row's order",
    "n_embd, n_vocab % 128 == 0, m even 2..128, mul1 / mul1i8 / mul1i4, natural or R16 rows; an id outside "
    "[0, n_vocab) writes a zero row",
    "i32 tokens, u32 record, f16 suh, f16 svh, bf16 x",
    RAD_DOMAIN_DEVICE, 50,
    kEmbedExl3iConstraints, (int)(sizeof kEmbedExl3iConstraints / sizeof kEmbedExl3iConstraints[0]),
    nullptr, 0, nullptr,
    nullptr, nullptr,
    embed_exl3i_device_launch,
    nullptr, embed_exl3i_layout, nullptr,
    embed_exl3i_shape,
    nullptr, nullptr,
};

const RadKernelInfo kEmbedExl3iHost = {
    "ref_embed_exl3i", EMBED_EXL3I_OP, "vocab",
    "the host row: the oracle's tile decode, then the same fold, butterfly and products in the same order",
    "n_embd, n_vocab % 128 == 0, m even 2..128",
    "i32 tokens, u32 record, f16 suh, f16 svh, bf16 x",
    RAD_DOMAIN_HOST, 0,
    kEmbedExl3iConstraints, (int)(sizeof kEmbedExl3iConstraints / sizeof kEmbedExl3iConstraints[0]),
    nullptr, 0, nullptr,
    nullptr, nullptr,
    embed_exl3i_host_launch,
    nullptr, embed_exl3i_layout, nullptr,
    embed_exl3i_shape,
    nullptr, nullptr,
};

}  /* namespace */

extern "C" uint32_t rad_plugin_abi_version(void) { return RAD_ABI_VERSION; }
RAD_PLUGIN_ABI_LAYOUT_EXPORT
extern "C" const RadPluginInfo* rad_plugin_info(void) { return &kInfo; }
extern "C" int rad_plugin_reference(void) { return 0; }

extern "C" int rad_kernel_reference(int i) {
#ifdef EXL3DENSE_WITH_DEVICE
    return i == 2 || i == 4 || i == 6 || i == 8;
#else
    (void)i;
    return 1;
#endif
}

extern "C" int rad_kernel_schema_count(void) {
    return exl3dense_linear_schema_count() + exl3dense_schema_count() + 2;
}

extern "C" const RadOpSchema* rad_kernel_schema_at(int i) {
    const int nl = exl3dense_linear_schema_count();
    const int nd = exl3dense_schema_count();
    if (i < nl) return exl3dense_linear_schema_at(i);
    if (i < nl + nd) return exl3dense_schema_at(i - nl);
    return i == nl + nd ? embed_tq_schema() : i == nl + nd + 1 ? embed_exl3i_schema() : nullptr;
}

extern "C" int rad_kernel_count(void) {
#ifdef EXL3DENSE_WITH_DEVICE
    return 9;
#else
    return 4;
#endif
}

extern "C" const RadKernelInfo* rad_kernel_at(int i) {
#ifdef EXL3DENSE_WITH_DEVICE
    switch (i) {
    case 0: return &kLinearDecode;
    case 1: return &kLinearPrefill;
    case 2: return &kLinearRef;
    case 3: return &kDevice;
    case 4: return &kRef;
    case 5: return &kEmbedTqDevice;
    case 6: return &kEmbedTqHost;
    case 7: return &kEmbedExl3iDevice;
    case 8: return &kEmbedExl3iHost;
    default: return nullptr;
    }
#else
    switch (i) {
    case 0: return &kLinearRef;
    case 1: return &kRef;
    case 2: return &kEmbedTqHost;
    case 3: return &kEmbedExl3iHost;
    default: return nullptr;
    }
#endif
}
