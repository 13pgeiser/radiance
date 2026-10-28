/* exports.cpp -- exl3dense's plugin export block.
 *
 * Five ops: `exl3_dense` (the fused dense EXL3 projection: decode inside the GEMM, exllamav3's
 * rounding order), `exl3dense_gemm_f16` (one plain f16 weight times a bf16 activation, fp32 sums
 * over k ascending -- the GDN a/b projections, which the engine's `gemm_nt` cannot be handed),
 * `exl3dense_copy_cols` (one bf16 block into a column window of a wider buffer --
 * the scatter a `gemm_nt` cannot do, since it refuses a strided output), `exl3dense_dump` (a
 * debugging tap: one activation appended to the file EXL3DENSE_DUMP names, and inert without it) and
 * `exl3_dequant_bf16` (the canonical weight as bf16, kept for callers that want the weight itself). `exl3_dense` takes the weight as three weight operands, one canonical plane
 * each (codes, suh, svh): codes and svh are stored as this rank's dense rows (a shard is such a
 * slice, so a tensor-parallel declaration is materialised rather than mapped), suh as it lies. Each has a host reference row beside its device rows (`rad_kernel_reference`),
 * so a card-less machine can check the shape and run the oracle while the engine refuses a
 * reference row for serving. `rad_plugin_reference` stays 0 because the library is mixed, as
 * spechub's is.
 *
 * The two device rows of `exl3_dense` are the bands: M <= 16 is the decode band (one workgroup per
 * 128 output rows, the row tile as small as the pass allows) and M >= 17 the prefill band (32-row
 * tiles, grid.y over the row count). Both give the same bits; the split is dispatch only.
 */
#include "exl3dense.h"
#include "exl3dense_copy.h"
#include "exl3dense_dump.h"
#include "exl3dense_gemm_f16.h"
#include "exl3dense_linear.h"
#include "embed_q.h"
extern "C" int exl3dense_wmma_launch(const RadArgs* a, RadStream stream);
extern "C" int64_t exl3dense_wmma_scratch(const RadArgs* a);

namespace {

const RadConstraint kLinearConstraints[] = {
    RAD_CDIV("N", 128),
    RAD_CDIV("K", 128),
    RAD_CIN("dtype", "exl3k2 exl3k3 exl3k4 exl3k5 exl3k6 exl3k7 exl3k8 u2 u3 u4 u5 u6 u7 u8"),
    RAD_CIN("codebook", "mul1 mcg 3inst"),
};

const RadConstraint kLinearDecodeConstraints[] = {
    RAD_CLE("M", EXL3DENSE_LINEAR_DECODE_M),
    RAD_CDIV("N", 128),
    RAD_CDIV("K", 128),
    RAD_CIN("dtype", "exl3k2 exl3k3 exl3k4 exl3k5 exl3k6 exl3k7 exl3k8 u2 u3 u4 u5 u6 u7 u8"),
    RAD_CIN("codebook", "mul1 mcg 3inst"),
};

const RadConstraint kLinearPrefillConstraints[] = {
    /* Covers every band: the engine bands M (e.g. "M<=512") and a row must cover the band. */
    RAD_CGE("M", 1),
    RAD_CDIV("N", 128),
    RAD_CDIV("K", 128),
    RAD_CIN("dtype", "exl3k2 exl3k3 exl3k4 exl3k5 exl3k6 exl3k7 exl3k8 u2 u3 u4 u5 u6 u7 u8"),
    RAD_CIN("codebook", "mul1 mcg 3inst"),
};

const RadConstraint kLinearWmmaConstraints[] = {
    RAD_CGE("M", EXL3DENSE_LINEAR_DECODE_M + 1),
    RAD_CDIV("N", 128),
    RAD_CDIV("K", 128),
    RAD_CIN("dtype", "exl3k2 exl3k3 exl3k4 exl3k5 exl3k6 exl3k7"),
    RAD_CIN("codebook", "mul1"),
};

const RadConstraint kConstraints[] = {
    RAD_CDIV("N", 128),
    RAD_CDIV("K", 128),
    RAD_CIN("dtype", "exl3k2 exl3k3 exl3k4 exl3k5 exl3k6 exl3k7 exl3k8"),
    RAD_CIN("codebook", "mul1 mcg 3inst"),
};

const RadConstraint kCopyConstraints[] = {
    /* One row group a workgroup and a band's bound for M, so a row covers every band. */
    RAD_CGE("M", 1), RAD_CLE("M", 65535),
    RAD_CGE("N", 1), RAD_CGE("dst_pitch", 1), RAD_CGE("dst_col", 0),
};

const RadKernelInfo kCopyDevice = {
    "exl3dense_copy_cols", EXL3DENSE_COPY_OP, "copy",
    "y[m*dst_pitch + dst_col + n] = src[m*N + n]: one contiguous bf16 block into a column window of "
    "a wider buffer, every other column untouched",
    "M <= 65535 (a capacity: the rows come from the operands), dst_col + N <= dst_pitch",
    "bf16 in, bf16 out, a strided destination",
    RAD_DOMAIN_DEVICE, 50,
    kCopyConstraints, (int)(sizeof kCopyConstraints / sizeof kCopyConstraints[0]),
    nullptr, 0, nullptr,
    nullptr, nullptr,
    exl3dense_copy_device_launch,
    nullptr, nullptr, nullptr,
    exl3dense_copy_shape,
    nullptr, nullptr,
};

const RadKernelInfo kCopyRef = {
    "ref_exl3dense_copy_cols", EXL3DENSE_COPY_OP, "copy",
    "the host reference: one row at a time, a plain bf16 copy",
    "M <= 65535 (a capacity), dst_col + N <= dst_pitch",
    "bf16 in, bf16 out, a strided destination",
    RAD_DOMAIN_HOST, 0,
    kCopyConstraints,
    (int)(sizeof kCopyConstraints / sizeof kCopyConstraints[0]),
    nullptr, 0, nullptr,
    nullptr, nullptr,
    exl3dense_copy_ref_launch,
    nullptr, nullptr, nullptr,
    exl3dense_copy_shape,
    nullptr, nullptr,
};

/* The dump: no output and no weights, so it changes nothing in the graph. One row per domain; the
 * device row copies the operand off the stream, the host row reads it in place. */
const RadConstraint kDumpConstraints[] = {
    RAD_CGE("M", 1), RAD_CGE("n", 1),
};

const RadKernelInfo kDumpDevice = {
    "exl3dense_dump", EXL3DENSE_DUMP_OP, "debug",
    "appends the activation's rows*n values as f32 (little-endian) to $EXL3DENSE_DUMP behind a "
    "'exl3dense_dump tag=.. rows=.. n=..' header; inert when the variable is unset",
    "M (a capacity) <= the band's bound; x read as a matrix view (rows from axis 0, stride[0])",
    "bf16 or f32 in; no output, no weights",
    RAD_DOMAIN_DEVICE, 50,
    kDumpConstraints, (int)(sizeof kDumpConstraints / sizeof kDumpConstraints[0]),
    nullptr, 0, nullptr,
    nullptr, nullptr,
    exl3dense_dump_device_launch,
    nullptr, nullptr, nullptr,
    exl3dense_dump_shape,
    nullptr, nullptr,
};

const RadKernelInfo kDumpRef = {
    "ref_exl3dense_dump", EXL3DENSE_DUMP_OP, "debug",
    "the host row of the dump: converts in place and appends through the same writer",
    "M (a capacity) <= the band's bound; x read as a matrix view",
    "bf16 or f32 in; no output, no weights",
    RAD_DOMAIN_HOST, 0,
    kDumpConstraints, (int)(sizeof kDumpConstraints / sizeof kDumpConstraints[0]),
    nullptr, 0, nullptr,
    nullptr, nullptr,
    exl3dense_dump_ref_launch,
    nullptr, nullptr, nullptr,
    exl3dense_dump_shape,
    nullptr, nullptr,
};

const RadConstraint kEmbedQConstraints[] = {
    RAD_CDIV("n_embd", 4),
    RAD_CIN("dtype", "bf16"),
};

const RadPluginInfo kInfo = {
    RAD_PLUGIN_KERNEL, "exl3dense", "0.2.0",
    "canonical EXL3 dense linears (fused projection, exllamav3's rounding order), the weight as "
    "bf16, and the column-window copy a strided GEMM needs",
#ifdef EXL3DENSE_WITH_DEVICE
    "gfx1201",
#else
    "host",
#endif
};

const RadKernelInfo kLinearDecode = {
    "exl3_dense_gemv", EXL3DENSE_LINEAR_OP, "gemm",
    "y[m,n] = f16(had128(sum_k f16(had128(f16(a[m,k] * suh[k]))) * What[n,k])[n%128] * svh[n]); "
    "the trellis decoded in LDS per 128-column block, fp32 sums over k ascending, from the joined "
    "codes+suh+svh weight operand",
    "M <= 16; N%128==0, K%128==0, K_bits 2..8",
    "f16 or bf16 a, codes u2..u8 (dtype exl3k2..k8 or u2..u8), mul1|mcg|3inst, f16 y",
    RAD_DOMAIN_DEVICE, 50,
    kLinearDecodeConstraints,
    (int)(sizeof kLinearDecodeConstraints / sizeof kLinearDecodeConstraints[0]),
    nullptr, 0, nullptr,
    nullptr, nullptr,
    exl3dense_linear_decode_launch,
    nullptr, exl3dense_linear_layout, exl3dense_linear_relayout,
    exl3dense_linear_shape, exl3dense_linear_unrelayout, nullptr,
};

const RadKernelInfo kLinearPrefill = {
    "exl3_dense_tiled", EXL3DENSE_LINEAR_OP, "gemm",
    "the same bits at prefill row counts: a 32-row activation tile a workgroup, the trellis decoded "
    "in LDS once per (row tile, N tile, 128-column block)",
    "M > 16; N%128==0, K%128==0, K_bits 2..8",
    "f16 or bf16 a, codes u2..u8 (dtype exl3k2..k8 or u2..u8), mul1|mcg|3inst, f16 y",
    RAD_DOMAIN_DEVICE, 40,
    kLinearPrefillConstraints,
    (int)(sizeof kLinearPrefillConstraints / sizeof kLinearPrefillConstraints[0]),
    nullptr, 0, nullptr,
    nullptr, nullptr,
    exl3dense_linear_prefill_launch,
    nullptr, exl3dense_linear_layout, exl3dense_linear_relayout,
    exl3dense_linear_shape, exl3dense_linear_unrelayout, nullptr,
};

const RadKernelInfo kLinearRef = {
    "ref_exl3_dense", EXL3DENSE_LINEAR_OP, "gemm",
    "the host reference: the same prologue, fp32 sums over k ascending, output rotation and svh, "
    "one RNE f16 store",
    "N%128==0, K%128==0, K_bits 2..8, any M the grid reaches",
    "f16 or bf16 a, codes u2..u8 (dtype exl3k2..k8 or u2..u8), mul1|mcg|3inst, f16 y",
    RAD_DOMAIN_HOST, 0,
    kLinearConstraints,
    (int)(sizeof kLinearConstraints / sizeof kLinearConstraints[0]),
    nullptr, 0, nullptr,
    exl3dense_linear_ref_init, exl3dense_linear_ref_fini,
    exl3dense_linear_ref_launch,
    nullptr, exl3dense_linear_layout, exl3dense_linear_relayout,
    exl3dense_linear_shape, exl3dense_linear_unrelayout, nullptr,
};

/* One workgroup a row and a band's bound for M, so a row covers every band. N and K carry no
 * alignment: each thread walks one output column's whole K. */
const RadConstraint kGemmF16Constraints[] = {
    RAD_CGE("M", 1), RAD_CLE("M", 65535),
    RAD_CGE("N", 1), RAD_CGE("K", 1),
};

const RadKernelInfo kGemmF16Device = {
    "exl3dense_gemm_f16", EXL3DENSE_GEMM_F16_OP, "gemm",
    "y[m,n] = bf16(sum over k ascending of float(a[m,k]) * float(w[n,k])): one plain f16 weight "
    "[N,K] times a bf16 activation matrix view, fp32 accumulation, no fused multiply-add",
    "M <= 65535 (a capacity: the rows come from the operands); a's row pitch >= K; w dense [N,K]",
    "bf16 a, f16 w, bf16 or f32 y",
    RAD_DOMAIN_DEVICE, 50,
    kGemmF16Constraints, (int)(sizeof kGemmF16Constraints / sizeof kGemmF16Constraints[0]),
    nullptr, 0, nullptr,
    nullptr, nullptr,
    exl3dense_gemm_f16_device_launch,
    nullptr, nullptr, nullptr,
    exl3dense_gemm_f16_shape,
    nullptr, nullptr,
};

const RadKernelInfo kGemmF16Ref = {
    "ref_exl3dense_gemm_f16", EXL3DENSE_GEMM_F16_OP, "gemm",
    "the host reference: one output column at a time, k ascending, fp32, no FMA",
    "M <= 65535 (a capacity); a's row pitch >= K; w dense [N,K]",
    "bf16 a, f16 w, bf16 or f32 y",
    RAD_DOMAIN_HOST, 0,
    kGemmF16Constraints,
    (int)(sizeof kGemmF16Constraints / sizeof kGemmF16Constraints[0]),
    nullptr, 0, nullptr,
    nullptr, nullptr,
    exl3dense_gemm_f16_ref_launch,
    nullptr, nullptr, nullptr,
    exl3dense_gemm_f16_shape,
    nullptr, nullptr,
};

const RadKernelInfo kDevice = {
    "exl3_dequant_bf16", EXL3DENSE_OP, "quant",
    "y[n,k] = bf16(full EXL3 decode) in exl3_decode_rows' operation order",
    "N%128==0, K%128==0, K_bits 2..8",
    "exl3k2..exl3k8, mul1|mcg|3inst",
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
    "N%128==0, K%128==0, K_bits 2..8",
    "exl3k2..exl3k8, mul1|mcg|3inst",
    RAD_DOMAIN_HOST, 0,
    kConstraints, (int)(sizeof kConstraints / sizeof kConstraints[0]),
    nullptr, 0, nullptr,
    exl3dense_ref_init, exl3dense_ref_fini,
    exl3dense_ref_launch,
    nullptr, nullptr, nullptr,
    exl3dense_shape,
    nullptr, nullptr,
};

const RadKernelInfo kLinearWmma = {
    "exl3_dense_wmma", EXL3DENSE_LINEAR_OP, "gemm",
    "the prefill band on the matrix cores: the activation rotated once into scratch, a weight tile "
    "decoded once into a WMMA fragment and multiplied with 4 activation row blocks, the n-Hadamard, "
    "svh and the bf16 store in the epilogue; f32 sums, the WMMA's own order within a 16-step",
    "M > 16; N%128==0, K%128==0, K_bits 2..7, mul1",
    "f16 or bf16 a, exl3k2..exl3k7, mul1, bf16 or f32 y",
    RAD_DOMAIN_DEVICE, 50,
    kLinearWmmaConstraints, (int)(sizeof kLinearWmmaConstraints / sizeof kLinearWmmaConstraints[0]),
    nullptr, 0, nullptr,
    nullptr, nullptr,
    exl3dense_wmma_launch,
    exl3dense_wmma_scratch, exl3dense_linear_layout, exl3dense_linear_relayout,
    exl3dense_linear_shape, exl3dense_linear_unrelayout, nullptr,
};

const RadKernelInfo kEmbedQ = {
    "embed_lookup_q_e4m3", EXL3DENSE_EMBED_Q_OP, "vocab",
    "x[m] = bf16(f32(e4m3[wte[id]]) * scale): the gather from a plain fp8_e4m3 plane with the "
    "scale its own f32 tensor, one thread a quad of entries",
    "any n_embd a multiple of 4 and any n_vocab; a negative or out-of-range id writes a zero row",
    "i32 tokens, fp8_e4m3 table, f32 scale, bf16 output",
    RAD_DOMAIN_DEVICE, 60,
    kEmbedQConstraints, (int)(sizeof kEmbedQConstraints / sizeof kEmbedQConstraints[0]),
    nullptr, 0, nullptr,
    nullptr, nullptr,
    embed_q_launch,
    nullptr, embed_q_layout, nullptr,
    nullptr,
    nullptr, nullptr,
};

}  /* namespace */

extern "C" uint32_t rad_plugin_abi_version(void) { return RAD_ABI_VERSION; }
extern "C" const RadPluginInfo* rad_plugin_info(void) { return &kInfo; }
extern "C" int rad_plugin_reference(void) { return 0; }

extern "C" int rad_kernel_reference(int i) {
#ifdef EXL3DENSE_WITH_DEVICE
    return i == 2 || i == 4 || i == 6 || i == 8 || i == 10;
#else
    (void)i;
    return 1;
#endif
}

extern "C" int rad_kernel_schema_count(void) {
    return exl3dense_linear_schema_count() + exl3dense_copy_schema_count() +
           exl3dense_dump_schema_count() + exl3dense_gemm_f16_schema_count() +
           exl3dense_schema_count();
}

extern "C" const RadOpSchema* rad_kernel_schema_at(int i) {
    const int nl = exl3dense_linear_schema_count();
    const int nc = exl3dense_copy_schema_count();
    const int nd = exl3dense_dump_schema_count();
    const int ng = exl3dense_gemm_f16_schema_count();
    if (i < nl) return exl3dense_linear_schema_at(i);
    if (i < nl + nc) return exl3dense_copy_schema_at(i - nl);
    if (i < nl + nc + nd) return exl3dense_dump_schema_at(i - nl - nc);
    if (i < nl + nc + nd + ng) return exl3dense_gemm_f16_schema_at(i - nl - nc - nd);
    return exl3dense_schema_at(i - nl - nc - nd - ng);
}

extern "C" int rad_kernel_count(void) {
#ifdef EXL3DENSE_WITH_DEVICE
    return 13;
#else
    return 5;
#endif
}

extern "C" const RadKernelInfo* rad_kernel_at(int i) {
#ifdef EXL3DENSE_WITH_DEVICE
    switch (i) {
    case 0: return &kLinearDecode;
    case 1: return &kLinearPrefill;
    case 2: return &kLinearRef;
    case 3: return &kCopyDevice;
    case 4: return &kCopyRef;
    case 5: return &kDumpDevice;
    case 6: return &kDumpRef;
    case 7: return &kDevice;
    case 8: return &kRef;
    case 9: return &kGemmF16Device;
    case 10: return &kGemmF16Ref;
    case 11: return &kEmbedQ;
    case 12: return &kLinearWmma;
    default: return nullptr;
    }
#else
    switch (i) {
    case 0: return &kLinearRef;
    case 1: return &kCopyRef;
    case 2: return &kDumpRef;
    case 3: return &kRef;
    case 4: return &kGemmF16Ref;
    default: return nullptr;
    }
#endif
}
