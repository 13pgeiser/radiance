/* r2d_shapes.cpp -- operand shape/fill descriptors for libr2d (pure host C++).
 *
 * Without these, a tool that has to call a kernel cold (rad-kbench) skips it by name instead of
 * filling operands, so every row that has them is a row the library can be checked on. The
 * builders are the shared ones in kernelcommon/rad_gpu_shapes.h, which every device library uses,
 * so a geometry means the same thing here as in libr3d's and libr4d's hooks.
 */
#include "r2d_args.h"
#include "r2d_plugin.h"
#include "rad_gpu_shapes.h"

#include <cstdint>
#include <cstring>

namespace {

using rad_gpu_shapes::opd;
using rad_gpu_shapes::opd_idx;
using rad_gpu_shapes::opd_none;
using rad_gpu_shapes::pick;

#define R2D_PICK(list) return pick(out, operand, (list), (int)(sizeof(list) / sizeof((list)[0])))

int64_t gi(const RadParam* p, int n_p, const char* k, int64_t dflt) {
    return rad_param_getdim(p, n_p, k, dflt);
}

const char* gs(const RadParam* p, int n_p, const char* k) {
    return rad_param_gets(p, n_p, k, nullptr);
}

uint32_t act_dt(const RadParam* p, int n_p) {
    const char* s = gs(p, n_p, "dtype");
    const uint32_t dt = rad_dtype_parse(s);
    return dt == (uint32_t)RAD_DT_INVALID ? (uint32_t)RAD_BF16 : dt;
}

} /* namespace */

extern "C" {

int r2d_shape_gemm_bf16(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), N = gi(p, n_p, "N", 0), K = gi(p, n_p, "K", 0);
    if (M <= 0 || N <= 0 || K <= 0) return RAD_E_UNSUPPORTED;
    const RadOpdDesc list[] = { opd(D, M, K), opd(D, N, K), opd(D, M, N) };
    R2D_PICK(list);
}

/* gemm_nt_bias's: a, b, bias, res, y, as in the schema and in libr3d's and libr4d's hooks of the
 * same op, so one fixture covers all three. The bias is drawn at the activation dtype: that is
 * what a checkpoint's own tower ships, and a converted f32 one is the same values widened. */
int r2d_shape_gemm_nt_bias(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), N = gi(p, n_p, "N", 0), K = gi(p, n_p, "K", 0);
    if (M <= 0 || N <= 0 || K <= 0) return RAD_E_UNSUPPORTED;
    const RadOpdDesc list[] = { opd(D, M, K), opd(D, N, K), opd(D, N), opd(D, M, N),
                                opd(D, M, N) };
    R2D_PICK(list);
}

/* gemm_nt_q at i8a8h / group 256 (IQ8R): int8 codes both sides, one f32 a (row, group) for the
 * activation and one bf16 a (row, group) for the weight -- the stored level the layout joins at load
 * -- then the bf16 output. `a_sum` and `b_ref` are absent: they belong to the zero-point and mxfp4
 * grids, which this row does not read. */
int r2d_shape_gemm_i8a8h(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), N = gi(p, n_p, "N", 0), K = gi(p, n_p, "K", 0);
    const int64_t group = gi(p, n_p, "group", 256);
    if (M <= 0 || N <= 0 || K <= 0 || group <= 0) return RAD_E_UNSUPPORTED;
    const int64_t ng = (K + group - 1) / group;
    const RadOpdDesc list[] = { opd((uint32_t)RAD_I8, M, K),     /* a */
                                opd((uint32_t)RAD_F32, M, ng),    /* a_scale */
                                opd((uint32_t)RAD_I8, N, K),      /* b */
                                opd((uint32_t)RAD_BF16, N, ng),   /* b_scale */
                                opd((uint32_t)RAD_BF16, M, N),    /* y */
                                opd_none(),                       /* a_sum */
                                opd_none() };                     /* b_ref */
    R2D_PICK(list);
}

/* ================================================================== the rotated int8 producers
 *
 * `x`/`gate_up` at the activation dtype, the codes [M, n] int8, one f32 scale per `group` of
 * columns, and the optional bf16 output each schema carries (the unrotated norm output or the
 * unrotated product). `group` is IQ8R's 256 and n is whole 256s -- what the library's rows claim --
 * so a geometry outside that band is not described at all rather than described as something the
 * kernel would not produce. */
static int64_t i8g_ngroups(const RadParam* p, int n_p, int64_t n) {
    const int64_t grp = gi(p, n_p, "group", 0);
    if (n <= 0 || grp <= 0 || n % grp) return -1;
    return n / grp;
}

/* rmsnorm_had_quant_i8g: `x`, `residual`:inout?, `w`w -> `q`, `scale`, `out_bf16`?. */
int r2d_shape_rmsnorm_had_quant_i8g(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0);
    const int64_t ng = i8g_ngroups(p, n_p, n);
    if (M <= 0 || ng <= 0) return RAD_E_UNSUPPORTED;
    const RadOpdDesc list[] = { opd(D, M, n), opd(D, M, n), opd(D, n), opd((uint32_t)RAD_I8, M, n),
                                opd((uint32_t)RAD_F32, M, ng), opd(D, M, n) };
    R2D_PICK(list);
}

/* had_quant_act_i8g: `x` -> `q`, `scale`. */
int r2d_shape_had_quant_act_i8g(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0);
    const int64_t ng = i8g_ngroups(p, n_p, n);
    if (M <= 0 || ng <= 0) return RAD_E_UNSUPPORTED;
    const RadOpdDesc list[] = { opd(D, M, n), opd((uint32_t)RAD_I8, M, n),
                                opd((uint32_t)RAD_F32, M, ng) };
    R2D_PICK(list);
}

/* gated_had_quant_i8g: `gate_up` -> `q`, `scale`, `out_bf16`?. The packed plane is [M, 2n]. */
int r2d_shape_gated_had_quant_i8g(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0);
    const int64_t ng = i8g_ngroups(p, n_p, n);
    if (M <= 0 || ng <= 0) return RAD_E_UNSUPPORTED;
    const RadOpdDesc list[] = { opd(D, M, 2 * n), opd((uint32_t)RAD_I8, M, n),
                                opd((uint32_t)RAD_F32, M, ng), opd(D, M, n) };
    R2D_PICK(list);
}

/* gate_had_quant_i8g: `gate`, `x` -> `q`, `scale`, `out_bf16`?. Two sources, one row each: the
 * gate is the column view of a [q|gate] projection whose pitch the launch reads off the operand. */
int r2d_shape_gate_had_quant_i8g(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0);
    const int64_t ng = i8g_ngroups(p, n_p, n);
    if (M <= 0 || ng <= 0) return RAD_E_UNSUPPORTED;
    const RadOpdDesc list[] = { opd(D, M, n), opd(D, M, n), opd((uint32_t)RAD_I8, M, n),
                                opd((uint32_t)RAD_F32, M, ng), opd(D, M, n) };
    R2D_PICK(list);
}

/* attn_paged over a bf16 cache: q, kv_cache, block_table, seqused, no descales, out. The same
 * eight operands libr3d's and libr4d's hooks describe, so one fixture covers both. */
int r2d_shape_attn_paged(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M   = gi(p, n_p, "q_len", 0);
    const int64_t hd  = gi(p, n_p, "head_dim", 0);
    const int64_t bs  = gi(p, n_p, "block_size", 16);
    const int64_t gqa = gi(p, n_p, "gqa", 1);
    const int64_t nh  = gi(p, n_p, "n_head", gqa);
    if (M <= 0 || hd <= 0 || bs <= 0 || gqa <= 0 || nh <= 0 || nh % gqa) return RAD_E_UNSUPPORTED;
    const int64_t kvh = nh / gqa;
    int64_t ctx = gi(p, n_p, "ctx", 0);
    if (ctx < M) ctx = M;
    const int64_t max_blocks = (ctx + bs - 1) / bs;

    const uint32_t Q  = rad_dtype_parse(gs(p, n_p, "q_dtype"));
    const uint32_t kv = rad_dtype_parse(gs(p, n_p, "kv_dtype"));
    const uint32_t QT = Q == (uint32_t)RAD_DT_INVALID ? (uint32_t)RAD_BF16 : Q;
    const uint32_t KV = kv == (uint32_t)RAD_DT_INVALID ? QT : kv;

    const RadOpdDesc list[] = {
        opd(QT, M, nh, hd),                       /* q */
        opd(KV, max_blocks, kvh, bs, 2 * hd),     /* kv_cache: K then V in each token's row */
        opd_idx(1, max_blocks, -1, 0, max_blocks),/* block_table: a page table, ids may repeat */
        opd_idx(1, 0, ctx),                       /* seqused: a constant, not a draw */
        opd_none(),                               /* k_descale */
        opd_none(),                               /* v_descale */
        opd_none(),                               /* cu_seqlens: the rectangular reading */
        opd(QT, M, nh, hd)                        /* out */
    };
    R2D_PICK(list);
}

/* moe_scatter's: the routing in, the same slots sorted by expert out, then the offsets and the
 * counts, as libref's hook describes them so that one fixture covers every library's row. The ids
 * draw over the whole router, [0, n_expert), which exercises the sort rather than the dropping of
 * the slots that went to another rank. */
int r2d_shape_moe_scatter(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), ne = gi(p, n_p, "n_expert", 0);
    const int64_t k = gi(p, n_p, "top_k", 0);
    if (M <= 0 || ne <= 0 || k <= 0) return RAD_E_UNSUPPORTED;
    const RadOpdDesc list[] = { opd_idx(M, k, ne), opd((uint32_t)RAD_I32, M * k),
                                opd((uint32_t)RAD_I32, ne + 1), opd((uint32_t)RAD_I32, ne) };
    R2D_PICK(list);
}

/* moe_gather's: one row of `y_expert` a sorted slot, one row of route weights a token (top_k
 * entries of it), the flattened slot table, the shared pair and the output. `sorted_tok` is a
 * reading of a permutation -- a repeat would let two rows claim one (token, slot) -- so it is drawn
 * unique over the same range, exactly as libref describes it. */
int r2d_shape_moe_gather(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0), k = gi(p, n_p, "top_k", 0);
    if (M <= 0 || n <= 0 || k <= 0) return RAD_E_UNSUPPORTED;
    const RadOpdDesc list[] = { opd(D, M * k, n), opd(D, M, k),
                                opd_idx(M * k, M * k, -1, (uint32_t)RAD_OPD_F_IDX_UNIQUE),
                                opd(D, M, n), opd(D, M), opd(D, M, n) };
    R2D_PICK(list);
}

/* logits_gemm's: the activation rows, the head, f32 logits. The head is described at its logical
 * shape at the activation dtype -- what a container's int8 head decodes to -- which is what libref
 * describes too, so both rows of the op share one description and one fixture covers the op
 * whichever head it was recorded from. */
int r2d_shape_logits_gemm(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), nv = gi(p, n_p, "n_vocab", 0);
    const int64_t ne = gi(p, n_p, "n_embd", 0);
    if (M <= 0 || nv <= 0 || ne <= 0) return RAD_E_UNSUPPORTED;
    const RadOpdDesc list[] = { opd(D, M, ne), opd(D, nv, ne), opd((uint32_t)RAD_F32, M, nv) };
    R2D_PICK(list);
}

} /* extern "C" */
