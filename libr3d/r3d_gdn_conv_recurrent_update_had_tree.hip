/* r3d_gdn_conv_recurrent_update_had_tree.hip -- the gated-delta-net fold over a tree verify
 * with the rotated int8 codes of its output: gdn_conv_recurrent_update_tree, then
 * had_quant_act_i8g over `o`, as the two libr3d rows behind one op.
 *
 * The op is defined as the tree row's `o` (bf16) then had_quant_act_i8g over it, and this shim is
 * exactly that pair on the caller's stream. The fold is given all nineteen operands with the two
 * code slots (`o_q`/`o_scale`) zeroed, so its own quantiser is not selected and `spec_parent`
 * (operand 18) still reaches it; the codes are the separate row's, so the pair's bytes are the two
 * libr3d rows run one after the other by construction.
 *
 * Group 128, or 256 for IQ8R: one scale per two value heads, each head still rotated on its own.
 * At 256 the quantiser is given `o` as a [tokens, n_head_v * head_v] view (its group runs along the last axis).
 */
#include "r3d.h"
#include "r3d_args.h"
#include "r3d_plugin.h"
extern "C" int r3dh_rad_had_quant_act_i8g(const RadArgs*, RadStream);   /* r3dh_quant_act_fp8.hip: the quantiser's chained form */

namespace {

/* gdn_conv_recurrent_update_had_tree's operand order: the fold's, then spec_parent. */
enum { OPD_HAD_X = 0, OPD_HAD_CW, OPD_HAD_CB, OPD_HAD_CSTATE, OPD_HAD_CIDX, OPD_HAD_A, OPD_HAD_B,
       OPD_HAD_ALOG, OPD_HAD_DTB, OPD_HAD_STATE, OPD_HAD_SIDX, OPD_HAD_NACC, OPD_HAD_CU,
       OPD_HAD_Z, OPD_HAD_NORMW, OPD_HAD_O, OPD_HAD_OQ, OPD_HAD_OS, OPD_HAD_PAR };

}  // namespace

extern "C" int64_t r3d_gdn_conv_recurrent_update_had_tree_scratch(const RadArgs* a) {
    if (!a) return 0;
    const RadTensor* o = r3d_opt(a, OPD_HAD_O);
    if (r3d_p(o) && o->dtype == RAD_BF16) return 0;   /* given: the launch writes it in place */
    /* The update writes `o` [tokens, n_head_v, head_v]; without the operand both the head count
     * and the token count come from the parameters. No guess: an absent n_head_v means the
     * caller must pass `o`, so the scratch is zero and the shim refuses. */
    const long long T = r3d_geti_or(a, "q_len", 0);
    const long long H = r3d_geti_or(a, "n_head_v", 0);
    const long long V = r3d_geti_or(a, "head_v", 0);
    if (T <= 0 || H <= 0 || V <= 0) return 0;
    return T * H * V * 2;
}

extern "C" int r3d_rad_gdn_conv_recurrent_update_had_tree(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < OPD_HAD_PAR + 1) return R3D_NO(RAD_E_INVAL);
    const long long grp = r3d_geti_or(a, "group", 128);
    if (grp != 128 && grp != 256) return R3D_NO(RAD_E_SHAPE);
    const RadTensor* o  = r3d_opt(a, OPD_HAD_O);
    const RadTensor* oq = r3d_opt(a, OPD_HAD_OQ);
    const RadTensor* os = r3d_opt(a, OPD_HAD_OS);
    if (!r3d_wp(oq) || !r3d_wp(os)) return R3D_NO(RAD_E_INVAL);
    if (oq->dtype != RAD_I8) return R3D_NO(RAD_E_DTYPE);
    if (os->dtype != RAD_F32) return R3D_NO(RAD_E_DTYPE);

    RadTensor t[OPD_HAD_PAR + 1];
    for (int i = 0; i <= OPD_HAD_PAR; ++i) t[i] = a->t[i];
    /* No codes: the fold writes the bf16 `o` and nothing else, so `o_q`/`o_scale` are cut off
     * while `spec_parent` (18) still reaches it. */
    t[OPD_HAD_OQ] = RadTensor{};
    t[OPD_HAD_OS] = RadTensor{};

    RadArgs u = *a;
    u.t = t;
    u.n_t = OPD_HAD_PAR + 1;
    if (!r3d_p(o) || o->dtype != RAD_BF16) {
        /* The intermediate was not given: `o` lives in the row's scratch, as a dense bf16
         * [q_len, n_head_v, head_v] plane. */
        const long long T = r3d_geti_or(a, "q_len", 0);
        const long long H = r3d_geti_or(a, "n_head_v", 0);
        const long long V = r3d_geti_or(a, "head_v", 0);
        if (T <= 0 || H <= 0 || V <= 0) return R3D_NO(RAD_E_INVAL);
        const int64_t need = T * H * V * 2;
        if (!a->scratch || a->scratch_bytes < (size_t)need) return R3D_NO(RAD_E_SCRATCH);
        RadTensor sc{};
        sc.data = a->scratch;
        sc.dtype = RAD_BF16;
        sc.rank = 3;
        sc.shape[0] = T; sc.shape[1] = H; sc.shape[2] = V;
        sc.stride[0] = H * V; sc.stride[1] = V; sc.stride[2] = 1;
        t[OPD_HAD_O] = sc;
    }

    const int rc = r3d_rad_gdn_conv_recurrent_update_tree(&u, s);
    if (rc != RAD_OK) return rc;

    RadTensor ot = t[OPD_HAD_O];
    if (grp == 256) {
        /* one scale per two value heads: the quantiser reads its group along the last axis, so
         * [T, H, V] must be seen as [T, H*V] (a rank-2 `o` already is). */
        if (ot.rank == 3) {
            if (!r3d_contig(&ot)) return R3D_NO(RAD_E_STRIDE);
            ot.shape[1] = ot.shape[1] * ot.shape[2]; ot.shape[2] = 0;
            ot.stride[1] = 1; ot.stride[2] = 0; ot.stride[0] = ot.shape[1];
            ot.rank = 2;
        }
        if (ot.rank != 2 || ot.shape[1] % 256) return R3D_NO(RAD_E_SHAPE);
    }
    /* libhalo's quantiser (r3dh_quant_act_fp8.hip) reads rows as dim 0 and K as the rest of `o`, and wants rank-2 codes and scales: hand it
     * [T, H*V] views. The bytes are the same: a group runs along the contiguous last axis, and at group 128 each head is one group. */
    if (!r3d_contig(&ot) || !r3d_contig(oq) || !r3d_contig(os)) return R3D_NO(RAD_E_STRIDE);
    const long long qT = ot.shape[0];
    long long qK = 1;
    for (uint32_t i = 1; i < ot.rank; ++i) qK *= ot.shape[i];
    if (qT <= 0 || qK <= 0 || qK % grp) return R3D_NO(RAD_E_SHAPE);
    if (r3d_numel(oq) < qT * qK || r3d_numel(os) < qT * (qK / grp)) return R3D_NO(RAD_E_SHAPE);
    auto flat2 = [](RadTensor v, long long rows, long long cols) {
        v.rank = 2; v.shape[0] = rows; v.shape[1] = cols; v.shape[2] = 0;
        v.stride[0] = cols; v.stride[1] = 1; v.stride[2] = 0;
        return v;
    };
    const RadTensor qt[3] = { flat2(ot, qT, qK), flat2(*oq, qT, qK), flat2(*os, qT, qK / grp) };
    RadArgs q{};
    q.t = qt;
    q.n_t = 3;
    q.p = a->p;               /* `group` among them */
    q.n_p = a->n_p;
    q.rank = a->rank;
    q.world_size = a->world_size;
    q.kv_used_max_h = -1;
    q.wgp_count = a->wgp_count;
    return r3dh_rad_had_quant_act_i8g(&q, s);
}
