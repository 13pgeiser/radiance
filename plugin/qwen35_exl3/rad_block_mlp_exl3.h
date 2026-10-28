/* rad_block_mlp_exl3.h -- SwiGLU feed-forward block with separate EXL3 dense projections.
 *
 * Derived from Radiance's arch/common/rad_block_mlp.h:
 * Replaces projection gemm_nt declarations with separate EXL3 dense ops:
 * op_gate (w_gate, N=n_ff) and op_up (w_up, N=n_ff) feeding silu_mul, and op_down (w_down).
 * Keeps RMSNorm, silu_mul, and all-reduce / residual add.
 */
#ifndef RAD_BLOCK_MLP_EXL3_H
#define RAD_BLOCK_MLP_EXL3_H

#include <arch/rad_arch.h>
#include "exl3_dense_op.h"

namespace qwen35_exl3 {

using namespace rad::arch;

struct MlpEXL3 {
    struct Wire {
        rad_buf x    = 0;   /* [max_tok, n_embd] the residual stream */
        rad_buf h    = 0;   /* [max_tok, n_embd] normed input, then down output */
        rad_buf gate = 0;   /* [max_tok, n_ff] */
        rad_buf up   = 0;   /* [max_tok, n_ff] */
        rad_buf ffn  = 0;   /* [max_tok, n_ff] */
        rad_buf gate_up = 0; /* [max_tok, 2*n_ff] the fused activation input silu_mul expects */
        rad_op  dump_gu = 0; /* debugging tap on the fused buffer (inert unless armed) */
        rad_op  dump_ffn = 0; /* debugging tap on the activation output */
        rad_op  dump_in = 0;  /* debugging tap on the normed input */
    };

    struct Src {
        const char* norm = nullptr;   /* post_attention_layernorm.weight */
        const char* gate = nullptr;
        const char* up   = nullptr;
        const char* down = nullptr;
    };

    Geom g{};
    Wire w{};
    int  layer = 0;

    rad_weight w_norm = 0;
    Exl3DenseWeight wt_gate{}, wt_up{}, wt_down{};

    rad_op op_norm = 0, op_gate = 0, op_up = 0, op_act = 0, op_down = 0, op_ar = 0, op_add = 0;

    int  declare(RadBuilder* b, Names& nm, const Geom& geom, int l, const Wire& wire,
                 const Src& src);
    void step(RadCtx* c, const RadBatch* batch) const;
};

inline int MlpEXL3::declare(RadBuilder* b, Names& nm, const Geom& geom, int l, const Wire& wire,
                            const Src& src) {
    g = geom; w = wire; layer = l;

    RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.ffn_norm.weight", l), src.norm));
    RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.ffn_gate.weight", l), src.gate));
    RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.ffn_up.weight", l),   src.up));
    RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.ffn_down.weight", l), src.down));

    w_norm = decl_w(b, src.norm, RAD_F32, {g.n_embd},
                    RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(l));

    /* gate projection: row-sharded, N = g.n_ff */
    RAD_ARCH_TRY(decl_exl3_weight(b, nm.f("blk.%d.ffn_gate.weight", l), g.n_ff, g.n_embd,
                                  RAD_SHARD_ROW, grp_layer(l), src.gate,
                                  0, nullptr, g.world, &wt_gate));

    /* up projection: row-sharded, N = g.n_ff */
    RAD_ARCH_TRY(decl_exl3_weight(b, nm.f("blk.%d.ffn_up.weight", l), g.n_ff, g.n_embd,
                                  RAD_SHARD_ROW, grp_layer(l), src.up,
                                  0, nullptr, g.world, &wt_up));

    /* down projection: col-sharded, N = g.n_embd, K = g.n_ff */
    RAD_ARCH_TRY(decl_exl3_weight(b, nm.f("blk.%d.ffn_down.weight", l), g.n_embd, g.n_ff,
                                  RAD_SHARD_COL, grp_layer(l), src.down,
                                  0, nullptr, g.world, &wt_down));

    op_norm = rw(b, RAD_OP(b, "rmsnorm",
                     RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                RAD_F64("eps", g.eps), RAD_F64("wadd", g.wadd), RAD_STR("dtype", g.dtype)),
                     RAD_WEIGHTS(w_norm)),
                 {w.x}, {w.h});

    op_gate = decl_exl3_proj(b, g.max_tok, g.n_ff, g.n_embd, g.dtype, wt_gate, w.h, w.gate_up);
    op_up   = decl_exl3_proj(b, g.max_tok, g.n_ff, g.n_embd, g.dtype, wt_up,   w.h, w.up);

    op_act = rw(b, RAD_OP(b, "silu_mul",
                    RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_ff),
                               RAD_STR("dtype", g.dtype)),
                    RAD_NOWEIGHTS),
                {w.gate_up}, {w.ffn});

    op_down = decl_exl3_proj(b, g.max_tok, g.n_embd, g.n_ff, g.dtype, wt_down, w.ffn, w.h);

    if (g.world > 1)
        op_ar = rw(b, RAD_OP(b, "all_reduce",
                       RAD_PARAMS(RAD_INT("world_size", g.world),
                                  RAD_RANGE("numel", g.n_embd, g.max_tok * g.n_embd),
                                  RAD_STR("dtype", g.dtype), RAD_INT("exact", g.wire_exact),
                                  RAD_INT("min_bytes", g.wire_min_bytes)),
                       RAD_NOWEIGHTS),
                   {w.h}, {w.h});

    op_add = rw(b, RAD_OP(b, "add",
                    RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                               RAD_STR("dtype", g.dtype)),
                    RAD_NOWEIGHTS),
                {w.x, w.h}, {w.x});

    return RAD_OK;
}

inline void MlpEXL3::step(RadCtx* c, const RadBatch* batch) const {
    const int64_t T = batch->n_tok;
    RAD_ISSUE(c, op_norm, brows(w.x, T), RAD_W(w_norm), brows(w.h, T));
    if (w.dump_in) RAD_ISSUE(c, w.dump_in, brows(w.h, T));
    RAD_ISSUE(c, op_gate, brows(w.h, T), RAD_W(wt_gate.w_codes), RAD_W(wt_gate.w_suh),
              RAD_W(wt_gate.w_svh), rad::arch::bcol(w.gate_up, 0, g.n_ff, T));
    RAD_ISSUE(c, op_up, brows(w.h, T), RAD_W(wt_up.w_codes), RAD_W(wt_up.w_suh),
              RAD_W(wt_up.w_svh), rad::arch::bcol(w.gate_up, g.n_ff, g.n_ff, T));
    if (w.dump_gu) RAD_ISSUE(c, w.dump_gu, brows(w.gate_up, T));
    RAD_ISSUE(c, op_act, brows(w.gate_up, T), brows(w.ffn, T));
    if (w.dump_ffn) RAD_ISSUE(c, w.dump_ffn, brows(w.ffn, T));
    issue_exl3_proj(c, op_down, T, wt_down, w.ffn, w.h);
    if (op_ar) RAD_ISSUE_N(c, op_ar, T * g.n_embd, brows(w.h, T), RAD_NONE);
    RAD_ISSUE(c, op_add, brows(w.x, T), brows(w.h, T), brows(w.x, T));
}

}  /* namespace qwen35_exl3 */

#endif /* RAD_BLOCK_MLP_EXL3_H */
