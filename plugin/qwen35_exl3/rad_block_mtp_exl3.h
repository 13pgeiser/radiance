/* rad_block_mtp_exl3.h -- the MTP head over this plugin's routed layer (qwen35moe_exl3), after
 * arch/common/rad_block_mtp_fp8.h with the build's own attention and feed-forward: the head's
 * attention is AttnGatedEXL3 (the exl3i records on mad, the same declares a trunk full-attention
 * layer runs), its feed-forward the routed leg (the per-layer norm + MoeFP8, add_out true, the
 * head's own experts under the #28 split), fc an exl3i linear (mtp.fc.weight; decl_exl3_proj's
 * plain-gemm fallback serves a bf16 container), and the draft logits the same head lanes the
 * trunk serves (decl_exl3_proj over the trunk's whole-vocab head handle, the buffer shared).
 * The 2-bit draft head is a later cut; a round proposes through the ordinary sampler chain.
 *
 * The indexing, per rad_block_mtp_fp8.h: head index i reads the trunk's hidden at i and the
 * embedding of the token at i + 1, writes its own K and V at position i (rope position i) and
 * predicts the token at i + 2 -- DeepSeek-V3's layout. A history pass (draft_pass < 0) is one
 * row a token and leaves round 1 on its draft_out_ids rows; a round (> 0) is one row a sequence
 * over the previous pass's own output; round 1 has no pass of its own.
 *
 * Two departures from the stock block, besides the blocks it wires: the stock fills a
 * history pass's K and V through attn.store_kv when the pass has no drafting rows; this build's
 * AttnGatedEXL3 has no such member, so the full attention runs -- correct, and only a prefill
 * chunk's rows pay for it. And the token embedding is not the block's op: its kind is the
 * container's (embed_tq / embed_exl3i / embed_lookup over the same table the trunk reads), so
 * the plugin declares it beside this block and the step split leaves room for it: gather() moves
 * the history rows, the plugin embeds into w.e, step() runs the head.
 */
#ifndef RAD_BLOCK_MTP_EXL3_H
#define RAD_BLOCK_MTP_EXL3_H

#include "rad_block_attn_gated_exl3.h"

#include <arch/rad_block_moe_fp8.h>

#include "exl3_dense_op.h"
#include "exl3_fuse.h"

namespace qwen35_exl3 {

using namespace rad::arch;

struct MtpBlockEXL3 {
    struct Wire {
        rad_buf src    = 0;   /* [max_tok, n_embd] the trunk's h, the step just run */
        rad_buf h      = 0;   /* [max_tok, n_embd] the shared working normed buffer the ffn leg writes (the trunk's b_h, dead by draft time) */
        rad_buf hout   = 0;   /* [max_tok, n_embd] in: the hidden this pass predicts from; out: the head's own (next round's input) */
        rad_buf e      = 0;   /* [max_tok, n_embd] the embedded token one position on (the plugin embeds here; its op's kind is the container's) */
        rad_buf c      = 0;   /* [max_tok, 2 * n_embd] the two normed halves, fc's input */
        rad_buf x      = 0;   /* [max_tok, n_embd] the head's own residual stream */
        rad_buf logits = 0;   /* [max_logit_rows, vocab] the trunk's, shared */
        AttnGatedEXL3::Wire attn{};   /* the trunk's wire, x replaced: the head's own stream */
        MoeFP8::Wire        mlp{};    /* the trunk's routed wire, x replaced; the moe row and shared-arm buffers stay the trunk's, dead by draft time */
    };
    struct Src {
        const char* fc                 = nullptr;   /* mtp.fc.weight */
        const char* norm               = nullptr;   /* mtp.norm.weight, the head's final norm */
        const char* pre_norm_hidden    = nullptr;   /* mtp.pre_fc_norm_hidden.weight */
        const char* pre_norm_embedding = nullptr;   /* mtp.pre_fc_norm_embedding.weight */
        const char* ffn_norm            = nullptr;   /* mtp.layers.0.post_attention_layernorm.weight */
        AttnGatedEXL3::Src attn{};
        MoeFP8::Src        mlp{};     /* cfg = the head's split over its own experts (the #28 rule) */
    };

    Geom         g{};
    Wire         w{};
    int          layer = 0;      /* absolute, for the KV group's layer_slot */
    int64_t      rows   = 0;     /* the widest pass: one row a token of a prefill chunk */
    int64_t      off_e  = 0, off_h = 0;   /* the two halves' column offsets inside `c` */
    rad_weight   w_pre_h = 0, w_pre_e = 0, w_norm = 0, w_ffn_norm = 0;
    Exl3DenseWeight w_fc{};
    AttnGatedEXL3 attn{};
    struct {   /* the head's routed leg: the plugin's per-layer norm + the routed block */
        MoeFP8 moe;
        rad_op op_norm = 0, op_addnorm = 0, op_add = 0;
    } ffn{};
    rad_op op_gather = 0, op_dsel = 0, op_dback = 0, op_pre_h = 0, op_pre_e = 0;
    rad_op op_fc = 0, op_norm = 0, op_lm = 0;
    const Exl3DenseWeight* lm = nullptr;

    int  declare(RadBuilder* b, Names& nm, const Geom& geom, int l, rad_kvgroup kv,
                 int64_t rotary_dim, rad_weight tok_embd, const Exl3DenseWeight& lm_head,
                 int64_t vocab_rows, float out_wadd, const Wire& wire, const Src& src);
    void gather(RadCtx* c, const RadBatch* batch) const;
    void step(RadCtx* c, const RadBatch* batch) const;
};

inline int MtpBlockEXL3::declare(RadBuilder* b, Names& nm, const Geom& geom, int l,
                                 rad_kvgroup kv, int64_t rotary_dim, rad_weight tok_embd,
                                 const Exl3DenseWeight& lm_head, int64_t vocab_rows,
                                 float out_wadd, const Wire& wire, const Src& src) {
    g = geom; w = wire; layer = l; lm = &lm_head;
    rows = g.max_tok;
    if (rows <= 0 || !tok_embd || !lm || vocab_rows <= 0) return RAD_E_INVAL;

    w.hout = decl_b(b, nm.f("mtp_h"), g.act_dtype, {rows, g.n_embd});
    w.e    = decl_b(b, nm.f("mtp_e"), g.act_dtype, {rows, g.n_embd});
    w.c    = decl_b(b, nm.f("mtp_c"), g.act_dtype, {rows, 2 * g.n_embd});
    w.x    = decl_b(b, nm.f("mtp_x"), g.act_dtype, {rows, g.n_embd});
    if (!w.hout || !w.e || !w.c || !w.x) return RAD_E_INVAL;
    if (!w.src || !w.logits || !w.h) return RAD_E_INVAL;
    if (!w.attn.x || !w.mlp.x || !w.mlp.h.x) return RAD_E_INVAL;
    /* the head's own stream in the passed wires: the attn and the routed block read x, everything
     * else (the projections' working set, the shared-arm planes) stays the trunk's, dead by the
     * time a draft pass runs (the gather of `src` names the rows a history pass wants) */
    w.attn.x = w.x;
    w.mlp.x  = w.x;
    off_e = 0;
    off_h = g.n_embd;

    /* The head's own singles, all small and replicated: the three norms f32 (the recipe casts
     * them so), fc a plain exl3i linear whole on every rank (a column shard would save a few MiB
     * and cost an all-reduce a round). */
    RAD_ARCH_TRY(map_copy(b, nm.f("mtp.pre_fc_norm_hidden.weight"),    src.pre_norm_hidden));
    RAD_ARCH_TRY(map_copy(b, nm.f("mtp.pre_fc_norm_embedding.weight"), src.pre_norm_embedding));
    RAD_ARCH_TRY(map_copy(b, nm.f("mtp.norm.weight"),                  src.norm));
    RAD_ARCH_TRY(map_copy(b, nm.f("mtp.fc.weight"),                    src.fc));
    RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.ffn_norm.weight", l),         src.ffn_norm));

    w_pre_h = decl_w(b, nm.f("mtp.pre_fc_norm_hidden.weight"),    RAD_F32, {g.n_embd},
                     RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(l));
    w_pre_e = decl_w(b, nm.f("mtp.pre_fc_norm_embedding.weight"), RAD_F32, {g.n_embd},
                     RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(l));
    w_norm  = decl_w(b, nm.f("mtp.norm.weight"),                RAD_F32, {g.n_embd},
                     RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(l));
    w_ffn_norm = decl_w(b, nm.f("blk.%d.ffn_norm.weight", l),    RAD_F32, {g.n_embd},
                        RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(l));
    RAD_ARCH_TRY(decl_exl3_weight(b, nm.f("mtp.fc.weight"), g.n_embd, 2 * g.n_embd,
                                   RAD_SHARD_NONE, grp_layer(l), 0, nullptr, &w_fc, g.world));

    op_gather = rw(b, RAD_OP(b, "gather_rows",
                      RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", g.n_embd),
                                 RAD_STR("dtype", g.dtype)),
                      RAD_NOWEIGHTS),
                    {w.src}, {w.hout});

    /* the two normed halves into fc's input */
    op_pre_h = rw(b, RAD_OP(b, "rmsnorm",
                      RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", g.n_embd),
                                 RAD_F64("eps", g.eps), RAD_F64("wadd", g.wadd),
                                 RAD_STR("dtype", g.dtype)),
                      RAD_WEIGHTS(w_pre_h)),
                   {w.hout}, {w.c});
    op_pre_e = rw(b, RAD_OP(b, "rmsnorm",
                      RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", g.n_embd),
                                 RAD_F64("eps", g.eps), RAD_F64("wadd", g.wadd),
                                 RAD_STR("dtype", g.dtype)),
                      RAD_WEIGHTS(w_pre_e)),
                   {w.e}, {w.c});

    op_fc = decl_exl3_proj(b, rows, g.n_embd, 2 * g.n_embd, g.dtype, w_fc, w.c, w.x);
    if (!op_fc) return RAD_E_INVAL;

    /* the head's attention: a trunk full-attention layer at the virtual index, its KV bound
     * beforehand by the plugin (the group's one-more-layer slot, overwrite-not-rollback) */
    RAD_ARCH_TRY(attn.declare(b, nm, g, l, kv, rotary_dim, w.attn, src.attn));

    /* round 1's rows (draft_out_ids) move to the front of x before the feed-forward */
    op_dsel = rw(b, RAD_OP(b, "gather_rows",
                     RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows), RAD_INT("n", g.n_embd),
                                RAD_STR("dtype", g.dtype)),
                     RAD_NOWEIGHTS),
                  {w.x}, {w.hout});
    op_dback = rw(b, RAD_OP(b, "cast",
                     RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows), RAD_INT("n", g.n_embd),
                                RAD_STR("from", g.dtype), RAD_STR("to", g.dtype)),
                     RAD_NOWEIGHTS),
                  {w.hout}, {w.x});
    if (!op_dsel || !op_dback) return RAD_E_INVAL;

    /* the routed leg, as every trunk layer runs it: the plugin's norm over x (ext_in, no AQ site)
     * then the block over the normed h, its own delta's add (add_out) leaving x absolute -- the
     * head's stream never parks a delta, so the leg is always the plain path */
    ffn.op_norm = rw(b, RAD_OP(b, "rmsnorm",
                         RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", g.n_embd),
                                    RAD_F64("eps", g.eps), RAD_F64("wadd", g.wadd),
                                    RAD_STR("dtype", g.dtype)),
                         RAD_WEIGHTS(w_ffn_norm)),
                      {w.x}, {w.h});
    ffn.op_addnorm = decl_addnorm(b, g, g.wadd, w_ffn_norm, w.x, w.h);
    ffn.op_add = rw(b, RAD_OP(b, "add",
                       RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", g.n_embd),
                                  RAD_STR("dtype", g.dtype)),
                       RAD_NOWEIGHTS),
                     {w.x, w.h}, {w.x});
    RAD_ARCH_TRY(ffn.moe.declare(b, nm, g, l, w.mlp, src.mlp, /*fold*/ false, /*add_out*/ true));

    /* h' = mtp.norm(x): the logits input and the next round's h, both */
    op_norm = rw(b, RAD_OP(b, "rmsnorm",
                     RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", g.n_embd),
                                RAD_F64("eps", g.eps), RAD_F64("wadd", out_wadd),
                                RAD_STR("dtype", g.dtype)),
                     RAD_WEIGHTS(w_norm)),
                  {w.x}, {w.hout});

    /* the draft rounds' logits: the trunk's head lanes over the head's own rows, the buffer
     * shared with the trunk's (a draft round is one row a sequence) */
    op_lm = decl_exl3_proj(b, g.max_logit_rows, vocab_rows, g.n_embd, g.dtype, lm_head,
                           w.hout, w.logits);
    if (!op_lm) return RAD_E_INVAL;
    return RAD_OK;
}

inline void MtpBlockEXL3::gather(RadCtx* c, const RadBatch* batch) const {
    if (batch->draft_pass < 0 && batch->n_out > 0)
        RAD_ISSUE_N(c, op_gather, batch->n_out,
                    RAD_B(w.src), praw(batch->out_ids, RAD_I32, batch->n_out),
                    brows(w.hout, batch->n_out));
}

inline void MtpBlockEXL3::step(RadCtx* c, const RadBatch* batch) const {
    const int64_t T = batch->n_tok;
    const int r = batch->draft_pass;
    if (r == 1) {
        rad_step_fail(c, "the MTP head was handed a draft-round-1 pass: that round is carried by "
                         "the history pass (RadBatch::draft_out_ids) and has no pass of its own");
        return;
    }

    RAD_ISSUE(c, op_pre_h, brows(w.hout, T), RAD_W(w_pre_h), bcol(w.c, off_h, g.n_embd, T));
    RAD_ISSUE(c, op_pre_e, brows(w.e, T),    RAD_W(w_pre_e), bcol(w.c, off_e, g.n_embd, T));

    issue_exl3_proj(c, op_fc, T, w_fc, w.c, w.x);

    /* a history pass with no drafting rows (every prefill chunk but a prompt's last) needs only
     * the head's K and V; this build's attention exposes no store-only, so the full step runs
     * (the stock's shortcut saves a prefill chunk's rows, not a token's -- the comment above) */
    attn.step(c, batch, /*pend*/ false, /*defer*/ false);

    int64_t L = T;                      /* the rows the stream goes on with */
    if (r < 0) {
        if (batch->n_draft_out <= 0) return;
        L = batch->n_draft_out;
        RAD_ISSUE_N(c, op_dsel, L, RAD_B(w.x), praw(batch->draft_out_ids, RAD_I32, L),
                    brows(w.hout, L));
        RAD_ISSUE_N(c, op_dback, L, brows(w.hout, L), brows(w.x, L));
    }

    {   /* the routed leg over the draft rows: the plain norm path (the head's x is absolute) */
        const Exl3Aq no_aq{};
        issue_in_norm(c, L, /*pend*/ false, ffn.op_add, ffn.op_addnorm, ffn.op_norm,
                      no_aq, w.x, w.h, w_ffn_norm);
        ffn.moe.step_rows(c, L);
    }

    RAD_ISSUE(c, op_norm, brows(w.x, L), RAD_W(w_norm), brows(w.hout, L));
    issue_exl3_proj(c, op_lm, L, *lm, w.hout, w.logits);
}

}  /* namespace qwen35_exl3 */

#endif /* RAD_BLOCK_MTP_EXL3_H */
