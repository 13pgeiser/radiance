/* gptoss_attention.h -- GPT-OSS grouped-query attention (64 query heads, 8 KV heads, head_dim 64):
 * biased Q/K/V/O projections, NeoX RoPE with YaRN on every layer, a learned per-head softmax sink,
 * a paged bf16 or int8 KV cache, and an alternating 128-token sliding window on even layers.
 *
 * Biases are added in place via `table_add` (L = 1) after each LinearQ projection so the same
 * block serves plain bf16 and rotated-int8 (IQ8R) trunks identically. Under tensor parallelism
 * (world > 1), `o_proj.bias` is added only on rank 0 before the all-reduce (whether issued here or
 * absorbed into the next block's norm).
 */
#ifndef GPTOSS_ATTENTION_H
#define GPTOSS_ATTENTION_H

#include <arch/rad_linear.h>

#include <cstdio>
#include <cstring>

namespace rad {
namespace arch {

struct GptOssAttn {
    struct Wire {
        rad_buf x = 0;     /* [max_tok, n_embd] residual stream */
        ActQ    h{};       /* [max_tok, n_embd] normed input, then o output */
        rad_buf q = 0;     /* [max_tok, q_dim], projected, biased and rotated */
        rad_buf k = 0;     /* [max_tok, kv_dim] */
        rad_buf v = 0;     /* [max_tok, kv_dim] */
        ActQ    attn{};    /* [max_tok, q_dim] attention output */
    };

    struct Src {
        const char* norm   = nullptr;
        const char* q      = nullptr;
        const char* q_bias = nullptr;
        const char* k      = nullptr;
        const char* k_bias = nullptr;
        const char* v      = nullptr;
        const char* v_bias = nullptr;
        const char* o      = nullptr;
        const char* o_bias = nullptr;
        const char* sink   = nullptr;
        int64_t     window = 0; /* 0: full attention, 128: sliding window */
    };

    Geom        g{};
    Wire        w{};
    int         layer = 0;
    rad_kvgroup kv    = 0;

    rad_weight w_norm = 0, w_sink = 0;
    rad_weight w_q_bias = 0, w_k_bias = 0, w_v_bias = 0, w_o_bias = 0;
    LinearQ    q{}, k{}, v{}, o{};
    NormQuant  nq_h{};
    QuantAct   q_attn{};
    rad_op     op_q_bias = 0, op_k_bias = 0, op_v_bias = 0, op_o_bias = 0;
    rad_op     op_rope_q = 0, op_rope_k = 0, op_attn = 0, op_kv_store = 0;
    rad_op     op_ar = 0, op_add = 0;
    bool       ar_out      = false;
    int        ar_out_take = kArOutNorm;

    int  declare(RadBuilder* b, Names& nm, const Geom& geom, int l, rad_kvgroup group,
                 const Wire& wire, const Src& src, bool fold = false, bool add_out = true,
                 int ar_in = kArNone, bool ar_out_ = false);
    bool issues_ar(int64_t T) const { return op_ar && !ar_taken(g, T, ar_out, ar_out_take); }
    void step(RadCtx* c, const RadBatch* batch) const;
};

inline int GptOssAttn::declare(RadBuilder* b, Names& nm, const Geom& geom, int l,
                               rad_kvgroup group, const Wire& wire, const Src& src,
                               bool fold, bool add_out, int ar_in, bool ar_out_) {
    g      = geom;
    w      = wire;
    layer  = l;
    kv     = group;
    ar_out = ar_out_;
    const int64_t q_dim = g.q_dim(), kv_dim = g.kv_dim();

    if (g.world > g.n_head_kv_all) {
        fprintf(stderr, "radiance: gptoss cannot serve world_size = %d with n_head_kv = %lld\n",
                g.world, (long long)g.n_head_kv_all);
        return RAD_E_UNSUPPORTED;
    }

    RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.attn_norm.weight", l), src.norm));
    w_norm = decl_w(b, nm.f("blk.%d.attn_norm.weight", l), RAD_F32, {g.n_embd},
                    RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(l));
    if (!w_norm) return RAD_E_INVAL;

    if (src.sink) {
        RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.attn_sinks", l), src.sink));
        w_sink = decl_w(b, nm.f("blk.%d.attn_sinks", l), RAD_F32, {g.n_head},
                        RAD_ACCESS_PER_TOKEN, RAD_SHARD_ROW, grp_layer(l));
        if (!w_sink) return RAD_E_INVAL;
    }

    RAD_ARCH_TRY(nq_h.declare(b, g, w_norm, fold ? w.h.x : w.x, w.h, g.n_embd,
                              fold ? w.x : 0, 0, ar_in));
    RAD_ARCH_TRY(q.declare(b, nm, g, nm.f("blk.%d.attn_q", l), q_dim, g.n_embd,
                           RAD_SHARD_ROW, grp_layer(l), {src.q}, w.h, w.q));
    RAD_ARCH_TRY(k.declare(b, nm, g, nm.f("blk.%d.attn_k", l), kv_dim, g.n_embd,
                           RAD_SHARD_ROW, grp_layer(l), {src.k}, w.h, w.k));
    RAD_ARCH_TRY(v.declare(b, nm, g, nm.f("blk.%d.attn_v", l), kv_dim, g.n_embd,
                           RAD_SHARD_ROW, grp_layer(l), {src.v}, w.h, w.v));

    auto decl_bias = [&](const char* name, const char* ckpt, int64_t n, int shard, rad_buf buf,
                         rad_weight* out_w, rad_op* out_op, bool emit_op) -> int {
        if (!ckpt) return RAD_OK;
        RAD_ARCH_TRY(map_copy(b, name, ckpt));
        *out_w = decl_w(b, name, RAD_BF16, {n}, RAD_ACCESS_PER_TOKEN, shard, grp_layer(l));
        if (!*out_w) return RAD_E_INVAL;
        if (emit_op) {
            *out_op = rw(b, RAD_OP(b, "table_add",
                                   RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", n),
                                              RAD_INT("L", 1), RAD_STR("dtype", g.dtype)),
                                   RAD_WEIGHTS(*out_w)),
                         {buf}, {buf});
            if (!*out_op) return RAD_E_INVAL;
        }
        return RAD_OK;
    };

    RAD_ARCH_TRY(decl_bias(nm.f("blk.%d.attn_q.bias", l), src.q_bias, q_dim, RAD_SHARD_ROW,
                           w.q, &w_q_bias, &op_q_bias, true));
    RAD_ARCH_TRY(decl_bias(nm.f("blk.%d.attn_k.bias", l), src.k_bias, kv_dim, RAD_SHARD_ROW,
                           w.k, &w_k_bias, &op_k_bias, true));
    RAD_ARCH_TRY(decl_bias(nm.f("blk.%d.attn_v.bias", l), src.v_bias, kv_dim, RAD_SHARD_ROW,
                           w.v, &w_v_bias, &op_v_bias, true));

    op_rope_q = rw(b, decl_rope(b, g, g.max_tok, g.head_dim, g.n_head, 0, g.head_dim, "neox"),
                   {w.q}, {w.q});
    op_rope_k = rw(b, decl_rope(b, g, g.max_tok, g.head_dim, g.n_head_kv, 0, g.head_dim, "neox"),
                   {w.k}, {w.k});

    op_attn = w_sink
        ? rw(b, RAD_OP(b, "attn_paged_sink",
                       RAD_PARAMS(RAD_RANGE("q_len", 1, g.max_tok),
                                  RAD_INT("head_dim", g.head_dim),
                                  RAD_INT("gqa", g.gqa()), RAD_INT("causal", 1),
                                  RAD_INT("window", src.window), RAD_INT("n_head", g.n_head),
                                  RAD_INT("block_size", RAD_KV_BLOCK),
                                  RAD_INT("max_seqs", g.max_seqs), RAD_INT("max_ctx", g.max_ctx),
                                  RAD_STR("q_dtype", g.dtype), RAD_STR("kv_dtype", g.kv_dtype)),
                       RAD_WEIGHTS(w_sink)),
                 {w.q}, {w.attn.x})
        : rw(b, RAD_OP(b, "attn_paged",
                       RAD_PARAMS(RAD_RANGE("q_len", 1, g.max_tok),
                                  RAD_INT("head_dim", g.head_dim),
                                  RAD_INT("gqa", g.gqa()), RAD_INT("causal", 1),
                                  RAD_INT("window", src.window), RAD_INT("n_head", g.n_head),
                                  RAD_INT("block_size", RAD_KV_BLOCK),
                                  RAD_INT("max_seqs", g.max_seqs), RAD_INT("max_ctx", g.max_ctx),
                                  RAD_STR("q_dtype", g.dtype), RAD_STR("kv_dtype", g.kv_dtype)),
                       RAD_NOWEIGHTS),
                 {w.q}, {w.attn.x});

    op_kv_store = rw(b, RAD_OP(b, "kv_store",
                         RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("head_dim", g.head_dim),
                                    RAD_INT("n_head_kv", g.n_head_kv),
                                    RAD_INT("block_size", rad_kv_block_size(b, kv)),
                                    RAD_STR("kv_dtype", g.kv_dtype)),
                         RAD_NOWEIGHTS),
                     {w.k, w.v}, {});

    if (w.attn.q8_fed) RAD_ARCH_TRY(q_attn.declare(b, g, w.attn, q_dim));
    RAD_ARCH_TRY(o.declare(b, nm, g, nm.f("blk.%d.attn_output", l), g.n_embd, q_dim,
                           RAD_SHARD_COL, grp_layer(l), {src.o}, w.attn, w.h.x));
    /* Under TP > 1, o_proj is column-sharded and reduced across ranks; add the output bias only
     * on rank 0 before the all-reduce so it is added exactly once. */
    RAD_ARCH_TRY(decl_bias(nm.f("blk.%d.attn_output.bias", l), src.o_bias, g.n_embd,
                           RAD_SHARD_NONE, w.h.x, &w_o_bias, &op_o_bias, g.rank == 0));

    if (g.world > 1)
        op_ar = decl_all_reduce(b, g, w.h.x);
    if (add_out)
        op_add = rw(b, RAD_OP(b, "add",
                       RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                  RAD_STR("dtype", g.dtype)),
                       RAD_NOWEIGHTS),
                    {w.x, w.h.x}, {w.x});

    return op_rope_q && op_rope_k && op_kv_store && op_attn && (!add_out || op_add)
               ? RAD_OK
               : RAD_E_INVAL;
}

inline void GptOssAttn::step(RadCtx* c, const RadBatch* batch) const {
    const RadKVGroupBatch* kvb   = kv_batch(batch, kv);
    const int32_t*         slot  = kvb ? kvb->slot_mapping : nullptr;
    const int32_t*         table = kvb ? kvb->block_table : nullptr;
    const int32_t*         used  = kvb ? kvb->seqused : nullptr;
    const int64_t          T     = batch->n_tok;

    nq_h.step(c, T);
    q.step(c, w.h, w.q, T);
    k.step(c, w.h, w.k, T);
    v.step(c, w.h, w.v, T);
    if (op_q_bias) RAD_ISSUE_N(c, op_q_bias, T, brows(w.q, T), RAD_W(w_q_bias), brows(w.q, T));
    if (op_k_bias) RAD_ISSUE_N(c, op_k_bias, T, brows(w.k, T), RAD_W(w_k_bias), brows(w.k, T));
    if (op_v_bias) RAD_ISSUE_N(c, op_v_bias, T, brows(w.v, T), RAD_W(w_v_bias), brows(w.v, T));
    RAD_ISSUE(c, op_rope_q, brows(w.q, T), rope_posmc(g, batch, T));
    RAD_ISSUE(c, op_rope_k, brows(w.k, T), rope_posmc(g, batch, T));
    RAD_ISSUE(c, op_kv_store, brows(w.k, T), brows(w.v, T), praw(slot, RAD_I32, T),
              kv_cache(kv, layer));
    if (w_sink)
        RAD_ISSUE_N(c, op_attn, batch->max_q_len, brows(w.q, T), kv_cache(kv, layer),
                    praw2(table, RAD_I32, batch->n_seq, kvb ? kvb->block_table_pitch : 0),
                    praw(used, RAD_I32, batch->n_seq), RAD_NONE, RAD_NONE,
                    praw(batch->cu_seqlens, RAD_I32, batch->n_seq + 1),
                    RAD_W(w_sink), brows(w.attn.x, T));
    else
        RAD_ISSUE_N(c, op_attn, batch->max_q_len, brows(w.q, T), kv_cache(kv, layer),
                    praw2(table, RAD_I32, batch->n_seq, kvb ? kvb->block_table_pitch : 0),
                    praw(used, RAD_I32, batch->n_seq), RAD_NONE, RAD_NONE,
                    praw(batch->cu_seqlens, RAD_I32, batch->n_seq + 1),
                    brows(w.attn.x, T));
    q_attn.step(c, T);
    o.step(c, w.attn, w.h.x, T);
    if (op_o_bias)
        RAD_ISSUE_N(c, op_o_bias, T, brows(w.h.x, T), RAD_W(w_o_bias), brows(w.h.x, T));
    if (issues_ar(T)) RAD_ISSUE_N(c, op_ar, T * g.n_embd, brows(w.h.x, T), RAD_NONE);
    if (op_add) RAD_ISSUE(c, op_add, brows(w.x, T), brows(w.h.x, T), brows(w.x, T));
}

}  // namespace arch
}  // namespace rad

#endif /* GPTOSS_ATTENTION_H */
