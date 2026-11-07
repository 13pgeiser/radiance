/* flint_attention.h -- Flint's grouped-query attention: per-head Q/K RMSNorm, optional NeoX
 * RoPE (sliding layers) or no positional encoding (full layers), a learned per-head softmax
 * sink, paged KV, and an optional sliding window.
 *
 * Derived from arch/hyv3_common/hyv3_attention.h (same FP8/W4/NVFP4 activation plumbing); the
 * differences are Flint's:
 *
 *   - every layer has `self_attn.softmax_offset` (GGUF `attn_sinks`), one learned logit a query
 *     head added to the scaled scores before the softmax;
 *   - the full-attention layers are NoPE, the sliding layers carry NeoX RoPE;
 *   - the sliding layers bound the paged attention with `window` (513).
 *
 * The sink and the window ride in attn_paged_sink, which radiance already serves at h128/gqa8.
 */
#ifndef FLINT_ATTENTION_H
#define FLINT_ATTENTION_H

#include <arch/rad_fp8.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace rad {
namespace arch {

struct FlintAttn {
    struct Wire {
        rad_buf x = 0;       /* [max_tok, n_embd] residual stream */
        ActFP8 h{};          /* [max_tok, n_embd] normed input, then o output */
        rad_buf q = 0;       /* [max_tok, q_dim], projected, normed and rotated */
        rad_buf k = 0;       /* [max_tok, kv_dim] */
        rad_buf v = 0;       /* [max_tok, kv_dim] */
        ActFP8 attn{};       /* [max_tok, q_dim] attention output */
    };

    struct Src {
        const char* norm = nullptr;
        const char* q = nullptr;
        const char* k = nullptr;
        const char* v = nullptr;
        const char* q_norm = nullptr;
        const char* k_norm = nullptr;
        const char* o = nullptr;
        /* `self_attn.softmax_offset` (no `.weight` suffix). Null declares no sink. */
        const char* sink = nullptr;
        bool use_rope = true;
        int64_t window = 0;   /* 0: full attention */
        /* Static E4M3 cache descales; 1 for a BF16 cache. Flint's checkpoint does not ship
         * per-tensor KV scales, so 1 is the honest default: the cache rounds to E4M3 directly. */
        double k_scale = 1.0, v_scale = 1.0;
    };

    Geom g{};
    Wire w{};
    int layer = 0;
    rad_kvgroup kv = 0;

    rad_weight w_norm = 0, w_q_norm = 0, w_k_norm = 0, w_sink = 0;
    LinearFP8 q{}, k{}, v{}, o{};
    NormQuantFP8 nq_h{};
    QuantFP8 q_attn{};
    rad_op op_q_norm = 0, op_k_norm = 0;
    rad_op op_rope_q = 0, op_rope_k = 0, op_attn = 0, op_kv_store = 0;
    rad_op op_qkr_store = 0; /* Q/K norms, NeoX rotary and BF16 cache store, decode band */
    int64_t qkr_rows = 0;
    rad_op op_ar = 0, op_add = 0;
    /* The next block's norm absorbs this block's closing all-reduce (NormQuantFP8::fuse_ar), so
     * this one must not issue it. Counterpart of `ar_in`; both sides ask ar_taken(g, T, ...) on
     * the same facts, so they agree. */
    bool ar_out = false;
    int  ar_out_take = kArOutNorm;
    /* E4M3 cache (--kv-cache-dtype fp8): one descale a (sequence, KV head). */
    bool     fp8_cache = false;
    rad_buf  k_descale = 0, v_descale = 0;
    rad_op   op_k_descale = 0, op_v_descale = 0;

    int declare(RadBuilder* b, Names& nm, const Geom& geom, int l, rad_kvgroup group,
                const Wire& wire, const Src& src, bool fold = false, bool add_out = true,
                int ar_in = kArNone, bool ar_out_ = false);
    bool issues_ar(int64_t T) const { return op_ar && !ar_taken(g, T, ar_out, ar_out_take); }
    void step(RadCtx* c, const RadBatch* batch) const;
};

inline int FlintAttn::declare(RadBuilder* b, Names& nm, const Geom& geom, int l,
                              rad_kvgroup group, const Wire& wire, const Src& src,
                              bool fold, bool add_out, int ar_in, bool ar_out_) {
    g = geom;
    w = wire;
    layer = l;
    kv = group;
    ar_out = ar_out_;
    const int64_t q_dim = g.q_dim(), kv_dim = g.kv_dim();
    fp8_cache = !std::strcmp(g.kv_dtype, "fp8_e4m3");
    if (fp8_cache && (!std::isfinite(src.k_scale) || src.k_scale <= 0.0 ||
                      !std::isfinite(src.v_scale) || src.v_scale <= 0.0)) {
        fprintf(stderr, "radiance: flint layer %d needs positive finite K/V descales for its "
                        "E4M3 cache\n", l);
        return RAD_E_INVAL;
    }

    if (g.world > g.n_head_kv_all) {
        fprintf(stderr, "radiance: flint declares no KV row span and cannot serve world_size = %d "
                        "with n_head_kv = %lld\n", g.world, (long long)g.n_head_kv_all);
        return RAD_E_UNSUPPORTED;
    }

    RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.attn_norm.weight", l), src.norm));
    RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.attn_q_norm.weight", l), src.q_norm));
    RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.attn_k_norm.weight", l), src.k_norm));
    w_norm = decl_w(b, nm.f("blk.%d.attn_norm.weight", l), RAD_F32, {g.n_embd},
                    RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(l));
    w_q_norm = decl_w(b, nm.f("blk.%d.attn_q_norm.weight", l), RAD_F32, {g.head_dim},
                      RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(l));
    w_k_norm = decl_w(b, nm.f("blk.%d.attn_k_norm.weight", l), RAD_F32, {g.head_dim},
                      RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(l));
    if (!w_norm || !w_q_norm || !w_k_norm) return RAD_E_INVAL;

    /* The learned softmax offset, one f32 a query head, sharded with the heads. */
    if (src.sink) {
        RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.attn_sinks", l), src.sink));
        w_sink = decl_w(b, nm.f("blk.%d.attn_sinks", l), RAD_F32, {g.n_head},
                        RAD_ACCESS_PER_TOKEN, RAD_SHARD_ROW, grp_layer(l));
        if (!w_sink) return RAD_E_INVAL;
    }

    if (fp8_cache) {
        k_descale = decl_b(b, nm.f("blk.%d.attn_k_descale", l), RAD_F32,
                           {g.max_seqs, g.n_head_kv});
        v_descale = decl_b(b, nm.f("blk.%d.attn_v_descale", l), RAD_F32,
                           {g.max_seqs, g.n_head_kv});
        op_k_descale = rw(b, RAD_OP(b, "fill",
                             RAD_PARAMS(RAD_RANGE("M", 1, g.max_seqs), RAD_INT("n", g.n_head_kv),
                                        RAD_STR("dtype", "f32"), RAD_F64("value", src.k_scale)),
                             RAD_NOWEIGHTS),
                         {}, {k_descale});
        op_v_descale = rw(b, RAD_OP(b, "fill",
                             RAD_PARAMS(RAD_RANGE("M", 1, g.max_seqs), RAD_INT("n", g.n_head_kv),
                                        RAD_STR("dtype", "f32"), RAD_F64("value", src.v_scale)),
                             RAD_NOWEIGHTS),
                         {}, {v_descale});
        if (!k_descale || !v_descale || !op_k_descale || !op_v_descale) return RAD_E_INVAL;
    }

    // As in the other pre-norm blocks, absorb a preceding delta into the residual stream.
    // The fused kernel normalizes the BF16-rounded sum, not an unrounded FP32 substitute.
    RAD_ARCH_TRY(nq_h.declare(b, g, w_norm, fold ? w.h.x : w.x, w.h, g.n_embd,
                              fold ? w.x : 0, 0, ar_in));
    RAD_ARCH_TRY(q.declare(b, nm, g, nm.f("blk.%d.attn_q", l), q_dim, g.n_embd,
                           RAD_SHARD_ROW, grp_layer(l), {src.q}, w.h, w.q));
    RAD_ARCH_TRY(k.declare(b, nm, g, nm.f("blk.%d.attn_k", l), kv_dim, g.n_embd,
                           RAD_SHARD_ROW, grp_layer(l), {src.k}, w.h, w.k));
    RAD_ARCH_TRY(v.declare(b, nm, g, nm.f("blk.%d.attn_v", l), kv_dim, g.n_embd,
                           RAD_SHARD_ROW, grp_layer(l), {src.v}, w.h, w.v));

    auto head_norm = [&](int64_t heads, rad_weight wt) {
        return RAD_OP(b, "rmsnorm",
                      RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok * heads), RAD_INT("n", g.head_dim),
                                 RAD_F64("eps", g.eps), RAD_F64("wadd", g.wadd_qk),
                                 RAD_STR("dtype", g.dtype)),
                      RAD_WEIGHTS(wt));
    };
    op_q_norm = rw(b, head_norm(g.n_head, w_q_norm), {w.q}, {w.q});
    op_k_norm = rw(b, head_norm(g.n_head_kv, w_k_norm), {w.k}, {w.k});
    if (src.use_rope) {
        op_rope_q = rw(b, decl_rope(b, g, g.max_tok, g.head_dim, g.n_head, 0, g.head_dim, "neox"),
                       {w.q}, {w.q});
        op_rope_k = rw(b, decl_rope(b, g, g.max_tok, g.head_dim, g.n_head_kv, 0, g.head_dim,
                                   "neox"),
                       {w.k}, {w.k});
    }

    const rad_op attn = w_sink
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
    op_attn = attn;
    if (fp8_cache) {
        /* Every sink launch carries the descales; a layer without a sink takes the other issue
         * path, which passes RAD_NONE, so the declared read set would not match. */
        if (!src.sink) {
            fprintf(stderr, "radiance: flint layer %d needs a softmax sink for its E4M3 cache\n",
                    (int)l);
            return RAD_E_UNSUPPORTED;
        }
        const rad_buf rd[3] = { w.q, k_descale, v_descale };
        rad_op_reads(b, op_attn, rd, 3);
    }
    op_kv_store = rw(b, RAD_OP(b, "kv_store",
                         RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("head_dim", g.head_dim),
                                    RAD_INT("n_head_kv", g.n_head_kv),
                                    RAD_INT("block_size", rad_kv_block_size(b, kv)),
                                    RAD_STR("kv_dtype", g.kv_dtype),
                                    RAD_F64("k_scale", src.k_scale),
                                    RAD_F64("v_scale", src.v_scale)),
                         RAD_NOWEIGHTS),
                     {w.k, w.v}, {});

    /* The fused prologue serves the rope layers and, with `rotary_dim` 0, the NoPE ones: the
     * kernel then only copies the normed head through the rotary stage. */
    if (g.head_dim == 128 && !std::strcmp(g.dtype, "bf16") &&
        !std::strcmp(g.kv_dtype, "bf16") &&
        !g.rope_mc && g.yarn.factor == 0.0f &&
        rad_op_declared(b, "qkv_norm_rope_kv_store")) {
        qkr_rows = qk_fuse_rows(g);
        op_qkr_store = RAD_OP(b, "qkv_norm_rope_kv_store",
                         RAD_PARAMS(RAD_RANGE("M", 1, qkr_rows), RAD_INT("head_dim", g.head_dim),
                                    RAD_INT("n_head", g.n_head), RAD_INT("n_head_kv", g.n_head_kv),
                                    RAD_F64("theta", g.theta), RAD_F64("eps", g.eps),
                                    RAD_F64("scale", g.rope_scale), RAD_STR("mode", "neox"),
                                    RAD_F64("wadd", g.wadd_qk), RAD_STR("dtype", g.dtype),
                                    RAD_INT("v_norm", 0),
                                    RAD_INT("rotary_dim", src.use_rope ? g.head_dim : 0),
                                    RAD_INT("block_size", rad_kv_block_size(b, kv)),
                                    RAD_STR("kv_dtype", g.kv_dtype)),
                         RAD_WEIGHTS(w_q_norm, w_k_norm));
        if (!op_qkr_store || !rad_op_resolved(b, op_qkr_store)) op_qkr_store = 0;
        if (op_qkr_store)
            op_qkr_store = rw(b, op_qkr_store, {w.q, w.k, w.v}, {w.q, w.k, w.v});
    }

    /* An int8 out projection reads the int8 pair directly: q_attn then writes it with
     * quant_act_i8g's codes instead of an E4M3 pair nobody reads, and the out projection declares
     * no quantizer of its own. */
    RAD_ARCH_TRY(o.probe(b, nm, g, nm.f("blk.%d.attn_output", l), {src.o}));
    if (o.probed_i8) {
        if (!w.attn.q8 || !w.attn.s8) {
            fprintf(stderr, "radiance: flint layer %d: the out projection is int8 and its input "
                            "has no (q8, s8) pair\n", (int)l);
            return RAD_E_INVAL;
        }
        w.attn.q8_fed = true;
    }
    RAD_ARCH_TRY(q_attn.declare(b, g, w.attn, q_dim));
    RAD_ARCH_TRY(o.declare(b, nm, g, nm.f("blk.%d.attn_output", l), g.n_embd, q_dim,
                           RAD_SHARD_COL, grp_layer(l), {src.o}, w.attn, w.h.x));
    if (g.world > 1)
        op_ar = rw(b, RAD_OP(b, "all_reduce",
                       RAD_PARAMS(RAD_INT("world_size", g.world),
                                  RAD_RANGE("numel", g.n_embd, g.max_tok * g.n_embd),
                                  RAD_STR("dtype", g.dtype), RAD_INT("exact", g.wire_exact),
                                  RAD_INT("min_bytes", g.wire_min_bytes)),
                       RAD_NOWEIGHTS),
                   {w.h.x}, {w.h.x});
    if (add_out) op_add = rw(b, RAD_OP(b, "add",
                    RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                               RAD_STR("dtype", g.dtype)),
                    RAD_NOWEIGHTS),
                {w.x, w.h.x}, {w.x});
    /* A rope layer needs either the fused prologue or both standalone rope ops; without this,
     * step() would silently skip the rotation. */
    const bool rope_ok = !src.use_rope || op_qkr_store || (op_rope_q && op_rope_k);
    return op_attn && op_kv_store && rope_ok && (!add_out || op_add) &&
           (op_qkr_store || (op_q_norm && op_k_norm))
               ? RAD_OK : RAD_E_INVAL;
}

inline void FlintAttn::step(RadCtx* c, const RadBatch* batch) const {
    const RadKVGroupBatch* kvb = kv_batch(batch, kv);
    const int32_t* slot = kvb ? kvb->slot_mapping : nullptr;
    const int32_t* table = kvb ? kvb->block_table : nullptr;
    const int32_t* used = kvb ? kvb->seqused : nullptr;
    const int64_t T = batch->n_tok;

    nq_h.step(c, T);
    q.step(c, w.h, w.q, T);
    k.step(c, w.h, w.k, T);
    v.step(c, w.h, w.v, T);
    if (op_qkr_store && T <= qkr_rows) {
        RAD_ISSUE_N(c, op_qkr_store, T, brows(w.q, T), brows(w.k, T), brows(w.v, T),
                    rope_posmc(g, batch, T), RAD_W(w_q_norm), RAD_W(w_k_norm),
                    praw(slot, RAD_I32, T), kv_cache(kv, layer));
    } else {
        RAD_ISSUE_N(c, op_q_norm, T * g.n_head, brows(w.q, T), RAD_W(w_q_norm), brows(w.q, T));
        RAD_ISSUE_N(c, op_k_norm, T * g.n_head_kv, brows(w.k, T), RAD_W(w_k_norm), brows(w.k, T));
        if (op_rope_q) {
            RAD_ISSUE(c, op_rope_q, brows(w.q, T), rope_posmc(g, batch, T));
            RAD_ISSUE(c, op_rope_k, brows(w.k, T), rope_posmc(g, batch, T));
        }
        RAD_ISSUE(c, op_kv_store, brows(w.k, T), brows(w.v, T), praw(slot, RAD_I32, T),
                  kv_cache(kv, layer));
    }
    if (op_k_descale) {
        RAD_ISSUE_N(c, op_k_descale, batch->n_seq, brows(k_descale, batch->n_seq));
        RAD_ISSUE_N(c, op_v_descale, batch->n_seq, brows(v_descale, batch->n_seq));
    }
    if (w_sink && fp8_cache)
        RAD_ISSUE_N(c, op_attn, batch->max_q_len, brows(w.q, T), kv_cache(kv, layer),
                    praw2(table, RAD_I32, batch->n_seq, kvb ? kvb->block_table_pitch : 0),
                    praw(used, RAD_I32, batch->n_seq),
                    brows(k_descale, batch->n_seq), brows(v_descale, batch->n_seq),
                    praw(batch->cu_seqlens, RAD_I32, batch->n_seq + 1),
                    RAD_W(w_sink), brows(w.attn.x, T));
    else if (w_sink)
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
    if (issues_ar(T)) RAD_ISSUE_N(c, op_ar, T * g.n_embd, brows(w.h.x, T), RAD_NONE);
    if (op_add) RAD_ISSUE(c, op_add, brows(w.x, T), brows(w.h.x, T), brows(w.x, T));
}

}  // namespace arch
}  // namespace rad

#endif /* FLINT_ATTENTION_H */
