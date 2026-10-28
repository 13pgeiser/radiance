/* rad_block_gdn_exl3.h -- gated-delta-net block with EXL3 dense projections.
 *
 * Derived from Radiance's arch/common/rad_block_gdn.h:
 * Replaces projection gemm_nt declarations (op_in, op_z, op_out) with exl3_dense.
 * Keeps RMSNorm, conv prep / update, kkt solve, chunk scan, gated rmsnorm, and recurrent update.
 */
#ifndef RAD_BLOCK_GDN_EXL3_H
#define RAD_BLOCK_GDN_EXL3_H

#include <arch/rad_arch.h>
#include "exl3_dense_op.h"

#include <cmath>

namespace qwen35_exl3 {

using namespace rad::arch;

struct GdnEXL3 {
    struct Config {
        int64_t n_head_k   = 0;    /* per rank -- q and k share these */
        int64_t head_k     = 0;    /* the recurrent state's key width */
        int64_t n_head_v   = 0;    /* per rank; a multiple of n_head_k, 3x it on this model */
        int64_t head_v     = 0;
        int64_t conv_width = 4;
        int64_t chunk      = 64;   /* the chunked-scan interval, and checkpoint interval */

        int64_t k_dim()    const { return n_head_k * head_k; }
        int64_t v_dim()    const { return n_head_v * head_v; }
        int64_t conv_dim() const { return 2 * k_dim() + v_dim(); }
        int64_t in_dim()   const { return conv_dim() + 2 * n_head_v; }   /* ... + a + b */
    };

    struct Wire {
        rad_buf x    = 0;   /* [max_tok, n_embd]           the residual stream */
        rad_buf h    = 0;   /* [max_tok, n_embd]           normed input, then out projection */
        rad_buf in   = 0;   /* [max_tok, in_dim]           [q|k|v|a|b], pre-convolution */
        rad_buf z    = 0;   /* [max_tok, v_dim]            the output gate */
        rad_buf q    = 0;   /* [max_tok, n_head_k, head_k] post-convolution, l2-normed */
        rad_buf k    = 0;   /* [max_tok, n_head_k, head_k] */
        rad_buf v    = 0;   /* [max_tok, n_head_v, head_v] */
        rad_buf gdec = 0;   /* [max_tok, n_head_v]         the resolved decay, per-chunk cumsum */
        rad_buf beta = 0;   /* [max_tok, n_head_v] */
        rad_buf kkt  = 0;   /* [max_tok, n_head_v, chunk]  the within-chunk inverse */
        rad_buf o    = 0;   /* [max_tok, n_head_v, head_v] */
        rad_op  dump_norm = 0; /* debugging tap on this block's normed input */
        rad_op  dump_in = 0;   /* debugging tap on the fused [q|k|v|a|b] input */
        rad_op  dump_ab = 0;   /* debugging tap on the a|b projection output */
        /* The plain in_proj_a / in_proj_b projections write their own contiguous buffers: gemm_nt
         * refuses a strided destination, and the fused [q|k|v|a|b] buffer's tail is one. A copy op
         * moves them in afterwards. */
        rad_buf a_ab = 0;   /* [max_tok, n_head_v] */
        rad_buf b_ab = 0;   /* [max_tok, n_head_v] */
    };

    struct Src {
        const char* norm     = nullptr;   /* input_layernorm.weight */
        const char* in_qkv   = nullptr;   /* linear_attn.in_proj_qkv.weight */
        const char* in_a     = nullptr;   /* linear_attn.in_proj_a.weight */
        const char* in_b     = nullptr;   /* linear_attn.in_proj_b.weight */
        const char* in_z     = nullptr;   /* linear_attn.in_proj_z.weight */
        const char* conv1d   = nullptr;   /* linear_attn.conv1d.weight */
        const char* a_log    = nullptr;   /* linear_attn.A_log */
        const char* dt_bias  = nullptr;   /* linear_attn.dt_bias */
        const char* out_norm = nullptr;   /* linear_attn.norm.weight */
        const char* out      = nullptr;   /* linear_attn.out_proj.weight */
    };

    Geom        g{};
    Config      cfg{};
    Wire        w{};
    Src         src{};
    int         layer = 0;
    rad_kvgroup kv_state = 0, kv_conv = 0;

    rad_weight w_norm = 0, w_conv = 0;
    rad_weight w_a_log = 0, w_dt_bias = 0, w_out_norm = 0;
    Exl3DenseWeight wt_in{}, wt_z{}, wt_out{};

    rad_op op_norm = 0, op_in = 0, op_z = 0, op_a = 0, op_b = 0;
    rad_op op_copy_a = 0, op_copy_b = 0;
    /* in_proj_a / in_proj_b stay plain (F16 in the container) and are projected
     * separately into the tail of the fused [q|k|v|a|b] buffer. */
    rad_weight w_a = 0, w_b = 0;
    rad_op op_conv_prep = 0, op_kkt = 0, op_scan = 0, op_gnorm = 0;   /* prefill */
    rad_op op_conv_update = 0, op_recur = 0;                          /* decode */
    rad_op op_out = 0, op_ar = 0, op_add = 0;
    rad_op dump_norm = 0;  /* debugging tap on the normed input (inert unless armed) */

    int  declare(RadBuilder* b, Names& nm, const Geom& geom, const Config& c, int l,
                 rad_kvgroup state, rad_kvgroup conv, const Wire& wire, const Src& s);
    void step(RadCtx* c, const RadBatch* batch) const;
};

inline int GdnEXL3::declare(RadBuilder* b, Names& nm, const Geom& geom, const Config& c, int l,
                            rad_kvgroup state, rad_kvgroup conv, const Wire& wire, const Src& s) {
    g = geom; cfg = c; w = wire; src = s; layer = l; kv_state = state; kv_conv = conv;
    if (cfg.n_head_k <= 0 || cfg.head_k <= 0 || cfg.n_head_v <= 0 || cfg.head_v <= 0 ||
        cfg.conv_width <= 0 || cfg.chunk <= 0)
        return RAD_E_INVAL;

    if (cfg.n_head_v % cfg.n_head_k != 0) {
        fprintf(stderr, "radiance: %lld value heads is not a multiple of %lld key heads\n",
                (long long)cfg.n_head_v, (long long)cfg.n_head_k);
        return RAD_E_INVAL;
    }

    const double q_scale = 1.0 / std::sqrt((double)cfg.head_k);

    const int64_t v_dim    = cfg.v_dim();
    const int64_t conv_dim = cfg.conv_dim();
    const int64_t in_dim   = cfg.in_dim();

    RAD_ARCH_TRY(map_copy  (b, nm.f("blk.%d.attn_norm.weight", l),  src.norm));
    RAD_ARCH_TRY(map_concat(b, nm.f("blk.%d.ssm_in.weight", l),
                            { src.in_qkv, src.in_a, src.in_b }, 0));
    RAD_ARCH_TRY(map_copy  (b, nm.f("blk.%d.ssm_z.weight", l),      src.in_z));
    RAD_ARCH_TRY(map_copy  (b, nm.f("blk.%d.ssm_conv1d.weight", l), src.conv1d));
    RAD_ARCH_TRY(map_copy  (b, nm.f("blk.%d.ssm_a_log", l),         src.a_log));
    RAD_ARCH_TRY(map_copy  (b, nm.f("blk.%d.ssm_dt.bias", l),       src.dt_bias));
    RAD_ARCH_TRY(map_copy  (b, nm.f("blk.%d.ssm_norm.weight", l),   src.out_norm));
    RAD_ARCH_TRY(map_copy  (b, nm.f("blk.%d.ssm_out.weight", l),    src.out));

    w_norm     = decl_w(b, src.norm, RAD_F32,  {g.n_embd},
                        RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(l));

    /* ssm_in EXL3 / BF16 weight */
    int64_t in_parts[3] = {cfg.k_dim(), cfg.k_dim(), cfg.v_dim()};
    RAD_ARCH_TRY(decl_exl3_weight(b, nm.f("blk.%d.ssm_in.weight", l), cfg.conv_dim(), g.n_embd,
                                  RAD_SHARD_ROW, grp_layer(l), src.in_qkv,
                                  3, in_parts, g.world, &wt_in));
    w_a = decl_w(b, src.in_a, RAD_F16, {cfg.n_head_v, g.n_embd},
                 RAD_ACCESS_PER_TOKEN, RAD_SHARD_ROW, grp_layer(l));
    w_b = decl_w(b, src.in_b, RAD_F16, {cfg.n_head_v, g.n_embd},
                 RAD_ACCESS_PER_TOKEN, RAD_SHARD_ROW, grp_layer(l));

    /* ssm_z EXL3 / BF16 weight */
    RAD_ARCH_TRY(decl_exl3_weight(b, nm.f("blk.%d.ssm_z.weight", l), v_dim, g.n_embd,
                                  RAD_SHARD_ROW, grp_layer(l), src.in_z,
                                  0, nullptr, g.world, &wt_z));

    w_conv     = decl_w(b, src.conv1d, RAD_BF16,
                        {conv_dim, cfg.conv_width},
                        RAD_ACCESS_PER_TOKEN, RAD_SHARD_ROW,  grp_layer(l), 0,
                        {cfg.k_dim(), cfg.k_dim(), cfg.v_dim()});
    w_a_log    = decl_w(b, src.a_log, RAD_F32,  {cfg.n_head_v},
                        RAD_ACCESS_PER_TOKEN, RAD_SHARD_ROW,  grp_layer(l));
    w_dt_bias  = decl_w(b, src.dt_bias, RAD_F32,  {cfg.n_head_v},
                        RAD_ACCESS_PER_TOKEN, RAD_SHARD_ROW,  grp_layer(l));
    w_out_norm = decl_w(b, src.out_norm, RAD_F32,  {cfg.head_v},
                        RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(l));

    /* ssm_out EXL3 / BF16 weight */
    RAD_ARCH_TRY(decl_exl3_weight(b, nm.f("blk.%d.ssm_out.weight", l), g.n_embd, v_dim,
                                  RAD_SHARD_COL, grp_layer(l), src.out,
                                  0, nullptr, g.world, &wt_out));

    op_norm = rw(b, RAD_OP(b, "rmsnorm",
                     RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                RAD_F64("eps", g.eps), RAD_F64("wadd", g.wadd), RAD_STR("dtype", g.dtype)),
                     RAD_WEIGHTS(w_norm)), {w.x}, {w.h});

    op_in = decl_exl3_proj(b, g.max_tok, cfg.conv_dim(), g.n_embd, g.dtype, wt_in, w.h, w.in);
    op_a = rw(b, RAD_OP(b, "exl3dense_gemm_f16",
                     RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("N", cfg.n_head_v),
                                RAD_INT("K", g.n_embd)), RAD_WEIGHTS(w_a)),
                 {w.h}, {w.a_ab});
    op_b = rw(b, RAD_OP(b, "exl3dense_gemm_f16",
                     RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("N", cfg.n_head_v),
                                RAD_INT("K", g.n_embd)), RAD_WEIGHTS(w_b)),
                 {w.h}, {w.b_ab});
    op_z  = decl_exl3_proj(b, g.max_tok, v_dim, g.n_embd, g.dtype, wt_z,  w.h, w.z);

    /* in_proj_a / in_proj_b land in their own buffers, then these move them into the fused tail. */
    auto decl_copy = [&](int64_t dst_col, rad_buf src) {
        RadParam cp[] = { RAD_RANGE("M", 1, g.max_tok), RAD_INT("N", cfg.n_head_v),
                          RAD_INT("dst_pitch", cfg.in_dim()), RAD_INT("dst_col", dst_col) };
        rad_op o = rad_decl_op(b, "exl3dense_copy_cols", cp, 4, nullptr, 0);
        return rad::arch::rw(b, o, { src }, { w.in });
    };
    op_copy_a = decl_copy(conv_dim, w.a_ab);
    op_copy_b = decl_copy(conv_dim + cfg.n_head_v, w.b_ab);

    /* ---- chunked path (prefill) */
    op_conv_prep = rw(b, RAD_OP(b, "gdn_conv_prep",
                          RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("head_k", cfg.head_k),
                                     RAD_INT("head_v", cfg.head_v), RAD_INT("chunk", cfg.chunk),
                                     RAD_INT("conv_width", cfg.conv_width)),
                          RAD_WEIGHTS(w_conv, w_a_log, w_dt_bias)),
                      {w.in}, {w.q, w.k, w.v, w.gdec, w.beta});
    op_kkt  = rw(b, RAD_OP(b, "gdn_kkt_solve",
                     RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("head_k", cfg.head_k)),
                     RAD_NOWEIGHTS),
                 {w.k, w.beta, w.gdec}, {w.kkt});
    op_scan = rw(b, RAD_OP(b, "gdn_chunk_scan",
                     RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("head_k", cfg.head_k),
                                RAD_INT("head_v", cfg.head_v), RAD_F64("scale", q_scale)),
                     RAD_NOWEIGHTS),
                 {w.q, w.k, w.v, w.kkt, w.gdec, w.beta}, {w.o});
    op_gnorm = rw(b, RAD_OP(b, "gdn_gated_rmsnorm",
                      RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("channels", cfg.head_v),
                                 RAD_F64("eps", g.eps), RAD_STR("act", "silu")),
                      RAD_WEIGHTS(w_out_norm)),
                  {w.o, w.z}, {w.o});

    /* ---- recurrent path (decode) */
    op_conv_update = rw(b, RAD_OP(b, "gdn_conv_update",
                            RAD_PARAMS(RAD_RANGE("q_len", 1, g.max_tok),
                                       RAD_INT("head_k", cfg.head_k),
                                       RAD_INT("head_v", cfg.head_v),
                                       RAD_INT("conv_width", cfg.conv_width)),
                            RAD_WEIGHTS(w_conv)),
                        {w.in}, {w.q, w.k, w.v});

    op_recur = rw(b, RAD_OP(b, "gdn_recurrent_update",
                      RAD_PARAMS(RAD_RANGE("q_len", 1, g.max_tok), RAD_INT("head_k", cfg.head_k),
                                 RAD_INT("head_v", cfg.head_v),
                                 RAD_INT("n_head_v", cfg.n_head_v),
                                 RAD_F64("scale", q_scale),
                                 RAD_F64("eps", g.eps), RAD_STR("act", "silu"),
                                 RAD_STR("state_form",
                                         g.max_spec > 0 ? "anchor" : "per_candidate")),
                      RAD_WEIGHTS(w_a_log, w_dt_bias, w_out_norm)),
                  {w.q, w.k, w.v, w.in, w.z}, {w.o});

    op_out = decl_exl3_proj(b, g.max_tok, g.n_embd, v_dim, g.dtype, wt_out, w.o, w.h);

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

inline void GdnEXL3::step(RadCtx* c, const RadBatch* batch) const {
    const RadKVGroupBatch* st = kv_batch(batch, kv_state);
    const RadKVGroupBatch* cv = kv_batch(batch, kv_conv);
    const int32_t* st_idx = st ? st->state_index : nullptr;
    const int64_t st_w = st && st->state_index_pitch > 0 ? st->state_index_pitch : 1;
    const int32_t* cv_idx = cv ? cv->state_index : nullptr;

    const int64_t T        = batch->n_tok;
    const int64_t S        = batch->n_seq;
    const int64_t conv_dim = cfg.conv_dim();
    const int64_t H        = cfg.n_head_v;

    RAD_ISSUE(c, op_norm, brows(w.x, T), RAD_W(w_norm), brows(w.h, T));
    if (w.dump_norm) RAD_ISSUE(c, w.dump_norm, brows(w.h, T));
    RAD_ISSUE(c, op_in, brows(w.h, T),
              RAD_W(wt_in.w_codes), RAD_W(wt_in.w_suh), RAD_W(wt_in.w_svh),
              rad::arch::bcol(w.in, 0, cfg.conv_dim(), T));
    /* The two plain projections write their own contiguous buffers (gemm_nt refuses a strided
     * destination); the copies then fill the fused buffer's tail. */
    RAD_ISSUE(c, op_a, brows(w.h, T), RAD_W(w_a), brows(w.a_ab, T));
    RAD_ISSUE(c, op_b, brows(w.h, T), RAD_W(w_b), brows(w.b_ab, T));
    if (w.dump_ab) RAD_ISSUE(c, w.dump_ab, brows(w.a_ab, T));
    /* The destination is the whole fused buffer, not a column view: the copy op places the window
     * itself (dst_col), and a view's last dimension would not cover it. */
    RAD_ISSUE(c, op_copy_a, brows(w.a_ab, T), brows(w.in, T));
    RAD_ISSUE(c, op_copy_b, brows(w.b_ab, T), brows(w.in, T));
    if (w.dump_in) RAD_ISSUE(c, w.dump_in, brows(w.in, T));
    issue_exl3_proj(c, op_z,  T, wt_z,  w.h, w.z);

    int64_t D = 0, DT = 0;
    batch_split(batch, &D, &DT);
    const int32_t qd = batch->phase == RAD_PHASE_MIXED ? batch->max_q_len_decode : batch->max_q_len;
    const int64_t P  = S - D;
    const int64_t PT = T - DT;
    const int64_t v_dim = cfg.v_dim();

    if (D > 0) {
        RAD_ISSUE_N(c, op_conv_update, qd,
                    brows(w.in, DT), RAD_W(w_conv), RAD_NONE, kv_cache(kv_conv, layer),
                    praw(cv_idx, RAD_I32, D), praw(batch->num_accepted, RAD_I32, D),
                    praw(batch->cu_seqlens, RAD_I32, D + 1),
                    brows(w.q, DT), brows(w.k, DT), brows(w.v, DT));
        RAD_ISSUE_N(c, op_recur, qd,
                    brows(w.q, DT), brows(w.k, DT), brows(w.v, DT),
                    bcol(w.in, conv_dim, H, DT), bcol(w.in, conv_dim + H, H, DT),
                    RAD_W(w_a_log), RAD_W(w_dt_bias), kv_cache(kv_state, layer),
                    praw2(st_idx, RAD_I32, D, st_w), praw(batch->num_accepted, RAD_I32, D),
                    praw(batch->cu_seqlens, RAD_I32, D + 1),
                    brows(w.z, DT), RAD_W(w_out_norm), brows(w.o, DT),
                    RAD_NONE, RAD_NONE);
    }

    if (P > 0) {
        RAD_ISSUE(c, op_conv_prep,
                  brows(w.in, T), RAD_W(w_conv), RAD_NONE, RAD_W(w_a_log), RAD_W(w_dt_bias),
                  kv_cache(kv_conv, layer), praw(batch->cu_seqlens + D, RAD_I32, P + 1),
                  bcol(w.in, conv_dim, H, T), bcol(w.in, conv_dim + H, H, T),
                  praw(cv_idx ? cv_idx + D : nullptr, RAD_I32, P),
                  praw(batch->ctx_lens + D, RAD_I32, P),
                  brows(w.q, T), brows(w.k, T), brows(w.v, T),
                  brows(w.gdec, T), brows(w.beta, T));
        RAD_ISSUE(c, op_kkt,
                  brows(w.k, T), brows(w.beta, T), brows(w.gdec, T),
                  praw(batch->cu_seqlens + D, RAD_I32, P + 1), brows(w.kkt, T));
        RAD_ISSUE(c, op_scan,
                  brows(w.q, T), brows(w.k, T), brows(w.v, T), brows(w.kkt, T),
                  brows(w.gdec, T), brows(w.beta, T),
                  kv_cache(kv_state, layer), praw(batch->cu_seqlens + D, RAD_I32, P + 1),
                  brows(w.o, T), kv_cache(kv_state, layer),
                  praw2(st_idx ? st_idx + D * st_w : nullptr, RAD_I32, P, st_w));
        RAD_ISSUE_N(c, op_gnorm, PT,
                    brow_slice(w.o, DT, PT, v_dim), brow_slice(w.z, DT, PT, v_dim),
                    RAD_W(w_out_norm), brow_slice(w.o, DT, PT, v_dim));
    }

    /* The whole rank-3 buffer, not a column view: a `cols` wider than the declared last axis fails
     * the engine's operand_fits check. Our reader takes rows = shape[0] and pitch = stride[0], so
     * [T, head_v, n_head_v] reads as T rows of K = head_v*n_head_v. */
    RAD_ISSUE(c, op_out, brows(w.o, T),
              RAD_W(wt_out.w_codes), RAD_W(wt_out.w_suh), RAD_W(wt_out.w_svh),
              brows(w.h, T));
    if (op_ar) RAD_ISSUE_N(c, op_ar, T * g.n_embd, brows(w.h, T), RAD_NONE);
    RAD_ISSUE(c, op_add, brows(w.x, T), brows(w.h, T), brows(w.x, T));
}

}  /* namespace qwen35_exl3 */

#endif /* RAD_BLOCK_GDN_EXL3_H */
