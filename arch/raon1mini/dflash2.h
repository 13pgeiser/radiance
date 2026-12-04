/* dflash2.h -- wire rad_block_dflash2.h onto a Raon-1-mini trunk.
 *
 * KRAFTON's Raon-1-mini-DFlash2 (a `DFlash2DraftModel`, read by rad-convert --draft-model) is
 * the DFlash2 block: five sliding-window Qwen3-shaped layers at 2560 (20 heads / 5 kv x 128,
 * MLP 8192, non-causal, a 2048-token window), a grouped dynamic convolution around each
 * sublayer and a candidate selector of rank 256 over 16 candidates. It is the same block Qwen3.8
 * and Muse Glimmer serve, told apart by draft.architectures.
 *
 * The twist is the taps. The reference drafters read one residual stream per tapped layer; this
 * trunk's residual is four mHC streams (rad_block_raon_mhc.h), and this checkpoint was trained
 * on all of them: dflash_config.target_streams_per_layer is 4 and target_feature_size is 51200
 * = 5 tapped layers x 4 streams x 2560. The block's fc takes n_taps columns of n_embd, so the
 * four streams of a tapped layer are four of its twenty tap columns -- the trunk copies them
 * (RaonTaps::issue, after the tapped layer's second mHC site) side by side in the tap buffer in
 * the order the target_layer_ids list the layers and the streams are packed, which is fc's
 * column order. Nothing in the shared block changes: to it, this is a drafter with 20 taps.
 *
 * The tapped state is the streams as the named layer leaves them -- the state entering the next
 * layer, as Qwen3.8's drafter reads it: the checkpoint's eagle_aux_hidden_state_layer_ids
 * [2 7 12 17 22] name the layers those streams enter, and dflash_config.target_layer_ids
 * [1 6 11 16 21] the layers they follow, one apart.
 *
 * The checkpoint ships no embedding or head (its 81 tensors are the block's own): it reads the
 * trunk's table, unscaled (input_embedding_scale 1), and the candidates are rescored against the
 * trunk's own bf16 head (logit_rerank_bf16, as qwen35_bf16 does for Qwen3.8-27B). Every draft is
 * verified by the trunk, so the coarse draft head costs acceptance only, never an emitted token.
 */
#pragma once

#include <arch/rad_block_dflash2.h>
#include <arch/rad_linear.h>

#include <cstring>

namespace raon1mini {
using namespace rad::arch;

/* Whether the container carries the DFlash2 drafter: the importer merges its config.json under
 * `draft.` (Checkpoint::add_draft). */
inline bool raon_draft_is_dflash2(const RadModelMeta* meta) {
    const char* da = rad_meta_gets(meta, "draft.architectures", "");
    return da && std::strstr(da, "DFlash2");
}

/* The drafter's weight prefetch window beside its all-reduces: 12 MiB, the value measured for
 * the Qwen3.8 DFlash2 drafter on two R9700s (the block declares nothing under one rank, where
 * this trunk runs). */
constexpr int64_t kRaonDf2Prefetch = (int64_t)12 << 20;

/* The residual streams a tapped layer gives the drafter: all four mHC streams, captured as the
 * layer leaves them. One cast op serves every stream of every tapped layer; the issue site passes
 * the stream slice it reads and the tap column it writes. */
struct RaonTaps {
    enum { MAX_LAYERS = 8, STREAMS = 4 };

    int     n = 0;                /* the tapped trunk layers, 0-based, in fc's column order */
    int     layer[MAX_LAYERS] = {};
    rad_buf src = 0;              /* [rows, n * STREAMS * n_embd] bf16, written by the trunk */
    rad_op  op = 0;               /* the stream row, copied into the tap's column slices */

    /* Read `draft.dflash_config.target_layer_ids` as the 0-based layers whose output the drafter
     * reads. Zero taps when the container carries no drafter this block serves. Out-of-range ids
     * are dropped, not clamped: a drafter naming a layer this model lacks belongs to another
     * target. */
    int read(const RadModelMeta* meta, int64_t n_layer) {
        n = 0;
        if (!raon_draft_is_dflash2(meta)) return 0;
        n = parse_layer_ids(rad_meta_gets(meta, "draft.dflash_config.target_layer_ids", nullptr),
                            n_layer, layer, MAX_LAYERS);
        return n;
    }

    /* Declared before the trunk's layers: the buffer planner takes lifetimes in declaration
     * order, so a tap buffer declared after them could share bytes a layer temporary lands on.
     * bf16, not the trunk's f32: `fc` is a bf16 GEMM, and the narrower tap is half the memory
     * (20 x 2560 x max_tok values are not cheap). */
    int declare(RadBuilder* b, Names& nm, const Geom& g, int64_t rows, rad_buf streams) {
        if (n <= 0) return RAD_OK;
        src = decl_b(b, nm.f("dflash_src"), RAD_BF16,
                     {rows, (int64_t)n * STREAMS * g.n_embd});
        if (!src) return RAD_E_INVAL;
        op = cast_op(b, rows, g.n_embd, "bf16", "bf16", streams, src);
        return op ? RAD_OK : RAD_E_INVAL;
    }

    /* The tap that follows trunk layer `l`, if any. Issued on prefill and decode alike: the
     * drafter conditions on every committed token's streams. */
    void issue(RadCtx* c, rad_buf streams, int64_t rows, int64_t l, int64_t n_embd) const {
        if (!op) return;
        for (int t = 0; t < n; ++t) {
            if (layer[t] != l) continue;
            for (int s = 0; s < STREAMS; ++s)
                RAD_ISSUE(c, op, bcol(streams, (int64_t)s * n_embd, n_embd, rows),
                          bcol(src, ((int64_t)t * STREAMS + s) * n_embd, n_embd, rows));
        }
    }
};

/* Put the DFlash2 drafter on the trunk: its config from the container's `draft.` keys, its own
 * KV group, its graph, and the drafter declaration the core drives. `base_layer` is the absolute
 * layer its first block takes, one past the trunk's last.
 *
 * The plugin calls it last, after its own head and logits: a drafter's passes run after the
 * whole trunk, and the buffer planner lays an op's lifetimes out in declaration order, so
 * declaring it earlier would let a trunk temporary land on the stream the drafter is still
 * reading. */
inline int declare_raon_dflash2(Dflash2* ds, Dflash2::Wire* w, rad_kvgroup* kv, RadBuilder* b,
                                Names& nm, const RadModelMeta* meta, const RadBuildCtx* ctx,
                                const Geom& target, const RaonTaps& taps, int base_layer,
                                rad_weight tok_embd, rad_weight head_w) {
    if (!ds || !w || !kv || !b) return RAD_E_INVAL;
    Geom dg{};
    RAD_ARCH_TRY(drafter_geom(dg, target, meta, "DFlash2", /*kv_repl_ok=*/true));
    const int64_t want_embd = rad_meta_geti(meta, "draft.hidden_size",
                                           rad_meta_geti(meta, "draft.dflash_config.hidden_size",
                                                         dg.n_embd));
    if (want_embd != dg.n_embd) {
        fprintf(stderr, "radiance: raon1mini: the DFlash2 drafter reads a %lld-wide trunk and "
                        "this target is %lld wide; they are not the same model\n",
                (long long)want_embd, (long long)dg.n_embd);
        return RAD_E_UNSUPPORTED;
    }
    /* The taps this trunk can give: four mHC streams a tapped layer. A checkpoint trained on a
     * different number, or on a feature width the taps do not spell out, belongs to another
     * target and its fc would read columns that carry other layers' streams. */
    const int64_t streams =
        rad_meta_geti(meta, "draft.dflash_config.target_streams_per_layer", RaonTaps::STREAMS);
    if (streams != RaonTaps::STREAMS) {
        fprintf(stderr, "radiance: raon1mini: the DFlash2 drafter reads %lld streams a tapped "
                        "layer and this trunk carries %d mHC streams; they are not the same "
                        "model\n", (long long)streams, (int)RaonTaps::STREAMS);
        return RAD_E_UNSUPPORTED;
    }
    const int64_t want_feat = (int64_t)taps.n * RaonTaps::STREAMS * dg.n_embd;
    const int64_t feat = rad_meta_geti(meta, "draft.dflash_config.target_feature_size", 0);
    if (feat > 0 && feat != want_feat) {
        fprintf(stderr, "radiance: raon1mini: the DFlash2 drafter's fc was trained on %lld "
                        "feature columns and the taps give %lld (%d layers x %d streams x %lld "
                        "wide); they are not the same model\n",
                (long long)feat, (long long)want_feat, taps.n, (int)RaonTaps::STREAMS,
                (long long)dg.n_embd);
        return RAD_E_UNSUPPORTED;
    }
    const int64_t emb = rad_meta_geti(meta, "draft.dflash_config.target_embedding_size", 0);
    if (emb > 0 && emb != dg.n_embd) {
        fprintf(stderr, "radiance: raon1mini: the DFlash2 drafter's embedding is %lld wide and "
                        "this trunk is %lld wide; they are not the same model\n",
                (long long)emb, (long long)dg.n_embd);
        return RAD_E_UNSUPPORTED;
    }

    Dflash2::Config dc{};
    dc.short_block = 1;
    dc.prefetch    = ctx->weight_prefetch_off ? 0 : kRaonDf2Prefetch;
    dc.n_taps      = (int64_t)taps.n * RaonTaps::STREAMS;
    dc.block       = ctx->max_spec + 1;
    dc.taps        = rad_meta_geti(meta, "draft.dflash_config.conv_kernel_size", 2);
    dc.group       = rad_meta_geti(meta, "draft.dflash_config.conv_group_size", 16);
    dc.sel_rank    = rad_meta_geti(meta, "draft.dflash_config.selector_rank", 0);
    dc.sel_topk    = rad_meta_geti(meta, "draft.dflash_config.selector_top_k", 0);
    dc.causal      = rad_meta_geti(meta, "draft.is_causal", 0) ? 1 : 0;
    /* The window, as the checkpoint states it: the speculators configs carry
     * use_sliding_window, KRAFTON's DFlash2 config its dflash_config.use_swa, both over
     * dflash_config.swa_window_size and the Qwen3-shaped sliding_window. */
    if (rad_meta_geti(meta, "draft.use_sliding_window", 0) ||
        rad_meta_geti(meta, "draft.dflash_config.use_swa", 0))
        dc.window = rad_meta_geti(meta, "draft.dflash_config.swa_window_size",
                                  rad_meta_geti(meta, "draft.sliding_window", 0));
    if (dc.sel_rank <= 0 || dc.sel_topk <= 0) {
        fprintf(stderr, "radiance: raon1mini: the DFlash2 drafter states no selector geometry "
                        "(rank %lld, top_k %lld)\n",
                (long long)dc.sel_rank, (long long)dc.sel_topk);
        return RAD_E_INVAL;
    }

    const long long trained = rad_meta_geti(meta, "draft.dflash_config.block_size", 0);
    if (dc.block < 2 || (dc.block & (dc.block - 1))) {
        fprintf(stderr, "radiance: raon1mini: DFlash2's convolution masks the block position "
                        "with block_size - 1, so the query block has to be a power of two. This "
                        "serve asks for %d draft tokens, which makes it %lld; the checkpoint was "
                        "trained at %lld.\n",
                ctx->max_spec, (long long)dc.block, trained);
        return RAD_E_UNSUPPORTED;
    }
    if (trained > 0 && trained != dc.block)
        rad_note(b, "DFlash2 was trained at block_size %lld (%lld draft tokens) and runs at "
                    "%lld; it accepts less away from its trained block length",
                 trained, trained - 1, (long long)dc.block);

    dc.escale = rad_meta_getf(meta, "draft.dflash_config.input_embedding_scale", 1.0);
    dc.omul   = rad_meta_getf(meta, "draft.dflash_config.output_multiplier", 1.0);
    dc.scap   = rad_meta_getf(meta, "draft.dflash_config.final_logit_softcapping", 0.0);
    RAD_ARCH_TRY(Dflash2::probe_i8(b, nm, "draft", &dc.act_i8, &dc.act_g8));
    dc.fc_mapped = true;

    RAD_ARCH_TRY(drafter_kv_group(b, nm, ctx, dg, dc.window, base_layer, kv));

    const int64_t qd  = dg.n_head * dg.head_dim;
    const int64_t kvd = dg.n_head_kv * dg.head_dim;
    const uint32_t act_dtype = dc.act_i8 ? RAD_I8 : RAD_F8E4M3;
    const int64_t act_group = dc.act_i8 ? dc.act_g8 : (int64_t)RAD_SCALE_GROUP;
    const auto act_groups = [act_group](int64_t n) { return (n + act_group - 1) / act_group; };
    if (dc.act_i8 && ((dc.n_taps * dg.n_embd) % act_group || dg.n_embd % act_group ||
                      qd % act_group || dg.n_ff % act_group)) {
        fprintf(stderr, "radiance: raon1mini: a rotated int8 drafter takes widths in whole %lld-"
                        "column scale groups; this one is n_embd %lld, q %lld, n_ff %lld\n",
                (long long)act_group, (long long)dg.n_embd, (long long)qd, (long long)dg.n_ff);
        return RAD_E_INVAL;
    }
    int64_t qr = dg.max_seqs * dc.block;
    if (qr > dg.max_tok) qr = dg.max_tok;
    const int64_t sr   = dg.max_seqs * dc.steps();
    const int64_t spad = ((sr + 15) / 16) * 16;

    Dflash2::Wire& dw = *w;
    dw.src     = taps.src;
    dw.c       = decl_b(b, nm.f("df_c"),    dg.act_dtype, {dg.max_tok, dg.n_embd});
    dw.ck      = decl_b(b, nm.f("df_ck"),   dg.act_dtype, {dg.max_tok, kvd});
    dw.cv      = decl_b(b, nm.f("df_cv"),   dg.act_dtype, {dg.max_tok, kvd});
    dw.x       = decl_b(b, nm.f("df_x"),    dg.act_dtype, {qr, dg.n_embd});
    dw.h       = decl_b(b, nm.f("df_h"),    dg.act_dtype, {qr, dg.n_embd});
    dw.h2      = decl_b(b, nm.f("df_h2"),   dg.act_dtype, {qr, dg.n_embd});
    dw.coef    = decl_b(b, nm.f("df_coef"), dg.act_dtype, {qr, dc.coef_dim(dg.n_embd)});
    dw.q       = decl_b(b, nm.f("df_q"),    dg.act_dtype, {qr, qd});
    dw.k       = decl_b(b, nm.f("df_k"),    dg.act_dtype, {qr, kvd});
    dw.v       = decl_b(b, nm.f("df_v"),    dg.act_dtype, {qr, kvd});
    dw.attn    = decl_b(b, nm.f("df_attn"), dg.act_dtype, {qr, qd});
    dw.gate_up = decl_b(b, nm.f("df_gate_up"), dg.act_dtype, {qr, 2 * dg.n_ff});
    dw.ffn     = decl_b(b, nm.f("df_ffn"),  dg.act_dtype, {qr, dg.n_ff});
    dw.srcq    = decl_b(b, nm.f("df_srcq"), act_dtype, {dg.max_tok, dc.n_taps * dg.n_embd});
    dw.srcs    = decl_b(b, nm.f("df_srcs"), RAD_F32,
                        {dg.max_tok, act_groups(dc.n_taps * dg.n_embd)});
    dw.cq      = decl_b(b, nm.f("df_cq"),   act_dtype, {dg.max_tok, dg.n_embd});
    dw.cs      = decl_b(b, nm.f("df_cs"),   RAD_F32,    {dg.max_tok, act_groups(dg.n_embd)});
    dw.h2q     = decl_b(b, nm.f("df_h2q"),  act_dtype, {qr, dg.n_embd});
    dw.h2s     = decl_b(b, nm.f("df_h2s"),  RAD_F32,    {qr, act_groups(dg.n_embd)});
    dw.atq     = decl_b(b, nm.f("df_atq"),  act_dtype, {qr, qd});
    dw.ats     = decl_b(b, nm.f("df_ats"),  RAD_F32,    {qr, act_groups(qd)});
    dw.ffq     = decl_b(b, nm.f("df_ffq"),  act_dtype, {qr, dg.n_ff});
    dw.ffs     = decl_b(b, nm.f("df_ffs"),  RAD_F32,    {qr, act_groups(dg.n_ff)});
    dw.sel_h   = decl_b(b, nm.f("df_selh"), dg.act_dtype, {sr, dg.n_embd});
    dw.hp      = decl_b(b, nm.f("df_hp"),   dg.act_dtype, {sr, dc.sel_rank});
    dw.dq      = decl_b(b, nm.f("df_dq"),   RAD_I8,  {sr, dg.n_embd});
    dw.ds      = decl_b(b, nm.f("df_ds"),   RAD_F32, {sr, 1});
    dw.dsum    = decl_b(b, nm.f("df_dsum"), RAD_F32, {dg.n_embd / 128, spad});
    dw.dlog    = decl_b(b, nm.f("df_dlog"), dg.act_dtype, {sr, Dflash2::head_rows(dg)});
    /* Candidates are rescored against the target's head when logit_rerank can read its plane
     * (bf16 as this trunk holds it, logit_rerank_bf16; fp8 or int8 rows, as the quantised
     * containers) and every candidate a rank proposes is one it owns. */
    {
        const uint32_t hd = weight_codes_dtype(b, nm.f("output.weight"), RAD_BF16);
        if (head_w && (hd == RAD_BF16 || hd == RAD_F8E4M3 || hd == RAD_I8) &&
            (Dflash2::head_sharded(dg) || dg.world <= 1)) {
            ds->w_lm  = head_w;
            ds->top_w = Dflash2::kRerankR;
        }
    }
    const int64_t tw = ds->w_lm ? ds->top_w : dc.sel_topk;
    dw.cand    = decl_b(b, nm.f("df_cand"), RAD_I32, {sr, tw});
    dw.unary   = decl_b(b, nm.f("df_unary"), RAD_F32, {sr, tw});
    if (Dflash2::head_sharded(dg)) {
        dw.dpair = decl_b(b, nm.f("df_dpair"), RAD_F32, {sr, tw, 2});
        dw.dgath = decl_b(b, nm.f("df_dgath"), RAD_F32, {sr, (int64_t)dg.world * tw, 2});
        if (!dw.dpair || !dw.dgath) return RAD_E_INVAL;
    }
    dw.tokens  = decl_b(b, nm.f("dflash_tokens"), RAD_I32, {dg.max_seqs, dc.steps()});
    if (ctx->draft_coupling) {
        if (dc.steps() > RAD_MTP_COUPLE_MAX_ROUNDS || dc.sel_topk > RAD_DFLASH_COUPLE_MAX_K ||
            dc.sel_rank % RAD_DFLASH_EDGE_PARTS || dc.sel_rank > RAD_DFLASH_COUPLE_MAX_R) {
            fprintf(stderr, "radiance: raon1mini: --draft-coupling on DFlash2 needs at most "
                            "%d drafts, %d candidates and a selector rank that is a multiple of "
                            "%d up to %d\n",
                    RAD_MTP_COUPLE_MAX_ROUNDS, RAD_DFLASH_COUPLE_MAX_K, RAD_DFLASH_EDGE_PARTS,
                    RAD_DFLASH_COUPLE_MAX_R);
            return RAD_E_UNSUPPORTED;
        }
        dc.q_temp = 0.6;
        dw.couple_draws = decl_b(b, nm.f("mtp_couple_draws"), RAD_U32,
                                 {dg.max_seqs, RAD_MTP_COUPLE_DRAW_WORDS}, RAD_BUF_PERSIST);
        dw.couple_state = decl_b(b, nm.f("mtp_couple_state"), RAD_U32,
                                 {dc.steps(), dg.max_seqs, RAD_MTP_COUPLE_STATE_WORDS},
                                 RAD_BUF_PERSIST);
        if (!dw.couple_draws || !dw.couple_state) return RAD_E_INVAL;
    }

    RAD_ARCH_TRY(ds->declare(b, nm, dg, dc, base_layer, *kv, tok_embd, "draft",
                             nm.ckpt("lm_head.weight"), dw));

    RadDrafterDecl drf{};
    drf.name           = "dflash2";
    drf.kind           = RAD_DRAFT_BLOCK;
    drf.depth          = ctx->max_spec;
    drf.block          = dc.block;
    drf.proposal       = dw.tokens;
    drf.proposal_pitch = dc.steps();
    drf.window         = dc.window;
    drf.mask_token     = (int32_t)rad_meta_geti(meta, "draft.dflash_config.mask_token_id", -1);
    if (drf.mask_token < 0 || drf.mask_token >= dg.n_vocab_all) {
        fprintf(stderr, "radiance: raon1mini: this DFlash2 checkpoint declares no "
                        "dflash_config.mask_token_id (or one outside the target's %lld-token "
                        "vocabulary)\n", (long long)dg.n_vocab_all);
        return RAD_E_FORMAT;
    }
    RAD_ARCH_TRY(rad_declare_drafter(b, &drf));
    if (ds->block_lo > 0) RAD_ARCH_TRY(rad_drafter_short_block(b, ds->block_lo));

    rad_note(b, "DFlash2 drafter: %lld layers at absolute %d..%d, %lld heads / %lld kv x %lld, "
                "ffn %lld, %s attention with a %lld-token window, %d trunk layers x %d mHC "
                "streams = %lld fc columns; one forward proposes %lld tokens through the "
                "candidate selector",
             (long long)dg.n_layer, base_layer, base_layer + (int)dg.n_layer - 1,
             (long long)dg.n_head, (long long)dg.n_head_kv, (long long)dg.head_dim,
             (long long)dg.n_ff, dc.causal ? "causal" : "non-causal", (long long)dc.window,
             taps.n, (int)RaonTaps::STREAMS, (long long)dc.n_taps, (long long)dc.steps());
    if (dc.omul != 1.0 || dc.scap > 0.0)
        rad_note(b, "DFlash2 logits: output_multiplier %g, softcap %g", dc.omul, dc.scap);
    return RAD_OK;
}

}  /* namespace raon1mini */
