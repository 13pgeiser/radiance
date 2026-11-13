/* qwen35_exl3.cpp -- Qwen3.5 / 3.6 / 3.8 dense architecture plugin with EXL3 weights.
 *
 * Implements out-of-tree architecture plugin for ABI 27 (radiance 1.12.0).
 * GDN, Attention, and MLP blocks derived directly from Radiance's BF16 blocks
 * (rad_block_gdn_exl3.h, rad_block_attn_gated_exl3.h, rad_block_mlp_exl3.h),
 * replacing projection gemm_nt declarations with dense EXL3 op (exl3_dense).
 */

#include "qwen35_exl3.h"

#include <arch/rad_arch.h>
#include "exl3_dense_op.h"
#include "rad_block_attn_gated_exl3.h"
#include "rad_block_gdn_exl3.h"
#include "rad_block_mlp_exl3.h"

#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace qwen35_exl3 {

using namespace rad::arch;

struct Layer {
    int           full = 0;
    AttnGatedEXL3 attn;
    GdnEXL3       gdn;
    MlpEXL3       mlp;
};

struct Model {
    Names           nm{""};
    Geom            g{};
    GdnEXL3::Config gcfg{};
    int64_t         n_rot  = 0;
    int64_t         n_main = 0;

    rad_kvgroup kv_full = 0, kv_state = 0, kv_conv = 0;

    /* Residual stream & activations */
    rad_buf b_x = 0, b_h = 0, b_hout = 0, b_logits = 0;
    /* Full attention */
    rad_buf b_qg = 0, b_k = 0, b_v = 0, b_q = 0, b_gate = 0, b_attn = 0;
    /* GDN */
    rad_buf b_in = 0, b_z = 0, b_gq = 0, b_gk = 0, b_gv = 0;
    rad_buf b_ga = 0, b_gb = 0;   /* the GDN gate and beta projections, plain bf16 */
    rad_buf b_gdec = 0, b_beta = 0, b_kkt = 0, b_go = 0;
    /* MLP */
    rad_buf b_mlp_gate_up = 0, b_ffn = 0;
    /* AQ: the producers' int8 rows for their exl3i A8 consumers (declared by the first site that turns on) */
    Exl3AqBuf aq{};

    /* Vocabulary edges */
    rad_weight      w_tok = 0, w_tok_scale = 0, w_tok_table = 0, w_out_norm = 0;
    int             tok_bits = 0;    /* > 0: token_embd is table-quantised under fwht128 (embed_tq) */
    Exl3DenseWeight wt_head{};
    rad_op          op_embed = 0, op_embed_ar = 0, op_final_norm = 0, op_gather = 0, op_logits = 0;

    std::vector<Layer> layers;
};

static Model g_model[MAX_RANKS];

static int declare(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx) {
    if (!b || !meta || !ctx) return RAD_E_INVAL;
    if (ctx->rank < 0 || ctx->rank >= MAX_RANKS) return RAD_E_INVAL;

    Model& m = g_model[ctx->rank];
    m = Model{};
    Exl3ActScope act_scope(meta);   /* the weights' activation modes (exl3_act.h keys) for decl_exl3_weight */
    m.nm = Names(ctx->scope);
    RAD_ARCH_TRY(geom_from(m.g, meta, ctx, "bf16", RAD_BF16));

    if (meta->n_expert > 0) {
        fprintf(stderr, "qwen35_exl3: refuses checkpoint with %lld experts (MoE)\n",
                (long long)meta->n_expert);
        return RAD_E_UNSUPPORTED;
    }

    Geom&  g  = m.g;
    Names& nm = m.nm;

    bool have_interval = false;
    const int64_t interval = meta_int2(meta, "qwen35.full_attention_interval",
                                       "full_attention_interval", 4, &have_interval);

    if (interval <= 0) {
        fprintf(stderr, "qwen35_exl3: invalid full_attention_interval %lld\n", (long long)interval);
        return RAD_E_INVAL;
    }

    /* Check layer schedule if layer_types string is present in metadata */
    const char* layer_types = meta_text_gets(meta, "layer_types", nullptr);
    if (!layer_types) layer_types = meta_text_gets(meta, "text_config.layer_types", nullptr);
    RAD_ARCH_TRY(check_layer_schedule("qwen35", layer_types, g.n_layer, interval, {"full_attention"}));

    /* Trunk layers: strictly the 64 text layers. Do NOT declare MTP or vision blocks */
    m.n_main = g.n_layer;

    /* Norm eps and GEMM additions */
    g.wadd    = 1.0f;
    g.wadd_qk = 1.0f;
    const float final_wadd = 1.0f;

    /* Rotary width (partial_rotary_factor 0.25 -> 64) */
    m.n_rot = meta_int2(meta, "qwen35.rope.dimension_count", "rope_dimension_count", 0);
    if (m.n_rot <= 0) {
        double prf = rad_meta_getf(meta, "partial_rotary_factor", 0.0);
        if (!(prf > 0.0)) prf = rad_meta_getf(meta, "rope_parameters.partial_rotary_factor", 0.0);
        if (!(prf > 0.0)) prf = rad_meta_getf(meta, "text_config.partial_rotary_factor", 0.0);
        if (prf > 0.0) m.n_rot = (int64_t)(g.head_dim * prf);
        else m.n_rot = (int64_t)(g.head_dim * 0.25); /* default for Qwen3.5 */
    }
    if (m.n_rot <= 0 || m.n_rot > g.head_dim || (m.n_rot & 1)) {
        fprintf(stderr, "qwen35_exl3: invalid rotary width %lld (head_dim %lld)\n",
                (long long)m.n_rot, (long long)g.head_dim);
        return RAD_E_INVAL;
    }

    RAD_ARCH_TRY(yarn_from(g, meta, "", m.n_rot));

    /* GDN geometry */
    GdnEXL3::Config& gc = m.gcfg;
    const int64_t n_head_k_all = meta_int2(meta, "qwen35.ssm.group_count", "linear_num_key_heads", 16);
    const int64_t n_head_v_all = meta_int2(meta, "qwen35.ssm.time_step_rank", "linear_num_value_heads", 48);
    gc.head_k     = meta_int2(meta, "qwen35.ssm.state_size", "linear_key_head_dim", 128);
    gc.head_v     = meta_int2(meta, "qwen35.ssm.value_head_dim", "linear_value_head_dim", 128);
    gc.conv_width = meta_int2(meta, "qwen35.ssm.conv_kernel", "linear_conv_kernel_dim", 4);
    if (gc.head_v <= 0) {
        const int64_t inner = meta_int2(meta, "qwen35.ssm.inner_size", "linear_inner_size", 0);
        if (inner > 0 && n_head_v_all > 0) gc.head_v = inner / n_head_v_all;
    }
    if (n_head_k_all <= 0 || n_head_v_all <= 0 || gc.head_k <= 0 || gc.head_v <= 0 || gc.conv_width <= 0) {
        fprintf(stderr, "qwen35_exl3: incomplete GDN parameters in metadata\n");
        return RAD_E_INVAL;
    }
    gc.chunk = 64;

    int s;
    if ((s = divide_or_fail(n_head_k_all, g.world, "linear_num_key_heads",   &gc.n_head_k)) < 0) return s;
    if ((s = divide_or_fail(n_head_v_all, g.world, "linear_num_value_heads", &gc.n_head_v)) < 0) return s;

    const int64_t q_dim    = g.q_dim();
    const int64_t kv_dim   = g.kv_dim();
    const int64_t v_dim    = gc.v_dim();

    /* KV groups */
    RadKVGroupDecl fd{};
    fd.kind      = RAD_KV_FULL;
    fd.dtype     = rad_kv_cache_dtype(ctx, RAD_BF16);
    fd.n_head_kv = g.n_head_kv;
    fd.head_dim  = g.head_dim;
    m.kv_full = rad_decl_kv_group(b, nm.f("kv_attn"), &fd);
    g.kv_dtype = rad_dtype_name(fd.dtype);

    RadKVGroupDecl sd{};
    sd.kind         = RAD_KV_LINEAR;
    sd.dtype        = RAD_F32;
    sd.n_head_kv    = gc.n_head_v;
    sd.state_dim[0] = gc.head_v;
    sd.state_dim[1] = gc.head_k;
    m.kv_state = rad_decl_kv_group(b, nm.f("kv_gdn_state"), &sd);

    RadKVGroupDecl cd{};
    cd.kind       = RAD_KV_CONV;
    cd.dtype      = RAD_BF16;
    cd.n_head_kv  = 2 * gc.n_head_k + gc.n_head_v;
    cd.head_dim   = gc.head_k;
    cd.conv_width = gc.conv_width;
    m.kv_conv = rad_decl_kv_group(b, nm.f("kv_gdn_conv"), &cd);

    /* The GDN's a/b (gate and beta) projections are plain bf16 in the checkpoint and in the
     * published EXL3 exports, and the fused ssm_in (q|k|v|a|b) is not in 128s at this model, so
     * the block serves ssm_qkv exl3 beside plain a/b. Their row counts are not in the geometry
     * (48 and 128 at 27B): map every GDN layer's a/b (the buffer plan needs them before the
     * layer loop) and read the source extents. */
    for (int l = 0; l < (int)g.n_layer; ++l) {
        if (is_full_attention(l, interval)) continue;
        RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.ssm_a.weight", l),
                              nm.ckpt("model.language_model.layers.%d.linear_attn.in_proj_a.weight", l)));
        RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.ssm_b.weight", l),
                              nm.ckpt("model.language_model.layers.%d.linear_attn.in_proj_b.weight", l)));
    }
    {
        RadEncoding enc{};
        int64_t sh[RAD_MAX_RANK] = {0};
        uint32_t rk = 0;
        RAD_ARCH_TRY(rad_weight_encoding(b, nm.f("blk.0.ssm_a.weight"), &enc, sh, &rk));
        if (rk != 2 || sh[0] <= 0 || sh[1] != g.n_embd) {
            fprintf(stderr, "qwen35_exl3: in_proj_a is not [rows, n_embd] in the checkpoint\n");
            return RAD_E_FORMAT;
        }
        if (sh[0] % g.world != 0) {
            fprintf(stderr, "qwen35_exl3: in_proj_a's %lld rows do not split over %d ranks\n", (long long)sh[0], g.world);
            return RAD_E_UNSUPPORTED;
        }
        gc.a_rows = sh[0] / g.world;   /* per rank: one row per v head, row-sharded with them */
        RAD_ARCH_TRY(rad_weight_encoding(b, nm.f("blk.0.ssm_b.weight"), &enc, sh, &rk));
        if (rk != 2 || sh[0] <= 0 || sh[1] != g.n_embd) {
            fprintf(stderr, "qwen35_exl3: in_proj_b is not [rows, n_embd] in the checkpoint\n");
            return RAD_E_FORMAT;
        }
        if (sh[0] % g.world != 0) {
            fprintf(stderr, "qwen35_exl3: in_proj_b's %lld rows do not split over %d ranks\n", (long long)sh[0], g.world);
            return RAD_E_UNSUPPORTED;
        }
        gc.b_rows = sh[0] / g.world;   /* per rank: one row per v head, row-sharded with them */
    }

    /* Activation buffers */
    m.b_x       = decl_b(b, nm.f("x"),        g.act_dtype, {g.max_tok, g.n_embd});
    m.b_h       = decl_b(b, nm.f("h"),        g.act_dtype, {g.max_tok, g.n_embd});

    m.b_qg      = decl_b(b, nm.f("attn_qg"),  g.act_dtype, {g.max_tok, g.n_head, 2 * g.head_dim});
    m.b_k       = decl_b(b, nm.f("attn_k"),   g.act_dtype, {g.max_tok, kv_dim});
    m.b_v       = decl_b(b, nm.f("attn_v"),   g.act_dtype, {g.max_tok, kv_dim});
    m.b_q       = decl_b(b, nm.f("attn_q"),   g.act_dtype, {g.max_tok, q_dim});
    m.b_gate    = decl_b(b, nm.f("attn_gate"),g.act_dtype, {g.max_tok, q_dim});
    m.b_attn    = decl_b(b, nm.f("attn_out"), g.act_dtype, {g.max_tok, q_dim});

    m.b_in      = decl_b(b, nm.f("gdn_in"),   g.act_dtype, {g.max_tok, gc.conv_dim()});
    m.b_ga      = decl_b(b, nm.f("gdn_a"),    g.act_dtype, {g.max_tok, gc.a_rows});
    m.b_gb      = decl_b(b, nm.f("gdn_b"),    g.act_dtype, {g.max_tok, gc.b_rows});
    m.b_z       = decl_b(b, nm.f("gdn_z"),    g.act_dtype, {g.max_tok, v_dim});
    m.b_gq      = decl_b(b, nm.f("gdn_q"),    g.act_dtype, {g.max_tok, gc.n_head_k, gc.head_k});
    m.b_gk      = decl_b(b, nm.f("gdn_k"),    g.act_dtype, {g.max_tok, gc.n_head_k, gc.head_k});
    m.b_gv      = decl_b(b, nm.f("gdn_v"),    g.act_dtype, {g.max_tok, gc.n_head_v, gc.head_v});
    m.b_gdec    = decl_b(b, nm.f("gdn_g"),    RAD_F32,     {g.max_tok, gc.n_head_v});
    m.b_beta    = decl_b(b, nm.f("gdn_beta"), RAD_F32,     {g.max_tok, gc.n_head_v});
    m.b_kkt     = decl_b(b, nm.f("gdn_kkt"),  RAD_BF16,    {g.max_tok, gc.n_head_v, gc.chunk});
    m.b_go      = decl_b(b, nm.f("gdn_o"),    g.act_dtype, {g.max_tok, gc.n_head_v, gc.head_v});

    m.b_mlp_gate_up = decl_b(b, nm.f("mlp_gate_up"), g.act_dtype, {g.max_tok, 2 * g.n_ff});
    m.b_ffn      = decl_b(b, nm.f("ffn"),      g.act_dtype, {g.max_tok, g.n_ff});

    /* AQ's widest row: the attention norm's three planes, down's (K n_ff), o's (K q_dim), GDN's / gate_up's two */
    m.aq.name  = nm.f("aq");
    m.aq.rows  = g.max_tok;
    m.aq.width = exl3_aq_row_width({ { g.n_embd, 3 }, { g.n_embd, 2 }, { g.n_ff, 1 }, { q_dim, 1 } });

    m.b_hout    = decl_b(b, nm.f("h_out"),    g.act_dtype, {g.max_logit_rows, g.n_embd});
    m.b_logits  = decl_b(b, nm.f("logits"),   RAD_F32,     {g.max_logit_rows, g.n_vocab});
    RAD_ARCH_TRY(rad_declare_logits(b, m.b_logits));

    /* Vocabulary edges */
    RAD_ARCH_TRY(map_copy(b, nm.f("token_embd.weight"),
                          nm.ckpt("model.language_model.embed_tokens.weight")));
    RAD_ARCH_TRY(map_copy(b, nm.f("output_norm.weight"),
                          nm.ckpt("model.language_model.norm.weight")));
    RAD_ARCH_TRY(map_copy_alt(b, nm.f("output.weight"), nm.ckpt("lm_head.weight"),
                              nm.ckpt("model.language_model.embed_tokens.weight")));

    /* The token table as the container holds it: the checkpoint's bf16 (embed_lookup, sharded by
     * vocabulary rows), or codebook-quantised under fwht128 (recipe: `token_embd.weight rtn table=<2^B
     * values> group=128 scale=bf16 transform=fwht128 rule=search`) for embed_tq, which every rank reads whole
     * (so it is declared at the full n_vocab_all, not the rank's vocab shard). */
    {
        RadEncoding te{};
        if (weight_enc(b, nm.f("token_embd.weight"), &te) && rad_enc_is(&te, "affine") &&
            rad_enc_find(&te, "table") >= 0 && rad_enc_fwht(&te) == 128) {
            const int ic = rad_enc_find(&te, "codes");
            m.tok_bits = ic >= 0 ? (int)rad_dtype_bits(te.plane[ic].dtype) : 0;
            if (m.tok_bits < 1 || m.tok_bits > 8) return RAD_E_DTYPE;
        }
    }
    if (m.tok_bits) {
        const char* src = nm.f("token_embd.weight");
        char cdt[4];
        std::snprintf(cdt, sizeof cdt, "u%d", m.tok_bits);
        m.w_tok = decl_view(b, nm.f("token_embd.codes"), src, "codes", rad_dtype_parse(cdt),
                            {g.n_vocab_all, g.n_embd}, RAD_ACCESS_VOCAB, RAD_SHARD_NONE, grp_model());
        m.w_tok_scale = decl_view(b, nm.f("token_embd.scale"), src, "scale", RAD_BF16,
                                  {g.n_vocab_all, g.n_embd / 128}, RAD_ACCESS_VOCAB, RAD_SHARD_NONE, grp_model());
        m.w_tok_table = decl_view(b, nm.f("token_embd.table"), src, "table", RAD_F32,
                                  {1, (int64_t)1 << m.tok_bits}, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_model());
    } else {
        m.w_tok = decl_w(b, nm.f("token_embd.weight"), RAD_BF16, {g.n_vocab, g.n_embd},
                         RAD_ACCESS_VOCAB, RAD_SHARD_ROW, grp_model());
    }
    m.w_out_norm = decl_w(b, nm.f("output_norm.weight"), RAD_F32, {g.n_embd},
                          RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_model());

    /* LM Head projection */
    RAD_ARCH_TRY(decl_exl3_weight(b, nm.f("output.weight"), g.n_vocab, g.n_embd,
                                  RAD_SHARD_ROW, grp_model(), nm.f("output.weight"),
                                  0, nullptr, &m.wt_head));

    if (m.tok_bits) {
        const rad_weight wt[3] = { m.w_tok, m.w_tok_scale, m.w_tok_table };
        m.op_embed = rw(b, RAD_OP(b, "embed_tq",
                            RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n_embd", g.n_embd),
                                       RAD_INT("n_vocab", g.n_vocab_all), RAD_INT("bits", m.tok_bits)),
                            wt, 3),
                        {}, {m.b_x});
    } else {
        m.op_embed = rw(b, RAD_OP(b, "embed_lookup",
                            RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n_embd", g.n_embd),
                                       RAD_INT("n_vocab", g.n_vocab), RAD_STR("dtype", g.dtype),
                                       RAD_INT("vocab_offset", g.vocab_off)),
                            RAD_WEIGHTS(m.w_tok)),
                        {}, {m.b_x});
    }

    if (g.world > 1 && !m.tok_bits) {   /* embed_tq reads whole rows on every rank: nothing to sum */
        m.op_embed_ar = rw(b, RAD_OP(b, "all_reduce",
                               RAD_PARAMS(RAD_INT("world_size", g.world),
                                          RAD_RANGE("numel", g.n_embd, g.max_tok * g.n_embd),
                                          RAD_STR("dtype", g.dtype), RAD_INT("exact", 1)),
                               RAD_NOWEIGHTS),
                           {m.b_x}, {m.b_x});
    }

    /* Trunk layers */
    AttnGatedEXL3::Wire aw{};
    aw.x = m.b_x; aw.h = m.b_h; aw.qg = m.b_qg; aw.k = m.b_k; aw.v = m.b_v;
    aw.q = m.b_q; aw.gate = m.b_gate; aw.attn = m.b_attn; aw.aq = &m.aq;

    GdnEXL3::Wire gw{};
    gw.x = m.b_x; gw.h = m.b_h; gw.in = m.b_in; gw.a = m.b_ga; gw.b = m.b_gb; gw.z = m.b_z;
    gw.q = m.b_gq; gw.k = m.b_gk; gw.v = m.b_gv;
    gw.gdec = m.b_gdec; gw.beta = m.b_beta; gw.kkt = m.b_kkt; gw.o = m.b_go; gw.aq = &m.aq;

    MlpEXL3::Wire mw{};
    mw.x = m.b_x; mw.h = m.b_h; mw.gate_up = m.b_mlp_gate_up; mw.ffn = m.b_ffn; mw.aq = &m.aq;

    m.layers.resize((size_t)m.n_main);
    for (int64_t l = 0; l < m.n_main; ++l) {
        Layer& lay = m.layers[(size_t)l];
        lay.full = is_full_attention(l, interval) ? 1 : 0;

        const char* pre = "model.language_model.layers";
        if (lay.full) {
            AttnGatedEXL3::Src as{};
            as.norm   = nm.ckpt("%s.%lld.input_layernorm.weight",     pre, (long long)l);
            as.qg     = nm.ckpt("%s.%lld.self_attn.q_proj.weight",    pre, (long long)l);
            as.k      = nm.ckpt("%s.%lld.self_attn.k_proj.weight",    pre, (long long)l);
            as.v      = nm.ckpt("%s.%lld.self_attn.v_proj.weight",    pre, (long long)l);
            as.q_norm = nm.ckpt("%s.%lld.self_attn.q_norm.weight",    pre, (long long)l);
            as.k_norm = nm.ckpt("%s.%lld.self_attn.k_norm.weight",    pre, (long long)l);
            as.o      = nm.ckpt("%s.%lld.self_attn.o_proj.weight",    pre, (long long)l);
            RAD_ARCH_TRY(rad_bind_layer_kv(b, (int)l, m.kv_full));
            RAD_ARCH_TRY(lay.attn.declare(b, nm, g, (int)l, m.kv_full, m.n_rot, aw, as));
        } else {
            GdnEXL3::Src gs{};
            gs.norm     = nm.ckpt("%s.%lld.input_layernorm.weight",           pre, (long long)l);
            gs.in_qkv   = nm.ckpt("%s.%lld.linear_attn.in_proj_qkv.weight",   pre, (long long)l);
            gs.in_a     = nm.ckpt("%s.%lld.linear_attn.in_proj_a.weight",     pre, (long long)l);
            gs.in_b     = nm.ckpt("%s.%lld.linear_attn.in_proj_b.weight",     pre, (long long)l);
            gs.in_z     = nm.ckpt("%s.%lld.linear_attn.in_proj_z.weight",     pre, (long long)l);
            gs.conv1d   = nm.ckpt("%s.%lld.linear_attn.conv1d.weight",        pre, (long long)l);
            gs.a_log    = nm.ckpt("%s.%lld.linear_attn.A_log",                pre, (long long)l);
            gs.dt_bias  = nm.ckpt("%s.%lld.linear_attn.dt_bias",              pre, (long long)l);
            gs.out_norm = nm.ckpt("%s.%lld.linear_attn.norm.weight",          pre, (long long)l);
            gs.out      = nm.ckpt("%s.%lld.linear_attn.out_proj.weight",      pre, (long long)l);
            RAD_ARCH_TRY(rad_bind_layer_kv(b, (int)l, m.kv_state));
            RAD_ARCH_TRY(rad_bind_layer_kv(b, (int)l, m.kv_conv));
            RAD_ARCH_TRY(lay.gdn.declare(b, nm, g, gc, (int)l, m.kv_state, m.kv_conv, gw, gs));
        }

        MlpEXL3::Src ms{};
        ms.norm = nm.ckpt("%s.%lld.post_attention_layernorm.weight", pre, (long long)l);
        ms.gate = nm.ckpt("%s.%lld.mlp.gate_proj.weight",            pre, (long long)l);
        ms.up   = nm.ckpt("%s.%lld.mlp.up_proj.weight",              pre, (long long)l);
        ms.down = nm.ckpt("%s.%lld.mlp.down_proj.weight",            pre, (long long)l);
        RAD_ARCH_TRY(lay.mlp.declare(b, nm, g, (int)l, mw, ms));
    }

    /* Final norm and gather */
    m.op_final_norm = rw(b, RAD_OP(b, "rmsnorm",
                             RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                        RAD_F64("eps", g.eps), RAD_F64("wadd", final_wadd), RAD_STR("dtype", g.dtype)),
                             RAD_WEIGHTS(m.w_out_norm)),
                         {m.b_x}, {m.b_h});

    m.op_gather = rw(b, RAD_OP(b, "gather_rows",
                         RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows),
                                    RAD_INT("n", g.n_embd), RAD_STR("dtype", g.dtype)),
                         RAD_NOWEIGHTS),
                     {m.b_h}, {m.b_hout});

    /* LM Head projection */
    /* An unquantized head writes the f32 logits buffer: logits_gemm, as in the bf16 arch (gemm_nt's output is the
     * activation dtype, which would leave bf16 bytes in an f32 buffer). The issue call is the same for both. */
    if (m.wt_head.is_exl3)
        m.op_logits = decl_exl3_proj(b, g.max_logit_rows, g.n_vocab, g.n_embd, g.dtype, m.wt_head, m.b_hout, m.b_logits);
    else
        m.op_logits = rw(b, RAD_OP(b, "logits_gemm",
                             RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows),
                                        RAD_INT("n_vocab", g.n_vocab),
                                        RAD_INT("n_embd", g.n_embd), RAD_STR("dtype", g.dtype)),
                             RAD_WEIGHTS(m.wt_head.w_bf16)),
                         {m.b_hout}, {m.b_logits});

    return RAD_OK;
}

static void step(RadCtx* c, const RadBatch* batch) {
    if (!c || !batch) return;
    const int rank = rad_rank(c);
    if (rank < 0 || rank >= MAX_RANKS) return;
    const Model& m = g_model[rank];

    if (m.tok_bits)
        RAD_ISSUE_N(c, m.op_embed, batch->n_tok,
                    praw(batch->token_ids, RAD_I32, batch->n_tok), RAD_W(m.w_tok), RAD_W(m.w_tok_scale),
                    RAD_W(m.w_tok_table), brows(m.b_x, batch->n_tok));
    else
        RAD_ISSUE(c, m.op_embed,
                  praw(batch->token_ids, RAD_I32, batch->n_tok), RAD_W(m.w_tok),
                  brows(m.b_x, batch->n_tok));

    if (m.op_embed_ar) {
        RAD_ISSUE_N(c, m.op_embed_ar, (int64_t)batch->n_tok * m.g.n_embd,
                    brows(m.b_x, batch->n_tok), RAD_NONE);
    }

    for (const Layer& l : m.layers) {
        if (l.full) l.attn.step(c, batch);
        else        l.gdn.step(c, batch);
        l.mlp.step(c, batch);
    }

    RAD_ISSUE(c, m.op_final_norm,
              brows(m.b_x, batch->n_tok), RAD_W(m.w_out_norm), brows(m.b_h, batch->n_tok));

    if (batch->n_out > 0) {
        RAD_ISSUE_N(c, m.op_gather, batch->n_out,
                    brows(m.b_h, batch->n_tok),
                    praw(batch->out_ids, RAD_I32, batch->n_out),
                    brows(m.b_hout, batch->n_out));
        issue_exl3_proj(c, m.op_logits, batch->n_out, m.wt_head, m.b_hout, m.b_logits);
    }
}

} /* namespace qwen35_exl3 */

#ifndef RAD_ARCH_NO_EXPORTS
static const RadPluginInfo kPluginInfo = {
    RAD_PLUGIN_ARCH,
    "qwen35_exl3",
    "1.12.0",
    "Qwen3.5 / 3.6 / 3.8 dense architecture plugin with EXL3 block code",
    ""
};

#include "rad_abi_layout.h"
RAD_PLUGIN_ABI_LAYOUT_EXPORT

extern "C" {

uint32_t rad_plugin_abi_version(void) {
    return RAD_ABI_VERSION;
}

const RadPluginInfo* rad_plugin_info(void) {
    return &kPluginInfo;
}

const char* rad_arch_id(void) {
    return "qwen35";
}

const char* rad_arch_quant(void) {
    return "exl3";
}

int rad_arch_declare(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx) {
    return qwen35_exl3::declare(b, meta, ctx);
}

void rad_arch_step(RadCtx* c, const RadBatch* batch) {
    qwen35_exl3::step(c, batch);
}

} /* extern "C" */
#endif
