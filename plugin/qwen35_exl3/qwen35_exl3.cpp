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
    rad_buf b_in = 0, b_z = 0, b_gq = 0, b_gk = 0, b_gv = 0, b_ab_a = 0, b_ab_b = 0;
    rad_buf b_gdec = 0, b_beta = 0, b_kkt = 0, b_go = 0;
    /* MLP */
    rad_buf b_mlp_gate = 0, b_mlp_up = 0, b_ffn = 0, b_gate_up = 0;

    /* Vocabulary edges */
    rad_weight      w_tok = 0, w_out_norm = 0;
    Exl3DenseWeight wt_head{};
    rad_op          op_embed = 0, op_embed_ar = 0, op_final_norm = 0, op_gather = 0, op_logits = 0;
    rad_op          op_dump0 = 0, op_dump1 = 0, op_dump2 = 0, op_dump3 = 0, op_dump4 = 0, op_dump5 = 0, op_dump6 = 0, op_dump7 = 0, op_dump8 = 0;

    std::vector<Layer> layers;
};

static Model g_model[MAX_RANKS];

static int declare(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx) {
    if (!b || !meta || !ctx) return RAD_E_INVAL;
    if (ctx->rank < 0 || ctx->rank >= MAX_RANKS) return RAD_E_INVAL;

    Model& m = g_model[ctx->rank];
    m = Model{};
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

    /* Activation buffers */
    m.b_x       = decl_b(b, nm.f("x"),        g.act_dtype, {g.max_tok, g.n_embd});
    m.b_h       = decl_b(b, nm.f("h"),        g.act_dtype, {g.max_tok, g.n_embd});

    m.b_qg      = decl_b(b, nm.f("attn_qg"),  g.act_dtype, {g.max_tok, g.n_head, 2 * g.head_dim});
    m.b_k       = decl_b(b, nm.f("attn_k"),   g.act_dtype, {g.max_tok, kv_dim});
    m.b_v       = decl_b(b, nm.f("attn_v"),   g.act_dtype, {g.max_tok, kv_dim});
    m.b_q       = decl_b(b, nm.f("attn_q"),   g.act_dtype, {g.max_tok, q_dim});
    m.b_gate    = decl_b(b, nm.f("attn_gate"),g.act_dtype, {g.max_tok, q_dim});
    m.b_attn    = decl_b(b, nm.f("attn_out"), g.act_dtype, {g.max_tok, q_dim});

    m.b_in      = decl_b(b, nm.f("gdn_in"),   g.act_dtype, {g.max_tok, gc.in_dim()});
    m.b_ab_a    = decl_b(b, nm.f("gdn_ab_a"), g.act_dtype, {g.max_tok, gc.n_head_v});
    m.b_ab_b    = decl_b(b, nm.f("gdn_ab_b"), g.act_dtype, {g.max_tok, gc.n_head_v});
    m.b_z       = decl_b(b, nm.f("gdn_z"),    g.act_dtype, {g.max_tok, v_dim});
    m.b_gq      = decl_b(b, nm.f("gdn_q"),    g.act_dtype, {g.max_tok, gc.n_head_k, gc.head_k});
    m.b_gk      = decl_b(b, nm.f("gdn_k"),    g.act_dtype, {g.max_tok, gc.n_head_k, gc.head_k});
    m.b_gv      = decl_b(b, nm.f("gdn_v"),    g.act_dtype, {g.max_tok, gc.n_head_v, gc.head_v});
    m.b_gdec    = decl_b(b, nm.f("gdn_g"),    RAD_F32,     {g.max_tok, gc.n_head_v});
    m.b_beta    = decl_b(b, nm.f("gdn_beta"), RAD_F32,     {g.max_tok, gc.n_head_v});
    m.b_kkt     = decl_b(b, nm.f("gdn_kkt"),  RAD_BF16,    {g.max_tok, gc.n_head_v, gc.chunk});
    m.b_go      = decl_b(b, nm.f("gdn_o"),    g.act_dtype, {g.max_tok, gc.n_head_v, gc.head_v});

    m.b_mlp_gate = decl_b(b, nm.f("mlp_gate"), g.act_dtype, {g.max_tok, g.n_ff});
    m.b_mlp_up   = decl_b(b, nm.f("mlp_up"),   g.act_dtype, {g.max_tok, g.n_ff});
    m.b_ffn      = decl_b(b, nm.f("ffn"),      g.act_dtype, {g.max_tok, g.n_ff});
    m.b_gate_up  = decl_b(b, nm.f("ffn_gate_up"), g.act_dtype, {g.max_tok, 2 * g.n_ff});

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

    m.w_tok = decl_w(b, nm.ckpt("model.language_model.embed_tokens.weight"), RAD_BF16, {g.n_vocab, g.n_embd},
                     RAD_ACCESS_VOCAB, RAD_SHARD_ROW, grp_model());
    m.w_out_norm = decl_w(b, nm.ckpt("model.language_model.norm.weight"), RAD_F32, {g.n_embd},
                          RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_model());

    /* LM Head projection */
    RAD_ARCH_TRY(decl_exl3_weight(b, nm.f("output.weight"), g.n_vocab, g.n_embd,
                                  RAD_SHARD_ROW, grp_model(), nm.ckpt("lm_head.weight"),
                                  0, nullptr, g.world, &m.wt_head));

    {
        auto decl_dump = [&](int tag) {
            RadParam dp[] = { RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd), RAD_INT("tag", tag) };
            rad_op o = rad_decl_op(b, "exl3dense_dump", dp, 3, nullptr, 0);
            return rad::arch::rw(b, o, { m.b_x }, {});
        };
        m.op_dump0 = decl_dump(0);
        m.op_dump1 = decl_dump(1);
        m.op_dump2 = decl_dump(2);
        RadParam dp4[] = { RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd), RAD_INT("tag", 4) };
        m.op_dump4 = rad::arch::rw(b, rad_decl_op(b, "exl3dense_dump", dp4, 3, nullptr, 0),
                                   { m.b_h }, {});
        RadParam dp8[] = { RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", gc.n_head_v), RAD_INT("tag", 8) };
        m.op_dump8 = rad::arch::rw(b, rad_decl_op(b, "exl3dense_dump", dp8, 3, nullptr, 0),
                                   { m.b_ab_a }, {});
        RadParam dp7[] = { RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", gc.in_dim()), RAD_INT("tag", 7) };
        m.op_dump7 = rad::arch::rw(b, rad_decl_op(b, "exl3dense_dump", dp7, 3, nullptr, 0),
                                   { m.b_in }, {});
        RadParam dp6[] = { RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd), RAD_INT("tag", 6) };
        m.op_dump6 = rad::arch::rw(b, rad_decl_op(b, "exl3dense_dump", dp6, 3, nullptr, 0),
                                   { m.b_h }, {});
        RadParam dp5[] = { RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_ff), RAD_INT("tag", 5) };
        m.op_dump5 = rad::arch::rw(b, rad_decl_op(b, "exl3dense_dump", dp5, 3, nullptr, 0),
                                   { m.b_ffn }, {});
        /* the gate_up tap reads that buffer, so it is its own op declaration */
        RadParam dp3[] = { RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", 2 * g.n_ff), RAD_INT("tag", 3) };
        m.op_dump3 = rad::arch::rw(b, rad_decl_op(b, "exl3dense_dump", dp3, 3, nullptr, 0),
                                   { m.b_gate_up }, {});
    }

    m.op_embed = rw(b, RAD_OP(b, "embed_lookup",
                        RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n_embd", g.n_embd),
                                   RAD_INT("n_vocab", g.n_vocab), RAD_STR("dtype", g.dtype),
                                   RAD_INT("vocab_offset", g.vocab_off)),
                        RAD_WEIGHTS(m.w_tok)),
                    {}, {m.b_x});

    if (g.world > 1) {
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
    aw.q = m.b_q; aw.gate = m.b_gate; aw.attn = m.b_attn;

    GdnEXL3::Wire gw{};
    gw.x = m.b_x; gw.h = m.b_h; gw.in = m.b_in; gw.z = m.b_z;
    gw.q = m.b_gq; gw.k = m.b_gk; gw.v = m.b_gv;
    gw.gdec = m.b_gdec; gw.beta = m.b_beta; gw.kkt = m.b_kkt; gw.o = m.b_go;
    gw.a_ab = m.b_ab_a; gw.b_ab = m.b_ab_b; gw.dump_norm = m.op_dump4; gw.dump_in = m.op_dump7; gw.dump_ab = m.op_dump8;

    MlpEXL3::Wire mw{};
    mw.x = m.b_x; mw.h = m.b_h; mw.gate = m.b_mlp_gate; mw.up = m.b_mlp_up; mw.ffn = m.b_ffn;
    mw.gate_up = m.b_gate_up; mw.dump_gu = m.op_dump3;
    mw.dump_ffn = m.op_dump5; mw.dump_in = m.op_dump6;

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
    m.op_logits = decl_exl3_proj(b, g.max_logit_rows, g.n_vocab, g.n_embd, g.dtype, m.wt_head, m.b_hout, m.b_logits);

    return RAD_OK;
}

static void step(RadCtx* c, const RadBatch* batch) {
    if (!c || !batch) return;
    const int rank = rad_rank(c);
    if (rank < 0 || rank >= MAX_RANKS) return;
    const Model& m = g_model[rank];

    RAD_ISSUE(c, m.op_embed,
              praw(batch->token_ids, RAD_I32, batch->n_tok), RAD_W(m.w_tok),
              brows(m.b_x, batch->n_tok));

    RAD_ISSUE(c, m.op_dump0, brows(m.b_x, batch->n_tok));

    if (m.op_embed_ar) {
        RAD_ISSUE_N(c, m.op_embed_ar, (int64_t)batch->n_tok * m.g.n_embd,
                    brows(m.b_x, batch->n_tok), RAD_NONE);
    }

    int layer_i = 0;
    for (const Layer& l : m.layers) {
        if (l.full) l.attn.step(c, batch);
        else        l.gdn.step(c, batch);
        if (layer_i == 0) RAD_ISSUE(c, m.op_dump2, brows(m.b_x, batch->n_tok));
        l.mlp.step(c, batch);
        if (layer_i == 0) RAD_ISSUE(c, m.op_dump1, brows(m.b_x, batch->n_tok));
        ++layer_i;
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
