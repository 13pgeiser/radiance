/* qwenimageeditplus -- Qwen-Image-Edit-2511 (Qwen2.5-VL-7B + 60-layer Dual-Stream MMDiT + Wan 2.1 VAE).
 *
 * ============================== THE MODEL ==============================
 *
 * Three networks in one plugin (`diffusers` `QwenImageEditPlusPipeline`):
 *
 *   Conditioning network: Qwen2.5-VL-7B (`VisionTowerQwen25` with `prefix="visual"` at
 *   `vit_ref_area = 384 * 384`, plus 28-layer causal GQA-7 LM with M-RoPE `sections="16 24 24"`,
 *   `theta=1e6`, QKV biases, NO `o_proj.bias`, NO `q_norm`/`k_norm`, and final `model.norm.weight`).
 *   The last hidden state after `model.norm` is sliced past the prompt turn's fixed system prefix
 *   (`drop_prefix` = 34 tokens for txt2img, `drop_prefix_edit` = 64 tokens for edit), RMS-normed
 *   by `transformer.txt_norm.weight` (`wadd=0.0`, `eps=1e-6`), and projected `3584 -> 3072` via
 *   `transformer.txt_in` into the persistent conditioning store. All ViT, LM, `txt_norm`, `txt_in`,
 *   and VAE weights are tagged `RAD_ACCESS_PER_REQUEST` (`embed_tokens` `RAD_ACCESS_VOCAB`).
 *
 *   VAE (Wan 2.1 16-channel causal 3D VAE): Reference pictures resized to `ref_area = 1024 * 1024`
 *   are encoded into normalized 2x2-packed 64-channel latents, projected through `transformer.img_in`
 *   (`64 -> 3072`), and appended to the conditioning store. On DECODE, latents are denormalized via
 *   `latents_std`/`latents_mean`, unpacked via `d2s_add`, and decoded to RGB (row-banded across TP
 *   ranks past the mid-block).
 *
 *   Denoiser (60-layer Dual-Stream MMDiT with `zero_cond_t = true` and `scale_rope = true`):
 *   Each entry in a DENOISE step has target image tokens `[0..NI_e)` modulated at `t = sigma` and
 *   reference image tokens `[0..NR_e)` modulated at `t = 0`, concatenated into the image stream
 *   `[target_0, ref_0, target_1, ref_1, ...]` with `colmap` routing segments to rows `[0..S)`
 *   (`t = sigma`) and `[S..2S)` (`t = 0`) of `temb`/`img_mod.1`. Text tokens `[txt_0, txt_1, ...]`
 *   run in parallel on the text stream with `txt_mod.1` (`S` rows at `t = sigma`). After separate
 *   `qk_norm_rope` (`mode="gptj_blocks"`, `sections="8 28 28"`, `theta=10000`, `wadd=0.0`,
 *   `[3, N]` `RAD_I32` positions), both streams interleave per entry as `[txt_e, target_e, ref_e]`
 *   for bidirectional joint `attn_dense`, split back to their streams, run `gelu_tanh` MLPs, and
 *   finish with `norm_out.linear` (`map_rows` scale/shift swap) + `proj_out` (`3072 -> 64`) on target
 *   image rows + `flow_euler` (`renorm=1` for True-CFG velocity norm preservation).
 */
#include <arch/rad_arch.h>
#include <arch/rad_linear.h>
#include <arch/rad_block_vit_qwen25.h>
#include <arch/rad_vae2d.h>
#include <arch/rad_calib_full.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#ifndef QWENIMAGEEDITPLUS_NS
#define QWENIMAGEEDITPLUS_NS qwenimageeditplus
#endif

namespace QWENIMAGEEDITPLUS_NS {

using namespace rad::arch;

/* ================================================================== the model's constants */
enum {
    kMaxImageTokens = 16800,
    kMaxRefs        = 10,
    kDefaultRefs    = 3,
    kRefArea        = 1024 * 1024,
    kVitRefArea     = 384 * 384,
    kVitPatchesMax  = 1024, /* per 384x384 ref at patch 14: <= ~896 patches, rounded to merge^2=4 */
    kMaxLanes       = 16,
    kCondRowsBase   = 1024,
    kTemplateRows   = 96,
};

enum {
    kGrpVision = 0,
    kGrpTe     = 100,
    kGrpTxtIn  = 150,
    kGrpVaeEnc = 200,
    kGrpDit    = 250,
    kGrpVaeDec = 350,
};

static inline int64_t ref_tokens_max() {
    return (int64_t)kRefArea / 256 * 11 / 10 + 64; /* 4570 */
}

static inline int64_t image_tokens(int64_t pixels) {
    return pixels > 0
               ? std::max<int64_t>(4, std::min<int64_t>((int64_t)kMaxImageTokens, pixels / 1024 * 4))
               : (int64_t)kMaxImageTokens;
}

static inline int64_t reference_count(int64_t refs) {
    return refs > 0 ? std::min<int64_t>(refs, (int64_t)kMaxRefs) : (int64_t)kDefaultRefs;
}

static inline int64_t cond_text_rows(int64_t refs) {
    return kCondRowsBase + refs * (kVitPatchesMax / 4);
}

static const char* kDropPrefix =
    "<|im_start|>system\n"
    "Describe the image by detailing the color, shape, size, texture, quantity, text, spatial "
    "relationships of the objects and background:<|im_end|>\n"
    "<|im_start|>user\n";

static const char* kDropPrefixEdit =
    "<|im_start|>system\n"
    "Describe the key features of the input image (color, shape, size, texture, objects, "
    "background), then explain how the user's text instruction should alter or modify the image. "
    "Generate a new image that meets the user's requirements while maintaining consistency with "
    "the original input where appropriate.<|im_end|>\n"
    "<|im_start|>user\n";

/* ================================================================== helpers */
static std::vector<double> meta_list(const RadModelMeta* m, const char* key) {
    std::vector<double> v;
    const char* s = rad_meta_gets(m, key, nullptr);
    while (s && *s) {
        char* e = nullptr;
        const double x = std::strtod(s, &e);
        if (e == s) { ++s; continue; }
        v.push_back(x);
        s = e;
    }
    return v;
}

static rad_weight wcopy(RadBuilder* b, const char* dn, const char* src, uint32_t dtype,
                        std::initializer_list<int64_t> shape, int access, int shard, int group,
                        std::initializer_list<int64_t> row_parts = {}) {
    if (map_copy(b, dn, src) < 0) return 0;
    return decl_w(b, dn, dtype, shape, access, shard, grp_layer(group), 0, row_parts);
}

static rad_op dense_bias(RadBuilder* b, Names& nm, const char* dn, const char* src,
                         int64_t N, int64_t K, int64_t rows, rad_buf in, rad_buf out,
                         rad_weight* w, rad_weight* bias, int access, int group) {
    *w = wcopy(b, nm.f("%s.weight", dn), nm.ckpt("%s.weight", src), RAD_BF16, { N, K },
               access, RAD_SHARD_NONE, group);
    *bias = wcopy(b, nm.f("%s.bias", dn), nm.ckpt("%s.bias", src), RAD_BF16, { N },
                  access, RAD_SHARD_NONE, group);
    if (!*w || !*bias) return 0;
    return rw(b, RAD_OP(b, "gemm_nt_bias",
                        RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("N", N), RAD_INT("K", K),
                                   RAD_STR("dtype", "bf16"), RAD_STR("act", "none")),
                        RAD_WEIGHTS(*w, *bias)),
              { in }, { out });
}

static rad_op add_bias_op(RadBuilder* b, int64_t rows, int64_t N, rad_weight bias, rad_buf buf) {
    return rw(b, RAD_OP(b, "table_add",
                        RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", N), RAD_INT("L", 1),
                                   RAD_STR("dtype", "bf16")),
                        RAD_WEIGHTS(bias)),
              { buf }, { buf });
}

static rad_op unary_op(RadBuilder* b, const char* op, int64_t rows, int64_t n,
                       rad_buf in, rad_buf out) {
    return rw(b, RAD_OP(b, op,
                        RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", n),
                                   RAD_STR("dtype", "bf16")),
                        RAD_NOWEIGHTS),
              { in }, { out });
}

static rad_op all_reduce_op(RadBuilder* b, const Geom& g, rad_buf x, int64_t rows, int64_t n) {
    if (g.world <= 1) return 0;
    return rw(b, RAD_OP(b, "all_reduce",
                        RAD_PARAMS(RAD_INT("world_size", g.world),
                                   RAD_RANGE("numel", n, rows * n),
                                   RAD_STR("dtype", "bf16"),
                                   RAD_INT("exact", g.wire_exact),
                                   RAD_INT("row", n)),
                        RAD_NOWEIGHTS),
              { x }, { x });
}

static void init_lp8_i8(LinearQ& l, const Geom& g, bool i8, int64_t g8, int access) {
    l = LinearQ{};
    l.access = access;
    (void)g; (void)i8; (void)g8;
}

/* ================================================================== structures */
struct TeLayer {
    rad_weight w_n1 = 0, w_n2 = 0, b_qkv = 0;
    LinearQ  qkv{}, o{}, gate_up{}, down{};
    QuantAct   q_h{}, q_attn{};
    GateQuant  gq{};
    rad_op     op_n1 = 0, op_qkv_b = 0, op_rope = 0, op_attn = 0, op_ar1 = 0, op_add1 = 0;
    rad_op     op_n2 = 0, op_ar2 = 0, op_add2 = 0;
    int        cs_in = -1, cs_o = -1, cs_mlp = -1, cs_down = -1;
};

struct DitLayer {
    LinearQ  img_mod{}, txt_mod{};
    rad_weight b_img_mod = 0, b_txt_mod = 0;
    rad_op     op_img_mod_b = 0, op_txt_mod_b = 0;

    LinearQ  img_qkv{}, txt_qkv{}, to_out{}, to_add_out{};
    ActQ     a_img_hm{}, a_txt_hm{}, a_img_attn{}, a_txt_attn{}, a_img_ffn{}, a_txt_ffn{};
    rad_buf    t_img_qkv = 0, t_txt_qkv = 0, b_joint_qkv = 0, b_joint_attn = 0;
    rad_buf    t_img_ff_in = 0, t_txt_ff_in = 0;
    rad_weight b_img_qkv = 0, b_txt_qkv = 0, b_to_out = 0, b_to_add_out = 0;
    rad_weight w_nq = 0, w_nk = 0, w_anq = 0, w_ank = 0;
    QuantAct   q_img_n1{}, q_txt_n1{}, q_img_attn{}, q_txt_attn{};
    QuantAct   q_img_n2{}, q_txt_n2{}, q_img_ff{}, q_txt_ff{};
    rad_op     op_n1_img = 0, op_n1_txt = 0;
    rad_op     op_img_qkv_b = 0, op_txt_qkv_b = 0;
    rad_op     op_qkr_img = 0, op_qkr_txt = 0;
    rad_op     op_join_qkv = 0, op_attn = 0, op_split_img_attn = 0, op_split_txt_attn = 0;
    rad_op     op_ar_img_o = 0, op_ar_txt_o = 0;
    rad_op     op_to_out_b = 0, op_to_add_out_b = 0;

    LinearQ  img_mlp_in{}, img_mlp_out{}, txt_mlp_in{}, txt_mlp_out{};
    rad_weight b_img_ff_in = 0, b_img_ff_out = 0, b_txt_ff_in = 0, b_txt_ff_out = 0;
    rad_op     op_n2_img = 0, op_n2_txt = 0;
    rad_op     op_img_ff_in_b = 0, op_img_ff_act = 0, op_ar_img_ff = 0, op_img_ff_out_b = 0;
    rad_op     op_txt_ff_in_b = 0, op_txt_ff_act = 0, op_ar_txt_ff = 0, op_txt_ff_out_b = 0;

    int        cs_img_in = -1, cs_txt_in = -1, cs_to_out = -1, cs_to_add_out = -1;
    int        cs_img_mlp_in = -1, cs_img_mlp_out = -1, cs_txt_mlp_in = -1, cs_txt_mlp_out = -1;
};

struct CondMeta {
    int64_t txt_len = 0;
    int64_t ref_total = 0;
    std::vector<std::pair<int64_t, int64_t>> ref_hw; /* (h_lat, w_lat) per ref */
};

struct Model {
    Names   nm{};
    Geom    gt{}, gd{};

    int64_t lanes = 1;
    int64_t max_image_tokens = kMaxImageTokens;
    int64_t max_refs = kDefaultRefs;
    int64_t ref_tokens_cap = 0;
    int64_t cond_rows = 0;
    int64_t te_rows = 0;
    int64_t store_rows = 0;
    int64_t C = 64; /* 4 * 16 VAE packed latent channels */

    LinearQ te_qkv0{}, dit_qkv0{};
    bool      te_i8 = false, dit_i8 = false;
    int64_t   te_g8 = RAD_SCALE_GROUP, dit_g8 = RAD_SCALE_GROUP;
    bool      dit_norm_i8 = false;

    /* ---- Qwen2.5-VL-7B conditioner */
    VisionTowerQwen25 vision{};
    std::vector<TeLayer> te;
    rad_weight w_tok = 0, w_te_norm = 0, w_txtnorm = 0, w_txtin = 0, b_txtin = 0;
    rad_buf    b_tx = 0, b_tkv = 0, b_th2 = 0, b_tgu = 0;
    rad_buf    b_te_final = 0, b_txtn = 0, b_txt_proj = 0;
    ActQ     a_th{}, a_tattn{}, a_tffn{};
    rad_op     op_embed = 0, op_mm = 0, op_te_norm = 0, op_txtnorm = 0, op_txtin = 0, op_store_t = 0;
    std::string te_rope_sections;
    CalibFull  calib_te{};

    /* ---- Wan 2.1 VAE encoder */
    Vae        enc{};
    VImg       enc_out{};
    std::string enc_mean, enc_std;
    rad_weight w_imgin = 0, b_imgin = 0;
    rad_buf    b_enc_cu = 0, b_enc_norm = 0, b_enc_pack = 0, b_enc_embed = 0;
    rad_op     op_enc_cu = 0, op_enc_norm = 0, op_enc_zero = 0, op_enc_pack = 0;
    rad_op     op_enc_project = 0, op_enc_store = 0;

    /* ---- per-lane state & conditioning store (PERSIST) */
    rad_buf b_state = 0, b_prev = 0, b_store = 0;
    mutable CondMeta cond_meta[2 * kMaxLanes]{};

    /* ---- 60L Dual-Stream MMDiT */
    int64_t t_ch = 256;
    rad_weight w_t1 = 0, b_t1 = 0, w_t2 = 0, b_t2 = 0;
    rad_weight w_nout_mod = 0, b_nout_mod = 0, w_pout = 0, b_pout = 0;
    rad_buf b_tp = 0, b_te1 = 0, b_te1s = 0, b_temb = 0;
    ActQ  a_tembs{};
    QuantAct q_tembs{};
    rad_buf b_mod_raw = 0, b_img_mod[2] = {}, b_txt_mod[2] = {}, b_fmod = 0;
    rad_buf b_lat = 0, b_himg = 0, b_href = 0;
    rad_buf b_img_h = 0, b_txt = 0;
    rad_buf b_img_ao = 0, b_txt_ao = 0;
    rad_buf b_hi = 0, b_hi_ao = 0, b_fz = 0, b_v = 0;

    /* Host-staged DENOISE index/pos buffers (PERSIST) */
    rad_buf b_img_pack_idx = 0, b_txt_cu = 0, b_mod_cu = 0, b_img_colmap = 0;
    rad_buf b_img_pos = 0, b_txt_pos = 0;
    rad_buf b_joint_from_streams = 0, b_img_from_joint = 0, b_txt_from_joint = 0;
    rad_buf b_tgt_from_imgh = 0;

    rad_op op_tp = 0, op_t_one = 0, op_t_zero = 0, op_t1 = 0, op_ts1 = 0, op_t2 = 0, op_ts2 = 0;
    rad_op op_fmod = 0;
    rad_op op_randn = 0, op_lgather = 0, op_imgin = 0;
    rad_op op_gtxt = 0, op_gref = 0, op_pack_img = 0;
    rad_op op_gtgt_h = 0, op_gtgt_ao = 0, op_fgate = 0, op_nout = 0, op_pout = 0, op_euler = 0;
    std::vector<DitLayer> dit;
    std::string dit_sections;
    CalibFull  calib_dit{};
    rad_buf    b_calib_scratch = 0;
    int        cs_tembs = -1;

    /* ---- Wan 2.1 VAE decoder */
    Vae     dec{};
    VImg    dec_out{};
    std::string dec_inv_std, dec_mean, dec_ones, dec_zeros;
    rad_buf b_dl = 0, b_dl2 = 0, b_decin = 0, b_cu4 = 0, b_img = 0, b_rgbf = 0;
    rad_op  op_dinv = 0, op_dadd = 0, op_dzero = 0, op_unpack = 0, op_cu4 = 0;
    rad_op  op_rgb = 0, op_bands = 0, op_rgb_bands = 0;
};

static Model g_model[MAX_SLOTS];

/* ================================================================== LoRA name aliases */
static int declare_lora_names(RadBuilder* b) {
    return lora_names(b, "transformer.", kLoraDiffusionSpellings, {});
}

/* ================================================================== declare: Qwen2.5-VL-7B */
static int declare_te(RadBuilder* b, const RadModelMeta* meta, Model& m, const RadBuildCtx* ctx) {
    Geom& g = m.gt;
    Names& nm = m.nm;
    const int64_t T = m.te_rows;
    const int64_t D = g.n_embd, q_dim = g.q_dim(), kv_dim = g.kv_dim();
    const int acc = RAD_ACCESS_PER_REQUEST;

    RAD_ARCH_TRY(map_copy(b, nm.f("te.token_embd.weight"),
                          nm.ckpt("model.embed_tokens.weight")));
    m.w_tok = decl_w(b, nm.f("te.token_embd.weight"), RAD_BF16, { g.n_vocab_all, D },
                     RAD_ACCESS_VOCAB, RAD_SHARD_NONE, grp_model());
    Geom gq = g;
    gq.max_tok = T;
    auto decl_probe = [&](const char* suffix, uint32_t dtype, std::initializer_list<int64_t> shp) {
        const char* full = nm.f(suffix);
        return decl_b(b, full, dtype, shp,
                      probe_buf_wants(full) ? RAD_BUF_PERSIST : RAD_BUF_TRANSIENT);
    };
    m.b_tx      = decl_probe("te.x", RAD_BF16, { T, D });
    m.a_th.x    = decl_probe("te.h", RAD_BF16, { T, D });
    RAD_ARCH_TRY(m.a_th.declare_pair(b, nm, gq, "te.h", D, T, m.te_i8, m.te_g8,
                                     "had_quant_act_i8g"));
    m.b_tkv     = decl_probe("te.qkv", RAD_BF16, { T, q_dim + 2 * kv_dim });
    m.a_tattn.x = decl_probe("te.attn", RAD_BF16, { T, q_dim });
    RAD_ARCH_TRY(m.a_tattn.declare_pair(b, nm, gq, "te.attn", q_dim, T, m.te_i8, m.te_g8,
                                        "had_quant_act_i8g"));
    m.b_th2     = decl_probe("te.h2", RAD_BF16, { T, D });
    m.b_tgu     = decl_probe("te.gate_up", RAD_BF16, { T, 2 * g.n_ff });
    m.a_tffn.x  = decl_probe("te.ffn", RAD_BF16, { T, g.n_ff });
    RAD_ARCH_TRY(m.a_tffn.declare_pair(b, nm, gq, "te.ffn", g.n_ff, T, m.te_i8, m.te_g8,
                                       "gated_had_quant_i8g"));

    m.op_embed = rw(b, RAD_OP(b, "embed_lookup",
                              RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n_embd", D),
                                         RAD_INT("n_vocab", g.n_vocab_all),
                                         RAD_STR("dtype", "bf16"),
                                         RAD_INT("vocab_offset", 0)),
                              RAD_WEIGHTS(m.w_tok)),
                    {}, { m.b_tx });
    if (m.vision.active) {
        m.op_mm = rw(b, RAD_OP(b, "scatter_rows",
                               RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", D),
                                          RAD_STR("dtype", "bf16")),
                               RAD_NOWEIGHTS),
                     { m.vision.b_out, m.b_tx }, { m.b_tx });
        if (!m.op_mm) return RAD_E_INVAL;
    }

    std::vector<double> sec = meta_list(meta, "text_config.rope_scaling.mrope_section");
    if (sec.size() != 3) sec = meta_list(meta, "rope_scaling.mrope_section");
    if (sec.size() != 3) sec = meta_list(meta, "rope_parameters.mrope_section");
    char sec_buf[48];
    if (sec.size() == 3)
        std::snprintf(sec_buf, sizeof sec_buf, "%d %d %d", (int)sec[0], (int)sec[1], (int)sec[2]);
    else
        std::snprintf(sec_buf, sizeof sec_buf, "16 24 24");
    m.te_rope_sections = sec_buf;

    const bool do_calib_te = ctx->calib_dir && *ctx->calib_dir &&
                             (!ctx->calib_layer_hi || ctx->calib_layer_lo < g.n_layer);
    if (do_calib_te) {
        if (!rad_op_declared(b, "gram_accum")) {
            std::fprintf(stderr, "radiance: qwenimageeditplus: --calib-dir requires gram_accum\n");
            return RAD_E_UNSUPPORTED;
        }
        Geom gc = g;
        gc.max_tok = T;
        RAD_ARCH_TRY(m.calib_te.begin(b, nm, gc, ctx, g.n_layer, std::max(q_dim, g.n_ff) * g.world,
                                      std::max({ D, q_dim * g.world, g.n_ff * g.world }),
                                      "calib.te", m.b_calib_scratch));
    }

    m.te.resize((size_t)g.n_layer);
    const char* pre = "model.layers";
    for (int64_t l = 0; l < g.n_layer; ++l) {
        TeLayer& L = m.te[(size_t)l];
        const int li = (int)l;
        const int grp = kGrpTe + li;

        L.w_n1 = wcopy(b, nm.f("te.blk.%d.attn_norm.weight", li),
                       nm.ckpt("%s.%d.input_layernorm.weight", pre, li),
                       RAD_BF16, { D }, acc, RAD_SHARD_NONE, grp);
        L.w_n2 = wcopy(b, nm.f("te.blk.%d.ffn_norm.weight", li),
                       nm.ckpt("%s.%d.post_attention_layernorm.weight", pre, li),
                       RAD_BF16, { D }, acc, RAD_SHARD_NONE, grp);
        RAD_ARCH_TRY(map_concat(b, nm.f("te.blk.%d.attn_qkv.bias", li),
                                { nm.ckpt("%s.%d.self_attn.q_proj.bias", pre, li),
                                  nm.ckpt("%s.%d.self_attn.k_proj.bias", pre, li),
                                  nm.ckpt("%s.%d.self_attn.v_proj.bias", pre, li) }));
        L.b_qkv = decl_w(b, nm.f("te.blk.%d.attn_qkv.bias", li), RAD_BF16,
                         { q_dim + 2 * kv_dim }, acc, RAD_SHARD_ROW, grp_layer(grp), 0,
                         { q_dim, kv_dim, kv_dim });
        if (!L.w_n1 || !L.w_n2 || !L.b_qkv) return RAD_E_INVAL;

        L.op_n1 = rw(b, RAD_OP(b, "rmsnorm",
                               RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", D),
                                          RAD_F64("eps", g.eps), RAD_STR("dtype", "bf16")),
                               RAD_WEIGHTS(L.w_n1)),
                     { m.b_tx }, { m.a_th.x });
        RAD_ARCH_TRY(L.q_h.declare(b, gq, m.a_th, D));
        init_lp8_i8(L.qkv, g, m.te_i8, m.te_g8, acc);
        RAD_ARCH_TRY(L.qkv.declare(b, nm, g, nm.f("te.blk.%d.attn_qkv", li), q_dim + 2 * kv_dim, D,
                                   RAD_SHARD_ROW, grp_layer(grp),
                                   { nm.ckpt("%s.%d.self_attn.q_proj.weight", pre, li),
                                     nm.ckpt("%s.%d.self_attn.k_proj.weight", pre, li),
                                     nm.ckpt("%s.%d.self_attn.v_proj.weight", pre, li) },
                                   m.a_th, m.b_tkv, T, { q_dim, kv_dim, kv_dim }));
        L.op_qkv_b = add_bias_op(b, T, q_dim + 2 * kv_dim, L.b_qkv, m.b_tkv);
        L.op_rope = rw(b, RAD_OP(b, "rope",
                                 RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("head_dim", g.head_dim),
                                            RAD_INT("n_head", g.n_head),
                                            RAD_INT("n_head_kv", g.n_head_kv),
                                            RAD_F64("theta", g.theta), RAD_F64("scale", 1.0),
                                            RAD_STR("mode", "mrope"),
                                            RAD_INT("rotary_dim", g.head_dim),
                                            RAD_STR("sections", m.te_rope_sections.c_str())),
                                 RAD_NOWEIGHTS),
                       { m.b_tkv }, { m.b_tkv });
        const int gqa = (int)(g.n_head / g.n_head_kv);
        L.op_attn = rw(b, RAD_OP(b, "attn_dense",
                                 RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("head_dim", g.head_dim),
                                            RAD_INT("gqa", gqa), RAD_INT("causal", 1),
                                            RAD_STR("dtype", "bf16"),
                                            RAD_F64("scale", 1.0 / std::sqrt((double)g.head_dim))),
                                 RAD_NOWEIGHTS),
                       { m.b_tkv }, { m.a_tattn.x });
        RAD_ARCH_TRY(L.q_attn.declare(b, gq, m.a_tattn, q_dim));
        init_lp8_i8(L.o, g, m.te_i8, m.te_g8, acc);
        RAD_ARCH_TRY(L.o.declare(b, nm, g, nm.f("te.blk.%d.attn_output", li), D, q_dim,
                                 RAD_SHARD_COL, grp_layer(grp),
                                 { nm.ckpt("%s.%d.self_attn.o_proj.weight", pre, li) },
                                 m.a_tattn, m.b_th2, T));
        L.op_ar1  = all_reduce_op(b, g, m.b_th2, T, D);
        L.op_add1 = rw(b, RAD_OP(b, "add",
                                 RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", D),
                                            RAD_STR("dtype", "bf16")),
                                 RAD_NOWEIGHTS),
                       { m.b_tx, m.b_th2 }, { m.b_tx });

        L.op_n2 = rw(b, RAD_OP(b, "rmsnorm",
                               RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", D),
                                          RAD_F64("eps", g.eps), RAD_STR("dtype", "bf16")),
                               RAD_WEIGHTS(L.w_n2)),
                     { m.b_tx }, { m.a_th.x });
        init_lp8_i8(L.gate_up, g, m.te_i8, m.te_g8, acc);
        RAD_ARCH_TRY(L.gate_up.declare(b, nm, g, nm.f("te.blk.%d.ffn_gate_up", li), 2 * g.n_ff, D,
                                       RAD_SHARD_ROW, grp_layer(grp),
                                       { nm.ckpt("%s.%d.mlp.gate_proj.weight", pre, li),
                                         nm.ckpt("%s.%d.mlp.up_proj.weight", pre, li) },
                                       m.a_th, m.b_tgu, T, { g.n_ff, g.n_ff }));
        RAD_ARCH_TRY(L.gq.declare(b, gq, m.b_tgu, m.a_tffn, g.n_ff, "silu", T, true));
        init_lp8_i8(L.down, g, m.te_i8, m.te_g8, acc);
        RAD_ARCH_TRY(L.down.declare(b, nm, g, nm.f("te.blk.%d.ffn_down", li), D, g.n_ff,
                                    RAD_SHARD_COL, grp_layer(grp),
                                    { nm.ckpt("%s.%d.mlp.down_proj.weight", pre, li) },
                                    m.a_tffn, m.b_th2, T));
        L.op_ar2  = all_reduce_op(b, g, m.b_th2, T, D);
        L.op_add2 = rw(b, RAD_OP(b, "add",
                                 RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", D),
                                            RAD_STR("dtype", "bf16")),
                                 RAD_NOWEIGHTS),
                       { m.b_tx, m.b_th2 }, { m.b_tx });

        if (!L.op_n1 || !L.op_qkv_b || !L.op_rope || !L.op_attn || !L.op_add1 ||
            !L.op_n2 || !L.op_add2)
            return RAD_E_INVAL;

        if (m.calib_te.records(l)) {
            Geom gc = g;
            gc.max_tok = T;
            const std::string stem = nm.f("te.blk.%d", li);
            if (!m.te_i8) {
                L.cs_in = (int)m.calib_te.sites.size();
                RAD_ARCH_TRY(m.calib_te.site(b, gc, l, stem + ".input", stem + ".attn_qkv.weight",
                                             m.a_th.x, D, D));
                L.cs_o = (int)m.calib_te.sites.size();
                RAD_ARCH_TRY(m.calib_te.site(b, gc, l, stem + ".attn_output.input",
                                             stem + ".attn_output.weight",
                                             m.a_tattn.x, q_dim, q_dim * g.world));
                L.cs_mlp = (int)m.calib_te.sites.size();
                RAD_ARCH_TRY(m.calib_te.site(b, gc, l, stem + ".post_attention.input",
                                             stem + ".ffn_gate_up.weight", m.a_th.x, D, D));
                L.cs_down = (int)m.calib_te.sites.size();
                RAD_ARCH_TRY(m.calib_te.site(b, gc, l, stem + ".ffn_down.input",
                                             stem + ".ffn_down.weight",
                                             m.a_tffn.x, g.n_ff, g.n_ff * g.world));
            } else if (g.world == 1) {
                const uint32_t dom = (uint32_t)m.te_g8;
                L.cs_in = (int)m.calib_te.sites.size();
                RAD_ARCH_TRY(m.calib_te.site_i8(b, gc, l, stem + ".input", stem + ".attn_qkv.weight",
                                                m.a_th.cq(), m.a_th.cs(), D, dom));
                L.cs_o = (int)m.calib_te.sites.size();
                RAD_ARCH_TRY(m.calib_te.site_i8(b, gc, l, stem + ".attn_output.input",
                                                stem + ".attn_output.weight",
                                                m.a_tattn.cq(), m.a_tattn.cs(), q_dim, dom));
                L.cs_mlp = (int)m.calib_te.sites.size();
                RAD_ARCH_TRY(m.calib_te.site_i8(b, gc, l, stem + ".post_attention.input",
                                                stem + ".ffn_gate_up.weight",
                                                m.a_th.cq(), m.a_th.cs(), D, dom));
                L.cs_down = (int)m.calib_te.sites.size();
                RAD_ARCH_TRY(m.calib_te.site_i8(b, gc, l, stem + ".ffn_down.input",
                                                stem + ".ffn_down.weight",
                                                m.a_tffn.cq(), m.a_tffn.cs(), g.n_ff, dom));
            }
        }
    }

    /* Post-LM final norm -> transformer.txt_norm -> transformer.txt_in -> cond_store */
    const int64_t Dd = m.gd.n_embd;
    const int64_t Pmax = m.cond_rows;
    m.b_te_final = decl_probe("te.final", RAD_BF16, { T, D });
    m.w_te_norm = wcopy(b, nm.f("te.output_norm.weight"), nm.ckpt("model.norm.weight"),
                        RAD_BF16, { D }, acc, RAD_SHARD_NONE, kGrpTxtIn);
    m.op_te_norm = rw(b, RAD_OP(b, "rmsnorm",
                                RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", D),
                                           RAD_F64("eps", g.eps), RAD_STR("dtype", "bf16")),
                                RAD_WEIGHTS(m.w_te_norm)),
                      { m.b_tx }, { m.b_te_final });

    m.b_txtn     = decl_probe("txt.norm_out", RAD_BF16, { Pmax, D });
    m.b_txt_proj = decl_probe("txt.proj_out", RAD_BF16, { Pmax, Dd });
    m.w_txtnorm = wcopy(b, nm.f("txt.norm.weight"), nm.ckpt("transformer.txt_norm.weight"),
                        RAD_BF16, { D }, acc, RAD_SHARD_NONE, kGrpTxtIn);
    m.op_txtnorm = rw(b, RAD_OP(b, "rmsnorm",
                                RAD_PARAMS(RAD_RANGE("M", 1, Pmax), RAD_INT("n", D),
                                           RAD_F64("eps", 1e-6), RAD_STR("dtype", "bf16"),
                                           RAD_F64("wadd", 0.0)),
                                RAD_WEIGHTS(m.w_txtnorm)),
                      { m.b_te_final }, { m.b_txtn });
    m.op_txtin = dense_bias(b, nm, "txt.in", "transformer.txt_in", Dd, D, Pmax,
                            m.b_txtn, m.b_txt_proj, &m.w_txtin, &m.b_txtin, acc, kGrpTxtIn);
    m.op_store_t = rw(b, RAD_OP(b, "lane_store",
                                RAD_PARAMS(RAD_RANGE("M", 1, Pmax), RAD_INT("n", Dd),
                                           RAD_INT("stride", 2 * m.store_rows),
                                           RAD_STR("dtype", "bf16")),
                                RAD_NOWEIGHTS),
                      { m.b_txt_proj, m.b_store }, { m.b_store });

    return m.w_tok && m.op_embed && m.w_te_norm && m.op_te_norm && m.w_txtnorm &&
           m.op_txtnorm && m.op_txtin && m.op_store_t
               ? RAD_OK : RAD_E_INVAL;
}

/* ================================================================== declare: Wan 2.1 VAE encoder */
static int declare_reference_encoder(RadBuilder* b, const RadModelMeta* meta, Model& m) {
    Vae& v = m.enc;
    Names& nm = m.nm;
    v.nm = &nm;
    v.b = b;
    v.scope = "venc";
    v.down = true;
    v.first_group = kGrpVaeEnc;
    const int64_t enc_tok_cap = std::max(m.max_image_tokens, m.ref_tokens_cap);
    v.base_px = enc_tok_cap * 256;
    v.form = VAE_CONV_CAUSAL;
    const int64_t base = rad_meta_geti(meta, "vae.base_dim", 96);
    const int64_t channels = rad_meta_geti(meta, "vae.z_dim", 16);
    const int64_t blocks = rad_meta_geti(meta, "vae.num_res_blocks", 2);
    std::vector<double> mult = meta_list(meta, "vae.dim_mult");
    if (mult.empty()) mult = { 1, 2, 4, 4 };
    if (mult.size() != 4 || blocks != 2 || channels * 4 != m.C) {
        std::fprintf(stderr, "radiance: qwenimageeditplus: encoder requires Wan 2.1 16ch VAE\n");
        return RAD_E_UNSUPPORTED;
    }

    m.b_enc_cu = decl_b(b, nm.f("venc.cu"), RAD_I32, { 2 });
    if (!m.b_enc_cu) return RAD_E_INVAL;
    m.op_enc_cu = rw(b, RAD_OP(b, "cu_repeat",
                               RAD_PARAMS(RAD_RANGE("M", 1, 2), RAD_INT("mult", 4)),
                               RAD_NOWEIGHTS),
                     {}, { m.b_enc_cu });
    if (!m.op_enc_cu) return RAD_E_INVAL;

    const VImg input{ 0, rad_meta_geti(meta, "vae.input_channels", 3), 0 };
    VImg x = v.conv(input, base, 3, 1, 1, "same", "vae.encoder.conv_in");
    int index = 0;
    for (size_t level = 0; level < mult.size(); ++level) {
        const int64_t width = base * (int64_t)mult[level];
        for (int64_t block = 0; block < blocks; ++block)
            x = v.resblock(x, width, nm.ckpt("vae.encoder.down_blocks.%d", index++));
        if (level + 1 == mult.size()) break;
        v.form = VAE_CONV_2D;
        x = v.conv(x, width, 3, 2, 1, "down",
                   nm.ckpt("vae.encoder.down_blocks.%d.resample.1", index++));
        v.form = VAE_CONV_CAUSAL;
    }
    x = v.resblock(x, x.ch, "vae.encoder.mid_block.resnets.0");
    v.form = VAE_CONV_2D;
    x = v.attention(x, "vae.encoder.mid_block.attentions.0");
    v.form = VAE_CONV_CAUSAL;
    x = v.resblock(x, x.ch, "vae.encoder.mid_block.resnets.1");
    x = v.norm(x, true, "vae.encoder.norm_out", 4);
    x = v.conv(x, 2 * channels, 3, 1, 1, "same", "vae.encoder.conv_out");
    m.enc_out = v.conv(x, 2 * channels, 1, 1, 1, "same", "vae.quant_conv");
    if (!m.enc_out.buf) return RAD_E_INVAL;
    RAD_ARCH_TRY(v.attn_reads(m.b_enc_cu));

    const int64_t D = m.gd.n_embd, C = m.C, Z = C / 4;
    const auto mean = meta_list(meta, "vae.latents_mean");
    const auto sd   = meta_list(meta, "vae.latents_std");
    if ((int64_t)mean.size() != Z || (int64_t)sd.size() != Z) return RAD_E_SHAPE;
    for (int64_t i = 0; i < Z; ++i) {
        if (!std::isfinite(mean[i]) || !(sd[i] > 0) || !std::isfinite(sd[i])) return RAD_E_INVAL;
        m.enc_mean += (i ? " " : "") + std::to_string(mean[i]);
        m.enc_std  += (i ? " " : "") + std::to_string(sd[i]);
    }
    const char* venc_mode_name = nm.f("venc.mode");
    m.b_enc_norm  = decl_b(b, venc_mode_name, RAD_BF16, { 4 * enc_tok_cap, Z },
                           probe_buf_wants(venc_mode_name) ? RAD_BUF_PERSIST : RAD_BUF_TRANSIENT);
    m.b_enc_pack  = decl_b(b, nm.f("venc.pack"), RAD_BF16, { enc_tok_cap, C });
    m.b_enc_embed = decl_b(b, nm.f("venc.embed"), RAD_BF16, { enc_tok_cap, D });
    m.op_enc_norm = rw(b, RAD_OP(b, "chan_affine",
                                 RAD_PARAMS(RAD_RANGE("M", 1, 4 * enc_tok_cap), RAD_INT("n", Z),
                                            RAD_STR("mul", m.enc_std.c_str()),
                                            RAD_STR("add", m.enc_mean.c_str()),
                                            RAD_STR("mode", "inv"), RAD_STR("dtype", "bf16")),
                                 RAD_NOWEIGHTS),
                       { m.enc_out.buf }, { m.b_enc_norm });
    m.op_enc_zero = rw(b, RAD_OP(b, "fill",
                                 RAD_PARAMS(RAD_RANGE("M", 1, enc_tok_cap), RAD_INT("n", C),
                                            RAD_STR("dtype", "bf16"), RAD_F64("value", 0.0)),
                                 RAD_NOWEIGHTS),
                       {}, { m.b_enc_pack });
    m.op_enc_pack = rw(b, RAD_OP(b, "s2d_avg_add",
                                 RAD_PARAMS(RAD_RANGE("M", 1, enc_tok_cap), RAD_INT("cin", Z),
                                            RAD_INT("cout", C), RAD_INT("ft", 1),
                                            RAD_STR("dtype", "bf16")),
                                 RAD_NOWEIGHTS),
                       { m.b_enc_norm, m.b_enc_pack }, { m.b_enc_pack });
    m.op_enc_project = rw(b, RAD_OP(b, "gemm_nt_bias",
                                    RAD_PARAMS(RAD_RANGE("M", 1, enc_tok_cap), RAD_INT("N", D),
                                               RAD_INT("K", C), RAD_STR("dtype", "bf16"),
                                               RAD_STR("act", "none")),
                                    RAD_WEIGHTS(m.w_imgin, m.b_imgin)),
                          { m.b_enc_pack }, { m.b_enc_embed });
    m.op_enc_store = rw(b, RAD_OP(b, "lane_store",
                                  RAD_PARAMS(RAD_RANGE("M", 1, enc_tok_cap), RAD_INT("n", D),
                                             RAD_INT("stride", 2 * m.store_rows),
                                             RAD_STR("dtype", "bf16")),
                                  RAD_NOWEIGHTS),
                        { m.b_enc_embed, m.b_store }, { m.b_store });
    return m.op_enc_norm && m.op_enc_zero && m.op_enc_pack && m.op_enc_project && m.op_enc_store
               ? RAD_OK : RAD_E_INVAL;
}

/* ================================================================== declare: 60L Dual-Stream MMDiT */
static int declare_dit(RadBuilder* b, const RadModelMeta* meta, Model& m, const RadBuildCtx* ctx) {
    Geom& g = m.gd;
    Names& nm = m.nm;
    const int64_t T = g.max_tok, S = g.max_seqs, MS = 2 * S;
    const int64_t T_txt = std::min<int64_t>(T, S * m.cond_rows);
    const int64_t T_tgt = std::min<int64_t>(T, S * m.max_image_tokens);
    const int64_t T_ref = std::min<int64_t>(T, std::max<int64_t>(1, S * m.max_refs * m.ref_tokens_cap));
    const int64_t T_img = std::min<int64_t>(T, T_tgt + S * m.max_refs * m.ref_tokens_cap);
    Geom g_img = g;
    g_img.max_tok = T_img;
    Geom g_txt = g;
    g_txt.max_tok = T_txt;
    const int64_t D = g.n_embd, hd = g.head_dim, qd = g.q_dim();
    const int64_t C = m.C, L = g.n_layer;
    const double eps = g.eps;
    const int gx = kGrpDit;
    const int acc_tok = RAD_ACCESS_PER_TOKEN;

    /* ---- timestep embeddings over 2*S rows ([0..S) = sigma, [S..2S) = 0) */
    Geom gq_ms = g;
    gq_ms.max_tok = MS;
    m.t_ch = rad_meta_geti(meta, "transformer.timestep_channels", 256);
    m.b_tp      = decl_b(b, nm.f("dit.tp"), RAD_BF16, { MS, m.t_ch });
    m.b_te1     = decl_b(b, nm.f("dit.te1"), RAD_BF16, { MS, D });
    m.b_te1s    = decl_b(b, nm.f("dit.te1s"), RAD_BF16, { MS, D });
    m.b_temb    = decl_b(b, nm.f("dit.temb"), RAD_BF16, { MS, D });
    m.a_tembs.x = decl_b(b, nm.f("dit.tembs"), RAD_BF16, { MS, D });
    RAD_ARCH_TRY(m.a_tembs.declare_pair(b, nm, gq_ms, "dit.tembs", D, MS, m.dit_i8, m.dit_g8,
                                        "had_quant_act_i8g"));
    RAD_ARCH_TRY(m.q_tembs.declare(b, gq_ms, m.a_tembs, D));

    m.b_mod_raw    = decl_b(b, nm.f("dit.mod_raw"), RAD_BF16, { MS, 6 * D });
    m.b_img_mod[0] = decl_b(b, nm.f("dit.img_mod0"), RAD_BF16, { MS, 6 * D });
    m.b_img_mod[1] = decl_b(b, nm.f("dit.img_mod1"), RAD_BF16, { MS, 6 * D });
    m.b_txt_mod[0] = decl_b(b, nm.f("dit.txt_mod0"), RAD_BF16, { S, 6 * D });
    m.b_txt_mod[1] = decl_b(b, nm.f("dit.txt_mod1"), RAD_BF16, { S, 6 * D });
    m.b_fmod       = decl_b(b, nm.f("dit.fmod"), RAD_BF16, { S, 2 * D });

    m.op_tp = rw(b, RAD_OP(b, "timestep_embed",
                           RAD_PARAMS(RAD_RANGE("M", 1, S), RAD_INT("n", m.t_ch),
                                      RAD_F64("scale", 1000.0), RAD_F64("max_period", 10000.0),
                                      RAD_INT("round", 1), RAD_STR("dtype", "bf16")),
                           RAD_NOWEIGHTS),
                 {}, { m.b_tp });
    m.op_t_one = rw(b, RAD_OP(b, "fill",
                              RAD_PARAMS(RAD_RANGE("M", 1, S), RAD_INT("n", m.t_ch / 2),
                                         RAD_STR("dtype", "bf16"), RAD_F64("value", 1.0)),
                              RAD_NOWEIGHTS),
                    {}, { m.b_tp });
    m.op_t_zero = rw(b, RAD_OP(b, "fill",
                               RAD_PARAMS(RAD_RANGE("M", 1, S), RAD_INT("n", m.t_ch / 2),
                                          RAD_STR("dtype", "bf16"), RAD_F64("value", 0.0)),
                               RAD_NOWEIGHTS),
                     {}, { m.b_tp });
    m.op_t1 = dense_bias(b, nm, "dit.t1", "transformer.time_text_embed.timestep_embedder.linear_1",
                         D, m.t_ch, MS, m.b_tp, m.b_te1, &m.w_t1, &m.b_t1, acc_tok, gx);
    m.op_ts1 = unary_op(b, "silu", MS, D, m.b_te1, m.b_te1s);
    m.op_t2 = dense_bias(b, nm, "dit.t2", "transformer.time_text_embed.timestep_embedder.linear_2",
                         D, D, MS, m.b_te1s, m.b_temb, &m.w_t2, &m.b_t2, acc_tok, gx);
    m.op_ts2 = unary_op(b, "silu", MS, D, m.b_temb, m.a_tembs.x);

    {
        const char* sw = nm.ckpt("transformer.norm_out.linear.weight");
        const char* sb = nm.ckpt("transformer.norm_out.linear.bias");
        RAD_ARCH_TRY(map_rows(b, nm.f("dit.norm_out.weight"), { { sw, (int)D, D }, { sw, 0, D } }));
        RAD_ARCH_TRY(map_rows(b, nm.f("dit.norm_out.bias"), { { sb, (int)D, D }, { sb, 0, D } }));
        m.w_nout_mod = decl_w(b, nm.f("dit.norm_out.weight"), RAD_BF16, { 2 * D, D },
                              acc_tok, RAD_SHARD_NONE, grp_layer(gx));
        m.b_nout_mod = decl_w(b, nm.f("dit.norm_out.bias"), RAD_BF16, { 2 * D },
                              acc_tok, RAD_SHARD_NONE, grp_layer(gx));
        m.op_fmod = rw(b, RAD_OP(b, "gemm_nt_bias",
                                 RAD_PARAMS(RAD_RANGE("M", 1, S), RAD_INT("N", 2 * D),
                                            RAD_INT("K", D), RAD_STR("dtype", "bf16"),
                                            RAD_STR("act", "none")),
                                 RAD_WEIGHTS(m.w_nout_mod, m.b_nout_mod)),
                       { m.a_tembs.x }, { m.b_fmod });
    }
    if (!m.op_tp || !m.op_t_one || !m.op_t_zero || !m.op_t1 || !m.op_ts1 ||
        !m.op_t2 || !m.op_ts2 || !m.op_fmod)
        return RAD_E_INVAL;

    /* ---- input streams & host-staged routing/positions */
    m.b_lat    = decl_b(b, nm.f("dit.lat"), RAD_BF16, { T_tgt, C });
    m.b_himg   = decl_b(b, nm.f("dit.himg"), RAD_BF16, { T_tgt, D });
    m.b_href   = decl_b(b, nm.f("dit.href"), RAD_BF16, { T_ref, D });
    m.b_img_h  = decl_b(b, nm.f("dit.img_h"), RAD_BF16, { T_img, D });
    m.b_txt    = decl_b(b, nm.f("dit.txt"), RAD_BF16, { T_txt, D });
    m.b_img_ao = decl_b(b, nm.f("dit.img_ao"), RAD_BF16, { T_img, D });
    m.b_txt_ao = decl_b(b, nm.f("dit.txt_ao"), RAD_BF16, { T_txt, D });

    m.b_img_pack_idx       = decl_b(b, nm.f("dit.img_pack_idx"), RAD_I32, { T_img }, RAD_BUF_PERSIST);
    m.b_txt_cu             = decl_b(b, nm.f("dit.txt_cu"), RAD_I32, { S + 1 }, RAD_BUF_PERSIST);
    m.b_mod_cu             = decl_b(b, nm.f("dit.mod_cu"), RAD_I32, { MS + 1 }, RAD_BUF_PERSIST);
    m.b_img_colmap         = decl_b(b, nm.f("dit.img_colmap"), RAD_I32, { MS }, RAD_BUF_PERSIST);
    m.b_img_pos            = decl_b(b, nm.f("dit.img_pos"), RAD_I32, { 3, T_img }, RAD_BUF_PERSIST);
    m.b_txt_pos            = decl_b(b, nm.f("dit.txt_pos"), RAD_I32, { 3, T_txt }, RAD_BUF_PERSIST);
    m.b_joint_from_streams = decl_b(b, nm.f("dit.joint_from_streams"), RAD_I32, { T }, RAD_BUF_PERSIST);
    m.b_img_from_joint     = decl_b(b, nm.f("dit.img_from_joint"), RAD_I32, { T_img }, RAD_BUF_PERSIST);
    m.b_txt_from_joint     = decl_b(b, nm.f("dit.txt_from_joint"), RAD_I32, { T_txt }, RAD_BUF_PERSIST);
    m.b_tgt_from_imgh      = decl_b(b, nm.f("dit.tgt_from_imgh"), RAD_I32, { T_tgt }, RAD_BUF_PERSIST);

    m.op_randn = rw(b, RAD_OP(b, "randn_lanes",
                              RAD_PARAMS(RAD_RANGE("M", 1, T_tgt), RAD_INT("n", C),
                                         RAD_INT("stride", m.max_image_tokens),
                                         RAD_STR("dtype", "bf16")),
                              RAD_NOWEIGHTS),
                    { m.b_state }, { m.b_state });
    m.op_lgather = rw(b, RAD_OP(b, "lane_gather",
                                RAD_PARAMS(RAD_RANGE("M", 1, T_tgt), RAD_INT("n", C),
                                           RAD_INT("stride", m.max_image_tokens),
                                           RAD_STR("dtype", "bf16")),
                                RAD_NOWEIGHTS),
                      { m.b_state }, { m.b_lat });
    m.op_imgin = dense_bias(b, nm, "dit.img_in", "transformer.img_in", D, C, T_tgt,
                            m.b_lat, m.b_himg, &m.w_imgin, &m.b_imgin, acc_tok, gx);
    m.op_gtxt = rw(b, RAD_OP(b, "gather_rows",
                             RAD_PARAMS(RAD_RANGE("M", 1, T_txt), RAD_INT("n", D),
                                        RAD_STR("dtype", "bf16")),
                             RAD_NOWEIGHTS),
                   { m.b_store }, { m.b_txt });
    m.op_gref = rw(b, RAD_OP(b, "gather_rows",
                             RAD_PARAMS(RAD_RANGE("M", 1, T_ref), RAD_INT("n", D),
                                        RAD_STR("dtype", "bf16")),
                             RAD_NOWEIGHTS),
                   { m.b_store }, { m.b_href });
    m.op_pack_img = rw(b, RAD_OP(b, "gather_rows2",
                                 RAD_PARAMS(RAD_RANGE("M", 1, T_img), RAD_INT("n", D),
                                            RAD_STR("dtype", "bf16")),
                                 RAD_NOWEIGHTS),
                       { m.b_himg, m.b_href, m.b_img_pack_idx }, { m.b_img_h });
    if (!m.b_lat || !m.b_himg || !m.b_href || !m.b_img_h || !m.b_txt || !m.b_img_ao || !m.b_txt_ao ||
        !m.b_img_pack_idx || !m.b_txt_cu || !m.b_mod_cu || !m.b_img_colmap || !m.b_img_pos ||
        !m.b_txt_pos || !m.b_joint_from_streams || !m.b_img_from_joint || !m.b_txt_from_joint ||
        !m.b_tgt_from_imgh || !m.op_randn || !m.op_lgather || !m.op_imgin || !m.op_gtxt ||
        !m.op_gref || !m.op_pack_img)
        return RAD_E_INVAL;

    const std::vector<double> ax = meta_list(meta, "transformer.axes_dims_rope");
    char sec_buf[48];
    if (ax.size() == 3 && (int64_t)(ax[0] + ax[1] + ax[2]) == hd)
        std::snprintf(sec_buf, sizeof sec_buf, "%d %d %d",
                      (int)ax[0] / 2, (int)ax[1] / 2, (int)ax[2] / 2);
    else
        std::snprintf(sec_buf, sizeof sec_buf, "8 28 28");
    m.dit_sections = sec_buf;

    m.dit_norm_i8 = m.dit_i8 && rad_op_declared(b, "had_quant_act_i8g") != 0 &&
                    rad_op_declared(b, "rms_mod_had_quant_i8g") != 0;

    const bool do_calib_dit = ctx->calib_dir && *ctx->calib_dir &&
                              (!ctx->calib_layer_hi || ctx->calib_layer_lo < L);
    if (do_calib_dit) {
        if (!rad_op_declared(b, "gram_accum")) {
            std::fprintf(stderr, "radiance: qwenimageeditplus: --calib-dir requires gram_accum\n");
            return RAD_E_UNSUPPORTED;
        }
        Geom gc = g;
        gc.max_tok = std::max(T, MS);
        RAD_ARCH_TRY(m.calib_dit.begin(b, nm, gc, ctx, L, std::max(qd, g.n_ff) * g.world,
                                       std::max({ D, qd * g.world, g.n_ff * g.world }),
                                       "calib.dit", m.b_calib_scratch));
        std::string mod_linears;
        for (int64_t li = 0; li < L; ++li) {
            if (li) mod_linears += ',';
            mod_linears += nm.f("dit.blk.%d.img_mod.weight,dit.blk.%d.txt_mod.weight",
                                (int)li, (int)li);
        }
        m.cs_tembs = (int)m.calib_dit.sites.size();
        if (!m.dit_i8) {
            RAD_ARCH_TRY(m.calib_dit.site(b, gc, -1, "dit.temb_silu.input", mod_linears,
                                          m.a_tembs.x, D, D));
        } else if (g.world == 1) {
            RAD_ARCH_TRY(m.calib_dit.site_i8(b, gc, -1, "dit.temb_silu.input", mod_linears,
                                             m.a_tembs.cq(), m.a_tembs.cs(), D, (uint32_t)m.dit_g8));
        }
    }

    m.dit.resize((size_t)L);
    for (int64_t l = 0; l < L; ++l) {
        DitLayer& B = m.dit[(size_t)l];
        const int li = (int)l;
        const int grp = kGrpDit + 1 + li;
        const char* pre = nm.ckpt("transformer.transformer_blocks.%d", li);
        const char* dn  = nm.f("dit.blk.%d", li);
        const bool gated_n1 = l > 0;
        const rad_buf img_mod_cur  = m.b_img_mod[l & 1];
        const rad_buf txt_mod_cur  = m.b_txt_mod[l & 1];
        const rad_buf img_mod_prev = m.b_img_mod[(l - 1) & 1];
        const rad_buf txt_mod_prev = m.b_txt_mod[(l - 1) & 1];

        /* ---- modulations (no map_rows: weights are already [shift1, scale1, gate1, shift2, scale2, gate2]) */
        init_lp8_i8(B.img_mod, g, m.dit_i8, m.dit_g8, acc_tok);
        RAD_ARCH_TRY(B.img_mod.declare(b, nm, g, nm.f("%s.img_mod", dn), 6 * D, D, RAD_SHARD_NONE,
                                       grp_layer(grp), { nm.ckpt("%s.img_mod.1.weight", pre) },
                                       m.a_tembs, m.b_mod_raw, MS));
        B.b_img_mod = wcopy(b, nm.f("%s.img_mod.bias", dn), nm.ckpt("%s.img_mod.1.bias", pre),
                            RAD_BF16, { 6 * D }, acc_tok, RAD_SHARD_NONE, grp);
        B.op_img_mod_b = rw(b, RAD_OP(b, "table_add",
                                      RAD_PARAMS(RAD_RANGE("M", 1, MS), RAD_INT("n", 6 * D),
                                                 RAD_INT("L", 1), RAD_STR("dtype", "bf16")),
                                      RAD_WEIGHTS(B.b_img_mod)),
                            { m.b_mod_raw }, { img_mod_cur });

        init_lp8_i8(B.txt_mod, g, m.dit_i8, m.dit_g8, acc_tok);
        RAD_ARCH_TRY(B.txt_mod.declare(b, nm, g, nm.f("%s.txt_mod", dn), 6 * D, D, RAD_SHARD_NONE,
                                       grp_layer(grp), { nm.ckpt("%s.txt_mod.1.weight", pre) },
                                       m.a_tembs, m.b_mod_raw, S));
        B.b_txt_mod = wcopy(b, nm.f("%s.txt_mod.bias", dn), nm.ckpt("%s.txt_mod.1.bias", pre),
                            RAD_BF16, { 6 * D }, acc_tok, RAD_SHARD_NONE, grp);
        B.op_txt_mod_b = rw(b, RAD_OP(b, "table_add",
                                      RAD_PARAMS(RAD_RANGE("M", 1, S), RAD_INT("n", 6 * D),
                                                 RAD_INT("L", 1), RAD_STR("dtype", "bf16")),
                                      RAD_WEIGHTS(B.b_txt_mod)),
                            { m.b_mod_raw }, { txt_mod_cur });

        /* ---- per-layer block activations (bounded by stream, scoped to layer l for arena aliasing) */
        if (!m.dit_norm_i8) {
            B.a_img_hm.x = decl_b(b, nm.f("%s.img_hm", dn), RAD_BF16, { T_img, D });
            B.a_txt_hm.x = decl_b(b, nm.f("%s.txt_hm", dn), RAD_BF16, { T_txt, D });
            if (!B.a_img_hm.x || !B.a_txt_hm.x) return RAD_E_INVAL;
        }
        RAD_ARCH_TRY(B.a_img_hm.declare_pair(b, nm, g_img, nm.f("%s.img_hm", dn), D, T_img,
                                             m.dit_i8, m.dit_g8, "had_quant_act_i8g"));
        RAD_ARCH_TRY(B.a_txt_hm.declare_pair(b, nm, g_txt, nm.f("%s.txt_hm", dn), D, T_txt,
                                             m.dit_i8, m.dit_g8, "had_quant_act_i8g"));
        B.t_img_qkv    = decl_b(b, nm.f("%s.img_qkv", dn), RAD_BF16, { T_img, 3 * qd });
        B.t_txt_qkv    = decl_b(b, nm.f("%s.txt_qkv", dn), RAD_BF16, { T_txt, 3 * qd });
        B.b_joint_qkv  = decl_b(b, nm.f("%s.joint_qkv", dn), RAD_BF16, { T, 3 * qd });
        B.b_joint_attn = decl_b(b, nm.f("%s.joint_attn", dn), RAD_BF16, { T, qd });
        B.a_img_attn.x = decl_b(b, nm.f("%s.img_attn", dn), RAD_BF16, { T_img, qd });
        B.a_txt_attn.x = decl_b(b, nm.f("%s.txt_attn", dn), RAD_BF16, { T_txt, qd });
        RAD_ARCH_TRY(B.a_img_attn.declare_pair(b, nm, g_img, nm.f("%s.img_attn", dn), qd, T_img,
                                               m.dit_i8, m.dit_g8, "had_quant_act_i8g"));
        RAD_ARCH_TRY(B.a_txt_attn.declare_pair(b, nm, g_txt, nm.f("%s.txt_attn", dn), qd, T_txt,
                                               m.dit_i8, m.dit_g8, "had_quant_act_i8g"));
        B.t_img_ff_in  = decl_b(b, nm.f("%s.img_ff_in", dn), RAD_BF16, { T_img, g.n_ff });
        B.t_txt_ff_in  = decl_b(b, nm.f("%s.txt_ff_in", dn), RAD_BF16, { T_txt, g.n_ff });
        B.a_img_ffn.x  = decl_b(b, nm.f("%s.img_ffn", dn), RAD_BF16, { T_img, g.n_ff });
        B.a_txt_ffn.x  = decl_b(b, nm.f("%s.txt_ffn", dn), RAD_BF16, { T_txt, g.n_ff });
        RAD_ARCH_TRY(B.a_img_ffn.declare_pair(b, nm, g_img, nm.f("%s.img_ffn", dn), g.n_ff, T_img,
                                              m.dit_i8, m.dit_g8, "had_quant_act_i8g"));
        RAD_ARCH_TRY(B.a_txt_ffn.declare_pair(b, nm, g_txt, nm.f("%s.txt_ffn", dn), g.n_ff, T_txt,
                                              m.dit_i8, m.dit_g8, "had_quant_act_i8g"));
        if (!B.t_img_qkv || !B.t_txt_qkv || !B.b_joint_qkv || !B.b_joint_attn ||
            !B.a_img_attn.x || !B.a_txt_attn.x || !B.t_img_ff_in || !B.t_txt_ff_in ||
            !B.a_img_ffn.x || !B.a_txt_ffn.x)
            return RAD_E_INVAL;

        auto make_rms_mod = [&](int64_t row_cap, bool gt, rad_buf y, rad_buf gbuf, rad_buf mod_tab,
                                rad_buf cu_buf, rad_buf xbuf, ActQ& out_a, rad_buf colmap) -> rad_op {
            rad_op op = m.dit_norm_i8
                ? RAD_OP(b, "rms_mod_had_quant_i8g",
                         RAD_PARAMS(RAD_RANGE("M", 1, row_cap), RAD_INT("n", D),
                                    RAD_F64("eps", eps), RAD_INT("group", m.dit_g8),
                                    RAD_INT("gated", gt ? 1 : 0), RAD_STR("dtype", "bf16"),
                                    RAD_STR("norm", "layer")),
                         RAD_NOWEIGHTS)
                : RAD_OP(b, "rms_mod",
                         RAD_PARAMS(RAD_RANGE("M", 1, row_cap), RAD_INT("n", D),
                                    RAD_F64("eps", eps), RAD_INT("gated", gt ? 1 : 0),
                                    RAD_STR("dtype", "bf16"), RAD_STR("norm", "layer")),
                         RAD_NOWEIGHTS);
            if (!op) return 0;
            std::vector<rad_buf> rds;
            if (gt) { rds.push_back(y); rds.push_back(gbuf); }
            rds.push_back(mod_tab);
            rds.push_back(cu_buf);
            rds.push_back(xbuf);
            if (colmap) rds.push_back(colmap);
            rad_op_reads(b, op, rds.data(), (int)rds.size());
            if (m.dit_norm_i8) {
                rad_buf wq[3] = { out_a.cq(), out_a.cs(), xbuf };
                rad_op_writes(b, op, wq, 3);
            } else {
                rad_buf wb[2] = { out_a.x, xbuf };
                rad_op_writes(b, op, wb, 2);
            }
            return op;
        };

        /* ---- attention block */
        B.op_n1_img = make_rms_mod(T_img, gated_n1, m.b_img_ao, img_mod_prev, img_mod_cur,
                                   m.b_mod_cu, m.b_img_h, B.a_img_hm, m.b_img_colmap);
        B.op_n1_txt = make_rms_mod(T_txt, gated_n1, m.b_txt_ao, txt_mod_prev, txt_mod_cur,
                                   m.b_txt_cu, m.b_txt, B.a_txt_hm, 0);
        if (!m.dit_norm_i8) {
            RAD_ARCH_TRY(B.q_img_n1.declare(b, g_img, B.a_img_hm, D));
            RAD_ARCH_TRY(B.q_txt_n1.declare(b, g_txt, B.a_txt_hm, D));
        }

        init_lp8_i8(B.img_qkv, g_img, m.dit_i8, m.dit_g8, acc_tok);
        RAD_ARCH_TRY(B.img_qkv.declare(b, nm, g_img, nm.f("%s.img_qkv", dn), 3 * qd, D, RAD_SHARD_ROW,
                                       grp_layer(grp),
                                       { nm.ckpt("%s.attn.to_q.weight", pre),
                                         nm.ckpt("%s.attn.to_k.weight", pre),
                                         nm.ckpt("%s.attn.to_v.weight", pre) },
                                       B.a_img_hm, B.t_img_qkv, T_img, { qd, qd, qd }));
        RAD_ARCH_TRY(map_concat(b, nm.f("%s.img_qkv.bias", dn),
                                { nm.ckpt("%s.attn.to_q.bias", pre),
                                  nm.ckpt("%s.attn.to_k.bias", pre),
                                  nm.ckpt("%s.attn.to_v.bias", pre) }));
        B.b_img_qkv = decl_w(b, nm.f("%s.img_qkv.bias", dn), RAD_BF16, { 3 * qd }, acc_tok,
                             RAD_SHARD_ROW, grp_layer(grp), 0, { qd, qd, qd });
        B.op_img_qkv_b = add_bias_op(b, T_img, 3 * qd, B.b_img_qkv, B.t_img_qkv);

        init_lp8_i8(B.txt_qkv, g_txt, m.dit_i8, m.dit_g8, acc_tok);
        RAD_ARCH_TRY(B.txt_qkv.declare(b, nm, g_txt, nm.f("%s.txt_qkv", dn), 3 * qd, D, RAD_SHARD_ROW,
                                       grp_layer(grp),
                                       { nm.ckpt("%s.attn.add_q_proj.weight", pre),
                                         nm.ckpt("%s.attn.add_k_proj.weight", pre),
                                         nm.ckpt("%s.attn.add_v_proj.weight", pre) },
                                       B.a_txt_hm, B.t_txt_qkv, T_txt, { qd, qd, qd }));
        RAD_ARCH_TRY(map_concat(b, nm.f("%s.txt_qkv.bias", dn),
                                { nm.ckpt("%s.attn.add_q_proj.bias", pre),
                                  nm.ckpt("%s.attn.add_k_proj.bias", pre),
                                  nm.ckpt("%s.attn.add_v_proj.bias", pre) }));
        B.b_txt_qkv = decl_w(b, nm.f("%s.txt_qkv.bias", dn), RAD_BF16, { 3 * qd }, acc_tok,
                             RAD_SHARD_ROW, grp_layer(grp), 0, { qd, qd, qd });
        B.op_txt_qkv_b = add_bias_op(b, T_txt, 3 * qd, B.b_txt_qkv, B.t_txt_qkv);

        B.w_nq  = wcopy(b, nm.f("%s.norm_q.weight", dn), nm.ckpt("%s.attn.norm_q.weight", pre),
                        RAD_BF16, { hd }, acc_tok, RAD_SHARD_NONE, grp);
        B.w_nk  = wcopy(b, nm.f("%s.norm_k.weight", dn), nm.ckpt("%s.attn.norm_k.weight", pre),
                        RAD_BF16, { hd }, acc_tok, RAD_SHARD_NONE, grp);
        B.w_anq = wcopy(b, nm.f("%s.norm_added_q.weight", dn),
                        nm.ckpt("%s.attn.norm_added_q.weight", pre),
                        RAD_BF16, { hd }, acc_tok, RAD_SHARD_NONE, grp);
        B.w_ank = wcopy(b, nm.f("%s.norm_added_k.weight", dn),
                        nm.ckpt("%s.attn.norm_added_k.weight", pre),
                        RAD_BF16, { hd }, acc_tok, RAD_SHARD_NONE, grp);

        B.op_qkr_img = rw(b, RAD_OP(b, "qk_norm_rope",
                                    RAD_PARAMS(RAD_RANGE("M", 1, T_img), RAD_INT("head_dim", hd),
                                               RAD_INT("n_head", g.n_head),
                                               RAD_INT("n_head_kv", g.n_head),
                                               RAD_F64("theta", g.theta), RAD_F64("eps", eps),
                                               RAD_F64("wadd", 0.0),
                                               RAD_STR("mode", "gptj_blocks"),
                                               RAD_INT("rotary_dim", hd),
                                               RAD_STR("sections", m.dit_sections.c_str())),
                                    RAD_WEIGHTS(B.w_nq, B.w_nk)),
                          { B.t_img_qkv, m.b_img_pos }, { B.t_img_qkv });
        B.op_qkr_txt = rw(b, RAD_OP(b, "qk_norm_rope",
                                    RAD_PARAMS(RAD_RANGE("M", 1, T_txt), RAD_INT("head_dim", hd),
                                               RAD_INT("n_head", g.n_head),
                                               RAD_INT("n_head_kv", g.n_head),
                                               RAD_F64("theta", g.theta), RAD_F64("eps", eps),
                                               RAD_F64("wadd", 0.0),
                                               RAD_STR("mode", "gptj_blocks"),
                                               RAD_INT("rotary_dim", hd),
                                               RAD_STR("sections", m.dit_sections.c_str())),
                                    RAD_WEIGHTS(B.w_anq, B.w_ank)),
                          { B.t_txt_qkv, m.b_txt_pos }, { B.t_txt_qkv });

        B.op_join_qkv = rw(b, RAD_OP(b, "gather_rows2",
                                     RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", 3 * qd),
                                                RAD_STR("dtype", "bf16")),
                                     RAD_NOWEIGHTS),
                           { B.t_img_qkv, B.t_txt_qkv, m.b_joint_from_streams },
                           { B.b_joint_qkv });
        B.op_attn = rw(b, RAD_OP(b, "attn_dense",
                                 RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("head_dim", hd),
                                            RAD_INT("gqa", 1), RAD_INT("causal", 0),
                                            RAD_STR("dtype", "bf16"),
                                            RAD_F64("scale", 1.0 / std::sqrt((double)hd))),
                                 RAD_NOWEIGHTS),
                       { B.b_joint_qkv }, { B.b_joint_attn });
        B.op_split_img_attn = rw(b, RAD_OP(b, "gather_rows",
                                           RAD_PARAMS(RAD_RANGE("M", 1, T_img), RAD_INT("n", qd),
                                                      RAD_STR("dtype", "bf16")),
                                           RAD_NOWEIGHTS),
                                 { B.b_joint_attn, m.b_img_from_joint }, { B.a_img_attn.x });
        B.op_split_txt_attn = rw(b, RAD_OP(b, "gather_rows",
                                           RAD_PARAMS(RAD_RANGE("M", 1, T_txt), RAD_INT("n", qd),
                                                      RAD_STR("dtype", "bf16")),
                                           RAD_NOWEIGHTS),
                                 { B.b_joint_attn, m.b_txt_from_joint }, { B.a_txt_attn.x });
        if (!B.op_join_qkv || !B.op_attn || !B.op_split_img_attn || !B.op_split_txt_attn)
            return RAD_E_INVAL;

        RAD_ARCH_TRY(B.q_img_attn.declare(b, g_img, B.a_img_attn, qd));
        RAD_ARCH_TRY(B.q_txt_attn.declare(b, g_txt, B.a_txt_attn, qd));

        init_lp8_i8(B.to_out, g_img, m.dit_i8, m.dit_g8, acc_tok);
        RAD_ARCH_TRY(B.to_out.declare(b, nm, g_img, nm.f("%s.to_out", dn), D, qd, RAD_SHARD_COL,
                                      grp_layer(grp), { nm.ckpt("%s.attn.to_out.0.weight", pre) },
                                      B.a_img_attn, m.b_img_ao, T_img));
        B.op_ar_img_o = all_reduce_op(b, g_img, m.b_img_ao, T_img, D);
        B.b_to_out    = wcopy(b, nm.f("%s.to_out.bias", dn), nm.ckpt("%s.attn.to_out.0.bias", pre),
                              RAD_BF16, { D }, acc_tok, RAD_SHARD_NONE, grp);
        B.op_to_out_b = add_bias_op(b, T_img, D, B.b_to_out, m.b_img_ao);

        init_lp8_i8(B.to_add_out, g_txt, m.dit_i8, m.dit_g8, acc_tok);
        RAD_ARCH_TRY(B.to_add_out.declare(b, nm, g_txt, nm.f("%s.to_add_out", dn), D, qd, RAD_SHARD_COL,
                                          grp_layer(grp), { nm.ckpt("%s.attn.to_add_out.weight", pre) },
                                          B.a_txt_attn, m.b_txt_ao, T_txt));
        B.op_ar_txt_o    = all_reduce_op(b, g_txt, m.b_txt_ao, T_txt, D);
        B.b_to_add_out   = wcopy(b, nm.f("%s.to_add_out.bias", dn),
                                 nm.ckpt("%s.attn.to_add_out.bias", pre),
                                 RAD_BF16, { D }, acc_tok, RAD_SHARD_NONE, grp);
        B.op_to_add_out_b = add_bias_op(b, T_txt, D, B.b_to_add_out, m.b_txt_ao);

        /* ---- MLP block */
        B.op_n2_img = make_rms_mod(T_img, true, m.b_img_ao, img_mod_cur, img_mod_cur,
                                   m.b_mod_cu, m.b_img_h, B.a_img_hm, m.b_img_colmap);
        B.op_n2_txt = make_rms_mod(T_txt, true, m.b_txt_ao, txt_mod_cur, txt_mod_cur,
                                   m.b_txt_cu, m.b_txt, B.a_txt_hm, 0);
        if (!m.dit_norm_i8) {
            RAD_ARCH_TRY(B.q_img_n2.declare(b, g_img, B.a_img_hm, D));
            RAD_ARCH_TRY(B.q_txt_n2.declare(b, g_txt, B.a_txt_hm, D));
        }

        init_lp8_i8(B.img_mlp_in, g_img, m.dit_i8, m.dit_g8, acc_tok);
        RAD_ARCH_TRY(B.img_mlp_in.declare(b, nm, g_img, nm.f("%s.img_mlp_in", dn), g.n_ff, D,
                                          RAD_SHARD_ROW, grp_layer(grp),
                                          { nm.ckpt("%s.img_mlp.net.0.proj.weight", pre) },
                                          B.a_img_hm, B.t_img_ff_in, T_img));
        B.b_img_ff_in    = wcopy(b, nm.f("%s.img_mlp_in.bias", dn),
                                 nm.ckpt("%s.img_mlp.net.0.proj.bias", pre),
                                 RAD_BF16, { g.n_ff }, acc_tok, RAD_SHARD_ROW, grp);
        B.op_img_ff_in_b = add_bias_op(b, T_img, g.n_ff, B.b_img_ff_in, B.t_img_ff_in);
        B.op_img_ff_act  = unary_op(b, "gelu_tanh", T_img, g.n_ff, B.t_img_ff_in, B.a_img_ffn.x);
        RAD_ARCH_TRY(B.q_img_ff.declare(b, g_img, B.a_img_ffn, g.n_ff));
        init_lp8_i8(B.img_mlp_out, g_img, m.dit_i8, m.dit_g8, acc_tok);
        RAD_ARCH_TRY(B.img_mlp_out.declare(b, nm, g_img, nm.f("%s.img_mlp_out", dn), D, g.n_ff,
                                           RAD_SHARD_COL, grp_layer(grp),
                                           { nm.ckpt("%s.img_mlp.net.2.weight", pre) },
                                           B.a_img_ffn, m.b_img_ao, T_img));
        B.op_ar_img_ff   = all_reduce_op(b, g_img, m.b_img_ao, T_img, D);
        B.b_img_ff_out   = wcopy(b, nm.f("%s.img_mlp_out.bias", dn),
                                 nm.ckpt("%s.img_mlp.net.2.bias", pre),
                                 RAD_BF16, { D }, acc_tok, RAD_SHARD_NONE, grp);
        B.op_img_ff_out_b = add_bias_op(b, T_img, D, B.b_img_ff_out, m.b_img_ao);

        init_lp8_i8(B.txt_mlp_in, g_txt, m.dit_i8, m.dit_g8, acc_tok);
        RAD_ARCH_TRY(B.txt_mlp_in.declare(b, nm, g_txt, nm.f("%s.txt_mlp_in", dn), g.n_ff, D,
                                          RAD_SHARD_ROW, grp_layer(grp),
                                          { nm.ckpt("%s.txt_mlp.net.0.proj.weight", pre) },
                                          B.a_txt_hm, B.t_txt_ff_in, T_txt));
        B.b_txt_ff_in    = wcopy(b, nm.f("%s.txt_mlp_in.bias", dn),
                                 nm.ckpt("%s.txt_mlp.net.0.proj.bias", pre),
                                 RAD_BF16, { g.n_ff }, acc_tok, RAD_SHARD_ROW, grp);
        B.op_txt_ff_in_b = add_bias_op(b, T_txt, g.n_ff, B.b_txt_ff_in, B.t_txt_ff_in);
        B.op_txt_ff_act  = unary_op(b, "gelu_tanh", T_txt, g.n_ff, B.t_txt_ff_in, B.a_txt_ffn.x);
        RAD_ARCH_TRY(B.q_txt_ff.declare(b, g_txt, B.a_txt_ffn, g.n_ff));
        init_lp8_i8(B.txt_mlp_out, g_txt, m.dit_i8, m.dit_g8, acc_tok);
        RAD_ARCH_TRY(B.txt_mlp_out.declare(b, nm, g_txt, nm.f("%s.txt_mlp_out", dn), D, g.n_ff,
                                           RAD_SHARD_COL, grp_layer(grp),
                                           { nm.ckpt("%s.txt_mlp.net.2.weight", pre) },
                                           B.a_txt_ffn, m.b_txt_ao, T_txt));
        B.op_ar_txt_ff   = all_reduce_op(b, g_txt, m.b_txt_ao, T_txt, D);
        B.b_txt_ff_out   = wcopy(b, nm.f("%s.txt_mlp_out.bias", dn),
                                 nm.ckpt("%s.txt_mlp.net.2.bias", pre),
                                 RAD_BF16, { D }, acc_tok, RAD_SHARD_NONE, grp);
        B.op_txt_ff_out_b = add_bias_op(b, T_txt, D, B.b_txt_ff_out, m.b_txt_ao);

        if (!B.b_img_mod || !B.op_img_mod_b || !B.b_txt_mod || !B.op_txt_mod_b ||
            !B.op_n1_img || !B.op_n1_txt || !B.b_img_qkv || !B.op_img_qkv_b ||
            !B.b_txt_qkv || !B.op_txt_qkv_b || !B.w_nq || !B.w_nk || !B.w_anq || !B.w_ank ||
            !B.op_qkr_img || !B.op_qkr_txt || !B.b_to_out || !B.op_to_out_b ||
            !B.b_to_add_out || !B.op_to_add_out_b || !B.op_n2_img || !B.op_n2_txt ||
            !B.b_img_ff_in || !B.op_img_ff_in_b || !B.op_img_ff_act ||
            !B.b_img_ff_out || !B.op_img_ff_out_b ||
            !B.b_txt_ff_in || !B.op_txt_ff_in_b || !B.op_txt_ff_act ||
            !B.b_txt_ff_out || !B.op_txt_ff_out_b)
            return RAD_E_INVAL;

        if (m.calib_dit.records(l)) {
            Geom gc = g;
            gc.max_tok = std::max(T, MS);
            const std::string stem = dn;
            if (!m.dit_i8) {
                B.cs_img_in     = (int)m.calib_dit.sites.size();
                RAD_ARCH_TRY(m.calib_dit.site(b, gc, l, stem + ".img_in", stem + ".img_qkv.weight",
                                              B.a_img_hm.x, D, D));
                B.cs_txt_in     = (int)m.calib_dit.sites.size();
                RAD_ARCH_TRY(m.calib_dit.site(b, gc, l, stem + ".txt_in", stem + ".txt_qkv.weight",
                                              B.a_txt_hm.x, D, D));
                B.cs_to_out     = (int)m.calib_dit.sites.size();
                RAD_ARCH_TRY(m.calib_dit.site(b, gc, l, stem + ".to_out", stem + ".to_out.weight",
                                              B.a_img_attn.x, qd, qd * g.world));
                B.cs_to_add_out = (int)m.calib_dit.sites.size();
                RAD_ARCH_TRY(m.calib_dit.site(b, gc, l, stem + ".to_add_out",
                                              stem + ".to_add_out.weight",
                                              B.a_txt_attn.x, qd, qd * g.world));
                B.cs_img_mlp_in = (int)m.calib_dit.sites.size();
                RAD_ARCH_TRY(m.calib_dit.site(b, gc, l, stem + ".img_mlp_in",
                                              stem + ".img_mlp_in.weight", B.a_img_hm.x, D, D));
                B.cs_img_mlp_out = (int)m.calib_dit.sites.size();
                RAD_ARCH_TRY(m.calib_dit.site(b, gc, l, stem + ".img_mlp_out",
                                              stem + ".img_mlp_out.weight",
                                              B.a_img_ffn.x, g.n_ff, g.n_ff * g.world));
                B.cs_txt_mlp_in = (int)m.calib_dit.sites.size();
                RAD_ARCH_TRY(m.calib_dit.site(b, gc, l, stem + ".txt_mlp_in",
                                              stem + ".txt_mlp_in.weight", B.a_txt_hm.x, D, D));
                B.cs_txt_mlp_out = (int)m.calib_dit.sites.size();
                RAD_ARCH_TRY(m.calib_dit.site(b, gc, l, stem + ".txt_mlp_out",
                                              stem + ".txt_mlp_out.weight",
                                              B.a_txt_ffn.x, g.n_ff, g.n_ff * g.world));
            } else if (g.world == 1) {
                const uint32_t dom = (uint32_t)m.dit_g8;
                B.cs_img_in     = (int)m.calib_dit.sites.size();
                RAD_ARCH_TRY(m.calib_dit.site_i8(b, gc, l, stem + ".img_in",
                                                 stem + ".img_qkv.weight",
                                                 B.a_img_hm.cq(), B.a_img_hm.cs(), D, dom));
                B.cs_txt_in     = (int)m.calib_dit.sites.size();
                RAD_ARCH_TRY(m.calib_dit.site_i8(b, gc, l, stem + ".txt_in",
                                                 stem + ".txt_qkv.weight",
                                                 B.a_txt_hm.cq(), B.a_txt_hm.cs(), D, dom));
                B.cs_to_out     = (int)m.calib_dit.sites.size();
                RAD_ARCH_TRY(m.calib_dit.site_i8(b, gc, l, stem + ".to_out",
                                                 stem + ".to_out.weight",
                                                 B.a_img_attn.cq(), B.a_img_attn.cs(), qd, dom));
                B.cs_to_add_out = (int)m.calib_dit.sites.size();
                RAD_ARCH_TRY(m.calib_dit.site_i8(b, gc, l, stem + ".to_add_out",
                                                 stem + ".to_add_out.weight",
                                                 B.a_txt_attn.cq(), B.a_txt_attn.cs(), qd, dom));
                B.cs_img_mlp_in = (int)m.calib_dit.sites.size();
                RAD_ARCH_TRY(m.calib_dit.site_i8(b, gc, l, stem + ".img_mlp_in",
                                                 stem + ".img_mlp_in.weight",
                                                 B.a_img_hm.cq(), B.a_img_hm.cs(), D, dom));
                B.cs_img_mlp_out = (int)m.calib_dit.sites.size();
                RAD_ARCH_TRY(m.calib_dit.site_i8(b, gc, l, stem + ".img_mlp_out",
                                                 stem + ".img_mlp_out.weight",
                                                 B.a_img_ffn.cq(), B.a_img_ffn.cs(), g.n_ff, dom));
                B.cs_txt_mlp_in = (int)m.calib_dit.sites.size();
                RAD_ARCH_TRY(m.calib_dit.site_i8(b, gc, l, stem + ".txt_mlp_in",
                                                 stem + ".txt_mlp_in.weight",
                                                 B.a_txt_hm.cq(), B.a_txt_hm.cs(), D, dom));
                B.cs_txt_mlp_out = (int)m.calib_dit.sites.size();
                RAD_ARCH_TRY(m.calib_dit.site_i8(b, gc, l, stem + ".txt_mlp_out",
                                                 stem + ".txt_mlp_out.weight",
                                                 B.a_txt_ffn.cq(), B.a_txt_ffn.cs(), g.n_ff, dom));
            }
        }
    }

    /* ---- target image gather, final gate_add, norm_out, proj_out, flow_euler (renorm=1) */
    m.b_hi    = decl_b(b, nm.f("dit.hi"), RAD_BF16, { T_tgt, D });
    m.b_hi_ao = decl_b(b, nm.f("dit.hi_ao"), RAD_BF16, { T_tgt, D });
    m.b_fz    = decl_b(b, nm.f("dit.fz"), RAD_BF16, { T_tgt, D });
    const char* dit_v_name = nm.f("dit.v");
    m.b_v     = decl_b(b, dit_v_name, RAD_BF16, { T_tgt, C },
                       probe_buf_wants(dit_v_name) ? RAD_BUF_PERSIST : RAD_BUF_TRANSIENT);
    if (!m.b_hi || !m.b_hi_ao || !m.b_fz || !m.b_v) return RAD_E_INVAL;

    m.op_gtgt_h = rw(b, RAD_OP(b, "gather_rows",
                               RAD_PARAMS(RAD_RANGE("M", 1, T_tgt), RAD_INT("n", D),
                                          RAD_STR("dtype", "bf16")),
                               RAD_NOWEIGHTS),
                     { m.b_img_h, m.b_tgt_from_imgh }, { m.b_hi });
    m.op_gtgt_ao = rw(b, RAD_OP(b, "gather_rows",
                                RAD_PARAMS(RAD_RANGE("M", 1, T_tgt), RAD_INT("n", D),
                                           RAD_STR("dtype", "bf16")),
                                RAD_NOWEIGHTS),
                      { m.b_img_ao, m.b_tgt_from_imgh }, { m.b_hi_ao });
    m.op_fgate = rw(b, RAD_OP(b, "gate_add",
                              RAD_PARAMS(RAD_RANGE("M", 1, T_tgt), RAD_INT("n", D),
                                         RAD_STR("act", "none"), RAD_STR("dtype", "bf16")),
                              RAD_NOWEIGHTS),
                    { m.b_hi_ao, m.b_img_mod[(L - 1) & 1], m.b_hi }, { m.b_hi });
    m.op_nout = rw(b, RAD_OP(b, "rms_mod",
                             RAD_PARAMS(RAD_RANGE("M", 1, T_tgt), RAD_INT("n", D),
                                        RAD_F64("eps", eps), RAD_INT("gated", 0),
                                        RAD_STR("dtype", "bf16"), RAD_STR("norm", "layer")),
                             RAD_NOWEIGHTS),
                   { m.b_fmod, m.b_hi }, { m.b_fz, m.b_hi });
    m.op_pout = dense_bias(b, nm, "dit.proj_out", "transformer.proj_out", C, D, T_tgt,
                           m.b_fz, m.b_v, &m.w_pout, &m.b_pout, acc_tok, gx);
    m.op_euler = rw(b, RAD_OP(b, "flow_euler",
                              RAD_PARAMS(RAD_RANGE("M", 1, T_tgt), RAD_INT("n", C),
                                         RAD_INT("stride", m.max_image_tokens),
                                         RAD_STR("dtype", "bf16"),
                                         RAD_INT("renorm", 1)),
                              RAD_NOWEIGHTS),
                    { m.b_v, m.b_state }, { m.b_state, m.b_prev });

    return m.op_gtgt_h && m.op_gtgt_ao && m.op_fgate && m.op_nout && m.op_pout && m.op_euler
               ? RAD_OK : RAD_E_INVAL;
}

/* ================================================================== declare: Wan 2.1 VAE decoder */
static int declare_decoder(RadBuilder* b, const RadModelMeta* meta, Model& m) {
    Vae& v = m.dec;
    Names& nm = m.nm;
    v.nm = &nm;
    v.b = b;
    v.scope = "vdec";
    v.down = false;
    v.first_group = kGrpVaeDec;
    v.base_px = (int64_t)m.max_image_tokens * 4;
    v.form = VAE_CONV_CAUSAL;
    const int64_t base = rad_meta_geti(meta, "vae.base_dim", 96);
    const int64_t zd   = rad_meta_geti(meta, "vae.z_dim", 16);
    const int64_t nres = rad_meta_geti(meta, "vae.num_res_blocks", 2);
    std::vector<double> mult = meta_list(meta, "vae.dim_mult");
    if (mult.empty()) mult = { 1, 2, 4, 4 };
    const std::vector<double> mean = meta_list(meta, "vae.latents_mean");
    const std::vector<double> sd   = meta_list(meta, "vae.latents_std");
    if ((int64_t)mean.size() != zd || (int64_t)sd.size() != zd || mult.size() != 4 ||
        4 * zd != m.C) {
        std::fprintf(stderr, "radiance: qwenimageeditplus: decoder requires Wan 2.1 16ch VAE\n");
        return RAD_E_INVAL;
    }

    for (int64_t k = 0; k < 4 * zd; ++k) {
        char t[64];
        std::snprintf(t, sizeof t, "%s%.9g", k ? " " : "", 1.0 / sd[(size_t)(k / 4)]);
        m.dec_inv_std += t;
        std::snprintf(t, sizeof t, "%s%.9g", k ? " " : "", mean[(size_t)(k / 4)]);
        m.dec_mean += t;
        m.dec_ones  += k ? " 1" : "1";
        m.dec_zeros += k ? " 0" : "0";
    }
    const int64_t NT = m.max_image_tokens;
    m.b_dl    = decl_b(b, nm.f("vdec.lat"), RAD_BF16, { NT, 4 * zd });
    m.b_dl2   = decl_b(b, nm.f("vdec.lat2"), RAD_BF16, { NT, 4 * zd });
    m.b_decin = decl_b(b, nm.f("vdec.in"), RAD_BF16, { 4 * NT, zd });
    m.b_cu4   = decl_b(b, nm.f("vdec.cu"), RAD_I32, { 2 });
    m.op_dinv = rw(b, RAD_OP(b, "chan_affine",
                             RAD_PARAMS(RAD_RANGE("M", 1, NT), RAD_INT("n", 4 * zd),
                                        RAD_STR("mul", m.dec_inv_std.c_str()),
                                        RAD_STR("add", m.dec_zeros.c_str()),
                                        RAD_STR("mode", "inv"), RAD_STR("dtype", "bf16")),
                             RAD_NOWEIGHTS),
                   { m.b_state, m.b_prev }, { m.b_dl });
    m.op_dadd = rw(b, RAD_OP(b, "chan_affine",
                             RAD_PARAMS(RAD_RANGE("M", 1, NT), RAD_INT("n", 4 * zd),
                                        RAD_STR("mul", m.dec_ones.c_str()),
                                        RAD_STR("add", m.dec_mean.c_str()),
                                        RAD_STR("mode", "fma"), RAD_STR("dtype", "bf16")),
                             RAD_NOWEIGHTS),
                   { m.b_dl }, { m.b_dl2 });
    m.op_dzero = rw(b, RAD_OP(b, "fill",
                              RAD_PARAMS(RAD_RANGE("M", 1, 4 * NT), RAD_INT("n", zd),
                                         RAD_STR("dtype", "bf16"), RAD_F64("value", 0.0)),
                              RAD_NOWEIGHTS),
                    {}, { m.b_decin });
    m.op_unpack = rw(b, RAD_OP(b, "d2s_add",
                               RAD_PARAMS(RAD_RANGE("M", 1, 4 * NT), RAD_INT("cin", 4 * zd),
                                          RAD_INT("cout", zd), RAD_INT("ft", 1),
                                          RAD_STR("dtype", "bf16")),
                               RAD_NOWEIGHTS),
                     { m.b_dl2, m.b_decin }, { m.b_decin });
    m.op_cu4 = rw(b, RAD_OP(b, "cu_repeat",
                            RAD_PARAMS(RAD_RANGE("M", 1, 2), RAD_INT("mult", 4)),
                            RAD_NOWEIGHTS),
                  {}, { m.b_cu4 });
    if (!m.op_dinv || !m.op_dadd || !m.op_dzero || !m.op_unpack || !m.op_cu4) return RAD_E_INVAL;

    std::vector<int64_t> dims{ base * (int64_t)mult.back() };
    for (int i = 3; i >= 0; --i) dims.push_back(base * (int64_t)mult[(size_t)i]);
    VImg x{ m.b_decin, zd, 0 };
    x = v.conv(x, zd, 1, 1, 1, "same", "vae.post_quant_conv");
    x = v.conv(x, dims[0], 3, 1, 1, "same", "vae.decoder.conv_in");
    x = v.resblock(x, dims[0], "vae.decoder.mid_block.resnets.0");
    v.form = VAE_CONV_2D;
    x = v.attention(x, "vae.decoder.mid_block.attentions.0");
    v.form = VAE_CONV_CAUSAL;
    x = v.resblock(x, dims[0], "vae.decoder.mid_block.resnets.1");
    v.band_from = (int)v.ops.size();
    v.whole.push_back(m.b_decin);
    for (const VOp& o : v.ops) v.whole.push_back(o.y.buf);
    for (int i = 0; i < 4; ++i) {
        for (int r = 0; r < nres + 1; ++r)
            x = v.resblock(x, dims[(size_t)i + 1],
                           nm.ckpt("vae.decoder.up_blocks.%d.resnets.%d", i, r));
        if (i != 3) {
            v.form = VAE_CONV_2D;
            x = v.conv(x, dims[(size_t)i + 1] / 2, 3, 1, 2, "same",
                       nm.ckpt("vae.decoder.up_blocks.%d.upsamplers.0.resample.1", i));
            v.form = VAE_CONV_CAUSAL;
        }
    }
    x = v.norm(x, true, "vae.decoder.norm_out", 4);
    m.dec_out = v.conv(x, 3, 3, 1, 1, "same", "vae.decoder.conv_out");
    if (!m.dec_out.buf) return RAD_E_INVAL;
    RAD_ARCH_TRY(v.attn_reads(m.b_cu4));

    const int64_t px = (int64_t)m.max_image_tokens * 256;
    m.b_img = decl_b(b, nm.f("image_out"), RAD_U8, { px * 3 }, RAD_BUF_PERSIST);
    m.op_rgb = rw(b, RAD_OP(b, "to_rgba8",
                            RAD_PARAMS(RAD_RANGE("M", 1, px), RAD_INT("n", 3),
                                       RAD_STR("dtype", "bf16")),
                            RAD_NOWEIGHTS),
                  { m.dec_out.buf }, { m.b_img });
    if (!m.op_rgb) return RAD_E_INVAL;
    v.halo = v.band_halo();
    if (v.halo <= 0) {
        std::fprintf(stderr, "radiance: qwenimageeditplus: decoder tail is not row-local\n");
        return RAD_E_INVAL;
    }
    const int world = m.gt.world;
    if (world > 1) {
        const int64_t H0 = 4 * (int64_t)m.max_image_tokens;
        const int64_t bpx = (H0 / world + H0 / (2 * v.halo) + 1) * 64;
        m.b_rgbf = decl_b(b, nm.f("vdec.bands"), RAD_BF16, { world * bpx, 3 });
        m.op_bands = rw(b, RAD_OP(b, "all_gather",
                                  RAD_PARAMS(RAD_INT("world_size", world),
                                             RAD_RANGE("numel", 1, bpx * 3),
                                             RAD_STR("dtype", "bf16")),
                                  RAD_NOWEIGHTS),
                        { m.dec_out.buf }, { m.b_rgbf });
        m.op_rgb_bands = rw(b, RAD_OP(b, "to_rgba8",
                                      RAD_PARAMS(RAD_RANGE("M", 1, px), RAD_INT("n", 3),
                                                 RAD_STR("dtype", "bf16")),
                                      RAD_NOWEIGHTS),
                            { m.b_rgbf }, { m.b_img });
        if (!m.op_bands || !m.op_rgb_bands) return RAD_E_INVAL;
    }
    return RAD_OK;
}

/* ================================================================== declare */
static int declare(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx) {
    if (!b || !meta || !ctx || ctx->max_seqs <= 0) return RAD_E_INVAL;
    if (ctx->rank < 0 || ctx->rank >= MAX_RANKS || rad_build_slot(ctx) >= MAX_SLOTS)
        return RAD_E_INVAL;

    Model& m = g_model[rad_build_slot(ctx)];
    m = Model{};
    m.nm = Names(ctx->scope);
    m.lanes = std::clamp<int64_t>(ctx->max_seqs, 1, kMaxLanes);
    m.max_image_tokens = image_tokens(ctx->gen_max_pixels);
    m.max_refs = reference_count(ctx->gen_max_refs);
    m.ref_tokens_cap = ref_tokens_max();
    m.cond_rows = cond_text_rows(m.max_refs);
    m.te_rows = m.cond_rows + kTemplateRows;
    m.store_rows = m.cond_rows + m.max_refs * m.ref_tokens_cap;

    RAD_ARCH_TRY(geom_from(m.gt, meta, ctx, "bf16", RAD_BF16));
    if (m.gt.n_head_kv <= 0 || (m.gt.n_head % m.gt.n_head_kv) != 0 || m.gt.head_dim != 128) {
        std::fprintf(stderr, "radiance: qwenimageeditplus: expected Qwen2.5-VL-7B LM (28/4 heads, hd 128), "
                             "got %lld/%lld hd %lld\n",
                     (long long)m.gt.n_head_all, (long long)m.gt.n_head_kv_all, (long long)m.gt.head_dim);
        return RAD_E_UNSUPPORTED;
    }

    Names& nm = m.nm;
    Geom& gd = m.gd;
    gd = m.gt;
    gd.n_layer       = rad_meta_geti(meta, "transformer.num_layers", 60);
    gd.head_dim      = rad_meta_geti(meta, "transformer.attention_head_dim", 128);
    gd.n_head_all    = rad_meta_geti(meta, "transformer.num_attention_heads", 24);
    gd.n_head_kv_all = gd.n_head_all;
    gd.n_embd        = gd.head_dim * gd.n_head_all;
    gd.n_ff_all      = rad_meta_geti(meta, "transformer.intermediate_size", 4 * gd.n_embd);
    gd.eps           = (float)rad_meta_getf(meta, "transformer.norm_eps", 1e-6);
    gd.theta         = (float)rad_meta_getf(meta, "transformer.rope_theta", 10000.0);
    RAD_ARCH_TRY(divide_or_fail(gd.n_head_all, gd.world, "transformer.num_attention_heads", &gd.n_head));
    gd.n_head_kv = gd.n_head;
    RAD_ARCH_TRY(divide_or_fail(gd.n_ff_all, gd.world, "transformer.intermediate_size", &gd.n_ff));
    gd.kv_off = 0;
    m.C = rad_meta_geti(meta, "transformer.in_channels", 64);
    if (gd.n_layer <= 0 || gd.n_embd <= 0 || m.C != 64) return RAD_E_UNSUPPORTED;

    /* Probe LM & DiT trunk encodings independently */
    {
        RAD_ARCH_TRY(m.te_qkv0.probe(b, nm, m.gt, "te.blk.0.attn_qkv",
                                     { "model.layers.0.self_attn.q_proj.weight",
                                       "model.layers.0.self_attn.k_proj.weight",
                                       "model.layers.0.self_attn.v_proj.weight" }));
        RadEncoding e{};
        const bool known = weight_enc(b, nm.f("te.blk.0.attn_qkv.weight"), &e);
        m.gt.w_bf16 = known && rad_enc_is(&e, "plain");
        m.te_i8 = known && (linear_is_w8h(e) || linear_is_wnh(e));
        if (m.te_i8) m.te_g8 = linear_w8h_group(e);
    }
    {
        RAD_ARCH_TRY(m.dit_qkv0.probe(b, nm, gd, "dit.blk.0.img_qkv",
                                      { "transformer.transformer_blocks.0.attn.to_q.weight",
                                        "transformer.transformer_blocks.0.attn.to_k.weight",
                                        "transformer.transformer_blocks.0.attn.to_v.weight" }));
        RadEncoding e{};
        const bool known = weight_enc(b, nm.f("dit.blk.0.img_qkv.weight"), &e);
        gd.w_bf16 = known && rad_enc_is(&e, "plain");
        m.dit_i8 = known && (linear_is_w8h(e) || linear_is_wnh(e));
        if (m.dit_i8) m.dit_g8 = linear_w8h_group(e);
    }

    if (ctx->max_enc_patches > 0) {
        RAD_ARCH_TRY(m.vision.declare(b, meta, ctx, nm, false, "visual"));
    }

    const int64_t lane_rows = m.lanes * m.max_image_tokens;
    m.b_state = decl_b(b, nm.f("lat_state"), RAD_BF16, { lane_rows, m.C }, RAD_BUF_PERSIST);
    m.b_prev  = decl_b(b, nm.f("lat_preview"), RAD_BF16, { lane_rows, m.C }, RAD_BUF_PERSIST);
    m.b_store = decl_b(b, nm.f("cond_store"), RAD_BF16,
                       { 2 * m.lanes * m.store_rows, gd.n_embd }, RAD_BUF_PERSIST);
    if (!m.b_state || !m.b_prev || !m.b_store) return RAD_E_INVAL;

    RAD_ARCH_TRY(declare_lora_names(b));
    {
        const bool do_calib_te = ctx->calib_dir && *ctx->calib_dir &&
                                 (!ctx->calib_layer_hi || ctx->calib_layer_lo < m.gt.n_layer);
        const bool do_calib_dit = ctx->calib_dir && *ctx->calib_dir &&
                                  (!ctx->calib_layer_hi || ctx->calib_layer_lo < gd.n_layer);
        if (do_calib_te && do_calib_dit) {
            if (!rad_op_declared(b, "gram_accum")) {
                std::fprintf(stderr, "radiance: qwenimageeditplus: --calib-dir requires gram_accum\n");
                return RAD_E_UNSUPPORTED;
            }
            const int64_t te_kmax  = std::max({ m.gt.n_embd, m.gt.q_dim() * m.gt.world, m.gt.n_ff * m.gt.world });
            const int64_t dit_kmax = std::max({ gd.n_embd, gd.q_dim() * gd.world, gd.n_ff * gd.world });
            const int64_t kmax = std::max(te_kmax, dit_kmax);
            m.b_calib_scratch = decl_b(b, nm.f("calib.scratch"), RAD_F32, { kmax, kmax }, RAD_BUF_PERSIST);
            if (!m.b_calib_scratch) return RAD_E_INVAL;
        }
    }
    RAD_ARCH_TRY(declare_te(b, meta, m, ctx));
    RAD_ARCH_TRY(declare_dit(b, meta, m, ctx));
    RAD_ARCH_TRY(declare_reference_encoder(b, meta, m));
    RAD_ARCH_TRY(declare_decoder(b, meta, m));

    if (!ctx->shape_probe) {
        static thread_local std::string tmpl, edit;
        tmpl = std::string(kDropPrefix) + "{prompt}<|im_end|>\n<|im_start|>assistant\n";
        edit = std::string(kDropPrefixEdit) + "{images}{prompt}<|im_end|>\n<|im_start|>assistant\n";

        RadGeneratorDecl d{};
        d.name = "qwen-image-edit-plus";
        d.layout = RAD_GEN_LAYOUT_JOINT_STEP;
        d.tmpl_text = tmpl.c_str();
        d.tmpl_edit = edit.c_str();
        d.tmpl_image = "Picture {n}: {image}";
        d.tmpl_image_sep = "";
        d.drop_prefix = kDropPrefix;
        d.drop_prefix_edit = kDropPrefixEdit;
        d.latent_channels = m.C;
        d.latent_scale = 16;
        d.size_multiple = 32;
        d.pixel_channels = 3;
        d.slot_rows = 1;
        d.max_tokens = m.max_image_tokens;
        d.max_refs = m.max_refs;
        d.ref_area = kRefArea;
        d.vit_ref_area = kVitRefArea;
        d.default_width = 1024;
        d.default_height = 1024;
        d.default_steps = rad_meta_geti(meta, "pipeline.default_steps", 40);
        d.n_sigmas = 0;
        d.sigmas = nullptr;
        d.shift = rad_meta_getf(meta, "scheduler.shift", 1.0);
        d.dyn_shift = (int32_t)rad_meta_geti(meta, "scheduler.use_dynamic_shifting", 1);
        d.shift_exp = std::strcmp(rad_meta_gets(meta, "scheduler.time_shift_type", "exponential"),
                                  "exponential") == 0;
        d.base_shift = rad_meta_getf(meta, "scheduler.base_shift", 0.5);
        d.max_shift  = rad_meta_getf(meta, "scheduler.max_shift", 0.9);
        d.base_seq   = rad_meta_geti(meta, "scheduler.base_image_seq_len", 256);
        d.max_seq    = rad_meta_geti(meta, "scheduler.max_image_seq_len", 8192);
        d.shift_terminal = rad_meta_getf(meta, "scheduler.shift_terminal", 0.0);
        d.cfg_original = 0;
        d.default_cfg = rad_meta_getf(meta, "pipeline.default_cfg", 4.0);
        d.default_negative = " ";
        d.max_lanes = m.lanes;
        d.image_out = m.b_img;
        d.cond_rows = m.store_rows;
        d.rope_hw_scale = 1.0;
        d.rope_text_l = 0;
        RAD_ARCH_TRY(rad_declare_generator(b, &d));
    }
    rad_note(b, "rank %d/%d: Qwen-Image-Edit-2511 -- Qwen2.5-VL-7B (%lldL %s) + 60L Dual-Stream MMDiT (%s)",
             ctx->rank, m.gt.world, (long long)m.gt.n_layer,
             m.te_i8 ? "i8" : (m.gt.w_bf16 ? "bf16" : "fp8"),
             m.dit_i8 ? "i8" : (m.gd.w_bf16 ? "bf16" : "fp8"));
    return RAD_OK;
}

/* ================================================================== step: COND */
static void step_te(RadCtx* c, const RadBatch* batch, Model& m) {
    const int64_t T = batch->n_tok;
    const Geom& g = m.gt;
    const int64_t D = g.n_embd, q_dim = g.q_dim(), kv_dim = g.kv_dim();
    const bool run_vit = m.vision.active && batch->enc_n_patch > 0;
    if (run_vit) m.vision.step(c, batch);
    RAD_ISSUE_N(c, m.op_embed, T, praw(batch->token_ids, RAD_I32, T), RAD_W(m.w_tok),
                brows(m.b_tx, T));
    if (run_vit) {
        const int64_t nmm = batch->n_mm_rows;
        RAD_ISSUE_N(c, m.op_mm, nmm, brows(m.vision.b_out, nmm),
                    praw(batch->mm_rows, RAD_I32, nmm), brows(m.b_tx, T));
    }
    const RadOperand cu = praw(batch->cu_seqlens, RAD_I32, batch->n_seq + 1);
    const RadOperand pos = batch->rope_pos ? praw2(batch->rope_pos, RAD_I32, 3, T)
                                           : praw(batch->positions, RAD_I32, T);

    for (size_t i = 0; i < m.te.size(); ++i) {
        const TeLayer& L = m.te[i];
        RAD_ISSUE_N(c, L.op_n1, T, brows(m.b_tx, T), RAD_W(L.w_n1), brows(m.a_th.x, T));
        L.q_h.step(c, T);
        if (L.cs_in >= 0) m.calib_te.tap(c, (size_t)L.cs_in, T);
        L.qkv.step(c, m.a_th, m.b_tkv, T);
        RAD_ISSUE_N(c, L.op_qkv_b, T, brows(m.b_tkv, T), RAD_W(L.b_qkv), brows(m.b_tkv, T));
        RAD_ISSUE_N(c, L.op_rope, T, brows(m.b_tkv, T), pos);
        RAD_ISSUE_N(c, L.op_attn, T,
                    bcol(m.b_tkv, 0, q_dim, T),
                    bcol(m.b_tkv, q_dim, kv_dim, T),
                    bcol(m.b_tkv, q_dim + kv_dim, kv_dim, T),
                    cu, brows(m.a_tattn.x, T));
        L.q_attn.step(c, T);
        if (L.cs_o >= 0) m.calib_te.tap(c, (size_t)L.cs_o, T);
        L.o.step(c, m.a_tattn, m.b_th2, T);
        if (L.op_ar1) RAD_ISSUE_N(c, L.op_ar1, T * D, brows(m.b_th2, T), RAD_NONE);
        RAD_ISSUE_N(c, L.op_add1, T, brows(m.b_tx, T), brows(m.b_th2, T), brows(m.b_tx, T));

        RAD_ISSUE_N(c, L.op_n2, T, brows(m.b_tx, T), RAD_W(L.w_n2), brows(m.a_th.x, T));
        L.q_h.step(c, T);
        if (L.cs_mlp >= 0) m.calib_te.tap(c, (size_t)L.cs_mlp, T);
        L.gate_up.step(c, m.a_th, m.b_tgu, T);
        L.gq.step(c, m.b_tgu, T);
        if (L.cs_down >= 0) m.calib_te.tap(c, (size_t)L.cs_down, T);
        L.down.step(c, m.a_tffn, m.b_th2, T);
        if (L.op_ar2) RAD_ISSUE_N(c, L.op_ar2, T * D, brows(m.b_th2, T), RAD_NONE);
        RAD_ISSUE_N(c, L.op_add2, T, brows(m.b_tx, T), brows(m.b_th2, T), brows(m.b_tx, T));
    }
    m.calib_te.after_step(c, T);
    RAD_ISSUE_N(c, m.op_te_norm, T, brows(m.b_tx, T), RAD_W(m.w_te_norm), brows(m.b_te_final, T));
}

static void step_cond(RadCtx* c, const RadBatch* batch, Model& m) {
    const RadGenBatch* G = batch->gen_b;
    const int64_t P = G->n_px ? G->seg_h[1] : G->rows;
    const int64_t drop = batch->n_tok - P;
    if (P <= 0 || P > m.cond_rows || drop < 0 || batch->n_tok > m.te_rows) {
        rad_step_fail(c, "qwenimageeditplus: conditioning tokens exceed buffer capacity");
        return;
    }

    step_te(c, batch, m);

    const int64_t D_te = m.gt.n_embd, Dd = m.gd.n_embd;
    RAD_ISSUE_N(c, m.op_txtnorm, P, brow_slice(m.b_te_final, drop, P, D_te),
                RAD_W(m.w_txtnorm), brows(m.b_txtn, P));
    RAD_ISSUE_N(c, m.op_txtin, P, brows(m.b_txtn, P), RAD_W(m.w_txtin), RAD_W(m.b_txtin),
                RAD_NONE, brows(m.b_txt_proj, P));

    const int64_t base = (int64_t)G->branch * m.store_rows;
    const int64_t store_total = 2 * m.lanes * m.store_rows;
    const RadOperand lanes = praw(G->lane, RAD_I32, G->n_lane);
    RAD_ISSUE_N(c, m.op_store_t, P, brows(m.b_txt_proj, P), lanes,
                brow_slice(m.b_store, base, store_total - base, Dd));

    CondMeta cm{};
    cm.txt_len = P;
    int64_t row = P;
    for (int64_t i = 0; i < G->n_px; ++i) {
        const int64_t h = G->px_h[3 * i + 1], w = G->px_h[3 * i + 2];
        const int64_t H = h / 8, W = w / 8, Z = m.C / 4, n = H * W / 4;
        if (row + n > m.store_rows) {
            rad_step_fail(c, "qwenimageeditplus: reference tokens exceed store_rows");
            return;
        }
        const auto* px = (const uint16_t*)G->px + 3LL * G->px_h[3 * i];
        RAD_ISSUE_N(c, m.op_enc_cu, 2, praw(G->px_cu + 2 * i + 1, RAD_I32, 1),
                    brows(m.b_enc_cu, 2));
        m.enc.issue(c, h, w, brows(m.b_enc_cu, 2), px);
        RAD_ISSUE_N(c, m.op_enc_norm, H * W, bcol(m.enc_out.buf, 0, Z, H * W),
                    brows(m.b_enc_norm, H * W));
        RAD_ISSUE_N(c, m.op_enc_zero, n, brows(m.b_enc_pack, n));
        RAD_ISSUE_N(c, m.op_enc_pack, n,
                    RAD_P_T2(rad_buf_ptr(c, m.b_enc_norm), RAD_BF16, H, W * Z),
                    RAD_P_T2(rad_buf_ptr(c, m.b_enc_pack), RAD_BF16, H / 2, (W / 2) * m.C));
        RAD_ISSUE_N(c, m.op_enc_project, n, brows(m.b_enc_pack, n),
                    RAD_W(m.w_imgin), RAD_W(m.b_imgin), RAD_NONE, brows(m.b_enc_embed, n));
        RAD_ISSUE_N(c, m.op_enc_store, n, brows(m.b_enc_embed, n), lanes,
                    brow_slice(m.b_store, base + row, store_total - base - row, Dd));
        cm.ref_hw.emplace_back(H / 2, W / 2);
        cm.ref_total += n;
        row += n;
    }

    for (int64_t l = 0; l < G->n_lane; ++l) {
        const int64_t ln = G->lane_h ? G->lane_h[l] : l;
        if (ln >= 0 && ln < m.lanes)
            m.cond_meta[2 * ln + G->branch] = cm;
    }
}

/* ================================================================== step: DENOISE */
static void step_denoise(RadCtx* c, const RadBatch* batch, Model& m) {
    const RadGenBatch* G = batch->gen_b;
    const Geom& g = m.gd;
    const int64_t N = batch->n_tok, S = batch->n_seq, MS = 2 * S;
    const int64_t D = g.n_embd, qd = g.q_dim(), L = g.n_layer;
    const int64_t NT = G->n_mode_h[0], NR = G->n_mode_h[1], NI = G->n_mode_h[2];
    const int64_t NI_all = NI + NR;

    if (N != NT + NR + NI || S <= 0 || S > g.max_seqs || N > g.max_tok) {
        rad_step_fail(c, "qwenimageeditplus: denoise batch geometry out of bounds");
        return;
    }

    /* ---- Build host routing tables & 3D M-RoPE positions for target/ref/text */
    std::vector<int32_t> img_pack_idx((size_t)NI_all);
    std::vector<int32_t> txt_cu((size_t)(S + 1), 0);
    std::vector<int32_t> mod_cu;
    std::vector<int32_t> img_colmap;
    mod_cu.reserve((size_t)(MS + 1));
    img_colmap.reserve((size_t)MS);
    mod_cu.push_back(0);

    std::vector<int32_t> img_pos((size_t)(3 * NI_all), 0);
    std::vector<int32_t> txt_pos((size_t)(3 * NT), 0);
    std::vector<int32_t> joint_from_streams((size_t)N, 0);
    std::vector<int32_t> img_from_joint((size_t)NI_all, 0);
    std::vector<int32_t> txt_from_joint((size_t)NT, 0);
    std::vector<int32_t> tgt_from_imgh((size_t)NI, 0);

    int64_t tgt_off = 0, ref_off = 0, imgh_off = 0, txt_off = 0, joint_off = 0;
    for (int64_t e = 0; e < S; ++e) {
        const int32_t ln = G->lane_dh ? G->lane_dh[e] : (int32_t)e;
        const int32_t br = G->entry_h[4 * e + 3];
        if (ln < 0 || ln >= m.lanes || (br != 0 && br != 1)) {
            rad_step_fail(c, "qwenimageeditplus: invalid lane/branch in entry_h");
            return;
        }
        const CondMeta& cm = m.cond_meta[2 * ln + br];
        const int64_t n_txt_e = cm.txt_len;
        const int64_t n_ref_e = cm.ref_total;
        const int64_t h_tgt = G->entry_h[4 * e + 1] / 16;
        const int64_t w_tgt = G->entry_h[4 * e + 2] / 16;
        const int64_t n_tgt_e = h_tgt * w_tgt;
        if (n_txt_e + n_ref_e != G->entry_h[4 * e + 0] ||
            txt_off + n_txt_e > NT || ref_off + n_ref_e > NR || tgt_off + n_tgt_e > NI) {
            rad_step_fail(c, "qwenimageeditplus: entry_h conditioning/image mismatch");
            return;
        }

        /* Text stream segment & joint mapping: [txt_e, target_e, ref_e] */
        txt_cu[(size_t)(e + 1)] = (int32_t)(txt_off + n_txt_e);
        int64_t max_vid = std::max(h_tgt / 2, w_tgt / 2);
        for (const auto& rhw : cm.ref_hw)
            max_vid = std::max(max_vid, std::max(rhw.first / 2, rhw.second / 2));

        for (int64_t i = 0; i < n_txt_e; ++i) {
            const int32_t p = (int32_t)(max_vid + i);
            const int64_t ti = txt_off + i;
            txt_pos[(size_t)(0 * NT + ti)] = p;
            txt_pos[(size_t)(1 * NT + ti)] = p;
            txt_pos[(size_t)(2 * NT + ti)] = p;
            joint_from_streams[(size_t)(joint_off + i)] = (int32_t)(-1 - ti);
            txt_from_joint[(size_t)ti] = (int32_t)(joint_off + i);
        }

        /* Image stream target rows: frame=0, centered [-ceil(h/2) .. floor(h/2)-1] */
        for (int64_t i = 0; i < n_tgt_e; ++i) {
            const int64_t r = i / w_tgt, c_w = i % w_tgt;
            const int64_t ii = imgh_off + i;
            img_pack_idx[(size_t)ii] = (int32_t)(tgt_off + i);
            tgt_from_imgh[(size_t)(tgt_off + i)] = (int32_t)ii;
            img_pos[(size_t)(0 * NI_all + ii)] = 0;
            img_pos[(size_t)(1 * NI_all + ii)] = (int32_t)(r - (h_tgt + 1) / 2);
            img_pos[(size_t)(2 * NI_all + ii)] = (int32_t)(c_w - (w_tgt + 1) / 2);
            joint_from_streams[(size_t)(joint_off + n_txt_e + i)] = (int32_t)ii;
            img_from_joint[(size_t)ii] = (int32_t)(joint_off + n_txt_e + i);
        }
        mod_cu.push_back((int32_t)(imgh_off + n_tgt_e));
        img_colmap.push_back((int32_t)e);
        imgh_off += n_tgt_e;
        tgt_off  += n_tgt_e;

        /* Image stream reference rows: frame = 1..n_ref, t = 0 modulation (colmap = S + e) */
        if (n_ref_e > 0) {
            int64_t local_ref = 0;
            for (size_t ri = 0; ri < cm.ref_hw.size(); ++ri) {
                const int64_t hr = cm.ref_hw[ri].first, wr = cm.ref_hw[ri].second;
                const int32_t frame = (int32_t)(ri + 1);
                for (int64_t rr = 0; rr < hr; ++rr) {
                    for (int64_t cc = 0; cc < wr; ++cc) {
                        const int64_t ii = imgh_off + local_ref;
                        const int64_t ro = ref_off + local_ref;
                        img_pack_idx[(size_t)ii] = (int32_t)(-1 - ro);
                        img_pos[(size_t)(0 * NI_all + ii)] = frame;
                        img_pos[(size_t)(1 * NI_all + ii)] = (int32_t)(rr - (hr + 1) / 2);
                        img_pos[(size_t)(2 * NI_all + ii)] = (int32_t)(cc - (wr + 1) / 2);
                        joint_from_streams[(size_t)(joint_off + n_txt_e + n_tgt_e + local_ref)] =
                            (int32_t)ii;
                        img_from_joint[(size_t)ii] =
                            (int32_t)(joint_off + n_txt_e + n_tgt_e + local_ref);
                        ++local_ref;
                    }
                }
            }
            mod_cu.push_back((int32_t)(imgh_off + n_ref_e));
            img_colmap.push_back((int32_t)(S + e));
            imgh_off += n_ref_e;
            ref_off  += n_ref_e;
        }
        txt_off   += n_txt_e;
        joint_off += n_txt_e + n_tgt_e + n_ref_e;
    }

    const int64_t n_mod_seg = (int64_t)img_colmap.size();
    RadStream st = rad_stream(c);
    auto up_i32 = [&](rad_buf b, const void* src, int64_t cnt) -> bool {
        if (cnt <= 0) return true;
        void* dst = rad_buf_ptr(c, b);
        return dst && rad_memcpy_async(dst, src, cnt * (int64_t)sizeof(int32_t), st) >= 0;
    };
    if (!up_i32(m.b_img_pack_idx, img_pack_idx.data(), NI_all) ||
        !up_i32(m.b_txt_cu, txt_cu.data(), S + 1) ||
        !up_i32(m.b_mod_cu, mod_cu.data(), n_mod_seg + 1) ||
        !up_i32(m.b_img_colmap, img_colmap.data(), n_mod_seg) ||
        !up_i32(m.b_joint_from_streams, joint_from_streams.data(), N) ||
        !up_i32(m.b_img_from_joint, img_from_joint.data(), NI_all) ||
        !up_i32(m.b_txt_from_joint, txt_from_joint.data(), NT) ||
        !up_i32(m.b_tgt_from_imgh, tgt_from_imgh.data(), NI)) {
        rad_step_fail(c, "qwenimageeditplus: failed uploading denoise routing tables");
        return;
    }
    /* Upload [3, NI_all] and [3, NT] dense position planes */
    if (NI_all > 0) {
        if (!up_i32(m.b_img_pos, img_pos.data(), 3 * NI_all)) {
            rad_step_fail(c, "qwenimageeditplus: failed uploading img_pos");
            return;
        }
    }
    if (NT > 0) {
        if (!up_i32(m.b_txt_pos, txt_pos.data(), 3 * NT)) {
            rad_step_fail(c, "qwenimageeditplus: failed uploading txt_pos");
            return;
        }
    }
    rad_stream_sync(st);

    const RadOperand cu       = praw(batch->cu_seqlens, RAD_I32, S + 1);
    const RadOperand icu      = praw(G->img_cu, RAD_I32, S + 1);
    const RadOperand lanes    = praw(G->lane, RAD_I32, S);
    const RadOperand mod_cu_op = brows(m.b_mod_cu, n_mod_seg + 1);
    const RadOperand colmap_op = brows(m.b_img_colmap, n_mod_seg);
    const RadOperand txt_cu_op = brows(m.b_txt_cu, S + 1);
    const RadOperand img_pos_op = praw2(rad_buf_ptr(c, m.b_img_pos), RAD_I32, 3, NI_all);
    const RadOperand txt_pos_op = praw2(rad_buf_ptr(c, m.b_txt_pos), RAD_I32, 3, NT);
    const int64_t LR = m.lanes * m.max_image_tokens;

    /* ---- timestep MLP (2*S rows: [0..S) = sigma, [S..2S) = 0) */
    RAD_ISSUE_N(c, m.op_tp, S, praw(G->sigma, RAD_F32, S), brows(m.b_tp, S));
    RAD_ISSUE_N(c, m.op_t_one, S, bcol_at(m.b_tp, S, m.t_ch, 0, m.t_ch / 2, S));
    RAD_ISSUE_N(c, m.op_t_zero, S, bcol_at(m.b_tp, S, m.t_ch, m.t_ch / 2, m.t_ch / 2, S));
    RAD_ISSUE_N(c, m.op_t1, MS, brows(m.b_tp, MS), RAD_W(m.w_t1), RAD_W(m.b_t1), RAD_NONE,
                brows(m.b_te1, MS));
    RAD_ISSUE_N(c, m.op_ts1, MS, brows(m.b_te1, MS), brows(m.b_te1s, MS));
    RAD_ISSUE_N(c, m.op_t2, MS, brows(m.b_te1s, MS), RAD_W(m.w_t2), RAD_W(m.b_t2), RAD_NONE,
                brows(m.b_temb, MS));
    RAD_ISSUE_N(c, m.op_ts2, MS, brows(m.b_temb, MS), brows(m.a_tembs.x, MS));
    m.q_tembs.step_n(c, MS);
    if (m.cs_tembs >= 0) m.calib_dit.tap(c, (size_t)m.cs_tembs, MS);
    RAD_ISSUE_N(c, m.op_fmod, S, brows(m.a_tembs.x, S), RAD_W(m.w_nout_mod), RAD_W(m.b_nout_mod),
                RAD_NONE, brows(m.b_fmod, S));

    /* ---- target latents + stored text & reference tokens -> img_h / txt streams */
    RAD_ISSUE_N(c, m.op_randn, NI, praw(G->flags, RAD_I32, S), praw(G->seed, RAD_U32, 2 * S),
                lanes, icu, brows(m.b_state, LR));
    RAD_ISSUE_N(c, m.op_lgather, NI, brows(m.b_state, LR), lanes, icu, brows(m.b_lat, NI));
    RAD_ISSUE_N(c, m.op_imgin, NI, brows(m.b_lat, NI), RAD_W(m.w_imgin), RAD_W(m.b_imgin),
                RAD_NONE, brows(m.b_himg, NI));
    const int64_t store_rows_all = 2 * m.lanes * m.store_rows;
    RAD_ISSUE_N(c, m.op_gtxt, NT, brows(m.b_store, store_rows_all),
                praw(G->mode_src, RAD_I32, NT), brows(m.b_txt, NT));
    if (NR > 0) {
        RAD_ISSUE_N(c, m.op_gref, NR, brows(m.b_store, store_rows_all),
                    praw(G->mode_src + NT, RAD_I32, NR), brows(m.b_href, NR));
    }
    RAD_ISSUE_N(c, m.op_pack_img, NI_all, brows(m.b_himg, NI),
                brows(m.b_href, std::max<int64_t>(1, NR)),
                brows(m.b_img_pack_idx, NI_all), brows(m.b_img_h, NI_all));

    /* ---- 60 dual-stream MMDiT blocks */
    for (int64_t l = 0; l < L; ++l) {
        const DitLayer& B = m.dit[(size_t)l];
        const bool gated_n1 = l > 0;
        const rad_buf img_mod_cur  = m.b_img_mod[l & 1];
        const rad_buf txt_mod_cur  = m.b_txt_mod[l & 1];
        const rad_buf img_mod_prev = m.b_img_mod[(l - 1) & 1];
        const rad_buf txt_mod_prev = m.b_txt_mod[(l - 1) & 1];

        B.img_mod.step(c, m.a_tembs, m.b_mod_raw, MS, 0, MS, 0);
        RAD_ISSUE_N(c, B.op_img_mod_b, MS, brows(m.b_mod_raw, MS), RAD_W(B.b_img_mod),
                    brows(img_mod_cur, MS));
        B.txt_mod.step(c, m.a_tembs, m.b_mod_raw, MS, 0, S, 0);
        RAD_ISSUE_N(c, B.op_txt_mod_b, S, brows(m.b_mod_raw, S), RAD_W(B.b_txt_mod),
                    brows(txt_mod_cur, S));

        /* norm1 */
        const RadOperand img_g_prev = gated_n1 ? bcol_at(img_mod_prev, 0, 6 * D, 5 * D, D, MS)
                                               : RAD_NONE;
        const RadOperand txt_g_prev = gated_n1 ? bcol_at(txt_mod_prev, 0, 6 * D, 5 * D, D, S)
                                               : RAD_NONE;
        const RadOperand img_ss1 = bcol_at(img_mod_cur, 0, 6 * D, 0, 2 * D, MS);
        const RadOperand txt_ss1 = bcol_at(txt_mod_cur, 0, 6 * D, 0, 2 * D, S);

        if (m.dit_norm_i8) {
            RAD_ISSUE_N(c, B.op_n1_img, NI_all,
                        gated_n1 ? brows(m.b_img_ao, NI_all) : RAD_NONE, img_g_prev, img_ss1,
                        RAD_NONE, mod_cu_op, brows(m.b_img_h, NI_all),
                        brows(B.a_img_hm.cq(), NI_all), brows(B.a_img_hm.cs(), NI_all),
                        RAD_NONE, colmap_op);
            RAD_ISSUE_N(c, B.op_n1_txt, NT,
                        gated_n1 ? brows(m.b_txt_ao, NT) : RAD_NONE, txt_g_prev, txt_ss1,
                        RAD_NONE, txt_cu_op, brows(m.b_txt, NT),
                        brows(B.a_txt_hm.cq(), NT), brows(B.a_txt_hm.cs(), NT),
                        RAD_NONE);
        } else {
            RAD_ISSUE_N(c, B.op_n1_img, NI_all,
                        gated_n1 ? brows(m.b_img_ao, NI_all) : RAD_NONE, img_g_prev, img_ss1,
                        RAD_NONE, mod_cu_op, brows(m.b_img_h, NI_all),
                        brows(B.a_img_hm.x, NI_all), colmap_op);
            RAD_ISSUE_N(c, B.op_n1_txt, NT,
                        gated_n1 ? brows(m.b_txt_ao, NT) : RAD_NONE, txt_g_prev, txt_ss1,
                        RAD_NONE, txt_cu_op, brows(m.b_txt, NT), brows(B.a_txt_hm.x, NT));
            B.q_img_n1.step_n(c, NI_all);
            B.q_txt_n1.step_n(c, NT);
        }

        if (B.cs_img_in >= 0) m.calib_dit.tap(c, (size_t)B.cs_img_in, NI_all);
        if (B.cs_txt_in >= 0) m.calib_dit.tap(c, (size_t)B.cs_txt_in, NT);

        B.img_qkv.step(c, B.a_img_hm, B.t_img_qkv, NI_all);
        RAD_ISSUE_N(c, B.op_img_qkv_b, NI_all, brows(B.t_img_qkv, NI_all), RAD_W(B.b_img_qkv),
                    brows(B.t_img_qkv, NI_all));
        B.txt_qkv.step(c, B.a_txt_hm, B.t_txt_qkv, NT);
        RAD_ISSUE_N(c, B.op_txt_qkv_b, NT, brows(B.t_txt_qkv, NT), RAD_W(B.b_txt_qkv),
                    brows(B.t_txt_qkv, NT));

        RAD_ISSUE_N(c, B.op_qkr_img, NI_all, brows(B.t_img_qkv, NI_all), img_pos_op,
                    RAD_W(B.w_nq), RAD_W(B.w_nk));
        RAD_ISSUE_N(c, B.op_qkr_txt, NT, brows(B.t_txt_qkv, NT), txt_pos_op,
                    RAD_W(B.w_anq), RAD_W(B.w_ank));

        /* Join [txt_e, tgt_e, ref_e] -> joint attention -> split back */
        RAD_ISSUE_N(c, B.op_join_qkv, N, brows(B.t_img_qkv, NI_all), brows(B.t_txt_qkv, NT),
                    brows(m.b_joint_from_streams, N), brows(B.b_joint_qkv, N));
        RAD_ISSUE_N(c, B.op_attn, N,
                    bcol(B.b_joint_qkv, 0, qd, N),
                    bcol(B.b_joint_qkv, qd, qd, N),
                    bcol(B.b_joint_qkv, 2 * qd, qd, N),
                    cu, brows(B.b_joint_attn, N));
        RAD_ISSUE_N(c, B.op_split_img_attn, NI_all, brows(B.b_joint_attn, N),
                    brows(m.b_img_from_joint, NI_all), brows(B.a_img_attn.x, NI_all));
        RAD_ISSUE_N(c, B.op_split_txt_attn, NT, brows(B.b_joint_attn, N),
                    brows(m.b_txt_from_joint, NT), brows(B.a_txt_attn.x, NT));

        B.q_img_attn.step_n(c, NI_all);
        B.q_txt_attn.step_n(c, NT);
        if (B.cs_to_out >= 0) m.calib_dit.tap(c, (size_t)B.cs_to_out, NI_all);
        if (B.cs_to_add_out >= 0) m.calib_dit.tap(c, (size_t)B.cs_to_add_out, NT);

        B.to_out.step(c, B.a_img_attn, m.b_img_ao, NI_all);
        if (B.op_ar_img_o) RAD_ISSUE_N(c, B.op_ar_img_o, NI_all * D, brows(m.b_img_ao, NI_all), RAD_NONE);
        RAD_ISSUE_N(c, B.op_to_out_b, NI_all, brows(m.b_img_ao, NI_all), RAD_W(B.b_to_out),
                    brows(m.b_img_ao, NI_all));

        B.to_add_out.step(c, B.a_txt_attn, m.b_txt_ao, NT);
        if (B.op_ar_txt_o) RAD_ISSUE_N(c, B.op_ar_txt_o, NT * D, brows(m.b_txt_ao, NT), RAD_NONE);
        RAD_ISSUE_N(c, B.op_to_add_out_b, NT, brows(m.b_txt_ao, NT), RAD_W(B.b_to_add_out),
                    brows(m.b_txt_ao, NT));

        /* norm2 + MLPs */
        const RadOperand img_g1  = bcol_at(img_mod_cur, 0, 6 * D, 2 * D, D, MS);
        const RadOperand txt_g1  = bcol_at(txt_mod_cur, 0, 6 * D, 2 * D, D, S);
        const RadOperand img_ss2 = bcol_at(img_mod_cur, 0, 6 * D, 3 * D, 2 * D, MS);
        const RadOperand txt_ss2 = bcol_at(txt_mod_cur, 0, 6 * D, 3 * D, 2 * D, S);

        if (m.dit_norm_i8) {
            RAD_ISSUE_N(c, B.op_n2_img, NI_all, brows(m.b_img_ao, NI_all), img_g1, img_ss2,
                        RAD_NONE, mod_cu_op, brows(m.b_img_h, NI_all),
                        brows(B.a_img_hm.cq(), NI_all), brows(B.a_img_hm.cs(), NI_all),
                        RAD_NONE, colmap_op);
            RAD_ISSUE_N(c, B.op_n2_txt, NT, brows(m.b_txt_ao, NT), txt_g1, txt_ss2,
                        RAD_NONE, txt_cu_op, brows(m.b_txt, NT),
                        brows(B.a_txt_hm.cq(), NT), brows(B.a_txt_hm.cs(), NT),
                        RAD_NONE);
        } else {
            RAD_ISSUE_N(c, B.op_n2_img, NI_all, brows(m.b_img_ao, NI_all), img_g1, img_ss2,
                        RAD_NONE, mod_cu_op, brows(m.b_img_h, NI_all),
                        brows(B.a_img_hm.x, NI_all), colmap_op);
            RAD_ISSUE_N(c, B.op_n2_txt, NT, brows(m.b_txt_ao, NT), txt_g1, txt_ss2,
                        RAD_NONE, txt_cu_op, brows(m.b_txt, NT), brows(B.a_txt_hm.x, NT));
            B.q_img_n2.step_n(c, NI_all);
            B.q_txt_n2.step_n(c, NT);
        }

        if (B.cs_img_mlp_in >= 0) m.calib_dit.tap(c, (size_t)B.cs_img_mlp_in, NI_all);
        if (B.cs_txt_mlp_in >= 0) m.calib_dit.tap(c, (size_t)B.cs_txt_mlp_in, NT);

        B.img_mlp_in.step(c, B.a_img_hm, B.t_img_ff_in, NI_all);
        RAD_ISSUE_N(c, B.op_img_ff_in_b, NI_all, brows(B.t_img_ff_in, NI_all), RAD_W(B.b_img_ff_in),
                    brows(B.t_img_ff_in, NI_all));
        RAD_ISSUE_N(c, B.op_img_ff_act, NI_all, brows(B.t_img_ff_in, NI_all),
                    brows(B.a_img_ffn.x, NI_all));
        B.q_img_ff.step_n(c, NI_all);
        if (B.cs_img_mlp_out >= 0) m.calib_dit.tap(c, (size_t)B.cs_img_mlp_out, NI_all);
        B.img_mlp_out.step(c, B.a_img_ffn, m.b_img_ao, NI_all);
        if (B.op_ar_img_ff) RAD_ISSUE_N(c, B.op_ar_img_ff, NI_all * D, brows(m.b_img_ao, NI_all), RAD_NONE);
        RAD_ISSUE_N(c, B.op_img_ff_out_b, NI_all, brows(m.b_img_ao, NI_all), RAD_W(B.b_img_ff_out),
                    brows(m.b_img_ao, NI_all));

        B.txt_mlp_in.step(c, B.a_txt_hm, B.t_txt_ff_in, NT);
        RAD_ISSUE_N(c, B.op_txt_ff_in_b, NT, brows(B.t_txt_ff_in, NT), RAD_W(B.b_txt_ff_in),
                    brows(B.t_txt_ff_in, NT));
        RAD_ISSUE_N(c, B.op_txt_ff_act, NT, brows(B.t_txt_ff_in, NT),
                    brows(B.a_txt_ffn.x, NT));
        B.q_txt_ff.step_n(c, NT);
        if (B.cs_txt_mlp_out >= 0) m.calib_dit.tap(c, (size_t)B.cs_txt_mlp_out, NT);
        B.txt_mlp_out.step(c, B.a_txt_ffn, m.b_txt_ao, NT);
        if (B.op_ar_txt_ff) RAD_ISSUE_N(c, B.op_ar_txt_ff, NT * D, brows(m.b_txt_ao, NT), RAD_NONE);
        RAD_ISSUE_N(c, B.op_txt_ff_out_b, NT, brows(m.b_txt_ao, NT), RAD_W(B.b_txt_ff_out),
                    brows(m.b_txt_ao, NT));
    }

    m.calib_dit.after_step(c, NI_all);

    /* ---- target rows out -> final gate -> norm_out -> proj_out -> flow_euler (renorm=1) */
    RAD_ISSUE_N(c, m.op_gtgt_h, NI, brows(m.b_img_h, NI_all), brows(m.b_tgt_from_imgh, NI),
                brows(m.b_hi, NI));
    RAD_ISSUE_N(c, m.op_gtgt_ao, NI, brows(m.b_img_ao, NI_all), brows(m.b_tgt_from_imgh, NI),
                brows(m.b_hi_ao, NI));
    RAD_ISSUE_N(c, m.op_fgate, NI, brows(m.b_hi_ao, NI),
                bcol_at(m.b_img_mod[(L - 1) & 1], 0, 6 * D, 5 * D, D, MS),
                icu, brows(m.b_hi, NI));
    RAD_ISSUE_N(c, m.op_nout, NI, RAD_NONE, RAD_NONE, brows(m.b_fmod, S), RAD_NONE, icu,
                brows(m.b_hi, NI), brows(m.b_fz, NI));
    RAD_ISSUE_N(c, m.op_pout, NI, brows(m.b_fz, NI), RAD_W(m.w_pout), RAD_W(m.b_pout), RAD_NONE,
                brows(m.b_v, NI));
    RAD_ISSUE_N(c, m.op_euler, NI, brows(m.b_v, NI), praw(G->sigma, RAD_F32, S),
                praw(G->sigma_next, RAD_F32, S), praw(G->cfg, RAD_F32, S),
                praw(G->pair, RAD_I32, S), lanes, praw(G->flags, RAD_I32, S),
                praw(G->seed, RAD_U32, 2 * S), icu, RAD_NONE, RAD_NONE,
                brows(m.b_state, LR), brows(m.b_prev, LR));
}

/* ================================================================== step: DECODE */
static void step_decode(RadCtx* c, const RadBatch* batch, const Model& m) {
    const RadGenBatch* G = batch->gen_b;
    const int64_t H = G->dec_height / 16, W = G->dec_width / 16, n = H * W, C = m.C;
    const rad_buf src = G->dec_preview ? m.b_prev : m.b_state;
    RAD_ISSUE_N(c, m.op_dinv, n, brow_slice(src, (int64_t)G->dec_lane * m.max_image_tokens, n, C),
                brows(m.b_dl, n));
    RAD_ISSUE_N(c, m.op_dadd, n, brows(m.b_dl, n), brows(m.b_dl2, n));
    const int64_t zd = C / 4, H0 = 2 * H, W0 = 2 * W;
    RAD_ISSUE_N(c, m.op_dzero, H0 * W0, brows(m.b_decin, H0 * W0));
    RAD_ISSUE_N(c, m.op_unpack, H0 * W0,
                RAD_P_T2(rad_buf_ptr(c, m.b_dl2), RAD_BF16, H, W * C),
                RAD_P_T2(rad_buf_ptr(c, m.b_decin), RAD_BF16, H0, W0 * zd));
    RAD_ISSUE_N(c, m.op_cu4, 2, praw(batch->cu_seqlens + 1, RAD_I32, 1), brows(m.b_cu4, 2));
    const RadOperand cu = brows(m.b_cu4, 2);
    const int64_t npx = (int64_t)G->dec_height * G->dec_width;
    const int world = m.gt.world, rank = m.gt.rank;
    const int64_t band = (H0 + world - 1) / world, halo = m.dec.halo;
    if (!m.op_bands || band + 2 * halo >= H0) {
        m.dec.issue(c, H0, W0, cu, nullptr);
        RAD_ISSUE_N(c, m.op_rgb, npx, RAD_P_T2(rad_buf_ptr(c, m.dec_out.buf), RAD_BF16, npx, 3),
                    RAD_P_T2(rad_buf_ptr(c, m.b_img), RAD_U8, npx, 3));
        return;
    }
    m.dec.issue(c, H0, W0, cu, nullptr, 0, (size_t)m.dec.band_from);
    const int64_t a = rank * band;
    const int64_t lo = std::max<int64_t>(0, a - halo), hi = std::min<int64_t>(H0, a + band + halo);
    m.dec.issue(c, hi - lo, W0, cu, nullptr, (size_t)m.dec.band_from, (size_t)-1, lo);
    const int64_t bpx = band * 8 * W0 * 8;
    const char* out = (const char*)rad_buf_ptr(c, m.dec_out.buf) +
                      (a - lo) * 8 * W0 * 8 * 3 * (int64_t)sizeof(uint16_t);
    RAD_ISSUE_N(c, m.op_bands, bpx * 3, RAD_P_T2(out, RAD_BF16, bpx, 3),
                RAD_P_T2(rad_buf_ptr(c, m.b_rgbf), RAD_BF16, world * bpx, 3));
    RAD_ISSUE_N(c, m.op_rgb_bands, npx, RAD_P_T2(rad_buf_ptr(c, m.b_rgbf), RAD_BF16, npx, 3),
                RAD_P_T2(rad_buf_ptr(c, m.b_img), RAD_U8, npx, 3));
}

static void step(RadCtx* c, const RadBatch* batch) {
    Model& m = g_model[rad_slot(c)];
    if (!batch->gen || !batch->gen_b) {
        rad_step_fail(c, "qwenimageeditplus is an image generator and runs generator passes only");
        return;
    }
    switch (batch->gen) {
    case RAD_GEN_PASS_COND:    step_cond(c, batch, m); return;
    case RAD_GEN_PASS_DENOISE: step_denoise(c, batch, m); return;
    case RAD_GEN_PASS_DECODE:  step_decode(c, batch, m); return;
    default: rad_step_fail(c, "qwenimageeditplus: unknown generator pass kind");
    }
}

/* ================================================================== probe */
static int probe(const RadModelMeta* meta, RadArchProbe* out) {
    if (!meta || !out) return RAD_E_INVAL;
    const int64_t tokens = image_tokens(out->gen_max_pixels);
    const int64_t refs   = reference_count(out->gen_max_refs);
    if (tokens == 0) return RAD_E_INVAL;
    out->gen_rows = 2 * (tokens + cond_text_rows(refs) + refs * ref_tokens_max());
    out->gen_patches = refs * kVitPatchesMax;
    return RAD_OK;
}

} /* namespace QWENIMAGEEDITPLUS_NS */

#ifndef RAD_ARCH_NO_EXPORTS
#define RAD_EXP2(NS)                                                                               \
    RAD_ARCH_PROBE(NS)                                                                             \
    RAD_ARCH_MULTI_INSTANCE()                                                                      \
    RAD_ARCH_PLUGIN(NS, "qwenimageeditplus", "", "0.1.0",                                          \
                    "Qwen-Image-Edit-2511: Qwen2.5-VL-7B + 60-layer Dual-Stream MMDiT + Wan 2.1 "  \
                    "16ch VAE; bf16, fp8, or rotated int4/int8")
#define RAD_EXP(NS) RAD_EXP2(NS)
RAD_EXP(QWENIMAGEEDITPLUS_NS)
#endif
