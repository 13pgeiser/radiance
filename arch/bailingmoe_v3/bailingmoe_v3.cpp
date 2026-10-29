/* bailingmoe_v3 -- Ling 3.0 tiny (`model_type: bailing_hybrid`, GGUF arch `bailingmoe3`):
 * 24 layers of hidden 1536 over a 157184 vocabulary, one every fourth an absorbed multi-latent
 * attention (MLA) and the rest a Kimi-delta attention (KDA) with a short convolution, layers 1
 * through 23 a 128-expert top-8 mixture with group-limited routing and a shared expert added at
 * weight one, layer 0 a dense feed-forward. docs/ARCHITECTURES.md describes the model and its traps.
 *
 * The blocks live in arch/common:
 *
 *   rad_block_glm_kda.h     KdaState   the KDA recurrence; Ling's 16 x 128 heads and width-4
 *                                      convolution run it as is, the projections wired here
 *   rad_block_moe_fp8.h     MoeFP8     the routed FFN, GlmRouter its group-limited sigmoid routing
 *   rad_block_mlp.h         MlpBF16    layer 0's dense FFN, for the bf16 container
 *   rad_block_mlp_fp8.h     MlpFP8     the same block over block-scaled fp8 linears, for the
 *                                      fp8 container
 *
 * Every linear here is a LinearFP8 (rad_fp8.h), which reads its encoding from the container and
 * serves it as stored: the bf16 release runs every projection as a plain `gemm_nt`, and the fp8
 * release (block-scaled fp8 linears, bf16 MLA projections and beta) runs them at fp8a8 over the
 * normalised stream's E4M3 codes, which each KDA layer's fused norm and quantiser writes. The
 * routed experts take the same form from MoeFP8's probe (block fp8, or OCP MXFP4 for the mxfp4
 * recipe); the dense FFN is MlpBF16 or MlpFP8 on the same container signal.
 *
 * The MLA is wired directly on three ops: the absorbed query through `mla_project` (the split
 * 3-D form, the query's nope half read at its pitch out of the fused q_b output), the
 * unselected paged latent attention with the rotated-key term through `mla_full_attn`, and the
 * value expansion back through `mla_project`. The K and V stacks are the checkpoint's k_b
 * [head_dim, latent, head] and v_b [latent, head_dim, head] tensors as released, read in
 * opposite orientations.
 *
 * The plugin uses only the public ABI and the installed common headers. */
#include <arch/rad_block_glm_kda.h>
#include <arch/rad_block_mlp.h>
#include <arch/rad_block_mlp_fp8.h>
#include <arch/rad_block_moe_fp8.h>
#include <cstdarg>
#include <cstdio>
#include <memory>

namespace bailingmoe_v3 {
using namespace rad::arch;

/* The released Ling 3.0 tiny geometry. */
constexpr int64_t kLayers  = 24;
constexpr int64_t kEmb     = 1536;
constexpr int64_t kVocab   = 157184;
constexpr int64_t kDenseFF = 4608;
constexpr int64_t kKdaHeads = 16, kKdaDim = 128;
constexpr int64_t kKdaW     = kKdaHeads * kKdaDim;   /* 2048 */
constexpr int64_t kKdaConv  = 4;
constexpr double  kKdaLower = -5.0;
constexpr int64_t kMlaHeads  = 16;
constexpr int64_t kMlaNope   = 128, kMlaRope = 64;
constexpr int64_t kMlaQHead  = kMlaNope + kMlaRope;  /* 192 */
constexpr int64_t kMlaLatent = 512;
constexpr int64_t kMlaKV     = kMlaLatent + kMlaRope; /* 576: the latent, then the rotated key */
constexpr int64_t kMoeExpert = 128, kMoeTopK = 8;
constexpr int64_t kMoeGroup  = 8, kMoeTopGroup = 4;
constexpr int64_t kMoeFF     = 512;
constexpr double  kRouteScale = 2.5;
constexpr double  kRopeTheta  = 600000.0;

struct Layer {
    bool    mla   = false;   /* (l + 1) % 4 == 0 */
    bool    dense = false;   /* layer 0 */
    rad_op      op_norm_in = 0;
    /* The fused norm and quantiser for an fp8 KDA layer: rmsnorm_quant_fp8 over the stream into
     * f_act's bf16 plane and E4M3 pair. The MLA layers and the bf16 container keep the plain
     * rmsnorm only. */
    rad_op      op_norm_q = 0;
    rad_weight  w_norm_in = 0;
    /* The KDA path: the projections around KdaState's recurrence. Each reads its encoding from
     * the container (bf16 as a plain gemm_nt, block fp8 at fp8a8 over f_act's codes). */
    KdaState    kda{};
    LinearFP8   l_qkv{}, l_f{}, l_b{}, l_g{}, l_o{};
    /* The standalone quantisers for the two fp8 output projections: nq_o over the KDA
     * recurrence's output (k_out) and nq_out over the MLA's gated output (m_out), each into its
     * ActFP8 pair before the fp8a8 GEMM reads the codes. Absent in a bf16 container. */
    QuantFP8    nq_o{}, nq_out{};
    /* The MLA path: the projections around the absorbed latent attention. The K and V stacks run
     * in two halves of eight heads: a name map carries at most eight sources. The dense output
     * projection is a LinearFP8 (block fp8 in the fp8 release); the other four stay bf16 in both
     * containers, as the release keeps them. */
    rad_weight  w_qa = 0, w_qa_norm = 0, w_qb = 0, w_kva = 0, w_kva_norm = 0, w_wk = 0, w_wv = 0,
                w_gate = 0;
    rad_op      op_qa = 0, op_qa_norm = 0, op_qb = 0, op_slice_rot = 0, op_rope_q = 0, op_kva = 0,
                op_rope_k = 0, op_kva_norm = 0, op_attn = 0, op_store = 0, op_absorb = 0,
                op_expand = 0, op_gate = 0, op_gate_mul = 0;
    LinearFP8   l_dense{};
    /* The FFN path: the dense layer as MlpBF16 or MlpFP8 on the container's form. */
    MoeFP8  moe{};
    MlpBF16 ff{};
    MlpFP8  ff8{};
};

struct Model {
    Names nm{};
    Geom  g{};
    std::vector<Layer> layers;
    /* The container's linears are block-scaled fp8 (the fp8 release) rather than bf16: set by the
     * first KDA layer's qkv probe before any block is declared on the signal. */
    bool fp8 = false;
    rad_kvgroup kda_state = 0, kda_conv = 0, mla_kv = 0;
    /* The step's stream-wide buffers. */
    rad_buf x = 0, h = 0, attn_out = 0, logits = 0, logit_input = 0;
    /* The KDA layers' shared wires. */
    rad_buf k_qkv = 0, k_conv = 0, k_a = 0, k_beta = 0, k_gate = 0, k_out = 0;
    /* The MLA layers' shared wires. */
    rad_buf m_qa = 0, m_q = 0, m_qrot = 0, m_kvr = 0, m_ql = 0, m_al = 0, m_gate = 0, m_out = 0;
    /* The FFN's shared wires. `f_act` is the normed stream the MoE linears read as fp8 codes.
     * `o_act` and `out_act` are the KDA recurrence's output and the MLA attention's gated
     * output, the same two buffers as ActFP8 so their fp8 output projections read their codes.
     * `ffn8` is the dense layer's gated product for the MlpFP8 form. */
    ActFP8 f_act{}, o_act{}, out_act{}, ffn8{};
    rad_buf f_gu = 0, f_ff = 0, f_egu = 0, f_eff = 0, f_eff_q = 0, f_eff_s = 0, f_edn = 0,
    f_sgu = 0, f_sff = 0, f_sff_q = 0, f_sff_s = 0, f_sout = 0,
            f_sgate = 0;
    rad_buf r_logits = 0, r_ids = 0, r_ew = 0, r_eoff = 0, r_ecnt = 0, r_sorted = 0, r_inv = 0;
    rad_weight token = 0, head = 0, final_gain = 0;
    rad_op embed = 0, norm = 0, gather = 0, head_op = 0, add = 0;
};

static std::unique_ptr<Model> models[MAX_RANKS];
/* The arena sizing declares run in parallel threads, one per level: the scratch they write is
 * per-thread (qwen4's pattern). */
static thread_local Model probe_model;

static int64_t cfg(const RadModelMeta* m, const char* key, int64_t fallback) {
    char nested[160];
    std::snprintf(nested, sizeof nested, "text_config.%s", key);
    return rad_meta_geti(m, key, rad_meta_geti(m, nested, fallback));
}

/* ------------------------------------------------------------------ buffers */
static int stream_buffers(RadBuilder* b, Model& m) {
    auto& g = m.g;
    auto& nm = m.nm;
    const int64_t T = g.max_tok;
    m.x           = decl_b(b, nm.f("x"), RAD_BF16, { T, kEmb });
    m.h           = decl_b(b, nm.f("h"), RAD_BF16, { T, kEmb });
    m.attn_out    = decl_b(b, nm.f("attn_out"), RAD_BF16, { T, kEmb });
    m.logits      = decl_b(b, nm.f("logits"), RAD_F32, { g.max_logit_rows, g.n_vocab });
    m.logit_input = decl_b(b, nm.f("logit_input"), RAD_BF16, { g.max_logit_rows, kEmb });
    RAD_ARCH_TRY(rad_declare_logits(b, m.logits));
    /* KDA wires. */
    m.k_qkv  = decl_b(b, nm.f("k_qkv"), RAD_BF16, { T, 3 * kKdaW });
    m.k_conv = decl_b(b, nm.f("k_conv"), RAD_BF16, { T, 3 * kKdaW });
    m.k_a    = decl_b(b, nm.f("k_a"), RAD_BF16, { T, kKdaW });
    m.k_beta = decl_b(b, nm.f("k_beta"), RAD_BF16, { T, kKdaHeads });
    m.k_gate = decl_b(b, nm.f("k_gate"), RAD_BF16, { T, kKdaW });
    m.k_out  = decl_b(b, nm.f("k_out"), RAD_BF16, { T, kKdaW });
    /* MLA wires. */
    m.m_qa   = decl_b(b, nm.f("m_qa"), RAD_BF16, { T, 256 });
    m.m_q    = decl_b(b, nm.f("m_q"), RAD_BF16, { T, kMlaHeads * kMlaQHead });
    m.m_qrot = decl_b(b, nm.f("m_qrot"), RAD_BF16, { T, kMlaHeads, kMlaRope });
    m.m_kvr  = decl_b(b, nm.f("m_kvr"), RAD_BF16, { T, kMlaKV });
    m.m_ql   = decl_b(b, nm.f("m_ql"), RAD_BF16, { T, kMlaHeads, kMlaLatent });
    m.m_al   = decl_b(b, nm.f("m_al"), RAD_BF16, { T, kMlaHeads, kMlaLatent });
    m.m_gate = decl_b(b, nm.f("m_gate"), RAD_BF16, { T, kMlaHeads });
    m.m_out  = decl_b(b, nm.f("m_out"), RAD_BF16, { T, kMlaHeads * kMlaNope });
    /* FFN wires. */
    m.f_gu    = decl_b(b, nm.f("f_gu"), RAD_BF16, { T, 2 * kDenseFF });
    m.f_ff    = decl_b(b, nm.f("f_ff"), RAD_BF16, { T, kDenseFF });
    m.f_egu   = decl_b(b, nm.f("f_egu"), RAD_BF16, { T * kMoeTopK, 2 * kMoeFF });
    m.f_eff   = decl_b(b, nm.f("f_eff"), RAD_BF16, { T * kMoeTopK, kMoeFF });
    /* The gated product's E4M3 codes and scales: one plane shared by every MoE layer (the
     * per-layer wires all point at it), since the down GEMM of the w4 experts reads the codes. */
    m.f_eff_q = decl_b(b, nm.f("f_eff.q"), RAD_F8E4M3, { T * kMoeTopK, kMoeFF });
    m.f_eff_s = decl_b(b, nm.f("f_eff.s"), RAD_F32, { T * kMoeTopK, fp8_blocks(kMoeFF) });
    m.f_edn   = decl_b(b, nm.f("f_edn"), RAD_BF16, { T * kMoeTopK, kEmb });
    m.f_sgu   = decl_b(b, nm.f("f_sgu"), RAD_BF16, { T, 2 * kMoeFF });
    m.f_sff   = decl_b(b, nm.f("f_sff"), RAD_BF16, { T, kMoeFF });
    /* The shared arm is bf16, but its gated quantiser's check wants the code pair declared. */
    m.f_sff_q = decl_b(b, nm.f("f_sff.q"), RAD_F8E4M3, { T, kMoeFF });
    m.f_sff_s = decl_b(b, nm.f("f_sff.s"), RAD_F32, { T, fp8_blocks(kMoeFF) });
    m.f_sout  = decl_b(b, nm.f("f_sout"), RAD_BF16, { T, kEmb });
    m.f_sgate = decl_b(b, nm.f("f_sgate"), RAD_BF16, { T, 1 });
    m.r_logits = decl_b(b, nm.f("r_logits"), RAD_F32, { T, kMoeExpert });
    m.r_ids    = decl_b(b, nm.f("r_ids"), RAD_I32, { T, kMoeTopK });
    m.r_ew     = decl_b(b, nm.f("r_ew"), RAD_F32, { T, kMoeTopK });
    m.r_eoff   = decl_b(b, nm.f("r_eoff"), RAD_I32, { kMoeExpert + 1 });
    m.r_ecnt   = decl_b(b, nm.f("r_ecnt"), RAD_I32, { kMoeExpert });
    m.r_sorted = decl_b(b, nm.f("r_sorted"), RAD_I32, { T * kMoeTopK });
    m.r_inv    = decl_b(b, nm.f("r_inv"), RAD_I32, { T * kMoeTopK });
    return m.x && m.h && m.logits ? RAD_OK : RAD_E_INVAL;
}
static int kv_groups(RadBuilder* b, Model& m) {
    auto& nm = m.nm;
    RadKVGroupDecl d{};
    d.kind = RAD_KV_LINEAR;
    d.dtype = RAD_F32;
    d.n_head_kv = kKdaHeads;
    d.state_dim[0] = d.state_dim[1] = kKdaDim;
    m.kda_state = rad_decl_kv_group(b, nm.f("kv_kda"), &d);
    d = {};
    d.kind = RAD_KV_CONV;
    d.dtype = RAD_BF16;
    d.n_head_kv = 1;
    d.head_dim = 3 * kKdaW;
    d.conv_width = kKdaConv;
    m.kda_conv = rad_decl_kv_group(b, nm.f("kv_kda_conv"), &d);
    d = {};
    d.kind = RAD_KV_FULL;
    d.dtype = RAD_BF16;
    d.n_head_kv = 1;
    d.head_dim = kMlaKV;
    m.mla_kv = rad_decl_kv_group(b, nm.f("kv_mla"), &d);
    return m.kda_state && m.kda_conv && m.mla_kv ? RAD_OK : RAD_E_INVAL;
}

/* ------------------------------------------------------------------ one layer */
/* A bf16 linear from the normed input to one of the layer's wires. */
static int proj_op(RadBuilder* b, Model& m, Layer& lay, Names& nm, int l, const char* wn,
                   const char* ck, int64_t out, rad_buf dst, rad_op& op, rad_weight& wout) {
    const auto& g = m.g;
    RAD_ARCH_TRY(map_copy(b, wn, nm.ckpt(ck, l)));
    auto w = wout = decl_w(b, wn, RAD_BF16, { out, kEmb }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_ROW,
                           grp_layer(l));
    op = rw(b,
            RAD_OP(b, "gemm_nt",
                   RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("N", out), RAD_INT("K", kEmb),
                              RAD_STR("dtype", "bf16")),
                   RAD_WEIGHTS(w)),
            { m.h }, { dst });
    return (w && op) ? RAD_OK : RAD_E_INVAL;
}
static int kda_layer(RadBuilder* b, Model& m, Layer& lay, Names& nm, int l) {
    const auto& g = m.g;
    /* The q|k|v fusion: the checkpoint's three projections as one gemm. The probe reads the
     * fused weight's encoding from the container; layer 0's result is the container's signal for
     * the rest of the graph (block fp8 versus bf16). */
    const char* q = nm.ckpt("model.layers.%d.attention.q_proj.weight", l);
    const char* k = nm.ckpt("model.layers.%d.attention.k_proj.weight", l);
    const char* v = nm.ckpt("model.layers.%d.attention.v_proj.weight", l);
    const char* qb = nm.f("blk.%d.kda_qkv", l);
    RAD_ARCH_TRY(lay.l_qkv.probe(b, nm, g, qb, { q, k, v }));
    if (l == 0) {
        m.fp8 = !lay.l_qkv.reads_x;
        /* The output projections' inputs, in every container: the bf16 linears read the bf16
         * plane, the quantised ones the codes. The code pair only exists in a quantised
         * container (a bf16 trunk declares no E4M3 plane). */
        m.o_act.x   = m.k_out;
        m.out_act.x = m.m_out;
        if (m.fp8) {
            RAD_ARCH_TRY(m.o_act.declare_qs(b, nm, g, "k_out", kKdaW));
            RAD_ARCH_TRY(m.out_act.declare_qs(b, nm, g, "m_out", kMlaHeads * kMlaNope));
        }
    }
    RAD_ARCH_TRY(lay.l_qkv.declare(b, nm, g, qb, 3 * kKdaW, kEmb, RAD_SHARD_ROW, grp_layer(l),
                                   { q, k, v }, m.f_act, m.k_qkv, 0,
                                   { kKdaW, kKdaW, kKdaW }, 0, 0, {}));
    const char* fsrc = nm.ckpt("model.layers.%d.attention.f_proj.weight", l);
    RAD_ARCH_TRY(lay.l_f.probe(b, nm, g, nm.f("blk.%d.kda_f", l), { fsrc }));
    RAD_ARCH_TRY(lay.l_f.declare(b, nm, g, nm.f("blk.%d.kda_f", l), kKdaW, kEmb, RAD_SHARD_ROW,
                                 grp_layer(l), { fsrc }, m.f_act, m.k_a, 0, {}, 0, 0, {}));
    const char* bsrc = nm.ckpt("model.layers.%d.attention.b_proj.weight", l);
    RAD_ARCH_TRY(lay.l_b.probe(b, nm, g, nm.f("blk.%d.kda_beta", l), { bsrc }));
    RAD_ARCH_TRY(lay.l_b.declare(b, nm, g, nm.f("blk.%d.kda_beta", l), kKdaHeads, kEmb,
                                 RAD_SHARD_ROW, grp_layer(l), { bsrc }, m.f_act, m.k_beta, 0,
                                 {}, 0, 0, {}));
    const char* gsrc = nm.ckpt("model.layers.%d.attention.g_proj.weight", l);
    RAD_ARCH_TRY(lay.l_g.probe(b, nm, g, nm.f("blk.%d.kda_g", l), { gsrc }));
    RAD_ARCH_TRY(lay.l_g.declare(b, nm, g, nm.f("blk.%d.kda_g", l), kKdaW, kEmb, RAD_SHARD_ROW,
                                 grp_layer(l), { gsrc }, m.f_act, m.k_gate, 0, {}, 0, 0, {}));
    KdaState::Config kc;
    kc.heads = kKdaHeads;
    kc.dim = kKdaDim;
    kc.width = kKdaConv;
    kc.lower = kKdaLower;
    KdaState::Wire kw{ m.k_qkv, m.k_conv, m.k_a, m.k_beta, m.k_gate, m.k_out };
    KdaState::Src ks{ nm.ckpt("model.layers.%d.attention.q_conv1d.weight", l),
                      nm.ckpt("model.layers.%d.attention.k_conv1d.weight", l),
                      nm.ckpt("model.layers.%d.attention.v_conv1d.weight", l),
                      nm.ckpt("model.layers.%d.attention.A_log", l),
                      nm.ckpt("model.layers.%d.attention.dt_bias", l),
                      nm.ckpt("model.layers.%d.attention.o_norm.weight", l) };
    RAD_ARCH_TRY(lay.kda.declare(b, nm, g, l, m.kda_state, m.kda_conv, kc, kw, ks));
    const char* osrc = nm.ckpt("model.layers.%d.attention.o_proj.weight", l);
    RAD_ARCH_TRY(lay.l_o.probe(b, nm, g, nm.f("blk.%d.kda_o", l), { osrc }));
    RAD_ARCH_TRY(lay.l_o.declare(b, nm, g, nm.f("blk.%d.kda_o", l), kEmb, kKdaW, RAD_SHARD_COL,
                                 grp_layer(l), { osrc }, m.o_act, m.attn_out, 0, {}, 0, 0, {}));
    if (m.fp8)
        RAD_ARCH_TRY(lay.nq_o.declare(b, g, m.o_act, kKdaW));
    return RAD_OK;
}
/* Eight 128-row pieces of one source, step 256 rows: one half (K or V) of the per-head
 * interleaved kv_b_proj. Two calls per declared name cover the sixteen heads; the builder
 * extends successive ROWS maps in call order. */
static int map_rows8(RadBuilder* b, const char* declared, const char* src, int first0, int64_t rows) {
    RadNameMap m = map_base(declared, RAD_MAP_ROWS);
    for (int i = 0; i < 8; ++i) {
        m.src[i]       = src;
        m.src_index[i] = first0 + i * (2 * kMlaNope);
        m.src_rows[i]  = rows;
    }
    m.n_src = 8;
    return rad_decl_name_map(b, &m);
}

static int mla_layer(RadBuilder* b, Model& m, Layer& lay, Names& nm, int l) {
    const auto& g = m.g;
    RAD_ARCH_TRY(proj_op(b, m, lay, nm, l, nm.f("blk.%d.mla_qa.weight", l),
                         "model.layers.%d.attention.q_a_proj.weight", 256, m.m_qa, lay.op_qa, lay.w_qa));
    const char* qn = nm.f("blk.%d.mla_qa_norm.weight", l);
    RAD_ARCH_TRY(map_copy(b, qn, nm.ckpt("model.layers.%d.attention.q_a_layernorm.weight", l)));
    auto w_qn = lay.w_qa_norm = decl_w(b, qn, RAD_F32, { 256 }, RAD_ACCESS_PER_TOKEN,
                                       RAD_SHARD_NONE, grp_layer(l));
    lay.op_qa_norm = rw(b,
                        RAD_OP(b, "rmsnorm",
                               RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", 256),
                                          RAD_F64("eps", g.eps), RAD_F64("wadd", 0.0),
                                          RAD_STR("dtype", "bf16")),
                               RAD_WEIGHTS(w_qn)),
                        { m.m_qa }, { m.m_qa });
    if (!w_qn || !lay.op_qa_norm) return RAD_E_INVAL;
    lay.w_qb = 0;
    RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.mla_qb.weight", l),
                          nm.ckpt("model.layers.%d.attention.q_b_proj.weight", l)));
    lay.w_qb = decl_w(b, nm.f("blk.%d.mla_qb.weight", l), RAD_BF16,
                      { kMlaHeads * kMlaQHead, 256 }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_ROW,
                      grp_layer(l));
    lay.op_qb = rw(b,
                   RAD_OP(b, "gemm_nt",
                          RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok),
                                     RAD_INT("N", kMlaHeads * kMlaQHead), RAD_INT("K", 256),
                                     RAD_STR("dtype", "bf16")),
                          RAD_WEIGHTS(lay.w_qb)),
                   { m.m_qa }, { m.m_q });
    if (!lay.w_qb || !lay.op_qb) return RAD_E_INVAL;
    /* The rope half of the query, compacted out of the fused q_b output and rotated. */
    lay.op_slice_rot = rw(b,
                          RAD_OP(b, "head_slice",
                                 RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok),
                                           RAD_INT("heads", kMlaHeads),
                                           RAD_INT("pitch", kMlaQHead), RAD_INT("offset", kMlaNope),
                                           RAD_INT("width", kMlaRope), RAD_STR("dtype", "bf16")),
                                 RAD_NOWEIGHTS),
                          { m.m_q }, { m.m_qrot });
    lay.op_rope_q =
        rw(b,
           RAD_OP(b, "rope",
                  RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("head_dim", kMlaRope),
                             RAD_INT("n_head", kMlaHeads), RAD_INT("n_head_kv", 0),
                             RAD_F64("theta", g.theta), RAD_F64("scale", 1.0),
                             RAD_STR("mode", "gptj"), RAD_INT("rotary_dim", kMlaRope)),
                  RAD_NOWEIGHTS),
           { m.m_qrot }, { m.m_qrot });
    RAD_ARCH_TRY(proj_op(b, m, lay, nm, l, nm.f("blk.%d.mla_kva.weight", l),
                         "model.layers.%d.attention.kv_a_proj_with_mqa.weight", kMlaKV, m.m_kvr,
                         lay.op_kva, lay.w_kva));
    lay.op_rope_k =
        rw(b,
           RAD_OP(b, "rope",
                  RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("head_dim", kMlaRope),
                             RAD_INT("n_head", 1), RAD_INT("n_head_kv", 0),
                             RAD_F64("theta", g.theta), RAD_F64("scale", 1.0),
                             RAD_STR("mode", "gptj"), RAD_INT("rotary_dim", kMlaRope)),
                  RAD_NOWEIGHTS),
           { m.m_kvr }, { m.m_kvr });
    const char* kn = nm.f("blk.%d.mla_kva_norm.weight", l);
    RAD_ARCH_TRY(map_copy(b, kn, nm.ckpt("model.layers.%d.attention.kv_a_layernorm.weight", l)));
    auto w_kn = lay.w_kva_norm = decl_w(b, kn, RAD_F32, { kMlaLatent }, RAD_ACCESS_PER_TOKEN,
                                        RAD_SHARD_NONE, grp_layer(l));
    lay.op_kva_norm = rw(b,
                         RAD_OP(b, "rmsnorm",
                                RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok),
                                           RAD_INT("n", kMlaLatent), RAD_F64("eps", g.eps),
                                           RAD_F64("wadd", 0.0), RAD_STR("dtype", "bf16")),
                                RAD_WEIGHTS(w_kn)),
                         { m.m_kvr }, { m.m_kvr });
    if (!w_kn || !lay.op_kva_norm) return RAD_E_INVAL;
    /* The absorbed latent attention. The checkpoint's kv_b_proj [2 * heads * head_dim, latent]
     * is per-head interleaved (HF's bailing_hybrid expand_kv: view (H, head_dim + v_head_dim)
     * then split): head h's K_nope block is rows [2 * head_dim * h, 2 * head_dim * h + head_dim)
     * and its V block the next head_dim rows. mla_project's split form reads head-major 2-D,
     * so the interleave is undone at conversion: sixteen 128-row pieces each, two ROWS maps
     * apiece (the builder extends successive ROWS maps for one name in call order). */
    const char* kvb = nm.ckpt("model.layers.%d.attention.kv_b_proj.weight", l);
    RAD_ARCH_TRY(map_rows8(b, nm.f("blk.%d.attn_k_b.weight", l), kvb, 0, kMlaNope));
    RAD_ARCH_TRY(map_rows8(b, nm.f("blk.%d.attn_k_b.weight", l), kvb, 8 * 2 * kMlaNope, kMlaNope));
    RAD_ARCH_TRY(map_rows8(b, nm.f("blk.%d.attn_v_b.weight", l), kvb, kMlaNope, kMlaNope));
    RAD_ARCH_TRY(map_rows8(b, nm.f("blk.%d.attn_v_b.weight", l), kvb,
                           8 * 2 * kMlaNope + kMlaNope, kMlaNope));
    lay.w_wk = decl_w(b, nm.f("blk.%d.attn_k_b.weight", l), RAD_BF16,
                      { kMlaHeads * kMlaNope, kMlaLatent }, RAD_ACCESS_PER_TOKEN,
                      RAD_SHARD_NONE, grp_layer(l));
    lay.w_wv = decl_w(b, nm.f("blk.%d.attn_v_b.weight", l), RAD_BF16,
                      { kMlaHeads * kMlaNope, kMlaLatent }, RAD_ACCESS_PER_TOKEN,
                      RAD_SHARD_NONE, grp_layer(l));
    if (!lay.w_wk || !lay.w_wv) return RAD_E_INVAL;
    RAD_ARCH_TRY(rad_bind_layer_kv(b, l, m.mla_kv));
    /* The attention before the store: the block size is derived from it. */
    lay.op_attn = rw(b,
                     RAD_OP(b, "mla_full_attn",
                            RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok),
                                      RAD_INT("latent_dim", kMlaLatent),
                                      RAD_INT("rope_dim", kMlaRope), RAD_INT("heads", kMlaHeads),
                                      RAD_INT("block_size", 4), RAD_INT("seqs", g.max_seqs),
                                      /* Ling scales by qk_head_dim^-1/2 over the full 128 + 64 query, not the latent half alone. */
                                      RAD_F64("scale", 1.0 / std::sqrt((double)kMlaQHead)),
                                      RAD_STR("dtype", "bf16")),
                            RAD_NOWEIGHTS),
                     { m.m_ql, m.m_qrot }, { m.m_al });
    if (!lay.op_attn) return RAD_E_INVAL;
    lay.op_store = rw(b,
                      RAD_OP(b, "kv_store",
                             RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok),
                                       RAD_INT("head_dim", kMlaKV), RAD_INT("n_head_kv", 1),
                                       RAD_INT("block_size", rad_kv_block_size(b, m.mla_kv)),
                                       RAD_STR("kv_dtype", "bf16")),
                             RAD_NOWEIGHTS),
                      { m.m_kvr }, {});
    /* All sixteen heads in one call over the released 3-D stacks; the absorb reads the query's
     * nope run at its pitch out of the fused q_b output. */
    auto project = [&](const char* mode, rad_buf xs, rad_buf ys) {
        return rw(b,
                  RAD_OP(b, "mla_project",
                         RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("heads", kMlaHeads),
                                   RAD_INT("head_dim", kMlaNope),
                                   RAD_INT("latent_dim", kMlaLatent), RAD_STR("mode", mode),
                                   RAD_INT("pitch", mode[0] == 'a' ? kMlaQHead : 0),
                                   RAD_INT("split", 1), RAD_STR("dtype", "bf16")),
                         RAD_WEIGHTS(lay.w_wk, lay.w_wv)),
                  { xs }, { ys });
    };
    lay.op_absorb = project("absorb", m.m_q, m.m_ql);
    lay.op_expand = project("expand", m.m_al, m.m_out);
    if (!lay.op_absorb || !lay.op_expand) return RAD_E_INVAL;
    RAD_ARCH_TRY(proj_op(b, m, lay, nm, l, nm.f("blk.%d.mla_gate.weight", l),
                         "model.layers.%d.attention.g_proj.weight", kMlaHeads, m.m_gate,
                         lay.op_gate, lay.w_gate));
    lay.op_gate_mul = rw(b,
                         RAD_OP(b, "attn_gate",
                                RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok),
                                          RAD_INT("heads", kMlaHeads),
                                          RAD_INT("width", kMlaNope), RAD_STR("dtype", "bf16")),
                                RAD_NOWEIGHTS),
                         { m.m_out, m.m_gate }, { m.m_out });
    /* The output dense: block fp8 in the fp8 release, bf16 otherwise; the input is the gated
     * attention output (out_act), quantised by the release the same way as every other linear. */
    const char* dsrc = nm.ckpt("model.layers.%d.attention.dense.weight", l);
    RAD_ARCH_TRY(lay.l_dense.probe(b, nm, g, nm.f("blk.%d.mla_dense", l), { dsrc }));
    RAD_ARCH_TRY(lay.l_dense.declare(b, nm, g, nm.f("blk.%d.mla_dense", l), kEmb,
                                     kMlaHeads * kMlaNope, RAD_SHARD_COL, grp_layer(l), { dsrc },
                                     m.out_act, m.attn_out, 0, {}, 0, 0, {}));
    if (m.fp8)
        RAD_ARCH_TRY(lay.nq_out.declare(b, g, m.out_act, kMlaHeads * kMlaNope));
    return RAD_OK;
}
static int ffn_layer(RadBuilder* b, Model& m, Layer& lay, Names& nm, int l) {
    const auto& g = m.g;
    if (lay.dense) {
        const char* norm = nm.ckpt("model.layers.%d.post_attention_layernorm.weight", l);
        const char* gate = nm.ckpt("model.layers.%d.mlp.gate_proj.weight", l);
        const char* up   = nm.ckpt("model.layers.%d.mlp.up_proj.weight", l);
        const char* down = nm.ckpt("model.layers.%d.mlp.down_proj.weight", l);
        if (m.fp8) {
            /* Block fp8: the block's fused norm and quantiser writes f_act, the gate and down
             * read their codes, and the gated product's bf16 plane is never written (the down
             * reads only the E4M3 pair). */
            m.ffn8.x = m.f_ff;
            RAD_ARCH_TRY(m.ffn8.declare_qs(b, nm, g, "dense_ffn", kDenseFF));
            MlpFP8::Wire fw8{ m.x, m.f_act, m.f_gu, m.ffn8 };
            MlpFP8::Src fs8{ norm, gate, up, down };
            RAD_ARCH_TRY(lay.ff8.declare(b, nm, g, l, fw8, fs8));
            return RAD_OK;
        }
        MlpBF16::Wire fw{ m.x, m.f_act.x, m.f_gu, m.f_ff };
        MlpBF16::Src fs{ norm, gate, up, down };
        RAD_ARCH_TRY(lay.ff.declare(b, nm, g, l, fw, fs));
        return RAD_OK;
    }
    MoeFP8::Wire mw{};
    mw.x = m.x;
    /* The whole ActFP8, not just the bf16 plane: the w4 expert GEMMs read the normalised input's
     * E4M3 codes, which nq_h (the fused ffn-norm + quantiser) writes from this wire. */
    mw.h = m.f_act;
    mw.logits = m.r_logits;
    mw.ids = m.r_ids;
    mw.ew = m.r_ew;
    mw.eoff = m.r_eoff;
    mw.ecnt = m.r_ecnt;
    mw.sorted = m.r_sorted;
    mw.inv = m.r_inv;
    mw.egu = m.f_egu;
    mw.eff.x  = m.f_eff;
    mw.eff.q  = m.f_eff_q;
    mw.eff.s  = m.f_eff_s;
    mw.edn = m.f_edn;
    mw.sgu = m.f_sgu;
    /* The shared arm takes the container's form: bf16 end to end in the bf16 release, block fp8
     * in the fp8 one (the block's probe picks it); the code pair is declared in both, the gated
     * quantiser checks for it and the fp8 down projection reads it. */
    mw.sff.x = m.f_sff;
    mw.sff.q = m.f_sff_q;
    mw.sff.s = m.f_sff_s;
    mw.sout = m.f_sout;
    mw.sgate = m.f_sgate;
    MoeFP8::Src ms;
    ms.norm = nm.ckpt("model.layers.%d.post_attention_layernorm.weight", l);
    ms.router = nm.ckpt("model.layers.%d.mlp.gate.weight", l);
    ms.router_bias = nm.ckpt("model.layers.%d.mlp.gate.expert_bias", l);
    /* Per-expert tensors `mlp.experts.<e>.{gate,up,down}_proj.weight`; the block's probe picks
     * the form from the first expert. */
    ms.experts = nm.ckpt("model.layers.%d.mlp.experts", l);
    ms.shared = nm.ckpt("model.layers.%d.mlp.shared_experts", l);
    ms.cfg.n_expert = ms.cfg.n_expert_all = kMoeExpert;
    ms.cfg.top_k = kMoeTopK;
    ms.cfg.n_ff_exp = ms.cfg.n_ff_shared = kMoeFF;
    ms.cfg.rows = g.max_tok;
    ms.cfg.sigmoid_router = 1;
    ms.cfg.n_group = kMoeGroup;
    ms.cfg.topk_group = kMoeTopGroup;
    ms.cfg.route_scale = kRouteScale;
    ms.cfg.shared_ungated = 1;
    ms.cfg.router_fuse = 1;
    ms.cfg.expert_mx = 1;  /* OCP MXFP4 experts: e2m1 codes, e8m0 scale per 32 of K */
    RAD_ARCH_TRY(MoeFP8::probe(b, nm, l, ms, &ms.cfg));
    RAD_ARCH_TRY(lay.moe.declare(b, nm, g, l, mw, ms, false, true));
    return RAD_OK;
}
static int layer(RadBuilder* b, Model& m, Layer& lay, Names& nm, int l) {
    const auto& g = m.g;
    lay.mla   = (l + 1) % 4 == 0;
    lay.dense = l == 0;
    const char* nn = nm.f("blk.%d.attn_norm.weight", l);
    RAD_ARCH_TRY(map_copy(b, nn, nm.ckpt("model.layers.%d.input_layernorm.weight", l)));
    const auto gain = lay.w_norm_in = decl_w(b, nn, RAD_F32, { kEmb }, RAD_ACCESS_PER_TOKEN,
                                              RAD_SHARD_NONE, grp_layer(l));
    if (lay.mla) {
        /* The MLA projections stay bf16 in both containers: the plain norm writes the bf16 plane. */
        lay.op_norm_in = rw(b,
                            RAD_OP(b, "rmsnorm",
                                   RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", kEmb),
                                              RAD_F64("eps", g.eps), RAD_F64("wadd", 0.0),
                                              RAD_STR("dtype", "bf16")),
                                   RAD_WEIGHTS(gain)),
                            { m.x }, { m.h });
        if (!lay.op_norm_in) return RAD_E_INVAL;
        RAD_ARCH_TRY(mla_layer(b, m, lay, nm, l));
    } else {
        RAD_ARCH_TRY(kda_layer(b, m, lay, nm, l));  /* sets m.fp8 at l == 0 */
        if (m.fp8) {
            /* Fused norm and quantiser: the KDA linears read f_act's E4M3 pair, which this writes
             * beside the bf16 plane the beta projection and the KDA state read. */
            /* Six positional slots (x, residual, gain, codes, scale, bf16); the residual is
             * absent and issued as RAD_NONE, as NormQuantFP8 does. The declare sets name only
             * the buffers for liveness. */
            lay.op_norm_q = rw(b,
                               RAD_OP(b, "rmsnorm_quant_fp8",
                                      RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", kEmb),
                                                 RAD_F64("eps", g.eps),
                                                 RAD_INT("group", RAD_FP8_BLOCK),
                                                 RAD_STR("dtype", "bf16"), RAD_F64("wadd", 0.0)),
                                      RAD_WEIGHTS(gain)),
                               { m.x }, { m.f_act.q, m.f_act.s, m.h });
            if (!lay.op_norm_q) return RAD_E_INVAL;
        } else {
            lay.op_norm_in = rw(b,
                                RAD_OP(b, "rmsnorm",
                                       RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", kEmb),
                                                  RAD_F64("eps", g.eps), RAD_F64("wadd", 0.0),
                                                  RAD_STR("dtype", "bf16")),
                                       RAD_WEIGHTS(gain)),
                                { m.x }, { m.h });
            if (!lay.op_norm_in) return RAD_E_INVAL;
        }
    }
    return ffn_layer(b, m, lay, nm, l);
}

/* ------------------------------------------------------------------ declare */
static int geometry(Geom& g, const RadModelMeta* meta, const RadBuildCtx* ctx) {
    g.n_layer = kLayers;
    g.n_embd  = kEmb;
    g.head_dim = kKdaDim;
    g.n_head_all = g.n_head_kv_all = kKdaHeads;
    g.n_head = g.n_head_kv = kKdaHeads;
    g.n_ff_all = kDenseFF;
    g.n_ff = kDenseFF;
    g.n_vocab_all = kVocab;
    g.n_vocab = kVocab;
    g.vocab_off = 0;
    g.rank = 0;
    g.world = 1;
    g.max_tok = ctx->max_tok;
    g.max_ctx = ctx->max_ctx;
    g.max_seqs = ctx->max_seqs;
    g.max_spec = ctx->max_spec;
    g.max_logit_rows = std::min<int64_t>(g.max_tok, g.max_seqs);
    if (ctx->max_out_rows > g.max_logit_rows) g.max_logit_rows = ctx->max_out_rows;
    g.eps = meta->rms_eps;
    /* The checkpoint's rope_theta (Ling: 6000000), not the 10000-era default: the six
     * MLA layers rotate their rope halves with it (the KDA layers take no rotary). */
    g.theta = (meta->rope_theta > 0.f) ? meta->rope_theta : (float)kRopeTheta;
    return g.max_tok < 1 || g.max_ctx < 1 || g.max_seqs < 1 || g.eps <= 0 ? RAD_E_INVAL : RAD_OK;
}
static int declare(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx) {
    if (!b || !meta || !ctx || ctx->is_draft || ctx->rank != 0) return RAD_E_INVAL;
    if (ctx->world_size > 1) {
        fprintf(stderr, "radiance: bailingmoe_v3: --tp %d; this plugin is built for one rank\n",
                ctx->world_size);
        return RAD_E_UNSUPPORTED;
    }
    const struct {
        const char* what;
        int64_t     got, want;
    } shape[] = { { "hidden_size", meta->n_embd, kEmb },
                  { "num_hidden_layers", meta->n_layers, kLayers },
                  { "vocab_size", meta->n_vocab, kVocab },
                  { "n_routed_experts",
                    cfg(meta, "n_routed_experts", cfg(meta, "num_experts", 0)), kMoeExpert },
                  { "moe_intermediate_size", cfg(meta, "moe_intermediate_size", 0), kMoeFF },
                  { "first_k_dense_replace", cfg(meta, "first_k_dense_replace", 0), 1 },
                  { "moe_topk_group",
                    cfg(meta, "moe_topk_group", cfg(meta, "topk_group", 0)), kMoeTopGroup },
                  { "n_group", cfg(meta, "n_group", 0), kMoeGroup } };
    for (const auto& s : shape)
        if (s.got != s.want) {
            fprintf(stderr, "radiance: bailingmoe_v3: the checkpoint's %s is %lld; this plugin "
                            "serves the Ling 3.0 tiny geometry, where it is %lld\n",
                    s.what, (long long)s.got, (long long)s.want);
            return RAD_E_UNSUPPORTED;
        }
    if (ctx->kv_dtype && ctx->kv_dtype != RAD_BF16) {
        fprintf(stderr, "radiance: bailingmoe_v3: --kv-cache-dtype %s; the KDA and MLA caches "
                        "are bf16, so run it with --kv-cache-dtype bf16\n",
                rad_dtype_name(ctx->kv_dtype));
        return RAD_E_UNSUPPORTED;
    }
    Model* slot;
    if (ctx->shape_probe) {
        probe_model = Model{};
        slot = &probe_model;
    } else {
        models[ctx->rank] = std::make_unique<Model>();
        slot = models[ctx->rank].get();
    }
    Model& m = *slot;
    auto& g = m.g;
    m.nm = Names(ctx->scope);
    auto& nm = m.nm;
    RAD_ARCH_TRY(geometry(g, meta, ctx));
    RAD_ARCH_TRY(stream_buffers(b, m));
    /* The normalised stream as an ActFP8: the bf16 plane is the `h` buffer the attention reads,
     * and declare_qs adds the E4M3 codes and scales the w4 expert GEMMs read. */
    m.f_act.x = m.h;
    RAD_ARCH_TRY(m.f_act.declare_qs(b, nm, g, "normalized", kEmb));
    RAD_ARCH_TRY(kv_groups(b, m));
    RAD_ARCH_TRY(map_copy(b, nm.f("token_embd.weight"), nm.ckpt("model.word_embeddings.weight")));
    RAD_ARCH_TRY(map_copy(b, nm.f("output.weight"), nm.ckpt("lm_head.weight")));
    RAD_ARCH_TRY(map_copy(b, nm.f("output_norm.weight"), nm.ckpt("model.norm.weight")));
    m.token = decl_w(b, nm.f("token_embd.weight"), RAD_BF16, { g.n_vocab, kEmb },
                     RAD_ACCESS_VOCAB, RAD_SHARD_ROW, grp_model());
    m.head = decl_w(b, nm.f("output.weight"), RAD_BF16, { g.n_vocab, kEmb }, RAD_ACCESS_VOCAB,
                    RAD_SHARD_ROW, grp_model());
    m.final_gain = decl_w(b, nm.f("output_norm.weight"), RAD_F32, { kEmb }, RAD_ACCESS_PER_TOKEN,
                          RAD_SHARD_NONE, grp_model());
    m.embed = rw(b,
                 RAD_OP(b, "embed_lookup",
                        RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n_embd", kEmb),
                                   RAD_INT("n_vocab", g.n_vocab), RAD_STR("dtype", "bf16"),
                                   RAD_INT("vocab_offset", 0)),
                        RAD_WEIGHTS(m.token)),
                 {}, { m.x });
    m.add = rw(b, RAD_OP(b, "add",
                         RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", kEmb),
                                    RAD_STR("dtype", "bf16")),
                         RAD_NOWEIGHTS),
              { m.x, m.attn_out }, { m.x });
    m.layers.resize(kLayers);
    for (int l = 0; l < kLayers; ++l) RAD_ARCH_TRY(layer(b, m, m.layers[l], nm, l));
    m.norm = rw(b, RAD_OP(b, "rmsnorm",
                          RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", kEmb),
                                     RAD_F64("eps", g.eps), RAD_F64("wadd", 0.0),
                                     RAD_STR("dtype", "bf16")),
                          RAD_WEIGHTS(m.final_gain)),
              { m.x }, { m.x });
    m.gather = rw(b,
                  RAD_OP(b, "gather_rows",
                         RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows), RAD_INT("n", kEmb),
                                    RAD_STR("dtype", "bf16")),
                         RAD_NOWEIGHTS),
                  { m.x }, { m.logit_input });
    m.head_op = rw(b,
                   RAD_OP(b, "logits_gemm",
                          RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows),
                                     RAD_INT("n_vocab", g.n_vocab), RAD_INT("n_embd", kEmb),
                                     RAD_STR("dtype", "bf16")),
                          RAD_WEIGHTS(m.head)),
                   { m.logit_input }, { m.logits });
    rad_note(b, "Ling 3.0 tiny: 24 layers, 18 KDA + 6 absorbed MLA, 128-expert top-8 group-limited "
                "routing, one dense layer");
    rad_note(b, "linears are served as stored: the bf16 release runs every projection as a plain "
                "gemm_nt, the fp8 release at fp8a8 (block-scaled fp8, bf16 scale per 128x128 tile) "
                "over each layer's fused norm-quantised stream; the MLA's q_a / q_b / kv_a / kv_b / "
                "g_proj and the KDA beta stay bf16 in both");
    return RAD_OK;
}

/* ------------------------------------------------------------------ step */
static void step(RadCtx* c, const RadBatch* batch) {
    auto& m = *models[rad_rank(c)];
    const int64_t T = batch->n_tok;
    RAD_ISSUE_N(c, m.embed, T, praw(batch->token_ids, RAD_I32, T), RAD_W(m.token), brows(m.x, T));
    for (int i = 0; i < (int)m.layers.size(); ++i) {
        auto& l = m.layers[i];
        if (m.fp8 && !l.mla)
            /* The residual slot is absent: RAD_NONE, positional, as NormQuantFP8 issues it. */
            RAD_ISSUE_N(c, l.op_norm_q, T, brows(m.x, T), RAD_NONE, RAD_W(l.w_norm_in),
                        brows(m.f_act.q, T), brows(m.f_act.s, T), brows(m.h, T));
        else
            RAD_ISSUE(c, l.op_norm_in, brows(m.x, T), RAD_W(l.w_norm_in), brows(m.h, T));
        if (!l.mla) {
            l.l_qkv.step(c, m.f_act, m.k_qkv, T);
            l.l_f.step(c, m.f_act, m.k_a, T);
            l.l_b.step(c, m.f_act, m.k_beta, T);
            l.l_g.step(c, m.f_act, m.k_gate, T);
            l.kda.step(c, batch);
            if (m.fp8) l.nq_o.step(c, T);
            l.l_o.step(c, m.o_act, m.attn_out, T);
        } else {
            RAD_ISSUE(c, l.op_qa, brows(m.h, T), RAD_W(l.w_qa), brows(m.m_qa, T));
            RAD_ISSUE(c, l.op_qa_norm, brows(m.m_qa, T), RAD_W(l.w_qa_norm), brows(m.m_qa, T));
            RAD_ISSUE(c, l.op_qb, brows(m.m_qa, T), RAD_W(l.w_qb), brows(m.m_q, T));
            RAD_ISSUE(c, l.op_slice_rot, brows(m.m_q, T), brows(m.m_qrot, T));
            RAD_ISSUE(c, l.op_rope_q, brows(m.m_qrot, T), praw(batch->positions, RAD_I32, T));
            RAD_ISSUE(c, l.op_kva, brows(m.h, T), RAD_W(l.w_kva), brows(m.m_kvr, T));
            RAD_ISSUE(c, l.op_rope_k, bcol(m.m_kvr, kMlaLatent, kMlaRope, T),
                      praw(batch->positions, RAD_I32, T));
            RAD_ISSUE(c, l.op_kva_norm, bcol(m.m_kvr, 0, kMlaLatent, T),
                      RAD_W(l.w_kva_norm), bcol(m.m_kvr, 0, kMlaLatent, T));
            /* The paged slot is [latent 512 | rope 64], the m_kvr row as released: mla_full_attn
             * reads k[0..512) and k[512..576) off one 576-wide row and never the v half, so both
             * store operands are the whole row (the v half is written but dead). */
            const RadKVGroupBatch* kvb = kv_batch(batch, m.mla_kv);
            RAD_ISSUE(c, l.op_store, brows(m.m_kvr, T), brows(m.m_kvr, T),
                      praw(kvb ? kvb->slot_mapping : nullptr, RAD_I32, T),
                      kv_cache(m.mla_kv, i));
            /* absorb before the attention: mla_full_attn reads m_ql, the buffer
             * mla_project-absorb writes (ops run in issue order on one stream). */
            RAD_ISSUE_N(c, l.op_absorb, T, brows(m.m_q, T), RAD_W(l.w_wk), brows(m.m_ql, T),
                        RAD_W(l.w_wv));
            RAD_ISSUE_N(c, l.op_attn, T, brows(m.m_ql, T), brows(m.m_qrot, T),
                        kv_cache(m.mla_kv, i),
                        praw2(kvb ? kvb->block_table : nullptr, RAD_I32, batch->n_seq,
                              kvb ? kvb->block_table_pitch : 0),
                        praw(batch->cu_seqlens, RAD_I32, batch->n_seq + 1),
                        praw(batch->ctx_lens, RAD_I32, batch->n_seq), brows(m.m_al, T));
            RAD_ISSUE_N(c, l.op_expand, T, brows(m.m_al, T), RAD_W(l.w_wk), brows(m.m_out, T),
                        RAD_W(l.w_wv));
            RAD_ISSUE(c, l.op_gate, brows(m.h, T), RAD_W(l.w_gate), brows(m.m_gate, T));
            RAD_ISSUE(c, l.op_gate_mul, brows(m.m_out, T), brows(m.m_gate, T), brows(m.m_out, T));
            if (m.fp8) l.nq_out.step(c, T);
            l.l_dense.step(c, m.out_act, m.attn_out, T);
        }
        RAD_ISSUE(c, m.add, brows(m.x, T), brows(m.attn_out, T), brows(m.x, T));
        if (l.dense)
            m.fp8 ? l.ff8.step(c, batch) : l.ff.step(c, batch);
        else
            l.moe.step(c, batch);
    }
    RAD_ISSUE_N(c, m.norm, T, brows(m.x, T), RAD_W(m.final_gain), brows(m.x, T));
    if (batch->n_out > 0) {
        RAD_ISSUE_N(c, m.gather, batch->n_out, brows(m.x, T),
                    praw(batch->out_ids, RAD_I32, batch->n_out), brows(m.logit_input, batch->n_out));
        RAD_ISSUE_N(c, m.head_op, batch->n_out, brows(m.logit_input, batch->n_out), RAD_W(m.head),
                    brows(m.logits, batch->n_out));
    }
}

static int probe(const RadModelMeta* meta, RadArchProbe* out) {
    if (!meta || !out) return RAD_E_INVAL;
    out->shape_probe_ok = 1;
    return RAD_OK;
}
} // namespace bailingmoe_v3
#ifndef RAD_ARCH_NO_EXPORTS
/* The quantisation descriptor and the plugin name this registration claims: "" and
 * "bailingmoe_v3" for the unquantised family, the ftype's gguf_ftype_N and "bailingmoe3_gguf"
 * for the GGUF variant that includes this file (as in hyv3, a manual registration, since
 * RAD_ARCH_PLUGIN's #NS stringifies the token the variant has renamed away from). */
#ifndef BAILINGMOE_V3_QUANT
#define BAILINGMOE_V3_QUANT ""
#endif
#ifndef BAILINGMOE_V3_PLUGIN
#define BAILINGMOE_V3_PLUGIN "bailingmoe_v3"
#endif
RAD_ARCH_PROBE(bailingmoe_v3)
/* The checkpoint's canonical id: its config's `model_type` is `bailing_hybrid`, and the engine
 * derives the arch id from it (underscores stripped, core/format/checkpoint.cpp). The GGUF variant
 * re-defines only BAILINGMOE_V3_QUANT, so it inherits the same id and is selected by its
 * `gguf_ftype_N` quant descriptor instead -- one arch name, the source picks the plugin. */
extern "C" const char* rad_arch_id(void) { return "bailinghybrid"; }
extern "C" const char* rad_arch_quant(void) { return BAILINGMOE_V3_QUANT; }
extern "C" int rad_arch_declare(RadBuilder* b, const RadModelMeta* m, const RadBuildCtx* c) {
    return bailingmoe_v3::declare(b, m, c);
}
extern "C" void rad_arch_step(struct RadCtx* c, const struct RadBatch* batch) {
    bailingmoe_v3::step(c, batch);
}
extern "C" uint32_t rad_plugin_abi_version(void) { return RAD_ABI_VERSION; }
extern "C" const RadPluginInfo* rad_plugin_info(void) {
    static const RadPluginInfo info = {
        RAD_PLUGIN_ARCH, BAILINGMOE_V3_PLUGIN, "0.1.0",
        "Ling 3.0 tiny: KDA + absorbed MLA, group-limited 128-expert routing", "" };
    return &info;
}
#endif
