/* gemma4 -- Gemma 4 text decoders (26B-A4B MoE, and the dense members of the family): trunk
 * linears bf16 or block fp8 per weight (see FP8 EXPERTS and the section that follows it), the
 * routed experts bf16 or block fp8, and the DFlash block-diffusion drafter.
 *
 * ============================== THE SHAPE (gemma-4-26B-A4B-it) ==============================
 *
 *   30 layers, hidden 2816, vocab 262144 (tied to the embedding), rms_norm_eps 1e-6
 *   layer_types: five `sliding_attention` then one `full_attention`, five times over
 *     sliding: 16 heads / 8 KV heads x 256, rope theta 1e4 over the whole head, window 1024
 *     full:    16 heads / 2 KV heads x 512, proportional rope theta 1e6 over a quarter of it,
 *              and K is V (`attention_k_eq_v`): there is no v_proj, V is the k projection before
 *              its norm and its rotary
 *   attention scale 1.0 -- the q/k norms carry the temperature; q and k RMS-normed per head with a
 *   gain, v with none
 *   Gemma's sandwich norms, plain gains (x_hat * w, not 1 + w)
 *   the feed-forward is two parallel arms, both reading the same residual:
 *     dense    pre_feedforward_layernorm -> gate|up 2112 (gelu-tanh) -> down
 *              -> post_feedforward_layernorm_1
 *     routed   router over rmsnorm(x) * scale * hidden^-0.5 -> softmax -> top 8 of 128 ->
 *              renormalised -> times per_expert_scale[expert];
 *              pre_feedforward_layernorm_2 -> 128 experts of 704 (gelu-tanh) ->
 *              post_feedforward_layernorm_2
 *     sum -> post_feedforward_layernorm -> residual add
 *   layer_scalar multiplies the residual stream at the end of every layer
 *   embedding scaled by sqrt(hidden) rounded to bf16 (53.0, not 53.066); final norm; tied lm_head;
 *   final_logit_softcapping 30
 *
 * The reference is transformers' modeling_gemma4 (Gemma4TextDecoderLayer, Gemma4TextAttention,
 * Gemma4TextRouter, _compute_proportional_rope_parameters), read at 5.19.
 *
 * ============================== EASY TO GET SUBTLY WRONG ==============================
 *
 *   Proportional rope is not a partial rotary. It rotates the first 64 frequency pairs of a
 *   512-wide head at theta^(-2j/512) (the exponent divides by the head width, and pair j is
 *   channels (j, j + 256)) and leaves the other 192 pairs at frequency zero. `rope` with
 *   rotary_dim 128 would pair (j, j + 64) at theta^(-2j/128), a different function that still
 *   produces fluent text. It is declared as a full-width NeoX rotary whose frequencies past pair
 *   63 are divided by 1e30 (the YaRN blend `rope` already has, with the ramp a step at 63.5..64),
 *   which gives exactly the reference's angles below the step and cos 1, sin ~1e-31 above it. See
 *   decl_full_rope().
 *
 *   V on a full layer is the un-normed, un-rotated k projection, RMS-normed with a unit gain, so
 *   the value norm must read `k` before the key norm writes it (the issue order below).
 *
 *   The router does not read the feed-forward's input. It reads the residual stream through a
 *   gainless norm, times its own `scale` vector, times hidden^-0.5 (one `rmsnorm` with `scale` as
 *   the gain and `mult` the constant), while the experts read pre_feedforward_layernorm_2's output
 *   and the dense arm pre_feedforward_layernorm's.
 *
 *   per_expert_scale multiplies the renormalised weight, after the top-k. It is gathered by expert
 *   id with `embed_lookup` (a 128 x 1 table) and multiplied in with `mul`.
 *
 *   The arms' post-norms are per arm, so under tensor parallel each arm's partial sum is reduced
 *   before its norm. The two partials share one [2T, n_embd] buffer (dense rows first, routed
 *   after), so one all-reduce carries both.
 *
 * ============================== TENSOR PARALLEL ==============================
 *
 * Heads split by rank, o and down by column with an all-reduce, the vocabulary by row. The full
 * layers' two KV heads are replicated past two ranks: at four, ranks {0,1} hold KV head 0 and
 * {2,3} KV head 1, each reading its head's row span of k_proj (rad_arch.h, geom_from). Routed
 * experts are expert-parallel (whole experts, 128/world per rank), since a 704-wide expert is 5.5
 * fp8 blocks and has no block-aligned width split. The router is replicated, so every rank agrees
 * on the routing without a collective, and the arm's all-reduce sums the ranks' experts.
 *
 * ============================== FP8 EXPERTS ==============================
 *
 * The experts are ~90% of the weight bytes and decode reads whichever were routed, so their width
 * sets the step's bandwidth. Each projection is served as the container holds it, per layer and
 * per projection (expert_format): bf16 by `moe_gemm`, block fp8 (the recipe's `rtn
 * codes=fp8_e4m3 block=128x128 scale=bf16`) by `moe_gemm_q` at fp8a8 over an E4M3 input:
 *
 *   gate_up  [2 * 704, 2816]: 1408 rows are whole 64-row tiles and eleven 128-row scale blocks
 *            (one straddles gate and up, which only shares a scale); K is 22 blocks. fp8 at the
 *            checkpoint's own width.
 *   down     [2816, 704]: K is the expert width and moe_gemm_q reads K in whole 128-column
 *            blocks, which 704 is not. It stays bf16 -- unless the checkpoint is padded to 768
 *            first, outside the engine: zero rows of gate and up give gelu(0) * 0 = 0 in the
 *            padded columns, which meet zero columns of down, so the function is unchanged, and
 *            then both projections are fp8 (data/recipes/gemma4-26b-a4b-df-pad768.recipe).
 *
 * ============================== FP8 ATTENTION AND DENSE ARM ==============================
 *
 * The trunk's linears are served as the container holds them too, per layer and per projection
 * (proj_format): bf16 by `gemm_nt` over the bf16 input, block fp8 (the recipe's `rtn
 * codes=fp8_e4m3 block=128x128 scale=bf16`) by `gemm_nt_q` at fp8a8 over an E4M3 input the
 * quantiser writes beside the op that produces the bf16 plane (rad_fp8.h's LinearFP8). A plain
 * bf16 container changes nothing: each linear's GEMM is picked off its weight's encoding, and
 * the bands and quantisers are declared only where a projection is block fp8.
 *
 *   attention  [4096 | 2048 x 2, 2816] fused, or [4096, 2816] and [2048, 2816] on a full
 *            layer, and the output [2816, 4096]: whole 128 blocks at the 26B-A4B shape, at
 *            the checkpoint's own width.
 *   gate|up    [2 * n_ff, 2816] and down [2816, n_ff]: n_ff is 2112, which is not a whole
 *            128-block count, so the checkpoint is padded to 2176 first, outside the engine:
 *            17 whole blocks, the added 64 zero rows of gate and up giving gelu(0) * 0 = 0 in
 *            the added columns, which meet zero columns of down, so the function is unchanged
 *            (data/recipes/gemma4-26b-a4b-df-pad768-fp2.recipe).
 *
 * ============================== NOT DECLARED ==============================
 *
 *   the vision tower (arch/embgemma2 declares Gemma 4's for an encoder): this plugin serves text;
 *   a container carrying a tower is served with --mm-max-patches 0 and media parts are refused by
 *   name.
 */
#include <arch/rad_arch.h>
#include <arch/rad_fp8.h>
#include <arch/rad_gemma4_chat.h>
#include <arch/rad_gemma4_dflash.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace gemma4 {

using namespace rad::arch;

/* The fused router's two bounds (rad_block_moe_fp8.h): the most routing slots libr4d's sort
 * serves in one workgroup (kScatterSmall), and the skinny bf16 GEMM's decode band, within which the
 * fused op's GEMM matches that GEMM's arithmetic. */
static const int64_t kMoeSortRows = 1024;
static const int64_t kMoeRouterFusedRows = 64;

/* ============================================================== metadata */
/* Gemma4ForConditionalGeneration nests the text model's config under `text_config`; a
 * Gemma4ForCausalLM checkpoint does not, so keys are read with meta_text_get*. */
/* A JSON boolean reaches the meta as 1/0 or as true/false, depending on the converter's path. */
static bool tc_getb(const RadModelMeta* m, const char* k, bool dflt) {
    const char* s = meta_text_gets(m, k, nullptr);
    if (!s) return dflt;
    if (!std::strcmp(s, "true") || !std::strcmp(s, "True")) return true;
    if (!std::strcmp(s, "false") || !std::strcmp(s, "False") || !std::strcmp(s, "null")) return false;
    return std::atoll(s) != 0;
}

/* ============================================================== the model */

/* One attention kind: the sliding and the full layers differ in head width, KV heads, rotary
 * and window, and in whether V has a projection of its own. */
struct Kind {
    int64_t hd = 0;          /* head_dim */
    int64_t nh = 0;          /* query heads, this rank */
    int64_t nkv = 0;         /* KV heads, this rank */
    int64_t nkv_all = 0;
    bool    kv_repl = false; /* KV heads replicated across ranks (world > nkv_all) */
    int64_t kv_off = 0;      /* this rank's first KV row in the unsharded k/v projection */
    double  theta = 0.0;
    int64_t window = 0;      /* attn_paged's: key j visible to query i when i - j < window */
    int64_t rot_pairs = 0;   /* frequency pairs that rotate; < hd/2 is proportional rope */
    bool    k_eq_v = false;
    rad_kvgroup kv = 0;
    int64_t q()  const { return nh * hd; }
    int64_t kv_dim() const { return nkv * hd; }
};

struct Layer {
    int full = 0;
    /* attention: the projections are bf16 or block fp8 per weight (proj_format). A block fp8 one
     * takes rad_fp8.h's LinearFP8 -- gemm_nt_q over an E4M3 band beside the op that writes the
     * bf16 plane; a plain bf16 one keeps b4c04b6's bare gemm_nt over the norm's output (w_*, op_*). */
    rad_weight w_anorm = 0, w_qn = 0, w_kn = 0, w_apost = 0;
    rad_weight w_qkv = 0, w_q = 0, w_k = 0, w_o = 0;   /* the plain bf16 projections */
    LinearFP8 qkv_lin, q_lin, k_lin, o_lin;
    ActFP8 a_in, a_out;    /* the attention input and output's bf16 plane and E4M3 band */
    rad_op op_anorm = 0, op_qknr = 0, op_lift = 0, op_qin = 0, op_qat_out = 0;
    rad_op op_qkv = 0, op_q = 0, op_k = 0, op_o = 0;   /* the plain bf16 projections */
    rad_op op_apost = 0;   /* the post-attention norm, when the join is not served */
    int fmt_qkv = 0, fmt_q = 0, fmt_k = 0, fmt_o = 0;   /* 0 bf16, 1 block fp8 */
    rad_op op_vnorm = 0, op_qn = 0, op_kn = 0, op_qrope = 0, op_krope = 0;
    rad_op op_store = 0, op_attn = 0, op_ar_o = 0, op_add_a = 0;
    /* dense arm: the gate/up and down are bf16 or block fp8 per weight (proj_format). A block
     * fp8 one takes rad_fp8.h's LinearFP8 (gu_lin/dn_lin, op_qff_in/op_qff_out); a plain bf16 one
     * keeps b4c04b6's bare gemm_nt (w_gu/w_dn, op_gu/op_dn). */
    rad_weight w_fnorm = 0, w_fpost1 = 0;
    rad_weight w_gu = 0, w_dn = 0;   /* the plain bf16 gate|up and down */
    LinearFP8 gu_lin, dn_lin;
    ActFP8 a_ff_in, a_ff_out;   /* the feed-forward input and gated product's bf16 + E4M3 band */
    rad_op op_fnorm = 0, op_act = 0, op_qff_in = 0, op_qff_out = 0;
    rad_op op_gu = 0, op_dn = 0;   /* the plain bf16 gate|up and down */
    int fmt_dgu = 0, fmt_ddn = 0;   /* 0 bf16, 1 block fp8 */
    /* routed arm. Each projection's experts are plain bf16 or block fp8, as the container holds
     * (expert_format). A bf16 projection's handles are its experts in order, one table; an fp8
     * one's are the even local experts then the odd ones, codes in w_egu/w_edn and scale views in
     * w_egus/w_edns, so each parity is one run (see declare). */
    rad_weight w_rscale = 0, w_router = 0, w_escale = 0, w_enorm = 0, w_fpost2 = 0;
    std::vector<rad_weight> w_egu, w_edn, w_egus, w_edns;
    bool gu_fp8 = false, dn_fp8 = false;
    rad_op op_rnorm = 0, op_router = 0, op_topk = 0, op_escale = 0, op_emul = 0, op_enorm = 0;
    rad_op op_scatter = 0, op_egu = 0, op_eact = 0, op_eq = 0, op_edn = 0, op_gather = 0;
    /* libr4d's fused forms of the router, its top-k and the sort, where they resolve: the pair
     * (`router_topk_scatter`) up to `topk_scatter_rows`, and the router GEMM in front of it
     * (`router_gemm_topk_scatter`) up to `router_fused_rows`. A pass past their rows issues the
     * separate ops, which are declared either way. */
    rad_op  op_topk_scatter = 0, op_router_fused = 0;
    /* expert_scale: op_escale and op_emul in one launch, where it resolves */
    rad_op  op_expert_scale = 0;
    int64_t topk_scatter_rows = 0, router_fused_rows = 0;
    /* the join */
    rad_weight w_fpost = 0, w_scalar = 0;
    rad_op op_ar_f = 0, op_fpost1 = 0, op_fpost2 = 0, op_fsum = 0, op_fpost = 0, op_add_f = 0;
    rad_op op_scale = 0;
    /* The sandwich joins, fused: op_join_a is apost + add_a + fnorm, op_join_f the routed layer's
     * fpost1 + fpost2 + fsum + fpost + add_f + scale. Zero where not served; the chain above is
     * then declared and issued instead. */
    rad_op op_join_a = 0, op_join_f = 0;
    /* op_join_r: op_join_a writing the routed arm's two inputs as well -- the router's norm into
     * b_rn and the experts' fp8 codes into b_hq / b_hqs (norm_add_norm_route) -- where the
     * layer's gate_up is block fp8. op_rnorm and op_enorm are then declared and not issued. */
    rad_op op_join_r = 0;
    /* op_join_f also writes the next norm (the following layer's input norm, or the final norm
     * after the last layer) into `h`, with that norm's gain `w_next`; the replaced norm is then
     * neither declared nor issued. */
    bool next_norm = false;
    rad_weight w_next = 0;
    /* the drafter's tap, on a layer the drafter reads (see declare) */
    rad_op op_tap = 0;
    /* Calibration: the attention's input (q, k and v share it), its output (this rank's columns,
     * o_proj's input), the dense arm's input and its gated product (this rank's columns, down's
     * input). */
    CalibTap tap_in{}, tap_o{}, tap_gu{}, tap_dn{};
};

struct Model {
    Names   nm{""};
    Geom    g{};             /* the sliding kind's geometry, and everything model-wide */
    Kind    ks{}, kf{};      /* sliding, full */
    int64_t n_layer = 0, E = 0;
    int64_t n_ff = 0;        /* dense arm, this rank */
    bool    moe = false;
    int64_t n_expert = 0, n_local = 0, expert_base = 0, top_k = 0, n_ffe = 0;
    int64_t moe_rows = 0;    /* tokens a routed pass */
    /* A prefill chunk of 2 * moe_rows tokens or more runs as two slices, the trunk's all-reduces
     * on the second lane beside the other slice's compute (trunk_overlap). Set at declare. */
    bool    overlap = false;
    /* In a step that runs whole -- every decode and verify step -- the dense arm rides the second
     * lane beside the routed arm (trunk). Set at declare. */
    bool    arms = false;
    double  escale = 1.0, softcap = 0.0;

    rad_buf b_x = 0, b_h = 0, b_o = 0;
    rad_buf b_qkv = 0, b_qs = 0, b_atts = 0;               /* sliding; q_s where q is lifted */
    int     qrow = -1;               /* attn_paged_qrow resolved: -1 not asked yet, then 0 or 1 */
    rad_buf b_qf = 0, b_kf = 0, b_vf = 0, b_attf = 0;      /* full */
    rad_buf b_ff2 = 0, b_gu = 0, b_act = 0;                /* the arms' join; the dense arm */
    rad_buf b_rn = 0, b_logit = 0, b_ids = 0, b_ew = 0, b_es = 0, b_hx = 0;
    rad_buf b_sorted = 0, b_eoff = 0, b_ecnt = 0, b_egu = 0, b_eact = 0, b_edn = 0;
    /* the experts' E4M3 inputs, declared only where some layer's projection is fp8: gate_up's
     * (the normed block input, a row a token) and down's (the gated product, a row a slot) */
    rad_buf b_hq = 0, b_hqs = 0, b_eq = 0, b_eqs = 0;
    int     n_gu_fp8 = 0, n_dn_fp8 = 0;   /* layers whose projection is fp8 */
    /* the trunk linears' E4M3 inputs, declared only where some layer's projection is block fp8: the
     * attention input (input_layernorm's output), the dense arm's input (pre_feedforward_layernorm's
     * output) and the gated product (ffn_down's input), plus the attention output's band beside o.
     * A band is shared across the layers only when the widths provably match: the attention input,
     * the dense arm's input and the gated product are one band each, since every layer's input is
     * the same width (n_embd and the dense arm's n_ff); the attention output's band is per class,
     * since the two classes have different row widths (ks.q() and kf.q()) and the quantiser and
     * its GEMM read K from the layer's attention output -- as the e4b serve keeps "attn_outs" and
     * "attn_outg" (arch/gemma4_bf16/gemma4_bf16.cpp). Each per-layer quantiser writes the band
     * beside the op that writes the bf16 plane it quantises. The dense arm's input is a different
     * tensor from the attention's (the post-attention residual, normed, vs the pre-attention
     * residual, normed), so the dense arm's gate_up has its own band (ffn_in) and quantiser, not
     * the attention input's. */
    rad_buf b_hqa = 0, b_hqsa = 0, b_ffnq = 0, b_ffnqs = 0, b_attnqs = 0, b_attnqss = 0, b_attnqg = 0, b_attnqsg = 0, b_actq = 0, b_actqs = 0;
    int     n_attn_fp8 = 0, n_o_fp8 = 0, n_dgu_fp8 = 0, n_ddn_fp8 = 0;   /* trunk linears fp8 */
    rad_buf b_hout = 0, b_logits = 0;

    rad_weight w_tok = 0, w_onorm = 0;
    rad_op op_embed = 0, op_embed_ar = 0, op_onorm = 0, op_gather = 0, op_logits = 0, op_cap = 0;

    enum { MAX_TAPS = Dflash1::MAX_TAPS };
    int     n_taps = 0;
    int     tap_layer[MAX_TAPS] = {};
    rad_buf b_dfsrc = 0;

    /* The calibration tap: on while `tap_live`, over layers [calib_lo, calib_hi). Written by step,
     * which owns the corpus count. */
    bool       calib = false, tap_live = false;
    int64_t    calib_lo = 0, calib_hi = 0;
    long long  calib_rows = 0;

    Dflash1       df{};
    rad_kvgroup   kv_draft = 0;
    bool          have_df = false;
    const char*   tok_src = nullptr;   /* the checkpoint's table, which the 8-bit draft head copies */

    std::vector<Layer> layers;
};

static Model g_model[MAX_RANKS];

/* ============================================================== geometry */

static int split_heads(Kind& k, int64_t nh_all, int world, int rank, const char* what) {
    if (nh_all % world) {
        fprintf(stderr, "radiance: gemma4: %lld %s query heads do not divide over %d ranks\n",
                (long long)nh_all, what, world);
        return RAD_E_INVAL;
    }
    k.nh = nh_all / world;
    if (world <= k.nkv_all) {
        if (k.nkv_all % world) {
            fprintf(stderr, "radiance: gemma4: %lld %s KV heads do not divide over %d ranks\n",
                    (long long)k.nkv_all, what, world);
            return RAD_E_INVAL;
        }
        k.nkv = k.nkv_all / world;
        k.kv_repl = false;
        k.kv_off = rank * k.nkv * k.hd;
    } else {
        /* Replicated: ranks [i*r, (i+1)*r) share KV head i, r = world / nkv_all. A rank's query
         * heads [rank*nh, (rank+1)*nh) all belong to that head, because gqa = nh_all / nkv_all is a
         * multiple of nh exactly when world is a multiple of nkv_all, which is checked. */
        if (world % k.nkv_all) {
            fprintf(stderr, "radiance: gemma4: %d ranks cannot replicate %lld %s KV heads; the "
                            "world must be a multiple of the KV head count\n", world,
                    (long long)k.nkv_all, what);
            return RAD_E_INVAL;
        }
        k.nkv = 1;
        k.kv_repl = true;
        k.kv_off = (rank / (world / k.nkv_all)) * k.hd;
    }
    return RAD_OK;
}

/* The full layers' rotary (see the file header). `rope` rotates n_head + n_head_kv heads of its
 * operand, so a q-only tensor is n_head = nh, n_head_kv = 0 and a k-only one n_head = nkv. */
static rad_op decl_full_rope(RadBuilder* b, const Kind& k, int64_t rows, int64_t heads) {
    const int64_t half = k.hd / 2;
    if (k.rot_pairs >= half)
        return RAD_OP(b, "rope",
                      RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("head_dim", k.hd),
                                 RAD_INT("n_head", heads), RAD_INT("n_head_kv", 0),
                                 RAD_F64("theta", k.theta), RAD_F64("scale", 1.0),
                                 RAD_STR("mode", "neox"), RAD_INT("rotary_dim", k.hd)),
                      RAD_NOWEIGHTS);
    /* frequency(inv, i) = inv / factor for i >= high, inv for i <= low (rad_yarn.h); the
     * magnitude multiplies cos and sin and stays 1. */
    return RAD_OP(b, "rope",
                  RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("head_dim", k.hd),
                             RAD_INT("n_head", heads), RAD_INT("n_head_kv", 0),
                             RAD_F64("theta", k.theta), RAD_F64("scale", 1.0),
                             RAD_STR("mode", "neox"), RAD_INT("rotary_dim", k.hd),
                             RAD_F64("yarn_factor", 1e30),
                             RAD_F64("yarn_low", (double)k.rot_pairs - 0.5),
                             RAD_F64("yarn_high", (double)k.rot_pairs),
                             RAD_F64("yarn_magnitude", 1.0)),
                  RAD_NOWEIGHTS);
}

/* ============================================================== the drafter */

/* z-lab's DFlash drafter (arch/common/rad_gemma4_dflash.h), past the trunk's layers, reading the
 * taps the trunk copies into `dflash_src` and the trunk's tied table. */
static int declare_dflash(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx,
                          Model& m, int base_layer) {
    Dflash1::Trunk t{};
    t.n_taps     = m.n_taps;
    t.escale     = m.escale;
    t.src        = m.b_dfsrc;
    t.w_tok      = m.w_tok;
    t.tok_src    = m.tok_src;
    t.base_layer = base_layer;
    RAD_ARCH_TRY(Dflash1::declare_drafter(b, meta, ctx, m.nm, m.g, t, &m.df, &m.kv_draft));
    m.have_df = true;
    return RAD_OK;
}

/* ============================================================== the experts' encoding */

/* How one expert projection is stored (the container's entry, or in rad-convert the recipe's
 * plan, rad_weight_encoding), which picks the GEMM: plain bf16 is `moe_gemm`, block fp8 (fp8_e4m3
 * codes, a bf16 scale per 128x128 block) is `moe_gemm_q` at fp8a8. Anything else is refused by
 * name. A builder with no model behind it answers nothing, and the declared dtype bf16 is read. */
enum { EXP_BF16 = 0, EXP_FP8 = 1 };
static int expert_format(RadBuilder* b, const char* wn, int* fmt) {
    RadEncoding e{};
    *fmt = EXP_BF16;
    if (!weight_enc(b, wn, &e)) return RAD_OK;
    if (rad_enc_is(&e, "plain") && e.n_planes == 1 && e.plane[0].dtype == RAD_BF16) return RAD_OK;
    if (block_fp8_128(e)) {
        *fmt = EXP_FP8;
        return RAD_OK;
    }
    char en[256];
    rad_enc_format(&e, en, sizeof en);
    fprintf(stderr, "radiance: gemma4: '%s' is %s; the routed experts are served plain bf16 or "
                    "block fp8 (fp8_e4m3*bf16[128x128]). Convert with no rule for them, or with "
                    "`rtn codes=fp8_e4m3 block=128x128 scale=bf16`.\n", wn, en);
    return RAD_E_DTYPE;
}

/* How a trunk projection is stored (the container's entry, or in rad-convert the recipe's plan,
 * rad_weight_encoding), which picks the GEMM: plain bf16 is `gemm_nt` over the bf16 input, block
 * fp8 (fp8_e4m3 codes, a bf16 scale per 128x128 block) is `gemm_nt_q` at fp8a8 over an E4M3
 * band. The attention and feed-forward linears are bf16 or block fp8 only. A builder with no
 * model behind it answers nothing, and the declared dtype bf16 is read. */
static int proj_format(RadBuilder* b, const char* wn, int* fmt) {
    RadEncoding e{};
    *fmt = EXP_BF16;
    if (!weight_enc(b, wn, &e)) return RAD_OK;
    if (rad_enc_is(&e, "plain") && e.n_planes == 1 && e.plane[0].dtype == RAD_BF16) return RAD_OK;
    if (block_fp8_128(e)) {
        *fmt = EXP_FP8;
        return RAD_OK;
    }
    char en[256];
    rad_enc_format(&e, en, sizeof en);
    fprintf(stderr, "radiance: gemma4: '%s' is %s; the attention and feed-forward linears are "
                    "served plain bf16 or block fp8 (fp8_e4m3*bf16[128x128]). Convert with no "
                    "rule for them, or with `rtn codes=fp8_e4m3 block=128x128 scale=bf16`.\n", wn, en);
    return RAD_E_DTYPE;
}

/* One encoding per projection per layer, since one expert table takes one: the first local
 * expert's decides and every other must match. `what` is "gate_up" or "down". */
static int layer_expert_format(RadBuilder* b, Names& nm, int64_t l, int64_t base, int64_t n,
                               const char* what, int* fmt) {
    for (int64_t e = 0; e < n; ++e) {
        const char* wn = nm.f("blk.%lld.ffn_%s_exps.%lld.weight", (long long)l, what,
                              (long long)(base + e));
        int f = EXP_BF16;
        RAD_ARCH_TRY(expert_format(b, wn, &f));
        if (e == 0) { *fmt = f; continue; }
        if (f != *fmt) {
            fprintf(stderr, "radiance: gemma4: '%s' is %s and expert %lld of the same layer is %s; "
                            "one layer's %s experts take one encoding (a recipe rule for them "
                            "matches all of a layer's or none)\n", wn,
                    f == EXP_FP8 ? "block fp8" : "bf16", (long long)base,
                    *fmt == EXP_FP8 ? "block fp8" : "bf16", what);
            return RAD_E_DTYPE;
        }
    }
    return RAD_OK;
}

/* ============================================================== declare */

static int declare(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx) {
    if (!b || !meta || !ctx) return RAD_E_INVAL;
    if (ctx->rank < 0 || ctx->rank >= MAX_RANKS) return RAD_E_INVAL;
    if (ctx->is_draft) {
        fprintf(stderr, "radiance: gemma4: this plugin has no draft scope\n");
        return RAD_E_UNSUPPORTED;
    }
    const char* q = meta->quant ? meta->quant : "";
    if (*q) {
        fprintf(stderr, "radiance: gemma4 serves a container converted from the bf16 checkpoint "
                        "(google/gemma-4-*-it), with the recipe choosing what is fp8, and this one "
                        "declares '%s'.\n", q);
        return RAD_E_UNSUPPORTED;
    }

    Model& m = g_model[ctx->rank];
    m = Model{};
    m.nm = Names(ctx->scope);
    Names& nm = m.nm;
    Geom&  g  = m.g;

    /* ---- variants this plugin does not serve, refused by name. */
    if (meta_text_geti(meta, "hidden_size_per_layer_input", 0) > 0 ||
        meta_text_geti(meta, "num_kv_shared_layers", 0) > 0 || tc_getb(meta, "use_double_wide_mlp", false) ||
        tc_getb(meta, "attention_bias", false)) {
        fprintf(stderr, "radiance: gemma4: this checkpoint uses per-layer embeddings, shared KV "
                        "layers, a double-wide MLP or attention biases (the E2B/E4B shape); this "
                        "plugin serves the 26B-A4B and 31B shape\n");
        return RAD_E_UNSUPPORTED;
    }
    {
        const char* act = meta_text_gets(meta, "hidden_activation", "");
        if (!act || std::strcmp(act, "gelu_pytorch_tanh")) {
            fprintf(stderr, "radiance: gemma4: hidden_activation '%s'; this plugin serves "
                            "gelu_pytorch_tanh\n", act ? act : "");
            return RAD_E_UNSUPPORTED;
        }
    }

    /* ---- the geometry, read rather than derived: head_dim is not hidden / heads here. */
    m.n_layer = meta->n_layers > 0 ? meta->n_layers : meta_text_geti(meta, "num_hidden_layers", 0);
    m.E       = meta_text_geti(meta, "hidden_size", meta->n_embd);
    const int64_t nh_all  = meta_text_geti(meta, "num_attention_heads", meta->n_head);
    const int64_t vocab   = meta_text_geti(meta, "vocab_size", meta->n_vocab);
    const int64_t ff_all  = meta_text_geti(meta, "intermediate_size", meta->n_ff);
    const double  eps     = meta_text_getf(meta, "rms_norm_eps", meta->rms_eps);
    m.ks.hd      = meta_text_geti(meta, "head_dim", meta->head_dim);
    m.ks.nkv_all = meta_text_geti(meta, "num_key_value_heads", meta->n_head_kv);
    m.kf.hd      = meta_text_geti(meta, "global_head_dim", m.ks.hd);
    m.kf.nkv_all = meta_text_geti(meta, "num_global_key_value_heads", m.ks.nkv_all);
    m.kf.k_eq_v  = tc_getb(meta, "attention_k_eq_v", false);
    m.ks.theta   = meta_text_getf(meta, "rope_parameters.sliding_attention.rope_theta", 0.0);
    m.kf.theta   = meta_text_getf(meta, "rope_parameters.full_attention.rope_theta", 0.0);
    m.ks.window  = meta_text_geti(meta, "sliding_window", 0);   /* HF: q - k < window, attn_paged's rule */
    m.softcap    = meta_text_getf(meta, "final_logit_softcapping", 0.0);
    if (m.n_layer <= 0 || m.E <= 0 || nh_all <= 0 || vocab <= 0 || ff_all <= 0 || !(eps > 0) ||
        m.ks.hd <= 0 || m.ks.nkv_all <= 0 || m.kf.hd <= 0 || m.kf.nkv_all <= 0 ||
        !(m.ks.theta > 0) || !(m.kf.theta > 0) || m.ks.window <= 0) {
        fprintf(stderr, "radiance: gemma4: the container does not describe the model: layers "
                        "%lld, hidden %lld, heads %lld, vocab %lld, ffn %lld, eps %g, sliding %lld "
                        "x %lld kv theta %g window %lld, full %lld x %lld kv theta %g\n",
                (long long)m.n_layer, (long long)m.E, (long long)nh_all, (long long)vocab,
                (long long)ff_all, eps, (long long)m.ks.hd, (long long)m.ks.nkv_all, m.ks.theta,
                (long long)m.ks.window, (long long)m.kf.hd, (long long)m.kf.nkv_all, m.kf.theta);
        return RAD_E_INVAL;
    }
    /* The two rotaries. The sliding one is ordinary full-head NeoX; the full one's type and
     * proportion are read and refused if this plugin does not compute them. */
    {
        const char* st = meta_text_gets(meta, "rope_parameters.sliding_attention.rope_type", "default");
        const char* ft = meta_text_gets(meta, "rope_parameters.full_attention.rope_type", "default");
        const double prf = meta_text_getf(meta, "rope_parameters.full_attention.partial_rotary_factor", 1.0);
        const double ff  = meta_text_getf(meta, "rope_parameters.full_attention.factor", 1.0);
        if (std::strcmp(st, "default") || (std::strcmp(ft, "default") && std::strcmp(ft, "proportional")) ||
            ff != 1.0 || !(prf > 0.0) || prf > 1.0) {
            fprintf(stderr, "radiance: gemma4: rotary '%s' (sliding) and '%s' factor %g "
                            "proportion %g (full); this plugin computes default and "
                            "proportional at factor 1\n", st, ft, ff, prf);
            return RAD_E_UNSUPPORTED;
        }
        m.ks.rot_pairs = m.ks.hd / 2;
        /* int(rope_proportion * head_dim // 2), exactly as transformers computes it. */
        m.kf.rot_pairs = !std::strcmp(ft, "proportional")
                       ? (int64_t)std::floor(prf * (double)m.kf.hd / 2.0)
                       : m.kf.hd / 2;
        if (m.kf.rot_pairs <= 0) return RAD_E_INVAL;
    }

    std::vector<int> full;
    const char* lt = meta_text_gets(meta, "layer_types", nullptr);
    if (!lt) return RAD_E_INVAL;
    RAD_ARCH_TRY(parse_layer_kinds("gemma4", lt, {"full_attention"}, "sliding_attention", &full));
    if ((int64_t)full.size() != m.n_layer) {
        fprintf(stderr, "radiance: gemma4: layer_types names %zu layers and the model has %lld\n",
                full.size(), (long long)m.n_layer);
        return RAD_E_INVAL;
    }

    /* The model-wide Geom, which the shared helpers (and the drafter's copy) read. */
    g.n_layer = m.n_layer;
    g.n_embd  = m.E;
    g.head_dim = m.ks.hd;
    g.n_head_all = nh_all;
    g.n_head_kv_all = m.ks.nkv_all;
    g.n_ff_all = ff_all;
    g.n_vocab_all = vocab;
    g.max_tok  = ctx->max_tok;
    g.max_seqs = ctx->max_seqs;
    g.max_ctx  = ctx->max_ctx;
    g.max_spec = ctx->max_spec;
    g.max_logit_rows = ctx->max_seqs * (ctx->max_spec > 0 ? ctx->max_spec + 1 : 1);
    if (g.max_logit_rows > ctx->max_tok) g.max_logit_rows = ctx->max_tok;
    if (ctx->max_out_rows > g.max_logit_rows) g.max_logit_rows = ctx->max_out_rows;
    g.rank  = ctx->rank;
    g.world = ctx->world_size > 0 ? ctx->world_size : 1;
    g.wire_exact = ctx->tp_wire_lossy ? 0 : 1;
    g.wire_min_bytes = ctx->tp_wire_min_bytes;
    g.eps   = (float)eps;
    g.theta = (float)m.ks.theta;
    g.rope_scale = 1.0f;
    g.dtype = "bf16";
    g.act_dtype = RAD_BF16;
    if (g.max_tok <= 0 || g.max_seqs <= 0) return RAD_E_INVAL;
    const int W = g.world, R = g.rank;
    RAD_ARCH_TRY(split_heads(m.ks, nh_all, W, R, "sliding"));
    RAD_ARCH_TRY(split_heads(m.kf, nh_all, W, R, "full"));
    g.n_head = m.ks.nh;
    g.n_head_kv = m.ks.nkv;
    RAD_ARCH_TRY(divide_or_fail(ff_all, W, "intermediate_size", &m.n_ff));
    g.n_ff = m.n_ff;
    g.n_vocab   = shard_extent(vocab, W, R);
    g.vocab_off = shard_begin(vocab, W, R);
    if (g.n_vocab <= 0) return RAD_E_INVAL;
    const int64_t E = m.E, T = g.max_tok;

    /* ---- the routed arm's geometry. */
    m.moe = tc_getb(meta, "enable_moe_block", false);
    if (m.moe) {
        m.n_expert = meta_text_geti(meta, "num_experts", meta->n_expert);
        m.top_k    = meta_text_geti(meta, "top_k_experts", meta->n_expert_used);
        m.n_ffe    = meta_text_geti(meta, "moe_intermediate_size", 0);
        if (m.n_expert <= 0 || m.top_k <= 0 || m.top_k > m.n_expert || m.n_ffe <= 0) {
            fprintf(stderr, "radiance: gemma4: enable_moe_block with %lld experts, top %lld, of "
                            "%lld\n", (long long)m.n_expert, (long long)m.top_k,
                    (long long)m.n_ffe);
            return RAD_E_INVAL;
        }
        RAD_ARCH_TRY(divide_or_fail(m.n_expert, W, "num_experts", &m.n_local));
        m.expert_base = (int64_t)R * m.n_local;
        /* A pass bounds the [rows * top_k, ...] expert planes; 2048 tokens is one pass at the
         * default chunk size. */
        m.moe_rows = T < 2048 ? T : 2048;
    }

    /* ---- the embedding scale and the rotary scaling the converter may have written. The scale
     * is rounded to bf16 because the reference holds it in a bf16 buffer: sqrt(2816) = 53.066
     * multiplies as 53.0. */
    m.escale = embed_scale(E);
    RAD_ARCH_TRY(yarn_from(g, meta, "", m.ks.hd));
    if (g.yarn.factor != 0.0f || g.rope_scale != 1.0f) {
        fprintf(stderr, "radiance: gemma4: --rope-scaling is not implemented for this family's "
                        "two rotaries\n");
        return RAD_E_UNSUPPORTED;
    }

    /* ---- the KV groups, one per geometry: the sliding layers' (256-wide heads) and the full
     * layers' (512).
     *
     * The sliding layers' group is RAD_KV_FULL, not RAD_KV_WINDOW; the window lives on the
     * attention op (`window` 1024), which reads only keys inside it. A window group is not
     * prefix-cached (core/mem/prefix.cpp), so a prefix hit on a model with one reuses nothing and
     * re-prefills (core/sched). As FULL the group is cached with the others and the drafter's KV
     * has no hole. The only loss is recycling below the window, which gains nothing here: the
     * planner gives every paged group the same block count, so the full group bounds the tokens a
     * card holds anyway. */
    {
        RadKVGroupDecl d{};
        d.kind = RAD_KV_FULL;
        d.dtype = rad_kv_cache_dtype(ctx, RAD_BF16);
        d.n_head_kv = m.ks.nkv;
        d.head_dim = m.ks.hd;
        m.ks.kv = rad_decl_kv_group(b, nm.f("kv_swa"), &d);
        d.n_head_kv = m.kf.nkv;
        d.head_dim = m.kf.hd;
        m.kf.kv = rad_decl_kv_group(b, nm.f("kv_full"), &d);
        g.kv_dtype = rad_dtype_name(d.dtype);
    }

    /* Gemma4ForConditionalGeneration keeps the text model under model.language_model;
     * Gemma4ForCausalLM (a text-only export) under model. */
    const char* archs = rad_meta_gets(meta, "architectures", "");
    const char* L = (archs && std::strstr(archs, "Gemma4ForCausalLM")) ? "model"
                                                                       : "model.language_model";

    /* ---- the experts' name maps, and from them each layer's expert format, before any buffer:
     * an fp8 projection reads an E4M3 input a bf16 one does not, and an unread plane would still
     * be charged by the planner. One stacked tensor per projection per layer, sliced by the global
     * expert index: this rank declares its window into the checkpoint's experts. */
    m.layers.resize((size_t)m.n_layer);
    if (m.moe) {
        const int64_t NL = m.n_local;
        for (int64_t l = 0; l < m.n_layer; ++l) {
            Layer& y = m.layers[(size_t)l];
            const long long ll = (long long)l;
            const char* sgu = nm.ckpt("%s.layers.%lld.experts.gate_up_proj", L, ll);
            const char* sdn = nm.ckpt("%s.layers.%lld.experts.down_proj", L, ll);
            for (int64_t e = 0; e < NL; ++e) {
                const long long ge = (long long)(m.expert_base + e);
                RAD_ARCH_TRY(map_slice(b, nm.f("blk.%lld.ffn_gate_up_exps.%lld.weight", ll, ge), sgu, (int)ge));
                RAD_ARCH_TRY(map_slice(b, nm.f("blk.%lld.ffn_down_exps.%lld.weight", ll, ge), sdn, (int)ge));
            }
            int fgu = EXP_BF16, fdn = EXP_BF16;
            RAD_ARCH_TRY(layer_expert_format(b, nm, l, m.expert_base, NL, "gate_up", &fgu));
            RAD_ARCH_TRY(layer_expert_format(b, nm, l, m.expert_base, NL, "down", &fdn));
            y.gu_fp8 = fgu == EXP_FP8;
            y.dn_fp8 = fdn == EXP_FP8;
            /* moe_gemm_q's geometry, refused here by name rather than as a kernel miss. It takes
             * experts as two tables by parity, so a rank must hold an even count. */
            if ((y.gu_fp8 || y.dn_fp8) && NL % 2) {
                fprintf(stderr, "radiance: gemma4: block fp8 experts come in pairs on a rank (the "
                                "fp8 grouped GEMM takes them as two tables by parity); this rank "
                                "holds %lld\n", (long long)NL);
                return RAD_E_INVAL;
            }
            if (y.gu_fp8 && ((2 * m.n_ffe) % 64 || E % RAD_FP8_BLOCK)) {
                fprintf(stderr, "radiance: gemma4: layer %lld's gate_up experts are block fp8 at "
                                "%lld x %lld; the fp8 grouped GEMM takes N in 64s and K in whole "
                                "%d-column blocks\n", ll, (long long)(2 * m.n_ffe), (long long)E,
                        RAD_FP8_BLOCK);
                return RAD_E_INVAL;
            }
            if (y.dn_fp8 && (E % 64 || m.n_ffe % RAD_FP8_BLOCK)) {
                fprintf(stderr, "radiance: gemma4: layer %lld's down experts are block fp8, and "
                                "the experts are %lld wide: the fp8 grouped GEMM reads K in whole "
                                "%d-column scale blocks. Keep `ffn_down_exps` bf16 (no recipe "
                                "rule for it), or pad the experts to a multiple of %d (zero rows "
                                "of gate and up, zero columns of down) and convert the padded "
                                "checkpoint.\n", ll,
                        (long long)m.n_ffe, RAD_FP8_BLOCK, RAD_FP8_BLOCK);
                return RAD_E_INVAL;
            }
            m.n_gu_fp8 += y.gu_fp8;
            m.n_dn_fp8 += y.dn_fp8;
        }
    }

    /* ---- activations. */
    const int64_t qs = m.ks.q(), kvs = m.ks.kv_dim(), qf = m.kf.q(), kvf = m.kf.kv_dim();
    m.b_x    = decl_b(b, nm.f("x"),     RAD_BF16, {T, E});
    m.b_h    = decl_b(b, nm.f("h"),     RAD_BF16, {T, E});
    m.b_o    = decl_b(b, nm.f("o"),     RAD_BF16, {T, E});
    m.b_qkv  = decl_b(b, nm.f("qkv_s"), RAD_BF16, {T, qs + 2 * kvs});
    m.b_atts = decl_b(b, nm.f("att_s"), RAD_BF16, {T, qs});
    m.b_qf   = decl_b(b, nm.f("q_f"),   RAD_BF16, {T, qf});
    m.b_kf   = decl_b(b, nm.f("k_f"),   RAD_BF16, {T, kvf});
    m.b_vf   = decl_b(b, nm.f("v_f"),   RAD_BF16, {T, kvf});
    m.b_attf = decl_b(b, nm.f("att_f"), RAD_BF16, {T, qf});
    m.b_ff2  = decl_b(b, nm.f("ff2"),   RAD_BF16, {2 * T, E});
    m.b_gu   = decl_b(b, nm.f("gate_up"), RAD_BF16, {T, 2 * m.n_ff});
    m.b_act  = decl_b(b, nm.f("ffn"),   RAD_BF16, {T, m.n_ff});
    if (m.moe) {
        const int64_t P = m.moe_rows, K = m.top_k;
        m.b_rn     = decl_b(b, nm.f("moe_rn"),     RAD_BF16, {T, E});
        m.b_logit  = decl_b(b, nm.f("moe_logits"), RAD_BF16, {T, m.n_expert});
        m.b_ids    = decl_b(b, nm.f("moe_ids"),    RAD_I32,  {T, K});
        m.b_ew     = decl_b(b, nm.f("moe_w"),      RAD_BF16, {T, K});
        m.b_es     = decl_b(b, nm.f("moe_es"),     RAD_BF16, {T, K});
        if (m.n_gu_fp8 < m.n_layer)
            m.b_hx = decl_b(b, nm.f("moe_h"),      RAD_BF16, {T, E});
        if (m.n_gu_fp8 > 0) {
            m.b_hq  = decl_b(b, nm.f("moe_hq"),    RAD_F8E4M3, {T, E});
            m.b_hqs = decl_b(b, nm.f("moe_hqs"),   RAD_F32,    {T, fp8_blocks(E)});
        }
        m.b_sorted = decl_b(b, nm.f("moe_sorted"), RAD_I32,  {P * K});
        m.b_eoff   = decl_b(b, nm.f("moe_eoff"),   RAD_I32,  {m.n_local + 1});
        m.b_ecnt   = decl_b(b, nm.f("moe_ecnt"),   RAD_I32,  {m.n_local});
        m.b_egu    = decl_b(b, nm.f("moe_egu"),    RAD_BF16, {P * K, 2 * m.n_ffe});
        m.b_eact   = decl_b(b, nm.f("moe_eact"),   RAD_BF16, {P * K, m.n_ffe});
        if (m.n_dn_fp8 > 0) {
            m.b_eq  = decl_b(b, nm.f("moe_eq"),    RAD_F8E4M3, {P * K, m.n_ffe});
            m.b_eqs = decl_b(b, nm.f("moe_eqs"),   RAD_F32,    {P * K, fp8_blocks(m.n_ffe)});
        }
        m.b_edn    = decl_b(b, nm.f("moe_edn"),    RAD_BF16, {P * K, E});
    }
    m.b_hout = decl_b(b, nm.f("h_out"), RAD_BF16, {g.max_logit_rows, E});

    /* ---- the drafter's taps, declared when the container carries a DFlash drafter and this
     * serve speculates. DFlash2 is refused by name: its convolutions and selector are another
     * block. */
    {
        const int n = Dflash1::taps(meta, ctx, m.n_layer, m.tap_layer, Model::MAX_TAPS);
        if (n < 0) return n;
        m.n_taps = n;
        if (n > 0) m.b_dfsrc = decl_b(b, nm.f("dflash_src"), RAD_BF16, {T, (int64_t)n * E});
    }

    m.b_logits = decl_b(b, nm.f("logits"), RAD_F32, {g.max_logit_rows, g.n_vocab});
    RAD_ARCH_TRY(rad_declare_logits(b, m.b_logits));

    /* ---- the vocabulary edges: one table, row-sharded with the vocabulary, read as the embedding
     * by `embed_lookup` and as the head by `logits_gemm`. Gemma ties them; a second copy would be
     * 1.4 GiB. */
    m.tok_src = nm.ckpt("%s.embed_tokens.weight", L);
    RAD_ARCH_TRY(map_copy(b, nm.f("token_embd.weight"), m.tok_src));
    RAD_ARCH_TRY(map_copy(b, nm.f("output_norm.weight"), nm.ckpt("%s.norm.weight", L)));
    m.w_tok   = decl_w(b, nm.f("token_embd.weight"), RAD_BF16, {g.n_vocab, E}, RAD_ACCESS_VOCAB,
                       RAD_SHARD_ROW, grp_model());
    m.w_onorm = decl_w(b, nm.f("output_norm.weight"), RAD_F32, {E}, RAD_ACCESS_PER_TOKEN,
                       RAD_SHARD_NONE, grp_model());

    m.op_embed = rw(b, RAD_OP(b, "embed_lookup",
                        RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n_embd", E),
                                   RAD_INT("n_vocab", g.n_vocab), RAD_STR("dtype", "bf16"),
                                   RAD_INT("vocab_offset", g.vocab_off), RAD_F64("mult", m.escale)),
                        RAD_WEIGHTS(m.w_tok)),
                    {}, {m.b_x});
    if (W > 1)
        m.op_embed_ar = rw(b, RAD_OP(b, "all_reduce",
                               RAD_PARAMS(RAD_INT("world_size", W), RAD_RANGE("numel", E, T * E),
                                          RAD_STR("dtype", "bf16"), RAD_INT("exact", 1)),
                               RAD_NOWEIGHTS),
                           {m.b_x}, {m.b_x});

    /* ---- small declaration helpers, each banded over rows up to the step's height unless
     * given another bound. */
    auto rmsnorm = [&](int64_t rows, int64_t n, rad_weight w, double mult, rad_buf in, rad_buf out) {
        rad_op h = w ? RAD_OP(b, "rmsnorm",
                              RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", n),
                                         RAD_F64("eps", eps), RAD_STR("dtype", "bf16"),
                                         RAD_F64("wadd", 0.0), RAD_F64("mult", mult)),
                              RAD_WEIGHTS(w))
                     : RAD_OP(b, "rmsnorm",
                              RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", n),
                                         RAD_F64("eps", eps), RAD_STR("dtype", "bf16"),
                                         RAD_F64("wadd", 0.0), RAD_F64("mult", mult)),
                              RAD_NOWEIGHTS);
        return rw(b, h, {in}, {out});
    };
    auto gemm = [&](int64_t rows, int64_t N, int64_t K, rad_weight w, rad_buf in, rad_buf out) {
        return rw(b, RAD_OP(b, "gemm_nt",
                         RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("N", N), RAD_INT("K", K),
                                    RAD_STR("dtype", "bf16")),
                         RAD_WEIGHTS(w)),
                  {in}, {out});
    };
    auto binop = [&](const char* op, int64_t rows, int64_t n, rad_buf a, rad_buf c, rad_buf out) {
        return rw(b, RAD_OP(b, op, RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", n),
                                              RAD_STR("dtype", "bf16")),
                            RAD_NOWEIGHTS),
                  {a, c}, {out});
    };
    auto act_mul = [&](int64_t rows, int64_t n, rad_buf in, rad_buf out) {
        return rw(b, RAD_OP(b, "act_mul",
                         RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", n),
                                    RAD_STR("act", "gelu_tanh"), RAD_STR("dtype", "bf16")),
                         RAD_NOWEIGHTS),
                  {in}, {out});
    };
    auto allreduce = [&](int64_t max_numel, rad_buf buf) {
        return rw(b, RAD_OP(b, "all_reduce",
                         RAD_PARAMS(RAD_INT("world_size", W), RAD_RANGE("numel", E, max_numel),
                                    RAD_STR("dtype", "bf16"), RAD_INT("exact", g.wire_exact),
                                    RAD_INT("min_bytes", g.wire_min_bytes)),
                         RAD_NOWEIGHTS),
                  {buf}, {buf});
    };
    auto attn = [&](const Kind& k, rad_buf q, rad_buf out, const char* op = "attn_paged") {
        return rw(b, RAD_OP(b, op,
                         RAD_PARAMS(RAD_RANGE("q_len", 1, T), RAD_INT("head_dim", k.hd),
                                    RAD_INT("gqa", k.nh / k.nkv), RAD_INT("causal", 1),
                                    RAD_INT("window", k.window), RAD_INT("n_head", k.nh),
                                    RAD_INT("block_size", RAD_KV_BLOCK),
                                    RAD_INT("max_seqs", g.max_seqs), RAD_INT("max_ctx", g.max_ctx),
                                    RAD_STR("q_dtype", "bf16"), RAD_STR("kv_dtype", g.kv_dtype),
                                    RAD_F64("scale", 1.0)),
                         RAD_NOWEIGHTS),
                  {q}, {out});
    };
    auto kv_store = [&](const Kind& k, rad_buf kb, rad_buf vb) {
        return rw(b, RAD_OP(b, "kv_store",
                         RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("head_dim", k.hd),
                                    RAD_INT("n_head_kv", k.nkv),
                                    RAD_INT("block_size", rad_kv_block_size(b, k.kv)),
                                    RAD_STR("kv_dtype", g.kv_dtype)),
                         RAD_NOWEIGHTS),
                  {kb, vb}, {});
    };

    /* The sandwich joins, expert_scale and attn_paged_qrow are each requested as one op and
     * declared as the chain where they do not resolve. Only libr4d declares them (device rows; not
     * libref or libavx), and declaring an op no loaded library declares is an error, so each is
     * checked first with rad_op_declared. A CPU-only build, a --kernels list without libr4d, or
     * the host backend runs the chain. The fused kernels round where the host chain rounds
     * (libr4d/r4d_norm_join_bf16.hip); on a card they differ from libr4d's chain only in reduction
     * order. libref deliberately has no row for them, so the chain path stays tested. */
    const bool has_join_a = rad_op_declared(b, "norm_add_norm") != 0;
    const bool has_join_r = rad_op_declared(b, "norm_add_norm_route") != 0;
    const bool has_join_f = rad_op_declared(b, "join_add_scale") != 0;
    const bool has_escale = rad_op_declared(b, "expert_scale") != 0;
    const bool has_qrow   = rad_op_declared(b, "attn_paged_qrow") != 0;
    int n_joins = 0, n_route = 0;

    const int A = RAD_ACCESS_PER_TOKEN, N = RAD_SHARD_NONE;
    /* Every layer's input norm gain, declared ahead of the layers: a feed-forward join writes the
     * next layer's input norm (join_add_scale's `y`), naming that gain before its layer is
     * declared. */
    for (int64_t l = 0; l < m.n_layer; ++l) {
        const long long ll = (long long)l;
        RAD_ARCH_TRY(map_copy(b, nm.f("blk.%lld.attn_norm.weight", ll),
                              nm.ckpt("%s.layers.%lld.input_layernorm.weight", L, ll)));
        m.layers[(size_t)l].w_anorm = decl_w(b, nm.f("blk.%lld.attn_norm.weight", ll), RAD_F32,
                                             {E}, A, N, grp_layer((int)l));
    }

    for (int64_t l = 0; l < m.n_layer; ++l) {
        Layer& y = m.layers[(size_t)l];
        y.full = full[(size_t)l];
        const Kind& k = y.full ? m.kf : m.ks;
        const long long ll = (long long)l;
        const int li = (int)l;
        const RadWeightGroup gl = grp_layer(li);
        auto src = [&](const char* s) { return nm.ckpt("%s.layers.%lld.%s", L, ll, s); };
        RAD_ARCH_TRY(rad_bind_layer_kv(b, li, k.kv));

        /* ------------------------------------------------ attention: weights */
        RAD_ARCH_TRY(map_copy(b, nm.f("blk.%lld.attn_q_norm.weight", ll), src("self_attn.q_norm.weight")));
        RAD_ARCH_TRY(map_copy(b, nm.f("blk.%lld.attn_k_norm.weight", ll), src("self_attn.k_norm.weight")));
        RAD_ARCH_TRY(map_copy(b, nm.f("blk.%lld.attn_output.weight", ll), src("self_attn.o_proj.weight")));
        RAD_ARCH_TRY(map_copy(b, nm.f("blk.%lld.attn_post_norm.weight", ll),
                              src("post_attention_layernorm.weight")));
        /* bf16 gains: `qk_norm_rope` reads its gains at the activation's width. */
        y.w_qn    = decl_w(b, nm.f("blk.%lld.attn_q_norm.weight", ll), RAD_BF16, {k.hd}, A, N, gl);
        y.w_kn    = decl_w(b, nm.f("blk.%lld.attn_k_norm.weight", ll), RAD_BF16, {k.hd}, A, N, gl);
        /* The o projection's format is known here, so a plain bf16 one declares w_o now — before
         * the post-norm and qkv, the order b4c04b6 declares them. Its bare gemm_nt op (op_o) is
         * declared below, where the attention output is written. A block fp8 one declares its
         * linear (o_lin) there, since the E4M3 band needs the attention output. */
        int f;
        RAD_ARCH_TRY(proj_format(b, nm.f("blk.%lld.attn_output.weight", ll), &f));
        y.fmt_o = f;
        if (!y.fmt_o) {
            y.w_o = decl_w(b, nm.f("blk.%lld.attn_output.weight", ll), RAD_BF16, {E, k.q()}, A,
                           RAD_SHARD_COL, gl);
            if (!y.w_o) return RAD_E_INVAL;
        }
        y.w_apost = decl_w(b, nm.f("blk.%lld.attn_post_norm.weight", ll), RAD_F32, {E}, A, N, gl);
        /* The attention input's bf16 plane (the norm's output), shared by q, k and v (the fused
         * qkv) and the q/k (the full layers). The E4M3 band is declared beside it where a
         * projection is block fp8, and the dense arm's gate_up reuses it when that linear is
         * fp8 too. */
        y.a_in.x = m.b_h;
        y.a_in.q = y.a_in.s = 0;
        if (!y.full) {
            /* One projection, q|k|v, three row parts: every rank takes its slice of each. The
             * format (bf16 or block fp8) is per weight (proj_format). */
            RAD_ARCH_TRY(map_concat(b, nm.f("blk.%lld.attn_qkv.weight", ll),
                                    { src("self_attn.q_proj.weight"), src("self_attn.k_proj.weight"),
                                      src("self_attn.v_proj.weight") }));
            int f;
            RAD_ARCH_TRY(proj_format(b, nm.f("blk.%lld.attn_qkv.weight", ll), &f));
            y.fmt_qkv = f;
            if (y.fmt_qkv) {
                /* The attention input's E4M3 band and scale: set before the linear is declared,
                 * so its GEMM declares the band as its activation. */
                if (!m.b_hqa) {
                    m.b_hqa  = decl_b(b, nm.f("attn_in.q"), RAD_F8E4M3, {T, E});
                    m.b_hqsa = decl_b(b, nm.f("attn_in.s"), RAD_F32, {T, fp8_blocks(E)});
                    if (!m.b_hqa || !m.b_hqsa) return RAD_E_INVAL;
                }
                y.a_in.q = m.b_hqa; y.a_in.s = m.b_hqsa;
                y.qkv_lin.mapped = true;
                RAD_ARCH_TRY(y.qkv_lin.declare(b, nm, g, nm.f("blk.%lld.attn_qkv", ll),
                                               k.q() + 2 * k.kv_dim(),
                                               E, RAD_SHARD_ROW, gl,
                                               { src("self_attn.q_proj.weight"), src("self_attn.k_proj.weight"),
                                                 src("self_attn.v_proj.weight") },
                                               y.a_in, m.b_qkv, 0,
                                               { k.q(), k.kv_dim(), k.kv_dim() }));
                if (k.kv_repl) {
                    const int64_t lo[3] = { R * k.q(), k.kv_off, k.kv_off };
                    const int64_t hi[3] = { lo[0] + k.q(), lo[1] + k.kv_dim(), lo[2] + k.kv_dim() };
                    const int64_t tot[3] = { nh_all * k.hd, k.nkv_all * k.hd, k.nkv_all * k.hd };
                    RAD_ARCH_TRY(y.qkv_lin.span_parts(b, lo, hi, tot, 3));
                }
                y.op_qin = rw(b, RAD_OP(b, "quant_act_fp8",
                                       RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", E),
                                                  RAD_INT("group", RAD_FP8_BLOCK),
                                                  RAD_STR("dtype", "bf16")),
                                       RAD_NOWEIGHTS),
                                 {m.b_h}, {m.b_hqa, m.b_hqsa});
                if (!y.op_qin) return RAD_E_INVAL;
                m.n_attn_fp8++;
            } else {
                /* b4c04b6's path: the fused [q|k|v] as a plain bf16 weight with three row parts;
                 * op_qkv (a bare gemm_nt) is declared with the attention ops below. */
                y.w_qkv = decl_w(b, nm.f("blk.%lld.attn_qkv.weight", ll), RAD_BF16,
                                 {k.q() + 2 * k.kv_dim(), E}, A, RAD_SHARD_ROW, gl, 0,
                                 {k.q(), k.kv_dim(), k.kv_dim()});
                if (!y.w_qkv) return RAD_E_INVAL;
                if (k.kv_repl) {
                    const int64_t lo[3] = { R * k.q(), k.kv_off, k.kv_off };
                    const int64_t hi[3] = { lo[0] + k.q(), lo[1] + k.kv_dim(), lo[2] + k.kv_dim() };
                    const int64_t tot[3] = { nh_all * k.hd, k.nkv_all * k.hd, k.nkv_all * k.hd };
                    RAD_ARCH_TRY(rad_weight_shard_span_parts(b, y.w_qkv, lo, hi, tot, 3));
                }
            }
        } else {
            if (!k.k_eq_v) {
                fprintf(stderr, "radiance: gemma4: full-attention layer %lld has a v_proj "
                                "(attention_k_eq_v false); this plugin serves K = V\n", ll);
                return RAD_E_UNSUPPORTED;
            }
            RAD_ARCH_TRY(map_copy(b, nm.f("blk.%lld.attn_q.weight", ll), src("self_attn.q_proj.weight")));
            RAD_ARCH_TRY(map_copy(b, nm.f("blk.%lld.attn_k.weight", ll), src("self_attn.k_proj.weight")));
            int f;
            RAD_ARCH_TRY(proj_format(b, nm.f("blk.%lld.attn_q.weight", ll), &f));
            y.fmt_q = f;
            RAD_ARCH_TRY(proj_format(b, nm.f("blk.%lld.attn_k.weight", ll), &f));
            y.fmt_k = f;
            /* The attention input's E4M3 band and scale, where q or k is block fp8: set before the
             * linears are declared, so their GEMMs declare the band as their activation. */
            if (y.fmt_q || y.fmt_k) {
                if (!m.b_hqa) {
                    m.b_hqa  = decl_b(b, nm.f("attn_in.q"), RAD_F8E4M3, {T, E});
                    m.b_hqsa = decl_b(b, nm.f("attn_in.s"), RAD_F32, {T, fp8_blocks(E)});
                    if (!m.b_hqa || !m.b_hqsa) return RAD_E_INVAL;
                }
                y.a_in.q = m.b_hqa; y.a_in.s = m.b_hqsa;
            }
            if (y.fmt_q) {
                y.q_lin.mapped = true;
                RAD_ARCH_TRY(y.q_lin.declare(b, nm, g, nm.f("blk.%lld.attn_q", ll), k.q(), E,
                                            RAD_SHARD_ROW, gl, { src("self_attn.q_proj.weight") },
                                            y.a_in, m.b_qf));
            } else {
                /* b4c04b6's path: a plain bf16 q; op_q is declared with the attention ops below. */
                y.w_q = decl_w(b, nm.f("blk.%lld.attn_q.weight", ll), RAD_BF16, {k.q(), E}, A,
                               RAD_SHARD_ROW, gl);
                if (!y.w_q) return RAD_E_INVAL;
            }
            /* k and v share the linear (k is v before its norm), so k's format is v's. */
            if (y.fmt_k) {
                y.k_lin.mapped = true;
                RAD_ARCH_TRY(y.k_lin.declare(b, nm, g, nm.f("blk.%lld.attn_k", ll), k.kv_dim(), E,
                                            RAD_SHARD_ROW, gl, { src("self_attn.k_proj.weight") },
                                            y.a_in, m.b_kf, 0, {}, k.kv_repl ? k.kv_off : 0,
                                            k.kv_repl ? k.kv_off + k.kv_dim() : 0));
            } else {
                /* b4c04b6's path: a plain bf16 k; op_k is declared with the attention ops below. */
                y.w_k = decl_w(b, nm.f("blk.%lld.attn_k.weight", ll), RAD_BF16, {k.kv_dim(), E},
                               A, RAD_SHARD_ROW, gl);
                if (!y.w_k) return RAD_E_INVAL;
                if (k.kv_repl)
                    RAD_ARCH_TRY(rad_weight_shard_span(b, y.w_k, k.kv_off, k.kv_off + k.kv_dim()));
            }
            if (y.fmt_q || y.fmt_k) {
                y.op_qin = rw(b, RAD_OP(b, "quant_act_fp8",
                                       RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", E),
                                                  RAD_INT("group", RAD_FP8_BLOCK),
                                                  RAD_STR("dtype", "bf16")),
                                       RAD_NOWEIGHTS),
                                 {m.b_h}, {m.b_hqa, m.b_hqsa});
                if (!y.op_qin) return RAD_E_INVAL;
                m.n_attn_fp8++;
            }
        }

        /* ------------------------------------------------ attention: ops, in issue order (the
         * attention op is declared ahead of its kv_store, which reads the block size off it). */
        if (!(l > 0 && m.layers[(size_t)l - 1].next_norm))
            y.op_anorm = rmsnorm(T, E, y.w_anorm, 1.0, m.b_x, m.b_h);
        if (!y.full) {
            if (!y.fmt_qkv)
                y.op_qkv = gemm(T, k.q() + 2 * k.kv_dim(), E, y.w_qkv, m.b_h, m.b_qkv);
            y.op_qknr = rw(b, RAD_OP(b, "qk_norm_rope",
                                RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("head_dim", k.hd),
                                           RAD_INT("n_head", k.nh), RAD_INT("n_head_kv", k.nkv),
                                           RAD_F64("theta", k.theta), RAD_F64("eps", eps),
                                           RAD_STR("mode", "neox"), RAD_INT("rotary_dim", k.hd),
                                           RAD_F64("wadd", 0.0), RAD_INT("v_norm", 1)),
                                RAD_WEIGHTS(y.w_qn, y.w_kn)),
                            {m.b_qkv}, {m.b_qkv});
            /* q is read in place, a column slice of the fused [q|k|v] row, by `attn_paged_qrow`
             * (attn_paged with q at its own row pitch). It is a separate op so no `--kernels`
             * order can hand the slice to a kernel that reads q only dense (which would refuse it
             * with RAD_E_STRIDE and stop the engine). This saves a launch and a [T, q] round trip
             * per sliding layer. Where the op is not declared or does not resolve, q is copied
             * into a dense block for attn_paged. Asked once for all sliding layers; even a miss
             * is the group's first op carrying a block_size, so rad_kv_block_size answers with
             * its RAD_KV_BLOCK. */
            if (has_qrow && m.qrow != 0) {
                y.op_attn = attn(k, m.b_qkv, m.b_atts, "attn_paged_qrow");
                m.qrow = y.op_attn ? 1 : 0;
            }
            if (!y.op_attn) {
                /* Declared here, not with the others: a buffer no op names is live for the whole
                 * program, and when q is read in place nothing names this one. */
                if (!m.b_qs) m.b_qs = decl_b(b, nm.f("q_s"), RAD_BF16, {T, k.q()});
                y.op_lift = rw(b, RAD_OP(b, "cast",
                                    RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", k.q()),
                                               RAD_STR("from", "bf16"), RAD_STR("to", "bf16")),
                                    RAD_NOWEIGHTS),
                                {m.b_qkv}, {m.b_qs});
                y.op_attn = attn(k, m.b_qs, m.b_atts);
            }
            y.op_store = kv_store(k, m.b_qkv, m.b_qkv);
            y.a_out.x = m.b_atts;   /* the attention output, o's input */
        } else {
            if (!y.fmt_q)
                y.op_q = gemm(T, k.q(), E, y.w_q, m.b_h, m.b_qf);
            if (!y.fmt_k)
                y.op_k = gemm(T, k.kv_dim(), E, y.w_k, m.b_h, m.b_kf);
            /* V first: the unit-gain norm of the raw k projection, before the key norm writes k. */
            y.op_vnorm = rmsnorm(T * k.nkv, k.hd, 0, 1.0, m.b_kf, m.b_vf);
            y.op_qn    = rmsnorm(T * k.nh, k.hd, y.w_qn, 1.0, m.b_qf, m.b_qf);
            y.op_kn    = rmsnorm(T * k.nkv, k.hd, y.w_kn, 1.0, m.b_kf, m.b_kf);
            y.op_qrope = rw(b, decl_full_rope(b, k, T, k.nh), {m.b_qf}, {m.b_qf});
            y.op_krope = rw(b, decl_full_rope(b, k, T, k.nkv), {m.b_kf}, {m.b_kf});
            y.op_attn  = attn(k, m.b_qf, m.b_attf);
            y.op_store = kv_store(k, m.b_kf, m.b_vf);
            y.a_out.x = m.b_attf;   /* the attention output, o's input */
        }
        /* o: bf16 or block fp8 per weight (fmt_o, set above). A block fp8 one declares its
         * linear (o_lin, op_qat_out) here, where the attention output's E4M3 band is known; a
         * plain bf16 one declared w_o above (before the post-norm and qkv) and declares its bare
         * gemm_nt op (op_o) here, over the attention output. */
        if (y.fmt_o) {
            /* The attention output's E4M3 band and scale: set before the linear is declared, so
             * its GEMM declares the band as its activation. The two classes have different row
             * widths (ks.q() and kf.q()), so they keep their own rows, as the e4b serve's
             * attention outputs do (arch/gemma4_bf16/gemma4_bf16.cpp, "attn_outs" and
             * "attn_outg"): one band per distinct K, at that K, never one band across two. */
            if (y.full) {
                if (!m.b_attnqg) {
                    m.b_attnqg  = decl_b(b, nm.f("attn_outg.q"), RAD_F8E4M3, {T, k.q()});
                    m.b_attnqsg = decl_b(b, nm.f("attn_outg.s"), RAD_F32, {T, fp8_blocks(k.q())});
                    if (!m.b_attnqg || !m.b_attnqsg) return RAD_E_INVAL;
                }
                y.a_out.q = m.b_attnqg; y.a_out.s = m.b_attnqsg;
            } else {
                if (!m.b_attnqs) {
                    m.b_attnqs  = decl_b(b, nm.f("attn_outs.q"), RAD_F8E4M3, {T, k.q()});
                    m.b_attnqss = decl_b(b, nm.f("attn_outs.s"), RAD_F32, {T, fp8_blocks(k.q())});
                    if (!m.b_attnqs || !m.b_attnqss) return RAD_E_INVAL;
                }
                y.a_out.q = m.b_attnqs; y.a_out.s = m.b_attnqss;
            }
            y.o_lin.mapped = true;
            RAD_ARCH_TRY(y.o_lin.declare(b, nm, g, nm.f("blk.%lld.attn_output", ll), E, k.q(),
                                        RAD_SHARD_COL, gl, { src("self_attn.o_proj.weight") },
                                        y.a_out, m.b_o));
            y.op_qat_out = rw(b, RAD_OP(b, "quant_act_fp8",
                                       RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", k.q()),
                                                  RAD_INT("group", RAD_FP8_BLOCK),
                                                  RAD_STR("dtype", "bf16")),
                                       RAD_NOWEIGHTS),
                                 {y.a_out.x}, {y.a_out.q, y.a_out.s});
            if (!y.op_qat_out) return RAD_E_INVAL;
            m.n_o_fp8++;
        } else {
            /* b4c04b6's path: a plain bf16 output projection; w_o is declared above, so only the
             * bare gemm_nt op is declared here, over the attention's bf16 output. */
            y.op_o = gemm(T, E, k.q(), y.w_o, y.a_out.x, m.b_o);
        }
        if (W > 1) y.op_ar_o = allreduce(T * E, m.b_o);
        /* The post-norm comes after the reduction, since it normalises the whole sum. Declared
         * below with the dense arm's pre-norm, as one `norm_add_norm` where a kernel serves it. */

        /* ------------------------------------------------ the dense arm */
        RAD_ARCH_TRY(map_copy(b, nm.f("blk.%lld.ffn_norm.weight", ll), src("pre_feedforward_layernorm.weight")));
        RAD_ARCH_TRY(map_concat(b, nm.f("blk.%lld.ffn_gate_up.weight", ll),
                                { src("mlp.gate_proj.weight"), src("mlp.up_proj.weight") }));
        RAD_ARCH_TRY(map_copy(b, nm.f("blk.%lld.ffn_down.weight", ll), src("mlp.down_proj.weight")));
        RAD_ARCH_TRY(map_copy(b, nm.f("blk.%lld.ffn_post_norm.weight", ll),
                              src("post_feedforward_layernorm.weight")));
        RAD_ARCH_TRY(map_copy(b, nm.f("blk.%lld.layer_scalar", ll), src("layer_scalar")));
        y.w_fnorm  = decl_w(b, nm.f("blk.%lld.ffn_norm.weight", ll), RAD_F32, {E}, A, N, gl);
        /* The dense arm's projections: bf16 or block fp8 per weight (proj_format). A block fp8
         * one takes the LinearFP8's gemm_nt_q over an E4M3 band (gu_lin/dn_lin, op_qff_in/
         * op_qff_out); a plain bf16 one keeps b4c04b6's bare gemm_nt (w_gu/w_dn, op_gu/op_dn). */
        RAD_ARCH_TRY(proj_format(b, nm.f("blk.%lld.ffn_gate_up.weight", ll), &f));
        y.fmt_dgu = f;
        RAD_ARCH_TRY(proj_format(b, nm.f("blk.%lld.ffn_down.weight", ll), &f));
        y.fmt_ddn = f;
        /* A block fp8 grid needs whole 128x128 scale blocks in both axes: [2 n_ff, E] for gate|up
         * and [E, n_ff] for down, so both must be multiples of 128. The checkpoint is padded to
         * n_ff before conversion (as the experts to 768), so a misaligned one is a bad container.
         * E is a multiple of 128 on every shape this plugin serves. */
        if ((y.fmt_dgu || y.fmt_ddn) &&
            (m.n_ff % RAD_FP8_BLOCK || E % RAD_FP8_BLOCK)) {
            fprintf(stderr, "radiance: gemma4: layer %lld's dense arm is block fp8, but the "
                            "feed-forward width %lld is not a whole number of %dx%d scale blocks. "
                            "Pad the dense intermediate to a multiple of %d before converting "
                            "(the experts are padded to 768 the same way), or keep ffn_gate_up "
                            "and ffn_down bf16 (no recipe rule for them)\n", (long long)ll,
                    (long long)m.n_ff, RAD_FP8_BLOCK, RAD_FP8_BLOCK, RAD_FP8_BLOCK);
            return RAD_E_UNSUPPORTED;
        }
        /* The dense arm's input is pre_feedforward_layernorm's output on the post-attention
         * residual -- a different tensor from the attention input (input_layernorm's output on the
         * pre-attention residual). So the E4M3 band and the quantiser that writes it are the dense
         * arm's own (ffn_in / op_qff_in), not the attention's, even when both are block fp8. The
         * attention join overwrites the normed plane (b_h) with the dense arm's input before
         * op_qff_in quantises it. Each band is set before its linear is declared, so the GEMM
         * declares it as an input. */
        y.a_ff_in.x = m.b_h;
        y.a_ff_out.x = m.b_act;
        if (y.fmt_dgu) {
            if (!m.b_ffnq) {
                m.b_ffnq  = decl_b(b, nm.f("ffn_in.q"), RAD_F8E4M3, {T, E});
                m.b_ffnqs = decl_b(b, nm.f("ffn_in.s"), RAD_F32, {T, fp8_blocks(E)});
                if (!m.b_ffnq || !m.b_ffnqs) return RAD_E_INVAL;
            }
            y.a_ff_in.q = m.b_ffnq; y.a_ff_in.s = m.b_ffnqs;
            y.gu_lin.mapped = true;
            RAD_ARCH_TRY(y.gu_lin.declare(b, nm, g, nm.f("blk.%lld.ffn_gate_up", ll), 2 * m.n_ff, E,
                                         RAD_SHARD_ROW, gl,
                                         { src("mlp.gate_proj.weight"), src("mlp.up_proj.weight") },
                                         y.a_ff_in, m.b_gu, 0, { m.n_ff, m.n_ff }));
            y.op_qff_in = rw(b, RAD_OP(b, "quant_act_fp8",
                                      RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", E),
                                                 RAD_INT("group", RAD_FP8_BLOCK),
                                                 RAD_STR("dtype", "bf16")),
                                      RAD_NOWEIGHTS),
                          {m.b_h}, {m.b_ffnq, m.b_ffnqs});
            if (!y.op_qff_in) return RAD_E_INVAL;
            m.n_dgu_fp8++;
        } else {
            /* b4c04b6's path: a plain bf16 gate|up with two row parts; op_gu (a bare gemm_nt) is
             * declared with the dense arm's ops below. */
            y.w_gu = decl_w(b, nm.f("blk.%lld.ffn_gate_up.weight", ll), RAD_BF16, {2 * m.n_ff, E},
                            A, RAD_SHARD_ROW, gl, 0, {m.n_ff, m.n_ff});
            if (!y.w_gu) return RAD_E_INVAL;
        }
        if (y.fmt_ddn) {
            if (!m.b_actq) {
                m.b_actq  = decl_b(b, nm.f("act.q"), RAD_F8E4M3, {T, m.n_ff});
                m.b_actqs = decl_b(b, nm.f("act.s"), RAD_F32, {T, fp8_blocks(m.n_ff)});
                if (!m.b_actq || !m.b_actqs) return RAD_E_INVAL;
            }
            y.a_ff_out.q = m.b_actq; y.a_ff_out.s = m.b_actqs;
            y.dn_lin.mapped = true;
            RAD_ARCH_TRY(y.dn_lin.declare(b, nm, g, nm.f("blk.%lld.ffn_down", ll), E, m.n_ff,
                                         RAD_SHARD_COL, gl, { src("mlp.down_proj.weight") },
                                         y.a_ff_out, m.b_ff2));
            y.op_qff_out = rw(b, RAD_OP(b, "quant_act_fp8",
                                       RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", m.n_ff),
                                                  RAD_INT("group", RAD_FP8_BLOCK),
                                                  RAD_STR("dtype", "bf16")),
                                       RAD_NOWEIGHTS),
                                 {m.b_act}, {m.b_actq, m.b_actqs});
            if (!y.op_qff_out) return RAD_E_INVAL;
            m.n_ddn_fp8++;
        } else {
            /* b4c04b6's path: a plain bf16 down; op_dn (a bare gemm_nt) is declared with the
             * dense arm's ops below. */
            y.w_dn = decl_w(b, nm.f("blk.%lld.ffn_down.weight", ll), RAD_BF16, {E, m.n_ff}, A,
                           RAD_SHARD_COL, gl);
            if (!y.w_dn) return RAD_E_INVAL;
        }
        y.w_fpost  = decl_w(b, nm.f("blk.%lld.ffn_post_norm.weight", ll), RAD_F32, {E}, A, N, gl);
        /* bf16 and one element: the reference multiplies the bf16 stream by it. */
        y.w_scalar = decl_w(b, nm.f("blk.%lld.layer_scalar", ll), RAD_BF16, {1}, A, N, gl);

        /* The routed arm's two input norm gains (the router's and the experts' pre-norm) are
         * declared here, before the attention join, which writes both inputs where
         * `norm_add_norm_route` is served; an op can only name weights already declared. */
        if (m.moe) {
            RAD_ARCH_TRY(map_copy(b, nm.f("blk.%lld.ffn_norm_exps.weight", ll),
                                  src("pre_feedforward_layernorm_2.weight")));
            RAD_ARCH_TRY(map_copy(b, nm.f("blk.%lld.ffn_gate_inp.scale", ll), src("router.scale")));
            y.w_enorm  = decl_w(b, nm.f("blk.%lld.ffn_norm_exps.weight", ll), RAD_F32, {E}, A, N,
                                gl);
            y.w_rscale = decl_w(b, nm.f("blk.%lld.ffn_gate_inp.scale", ll), RAD_F32, {E}, A, N, gl);
        }

        /* The attention join. On a layer whose gate_up is block fp8 it also writes the routed
         * arm's two inputs: the router's norm (rmsnorm with mult hidden^-0.5) and the experts'
         * E4M3 codes (as rmsnorm_quant_fp8), saving two launches and two reads of x per layer.
         * Otherwise norm_add_norm, else the chain. */
        if (has_join_r && m.moe && y.gu_fp8)
            y.op_join_r = rw(b, RAD_OP(b, "norm_add_norm_route",
                                    RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", E),
                                               RAD_F64("eps", eps), RAD_STR("dtype", "bf16"),
                                               RAD_F64("mult", 1.0 / std::sqrt((double)E)),
                                               RAD_INT("group", RAD_FP8_BLOCK)),
                                    RAD_WEIGHTS(y.w_apost, y.w_fnorm, y.w_rscale, y.w_enorm)),
                             {m.b_o, m.b_x}, {m.b_x, m.b_h, m.b_rn, m.b_hq, m.b_hqs});
        if (has_join_a && !y.op_join_r)
            y.op_join_a = rw(b, RAD_OP(b, "norm_add_norm",
                                    RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", E),
                                               RAD_F64("eps", eps), RAD_STR("dtype", "bf16")),
                                    RAD_WEIGHTS(y.w_apost, y.w_fnorm)),
                             {m.b_o, m.b_x}, {m.b_x, m.b_h});
        if (!y.op_join_a && !y.op_join_r) {
            y.op_apost = rmsnorm(T, E, y.w_apost, 1.0, m.b_o, m.b_o);
            y.op_add_a = binop("add", T, E, m.b_x, m.b_o, m.b_x);
            y.op_fnorm = rmsnorm(T, E, y.w_fnorm, 1.0, m.b_x, m.b_h);
        }
        /* The dense arm's remaining op. A block fp8 projection is the LinearFP8's GEMM, issued in
         * the step as `gu_lin.step` / `dn_lin.step` behind its quantiser; a plain bf16 one is a
         * bare gemm_nt (op_gu / op_dn), declared here. */
        if (!y.fmt_dgu) y.op_gu = gemm(T, 2 * m.n_ff, E, y.w_gu, m.b_h, m.b_gu);
        y.op_act   = act_mul(T, m.n_ff, m.b_gu, m.b_act);
        if (!y.fmt_ddn) y.op_dn = gemm(T, E, m.n_ff, y.w_dn, m.b_act, m.b_ff2);

        /* ------------------------------------------------ the routed arm */
        if (m.moe) {
            const int64_t P = m.moe_rows, K = m.top_k, NL = m.n_local;
            RAD_ARCH_TRY(map_copy(b, nm.f("blk.%lld.ffn_post_norm1.weight", ll),
                                  src("post_feedforward_layernorm_1.weight")));
            RAD_ARCH_TRY(map_copy(b, nm.f("blk.%lld.ffn_post_norm2.weight", ll),
                                  src("post_feedforward_layernorm_2.weight")));
            RAD_ARCH_TRY(map_copy(b, nm.f("blk.%lld.ffn_gate_inp.weight", ll), src("router.proj.weight")));
            RAD_ARCH_TRY(map_copy(b, nm.f("blk.%lld.ffn_exp_scale", ll), src("router.per_expert_scale")));
            y.w_fpost1 = decl_w(b, nm.f("blk.%lld.ffn_post_norm1.weight", ll), RAD_F32, {E}, A, N, gl);
            y.w_fpost2 = decl_w(b, nm.f("blk.%lld.ffn_post_norm2.weight", ll), RAD_F32, {E}, A, N, gl);
            /* The router is replicated (rad_block_moe_fp8.h): every rank routes every token the
             * same way from the same residual stream. */
            y.w_router = decl_w(b, nm.f("blk.%lld.ffn_gate_inp.weight", ll), RAD_BF16,
                                {m.n_expert, E}, A, N, gl);
            y.w_escale = decl_w(b, nm.f("blk.%lld.ffn_exp_scale", ll), RAD_BF16, {m.n_expert}, A,
                                N, gl);
            /* The experts: this rank's run of whole experts (name maps and encodings were settled
             * before the buffers). Each projection's handles are declared in its GEMM's table
             * order, since a table is a run of consecutively declared handles: bf16 is one run in
             * expert order; block fp8 is the even local experts' codes, then the odd ones', then
             * the scale views in the same two runs (`moe_gemm_q` takes two tables by parity). Codes
             * and scale plane are two views of one stored weight and one movement unit (slot 0
             * gate_up, 1 down). */
            auto experts = [&](bool fp8, const char* what, int slot, int64_t rows, int64_t cols,
                               std::vector<rad_weight>& wc, std::vector<rad_weight>& ws) {
                wc.assign((size_t)NL, 0);
                ws.clear();
                if (!fp8) {
                    for (int64_t e = 0; e < NL; ++e) {
                        const long long ge = (long long)(m.expert_base + e);
                        wc[(size_t)e] = decl_w(b, nm.f("blk.%lld.ffn_%s_exps.%lld.weight", ll, what, ge),
                                               RAD_BF16, {rows, cols}, RAD_ACCESS_CONDITIONAL, N,
                                               grp_expert_slot(li, (int)e, slot));
                        if (!wc[(size_t)e]) return RAD_E_INVAL;
                    }
                    return RAD_OK;
                }
                ws.assign((size_t)NL, 0);
                const int64_t half = NL / 2;
                for (int pass = 0; pass < 2; ++pass)          /* codes, then scales */
                    for (int par = 0; par < 2; ++par)         /* even, then odd */
                        for (int64_t i = 0; i < half; ++i) {
                            const int64_t e = 2 * i + par;
                            const long long ge = (long long)(m.expert_base + e);
                            const char* wn = nm.f("blk.%lld.ffn_%s_exps.%lld.weight", ll, what, ge);
                            rad_weight& h = (pass ? ws : wc)[(size_t)(par * half + i)];
                            h = pass ? decl_view(b, nm.f("blk.%lld.ffn_%s_exps.%lld.scale", ll, what, ge),
                                                 wn, "scale", RAD_BF16,
                                                 {fp8_blocks(rows), fp8_blocks(cols)},
                                                 RAD_ACCESS_CONDITIONAL, N,
                                                 grp_expert_slot(li, (int)e, slot))
                                     : decl_view(b, wn, nullptr, "codes", RAD_F8E4M3, {rows, cols},
                                                 RAD_ACCESS_CONDITIONAL, N,
                                                 grp_expert_slot(li, (int)e, slot));
                            if (!h) return RAD_E_INVAL;
                        }
                return RAD_OK;
            };
            RAD_ARCH_TRY(experts(y.gu_fp8, "gate_up", 0, 2 * m.n_ffe, E, y.w_egu, y.w_egus));
            RAD_ARCH_TRY(experts(y.dn_fp8, "down", 1, E, m.n_ffe, y.w_edn, y.w_edns));
            /* An fp8 projection's op takes its weights in its table operands' order: even codes,
             * even scales, odd codes, odd scales. */
            auto tables = [&](const std::vector<rad_weight>& wc, const std::vector<rad_weight>& ws) {
                const size_t h = wc.size() / 2;
                std::vector<rad_weight> t;
                t.insert(t.end(), wc.begin(), wc.begin() + (long)h);
                t.insert(t.end(), ws.begin(), ws.begin() + (long)h);
                t.insert(t.end(), wc.begin() + (long)h, wc.end());
                t.insert(t.end(), ws.begin() + (long)h, ws.end());
                return t;
            };

            y.op_rnorm  = rmsnorm(P, E, y.w_rscale, 1.0 / std::sqrt((double)E), m.b_x, m.b_rn);
            y.op_router = gemm(P, m.n_expert, E, y.w_router, m.b_rn, m.b_logit);
            y.op_topk   = rw(b, RAD_OP(b, "router_topk",
                                  RAD_PARAMS(RAD_RANGE("M", 1, P), RAD_INT("n_expert", m.n_expert),
                                             RAD_INT("top_k", K), RAD_INT("norm", 1),
                                             RAD_STR("dtype", "bf16")),
                                  RAD_NOWEIGHTS),
                              {m.b_logit}, {m.b_ids, m.b_ew});
            /* per_expert_scale[expert] times the routing weight: one launch where `expert_scale` is
             * served, otherwise the [n_expert, 1] table gathered by id and a `mul`; the same bf16
             * product either way (docs/OPS.md). */
            if (has_escale)
                y.op_expert_scale = rw(b, RAD_OP(b, "expert_scale",
                                           RAD_PARAMS(RAD_RANGE("M", 1, P),
                                                      RAD_INT("n_expert", m.n_expert),
                                                      RAD_INT("top_k", K), RAD_STR("dtype", "bf16")),
                                           RAD_WEIGHTS(y.w_escale)),
                                       {m.b_ids, m.b_ew}, {m.b_ew});
            if (!y.op_expert_scale) {
                y.op_escale = rw(b, RAD_OP(b, "embed_lookup",
                                      RAD_PARAMS(RAD_RANGE("M", 1, P * K), RAD_INT("n_embd", 1),
                                                 RAD_INT("n_vocab", m.n_expert), RAD_STR("dtype", "bf16")),
                                      RAD_WEIGHTS(y.w_escale)),
                                  {m.b_ids}, {m.b_es});
                y.op_emul   = binop("mul", P, K, m.b_ew, m.b_es, m.b_ew);
            }
            /* The experts' input, pre_feedforward_layernorm_2 of the stream. For an fp8 gate_up it
             * is normed and quantised in one pass (`rmsnorm_quant_fp8`) with no bf16 copy, since
             * the fp8 GEMM reads only codes and scales. */
            if (y.gu_fp8) {
                y.op_enorm = RAD_OP(b, "rmsnorm_quant_fp8",
                                    RAD_PARAMS(RAD_RANGE("M", 1, P), RAD_INT("n", E),
                                               RAD_F64("eps", eps), RAD_INT("group", RAD_FP8_BLOCK),
                                               RAD_STR("dtype", "bf16"), RAD_F64("wadd", 0.0)),
                                    RAD_WEIGHTS(y.w_enorm));
                y.op_enorm = rw(b, y.op_enorm, {m.b_x}, {m.b_hq, m.b_hqs});
            } else {
                y.op_enorm = rmsnorm(P, E, y.w_enorm, 1.0, m.b_x, m.b_hx);
            }
            y.op_scatter = rw(b, RAD_OP(b, "moe_scatter",
                                   RAD_PARAMS(RAD_RANGE("M", 1, P), RAD_INT("n_expert", NL),
                                              RAD_INT("top_k", K),
                                              RAD_INT("expert_base", m.expert_base)),
                                   RAD_NOWEIGHTS),
                               {m.b_ids}, {m.b_sorted, m.b_eoff, m.b_ecnt});
            /* The router, its top-k and the sort in one launch at decode heights, where each is a
             * small workgroup's work behind a full dispatch. `router_topk_scatter` fuses top-k and
             * sort, bounded by the sort's single-workgroup form (kMoeSortRows routing slots);
             * `router_gemm_topk_scatter` adds the router GEMM, up to the skinny GEMM's decode band.
             * Both are byte-identical to the separate launches (docs/OPS.md). The per-expert scale
             * and the experts' input norm sit between them in issue order and read only the ids
             * and weights the fused op writes. Declared after every buffer they name; a late
             * declaration only lengthens a buffer's planned life (rad_block_moe_fp8.h). */
            {
                const int64_t sort_rows = P * K <= kMoeSortRows ? P : kMoeSortRows / K;
                if (sort_rows > 0 && rad_op_declared(b, "router_topk_scatter"))
                    y.op_topk_scatter = rw(b, RAD_OP(b, "router_topk_scatter",
                                               RAD_PARAMS(RAD_RANGE("M", 1, sort_rows),
                                                          RAD_INT("n_expert", m.n_expert),
                                                          RAD_INT("n_local", NL), RAD_INT("top_k", K),
                                                          RAD_INT("norm", 1), RAD_STR("dtype", "bf16"),
                                                          RAD_INT("expert_base", m.expert_base)),
                                               RAD_NOWEIGHTS),
                                           {m.b_logit}, {m.b_ids, m.b_ew, m.b_sorted, m.b_eoff, m.b_ecnt});
                if (y.op_topk_scatter) {
                    y.topk_scatter_rows = sort_rows;
                    const int64_t fr = sort_rows < kMoeRouterFusedRows ? sort_rows : kMoeRouterFusedRows;
                    if (rad_op_declared(b, "router_gemm_topk_scatter"))
                        y.op_router_fused = rw(b, RAD_OP(b, "router_gemm_topk_scatter",
                                               RAD_PARAMS(RAD_RANGE("M", 1, fr), RAD_INT("K", E),
                                                          RAD_INT("n_expert", m.n_expert),
                                                          RAD_INT("n_local", NL), RAD_INT("top_k", K),
                                                          RAD_INT("norm", 1), RAD_STR("dtype", "bf16"),
                                                          RAD_INT("expert_base", m.expert_base)),
                                               RAD_WEIGHTS(y.w_router)),
                                           {m.b_rn},
                                           {m.b_logit, m.b_ids, m.b_ew, m.b_sorted, m.b_eoff, m.b_ecnt});
                    if (y.op_router_fused) y.router_fused_rows = fr;
                }
            }
            /* The two grouped GEMMs use different a_order: gate_up reads the block input, one row
             * per token, gathered through sorted_tok; down reads gate_up's product, already one row
             * per (token, slot) in scatter order (rad_block_moe_fp8.h). */
            if (y.gu_fp8) {
                const std::vector<rad_weight> tab = tables(y.w_egu, y.w_egus);
                y.op_egu = rw(b, rad_decl_op(b, "moe_gemm_q",
                                     RAD_PARAMS(RAD_RANGE("M", 1, P), RAD_INT("N", 2 * m.n_ffe),
                                                RAD_INT("K", E), RAD_INT("n_expert", NL),
                                                RAD_INT("top_k", K), RAD_INT("group", RAD_FP8_BLOCK),
                                                RAD_STR("a_order", "token"), RAD_STR("dtype", "fp8a8")),
                                     tab.data(), (int)tab.size()),
                              {m.b_hq, m.b_hqs, m.b_sorted, m.b_eoff}, {m.b_egu});
            } else {
                y.op_egu = rw(b, rad_decl_op(b, "moe_gemm",
                                     RAD_PARAMS(RAD_RANGE("M", 1, P), RAD_INT("N", 2 * m.n_ffe),
                                                RAD_INT("K", E), RAD_INT("n_expert", NL),
                                                RAD_INT("top_k", K), RAD_STR("a_order", "token"),
                                                RAD_STR("dtype", "bf16")),
                                     y.w_egu.data(), (int)NL),
                              {m.b_hx, m.b_sorted, m.b_eoff}, {m.b_egu});
            }
            /* gelu_tanh(gate) * up over the two column halves. An fp8 down then quantises the
             * product on its own launch: libr4d's fused gated quantiser is compiled for silu. */
            y.op_eact = act_mul(P * K, m.n_ffe, m.b_egu, m.b_eact);
            if (y.dn_fp8) {
                y.op_eq = rw(b, RAD_OP(b, "quant_act_fp8",
                                    RAD_PARAMS(RAD_RANGE("M", 1, P * K), RAD_INT("n", m.n_ffe),
                                               RAD_INT("group", RAD_FP8_BLOCK),
                                               RAD_STR("dtype", "bf16")),
                                    RAD_NOWEIGHTS),
                             {m.b_eact}, {m.b_eq, m.b_eqs});
                const std::vector<rad_weight> tab = tables(y.w_edn, y.w_edns);
                y.op_edn = rw(b, rad_decl_op(b, "moe_gemm_q",
                                     RAD_PARAMS(RAD_RANGE("M", 1, P), RAD_INT("N", E),
                                                RAD_INT("K", m.n_ffe), RAD_INT("n_expert", NL),
                                                RAD_INT("top_k", K), RAD_INT("group", RAD_FP8_BLOCK),
                                                RAD_STR("a_order", "sorted"), RAD_STR("dtype", "fp8a8")),
                                     tab.data(), (int)tab.size()),
                              {m.b_eq, m.b_eqs, m.b_sorted, m.b_eoff}, {m.b_edn});
            } else {
                y.op_edn = rw(b, rad_decl_op(b, "moe_gemm",
                                     RAD_PARAMS(RAD_RANGE("M", 1, P), RAD_INT("N", E),
                                                RAD_INT("K", m.n_ffe), RAD_INT("n_expert", NL),
                                                RAD_INT("top_k", K), RAD_STR("a_order", "sorted"),
                                                RAD_STR("dtype", "bf16")),
                                     y.w_edn.data(), (int)NL),
                              {m.b_eact, m.b_sorted, m.b_eoff}, {m.b_edn});
            }
            {
                rad_buf rd[3] = { m.b_edn, m.b_ew, m.b_sorted };
                rad_buf wr[1] = { m.b_ff2 };
                y.op_gather = RAD_OP(b, "moe_gather",
                                     RAD_PARAMS(RAD_RANGE("M", 1, P), RAD_INT("n", E),
                                                RAD_INT("top_k", K), RAD_STR("dtype", "bf16"),
                                                RAD_STR("act", "none")),
                                     RAD_NOWEIGHTS);
                if (!y.op_gather) return RAD_E_INVAL;
                rad_op_reads(b, y.op_gather, rd, 3);
                rad_op_writes(b, y.op_gather, wr, 1);
            }
            if (!y.op_enorm || !y.op_egu || !y.op_edn || (y.dn_fp8 && !y.op_eq)) return RAD_E_INVAL;
            if (W > 1) y.op_ar_f = allreduce(2 * T * E, m.b_ff2);
            if (has_join_f)
            {
                /* The join also applies the norm that reads its x (the next layer's input norm, or
                 * the final norm after the last layer), saving a launch and a read of x. */
                const rad_weight w_next = l + 1 < m.n_layer ? m.layers[(size_t)l + 1].w_anorm
                                                            : m.w_onorm;
                y.op_join_f = rw(b, RAD_OP(b, "join_add_scale",
                                        RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", E),
                                                   RAD_F64("eps", eps), RAD_STR("dtype", "bf16")),
                                        RAD_WEIGHTS(y.w_fpost1, y.w_fpost2, y.w_fpost, y.w_scalar,
                                                    w_next)),
                                 {m.b_ff2, m.b_x}, {m.b_x, m.b_h});
                if (y.op_join_f) { y.next_norm = true; y.w_next = w_next; }
            }
            if (!y.op_join_f) {
                y.op_fpost1 = rmsnorm(T, E, y.w_fpost1, 1.0, m.b_ff2, m.b_ff2);
                y.op_fpost2 = rmsnorm(T, E, y.w_fpost2, 1.0, m.b_ff2, m.b_ff2);
                y.op_fsum   = binop("add", T, E, m.b_ff2, m.b_ff2, m.b_h);
                y.op_fpost  = rmsnorm(T, E, y.w_fpost, 1.0, m.b_h, m.b_h);
            }
        } else {
            if (W > 1) y.op_ar_f = allreduce(T * E, m.b_ff2);
            y.op_fpost = rmsnorm(T, E, y.w_fpost, 1.0, m.b_ff2, m.b_h);
        }
        if (!y.op_join_f) {
            y.op_add_f = binop("add", T, E, m.b_x, m.b_h, m.b_x);
            y.op_scale = rw(b, RAD_OP(b, "mul_weight",
                                   RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", E),
                                              RAD_STR("dtype", "bf16"), RAD_INT("scalar", 1)),
                                   RAD_WEIGHTS(y.w_scalar)),
                               {m.b_x}, {m.b_x});
        }
        n_joins += (y.op_join_a || y.op_join_r ? 1 : 0) + (y.op_join_f ? 1 : 0);
        n_route += y.op_join_r ? 1 : 0;

        /* The tap: a row copy of the layer's output into its column slice, declared here after
         * the layer's last op because step() issues it here and declaration order is the
         * planner's liveness. Declared after the whole trunk instead, `dflash_src` would look
         * born at the end and could alias buffers every layer writes (e.g. `moe_edn`), corrupting
         * what the drafter reads while the output stays correct. */
        for (int t = 0; t < m.n_taps; ++t)
            if (m.tap_layer[t] == (int)l && !y.op_tap)
                y.op_tap = rw(b, RAD_OP(b, "cast",
                                  RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", E),
                                             RAD_STR("from", "bf16"), RAD_STR("to", "bf16")),
                                  RAD_NOWEIGHTS),
                              {m.b_x}, {m.b_dfsrc});
    }

    /* ---- the prefill overlap (trunk_overlap). Requires a reduction to hide, a routed arm whose
     * passes divide a slice, and every join fused (the slices issue only the fused forms). Exact
     * wire only, since nothing shows the lossy wire gives a slice the same bits as the whole; on
     * the exact wire the two slices reproduce the whole chunk's text and logprobs exactly. The two
     * buffers the second lane reduces in place leave the arena's sharing (rad_buf_concurrent);
     * both already live across the trunk, so this only costs sharing with the drafter's and the
     * head's buffers. */
    m.overlap = W > 1 && m.moe && g.wire_exact && T >= 2 * m.moe_rows;
    for (const Layer& y : m.layers)
        m.overlap = m.overlap && (y.op_join_a || y.op_join_r) && y.op_join_f && y.next_norm &&
                    y.op_ar_o && y.op_ar_f;
    /* ---- the two arms side by side (trunk), in a step that runs whole: the dense arm on the
     * second lane beside the routed arm, which needs nothing from it until the feed-forward join.
     * At decode the dense arm is three latency-bound launches (~36 us against the routed arm's
     * ~120 us per layer on 4x R9700), so it hides behind the experts' bandwidth. No collective
     * rides it, so the reductions stay on lane 0. Its buffers leave the arena's sharing. */
    m.arms = m.moe;
    /* ---- the calibration tap. It reads each dense linear's bf16 input where trunk issues the
     * linear, so a calibration runs every step whole and on one lane. The files are named after
     * the weights the 31B's w4a8 container quantises (gemma4_bf16: blk.N.attn_qkv, attn_o,
     * ffn_gate_up, ffn_down), which a GPTQ recipe reads with calib=DIR: the Hessians of the bf16
     * model, whose activations a quantised container's own tap would see through its quantisers.
     * The routed arm is not tapped. */
    if (calib_dir()) {
        m.overlap = false;
        m.arms = false;
        RAD_ARCH_TRY(calib_layers("gemma4", "RADIANCE_G4_CALIB_LAYERS", (int64_t)m.layers.size(),
                                  &m.calib_lo, &m.calib_hi));
        for (int64_t l = m.calib_lo; l < m.calib_hi; ++l) {
            Layer& y = m.layers[(size_t)l];
            const Kind& k = y.full ? m.kf : m.ks;
            const int i = (int)l;
            RAD_ARCH_TRY(y.tap_in.declare(b, nm, T, nm.f("blk.%d.attn_in", i), m.b_h, E));
            RAD_ARCH_TRY(y.tap_o.declare(b, nm, T, nm.f("blk.%d.attn_o", i),
                                         y.full ? m.b_attf : m.b_atts, k.q()));
            RAD_ARCH_TRY(y.tap_gu.declare(b, nm, T, nm.f("blk.%d.ffn_gate_up", i), m.b_h, E));
            RAD_ARCH_TRY(y.tap_dn.declare(b, nm, T, nm.f("blk.%d.ffn_down", i), m.b_act, m.n_ff));
        }
        m.calib = true;
        m.tap_live = true;
    }
    if (m.overlap) RAD_ARCH_TRY(rad_buf_concurrent(b, m.b_o));
    if (m.overlap || m.arms) RAD_ARCH_TRY(rad_buf_concurrent(b, m.b_ff2));
    if (m.arms)
        for (rad_buf bb : { m.b_h, m.b_gu, m.b_act }) RAD_ARCH_TRY(rad_buf_concurrent(b, bb));

    if (m.layers.empty() || !m.layers.back().next_norm)
        m.op_onorm = rmsnorm(T, E, m.w_onorm, 1.0, m.b_x, m.b_h);
    m.op_gather = rw(b, RAD_OP(b, "gather_rows",
                          RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows), RAD_INT("n", E),
                                     RAD_STR("dtype", "bf16")),
                          RAD_NOWEIGHTS),
                      {m.b_h}, {m.b_hout});
    m.op_logits = rw(b, RAD_OP(b, "logits_gemm",
                          RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows),
                                     RAD_INT("n_vocab", g.n_vocab), RAD_INT("n_embd", E),
                                     RAD_STR("dtype", "bf16")),
                          RAD_WEIGHTS(m.w_tok)),
                      {m.b_hout}, {m.b_logits});
    /* Final logit softcapping, cap * tanh(x / cap) over the f32 logits (`logit_softcap`, served by
     * libref, libavx and libr4d). Without it greedy decoding is unchanged (the cap is strictly
     * increasing) but sampling draws from a sharper distribution, so the startup log warns. */
    if (m.softcap > 0.0) {
        m.op_cap = rw(b, RAD_OP(b, "logit_softcap",
                           RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows),
                                      RAD_INT("n", g.n_vocab), RAD_F64("cap", m.softcap),
                                      RAD_STR("dtype", "f32")),
                           RAD_NOWEIGHTS),
                       {m.b_logits}, {m.b_logits});
        if (!m.op_cap)
            rad_note(b, "warning: no kernel serves `logit_softcap` (load libr4d or libavx), so "
                        "the logits skip %g * tanh(x / %g): greedy output is unchanged, sampled "
                        "output draws from a sharper distribution", m.softcap, m.softcap);
    }

    /* The drafter last: declaration order is the buffer planner's liveness. */
    if (m.n_taps > 0)
        RAD_ARCH_TRY(declare_dflash(b, meta, ctx, m, (int)m.n_layer));

    int nfull = 0;
    for (int f : full) nfull += f;
    rad_note(b, "rank %d/%d: %lld layers (%d full attention %lld x %lld over %lld kv%s, %lld "
                "sliding %lld x %lld over %lld kv, window %lld); dense ffn %lld; %s; vocab "
                "[%lld,%lld) tied",
             R, W, (long long)m.n_layer, nfull, (long long)m.kf.nh, (long long)m.kf.hd,
             (long long)m.kf.nkv, m.kf.kv_repl ? " replicated" : "",
             (long long)(m.n_layer - nfull), (long long)m.ks.nh, (long long)m.ks.hd,
             (long long)m.ks.nkv, (long long)m.ks.window, (long long)m.n_ff,
             m.moe ? "routed: experts [base, base + local) of the model's, top-k" : "no routed arm",
             (long long)g.vocab_off, (long long)(g.vocab_off + g.n_vocab));
    rad_note(b, "sandwich joins: %d of %lld fused (norm_add_norm / join_add_scale)%s",
             n_joins, (long long)(m.moe ? 2 * m.n_layer : m.n_layer),
             n_joins == 0 ? " -- not served, the rmsnorm / add / mul_weight chain" : "");
    if (m.moe && m.n_gu_fp8 > 0)
        rad_note(b, "routed inputs: %d of %d fp8 layers take the router's norm and the experts' "
                    "codes from the attention join (norm_add_norm_route)%s",
                 n_route, m.n_gu_fp8,
                 n_route ? "" : " -- the rmsnorm and rmsnorm_quant_fp8 launches instead");
    if (m.ks.nh > 0)
        rad_note(b, "sliding attention: q %s", m.qrow == 1
                    ? "read in the fused qkv row (attn_paged_qrow)"
                    : "lifted into a dense block for attn_paged (attn_paged_qrow not served)");
    if (m.moe) {
        auto how = [&](int n_fp8) {
            return n_fp8 == m.n_layer ? "block fp8" : n_fp8 == 0 ? "bf16" : "mixed";
        };
        rad_note(b, "routed arm: %lld local experts from %lld of %lld, top %lld, %lld wide; "
                    "gate_up %s (%d of %lld layers fp8), down %s (%d fp8); passes of %lld tokens",
                 (long long)m.n_local, (long long)m.expert_base, (long long)m.n_expert,
                 (long long)m.top_k, (long long)m.n_ffe, how(m.n_gu_fp8), m.n_gu_fp8,
                 (long long)m.n_layer, how(m.n_dn_fp8), m.n_dn_fp8, (long long)m.moe_rows);
        if (m.n_attn_fp8 || m.n_o_fp8 || m.n_dgu_fp8 || m.n_ddn_fp8)
            rad_note(b, "trunk linears block fp8: attention input %d of %lld layers, "
                        "attention output (o) %d, the dense arm's gate|up %d, down %d; "
                        "the others plain bf16",
                     m.n_attn_fp8, (long long)m.n_layer, m.n_o_fp8, m.n_dgu_fp8, m.n_ddn_fp8);
        if (W > 1)
            rad_note(b, "prefill overlap: %s", m.overlap
                        ? "a chunk of two routed passes or more runs as two slices, each slice's "
                          "all-reduces on a second stream beside the other's compute"
                        : !g.wire_exact ? "off (the lossy all-reduce wire)"
                        : T < 2 * m.moe_rows ? "off (a step holds fewer than two routed passes)"
                        : "off (the sandwich joins are not fused)");
        rad_note(b, "the two arms: in a step that runs whole, the dense arm on a second stream "
                    "beside the routed");
    }
    if (m.kf.rot_pairs < m.kf.hd / 2)
        rad_note(b, "full layers: proportional rope, %lld of %lld frequency pairs rotating at "
                    "theta %g over the whole %lld-wide head and the rest at frequency zero",
                 (long long)m.kf.rot_pairs, (long long)(m.kf.hd / 2), m.kf.theta,
                 (long long)m.kf.hd);
    return RAD_OK;
}

/* ============================================================== step */

/* The routed arm over rows [first, first + rows) of a T-token step, in passes of m.moe_rows,
 * writing its partial into rows [dst, dst + rows) of the join: [T, 2T) for a whole step, or right
 * after the slice's dense rows for a slice (trunk_overlap). */
static void routed(RadCtx* c, const Model& m, const Layer& y, int64_t T, int64_t first,
                   int64_t rows, int64_t dst) {
    const int64_t E = m.E, K = m.top_k, NL = m.n_local, NE = m.n_expert;
    const int64_t end = first + rows;
    for (int64_t r0 = first; r0 < end; r0 += m.moe_rows) {
        const int64_t n = (end - r0 < m.moe_rows) ? (end - r0) : m.moe_rows;
        int32_t* const counts = rad_route_counts(c, (int)(&y - m.layers.data()), NL);
        const RadOperand ecnt = counts ? praw(counts, RAD_I32, NL) : brows(m.b_ecnt, NL);
        if (!y.op_join_r)   /* the attention join wrote the router's input otherwise */
            RAD_ISSUE_N(c, y.op_rnorm, n, brow_slice(m.b_x, r0, n, E), RAD_W(y.w_rscale),
                        brow_slice(m.b_rn, r0, n, E));
        /* The router, its top-k and the sort in one, two or three launches (see declare). */
        const bool rfused = y.op_router_fused && n <= y.router_fused_rows;
        const bool pair = !rfused && y.op_topk_scatter && n <= y.topk_scatter_rows;
        if (rfused) {
            RAD_ISSUE_N(c, y.op_router_fused, n, brow_slice(m.b_rn, r0, n, E), RAD_W(y.w_router),
                        RAD_NONE, brow_slice(m.b_logit, r0, n, NE),
                        brow_slice(m.b_ids, r0, n, K), brow_slice(m.b_ew, r0, n, K),
                        brows(m.b_sorted, n * K), brows(m.b_eoff, NL + 1), ecnt, RAD_NONE);
        } else {
            RAD_ISSUE_N(c, y.op_router, n, brow_slice(m.b_rn, r0, n, E), RAD_W(y.w_router),
                        brow_slice(m.b_logit, r0, n, NE));
            if (pair)
                RAD_ISSUE_N(c, y.op_topk_scatter, n, brow_slice(m.b_logit, r0, n, NE),
                            brow_slice(m.b_ids, r0, n, K), brow_slice(m.b_ew, r0, n, K),
                            brows(m.b_sorted, n * K), brows(m.b_eoff, NL + 1), ecnt);
            else
                RAD_ISSUE_N(c, y.op_topk, n, brow_slice(m.b_logit, r0, n, NE),
                            brow_slice(m.b_ids, r0, n, K), brow_slice(m.b_ew, r0, n, K));
        }
        /* The ids and gathered scales are read as flat [n * K] vectors over the same bytes. */
        int32_t* ids = (int32_t*)rad_buf_ptr(c, m.b_ids);
        uint16_t* es = (uint16_t*)rad_buf_ptr(c, m.b_es);
        if (y.op_expert_scale) {
            RAD_ISSUE_N(c, y.op_expert_scale, n, brow_slice(m.b_ids, r0, n, K), RAD_W(y.w_escale),
                        brow_slice(m.b_ew, r0, n, K));
        } else {
            RAD_ISSUE_N(c, y.op_escale, n * K, praw(ids ? ids + r0 * K : nullptr, RAD_I32, n * K),
                        RAD_W(y.w_escale), praw2(es ? es + r0 * K : nullptr, RAD_BF16, n * K, 1));
            RAD_ISSUE_N(c, y.op_emul, n, brow_slice(m.b_ew, r0, n, K), brow_slice(m.b_es, r0, n, K),
                        brow_slice(m.b_ew, r0, n, K));
        }
        /* rmsnorm_quant_fp8's operands: x, residual (absent), w, q, scale, out_bf16 (absent);
         * issued only where the attention join did not already write the codes. */
        if (y.gu_fp8 && !y.op_join_r)
            RAD_ISSUE_N(c, y.op_enorm, n, brow_slice(m.b_x, r0, n, E), RAD_NONE, RAD_W(y.w_enorm),
                        brow_slice(m.b_hq, r0, n, E), brow_slice(m.b_hqs, r0, n, E / RAD_FP8_BLOCK),
                        RAD_NONE);
        else if (!y.gu_fp8)
            RAD_ISSUE_N(c, y.op_enorm, n, brow_slice(m.b_x, r0, n, E), RAD_W(y.w_enorm),
                        brow_slice(m.b_hx, r0, n, E));
        if (!rfused && !pair)
            RAD_ISSUE_N(c, y.op_scatter, n, brow_slice(m.b_ids, r0, n, K), brows(m.b_sorted, n * K),
                        brows(m.b_eoff, NL + 1), ecnt);
        /* An fp8 projection's tables: the first handle of each parity's run and its length --
         * even codes, even scales, odd codes, odd scales (declare). */
        const int64_t H = NL / 2;
        if (y.gu_fp8)
            RAD_ISSUE_N(c, y.op_egu, n, brow_slice(m.b_hq, r0, n, E),
                        brow_slice(m.b_hqs, r0, n, E / RAD_FP8_BLOCK),
                        RAD_WTAB(y.w_egu[0], H), RAD_WTAB(y.w_egus[0], H),
                        brows(m.b_sorted, n * K), brows(m.b_eoff, NL + 1),
                        RAD_WTAB(y.w_egu[(size_t)H], H), RAD_WTAB(y.w_egus[(size_t)H], H),
                        brows(m.b_egu, n * K));
        else
            RAD_ISSUE_N(c, y.op_egu, n, brow_slice(m.b_hx, r0, n, E), RAD_WTAB(y.w_egu[0], NL),
                        brows(m.b_sorted, n * K), brows(m.b_eoff, NL + 1), brows(m.b_egu, n * K));
        RAD_ISSUE_N(c, y.op_eact, n * K, bcol(m.b_egu, 0, m.n_ffe, n * K),
                    bcol(m.b_egu, m.n_ffe, m.n_ffe, n * K), brows(m.b_eact, n * K));
        if (y.dn_fp8) {
            RAD_ISSUE_N(c, y.op_eq, n * K, brows(m.b_eact, n * K), brows(m.b_eq, n * K),
                        brows(m.b_eqs, n * K));
            RAD_ISSUE_N(c, y.op_edn, n, brows(m.b_eq, n * K), brows(m.b_eqs, n * K),
                        RAD_WTAB(y.w_edn[0], H), RAD_WTAB(y.w_edns[0], H),
                        brows(m.b_sorted, n * K), brows(m.b_eoff, NL + 1),
                        RAD_WTAB(y.w_edn[(size_t)H], H), RAD_WTAB(y.w_edns[(size_t)H], H),
                        brows(m.b_edn, n * K));
        } else {
            RAD_ISSUE_N(c, y.op_edn, n, brows(m.b_eact, n * K), RAD_WTAB(y.w_edn[0], NL),
                        brows(m.b_sorted, n * K), brows(m.b_eoff, NL + 1), brows(m.b_edn, n * K));
        }
        /* The routed partial into its rows of the join. */
        RAD_ISSUE_N(c, y.op_gather, n, brows(m.b_edn, n * K), brow_slice(m.b_ew, r0, n, K),
                    brows(m.b_sorted, n * K), RAD_NONE, RAD_NONE,
                    brow_slice(m.b_ff2, dst + (r0 - first), n, E));
        if (r0 + n >= T) {
            RadRouting rt{};
            rt.expert_ids    = ids;
            rt.expert_w      = nullptr;   /* bf16 weights; the field is const float* (moe_fp8.h) */
            rt.expert_count  = counts ? counts : (const int32_t*)rad_buf_ptr(c, m.b_ecnt);
            rt.sorted_tok    = (const int32_t*)rad_buf_ptr(c, m.b_sorted);
            rt.expert_offset = (const int32_t*)rad_buf_ptr(c, m.b_eoff);
            rt.top_k         = K;
            rt.n_expert      = NL;
            rad_route_report(c, (int)(&y - m.layers.data()), &rt);
        }
    }
}

/* A layer's attention between its projections and its output projection, over the whole step:
 * the norms and the rotaries, the cache write, the attention. */
static void attend(RadCtx* c, const Model& m, const Layer& y, size_t li, const RadBatch* batch) {
    const int64_t T = batch->n_tok;
    const RadOperand pos = praw(batch->positions, RAD_I32, T);
    const RadOperand cu  = praw(batch->cu_seqlens, RAD_I32, batch->n_seq + 1);
    const Kind& k = y.full ? m.kf : m.ks;
    const RadKVGroupBatch* kvb = kv_batch(batch, k.kv);
    const int32_t* slot  = kvb ? kvb->slot_mapping : nullptr;
    const int32_t* table = kvb ? kvb->block_table  : nullptr;
    const int32_t* used  = kvb ? kvb->seqused      : nullptr;
    const RadOperand bt  = praw2(table, RAD_I32, batch->n_seq, kvb ? kvb->block_table_pitch : 0);
    const RadOperand su  = praw(used, RAD_I32, batch->n_seq);

    if (!y.full) {
        const int64_t qd = k.q(), kvd = k.kv_dim();
        RAD_ISSUE(c, y.op_qknr, brows(m.b_qkv, T), pos, RAD_W(y.w_qn), RAD_W(y.w_kn));
        RAD_ISSUE(c, y.op_store, bcol(m.b_qkv, qd, kvd, T), bcol(m.b_qkv, qd + kvd, kvd, T),
                  praw(slot, RAD_I32, T), kv_cache(k.kv, (int)li));
        if (y.op_lift) RAD_ISSUE(c, y.op_lift, bcol(m.b_qkv, 0, qd, T), brows(m.b_qs, T));
        RAD_ISSUE_N(c, y.op_attn, batch->max_q_len,
                    y.op_lift ? brows(m.b_qs, T) : bcol(m.b_qkv, 0, qd, T),
                    kv_cache(k.kv, (int)li), bt, su, RAD_NONE, RAD_NONE, cu, brows(m.b_atts, T));
    } else {
        RAD_ISSUE_N(c, y.op_vnorm, T * k.nkv, brows(m.b_kf, T), RAD_NONE, brows(m.b_vf, T));
        RAD_ISSUE_N(c, y.op_qn, T * k.nh, brows(m.b_qf, T), RAD_W(y.w_qn), brows(m.b_qf, T));
        RAD_ISSUE_N(c, y.op_kn, T * k.nkv, brows(m.b_kf, T), RAD_W(y.w_kn), brows(m.b_kf, T));
        RAD_ISSUE(c, y.op_qrope, brows(m.b_qf, T), pos);
        RAD_ISSUE(c, y.op_krope, brows(m.b_kf, T), pos);
        RAD_ISSUE(c, y.op_store, brows(m.b_kf, T), brows(m.b_vf, T), praw(slot, RAD_I32, T),
                  kv_cache(k.kv, (int)li));
        RAD_ISSUE_N(c, y.op_attn, batch->max_q_len, brows(m.b_qf, T), kv_cache(k.kv, (int)li),
                    bt, su, RAD_NONE, RAD_NONE, cu, brows(m.b_attf, T));
    }
}

/* The trunk over the whole step, the dense arm beside the routed one where the model says so. */
static void trunk(RadCtx* c, const Model& m, const RadBatch* batch) {
    const int64_t T = batch->n_tok, E = m.E;
    bool lanes_ok = true;
    for (size_t li = 0; li < m.layers.size(); ++li) {
        const Layer& y = m.layers[li];
        if (y.op_anorm) RAD_ISSUE(c, y.op_anorm, brows(m.b_x, T), RAD_W(y.w_anorm), brows(m.b_h, T));
        if (y.op_qin) RAD_ISSUE_N(c, y.op_qin, T, brows(m.b_h, T), brows(m.b_hqa, T),
                                  brows(m.b_hqsa, T));
        if (!y.full) {
            if (y.fmt_qkv)
                y.qkv_lin.step(c, y.a_in, m.b_qkv, T, 0, T, 0);
            else
                RAD_ISSUE(c, y.op_qkv, brows(m.b_h, T), RAD_W(y.w_qkv), brows(m.b_qkv, T));
        } else {
            if (y.fmt_q)
                y.q_lin.step(c, y.a_in, m.b_qf, T, 0, T, 0);
            else
                RAD_ISSUE(c, y.op_q, brows(m.b_h, T), RAD_W(y.w_q), brows(m.b_qf, T));
            if (y.fmt_k)
                y.k_lin.step(c, y.a_in, m.b_kf, T, 0, T, 0);
            else
                RAD_ISSUE(c, y.op_k, brows(m.b_h, T), RAD_W(y.w_k), brows(m.b_kf, T));
        }
        y.tap_in.step(c, m.b_h, T, m.tap_live);
        attend(c, m, y, li, batch);
        if (y.op_qat_out) RAD_ISSUE_N(c, y.op_qat_out, T,
                                      brows(y.full ? m.b_attf : m.b_atts, T),
                                      brows(y.full ? m.b_attnqg : m.b_attnqs, T),
                                      brows(y.full ? m.b_attnqsg : m.b_attnqss, T));
        if (y.fmt_o)
            y.o_lin.step(c, y.a_out, m.b_o, T, 0, T, 0);
        else
            RAD_ISSUE(c, y.op_o, brows(y.full ? m.b_attf : m.b_atts, T), RAD_W(y.w_o),
                      brows(m.b_o, T));
        y.tap_o.step(c, y.full ? m.b_attf : m.b_atts, T, m.tap_live);
        if (y.op_ar_o) RAD_ISSUE_N(c, y.op_ar_o, T * E, brows(m.b_o, T), RAD_NONE);
        if (y.op_join_r) {
            RAD_ISSUE(c, y.op_join_r, brows(m.b_o, T), RAD_W(y.w_apost), brows(m.b_x, T),
                      RAD_W(y.w_fnorm), brows(m.b_h, T), RAD_W(y.w_rscale), brows(m.b_rn, T),
                      RAD_W(y.w_enorm), brows(m.b_hq, T), brows(m.b_hqs, T));
        } else if (y.op_join_a) {
            RAD_ISSUE(c, y.op_join_a, brows(m.b_o, T), RAD_W(y.w_apost), brows(m.b_x, T),
                      RAD_W(y.w_fnorm), brows(m.b_h, T));
        } else {
            RAD_ISSUE(c, y.op_apost, brows(m.b_o, T), RAD_W(y.w_apost), brows(m.b_o, T));
            RAD_ISSUE(c, y.op_add_a, brows(m.b_x, T), brows(m.b_o, T), brows(m.b_x, T));
            RAD_ISSUE(c, y.op_fnorm, brows(m.b_x, T), RAD_W(y.w_fnorm), brows(m.b_h, T));
        }

        /* The dense arm into rows [0, T) of the join. With side-by-side arms it runs on lane 1
         * behind the attention join, and lane 0 joins it back before the reduction. */
        if (m.arms)
            lanes_ok = lanes_ok && rad_lane_join(c, 0, 1) == RAD_OK && rad_lane(c, 1) == RAD_OK;
        if (y.op_qff_in) RAD_ISSUE_N(c, y.op_qff_in, T, brows(m.b_h, T), brows(m.b_ffnq, T),
                                     brows(m.b_ffnqs, T));
        if (y.fmt_dgu)
            y.gu_lin.step(c, y.a_ff_in, m.b_gu, T, 0, T, 0);
        else
            RAD_ISSUE(c, y.op_gu, brows(m.b_h, T), RAD_W(y.w_gu), brows(m.b_gu, T));
        y.tap_gu.step(c, m.b_h, T, m.tap_live);
        RAD_ISSUE(c, y.op_act, bcol(m.b_gu, 0, m.n_ff, T), bcol(m.b_gu, m.n_ff, m.n_ff, T),
                  brows(m.b_act, T));
        if (y.op_qff_out) RAD_ISSUE_N(c, y.op_qff_out, T, brows(m.b_act, T),
                                      brows(m.b_actq, T), brows(m.b_actqs, T));
        if (y.fmt_ddn)
            y.dn_lin.step(c, y.a_ff_out, m.b_ff2, T, 0, T, 0);
        else
            RAD_ISSUE(c, y.op_dn, brows(m.b_act, T), RAD_W(y.w_dn), brows(m.b_ff2, T));
        y.tap_dn.step(c, m.b_act, T, m.tap_live);
        if (m.arms) lanes_ok = rad_lane(c, 0) == RAD_OK && lanes_ok;
        if (m.moe) {
            routed(c, m, y, T, 0, T, T);
            if (m.arms) lanes_ok = rad_lane_join(c, 1, 0) == RAD_OK && lanes_ok;
            if (y.op_ar_f) RAD_ISSUE_N(c, y.op_ar_f, 2 * T * E, brows(m.b_ff2, 2 * T), RAD_NONE);
            if (y.op_join_f) {
                RAD_ISSUE(c, y.op_join_f, brows(m.b_ff2, T), RAD_W(y.w_fpost1),
                          brow_slice(m.b_ff2, T, T, E), RAD_W(y.w_fpost2), RAD_W(y.w_fpost),
                          brows(m.b_x, T), RAD_W(y.w_scalar), RAD_W(y.w_next), brows(m.b_h, T));
            } else {
                RAD_ISSUE(c, y.op_fpost1, brows(m.b_ff2, T), RAD_W(y.w_fpost1), brows(m.b_ff2, T));
                RAD_ISSUE(c, y.op_fpost2, brow_slice(m.b_ff2, T, T, E), RAD_W(y.w_fpost2),
                          brow_slice(m.b_ff2, T, T, E));
                RAD_ISSUE(c, y.op_fsum, brows(m.b_ff2, T), brow_slice(m.b_ff2, T, T, E), brows(m.b_h, T));
                RAD_ISSUE(c, y.op_fpost, brows(m.b_h, T), RAD_W(y.w_fpost), brows(m.b_h, T));
            }
        } else {
            if (y.op_ar_f) RAD_ISSUE_N(c, y.op_ar_f, T * E, brows(m.b_ff2, T), RAD_NONE);
            RAD_ISSUE(c, y.op_fpost, brows(m.b_ff2, T), RAD_W(y.w_fpost), brows(m.b_h, T));
        }
        if (!y.op_join_f) {
            RAD_ISSUE(c, y.op_add_f, brows(m.b_x, T), brows(m.b_h, T), brows(m.b_x, T));
            RAD_ISSUE(c, y.op_scale, brows(m.b_x, T), RAD_W(y.w_scalar), brows(m.b_x, T));
        }

        /* The tap comes after the layer scalar: HF's hidden_states[i + 1] is the decoder layer's
         * return value, which includes it. */
        for (int t = 0; t < m.n_taps && y.op_tap; ++t) {
            if (m.tap_layer[t] != (int)li) continue;
            RAD_ISSUE(c, y.op_tap, brows(m.b_x, T),
                      bcol(m.b_dfsrc, (int64_t)t * E, E, T));
        }
    }
    if (!lanes_ok)
        rad_step_fail(c, "gemma4: the dense arm's second lane could not be ordered against the "
                         "first");
}

/* ============================================================== the prefill overlap */
/* A prefill chunk in two slices, each slice's all-reduces on the second lane (rad_lane) beside
 * the other slice's compute. A layer reduces T x E after attention and 2T x E (both arms) after the
 * feed-forward; at tp 4 on 4x R9700 the reductions were about half of a long prefill (~16.5 GB/s
 * per rank on the link against ~8 ms of compute per layer). Run whole, compute and reduction
 * alternate; cut in two, one slice reduces while the other computes:
 *
 *   lane 0  o(A) o(B) . nan(A) ff(A) . nan(B) ff(B) . jas(A) qkv(A) . jas(B) qkv(B) attn o(A) ..
 *   lane 1       ar_o(A)    ar_o(B)       ar_f(A)         ar_f(B)
 *
 * Attention runs whole: it reads every row's keys, and its batch bounds describe the whole step.
 * Everything else (projections, joins, both arms, and the reduction, which folds each word in fp32
 * in ascending rank order) is row-wise.
 *
 * Same kernels, so same bits (core/runtime/ctx.h, the second lane's fourth rule). The cut is a
 * whole number of routed passes from the first row, so the routed arm makes the same passes as the
 * whole step, and both slices are at least one pass (2048 rows), above every row band of the
 * projections, joins, activation and reduction (the GEMM's at 16 and 64, the reduction's one-shot
 * edge at 524288 elements). No row result depends on the row count, so the output matches the
 * whole step's.
 *
 * Ordering: each reduction rides lane 1 behind a join from lane 0, which holds its producer; lane 0
 * waits for lane 1 before the reduction's consumer. A join orders behind everything its lane has
 * issued, so each wait goes after the lane-0 work that does not need it and before the next
 * reduction, which fixes the issue order below. The embedding's reduction stays on lane 0, before
 * lane 1's first join, so the collectives keep one order on every rank; the runtime joins lane 1
 * back at the end of the step. */

/* The first row of slice B, or 0 for a step that runs whole: the whole number of routed passes
 * nearest half the step, so both slices are at least one pass. */
static int64_t split_at(const Model& m, int64_t T) {
    if (!m.overlap || T < 2 * m.moe_rows) return 0;
    const int64_t P = m.moe_rows;
    return P * ((T + P) / (2 * P));
}

/* Rows [r0, r0 + n) of a layer's projections: q|k|v on a sliding layer, q and k on a full one.
 * Where the input's quantiser is declared (a block fp8 projection), it writes the E4M3 band first. */
static void project(RadCtx* c, const Model& m, const Layer& y, int64_t r0, int64_t n) {
    const RadOperand h = brow_slice(m.b_h, r0, n, m.E);
    if (y.op_qin)
        RAD_ISSUE_N(c, y.op_qin, n, h,
                    brow_slice(m.b_hqa, r0, n, m.E),
                    brow_slice(m.b_hqsa, r0, n, m.E / RAD_FP8_BLOCK));
    if (!y.full) {
        if (y.fmt_qkv)
            y.qkv_lin.step(c, y.a_in, m.b_qkv, n, r0, n, r0);
        else
            RAD_ISSUE_N(c, y.op_qkv, n, h, RAD_W(y.w_qkv),
                        brow_slice(m.b_qkv, r0, n, m.ks.q() + 2 * m.ks.kv_dim()));
    } else {
        if (y.fmt_q)
            y.q_lin.step(c, y.a_in, m.b_qf, n, r0, n, r0);
        else
            RAD_ISSUE_N(c, y.op_q, n, h, RAD_W(y.w_q), brow_slice(m.b_qf, r0, n, m.kf.q()));
        if (y.fmt_k)
            y.k_lin.step(c, y.a_in, m.b_kf, n, r0, n, r0);
        else
            RAD_ISSUE_N(c, y.op_k, n, h, RAD_W(y.w_k),
                        brow_slice(m.b_kf, r0, n, m.kf.kv_dim()));
    }
}

/* Rows [r0, r0 + n) of the output projection. */
static void out_proj(RadCtx* c, const Model& m, const Layer& y, int64_t r0, int64_t n) {
    const int64_t q = y.full ? m.kf.q() : m.ks.q();
    if (y.fmt_o) {
        if (y.op_qat_out)
            RAD_ISSUE_N(c, y.op_qat_out, n, brow_slice(y.full ? m.b_attf : m.b_atts, r0, n, q),
                        brow_slice(y.full ? m.b_attnqg : m.b_attnqs, r0, n, q),
                        brow_slice(y.full ? m.b_attnqsg : m.b_attnqss, r0, n, q / RAD_FP8_BLOCK));
        y.o_lin.step(c, y.a_out, m.b_o, n, r0, n, r0);
    } else {
        RAD_ISSUE_N(c, y.op_o, n, brow_slice(y.full ? m.b_attf : m.b_atts, r0, n, q), RAD_W(y.w_o),
                    brow_slice(m.b_o, r0, n, m.E));
    }
}

/* Rows [r0, r0 + n) from the attention join to the arms' partials, once those rows' attention
 * reduction is done. The partials land in rows [2 r0, 2 r0 + 2n) of the join, dense then routed,
 * so the slice's feed-forward reduction is one run. */
static void arms(RadCtx* c, const Model& m, const Layer& y, int64_t T, int64_t r0, int64_t n) {
    const int64_t E = m.E, F = m.n_ff;
    if (y.op_join_r)
        RAD_ISSUE_N(c, y.op_join_r, n, brow_slice(m.b_o, r0, n, E), RAD_W(y.w_apost),
                    brow_slice(m.b_x, r0, n, E), RAD_W(y.w_fnorm), brow_slice(m.b_h, r0, n, E),
                    RAD_W(y.w_rscale), brow_slice(m.b_rn, r0, n, E), RAD_W(y.w_enorm),
                    brow_slice(m.b_hq, r0, n, E), brow_slice(m.b_hqs, r0, n, E / RAD_FP8_BLOCK));
    else
        RAD_ISSUE_N(c, y.op_join_a, n, brow_slice(m.b_o, r0, n, E), RAD_W(y.w_apost),
                    brow_slice(m.b_x, r0, n, E), RAD_W(y.w_fnorm), brow_slice(m.b_h, r0, n, E));
    if (y.op_qff_in)
        RAD_ISSUE_N(c, y.op_qff_in, n, brow_slice(m.b_h, r0, n, E),
                    brow_slice(m.b_ffnq, r0, n, E),
                    brow_slice(m.b_ffnqs, r0, n, E / RAD_FP8_BLOCK));
    if (y.fmt_dgu)
        y.gu_lin.step(c, y.a_ff_in, m.b_gu, n, r0, n, r0);
    else
        RAD_ISSUE_N(c, y.op_gu, n, brow_slice(m.b_h, r0, n, E), RAD_W(y.w_gu),
                    brow_slice(m.b_gu, r0, n, 2 * F));
    RAD_ISSUE_N(c, y.op_act, n, bcol_at(m.b_gu, r0, 2 * F, 0, F, n),
                bcol_at(m.b_gu, r0, 2 * F, F, F, n), brow_slice(m.b_act, r0, n, F));
    if (y.op_qff_out)
        RAD_ISSUE_N(c, y.op_qff_out, n, brow_slice(m.b_act, r0, n, F),
                    brow_slice(m.b_actq, r0, n, F),
                    brow_slice(m.b_actqs, r0, n, F / RAD_FP8_BLOCK));
    if (y.fmt_ddn)
        y.dn_lin.step(c, y.a_ff_out, m.b_ff2, n, r0, n, 2 * r0);
    else
        RAD_ISSUE_N(c, y.op_dn, n, brow_slice(m.b_act, r0, n, F), RAD_W(y.w_dn),
                    brow_slice(m.b_ff2, 2 * r0, n, E));
    routed(c, m, y, T, r0, n, 2 * r0 + n);
}

/* Rows [r0, r0 + n) of layer li's feed-forward join (with the next norm it writes), once their
 * reduction is done, and the drafter's taps of those rows. */
static void join_ff(RadCtx* c, const Model& m, size_t li, int64_t r0, int64_t n) {
    const Layer& y = m.layers[li];
    const int64_t E = m.E;
    RAD_ISSUE_N(c, y.op_join_f, n, brow_slice(m.b_ff2, 2 * r0, n, E), RAD_W(y.w_fpost1),
                brow_slice(m.b_ff2, 2 * r0 + n, n, E), RAD_W(y.w_fpost2), RAD_W(y.w_fpost),
                brow_slice(m.b_x, r0, n, E), RAD_W(y.w_scalar), RAD_W(y.w_next),
                brow_slice(m.b_h, r0, n, E));
    for (int t = 0; t < m.n_taps && y.op_tap; ++t) {
        if (m.tap_layer[t] != (int)li) continue;
        RAD_ISSUE_N(c, y.op_tap, n, brow_slice(m.b_x, r0, n, E),
                    bcol_at(m.b_dfsrc, r0, (int64_t)m.n_taps * E, (int64_t)t * E, E, n));
    }
}

static void trunk_overlap(RadCtx* c, const Model& m, const RadBatch* batch, int64_t cut) {
    const int64_t T = batch->n_tok, E = m.E;
    const int64_t a0 = 0, an = cut, b0 = cut, bn = T - cut;
    bool lanes_ok = true;
    /* An in-place all-reduce over `rows` rows of `buf` from `row`, on lane 1 behind everything
     * lane 0 has issued, including its producer. */
    auto reduce = [&](rad_op op, rad_buf buf, int64_t row, int64_t rows) {
        lanes_ok = lanes_ok && rad_lane_join(c, 0, 1) == RAD_OK && rad_lane(c, 1) == RAD_OK;
        RAD_ISSUE_N(c, op, rows * E, brow_slice(buf, row, rows, E), RAD_NONE);
        lanes_ok = rad_lane(c, 0) == RAD_OK && lanes_ok;
    };
    /* Lane 0 behind every reduction issued so far. */
    auto join_back = [&] { lanes_ok = rad_lane_join(c, 1, 0) == RAD_OK && lanes_ok; };

    const size_t L = m.layers.size();
    for (size_t li = 0; li < L; ++li) {
        const Layer& y = m.layers[li];
        if (li == 0) {
            RAD_ISSUE(c, y.op_anorm, brows(m.b_x, T), RAD_W(y.w_anorm), brows(m.b_h, T));
            project(c, m, y, a0, an);
            project(c, m, y, b0, bn);
        } else {
            join_ff(c, m, li - 1, a0, an);   /* its reduction was waited for last layer */
            project(c, m, y, a0, an);
            join_back();                     /* the last layer's feed-forward, slice B */
            join_ff(c, m, li - 1, b0, bn);
            project(c, m, y, b0, bn);
        }
        attend(c, m, y, li, batch);
        out_proj(c, m, y, a0, an);
        reduce(y.op_ar_o, m.b_o, a0, an);
        out_proj(c, m, y, b0, bn);
        join_back();                         /* attention, slice A */
        reduce(y.op_ar_o, m.b_o, b0, bn);
        arms(c, m, y, T, a0, an);
        join_back();                         /* attention, slice B */
        reduce(y.op_ar_f, m.b_ff2, 2 * a0, 2 * an);
        arms(c, m, y, T, b0, bn);
        join_back();                         /* the feed-forward, slice A */
        reduce(y.op_ar_f, m.b_ff2, 2 * b0, 2 * bn);
    }
    join_ff(c, m, L - 1, a0, an);
    join_back();                             /* the last feed-forward, slice B */
    join_ff(c, m, L - 1, b0, bn);
    if (!lanes_ok)
        rad_step_fail(c, "gemma4: the prefill overlap could not order its second lane against "
                         "the first");
}

/* The tap's rows, and its files once the corpus reached RADIANCE_CALIB_TOKENS. The input of q|k|v
 * and of gate|up is whole on every rank, so rank 0 writes it, under the name of the linear that
 * reads it. The column-split linears (o, down) see this rank's columns only: each rank writes its
 * block as `<stem>.part`, which libquant's calib_sum places on the diagonal in rank order (the
 * cross-rank products are never formed on one card). */
static void calib_count(RadCtx* c, Model& m, int64_t T) {
    m.calib_rows += T;
    if (m.calib_rows < calib_target()) return;
    const int rk = rad_rank(c);
    bool ok = true;
    for (int64_t l = m.calib_lo; l < m.calib_hi; ++l) {
        const Layer& y = m.layers[(size_t)l];
        char stem[96];
        if (rk == 0) {
            std::snprintf(stem, sizeof stem, "blk.%d.attn_qkv", (int)l);
            ok = calib_write(c, y.tap_in.h, y.tap_in.K, m.calib_rows, stem, 0) && ok;
            std::snprintf(stem, sizeof stem, "blk.%d.ffn_gate_up", (int)l);
            ok = calib_write(c, y.tap_gu.h, y.tap_gu.K, m.calib_rows, stem, 0) && ok;
        }
        std::snprintf(stem, sizeof stem, "blk.%d.attn_o.part", (int)l);
        ok = calib_write(c, y.tap_o.h, y.tap_o.K, m.calib_rows, stem, 0) && ok;
        std::snprintf(stem, sizeof stem, "blk.%d.ffn_down.part", (int)l);
        ok = calib_write(c, y.tap_dn.h, y.tap_dn.K, m.calib_rows, stem, 0) && ok;
    }
    m.tap_live = false;
    std::fprintf(stderr, "radiance: gemma4: rank %d wrote the Hessians of layers %lld:%lld after "
                         "%lld tokens to %s%s\n", rk, (long long)m.calib_lo, (long long)m.calib_hi,
                 m.calib_rows, calib_dir(), ok ? "" : ", with errors");
}

static void step(RadCtx* c, const RadBatch* batch) {
    const Model& m = g_model[rad_rank(c)];
    if (batch->draft_pass != 0) {
        if (!m.have_df) {
            rad_step_fail(c, "the batch asks for a drafter pass and no drafter is declared: the "
                             "container carries no DFlash `draft.` block, or declare ran at "
                             "max_spec 0");
            return;
        }
        if (batch->draft_pass > 0) m.df.step(c, batch);
        else                       m.df.context(c, batch);
        return;
    }
    if (batch->enc) {
        rad_step_fail(c, "gemma4 declares no encoder; serve this container with --mm-max-patches 0");
        return;
    }
    const int64_t T = batch->n_tok, E = m.E;
    if (T <= 0) return;

    RAD_ISSUE(c, m.op_embed, praw(batch->token_ids, RAD_I32, T), RAD_W(m.w_tok), brows(m.b_x, T));
    if (m.op_embed_ar)
        RAD_ISSUE_N(c, m.op_embed_ar, T * E, brows(m.b_x, T), RAD_NONE);

    const int64_t cut = split_at(m, T);
    if (cut > 0) trunk_overlap(c, m, batch, cut);
    else         trunk(c, m, batch);
    if (m.calib && m.tap_live) calib_count(c, g_model[rad_rank(c)], T);

    if (m.op_onorm) RAD_ISSUE(c, m.op_onorm, brows(m.b_x, T), RAD_W(m.w_onorm), brows(m.b_h, T));
    if (batch->n_out > 0) {
        RAD_ISSUE_N(c, m.op_gather, batch->n_out, brows(m.b_h, T),
                    praw(batch->out_ids, RAD_I32, batch->n_out), brows(m.b_hout, batch->n_out));
        RAD_ISSUE_N(c, m.op_logits, batch->n_out, brows(m.b_hout, batch->n_out), RAD_W(m.w_tok),
                    brows(m.b_logits, batch->n_out));
        if (m.op_cap)
            RAD_ISSUE_N(c, m.op_cap, batch->n_out, brows(m.b_logits, batch->n_out),
                        brows(m.b_logits, batch->n_out));
    }
}

/* ============================================================== probe */
/* DFlash proposes its whole block in one pass, so its depth is fixed at the trained block size
 * minus the anchor: 15 for z-lab's Gemma 4 drafters (block_size 16). */
static int probe(const RadModelMeta* meta, RadArchProbe* out) {
    if (!meta || !out) return RAD_E_INVAL;
    out->draft_depth = 0;
    (void)dflash_probe(meta, out);
    return RAD_OK;
}

/* ============================================================== the reply format
 * Gemma 4's thought channel and calls written as a name and one object in Gemma's JSON dialect,
 * shared with gemma4_bf16 (arch/rad_gemma4_chat.h). The container's template lives in the vocab
 * section, not the metadata, so it is not visible here; this answers for every Gemma 4 container. */
static const RadChatFormat* chat_format(const RadModelMeta*) { return gemma4_chat_format(); }

}  /* namespace gemma4 */

#ifndef RAD_ARCH_NO_EXPORTS
RAD_ARCH_PLUGIN(gemma4, "gemma4", "", "0.1.0",
                "Gemma 4 text decoders (26B-A4B MoE, dense 31B): sliding and full attention with "
                "proportional rope and K = V, a dense and a routed feed-forward side by side, "
                "the linears and the experts bf16 or block fp8 per weight, and z-lab's DFlash "
                "block-diffusion drafter")
RAD_ARCH_PROBE(gemma4)
RAD_ARCH_CHAT_FORMAT(gemma4)
#endif
