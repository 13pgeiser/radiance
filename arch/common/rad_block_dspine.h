/* rad_block_dspine.h -- the DSpine selected-prefix drafter: five plain Qwen3 layers plus a code
 * bridge that proposes a block of tokens without running its layers once per draft.
 *
 * ============================== WHAT IT IS ==============================
 *
 * `tencent/Qwen3.8-27B-DSpine-b16`: five plain Qwen3 attention layers conditioned on the target
 * trunk's residual stream at layers 1, 16, 31, 46 and 61, exactly as in rad_block_dspark.h, and a
 * `selected_prefix_code_bridge` that replaces DFlash2's candidate selector and DSpark's Markov
 * head. Published acceptance length at T = 0, DSpine over DFlash2: GSM8K 7.20 over 5.69, MATH-500
 * 6.49 over 5.49, HumanEval 5.71 over 4.87, MBPP 6.14 over 5.04, MT-Bench 4.48 over 4.11.
 *
 * The drafter's own weight count is DFlash2's (1730M parameters in the backbone). What changes is
 * how a draft is chosen. This block reuses DSpark's structure (Config / Wire / declare / context /
 * step), its context pass and its paged draft KV group; the query pass gains the bridge and the
 * head is the target's own `lm_head` read bf16.
 *
 * ============================== THE TWO FORWARD PASSES ==============================
 *
 *   Context pass, one row per committed token. Identical to DSpark's: `fc` over the concatenated
 *   trunk taps, `hidden_norm`, then each layer's k_proj and v_proj with its k norm and rope, stored
 *   in the draft KV group. The drafter's layers never run over the context.
 *
 *   Query pass, `block` (16) rows per sequence, laid out as [anchor, mask x 15] from the target's
 *   embedding table. Per layer: causal attention over the context and the block (the config says
 *   `is_causal: true`, `sliding_window: 8192`), then the feed-forward, then the bridge.
 *
 * The bridge, per layer, on the stream `raw` this layer just wrote:
 *
 *     rms        = sqrt(mean(raw^2))                                one scalar a row
 *     normalized = raw / rms
 *     projected  = normalized @ W_read[layer]                       [code_size]
 *     codes      = sqrt(code_size) * projected / ||projected||      the anchor row instead reads
 *                                                                   sqrt(code_size) * codebook[anchor]
 *     packed     = codes @ packed_w^T, packed_w = [gate; predecessor_gate; prev]   [3 * rank]
 *     q, s, v    = the three rank-wide thirds of packed
 *     gate       = sigmoid(q[row] + s[row - 1] + gate.bias)         row 0 has no predecessor
 *     message    = 0 on the anchor row, else gate * v[row - 1]
 *     raw       += rms * (message @ W_write[layer]^T)
 *
 * The anchor row's codes come from the codebook by token, because the anchor is a real token and
 * not a masked slot; the reference writes it in `_read_codes`. `out.weight` in the checkpoint is
 * all zero and its version scalars are all 1, so the terminal-sender path is dead code and is not
 * declared here.
 *
 * ============================== THE PROPOSAL TAIL ==============================
 *
 * After the last layer, the tail never runs the drafter per draft. It scores all `top_k` candidates
 * for every position in one table, then walks the table backwards:
 *
 *     cand[n,:]  = top-k of raw[n] @ head^T                         the target's own head, bf16
 *     base[n,k]  = <raw[n] * norm.weight, head[cand[n,k]]>
 *     sid[0,:]   = the anchor token; sid[n,:] = cand[n - 1,:]        each path carries its own
 *                                                                   predecessor
 *     tsv[sid]   -> (gate half, value half); m = sigmoid(q[n] + gate + bias) * value
 *     s[n,i,k]   = <m, tg[cand[n,k]]>
 *     score      = base + rms * s; idx[n,:] = argmax over the predecessor i
 *     tokens     = the chain idx walks back from the last position
 *
 * `tg` and `tsv` are the two vocabulary-wide tables scripts/dspine_tables.py folds from the same
 * checkpoint: `tg[v] = (head[v] * norm.weight) @ write_w.last^T` and
 * `tsv[v] = (sqrt(code_size) * codebook[v]) @ [predecessor_gate; prev]^T`. Without them the same
 * scores need a vocabulary-wide GEMM per draft position. They cost 240 MiB and 480 MiB at Qwen3.8's
 * vocabulary, and the greedy chain reads them by candidate id, so the walk touches 2 * 16 rows of
 * each a position.
 *
 * ============================== FIVE OPS THIS BLOCK NEEDS ==============================
 *
 *   row_rms       one fp32 RMS a row, which nothing else in the vocabulary emits. `rmsnorm_p`
 *                 normalises but keeps its scalar to itself, and the bridge multiplies its delta by
 *                 that scalar, so it has to be an operand somewhere.
 *   dspine_read   unit-L2 with the sqrt(code_size) gain and the anchor row read out of the codebook.
 *   dspine_gate   sigmoid(q + s_prev + bias) * v_prev, zero on the anchor row. The shift by one row
 *                 and the fp32 order of the sum are both load-bearing, and no existing elementwise
 *                 op can carry a learned bias as a tensor (`chan_affine` takes its multipliers as
 *                 parameter lists).
 *   dspine_write  out = f + rms * delta, where `rms` is a per-row fp32 magnitude and the store is the
 *                 only narrowing. `scale_rows` is the shape of it but not the arithmetic: it takes
 *                 its scalar in the activation's dtype and rounds the product before the add.
 *   dspine_walk   the candidate table, the argmax and the back-chain for one sequence's block.
 *
 * The chain's tie rule is the reference's, verbatim: the higher probability wins, ties break on the
 * lower token id, top-k and top-p are judged on the unfiltered distribution, and the chosen lane
 * becomes the next row's sender. Only the greedy (`serial_table`) decode mode is implemented; the
 * sampled chain needs the same table plus per-row renormalisation, and is listed under NOT DONE.
 *
 * ============================== PRECISION ==============================
 *
 *   E4M3 + a bf16 [N/128][K/128] plane   fc, q/k/v/o, gate_up, down -- the linears the recipe
 *                                         quantises (data/recipes/q38-27b-dspine.recipe puts them
 *                                         at OCP-MXFP4, as the released DFlash2 container does)
 *   bf16, no plane                       every norm, the codebook, the read and write matrices,
 *                                        the packed selector weight, and both derived tables
 *   fp32                                 rms and the bridge's gate arithmetic
 *
 * The head is the target's plane, read bf16, because the reference multiplies the target's own
 * rows into `tg` and its argmax is the candidate set: requantising it moves the candidates, which
 * moves acceptance. That costs 1.17 GiB over the block-fp8 head the df2 recipes use.
 *
 * ============================== NOT DONE ==============================
 *
 *   The sampled chain runs under `--draft-coupling` as `dspine_couple_propose` (plugin/spechub),
 *   the same maximal coupling DFlash2 proposes under: the walk again, sampling each position from
 *   the FP64 softmax of the scores the greedy walk already computes. It differs from the reference
 *   in one respect, the same respect DFlash2 differs in: the reference filters a step's K
 *   candidates by the request's top_k / top_p / min_p before the softmax (dspine_mlx/dspine_mlx/
 *   propose.py's `filter_probs`) and takes eight, while this op takes the eight best and no
 *   filters, so its Q is the drafter's unfiltered law. libref's `dspine_walk_sampled` is the
 *   filtered law, for the day the filters are wanted.
 *
 *   The codebook stays resident for the anchor row alone (485 MiB). `tsv[anchor]` is the same
 *   row's gate and value, so a variant that writes the anchor's `packed` from `tsv` instead drops
 *   it, which needs a one-row overwrite into the block's `packed` buffer.
 *
 *   Vocabulary-sharded heads are refused: the walk gathers `head` rows and `tg`/`tsv` rows by
 *   global token id, so a row-sharded trunk head would need the walk to reduce across ranks the
 *   way `row_topk_merge` does. TP1 is what a 32 GiB card runs.
 *
 *   Four ops a layer where a fused one would do: rms, normalise and the read GEMM are three
 *   launches over the same rows.
 */
#ifndef RAD_BLOCK_DSPINE_H
#define RAD_BLOCK_DSPINE_H

#include "rad_arch.h"
#include "rad_fp8.h"

#include <cstring>              /* std::strcmp on the head's dtype name */

namespace rad {
namespace arch {

struct Dspine {
    enum { MAX_LAYERS = 8 };

    /* The drafter config beyond its geometry, read by the plugin from `draft.*` metadata keys. */
    struct Config {
        int64_t n_taps = 0;       /* how many trunk layers `fc` concatenates (5 at Qwen3.8) */
        int64_t block  = 0;       /* rows per sequence: the anchor plus the masked slots */
        int64_t code_size = 0;    /* selected_prefix_code_bridge.code_size */
        int64_t rank   = 0;       /* selected_prefix_code_bridge.rank: the bridge's third width */
        int64_t top_k  = 0;       /* head_topk: candidates carried per position */
        int64_t window = 0;       /* the drafter's sliding attention width, 0 for none */
        double  eps_bridge = 0;   /* the bridge's own eps (1e-6), not the model's rms_norm_eps */
        int     causal = 0;       /* `is_causal`: DSpine's block is causal, DSpark's is not */
        /* The coupled walk's proposal temperature. The reference divides the candidate scores by the
         * REQUEST's temperature; 1.0 makes this block's Q the model's own law at whatever
         * temperature the request carries, which is the parity choice. DFlash2 tunes its own to 0.6
         * (arch/qwen35_fp8/qwen35_fp8.cpp's draft wiring); nothing is tuned here yet. */
        double  q_temp = 1.0;
        /* The anchor row predicts nothing: the tail reads the stash from row 1 on. */
        int64_t steps() const { return block - 1; }
    };

    struct Wire {
        /* ---- the context pass, one row per committed token (as in Dspark::Wire) */
        rad_buf src = 0;   /* [max_tok, n_taps * n_embd]  the trunk's taps, read only */
        rad_buf c   = 0;   /* [max_tok, n_embd]           fc's output, then normed in place */
        rad_buf ck  = 0;   /* [max_tok, kv_dim]           one layer's K, reused across layers */
        rad_buf cv  = 0;   /* [max_tok, kv_dim]           one layer's V, reused across layers */
        rad_buf srcq = 0, srcs = 0;   /* fp8 codes and scales: e4m3 | f32 [.., /128] */
        rad_buf cq   = 0, cs   = 0;

        /* ---- the query pass, `block` rows per sequence */
        rad_buf x = 0;     /* [qrows, n_embd]  the drafter's residual stream */
        ActFP8  h{};       /* [qrows, n_embd]  normed input and the block's delta, one activation */
        rad_buf q = 0;     /* [qrows, q_dim] */
        rad_buf k = 0;     /* [qrows, kv_dim]   separate from v, see `ck` */
        rad_buf v = 0;     /* [qrows, kv_dim] */
        ActFP8  attn{};    /* [qrows, q_dim] */
        rad_buf gate_up = 0; /* [qrows, 2 * n_ff] */
        ActFP8  ffn{};     /* [qrows, n_ff] */

        /* ---- the bridge, one set of scratch reused across layers (as `ck` and `cv` are) */
        rad_buf nrm  = 0;  /* [qrows, n_embd]  raw / rms */
        rad_buf rms  = 0;  /* [qrows]          f32  one RMS a row */
        rad_buf prj  = 0;  /* [qrows, code_size] */
        rad_buf code = 0;  /* [qrows, code_size]  unit-L2 and scaled, anchor rows from the codebook */
        rad_buf pack = 0;  /* [qrows, 3 * rank] */
        rad_buf msg  = 0;  /* [qrows, rank] */
        rad_buf dl   = 0;  /* [qrows, n_embd]  message @ write^T, before the rms scale */

        /* ---- the tail: the target's head over the rows that draft, then the walk */
        rad_buf sel_h = 0; /* [srows, n_embd]  the gathered rows, in the engine's out_ids order */
        rad_buf sel_q = 0; /* [srows, 3 * rank]  the same rows' last-layer packed values */
        rad_buf sel_r = 0; /* [srows]          f32  their RMS */
        rad_buf dlog32 = 0;/* [srows, head_rows(g)] f32  raw @ head^T, when the head is coded */
        rad_buf dlog  = 0; /* [srows, head_rows(g)] bf16  raw @ head^T */
        rad_buf cand  = 0; /* [srows, top_k] i32  candidate token ids, global */
        rad_buf unary = 0; /* [srows, top_k] f32  and their logits */
        /* The rescore's planes, declared only when `w_lm` is set: the coarse head's top kRerankR,
         * the same rows rescored against the target's head, and the (id, value) pairs
         * `row_topk_merge` narrows back into `cand`/`unary`. 0 when the rescore is off. */
        rad_buf rcand  = 0; /* [srows, kRerankR] i32 */
        rad_buf runary = 0; /* [srows, kRerankR] f32 */
        rad_buf rpairs = 0; /* [srows, kRerankR, 2] f32 */
        rad_buf tokens = 0;/* [max_seqs, steps] i32  the draft; the engine reads it by name */
        /* ---- --draft-coupling: the engine stages a draw here and reads the proposal's Q back
         * there, named as the engine looks them up (`ends("mtp_couple_draws")`). Declared only
         * when the plugin wires them, exactly as DFlash2's block takes them. */
        rad_buf couple_draws = 0;   /* [max_seqs, RAD_MTP_COUPLE_DRAW_WORDS] u32 */
        rad_buf couple_state = 0;   /* [steps, max_seqs, RAD_MTP_COUPLE_STATE_WORDS] u32 */
    };

    static bool    head_sharded(const Geom& g) { return vocab_head_sharded(g); }
    static int64_t head_rows(const Geom& g)    { return vocab_head_rows(g); }

    Geom    g{};      /* the drafter's geometry, not the trunk's */
    Config  cfg{};
    Wire    w{};
    int     first_layer = 0;   /* absolute, for the KV group's layer_slot lookup */
    int64_t qrows = 0, crows = 0, srows = 0;
    int64_t gated_rows = 0;    /* the band op_gug was declared over; 0 when there is no fold */
    rad_kvgroup kv = 0;

    /* ---- model-scope weights */
    DenseFP8   w_fc{};
    rad_weight w_hnorm = 0, w_norm = 0;
    rad_weight w_tok = 0;                    /* the target's embedding table */
    rad_weight w_head = 0;                   /* the target's lm_head, read whole: bf16 or E4M3 codes */
    /* The head's bf16 scale plane per 128x128 block, or `w_head` itself when the head is bf16 and
     * the walk has no scale to read. The walk takes one operand list either way. */
    rad_weight w_hscale = 0;
    /* The head's dtype, which is what `dspine_walk`'s `dtype` names (its rows stay bf16). */
    const char* head_dtype = "bf16";
    /* The bridge's model-scope tables. `w_tg` and `w_tsv` are the two derived planes; the codebook
     * is the checkpoint's, and `w_packed` is [gate; predecessor_gate; prev] concatenated by
     * scripts/dspine_tables.py so one GEMM gives all three thirds. */
    rad_weight w_codeb = 0, w_tg = 0, w_tsv = 0, w_packed = 0, w_gbias = 0, w_read_last = 0;

    /* ---- per-layer weights */
    rad_weight w_anorm[MAX_LAYERS] = {}, w_fnorm[MAX_LAYERS] = {};
    DenseFP8   w_q[MAX_LAYERS]{}, w_k[MAX_LAYERS]{}, w_v[MAX_LAYERS]{}, w_o[MAX_LAYERS]{};
    rad_weight w_qn[MAX_LAYERS] = {}, w_kn[MAX_LAYERS] = {};
    DenseFP8   w_gu[MAX_LAYERS]{}, w_dn[MAX_LAYERS]{};
    rad_weight w_read[MAX_LAYERS] = {}, w_write[MAX_LAYERS] = {};

    /* ---- context-pass ops */
    rad_op op_qsrc = 0, op_cfc = 0, op_cnorm = 0, op_qc = 0, op_crope = 0, op_cstore = 0;
    rad_op op_ck[MAX_LAYERS] = {}, op_cv[MAX_LAYERS] = {}, op_cknorm[MAX_LAYERS] = {};

    /* ---- query-pass ops */
    rad_op op_embed = 0, op_embed_ar = 0;
    rad_op op_anorm[MAX_LAYERS] = {}, op_fnorm[MAX_LAYERS] = {}, op_outnorm = 0;
    rad_op op_qat = 0;
    rad_op op_qp[MAX_LAYERS] = {}, op_kp[MAX_LAYERS] = {}, op_vp[MAX_LAYERS] = {};
    rad_op op_op[MAX_LAYERS] = {};
    rad_op op_qn[MAX_LAYERS] = {}, op_kn[MAX_LAYERS] = {};
    rad_op op_gu[MAX_LAYERS] = {}, op_dn[MAX_LAYERS] = {};
    rad_op op_gug[MAX_LAYERS] = {};   /* the gate_up|silu|quant fold; 0 when nothing serves it */
    rad_op op_qrope = 0, op_krope = 0, op_store = 0, op_attn = 0;
    rad_op op_act = 0, op_qff = 0, op_ar = 0;

    /* ---- bridge ops. `op_rms`, `op_normp`, `op_pack` and `op_write` are weightless or share one
     * weight, so one declaration serves every layer; the read matrix is per layer. */
    rad_op op_rms = 0, op_normp = 0, op_read[MAX_LAYERS] = {}, op_codes = 0;
    rad_op op_pack = 0, op_gate = 0, op_write[MAX_LAYERS] = {}, op_delta = 0;

    /* ---- the tail */
    rad_op op_gather = 0, op_gather_q = 0, op_gather_r = 0, op_logits = 0, op_dlog = 0, op_cast = 0,
           op_topk = 0, op_walk = 0, op_couple = 0;
    rad_op op_rerank = 0;                   /* the candidates rescored against the target's head */
    rad_op op_narrow = 0;     /* that set narrowed to `cand`/`unary`, the walk's own width */
    /* The target's lm_head, set by the plugin before declare when logit_rerank can read it (fp8 or
     * int8 rows); 0 keeps the coarse head's scores. */
    rad_weight w_lm = 0;
    /* The same head as the container holds it, its codes and its scale plane selected together.
     * `logits_gemm`'s layout hook (`lm_enc_layout`, libr4d/r4d_fp8_layout.cpp:337) insists on both
     * planes, so the projection cannot be pointed at one view of them. 0 for a bf16 head. */
    rad_weight w_head_lm = 0;
    /* Candidates the coarse head proposes for the rerank (logit_rerank's and row_topk's ceiling).
     * Rescoring is exact, so a wider set can only find more of the exact top top_k. */
    static constexpr int64_t kRerankR = 32;
    int64_t    top_w = 0;                   /* the coarse top-K's width: kRerankR or top_k */

    /* `ck` is the drafter's own prefix, `ck_bridge` the checkpoint's prefix for the bridge tensors
     * (`draft.selected_prefix_bridge.`), and `ck_add` the prefix scripts/dspine_tables.py writes its
     * own tensors under (`draft.dspine.`). The split stacks and the two derived tables come from the
     * --add file; the codebook and the gate bias come from the checkpoint. */
    int  declare(RadBuilder* b, Names& nm, const Geom& geom, const Config& c, int base_layer,
                 rad_kvgroup group, rad_weight tok_embd, rad_weight lm_head, rad_weight head_scale,
                 const char* head_dtype, const char* ck, const char* ck_bridge, const char* ck_add,
                 const Wire& wire);
    /* The context pass, one row per committed token. */
    void context(RadCtx* c, const RadBatch* batch) const;
    /* The query pass, the bridge and the walk, `block` rows per sequence. */
    void step(RadCtx* c, const RadBatch* batch) const;

private:
    int64_t q_dim()  const { return g.n_head * g.head_dim; }
    int64_t kv_dim() const { return g.n_head_kv * g.head_dim; }
};

/* ------------------------------------------------------------------------------ declare */

inline int Dspine::declare(RadBuilder* b, Names& nm, const Geom& geom, const Config& c,
                           int base_layer, rad_kvgroup group, rad_weight tok_embd,
                           rad_weight lm_head, rad_weight head_scale, const char* head_dtype,
                           const char* ck, const char* ck_bridge,
                           const char* ck_add, const Wire& wire) {
    g = geom; cfg = c; w = wire; first_layer = base_layer; kv = group; w_tok = tok_embd;
    w_head = lm_head;
    /* A bf16 head has no scale plane, so its own weight fills the walk's scale slot; the bf16 row
     * reads neither operand. */
    w_hscale = head_scale ? head_scale : lm_head;
    head_dtype = head_dtype && *head_dtype ? head_dtype : "bf16";
    if (!ck || !ck_bridge || !ck_add || !w_tok || !w_head) return RAD_E_INVAL;
    if (g.n_layer <= 0 || g.n_layer > MAX_LAYERS) {
        fprintf(stderr, "radiance: dspine has %lld layers; this block carries at most %d\n",
                (long long)g.n_layer, MAX_LAYERS);
        return RAD_E_UNSUPPORTED;
    }
    if (cfg.block < 3 || cfg.n_taps <= 0 || cfg.code_size <= 0 || cfg.rank <= 0 || cfg.top_k <= 0)
        return RAD_E_INVAL;
    if (head_sharded(g)) {
        fprintf(stderr, "radiance: the DSpine tail reads head, tg and tsv rows by global token id;"
                        " a vocabulary-sharded head (%d of %lld columns on this rank) needs the"
                        " walk to reduce across ranks\n", (int)head_rows(g),
                (long long)g.n_vocab_all);
        return RAD_E_UNSUPPORTED;
    }

    const int64_t qd = q_dim(), kvd = kv_dim(), C = cfg.code_size, R = cfg.rank;

    crows = g.max_tok;
    qrows = g.max_seqs * cfg.block;
    if (qrows > g.max_tok) qrows = g.max_tok;
    srows = g.max_seqs * cfg.steps();
    if (qrows <= 0 || srows <= 0) return RAD_E_INVAL;

    /* ---------------------------------------------------------------- the trunk-conditioning half,
     * exactly DSpark's: fc over the taps, the norm on top, and each layer's k and v. */
    RAD_ARCH_TRY(w_fc.declare(b, nm, nm.f("dflash.fc"), g.n_embd, cfg.n_taps * g.n_embd,
                              RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_model(),
                              { nm.ckpt("%sfc.weight", ck) }));
    RAD_ARCH_TRY(map_copy(b, nm.f("dflash.hidden_norm.weight"), nm.ckpt("%shidden_norm.weight", ck)));
    RAD_ARCH_TRY(map_copy(b, nm.f("dflash.norm.weight"), nm.ckpt("%snorm.weight", ck)));
    w_hnorm = decl_w(b, nm.f("dflash.hidden_norm.weight"), RAD_F32, {g.n_embd},
                     RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_model());
    w_norm  = decl_w(b, nm.f("dflash.norm.weight"), RAD_F32, {g.n_embd},
                     RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_model());

    for (int64_t l = 0; l < g.n_layer; ++l) {
        const int i = (int)l;
        const RadWeightGroup grp = grp_layer(first_layer + i);
        RAD_ARCH_TRY(map_copy(b, nm.f("dflash.blk.%d.attn_norm.weight", i),
                              nm.ckpt("%slayers.%d.input_layernorm.weight", ck, i)));
        RAD_ARCH_TRY(map_copy(b, nm.f("dflash.blk.%d.ffn_norm.weight", i),
                              nm.ckpt("%slayers.%d.post_attention_layernorm.weight", ck, i)));
        RAD_ARCH_TRY(map_copy(b, nm.f("dflash.blk.%d.attn_q_norm.weight", i),
                              nm.ckpt("%slayers.%d.self_attn.q_norm.weight", ck, i)));
        RAD_ARCH_TRY(map_copy(b, nm.f("dflash.blk.%d.attn_k_norm.weight", i),
                              nm.ckpt("%slayers.%d.self_attn.k_norm.weight", ck, i)));
        w_anorm[i] = decl_w(b, nm.f("dflash.blk.%d.attn_norm.weight", i), RAD_F32, {g.n_embd},
                            RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp);
        w_fnorm[i] = decl_w(b, nm.f("dflash.blk.%d.ffn_norm.weight", i), RAD_F32, {g.n_embd},
                            RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp);
        RAD_ARCH_TRY(w_q[i].declare(b, nm, nm.f("dflash.blk.%d.attn_q", i), qd, g.n_embd,
                                    RAD_ACCESS_PER_TOKEN, RAD_SHARD_ROW, grp,
                                    { nm.ckpt("%slayers.%d.self_attn.q_proj.weight", ck, i) }));
        RAD_ARCH_TRY(w_k[i].declare(b, nm, nm.f("dflash.blk.%d.attn_k", i), kvd, g.n_embd,
                                    RAD_ACCESS_PER_TOKEN, RAD_SHARD_ROW, grp,
                                    { nm.ckpt("%slayers.%d.self_attn.k_proj.weight", ck, i) }));
        RAD_ARCH_TRY(w_v[i].declare(b, nm, nm.f("dflash.blk.%d.attn_v", i), kvd, g.n_embd,
                                    RAD_ACCESS_PER_TOKEN, RAD_SHARD_ROW, grp,
                                    { nm.ckpt("%slayers.%d.self_attn.v_proj.weight", ck, i) }));
        w_qn[i] = decl_w(b, nm.f("dflash.blk.%d.attn_q_norm.weight", i), RAD_F32, {g.head_dim},
                         RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp);
        w_kn[i] = decl_w(b, nm.f("dflash.blk.%d.attn_k_norm.weight", i), RAD_F32, {g.head_dim},
                         RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp);
        RAD_ARCH_TRY(w_o[i].declare(b, nm, nm.f("dflash.blk.%d.attn_output", i), g.n_embd, qd,
                                    RAD_ACCESS_PER_TOKEN, RAD_SHARD_COL, grp,
                                    { nm.ckpt("%slayers.%d.self_attn.o_proj.weight", ck, i) }));
        RAD_ARCH_TRY(w_gu[i].declare(b, nm, nm.f("dflash.blk.%d.ffn_gate_up", i),
                                     2 * g.n_ff, g.n_embd,
                                     RAD_ACCESS_PER_TOKEN, RAD_SHARD_ROW, grp,
                                     { nm.ckpt("%slayers.%d.mlp.gate_proj.weight", ck, i),
                                       nm.ckpt("%slayers.%d.mlp.up_proj.weight", ck, i) },
                                     { g.n_ff, g.n_ff }));
        RAD_ARCH_TRY(w_dn[i].declare(b, nm, nm.f("dflash.blk.%d.ffn_down", i), g.n_embd, g.n_ff,
                                     RAD_ACCESS_PER_TOKEN, RAD_SHARD_COL, grp,
                                     { nm.ckpt("%slayers.%d.mlp.down_proj.weight", ck, i) }));
    }

    /* ---------------------------------------------------------------- the bridge's weights.
     * Every one of these is bf16: the codebook and the read and write matrices ship that way, and
     * scripts/dspine_tables.py writes the two derived tables and the split stacks in bf16 too. The
     * checkpoint keeps its stacked tensors (`early_read_weights`, `feature_write_weights`) whole, so
     * the --add file carries one 2-D plane per layer under these names. */
    const RadWeightGroup mgrp = grp_model();
    RAD_ARCH_TRY(map_copy(b, nm.f("dspine.codebook"), nm.ckpt("%scodebook", ck_bridge)));
    w_codeb = decl_w(b, nm.f("dspine.codebook"), RAD_BF16, {g.n_vocab_all, C},
                     RAD_ACCESS_VOCAB, RAD_SHARD_NONE, mgrp);
    RAD_ARCH_TRY(map_copy(b, nm.f("dspine.packed_w"), nm.ckpt("%spacked_w", ck_add)));
    w_packed = decl_w(b, nm.f("dspine.packed_w"), RAD_BF16, {3 * R, C},
                      RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, mgrp);
    RAD_ARCH_TRY(map_copy(b, nm.f("dspine.gate_bias"), nm.ckpt("%sgate.bias", ck_bridge)));
    w_gbias = decl_w(b, nm.f("dspine.gate_bias"), RAD_F32, {R},
                     RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, mgrp);
    /* The first four layers read with `early_read_weights[l]`, the last with `read_weight`. */
    for (int64_t l = 0; l < g.n_layer; ++l) {
        const int i = (int)l;
        const char* src = (i + 1 < g.n_layer) ? nm.ckpt("%sread_w.%d", ck_add, i)
                                              : nm.ckpt("%sread_last", ck_add);
        RAD_ARCH_TRY(map_copy(b, nm.f("dspine.read_w.%d", i), src));
        /* [code_size, n_embd]: `gemm_nt` takes its weight as b[N,K], so the read matrix is stored
         * transposed against the checkpoint's [code_size, n_embd] ... it is already that way. */
        w_read[i] = decl_w(b, nm.f("dspine.read_w.%d", i), RAD_BF16, {C, g.n_embd},
                           RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(first_layer + i));
        RAD_ARCH_TRY(map_copy(b, nm.f("dspine.write_w.%d", i),
                              nm.ckpt("%swrite_w.%d", ck_add, i)));
        w_write[i] = decl_w(b, nm.f("dspine.write_w.%d", i), RAD_BF16, {g.n_embd, R},
                            RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(first_layer + i));
    }
    RAD_ARCH_TRY(map_copy(b, nm.f("dspine.tg"), nm.ckpt("%stg", ck_add)));
    w_tg = decl_w(b, nm.f("dspine.tg"), RAD_BF16, {g.n_vocab_all, R},
                  RAD_ACCESS_VOCAB, RAD_SHARD_NONE, mgrp);
    RAD_ARCH_TRY(map_copy(b, nm.f("dspine.tsv"), nm.ckpt("%stsv", ck_add)));
    w_tsv = decl_w(b, nm.f("dspine.tsv"), RAD_BF16, {g.n_vocab_all, 2 * R},
                   RAD_ACCESS_VOCAB, RAD_SHARD_NONE, mgrp);
    /* The tail's base term and the head's candidate set both read the target's head. It is the
     * trunk's plane, passed in as a handle the way the embedding table is, so the container holds
     * one copy of 2.4 GiB rather than two. */
    if (!cfg.eps_bridge) cfg.eps_bridge = 1e-6;

    /* Causal here, and windowed: the drafter's `layer_types` are all sliding_attention over 8192.
     * Declared before both kv_stores, which read the resolved `block_size` back. */
    op_attn = rw(b, RAD_OP(b, "attn_paged",
                    RAD_PARAMS(RAD_RANGE("q_len", 1, cfg.block), RAD_INT("head_dim", g.head_dim),
                               RAD_INT("gqa", g.gqa()), RAD_INT("causal", cfg.causal),
                               RAD_INT("window", cfg.window), RAD_INT("n_head", g.n_head),
                               RAD_INT("block_size", RAD_KV_BLOCK),
                               RAD_INT("max_seqs", g.max_seqs), RAD_INT("max_ctx", g.max_ctx),
                               RAD_STR("q_dtype", g.dtype), RAD_STR("kv_dtype", g.kv_dtype)),
                    RAD_NOWEIGHTS),
                {w.q}, {w.attn.x});

    /* ---------------------------------------------------------------- the context pass */
    op_qsrc = rw(b, RAD_OP(b, "quant_act_fp8",
                    RAD_PARAMS(RAD_RANGE("M", 1, crows), RAD_INT("n", cfg.n_taps * g.n_embd),
                               RAD_INT("group", RAD_FP8_BLOCK), RAD_STR("dtype", g.dtype)),
                    RAD_NOWEIGHTS),
                {w.src}, {w.srcq, w.srcs});
    op_cfc = w_fc.gemm(b, crows, g.n_embd, cfg.n_taps * g.n_embd, {w.srcq, w.srcs}, {w.c});
    op_cnorm = rw(b, RAD_OP(b, "rmsnorm",
                     RAD_PARAMS(RAD_RANGE("M", 1, crows), RAD_INT("n", g.n_embd),
                                RAD_F64("eps", g.eps), RAD_F64("wadd", g.wadd),
                                RAD_STR("dtype", g.dtype)),
                     RAD_WEIGHTS(w_hnorm)),
                 {w.c}, {w.c});
    op_qc = rw(b, RAD_OP(b, "quant_act_fp8",
                  RAD_PARAMS(RAD_RANGE("M", 1, crows), RAD_INT("n", g.n_embd),
                             RAD_INT("group", RAD_FP8_BLOCK), RAD_STR("dtype", g.dtype)),
                  RAD_NOWEIGHTS),
              {w.c}, {w.cq, w.cs});
    for (int64_t l = 0; l < g.n_layer; ++l) {
        const int i = (int)l;
        op_ck[i] = w_k[i].gemm(b, crows, kvd, g.n_embd, {w.cq, w.cs}, {w.ck});
        op_cv[i] = w_v[i].gemm(b, crows, kvd, g.n_embd, {w.cq, w.cs}, {w.cv});
        op_cknorm[i] = rw(b, RAD_OP(b, "rmsnorm",
                             RAD_PARAMS(RAD_RANGE("M", 1, crows * g.n_head_kv),
                                        RAD_INT("n", g.head_dim), RAD_F64("eps", g.eps),
                                        RAD_F64("wadd", g.wadd_qk), RAD_STR("dtype", g.dtype)),
                             RAD_WEIGHTS(w_kn[i])),
                         {w.ck}, {w.ck});
    }
    op_crope = rw(b, decl_rotary(b, g, "rope",
                     RAD_PARAMS(RAD_RANGE("M", 1, crows), RAD_INT("head_dim", g.head_dim),
                                RAD_INT("n_head", g.n_head_kv), RAD_INT("n_head_kv", 0),
                                RAD_F64("theta", g.theta), RAD_F64("scale", g.rope_scale),
                                RAD_STR("mode", "neox")),
                     RAD_NOWEIGHTS),
                 {w.ck}, {w.ck});
    op_cstore = rw(b, RAD_OP(b, "kv_store",
                      RAD_PARAMS(RAD_RANGE("M", 1, crows), RAD_INT("head_dim", g.head_dim),
                                 RAD_INT("n_head_kv", g.n_head_kv),
                                 RAD_INT("block_size", rad_kv_block_size(b, kv)),
                                 RAD_STR("kv_dtype", g.kv_dtype)),
                      RAD_NOWEIGHTS),
                  {w.ck, w.cv}, {});

    /* ---------------------------------------------------------------- the query pass */
    op_embed = rw(b, RAD_OP(b, "embed_lookup",
                            RAD_PARAMS(RAD_RANGE("M", 1, qrows), RAD_INT("n_embd", g.n_embd),
                                       RAD_INT("n_vocab", g.n_vocab), RAD_STR("dtype", g.dtype),
                                       RAD_INT("vocab_offset", g.vocab_off)),
                            RAD_WEIGHTS(w_tok)),
                       {}, {w.x});
    if (g.world > 1)
        op_embed_ar = rw(b, RAD_OP(b, "all_reduce",
                                   RAD_PARAMS(RAD_INT("world_size", g.world),
                                              RAD_RANGE("numel", g.n_embd, qrows * g.n_embd),
                                              RAD_STR("dtype", g.dtype), RAD_INT("exact", 1)),
                                   RAD_NOWEIGHTS),
                        {w.x}, {w.x});

    /* The fused norm / residual add / quantise, declared directly (rad_fp8.h's wrapper nests a Geom
     * and an array of it makes g++ 16.1 ICE; see rad_block_dspark.h). */
    auto decl_norm = [&](rad_weight gain, bool fold) -> rad_op {
        rad_op h = RAD_OP(b, "rmsnorm_quant_fp8",
                          RAD_PARAMS(RAD_RANGE("M", 1, qrows), RAD_INT("n", g.n_embd),
                                     RAD_F64("eps", g.eps), RAD_INT("group", RAD_FP8_BLOCK),
                                     RAD_STR("dtype", g.dtype), RAD_F64("wadd", g.wadd)),
                          RAD_WEIGHTS(gain));
        if (!h) return 0;
        rad_buf rd[2] = { fold ? w.h.x : w.x, w.x };
        rad_buf wr[4] = { w.h.q, w.h.s, w.h.x, w.x };
        rad_op_reads (b, h, rd, fold ? 2 : 1);
        rad_op_writes(b, h, wr, fold ? 4 : 3);
        return h;
    };
    op_qat = rw(b, RAD_OP(b, "quant_act_fp8",
                          RAD_PARAMS(RAD_RANGE("M", 1, qrows), RAD_INT("n", qd),
                                     RAD_INT("group", RAD_FP8_BLOCK), RAD_STR("dtype", g.dtype)),
                          RAD_NOWEIGHTS),
                    {w.attn.x}, {w.attn.q, w.attn.s});
    if (!op_qat) return RAD_E_INVAL;

    /* ---------------------------------------------------------------- the bridge's ops.
     * `row_rms` and `rmsnorm_p` both read the stream; the read matrix is per layer, the codebook
     * read and the packed GEMM are shared. */
    op_rms = rw(b, RAD_OP(b, "row_rms",
                          RAD_PARAMS(RAD_RANGE("M", 1, qrows), RAD_INT("n", g.n_embd),
                                     RAD_F64("eps", cfg.eps_bridge), RAD_STR("dtype", g.dtype)),
                          RAD_NOWEIGHTS),
                   {w.x}, {w.rms});
    op_normp = rw(b, RAD_OP(b, "rmsnorm_p",
                            RAD_PARAMS(RAD_RANGE("M", 1, qrows), RAD_INT("n", g.n_embd),
                                       RAD_F64("eps", cfg.eps_bridge), RAD_STR("dtype", g.dtype)),
                            RAD_NOWEIGHTS),
                     {w.x}, {w.nrm});
    op_codes = rw(b, RAD_OP(b, "dspine_read",
                            RAD_PARAMS(RAD_RANGE("M", 1, qrows), RAD_INT("code_size", C),
                                       RAD_INT("block", cfg.block), RAD_INT("n_vocab", g.n_vocab_all),
                                       RAD_STR("dtype", g.dtype)),
                            RAD_WEIGHTS(w_codeb)),
                       {w.prj}, {w.code});
    op_pack = rw(b, RAD_OP(b, "gemm_nt",
                           RAD_PARAMS(RAD_RANGE("M", 1, qrows), RAD_INT("N", 3 * R),
                                      RAD_INT("K", C), RAD_STR("dtype", g.dtype)),
                           RAD_WEIGHTS(w_packed)),
                    {w.code}, {w.pack});
    op_gate = rw(b, RAD_OP(b, "dspine_gate",
                           RAD_PARAMS(RAD_RANGE("M", 1, qrows), RAD_INT("rank", R),
                                      RAD_INT("block", cfg.block), RAD_STR("dtype", g.dtype)),
                           RAD_WEIGHTS(w_gbias)),
                     {w.pack}, {w.msg});
    /* The delta is written over the whole block and the anchor row's message is zero, so the anchor
     * row's delta is zero: no second band, and the reference's "anchor row zeroed" falls out. The
     * magnitude reaches the store as the f32 the reference keeps it in, which is why this is
     * `dspine_write` and not `scale_rows`. */
    op_delta = rw(b, RAD_OP(b, "dspine_write",
                            RAD_PARAMS(RAD_RANGE("M", 1, qrows), RAD_INT("n", g.n_embd),
                                       RAD_STR("dtype", g.dtype)),
                            RAD_NOWEIGHTS),
                     {w.dl, w.rms, w.x}, {w.x});

    for (int64_t l = 0; l < g.n_layer; ++l) {
        const int i = (int)l;
        op_anorm[i] = decl_norm(w_anorm[i], i != 0);
        if (!op_anorm[i]) return RAD_E_INVAL;
        op_qp[i] = w_q[i].gemm(b, qrows, qd, g.n_embd, {w.h.q, w.h.s}, {w.q});
        op_kp[i] = w_k[i].gemm(b, qrows, kvd, g.n_embd, {w.h.q, w.h.s}, {w.k});
        op_vp[i] = w_v[i].gemm(b, qrows, kvd, g.n_embd, {w.h.q, w.h.s}, {w.v});
        if (!op_qp[i] || !op_kp[i] || !op_vp[i]) return RAD_E_INVAL;
        op_qn[i] = rw(b, RAD_OP(b, "rmsnorm",
                                RAD_PARAMS(RAD_RANGE("M", 1, qrows * g.n_head),
                                           RAD_INT("n", g.head_dim), RAD_F64("eps", g.eps),
                                           RAD_F64("wadd", g.wadd_qk), RAD_STR("dtype", g.dtype)),
                                RAD_WEIGHTS(w_qn[i])),
                         {w.q}, {w.q});
        op_kn[i] = rw(b, RAD_OP(b, "rmsnorm",
                                RAD_PARAMS(RAD_RANGE("M", 1, qrows * g.n_head_kv),
                                           RAD_INT("n", g.head_dim), RAD_F64("eps", g.eps),
                                           RAD_F64("wadd", g.wadd_qk), RAD_STR("dtype", g.dtype)),
                                RAD_WEIGHTS(w_kn[i])),
                         {w.k}, {w.k});
        op_op[i] = w_o[i].gemm(b, qrows, g.n_embd, qd, {w.attn.q, w.attn.s}, {w.h.x});
        if (!op_op[i]) return RAD_E_INVAL;
        op_fnorm[i] = decl_norm(w_fnorm[i], true);
        if (!op_fnorm[i]) return RAD_E_INVAL;
        op_gu[i] = w_gu[i].gemm(b, qrows, 2 * g.n_ff, g.n_embd, {w.h.q, w.h.s}, {w.gate_up});
        /* The fold is an fp8a8 tile, so an MXFP4 or M2XFP4 gate_up takes the pair and the
         * separate `silu_mul`, as DFlash2 does. */
        if (!w_gu[i].mx && !w_gu[i].m2x)
            op_gug[i] = decl_gated_fold(b, qrows, 2 * g.n_ff, g.n_embd, w_gu[i].w, w_gu[i].s,
                                        {w.h.q, w.h.s}, {w.ffn.q, w.ffn.s}, &gated_rows);
        op_dn[i] = w_dn[i].gemm(b, qrows, g.n_embd, g.n_ff, {w.ffn.q, w.ffn.s}, {w.h.x});
        if (!op_gu[i] || !op_dn[i]) return RAD_E_INVAL;
        /* The bridge, after this layer's feed-forward has been folded into the stream: it reads
         * `w.x` and writes `w.x`, in place, as the context pass's norm does. */
        op_read[i] = rw(b, RAD_OP(b, "gemm_nt",
                                  RAD_PARAMS(RAD_RANGE("M", 1, qrows), RAD_INT("N", C),
                                             RAD_INT("K", g.n_embd), RAD_STR("dtype", g.dtype)),
                                  RAD_WEIGHTS(w_read[i])),
                           {w.nrm}, {w.prj});
        op_write[i] = rw(b, RAD_OP(b, "gemm_nt",
                                   RAD_PARAMS(RAD_RANGE("M", 1, qrows), RAD_INT("N", g.n_embd),
                                              RAD_INT("K", R), RAD_STR("dtype", g.dtype)),
                                   RAD_WEIGHTS(w_write[i])),
                            {w.msg}, {w.dl});
    }

    op_qrope = rw(b, decl_rotary(b, g, "rope",
                                 RAD_PARAMS(RAD_RANGE("M", 1, qrows), RAD_INT("head_dim", g.head_dim),
                                            RAD_INT("n_head", g.n_head), RAD_INT("n_head_kv", 0),
                                            RAD_F64("theta", g.theta), RAD_F64("scale", g.rope_scale),
                                            RAD_STR("mode", "neox")),
                                 RAD_NOWEIGHTS),
                      {w.q}, {w.q});
    op_krope = rw(b, decl_rotary(b, g, "rope",
                                 RAD_PARAMS(RAD_RANGE("M", 1, qrows), RAD_INT("head_dim", g.head_dim),
                                            RAD_INT("n_head", g.n_head_kv), RAD_INT("n_head_kv", 0),
                                            RAD_F64("theta", g.theta), RAD_F64("scale", g.rope_scale),
                                            RAD_STR("mode", "neox")),
                                 RAD_NOWEIGHTS),
                      {w.k}, {w.k});
    op_store = rw(b, RAD_OP(b, "kv_store",
                            RAD_PARAMS(RAD_RANGE("M", 1, qrows), RAD_INT("head_dim", g.head_dim),
                                       RAD_INT("n_head_kv", g.n_head_kv),
                                       RAD_INT("block_size", rad_kv_block_size(b, kv)),
                                       RAD_STR("kv_dtype", g.kv_dtype)),
                            RAD_NOWEIGHTS),
                     {w.k, w.v}, {});
    op_act = rw(b, RAD_OP(b, "silu_mul",
                          RAD_PARAMS(RAD_RANGE("M", 1, qrows), RAD_INT("n", g.n_ff),
                                     RAD_STR("dtype", g.dtype)),
                          RAD_NOWEIGHTS),
                   {w.gate_up}, {w.ffn.x});
    op_qff = rw(b, RAD_OP(b, "quant_act_fp8",
                          RAD_PARAMS(RAD_RANGE("M", 1, qrows), RAD_INT("n", g.n_ff),
                                     RAD_INT("group", RAD_FP8_BLOCK), RAD_STR("dtype", g.dtype)),
                          RAD_NOWEIGHTS),
                   {w.ffn.x}, {w.ffn.q, w.ffn.s});
    if (g.world > 1)
        op_ar = rw(b, RAD_OP(b, "all_reduce",
                             RAD_PARAMS(RAD_INT("world_size", g.world),
                                        RAD_RANGE("numel", g.n_embd, qrows * g.n_embd),
                                        RAD_STR("dtype", g.dtype), RAD_INT("exact", g.wire_exact),
                                        RAD_INT("min_bytes", g.wire_min_bytes)),
                             RAD_NOWEIGHTS),
                      {w.h.x}, {w.h.x});
    /* The drafter's own final norm is not applied to the stream: the tail normalises with the
     * bridge's RMS and folds `norm.weight` into the head rows, as `tg` does. `dflash.norm.weight`
     * is declared so the checkpoint's tensor is accounted for, and the bridge reads it on the host
     * side of scripts/dspine_tables.py. */

    /* ---------------------------------------------------------------- the tail
     *
     * Rows are gathered by `out_ids`, the engine's contract for which rows draft, so the anchor row
     * drops out without needing a row-offset slice. The same gather carries the last layer's packed
     * values and RMS, which the walk reads as `q` and `rms`. */
    op_gather = rw(b, RAD_OP(b, "gather_rows",
                             RAD_PARAMS(RAD_RANGE("M", 1, srows), RAD_INT("n", g.n_embd),
                                        RAD_STR("dtype", g.dtype)),
                             RAD_NOWEIGHTS),
                      {w.x}, {w.sel_h});
    op_gather_q = rw(b, RAD_OP(b, "gather_rows",
                               RAD_PARAMS(RAD_RANGE("M", 1, srows), RAD_INT("n", 3 * R),
                                          RAD_STR("dtype", g.dtype)),
                               RAD_NOWEIGHTS),
                        {w.pack}, {w.sel_q});
    op_gather_r = rw(b, RAD_OP(b, "gather_rows",
                               RAD_PARAMS(RAD_RANGE("M", 1, srows), RAD_INT("n", 1),
                                          RAD_STR("dtype", "f32")),
                               RAD_NOWEIGHTS),
                        {w.rms}, {w.sel_r});
    /* The candidate set is the target's head over the raw rows. A bf16 head goes through
     * `gemm_nt`, whose bf16 row writes bf16 logits, as it always did. A coded head cannot: a
     * quantised head has no `gemm_nt` row, so the projection is `logits_gemm`, the vocabulary
     * edge's own op, whose `logits_gemm_fp8` and `logits_gemm_i8` rows read the head's codes and
     * scales and write f32 (libr4d/r4d_rows.cpp). That is the shape DFlash2's 2-bit draft head is
     * scored in (rad_block_dflash2.h's op_drerank, over the head mtp_fp8.h declares at its own
     * op_logits). Both feeds are declared unconditionally: `row_topk` below is the rescore's
     * proposer, so no arm of the drafter runs without it. */
    const bool coded_head = std::strcmp(head_dtype, "bf16") != 0;
    if (coded_head && !w_head_lm) {
        fprintf(stderr, "radiance: dspine's head is coded (%s) but the plugin gave it no joined "
                        "head weight to project with\n", head_dtype);
        return RAD_E_INVAL;
    }
    if (coded_head)
    op_dlog = rw(b, RAD_OP(b, "logits_gemm",
                           RAD_PARAMS(RAD_RANGE("M", 1, srows), RAD_INT("n_vocab", head_rows(g)),
                                      RAD_INT("n_embd", g.n_embd), RAD_STR("dtype", g.dtype)),
                           RAD_WEIGHTS(w_head_lm)),
                    {w.sel_h}, {w.dlog32});
    else
    op_logits = rw(b, RAD_OP(b, "gemm_nt",
                             RAD_PARAMS(RAD_RANGE("M", 1, srows), RAD_INT("N", head_rows(g)),
                                        RAD_INT("K", g.n_embd), RAD_STR("dtype", g.dtype)),
                             RAD_WEIGHTS(w_head)),
                      {w.sel_h}, {w.dlog});
    /* `row_topk` has one row, `rowtopk_bf16`, and it reads bf16 (its C_IN("dtype", "bf16")), so the
     * f32 feed is narrowed first: one more element pass, kRerankR of a whole vocabulary's worth. */
    if (coded_head)
    op_cast = rw(b, RAD_OP(b, "cast",
                           RAD_PARAMS(RAD_RANGE("M", 1, srows), RAD_INT("n", head_rows(g)),
                                      RAD_STR("from", "f32"), RAD_STR("to", "bf16")),
                           RAD_NOWEIGHTS),
                    {w.dlog32}, {w.dlog});
    /* Exact rescoring when the target's head can be read row by row, the way DFlash2 rescores
     * (rad_block_dflash2.h's op_drerank): the coarse head proposes its top kRerankR, `logit_rerank`
     * scores those against the target's head and re-sorts, and `row_topk_merge` narrows the best
     * top_k back into `cand`/`unary`, so the walk reads the plane it has always read. A head stored
     * at a width logit_rerank cannot read keeps the coarse scores and a top_k wide candidate set.
     *
     * The merge reads the pair plane as `world_size` sets of top_k, so top_k has to divide
     * kRerankR: this checkpoint's head_topk of 16 gives the two sets of 16 the merge is sized for,
     * and a top_k that does not divide it leaves a partial set, so the rescore stays off. */
    const bool rerank = w_lm && (head_sharded(g) || g.world <= 1) && cfg.top_k <= kRerankR &&
                        kRerankR % cfg.top_k == 0;
    if (!rerank) top_w = cfg.top_k;
    if (coded_head && !w.dlog32) {
        fprintf(stderr, "radiance: dspine was given a coded head (%s) but no f32 plane for its "
                        "logits\n", head_dtype);
        return RAD_E_INVAL;
    }
    const rad_buf ct = rerank ? w.rcand  : w.cand;
    const rad_buf ut = rerank ? w.runary : w.unary;
    if (rerank && (!ct || !ut || !w.rpairs)) {
        fprintf(stderr, "radiance: dspine was given a head to rescore against but no rescore "
                        "planes (rcand %u, runary %u, rpairs %u)\n", (unsigned)ct,
                (unsigned)ut, (unsigned)w.rpairs);
        return RAD_E_INVAL;
    }
    /* The coarse top-K always runs: without the rescore it is the candidate set, and with it the
     * wide planes are `logit_rerank`'s own input list, which that op only rescores and re-sorts --
     * an id it cannot read becomes a pad, so an unfed plane would propose one id forever. */
    op_topk = rw(b, RAD_OP(b, "row_topk",
                           RAD_PARAMS(RAD_RANGE("M", 1, srows), RAD_INT("N", head_rows(g)),
                                      RAD_INT("R", top_w), RAD_STR("dtype", "bf16")),
                           RAD_NOWEIGHTS),
                    {w.dlog}, {ct, ut});
    if (rerank) {
        op_rerank = rw(b, RAD_OP(b, "logit_rerank",
                                 RAD_PARAMS(RAD_RANGE("M", 1, srows), RAD_INT("R", top_w),
                                            RAD_INT("n_vocab", head_rows(g)),
                                            RAD_INT("n_embd", g.n_embd),
                                            RAD_INT("vocab_off", g.vocab_off),
                                            RAD_STR("dtype", g.dtype)),
                                 RAD_WEIGHTS(w_lm)),
                          {w.sel_h, w.rcand}, {w.rcand, w.runary, w.rpairs});
        if (!op_rerank) return RAD_E_INVAL;
        /* The narrowing is a merge over one rank's own plane, not a reduction across ranks: the
         * plane is already sorted, and no other op copies a row's first top_k entries. */
        op_narrow = rw(b, RAD_OP(b, "row_topk_merge",
                                 RAD_PARAMS(RAD_RANGE("M", 1, srows), RAD_INT("R", cfg.top_k),
                                            RAD_INT("world_size", kRerankR / cfg.top_k),
                                            RAD_STR("dtype", g.dtype)),
                                 RAD_NOWEIGHTS),
                          {w.rpairs}, {w.cand, w.unary});
        if (!op_narrow) return RAD_E_INVAL;
    }
    /* One sequence's whole block per row of this op: it needs the anchor (from the step's token_ids,
     * `block` a sequence with the anchor first), the rows' q and rms, and both vocabulary tables.
     * `nweight` is the drafter's own final norm: the base term reads the raw row scaled by it, the
     * way the reference folds it into `base` but not into the candidate set's logits. `dtype` names
     * the head, since a block-fp8 head is a different row; the bridge's rows stay the act dtype. */
    op_walk = rw(b, RAD_OP(b, "dspine_walk",
                           RAD_PARAMS(RAD_RANGE("M", 1, g.max_seqs),
                                      RAD_INT("steps", cfg.steps()), RAD_INT("top_k", cfg.top_k),
                                      RAD_INT("rank", R), RAD_INT("n_embd", g.n_embd),
                                      RAD_INT("n_vocab", g.n_vocab_all),
                                      RAD_INT("anchor_stride", cfg.block),
                                      RAD_STR("dtype", head_dtype)),
                           RAD_WEIGHTS(w_head, w_hscale, w_norm, w_tg, w_tsv, w_gbias)),
                    {w.sel_h, w.sel_q, w.sel_r, w.cand}, {w.tokens});

    /* --draft-coupling: the walk again, sampled (abi/rad_spechub.h, rad_dspine_couple_walk), over
     * the same candidate planes right after the greedy walk. It reads the base scores the candidate
     * set was selected from (`cand`/`unary`, the same two planes DFlash2's coupled walk reads), the
     * rows' gate half and RMS (`sel_q`/`sel_r`, the same gathers dspine_walk reads) and the bridge's
     * two tables. A greedy request's row keeps the walk's tokens; a sampled one gets x ~ Q at every
     * position and the Q it was drawn from, which the engine reads back and binds to the verify. The
     * tokens stay global ids, so the engine's take (ADV_BTAKE) is unchanged. */
    if (w.couple_draws || w.couple_state) {
        if (!w.couple_draws || !w.couple_state || cfg.steps() > RAD_MTP_COUPLE_MAX_ROUNDS ||
            cfg.top_k > RAD_DFLASH_COUPLE_MAX_K || R > RAD_DFLASH_COUPLE_MAX_R ||
            R % RAD_DFLASH_EDGE_PARTS)
            return RAD_E_UNSUPPORTED;
        op_couple = rw(b, RAD_OP(b, "dspine_couple_propose",
                                 RAD_PARAMS(RAD_RANGE("M", 1, g.max_seqs),
                                            RAD_INT("steps", cfg.steps()),
                                            RAD_INT("top_k", cfg.top_k), RAD_INT("rank", R),
                                            RAD_INT("n_vocab", g.n_vocab_all),
                                            RAD_INT("anchor_stride", cfg.block),
                                            RAD_INT("max_rounds", cfg.steps()),
                                            RAD_F64("q_temp", cfg.q_temp)),
                                 RAD_WEIGHTS(w_tg, w_tsv, w_gbias)),
                       {w.cand, w.unary, w.sel_q, w.sel_r},
                       {w.tokens, w.couple_state});
        if (!op_couple) return RAD_E_INVAL;
    }

    return RAD_OK;
}

/* ------------------------------------------------------------------------------ the context pass */

inline void Dspine::context(RadCtx* c, const RadBatch* batch) const {
    const int64_t T = batch->n_tok;
    if (T <= 0) return;
    const RadKVGroupBatch* kvb = kv_batch(batch, kv);
    const int32_t* slot  = kvb ? kvb->slot_mapping : nullptr;
    RAD_ISSUE_N(c, op_qsrc, T, brows(w.src, T), brows(w.srcq, T), brows(w.srcs, T));
    RAD_ISSUE_N(c, op_cfc, T, brows(w.srcq, T), brows(w.srcs, T), RAD_W(w_fc.w), RAD_W(w_fc.s),
                brows(w.c, T), RAD_NONE, w_fc.bref());
    RAD_ISSUE_N(c, op_cnorm, T, brows(w.c, T), RAD_W(w_hnorm), brows(w.c, T));
    RAD_ISSUE_N(c, op_qc, T, brows(w.c, T), brows(w.cq, T), brows(w.cs, T));
    for (int64_t l = 0; l < g.n_layer; ++l) {
        const int i = (int)l;
        RAD_ISSUE_N(c, op_ck[i], T, brows(w.cq, T), brows(w.cs, T),
                    RAD_W(w_k[i].w), RAD_W(w_k[i].s), brows(w.ck, T), RAD_NONE, w_k[i].bref());
        RAD_ISSUE_N(c, op_cv[i], T, brows(w.cq, T), brows(w.cs, T),
                    RAD_W(w_v[i].w), RAD_W(w_v[i].s), brows(w.cv, T), RAD_NONE, w_v[i].bref());
        RAD_ISSUE_N(c, op_cknorm[i], T * g.n_head_kv,
                    brows(w.ck, T * g.n_head_kv), RAD_W(w_kn[i]),
                    brows(w.ck, T * g.n_head_kv));
        RAD_ISSUE_N(c, op_crope, T, brows(w.ck, T), praw(batch->positions, RAD_I32, T));
        RAD_ISSUE_N(c, op_cstore, T, brows(w.ck, T), brows(w.cv, T),
                    praw(slot, RAD_I32, T), kv_cache(kv, first_layer + i));
    }
}

/* ------------------------------------------------------------------------------ the query pass */

inline void Dspine::step(RadCtx* c, const RadBatch* batch) const {
    const int64_t T = batch->n_tok;
    if (T <= 0) return;
    const RadKVGroupBatch* kvb = kv_batch(batch, kv);
    const int32_t* slot  = kvb ? kvb->slot_mapping : nullptr;
    const int32_t* table = kvb ? kvb->block_table  : nullptr;
    const int32_t* used  = kvb ? kvb->seqused      : nullptr;

    /* The fused norm. Folded, `x` is the previous block's delta in `h.x` and the stream is the
     * residual; unfolded (layer 0), `x` is the stream and the residual is RAD_NONE. */
    auto issue_norm = [&](rad_op op, bool fold, rad_weight gain, int64_t rows) {
        RAD_ISSUE_N(c, op, rows, brows(fold ? w.h.x : w.x, rows),
                    fold ? brows(w.x, rows) : RAD_NONE, RAD_W(gain),
                    brows(w.h.q, rows), brows(w.h.s, rows), brows(w.h.x, rows));
    };

    RAD_ISSUE_N(c, op_embed, T, praw(batch->token_ids, RAD_I32, T), RAD_W(w_tok),
                brows(w.x, T));
    if (op_embed_ar)
        RAD_ISSUE_N(c, op_embed_ar, (int64_t)T * g.n_embd, brows(w.x, T), RAD_NONE);

    for (int64_t l = 0; l < g.n_layer; ++l) {
        const int i = (int)l;

        /* ---- attention, causal over the block and the context */
        issue_norm(op_anorm[i], i != 0, w_anorm[i], T);
        RAD_ISSUE_N(c, op_qp[i], T, brows(w.h.q, T), brows(w.h.s, T),
                    RAD_W(w_q[i].w), RAD_W(w_q[i].s), brows(w.q, T), RAD_NONE, w_q[i].bref());
        RAD_ISSUE_N(c, op_kp[i], T, brows(w.h.q, T), brows(w.h.s, T),
                    RAD_W(w_k[i].w), RAD_W(w_k[i].s), brows(w.k, T), RAD_NONE, w_k[i].bref());
        RAD_ISSUE_N(c, op_vp[i], T, brows(w.h.q, T), brows(w.h.s, T),
                    RAD_W(w_v[i].w), RAD_W(w_v[i].s), brows(w.v, T), RAD_NONE, w_v[i].bref());
        RAD_ISSUE_N(c, op_qn[i], T * g.n_head, brows(w.q, T), RAD_W(w_qn[i]), brows(w.q, T));
        RAD_ISSUE_N(c, op_kn[i], T * g.n_head_kv, brows(w.k, T), RAD_W(w_kn[i]), brows(w.k, T));
        RAD_ISSUE_N(c, op_qrope, T, brows(w.q, T), praw(batch->positions, RAD_I32, T));
        RAD_ISSUE_N(c, op_krope, T, brows(w.k, T), praw(batch->positions, RAD_I32, T));
        /* Noise rows are stored past `seqused`, where the next context pass overwrites them. */
        RAD_ISSUE_N(c, op_store, T, brows(w.k, T), brows(w.v, T),
                    praw(slot, RAD_I32, T), kv_cache(kv, first_layer + i));
        RAD_ISSUE_N(c, op_attn, batch->max_q_len,
                    brows(w.q, T), kv_cache(kv, first_layer + i),
                    praw2(table, RAD_I32, batch->n_seq, kvb ? kvb->block_table_pitch : 0),
                    praw(used, RAD_I32, batch->n_seq),
                    RAD_NONE, RAD_NONE,
                    praw(batch->cu_seqlens, RAD_I32, batch->n_seq + 1),
                    brows(w.attn.x, T));
        RAD_ISSUE_N(c, op_qat, T, brows(w.attn.x, T), brows(w.attn.q, T), brows(w.attn.s, T));
        RAD_ISSUE_N(c, op_op[i], T, brows(w.attn.q, T), brows(w.attn.s, T),
                    RAD_W(w_o[i].w), RAD_W(w_o[i].s), brows(w.h.x, T), RAD_NONE, w_o[i].bref());
        if (op_ar) RAD_ISSUE_N(c, op_ar, T * g.n_embd, brows(w.h.x, T), RAD_NONE);

        /* ---- the feed-forward, behind the same fused norm-add-quantise */
        issue_norm(op_fnorm[i], true, w_fnorm[i], T);
        if (op_gug[i]) {
            RAD_ISSUE_N(c, op_gug[i], T, brows(w.h.q, T), brows(w.h.s, T),
                        RAD_W(w_gu[i].w), RAD_W(w_gu[i].s),
                        brows(w.ffn.q, T), brows(w.ffn.s, T));
        } else {
            RAD_ISSUE_N(c, op_gu[i], T, brows(w.h.q, T), brows(w.h.s, T),
                        RAD_W(w_gu[i].w), RAD_W(w_gu[i].s), brows(w.gate_up, T), RAD_NONE, w_gu[i].bref());
            RAD_ISSUE_N(c, op_act, T, brows(w.gate_up, T), brows(w.ffn.x, T));
            RAD_ISSUE_N(c, op_qff, T, brows(w.ffn.x, T), brows(w.ffn.q, T), brows(w.ffn.s, T));
        }
        RAD_ISSUE_N(c, op_dn[i], T, brows(w.ffn.q, T), brows(w.ffn.s, T),
                    RAD_W(w_dn[i].w), RAD_W(w_dn[i].s), brows(w.h.x, T), RAD_NONE, w_dn[i].bref());
        if (op_ar) RAD_ISSUE_N(c, op_ar, T * g.n_embd, brows(w.h.x, T), RAD_NONE);

        /* ---- the bridge, over the stream this layer just wrote. The fold that put the feed-forward
         * delta into `w.x` happened at the next layer's norm in the trunk's order, so fold it here
         * with the plain pair: `w.x` holds the stream plus this layer's delta only after the add. */
        RAD_ISSUE_N(c, op_rms, T, brows(w.x, T), brows(w.rms, T));
        RAD_ISSUE_N(c, op_normp, T, brows(w.x, T), brows(w.nrm, T));
        RAD_ISSUE_N(c, op_read[i], T, brows(w.nrm, T), RAD_W(w_read[i]), brows(w.prj, T));
        RAD_ISSUE_N(c, op_codes, T, brows(w.prj, T), RAD_W(w_codeb),
                    praw(batch->token_ids, RAD_I32, T), brows(w.code, T));
        RAD_ISSUE_N(c, op_pack, T, brows(w.code, T), RAD_W(w_packed), brows(w.pack, T));
        RAD_ISSUE_N(c, op_gate, T, brows(w.pack, T), RAD_W(w_gbias), brows(w.msg, T));
        RAD_ISSUE_N(c, op_write[i], T, brows(w.msg, T), RAD_W(w_write[i]), brows(w.dl, T));
        RAD_ISSUE_N(c, op_delta, T, brows(w.dl, T), brows(w.rms, T), brows(w.x, T),
                    brows(w.x, T));
    }

    /* ---- the tail: the target's head, the candidate set, and the walk. */
    const int64_t S = batch->n_out;
    if (S <= 0) return;
    RAD_ISSUE_N(c, op_gather, S, RAD_B(w.x), praw(batch->out_ids, RAD_I32, S),
                brows(w.sel_h, S));
    RAD_ISSUE_N(c, op_gather_q, S, RAD_B(w.pack), praw(batch->out_ids, RAD_I32, S),
                brows(w.sel_q, S));
    RAD_ISSUE_N(c, op_gather_r, S, RAD_B(w.rms), praw(batch->out_ids, RAD_I32, S),
                brows(w.sel_r, S));
    /* Rescored, the coarse top-K lands in the wide planes and the merge puts the walk's own
     * top_k-wide set back where it always was. */
    const rad_buf ct = op_rerank ? w.rcand  : w.cand;
    const rad_buf ut = op_rerank ? w.runary : w.unary;
    if (op_dlog)
        RAD_ISSUE_N(c, op_dlog, S, brows(w.sel_h, S), RAD_W(w_head_lm), brows(w.dlog32, S));
    else
        RAD_ISSUE_N(c, op_logits, S, brows(w.sel_h, S), RAD_W(w_head), brows(w.dlog, S));
    if (op_cast)
        RAD_ISSUE_N(c, op_cast, S, brows(w.dlog32, S), brows(w.dlog, S));
    RAD_ISSUE_N(c, op_topk, S, brows(w.dlog, S), brows(ct, S), brows(ut, S));
    if (op_rerank) {
        RAD_ISSUE_N(c, op_rerank, S, brows(w.sel_h, S), RAD_W(w_lm), brows(w.rcand, S),
                    brows(w.rcand, S), brows(w.runary, S), brows(w.rpairs, S));
        RAD_ISSUE_N(c, op_narrow, S, brows(w.rpairs, S), brows(w.cand, S), brows(w.unary, S));
    }
    RAD_ISSUE_N(c, op_walk, batch->n_seq, brows(w.sel_h, S), brows(w.sel_q, S),
                brows(w.sel_r, S), brows(w.cand, S), praw(batch->token_ids, RAD_I32, T),
                RAD_W(w_head), RAD_W(w_hscale), RAD_W(w_norm), RAD_W(w_tg), RAD_W(w_tsv),
                RAD_W(w_gbias), brows(w.tokens, batch->n_seq));
    if (op_couple)
        RAD_ISSUE_N(c, op_couple, batch->n_seq, brows(w.cand, S), brows(w.unary, S),
                    brows(w.sel_q, S), brows(w.sel_r, S),
                    RAD_W(w_tg), RAD_W(w_tsv), RAD_W(w_gbias),
                    praw(batch->token_ids, RAD_I32, T),
                    praw(batch->seq_ids, RAD_I32, batch->n_seq),
                    brows(w.couple_draws, batch->n_seq), brows(w.tokens, batch->n_seq),
                    RAD_B(w.couple_state));
}

}  // namespace arch
}  // namespace rad

#endif  // RAD_BLOCK_DSPINE_H
