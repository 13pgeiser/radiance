/* rad_block_mlp_fp8.h -- the SwiGLU feed-forward block with block-scaled FP8 linears.
 *
 *   rmsnorm -> quant_act_fp8 -> gate_up gemm_nt_q -> silu_mul -> quant_act_fp8 -> down gemm_nt_q
 *   -> [all_reduce] -> residual add
 *
 * rad_block_mlp.h documents the architecture. Differences:
 *
 *   - Both projections are LinearFP8 (rad_fp8.h): an E4M3 weight with a bf16 [N/128][K/128]
 *     scale plane, through `gemm_nt_q` at dtype fp8a8.
 *   - Each takes an E4M3 activation quantised every step (the checkpoint's `activation_scheme`
 *     is `dynamic`, so no activation scale is stored).
 *   - Activations between ops stay bf16, so `Geom::dtype` stays "bf16" and every other op
 *     resolves as in the bf16 block.
 *
 * The gate/up fusion survives the format because each part is a whole number of 128-row blocks:
 * two [17408, 5120] sources with [136, 40] scale planes concatenate to [34816, 5120] and
 * [272, 40]. Parts not on a 128-row boundary would misalign every scale after the seam.
 */
#ifndef RAD_BLOCK_MLP_FP8_H
#define RAD_BLOCK_MLP_FP8_H

#include "rad_fp8.h"

namespace rad {
namespace arch {

struct MlpFP8 {
    struct Wire {
        rad_buf x       = 0;   /* [max_tok, n_embd]  the residual stream */
        ActFP8  h{};           /* [max_tok, n_embd]  normed input, then the down-projection output */
        rad_buf gate_up = 0;   /* [max_tok, 2 * n_ff] */
        ActFP8  ffn{};         /* [max_tok, n_ff] */
        /* [max_tok, n_embd] f32, the residual stream's f32 copy, which the block's norm keeps
         * (NormQuantFP8::x32); 0 for none. */
        rad_buf x32     = 0;
        /* [max_tok, 2 * n_ff] f32: gate_up's output unrounded, where the model declares it (beside
         * x32); 0 for none. A block that can (see `gu32`) writes it instead of `gate_up`. */
        rad_buf gate_up32 = 0;
    };

    /* Checkpoint names. `gate`, `up` and `down` name the `.weight` tensors; the checkpoint reader
     * pairs each with its scale plane. */
    struct Src {
        const char* norm  = nullptr;
        const char* gate  = nullptr;
        const char* up    = nullptr;
        const char* down  = nullptr;
    };

    Geom      g{};
    Wire      w{};
    int       layer = 0;

    rad_weight w_norm = 0;
    LinearFP8  gate_up{}, down{};
    NormQuantFP8 nq_h{};
    GateQuantFP8 gq_ffn{};
    rad_op     op_ar = 0, op_add = 0;
    /* gate_up with the gate and quantiser in its epilogue, so the [M, 2*n_ff] bf16 product is
     * never written (unfused, the extra launch and second pass are a sizeable decode cost).
     * Declared beside the pair, not instead of it: the narrow fold serves M <= 64, so prefill
     * chunks take the pair -- unless the model asked for `wide_fold`, whose row serves every M.
     * Byte-identical, as r4d_selftest and ref_test check. */
    rad_op     op_gated = 0;
    int64_t    gated_rows = 0;
    /* The next block absorbs this block's closing all-reduce, so this one must not issue it.
     * Counterpart of `ar_in`; both sides ask ar_fused_ok(g, T), so they agree. */
    bool ar_out = false;
    /* Set before declare: a clamped product (`swiglu_limit`) and its quantiser as one launch
     * (GateQuantFP8::fuse_clamped). */
    bool swiglu_quant = false;
    /* The gate_up product in f32 (Wire::gate_up32): its GEMM at gemm_nt_q_f32 (LinearFP8::out_f32)
     * and the down projection's codes from gated_had_quant_i8g_f32in, so neither the GEMM's output
     * nor the SwiGLU product is rounded to bf16 before the codes. Where the model gave the buffer,
     * the block keeps the f32 stream (x32), its codes are rotated int8, the gate_up weight is int8 or
     * IQR, the product is not clamped and a loaded library declares both ops. Set by declare. */
    bool gu32 = false;
    rad_buf gu_buf() const { return gu32 ? w.gate_up32 : w.gate_up; }

    /* `fold`: a predecessor's delta is still in `w.h.x` and this norm does its residual add
     * (false for the first block of a chain). `add_out`: issue the trailing add here. See
     * rad_fp8.h. */
    /* `wide_fold`: declare the gated fold over the whole prompt (gemm_nt_q_gated_wide, whose row
     * serves every M) rather than the narrow row's 64-row band. Set by a model that runs whole
     * prompts through the fold; every other caller keeps the band and the pair past it. */
    int  declare(RadBuilder* b, Names& nm, const Geom& geom, int l, const Wire& wire,
                 const Src& src, bool fold = false, bool add_out = true,
                 int ar_in = kArNone, bool ar_out_ = false, double swiglu_limit = 0,
                 bool wide_fold = false);
    void step(RadCtx* c, const RadBatch* batch) const;
    /* The block over the first `T` rows of its buffers (see MoeFP8::step_rows). */
    void step_rows(RadCtx* c, int64_t T) const { slice(c, T, 0, T); }
    /* One row slice of the whole block; `rows <= 0` means the rest of the step. */
    void slice(RadCtx* c, int64_t T, int64_t r0, int64_t rows) const;
    /* The slice in its parts, for a caller that runs the norm and the tail elsewhere (qwen35_fp8's
     * pipelined prefill puts both on the second lane): the projections from the normed input to
     * the delta in `w.h.x`, then the all-reduce and add this block issues itself. */
    void body(RadCtx* c, int64_t T, int64_t r0, int64_t rows) const;
    void tail(RadCtx* c, int64_t r0, int64_t rows) const;
    /* The block's all-reduce over rows [r0, r0 + rows) of the output, at `overlap` where declared
     * (a caller that runs it beside other work). */
    void issue_ar(RadCtx* c, int64_t r0, int64_t rows) const {
        RAD_ISSUE_N(c, op_ar_ov ? op_ar_ov : op_ar, rows * g.n_embd,
                    brow_slice(w.h.x, r0, rows, g.n_embd), RAD_NONE);
    }
    /* Set before declare: the `overlap` issue_ar's collective is declared at, 0 for none. */
    int    ar_overlap = 0;
    rad_op op_ar_ov = 0;
};

inline int MlpFP8::declare(RadBuilder* b, Names& nm, const Geom& geom, int l, const Wire& wire,
                           const Src& src, bool fold, bool add_out,
                           int ar_in, bool ar_out_, double swiglu_limit, bool wide_fold) {
    g = geom; w = wire; layer = l;
    ar_out = ar_out_;

    RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.ffn_norm.weight", l), src.norm));
    w_norm = decl_w(b, nm.f("blk.%d.ffn_norm.weight", l), RAD_F32, {g.n_embd},
                    RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(l));

    /* Norm, quantise and residual add in one op (rad_fp8.h: NormQuantFP8). Folded, it adds the
     * previous block's delta from `h` into the stream; unfolded it reads the stream directly.
     * Either way it keeps the stream's f32 copy where the model has one. The trailing `add`
     * (add_out) is bf16 only: the stream it writes is read by a tap or the final norm, and the next
     * norm, unfolded, seeds the copy again from it. */
    nq_h.x32 = w.x32;
    RAD_ARCH_TRY(nq_h.declare(b, g, w_norm, fold ? w.h.x : w.x, w.h, g.n_embd, fold ? w.x : 0,
                              0, ar_in));
    /* The f32 product (gu32): probe the gate_up weight first, for its encoding. */
    const char* gu_base = nm.f("blk.%d.ffn_gate_up", l);
    gu32 = false;
    if (w.gate_up32 && w.x32 && w.h.q8_fed && w.h.q8_rot && swiglu_limit <= 0 &&
        rad_op_declared(b, "gemm_nt_q_f32") && rad_op_declared(b, "gated_had_quant_i8g_f32in")) {
        RAD_ARCH_TRY(gate_up.probe(b, nm, g, gu_base, { src.gate, src.up }));
        gu32 = gate_up.probed_f32;
    }
    gate_up.out_f32 = gu32;
    RAD_ARCH_TRY(gate_up.declare(b, nm, g, gu_base,
                                 2 * g.n_ff, g.n_embd, RAD_SHARD_ROW, grp_layer(l),
                                 { src.gate, src.up }, w.h, gu_buf(), 0, { g.n_ff, g.n_ff }));

    /* The bf16 silu product is written only if the down projection reads the bf16 plane
     * (LinearFP8::reads_x); a block-fp8 down_proj reads only codes and scales, and so does an
     * int8 one fed its codes (ActFP8::q8_fed). */
    const char* down_base = nm.f("blk.%d.ffn_down", l);
    RAD_ARCH_TRY(down.probe(b, nm, g, down_base, { src.down }));
    gq_ffn.fuse_clamped = swiglu_quant;
    /* Where the norm keeps the stream's f32 copy, the down projection's rotated int8 codes are
     * taken of the f32 product too (GateQuantFP8::f32_codes); a head without the copy keeps the
     * bf16 rounding's. */
    gq_ffn.f32_codes = w.x32 != 0;
    gq_ffn.in_f32 = gu32;
    RAD_ARCH_TRY(gq_ffn.declare(b, g, gu_buf(), w.ffn, g.n_ff, "silu", 0,
                               down.reads_x && !(w.ffn.q8_fed && down.probed_i8), false,
                               swiglu_limit));

    /* The fold: decl_gated_fold (an fp8a8 tile) for block-fp8 weights, decl_gated_fold_mx for plain
     * MXFP4 at one to 16 rows (eight where K is short). Other gate_up encodings (M2XFP4 included),
     * and a clamped (swiglu_limit) product, take the pair. Over int8 codes only a host kernel would
     * take it, which would pin the layer's weights to the host. */
    const bool fold_ok = swiglu_limit <= 0 && !gate_up.f32_scale;
    if (fold_ok && !gate_up.bf16 && !gate_up.mx && !gate_up.m2x && !gate_up.paro5 && !gate_up.w4 &&
        !gate_up.i8)
        op_gated = decl_gated_fold(b, g.max_tok, gate_up.N, gate_up.K, gate_up.w, gate_up.ws,
                                   { w.h.q, w.h.s },
                                   gq_ffn.want_x
                                       ? std::initializer_list<rad_buf>{ w.ffn.q, w.ffn.s, w.ffn.x }
                                       : std::initializer_list<rad_buf>{ w.ffn.q, w.ffn.s },
                                   &gated_rows, wide_fold);
    else if (fold_ok && gate_up.mx && !gate_up.paro)
        op_gated = decl_gated_fold_mx(b, g.max_tok, gate_up.N, gate_up.K, gate_up.w, gate_up.ws,
                                      gate_up.wref, { w.h.q, w.h.s },
                                      gq_ffn.want_x
                                          ? std::initializer_list<rad_buf>{ w.ffn.q, w.ffn.s,
                                                                            w.ffn.x }
                                          : std::initializer_list<rad_buf>{ w.ffn.q, w.ffn.s },
                                      &gated_rows);
    RAD_ARCH_TRY(down.declare(b, nm, g, down_base,
                              g.n_embd, g.n_ff, RAD_SHARD_COL, grp_layer(l),
                              { src.down }, w.ffn, w.h.x));

    if (g.world > 1)
        op_ar = rw(b, RAD_OP(b, "all_reduce",
                       RAD_PARAMS(RAD_INT("world_size", g.world),
                                  RAD_RANGE("numel", g.n_embd, g.max_tok * g.n_embd),
                                  RAD_STR("dtype", g.dtype), RAD_INT("exact", g.wire_exact),
                                  RAD_INT("min_bytes", g.wire_min_bytes)),
                       RAD_NOWEIGHTS),
                   {w.h.x}, {w.h.x});
    /* The same collective for a caller that runs it beside other work (issue_ar): at `overlap` 1
     * it gets the rows that hold fewer CUs while waiting on the link. */
    if (g.world > 1 && ar_overlap > 0)
        op_ar_ov = rw(b, RAD_OP(b, "all_reduce",
                          RAD_PARAMS(RAD_INT("world_size", g.world),
                                     RAD_RANGE("numel", g.n_embd, g.max_tok * g.n_embd),
                                     RAD_STR("dtype", g.dtype), RAD_INT("exact", g.wire_exact),
                                     RAD_INT("min_bytes", g.wire_min_bytes),
                                     RAD_INT("overlap", ar_overlap)),
                          RAD_NOWEIGHTS),
                      {w.h.x}, {w.h.x});

    /* Only when the next block's norm will not add (rad_fp8.h: NormQuantFP8). */
    if (add_out)
        op_add = rw(b, RAD_OP(b, "add",
                        RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                   RAD_STR("dtype", g.dtype)),
                        RAD_NOWEIGHTS),
                    {w.x, w.h.x}, {w.x});

    return RAD_OK;
}

/* One row slice of the block; r0 = 0, rows = T is the whole step (`brow_slice` at offset 0 is
 * `brows`). Every op is per row: the norm and quantiser group along K within a row, the GEMMs
 * accumulate each output row independently, and the fused all-reduce reduces within a row
 * (r4d_ar.cpp). So results do not depend on the cut, provided it obeys the band rule in
 * core/runtime/ctx.h. */
inline void MlpFP8::slice(RadCtx* c, int64_t T, int64_t r0, int64_t rows) const {
    if (rows <= 0) rows = T - r0;
    nq_h.step(c, T, r0, rows);
    body(c, T, r0, rows);
    tail(c, r0, rows);
}

inline void MlpFP8::body(RadCtx* c, int64_t T, int64_t r0, int64_t rows) const {
    if (op_gated && rows <= gated_rows && gate_up.mx) {
        RAD_ISSUE_N(c, op_gated, rows, brow_slice(w.h.q, r0, rows, g.n_embd),
                    brow_slice(w.h.s, r0, rows, g.n_embd / RAD_FP8_BLOCK), RAD_W(gate_up.w),
                    RAD_W(gate_up.ws), RAD_W(gate_up.wref), brow_slice(w.ffn.q, r0, rows, g.n_ff),
                    brow_slice(w.ffn.s, r0, rows, g.n_ff / RAD_FP8_BLOCK),
                    gq_ffn.want_x ? brow_slice(w.ffn.x, r0, rows, g.n_ff) : RAD_NONE);
    } else if (op_gated && rows <= gated_rows) {
        RAD_ISSUE_N(c, op_gated, rows, brow_slice(w.h.q, r0, rows, g.n_embd),
                    brow_slice(w.h.s, r0, rows, g.n_embd / RAD_FP8_BLOCK), RAD_W(gate_up.w),
                    RAD_W(gate_up.ws), brow_slice(w.ffn.q, r0, rows, g.n_ff),
                    brow_slice(w.ffn.s, r0, rows, g.n_ff / RAD_FP8_BLOCK),
                    gq_ffn.want_x ? brow_slice(w.ffn.x, r0, rows, g.n_ff) : RAD_NONE);
    } else {
        gate_up.step(c, w.h, gu_buf(), T, r0, rows);
        gq_ffn.step(c, gu_buf(), T, r0, rows);
    }
    down.step(c, w.ffn, w.h.x, T, r0, rows);
}

inline void MlpFP8::tail(RadCtx* c, int64_t r0, int64_t rows) const {
    if (op_ar && !(ar_out && ar_fused_ok(g, rows)))
        RAD_ISSUE_N(c, op_ar, rows * g.n_embd, brow_slice(w.h.x, r0, rows, g.n_embd), RAD_NONE);
    if (op_add)
        RAD_ISSUE_N(c, op_add, rows, brow_slice(w.x, r0, rows, g.n_embd),
                    brow_slice(w.h.x, r0, rows, g.n_embd),
                    brow_slice(w.x, r0, rows, g.n_embd));
}

inline void MlpFP8::step(RadCtx* c, const RadBatch* batch) const {
    const int64_t T = batch->n_tok;
    slice(c, T, 0, T);
}

}  /* namespace arch */
}  /* namespace rad */

#endif /* RAD_BLOCK_MLP_FP8_H */
