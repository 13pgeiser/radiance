/* r3d_fuse.cpp -- the fusion hooks (`RadKernelInfo::replaces`) of the collective rows that have one in
 * libhalo: ar_rmsnorm_quant_fp8 (all_reduce then rmsnorm_quant_fp8) and ar_gather_hc_write /
 * ar_gather_hc_write_4rank (moe_gather then ar_hc_write). Ported from libhalo/halo_fuse.cpp (the step
 * builder, lines 84-185 and 195-203, and the two hooks, lines 802-899), r3d_fuse_ -> r3d_fuse_.
 * Pure host code, like r3d_rows.cpp. */

#include "r3d_plugin.h"

#include <cstring>
#include <initializer_list>

namespace {

/* ==================================================================== reading the fused geometry
 *
 * Not halo_pgeti_or(): that reads RAD_P_INT only, which suits a launch (every range has collapsed
 * to the band's value), but this hook, like `opd_shape`, can see ranges still open. A RAD_P_RANGE
 * reads as its high bound, as in the operand descriptions the caller's buffers were sized from. */
int64_t pi(const RadParam* p, int n_p, const char* k, int64_t dflt = 0) {
    if (!p || !k) return dflt;
    for (int i = 0; i < n_p; ++i) {
        if (!p[i].key || std::strcmp(p[i].key, k) != 0) continue;
        if (p[i].kind == RAD_P_INT)   return (int64_t)p[i].ival;
        if (p[i].kind == RAD_P_RANGE) return (int64_t)p[i].ihi;
        return dflt;
    }
    return dflt;
}

/* Fused operand i when `present` has it, else RAD_FUSE_NONE: the wiring of an optional operand. */
int16_t opt_opd(uint64_t present, int i) {
    return RAD_FUSE_HAS(present, i) ? (int16_t)i : (int16_t)RAD_FUSE_NONE;
}

/* ==================================================================== building one step
 *
 * A step names its op, then its parameters in the step op's spelling, then its operand wiring in
 * the step op's schema order, so the operand count can be checked by eye against halo_rows.cpp
 * (the ABI checks it too).
 *
 * `ok` records a required parameter the fused geometry lacks, and wire() refuses the step. A step
 * resolved at the wrong geometry would produce a difference that reads as a kernel fault.
 */
struct Step {
    RadFuseStep* s;
    bool         ok = true;

    Step(RadFuseStep* out, const char* op) : s(out) {
        *s = RadFuseStep{};
        s->op = op;
    }

    /* Copies a fused-op parameter verbatim, kind included. `M` is ranged on every op here, and
     * collapsing it would select a different band, which for a banded family like the fp8 GEMMs
     * is a different kernel and summation order. `eps` and `wadd` are RAD_P_F64. */
    Step& mirror(const RadParam* p, int n_p, const char* key) {
        const RadParam* f = rad_param_find(p, n_p, key);
        if (!f || s->n_p >= RAD_MAX_FUSE_PARAMS) { ok = false; return *this; }
        s->p[s->n_p++] = *f;
        return *this;
    }

    /* As mirror(), for a parameter optional in both ops: absent stays absent. A constraint whose
     * key the geometry lacks does not hold, so inventing `wadd = 0` could route the step to a
     * different row. */
    Step& mirror_opt(const RadParam* p, int n_p, const char* key) {
        const RadParam* f = rad_param_find(p, n_p, key);
        if (!f) return *this;
        return mirror(p, n_p, key);
    }

    /* Built field by field: rad_types.h's RAD_INT / RAD_STR are C compound literals, only a GNU
     * extension in C++. */
    Step& pint(const char* key, long long v) {
        if (s->n_p >= RAD_MAX_FUSE_PARAMS) { ok = false; return *this; }
        RadParam q{};
        q.key  = key;
        q.kind = RAD_P_INT;
        q.ival = v;
        s->p[s->n_p++] = q;
        return *this;
    }

    Step& pf64(const char* key, double v) {
        if (s->n_p >= RAD_MAX_FUSE_PARAMS) { ok = false; return *this; }
        RadParam q{};
        q.key  = key;
        q.kind = RAD_P_F64;
        q.dval = v;
        s->p[s->n_p++] = q;
        return *this;
    }

    Step& pstr(const char* key, const char* v) {
        if (!v || s->n_p >= RAD_MAX_FUSE_PARAMS) { ok = false; return *this; }
        RadParam q{};
        q.key  = key;
        q.kind = RAD_P_STR;
        q.sval = v;
        s->p[s->n_p++] = q;
        return *this;
    }

    /* One entry per operand of the step's op, in schema order: a fused-kernel operand index,
     * RAD_FUSE_TMP(t) for a temporary between steps, or RAD_FUSE_NONE for an optional operand the
     * step does not pass. */
    int wire(std::initializer_list<int> from) {
        if (!ok) return RAD_E_UNSUPPORTED;
        if (from.size() > RAD_MAX_FUSE_OPD) return RAD_E_INVAL;
        for (int v : from) s->from[s->n_from++] = (int16_t)v;
        return RAD_OK;
    }
};

/* The fp8 folds quantise only on the checkpoint's scale grid: the shims and the operand
 * descriptions test `group` against halo_quant_act_fp8_group(). Any other group has no fused kernel
 * and so no chain. */
bool fp8_geometry_ok(const RadParam* p, int n_p, int64_t M, int64_t n) {
    return M > 0 && n > 0 && pi(p, n_p, "group", R3D_FP8_BLOCK) == R3D_FP8_BLOCK;
}

}  /* namespace */
/* ==========================================================================================
 * ar_gather_hc_write -- moe_gather, then ar_hc_write.
 * (kernel: libhalo/halo_ar_oneshot_2rank_exact.hip, halo_ar_gather_hc_write_kernel, and at four ranks
 * libhalo/halo_ar_oneshot_Nrank_exact.hip, halo_ar_gather_hc_write_wide_kernel; shim: halo_ar_entry.hip)
 *
 * Operands: [0] y_expert  [1] expert_w  [2] sorted_tok  [3] shared?  [4] shared_gate?  [5] y (inout)
 *           [6] inj  [7] h (inout)
 *
 * Two declared ops with nothing in between: the gather writes `y`, the message that is then
 * reduced in place and written into the streams. The shared-arm pair is optional at the same
 * positions in both ops, so its absence propagates through the wiring. `wire` and `world_size` go
 * to the reducing step unchanged; `world_size` 4 selects ar_hc_write_4rank, as the four-rank row
 * runs.
 */
extern "C" int r3d_fuse_ar_gather_hc_write(const RadParam* p, int n_p, uint64_t present, int step,
                                           RadFuseStep* out) {
    if (!out) return RAD_E_INVAL;
    const int64_t M = pi(p, n_p, "M"), n = pi(p, n_p, "n"), k = pi(p, n_p, "top_k");
    if (M <= 0 || n <= 0 || k <= 0) return RAD_E_UNSUPPORTED;
    switch (step) {
    case 0: {
        Step s(out, "moe_gather");
        s.mirror(p, n_p, "M").mirror(p, n_p, "n").mirror(p, n_p, "top_k")
         .mirror(p, n_p, "dtype").mirror_opt(p, n_p, "act");
        return s.wire({ 0, 1, 2, 3, 4, 5 });   /* y_expert, expert_w, sorted_tok, shared, gate, y */
    }
    case 1: {
        Step s(out, "ar_hc_write");
        s.mirror(p, n_p, "M").mirror(p, n_p, "n").mirror(p, n_p, "hc")
         .mirror(p, n_p, "world_size").mirror(p, n_p, "dtype").mirror_opt(p, n_p, "wire");
        return s.wire({ 5, 6, 7 });            /* y, inj, h */
    }
    default:
        return RAD_E_NOTFOUND;
    }
}

/* ==========================================================================================
 * ar_rmsnorm_quant_fp8 -- the two-rank all-reduce with the norm and the quantiser folded on.
 * (kernel: libhalo/halo_fused_quant_fp8.hip, ar_rmsnorm_quant_fp8_kernel; shim: halo_ar_entry.hip)
 *
 * Operands: [0] x (inout)  [1] residual?  [2] w  [3] q  [4] scale  [5] out_bf16?
 *
 * The second step is `rmsnorm_quant_fp8`, an op with the same two optional operands in the same
 * positions, so `residual` and `out_bf16` are wired straight through and absence propagates
 * without reading `present`.
 *
 * Both wires match exactly. On the exact wire, pass one stores the standalone one-shot's f32 sum
 * as bf16 back into `x` (`a = f2bf(bf2f(xr[i]) + bf2f(pr[i])); xr[i] = a;`). On the compressed
 * wire the reduce loop stores the inverse-rotated sum into `x` as bf16, as the standalone
 * compressed all-reduce does. After the handshake both run `norm_quant_row`, the device function
 * of rmsnorm_quant_fp8. Contrast ar_ln_had_quant_i8, which does not round and has no hook.
 *
 * Three parameters are not copies, and each selects which all-reduce row serves the step:
 *
 *   `numel`      is M * n. `all_reduce` declares the largest message the instance carries, as an
 *                element count, so the band's high bound (how `pi` reads a range) is right.
 *
 *   `exact`      is the fused `wire` inverted. It is required on `all_reduce` and separates
 *                cArExact from cArWht6.
 *
 *   `min_bytes`  is 0, on the compressed wire only. The wht6 shim serves a message below its floor
 *                with the exact kernel (both share the instance's scratch and flag space), but the
 *                fused kernel has no such fallback. Without the key a small message could go out
 *                exact on one side of the comparison and rotated on the other.
 *
 * `hops` is not emitted: no libhalo row reads it, and two ranks have only the one-shot. `y` is
 * RAD_FUSE_NONE: the fused kernel reduces in place into `x`, as every all-reduce row does.
 */
extern "C" int r3d_fuse_ar_rmsnorm_quant_fp8(const RadParam* p, int n_p, uint64_t present, int step,
                                             RadFuseStep* out) {

    if (!out) return RAD_E_INVAL;
    const int64_t M = pi(p, n_p, "M"), n = pi(p, n_p, "n");
    const int64_t world = pi(p, n_p, "world_size");
    const int64_t wire = pi(p, n_p, "wire", 0);
    if (!fp8_geometry_ok(p, n_p, M, n) || world <= 0) return RAD_E_UNSUPPORTED;
    /* The entry point serves wires 0 and 6 only; any other has no kernel and so no chain. */
    if (wire != 0 && wire != 6) return RAD_E_UNSUPPORTED;

    switch (step) {
    case 0: {
        Step s(out, "all_reduce");
        s.mirror(p, n_p, "world_size").pint("numel", (long long)(M * n))
         .mirror(p, n_p, "dtype").pint("exact", wire == 0 ? 1 : 0);
        if (wire != 0) s.pint("min_bytes", 0);
        return s.wire({ 0, RAD_FUSE_NONE });        /* x (inout), y */
    }
    case 1: {
        Step s(out, "rmsnorm_quant_fp8");
        s.mirror(p, n_p, "M").mirror(p, n_p, "n").mirror(p, n_p, "eps")
         .mirror(p, n_p, "group").mirror(p, n_p, "dtype").mirror_opt(p, n_p, "wadd");
        return s.wire({ 0, 1, 2, 3, 4, 5 });        /* x, residual, w, q, scale, out_bf16 */
    }
    default:
        return RAD_E_NOTFOUND;
    }
}
