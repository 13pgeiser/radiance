/* rad_lora_hook.h -- an optional single-adapter LoRA site behind a block's projection, for an
 * architecture that serves a fixed adapter from a weight sidecar (the looped Qwen4-Exp adapter,
 * docs/LOOPED-QWEN4EXP.md). Off unless the architecture sets `LoraHook::prefix` before the block's
 * declare; then the block declares nothing more and issues nothing more, byte for byte.
 *
 * On, a site is y += (x @ A^T) @ B^T as `lora_shrink_w` (t = x A^T, f32) and `lora_expand_w`
 * (y = bf16(y + scale * t B^T), f32 accumulate, one rounding) on one slot (S = 1), as MoeQ's
 * SharedLora:
 *
 *   <prefix><site>.lora_a   A^T [r, K]   K-sliced (RAD_SHARD_COL) where the base weight's K is split
 *   <prefix><site>.lora_b   B^T [N, r]   N-sliced (RAD_SHARD_ROW) the way the base weight's rows are
 *
 * The architecture hands three buffers, shared by every site: `slot` i32 [>= max_tok] (0 on every
 * row), `scale` f32 [1, >= the widest N] (ones: the adapter's scale and gates are folded into B)
 * and `t` f32 [>= max_tok, r]. `on` gates the issues per step or per pass of the same layer, as
 * MoeQ::sh_lora_on does. Under TP a K-split site's delta is a partial sum over the rank's columns,
 * which the block's existing all-reduce completes. */
#ifndef RAD_LORA_HOOK_H
#define RAD_LORA_HOOK_H

#include "rad_arch.h"

#include <cstdio>
#include <cstdlib>
#include <string>

namespace rad {
namespace arch {

struct LoraHook {
    std::string prefix;              /* "blk.L.loop."; empty: off */
    int64_t     r = 0;
    rad_buf     slot = 0, scale = 0, t = 0;
    mutable bool on = false;
    bool active() const { return !prefix.empty(); }
};

struct LoraSite {
    rad_weight a = 0, b = 0;
    rad_op     shrink = 0, expand = 0;
    rad_op     fused = 0;            /* lora_w, the pair in one launch (RADIANCE_LORA_FUSE) */
    int64_t    N = 0;
};

/* RADIANCE_LORA_FUSE=1 (read once a process): each site also declares lora_w, the shrink and
 * expand in one launch with the pair's bytes, and issues it for steps of up to kLoraFuseRows rows,
 * where its blocks' repeated shrink costs less than the second launch. Unset, nothing changes. */
constexpr int64_t kLoraFuseRows = 32;
inline bool lora_fuse_on() {
    static const bool on = [] {
        const char* e = std::getenv("RADIANCE_LORA_FUSE");
        return e && e[0] == '1' && e[1] == 0;
    }();
    return on;
}

/* This rank's slice of a factor: whole, the even shard (of each of `np` row parts), or container
 * spans [lo, hi) of `n` parts each `tot` long (rad_weight_shard_span(_parts)). */
struct LoraCut {
    int     shard = RAD_SHARD_NONE;
    int     np = 0, n = 0;
    int64_t parts[4] = {}, lo[4] = {}, hi[4] = {}, tot[4] = {};
};
inline LoraCut lora_even(int shard) { LoraCut c; c.shard = shard; return c; }
inline LoraCut lora_span(int shard, int64_t lo, int64_t hi) {
    LoraCut c; c.shard = shard; c.n = 1; c.lo[0] = lo; c.hi[0] = hi; return c;
}

/* Declares one weight at this rank's extents [d0, d1] under its own name (served by the sidecar). */
inline rad_weight lora_weight(RadBuilder* b, const Geom& g, const std::string& n, int64_t d0, int64_t d1,
                              int layer, const LoraCut& cut) {
    const bool split = g.world > 1 && cut.shard != RAD_SHARD_NONE;
    if (map_copy(b, n.c_str(), n.c_str()) != RAD_OK) return 0;
    rad_weight h = decl_w_n(b, n.c_str(), RAD_BF16, { d0, d1 }, RAD_ACCESS_PER_TOKEN,
                            split ? cut.shard : RAD_SHARD_NONE, grp_layer(layer), 0,
                            split && cut.np ? cut.parts : nullptr, split ? cut.np : 0);
    if (h && split && cut.n == 1 && rad_weight_shard_span(b, h, cut.lo[0], cut.hi[0]) != RAD_OK) h = 0;
    if (h && split && cut.n > 1 &&
        rad_weight_shard_span_parts(b, h, cut.lo, cut.hi, cut.tot, cut.n) != RAD_OK)
        h = 0;
    return h;
}

/* Site `site` reading x [rows, K] and adding into y [rows, N] (this rank's extents), declared
 * right behind the projection it sits on. `rows` is the widest issue. */
inline int lora_declare(RadBuilder* b, const Geom& g, const LoraHook& H, int layer, const char* site,
                        int64_t K, int64_t N, const LoraCut& ca, const LoraCut& cb, rad_buf x,
                        rad_buf y, int64_t rows, LoraSite* s) {
    if (!H.active()) return RAD_OK;
    s->N = N;
    s->a = lora_weight(b, g, H.prefix + site + ".lora_a", H.r, K, layer, ca);
    s->b = lora_weight(b, g, H.prefix + site + ".lora_b", N, H.r, layer, cb);
    if (!s->a || !s->b || !H.slot || !H.scale || !H.t || H.r <= 0) {
        fprintf(stderr, "radiance: layer %d: LoRA site %s%s: weights refused or no slot/scale/t "
                        "buffers (serve the adapter sidecar as weight-sidecar:)\n",
                layer, H.prefix.c_str(), site);
        return RAD_E_INVAL;
    }
    s->shrink = rw(b, RAD_OP(b, "lora_shrink_w",
                             RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("K", K), RAD_INT("R", H.r),
                                        RAD_INT("S", 1), RAD_STR("dtype", g.dtype)),
                             RAD_WEIGHTS(s->a)),
                   { x, H.slot }, { H.t });
    s->expand = rw(b, RAD_OP(b, "lora_expand_w",
                             RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("N", N), RAD_INT("R", H.r),
                                        RAD_INT("S", 1), RAD_STR("dtype", g.dtype)),
                             RAD_WEIGHTS(s->b)),
                   { H.t, H.slot, H.scale, y }, { y });
    if (!s->shrink || !s->expand) {
        fprintf(stderr, "radiance: layer %d: no kernel serves LoRA site %s's lora_shrink_w / "
                        "lora_expand_w\n", layer, site);
        return RAD_E_UNSUPPORTED;
    }
    /* Optional: no row for it (another backend, another dtype) leaves the pair. */
    if (lora_fuse_on())
        s->fused = rw(b, RAD_OP(b, "lora_w",
                                RAD_PARAMS(RAD_RANGE("M", 1, rows < kLoraFuseRows ? rows : kLoraFuseRows),
                                           RAD_INT("K", K), RAD_INT("N", N), RAD_INT("R", H.r),
                                           RAD_INT("S", 1), RAD_STR("dtype", g.dtype)),
                                RAD_WEIGHTS(s->a, s->b)),
                      { x, H.slot, H.scale, y }, { y });
    return RAD_OK;
}

/* Site s over `rows` rows: x and y are the caller's views of them; slot rows from r0. A site never
 * declared (hook off, or this rank holds none of it) issues nothing. */
inline void lora_issue(RadCtx* c, const LoraHook& H, const LoraSite& s, RadOperand x, RadOperand y,
                       int64_t r0, int64_t rows) {
    if (!H.on || !s.shrink) return;
    const RadOperand slot = brow_slice(H.slot, r0, rows, 1);
    if (s.fused && rows <= kLoraFuseRows) {
        RAD_ISSUE_N(c, s.fused, rows, x, RAD_NONE, slot, RAD_W(s.a), RAD_W(s.b),
                    bcol(H.scale, 0, s.N, 1), y);
        return;
    }
    RAD_ISSUE_N(c, s.shrink, rows, x, RAD_NONE, slot, RAD_W(s.a), brows(H.t, rows));
    RAD_ISSUE_N(c, s.expand, rows, brows(H.t, rows), slot, RAD_W(s.b), bcol(H.scale, 0, s.N, 1), y);
}

}  /* namespace arch */
}  /* namespace rad */

#endif /* RAD_LORA_HOOK_H */
