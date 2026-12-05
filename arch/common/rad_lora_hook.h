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

/* RADIANCE_LORA_MULTI=1 (read once a process): sibling sites, the ones a block issues back to back
 * over the same x, also declare lora_w_multi, their lora_w in one launch with each site's bytes,
 * and issue it for steps of up to kLoraFuseRows rows. Unset, nothing changes. */
constexpr int kLoraMultiMax = 4;
inline bool lora_multi_on() {
    static const bool on = [] {
        const char* e = std::getenv("RADIANCE_LORA_MULTI");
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

/* lora_w_multi over n (2..kLoraMultiMax) sites that read x [rows, K]: site i's N, lora_a, lora_b
 * and the buffer it adds into at N[i], A[i], B[i], Y[i]. Optional (RADIANCE_LORA_MULTI): the null
 * handle when off or when no row serves it, and its sites are then issued apart. */
inline rad_op lora_multi_declare(RadBuilder* b, const char* dtype, int64_t rows, int64_t K, int64_t R,
                                 int n, const int64_t* N, const rad_weight* A, const rad_weight* B,
                                 rad_buf x, rad_buf slot, rad_buf scale, const rad_buf* Y) {
    static const char* const kN[kLoraMultiMax] = { "N0", "N1", "N2", "N3" };
    if (!lora_multi_on() || n < 2 || n > kLoraMultiMax) return RAD_NULL_HANDLE;
    RadParam p[6 + kLoraMultiMax];
    rad_weight w[2 * kLoraMultiMax];
    int np = 0;
    p[np++] = RAD_RANGE("M", 1, rows < kLoraFuseRows ? rows : kLoraFuseRows);
    p[np++] = RAD_INT("K", K);
    p[np++] = RAD_INT("R", R);
    p[np++] = RAD_INT("S", 1);
    p[np++] = RAD_INT("sites", n);
    for (int i = 0; i < n; ++i) {
        p[np++] = RAD_INT(kN[i], N[i]);
        w[2 * i] = A[i];
        w[2 * i + 1] = B[i];
    }
    p[np++] = RAD_STR("dtype", dtype);
    const rad_op h = rad_decl_op(b, "lora_w_multi", p, np, w, 2 * n);
    if (h == RAD_NULL_HANDLE) return h;
    rad_buf rs[3 + kLoraMultiMax], ws[kLoraMultiMax];
    int nr = 0, nw = 0;
    rs[nr++] = x;
    rs[nr++] = slot;
    rs[nr++] = scale;
    for (int i = 0; i < n; ++i) {                /* sites may add into one buffer's columns */
        bool seen = false;
        for (int j = 0; j < nw; ++j) seen = seen || ws[j] == Y[i];
        if (!seen) { rs[nr++] = Y[i]; ws[nw++] = Y[i]; }
    }
    rad_op_reads(b, h, rs, nr);
    rad_op_writes(b, h, ws, nw);
    return h;
}

/* One lora_w_multi issue over `rows` rows: site i's lora_a, lora_b, scale and y view at A[i],
 * B[i], SC[i], Y[i]; the absent sites' operands are none. */
inline void lora_multi_issue(RadCtx* c, rad_op op, int64_t rows, int n, RadOperand x, RadOperand slot,
                             const rad_weight* A, const rad_weight* B, const RadOperand* SC,
                             const RadOperand* Y) {
    RadOperand o[3 + 4 * kLoraMultiMax];
    int k = 0;
    o[k++] = x;
    o[k++] = RAD_NONE;
    o[k++] = slot;
    for (int i = 0; i < kLoraMultiMax; ++i) {
        o[k++] = i < n ? RAD_W(A[i]) : RAD_NONE;
        o[k++] = i < n ? RAD_W(B[i]) : RAD_NONE;
        o[k++] = i < n ? SC[i] : RAD_NONE;
        o[k++] = i < n ? Y[i] : RAD_NONE;
    }
    rad_issue(c, op, o, k, rows);
}

/* Sibling sites s (lora_declare'd, all reading x) as one lora_w_multi, y the buffers they add
 * into; the null handle when off or when this rank holds none of one of them. */
inline rad_op lora_declare_multi(RadBuilder* b, const Geom& g, const LoraHook& H,
                                 std::initializer_list<const LoraSite*> s, int64_t K, rad_buf x,
                                 std::initializer_list<rad_buf> y, int64_t rows) {
    if (!lora_multi_on() || !H.active() || s.size() != y.size() || s.size() < 2 ||
        s.size() > (size_t)kLoraMultiMax)
        return RAD_NULL_HANDLE;
    int64_t N[kLoraMultiMax];
    rad_weight A[kLoraMultiMax], B[kLoraMultiMax];
    rad_buf Y[kLoraMultiMax];
    int n = 0;
    auto yi = y.begin();
    for (const LoraSite* p : s) {
        if (!p->shrink) return RAD_NULL_HANDLE;
        N[n] = p->N; A[n] = p->a; B[n] = p->b; Y[n] = *yi++;
        ++n;
    }
    return lora_multi_declare(b, g.dtype, rows, K, H.r, n, N, A, B, x, H.slot, H.scale, Y);
}

/* The sites s over `rows` rows, the same ones and in the same order lora_declare_multi saw: one
 * lora_w_multi for steps of up to kLoraFuseRows rows, else each site's own lora_issue in order.
 * x and the y views as lora_issue's. */
inline void lora_issue_multi(RadCtx* c, const LoraHook& H, rad_op op,
                             std::initializer_list<const LoraSite*> s, RadOperand x,
                             std::initializer_list<RadOperand> y, int64_t r0, int64_t rows) {
    if (!H.on) return;
    auto yi = y.begin();
    if (op != RAD_NULL_HANDLE && rows <= kLoraFuseRows) {
        rad_weight A[kLoraMultiMax], B[kLoraMultiMax];
        RadOperand SC[kLoraMultiMax], Y[kLoraMultiMax];
        int n = 0;
        for (const LoraSite* p : s) {
            A[n] = p->a; B[n] = p->b; SC[n] = bcol(H.scale, 0, p->N, 1); Y[n] = *yi++;
            ++n;
        }
        lora_multi_issue(c, op, rows, n, x, brow_slice(H.slot, r0, rows, 1), A, B, SC, Y);
        return;
    }
    for (const LoraSite* p : s) lora_issue(c, H, *p, x, *yi++, r0, rows);
}

}  /* namespace arch */
}  /* namespace rad */

#endif /* RAD_LORA_HOOK_H */
