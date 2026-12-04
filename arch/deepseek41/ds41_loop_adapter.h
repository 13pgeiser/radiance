/* ds41_loop_adapter.h -- the looped-depth adapter's weights (docs/LOOPED-DEPTH.md §2, §3 "Adapter
 * weights"), declared by name and served from the adapter sidecar (tools/ds41_loop_adapter.py, then
 * rad-sidecar --add, loaded with `weight-sidecar:`). Each rank declares the slice of a LoRA factor
 * that matches its slice of the base weight the site sits on, so RAD_SHARD_ROW / RAD_SHARD_COL spans
 * do the TP cut:
 *
 *   blk.L.loop.<site>.lora_a   A^T [r, in]    in-sliced (SHARD_COL) where the base weight's K is split
 *   blk.L.loop.<site>.lora_b   B^T [out, r]   out-sliced (SHARD_ROW) where the base weight's N is split
 *   loop.entry.p1.{a,b}        A^T [E, 2 D], B^T [D, E]     replicated
 *   loop.entry.p1.{tanh_gs,gm} [hc, D] f32                  replicated
 *
 * for L in [lo, n_layer) (the core and the coda), sites wq_a, wkv (replicated), wq_b (B rows: the
 * rank's heads, as attn_q_b), wo_a.g<j> (the rank's output groups, as attn_output_a.g<j>), wo_b (A
 * columns: the rank's input columns, as attn_output_b), shexp_w1 / shexp_w3 (B rows: the rank's
 * shared-expert width, even or Model::sh_lo/sh_hi) and shexp_w2 (A columns: the same width, as
 * ffn_down_shexp). An attention-zero rank declares no attention site; a rank with no shared width no
 * shared-expert site. y += kLoopLoraScale * (x @ A) @ B: the scale is not folded into the file. */
#pragma once
#include <arch/rad_arch.h>

#include <cstdio>
#include <string>
#include <vector>

namespace deepseek41 {

/* LoRA and Entry factors: lora_shrink / lora_expand (and the Entry GEMM) read bf16. The adapter
 * ships fp32; tools/ds41_loop_adapter.py rounds once (nearest even). The gates stay f32. */
constexpr uint32_t kLoopDtype = RAD_BF16;
constexpr int64_t kLoopRank = 16, kLoopEntryRank = 128;
constexpr double kLoopLoraScale = 2.0;   /* loop.json lora_scale (alpha / r) */

enum LoopSite { kLoopWqA, kLoopWkv, kLoopWqB, kLoopWoB, kLoopShW1, kLoopShW2, kLoopShW3, kLoopSites };
inline const char* loop_site_name(int s) {
    static const char* const n[kLoopSites] = { "wq_a", "wkv", "wq_b", "wo_b", "shexp_w1", "shexp_w2", "shexp_w3" };
    return n[s];
}

struct LoopLora { rad_weight a = 0, b = 0; };   /* A^T, B^T at this rank's extents; 0 = not declared */
struct LoopLayerW {
    LoopLora site[kLoopSites];
    std::vector<LoopLora> wo_a;   /* [j]: this rank's output group j, the model's group ar * gr + j */
};
struct LoopWeights {
    std::vector<LoopLayerW> layer;   /* by layer index; declared for [lo, n_layer) only */
    rad_weight entry_a = 0, entry_b = 0, entry_tanh_gs = 0, entry_gm = 0;   /* pass 1's Entry */
};
/* What the declaration needs beyond Geom: the Model's attention and shared-expert split. */
struct LoopSplit {
    int64_t lo = 0;                     /* first core layer; core + coda = [lo, n_layer) */
    int64_t q_lora = 0, o_rank = 0, hc = 0;
    int ar = 0;                         /* attention rank (Model::ar), its gr output groups */
    int64_t gr = 0;
    bool zero = false;                  /* attention-zero rank */
    int64_t sh_lo = 0, sh_hi = 0;       /* Model::sh_lo / sh_hi; 0, 0 is the even split */
};

inline int loop_adapter_declare(RadBuilder* b, const Geom& g, const LoopSplit& s, LoopWeights* out) {
    RadEncoding probe{};
    if (!weight_enc(b, "loop.entry.p1.a", &probe)) {
        std::fprintf(stderr, "radiance: deepseek41: RADIANCE_DS41_LOOP_ADAPTER is set and no loop.entry.p1.a is "
                             "served: give the adapter sidecar as weight-sidecar: (docs/LOOPED-DEPTH.md §3)\n");
        return RAD_E_NOTFOUND;
    }
    /* A [d0, d1] weight read under its own name; with a span, this rank's [lo, hi) of rows or columns. */
    auto w = [&](const std::string& n, uint32_t dt, int64_t d0, int64_t d1, RadWeightGroup grp,
                 int shard = RAD_SHARD_NONE, int64_t lo = 0, int64_t hi = 0) -> rad_weight {
        const bool split = g.world > 1 && shard != RAD_SHARD_NONE;
        rad_weight h = 0;
        if (map_copy(b, n.c_str(), n.c_str()) == RAD_OK)
            h = decl_w(b, n.c_str(), dt, { d0, d1 }, RAD_ACCESS_PER_TOKEN, split ? shard : RAD_SHARD_NONE, grp);
        if (h && split && rad_weight_shard_span(b, h, lo, hi) != RAD_OK) h = 0;
        if (!h) std::fprintf(stderr, "radiance: deepseek41: loop adapter weight %s refused\n", n.c_str());
        return h;
    };
    const int64_t D = g.n_embd, r = kLoopRank, HD = g.n_head * g.head_dim, ok = s.gr * s.o_rank;
    const int64_t f_lo = s.sh_hi ? s.sh_lo : g.rank * g.n_ff, f_hi = f_lo + g.n_ff;
    out->layer.assign((size_t)g.n_layer, LoopLayerW{});
    for (int64_t l = s.lo; l < g.n_layer; ++l) {
        LoopLayerW& L = out->layer[(size_t)l];
        const RadWeightGroup grp = grp_layer((int)l);
        const std::string p = "blk." + std::to_string(l) + ".loop.";
        /* A^T [r, in] (columns [a_lo, a_hi) when a_hi), B^T [out, r] (rows [b_lo, b_hi) when b_hi). */
        auto lora = [&](LoopLora& x, const std::string& site, int64_t in, int64_t on, int64_t a_lo, int64_t a_hi,
                        int64_t b_lo, int64_t b_hi) {
            x.a = w(p + site + ".lora_a", kLoopDtype, r, in, grp, a_hi ? RAD_SHARD_COL : RAD_SHARD_NONE, a_lo, a_hi);
            x.b = w(p + site + ".lora_b", kLoopDtype, on, r, grp, b_hi ? RAD_SHARD_ROW : RAD_SHARD_NONE, b_lo, b_hi);
            return x.a && x.b;
        };
        if (!s.zero) {
            if (!lora(L.site[kLoopWqA], "wq_a", D, s.q_lora, 0, 0, 0, 0) ||
                !lora(L.site[kLoopWkv], "wkv", D, g.head_dim, 0, 0, 0, 0) ||
                !lora(L.site[kLoopWqB], "wq_b", s.q_lora, HD, 0, 0, s.ar * HD, (s.ar + 1) * HD) ||
                !lora(L.site[kLoopWoB], "wo_b", ok, D, s.ar * ok, (s.ar + 1) * ok, 0, 0))
                return RAD_E_INVAL;
            L.wo_a.resize((size_t)s.gr);
            for (int64_t j = 0; j < s.gr; ++j)
                if (!lora(L.wo_a[(size_t)j], "wo_a.g" + std::to_string(s.ar * s.gr + j), HD / s.gr, s.o_rank,
                          0, 0, 0, 0))
                    return RAD_E_INVAL;
        }
        if (g.n_ff > 0 &&
            (!lora(L.site[kLoopShW1], "shexp_w1", D, g.n_ff, 0, 0, f_lo, f_hi) ||
             !lora(L.site[kLoopShW3], "shexp_w3", D, g.n_ff, 0, 0, f_lo, f_hi) ||
             !lora(L.site[kLoopShW2], "shexp_w2", g.n_ff, D, f_lo, f_hi, 0, 0)))
            return RAD_E_INVAL;
    }
    const RadWeightGroup gm = grp_model();
    out->entry_a = w("loop.entry.p1.a", kLoopDtype, kLoopEntryRank, 2 * D, gm);
    out->entry_b = w("loop.entry.p1.b", kLoopDtype, D, kLoopEntryRank, gm);
    out->entry_tanh_gs = w("loop.entry.p1.tanh_gs", RAD_F32, s.hc, D, gm);
    out->entry_gm = w("loop.entry.p1.gm", RAD_F32, s.hc, D, gm);
    return out->entry_a && out->entry_b && out->entry_tanh_gs && out->entry_gm ? RAD_OK : RAD_E_INVAL;
}

}  // namespace deepseek41
