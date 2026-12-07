/* rad_loop_lora.h -- Ultra-fast native T=2 Surgical Loop v3 for qwen4exp_fp8 (Round 2):
 *   - Zero-LDS WMMA loop_v3_lora_b_add / b2_add / b3_add (eliminates all op_add & 30 sibling launches)
 *   - Single-launch fused rank-16 loop_v3_lora_ab_add for M <= 16 (eliminates 48 ssm_out/attn_o/sh_dn launches)
 *   - Fused 2-way/3-way sibling lora_a (loop_v3_lora_a2 / a3, eliminates 54 launches & X HBM reads)
 *   - Fused loop_v3_entry_a_sum (3 ops -> 1, eliminates b_mid128_b) & loop_v3_mixer_apply (3 ops -> 1)
 *   - 100% r4dchain hardware AQL chaining with r4d_chain_wait_vec() on all pure-vector Loop kernels
 */
#ifndef RAD_LOOP_LORA_H
#define RAD_LOOP_LORA_H

#include "rad_arch.h"

#include <array>
#include <cstring>
#include <cstdlib>
#include <algorithm>
#include <vector>

namespace rad {
namespace arch {

struct LoopLoraBranch {
    rad_weight w_a = 0, w_b = 0;
    rad_op     op_a = 0, op_b_add = 0, op_ab_add = 0;
    rad_buf    b_mid = 0;
    int64_t    r = 0, n = 0, k = 0;

    bool active() const { return w_b != 0; }

    int declare(RadBuilder* b, Names& nm, const Geom& g, const char* base,
                int64_t N, int64_t K, int64_t R, int64_t max_rows,
                int shard_a, int shard_b, RadWeightGroup grp,
                rad_buf x_buf, rad_buf y_buf, rad_buf mid_buf,
                bool need_standalone_a = true, bool need_standalone_b = true,
                std::initializer_list<int64_t> row_parts_b = {}) {
        r = R; n = N; k = K;
        b_mid = mid_buf;
        const int64_t Mmax = max_rows > 0 ? max_rows : g.max_tok;
        const char* na = nm.f("%s.lora_a", base);
        const char* nb = nm.f("%s.lora_b", base);
        RAD_ARCH_TRY(map_copy(b, na, na));
        RAD_ARCH_TRY(map_copy(b, nb, nb));
        w_a = decl_w(b, na, RAD_BF16, {R, K}, RAD_ACCESS_PER_TOKEN, shard_a, grp);
        w_b = decl_w(b, nb, RAD_BF16, {N, R}, RAD_ACCESS_PER_TOKEN, shard_b, grp, 0, row_parts_b);
        if (!w_a || !w_b) return RAD_E_INVAL;

        if (need_standalone_a) {
            op_a = rw(b, RAD_OP(b, "gemm_nt",
                                RAD_PARAMS(RAD_RANGE("M", 1, Mmax), RAD_INT("N", R),
                                           RAD_INT("K", K), RAD_STR("dtype", g.dtype)),
                                RAD_WEIGHTS(w_a)),
                      {x_buf}, {b_mid});
            if (!op_a) return RAD_E_INVAL;
        }
        if (need_standalone_b) {
            op_b_add = rw(b, RAD_OP(b, "loop_v3_lora_b_add",
                                    RAD_PARAMS(RAD_RANGE("M", 1, Mmax), RAD_INT("N", N),
                                               RAD_INT("K", R), RAD_STR("dtype", g.dtype)),
                                    RAD_WEIGHTS(w_b)),
                          {b_mid, y_buf}, {y_buf});
            if (!op_b_add) return RAD_E_INVAL;
        }
        if (need_standalone_a && need_standalone_b && R == 16 && K >= 64 && (K % 64) == 0) {
            const int64_t Mf = Mmax < 16 ? Mmax : 16;
            op_ab_add = rw(b, RAD_OP(b, "loop_v3_lora_ab_add",
                                     RAD_PARAMS(RAD_RANGE("M", 1, Mf), RAD_INT("N", N),
                                                RAD_INT("K", K), RAD_STR("dtype", g.dtype)),
                                     RAD_WEIGHTS(w_a, w_b)),
                           {x_buf, y_buf}, {y_buf});
            if (!op_ab_add) return RAD_E_INVAL;
        }
        return RAD_OK;
    }

    void step_b_add(RadCtx* c, rad_buf y, int64_t T,
                    int64_t r0 = 0, int64_t rows = 0) const {
        if (!op_b_add) return;
        const int64_t m = rows > 0 ? rows : T;
        if (m <= 0) return;
        RAD_ISSUE_N(c, op_b_add, m,
                    brows(b_mid, m), RAD_W(w_b),
                    brow_slice(y, r0, m, n), brow_slice(y, r0, m, n));
    }

    void step(RadCtx* c, rad_buf x, rad_buf y, int64_t T,
              int64_t r0 = 0, int64_t rows = 0) const {
        const int64_t m = rows > 0 ? rows : T;
        if (m <= 0) return;
        if (op_ab_add && m <= 16) {
            RAD_ISSUE_N(c, op_ab_add, m,
                        brow_slice(x, r0, m, k), RAD_W(w_a), RAD_W(w_b),
                        brow_slice(y, r0, m, n), brow_slice(y, r0, m, n));
            return;
        }
        if (!op_a || !op_b_add) return;
        RAD_ISSUE_N(c, op_a, m, brow_slice(x, r0, m, k), RAD_W(w_a), brows(b_mid, m));
        RAD_ISSUE_N(c, op_b_add, m,
                    brows(b_mid, m), RAD_W(w_b),
                    brow_slice(y, r0, m, n), brow_slice(y, r0, m, n));
    }
};

struct GdnLoopLora {
    LoopLoraBranch ssm_inz{};
    LoopLoraBranch ssm_ab{};
    LoopLoraBranch ssm_out{};
    rad_op         op_a_in = 0;
    rad_op         op_b_in = 0;

    void step_a_in(RadCtx* c, rad_buf x, int64_t T, int64_t r0 = 0, int64_t rows = 0) const {
        if (!op_a_in) return;
        const int64_t m = rows > 0 ? rows : T;
        if (m <= 0) return;
        RAD_ISSUE_N(c, op_a_in, m,
                    brow_slice(x, r0, m, ssm_inz.k),
                    RAD_W(ssm_inz.w_a), RAD_W(ssm_ab.w_a),
                    brows(ssm_inz.b_mid, m), brows(ssm_ab.b_mid, m));
    }

    void step_b_in(RadCtx* c, rad_buf y_in, rad_buf y_ab, int64_t T,
                   int64_t r0 = 0, int64_t rows = 0) const {
        if (!op_b_in) return;
        const int64_t m = rows > 0 ? rows : T;
        if (m <= 0) return;
        RAD_ISSUE_N(c, op_b_in, m,
                    brows(ssm_inz.b_mid, m), RAD_W(ssm_inz.w_b), brow_slice(y_in, r0, m, ssm_inz.n),
                    brows(ssm_ab.b_mid, m),  RAD_W(ssm_ab.w_b),  brow_slice(y_ab, r0, m, ssm_ab.n),
                    brow_slice(y_in, r0, m, ssm_inz.n), brow_slice(y_ab, r0, m, ssm_ab.n));
    }
};

struct AttnLoopLora {
    LoopLoraBranch qg{};
    LoopLoraBranch k{};
    LoopLoraBranch v{};
    LoopLoraBranch o{};
    rad_op         op_a_qkv = 0;
    rad_op         op_b_qkv = 0;

    void step_a_qkv(RadCtx* c, rad_buf x, int64_t T, int64_t r0 = 0, int64_t rows = 0) const {
        if (!op_a_qkv) return;
        const int64_t m = rows > 0 ? rows : T;
        if (m <= 0) return;
        RAD_ISSUE_N(c, op_a_qkv, m,
                    brow_slice(x, r0, m, qg.k),
                    RAD_W(qg.w_a), RAD_W(k.w_a), RAD_W(v.w_a),
                    brows(qg.b_mid, m), brows(k.b_mid, m), brows(v.b_mid, m));
    }

    void step_b_qkv(RadCtx* c, rad_buf y_qg, rad_buf y_k, rad_buf y_v, int64_t T,
                    int64_t r0 = 0, int64_t rows = 0) const {
        if (!op_b_qkv) return;
        const int64_t m = rows > 0 ? rows : T;
        if (m <= 0) return;
        RAD_ISSUE_N(c, op_b_qkv, m,
                    brows(qg.b_mid, m), RAD_W(qg.w_b), brow_slice(y_qg, r0, m, qg.n),
                    brows(k.b_mid, m),  RAD_W(k.w_b),  brow_slice(y_k,  r0, m, k.n),
                    brows(v.b_mid, m),  RAD_W(v.w_b),  brow_slice(y_v,  r0, m, v.n),
                    brow_slice(y_qg, r0, m, qg.n), brow_slice(y_k, r0, m, k.n), brow_slice(y_v, r0, m, v.n));
    }
};

struct MoeLoopLora {
    LoopLoraBranch router{};
    LoopLoraBranch sh_gu{};
    LoopLoraBranch sh_dn{};
    rad_op         op_a_rs = 0;
    /* Round 3: fused router GEMM + router LoRA B-add + shared gate + top-k + scatter (M <= 64). */
    rad_op         op_router_fused = 0;
    int64_t        router_fused_rows = 0;
    bool           router_fused_gate = false;

    void step_a_rs(RadCtx* c, rad_buf x, int64_t T, int64_t r0 = 0, int64_t rows = 0) const {
        if (!op_a_rs) {
            if (router.op_a) {
                const int64_t m = rows > 0 ? rows : T;
                RAD_ISSUE_N(c, router.op_a, m, brow_slice(x, r0, m, router.k), RAD_W(router.w_a), brows(router.b_mid, m));
            }
            return;
        }
        const int64_t m = rows > 0 ? rows : T;
        if (m <= 0) return;
        RAD_ISSUE_N(c, op_a_rs, m,
                    brow_slice(x, r0, m, router.k),
                    RAD_W(router.w_a), RAD_W(sh_gu.w_a),
                    brows(router.b_mid, m), brows(sh_gu.b_mid, m));
    }
};

struct LayerLoopLora {
    bool         full = false;
    GdnLoopLora  gdn{};
    AttnLoopLora attn{};
    MoeLoopLora  moe{};
};

struct Qwen4LoopV3 {
    enum MixerMode { kMixerTaps, kMixerMPrev };
    struct Config {
        int core_start = 12, core_end = 28, coda_count = 8;
        int64_t entry_rank = 128, mixer_rank = 128, lora_rank = 16, coda_lora_rank = 16;
        MixerMode mixer_mode = kMixerTaps;
        int rms_match_ns = 1;
        std::vector<int> mixer_layers;
    } cfg;
    static int init_from_meta(const RadModelMeta* meta, Config* out) {
        Config c;
        c.core_start = (int)rad_meta_geti(meta, "loop.core_start", 12);
        c.core_end = (int)rad_meta_geti(meta, "loop.core_end", 28);
        c.coda_count = (int)rad_meta_geti(meta, "loop.coda_layers", 8);
        c.entry_rank = rad_meta_geti(meta, "loop.entry_rank", 128);
        c.mixer_rank = rad_meta_geti(meta, "loop.mixer_rank", 128);
        c.lora_rank = rad_meta_geti(meta, "loop.lora_rank", 16);
        c.coda_lora_rank = rad_meta_geti(meta, "loop.coda_lora_rank", c.lora_rank);
        const char* mode = rad_meta_gets(meta, "loop.mixer_mode", "");
        c.mixer_mode = mode && !std::strcmp(mode, "mprev") ? kMixerMPrev : kMixerTaps;
        c.rms_match_ns = (int)rad_meta_geti(meta, "loop.rms_match_ns", c.mixer_mode == kMixerMPrev ? 0 : 1);
        const char* layers = rad_meta_gets(meta, "loop.mixer_layers", "");
        if (layers && *layers) {
            while (*layers) {
                char* end = nullptr;
                long v = std::strtol(layers, &end, 10);
                if (end == layers || (*end && *end != ',')) return RAD_E_INVAL;
                c.mixer_layers.push_back((int)v);
                if (!*end) break;
                layers = end + 1;
                if (!*layers) return RAD_E_INVAL;
            }
        } else if (c.mixer_mode == kMixerMPrev) {
            for (int i = c.core_start; i < c.core_end; ++i) c.mixer_layers.push_back(i);
        } else c.mixer_layers = {15, 19, 23, 27};
        if (c.core_start < 0 || c.core_end <= c.core_start || c.coda_count < 0 ||
            c.entry_rank <= 0 || c.mixer_rank <= 0 || c.lora_rank <= 0 || c.coda_lora_rank <= 0)
            return RAD_E_INVAL;
        *out = std::move(c);
        return RAD_OK;
    }
    struct AttnLoopShard { bool attn_zero = false; int64_t qg_lo = 0, qg_hi = 0, kv_lo = 0, kv_hi = 0, o_lo = 0, o_hi = 0; };
    struct GdnLoopShard { bool uneven = false; int64_t kl = 0, vl = 0, ka = 0, va = 0, v_first = 0, n_head_v_all = 0; };
    struct MoeLoopShard { int64_t n_ff_shared = 0, shared_lo = 0, shared_hi = 0, n_ff_shared_all = 0; };

    bool    on = false;
    int64_t hc = 4;
    int64_t d  = 2048;
    int64_t hn = 8192;

    /* Compact concurrent buffers: ZERO b_out_*, ZERO b_tmp, ZERO b_mid128_b! */
    rad_buf b_anchor = 0;
    std::vector<rad_buf> b_tap;
    rad_buf b_mprev = 0;
    rad_buf b_na = 0, b_ns = 0;
    rad_buf b_mid128 = 0, b_mid128_b = 0;
    rad_buf b_mid16 = 0, b_mid16_b = 0, b_mid16_c = 0;
    rad_buf b_mid32 = 0, b_mid32_b = 0;

    /* Plane copies for anchor + 4 pre-layer taps */
    rad_op op_save_anchor = 0;
    std::vector<rad_op> op_save_tap;
    rad_op op_save_mprev = 0;

    /* FourStreamWorkspaceEntry: decode (T<=64) uses single-launch op_entry_a_sum;
     * prefill (T>64) uses LDS-tiled gemm_nt (op_entry_as + op_entry_aa + op_entry_add). */
    static constexpr int64_t kEntryFusedMaxM = 64;
    rad_weight w_entry_norm_a = 0, w_entry_norm_s = 0, w_entry_tanh_gs = 0;
    rad_weight w_entry_a_s = 0, w_entry_a_a = 0, w_entry_b_eff = 0;
    rad_op     op_entry_prep = 0;
    rad_op     op_entry_a_sum = 0;
    rad_op     op_entry_as = 0, op_entry_aa = 0, op_entry_add = 0;
    rad_op     op_entry_apply = 0;

    /* 4x GroupedCrossPassMixer */
    struct Mixer {
        int        lid = 0;
        rad_weight w_norm = 0, w_one_plus_dk = 0, w_mix_a = 0, w_mix_b_eff = 0;
        rad_op     op_norm = 0, op_a = 0, op_apply = 0;
    };
    std::vector<Mixer> mixers;
    std::vector<int> layer_to_mixer;

    std::vector<LayerLoopLora> pass1, coda;
    int mixer_index(int lid) const {
        return lid >= 0 && (size_t)lid < layer_to_mixer.size() ? layer_to_mixer[lid] : -1;
    }

    static int decl_conc_buf(RadBuilder* b, const char* name, uint32_t dt,
                             std::initializer_list<int64_t> shape, rad_buf* out) {
        *out = decl_b(b, name, dt, shape);
        if (!*out) return RAD_E_INVAL;
        return rad_buf_concurrent(b, *out);
    }

    int declare(RadBuilder* b, Names& nm, const Geom& g, int64_t hc_count,
                int64_t k_dim, int64_t v_dim, int64_t n_head_v,
                int64_t q_dim, int64_t kv_dim,
                int64_t n_expert_all, int64_t n_ff_shared, int64_t moe_rows,
                int64_t interval, const AttnLoopShard& attn, const GdnLoopShard& gdn, const MoeLoopShard& moe,
                rad_buf b_h, rad_buf b_x,
                rad_buf b_in_x, rad_buf b_ab, rad_buf b_go_x,
                rad_buf b_qg, rad_buf b_k, rad_buf b_v, rad_buf b_attn_x,
                rad_buf b_rlogits, rad_buf b_sgu, rad_buf b_sff_x, rad_buf b_sout) {
        if (cfg.core_end > g.n_layer) return RAD_E_INVAL;
        mixers.resize(cfg.mixer_layers.size());
        layer_to_mixer.assign((size_t)g.n_layer, -1);
        for (size_t i = 0; i < mixers.size(); ++i) {
            int lid = cfg.mixer_layers[i];
            if (lid < cfg.core_start || lid >= cfg.core_end || layer_to_mixer[lid] >= 0) return RAD_E_INVAL;
            layer_to_mixer[lid] = (int)i;
        }
        pass1.resize(cfg.core_end - cfg.core_start);
        coda.resize(std::min<int64_t>(cfg.coda_count, g.n_layer - cfg.core_end));
        b_tap.resize(cfg.mixer_mode == kMixerTaps ? mixers.size() : 0);
        op_save_tap.resize(b_tap.size());
        on = true;
        hc = hc_count;
        d  = g.n_embd;
        hn = hc * d;
        const int64_t T = g.max_tok;
        const int64_t conv_dim = 2 * k_dim + v_dim;
        const int64_t inz_w = conv_dim + v_dim;
        const int64_t ab_w  = 2 * n_head_v;
        const int64_t qg_w  = 2 * q_dim;
        const int64_t sgu_w = 2 * n_ff_shared;
        const int64_t M_moe = moe_rows > 0 ? moe_rows : T;

        /* 1. Compact Buffers */
        RAD_ARCH_TRY(decl_conc_buf(b, nm.f("loop_anchor"),   g.act_dtype, {T, hn}, &b_anchor));
        for (size_t k = 0; k < b_tap.size(); ++k)
            RAD_ARCH_TRY(decl_conc_buf(b, nm.f("loop_tap_%zu", k), g.act_dtype, {T, hn}, &b_tap[k]));
        if (cfg.mixer_mode == kMixerMPrev) RAD_ARCH_TRY(decl_conc_buf(b, nm.f("loop_mprev"), g.act_dtype, {T, hn}, &b_mprev));
        const int64_t max_rank = std::max(cfg.lora_rank, cfg.coda_lora_rank);
        RAD_ARCH_TRY(decl_conc_buf(b, nm.f("loop_na"),       g.act_dtype, {T, hn}, &b_na));
        RAD_ARCH_TRY(decl_conc_buf(b, nm.f("loop_ns"),       g.act_dtype, {T, hn}, &b_ns));
        RAD_ARCH_TRY(decl_conc_buf(b, nm.f("loop_mid128"),   g.act_dtype, {T, std::max(cfg.entry_rank, cfg.mixer_rank)}, &b_mid128));
        RAD_ARCH_TRY(decl_conc_buf(b, nm.f("loop_mid128_b"), g.act_dtype, {T, std::max(cfg.entry_rank, cfg.mixer_rank)}, &b_mid128_b));
        RAD_ARCH_TRY(decl_conc_buf(b, nm.f("loop_mid16"),    g.act_dtype, {T, max_rank}, &b_mid16));
        RAD_ARCH_TRY(decl_conc_buf(b, nm.f("loop_mid16_b"),  g.act_dtype, {T, max_rank}, &b_mid16_b));
        RAD_ARCH_TRY(decl_conc_buf(b, nm.f("loop_mid16_c"),  g.act_dtype, {T, max_rank}, &b_mid16_c));
        RAD_ARCH_TRY(decl_conc_buf(b, nm.f("loop_mid32"),    g.act_dtype, {T, 2 * max_rank}, &b_mid32));
        RAD_ARCH_TRY(decl_conc_buf(b, nm.f("loop_mid32_b"),  g.act_dtype, {T, 2 * max_rank}, &b_mid32_b));

        /* 2. Anchor + Tap copies */
        op_save_anchor = rw(b, RAD_OP(b, "plane_copy",
                                      RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", hn),
                                                 RAD_STR("dtype", g.dtype)),
                                      RAD_NOWEIGHTS),
                            {b_h, b_h}, {b_anchor});
        if (!op_save_anchor) return RAD_E_INVAL;
        for (size_t k = 0; k < b_tap.size(); ++k) {
            op_save_tap[k] = rw(b, RAD_OP(b, "plane_copy",
                                          RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", hn),
                                                     RAD_STR("dtype", g.dtype)),
                                          RAD_NOWEIGHTS),
                                {b_h, b_h}, {b_tap[k]});
            if (!op_save_tap[k]) return RAD_E_INVAL;
        }

        if (b_mprev) {
            op_save_mprev = rw(b, RAD_OP(b, "plane_copy", RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", hn), RAD_STR("dtype", g.dtype)), RAD_NOWEIGHTS), {b_h, b_h}, {b_mprev});
            if (!op_save_mprev) return RAD_E_INVAL;
        }

        /* 3. FourStreamWorkspaceEntry (3 ops total!) */
        const RadWeightGroup grp_e = grp_layer(cfg.core_start);
        auto decl_e = [&](const char* name, uint32_t dt, std::initializer_list<int64_t> sh, rad_weight* out) -> int {
            const char* wn = nm.f("%s.weight", name);
            RAD_ARCH_TRY(map_copy(b, wn, wn));
            *out = decl_w(b, wn, dt, sh, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_e);
            return *out ? RAD_OK : RAD_E_INVAL;
        };
        RAD_ARCH_TRY(decl_e("loop.entry.norm_a",   RAD_F32,  {hn}, &w_entry_norm_a));
        RAD_ARCH_TRY(decl_e("loop.entry.norm_s",   RAD_F32,  {hn}, &w_entry_norm_s));
        RAD_ARCH_TRY(decl_e("loop.entry.tanh_gs",  RAD_F32,  {hn}, &w_entry_tanh_gs));
        RAD_ARCH_TRY(decl_e("loop.entry.a_s",      RAD_BF16, {cfg.entry_rank, hn}, &w_entry_a_s));
        RAD_ARCH_TRY(decl_e("loop.entry.a_a",      RAD_BF16, {cfg.entry_rank, hn}, &w_entry_a_a));
        RAD_ARCH_TRY(decl_e("loop.entry.b_eff",    RAD_BF16, {hn, cfg.entry_rank}, &w_entry_b_eff));

        op_entry_prep = rw(b, RAD_OP(b, "loop_v3_entry_prep",
                                     RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("hc", hc),
                                                RAD_INT("d", d), RAD_F64("eps", 1e-6),
                                                RAD_INT("rms_match_ns", cfg.rms_match_ns), RAD_STR("dtype", g.dtype)),
                                     RAD_WEIGHTS(w_entry_norm_a, w_entry_norm_s, w_entry_tanh_gs)),
                           {b_anchor, b_h}, {b_na, b_ns, b_h});
        const int64_t ef_max = T < kEntryFusedMaxM ? T : kEntryFusedMaxM;
        if (hn % 16 == 0) op_entry_a_sum = rw(b, RAD_OP(b, "loop_v3_entry_a_sum",
                                      RAD_PARAMS(RAD_RANGE("M", 1, ef_max), RAD_INT("N", cfg.entry_rank),
                                                 RAD_INT("K", hn), RAD_STR("dtype", g.dtype)),
                                      RAD_WEIGHTS(w_entry_a_s, w_entry_a_a)),
                            {b_ns, b_na}, {b_mid128});
        op_entry_as = rw(b, RAD_OP(b, "gemm_nt",
                                   RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("N", cfg.entry_rank),
                                              RAD_INT("K", hn), RAD_STR("dtype", g.dtype)),
                                   RAD_WEIGHTS(w_entry_a_s)),
                         {b_ns}, {b_mid128});
        op_entry_aa = rw(b, RAD_OP(b, "gemm_nt",
                                   RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("N", cfg.entry_rank),
                                              RAD_INT("K", hn), RAD_STR("dtype", g.dtype)),
                                   RAD_WEIGHTS(w_entry_a_a)),
                         {b_na}, {b_mid128_b});
        op_entry_add = rw(b, RAD_OP(b, "add",
                                    RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", cfg.entry_rank),
                                               RAD_STR("dtype", g.dtype)),
                                    RAD_NOWEIGHTS),
                          {b_mid128, b_mid128_b}, {b_mid128});
        op_entry_apply = rw(b, RAD_OP(b, "loop_v3_lora_b_add",
                                      RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("N", hn),
                                                 RAD_INT("K", cfg.entry_rank), RAD_STR("dtype", g.dtype)),
                                      RAD_WEIGHTS(w_entry_b_eff)),
                            {b_mid128, b_h}, {b_h});
        if (!op_entry_prep || !op_entry_as || !op_entry_aa || !op_entry_add || !op_entry_apply)
            return RAD_E_INVAL;

        /* 4. 4x GroupedCrossPassMixer */
        for (size_t k = 0; k < mixers.size(); ++k) {
            Mixer& mx = mixers[k];
            mx.lid = cfg.mixer_layers[k];
            const RadWeightGroup grpm = grp_layer(mx.lid);
            auto decl_m = [&](const char* suf, uint32_t dt, std::initializer_list<int64_t> sh, rad_weight* out) -> int {
                const char* nm_s = nm.f("loop.mixer.%d.%s.weight", mx.lid, suf);
                RAD_ARCH_TRY(map_copy(b, nm_s, nm_s));
                *out = decl_w(b, nm_s, dt, sh, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grpm);
                return *out ? RAD_OK : RAD_E_INVAL;
            };
            RAD_ARCH_TRY(decl_m("norm",        RAD_F32,  {hn}, &mx.w_norm));
            RAD_ARCH_TRY(decl_m("one_plus_dk", RAD_F32,  {hn}, &mx.w_one_plus_dk));
            RAD_ARCH_TRY(decl_m("mix_a",       RAD_BF16, {cfg.mixer_rank, hn}, &mx.w_mix_a));
            RAD_ARCH_TRY(decl_m("mix_b_eff",   RAD_BF16, {hn, cfg.mixer_rank}, &mx.w_mix_b_eff));

            mx.op_norm = rw(b, RAD_OP(b, "loop_v3_grouped_rmsnorm",
                                      RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("hc", hc),
                                                 RAD_INT("d", d), RAD_F64("eps", 1e-6),
                                                 RAD_STR("dtype", g.dtype)),
                                      RAD_WEIGHTS(mx.w_norm)),
                            {cfg.mixer_mode == kMixerMPrev ? b_mprev : b_tap[k]}, {b_na});
            mx.op_a = rw(b, RAD_OP(b, "gemm_nt",
                                   RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("N", cfg.mixer_rank),
                                              RAD_INT("K", hn), RAD_STR("dtype", g.dtype)),
                                   RAD_WEIGHTS(mx.w_mix_a)),
                         {b_na}, {b_mid128});
            mx.op_apply = rw(b, RAD_OP(b, "loop_v3_mixer_apply",
                                       RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("N", hn),
                                                  RAD_INT("K", cfg.mixer_rank), RAD_STR("dtype", g.dtype)),
                                       RAD_WEIGHTS(mx.w_mix_b_eff, mx.w_one_plus_dk)),
                             {b_mid128, b_h}, {b_h});
            if (!mx.op_norm || !mx.op_a || !mx.op_apply) return RAD_E_INVAL;
        }

        /* 5. Core Pass 1 (12..27) + Coda (28..35) LoRA branches with fused a2/a3, b2/b3, ab_add */
        auto decl_layer_loras = [&](int lid, const char* stage, LayerLoopLora& dst) -> int {
            const bool full = ((lid + 1) % interval == 0);
            const int64_t r = std::strcmp(stage, "pass1") == 0 ? cfg.lora_rank : cfg.coda_lora_rank;
            dst.full = full;
            const RadWeightGroup grp = grp_layer(lid);
            if (full && !attn.attn_zero) {
                RAD_ARCH_TRY(dst.attn.qg.declare(
                    b, nm, g, nm.f("loop.%s.%d.attn_qg", stage, lid), qg_w, d, r, T,
                    RAD_SHARD_NONE, RAD_SHARD_ROW, grp, b_x, b_qg, b_mid16, false, false));
                RAD_ARCH_TRY(dst.attn.k.declare(
                    b, nm, g, nm.f("loop.%s.%d.attn_k", stage, lid), kv_dim, d, r, T,
                    RAD_SHARD_NONE, RAD_SHARD_ROW, grp, b_x, b_k, b_mid16_b, false, false));
                RAD_ARCH_TRY(dst.attn.v.declare(
                    b, nm, g, nm.f("loop.%s.%d.attn_v", stage, lid), kv_dim, d, r, T,
                    RAD_SHARD_NONE, RAD_SHARD_ROW, grp, b_x, b_v, b_mid16_c, false, false));
                if (attn.qg_hi > attn.qg_lo) RAD_ARCH_TRY(rad_weight_shard_span(b, dst.attn.qg.w_b, attn.qg_lo, attn.qg_hi));
                if (attn.kv_hi > attn.kv_lo) {
                    RAD_ARCH_TRY(rad_weight_shard_span(b, dst.attn.k.w_b, attn.kv_lo, attn.kv_hi));
                    RAD_ARCH_TRY(rad_weight_shard_span(b, dst.attn.v.w_b, attn.kv_lo, attn.kv_hi));
                }
                dst.attn.op_a_qkv = rw(b, RAD_OP(b, "loop_v3_lora_a3",
                                                 RAD_PARAMS(RAD_RANGE("M", 1, T),
                                                            RAD_INT("N0", r), RAD_INT("N1", r), RAD_INT("N2", r),
                                                            RAD_INT("K", d), RAD_STR("dtype", g.dtype)),
                                                 RAD_WEIGHTS(dst.attn.qg.w_a, dst.attn.k.w_a, dst.attn.v.w_a)),
                                       {b_x}, {b_mid16, b_mid16_b, b_mid16_c});
                dst.attn.op_b_qkv = rw(b, RAD_OP(b, "loop_v3_lora_b3_add",
                                                 RAD_PARAMS(RAD_RANGE("M", 1, T),
                                                            RAD_INT("N0", qg_w), RAD_INT("N1", kv_dim), RAD_INT("N2", kv_dim),
                                                            RAD_INT("K", r), RAD_STR("dtype", g.dtype)),
                                                 RAD_WEIGHTS(dst.attn.qg.w_b, dst.attn.k.w_b, dst.attn.v.w_b)),
                                       {b_mid16, b_mid16_b, b_mid16_c, b_qg, b_k, b_v},
                                       {b_qg, b_k, b_v});
                if (!dst.attn.op_a_qkv || !dst.attn.op_b_qkv) return RAD_E_INVAL;
                RAD_ARCH_TRY(dst.attn.o.declare(
                    b, nm, g, nm.f("loop.%s.%d.attn_o", stage, lid), d, q_dim, r, T,
                    RAD_SHARD_COL, RAD_SHARD_NONE, grp, b_attn_x, b_x, b_mid16, true, true));
                if (attn.o_hi > attn.o_lo) RAD_ARCH_TRY(rad_weight_shard_span(b, dst.attn.o.w_a, attn.o_lo, attn.o_hi));
            } else if (!full) {
                RAD_ARCH_TRY(dst.gdn.ssm_inz.declare(
                    b, nm, g, nm.f("loop.%s.%d.ssm_inz", stage, lid), inz_w, d, 2 * r, T,
                    RAD_SHARD_NONE, RAD_SHARD_ROW, grp, b_x, b_in_x, b_mid32, false, false,
                    {k_dim, k_dim, v_dim, v_dim}));
                RAD_ARCH_TRY(dst.gdn.ssm_ab.declare(
                    b, nm, g, nm.f("loop.%s.%d.ssm_ab", stage, lid), ab_w, d, 2 * r, T,
                    RAD_SHARD_NONE, RAD_SHARD_ROW, grp, b_x, b_ab, b_mid32_b, false, false,
                    {n_head_v, n_head_v}));
                if (gdn.uneven) {
                    const int64_t lo[] = {gdn.kl, gdn.kl, gdn.vl, gdn.vl};
                    const int64_t hi[] = {gdn.kl+k_dim, gdn.kl+k_dim, gdn.vl+v_dim, gdn.vl+v_dim};
                    const int64_t all[] = {gdn.ka, gdn.ka, gdn.va, gdn.va};
                    RAD_ARCH_TRY(rad_weight_shard_span_parts(b, dst.gdn.ssm_inz.w_b, lo, hi, all, 4));
                    const int64_t alo[] = {gdn.v_first, gdn.v_first};
                    const int64_t ahi[] = {gdn.v_first+n_head_v, gdn.v_first+n_head_v};
                    const int64_t aall[] = {gdn.n_head_v_all, gdn.n_head_v_all};
                    RAD_ARCH_TRY(rad_weight_shard_span_parts(b, dst.gdn.ssm_ab.w_b, alo, ahi, aall, 2));
                }
                dst.gdn.op_a_in = rw(b, RAD_OP(b, "loop_v3_lora_a2",
                                               RAD_PARAMS(RAD_RANGE("M", 1, T),
                                                          RAD_INT("N0", 2 * r), RAD_INT("N1", 2 * r),
                                                          RAD_INT("K", d), RAD_STR("dtype", g.dtype)),
                                               RAD_WEIGHTS(dst.gdn.ssm_inz.w_a, dst.gdn.ssm_ab.w_a)),
                                     {b_x}, {b_mid32, b_mid32_b});
                dst.gdn.op_b_in = rw(b, RAD_OP(b, "loop_v3_lora_b2_add",
                                               RAD_PARAMS(RAD_RANGE("M", 1, T),
                                                          RAD_INT("N0", inz_w), RAD_INT("N1", ab_w),
                                                          RAD_INT("K", 2 * r), RAD_STR("dtype", g.dtype)),
                                               RAD_WEIGHTS(dst.gdn.ssm_inz.w_b, dst.gdn.ssm_ab.w_b)),
                                     {b_mid32, b_mid32_b, b_in_x, b_ab}, {b_in_x, b_ab});
                if (!dst.gdn.op_a_in || !dst.gdn.op_b_in) return RAD_E_INVAL;
                RAD_ARCH_TRY(dst.gdn.ssm_out.declare(
                    b, nm, g, nm.f("loop.%s.%d.ssm_out", stage, lid), d, v_dim, r, T,
                    RAD_SHARD_COL, RAD_SHARD_NONE, grp, b_go_x, b_x, b_mid16, true, true));
                if (gdn.uneven) RAD_ARCH_TRY(rad_weight_shard_span(b, dst.gdn.ssm_out.w_a, gdn.vl, gdn.vl + v_dim));
            }
            RAD_ARCH_TRY(dst.moe.router.declare(
                b, nm, g, nm.f("loop.%s.%d.router", stage, lid), n_expert_all, d, r, M_moe,
                RAD_SHARD_NONE, RAD_SHARD_NONE, grp, b_x, b_rlogits, b_mid16, moe.n_ff_shared == 0, true));
            if (moe.n_ff_shared > 0) {
            RAD_ARCH_TRY(dst.moe.sh_gu.declare(
                b, nm, g, nm.f("loop.%s.%d.sh_gu", stage, lid), sgu_w, d, 2 * r, M_moe,
                RAD_SHARD_NONE, RAD_SHARD_ROW, grp, b_x, b_sgu, b_mid32, false, true,
                {n_ff_shared, n_ff_shared}));
            dst.moe.op_a_rs = rw(b, RAD_OP(b, "loop_v3_lora_a2",
                                           RAD_PARAMS(RAD_RANGE("M", 1, M_moe),
                                                      RAD_INT("N0", r), RAD_INT("N1", 2 * r),
                                                      RAD_INT("K", d), RAD_STR("dtype", g.dtype)),
                                           RAD_WEIGHTS(dst.moe.router.w_a, dst.moe.sh_gu.w_a)),
                                 {b_x}, {b_mid16, b_mid32});
            if (!dst.moe.op_a_rs) return RAD_E_INVAL;
            RAD_ARCH_TRY(dst.moe.sh_dn.declare(
                b, nm, g, nm.f("loop.%s.%d.sh_dn", stage, lid), d, n_ff_shared, r, M_moe,
                RAD_SHARD_COL, RAD_SHARD_NONE, grp, b_sff_x, b_sout, b_mid16, true, true));
                if (moe.shared_hi > moe.shared_lo) {
                    const int64_t lo[] = {moe.shared_lo, moe.shared_lo};
                    const int64_t hi[] = {moe.shared_hi, moe.shared_hi};
                    const int64_t all[] = {moe.n_ff_shared_all, moe.n_ff_shared_all};
                    RAD_ARCH_TRY(rad_weight_shard_span_parts(b, dst.moe.sh_gu.w_b, lo, hi, all, 2));
                    RAD_ARCH_TRY(rad_weight_shard_span(b, dst.moe.sh_dn.w_a, moe.shared_lo, moe.shared_hi));
                }
            }
            return RAD_OK;
        };

        for (int i = 0; i < (cfg.core_end - cfg.core_start); ++i)
            RAD_ARCH_TRY(decl_layer_loras(cfg.core_start + i, "pass1", pass1[i]));
        for (int i = 0; i < (int)coda.size(); ++i)
            RAD_ARCH_TRY(decl_layer_loras(cfg.core_end + i, "coda", coda[i]));

        return RAD_OK;
    }

    void save_anchor(RadCtx* c, rad_buf b_h, int64_t T) const {
        RAD_ISSUE_N(c, op_save_anchor, T, brows(b_h, T), brows(b_h, T), brows(b_anchor, T));
    }

    void save_tap(RadCtx* c, int k, rad_buf b_h, int64_t T) const {
        RAD_ISSUE_N(c, op_save_tap[k], T, brows(b_h, T), brows(b_h, T), brows(b_tap[k], T));
    }

    void save_mprev(RadCtx* c, rad_buf b_h, int64_t T) const {
        RAD_ISSUE_N(c, op_save_mprev, T, brows(b_h, T), brows(b_h, T), brows(b_mprev, T));
    }

    void step_entry(RadCtx* c, rad_buf b_h, int64_t T) const {
        RAD_ISSUE_N(c, op_entry_prep, T,
                    brows(b_anchor, T), brows(b_h, T),
                    RAD_W(w_entry_norm_a), RAD_W(w_entry_norm_s), RAD_W(w_entry_tanh_gs),
                    brows(b_na, T), brows(b_ns, T), brows(b_h, T));
        if (op_entry_a_sum && T <= kEntryFusedMaxM) {
            RAD_ISSUE_N(c, op_entry_a_sum, T,
                        brows(b_ns, T), RAD_W(w_entry_a_s),
                        brows(b_na, T), RAD_W(w_entry_a_a),
                        brows(b_mid128, T));
        } else {
            RAD_ISSUE_N(c, op_entry_as, T, brows(b_ns, T), RAD_W(w_entry_a_s), brows(b_mid128, T));
            RAD_ISSUE_N(c, op_entry_aa, T, brows(b_na, T), RAD_W(w_entry_a_a), brows(b_mid128_b, T));
            RAD_ISSUE_N(c, op_entry_add, T,
                        brows(b_mid128, T), brows(b_mid128_b, T), brows(b_mid128, T));
        }
        RAD_ISSUE_N(c, op_entry_apply, T,
                    brows(b_mid128, T), RAD_W(w_entry_b_eff), brows(b_h, T), brows(b_h, T));
    }

    void step_mixer(RadCtx* c, int k, rad_buf b_h, int64_t T) const {
        const Mixer& mx = mixers[k];
        RAD_ISSUE_N(c, mx.op_norm, T, brows(cfg.mixer_mode == kMixerMPrev ? b_mprev : b_tap[k], T), RAD_W(mx.w_norm), brows(b_na, T));
        RAD_ISSUE_N(c, mx.op_a, T, brows(b_na, T), RAD_W(mx.w_mix_a), brows(b_mid128, T));
        RAD_ISSUE_N(c, mx.op_apply, T,
                    brows(b_mid128, T), RAD_W(mx.w_mix_b_eff),
                    brows(b_h, T), RAD_W(mx.w_one_plus_dk), brows(b_h, T));
    }
};

}  /* namespace arch */
}  /* namespace rad */

#endif /* RAD_LOOP_LORA_H */
