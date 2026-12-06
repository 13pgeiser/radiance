/* r4d_shapes.cpp -- libr4d RadShapeFn hooks.
 * Shared host implementation lives in kernelcommon/rad_gpu_shapes.h. */

#include <algorithm>
#include <cstdlib>
#include <cstring>

#include "r4d_plugin.h"
#include "rad_sample.h"
#include "rad_kv_fp8.h"

#define RAD_SHAPES_PFX    r4d
#define RAD_SHAPES_UPFX   R4D
#define RAD_SHAPES_IS_R4D 1

#include "rad_gpu_shapes.h"

/* DeepSeek-V4.1's ops and the GEMMs over llama.cpp's native blocks, using the helpers above. */
#define R4D_PICK RAD_SHAPE_PICK
#include "r4d_ds41_elem_shapes.inc"
#include "r4d_ds41_sparse_shapes.inc"
#include "r4d_ds41_ggml_shapes.inc"
#include "r4d_ds41_walk_shapes.inc"

/* Decompressed MLA prefill ops (Ling-3.0, bailing_hybrid). */
extern "C" int r4d_shape_mla_expand_paged(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), h = pi(p, n_p, "heads"), L = pi(p, n_p, "latent_dim"),
                  R = pi(p, n_p, "rope_dim"), bs = pi(p, n_p, "block_size"),
                  off = pi(p, n_p, "offset", 0), ns = pi(p, n_p, "n_seq", 1);
    if (M <= 0 || h <= 0 || L <= 0 || R <= 0 || bs <= 0 || off < 0 || ns <= 0)
        return RAD_E_UNSUPPORTED;
    const int64_t blocks = (off + M + bs - 1) / bs;
    const int64_t pages = ns * ((M + bs - 1) / bs);
    const RadOpdDesc list[] = { opd((uint32_t)RAD_BF16, blocks, 1, bs, L + R),
                                opd_idx(ns, blocks, blocks),
                                opd_idx(ns, 0, 0, off + M),
                                opd((uint32_t)RAD_BF16, h * 256, L),
                                opd((uint32_t)RAD_BF16, pages, h, bs, 512),
                                opd_idx(2, 0, off + M),
                                opd_idx(ns, 0, 0, M) };
    R4D_PICK(list);
}
extern "C" int r4d_shape_mla_gate_slice(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), h = pi(p, n_p, "heads"), d = pi(p, n_p, "in_dim");
    if (M <= 0 || h <= 0 || d <= 0) return RAD_E_UNSUPPORTED;
    const RadOpdDesc list[] = { opd((uint32_t)RAD_BF16, M, h, d), opd_none(),
                                opd((uint32_t)RAD_BF16, M, h, 128) };
    R4D_PICK(list);
}
extern "C" int r4d_shape_mla_q_pack(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), h = pi(p, n_p, "heads");
    if (M <= 0 || h <= 0) return RAD_E_UNSUPPORTED;
    const RadOpdDesc list[] = { opd((uint32_t)RAD_BF16, M, h * 128),
                                opd((uint32_t)RAD_BF16, M, h * 64),
                                opd((uint32_t)RAD_BF16, M, h * 256) };
    R4D_PICK(list);
}
extern "C" int r4d_shape_mla_expand_rows(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), h = pi(p, n_p, "heads"), L = pi(p, n_p, "latent_dim"),
                  R = pi(p, n_p, "rope_dim"), bs = pi(p, n_p, "block_size", 16),
                  ns = pi(p, n_p, "n_seq", 1);
    if (M <= 0 || h <= 0 || L <= 0 || R <= 0 || bs <= 0 || ns <= 0) return RAD_E_UNSUPPORTED;
    const int64_t pages = ns * ((M + bs - 1) / bs);
    const RadOpdDesc list[] = { opd((uint32_t)RAD_BF16, M, L + R),
                                opd((uint32_t)RAD_BF16, h * 256, L),
                                opd_idx(ns + 1, 0, M, -1, RAD_OPD_F_IDX_CU),
                                opd((uint32_t)RAD_BF16, pages, h, bs, 512),
                                opd_idx(ns, pages, pages) };
    R4D_PICK(list);
}
extern "C" int r4d_shape_attn_partial(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), h = pi(p, n_p, "heads"), d = pi(p, n_p, "head_dim"),
                  bs = pi(p, n_p, "block_size"), ns = pi(p, n_p, "n_seq", 1);
    if (M <= 0 || h <= 0 || d <= 0 || bs <= 0 || ns <= 0) return RAD_E_UNSUPPORTED;
    int64_t ctx = pi(p, n_p, "ctx", 0);
    if (ctx < M) ctx = M;
    const int64_t nblk = (ctx + bs - 1) / bs;
    const RadOpdDesc list[] = { opd((uint32_t)RAD_BF16, M, h, d),
                                opd((uint32_t)RAD_BF16, nblk, h, bs, 2 * d),
                                opd_idx(ns, nblk, nblk),
                                opd_idx(ns, 0, 0, ctx),
                                opd_idx(ns + 1, 0, M, -1, RAD_OPD_F_IDX_CU),
                                opd((uint32_t)RAD_F32, M * h * (d + 2)) };
    R4D_PICK(list);
}
extern "C" int r4d_shape_attn_partial_merge(const RadParam* p, int n_p, int operand,
                                            RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), h = pi(p, n_p, "heads"), d = pi(p, n_p, "head_dim");
    if (M <= 0 || h <= 0 || d <= 0) return RAD_E_UNSUPPORTED;
    const RadOpdDesc list[] = { opd((uint32_t)RAD_F32, M * h * (d + 2)),
                                opd((uint32_t)RAD_F32, M * h * (d + 2)) };
    R4D_PICK(list);
}
extern "C" int r4d_shape_attn_combine(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), h = pi(p, n_p, "heads"), d = pi(p, n_p, "head_dim");
    if (M <= 0 || h <= 0 || d <= 0) return RAD_E_UNSUPPORTED;
    const RadOpdDesc list[] = { opd((uint32_t)RAD_F32, M * h * (d + 2)),
                                opd((uint32_t)RAD_BF16, M, h, d) };
    R4D_PICK(list);
}

/* CAST v3 steering shape hooks. */
extern "C" int r4d_shape_hc_add(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), n = pi(p, n_p, "n"), hc = pi(p, n_p, "hc");
    const int64_t vsep = pi(p, n_p, "vsep", 0);
    if (M <= 0 || n <= 0 || hc < 1) return RAD_E_UNSUPPORTED;
    const uint32_t D = dt_act(p, n_p, "dtype");
    const RadOpdDesc l[] = {
        opd(D, M, hc * n),
        vsep != 0 ? opd((uint32_t)RAD_F32, hc, n) : opd((uint32_t)RAD_F32, n),
        opd_idx(M, 1, 1, 0),
    };
    R4D_PICK(l);
}
extern "C" int r4d_shape_hc_cast_route(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), n = pi(p, n_p, "n"), hc = pi(p, n_p, "hc");
    const int64_t nr = pi(p, n_p, "n_routes"), ms = pi(p, n_p, "max_slots");
    const int64_t ood_rank = pi(p, n_p, "ood_rank", 0);
    if (M <= 0 || n <= 0 || hc < 1 || nr <= 0 || ms <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = dt_act(p, n_p, "dtype");
    const RadOpdDesc l[] = {
        opd(D, M, hc * n),
        opd((uint32_t)RAD_F32, (1 + nr) * hc * n + nr),
        opd_idx(M, 1, 1, 0),
        opd_idx(ms, 1, nr, 0),
        ood_rank > 0 ? opd((uint32_t)RAD_F32, ood_rank, hc * n) : opd_none(),
        opd_none(),
        opd_none(),
    };
    R4D_PICK(l);
}
extern "C" int r4d_shape_hc_cast_add(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), n = pi(p, n_p, "n"), hc = pi(p, n_p, "hc");
    const int64_t nr = pi(p, n_p, "n_routes"), ne = pi(p, n_p, "n_experts"), ms = pi(p, n_p, "max_slots");
    if (M <= 0 || n <= 0 || hc < 1 || nr <= 0 || ne <= 0 || ms <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = dt_act(p, n_p, "dtype");
    const RadOpdDesc l[] = {
        opd(D, M, hc * n),
        opd((uint32_t)RAD_F32, ne * hc, n),
        opd_idx(M, 1, 1, 0),
        opd_idx(ms, 1, nr, 0),
        opd_idx(nr * 3, 1, ne, 0),
        opd_none(),
    };
    R4D_PICK(l);
}
extern "C" int r4d_shape_hc_token_gate_eval(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), n = pi(p, n_p, "n"), hc = pi(p, n_p, "hc");
    const int64_t ng = pi(p, n_p, "n_gates");
    if (M <= 0 || n <= 0 || hc < 1 || ng <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = dt_act(p, n_p, "dtype");
    const RadOpdDesc l[] = {
        opd(D, M, hc * n),
        opd((uint32_t)RAD_F32, 2 * ng * hc * n),
        opd((uint32_t)RAD_F32, ng, 5),
        opd_idx(M, 1, 1, 0),
        opd((uint32_t)RAD_F32, M, ng),
    };
    R4D_PICK(l);
}
extern "C" int r4d_shape_hc_token_gate_pid(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), ng = pi(p, n_p, "n_gates");
    const int64_t ms = pi(p, n_p, "max_slots"), ph = pi(p, n_p, "pid_hist", 65);
    if (M <= 0 || ng <= 0 || ms <= 0 || ph <= 0) return RAD_E_UNSUPPORTED;
    const RadOpdDesc l[] = {
        opd((uint32_t)RAD_F32, M, ng),
        opd((uint32_t)RAD_F32, ng, 5),
        opd((uint32_t)RAD_F32, ng, 5),
        opd_idx(M, 1, 1, 0),
        opd_idx(2, 1, M, -1, RAD_OPD_F_IDX_CU),
        opd_idx(1, 1, ph, 1),
        opd((uint32_t)RAD_F32, ms, ng, ph, 2),
    };
    R4D_PICK(l);
}
extern "C" int r4d_shape_hc_token_gate_add(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), n = pi(p, n_p, "n"), hc = pi(p, n_p, "hc");
    const int64_t ng = pi(p, n_p, "n_gates");
    if (M <= 0 || n <= 0 || hc < 1 || ng <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = dt_act(p, n_p, "dtype");
    const RadOpdDesc l[] = {
        opd(D, M, hc * n),
        opd((uint32_t)RAD_F32, ng * hc, n),
        opd((uint32_t)RAD_F32, M, ng),
        opd_none(),
    };
    R4D_PICK(l);
}
extern "C" int r4d_shape_hc_cast_tgate_add(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), n = pi(p, n_p, "n"), hc = pi(p, n_p, "hc");
    const int64_t nr = pi(p, n_p, "n_routes"), ne = pi(p, n_p, "n_experts");
    const int64_t ms = pi(p, n_p, "max_slots"), ng = pi(p, n_p, "n_gates");
    if (M <= 0 || n <= 0 || hc < 1 || nr <= 0 || ne <= 0 || ms <= 0 || ng <= 0)
        return RAD_E_UNSUPPORTED;
    const uint32_t D = dt_act(p, n_p, "dtype");
    const RadOpdDesc l[] = {
        opd(D, M, hc * n),
        opd((uint32_t)RAD_F32, ne * hc, n),
        opd_idx(M, 1, 1, 0),
        opd_idx(ms, 1, nr, 0),
        opd_idx(nr * 3, 1, ne, 0),
        opd((uint32_t)RAD_F32, ng * hc, n),
        opd((uint32_t)RAD_F32, M, ng),
        opd_none(),
        opd_none(),
    };
    R4D_PICK(l);
}
#undef R4D_PICK
