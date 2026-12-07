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
#undef R4D_PICK

extern "C" int r4d_shape_router_gemm_lora_topk_scatter(const RadParam* p, int n_p, int operand,
                                                       RadOpdDesc* out) {
    const int64_t M  = pi(p, n_p, "M");
    const int64_t K  = pi(p, n_p, "K");
    const int64_t ne = pi(p, n_p, "n_expert");
    const int64_t k  = pi(p, n_p, "top_k");
    const int64_t R  = pi(p, n_p, "R");
    if (ne <= 0 || ne > 512 || k <= 0 || k > ne || K <= 0 || R <= 0 || R > 64)
        return RAD_E_UNSUPPORTED;
    if (M <= 0 || M > 64 || M * k > 1024) return RAD_E_UNSUPPORTED;
    const int64_t nl = pi(p, n_p, "n_local", ne);
    if (nl <= 0 || nl > ne) return RAD_E_UNSUPPORTED;
    const uint32_t D = dt_act(p, n_p, "dtype");
    const RadOpdDesc l[] = {
        opd(D, M, K),
        opd(D, ne, K),
        opd(D, 1, K),
        opd(D, M, R),
        opd(D, ne, R),
        opd(D, M, ne),
        opd((uint32_t)RAD_I32, M, k),
        opd(D, M, k),
        opd((uint32_t)RAD_I32, M * k),
        opd((uint32_t)RAD_I32, nl + 1),
        opd((uint32_t)RAD_I32, nl),
        opd(D, M, 1),
    };
    RAD_SHAPE_PICK(l);
}
extern "C" int r4d_shape_loop_v3_entry_prep(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), hc = pi(p, n_p, "hc"), d = pi(p, n_p, "d");
    if (M <= 0 || hc <= 0 || d <= 0) return RAD_E_UNSUPPORTED;
    const int64_t n = hc * d;
    const uint32_t dt = dt_act(p, n_p, "dtype");
    const RadOpdDesc l[] = {
        opd(dt, M, n),
        opd(dt, M, n),
        opd(RAD_F32, n),
        opd(RAD_F32, n),
        opd(RAD_F32, n),
        opd(dt, M, n),
        opd(dt, M, n),
        opd(dt, M, n),
    };
    RAD_SHAPE_PICK(l);
}
extern "C" int r4d_shape_loop_v3_grouped_rmsnorm(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), hc = pi(p, n_p, "hc"), d = pi(p, n_p, "d");
    if (M <= 0 || hc <= 0 || d <= 0) return RAD_E_UNSUPPORTED;
    const int64_t n = hc * d;
    const uint32_t dt = dt_act(p, n_p, "dtype");
    const RadOpdDesc l[] = {
        opd(dt, M, n),
        opd(RAD_F32, n),
        opd(dt, M, n),
    };
    RAD_SHAPE_PICK(l);
}
extern "C" int r4d_shape_loop_v3_lora_b_add(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), N = pi(p, n_p, "N"), K = pi(p, n_p, "K");
    if (M <= 0 || N <= 0 || K <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t dt = dt_act(p, n_p, "dtype");
    const RadOpdDesc l[] = {
        opd(dt, M, K),
        opd(dt, N, K),
        opd(dt, M, N),
        opd(dt, M, N),
    };
    RAD_SHAPE_PICK(l);
}
extern "C" int r4d_shape_loop_v3_mixer_apply(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), N = pi(p, n_p, "N"), K = pi(p, n_p, "K");
    if (M <= 0 || N <= 0 || K <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t dt = dt_act(p, n_p, "dtype");
    const RadOpdDesc l[] = {
        opd(dt, M, K),
        opd(dt, N, K),
        opd(dt, M, N),
        opd(RAD_F32, N),
        opd(dt, M, N),
    };
    RAD_SHAPE_PICK(l);
}
extern "C" int r4d_shape_loop_v3_lora_a2(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), K = pi(p, n_p, "K");
    const int64_t N0 = pi(p, n_p, "N0"), N1 = pi(p, n_p, "N1");
    if (M <= 0 || K <= 0 || N0 <= 0 || N1 <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t dt = dt_act(p, n_p, "dtype");
    const RadOpdDesc l[] = {
        opd(dt, M, K),
        opd(dt, N0, K),
        opd(dt, N1, K),
        opd(dt, M, N0),
        opd(dt, M, N1),
    };
    RAD_SHAPE_PICK(l);
}
extern "C" int r4d_shape_loop_v3_lora_a3(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), K = pi(p, n_p, "K");
    const int64_t N0 = pi(p, n_p, "N0"), N1 = pi(p, n_p, "N1"), N2 = pi(p, n_p, "N2");
    if (M <= 0 || K <= 0 || N0 <= 0 || N1 <= 0 || N2 <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t dt = dt_act(p, n_p, "dtype");
    const RadOpdDesc l[] = {
        opd(dt, M, K),
        opd(dt, N0, K),
        opd(dt, N1, K),
        opd(dt, N2, K),
        opd(dt, M, N0),
        opd(dt, M, N1),
        opd(dt, M, N2),
    };
    RAD_SHAPE_PICK(l);
}
extern "C" int r4d_shape_loop_v3_lora_b2_add(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), K = pi(p, n_p, "K");
    const int64_t N0 = pi(p, n_p, "N0"), N1 = pi(p, n_p, "N1");
    if (M <= 0 || K <= 0 || N0 <= 0 || N1 <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t dt = dt_act(p, n_p, "dtype");
    const RadOpdDesc l[] = {
        opd(dt, M, K), opd(dt, N0, K), opd(dt, M, N0),
        opd(dt, M, K), opd(dt, N1, K), opd(dt, M, N1),
        opd(dt, M, N0), opd(dt, M, N1),
    };
    RAD_SHAPE_PICK(l);
}
extern "C" int r4d_shape_loop_v3_lora_b3_add(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), K = pi(p, n_p, "K");
    const int64_t N0 = pi(p, n_p, "N0"), N1 = pi(p, n_p, "N1"), N2 = pi(p, n_p, "N2");
    if (M <= 0 || K <= 0 || N0 <= 0 || N1 <= 0 || N2 <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t dt = dt_act(p, n_p, "dtype");
    const RadOpdDesc l[] = {
        opd(dt, M, K), opd(dt, N0, K), opd(dt, M, N0),
        opd(dt, M, K), opd(dt, N1, K), opd(dt, M, N1),
        opd(dt, M, K), opd(dt, N2, K), opd(dt, M, N2),
        opd(dt, M, N0), opd(dt, M, N1), opd(dt, M, N2),
    };
    RAD_SHAPE_PICK(l);
}
extern "C" int r4d_shape_loop_v3_lora_ab_add(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), N = pi(p, n_p, "N"), K = pi(p, n_p, "K");
    if (M <= 0 || N <= 0 || K <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t dt = dt_act(p, n_p, "dtype");
    const RadOpdDesc l[] = {
        opd(dt, M, K), opd(dt, 16, K), opd(dt, N, 16), opd(dt, M, N), opd(dt, M, N),
    };
    RAD_SHAPE_PICK(l);
}
extern "C" int r4d_shape_loop_v3_entry_a_sum(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), N = pi(p, n_p, "N"), K = pi(p, n_p, "K");
    if (M <= 0 || N <= 0 || K <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t dt = dt_act(p, n_p, "dtype");
    const RadOpdDesc l[] = {
        opd(dt, M, K), opd(dt, N, K), opd(dt, M, K), opd(dt, N, K), opd(dt, M, N),
    };
    RAD_SHAPE_PICK(l);
}
