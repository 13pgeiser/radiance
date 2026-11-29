/* v20_shapes.cpp -- operand shape/fill descriptors for libv20 (pure host C++). */

#include "v20_args.h"
#include "v20_plugin.h"

#include <cstdint>
#include <cstring>

namespace {

RadOpdDesc opd(uint32_t dt, int64_t d0, int64_t d1 = 0, int64_t d2 = 0, int64_t d3 = 0) {
    RadOpdDesc d{};
    d.dtype     = dt;
    d.fill      = RAD_FILL_NORMAL;
    d.idx_const = -1;
    const int64_t e[4] = { d0, d1, d2, d3 };
    for (int i = 0; i < 4 && e[i] != 0; ++i) d.shape[d.rank++] = e[i];
    return d;
}

RadOpdDesc opd_idx(int64_t d0, int64_t idx_max, int64_t konst = -1, uint32_t flags = 0) {
    RadOpdDesc d = opd((uint32_t)RAD_I32, d0);
    d.fill      = RAD_FILL_INDEX;
    d.idx_max   = idx_max;
    d.idx_const = konst;
    d.flags     = flags;
    return d;
}

RadOpdDesc opd_none() {
    RadOpdDesc d{};
    d.idx_const = -1;
    d.flags     = RAD_OPD_F_ABSENT;
    return d;
}

int pick(RadOpdDesc* out, int operand, const RadOpdDesc* list, int n) {
    if (!out || !list || n <= 0) return RAD_E_INVAL;
    for (int i = 0; i < n; ++i) {
        if (list[i].flags & RAD_OPD_F_ABSENT) continue;
        if (list[i].rank == 0 || list[i].rank > RAD_MAX_RANK) return RAD_E_UNSUPPORTED;
        for (uint32_t d = 0; d < list[i].rank; ++d)
            if (list[i].shape[d] <= 0) return RAD_E_UNSUPPORTED;
    }
    if (operand < 0 || operand >= n) return RAD_E_SHAPE;
    *out = list[operand];
    return RAD_OK;
}

#define V20_PICK(list) return pick(out, operand, (list), (int)(sizeof(list) / sizeof((list)[0])))

int64_t gi(const RadParam* p, int n_p, const char* k, int64_t dflt) {
    return rad_param_getdim(p, n_p, k, dflt);
}

const char* gs(const RadParam* p, int n_p, const char* k) {
    return rad_param_gets(p, n_p, k, nullptr);
}

uint32_t act_dt(const RadParam* p, int n_p) {
    const char* s = gs(p, n_p, "dtype");
    const uint32_t dt = rad_dtype_parse(s);
    return dt == (uint32_t)RAD_DT_INVALID ? (uint32_t)RAD_BF16 : dt;
}

} /* namespace */

extern "C" {

int v20_shape_embed_lookup(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), ne = gi(p, n_p, "n_embd", 0);
    const int64_t nv = gi(p, n_p, "n_vocab", 0), vo = gi(p, n_p, "vocab_offset", 0);
    if (M <= 0 || ne <= 0 || nv <= 0 || vo < 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    const RadOpdDesc list[] = { opd_idx(M, vo + nv), opd(D, nv, ne), opd(D, M, ne) };
    V20_PICK(list);
}

int v20_shape_rmsnorm(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0);
    const RadOpdDesc list[] = { opd(D, M, n), opd(D, n), opd(D, M, n) };
    V20_PICK(list);
}

int v20_shape_rmsnorm_p(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0);
    const RadOpdDesc list[] = { opd(D, M, n), opd(D, M, n) };
    V20_PICK(list);
}

int v20_shape_gelu_mul(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0);
    const RadOpdDesc list[] = { opd(D, M, 2 * n), opd(D, M, n) };
    V20_PICK(list);
}

int v20_shape_add(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0);
    const RadOpdDesc list[] = { opd(D, M, n), opd(D, M, n), opd(D, M, n) };
    V20_PICK(list);
}

int v20_shape_scale(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0);
    const RadOpdDesc list[] = { opd(D, M, n), opd(D, 1), opd(D, M, n) };
    V20_PICK(list);
}

int v20_shape_cast(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0);
    uint32_t from = rad_dtype_parse(gs(p, n_p, "from"));
    uint32_t to   = rad_dtype_parse(gs(p, n_p, "to"));
    if (from == (uint32_t)RAD_DT_INVALID) from = (uint32_t)RAD_BF16;
    if (to   == (uint32_t)RAD_DT_INVALID) to   = (uint32_t)RAD_BF16;
    const RadOpdDesc list[] = { opd(from, M, n), opd(to, M, n) };
    V20_PICK(list);
}

int v20_shape_logit_softcap(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0);
    const RadOpdDesc list[] = { opd(D, M, n), opd(D, M, n) };
    V20_PICK(list);
}

int v20_shape_gather_rows(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0);
    const RadOpdDesc list[] = { opd(D, 4 * M, n), opd_idx(M, 0), opd(D, M, n) };
    V20_PICK(list);
}

int v20_shape_scatter_rows(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0);
    const RadOpdDesc list[] = {
        opd(D, M, n), opd_idx(M, 4 * M, -1, RAD_OPD_F_IDX_UNIQUE), opd(D, 4 * M, n)
    };
    V20_PICK(list);
}

int v20_shape_rope(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), hd = gi(p, n_p, "head_dim", 0);
    const int64_t nh = gi(p, n_p, "n_head", 0), nkv = gi(p, n_p, "n_head_kv", nh);
    if (M <= 0 || hd <= 0 || nh <= 0) return RAD_E_UNSUPPORTED;
    const RadOpdDesc list[] = { opd((uint32_t)RAD_BF16, M, (nh + 2 * nkv) * hd), opd_idx(M, 0) };
    V20_PICK(list);
}

int v20_shape_quant_act_i8(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0), g = gi(p, n_p, "group", 0);
    const RadOpdDesc list[] = {
        opd(D, M, n),
        opd((uint32_t)RAD_I8, M, n),
        opd((uint32_t)RAD_F32, M, 1),
        (g > 0 && n % g == 0) ? opd((uint32_t)RAD_F32, n / g, (M + 15) / 16 * 16) : opd_none()
    };
    V20_PICK(list);
}

int v20_shape_gemm_w4a8(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), N = gi(p, n_p, "N", 0), K = gi(p, n_p, "K", 0);
    if (M <= 0 || N <= 0 || K <= 0 || (K % 128) != 0) return RAD_E_UNSUPPORTED;
    const char* d = gs(p, n_p, "dtype");
    if (!d || std::strcmp(d, "w4a8") != 0) return RAD_E_UNSUPPORTED;
    const int64_t kb = K / 128;
    RadOpdDesc list[V20_GEMM_Q_NOPERAND];
    list[0] = opd((uint32_t)RAD_I8, M, K);
    RadOpdDesc as = opd((uint32_t)RAD_F32, M, 1);
    as.fill = RAD_FILL_SIGMOID;
    list[1] = as;
    list[2] = opd((uint32_t)RAD_I4, N, K);
    list[3] = opd((uint32_t)RAD_F16, N, kb);
    list[4] = opd((uint32_t)RAD_BF16, M, N);
    list[5] = opd_none();
    list[6] = opd_none();
    return pick(out, operand, list, V20_GEMM_Q_NOPERAND);
}

int v20_shape_gemm_bf16(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), N = gi(p, n_p, "N", 0), K = gi(p, n_p, "K", 0);
    const RadOpdDesc list[] = { opd(D, M, K), opd(D, N, K), opd(D, M, N) };
    V20_PICK(list);
}

int v20_shape_logits_gemm(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), nv = gi(p, n_p, "n_vocab", 0), ne = gi(p, n_p, "n_embd", 0);
    if (M <= 0 || nv <= 0 || ne <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    const RadOpdDesc list[] = { opd(D, M, ne), opd(D, nv, ne), opd((uint32_t)RAD_F32, M, nv) };
    V20_PICK(list);
}

} /* extern "C" */
