/* r2d_shapes.cpp -- operand shape/fill descriptors for libr2d (pure host C++).
 *
 * Without these, a tool that has to call a kernel cold (rad-kbench) skips it by name instead of
 * filling operands, so every row that has them is a row the library can be checked on.
 */
#include "r2d_args.h"
#include "r2d_plugin.h"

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

int r2d_shape_gemm_bf16(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), N = gi(p, n_p, "N", 0), K = gi(p, n_p, "K", 0);
    const RadOpdDesc list[] = { opd(D, M, K), opd(D, N, K), opd(D, M, N) };
    return pick(out, operand, list, (int)(sizeof(list) / sizeof(list[0])));
}

} /* extern "C" */
