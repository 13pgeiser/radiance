/* Ported from libhalo/halo_iqr_layout.cpp lines 964-1028 (moe_gemm_iqr's table hooks), verbatim but for the halo_ -> r3dh_ rename. Host-only: each hook calls the dense IQR hook of r3dh_iqr_layout.cpp with N and K set to the expert class's. */
#include "r3dh_args.h"
#include "rad_encoding.h"
#include <cstdint>
#include <cstring>
extern "C" int r3dh_rad_layout_iqr(const RadParam* p, int n_p, int operand, const RadEncoding* enc,
                                   const int* sel, const RadTensor* pl, int n, RadLayout* out);
extern "C" int r3dh_rad_relayout_iqr(const RadParam* p, int n_p, int operand, const RadEncoding* enc,
                                     const int* sel, const RadTensor* pl, int n, void* dst,
                                     int64_t dst_bytes);
extern "C" int r3dh_rad_unrelayout_iqr(const RadParam* p, int n_p, int operand, const RadEncoding* enc,
                                       const int* sel, const void* src, int64_t src_bytes,
                                       const RadTensor* pl, int n);
/* ==================================================================== the routed experts
 *
 * moe_gemm_iqr's tables: every entry is one expert's IQR weight, relayouted by the dense hooks at
 * its class's geometry. The op's class operands (r4d_layout.cpp's moe_view: `w` / `w_scale` at
 * 2 / 3, the odd class at 6 / 7 with N_odd and K_odd; under four classes 6 .. 11 with N_q and K_q)
 * are answered as the dense GEMM's weight and scale operands with N and K set to the class's. */
namespace {

struct MoeParams {
    RadParam p[32];
    int      n = 0;
    int      operand = 0;
};

int moe_params(const RadParam* p, int n_p, int operand, bool mod4, MoeParams* v) {
    if (n_p < 0 || n_p > 32 || (n_p > 0 && !p)) return RAD_E_INVAL;
    v->n = n_p;
    v->operand = operand;
    for (int i = 0; i < n_p; ++i) v->p[i] = p[i];
    if (operand < 6 || operand > (mod4 ? 11 : 7)) return RAD_OK;
    static const char* const kN[4] = { "N", "N_1", "N_2", "N_3" };
    static const char* const kK[4] = { "K", "K_1", "K_2", "K_3" };
    const int q = (operand - 4) / 2;                 /* 6/7 -> 1, 8/9 -> 2, 10/11 -> 3 */
    v->operand = 2 + (operand & 1);
    const long long nq = r3dh_pgeti_or(p, n_p, mod4 ? kN[q] : "N_odd", -1);
    const long long kq = r3dh_pgeti_or(p, n_p, mod4 ? kK[q] : "K_odd", -1);
    for (int i = 0; i < n_p; ++i) {
        if (!v->p[i].key) continue;
        if (nq > 0 && std::strcmp(v->p[i].key, "N") == 0) v->p[i].ival = nq;
        if (kq > 0 && std::strcmp(v->p[i].key, "K") == 0) v->p[i].ival = kq;
    }
    return RAD_OK;
}

}  /* namespace */

#define R3DH_MOE_IQR_HOOKS(name, mod4)                                                             \
    extern "C" int r3dh_rad_layout_##name(const RadParam* p, int n_p, int operand,                \
                                         const RadEncoding* enc, const int* sel,                 \
                                         const RadTensor* pl, int n, RadLayout* out) {           \
        MoeParams v;                                                                              \
        const int rc = moe_params(p, n_p, operand, mod4, &v);                                     \
        return rc != RAD_OK ? rc : r3dh_rad_layout_iqr(v.p, v.n, v.operand, enc, sel, pl, n, out); \
    }                                                                                             \
    extern "C" int r3dh_rad_relayout_##name(const RadParam* p, int n_p, int operand,              \
                                           const RadEncoding* enc, const int* sel,               \
                                           const RadTensor* pl, int n, void* dst,                \
                                           int64_t dst_bytes) {                                  \
        MoeParams v;                                                                              \
        const int rc = moe_params(p, n_p, operand, mod4, &v);                                     \
        return rc != RAD_OK ? rc : r3dh_rad_relayout_iqr(v.p, v.n, v.operand, enc, sel, pl, n,    \
                                                        dst, dst_bytes);                          \
    }                                                                                             \
    extern "C" int r3dh_rad_unrelayout_##name(const RadParam* p, int n_p, int operand,            \
                                             const RadEncoding* enc, const int* sel,             \
                                             const void* src, int64_t src_bytes,                 \
                                             const RadTensor* pl, int n) {                       \
        MoeParams v;                                                                              \
        const int rc = moe_params(p, n_p, operand, mod4, &v);                                     \
        return rc != RAD_OK ? rc : r3dh_rad_unrelayout_iqr(v.p, v.n, v.operand, enc, sel, src,    \
                                                          src_bytes, pl, n);                      \
    }
R3DH_MOE_IQR_HOOKS(moe_iqr, false)
R3DH_MOE_IQR_HOOKS(moe_iqr_mod4, true)
#undef R3DH_MOE_IQR_HOOKS
