/* ref_ggml.cpp -- gemm_nt_q at q8_0a16, q4_ka16 and q6_ka16: llama.cpp's Q8_0, Q4_K and Q6_K as
 * the planes libquant's `ggml` quantiser writes (lq_ggml.cpp), against an f16 activation.
 *
 * A weight element is `code . S - O` over its group: S is the group's scale chain multiplied out,
 * O the minimum chain's product, absent at Q8_0 and Q6_K. The dtype fixes the planes and the group
 * (kGgmlForms, ref_planes.h), and a declared `group` must be that one. `b` is the codes plane,
 * `b_scale` the scale planes in kGgmlForms' order, and there is no `a_scale`.
 *
 * libref describes a reference form, larger than any kernel's stored one: `b` one code a byte
 * (I8, or U8 at q4_ka16) over [N, K], `b_scale` f32 products over [N, groups], at q4_ka16 each
 * group's S then its O. The core's selection reader gives rad-kbench the same form
 * (enc_selection_logical). The engine stores a `b_scale` of several planes joined
 * (abi/rad_planes.h), declared at the weight's [N, K], and q8_0a16's one plane as it is; the
 * launch forms the same products from either, in the same order.
 *
 * libref keeps one row an op, so ref_gemm_nt_q's row (ref_registry.cpp) takes its hooks from the
 * end of this file: each answers these dtypes here and hands every other dtype, unchanged, to
 * ref_m2xfp4.cpp's hook of the same name.
 */
#include <cstring>
#include <vector>
#include "ref_common.h"
#include "ref_gemm.h"
#include "ref_ops.h"
#include "ref_planes.h"

using namespace ref;

int ref_gemm_nt_q_m2(const RadArgs*, RadStream);
REF_SHAPE_FN(ref_gemm_nt_q_m2);
int ref_layout_gemm_q_m2(const RadParam*, int, int, const RadEncoding*, const int*,
                         const RadTensor*, int, RadLayout*);
int ref_relayout_gemm_q_m2(const RadParam*, int, int, const RadEncoding*, const int*,
                           const RadTensor*, int, void*, int64_t);
int ref_unrelayout_gemm_q_m2(const RadParam*, int, int, const RadEncoding*, const int*,
                             const void*, int64_t, const RadTensor*, int);

namespace {

const GgmlForm* gg_of(const RadParam* p, int n_p) {
    const char* dtype = rad_param_gets(p, n_p, "dtype", nullptr);
    if (dtype)
        for (const GgmlForm& f : kGgmlForms)
            if (std::strcmp(f.dtype, dtype) == 0) return &f;
    return nullptr;
}

/* A row's products: for each group the scale chain multiplied out in level order, then at a form
 * with a minimum the minimum chain's, as the core's selection reader multiplies them.
 * `level(k, i)` is element i of the row of the form's k-th plane. */
template <class Level>
void gg_products(const GgmlForm& f, int64_t K, Level&& level, float* o) {
    const int lo[2] = { 0, f.n_scale }, hi[2] = { f.n_scale, f.n_roles };
    for (int64_t j = 0; j < K / f.group; ++j)
        for (int ch = 0; ch < (f.minimum() ? 2 : 1); ++ch) {
            float v = level(lo[ch], j);
            for (int k = lo[ch] + 1; k < hi[ch]; ++k)
                v *= level(k, j * f.group / f.roles[k].block);
            o[f.minimum() ? 2 * j + ch : j] = v;
        }
}

/* The planes of a joined `b_scale`, in the form's order: RAD_E_DTYPE for other planes, RAD_E_SHAPE
 * for planes that do not cover [N, K]. */
int gg_joined(const GgmlForm& f, const RadTensor* bs, int64_t N, int64_t K, JPlane* pl) {
    if (rad_planes_header(bs->data)->n_planes != f.n_roles) return RAD_E_DTYPE;
    for (int i = 0; i < f.n_roles; ++i) {
        pl[i] = jplane(bs, f.roles[i].role);
        if (!pl[i] || pl[i].dt != f.roles[i].dtype || pl[i].br != 1 ||
            pl[i].bc != f.roles[i].block)
            return RAD_E_DTYPE;
        if (pl[i].rows != N || pl[i].cols != K / f.roles[i].block) return RAD_E_SHAPE;
    }
    return RAD_OK;
}

/* One output is the sum over groups of S . sum(a . code) - O . sum(a), each sum an f32
 * accumulation in k order. The minimum takes the activation sum of its group off, as a kernel
 * does instead of subtracting it from every weight; that is the elementwise decode's number up to
 * f32 rounding. */
int gg_gemm(const GgmlForm& f, const RadArgs* a) {
    if (a->n_t < 5) return RAD_E_INVAL;
    const RadTensor *A = &a->t[0], *B = &a->t[2], *BS = &a->t[3], *Y = &a->t[4];
    if (!A->data || !B->data || !BS->data || !Y->data) return RAD_E_INVAL;
    if (t_in(a, 1) || t_in(a, 5) || t_in(a, 6)) return RAD_E_UNSUPPORTED;
    const bool joined = is_joined(BS);
    if (A->dtype != RAD_F16 || B->dtype != f.ref_codes || (!joined && !float_scale_dt(BS->dtype)))
        return RAD_E_DTYPE;
    const int64_t K = p_int(a, "K", 0), N = p_int(a, "N", 0);
    if (K <= 0 || K % f.super || N <= 0) return RAD_E_SHAPE;
    if (p_int(a, "pb1", 0) || p_int(a, "pb2", 0)) return RAD_E_UNSUPPORTED;
    const int64_t M = numel(Y) / N;
    const int64_t groups = K / f.group, spr = f.scales_per_row(K);
    if (M <= 0 || numel(A) < M * K || numel(B) != N * K || (!joined && numel(BS) != N * spr))
        return RAD_E_SHAPE;
    JPlane jp[4];
    if (joined) {
        const int st = gg_joined(f, BS, N, K, jp);
        if (st != RAD_OK) return st;
    }
    const int64_t ars = row_stride(A, K), acs = laststride(A);
    const int64_t ys_r = row_stride(Y, N), ys_c = laststride(Y);
    REF_PAR_FOR(N * M * K)
    for (int64_t n = 0; n < N; ++n) {
        std::vector<float> own((size_t)spr);
        if (joined)
            gg_products(f, K, [&](int k, int64_t i) { return jp[k].at(n, i); }, own.data());
        else
            for (int64_t j = 0; j < spr; ++j) own[(size_t)j] = ldt(BS, n * spr + j);
        const float* sc = own.data();
        std::vector<float> code((size_t)K);
        for (int64_t k = 0; k < K; ++k) code[(size_t)k] = ldt(B, n * K + k);
        for (int64_t m = 0; m < M; ++m) {
            const int64_t ab = m * ars;
            float acc = 0.0f;
            for (int64_t j = 0; j < groups; ++j) {
                float sa = 0.0f, s1 = 0.0f;
                for (int64_t k = j * f.group; k < (j + 1) * f.group; ++k) {
                    const float av = ldt(A, ab + k * acs);
                    sa += av * code[(size_t)k];
                    s1 += av;
                }
                acc += f.minimum() ? sc[2 * j] * sa - sc[2 * j + 1] * s1 : sc[j] * sa;
            }
            stt(Y, m * ys_r + n * ys_c, acc);
        }
    }
    return RAD_OK;
}

/* Whether the declared `group` is the form's; an absent one counts as it. */
bool gg_group(const GgmlForm& f, const RadParam* p, int n_p) {
    return rad_param_geti(p, n_p, "group", f.group) == f.group;
}

/* The reference form's operands. `a_scale`, `a_sum` and `b_ref` are left out: nothing here reads
 * them. */
int gg_shape(const GgmlForm& f, const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const long long M = rad_param_geti(p, n_p, "M", 0), N = rad_param_geti(p, n_p, "N", 0);
    const long long K = rad_param_geti(p, n_p, "K", 0);
    if (M <= 0 || N <= 0 || K <= 0 || K % f.super || !gg_group(f, p, n_p) ||
        rad_param_geti(p, n_p, "pb1", 0) || rad_param_geti(p, n_p, "pb2", 0))
        return RAD_E_UNSUPPORTED;
    if (operand < 0 || operand > 6 || !out) return RAD_E_SHAPE;
    std::memset(out, 0, sizeof *out);
    out->fill = (uint32_t)RAD_FILL_NORMAL;
    out->idx_const = -1;
    auto set = [&](uint32_t dt, int64_t d0, int64_t d1) {
        out->dtype = dt;
        out->rank = 2;
        out->shape[0] = d0;
        out->shape[1] = d1;
    };
    switch (operand) {
        case 0: set((uint32_t)RAD_F16, M, K); break;
        case 2: set(f.ref_codes, N, K); break;
        case 3: set((uint32_t)RAD_F32, N, f.scales_per_row(K)); break;
        case 4: set((uint32_t)RAD_BF16, M, N); break;
        default: out->flags = (uint32_t)RAD_OPD_F_ABSENT;
    }
    return RAD_OK;
}

/* `b` takes the codes plane alone and `b_scale` the scale roles in kGgmlForms' order, joined, or as
 * it is when there is one (Q8_0's); any other encoding or selection is refused. */
int gg_layout(const GgmlForm& f, const RadParam* p, int n_p, int operand, const RadEncoding* enc,
              const int* sel, const RadTensor* planes, int n, RadLayout* out) {
    const long long N = rad_param_geti(p, n_p, "N", 0), K = rad_param_geti(p, n_p, "K", 0);
    if (!ggml_enc(enc, f) || !gg_group(f, p, n_p) || N <= 0 || K <= 0 || K % f.super ||
        rad_param_geti(p, n_p, "pb1", 0) || rad_param_geti(p, n_p, "pb2", 0))
        return RAD_E_DTYPE;
    if (operand == 2) {
        const GgmlRole codes = { "codes", f.codes, 1 };
        if (!ggml_sel(enc, sel, n, &codes, 1)) return RAD_E_DTYPE;
        if (planes[0].shape[0] != N || planes[0].shape[1] != K) return RAD_E_SHAPE;
        out->tag = "gg.codes";
        out->dtype = f.ref_codes;
        out->rank = 2;
        out->shape[0] = N;
        out->shape[1] = K;
        out->align = 0;
        out->bytes = N * K;
        return RAD_OK;
    }
    if (operand == 3) {
        if (!ggml_sel(enc, sel, n, f.roles, f.n_roles)) return RAD_E_DTYPE;
        for (int i = 0; i < n; ++i)
            if (planes[i].shape[0] != N || planes[i].shape[1] != K / f.roles[i].block)
                return RAD_E_SHAPE;
        return rad_planes_layout(enc, sel, planes, n, out);
    }
    return RAD_E_UNSUPPORTED;
}

int gg_relayout(const GgmlForm& f, const RadParam* p, int n_p, int operand, const RadEncoding* enc,
                const int* sel, const RadTensor* planes, int n, void* dst, int64_t dst_bytes) {
    RadLayout lay{};
    const int st = gg_layout(f, p, n_p, operand, enc, sel, planes, n, &lay);
    if (st != RAD_OK) return st;
    if (operand == 3) return rad_planes_relayout(enc, sel, planes, n, dst, dst_bytes);
    if (dst_bytes != lay.bytes) return RAD_E_SHAPE;
    const int64_t N = lay.shape[0], K = lay.shape[1];
    const uint32_t dt = enc->plane[sel[0]].dtype;
    const int64_t rb = rad_enc_row_bytes(dt, K);
    for (int64_t r = 0; r < N; ++r)
        for (int64_t k = 0; k < K; ++k)
            rad_store_f32(dst, f.ref_codes, r * K + k,
                          rad_load_f32((const uint8_t*)planes[0].data + r * rb, dt, k));
    return RAD_OK;
}

int gg_unrelayout(const GgmlForm& f, const RadParam* p, int n_p, int operand,
                  const RadEncoding* enc, const int* sel, const void* src, int64_t src_bytes,
                  const RadTensor* planes, int n) {
    RadLayout lay{};
    const int st = gg_layout(f, p, n_p, operand, enc, sel, planes, n, &lay);
    if (st != RAD_OK) return st;
    if (operand == 3) return rad_planes_unrelayout(enc, sel, src, src_bytes, planes, n);
    if (src_bytes != lay.bytes) return RAD_E_SHAPE;
    const int64_t N = lay.shape[0], K = lay.shape[1];
    const uint32_t dt = enc->plane[sel[0]].dtype;
    const int64_t rb = rad_enc_row_bytes(dt, K);
    for (int64_t r = 0; r < N; ++r)
        for (int64_t k = 0; k < K; ++k)
            rad_store_code((uint8_t*)planes[0].data + r * rb, dt, k,
                           (int)rad_load_f32(src, f.ref_codes, r * K + k));
    return RAD_OK;
}

}  /* namespace */

/* ---- ref_gemm_nt_q's row hooks: these dtypes here, every other dtype the m2xfp4 hook's. */

int ref_gemm_nt_q_ggml(const RadArgs* a, RadStream s) {
    const GgmlForm* f = gg_of(a->p, a->n_p);
    return f ? gg_gemm(*f, a) : ref_gemm_nt_q_m2(a, s);
}

int ref_gemm_nt_q_ggml_shape(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const GgmlForm* f = gg_of(p, n_p);
    return f ? gg_shape(*f, p, n_p, operand, out) : ref_gemm_nt_q_m2_shape(p, n_p, operand, out);
}

int ref_layout_gemm_q_ggml(const RadParam* p, int n_p, int operand, const RadEncoding* enc,
                           const int* sel, const RadTensor* planes, int n, RadLayout* out) {
    const GgmlForm* f = gg_of(p, n_p);
    return f ? gg_layout(*f, p, n_p, operand, enc, sel, planes, n, out)
             : ref_layout_gemm_q_m2(p, n_p, operand, enc, sel, planes, n, out);
}

int ref_relayout_gemm_q_ggml(const RadParam* p, int n_p, int operand, const RadEncoding* enc,
                             const int* sel, const RadTensor* planes, int n, void* dst,
                             int64_t dst_bytes) {
    const GgmlForm* f = gg_of(p, n_p);
    return f ? gg_relayout(*f, p, n_p, operand, enc, sel, planes, n, dst, dst_bytes)
             : ref_relayout_gemm_q_m2(p, n_p, operand, enc, sel, planes, n, dst, dst_bytes);
}

int ref_unrelayout_gemm_q_ggml(const RadParam* p, int n_p, int operand, const RadEncoding* enc,
                               const int* sel, const void* src, int64_t src_bytes,
                               const RadTensor* planes, int n) {
    const GgmlForm* f = gg_of(p, n_p);
    return f ? gg_unrelayout(*f, p, n_p, operand, enc, sel, src, src_bytes, planes, n)
             : ref_unrelayout_gemm_q_m2(p, n_p, operand, enc, sel, src, src_bytes, planes, n);
}
