/* ref_nvfp4.cpp -- gemm_nt_q at dtype nvfp4a16: native NVFP4 (e2m1 codes, e4m3 scale per 16,
 * f32 global per tensor). ModelOpt's W4A16_NVFP4. W4A16: bf16 activations, NVFP4 weights.
 *
 * Weight planes: codes FP4E2M1 [1,1] (two/byte, even k low nibble), scale F8E4M3 [1,16],
 * scale.1 F32 [0,0]. Decode: w[n,k] = e2m1(code) * (e4m3(scale[n,k/16]) * global).
 * f32 accumulate, bf16 output.
 *
 * Hook chain: nvfp4a16 here, every other dtype delegates to ref_gemm_nt_q_m2.
 */
#include <algorithm>
#include <cstring>
#include <cmath>
#include <vector>
#include "ref_common.h"
#include "ref_gemm.h"
#include "ref_ops.h"
#include "ref_planes.h"
/* Forward declarations for the m2xfp4 hooks (ref_m2xfp4.cpp). */
int ref_gemm_nt_q_m2(const RadArgs*, RadStream);
int ref_layout_gemm_q_m2(const RadParam*, int, int, const RadEncoding*, const int*,
                         const RadTensor*, int, RadLayout*);
int ref_relayout_gemm_q_m2(const RadParam*, int, int, const RadEncoding*, const int*,
                           const RadTensor*, int, void*, int64_t);
int ref_unrelayout_gemm_q_m2(const RadParam*, int, int, const RadEncoding*, const int*,
                             const void*, int64_t, const RadTensor*, int);
int ref_gemm_nt_q_m2_shape(const RadParam*, int, int, RadOpdDesc*);
using namespace ref;
namespace {

/* Check the encoding matches NVFP4: affine, codes FP4E2M1 [1,1], scale F8E4M3 [1,16],
 * scale.1 F32 [0,0]. */
bool nv_enc_planes(const RadEncoding* enc) {
    if (!enc) return false;
    if (std::strncmp(enc->scheme, "affine", RAD_ENC_STR) != 0) return false;
    const RadEncPlane* cd = rad_enc_plane(enc, "codes");
    const RadEncPlane* sc = rad_enc_plane(enc, "scale");
    const RadEncPlane* g  = rad_enc_plane(enc, "scale.1");
    if (!cd || cd->kind != RAD_PLANE_TILED || cd->dtype != RAD_FP4E2M1 ||
        cd->block[0] != 1 || cd->block[1] != 1)
        return false;
    if (!sc || sc->kind != RAD_PLANE_TILED || sc->dtype != RAD_F8E4M3 ||
        sc->block[0] != 1 || sc->block[1] != 16)
        return false;
    if (!g || g->kind != RAD_PLANE_TILED || g->dtype != RAD_F32 ||
        g->block[0] != 0 || g->block[1] != 0)
        return false;
    return true;
}

/* NVFP4 GEMM: C[M,N] = A[M,K](bf16) * B[N,K](nvfp4)^T, f32 acc, bf16 out.
 * t[0]=A bf16, t[2]=B codes U8 [N*K/2], t[3]=bs e4m3 [N,K/16], t[4]=Y, t[6]=global f32
 * (the b_ref slot; a_sum at t[5] is refused). */
int nv_gemm(const RadArgs* a) {
    if (a->n_t < 7) return RAD_E_INVAL;
    const RadTensor* A  = &a->t[0], *B = &a->t[2], *Y = &a->t[4];
    const RadTensor* bs = t_in(a, 3);
    if (!A->data || !B->data || !Y->data) return RAD_E_INVAL;
    if (A->dtype != RAD_BF16) return RAD_E_DTYPE;
    if (B->dtype != RAD_U8 || B->rank != 1) return RAD_E_DTYPE;
    if (!bs || bs->dtype != RAD_F8E4M3) return RAD_E_DTYPE;
    if (t_in(a, 5)) return RAD_E_UNSUPPORTED;            /* a_sum belongs to the asym grids */

    const int64_t K = p_int(a, "K", 0), N = p_int(a, "N", 0);
    if (K <= 0 || K % 16 || N <= 0) return RAD_E_SHAPE;
    const int64_t M = numel(Y) / N;
    if (M <= 0) return RAD_E_SHAPE;

    const int64_t kb   = K / 16;
    const int64_t brs  = row_stride(bs, kb);
    const int64_t ars  = row_stride(A, K);
    const int64_t acs  = laststride(A);
    const int64_t ys_r = row_stride(Y, N);
    const int64_t ys_c = laststride(Y);

    float global = 1.0f;
    const RadTensor* gs = t_in(a, 6);
    if (gs && gs->data && gs->dtype == RAD_F32)
        std::memcpy(&global, gs->data, 4);

    REF_PAR_FOR(N)
    for (int64_t n = 0; n < N; ++n) {
        const uint8_t* codes = (const uint8_t*)B->data + n * (K / 2);
        const uint8_t* sc    = (const uint8_t*)bs->data + n * brs;
        std::vector<float> w((size_t)K);
        for (int64_t k = 0; k < K; ++k) {
            const uint8_t cb  = codes[k >> 1];
            const int    code = (int)((cb >> ((k & 1) << 2)) & 0xF);
            w[(size_t)k] = mxfp4_elem_to_f32(code) * (fp8e4m3_to_f32(sc[k >> 4]) * global);
        }
        for (int64_t m = 0; m < M; ++m) {
            float acc = 0.f;
            const uint8_t* arow = (const uint8_t*)A->data + (size_t)m * ars * acs * 2;
            for (int64_t k = 0; k < K; ++k)
                acc += w[(size_t)k] * bf16_to_f32(*(const uint16_t*)(arow + k * acs * 2));
            *(uint16_t*)((uint8_t*)Y->data + (size_t)(m * ys_r + n * ys_c) * 2) = f32_to_bf16(acc);
        }
    }
    return RAD_OK;
}

int nv_shape(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t N = rad_param_geti(p, n_p, "N", 0), K = rad_param_geti(p, n_p, "K", 0);
    if (rad_param_geti(p, n_p, "group", 0) != 16 || N <= 0 || K <= 0 || K % 16)
        return RAD_E_UNSUPPORTED;
    /* The fp8a16 form (a bf16 activation with no scale) is this row's activation side; the
     * weight operands below are the NVFP4 codes, the e4m3 scale and the f32 global. */
    std::vector<RadParam> q(p, p + n_p);
    for (RadParam& r : q)
        if (r.key && std::strcmp(r.key, "dtype") == 0) r.sval = "fp8a16";
    int rc = ref_gemm_nt_q_shape(q.data(), n_p, operand, out);
    if (rc != RAD_OK) return rc;
    if (operand == 2) {
        out->dtype = RAD_U8; out->rank = 1;
        out->shape[0] = N * (K / 2); out->shape[1] = 0;
        return RAD_OK;
    }
    if (operand == 3) {
        out->dtype = RAD_F8E4M3; out->rank = 2;
        out->shape[0] = N; out->shape[1] = K / 16;
        return RAD_OK;
    }
    if (operand == 6) {
        out->flags = 0;  /* the fp8a16 base leaves b_ref absent */
        out->dtype = RAD_F32; out->rank = 1;
        out->shape[0] = 1;
        return RAD_OK;
    }
    return RAD_OK;
}

int nv_layout(const RadParam* p, int n_p, int operand, const RadEncoding* enc,
              const int* sel, const RadTensor* planes, int n, RadLayout* out) {
    const int64_t N = rad_param_geti(p, n_p, "N", 0), K = rad_param_geti(p, n_p, "K", 0);
    if (!nv_enc_planes(enc) || rad_param_geti(p, n_p, "group", 0) != 16 || N <= 0 || K <= 0 || K % 16)
        return RAD_E_DTYPE;
    if (operand == 2) {
        if (n != 1 || sel[0] < 0 || sel[0] >= enc->n_planes ||
            std::strncmp(enc->plane[sel[0]].role, "codes", RAD_ENC_STR) != 0)
            return RAD_E_DTYPE;
        if (planes[0].shape[0] != N || planes[0].shape[1] != K) return RAD_E_SHAPE;
        out->tag = "nv.codes"; out->dtype = RAD_U8; out->rank = 1;
        out->shape[0] = N * (K / 2); out->align = 0; out->bytes = out->shape[0];
        return RAD_OK;
    }
    if (operand == 3) {
        if (n != 1 || sel[0] < 0 || sel[0] >= enc->n_planes ||
            std::strncmp(enc->plane[sel[0]].role, "scale", RAD_ENC_STR) != 0)
            return RAD_E_DTYPE;
        return RAD_E_UNSUPPORTED;  /* stored as it is */
    }
    if (operand == 6) {
        if (n != 1 || sel[0] < 0 || sel[0] >= enc->n_planes ||
            std::strncmp(enc->plane[sel[0]].role, "scale.1", RAD_ENC_STR) != 0)
            return RAD_E_DTYPE;
        out->tag = "nv.global"; out->dtype = RAD_F32; out->rank = 1;
        out->shape[0] = 1; out->align = 4; out->bytes = 4;
        return RAD_OK;
    }
    return RAD_E_UNSUPPORTED;
}

int nv_relayout(const RadParam* p, int n_p, int operand, const RadEncoding* enc,
                const int* sel, const RadTensor* planes, int n, void* dst, int64_t dst_bytes) {
    RadLayout lay{};
    int st = nv_layout(p, n_p, operand, enc, sel, planes, n, &lay);
    if (st != RAD_OK) return st;
    if (dst_bytes != lay.bytes) return RAD_E_SHAPE;
    uint8_t* d = (uint8_t*)dst;
    for (int i = 0; i < n; ++i) {
        int64_t b = rad_dtype_bytes(planes[i].dtype, numel(&planes[i]));
        std::memcpy(d, planes[i].data, (size_t)b);
        d += b;
    }
    return RAD_OK;
}

int nv_unrelayout(const RadParam* p, int n_p, int operand, const RadEncoding* enc,
                  const void* src, int64_t src_bytes, const RadTensor* planes, int n) {
    const int sel0[1] = { 0 };
    RadLayout lay{};
    int st = nv_layout(p, n_p, operand, enc, sel0, planes, n, &lay);
    if (st != RAD_OK) return st;
    if (src_bytes != lay.bytes) return RAD_E_SHAPE;
    const uint8_t* s = (const uint8_t*)src;
    for (int i = 0; i < n; ++i) {
        int64_t b = rad_dtype_bytes(planes[i].dtype, numel(&planes[i]));
        std::memcpy(planes[i].data, s, (size_t)b);
        s += b;
    }
    return RAD_OK;
}

}  /* namespace */

/* ---- gemm_nt_q row hooks: nvfp4a16 here, every other dtype delegates to m2xfp4. */
static bool is_nvfp4a16(const RadParam* p, int n_p) {
    const char* dt = rad_param_gets(p, n_p, "dtype", nullptr);
    return dt && std::strcmp(dt, "nvfp4a16") == 0;
}

int ref_gemm_nt_q_nv(const RadArgs* a, RadStream s) {
    return is_nvfp4a16(a->p, a->n_p) ? nv_gemm(a) : ref_gemm_nt_q_m2(a, s);
}
REF_SHAPE_FN(ref_gemm_nt_q_nv);
int ref_layout_gemm_q_nv(const RadParam* p, int n_p, int operand, const RadEncoding* enc,
                         const int* sel, const RadTensor* planes, int n, RadLayout* out) {
    return is_nvfp4a16(p, n_p) ? nv_layout(p, n_p, operand, enc, sel, planes, n, out)
                               : ref_layout_gemm_q_m2(p, n_p, operand, enc, sel, planes, n, out);
}
int ref_relayout_gemm_q_nv(const RadParam* p, int n_p, int operand, const RadEncoding* enc,
                           const int* sel, const RadTensor* planes, int n, void* dst,
                           int64_t dst_bytes) {
    return is_nvfp4a16(p, n_p) ? nv_relayout(p, n_p, operand, enc, sel, planes, n, dst, dst_bytes)
                               : ref_relayout_gemm_q_m2(p, n_p, operand, enc, sel, planes, n, dst,
                                                        dst_bytes);
}
int ref_unrelayout_gemm_q_nv(const RadParam* p, int n_p, int operand, const RadEncoding* enc,
                             const int* sel, const void* src, int64_t src_bytes, const RadTensor* planes, int n) {
    return is_nvfp4a16(p, n_p) ? nv_unrelayout(p, n_p, operand, enc, src, src_bytes, planes, n)
                               : ref_unrelayout_gemm_q_m2(p, n_p, operand, enc, sel, src, src_bytes,
                                                          planes, n);
}
int ref_gemm_nt_q_nv_shape(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    return is_nvfp4a16(p, n_p) ? nv_shape(p, n_p, operand, out)
                               : ref_gemm_nt_q_m2_shape(p, n_p, operand, out);
}
