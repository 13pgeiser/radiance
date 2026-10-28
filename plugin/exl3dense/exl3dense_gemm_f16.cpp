/* exl3dense_gemm_f16.cpp -- the exl3dense_gemm_f16 schema, shape hook, operand reader and host
 * reference.
 *
 * One f16 weight [N, K] times one bf16 activation matrix view [rows, K], fp32 accumulation over k
 * ascending, no fused multiply-add -- the arithmetic of exl3dense_linear_ref.cpp's GEMM with the
 * trellis and the two rotations removed, because this weight is not EXL3: it is a plain F16 tensor
 * the engine's own gemm_nt cannot be handed.
 *
 * M is a CAPACITY like every banded op's row count: the geometry is frozen at the band's upper
 * bound and the row count comes from the operands.
 */
#include "exl3dense_gemm_f16.h"
#include "rad_plugin.h"

namespace {

#define PI(k) { k, RAD_P_INT, RAD_REQUIRED, 0 }

const RadParamSpec kParams[] = {
    /* A band's upper bound, not this step's row count (rad_abi.h RAD_PROLE_CAPACITY). */
    { "M", RAD_P_INT, RAD_REQUIRED, RAD_PROLE_CAPACITY },
    PI("N"),
    PI("K"),
};

#undef PI

const RadOperandSpec kOperands[] = {
    { "a", RAD_OPD_IN,     0 },
    /* A plain f16 tensor of the container, read where it lies: no layout hook, so no stored form. */
    { "w", RAD_OPD_WEIGHT, 0 },
    { "y", RAD_OPD_OUT,    0 },
};

const RadOpSchema kSchema = {
    EXL3DENSE_GEMM_F16_OP, kParams, 3, kOperands, EXL3DENSE_G_N_OPD,
    "y[m,n] = f16-rne(sum over k ascending of float(a[m,k]) * float(w[n,k])): one plain f16 weight "
    "times a bf16 activation, fp32 accumulation and no fused multiply-add, one bf16 RNE store "
    "(the exact f32 value when y is f32). `w` is read as f16 whatever the engine would assume from "
    "the graph's dtype. `M` is the band's capacity (the rows come from the operands); N and K need "
    "no alignment.",
};

}  /* namespace */

int exl3dense_gemm_f16_schema_count(void) { return 1; }
const RadOpSchema* exl3dense_gemm_f16_schema_at(int i) { return i == 0 ? &kSchema : nullptr; }

int exl3dense_gemm_f16_shape(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    if (!out || operand < 0 || operand >= EXL3DENSE_G_N_OPD) return RAD_E_INVAL;
    const int64_t M = rad_param_getdim(p, n_p, "M", 0);
    const int64_t N = rad_param_getdim(p, n_p, "N", 0);
    const int64_t K = rad_param_getdim(p, n_p, "K", 0);
    if (M <= 0 || N <= 0 || K <= 0) return RAD_E_UNSUPPORTED;

    RadOpdDesc d{};
    d.idx_const = -1;
    d.fill = RAD_FILL_NORMAL;
    d.rank = 2;
    switch (operand) {
    case EXL3DENSE_G_A:
        /* Radiance's activations are bf16, the dtype every other op of the graph reads. */
        d.dtype = RAD_BF16;
        d.shape[0] = M;
        d.shape[1] = K;
        break;
    case EXL3DENSE_G_W:
        d.dtype = RAD_F16;
        d.shape[0] = N;
        d.shape[1] = K;
        break;
    default:
        /* The graph's activations are bf16; a caller that wants the unrounded result passes f32. */
        d.dtype = RAD_BF16;
        d.shape[0] = M;
        d.shape[1] = N;
        break;
    }
    *out = d;
    return RAD_OK;
}

int exl3dense_gemm_f16_args(const RadArgs* a, Exl3GemmF16Call* out) {
    if (!a || !out || !a->t || a->n_t != EXL3DENSE_G_N_OPD) return RAD_E_INVAL;

    const int64_t M_cap = rad_args_geti_or(a, "M", 0);
    const int64_t N = rad_args_geti_or(a, "N", 0);
    const int64_t K = rad_args_geti_or(a, "K", 0);
    if (M_cap <= 0 || N <= 0 || K <= 0) return RAD_E_SHAPE;
    if (M_cap > 65535) return RAD_E_SHAPE;                      /* the device grid's reach */

    const RadTensor* at = rad_arg_in(a, EXL3DENSE_G_A);
    const RadTensor* w  = rad_arg_in(a, EXL3DENSE_G_W);
    const RadTensor* y  = rad_arg_in(a, EXL3DENSE_G_Y);
    if (!at || !w || !y) return RAD_E_INVAL;

    /* The activation: a MATRIX VIEW like exl3dense_linear's `a` -- this step's rows from axis 0, the
     * row pitch from stride[0], the trailing axes contiguous. bf16 only: that is the graph's
     * activation dtype, and it is the half of the engine's gemm_nt mismatch this op exists for. */
    if (at->dtype != RAD_BF16) return RAD_E_DTYPE;
    if (at->rank < 2) return RAD_E_SHAPE;
    const int64_t rows = (int64_t)at->shape[0];
    const int64_t a_pitch = at->stride[0];
    if (rows <= 0 || rows > M_cap) return RAD_E_SHAPE;
    if (at->stride[at->rank - 1] != 1) return RAD_E_STRIDE;
    if (a_pitch < K) return RAD_E_SHAPE;
    if (!rad_ptr_aligned(at->data, 2)) return RAD_E_ALIGN;

    /* The weight: f16 [N, K], dense rows -- it is read as f16 by these bytes, not as the dtype the
     * engine would assume from the graph. */
    if (w->dtype != RAD_F16) return RAD_E_DTYPE;
    if (w->rank != 2 || w->shape[0] != N || w->shape[1] != K) return RAD_E_SHAPE;
    if (w->stride[1] != 1 || w->stride[0] != K) return RAD_E_STRIDE;
    if (!rad_ptr_aligned(w->data, 2)) return RAD_E_ALIGN;

    /* The destination: bf16 or f32, a matrix view at y[m * y_pitch + n], one dense row of N per
     * row (the trailing axes flatten to N contiguously, so a rank-3 destination works). */
    if (y->dtype != RAD_BF16 && y->dtype != RAD_F32) return RAD_E_DTYPE;
    if (y->rank < 2 || y->shape[0] != rows) return RAD_E_SHAPE;
    int64_t y_cols = 1;
    for (uint32_t d = 1; d < y->rank; ++d) y_cols *= y->shape[d];
    if (y_cols != N) return RAD_E_SHAPE;
    if (y->stride[y->rank - 1] != 1) return RAD_E_STRIDE;
    {
        int64_t run = 1;
        for (uint32_t d = y->rank; d-- > 1;) {
            if (y->stride[d] != run) return RAD_E_STRIDE;
            run *= y->shape[d];
        }
    }
    if (y->stride[0] < N) return RAD_E_STRIDE;
    if (!rad_ptr_aligned(y->data, y->dtype == RAD_F32 ? 4 : 2)) return RAD_E_ALIGN;

    out->a = (const uint16_t*)at->data;
    out->a_pitch = a_pitch;
    out->w = (const uint16_t*)w->data;
    out->y = y->data;
    out->y_f32 = y->dtype == RAD_F32;
    out->y_pitch = y->stride[0];
    out->rows = rows;
    out->N = N;
    out->K = K;
    return RAD_OK;
}

int exl3dense_gemm_f16_host(const Exl3GemmF16Call* c) {
    if (!c || !c->a || !c->w || !c->y) return RAD_E_INVAL;
    if (c->rows <= 0 || c->N <= 0 || c->K <= 0 || c->a_pitch < c->K || c->y_pitch < c->N)
        return RAD_E_SHAPE;
    for (int64_t m = 0; m < c->rows; ++m) {
        const uint16_t* arow = c->a + m * c->a_pitch;
        for (int64_t n = 0; n < c->N; ++n) {
            const uint16_t* wrow = c->w + n * c->K;
            float s = 0.0f;
            for (int64_t k = 0; k < c->K; ++k)
                s = s + rad_bf16_to_f32(arow[k]) * rad_f16_to_f32(wrow[k]);
            const int64_t at = m * c->y_pitch + n;
            if (c->y_f32) ((float*)c->y)[at] = s;
            else          ((uint16_t*)c->y)[at] = rad_f32_to_bf16(s);
        }
    }
    return RAD_OK;
}

int exl3dense_gemm_f16_ref_launch(const RadArgs* a, RadStream) {
    Exl3GemmF16Call c{};
    const int rc = exl3dense_gemm_f16_args(a, &c);
    return rc == RAD_OK ? exl3dense_gemm_f16_host(&c) : rc;
}
