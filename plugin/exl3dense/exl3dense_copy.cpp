/* exl3dense_copy.cpp -- the exl3dense_copy_cols schema, shape hook, operand reader and host
 * reference.
 *
 * One bf16 block into a column window of a wider buffer. Nothing here rounds, decodes or orders
 * anything: the arithmetic question does not arise, and this op is deliberately outside the
 * accuracy discussion (it moves bytes).
 *
 * M is a CAPACITY like every banded op's row count: the geometry is frozen at the band's upper
 * bound and the row count comes from the source operand.
 */
#include "exl3dense_copy.h"
#include "rad_plugin.h"

#include <string.h>

namespace {

#define PI(k) { k, RAD_P_INT, RAD_REQUIRED, 0 }

const RadParamSpec kParams[] = {
    /* A band's upper bound, not this step's row count (rad_abi.h RAD_PROLE_CAPACITY). */
    { "M", RAD_P_INT, RAD_REQUIRED, RAD_PROLE_CAPACITY },
    PI("N"),
    PI("dst_pitch"),
    PI("dst_col"),
};

#undef PI

const RadOperandSpec kOperands[] = {
    { "src", RAD_OPD_IN,  0 },
    /* The wider buffer's column window: arrived at as a view, written where it lies. */
    { "y",   RAD_OPD_OUT, 0 },
};

const RadOpSchema kSchema = {
    EXL3DENSE_COPY_OP, kParams, 4, kOperands, EXL3DENSE_C_N_OPD,
    "y[m * dst_pitch + dst_col + n] = src[m * N + n] for m < rows, n < N: one contiguous bf16 block "
    "into a column window of a wider buffer, every other column untouched. `dst_pitch` is the "
    "destination's row pitch (it must equal the y operand's), `dst_col` the window's first column, "
    "and `M` the band's capacity (the rows come from the operands).",
};

}  /* namespace */

int exl3dense_copy_schema_count(void) { return 1; }
const RadOpSchema* exl3dense_copy_schema_at(int i) { return i == 0 ? &kSchema : nullptr; }

int exl3dense_copy_shape(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    if (!out || operand < 0 || operand >= EXL3DENSE_C_N_OPD) return RAD_E_INVAL;
    const int64_t M = rad_param_getdim(p, n_p, "M", 0);          /* the band's bound */
    const int64_t N = rad_param_getdim(p, n_p, "N", 0);
    const int64_t pitch = rad_param_getdim(p, n_p, "dst_pitch", 0);
    const int64_t col = rad_param_getdim(p, n_p, "dst_col", -1);
    if (M <= 0 || N <= 0 || pitch <= 0 || col < 0 || col + N > pitch) return RAD_E_UNSUPPORTED;

    RadOpdDesc d{};
    d.idx_const = -1;
    d.fill = RAD_FILL_NORMAL;
    d.dtype = RAD_BF16;
    d.rank = 2;
    d.shape[0] = M;
    /* The source is the block; the destination is the buffer that holds the window, i.e. its rows
     * are `dst_pitch` wide (a description has no column offset). */
    d.shape[1] = operand == EXL3DENSE_C_SRC ? N : pitch;
    *out = d;
    return RAD_OK;
}

int exl3dense_copy_args(const RadArgs* a, Exl3CopyCall* out) {
    if (!a || !out || !a->t || a->n_t != EXL3DENSE_C_N_OPD) return RAD_E_INVAL;

    /* As for every banded op: M is the band's bound, the rows come from the operands. */
    const int64_t M_cap = rad_args_geti_or(a, "M", 0);
    const int64_t N = rad_args_geti_or(a, "N", 0);
    const int64_t dst_pitch = rad_args_geti_or(a, "dst_pitch", -1);
    const int64_t dst_col = rad_args_geti_or(a, "dst_col", -1);
    if (M_cap <= 0 || N <= 0) return RAD_E_SHAPE;
    if (dst_pitch <= 0 || dst_col < 0) return RAD_E_SHAPE;      /* absent or negative pitch/column */
    if (dst_col + N > dst_pitch) return RAD_E_SHAPE;            /* the window does not fit */
    if (M_cap > 65535) return RAD_E_SHAPE;                      /* the device grid's reach */

    const RadTensor* src = rad_arg_in(a, EXL3DENSE_C_SRC);
    const RadTensor* y   = rad_arg_in(a, EXL3DENSE_C_Y);
    if (!src || !y) return RAD_E_INVAL;

    /* The source: this step's rows, N a row, contiguous. */
    if ((src->dtype != RAD_BF16 && src->dtype != RAD_F32) || y->dtype != RAD_BF16)
        return RAD_E_DTYPE;
    if (src->rank != 2) return RAD_E_SHAPE;
    const int64_t rows = rad_tensor_rows(src);
    if (rows <= 0 || rows > M_cap) return RAD_E_SHAPE;
    if (rad_tensor_lastdim(src) != N) return RAD_E_SHAPE;
    if (src->stride[1] != 1 || src->stride[0] != N) return RAD_E_STRIDE;
    if (!rad_ptr_aligned(src->data, 2)) return RAD_E_ALIGN;

    /* The destination: the column view. Its pitch is the operand's, not an assumption, and it has
     * to be the one the geometry declares; shape[1] is the view's and is not required to be N. */
    if (y->rank != 2) return RAD_E_SHAPE;
    if (y->stride[1] != 1) return RAD_E_STRIDE;
    const int64_t pitch = rad_tensor_row_pitch(y);
    if (pitch <= 0) return RAD_E_SHAPE;
    if (pitch != dst_pitch) return RAD_E_SHAPE;
    if (dst_col + N > pitch) return RAD_E_SHAPE;
    if (rad_tensor_rows(y) < rows) return RAD_E_SHAPE;
    if (rad_tensor_lastdim(y) < dst_col + N) return RAD_E_SHAPE;
    if (!rad_ptr_aligned(y->data, 2)) return RAD_E_ALIGN;

    out->src = src->data;
    out->src_f32 = src->dtype == RAD_F32;
    out->src_pitch = src->stride[0];
    out->y = (uint16_t*)y->data;
    out->dst_pitch = pitch;
    out->dst_col = dst_col;
    out->rows = rows;
    out->N = N;
    return RAD_OK;
}

int exl3dense_copy_host(const Exl3CopyCall* c) {
    if (!c || !c->src || !c->y) return RAD_E_INVAL;
    if (c->rows <= 0 || c->N <= 0 || c->dst_pitch <= 0 || c->dst_col < 0 ||
        c->dst_col + c->N > c->dst_pitch)
        return RAD_E_SHAPE;
    for (int64_t m = 0; m < c->rows; ++m)
        if (c->src_f32) {
            const float* s32 = (const float*)c->src + m * c->src_pitch;
            uint16_t* dst = c->y + m * c->dst_pitch + c->dst_col;
            for (int64_t n = 0; n < c->N; ++n) dst[n] = rad_f32_to_bf16(s32[n]);
        } else {
            memcpy(c->y + m * c->dst_pitch + c->dst_col,
                   (const uint16_t*)c->src + m * c->src_pitch,
                   (size_t)c->N * sizeof(uint16_t));
        }
    return RAD_OK;
}

int exl3dense_copy_ref_launch(const RadArgs* a, RadStream) {
    Exl3CopyCall c{};
    const int rc = exl3dense_copy_args(a, &c);
    return rc == RAD_OK ? exl3dense_copy_host(&c) : rc;
}
