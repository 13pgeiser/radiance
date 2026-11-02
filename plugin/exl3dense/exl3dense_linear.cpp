/* exl3dense_linear.cpp -- the exl3_linear schema, shape hook and operand reader.
 *
 * The arithmetic is in exl3dense_linear_ref.cpp (host reference, kernels/exl3ref's order) and
 * exl3dense_linear_kernel.hip.h (device). This file holds what all three must agree on before any
 * of them runs: the schema, the 128-block geometry and the validation that turns RadArgs into
 * Exl3LinearCall.
 */
#include "exl3dense_linear.h"
#include "exl3dense_planes.h"
#include "exl3_encoding.h"
#include "rad_plugin.h"

#include <new>
#include <vector>

namespace {

#define PI(k) { k, RAD_P_INT, RAD_REQUIRED, 0 }

const RadParamSpec kParams[] = {
    PI("M"),
    PI("N"),
    PI("K"),
    { "dtype",    RAD_P_STR, RAD_REQUIRED, 0 },
    { "codebook", RAD_P_STR, RAD_REQUIRED, 0 },
    { "act",      RAD_P_STR, RAD_OPTIONAL, 0 },   /* include/exl3_abi.h v9: these rows serve "f16" */
};

#undef PI

const RadOperandSpec kOperands[] = {
    { "a",     RAD_OPD_IN,     0 },
    { "codes", RAD_OPD_WEIGHT, 0 },
    { "suh",   RAD_OPD_WEIGHT, 0 },
    { "svh",   RAD_OPD_WEIGHT, 0 },
    /* STACKED gate_up only: output rows [N/2, N) read the up half's input scales. */
    { "suh1",  RAD_OPD_WEIGHT, 1 },
    { "y",     RAD_OPD_OUT,    0 },
};

const RadOpSchema kSchema = {
    EXL3DENSE_LINEAR_OP, kParams, 6, kOperands, EXL3DENSE_L_N_OPD,
    "y[m,n] = f16(had128(sum_k f16(had128(f16(a[m,k] * s[k]))) * What[n,k])[n % 128] * svh[n]) "
    "for one canonical EXL3 linear, the trellis decoded inside the GEMM: exllamav3's rounding "
    "order (radiance's moe_exl3_gate_up step 1 and down step 1-3), fp32 accumulation over k "
    "ascending, no fused multiply-add. s is suh, or suh1 for a stacked gate_up's rows [N/2, N). "
    "`dtype` is exl3k1..k8 and must agree with the codes plane's uK dtype. N,K are this rank's "
    "slice and multiples of 128.",
};

}  /* namespace */

int exl3dense_linear_schema_count(void) { return 1; }
const RadOpSchema* exl3dense_linear_schema_at(int i) { return i == 0 ? &kSchema : nullptr; }

int exl3dense_linear_shape(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    if (!out || operand < 0 || operand >= EXL3DENSE_L_N_OPD) return RAD_E_INVAL;
    const int64_t M = rad_param_getdim(p, n_p, "M", 0);
    const int64_t N = rad_param_getdim(p, n_p, "N", 0);
    const int64_t K = rad_param_getdim(p, n_p, "K", 0);
    const int bits = exl3dense_bits_from_dtype(rad_param_gets(p, n_p, "dtype", nullptr));
    const int cb = exl3_codebook_from_name(rad_param_gets(p, n_p, "codebook", nullptr));
    if (bits < 0 || cb < 0 || M <= 0 || N <= 0 || K <= 0 || N % 128 || K % 128)
        return RAD_E_UNSUPPORTED;
    if (N > INT64_MAX / K || K > INT64_MAX / bits) return RAD_E_UNSUPPORTED;

    RadOpdDesc d{};
    d.idx_const = -1;
    d.fill = RAD_FILL_NORMAL;
    switch (operand) {
    case EXL3DENSE_L_A:
        d.dtype = RAD_F16;
        d.rank = 2;
        d.shape[0] = M;
        d.shape[1] = K;
        break;
    case EXL3DENSE_L_Y:
        d.dtype = RAD_F16;
        d.rank = 2;
        d.shape[0] = M;
        d.shape[1] = N;
        break;
    case EXL3DENSE_L_CODES:
        d.dtype = exl3dense_codes_dtype(bits);
        d.rank = 2;
        d.shape[0] = N;
        d.shape[1] = K;
        d.fill = RAD_FILL_INDEX;
        d.idx_max = (int64_t)1 << bits;
        break;
    case EXL3DENSE_L_SUH:
    case EXL3DENSE_L_SUH1:
        d.dtype = RAD_F16;
        d.rank = 2;
        d.shape[0] = 1;
        d.shape[1] = K;
        break;
    default:
        d.dtype = RAD_F16;
        d.rank = 2;
        d.shape[0] = N;
        d.shape[1] = 1;
        break;
    }
    *out = d;
    return RAD_OK;
}

int exl3dense_linear_layout(const RadParam* p, int n_p, int operand, const RadEncoding* enc,
                           const int* sel, const RadTensor* planes, int n_planes,
                           RadLayout* out) {
    (void)p; (void)n_p; (void)out;
    if (!enc || !sel || operand < 0 || operand >= EXL3DENSE_L_N_OPD) return RAD_E_INVAL;
    int bits = 0, codebook = 0, stacked = 0;
    /* "exl3" and exactly what exl3_encoding_make writes for some K, codebook and stacking. */
    if (exl3_encoding_read(enc, &bits, &codebook, &stacked) != RAD_OK) return RAD_E_DTYPE;
    /* The operand takes one plane, and it must be the plane this op reads it as: the weight is
     * declared plane by plane (<name>@<role>), so a swapped declaration would be a wrong weight. */
    static const int want[EXL3DENSE_L_N_OPD] = {
        -1, EXL3_PLANE_CODES, EXL3_PLANE_SUH, EXL3_PLANE_SVH, EXL3_PLANE_SUH1, -1
    };
    if (want[operand] >= 0 && (sel[0] != want[operand] || sel[0] >= enc->n_planes))
        return RAD_E_SHAPE;
    if (operand == EXL3DENSE_L_SUH1 && !stacked) return RAD_E_SHAPE;
    (void)planes; (void)n_planes;
    return RAD_E_UNSUPPORTED;   /* the canonical planes, read where they lie */
}

int exl3dense_linear_args(const RadArgs* a, Exl3LinearCall* out) {
    if (!a || !out || !a->t || a->n_t != EXL3DENSE_L_N_OPD) return RAD_E_INVAL;

    const int64_t M = rad_args_geti_or(a, "M", 0);
    const int64_t N = rad_args_geti_or(a, "N", 0);
    const int64_t K = rad_args_geti_or(a, "K", 0);
    const char* dts = rad_args_gets_or(a, "dtype", nullptr);
    const int bits = exl3dense_bits_from_dtype(dts);
    const int cb = exl3_codebook_from_name(rad_args_gets_or(a, "codebook", nullptr));
    if (bits < 0) return RAD_E_DTYPE;
    if (cb < 0) return RAD_E_INVAL;
    if (M <= 0 || N <= 0 || K <= 0 || N % 128 || K % 128) return RAD_E_SHAPE;
    /* Fail closed before any extent product or byte count can wrap: the parameters are caller
     * metadata, and a bogus maximum must not become a short row or a small grid. */
    if (N > INT64_MAX / K || K > INT64_MAX / bits) return RAD_E_SHAPE;
    if (M > (int64_t)65535 * EXL3DENSE_LINEAR_PREFILL_M || N / 128 > 65535 ||
        K / 128 > 0x7FFFFFFF)
        return RAD_E_SHAPE;

    const RadTensor* at   = rad_arg_in(a, EXL3DENSE_L_A);
    const RadTensor* codes = rad_arg_in(a, EXL3DENSE_L_CODES);
    const RadTensor* suh  = rad_arg_in(a, EXL3DENSE_L_SUH);
    const RadTensor* svh  = rad_arg_in(a, EXL3DENSE_L_SVH);
    const RadTensor* suh1 = rad_arg_in(a, EXL3DENSE_L_SUH1);
    const RadTensor* y    = rad_arg_in(a, EXL3DENSE_L_Y);
    if (!at || !codes || !suh || !svh || !y) return RAD_E_INVAL;

    if (codes->dtype != exl3dense_codes_dtype(bits)) return RAD_E_DTYPE;
    if (codes->rank != 2 || codes->shape[0] != N || codes->shape[1] != K) return RAD_E_SHAPE;
    if (codes->stride[1] != 1 || codes->stride[0] != K) return RAD_E_STRIDE;

    int rc = exl3dense_row_plane(suh, RAD_F16, K);
    if (rc != RAD_OK) return rc;
    rc = exl3dense_col_plane(svh, RAD_F16, N);
    if (rc != RAD_OK) return rc;
    if (suh1) {
        if (N % 256) return RAD_E_SHAPE;
        rc = exl3dense_row_plane(suh1, RAD_F16, K);
        if (rc != RAD_OK) return rc;
    }

    /* The activation: token rows of at least K f16 or bf16 elements, last axis contiguous.
     * The engine keeps the buffer's own rank (a GDN output is [tok, n_head_v, head_v] with flat
     * rows), so the row count is shape[0] and the width the product of the trailing dims --
     * rad_tensor_rows' all-but-last product is wrong for a 3-D operand. */
    if (at->dtype != RAD_F16 && at->dtype != RAD_BF16) return RAD_E_DTYPE;
    if (at->rank < 2 || at->rank > 3) return RAD_E_SHAPE;
    const int64_t Mrows = at->shape[0];
    int64_t width = 1;
    for (int i = 1; i < at->rank; ++i) {
        if (at->shape[i] <= 0) return RAD_E_SHAPE;
        if (width > INT64_MAX / at->shape[i]) return RAD_E_SHAPE;
        width *= at->shape[i];
    }
    /* The host reference is resolved at the band's upper bound (its worst case), so the `M`
     * parameter is the bound, not the step's row count: compute the rows the activation holds,
     * refusing only a buffer that cannot cover the band (the device rows get the per-step M,
     * where this is the equality the card path relies on). */
    if (Mrows <= 0 || Mrows > M || width < K) return RAD_E_SHAPE;
    if (at->stride[at->rank - 1] != 1) return RAD_E_STRIDE;
    if (at->rank == 3 && at->stride[1] != at->shape[2]) return RAD_E_STRIDE;
    if (at->stride[0] != width) return RAD_E_STRIDE;
    if (!rad_ptr_aligned(at->data, 2)) return RAD_E_ALIGN;

    /* The y buffer: the op's rows, N wide. The engine keeps the buffer's own rank (a qg output
     * is [tok, n_head, 2*head_dim] with flat rows), so the row count is shape[0] and the width
     * the product of the trailing dims. */
    if (y->rank < 2 || y->rank > 3) return RAD_E_SHAPE;
    if (y->dtype != RAD_F16 && y->dtype != RAD_BF16 && y->dtype != RAD_F32) return RAD_E_DTYPE;
    const int64_t yw = (y->rank == 3) ? y->shape[1] * y->shape[2] : y->shape[1];
    if (y->shape[0] < Mrows || yw != N) return RAD_E_SHAPE;
    if (y->stride[y->rank - 1] != 1) return RAD_E_STRIDE;
    if (y->rank == 3 && y->stride[1] != y->shape[2]) return RAD_E_STRIDE;
    if (y->stride[0] != yw) return RAD_E_STRIDE;
    if (!rad_ptr_aligned(y->data, y->dtype == RAD_F32 ? 4 : 2)) return RAD_E_ALIGN;

    out->a = at->data;
    out->a_dtype = at->dtype;
    out->a_pitch = at->stride[0];
    out->codes = (const uint8_t*)codes->data;
    out->codes_row_bytes = (K * bits) / 8;
    out->suh = (const uint16_t*)suh->data;
    out->svh = (const uint16_t*)svh->data;
    out->suh1 = suh1 ? (const uint16_t*)suh1->data : nullptr;
    out->y = (uint16_t*)y->data;
    out->y_dtype = y->dtype;
    out->M = Mrows;
    out->N = N;
    out->K = K;
    out->bits = bits;
    out->codebook = cb;
    return RAD_OK;
}

/* ================================================================== the host row's scratch */

namespace {
struct LinearScratch {
    std::vector<float> blk, xr, col;
};
}  /* namespace */

int exl3dense_linear_ref_init(const RadParam* p, int n_p, int rank, int world_size, void** out) {
    (void)rank; (void)world_size;
    if (!out) return RAD_E_INVAL;
    const int64_t N = rad_param_geti(p, n_p, "N", 0);
    const int64_t K = rad_param_geti(p, n_p, "K", 0);
    if (N <= 0 || K <= 0 || N % 128 || K % 128) return RAD_E_SHAPE;
    if (K > INT64_MAX / 128 || N > INT64_MAX / K) return RAD_E_SHAPE;
    LinearScratch* s = new (std::nothrow) LinearScratch;
    if (!s) return RAD_E_NOMEM;
    try {
        s->blk.resize((size_t)(128 * K));
        s->xr.resize((size_t)K);
        s->col.resize(128);
    } catch (...) {
        delete s;
        return RAD_E_NOMEM;
    }
    *out = s;
    return RAD_OK;
}

void exl3dense_linear_ref_fini(void* instance) { delete (LinearScratch*)instance; }

int exl3dense_linear_ref_launch(const RadArgs* a, RadStream) {
    Exl3LinearCall c{};
    int rc = exl3dense_linear_args(a, &c);
    if (rc != RAD_OK) return rc;
    LinearScratch* s = (LinearScratch*)(a ? a->instance : nullptr);
    if (!s || s->blk.size() < (size_t)(128 * c.K) || s->xr.size() < (size_t)c.K)
        return RAD_E_SCRATCH;
    return exl3dense_linear_host(&c, s->blk.data(), s->xr.data(), s->col.data());
}
