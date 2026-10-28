/* exl3dense.cpp -- the exl3_dequant_bf16 schema, shape hook and operand reader.
 *
 * The arithmetic is in exl3dense_ref.cpp (host oracle, exl3_decode.c's own order) and
 * exl3dense.hip (device). This file holds what both need to agree on before either runs: the one
 * public schema, the 128-block geometry, and the validation that turns RadArgs into Exl3DenseCall.
 * No private weight layout: the canonical codes/suh/svh planes are read as stored, so a weight
 * declaration takes each as a single-plane view (RadWeightDecl source/planes).
 */
#include "exl3dense.h"
#include "exl3dense_planes.h"
#include "rad_plugin.h"

#include <new>
#include <vector>

namespace {

#define PI(k) { k, RAD_P_INT, RAD_REQUIRED, 0 }

const RadParamSpec kParams[] = {
    PI("N"),
    PI("K"),
    { "dtype",    RAD_P_STR, RAD_REQUIRED, 0 },
    { "codebook", RAD_P_STR, RAD_REQUIRED, 0 },
};

#undef PI

const RadOperandSpec kOperands[] = {
    { "codes", RAD_OPD_WEIGHT, 0 },
    { "suh",   RAD_OPD_WEIGHT, 0 },
    { "svh",   RAD_OPD_WEIGHT, 0 },
    /* STACKED gate_up only: rows [N/2, N) read the up half's input scales. The importer has no
     * stacked EXL3 weight today, so this is normally absent. */
    { "suh1",  RAD_OPD_WEIGHT, 1 },
    { "y",     RAD_OPD_OUT,    0 },
};

const RadOpSchema kSchema = {
    EXL3DENSE_OP, kParams, 4, kOperands, EXL3DENSE_N_OPD,
    "y[n,k] = bf16(W[n,k]) for one canonical EXL3 linear: trellis codes decoded (codebook named "
    "by `codebook`, mul1's marker not a scalar), normalised 128-block Hadamard over k, x suh, "
    "normalised 128-block Hadamard over n, x svh, one RNE bf16 conversion. `dtype` is exl3k1..k8 "
    "and must agree with the codes plane's uK dtype. N,K are this rank's slice and multiples of "
    "128; suh1, when passed, is the up half of a stacked gate_up and requires N % 256 == 0.",
};

}  /* namespace */

int exl3dense_schema_count(void) { return 1; }
const RadOpSchema* exl3dense_schema_at(int i) { return i == 0 ? &kSchema : nullptr; }

int exl3dense_shape(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    if (!out || operand < 0 || operand >= EXL3DENSE_N_OPD) return RAD_E_INVAL;
    const int64_t N = rad_param_getdim(p, n_p, "N", 0);
    const int64_t K = rad_param_getdim(p, n_p, "K", 0);
    const int bits = exl3dense_bits_from_dtype(rad_param_gets(p, n_p, "dtype", nullptr));
    const int cb = exl3_codebook_from_name(rad_param_gets(p, n_p, "codebook", nullptr));
    if (bits < 0 || cb < 0 || N <= 0 || K <= 0 || N % 128 || K % 128) return RAD_E_UNSUPPORTED;
    /* Fail closed before any int64 shape product or byte count can wrap. The parameters are
     * caller metadata; a bogus maximum must not become a small allocation or a short row. */
    if (N > INT64_MAX / K || K > INT64_MAX / bits) return RAD_E_UNSUPPORTED;

    RadOpdDesc d{};
    d.idx_const = -1;
    d.fill = RAD_FILL_NORMAL;
    switch (operand) {
    case EXL3DENSE_P_CODES:
        d.dtype = exl3dense_codes_dtype(bits);
        d.rank = 2;
        d.shape[0] = N;
        d.shape[1] = K;
        d.fill = RAD_FILL_INDEX;
        d.idx_max = (int64_t)1 << bits;
        break;
    case EXL3DENSE_P_SUH:
    case EXL3DENSE_P_SUH1:
        d.dtype = RAD_F16;
        d.rank = 2;
        d.shape[0] = 1;
        d.shape[1] = K;
        break;
    case EXL3DENSE_P_SVH:
        d.dtype = RAD_F16;
        d.rank = 2;
        d.shape[0] = N;
        d.shape[1] = 1;
        break;
    default:
        d.dtype = RAD_BF16;
        d.rank = 2;
        d.shape[0] = N;
        d.shape[1] = K;
        break;
    }
    *out = d;
    return RAD_OK;
}

int exl3dense_args(const RadArgs* a, Exl3DenseCall* out) {
    if (!a || !out || !a->t || a->n_t != EXL3DENSE_N_OPD) return RAD_E_INVAL;

    const int64_t N = rad_args_geti_or(a, "N", 0);
    const int64_t K = rad_args_geti_or(a, "K", 0);
    const char* dts = rad_args_gets_or(a, "dtype", nullptr);
    const char* cbs = rad_args_gets_or(a, "codebook", nullptr);
    const int bits = exl3dense_bits_from_dtype(dts);
    const int cb = exl3_codebook_from_name(cbs);
    if (bits < 0 || !dts) return RAD_E_DTYPE;
    if (cb < 0 || !cbs) return RAD_E_INVAL;
    if (N <= 0 || K <= 0 || N % 128 || K % 128) return RAD_E_SHAPE;
    if (N > INT64_MAX / K || K > INT64_MAX / bits) return RAD_E_SHAPE;

    const RadTensor* codes = rad_arg_in(a, EXL3DENSE_P_CODES);
    const RadTensor* suh   = rad_arg_in(a, EXL3DENSE_P_SUH);
    const RadTensor* svh   = rad_arg_in(a, EXL3DENSE_P_SVH);
    const RadTensor* suh1  = rad_arg_in(a, EXL3DENSE_P_SUH1);
    const RadTensor* y     = rad_arg_in(a, EXL3DENSE_P_Y);
    /* rad_arg_in already maps a null RadTensor.data to a null pointer; restating the codes
     * pointer check keeps this reader fail-closed if that helper ever changes. */
    if (!codes || !codes->data || !suh || !svh || !y) return RAD_E_INVAL;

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

    if (!y->data || y->dtype != RAD_BF16 || y->rank != 2) return RAD_E_DTYPE;
    if (y->shape[0] != N || y->shape[1] != K) return RAD_E_SHAPE;
    if (y->stride[1] != 1 || y->stride[0] != K) return RAD_E_STRIDE;
    if (!rad_ptr_aligned(y->data, 2)) return RAD_E_ALIGN;

    out->codes = (const uint8_t*)codes->data;
    out->codes_row_bytes = (K * bits) / 8;
    out->suh = (const uint16_t*)suh->data;
    out->svh = (const uint16_t*)svh->data;
    out->suh1 = suh1 ? (const uint16_t*)suh1->data : nullptr;
    out->y = (uint16_t*)y->data;
    out->N = N;
    out->K = K;
    out->bits = bits;
    out->codebook = cb;
    return RAD_OK;
}

/* ================================================================== the host row's scratch */

namespace {
struct HostScratch {
    std::vector<float> blk;
};
}  /* namespace */

int exl3dense_ref_init(const RadParam* p, int n_p, int rank, int world_size, void** out) {
    (void)rank; (void)world_size;
    if (!out) return RAD_E_INVAL;
    const int64_t N = rad_param_geti(p, n_p, "N", 0);
    const int64_t K = rad_param_geti(p, n_p, "K", 0);
    if (N <= 0 || K <= 0 || N % 128 || K % 128) return RAD_E_SHAPE;
    if (N > INT64_MAX / K || K > (int64_t)(SIZE_MAX / (128 * sizeof(float))))
        return RAD_E_SHAPE;
    HostScratch* s = new (std::nothrow) HostScratch;
    if (!s) return RAD_E_NOMEM;
    try {
        s->blk.resize((size_t)128 * (size_t)K);
    } catch (...) {
        delete s;
        return RAD_E_NOMEM;
    }
    *out = s;
    return RAD_OK;
}

void exl3dense_ref_fini(void* instance) { delete (HostScratch*)instance; }

int exl3dense_ref_launch(const RadArgs* a, RadStream) {
    Exl3DenseCall c{};
    int rc = exl3dense_args(a, &c);
    if (rc != RAD_OK) return rc;
    HostScratch* s = (HostScratch*)(a ? a->instance : nullptr);
    if (!s || s->blk.size() < (size_t)128 * (size_t)c.K) return RAD_E_SCRATCH;
    return exl3dense_decode_host(&c, s->blk.data());
}
