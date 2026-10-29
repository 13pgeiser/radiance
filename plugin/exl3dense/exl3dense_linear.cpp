/* exl3dense_linear.cpp -- the exl3_dense schema, shape hook, layout hook and operand reader.
 *
 * The arithmetic is in exl3dense_linear_ref.cpp (host reference, kernels/exl3ref's order) and
 * exl3dense_linear_kernel.hip.h (device). This file holds what all three must agree on before any
 * of them runs: the schema, the 128-block geometry, the plane form and the validation that turns
 * RadArgs into Exl3LinearCall.
 *
 * The op takes the weight as THREE weight operands, one plane each -- codes, suh, svh. Codes and svh
 * answer RAD_OK with a layout of THIS RANK's dense rows of the plane, and relayout/unrelayout move
 * those rows; a tensor-parallel shard (a row cut, or a cut of each declared row part) is exactly
 * such a slice, and a stored form that is not the container's is one the loader must materialise
 * rather than map. suh answers RAD_E_UNSUPPORTED: it is one f16 a column, one row, which neither a
 * row nor a column shard cuts, so it stays readable where it lies. The hook refuses by name
 * (RAD_E_DTYPE) any encoding or plane this op does not read, including a declaration that takes
 * several planes as one operand.
 */
#include "exl3dense_linear.h"
#include "exl3dense_planes.h"
#include "exl3_encoding.h"
#include "rad_plugin.h"
#include "exl3dense_rec.h"

#include <new>
#include <stdio.h>
#include <string.h>
#include <vector>

namespace {

#define PI(k) { k, RAD_P_INT, RAD_REQUIRED, 0 }

const RadParamSpec kParams[] = {
    /* M is the band's CAPACITY, not this step's row count: the geometry is frozen at the band's
     * upper bound and the launch reads the rows off its operands (rad_abi.h RAD_PROLE_CAPACITY). */
    { "M", RAD_P_INT, RAD_REQUIRED, RAD_PROLE_CAPACITY },
    PI("N"),
    PI("K"),
    { "dtype",    RAD_P_STR, RAD_REQUIRED, 0 },
    { "codebook", RAD_P_STR, RAD_REQUIRED, 0 },
};

#undef PI

const RadOperandSpec kOperands[] = {
    { "a",     RAD_OPD_IN,     0 },
    /* One plane each, read where they lie (the layout hook answers RAD_E_UNSUPPORTED). */
    { "codes", RAD_OPD_WEIGHT, 0 },
    { "suh",   RAD_OPD_WEIGHT, 0 },
    { "svh",   RAD_OPD_WEIGHT, 0 },
    { "y",     RAD_OPD_OUT,    0 },
};

const RadOpSchema kSchema = {
    EXL3DENSE_LINEAR_OP, kParams, 5, kOperands, EXL3DENSE_L_N_OPD,
    "y[m,n] = f16(had128(sum_k f16(had128(f16(a[m,k] * suh[k]))) * What[n,k])[n % 128] * svh[n]) "
    "for one canonical EXL3 linear, the trellis decoded inside the GEMM: exllamav3's rounding "
    "order (radiance's moe_exl3_gate_up step 1 and down step 1-3), fp32 accumulation over k "
    "ascending, no fused multiply-add. `codes`, `suh` and `svh` are the weight's three canonical "
    "planes, one operand each, read where the container stores them. `dtype` is the codes' K as "
    "exl3k2..k8 or u2..u8 and must agree with the codes plane. N,K are this rank's slice and "
    "multiples of 128.",
};

/* The plane each weight operand reads: its role, its dtype and its block (0 = the whole extent).
 * The canonical EXL3 encoding is codes uK TILED [1x1], suh f16 TILED [*x1], svh f16 TILED [1x*]. */
/* The stored form of the planes a shard can cut: this rank's rows, dense, unchanged bytes. */
const char kSliceTag[] = "exl3dense.slice";
/* The codes operand's stored form: the same rows under a plugin-private dtype (exl3dense_linear.h),
 * so the core cannot read the weight where it lies and has to materialise it. */
const char kTrellisTag[] = "exl3dense.record";   /* exllamav3's tile-stream record (exl3dense_rec.h) */

/* The dense bytes of a plane's rows: rows * ceil(cols * bits / 8). */
int64_t plane_row_bytes(const RadTensor& t) { return rad_dtype_bytes(t.dtype, t.shape[1]); }
int64_t plane_dense_bytes(const RadTensor& t) { return t.shape[0] * plane_row_bytes(t); }

bool plane_matches(const RadEncPlane& p, int operand, int bits) {
    if (p.kind != RAD_PLANE_TILED) return false;
    switch (operand) {
    case EXL3DENSE_L_CODES:
        return strncmp(p.role, "codes", RAD_ENC_STR) == 0 &&
               p.dtype == exl3dense_codes_dtype(bits) && p.block[0] == 1 && p.block[1] == 1;
    case EXL3DENSE_L_SUH:
        return strncmp(p.role, "suh", RAD_ENC_STR) == 0 && p.dtype == RAD_F16 &&
               p.block[0] == 0 && p.block[1] == 1;
    case EXL3DENSE_L_SVH:
        return strncmp(p.role, "svh", RAD_ENC_STR) == 0 && p.dtype == RAD_F16 &&
               p.block[0] == 1 && p.block[1] == 0;
    default:
        return false;
    }
}

/* The encoding's scheme, rotation and codebook: "exl3" and "<codebook>/h128" for the codebook the
 * geometry names. Read semantically rather than with exl3_encoding_read(), whose answer is a memcmp
 * against exl3_encoding_make's bytes (an unrelated byte a reader leaves set would refuse a right
 * weight). RAD_OK, or RAD_E_DTYPE. */
int encoding_ok(const RadEncoding* enc, const char* want_cb, int* bits_out) {
    if (!enc || !rad_enc_is(enc, EXL3_SCHEME)) return RAD_E_DTYPE;
    const char* slash = (const char*)memchr(enc->transform, '/', RAD_ENC_STR);
    if (!slash) return RAD_E_DTYPE;
    const size_t n = (size_t)(slash - enc->transform);
    char cbn[RAD_ENC_STR];
    if (n == 0 || n >= sizeof cbn) return RAD_E_DTYPE;
    memcpy(cbn, enc->transform, n);
    cbn[n] = 0;
    if (strcmp(slash + 1, EXL3_ROTATION) != 0) return RAD_E_DTYPE;
    const int cb = exl3_codebook_from_name(cbn);
    const int want = exl3_codebook_from_name(want_cb);
    if (cb < 0 || want < 0 || cb != want) return RAD_E_DTYPE;
    /* A stacked gate_up's upper half is decoded with another input scale, and this op has no
     * operand for it. Refused rather than decoded with the wrong half's. */
    if (rad_enc_find(enc, "suh.1") >= 0) return RAD_E_DTYPE;
    const int ci = rad_enc_find(enc, "codes");
    const int bits = ci >= 0 ? exl3_bits_of_dtype(enc->plane[ci].dtype) : -1;
    if (bits < 2) return RAD_E_DTYPE;
    if (bits_out) *bits_out = bits;
    return RAD_OK;
}

}  /* namespace */

int exl3dense_linear_schema_count(void) { return 1; }
const RadOpSchema* exl3dense_linear_schema_at(int i) { return i == 0 ? &kSchema : nullptr; }

int exl3dense_linear_shape(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    if (!out || operand < 0 || operand >= EXL3DENSE_L_N_OPD) return RAD_E_INVAL;
    const int64_t M = rad_param_getdim(p, n_p, "M", 0);
    const int64_t N = rad_param_getdim(p, n_p, "N", 0);
    const int64_t K = rad_param_getdim(p, n_p, "K", 0);
    const int bits = exl3dense_bits_from_param(rad_param_gets(p, n_p, "dtype", nullptr));
    const int cb = exl3_codebook_from_name(rad_param_gets(p, n_p, "codebook", nullptr));
    if (bits < 0 || cb < 0 || M <= 0 || N <= 0 || K <= 0 || N % 128 || K % 128)
        return RAD_E_UNSUPPORTED;
    if (N > INT64_MAX / K || K > INT64_MAX / bits) return RAD_E_UNSUPPORTED;

    RadOpdDesc d{};
    d.idx_const = -1;
    d.fill = RAD_FILL_NORMAL;
    switch (operand) {
    case EXL3DENSE_L_A:
        /* Radiance's activations are bf16, the dtype every other op of the graph reads. */
        d.dtype = RAD_BF16;
        d.rank = 2;
        d.shape[0] = M;
        d.shape[1] = K;
        break;
    case EXL3DENSE_L_Y:
        d.dtype = RAD_BF16;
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
    (void)out;
    if (!enc || !sel || !planes || operand < 0 || operand >= EXL3DENSE_L_N_OPD)
        return RAD_E_INVAL;
    int bits = 0;
    const int rc = encoding_ok(enc, rad_param_gets(p, n_p, "codebook", nullptr), &bits);
    if (rc != RAD_OK) return rc;
    /* The geometry's K must be the encoding's: the launch cannot check it any more, because the
     * operand it reads is this op's own stored dtype. */
    const int param_bits = exl3dense_bits_from_param(rad_param_gets(p, n_p, "dtype", nullptr));
    if (param_bits != bits) return RAD_E_DTYPE;
    /* One plane an operand: a declaration that joins several is not a form this op has. */
    if (n_planes != 1 || sel[0] < 0 || sel[0] >= enc->n_planes) return RAD_E_DTYPE;
    if (!plane_matches(enc->plane[sel[0]], operand, bits)) return RAD_E_DTYPE;
    /* suh is one f16 a column -- one row -- so no shard cuts it: stored as it lies, and the mapped
     * tier stays legal for it. */
    if (operand == EXL3DENSE_L_SUH) return RAD_E_UNSUPPORTED;
    /* codes and svh take rows: a tensor-parallel declaration hands this rank's rows, a stored form
     * that differs from the container's whole plane. */
    const RadTensor& t = planes[0];
    if (t.rank != 2 || t.shape[0] <= 0 || t.shape[1] <= 0) return RAD_E_SHAPE;
    /* Nothing was cut for this rank: answer "as it lies", which is the only form the file and
     * mapped tiers accept. (A non-identity answer here makes the model unloadable: the image's
     * planner maps these units regardless - see logs/night/REPORT.md, open item.) */
    if (operand == EXL3DENSE_L_SVH) {
        const long long N = rad_param_getdim(p, n_p, "N", 0);
        const long long K = rad_param_getdim(p, n_p, "K", 0);
        if (t.shape[0] == N && t.shape[1] == K) return RAD_E_UNSUPPORTED;
    }
    /* The codes operand is ALWAYS this op's own stored form, cut or not: its plugin-private dtype is
     * what tells the loader the weight cannot be read where it lies, so every linear is materialised
     * and stays resident (see exl3dense_linear.h). The bytes are this rank's rows, unchanged. */
    if (operand == EXL3DENSE_L_CODES) {
        if (plane_row_bytes(t) <= 0) return RAD_E_DTYPE;
        if (t.shape[0] % 16 || t.shape[1] % 16) return RAD_E_SHAPE;
        if (!out) return RAD_E_INVAL;
        out->tag = kTrellisTag;
        out->dtype = EXL3DENSE_DT_TRELLIS;
        out->rank = 2;
        out->shape[0] = t.shape[0];
        out->shape[1] = t.shape[1];
        out->align = 256;   /* a tile (8*K words) starts on 16 B */
        out->bytes = exl3dense_record_bytes(t.shape[0], t.shape[1], bits);
        return RAD_OK;
    }
    /* Nothing was cut for this rank: the plane IS the container's bytes, and only that form may be
     * read where it lies (the mapped tier refuses anything else). Single-rank serving and any
     * unsharded declaration land here. */
    {
        const long long N = rad_param_getdim(p, n_p, "N", 0);
        const long long K = rad_param_getdim(p, n_p, "K", 0);
        const long long want_rows = (operand == EXL3DENSE_L_CODES || operand == EXL3DENSE_L_SVH) ? N : 0;
        /* Nothing was cut for this rank: the plane IS the container's bytes, and only that form may
         * be read where it lies (the mapped tier refuses anything else). Identity is what keeps the
         * model loadable; the price is that the planner maps these weights and places the op on the
         * host domain (see logs/night/REPORT.md, open item). */
        if (want_rows > 0 && t.shape[0] == want_rows && t.shape[1] == K) return RAD_E_UNSUPPORTED;
        if (operand == EXL3DENSE_L_SVH && t.shape[0] == want_rows) return RAD_E_UNSUPPORTED;
    }
    const int64_t row_bytes = plane_row_bytes(t);
    if (row_bytes <= 0) return RAD_E_DTYPE;
    if (!out) return RAD_E_INVAL;
    out->tag = kSliceTag;
    out->dtype = t.dtype;
    out->rank = 2;
    out->shape[0] = t.shape[0];
    out->shape[1] = t.shape[1];
    out->align = 64;
    out->bytes = t.shape[0] * row_bytes;
    return RAD_OK;
}

/* The layout above, for the two hooks that move the bytes: RAD_OK with the same tag and byte
 * count, RAD_E_UNSUPPORTED for suh (nothing is moved for it). */
int slice_layout(const RadParam* p, int n_p, int operand, const RadEncoding* enc, const int* sel,
                 const RadTensor* planes, int n_planes, RadLayout* out) {
    return exl3dense_linear_layout(p, n_p, operand, enc, sel, planes, n_planes, out);
}

/* The rows, unchanged: `planes[0].data` is the dense slice the loader staged (PlaneShare's
 * rectangles, end to end), and `dst` is the stored form. */
int exl3dense_linear_relayout(const RadParam* p, int n_p, int operand, const RadEncoding* enc,
                              const int* sel, const RadTensor* planes, int n_planes, void* dst,
                              int64_t dst_bytes) {
    RadLayout lay{};
    const int rc = slice_layout(p, n_p, operand, enc, sel, planes, n_planes, &lay);
    if (rc != RAD_OK) return rc;
    if (!dst || dst_bytes < lay.bytes) return RAD_E_SHAPE;
    if (!planes[0].data) return RAD_E_INVAL;
    const int64_t row_bytes = plane_row_bytes(planes[0]);
    if (planes[0].stride[0] != planes[0].shape[1]) return RAD_E_STRIDE;   /* dense rows only */
    const int64_t rows = planes[0].shape[0];
    if (operand == EXL3DENSE_L_CODES) {   /* canonical rows -> the tile-stream record */
        const int bits = exl3dense_bits_from_param(rad_param_gets(p, n_p, "dtype", nullptr));
        if (bits < 2 || bits > 7) return RAD_E_DTYPE;
        exl3dense_to_record((const uint8_t*)planes[0].data, row_bytes, rows, planes[0].shape[1],
                            bits, (uint32_t*)dst);
        return RAD_OK;
    }
    for (int64_t r = 0; r < rows; ++r)
        memcpy((uint8_t*)dst + r * row_bytes,
               (const uint8_t*)planes[0].data + r * row_bytes, (size_t)row_bytes);
    return RAD_OK;
}

/* The inverse: the stored rows back into the plane buffers. */
int exl3dense_linear_unrelayout(const RadParam* p, int n_p, int operand, const RadEncoding* enc,
                                const int* sel, const void* src, int64_t src_bytes,
                                const RadTensor* planes, int n_planes) {
    RadLayout lay{};
    const int rc = slice_layout(p, n_p, operand, enc, sel, planes, n_planes, &lay);
    if (rc != RAD_OK) return rc;
    if (!src || src_bytes < lay.bytes) return RAD_E_SHAPE;
    if (!planes[0].data) return RAD_E_INVAL;
    const int64_t row_bytes = plane_row_bytes(planes[0]);
    if (planes[0].stride[0] != planes[0].shape[1]) return RAD_E_STRIDE;
    const int64_t rows = planes[0].shape[0];
    if (operand == EXL3DENSE_L_CODES) {   /* the record -> canonical rows */
        const int bits = exl3dense_bits_from_param(rad_param_gets(p, n_p, "dtype", nullptr));
        if (bits < 2 || bits > 7) return RAD_E_DTYPE;
        exl3dense_from_record((const uint32_t*)src, rows, planes[0].shape[1], bits,
                              (uint8_t*)planes[0].data, row_bytes);
        return RAD_OK;
    }
    for (int64_t r = 0; r < rows; ++r)
        memcpy((uint8_t*)planes[0].data + r * row_bytes,
               (const uint8_t*)src + r * row_bytes, (size_t)row_bytes);
    return RAD_OK;
}

int exl3dense_linear_args(const RadArgs* a, Exl3LinearCall* out) {
    if (!a || !out || !a->t || a->n_t != EXL3DENSE_L_N_OPD) return RAD_E_INVAL;

    /* M is the band's upper bound (a capacity): the launch loops and writes by the operands'
     * extents, which is what a banded op is handed at issue (core/runtime/issue.cpp: the geometry
     * is the frozen band geometry, the row count lives in the tensors). It is NOT an upper bound
     * on the rows: a step may carry more of them than the band's bound, because the band is chosen
     * at the op's issued count and the operands are narrowed on their own (the KL mode's lm_head
     * scores a row a prompt position plus a row a sequence, so a 16-token step issues 17 rows in
     * the M<=16 band). The extents are the truth (rad_abi.h RAD_PROLE_CAPACITY), so `M` is read
     * and not compared against. */
    const int64_t N = rad_args_geti_or(a, "N", 0);
    const int64_t K = rad_args_geti_or(a, "K", 0);
    const char* dts = rad_args_gets_or(a, "dtype", nullptr);
    const int bits = exl3dense_bits_from_param(dts);
    const int cb = exl3_codebook_from_name(rad_args_gets_or(a, "codebook", nullptr));
    if (bits < 0) return RAD_E_DTYPE;
    if (cb < 0) return RAD_E_INVAL;
    if (N <= 0 || K <= 0 || N % 128 || K % 128) return RAD_E_SHAPE;
    /* Fail closed before any extent product or byte count can wrap: the parameters are caller
     * metadata, and a bogus maximum must not become a short row or a small grid. */
    if (N > INT64_MAX / K || K > INT64_MAX / bits) return RAD_E_SHAPE;
    if (N / 128 > 65535 || K / 128 > 0x7FFFFFFF) return RAD_E_SHAPE;

    const RadTensor* at    = rad_arg_in(a, EXL3DENSE_L_A);
    const RadTensor* codes = rad_arg_in(a, EXL3DENSE_L_CODES);
    const RadTensor* suh   = rad_arg_in(a, EXL3DENSE_L_SUH);
    const RadTensor* svh   = rad_arg_in(a, EXL3DENSE_L_SVH);
    const RadTensor* y     = rad_arg_in(a, EXL3DENSE_L_Y);
    if (!at || !codes || !suh || !svh || !y) return RAD_E_INVAL;

    /* The stored form's dtype is the plugin-private one; a caller holding the canonical core uK
     * plane passes that instead (same bytes). Anything else is a wrong weight. */
    if (codes->dtype != EXL3DENSE_DT_TRELLIS) return RAD_E_DTYPE;
    if (bits < 2 || bits > 7) return RAD_E_DTYPE;   /* K = 8 has no tile-stream decode here */
    if (codes->rank != 2 || codes->shape[0] != N || codes->shape[1] != K) return RAD_E_SHAPE;
    if (codes->stride[1] != 1 || codes->stride[0] != K) return RAD_E_STRIDE;

    int rc = exl3dense_row_plane(suh, RAD_F16, K);
    if (rc != RAD_OK) return rc;
    rc = exl3dense_col_plane(svh, RAD_F16, N);
    if (rc != RAD_OK) return rc;

    /* The activation is a MATRIX VIEW: `rows` rows of K contiguous elements, rows `stride[0]`
     * elements apart. bf16 (the graph's activation dtype) or f16.
     *
     * Its declared rank may be more than 2, because the buffer it comes from is: the GDN output
     * feeds `linear_attn.out_proj` as [T, head_v, n_head_v] (rank 3, contiguous), whose bytes are
     * exactly [T, K] with K = head_v * n_head_v. The engine hands that as the buffer's descriptor
     * with `RadOperand::rows` on the first axis (and `cols` narrowing the LAST axis), so the two
     * facts this launch needs are the first axis (the rows) and `stride[0]` (the row pitch) -- the
     * trailing axes are the buffer's business, not this op's. A rank-2 view is the same rule. */
    if (at->dtype != RAD_F16 && at->dtype != RAD_BF16) return RAD_E_DTYPE;
    if (at->rank < 2) return RAD_E_SHAPE;
    const int64_t M = (int64_t)at->shape[0];       /* this step's rows, not the capacity */
    const int64_t a_pitch = at->stride[0];         /* one row of the activation */
    /* The rows are the operands' (above), so this is the grid's bound, not the band's: the finest
     * tile a row launches is one row, and launch_tile refuses the tiles past 65535 itself. */
    if (M <= 0 || M > (int64_t)65535 * EXL3DENSE_LINEAR_PREFILL_M) return RAD_E_SHAPE;
    if (at->stride[at->rank - 1] != 1) return RAD_E_STRIDE;
    if (a_pitch < K) return RAD_E_SHAPE;
    if (!rad_ptr_aligned(at->data, 2)) return RAD_E_ALIGN;

    /* The output: bf16, one dense row of N elements per row. Like the activation it is read as a
     * matrix view, so a rank-3 destination (attn_qg writes [T, n_head, 2*head_dim]) works: rows are
     * axis 0, the row pitch is stride[0], the trailing axes must flatten to N contiguously. */
    if (y->dtype != RAD_BF16 && y->dtype != RAD_F32) return RAD_E_DTYPE;
    if (y->rank < 2 || y->shape[0] != M) return RAD_E_SHAPE;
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
    if (!rad_ptr_aligned(y->data, 2)) return RAD_E_ALIGN;

    out->a = at->data;
    out->a_dtype = at->dtype;
    out->a_pitch = a_pitch;
    out->codes = (const uint8_t*)codes->data;
    out->codes_row_bytes = (K * bits) / 8;
    out->suh = (const uint16_t*)suh->data;
    out->svh = (const uint16_t*)svh->data;
    out->y = (uint16_t*)y->data;
    out->y_f32 = y->dtype == RAD_F32;
    out->y_pitch = y->stride[0];
    out->M = M;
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
    /* The stored codes are the tile-stream record; the oracle decodes the canonical plane. The host
     * row is the reference, not a serving path, so the conversion's allocation is the price of a
     * single definition of the arithmetic. */
    std::vector<uint8_t> canon;
    try {
        canon.resize((size_t)(c.N * c.codes_row_bytes));
    } catch (...) {
        return RAD_E_NOMEM;
    }
    exl3dense_from_record((const uint32_t*)c.codes, c.N, c.K, c.bits, canon.data(), c.codes_row_bytes);
    c.codes = canon.data();
    return exl3dense_linear_host(&c, s->blk.data(), s->xr.data(), s->col.data());
}
