/* exl3dense_dump.cpp -- the exl3dense_dump schema, args reader, writer and host row.
 *
 * See exl3dense_dump.h: a debugging instrument that appends one activation's values to the file
 * EXL3DENSE_DUMP names, and does nothing at all when the variable is unset.
 */
#include "exl3dense_dump.h"
#include "rad_plugin.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vector>

namespace {

#define PI(k) { k, RAD_P_INT, RAD_REQUIRED, 0 }

const RadParamSpec kParams[] = {
    /* A band's upper bound, not this step's row count (rad_abi.h RAD_PROLE_CAPACITY). */
    { "M",   RAD_P_INT, RAD_REQUIRED, RAD_PROLE_CAPACITY },
    PI("n"),
    /* Which dump this is, for a reader matching several: any value, absent is 0. */
    { "tag", RAD_P_INT, RAD_OPTIONAL, 0 },
};

#undef PI

/* One operand and no output: a debugging tap must not change the graph's liveness or the plan. */
const RadOperandSpec kOperands[] = {
    { "x", RAD_OPD_IN, 0 },
};

const RadOpSchema kSchema = {
    EXL3DENSE_DUMP_OP, kParams, 3, kOperands, EXL3DENSE_D_N_OPD,
    "appends `rows * n` f32 (little-endian, row-major) of activation `x` to the file named by "
    "EXL3DENSE_DUMP, behind a one-line header 'exl3dense_dump tag=<tag> rows=<rows> n=<n>'. "
    "`x` is bf16 or f32, read as a matrix view (rows from the first axis, rows `stride[0]` apart). "
    "Inert when the variable is unset. `M` is the band's capacity (the rows come from the operand).",
};

}  /* namespace */

int exl3dense_dump_schema_count(void) { return 1; }
const RadOpSchema* exl3dense_dump_schema_at(int i) { return i == 0 ? &kSchema : nullptr; }

int exl3dense_dump_shape(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    if (!out || operand != EXL3DENSE_D_X) return RAD_E_INVAL;
    const int64_t M = rad_param_getdim(p, n_p, "M", 0);          /* the band's bound */
    const int64_t n = rad_param_getdim(p, n_p, "n", 0);
    if (M <= 0 || n <= 0) return RAD_E_UNSUPPORTED;
    RadOpdDesc d{};
    d.idx_const = -1;
    d.fill = RAD_FILL_NORMAL;
    d.dtype = RAD_BF16;   /* the graph's dtype; f32 is accepted too */
    d.rank = 2;
    d.shape[0] = M;
    d.shape[1] = n;
    *out = d;
    return RAD_OK;
}

const char* exl3dense_dump_path(void) {
    const char* p = getenv(EXL3DENSE_DUMP_ENV);
    return p && *p ? p : nullptr;
}

int exl3dense_dump_args(const RadArgs* a, Exl3DumpCall* out) {
    if (!a || !out || !a->t || a->n_t != EXL3DENSE_D_N_OPD) return RAD_E_INVAL;

    /* As for every banded op: M is the band's bound, the rows come from the operand. */
    const int64_t M_cap = rad_args_geti_or(a, "M", 0);
    const int64_t n = rad_args_geti_or(a, "n", 0);
    const int64_t tag = rad_args_geti_or(a, "tag", 0);
    if (M_cap <= 0 || n <= 0) return RAD_E_SHAPE;

    const RadTensor* x = rad_arg_in(a, EXL3DENSE_D_X);
    if (!x || !x->data) return RAD_E_INVAL;
    if (x->dtype != RAD_BF16 && x->dtype != RAD_F32) return RAD_E_DTYPE;
    if (x->rank < 2) return RAD_E_SHAPE;
    /* The matrix view the other ops take: rows from the first axis, the row from stride[0]. */
    const int64_t rows = (int64_t)x->shape[0];
    const int64_t pitch = x->stride[0];
    if (rows <= 0 || rows > M_cap) return RAD_E_SHAPE;
    if (x->stride[x->rank - 1] != 1) return RAD_E_STRIDE;
    if (pitch < n) return RAD_E_SHAPE;
    if (!rad_ptr_aligned(x->data, 4)) return RAD_E_ALIGN;

    out->x = x->data;
    out->dtype = x->dtype;
    out->rows = rows;
    out->n = n;
    out->pitch = pitch;
    out->tag = tag;
    return RAD_OK;
}

int exl3dense_dump_append(int64_t tag, int64_t rows, int64_t n, const float* values) {
    const char* path = exl3dense_dump_path();
    if (!path) return RAD_OK;                      /* off: nothing to do, nothing to open */
    if (!values || rows < 0 || n <= 0) return RAD_E_INVAL;
    FILE* f = fopen(path, "ab");
    if (!f) return RAD_E_IO;
    fprintf(f, "exl3dense_dump tag=%lld rows=%lld n=%lld\n", (long long)tag, (long long)rows,
            (long long)n);
    const size_t count = (size_t)(rows * n);
    /* f32 little-endian: x86 and the cards are little-endian, and the format is stated, not assumed
     * by the reader. */
    const size_t wrote = count ? fwrite(values, sizeof(float), count, f) : 0;
    const int bad = ferror(f) || (count && wrote != count) || fclose(f) != 0;
    return bad ? RAD_E_IO : RAD_OK;
}

/* The values of a (host) operand as f32: the same conversion the device row makes after its copy. */
static void dump_to_f32(const Exl3DumpCall* c, std::vector<float>* out) {
    out->resize((size_t)(c->rows * c->n));
    const int64_t row_bytes = c->dtype == RAD_F32 ? 4 : 2;
    const uint8_t* base = (const uint8_t*)c->x;
    for (int64_t m = 0; m < c->rows; ++m) {
        const uint8_t* row = base + (size_t)(m * c->pitch) * (size_t)row_bytes;
        for (int64_t k = 0; k < c->n; ++k) {
            float v;
            if (c->dtype == RAD_F32) {
                memcpy(&v, row + (size_t)k * 4, 4);
            } else {
                uint16_t h;
                memcpy(&h, row + (size_t)k * 2, 2);
                v = rad_bf16_to_f32(h);
            }
            (*out)[(size_t)(m * c->n + k)] = v;
        }
    }
}

int exl3dense_dump_host(const Exl3DumpCall* c) {
    if (!c || !c->x) return RAD_E_INVAL;
    if (c->rows <= 0 || c->n <= 0 || c->pitch < c->n) return RAD_E_SHAPE;
    if (c->dtype != RAD_BF16 && c->dtype != RAD_F32) return RAD_E_DTYPE;
    if (!exl3dense_dump_path()) return RAD_OK;     /* off before any work */
    std::vector<float> v;
    dump_to_f32(c, &v);
    return exl3dense_dump_append(c->tag, c->rows, c->n, v.data());
}

int exl3dense_dump_ref_launch(const RadArgs* a, RadStream) {
    if (!exl3dense_dump_path()) return RAD_OK;     /* inert, whatever the arguments say */
    Exl3DumpCall c{};
    const int rc = exl3dense_dump_args(a, &c);
    return rc == RAD_OK ? exl3dense_dump_host(&c) : rc;
}
