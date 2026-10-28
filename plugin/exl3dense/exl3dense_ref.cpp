/* exl3dense_ref.cpp -- the host oracle for exl3_dequant_bf16.
 *
 * exl3_decode_rows is the authoritative host decoder, but it mallocs its 128-row block per call,
 * which a launch may not do. This file runs the same operations in the same order with the block
 * scratch the row's init hook allocated: decode the 16x16 tiles, Hadamard over k, x suh,
 * Hadamard over n, x svh, then one explicit bf16 round-to-nearest-even. It is bit-for-bit what
 * exl3_decode_rows followed by rad_f32_to_bf16 produces.
 */
#include "exl3dense.h"
#include "rad_plugin.h"

int exl3dense_decode_host(const Exl3DenseCall* c, float* blk) {
    if (!c || !c->codes || !c->suh || !c->svh || !c->y || !blk) return RAD_E_INVAL;
    if (c->N <= 0 || c->K <= 0 || c->N % 128 || c->K % 128) return RAD_E_SHAPE;
    if (c->bits < 1 || c->bits > 8 || !exl3_codebook_name(c->codebook)) return RAD_E_INVAL;
    if (c->suh1 && c->N % 256) return RAD_E_SHAPE;

    Exl3View v{};
    v.rows = c->N;
    v.cols = c->K;
    v.bits = c->bits;
    v.codebook = c->codebook;
    v.codes = c->codes;
    v.codes_row_bytes = c->codes_row_bytes;
    v.suh = c->suh;
    v.suh1 = c->suh1;
    v.svh = c->svh;

    float col[EXL3_HAD];
    for (int64_t b0 = 0; b0 < c->N; b0 += EXL3_HAD) {
        int rc = exl3_decode_what_rows(&v, b0, EXL3_HAD, blk);
        if (rc != EXL3_OK) return rc == EXL3_E_NOMEM ? RAD_E_NOMEM : RAD_E_SHAPE;

        for (int r = 0; r < EXL3_HAD; ++r) {
            float* row = blk + (int64_t)r * c->K;
            const uint16_t* su =
                (c->suh1 && b0 + r >= c->N / 2) ? c->suh1 : c->suh;
            exl3_had128(row, c->K);
            for (int64_t k = 0; k < c->K; ++k) row[k] *= exl3_half_to_float(su[k]);
        }
        for (int64_t k = 0; k < c->K; ++k) {
            for (int r = 0; r < EXL3_HAD; ++r) col[r] = blk[(int64_t)r * c->K + k];
            exl3_had128(col, EXL3_HAD);
            for (int r = 0; r < EXL3_HAD; ++r) blk[(int64_t)r * c->K + k] = col[r];
        }
        for (int r = 0; r < EXL3_HAD; ++r) {
            const float s = exl3_half_to_float(c->svh[b0 + r]);
            const float* row = blk + (int64_t)r * c->K;
            uint16_t* out = c->y + (b0 + r) * c->K;
            for (int64_t k = 0; k < c->K; ++k) out[k] = rad_f32_to_bf16(row[k] * s);
        }
    }
    return RAD_OK;
}
