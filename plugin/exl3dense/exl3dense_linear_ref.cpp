/* exl3dense_linear_ref.cpp -- the host reference for exl3_linear.
 *
 * kernels/exl3ref/ref.c's arithmetic for one dense projection, one output 128-block at a time:
 * decode the block's trellis tiles with exl3_decode_what_rows, then per activation row the
 * prologue (x = f16(had128(f16(a * s))), one rounding at each step), the GEMM (f32 sums over k
 * ascending, no FMA), the output rotation and svh, and one RNE f16 store. The device rows do the
 * same operations in the same order, so they are checked against this bit for bit.
 *
 * The block scratch is the row's init allocation: a launch may not allocate. exl3_decode_what_rows
 * itself does not allocate (the malloc in exl3_decode_rows is in the weight-forming path, which
 * this file does not use).
 */
#include "exl3dense_linear.h"
#include "rad_plugin.h"

namespace {

float act_at(const Exl3LinearCall* c, int64_t m, int64_t k) {
    const uint16_t h = ((const uint16_t*)c->a)[m * c->a_pitch + k];
    return c->a_dtype == RAD_BF16 ? rad_bf16_to_f32(h) : rad_f16_to_f32(h);
}

}  /* namespace */

int exl3dense_linear_host(const Exl3LinearCall* c, float* wblk, float* xr, float* col) {
    if (!c || !c->a || !c->codes || !c->suh || !c->svh || !c->y || !wblk || !xr || !col)
        return RAD_E_INVAL;
    if (c->M <= 0 || c->N <= 0 || c->K <= 0 || c->N % 128 || c->K % 128) return RAD_E_SHAPE;
    if (c->bits < 1 || c->bits > 8 || !exl3_codebook_name(c->codebook)) return RAD_E_INVAL;
    if (c->a_dtype != RAD_F16 && c->a_dtype != RAD_BF16) return RAD_E_DTYPE;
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

    for (int64_t b0 = 0; b0 < c->N; b0 += EXL3_HAD) {
        const int rc = exl3_decode_what_rows(&v, b0, EXL3_HAD, wblk);
        if (rc != EXL3_OK) return rc == EXL3_E_NOMEM ? RAD_E_NOMEM : RAD_E_SHAPE;
        const uint16_t* s = (c->suh1 && b0 >= c->N / 2) ? c->suh1 : c->suh;

        for (int64_t m = 0; m < c->M; ++m) {
            /* step 1: f16(a * s) then one rotation, f16-rounded again */
            for (int64_t k = 0; k < c->K; ++k)
                xr[k] = rad_f16_to_f32(rad_f32_to_f16(act_at(c, m, k) * rad_f16_to_f32(s[k])));
            if (exl3_had128(xr, c->K) != EXL3_OK) return RAD_E_SHAPE;
            for (int64_t k = 0; k < c->K; ++k) xr[k] = rad_f16_to_f32(rad_f32_to_f16(xr[k]));

            /* step 2: acc[n] over k ascending */
            for (int64_t n = 0; n < EXL3_HAD; ++n) {
                const float* w = wblk + n * c->K;
                float s_acc = 0.0f;
                for (int64_t k = 0; k < c->K; ++k) s_acc = s_acc + xr[k] * w[k];
                col[n] = s_acc;
            }

            /* step 3: output rotation, svh, one rounding (f16/bf16 per the y buffer's dtype; f32
             * stores unrounded -- a logits buffer) */
            if (exl3_had128(col, EXL3_HAD) != EXL3_OK) return RAD_E_SHAPE;
            if (c->y_dtype == RAD_F32) {
                float* out = (float*)c->y + m * c->N + b0;
                for (int64_t n = 0; n < EXL3_HAD; ++n)
                    out[n] = col[n] * rad_f16_to_f32(c->svh[b0 + n]);
            } else {
                uint16_t* out = c->y + m * c->N + b0;
                for (int64_t n = 0; n < EXL3_HAD; ++n) {
                    float v = col[n] * rad_f16_to_f32(c->svh[b0 + n]);
                    out[n] = (c->y_dtype == RAD_BF16) ? rad_f32_to_bf16(v) : rad_f32_to_f16(v);
                }
            }
        }
    }
    return RAD_OK;
}
