/* exl3i_a4_ref.c -- the A4 path's C reference (exl3i_a4_ref.h). Build with -ffp-contract=off. */
#include "exl3i_a4_ref.h"
#include "exl3i_twopass_ref.h"
#include "exl3i_a4.h"
#include "exl3_decode.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

int exl3i_ref_i4plane(const Exl3iView* v, int64_t c0, int64_t nc, uint8_t* out) {
    uint16_t val[256];
    int tr[256], tc[256], p, nib;
    int64_t tn, tk;
    const int64_t rw = v ? v->cols / 16 * (v->m / 2) : 0;
    if (!v || !v->record || v->cb != EXL3I_CB_MUL1I4 || !exl3i_rate_ok(v->m) || v->rows % 16 || v->cols % 128 ||
        c0 < 0 || nc <= 0 || c0 % 16 || nc % 16 || c0 + nc > v->rows || !out)
        return -1;
    memset(out, 0, (size_t)(nc * v->cols / 2));
    for (p = 0; p < 256; ++p) exl3_pos_to_tile(p, &tr[p], &tc[p]);
    for (tn = c0 / 16; tn < (c0 + nc) / 16; ++tn)
        for (tk = 0; tk < v->cols / 16; ++tk) {
            exl3i_decode_tile(v->record + tn * rw + tk * (v->m / 2), v->m, v->cb, val, 0);
            for (p = 0; p < 256; ++p) {   /* position p is W_hat[k = 16 tk + r][n = 16 tn + c] */
                const int64_t n = 16 * tn + tc[p] - c0, k = 16 * tk + tr[p];
                const int64_t off = exl3i_i4plane_off(n, k, v->cols, &nib);
                out[off] |= (uint8_t)((exl3i_ref_i4q(val[p]) & 15) << (4 * nib));
            }
        }
    return 0;
}

void exl3i_ref_actq4(const uint16_t* x, int64_t x_pitch, int x_bf16, const uint16_t* suh, const uint16_t* suh1,
                     int mats, int64_t M, int64_t K, int64_t group, uint8_t* aq, float* sa, float* ra) {
    const int64_t nkb = K / 128, ngr = K / group;
    uint16_t* rot = (uint16_t*)malloc((size_t)K * sizeof *rot);
    int mat, nib;
    int64_t r, g, b, k;
    for (mat = 0; mat < mats; ++mat)
        for (r = 0; r < M; ++r) {
            const uint16_t* su = mat ? suh1 : suh;
            uint8_t* row = aq + ((int64_t)mat * M + r) * (K / 2);
            float R = 0.0f;
            memset(row, 0, (size_t)(K / 2));
            for (b = 0; b < nkb; ++b) exl3i_ref_rotate128(x + r * x_pitch + b * 128, x_bf16, su + b * 128, rot + b * 128);
            for (g = 0; g < ngr; ++g) {
                float amax = 0.0f, inv, sc;
                int S = 0;
                for (k = g * group; k < (g + 1) * group; ++k) amax = fmaxf(amax, fabsf(exl3_half_to_float(rot[k])));
                inv = exl3i_a4_inv(amax);
                sc = exl3i_a4_scale(amax);
                for (k = g * group; k < (g + 1) * group; ++k) {
                    const int q = exl3i_a4_q(exl3_half_to_float(rot[k]), inv);
                    const int64_t off = exl3i_i4act_off(k, &nib);
                    S += q;
                    row[off] |= (uint8_t)((q & 15) << (4 * nib));
                }
                sa[((int64_t)mat * M + r) * ngr + g] = sc;
                R = R + sc * (float)S;
            }
            ra[(int64_t)mat * M + r] = R;
        }
    free(rot);
}

/* the whole weight's q as int8 [N][K], and a row's activations' q as int [K] */
static int8_t* unpack_w(const uint8_t* w4, int64_t N, int64_t K) {
    int8_t* wr = (int8_t*)malloc((size_t)(N * K));
    int64_t n, k;
    int nib;
    for (n = 0; n < N; ++n)
        for (k = 0; k < K; ++k) {
            const int64_t off = exl3i_i4plane_off(n, k, K, &nib);
            wr[n * K + k] = (int8_t)exl3i_ref_nib(w4, off, nib);
        }
    return wr;
}
static void unpack_a(const uint8_t* row, int64_t K, int* a) {
    int64_t k;
    int nib;
    for (k = 0; k < K; ++k) {
        const int64_t off = exl3i_i4act_off(k, &nib);
        a[k] = exl3i_ref_nib(row, off, nib);
    }
}

void exl3i_ref_a4_gemm(const uint8_t* aq, const float* sa, const uint8_t* w4, const uint16_t* svh, int mats, int64_t M,
                       int64_t N, int64_t K, int64_t group, double* out) {
    const int64_t ngr = K / group;
    int8_t* wr = unpack_w(w4, N, K);
    int* a = (int*)malloc((size_t)K * sizeof *a);
    double z[128];
    int64_t k, m, nb, g;
    for (m = 0; m < M; ++m)
        for (nb = 0; nb < N / 128; ++nb) {
            const int mat = mats == 2 && nb * 128 >= N / 2;
            const float* s = sa + ((int64_t)mat * M + m) * ngr;
            int i, b;
            unpack_a(aq + ((int64_t)mat * M + m) * (K / 2), K, a);
            for (i = 0; i < 128; ++i) {
                const int8_t* w = wr + (nb * 128 + i) * K;
                double acc = 0;
                for (g = 0; g < ngr; ++g) {
                    double dot = 0;
                    for (k = g * group; k < (g + 1) * group; ++k) dot += (double)a[k] * ((double)w[k] + 0.5);
                    acc += (double)s[g] * dot;
                }
                z[i] = acc * (double)EXL3I_A4_ST;
            }
            for (b = 1; b < 128; b <<= 1)
                for (i = 0; i < 128; ++i)
                    if (!(i & b)) {
                        const double lo = z[i], hi = z[i | b];
                        z[i] = lo + hi;
                        z[i | b] = lo - hi;
                    }
            for (i = 0; i < 128; ++i)
                out[m * N + nb * 128 + i] = z[i] / sqrt(128.0) * (double)exl3_half_to_float(svh[nb * 128 + i]);
        }
    free(a);
    free(wr);
}

void exl3i_ref_a4_gemm_dev(const uint8_t* aq, const float* sa, const float* ra, const uint8_t* w4, const uint16_t* svh,
                           int mats, int64_t M, int64_t N, int64_t K, int64_t group, int rbf, int y_dt, void* y,
                           int64_t y_pitch) {
    const int64_t ngr = K / group;
    const float B = 12582912.0f, C = EXL3I_A4_ST * 0.08838834764831845f;   /* exl3i_a4_gemm's p.C, an f32 product */
    int8_t* wr = unpack_w(w4, N, K);
    int* a = (int*)malloc((size_t)K * sizeof *a);
    float z[128];
    int64_t k, m, nb, g;
    for (m = 0; m < M; ++m)
        for (nb = 0; nb < N / 128; ++nb) {
            const int mat = mats == 2 && nb * 128 >= N / 2;
            const float* s = sa + ((int64_t)mat * M + m) * ngr;
            const float R = ra[(int64_t)mat * M + m];
            int i, b, t;
            unpack_a(aq + ((int64_t)mat * M + m) * (K / 2), K, a);
            for (i = 0; i < 128; ++i) {   /* the K loop: the groups' sums, the fold, the bias flushes */
                const int8_t* w = wr + (nb * 128 + i) * K;
                float out = 0.0f, corr = 0.0f;
                for (g = 0; g < ngr; ++g) {
                    long dot = 0;
                    for (k = g * group; k < (g + 1) * group; ++k) dot += (long)a[k] * w[k];
                    if (rbf == 1 || (g % rbf == 0 && g)) {
                        out = fmaf(-B, corr, out);
                        corr = 0.0f;
                    }
                    corr += s[g];
                    out = fmaf((float)(12582912L + dot), s[g], out);
                }
                z[i] = fmaf(-B, corr, out);
            }
            for (b = 1; b < 32; b <<= 1)   /* bits 0-2 (a lane's slots), 3 (lane ^ 16), 4 (a wave's two tiles) */
                for (i = 0; i < 128; ++i)
                    if (!(i & b)) {
                        const float lo = z[i], hi = z[i | b];
                        z[i] = lo + hi;
                        z[i | b] = lo - hi;
                    }
            for (i = 0; i < 128; ++i) {   /* bits 5-6 in wave order, then the half step at the block's row 0 */
                const int ww = i >> 5, r0 = i & 31;
                const int64_t n_ = nb * 128 + i;
                float r = 0.0f, o;
                for (t = 0; t < 4; ++t) r = fmaf((__builtin_popcount(ww & t) & 1) ? -1.0f : 1.0f, z[32 * t + r0], r);
                if (i == 0) r = fmaf(64.0f, R, r);
                o = (r * C) * exl3_half_to_float(svh[n_]);
                if (y_dt == 1) memcpy((char*)y + (m * y_pitch + n_) * 4, &o, 4);
                else {
                    uint16_t h;
                    if (y_dt == 2) h = exl3_half_from_double((double)o);
                    else { uint32_t u; memcpy(&u, &o, 4); h = (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16); }
                    memcpy((char*)y + (m * y_pitch + n_) * 2, &h, 2);
                }
            }
        }
    free(a);
    free(wr);
}
