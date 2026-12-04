/* Manifold-constrained hyper-connections. The residual mixing matrix is indexed
 * [source, destination]; transposing it leaves every shape valid and changes the model.
 * The first Sinkhorn pass is softmax + eps, then column normalization. Later passes
 * add eps to both denominators. These are separate operations from Qwen's hc_read/write. */
#include "ref_common.h"
#include "ref_ops.h"

#include <algorithm>
#include <cmath>

using namespace ref;

namespace {
bool matrix(const RadTensor& t, int64_t rows, int64_t cols) {
    return t.data && t.rank == 2 && t.shape[0] == rows && t.shape[1] == cols;
}
/* [rows, cols] over any leading dims: the looped-depth ops' [M*hc, n] planes, which a caller may
 * declare [M, hc, n] so the same bytes read as [M, hc*n] rows elsewhere (rowoff walks them). */
bool rows_of(const RadTensor& t, int64_t rows, int64_t cols) {
    if (!t.data || t.rank < 2 || t.shape[t.rank - 1] != cols) return false;
    int64_t r = 1;
    for (uint32_t i = 0; i + 1 < t.rank; ++i) r *= t.shape[i];
    return r == rows;
}

int64_t part_stride(int64_t hc) { return (hc * (hc + 2) + 1 + 3) / 4 * 4; }

bool pre_params(const RadArgs* a, int64_t* n, int64_t* hc, int64_t* iters, float* eps,
                float* heps) {
    *n = p_int(a, "n", 0);
    *hc = p_int(a, "hc", 0);
    *iters = p_int(a, "iterations", 0);
    *eps = p_f32(a, "eps", 0);
    *heps = p_f32(a, "hc_eps", 0);
    return *n > 0 && *hc >= 2 && *hc <= 8 && *iters >= 1 && *iters <= 256 && std::isfinite(*eps) &&
           std::isfinite(*heps) && *eps > 0 && *heps >= 0;
}

/* The outputs' shapes, shared by mhc_pre, mhc_pre_finish, and mhc_mix. */
bool pre_outputs(const RadTensor& h, const RadTensor& scale, const RadTensor& base,
                 const RadTensor& out4, const RadTensor& post, const RadTensor& comb, int64_t rows,
                 int64_t n, int64_t hc, bool mix_only = false) {
    const int64_t mix = hc * (hc + 2);
    return matrix(h, rows, hc * n) && scale.rank == 1 && scale.dtype == RAD_F32 &&
           numel(&scale) == 3 && base.rank == 1 && base.dtype == RAD_F32 && numel(&base) == mix &&
           (mix_only ? (matrix(out4, rows, hc) && out4.dtype == RAD_F32) : matrix(out4, rows, n)) &&
           matrix(post, rows, hc) && matrix(comb, rows, hc * hc) && post.dtype == RAD_F32 &&
           comb.dtype == RAD_F32;
}

float rms_inv(float sq, int64_t width, float eps, bool eps_outside) {
    const float mean = sq / (float)width;
    return eps_outside ? 1.0f / (std::sqrt(mean) + eps) : 1.0f / std::sqrt(mean + eps);
}

void project_rms_row(const RadTensor& h, const RadTensor& fn, int64_t r, int64_t width,
                     int64_t rows_fn, float eps, bool eps_outside, float* out) {
    const int64_t hb = rowoff(&h, r, width), hs = laststride(&h);
    float sq = 0;
    for (int64_t i = 0; i < width; ++i) {
        const float v = ldt(&h, hb + i * hs);
        sq += v * v;
    }
    const float inv = rms_inv(sq, width, eps, eps_outside);
    for (int64_t j = 0; j < rows_fn; ++j) {
        float dot = 0;
        const int64_t fb = rowoff(&fn, j, width), fs = laststride(&fn);
        for (int64_t i = 0; i < width; ++i) dot += ldt(&h, hb + i * hs) * ldt(&fn, fb + i * fs);
        out[j] = dot * inv;
    }
}

void collapse_row(const RadTensor& h, const float* w, const RadTensor& x, int64_t r, int64_t n,
                  int64_t hc) {
    const int64_t hb = rowoff(&h, r, hc * n), hs = laststride(&h);
    const int64_t xb = rowoff(&x, r, n), xs = laststride(&x);
    for (int64_t i = 0; i < n; ++i) {
        float v = 0;
        for (int64_t j = 0; j < hc; ++j) v += w[j] * ldt(&h, hb + (j * n + i) * hs);
        stt(&x, xb + i * xs, v);
    }
}

/* Row r from its RMS-scaled coefficients: gates, Sinkhorn mixing, and the collapse of h into `x`
 * (mhc_pre) or the pre gates into `pre_out` (mhc_mix); either may be null. */
void finish_row(const float* coeff, const RadTensor& h, const RadTensor& scale,
                const RadTensor& base, const RadTensor* x, const RadTensor& post,
                const RadTensor& comb, int64_t r, int64_t n, int64_t hc, int64_t iters,
                float heps, const RadTensor* pre_out = nullptr) {
    float pre[8], c[64];
    for (int64_t j = 0; j < hc; ++j) {
        pre[j] =
            1.0f / (1.0f +
                    std::exp(-(coeff[j] * ldt(&scale, 0) + ldt(&base, j * laststride(&base))))) +
            heps;
        const float z = coeff[hc + j] * ldt(&scale, laststride(&scale)) +
                        ldt(&base, (hc + j) * laststride(&base));
        stt(&post, rowoff(&post, r, hc) + j * laststride(&post), 2.0f / (1.0f + std::exp(-z)));
    }
    for (int64_t j = 0; j < hc; ++j) {
        float mx = -INFINITY;
        for (int64_t k = 0; k < hc; ++k) {
            const int64_t q = 2 * hc + j * hc + k;
            c[j * hc + k] =
                coeff[q] * ldt(&scale, 2 * laststride(&scale)) + ldt(&base, q * laststride(&base));
            mx = std::max(mx, c[j * hc + k]);
        }
        float sum = 0;
        for (int64_t k = 0; k < hc; ++k) {
            c[j * hc + k] = std::exp(c[j * hc + k] - mx);
            sum += c[j * hc + k];
        }
        for (int64_t k = 0; k < hc; ++k) c[j * hc + k] = c[j * hc + k] / sum + heps;
    }
    for (int64_t it = 0; it < iters; ++it) {
        if (it)
            for (int64_t j = 0; j < hc; ++j) {
                float sum = 0;
                for (int64_t k = 0; k < hc; ++k) sum += c[j * hc + k];
                for (int64_t k = 0; k < hc; ++k) c[j * hc + k] /= sum + heps;
            }
        for (int64_t k = 0; k < hc; ++k) {
            float sum = 0;
            for (int64_t j = 0; j < hc; ++j) sum += c[j * hc + k];
            for (int64_t j = 0; j < hc; ++j) c[j * hc + k] /= sum + heps;
        }
    }
    const int64_t cb = rowoff(&comb, r, hc * hc), cs = laststride(&comb);
    for (int64_t j = 0; j < hc * hc; ++j) stt(&comb, cb + j * cs, c[j]);
    if (pre_out)
        for (int64_t j = 0; j < hc; ++j)
            stt(pre_out, rowoff(pre_out, r, hc) + j * laststride(pre_out), pre[j]);
    if (x) collapse_row(h, pre, *x, r, n, hc);
}

int mhc_pre_or_mix(const RadArgs* a, bool mix_only) {
    if (!have(a, 7)) return RAD_E_INVAL;
    int64_t n, hc, iters;
    float eps, heps;
    if (!pre_params(a, &n, &hc, &iters, &eps, &heps)) return RAD_E_SHAPE;
    const auto &h = a->t[0], &fn = a->t[1], &scale = a->t[2], &base = a->t[3];
    const auto &out4 = a->t[4], &post = a->t[5], &comb = a->t[6];
    const int64_t width = hc * n, mix = hc * (hc + 2);
    const bool eps_outside = !mix_only && p_int(a, "eps_outside", 0) != 0;
    if (h.rank != 2) return RAD_E_SHAPE;
    const int64_t rows = h.shape[0];
    if (rows < 1 || !matrix(fn, mix, width) || fn.dtype != RAD_F32 ||
        !pre_outputs(h, scale, base, out4, post, comb, rows, n, hc, mix_only))
        return RAD_E_SHAPE;
#pragma omp parallel for schedule(static)
    for (int64_t r = 0; r < rows; ++r) {
        float coeff[80];
        project_rms_row(h, fn, r, width, mix, eps, eps_outside, coeff);
        finish_row(coeff, h, scale, base, mix_only ? nullptr : &out4, post, comb, r, n, hc, iters,
                   heps, mix_only ? &out4 : nullptr);
    }
    return RAD_OK;
}
}

int ref_mhc_pre(const RadArgs* a, RadStream) { return mhc_pre_or_mix(a, false); }

int ref_mhc_pre_partial(const RadArgs* a, RadStream) {
    if (!have(a, 3)) return RAD_E_INVAL;
    const int64_t n = p_int(a, "n", 0), hc = p_int(a, "hc", 0), chunk = p_int(a, "chunk", 0);
    const int64_t first = p_int(a, "first", -1), count = p_int(a, "chunks", 0);
    if (n <= 0 || hc < 2 || hc > 8 || chunk <= 0 || (hc * n) % chunk || first < 0 || count < 1 ||
        first + count > hc * n / chunk)
        return RAD_E_SHAPE;
    const auto &h = a->t[0], &fn = a->t[1], &part = a->t[2];
    const int64_t width = hc * n, mix = hc * (hc + 2), S = part_stride(hc);
    if (h.rank != 2) return RAD_E_SHAPE;
    const int64_t rows = h.shape[0];
    if (rows < 1 || !matrix(h, rows, width) || !matrix(fn, mix, width) || fn.dtype != RAD_F32 ||
        !matrix(part, rows, count * S) || part.dtype != RAD_F32)
        return RAD_E_SHAPE;
#pragma omp parallel for schedule(static)
    for (int64_t r = 0; r < rows; ++r) {
        const int64_t hb = rowoff(&h, r, width), hs = laststride(&h);
        const int64_t pb = rowoff(&part, r, count * S), ps = laststride(&part);
        for (int64_t c = 0; c < count; ++c) {
            const int64_t lo = (first + c) * chunk;
            for (int64_t j = 0; j < S; ++j) {
                float sum = 0;
                if (j < mix) {
                    const int64_t fb = rowoff(&fn, j, width), fs = laststride(&fn);
                    for (int64_t i = lo; i < lo + chunk; ++i)
                        sum += ldt(&h, hb + i * hs) * ldt(&fn, fb + i * fs);
                } else if (j == mix) {
                    for (int64_t i = lo; i < lo + chunk; ++i) {
                        const float v = ldt(&h, hb + i * hs);
                        sum += v * v;
                    }
                }
                stt(&part, pb + (c * S + j) * ps, sum);
            }
        }
    }
    return RAD_OK;
}

int ref_mhc_pre_finish(const RadArgs* a, RadStream) {
    if (!have(a, 7)) return RAD_E_INVAL;
    int64_t n, hc, iters;
    float eps, heps;
    if (!pre_params(a, &n, &hc, &iters, &eps, &heps)) return RAD_E_SHAPE;
    const int64_t chunk = p_int(a, "chunk", 0);
    if (chunk <= 0 || (hc * n) % chunk) return RAD_E_SHAPE;
    const auto &part = a->t[0], &h = a->t[1], &scale = a->t[2], &base = a->t[3];
    const auto &x = a->t[4], &post = a->t[5], &comb = a->t[6];
    const int64_t width = hc * n, mix = hc * (hc + 2), S = part_stride(hc), chunks = width / chunk;
    const int64_t eps_outside = p_int(a, "eps_outside", 0);
    if (h.rank != 2) return RAD_E_SHAPE;
    const int64_t rows = h.shape[0];
    if (rows < 1 || !matrix(part, rows, chunks * S) || part.dtype != RAD_F32 ||
        !pre_outputs(h, scale, base, x, post, comb, rows, n, hc))
        return RAD_E_SHAPE;
#pragma omp parallel for schedule(static)
    for (int64_t r = 0; r < rows; ++r) {
        float coeff[80];
        const int64_t pb = rowoff(&part, r, chunks * S), ps = laststride(&part);
        float sq = 0;
        for (int64_t c = 0; c < chunks; ++c) sq += ldt(&part, pb + (c * S + mix) * ps);
        const float inv = rms_inv(sq, width, eps, eps_outside != 0);
        for (int64_t j = 0; j < mix; ++j) {
            float dot = 0;
            for (int64_t c = 0; c < chunks; ++c) dot += ldt(&part, pb + (c * S + j) * ps);
            coeff[j] = dot * inv;
        }
        finish_row(coeff, h, scale, base, &x, post, comb, r, n, hc, iters, heps);
    }
    return RAD_OK;
}

int ref_mhc_post(const RadArgs* a, RadStream) {
    if (!have(a, 5)) return RAD_E_INVAL;
    const int64_t n = p_int(a, "n", 0), hc = p_int(a, "hc", 0);
    if (n <= 0 || hc < 2 || hc > 8) return RAD_E_SHAPE;
    const auto &x = a->t[0], &h = a->t[1], &post = a->t[2], &comb = a->t[3], &out = a->t[4];
    if (x.rank != 2) return RAD_E_SHAPE;
    const int64_t rows = x.shape[0];
    if (rows < 1 || !matrix(x, rows, n) || !matrix(h, rows, hc * n) || !matrix(post, rows, hc) ||
        !matrix(comb, rows, hc * hc) || !matrix(out, rows, hc * n) || out.data == h.data ||
        post.dtype != RAD_F32 || comb.dtype != RAD_F32)
        return RAD_E_SHAPE;
#pragma omp parallel for schedule(static)
    for (int64_t r = 0; r < rows; ++r) {
        const int64_t hb = rowoff(&h, r, hc * n), cb = rowoff(&comb, r, hc * hc);
        const int64_t pb = rowoff(&post, r, hc), xb = rowoff(&x, r, n);
        const int64_t ob = rowoff(&out, r, hc * n);
        for (int64_t k = 0; k < hc; ++k)
            for (int64_t i = 0; i < n; ++i) {
                float v = 0;
                for (int64_t j = 0; j < hc; ++j)
                    v += ldt(&comb, cb + (j * hc + k) * laststride(&comb)) *
                         ldt(&h, hb + (j * n + i) * laststride(&h));
                v += ldt(&post, pb + k * laststride(&post)) * ldt(&x, xb + i * laststride(&x));
                stt(&out, ob + (k * n + i) * laststride(&out), v);
            }
    }
    return RAD_OK;
}

int ref_mhc_contract(const RadArgs* a, RadStream) {
    if (!have(a, 2)) return RAD_E_INVAL;
    const int64_t n = p_int(a, "n", 0), hc = p_int(a, "hc", 0);
    if (n <= 0 || hc < 2 || hc > 8) return RAD_E_SHAPE;
    const auto &h = a->t[0], &x = a->t[1];
    if (h.rank != 2 || h.shape[0] < 1 || !matrix(h, h.shape[0], hc * n) ||
        !matrix(x, h.shape[0], n))
        return RAD_E_SHAPE;
#pragma omp parallel for schedule(static)
    for (int64_t r = 0; r < h.shape[0]; ++r)
        for (int64_t i = 0; i < n; ++i) {
            float v = 0;
            for (int64_t j = 0; j < hc; ++j)
                v += ldt(&h, rowoff(&h, r, hc * n) + (j * n + i) * laststride(&h));
            stt(&x, rowoff(&x, r, n) + i * laststride(&x), v / (float)hc);
        }
    return RAD_OK;
}

/* mhc_pre without the collapse: the gates and mixing of the stream h, with `pre` written out for a
 * later collapse (mhc_collapse). DeepSeek-V4.1 collapses each sublayer's input with the pre gates
 * the PREVIOUS sublayer computed, so the two halves are separate ops there. */
int ref_mhc_mix(const RadArgs* a, RadStream) { return mhc_pre_or_mix(a, true); }

/* x[i] = sum over the hc streams of pre[s] * h[s, i], accumulated in f32 and rounded once. */
int ref_mhc_collapse(const RadArgs* a, RadStream) {
    if (!have(a, 3)) return RAD_E_INVAL;
    const int64_t n = p_int(a, "n", 0), hc = p_int(a, "hc", 0);
    if (n <= 0 || hc < 2 || hc > 8) return RAD_E_SHAPE;
    const auto &h = a->t[0], &pre = a->t[1], &x = a->t[2];
    if (h.rank != 2 || h.shape[0] < 1 || !matrix(h, h.shape[0], hc * n) ||
        !matrix(pre, h.shape[0], hc) || pre.dtype != RAD_F32 || !matrix(x, h.shape[0], n))
        return RAD_E_SHAPE;
#pragma omp parallel for schedule(static)
    for (int64_t r = 0; r < h.shape[0]; ++r)
        for (int64_t i = 0; i < n; ++i) {
            float v = 0;
            for (int64_t j = 0; j < hc; ++j)
                v += ldt(&pre, rowoff(&pre, r, hc) + j * laststride(&pre)) *
                     ldt(&h, rowoff(&h, r, hc * n) + (j * n + i) * laststride(&h));
            stt(&x, rowoff(&x, r, n) + i * laststride(&x), v);
        }
    return RAD_OK;
}

/* ERNIE-5.5 learned mHC output contraction:
 *   inv = 1 / (sqrt(mean(h^2)) + eps)   [or rsqrt(mean + eps) when eps_outside=0]
 *   p_m = sigmoid((h . fn[m]) * inv * scale[m] + base[m]) + hc_eps
 *   x[i] = sum_m p_m * h[m, i] */
int ref_mhc_head(const RadArgs* a, RadStream) {
    if (!have(a, 5)) return RAD_E_INVAL;
    const int64_t n = p_int(a, "n", 0), hc = p_int(a, "hc", 0);
    const float eps = p_f32(a, "eps", 0), heps = p_f32(a, "hc_eps", 0);
    const int64_t eps_outside = p_int(a, "eps_outside", 1);
    if (n <= 0 || hc < 2 || hc > 8 || !std::isfinite(eps) || !std::isfinite(heps) ||
        eps <= 0.0f || heps < 0.0f)
        return RAD_E_SHAPE;
    const auto &h = a->t[0], &fn = a->t[1], &scale = a->t[2], &base = a->t[3], &x = a->t[4];
    if (h.rank != 2 || h.shape[0] < 1) return RAD_E_SHAPE;
    const int64_t rows = h.shape[0], width = hc * n;
    if (!matrix(h, rows, width) || !matrix(fn, hc, width) || fn.dtype != RAD_F32 ||
        scale.rank != 1 || scale.dtype != RAD_F32 || numel(&scale) != hc ||
        base.rank != 1 || base.dtype != RAD_F32 || numel(&base) != hc || !matrix(x, rows, n))
        return RAD_E_SHAPE;
#pragma omp parallel for schedule(static)
    for (int64_t r = 0; r < rows; ++r) {
        float coeff[8], p[8];
        project_rms_row(h, fn, r, width, hc, eps, eps_outside != 0, coeff);
        const int64_t ss = laststride(&scale), bs = laststride(&base);
        for (int64_t j = 0; j < hc; ++j)
            p[j] = act_sigmoid(coeff[j] * ldt(&scale, j * ss) + ldt(&base, j * bs)) + heps;
        collapse_row(h, p, x, r, n, hc);
    }
    return RAD_OK;
}

/* ================================================================== DeepSeek-V4.1 looped depth
 * Entry and LoopCD (docs/LOOPED-DEPTH.md §2). A row is one (token, stream): stream j of token t is
 * columns [j*n, (j+1)*n) of the [M, hc*n] operands, and row r = t*hc + j of the [M*hc, ...] ones.
 * rms(x) = sqrt(mean(x^2) + eps) over a row; f32 throughout, each output rounded once. */
namespace {
struct LoopRows {
    int64_t n, hc;
    float at(const RadTensor& x, int64_t r, int64_t i) const {   /* [M, hc*n] at row r, column i */
        return ldt(&x, rowoff(&x, r / hc, hc * n) + ((r % hc) * n + i) * laststride(&x));
    }
    int64_t off(const RadTensor& x, int64_t r, int64_t i) const {
        return rowoff(&x, r / hc, hc * n) + ((r % hc) * n + i) * laststride(&x);
    }
    float rms(const RadTensor& x, int64_t r, float eps) const {
        float ss = 0;
        for (int64_t i = 0; i < n; ++i) { const float v = at(x, r, i); ss += v * v; }
        return std::sqrt(ss / (float)n + eps);
    }
};
}

/* pair[r] = [s/rms(s), a/rms(a)] (ns then na); stats[r] = {rms(a), rms(s), rms(ns)}, ns in f32. */
int ref_ds41_loop_entry_prep(const RadArgs* a, RadStream) {
    if (!have(a, 4)) return RAD_E_INVAL;
    const LoopRows L{ p_int(a, "n", 0), p_int(a, "hc", 0) };
    const float eps = p_f32(a, "eps", 0);
    if (L.n <= 0 || L.hc < 1 || !std::isfinite(eps) || eps <= 0.0f) return RAD_E_SHAPE;
    const auto &x = a->t[0], &s = a->t[1], &pair = a->t[2], &st = a->t[3];
    if (x.rank != 2 || x.shape[0] < 1) return RAD_E_SHAPE;
    const int64_t M = x.shape[0], R = M * L.hc, n = L.n;
    if (!matrix(x, M, L.hc * n) || !matrix(s, M, L.hc * n) || !rows_of(pair, R, 2 * n) ||
        !matrix(st, R, 3) || st.dtype != RAD_F32)
        return RAD_E_SHAPE;
#pragma omp parallel for schedule(static)
    for (int64_t r = 0; r < R; ++r) {
        const float ra = L.rms(x, r, eps), rs = L.rms(s, r, eps);
        const int64_t pb = rowoff(&pair, r, 2 * n), ps = laststride(&pair);
        float ss = 0;
        for (int64_t i = 0; i < n; ++i) {
            const float ns = L.at(s, r, i) / rs;
            ss += ns * ns;
            stt(&pair, pb + i * ps, ns);
            stt(&pair, pb + (n + i) * ps, L.at(x, r, i) / ra);
        }
        const int64_t sb = rowoff(&st, r, 3), sst = laststride(&st);
        stt(&st, sb, ra);
        stt(&st, sb + sst, rs);
        stt(&st, sb + 2 * sst, std::sqrt(ss / (float)n + eps));
    }
    return RAD_OK;
}

/* out = a + (tanh_gs[j]*(s_hat - a) + gm[j]*delta), s_hat = (s/rms(s)) * (rms(a)/rms(ns)), the rms
 * values from stats. Where the bracket is zero (both gates zero) a is stored as read, so zero
 * gates give a bit for bit (a -0 included). out may alias a. */
int ref_ds41_loop_entry_mix(const RadArgs* a, RadStream) {
    if (!have(a, 7)) return RAD_E_INVAL;
    const LoopRows L{ p_int(a, "n", 0), p_int(a, "hc", 0) };
    if (L.n <= 0 || L.hc < 1) return RAD_E_SHAPE;
    const auto &x = a->t[0], &s = a->t[1], &d = a->t[2], &tg = a->t[3], &gm = a->t[4];
    const auto &st = a->t[5], &y = a->t[6];
    if (x.rank != 2 || x.shape[0] < 1) return RAD_E_SHAPE;
    const int64_t M = x.shape[0], R = M * L.hc, n = L.n;
    if (!matrix(x, M, L.hc * n) || !matrix(s, M, L.hc * n) || !matrix(d, R, n) ||
        !matrix(tg, L.hc, n) || tg.dtype != RAD_F32 || !matrix(gm, L.hc, n) ||
        gm.dtype != RAD_F32 || !matrix(st, R, 3) || st.dtype != RAD_F32 ||
        !matrix(y, M, L.hc * n))
        return RAD_E_SHAPE;
#pragma omp parallel for schedule(static)
    for (int64_t r = 0; r < R; ++r) {
        const int64_t sb = rowoff(&st, r, 3), sst = laststride(&st), j = r % L.hc;
        const float ra = ldt(&st, sb), rs = ldt(&st, sb + sst), rns = ldt(&st, sb + 2 * sst);
        const float k = ra / rns;
        const int64_t db = rowoff(&d, r, n), ds = laststride(&d);
        const int64_t gb = rowoff(&tg, j, n), gs = laststride(&tg);
        const int64_t mb = rowoff(&gm, j, n), ms = laststride(&gm);
        for (int64_t i = 0; i < n; ++i) {
            const float av = L.at(x, r, i), sh = (L.at(s, r, i) / rs) * k;
            const float u = ldt(&tg, gb + i * gs) * (sh - av) + ldt(&gm, mb + i * ms) * ldt(&d, db + i * ds);
            stt(&y, L.off(y, r, i), u == 0.0f ? av : av + u);
        }
    }
    return RAD_OK;
}

/* pushed = s + omega*(s - ref); out = pushed * (rms(s)/rms(pushed)). omega 0 copies s. out may
 * alias s. */
int ref_ds41_loop_cd(const RadArgs* a, RadStream) {
    if (!have(a, 3)) return RAD_E_INVAL;
    const LoopRows L{ p_int(a, "n", 0), p_int(a, "hc", 0) };
    const float eps = p_f32(a, "eps", 0), om = p_f32(a, "omega", 0);
    if (L.n <= 0 || L.hc < 1 || !std::isfinite(eps) || eps <= 0.0f || !std::isfinite(om))
        return RAD_E_SHAPE;
    const auto &s = a->t[0], &ref = a->t[1], &y = a->t[2];
    if (s.rank != 2 || s.shape[0] < 1) return RAD_E_SHAPE;
    const int64_t M = s.shape[0], R = M * L.hc, n = L.n;
    if (!matrix(s, M, L.hc * n) || !matrix(ref, M, L.hc * n) || !matrix(y, M, L.hc * n))
        return RAD_E_SHAPE;
#pragma omp parallel for schedule(static)
    for (int64_t r = 0; r < R; ++r) {
        if (om == 0.0f) {
            for (int64_t i = 0; i < n; ++i) stt(&y, L.off(y, r, i), L.at(s, r, i));
            continue;
        }
        const float rs = L.rms(s, r, eps);
        float ss = 0;
        for (int64_t i = 0; i < n; ++i) {
            const float sv = L.at(s, r, i), p = sv + om * (sv - L.at(ref, r, i));
            ss += p * p;
        }
        const float k = rs / std::sqrt(ss / (float)n + eps);
        for (int64_t i = 0; i < n; ++i) {
            const float sv = L.at(s, r, i), p = sv + om * (sv - L.at(ref, r, i));
            stt(&y, L.off(y, r, i), p * k);
        }
    }
    return RAD_OK;
}

/* The looped Qwen4-Exp adapter's Entry and cross-pass mixer (docs/LOOPED-QWEN4EXP.md), one op:
 *   out = x + (cx[j]*x + cd[j]*delta + cs[j]*(s/rms(s))*rms(x))
 * per (token, stream) row; s and cs are absent together (the mixer), and their term is then 0.
 * Where the bracket is zero x is stored as read, so zero gates give x bit for bit. out may alias x
 * or s: a row's rms values are taken before any of it is written. */
int ref_loop_mix(const RadArgs* a, RadStream) {
    if (!a || !a->t || a->n_t < 7) return RAD_E_INVAL;      /* s and cs may be absent */
    for (const int i : { 0, 2, 3, 4, 6 }) if (!rad_arg_in(a, i)) return RAD_E_INVAL;
    const LoopRows L{ p_int(a, "n", 0), p_int(a, "hc", 0) };
    const float eps = p_f32(a, "eps", 0);
    if (L.n <= 0 || L.hc < 1 || !std::isfinite(eps) || eps <= 0.0f) return RAD_E_SHAPE;
    const auto present = [](const RadTensor& t) { return t.data && t.dtype != RAD_DT_INVALID; };
    const auto &x = a->t[0], &s = a->t[1], &d = a->t[2], &cx = a->t[3], &cd = a->t[4];
    const auto &cs = a->t[5], &y = a->t[6];
    const bool hs = present(s);
    if (hs != present(cs)) return RAD_E_INVAL;
    if (x.rank != 2 || x.shape[0] < 1) return RAD_E_SHAPE;
    const int64_t M = x.shape[0], R = M * L.hc, n = L.n;
    const auto gate = [&](const RadTensor& t) { return matrix(t, L.hc, n) && t.dtype == RAD_F32; };
    if (!matrix(x, M, L.hc * n) || (hs && !matrix(s, M, L.hc * n)) || !matrix(d, M, L.hc * n) ||
        !gate(cx) || !gate(cd) || (hs && !gate(cs)) || !matrix(y, M, L.hc * n))
        return RAD_E_SHAPE;
#pragma omp parallel for schedule(static)
    for (int64_t r = 0; r < R; ++r) {
        const int64_t j = r % L.hc;
        const float k = hs ? L.rms(x, r, eps) / L.rms(s, r, eps) : 0.0f;
        for (int64_t i = 0; i < n; ++i) {
            const float xv = L.at(x, r, i);
            float u = ldt(&cx, rowoff(&cx, j, n) + i * laststride(&cx)) * xv +
                      ldt(&cd, rowoff(&cd, j, n) + i * laststride(&cd)) * L.at(d, r, i);
            if (hs) u += ldt(&cs, rowoff(&cs, j, n) + i * laststride(&cs)) * (L.at(s, r, i) * k);
            stt(&y, L.off(y, r, i), u == 0.0f ? xv : xv + u);
        }
    }
    return RAD_OK;
}
