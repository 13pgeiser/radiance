/* lq_gptq.cpp -- the Hessian side of GPTQ and the sequential loop. See lq_gptq.h. */
#include "lq_gptq.h"
#include "lq_hess.h"

#include <algorithm>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <vector>

namespace lq {

namespace {

/* H is damped and factored into upper U with U^T U = H^-1, the form the sequential loop wants:
 * column i's error is divided by U[i][i] and spread over columns j > i with weight U[i][j] (Frantar
 * et al.'s formulation). With J the order reversal and L L^T = J H J, U = J L^-1 J: L^-1 is lower,
 * so U is upper, and U^T U = J L^-T L^-1 J = J (J H J)^-1 J = H^-1. One Cholesky and one triangular
 * inverse, each K^3/6 multiply-adds, blocked and over threads: a 17408-wide down projection's
 * factor is a minute, where the unblocked Cholesky, full inverse and second Cholesky took hours.
 * Double throughout: a Cholesky is K^3/6 accumulations deep, and f32 loses real conditioning on a
 * matrix near-singular in the directions a rotation flattened. */

/* sum_t a[t] b[t] in a fixed order, four running sums and then theirs, so the bytes do not depend
 * on the thread count or on the width the compiler vectorises at. */
double dot(const double* a, const double* b, int64_t n) {
    double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
    int64_t t = 0;
    for (; t + 4 <= n; t += 4) {
        s0 += a[t] * b[t];
        s1 += a[t + 1] * b[t + 1];
        s2 += a[t + 2] * b[t + 2];
        s3 += a[t + 3] * b[t + 3];
    }
    for (; t < n; ++t) s0 += a[t] * b[t];
    return (s0 + s1) + (s2 + s3);
}

/* A = L L^T in place, L lower, right-looking over blocks of 96 columns: the block's own Cholesky,
 * the rows below it solved against it, then the trailing matrix less the panel's outer product.
 * That update is nearly all the work; its rows are independent, and it reads the panel copied out
 * contiguous. The upper triangle is left as it was and not read again. */
bool chol_lower(std::vector<double>& a, int64_t k) {
    const int64_t nb = 96;
    std::vector<double> p;
    for (int64_t b0 = 0; b0 < k; b0 += nb) {
        const int64_t b1 = std::min(k, b0 + nb), w = b1 - b0;
        for (int64_t i = b0; i < b1; ++i)
            for (int64_t j = b0; j <= i; ++j) {
                const double s = a[(size_t)(i * k + j)] -
                                 dot(&a[(size_t)(i * k + b0)], &a[(size_t)(j * k + b0)], j - b0);
                if (i == j) {
                    if (!(s > 0.0)) return false;
                    a[(size_t)(i * k + i)] = std::sqrt(s);
                } else {
                    a[(size_t)(i * k + j)] = s / a[(size_t)(j * k + j)];
                }
            }
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (int64_t i = b1; i < k; ++i) {
            double* x = &a[(size_t)(i * k + b0)];
            for (int64_t j = 0; j < w; ++j) {
                const double* l = &a[(size_t)((b0 + j) * k + b0)];
                x[j] = (x[j] - dot(x, l, j)) / l[j];
            }
        }
        p.resize((size_t)((k - b1) * w));
        for (int64_t i = b1; i < k; ++i)
            std::memcpy(&p[(size_t)((i - b1) * w)], &a[(size_t)(i * k + b0)], (size_t)w * sizeof(double));
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 16)
#endif
        for (int64_t i = b1; i < k; ++i) {
            const double* pi = &p[(size_t)((i - b1) * w)];
            double* row = &a[(size_t)(i * k)];
            for (int64_t j = b1; j <= i; ++j) row[j] -= dot(pi, &p[(size_t)((j - b1) * w)], w);
        }
    }
    return true;
}

/* L lower (chol_lower's) -> U = J L^-1 J, upper, into `u` (zeroed, k x k). Row r of L^-1 solves
 * m L = e_r: backward over s, m[s] /= L[s][s], then m[t] -= m[s] L[s][t] for t < s, an update along
 * L's row s. Four rows run together so each row of L is read once for the four; groups of rows are
 * independent, the largest first since a row's cost grows as r^2. Row r of L^-1 is row k-1-r of U,
 * reversed. */
void upper_inverse(const std::vector<double>& l, int64_t k, float* u) {
    const int64_t G = 4, ng = (k + G - 1) / G;
#ifdef _OPENMP
#pragma omp parallel
#endif
    {
        std::vector<double> m((size_t)(G * k));
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
        for (int64_t g = ng - 1; g >= 0; --g) {
            const int64_t r0 = g * G, n = std::min(G, k - r0);
            std::fill(m.begin(), m.begin() + n * k, 0.0);
            for (int64_t q = 0; q < n; ++q) m[(size_t)(q * k + r0 + q)] = 1.0;
            for (int64_t s = r0 + n - 1; s >= 0; --s) {
                const double* ls = &l[(size_t)(s * k)];
                for (int64_t q = std::max<int64_t>(0, s - r0); q < n; ++q) {
                    double* mq = &m[(size_t)(q * k)];
                    const double v = (mq[s] /= ls[s]);
                    for (int64_t t = 0; t < s; ++t) mq[t] -= v * ls[t];
                }
            }
            for (int64_t q = 0; q < n; ++q) {
                const int64_t r = r0 + q;
                float* ur = u + (size_t)((k - 1 - r) * k);
                for (int64_t c = 0; c <= r; ++c) ur[k - 1 - c] = (float)m[(size_t)(q * k + c)];
            }
        }
    }
}

struct Cache {
    std::mutex mu;
    std::map<std::string, Gram> f;   /* null = looked and found nothing */
};

Cache& cache() {
    static Cache c;
    return c;
}

}  /* namespace */

std::vector<int32_t> gptq_act_order(const char* dir, const char* name, int64_t K, int64_t domain) {
    std::vector<int32_t> perm((size_t)K);
    for (int64_t i = 0; i < K; ++i) perm[(size_t)i] = (int32_t)i;
    if (!dir || !*dir || !name || !*name || K <= 0) return perm;
    std::vector<double> acc;
    if (!calib_sum(dir, calib_resolve(dir, name, K), K, domain, &acc)) return perm;
    /* Largest input energy first, ties in column order. The recursion absorbs error best early,
     * so the costliest columns are quantised while every later column can still take it. */
    std::stable_sort(perm.begin(), perm.end(), [&](int32_t x, int32_t y) {
        return acc[(size_t)x * (size_t)K + (size_t)x] > acc[(size_t)y * (size_t)K + (size_t)y];
    });
    return perm;
}

Gram gptq_factor(const char* dir, const char* name, int64_t K, int64_t domain, double damp,
                 const int32_t* perm) {
    if (!dir || !*dir || !name || !*name || K <= 0) return nullptr;
    const std::string stem = calib_resolve(dir, name, K);
    /* Only a layer's pooled factor, which its experts share, is kept (calib_shared). */
    const bool layer = stem == calib_stem(name) && calib_shared(name);
    char dk[32];
    std::snprintf(dk, sizeof dk, "%.17g", damp);
    const std::string key = std::string(dir) + "|" + stem + "|" + std::to_string(K) + "|" +
                            std::to_string(domain) + "|" + dk + (perm ? "|act" : "");

    /* A layer's factor is shared by its experts, so it is built once under the lock and cached.
     * An expert's own, or a dense weight's, is built for its one call outside the lock, so they
     * factor in parallel. */
    Cache& c = cache();
    std::unique_lock<std::mutex> lk(c.mu, std::defer_lock);
    if (layer) {
        lk.lock();
        auto it = c.f.find(key);
        if (it != c.f.end()) return it->second;
    }
    auto keep = [&](Gram u) {
        if (layer) c.f.emplace(key, u);
        return u;
    };

    std::vector<double> acc;
    const int found = calib_sum(dir, stem, K, domain, &acc);
    if (!found) {
        std::fprintf(stderr, "libquant: no calibration for '%s' in %s (looked for gram.r*.%s.bin); "
                             "rounding it to nearest\n", name, dir, stem.c_str());
        return keep(nullptr);
    }
    /* Under act order the factor is of P H P^T, since the recursion runs over columns in
     * quantisation order. */
    if (perm) {
        std::vector<double> p((size_t)(K * K));
        for (int64_t i = 0; i < K; ++i)
            for (int64_t j = 0; j < K; ++j)
                p[(size_t)(i * K + j)] = acc[(size_t)perm[i] * (size_t)K + (size_t)perm[j]];
        acc.swap(p);
    }

    double tr = 0.0;
    int64_t dead = 0;
    for (int64_t i = 0; i < K; ++i) {
        if (!(acc[(size_t)(i * K + i)] > 0.0)) ++dead;
        tr += acc[(size_t)(i * K + i)];
    }
    /* A dead column is a channel the corpus never exercised: its diagonal is zero, the Cholesky
     * would fail on it, and the calibration says nothing about it. It gets the mean diagonal, so
     * the recursion does not spend other columns' error on it. */
    const double mean = tr / (double)K;
    const double lam  = damp * mean;
    for (int64_t i = 0; i < K; ++i) {
        double& d = acc[(size_t)(i * K + i)];
        if (!(d > 0.0)) d = mean;
        d += lam;
    }
    if (dead)
        std::fprintf(stderr, "libquant: %lld of %lld columns of '%s' were never exercised by the "
                             "calibration corpus\n", (long long)dead, (long long)K, stem.c_str());
    /* J H J is H's flat array reversed. */
    std::reverse(acc.begin(), acc.end());
    if (!chol_lower(acc, K)) {
        std::fprintf(stderr, "libquant: the Hessian for '%s' is not positive definite even "
                             "damped; rounding it to nearest\n", stem.c_str());
        return keep(nullptr);
    }
    auto u = std::make_shared<std::vector<float>>((size_t)(K * K), 0.0f);
    upper_inverse(acc, K, u->data());
    /* Once per factor a layer's experts share, and once per dense weight, so a convert log says
     * which weights GPTQ took; an expert's own factor would be a line per expert. */
    if (layer || !calib_shared(name))
        std::fprintf(stderr, "libquant: GPTQ quantises '%s' against %d calibration file(s), "
                             "K=%lld\n", stem.c_str(), found, (long long)K);
    return keep(u);
}

void gptq_quantise(const Grid& g, float* w, int32_t* codes, const Scales& scales, int64_t N,
                   int64_t K, const float* u) {
    if (!w || !codes || N <= 0 || K <= 0) return;
    auto one = [&](int64_t n, int64_t i, float v) -> float {
        const BlockScale& b = scales.at(n, i);
        const int c = grid_code(g, b, v);
        codes[(size_t)(n * K + i)] = c;
        return grid_decode(g, b, c);
    };

    if (!u) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (int64_t n = 0; n < N; ++n)
            for (int64_t i = 0; i < K; ++i) w[(size_t)(n * K + i)] = one(n, i, w[(size_t)(n * K + i)]);
        return;
    }

    /* Column blocks outside, rows inside. Rows are independent and are the parallelism, but a row
     * running all of K alone would stream all K^2 of `u`. With the block loop outside, all rows
     * work on the same columns together and the shared 128 x K slice of `u` stays in cache.
     *
     * The updates are element-wise, so `omp simd` changes no bytes; it is there because -O2 does
     * not vectorise them (`wr` and `ur` might alias), and vectorised the loop runs ~2.6x faster. */
    const int64_t B = 128;
    std::vector<float> err((size_t)(N * B));
    for (int64_t b0 = 0; b0 < K; b0 += B) {
        const int64_t b1 = (b0 + B < K) ? b0 + B : K;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (int64_t n = 0; n < N; ++n) {
            float* wr = w + (size_t)(n * K);
            float* er = err.data() + (size_t)(n * B);
            for (int64_t i = b0; i < b1; ++i) {
                const float* ur = u + (size_t)(i * K);
                const float d = ur[i];
                const float v = wr[i];
                const float dq = one(n, i, v);
                wr[i] = dq;
                /* d is U[i][i], the reciprocal of a Cholesky diagonal: positive. */
                const float e = (v - dq) / d;
                er[i - b0] = e;
#ifdef _OPENMP
#pragma omp simd
#endif
                for (int64_t j = i + 1; j < b1; ++j) wr[j] -= e * ur[j];
            }
            for (int64_t t = b0; t < b1; ++t) {
                const float e = er[t - b0];
                const float* ur = u + (size_t)(t * K);
#ifdef _OPENMP
#pragma omp simd
#endif
                for (int64_t j = b1; j < K; ++j) wr[j] -= e * ur[j];
            }
        }
    }
}

void gptq_refine(const Grid& g, const float* x, float* w, int32_t* codes, const Scales& scales,
                 int64_t N, int64_t K, const float* h, double damp, int passes) {
    if (!x || !w || !codes || !h || N <= 0 || K <= 0 || passes <= 0) return;
    /* Same damping as gptq_factor, so both minimise the same form: lambda is `damp` times the mean
     * diagonal, and an unexercised column takes the mean as its diagonal. `ad` is what the form
     * adds to H's diagonal, `dg` the resulting diagonal. */
    double tr = 0.0;
    for (int64_t i = 0; i < K; ++i) tr += h[(size_t)(i * K + i)];
    const double mean = tr / (double)K;
    const float lam = (float)(damp * mean);
    std::vector<float> ad((size_t)K), dg((size_t)K);
    for (int64_t i = 0; i < K; ++i) {
        const float d = h[(size_t)(i * K + i)];
        ad[(size_t)i] = (d > 0.0f ? 0.0f : (float)mean) + lam;
        dg[(size_t)i] = (d > 0.0f ? d : (float)mean) + lam;
    }
    /* G = E (H + diag(ad)) for all rows by the deterministic blocked product; each row then keeps
     * its G current by adding one row of it per code that moves. */
    std::vector<float> e((size_t)(N * K)), gm((size_t)(N * K));
    for (size_t i = 0; i < e.size(); ++i) e[i] = w[i] - x[i];
    mat_hess(e.data(), N, K, h, gm.data());
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int64_t n = 0; n < N; ++n) {
        float* er = e.data() + (size_t)(n * K);
        float* gr = gm.data() + (size_t)(n * K);
        const float* xr = x + (size_t)(n * K);
        float* wr = w + (size_t)(n * K);
        int32_t* cr = codes + (size_t)(n * K);
        for (int64_t j = 0; j < K; ++j) gr[j] += ad[(size_t)j] * er[j];
        for (int pass = 0; pass < passes; ++pass) {
            int64_t moved = 0;
            for (int64_t j = 0; j < K; ++j) {
                const float hj = dg[(size_t)j];
                /* The row's gradient at j less column j's own term, over the diagonal. */
                const float t = xr[j] - (gr[j] - er[j] * hj) / hj;
                const BlockScale& b = scales.at(n, j);
                const int c = grid_code(g, b, t);
                if (c == cr[j]) continue;
                const float dq = grid_decode(g, b, c);
                const float d = (dq - xr[j]) - er[j];
                /* Only a strict improvement moves a code: the form changes by d (2 g_j + d hj),
                 * g_j the current gradient; a tie keeps GPTQ's choice. */
                if (!(d * (2.0f * gr[j] + d * hj) < 0.0f)) continue;
                const float* hr = h + (size_t)(j * K);
                for (int64_t t2 = 0; t2 < K; ++t2) gr[t2] += d * hr[t2];
                gr[j] += ad[(size_t)j] * d;
                er[j] += d;
                wr[j] = dq;
                cr[j] = c;
                ++moved;
            }
            if (!moved) break;
        }
    }
}

}  /* namespace lq */
