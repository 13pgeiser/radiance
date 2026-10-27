/* ggml_cases.h -- weights drawn as integers in llama.cpp's Q8_0, Q4_K and Q6_K, packed into the
 * planes libquant's ggml quantiser writes (r4d_ggml_form.h) and stored by the real layout hooks,
 * shared by tests/r4d_emu/test_ggml.cpp (the GEMMs) and test_ggml_rows.cpp (the vocabulary
 * tables). Every reference value is the drawn integers' in double, never the planes'.
 */
#pragma once

#include "rad_abi.h"
#include "rad_plugin.h"
#include "r4d_ggml_form.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace ggml_cases {

/* r4d_ggml's enumerators, as a kernel template's name spells the form. */
static const char* const kFormName[] = { "Q8_0", "Q4_K", "Q6_K" };
static_assert(sizeof kFormName / sizeof kFormName[0] == r4d_ggml::kNumForms,
              "a name for every form of r4d_ggml_form.h");

/* A kernel template's name at a form, as R4D_EMIT spells the instantiation. */
static inline std::string kernel(const char* base, int form) {
    return std::string(base) + "<r4d_ggml::" + kFormName[form] + ">";
}

static inline double f16(uint16_t h) { return rad_f16_to_f32(h); }

static inline RadParam pint(const char* k, long long v) {
    RadParam p{};
    p.key = k;
    p.kind = RAD_P_INT;
    p.ival = v;
    return p;
}
static inline RadParam pstr(const char* k, const char* v) {
    RadParam p{};
    p.key = k;
    p.kind = RAD_P_STR;
    p.sval = v;
    return p;
}
static inline RadParam pf64(const char* k, double v) {
    RadParam p{};
    p.key = k;
    p.kind = RAD_P_F64;
    p.dval = v;
    return p;
}

/* [r0], or [r0, r1] with row pitch `ld` (0: tight). */
static inline RadTensor tensor(void* p, uint32_t dt, int64_t r0, int64_t r1, int64_t ld = 0) {
    RadTensor t{};
    t.data = p;
    t.dtype = dt;
    t.rank = r1 ? 2 : 1;
    t.shape[0] = r0;
    t.shape[1] = r1;
    t.stride[0] = r1 ? (ld ? ld : r1) : 1;
    t.stride[1] = 1;
    return t;
}

/* How many integers a plane's dtype holds, from `*lo` up. */
static inline int ints_of(uint32_t dt, int* lo) {
    int s = 0;
    rad_dtype_packed_int(dt, &s);
    const int range = 1 << rad_dtype_bits(dt);
    *lo = dt == RAD_I8 || s ? -range / 2 : 0;
    return range;
}

/* A weight [N, K] drawn as integers, and its planes in the form's encoding. A form's scale chain
 * is an f16 super-scale d, at the K-quants after an integer scale sc per group; its minimum chain,
 * where it has one, the same with mn and dmin. */
struct Drawn {
    int form, N, K;
    std::vector<int> code;             /* [N][K] */
    std::vector<int> sc, mn;           /* [N][K/group]; sc at two scale levels, mn with a minimum */
    std::vector<uint16_t> d, dmin;     /* [N][K/dblock()]; dmin with a minimum */
    RadEncoding enc;
    std::vector<std::vector<uint8_t>> plane;
    std::vector<int64_t> cols;

    const r4d_ggml::Form& f() const { return r4d_ggml::kForms[form]; }
    int group() const { return (int)f().group; }
    int dblock() const { return (int)f().block[f().n_scale]; }
    bool two_levels() const { return f().n_scale > 1; }
    bool minimum() const { return f().n_planes > f().n_scale + 1; }
    size_t at_d(int n, int k) const { return (size_t)n * (K / dblock()) + k / dblock(); }
    size_t at_g(int n, int k) const { return (size_t)n * (K / group()) + k / group(); }
    /* The scale term code * d (* sc) and the minimum term dmin * mn. */
    double scaled(int n, int k) const {
        const double c = code[(size_t)n * K + k] * f16(d[at_d(n, k)]);
        return two_levels() ? c * sc[at_g(n, k)] : c;
    }
    double minus(int n, int k) const {
        return minimum() ? f16(dmin[at_d(n, k)]) * mn[at_g(n, k)] : 0.0;
    }
    double w(int n, int k) const { return scaled(n, k) - minus(n, k); }
    /* What an f32 rounding of the value scales by: the magnitudes of both terms. */
    double mag(int n, int k) const { return std::fabs(scaled(n, k)) + std::fabs(minus(n, k)); }
    RadTensor t(int i) const {
        return tensor(const_cast<uint8_t*>(plane[(size_t)i].data()), enc.plane[i].dtype, N,
                      cols[(size_t)i]);
    }
};

/* Codes, first-level scales and minimums over their full ranges; f16 super-scales of either sign,
 * about one in thirteen zero and one subnormal, the rest normal at biased exponents
 * [exp0, exp0 + nexp): a GEMM weight's over [2^-9, 2^-3), a table's over all of f16. With `cycle`
 * the first rows hold every code value at every position, row n column k the (n + k)-th. */
static inline Drawn draw(int form, int N, int K, std::mt19937& rng, int exp0 = 6, int nexp = 6,
                         bool cycle = false) {
    const r4d_ggml::Form& f = r4d_ggml::kForms[form];
    Drawn w;
    w.form = form;
    w.N = N;
    w.K = K;
    int lo;
    const int range = ints_of(f.dt[0], &lo);
    w.code.resize((size_t)N * K);
    for (int n = 0; n < N; ++n)
        for (int k = 0; k < K; ++k)
            w.code[(size_t)n * K + k] =
                lo + (cycle && n < range ? (n + k) % range : (int)(rng() % range));
    const auto level = [&](int i, std::vector<int>& v) {
        int l;
        const int r = ints_of(f.dt[i], &l);
        v.resize((size_t)N * (K / w.group()));
        for (int& x : v) x = l + (int)(rng() % r);
    };
    if (w.two_levels()) level(1, w.sc);
    if (w.minimum()) level(f.n_scale + 1, w.mn);
    auto super = [&] {
        const uint32_t h = rng();
        const uint16_t sign = (uint16_t)(h & 0x8000u);
        if (h % 13 == 5) return sign;
        if (h % 13 == 7) return (uint16_t)(sign | (1 + (h >> 4) % 1023));
        return (uint16_t)(sign | (((h >> 4) % nexp + exp0) << 10) | ((h >> 16) & 1023));
    };
    w.d.resize((size_t)N * (K / w.dblock()));
    for (uint16_t& x : w.d) x = super();
    if (w.minimum()) {
        w.dmin.resize(w.d.size());
        for (uint16_t& x : w.dmin) x = super();
    }

    rad_enc_clear(&w.enc);
    rad_enc_copy_str(w.enc.scheme, "affine");
    for (int i = 0; i < f.n_planes; ++i)
        rad_enc_add_plane(&w.enc, f.role[i], f.dt[i], 1, f.block[i]);
    w.plane.resize((size_t)f.n_planes);
    w.cols.resize((size_t)f.n_planes);
    for (int i = 0; i < f.n_planes; ++i) {
        const int64_t cols = K / f.block[i], rb = rad_enc_row_bytes(f.dt[i], cols);
        const bool min = std::strncmp(f.role[i], "min", 3) == 0;
        w.cols[(size_t)i] = cols;
        w.plane[(size_t)i].assign((size_t)(N * rb), 0);
        for (int n = 0; n < N; ++n) {
            uint8_t* row = w.plane[(size_t)i].data() + n * rb;
            for (int64_t c = 0; c < cols; ++c) {
                const size_t at = (size_t)n * cols + c;
                if (f.dt[i] == RAD_F16) {
                    ((uint16_t*)row)[c] = min ? w.dmin[at] : w.d[at];
                    continue;
                }
                const int v = i == 0 ? w.code[at] : min ? w.mn[at] : w.sc[at];
                rad_store_bits(row, rad_dtype_bits(f.dt[i]), c, (uint32_t)v);
            }
        }
    }
    return w;
}

struct Hooks {
    int (*layout)(const RadParam*, int, int, const RadEncoding*, const int*, const RadTensor*, int,
                  RadLayout*);
    int (*relayout)(const RadParam*, int, int, const RadEncoding*, const int*, const RadTensor*,
                    int, void*, int64_t);
    int (*unrelayout)(const RadParam*, int, int, const RadEncoding*, const int*, const void*,
                      int64_t, const RadTensor*, int);
};

/* `operand` as the hooks store it from planes [first, first + n) of `w`, whose unrelayout must
 * give those planes back byte for byte, and the layout. 0, or 1 with `why`. */
static inline int store(const Hooks& h, const RadParam* lp, int n_lp, int operand, const Drawn& w,
                        int first, int n, std::vector<uint8_t>* out, const char** why,
                        RadLayout* layout = nullptr) {
    int sel[RAD_ENC_MAX_PLANES];
    RadTensor pt[RAD_ENC_MAX_PLANES];
    for (int i = 0; i < n; ++i) {
        sel[i] = first + i;
        pt[i] = w.t(first + i);
    }
    RadLayout L{};
    if (h.layout(lp, n_lp, operand, &w.enc, sel, pt, n, &L) != RAD_OK || L.bytes <= 0) {
        *why = "layout refused";
        return 1;
    }
    if (layout) *layout = L;
    out->assign((size_t)L.bytes, 0xA5);
    if (h.relayout(lp, n_lp, operand, &w.enc, sel, pt, n, out->data(), L.bytes) != RAD_OK) {
        *why = "relayout refused";
        return 1;
    }
    std::vector<std::vector<uint8_t>> back((size_t)n);
    RadTensor bt[RAD_ENC_MAX_PLANES];
    for (int i = 0; i < n; ++i) {
        back[(size_t)i].assign(w.plane[(size_t)(first + i)].size(), 0xA5);
        bt[i] = pt[i];
        bt[i].data = back[(size_t)i].data();
    }
    if (h.unrelayout(lp, n_lp, operand, &w.enc, sel, out->data(), L.bytes, bt, n) != RAD_OK) {
        *why = "unrelayout refused";
        return 1;
    }
    for (int i = 0; i < n; ++i)
        if (back[(size_t)i] != w.plane[(size_t)(first + i)]) {
            *why = "unrelayout differs from the planes";
            return 1;
        }
    return 0;
}

}  // namespace ggml_cases
