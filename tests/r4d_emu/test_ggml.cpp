/* tests/r4d_emu: gemm_nt_q at q8_0a16, q4_ka16 and q6_ka16 (r4d_gemm_ggml_a16_nt_m64.hip and
 * r4d_gemm_ggml_a16_tiled.hip over the policies of r4d_ggml.h) on the host SIMT emulator, which
 * runs the f16 WMMA as the card does but for its summation order.
 *
 * The policies' pure parts are held to arithmetic first: every code value at every fragment element
 * must come out of bfrag as itself, and every field of a scale record out of S and O as d * sc and
 * dmin * m, the fields read with the ABI's own bit order (rad_load_bits), not the kernel's.
 *
 * Then the GEMM over weights drawn as integers and stored by the real hooks (ggml_cases.h), through
 * its band's plugin shim or its raw entry (the decode kernel at a forced split), the kernel and the
 * split that ran checked by name and block size. Every output is held to an f64 sum over the drawn
 * integers -- within one bf16 rounding plus the worst case of the f32 sums -- and the aggregate to
 * rel_l2 < 4e-3; the row past M must stay untouched. The cases are in run_cases. The two kernels
 * are never compared with each other: their sums run in different orders.
 *
 * Last, the refusals through both shims and both raw entries. None may launch.
 */
#include "rad_abi.h"
#include "rad_plugin.h"
#include "r4d_plugin.h"
#include "r4d.h"
#include "r4d_ggml.h"
#include "ggml_cases.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using ggml_cases::Drawn;
using ggml_cases::f16;
using ggml_cases::pint;
using ggml_cases::pstr;
using ggml_cases::tensor;

extern const char* emu_last_kernel;

static const ggml_cases::Hooks kHooks = { r4d_rad_layout_ggml, r4d_rad_relayout_ggml,
                                          r4d_rad_unrelayout_ggml };
static const int kTiledThreads = 256;

/* ------------------------------------------------------------------ the policies' pure parts */

typedef GgmlPolicy<r4d_ggml::Q8_0> P8;
typedef GgmlPolicy<r4d_ggml::Q4_K> P4;
typedef GgmlPolicy<r4d_ggml::Q6_K> P6;

static uint8_t byte_of(const ggml_u4& c, int b) { return (uint8_t)(c[b >> 2] >> (8 * (b & 3))); }

/* Q8_0: k step s, element e is byte 8s + e of the lane's 16, an i8 code. */
static int check_q8(const ggml_u4& c, int& shown) {
    int fails = 0;
    for (int s = 0; s < 2; ++s) {
        const ggml_v8h f = P8::bfrag(c, s);
        for (int e = 0; e < 8; ++e) {
            const double want = (double)(int8_t)byte_of(c, 8 * s + e);
            if ((double)f[e] != want) {
                if (shown++ < 8)
                    std::printf("FAIL Q8_0 frag s=%d e=%d: %g, want %g\n", s, e, (double)f[e],
                                want);
                ++fails;
            }
        }
    }
    return fails;
}

/* Q4_K: k step s is dword s, element e its nibble 2e (e < 4) or 2(e-4)+1, a u4 code. */
static int check_q4(const ggml_u4& c, int& shown) {
    int fails = 0;
    for (int s = 0; s < 4; ++s) {
        const ggml_v8h f = P4::bfrag(c, s);
        for (int e = 0; e < 8; ++e) {
            const int nib = e < 4 ? 2 * e : 2 * (e - 4) + 1;
            const double want = (double)((c[s] >> (4 * nib)) & 15u);
            if ((double)f[e] != want) {
                if (shown++ < 8)
                    std::printf("FAIL Q4_K frag s=%d e=%d: %g, want %g\n", s, e, (double)f[e],
                                want);
                ++fails;
            }
        }
    }
    return fails;
}

/* Q6_K: the nibble as Q4_K's, bit 4 and bit 5 at bit 8s + e of the two bit dwords, an i6 code. */
static int check_q6(const P6::Codes& c, int& shown) {
    int fails = 0;
    for (int s = 0; s < 4; ++s) {
        const ggml_v8h f = P6::bfrag(c, s);
        for (int e = 0; e < 8; ++e) {
            const int nib = e < 4 ? 2 * e : 2 * (e - 4) + 1;
            const int bit = 8 * s + e;
            const int raw = (int)((c.lo[s] >> (4 * nib)) & 15u) |
                            (int)(((c.hi[0] >> bit) & 1u) << 4) |
                            (int)(((c.hi[1] >> bit) & 1u) << 5);
            const double want = (double)(raw >= 32 ? raw - 64 : raw);
            if ((double)f[e] != want) {
                if (shown++ < 8)
                    std::printf("FAIL Q6_K frag s=%d e=%d: %g, want %g\n", s, e, (double)f[e],
                                want);
                ++fails;
            }
        }
    }
    return fails;
}

/* Every code value at every position, the other positions random. */
static int check_frags() {
    std::mt19937 rng(17);
    int fails = 0, shown = 0;
    auto rnd4 = [&] {
        return ggml_u4{ (unsigned)rng(), (unsigned)rng(), (unsigned)rng(), (unsigned)rng() };
    };
    auto rnd2 = [&] { return ggml_u2{ (unsigned)rng(), (unsigned)rng() }; };
    for (int pos = 0; pos < 16; ++pos)
        for (int v = 0; v < 256; ++v) {
            ggml_u4 c = rnd4();
            const int sh = 8 * (pos & 3);
            c[pos >> 2] = (c[pos >> 2] & ~(0xFFu << sh)) | ((unsigned)v << sh);
            fails += check_q8(c, shown);
        }
    for (int pos = 0; pos < 32; ++pos)
        for (int v = 0; v < 16; ++v) {
            ggml_u4 c = rnd4();
            const int w = pos >> 3, sh = 4 * (pos & 7);
            c[w] = (c[w] & ~(0xFu << sh)) | ((unsigned)v << sh);
            fails += check_q4(c, shown);
        }
    for (int s = 0; s < 4; ++s)
        for (int e = 0; e < 8; ++e)
            for (int code = -32; code < 32; ++code) {
                P6::Codes c{ rnd4(), rnd2() };
                const int nib = e < 4 ? 2 * e : 2 * (e - 4) + 1, bit = 8 * s + e;
                const unsigned raw = (unsigned)code & 63u;
                c.lo[s] = (c.lo[s] & ~(0xFu << (4 * nib))) | ((raw & 15u) << (4 * nib));
                c.hi[0] = (c.hi[0] & ~(1u << bit)) | (((raw >> 4) & 1u) << bit);
                c.hi[1] = (c.hi[1] & ~(1u << bit)) | (((raw >> 5) & 1u) << bit);
                fails += check_q6(c, shown);
            }
    return fails;
}

/* A finite f16 super-scale: any sign and exponent, the zero and the subnormals included. */
static uint16_t finite_f16(std::mt19937& rng) {
    uint16_t h;
    do h = (uint16_t)rng(); while (((h >> 10) & 31) == 31);
    return h;
}

static ggml_u4 u4_of(const uint8_t (&b)[16]) {
    ggml_u4 r;
    std::memcpy(&r, b, 16);
    return r;
}

/* Every field value at every field of a record, against the record's bytes read with the ABI's
 * bit order; every finite f16 as Q8_0's scale. */
static int check_records() {
    std::mt19937 rng(23);
    int fails = 0, shown = 0;
    auto bad = [&](const char* what, int j, double got, double want) {
        if (got == want) return;
        if (shown++ < 8) std::printf("FAIL %s j=%d: %.9g, want %.9g\n", what, j, got, want);
        ++fails;
    };
    for (uint32_t h = 0; h < 65536; ++h) {
        if (((h >> 10) & 31) == 31) continue;
        const P8::Rec r{ { h, (uint32_t)finite_f16(rng) } };
        bad("Q8_0 S", 0, (double)P8::S(r, 0), f16((uint16_t)h));
        bad("Q8_0 S", 1, (double)P8::S(r, 1), f16((uint16_t)r.d[1]));
    }
    for (int j = 0; j < 8; ++j)
        for (int v = 0; v < 64; ++v) {
            uint8_t b[16];
            for (uint8_t& x : b) x = (uint8_t)rng();
            rad_store_bits(b, 6, j, (uint32_t)v);
            rad_store_bits(b + 8, 6, j, (uint32_t)(63 - v));
            const uint16_t d = finite_f16(rng), dmin = finite_f16(rng);
            std::memcpy(b + 6, &d, 2);
            std::memcpy(b + 14, &dmin, 2);
            const ggml_u4 r = u4_of(b);
            for (int i = 0; i < 8; ++i) {
                bad("Q4_K S", i, (double)P4::S(r, i), f16(d) * (double)rad_load_bits(b, 6, i));
                bad("Q4_K O", i, (double)P4::O(r, i),
                    f16(dmin) * (double)rad_load_bits(b + 8, 6, i));
            }
        }
    for (int j = 0; j < 16; ++j)
        for (int v = -128; v < 128; ++v) {
            uint8_t b[16];
            for (uint8_t& x : b) x = (uint8_t)rng();
            b[j] = (uint8_t)v;
            const P6::Rec r{ u4_of(b), (uint32_t)finite_f16(rng) };
            for (int i = 0; i < 16; ++i)
                bad("Q6_K S", i, (double)P6::S(r, i), f16((uint16_t)r.d) * (double)(int8_t)b[i]);
        }
    return fails;
}

/* ------------------------------------------------------------------ the GEMM cases */

/* Operand 2 from the codes, operand 3 from every plane after them. */
static int store(const Drawn& w, int operand, std::vector<uint8_t>* out, const char** why) {
    const RadParam lp[4] = { pint("N", w.N), pint("K", w.K), pint("group", w.group()),
                             pstr("dtype", r4d_ggml::kForms[w.form].dtype) };
    const int first = operand == 2 ? 0 : 1, n = operand == 2 ? 1 : w.enc.n_planes - 1;
    return ggml_cases::store(kHooks, lp, 4, operand, w, first, n, out, why);
}

/* gemm_nt_q's operands [a, a_scale, b, b_scale, y, a_sum, b_ref], the f16-activation grids' way:
 * no a_scale, a_sum or b_ref. */
struct Launch {
    RadTensor t[7];
    RadParam p[6];
    RadArgs a;
    Launch(void* x, uint32_t xdt, void* wq, size_t wqb, void* ws, size_t wsb, void* y, uint32_t ydt,
           int M, int N, int K, int form) {
        t[0] = tensor(x, xdt, M, K);
        t[1] = RadTensor{};
        t[2] = tensor(wq, RAD_U8, (int64_t)wqb, 0);
        t[3] = tensor(ws, RAD_U8, (int64_t)wsb, 0);
        t[4] = tensor(y, ydt, M, N);
        t[5] = RadTensor{};
        t[6] = RadTensor{};
        p[0] = pint("M", M);
        p[1] = pint("N", N);
        p[2] = pint("K", K);
        p[3] = pint("group", r4d_ggml::kForms[form].group);
        p[4] = pstr("dtype", r4d_ggml::kForms[form].dtype);
        a = RadArgs{};
        a.t = t;
        a.n_t = 7;
        a.p = p;
        a.n_p = 5;
        a.world_size = 1;
    }
    void extra(RadParam q) { p[a.n_p++] = q; }
};

struct Case {
    int form, M, N, K;
    int sk;          /* the decode kernel's split that must run; 1 at the tiled kernel */
    bool forced;     /* through the raw entry (the decode kernel's at `sk`), else the shim */
    bool tiled;      /* the prefill kernel, r4d_gemm_ggml_a16_tiled */
};

static int run_case(const Case& c, int seed) {
    std::mt19937 rng((unsigned)(4000 + seed));
    const Drawn w = ggml_cases::draw(c.form, c.N, c.K, rng);
    char nm[128];
    std::snprintf(nm, sizeof nm, "%s %s M=%d N=%d K=%d sk=%d%s", r4d_ggml::kForms[c.form].dtype,
                  c.tiled ? "tiled" : "m64", c.M, c.N, c.K, c.sk, c.forced ? " (raw entry)" : "");
    std::vector<uint8_t> wq, ws;
    const char* why = "";
    if (store(w, 2, &wq, &why) || store(w, 3, &ws, &why)) {
        std::printf("FAIL %s: %s\n", nm, why);
        return 1;
    }
    std::vector<uint16_t> a((size_t)c.M * c.K);
    std::vector<double> av(a.size());
    for (size_t i = 0; i < a.size(); ++i) {
        /* multiples of 2^-10 over [-2, 2], exact in f16, every fifth row sixteen times wider */
        const double v = ((int)(rng() % 4097) - 2048) / 1024.0 * ((i / c.K) % 5 == 3 ? 16.0 : 1.0);
        a[i] = rad_f32_to_f16((float)v);
        av[i] = f16(a[i]);
    }
    std::vector<uint16_t> y((size_t)(c.M + 1) * c.N, 0x7fc0);   /* NaN, and a row past M */
    emu_last_kernel = "";
    const long ap = (long)(uintptr_t)a.data(), qp = (long)(uintptr_t)wq.data(),
               sp = (long)(uintptr_t)ws.data(), yp = (long)(uintptr_t)y.data();
    int rc;
    if (c.forced) {
        rc = c.tiled ? r4d_gemm_ggml_a16_tiled(ap, qp, sp, yp, c.M, c.K, c.N, c.form, 0)
                     : r4d_gemm_ggml_a16_nt_m64(ap, qp, sp, yp, c.M, c.K, c.N, c.form, c.sk, 0);
    } else {
        Launch l(a.data(), RAD_F16, wq.data(), wq.size(), ws.data(), ws.size(), y.data(), RAD_BF16,
                 c.M, c.N, c.K, c.form);
        rc = c.tiled ? r4d_rad_gemm_ggml_a16_tiled(&l.a, nullptr)
                     : r4d_rad_gemm_ggml_a16_m64(&l.a, nullptr);
    }
    if (rc != RAD_OK) {
        std::printf("FAIL %s: rc %d\n", nm, rc);
        return 1;
    }
    const std::string kernel = ggml_cases::kernel(
        c.tiled ? "r4d_gemm_ggml_a16_tiled_kernel" : "r4d_gemm_ggml_a16_nt_m64_kernel", c.form);
    const int threads = c.tiled ? kTiledThreads : 32 * c.sk;
    if (kernel != emu_last_kernel || emu_last_block != threads) {
        std::printf("FAIL %s: ran %s with %d threads, want %s with %d\n", nm, emu_last_kernel,
                    emu_last_block, kernel.c_str(), threads);
        return 1;
    }
    /* one bf16 rounding of the f32 result, and the f32 sums' worst case: every add and fma rounds
     * at most 2^-24 of the magnitudes summed so far */
    const double ops = c.K + 2.0 * c.K / w.group() + c.sk + 8;
    int fails = 0;
    double num = 0, den = 0, worst = 0;
    std::vector<double> wrow((size_t)c.K), wmag((size_t)c.K);
    for (int n = 0; n < c.N; ++n) {
        for (int k = 0; k < c.K; ++k) {
            wrow[(size_t)k] = w.w(n, k);
            wmag[(size_t)k] = w.mag(n, k);
        }
        for (int m = 0; m < c.M; ++m) {
            double ref = 0, mag = 0;
            for (int k = 0; k < c.K; ++k) {
                const double x = av[(size_t)m * c.K + k];
                ref += x * wrow[(size_t)k];
                mag += std::fabs(x) * wmag[(size_t)k];
            }
            const double got = rad_bf16_to_f32(y[(size_t)m * c.N + n]);
            const double err = std::fabs(got - ref);
            const double tol = std::ldexp(std::fabs(ref), -8) + 2.0 * ops * std::ldexp(mag, -24) +
                               std::ldexp(1.0, -133);
            if (!(err <= tol)) {
                if (fails < 4)
                    std::printf("FAIL %s: y[%d][%d] = %.9g, want %.9g (tolerance %.3g)\n", nm, m,
                                n, got, ref, tol);
                ++fails;
            }
            worst = std::max(worst, err / tol);
            num += (got - ref) * (got - ref);
            den += ref * ref;
        }
    }
    for (int n = 0; n < c.N; ++n)
        if (y[(size_t)c.M * c.N + n] != 0x7fc0) {
            std::printf("FAIL %s: the row past M was written\n", nm);
            ++fails;
            break;
        }
    const double rel = den > 0 ? std::sqrt(num / den) : std::sqrt(num);
    if (!(rel < 4e-3)) {
        std::printf("FAIL %s: rel_l2 %.3e\n", nm, rel);
        ++fails;
    }
    std::printf("%s %s: rel_l2 %.3e, worst error %.3f of its bound\n", fails ? "FAIL" : "ok  ", nm,
                rel, worst);
    return fails ? 1 : 0;
}

static int run_cases() {
    static const Case all[] = {
        /* one unit, one split; M at both ends of the band, N one tile and three */
        { r4d_ggml::Q8_0, 1, 16, 64, 1, false },
        { r4d_ggml::Q8_0, 64, 48, 64, 1, false },
        { r4d_ggml::Q8_0, 5, 32, 192, 1, false },
        /* twenty units: pick_sk splits twenty ways at three tiles and fewer */
        { r4d_ggml::Q8_0, 13, 48, 1280, 20, false },
        { r4d_ggml::Q8_0, 64, 16, 1280, 20, false },
        { r4d_ggml::Q8_0, 13, 48, 1024, 2, true },
        { r4d_ggml::Q4_K, 1, 16, 256, 1, false },
        { r4d_ggml::Q4_K, 64, 48, 256, 1, false },
        { r4d_ggml::Q4_K, 13, 48, 1280, 5, false },
        { r4d_ggml::Q4_K, 64, 16, 1280, 5, false },
        { r4d_ggml::Q4_K, 13, 48, 1024, 2, true },
        { r4d_ggml::Q6_K, 1, 16, 256, 1, false },
        { r4d_ggml::Q6_K, 64, 48, 256, 1, false },
        { r4d_ggml::Q6_K, 13, 48, 1280, 5, false },
        { r4d_ggml::Q6_K, 64, 16, 1280, 5, false },
        { r4d_ggml::Q6_K, 13, 48, 1024, 2, true },
        /* the prefill band: its edge (one row in the second band, three of four waves past N), 300
         * rows, odd M over two block columns, and ten bands through the raw entry */
        { r4d_ggml::Q8_0, 65, 16, 64, 1, false, true },
        { r4d_ggml::Q8_0, 300, 48, 1280, 1, false, true },
        { r4d_ggml::Q8_0, 129, 80, 192, 1, false, true },
        { r4d_ggml::Q8_0, 577, 32, 128, 1, true, true },
        { r4d_ggml::Q4_K, 65, 16, 256, 1, false, true },
        { r4d_ggml::Q4_K, 300, 48, 1280, 1, false, true },
        { r4d_ggml::Q4_K, 129, 80, 512, 1, false, true },
        { r4d_ggml::Q4_K, 577, 32, 256, 1, true, true },
        { r4d_ggml::Q6_K, 65, 16, 256, 1, false, true },
        { r4d_ggml::Q6_K, 300, 48, 1280, 1, false, true },
        { r4d_ggml::Q6_K, 129, 80, 512, 1, false, true },
        { r4d_ggml::Q6_K, 577, 32, 256, 1, true, true },
        /* a third m-tile of one row; 65536 of K, 256 units in one split; two whole bands; ten
         * bands over two block columns */
        { r4d_ggml::Q6_K, 33, 48, 256, 1, false },
        { r4d_ggml::Q4_K, 1, 16, 65536, 1, true },
        { r4d_ggml::Q4_K, 128, 64, 256, 1, false, true },
        { r4d_ggml::Q8_0, 577, 80, 256, 1, false, true },
    };
    int fails = 0, n = 0;
    for (const Case& c : all) fails += run_case(c, n++);
    std::printf("%d gemm case(s), %d failure(s)\n", n, fails);
    return fails;
}

/* ------------------------------------------------------------------ refusals */

typedef int (*Shim)(const RadArgs*, RadStream);

static int run_refusals() {
    std::mt19937 rng(99);
    const int N = 48, K = 256;
    const Drawn w = ggml_cases::draw(r4d_ggml::Q4_K, N, K, rng);
    std::vector<uint8_t> wq, ws;
    const char* why = "";
    if (store(w, 2, &wq, &why) || store(w, 3, &ws, &why)) {
        std::printf("FAIL refusals: %s\n", why);
        return 1;
    }
    /* wide enough for every shape below that is in a band; the shims refuse before reading. b_scale
     * is read from a copy with room for a misaligned start. */
    std::vector<uint16_t> a((size_t)65 * 320, 0), y((size_t)65 * N, 0);
    std::vector<float> yf((size_t)65 * N, 0.f);
    std::vector<uint8_t> wsx(ws.size() + 16, 0);
    std::memcpy(wsx.data(), ws.data(), ws.size());
    struct R {
        const char* what;
        int want;
        Launch l;
    };
    struct Out { int M; const char* what; };
    /* One shim's refusals, at an M inside its band and at the row counts just outside it. */
    auto shim_refusals = [&](const char* who, Shim shim, int M, std::initializer_list<Out> outside,
                             int* count) {
        std::vector<R> all;
        auto base = [&](int m, int n, int k, int form, uint32_t adt = RAD_F16,
                        uint32_t ydt = RAD_BF16, size_t ws_off = 0) {
            return Launch(a.data(), adt, wq.data(), wq.size(), wsx.data() + ws_off, ws.size(),
                          ydt == RAD_F32 ? (void*)yf.data() : (void*)y.data(), ydt, m, n, k, form);
        };
        const int q4 = r4d_ggml::Q4_K;
        all.push_back({ "bf16 activation", RAD_E_DTYPE, base(M, N, K, q4, RAD_BF16) });
        all.push_back({ "f32 output", RAD_E_DTYPE, base(M, N, K, q4, RAD_F16, RAD_F32) });
        for (const Out& o : outside) all.push_back({ o.what, RAD_E_SHAPE, base(o.M, N, K, q4) });
        all.push_back({ "a partitioned weight", RAD_E_UNSUPPORTED, base(M, N, K, q4) });
        all.back().l.extra(pint("pb1", 16));
        all.push_back({ "another dtype", RAD_E_DTYPE, base(M, N, K, q4) });
        all.back().l.p[4] = pstr("dtype", "w4a16");
        all.push_back({ "K off the superblock", RAD_E_SHAPE, base(M, N, 320, q4) });
        all.push_back({ "K off Q8_0's unit", RAD_E_SHAPE, base(M, N, 96, r4d_ggml::Q8_0) });
        all.push_back({ "N off the tile", RAD_E_SHAPE, base(M, 40, K, q4) });
        all.push_back({ "misaligned b_scale", RAD_E_ALIGN,
                        base(M, N, K, q4, RAD_F16, RAD_BF16, 4) });
        int fails = 0;
        for (R& r : all) {
            r.l.a.t = r.l.t;     /* the vector moved the descriptors */
            r.l.a.p = r.l.p;
            emu_last_kernel = "";
            const int rc = shim(&r.l.a, nullptr);
            if (rc != r.want || emu_last_kernel[0]) {
                std::printf("FAIL %s refusal %s: rc %d, want %d%s\n", who, r.what, rc, r.want,
                            emu_last_kernel[0] ? ", and it launched" : "");
                ++fails;
            }
        }
        *count += (int)all.size();
        return fails;
    };
    int count = 0;
    int fails = shim_refusals("m64", r4d_rad_gemm_ggml_a16_m64, 13, { { 65, "M 65" } }, &count);
    fails += shim_refusals("tiled", r4d_rad_gemm_ggml_a16_tiled, 65,
                           { { 64, "M 64" }, { 65537, "M 65537" } }, &count);

    const long ap = (long)(uintptr_t)a.data(), qp = (long)(uintptr_t)wq.data(),
               sp = (long)(uintptr_t)ws.data(), yp = (long)(uintptr_t)y.data();
    struct Raw { const char* what; bool tiled; int form, M, N, K, sk, want; };
    const Raw raw[] = {
        { "a split K does not divide", false, r4d_ggml::Q4_K, 13, N, 1280, 2, RAD_E_SHAPE },
        { "a block past 1024 threads", false, r4d_ggml::Q8_0, 13, N, 2560, 40, RAD_E_SHAPE },
        { "an unknown form", false, r4d_ggml::kNumForms, 13, N, 256, 1, RAD_E_DTYPE },
        { "tiled: M 0", true, r4d_ggml::Q4_K, 0, N, 256, 1, RAD_E_SHAPE },
        { "tiled: M 65537", true, r4d_ggml::Q4_K, 65537, N, 256, 1, RAD_E_SHAPE },
        { "tiled: N off the tile", true, r4d_ggml::Q4_K, 65, 40, 256, 1, RAD_E_SHAPE },
        { "tiled: K off the unit", true, r4d_ggml::Q8_0, 65, N, 96, 1, RAD_E_SHAPE },
        { "tiled: an unknown form", true, r4d_ggml::kNumForms, 65, N, 256, 1, RAD_E_DTYPE },
    };
    for (const Raw& r : raw) {
        emu_last_kernel = "";
        const int rc =
            r.tiled ? r4d_gemm_ggml_a16_tiled(ap, qp, sp, yp, r.M, r.K, r.N, r.form, 0)
                    : r4d_gemm_ggml_a16_nt_m64(ap, qp, sp, yp, r.M, r.K, r.N, r.form, r.sk, 0);
        if (rc != r.want || emu_last_kernel[0]) {
            std::printf("FAIL raw refusal %s: rc %d, want %d\n", r.what, rc, r.want);
            ++fails;
        }
    }
    std::printf("%d refusal(s), %d failure(s)\n", count + (int)(sizeof raw / sizeof raw[0]), fails);
    return fails;
}

int main() {
    int fails = check_frags();
    std::printf("fragments: %d failure(s)\n", fails);
    const int rec = check_records();
    std::printf("records: %d failure(s)\n", rec);
    fails += rec;
    fails += run_cases();
    fails += run_refusals();
    if (fails) std::printf("FAIL ggml (%d)\n", fails);
    return fails ? 1 : 0;
}
