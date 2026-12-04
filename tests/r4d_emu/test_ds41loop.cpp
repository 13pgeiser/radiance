/* DeepSeek-V4.1 looped depth's Entry and LoopCD (r4d_ds41_loop.hip) through the SIMT emulator,
 * held to the formulas of docs/LOOPED-DEPTH.md §2 in double over the bf16 values the kernels read:
 * random rows at several M and n (the model's n = 5120 among them), hc = 4. Each output is one
 * rounding of an f32 value, so the bound is a bf16 ulp plus f32 slack on the terms; stats (f32) to
 * 1e-4 relative. Then the identities, bit for bit: zero gates give a (mix in place over a, as the
 * model runs it), omega 0 gives s; and LoopCD in place over s, pitched rows. */
#include "rad_abi.h"
#include "rad_plugin.h"
#include "r4d_plugin.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <random>
#include <vector>

namespace {

struct Params {
    std::vector<RadParam> p;
    void i(const char* k, long long v) { RadParam x{}; x.key = k; x.kind = RAD_P_INT; x.ival = v; p.push_back(x); }
    void d(const char* k, double v) { RadParam x{}; x.key = k; x.kind = RAD_P_F64; x.dval = v; p.push_back(x); }
    void str(const char* k, const char* v) { RadParam x{}; x.key = k; x.kind = RAD_P_STR; x.sval = v; p.push_back(x); }
};

RadTensor tens(void* p, uint32_t dt, int64_t rows, int64_t cols, int64_t pitch) {
    RadTensor t{};
    t.data = p;
    t.dtype = dt;
    t.rank = 2;
    t.shape[0] = rows; t.shape[1] = cols;
    t.stride[0] = pitch; t.stride[1] = 1;
    return t;
}

int launch(int (*fn)(const RadArgs*, RadStream), std::vector<RadTensor> ts, Params& prm) {
    RadArgs a{};
    a.t = ts.data(); a.n_t = (int)ts.size(); a.p = prm.p.data(); a.n_p = (int)prm.p.size();
    return fn(&a, nullptr);
}

int failures = 0;
const int64_t kHc = 4;
std::mt19937 rng(4321);

void fill(std::vector<uint16_t>& v, double sd) {
    std::normal_distribution<float> nd(0.0f, (float)sd);
    for (auto& x : v) x = rad_f32_to_bf16(nd(rng));
}
double bf(uint16_t h) { return (double)rad_bf16_to_f32(h); }

/* Entry prep + mix and LoopCD at omega 0.3 over M tokens of hc*n columns, a pitch P >= hc*n. */
void check(int64_t M, int64_t n, int64_t P) {
    const int64_t W = kHc * n, R = M * kHc;
    std::vector<uint16_t> a((size_t)(M * P)), s((size_t)(M * P)), ref((size_t)(M * P));
    std::vector<uint16_t> delta((size_t)(R * n)), pair((size_t)(R * 2 * n)), out((size_t)(M * P));
    std::vector<uint16_t> cd((size_t)(M * P));
    std::vector<float> st((size_t)(R * 3)), tg((size_t)W), gm((size_t)W);
    fill(a, 1.0); fill(s, 3.0); fill(ref, 3.0); fill(delta, 1.0);
    std::uniform_real_distribution<float> ud(-0.9f, 0.9f);
    std::normal_distribution<float> nd(0.0f, 0.1f);
    for (int64_t i = 0; i < W; ++i) { tg[(size_t)i] = ud(rng); gm[(size_t)i] = nd(rng); }
    const double om = 0.3;

    Params pp; pp.i("M", M); pp.i("n", n); pp.i("hc", kHc); pp.d("eps", 1e-6); pp.str("dtype", "bf16");
    int rc = launch(r4d_rad_ds41_loop_entry_prep,
                    { tens(a.data(), RAD_BF16, M, W, P), tens(s.data(), RAD_BF16, M, W, P),
                      tens(pair.data(), RAD_BF16, R, 2 * n, 2 * n), tens(st.data(), RAD_F32, R, 3, 3) },
                    pp);
    Params pm; pm.i("M", M); pm.i("n", n); pm.i("hc", kHc); pm.str("dtype", "bf16");
    if (rc == RAD_OK)
        rc = launch(r4d_rad_ds41_loop_entry_mix,
                    { tens(a.data(), RAD_BF16, M, W, P), tens(s.data(), RAD_BF16, M, W, P),
                      tens(delta.data(), RAD_BF16, R, n, n), tens(tg.data(), RAD_F32, kHc, n, n),
                      tens(gm.data(), RAD_F32, kHc, n, n), tens(st.data(), RAD_F32, R, 3, 3),
                      tens(out.data(), RAD_BF16, M, W, P) },
                    pm);
    Params pc; pc.i("M", M); pc.i("n", n); pc.i("hc", kHc); pc.d("eps", 1e-6); pc.d("omega", om);
    pc.str("dtype", "bf16");
    if (rc == RAD_OK)
        rc = launch(r4d_rad_ds41_loop_cd,
                    { tens(s.data(), RAD_BF16, M, W, P), tens(ref.data(), RAD_BF16, M, W, P),
                      tens(cd.data(), RAD_BF16, M, W, P) },
                    pc);
    if (rc != RAD_OK) { std::printf("  M %lld n %lld: launch %d  FAIL\n", (long long)M, (long long)n, rc); ++failures; return; }

    int bad = 0;
    for (int64_t r = 0; r < R; ++r) {
        const int64_t b = (r / kHc) * P + (r % kHc) * n, j = r % kHc;
        double ssa = 0, sss = 0, ssp = 0;
        for (int64_t i = 0; i < n; ++i) {
            const double av = bf(a[(size_t)(b + i)]), sv = bf(s[(size_t)(b + i)]);
            const double p2 = sv + om * (sv - bf(ref[(size_t)(b + i)]));
            ssa += av * av; sss += sv * sv; ssp += p2 * p2;
        }
        const double ra = std::sqrt(ssa / n + 1e-6), rs = std::sqrt(sss / n + 1e-6);
        const double rp = std::sqrt(ssp / n + 1e-6);
        const double rns = std::sqrt(sss / (rs * rs) / n + 1e-6);
        bad += std::fabs(st[(size_t)(r * 3)] - ra) > 1e-4 * ra;
        bad += std::fabs(st[(size_t)(r * 3 + 1)] - rs) > 1e-4 * rs;
        bad += std::fabs(st[(size_t)(r * 3 + 2)] - rns) > 1e-4 * rns;
        for (int64_t i = 0; i < n; ++i) {
            const double av = bf(a[(size_t)(b + i)]), sv = bf(s[(size_t)(b + i)]);
            const double ns = sv / rs, na = av / ra, shat = ns * (ra / rns);
            const double d = bf(delta[(size_t)(r * n + i)]);
            const double want = av + tg[(size_t)(j * n + i)] * (shat - av) + gm[(size_t)(j * n + i)] * d;
            const double tol = std::ldexp(std::fabs(want), -8) + 1e-5 * (std::fabs(av) + std::fabs(shat) + std::fabs(d));
            bad += std::fabs(bf(out[(size_t)(b + i)]) - want) > tol;
            bad += std::fabs(bf(pair[(size_t)(r * 2 * n + i)]) - ns) > std::ldexp(std::fabs(ns), -8) + 1e-6;
            bad += std::fabs(bf(pair[(size_t)(r * 2 * n + n + i)]) - na) > std::ldexp(std::fabs(na), -8) + 1e-6;
            const double p2 = (sv + om * (sv - bf(ref[(size_t)(b + i)]))) * (rs / rp);
            bad += std::fabs(bf(cd[(size_t)(b + i)]) - p2) > std::ldexp(std::fabs(p2), -8) + 1e-5 * (std::fabs(sv) + 1.0);
        }
    }
    std::printf("  M %lld n %4lld pitch %5lld: %d outputs off  %s\n", (long long)M, (long long)n,
                (long long)P, bad, bad ? "FAIL" : "PASS");
    if (bad) ++failures;
}

/* Zero gates with the mix in place over a, omega 0 in place over s: bit for bit, -0 included. */
void identities(int64_t M, int64_t n) {
    const int64_t W = kHc * n, R = M * kHc;
    std::vector<uint16_t> a((size_t)(M * W)), s((size_t)(M * W)), ref((size_t)(M * W));
    std::vector<uint16_t> delta((size_t)(R * n)), pair((size_t)(R * 2 * n));
    std::vector<float> st((size_t)(R * 3)), tg((size_t)W, 0.0f), gm((size_t)W, 0.0f);
    fill(a, 2.0); fill(s, 5.0); fill(ref, 5.0); fill(delta, 1.0);
    a[7] = 0x8000; a[8] = 0; s[9] = 0x8000;
    const std::vector<uint16_t> a0 = a, s0 = s;

    Params pp; pp.i("M", M); pp.i("n", n); pp.i("hc", kHc); pp.d("eps", 1e-6); pp.str("dtype", "bf16");
    int rc = launch(r4d_rad_ds41_loop_entry_prep,
                    { tens(a.data(), RAD_BF16, M, W, W), tens(s.data(), RAD_BF16, M, W, W),
                      tens(pair.data(), RAD_BF16, R, 2 * n, 2 * n), tens(st.data(), RAD_F32, R, 3, 3) },
                    pp);
    Params pm; pm.i("M", M); pm.i("n", n); pm.i("hc", kHc); pm.str("dtype", "bf16");
    if (rc == RAD_OK)
        rc = launch(r4d_rad_ds41_loop_entry_mix,
                    { tens(a.data(), RAD_BF16, M, W, W), tens(s.data(), RAD_BF16, M, W, W),
                      tens(delta.data(), RAD_BF16, R, n, n), tens(tg.data(), RAD_F32, kHc, n, n),
                      tens(gm.data(), RAD_F32, kHc, n, n), tens(st.data(), RAD_F32, R, 3, 3),
                      tens(a.data(), RAD_BF16, M, W, W) },
                    pm);
    Params pc; pc.i("M", M); pc.i("n", n); pc.i("hc", kHc); pc.d("eps", 1e-6); pc.d("omega", 0.0);
    pc.str("dtype", "bf16");
    if (rc == RAD_OK)
        rc = launch(r4d_rad_ds41_loop_cd,
                    { tens(s.data(), RAD_BF16, M, W, W), tens(ref.data(), RAD_BF16, M, W, W),
                      tens(s.data(), RAD_BF16, M, W, W) },
                    pc);
    const bool ok = rc == RAD_OK && a == a0 && s == s0;
    std::printf("  identities M %lld n %lld: rc %d, mix %s a, cd %s s  %s\n", (long long)M,
                (long long)n, rc, a == a0 ? "==" : "!=", s == s0 ? "==" : "!=", ok ? "PASS" : "FAIL");
    if (!ok) ++failures;
}

/* LoopCD in place over s at omega != 0 equals the separate-output launch. */
void cd_in_place(int64_t M, int64_t n) {
    const int64_t W = kHc * n;
    std::vector<uint16_t> s((size_t)(M * W)), ref((size_t)(M * W)), out((size_t)(M * W));
    fill(s, 3.0); fill(ref, 3.0);
    Params pc; pc.i("M", M); pc.i("n", n); pc.i("hc", kHc); pc.d("eps", 1e-6); pc.d("omega", 0.3);
    pc.str("dtype", "bf16");
    int rc = launch(r4d_rad_ds41_loop_cd,
                    { tens(s.data(), RAD_BF16, M, W, W), tens(ref.data(), RAD_BF16, M, W, W),
                      tens(out.data(), RAD_BF16, M, W, W) }, pc);
    if (rc == RAD_OK)
        rc = launch(r4d_rad_ds41_loop_cd,
                    { tens(s.data(), RAD_BF16, M, W, W), tens(ref.data(), RAD_BF16, M, W, W),
                      tens(s.data(), RAD_BF16, M, W, W) }, pc);
    const bool ok = rc == RAD_OK && s == out;
    std::printf("  cd in place M %lld n %lld: %s\n", (long long)M, (long long)n, ok ? "PASS" : "FAIL");
    if (!ok) ++failures;
}

/* loop_mix (the looped Qwen4-Exp Entry and mixer) in place over x, as the model runs the mixer:
 * with s (Entry) and without, against the formula in double; Entry again written over s, as the
 * model runs it, gives the same bits; then zero gates give x bit for bit. */
void loop_mix(int64_t M, int64_t n, bool with_s) {
    const int64_t W = kHc * n, R = M * kHc;
    std::vector<uint16_t> x((size_t)(M * W)), s((size_t)(M * W)), delta((size_t)(M * W));
    std::vector<float> cx((size_t)W), cdv((size_t)W), cs((size_t)W);
    fill(x, 1.0); fill(s, 3.0); fill(delta, 1.0);
    std::normal_distribution<float> nd(0.0f, 0.1f);
    for (int64_t i = 0; i < W; ++i) { cx[(size_t)i] = nd(rng); cdv[(size_t)i] = nd(rng); cs[(size_t)i] = nd(rng); }
    const std::vector<uint16_t> x0 = x;
    RadTensor none{};
    Params pp; pp.i("M", M); pp.i("n", n); pp.i("hc", kHc); pp.d("eps", 1e-6); pp.str("dtype", "bf16");
    const auto run = [&](float* gx, float* gd, float* gs, uint16_t* out = nullptr) {
        return launch(r4d_rad_loop_mix,
                      { tens(x.data(), RAD_BF16, M, W, W),
                        with_s ? tens(s.data(), RAD_BF16, M, W, W) : none,
                        tens(delta.data(), RAD_BF16, M, W, W), tens(gx, RAD_F32, kHc, n, n),
                        tens(gd, RAD_F32, kHc, n, n), with_s ? tens(gs, RAD_F32, kHc, n, n) : none,
                        tens(out ? out : x.data(), RAD_BF16, M, W, W) }, pp);
    };
    int rc = run(cx.data(), cdv.data(), cs.data());
    int bad = 0;
    for (int64_t r = 0; rc == RAD_OK && r < R; ++r) {
        const int64_t b = (r / kHc) * W + (r % kHc) * n, j = r % kHc;
        double sx = 0, ss = 0;
        for (int64_t i = 0; i < n; ++i) {
            sx += bf(x0[(size_t)(b + i)]) * bf(x0[(size_t)(b + i)]);
            ss += bf(s[(size_t)(b + i)]) * bf(s[(size_t)(b + i)]);
        }
        const double k = std::sqrt(sx / n + 1e-6) / std::sqrt(ss / n + 1e-6);
        for (int64_t i = 0; i < n; ++i) {
            const size_t g = (size_t)(j * n + i);
            const double xv = bf(x0[(size_t)(b + i)]), d = bf(delta[(size_t)(b + i)]);
            const double sh = with_s ? bf(s[(size_t)(b + i)]) * k : 0.0;
            const double want = xv + cx[g] * xv + cdv[g] * d + (with_s ? cs[g] * sh : 0.0);
            const double tol = std::ldexp(std::fabs(want), -8) + 1e-5 * (std::fabs(xv) + std::fabs(sh) + std::fabs(d));
            bad += std::fabs(bf(x[(size_t)(b + i)]) - want) > tol;
        }
    }
    const std::vector<uint16_t> res = x;
    x = x0;
    bool alias = true;
    if (with_s && rc == RAD_OK) {
        std::vector<uint16_t> so = s;
        rc = run(cx.data(), cdv.data(), cs.data(), s.data());
        alias = s == res;
        s = so;
    }
    x[7] = 0x8000; x[8] = 0;
    const std::vector<uint16_t> z0 = x;
    std::vector<float> zero((size_t)W, 0.0f);
    if (rc == RAD_OK) rc = run(zero.data(), zero.data(), zero.data());
    const bool ok = rc == RAD_OK && !bad && alias && x == z0;
    std::printf("  loop_mix M %lld n %4lld %s: rc %d, %d off, over s %s, zero gates %s  %s\n", (long long)M,
                (long long)n, with_s ? "entry" : "mixer", rc, bad, alias ? "==" : "!=",
                x == z0 ? "==" : "!=", ok ? "PASS" : "FAIL");
    if (!ok) ++failures;
}

}  // namespace

int main() {
    std::printf("ds41 loop Entry / LoopCD (r4d emulator, bf16, hc 4):\n");
    check(1, 8, 32);
    check(3, 64, 256);
    check(2, 300, 1210);
    check(1, 5120, 20480);
    check(3, 5120, 20480 + 64);
    identities(2, 5120);
    cd_in_place(2, 300);
    for (bool with_s : { true, false }) {
        loop_mix(3, 300, with_s);
        loop_mix(2, 2560, with_s);   /* Qwen4-Exp's stream width */
    }
    std::printf("ds41 loop: %d failure(s)\n", failures);
    return failures ? 1 : 0;
}
