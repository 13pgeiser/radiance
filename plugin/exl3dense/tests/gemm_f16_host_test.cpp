/* gemm_f16_host_test.cpp -- the check for exl3dense_gemm_f16's host row.
 *
 * An f16 weight times a bf16 activation, k ascending in fp32, one RNE store: the host reference is
 * compared against an independent f64 oracle over the same bytes, for both destination dtypes, and
 * the operand reader's refusals are checked (a wrong dtype on each of the three operands, a strided
 * weight, an activation row pitch below K, rows past the band's M, a destination narrower than N).
 *
 * The real projection (the container's `in_proj_a.weight` on the engine's own activation rows) is
 * tests/diag/diag_gemm_f16_real.py -- it needs the checkpoint and a dump, neither of which a ctest
 * host test can carry.
 */
#include "exl3dense_gemm_f16.h"
#include "rad_plugin.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

int failures = 0;

/* The host row's fp32 sum of K=5120 products against an f64 oracle: the difference is the f32
 * accumulation's own (measured ~1.2e-6), not the arithmetic's -- the arithmetic itself is checked
 * bit for bit against the device row (tests/gemm_f16_gpu_test.hip) and against the real projection
 * (tests/diag/diag_gemm_f16_real.py). The bound stays far below the bf16 store floor (~1.6e-3). */
constexpr double kBound = 1e-5;

void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        ++failures;
    }
}

RadParam iparam(const char* k, long long v) { return RadParam{ k, RAD_P_INT, v, 0, nullptr, 0 }; }

RadTensor matrix(void* data, uint32_t dtype, int64_t r, int64_t c, int64_t pitch) {
    RadTensor t{};
    t.data = data;
    t.dtype = dtype;
    t.rank = 2;
    t.shape[0] = r;
    t.shape[1] = c;
    t.stride[0] = pitch;
    t.stride[1] = 1;
    return t;
}

struct Case {
    int64_t rows = 0, N = 0, K = 0, a_pitch = 0, y_pitch = 0;
    std::vector<uint16_t> a, w;      /* bf16 and f16 bits */
    std::vector<uint16_t> y_bf16;
    std::vector<float> y_f32;
};

Case make_case(int64_t rows, int64_t N, int64_t K, int64_t a_pitch, int64_t y_pitch,
               unsigned seed) {
    std::mt19937 rng(seed);
    Case c;
    c.rows = rows; c.N = N; c.K = K; c.a_pitch = a_pitch; c.y_pitch = y_pitch;
    c.a.assign((size_t)(rows * a_pitch), 0);
    c.w.assign((size_t)(N * K), 0);
    c.y_bf16.assign((size_t)(rows * y_pitch), 0xDEADu);
    c.y_f32.assign((size_t)(rows * y_pitch), -1.0f);
    std::normal_distribution<double> an(0.0, 1.0), wn(0.0, 0.05);
    for (int64_t m = 0; m < rows; ++m)
        for (int64_t k = 0; k < K; ++k)
            c.a[(size_t)(m * a_pitch + k)] = rad_f32_to_bf16((float)an(rng));
    for (int64_t n = 0; n < N; ++n)
        for (int64_t k = 0; k < K; ++k)
            c.w[(size_t)(n * K + k)] = rad_f32_to_f16((float)wn(rng));
    return c;
}

Exl3GemmF16Call call_for(Case& c) {
    Exl3GemmF16Call k{};
    k.a = c.a.data();
    k.a_pitch = c.a_pitch;
    k.w = c.w.data();
    k.y = c.y_bf16.data();
    k.y_f32 = 0;
    k.y_pitch = c.y_pitch;
    k.rows = c.rows;
    k.N = c.N;
    k.K = c.K;
    return k;
}

/* The independent oracle: the same bytes read as f16/bf16, the products summed in f64 -- more
 * precision than the contract's f32 accumulation, so it measures the arithmetic rather than
 * reproducing it. */
std::vector<double> oracle(const Case& c) {
    std::vector<double> out((size_t)(c.rows * c.N), 0.0);
    for (int64_t m = 0; m < c.rows; ++m)
        for (int64_t n = 0; n < c.N; ++n) {
            double s = 0.0;
            for (int64_t k = 0; k < c.K; ++k)
                s += (double)rad_bf16_to_f32(c.a[(size_t)(m * c.a_pitch + k)]) *
                     (double)rad_f16_to_f32(c.w[(size_t)(n * c.K + k)]);
            out[(size_t)(m * c.N + n)] = s;
        }
    return out;
}

void run_case(const char* name, int64_t rows, int64_t N, int64_t K, int64_t a_pitch,
              int64_t y_pitch, unsigned seed) {
    Case c = make_case(rows, N, K, a_pitch, y_pitch, seed);
    const std::vector<double> want = oracle(c);
    Exl3GemmF16Call k = call_for(c);

    /* f32 destination: the exact stored value, so the tolerance is the f32 sum's own (1e-6). */
    k.y = c.y_f32.data();
    k.y_f32 = 1;
    const int rc32 = exl3dense_gemm_f16_host(&k);
    /* bf16 destination: the same value after one RNE store, so it must be exactly the f32 result
     * rounded -- both are checked below. */
    k.y = c.y_bf16.data();
    k.y_f32 = 0;
    const int rc16 = exl3dense_gemm_f16_host(&k);
    if (rc32 != RAD_OK || rc16 != RAD_OK) {
        std::printf("FAIL: %-34s host reference refused (%d/%d)\n", name, rc32, rc16);
        ++failures;
        return;
    }

    double num = 0.0, den = 0.0, floor_num = 0.0, max_abs = 0.0;
    int64_t store_mismatch = 0, gap_touched = 0;
    for (int64_t m = 0; m < rows; ++m)
        for (int64_t n = 0; n < y_pitch; ++n) {
            const size_t at = (size_t)(m * y_pitch + n);
            if (n >= N) {
                if (c.y_bf16[at] != 0xDEADu || c.y_f32[at] != -1.0f) ++gap_touched;
                continue;
            }
            const double got = (double)c.y_f32[at], w = want[(size_t)(m * N + n)];
            num += (got - w) * (got - w);
            den += w * w;
            max_abs = std::fmax(max_abs, std::fabs(got - w));
            const uint16_t want16 = rad_f32_to_bf16(c.y_f32[at]);
            if (c.y_bf16[at] != want16) ++store_mismatch;
            floor_num += ((double)rad_bf16_to_f32(want16) - w) * ((double)rad_bf16_to_f32(want16) - w);
        }
    const double rel = den > 0.0 ? std::sqrt(num / den) : 0.0;
    const double floor = den > 0.0 ? std::sqrt(floor_num / den) : 0.0;
    const bool ok = rel < kBound && store_mismatch == 0 && gap_touched == 0;
    std::printf("%-34s %s rows=%lld N=%lld K=%lld rel_l2=%.3e max_abs=%.3e bf16_floor=%.3e "
                "store_mismatch=%lld gap_touched=%lld\n",
                name, ok ? "ok  " : "FAIL", (long long)rows, (long long)N, (long long)K, rel,
                max_abs, floor, (long long)store_mismatch, (long long)gap_touched);
    if (!ok) ++failures;
}

/* One RadArgs over a case's buffers, so the reader's own validation is what refuses. */
struct Args {
    Case c;
    RadTensor t[EXL3DENSE_G_N_OPD];
    RadParam p[3];

    Args(int64_t rows, int64_t N, int64_t K)
        : c(make_case(rows, N, K, K, N, 7)) {
        std::memset(t, 0, sizeof t);
        t[EXL3DENSE_G_A] = matrix(c.a.data(), RAD_BF16, rows, K, K);
        t[EXL3DENSE_G_W] = matrix(c.w.data(), RAD_F16, N, K, K);
        t[EXL3DENSE_G_Y] = matrix(c.y_bf16.data(), RAD_BF16, rows, N, N);
        p[0] = iparam("M", rows);
        p[1] = iparam("N", N);
        p[2] = iparam("K", K);
    }
    RadArgs args() const { return RadArgs{ t, EXL3DENSE_G_N_OPD, p, 3, nullptr, 0, nullptr, 0, 1 }; }
};

void run_negative_cases() {
    Args base(4, 48, 5120);
    Exl3GemmF16Call k{};
    RadArgs a = base.args();
    check(exl3dense_gemm_f16_args(&a, &k) == RAD_OK, "baseline accepted");
    check(k.rows == 4 && k.N == 48 && k.K == 5120 && k.a_pitch == 5120 && k.y_pitch == 48,
          "baseline's call is the geometry");

    /* The weight is read as f16 by its bytes: any other declared dtype is refused, and this is the
     * whole reason the op exists -- the engine's gemm_nt cannot be handed an f16 weight beside a
     * bf16 activation. */
    Args t(base);
    t.t[EXL3DENSE_G_W].dtype = RAD_BF16;
    a = t.args();
    check(exl3dense_gemm_f16_args(&a, &k) == RAD_E_DTYPE, "bf16 weight refused");
    t.t[EXL3DENSE_G_W].dtype = RAD_F32;
    a = t.args();
    check(exl3dense_gemm_f16_args(&a, &k) == RAD_E_DTYPE, "f32 weight refused");

    Args ta(base);
    ta.t[EXL3DENSE_G_A].dtype = RAD_F16;
    a = ta.args();
    check(exl3dense_gemm_f16_args(&a, &k) == RAD_E_DTYPE, "f16 activation refused");

    Args ty(base);
    ty.t[EXL3DENSE_G_Y].dtype = RAD_F16;
    a = ty.args();
    check(exl3dense_gemm_f16_args(&a, &k) == RAD_E_DTYPE, "f16 destination refused");

    /* Continuity: a and w are both read row by row, so a strided one is refused rather than read
     * with a pitch the op does not carry. */
    Args tr(base);
    tr.t[EXL3DENSE_G_W].stride[0] = 5121;
    a = tr.args();
    check(exl3dense_gemm_f16_args(&a, &k) == RAD_E_STRIDE, "strided weight refused");
    tr.t[EXL3DENSE_G_W].stride[0] = 5120;
    tr.t[EXL3DENSE_G_A].stride[1] = 2;
    a = tr.args();
    check(exl3dense_gemm_f16_args(&a, &k) == RAD_E_STRIDE, "non-contiguous activation row refused");

    Args tp(base);
    tp.t[EXL3DENSE_G_A].stride[0] = 5119;
    a = tp.args();
    check(exl3dense_gemm_f16_args(&a, &k) == RAD_E_SHAPE, "activation row pitch below K refused");

    Args tw(base);
    tw.t[EXL3DENSE_G_W].shape[1] = 5119;
    a = tw.args();
    check(exl3dense_gemm_f16_args(&a, &k) == RAD_E_SHAPE, "weight narrower than K refused");

    Args tm(base);
    tm.p[0] = iparam("M", 3);
    a = tm.args();
    check(exl3dense_gemm_f16_args(&a, &k) == RAD_E_SHAPE, "rows beyond the band's M refused");

    Args tn(base);
    tn.t[EXL3DENSE_G_Y].shape[1] = 47;
    a = tn.args();
    check(exl3dense_gemm_f16_args(&a, &k) == RAD_E_SHAPE, "destination narrower than N refused");

    Args tnull(base);
    tnull.t[EXL3DENSE_G_Y].data = nullptr;
    a = tnull.args();
    check(exl3dense_gemm_f16_args(&a, &k) == RAD_E_INVAL, "absent destination refused");

    Args tcap(base);
    tcap.p[0] = iparam("M", 70000);
    a = tcap.args();
    check(exl3dense_gemm_f16_args(&a, &k) == RAD_E_SHAPE, "a band the grid cannot reach refused");

    /* A destination view wider than N: the gap is not written. */
    Case wid = make_case(2, 48, 64, 64, 80, 11);
    Exl3GemmF16Call wk = call_for(wid);
    check(exl3dense_gemm_f16_host(&wk) == RAD_OK, "wide destination accepted");
    int64_t gap = 0;
    for (size_t i = 0; i < wid.y_bf16.size(); ++i)
        if ((int64_t)(i % (size_t)wid.y_pitch) >= wid.N && wid.y_bf16[i] != 0xDEADu) ++gap;
    check(gap == 0, "the destination's gap holds its old bytes");
}

}  /* namespace */

int main() {
    /* The projection the op exists for, then a few other geometries (an odd N and K, a single row,
     * an activation view wider than K, a prefill row count). */
    run_case("the GDN a/b projection", 4, 48, 5120, 5120, 48, 1);
    run_case("the GDN b projection", 8, 96, 5120, 5120, 96, 2);
    run_case("one row, one output", 1, 1, 1, 1, 1, 3);
    run_case("odd N and K", 3, 47, 509, 509, 47, 4);
    run_case("activation view wider than K", 4, 48, 5120, 5152, 48, 5);
    run_case("prefill rows", 512, 48, 5120, 5120, 48, 6);
    run_negative_cases();

    if (failures) {
        std::printf("exl3dense_gemm_f16_host: FAIL (%d)\n", failures);
        return 1;
    }
    std::printf("exl3dense_gemm_f16_host: PASS\n");
    return 0;
}
