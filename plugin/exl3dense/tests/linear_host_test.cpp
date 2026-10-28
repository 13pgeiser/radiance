/* linear_host_test.cpp -- the host check for exl3_linear.
 *
 * The reference (exl3dense_linear_ref.cpp) is checked against an INDEPENDENT oracle: form the whole
 * f32 weight with exl3_decode_rows -- the authoritative decoder, both Hadamards and both scales --
 * multiply it by the f16-rounded, f16-rotated activation in fp32 ascending k, rotate the output
 * block, scale by svh and round once to f16. That is exl3_ref.py's semantics applied to a dense
 * linear (vendor/radiance-exl3 common/exl3_ref.py, kernels/exl3ref/ref.c): the two paths use
 * different arithmetic (a decoded weight against the rotated basis), so this is a bound, not
 * bit-exactness. The bound is the strict one the acceptance gate names, 1e-3 relative L2.
 *
 * Also refuses everything a malformed call can say: null pointers, wrong dtypes/extents/strides,
 * an unknown codebook, a stacked suh1 on a non-256 N, and parameters whose products overflow.
 */
#include "exl3dense_linear.h"
#include "rad_plugin.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

int failures = 0;
constexpr double kBound = 1e-3;

void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        ++failures;
    }
}

struct Case {
    int64_t N = 0, K = 0, M = 0;
    int bits = 4, codebook = EXL3_CB_MUL1;
    bool stacked = false, bf16_a = false, bf16_y = false, f32_y = false;
    std::vector<uint8_t> codes;
    std::vector<uint16_t> suh, svh, suh1, a;
    int64_t a_pitch = 0;
};

Case make_case(int64_t N, int64_t K, int64_t M, int bits, int codebook, bool stacked,
               bool bf16_a, unsigned seed) {
    std::mt19937 rng(seed);
    Case c;
    c.N = N; c.K = K; c.M = M; c.bits = bits; c.codebook = codebook;
    c.stacked = stacked; c.bf16_a = bf16_a;
    const int64_t rb = exl3_codes_row_bytes(K, bits);
    c.codes.assign((size_t)(N * rb), 0);
    const uint32_t values = 1u << bits;
    for (int64_t i = 0; i < N; ++i)
        for (int64_t j = 0; j < K; ++j)
            exl3_codes_set(c.codes.data(), rb, bits, i, j, (uint32_t)(rng() % values));
    auto scales = [&](int64_t n) {
        std::vector<uint16_t> v((size_t)n);
        std::uniform_real_distribution<double> d(-2.0, 2.0);
        for (auto& h : v) h = exl3_half_from_double(d(rng));
        return v;
    };
    c.suh = scales(K);
    c.svh = scales(N);
    if (stacked) c.suh1 = scales(K);
    c.a_pitch = K;
    c.a.resize((size_t)(M * K));
    std::normal_distribution<double> nd(0.0, 0.5);
    for (auto& h : c.a) {
        const float v = (float)nd(rng);
        h = bf16_a ? rad_f32_to_bf16(v) : rad_f32_to_f16(v);
    }
    return c;
}

Exl3LinearCall call_for(const Case& c, std::vector<uint16_t>& y) {
    Exl3LinearCall k{};
    k.a = c.a.data();
    k.a_dtype = c.bf16_a ? RAD_BF16 : RAD_F16;
    k.a_pitch = c.a_pitch;
    k.codes = c.codes.data();
    k.codes_row_bytes = (c.K * c.bits) / 8;
    k.suh = c.suh.data();
    k.svh = c.svh.data();
    k.suh1 = c.suh1.empty() ? nullptr : c.suh1.data();
    k.y = y.data();
    k.y_dtype = c.f32_y ? RAD_F32 : (c.bf16_y ? RAD_BF16 : RAD_F16);
    k.M = c.M;
    k.N = c.N;
    k.K = c.K;
    k.bits = c.bits;
    k.codebook = c.codebook;
    return k;
}

float act_at(const Case& c, int64_t m, int64_t kk) {
    const uint16_t h = c.a[(size_t)(m * c.a_pitch + kk)];
    return c.bf16_a ? rad_bf16_to_f32(h) : rad_f16_to_f32(h);
}

double rel_l2(const std::vector<uint16_t>& got, const std::vector<uint16_t>& want,
             const Case* c) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < want.size(); ++i) {
        double a;
        if (c && c->f32_y) a = ((const float*)got.data())[i];
        else if (c && c->bf16_y) a = rad_bf16_to_f32(got[i]);
        else a = rad_f16_to_f32(got[i]);
        const double b = rad_f16_to_f32(want[i]);
        num += (a - b) * (a - b);
        den += b * b;
    }
    return den > 0.0 ? std::sqrt(num / den) : 0.0;
}

/* The independent oracle: exl3_decode_rows' f32 weight (both Hadamards and both scales already in
 * it, so the activation enters unrotated and neither rotation nor svh is applied again), then
 * exllamav3's GEMM in f32 over k ascending and one f16 rounding. This is `A @ W_f32^T` of the
 * acceptance harness; the library's path decodes the trellis in the rotated basis instead, which is
 * what the bound covers. */
std::vector<uint16_t> oracle(const Case& c) {
    Exl3View v{};
    v.rows = c.N;
    v.cols = c.K;
    v.bits = c.bits;
    v.codebook = c.codebook;
    v.codes = c.codes.data();
    v.codes_row_bytes = (c.K * c.bits) / 8;
    v.suh = c.suh.data();
    v.suh1 = c.suh1.empty() ? nullptr : c.suh1.data();
    v.svh = c.svh.data();
    std::vector<float> w((size_t)(c.N * c.K));
    check(exl3_decode_rows(&v, 0, c.N, w.data()) == EXL3_OK, "oracle exl3_decode_rows");

    std::vector<uint16_t> out((size_t)(c.M * c.N));
    for (int64_t m = 0; m < c.M; ++m) {
        for (int64_t b0 = 0; b0 < c.N; b0 += 128) {
            float acc[128];
            for (int r = 0; r < 128; ++r) {
                const float* row = w.data() + (b0 + r) * c.K;
                float sacc = 0.0f;
                for (int64_t k = 0; k < c.K; ++k) sacc = sacc + act_at(c, m, k) * row[k];
                acc[r] = sacc;
            }
            for (int r = 0; r < 128; ++r)
                out[(size_t)(m * c.N + b0 + r)] = rad_f32_to_f16(acc[r]);
        }
    }
    return out;
}

void run_case(const char* name, int64_t N, int64_t K, int64_t M, int bits, int codebook,
              bool stacked, bool bf16_a, bool bf16_y, bool f32_y, unsigned seed) {
    Case c = make_case(N, K, M, bits, codebook, stacked, bf16_a, seed);
    c.bf16_y = bf16_y; c.f32_y = f32_y;
    std::vector<uint16_t> got((size_t)(M * N * (f32_y ? 2 : 1)), 0xDEADu);
    Exl3LinearCall call = call_for(c, got);
    if (f32_y) { /* call_for stores uint16_t*; widen via a shadow call below */ }
    std::vector<float> wblk((size_t)(128 * K)), xr((size_t)K), col(128);
    const int rc = exl3dense_linear_host(&call, wblk.data(), xr.data(), col.data());
    if (rc != RAD_OK) {
        std::printf("FAIL: %-34s host reference refused (%d)\n", name, rc);
        ++failures;
        return;
    }
    const std::vector<uint16_t> want = oracle(c);
    const double rel = rel_l2(got, want, &c);
    int64_t mism = 0;
    if (!c.f32_y)
        for (size_t i = 0; i < want.size(); ++i) mism += got[i] != want[i];
    /* bf16 output rounds coarser than the f16 oracle (7-bit vs 10-bit mantissa): every element
     * differs and the bound is the bf16 level, ~4x the f16 one. */
    const bool ok = rel < (c.bf16_y ? 4e-3 : kBound);
    std::printf("%-34s %s rel_l2=%.3e f16_mism=%lld/%zu\n", name, ok ? "ok  " : "FAIL", rel,
                (long long)mism, want.size());
    if (!ok) ++failures;
}

RadParam iparam(const char* k, long long v) { return RadParam{ k, RAD_P_INT, v, 0, nullptr, 0 }; }
RadParam sparam(const char* k, const char* v) { return RadParam{ k, RAD_P_STR, 0, 0, v, 0 }; }

RadTensor tensor2(void* data, uint32_t dtype, int64_t r, int64_t c) {
    RadTensor t{};
    t.data = data;
    t.dtype = dtype;
    t.rank = 2;
    t.shape[0] = r;
    t.shape[1] = c;
    t.stride[0] = c;
    t.stride[1] = 1;
    return t;
}

void run_args_cases() {
    Case c = make_case(128, 128, 4, 4, EXL3_CB_MUL1, false, false, 99);
    std::vector<uint16_t> y((size_t)(4 * 128));
    RadTensor t[EXL3DENSE_L_N_OPD] = {
        tensor2(c.a.data(), RAD_F16, 4, 128),
        tensor2(c.codes.data(), exl3dense_codes_dtype(4), 128, 128),
        tensor2(c.suh.data(), RAD_F16, 1, 128),
        tensor2(c.svh.data(), RAD_F16, 128, 1),
        tensor2(nullptr, RAD_F16, 1, 128),
        tensor2(y.data(), RAD_F16, 4, 128),
    };
    RadParam good[5] = { iparam("M", 4), iparam("N", 128), iparam("K", 128),
                         sparam("dtype", "exl3k4"), sparam("codebook", "mul1") };
    RadArgs a{ t, EXL3DENSE_L_N_OPD, good, 5, nullptr, 0, nullptr, 0, 1 };
    Exl3LinearCall k{};
    check(exl3dense_linear_args(&a, &k) == RAD_OK, "valid args accepted");
    check(k.suh1 == nullptr && k.a_pitch == 128, "absent suh1 is null and the pitch is the row");

    const struct {
        const char* what;
        int op;
        int idx;
        int64_t v;
    } shape_bad[] = {
        { "M != activation rows refused", 0, 0, 5 },
        { "y rows < activation rows refused", 0, 5, 3 },
    };
    for (const auto& b : shape_bad) {
        RadTensor bad[EXL3DENSE_L_N_OPD];
        std::memcpy(bad, t, sizeof t);
        if (b.idx == 0) {
            RadTensor alt = tensor2(c.a.data(), RAD_F16, 5, 128);
            bad[0] = alt;
        } else {
            RadTensor alt = tensor2(y.data(), RAD_F16, 3, 128);
            bad[5] = alt;
        }
        a.t = bad;
        check(exl3dense_linear_args(&a, &k) == RAD_E_SHAPE, b.what);
        a.t = t;
    }

    RadParam baddt[5] = { good[0], good[1], good[2], sparam("dtype", "exl3k9"), good[4] };
    a.p = baddt;
    check(exl3dense_linear_args(&a, &k) == RAD_E_DTYPE, "exl3k9 refused (no dtype string)");
    a.p = good;
    RadParam badcb[5] = { good[0], good[1], good[2], good[3], sparam("codebook", "nope") };
    a.p = badcb;
    check(exl3dense_linear_args(&a, &k) == RAD_E_INVAL, "unknown codebook refused");
    a.p = good;
    RadParam baddtype[5] = { good[0], good[1], good[2], sparam("dtype", "exl3k6"), good[4] };
    a.p = baddtype;
    check(exl3dense_linear_args(&a, &k) == RAD_E_DTYPE, "codes dtype / K mismatch refused");
    a.p = good;

    RadTensor nulls[EXL3DENSE_L_N_OPD];
    std::memcpy(nulls, t, sizeof t);
    nulls[EXL3DENSE_L_CODES].data = nullptr;
    a.t = nulls;
    check(exl3dense_linear_args(&a, &k) == RAD_E_INVAL, "null codes refused");
    std::memcpy(nulls, t, sizeof t);
    nulls[EXL3DENSE_L_A].data = nullptr;
    a.t = nulls;
    check(exl3dense_linear_args(&a, &k) == RAD_E_INVAL, "null activation refused");
    a.t = t;

    RadTensor bady[EXL3DENSE_L_N_OPD];
    std::memcpy(bady, t, sizeof t);
    bady[EXL3DENSE_L_Y].dtype = RAD_BF16;
    a.t = bady;
    check(exl3dense_linear_args(&a, &k) == RAD_OK && k.y_dtype == RAD_BF16, "bf16 y accepted and flagged");
    a.t = t;

    RadTensor wide[EXL3DENSE_L_N_OPD];
    std::memcpy(wide, t, sizeof t);
    wide[EXL3DENSE_L_A].shape[1] = 64;                  /* the input row is shorter than K */
    a.t = wide;
    check(exl3dense_linear_args(&a, &k) == RAD_E_SHAPE, "activation narrower than K refused");
    a.t = t;

    RadTensor strided[EXL3DENSE_L_N_OPD];
    std::memcpy(strided, t, sizeof t);
    strided[EXL3DENSE_L_Y].stride[0] = 129;             /* an output row with a gap */
    a.t = strided;
    check(exl3dense_linear_args(&a, &k) == RAD_E_STRIDE, "y with a row gap refused");
    a.t = t;

    RadTensor stacked[EXL3DENSE_L_N_OPD];
    std::memcpy(stacked, t, sizeof t);
    stacked[EXL3DENSE_L_SUH1].data = c.suh.data();
    a.t = stacked;
    check(exl3dense_linear_args(&a, &k) == RAD_E_SHAPE, "suh1 with N=128 refused");
    a.t = t;

    RadParam huge[5] = { good[0], iparam("N", (INT64_MAX / 128) * 128), good[2], good[3], good[4] };
    a.p = huge;
    check(exl3dense_linear_args(&a, &k) == RAD_E_SHAPE, "overflowing N*K refused");
    RadOpdDesc d{};
    check(exl3dense_linear_shape(huge, 5, EXL3DENSE_L_CODES, &d) == RAD_E_UNSUPPORTED,
          "overflowing shape hook refused");
    a.p = good;

    /* The host reference itself refuses a call whose operands it cannot read. */
    std::vector<float> wblk((size_t)(128 * 128)), xr(128), col(128);
    Exl3LinearCall bad = call_for(c, y);
    check(exl3dense_linear_host(nullptr, wblk.data(), xr.data(), col.data()) == RAD_E_INVAL,
          "host reference: null call refused");
    Exl3LinearCall nb = bad;
    nb.bits = 9;
    check(exl3dense_linear_host(&nb, wblk.data(), xr.data(), col.data()) == RAD_E_INVAL,
          "host reference: K=9 refused");
    nb = bad;
    nb.codebook = -1;
    check(exl3dense_linear_host(&nb, wblk.data(), xr.data(), col.data()) == RAD_E_INVAL,
          "host reference: unknown codebook refused");
    nb = bad;
    nb.K = 129;
    check(exl3dense_linear_host(&nb, wblk.data(), xr.data(), col.data()) == RAD_E_SHAPE,
          "host reference: K%128 refused");
    nb = bad;
    nb.M = 0;
    check(exl3dense_linear_host(&nb, wblk.data(), xr.data(), col.data()) == RAD_E_SHAPE,
          "host reference: M=0 refused");
    nb = bad;
    nb.a_dtype = RAD_U8;
    check(exl3dense_linear_host(&nb, wblk.data(), xr.data(), col.data()) == RAD_E_DTYPE,
          "host reference: activation dtype refused");
}

/* The host row end to end: init sizes the scratch, launch validates RadArgs and writes the bytes. */
void run_host_launch_case(int64_t N, int64_t K, int64_t M, int bits, int codebook, bool stacked,
                          unsigned seed) {
    Case c = make_case(N, K, M, bits, codebook, stacked, false, seed);
    std::vector<uint16_t> y((size_t)(M * N));
    RadTensor t[EXL3DENSE_L_N_OPD] = {
        tensor2(c.a.data(), RAD_F16, M, K),
        tensor2(c.codes.data(), exl3dense_codes_dtype(bits), N, K),
        tensor2(c.suh.data(), RAD_F16, 1, K),
        tensor2(c.svh.data(), RAD_F16, N, 1),
        tensor2(c.suh1.empty() ? nullptr : (void*)c.suh1.data(), RAD_F16, 1, K),
        tensor2(y.data(), RAD_F16, M, N),
    };
    const char* dts = bits == 4 ? "exl3k4" : bits == 6 ? "exl3k6" : "exl3k3";
    RadParam params[5] = { iparam("M", M), iparam("N", N), iparam("K", K),
                           sparam("dtype", dts), sparam("codebook", exl3_codebook_name(codebook)) };
    void* inst = nullptr;
    check(exl3dense_linear_ref_init(params, 5, 0, 1, &inst) == RAD_OK, "host linear init");
    RadArgs a{ t, EXL3DENSE_L_N_OPD, params, 5, nullptr, 0, inst, 0, 1 };
    check(exl3dense_linear_ref_launch(&a, nullptr) == RAD_OK, "host linear row launch");
    const std::vector<uint16_t> want = oracle(c);
    const double rel = rel_l2(y, want, nullptr);
    const bool ok = rel < kBound;
    char name[64];
    std::snprintf(name, sizeof name, "launch %lldx%lld M=%lld", (long long)N, (long long)K,
                  (long long)M);
    std::printf("%-34s %s rel_l2=%.3e (host row)\n", name, ok ? "ok  " : "FAIL", rel);
    if (!ok) ++failures;
    exl3dense_linear_ref_fini(inst);
}

}  /* namespace */

int main() {
    unsigned seed = 500;
    run_case("k1 mul1 128x256 M=2", 128, 256, 2, 1, EXL3_CB_MUL1, false, false, false, false, seed++);
    run_case("k4 mul1 128x128 M=1", 128, 128, 1, 4, EXL3_CB_MUL1, false, false, false, false, seed++);
    run_case("k4 mul1 128x128 M=16", 128, 128, 16, 4, EXL3_CB_MUL1, false, false, false, false, seed++);
    run_case("k4 mul1 bf16-y 128x256 M=15", 128, 256, 15, 4, EXL3_CB_MUL1, false, false, true, false, seed++);
    run_case("k3 3inst 256x128 M=3", 256, 128, 3, 3, EXL3_CB_3INST, false, false, false, false, seed++);
    run_case("k5 mcg 384x256 M=8", 384, 256, 8, 5, EXL3_CB_MCG, false, false, false, false, seed++);
    run_case("k6 mul1 256x384 M=17", 256, 384, 17, 6, EXL3_CB_MUL1, false, false, false, false, seed++);
    run_case("k2 mul1 128x128 M=64", 128, 128, 64, 2, EXL3_CB_MUL1, false, false, false, false, seed++);
    run_case("k8 3inst 128x256 M=33", 128, 256, 33, 8, EXL3_CB_3INST, false, false, false, false, seed++);
    run_case("k4 mul1 256x128 M=8 stacked", 256, 128, 8, 4, EXL3_CB_MUL1, true, false, false, false, seed++);
    run_case("k4 mul1 128x128 M=8 bf16 a", 128, 128, 8, 4, EXL3_CB_MUL1, false, true, false, false, seed++);

    run_args_cases();
    run_host_launch_case(128, 128, 4, 4, EXL3_CB_MUL1, false, seed++);
    run_host_launch_case(256, 128, 17, 6, EXL3_CB_MCG, true, seed++);

    if (failures) {
        std::printf("exl3dense_linear_host: FAIL (%d)\n", failures);
        return 1;
    }
    std::printf("exl3dense_linear_host: PASS\n");
    return 0;
}
