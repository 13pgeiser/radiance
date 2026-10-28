/* synthetic_test.cpp -- the host-only check for exl3_dequant_bf16.
 *
 * Builds canonical codes + suh/svh/suh1 planes for every K and codebook, runs the library's host
 * oracle, and compares it with the authoritative exl3_decode_rows followed by rad_f32_to_bf16.
 * The two must agree bit for bit (the host oracle is the same operation order); a >1 bf16-ulp
 * difference is a failure, and so is any accepted malformed call.
 */
#include "exl3dense.h"
#include "rad_plugin.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

int failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        ++failures;
    }
}

int64_t bf16_key(uint16_t u) {
    const int64_t sign = (u >> 15) & 1;
    const int64_t mag = u & 0x7FFFu;
    return sign ? -mag : mag;
}

struct Planes {
    std::vector<uint8_t> codes;
    std::vector<uint16_t> suh, svh, suh1;
    int64_t N = 0, K = 0;
    int bits = 0, codebook = 0;
};

Planes make_planes(int64_t N, int64_t K, int bits, int codebook, bool stacked, unsigned seed) {
    std::mt19937 rng(seed);
    Planes p;
    p.N = N;
    p.K = K;
    p.bits = bits;
    p.codebook = codebook;
    const int64_t rb = exl3_codes_row_bytes(K, bits);
    p.codes.assign((size_t)(N * rb), 0);
    const uint32_t values = 1u << bits;
    for (int64_t i = 0; i < N; ++i)
        for (int64_t j = 0; j < K; ++j)
            exl3_codes_set(p.codes.data(), rb, bits, i, j, (uint32_t)(rng() % values));
    auto scales = [&](int64_t n) {
        std::vector<uint16_t> v((size_t)n);
        std::uniform_real_distribution<double> d(-2.0, 2.0);
        for (auto& h : v) h = exl3_half_from_double(d(rng));
        return v;
    };
    p.suh = scales(K);
    p.svh = scales(N);
    if (stacked) p.suh1 = scales(K);
    return p;
}

Exl3DenseCall call_for(const Planes& p) {
    Exl3DenseCall c{};
    c.codes = p.codes.data();
    c.codes_row_bytes = (p.K * p.bits) / 8;
    c.suh = p.suh.data();
    c.svh = p.svh.data();
    c.suh1 = p.suh1.empty() ? nullptr : p.suh1.data();
    c.N = p.N;
    c.K = p.K;
    c.bits = p.bits;
    c.codebook = p.codebook;
    return c;
}

/* The authoritative host decode: exl3_decode_rows (f32) then ONE bf16 RNE conversion. */
std::vector<uint16_t> oracle(const Planes& p) {
    Exl3View v{};
    v.rows = p.N;
    v.cols = p.K;
    v.bits = p.bits;
    v.codebook = p.codebook;
    v.codes = p.codes.data();
    v.codes_row_bytes = (p.K * p.bits) / 8;
    v.suh = p.suh.data();
    v.suh1 = p.suh1.empty() ? nullptr : p.suh1.data();
    v.svh = p.svh.data();
    std::vector<float> f((size_t)(p.N * p.K));
    const int rc = exl3_decode_rows(&v, 0, p.N, f.data());
    check(rc == EXL3_OK, "exl3_decode_rows returned non-OK");
    std::vector<uint16_t> out((size_t)(p.N * p.K));
    for (size_t i = 0; i < out.size(); ++i) out[i] = rad_f32_to_bf16(f[i]);
    return out;
}

void run_case(int64_t N, int64_t K, int bits, int codebook, bool stacked, unsigned seed) {
    Planes p = make_planes(N, K, bits, codebook, stacked, seed);
    const std::vector<uint16_t> want = oracle(p);
    std::vector<float> blk((size_t)(128 * K));
    std::vector<uint16_t> got((size_t)(N * K));
    Exl3DenseCall c = call_for(p);
    c.y = got.data();
    const int rc = exl3dense_decode_host(&c, blk.data());
    if (rc != RAD_OK) {
        std::printf("FAIL: decode_host returned %d for K=%d cb=%d\n", rc, bits, codebook);
        ++failures;
        return;
    }
    int64_t worst = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        const int64_t d = std::llabs(bf16_key(got[i]) - bf16_key(want[i]));
        if (d > worst) worst = d;
    }
    if (worst != 0) {
        std::printf("FAIL: K=%d cb=%d N=%lld K_in=%lld max bf16 ulp %lld\n", bits, codebook,
                    (long long)N, (long long)K, (long long)worst);
        ++failures;
    } else {
        std::printf("ok: K=%d cb=%s N=%lld K_in=%lld%s\n", bits,
                    exl3_codebook_name(codebook), (long long)N, (long long)K,
                    stacked ? " stacked" : "");
    }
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
    Planes p = make_planes(128, 128, 4, EXL3_CB_MUL1, false, 99);
    std::vector<uint16_t> y((size_t)(p.N * p.K));
    std::vector<uint16_t> suh(p.suh), svh(p.svh);
    RadTensor t[EXL3DENSE_N_OPD] = {
        tensor2(p.codes.data(), exl3dense_codes_dtype(4), 128, 128),
        tensor2(suh.data(), RAD_F16, 1, 128),
        tensor2(svh.data(), RAD_F16, 128, 1),
        tensor2(nullptr, RAD_F16, 1, 128),
        tensor2(y.data(), RAD_BF16, 128, 128),
    };
    RadParam good[4] = { iparam("N", 128), iparam("K", 128), sparam("dtype", "exl3k4"),
                         sparam("codebook", "mul1") };
    RadArgs a{ t, EXL3DENSE_N_OPD, good, 4, nullptr, 0, nullptr, 0, 1 };
    Exl3DenseCall c{};
    check(exl3dense_args(&a, &c) == RAD_OK, "valid args accepted");
    check(c.suh1 == nullptr, "absent suh1 is null");

    RadParam badcb[4] = { good[0], good[1], good[2], sparam("codebook", "nope") };
    a.p = badcb;
    check(exl3dense_args(&a, &c) == RAD_E_INVAL, "unknown codebook refused");
    a.p = good;

    RadTensor k1t[EXL3DENSE_N_OPD];
    std::memcpy(k1t, t, sizeof k1t);
    k1t[EXL3DENSE_P_CODES] = tensor2(p.codes.data(), exl3dense_codes_dtype(1), 128, 128);
    RadParam k1dt[4] = { good[0], good[1], sparam("dtype", "exl3k1"), good[3] };
    RadArgs a1{ k1t, EXL3DENSE_N_OPD, k1dt, 4, nullptr, 0, nullptr, 0, 1 };
    check(exl3dense_args(&a1, &c) == RAD_OK, "exl3k1 is a GEMM dtype (K=1)");

    RadTensor mismatched[EXL3DENSE_N_OPD];
    std::memcpy(mismatched, t, sizeof t);
    mismatched[0].dtype = RAD_U5;
    a.t = mismatched;
    check(exl3dense_args(&a, &c) == RAD_E_DTYPE, "codes dtype / K mismatch refused");
    a.t = t;

    RadTensor wrongn[EXL3DENSE_N_OPD];
    std::memcpy(wrongn, t, sizeof t);
    wrongn[0].shape[0] = 129;
    a.t = wrongn;
    check(exl3dense_args(&a, &c) == RAD_E_SHAPE, "N not a multiple of 128 refused");
    a.t = t;

    RadTensor noncontig[EXL3DENSE_N_OPD];
    std::memcpy(noncontig, t, sizeof t);
    noncontig[0].stride[0] = 129;
    a.t = noncontig;
    check(exl3dense_args(&a, &c) == RAD_E_STRIDE, "codes pitch mismatch refused");
    a.t = t;

    /* suh1 with N=128: refused, because a stacked weight's halves must be whole 128 blocks. */
    RadTensor stacked[EXL3DENSE_N_OPD];
    std::memcpy(stacked, t, sizeof t);
    stacked[EXL3DENSE_P_SUH1].data = suh.data();
    a.t = stacked;
    check(exl3dense_args(&a, &c) == RAD_E_SHAPE, "suh1 with N=128 refused");
    a.t = t;

    /* Fail closed on a null codes plane: a weight operand with no bytes is not a zero weight. */
    RadTensor nullcodes[EXL3DENSE_N_OPD];
    std::memcpy(nullcodes, t, sizeof t);
    nullcodes[EXL3DENSE_P_CODES].data = nullptr;
    a.t = nullcodes;
    check(exl3dense_args(&a, &c) == RAD_E_INVAL, "null codes refused");
    a.t = t;

    /* Shape products from caller metadata must not wrap into a small allocation. */
    RadParam huge[4] = { iparam("N", (INT64_MAX / 128) * 128), iparam("K", 128),
                         good[2], good[3] };
    a.p = huge;
    check(exl3dense_args(&a, &c) == RAD_E_SHAPE, "overflowing N*K refused");
    RadOpdDesc d{};
    check(exl3dense_shape(huge, 4, EXL3DENSE_P_CODES, &d) == RAD_E_UNSUPPORTED,
          "overflowing shape hook refused");
    a.p = good;
}

/* The full host row: init allocates the 128*K f32 block, launch validates RadArgs and writes the
 * same bytes exl3dense_decode_host does. */
void run_host_launch_case(int bits, int cb, int64_t N, int64_t K, bool stacked, unsigned seed) {
    Planes p = make_planes(N, K, bits, cb, stacked, seed);
    std::vector<uint16_t> y((size_t)(N * K));
    std::vector<uint16_t> suh(p.suh), svh(p.svh), suh1(p.suh1);
    RadTensor t[EXL3DENSE_N_OPD] = {
        tensor2(p.codes.data(), exl3dense_codes_dtype(bits), N, K),
        tensor2(suh.data(), RAD_F16, 1, K),
        tensor2(svh.data(), RAD_F16, N, 1),
        tensor2(stacked ? (void*)suh1.data() : nullptr, RAD_F16, 1, K),
        tensor2(y.data(), RAD_BF16, N, K),
    };
    RadParam params[4] = { iparam("N", N), iparam("K", K),
                           sparam("dtype", bits == 4 ? "exl3k4" : "exl3k6"),
                           sparam("codebook", exl3_codebook_name(cb)) };
    void* inst = nullptr;
    check(exl3dense_ref_init(params, 4, 0, 1, &inst) == RAD_OK, "host init");
    RadArgs a{ t, EXL3DENSE_N_OPD, params, 4, nullptr, 0, inst, 0, 1 };
    check(exl3dense_ref_launch(&a, nullptr) == RAD_OK, "host row launch");
    const std::vector<uint16_t> want = oracle(p);
    int mism = 0;
    for (size_t i = 0; i < y.size(); ++i) mism += y[i] != want[i];
    if (mism) {
        std::printf("FAIL: host row K=%d N=%lld K_in=%lld: %d mismatches\n", bits, (long long)N,
                    (long long)K, mism);
        ++failures;
    }
    exl3dense_ref_fini(inst);
}

}  /* namespace */

int main() {
    check(exl3dense_bits_from_dtype("exl3k2") == 2, "exl3k2 -> 2");
    check(exl3dense_bits_from_dtype("exl3k8") == 8, "exl3k8 -> 8");
    check(exl3dense_bits_from_dtype("exl3k1") == 1, "exl3k1 names K=1");
    check(exl3dense_bits_from_dtype("exl3k9") == -1, "exl3k9 has no K");
    check(exl3dense_bits_from_dtype("") == -1, "empty dtype refused");

    unsigned seed = 1;
    for (int bits = 1; bits <= 8; ++bits)
        for (int cb = EXL3_CB_3INST; cb <= EXL3_CB_MUL1; ++cb)
            run_case(128, 128, bits, cb, false, seed++);
    run_case(256, 128, 4, EXL3_CB_MUL1, true, seed++);
    run_case(256, 256, 5, EXL3_CB_MCG, true, seed++);
    run_case(128, 256, 6, EXL3_CB_3INST, false, seed++);

    Planes bad = make_planes(128, 128, 4, EXL3_CB_MUL1, false, 7);
    Exl3DenseCall c = call_for(bad);
    std::vector<float> blk((size_t)(128 * bad.K));
    std::vector<uint16_t> y((size_t)(bad.N * bad.K));
    c.y = y.data();
    c.N = 129;
    check(exl3dense_decode_host(&c, blk.data()) == RAD_E_SHAPE, "decode_host N%128 refusal");
    c.N = 128;
    c.bits = 9;
    check(exl3dense_decode_host(&c, blk.data()) == RAD_E_INVAL, "decode_host K=9 refusal");
    c.bits = 4;
    c.codebook = -1;
    check(exl3dense_decode_host(&c, blk.data()) == RAD_E_INVAL, "decode_host codebook refusal");
    c.codebook = EXL3_CB_MUL1;
    c.suh1 = bad.suh.data();
    check(exl3dense_decode_host(&c, blk.data()) == RAD_E_SHAPE, "decode_host suh1/N refusal");

    run_args_cases();
    run_host_launch_case(4, EXL3_CB_MUL1, 128, 128, false, 41);
    run_host_launch_case(6, EXL3_CB_MCG, 256, 128, true, 42);

    if (failures) {
        std::printf("exl3dense_synthetic: FAIL (%d)\n", failures);
        return 1;
    }
    std::printf("exl3dense_synthetic: PASS\n");
    return 0;
}
