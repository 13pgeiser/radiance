/* gpu_linear_test.hip -- the device check for exl3_linear, through the plugin's own launch rows.
 *
 * Runs exl3dense_linear_decode_launch (the decode band) and exl3dense_linear_prefill_launch (the
 * prefill band) on the same operands as exl3dense_linear_host, and requires the bytes to match: the
 * device rows do the host reference's operations in the same order (fp32 sums over k ascending, no
 * FMA), so the only acceptable difference is zero. Also checks the two bands against each other at
 * the M = 16 / 17 boundary, and that the launch rows refuse what the args reader refuses.
 *
 * `--case DIR` is the other mode: read a pass's operands from DIR and write the band's y to
 * DIR/y.bin, so exllamav3_linear_compare.py can compare the real kernel against the native
 * operator on the same bytes.
 *
 * Meta.txt, one line:  M N K bits codebook a_bf16
 * Files: a.bin (f16 [M,K]), codes.bin (uK [N,K] dense), suh.bin (f16 [K]), svh.bin (f16 [N]).
 *
 * GPU-only, no model run. Run under flock /tmp/gpu0.lock with HIP_VISIBLE_DEVICES=0.
 */
#include <hip/hip_runtime.h>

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

void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        ++failures;
    }
}

void hip_ok(hipError_t e, const char* what) {
    if (e != hipSuccess) {
        std::printf("FAIL: %s: %s\n", what, hipGetErrorString(e));
        ++failures;
    }
}

std::vector<uint8_t> read_file(const std::string& path) {
    std::vector<uint8_t> b;
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) {
        std::printf("FAIL: cannot open %s\n", path.c_str());
        std::exit(2);
    }
    std::fseek(f, 0, SEEK_END);
    const long n = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    if (n < 0) { std::fclose(f); std::exit(2); }
    b.resize((size_t)n);
    if (n && std::fread(b.data(), 1, (size_t)n, f) != (size_t)n) { std::fclose(f); std::exit(2); }
    std::fclose(f);
    return b;
}

void write_file(const std::string& path, const void* p, size_t n) {
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f || std::fwrite(p, 1, n, f) != n) {
        std::printf("FAIL: cannot write %s\n", path.c_str());
        std::exit(2);
    }
    std::fclose(f);
}

struct Case {
    int64_t N = 0, K = 0, M = 0;
    int bits = 4, codebook = EXL3_CB_MUL1;
    bool bf16_a = false;
    std::vector<uint8_t> codes;
    std::vector<uint16_t> suh, svh, a;
};

Case make_case(int64_t N, int64_t K, int64_t M, int bits, int codebook, unsigned seed) {
    std::mt19937 rng(seed);
    Case c;
    c.N = N; c.K = K; c.M = M; c.bits = bits; c.codebook = codebook;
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
    c.a.resize((size_t)(M * K));
    std::normal_distribution<double> nd(0.0, 0.5);
    for (auto& h : c.a) h = exl3_half_from_double(nd(rng));
    return c;
}

/* One launch through the plugin's row. `band` picks the row the dispatch rule picks: the decode
 * band for M <= 16, the prefill band above it. */
int launch(const Case& c, std::vector<uint16_t>& y, bool force_prefill) {
    void *d_a = nullptr, *d_codes = nullptr, *d_suh = nullptr, *d_svh = nullptr, *d_y = nullptr;
    const size_t codes_bytes = (size_t)(c.N * ((c.K * c.bits) / 8));
    hip_ok(hipMalloc(&d_a, (size_t)(c.M * c.K * 2)), "hipMalloc a");
    hip_ok(hipMalloc(&d_codes, codes_bytes), "hipMalloc codes");
    hip_ok(hipMalloc(&d_suh, (size_t)(c.K * 2)), "hipMalloc suh");
    hip_ok(hipMalloc(&d_svh, (size_t)(c.N * 2)), "hipMalloc svh");
    hip_ok(hipMalloc(&d_y, (size_t)(c.M * c.N * 2)), "hipMalloc y");
    hip_ok(hipMemcpy(d_a, c.a.data(), (size_t)(c.M * c.K * 2), hipMemcpyHostToDevice), "copy a");
    hip_ok(hipMemcpy(d_codes, c.codes.data(), codes_bytes, hipMemcpyHostToDevice), "copy codes");
    hip_ok(hipMemcpy(d_suh, c.suh.data(), (size_t)(c.K * 2), hipMemcpyHostToDevice), "copy suh");
    hip_ok(hipMemcpy(d_svh, c.svh.data(), (size_t)(c.N * 2), hipMemcpyHostToDevice), "copy svh");

    RadTensor t[EXL3DENSE_L_N_OPD];
    std::memset(t, 0, sizeof t);
    t[EXL3DENSE_L_A] = { d_a, RAD_F16, 2, { c.M, c.K }, { c.K, 1 } };
    t[EXL3DENSE_L_CODES] = { d_codes, exl3dense_codes_dtype(c.bits), 2, { c.N, c.K }, { c.K, 1 } };
    t[EXL3DENSE_L_SUH] = { d_suh, RAD_F16, 2, { 1, c.K }, { c.K, 1 } };
    t[EXL3DENSE_L_SVH] = { d_svh, RAD_F16, 2, { c.N, 1 }, { 1, 1 } };
    t[EXL3DENSE_L_SUH1] = { nullptr, RAD_F16, 2, { 1, c.K }, { c.K, 1 } };
    t[EXL3DENSE_L_Y] = { d_y, RAD_F16, 2, { c.M, c.N }, { c.N, 1 } };
    RadParam p[5] = { { "M", RAD_P_INT, c.M, 0, nullptr, 0 },
                      { "N", RAD_P_INT, c.N, 0, nullptr, 0 },
                      { "K", RAD_P_INT, c.K, 0, nullptr, 0 },
                      { "dtype", RAD_P_STR, 0, 0, "exl3k4", 0 },
                      { "codebook", RAD_P_STR, 0, 0, exl3_codebook_name(c.codebook), 0 } };
    char dts[8];
    std::snprintf(dts, sizeof dts, "exl3k%d", c.bits);
    p[3].sval = dts;
    RadArgs a{ t, EXL3DENSE_L_N_OPD, p, 5, nullptr, 0, nullptr, 0, 1 };

    const bool prefill = force_prefill || c.M > EXL3DENSE_LINEAR_DECODE_M;
    const int rc = prefill ? exl3dense_linear_prefill_launch(&a, nullptr)
                           : exl3dense_linear_decode_launch(&a, nullptr);
    if (rc == RAD_OK) {
        hip_ok(hipDeviceSynchronize(), "sync");
        hip_ok(hipMemcpy(y.data(), d_y, (size_t)(c.M * c.N * 2), hipMemcpyDeviceToHost), "copy y");
    }
    hip_ok(hipFree(d_a), "free a");
    hip_ok(hipFree(d_codes), "free codes");
    hip_ok(hipFree(d_suh), "free suh");
    hip_ok(hipFree(d_svh), "free svh");
    hip_ok(hipFree(d_y), "free y");
    return rc;
}

std::vector<uint16_t> host_ref(const Case& c) {
    std::vector<uint16_t> y((size_t)(c.M * c.N), 0xDEADu);
    Exl3LinearCall k{};
    k.a = c.a.data();
    k.a_dtype = RAD_F16;
    k.a_pitch = c.K;
    k.codes = c.codes.data();
    k.codes_row_bytes = (c.K * c.bits) / 8;
    k.suh = c.suh.data();
    k.svh = c.svh.data();
    k.suh1 = nullptr;
    k.y = y.data();
    k.M = c.M; k.N = c.N; k.K = c.K;
    k.bits = c.bits;
    k.codebook = c.codebook;
    std::vector<float> wblk((size_t)(128 * c.K)), xr((size_t)c.K), col(128);
    const int rc = exl3dense_linear_host(&k, wblk.data(), xr.data(), col.data());
    check(rc == RAD_OK, "host reference accepted the case");
    return y;
}

double rel_l2(const std::vector<uint16_t>& got, const std::vector<uint16_t>& want) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < want.size(); ++i) {
        const double a = rad_f16_to_f32(got[i]), b = rad_f16_to_f32(want[i]);
        num += (a - b) * (a - b);
        den += b * b;
    }
    return den > 0.0 ? std::sqrt(num / den) : 0.0;
}

void run_case(const char* name, int64_t N, int64_t K, int64_t M, int bits, int codebook,
              unsigned seed) {
    const Case c = make_case(N, K, M, bits, codebook, seed);
    std::vector<uint16_t> got((size_t)(M * N), 0xDEADu);
    const int rc = launch(c, got, false);
    if (rc != RAD_OK) {
        std::printf("FAIL: %-34s launch refused (%d)\n", name, rc);
        ++failures;
        return;
    }
    const std::vector<uint16_t> want = host_ref(c);
    int64_t mism = 0;
    size_t first = 0;
    for (size_t i = 0; i < want.size(); ++i)
        if (got[i] != want[i]) {
            if (!mism) first = i;
            ++mism;
        }
    const double rel = rel_l2(got, want);
    const bool ok = mism == 0 && rel == 0.0;
    if (mism)
        std::printf("     first mismatch i=%zu m=%zu n=%zu got=0x%04x want=0x%04x "
                    "(got=%g want=%g)\n", first, first / (size_t)want.size() ? 0 : 0,
                    first % (size_t)c.N, got[first], want[first],
                    (double)rad_f16_to_f32(got[first]), (double)rad_f16_to_f32(want[first]));
    std::printf("%-34s %s device_vs_host mism=%lld rel_l2=%.3e\n", name, ok ? "ok  " : "FAIL",
                (long long)mism, rel);
    if (!ok) ++failures;
}

/* The two bands must give the same bits: the prefill kernel forced at M = 16. */
void run_band_boundary() {
    const Case c = make_case(128, 256, EXL3DENSE_LINEAR_DECODE_M, 4, EXL3_CB_MUL1, 77);
    std::vector<uint16_t> dec((size_t)(c.M * c.N)), pre((size_t)(c.M * c.N));
    const int r1 = launch(c, dec, false), r2 = launch(c, pre, true);
    check(r1 == RAD_OK && r2 == RAD_OK, "both bands launched at M=16");
    int64_t mism = 0;
    for (size_t i = 0; i < dec.size(); ++i) mism += dec[i] != pre[i];
    std::printf("%-34s %s mism=%lld\n", "bands agree at M=16", mism == 0 ? "ok  " : "FAIL",
                (long long)mism);
    if (mism) ++failures;
}

void run_negative_cases() {
    const Case c = make_case(128, 128, 4, 4, EXL3_CB_MUL1, 91);
    std::vector<uint16_t> y((size_t)(c.M * c.N));
    void *d_a = nullptr, *d_codes = nullptr, *d_suh = nullptr, *d_svh = nullptr, *d_y = nullptr;
    hip_ok(hipMalloc(&d_a, (size_t)(c.M * c.K * 2)), "neg malloc a");
    hip_ok(hipMalloc(&d_codes, (size_t)(c.N * ((c.K * c.bits) / 8))), "neg malloc codes");
    hip_ok(hipMalloc(&d_suh, (size_t)(c.K * 2)), "neg malloc suh");
    hip_ok(hipMalloc(&d_svh, (size_t)(c.N * 2)), "neg malloc svh");
    hip_ok(hipMalloc(&d_y, (size_t)(c.M * c.N * 2)), "neg malloc y");
    hip_ok(hipMemcpy(d_a, c.a.data(), (size_t)(c.M * c.K * 2), hipMemcpyHostToDevice), "neg a");
    hip_ok(hipMemcpy(d_codes, c.codes.data(), (size_t)(c.N * ((c.K * c.bits) / 8)),
                     hipMemcpyHostToDevice), "neg codes");
    hip_ok(hipMemcpy(d_suh, c.suh.data(), (size_t)(c.K * 2), hipMemcpyHostToDevice), "neg suh");
    hip_ok(hipMemcpy(d_svh, c.svh.data(), (size_t)(c.N * 2), hipMemcpyHostToDevice), "neg svh");

    RadTensor t[EXL3DENSE_L_N_OPD];
    std::memset(t, 0, sizeof t);
    t[EXL3DENSE_L_A] = { d_a, RAD_F16, 2, { c.M, c.K }, { c.K, 1 } };
    t[EXL3DENSE_L_CODES] = { d_codes, RAD_U4, 2, { c.N, c.K }, { c.K, 1 } };
    t[EXL3DENSE_L_SUH] = { d_suh, RAD_F16, 2, { 1, c.K }, { c.K, 1 } };
    t[EXL3DENSE_L_SVH] = { d_svh, RAD_F16, 2, { c.N, 1 }, { 1, 1 } };
    t[EXL3DENSE_L_SUH1] = { nullptr, RAD_F16, 2, { 1, c.K }, { c.K, 1 } };
    t[EXL3DENSE_L_Y] = { d_y, RAD_F16, 2, { c.M, c.N }, { c.N, 1 } };
    RadParam p[5] = { { "M", RAD_P_INT, c.M, 0, nullptr, 0 },
                      { "N", RAD_P_INT, c.N, 0, nullptr, 0 },
                      { "K", RAD_P_INT, c.K, 0, nullptr, 0 },
                      { "dtype", RAD_P_STR, 0, 0, "exl3k4", 0 },
                      { "codebook", RAD_P_STR, 0, 0, "mul1", 0 } };
    RadArgs a{ t, EXL3DENSE_L_N_OPD, p, 5, nullptr, 0, nullptr, 0, 1 };
    check(exl3dense_linear_decode_launch(&a, nullptr) == RAD_OK, "negative baseline launches");

    RadParam m17[5] = { { "M", RAD_P_INT, 17, 0, nullptr, 0 }, p[1], p[2], p[3], p[4] };
    a.p = m17;
    check(exl3dense_linear_decode_launch(&a, nullptr) == RAD_E_SHAPE,
          "decode band refuses M=17");
    a.p = p;

    RadTensor bad = t[EXL3DENSE_L_Y];
    bad.dtype = RAD_BF16;
    RadTensor t2[EXL3DENSE_L_N_OPD];
    std::memcpy(t2, t, sizeof t);
    t2[EXL3DENSE_L_Y] = bad;
    a.t = t2;
    check(exl3dense_linear_decode_launch(&a, nullptr) == RAD_E_DTYPE, "bf16 y refused");
    a.t = t;

    std::memcpy(t2, t, sizeof t);
    t2[EXL3DENSE_L_CODES].data = nullptr;
    a.t = t2;
    check(exl3dense_linear_decode_launch(&a, nullptr) == RAD_E_INVAL, "null codes refused");
    a.t = t;

    std::memcpy(t2, t, sizeof t);
    t2[EXL3DENSE_L_CODES].dtype = RAD_U5;
    a.t = t2;
    check(exl3dense_linear_decode_launch(&a, nullptr) == RAD_E_DTYPE, "codes dtype refused");
    a.t = t;

    std::memcpy(t2, t, sizeof t);
    t2[EXL3DENSE_L_A].shape[1] = 64;
    a.t = t2;
    check(exl3dense_linear_decode_launch(&a, nullptr) == RAD_E_SHAPE, "short activation refused");
    a.t = t;

    std::memcpy(t2, t, sizeof t);
    t2[EXL3DENSE_L_CODES].shape[0] = 129;
    a.t = t2;
    check(exl3dense_linear_decode_launch(&a, nullptr) == RAD_E_SHAPE, "N%128 refused");
    a.t = t;

    hip_ok(hipFree(d_a), "neg free a");
    hip_ok(hipFree(d_codes), "neg free codes");
    hip_ok(hipFree(d_suh), "neg free suh");
    hip_ok(hipFree(d_svh), "neg free svh");
    hip_ok(hipFree(d_y), "neg free y");
}

/* --case DIR: run one pass's operands through the band its M selects and write DIR/y.bin. */
int run_case_dir(const std::string& dir) {
    const std::vector<uint8_t> meta = read_file(dir + "/meta.txt");
    char cbn[32] = { 0 };
    long long M = 0, N = 0, K = 0;
    int bits = 0, a_bf16 = 0;
    if (std::sscanf((const char*)meta.data(), "%lld %lld %lld %d %31s %d", &M, &N, &K, &bits, cbn,
                    &a_bf16) != 6) {
        std::printf("FAIL: %s/meta.txt is not 'M N K bits codebook a_bf16'\n", dir.c_str());
        return 2;
    }
    Case c;
    c.M = M; c.N = N; c.K = K; c.bits = bits; c.bf16_a = a_bf16 != 0;
    c.codebook = exl3_codebook_from_name(cbn);
    if (c.codebook < 0) {
        std::printf("FAIL: codebook '%s'\n", cbn);
        return 2;
    }
    const std::vector<uint8_t> codes = read_file(dir + "/codes.bin");
    const std::vector<uint8_t> suh = read_file(dir + "/suh.bin");
    const std::vector<uint8_t> svh = read_file(dir + "/svh.bin");
    const std::vector<uint8_t> a = read_file(dir + "/a.bin");
    const size_t rb = (size_t)((K * bits) / 8);
    if (codes.size() != (size_t)N * rb || suh.size() != (size_t)K * 2 ||
        svh.size() != (size_t)N * 2 || a.size() != (size_t)(M * K * 2)) {
        std::printf("FAIL: %s: operand file sizes do not match the meta line\n", dir.c_str());
        return 2;
    }
    c.codes = codes;
    c.suh.resize((size_t)K);
    c.svh.resize((size_t)N);
    c.a.resize((size_t)(M * K));
    std::memcpy(c.suh.data(), suh.data(), suh.size());
    std::memcpy(c.svh.data(), svh.data(), svh.size());
    std::memcpy(c.a.data(), a.data(), a.size());

    std::vector<uint16_t> y((size_t)(M * N));
    const int rc = launch(c, y, false);
    if (rc != RAD_OK) {
        std::printf("FAIL: %s: launch refused (%d)\n", dir.c_str(), rc);
        return 1;
    }
    write_file(dir + "/y.bin", y.data(), (size_t)(M * N * 2));
    std::printf("ran %s: M=%lld N=%lld K=%lld k%d %s -> y.bin\n", dir.c_str(), M, N, K, bits, cbn);
    return 0;
}

}  /* namespace */

int main(int argc, char** argv) {
    int devs = 0;
    if (hipGetDeviceCount(&devs) != hipSuccess || devs < 1) {
        std::printf("SKIP: no HIP device visible\n");
        return 77;
    }
    hipDeviceProp_t prop{};
    hip_ok(hipGetDeviceProperties(&prop, 0), "device properties");
    std::printf("device: %s (%s), LDS a block %zu B\n", prop.name, prop.gcnArchName,
                (size_t)prop.sharedMemPerBlock);

    if (argc == 3 && std::strcmp(argv[1], "--case") == 0) return run_case_dir(argv[2]);
    if (argc != 2) {
        std::printf("usage: %s VECTOR_DIR | --case DIR\n", argv[0]);
        return 2;
    }

    const std::string vdir = argv[1];
    const char* ids[4] = { "k3", "k4", "k5", "k6" };
    const int bitss[4] = { 3, 4, 5, 6 };
    for (int i = 0; i < 4; ++i) {
        /* WS-A's real 128x128 blocks, canonical planes as the importer wrote them. */
        Case c;
        c.N = 128; c.K = 128; c.bits = bitss[i]; c.codebook = EXL3_CB_MUL1;
        const std::string base = vdir + "/" + ids[i] + "/";
        c.codes = read_file(base + "codes.bin");
        const std::vector<uint8_t> suhb = read_file(base + "suh.bin");
        const std::vector<uint8_t> svhb = read_file(base + "svh.bin");
        c.suh.resize(128);
        c.svh.resize(128);
        std::memcpy(c.suh.data(), suhb.data(), 128 * 2);
        std::memcpy(c.svh.data(), svhb.data(), 128 * 2);
        const int64_t ms[4] = { 1, 8, 16, 17 };
        for (int64_t M : ms) {
            c.M = M;
            std::mt19937 rng(700u + (unsigned)i * 10u + (unsigned)M);
            std::normal_distribution<double> nd(0.0, 0.5);
            c.a.resize((size_t)(M * 128));
            for (auto& h : c.a) h = exl3_half_from_double(nd(rng));
            std::vector<uint16_t> got((size_t)(M * 128), 0xDEADu);
            const int rc = launch(c, got, false);
            char name[64];
            std::snprintf(name, sizeof name, "real %s M=%lld", ids[i], (long long)M);
            if (rc != RAD_OK) {
                std::printf("FAIL: %-34s launch refused (%d)\n", name, rc);
                ++failures;
                continue;
            }
            const std::vector<uint16_t> want = host_ref(c);
            int64_t mism = 0;
            for (size_t j = 0; j < want.size(); ++j) mism += got[j] != want[j];
            const double rel = rel_l2(got, want);
            const bool ok = mism == 0 && rel == 0.0;
            std::printf("%-34s %s device_vs_host mism=%lld rel_l2=%.3e\n", name,
                        ok ? "ok  " : "FAIL", (long long)mism, rel);
            if (!ok) ++failures;
        }
    }

    unsigned seed = 900;
    for (int bits = 2; bits <= 8; ++bits)
        for (int cb = EXL3_CB_3INST; cb <= EXL3_CB_MUL1; ++cb) {
            char name[64];
            std::snprintf(name, sizeof name, "synth k%d %s M=16", bits, exl3_codebook_name(cb));
            run_case(name, 128, 128, 16, bits, cb, seed++);
            std::snprintf(name, sizeof name, "synth k%d %s M=33", bits, exl3_codebook_name(cb));
            run_case(name, 256, 128, 33, bits, cb, seed++);
        }
    run_case("synth k4 mul1 512x512 M=1024", 512, 512, 1024, 4, EXL3_CB_MUL1, seed++);
    run_case("synth k5 mcg 384x256 M=17", 384, 256, 17, 5, EXL3_CB_MCG, seed++);
    run_band_boundary();
    run_negative_cases();

    if (failures) {
        std::printf("exl3dense_linear_gpu: FAIL (%d)\n", failures);
        return 1;
    }
    std::printf("exl3dense_linear_gpu: PASS\n");
    return 0;
}
