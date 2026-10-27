/* gpu_vector_test.hip -- the device-vs-oracle check for exl3_dequant_bf16.
 *
 * Runs the same exl3dense_kernel.hip.h the plugin launches, on:
 *   - WS-A's four real 128x128 EXL3 blocks (canonical codes, suh, svh, oracle_bf16.bin), and
 *   - synthetic blocks for every K=2..8 and every codebook, plus a stacked (suh1) case.
 * The oracle is exl3_decode_rows in f32 followed by one rad_f32_to_bf16, i.e. the contract's
 * host oracle. Every output element must be within 1 bf16 ulp; the real vectors additionally
 * report the exact mismatch count.
 *
 * GPU-only, no model run. Run under flock /tmp/gpu0.lock with HIP_VISIBLE_DEVICES=0.
 */
#include <hip/hip_runtime.h>

#include "exl3dense_kernel.hip.h"
#include "rad_plugin.h"

#include <cmath>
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

int64_t bf16_key(uint16_t u) {
    const int64_t sign = (u >> 15) & 1, mag = u & 0x7FFFu;
    return sign ? -mag : mag;
}

float bf16_to_f32(uint16_t h) {
    uint32_t u = (uint32_t)h << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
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

/* One device launch at N,K (multiples of 128), with the caller's host operands. */
int dequant_dev(const uint8_t* codes, int64_t rb, const uint16_t* suh, const uint16_t* svh,
                const uint16_t* suh1, uint16_t* y, int64_t N, int64_t K, int bits, int cb) {
    void *d_codes = nullptr, *d_suh = nullptr, *d_svh = nullptr, *d_suh1 = nullptr, *d_y = nullptr;
    const size_t cb_bytes = (size_t)(N * rb);
    hip_ok(hipMalloc(&d_codes, cb_bytes), "hipMalloc codes");
    hip_ok(hipMalloc(&d_suh, (size_t)K * 2), "hipMalloc suh");
    hip_ok(hipMalloc(&d_svh, (size_t)N * 2), "hipMalloc svh");
    hip_ok(hipMalloc(&d_y, (size_t)(N * K * 2)), "hipMalloc y");
    hip_ok(hipMemcpy(d_codes, codes, cb_bytes, hipMemcpyHostToDevice), "copy codes");
    hip_ok(hipMemcpy(d_suh, suh, (size_t)K * 2, hipMemcpyHostToDevice), "copy suh");
    hip_ok(hipMemcpy(d_svh, svh, (size_t)N * 2, hipMemcpyHostToDevice), "copy svh");
    if (suh1) {
        hip_ok(hipMalloc(&d_suh1, (size_t)K * 2), "hipMalloc suh1");
        if (!failures) hip_ok(hipMemcpy(d_suh1, suh1, (size_t)K * 2, hipMemcpyHostToDevice), "copy suh1");
    }
    hipLaunchKernelGGL(exl3dense_kernel::exl3_dequant_kernel, dim3((unsigned)(N / 128), (unsigned)(K / 128)),
                       dim3(128), 0, nullptr, (const unsigned char*)d_codes, (long long)rb,
                       (const unsigned short*)d_suh, (const unsigned short*)d_svh,
                       (const unsigned short*)d_suh1, (unsigned short*)d_y, (long long)N,
                       (long long)K, bits, cb);
    hip_ok(hipGetLastError(), "launch");
    if (!failures) hip_ok(hipMemcpy(y, d_y, (size_t)(N * K * 2), hipMemcpyDeviceToHost), "copy y");
    hip_ok(hipFree(d_codes), "free codes");
    hip_ok(hipFree(d_suh), "free suh");
    hip_ok(hipFree(d_svh), "free svh");
    if (d_suh1) hip_ok(hipFree(d_suh1), "free suh1");
    hip_ok(hipFree(d_y), "free y");
    return 0;
}

std::vector<uint16_t> host_oracle(const std::vector<uint8_t>& codes, int64_t rb,
                                  const std::vector<uint16_t>& suh, const std::vector<uint16_t>& svh,
                                  const std::vector<uint16_t>& suh1, int64_t N, int64_t K, int bits,
                                  int cb, std::vector<float>* f32) {
    Exl3View v{};
    v.rows = N; v.cols = K; v.bits = bits; v.codebook = cb;
    v.codes = codes.data(); v.codes_row_bytes = rb;
    v.suh = suh.data(); v.svh = svh.data();
    v.suh1 = suh1.empty() ? nullptr : suh1.data();
    f32->assign((size_t)(N * K), 0.0f);
    const int rc = exl3_decode_rows(&v, 0, N, f32->data());
    check(rc == EXL3_OK, "host oracle exl3_decode_rows");
    std::vector<uint16_t> b((size_t)(N * K));
    for (size_t i = 0; i < b.size(); ++i) b[i] = rad_f32_to_bf16((*f32)[i]);
    return b;
}

/* Relative L2 of two decoded-BF16 weights' GEMMs, over one fixed nonzero x. The op's answer is
 * BF16, so this is the contract's decoded-GEMM check: device BF16 against the oracle's BF16. */
double gemm_rel_bf16(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b, int64_t N,
                     int64_t K) {
    std::vector<double> x((size_t)K);
    for (int64_t k = 0; k < K; ++k) x[(size_t)k] = std::sin(0.013 * (double)k + 0.7) + 0.25;
    double num = 0.0, den = 0.0;
    for (int64_t n = 0; n < N; ++n) {
        double ya = 0.0, yb = 0.0;
        for (int64_t k = 0; k < K; ++k) {
            ya += (double)bf16_to_f32(a[(size_t)(n * K + k)]) * x[(size_t)k];
            yb += (double)bf16_to_f32(b[(size_t)(n * K + k)]) * x[(size_t)k];
        }
        num += (ya - yb) * (ya - yb);
        den += yb * yb;
    }
    return den > 0.0 ? std::sqrt(num / den) : 0.0;
}

/* The bf16 output's own rounding loss against the f32 oracle GEMM: informational, not the
 * device-vs-oracle check (the op's contract defines a BF16 result). */
double gemm_rel_f32(const std::vector<uint16_t>& wb, const std::vector<float>& wf, int64_t N,
                    int64_t K) {
    std::vector<double> x((size_t)K);
    for (int64_t k = 0; k < K; ++k) x[(size_t)k] = std::sin(0.013 * (double)k + 0.7) + 0.25;
    double num = 0.0, den = 0.0;
    for (int64_t n = 0; n < N; ++n) {
        double yb = 0.0, yf = 0.0;
        for (int64_t k = 0; k < K; ++k) {
            yb += (double)bf16_to_f32(wb[(size_t)(n * K + k)]) * x[(size_t)k];
            yf += (double)wf[(size_t)(n * K + k)] * x[(size_t)k];
        }
        num += (yb - yf) * (yb - yf);
        den += yf * yf;
    }
    return den > 0.0 ? std::sqrt(num / den) : 0.0;
}

void compare(const char* name, const std::vector<uint16_t>& got, const std::vector<uint16_t>& want,
             const std::vector<float>& f32, int64_t N, int64_t K) {
    int64_t worst = 0, mism = 0;
    double max_abs = 0.0, max_val = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        const int64_t d = std::llabs(bf16_key(got[i]) - bf16_key(want[i]));
        if (d) ++mism;
        if (d > worst) worst = d;
        const double a = std::fabs((double)bf16_to_f32(got[i]) - (double)f32[i]);
        if (a > max_abs) max_abs = a;
        const double v = std::fabs((double)f32[i]);
        if (v > max_val) max_val = v;
    }
    const double rel = max_val > 0.0 ? max_abs / max_val : 0.0;
    const double grel = gemm_rel_bf16(got, want, N, K);
    const double f32rel = gemm_rel_f32(got, f32, N, K);
    const bool ok = worst <= 1 && grel < 1e-3;
    std::printf("%-30s %s bf16_ulp=%lld mism=%lld abs=%.3e rel=%.3e gemm_rel=%.3e bf16_round_rel=%.3e\n",
                name, ok ? "ok" : "FAIL", (long long)worst, (long long)mism, max_abs, rel, grel,
                f32rel);
    if (!ok) ++failures;
}

void real_vectors(const std::string& dir) {
    struct Spec { const char* id; int bits; };
    const Spec specs[4] = { { "k3", 3 }, { "k4", 4 }, { "k5", 5 }, { "k6", 6 } };
    for (const Spec& s : specs) {
        const std::string base = dir + "/" + s.id + "/";
        const std::vector<uint8_t> codes = read_file(base + "codes.bin");
        const std::vector<uint8_t> suhb = read_file(base + "suh.bin");
        const std::vector<uint8_t> svhb = read_file(base + "svh.bin");
        const std::vector<uint8_t> wantb = read_file(base + "oracle_bf16.bin");
        const std::vector<uint8_t> f32b = read_file(base + "oracle_f32.bin");
        std::vector<uint16_t> suh(128), svh(128), want(128 * 128), got(128 * 128);
        std::vector<float> f32(128 * 128);
        std::memcpy(suh.data(), suhb.data(), suhb.size());
        std::memcpy(svh.data(), svhb.data(), svhb.size());
        std::memcpy(want.data(), wantb.data(), wantb.size());
        std::memcpy(f32.data(), f32b.data(), f32b.size());
        dequant_dev(codes.data(), (128 * s.bits) / 8, suh.data(), svh.data(), nullptr, got.data(),
                    128, 128, s.bits, EXL3_CB_MUL1);
        compare(s.id, got, want, f32, 128, 128);
    }
}

void synthetic_case(int64_t N, int64_t K, int bits, int cb, bool stacked, unsigned seed) {
    std::mt19937 rng(seed);
    const int64_t rb = exl3_codes_row_bytes(K, bits);
    std::vector<uint8_t> codes((size_t)(N * rb));
    const uint32_t values = 1u << bits;
    for (int64_t i = 0; i < N; ++i)
        for (int64_t j = 0; j < K; ++j)
            exl3_codes_set(codes.data(), rb, bits, i, j, (uint32_t)(rng() % values));
    std::uniform_real_distribution<double> d(-2.0, 2.0);
    std::vector<uint16_t> suh((size_t)K), svh((size_t)N), suh1;
    for (auto& h : suh) h = exl3_half_from_double(d(rng));
    for (auto& h : svh) h = exl3_half_from_double(d(rng));
    if (stacked) {
        suh1.resize((size_t)K);
        for (auto& h : suh1) h = exl3_half_from_double(d(rng));
    }
    std::vector<float> f32;
    const std::vector<uint16_t> want = host_oracle(codes, rb, suh, svh, suh1, N, K, bits, cb, &f32);
    std::vector<uint16_t> got((size_t)(N * K));
    dequant_dev(codes.data(), rb, suh.data(), svh.data(), suh1.empty() ? nullptr : suh1.data(),
                got.data(), N, K, bits, cb);
    char name[96];
    std::snprintf(name, sizeof name, "synth K=%d %s %lldx%lld%s", bits, exl3_codebook_name(cb),
                  (long long)N, (long long)K, stacked ? " stacked" : "");
    compare(name, got, want, f32, N, K);
}

}  /* namespace */

int main(int argc, char** argv) {
    if (argc != 2) {
        std::printf("usage: %s VECTOR_DIR\n", argv[0]);
        return 2;
    }
    int devs = 0;
    if (hipGetDeviceCount(&devs) != hipSuccess || devs < 1) {
        std::printf("SKIP: no HIP device visible\n");
        return 77;
    }
    real_vectors(argv[1]);
    unsigned seed = 11;
    for (int bits = 2; bits <= 8; ++bits)
        for (int cb = EXL3_CB_3INST; cb <= EXL3_CB_MUL1; ++cb)
            synthetic_case(128, 128, bits, cb, false, seed++);
    synthetic_case(256, 128, 4, EXL3_CB_MUL1, true, seed++);
    synthetic_case(256, 256, 5, EXL3_CB_MCG, true, seed++);
    if (failures) {
        std::printf("exl3dense_gpu: FAIL (%d)\n", failures);
        return 1;
    }
    std::printf("exl3dense_gpu: PASS\n");
    return 0;
}
