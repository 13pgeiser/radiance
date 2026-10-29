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
 * The weight is three single-plane operands (codes, suh, svh), each read where the container stores
 * it -- no joined header.
 *
 * GPU-only, no model run. Run under flock /tmp/gpu0.lock with HIP_VISIBLE_DEVICES=0.
 */
#include <hip/hip_runtime.h>

#include "exl3dense_device.hip.h"
#include "exl3dense_linear.h"
#include "exl3dense_rec.h"
#include "rad_plugin.h"

extern "C" int exl3dense_wmma_launch(const RadArgs* a, RadStream stream);
extern "C" int64_t exl3dense_wmma_scratch(const RadArgs* a);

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
    /* The band's upper bound, as the issue path hands it (`M` is a capacity): 0 means "this
     * step's row count". */
    int64_t cap = 0;
    int bits = 4, codebook = EXL3_CB_MUL1;
    uint32_t a_dtype = RAD_F16;          /* the activation's dtype, as the graph hands it */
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
 * band for M <= 16, the prefill band above it; -1 is that rule, 0 forces the decode row and 1 the
 * prefill row. */
int launch(const Case& c, std::vector<uint16_t>& y, int band = -1) {
    void *d_a = nullptr, *d_codes = nullptr, *d_suh = nullptr, *d_svh = nullptr, *d_y = nullptr;
    const size_t codes_bytes = (size_t)(c.N * ((c.K * c.bits) / 8));
    hip_ok(hipMalloc(&d_a, (size_t)(c.M * c.K * 2)), "hipMalloc a");
    hip_ok(hipMalloc(&d_codes, codes_bytes), "hipMalloc codes");
    hip_ok(hipMalloc(&d_suh, (size_t)(c.K * 2)), "hipMalloc suh");
    hip_ok(hipMalloc(&d_svh, (size_t)(c.N * 2)), "hipMalloc svh");
    hip_ok(hipMalloc(&d_y, (size_t)(c.M * c.N * 2)), "hipMalloc y");
    hip_ok(hipMemcpy(d_a, c.a.data(), (size_t)(c.M * c.K * 2), hipMemcpyHostToDevice), "copy a");
    std::vector<uint32_t> rec((size_t)(codes_bytes / 4));   /* the loader's relayout: canonical -> record */
    exl3dense_to_record(c.codes.data(), (c.K * c.bits) / 8, c.N, c.K, c.bits, rec.data());
    hip_ok(hipMemcpy(d_codes, rec.data(), codes_bytes, hipMemcpyHostToDevice), "copy codes");
    hip_ok(hipMemcpy(d_suh, c.suh.data(), (size_t)(c.K * 2), hipMemcpyHostToDevice), "copy suh");
    hip_ok(hipMemcpy(d_svh, c.svh.data(), (size_t)(c.N * 2), hipMemcpyHostToDevice), "copy svh");

    RadTensor t[EXL3DENSE_L_N_OPD];
    std::memset(t, 0, sizeof t);
    t[EXL3DENSE_L_A] = { d_a, c.a_dtype, 2, { c.M, c.K }, { c.K, 1 } };
    t[EXL3DENSE_L_CODES] = { d_codes, EXL3DENSE_DT_TRELLIS, 2, { c.N, c.K }, { c.K, 1 } };
    t[EXL3DENSE_L_SUH] = { d_suh, RAD_F16, 2, { 1, c.K }, { c.K, 1 } };
    t[EXL3DENSE_L_SVH] = { d_svh, RAD_F16, 2, { c.N, 1 }, { 1, 1 } };
    t[EXL3DENSE_L_Y] = { d_y, RAD_BF16, 2, { c.M, c.N }, { c.N, 1 } };
    RadParam p[5] = { { "M", RAD_P_INT, c.cap > 0 ? c.cap : c.M, 0, nullptr, 0 },
                      { "N", RAD_P_INT, c.N, 0, nullptr, 0 },
                      { "K", RAD_P_INT, c.K, 0, nullptr, 0 },
                      { "dtype", RAD_P_STR, 0, 0, "exl3k4", 0 },
                      { "codebook", RAD_P_STR, 0, 0, exl3_codebook_name(c.codebook), 0 } };
    char dts[8];
    std::snprintf(dts, sizeof dts, "exl3k%d", c.bits);
    p[3].sval = dts;
    RadArgs a{ t, EXL3DENSE_L_N_OPD, p, 5, nullptr, 0, nullptr, 0, 1 };
    void* d_scr = nullptr;   /* the WMMA row's scratch: the rotated activations */
    if (band == 2) {
        const int64_t sb = exl3dense_wmma_scratch(&a);
        hip_ok(hipMalloc(&d_scr, (size_t)sb), "hipMalloc scratch");
        a.scratch = d_scr;
        a.scratch_bytes = sb;
    }

    const bool prefill = band < 0 ? c.M > EXL3DENSE_LINEAR_DECODE_M : band >= 1;
    const int rc = band == 2 ? exl3dense_wmma_launch(&a, nullptr)
                 : prefill   ? exl3dense_linear_prefill_launch(&a, nullptr)
                             : exl3dense_linear_decode_launch(&a, nullptr);
    if (d_scr) {
        hip_ok(hipDeviceSynchronize(), "sync scratch");
        hip_ok(hipFree(d_scr), "free scratch");
    }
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

/* The same launch as launch(), with the activation handed as rank 3 [M, head_v, n_head_v] -- the
 * form a rank-3 buffer reaches the kernel in. */
int launch_rank3(const Case& c, int64_t head_v, int64_t n_head_v, std::vector<uint16_t>& y) {
    void *d_a = nullptr, *d_codes = nullptr, *d_suh = nullptr, *d_svh = nullptr, *d_y = nullptr;
    const size_t codes_bytes = (size_t)(c.N * ((c.K * c.bits) / 8));
    hip_ok(hipMalloc(&d_a, (size_t)(c.M * c.K * 2)), "r3 malloc a");
    hip_ok(hipMalloc(&d_codes, codes_bytes), "r3 malloc codes");
    hip_ok(hipMalloc(&d_suh, (size_t)(c.K * 2)), "r3 malloc suh");
    hip_ok(hipMalloc(&d_svh, (size_t)(c.N * 2)), "r3 malloc svh");
    hip_ok(hipMalloc(&d_y, (size_t)(c.M * c.N * 2)), "r3 malloc y");
    hip_ok(hipMemcpy(d_a, c.a.data(), (size_t)(c.M * c.K * 2), hipMemcpyHostToDevice), "r3 a");
    std::vector<uint32_t> rec((size_t)(codes_bytes / 4));
    exl3dense_to_record(c.codes.data(), (c.K * c.bits) / 8, c.N, c.K, c.bits, rec.data());
    hip_ok(hipMemcpy(d_codes, rec.data(), codes_bytes, hipMemcpyHostToDevice), "r3 codes");
    hip_ok(hipMemcpy(d_suh, c.suh.data(), (size_t)(c.K * 2), hipMemcpyHostToDevice), "r3 suh");
    hip_ok(hipMemcpy(d_svh, c.svh.data(), (size_t)(c.N * 2), hipMemcpyHostToDevice), "r3 svh");
    RadTensor t[EXL3DENSE_L_N_OPD];
    std::memset(t, 0, sizeof t);
    t[EXL3DENSE_L_A].data = d_a;
    t[EXL3DENSE_L_A].dtype = RAD_BF16;
    t[EXL3DENSE_L_A].rank = 3;
    t[EXL3DENSE_L_A].shape[0] = c.M;
    t[EXL3DENSE_L_A].shape[1] = head_v;
    t[EXL3DENSE_L_A].shape[2] = n_head_v;
    t[EXL3DENSE_L_A].stride[0] = head_v * n_head_v;
    t[EXL3DENSE_L_A].stride[1] = n_head_v;
    t[EXL3DENSE_L_A].stride[2] = 1;
    t[EXL3DENSE_L_CODES] = { d_codes, EXL3DENSE_DT_TRELLIS, 2, { c.N, c.K }, { c.K, 1 } };
    t[EXL3DENSE_L_SUH] = { d_suh, RAD_F16, 2, { 1, c.K }, { c.K, 1 } };
    t[EXL3DENSE_L_SVH] = { d_svh, RAD_F16, 2, { c.N, 1 }, { 1, 1 } };
    t[EXL3DENSE_L_Y] = { d_y, RAD_BF16, 2, { c.M, c.N }, { c.N, 1 } };
    char dts[8];
    std::snprintf(dts, sizeof dts, "exl3k%d", c.bits);
    RadParam p[5] = { { "M", RAD_P_INT, 2048, 0, nullptr, 0 },
                      { "N", RAD_P_INT, c.N, 0, nullptr, 0 },
                      { "K", RAD_P_INT, c.K, 0, nullptr, 0 },
                      { "dtype", RAD_P_STR, 0, 0, dts, 0 },
                      { "codebook", RAD_P_STR, 0, 0, exl3_codebook_name(c.codebook), 0 } };
    RadArgs a{ t, EXL3DENSE_L_N_OPD, p, 5, nullptr, 0, nullptr, 0, 1 };
    int rc = exl3dense_linear_prefill_launch(&a, nullptr);
    if (rc == RAD_OK) {
        hip_ok(hipDeviceSynchronize(), "r3 sync");
        hip_ok(hipMemcpy(y.data(), d_y, (size_t)(c.M * c.N * 2), hipMemcpyDeviceToHost), "r3 y");
    }
    hip_ok(hipFree(d_a), "r3 free a");
    hip_ok(hipFree(d_codes), "r3 free codes");
    hip_ok(hipFree(d_suh), "r3 free suh");
    hip_ok(hipFree(d_svh), "r3 free svh");
    hip_ok(hipFree(d_y), "r3 free y");
    return rc;
}

std::vector<uint16_t> host_ref(const Case& c) {
    std::vector<uint16_t> y((size_t)(c.M * c.N), 0xDEADu);
    Exl3LinearCall k{};
    k.a = c.a.data();
    k.a_dtype = c.a_dtype;
    k.a_pitch = c.K;
    k.codes = c.codes.data();
    k.codes_row_bytes = (c.K * c.bits) / 8;
    k.suh = c.suh.data();
    k.svh = c.svh.data();
    k.y = y.data();
    k.y_pitch = c.N;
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


/* The WMMA row against the host reference. The order of the f32 sums differs (a matrix core reduces 16
 * k-terms at once), so the bits may differ in the last place of a sum and a bf16 may round the other
 * way: the bound is a relative L2 over the bf16 outputs, with the count of differing elements shown. */
double rel_l2_bf16(const std::vector<uint16_t>& got, const std::vector<uint16_t>& want) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < want.size(); ++i) {
        const uint32_t ga = (uint32_t)got[i] << 16, wa = (uint32_t)want[i] << 16;
        float a, b;
        std::memcpy(&a, &ga, 4);
        std::memcpy(&b, &wa, 4);
        num += (double(a) - double(b)) * (double(a) - double(b));
        den += double(b) * double(b);
    }
    return den > 0.0 ? std::sqrt(num / den) : 0.0;
}

void run_wmma_case(const char* name, int64_t N, int64_t K, int64_t M, int bits, unsigned seed) {
    const Case c = make_case(N, K, M, bits, EXL3_CB_MUL1, seed);
    std::vector<uint16_t> got((size_t)(M * N), 0xDEADu);
    const int rc = launch(c, got, 2);
    if (rc != RAD_OK) {
        std::printf("FAIL: %-34s wmma launch refused (%d)\n", name, rc);
        ++failures;
        return;
    }
    const std::vector<uint16_t> want = host_ref(c);
    int64_t mism = 0;
    for (size_t i = 0; i < want.size(); ++i) mism += got[i] != want[i];
    const double rel = rel_l2_bf16(got, want);
    const bool ok = rel < 5e-4;
    std::printf("%-34s %s wmma_vs_host rel_l2=%.3e differing=%lld of %zu\n", name, ok ? "ok  " : "FAIL",
                rel, (long long)mism, want.size());
    if (!ok) ++failures;
}

void run_case(const char* name, int64_t N, int64_t K, int64_t M, int bits, int codebook,
              unsigned seed) {
    const Case c = make_case(N, K, M, bits, codebook, seed);
    std::vector<uint16_t> got((size_t)(M * N), 0xDEADu);
    const int rc = launch(c, got);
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
    const int r1 = launch(c, dec, 0), r2 = launch(c, pre, 1);
    check(r1 == RAD_OK && r2 == RAD_OK, "both bands launched at M=16");
    int64_t mism = 0;
    for (size_t i = 0; i < dec.size(); ++i) mism += dec[i] != pre[i];
    std::printf("%-34s %s mism=%lld\n", "bands agree at M=16", mism == 0 ? "ok  " : "FAIL",
                (long long)mism);
    if (mism) ++failures;
}

/* The device store's rounding: `exl3dense_kernel::f32_to_bf16` against `rad_f32_to_bf16`, on the
 * values where a conversion can go wrong -- exact bf16 ties (both parities), subnormals, the
 * overflow edge, NaN and a spread of random f32. Written as the integer RNE rule rather than a
 * hardware convert for the reason `f32_to_f16` is: amdclang fuses a multiply feeding a convert into
 * one `v_fma_mix`-class instruction, which rounds the exact product once where the contract rounds
 * the f32 product and then the bf16 value (one element in 8448 differed by 1 ulp before). */
__global__ void bf16_store_kernel(const float* in, unsigned short* out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = exl3dense_kernel::f32_to_bf16(in[i]);
}

void run_bf16_store_case() {
    std::vector<float> v;
    /* bf16 ties: the f32 halfway between two bf16 values, both parities. */
    for (uint32_t bits = 0x3F000000u; bits < 0x40000000u; bits += 0x00000200u) {
        const uint32_t b = bits & 0xFFFF0000u;
        for (uint32_t tie : { b + 0x00008000u, b + 0x00018000u, b + 0x00028000u }) {
            float f;
            std::memcpy(&f, &tie, 4);
            v.push_back(f);
            v.push_back(-f);
        }
    }
    /* subnormals, the smallest normal, the overflow edge, inf and NaN. */
    for (uint32_t u : { 0x00000001u, 0x00004000u, 0x007F0000u, 0x00800000u, 0x33800000u,
                        0x7F7F0000u, 0x7F7FFFFFu, 0x7F800000u, 0xFF800000u, 0x7FC00000u,
                        0xFFC00000u, 0x80000000u }) {
        float f;
        std::memcpy(&f, &u, 4);
        v.push_back(f);
    }
    std::mt19937 rng(2026);
    std::uniform_real_distribution<float> big(-1e6f, 1e6f), tiny(-1e-6f, 1e-6f);
    for (int i = 0; i < 100000; ++i) v.push_back(i & 1 ? big(rng) : tiny(rng));

    std::vector<unsigned short> got(v.size(), 0);
    float* d_in = nullptr;
    unsigned short* d_out = nullptr;
    hip_ok(hipMalloc(&d_in, v.size() * 4), "bf16 malloc in");
    hip_ok(hipMalloc(&d_out, v.size() * 2), "bf16 malloc out");
    hip_ok(hipMemcpy(d_in, v.data(), v.size() * 4, hipMemcpyHostToDevice), "bf16 copy in");
    bf16_store_kernel<<<(unsigned)((v.size() + 255) / 256), 256>>>(d_in, d_out, (int)v.size());
    hip_ok(hipGetLastError(), "bf16 launch");
    hip_ok(hipDeviceSynchronize(), "bf16 sync");
    hip_ok(hipMemcpy(got.data(), d_out, v.size() * 2, hipMemcpyDeviceToHost), "bf16 copy out");
    hip_ok(hipFree(d_in), "bf16 free in");
    hip_ok(hipFree(d_out), "bf16 free out");
    int64_t mism = 0;
    double worst = 0.0;
    for (size_t i = 0; i < v.size(); ++i) {
        const uint16_t want = rad_f32_to_bf16(v[i]);
        if (got[i] != want) {
            ++mism;
            const double d = std::fabs((double)rad_bf16_to_f32(got[i]) -
                                       (double)rad_bf16_to_f32(want));
            if (d > worst) worst = d;
        }
    }
    const bool ok = mism == 0;
    std::printf("%-34s %s %zu values (ties, subnormals, inf/nan, random) mism=%lld\n",
                "bf16 store RNE vs rad_f32_to_bf16", ok ? "ok  " : "FAIL", v.size(),
                (long long)mism);
    if (!ok) {
        std::printf("     worst |delta| = %g\n", worst);
        ++failures;
    }
}

/* The engine's geometry: the bound (band M<=16 or a prefill bound) in the params, the step's rows
 * in the operands. Both bands must read the rows off the operands, not off `M`. */
void run_capacity_case() {
    Case c = make_case(10240, 5120, 4, 5, EXL3_CB_MUL1, 5150);
    c.cap = 16;
    std::vector<uint16_t> got((size_t)(c.M * c.N), 0xDEADu);
    const int rc = launch(c, got, 0);
    check(rc == RAD_OK, "capacity: the decode row serves band M<=16 at 4 rows");
    const std::vector<uint16_t> want = host_ref(c);
    int64_t mism = 0;
    for (size_t i = 0; i < want.size(); ++i) mism += got[i] != want[i];
    std::printf("%-34s %s device_vs_host mism=%lld (band M<=16, 4 rows)\n",
                "capacity N=10240 K=5120 u5", mism == 0 ? "ok  " : "FAIL", (long long)mism);
    if (mism) ++failures;

    /* The prefill row with a prefill bound: it must loop over the operands' 4 rows, not 2048. */
    std::vector<uint16_t> pre((size_t)(c.M * c.N), 0xDEADu);
    c.cap = 2048;
    const int rp = launch(c, pre, 1);
    check(rp == RAD_OK, "capacity: the prefill row serves a prefill bound at 4 rows");
    int64_t pm = 0;
    for (size_t i = 0; i < want.size(); ++i) pm += pre[i] != want[i];
    std::printf("%-34s %s device_vs_host mism=%lld (band M<=2048, 4 rows)\n",
                "capacity, prefill row", pm == 0 ? "ok  " : "FAIL", (long long)pm);
    if (pm) ++failures;
}

/* The real instance: `linear_attn.out_proj` (N=5120, K=6144, u5 mul1) reading the GDN output `w.o`
 * as RANK 3 [T, head_v, n_head_v] -- the stock GDN form, the same bytes as [T, K]. 152 rows is the
 * M the real step refused, so this is that step, on the card. */
void run_rank3_case() {
    const int64_t N = 5120, K = 6144, head_v = 128, n_head_v = 48, T = 152;
    Case c = make_case(N, K, T, 5, EXL3_CB_MUL1, 9091);
    for (auto& h : c.a) h = rad_f32_to_bf16(rad_f16_to_f32(h));   /* bf16, the graph's dtype */
    c.a_dtype = RAD_BF16;
    std::vector<uint16_t> y((size_t)(T * N), 0xDEADu);
    const int rc = launch_rank3(c, head_v, n_head_v, y);
    if (rc != RAD_OK) {
        std::printf("FAIL: %-34s launch refused (%d)\n", "rank-3 activation (w.o), 152 rows", rc);
        ++failures;
        return;
    }
    const std::vector<uint16_t> want = host_ref(c);
    int64_t mism = 0;
    for (size_t i = 0; i < want.size(); ++i) mism += y[i] != want[i];
    const bool ok = mism == 0;
    std::printf("%-34s %s device_vs_host mism=%lld (a [%lld,%lld,%lld], N=%lld K=%lld)\n",
                "rank-3 activation (w.o)", ok ? "ok  " : "FAIL", (long long)mism, (long long)T,
                (long long)head_v, (long long)n_head_v, (long long)N, (long long)K);
    if (!ok) ++failures;
}

void run_negative_cases() {
    const Case c = make_case(128, 128, 4, 4, EXL3_CB_MUL1, 91);
    std::vector<uint16_t> y((size_t)(c.M * c.N));
    void *d_a = nullptr, *d_codes = nullptr, *d_suh = nullptr, *d_svh = nullptr, *d_y = nullptr;
    const size_t codes_bytes = (size_t)(c.N * ((c.K * c.bits) / 8));
    hip_ok(hipMalloc(&d_a, (size_t)(c.M * c.K * 2)), "neg malloc a");
    hip_ok(hipMalloc(&d_codes, codes_bytes), "neg malloc codes");
    hip_ok(hipMalloc(&d_suh, (size_t)(c.K * 2)), "neg malloc suh");
    hip_ok(hipMalloc(&d_svh, (size_t)(c.N * 2)), "neg malloc svh");
    hip_ok(hipMalloc(&d_y, (size_t)(c.M * c.N * 2)), "neg malloc y");
    hip_ok(hipMemcpy(d_a, c.a.data(), (size_t)(c.M * c.K * 2), hipMemcpyHostToDevice), "neg a");
    hip_ok(hipMemcpy(d_codes, c.codes.data(), codes_bytes, hipMemcpyHostToDevice), "neg codes");
    hip_ok(hipMemcpy(d_suh, c.suh.data(), (size_t)(c.K * 2), hipMemcpyHostToDevice), "neg suh");
    hip_ok(hipMemcpy(d_svh, c.svh.data(), (size_t)(c.N * 2), hipMemcpyHostToDevice), "neg svh");

    RadTensor t[EXL3DENSE_L_N_OPD];
    std::memset(t, 0, sizeof t);
    t[EXL3DENSE_L_A] = { d_a, c.a_dtype, 2, { c.M, c.K }, { c.K, 1 } };
    t[EXL3DENSE_L_CODES] = { d_codes, EXL3DENSE_DT_TRELLIS, 2, { c.N, c.K }, { c.K, 1 } };
    t[EXL3DENSE_L_SUH] = { d_suh, RAD_F16, 2, { 1, c.K }, { c.K, 1 } };
    t[EXL3DENSE_L_SVH] = { d_svh, RAD_F16, 2, { c.N, 1 }, { 1, 1 } };
    t[EXL3DENSE_L_Y] = { d_y, RAD_BF16, 2, { c.M, c.N }, { c.N, 1 } };
    RadParam p[5] = { { "M", RAD_P_INT, c.cap > 0 ? c.cap : c.M, 0, nullptr, 0 },
                      { "N", RAD_P_INT, c.N, 0, nullptr, 0 },
                      { "K", RAD_P_INT, c.K, 0, nullptr, 0 },
                      { "dtype", RAD_P_STR, 0, 0, "exl3k4", 0 },
                      { "codebook", RAD_P_STR, 0, 0, "mul1", 0 } };
    RadArgs a{ t, EXL3DENSE_L_N_OPD, p, 5, nullptr, 0, nullptr, 0, 1 };
    check(exl3dense_linear_decode_launch(&a, nullptr) == RAD_OK, "negative baseline launches");

    /* The band a row serves is decided by the ROWS, not by the bound: 17 rows at a bound of 17 is
     * above the decode row's M <= 16. */
    {
        Case c17 = make_case(128, 128, 17, 4, EXL3_CB_MUL1, 92);
        c17.cap = 17;
        std::vector<uint16_t> y17((size_t)(c17.M * c17.N));
        check(launch(c17, y17, 0) == RAD_OK, "decode band serves a 17-row step (M is a capacity)");
    }

    RadTensor bad = t[EXL3DENSE_L_Y];
    bad.dtype = RAD_F16;
    RadTensor t2[EXL3DENSE_L_N_OPD];
    std::memcpy(t2, t, sizeof t);
    t2[EXL3DENSE_L_Y] = bad;
    a.t = t2;
    check(exl3dense_linear_decode_launch(&a, nullptr) == RAD_E_DTYPE, "f16 y refused");
    a.t = t;

    std::memcpy(t2, t, sizeof t);
    t2[EXL3DENSE_L_CODES].data = nullptr;
    a.t = t2;
    check(exl3dense_linear_decode_launch(&a, nullptr) == RAD_E_INVAL, "null codes refused");
    a.t = t;

    std::memcpy(t2, t, sizeof t);
    t2[EXL3DENSE_L_SUH].data = nullptr;
    a.t = t2;
    check(exl3dense_linear_decode_launch(&a, nullptr) == RAD_E_INVAL, "null suh refused");
    a.t = t;

    std::memcpy(t2, t, sizeof t);
    t2[EXL3DENSE_L_CODES].dtype = RAD_U5;
    a.t = t2;
    check(exl3dense_linear_decode_launch(&a, nullptr) == RAD_E_DTYPE, "codes dtype refused");
    a.t = t;

    std::memcpy(t2, t, sizeof t);
    t2[EXL3DENSE_L_CODES].shape[0] = c.N * 2;
    a.t = t2;
    check(exl3dense_linear_decode_launch(&a, nullptr) == RAD_E_SHAPE, "codes N mismatch refused");
    a.t = t;

    std::memcpy(t2, t, sizeof t);
    t2[EXL3DENSE_L_SVH].shape[0] = c.N * 2;
    a.t = t2;
    check(exl3dense_linear_decode_launch(&a, nullptr) == RAD_E_SHAPE, "svh N mismatch refused");
    a.t = t;

    std::memcpy(t2, t, sizeof t);
    t2[EXL3DENSE_L_A].stride[0] = 64;      /* a row of the view narrower than K */
    a.t = t2;
    check(exl3dense_linear_decode_launch(&a, nullptr) == RAD_E_SHAPE, "short activation refused");
    a.t = t;

    RadParam m3[5] = { { "M", RAD_P_INT, 3, 0, nullptr, 0 }, p[1], p[2], p[3], p[4] };
    a.p = m3;
    check(exl3dense_linear_decode_launch(&a, nullptr) == RAD_OK,
          "a step with more rows than the band's capacity is served");
    a.p = p;

    RadParam n129[5] = { p[0], { "N", RAD_P_INT, 129, 0, nullptr, 0 }, p[2], p[3], p[4] };
    a.p = n129;
    check(exl3dense_linear_decode_launch(&a, nullptr) == RAD_E_SHAPE, "N%128 refused");
    a.p = p;

    /* A wider output view (the architecture's column view): the kernel writes at y[m*pitch + n],
     * so a row is filled up to N and the gap past it is left alone. */
    a.t = t;
    const int64_t pitch = c.N + 64;
    std::vector<uint16_t> wide((size_t)(c.M * pitch), 0x1234u), back((size_t)(c.M * pitch), 0);
    void* d_wide = nullptr;
    hip_ok(hipMalloc(&d_wide, wide.size() * 2), "neg malloc wide y");
    hip_ok(hipMemcpy(d_wide, wide.data(), wide.size() * 2, hipMemcpyHostToDevice), "neg wide y");
    RadTensor ty[EXL3DENSE_L_N_OPD];
    std::memcpy(ty, t, sizeof t);
    ty[EXL3DENSE_L_Y].data = d_wide;
    ty[EXL3DENSE_L_Y].stride[0] = pitch;
    a.t = ty;
    check(exl3dense_linear_decode_launch(&a, nullptr) == RAD_OK, "wide y launches");
    hip_ok(hipDeviceSynchronize(), "neg wide sync");
    hip_ok(hipMemcpy(back.data(), d_wide, wide.size() * 2, hipMemcpyDeviceToHost), "neg wide copy");
    check(back[0] != 0x1234u && back[(size_t)pitch] != 0x1234u &&
              back[(size_t)c.N + 8] == 0x1234u && back[(size_t)(pitch - 1)] == 0x1234u,
          "wide y: each row is written up to N and the gap past it is left alone");
    a.t = t;
    hip_ok(hipFree(d_wide), "neg free wide y");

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
    c.M = M; c.N = N; c.K = K; c.bits = bits;
    c.a_dtype = a_bf16 ? RAD_BF16 : RAD_F16;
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
    const int rc = launch(c, y);
    if (rc != RAD_OK) {
        std::printf("FAIL: %s: launch refused (%d)\n", dir.c_str(), rc);
        return 1;
    }
    write_file(dir + "/y.bin", y.data(), (size_t)(M * N * 2));
    std::printf("ran %s: M=%lld N=%lld K=%lld k%d %s -> y.bin (bf16)\n", dir.c_str(), M, N, K,
                bits, cbn);
    return 0;
}

}  /* namespace */


/* --bench: the prefill band's two rows on the model's real shapes, one weight resident, events around
 * the launches. */
int run_bench() {
    struct Shape { const char* name; int64_t N, K, M; int bits; };
    const Shape shapes[] = {
        { "gate/up  N=17408 K=5120  M=512 k5", 17408, 5120, 512, 5 },
        { "down     N=5120  K=17408 M=512 k5", 5120, 17408, 512, 5 },
        { "qkv      N=10240 K=5120  M=512 k5", 10240, 5120, 512, 5 },
    };
    for (const Shape& sh : shapes) {
        Case c = make_case(sh.N, sh.K, sh.M, sh.bits, EXL3_CB_MUL1, 777);
        void *d_a, *d_codes, *d_suh, *d_svh, *d_y, *d_scr;
        const size_t codes_bytes = (size_t)(c.N * ((c.K * c.bits) / 8));
        hip_ok(hipMalloc(&d_a, (size_t)(c.M * c.K * 2)), "bench a");
        hip_ok(hipMalloc(&d_codes, codes_bytes), "bench codes");
        hip_ok(hipMalloc(&d_suh, (size_t)(c.K * 2)), "bench suh");
        hip_ok(hipMalloc(&d_svh, (size_t)(c.N * 2)), "bench svh");
        hip_ok(hipMalloc(&d_y, (size_t)(c.M * c.N * 2)), "bench y");
        hip_ok(hipMalloc(&d_scr, (size_t)(c.M * c.K * 2)), "bench scr");
        std::vector<uint32_t> rec((size_t)(codes_bytes / 4));
        exl3dense_to_record(c.codes.data(), (c.K * c.bits) / 8, c.N, c.K, c.bits, rec.data());
        hip_ok(hipMemcpy(d_a, c.a.data(), (size_t)(c.M * c.K * 2), hipMemcpyHostToDevice), "a");
        hip_ok(hipMemcpy(d_codes, rec.data(), codes_bytes, hipMemcpyHostToDevice), "codes");
        hip_ok(hipMemcpy(d_suh, c.suh.data(), (size_t)(c.K * 2), hipMemcpyHostToDevice), "suh");
        hip_ok(hipMemcpy(d_svh, c.svh.data(), (size_t)(c.N * 2), hipMemcpyHostToDevice), "svh");
        RadTensor t[EXL3DENSE_L_N_OPD];
        std::memset(t, 0, sizeof t);
        t[EXL3DENSE_L_A] = { d_a, c.a_dtype, 2, { c.M, c.K }, { c.K, 1 } };
        t[EXL3DENSE_L_CODES] = { d_codes, EXL3DENSE_DT_TRELLIS, 2, { c.N, c.K }, { c.K, 1 } };
        t[EXL3DENSE_L_SUH] = { d_suh, RAD_F16, 2, { 1, c.K }, { c.K, 1 } };
        t[EXL3DENSE_L_SVH] = { d_svh, RAD_F16, 2, { c.N, 1 }, { 1, 1 } };
        t[EXL3DENSE_L_Y] = { d_y, RAD_BF16, 2, { c.M, c.N }, { c.N, 1 } };
        char dts[8];
        std::snprintf(dts, sizeof dts, "exl3k%d", c.bits);
        RadParam p[5] = { { "M", RAD_P_INT, c.M, 0, nullptr, 0 }, { "N", RAD_P_INT, c.N, 0, nullptr, 0 },
                          { "K", RAD_P_INT, c.K, 0, nullptr, 0 }, { "dtype", RAD_P_STR, 0, 0, dts, 0 },
                          { "codebook", RAD_P_STR, 0, 0, "mul1", 0 } };
        RadArgs a{ t, EXL3DENSE_L_N_OPD, p, 5, nullptr, 0, nullptr, 0, 1 };
        a.scratch = d_scr;
        a.scratch_bytes = (int64_t)(c.M * c.K * 2);
        hipEvent_t e0, e1;
        hip_ok(hipEventCreate(&e0), "ev");
        hip_ok(hipEventCreate(&e1), "ev");
        for (int variant = 0; variant < 2; ++variant) {
            const int reps = variant == 0 ? 2 : 20;
            auto go = [&]() { return variant == 0 ? exl3dense_linear_prefill_launch(&a, nullptr)
                                                  : exl3dense_wmma_launch(&a, nullptr); };
            hip_ok(hipDeviceSynchronize(), "pre");
            if (go() != RAD_OK) { std::printf("bench launch refused\n"); return 1; }
            hip_ok(hipDeviceSynchronize(), "warm");
            hip_ok(hipEventRecord(e0), "rec");
            for (int i = 0; i < reps; ++i) go();
            hip_ok(hipEventRecord(e1), "rec");
            hip_ok(hipEventSynchronize(e1), "sync");
            float ms = 0;
            hip_ok(hipEventElapsedTime(&ms, e0, e1), "elapsed");
            ms /= (float)reps;
            std::printf("%-38s %-5s %9.3f ms  %7.2f TFLOP/s\n", sh.name, variant ? "WMMA" : "VALU", ms,
                        2.0 * c.M * c.N * c.K / (ms * 1e-3) / 1e12);
        }
        hip_ok(hipFree(d_a), "f"); hip_ok(hipFree(d_codes), "f"); hip_ok(hipFree(d_suh), "f");
        hip_ok(hipFree(d_svh), "f"); hip_ok(hipFree(d_y), "f"); hip_ok(hipFree(d_scr), "f");
    }
    return 0;
}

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

    if (argc == 2 && std::strcmp(argv[1], "--head16") == 0) {
        /* the lm_head at a decode-sized step: N=248320 K=5120, 6 bit, 16 rows */
        const Case c = make_case(248320, 5120, 16, 6, EXL3_CB_MUL1, 4711);
        std::vector<uint16_t> y((size_t)(16 * 248320), 0xDEADu);
        const int rc = launch(c, y);
        std::printf("head N=248320 K=5120 k6 M=16: rc=%d\n", rc);
        return rc == RAD_OK ? 0 : 1;
    }
    if (argc == 2 && std::strcmp(argv[1], "--bench") == 0) return run_bench();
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
            const int rc = launch(c, got);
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
    for (int bits = 2; bits <= 7; ++bits)
        for (int cb = EXL3_CB_3INST; cb <= EXL3_CB_MUL1; ++cb) {
            char name[64];
            std::snprintf(name, sizeof name, "synth k%d %s M=16", bits, exl3_codebook_name(cb));
            run_case(name, 128, 128, 16, bits, cb, seed++);
            std::snprintf(name, sizeof name, "synth k%d %s M=33", bits, exl3_codebook_name(cb));
            run_case(name, 256, 128, 33, bits, cb, seed++);
        }
    run_case("synth k4 mul1 512x512 M=1024", 512, 512, 1024, 4, EXL3_CB_MUL1, seed++);
    run_case("synth k5 mcg 384x256 M=17", 384, 256, 17, 5, EXL3_CB_MCG, seed++);
    for (int bits = 2; bits <= 7; ++bits) {
        char name[64];
        std::snprintf(name, sizeof name, "wmma k%d mul1 M=17", bits);
        run_wmma_case(name, 256, 384, 17, bits, seed++);
        std::snprintf(name, sizeof name, "wmma k%d mul1 M=65", bits);
        run_wmma_case(name, 512, 512, 65, bits, seed++);
    }
    run_wmma_case("wmma k4 mul1 M=1024", 512, 512, 1024, 4, seed++);
    run_wmma_case("wmma k5 mul1 N=10240 K=5120 M=33", 10240, 5120, 33, 5, seed++);
    run_bf16_store_case();
    run_band_boundary();
    run_capacity_case();
    run_rank3_case();
    run_negative_cases();

    if (failures) {
        std::printf("exl3dense_linear_gpu: FAIL (%d)\n", failures);
        return 1;
    }
    std::printf("exl3dense_linear_gpu: PASS\n");
    return 0;
}
