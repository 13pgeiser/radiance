// r4d_nvfp4a16_device_test.cpp -- the NVFP4 (W4A16) row on the actual card.
//
// Builds ModelOpt NVFP4 planes (random e2m1 codes, a known set of e4m3 scales, a non-unit f32
// global), runs the gemm_nvfp4a16 row at M = 1, 8, 32, 64 on the model's in_proj and out_proj
// shapes, and holds the result to a double dequant reference at the bf16 output rounding. The
// prefill path (M > 64) is the dequant into the op's scratch plus the bf16 gemm_nt, so it is
// checked on a small shape as well. Ordinary host CTest skips this; the explicit card entry is
// the hardware gate. No model weights required.
#include "rad_test.h"
#include "rad_abi.h"
#include "rad_device.h"
#include "rad_plugin.h"
#include <dlfcn.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <vector>
#define REQUIRE_OK(expr) REQUIRE_EQ((expr), RAD_OK)

namespace {

struct Library {
    void* h;
    explicit Library(const char* name) {
        const char* home = std::getenv("RADIANCE_HOME");
        h = dlopen((std::string(home ? home : "") + "/kernels/" + name + ".so").c_str(),
                   RTLD_NOW | RTLD_LOCAL);
        if (!h) throw std::runtime_error(dlerror());
    }
    ~Library() { dlclose(h); }
    const RadKernelInfo* row(const char* name) {
        auto count = (int (*)())dlsym(h, "rad_kernel_count");
        auto at = (const RadKernelInfo* (*)(int))dlsym(h, "rad_kernel_at");
        for (int i = 0; i < count(); ++i)
            if (!std::strcmp(at(i)->name, name)) return at(i);
        throw std::runtime_error(std::string("missing row ") + name);
    }
};

/* e2m1 and e4m3 as exact doubles: the reference's dequant. 0x7f/0xff (NaN) decode to 0, the
 * release never stores them. */
double e2m1d(unsigned c) {
    static const double m[8] = { 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0 };
    const double v = m[c & 7];
    return (c & 8) ? -v : v;
}
double e4m3d(unsigned b) {
    if (b == 0x7f || b == 0xff) return 0.0;
    const int s = (b >> 7) & 1, e = (b >> 3) & 0xf, mm = b & 7;
    const double v = (e == 0) ? (double)mm / 512.0 : ldexp(1.0 + (double)mm / 8.0, e - 7);
    return s ? -v : v;
}

/* A plane with 128-byte canaries either side, so an out-of-bounds write is caught. */
struct Plane {
    std::vector<uint8_t> bytes;
    RadTensor t{};
    Plane(int dtype, long long rows, long long cols, int esize)
        : bytes(256 + (size_t)rows * (cols ? cols : 1) * (size_t)esize, 0x5a) {
        t.data = bytes.data() + 128;
        t.dtype = dtype;
        t.rank = cols ? 2 : 1;
        t.shape[0] = rows;
        t.stride[0] = cols ? cols : 1;
        if (cols) {
            t.shape[1] = cols;
            t.stride[1] = 1;
        }
    }
};

RadParam pi(const char* k, long long v) {
    RadParam p{};
    p.key = k;
    p.kind = RAD_P_INT;
    p.ival = v;
    return p;
}
RadParam ps(const char* k, const char* v) {
    RadParam p{};
    p.key = k;
    p.kind = RAD_P_STR;
    p.sval = v;
    return p;
}

bool device() {
    RadDeviceProps p{};
    return rad_dev_props(0, &p) == RAD_OK && !p.is_host_backend && rad_dev_set(0) == RAD_OK;
}

/* The scale bytes the reference and the kernel both decode: a spread over the e4m3 range, all
 * finite, one negative. */
const unsigned kScaleSet[] = { 0x01, 0x02, 0x08, 0x20, 0x38, 0x40, 0x48, 0x54, 0xb8 };

/* Runs the row on one shape and holds the output to the double dequant reference. The operand
 * order is gemm_nt_q's: a, a_scale, b, b_scale, y, a_sum, b_ref. */
void run(const RadKernelInfo* kg, int N, int K, int M, const RadStream s) {
    const float global = 0.25f;   /* non-unit; a power of two, so the scale fold is exact */
    std::mt19937 gen(0x5eedu + (unsigned)N * 31u + (unsigned)M);
    std::uniform_int_distribution<int> byte(0, 255);

    Plane codes(RAD_U8, N, K / 2, 1);
    Plane scale(RAD_U8, N, K / 16, 1);
    Plane glob(RAD_F32, 1, 0, 4);
    Plane x(RAD_BF16, M, K, 2);
    Plane y(RAD_BF16, M, N, 2);
    std::uniform_real_distribution<float> unit(-1.f, 1.f);
    for (auto& b : codes.bytes) b = (uint8_t)byte(gen);
    for (auto& b : scale.bytes) b = kScaleSet[byte(gen) % 9];
    std::memcpy(glob.t.data, &global, 4);
    auto* xf = (uint16_t*)x.t.data;
    for (int i = 0; i < M * K; ++i) xf[i] = rad_f32_to_bf16(unit(gen));

    /* The double reference: w[n,k] = e2m1 * (e4m3 * global) exactly, the dot in double.
     * l1[m*N+n] = sum over k of |w x|, which bounds the kernel's f32 accumulation error:
     * a sequential f32 sum misses the exact sum by at most K * eps32 * l1. */
    std::vector<uint16_t> ref((size_t)M * N);
    std::vector<double> l1((size_t)M * N, 0.0);
    {
        const auto* cb = (const uint8_t*)codes.t.data;
        const auto* sb = (const uint8_t*)scale.t.data;
        std::vector<double> acc(M, 0.0);
        for (int n = 0; n < N; ++n) {
            std::fill(acc.begin(), acc.end(), 0.0);
            for (int k = 0; k < K; ++k) {
                const unsigned c = cb[(size_t)n * (K / 2) + (k >> 1)];
                const double w = e2m1d((k & 1) ? c >> 4 : c & 0xfu)
                               * e4m3d(sb[(size_t)n * (K / 16) + (k >> 4)]) * global;
                for (int m = 0; m < M; ++m) {
                    const double t = w * rad_bf16_to_f32(xf[(size_t)m * K + k]);
                    acc[m] += t;
                    l1[(size_t)m * N + n] += std::fabs(t);
                }
            }
            for (int m = 0; m < M; ++m) ref[(size_t)m * N + n] = rad_f32_to_bf16((float)acc[m]);
        }
    }

    /* Device side. */
    RadTensor nulls[2] = {};   /* a_scale, a_sum: absent */
    std::vector<void*> alloc;
    std::vector<RadTensor> dt;
    for (Plane* p : { &codes, &x, &scale, &y, &glob }) {
        void* d = rad_dev_alloc(p->bytes.size(), RAD_MEM_DEVICE);
        REQUIRE(d);
        alloc.push_back(d);
        REQUIRE_OK(rad_memcpy_async(d, p->bytes.data(), p->bytes.size(), s));
        auto t = p->t;
        t.data = (uint8_t*)d + 128;
        dt.push_back(t);
    }
    RadTensor planes[7] = { dt[1], nulls[0], dt[0], dt[2], dt[3], nulls[1], dt[4] };
    std::vector<RadParam> params = { pi("M", M), pi("N", N), pi("K", K), pi("group", 16),
                                     ps("dtype", "nvfp4a16") };
    RadArgs a{};
    a.t = planes;
    a.n_t = 7;
    a.p = params.data();
    a.n_p = params.size();
    const int64_t need = kg->scratch ? kg->scratch(&a) : 0;
    REQUIRE(need >= 0);
    if (need > 0) {
        a.scratch = rad_dev_alloc((size_t)need, RAD_MEM_DEVICE);
        REQUIRE(a.scratch);
        alloc.push_back(a.scratch);
    }
    a.scratch_bytes = need;

    REQUIRE_OK(kg->launch(&a, s));
    REQUIRE_OK(rad_stream_sync(s));
    std::vector<uint8_t> got(y.bytes.size());
    REQUIRE_OK(rad_memcpy_async(got.data(), alloc[3], got.size(), s));
    REQUIRE_OK(rad_stream_sync(s));
    /* The canaries and the padding outside the output stay untouched. */
    std::vector<uint8_t> expected = y.bytes;
    std::memcpy(expected.data() + 128, got.data() + 128, (size_t)M * N * 2);
    REQUIRE(got == expected);
    std::memcpy(y.bytes.data(), got.data(), got.size());
    const auto* yg = (const uint16_t*)y.t.data;
    /* The kernel's f32 sum misses the exact sum by at most K * eps32 * l1, and the kernel and
     * the reference each round to bf16, up to 2^-7 of the value between them; together they
     * bound the difference. A wrong plane, scale, nibble or a missing global shifts the value
     * by a factor, far outside the bound. */
    const double eps32 = 1.1982616e-7;
    double worst = 0;
    for (int i = 0; i < M * N; ++i) {
        const double g = rad_bf16_to_f32(yg[i]), r = rad_bf16_to_f32(ref[i]);
        REQUIRE(std::isfinite(g));
        worst = std::max(worst, std::fabs(g - r) / (std::fmax(std::fabs(g), std::fabs(r)) + 1e-6));
        const double bound = 2.0 * eps32 * (double)K * l1[i] + 0.008 * std::fmax(std::fabs(g), std::fabs(r));
        CHECK(std::fabs(g - r) <= bound);
    }
    fprintf(stderr, "    nvfp4a16 N=%d K=%d M=%d worstRel=%.3g\n", N, K, M, worst);
    for (void* p : alloc) rad_dev_free(p, RAD_MEM_DEVICE);
}

/* The error paths' operand storage: the planes, the device copies and the tensor descriptors
 * that outlive the launch. */

struct Built {
    std::vector<Plane> pl;
    std::vector<RadTensor> dt;
    RadTensor nulls[2] = {};
    RadTensor planes[7];
    std::vector<RadParam> params;
    std::vector<void*> alloc;
    Built(int n, int k, int m, const RadStream s) {
        pl = { Plane(RAD_U8, n, k / 2, 1), Plane(RAD_U8, n, k / 16, 1),
               Plane(RAD_F32, 1, 0, 4), Plane(RAD_BF16, m, k, 2), Plane(RAD_BF16, m, n, 2) };
        const float global = 0.25f;
        std::memcpy(pl[2].t.data, &global, 4);
        for (auto& p : pl) {
            void* d = rad_dev_alloc(p.bytes.size(), RAD_MEM_DEVICE);
            REQUIRE(d);
            alloc.push_back(d);
            REQUIRE_OK(rad_memcpy_async(d, p.bytes.data(), p.bytes.size(), s));
            auto t = p.t;
            t.data = (uint8_t*)d + 128;
            dt.push_back(t);
        }
        planes[0] = dt[3];     /* a */
        planes[1] = nulls[0];  /* a_scale */
        planes[2] = dt[0];     /* b codes */
        planes[3] = dt[1];     /* b_scale */
        planes[4] = dt[4];     /* y */
        planes[5] = nulls[1];  /* a_sum */
        planes[6] = dt[2];     /* b_ref */
        params = { pi("M", m), pi("N", n), pi("K", k), pi("group", 16), ps("dtype", "nvfp4a16") };
    }
    RadArgs args(int64_t scratch_bytes, void* scratch) {
        RadArgs a{};
        a.t = planes;
        a.n_t = 7;
        a.p = params.data();
        a.n_p = params.size();
        a.scratch = scratch;
        a.scratch_bytes = scratch_bytes;
        return a;
    }
    ~Built() { for (void* p : alloc) rad_dev_free(p, RAD_MEM_DEVICE); }
};

/* Error paths: the K the row does not serve, the missing global, the short prefill scratch. */
void errors(const RadKernelInfo* kg, const RadStream s) {
    const int N = 128, K = 512, M = 96;
    /* K not a multiple of 256: the decode kernel's unit. The planes carry the claimed K. */
    {
        Built b(N, 96, M, s);
        RadArgs a = b.args(0, nullptr);
        CHECK(kg->launch(&a, s) < 0);
    }
    /* The global (b_ref) missing: an invalid issue, not a shape. */
    {
        Built b(N, K, M, s);
        RadTensor nop[7];
        std::memcpy(nop, b.planes, sizeof nop);
        RadTensor nullref{};
        nop[6] = nullref;
        RadArgs a{};
        a.t = nop;
        a.n_t = 7;
        a.p = b.params.data();
        a.n_p = b.params.size();
        CHECK(kg->launch(&a, s) < 0);
    }
    /* Prefill without its dequant buffer. */
    {
        Built b(N, K, M, s);
        void* scratch = rad_dev_alloc((size_t)N * K * 2, RAD_MEM_DEVICE);
        REQUIRE(scratch);
        RadArgs a = b.args(0, scratch);
        CHECK_EQ(kg->launch(&a, s), RAD_E_SCRATCH);
        rad_dev_free(scratch, RAD_MEM_DEVICE);
    }
}
}


TEST(nvfp4a16_device_gemv_matches_the_double_dequant) {
    if (!device()) SKIP("explicit R9700 card run required");
    Library lib("libr4d");
    auto* kg = lib.row("gemm_nvfp4a16");
    REQUIRE(kg->scratch);
    RadStream s = nullptr;
    REQUIRE_OK(rad_stream_create(&s, 0));
    /* in_proj 18560 x 4096 and out_proj 4096 x 8192, the decode band. */
    run(kg, 18560, 4096, 1, s);
    run(kg, 18560, 4096, 8, s);
    run(kg, 18560, 4096, 32, s);
    run(kg, 18560, 4096, 64, s);
    run(kg, 4096, 8192, 1, s);
    run(kg, 4096, 8192, 8, s);
    run(kg, 4096, 8192, 32, s);
    run(kg, 4096, 8192, 64, s);
    /* Prefill through the dequant and the bf16 gemm_nt, on a small shape. */
    run(kg, 256, 512, 96, s);
    errors(kg, s);
    rad_stream_destroy(s);
}

RAD_TEST_MAIN()
