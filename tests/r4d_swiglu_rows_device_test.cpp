// r4d_swiglu_rows_device_test.cpp -- swiglu_clamped and swiglu_step past 65535 rows on the card.
//
// A routed expert's product is T x top_k rows: 98304 at a 16384-token DeepSeek-V4.1 step (top 6). The
// launcher once refused anything over 65535 rows (its grid's x extent), which aborted every such
// step. The rows now run in a grid-stride loop over a grid of at most 65535 blocks. This runs both
// ops at 70001 rows (two column blocks, the second partial) and holds every row to a double
// reference of the same formula at bf16 output rounding, then reruns the rows past 65535 as an op
// of their own (5001 rows, one block a row) and requires the same bits. Ordinary host CTest skips
// this; the explicit card entry is the gate.
#include "rad_test.h"
#include "rad_abi.h"
#include "rad_device.h"
#include "rad_plugin.h"
#include <dlfcn.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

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

bool device() {
    RadDeviceProps p{};
    return rad_dev_props(0, &p) == RAD_OK && !p.is_host_backend && rad_dev_set(0) == RAD_OK;
}

RadParam pi(const char* k, long long v) { RadParam p{}; p.key = k; p.kind = RAD_P_INT; p.ival = v; return p; }
RadParam pf(const char* k, double v) { RadParam p{}; p.key = k; p.kind = RAD_P_F64; p.dval = v; return p; }
RadParam ps(const char* k, const char* v) { RadParam p{}; p.key = k; p.kind = RAD_P_STR; p.sval = v; return p; }

RadTensor t2(void* d, long long r, long long c, long long ld) {
    RadTensor t{};
    t.data = d;
    t.dtype = RAD_BF16;
    t.rank = 2;
    t.shape[0] = r;
    t.shape[1] = c;
    t.stride[0] = ld;
    t.stride[1] = 1;
    return t;
}

/* The op over `rows` rows of gu (pitch 2n) from row r0 into y (pitch n). */
int launch(const RadKernelInfo* k, void* dgu, void* dy, long long r0, long long rows, int n, double limit,
           RadStream s) {
    RadTensor t[2] = { t2((uint16_t*)dgu + r0 * 2 * n, rows, 2 * n, 2 * n),
                       t2((uint16_t*)dy + r0 * n, rows, n, n) };
    std::vector<RadParam> p = { pi("M", rows), pi("n", n), pf("limit", limit), ps("dtype", "bf16") };
    RadArgs a{};
    a.t = t;
    a.n_t = 2;
    a.p = p.data();
    a.n_p = p.size();
    return k->launch(&a, s);
}

double ref(bool step, double g, double u, double limit) {
    u = std::fmin(std::fmax(u, -limit), limit);
    if (step) return std::fmin(g / (1.0 + std::exp(-g)), limit) * u;
    g = std::fmin(g, limit);
    return g / (1.0 + std::exp(-g)) * u;
}

void rows_past_the_grid(const RadKernelInfo* k, bool step, RadStream s) {
    const long long R = 70001, cut = 65000;
    const int n = 264;
    const double limit = 7.0;
    std::vector<uint16_t> gu((size_t)R * 2 * n);
    std::mt19937 g(step ? 11 : 7);
    std::uniform_real_distribution<float> u(-10.f, 10.f);
    for (auto& v : gu) v = rad_f32_to_bf16(u(g));
    void* dgu = rad_dev_alloc((int64_t)gu.size() * 2, RAD_MEM_DEVICE);
    void* dy = rad_dev_alloc(R * n * 2, RAD_MEM_DEVICE);
    void* dy2 = rad_dev_alloc(R * n * 2, RAD_MEM_DEVICE);
    REQUIRE(dgu && dy && dy2);
    REQUIRE_OK(rad_memcpy_async(dgu, gu.data(), (int64_t)gu.size() * 2, s));
    REQUIRE_OK(rad_memset_async(dy, 0xff, R * n * 2, s));
    REQUIRE_OK(rad_memset_async(dy2, 0xff, R * n * 2, s));
    REQUIRE_OK(launch(k, dgu, dy, 0, R, n, limit, s));
    REQUIRE_OK(launch(k, dgu, dy2, cut, R - cut, n, limit, s));
    std::vector<uint16_t> y((size_t)R * n), y2((size_t)R * n);
    REQUIRE_OK(rad_memcpy_async(y.data(), dy, R * n * 2, s));
    REQUIRE_OK(rad_memcpy_async(y2.data(), dy2, R * n * 2, s));
    REQUIRE_OK(rad_stream_sync(s));
    long long bad = 0;
    double worst = 0;
    for (long long r = 0; r < R; ++r)
        for (int i = 0; i < n; ++i) {
            const double want = ref(step, rad_bf16_to_f32(gu[(size_t)r * 2 * n + i]),
                                    rad_bf16_to_f32(gu[(size_t)r * 2 * n + n + i]), limit);
            const double got = rad_bf16_to_f32(y[(size_t)r * n + i]);
            const double err = std::fabs(got - want) / (std::fabs(want) + 1e-3);
            worst = std::fmax(worst, err);
            if (!(err <= 0.008)) ++bad;   /* bf16 rounding of an f32 result */
        }
    CHECK_EQ(bad, 0LL);
    CHECK(std::memcmp(&y[(size_t)cut * n], &y2[(size_t)cut * n], (size_t)(R - cut) * n * 2) == 0);
    fprintf(stderr, "    %s: %lld rows, worst rel %.3g, rows %lld.. alone have the same bits\n",
            step ? "swiglu_step" : "swiglu_clamped", R, worst, cut);
    rad_dev_free(dgu, RAD_MEM_DEVICE);
    rad_dev_free(dy, RAD_MEM_DEVICE);
    rad_dev_free(dy2, RAD_MEM_DEVICE);
}

}  // namespace

TEST(swiglu_rows_run_past_65535_and_keep_their_bits) {
    if (!device()) SKIP("explicit R9700 card run required");
    Library lib("libr4d");
    RadStream s = nullptr;
    REQUIRE_OK(rad_stream_create(&s, 0));
    rows_past_the_grid(lib.row("swiglu_clamped_bf16"), false, s);
    rows_past_the_grid(lib.row("swiglu_step_bf16"), true, s);
    rad_stream_destroy(s);
}

RAD_TEST_MAIN()
