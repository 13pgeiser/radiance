/* gemm_f16_gpu_test.hip -- the device check for exl3dense_gemm_f16, through the plugin's own launch
 * row.
 *
 * The arithmetic is fixed (k ascending, fp32, no FMA, one RNE store), so there is no tolerance: the
 * device row's output must equal the host reference's bit for bit, at the real projection's geometry
 * (4 rows, N=48, K=5120) for both destination dtypes -- bf16 and f32 -- and at a few other shapes
 * including an activation view wider than K. Also checks the launch row's refusals.
 *
 * GPU-only, no model run. Run under flock /tmp/gpu0.lock with HIP_VISIBLE_DEVICES=0.
 */
#include <hip/hip_runtime.h>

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

RadParam iparam(const char* k, long long v) { return RadParam{ k, RAD_P_INT, v, 0, nullptr, 0 }; }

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

/* One launch through the device row, compared against the host reference byte for byte. */
void run_case(const char* name, int64_t rows, int64_t N, int64_t K, int64_t a_pitch,
              int64_t y_pitch, unsigned seed) {
    Case c = make_case(rows, N, K, a_pitch, y_pitch, seed);
    const std::vector<uint16_t> before16 = c.y_bf16;
    const std::vector<float> before32 = c.y_f32;

    void *d_a = nullptr, *d_w = nullptr, *d_y16 = nullptr, *d_y32 = nullptr;
    hip_ok(hipMalloc(&d_a, c.a.size() * 2), "malloc a");
    hip_ok(hipMalloc(&d_w, c.w.size() * 2), "malloc w");
    hip_ok(hipMalloc(&d_y16, c.y_bf16.size() * 2), "malloc y bf16");
    hip_ok(hipMalloc(&d_y32, c.y_f32.size() * 4), "malloc y f32");
    hip_ok(hipMemcpy(d_a, c.a.data(), c.a.size() * 2, hipMemcpyHostToDevice), "copy a");
    hip_ok(hipMemcpy(d_w, c.w.data(), c.w.size() * 2, hipMemcpyHostToDevice), "copy w");
    hip_ok(hipMemcpy(d_y16, c.y_bf16.data(), c.y_bf16.size() * 2, hipMemcpyHostToDevice), "copy y");
    hip_ok(hipMemcpy(d_y32, c.y_f32.data(), c.y_f32.size() * 4, hipMemcpyHostToDevice), "copy y32");

    RadTensor t[EXL3DENSE_G_N_OPD];
    std::memset(t, 0, sizeof t);
    t[EXL3DENSE_G_A] = { d_a, RAD_BF16, 2, { rows, K }, { a_pitch, 1 } };
    t[EXL3DENSE_G_W] = { d_w, RAD_F16, 2, { N, K }, { K, 1 } };
    t[EXL3DENSE_G_Y] = { d_y16, RAD_BF16, 2, { rows, y_pitch }, { y_pitch, 1 } };
    RadParam p[3] = { iparam("M", rows), iparam("N", N), iparam("K", K) };
    RadArgs a{ t, EXL3DENSE_G_N_OPD, p, 3, nullptr, 0, nullptr, 0, 1 };

    int64_t diff16 = 0, diff32 = 0;
    double nonzero = 0.0;

    /* The host reference on a fresh copy of the same pattern. */
    Case h = make_case(rows, N, K, a_pitch, y_pitch, seed);
    Exl3GemmF16Call hc{};
    hc.a = h.a.data();
    hc.a_pitch = a_pitch;
    hc.w = h.w.data();
    hc.y = h.y_bf16.data();
    hc.y_f32 = 0;
    hc.y_pitch = y_pitch;
    hc.rows = rows;
    hc.N = N;
    hc.K = K;
    const int rc = exl3dense_gemm_f16_device_launch(&a, nullptr);
    check(exl3dense_gemm_f16_host(&hc) == RAD_OK, "host reference accepted the case");
    if (rc != RAD_OK) {
        std::printf("FAIL: %-34s launch refused (%d)\n", name, rc);
        ++failures;
    } else {
        hip_ok(hipDeviceSynchronize(), "sync");
        hip_ok(hipMemcpy(c.y_bf16.data(), d_y16, c.y_bf16.size() * 2, hipMemcpyDeviceToHost),
               "read y bf16");
        for (size_t i = 0; i < c.y_bf16.size(); ++i)
            if (c.y_bf16[i] != h.y_bf16[i]) ++diff16;

        /* f32 destination: the same values, unrounded. */
        t[EXL3DENSE_G_Y] = { d_y32, RAD_F32, 2, { rows, y_pitch }, { y_pitch, 1 } };
        const int rc32 = exl3dense_gemm_f16_device_launch(&a, nullptr);
        check(rc32 == RAD_OK, "f32 destination launches");
        if (rc32 == RAD_OK) {
            Exl3GemmF16Call hc32 = hc;
            hc32.y = h.y_f32.data();
            hc32.y_f32 = 1;
            check(exl3dense_gemm_f16_host(&hc32) == RAD_OK, "host reference, f32 destination");
            hip_ok(hipDeviceSynchronize(), "sync 32");
            hip_ok(hipMemcpy(c.y_f32.data(), d_y32, c.y_f32.size() * 4, hipMemcpyDeviceToHost),
                   "read y f32");
            for (size_t i = 0; i < c.y_f32.size(); ++i)
                if (std::memcmp(&c.y_f32[i], &h.y_f32[i], 4) != 0) ++diff32;
        }
        for (int64_t m = 0; m < rows; ++m)
            for (int64_t n = 0; n < N; ++n) nonzero += std::fabs((double)h.y_f32[(size_t)(m * y_pitch + n)]);
        /* The gap beside a narrow window is not written; the values are the projection's, not zeros
         * (the failure mode the engine's gemm_nt has with an f16 weight). */
        int64_t gap = 0;
        for (size_t i = 0; i < c.y_bf16.size(); ++i)
            if ((int64_t)(i % (size_t)y_pitch) >= N && c.y_bf16[i] != before16[i]) ++gap;
        for (size_t i = 0; i < c.y_f32.size(); ++i)
            if ((int64_t)(i % (size_t)y_pitch) >= N && c.y_f32[i] != before32[i]) ++gap;
        check(gap == 0, "the destination's gap holds its old bytes");
    }

    const bool ok = rc == RAD_OK && diff16 == 0 && diff32 == 0 && nonzero > 0.0;
    std::printf("%-34s %s rows=%lld N=%lld K=%lld pitch=%lld diff_bf16=%lld diff_f32=%lld "
                "abs_sum=%.4f\n",
                name, ok ? "ok  " : "FAIL", (long long)rows, (long long)N, (long long)K,
                (long long)a_pitch, (long long)diff16, (long long)diff32, nonzero);
    if (!ok) ++failures;
    hip_ok(hipFree(d_a), "free a");
    hip_ok(hipFree(d_w), "free w");
    hip_ok(hipFree(d_y16), "free y");
    hip_ok(hipFree(d_y32), "free y32");
}

void run_negative_cases() {
    Case c = make_case(4, 48, 5120, 5120, 48, 21);
    void *d_a = nullptr, *d_w = nullptr, *d_y = nullptr;
    hip_ok(hipMalloc(&d_a, c.a.size() * 2), "neg malloc a");
    hip_ok(hipMalloc(&d_w, c.w.size() * 2), "neg malloc w");
    hip_ok(hipMalloc(&d_y, c.y_bf16.size() * 2), "neg malloc y");
    hip_ok(hipMemcpy(d_a, c.a.data(), c.a.size() * 2, hipMemcpyHostToDevice), "neg copy a");
    hip_ok(hipMemcpy(d_w, c.w.data(), c.w.size() * 2, hipMemcpyHostToDevice), "neg copy w");
    hip_ok(hipMemcpy(d_y, c.y_bf16.data(), c.y_bf16.size() * 2, hipMemcpyHostToDevice), "neg copy y");
    RadTensor t[EXL3DENSE_G_N_OPD];
    std::memset(t, 0, sizeof t);
    t[EXL3DENSE_G_A] = { d_a, RAD_BF16, 2, { 4, 5120 }, { 5120, 1 } };
    t[EXL3DENSE_G_W] = { d_w, RAD_F16, 2, { 48, 5120 }, { 5120, 1 } };
    t[EXL3DENSE_G_Y] = { d_y, RAD_BF16, 2, { 4, 48 }, { 48, 1 } };
    RadParam p[3] = { iparam("M", 4), iparam("N", 48), iparam("K", 5120) };
    RadArgs a{ t, EXL3DENSE_G_N_OPD, p, 3, nullptr, 0, nullptr, 0, 1 };
    check(exl3dense_gemm_f16_device_launch(&a, nullptr) == RAD_OK, "negative baseline launches");

    RadTensor t2[EXL3DENSE_G_N_OPD];
    std::memcpy(t2, t, sizeof t);
    t2[EXL3DENSE_G_W].dtype = RAD_BF16;
    a.t = t2;
    check(exl3dense_gemm_f16_device_launch(&a, nullptr) == RAD_E_DTYPE, "bf16 weight refused");
    std::memcpy(t2, t, sizeof t);
    t2[EXL3DENSE_G_W].stride[0] = 5121;
    check(exl3dense_gemm_f16_device_launch(&a, nullptr) == RAD_E_STRIDE, "strided weight refused");
    std::memcpy(t2, t, sizeof t);
    t2[EXL3DENSE_G_A].stride[0] = 5119;
    check(exl3dense_gemm_f16_device_launch(&a, nullptr) == RAD_E_SHAPE,
          "activation row pitch below K refused");
    RadParam p3[3] = { iparam("M", 3), p[1], p[2] };
    a.t = t;
    a.p = p3;
    check(exl3dense_gemm_f16_device_launch(&a, nullptr) == RAD_E_SHAPE,
          "rows beyond the band's M refused");
    hip_ok(hipFree(d_a), "neg free a");
    hip_ok(hipFree(d_w), "neg free w");
    hip_ok(hipFree(d_y), "neg free y");
}

}  /* namespace */

int main() {
    int devs = 0;
    if (hipGetDeviceCount(&devs) != hipSuccess || devs < 1) {
        std::printf("SKIP: no HIP device visible\n");
        return 77;
    }
    hipDeviceProp_t prop{};
    hip_ok(hipGetDeviceProperties(&prop, 0), "device properties");
    std::printf("device: %s (%s)\n", prop.name, prop.gcnArchName);

    run_case("the GDN a/b projection", 4, 48, 5120, 5120, 48, 1);
    run_case("the GDN b projection", 8, 96, 5120, 5120, 96, 2);
    run_case("one row, one output", 1, 1, 1, 1, 1, 3);
    run_case("odd N and K", 3, 47, 509, 509, 47, 4);
    run_case("activation view wider than K", 4, 48, 5120, 5152, 48, 5);
    run_case("prefill rows", 512, 48, 5120, 5120, 48, 6);
    run_negative_cases();

    if (failures) {
        std::printf("exl3dense_gemm_f16_gpu: FAIL (%d)\n", failures);
        return 1;
    }
    std::printf("exl3dense_gemm_f16_gpu: PASS\n");
    return 0;
}
