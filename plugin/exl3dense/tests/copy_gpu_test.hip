/* copy_gpu_test.hip -- the device check for exl3dense_copy_cols, through the plugin's own launch
 * row.
 *
 * A copy has no tolerance: the device's window must equal the host reference's byte for byte, and
 * every column outside it must still hold the pattern the buffer had. The destination is strided
 * (pitch > N, dst_col > 0) and its view's `shape[1]` is not N, because that is how the engine hands
 * a column view. Also checks the launch row's refusals.
 *
 * GPU-only, no model run. Run under flock /tmp/gpu0.lock with HIP_VISIBLE_DEVICES=0.
 */
#include <hip/hip_runtime.h>

#include "exl3dense_copy.h"
#include "rad_plugin.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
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

uint16_t px(int64_t m, int64_t n) { return (uint16_t)(0x3C00 + (m * 131 + n * 7) % 0x3FF); }

struct Case {
    int64_t rows = 0, N = 0, pitch = 0, col = 0, cap = 0;
    std::vector<uint16_t> src, dst;
};

Case make_case(int64_t rows, int64_t N, int64_t pitch, int64_t col) {
    Case c;
    c.rows = rows; c.N = N; c.pitch = pitch; c.col = col; c.cap = rows;
    c.src.resize((size_t)(rows * N));
    for (int64_t m = 0; m < rows; ++m)
        for (int64_t n = 0; n < N; ++n) c.src[(size_t)(m * N + n)] = px(m, n);
    c.dst.assign((size_t)(rows * pitch), (uint16_t)0xBEEF);
    return c;
}

/* One launch through the device row, then compare against the host reference byte for byte. */
void run_case(const char* name, int64_t rows, int64_t N, int64_t pitch, int64_t col) {
    Case c = make_case(rows, N, pitch, col);
    const std::vector<uint16_t> before = c.dst;

    void *d_src = nullptr, *d_dst = nullptr;
    hip_ok(hipMalloc(&d_src, c.src.size() * 2), "malloc src");
    hip_ok(hipMalloc(&d_dst, c.dst.size() * 2), "malloc dst");
    hip_ok(hipMemcpy(d_src, c.src.data(), c.src.size() * 2, hipMemcpyHostToDevice), "copy src");
    hip_ok(hipMemcpy(d_dst, c.dst.data(), c.dst.size() * 2, hipMemcpyHostToDevice), "copy dst");

    RadTensor t[EXL3DENSE_C_N_OPD];
    std::memset(t, 0, sizeof t);
    t[EXL3DENSE_C_SRC] = { d_src, RAD_BF16, 2, { rows, N }, { N, 1 } };
    /* The column view: rows `pitch` apart, the window's width in shape[1] (not N).
     * The engine hands exactly this for a column of a wider buffer. */
    t[EXL3DENSE_C_Y] = { d_dst, RAD_BF16, 2, { rows, col + N }, { pitch, 1 } };
    char dcol[24], dpitch[24];
    std::snprintf(dcol, sizeof dcol, "%lld", (long long)col);
    std::snprintf(dpitch, sizeof dpitch, "%lld", (long long)pitch);
    RadParam p[4] = { iparam("M", c.cap), iparam("N", N), iparam("dst_pitch", pitch),
                      iparam("dst_col", col) };
    RadArgs a{ t, EXL3DENSE_C_N_OPD, p, 4, nullptr, 0, nullptr, 0, 1 };
    const int rc = exl3dense_copy_device_launch(&a, nullptr);
    if (rc != RAD_OK) {
        std::printf("FAIL: %-34s launch refused (%d)\n", name, rc);
        ++failures;
        hip_ok(hipFree(d_src), "free src");
        hip_ok(hipFree(d_dst), "free dst");
        return;
    }
    hip_ok(hipDeviceSynchronize(), "sync");
    hip_ok(hipMemcpy(c.dst.data(), d_dst, c.dst.size() * 2, hipMemcpyDeviceToHost), "read dst");

    /* The host reference on a fresh copy of the same pattern, compared byte for byte. */
    Case h = make_case(rows, N, pitch, col);
    Exl3CopyCall hc{};
    hc.src = h.src.data();
    hc.src_pitch = N;
    hc.y = h.dst.data();
    hc.dst_pitch = pitch;
    hc.dst_col = col;
    hc.rows = rows;
    hc.N = N;
    check(exl3dense_copy_host(&hc) == RAD_OK, "host reference accepted the case");
    int64_t diff = 0, moved = 0;
    for (size_t i = 0; i < c.dst.size(); ++i) {
        if (c.dst[i] != h.dst[i]) ++diff;
        const int64_t m = (int64_t)(i / (size_t)pitch), n = (int64_t)(i % (size_t)pitch);
        const bool in_window = n >= col && n < col + N;
        if (!in_window && c.dst[i] != before[i]) ++moved;
    }
    const bool ok = diff == 0 && moved == 0;
    std::printf("%-34s %s rows=%lld N=%lld pitch=%lld col=%lld diff=%lld moved=%lld\n", name,
                ok ? "ok  " : "FAIL", (long long)rows, (long long)N, (long long)pitch,
                (long long)col, (long long)diff, (long long)moved);
    if (!ok) ++failures;
    hip_ok(hipFree(d_src), "free src");
    hip_ok(hipFree(d_dst), "free dst");
}

void run_negative_cases() {
    Case c = make_case(4, 48, 128, 64);
    void *d_src = nullptr, *d_dst = nullptr;
    hip_ok(hipMalloc(&d_src, c.src.size() * 2), "neg malloc src");
    hip_ok(hipMalloc(&d_dst, c.dst.size() * 2), "neg malloc dst");
    hip_ok(hipMemcpy(d_src, c.src.data(), c.src.size() * 2, hipMemcpyHostToDevice), "neg src");
    hip_ok(hipMemcpy(d_dst, c.dst.data(), c.dst.size() * 2, hipMemcpyHostToDevice), "neg dst");
    RadTensor t[EXL3DENSE_C_N_OPD];
    std::memset(t, 0, sizeof t);
    t[EXL3DENSE_C_SRC] = { d_src, RAD_BF16, 2, { 4, 48 }, { 48, 1 } };
    t[EXL3DENSE_C_Y] = { d_dst, RAD_BF16, 2, { 4, 128 }, { 128, 1 } };
    RadParam p[4] = { iparam("M", 16), iparam("N", 48), iparam("dst_pitch", 128),
                      iparam("dst_col", 64) };
    RadArgs a{ t, EXL3DENSE_C_N_OPD, p, 4, nullptr, 0, nullptr, 0, 1 };
    check(exl3dense_copy_device_launch(&a, nullptr) == RAD_OK, "negative baseline launches");
    a.p = (RadParam[4]){ { "M", RAD_P_INT, 3, 0, nullptr, 0 }, p[1], p[2], p[3] };
    check(exl3dense_copy_device_launch(&a, nullptr) == RAD_E_SHAPE,
          "rows beyond the band's M refused");
    a.p = (RadParam[4]){ p[0], p[1], p[2], { "dst_col", RAD_P_INT, 100, 0, nullptr, 0 } };
    check(exl3dense_copy_device_launch(&a, nullptr) == RAD_E_SHAPE, "window past the row refused");
    RadTensor t2[EXL3DENSE_C_N_OPD];
    std::memcpy(t2, t, sizeof t);
    t2[EXL3DENSE_C_SRC].stride[0] = 64;
    a.t = t2;
    a.p = p;
    check(exl3dense_copy_device_launch(&a, nullptr) == RAD_E_STRIDE, "non-contiguous src refused");
    a.t = t;
    hip_ok(hipFree(d_src), "neg free src");
    hip_ok(hipFree(d_dst), "neg free dst");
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

    run_case("window", 4, 48, 128, 64);
    run_case("window at column 0", 4, 48, 64, 0);
    run_case("contiguous (pitch == N)", 4, 48, 48, 0);
    run_case("one row", 1, 48, 128, 64);
    run_case("one element", 1, 1, 7, 3);
    run_case("prefill rows", 512, 48, 128, 64);
    run_case("wide row", 4, 1024, 2048, 1024);
    run_negative_cases();

    if (failures) {
        std::printf("exl3dense_copy_gpu: FAIL (%d)\n", failures);
        return 1;
    }
    std::printf("exl3dense_copy_gpu: PASS\n");
    return 0;
}
