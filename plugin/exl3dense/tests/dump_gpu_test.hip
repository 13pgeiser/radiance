/* dump_gpu_test.hip -- the device row of exl3dense_dump against its host row.
 *
 * The device row copies the operand off the stream and appends; the host row converts in place and
 * appends. Same writer, same values, so the two files must be byte-identical. Also asserts the row
 * is inert with EXL3DENSE_DUMP unset: no file, no copy, RAD_OK.
 *
 * GPU-only, no model run. Run under flock /tmp/gpu0.lock with HIP_VISIBLE_DEVICES=0.
 */
#include <hip/hip_runtime.h>

#include "exl3dense_dump.h"
#include "rad_plugin.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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

RadParam iparam(const char* k, long long v) { return RadParam{ k, RAD_P_INT, v, 0, nullptr, 0 }; }

std::vector<uint8_t> slurp(const char* path, bool* exists) {
    std::vector<uint8_t> b;
    *exists = false;
    FILE* f = std::fopen(path, "rb");
    if (!f) return b;
    *exists = true;
    std::fseek(f, 0, SEEK_END);
    const long n = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    if (n > 0) {
        b.resize((size_t)n);
        if (std::fread(b.data(), 1, (size_t)n, f) != (size_t)n) b.clear();
    }
    std::fclose(f);
    return b;
}

uint16_t bpx(int64_t m, int64_t k) {
    return rad_f32_to_bf16((float)(0.25 + 0.5 * (double)(m * 11 + k) / 32.0));
}

/* One issue of the device row and one of the host row, over the same operand; the files must match. */
void run_case(const char* name, int64_t rows, int64_t n, int64_t pitch, uint32_t dtype) {
    const int64_t elem = dtype == RAD_F32 ? 4 : 2;
    std::vector<uint16_t> bits((size_t)(rows * pitch) * (size_t)(elem / 2), 0);
    std::vector<float> f32;
    if (dtype == RAD_F32) {
        f32.resize((size_t)(rows * pitch));
        for (int64_t m = 0; m < rows; ++m)
            for (int64_t k = 0; k < pitch; ++k) f32[(size_t)(m * pitch + k)] = 0.25f + (float)(m * n + k);
    } else {
        for (int64_t m = 0; m < rows; ++m)
            for (int64_t k = 0; k < pitch; ++k) bits[(size_t)(m * pitch + k)] = bpx(m, k);
    }
    const void* host_data = dtype == RAD_F32 ? (const void*)f32.data() : (const void*)bits.data();

    void* d_x = nullptr;
    hip_ok(hipMalloc(&d_x, (size_t)(rows * pitch) * (size_t)elem), "malloc x");
    hip_ok(hipMemcpy(d_x, host_data, (size_t)(rows * pitch) * (size_t)elem, hipMemcpyHostToDevice),
           "copy x");

    RadTensor t[EXL3DENSE_D_N_OPD];
    std::memset(t, 0, sizeof t);
    t[EXL3DENSE_D_X] = { d_x, dtype, 2, { rows, pitch }, { pitch, 1 } };
    RadParam p[3] = { iparam("M", 4096), iparam("n", n), iparam("tag", 7) };
    RadArgs a{ t, EXL3DENSE_D_N_OPD, p, 3, nullptr, 0, nullptr, 0, 1 };

    const char* dev_path = "/tmp/exl3dense_dump_gpu_dev.bin";
    const char* host_path = "/tmp/exl3dense_dump_gpu_host.bin";
    std::remove(dev_path);
    std::remove(host_path);

    setenv(EXL3DENSE_DUMP_ENV, dev_path, 1);
    const int rc = exl3dense_dump_device_launch(&a, nullptr);
    check(rc == RAD_OK, "device row issues");

    /* The host row, over a host copy of the same values. */
    RadTensor th[EXL3DENSE_D_N_OPD];
    std::memcpy(th, t, sizeof t);
    th[EXL3DENSE_D_X].data = (void*)host_data;
    RadArgs ah{ th, EXL3DENSE_D_N_OPD, p, 3, nullptr, 0, nullptr, 0, 1 };
    setenv(EXL3DENSE_DUMP_ENV, host_path, 1);
    check(exl3dense_dump_ref_launch(&ah, nullptr) == RAD_OK, "host row issues");

    bool de = false, he = false;
    const std::vector<uint8_t> db = slurp(dev_path, &de), hb = slurp(host_path, &he);
    const bool ok = de && he && !db.empty() && db == hb;
    std::printf("%-34s %s rows=%lld n=%lld pitch=%lld %s bytes=%zu\n", name, ok ? "ok  " : "FAIL",
                (long long)rows, (long long)n, (long long)pitch,
                dtype == RAD_F32 ? "f32" : "bf16", db.size());
    if (!ok) ++failures;

    /* Off: nothing is written and the row still returns RAD_OK. */
    std::remove(dev_path);
    unsetenv(EXL3DENSE_DUMP_ENV);
    check(exl3dense_dump_device_launch(&a, nullptr) == RAD_OK, "off: the device row returns RAD_OK");
    bool again = false;
    (void)slurp(dev_path, &again);
    check(!again, "off: the device row creates no file");

    hip_ok(hipFree(d_x), "free x");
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

    run_case("dump device vs host (bf16, strided)", 3, 8, 12, RAD_BF16);
    run_case("dump device vs host (f32, strided)", 3, 8, 12, RAD_F32);
    run_case("dump device vs host (bf16, dense)", 5, 16, 16, RAD_BF16);
    run_case("dump device vs host (the real width)", 152, 5120, 5120, RAD_BF16);

    if (failures) {
        std::printf("exl3dense_dump_gpu: FAIL (%d)\n", failures);
        return 1;
    }
    std::printf("exl3dense_dump_gpu: PASS\n");
    return 0;
}
