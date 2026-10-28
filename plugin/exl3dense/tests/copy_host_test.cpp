/* copy_host_test.cpp -- the host check for exl3dense_copy_cols.
 *
 * The op is a bf16 memcpy into a column window of a wider buffer: the tests are exact, not
 * statistical -- the window must equal the source byte for byte, and every column outside it must be
 * the pattern the buffer held before the call. The destination is deliberately strided (pitch > N,
 * dst_col > 0) and its operand's `shape[1]` is not N, because the view is what the engine hands.
 *
 * Also refuses what a malformed call can say: a wrong dtype, an absent or negative pitch or column,
 * a window that does not fit, a declared pitch the operand does not have, a non-contiguous source,
 * and a step with more rows than its band's capacity.
 */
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

RadParam iparam(const char* k, long long v) { return RadParam{ k, RAD_P_INT, v, 0, nullptr, 0 }; }

RadTensor tensor2(void* data, uint32_t dtype, int64_t r, int64_t c, int64_t pitch) {
    RadTensor t{};
    t.data = data;
    t.dtype = dtype;
    t.rank = 2;
    t.shape[0] = r;
    t.shape[1] = c;
    t.stride[0] = pitch;
    t.stride[1] = 1;
    return t;
}

/* A bf16 pattern that does not repeat within a row: bits encode (row, column). */
uint16_t px(int64_t m, int64_t n) { return (uint16_t)(0x3C00 + (m * 131 + n * 7) % 0x3FF); }

struct Case {
    int64_t rows = 0, N = 0, pitch = 0, col = 0, cap = 0;
    std::vector<uint16_t> src, dst;
};

Case make_case(int64_t rows, int64_t N, int64_t pitch, int64_t col, int64_t cap) {
    Case c;
    c.rows = rows; c.N = N; c.pitch = pitch; c.col = col; c.cap = cap > 0 ? cap : rows;
    c.src.resize((size_t)(rows * N));
    for (int64_t m = 0; m < rows; ++m)
        for (int64_t n = 0; n < N; ++n) c.src[(size_t)(m * N + n)] = px(m, n);
    c.dst.assign((size_t)(rows * pitch), (uint16_t)0xBEEF);
    return c;
}

Exl3CopyCall call_for(const Case& c) {
    Exl3CopyCall k{};
    k.src = c.src.data();
    k.src_pitch = c.N;
    k.y = const_cast<uint16_t*>(c.dst.data());
    k.dst_pitch = c.pitch;
    k.dst_col = c.col;
    k.rows = c.rows;
    k.N = c.N;
    return k;
}

/* The window equals the source and nothing else moved. */
void run_case(const char* name, int64_t rows, int64_t N, int64_t pitch, int64_t col) {
    Case c = make_case(rows, N, pitch, col, rows);
    const std::vector<uint16_t> before = c.dst;
    const Exl3CopyCall k = call_for(c);
    const int rc = exl3dense_copy_host(&k);
    check(rc == RAD_OK, "host copy accepted the case");
    int64_t bad = 0, moved = 0;
    for (int64_t m = 0; m < rows; ++m)
        for (int64_t n = 0; n < pitch; ++n) {
            const size_t i = (size_t)(m * pitch + n);
            const bool in_window = n >= col && n < col + N;
            if (in_window) {
                if (c.dst[i] != c.src[(size_t)(m * N + (n - col))]) ++bad;
            } else if (c.dst[i] != before[i]) {
                ++moved;
            }
        }
    const bool ok = bad == 0 && moved == 0;
    std::printf("%-34s %s rows=%lld N=%lld pitch=%lld col=%lld window_bad=%lld moved=%lld\n",
                name, ok ? "ok  " : "FAIL", (long long)rows, (long long)N, (long long)pitch,
                (long long)col, (long long)bad, (long long)moved);
    if (!ok) ++failures;
}

void run_args_cases() {
    Case c = make_case(4, 48, 128, 64, 16);
    std::vector<uint16_t> src = c.src;
    std::vector<uint16_t> dst = c.dst;
    RadTensor t[EXL3DENSE_C_N_OPD] = {
        tensor2(src.data(), RAD_BF16, 4, 48, 48),
        /* the destination arrives as a view: last axis contiguous, rows `pitch` apart */
        tensor2(dst.data(), RAD_BF16, 4, 128, 128),
    };
    RadParam good[4] = { iparam("M", 16), iparam("N", 48), iparam("dst_pitch", 128),
                         iparam("dst_col", 64) };
    RadArgs a{ t, EXL3DENSE_C_N_OPD, good, 4, nullptr, 0, nullptr, 0, 1 };
    Exl3CopyCall k{};
    check(exl3dense_copy_args(&a, &k) == RAD_OK, "valid args accepted");
    check(k.rows == 4 && k.N == 48 && k.dst_pitch == 128 && k.dst_col == 64 &&
              k.src_pitch == 48,
          "the rows come from src, the pitch from the destination operand");

    RadTensor t2[EXL3DENSE_C_N_OPD];
    std::memcpy(t2, t, sizeof t);
    t2[EXL3DENSE_C_SRC].dtype = RAD_F16;
    a.t = t2;
    check(exl3dense_copy_args(&a, &k) == RAD_E_DTYPE, "f16 source refused");
    std::memcpy(t2, t, sizeof t);
    t2[EXL3DENSE_C_Y].dtype = RAD_F16;
    a.t = t2;
    check(exl3dense_copy_args(&a, &k) == RAD_E_DTYPE, "f16 destination refused");
    a.t = t;

    RadParam nopitch[4] = { good[0], good[1], good[3] };     /* dst_pitch absent */
    a.p = nopitch;
    check(exl3dense_copy_args(&a, &k) == RAD_E_SHAPE, "an absent dst_pitch is refused");
    RadParam negpitch[4] = { good[0], good[1], iparam("dst_pitch", -1), good[3] };
    a.p = negpitch;
    check(exl3dense_copy_args(&a, &k) == RAD_E_SHAPE, "a negative dst_pitch is refused");
    RadParam negcol[4] = { good[0], good[1], good[2], iparam("dst_col", -1) };
    a.p = negcol;
    check(exl3dense_copy_args(&a, &k) == RAD_E_SHAPE, "a negative dst_col is refused");
    RadParam over[4] = { good[0], good[1], iparam("dst_pitch", 100), iparam("dst_col", 64) };
    a.p = over;
    check(exl3dense_copy_args(&a, &k) == RAD_E_SHAPE, "dst_col + N > dst_pitch is refused");
    RadParam mism[4] = { good[0], good[1], iparam("dst_pitch", 200), good[3] };
    a.p = mism;
    check(exl3dense_copy_args(&a, &k) == RAD_E_SHAPE,
          "a declared pitch the operand does not have is refused");
    a.p = good;

    std::memcpy(t2, t, sizeof t);
    t2[EXL3DENSE_C_SRC].stride[0] = 64;                      /* a gap between rows */
    a.t = t2;
    check(exl3dense_copy_args(&a, &k) == RAD_E_STRIDE, "a non-contiguous source is refused");
    std::memcpy(t2, t, sizeof t);
    t2[EXL3DENSE_C_SRC].shape[1] = 32;
    a.t = t2;
    check(exl3dense_copy_args(&a, &k) == RAD_E_SHAPE, "a source narrower than N is refused");
    std::memcpy(t2, t, sizeof t);
    t2[EXL3DENSE_C_Y].shape[1] = 112;                        /* shape[1] != N is fine ... */
    a.t = t2;
    check(exl3dense_copy_args(&a, &k) == RAD_OK, "shape[1] of the view is not assumed to be N");
    std::memcpy(t2, t, sizeof t);
    t2[EXL3DENSE_C_Y].shape[1] = 64;                         /* ... but it must cover the window */
    a.t = t2;
    check(exl3dense_copy_args(&a, &k) == RAD_E_SHAPE, "a view too narrow for the window is refused");
    std::memcpy(t2, t, sizeof t);
    t2[EXL3DENSE_C_Y].shape[0] = 2;
    a.t = t2;
    check(exl3dense_copy_args(&a, &k) == RAD_E_SHAPE, "a view with fewer rows than src is refused");
    std::memcpy(t2, t, sizeof t);
    t2[EXL3DENSE_C_Y].data = nullptr;
    a.t = t2;
    check(exl3dense_copy_args(&a, &k) == RAD_E_INVAL, "a null destination is refused");
    a.t = t;

    RadParam small[4] = { iparam("M", 3), good[1], good[2], good[3] };
    a.p = small;
    check(exl3dense_copy_args(&a, &k) == RAD_E_SHAPE, "a step with more rows than the band allows");
    a.p = good;
    RadParam big[4] = { iparam("M", 2048), good[1], good[2], good[3] };
    a.p = big;
    check(exl3dense_copy_args(&a, &k) == RAD_OK, "a prefill-band bound serves the same 4-row step");
    a.p = good;

    /* The host row end to end. */
    void* inst = nullptr;
    (void)inst;
    check(exl3dense_copy_ref_launch(&a, nullptr) == RAD_OK, "the host row launches");
    int64_t window_ok = 0;
    for (int64_t m = 0; m < 4; ++m)
        for (int64_t n = 0; n < 48; ++n)
            window_ok += dst[(size_t)(m * 128 + 64 + n)] == src[(size_t)(m * 48 + n)];
    check(window_ok == 4 * 48, "the host row wrote the window");

    /* Shape hook: src [M,N], y the buffer that holds the window. */
    RadOpdDesc d{};
    check(exl3dense_copy_shape(good, 4, EXL3DENSE_C_SRC, &d) == RAD_OK && d.dtype == RAD_BF16 &&
              d.rank == 2 && d.shape[0] == 16 && d.shape[1] == 48,
          "shape hook describes src [M, N]");
    check(exl3dense_copy_shape(good, 4, EXL3DENSE_C_Y, &d) == RAD_OK && d.dtype == RAD_BF16 &&
              d.rank == 2 && d.shape[0] == 16 && d.shape[1] == 128,
          "shape hook describes y as the buffer that holds the window");
    check(exl3dense_copy_shape(over, 4, EXL3DENSE_C_Y, &d) == RAD_E_UNSUPPORTED,
          "shape hook refuses a window that does not fit");
}

}  /* namespace */

int main() {
    /* A strided destination with a non-zero column, and the plain contiguous case. */
    run_case("window", 4, 48, 128, 64);
    run_case("window at column 0", 4, 48, 64, 0);
    run_case("contiguous (pitch == N)", 4, 48, 48, 0);
    run_case("one row", 1, 48, 128, 64);
    run_case("one element", 1, 1, 7, 3);
    run_case("prefill rows", 512, 48, 128, 64);
    run_case("wide row", 4, 1024, 2048, 1024);
    run_args_cases();

    if (failures) {
        std::printf("exl3dense_copy_host: FAIL (%d)\n", failures);
        return 1;
    }
    std::printf("exl3dense_copy_host: PASS\n");
    return 0;
}
