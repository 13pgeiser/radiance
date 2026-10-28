/* dump_host_test.cpp -- the check for exl3dense_dump's host row and writer.
 *
 * The op is a debugging instrument, so the test is about exactly what a reader will see: one header
 * line per issue, then rows*n f32 little-endian values in row-major order, appended across issues;
 * and about it being harmless when off -- with EXL3DENSE_DUMP unset the row returns RAD_OK and no
 * file appears at all.
 *
 * Also covers the operand forms the other ops take (bf16 and f32, and a rank-3 matrix view) and the
 * refusals (a wrong dtype, a row narrower than n, non-contiguous rows, rows past the band's
 * capacity, a null operand).
 */
#include "exl3dense_dump.h"
#include "rad_plugin.h"

#include <cmath>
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

RadParam iparam(const char* k, long long v) { return RadParam{ k, RAD_P_INT, v, 0, nullptr, 0 }; }

RadTensor matrix(void* data, uint32_t dtype, int64_t r, int64_t c, int64_t pitch) {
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

struct File {
    std::vector<uint8_t> bytes;
    bool exists = false;
};

File read_file(const std::string& path) {
    File f;
    FILE* h = std::fopen(path.c_str(), "rb");
    if (!h) return f;
    f.exists = true;
    std::fseek(h, 0, SEEK_END);
    const long n = std::ftell(h);
    std::fseek(h, 0, SEEK_SET);
    if (n > 0) {
        f.bytes.resize((size_t)n);
        if (std::fread(f.bytes.data(), 1, (size_t)n, h) != (size_t)n) f.bytes.clear();
    }
    std::fclose(h);
    return f;
}

/* Parse "header + floats" records; returns false on a malformed header. */
struct Record {
    long long tag = 0, rows = 0, n = 0;
    std::vector<float> values;
};

bool parse(const std::vector<uint8_t>& b, std::vector<Record>* out) {
    size_t at = 0;
    while (at < b.size()) {
        const size_t nl = [&] {
            for (size_t i = at; i < b.size(); ++i)
                if (b[i] == '\n') return i;
            return b.size();
        }();
        if (nl == b.size()) return false;
        const std::string line((const char*)b.data() + at, nl - at);
        Record r;
        if (std::sscanf(line.c_str(), "exl3dense_dump tag=%lld rows=%lld n=%lld", &r.tag, &r.rows,
                        &r.n) != 3)
            return false;
        at = nl + 1;
        const size_t count = (size_t)(r.rows * r.n);
        if (at + count * 4 > b.size()) return false;
        r.values.resize(count);
        std::memcpy(r.values.data(), b.data() + at, count * 4);
        at += count * 4;
        out->push_back(std::move(r));
    }
    return true;
}

/* bf16 values for (row, column), distinct per element. */
uint16_t bpx(int64_t m, int64_t k) {
    return rad_f32_to_bf16((float)(0.25 + 0.5 * (double)(m * 7 + k) / 32.0));
}

void run_host_row_case() {
    const int64_t rows = 3, n = 8, pitch = 12;
    std::vector<uint16_t> x((size_t)(rows * pitch), 0x3F80);
    for (int64_t m = 0; m < rows; ++m)
        for (int64_t k = 0; k < n; ++k) x[(size_t)(m * pitch + k)] = bpx(m, k);

    const char* path = "/tmp/exl3dense_dump_host_test.bin";
    std::remove(path);
    setenv(EXL3DENSE_DUMP_ENV, path, 1);

    RadTensor t[EXL3DENSE_D_N_OPD] = { matrix(x.data(), RAD_BF16, rows, pitch, pitch) };
    RadParam p[3] = { iparam("M", 16), iparam("n", n), iparam("tag", 42) };
    RadArgs a{ t, EXL3DENSE_D_N_OPD, p, 3, nullptr, 0, nullptr, 0, 1 };
    check(exl3dense_dump_ref_launch(&a, nullptr) == RAD_OK, "host row: first issue");
    check(exl3dense_dump_ref_launch(&a, nullptr) == RAD_OK, "host row: second issue");

    const File f = read_file(path);
    check(f.exists, "the file exists after two issues");
    std::vector<Record> recs;
    check(parse(f.bytes, &recs), "the file parses as header + f32 records");
    check(recs.size() == 2, "two issues append two records");
    if (recs.size() == 2) {
        int64_t bad = 0;
        for (const Record& r : recs) {
            if (r.tag != 42 || r.rows != rows || r.n != n) ++bad;
            for (int64_t m = 0; m < rows; ++m)
                for (int64_t k = 0; k < n; ++k)
                    if (r.values[(size_t)(m * n + k)] != rad_bf16_to_f32(bpx(m, k))) ++bad;
        }
        check(bad == 0, "both records carry the header and the operand's f32 values");
        std::printf("%-34s ok   %zu records, tag=%lld rows=%lld n=%lld\n", "dump host row",
                    recs.size(), recs[0].tag, recs[0].rows, recs[0].n);
    }

    /* f32 input, and a rank-3 matrix view (the GDN output's form): same bytes into the file. */
    std::vector<float> xf((size_t)(rows * n));
    for (size_t i = 0; i < xf.size(); ++i) xf[i] = 0.5f + (float)i;
    RadTensor t3[EXL3DENSE_D_N_OPD] = { matrix(xf.data(), RAD_F32, rows, n, n) };
    RadArgs a3{ t3, EXL3DENSE_D_N_OPD, p, 3, nullptr, 0, nullptr, 0, 1 };
    check(exl3dense_dump_ref_launch(&a3, nullptr) == RAD_OK, "host row: f32 operand");
    std::vector<uint16_t> x3((size_t)(rows * n));
    for (size_t i = 0; i < x3.size(); ++i) x3[i] = rad_f32_to_bf16(xf[i]);
    RadTensor tv[EXL3DENSE_D_N_OPD];
    std::memset(tv, 0, sizeof tv);
    tv[EXL3DENSE_D_X].data = x3.data();
    tv[EXL3DENSE_D_X].dtype = RAD_BF16;
    tv[EXL3DENSE_D_X].rank = 3;
    tv[EXL3DENSE_D_X].shape[0] = rows;
    tv[EXL3DENSE_D_X].shape[1] = 2;
    tv[EXL3DENSE_D_X].shape[2] = n / 2;
    tv[EXL3DENSE_D_X].stride[0] = n;
    tv[EXL3DENSE_D_X].stride[1] = n / 2;
    tv[EXL3DENSE_D_X].stride[2] = 1;
    RadArgs av{ tv, EXL3DENSE_D_N_OPD, p, 3, nullptr, 0, nullptr, 0, 1 };
    check(exl3dense_dump_ref_launch(&av, nullptr) == RAD_OK, "host row: rank-3 matrix view");

    std::vector<Record> all;
    check(parse(read_file(path).bytes, &all) && all.size() == 4,
          "four records after four issues");
    if (all.size() == 4) {
        check(all[2].values == xf, "an f32 operand is written unchanged");
        int64_t bad = 0;
        for (size_t i = 0; i < x3.size(); ++i)
            if (all[3].values[i] != rad_bf16_to_f32(x3[i])) ++bad;
        check(bad == 0, "a rank-3 view is written as its rows of n");
    }

    /* Off: no file, and RAD_OK whatever the arguments say. */
    std::remove(path);
    unsetenv(EXL3DENSE_DUMP_ENV);
    check(exl3dense_dump_ref_launch(&a, nullptr) == RAD_OK, "off: the row returns RAD_OK");
    check(!read_file(path).exists, "off: no file is created");
    check(exl3dense_dump_path() == nullptr, "off: the path is null");
    setenv(EXL3DENSE_DUMP_ENV, "", 1);
    check(exl3dense_dump_path() == nullptr, "an empty variable is off too");
    check(exl3dense_dump_ref_launch(&a, nullptr) == RAD_OK && !read_file(path).exists,
          "empty variable: no file");
    std::remove(path);

    /* Refusals, with the variable off they never matter, so enable it for these. */
    setenv(EXL3DENSE_DUMP_ENV, path, 1);
    Exl3DumpCall c{};
    RadTensor t2[EXL3DENSE_D_N_OPD];
    std::memcpy(t2, t, sizeof t);
    t2[EXL3DENSE_D_X].dtype = RAD_F16;
    a.t = t2;
    check(exl3dense_dump_args(&a, &c) == RAD_E_DTYPE, "an f16 operand is refused (bf16 or f32)");
    std::memcpy(t2, t, sizeof t);
    t2[EXL3DENSE_D_X].stride[0] = 4;
    a.t = t2;
    check(exl3dense_dump_args(&a, &c) == RAD_E_SHAPE, "a row narrower than n is refused");
    std::memcpy(t2, t, sizeof t);
    t2[EXL3DENSE_D_X].stride[1] = 2;
    a.t = t2;
    check(exl3dense_dump_args(&a, &c) == RAD_E_STRIDE, "a non-contiguous row is refused");
    a.t = t;
    RadParam cap2[3] = { iparam("M", 2), iparam("n", n), iparam("tag", 42) };
    a.p = cap2;
    check(exl3dense_dump_args(&a, &c) == RAD_E_SHAPE, "rows past the band's capacity refused");
    a.p = p;
    std::memcpy(t2, t, sizeof t);
    t2[EXL3DENSE_D_X].data = nullptr;
    a.t = t2;
    check(exl3dense_dump_args(&a, &c) == RAD_E_INVAL, "a null operand is refused");
    a.t = t;
    check(exl3dense_dump_args(&a, &c) == RAD_OK, "the good call still passes");
    unsetenv(EXL3DENSE_DUMP_ENV);
}

}  /* namespace */

int main() {
    run_host_row_case();
    if (failures) {
        std::printf("exl3dense_dump_host: FAIL (%d)\n", failures);
        return 1;
    }
    std::printf("exl3dense_dump_host: PASS\n");
    return 0;
}
