/* vector_test.cpp -- WS-A's real 128x128 EXL3 blocks against the host oracle.
 *
 * The vector directory is read-only and outside this worktree. Each block ships the canonical
 * codes plane, suh, svh and the authoritative oracle_bf16.bin (exl3_decode_rows + one RNE
 * conversion); this test feeds the same planes to exl3dense_decode_host and requires bit equality.
 */
#include "exl3dense.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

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
    if (n < 0) {
        std::fclose(f);
        std::printf("FAIL: cannot size %s\n", path.c_str());
        std::exit(2);
    }
    b.resize((size_t)n);
    if (n && std::fread(b.data(), 1, (size_t)n, f) != (size_t)n) {
        std::fclose(f);
        std::printf("FAIL: short read %s\n", path.c_str());
        std::exit(2);
    }
    std::fclose(f);
    return b;
}

int one(const std::string& dir, const char* id, int bits) {
    const std::string base = dir + "/" + id + "/";
    const std::vector<uint8_t> codes = read_file(base + "codes.bin");
    const std::vector<uint8_t> suhb = read_file(base + "suh.bin");
    const std::vector<uint8_t> svhb = read_file(base + "svh.bin");
    const std::vector<uint8_t> wantb = read_file(base + "oracle_bf16.bin");
    if (codes.size() != (size_t)(128 * ((128 * bits) / 8)) || suhb.size() != 256 || svhb.size() != 256 ||
        wantb.size() != (size_t)(128 * 128 * 2)) {
        std::printf("FAIL: %s has unexpected file sizes\n", id);
        return 1;
    }
    std::vector<uint16_t> suh(128), svh(128), got(128 * 128), want(128 * 128);
    std::memcpy(suh.data(), suhb.data(), suhb.size());
    std::memcpy(svh.data(), svhb.data(), svhb.size());
    std::memcpy(want.data(), wantb.data(), wantb.size());

    Exl3DenseCall c{};
    c.codes = codes.data();
    c.codes_row_bytes = (128 * bits) / 8;
    c.suh = suh.data();
    c.svh = svh.data();
    c.N = 128;
    c.K = 128;
    c.bits = bits;
    c.codebook = EXL3_CB_MUL1;
    c.y = got.data();
    std::vector<float> blk(128 * 128);
    const int rc = exl3dense_decode_host(&c, blk.data());
    if (rc != RAD_OK) {
        std::printf("FAIL: %s decode_host -> %d\n", id, rc);
        return 1;
    }
    int mism = 0;
    for (size_t i = 0; i < got.size(); ++i) mism += got[i] != want[i];
    std::printf("%s K=%d real block: %s (%d/%zu bf16 mismatches)\n", id, bits,
                mism ? "FAIL" : "ok", mism, got.size());
    return mism ? 1 : 0;
}

}  /* namespace */

int main(int argc, char** argv) {
    if (argc != 2) {
        std::printf("usage: %s VECTOR_DIR\n", argv[0]);
        return 2;
    }
    int bad = 0;
    bad += one(argv[1], "k3", 3);
    bad += one(argv[1], "k4", 4);
    bad += one(argv[1], "k5", 5);
    bad += one(argv[1], "k6", 6);
    std::printf("exl3dense_vectors: %s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}
