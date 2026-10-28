/* rec_host_test.cpp -- the canonical plane <-> tile-stream record, against the independent
 * reference in exl3_decode.c.
 *
 * For every K the plugin serves (2..7): a random canonical plane, converted to the record and back
 * (lossless), and each record tile read through exl3_tile_symbols (MSB-first u32 words, one symbol
 * a trellis position) must give, at position p, the symbol the canonical plane holds at the tile's
 * (row, column) that exl3_pos_to_tile names. The device kernels read the record with the same
 * bit-field rule, so this is the contract they stand on.
 */
#include "exl3dense_rec.h"
#include "exl3_decode.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static int g_fail = 0;
static void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        ++g_fail;
    }
}

int main() {
    const int64_t rows = 256, cols = 384;   /* N, K: 16 x 24 tiles */
    uint64_t rng = 0x9E3779B97F4A7C15ull;
    auto next = [&]() { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng; };

    for (int bits = 2; bits <= 7; ++bits) {
        const int64_t rb = exl3_codes_row_bytes(cols, bits);
        std::vector<uint8_t> codes((size_t)(rows * rb));
        for (auto& b : codes) b = (uint8_t)next();
        /* a plane's row ends on a byte boundary; K*bits is a multiple of 8 here, so no pad bits */
        std::vector<uint32_t> rec((size_t)(exl3dense_record_bytes(rows, cols, bits) / 4));
        exl3dense_to_record(codes.data(), rb, rows, cols, bits, rec.data());

        std::vector<uint8_t> back(codes.size(), 0xAA);
        exl3dense_from_record(rec.data(), rows, cols, bits, back.data(), rb);
        check(back == codes, "record -> canonical is the identity round trip");

        const int64_t nt = rows / 16, kt = cols / 16;
        bool tiles_ok = true;
        for (int64_t tk = 0; tk < kt && tiles_ok; ++tk)
            for (int64_t tn = 0; tn < nt && tiles_ok; ++tn) {
                const uint32_t* w = rec.data() + (tk * nt + tn) * 8 * bits;
                /* exl3_tile_symbols takes 16*K little-endian u16 halves = the same bytes */
                uint8_t sym[EXL3_TILE_POS];
                exl3_tile_symbols((const uint16_t*)w, bits, sym);
                for (int p = 0; p < EXL3_TILE_POS; ++p) {
                    int r, c;
                    exl3_pos_to_tile(p, &r, &c);
                    const uint32_t want = exl3_codes_get(codes.data(), rb, bits, tn * 16 + c, tk * 16 + r);
                    /* the same bit-field rule the device decode uses */
                    const int b = p * bits, wi = b >> 5, sh = b & 31;
                    const uint64_t v = ((uint64_t)w[wi] << 32) | (wi + 1 < 8 * bits ? w[wi + 1] : 0u);
                    const uint32_t got = (uint32_t)(v >> (64 - sh - bits)) & ((1u << bits) - 1u);
                    if (sym[p] != want || got != want) { tiles_ok = false; break; }
                }
            }
        check(tiles_ok, "every record symbol equals the canonical plane's at its position");
        std::printf("K=%d  record %lld bytes  %s\n", bits, (long long)exl3dense_record_bytes(rows, cols, bits),
                    g_fail ? "FAIL" : "ok");
    }
    std::printf("%s\n", g_fail ? "rec_host_test FAILED" : "rec_host_test passed");
    return g_fail ? 1 : 0;
}
