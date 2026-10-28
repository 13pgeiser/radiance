/* exl3dense_rec.cpp -- the canonical codes plane <-> exllamav3's tile-stream record.
 *
 * The container stores a weight's codes as radiance's canonical plane: [n, k] K-bit symbols, row
 * major, each row a bit stream starting on a byte (common/exl3_decode.h). A trellis decode wants
 * the other form: tile (tk, tn) of 16 x 16 weights as 8*K little-endian u32 words in trellis
 * position order, tiles k-major (tile index tk * (N/16) + tn). That is the "record"; converting is
 * lossless (every symbol sequence is a valid trellis), so the loader does it once, behind the disk
 * read, and the kernels stream tiles.
 *
 * Ported from radiance-exl3 (Dylan Johnston, Apache-2.0), kernels/exl3r4d/layout.c, to this
 * plugin's row strides; the K = 4 byte-shuffle and the any-K accumulator form are both there.
 */
#include "exl3dense_rec.h"

#include "exl3_decode.h"

#include <string.h>

static uint8_t swapnib(uint8_t b) { return (uint8_t)((b << 4) | (b >> 4)); }

static void k4_to_record(const uint8_t* codes, int64_t row_bytes, int64_t rows, int64_t cols,
                         uint32_t* record) {
    const int64_t nt = rows / 16, kt = cols / 16;
    for (int64_t tk = 0; tk < kt; ++tk)
        for (int64_t tn = 0; tn < nt; ++tn) {
            const uint8_t* R = codes + tn * 16 * row_bytes + tk * 8;
            uint32_t* w = record + (tk * nt + tn) * 32;
            for (int cc = 0; cc < 8; ++cc) {
                const uint8_t* a = R + cc * row_bytes;
                const uint8_t* b = R + (cc + 8) * row_bytes;
                for (int l = 0; l < 4; ++l)
                    w[4 * cc + l] = (uint32_t)swapnib(a[l]) << 24 | (uint32_t)swapnib(a[l + 4]) << 16 |
                                    (uint32_t)swapnib(b[l]) << 8 | (uint32_t)swapnib(b[l + 4]);
            }
        }
}

static void k4_from_record(const uint32_t* record, int64_t rows, int64_t cols, uint8_t* codes,
                           int64_t row_bytes) {
    const int64_t nt = rows / 16, kt = cols / 16;
    for (int64_t tk = 0; tk < kt; ++tk)
        for (int64_t tn = 0; tn < nt; ++tn) {
            uint8_t* R = codes + tn * 16 * row_bytes + tk * 8;
            const uint32_t* w = record + (tk * nt + tn) * 32;
            for (int cc = 0; cc < 8; ++cc) {
                uint8_t* a = R + cc * row_bytes;
                uint8_t* b = R + (cc + 8) * row_bytes;
                for (int l = 0; l < 4; ++l) {
                    const uint32_t x = w[4 * cc + l];
                    a[l] = swapnib((uint8_t)(x >> 24));
                    a[l + 4] = swapnib((uint8_t)(x >> 16));
                    b[l] = swapnib((uint8_t)(x >> 8));
                    b[l + 4] = swapnib((uint8_t)x);
                }
            }
        }
}

static void tile_order(int tr[256], int tc[256]) {
    for (int p = 0; p < 256; ++p) exl3_pos_to_tile(p, &tr[p], &tc[p]);
}

static void kx_to_record(const uint8_t* codes, int64_t row_bytes, int64_t rows, int64_t cols, int bits,
                         uint32_t* record) {
    int tr[256], tc[256];
    tile_order(tr, tc);
    const int64_t nt = rows / 16, kt = cols / 16, seg = 2 * bits;
    const uint32_t mask = (1u << bits) - 1u;
    for (int64_t tk = 0; tk < kt; ++tk)
        for (int64_t tn = 0; tn < nt; ++tn) {
            uint8_t sym[16][16];
            for (int c = 0; c < 16; ++c) {
                uint8_t b[18] = { 0 };
                memcpy(b, codes + (tn * 16 + c) * row_bytes + tk * seg, (size_t)seg);
                for (int r = 0; r < 16; ++r) {
                    const int o = r * bits;
                    sym[c][r] = (uint8_t)(((uint32_t)b[o >> 3] | (uint32_t)b[(o >> 3) + 1] << 8) >> (o & 7) & mask);
                }
            }
            uint32_t* w = record + (tk * nt + tn) * 8 * bits;
            uint64_t acc = 0;
            int nb = 0;
            for (int p = 0; p < 256; ++p) {
                acc = acc << bits | sym[tc[p]][tr[p]];
                nb += bits;
                if (nb >= 32) {
                    nb -= 32;
                    *w++ = (uint32_t)(acc >> nb);
                    acc &= (1ull << nb) - 1ull;
                }
            }
        }
}

static void kx_from_record(const uint32_t* record, int64_t rows, int64_t cols, int bits, uint8_t* codes,
                           int64_t row_bytes) {
    int tr[256], tc[256];
    tile_order(tr, tc);
    const int64_t nt = rows / 16, kt = cols / 16, seg = 2 * bits;
    const uint32_t mask = (1u << bits) - 1u;
    for (int64_t tk = 0; tk < kt; ++tk)
        for (int64_t tn = 0; tn < nt; ++tn) {
            uint8_t sym[16][16];
            const uint32_t* w = record + (tk * nt + tn) * 8 * bits;
            uint64_t acc = 0;
            int nb = 0;
            for (int p = 0; p < 256; ++p) {
                if (nb < bits) {
                    acc = acc << 32 | *w++;
                    nb += 32;
                }
                nb -= bits;
                sym[tc[p]][tr[p]] = (uint8_t)(acc >> nb & mask);
                acc &= (1ull << nb) - 1ull;
            }
            for (int c = 0; c < 16; ++c) {
                uint8_t b[18] = { 0 };
                for (int r = 0; r < 16; ++r) {
                    const int o = r * bits;
                    const uint32_t v = (uint32_t)sym[c][r] << (o & 7);
                    b[o >> 3] |= (uint8_t)v;
                    b[(o >> 3) + 1] |= (uint8_t)(v >> 8);
                }
                memcpy(codes + (tn * 16 + c) * row_bytes + tk * seg, b, (size_t)seg);
            }
        }
}

extern "C" void exl3dense_to_record(const uint8_t* codes, int64_t row_bytes, int64_t rows,
                                    int64_t cols, int bits, uint32_t* record) {
    if (bits == 4) k4_to_record(codes, row_bytes, rows, cols, record);
    else           kx_to_record(codes, row_bytes, rows, cols, bits, record);
}

extern "C" void exl3dense_from_record(const uint32_t* record, int64_t rows, int64_t cols, int bits,
                                      uint8_t* codes, int64_t row_bytes) {
    if (bits == 4) k4_from_record(record, rows, cols, codes, row_bytes);
    else           kx_from_record(record, rows, cols, bits, codes, row_bytes);
}
