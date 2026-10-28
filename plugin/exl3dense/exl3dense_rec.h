/* exl3dense_rec.h -- the canonical codes plane <-> exllamav3's tile-stream record (see the .cpp). */
#ifndef EXL3DENSE_REC_H
#define EXL3DENSE_REC_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* The record's size: tile (tk, tn) is 8*bits u32 words, tiles k-major (index tk * (rows/16) + tn). */
static inline int64_t exl3dense_record_bytes(int64_t rows, int64_t cols, int bits) {
    return rows * cols * bits / 8;
}

/* rows = N, cols = K, both multiples of 16. `codes` is the canonical plane, `row_bytes` apart. */
void exl3dense_to_record(const uint8_t* codes, int64_t row_bytes, int64_t rows, int64_t cols,
                         int bits, uint32_t* record);
void exl3dense_from_record(const uint32_t* record, int64_t rows, int64_t cols, int bits,
                           uint8_t* codes, int64_t row_bytes);

#ifdef __cplusplus
}
#endif

#endif
