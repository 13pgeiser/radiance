// r4d_ggml_rows.h -- stored row of a llama.cpp vocabulary table: the planes of a Q8_0, Q4_K or Q6_K
// token embedding (and, read the same way, an output head), one vocabulary row after the other.
// Pure C++ (no HIP, no r4d.h) so the layout hook (r4d_layout.cpp, section ggml) and the kernels
// (r4d_ggml_vocab_bf16.hip) derive the row from one definition, as r4d_fp8_lm.h does for the fp8
// head.
//
// A reader of a vocabulary row takes it whole: a gather copies one row out, a head runs a dot over
// every row in order. Neither wants the 16-row tiles and the fragment order of r4d_ggml.h's GEMM
// weight, and a tile-major store would tie both to that private arrangement. So a row is the
// plane rows of one table row, one segment each in the form's plane order (r4d_ggml_form.h), every
// segment a whole number of bytes and the planes' own bits unchanged, then padded to 16 bytes:
// K + K/16 bytes at Q8_0, 9K/16 at Q4_K, 105K/128 at Q6_K before the pad. Relayout and unrelayout
// are a copy of each plane's row.
#pragma once
#include "r4d_args.h"
#include "r4d_ggml_form.h"
#include <cstdint>

namespace r4d_ggml_rows {

// The geometry is spelled out rather than read off r4d_ggml::kForms: the kernels evaluate it, and
// the layout hook holds every plane to both.

// K per block: Q8_0's 32, the K-quants' superblock.
constexpr int64_t block(int form) { return form == r4d_ggml::Q8_0 ? 32 : 256; }

// Codes, then one segment per scale and minimum plane.
constexpr int segs(int form) { return form == r4d_ggml::Q8_0 ? 2 : form == r4d_ggml::Q4_K ? 5 : 3; }

// Bits per element of segment s, and the K one element covers.
constexpr int seg_bits(int form, int s) {
    return form == r4d_ggml::Q8_0 ? (s == 0 ? 8 : 16)
         : form == r4d_ggml::Q4_K ? (s == 0 ? 4 : s % 2 == 1 ? 6 : 16)
                                  : (s == 0 ? 6 : s == 1 ? 8 : 16);
}
constexpr int seg_k(int form, int s) {
    return s == 0 ? 1
         : form == r4d_ggml::Q8_0 ? 32
         : form == r4d_ggml::Q4_K ? (s % 2 == 1 ? 32 : 256)
                                  : (s == 1 ? 16 : 256);
}

// Bytes of segment s of a row of K, and where it starts.
constexpr int64_t seg_bytes(int form, int s, int64_t K) {
    return K / seg_k(form, s) * seg_bits(form, s) / 8;
}
constexpr int64_t seg_off(int form, int s, int64_t K) {
    int64_t off = 0;
    for (int i = 0; i < s; ++i) off += seg_bytes(form, i, K);
    return off;
}

// Bytes one stored row occupies: the segments, then the pad to 16. Every reader's row starts on a
// multiple of 16 from the table's base.
constexpr int64_t row_bytes(int form, int64_t K) {
    return (seg_off(form, segs(form), K) + 15) & ~(int64_t)15;
}

// The layout's dtype names the form, since a reader's `dtype` parameter is its activation's.
constexpr uint32_t kDtype[] = { R4D_DT_Q8_0_ROW, R4D_DT_Q4_K_ROW, R4D_DT_Q6_K_ROW };
static_assert(sizeof kDtype / sizeof kDtype[0] == r4d_ggml::kNumForms, "a dtype for every form");
inline uint32_t dtype_of(int form) { return kDtype[form]; }
inline int form_of(uint32_t dtype) {
    for (int f = 0; f < r4d_ggml::kNumForms; ++f)
        if (kDtype[f] == dtype) return f;
    return -1;
}

}  // namespace r4d_ggml_rows
