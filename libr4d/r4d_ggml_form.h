// r4d_ggml_form.h -- llama.cpp's Q8_0, Q4_K and Q6_K as libquant's ggml quantiser writes them
// (lq_ggml.cpp, encoding_of): the forms' numbers, their planes, the K their scales cover and how
// the layout stores them. Pure C++ (no HIP, no r4d.h) so the layout hooks (r4d_layout.cpp, section
// ggml), the kernels (r4d_ggml.h) and the selftest read one definition.
#pragma once
#include "rad_abi.h"
#include "r4d_args.h"
#include <cstdint>
#include <cstring>

namespace r4d_ggml {

// A form's number: the raw entries' `form` (r4d.h) and the kernels' template argument.
enum { Q8_0 = 0, Q4_K = 1, Q6_K = 2 };

// A weight element is code * (product of the scale chain) - (product of the minimum chain), each
// chain's planes in the order a selection names them.
//
// The stored b follows from the codes' width: a byte code at w8's slot, a narrower one's low four
// bits at w4's and each bit above them in a dword of its own. The stored b_scale is a record per
// (n-tile, rec_k of K, row) holding the bytes of the first n_rec scale planes in plane order, then
// every further scale plane as one stream in the records' order.
struct Form {
    const char* dtype;       // gemm_nt_q's
    int64_t     group;       // K per first-level scale
    int64_t     unit;        // the kernels' unit, K per scale load: a superblock, 64 at Q8_0
    int         n_planes;    // the codes, then the scale chain, then the minimum chain
    int         n_scale;     // the scale chain's planes
    const char* role[5];
    uint32_t    dt[5];
    int64_t     block[5];    // K per element
    const char* b_tag;       // the stored b's layout tag and dtype
    uint32_t    b_dt;
    const char* bs_tag;      // the stored b_scale's
    uint32_t    bs_dt;
    int64_t     rec_k;
    int         n_rec;
};

inline constexpr Form kForms[] = {
    { "q8_0a16", 32, 64, 2, 1, { "codes", "scale" }, { RAD_I8, RAD_F16 }, { 1, 32 },
      "r4d.q8_0.frag.g32", R4D_DT_W8_FRAG, "r4d.q8_0.s.g32", R4D_DT_W8_S, 32, 1 },
    { "q4_ka16", 32, 256, 5, 2, { "codes", "scale", "scale.1", "min", "min.1" },
      { RAD_U4, RAD_U6, RAD_F16, RAD_U6, RAD_F16 }, { 1, 32, 256, 32, 256 },
      "r4d.q4_k.frag.g32", R4D_DT_W4_FRAG, "r4d.q4_k.sb256", R4D_DT_KQ_SB, 256, 4 },
    { "q6_ka16", 16, 256, 3, 2, { "codes", "scale", "scale.1" }, { RAD_I6, RAD_I8, RAD_F16 },
      { 1, 16, 256 }, "r4d.q6_k.frag6.g16", R4D_DT_Q6_K_FRAG, "r4d.q6_k.sb256", R4D_DT_KQ_SB, 256,
      1 },
};

inline constexpr int kNumForms = (int)(sizeof kForms / sizeof kForms[0]);

// The form a row's `dtype` names, or -1.
inline int form_of(const char* dtype) {
    for (int f = 0; dtype && f < kNumForms; ++f)
        if (!std::strcmp(kForms[f].dtype, dtype)) return f;
    return -1;
}

// The form's unit, or 0 for anything else.
constexpr int unit(int form) { return form >= 0 && form < kNumForms ? (int)kForms[form].unit : 0; }

}  // namespace r4d_ggml
