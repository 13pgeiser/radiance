// r4d_gemm_iqr.hip -- gemm_nt_q over the IQR weights: family 0's kernels (r4d_gemm_iqr_body.h) and
// the rows' entry points and scratch hooks, which hand a call to its form's family unit.
#define R4D_IQR_FAM 0
#include "r4d_gemm_iqr_body.h"

extern "C" int64_t r4d_rad_gemm_iqr_m64_scratch(const RadArgs* a) {
    const long long M = r4d_geti_or(a, "M", 0), N = r4d_geti_or(a, "N", 0),
                    K = r4d_geti_or(a, "K", 0), sn = r4d_geti_or(a, "split_n", 0);
    if (M < 1 || N < 1 || K < 1 || M > 64) return 0;
    uint32_t ck = 0;
    const uint32_t k2 = r4d_8a8_narrow_ksplit((uint32_t)(sn > 0 ? sn : N), (uint32_t)K,
                                              (uint32_t)M, &ck, kIqrSplitWaves);
    /* The band's bound covers the GEMV's split at M <= 4 too. */
    const int64_t tile = k2 > 1 ? (int64_t)k2 * M * N * 4 : 0;
    const uint32_t kg = gemv_ksplit((uint32_t)N, (uint32_t)(K / kBlock));
    const int64_t gemv = kg > 1 ? (int64_t)kg * kGemvMaxM * N * 4 : 0;
    /* i8a8h32x2 / i8a8h32r4 on a form without small-M kernels run the prefill tile (m64_go) */
    const char* dt = r4d_gets(a, "dtype");
    const bool r4 = dt && (std::strcmp(dt, "i8a8h32r4") == 0 || std::strcmp(dt, "i8a8hr4") == 0);
    if (r4 || (dt && (std::strcmp(dt, "i8a8h32x2") == 0 || std::strcmp(dt, "i8a8hx2") == 0))) {
        Form f;
        f.scale = kE4m3Tensor;
        return std::max({ tile, gemv, (int64_t)tiled_scratch(f, N, K, r4) });
    }
    return std::max(tile, gemv);
}

/* The families' units (r4d_gemm_iqr_body.h): each builds its family's forms; the entry points
 * pick the family from the weight's form word. */
int r4d_iqr_m64_f0(const RadArgs*, RadStream);   int r4d_iqr_tiled_f0(const RadArgs*, RadStream);
int r4d_iqr_m64_f1(const RadArgs*, RadStream);   int r4d_iqr_tiled_f1(const RadArgs*, RadStream);
int r4d_iqr_m64_f2(const RadArgs*, RadStream);   int r4d_iqr_tiled_f2(const RadArgs*, RadStream);
int r4d_iqr_m64_f3(const RadArgs*, RadStream);   int r4d_iqr_tiled_f3(const RadArgs*, RadStream);
int r4d_iqr_m64_f4(const RadArgs*, RadStream);   int r4d_iqr_tiled_f4(const RadArgs*, RadStream);
int r4d_iqr_m64_f5(const RadArgs*, RadStream);   int r4d_iqr_tiled_f5(const RadArgs*, RadStream);
int r4d_iqr_m64_f6(const RadArgs*, RadStream);   int r4d_iqr_tiled_f6(const RadArgs*, RadStream);
static int (*const kIqrM64[])(const RadArgs*, RadStream) = {
    r4d_iqr_m64_f0, r4d_iqr_m64_f1, r4d_iqr_m64_f2, r4d_iqr_m64_f3, r4d_iqr_m64_f4, r4d_iqr_m64_f5, r4d_iqr_m64_f6 };
static int (*const kIqrTiled[])(const RadArgs*, RadStream) = {
    r4d_iqr_tiled_f0, r4d_iqr_tiled_f1, r4d_iqr_tiled_f2, r4d_iqr_tiled_f3, r4d_iqr_tiled_f4, r4d_iqr_tiled_f5,
    r4d_iqr_tiled_f6 };

/* The weight's family, from its form word (the dtype check is the family unit's). */
static int iqr_entry_family(const RadArgs* a) {
    const RadTensor* b = r4d_opt(a, 2);
    if (!b || !is_weight_dtype(b->dtype)) return -1;
    const int f = iqr_family_of(kernel_word(b->dtype & kWordMask));
    return f >= 0 && f < (int)(sizeof(kIqrM64) / sizeof(kIqrM64[0])) ? f : -1;
}

extern "C" int r4d_rad_gemm_iqr_m64(const RadArgs* a, RadStream s) {
    const int f = iqr_entry_family(a);
    if (f < 0) return R4D_NO(RAD_E_DTYPE);
    const int rc = kIqrM64[f](a, s);
    return rc == kIqrNotMine ? R4D_NO(RAD_E_UNSUPPORTED) : rc;
}

extern "C" int64_t r4d_rad_gemm_iqr_tiled_scratch(const RadArgs* a) {
    const long long N = r4d_geti_or(a, "N", 0), K = r4d_geti_or(a, "K", 0);
    if (N < 1 || K < 1) return 0;
    /* The scale part's size is the form's; the bound covers every form. */
    Form f;
    f.scale = kE4m3Tensor;
    const char* dt = r4d_gets(a, "dtype");
    return (int64_t)tiled_scratch(f, N, K, dt && (std::strcmp(dt, "i8a8h32r4") == 0 || std::strcmp(dt, "i8a8hr4") == 0));
}

extern "C" int r4d_rad_gemm_iqr_tiled(const RadArgs* a, RadStream s) {
    const int f = iqr_entry_family(a);
    if (f < 0) return R4D_NO(RAD_E_DTYPE);
    const int rc = kIqrTiled[f](a, s);
    return rc == kIqrNotMine ? R4D_NO(RAD_E_UNSUPPORTED) : rc;
}
