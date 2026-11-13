// r4d_gemm_nvfp4a16.hip -- the NVFP4 (W4A16) row: the checkpoint's own planes, read in place.
//
// The weight is ModelOpt NVFP4 as the container stores it: e2m1 codes [N, K/2] (the even k in
// the low nibble), an e4m3 block scale per 16 of K [N, K/16], and one f32 global per tensor in
// b_ref. There is no fragment order and no relayout, so the row carries no layout hooks
// (stored as is). The global is a device scalar: the kernel loads it, and no host read of it
// happens, because a device-to-host copy would sync every call and break graph capture.
//
// Bands: the decode band M <= 64 is r4d_nvfp4a16_kernels.hip's full-line bf16 WMMA (one launch up
// to 32 rows, two above; no scratch); M > 64 dequants to bf16 in the op's scratch
// (r4d_nvfp4_dequant_bf16, one bf16 rounding per weight) and runs the existing bf16 gemm_nt
// (r4d_gemm_bf16_nt_m64, r4d_gemm_bf16_nt_tiled). K must be a multiple of 256 (the kernel's
// 256-k unit) and N of 16 (its column tile); the group is 16, fixed by the format.
#include "r4d.h"
#include "r4d_gemm_args.h"
#include "r4d_bf16_gemm_rows.h"
#include <hip/hip_bf16.h>

#include <cstddef>
#include <cstdint>

namespace r4d {
void r4d_nvfp4_gemv(const uint8_t* codes, const uint8_t* scale_e4m3, const float* global,
                    const __hip_bfloat16* x, __hip_bfloat16* y, int M, int N, int K, hipStream_t s);
void r4d_nvfp4_dequant_bf16(const uint8_t* codes, const uint8_t* scale_e4m3, const float* global,
                            __hip_bfloat16* w, int N, int K, hipStream_t s);
}  // namespace r4d
/* The decode band: M <= 64. Past that the entry dequants and runs the bf16 gemm_nt, so the
 * row's constraint carries the whole M band and this names the native kernel's edge. */
extern "C" int r4d_gemm_nvfp4a16_max_m(void) { return 64; }

extern "C" int r4d_rad_gemm_nvfp4a16(const RadArgs* a, RadStream s) {
    GemmOps g;
    int rc = gemm_ops(a, &g, /*quantised=*/1, /*parts=*/0);
    if (rc != RAD_OK) return rc;
    if (!g.bref) return R4D_NO(RAD_E_INVAL);                 /* the f32 global */
    if (g.K < 256 || g.K % 256 || g.N % 16) return R4D_NO(RAD_E_SHAPE);   /* the kernel's unit and tile */
    const uint8_t*       codes  = (const uint8_t*)(uintptr_t)r4d_addr(g.b);
    const uint8_t*       scale  = (const uint8_t*)(uintptr_t)r4d_addr(g.bscale);
    const float*         global = (const float*)(uintptr_t)r4d_addr(g.bref);

    const __hip_bfloat16* x     = (const __hip_bfloat16*)(uintptr_t)r4d_addr(g.a);
    __hip_bfloat16*       y     = (__hip_bfloat16*)(uintptr_t)r4d_addr(g.y);
    if (g.M <= r4d_gemm_nvfp4a16_max_m()) {
        r4d::r4d_nvfp4_gemv(codes, scale, global, x, y, (int)g.M, (int)g.N, (int)g.K, (hipStream_t)s);
        return RAD_OK;
    }
    /* Prefill: the dequant fills the scratch, the bf16 gemm_nt reads it as its weight. */
    const int64_t need = g.N * g.K * 2;
    if (!a->scratch || a->scratch_bytes < need) return R4D_NO(RAD_E_SCRATCH);
    __hip_bfloat16* w = (__hip_bfloat16*)a->scratch;
    r4d::r4d_nvfp4_dequant_bf16(codes, scale, global, w, (int)g.N, (int)g.K, (hipStream_t)s);
    if ((int64_t)g.N * g.K >= (1ll << 32) || g.N > INT32_MAX) return R4D_NO(RAD_E_SHAPE);
    Cfg c;
    rc = cfg_for(a, g.K, g.M, 16, BR_FLAT, &c, (g.N + 15) / 16);  /* the bf16 rows' split rule */
    if (rc != RAD_OK) return rc;
    if (!r4d_bf16_gemm_chunk_rows(g.M, g.N, g.K, 64, 64)) return R4D_NO(RAD_E_SHAPE);
    const int tile = r4d_gemm_bf16_nt_tiled_arm((int)g.M, (int)g.N);
    const int e = r4d_gemm_bf16_nt_tiled(r4d_addr(g.a), (long)(uintptr_t)w, r4d_addr(g.y),
                                         (int)g.M, (int)g.K, (int)g.N, c.sk, tile,
                                         (long)(uintptr_t)s);
    if (e) return R4D_NO(e < 0 ? RAD_E_SHAPE : RAD_E_DEVICE);
    return RAD_OK;
}

/* The prefill band's dequant buffer; the decode band needs none. */
extern "C" int64_t r4d_rad_gemm_nvfp4a16_scratch(const RadArgs* a) {
    const long long M = r4d_geti_or(a, "M", 0), N = r4d_geti_or(a, "N", 0);
    const long long K = r4d_geti_or(a, "K", 0);
    if (M < 1 || N < 1 || K < 1) return 0;
    return M > 64 ? (int64_t)(N * K * 2) : 0;
}
