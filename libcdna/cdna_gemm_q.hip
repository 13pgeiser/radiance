/* cdna_gemm_q.hip -- quantised GEMMs (`gemm_nt_q`) for AMD CDNA1 (gfx908, Instinct MI100, Wave64):
 *
 *   1. `i8a8` and `i8a8h` (group 128 or 256):
 *      Uses CDNA1's native `__builtin_amdgcn_mfma_i32_16x16x16i8`.
 *      Hardware Wave64 layout (r = lane & 15, g = lane >> 4 in 0..3):
 *        - A fragment (int32_t): 4 int8 at row m = r, cols k = 4*g + 0..3
 *        - B fragment (int32_t): 4 int8 at col n = r, cols k = 4*g + 0..3
 *        - C/D accum  (v4int)  : 4 int32 at col n = r, rows m = 4*g + 0..3
 *      Reads weights in standard row-major stored order with zero permutation.
 *
 *   2. `w4a16_asym` (group 128, M >= 1):
 *      Uses CDNA1's native `__builtin_amdgcn_mfma_f32_16x16x16f16`.
 *      Each lane loads 2 bytes (4 unsigned nibbles) of canonical row-major `u4` weight at
 *      `k + 4*g`, subtracts the group's integer zero point, converts to `v4half`, and runs
 *      `mfma_f16` against the `f16` activation fragment.
 *
 *   3. `w4a8i8_asym` (group 128, M >= 1):
 *      Uses CDNA1's native `__builtin_amdgcn_mfma_i32_16x16x16i8`.
 *      Each lane loads 2 bytes (4 unsigned nibbles) of canonical row-major `u4` weight at
 *      `k + 4*g`, subtracts the group's integer zero point in int8, packs 4 int8 into an `int32_t`
 *      B fragment, and runs `mfma_i8` against `quant_act_i8g`'s row-major `int8` activation.
 *      Both `w4a16_asym` and `w4a8i8_asym` share `cdna_layout_gemm_nt_q_w4` (`rad_planes_layout`
 *      on operand 3 for the joined `(scale, zero)` view and canonical `[N, K/2]` `u4` codes on
 *      operand 2), so Gemma 4's decode and prefill GEMMs share the exact same weight handles.
 *
 *   4. `fp8a16` (M <= 8) and `fp8a8` (m16 and tiled, group 128):
 *      Uses `mfma_f32_16x16x16f16` (and Wave64 dot2 for M=1..8 matvec) reading canonical E4M3
 *      codes and {128, 128} bf16 block scales.
 */

#include <hip/hip_runtime.h>
#include <cstring>
#include <stdint.h>

#include "cdna_plugin.h"
#include "cdna_common.h"
#include "cdna_codecs.h"
#include "cdna_fp8_dequant.h"
#include "cdna_args.h"
#include "cdna_launch.h"
#include "rad_planes.h"

namespace {

enum : int {
    kBlock = 256,
    kWaves = kBlock / kWave   /* 4 waves of 64 per block */
};

/* ---- scale + zero reader for joined `rad.planes` or plain scale tensor ---------------------- */
struct WScaleZero {
    const uint8_t* joined_base;
    const uint8_t* scale;
    const uint8_t* scale2;
    const uint8_t* zero;
    long long s_row_bytes;
    long long s2_row_bytes;
    long long z_row_bytes;
    int sdt;          /* -1 u8, 0 bf16, 1 f16, 2 f32 */
    int s2dt;         /* 0 bf16, 1 f16, 2 f32 */
    int zdt;          /* -4 u4, -3 u2, -2 i8, -1 u8, 0 bf16, 1 f16, 2 f32 */
    int s_row_shift;  /* 0 for per-row (block[0]==1), 7 for 128-row blocks */
    int s_col_shift;  /* 7 for group 128, 8 for group 256 */
};

__device__ __forceinline__ bool dev_role_eq(const char* a, const char* b)
{
    for (int i = 0; i < RAD_ENC_STR; ++i) {
        if (a[i] != b[i]) return false;
        if (a[i] == '\0') return true;
    }
    return true;
}

__device__ __forceinline__ void ws_resolve_dev(WScaleZero& ws)
{
    if (!ws.joined_base) return;
    const uint8_t* base = ws.joined_base;
    const RadPlanesHeader* ph = (const RadPlanesHeader*)base;
    if (ph->magic != RAD_PLANES_MAGIC || ph->n_planes < 1 || ph->n_planes > RAD_ENC_MAX_PLANES)
        return;
    const RadPlanesEntry* entries = (const RadPlanesEntry*)(base + sizeof(RadPlanesHeader));
    for (int i = 0; i < ph->n_planes; ++i) {
        const RadPlanesEntry& e = entries[i];
        const uint8_t* ptr = base + e.offset;
        if (dev_role_eq(e.role, "scale")) {
            ws.scale       = ptr;
            ws.s_row_bytes = e.row_bytes;
            ws.s_row_shift = (e.block[0] == 128) ? 7 : 0;
            if      (e.dtype == RAD_U8)   ws.sdt = -1;
            else if (e.dtype == RAD_BF16) ws.sdt = 0;
            else if (e.dtype == RAD_F16)  ws.sdt = 1;
            else                          ws.sdt = 2;
        } else if (dev_role_eq(e.role, "scale.1")) {
            ws.scale2       = ptr;
            ws.s2_row_bytes = e.row_bytes;
            if      (e.dtype == RAD_BF16) ws.s2dt = 0;
            else if (e.dtype == RAD_F16)  ws.s2dt = 1;
            else                          ws.s2dt = 2;
        } else if (dev_role_eq(e.role, "zero")) {
            ws.zero        = ptr;
            ws.z_row_bytes = e.row_bytes;
            if      (e.dtype == RAD_U8)   ws.zdt = -1;
            else if (e.dtype == RAD_I8)   ws.zdt = -2;
            else if (e.dtype == RAD_U2)   ws.zdt = -3;
            else if (e.dtype == RAD_U4)   ws.zdt = -4;
            else if (e.dtype == RAD_BF16) ws.zdt = 0;
            else if (e.dtype == RAD_F16)  ws.zdt = 1;
            else                          ws.zdt = 2;
        }
    }
}

__device__ __forceinline__ float ws_scale_at(const WScaleZero& ws, int n, int g)
{
    if (ws.sdt == -1) {
        const float s1 = (float)ws.scale[(long long)(n >> ws.s_row_shift) * ws.s_row_bytes + g];
        if (!ws.scale2) return s1;
        const uint8_t* p2 = ws.scale2 + (long long)n * ws.s2_row_bytes;
        float s2;
        if (ws.s2dt == 2) { __builtin_memcpy(&s2, p2, 4); }
        else {
            const uint16_t u2 = *(const uint16_t*)p2;
            s2 = (ws.s2dt == 1) ? f16_to_f32(u2) : bf16_to_f32(u2);
        }
        return s1 * s2;
    }
    const uint8_t* p = ws.scale + (long long)(n >> ws.s_row_shift) * ws.s_row_bytes
                     + (long long)g * (ws.sdt == 2 ? 4 : 2);
    if (ws.sdt == 2) { float f; __builtin_memcpy(&f, p, 4); return f; }
    const uint16_t u = *(const uint16_t*)p;
    return ws.sdt == 1 ? f16_to_f32(u) : bf16_to_f32(u);
}

__device__ __forceinline__ int ws_zero_at(const WScaleZero& ws, int n, int g)
{
    if (!ws.zero) return 0;
    const uint8_t* row = ws.zero + (long long)(n >> ws.s_row_shift) * ws.z_row_bytes;
    if (ws.zdt == -3) return (int)((row[g >> 2] >> ((g & 3) * 2)) & 0x03u);
    if (ws.zdt == -4) return (int)((row[g >> 1] >> ((g & 1) * 4)) & 0x0fu);
    const int elem_b = (ws.zdt == 2) ? 4 : (ws.zdt >= 0 ? 2 : 1);
    const uint8_t* p = row + (long long)g * elem_b;
    if (ws.zdt == -1) return (int)(*p);
    if (ws.zdt == -2) return (int)(int8_t)(*p);
    if (ws.zdt == 2)  { float f; __builtin_memcpy(&f, p, 4); return (int)__builtin_rint(f); }
    const uint16_t u = *(const uint16_t*)p;
    const float f = (ws.zdt == 1) ? f16_to_f32(u) : bf16_to_f32(u);
    return (int)__builtin_rint(f);
}

/* ===================================================================== 1. i8a8 / i8a8h MFMA & sdot4 GEMM */
template <int GROUP, int MT>
__global__ void __launch_bounds__(kBlock)
gemm_i8a8_gemv_kernel(const int8_t* __restrict__ A, const float* __restrict__ Ascale,
                      const int8_t* __restrict__ B, WScaleZero ws,
                      uint16_t* __restrict__ Y, int M, int N, int K,
                      long long lda, long long ldas, long long ldb, long long ldy)
{
    /* 16 lanes in each DPP row (klane = 0..15) collaborate on ONE output column `n`:
     *   - For GROUP=128: each lane reads 8 int8 bytes (uint2) at `grp*128 + klane*8`, so 16 lanes
     *     read the 128-byte group of B in one coalesced transaction.
     *   - For GROUP=256: each lane reads two 8-byte chunks (`klane*8` and `128 + klane*8`), so 16
     *     lanes read the 256-byte group of B in two coalesced 128-byte transactions.
     *   - `sdot4_i8` (`v_dot4_i32_i8`) computes the exact integer group sum for all `MT` rows from
     *     that single B load, scales it by `a_sc * b_sc` and reduces once by `cdna_xor_sum<16>`. */
    const int lane   = (int)threadIdx.x & (kWave - 1);
    const int wid    = (int)threadIdx.x / kWave;
    const int subrow = lane >> 4;          /* 0..3 within wave */
    const int klane  = lane & 15;          /* 0..15 within 128-K chunk */
    const int n      = (int)blockIdx.x * 16 + wid * 4 + subrow;
    if (n >= N) return;
    ws_resolve_dev(ws);

    const int8_t* brow = B + (long long)n * ldb;
    const int ng = K / GROUP;
    constexpr int PASSES = GROUP / 128;

    float acc[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    for (int grp = 0; grp < ng; ++grp) {
        const int k_base = grp * GROUP;
        const float b_sc = ws_scale_at(ws, n, grp);
        int32_t g_acc[MT];
#pragma unroll
        for (int m = 0; m < MT; ++m) g_acc[m] = 0;

#pragma unroll
        for (int p = 0; p < PASSES; ++p) {
            const int k = k_base + p * 128 + klane * 8;
            const uint2 bv = *(const uint2*)(brow + k);
#pragma unroll
            for (int m = 0; m < MT; ++m) {
                if (m < M) {
                    const uint2 av = *(const uint2*)(A + (long long)m * lda + k);
                    int32_t s = sdot4_i8(av.x, bv.x, g_acc[m]);
                    g_acc[m]  = sdot4_i8(av.y, bv.y, s);
                }
            }
        }

#pragma unroll
        for (int m = 0; m < MT; ++m) {
            if (m < M) {
                const float a_sc = Ascale[(long long)m * ldas + grp];
                acc[m] += (float)g_acc[m] * (a_sc * b_sc);
            }
        }
    }

#pragma unroll
    for (int m = 0; m < MT; ++m) {
        if (m < M) {
            const float v = cdna_xor_sum<16>(acc[m]);
            if (klane == 0)
                Y[(long long)m * ldy + n] = f32_to_bf16(v);
        }
    }
}

template <int GROUP>
__global__ void __launch_bounds__(kBlock)
gemm_i8a8_skinny_mfma_kernel(const int8_t* __restrict__ A, const float* __restrict__ Ascale,
                             const int8_t* __restrict__ B, WScaleZero ws,
                             uint16_t* __restrict__ Y, int M, int N, int K,
                             long long lda, long long ldas, long long ldb, long long ldy)
{
    const int lane = (int)threadIdx.x & (kWave - 1);
    const int wid  = (int)threadIdx.x / kWave;
    const int r    = lane & 15;
    const int g    = lane >> 4;   /* 0..3 */

    const int m0 = (int)blockIdx.y * 16;
    const int n0 = (int)blockIdx.x * 64 + wid * 16;
    const int m_a = m0 + r;
    const int n_b = n0 + r;
    ws_resolve_dev(ws);

    v4float acc = {0.0f, 0.0f, 0.0f, 0.0f};
    const int ng = K / GROUP;

    for (int grp = 0; grp < ng; ++grp) {
        const int k_base = grp * GROUP;
        v4int g_acc = {0, 0, 0, 0};

#pragma unroll
        for (int ks = 0; ks < GROUP; ks += 16) {
            const int k = k_base + ks + 4 * g;
            int a_frag = 0;
            if (m_a < M)
                __builtin_memcpy(&a_frag, A + (long long)m_a * lda + k, 4);
            int b_frag = 0;
            if (n_b < N)
                __builtin_memcpy(&b_frag, B + (long long)n_b * ldb + k, 4);
            g_acc = mfma_i8(a_frag, b_frag, g_acc);
        }

        const float b_sc = (n_b < N) ? ws_scale_at(ws, n_b, grp) : 0.0f;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int m_out = m0 + 4 * g + e;
            const float a_sc = (m_out < M) ? Ascale[(long long)m_out * ldas + grp] : 0.0f;
            acc[e] = acc[e] + (float)g_acc[e] * (a_sc * b_sc);
        }
    }

    if (n_b < N) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int m_out = m0 + 4 * g + e;
            if (m_out < M)
                Y[(long long)m_out * ldy + n_b] = f32_to_bf16(acc[e]);
        }
    }
}

template <int GROUP>
__global__ void __launch_bounds__(kBlock)
gemm_i8a8_tiled_mfma_kernel(const int8_t* __restrict__ A, const float* __restrict__ Ascale,
                            const int8_t* __restrict__ B, WScaleZero ws,
                            uint16_t* __restrict__ Y, int M, int N, int K,
                            long long lda, long long ldas, long long ldb, long long ldy)
{
    /* 4 waves arranged 2x2: each wave computes 2 M-tiles (32 rows) x 2 N-tiles (32 cols),
     * so the block computes 64 M-rows x 64 N-cols. */
    const int lane = (int)threadIdx.x & (kWave - 1);
    const int wid  = (int)threadIdx.x / kWave;
    const int wm   = wid >> 1;    /* 0..1 */
    const int wn   = wid & 1;     /* 0..1 */
    const int r    = lane & 15;
    const int g    = lane >> 4;   /* 0..3 */

    const int m0 = (int)blockIdx.y * 64 + wm * 32;
    const int n0 = (int)blockIdx.x * 64 + wn * 32;
    ws_resolve_dev(ws);

    v4float acc[2][2];
#pragma unroll
    for (int tm = 0; tm < 2; ++tm)
#pragma unroll
        for (int tn = 0; tn < 2; ++tn)
            acc[tm][tn] = {0.0f, 0.0f, 0.0f, 0.0f};

    const int ng = K / GROUP;
    for (int grp = 0; grp < ng; ++grp) {
        const int k_base = grp * GROUP;
        v4int g_acc[2][2];
#pragma unroll
        for (int tm = 0; tm < 2; ++tm)
#pragma unroll
            for (int tn = 0; tn < 2; ++tn)
                g_acc[tm][tn] = {0, 0, 0, 0};

#pragma unroll
        for (int ks = 0; ks < GROUP; ks += 16) {
            const int k = k_base + ks + 4 * g;
            int a_frag[2], b_frag[2];
#pragma unroll
            for (int tm = 0; tm < 2; ++tm) {
                const int m_a = m0 + tm * 16 + r;
                a_frag[tm] = 0;
                if (m_a < M) __builtin_memcpy(&a_frag[tm], A + (long long)m_a * lda + k, 4);
            }
#pragma unroll
            for (int tn = 0; tn < 2; ++tn) {
                const int n_b = n0 + tn * 16 + r;
                b_frag[tn] = 0;
                if (n_b < N) __builtin_memcpy(&b_frag[tn], B + (long long)n_b * ldb + k, 4);
            }
#pragma unroll
            for (int tm = 0; tm < 2; ++tm)
#pragma unroll
                for (int tn = 0; tn < 2; ++tn)
                    g_acc[tm][tn] = mfma_i8(a_frag[tm], b_frag[tn], g_acc[tm][tn]);
        }

        float b_sc[2];
#pragma unroll
        for (int tn = 0; tn < 2; ++tn) {
            const int n_b = n0 + tn * 16 + r;
            b_sc[tn] = (n_b < N) ? ws_scale_at(ws, n_b, grp) : 0.0f;
        }
#pragma unroll
        for (int tm = 0; tm < 2; ++tm) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int m_out = m0 + tm * 16 + 4 * g + e;
                const float a_sc = (m_out < M) ? Ascale[(long long)m_out * ldas + grp] : 0.0f;
#pragma unroll
                for (int tn = 0; tn < 2; ++tn)
                    acc[tm][tn][e] = acc[tm][tn][e] + (float)g_acc[tm][tn][e] * (a_sc * b_sc[tn]);
            }
        }
    }

#pragma unroll
    for (int tm = 0; tm < 2; ++tm) {
#pragma unroll
        for (int tn = 0; tn < 2; ++tn) {
            const int n_b = n0 + tn * 16 + r;
            if (n_b < N) {
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int m_out = m0 + tm * 16 + 4 * g + e;
                    if (m_out < M)
                        Y[(long long)m_out * ldy + n_b] = f32_to_bf16(acc[tm][tn][e]);
                }
            }
        }
    }
}

/* ===================================================================== 2. w4a16_asym MFMA GEMM
 *
 * Each lane loads 2 bytes (4 unsigned nibbles) of u4 weight at row `n_b` and column `k + 4*g`:
 *   byte 0 has nibbles for k + 4*g + 0 (low) and k + 4*g + 1 (high)
 *   byte 1 has nibbles for k + 4*g + 2 (low) and k + 4*g + 3 (high)
 * Subtracts integer zero point `z`, converts to `v4half`, and runs `mfma_f16` against the 4 f16
 * activations at row `m_a` and columns `k + 4*g + 0..3`.
 */
__device__ __forceinline__ v4half unpack_u4x4_f16(uint16_t packed4, int z)
{
    v4half r;
    r[0] = (_Float16)((int)( packed4        & 0x0fu) - z);
    r[1] = (_Float16)((int)((packed4 >>  4) & 0x0fu) - z);
    r[2] = (_Float16)((int)((packed4 >>  8) & 0x0fu) - z);
    r[3] = (_Float16)((int)((packed4 >> 12) & 0x0fu) - z);
    return r;
}

template <int GROUP, bool A_IS_BF16>
__global__ void __launch_bounds__(kBlock)
gemm_w4a16_mfma_kernel(const uint16_t* __restrict__ A, const uint8_t* __restrict__ B_u4,
                       WScaleZero ws, uint16_t* __restrict__ Y,
                       int M, int N, int K, long long lda, long long ldb_bytes, long long ldy)
{
    /* 4 waves arranged 2x2: each wave computes 2 M-tiles (32 rows) x 2 N-tiles (32 cols),
     * so the block computes 64 M-rows x 64 N-cols with 2x2 A/B register reuse. */
    const int lane = (int)threadIdx.x & (kWave - 1);
    const int wid  = (int)threadIdx.x / kWave;
    const int wm   = wid >> 1;    /* 0..1 */
    const int wn   = wid & 1;     /* 0..1 */
    const int r    = lane & 15;
    const int g    = lane >> 4;   /* 0..3 */

    const int m0 = (int)blockIdx.y * 64 + wm * 32;
    const int n0 = (int)blockIdx.x * 64 + wn * 32;
    ws_resolve_dev(ws);

    v4float acc[2][2];
#pragma unroll
    for (int tm = 0; tm < 2; ++tm)
#pragma unroll
        for (int tn = 0; tn < 2; ++tn)
            acc[tm][tn] = {0.0f, 0.0f, 0.0f, 0.0f};

    const int ng = K / GROUP;
    for (int grp = 0; grp < ng; ++grp) {
        const int k_base = grp * GROUP;
        int z[2];
        float b_sc[2];
#pragma unroll
        for (int tn = 0; tn < 2; ++tn) {
            const int n_b = n0 + tn * 16 + r;
            z[tn]    = (n_b < N) ? ws_zero_at(ws, n_b, grp) : 0;
            b_sc[tn] = (n_b < N) ? ws_scale_at(ws, n_b, grp) : 0.0f;
        }

        v4float g_acc[2][2];
#pragma unroll
        for (int tm = 0; tm < 2; ++tm)
#pragma unroll
            for (int tn = 0; tn < 2; ++tn)
                g_acc[tm][tn] = {0.0f, 0.0f, 0.0f, 0.0f};

#pragma unroll
        for (int ks = 0; ks < GROUP; ks += 16) {
            const int k = k_base + ks + 4 * g;
            v4half a_frag[2], b_frag[2];
#pragma unroll
            for (int tm = 0; tm < 2; ++tm) {
                const int m_a = m0 + tm * 16 + r;
                a_frag[tm] = {(_Float16)0, (_Float16)0, (_Float16)0, (_Float16)0};
                if (m_a < M) {
                    if constexpr (A_IS_BF16) {
                        const uint16_t* ap = A + (long long)m_a * lda + k;
#pragma unroll
                        for (int e = 0; e < 4; ++e) a_frag[tm][e] = (_Float16)bf16_to_f32(ap[e]);
                    } else {
                        __builtin_memcpy(&a_frag[tm], A + (long long)m_a * lda + k, 8);
                    }
                }
            }
#pragma unroll
            for (int tn = 0; tn < 2; ++tn) {
                const int n_b = n0 + tn * 16 + r;
                b_frag[tn] = {(_Float16)0, (_Float16)0, (_Float16)0, (_Float16)0};
                if (n_b < N) {
                    uint16_t raw = 0;
                    __builtin_memcpy(&raw, B_u4 + (long long)n_b * ldb_bytes + (k >> 1), 2);
                    b_frag[tn] = unpack_u4x4_f16(raw, z[tn]);
                }
            }
#pragma unroll
            for (int tm = 0; tm < 2; ++tm)
#pragma unroll
                for (int tn = 0; tn < 2; ++tn)
                    g_acc[tm][tn] = mfma_f16(a_frag[tm], b_frag[tn], g_acc[tm][tn]);
        }

#pragma unroll
        for (int tm = 0; tm < 2; ++tm)
#pragma unroll
            for (int tn = 0; tn < 2; ++tn)
#pragma unroll
                for (int e = 0; e < 4; ++e)
                    acc[tm][tn][e] = acc[tm][tn][e] + g_acc[tm][tn][e] * b_sc[tn];
    }

#pragma unroll
    for (int tm = 0; tm < 2; ++tm) {
#pragma unroll
        for (int tn = 0; tn < 2; ++tn) {
            const int n_b = n0 + tn * 16 + r;
            if (n_b < N) {
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int m_out = m0 + tm * 16 + 4 * g + e;
                    if (m_out < M)
                        Y[(long long)m_out * ldy + n_b] = f32_to_bf16(acc[tm][tn][e]);
                }
            }
        }
    }
}

/* ---- M=1..16 fast vector-dot decode kernel for w4a16_asym ------------------------------------
 * Each block of 4 waves (16 DPP rows of 16 lanes) computes 16 N-rows.
 * Within each wave, 4 DPP rows compute 4 N-rows, and all 4 DPP rows share the exact same 128-K
 * activation slice via LDS staging (`s_a[MT][16]` of `uint4` = 8 packed f16x2 per klane),
 * avoiding 16x redundant global reads and BF16->F16 conversions per block!
 */
template <int MT, bool A_IS_BF16>
__global__ void __launch_bounds__(kBlock)
gemm_w4a16_gemv_kernel(const uint16_t* __restrict__ A, const uint8_t* __restrict__ B_u4,
                       WScaleZero ws, uint16_t* __restrict__ Y,
                       int M, int N, int K, long long lda, long long ldb_bytes, long long ldy)
{
    __shared__ uint4 s_a[MT][16];

    const int tid    = (int)threadIdx.x;
    const int lane   = tid & (kWave - 1);
    const int wid    = tid / kWave;
    const int subrow = lane >> 4;          /* 0..3 within wave */
    const int klane  = lane & 15;          /* 0..15 within the 128-K group */
    const int n      = (int)blockIdx.x * 16 + wid * 4 + subrow;
    const bool valid_n = (n < N);
    ws_resolve_dev(ws);

    const uint8_t* brow = valid_n ? (B_u4 + (long long)n * ldb_bytes) : nullptr;
    const int ng = K / 128;

    float acc[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    for (int grp = 0; grp < ng; ++grp) {
        const int k_base = grp * 128;
        /* Cooperatively load and convert A[0..M-1, k_base .. k_base+127] into s_a[m][klane] */
        for (int idx = tid; idx < MT * 16; idx += kBlock) {
            const int m  = idx >> 4;
            const int kl = idx & 15;
            uint4 fv = {0u, 0u, 0u, 0u};
            if (m < M) {
                const uint4 av = *(const uint4*)(A + (long long)m * lda + k_base + kl * 8);
                if constexpr (A_IS_BF16) {
                    fv.x = bf16x2_to_f16x2(av.x);
                    fv.y = bf16x2_to_f16x2(av.y);
                    fv.z = bf16x2_to_f16x2(av.z);
                    fv.w = bf16x2_to_f16x2(av.w);
                } else {
                    fv = av;
                }
            }
            s_a[m][kl] = fv;
        }
        __syncthreads();

        if (valid_n) {
            const int k = k_base + klane * 8;
            const float b_sc = ws_scale_at(ws, n, grp);
            const int   z    = ws_zero_at(ws, n, grp);
            const uint32_t raw8 = *(const uint32_t*)(brow + (k >> 1));

            const uint32_t w0 = u4x2_sub_z_to_f16x2( raw8        & 0xffu, z);
            const uint32_t w1 = u4x2_sub_z_to_f16x2((raw8 >>  8) & 0xffu, z);
            const uint32_t w2 = u4x2_sub_z_to_f16x2((raw8 >> 16) & 0xffu, z);
            const uint32_t w3 = u4x2_sub_z_to_f16x2((raw8 >> 24) & 0xffu, z);

#pragma unroll
            for (int m = 0; m < MT; ++m) {
                if (m < M) {
                    const uint4 a = s_a[m][klane];
                    float p = 0.0f;
                    p = dot2_f16x2(a.x, w0, p);
                    p = dot2_f16x2(a.y, w1, p);
                    p = dot2_f16x2(a.z, w2, p);
                    p = dot2_f16x2(a.w, w3, p);
                    acc[m] = acc[m] + p * b_sc;
                }
            }
        }
        __syncthreads();
    }

    if (valid_n) {
        /* Reduce across the 16 lanes in the same DPP row (`klane = 0..15`)! */
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            if (m < M) {
                float v = cdna_xor_sum<16>(acc[m]);
                if (klane == 0)
                    Y[(long long)m * ldy + n] = f32_to_bf16(v);
            }
        }
    }
}

/* ===================================================================== 3. w4a8i8_asym MFMA GEMM
 *
 * Unpacks 4 unsigned nibbles (2 bytes) of u4 weight at `k + 4*g`, subtracts `z` in int8, packs
 * 4 int8 bytes into an `int32_t` B fragment, and runs `mfma_i8` against `quant_act_i8g`'s
 * row-major `int8` activation.
 */
__device__ __forceinline__ int unpack_u4x4_i8(uint16_t packed4, int z)
{
    const uint32_t b0 = (uint32_t)(uint8_t)(int8_t)((int)( packed4        & 0x0fu) - z);
    const uint32_t b1 = (uint32_t)(uint8_t)(int8_t)((int)((packed4 >>  4) & 0x0fu) - z);
    const uint32_t b2 = (uint32_t)(uint8_t)(int8_t)((int)((packed4 >>  8) & 0x0fu) - z);
    const uint32_t b3 = (uint32_t)(uint8_t)(int8_t)((int)((packed4 >> 12) & 0x0fu) - z);
    return (int)(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
}

template <int GROUP>
__global__ void __launch_bounds__(kBlock)
gemm_w4a8i8_tiled_mfma_kernel(const int8_t* __restrict__ A, const float* __restrict__ Ascale,
                              const uint8_t* __restrict__ B_u4, WScaleZero ws,
                              uint16_t* __restrict__ Y, int M, int N, int K,
                              long long lda, long long ldas, long long ldb_bytes, long long ldy)
{
    const int lane = (int)threadIdx.x & (kWave - 1);
    const int wid  = (int)threadIdx.x / kWave;
    const int wm   = wid >> 1;    /* 0..1 */
    const int wn   = wid & 1;     /* 0..1 */
    const int r    = lane & 15;
    const int g    = lane >> 4;   /* 0..3 */

    const int m0 = (int)blockIdx.y * 64 + wm * 32;
    const int n0 = (int)blockIdx.x * 64 + wn * 32;
    ws_resolve_dev(ws);

    v4float acc[2][2];
#pragma unroll
    for (int tm = 0; tm < 2; ++tm)
#pragma unroll
        for (int tn = 0; tn < 2; ++tn)
            acc[tm][tn] = {0.0f, 0.0f, 0.0f, 0.0f};

    const int ng = K / GROUP;
    for (int grp = 0; grp < ng; ++grp) {
        const int k_base = grp * GROUP;
        int z[2];
        float b_sc[2];
#pragma unroll
        for (int tn = 0; tn < 2; ++tn) {
            const int n_b = n0 + tn * 16 + r;
            z[tn]    = (n_b < N) ? ws_zero_at(ws, n_b, grp) : 0;
            b_sc[tn] = (n_b < N) ? ws_scale_at(ws, n_b, grp) : 0.0f;
        }

        v4int g_acc[2][2];
#pragma unroll
        for (int tm = 0; tm < 2; ++tm)
#pragma unroll
            for (int tn = 0; tn < 2; ++tn)
                g_acc[tm][tn] = {0, 0, 0, 0};

#pragma unroll
        for (int ks = 0; ks < GROUP; ks += 16) {
            const int k = k_base + ks + 4 * g;
            int a_frag[2], b_frag[2];
#pragma unroll
            for (int tm = 0; tm < 2; ++tm) {
                const int m_a = m0 + tm * 16 + r;
                a_frag[tm] = 0;
                if (m_a < M) __builtin_memcpy(&a_frag[tm], A + (long long)m_a * lda + k, 4);
            }
#pragma unroll
            for (int tn = 0; tn < 2; ++tn) {
                const int n_b = n0 + tn * 16 + r;
                b_frag[tn] = 0;
                if (n_b < N) {
                    uint16_t raw = 0;
                    __builtin_memcpy(&raw, B_u4 + (long long)n_b * ldb_bytes + (k >> 1), 2);
                    b_frag[tn] = unpack_u4x4_i8(raw, z[tn]);
                }
            }
#pragma unroll
            for (int tm = 0; tm < 2; ++tm)
#pragma unroll
                for (int tn = 0; tn < 2; ++tn)
                    g_acc[tm][tn] = mfma_i8(a_frag[tm], b_frag[tn], g_acc[tm][tn]);
        }

#pragma unroll
        for (int tm = 0; tm < 2; ++tm) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int m_out = m0 + tm * 16 + 4 * g + e;
                const float a_sc = (m_out < M) ? Ascale[(long long)m_out * ldas + grp] : 0.0f;
#pragma unroll
                for (int tn = 0; tn < 2; ++tn)
                    acc[tm][tn][e] = acc[tm][tn][e] + (float)g_acc[tm][tn][e] * (a_sc * b_sc[tn]);
            }
        }
    }

#pragma unroll
    for (int tm = 0; tm < 2; ++tm) {
#pragma unroll
        for (int tn = 0; tn < 2; ++tn) {
            const int n_b = n0 + tn * 16 + r;
            if (n_b < N) {
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int m_out = m0 + tm * 16 + 4 * g + e;
                    if (m_out < M)
                        Y[(long long)m_out * ldy + n_b] = f32_to_bf16(acc[tm][tn][e]);
                }
            }
        }
    }
}

/* ===================================================================== 3b. w2a8 MFMA GEMM
 *
 * 2-bit unsigned weight codes (4 per byte) with f16 scale and u8/u2 zero point per 128 of K,
 * against quant_act_i8's step-ordered int8 activation, per-row f32 a_scale [M], and group-major
 * a_sum [K/128, Mpad] where Mpad = ceil(M/16)*16:
 *   sub = sum_{k=0}^{127} a_logical[m, k] * code[n, k] - zero[n, g] * a_sum[g * Mpad + m]
 *   acc += (sub * a_scale[m]) * scale[n, g]
 */
__device__ __forceinline__ int unpack_u2x4_i8(uint8_t raw)
{
    const uint32_t b0 =  raw        & 0x03u;
    const uint32_t b1 = (raw >> 2)  & 0x03u;
    const uint32_t b2 = (raw >> 4)  & 0x03u;
    const uint32_t b3 = (raw >> 6)  & 0x03u;
    return (int)(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
}

__global__ void __launch_bounds__(kBlock)
gemm_w2a8_mfma_kernel(const int8_t* __restrict__ A, const float* __restrict__ Ascale,
                      const uint8_t* __restrict__ B_u2, WScaleZero ws,
                      const float* __restrict__ Asum, uint16_t* __restrict__ Y,
                      int M, int N, int K, int mpad,
                      long long lda, long long ldas, long long ldb_bytes, long long ldy)
{
    const int lane = (int)threadIdx.x & (kWave - 1);
    const int wid  = (int)threadIdx.x / kWave;
    const int r    = lane & 15;
    const int g    = lane >> 4;   /* 0..3 */

    const int m0  = (int)blockIdx.y * 16;
    const int n0  = (int)blockIdx.x * 64 + wid * 16;
    const int m_a = m0 + r;
    const int n_b = n0 + r;
    ws_resolve_dev(ws);

    /* i8_step_pos swaps bit 2 and bit 3 of the column index within each 16-column step. */
    const int k_step_a = (g == 1) ? 8 : (g == 2) ? 4 : (4 * g);

    v4float acc = {0.0f, 0.0f, 0.0f, 0.0f};
    const int ng = K / 128;

    for (int grp = 0; grp < ng; ++grp) {
        const int k_base = grp * 128;
        const int z      = (n_b < N) ? ws_zero_at(ws, n_b, grp) : 0;
        const float b_sc = (n_b < N) ? ws_scale_at(ws, n_b, grp) : 0.0f;
        v4int g_acc = {0, 0, 0, 0};

#pragma unroll
        for (int ks = 0; ks < 128; ks += 16) {
            int a_frag = 0;
            if (m_a < M)
                __builtin_memcpy(&a_frag, A + (long long)m_a * lda + k_base + ks + k_step_a, 4);
            int b_frag = 0;
            if (n_b < N) {
                const uint8_t raw = B_u2[(long long)n_b * ldb_bytes + ((k_base + ks + 4 * g) >> 2)];
                b_frag = unpack_u2x4_i8(raw);
            }
            g_acc = mfma_i8(a_frag, b_frag, g_acc);
        }

#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int m_out = m0 + 4 * g + e;
            const float a_sc   = (m_out < M) ? Ascale[(long long)m_out * ldas] : 0.0f;
            const float asum_v = (m_out < M) ? Asum[(long long)grp * mpad + m_out] : 0.0f;
            const float sub    = (float)g_acc[e] - (float)z * asum_v;
            acc[e] = acc[e] + (sub * a_sc) * b_sc;
        }
    }

    if (n_b < N) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int m_out = m0 + 4 * g + e;
            if (m_out < M)
                Y[(long long)m_out * ldy + n_b] = f32_to_bf16(acc[e]);
        }
    }
}

/* ===================================================================== 4. fp8a16 and fp8a8 GEMMs */

__device__ __forceinline__ v4half unpack_e4m3x4_f16(uint32_t raw4)
{
    uint32_t p0 = cdna_e4m3x2_alu( raw4        & 0xffu, (raw4 >>  8) & 0xffu);
    uint32_t p1 = cdna_e4m3x2_alu((raw4 >> 16) & 0xffu, (raw4 >> 24) & 0xffu);
    uint32_t p[2] = { p0, p1 };
    v4half r;
    __builtin_memcpy(&r, p, 8);
    return r;
}

template <int MT, bool A_IS_F16>
__global__ void __launch_bounds__(kBlock)
gemm_fp8a16_m1_kernel(const uint16_t* __restrict__ A, const uint8_t* __restrict__ B_fp8,
                      WScaleZero ws, uint16_t* __restrict__ Y,
                      int M, int N, int K, long long lda, long long ldb, long long ldy)
{
    /* 16 lanes collaborate on one N-row (16 * 8 = 128 K elements = 1 group per step). */
    const int lane   = (int)threadIdx.x & (kWave - 1);
    const int wid    = (int)threadIdx.x / kWave;
    const int subrow = lane >> 4;
    const int klane  = lane & 15;
    const int n      = (int)blockIdx.x * 16 + wid * 4 + subrow;
    if (n >= N) return;
    ws_resolve_dev(ws);

    const uint8_t* brow = B_fp8 + (long long)n * ldb;
    const int ng = K / 128;

    float acc[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    for (int grp = 0; grp < ng; ++grp) {
        const int k = grp * 128 + klane * 8;
        const float b_sc = ws_scale_at(ws, n, grp);
        const uint2 c = *(const uint2*)(brow + k);
        uint32_t w[4];
        cdna_e4m3x8_decode<1>(nullptr, c, w);

#pragma unroll
        for (int m = 0; m < MT; ++m) {
            if (m < M) {
                const uint4 av = *(const uint4*)(A + (long long)m * lda + k);
                const uint32_t a0 = A_IS_F16 ? av.x : bf16x2_to_f16x2(av.x);
                const uint32_t a1 = A_IS_F16 ? av.y : bf16x2_to_f16x2(av.y);
                const uint32_t a2 = A_IS_F16 ? av.z : bf16x2_to_f16x2(av.z);
                const uint32_t a3 = A_IS_F16 ? av.w : bf16x2_to_f16x2(av.w);
                float p = 0.0f;
                p = dot2_f16x2(a0, w[0], p);
                p = dot2_f16x2(a1, w[1], p);
                p = dot2_f16x2(a2, w[2], p);
                p = dot2_f16x2(a3, w[3], p);
                acc[m] = acc[m] + p * b_sc;
            }
        }
    }

#pragma unroll
    for (int m = 0; m < MT; ++m) {
        if (m < M) {
            float v = cdna_xor_sum<16>(acc[m]);
            if (klane == 0)
                Y[(long long)m * ldy + n] = f32_to_bf16(v);
        }
    }
}

__global__ void __launch_bounds__(kBlock)
gemm_fp8a8_mfma_kernel(const uint8_t* __restrict__ A, const float* __restrict__ Ascale,
                       const uint8_t* __restrict__ B, WScaleZero ws,
                       uint16_t* __restrict__ Y, int M, int N, int K,
                       long long lda, long long ldas, long long ldb, long long ldy)
{
    const int lane = (int)threadIdx.x & (kWave - 1);
    const int wid  = (int)threadIdx.x / kWave;
    const int r    = lane & 15;
    const int g    = lane >> 4;   /* 0..3 */

    const int m0  = (int)blockIdx.y * 16;
    const int n0  = (int)blockIdx.x * 64 + wid * 16;
    const int m_a = m0 + r;
    const int n_b = n0 + r;
    ws_resolve_dev(ws);

    v4float acc = {0.0f, 0.0f, 0.0f, 0.0f};
    const int ng = K / 128;

    for (int grp = 0; grp < ng; ++grp) {
        const int k_base = grp * 128;
        v4float g_acc = {0.0f, 0.0f, 0.0f, 0.0f};

#pragma unroll
        for (int ks = 0; ks < 128; ks += 16) {
            const int k = k_base + ks + 4 * g;
            v4half a_frag = {(_Float16)0, (_Float16)0, (_Float16)0, (_Float16)0};
            if (m_a < M) {
                uint32_t raw = 0;
                __builtin_memcpy(&raw, A + (long long)m_a * lda + k, 4);
                a_frag = unpack_e4m3x4_f16(raw);
            }
            v4half b_frag = {(_Float16)0, (_Float16)0, (_Float16)0, (_Float16)0};
            if (n_b < N) {
                uint32_t raw = 0;
                __builtin_memcpy(&raw, B + (long long)n_b * ldb + k, 4);
                b_frag = unpack_e4m3x4_f16(raw);
            }
            g_acc = mfma_f16(a_frag, b_frag, g_acc);
        }

        const float b_sc = (n_b < N) ? ws_scale_at(ws, n_b, grp) : 0.0f;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int m_out = m0 + 4 * g + e;
            const float a_sc = (m_out < M) ? Ascale[(long long)m_out * ldas + grp] : 0.0f;
            acc[e] = acc[e] + g_acc[e] * (a_sc * b_sc);
        }
    }

    if (n_b < N) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int m_out = m0 + 4 * g + e;
            if (m_out < M)
                Y[(long long)m_out * ldy + n_b] = f32_to_bf16(acc[e]);
        }
    }
}

/* ---- helper to parse bscale (either plain tensor or joined rad.planes scale+zero/scale.1) --- */
int parse_bscale(const RadTensor* bscale, long long N, long long K, long long group,
                 bool expect_zero, WScaleZero* out)
{
    std::memset(out, 0, sizeof(*out));
    out->s_col_shift = (group == 256) ? 8 : 7;
    const long long ng = K / group;

    if (expect_zero || bscale->rank == 1 || bscale->dtype == RAD_U8 || cdna_dim(bscale, 1) == K) {
        out->joined_base = (const uint8_t*)cdna_p(bscale);
        return RAD_OK;
    }

    if (expect_zero) return CDNA_NO(RAD_E_DTYPE);
    int sdt = -1;
    if      (bscale->dtype == RAD_BF16) sdt = 0;
    else if (bscale->dtype == RAD_F16)  sdt = 1;
    else if (bscale->dtype == RAD_F32)  sdt = 2;
    else return CDNA_NO(RAD_E_DTYPE);

    const long long s_rows = cdna_dim(bscale, 0);
    const long long s_cols = cdna_dim(bscale, 1);
    if (s_cols < ng) return CDNA_NO(RAD_E_SHAPE);
    const long long sb128 = (N + 127) / 128;
    if (s_rows == N)          out->s_row_shift = 0;
    else if (s_rows == sb128) out->s_row_shift = 7;
    else return CDNA_NO(RAD_E_SHAPE);

    out->scale       = (const uint8_t*)cdna_p(bscale);
    out->s_row_bytes = s_cols * (sdt == 2 ? 4 : 2);
    out->sdt         = sdt;
    return RAD_OK;
}

}  // namespace

/* ============================================================================ RadLaunchFn shims */

extern "C" int64_t cdna_rad_gemm_nt_q_fp8a8_m16_scratch(const RadArgs* a)
{
    (void)a;
    return 0;
}

extern "C" int cdna_rad_gemm_nt_q_i8a8_m16(const RadArgs* a, RadStream stream)
{
    GemmOps g;
    int rc = gemm_ops(a, &g, /*a_is_i8=*/1, /*allow_pitched=*/1);
    if (rc != RAD_OK) return rc;
    if (g.b->dtype != RAD_I8) return CDNA_NO(RAD_E_DTYPE);
    if ((g.group != 128 && g.group != 256) || (g.K % g.group) != 0)
        return CDNA_NO(RAD_E_SHAPE);

    WScaleZero ws;
    rc = parse_bscale(g.bscale, g.N, g.K, g.group, false, &ws);
    if (rc != RAD_OK) return rc;

    long long mas = 0;
    const long long ldas = cdna_rows_pitch(g.ascale, g.K / g.group, &mas);
    if (ldas < 0 || mas < g.M) return CDNA_NO(RAD_E_SHAPE);

    hipStream_t s = (hipStream_t)(uintptr_t)stream;
    if (g.M <= 16 && (g.lda % 8) == 0 && cdna_aligned(cdna_p(g.a), 8) && cdna_aligned(cdna_p(g.b), 8)) {
        const dim3 grid((unsigned)((g.N + 15) / 16)), block(kBlock);
#define LAUNCH_I8_GEMV(GRPV, MTV)                                                                 \
    CDNA_KLAUNCH(CDNA_KNAME((gemm_i8a8_gemv_kernel<GRPV, MTV>)), grid, block, s,                  \
                 (const int8_t*)cdna_p(g.a), (const float*)cdna_p(g.ascale),                      \
                 (const int8_t*)cdna_p(g.b), ws, (uint16_t*)cdna_p(g.y),                          \
                 (int)g.M, (int)g.N, (int)g.K, g.lda, ldas, g.K, g.ldc)
#define LAUNCH_I8_GEMV_G(GRPV)                                                                    \
    do {                                                                                          \
        if      (g.M == 1) LAUNCH_I8_GEMV(GRPV, 1);                                               \
        else if (g.M == 2) LAUNCH_I8_GEMV(GRPV, 2);                                               \
        else if (g.M <= 4) LAUNCH_I8_GEMV(GRPV, 4);                                               \
        else if (g.M <= 8) LAUNCH_I8_GEMV(GRPV, 8);                                               \
        else               LAUNCH_I8_GEMV(GRPV, 16);                                              \
    } while (0)
        if (g.group == 128) LAUNCH_I8_GEMV_G(128);
        else                LAUNCH_I8_GEMV_G(256);
#undef LAUNCH_I8_GEMV_G
#undef LAUNCH_I8_GEMV
        return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
    }

    const dim3 grid((unsigned)((g.N + 63) / 64), (unsigned)((g.M + 15) / 16)), block(kBlock);
    if (g.group == 128)
        CDNA_KLAUNCH(CDNA_KNAME((gemm_i8a8_skinny_mfma_kernel<128>)), grid, block, s,
                     (const int8_t*)cdna_p(g.a), (const float*)cdna_p(g.ascale),
                     (const int8_t*)cdna_p(g.b), ws, (uint16_t*)cdna_p(g.y),
                     (int)g.M, (int)g.N, (int)g.K, g.lda, ldas, g.K, g.ldc);
    else
        CDNA_KLAUNCH(CDNA_KNAME((gemm_i8a8_skinny_mfma_kernel<256>)), grid, block, s,
                     (const int8_t*)cdna_p(g.a), (const float*)cdna_p(g.ascale),
                     (const int8_t*)cdna_p(g.b), ws, (uint16_t*)cdna_p(g.y),
                     (int)g.M, (int)g.N, (int)g.K, g.lda, ldas, g.K, g.ldc);
    return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
}

extern "C" int cdna_rad_gemm_nt_q_i8a8_tiled(const RadArgs* a, RadStream stream)
{
    GemmOps g;
    int rc = gemm_ops(a, &g, /*a_is_i8=*/1, /*allow_pitched=*/1);
    if (rc != RAD_OK) return rc;
    if (g.b->dtype != RAD_I8) return CDNA_NO(RAD_E_DTYPE);
    if ((g.group != 128 && g.group != 256) || (g.K % g.group) != 0)
        return CDNA_NO(RAD_E_SHAPE);

    WScaleZero ws;
    rc = parse_bscale(g.bscale, g.N, g.K, g.group, false, &ws);
    if (rc != RAD_OK) return rc;

    long long mas = 0;
    const long long ldas = cdna_rows_pitch(g.ascale, g.K / g.group, &mas);
    if (ldas < 0 || mas < g.M) return CDNA_NO(RAD_E_SHAPE);

    hipStream_t s = (hipStream_t)(uintptr_t)stream;
    const dim3 grid((unsigned)((g.N + 63) / 64), (unsigned)((g.M + 63) / 64)), block(kBlock);
    if (g.group == 128)
        CDNA_KLAUNCH(CDNA_KNAME((gemm_i8a8_tiled_mfma_kernel<128>)), grid, block, s,
                     (const int8_t*)cdna_p(g.a), (const float*)cdna_p(g.ascale),
                     (const int8_t*)cdna_p(g.b), ws, (uint16_t*)cdna_p(g.y),
                     (int)g.M, (int)g.N, (int)g.K, g.lda, ldas, g.K, g.ldc);
    else
        CDNA_KLAUNCH(CDNA_KNAME((gemm_i8a8_tiled_mfma_kernel<256>)), grid, block, s,
                     (const int8_t*)cdna_p(g.a), (const float*)cdna_p(g.ascale),
                     (const int8_t*)cdna_p(g.b), ws, (uint16_t*)cdna_p(g.y),
                     (int)g.M, (int)g.N, (int)g.K, g.lda, ldas, g.K, g.ldc);
    return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
}

extern "C" int cdna_rad_gemm_nt_q_w4a16_m64(const RadArgs* a, RadStream stream)
{
    GemmOps g;
    int rc = gemm_ops(a, &g, /*a_is_i8=*/0, /*allow_pitched=*/1);
    if (rc != RAD_OK) return rc;
    if (g.b->dtype != RAD_U4) return CDNA_NO(RAD_E_DTYPE);
    if (g.group != 128 || (g.K % 128) != 0) return CDNA_NO(RAD_E_SHAPE);

    WScaleZero ws;
    rc = parse_bscale(g.bscale, g.N, g.K, g.group, /*expect_zero=*/true, &ws);
    if (rc != RAD_OK) return rc;

    const bool a_bf16 = (g.a->dtype == RAD_BF16);
    const long long ldb_bytes = g.K / 2;
    hipStream_t s = (hipStream_t)(uintptr_t)stream;

    if (g.M <= 16 && (g.lda % 8) == 0 && cdna_aligned(cdna_p(g.a), 16)) {
        const dim3 grid((unsigned)((g.N + 15) / 16)), block(kBlock);
#define LAUNCH_W4_GEMV(MTV)                                                                       \
    do {                                                                                          \
        if (a_bf16)                                                                               \
            CDNA_KLAUNCH(CDNA_KNAME((gemm_w4a16_gemv_kernel<MTV, true>)), grid, block, s,         \
                         (const uint16_t*)cdna_p(g.a), (const uint8_t*)cdna_p(g.b), ws,           \
                         (uint16_t*)cdna_p(g.y), (int)g.M, (int)g.N, (int)g.K, g.lda, ldb_bytes, g.ldc); \
        else                                                                                      \
            CDNA_KLAUNCH(CDNA_KNAME((gemm_w4a16_gemv_kernel<MTV, false>)), grid, block, s,        \
                         (const uint16_t*)cdna_p(g.a), (const uint8_t*)cdna_p(g.b), ws,           \
                         (uint16_t*)cdna_p(g.y), (int)g.M, (int)g.N, (int)g.K, g.lda, ldb_bytes, g.ldc); \
    } while (0)
        if      (g.M == 1) LAUNCH_W4_GEMV(1);
        else if (g.M == 2) LAUNCH_W4_GEMV(2);
        else if (g.M <= 4) LAUNCH_W4_GEMV(4);
        else if (g.M <= 8) LAUNCH_W4_GEMV(8);
        else               LAUNCH_W4_GEMV(16);
#undef LAUNCH_W4_GEMV
    } else {
        const dim3 grid((unsigned)((g.N + 63) / 64), (unsigned)((g.M + 63) / 64)), block(kBlock);
        if (a_bf16)
            CDNA_KLAUNCH(CDNA_KNAME((gemm_w4a16_mfma_kernel<128, true>)), grid, block, s,
                         (const uint16_t*)cdna_p(g.a), (const uint8_t*)cdna_p(g.b), ws,
                         (uint16_t*)cdna_p(g.y), (int)g.M, (int)g.N, (int)g.K, g.lda, ldb_bytes, g.ldc);
        else
            CDNA_KLAUNCH(CDNA_KNAME((gemm_w4a16_mfma_kernel<128, false>)), grid, block, s,
                         (const uint16_t*)cdna_p(g.a), (const uint8_t*)cdna_p(g.b), ws,
                         (uint16_t*)cdna_p(g.y), (int)g.M, (int)g.N, (int)g.K, g.lda, ldb_bytes, g.ldc);
    }
    return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
}

extern "C" int cdna_rad_gemm_nt_q_w4a8i8(const RadArgs* a, RadStream stream)
{
    GemmOps g;
    int rc = gemm_ops(a, &g, /*a_is_i8=*/1, /*allow_pitched=*/1);
    if (rc != RAD_OK) return rc;
    if (g.b->dtype != RAD_U4) return CDNA_NO(RAD_E_DTYPE);
    if (g.group != 128 || (g.K % 128) != 0) return CDNA_NO(RAD_E_SHAPE);

    WScaleZero ws;
    rc = parse_bscale(g.bscale, g.N, g.K, g.group, /*expect_zero=*/true, &ws);
    if (rc != RAD_OK) return rc;

    long long mas = 0;
    const long long ldas = cdna_rows_pitch(g.ascale, g.K / g.group, &mas);
    if (ldas < 0 || mas < g.M) return CDNA_NO(RAD_E_SHAPE);

    const long long ldb_bytes = g.K / 2;
    hipStream_t s = (hipStream_t)(uintptr_t)stream;
    const dim3 grid((unsigned)((g.N + 63) / 64), (unsigned)((g.M + 63) / 64)), block(kBlock);
    CDNA_KLAUNCH(CDNA_KNAME((gemm_w4a8i8_tiled_mfma_kernel<128>)), grid, block, s,
                 (const int8_t*)cdna_p(g.a), (const float*)cdna_p(g.ascale),
                 (const uint8_t*)cdna_p(g.b), ws, (uint16_t*)cdna_p(g.y),
                 (int)g.M, (int)g.N, (int)g.K, g.lda, ldas, ldb_bytes, g.ldc);
    return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
}

extern "C" int cdna_rad_gemm_nt_q_w2a8(const RadArgs* a, RadStream stream)
{
    GemmOps g;
    int rc = gemm_ops(a, &g, /*a_is_i8=*/1, /*allow_pitched=*/1);
    if (rc != RAD_OK) return rc;
    if (g.b->dtype != RAD_U2 || !g.asum || g.asum->dtype != RAD_F32)
        return CDNA_NO(RAD_E_DTYPE);
    if (g.group != 128 || (g.K % 128) != 0) return CDNA_NO(RAD_E_SHAPE);

    WScaleZero ws;
    rc = parse_bscale(g.bscale, g.N, g.K, g.group, /*expect_zero=*/true, &ws);
    if (rc != RAD_OK) return rc;

    const long long ldas = g.ascale->rank ? g.ascale->stride[0] : 1;
    const long long mpad = ((g.M + 15) / 16) * 16;
    if (ldas <= 0 || cdna_numel(g.asum) < (g.K / 128) * mpad)
        return CDNA_NO(RAD_E_SHAPE);

    const long long ldb_bytes = g.K / 4;
    hipStream_t s = (hipStream_t)(uintptr_t)stream;
    const dim3 grid((unsigned)((g.N + 63) / 64), (unsigned)((g.M + 15) / 16)), block(kBlock);
    CDNA_KLAUNCH(gemm_w2a8_mfma_kernel, grid, block, s,
                 (const int8_t*)cdna_p(g.a), (const float*)cdna_p(g.ascale),
                 (const uint8_t*)cdna_p(g.b), ws, (const float*)cdna_p(g.asum),
                 (uint16_t*)cdna_p(g.y), (int)g.M, (int)g.N, (int)g.K, (int)mpad,
                 g.lda, ldas, ldb_bytes, g.ldc);
    return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
}

extern "C" int cdna_rad_gemm_nt_q_fp8a16_m1(const RadArgs* a, RadStream stream)
{
    GemmOps g;
    int rc = gemm_ops(a, &g, /*a_is_i8=*/0, /*allow_pitched=*/1);
    if (rc != RAD_OK) return rc;
    if (g.b->dtype != RAD_F8E4M3) return CDNA_NO(RAD_E_DTYPE);
    if (g.group != 128 || (g.K % 128) != 0 || g.M > 8) return CDNA_NO(RAD_E_SHAPE);
    if ((g.lda % 8) != 0 || !cdna_aligned(cdna_p(g.a), 16) || !cdna_aligned(cdna_p(g.b), 8))
        return CDNA_NO(RAD_E_ALIGN);

    WScaleZero ws;
    rc = parse_bscale(g.bscale, g.N, g.K, g.group, false, &ws);
    if (rc != RAD_OK) return rc;

    const bool a_f16 = (g.a->dtype == RAD_F16);
    const dim3 grid((unsigned)((g.N + 15) / 16)), block(kBlock);
    hipStream_t s = (hipStream_t)(uintptr_t)stream;

#define LAUNCH_FP8_M1(MTV)                                                                       \
    do {                                                                                         \
        if (a_f16)                                                                               \
            CDNA_KLAUNCH(CDNA_KNAME((gemm_fp8a16_m1_kernel<MTV, true>)), grid, block, s,         \
                         (const uint16_t*)cdna_p(g.a), (const uint8_t*)cdna_p(g.b), ws,          \
                         (uint16_t*)cdna_p(g.y), (int)g.M, (int)g.N, (int)g.K, g.lda, g.K, g.ldc); \
        else                                                                                     \
            CDNA_KLAUNCH(CDNA_KNAME((gemm_fp8a16_m1_kernel<MTV, false>)), grid, block, s,        \
                         (const uint16_t*)cdna_p(g.a), (const uint8_t*)cdna_p(g.b), ws,          \
                         (uint16_t*)cdna_p(g.y), (int)g.M, (int)g.N, (int)g.K, g.lda, g.K, g.ldc); \
    } while (0)
    if      (g.M == 1) LAUNCH_FP8_M1(1);
    else if (g.M == 2) LAUNCH_FP8_M1(2);
    else if (g.M <= 4) LAUNCH_FP8_M1(4);
    else               LAUNCH_FP8_M1(8);
#undef LAUNCH_FP8_M1
    return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
}

static int launch_fp8a8(const RadArgs* a, RadStream stream)
{
    if (a->n_t < 5) return CDNA_NO(RAD_E_INVAL);
    const RadTensor* A  = cdna_opt(a, Q_A);
    const RadTensor* AS = cdna_opt(a, Q_ASCALE);
    const RadTensor* B  = cdna_opt(a, Q_B);
    const RadTensor* BS = cdna_opt(a, Q_BSCALE);
    const RadTensor* Y  = cdna_opt(a, Q_Y);
    if (!A || !AS || !B || !BS || !Y) return CDNA_NO(RAD_E_INVAL);
    if (A->dtype != RAD_F8E4M3 || AS->dtype != RAD_F32 || B->dtype != RAD_F8E4M3 || Y->dtype != RAD_BF16)
        return CDNA_NO(RAD_E_DTYPE);

    const long long N     = cdna_geti_or(a, "N", cdna_dim(B, 0));
    const long long K     = cdna_geti_or(a, "K", cdna_dim(B, 1));
    const long long group = cdna_geti_or(a, "group", 128);
    if (N <= 0 || K <= 0 || group != 128 || (K % 128) != 0) return CDNA_NO(RAD_E_SHAPE);

    long long M = 0, my = 0, mas = 0;
    const long long lda  = cdna_rows_pitch(A, K, &M);
    const long long ldy  = cdna_rows_pitch(Y, N, &my);
    const long long ldas = cdna_rows_pitch(AS, K / 128, &mas);
    if (lda < 0 || ldy < 0 || ldas < 0 || M <= 0 || my != M || mas < M)
        return CDNA_NO(RAD_E_SHAPE);

    WScaleZero ws;
    int rc = parse_bscale(BS, N, K, group, false, &ws);
    if (rc != RAD_OK) return rc;

    const dim3 grid((unsigned)((N + 63) / 64), (unsigned)((M + 15) / 16)), block(kBlock);
    CDNA_KLAUNCH(gemm_fp8a8_mfma_kernel, grid, block, (hipStream_t)(uintptr_t)stream,
                 (const uint8_t*)cdna_p(A), (const float*)cdna_p(AS),
                 (const uint8_t*)cdna_p(B), ws, (uint16_t*)cdna_p(Y),
                 (int)M, (int)N, (int)K, lda, ldas, K, ldy);
    return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
}

extern "C" int cdna_rad_gemm_nt_q_fp8a8_m16  (const RadArgs* a, RadStream s) { return launch_fp8a8(a, s); }
extern "C" int cdna_rad_gemm_nt_q_fp8a8_tiled(const RadArgs* a, RadStream s) { return launch_fp8a8(a, s); }

/* ============================================================================== layout hooks */

extern "C" int cdna_layout_gemm_nt_q_fp8_rowmajor(const RadParam* p, int n_p, int operand,
                                                  const RadEncoding* enc, const int* sel,
                                                  const RadTensor* planes, int n, RadLayout* out)
{
    (void)p; (void)n_p; (void)out;
    if (!enc || !sel || !planes || n != 1) return RAD_E_UNSUPPORTED;
    if (!rad_enc_is(enc, "affine") || enc->transform[0] || enc->n_planes != 2) return RAD_E_DTYPE;
    const int idx = sel[0];
    if (idx < 0 || idx >= enc->n_planes) return RAD_E_INVAL;
    const RadEncPlane& ep = enc->plane[idx];
    if (operand == Q_B) {
        if (std::strcmp(ep.role, "codes") != 0 || ep.kind != RAD_PLANE_TILED ||
            ep.block[0] != 1 || ep.block[1] != 1 || ep.dtype != RAD_F8E4M3)
            return RAD_E_DTYPE;
        return RAD_E_UNSUPPORTED;
    }
    if (operand == Q_BSCALE) {
        if (std::strcmp(ep.role, "scale") != 0 || ep.kind != RAD_PLANE_TILED ||
            (ep.block[0] != 128 && ep.block[0] != 1) || ep.block[1] != 128 ||
            (ep.dtype != RAD_BF16 && ep.dtype != RAD_F16 && ep.dtype != RAD_F32))
            return RAD_E_DTYPE;
        return RAD_E_UNSUPPORTED;
    }
    return RAD_E_UNSUPPORTED;
}

extern "C" int cdna_layout_gemm_nt_q_i8_rowmajor(const RadParam* p, int n_p, int operand,
                                                 const RadEncoding* enc, const int* sel,
                                                 const RadTensor* planes, int n, RadLayout* out)
{
    const char* dt = rad_param_gets(p, n_p, "dtype", nullptr);
    const long long grp = rad_param_getdim(p, n_p, "group", 128);
    if (!enc || !sel || !planes) return RAD_E_UNSUPPORTED;
    if (!rad_enc_is(enc, "affine")) return RAD_E_DTYPE;

    const bool rotated = dt && std::strcmp(dt, "i8a8h") == 0;
    if (rotated) {
        if (std::strcmp(enc->transform, "fwht128") != 0 && std::strcmp(enc->transform, "fwht") != 0)
            return RAD_E_DTYPE;
    } else {
        if (enc->transform[0]) return RAD_E_DTYPE;
    }

    /* IQ8R two-level scale: u8 "scale" [1, grp] + bf16/f16/f32 "scale.1" [1, 0] joined in Q_BSCALE. */
    if (operand == Q_BSCALE && n == 2 && enc->n_planes == 3) {
        if (!out) return RAD_E_UNSUPPORTED;
        if (sel[0] < 0 || sel[0] >= enc->n_planes || sel[1] < 0 || sel[1] >= enc->n_planes)
            return RAD_E_INVAL;
        const RadEncPlane& c  = enc->plane[0];
        const RadEncPlane& s1 = enc->plane[sel[0]];
        const RadEncPlane& s2 = enc->plane[sel[1]];
        if (std::strncmp(c.role, "codes", RAD_ENC_STR) != 0 || c.dtype != RAD_I8 ||
            c.block[0] != 1 || c.block[1] != 1)
            return RAD_E_DTYPE;
        if (std::strncmp(s1.role, "scale", RAD_ENC_STR) != 0 ||
            std::strncmp(s2.role, "scale.1", RAD_ENC_STR) != 0)
            return RAD_E_DTYPE;
        if (s1.kind != RAD_PLANE_TILED || s1.dtype != RAD_U8 || s1.block[0] != 1 || s1.block[1] != grp)
            return RAD_E_DTYPE;
        if (s2.kind != RAD_PLANE_TILED ||
            (s2.dtype != RAD_BF16 && s2.dtype != RAD_F16 && s2.dtype != RAD_F32) ||
            s2.block[0] != 1 || s2.block[1] != 0)
            return RAD_E_DTYPE;
        return rad_planes_layout(enc, sel, planes, n, out);
    }

    if (n != 1 || (enc->n_planes != 2 && enc->n_planes != 3)) return RAD_E_UNSUPPORTED;
    const int idx = sel[0];
    if (idx < 0 || idx >= enc->n_planes) return RAD_E_INVAL;
    const RadEncPlane& ep = enc->plane[idx];
    if (operand == Q_B) {
        if (std::strcmp(ep.role, "codes") != 0 || ep.kind != RAD_PLANE_TILED ||
            ep.block[0] != 1 || ep.block[1] != 1 || ep.dtype != RAD_I8)
            return RAD_E_DTYPE;
        return RAD_E_UNSUPPORTED;
    }
    if (operand == Q_BSCALE) {
        if (enc->n_planes != 2 || std::strcmp(ep.role, "scale") != 0 || ep.kind != RAD_PLANE_TILED ||
            ep.block[0] != 1 || ep.block[1] != grp ||
            (ep.dtype != RAD_BF16 && ep.dtype != RAD_F16 && ep.dtype != RAD_F32))
            return RAD_E_DTYPE;
        return RAD_E_UNSUPPORTED;
    }
    return RAD_E_UNSUPPORTED;
}

extern "C" int cdna_relayout_gemm_nt_q_i8_rowmajor(const RadParam* p, int n_p, int operand,
                                                   const RadEncoding* enc, const int* sel,
                                                   const RadTensor* planes, int n_planes,
                                                   void* dst, int64_t dst_bytes)
{
    RadLayout lay{};
    const int st = cdna_layout_gemm_nt_q_i8_rowmajor(p, n_p, operand, enc, sel, planes, n_planes, &lay);
    if (st != RAD_OK) return st;
    return rad_planes_relayout(enc, sel, planes, n_planes, dst, dst_bytes);
}

extern "C" int cdna_layout_gemm_nt_q_w4(const RadParam* p, int n_p, int operand,
                                        const RadEncoding* enc, const int* sel,
                                        const RadTensor* planes, int n, RadLayout* out)
{
    if (!enc || !sel || !planes || !out) return RAD_E_UNSUPPORTED;
    if (!rad_enc_is(enc, "affine") || enc->transform[0]) return RAD_E_DTYPE;
    const char* dt = rad_param_gets(p, n_p, "dtype", nullptr);
    const uint32_t want_code = (dt && std::strcmp(dt, "w2a8") == 0) ? (uint32_t)RAD_U2 : (uint32_t)RAD_U4;

    if (operand == Q_B) {
        if (n != 1) return RAD_E_UNSUPPORTED;
        const int idx = sel[0];
        if (idx < 0 || idx >= enc->n_planes) return RAD_E_INVAL;
        const RadEncPlane& ep = enc->plane[idx];
        if (std::strcmp(ep.role, "codes") != 0 || ep.kind != RAD_PLANE_TILED ||
            ep.block[0] != 1 || ep.block[1] != 1 || ep.dtype != want_code)
            return RAD_E_DTYPE;
        return RAD_E_UNSUPPORTED;
    }
    if (operand == Q_BSCALE) {
        if (n != 2) return RAD_E_UNSUPPORTED;
        const char* want[2] = { "scale", "zero" };
        for (int i = 0; i < 2; ++i) {
            if (sel[i] < 0 || sel[i] >= enc->n_planes) return RAD_E_INVAL;
            if (std::strncmp(enc->plane[sel[i]].role, want[i], RAD_ENC_STR) != 0)
                return RAD_E_DTYPE;
        }
        const RadEncPlane& sc = enc->plane[sel[0]];
        const RadEncPlane& zr = enc->plane[sel[1]];
        if (sc.kind != RAD_PLANE_TILED || zr.kind != RAD_PLANE_TILED ||
            sc.block[0] != 1 || sc.block[1] != 128 || zr.block[0] != 1 || zr.block[1] != 128)
            return RAD_E_SHAPE;
        if (sc.dtype != RAD_F16 && sc.dtype != RAD_BF16 && sc.dtype != RAD_F32)
            return RAD_E_DTYPE;
        if (zr.dtype != RAD_U8 && zr.dtype != RAD_I8 && zr.dtype != RAD_U2 && zr.dtype != RAD_U4 &&
            zr.dtype != RAD_F16 && zr.dtype != RAD_BF16)
            return RAD_E_DTYPE;
        return rad_planes_layout(enc, sel, planes, n, out);
    }
    return RAD_E_UNSUPPORTED;
}

extern "C" int cdna_relayout_gemm_nt_q_w4(const RadParam* p, int n_p, int operand,
                                          const RadEncoding* enc, const int* sel,
                                          const RadTensor* planes, int n_planes, void* dst,
                                          int64_t dst_bytes)
{
    (void)p; (void)n_p;
    if (operand != Q_BSCALE) return CDNA_NO(RAD_E_UNSUPPORTED);
    return rad_planes_relayout(enc, sel, planes, n_planes, dst, dst_bytes);
}
