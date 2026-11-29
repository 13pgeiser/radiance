/* r3d_moe_gemm_w4nl.hip -- moe_gemm_q dtype w4nl64a8i8h / w4nl32a8i8h: codebook-int4 experts.
 *
 *   y[T,N] = a[sorted_tok[i] / top_k, :] @ w[e(i)]^T, the grouped GEMM over the expert-sorted rows.
 *
 * Structure and routing as r3d_moe_gemm_w4a8.hip (its int8 arm): sorted rows, even/odd weight
 * tables (r3d_moe_tab.h), 16 rows x (8 waves x 16 columns) a block. The weight element (n, k) is
 * table[code(n, k)] * scale(n, k / G) * scale.1, G = 64 or 32: a 4-bit code (two a byte, element
 * 2i low, the container's stored order) indexes a 16-entry f32 table, the scale is E4M3 and
 * scale.1 an f32 scalar. Each expert is a joined blob (abi/rad_planes.h): `w` entry = planes
 * codes (u4) + table (f32[16]); `w_scale` entry = scale (f8e4m3 [N, K/G]) + scale.1 (f32 1x1).
 * The table is read per expert into LDS as f16 (the levels must be f16-exact; the relayout hook
 * checks it). The int8 activation widens exactly to f16; the f16 wave-matrix accumulates in f32,
 * exact for these values; each G-wide group is folded as libref does, (sub * sa) * sb, with sa the
 * activation's scale at k0 / a_group (a_group 128 or 256).
 *
 * Decode band: as r3d_moe_gemm_w4a8.hip. Any number of sorted rows is correct (extra 16-row
 * blocks, grid.y); M * top_k <= 16 is the tuned point. No tunables: 16 rows, 8 waves.
 */
#include <hip/hip_runtime.h>

#include "r3d.h"
#include "r3d_args.h"
#include "r3d_common.h"
#include "r3d_launch.h"
#include "r3d_codecs.h"
#include "r3d_fp8_dequant.h"
#include "r3d_moe_tab.h"
#include "rad_planes.h"

namespace {

constexpr int kThreads = 256;           // eight waves
constexpr int kWaves   = kThreads / kWave;
constexpr int kGroup   = 128;           // a scale block: one k tile, eight wmma steps
constexpr int kPitch   = 33;            // dwords a staged row: 33 mod 32 = 1, bank-free


// The block's rows' source tokens + the expert runs, shared by both arms. `a_sorted` selects the
// gather (token: sorted row i reads a[sorted[i]/top_k]; sorted: a[i]). -1 marks a dropped slot.
__device__ __forceinline__ void moe_w4nl_setup(
    const int32_t* __restrict__ sorted, const int32_t* __restrict__ off, uint32_t r0, uint32_t r1,
    uint32_t tid, int T, int n_expert, int top_k, int a_sorted, int32_t* s_tok, int32_t* s_nruns,
    int32_t* s_rs, int32_t* s_re, int32_t* s_e)
{
    if (tid < 16) {
        const uint32_t i = r0 + tid;
        const int32_t f = (i < (uint32_t)T) ? sorted[i] : -1;
        s_tok[tid] = (f < 0) ? -1 : (a_sorted ? (int32_t)i : f / top_k);
    }
    if (tid == 0) {
        int nruns = 0, i = (int)r0;
        while (i < (int)r1) {
            int32_t ee = -1;
            for (int32_t x = 0; x < n_expert; ++x) if (off[x] <= i && i < off[x + 1]) ee = x;
            const int re = (ee < 0) ? (int)r1 : (int)(off[ee + 1] < r1 ? off[ee + 1] : r1);
            s_rs[nruns] = i; s_re[nruns] = re; s_e[nruns] = ee;
            ++nruns; i = re;
        }
        *s_nruns = nruns;
    }
    group_barrier();
}

/* ------------------------------------------------- int8 arm, codebook weights (f16 wave-matrix) */
template <int MR, int WV, int G>
__global__ __launch_bounds__(WV * kWave) R3D_WAVES(WV) void moe_w4nl_kernel(
    const int8_t* __restrict__ a, const float* __restrict__ a_scale,
    const int32_t* __restrict__ sorted, const int32_t* __restrict__ off, R3dMoeTabs tw,
    uint16_t* __restrict__ y, int T, int N, int K, int a_ld, int as_ld, int y_ld,
    int n_expert, int top_k, int a_sorted, int a_group)
{
    __shared__ __align__(16) uint32_t s_a[MR * kPitch];
    __shared__ _Float16 s_tab[16];
    __shared__ int32_t s_tok[MR];
    __shared__ int32_t s_nruns;
    __shared__ int32_t s_rs[MR], s_re[MR], s_e[MR];

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & (kWave - 1);
    const uint32_t wave = tid / kWave;
    const uint32_t r = lane & 15;

    const uint32_t r0 = (uint32_t)blockIdx.y * MR;
    const uint32_t ncol = ((uint32_t)blockIdx.x * WV + wave) * 16;   // the wave's 16 columns
    const uint32_t r1 = (r0 + MR < (uint32_t)T) ? r0 + MR : (uint32_t)T;

    moe_w4nl_setup(sorted, off, r0, r1, tid, T, n_expert, top_k, a_sorted, s_tok, &s_nruns, s_rs,
                   s_re, s_e);
    const int nruns = s_nruns;

    const uint32_t nc = ncol + r;
    const int n_real = (int)(nc < (uint32_t)N ? nc : (uint32_t)N - 1);

    for (int run = 0; run < nruns; ++run) {
        const int rs = s_rs[run], re = s_re[run], e = s_e[run];
        v8float acc = v8float{ 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };
        if (e >= 0) {
        const int cls = e & 1, e2 = e >> 1;
        const uint8_t* wblob = r3d_tab_at(tw.w[cls], e2);   // joined: codes, table
        const uint8_t* sblob = r3d_tab_at(tw.s[cls], e2);   // joined: scale, scale.1
        const RadPlanesEntry* wen = (const RadPlanesEntry*)(wblob + sizeof(RadPlanesHeader));
        const RadPlanesEntry* sen = (const RadPlanesEntry*)(sblob + sizeof(RadPlanesHeader));
        const uint8_t* wrow = wblob + wen[0].offset + (size_t)n_real * (size_t)wen[0].row_bytes;
        const uint8_t* wsb  = sblob + sen[0].offset + (size_t)n_real * (size_t)sen[0].row_bytes;
        const float lvl = *(const float*)(sblob + sen[1].offset);   // scale.1
        if (tid < 16) s_tab[tid] = (_Float16)*(const float*)(wblob + wen[1].offset + 4 * tid);

        for (int b = 0; b < K / kGroup; ++b) {
            const int kt = b * kGroup;

            // Stage 16 rows x 128 i8 of the gathered activation; padding rows read the run's first.
            for (int i = (int)tid; i < MR * (kGroup / 4); i += (WV * kWave)) {
                const int row = i / (kGroup / 4), d = i % (kGroup / 4);
                const int src = (rs <= (int)(r0 + row) && (int)(r0 + row) < re) ? s_tok[row]
                                                                                  : s_tok[rs - (int)r0];
                const int rr = (src < 0) ? 0 : src;
                s_a[(size_t)row * kPitch + d] = *(const uint32_t*)(a + (size_t)rr * a_ld + kt + 4 * d);
            }
            group_barrier();

            const uint32_t* ap = s_a + (size_t)r * kPitch;
            v8float sub = v8float{ 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };
#pragma unroll
            for (int k = 0; k < kGroup; k += 16) {
                const int8_t* a8 = (const int8_t*)(ap + k / 4);
                const uint2 wp = *(const uint2*)(wrow + (kt + k) / 2);   // 8 bytes = 16 nibbles
                v16half fa, fb;
#pragma unroll
                for (int j = 0; j < 16; ++j) fa[j] = (_Float16)(float)a8[j];
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const uint32_t byte = (j < 4) ? ((wp.x >> (8 * j)) & 0xFFu)
                                                  : ((wp.y >> (8 * (j - 4))) & 0xFFu);
                    fb[2 * j]     = s_tab[byte & 0xFu];     // element 2j: the low nibble
                    fb[2 * j + 1] = s_tab[byte >> 4];       // element 2j+1: the high nibble
                }
                sub = wmma_f16(fa, fb, sub);
                if (((k + 16) % G) == 0) {                  // a G-wide group is complete: fold it
                    const int kg = kt + k + 16 - G;         // the group's first k
                    const float sw = e4m3_to_f32(wsb[kg / G]) * lvl;
#pragma unroll
                    for (int g2 = 0; g2 < 8; ++g2) {
                        const int row = (int)(g2 * 2 + (lane >> 4));
                        const int src = (rs <= (int)(r0 + row) && (int)(r0 + row) < re) ? s_tok[row]
                                                                                          : s_tok[rs - (int)r0];
                        const float sa = a_scale[(size_t)(src < 0 ? 0 : src) * as_ld + kg / a_group];
                        acc[g2] += sub[g2] * sa * sw;       // (sub * sa) * sb, libref's order
                        sub[g2] = 0.f;
                    }
                }
            }
            group_barrier();
        }

        }
        // Store only the run's rows.
#pragma unroll
        for (int g2 = 0; g2 < 8; ++g2) {
            const int row = (int)(g2 * 2 + (lane >> 4));
            const int m = (int)(r0 + row);
            if (rs <= m && m < re && nc < (uint32_t)N) y[(size_t)m * y_ld + nc] = f32_to_bf16(acc[g2]);
        }
    }
}

}  // namespace

extern "C" {

/* moe_gemm_q dtype w4nl64a8i8h / w4nl32a8i8h. The weight tables are joined blobs behind a
 * pointer array (stride[0] == 0, the engine's form); the stacked form is refused. */
int r3d_rad_moe_gemm_w4nl(const RadArgs* a, RadStream s)
{
    R3dMoeCall c;
    int rc = r3d_moe_call(a, true, &c);
    if (rc != RAD_OK) return rc;
    const char* dtn = r3d_gets(a, "dtype");
    int grp = 0;
    if (dtn && !std::strcmp(dtn, "w4nl64a8i8h")) grp = 64;
    else if (dtn && !std::strcmp(dtn, "w4nl32a8i8h")) grp = 32;
    if (!grp) return R3D_NO(RAD_E_DTYPE);
    const long long ag = r3d_geti_or(a, "a_group", kGroup);
    if (ag != 128 && ag != 256) return R3D_NO(RAD_E_UNSUPPORTED);
    if (r3d_geti_or(a, "group", kGroup) != kGroup) return R3D_NO(RAD_E_UNSUPPORTED);
    if (!c.a_scale) return R3D_NO(RAD_E_INVAL);
    if (c.a->dtype != RAD_I8 || c.a_scale->dtype != RAD_F32 || c.y->dtype != RAD_BF16)
        return R3D_NO(RAD_E_DTYPE);
    if (c.K % kGroup || c.K % ag) return R3D_NO(RAD_E_SHAPE);   // the N tail clamps
    long long ar = 0, ak = 0, sr = 0, sk = 0;
    if (r3d_rows_of(c.a, &ar, &ak) != RAD_OK || r3d_rows_of(c.a_scale, &sr, &sk) != RAD_OK ||
        sr < ar || sk < c.K / ag)
        return R3D_NO(RAD_E_SHAPE);

    const long long n_even = (c.n_expert + 1) / 2, n_odd = c.n_expert / 2;
    auto tab = [&](const RadTensor* t, uint32_t want, long long n, R3dTab* o) -> int {
        if (!t || !t->data || t->rank < 2 || t->shape[0] < n) return R3D_NO(RAD_E_SHAPE);
        if (t->dtype != want) return R3D_NO(RAD_E_DTYPE);
        if (t->stride[0] != 0) return R3D_NO(RAD_E_STRIDE);
        o->tab = (const void* const*)t->data; o->s0 = 0; o->ld = 0;
        return RAD_OK;
    };
    R3dMoeTabs tw;
    rc = tab(c.w, RAD_U4, n_even, &tw.w[0]);
    if (rc == RAD_OK) rc = tab(c.w_scale, RAD_F8E4M3, n_even, &tw.s[0]);
    if (rc != RAD_OK) return rc;
    if (n_odd == 0) { tw.w[1] = tw.w[0]; tw.s[1] = tw.s[0]; }
    else {
        rc = tab(c.w_odd, RAD_U4, n_odd, &tw.w[1]);
        if (rc == RAD_OK) rc = tab(c.w_odd_scale, RAD_F8E4M3, n_odd, &tw.s[1]);
        if (rc != RAD_OK) return rc;
    }
    const int a_ld = (int)c.a->stride[0], as_ld = (int)c.a_scale->stride[0];
    const int y_ld = (int)c.y->stride[0];
    const int8_t* pa = (const int8_t*)r3d_p(c.a);
    const float* psa = (const float*)r3d_p(c.a_scale);
    const int32_t* ps = (const int32_t*)r3d_p(c.sorted);
    const int32_t* po = (const int32_t*)r3d_p(c.off);
    uint16_t* py = (uint16_t*)r3d_wp(c.y);
    dim3 grid((unsigned)((c.N + 127) / 128), (unsigned)((c.T + 15) / 16)), blk(8 * kWave);
    if (grp == 64)
        moe_w4nl_kernel<16, 8, 64><<<grid, blk, 0, (hipStream_t)s>>>(pa, psa, ps, po, tw, py, (int)c.T, (int)c.N, (int)c.K, a_ld, as_ld, y_ld, (int)c.n_expert, (int)c.top_k, c.a_sorted, (int)ag);
    else
        moe_w4nl_kernel<16, 8, 32><<<grid, blk, 0, (hipStream_t)s>>>(pa, psa, ps, po, tw, py, (int)c.T, (int)c.N, (int)c.K, a_ld, as_ld, y_ld, (int)c.n_expert, (int)c.top_k, c.a_sorted, (int)ag);
    return (int)hipGetLastError();
}

}  // extern "C"
