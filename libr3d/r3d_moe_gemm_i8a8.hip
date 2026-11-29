/* r3d_moe_gemm_i8a8.hip -- moe_gemm_q dtype i8a8 / i8a8h: the grouped int8 GEMM over the expert-sorted rows.
 *
 *   y[T,N] = a[sorted_tok[i] / top_k, :] @ w[e(i)]^T, with a per-(row, 128-of-K) scale fold.
 *
 * int8 activation (an f32 scale per (row, 128 of K)) against int8 experts stored row-major (a bf16
 * scale per (row, 128 of K)), bf16 out. The walk is r3d_moe_gemm_w4a8.hip's int8 arm: 16 (or 8) sorted
 * rows a block, the block's expert runs, the experts as weight tables (r3d_moe_tab.h, the even in
 * `w` / `w_scale`, the odd in `w_odd` / `w_odd_scale`). The weight is already int8, so a lane's 16
 * codes of a K step are one 16-byte load straight into the i32 wave-matrix (v_wmma_i32_16x16x16_iu8):
 * each 128-wide block of K sums exactly in i32 and is folded by (sub * scale_a) * scale_w in f32,
 * the order libref's quant_dot runs, so the result is bit-exact against it. dtype i8a8h is the same
 * kernel: the rotation is in the stored weight and in the activation's quantiser.
 */
#include <hip/hip_runtime.h>

#include "r3d.h"
#include "r3d_args.h"
#include "r3d_common.h"
#include "r3d_launch.h"
#include "r3d_codecs.h"
#include "r3d_moe_tab.h"

namespace {

constexpr int kThreads = 256;           // eight waves
constexpr int kWaves   = kThreads / kWave;
constexpr int kGroup   = 128;           // a scale block: one k tile, eight wmma steps
constexpr int kPitch   = 33;            // dwords a staged row: 33 mod 32 = 1, bank-free

__device__ __forceinline__ float bf16_f32(uint16_t h) { return __builtin_bit_cast(float, uint32_t(h) << 16); }
// The block's rows' source tokens + the expert runs, shared by both arms. `a_sorted` selects the
// gather (token: sorted row i reads a[sorted[i]/top_k]; sorted: a[i]). -1 marks a dropped slot.
__device__ __forceinline__ void moe_i8a8_setup(
    const int32_t* __restrict__ sorted, const int32_t* __restrict__ off, uint32_t r0, uint32_t r1,
    uint32_t tid, uint32_t mr, int T, int n_expert, int top_k, int a_sorted, int32_t* s_tok, int32_t* s_nruns,
    int32_t* s_rs, int32_t* s_re, int32_t* s_e)
{
    if (tid < mr) {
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
template <int MR, int WV>
__global__ __launch_bounds__(WV * kWave) R3D_WAVES(WV) void moe_i8a8_kernel(
    const int8_t* __restrict__ a, const float* __restrict__ a_scale,
    const int32_t* __restrict__ sorted, const int32_t* __restrict__ off, R3dMoeTabs tw,
    uint16_t* __restrict__ y, int T, int N, int K, int a_ld, int as_ld, int y_ld,
    int n_expert, int top_k, int a_sorted)
{
    __shared__ __align__(16) uint32_t s_a[MR * kPitch];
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

    moe_i8a8_setup(sorted, off, r0, r1, tid, MR, T, n_expert, top_k, a_sorted, s_tok, &s_nruns, s_rs,
                   s_re, s_e);
    const int nruns = s_nruns;

    const uint32_t nc = ncol + r;
    const int n_real = (int)(nc < (uint32_t)N ? nc : (uint32_t)N - 1);

    for (int run = 0; run < nruns; ++run) {
        const int rs = s_rs[run], re = s_re[run], e = s_e[run];
        v8float acc = v8float{ 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };
        if (e >= 0) {
        const int cls = e & 1, e2 = e >> 1;
        const uint8_t* wrow = r3d_tab_at(tw.w[cls], e2) + (size_t)n_real * tw.w[cls].ld;
        const uint16_t* wsb = (const uint16_t*)r3d_tab_at(tw.s[cls], e2);
        const int ws_ld = tw.s[cls].ld;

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
            v8int sub = v8int{ 0, 0, 0, 0, 0, 0, 0, 0 };
#pragma unroll
            for (int k = 0; k < kGroup; k += 16) {
                const r3d_u32x4 aq = *(const r3d_u32x4*)(ap + k / 4);
                const r3d_u32x4 wq = *(const r3d_u32x4*)(wrow + kt + k);   // this lane's 16 int8 codes
                sub = wmma_i8(v4int{ (int)aq.x, (int)aq.y, (int)aq.z, (int)aq.w },
                              v4int{ (int)wq.x, (int)wq.y, (int)wq.z, (int)wq.w }, sub);
            }

            // Fold the 128-block's scales: (sub * scale_a[src][b]) * scale_w[e][n][b], libref's order.
            const float sw = bf16_f32(wsb[(size_t)n_real * ws_ld + b]);
#pragma unroll
            for (int g2 = 0; g2 < 8; ++g2) {
                const int row = (int)(g2 * 2 + (lane >> 4));
                const int src = (rs <= (int)(r0 + row) && (int)(r0 + row) < re) ? s_tok[row]
                                                                                  : s_tok[rs - (int)r0];
                const float sa = a_scale[(size_t)(src < 0 ? 0 : src) * as_ld + b];
                acc[g2] += (float)sub[g2] * sa * sw;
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

/* moe_gemm_q dtype i8a8 / i8a8h. The tune's `mrows` (8 or 16) and `wv` (4 or 8) pick the block, as
 * moe_gemm_w4a8's. A 256-wide activation scale group (a_group 256) is refused: this kernel folds one
 * scale per 128 of K. */
int r3d_rad_moe_gemm_i8a8(const RadArgs* a, RadStream s)
{
    R3dMoeCall c;
    int rc = r3d_moe_call(a, true, &c);
    if (rc != RAD_OK) return rc;
    if (!c.a_scale) return R3D_NO(RAD_E_INVAL);
    if (c.a->dtype != RAD_I8 || c.a_scale->dtype != RAD_F32 || c.y->dtype != RAD_BF16)
        return R3D_NO(RAD_E_DTYPE);
    const char* wdt = r3d_gets(a, "dtype");
    if (!wdt || (std::strcmp(wdt, "i8a8") && std::strcmp(wdt, "i8a8h"))) return R3D_NO(RAD_E_DTYPE);
    if (r3d_geti_or(a, "a_group", kGroup) != kGroup) return R3D_NO(RAD_E_UNSUPPORTED);
    if (c.K % kGroup || c.N % 64) return R3D_NO(RAD_E_SHAPE);   // the N tail clamps

    R3dMoeTabs tw;
    rc = r3d_moe_q_tabs(c, RAD_I8, 8, RAD_BF16, 16, c.N, c.K / kGroup, &tw);
    if (rc != RAD_OK) return rc;
    /* A lane loads 16 weight bytes at once: the row pitch and a stacked entry's stride must keep that aligned. */
    for (int i = 0; i < 2; ++i)
        if ((tw.w[i].ld & 15) || (tw.w[i].s0 & 15)) return R3D_NO(RAD_E_STRIDE);
    const int a_ld = (int)c.a->stride[0], as_ld = (int)c.a_scale->stride[0];
    const int y_ld = (int)c.y->stride[0];

    const int8_t*  pa8 = (const int8_t*)r3d_p(c.a);
    const float*   psa = (const float*)r3d_p(c.a_scale);
    const int32_t* ps  = (const int32_t*)r3d_p(c.sorted);
    const int32_t* po  = (const int32_t*)r3d_p(c.off);
    uint16_t*      py  = (uint16_t*)r3d_wp(c.y);
    const int mrows = (int)r3d_geti_or(a, "mrows", 16);
    const int wv    = (int)r3d_geti_or(a, "wv", 8);
    const int ctile = wv * 16;
    dim3 grid((unsigned)((c.N + ctile - 1) / ctile), (unsigned)((c.T + mrows - 1) / mrows)), blk(wv * kWave);
#define I8A8_LAUNCH(MR, WV)                                                                        \
    moe_i8a8_kernel<MR, WV><<<grid, blk, 0, (hipStream_t)s>>>(pa8, psa, ps, po, tw, py, (int)c.T, \
        (int)c.N, (int)c.K, a_ld, as_ld, y_ld, (int)c.n_expert, (int)c.top_k, c.a_sorted)
    if (mrows == 8 && wv == 4)  I8A8_LAUNCH(8, 4);
    else if (mrows == 8)        I8A8_LAUNCH(8, 8);
    else if (wv == 4)           I8A8_LAUNCH(16, 4);
    else                        I8A8_LAUNCH(16, 8);
#undef I8A8_LAUNCH
    return (int)hipGetLastError();
}

}  // extern "C"
