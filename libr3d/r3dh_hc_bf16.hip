/* Ported from libhalo/halo_hc_bf16.hip, verbatim but for the halo_ -> r3dh_ rename. */
// r3dh_hc_bf16.hip -- the gated residual (hyper-connections): hc_enter and hc_write.
//
// Qwen4-Exp carries a residual stream `hc` times the model width, with no pre-norm and no residual
// add: every block reads a data-dependent mix of the hc sub-streams and writes its output back into
// all of them with hc data-dependent gains. Schema: docs/OPS.md; composition:
// arch/common/rad_block_hc.h.
//
// `hc_enter` starts the stream (the embedding lookup's result copied into every sub-stream), and
// `hc_write` adds a block's gated product back into every sub-stream, in place on the unnormed
// stream. `hc_read` and `hc_project` are not ported.
//
// Returns a negative code instead of throwing, for the reason given in r3dh_gemm_fp8a8.hip.
#include "r3dh_chain.h"
#include "r3dh.h"
#include "r3dh_args.h"
#include "r3dh_emit.h"
#include "r3dh_common.h"
#include "r3dh_gdn_args.h"
#include "r3dh_gdn_wmma.h"
#include <cstdint>

namespace {

constexpr int kWave    = 32;
constexpr int kThreads = 256;
constexpr int kWaves   = kThreads / kWave;
constexpr int kHcMax   = 8;      // streams; the reference refuses hc <= 1 and nothing needs > 8

/* ============================================================== hc_enter
 *
 * h[c][i] = x[i] for every stream. One launch per step; its own op because the embedding lookup's
 * weight is [vocab, n] and a wide output would need a different weight shape. */
__global__ __launch_bounds__(kThreads)
void hc_enter_kernel(const unsigned short* __restrict__ x, unsigned short* __restrict__ h,
                     long rows, long n, int hc, long xrow, long hrow) {
    const long r = blockIdx.y;
    if (r >= rows) return;
    const unsigned short* xp = x + r * xrow;
    unsigned short*       hp = h + r * hrow;
    for (long i = (long)blockIdx.x * kThreads + threadIdx.x; i < n; i += (long)gridDim.x * kThreads) {
        const unsigned short v = xp[i];
        for (int c = 0; c < hc; ++c) hp[(long)c * n + i] = v;
    }
}

/* ============================================================== hc_write
 *
 * h[c][i] += inj[c] * y[i], in place on the unnormed stream: the read's normalisation feeds the
 * block input and gates only, never the residual. */
__device__ __forceinline__ void hc_write_kernel_body(const unsigned short* __restrict__ y, const unsigned short* __restrict__ inj,
                     unsigned short* __restrict__ h,
                     long rows, long n, int hc, long yrow, long irow, long hrow) {
    const long r = blockIdx.y;
    if (r >= rows) return;
    /* Gains go through LDS, not a register array: with a runtime `hc`, `g[c]` would be a dynamic
     * private index, which the compiler spills to scratch. */
    __shared__ float s_g[kHcMax];
    if ((int)threadIdx.x < hc) s_g[threadIdx.x] = bf2f(inj[r * irow + threadIdx.x]);
    __syncthreads();
    const unsigned short* yp = y + r * yrow;
    unsigned short*       hp = h + r * hrow;
    for (long i = (long)blockIdx.x * kThreads + threadIdx.x; i < n; i += (long)gridDim.x * kThreads) {
        const float v = bf2f(yp[i]);
        for (int c = 0; c < hc; ++c) {
            unsigned short* p = hp + (long)c * n + i;
            *p = f2bf(bf2f(*p) + s_g[c] * v);
        }
    }
}

/* hc_write_kernel's chained form (r3dh_chain.h): the body above, bracketed so every block waits once and adds once. */
template <class CH = HaloUnchained>
__global__ __launch_bounds__(kThreads)
void hc_write_kernel(const unsigned short* __restrict__ y, const unsigned short* __restrict__ inj,
                     unsigned short* __restrict__ h,
                     long rows, long n, int hc, long yrow, long irow, long hrow) {
    if (CH::on) r3dh_chain_wait();
    hc_write_kernel_body(y, inj, h, rows, n, hc, yrow, irow, hrow);
    if (CH::on) r3dh_chain_done();
}
}  // namespace

enum { HCE_X = 0, HCE_H };
enum { HCW_Y = 0, HCW_INJ, HCW_H };
enum { HCR_H = 0, HCR_W, HCR_DOWN, HCR_UP, HCR_INJW, HCR_X, HCR_INJ, HCR_Q, HCR_S, HCR_RQ, HCR_RS };


static int hc_common(const RadArgs* a, const RadTensor* h, long long* rows, long long* n,
                     long long* hc, long long* hrow, long long hc_min = 2) {
    *n  = r3dh_geti_or(a, "n", 0);
    *hc = r3dh_geti_or(a, "hc", 0);
    if (*n <= 0 || *hc < hc_min || *hc > kHcMax) return R3DH_NO(RAD_E_SHAPE);
    const long long HN = *n * *hc;
    *hrow = r3dh_rows_pitch(h, HN, rows);
    if (*hrow < 0 || *rows <= 0) return R3DH_NO(RAD_E_STRIDE);
    return RAD_OK;
}

extern "C" int r3d_rad_hc_enter(const RadArgs* a, RadStream s) {
    const RadTensor* x = r3dh_opt(a, HCE_X);
    const RadTensor* h = r3dh_opt(a, HCE_H);
    if (!x || !h) return R3DH_NO(RAD_E_INVAL);
    R3DH_DT(x, RAD_BF16); R3DH_DT(h, RAD_BF16);
    long long rows = 0, n = 0, hc = 0, hrow = 0;
    const int rc = hc_common(a, h, &rows, &n, &hc, &hrow);
    if (rc != RAD_OK) return rc;
    long long xrows = 0;
    const long long xrow = r3dh_rows_pitch(x, n, &xrows);
    if (xrow < 0 || xrows < rows) return R3DH_NO(RAD_E_STRIDE);

    const unsigned blocks = (unsigned)((n + kThreads - 1) / kThreads);
    hipLaunchKernelGGL(hc_enter_kernel, dim3(blocks, (unsigned)rows), dim3(kThreads), 0,
                       (hipStream_t)s, (const unsigned short*)x->data, (unsigned short*)h->data,
                       (long)rows, (long)n, (int)hc, (long)xrow, (long)hrow);
    return (int)hipGetLastError();
}

extern "C" int r3d_rad_hc_write(const RadArgs* a, RadStream stream) {
    const RadTensor* y   = r3dh_opt(a, HCW_Y);
    const RadTensor* inj = r3dh_opt(a, HCW_INJ);
    const RadTensor* h   = r3dh_opt(a, HCW_H);
    if (!y || !inj || !h) return R3DH_NO(RAD_E_INVAL);
    R3DH_DT(y, RAD_BF16); R3DH_DT(inj, RAD_BF16); R3DH_DT(h, RAD_BF16);
    long long rows = 0, n = 0, hc = 0, hrow = 0;
    const int rc = hc_common(a, h, &rows, &n, &hc, &hrow);
    if (rc != RAD_OK) return rc;
    long long yrows = 0, irows = 0;
    const long long yrow = r3dh_rows_pitch(y, n, &yrows);
    const long long irow = r3dh_rows_pitch(inj, hc, &irows);
    if (yrow < 0 || irow < 0 || yrows < rows || irows < rows) return R3DH_NO(RAD_E_STRIDE);

    const unsigned blocks = (unsigned)((n + kThreads - 1) / kThreads);
    /* The chained form (r3dh_chain.h) where the row resolved with `chain`. */
#define R3DH_HCW(CH)                                                                              \
    R3DH_EMIT(stream, hc_write_kernel<CH>, dim3(blocks, (unsigned)rows), dim3(kThreads), 0,       \
              (const unsigned short*)y->data, (const unsigned short*)inj->data,                   \
              (unsigned short*)h->data, (long)rows, (long)n, (int)hc, (long)yrow, (long)irow,      \
              (long)hrow)
    const int erc = r3dh_geti_or(a, "chain", 0) != 0 && rows <= 64 ? R3DH_HCW(r4dchain)
                                                                  : R3DH_HCW(HaloUnchained);
#undef R3DH_HCW
    return erc;
}
