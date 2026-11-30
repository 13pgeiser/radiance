/* Ported from libhalo/halo_model_bf16.hip: logit_softcap (kernels :453-509, launchers :1217-1258, shim :2125-2158) and gelu_mul (kernel :556-572, launcher :1286-1297, shim :2210-2230), verbatim but for the halo_ -> r3dh_ rename. */
#include "r3dh_args.h"
#include "r3dh_chain.h"
#include "r3dh_common.h"
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstring>

namespace {
constexpr uint32_t kThreads = 256;

// ---------------------------------------------------------------------------- logit_softcap
// ref_logit_softcap: y = cap * tanh(x / cap), the final-logit softcap. Row-wise with a pitch like
// sigmoid; on a contiguous buffer x_ld == n.
//
// A row is spread over gridDim.y blocks: it is a vocabulary shard (65536 wide at Gemma 4's tp 4)
// and decode has few rows, so one block per row leaves most CUs idle (~85 us at one row on an
// R9700). Elementwise, so the split changes no bits.
__global__ __launch_bounds__(kThreads) void logit_softcap_kernel(
    const uint16_t* __restrict__ x, uint16_t* __restrict__ y,
    uint32_t n, float cap, uint32_t x_ld, uint32_t y_ld) {
    const uint32_t m = blockIdx.x;
    const uint16_t* __restrict__ xr = x + (size_t)m * x_ld;
    uint16_t* __restrict__ yr = y + (size_t)m * y_ld;
    for (uint32_t i = blockIdx.y * kThreads + threadIdx.x; i < n; i += gridDim.y * kThreads)
        yr[i] = f32_to_bf16(cap * tanhf(bf16_to_f32(xr[i]) / cap));
}

/* The f32 leg, for logits the gemm writes as f32. Same shape as the bf16 leg, with no rounding. */
__global__ __launch_bounds__(kThreads) void logit_softcap_kernel_f32(
    const float* __restrict__ x, float* __restrict__ y,
    uint32_t n, float cap, uint32_t x_ld, uint32_t y_ld) {
    const uint32_t m = blockIdx.x;
    const float* __restrict__ xr = x + (size_t)m * x_ld;
    float* __restrict__ yr = y + (size_t)m * y_ld;
    for (uint32_t i = blockIdx.y * kThreads + threadIdx.x; i < n; i += gridDim.y * kThreads)
        yr[i] = cap * tanhf(xr[i] / cap);
}

/* The chained forms of both legs (RadKernelChainFn): the same loop between the wait and the add. */
__global__ __launch_bounds__(kThreads) void r3dh_r4dchain_logit_softcap(
    const uint16_t* __restrict__ x, uint16_t* __restrict__ y,
    uint32_t n, float cap, uint32_t x_ld, uint32_t y_ld) {
    r3dh_chain_wait();
    const uint32_t m = blockIdx.x;
    const uint16_t* __restrict__ xr = x + (size_t)m * x_ld;
    uint16_t* __restrict__ yr = y + (size_t)m * y_ld;
    for (uint32_t i = blockIdx.y * kThreads + threadIdx.x; i < n; i += gridDim.y * kThreads)
        yr[i] = f32_to_bf16(cap * tanhf(bf16_to_f32(xr[i]) / cap));
    r3dh_chain_done();
}
__global__ __launch_bounds__(kThreads) void r3dh_r4dchain_logit_softcap_f32(
    const float* __restrict__ x, float* __restrict__ y,
    uint32_t n, float cap, uint32_t x_ld, uint32_t y_ld) {
    r3dh_chain_wait();
    const uint32_t m = blockIdx.x;
    const float* __restrict__ xr = x + (size_t)m * x_ld;
    float* __restrict__ yr = y + (size_t)m * y_ld;
    for (uint32_t i = blockIdx.y * kThreads + threadIdx.x; i < n; i += gridDim.y * kThreads)
        yr[i] = cap * tanhf(xr[i] / cap);
    r3dh_chain_done();
}

/* Blocks per softcap row: eight elements a thread, at most 64 blocks. */
static uint32_t softcap_blocks_per_row(int n) {
    uint32_t b = (uint32_t)((n + kThreads * 8 - 1) / (kThreads * 8));
    return b < 1 ? 1 : (b > 64 ? 64 : b);
}
// ---------------------------------------------------------------------------- gelu_mul
// ref_gelu_mul: y[.., i] = gelu_tanh(gu[.., i]) * gu[.., n + i], gate first as in silu_mul. The tanh
// GELU (gemma's gelu_pytorch_tanh), not erf, with the same constants as the gemm_nt_bias
// "gelu_tanh" epilogue so the two agree bit for bit.
__global__ __launch_bounds__(kThreads) void gelu_mul_kernel(
    const uint16_t* __restrict__ gu, uint16_t* __restrict__ y,
    uint32_t n, uint32_t gu_ld, uint32_t y_ld) {
    const uint32_t m = blockIdx.x;
    const uint16_t* __restrict__ gr = gu + (size_t)m * gu_ld;
    uint16_t* __restrict__ yr = y + (size_t)m * y_ld;
    for (uint32_t i = threadIdx.x; i < n; i += kThreads) {
        const float g = bf16_to_f32(gr[i]);
        const float k0 = 0.7978845608028654f, k1 = 0.044715f;
        const float gelu = 0.5f * g * (1.0f + tanhf(k0 * (g + k1 * g * g * g)));
        yr[i] = f32_to_bf16(gelu * bf16_to_f32(gr[n + i]));
    }
}
}  // namespace
/* `chain`: the chained form (the plugin entry, where the row resolved with `chain`). */
static int logit_softcap_bf16_emit(long x, long y, int M, int n, float cap,
                                   int x_ld, int y_ld, long stream, bool chain) {
    if (!x || !y) return -1;
    if (M <= 0 || n <= 0) return -2;
    if (!(cap > 0.0f)) return -3;
    if (!x_ld) x_ld = n;
    if (!y_ld) y_ld = n;
    hipLaunchKernelGGL((chain ? r3dh_r4dchain_logit_softcap : logit_softcap_kernel),
                       dim3((uint32_t)M, softcap_blocks_per_row(n)),
                       dim3(kThreads), 0,
                       (hipStream_t)stream,
                       (const uint16_t*)x, (uint16_t*)y, (uint32_t)n, cap,
                       (uint32_t)x_ld, (uint32_t)y_ld);
    return hipGetLastError() == hipSuccess ? 0 : -4;
}

extern "C" int r3dh_logit_softcap_bf16(long x, long y, int M, int n, float cap,
                                      int x_ld, int y_ld, long stream) {
    return logit_softcap_bf16_emit(x, y, M, n, cap, x_ld, y_ld, stream, false);
}

static int logit_softcap_f32_emit(long x, long y, int M, int n, float cap,
                                  int x_ld, int y_ld, long stream, bool chain) {
    if (!x || !y) return -1;
    if (M <= 0 || n <= 0) return -2;
    if (!(cap > 0.0f)) return -3;
    if (!x_ld) x_ld = n;
    if (!y_ld) y_ld = n;
    hipLaunchKernelGGL((chain ? r3dh_r4dchain_logit_softcap_f32 : logit_softcap_kernel_f32),
                       dim3((uint32_t)M, softcap_blocks_per_row(n)),
                       dim3(kThreads), 0,
                       (hipStream_t)stream,
                       (const float*)x, (float*)y, (uint32_t)n, cap,
                       (uint32_t)x_ld, (uint32_t)y_ld);
    return hipGetLastError() == hipSuccess ? 0 : -4;
}

extern "C" int r3dh_logit_softcap_f32(long x, long y, int M, int n, float cap,
                                     int x_ld, int y_ld, long stream) {
    return logit_softcap_f32_emit(x, y, M, n, cap, x_ld, y_ld, stream, false);
}
// GELU-gated product, the gemma FFN activation. Same shape and gate order as silu_mul; tanh GELU to
// match ref_gelu_mul's act_gelu_tanh.
extern "C" int r3dh_gelu_mul_bf16(long gu, long y, int M, int n, int gu_ld, int y_ld, long stream) {
    if (!gu || !y) return -1;
    if (M <= 0 || n <= 0) return -2;
    if (!gu_ld) gu_ld = 2 * n;
    if (!y_ld) y_ld = n;
    hipLaunchKernelGGL(gelu_mul_kernel, dim3((uint32_t)M), dim3(kThreads), 0, (hipStream_t)stream,
                       (const uint16_t*)gu, (uint16_t*)y, (uint32_t)n,
                       (uint32_t)gu_ld, (uint32_t)y_ld);
    return hipGetLastError() == hipSuccess ? 0 : -4;
}
/* bf16 is the only activation width these kernels read. */
static inline int dt_bf16(const RadTensor* t) {
    return (t && t->dtype == RAD_BF16) ? RAD_OK : RAD_E_DTYPE;
}
#define R3DH_NEED(x) do { const int _s = (x); if (_s != RAD_OK) return R3DH_NO(_s); } while (0)
/* ------------------------------------------------------------------ logit_softcap */

extern "C" int r3dh_rad_logit_softcap(const RadArgs* a, RadStream s) {
    const RadTensor* x = r3dh_opt(a, 0);
    const RadTensor* y = r3dh_opt(a, 1);
    if (!x || !y) return R3DH_NO(RAD_E_INVAL);
    /* Two legs: bf16 logits, or f32 logits as the gemm hands the sampler. */
    const bool leg_bf16 = (x->dtype == RAD_BF16) && (y->dtype == RAD_BF16);
    const bool leg_f32  = (x->dtype == RAD_F32)  && (y->dtype == RAD_F32);
    if (!leg_bf16 && !leg_f32) return R3DH_NO(RAD_E_DTYPE);

    /* Gemma 4 issues cap 30.0; the default serves direct calls. A zero cap would divide by zero
     * in every lane. */
    const float cap = (float)r3dh_getf(a, "cap", 30.0);
    if (!(cap > 0.0f)) return R3DH_NO(RAD_E_INVAL);

    /* Row-wise with a pitch, as sigmoid. */
    const long long n = r3dh_geti_or(a, "n", r3dh_dim(y, (int)y->rank - 1));
    if (n <= 0) return R3DH_NO(RAD_E_SHAPE);
    long long M = 0, My = 0;
    const long long x_ld = r3dh_rows_pitch(x, n, &M);
    const long long y_ld = r3dh_rows_pitch(y, n, &My);
    if (x_ld < 0 || y_ld < 0) return R3DH_NO(RAD_E_STRIDE);
    if (M <= 0 || My < M) return R3DH_NO(RAD_E_SHAPE);

    /* The chained form at decode heights, where the row resolved with `chain`. */
    const bool ch = r3dh_geti_or(a, "chain", 0) != 0 && M <= 64;
    const int rc = leg_bf16
        ? logit_softcap_bf16_emit(r3dh_addr(x), r3dh_addr(y), (int)M, (int)n, cap,
                                  (int)x_ld, (int)y_ld, (long)(uintptr_t)s, ch)
        : logit_softcap_f32_emit(r3dh_addr(x), r3dh_addr(y), (int)M, (int)n, cap,
                                 (int)x_ld, (int)y_ld, (long)(uintptr_t)s, ch);
    return rc == 0 ? RAD_OK : RAD_E_DEVICE;
}
/* ------------------------------------------------------------------ gelu_mul */

extern "C" int r3dh_rad_gelu_mul(const RadArgs* a, RadStream s) {
    const RadTensor* gu = r3dh_opt(a, 0);
    const RadTensor* y  = r3dh_opt(a, 1);
    if (!gu || !y) return R3DH_NO(RAD_E_INVAL);
    R3DH_NEED(dt_bf16(gu));
    R3DH_NEED(dt_bf16(y));

    const long long n = r3dh_geti_or(a, "n", r3dh_dim(y, (int)y->rank - 1));
    if (n <= 0) return R3DH_NO(RAD_E_SHAPE);
    long long M = 0, Mg = 0;
    const long long y_ld  = r3dh_rows_pitch(y, n, &M);
    const long long gu_ld = r3dh_rows_pitch(gu, 2 * n, &Mg);
    if (y_ld < 0 || gu_ld < 0) return R3DH_NO(RAD_E_STRIDE);
    if (M <= 0 || Mg < M) return R3DH_NO(RAD_E_SHAPE);

    const int rc = r3dh_gelu_mul_bf16(r3dh_addr(gu), r3dh_addr(y), (int)M, (int)n, (int)gu_ld, (int)y_ld,
                                     (long)(uintptr_t)s);
    return rc == 0 ? RAD_OK : RAD_E_DEVICE;
}
