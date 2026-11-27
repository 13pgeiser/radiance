/* cdna_gdn_norm.hip -- the gated RMS norm a gated-delta-net layer applies to its output before
 * the out projection (gdn_gated_rmsnorm), for AMD CDNA1 (gfx908, Instinct MI100, Wave64):
 *
 *     o[r][d] = x[r][d] * rsqrt(mean_d(x[r][:]^2) + eps) * w[d] * act(z[r][d])
 *
 * one row per (token, head), act silu or sigmoid (libref/ref_gdn.cpp). One wave64 per row,
 * channels / 64 contiguous channels per lane, so the reduction is a barrier-free wave sum and each
 * lane does one vector access per operand. Four rows per wave, sixteen per 256-thread workgroup.
 *
 * Every operand is addressed per (token, head) row: [T, heads, ch], a flat [T, heads*ch] row, or
 * [rows, ch], each at its own strides, so the gate may be the column slice of a fused [q|k|v|z]
 * projection (docs/OPS.md) and `o` may alias `x` (the block runs it in place).
 */

#include <hip/hip_runtime.h>
#include <math.h>
#include <stdint.h>

#include "cdna_plugin.h"
#include "cdna_common.h"
#include "cdna_codecs.h"
#include "cdna_args.h"
#include "cdna_launch.h"

namespace {

enum : int { kGnWaves = 4, kGnThreads = kGnWaves * kWave, kGnRpw = 4, kGnRows = kGnWaves * kGnRpw };

/* Row r of an operand at (r / heads) * tok + (r % heads) * head. */
struct GnView {
    long long heads, tok, head;
};

/* The host collapses a dense head axis (tok == heads * head) to heads == 1, and checks that rows
 * fit 32 bits, so the split is a 32-bit divide only for a genuinely strided view. */
__device__ __forceinline__ long long gn_off(const GnView& v, long long r)
{
    if (v.heads == 1) return r * v.tok;
    const uint32_t ru = (uint32_t)r, hu = (uint32_t)v.heads;
    const uint32_t t = ru / hu;
    return (long long)t * v.tok + (long long)(ru - t * hu) * v.head;
}

template <int DPL> struct GnVec;
template <> struct GnVec<1> { using T = uint16_t; };
template <> struct GnVec<2> { using T = uint32_t; };
template <> struct GnVec<4> { using T = uint2; };
template <> struct GnVec<8> { using T = uint4; };

template <int DPL>
__device__ __forceinline__ void gn_load(const uint16_t* p, float* out)
{
    typename GnVec<DPL>::T raw = *(const typename GnVec<DPL>::T*)p;
    const uint16_t* h = (const uint16_t*)&raw;
#pragma unroll
    for (int i = 0; i < DPL; ++i) out[i] = bf16_to_f32(h[i]);
}

template <int DPL>
__device__ __forceinline__ void gn_store(uint16_t* p, const float* in)
{
    typename GnVec<DPL>::T raw;
    uint16_t* h = (uint16_t*)&raw;
#pragma unroll
    for (int i = 0; i < DPL; ++i) h[i] = f32_to_bf16(in[i]);
    *(typename GnVec<DPL>::T*)p = raw;
}

/* x and o may alias (in place): no __restrict__ on them. Each wave takes kGnRpw consecutive rows
 * and issues all their loads before the first reduction, so a short-lived wave still keeps a few
 * KiB in flight. */
template <int DPL, int ACT, int WF32>
__global__ void __launch_bounds__(kGnThreads)
gdn_gated_rmsnorm_kernel(const uint16_t* x, const uint16_t* __restrict__ z,
                         const void* __restrict__ w, uint16_t* o, long long rows,
                         GnView xv, GnView zv, GnView ov, float eps)
{
    constexpr int CH = DPL * kWave;
    const int lane = (int)threadIdx.x & (kWave - 1);
    const long long r0 = ((long long)blockIdx.x * kGnWaves + (int)threadIdx.x / kWave) * kGnRpw;
    if (r0 >= rows) return;
    const int d0 = lane * DPL;

    float ws[DPL];
#pragma unroll
    for (int i = 0; i < DPL; ++i)
        ws[i] = WF32 ? ((const float*)w)[d0 + i] : bf16_to_f32(((const uint16_t*)w)[d0 + i]);

    float xs[kGnRpw][DPL], zs[kGnRpw][DPL];
#pragma unroll
    for (int j = 0; j < kGnRpw; ++j)
        if (r0 + j < rows) {
            gn_load<DPL>(x + gn_off(xv, r0 + j) + d0, xs[j]);
            gn_load<DPL>(z + gn_off(zv, r0 + j) + d0, zs[j]);
        }
#pragma unroll
    for (int j = 0; j < kGnRpw; ++j) {
        if (r0 + j >= rows) break;
        float ss = 0.0f;
#pragma unroll
        for (int i = 0; i < DPL; ++i) ss += xs[j][i] * xs[j][i];
        ss = wave_sum(ss);
        const float sc = 1.0f / sqrtf(ss / (float)CH + eps);
        float out[DPL];
#pragma unroll
        for (int i = 0; i < DPL; ++i) {
            const float sg = __builtin_amdgcn_rcpf(1.0f + __expf(-zs[j][i]));
            out[i] = xs[j][i] * sc * ws[i] * (ACT ? sg : zs[j][i] * sg);
        }
        gn_store<DPL>(o + gn_off(ov, r0 + j) + d0, out);
    }
}

/* (token, head) row addressing of one operand. The innermost axis must be dense. */
static bool gn_view(const RadTensor* t, long long ch, long long rows, int dpl, GnView* v)
{
    if (!t || t->rank < 1 || t->dtype != RAD_BF16) return false;
    const int r = (int)t->rank;
    if (t->shape[r - 1] > 1 && t->stride[r - 1] != 1) return false;
    v->heads = 1; v->head = 0;
    if (r == 1) {
        if (t->shape[0] < rows * ch) return false;
        v->tok = ch;
    } else if (t->shape[r - 1] == ch && r == 2) {
        if (t->shape[0] < rows) return false;
        v->tok = t->stride[0];
    } else if (t->shape[r - 1] == ch && r == 3) {
        v->heads = t->shape[1]; v->tok = t->stride[0]; v->head = t->stride[1];
        if (v->heads <= 0 || t->shape[0] * v->heads < rows) return false;
    } else if (r == 2 && t->shape[1] % ch == 0) {
        v->heads = t->shape[1] / ch; v->tok = t->stride[0]; v->head = ch;
        if (t->shape[0] * v->heads < rows) return false;
    } else if (cdna_contig(t) && cdna_numel(t) >= rows * ch) {
        v->tok = ch;
    } else {
        return false;
    }
    if (v->heads > 1 && v->tok == v->heads * v->head) { v->tok = v->head; v->heads = 1; }
    if (v->heads == 1) v->head = 0;
    return (v->tok % dpl) == 0 && (v->head % dpl) == 0 && cdna_aligned(t->data, 2 * dpl);
}

}  // namespace

/* gdn_gated_rmsnorm: x, z, w -> o. */
extern "C" int cdna_rad_gdn_gated_rmsnorm(const RadArgs* a, RadStream stream)
{
    if (!a || a->n_t < 4) return CDNA_NO(RAD_E_INVAL);
    const RadTensor* x = cdna_opt(a, 0);
    const RadTensor* z = cdna_opt(a, 1);
    const RadTensor* w = cdna_opt(a, 2);
    const RadTensor* o = cdna_opt(a, 3);
    if (!x || !z || !w || !o) return CDNA_NO(RAD_E_INVAL);
    if (x->dtype != RAD_BF16 || z->dtype != RAD_BF16 || o->dtype != RAD_BF16)
        return CDNA_NO(RAD_E_DTYPE);
    if (w->dtype != RAD_F32 && w->dtype != RAD_BF16) return CDNA_NO(RAD_E_DTYPE);

    const long long ch = cdna_geti_or(a, "channels", w->rank ? w->shape[w->rank - 1] : 0);
    if (ch != 64 && ch != 128 && ch != 256 && ch != 512) return CDNA_NO(RAD_E_SHAPE);
    const int dpl = (int)(ch / kWave);
    if (cdna_numel(w) < ch || !cdna_contig(w)) return CDNA_NO(RAD_E_SHAPE);
    const long long rows = cdna_numel(x) / ch;
    if (rows <= 0 || rows > 0x7fffffffLL || cdna_numel(x) % ch) return CDNA_NO(RAD_E_SHAPE);

    const char* act_s = cdna_gets(a, "act");
    int act = 0;
    if (!act_s || !strcmp(act_s, "silu")) act = 0;
    else if (!strcmp(act_s, "sigmoid")) act = 1;
    else return CDNA_NO(RAD_E_INVAL);

    GnView xv, zv, ov;
    if (!gn_view(x, ch, rows, dpl, &xv) || !gn_view(z, ch, rows, dpl, &zv) ||
        !gn_view(o, ch, rows, dpl, &ov))
        return CDNA_NO(RAD_E_STRIDE);
    /* A head axis on x must agree with the gate's, or rows would interleave silently. */
    if (xv.heads > 1 && zv.heads > 1 && xv.heads != zv.heads) return CDNA_NO(RAD_E_SHAPE);

    const float eps = (float)cdna_getf_or(a, "eps", 1e-6);
    const long long nblk = (rows + kGnRows - 1) / kGnRows;
    if (nblk > 0x7fffffffLL) return CDNA_NO(RAD_E_SHAPE);
    hipStream_t s = (hipStream_t)(uintptr_t)stream;
    const int wf32 = w->dtype == RAD_F32;

#define GN_L(D, A, W)                                                                          \
    CDNA_KLAUNCH(CDNA_KNAME((gdn_gated_rmsnorm_kernel<D, A, W>)), dim3((unsigned)nblk),         \
                 dim3(kGnThreads), s, (const uint16_t*)x->data, (const uint16_t*)z->data,       \
                 w->data, (uint16_t*)o->data, rows, xv, zv, ov, eps)
#define GN_AW(D)                                                                               \
    do {                                                                                       \
        if (act) { if (wf32) GN_L(D, 1, 1); else GN_L(D, 1, 0); }                              \
        else     { if (wf32) GN_L(D, 0, 1); else GN_L(D, 0, 0); }                              \
    } while (0)
    switch (dpl) {
        case 1:  GN_AW(1); break;
        case 2:  GN_AW(2); break;
        case 4:  GN_AW(4); break;
        default: GN_AW(8); break;
    }
#undef GN_AW
#undef GN_L
    return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
}
