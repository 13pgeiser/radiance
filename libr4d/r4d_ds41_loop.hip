// r4d_ds41_loop.hip -- DeepSeek-V4.1 looped depth's Entry and LoopCD (docs/LOOPED-DEPTH.md §2).
//
//   ds41_loop_entry_prep  pair[r] = [s/rms(s), a/rms(a)], stats[r] = {rms(a), rms(s), rms(ns)}
//   ds41_loop_entry_mix   out = a + (tanh_gs[j]*(s_hat - a) + gm[j]*delta),
//                         s_hat = (s/rms(s)) * (rms(a)/rms(ns)), a where the bracket is zero
//   ds41_loop_cd          pushed = s + omega*(s - ref), out = pushed * (rms(s)/rms(pushed));
//                         omega 0 copies s
//   loop_mix              out = x + (cx[j]*x + cd[j]*delta + cs[j]*(s/rms(s))*rms(x)), x where the
//                         bracket is zero; s and cs absent together (the looped Qwen4-Exp mixer)
//
// A row r is one (token t, stream j), r = t*hc + j: columns [j*n, (j+1)*n) of the [M, hc*n]
// operands, row r of the [M*hc, ...] ones. rms(x) = sqrt(mean(x^2) + eps). f32 throughout, each
// output rounded once (RNE). libref/ref_mhc.cpp is the oracle; only the order of a row's sum of
// squares differs (a thread's strided partial, a wave butterfly, then the waves in order).
//
// prep, cd and loop_mix: one 256-thread workgroup a row (grid-strided). mix: one thread a column,
// a grid row a row, no reduction.
#include "r4d.h"
#include "r4d_args.h"
#include "r4d_common.h"
#include "r4d_emit.h"
#include "r4d_plugin.h"

#include <hip/hip_runtime.h>

#include <climits>
#include <initializer_list>
#include <cstdint>

namespace {

constexpr int kLoopT = 256, kLoopW = kLoopT / 32;

/* The workgroup's sum, every thread the same value. The first barrier frees lds from the last call. */
__device__ __forceinline__ float loop_block_sum(float v, float* lds) {
    v = r4d_wave_sum(v);
    __syncthreads();
    if ((threadIdx.x & 31u) == 0) lds[threadIdx.x >> 5] = v;
    __syncthreads();
    float s = 0.0f;
#pragma unroll
    for (int w = 0; w < kLoopW; ++w) s += lds[w];
    return s;
}

__global__ __launch_bounds__(kLoopT) void loop_entry_prep_kernel(
    const uint16_t* __restrict__ a, long long ald, const uint16_t* __restrict__ s, long long sld,
    uint16_t* __restrict__ pair, long long pld, float* __restrict__ st, long long stld, int n,
    int hc, long long R, float eps) {
    __shared__ float lds[kLoopW];
    for (long long r = blockIdx.x; r < R; r += gridDim.x) {
        const long long t = r / hc, c0 = (r % hc) * (long long)n;
        const uint16_t* ar = a + t * ald + c0;
        const uint16_t* sr = s + t * sld + c0;
        float sa = 0.0f, ss = 0.0f;
        for (int i = (int)threadIdx.x; i < n; i += kLoopT) {
            const float x = bf16_to_f32(ar[i]), y = bf16_to_f32(sr[i]);
            sa += x * x;
            ss += y * y;
        }
        sa = loop_block_sum(sa, lds);
        ss = loop_block_sum(ss, lds);
        const float ra = sqrtf(sa / (float)n + eps), rs = sqrtf(ss / (float)n + eps);
        uint16_t* pr = pair + r * pld;
        float sn = 0.0f;
        for (int i = (int)threadIdx.x; i < n; i += kLoopT) {
            const float ns = bf16_to_f32(sr[i]) / rs;
            sn += ns * ns;
            pr[i] = f32_to_bf16(ns);
            pr[n + i] = f32_to_bf16(bf16_to_f32(ar[i]) / ra);
        }
        sn = loop_block_sum(sn, lds);
        if (threadIdx.x == 0) {
            float* o = st + r * stld;
            o[0] = ra;
            o[1] = rs;
            o[2] = sqrtf(sn / (float)n + eps);
        }
    }
}

__global__ __launch_bounds__(kLoopT) void loop_entry_mix_kernel(
    const uint16_t* a, long long ald, const uint16_t* __restrict__ s, long long sld,
    const uint16_t* __restrict__ d, long long dld, const float* __restrict__ tg,
    const float* __restrict__ gm, const float* __restrict__ st, long long stld, uint16_t* out,
    long long old, int n, int hc, long long R) {
    const int i = (int)(blockIdx.x * kLoopT + threadIdx.x);
    if (i >= n) return;
    for (long long r = blockIdx.y; r < R; r += gridDim.y) {
        const long long t = r / hc, j = r % hc, c = j * n + i;
        const float* q = st + r * stld;
        const uint16_t ab = a[t * ald + c];
        const float av = bf16_to_f32(ab);
        const float sh = (bf16_to_f32(s[t * sld + c]) / q[1]) * (q[0] / q[2]);
        const float u = tg[c] * (sh - av) + gm[c] * bf16_to_f32(d[r * dld + i]);
        out[t * old + c] = u == 0.0f ? ab : f32_to_bf16(av + u);   /* zero gates: a's own bits */
    }
}

__global__ __launch_bounds__(kLoopT) void loop_cd_kernel(
    const uint16_t* s, long long sld, const uint16_t* __restrict__ ref, long long rld,
    uint16_t* out, long long old, int n, int hc, long long R, float eps, float om) {
    __shared__ float lds[kLoopW];
    for (long long r = blockIdx.x; r < R; r += gridDim.x) {
        const long long t = r / hc, c0 = (r % hc) * (long long)n;
        const uint16_t* sr = s + t * sld + c0;
        const uint16_t* rr = ref + t * rld + c0;
        uint16_t* orow = out + t * old + c0;
        if (om == 0.0f) {
            for (int i = (int)threadIdx.x; i < n; i += kLoopT) orow[i] = sr[i];
            continue;
        }
        float ss = 0.0f, sp = 0.0f;
        for (int i = (int)threadIdx.x; i < n; i += kLoopT) {
            const float sv = bf16_to_f32(sr[i]), p = sv + om * (sv - bf16_to_f32(rr[i]));
            ss += sv * sv;
            sp += p * p;
        }
        ss = loop_block_sum(ss, lds);
        sp = loop_block_sum(sp, lds);
        const float k = sqrtf(ss / (float)n + eps) / sqrtf(sp / (float)n + eps);
        for (int i = (int)threadIdx.x; i < n; i += kLoopT) {
            const float sv = bf16_to_f32(sr[i]), p = sv + om * (sv - bf16_to_f32(rr[i]));
            orow[i] = f32_to_bf16(p * k);
        }
    }
}

__global__ __launch_bounds__(kLoopT) void loop_mix_kernel(
    const uint16_t* x, long long xld, const uint16_t* s, long long sld,
    const uint16_t* __restrict__ d, long long dld, const float* __restrict__ cx,
    const float* __restrict__ cd, const float* __restrict__ cs, uint16_t* out, long long old,
    int n, int hc, long long R, float eps) {
    __shared__ float lds[kLoopW];
    for (long long r = blockIdx.x; r < R; r += gridDim.x) {
        const long long t = r / hc, j = r % hc, c0 = j * (long long)n;
        const uint16_t* xr = x + t * xld + c0;
        float k = 0.0f;
        if (s) {   /* uniform across the grid: every thread takes the same branch */
            const uint16_t* sr = s + t * sld + c0;
            float sx = 0.0f, ss = 0.0f;
            for (int i = (int)threadIdx.x; i < n; i += kLoopT) {
                const float a = bf16_to_f32(xr[i]), b = bf16_to_f32(sr[i]);
                sx += a * a;
                ss += b * b;
            }
            sx = loop_block_sum(sx, lds);
            ss = loop_block_sum(ss, lds);
            k = sqrtf(sx / (float)n + eps) / sqrtf(ss / (float)n + eps);
        }
        const uint16_t* dr = d + t * dld + c0;
        uint16_t* orow = out + t * old + c0;
        for (int i = (int)threadIdx.x; i < n; i += kLoopT) {
            const long long c = c0 + i;
            const uint16_t xb = xr[i];
            const float xv = bf16_to_f32(xb);
            float u = cx[c] * xv + cd[c] * bf16_to_f32(dr[i]);
            if (s) u += cs[c] * (bf16_to_f32(s[t * sld + c]) * k);
            orow[i] = u == 0.0f ? xb : f32_to_bf16(xv + u);   /* zero gates: x's own bits */
        }
    }
}

bool loop_geom(const RadArgs* a, long long* n, long long* hc) {
    *n = r4d_geti_or(a, "n", 0);
    *hc = r4d_geti_or(a, "hc", 0);
    return *n > 0 && *hc >= 1 && *hc * *n <= INT_MAX;
}

bool bf16s(std::initializer_list<const RadTensor*> ts) {
    for (const RadTensor* t : ts)
        if (t->dtype != RAD_BF16) return false;
    return true;
}

unsigned grid_rows(long long R) { return (unsigned)(R < 65535 ? R : 65535); }

int launched(int rc) {
    if (rc != RAD_OK) return rc;
    return hipGetLastError() == hipSuccess ? RAD_OK : R4D_NO(RAD_E_DEVICE);
}

}  // namespace

/* a, s [M, hc*n] bf16 -> pair [M*hc, 2n] bf16, stats [M*hc, 3] f32. */
extern "C" int r4d_rad_ds41_loop_entry_prep(const RadArgs* a, RadStream stream) {
    const RadTensor *x = r4d_opt(a, 0), *s = r4d_opt(a, 1), *pair = r4d_opt(a, 2),
                    *st = r4d_opt(a, 3);
    if (!x || !s || !pair || !st) return R4D_NO(RAD_E_INVAL);
    long long n, hc;
    const double eps = r4d_getf(a, "eps", 0.0);
    if (!loop_geom(a, &n, &hc) || !(eps > 0.0)) return R4D_NO(RAD_E_SHAPE);
    if (!bf16s({ x, s, pair }) || st->dtype != RAD_F32) return R4D_NO(RAD_E_DTYPE);
    long long M = 0, Ms = 0, R = 0, Rs = 0;
    const long long ald = r4d_rows_pitch(x, hc * n, &M), sld = r4d_rows_pitch(s, hc * n, &Ms);
    const long long pld = r4d_rows_pitch(pair, 2 * n, &R), stld = r4d_rows_pitch(st, 3, &Rs);
    if (ald < 0 || sld < 0 || pld < 0 || stld < 0) return R4D_NO(RAD_E_STRIDE);
    if (M < 1 || Ms != M || R != M * hc || Rs != R) return R4D_NO(RAD_E_SHAPE);
    return launched(R4D_EMIT(stream, loop_entry_prep_kernel, dim3(grid_rows(R)), dim3(kLoopT), 0,
                             (const uint16_t*)r4d_addr(x), ald, (const uint16_t*)r4d_addr(s), sld,
                             (uint16_t*)r4d_addr(pair), pld, (float*)r4d_addr(st), stld, (int)n,
                             (int)hc, R, (float)eps));
}

/* a, s [M, hc*n] bf16, delta [M*hc, n] bf16, tanh_gs and gm [hc, n] f32, stats [M*hc, 3] f32
 * -> out [M, hc*n] bf16 (may alias a). */
extern "C" int r4d_rad_ds41_loop_entry_mix(const RadArgs* a, RadStream stream) {
    const RadTensor *x = r4d_opt(a, 0), *s = r4d_opt(a, 1), *d = r4d_opt(a, 2),
                    *tg = r4d_opt(a, 3), *gm = r4d_opt(a, 4), *st = r4d_opt(a, 5),
                    *y = r4d_opt(a, 6);
    if (!x || !s || !d || !tg || !gm || !st || !y) return R4D_NO(RAD_E_INVAL);
    long long n, hc;
    if (!loop_geom(a, &n, &hc)) return R4D_NO(RAD_E_SHAPE);
    if (!bf16s({ x, s, d, y }) || tg->dtype != RAD_F32 || gm->dtype != RAD_F32 ||
        st->dtype != RAD_F32)
        return R4D_NO(RAD_E_DTYPE);
    if (!r4d_contig(tg) || !r4d_contig(gm) || r4d_numel(tg) != hc * n || r4d_numel(gm) != hc * n)
        return R4D_NO(RAD_E_SHAPE);
    long long M = 0, Ms = 0, My = 0, R = 0, Rs = 0;
    const long long ald = r4d_rows_pitch(x, hc * n, &M), sld = r4d_rows_pitch(s, hc * n, &Ms);
    const long long yld = r4d_rows_pitch(y, hc * n, &My), dld = r4d_rows_pitch(d, n, &R);
    const long long stld = r4d_rows_pitch(st, 3, &Rs);
    if (ald < 0 || sld < 0 || yld < 0 || dld < 0 || stld < 0) return R4D_NO(RAD_E_STRIDE);
    if (M < 1 || Ms != M || My != M || R != M * hc || Rs != R) return R4D_NO(RAD_E_SHAPE);
    return launched(R4D_EMIT(stream, loop_entry_mix_kernel,
                             dim3((unsigned)((n + kLoopT - 1) / kLoopT), grid_rows(R)), dim3(kLoopT), 0,
                             (const uint16_t*)r4d_addr(x), ald, (const uint16_t*)r4d_addr(s), sld,
                             (const uint16_t*)r4d_addr(d), dld, (const float*)r4d_addr(tg),
                             (const float*)r4d_addr(gm), (const float*)r4d_addr(st), stld,
                             (uint16_t*)r4d_addr(y), yld, (int)n, (int)hc, R));
}

/* s, ref [M, hc*n] bf16 -> out [M, hc*n] bf16 (may alias s). */
extern "C" int r4d_rad_ds41_loop_cd(const RadArgs* a, RadStream stream) {
    const RadTensor *s = r4d_opt(a, 0), *ref = r4d_opt(a, 1), *y = r4d_opt(a, 2);
    if (!s || !ref || !y) return R4D_NO(RAD_E_INVAL);
    long long n, hc;
    const double eps = r4d_getf(a, "eps", 0.0), om = r4d_getf(a, "omega", 0.0);
    if (!loop_geom(a, &n, &hc) || !(eps > 0.0) || !__builtin_isfinite(om))
        return R4D_NO(RAD_E_SHAPE);
    if (!bf16s({ s, ref, y })) return R4D_NO(RAD_E_DTYPE);
    long long M = 0, Mr = 0, My = 0;
    const long long sld = r4d_rows_pitch(s, hc * n, &M), rld = r4d_rows_pitch(ref, hc * n, &Mr);
    const long long yld = r4d_rows_pitch(y, hc * n, &My);
    if (sld < 0 || rld < 0 || yld < 0) return R4D_NO(RAD_E_STRIDE);
    if (M < 1 || Mr != M || My != M) return R4D_NO(RAD_E_SHAPE);
    const long long R = M * hc;
    return launched(R4D_EMIT(stream, loop_cd_kernel, dim3(grid_rows(R)), dim3(kLoopT), 0,
                             (const uint16_t*)r4d_addr(s), sld, (const uint16_t*)r4d_addr(ref), rld,
                             (uint16_t*)r4d_addr(y), yld, (int)n, (int)hc, R, (float)eps,
                             (float)om));
}

/* x [M, hc*n] bf16, s [M, hc*n] bf16 or absent, delta [M, hc*n] bf16, cx, cd [hc, n] f32, cs
 * [hc, n] f32 (absent with s) -> out [M, hc*n] bf16 (may alias x or s). */
extern "C" int r4d_rad_loop_mix(const RadArgs* a, RadStream stream) {
    const RadTensor *x = r4d_opt(a, 0), *s = r4d_opt(a, 1), *d = r4d_opt(a, 2),
                    *cx = r4d_opt(a, 3), *cd = r4d_opt(a, 4), *cs = r4d_opt(a, 5),
                    *y = r4d_opt(a, 6);
    if (!x || !d || !cx || !cd || !y || !s != !cs) return R4D_NO(RAD_E_INVAL);
    long long n, hc;
    const double eps = r4d_getf(a, "eps", 0.0);
    if (!loop_geom(a, &n, &hc) || !(eps > 0.0)) return R4D_NO(RAD_E_SHAPE);
    if (!bf16s({ x, d, y }) || (s && !bf16s({ s }))) return R4D_NO(RAD_E_DTYPE);
    for (const RadTensor* g : { cx, cd, cs }) {
        if (!g) continue;
        if (g->dtype != RAD_F32) return R4D_NO(RAD_E_DTYPE);
        if (!r4d_contig(g) || r4d_numel(g) != hc * n) return R4D_NO(RAD_E_SHAPE);
    }
    long long M = 0, Ms = 0, My = 0, Md = 0;
    const long long xld = r4d_rows_pitch(x, hc * n, &M);
    const long long sld = s ? r4d_rows_pitch(s, hc * n, &Ms) : 0;
    const long long yld = r4d_rows_pitch(y, hc * n, &My), dld = r4d_rows_pitch(d, hc * n, &Md);
    if (xld < 0 || sld < 0 || yld < 0 || dld < 0) return R4D_NO(RAD_E_STRIDE);
    if (M < 1 || (s && Ms != M) || My != M || Md != M) return R4D_NO(RAD_E_SHAPE);
    const long long R = M * hc;
    return launched(R4D_EMIT(stream, loop_mix_kernel, dim3(grid_rows(R)), dim3(kLoopT), 0,
                             (const uint16_t*)r4d_addr(x), xld,
                             s ? (const uint16_t*)r4d_addr(s) : nullptr, sld,
                             (const uint16_t*)r4d_addr(d), dld, (const float*)r4d_addr(cx),
                             (const float*)r4d_addr(cd), cs ? (const float*)r4d_addr(cs) : nullptr,
                             (uint16_t*)r4d_addr(y), yld, (int)n, (int)hc, R, (float)eps));
}
