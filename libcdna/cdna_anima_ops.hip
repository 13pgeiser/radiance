/* cdna_anima_ops.hip -- the image generator's small ops for AMD CDNA1 (gfx908, Instinct MI100,
 * Wave64): the diffusion transformer's timestep embedding, modulated norm (rms_mod) and gated
 * residual (gate_add), the per-image latent lanes (lane_gather, lane_store, randn_lanes) and the
 * flow-matching sampler over them (flow_euler), the decoder's latent denormalisation
 * (chan_affine), channel norm (l2norm_chan) and pixel output (to_rgba8), and the two integer
 * helpers iota and cu_repeat.
 *
 * Every kernel rounds where libref does (libref/ref_gen.cpp, ref_audio.cpp): f32 arithmetic, each
 * tensor upstream materialises in bf16 rounded to nearest even at the same point, no contraction
 * into FMAs (the pragma below, besides the build's -ffp-contract=off). libref evaluates its
 * transcendentals in double and rounds once to float; so do these kernels (MI100's double rate
 * makes that cheap), which reproduces libref's floats except at a double-rounding tie. Only
 * reductions differ in order (a wave or block tree here, a sequential sum there).
 *
 * randn_lanes and flow_euler's repaint noise reproduce libref's Philox normal stream
 * (abi/rad_philox.h) bit for bit: libref calls glibc's logf, sinf and cosf, which are not correctly
 * rounded, so the device computes those three with glibc's own algorithms (sysdeps/ieee754/flt-32
 * e_logf.c, s_sinf.c, s_cosf.c; the same answers from glibc's FMA ifunc variants), restricted to
 * the arguments the stream produces: u in (0, 1) and t = 2 pi u. Checked exhaustively over all
 * 2^24 values each can take.
 */

#include <hip/hip_runtime.h>
#include <math.h>
#include <stdint.h>

#include <cstdlib>
#include <cstring>

#include "cdna_plugin.h"
#include "cdna_common.h"
#include "cdna_codecs.h"
#include "cdna_args.h"
#include "cdna_launch.h"

#pragma clang fp contract(off)

namespace {

enum : int { kAT = 256 };

__device__ __forceinline__ float bfr(float v) { return bf16_to_f32(f32_to_bf16(v)); }

/* An element of a bf16 or f32 operand, read as f32; stored rounded to its dtype. */
__device__ __forceinline__ float ld1(const uint16_t* p, size_t i) { return bf16_to_f32(p[i]); }
__device__ __forceinline__ float ld1(const float* p, size_t i) { return p[i]; }
__device__ __forceinline__ void st1(uint16_t* p, size_t i, float v) { p[i] = f32_to_bf16(v); }
__device__ __forceinline__ void st1(float* p, size_t i, float v) { p[i] = v; }
/* round_dt(dtype of T, v). */
__device__ __forceinline__ float rd(const uint16_t*, float v) { return bfr(v); }
__device__ __forceinline__ float rd(const float*, float v) { return v; }

/* libref's ref_exp / ref_cos / ref_sin / ref_tanh: double, rounded once. */
__device__ __forceinline__ float dexp(float x) { return (float)exp((double)x); }
__device__ __forceinline__ float dcos(float x) { return (float)cos((double)x); }
__device__ __forceinline__ float dsin(float x) { return (float)sin((double)x); }
__device__ __forceinline__ float dtanh(float x) { return (float)tanh((double)x); }

/* The entry that owns row r of a cu_seqlens partition (libref's seq_of): linear, few entries. */
__device__ __forceinline__ int seq_of(const int* cu, int n_seq, int r)
{
    int s = 0;
    while (s + 1 < n_seq && cu[s + 1] <= r) ++s;
    return s;
}

__device__ __forceinline__ uint64_t seed_of(const uint32_t* seed, int e)
{
    return (uint64_t)seed[2 * e] | ((uint64_t)seed[2 * e + 1] << 32);
}

/* ================================================================== glibc's logf, sinf, cosf */
__device__ __forceinline__ uint32_t as_u32(float f) { return __float_as_uint(f); }
__device__ __forceinline__ float as_f32(uint32_t u) { return __uint_as_float(u); }

__constant__ double kLogfTab[16][2] = {
    { 0x1.661ec79f8f3bep+0, -0x1.57bf7808caadep-2 }, { 0x1.571ed4aaf883dp+0, -0x1.2bef0a7c06ddbp-2 },
    { 0x1.49539f0f010bp+0, -0x1.01eae7f513a67p-2 },  { 0x1.3c995b0b80385p+0, -0x1.b31d8a68224e9p-3 },
    { 0x1.30d190c8864a5p+0, -0x1.6574f0ac07758p-3 }, { 0x1.25e227b0b8eap+0, -0x1.1aa2bc79c81p-3 },
    { 0x1.1bb4a4a1a343fp+0, -0x1.a4e76ce8c0e5ep-4 }, { 0x1.12358f08ae5bap+0, -0x1.1973c5a611cccp-4 },
    { 0x1.0953f419900a7p+0, -0x1.252f438e10c1ep-5 }, { 0x1p+0, 0x0p+0 },
    { 0x1.e608cfd9a47acp-1, 0x1.aa5aa5df25984p-5 },  { 0x1.ca4b31f026aap-1, 0x1.c5e53aa362eb4p-4 },
    { 0x1.b2036576afce6p-1, 0x1.526e57720db08p-3 },  { 0x1.9c2d163a1aa2dp-1, 0x1.bc2860d22477p-3 },
    { 0x1.886e6037841edp-1, 0x1.1058bc8a07ee1p-2 },  { 0x1.767dcf5534862p-1, 0x1.4043057b6ee09p-2 },
};

/* glibc e_logf.c for a normal positive x (the stream's u is in [2^-25, 1)). */
__device__ __forceinline__ float gl_logf(float x)
{
    const uint32_t ix = as_u32(x);
    if (ix == 0x3f800000u) return 0.0f;
    const uint32_t tmp = ix - 0x3f330000u;
    const int i = (int)((tmp >> 19) % 16u);
    const int k = (int32_t)tmp >> 23;
    const uint32_t iz = ix - (tmp & 0xff800000u);
    const double invc = kLogfTab[i][0], logc = kLogfTab[i][1];
    const double z = (double)as_f32(iz);
    const double r = z * invc - 1.0;
    const double y0 = logc + (double)k * 0x1.62e42fefa39efp-1;
    const double r2 = r * r;
    double y = 0x1.5575b0be00b6ap-2 * r + -0x1.ffffef20a4123p-2;
    y = -0x1.00ea348b88334p-2 * r2 + y;
    y = y * r2 + (y0 + r);
    return (float)y;
}

/* glibc sinf_poly with __sincosf_table[neg] (the second table negates the cosine polynomial). */
__device__ __forceinline__ float gl_sincos_poly(double x, double x2, int neg, int n)
{
    if ((n & 1) == 0) {
        const double x3 = x * x2;
        const double s1 = 0x1.1107605230bc4p-7 + x2 * -0x1.994eb3774cf24p-13;
        const double x7 = x3 * x2;
        const double s = x + x3 * -0x1.555545995a603p-3;
        return (float)(s + x7 * s1);
    }
    const double sg = neg ? -1.0 : 1.0;
    const double c0 = sg * 0x1p0, c1 = sg * -0x1.ffffffd0c621cp-2, c2 = sg * 0x1.55553e1068f19p-5;
    const double c3 = sg * -0x1.6c087e89a359dp-10, c4 = sg * 0x1.99343027bf8c3p-16;
    const double x4 = x2 * x2;
    const double cc2 = c3 + x2 * c4;
    const double cc1 = c0 + x2 * c1;
    const double x6 = x4 * x2;
    const double c = cc1 + x4 * c2;
    return (float)(c + x6 * cc2);
}

/* glibc s_sinf.c / s_cosf.c for 0 < y < 120 (the stream's t is in (0, 2 pi)); cosine with `cosine`. */
__device__ __forceinline__ float gl_sinf_cosf(float y, int cosine)
{
    const uint32_t top = (as_u32(y) >> 20) & 0x7ffu;
    double x = y;
    if (top < ((as_u32(0x1.921FB6p-1f) >> 20) & 0x7ffu)) {
        if (top < ((as_u32(0x1p-12f) >> 20) & 0x7ffu)) return cosine ? 1.0f : y;
        return gl_sincos_poly(x, x * x, 0, cosine ? 1 : 0);
    }
    const double r = x * 0x1.45F306DC9C883p+23;
    const int n = ((int32_t)r + 0x800000) >> 24;
    x = x - n * 0x1.921FB54442D18p0;
    const double s = ((n & 3) == 1 || (n & 3) == 2) ? -1.0 : 1.0;
    return gl_sincos_poly(x * s, x * x, (n & 2) ? 1 : 0, cosine ? (n ^ 1) : n);
}

/* rad_philox_normal (abi/rad_philox.h) with glibc's float functions. Writes the four elements of
 * counter group g; `j0` and `j1` bound the ones wanted. */
__device__ __forceinline__ void philox_group(uint64_t seed, uint64_t g, float out[4])
{
    uint32_t c[4] = { (uint32_t)g, (uint32_t)(g >> 32), 0u, 0u };
    uint32_t k0 = (uint32_t)seed, k1 = (uint32_t)(seed >> 32);
    const uint32_t M0 = 0xD2511F53u, M1 = 0xCD9E8D57u, W0 = 0x9E3779B9u, W1 = 0xBB67AE85u;
#pragma unroll
    for (int r = 0; r < 10; ++r) {
        const uint64_t p0 = (uint64_t)M0 * c[0], p1 = (uint64_t)M1 * c[2];
        const uint32_t hi0 = (uint32_t)(p0 >> 32), lo0 = (uint32_t)p0;
        const uint32_t hi1 = (uint32_t)(p1 >> 32), lo1 = (uint32_t)p1;
        const uint32_t n0 = hi1 ^ c[1] ^ k0, n2 = hi0 ^ c[3] ^ k1;
        c[0] = n0; c[1] = lo1; c[2] = n2; c[3] = lo0;
        k0 += W0;
        k1 += W1;
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const float ua = ((float)(c[2 * h] >> 8) + 0.5f) * (1.0f / 16777216.0f);
        const float ub = ((float)(c[2 * h + 1] >> 8) + 0.5f) * (1.0f / 16777216.0f);
        const float r = __fsqrt_rn(-2.0f * gl_logf(ua));
        const float t = 6.28318530717958647692f * ub;
        out[2 * h]     = r * gl_sinf_cosf(t, 1);
        out[2 * h + 1] = r * gl_sinf_cosf(t, 0);
    }
}

__device__ __forceinline__ float philox_normal(uint64_t seed, uint64_t e)
{
    float o[4];
    philox_group(seed, e >> 2, o);
    return o[e & 3];
}

/* ================================================================== timestep_embed */
template <typename TY>
__global__ __launch_bounds__(kAT) void timestep_kernel(
    const float* __restrict__ t, TY* __restrict__ y, int h, float scale, float coef, int round,
    float clamp_min, long long y_ld)
{
    const int m = blockIdx.x;
    const float tv = fmaxf(t[m], clamp_min);
    const float tt = round == 3 ? bfr(scale * bfr(tv)) : round == 2 ? scale * bfr(tv)
                   : round ? scale * bfr(__fdiv_rn(bfr(tv * scale), scale)) : scale * tv;
    TY* yr = y + (size_t)m * y_ld;
    for (int i = threadIdx.x; i < h; i += kAT) {
        const float f = dexp(__fdiv_rn(coef * (float)i, (float)h));
        const float arg = tt * f;
        st1(yr, (size_t)i, dcos(arg));
        st1(yr, (size_t)(h + i), dsin(arg));
    }
}

template <typename TY>
__global__ __launch_bounds__(kAT) void timestep_curve_kernel(
    const float* __restrict__ t, const float* __restrict__ table, TY* __restrict__ y, int grid,
    int n, float clamp_min, long long y_ld)
{
    const int m = blockIdx.x;
    const float tv = fmaxf(t[m], clamp_min);
    const float pos = fminf(fmaxf(tv, 0.0f), 1.0f) * (float)(grid - 1);
    float i0f = floorf(pos);
    if (i0f > (float)(grid - 2)) i0f = (float)(grid - 2);
    const float fr = pos - i0f;
    const int i0 = (int)i0f;
    for (int i = threadIdx.x; i < n; i += kAT) {
        const float a0 = table[(size_t)i0 * n + i];
        const float a1 = table[(size_t)(i0 + 1) * n + i];
        st1(y + (size_t)m * y_ld, (size_t)i, a0 + fr * (a1 - a0));
    }
}

/* ================================================================== gate_add */
/* A workgroup a row: x = rd(x + rd(act(g[seq]) * y)), act rd(tanh) or none. */
__global__ __launch_bounds__(kAT) void gate_add_kernel(
    const uint16_t* __restrict__ y, const uint16_t* __restrict__ g, const int* __restrict__ cu,
    uint16_t* __restrict__ x, int n, int n_seq, long long y_ld, long long g_ld, long long x_ld,
    int act_none)
{
    const int r = blockIdx.x;
    const uint16_t* gr = g + (size_t)seq_of(cu, n_seq, r) * g_ld;
    const uint16_t* yr = y + (size_t)r * y_ld;
    uint16_t* xr = x + (size_t)r * x_ld;
    for (int i = threadIdx.x; i < n; i += kAT) {
        const float gv = bf16_to_f32(gr[i]);
        const float tg = act_none ? gv : bfr(dtanh(gv));
        const float p = bfr(tg * bf16_to_f32(yr[i]));
        xr[i] = f32_to_bf16(bf16_to_f32(xr[i]) + p);
    }
}

/* ================================================================== rms_mod */
/* A workgroup a row, the row's residual held in LDS (n floats). Norm kind 0 rms, 1 layer, 2 none. */
struct RmsModArgs {
    const uint16_t *y, *g, *s, *w;
    const int *cu, *cm;
    uint16_t *x, *z;
    int n, n_seq, gated, kind, once;
    float eps, wadd;
    long long y_ld, g_ld, s_ld, x_ld, z_ld;
};

__global__ __launch_bounds__(kAT) void rms_mod_kernel(RmsModArgs p)
{
    extern __shared__ float rm_row[];
    __shared__ float red[kAT / kWave];
    const int r = blockIdx.x, n = p.n;
    int e = seq_of(p.cu, p.n_seq, r);
    if (p.cm) e = p.cm[e];
    uint16_t* xr = p.x + (size_t)r * p.x_ld;
    if (p.gated) {
        const uint16_t* gr = p.g + (size_t)e * p.g_ld;
        const uint16_t* yr = p.y + (size_t)r * p.y_ld;
        for (int i = threadIdx.x; i < n; i += kAT) {
            const float pr = bfr(bf16_to_f32(gr[i]) * bf16_to_f32(yr[i]));
            const uint16_t v = f32_to_bf16(bf16_to_f32(xr[i]) + pr);
            xr[i] = v;
            rm_row[i] = bf16_to_f32(v);
        }
    } else {
        for (int i = threadIdx.x; i < n; i += kAT) rm_row[i] = bf16_to_f32(xr[i]);
    }
    __syncthreads();
    float mu = 0.0f;
    if (p.kind == 1) {
        float sum = 0.0f;
        for (int i = threadIdx.x; i < n; i += kAT) sum += rm_row[i];
        mu = __fdiv_rn(block_sum<kAT>(sum, red), (float)n);
    }
    float rs = 1.0f;
    if (p.kind != 2) {
        float ss = 0.0f;
        for (int i = threadIdx.x; i < n; i += kAT) { const float v = rm_row[i] - mu; ss += v * v; }
        rs = __fdiv_rn(1.0f, __fsqrt_rn(__fdiv_rn(block_sum<kAT>(ss, red), (float)n) + p.eps));
    }
    const uint16_t* sr = p.s + (size_t)e * p.s_ld;
    uint16_t* zr = p.z + (size_t)r * p.z_ld;
    for (int i = threadIdx.x; i < n; i += kAT) {
        const float v = rm_row[i] - mu;
        float n2;
        if (p.kind == 2)  n2 = bfr(v);
        else if (!p.w)    n2 = bfr(v * rs);
        else {
            const float wv = bf16_to_f32(p.w[i]) + p.wadd;
            n2 = p.once ? bfr(v * rs * wv) : bfr(bfr(v * rs) * wv);
        }
        const float sc = bfr(1.0f + bf16_to_f32(sr[n + i]));
        const float m = bfr(n2 * sc);
        zr[i] = f32_to_bf16(m + bf16_to_f32(sr[i]));
    }
}

/* ================================================================== chan_affine */
enum : int { kChanMax = 64 };   /* the lists travel by value: radiance's argument slot is 768 bytes */
struct ChanLists { float mul[kChanMax], add[kChanMax]; };

template <typename TX, typename TY>
__global__ __launch_bounds__(kAT) void chan_affine_kernel(
    const TX* __restrict__ x, TY* __restrict__ y, long long total, int n, long long x_ld,
    long long y_ld, int inv, int rnd, ChanLists l)
{
    const long long i = (long long)blockIdx.x * kAT + threadIdx.x;
    if (i >= total) return;
    const long long r = i / n;
    const int c = (int)(i - r * n);
    const float v = ld1(x, (size_t)(r * x_ld + c));
    const float t = inv ? v - l.add[c] : v * l.mul[c];
    const float m = rnd ? rd(y, t) : t;
    st1(y, (size_t)(r * y_ld + c), inv ? __fdiv_rn(m, l.mul[c]) : m + l.add[c]);
}

/* ================================================================== l2norm_chan */
/* A wave a pixel row: the sum of squares, then libref's three roundings and the optional silu. */
template <typename TG>
__global__ __launch_bounds__(kAT) void l2norm_kernel(
    const uint16_t* __restrict__ x, const TG* __restrict__ g, uint16_t* __restrict__ y,
    long long rows, int n, long long x_ld, long long y_ld, float sq, int silu, int round_length)
{
    const long long r = (long long)blockIdx.x * (kAT / kWave) + (threadIdx.x / kWave);
    const int lane = threadIdx.x & (kWave - 1);
    if (r >= rows) return;
    const uint16_t* xr = x + (size_t)r * x_ld;
    float ss = 0.0f;
    for (int c = lane; c < n; c += kWave) { const float v = bf16_to_f32(xr[c]); ss += v * v; }
    const float length = __fsqrt_rn(wave_sum(ss));
    const float clamped = fmaxf(length, 1e-12f);
    const float nrm = round_length ? bfr(clamped) : clamped;
    uint16_t* yr = y + (size_t)r * y_ld;
    for (int c = lane; c < n; c += kWave) {
        const float n1 = bfr(__fdiv_rn(bf16_to_f32(xr[c]), nrm));
        const float n2 = bfr(n1 * sq);
        float v = bfr(n2 * ld1(g, (size_t)c));
        if (silu) v = __fdiv_rn(v, 1.0f + dexp(-v));
        yr[c] = f32_to_bf16(v);
    }
}

/* ================================================================== to_rgba8 */
__global__ __launch_bounds__(kAT) void to_rgba8_kernel(
    const uint16_t* __restrict__ x, uint8_t* __restrict__ y, long long total, int n,
    long long x_ld, long long y_ld)
{
    const long long i = (long long)blockIdx.x * kAT + threadIdx.x;
    if (i >= total) return;
    const long long r = i / n;
    const int c = (int)(i - r * n);
    float v = bf16_to_f32(x[r * x_ld + c]);
    v = v < -1.0f ? -1.0f : (v > 1.0f ? 1.0f : v);
    float u = bfr(bfr(v * 0.5f) + 0.5f);
    u = u < 0.0f ? 0.0f : (u > 1.0f ? 1.0f : u);
    y[r * y_ld + c] = (uint8_t)rintf(u * 255.0f);
}

/* ================================================================== the lanes */
/* The lane copies move units of `U` bytes: the widest that divides the row, both pitches and both
 * base addresses. */
template <typename U>
__global__ __launch_bounds__(kAT) void lane_gather_kernel(
    const U* __restrict__ src, const int* __restrict__ lane, const int* __restrict__ cu,
    U* __restrict__ y, int units, int stride, long long s_ldu, long long y_ldu, long long y_rows,
    long long src_rows)
{
    const int e = blockIdx.y;
    const long long t = (long long)blockIdx.x * kAT + threadIdx.x;
    const int b0 = cu[e];
    long long len = (long long)cu[e + 1] - b0;
    if (len > stride) len = stride;
    if (t >= len * units) return;
    const long long k = t / units;
    const int w = (int)(t - k * units);
    const long long L = lane[e];
    if (L < 0 || b0 + k >= y_rows || L * stride + k >= src_rows) return;
    y[(size_t)(b0 + k) * y_ldu + w] = src[(size_t)(L * stride + k) * s_ldu + w];
}

template <typename U>
__global__ __launch_bounds__(kAT) void lane_store_kernel(
    const U* __restrict__ src, const int* __restrict__ lane, U* __restrict__ dst, int units,
    int stride, long long s_ldu, long long d_ldu, long long total, long long dst_rows)
{
    const long long t = (long long)blockIdx.x * kAT + threadIdx.x;
    if (t >= total) return;
    const long long k = t / units;
    const int w = (int)(t - k * units);
    const long long L = lane[blockIdx.y];
    if (L < 0 || L * stride + k >= dst_rows) return;
    dst[(size_t)(L * stride + k) * d_ldu + w] = src[(size_t)k * s_ldu + w];
}

/* A thread a Philox group: elements 4g .. 4g + 3 of the entry's stream, element (k, c) = k n + c. */
template <typename TD>
__global__ __launch_bounds__(kAT) void randn_lanes_kernel(
    const int* __restrict__ flags, const uint32_t* __restrict__ seed, const int* __restrict__ lane,
    const int* __restrict__ cu, TD* __restrict__ dst, int n, int stride, long long d_ld,
    long long d_rows)
{
    const int e = blockIdx.y;
    if (!(flags[e] & 1)) return;
    long long len = (long long)cu[e + 1] - cu[e];
    if (len > stride) len = stride;
    const long long L = lane[e];
    if (L < 0 || (L + 1) * stride > d_rows) return;
    const long long total = len * n;
    const long long g = (long long)blockIdx.x * kAT + threadIdx.x;
    if (g * 4 >= total) return;
    float o[4];
    philox_group(seed_of(seed, e), (uint64_t)g, o);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const long long i = g * 4 + j;
        if (i >= total) break;
        const long long k = i / n, c = i - k * n;
        st1(dst, (size_t)((L * stride + k) * d_ld + c), o[j]);
    }
}

/* One element of one entry a thread (libref's ref_flow_euler). */
template <typename T>
__global__ __launch_bounds__(kAT) void flow_euler_kernel(
    const T* __restrict__ v, const float* __restrict__ sg, const float* __restrict__ sgn,
    const float* __restrict__ cfg, const int* __restrict__ pair, const int* __restrict__ lane,
    const int* __restrict__ flags, const uint32_t* __restrict__ seed, const int* __restrict__ cu,
    const T* __restrict__ inp, const float* __restrict__ mask, T* __restrict__ st,
    T* __restrict__ pv, int n, int stride, long long v_ld, long long i_ld, long long st_ld,
    long long pv_ld, long long st_rows)
{
    const int e = blockIdx.y;
    const int pr = pair[e];
    if (pr == -2) return;
    const int b0 = cu[e];
    long long len = (long long)cu[e + 1] - b0;
    if (len > stride) len = stride;
    const long long i = (long long)blockIdx.x * kAT + threadIdx.x;
    if (i >= len * n) return;
    const long long L = lane[e];
    if (L < 0 || (L + 1) * stride > st_rows) return;
    const long long k = i / n, c = i - k * n;
    const int f = flags[e];
    const float s = sg[e], sn = sgn[e];
    float vv = ld1(v, (size_t)((b0 + k) * v_ld + c));
    if (pr >= 0) {
        const float vn = ld1(v, (size_t)((cu[pr] + k) * v_ld + c));
        vv = rd(st, vn + rd(st, cfg[e] * rd(st, vv - vn)));
    }
    const long long row = L * stride + k;
    const size_t so = (size_t)(row * st_ld + c);
    const float x = ld1(st, so);
    if ((f & 4) && pv) st1(pv, (size_t)(row * pv_ld + c), x - s * vv);
    const float dts = rd(st, sn - s);
    float xn = rd(st, x + rd(st, dts * vv));
    if ((f & 2) && inp && mask) {
        const float m = mask[row];
        const float src = ld1(inp, (size_t)(row * i_ld + c));
        const float nz = philox_normal(seed_of(seed, e), (uint64_t)i);
        const float kept = (1.0f - sn) * src + sn * nz;
        xn = rd(st, m * xn + (1.0f - m) * kept);
    }
    st1(st, so, xn);
}

/* ================================================================== iota, cu_repeat */
template <typename TI>
__global__ __launch_bounds__(kAT) void iota_kernel(TI* __restrict__ y, long long n, long long start,
                                                  long long step, long long period)
{
    const long long i = (long long)blockIdx.x * kAT + threadIdx.x;
    if (i < n) y[i] = (TI)(start + (period ? i % period : i) * step);
}

template <typename TL, typename TI>
__global__ __launch_bounds__(kAT) void cu_repeat_kernel(const TL* __restrict__ len,
                                                       TI* __restrict__ y, long long n,
                                                       long long mult)
{
    const long long i = (long long)blockIdx.x * kAT + threadIdx.x;
    if (i < n) y[i] = (TI)(i * (long long)len[0] * mult);
}

/* ================================================================== host helpers */
inline int st_of(hipError_t e) { return e == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE); }
inline unsigned blocks_for(long long total) { return (unsigned)((total + kAT - 1) / kAT); }
inline hipStream_t hs(RadStream s) { return (hipStream_t)(uintptr_t)s; }
inline bool is_bf16(const RadTensor* t) { return t && t->dtype == RAD_BF16; }
inline bool is_i32(const RadTensor* t) { return t && t->dtype == RAD_I32; }
inline bool is_int(const RadTensor* t) { return t && (t->dtype == RAD_I32 || t->dtype == RAD_I64); }

/* The rows of an operand read as [rows, n] and its row pitch, or false. */
inline bool rows_of(const RadTensor* t, long long n, long long* rows, long long* ld)
{
    *ld = cdna_rows_pitch(t, n, rows);
    return *ld >= 0;
}

/* A space-separated float list, each value rounded to bf16 with `bf16` (libref's parse_list). */
int parse_list(const char* s, float* out, int cap, bool bf16)
{
    int n = 0;
    while (s && *s) {
        char* end = nullptr;
        const double v = std::strtod(s, &end);
        if (end == s) break;
        if (n == cap) return -1;
        const float f = (float)v;
        out[n++] = bf16 ? bf16_to_f32(f32_to_bf16(f)) : f;
        s = end;
    }
    return n;
}

/* The widest copy unit (16, 8, 4 or 2 bytes) dividing the row, the pitches and the bases. */
int unit_bytes(long long row_b, long long ld1_b, long long ld2_b, const void* p1, const void* p2)
{
    const uintptr_t all = (uintptr_t)row_b | (uintptr_t)ld1_b | (uintptr_t)ld2_b | (uintptr_t)p1 |
                          (uintptr_t)p2;
    for (int u = 16; u > 1; u >>= 1)
        if (!(all & (uintptr_t)(u - 1))) return u;
    return (all & 1) ? 1 : 2;
}

}  // namespace

/* ================================================================== launchers */

/* timestep_embed: t f32, y bf16 or f32; the sinusoid, or with `curve` the table form. */
extern "C" int cdna_rad_timestep_embed(const RadArgs* a, RadStream s)
{
    const RadTensor *t = cdna_opt(a, 0), *y = cdna_opt(a, 1);
    if (!t || !y) return CDNA_NO(RAD_E_INVAL);
    if (t->dtype != RAD_F32 || !cdna_contig(t) || (!is_bf16(y) && y->dtype != RAD_F32))
        return CDNA_NO(RAD_E_DTYPE);
    const long long n = cdna_geti_or(a, "n", 0), grid = cdna_geti_or(a, "curve", 0);
    if (n <= 0 || (!grid && (n & 1))) return CDNA_NO(RAD_E_SHAPE);
    long long ry = 0, yl = 0;
    if (!rows_of(y, n, &ry, &yl)) return CDNA_NO(RAD_E_STRIDE);
    if (ry <= 0 || cdna_numel(t) < ry) return CDNA_NO(RAD_E_SHAPE);
    const float clamp = (float)cdna_getf_or(a, "clamp_min", 0.0);
    const bool f32 = y->dtype == RAD_F32;
    if (grid > 0) {
        const RadTensor* tab = cdna_opt(a, 2);
        if (!tab) return CDNA_NO(RAD_E_INVAL);
        if (tab->dtype != RAD_F32 || !cdna_contig(tab) || cdna_numel(tab) < grid * n)
            return CDNA_NO(RAD_E_SHAPE);
        if (f32)
            CDNA_KLAUNCH(timestep_curve_kernel<float>, dim3((unsigned)ry), dim3(kAT), hs(s),
                         (const float*)t->data, (const float*)tab->data, (float*)y->data,
                         (int)grid, (int)n, clamp, yl);
        else
            CDNA_KLAUNCH(timestep_curve_kernel<uint16_t>, dim3((unsigned)ry), dim3(kAT), hs(s),
                         (const float*)t->data, (const float*)tab->data, (uint16_t*)y->data,
                         (int)grid, (int)n, clamp, yl);
        return st_of(hipGetLastError());
    }
    /* libref: mp = (double)p_f32(max_period), coef = (float)-log(mp), scale = p_f32(scale). */
    const double mp = (double)(float)cdna_getf_or(a, "max_period", 10000.0);
    const float coef = (float)(-std::log(mp));
    const float scale = (float)cdna_getf_or(a, "scale", 1000.0);
    const int round = (int)cdna_geti_or(a, "round", 0);
    if (f32)
        CDNA_KLAUNCH(timestep_kernel<float>, dim3((unsigned)ry), dim3(kAT), hs(s),
                     (const float*)t->data, (float*)y->data, (int)(n / 2), scale, coef, round,
                     clamp, yl);
    else
        CDNA_KLAUNCH(timestep_kernel<uint16_t>, dim3((unsigned)ry), dim3(kAT), hs(s),
                     (const float*)t->data, (uint16_t*)y->data, (int)(n / 2), scale, coef, round,
                     clamp, yl);
    return st_of(hipGetLastError());
}

/* gate_add: y, g (a column slice at its own pitch), cu, x in place; bf16. */
extern "C" int cdna_rad_gate_add(const RadArgs* a, RadStream s)
{
    const RadTensor *y = cdna_opt(a, 0), *g = cdna_opt(a, 1), *cu = cdna_opt(a, 2), *x = cdna_opt(a, 3);
    if (!y || !g || !cu || !x) return CDNA_NO(RAD_E_INVAL);
    if (!is_bf16(y) || !is_bf16(g) || !is_bf16(x) || !is_i32(cu)) return CDNA_NO(RAD_E_DTYPE);
    const char* act = cdna_gets(a, "act");
    const int none = act && !std::strcmp(act, "none");
    if (act && !none && std::strcmp(act, "tanh")) return CDNA_NO(RAD_E_INVAL);
    const long long n = cdna_geti_or(a, "n", 0);
    if (n <= 0) return CDNA_NO(RAD_E_SHAPE);
    long long ry = 0, yl = 0, rg = 0, gl = 0, rx = 0, xl = 0;
    if (!rows_of(y, n, &ry, &yl) || !rows_of(g, n, &rg, &gl) || !rows_of(x, n, &rx, &xl) ||
        !cdna_contig(cu))
        return CDNA_NO(RAD_E_STRIDE);
    const long long n_seq = cdna_numel(cu) - 1;
    if (ry <= 0 || n_seq <= 0 || rx < ry || rg < 1) return CDNA_NO(RAD_E_SHAPE);
    CDNA_KLAUNCH(gate_add_kernel, dim3((unsigned)ry), dim3(kAT), hs(s), (const uint16_t*)y->data,
                 (const uint16_t*)g->data, (const int*)cu->data, (uint16_t*)x->data, (int)n,
                 (int)n_seq, yl, gl, xl, none);
    return st_of(hipGetLastError());
}

/* rms_mod: y?, g?, s, w?, cu, x (inout), z, colmap?; bf16 rows, `norm` rms, layer or none. */
extern "C" int cdna_rad_rms_mod(const RadArgs* a, RadStream s)
{
    if (a->n_t < 7) return CDNA_NO(RAD_E_INVAL);
    const RadTensor *y = cdna_opt(a, 0), *g = cdna_opt(a, 1), *sc = cdna_opt(a, 2);
    const RadTensor *w = cdna_opt(a, 3), *cu = cdna_opt(a, 4), *x = cdna_opt(a, 5);
    const RadTensor *z = cdna_opt(a, 6), *cm = a->n_t > 7 ? cdna_opt(a, 7) : nullptr;
    if (!sc || !cu || !x || !z) return CDNA_NO(RAD_E_INVAL);
    const long long n = cdna_geti_or(a, "n", 0);
    const bool gated = cdna_geti_or(a, "gated", 0) != 0;
    const char* nk = cdna_gets(a, "norm");
    if (!nk) nk = "rms";
    const int kind = !std::strcmp(nk, "rms") ? 0 : !std::strcmp(nk, "layer") ? 1
                   : !std::strcmp(nk, "none") ? 2 : -1;
    if (kind < 0 || (kind == 2 && w)) return CDNA_NO(RAD_E_INVAL);
    if (n <= 0 || n > 8192 || (gated && (!y || !g))) return CDNA_NO(RAD_E_SHAPE);
    if (!is_bf16(sc) || !is_bf16(x) || !is_bf16(z) || (w && !is_bf16(w)) || !is_i32(cu) ||
        (gated && (!is_bf16(y) || !is_bf16(g))) || (cm && !is_i32(cm)))
        return CDNA_NO(RAD_E_DTYPE);
    long long rz = 0, zl = 0, rx = 0, xl = 0, rs = 0, sl = 0, ry = 0, yl = 0, rg = 0, gl = 0;
    if (!rows_of(z, n, &rz, &zl) || !rows_of(x, n, &rx, &xl) || !rows_of(sc, 2 * n, &rs, &sl) ||
        (gated && (!rows_of(y, n, &ry, &yl) || !rows_of(g, n, &rg, &gl))) || !cdna_contig(cu) ||
        (w && !cdna_contig(w)) || (cm && !cdna_contig(cm)))
        return CDNA_NO(RAD_E_STRIDE);
    const long long n_seq = cdna_numel(cu) - 1;
    if (rz <= 0 || n_seq <= 0 || rx < rz || (w && cdna_numel(w) < n) || (!cm && rs < n_seq) ||
        (gated && (ry < rz || (!cm && rg < n_seq))) || (cm && cdna_numel(cm) < n_seq))
        return CDNA_NO(RAD_E_SHAPE);
    RmsModArgs p;
    p.y = gated ? (const uint16_t*)y->data : nullptr;
    p.g = gated ? (const uint16_t*)g->data : nullptr;
    p.s = (const uint16_t*)sc->data;
    p.w = w ? (const uint16_t*)w->data : nullptr;
    p.cu = (const int*)cu->data;
    p.cm = cm ? (const int*)cm->data : nullptr;
    p.x = (uint16_t*)x->data;
    p.z = (uint16_t*)z->data;
    p.n = (int)n; p.n_seq = (int)n_seq; p.gated = gated; p.kind = kind;
    p.once = cdna_geti_or(a, "norm_once", 0) != 0;
    p.eps = (float)cdna_getf_or(a, "eps", 1e-6);
    p.wadd = (float)cdna_getf_or(a, "wadd", 0.0);
    p.y_ld = yl; p.g_ld = gl; p.s_ld = sl; p.x_ld = xl; p.z_ld = zl;
    CDNA_KLAUNCH_SHM(rms_mod_kernel, dim3((unsigned)rz), dim3(kAT), (size_t)n * sizeof(float),
                     hs(s), p);
    return st_of(hipGetLastError());
}

/* chan_affine: x, y bf16 or f32 each, n <= 64 (the lists travel by value). */
extern "C" int cdna_rad_chan_affine(const RadArgs* a, RadStream s)
{
    const RadTensor *x = cdna_opt(a, 0), *y = cdna_opt(a, 1);
    if (!x || !y) return CDNA_NO(RAD_E_INVAL);
    if ((!is_bf16(x) && x->dtype != RAD_F32) || (!is_bf16(y) && y->dtype != RAD_F32))
        return CDNA_NO(RAD_E_DTYPE);
    const long long n = cdna_geti_or(a, "n", 0), rnd = cdna_geti_or(a, "round", 1);
    if (rnd < 0 || rnd > 1) return CDNA_NO(RAD_E_INVAL);
    const char* mode = cdna_gets(a, "mode");
    const int inv = mode && !std::strcmp(mode, "inv");
    if (!inv && mode && std::strcmp(mode, "fma")) return CDNA_NO(RAD_E_INVAL);
    ChanLists l{};
    if (n <= 0 || n > kChanMax || parse_list(cdna_gets(a, "mul"), l.mul, kChanMax, rnd != 0) != n ||
        parse_list(cdna_gets(a, "add"), l.add, kChanMax, rnd != 0) != n)
        return CDNA_NO(RAD_E_SHAPE);
    long long rx = 0, xl = 0, ry = 0, yl = 0;
    if (!rows_of(x, n, &rx, &xl) || !rows_of(y, n, &ry, &yl)) return CDNA_NO(RAD_E_STRIDE);
    if (ry <= 0 || rx < ry) return CDNA_NO(RAD_E_SHAPE);
    const long long total = ry * n;
    const dim3 grid(blocks_for(total));
#define CDNA_CA(TX, TY)                                                                            \
    CDNA_KLAUNCH((chan_affine_kernel<TX, TY>), grid, dim3(kAT), hs(s), (const TX*)x->data,      \
                 (TY*)y->data, total, (int)n, xl, yl, inv, (int)rnd, l)
    if (is_bf16(x)) { if (is_bf16(y)) CDNA_CA(uint16_t, uint16_t); else CDNA_CA(uint16_t, float); }
    else            { if (is_bf16(y)) CDNA_CA(float, uint16_t);    else CDNA_CA(float, float); }
#undef CDNA_CA
    return st_of(hipGetLastError());
}

/* l2norm_chan: x, gamma, y; bf16 rows, gamma bf16 or f32. */
extern "C" int cdna_rad_l2norm_chan(const RadArgs* a, RadStream s)
{
    const RadTensor *x = cdna_opt(a, 0), *g = cdna_opt(a, 1), *y = cdna_opt(a, 2);
    if (!x || !g || !y) return CDNA_NO(RAD_E_INVAL);
    if (!is_bf16(x) || !is_bf16(y) || (!is_bf16(g) && g->dtype != RAD_F32))
        return CDNA_NO(RAD_E_DTYPE);
    const long long n = cdna_geti_or(a, "n", 0);
    const char* act = cdna_gets(a, "act");
    const int silu = act && !std::strcmp(act, "silu");
    if (!silu && act && std::strcmp(act, "none")) return CDNA_NO(RAD_E_INVAL);
    if (n <= 0 || cdna_numel(g) < n) return CDNA_NO(RAD_E_SHAPE);
    long long rx = 0, xl = 0, ry = 0, yl = 0;
    if (!rows_of(x, n, &rx, &xl) || !rows_of(y, n, &ry, &yl) || !cdna_contig(g))
        return CDNA_NO(RAD_E_STRIDE);
    if (ry <= 0 || rx < ry) return CDNA_NO(RAD_E_SHAPE);
    const int rl = cdna_geti_or(a, "round_length", 0) != 0;
    const float sq = (float)std::sqrt((double)n);
    const dim3 grid((unsigned)((ry + kAT / kWave - 1) / (kAT / kWave)));
    if (is_bf16(g))
        CDNA_KLAUNCH(l2norm_kernel<uint16_t>, grid, dim3(kAT), hs(s), (const uint16_t*)x->data,
                     (const uint16_t*)g->data, (uint16_t*)y->data, ry, (int)n, xl, yl, sq, silu, rl);
    else
        CDNA_KLAUNCH(l2norm_kernel<float>, grid, dim3(kAT), hs(s), (const uint16_t*)x->data,
                     (const float*)g->data, (uint16_t*)y->data, ry, (int)n, xl, yl, sq, silu, rl);
    return st_of(hipGetLastError());
}

/* to_rgba8: x bf16 [rows, n], y u8. */
extern "C" int cdna_rad_to_rgba8(const RadArgs* a, RadStream s)
{
    const RadTensor *x = cdna_opt(a, 0), *y = cdna_opt(a, 1);
    if (!x || !y) return CDNA_NO(RAD_E_INVAL);
    if (!is_bf16(x) || y->dtype != RAD_U8) return CDNA_NO(RAD_E_DTYPE);
    const long long n = cdna_geti_or(a, "n", 0);
    if (n <= 0) return CDNA_NO(RAD_E_SHAPE);
    long long rx = 0, xl = 0, ry = 0, yl = 0;
    if (!rows_of(x, n, &rx, &xl) || !rows_of(y, n, &ry, &yl)) return CDNA_NO(RAD_E_STRIDE);
    if (ry <= 0 || rx < ry) return CDNA_NO(RAD_E_SHAPE);
    const long long total = ry * n;
    CDNA_KLAUNCH(to_rgba8_kernel, dim3(blocks_for(total)), dim3(kAT), hs(s),
                 (const uint16_t*)x->data, (uint8_t*)y->data, total, (int)n, xl, yl);
    return st_of(hipGetLastError());
}

namespace {
template <typename U>
int lane_gather_go(const RadTensor* src, const RadTensor* lane, const RadTensor* cu,
                   const RadTensor* y, int ub, long long eb, long long n, long long stride,
                   long long sl, long long yl, long long ry, long long rs, long long n_seq,
                   RadStream s)
{
    const int units = (int)(n * eb / ub);
    const dim3 grid(blocks_for(stride * units), (unsigned)n_seq);
    CDNA_KLAUNCH(lane_gather_kernel<U>, grid, dim3(kAT), hs(s), (const U*)src->data,
                 (const int*)lane->data, (const int*)cu->data, (U*)y->data, units, (int)stride,
                 sl * eb / ub, yl * eb / ub, ry, rs);
    return st_of(hipGetLastError());
}

template <typename U>
int lane_store_go(const RadTensor* src, const RadTensor* lane, const RadTensor* dst, int ub,
                  long long eb, long long n, long long stride, long long sl, long long dl,
                  long long rs, long long rd_, long long nl, RadStream s)
{
    const int units = (int)(n * eb / ub);
    const long long total = rs * units;
    const dim3 grid(blocks_for(total), (unsigned)nl);
    CDNA_KLAUNCH(lane_store_kernel<U>, grid, dim3(kAT), hs(s), (const U*)src->data,
                 (const int*)lane->data, (U*)dst->data, units, (int)stride, sl * eb / ub,
                 dl * eb / ub, total, rd_);
    return st_of(hipGetLastError());
}
}  // namespace

/* lane_gather: src, lane, cu, y; any dtype of whole bytes, src and y alike. */
extern "C" int cdna_rad_lane_gather(const RadArgs* a, RadStream s)
{
    const RadTensor *src = cdna_opt(a, 0), *lane = cdna_opt(a, 1), *cu = cdna_opt(a, 2), *y = cdna_opt(a, 3);
    if (!src || !lane || !cu || !y) return CDNA_NO(RAD_E_INVAL);
    const long long eb = rad_dtype_bytes(y->dtype, 1);
    if (src->dtype != y->dtype || eb <= 0 || !is_i32(lane) || !is_i32(cu))
        return CDNA_NO(RAD_E_DTYPE);
    const long long n = cdna_geti_or(a, "n", 0), stride = cdna_geti_or(a, "stride", 0);
    if (n <= 0 || stride <= 0) return CDNA_NO(RAD_E_SHAPE);
    long long rs = 0, sl = 0, ry = 0, yl = 0;
    if (!rows_of(src, n, &rs, &sl) || !rows_of(y, n, &ry, &yl) || !cdna_contig(lane) ||
        !cdna_contig(cu))
        return CDNA_NO(RAD_E_STRIDE);
    const long long n_seq = cdna_numel(cu) - 1;
    if (n_seq <= 0 || cdna_numel(lane) < n_seq || ry <= 0) return CDNA_NO(RAD_E_SHAPE);
    const int ub = unit_bytes(n * eb, sl * eb, yl * eb, src->data, y->data);
    switch (ub) {
    case 16: return lane_gather_go<uint4>(src, lane, cu, y, 16, eb, n, stride, sl, yl, ry, rs, n_seq, s);
    case 8:  return lane_gather_go<uint2>(src, lane, cu, y, 8, eb, n, stride, sl, yl, ry, rs, n_seq, s);
    case 4:  return lane_gather_go<uint32_t>(src, lane, cu, y, 4, eb, n, stride, sl, yl, ry, rs, n_seq, s);
    case 2:  return lane_gather_go<uint16_t>(src, lane, cu, y, 2, eb, n, stride, sl, yl, ry, rs, n_seq, s);
    default: return lane_gather_go<uint8_t>(src, lane, cu, y, 1, eb, n, stride, sl, yl, ry, rs, n_seq, s);
    }
}

/* lane_store: src, lane (every element a lane), dst in place; src and dst alike. */
extern "C" int cdna_rad_lane_store(const RadArgs* a, RadStream s)
{
    const RadTensor *src = cdna_opt(a, 0), *lane = cdna_opt(a, 1), *dst = cdna_opt(a, 2);
    if (!src || !lane || !dst) return CDNA_NO(RAD_E_INVAL);
    const long long eb = rad_dtype_bytes(dst->dtype, 1);
    if (src->dtype != dst->dtype || eb <= 0 || !is_i32(lane)) return CDNA_NO(RAD_E_DTYPE);
    const long long n = cdna_geti_or(a, "n", 0), stride = cdna_geti_or(a, "stride", 0);
    if (n <= 0 || stride <= 0) return CDNA_NO(RAD_E_SHAPE);
    long long rs = 0, sl = 0, rd_ = 0, dl = 0;
    if (!rows_of(src, n, &rs, &sl) || !rows_of(dst, n, &rd_, &dl) || !cdna_contig(lane))
        return CDNA_NO(RAD_E_STRIDE);
    const long long nl = cdna_numel(lane);
    if (rs <= 0 || rs > stride) return CDNA_NO(RAD_E_SHAPE);
    if (nl <= 0) return RAD_OK;
    const int ub = unit_bytes(n * eb, sl * eb, dl * eb, src->data, dst->data);
    switch (ub) {
    case 16: return lane_store_go<uint4>(src, lane, dst, 16, eb, n, stride, sl, dl, rs, rd_, nl, s);
    case 8:  return lane_store_go<uint2>(src, lane, dst, 8, eb, n, stride, sl, dl, rs, rd_, nl, s);
    case 4:  return lane_store_go<uint32_t>(src, lane, dst, 4, eb, n, stride, sl, dl, rs, rd_, nl, s);
    case 2:  return lane_store_go<uint16_t>(src, lane, dst, 2, eb, n, stride, sl, dl, rs, rd_, nl, s);
    default: return lane_store_go<uint8_t>(src, lane, dst, 1, eb, n, stride, sl, dl, rs, rd_, nl, s);
    }
}

/* randn_lanes: flags, seed (two u32 an entry), lane, cu, dst bf16 or f32 in place. */
extern "C" int cdna_rad_randn_lanes(const RadArgs* a, RadStream s)
{
    const RadTensor *fl = cdna_opt(a, 0), *seed = cdna_opt(a, 1), *lane = cdna_opt(a, 2);
    const RadTensor *cu = cdna_opt(a, 3), *dst = cdna_opt(a, 4);
    if (!fl || !seed || !lane || !cu || !dst) return CDNA_NO(RAD_E_INVAL);
    if ((!is_bf16(dst) && dst->dtype != RAD_F32) || !is_i32(fl) || !is_i32(lane) || !is_i32(cu) ||
        (seed->dtype != RAD_U32 && seed->dtype != RAD_I32))
        return CDNA_NO(RAD_E_DTYPE);
    const long long n = cdna_geti_or(a, "n", 0), stride = cdna_geti_or(a, "stride", 0);
    if (n <= 0 || stride <= 0) return CDNA_NO(RAD_E_SHAPE);
    long long rd_ = 0, dl = 0;
    if (!rows_of(dst, n, &rd_, &dl) || !cdna_contig(fl) || !cdna_contig(seed) ||
        !cdna_contig(lane) || !cdna_contig(cu))
        return CDNA_NO(RAD_E_STRIDE);
    const long long n_seq = cdna_numel(cu) - 1;
    if (n_seq <= 0 || cdna_numel(fl) < n_seq || cdna_numel(lane) < n_seq ||
        cdna_numel(seed) < 2 * n_seq || rd_ < stride)
        return CDNA_NO(RAD_E_SHAPE);
    const dim3 grid(blocks_for((stride * n + 3) / 4), (unsigned)n_seq);
    if (dst->dtype == RAD_F32)
        CDNA_KLAUNCH(randn_lanes_kernel<float>, grid, dim3(kAT), hs(s), (const int*)fl->data,
                     (const uint32_t*)seed->data, (const int*)lane->data, (const int*)cu->data,
                     (float*)dst->data, (int)n, (int)stride, dl, rd_);
    else
        CDNA_KLAUNCH(randn_lanes_kernel<uint16_t>, grid, dim3(kAT), hs(s), (const int*)fl->data,
                     (const uint32_t*)seed->data, (const int*)lane->data, (const int*)cu->data,
                     (uint16_t*)dst->data, (int)n, (int)stride, dl, rd_);
    return st_of(hipGetLastError());
}

/* flow_euler: v, sigma, sigma_next, cfg (f32), pair, lane, flags (i32), seed, cu, inp?, mask?
 * (f32 a state row), state, preview?; v, inp, state and preview all bf16 or all f32. */
extern "C" int cdna_rad_flow_euler(const RadArgs* a, RadStream s)
{
    if (a->n_t < 12) return CDNA_NO(RAD_E_INVAL);
    const RadTensor *v = cdna_opt(a, 0), *sg = cdna_opt(a, 1), *sgn = cdna_opt(a, 2), *cfg = cdna_opt(a, 3);
    const RadTensor *pair = cdna_opt(a, 4), *lane = cdna_opt(a, 5), *fl = cdna_opt(a, 6);
    const RadTensor *seed = cdna_opt(a, 7), *cu = cdna_opt(a, 8), *inp = cdna_opt(a, 9);
    const RadTensor *mask = cdna_opt(a, 10), *st = cdna_opt(a, 11);
    const RadTensor *pv = a->n_t > 12 ? cdna_opt(a, 12) : nullptr;
    if (!v || !sg || !sgn || !cfg || !pair || !lane || !fl || !seed || !cu || !st)
        return CDNA_NO(RAD_E_INVAL);
    const uint32_t dt = st->dtype;
    if ((dt != RAD_BF16 && dt != RAD_F32) || v->dtype != dt || (pv && pv->dtype != dt) ||
        (inp && inp->dtype != dt) || (mask && mask->dtype != RAD_F32) || sg->dtype != RAD_F32 ||
        sgn->dtype != RAD_F32 || cfg->dtype != RAD_F32 || !is_i32(pair) || !is_i32(lane) ||
        !is_i32(fl) || !is_i32(cu) || (seed->dtype != RAD_U32 && seed->dtype != RAD_I32))
        return CDNA_NO(RAD_E_DTYPE);
    const long long n = cdna_geti_or(a, "n", 0), stride = cdna_geti_or(a, "stride", 0);
    if (n <= 0 || stride <= 0) return CDNA_NO(RAD_E_SHAPE);
    long long rv = 0, vl = 0, rst = 0, sl = 0, rp = 0, pl = 0, ri = 0, il = 0;
    if (!rows_of(v, n, &rv, &vl) || !rows_of(st, n, &rst, &sl) ||
        (pv && !rows_of(pv, n, &rp, &pl)) || (inp && !rows_of(inp, n, &ri, &il)) ||
        (mask && !cdna_contig(mask)))
        return CDNA_NO(RAD_E_STRIDE);
    for (const RadTensor* e : { sg, sgn, cfg, pair, lane, fl, seed, cu })
        if (!cdna_contig(e)) return CDNA_NO(RAD_E_STRIDE);
    const long long n_seq = cdna_numel(cu) - 1;
    if (n_seq <= 0 || rst < stride) return CDNA_NO(RAD_E_SHAPE);
    for (const RadTensor* e : { sg, sgn, cfg, pair, lane, fl })
        if (cdna_numel(e) < n_seq) return CDNA_NO(RAD_E_SHAPE);
    if (cdna_numel(seed) < 2 * n_seq || (pv && rp < rst) || (inp && ri < rst) ||
        (mask && cdna_numel(mask) < rst))
        return CDNA_NO(RAD_E_SHAPE);
    const dim3 grid(blocks_for(stride * n), (unsigned)n_seq);
#define CDNA_FE(T)                                                                                 \
    CDNA_KLAUNCH(flow_euler_kernel<T>, grid, dim3(kAT), hs(s), (const T*)v->data,                \
                 (const float*)sg->data, (const float*)sgn->data, (const float*)cfg->data,       \
                 (const int*)pair->data, (const int*)lane->data, (const int*)fl->data,           \
                 (const uint32_t*)seed->data, (const int*)cu->data,                              \
                 inp ? (const T*)inp->data : nullptr, mask ? (const float*)mask->data : nullptr, \
                 (T*)st->data, pv ? (T*)pv->data : nullptr, (int)n, (int)stride, vl, il, sl, pl, \
                 rst)
    if (dt == RAD_F32) CDNA_FE(float);
    else               CDNA_FE(uint16_t);
#undef CDNA_FE
    return st_of(hipGetLastError());
}

/* iota: y i32 or i64, contiguous. */
extern "C" int cdna_rad_iota(const RadArgs* a, RadStream s)
{
    const RadTensor* y = cdna_opt(a, 0);
    if (!y) return CDNA_NO(RAD_E_INVAL);
    if (!is_int(y)) return CDNA_NO(RAD_E_DTYPE);
    if (!cdna_contig(y)) return CDNA_NO(RAD_E_STRIDE);
    const long long n = cdna_numel(y), period = cdna_geti_or(a, "period", 0);
    if (n <= 0 || period < 0) return CDNA_NO(RAD_E_SHAPE);
    const long long start = cdna_geti_or(a, "start", 0), step = cdna_geti_or(a, "step", 1);
    if (y->dtype == RAD_I32)
        CDNA_KLAUNCH(iota_kernel<int32_t>, dim3(blocks_for(n)), dim3(kAT), hs(s),
                     (int32_t*)y->data, n, start, step, period);
    else
        CDNA_KLAUNCH(iota_kernel<int64_t>, dim3(blocks_for(n)), dim3(kAT), hs(s),
                     (int64_t*)y->data, n, start, step, period);
    return st_of(hipGetLastError());
}

/* cu_repeat: len (i32 or i64, element 0), y i32 or i64 contiguous. */
extern "C" int cdna_rad_cu_repeat(const RadArgs* a, RadStream s)
{
    const RadTensor *len = cdna_opt(a, 0), *y = cdna_opt(a, 1);
    if (!len || !y) return CDNA_NO(RAD_E_INVAL);
    if (!is_int(len) || !is_int(y)) return CDNA_NO(RAD_E_DTYPE);
    if (!cdna_contig(y)) return CDNA_NO(RAD_E_STRIDE);
    const long long n = cdna_numel(y), mult = cdna_geti_or(a, "mult", 1);
    if (n <= 0 || mult <= 0 || cdna_numel(len) < 1) return CDNA_NO(RAD_E_SHAPE);
    const dim3 grid(blocks_for(n));
#define CDNA_CR(TL, TI)                                                                            \
    CDNA_KLAUNCH((cu_repeat_kernel<TL, TI>), grid, dim3(kAT), hs(s), (const TL*)len->data,      \
                 (TI*)y->data, n, mult)
    if (len->dtype == RAD_I32) { if (y->dtype == RAD_I32) CDNA_CR(int32_t, int32_t); else CDNA_CR(int32_t, int64_t); }
    else                       { if (y->dtype == RAD_I32) CDNA_CR(int64_t, int32_t); else CDNA_CR(int64_t, int64_t); }
#undef CDNA_CR
    return st_of(hipGetLastError());
}

/* ===================================================================== gather_rows2
 *
 * y[i] = idx[i] >= 0 ? a[idx[i]] : b[-1 - idx[i]] (libref's ref_gather_rows2), a row out of range
 * zero. Rows are copied as raw elements of the activation's width. When b is y itself (Anima
 * assembles a sequence in place) the rows are copied in order by one block, as libref's loop does,
 * so a row read after it was written reads the new value. */
namespace {
template <typename T>
__global__ void __launch_bounds__(256)
gather_rows2_kernel(const T* __restrict__ A, const T* B, const void* __restrict__ idx, int idx64,
                    T* Y, long long rows, long long n, long long ra, long long rb,
                    long long a_ld, long long b_ld, long long y_ld, int serial)
{
    const long long i0 = serial ? 0 : (long long)blockIdx.x;
    const long long i1 = serial ? rows : i0 + 1;
    for (long long i = i0; i < i1; ++i) {
        const long long r = idx64 ? ((const int64_t*)idx)[i] : (long long)((const int32_t*)idx)[i];
        const T* src = r >= 0 ? A : B;
        const long long row = r >= 0 ? r : -1 - r;
        const bool ok = row < (r >= 0 ? ra : rb);
        const long long ld = r >= 0 ? a_ld : b_ld;
        for (long long c = threadIdx.x; c < n; c += 256)
            Y[i * y_ld + c] = ok ? src[row * ld + c] : (T)0;
        if (serial) __syncthreads();
    }
}
}  // namespace

extern "C" int cdna_rad_gather_rows2(const RadArgs* a, RadStream stream)
{
    if (a->n_t < 4) return CDNA_NO(RAD_E_INVAL);
    const RadTensor *A = &a->t[0], *B = &a->t[1], *I = &a->t[2], *Y = &a->t[3];
    const long long n = cdna_geti_or(a, "n", 0);
    if (n <= 0) return CDNA_NO(RAD_E_SHAPE);
    if (A->dtype != Y->dtype || B->dtype != Y->dtype) return CDNA_NO(RAD_E_DTYPE);
    if (I->dtype != RAD_I32 && I->dtype != RAD_I64) return CDNA_NO(RAD_E_DTYPE);
    const int es = (int)rad_dtype_bytes(Y->dtype, 1);
    if (es != 2 && es != 4) return CDNA_NO(RAD_E_DTYPE);
    long long rows = 0, ra = 0, rb = 0;
    const long long y_ld = cdna_rows_pitch(Y, n, &rows);
    const long long a_ld = cdna_rows_pitch(A, n, &ra);
    const long long b_ld = cdna_rows_pitch(B, n, &rb);
    if (y_ld < 0 || a_ld < 0 || b_ld < 0 || rows <= 0 || cdna_numel(I) < rows || !cdna_contig(I))
        return CDNA_NO(RAD_E_SHAPE);
    const int serial = B->data == Y->data ? 1 : 0;
    const dim3 grid((unsigned)(serial ? 1 : rows)), block(256);
    hipStream_t s = (hipStream_t)(uintptr_t)stream;
    const int i64 = I->dtype == RAD_I64;
    if (es == 2)
        CDNA_KLAUNCH(gather_rows2_kernel<uint16_t>, grid, block, s, (const uint16_t*)A->data,
                     (const uint16_t*)B->data, I->data, i64, (uint16_t*)Y->data, rows, n, ra, rb,
                     a_ld, b_ld, y_ld, serial);
    else
        CDNA_KLAUNCH(gather_rows2_kernel<uint32_t>, grid, block, s, (const uint32_t*)A->data,
                     (const uint32_t*)B->data, I->data, i64, (uint32_t*)Y->data, rows, n, ra, rb,
                     a_ld, b_ld, y_ld, serial);
    return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
}
