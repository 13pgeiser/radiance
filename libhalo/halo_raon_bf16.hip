/* Derived from libr4d/r4d_raon_bf16.hip by the libhalo rename transform (2026-12-01),
 * then ported to gfx1151; see libhalo/README.md.
 *
 * Raon-1's multi-stream residual (Raon_mHC) and the RDA erase/write fold.
 *
 * All three Raon_mHC ops run on the card: the selector and the two stream rewrites, with
 * libref/ref_raon_mhc.cpp the oracle for each and libref/ref_rda.cpp the oracle for the V
 * scale. The rounding discipline follows the references: the gates and chart matrix are read
 * as the stored f32 the route writes, the streams and branch as stored bf16, the products and
 * sums run in f32, and the store is the op's one rounding to the model dtype (aggregate()'s
 * and mix()'s rules).
 *
 * The serve geometry (n 2560, streams 4; heads 40, head_v 128) is the only shape the rows
 * claim, and the kernels stay generic over the bands the rows admit.
 */
#include <hip/hip_runtime.h>

#include <cmath>
#include "halo_args.h"
#include "halo_common.h"
#include "halo_emit.h"
#include "halo_gdn_args.h"

namespace {

constexpr int kThreads    = 256;
constexpr int kMaxStreams = 8;  // the arch block refuses streams outside 2..8
constexpr int kMaxSel     = 2 * kMaxStreams + (kMaxStreams - 1) * (kMaxStreams - 1);  // the selector at s 8

/* ============================================================== raon_mhc_route
 *
 * The per-row selector: one rsqrt over the whole wide row, the selector GEMM rounded to the
 * stored bf16 before the scale (training parity), the sigmoid gates on the first 2*s columns
 * and the Helmert chart point over the trailing (s-1)^2 columns. The outputs are f32, read
 * back as stored by the device-side agg and mix.
 *
 * Bit-truth is libref's per-row operation order (ref_raon_mhc.cpp; libavx keeps it too): the
 * row's squared norm is one f64 chain over the streams*n values and each selector column one
 * f32 chain over the row, so each chain is one thread's work and the rows run in parallel
 * across the grid. The f64 norm is the reference's own and the only double-precision work;
 * the chart is at most 8 x 8 and its constants and solve run per block in LDS in the
 * reference's order. Grid (1, rows): thread 0 owns the norm and the chart, threads 1..sel
 * own the selector columns.
 */
__device__ __forceinline__ float rr_sig(float x) {
    /* libref's act_sigmoid: the double exp rounded once to float. */
    return 1.0f / (1.0f + (float)std::exp((double)-x));
}

__global__ __launch_bounds__(kThreads)
void raon_mhc_route_kernel(const unsigned short* __restrict__ stream,
                           const unsigned short* __restrict__ fn,
                           const float* __restrict__ scale, const float* __restrict__ base,
                           float* __restrict__ hpre, float* __restrict__ hpost, float* __restrict__ hres,
                           long rows, long n, int s, float eps, float pf,
                           long srow, long frow, long hrow, long prow, long rrow) {
    const long r = blockIdx.y;
    if (r >= rows) return;
    const long hn = n * s;
    const int  nm = s - 1, m = nm * nm, sel = 2 * s + m;
    __shared__ float s_q[kMaxStreams][kMaxStreams - 1];
    __shared__ float s_b[kMaxStreams][kMaxStreams];
    __shared__ float s_z[kMaxSel];
    __shared__ float s_inv;
    const unsigned short* sp = stream + r * srow;
    if (threadIdx.x == 0) {
        /* The chart constants, libref's build order: column k is k ones then -k over
         * sqrt(k(k+1)); B is (I + 11^T/s)/2. f32, exact for the bands the rows admit.
         * libref's Q is a zero-filled vector -- the entries below each column's -k entry
         * are defined as zero, and every reader below (mq, e, rho) walks the full
         * s x nm slab, so initialize the whole array before building columns. */
        for (int i = 0; i < kMaxStreams; ++i)
            for (int c = 0; c < kMaxStreams - 1; ++c) s_q[i][c] = 0.0f;
        for (int k = 1; k < s; ++k) {
            for (int i = 0; i < k; ++i) s_q[i][k - 1] = 1.0f;
            s_q[k][k - 1] = -(float)k;
            const float sc = 1.0f / std::sqrt((float)k * (float)(k + 1));
            for (int i = 0; i < s; ++i) s_q[i][k - 1] *= sc;
        }
        const float invs = 1.0f / (float)s;
        for (int i = 0; i < s; ++i)
            for (int j = 0; j < s; ++j)
                s_b[i][j] = 0.5f * ((i == j) ? 1.0f + invs : invs);
        /* The row's squared norm: the reference's f64 chain over the whole wide row. */
        double sq = 0.0;
        for (long i = 0; i < hn; ++i) {
            const double v = (double)bf16_to_f32(sp[i]);
            sq += v * v;
        }
        s_inv = 1.0f / std::sqrt((float)(sq / (double)hn) + eps);
    }
    if (threadIdx.x > 0 && (int)threadIdx.x <= sel) {
        /* Selector column k: the model-dtype GEMM in f32 over the row, rounded to the stored
         * bf16 before the scale is applied. */
        const unsigned short* fp = fn + ((long)threadIdx.x - 1) * frow;
        float acc = 0.0f;
        for (long i = 0; i < hn; ++i) acc += bf16_to_f32(sp[i]) * bf16_to_f32(fp[i]);
        s_z[threadIdx.x - 1] = bf16_to_f32(f32_to_bf16(acc));
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        const float inv = s_inv;
        const float alp = scale[0], app = scale[1], az = scale[2], gam = rr_sig(scale[3]);
        for (int k = 0; k < sel; ++k) s_z[k] *= inv;
        float* hp = hpre + r * hrow;
        float* ho = hpost + r * prow;
        for (int c = 0; c < s; ++c) {
            hp[c] = rr_sig(alp * s_z[c] + base[c]);
            ho[c] = pf * rr_sig(app * s_z[s + c] + base[s + c]);
        }
        /* t_z -> chart: E = Q t_z Q^T, then the rho correction onto B. */
        float tz[kMaxStreams - 1][kMaxStreams - 1];
        for (int k = 0; k < nm; ++k)
            for (int b = 0; b < nm; ++b)
                tz[k][b] = az * s_z[2 * s + k * nm + b] + base[2 * s + k * nm + b];
        float mq[kMaxStreams][kMaxStreams - 1];
        for (int i = 0; i < s; ++i)
            for (int b = 0; b < nm; ++b) {
                float acc = 0.0f;
                for (int k = 0; k < nm; ++k) acc += s_q[i][k] * tz[k][b];
                mq[i][b] = acc;
            }
        float e[kMaxStreams][kMaxStreams];
        for (int i = 0; i < s; ++i)
            for (int j = 0; j < s; ++j) {
                float acc = 0.0f;
                for (int k = 0; k < nm; ++k) acc += mq[i][k] * s_q[j][k];
                e[i][j] = acc;
            }
        float rho = 0.0f;
        for (int k = 0; k < s * s; ++k) {
            const float v = -e[k / s][k % s] / s_b[k / s][k % s];
            if (v > rho) rho = v;
        }
        const float esc = 1.0f / (1.0f + rho);
        float* hr = hres + r * rrow;
        for (int i = 0; i < s; ++i)
            for (int j = 0; j < s; ++j) {
                const float phi = s_b[i][j] + esc * e[i][j];
                hr[i * s + j] = (1.0f - gam) * (i == j ? 1.0f : 0.0f) + gam * phi;
            }
    }
}

/* ============================================================== raon_mhc_agg
 *
 * x[i] = sum_c h_pre[c] * stream[c][i]: the block's input over the packed streams row
 * (streams * n wide), one rounding at the store. One workgroup per (row, n-tile); the row's
 * gates live in LDS, as hc_write's gains do. */
__global__ __launch_bounds__(kThreads)
void raon_mhc_agg_kernel(const unsigned short* __restrict__ stream, const float* __restrict__ hpre,
                         unsigned short* __restrict__ y,
                         long rows, long n, int s, long srow, long hrow, long yrow) {
    const long r = blockIdx.y;
    if (r >= rows) return;
    __shared__ float s_g[kMaxStreams];
    if ((int)threadIdx.x < s) s_g[threadIdx.x] = hpre[r * hrow + threadIdx.x];
    __syncthreads();
    const unsigned short* sp = stream + r * srow;
    unsigned short*       yp = y + r * yrow;
    for (long i = (long)blockIdx.x * kThreads + threadIdx.x; i < n; i += (long)gridDim.x * kThreads) {
        float acc = 0.0f;
        for (int c = 0; c < s; ++c) acc += s_g[c] * bf16_to_f32(sp[(long)c * n + i]);
        yp[i] = f32_to_bf16(acc);
    }
}

/* ============================================================== raon_mhc_mix
 *
 * out[i][k] = h_post[i] * branch[k] + sum_j h_res[i][j] * stream[j][k]: the chart mixing plus
 * the branch written back into every stream, one rounding at the store. The row's s gains and
 * the s x s chart matrix live in LDS; the grid is (streams * n-tiles, rows), so a block names
 * its stream by its own index rather than dividing each output. Each thread's accumulation is
 * the reference's: the branch term first, then the streams in ascending order. */
__global__ __launch_bounds__(kThreads)
void raon_mhc_mix_kernel(const unsigned short* __restrict__ stream,
                         const unsigned short* __restrict__ branch,
                         const float* __restrict__ hpost, const float* __restrict__ hres,
                         unsigned short* __restrict__ out,
                         long rows, long n, int s, long srow, long brow, long prow, long rrow,
                         long orow) {
    const long r = blockIdx.y;
    if (r >= rows) return;
    __shared__ float s_post[kMaxStreams];
    __shared__ float s_res[kMaxStreams][kMaxStreams];
    for (int t = threadIdx.x; t < s; t += kThreads) s_post[t] = hpost[r * prow + t];
    for (int t = threadIdx.x; t < s * s; t += kThreads) s_res[t / s][t % s] = hres[r * rrow + t];
    __syncthreads();
    const long bps = (n + kThreads - 1) / kThreads;   // n-tiles per stream
    const int  i   = blockIdx.x / bps;                // this block's stream
    const long k0  = ((long)blockIdx.x - (long)i * bps) * kThreads + threadIdx.x;
    const unsigned short* sp = stream + r * srow;
    const unsigned short* bp = branch + r * brow;
    unsigned short*       op = out + r * orow;
    for (long k = k0; k < n; k += bps * kThreads) {
        float acc = s_post[i] * bf16_to_f32(bp[k]);
        for (int j = 0; j < s; ++j) acc += s_res[i][j] * bf16_to_f32(sp[(long)j * n + k]);
        op[(long)i * n + k] = f32_to_bf16(acc);
    }
}

/* ============================================================== rda_v_scale
 *
 * o[i] = v[i] * scale over the head_v run, one scalar per (row, head):
 * scale = exp(logsigmoid(beta + delta) - logsigmoid(beta)), the write gate over the erase
 * gate. beta and delta are the raw b_proj / rda_w_proj rows, f32 at serve time.
 * libref/ref_rda.cpp and libavx/avx_rda.cpp agree to the bit in f32 on the same
 * sequence -- the two-sided stable log-sigmoid, every transcendental a double call rounded
 * once to float -- and this kernel repeats it. FP64 is slow on this card too, but the work
 * is five transcendentals per (row, head) by one thread of a (row, head) block, and the
 * heads run in parallel across the CUs: the cost is one chain of latency, not a throughput
 * deficit, at the step's row count.
 */
__device__ __forceinline__ float rv_logsig(float x) {
    const float e = (x >= 0.0f) ? (float)exp(-(double)x) : (float)exp((double)x);
    const float l = (float)log1p((double)e);
    return (x >= 0.0f) ? -l : x - l;
}

__global__ __launch_bounds__(kThreads)
void rda_v_scale_kernel(const unsigned short* __restrict__ v, const float* __restrict__ beta,
                        const float* __restrict__ delta, unsigned short* __restrict__ o,
                        long rows, long H, long D, long vrow, long brow, long drow, long orow) {
    const long r = blockIdx.y;
    if (r >= rows) return;
    const int h = (int)blockIdx.x;
    __shared__ float s_scale;
    if (threadIdx.x == 0) {
        const float b = beta[r * brow + h];
        const float d = delta[r * drow + h];
        s_scale = (float)exp((double)(rv_logsig(b + d) - rv_logsig(b)));
    }
    __syncthreads();
    const unsigned short* vp = v + r * vrow + (long)h * D;
    unsigned short*       op = o + r * orow + (long)h * D;
    for (long i = threadIdx.x; i < D; i += kThreads) op[i] = f32_to_bf16(bf16_to_f32(vp[i]) * s_scale);
}

}  // namespace

// ============================================================== the plugin ABI entry points

enum { RRT_STREAM = 0, RRT_FN, RRT_SCALE, RRT_BASE, RRT_HPRE, RRT_HPOST, RRT_HRES };
enum { RMA_STREAM = 0, RMA_HPRE, RMA_Y };
enum { RMM_STREAM = 0, RMM_BRANCH, RMM_HPOST, RMM_HRES, RMM_OUT };
enum { RVS_V = 0, RVS_BETA, RVS_DELTA, RVS_O };

/* Raon_mHC's selector: the RMS-scaled GEMM over the wide row, the gates and the Helmert
 * chart point. `fn` is the fused phi_pre|phi_post|phi_z rows, `scale` (a_pre, a_post, a_z,
 * eta) and `base` (b_pre|b_post|b_z) the small f32 tensors, the outputs f32 for the
 * device-side agg and mix. */
extern "C" int halo_rad_raon_mhc_route(const RadArgs* a, RadStream stream) {
    const RadTensor* stm   = halo_opt(a, RRT_STREAM);
    const RadTensor* fn    = halo_opt(a, RRT_FN);
    const RadTensor* scale = halo_opt(a, RRT_SCALE);
    const RadTensor* base  = halo_opt(a, RRT_BASE);
    const RadTensor* hpre  = halo_opt(a, RRT_HPRE);
    const RadTensor* hpost = halo_opt(a, RRT_HPOST);
    const RadTensor* hres  = halo_opt(a, RRT_HRES);
    if (!stm || !fn || !scale || !base || !hpre || !hpost || !hres) return HALO_NO(RAD_E_INVAL);
    HALO_DT(stm, RAD_BF16); HALO_DT(fn, RAD_BF16); HALO_DT(scale, RAD_F32); HALO_DT(base, RAD_F32);
    HALO_DT(hpre, RAD_F32); HALO_DT(hpost, RAD_F32); HALO_DT(hres, RAD_F32);
    const long long n = halo_geti_or(a, "n", 0), s = halo_geti_or(a, "streams", 0);
    if (n <= 0 || s < 2 || s > kMaxStreams) return HALO_NO(RAD_E_SHAPE);
    const float eps = (float)halo_getf(a, "eps", 1e-5), pf = (float)halo_getf(a, "post_factor", 2.0);
    const long long sel = 2 * s + (s - 1) * (s - 1);
    long long rows = 0, fnrows = 0, prows = 0, orows = 0, rrows = 0;
    const long long srow = halo_rows_pitch(stm, n * s, &rows);
    const long long frow = halo_rows_pitch(fn, n * s, &fnrows);
    const long long hrow = halo_rows_pitch(hpre, s, &prows);
    const long long prow = halo_rows_pitch(hpost, s, &orows);
    const long long rrow = halo_rows_pitch(hres, s * s, &rrows);
    if (srow < 0 || frow < 0 || hrow < 0 || prow < 0 || rrow < 0 || rows <= 0 || fnrows < sel ||
        prows < rows || orows < rows || rrows < rows)
        return HALO_NO(RAD_E_STRIDE);
    if (halo_numel(scale) < 4 || halo_numel(base) < sel || !halo_contig(scale) || !halo_contig(base))
        return HALO_NO(RAD_E_SHAPE);

    return HALO_EMIT(stream, raon_mhc_route_kernel, dim3(1, (unsigned)rows), dim3(kThreads), 0,
                     (const unsigned short*)stm->data, (const unsigned short*)fn->data,
                     (const float*)scale->data, (const float*)base->data,
                     (float*)hpre->data, (float*)hpost->data, (float*)hres->data,
                     (long)rows, (long)n, (int)s, eps, pf,
                     (long)srow, (long)frow, (long)hrow, (long)prow, (long)rrow);
}

/* Raon_mHC's block input: x[i] = sum_c h_pre[c] * stream[c][i]. */
extern "C" int halo_rad_raon_mhc_agg(const RadArgs* a, RadStream stream) {
    const RadTensor* stm  = halo_opt(a, RMA_STREAM);
    const RadTensor* hpre = halo_opt(a, RMA_HPRE);
    const RadTensor* y    = halo_opt(a, RMA_Y);
    if (!stm || !hpre || !y) return HALO_NO(RAD_E_INVAL);
    HALO_DT(stm, RAD_BF16); HALO_DT(hpre, RAD_F32); HALO_DT(y, RAD_BF16);
    const long long n = halo_geti_or(a, "n", 0), s = halo_geti_or(a, "streams", 0);
    if (n <= 0 || s < 2 || s > kMaxStreams) return HALO_NO(RAD_E_SHAPE);
    long long rows = 0, srows = 0, yrows = 0;
    const long long srow = halo_rows_pitch(stm, n * s, &srows);
    const long long hrow = halo_rows_pitch(hpre, s, &rows);
    const long long yrow = halo_rows_pitch(y, n, &yrows);
    if (srow < 0 || hrow < 0 || yrow < 0 || srows < rows || yrows < rows)
        return HALO_NO(RAD_E_STRIDE);

    const unsigned blocks = (unsigned)((n + kThreads - 1) / kThreads);
    return HALO_EMIT(stream, raon_mhc_agg_kernel, dim3(blocks, (unsigned)rows), dim3(kThreads), 0,
                     (const unsigned short*)stm->data, (const float*)hpre->data,
                     (unsigned short*)y->data, (long)rows, (long)n, (int)s,
                     (long)srow, (long)hrow, (long)yrow);
}

/* Raon_mHC's write-back: stream' = h_res @ stream + h_post (*) branch, into `out`. */
extern "C" int halo_rad_raon_mhc_mix(const RadArgs* a, RadStream stream) {
    const RadTensor* stm   = halo_opt(a, RMM_STREAM);
    const RadTensor* br    = halo_opt(a, RMM_BRANCH);
    const RadTensor* hpost = halo_opt(a, RMM_HPOST);
    const RadTensor* hres  = halo_opt(a, RMM_HRES);
    const RadTensor* out   = halo_opt(a, RMM_OUT);
    if (!stm || !br || !hpost || !hres || !out) return HALO_NO(RAD_E_INVAL);
    HALO_DT(stm, RAD_BF16); HALO_DT(br, RAD_BF16); HALO_DT(hpost, RAD_F32); HALO_DT(hres, RAD_F32);
    HALO_DT(out, RAD_BF16);
    const long long n = halo_geti_or(a, "n", 0), s = halo_geti_or(a, "streams", 0);
    if (n <= 0 || s < 2 || s > kMaxStreams) return HALO_NO(RAD_E_SHAPE);
    long long rows = 0, srows = 0, brows = 0, prows = 0, rrows = 0;
    const long long srow = halo_rows_pitch(stm, n * s, &srows);
    const long long brow = halo_rows_pitch(br, n, &brows);
    const long long prow = halo_rows_pitch(hpost, s, &prows);
    const long long rrow = halo_rows_pitch(hres, s * s, &rrows);
    const long long orow = halo_rows_pitch(out, n * s, &rows);
    if (srow < 0 || brow < 0 || prow < 0 || rrow < 0 || orow < 0 || srows < rows ||
        brows < rows || prows < rows || rrows < rows)
        return HALO_NO(RAD_E_STRIDE);

    const unsigned bps = (unsigned)((n + kThreads - 1) / kThreads);
    return HALO_EMIT(stream, raon_mhc_mix_kernel, dim3((unsigned)s * bps, (unsigned)rows),
                     dim3(kThreads), 0,
                     (const unsigned short*)stm->data, (const unsigned short*)br->data,
                     (const float*)hpost->data, (const float*)hres->data,
                     (unsigned short*)out->data, (long)rows, (long)n, (int)s,
                     (long)srow, (long)brow, (long)prow, (long)rrow, (long)orow);
}

/* RDA's erase/write fold: o = v * exp(logsigmoid(beta + delta) - logsigmoid(beta)). `v` may be
 * a column slice of the conv row (the RDA block passes the v slice of its qkv conv), so the
 * row pitch is read off the operand, not assumed to be heads * head_v. */
extern "C" int halo_rad_rda_v_scale(const RadArgs* a, RadStream stream) {
    const RadTensor* v     = halo_opt(a, RVS_V);
    const RadTensor* beta  = halo_opt(a, RVS_BETA);
    const RadTensor* delta = halo_opt(a, RVS_DELTA);
    const RadTensor* o     = halo_opt(a, RVS_O);
    if (!v || !beta || !delta || !o) return HALO_NO(RAD_E_INVAL);
    HALO_DT(v, RAD_BF16); HALO_DT(beta, RAD_F32); HALO_DT(delta, RAD_F32); HALO_DT(o, RAD_BF16);
    const long long H = halo_geti_or(a, "heads", 0), D = halo_geti_or(a, "head_v", 0);
    if (H <= 0 || D <= 0) return HALO_NO(RAD_E_SHAPE);
    long long rows = 0, orows = 0, brows = 0, drows = 0;
    const long long vrow = halo_rows_pitch(v, H * D, &rows);
    const long long orow = halo_rows_pitch(o, H * D, &orows);
    const long long brow = halo_rows_pitch(beta, H, &brows);
    const long long drow = halo_rows_pitch(delta, H, &drows);
    if (vrow < 0 || orow < 0 || brow < 0 || drow < 0 || orows < rows || brows < rows ||
        drows < rows)
        return HALO_NO(RAD_E_STRIDE);

    return HALO_EMIT(stream, rda_v_scale_kernel, dim3((unsigned)H, (unsigned)rows), dim3(kThreads),
                     0, (const unsigned short*)v->data, (const float*)beta->data,
                     (const float*)delta->data, (unsigned short*)o->data,
                     (long)rows, (long)H, (long)D, (long)vrow, (long)brow, (long)drow, (long)orow);
}
