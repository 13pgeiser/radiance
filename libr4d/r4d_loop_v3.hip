/* r4d_loop_v3.hip -- Qwen4-35B-A3B Surgical Loop v3 ultra-fast chained kernels (Round 2):
 *   1. loop_v3_entry_prep:      register-cached 4-stream grouped RMSNorm + rms_match + tanh blend (in-place b_h)
 *   2. loop_v3_grouped_rmsnorm: register-cached 4-stream per-stream grouped RMSNorm
 *   3. loop_v3_entry_a_sum:     fused mid = ns @ a_s^T + na @ a_a^T (3 ops -> 1, eliminates b_mid128_b)
 *   4. loop_v3_lora_b_add:      zero-LDS WMMA Y = bf16(in_y + bf16(Mid @ W^T)) [r4d_chain_wait_vec]
 *   5. loop_v3_mixer_apply:     zero-LDS WMMA Y = bf16(in_y * scale + bf16(Mid @ W^T)) (3 ops -> 1)
 *   6. loop_v3_lora_b2 / b3:    fused 2-way & 3-way sibling lora_b_add (eliminates 30 launches/step) [wait_vec]
 *   7. loop_v3_lora_a2 / a3:    fused 2-way & 3-way sibling lora_a split-K WMMA, adaptive MT [wait_vec]
 *   8. loop_v3_lora_ab_add:     single-launch fused rank-16 Y += (X @ Wa^T) @ Wb^T for M <= 16 (-48 launches/step) [wait_vec]
 */
#include "r4d.h"
#include "r4d_args.h"
#include "r4d_chain.h"
#include "r4d_common.h"
#include "r4d_emit.h"
#include "r4d_gdn_wmma.h"
#include "r4d_launch.h"
#include "r4d_plugin.h"
#include "rad_plugin.h"

#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>

namespace {

constexpr int kWaves  = 8;
constexpr int kThr    = kWaves * 32;  /* 256 threads per (token, stream) */
constexpr int kWave32 = 32;
constexpr int kRegCap = 12;           /* covers d <= 3072 in registers */

typedef __attribute__((address_space(1))) const unsigned long long* r4d_loop_gu2;

__device__ __forceinline__ v8bf loop_fragU(r4d_loop_gu2 p, int u) {
    union { unsigned long long w[2]; v8bf f; } x;
    x.w[0] = p[4 * u];
    x.w[1] = p[4 * u + 2];
    return x.f;
}

/* ---- 1. loop_v3_entry_prep (register-cached, safe when out_bm == s_prev) --------------------- */

template <class CH>
__global__ __launch_bounds__(256) void loop_v3_entry_prep_kernel(
    const uint16_t* __restrict__ anchor, long long a_ld,
    const uint16_t* s_prev, long long s_ld,
    const float* __restrict__ norm_a,
    const float* __restrict__ norm_s,
    const float* __restrict__ tanh_gs,
    uint16_t* __restrict__ out_na, long long na_ld,
    uint16_t* __restrict__ out_ns, long long ns_ld,
    uint16_t* out_bm, long long bm_ld,
    long long M, int hc, int d, float eps, bool rms_match_ns) {
    if (CH::on) r4d_chain_wait();
    __shared__ float sw_a[kWaves];
    __shared__ float sw_s[kWaves];
    __shared__ float sw_ns[kWaves];

    const int tid  = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int s    = (int)blockIdx.y;
    const int off  = s * d;
    const float inv_d = 1.0f / (float)d;
    const bool fast_reg = (d <= kRegCap * kThr);

    for (long long m = (long long)blockIdx.x; m < M; m += (long long)gridDim.x) {
        const uint16_t* ar = anchor + m * a_ld + off;
        const uint16_t* sr = s_prev + m * s_ld + off;
        uint16_t* nar      = out_na + m * na_ld + off;
        uint16_t* nsr      = out_ns + m * ns_ld + off;
        uint16_t* bmr      = out_bm + m * bm_ld + off;

        if (fast_reg) {
            float raf[kRegCap], rsf[kRegCap], rns[kRegCap];
            float sa2 = 0.0f, ss2 = 0.0f;
            int cnt = 0;
            for (int j = tid; j < d; j += kThr, ++cnt) {
                const float af = bf16_to_f32(ar[j]);
                const float sf = bf16_to_f32(sr[j]);
                raf[cnt] = af;
                rsf[cnt] = sf;
                sa2 += af * af;
                ss2 += sf * sf;
            }
            sa2 = r4d_wave_sum(sa2);
            ss2 = r4d_wave_sum(ss2);
            if (lane == 0) { sw_a[wave] = sa2; sw_s[wave] = ss2; }
            lds_barrier();
            float tot_a = 0.0f, tot_s = 0.0f;
#pragma unroll
            for (int w = 0; w < kWaves; ++w) { tot_a += sw_a[w]; tot_s += sw_s[w]; }
            const float rms_a = sqrtf(tot_a * inv_d + eps);
            const float inv_a = 1.0f / rms_a;
            const float inv_s = rsqrtf(tot_s * inv_d + eps);

            float sns2 = 0.0f;
            cnt = 0;
            for (int j = tid; j < d; j += kThr, ++cnt) {
                const float nav = raf[cnt] * inv_a * norm_a[off + j];
                const float nsv = rsf[cnt] * inv_s * norm_s[off + j];
                rns[cnt] = nsv;
                nar[j] = f32_to_bf16(nav);
                nsr[j] = f32_to_bf16(nsv);
                sns2 += nsv * nsv;
            }
            sns2 = r4d_wave_sum(sns2);
            if (lane == 0) sw_ns[wave] = sns2;
            lds_barrier();
            float tot_ns = 0.0f;
#pragma unroll
            for (int w = 0; w < kWaves; ++w) tot_ns += sw_ns[w];
            const float s_hat_scale = rms_match_ns ? rms_a * rsqrtf(tot_ns * inv_d + eps) : rms_a;

            cnt = 0;
            for (int j = tid; j < d; j += kThr, ++cnt) {
                const float s_hat = rns[cnt] * s_hat_scale;
                const float tgs   = tanh_gs[off + j];
                bmr[j] = f32_to_bf16(raf[cnt] + tgs * (s_hat - raf[cnt]));
            }
        } else {
            float sa2 = 0.0f, ss2 = 0.0f;
            for (int j = tid; j < d; j += kThr) {
                const float af = bf16_to_f32(ar[j]);
                const float sf = bf16_to_f32(sr[j]);
                sa2 += af * af;
                ss2 += sf * sf;
            }
            sa2 = r4d_wave_sum(sa2);
            ss2 = r4d_wave_sum(ss2);
            if (lane == 0) { sw_a[wave] = sa2; sw_s[wave] = ss2; }
            lds_barrier();
            float tot_a = 0.0f, tot_s = 0.0f;
#pragma unroll
            for (int w = 0; w < kWaves; ++w) { tot_a += sw_a[w]; tot_s += sw_s[w]; }
            const float rms_a = sqrtf(tot_a * inv_d + eps);
            const float inv_a = 1.0f / rms_a;
            const float inv_s = rsqrtf(tot_s * inv_d + eps);

            float sns2 = 0.0f;
            for (int j = tid; j < d; j += kThr) {
                const float af  = bf16_to_f32(ar[j]);
                const float sf  = bf16_to_f32(sr[j]);
                const float nav = af * inv_a * norm_a[off + j];
                const float nsv = sf * inv_s * norm_s[off + j];
                nar[j] = f32_to_bf16(nav);
                nsr[j] = f32_to_bf16(nsv);
                sns2 += nsv * nsv;
            }
            sns2 = r4d_wave_sum(sns2);
            if (lane == 0) sw_ns[wave] = sns2;
            lds_barrier();
            float tot_ns = 0.0f;
#pragma unroll
            for (int w = 0; w < kWaves; ++w) tot_ns += sw_ns[w];
            const float s_hat_scale = rms_match_ns ? rms_a * rsqrtf(tot_ns * inv_d + eps) : rms_a;

            for (int j = tid; j < d; j += kThr) {
                const float af    = bf16_to_f32(ar[j]);
                const float sf    = bf16_to_f32(sr[j]);
                const float nsv   = sf * inv_s * norm_s[off + j];
                const float s_hat = nsv * s_hat_scale;
                const float tgs   = tanh_gs[off + j];
                bmr[j] = f32_to_bf16(af + tgs * (s_hat - af));
            }
        }
        lds_barrier();
    }
    if (CH::on) r4d_chain_done();
}

/* ---- 2. loop_v3_grouped_rmsnorm (register-cached) -------------------------------------------- */

template <class CH>
__global__ __launch_bounds__(256) void loop_v3_grouped_rmsnorm_kernel(
    const uint16_t* __restrict__ x, long long x_ld,
    const float* __restrict__ norm_w,
    uint16_t* __restrict__ y, long long y_ld,
    long long M, int hc, int d, float eps) {
    if (CH::on) r4d_chain_wait();
    __shared__ float sw[kWaves];

    const int tid  = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int s    = (int)blockIdx.y;
    const int off  = s * d;
    const float inv_d = 1.0f / (float)d;
    const bool fast_reg = (d <= kRegCap * kThr);

    for (long long m = (long long)blockIdx.x; m < M; m += (long long)gridDim.x) {
        const uint16_t* xr = x + m * x_ld + off;
        uint16_t* yr       = y + m * y_ld + off;
        if (fast_reg) {
            float rxf[kRegCap];
            float sum2 = 0.0f;
            int cnt = 0;
            for (int j = tid; j < d; j += kThr, ++cnt) {
                const float xf = bf16_to_f32(xr[j]);
                rxf[cnt] = xf;
                sum2 += xf * xf;
            }
            sum2 = r4d_wave_sum(sum2);
            if (lane == 0) sw[wave] = sum2;
            lds_barrier();
            float tot = 0.0f;
#pragma unroll
            for (int w = 0; w < kWaves; ++w) tot += sw[w];
            const float inv = rsqrtf(tot * inv_d + eps);
            cnt = 0;
            for (int j = tid; j < d; j += kThr, ++cnt)
                yr[j] = f32_to_bf16(rxf[cnt] * inv * norm_w[off + j]);
        } else {
            float sum2 = 0.0f;
            for (int j = tid; j < d; j += kThr) {
                const float xf = bf16_to_f32(xr[j]);
                sum2 += xf * xf;
            }
            sum2 = r4d_wave_sum(sum2);
            if (lane == 0) sw[wave] = sum2;
            lds_barrier();
            float tot = 0.0f;
#pragma unroll
            for (int w = 0; w < kWaves; ++w) tot += sw[w];
            const float inv = rsqrtf(tot * inv_d + eps);
            for (int j = tid; j < d; j += kThr) {
                const float xf = bf16_to_f32(xr[j]);
                yr[j] = f32_to_bf16(xf * inv * norm_w[off + j]);
            }
        }
        lds_barrier();
    }
    if (CH::on) r4d_chain_done();
}

/* ---- 3. loop_v3_entry_a_sum: Y = bf16(X0 @ W0^T + X1 @ W1^T) (3 ops -> 1) -------------------- */

template <int MT, class CH>
__global__ __launch_bounds__(256) void loop_v3_entry_a_sum_kernel(
    const unsigned short* __restrict__ X0, int x0_ld,
    const unsigned short* __restrict__ W0,
    const unsigned short* __restrict__ X1, int x1_ld,
    const unsigned short* __restrict__ W1,
    uint16_t* __restrict__ Y, int y_ld,
    int M, int N, int K, int SK) {
    if (CH::on) r4d_chain_wait_vec();
    __shared__ float red[8 * 256];

    const int tid    = (int)threadIdx.x;
    const int ksplit = tid >> 5;
    const int lane   = tid & 31;
    const int n0     = (int)blockIdx.x * 16;
    const int mt0    = (int)blockIdx.y * MT;
    const int Ks     = K / SK;
    const int kstep  = Ks >> 4;
    const int kbase  = ksplit * Ks;

    v8f acc[MT];
#pragma unroll
    for (int i = 0; i < MT; ++i) acc[i] = (v8f)(0.0f);

    if (n0 < N) {
        const unsigned woff = rowGo((unsigned)K, n0, N - 1, lane) + (unsigned)kbase;
        unsigned a0off[MT], a1off[MT];
#pragma unroll
        for (int i = 0; i < MT; ++i) {
            a0off[i] = rowGo((unsigned)x0_ld, (mt0 + i) * 16, M - 1, lane) + (unsigned)kbase;
            a1off[i] = rowGo((unsigned)x1_ld, (mt0 + i) * 16, M - 1, lane) + (unsigned)kbase;
        }
        r4d_loop_gu2 pw0 = (r4d_loop_gu2)(const unsigned long long*)(W0 + woff);
        r4d_loop_gu2 pw1 = (r4d_loop_gu2)(const unsigned long long*)(W1 + woff);
        r4d_loop_gu2 pa0[MT], pa1[MT];
#pragma unroll
        for (int i = 0; i < MT; ++i) {
            pa0[i] = (r4d_loop_gu2)(const unsigned long long*)(X0 + a0off[i]);
            pa1[i] = (r4d_loop_gu2)(const unsigned long long*)(X1 + a1off[i]);
        }

        int s = 0;
        for (; s + 8 <= kstep; s += 8) {
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const v8bf b0 = loop_fragU(pw0, u);
                const v8bf b1 = loop_fragU(pw1, u);
#pragma unroll
                for (int i = 0; i < MT; ++i) {
                    acc[i] = mma(loop_fragU(pa0[i], u), b0, acc[i]);
                    acc[i] = mma(loop_fragU(pa1[i], u), b1, acc[i]);
                }
            }
            pw0 += 32; pw1 += 32;
#pragma unroll
            for (int i = 0; i < MT; ++i) { pa0[i] += 32; pa1[i] += 32; }
        }
        for (; s < kstep; ++s) {
            const v8bf b0 = loop_fragU(pw0, 0);
            const v8bf b1 = loop_fragU(pw1, 0);
            pw0 += 4; pw1 += 4;
#pragma unroll
            for (int i = 0; i < MT; ++i) {
                acc[i] = mma(loop_fragU(pa0[i], 0), b0, acc[i]);
                acc[i] = mma(loop_fragU(pa1[i], 0), b1, acc[i]);
                pa0[i] += 4; pa1[i] += 4;
            }
        }
    }

    const int slot     = ksplit * 256;
    const int nthreads = SK * kWave32;
#pragma unroll
    for (int i = 0; i < MT; ++i) {
        lds_barrier();
#pragma unroll
        for (int e = 0; e < 8; ++e) red[slot + e * kWave32 + lane] = acc[i][e];
        lds_barrier();
        for (int idx = tid; idx < 256; idx += nthreads) {
            float v = 0.0f;
            for (int sp = 0; sp < SK; ++sp) v += red[sp * 256 + idx];
            const int l = idx & 31;
            const int n = n0 + (l & 15);
            const int m = (mt0 + i) * 16 + 8 * (l >> 4) + (idx >> 5);
            if (n < N && m < M)
                Y[(size_t)m * y_ld + n] = f32_to_bf16(v);
        }
    }
    if (CH::on) r4d_chain_done();
}

/* ---- 4 & 5. Zero-LDS WMMA lora_b_add & mixer_apply ------------------------------------------- */

template <int MT, bool SCALE_IN, class CH>
__global__ __launch_bounds__(128) void loop_v3_wmma_b_apply_kernel(
    const unsigned short* __restrict__ mid, int mid_ld,
    const unsigned short* __restrict__ W,   int w_ld,
    const uint16_t* in_y,                   int in_ld,
    const float* __restrict__ scale_w,
    uint16_t* out_y,                        int out_ld,
    int M, int N, int K) {
    if (CH::on) {
        if constexpr (SCALE_IN) r4d_chain_wait();
        else                    r4d_chain_wait_vec();
    }
    const int tid  = (int)threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int nt   = (int)blockIdx.x * 4 + wave;
    const int n0   = nt * 16;
    const int mt0  = (int)blockIdx.y * MT;

    if (n0 < N) {
        v8f acc[MT];
#pragma unroll
        for (int i = 0; i < MT; ++i) acc[i] = (v8f)(0.0f);

        const unsigned woff = rowGo((unsigned)w_ld, n0, N - 1, lane);
        unsigned aoff[MT];
#pragma unroll
        for (int i = 0; i < MT; ++i)
            aoff[i] = rowGo((unsigned)mid_ld, (mt0 + i) * 16, M - 1, lane);

        r4d_loop_gu2 pw = (r4d_loop_gu2)(const unsigned long long*)(W + woff);
        r4d_loop_gu2 pa[MT];
#pragma unroll
        for (int i = 0; i < MT; ++i)
            pa[i] = (r4d_loop_gu2)(const unsigned long long*)(mid + aoff[i]);

        const int ksteps = K >> 4;
        for (int s = 0; s < ksteps; ++s) {
            const v8bf b = loop_fragU(pw, 0);
            pw += 4;
#pragma unroll
            for (int i = 0; i < MT; ++i) {
                acc[i] = mma(loop_fragU(pa[i], 0), b, acc[i]);
                pa[i] += 4;
            }
        }

        const int n = n0 + (lane & 15);
        if (n < N) {
            const float sc = SCALE_IN ? scale_w[n] : 1.0f;
#pragma unroll
            for (int i = 0; i < MT; ++i) {
                const int m_base = (mt0 + i) * 16 + 8 * (lane >> 4);
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int m = m_base + e;
                    if (m < M) {
                        const float cur = bf16_to_f32(in_y[(size_t)m * in_ld + n]);
                        const float dlt = bf16_to_f32(f32_to_bf16(acc[i][e]));
                        out_y[(size_t)m * out_ld + n] =
                            f32_to_bf16(SCALE_IN ? (cur * sc + dlt) : (cur + dlt));
                    }
                }
            }
        }
    }
    if (CH::on) r4d_chain_done();
}

/* ---- 6. Fused 2-way & 3-way sibling zero-LDS WMMA lora_b_add (eliminates 30 launches/step) --- */

template <int MT, int NB, class CH>
__global__ __launch_bounds__(128) void loop_v3_lora_b_multi_kernel(
    const unsigned short* __restrict__ m0, int m0_ld, const unsigned short* __restrict__ w0, int w0_ld,
    const uint16_t* in0, int in0_ld, uint16_t* out0, int out0_ld, int N0, int blk0,
    const unsigned short* __restrict__ m1, int m1_ld, const unsigned short* __restrict__ w1, int w1_ld,
    const uint16_t* in1, int in1_ld, uint16_t* out1, int out1_ld, int N1, int blk1,
    const unsigned short* __restrict__ m2, int m2_ld, const unsigned short* __restrict__ w2, int w2_ld,
    const uint16_t* in2, int in2_ld, uint16_t* out2, int out2_ld, int N2,
    int M, int K) {
    if (CH::on) r4d_chain_wait_vec();
    const int tid  = (int)threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int gblk = (int)blockIdx.x;
    const int mt0  = (int)blockIdx.y * MT;

    const unsigned short* mid = m0; int mid_ld = m0_ld;
    const unsigned short* W   = w0; int w_ld   = w0_ld;
    const uint16_t* in_y      = in0; int in_ld = in0_ld;
    uint16_t* out_y           = out0; int out_ld = out0_ld;
    int N = N0, lblk = gblk;
    if (gblk >= blk0) {
        if (NB == 2 || gblk < blk0 + blk1) {
            mid = m1; mid_ld = m1_ld; W = w1; w_ld = w1_ld;
            in_y = in1; in_ld = in1_ld; out_y = out1; out_ld = out1_ld;
            N = N1; lblk = gblk - blk0;
        } else {
            mid = m2; mid_ld = m2_ld; W = w2; w_ld = w2_ld;
            in_y = in2; in_ld = in2_ld; out_y = out2; out_ld = out2_ld;
            N = N2; lblk = gblk - blk0 - blk1;
        }
    }

    const int n0 = (lblk * 4 + wave) * 16;
    if (n0 < N) {
        v8f acc[MT];
#pragma unroll
        for (int i = 0; i < MT; ++i) acc[i] = (v8f)(0.0f);

        const unsigned woff = rowGo((unsigned)w_ld, n0, N - 1, lane);
        unsigned aoff[MT];
#pragma unroll
        for (int i = 0; i < MT; ++i)
            aoff[i] = rowGo((unsigned)mid_ld, (mt0 + i) * 16, M - 1, lane);

        r4d_loop_gu2 pw = (r4d_loop_gu2)(const unsigned long long*)(W + woff);
        r4d_loop_gu2 pa[MT];
#pragma unroll
        for (int i = 0; i < MT; ++i)
            pa[i] = (r4d_loop_gu2)(const unsigned long long*)(mid + aoff[i]);

        const int ksteps = K >> 4;
        for (int s = 0; s < ksteps; ++s) {
            const v8bf b = loop_fragU(pw, 0);
            pw += 4;
#pragma unroll
            for (int i = 0; i < MT; ++i) {
                acc[i] = mma(loop_fragU(pa[i], 0), b, acc[i]);
                pa[i] += 4;
            }
        }

        const int n = n0 + (lane & 15);
        if (n < N) {
#pragma unroll
            for (int i = 0; i < MT; ++i) {
                const int m_base = (mt0 + i) * 16 + 8 * (lane >> 4);
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int m = m_base + e;
                    if (m < M) {
                        const float cur = bf16_to_f32(in_y[(size_t)m * in_ld + n]);
                        const float dlt = bf16_to_f32(f32_to_bf16(acc[i][e]));
                        out_y[(size_t)m * out_ld + n] = f32_to_bf16(cur + dlt);
                    }
                }
            }
        }
    }
    if (CH::on) r4d_chain_done();
}

/* ---- 7. Fused 2-way & 3-way sibling lora_a split-K WMMA [r4d_chain_wait_vec] ----------------- */

template <int MT, int NB, class CH>
__global__ __launch_bounds__(256) void loop_v3_lora_a_multi_kernel(
    const unsigned short* __restrict__ X, int x_ld,
    const unsigned short* __restrict__ W0, uint16_t* __restrict__ Y0, int n0_tot, int y0_ld,
    const unsigned short* __restrict__ W1, uint16_t* __restrict__ Y1, int n1_tot, int y1_ld,
    const unsigned short* __restrict__ W2, uint16_t* __restrict__ Y2, int n2_tot, int y2_ld,
    int M, int K, int SK) {
    if (CH::on) r4d_chain_wait_vec();
    __shared__ float red[8 * 256];

    const int tid    = (int)threadIdx.x;
    const int ksplit = tid >> 5;
    const int lane   = tid & 31;
    const int t0     = (n0_tot + 15) >> 4;
    const int t1     = (n1_tot + 15) >> 4;
    const int gnt    = (int)blockIdx.x;

    const unsigned short* W = W0;
    uint16_t* Y             = Y0;
    int N_cur = n0_tot, y_ld = y0_ld, lnt = gnt;
    if (gnt >= t0) {
        if (NB == 2 || gnt < t0 + t1) {
            W = W1; Y = Y1; N_cur = n1_tot; y_ld = y1_ld; lnt = gnt - t0;
        } else {
            W = W2; Y = Y2; N_cur = n2_tot; y_ld = y2_ld; lnt = gnt - t0 - t1;
        }
    }

    const int n0    = lnt * 16;
    const int mt0   = (int)blockIdx.y * MT;
    const int Ks    = K / SK;
    const int kstep = Ks >> 4;
    const int kbase = ksplit * Ks;

    v8f acc[MT];
#pragma unroll
    for (int i = 0; i < MT; ++i) acc[i] = (v8f)(0.0f);

    const unsigned woff = rowGo((unsigned)K, n0, N_cur - 1, lane) + (unsigned)kbase;
    unsigned aoff[MT];
#pragma unroll
    for (int i = 0; i < MT; ++i)
        aoff[i] = rowGo((unsigned)x_ld, (mt0 + i) * 16, M - 1, lane) + (unsigned)kbase;

    if (n0 < N_cur) {
        r4d_loop_gu2 pw = (r4d_loop_gu2)(const unsigned long long*)(W + woff);
        r4d_loop_gu2 pa[MT];
#pragma unroll
        for (int i = 0; i < MT; ++i)
            pa[i] = (r4d_loop_gu2)(const unsigned long long*)(X + aoff[i]);

        int s = 0;
        for (; s + 8 <= kstep; s += 8) {
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const v8bf b = loop_fragU(pw, u);
#pragma unroll
                for (int i = 0; i < MT; ++i) acc[i] = mma(loop_fragU(pa[i], u), b, acc[i]);
            }
            pw += 32;
#pragma unroll
            for (int i = 0; i < MT; ++i) pa[i] += 32;
        }
        for (; s < kstep; ++s) {
            const v8bf b = loop_fragU(pw, 0);
            pw += 4;
#pragma unroll
            for (int i = 0; i < MT; ++i) {
                acc[i] = mma(loop_fragU(pa[i], 0), b, acc[i]);
                pa[i] += 4;
            }
        }
    }

    const int slot     = ksplit * 256;
    const int nthreads = SK * kWave32;
#pragma unroll
    for (int i = 0; i < MT; ++i) {
        lds_barrier();
#pragma unroll
        for (int e = 0; e < 8; ++e) red[slot + e * kWave32 + lane] = acc[i][e];
        lds_barrier();
        for (int idx = tid; idx < 256; idx += nthreads) {
            float v = 0.0f;
            for (int sp = 0; sp < SK; ++sp) v += red[sp * 256 + idx];
            const int l = idx & 31;
            const int n = n0 + (l & 15);
            const int m = (mt0 + i) * 16 + 8 * (l >> 4) + (idx >> 5);
            if (n < N_cur && m < M)
                Y[(size_t)m * y_ld + n] = f32_to_bf16(v);
        }
    }
    if (CH::on) r4d_chain_done();
}

/* ---- 8. Single-launch fused rank-16 lora_ab_add for M <= 16 (-48 launches/step) -------------- */
/* Stage 1: 4 waves split K (K % 64 == 0) to compute s_mid[16, 16] = bf16(X @ Wa^T) in LDS.
 * Stage 2: same 4 waves compute 64 output columns out_y = bf16(in_y + bf16(s_mid @ Wb^T)). */

template <class CH>
__global__ __launch_bounds__(128) void loop_v3_lora_ab_add_kernel(
    const unsigned short* __restrict__ X,   int x_ld,
    const unsigned short* __restrict__ W_a,
    const unsigned short* __restrict__ W_b, int wb_ld,
    const uint16_t* in_y,                   int in_ld,
    uint16_t* out_y,                        int out_ld,
    int M, int N, int K) {
    if (CH::on) r4d_chain_wait_vec();
    __shared__ float red[4 * 256];
    alignas(16) __shared__ unsigned short s_mid[16 * 16];

    const int tid  = (int)threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;

    /* Stage 1: mid[M, 16] = bf16(X[M, K] @ W_a[16, K]^T) via SK = 4 waves */
    const int Ks    = K >> 2;
    const int kstep = Ks >> 4;
    const int kbase = wave * Ks;

    const unsigned woff_a = rowGo((unsigned)K, 0, 15, lane) + (unsigned)kbase;
    const unsigned aoff   = rowGo((unsigned)x_ld, 0, M - 1, lane) + (unsigned)kbase;
    r4d_loop_gu2 pwa = (r4d_loop_gu2)(const unsigned long long*)(W_a + woff_a);
    r4d_loop_gu2 px  = (r4d_loop_gu2)(const unsigned long long*)(X + aoff);

    v8f acc_a = (v8f)(0.0f);
    int s = 0;
    for (; s + 8 <= kstep; s += 8) {
#pragma unroll
        for (int u = 0; u < 8; ++u)
            acc_a = mma(loop_fragU(px, u), loop_fragU(pwa, u), acc_a);
        px += 32;
        pwa += 32;
    }
    for (; s < kstep; ++s) {
        acc_a = mma(loop_fragU(px, 0), loop_fragU(pwa, 0), acc_a);
        px += 4;
        pwa += 4;
    }

    const int slot = wave * 256;
#pragma unroll
    for (int e = 0; e < 8; ++e) red[slot + e * kWave32 + lane] = acc_a[e];
    lds_barrier();

    for (int idx = tid; idx < 256; idx += 128) {
        const float v = red[idx] + red[256 + idx] + red[512 + idx] + red[768 + idx];
        const int l = idx & 31;
        const int r = l & 15;
        const int m = 8 * (l >> 4) + (idx >> 5);
        s_mid[m * 16 + r] = f32_to_bf16(v);
    }
    lds_barrier();

    /* Stage 2: out_y[M, n0..n0+15] = bf16(in_y + bf16(s_mid @ W_b^T)) */
    const int n0 = ((int)blockIdx.x * 4 + wave) * 16;
    if (n0 < N) {
        const v8bf a = frag(s_mid, 16, 0, 0, lane);
        const unsigned woff_b = rowGo((unsigned)wb_ld, n0, N - 1, lane);
        r4d_loop_gu2 pwb = (r4d_loop_gu2)(const unsigned long long*)(W_b + woff_b);
        const v8f acc_b = mma(a, loop_fragU(pwb, 0), (v8f)(0.0f));

        const int n = n0 + (lane & 15);
        if (n < N) {
            const int m_base = 8 * (lane >> 4);
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int m = m_base + e;
                if (m < M) {
                    const float cur = bf16_to_f32(in_y[(size_t)m * in_ld + n]);
                    const float dlt = bf16_to_f32(f32_to_bf16(acc_b[e]));
                    out_y[(size_t)m * out_ld + n] = f32_to_bf16(cur + dlt);
                }
            }
        }
    }
    if (CH::on) r4d_chain_done();
}

/* ---- Launchers ------------------------------------------------------------------------------- */

static inline bool loop_v3_aligned8(const void* p) {
    return (((uintptr_t)p) & 7u) == 0;
}

static inline bool loop_v3_vec_f32_ok(const RadTensor* t, long long n) {
    if (!t || !t->data || t->dtype != RAD_F32 || t->rank < 1) return false;
    long long expect = 1;
    for (int i = (int)t->rank - 1; i >= 0; --i) {
        const long long d = t->shape[i];
        if (d <= 0 || t->stride[i] != expect) return false;
        if (d > (1LL << 60) / expect) return false;
        expect *= d;
    }
    return expect >= n;
}

static int launch_wmma_b_apply(
    const RadTensor* mid, const RadTensor* w, const RadTensor* in_y,
    const RadTensor* scale_w, const RadTensor* out_y,
    long long N, long long K, bool scale_in, bool chain, RadStream stream) {
    if (!mid || !w || !in_y || !out_y) return R4D_NO(RAD_E_INVAL);
    if (!mid->data || !w->data || !in_y->data || !out_y->data) return R4D_NO(RAD_E_INVAL);
    if (scale_in && (!scale_w || !scale_w->data || scale_w->dtype != RAD_F32))
        return R4D_NO(RAD_E_DTYPE);
    if (mid->dtype != RAD_BF16 || w->dtype != RAD_BF16 ||
        in_y->dtype != RAD_BF16 || out_y->dtype != RAD_BF16)
        return R4D_NO(RAD_E_DTYPE);
    if (N <= 0 || K <= 0 || (K & 15) != 0) return R4D_NO(RAD_E_SHAPE);
    if (scale_in && !loop_v3_vec_f32_ok(scale_w, N)) return R4D_NO(RAD_E_SHAPE);
    if (!loop_v3_aligned8(mid->data) || !loop_v3_aligned8(w->data)) return R4D_NO(RAD_E_ALIGN);

    long long Mm = 0, Min = 0, Mout = 0, Mw = 0;
    const long long mid_ld = r4d_rows_pitch(mid, K, &Mm);
    const long long w_ld   = r4d_rows_pitch(w, K, &Mw);
    const long long in_ld  = r4d_rows_pitch(in_y, N, &Min);
    const long long out_ld = r4d_rows_pitch(out_y, N, &Mout);
    if (mid_ld < 0 || w_ld < 0 || in_ld < 0 || out_ld < 0) return R4D_NO(RAD_E_STRIDE);
    if ((mid_ld & 3) != 0 || (w_ld & 3) != 0) return R4D_NO(RAD_E_STRIDE);
    if (Mm <= 0 || Mw < N || Min < Mm || Mout < Mm) return R4D_NO(RAD_E_SHAPE);

    const int M       = (int)Mm;
    chain = chain && r4d_chain_rows_ok(Mm);
    const int mtiles  = (M + 15) >> 4;
    const int ntiles  = ((int)N + 15) >> 4;
    const int nblks   = (ntiles + 3) >> 2;
    const int MT      = (M <= 16) ? 1 : ((M <= 128 && nblks <= 32) ? 1 : (M <= 32 ? 2 : 4));
    const dim3 grid((unsigned)nblks, (unsigned)((mtiles + MT - 1) / MT));
    const dim3 block(128);
    const float* swp  = scale_in ? (const float*)scale_w->data : nullptr;

    int rc = RAD_E_INVAL;
#define EMIT_B(MT_V, SC_V)                                                                        \
    rc = R4D_EMIT(stream,                                                                         \
                  (chain ? loop_v3_wmma_b_apply_kernel<MT_V, SC_V, r4dchain>                      \
                         : loop_v3_wmma_b_apply_kernel<MT_V, SC_V, R4dUnchained>),                \
                  grid, block, 0,                                                                 \
                  (const unsigned short*)mid->data, (int)mid_ld,                                  \
                  (const unsigned short*)w->data, (int)w_ld,                                      \
                  (const uint16_t*)in_y->data, (int)in_ld,                                        \
                  swp,                                                                            \
                  (uint16_t*)out_y->data, (int)out_ld,                                            \
                  M, (int)N, (int)K)

    if (scale_in) {
        if (MT == 1)      { EMIT_B(1, true); }
        else if (MT == 2) { EMIT_B(2, true); }
        else              { EMIT_B(4, true); }
    } else {
        if (MT == 1)      { EMIT_B(1, false); }
        else if (MT == 2) { EMIT_B(2, false); }
        else              { EMIT_B(4, false); }
    }
#undef EMIT_B
    if (rc != RAD_OK) return rc;
    return hipGetLastError() == hipSuccess ? RAD_OK : R4D_NO(RAD_E_DEVICE);
}

static int launch_lora_b_multi(
    const RadTensor* m0, const RadTensor* w0, const RadTensor* in0, const RadTensor* out0, long long N0,
    const RadTensor* m1, const RadTensor* w1, const RadTensor* in1, const RadTensor* out1, long long N1,
    const RadTensor* m2, const RadTensor* w2, const RadTensor* in2, const RadTensor* out2, long long N2,
    long long K, int nb, bool chain, RadStream stream) {
    if (!m0 || !w0 || !in0 || !out0 || !m1 || !w1 || !in1 || !out1) return R4D_NO(RAD_E_INVAL);
    if (!m0->data || !w0->data || !in0->data || !out0->data ||
        !m1->data || !w1->data || !in1->data || !out1->data) return R4D_NO(RAD_E_INVAL);
    if (nb == 3 && (!m2 || !w2 || !in2 || !out2 || !m2->data || !w2->data || !in2->data || !out2->data))
        return R4D_NO(RAD_E_INVAL);
    if (m0->dtype != RAD_BF16 || w0->dtype != RAD_BF16 || in0->dtype != RAD_BF16 || out0->dtype != RAD_BF16 ||
        m1->dtype != RAD_BF16 || w1->dtype != RAD_BF16 || in1->dtype != RAD_BF16 || out1->dtype != RAD_BF16)
        return R4D_NO(RAD_E_DTYPE);
    if (nb == 3 && (m2->dtype != RAD_BF16 || w2->dtype != RAD_BF16 || in2->dtype != RAD_BF16 || out2->dtype != RAD_BF16))
        return R4D_NO(RAD_E_DTYPE);
    if (K <= 0 || (K & 15) != 0 || N0 <= 0 || N1 <= 0 || (nb == 3 && N2 <= 0))
        return R4D_NO(RAD_E_SHAPE);

    long long Mm0 = 0, Mw0 = 0, Mi0 = 0, Mo0 = 0;
    long long Mm1 = 0, Mw1 = 0, Mi1 = 0, Mo1 = 0;
    long long Mm2 = 0, Mw2 = 0, Mi2 = 0, Mo2 = 0;
    const long long m0_ld  = r4d_rows_pitch(m0, K, &Mm0);
    const long long w0_ld  = r4d_rows_pitch(w0, K, &Mw0);
    const long long i0_ld  = r4d_rows_pitch(in0, N0, &Mi0);
    const long long o0_ld  = r4d_rows_pitch(out0, N0, &Mo0);
    const long long m1_ld  = r4d_rows_pitch(m1, K, &Mm1);
    const long long w1_ld  = r4d_rows_pitch(w1, K, &Mw1);
    const long long i1_ld  = r4d_rows_pitch(in1, N1, &Mi1);
    const long long o1_ld  = r4d_rows_pitch(out1, N1, &Mo1);
    const long long m2_ld  = (nb == 3) ? r4d_rows_pitch(m2, K, &Mm2) : 0;
    const long long w2_ld  = (nb == 3) ? r4d_rows_pitch(w2, K, &Mw2) : 0;
    const long long i2_ld  = (nb == 3) ? r4d_rows_pitch(in2, N2, &Mi2) : 0;
    const long long o2_ld  = (nb == 3) ? r4d_rows_pitch(out2, N2, &Mo2) : 0;
    if (m0_ld < 0 || w0_ld < 0 || i0_ld < 0 || o0_ld < 0 ||
        m1_ld < 0 || w1_ld < 0 || i1_ld < 0 || o1_ld < 0 ||
        (nb == 3 && (m2_ld < 0 || w2_ld < 0 || i2_ld < 0 || o2_ld < 0)))
        return R4D_NO(RAD_E_STRIDE);
    if ((m0_ld & 3) != 0 || (w0_ld & 3) != 0 || (m1_ld & 3) != 0 || (w1_ld & 3) != 0 ||
        (nb == 3 && ((m2_ld & 3) != 0 || (w2_ld & 3) != 0)))
        return R4D_NO(RAD_E_STRIDE);
    if (!loop_v3_aligned8(m0->data) || !loop_v3_aligned8(w0->data) ||
        !loop_v3_aligned8(m1->data) || !loop_v3_aligned8(w1->data) ||
        (nb == 3 && (!loop_v3_aligned8(m2->data) || !loop_v3_aligned8(w2->data))))
        return R4D_NO(RAD_E_ALIGN);
    if (Mm0 <= 0 || Mw0 < N0 || Mi0 < Mm0 || Mo0 < Mm0 ||
        Mm1 < Mm0 || Mw1 < N1 || Mi1 < Mm0 || Mo1 < Mm0 ||
        (nb == 3 && (Mm2 < Mm0 || Mw2 < N2 || Mi2 < Mm0 || Mo2 < Mm0)))
        return R4D_NO(RAD_E_SHAPE);

    const int M = (int)Mm0;
    chain = chain && r4d_chain_rows_ok(Mm0);
    const int blk0 = (((int)N0 + 15) >> 4); const int b0 = (blk0 + 3) >> 2;
    const int blk1 = (((int)N1 + 15) >> 4); const int b1 = (blk1 + 3) >> 2;
    const int blk2 = (nb == 3) ? (((int)N2 + 15) >> 4) : 0; const int b2 = (nb == 3) ? ((blk2 + 3) >> 2) : 0;
    const int btot = b0 + b1 + b2;
    const int mtiles = (M + 15) >> 4;
    const int MT     = (M <= 16) ? 1 : ((M <= 128 && btot <= 32) ? 1 : (M <= 32 ? 2 : 4));
    const dim3 grid((unsigned)btot, (unsigned)((mtiles + MT - 1) / MT));
    const dim3 block(128);

    const unsigned short* m2p = (nb == 3) ? (const unsigned short*)m2->data : nullptr;
    const unsigned short* w2p = (nb == 3) ? (const unsigned short*)w2->data : nullptr;
    const uint16_t* i2p       = (nb == 3) ? (const uint16_t*)in2->data : nullptr;
    uint16_t* o2p             = (nb == 3) ? (uint16_t*)out2->data : nullptr;

    int rc = RAD_E_INVAL;
#define EMIT_BM(MT_V, NB_V)                                                                       \
    rc = R4D_EMIT(stream,                                                                         \
                  (chain ? loop_v3_lora_b_multi_kernel<MT_V, NB_V, r4dchain>                      \
                         : loop_v3_lora_b_multi_kernel<MT_V, NB_V, R4dUnchained>),                \
                  grid, block, 0,                                                                 \
                  (const unsigned short*)m0->data, (int)m0_ld, (const unsigned short*)w0->data, (int)w0_ld, \
                  (const uint16_t*)in0->data, (int)i0_ld, (uint16_t*)out0->data, (int)o0_ld, (int)N0, b0,   \
                  (const unsigned short*)m1->data, (int)m1_ld, (const unsigned short*)w1->data, (int)w1_ld, \
                  (const uint16_t*)in1->data, (int)i1_ld, (uint16_t*)out1->data, (int)o1_ld, (int)N1, b1,   \
                  m2p, (int)m2_ld, w2p, (int)w2_ld, i2p, (int)i2_ld, o2p, (int)o2_ld, (int)N2,    \
                  M, (int)K)

    if (nb == 2) {
        if (MT == 1)      { EMIT_BM(1, 2); }
        else if (MT == 2) { EMIT_BM(2, 2); }
        else              { EMIT_BM(4, 2); }
    } else {
        if (MT == 1)      { EMIT_BM(1, 3); }
        else if (MT == 2) { EMIT_BM(2, 3); }
        else              { EMIT_BM(4, 3); }
    }
#undef EMIT_BM
    if (rc != RAD_OK) return rc;
    return hipGetLastError() == hipSuccess ? RAD_OK : R4D_NO(RAD_E_DEVICE);
}

static int launch_lora_a_multi(
    const RadTensor* x,
    const RadTensor* w0, const RadTensor* y0, long long N0,
    const RadTensor* w1, const RadTensor* y1, long long N1,
    const RadTensor* w2, const RadTensor* y2, long long N2,
    long long K, int nb, bool chain, RadStream stream) {
    if (!x || !w0 || !y0 || !w1 || !y1) return R4D_NO(RAD_E_INVAL);
    if (!x->data || !w0->data || !y0->data || !w1->data || !y1->data) return R4D_NO(RAD_E_INVAL);
    if (nb == 3 && (!w2 || !y2 || !w2->data || !y2->data)) return R4D_NO(RAD_E_INVAL);
    if (x->dtype != RAD_BF16 || w0->dtype != RAD_BF16 || y0->dtype != RAD_BF16 ||
        w1->dtype != RAD_BF16 || y1->dtype != RAD_BF16)
        return R4D_NO(RAD_E_DTYPE);
    if (nb == 3 && (w2->dtype != RAD_BF16 || y2->dtype != RAD_BF16))
        return R4D_NO(RAD_E_DTYPE);
    if (K <= 0 || (K & 15) != 0 || N0 <= 0 || N1 <= 0 || (nb == 3 && N2 <= 0))
        return R4D_NO(RAD_E_SHAPE);

    long long Mx = 0, My0 = 0, My1 = 0, My2 = 0, Mw0 = 0, Mw1 = 0, Mw2 = 0;
    const long long x_ld  = r4d_rows_pitch(x, K, &Mx);
    const long long w0_ld = r4d_rows_pitch(w0, K, &Mw0);
    const long long w1_ld = r4d_rows_pitch(w1, K, &Mw1);
    const long long w2_ld = (nb == 3) ? r4d_rows_pitch(w2, K, &Mw2) : K;
    const long long y0_ld = r4d_rows_pitch(y0, N0, &My0);
    const long long y1_ld = r4d_rows_pitch(y1, N1, &My1);
    const long long y2_ld = (nb == 3) ? r4d_rows_pitch(y2, N2, &My2) : 0;
    if (x_ld < 0 || w0_ld != K || w1_ld != K || (nb == 3 && w2_ld != K) ||
        y0_ld < 0 || y1_ld < 0 || (nb == 3 && y2_ld < 0))
        return R4D_NO(RAD_E_STRIDE);
    if ((x_ld & 3) != 0) return R4D_NO(RAD_E_STRIDE);
    if (!loop_v3_aligned8(x->data) || !loop_v3_aligned8(w0->data) || !loop_v3_aligned8(w1->data) ||
        (nb == 3 && !loop_v3_aligned8(w2->data)))
        return R4D_NO(RAD_E_ALIGN);
    if (Mx <= 0 || Mw0 < N0 || Mw1 < N1 || (nb == 3 && Mw2 < N2) ||
        My0 < Mx || My1 < Mx || (nb == 3 && My2 < Mx))
        return R4D_NO(RAD_E_SHAPE);

    chain = chain && r4d_chain_rows_ok(Mx);
    const int SK = (K % 128 == 0) ? 8 : ((K % 64 == 0) ? 4 : ((K % 32 == 0) ? 2 : 1));
    const int M  = (int)Mx;
    /* Keep MT=1 up to M=128 so C=8/C=16 decode (M=40..80) fans out across 15-20 CUs instead of 3-6! */
    const int MT = (M <= 128) ? 1 : ((M <= 256) ? 2 : 4);
    const int mtiles = (M + 15) >> 4;
    const int ntiles = (((int)N0 + 15) >> 4) + (((int)N1 + 15) >> 4) +
                       (nb == 3 ? (((int)N2 + 15) >> 4) : 0);
    const dim3 grid((unsigned)ntiles, (unsigned)((mtiles + MT - 1) / MT));
    const dim3 block((unsigned)(SK * kWave32));

    const unsigned short* w2p = (nb == 3) ? (const unsigned short*)w2->data : nullptr;
    uint16_t* y2p             = (nb == 3) ? (uint16_t*)y2->data : nullptr;

    int rc = RAD_E_INVAL;
#define EMIT_A(MT_V, NB_V)                                                                        \
    rc = R4D_EMIT(stream,                                                                         \
                  (chain ? loop_v3_lora_a_multi_kernel<MT_V, NB_V, r4dchain>                      \
                         : loop_v3_lora_a_multi_kernel<MT_V, NB_V, R4dUnchained>),                \
                  grid, block, 0,                                                                 \
                  (const unsigned short*)x->data, (int)x_ld,                                      \
                  (const unsigned short*)w0->data, (uint16_t*)y0->data, (int)N0, (int)y0_ld,      \
                  (const unsigned short*)w1->data, (uint16_t*)y1->data, (int)N1, (int)y1_ld,      \
                  w2p, y2p, (int)N2, (int)y2_ld,                                                  \
                  M, (int)K, SK)

    if (nb == 2) {
        if (MT == 1)      { EMIT_A(1, 2); }
        else if (MT == 2) { EMIT_A(2, 2); }
        else              { EMIT_A(4, 2); }
    } else {
        if (MT == 1)      { EMIT_A(1, 3); }
        else if (MT == 2) { EMIT_A(2, 3); }
        else              { EMIT_A(4, 3); }
    }
#undef EMIT_A
    if (rc != RAD_OK) return rc;
    return hipGetLastError() == hipSuccess ? RAD_OK : R4D_NO(RAD_E_DEVICE);
}

} /* namespace */

extern "C" int r4d_rad_loop_v3_entry_prep(const RadArgs* a, RadStream stream) {
    const RadTensor* anc = r4d_opt(a, 0);
    const RadTensor* sp  = r4d_opt(a, 1);
    const RadTensor* na  = r4d_opt(a, 2);
    const RadTensor* ns  = r4d_opt(a, 3);
    const RadTensor* tgs = r4d_opt(a, 4);
    const RadTensor* ona = r4d_opt(a, 5);
    const RadTensor* ons = r4d_opt(a, 6);
    const RadTensor* obm = r4d_opt(a, 7);
    if (!anc || !sp || !na || !ns || !tgs || !ona || !ons || !obm) return R4D_NO(RAD_E_INVAL);
    if (!anc->data || !sp->data || !na->data || !ns->data || !tgs->data ||
        !ona->data || !ons->data || !obm->data) return R4D_NO(RAD_E_INVAL);
    if (anc->dtype != RAD_BF16 || sp->dtype != RAD_BF16 ||
        ona->dtype != RAD_BF16 || ons->dtype != RAD_BF16 || obm->dtype != RAD_BF16 ||
        na->dtype != RAD_F32 || ns->dtype != RAD_F32 || tgs->dtype != RAD_F32)
        return R4D_NO(RAD_E_DTYPE);

    const long long hc = r4d_geti_or(a, "hc", 0);
    const long long d  = r4d_geti_or(a, "d", 0);
    const float eps    = (float)r4d_getf(a, "eps", 1e-6);
    if (hc <= 0 || d <= 0) return R4D_NO(RAD_E_SHAPE);
    const long long n = hc * d;
    if (!loop_v3_vec_f32_ok(na, n) || !loop_v3_vec_f32_ok(ns, n) || !loop_v3_vec_f32_ok(tgs, n))
        return R4D_NO(RAD_E_SHAPE);

    long long Ma = 0, Ms = 0, Mna = 0, Mns = 0, Mbm = 0;
    const long long a_ld  = r4d_rows_pitch(anc, n, &Ma);
    const long long s_ld  = r4d_rows_pitch(sp,  n, &Ms);
    const long long na_ld = r4d_rows_pitch(ona, n, &Mna);
    const long long ns_ld = r4d_rows_pitch(ons, n, &Mns);
    const long long bm_ld = r4d_rows_pitch(obm, n, &Mbm);
    if (a_ld < 0 || s_ld < 0 || na_ld < 0 || ns_ld < 0 || bm_ld < 0) return R4D_NO(RAD_E_STRIDE);
    if (Ma <= 0 || Ms < Ma || Mna < Ma || Mns < Ma || Mbm < Ma) return R4D_NO(RAD_E_SHAPE);

    const bool chain = r4d_geti_or(a, "chain", 0) != 0 && r4d_chain_rows_ok(Ma);
    const unsigned gx = (unsigned)(Ma < 65535LL ? Ma : 65535LL);
    const int rc = R4D_EMIT(stream,
                            (chain ? loop_v3_entry_prep_kernel<r4dchain>
                                   : loop_v3_entry_prep_kernel<R4dUnchained>),
                            dim3(gx, (unsigned)hc), dim3(kThr), 0,
                            (const uint16_t*)anc->data, a_ld,
                            (const uint16_t*)sp->data, s_ld,
                            (const float*)na->data,
                            (const float*)ns->data,
                            (const float*)tgs->data,
                            (uint16_t*)ona->data, na_ld,
                            (uint16_t*)ons->data, ns_ld,
                            (uint16_t*)obm->data, bm_ld,
                            Ma, (int)hc, (int)d, eps, r4d_geti_or(a, "rms_match_ns", 0) != 0);
    if (rc != RAD_OK) return rc;
    return hipGetLastError() == hipSuccess ? RAD_OK : R4D_NO(RAD_E_DEVICE);
}

extern "C" int r4d_rad_loop_v3_grouped_rmsnorm(const RadArgs* a, RadStream stream) {
    const RadTensor* x = r4d_opt(a, 0);
    const RadTensor* w = r4d_opt(a, 1);
    const RadTensor* y = r4d_opt(a, 2);
    if (!x || !w || !y || !x->data || !w->data || !y->data) return R4D_NO(RAD_E_INVAL);
    if (x->dtype != RAD_BF16 || y->dtype != RAD_BF16 || w->dtype != RAD_F32)
        return R4D_NO(RAD_E_DTYPE);

    const long long hc = r4d_geti_or(a, "hc", 0);
    const long long d  = r4d_geti_or(a, "d", 0);
    const float eps    = (float)r4d_getf(a, "eps", 1e-6);
    if (hc <= 0 || d <= 0) return R4D_NO(RAD_E_SHAPE);
    const long long n = hc * d;
    if (!loop_v3_vec_f32_ok(w, n)) return R4D_NO(RAD_E_SHAPE);

    long long Mx = 0, My = 0;
    const long long x_ld = r4d_rows_pitch(x, n, &Mx);
    const long long y_ld = r4d_rows_pitch(y, n, &My);
    if (x_ld < 0 || y_ld < 0) return R4D_NO(RAD_E_STRIDE);
    if (Mx <= 0 || My < Mx) return R4D_NO(RAD_E_SHAPE);

    const bool chain = r4d_geti_or(a, "chain", 0) != 0 && r4d_chain_rows_ok(Mx);
    const unsigned gx = (unsigned)(Mx < 65535LL ? Mx : 65535LL);
    const int rc = R4D_EMIT(stream,
                            (chain ? loop_v3_grouped_rmsnorm_kernel<r4dchain>
                                   : loop_v3_grouped_rmsnorm_kernel<R4dUnchained>),
                            dim3(gx, (unsigned)hc), dim3(kThr), 0,
                            (const uint16_t*)x->data, x_ld,
                            (const float*)w->data,
                            (uint16_t*)y->data, y_ld,
                            Mx, (int)hc, (int)d, eps);
    if (rc != RAD_OK) return rc;
    return hipGetLastError() == hipSuccess ? RAD_OK : R4D_NO(RAD_E_DEVICE);
}

extern "C" int r4d_rad_loop_v3_entry_a_sum(const RadArgs* a, RadStream stream) {
    const RadTensor* x0 = r4d_opt(a, 0);
    const RadTensor* w0 = r4d_opt(a, 1);
    const RadTensor* x1 = r4d_opt(a, 2);
    const RadTensor* w1 = r4d_opt(a, 3);
    const RadTensor* y  = r4d_opt(a, 4);
    const long long N   = r4d_geti_or(a, "N", 0);
    const long long K   = r4d_geti_or(a, "K", 0);
    if (!x0 || !w0 || !x1 || !w1 || !y || !x0->data || !w0->data || !x1->data || !w1->data || !y->data)
        return R4D_NO(RAD_E_INVAL);
    if (x0->dtype != RAD_BF16 || w0->dtype != RAD_BF16 || x1->dtype != RAD_BF16 ||
        w1->dtype != RAD_BF16 || y->dtype != RAD_BF16)
        return R4D_NO(RAD_E_DTYPE);
    if (N <= 0 || K <= 0 || (K & 15) != 0) return R4D_NO(RAD_E_SHAPE);

    long long Mx0 = 0, Mx1 = 0, Mw0 = 0, Mw1 = 0, My = 0;
    const long long x0_ld = r4d_rows_pitch(x0, K, &Mx0);
    const long long x1_ld = r4d_rows_pitch(x1, K, &Mx1);
    const long long w0_ld = r4d_rows_pitch(w0, K, &Mw0);
    const long long w1_ld = r4d_rows_pitch(w1, K, &Mw1);
    const long long y_ld  = r4d_rows_pitch(y, N, &My);
    if (x0_ld < 0 || x1_ld < 0 || w0_ld != K || w1_ld != K || y_ld < 0) return R4D_NO(RAD_E_STRIDE);
    if ((x0_ld & 3) != 0 || (x1_ld & 3) != 0) return R4D_NO(RAD_E_STRIDE);
    if (!loop_v3_aligned8(x0->data) || !loop_v3_aligned8(w0->data) ||
        !loop_v3_aligned8(x1->data) || !loop_v3_aligned8(w1->data))
        return R4D_NO(RAD_E_ALIGN);
    if (Mx0 <= 0 || Mx1 < Mx0 || Mw0 < N || Mw1 < N || My < Mx0) return R4D_NO(RAD_E_SHAPE);

    const bool chain = r4d_geti_or(a, "chain", 0) != 0 && r4d_chain_rows_ok(Mx0);
    const int SK = (K % 128 == 0) ? 8 : ((K % 64 == 0) ? 4 : ((K % 32 == 0) ? 2 : 1));
    const int M  = (int)Mx0;
    const int MT = (M <= 128) ? 1 : ((M <= 256) ? 2 : 4);
    const int mtiles = (M + 15) >> 4;
    const int ntiles = ((int)N + 15) >> 4;
    const dim3 grid((unsigned)ntiles, (unsigned)((mtiles + MT - 1) / MT));
    const dim3 block((unsigned)(SK * kWave32));

    int rc = RAD_E_INVAL;
#define EMIT_ES(MT_V)                                                                             \
    rc = R4D_EMIT(stream,                                                                         \
                  (chain ? loop_v3_entry_a_sum_kernel<MT_V, r4dchain>                             \
                         : loop_v3_entry_a_sum_kernel<MT_V, R4dUnchained>),                       \
                  grid, block, 0,                                                                 \
                  (const unsigned short*)x0->data, (int)x0_ld, (const unsigned short*)w0->data,   \
                  (const unsigned short*)x1->data, (int)x1_ld, (const unsigned short*)w1->data,   \
                  (uint16_t*)y->data, (int)y_ld, M, (int)N, (int)K, SK)
    if (MT == 1)      { EMIT_ES(1); }
    else if (MT == 2) { EMIT_ES(2); }
    else              { EMIT_ES(4); }
#undef EMIT_ES
    if (rc != RAD_OK) return rc;
    return hipGetLastError() == hipSuccess ? RAD_OK : R4D_NO(RAD_E_DEVICE);
}

extern "C" int r4d_rad_loop_v3_lora_b_add(const RadArgs* a, RadStream stream) {
    const long long N = r4d_geti_or(a, "N", 0);
    const long long K = r4d_geti_or(a, "K", 0);
    const bool chain  = r4d_geti_or(a, "chain", 0) != 0;
    return launch_wmma_b_apply(r4d_opt(a, 0), r4d_opt(a, 1), r4d_opt(a, 2), nullptr, r4d_opt(a, 3),
                               N, K, false, chain, stream);
}

extern "C" int r4d_rad_loop_v3_mixer_apply(const RadArgs* a, RadStream stream) {
    const long long N = r4d_geti_or(a, "N", 0);
    const long long K = r4d_geti_or(a, "K", 0);
    const bool chain  = r4d_geti_or(a, "chain", 0) != 0;
    return launch_wmma_b_apply(r4d_opt(a, 0), r4d_opt(a, 1), r4d_opt(a, 2), r4d_opt(a, 3), r4d_opt(a, 4),
                               N, K, true, chain, stream);
}

extern "C" int r4d_rad_loop_v3_lora_b2_add(const RadArgs* a, RadStream stream) {
    const long long N0 = r4d_geti_or(a, "N0", 0);
    const long long N1 = r4d_geti_or(a, "N1", 0);
    const long long K  = r4d_geti_or(a, "K", 0);
    const bool chain   = r4d_geti_or(a, "chain", 0) != 0;
    return launch_lora_b_multi(r4d_opt(a, 0), r4d_opt(a, 1), r4d_opt(a, 2), r4d_opt(a, 6), N0,
                               r4d_opt(a, 3), r4d_opt(a, 4), r4d_opt(a, 5), r4d_opt(a, 7), N1,
                               nullptr, nullptr, nullptr, nullptr, 0, K, 2, chain, stream);
}

extern "C" int r4d_rad_loop_v3_lora_b3_add(const RadArgs* a, RadStream stream) {
    const long long N0 = r4d_geti_or(a, "N0", 0);
    const long long N1 = r4d_geti_or(a, "N1", 0);
    const long long N2 = r4d_geti_or(a, "N2", 0);
    const long long K  = r4d_geti_or(a, "K", 0);
    const bool chain   = r4d_geti_or(a, "chain", 0) != 0;
    return launch_lora_b_multi(r4d_opt(a, 0), r4d_opt(a, 1), r4d_opt(a, 2), r4d_opt(a, 9),  N0,
                               r4d_opt(a, 3), r4d_opt(a, 4), r4d_opt(a, 5), r4d_opt(a, 10), N1,
                               r4d_opt(a, 6), r4d_opt(a, 7), r4d_opt(a, 8), r4d_opt(a, 11), N2,
                               K, 3, chain, stream);
}

extern "C" int r4d_rad_loop_v3_lora_a2(const RadArgs* a, RadStream stream) {
    const long long N0 = r4d_geti_or(a, "N0", 0);
    const long long N1 = r4d_geti_or(a, "N1", 0);
    const long long K  = r4d_geti_or(a, "K", 0);
    const bool chain   = r4d_geti_or(a, "chain", 0) != 0;
    return launch_lora_a_multi(r4d_opt(a, 0),
                               r4d_opt(a, 1), r4d_opt(a, 3), N0,
                               r4d_opt(a, 2), r4d_opt(a, 4), N1,
                               nullptr, nullptr, 0, K, 2, chain, stream);
}

extern "C" int r4d_rad_loop_v3_lora_a3(const RadArgs* a, RadStream stream) {
    const long long N0 = r4d_geti_or(a, "N0", 0);
    const long long N1 = r4d_geti_or(a, "N1", 0);
    const long long N2 = r4d_geti_or(a, "N2", 0);
    const long long K  = r4d_geti_or(a, "K", 0);
    const bool chain   = r4d_geti_or(a, "chain", 0) != 0;
    return launch_lora_a_multi(r4d_opt(a, 0),
                               r4d_opt(a, 1), r4d_opt(a, 4), N0,
                               r4d_opt(a, 2), r4d_opt(a, 5), N1,
                               r4d_opt(a, 3), r4d_opt(a, 6), N2,
                               K, 3, chain, stream);
}

extern "C" int r4d_rad_loop_v3_lora_ab_add(const RadArgs* a, RadStream stream) {
    const RadTensor* x    = r4d_opt(a, 0);
    const RadTensor* wa   = r4d_opt(a, 1);
    const RadTensor* wb   = r4d_opt(a, 2);
    const RadTensor* in_y = r4d_opt(a, 3);
    const RadTensor* out  = r4d_opt(a, 4);
    const long long N = r4d_geti_or(a, "N", 0);
    const long long K = r4d_geti_or(a, "K", 0);
    if (!x || !wa || !wb || !in_y || !out || !x->data || !wa->data || !wb->data || !in_y->data || !out->data)
        return R4D_NO(RAD_E_INVAL);
    if (x->dtype != RAD_BF16 || wa->dtype != RAD_BF16 || wb->dtype != RAD_BF16 ||
        in_y->dtype != RAD_BF16 || out->dtype != RAD_BF16)
        return R4D_NO(RAD_E_DTYPE);
    if (N <= 0 || K <= 0 || (K & 63) != 0) return R4D_NO(RAD_E_SHAPE);

    long long Mx = 0, Mwa = 0, Mwb = 0, Min = 0, Mout = 0;
    const long long x_ld   = r4d_rows_pitch(x, K, &Mx);
    const long long wa_ld  = r4d_rows_pitch(wa, K, &Mwa);
    const long long wb_ld  = r4d_rows_pitch(wb, 16, &Mwb);
    const long long in_ld  = r4d_rows_pitch(in_y, N, &Min);
    const long long out_ld = r4d_rows_pitch(out, N, &Mout);
    if (x_ld < 0 || wa_ld != K || wb_ld < 0 || in_ld < 0 || out_ld < 0) return R4D_NO(RAD_E_STRIDE);
    if ((x_ld & 3) != 0 || (wb_ld & 3) != 0) return R4D_NO(RAD_E_STRIDE);
    if (!loop_v3_aligned8(x->data) || !loop_v3_aligned8(wa->data) || !loop_v3_aligned8(wb->data))
        return R4D_NO(RAD_E_ALIGN);
    if (Mx <= 0 || Mx > 16 || Mwa < 16 || Mwb < N || Min < Mx || Mout < Mx) return R4D_NO(RAD_E_SHAPE);

    const bool chain = r4d_geti_or(a, "chain", 0) != 0 && r4d_chain_rows_ok(Mx);
    const int ntiles = ((int)N + 15) >> 4;
    const dim3 grid((unsigned)((ntiles + 3) >> 2), 1);
    const dim3 block(128);
    const int rc = R4D_EMIT(stream,
                            (chain ? loop_v3_lora_ab_add_kernel<r4dchain>
                                   : loop_v3_lora_ab_add_kernel<R4dUnchained>),
                            grid, block, 0,
                            (const unsigned short*)x->data, (int)x_ld,
                            (const unsigned short*)wa->data,
                            (const unsigned short*)wb->data, (int)wb_ld,
                            (const uint16_t*)in_y->data, (int)in_ld,
                            (uint16_t*)out->data, (int)out_ld,
                            (int)Mx, (int)N, (int)K);
    if (rc != RAD_OK) return rc;
    return hipGetLastError() == hipSuccess ? RAD_OK : R4D_NO(RAD_E_DEVICE);
}
