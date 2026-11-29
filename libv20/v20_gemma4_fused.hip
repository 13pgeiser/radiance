/* v20_gemma4_fused.hip -- Gemma 4 decode fusions for Vega 20 (MI60, gfx906, wave64):
 *
 *   1. v20_rad_qkv_norm_rope          (per-head Q/K RMSNorm + V rmsnorm_p + Q/K RoPE)
 *   2. v20_rad_qkv_norm_rope_kv_store (+ paged bf16/i8 KV store in one dispatch)
 *   3. v20_rad_gelu_mul_quant_i8      (tanh-GELU gate*up + step-order per-row i8 quant)
 *   4. v20_rad_rmsnorm_quant_i8       ([post-norm + residual add + scalar] + RMSNorm + i8 quant)
 *
 * Strictly wave64 (kWave = 64), 0 VGPR spills, -ffp-contract=off, byte-compatible with libr4d/libref
 * including shared paged bf16 and i8 KV cache formats and step-order int8 activations.
 */
#include "v20_common.h"
#include "v20_args.h"
#include "v20_plugin.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace {

constexpr float kTopI8   = 127.0f;
constexpr float kI8Floor = 1e-8f;

__device__ __forceinline__ float gain_at(const void* w, uint32_t i, bool wf32) {
    return wf32 ? ldg_f32((const float*)w + i)
                : bf16_to_f32((uint16_t)ldg_u16((const uint16_t*)w + i));
}

__device__ __forceinline__ float scalar_at(const void* sc, uint32_t sc_f32) {
    return sc_f32 ? ldg_f32((const float*)sc)
                  : bf16_to_f32((uint16_t)ldg_u16((const uint16_t*)sc));
}

/* Self-inverse step-order permutation matching v20_quant_i8.hip / libref (swaps bits 2 and 3). */
__device__ __forceinline__ uint32_t i8_step_pos(uint32_t c) {
    return (c & ~12u) | ((c & 4u) << 1) | ((c & 8u) >> 1);
}

/* ================================================================== 1 & 2: qkv_norm_rope[_kv_store] */

template <uint32_t HD>
__device__ __forceinline__ float qnr_head_ss(const uint16_t* __restrict__ x, float* lds) {
    const float v = bf16_to_f32((uint16_t)ldg_u16(x + threadIdx.x));
    return block_sum<HD>(v * v, lds);
}

template <uint32_t HD>
__device__ __forceinline__ void qnr_rotate(const uint16_t* __restrict__ nb,
                                           uint16_t* __restrict__ out, float p0, uint32_t rot,
                                           uint32_t nfreq, int den, float theta,
                                           uint16_t* __restrict__ st) {
    const uint32_t half = rot >> 1;
    const uint32_t t = threadIdx.x;
    if (t < half) {
        float inv = 0.0f;
        if (t < nfreq) {
            inv = 1.0f / (float)pow((double)theta, (double)((float)(2u * t) / (float)den));
        }
        float s, c;
        sincosf(p0 * inv, &s, &c);
        const float x0 = bf16_to_f32(nb[t]);
        const float x1 = bf16_to_f32(nb[t + half]);
        const uint16_t y0 = f32_to_bf16(x0 * c - x1 * s);
        const uint16_t y1 = f32_to_bf16(x0 * s + x1 * c);
        out[t]        = y0;
        out[t + half] = y1;
        if (st) { st[t] = y0; st[t + half] = y1; }
    }
    if (t >= rot && t < HD) {
        out[t] = nb[t];
        if (st) st[t] = nb[t];
    }
}

template <uint32_t HD, int KV>
__device__ __forceinline__ void qnr_kv_put(void* __restrict__ kv, size_t off, size_t soff,
                                           const uint16_t* __restrict__ src, float* red) {
    const uint32_t t = threadIdx.x;
    if constexpr (KV == 1) {
        const float f = bf16_to_f32(src[t]);
        const float am = block_max<HD>(fabsf(f), red);
        const uint16_t s16 = f32_to_f16(fminf(am / 127.0f, 515.0f));
        const float sc = f16_to_f32(s16);
        const float r = sc > 0.0f ? rintf(f / sc) : 0.0f;
        ((uint8_t*)kv)[off + t] = (uint8_t)(int8_t)(int)fminf(fmaxf(r, -127.0f), 127.0f);
        if (t == 0u) {
            uint8_t* __restrict__ sp = (uint8_t*)kv + soff;
            sp[0] = (uint8_t)(s16 & 0xffu);
            sp[1] = (uint8_t)(s16 >> 8);
        }
    } else if constexpr (KV == 2) {
        ((uint16_t*)kv)[off + t] = src[t];
    }
}

template <uint32_t HD, bool WF32, bool VK, int KV>
__global__ __launch_bounds__(HD) void v20_qkv_norm_rope_kernel(
    uint16_t* __restrict__ q, uint16_t* __restrict__ k, uint16_t* __restrict__ v,
    const int32_t* __restrict__ pos, const void* __restrict__ qw, const void* __restrict__ kw,
    uint32_t nq, uint32_t nkv, uint32_t q_ld, uint32_t k_ld, uint32_t v_ld,
    float eps, float wadd, uint32_t rot, uint32_t nfreq, int den, float theta, float rscale,
    uint32_t n_pos, const int32_t* __restrict__ slot, void* __restrict__ kvc, uint32_t n_slot,
    uint32_t block_size, uint32_t n_blocks, uint32_t vnorm) {
    constexpr uint32_t NW = HD / kWave;
    __shared__ float l1[NW], l2[NW];
    __shared__ uint16_t nb[HD];
    __shared__ uint16_t sb[KV ? HD : 1];
    __shared__ uint16_t vb[(KV && VK) ? HD : 1];

    const uint32_t m = blockIdx.x;
    const uint32_t hh = blockIdx.y;
    const uint32_t t = threadIdx.x;
    const float div = rscale != 0.0f ? rscale : 1.0f;
    const float p0 = m < n_pos ? (float)pos[m] / div : 0.0f;

    constexpr size_t ROW = (KV == 1) ? (2 * HD + 4) : (2 * HD);
    size_t base = 0;
    bool put = false;
    if constexpr (KV != 0) {
        if (m < n_slot) {
            const int32_t sl = slot[m];
            if (sl >= 0 && (uint32_t)sl / block_size < n_blocks) {
                put = true;
                base = ((size_t)((uint32_t)sl / block_size) * nkv * block_size +
                        (size_t)((uint32_t)sl % block_size)) * ROW;
            }
        }
    }
    const size_t head_step = (size_t)block_size * ROW;

    if (hh >= nq + nkv) {
        const uint32_t h = hh - nq - nkv;
        uint16_t* __restrict__ x = v + (size_t)m * v_ld + (size_t)h * HD;
        if (vnorm) {
            const float xv = bf16_to_f32((uint16_t)ldg_u16(x + t));
            const float ss = block_sum<HD>(xv * xv, l1);
            const float s = rsqrtf(ss / (float)HD + eps);
            const uint16_t y = f32_to_bf16(xv * s);
            x[t] = y;
            if constexpr (KV != 0) sb[t] = y;
        } else if constexpr (KV != 0) {
            sb[t] = (uint16_t)ldg_u16(x + t);
        }
        if constexpr (KV != 0) {
            if (put) {
                __syncthreads();
                const size_t r0 = base + (size_t)h * head_step;
                qnr_kv_put<HD, KV>(kvc, r0 + HD, r0 + 2 * HD + 2, sb, l2);
            }
        }
        return;
    }

    const bool isq = hh < nq;
    const uint32_t h = isq ? hh : hh - nq;
    uint16_t* __restrict__ x = isq ? (q + (size_t)m * q_ld + (size_t)h * HD)
                                   : (k + (size_t)m * k_ld + (size_t)h * HD);
    const void* __restrict__ w = isq ? qw : kw;

    const float xv = bf16_to_f32((uint16_t)ldg_u16(x + t));
    const float ss = block_sum<HD>(xv * xv, l1);
    const float s = rsqrtf(ss / (float)HD + eps);

    if constexpr (VK) {
        if (!isq) {
            uint16_t* __restrict__ vo = v + (size_t)m * v_ld + (size_t)h * HD;
            const uint16_t vy = f32_to_bf16(xv * s);
            vo[t] = vy;
            if constexpr (KV != 0) vb[t] = vy;
        }
    }

    const float g = gain_at(w, t, WF32);
    nb[t] = f32_to_bf16(xv * s * (g + wadd));
    __syncthreads();

    uint16_t* const st = (KV != 0 && !isq) ? sb : nullptr;
    if (m < n_pos) {
        qnr_rotate<HD>(nb, x, p0, rot, nfreq, den, theta, st);
    } else {
        x[t] = nb[t];
        if (st) st[t] = nb[t];
    }

    if constexpr (KV != 0) {
        if (!isq && put) {
            __syncthreads();
            const size_t r0 = base + (size_t)h * head_step;
            qnr_kv_put<HD, KV>(kvc, r0, r0 + 2 * HD, sb, l1);
            if constexpr (VK) qnr_kv_put<HD, KV>(kvc, r0 + HD, r0 + 2 * HD + 2, vb, l2);
        }
    }
}

/* ================================================================== 3: gelu_mul_quant_i8 */

template <uint32_t THR>
__global__ __launch_bounds__(THR) void v20_gelu_mul_quant_i8_kernel(
    const uint16_t* __restrict__ gu, signed char* __restrict__ q, float* __restrict__ S,
    uint16_t* __restrict__ yo, uint32_t n, uint32_t gu_ld, uint32_t y_ld) {
    extern __shared__ uint16_t ybuf[];
    __shared__ float lm[THR / kWave];

    const uint32_t row = blockIdx.x;
    const uint16_t* __restrict__ gr = gu + (size_t)row * gu_ld;
    signed char* __restrict__ qr = q + (size_t)row * n;
    uint16_t* __restrict__ yr = yo ? (yo + (size_t)row * y_ld) : nullptr;

    constexpr float k0 = 0.7978845608028654f;
    constexpr float k1 = 0.044715f;

    float am = 0.0f;
    for (uint32_t i = threadIdx.x; i < n; i += THR) {
        const float g = bf16_to_f32((uint16_t)ldg_u16(gr + i));
        const float u = bf16_to_f32((uint16_t)ldg_u16(gr + n + i));
        const float gelu = 0.5f * g * (1.0f + tanhf(k0 * (g + k1 * g * g * g)));
        const uint16_t y = f32_to_bf16(gelu * u);
        ybuf[i] = y;
        if (yr) yr[i] = y;
        am = fmaxf(am, fabsf(bf16_to_f32(y)));
    }

    /* block_max issues __syncthreads(), publishing ybuf to all threads. */
    const float scale = fmaxf(block_max<THR>(am, lm), kI8Floor) / kTopI8;
    const float inv = 1.0f / scale;
    if (threadIdx.x == 0u) S[row] = scale;

    for (uint32_t i = threadIdx.x; i < n; i += THR) {
        const uint32_t src = i8_step_pos(i);
        qr[i] = (signed char)f32_to_i8_rtne(bf16_to_f32(ybuf[src]) * inv);
    }
}

/* ================================================================== 4: rmsnorm_quant_i8 */

template <bool WF32, bool RES, bool POST, bool SCL, uint32_t THR>
__global__ __launch_bounds__(THR) void v20_rmsnorm_quant_i8_kernel(
    const uint16_t* __restrict__ x, uint16_t* __restrict__ res, const void* __restrict__ w,
    const void* __restrict__ wp, const void* __restrict__ sc, uint32_t sc_f32,
    signed char* __restrict__ q, float* __restrict__ S, uint16_t* __restrict__ yo,
    uint32_t n, float eps, float wadd, uint32_t x_ld, uint32_t r_ld, uint32_t y_ld) {
    extern __shared__ uint16_t ybuf[];
    __shared__ float l1[THR / kWave], l2[THR / kWave], lm[THR / kWave];

    const uint32_t row = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint16_t* __restrict__ xr = x + (size_t)row * x_ld;
    uint16_t* __restrict__ rr = RES ? (res + (size_t)row * r_ld) : nullptr;
    signed char* __restrict__ qr = q + (size_t)row * n;
    uint16_t* __restrict__ yr = yo ? (yo + (size_t)row * y_ld) : nullptr;
    const float sv = SCL ? scalar_at(sc, sc_f32) : 1.0f;

    /* Pass 1 (optional): post-norm sum-of-squares over branch output x. */
    float s1 = 0.0f;
    if constexpr (POST) {
        float ss1 = 0.0f;
        for (uint32_t i = tid; i < n; i += THR) {
            const float f = bf16_to_f32((uint16_t)ldg_u16(xr + i));
            ss1 += f * f;
        }
        s1 = rsqrtf(block_sum<THR>(ss1, l1) / (float)n + eps);
    }

    /* Pass 2: optional junction (post-norm -> residual add -> layer scalar), stage in ybuf,
     * and compute pre-norm sum-of-squares in the same sweep. */
    float ss2 = 0.0f;
    for (uint32_t i = tid; i < n; i += THR) {
        uint16_t v = (uint16_t)ldg_u16(xr + i);
        if constexpr (RES) {
            if constexpr (POST) {
                v = f32_to_bf16(bf16_to_f32(v) * s1 * (gain_at(wp, i, WF32) + wadd));
            }
            v = f32_to_bf16(bf16_to_f32((uint16_t)ldg_u16(rr + i)) + bf16_to_f32(v));
            if constexpr (SCL) {
                v = f32_to_bf16(bf16_to_f32(v) * sv);
            }
            rr[i] = v;
        }
        ybuf[i] = v;
        const float f = bf16_to_f32(v);
        ss2 += f * f;
    }
    const float s2 = rsqrtf(block_sum<THR>(ss2, l2) / (float)n + eps);

    /* Pass 3: apply norm gain from ybuf (each thread owns its own i), write optional out_bf16,
     * and reduce row absmax. */
    float am = 0.0f;
    for (uint32_t i = tid; i < n; i += THR) {
        const float f = bf16_to_f32(ybuf[i]);
        const uint16_t y = f32_to_bf16(f * s2 * (gain_at(w, i, WF32) + wadd));
        ybuf[i] = y;
        if (yr) yr[i] = y;
        am = fmaxf(am, fabsf(bf16_to_f32(y)));
    }

    /* block_max issues __syncthreads(), publishing ybuf for cross-thread step-order quant. */
    const float scale = fmaxf(block_max<THR>(am, lm), kI8Floor) / kTopI8;
    const float inv = 1.0f / scale;
    if (tid == 0u) S[row] = scale;

    /* Pass 4: step-order RTNE int8 codes. */
    for (uint32_t i = tid; i < n; i += THR) {
        const uint32_t src = i8_step_pos(i);
        qr[i] = (signed char)f32_to_i8_rtne(bf16_to_f32(ybuf[src]) * inv);
    }
}

static inline uint32_t fused_act_threads(long long M, long long n) {
    if (M <= 16 && n >= 2048) return 512u;
    return 256u;
}

}  /* namespace */

/* ================================================================== ABI entry points */

enum { QN_Q = 0, QN_K, QN_V, QN_POS, QN_QW, QN_KW, QN_SLOT, QN_CACHE };

static int qkv_norm_rope_launch(const RadArgs* a, RadStream stream, bool store) {
    const RadTensor* q  = v20_opt(a, QN_Q);
    const RadTensor* k  = v20_opt(a, QN_K);
    const RadTensor* v  = v20_opt(a, QN_V);
    const RadTensor* ps = v20_opt(a, QN_POS);
    const RadTensor* qw = v20_opt(a, QN_QW);
    const RadTensor* kw = v20_opt(a, QN_KW);
    if (!q || !k || !v || !ps || !qw || !kw) return V20_NO(RAD_E_INVAL);
    if (!v20_is_bf16(q) || !v20_is_bf16(k) || !v20_is_bf16(v)) return V20_NO(RAD_E_DTYPE);
    if (!v20_is_i32(ps) || ps->rank != 1 || !v20_contig(ps)) return V20_NO(RAD_E_SHAPE);
    if (qw->dtype != kw->dtype || (!v20_is_bf16(qw) && !v20_is_f32(qw))) return V20_NO(RAD_E_DTYPE);

    const long long hd  = v20_geti_or(a, "head_dim", 0);
    const long long nq  = v20_geti_or(a, "n_head", 0);
    const long long nkv = v20_geti_or(a, "n_head_kv", 0);
    const long long rot = v20_geti_or(a, "rotary_dim", hd);
    const long long vk  = v20_geti_or(a, "v_from_k", 0);
    const long long vn  = v20_geti_or(a, "v_norm", 1);
    if (hd != 128 && hd != 256 && hd != 512) return V20_NO(RAD_E_SHAPE);
    if (vk && !vn) return V20_NO(RAD_E_INVAL);
    if (nq < 0 || nkv <= 0 || rot < 0 || rot > hd || (rot & 1)) return V20_NO(RAD_E_SHAPE);
    if (v20_numel(qw) != hd || v20_numel(kw) != hd) return V20_NO(RAD_E_SHAPE);

    const char* mode = v20_gets(a, "mode");
    if (mode && std::strcmp(mode, "neox") != 0) return V20_NO(RAD_E_UNSUPPORTED);
    if (v20_getf(a, "yarn_factor", 0.0) != 0.0) return V20_NO(RAD_E_UNSUPPORTED);

    const char* lad = v20_gets(a, "ladder");
    long long den = rot;
    if (lad) {
        if (std::strcmp(lad, "head") == 0) den = hd;
        else if (std::strcmp(lad, "rotary") != 0) return V20_NO(RAD_E_UNSUPPORTED);
    }
    const long long nfreq = rot / 2;
    const long long rot_l = (den == hd && rot < hd) ? hd : rot;

    long long M = 0, Mk = 0, Mv = 0;
    const long long q_ld = nq ? v20_rows_pitch(q, nq * hd, &M) : 0;
    const long long k_ld = v20_rows_pitch(k, nkv * hd, &Mk);
    const long long v_ld = v20_rows_pitch(v, nkv * hd, &Mv);
    if (q_ld < 0 || k_ld < 0 || v_ld < 0) return V20_NO(RAD_E_STRIDE);
    if (!nq) M = Mk;
    const long long Mp = v20_numel(ps);
    if (Mp <= 0 || M < Mp || Mk != M || Mv != M) return V20_NO(RAD_E_SHAPE);

    int kvw = 0;
    const RadTensor* sm = nullptr;
    const RadTensor* kv = nullptr;
    long long bs = 0, nblk = 0, nslot = 0;
    if (store) {
        sm = v20_opt(a, QN_SLOT);
        kv = v20_opt(a, QN_CACHE);
        if (!sm || !kv) return V20_NO(RAD_E_INVAL);
        if (!v20_is_i32(sm) || !v20_contig(sm) || !v20_contig(kv)) return V20_NO(RAD_E_STRIDE);
        if (v20_is_i8(kv))        kvw = 1;
        else if (v20_is_bf16(kv)) kvw = 2;
        else return V20_NO(RAD_E_DTYPE);
        bs = v20_geti_or(a, "block_size", 0);
        if (bs <= 0 || kv->rank != 4 || kv->shape[1] != nkv || kv->shape[2] != bs ||
            kv->shape[3] != (kvw == 1 ? 2 * hd + 4 : 2 * hd))
            return V20_NO(RAD_E_SHAPE);
        nblk  = kv->shape[0];
        nslot = v20_numel(sm);
        if (nslot <= 0 || nslot > M) return V20_NO(RAD_E_SHAPE);
    }

    const float eps   = (float)v20_getf(a, "eps", 1e-6);
    const float wadd  = (float)v20_getf(a, "wadd", 0.0);
    const float theta = (float)v20_getf(a, "theta", 10000.0);
    const float rsc   = (float)v20_getf(a, "scale", 1.0);
    const uint32_t heads = (uint32_t)(nq + nkv + ((vk || (!vn && !store)) ? 0 : nkv));
    const dim3 grid((uint32_t)M, heads);
    const hipStream_t st = (hipStream_t)stream;

#define V20_QNR_LAUNCH(HD, WF, VK, KV)                                                             \
    v20_qkv_norm_rope_kernel<HD, WF, VK, KV><<<grid, dim3(HD), 0, st>>>(                           \
        (uint16_t*)v20_wp(q), (uint16_t*)v20_wp(k), (uint16_t*)v20_wp(v),                          \
        (const int32_t*)v20_p(ps), v20_p(qw), v20_p(kw), (uint32_t)nq, (uint32_t)nkv,              \
        (uint32_t)q_ld, (uint32_t)k_ld, (uint32_t)v_ld, eps, wadd, (uint32_t)rot_l,                \
        (uint32_t)nfreq, (int)den, theta, rsc, (uint32_t)Mp,                                       \
        (const int32_t*)(sm ? v20_p(sm) : nullptr), (void*)(kv ? v20_wp(kv) : nullptr),            \
        (uint32_t)nslot, (uint32_t)bs, (uint32_t)nblk, (uint32_t)(vn ? 1 : 0))
#define V20_QNR_KV(HD, WF, VK)                                                                     \
    do {                                                                                           \
        if (kvw == 1)      V20_QNR_LAUNCH(HD, WF, VK, 1);                                          \
        else if (kvw == 2) V20_QNR_LAUNCH(HD, WF, VK, 2);                                          \
        else               V20_QNR_LAUNCH(HD, WF, VK, 0);                                          \
    } while (0)
#define V20_QNR(HD)                                                                                \
    do {                                                                                           \
        if (v20_is_f32(qw)) { if (vk) V20_QNR_KV(HD, true, true);  else V20_QNR_KV(HD, true, false); }  \
        else                { if (vk) V20_QNR_KV(HD, false, true); else V20_QNR_KV(HD, false, false); } \
    } while (0)
    if (hd == 128)      V20_QNR(128);
    else if (hd == 256) V20_QNR(256);
    else                V20_QNR(512);
#undef V20_QNR
#undef V20_QNR_KV
#undef V20_QNR_LAUNCH

    return hipGetLastError() == hipSuccess ? RAD_OK : V20_NO(RAD_E_DEVICE);
}

extern "C" int v20_rad_qkv_norm_rope(const RadArgs* a, RadStream stream) {
    return qkv_norm_rope_launch(a, stream, false);
}

extern "C" int v20_rad_qkv_norm_rope_kv_store(const RadArgs* a, RadStream stream) {
    return qkv_norm_rope_launch(a, stream, true);
}

/* ------------------------------------------------------------------ q_norm_rope (Q-only) */

template <uint32_t HD, bool WF32>
__global__ __launch_bounds__(HD) void v20_q_norm_rope_kernel(
    uint16_t* __restrict__ q, const int32_t* __restrict__ pos, const void* __restrict__ qw,
    uint32_t q_ld, float eps, float wadd, uint32_t rot, uint32_t nfreq, int den, float theta,
    float rscale, uint32_t n_pos) {
    constexpr uint32_t NW = HD / kWave;
    __shared__ float l1[NW];
    __shared__ uint16_t nb[HD];

    const uint32_t m = blockIdx.x;
    const uint32_t h = blockIdx.y;
    const uint32_t t = threadIdx.x;
    const float div = rscale != 0.0f ? rscale : 1.0f;
    const float p0  = m < n_pos ? (float)pos[m] / div : 0.0f;

    uint16_t* __restrict__ x = q + (size_t)m * q_ld + (size_t)h * HD;
    const float xv = bf16_to_f32((uint16_t)ldg_u16(x + t));
    const float ss = block_sum<HD>(xv * xv, l1);
    const float s  = rsqrtf(ss / (float)HD + eps);
    const float g  = gain_at(qw, t, WF32);
    nb[t] = f32_to_bf16(xv * s * (g + wadd));
    __syncthreads();

    if (m < n_pos) {
        qnr_rotate<HD>(nb, x, p0, rot, nfreq, den, theta, nullptr);
    } else {
        x[t] = nb[t];
    }
}

extern "C" int v20_rad_q_norm_rope(const RadArgs* a, RadStream stream) {
    if (!a) return V20_NO(RAD_E_INVAL);
    const RadTensor* q  = v20_opt(a, 0);
    const RadTensor* ps = v20_opt(a, 1);
    const RadTensor* qw = v20_opt(a, 2);
    if (!q || !ps || !qw) return V20_NO(RAD_E_INVAL);
    if (!v20_is_bf16(q)) return V20_NO(RAD_E_DTYPE);
    if (!v20_is_i32(ps) || ps->rank != 1 || !v20_contig(ps)) return V20_NO(RAD_E_SHAPE);
    if (!v20_is_bf16(qw) && !v20_is_f32(qw)) return V20_NO(RAD_E_DTYPE);

    const long long hd  = v20_geti_or(a, "head_dim", 0);
    const long long nq  = v20_geti_or(a, "n_head", 0);
    const long long rot = v20_geti_or(a, "rotary_dim", hd);
    if (hd != 128 && hd != 256 && hd != 512) return V20_NO(RAD_E_SHAPE);
    if (nq <= 0 || rot < 0 || rot > hd || (rot & 1)) return V20_NO(RAD_E_SHAPE);
    if (v20_numel(qw) != hd) return V20_NO(RAD_E_SHAPE);

    const char* mode = v20_gets(a, "mode");
    if (mode && std::strcmp(mode, "neox") != 0) return V20_NO(RAD_E_UNSUPPORTED);
    if (v20_getf(a, "yarn_factor", 0.0) != 0.0) return V20_NO(RAD_E_UNSUPPORTED);

    const char* lad = v20_gets(a, "ladder");
    long long den = rot;
    if (lad) {
        if (std::strcmp(lad, "head") == 0) den = hd;
        else if (std::strcmp(lad, "rotary") != 0) return V20_NO(RAD_E_UNSUPPORTED);
    }
    const long long nfreq = rot / 2;
    const long long rot_l = (den == hd && rot < hd) ? hd : rot;

    long long M = 0;
    const long long q_ld = v20_rows_pitch(q, nq * hd, &M);
    if (q_ld < 0) return V20_NO(RAD_E_STRIDE);
    const long long Mp = v20_numel(ps);
    if (Mp <= 0 || M < Mp) return V20_NO(RAD_E_SHAPE);

    const float eps   = (float)v20_getf(a, "eps", 1e-6);
    const float wadd  = (float)v20_getf(a, "wadd", 0.0);
    const float theta = (float)v20_getf(a, "theta", 10000.0);
    const float rsc   = (float)v20_getf(a, "scale", 1.0);
    const dim3 grid((uint32_t)M, (uint32_t)nq);
    const hipStream_t st = (hipStream_t)stream;

#define V20_QONLY_L(HD, WF)                                                                        \
    v20_q_norm_rope_kernel<HD, WF><<<grid, dim3(HD), 0, st>>>(                                     \
        (uint16_t*)v20_wp(q), (const int32_t*)v20_p(ps), v20_p(qw), (uint32_t)q_ld,                \
        eps, wadd, (uint32_t)rot_l, (uint32_t)nfreq, (int)den, theta, rsc, (uint32_t)Mp)
#define V20_QONLY(HD)                                                                              \
    do { if (v20_is_f32(qw)) V20_QONLY_L(HD, true); else V20_QONLY_L(HD, false); } while (0)
    if (hd == 128)      V20_QONLY(128);
    else if (hd == 256) V20_QONLY(256);
    else                V20_QONLY(512);
#undef V20_QONLY
#undef V20_QONLY_L

    return hipGetLastError() == hipSuccess ? RAD_OK : V20_NO(RAD_E_DEVICE);
}

/* ------------------------------------------------------------------ gelu_mul_quant_i8 */

enum { GM_GU = 0, GM_Q, GM_S, GM_Y };

extern "C" int v20_rad_gelu_mul_quant_i8(const RadArgs* a, RadStream stream) {
    const RadTensor* gu = v20_opt(a, GM_GU);
    const RadTensor* q  = v20_opt(a, GM_Q);
    const RadTensor* s  = v20_opt(a, GM_S);
    const RadTensor* y  = v20_opt(a, GM_Y);
    if (!gu || !q || !s) return V20_NO(RAD_E_INVAL);
    if (!v20_is_bf16(gu) || !v20_is_i8(q) || !v20_is_f32(s)) return V20_NO(RAD_E_DTYPE);
    if (y && !v20_is_bf16(y)) return V20_NO(RAD_E_DTYPE);

    long long M = 0, n = 0;
    if (v20_rows_of(q, &M, &n) != RAD_OK) return V20_NO(RAD_E_SHAPE);
    if ((n % 16) != 0 || !v20_contig(q)) return V20_NO(RAD_E_SHAPE);
    long long Mg = 0;
    const long long gp = v20_rows_pitch(gu, 2 * n, &Mg);
    if (gp < 0) return V20_NO(RAD_E_STRIDE);
    if (Mg < M) return V20_NO(RAD_E_SHAPE);
    if (v20_numel(s) != M || !v20_contig(s)) return V20_NO(RAD_E_SHAPE);
    if (y && v20_numel(y) != M * n) return V20_NO(RAD_E_SHAPE);
    const long long yp = y ? v20_row_pitch(y) : n;
    if (yp < 0) return V20_NO(RAD_E_STRIDE);

    const size_t lds = (size_t)n * sizeof(uint16_t);
    if (lds > 60 * 1024) return V20_NO(RAD_E_SHAPE);

    const uint32_t thr = fused_act_threads(M, n);
    const hipStream_t st = (hipStream_t)stream;
    if (thr == 512u) {
        v20_gelu_mul_quant_i8_kernel<512u><<<dim3((uint32_t)M), dim3(512u), lds, st>>>(
            (const uint16_t*)v20_p(gu), (signed char*)v20_wp(q), (float*)v20_wp(s),
            (uint16_t*)v20_wp(y), (uint32_t)n, (uint32_t)gp, (uint32_t)yp);
    } else {
        v20_gelu_mul_quant_i8_kernel<256u><<<dim3((uint32_t)M), dim3(256u), lds, st>>>(
            (const uint16_t*)v20_p(gu), (signed char*)v20_wp(q), (float*)v20_wp(s),
            (uint16_t*)v20_wp(y), (uint32_t)n, (uint32_t)gp, (uint32_t)yp);
    }
    return hipGetLastError() == hipSuccess ? RAD_OK : V20_NO(RAD_E_DEVICE);
}

/* ------------------------------------------------------------------ rmsnorm_quant_i8 */

enum { RQ_X = 0, RQ_RES, RQ_W, RQ_Q, RQ_S, RQ_Y, RQ_WP, RQ_SC };

extern "C" int v20_rad_rmsnorm_quant_i8(const RadArgs* a, RadStream stream) {
    const RadTensor* x  = v20_opt(a, RQ_X);
    const RadTensor* rs = v20_opt(a, RQ_RES);
    const RadTensor* w  = v20_opt(a, RQ_W);
    const RadTensor* q  = v20_opt(a, RQ_Q);
    const RadTensor* s  = v20_opt(a, RQ_S);
    const RadTensor* y  = v20_opt(a, RQ_Y);
    const RadTensor* wp = v20_opt(a, RQ_WP);
    const RadTensor* sc = v20_opt(a, RQ_SC);
    if (!x || !w || !q || !s) return V20_NO(RAD_E_INVAL);
    if ((wp || sc) && !rs) return V20_NO(RAD_E_INVAL);
    if (!v20_is_bf16(x) || !v20_is_i8(q) || !v20_is_f32(s)) return V20_NO(RAD_E_DTYPE);
    if (rs && !v20_is_bf16(rs)) return V20_NO(RAD_E_DTYPE);
    if (y && !v20_is_bf16(y)) return V20_NO(RAD_E_DTYPE);

    long long M = 0, n = 0;
    if (v20_rows_of(x, &M, &n) != RAD_OK) return V20_NO(RAD_E_SHAPE);
    if ((n % 16) != 0) return V20_NO(RAD_E_SHAPE);
    if (v20_numel(w) != n) return V20_NO(RAD_E_SHAPE);
    if (!v20_is_f32(w) && !v20_is_bf16(w)) return V20_NO(RAD_E_DTYPE);
    if (wp && (v20_numel(wp) != n || wp->dtype != w->dtype)) return V20_NO(RAD_E_SHAPE);
    if (sc && (v20_numel(sc) != 1 || (!v20_is_f32(sc) && !v20_is_bf16(sc))))
        return V20_NO(RAD_E_SHAPE);
    if (v20_numel(q) != M * n || !v20_contig(q)) return V20_NO(RAD_E_SHAPE);
    if (v20_numel(s) != M || !v20_contig(s)) return V20_NO(RAD_E_SHAPE);
    if (y && v20_numel(y) != M * n) return V20_NO(RAD_E_SHAPE);
    if (rs && v20_numel(rs) != M * n) return V20_NO(RAD_E_SHAPE);

    const long long xp = v20_row_pitch(x);
    const long long rp = rs ? v20_row_pitch(rs) : n;
    const long long yp = y  ? v20_row_pitch(y)  : n;
    if (xp < 0 || rp < 0 || yp < 0) return V20_NO(RAD_E_STRIDE);

    const size_t lds = (size_t)n * sizeof(uint16_t);
    if (lds > 60 * 1024) return V20_NO(RAD_E_SHAPE);

    const uint32_t thr = fused_act_threads(M, n);
    const float eps  = (float)v20_getf(a, "eps", 1e-6);
    const float wadd = (float)v20_getf(a, "wadd", 0.0);
    const uint32_t scf = sc ? (uint32_t)(v20_is_f32(sc) ? 1 : 0) : 0u;
    const hipStream_t st = (hipStream_t)stream;

#define V20_RQI8_T(WF, RS, PO, SC, T)                                                              \
    v20_rmsnorm_quant_i8_kernel<WF, RS, PO, SC, T><<<dim3((uint32_t)M), dim3(T), lds, st>>>(       \
        (const uint16_t*)v20_p(x), (uint16_t*)v20_wp(rs), v20_p(w), v20_p(wp), v20_p(sc), scf,     \
        (signed char*)v20_wp(q), (float*)v20_wp(s), (uint16_t*)v20_wp(y), (uint32_t)n, eps, wadd,  \
        (uint32_t)xp, (uint32_t)rp, (uint32_t)yp)
#define V20_RQI8(WF, RS, PO, SC)                                                                   \
    do {                                                                                           \
        if (thr == 512u) V20_RQI8_T(WF, RS, PO, SC, 512u);                                         \
        else             V20_RQI8_T(WF, RS, PO, SC, 256u);                                         \
    } while (0)
#define V20_RQI8_W(WF)                                                                             \
    do {                                                                                           \
        if (!rs)             V20_RQI8(WF, false, false, false);                                    \
        else if (!wp && !sc) V20_RQI8(WF, true,  false, false);                                    \
        else if (wp && !sc)  V20_RQI8(WF, true,  true,  false);                                    \
        else if (wp && sc)   V20_RQI8(WF, true,  true,  true);                                     \
        else                 V20_RQI8(WF, true,  false, true);                                     \
    } while (0)
    if (v20_is_f32(w)) V20_RQI8_W(true);
    else               V20_RQI8_W(false);
#undef V20_RQI8_W
#undef V20_RQI8
#undef V20_RQI8_T

    return hipGetLastError() == hipSuccess ? RAD_OK : V20_NO(RAD_E_DEVICE);
}
