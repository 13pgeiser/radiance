/* v20_qk_fuse.hip -- Qwen3.5 / Qwen3.8 gated-attention QK preamble fusions for Vega 20
 * (MI60, gfx906, wave64):
 *
 *   1. v20_rad_qk_norm_rope_gate          (split [q|gate], Q/K RMSNorm, NeoX partial RoPE via
 *                                          precomputed cos_sin table, optional gate_out copy)
 *   2. v20_rad_qk_norm_rope_gate_kv_store (+ paged bf16 / i8 KV store in the same launch)
 *
 * Strictly wave64 (kWave == 64), 256 threads (4 wave64s) per (token, head) block, 0 VGPR spills,
 * -ffp-contract=off. Rounds norm outputs to bf16 before NeoX rotation and writes byte-compatible
 * paged bf16 and i8 KV cache entries matching v20_kv_store / libr4d / libref.
 */
#include "v20_common.h"
#include "v20_args.h"
#include "v20_plugin.h"

#include <cmath>
#include <cstdint>
#include <cstring>

namespace {

constexpr uint32_t kQkThreads = 256;
constexpr uint32_t kQkWaves   = kQkThreads / kWave;

enum {
    QK_QGATE = 0, QK_K, QK_COSSIN, QK_POS, QK_WQ, QK_WK,
    QK_QOUT, QK_KOUT, QK_GOUT, QK_V, QK_SLOT, QK_CACHE
};

enum { QK_KV_NONE = 0, QK_KV_I8 = 1, QK_KV_BF16 = 2 };

struct V20QkKv {
    const uint16_t* v;
    const int32_t*  slot;
    void*           cache;
    uint32_t        v_pitch;
    uint32_t        block_size;
    uint32_t        n_blocks;
};

__device__ __forceinline__ float qk_gain(const void* w, uint32_t i, int w_f32) {
    return w_f32 ? ldg_f32((const float*)w + i)
                 : bf16_to_f32((uint16_t)ldg_u16((const uint16_t*)w + i));
}

template <uint32_t HD, int KV>
__global__ __launch_bounds__(kQkThreads) void v20_qk_norm_rope_gate_kernel(
    const uint16_t* __restrict__ qg, const uint16_t* __restrict__ k,
    uint16_t* __restrict__ qo, uint16_t* __restrict__ ko, uint16_t* __restrict__ go,
    const void* __restrict__ wq, const void* __restrict__ wk,
    const void* __restrict__ cs, const void* __restrict__ pos,
    int64_t cs_rows, uint32_t nq, uint32_t nkv, uint32_t rot, float eps, float wadd,
    uint32_t qg_pitch, uint32_t k_pitch, int cs_f32, int pos_i64, int w_f32, V20QkKv kvs) {
    __shared__ float    s_red[kQkWaves];
    __shared__ float    s_red2[kQkWaves];
    __shared__ uint16_t s_nb[HD];

    const uint32_t tok  = blockIdx.x;
    const uint32_t h    = blockIdx.y;
    const uint32_t t    = threadIdx.x;
    const bool     isk  = h >= nq;
    const uint32_t lh   = isk ? (h - nq) : h;
    const uint32_t half = rot >> 1;

    const uint16_t* __restrict__ in = isk
        ? (k + (size_t)tok * k_pitch + (size_t)lh * HD)
        : (qg + (size_t)tok * qg_pitch + (size_t)lh * (2u * HD));
    const void* __restrict__ w = isk ? wk : wq;
    uint16_t* __restrict__ out = isk
        ? (ko + ((size_t)tok * nkv + lh) * HD)
        : (qo + ((size_t)tok * nq + lh) * HD);

    const int64_t p_raw = pos_i64
        ? *(const __attribute__((address_space(1))) int64_t*)((const int64_t*)pos + tok)
        : (int64_t)(*(const __attribute__((address_space(1))) int32_t*)((const int32_t*)pos + tok));
    const int64_t p_cl = p_raw < 0 ? 0 : (p_raw < cs_rows ? p_raw : cs_rows - 1);
    const size_t  co   = (size_t)p_cl * (size_t)rot;

    const bool active = t < HD;
    const float vt = active ? bf16_to_f32((uint16_t)ldg_u16(in + t)) : 0.0f;
    const float gt = active ? qk_gain(w, t, w_f32) : 0.0f;
    const uint16_t gval = (!isk && go && active) ? (uint16_t)ldg_u16(in + HD + t) : 0u;

    const bool     rl    = t < rot;
    const bool     first = t < half;
    const uint32_t ci    = rl ? (first ? t : (t - half)) : 0u;
    const float c = cs_f32
        ? ldg_f32((const float*)cs + co + ci)
        : bf16_to_f32((uint16_t)ldg_u16((const uint16_t*)cs + co + ci));
    const float s = cs_f32
        ? ldg_f32((const float*)cs + co + half + ci)
        : bf16_to_f32((uint16_t)ldg_u16((const uint16_t*)cs + co + half + ci));

    const float ss  = block_sum<kQkThreads>(active ? (vt * vt) : 0.0f, s_red);
    const float inv = rsqrtf(ss / (float)HD + eps);

    if (active) {
        s_nb[t] = f32_to_bf16(vt * inv * (gt + wadd));
    }
    /* Publishes s_nb[] for rotary partner reads AND ensures in-place k reads precede stores. */
    __syncthreads();

    uint16_t kb = 0u;
    if (active) {
        uint16_t y = s_nb[t];
        if (rl) {
            const uint32_t pt = first ? (t + half) : (t - half);
            const float x0 = bf16_to_f32(y);
            const float xp = bf16_to_f32(s_nb[pt]);
            const float yr = first ? (x0 * c - xp * s) : (xp * s + x0 * c);
            y = f32_to_bf16(yr);
        }
        kb = y;
        out[t] = y;
        if (!isk && go) {
            go[((size_t)tok * nq + lh) * HD + t] = gval;
        }
    }

    if constexpr (KV == QK_KV_I8) {
        if (isk) {
            const float kf = active ? bf16_to_f32(kb) : 0.0f;
            const float vf = active
                ? bf16_to_f32((uint16_t)ldg_u16(kvs.v + (size_t)tok * kvs.v_pitch + (size_t)lh * HD + t))
                : 0.0f;
            const float km = block_max<kQkThreads>(fabsf(kf), s_red);
            const float vm = block_max<kQkThreads>(fabsf(vf), s_red2);
            const int32_t sl = *(const __attribute__((address_space(1))) int32_t*)(kvs.slot + tok);
            if (active && sl >= 0 && (uint32_t)sl / kvs.block_size < kvs.n_blocks) {
                const uint32_t blk  = (uint32_t)sl / kvs.block_size;
                const uint32_t off  = (uint32_t)sl % kvs.block_size;
                const size_t   rowb = (size_t)(2u * HD + 4u);
                uint8_t* __restrict__ cp = (uint8_t*)kvs.cache +
                    (((size_t)blk * nkv + lh) * kvs.block_size + off) * rowb;
                const uint16_t k16 = f32_to_f16(fminf(km / 127.0f, 515.0f));
                const uint16_t v16 = f32_to_f16(fminf(vm / 127.0f, 515.0f));
                const float ksc = f16_to_f32(k16);
                const float vsc = f16_to_f32(v16);
                const float kr  = ksc > 0.0f ? rintf(kf / ksc) : 0.0f;
                const float vr  = vsc > 0.0f ? rintf(vf / vsc) : 0.0f;
                cp[t]      = (uint8_t)(int8_t)(int)fminf(fmaxf(kr, -127.0f), 127.0f);
                cp[HD + t] = (uint8_t)(int8_t)(int)fminf(fmaxf(vr, -127.0f), 127.0f);
                if (t == 0u) {
                    cp[2u * HD + 0u] = (uint8_t)(k16 & 0xffu);
                    cp[2u * HD + 1u] = (uint8_t)(k16 >> 8);
                    cp[2u * HD + 2u] = (uint8_t)(v16 & 0xffu);
                    cp[2u * HD + 3u] = (uint8_t)(v16 >> 8);
                }
            }
        }
    } else if constexpr (KV == QK_KV_BF16) {
        if (isk && active) {
            const int32_t sl = *(const __attribute__((address_space(1))) int32_t*)(kvs.slot + tok);
            if (sl >= 0 && (uint32_t)sl / kvs.block_size < kvs.n_blocks) {
                const uint32_t blk = (uint32_t)sl / kvs.block_size;
                const uint32_t off = (uint32_t)sl % kvs.block_size;
                const size_t   row = (size_t)(2u * HD);
                uint16_t* __restrict__ cp = (uint16_t*)kvs.cache +
                    (((size_t)blk * nkv + lh) * kvs.block_size + off) * row;
                const uint16_t vb = (uint16_t)ldg_u16(kvs.v + (size_t)tok * kvs.v_pitch + (size_t)lh * HD + t);
                cp[t]      = kb;
                cp[HD + t] = vb;
            }
        }
    }
}

template <int KVF>
static int qk_body_launch(const RadArgs* a, RadStream stream, const V20QkKv& kvs) {
    if (!a) return V20_NO(RAD_E_INVAL);
    const RadTensor* qg = v20_opt(a, QK_QGATE);
    const RadTensor* k  = v20_opt(a, QK_K);
    const RadTensor* cs = v20_opt(a, QK_COSSIN);
    const RadTensor* po = v20_opt(a, QK_POS);
    const RadTensor* wq = v20_opt(a, QK_WQ);
    const RadTensor* wk = v20_opt(a, QK_WK);
    const RadTensor* qo = v20_opt(a, QK_QOUT);
    const RadTensor* ko = v20_opt(a, QK_KOUT);
    const RadTensor* go = v20_opt(a, QK_GOUT);

    if (!k || !cs || !po || !wk || !ko) return V20_NO(RAD_E_INVAL);
    if (!v20_is_bf16(k) || !v20_is_bf16(ko)) return V20_NO(RAD_E_DTYPE);
    if (!v20_contig(cs) || !v20_contig(po) || !v20_contig(wk) || !v20_contig(ko))
        return V20_NO(RAD_E_STRIDE);
    if (go && (!v20_is_bf16(go) || !v20_contig(go))) return V20_NO(RAD_E_STRIDE);

    const long long hd  = v20_geti_or(a, "head_dim", 0);
    const long long nq  = v20_geti_or(a, "n_head", 0);
    const long long nkv = v20_geti_or(a, "n_head_kv", 0);
    const long long rot = v20_geti_or(a, "rot", 0);
    if (nq < 0 || nkv < 1) return V20_NO(RAD_E_SHAPE);
    if (nq >= 1 && (!qg || !wq || !qo)) return V20_NO(RAD_E_INVAL);
    if (qg) {
        if (!v20_is_bf16(qg) || !v20_is_bf16(qo)) return V20_NO(RAD_E_DTYPE);
        if (!v20_contig(wq) || !v20_contig(qo)) return V20_NO(RAD_E_STRIDE);
    }

    const long long qg_pitch = qg ? v20_row_pitch(qg) : 0;
    const long long k_pitch  = v20_row_pitch(k);
    if (qg_pitch < 0 || k_pitch < 0) return V20_NO(RAD_E_STRIDE);

    const long long M = qg ? qg->shape[0] : k->shape[0];
    if (M < 1 || M > 0x7fffffffLL) return V20_NO(RAD_E_SHAPE);
    if (hd != 64 && hd != 128 && hd != 256) return V20_NO(RAD_E_SHAPE);
    if (rot < 2 || (rot & 1) || rot > hd) return V20_NO(RAD_E_SHAPE);

    const long long cs_nel = v20_numel(cs);
    if (cs_nel < rot || (cs_nel % rot) != 0) return V20_NO(RAD_E_SHAPE);
    const int64_t cs_rows = (int64_t)(cs_nel / rot);

    if (cs->dtype != RAD_F32 && cs->dtype != RAD_BF16) return V20_NO(RAD_E_DTYPE);
    if (po->dtype != RAD_I32 && po->dtype != RAD_I64)  return V20_NO(RAD_E_DTYPE);
    if (wq && wq->dtype != wk->dtype) return V20_NO(RAD_E_DTYPE);
    if (wk->dtype != RAD_F32 && wk->dtype != RAD_BF16) return V20_NO(RAD_E_DTYPE);

    const int   cs_f32  = (cs->dtype == RAD_F32) ? 1 : 0;
    const int   pos_i64 = (po->dtype == RAD_I64) ? 1 : 0;
    const int   w_f32   = (wk->dtype == RAD_F32) ? 1 : 0;
    const float eps     = (float)v20_getf(a, "eps", 1e-6);
    const float wadd    = (float)v20_getf(a, "wadd", 0.0);

    const dim3 grid((uint32_t)M, (uint32_t)(nq + nkv));
    const hipStream_t st = (hipStream_t)stream;

#define V20_QKG_LAUNCH(H)                                                                         \
    hipLaunchKernelGGL((v20_qk_norm_rope_gate_kernel<H, KVF>), grid, dim3(kQkThreads), 0, st,     \
        (const uint16_t*)v20_p(qg), (const uint16_t*)v20_p(k),                                    \
        (uint16_t*)v20_wp(qo), (uint16_t*)v20_wp(ko), (uint16_t*)v20_wp(go),                      \
        v20_p(wq), v20_p(wk), v20_p(cs), v20_p(po), cs_rows,                                      \
        (uint32_t)nq, (uint32_t)nkv, (uint32_t)rot, eps, wadd,                                    \
        (uint32_t)qg_pitch, (uint32_t)k_pitch, cs_f32, pos_i64, w_f32, kvs)
    if (hd == 64)       V20_QKG_LAUNCH(64);
    else if (hd == 128) V20_QKG_LAUNCH(128);
    else                V20_QKG_LAUNCH(256);
#undef V20_QKG_LAUNCH

    return hipGetLastError() == hipSuccess ? RAD_OK : V20_NO(RAD_E_DEVICE);
}

}  /* namespace */

extern "C" int v20_rad_qk_norm_rope_gate(const RadArgs* a, RadStream stream) {
    return qk_body_launch<QK_KV_NONE>(a, stream, V20QkKv{});
}

extern "C" int v20_rad_qk_norm_rope_gate_kv_store(const RadArgs* a, RadStream stream) {
    if (!a) return V20_NO(RAD_E_INVAL);
    const RadTensor* qg = v20_opt(a, QK_QGATE);
    const RadTensor* k  = v20_opt(a, QK_K);
    const RadTensor* v  = v20_opt(a, QK_V);
    const RadTensor* sm = v20_opt(a, QK_SLOT);
    const RadTensor* kv = v20_opt(a, QK_CACHE);
    if (!k || !v || !sm || !kv) return V20_NO(RAD_E_INVAL);

    const char* kvd = v20_gets(a, "kv_dtype");
    const bool want_i8   = kvd && std::strcmp(kvd, "i8") == 0;
    const bool want_bf16 = kvd && std::strcmp(kvd, "bf16") == 0;
    if (!want_i8 && !want_bf16) return V20_NO(RAD_E_DTYPE);
    if (!v20_is_bf16(v) || !v20_is_i32(sm)) return V20_NO(RAD_E_DTYPE);
    if (want_i8 && !v20_is_i8(kv)) return V20_NO(RAD_E_DTYPE);
    if (want_bf16 && !v20_is_bf16(kv)) return V20_NO(RAD_E_DTYPE);
    if (!v20_contig(sm) || !v20_contig(kv)) return V20_NO(RAD_E_STRIDE);

    const long long hd  = v20_geti_or(a, "head_dim", 0);
    const long long nkv = v20_geti_or(a, "n_head_kv", 0);
    const long long bs  = v20_geti_or(a, "block_size", 0);
    if (hd <= 0 || nkv <= 0 || bs <= 0) return V20_NO(RAD_E_SHAPE);
    const long long rowe = want_i8 ? (2 * hd + 4) : (2 * hd);
    if (kv->rank != 4 || kv->shape[1] != nkv || kv->shape[2] != bs || kv->shape[3] != rowe)
        return V20_NO(RAD_E_SHAPE);

    const long long M = qg ? qg->shape[0] : k->shape[0];
    long long Mv = 0;
    const long long v_ld = v20_rows_pitch(v, nkv * hd, &Mv);
    if (v_ld < 0) return V20_NO(RAD_E_STRIDE);
    if (Mv < M || v20_numel(sm) != M) return V20_NO(RAD_E_SHAPE);

    V20QkKv kvs{};
    kvs.v          = (const uint16_t*)v20_p(v);
    kvs.slot       = (const int32_t*)v20_p(sm);
    kvs.cache      = v20_wp(kv);
    kvs.v_pitch    = (uint32_t)v_ld;
    kvs.block_size = (uint32_t)bs;
    kvs.n_blocks   = (uint32_t)kv->shape[0];
    return want_i8 ? qk_body_launch<QK_KV_I8>(a, stream, kvs)
                   : qk_body_launch<QK_KV_BF16>(a, stream, kvs);
}
