/* cdna_dflash_f32.hip -- dflash_select, row_topk, and row_topk_merge for AMD CDNA (Wave64). */

#include <hip/hip_runtime.h>
#include <math.h>
#include <stdint.h>

#include "cdna_plugin.h"
#include "cdna_common.h"
#include "cdna_args.h"
#include "cdna_launch.h"

namespace {

enum : int {
    kBlock = 256,
    kWaves = kBlock / kWave,
    kMaxR  = 32
};

struct Pair {
    float   v;
    int32_t i;
};

__device__ __forceinline__ bool pair_better(Pair a, Pair b)
{
    if (a.i < 0) return false;
    if (b.i < 0) return true;
    const bool a_nan = isnan(a.v);
    const bool b_nan = isnan(b.v);
    if (a_nan != b_nan) return b_nan;
    if (a.v != b.v) return a.v > b.v;
    return a.i < b.i;
}

__device__ __forceinline__ Pair wave_argmax(Pair p)
{
#pragma unroll
    for (int mask = 32; mask >= 1; mask >>= 1) {
        Pair o;
        o.v = __uint_as_float(__builtin_amdgcn_ds_bpermute((int)(((threadIdx.x & 63u) ^ (uint32_t)mask) << 2), (int)__float_as_uint(p.v)));
        o.i = __builtin_amdgcn_ds_bpermute((int)(((threadIdx.x & 63u) ^ (uint32_t)mask) << 2), p.i);
        if (pair_better(o, p)) p = o;
    }
    return p;
}

__device__ __forceinline__ Pair block_argmax(Pair p, Pair* smem)
{
    p = wave_argmax(p);
    const int lane = (int)threadIdx.x & (kWave - 1);
    const int wid  = (int)threadIdx.x / kWave;
    if (lane == 0) smem[wid] = p;
    __syncthreads();
    if (wid == 0) {
        Pair w = (lane < kWaves) ? smem[lane] : Pair{-INFINITY, -1};
#pragma unroll
        for (int mask = kWaves >> 1; mask >= 1; mask >>= 1) {
            Pair o;
            o.v = __uint_as_float(__builtin_amdgcn_ds_bpermute((int)(((threadIdx.x & 63u) ^ (uint32_t)mask) << 2), (int)__float_as_uint(w.v)));
            o.i = __builtin_amdgcn_ds_bpermute((int)(((threadIdx.x & 63u) ^ (uint32_t)mask) << 2), w.i);
            if (pair_better(o, w)) w = o;
        }
        if (lane == 0) smem[0] = w;
    }
    __syncthreads();
    return smem[0];
}

template <int DT> /* 0 bf16, 1 f16, 2 f32 */
__global__ void __launch_bounds__(kBlock)
row_topk_kernel(const void* __restrict__ x, int32_t* __restrict__ idx_out,
                float* __restrict__ val_out, float* __restrict__ pairs_out,
                int N, int R, int vocab_off, long long x_ld, long long id_ld,
                long long v_ld, long long p_ld)
{
    __shared__ Pair smem[kWaves];
    __shared__ int32_t picked[kMaxR];

    const int m = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;

    auto ld = [&](int c) -> float {
        if constexpr (DT == 2) return ((const float*)x)[(long long)m * x_ld + c];
        else if constexpr (DT == 1) return f16_to_f32(((const uint16_t*)x)[(long long)m * x_ld + c]);
        else return bf16_to_f32(((const uint16_t*)x)[(long long)m * x_ld + c]);
    };

    const int k = R < N ? R : N;
    for (int step = 0; step < k; ++step) {
        Pair best{-INFINITY, -1};
        for (int c = tid; c < N; c += kBlock) {
            bool used = false;
            for (int j = 0; j < step; ++j)
                if (picked[j] == c) { used = true; break; }
            if (used) continue;
            Pair cur{ld(c), c};
            if (pair_better(cur, best)) best = cur;
        }
        best = block_argmax(best, smem);
        if (tid == 0) {
            picked[step] = best.i;
            const int32_t gid = best.i >= 0 ? (best.i + vocab_off) : -1;
            idx_out[(long long)m * id_ld + step] = gid;
            val_out[(long long)m * v_ld  + step] = best.v;
            if (pairs_out) {
                pairs_out[(long long)m * p_ld + 2 * step]     = __int_as_float(gid);
                pairs_out[(long long)m * p_ld + 2 * step + 1] = best.v;
            }
        }
        __syncthreads();
    }
    for (int j = k + tid; j < R; j += kBlock) {
        idx_out[(long long)m * id_ld + j] = -1;
        val_out[(long long)m * v_ld  + j] = -INFINITY;
        if (pairs_out) {
            pairs_out[(long long)m * p_ld + 2 * j]     = __int_as_float(-1);
            pairs_out[(long long)m * p_ld + 2 * j + 1] = -INFINITY;
        }
    }
}

__global__ void __launch_bounds__(kWave)
row_topk_merge_kernel(const float* __restrict__ gathered, int32_t* __restrict__ idx_out,
                      float* __restrict__ val_out, int R, int world_size,
                      long long g_ld, long long id_ld, long long v_ld)
{
    const int m = (int)blockIdx.x;
    if (threadIdx.x != 0) return;
    const float* g_row = gathered + (long long)m * g_ld;
    int32_t* r_id = idx_out + (long long)m * id_ld;
    float*   r_v  = val_out + (long long)m * v_ld;

    const int tot = world_size * R;
    uint8_t used[kMaxR * 8];
    for (int i = 0; i < tot && i < (int)sizeof(used); ++i) used[i] = 0;

    for (int s = 0; s < R; ++s) {
        Pair best{-INFINITY, -1};
        int best_j = -1;
        for (int j = 0; j < tot; ++j) {
            if (used[j]) continue;
            const int32_t cid = __float_as_int(g_row[2 * j]);
            const float   cv  = g_row[2 * j + 1];
            if (cid < 0) continue;
            Pair cur{cv, cid};
            if (pair_better(cur, best)) { best = cur; best_j = j; }
        }
        if (best_j >= 0) {
            used[best_j] = 1;
            r_id[s] = best.i;
            r_v [s] = best.v;
        } else {
            r_id[s] = -1;
            r_v [s] = -INFINITY;
        }
    }
}

template <int F16>
__global__ void __launch_bounds__(kWave)
dflash_select_kernel(const int32_t* __restrict__ cand, const float* __restrict__ unary,
                     const uint16_t* __restrict__ hp, const int32_t* __restrict__ anchor,
                     const uint16_t* __restrict__ pred, const uint16_t* __restrict__ succ,
                     int32_t* __restrict__ tokens, int steps, int top_k, int rank, int n_vocab,
                     long long anchor_stride)
{
    const int m    = (int)blockIdx.x;
    const int lane = (int)threadIdx.x;
    int32_t prev = anchor[(long long)m * anchor_stride];

    for (int s = 0; s < steps; ++s) {
        const long long row = (long long)m * steps + s;
        const int32_t* c_row = cand  + row * top_k;
        const float*   u_row = unary + row * top_k;
        const uint16_t* h_row = hp ? (hp + row * rank) : nullptr;
        const uint16_t* p_row = (prev >= 0 && prev < n_vocab) ? (pred + (long long)prev * rank) : nullptr;

        Pair best{-INFINITY, -1};
        int32_t best_tok = c_row[0];
        for (int j = 0; j < top_k; ++j) {
            const int32_t tok = c_row[j];
            float dot = 0.0f;
            if (p_row && tok >= 0 && tok < n_vocab) {
                const uint16_t* s_row = succ + (long long)tok * rank;
                for (int r = lane; r < rank; r += kWave) {
                    const float pv = F16 ? f16_to_f32(p_row[r]) : bf16_to_f32(p_row[r]);
                    const float sv = F16 ? f16_to_f32(s_row[r]) : bf16_to_f32(s_row[r]);
                    const float hv = h_row ? (F16 ? f16_to_f32(h_row[r]) : bf16_to_f32(h_row[r])) : 1.0f;
                    dot += pv * sv * hv;
                }
            }
            dot = wave_sum(dot);
            const float score = u_row[j] + dot;
            Pair cur{score, j};
            if (pair_better(cur, best)) {
                best = cur;
                best_tok = tok;
            }
        }
        if (lane == 0) tokens[row] = best_tok;
        prev = best_tok;
    }
}

}  // namespace

extern "C" int cdna_rad_row_topk(const RadArgs* a, RadStream stream)
{
    const RadTensor* X     = cdna_opt(a, 0);
    const RadTensor* Idx   = cdna_opt(a, 1);
    const RadTensor* Val   = cdna_opt(a, 2);
    const RadTensor* Pairs = cdna_opt(a, 3);
    if (!X || !Idx || !Val) return CDNA_NO(RAD_E_INVAL);
    if (Idx->dtype != RAD_I32 || Val->dtype != RAD_F32) return CDNA_NO(RAD_E_DTYPE);
    if (Pairs && Pairs->dtype != RAD_F32) return CDNA_NO(RAD_E_DTYPE);

    int dt = -1;
    if      (X->dtype == RAD_BF16) dt = 0;
    else if (X->dtype == RAD_F16)  dt = 1;
    else if (X->dtype == RAD_F32)  dt = 2;
    else return CDNA_NO(RAD_E_DTYPE);

    const long long N = cdna_geti_or(a, "N", cdna_dim(X, (int)X->rank - 1));
    const long long R = cdna_geti_or(a, "R", cdna_dim(Idx, (int)Idx->rank - 1));
    const long long vocab_off = cdna_geti_or(a, "vocab_off", 0);
    if (N <= 0 || R <= 0 || R > kMaxR) return CDNA_NO(RAD_E_SHAPE);

    long long M = 0, mi = 0, mv = 0;
    const long long x_ld  = cdna_rows_pitch(X, N, &M);
    const long long id_ld = cdna_rows_pitch(Idx, R, &mi);
    const long long v_ld  = cdna_rows_pitch(Val, R, &mv);
    if (x_ld < 0 || id_ld < 0 || v_ld < 0 || M <= 0 || mi != M || mv != M)
        return CDNA_NO(RAD_E_SHAPE);
    if (Pairs && cdna_numel(Pairs) < M * R * 2) return CDNA_NO(RAD_E_SHAPE);

    hipStream_t s = (hipStream_t)(uintptr_t)stream;
    const dim3 grid((unsigned)M), block(kBlock);
    if (dt == 0)
        CDNA_KLAUNCH(CDNA_KNAME((row_topk_kernel<0>)), grid, block, s, cdna_p(X), (int32_t*)cdna_p(Idx), (float*)cdna_p(Val), Pairs ? (float*)cdna_p(Pairs) : nullptr, (int)N, (int)R, (int)vocab_off, x_ld, id_ld, v_ld, R * 2);
    else if (dt == 1)
        CDNA_KLAUNCH(CDNA_KNAME((row_topk_kernel<1>)), grid, block, s, cdna_p(X), (int32_t*)cdna_p(Idx), (float*)cdna_p(Val), Pairs ? (float*)cdna_p(Pairs) : nullptr, (int)N, (int)R, (int)vocab_off, x_ld, id_ld, v_ld, R * 2);
    else
        CDNA_KLAUNCH(CDNA_KNAME((row_topk_kernel<2>)), grid, block, s, cdna_p(X), (int32_t*)cdna_p(Idx), (float*)cdna_p(Val), Pairs ? (float*)cdna_p(Pairs) : nullptr, (int)N, (int)R, (int)vocab_off, x_ld, id_ld, v_ld, R * 2);
    return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
}

extern "C" int cdna_rad_row_topk_merge(const RadArgs* a, RadStream stream)
{
    const RadTensor* G   = cdna_opt(a, 0);
    const RadTensor* Idx = cdna_opt(a, 1);
    const RadTensor* Val = cdna_opt(a, 2);
    if (!G || !Idx || !Val) return CDNA_NO(RAD_E_INVAL);
    if (G->dtype != RAD_F32 || Idx->dtype != RAD_I32 || Val->dtype != RAD_F32)
        return CDNA_NO(RAD_E_DTYPE);

    const long long R = cdna_geti_or(a, "R", cdna_dim(Idx, (int)Idx->rank - 1));
    const long long W = cdna_geti_or(a, "world_size", 1);
    if (R <= 0 || R > kMaxR || W <= 0 || W > 8) return CDNA_NO(RAD_E_SHAPE);

    long long M = 0, mv = 0;
    const long long id_ld = cdna_rows_pitch(Idx, R, &M);
    const long long v_ld  = cdna_rows_pitch(Val, R, &mv);
    if (id_ld < 0 || v_ld < 0 || M <= 0 || mv != M || cdna_numel(G) < M * W * R * 2)
        return CDNA_NO(RAD_E_SHAPE);

    CDNA_KLAUNCH(row_topk_merge_kernel, dim3((unsigned)M), dim3(kWave), (hipStream_t)(uintptr_t)stream,
                 (const float*)cdna_p(G), (int32_t*)cdna_p(Idx), (float*)cdna_p(Val),
                 (int)R, (int)W, W * R * 2, id_ld, v_ld);
    return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
}

extern "C" int cdna_rad_dflash_select(const RadArgs* a, RadStream stream)
{
    const RadTensor* Cand = cdna_opt(a, 0);
    const RadTensor* Un   = cdna_opt(a, 1);
    const RadTensor* Hp   = cdna_opt(a, 2);
    const RadTensor* Anc  = cdna_opt(a, 3);
    const RadTensor* Pred = cdna_opt(a, 4);
    const RadTensor* Succ = cdna_opt(a, 5);
    const RadTensor* Tok  = cdna_opt(a, 6);
    if (!Cand || !Un || !Anc || !Pred || !Succ || !Tok) return CDNA_NO(RAD_E_INVAL);
    if (Cand->dtype != RAD_I32 || Un->dtype != RAD_F32 || Anc->dtype != RAD_I32 || Tok->dtype != RAD_I32)
        return CDNA_NO(RAD_E_DTYPE);
    if (Pred->dtype != Succ->dtype || (Pred->dtype != RAD_BF16 && Pred->dtype != RAD_F16))
        return CDNA_NO(RAD_E_DTYPE);
    if (Hp && Hp->dtype != Pred->dtype) return CDNA_NO(RAD_E_DTYPE);

    const long long M       = cdna_geti_or(a, "M", cdna_dim(Tok, 0));
    const long long steps   = cdna_geti_or(a, "steps", 0);
    const long long top_k   = cdna_geti_or(a, "top_k", 0);
    const long long rank    = cdna_geti_or(a, "rank", 0);
    const long long n_vocab = cdna_geti_or(a, "n_vocab", 0);
    const long long a_str   = cdna_geti_or(a, "anchor_stride", 1);
    if (M <= 0 || steps <= 0 || top_k <= 0 || rank <= 0 || n_vocab <= 0 || a_str <= 0)
        return CDNA_NO(RAD_E_SHAPE);

    hipStream_t s = (hipStream_t)(uintptr_t)stream;
    const dim3 grid((unsigned)M), block(kWave);
    if (Pred->dtype == RAD_BF16)
        CDNA_KLAUNCH(CDNA_KNAME((dflash_select_kernel<0>)), grid, block, s,
                     (const int32_t*)cdna_p(Cand), (const float*)cdna_p(Un),
                     Hp ? (const uint16_t*)cdna_p(Hp) : nullptr, (const int32_t*)cdna_p(Anc),
                     (const uint16_t*)cdna_p(Pred), (const uint16_t*)cdna_p(Succ),
                     (int32_t*)cdna_p(Tok), (int)steps, (int)top_k, (int)rank, (int)n_vocab, a_str);
    else
        CDNA_KLAUNCH(CDNA_KNAME((dflash_select_kernel<1>)), grid, block, s,
                     (const int32_t*)cdna_p(Cand), (const float*)cdna_p(Un),
                     Hp ? (const uint16_t*)cdna_p(Hp) : nullptr, (const int32_t*)cdna_p(Anc),
                     (const uint16_t*)cdna_p(Pred), (const uint16_t*)cdna_p(Succ),
                     (int32_t*)cdna_p(Tok), (int)steps, (int)top_k, (int)rank, (int)n_vocab, a_str);
    return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
}
