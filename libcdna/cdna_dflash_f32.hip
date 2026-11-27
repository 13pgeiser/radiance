/* cdna_dflash_f32.hip -- dflash_select, row_topk, and row_topk_merge for AMD CDNA (Wave64). */

#include <hip/hip_runtime.h>
#include <math.h>
#include <stdint.h>

#include "cdna_plugin.h"
#include "cdna_common.h"
#include "cdna_args.h"
#include "cdna_launch.h"
#include "cdna_topk.h"

namespace {

enum : int {
    kBlock = 256,
    kWaves = kBlock / kWave,
    kMaxR  = 64    /* row_topk_merge's bound (rows: R <= 64, world_size <= 8) */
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

/* Radix select (cdna_topk.h), one 1024-thread block a row: DFlash2's coarse top-32 over a 262K
 * vocabulary took 76-82 ms as R argmax passes. Order as libref's topk_next. */
template <int DT> /* 0 bf16, 1 f16, 2 f32 */
__global__ void __launch_bounds__(cdna_topk::kBlock)
row_topk_kernel(const void* __restrict__ x, int32_t* __restrict__ idx_out,
                float* __restrict__ val_out, float* __restrict__ pairs_out,
                int N, int R, int vocab_off, long long x_ld, long long id_ld,
                long long v_ld, long long p_ld)
{
    __shared__ cdna_topk::Smem S;
    constexpr int B = cdna_topk::kBlock;
    const int m   = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;

    auto ld = [&](int c) -> float {
        if constexpr (DT == 2) return ((const float*)x)[(long long)m * x_ld + c];
        else if constexpr (DT == 1) return f16_to_f32(((const uint16_t*)x)[(long long)m * x_ld + c]);
        else return bf16_to_f32(((const uint16_t*)x)[(long long)m * x_ld + c]);
    };
    auto fe = [&](auto&& f) {
        if constexpr (DT == 2) {
            const float* row = (const float*)x + (long long)m * x_ld;
            const bool vec = ((N & 3) == 0) && ((x_ld & 3) == 0) && ((((uintptr_t)row) & 15) == 0);
            cdna_topk::for_each_f32(row, N, vec, f);
        } else {
            const uint16_t* row = (const uint16_t*)x + (long long)m * x_ld;
            const bool vec = ((N & 7) == 0) && ((x_ld & 7) == 0) && ((((uintptr_t)row) & 15) == 0);
            if (vec) {
                /* 16-byte loads, four in flight a thread. */
                const uint4* r8 = (const uint4*)row;
                const int n8 = N >> 3;
                auto emit = [&](int i, uint4 q) {
                    const uint32_t w[4] = { q.x, q.y, q.z, q.w };
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const uint16_t lo = (uint16_t)(w[j] & 0xffffu), hi = (uint16_t)(w[j] >> 16);
                        f(8 * i + 2 * j,     DT == 1 ? f16_to_f32(lo) : bf16_to_f32(lo));
                        f(8 * i + 2 * j + 1, DT == 1 ? f16_to_f32(hi) : bf16_to_f32(hi));
                    }
                };
                int i = tid;
                for (; i + 3 * B < n8; i += 4 * B) {
                    uint4 q[4];
#pragma unroll
                    for (int u = 0; u < 4; ++u) q[u] = r8[i + u * B];
#pragma unroll
                    for (int u = 0; u < 4; ++u) emit(i + u * B, q[u]);
                }
                for (; i < n8; i += B) emit(i, r8[i]);
            } else {
                for (int c = tid; c < N; c += B) f(c, ld(c));
            }
        }
    };

    const int k = R < N ? R : N;
    cdna_topk::select(S, k, N, fe, ld);
    for (int j = tid; j < R; j += B) {
        const bool ok = j < k;
        const uint64_t e = ok ? S.cand[j] : 0ull;
        const int32_t gid = ok ? (cdna_topk::cand_idx(e) + vocab_off) : -1;
        const float   v   = ok ? cdna_topk::cand_val(e) : -INFINITY;
        idx_out[(long long)m * id_ld + j] = gid;
        val_out[(long long)m * v_ld  + j] = v;
        if (pairs_out) {
            pairs_out[(long long)m * p_ld + 2 * j]     = __int_as_float(gid);
            pairs_out[(long long)m * p_ld + 2 * j + 1] = v;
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
    if (N <= 0 || R <= 0 || R > cdna_topk::kMaxK) return CDNA_NO(RAD_E_SHAPE);

    long long M = 0, mi = 0, mv = 0;
    const long long x_ld  = cdna_rows_pitch(X, N, &M);
    const long long id_ld = cdna_rows_pitch(Idx, R, &mi);
    const long long v_ld  = cdna_rows_pitch(Val, R, &mv);
    if (x_ld < 0 || id_ld < 0 || v_ld < 0 || M <= 0 || mi != M || mv != M)
        return CDNA_NO(RAD_E_SHAPE);
    if (Pairs && cdna_numel(Pairs) < M * R * 2) return CDNA_NO(RAD_E_SHAPE);

    hipStream_t s = (hipStream_t)(uintptr_t)stream;
    const dim3 grid((unsigned)M), block(cdna_topk::kBlock);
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

    const long long steps   = cdna_geti_or(a, "steps", 0);
    const long long top_k   = cdna_geti_or(a, "top_k", 0);
    /* Rows come from `cand` [M * steps, K]; the `M` parameter is only the band's ceiling. */
    const long long band    = cdna_geti_or(a, "M", 0);
    long long M = (steps > 0 && top_k > 0) ? cdna_numel(Cand) / (steps * top_k) : 0;
    if (band > 0 && M > band) M = 0;
    if (M > 0 && (cdna_numel(Un) < M * steps * top_k || cdna_numel(Tok) < M * steps))
        return CDNA_NO(RAD_E_SHAPE);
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

/* ===================================================================== dflash_conv
 *
 * DFlash2's grouped dynamic depthwise convolution (libref's ref_dflash_conv, term for term):
 *   out[t][h] = sum over taps j, j == 0 or t % block_size >= j, of
 *               (base[j][h] + delta[t][j][h / group_size]) * x[t - j][h]
 * in f32 in tap order, stored at the activation dtype. delta is [T, taps, NG] or [T, taps * NG]. */
namespace {
__device__ __forceinline__ float ld_act(const void* p, long long i, int f16)
{
    const uint16_t b = ((const uint16_t*)p)[i];
    return f16 ? (float)__builtin_bit_cast(_Float16, b) : bf16_to_f32(b);
}
__global__ void __launch_bounds__(256)
dflash_conv_kernel(const void* __restrict__ X, const void* __restrict__ D, const void* __restrict__ Bs,
                   void* __restrict__ O, int f16, long long T, long long H, int taps, int group, int bsz,
                   long long x_rs, long long d_rs, long long d_ts, long long d_gs,
                   long long b_rs, long long b_cs, long long o_rs)
{
    const long long i = (long long)blockIdx.x * 256 + threadIdx.x;
    if (i >= T * H) return;
    const long long t = i / H, h = i % H, gi = h / group;
    float acc = 0.0f;
    for (int j = 0; j < taps; ++j) {
        if (j > 0 && t % bsz < j) continue;
        const float c = ld_act(Bs, j * b_rs + h * b_cs, f16) + ld_act(D, t * d_rs + j * d_ts + gi * d_gs, f16);
        const float term = c * ld_act(X, (t - j) * x_rs + h, f16);
        acc = j == 0 ? term : acc + term;
    }
    uint16_t* o = (uint16_t*)O + t * o_rs + h;
    *o = f16 ? __builtin_bit_cast(uint16_t, (_Float16)acc) : f32_to_bf16(acc);
}
}  // namespace

extern "C" int cdna_rad_dflash_conv(const RadArgs* a, RadStream stream)
{
    if (a->n_t < 4) return CDNA_NO(RAD_E_INVAL);
    const RadTensor *x = &a->t[0], *dl = &a->t[1], *bs = &a->t[2], *o = &a->t[3];
    const int taps = (int)cdna_geti_or(a, "taps", 0), group = (int)cdna_geti_or(a, "group_size", 0);
    const long long NG = cdna_geti_or(a, "NG", 0);
    const int bsz = (int)cdna_geti_or(a, "block_size", 0);
    if (taps <= 0 || group <= 0 || NG <= 0 || bsz <= 0) return CDNA_NO(RAD_E_INVAL);
    if (x->data == o->data || x->rank != 2 || o->rank != 2) return CDNA_NO(RAD_E_SHAPE);
    const int f16 = x->dtype == RAD_F16;
    if ((x->dtype != RAD_BF16 && !f16) || o->dtype != x->dtype || dl->dtype != x->dtype || bs->dtype != x->dtype)
        return CDNA_NO(RAD_E_DTYPE);
    const long long T = x->shape[0], H = x->shape[1];
    if (T <= 0 || o->shape[0] != T || o->shape[1] != H || H != NG * group) return CDNA_NO(RAD_E_SHAPE);
    if (x->stride[1] != 1 || o->stride[1] != 1) return CDNA_NO(RAD_E_STRIDE);
    if (rad_tensor_numel(bs) < (long long)taps * H) return CDNA_NO(RAD_E_SHAPE);
    long long d_rs = 0, d_ts = 0, d_gs = 0;
    if (dl->rank == 3) {
        if (dl->shape[0] < T || dl->shape[1] < taps || dl->shape[2] < NG) return CDNA_NO(RAD_E_SHAPE);
        d_rs = dl->stride[0]; d_ts = dl->stride[1]; d_gs = dl->stride[2];
    } else if (dl->rank == 2) {
        if (dl->shape[0] < T || dl->shape[1] < taps * NG) return CDNA_NO(RAD_E_SHAPE);
        d_rs = dl->stride[0]; d_gs = dl->stride[1]; d_ts = NG * d_gs;
    } else {
        return CDNA_NO(RAD_E_SHAPE);
    }
    /* base: row j of H elements (the last dim), as libref's rowoff */
    const long long b_cs = bs->rank >= 1 ? bs->stride[bs->rank - 1] : 1;
    const long long b_rs = (bs->rank >= 2 && bs->shape[bs->rank - 1] == H) ? bs->stride[bs->rank - 2] : H * b_cs;
    const long long tot = T * H;
    CDNA_KLAUNCH(dflash_conv_kernel, dim3((unsigned)((tot + 255) / 256)), dim3(256),
                 (hipStream_t)(uintptr_t)stream, cdna_p(x), cdna_p(dl), cdna_p(bs), cdna_p(o), f16,
                 T, H, taps, group, bsz, x->stride[0], d_rs, d_ts, d_gs, b_rs, b_cs, o->stride[0]);
    return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
}
