/* v20_dflash.hip -- DFlash2 conv, candidate selector, and best-first tree decoding kernels
 * for Vega 20 (MI60, gfx906, strictly wave64, -ffp-contract=off).
 *
 * Exports three RadLaunchFn entry points matching libv20's v20_rad_* convention:
 *   - v20_rad_dflash_conv   : grouped dynamic depthwise conv (taps=2, group_size=16, bf16)
 *   - v20_rad_dflash_select : greedy walk over the candidate lattice (trilinear or bigram)
 *   - v20_rad_dflash_tree   : best-first tree growth over the candidate lattice
 *
 * Architectural notes (gfx906 / wave64):
 *   - Strictly wave64 (kWave == 64); uses v20_common.h wave64 reductions (DPP quad_perm for 1/2,
 *     ds_swizzle for 4/8/16, __shfl_xor(..., 32, 64) for 32). Zero RDNA-only ops.
 *   - v20_rad_dflash_conv: 0 B LDS, 128 threads/block (2 wave64s), 8 bf16 channels/thread via
 *     128-bit vector loads/stores (with unaligned fallback).
 *   - v20_rad_dflash_select: 2,308 B (~2.25 KiB) LDS, 256 threads/block (4 wave64s), 1 block/seq.
 *   - v20_rad_dflash_tree: 27,304 B (~26.66 KiB) LDS (2 workgroups/CU on MI60's 64 KiB LDS),
 *     256 threads/block (4 wave64s), 1 block/seq.
 */

#include "v20_common.h"
#include "v20_args.h"

#include <cmath>
#include <cstdint>
#include <cstring>

namespace {

/* ================================================================== dflash_conv constants & helpers */
constexpr int kDfcThreads = 128;  /* 2 wave64s */
constexpr int kDfcVec     = 8;    /* 8 bf16 channels per thread = 16 bytes */
constexpr int kDfcTaps    = 2;
constexpr int kDfcGroup   = 16;

/* ================================================================== dflash_select / tree constants */
constexpr int kDflThreads = 256;                        /* 4 wave64s */
constexpr int kDflWaves   = kDflThreads / kWave;        /* 4 */
constexpr int kMaxK       = 32;
constexpr int kMaxR       = 512;
constexpr int kMaxN       = 63;
constexpr int kMaxFront   = kMaxN * kMaxK;              /* 2016 */
constexpr int kCpw        = (kMaxK + kDflWaves - 1) / kDflWaves;  /* 8 candidates per wave max */

template <bool ALIGNED16>
__device__ __forceinline__ v20_u32x4 load_bf16x8(const uint16_t* __restrict__ p) {
    if constexpr (ALIGNED16) {
        return *(const __attribute__((address_space(1))) v20_u32x4*)p;
    } else {
        v20_u32x4 r;
        r.x = ldg_u16(p + 0) | (ldg_u16(p + 1) << 16);
        r.y = ldg_u16(p + 2) | (ldg_u16(p + 3) << 16);
        r.z = ldg_u16(p + 4) | (ldg_u16(p + 5) << 16);
        r.w = ldg_u16(p + 6) | (ldg_u16(p + 7) << 16);
        return r;
    }
}

template <bool ALIGNED16>
__device__ __forceinline__ void store_bf16x8(uint16_t* __restrict__ p, v20_u32x4 v) {
    if constexpr (ALIGNED16) {
        *(__attribute__((address_space(1))) v20_u32x4*)p = v;
    } else {
        p[0] = (uint16_t)(v.x & 0xffffu); p[1] = (uint16_t)(v.x >> 16);
        p[2] = (uint16_t)(v.y & 0xffffu); p[3] = (uint16_t)(v.y >> 16);
        p[4] = (uint16_t)(v.z & 0xffffu); p[5] = (uint16_t)(v.z >> 16);
        p[6] = (uint16_t)(v.w & 0xffffu); p[7] = (uint16_t)(v.w >> 16);
    }
}

/* Wave64 butterfly step for (value, index) argmax, breaking ties on smallest non-negative index. */
template <int N>
__device__ __forceinline__ void wave_argmax_step(float& best, int& bix) {
    const float ov = v20_xor_lane<N>(best);
    const int   oi = (int)v20_xor_lane_u32<N>((uint32_t)bix);
    if (ov > best || (ov == best && oi >= 0 && (bix < 0 || oi < bix))) {
        best = ov;
        bix  = oi;
    }
}

/* ================================================================== 1. dflash_conv kernel */

template <bool ALIGNED16>
__global__ __launch_bounds__(kDfcThreads) void v20_dflash_conv_kernel(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ delta,
    const uint16_t* __restrict__ base,
    uint16_t* __restrict__ out,
    int T, int H, int dpitch, int dtap_stride, int vpr, int blockmask)
{
    const int hv = (int)blockIdx.x * kDfcThreads + (int)threadIdx.x;
    if (hv >= vpr) return;

    const size_t off = (size_t)hv * (size_t)kDfcVec;
    const size_t g   = off / (size_t)kDfcGroup;

    const v20_u32x4 b0 = load_bf16x8<ALIGNED16>(base + off);

    for (int t = (int)blockIdx.y; t < T; t += (int)gridDim.y) {
        const uint16_t* __restrict__ xrow = x + (size_t)t * (size_t)H;
        uint16_t*       __restrict__ orow = out + (size_t)t * (size_t)H;
        const uint16_t* __restrict__ drow = delta + (size_t)t * (size_t)dpitch;

        const v20_u32x4 x0 = load_bf16x8<ALIGNED16>(xrow + off);
        const float d0 = bf16_to_f32((uint16_t)ldg_u16(drow + g));

        float acc[8];
        acc[0] = (bf16w_lo(b0.x) + d0) * bf16w_lo(x0.x);
        acc[1] = (bf16w_hi(b0.x) + d0) * bf16w_hi(x0.x);
        acc[2] = (bf16w_lo(b0.y) + d0) * bf16w_lo(x0.y);
        acc[3] = (bf16w_hi(b0.y) + d0) * bf16w_hi(x0.y);
        acc[4] = (bf16w_lo(b0.z) + d0) * bf16w_lo(x0.z);
        acc[5] = (bf16w_hi(b0.z) + d0) * bf16w_hi(x0.z);
        acc[6] = (bf16w_lo(b0.w) + d0) * bf16w_lo(x0.w);
        acc[7] = (bf16w_hi(b0.w) + d0) * bf16w_hi(x0.w);

        if ((t & blockmask) >= 1) {
            const v20_u32x4 x1 = load_bf16x8<ALIGNED16>(xrow - (size_t)H + off);
            const v20_u32x4 b1 = load_bf16x8<ALIGNED16>(base + (size_t)H + off);
            const float d1 = bf16_to_f32((uint16_t)ldg_u16(drow + (size_t)dtap_stride + g));
            acc[0] += (bf16w_lo(b1.x) + d1) * bf16w_lo(x1.x);
            acc[1] += (bf16w_hi(b1.x) + d1) * bf16w_hi(x1.x);
            acc[2] += (bf16w_lo(b1.y) + d1) * bf16w_lo(x1.y);
            acc[3] += (bf16w_hi(b1.y) + d1) * bf16w_hi(x1.y);
            acc[4] += (bf16w_lo(b1.z) + d1) * bf16w_lo(x1.z);
            acc[5] += (bf16w_hi(b1.z) + d1) * bf16w_hi(x1.z);
            acc[6] += (bf16w_lo(b1.w) + d1) * bf16w_lo(x1.w);
            acc[7] += (bf16w_hi(b1.w) + d1) * bf16w_hi(x1.w);
        }

        v20_u32x4 ov;
        ov.x = bf16x2_rne(acc[0], acc[1]);
        ov.y = bf16x2_rne(acc[2], acc[3]);
        ov.z = bf16x2_rne(acc[4], acc[5]);
        ov.w = bf16x2_rne(acc[6], acc[7]);
        store_bf16x8<ALIGNED16>(orow + off, ov);
    }
}

/* ================================================================== 2. dflash_select kernel */

__global__ __launch_bounds__(kDflThreads) void v20_dflash_select_kernel(
    const int32_t*  __restrict__ cand,
    const float*    __restrict__ unary,
    const uint16_t* __restrict__ hp,
    const int32_t*  __restrict__ anchor,
    const uint16_t* __restrict__ pred,
    const uint16_t* __restrict__ succ,
    int32_t*        __restrict__ out,
    int steps, int K, int R, int V,
    int cand_ld, int un_ld, int hp_ld, int out_ld, int anchor_stride)
{
    const int s    = (int)blockIdx.x;
    const int tid  = (int)threadIdx.x;
    const int lane = tid & (kWave - 1);
    const int wave = tid >> 6;

    /* LDS: 2048 + 128 + 128 + 4 = 2308 B */
    __shared__ float   sa[kMaxR];
    __shared__ float   ssc[kMaxK];
    __shared__ int32_t scid[kMaxK];
    __shared__ int32_t spid;

    for (int l = 0; l < steps; ++l) {
        const size_t row = (size_t)s * (size_t)steps + (size_t)l;

        /* Prefetch wave-uniform candidate ids and unary scores while loading pred/hp. */
        int32_t cid[kCpw];
        float   un[kCpw];
#pragma unroll
        for (int i = 0; i < kCpw; ++i) {
            const int c = wave + i * kDflWaves;
            if (c < K) {
                cid[i] = cand[row * (size_t)cand_ld + (size_t)c];
                un[i]  = unary[row * (size_t)un_ld  + (size_t)c];
            }
        }

        const int32_t pid = (l == 0) ? anchor[(size_t)s * (size_t)anchor_stride] : spid;
        const bool pid_ok = (uint32_t)pid < (uint32_t)V;
        const uint16_t* __restrict__ prow = pred + (size_t)(pid_ok ? pid : 0) * (size_t)R;

        if (!pid_ok) {
            for (int r = tid; r < R; r += kDflThreads) sa[r] = 0.0f;
        } else if (hp) {
            const uint16_t* __restrict__ hrow = hp + row * (size_t)hp_ld;
            for (int r = tid; r < R; r += kDflThreads) {
                sa[r] = bf16_to_f32((uint16_t)ldg_u16(prow + r)) *
                        bf16_to_f32((uint16_t)ldg_u16(hrow + r));
            }
        } else {
            for (int r = tid; r < R; r += kDflThreads) {
                sa[r] = bf16_to_f32((uint16_t)ldg_u16(prow + r));
            }
        }
        __syncthreads();

        /* One wave64 per candidate; works for any 1 <= R <= 512. Both c and cid[i] are wave-uniform. */
#pragma unroll
        for (int i = 0; i < kCpw; ++i) {
            const int c = wave + i * kDflWaves;
            if (c < K) {
                const bool ok = (uint32_t)cid[i] < (uint32_t)V;
                float acc = 0.0f;
                if (ok) {
                    const uint16_t* __restrict__ srow = succ + (size_t)cid[i] * (size_t)R;
#pragma unroll 8
                    for (int r = lane; r < R; r += kWave) {
                        acc += sa[r] * bf16_to_f32((uint16_t)ldg_u16(srow + r));
                    }
                    acc = wave_sum(acc);
                }
                if (lane == 0) {
                    ssc[c]  = acc + un[i];
                    scid[c] = cid[i];
                }
            }
        }
        __syncthreads();

        /* Strict '>' tie-break -> lower c; seeded at -INFINITY matching libref. */
        if (tid == 0) {
            int   best = 0;
            float bv   = -INFINITY;
            for (int c = 0; c < K; ++c) {
                if (ssc[c] > bv) {
                    bv   = ssc[c];
                    best = c;
                }
            }
            const int32_t tok = scid[best];
            spid = tok;
            out[(size_t)s * (size_t)out_ld + (size_t)l] = tok;
        }
        __syncthreads();
    }
}

/* ================================================================== 3. dflash_tree kernel */

__device__ __forceinline__ void dflash_tree_expand(
    int n, int s, int tid, int lane, int wave,
    const int32_t*  __restrict__ cand,
    const float*    __restrict__ unary,
    const uint16_t* __restrict__ hp,
    const uint16_t* __restrict__ pred,
    const uint16_t* __restrict__ succ,
    int steps, int K, int R, int V, float temp,
    int cand_ld, int un_ld, int hp_ld,
    float*   __restrict__ sa,
    float*   __restrict__ ssc,
    int32_t* __restrict__ scid,
    float*   __restrict__ f_lp,
    int32_t* __restrict__ f_tok,
    int16_t* __restrict__ f_par,
    int16_t* __restrict__ f_l,
    int32_t&              n_front,
    const int32_t* __restrict__ n_tok,
    const int32_t* __restrict__ n_l,
    const float*   __restrict__ n_lp)
{
    const int l = n_l[n] + 1;
    if (l >= steps) return;

    const size_t row   = (size_t)s * (size_t)steps + (size_t)l;
    const int32_t pid  = n_tok[n];
    const bool pid_ok  = (uint32_t)pid < (uint32_t)V;
    const uint16_t* __restrict__ prow = pred + (size_t)(pid_ok ? pid : 0) * (size_t)R;

    if (!pid_ok) {
        for (int r = tid; r < R; r += kDflThreads) sa[r] = 0.0f;
    } else if (hp) {
        const uint16_t* __restrict__ hrow = hp + row * (size_t)hp_ld;
        for (int r = tid; r < R; r += kDflThreads) {
            sa[r] = bf16_to_f32((uint16_t)ldg_u16(prow + r)) *
                    bf16_to_f32((uint16_t)ldg_u16(hrow + r));
        }
    } else {
        for (int r = tid; r < R; r += kDflThreads) {
            sa[r] = bf16_to_f32((uint16_t)ldg_u16(prow + r));
        }
    }
    __syncthreads();

#pragma unroll
    for (int i = 0; i < kCpw; ++i) {
        const int c = wave + i * kDflWaves;
        if (c < K) {
            const int32_t cid = cand[row * (size_t)cand_ld + (size_t)c];
            const bool ok = (uint32_t)cid < (uint32_t)V;
            float acc = 0.0f;
            if (ok) {
                const uint16_t* __restrict__ srow = succ + (size_t)cid * (size_t)R;
#pragma unroll 8
                for (int r = lane; r < R; r += kWave) {
                    acc += sa[r] * bf16_to_f32((uint16_t)ldg_u16(srow + r));
                }
                acc = wave_sum(acc);
            }
            if (lane == 0) {
                ssc[c]  = ok ? ((acc + unary[row * (size_t)un_ld + (size_t)c]) / temp) : -INFINITY;
                scid[c] = cid;
            }
        }
    }
    __syncthreads();

    /* log_softmax over valid candidates and frontier push in ascending c order. */
    if (tid == 0) {
        float mx = -INFINITY;
        for (int c = 0; c < K; ++c) {
            if (ssc[c] > mx) mx = ssc[c];
        }
        if (mx > -INFINITY) {
            float sum = 0.0f;
            for (int c = 0; c < K; ++c) {
                if (ssc[c] > -INFINITY) sum += expf(ssc[c] - mx);
            }
            const float lse = mx + logf(sum);
            int f = n_front;
            for (int c = 0; c < K && f < kMaxFront; ++c) {
                if (!(ssc[c] > -INFINITY)) continue;
                f_lp[f]  = n_lp[n] + (ssc[c] - lse);
                f_tok[f] = scid[c];
                f_par[f] = (int16_t)n;
                f_l[f]   = (int16_t)l;
                ++f;
            }
            n_front = f;
        }
    }
    __syncthreads();
}

__global__ __launch_bounds__(kDflThreads) void v20_dflash_tree_kernel(
    const int32_t*  __restrict__ cand,
    const float*    __restrict__ unary,
    const uint16_t* __restrict__ hp,
    const int32_t*  __restrict__ anchor,
    const uint16_t* __restrict__ pred,
    const uint16_t* __restrict__ succ,
    int32_t*        __restrict__ tok_out,
    int32_t*        __restrict__ par_out,
    int steps, int K, int R, int V, int N, float temp,
    int cand_ld, int un_ld, int hp_ld, int out_ld, int par_ld, int anchor_stride)
{
    const int s    = (int)blockIdx.x;
    const int tid  = (int)threadIdx.x;
    const int lane = tid & (kWave - 1);
    const int wave = tid >> 6;

    /* LDS: 2048 + 128 + 128 + 8064 + 8064 + 4032 + 4032 + 4 + 256*3 + 16*2 + 4 = 27304 B (~26.66 KiB) */
    __shared__ float   sa[kMaxR];
    __shared__ float   ssc[kMaxK];
    __shared__ int32_t scid[kMaxK];
    __shared__ float   f_lp[kMaxFront];
    __shared__ int32_t f_tok[kMaxFront];
    __shared__ int16_t f_par[kMaxFront];
    __shared__ int16_t f_l[kMaxFront];
    __shared__ int32_t n_front;
    __shared__ int32_t n_tok[kMaxN + 1];
    __shared__ int32_t n_l[kMaxN + 1];
    __shared__ float   n_lp[kMaxN + 1];
    __shared__ float   r_lp[kDflWaves];
    __shared__ int32_t r_ix[kDflWaves];
    __shared__ int32_t take;

    if (tid == 0) {
        n_tok[0] = anchor[(size_t)s * (size_t)anchor_stride];
        n_l[0]   = -1;
        n_lp[0]  = 0.0f;
        n_front  = 0;
    }
    __syncthreads();

    dflash_tree_expand(0, s, tid, lane, wave,
                       cand, unary, hp, pred, succ,
                       steps, K, R, V, temp, cand_ld, un_ld, hp_ld,
                       sa, ssc, scid, f_lp, f_tok, f_par, f_l, n_front,
                       n_tok, n_l, n_lp);

    for (int j = 1; j <= N; ++j) {
        /* Frontier scan: ascending f so strict '>' preserves earliest frontier entry on ties. */
        float best = -INFINITY;
        int   bix  = -1;
        const int nf = n_front;
        for (int f = tid; f < nf; f += kDflThreads) {
            const float v = f_lp[f];
            if (v > best) {
                best = v;
                bix  = f;
            }
        }

        /* Wave64 argmax butterfly (32..1), tie-break on smallest frontier index f. */
        wave_argmax_step<32>(best, bix);
        wave_argmax_step<16>(best, bix);
        wave_argmax_step<8>(best, bix);
        wave_argmax_step<4>(best, bix);
        wave_argmax_step<2>(best, bix);
        wave_argmax_step<1>(best, bix);

        if (lane == 0) {
            r_lp[wave] = best;
            r_ix[wave] = bix;
        }
        __syncthreads();

        if (tid == 0) {
            float b  = -INFINITY;
            int   bi = -1;
            for (int w = 0; w < kDflWaves; ++w) {
                if (r_lp[w] > b || (r_lp[w] == b && r_ix[w] >= 0 && (bi < 0 || r_ix[w] < bi))) {
                    b  = r_lp[w];
                    bi = r_ix[w];
                }
            }

            int32_t t, p, l;
            float   lp;
            if (bi < 0 || !(b > -INFINITY)) {
                /* Dry frontier: pad {tok = 0, parent = j - 1} and do not expand. */
                t  = 0;
                p  = j - 1;
                l  = steps;
                lp = -INFINITY;
                take = 0;
            } else {
                t  = f_tok[bi];
                p  = f_par[bi];
                l  = f_l[bi];
                lp = f_lp[bi];
                f_lp[bi] = -INFINITY;
                take = 1;
            }
            n_tok[j] = t;
            n_l[j]   = l;
            n_lp[j]  = lp;
            tok_out[(size_t)s * (size_t)out_ld + (size_t)(j - 1)] = t;
            par_out[(size_t)s * (size_t)par_ld + (size_t)(j - 1)] = p;
        }
        __syncthreads();

        if (take && j < N) {
            dflash_tree_expand(j, s, tid, lane, wave,
                               cand, unary, hp, pred, succ,
                               steps, K, R, V, temp, cand_ld, un_ld, hp_ld,
                               sa, ssc, scid, f_lp, f_tok, f_par, f_l, n_front,
                               n_tok, n_l, n_lp);
        }
    }
}

/* ================================================================== host validation helpers */

/* Validate a rank-2 [>= rows, >= width] plane with unit inner stride and return its row pitch. */
static inline long long df_plane(const RadTensor* t, uint32_t dtype, long long width, long long rows) {
    if (!t || !t->data || t->rank != 2) return -1;
    if (t->dtype != dtype) return -1;
    if (t->shape[0] < rows || t->shape[1] < width) return -1;
    if (t->shape[1] > 1 && t->stride[1] != 1) return -1;
    const long long pitch = t->stride[0];
    if (pitch < 0 || (rows > 1 && pitch < width)) return -1;
    if (pitch > 0x7fffffffLL) return -1;
    return pitch;
}

}  /* namespace */

/* ================================================================== exported RadLaunchFn entries */

extern "C" int v20_rad_dflash_conv(const RadArgs* a, RadStream stream) {
    if (!a) return V20_NO(RAD_E_INVAL);
    const char* dt = v20_gets(a, "dtype");
    if (dt && std::strcmp(dt, "bf16") != 0) return V20_NO(RAD_E_DTYPE);

    const RadTensor* x  = v20_opt(a, 0);
    const RadTensor* d  = v20_opt(a, 1);
    const RadTensor* bs = v20_opt(a, 2);
    const RadTensor* o  = v20_opt(a, 3);
    if (!v20_has(x) || !v20_has(d) || !v20_has(bs) || !v20_has(o)) return V20_NO(RAD_E_INVAL);
    if (!v20_is_bf16(x) || !v20_is_bf16(d) || !v20_is_bf16(bs) || !v20_is_bf16(o))
        return V20_NO(RAD_E_DTYPE);

    /* Reject aliasing: tap 1 of row t reads x[t - 1]. */
    if (x->data == o->data) return V20_NO(RAD_E_INVAL);

    if (x->rank != 2 || o->rank != 2) return V20_NO(RAD_E_SHAPE);
    if (!v20_contig(x) || !v20_contig(o) || !v20_contig(bs)) return V20_NO(RAD_E_STRIDE);

    /* Read actual T from x->shape[0], not band ceiling param T. */
    const long long T = x->shape[0];
    const long long H = x->shape[1];
    if (T <= 0 || T > 0x7fffffffLL || H <= 0 || H > 0x7fffffffLL) return V20_NO(RAD_E_SHAPE);
    if (o->shape[0] != T || o->shape[1] != H) return V20_NO(RAD_E_SHAPE);

    const long long taps  = v20_geti_or(a, "taps", kDfcTaps);
    const long long group = v20_geti_or(a, "group_size", kDfcGroup);
    const long long NG    = v20_geti_or(a, "NG", group > 0 ? H / group : 0);
    const long long bsz   = v20_geti_or(a, "block_size", 0);
    if (taps != kDfcTaps || group != kDfcGroup) return V20_NO(RAD_E_SHAPE);
    if (NG <= 0 || H != NG * group || (H % kDfcGroup) != 0) return V20_NO(RAD_E_SHAPE);
    if (bsz < 1 || bsz > 0x7fffffffLL || (bsz & (bsz - 1)) != 0) return V20_NO(RAD_E_INVAL);
    if (v20_numel(bs) < taps * H) return V20_NO(RAD_E_SHAPE);

    /* delta: pitched [>= T, >= taps*NG] (rank 2) or [>= T, >= taps, >= NG] (rank 3). */
    long long dpitch      = -1;
    long long dtap_stride = -1;
    if (d->rank == 2) {
        if (d->shape[0] < T || d->shape[1] < taps * NG) return V20_NO(RAD_E_SHAPE);
        if (d->shape[1] > 1 && d->stride[1] != 1) return V20_NO(RAD_E_STRIDE);
        dpitch      = d->stride[0];
        dtap_stride = NG;
    } else if (d->rank == 3) {
        if (d->shape[0] < T || d->shape[1] < taps || d->shape[2] < NG) return V20_NO(RAD_E_SHAPE);
        if (d->shape[2] > 1 && d->stride[2] != 1) return V20_NO(RAD_E_STRIDE);
        dpitch      = d->stride[0];
        dtap_stride = d->stride[1];
        if (dtap_stride < NG) return V20_NO(RAD_E_STRIDE);
    } else {
        return V20_NO(RAD_E_SHAPE);
    }
    if (dpitch < 0 || (T > 1 && dpitch < (taps - 1) * dtap_stride + NG))
        return V20_NO(RAD_E_STRIDE);
    if (dpitch > 0x7fffffffLL || dtap_stride > 0x7fffffffLL)
        return V20_NO(RAD_E_STRIDE);

    const int vpr    = (int)(H / kDfcVec);
    const unsigned gx = (unsigned)((vpr + kDfcThreads - 1) / kDfcThreads);
    const unsigned gy = (unsigned)(T > 65535LL ? 65535LL : T);
    const dim3 grid(gx, gy);
    const dim3 blk(kDfcThreads);
    const hipStream_t st = (hipStream_t)stream;

    const bool aligned16 = v20_aligned(x->data, 16) &&
                           v20_aligned(bs->data, 16) &&
                           v20_aligned(o->data, 16);
    if (aligned16) {
        v20_dflash_conv_kernel<true><<<grid, blk, 0, st>>>(
            (const uint16_t*)x->data, (const uint16_t*)d->data,
            (const uint16_t*)bs->data, (uint16_t*)o->data,
            (int)T, (int)H, (int)dpitch, (int)dtap_stride, vpr, (int)(bsz - 1));
    } else {
        v20_dflash_conv_kernel<false><<<grid, blk, 0, st>>>(
            (const uint16_t*)x->data, (const uint16_t*)d->data,
            (const uint16_t*)bs->data, (uint16_t*)o->data,
            (int)T, (int)H, (int)dpitch, (int)dtap_stride, vpr, (int)(bsz - 1));
    }
    return hipGetLastError() == hipSuccess ? RAD_OK : V20_NO(RAD_E_DEVICE);
}

extern "C" int v20_rad_dflash_select(const RadArgs* a, RadStream stream) {
    if (!a) return V20_NO(RAD_E_INVAL);
    const char* dt = v20_gets(a, "dtype");
    if (dt && std::strcmp(dt, "bf16") != 0) return V20_NO(RAD_E_DTYPE);

    const RadTensor* cand = v20_opt(a, 0);
    const RadTensor* un   = v20_opt(a, 1);
    const RadTensor* hp   = v20_opt(a, 2);  /* optional: null or null data => all 1.0f */
    const RadTensor* anc  = v20_opt(a, 3);
    const RadTensor* pr   = v20_opt(a, 4);
    const RadTensor* sc   = v20_opt(a, 5);
    const RadTensor* out  = v20_opt(a, 6);
    if (!v20_has(cand) || !v20_has(un) || !v20_has(anc) ||
        !v20_has(pr)   || !v20_has(sc) || !v20_has(out))
        return V20_NO(RAD_E_INVAL);

    if (out->rank != 2) return V20_NO(RAD_E_SHAPE);
    /* Read actual M from tokens->shape[0], not band ceiling param M. */
    const long long M     = out->shape[0];
    const long long steps = v20_geti_or(a, "steps", 0);
    const long long K     = v20_geti_or(a, "top_k", 0);
    const long long R     = v20_geti_or(a, "rank", 0);
    const long long V     = v20_geti_or(a, "n_vocab", 0);
    if (M <= 0 || M > 0x7fffffffLL || steps <= 0 || steps > 0x7fffffffLL ||
        K <= 0 || K > kMaxK || R <= 0 || R > kMaxR || V <= 0 || V > 0x7fffffffLL)
        return V20_NO(RAD_E_SHAPE);

    const long long rows    = M * steps;
    const long long cand_ld = df_plane(cand, RAD_I32, K, rows);
    const long long un_ld   = df_plane(un,   RAD_F32, K, rows);
    const long long out_ld  = df_plane(out,  RAD_I32, steps, M);
    const bool      has_hp  = v20_has(hp);
    const long long hp_ld   = has_hp ? df_plane(hp, RAD_BF16, R, rows) : 0;
    if (cand_ld < 0 || un_ld < 0 || hp_ld < 0 || out_ld < 0) return V20_NO(RAD_E_SHAPE);

    if (!v20_is_bf16(pr) || !v20_is_bf16(sc)) return V20_NO(RAD_E_DTYPE);
    if (!v20_contig(pr) || !v20_contig(sc)) return V20_NO(RAD_E_STRIDE);
    if (v20_numel(pr) < V * R || v20_numel(sc) < V * R) return V20_NO(RAD_E_SHAPE);

    const long long astr = v20_geti_or(a, "anchor_stride", 1);
    if (anc->dtype != RAD_I32 && anc->dtype != RAD_U32) return V20_NO(RAD_E_DTYPE);
    if (astr < 1 || astr > 0x7fffffffLL || !v20_contig(anc)) return V20_NO(RAD_E_SHAPE);
    if (v20_numel(anc) < (M - 1) * astr + 1) return V20_NO(RAD_E_SHAPE);

    v20_dflash_select_kernel<<<dim3((unsigned)M), dim3(kDflThreads), 0, (hipStream_t)stream>>>(
        (const int32_t*)cand->data,
        (const float*)un->data,
        has_hp ? (const uint16_t*)hp->data : nullptr,
        (const int32_t*)anc->data,
        (const uint16_t*)pr->data,
        (const uint16_t*)sc->data,
        (int32_t*)out->data,
        (int)steps, (int)K, (int)R, (int)V,
        (int)cand_ld, (int)un_ld, (int)hp_ld, (int)out_ld, (int)astr);
    return hipGetLastError() == hipSuccess ? RAD_OK : V20_NO(RAD_E_DEVICE);
}

extern "C" int v20_rad_dflash_tree(const RadArgs* a, RadStream stream) {
    if (!a) return V20_NO(RAD_E_INVAL);
    const char* dt = v20_gets(a, "dtype");
    if (dt && std::strcmp(dt, "bf16") != 0) return V20_NO(RAD_E_DTYPE);

    const RadTensor* cand = v20_opt(a, 0);
    const RadTensor* un   = v20_opt(a, 1);
    const RadTensor* hp   = v20_opt(a, 2);  /* optional: null or null data => all 1.0f */
    const RadTensor* anc  = v20_opt(a, 3);
    const RadTensor* pr   = v20_opt(a, 4);
    const RadTensor* sc   = v20_opt(a, 5);
    const RadTensor* tok  = v20_opt(a, 6);
    const RadTensor* par  = v20_opt(a, 7);
    if (!v20_has(cand) || !v20_has(un) || !v20_has(anc) ||
        !v20_has(pr)   || !v20_has(sc) || !v20_has(tok) || !v20_has(par))
        return V20_NO(RAD_E_INVAL);
    if (tok->data == par->data) return V20_NO(RAD_E_INVAL);

    if (tok->rank != 2 || par->rank != 2) return V20_NO(RAD_E_SHAPE);
    /* Read actual M from tokens->shape[0], not band ceiling param M. */
    const long long M     = tok->shape[0];
    const long long steps = v20_geti_or(a, "steps", 0);
    const long long K     = v20_geti_or(a, "top_k", 0);
    const long long R     = v20_geti_or(a, "rank", 0);
    const long long V     = v20_geti_or(a, "n_vocab", 0);
    const long long N     = v20_geti_or(a, "nodes", steps);
    const double    temp  = v20_getf(a, "temp", 1.0);
    const float     tempf = (float)temp;
    if (M <= 0 || M > 0x7fffffffLL || steps <= 0 || steps > kMaxN ||
        N <= 0 || N > kMaxN || K <= 0 || K > kMaxK || R <= 0 || R > kMaxR ||
        V <= 0 || V > 0x7fffffffLL || !(temp > 0.0) || !(tempf > 0.0f) || !std::isfinite(tempf))
        return V20_NO(RAD_E_SHAPE);

    const long long rows    = M * steps;
    const long long cand_ld = df_plane(cand, RAD_I32, K, rows);
    const long long un_ld   = df_plane(un,   RAD_F32, K, rows);
    const long long out_ld  = df_plane(tok,  RAD_I32, N, M);
    const long long par_ld  = df_plane(par,  RAD_I32, N, M);
    const bool      has_hp  = v20_has(hp);
    const long long hp_ld   = has_hp ? df_plane(hp, RAD_BF16, R, rows) : 0;
    if (cand_ld < 0 || un_ld < 0 || hp_ld < 0 || out_ld < 0 || par_ld < 0)
        return V20_NO(RAD_E_SHAPE);

    if (!v20_is_bf16(pr) || !v20_is_bf16(sc)) return V20_NO(RAD_E_DTYPE);
    if (!v20_contig(pr) || !v20_contig(sc)) return V20_NO(RAD_E_STRIDE);
    if (v20_numel(pr) < V * R || v20_numel(sc) < V * R) return V20_NO(RAD_E_SHAPE);

    const long long astr = v20_geti_or(a, "anchor_stride", 1);
    if (anc->dtype != RAD_I32 && anc->dtype != RAD_U32) return V20_NO(RAD_E_DTYPE);
    if (astr < 1 || astr > 0x7fffffffLL || !v20_contig(anc)) return V20_NO(RAD_E_SHAPE);
    if (v20_numel(anc) < (M - 1) * astr + 1) return V20_NO(RAD_E_SHAPE);

    v20_dflash_tree_kernel<<<dim3((unsigned)M), dim3(kDflThreads), 0, (hipStream_t)stream>>>(
        (const int32_t*)cand->data,
        (const float*)un->data,
        has_hp ? (const uint16_t*)hp->data : nullptr,
        (const int32_t*)anc->data,
        (const uint16_t*)pr->data,
        (const uint16_t*)sc->data,
        (int32_t*)tok->data,
        (int32_t*)par->data,
        (int)steps, (int)K, (int)R, (int)V, (int)N, tempf,
        (int)cand_ld, (int)un_ld, (int)hp_ld, (int)out_ld, (int)par_ld, (int)astr);
    return hipGetLastError() == hipSuccess ? RAD_OK : V20_NO(RAD_E_DEVICE);
}
