/* cdna_gdn_conv.hip -- the gated-delta-net depthwise causal convolution for AMD CDNA1 (gfx908,
 * Instinct MI100, Wave64): the prefill preamble (gdn_conv_prep) and the decode update against the
 * rolling speculative window (gdn_conv_update).
 *
 * Semantics are libref/ref_gdn.cpp's (docs/OPS.md, "Linear attention"). The fused row `x` is
 * [q | k | v (| a | b)], conv_dim = 2*Hg*K + H*V convolved channels; q, k are [T, Hg, K] and v is
 * [T, H, V]; w is [conv_dim, 4]; the conv state is [n_slots, conv_dim, state_len], read at its own
 * strides.
 *
 * Layout: one wave64 per 128-channel head unit (units = 2*Hg + H), two channels per lane, so a
 * lane's loads and stores are one 4-byte bf16 pair and a q/k head's l2 norm is a barrier-free wave
 * reduction. Channel groups are counted in heads, so a wave never straddles the q/k/v boundaries.
 *
 * gdn_conv_prep: the grid is (sequence, 16-token block) x (head-unit group); the first block of
 * a sequence reads the conv state's history and rewrites the state from the sequence's last three
 * inputs (read-before-write in the same lane), the later blocks read three tokens of halo from
 * `x`. The workgroups that start each 64-token chunk also compute the chunk's gate
 * g = -exp(A_log) softplus(a + dt_bias) with its per-chunk cumsum (an inclusive scan over the 64
 * lanes, one token a lane, since the chunk is the wave width) and beta = sigmoid(b). The conv output is rounded to bf16 before the l2 norm,
 * as the reference does.
 *
 * gdn_conv_update: one workgroup per (sequence, head-unit group). The window is read at
 * num_accepted - 1 and rewritten shifted down by one: the tail of the history read, then every
 * input of the step. A sequence whose read window or rewrite would leave the state, or whose
 * slot is negative, is skipped on the device (libref refuses the whole call on the host).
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

enum : int {
    kGcHd    = 128,          /* channels per head unit (head_k == head_v) */
    kGcDpl   = kGcHd / kWave, /* channels per lane */
    kGcW     = 4,            /* conv width */
    kGcSt    = kGcW - 1,     /* history taps */
    kGcChunk = 64,           /* the gate cumsum's chunk == the wave */
    kGcTB    = 16,           /* prefill tokens per workgroup (a quarter chunk) */
    kGcMaxT  = 8,            /* decode tokens preloaded into registers */
};
static_assert(kGcDpl == 2, "the lane layout loads one bf16 pair per access");

/* silu with v_exp and v_rcp, about an f32 ulp each against bf16's 2^-8 quantum. The prefill path
 * rounds this to bf16 and then normalises, so a last-bit difference in the f32 can move the
 * stored value by two bf16 ulps where libref's double-precision exp rounds the other way; it does
 * so for about one element in a million (the harness counts them). */
__device__ __forceinline__ float gc_silu_fast(float z)
{
    return z * __builtin_amdgcn_rcpf(1.0f + __expf(-z));
}

__device__ __forceinline__ float gc_softplus(float x, float thr)
{
    if (x > thr) return x;
    return x > 0.0f ? x + log1pf(expf(-x)) : log1pf(expf(x));
}

/* a / b / bias operands of either dtype: f32 when `f32` is set, else bf16. */
__device__ __forceinline__ float gc_ld(const void* p, long long i, int f32)
{
    return f32 ? ((const float*)p)[i] : bf16_to_f32(((const uint16_t*)p)[i]);
}

__device__ __forceinline__ float lo_f(uint32_t u) { return bf16_to_f32((uint16_t)(u & 0xffffu)); }
__device__ __forceinline__ float hi_f(uint32_t u) { return bf16_to_f32((uint16_t)(u >> 16)); }
__device__ __forceinline__ uint32_t pack_bf(float a, float b)
{
    return (uint32_t)f32_to_bf16(a) | ((uint32_t)f32_to_bf16(b) << 16);
}

/* A lane's two channels' four taps each, one 16-byte (bf16) or two 16-byte (f32) loads; the
 * host checks the weight's 16-byte alignment. */
template <typename WT>
__device__ __forceinline__ void gc_taps(const WT* __restrict__ wgt, int d0, const void* bias,
                                        int bias_f32, float (&wt)[kGcW][kGcDpl], float (&bs)[kGcDpl])
{
    static_assert(kGcW == 4 && kGcDpl == 2, "tap layout");
    if constexpr (sizeof(WT) == 2) {
        const uint4 r = *(const uint4*)(wgt + (long long)d0 * kGcW);
        const uint32_t u[4] = { r.x, r.y, r.z, r.w };
#pragma unroll
        for (int c = 0; c < kGcDpl; ++c) {
            wt[0][c] = lo_f(u[2 * c]);     wt[1][c] = hi_f(u[2 * c]);
            wt[2][c] = lo_f(u[2 * c + 1]); wt[3][c] = hi_f(u[2 * c + 1]);
        }
    } else {
#pragma unroll
        for (int c = 0; c < kGcDpl; ++c) {
            const float4 r = *(const float4*)(wgt + (long long)(d0 + c) * kGcW);
            wt[0][c] = r.x; wt[1][c] = r.y; wt[2][c] = r.z; wt[3][c] = r.w;
        }
    }
#pragma unroll
    for (int c = 0; c < kGcDpl; ++c) bs[c] = bias ? gc_ld(bias, d0 + c, bias_f32) : 0.0f;
}

/* Output addressing for one head unit: q/k/v element (t, h, d) at t*tok + h*head + d. */
struct GcOut {
    uint16_t* p;
    long long tok, head;
};

/* ============================================================================ gdn_conv_prep */

template <int HPB, typename WT>
__global__ void __launch_bounds__(HPB * kWave)
gdn_conv_prep_kernel(const uint16_t* __restrict__ x, long long xpitch,
                     const WT* __restrict__ wgt, const void* __restrict__ bias, int bias_f32,
                     uint16_t* cstate, long long cs_seq, long long cs_dim, long long cs_tok,
                     const int* __restrict__ cache_idx, long long ci_stride,
                     const void* __restrict__ has_init, int hi_bytes, long long hi_stride,
                     const void* __restrict__ av, long long a_tok, long long a_col,
                     const void* __restrict__ bv, long long b_tok, long long b_col, int ab_f32,
                     const float* __restrict__ A_log, const float* __restrict__ dt_bias,
                     GcOut oq, GcOut ok, GcOut ov,
                     float* __restrict__ go, long long g_tok, long long g_col,
                     float* __restrict__ beta, long long be_tok, long long be_col,
                     const int* __restrict__ cu, int N, int Tcap, int H, int Hg,
                     float sp_thr, float l2eps)
{
    const int lane = (int)threadIdx.x & (kWave - 1);
    const int warp = (int)threadIdx.x / kWave;

    /* Flat block id -> (sequence, kGcTB-token block); the grid is an upper bound. The wave reads
     * cu 64 sequences at a time (one a lane) and finds the block's sequence with a prefix sum and
     * a ballot, rather than a serial walk whose loads would each wait on the last. */
    int n = -1, t0 = 0, bos = 0, rows = 0, slen = 0;
    {
        const int want = (int)blockIdx.x;
        int acc = 0;
        for (int base = 0; base < N; base += kWave) {
            const int i = base + lane;
            int b = 0, e = 0;
            if (i < N) { b = cu[i]; e = min(cu[i + 1], Tcap); }
            const int nc = e > b ? (e - b + kGcTB - 1) / kGcTB : 0;
            int incl = nc;
#pragma unroll
            for (int d = 1; d < kWave; d <<= 1) {
                const int o = __shfl_up(incl, d, kWave);
                if (lane >= d) incl += o;
            }
            const int total = __shfl(incl, kWave - 1, kWave);
            if (want < acc + total) {
                const unsigned long long hit = __ballot(acc + incl > want);
                const int src = __ffsll((long long)hit) - 1;
                const int sb = __shfl(b, src, kWave), se = __shfl(e, src, kWave);
                const int sx = __shfl(incl - nc, src, kWave);
                n = base + src; bos = sb; slen = se - sb; t0 = (want - acc - sx) * kGcTB;
                rows = min(kGcTB, slen - t0);
                break;
            }
            acc += total;
        }
        if (n < 0) return;
    }
    const bool first = (t0 == 0);

    /* ---- the gate, on the workgroups that start each 64-token chunk, the value heads spread
     * over their waves: one token a lane, a 64-lane inclusive scan ---------------------------- */
    if ((t0 % kGcChunk) == 0) {
        const int grows = min(kGcChunk, slen - t0);
        const long long tok = (long long)bos + t0 + lane;
        const int gstride = HPB * (int)gridDim.y;
        for (int hv = (int)blockIdx.y * HPB + warp; hv < H; hv += gstride) {
            const float ea  = A_log ? expf(A_log[hv]) : 1.0f;
            const float dtb = dt_bias ? dt_bias[hv] : 0.0f;
            float g = 0.0f, bb = 0.0f;
            if (lane < grows) {
                g  = -ea * gc_softplus(gc_ld(av, tok * a_tok + hv * a_col, ab_f32) + dtb, sp_thr);
                bb = gc_ld(bv, tok * b_tok + hv * b_col, ab_f32);
            }
            float p = g;
#pragma unroll
            for (int d = 1; d < kWave; d <<= 1) {
                const float o = __shfl_up(p, d, kWave);
                if (lane >= d) p += o;
            }
            if (lane < grows) {
                go[tok * g_tok + hv * g_col]      = p;
                beta[tok * be_tok + hv * be_col]  = 1.0f / (1.0f + expf(-bb));
            }
        }
    }

    /* ---- the convolution ------------------------------------------------------------------- */
    const int units = 2 * Hg + H;
    const int unit  = (int)blockIdx.y * HPB + warp;
    if (unit >= units) return;
    const int d0 = unit * kGcHd + lane * kGcDpl;

    float wt[kGcW][kGcDpl], bs[kGcDpl];
    gc_taps<WT>(wgt, d0, bias, bias_f32, wt, bs);

    const int slot = cache_idx ? cache_idx[(long long)n * ci_stride] : n;
    bool warm = true;
    if (has_init) {
        const long long hi = (long long)n * hi_stride;
        warm = hi_bytes == 4 ? ((const int*)has_init)[hi] != 0
                             : ((const unsigned char*)has_init)[hi] != 0;
    }
    uint16_t* sp = (cstate && slot >= 0)
                 ? cstate + (long long)slot * cs_seq + (long long)d0 * cs_dim : nullptr;

    /* win[i] holds x[t - 3 + i]: from the previous tokens, or the state at the first chunk. */
    float win[kGcW][kGcDpl];
    const uint16_t* xr0 = x + (long long)bos * xpitch + d0;
#pragma unroll
    for (int i = 0; i < kGcSt; ++i) {
        const int src = t0 - kGcSt + i;
        if (src >= 0) {
            const uint32_t u = *(const uint32_t*)(xr0 + (long long)src * xpitch);
            win[i][0] = lo_f(u); win[i][1] = hi_f(u);
        } else {
#pragma unroll
            for (int c = 0; c < kGcDpl; ++c)
                win[i][c] = (warm && sp) ? bf16_to_f32(sp[c * cs_dim + (kGcSt + src) * cs_tok])
                                         : 0.0f;
        }
    }

    /* The new state from the sequence's last three inputs, written by the chunk-0 workgroup that
     * just read the old one (same lane, same channels: read before write). */
    if (first && sp) {
        uint16_t keep[kGcSt][kGcDpl];
#pragma unroll
        for (int i = 0; i < kGcSt; ++i) {
            const int src = slen - kGcSt + i;
#pragma unroll
            for (int c = 0; c < kGcDpl; ++c) {
                uint16_t val = 0;
                if (src >= 0) val = xr0[(long long)src * xpitch + c];
                else if (warm) val = sp[c * cs_dim + (kGcSt + src) * cs_tok];
                keep[i][c] = val;
            }
        }
#pragma unroll
        for (int c = 0; c < kGcDpl; ++c)
#pragma unroll
            for (int i = 0; i < kGcSt; ++i) sp[c * cs_dim + i * cs_tok] = keep[i][c];
    }

    const int region = unit < Hg ? 0 : (unit < 2 * Hg ? 1 : 2);
    const int hh     = region == 0 ? unit : (region == 1 ? unit - Hg : unit - 2 * Hg);
    const GcOut O    = region == 0 ? oq : (region == 1 ? ok : ov);
    uint16_t* op = O.p + (long long)(bos + t0) * O.tok + (long long)hh * O.head + lane * kGcDpl;
    const uint16_t* xp = xr0 + (long long)t0 * xpitch;

    for (int tb = 0; tb < rows; tb += kGcMaxT) {
        uint32_t xb[kGcMaxT];
#pragma unroll
        for (int j = 0; j < kGcMaxT; ++j)
            if (tb + j < rows) xb[j] = *(const uint32_t*)(xp + (long long)(tb + j) * xpitch);
#pragma unroll
        for (int j = 0; j < kGcMaxT; ++j) {
            if (tb + j < rows) {
                win[kGcW - 1][0] = lo_f(xb[j]); win[kGcW - 1][1] = hi_f(xb[j]);
                float o[kGcDpl];
#pragma unroll
                for (int c = 0; c < kGcDpl; ++c) {
                    float acc = bs[c];
#pragma unroll
                    for (int i = 0; i < kGcW; ++i) acc += win[i][c] * wt[i][c];
                    o[c] = bf16_to_f32(f32_to_bf16(gc_silu_fast(acc)));   /* rounded, as ref */
                }
                if (region < 2) {
                    const float ss  = wave_sum(o[0] * o[0] + o[1] * o[1]);
                    const float inv = __builtin_amdgcn_rsqf(ss + l2eps);
                    o[0] *= inv; o[1] *= inv;
                }
                *(uint32_t*)(op + (long long)(tb + j) * O.tok) = pack_bf(o[0], o[1]);
#pragma unroll
                for (int i = 0; i < kGcW - 1; ++i)
#pragma unroll
                    for (int c = 0; c < kGcDpl; ++c) win[i][c] = win[i + 1][c];
            }
        }
    }
}

/* ============================================================================ gdn_conv_update */

/* TIGHT: the state is the dense [n_slots, conv_dim, state_len] layout, so a wave's 128 channels
 * are one contiguous run of 128 * state_len bf16. The run is staged through LDS and read and
 * written with coalesced dwords: per-channel 2-byte accesses strided by state_len touch a dozen
 * cache lines per instruction, which made the rewrite most of the kernel's time. */
template <int HPB, typename WT, bool TIGHT>
__global__ void __launch_bounds__(HPB * kWave)
gdn_conv_update_kernel(const uint16_t* __restrict__ x, long long xpitch,
                       const WT* __restrict__ wgt, const void* __restrict__ bias, int bias_f32,
                       uint16_t* cstate, long long cs_seq, long long cs_dim, long long cs_tok,
                       int state_len,
                       const int* __restrict__ sidx, long long si_stride,
                       const int* __restrict__ nacc, long long na_stride,
                       GcOut oq, GcOut ok, GcOut ov,
                       const int* __restrict__ cu, int Tcap, int H, int Hg)
{
    extern __shared__ uint32_t gc_lds[];
    const int lane = (int)threadIdx.x & (kWave - 1);
    const int warp = (int)threadIdx.x / kWave;
    const int n    = (int)blockIdx.x;
    const int unit = (int)blockIdx.y * HPB + warp;
    /* Not a return: the TIGHT path's barriers need every wave of the workgroup. */
    const bool active = unit < 2 * Hg + H;

    /* The four per-sequence words are loaded together, before any test: a test between them
     * would serialise three memory round trips, most of a decode step's time. */
    const int bos  = cu[n], eos = cu[n + 1];
    const int slot = sidx ? sidx[(long long)n * si_stride] : n;
    const int off  = nacc ? nacc[(long long)n * na_stride] - 1 : 0;

    /* The weights do not depend on the sequence: issued before the exits. */
    const int d0 = unit * kGcHd + lane * kGcDpl;
    float wt[kGcW][kGcDpl], bs[kGcDpl];
    if (active) gc_taps<WT>(wgt, d0, bias, bias_f32, wt, bs);

    /* Workgroup-uniform exits; libref's host-side checks, per sequence: the read window and the
     * rewrite stay inside the state. */
    const int slen = eos - bos;
    if (slen <= 0 || bos < 0 || eos > Tcap || slot < 0) return;
    if (off < 0 || off + kGcSt > state_len || (kGcW - 2) + slen > state_len) return;

    uint16_t* sp = cstate + (long long)slot * cs_seq + (long long)d0 * cs_dim;
    /* TIGHT: this wave's run, as dwords, and its LDS copy (channel ch at ch * state_len). */
    const int run = kWave * state_len;                       /* dwords per wave */
    uint32_t* grun = (uint32_t*)(cstate + (long long)slot * cs_seq
                                 + (long long)unit * kGcHd * state_len);
    uint32_t* lrun = gc_lds + warp * run;
    uint16_t* l16  = (uint16_t*)lrun + lane * kGcDpl * state_len;

    uint32_t xb[kGcMaxT];
    const bool xpre = slen <= kGcMaxT;
    const uint16_t* xrow = x + (long long)bos * xpitch + d0;
    if (active) {
#pragma unroll
        for (int t = 0; t < kGcMaxT; ++t)
            if (xpre && t < slen) xb[t] = *(const uint32_t*)(xrow + (long long)t * xpitch);
        if constexpr (TIGHT)
            for (int i = lane; i < run; i += kWave) lrun[i] = grun[i];
    }
    if constexpr (TIGHT) __syncthreads();
    if (active) {
        uint16_t hist[kGcSt][kGcDpl];
        float win[kGcW][kGcDpl];
#pragma unroll
        for (int i = 0; i < kGcSt; ++i)
#pragma unroll
            for (int c = 0; c < kGcDpl; ++c) {
                const uint16_t raw = TIGHT ? l16[c * state_len + off + i]
                                           : sp[c * cs_dim + (long long)(off + i) * cs_tok];
                hist[i][c] = raw;
                win[i][c]  = bf16_to_f32(raw);
            }

        const int region = unit < Hg ? 0 : (unit < 2 * Hg ? 1 : 2);
        const int hh     = region == 0 ? unit : (region == 1 ? unit - Hg : unit - 2 * Hg);
        const GcOut O    = region == 0 ? oq : (region == 1 ? ok : ov);
        uint16_t* op = O.p + (long long)bos * O.tok + (long long)hh * O.head + lane * kGcDpl;

#define GC_TOKEN(U, T)                                                                    \
        {                                                                                 \
            const uint32_t u_ = (U);                                                      \
            win[kGcW - 1][0] = lo_f(u_); win[kGcW - 1][1] = hi_f(u_);                     \
            float o_[kGcDpl];                                                             \
            _Pragma("unroll")                                                             \
            for (int c = 0; c < kGcDpl; ++c) {                                            \
                float acc = bs[c];                                                        \
                _Pragma("unroll")                                                         \
                for (int i = 0; i < kGcW; ++i) acc += win[i][c] * wt[i][c];               \
                o_[c] = gc_silu_fast(acc);                                                   \
            }                                                                             \
            *(uint32_t*)(op + (long long)(T) * O.tok) = pack_bf(o_[0], o_[1]);            \
            _Pragma("unroll")                                                             \
            for (int i = 0; i < kGcW - 1; ++i)                                            \
                _Pragma("unroll")                                                         \
                for (int c = 0; c < kGcDpl; ++c) win[i][c] = win[i + 1][c];               \
        }
        if (xpre) {
#pragma unroll
            for (int t = 0; t < kGcMaxT; ++t)
                if (t < slen) GC_TOKEN(xb[t], t)
        } else {
            for (int t = 0; t < slen; ++t)
                GC_TOKEN(*(const uint32_t*)(xrow + (long long)t * xpitch), t)
        }
#undef GC_TOKEN

        /* Shift down by one: the tail of the history read, then this step's inputs. A lane
         * rewrites only its own channels, whose history it already holds. */
#pragma unroll
        for (int c = 0; c < kGcDpl; ++c) {
            uint16_t* dst = TIGHT ? l16 + c * state_len : sp + c * cs_dim;
            const long long st = TIGHT ? 1 : cs_tok;
#pragma unroll
            for (int i = 0; i + 1 < kGcSt; ++i) dst[i * st] = hist[i + 1][c];
            if (xpre) {
#pragma unroll
                for (int t = 0; t < kGcMaxT; ++t)
                    if (t < slen)
                        dst[(t + kGcW - 2) * st] =
                            (uint16_t)(c == 0 ? (xb[t] & 0xffffu) : (xb[t] >> 16));
            } else {
                for (int t = 0; t < slen; ++t)
                    dst[(t + kGcW - 2) * st] = xrow[(long long)t * xpitch + c];
            }
        }
    }
    if constexpr (TIGHT) {
        __syncthreads();
        if (active)
            for (int i = lane; i < run; i += kWave) grun[i] = lrun[i];
    }
}

/* ============================================================================ host helpers */

/* (token, head) addressing of q, k or v: [T, heads, hd] (rank 3), a flat [T, heads*hd] row, or
 * [T*heads, hd]. The innermost axis must be dense. */
static bool gc_head_view(const RadTensor* t, long long hd, long long heads, long long T, GcOut* o)
{
    if (!t || t->rank < 2 || t->dtype != RAD_BF16) return false;
    const int r = (int)t->rank;
    if (t->stride[r - 1] != 1) return false;
    o->p = (uint16_t*)t->data;
    if (r == 3 && t->shape[2] == hd && t->shape[1] == heads && t->shape[0] >= T) {
        o->tok = t->stride[0]; o->head = t->stride[1];
    } else if (r == 2 && t->shape[1] == heads * hd && t->shape[0] >= T) {
        o->tok = t->stride[0]; o->head = hd;
    } else if (r == 2 && t->shape[1] == hd && t->shape[0] >= T * heads) {
        o->tok = heads * t->stride[0]; o->head = t->stride[0];
    } else if (cdna_contig(t) && cdna_numel(t) >= T * heads * hd) {
        o->tok = heads * hd; o->head = hd;
    } else {
        return false;
    }
    return (o->tok % 2) == 0 && (o->head % 2) == 0 && cdna_aligned(o->p, 4);
}

/* Rows of a [T, heads(, hd)] q/k/v tensor (its leading extent) and its per-token width. */
static bool gc_tok_width(const RadTensor* t, long long* T, long long* width)
{
    if (!t || t->rank < 2 || t->shape[0] <= 0) return false;
    *T = t->shape[0];
    *width = cdna_numel(t) / t->shape[0];
    return true;
}

static int gc_idx_ok(const RadTensor* t, long long n, long long* stride)
{
    if (!t) { *stride = 0; return RAD_OK; }
    if (t->dtype != RAD_I32 && t->dtype != RAD_U32) return CDNA_NO(RAD_E_DTYPE);
    if (t->rank < 1 || t->shape[0] < n) return CDNA_NO(RAD_E_SHAPE);
    *stride = t->stride[0];
    return RAD_OK;
}

/* [T, H] f32 or bf16 operands (a, b_gate): token and column strides. */
static bool gc_th_view(const RadTensor* t, long long H, long long T, long long* tok, long long* col)
{
    if (!t || t->rank < 1) return false;
    if (t->rank == 1) {
        if (t->shape[0] < T * H) return false;
        *tok = H * t->stride[0]; *col = t->stride[0];
        return true;
    }
    const int r = (int)t->rank;
    if (t->shape[r - 1] == H && t->shape[r - 2] >= T && (r == 2 || cdna_contig(t))) {
        *tok = t->stride[r - 2]; *col = t->stride[r - 1];
        return true;
    }
    if (cdna_contig(t) && cdna_numel(t) >= T * H) { *tok = H; *col = 1; return true; }
    return false;
}

static int gc_hpb(int units, long long blocks_x)
{
    int hpb = 4;
    while (hpb > 1 && blocks_x * ((units + hpb - 1) / hpb) < 240) hpb >>= 1;
    return hpb;
}

/* The fused row and its geometry shared by both ops. */
struct GcGeom {
    long long T, Hg, H, conv_dim, xpitch;
    GcOut q, k, v;
};

static int gc_geom(const RadArgs* a, const RadTensor* x, const RadTensor* w, const RadTensor* b,
                   const RadTensor* q, const RadTensor* k, const RadTensor* v, GcGeom* g)
{
    const long long K = cdna_geti_or(a, "head_k", 0), V = cdna_geti_or(a, "head_v", 0);
    const long long width = cdna_geti_or(a, "conv_width", 0);
    if (K != kGcHd || V != kGcHd || width != kGcW) return CDNA_NO(RAD_E_SHAPE);
    long long qw = 0, kw = 0, vw = 0, tk = 0, tv = 0;
    if (!gc_tok_width(q, &g->T, &qw) || !gc_tok_width(v, &tv, &vw) || !gc_tok_width(k, &tk, &kw))
        return CDNA_NO(RAD_E_SHAPE);
    if (tv != g->T || tk != g->T || kw != qw || qw % K || vw % V) return CDNA_NO(RAD_E_SHAPE);
    g->Hg = qw / K;
    g->H  = vw / V;
    if (g->Hg <= 0 || g->H <= 0 || g->H % g->Hg) return CDNA_NO(RAD_E_SHAPE);
    g->conv_dim = 2 * g->Hg * K + g->H * V;
    if (x->dtype != RAD_BF16) return CDNA_NO(RAD_E_DTYPE);
    if (w->dtype != RAD_BF16 && w->dtype != RAD_F32) return CDNA_NO(RAD_E_DTYPE);
    if (b && b->dtype != RAD_BF16 && b->dtype != RAD_F32) return CDNA_NO(RAD_E_DTYPE);
    if (!cdna_contig(w) || cdna_numel(w) < g->conv_dim * kGcW) return CDNA_NO(RAD_E_SHAPE);
    if (!cdna_aligned(w->data, 16)) return CDNA_NO(RAD_E_ALIGN);
    if (b && (!cdna_contig(b) || cdna_numel(b) < g->conv_dim)) return CDNA_NO(RAD_E_SHAPE);
    if (x->rank < 2 || x->stride[x->rank - 1] != 1) return CDNA_NO(RAD_E_STRIDE);
    for (int i = 1; i + 1 < (int)x->rank; ++i)
        if (x->shape[i] != 1) return CDNA_NO(RAD_E_STRIDE);   /* [T, cols] only */
    g->xpitch = x->stride[0];
    if (x->shape[0] < g->T || x->shape[x->rank - 1] < g->conv_dim) return CDNA_NO(RAD_E_SHAPE);
    if ((g->xpitch % 2) || !cdna_aligned(x->data, 4)) return CDNA_NO(RAD_E_ALIGN);
    if (!gc_head_view(q, K, g->Hg, g->T, &g->q) || !gc_head_view(k, K, g->Hg, g->T, &g->k) ||
        !gc_head_view(v, V, g->H, g->T, &g->v))
        return CDNA_NO(RAD_E_STRIDE);
    if (g->T > 0x7fffffffLL) return CDNA_NO(RAD_E_SHAPE);
    return RAD_OK;
}

/* The conv state: [n_slots, conv_dim, state_len] bf16 at its own strides. */
static int gc_state(const RadTensor* cs, long long conv_dim, long long* s0, long long* s1,
                    long long* s2, long long* sl)
{
    if (cs->dtype != RAD_BF16) return CDNA_NO(RAD_E_DTYPE);
    if (cs->rank != 3 || cs->shape[1] != conv_dim) return CDNA_NO(RAD_E_SHAPE);
    *s0 = cs->stride[0]; *s1 = cs->stride[1]; *s2 = cs->stride[2]; *sl = cs->shape[2];
    return RAD_OK;
}

}  // namespace

/* ============================================================================ RadLaunchFn shims */

/* gdn_conv_prep: x, w, b?, A_log, dt_bias, conv_state:inout, cu, a?, b_gate?, cache_idx?,
 * has_init? -> q, k, v, g, beta. */
extern "C" int cdna_rad_gdn_conv_prep(const RadArgs* a, RadStream stream)
{
    if (!a || a->n_t < 16) return CDNA_NO(RAD_E_INVAL);
    const RadTensor* x    = cdna_opt(a, 0);
    const RadTensor* w    = cdna_opt(a, 1);
    const RadTensor* b    = cdna_opt(a, 2);
    const RadTensor* alog = cdna_opt(a, 3);
    const RadTensor* dtb  = cdna_opt(a, 4);
    const RadTensor* cs   = cdna_opt(a, 5);
    const RadTensor* cu   = cdna_opt(a, 6);
    const RadTensor* ta   = cdna_opt(a, 7);
    const RadTensor* tb   = cdna_opt(a, 8);
    const RadTensor* cidx = cdna_opt(a, 9);
    const RadTensor* hini = cdna_opt(a, 10);
    const RadTensor* q    = cdna_opt(a, 11);
    const RadTensor* k    = cdna_opt(a, 12);
    const RadTensor* v    = cdna_opt(a, 13);
    const RadTensor* g    = cdna_opt(a, 14);
    const RadTensor* beta = cdna_opt(a, 15);
    if (!x || !w || !cu || !q || !k || !v || !g || !beta) return CDNA_NO(RAD_E_INVAL);
    if ((ta != nullptr) != (tb != nullptr)) return CDNA_NO(RAD_E_INVAL);

    GcGeom G;
    int rc = gc_geom(a, x, w, b, q, k, v, &G);
    if (rc != RAD_OK) return rc;
    if (cdna_geti_or(a, "chunk", 0) != kGcChunk) return CDNA_NO(RAD_E_SHAPE);
    const float l2eps = (float)cdna_getf_or(a, "l2_eps", 1e-6);
    const float thr   = (float)cdna_getf_or(a, "softplus_thr", 20.0);

    if (cu->dtype != RAD_I32 || cu->rank != 1 || cu->shape[0] < 2 || !cdna_contig(cu))
        return CDNA_NO(RAD_E_SHAPE);
    const long long N = cu->shape[0] - 1;
    const long long H = G.H;

    if (alog && (alog->dtype != RAD_F32 || cdna_numel(alog) < H || !cdna_contig(alog)))
        return CDNA_NO(RAD_E_DTYPE);
    if (dtb && (dtb->dtype != RAD_F32 || cdna_numel(dtb) < H || !cdna_contig(dtb)))
        return CDNA_NO(RAD_E_DTYPE);
    if (g->dtype != RAD_F32 || beta->dtype != RAD_F32) return CDNA_NO(RAD_E_DTYPE);
    long long g_tok = 0, g_col = 0, be_tok = 0, be_col = 0;
    if (!gc_th_view(g, H, G.T, &g_tok, &g_col) || !gc_th_view(beta, H, G.T, &be_tok, &be_col))
        return CDNA_NO(RAD_E_SHAPE);

    /* Gate and beta inputs: separate projections, or the last 2*H columns of the fused row. */
    const void* ap; const void* bp;
    long long a_tok, a_col, b_tok, b_col;
    int ab_f32 = 0;
    if (ta) {
        if (ta->dtype != tb->dtype || (ta->dtype != RAD_BF16 && ta->dtype != RAD_F32))
            return CDNA_NO(RAD_E_DTYPE);
        ab_f32 = ta->dtype == RAD_F32;
        if (!gc_th_view(ta, H, G.T, &a_tok, &a_col) || !gc_th_view(tb, H, G.T, &b_tok, &b_col))
            return CDNA_NO(RAD_E_SHAPE);
        ap = ta->data; bp = tb->data;
    } else {
        if (x->shape[x->rank - 1] < G.conv_dim + 2 * H) return CDNA_NO(RAD_E_SHAPE);
        ap = (const uint16_t*)x->data + G.conv_dim;
        bp = (const uint16_t*)x->data + G.conv_dim + H;
        a_tok = b_tok = G.xpitch; a_col = b_col = 1;
    }

    long long ci_stride = 0, hi_stride = 0;
    if ((rc = gc_idx_ok(cidx, N, &ci_stride)) != RAD_OK) return rc;
    int hi_bytes = 4;
    if (hini) {
        if (hini->dtype == RAD_I32 || hini->dtype == RAD_U32) hi_bytes = 4;
        else if (hini->dtype == RAD_I8 || hini->dtype == RAD_U8 || hini->dtype == RAD_BOOL) hi_bytes = 1;
        else return CDNA_NO(RAD_E_DTYPE);
        if (hini->rank < 1 || hini->shape[0] < N) return CDNA_NO(RAD_E_SHAPE);
        hi_stride = hini->stride[0];
    }

    long long s0 = 0, s1 = 0, s2 = 0, sl = 0;
    if (cs) {
        if ((rc = gc_state(cs, G.conv_dim, &s0, &s1, &s2, &sl)) != RAD_OK) return rc;
        if (sl < kGcSt) return CDNA_NO(RAD_E_SHAPE);
    }

    const int units = (int)(2 * G.Hg + H);
    const long long nchunk = (G.T + kGcTB - 1) / kGcTB + N;
    if (nchunk > 0x7fffffffLL) return CDNA_NO(RAD_E_SHAPE);
    const int hpb = gc_hpb(units, nchunk);
    const dim3 grid((unsigned)nchunk, (unsigned)((units + hpb - 1) / hpb));
    const dim3 block(hpb * kWave);
    hipStream_t s = (hipStream_t)(uintptr_t)stream;
    const int bias_f32 = b && b->dtype == RAD_F32;

#define GC_PREP(P, WT)                                                                           \
    CDNA_KLAUNCH(CDNA_KNAME((gdn_conv_prep_kernel<P, WT>)), grid, block, s,                       \
                 (const uint16_t*)x->data, G.xpitch, (const WT*)w->data, b ? b->data : nullptr,   \
                 bias_f32, cs ? (uint16_t*)cs->data : nullptr, s0, s1, s2,                        \
                 cidx ? (const int*)cidx->data : nullptr, ci_stride,                              \
                 hini ? hini->data : nullptr, hi_bytes, hi_stride,                                \
                 ap, a_tok, a_col, bp, b_tok, b_col, ab_f32,                                      \
                 alog ? (const float*)alog->data : nullptr,                                       \
                 dtb ? (const float*)dtb->data : nullptr, G.q, G.k, G.v,                          \
                 (float*)g->data, g_tok, g_col, (float*)beta->data, be_tok, be_col,               \
                 (const int*)cu->data, (int)N, (int)G.T, (int)H, (int)G.Hg, thr, l2eps)
#define GC_PREP_W(P) \
    do { if (w->dtype == RAD_F32) GC_PREP(P, float); else GC_PREP(P, uint16_t); } while (0)
    if      (hpb == 4) GC_PREP_W(4);
    else if (hpb == 2) GC_PREP_W(2);
    else               GC_PREP_W(1);
#undef GC_PREP_W
#undef GC_PREP
    return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
}

/* gdn_conv_update: x, w, b?, conv_state:inout, state_idx, num_accepted, cu -> q, k, v. */
extern "C" int cdna_rad_gdn_conv_update(const RadArgs* a, RadStream stream)
{
    if (!a || a->n_t < 10) return CDNA_NO(RAD_E_INVAL);
    const RadTensor* x    = cdna_opt(a, 0);
    const RadTensor* w    = cdna_opt(a, 1);
    const RadTensor* b    = cdna_opt(a, 2);
    const RadTensor* cs   = cdna_opt(a, 3);
    const RadTensor* sidx = cdna_opt(a, 4);
    const RadTensor* nacc = cdna_opt(a, 5);
    const RadTensor* cu   = cdna_opt(a, 6);
    const RadTensor* q    = cdna_opt(a, 7);
    const RadTensor* k    = cdna_opt(a, 8);
    const RadTensor* v    = cdna_opt(a, 9);
    if (!x || !w || !cs || !cu || !q || !k || !v) return CDNA_NO(RAD_E_INVAL);

    GcGeom G;
    int rc = gc_geom(a, x, w, b, q, k, v, &G);
    if (rc != RAD_OK) return rc;
    if (cu->dtype != RAD_I32 || cu->rank != 1 || cu->shape[0] < 2 || !cdna_contig(cu))
        return CDNA_NO(RAD_E_SHAPE);
    const long long N = cu->shape[0] - 1;
    if (N > 0x7fffffffLL) return CDNA_NO(RAD_E_SHAPE);

    long long si_stride = 0, na_stride = 0;
    if ((rc = gc_idx_ok(sidx, N, &si_stride)) != RAD_OK) return rc;
    if ((rc = gc_idx_ok(nacc, N, &na_stride)) != RAD_OK) return rc;
    long long s0 = 0, s1 = 0, s2 = 0, sl = 0;
    if ((rc = gc_state(cs, G.conv_dim, &s0, &s1, &s2, &sl)) != RAD_OK) return rc;
    if (sl < kGcSt || sl > 0x7fffffffLL) return CDNA_NO(RAD_E_SHAPE);

    const int units = (int)(2 * G.Hg + G.H);
    const int hpb = gc_hpb(units, N);
    const dim3 grid((unsigned)N, (unsigned)((units + hpb - 1) / hpb));
    const dim3 block(hpb * kWave);
    hipStream_t s = (hipStream_t)(uintptr_t)stream;
    const int bias_f32 = b && b->dtype == RAD_F32;
    /* The dense layout with an even slot pitch stages each wave's run through LDS (<= 64 KiB). */
    const bool tight = s1 == sl && s2 == 1 && (s0 % 2) == 0 && cdna_aligned(cs->data, 4) &&
                       (long long)hpb * kGcHd * sl * 2 <= 65536;
    const size_t lds = tight ? (size_t)hpb * kGcHd * sl * 2 : 0;

#define GC_UPD(P, WT)                                                                            \
    do { if (tight) GC_UPD_T(P, WT, true); else GC_UPD_T(P, WT, false); } while (0)
#define GC_UPD_T(P, WT, TI)                                                                      \
    CDNA_KLAUNCH_SHM(CDNA_KNAME((gdn_conv_update_kernel<P, WT, TI>)), grid, block, lds, s,        \
                 (const uint16_t*)x->data, G.xpitch, (const WT*)w->data, b ? b->data : nullptr,   \
                 bias_f32, (uint16_t*)cs->data, s0, s1, s2, (int)sl,                              \
                 sidx ? (const int*)sidx->data : nullptr, si_stride,                              \
                 nacc ? (const int*)nacc->data : nullptr, na_stride, G.q, G.k, G.v,               \
                 (const int*)cu->data, (int)G.T, (int)G.H, (int)G.Hg)
#define GC_UPD_W(P) \
    do { if (w->dtype == RAD_F32) GC_UPD(P, float); else GC_UPD(P, uint16_t); } while (0)
    if      (hpb == 4) GC_UPD_W(4);
    else if (hpb == 2) GC_UPD_W(2);
    else               GC_UPD_W(1);
#undef GC_UPD_W
#undef GC_UPD_T
#undef GC_UPD
    return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
}
