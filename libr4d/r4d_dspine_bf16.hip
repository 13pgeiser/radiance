// DSpine's bridge and its proposal tail: the row's RMS, the code read, the gated message, the
// bridge's write and the greedy walk (libref/ref_quant.cpp's ref_row_rms, ref_dspine_read,
// ref_dspine_gate, ref_dspine_write, ref_dspine_walk).
//
// DSpine replaces DFlash2's convolutions with a code: a block writes a short message about its
// prefix instead of mixing neighbouring positions, and the block's first row -- the anchor -- writes
// no message at all. Four of these five rows are that bridge. They read the query pass's rows,
// `block` a sequence with the block's anchor first, so "the previous row" means "the previous
// position of the same block".
//
//   row_rms      rms[r]  = sqrt(sum(x[r]^2)/n + eps), floored at the smallest f32 normal
//   dspine_read  y[r]    = sqrt(C) * x[r] / ||x[r]||, and sqrt(C) * codebook[anc[r]] on an anchor
//   dspine_gate  msg[r]  = sigmoid(q[r] + s[r-1] + bias) * v[r-1], zero on an anchor row
//   dspine_write y[r]    = bf16(f[r] + rms[r] * delta[r]), the f32 sum narrowed once at the store
//   dspine_walk  token   = argmax_c bf16(hidden . nweight . head[c]) + rms * <msg, tg[c]>
//
// Each kernel rounds where its libref function does (the code twice over, divided then scaled; the
// message one product; the write one store over an f32 sum; the walk's base term as the bf16 head's
// matmul), and the walk's serial form is r4d_dflash_select_bf16.hip's: one workgroup a sequence, the
// next step's predecessor left in LDS by the argmax. Only reduction order differs (a wave sum here,
// the reference's sequential one there), so a row's RMS and the walk's base term can land one bf16
// step apart.
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>
#include "r4d_gdn_args.h"
#include "r4d_dflash_conv_body.h"   // r4d_bf2f, r4d_f2bf, r4d_u16, R4dV8
#include "r4d_common.h"             // r4d_wave_sum
#include "r4d_fp8_wmma.h"           // r4d_fp8::e4m3, r4d_fp8::bscale (the walk's fp8 head)
#define DSP_THREADS 256
#define DSP_WAVE    32
#define DSP_WAVES   (DSP_THREADS / DSP_WAVE)
#define DSP_MAX_K   32              // the walk's entry point rejects more; ssc is sized for it
#define DSP_MAX_R   512             // and sm for this
#define DSP_MAX_H   5120            // ...and sa, whose f32 extent is the LDS bound
#define DSP_RMS_MIN 1.1754943508222875e-38f   // libref's floor, the smallest f32 normal

/* The reference's gate: torch.sigmoid spelled as libref spells it, exp in double narrowed to f32
 * (ref_common.h's ref_exp), so a bf16 output cannot land on the other side of a rounding. */
__device__ __forceinline__ float dspine_sig(float x) {
    return 1.0f / (1.0f + (float)exp(-(double)x));
}

/* A bf16 value stored and read back, as an unfused pair leaves it (libref's round_dt). */
__device__ __forceinline__ float dsp_rd(float v) { return r4d_bf2f(r4d_f2bf(v)); }

/* A 16-byte bf16 load, widened. The rows are aligned by the entry points. */
__device__ __forceinline__ void dsp_ld8(const r4d_u16* p, float* f) {
    R4dV8 u;
    u.v = *(const r4d_u32x4*)p;
#pragma unroll
    for (int j = 0; j < 8; ++j) f[j] = r4d_bf2f(u.h[j]);
}
__device__ __forceinline__ void dsp_st8(r4d_u16* p, const float* f) {
    R4dV8 u;
#pragma unroll
    for (int j = 0; j < 8; ++j) u.h[j] = r4d_f2bf(f[j]);
    *(r4d_u32x4*)p = u.v;
}

/* Eight E4M3 codes, two 4-byte loads, widened the way the fp8 GEMMs widen them. */
__device__ __forceinline__ void dsp_ld8c(const uint8_t* p, float* f) {
    const uint32_t q0 = *(const uint32_t*)p, q1 = *(const uint32_t*)(p + 4);
#pragma unroll
    for (int j = 0; j < 4; ++j) f[j] = r4d_fp8::e4m3((q0 >> (8 * j)) & 0xFFu);
#pragma unroll
    for (int j = 0; j < 4; ++j) f[4 + j] = r4d_fp8::e4m3((q1 >> (8 * j)) & 0xFFu);
}

/* ------------------------------------------------------------------------ row_rms
 * x    [rows, x_ld]  bf16  the stream's rows, the same bytes rmsnorm_p reads
 * y    [rows]        f32   one RMS a row, which the bridge's delta is multiplied by
 *
 * A wave a row, as l2norm_chan's kernel is: the row's sum of squares is a butterfly, so the RMS a
 * row can be one bf16 step off the reference's sequential sum. The floor is the reference's, which
 * is what keeps a zero row from dividing the delta by zero. */
__global__ __launch_bounds__(DSP_THREADS) void r4d_row_rms_kernel(
    const r4d_u16* __restrict__ x, float* __restrict__ y, int64_t rows, int n, int64_t x_ld,
    float eps) {
    const int64_t r = (int64_t)blockIdx.x * DSP_WAVES + (threadIdx.x >> 5);
    const int lane = threadIdx.x & (DSP_WAVE - 1);
    if (r >= rows) return;
    const r4d_u16* xr = x + r * x_ld;
    float ss = 0.0f;
    for (int c = lane * 8; c < n; c += DSP_WAVE * 8) {
        float f[8];
        dsp_ld8(xr + c, f);
#pragma unroll
        for (int j = 0; j < 8; ++j) ss += f[j] * f[j];
    }
    const float rms = sqrtf(r4d_wave_sum(ss) / (float)n + eps);
    if (lane == 0) y[r] = rms > DSP_RMS_MIN ? rms : DSP_RMS_MIN;
}

/* ------------------------------------------------------------------------ dspine_read
 * prj  [rows, prj_ld] bf16  the read matrix's rows
 * cb   [n_cb, C]      bf16  the codebook, one row a token id
 * anc  [rows]         i32   the sequence's token ids, the block's anchor first
 * y    [rows, y_ld]   bf16  the codes
 *
 * One thread a row, not a wave: the code is 16 wide, so the row's norm is a handful of elements and
 * one thread's sequential sum is the reference's order exactly. An anchor reads the codebook instead
 * of the projection -- the code IS the token -- and an id outside the vocabulary writes zeros, as
 * ref_dspine_read does. */
__global__ __launch_bounds__(DSP_THREADS) void r4d_dspine_read_kernel(
    const r4d_u16* __restrict__ prj, const r4d_u16* __restrict__ cb, const int* __restrict__ anc,
    r4d_u16* __restrict__ y, int64_t rows, int C, int block, int64_t n_cb, float gain,
    int64_t prj_ld, int64_t y_ld) {
    const int64_t r = (int64_t)blockIdx.x * DSP_THREADS + threadIdx.x;
    if (r >= rows) return;
    r4d_u16* yr = y + r * y_ld;
    if (r % block == 0) {
        const int v = anc[r];
        const bool ok = v >= 0 && (int64_t)v < n_cb;
        const r4d_u16* cr = cb + (int64_t)(ok ? v : 0) * C;
        for (int c = 0; c < C; c += 8) {
            float f[8];
            dsp_ld8(cr + c, f);
#pragma unroll
            for (int j = 0; j < 8; ++j) f[j] = ok ? gain * f[j] : 0.0f;
            dsp_st8(yr + c, f);
        }
        return;
    }
    const r4d_u16* xr = prj + r * prj_ld;
    float ss = 0.0f;
    for (int c = 0; c < C; c += 8) {
        float f[8];
        dsp_ld8(xr + c, f);
#pragma unroll
        for (int j = 0; j < 8; ++j) ss += f[j] * f[j];
    }
    const float nrm = fmaxf(sqrtf(ss), 1e-12f);
    for (int c = 0; c < C; c += 8) {
        float f[8];
        dsp_ld8(xr + c, f);
        /* The code's two roundings: the unit row in bf16, then the gain's product in bf16 again. */
#pragma unroll
        for (int j = 0; j < 8; ++j) f[j] = dsp_rd(dsp_rd(f[j] / nrm) * gain);
        dsp_st8(yr + c, f);
    }
}

/* ------------------------------------------------------------------------ dspine_gate
 * pk   [rows, pk_ld] bf16  the packed rows, [q | s | v] of `rank` each
 * bias [rank]        f32
 * y    [rows, y_ld]  bf16  the message
 *
 * A thread eight columns: no reduction, so the product is the reference's, rounded once. The anchor
 * row has no predecessor inside the block, so it is zeroed and the write GEMM's delta for it is
 * zero -- that is how the anchor keeps its own value. */
__global__ __launch_bounds__(DSP_THREADS) void r4d_dspine_gate_kernel(
    const r4d_u16* __restrict__ pk, const float* __restrict__ bias, r4d_u16* __restrict__ y,
    int64_t rows, int rank, int block, int64_t pk_ld, int64_t y_ld) {
    const int64_t cw = rank / 8;
    const int64_t t = (int64_t)blockIdx.x * DSP_THREADS + threadIdx.x;
    if (t >= rows * cw) return;
    const int64_t r = t / cw;
    const int c = (int)((t - r * cw) * 8);
    r4d_u16* yr = y + r * y_ld;
    if (r % block == 0) {
        const float z[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
        dsp_st8(yr + c, z);
        return;
    }
    const r4d_u16* qr = pk + r * pk_ld;
    const r4d_u16* pr = pk + (r - 1) * pk_ld;
    float q[8], s[8], v[8], o[8];
    dsp_ld8(qr + c, q);
    dsp_ld8(pr + rank + c, s);
    dsp_ld8(pr + 2 * rank + c, v);
#pragma unroll
    for (int j = 0; j < 8; ++j) o[j] = dspine_sig(q[j] + s[j] + bias[c + j]) * v[j];
    dsp_st8(yr + c, o);
}

/* ------------------------------------------------------------------------ dspine_write
 * dl   [rows, dl_ld] bf16  the write GEMM's delta
 * rms  [rows]        f32   row_rms of the same rows
 * f    [rows, f_ld]  bf16  the stream the delta is written over
 * y    [rows, y_ld]  bf16  the stream plus the scaled delta
 *
 * A thread eight columns, as the gate's kernel is: nothing to reduce, so the only rounding is the
 * store's. The magnitude is f32 and is NOT narrowed first -- the reference multiplies in f32 and
 * narrows once, and `scale_rows` (which narrows the product before the add) lands on other bytes.
 * `f` and `y` are the same plane at the block's site: this thread reads its eight columns before it
 * writes them, and no other thread touches them. */
__global__ __launch_bounds__(DSP_THREADS) void r4d_dspine_write_kernel(
    const r4d_u16* __restrict__ dl, const float* __restrict__ rms, const r4d_u16* __restrict__ f,
    r4d_u16* __restrict__ y, int64_t rows, int n, int64_t dl_ld, int64_t f_ld, int64_t y_ld) {
    const int64_t cw = n / 8;
    const int64_t t = (int64_t)blockIdx.x * DSP_THREADS + threadIdx.x;
    if (t >= rows * cw) return;
    const int64_t r = t / cw;
    const int c = (int)((t - r * cw) * 8);
    const float m = rms[r];
    float d[8], fv[8], o[8];
    dsp_ld8(f + r * f_ld + c, fv);
    dsp_ld8(dl + r * dl_ld + c, d);
#pragma unroll
    for (int j = 0; j < 8; ++j) o[j] = fv[j] + m * d[j];
    dsp_st8(y + r * y_ld + c, o);
}

/* ------------------------------------------------------------------------ dspine_walk
 * hid  [rows, hid_ld]    bf16  the draft head's rows (sel_h), rows = M * steps
 * pk   [rows, pk_ld]     bf16  the bridge's packed rows, [q | s | v]
 * rms  [rows]            f32   row_rms of the same rows
 * cand [rows, cand_ld]   i32   row_topk's candidate ids, decreasing probability
 * anc  [M * anchor_stride] i32 the block's anchor a sequence, the first step's predecessor
 * head [n_vocab, H]      bf16  the target's lm_head, or null when FP8
 * hc   [n_vocab, H]      E4M3  its codes, when FP8
 * hsc  [ceil(V/128)][ceil(H/128)] bf16, hsc_ld a row: the checkpoint's `weight_scale_inv` plane,
 *                                one scale per 128x128 block, when FP8
 * nwt  [H]               f32   the drafter's own final norm
 * tg   [n_vocab, rank]   bf16  the write matrix's columns, one a candidate
 * tsv  [n_vocab, 2*rank] bf16  the folded gate half then the value half, one a predecessor
 * bias [rank]            f32
 * out  [M, out_ld]       i32   the proposed token a step
 *
 * The walk is serial in the step, which is why this is a kernel and not a batched GEMM plus an
 * argmax: step l's message needs step l-1's pick. The base term is the head's own matmul over the
 * row, scaled by the drafter's norm, and rounded once as the bf16 head's output is; the form is the
 * bridge's bilinear term against the predecessor, and the row's RMS weights it.
 *
 * An id outside the vocabulary (another rank's id, a padding row's anchor) can never win, so its
 * candidate scores -inf and a predecessor contributes nothing -- ref_dspine_walk skips it outright.
 * sa is hidden . nweight, the candidate-independent half of the base term, so the head's rows are
 * read once a candidate rather than the row's product recomputed K times.
 *
 * FP8 says which head this instantiation reads. It is a template argument rather than a flag so the
 * choice leaves the loops entirely: each instantiation holds one head read, and the bf16 one is the
 * bytes it always was. */
template <bool FP8>
__global__ __launch_bounds__(DSP_THREADS) void r4d_dspine_walk_kernel(
    const r4d_u16* __restrict__ hid, const r4d_u16* __restrict__ pk, const float* __restrict__ rms,
    const int* __restrict__ cand, const int* __restrict__ anc, const r4d_u16* __restrict__ head,
    const uint8_t* __restrict__ hc, const uint16_t* __restrict__ hsc,
    const float* __restrict__ nwt, const r4d_u16* __restrict__ tg, const r4d_u16* __restrict__ tsv,
    const float* __restrict__ bias, int* __restrict__ out, int steps, int K, int rank, int H, int V,
    int cand_ld, int hid_ld, int pk_ld, int out_ld, int anchor_stride, int hsc_ld) {
    const int s = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & (DSP_WAVE - 1);
    const int wave = tid / DSP_WAVE;
    __shared__ float sa[DSP_MAX_H];     // hid * nweight: this step's rows, once
    __shared__ float sm[DSP_MAX_R];     // the predecessor's gated message
    __shared__ float ssc[DSP_MAX_K];    // one score a candidate
    __shared__ int   spid;              // the token the previous step chose
    // Candidates per wave, at most: c = wave, wave + DSP_WAVES, ...
    constexpr int CPW = (DSP_MAX_K + DSP_WAVES - 1) / DSP_WAVES;
    for (int l = 0; l < steps; ++l) {
        const int64_t row = (int64_t)s * steps + l;
        // Candidate ids do not depend on the predecessor, so fetch them first, overlapping the
        // head-row fetches. A wave past K re-reads the last candidate and scores nothing.
        int cid[CPW];
#pragma unroll
        for (int i = 0; i < CPW; ++i) {
            const int c = wave + i * DSP_WAVES;
            cid[i] = cand[row * cand_ld + (c < K ? c : K - 1)];
        }
        const float sc = rms[row];
        // Step 0's predecessor is the block's anchor; later steps use the previous pick.
        const int pid = (l == 0) ? anc[(int64_t)s * anchor_stride] : spid;
        const bool pid_ok = pid >= 0 && pid < V;
        const r4d_u16* __restrict__ trow = tsv + (int64_t)(pid_ok ? pid : 0) * (2 * rank);
        const r4d_u16* __restrict__ hrow = hid + row * hid_ld;
        const r4d_u16* __restrict__ qrow = pk + row * pk_ld;
        for (int i = tid; i < H; i += DSP_THREADS)
            sa[i] = r4d_bf2f(hrow[i]) * nwt[i];
        // A predecessor outside the vocabulary leaves the message zero, as the reference's `ok`.
#pragma unroll
        for (int i = 0; i < (DSP_MAX_R + DSP_THREADS - 1) / DSP_THREADS; ++i) {
            const int r = tid + i * DSP_THREADS;
            if (r < rank)
                sm[r] = pid_ok ? dspine_sig(r4d_bf2f(qrow[r]) + r4d_bf2f(trow[r]) + bias[r]) *
                                     r4d_bf2f(trow[rank + r])
                               : 0.0f;
        }
        __syncthreads();
        // One wave per candidate. H and rank are multiples of eight, so both dots read 16 bytes a
        // lane at a time; an out-of-range candidate reads row 0 and scores -inf instead.
#pragma unroll
        for (int i = 0; i < CPW; ++i) {
            const int c = wave + i * DSP_WAVES;
            if (c < K) {
                const bool ok = cid[i] >= 0 && cid[i] < V;
                const r4d_u16* __restrict__ grow = tg + (int64_t)(ok ? cid[i] : 0) * rank;
                float base = 0.0f, form = 0.0f;
                /* The head, read one way or the other. A lane's eight columns always sit in one
                 * 128-column scale block, so the coded path takes one bf16 scale an eight: the
                 * plane is [ceil(V/128)][ceil(H/128)] with hsc_ld elements a row, as
                 * r4d_gemm_fp8a8.hip indexes it, and the product code * scale is the decoded row. */
                if (FP8) {
                    const int64_t cid0 = ok ? cid[i] : 0;
                    const uint8_t* __restrict__ frow = hc + cid0 * H;
                    const uint16_t* __restrict__ srow = hsc + (cid0 >> 7) * hsc_ld;
                    for (int h = lane * 8; h < H; h += DSP_WAVE * 8) {
                        float f[8];
                        dsp_ld8c(frow + h, f);
                        const float s = r4d_fp8::bscale(srow[h >> 7]);
#pragma unroll
                        for (int j = 0; j < 8; ++j) base += sa[h + j] * (f[j] * s);
                    }
                } else {
                    const r4d_u16* __restrict__ frow = head + (int64_t)(ok ? cid[i] : 0) * H;
                    for (int h = lane * 8; h < H; h += DSP_WAVE * 8) {
                        float f[8];
                        dsp_ld8(frow + h, f);
#pragma unroll
                        for (int j = 0; j < 8; ++j) base += sa[h + j] * f[j];
                    }
                }
                for (int r = lane; r < rank; r += DSP_WAVE) form += sm[r] * r4d_bf2f(grow[r]);
                base = r4d_wave_sum(ok ? base : 0.0f);
                form = r4d_wave_sum(ok ? form : 0.0f);
                if (lane == 0) ssc[c] = ok ? dsp_rd(base) + sc * form : -INFINITY;
            }
        }
        __syncthreads();
        // K <= 32 and the walk is serial, so one thread does the argmax. The first greatest wins,
        // and row_topk returns candidates in decreasing probability, so a tie keeps the likelier
        // candidate. Seeded at -inf, so an all-out-of-range row keeps candidate 0 as the reference
        // does.
        if (tid == 0) {
            int best = 0;
            float bv = -INFINITY;
            for (int c = 0; c < K; ++c)
                if (ssc[c] > bv) { bv = ssc[c]; best = c; }
            const int tok = cand[row * cand_ld + best];
            spid = tok;
            out[(int64_t)s * out_ld + l] = tok;
        }
        // The next step reads spid and overwrites sa and sm, which other threads may still read.
        __syncthreads();
    }
}

/* ============================================================ the plugin ABI entry points */
enum { RW_X = 0, RW_RMS };
enum { RD_PRJ = 0, RD_CB, RD_ANC, RD_Y };
enum { RG_PK = 0, RG_BIAS, RG_Y };
enum { RWW_DL = 0, RWW_RMS, RWW_F, RWW_Y };
enum { RK_HID = 0, RK_PK, RK_RMS, RK_CAND, RK_ANC, RK_HEAD, RK_HSCALE, RK_NWT, RK_TG, RK_TSV,
       RK_BIAS, RK_OUT };

/* A rank-2 operand of one dtype read as (rows, width) with an explicit row pitch, the way
 * dflash_select reads its three planes at one row index. */
static long long dsp_plane(const RadTensor* t, uint32_t dtype, long long width, long long rows) {
    if (!t || !t->data || t->rank != 2) return -1;
    if (t->dtype != dtype) return -1;
    if (t->shape[1] < width || t->shape[0] < rows) return -1;
    const long long pitch = r4d_row_pitch(t);
    return (pitch >= width) ? pitch : -1;
}

/* A wide bf16 plane read eight columns a lane: the base of every row and the pitch must be
 * 16-byte aligned. */
static int dsp_vec_ok(const RadTensor* t, long long pitch) {
    return r4d_aligned(t->data, 16) && (pitch % 8) == 0;
}

extern "C" int r4d_rad_row_rms(const RadArgs* a, RadStream s) {
    const RadTensor *x = r4d_opt(a, RW_X), *y = r4d_opt(a, RW_RMS);
    if (!x || !y || !x->data || !y->data) return R4D_NO(RAD_E_INVAL);
    R4D_DT(x, RAD_BF16);
    R4D_DT(y, RAD_F32);
    const long long n = r4d_geti_or(a, "n", 0);
    const float eps = (float)r4d_getf(a, "eps", 1e-6);
    if (n <= 0 || (n % 8)) return R4D_NO(RAD_E_SHAPE);
    long long rows = 0;
    const long long x_ld = r4d_rows_pitch(x, n, &rows);
    if (x_ld < 0 || !r4d_contig(y)) return R4D_NO(RAD_E_STRIDE);
    /* The RMS plane carries the band's row count, as dflash_select takes M from its output. */
    const long long out_rows = r4d_numel(y);
    if (out_rows <= 0 || rows < out_rows) return R4D_NO(RAD_E_SHAPE);
    if (!dsp_vec_ok(x, x_ld)) return R4D_NO(RAD_E_STRIDE);
    hipLaunchKernelGGL(r4d_row_rms_kernel,
                       dim3((unsigned)((out_rows + DSP_WAVES - 1) / DSP_WAVES)), dim3(DSP_THREADS),
                       0, (hipStream_t)s, (const r4d_u16*)x->data, (float*)y->data, out_rows, (int)n,
                       x_ld, eps);
    return R4D_RAW((int)hipGetLastError());
}

extern "C" int r4d_rad_dspine_read(const RadArgs* a, RadStream s) {
    const RadTensor *prj = r4d_opt(a, RD_PRJ), *cb = r4d_opt(a, RD_CB), *anc = r4d_opt(a, RD_ANC),
                    *y = r4d_opt(a, RD_Y);
    if (!prj || !cb || !anc || !y) return R4D_NO(RAD_E_INVAL);
    R4D_DT(prj, RAD_BF16);
    R4D_DT(cb, RAD_BF16);
    R4D_DT(y, RAD_BF16);
    if (anc->dtype != RAD_I32 && anc->dtype != RAD_U32) return R4D_NO(RAD_E_DTYPE);
    const long long C = r4d_geti_or(a, "code_size", 0), block = r4d_geti_or(a, "block", 0);
    if (C <= 0 || (C % 8) || block <= 0) return R4D_NO(RAD_E_SHAPE);
    /* The codes carry the band's row count; the projection and the ids must cover it. */
    if (!r4d_contig(y) || (r4d_numel(y) % C)) return R4D_NO(RAD_E_STRIDE);
    const long long rows = r4d_numel(y) / C;
    const long long y_ld = dsp_plane(y, RAD_BF16, C, rows);
    if (y_ld < 0) return R4D_NO(RAD_E_SHAPE);
    long long p_rows = 0;
    const long long prj_ld = r4d_rows_pitch(prj, C, &p_rows);
    if (prj_ld < 0 || p_rows < rows) return R4D_NO(RAD_E_SHAPE);
    if (!r4d_contig(cb) || !r4d_contig(anc)) return R4D_NO(RAD_E_STRIDE);
    const long long n_cb = r4d_numel(cb) / C;
    if (n_cb <= 0 || r4d_numel(anc) < rows) return R4D_NO(RAD_E_SHAPE);
    if (!dsp_vec_ok(prj, prj_ld) || !dsp_vec_ok(y, y_ld) || !dsp_vec_ok(cb, C))
        return R4D_NO(RAD_E_STRIDE);
    /* The code's length is the whole message: sqrt(code_size), the reference's own expression. */
    hipLaunchKernelGGL(r4d_dspine_read_kernel,
                       dim3((unsigned)((rows + DSP_THREADS - 1) / DSP_THREADS)), dim3(DSP_THREADS), 0,
                       (hipStream_t)s, (const r4d_u16*)prj->data, (const r4d_u16*)cb->data,
                       (const int*)anc->data, (r4d_u16*)y->data, rows, (int)C, (int)block, n_cb,
                       (float)std::sqrt((float)C), prj_ld, y_ld);

    return R4D_RAW((int)hipGetLastError());
}

extern "C" int r4d_rad_dspine_gate(const RadArgs* a, RadStream s) {
    const RadTensor *pk = r4d_opt(a, RG_PK), *bias = r4d_opt(a, RG_BIAS), *y = r4d_opt(a, RG_Y);
    if (!pk || !bias || !y) return R4D_NO(RAD_E_INVAL);
    R4D_DT(pk, RAD_BF16);
    R4D_DT(bias, RAD_F32);
    R4D_DT(y, RAD_BF16);
    const long long R = r4d_geti_or(a, "rank", 0), block = r4d_geti_or(a, "block", 0);
    if (R <= 0 || (R % 8) || block <= 0) return R4D_NO(RAD_E_SHAPE);
    if (!r4d_contig(y) || (r4d_numel(y) % R)) return R4D_NO(RAD_E_STRIDE);
    const long long rows = r4d_numel(y) / R;
    const long long y_ld = dsp_plane(y, RAD_BF16, R, rows);
    if (y_ld < 0) return R4D_NO(RAD_E_STRIDE);
    const long long pk_ld = dsp_plane(pk, RAD_BF16, 3 * R, rows);
    if (pk_ld < 0) return R4D_NO(RAD_E_SHAPE);
    if (!r4d_contig(bias) || r4d_numel(bias) < R) return R4D_NO(RAD_E_SHAPE);
    if (!dsp_vec_ok(pk, pk_ld) || !dsp_vec_ok(y, y_ld)) return R4D_NO(RAD_E_STRIDE);
    const long long total = rows * (R / 8);
    hipLaunchKernelGGL(r4d_dspine_gate_kernel,
                       dim3((unsigned)((total + DSP_THREADS - 1) / DSP_THREADS)), dim3(DSP_THREADS),
                       0, (hipStream_t)s, (const r4d_u16*)pk->data, (const float*)bias->data,
                       (r4d_u16*)y->data, rows, (int)R, (int)block, pk_ld, y_ld);
    return R4D_RAW((int)hipGetLastError());
}

extern "C" int r4d_rad_dspine_write(const RadArgs* a, RadStream s) {
    const RadTensor *dl = r4d_opt(a, RWW_DL), *rms = r4d_opt(a, RWW_RMS), *f = r4d_opt(a, RWW_F),
                    *y = r4d_opt(a, RWW_Y);
    if (!dl || !rms || !f || !y) return R4D_NO(RAD_E_INVAL);
    R4D_DT(dl, RAD_BF16);
    R4D_DT(f, RAD_BF16);
    R4D_DT(y, RAD_BF16);
    R4D_DT(rms, RAD_F32);
    const long long n = r4d_geti_or(a, "n", 0);
    if (n <= 0 || (n % 8)) return R4D_NO(RAD_E_SHAPE);
    /* The output carries the band's row count, as the gate takes it from its message plane. */
    if (!r4d_contig(y) || (r4d_numel(y) % n)) return R4D_NO(RAD_E_STRIDE);
    const long long rows = r4d_numel(y) / n;
    const long long y_ld = dsp_plane(y, RAD_BF16, n, rows);
    if (y_ld < 0) return R4D_NO(RAD_E_STRIDE);
    /* The delta and the stream are pitched planes of the same rows; the magnitude is one f32 a row,
     * dense, as row_rms writes it. */
    const long long dl_ld = dsp_plane(dl, RAD_BF16, n, rows);
    const long long f_ld = dsp_plane(f, RAD_BF16, n, rows);
    if (dl_ld < 0 || f_ld < 0) return R4D_NO(RAD_E_SHAPE);
    if (!r4d_contig(rms) || r4d_numel(rms) < rows) return R4D_NO(RAD_E_SHAPE);
    if (!dsp_vec_ok(dl, dl_ld) || !dsp_vec_ok(f, f_ld) || !dsp_vec_ok(y, y_ld))
        return R4D_NO(RAD_E_STRIDE);
    const long long total = rows * (n / 8);
    hipLaunchKernelGGL(r4d_dspine_write_kernel,
                       dim3((unsigned)((total + DSP_THREADS - 1) / DSP_THREADS)), dim3(DSP_THREADS),
                       0, (hipStream_t)s, (const r4d_u16*)dl->data, (const float*)rms->data,
                       (const r4d_u16*)f->data, (r4d_u16*)y->data, rows, (int)n, dl_ld, f_ld, y_ld);
    return R4D_RAW((int)hipGetLastError());
}

extern "C" int r4d_rad_dspine_walk(const RadArgs* a, RadStream s) {
    const RadTensor* hid  = r4d_opt(a, RK_HID);
    const RadTensor* pk   = r4d_opt(a, RK_PK);
    const RadTensor* rms  = r4d_opt(a, RK_RMS);
    const RadTensor* cand = r4d_opt(a, RK_CAND);
    const RadTensor* anc  = r4d_opt(a, RK_ANC);
    const RadTensor* head = r4d_opt(a, RK_HEAD);
    const RadTensor* hscale = r4d_opt(a, RK_HSCALE);
    const RadTensor* nwt  = r4d_opt(a, RK_NWT);
    const RadTensor* tg   = r4d_opt(a, RK_TG);
    const RadTensor* tsv  = r4d_opt(a, RK_TSV);
    const RadTensor* bias = r4d_opt(a, RK_BIAS);
    const RadTensor* out  = r4d_opt(a, RK_OUT);
    if (!hid || !pk || !rms || !cand || !anc || !head || !nwt || !tg || !tsv || !bias || !out)
        return R4D_NO(RAD_E_INVAL);
    /* The head's dtype is what the two rows differ by, so it picks the instantiation: a bf16 head,
     * or E4M3 codes with a bf16 scale plane beside them. A bf16 caller has no scale to pass and
     * hands the head itself in that slot; this row never reads it. */
    const bool coded = head->dtype == RAD_F8E4M3;
    if (!coded && !hscale) return R4D_NO(RAD_E_INVAL);
    if (coded && (!hscale || !hscale->data)) return R4D_NO(RAD_E_INVAL);
    /* M comes from the output plane (one row a sequence), not the parameter: RadArgs carries the
     * band's bound for M, as in dflash_select. */
    if (out->rank != 2) return R4D_NO(RAD_E_SHAPE);
    const long long M = out->shape[0];
    const long long steps = r4d_geti_or(a, "steps", 0);
    const long long K = r4d_geti_or(a, "top_k", 0);
    const long long R = r4d_geti_or(a, "rank", 0);
    const long long H = r4d_geti_or(a, "n_embd", 0);
    const long long V = r4d_geti_or(a, "n_vocab", 0);
    if (M <= 0 || steps <= 0 || K <= 0 || R <= 0 || H <= 0 || V <= 0) return R4D_NO(RAD_E_INVAL);
    /* sa is a workgroup's LDS, and its f32 extent is what the card's 64 KiB allows. */
    if (K > DSP_MAX_K || R > DSP_MAX_R || H > DSP_MAX_H) return R4D_NO(RAD_E_SHAPE);
    if (R < DSP_WAVE || (R % DSP_WAVE) || (H % 8)) return R4D_NO(RAD_E_SHAPE);
    const long long rows = M * steps;
    const long long hid_ld  = dsp_plane(hid, RAD_BF16, H, rows);
    const long long pk_ld   = dsp_plane(pk, RAD_BF16, 3 * R, rows);
    const long long cand_ld = dsp_plane(cand, RAD_I32, K, rows);
    const long long out_ld  = dsp_plane(out, RAD_I32, steps, M);
    if (hid_ld < 0 || pk_ld < 0 || cand_ld < 0 || out_ld < 0) return R4D_NO(RAD_E_SHAPE);
    /* rms is one packed f32 a row of the same numbering. */
    if (!r4d_contig(rms) || r4d_numel(rms) < rows) return R4D_NO(RAD_E_SHAPE);
    /* The three vocabulary tables are read by global token id, so they must be whole and dense: a
     * row-sharded one would silently score another rank's rows. */
    R4D_DT(rms, RAD_F32);
    if (coded) R4D_DT(head, RAD_F8E4M3);
    else       R4D_DT(head, RAD_BF16);
    R4D_DT(nwt, RAD_F32);
    R4D_DT(tg, RAD_BF16);
    R4D_DT(tsv, RAD_BF16);
    R4D_DT(bias, RAD_F32);
    if (!r4d_contig(head) || !r4d_contig(nwt) || !r4d_contig(tg) || !r4d_contig(tsv) ||
        !r4d_contig(bias))
        return R4D_NO(RAD_E_STRIDE);
    if (r4d_numel(head) < V * H || r4d_numel(nwt) < H || r4d_numel(tg) < V * R ||
        r4d_numel(tsv) < V * 2 * R || r4d_numel(bias) < R)
        return R4D_NO(RAD_E_SHAPE);
    /* anchor is the step's token_ids (`block` ids a sequence, the anchor first), hence the stride. */
    const long long astr = r4d_geti_or(a, "anchor_stride", steps + 1);
    if (anc->dtype != RAD_I32 && anc->dtype != RAD_U32) return R4D_NO(RAD_E_DTYPE);
    if (astr < 1 || !r4d_contig(anc)) return R4D_NO(RAD_E_SHAPE);
    if (r4d_numel(anc) < (M - 1) * astr + 1) return R4D_NO(RAD_E_SHAPE);
    /* The head's rows and the draft rows are read eight wide a lane: bf16 halves or E4M3 bytes. */
    if (!dsp_vec_ok(head, H) || !dsp_vec_ok(hid, hid_ld)) return R4D_NO(RAD_E_STRIDE);
    /* The scale plane is the checkpoint's [ceil(V/128)][ceil(H/128)] bf16 grid, read at its own row
     * pitch (r4d_gemm_fp8a8.hip's `sw_ld`, which libr4d takes from the tensor's pitch). */
    long long hsc_ld = 0;
    if (coded) {
        R4D_DT(hscale, RAD_BF16);
        hsc_ld = dsp_plane(hscale, RAD_BF16, (H + 127) / 128, (V + 127) / 128);
        if (hsc_ld < 0) return R4D_NO(RAD_E_SHAPE);
        if (!r4d_aligned(hscale->data, 2)) return R4D_NO(RAD_E_STRIDE);
    }
#define R4D_DSP_WALK(FP8, HC, HS, HLD)                                                          \
    hipLaunchKernelGGL(r4d_dspine_walk_kernel<FP8>, dim3((unsigned)M), dim3(DSP_THREADS), 0,     \
                       (hipStream_t)s, (const r4d_u16*)hid->data, (const r4d_u16*)pk->data,      \
                       (const float*)rms->data, (const int*)cand->data, (const int*)anc->data,   \
                       (const r4d_u16*)head->data, (HC), (HS), (const float*)nwt->data,          \
                       (const r4d_u16*)tg->data, (const r4d_u16*)tsv->data,                      \
                       (const float*)bias->data, (int*)out->data, (int)steps, (int)K, (int)R,    \
                       (int)H, (int)V, (int)cand_ld, (int)hid_ld, (int)pk_ld, (int)out_ld,       \
                       (int)astr, (int)(HLD))
    if (coded)
        R4D_DSP_WALK(true, (const uint8_t*)head->data, (const uint16_t*)hscale->data, hsc_ld);
    else
        R4D_DSP_WALK(false, nullptr, nullptr, 0);
#undef R4D_DSP_WALK
    return R4D_RAW((int)hipGetLastError());
}
