/* r2d_attn_dense.hip -- unpaged dense attention on RDNA2 (attn_dense: bf16, head 64/128/256).
 *
 * What a vision tower and every encoder-style stack run, and what no hardware-neutral row carries
 * at bf16: libgeneric has the f32 head-256 encoder row, so a bf16 image tower has nowhere to go
 * without a device row of its own.
 *
 *   q   [tokens, q_heads,  head_dim]  bf16
 *   k   [tokens, kv_heads, head_dim]  bf16
 *   v   [tokens, kv_heads, head_dim]  bf16
 *   cu  [n_seq + 1]                   i32, each segment's rows are [cu[s], cu[s + 1])
 *   out [tokens, q_heads,  head_dim]  bf16
 *
 * One wave handles one (query row, query head): the lanes split the head, EPL = head_dim / 32
 * elements each, so a key is one wave reduction and the key range is a single streaming pass with
 * an online softmax. The mask is applied as bounds rather than per key, exactly as libref computes
 * them -- causal is j < i + 1, `window` cuts the low end, `window_right` the high end of a
 * non-causal layer, and `block` clips both to the row's chunk of its segment.
 *
 * This is the correctness-first shape: a decode-sized row per wave, so a 16k-token non-causal
 * tower re-reads its keys once per query row. A tower is a handful of layers run once per image,
 * and the alternative (a 64-row query tile sharing its K loads) is a flash-style kernel this row
 * would grow into, not one it starts as. Text layers here are causal and short.
 *
 * Numerics: q and K are widened exactly, the dot is f32 accumulated by the lanes and combined by a
 * wave butterfly, the softmax is f32, and only `out` is rounded once. libref takes two passes (a
 * max, then exp and accumulate); a one-pass online softmax differs from it in the last bits of the
 * rescale, not in the method.
 */
#include "r2d_args.h"
#include "r2d_common.h"
#include "r2d_plugin.h"

namespace {

__device__ __forceinline__ float dense_exp(float x) { return __builtin_amdgcn_exp2f(x * 1.4426950408889634f); }

template <int EPL>
__device__ __forceinline__ void dense_load(const uint16_t* __restrict__ p, float* __restrict__ v) {
    const uint32_t* w = (const uint32_t*)p;
#pragma unroll
    for (int i = 0; i < EPL / 2; ++i) {
        const uint32_t t = ldg_u32(w + i);
        v[2 * i]     = bf16w_lo(t);
        v[2 * i + 1] = bf16w_hi(t);
    }
}

/* rows * q_heads work items, 8 waves a block. */
template <int EPL>
__global__ __launch_bounds__(256) void attn_dense_kernel(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ k,
    const uint16_t* __restrict__ v, const int32_t* __restrict__ cus,
    uint16_t* __restrict__ out, int rows, int q_heads, int kv_heads, int gqa, int hd,
    int causal, int window, int wright, int block, int cdiv, float scale,
    int n_seq, int q_len) {
    constexpr int kEpl = EPL;
    const int lane = (int)threadIdx.x & (kWave - 1);
    const int wave = (int)threadIdx.x / kWave;
    const int unit = (int)blockIdx.x * 8 + wave;
    if (unit >= rows * q_heads) return;

    const int tok = unit / q_heads;
    const int h   = unit % q_heads;
    const int kh  = h / gqa;

    /* The owning segment, its bounds, and this row's index inside it. */
    int s = 0, b0 = 0, b1 = 0;
    if (cus) {
        while (s + 1 < n_seq && *(const volatile int32_t*)(cus + s + 1) / cdiv <= tok) ++s;
        b0 = *(const volatile int32_t*)(cus + s) / cdiv;
        b1 = *(const volatile int32_t*)(cus + s + 1) / cdiv;
    } else {
        /* No cu_seqlens: equal-length segments, the reading `q_len` names. */
        const int seg = q_len > 0 ? q_len : rows;
        s  = tok / seg;
        b0 = s * seg;
        b1 = b0 + seg;
        if (b1 > rows) b1 = rows;
    }
    if (tok < b0 || tok >= b1) return;

    long long jlo = b0;
    long long jhi = causal ? (long long)tok + 1 : (long long)b1;
    if (window > 0) {
        const long long lo = (long long)tok - window + 1;
        if (lo > jlo) jlo = lo;
        if (!causal) {
            const long long hi = (long long)tok + (wright > 0 ? wright : window);
            if (hi < jhi) jhi = hi;
        }
    }
    if (block > 0) {
        const long long blk = b0 + ((long long)tok - b0) / block * block;
        if (blk > jlo) jlo = blk;
        const long long bhi = blk + block;
        if (bhi < jhi) jhi = bhi;
    }
    if (jlo < b0) jlo = b0;
    if (jhi > b1) jhi = b1;

    uint16_t* op = out + (long long)tok * q_heads * hd + (long long)h * hd + lane * kEpl;
    if (jhi <= jlo) {
#pragma unroll
        for (int d = 0; d < kEpl; ++d) op[d] = 0;
        return;
    }

    float qv[kEpl];
    dense_load<EPL>(q + (long long)tok * q_heads * hd + (long long)h * hd + lane * kEpl, qv);

    float acc[kEpl];
#pragma unroll
    for (int d = 0; d < kEpl; ++d) acc[d] = 0.0f;

    float m = -INFINITY, l = 0.0f;
    const long long k_step = (long long)kv_heads * hd;
    const long long v_step = (long long)kv_heads * hd;
    const long long kh_off = (long long)kh * hd + lane * kEpl;

    for (long long j = jlo; j < jhi; ++j) {
        const uint16_t* kp = k + j * k_step + kh_off;
        float kv_[kEpl];
        dense_load<EPL>(kp, kv_);
        float dot = 0.0f;
#pragma unroll
        for (int d = 0; d < kEpl; ++d) dot = dot + qv[d] * kv_[d];
        dot = r2d_wave_sum(dot) * scale;

        const float mn = dot > m ? dot : m;
        const float a  = dense_exp(m - mn);
        const float w  = dense_exp(dot - mn);
        l = l * a + w;
        m = mn;
        dense_load<EPL>(v + j * v_step + kh_off, kv_);
#pragma unroll
        for (int d = 0; d < kEpl; ++d) acc[d] = acc[d] * a + w * kv_[d];
    }

    const float inv = l > 0.0f ? 1.0f / l : 0.0f;
#pragma unroll
    for (int d = 0; d < kEpl; d += 2) {
        const uint32_t w = (uint32_t)f32_to_bf16(acc[d] * inv) |
                           ((uint32_t)f32_to_bf16(acc[d + 1] * inv) << 16);
        ((uint32_t*)op)[d / 2] = w;
    }
}

}  /* namespace */

/* attn_dense schema: [q, k, v, cu_seqlens, out]. */
extern "C" int r2d_rad_attn_dense(const RadArgs* a, RadStream stream) {
    if (!a) return R2D_NO(RAD_E_INVAL);
    const RadTensor* Q  = r2d_opt(a, 0);
    const RadTensor* K  = r2d_opt(a, 1);
    const RadTensor* V  = r2d_opt(a, 2);
    const RadTensor* CU = r2d_opt(a, 3);
    const RadTensor* O  = r2d_opt(a, 4);
    if (!Q || !K || !V || !O) return R2D_NO(RAD_E_INVAL);
    if (Q->dtype != RAD_BF16 || K->dtype != RAD_BF16 || V->dtype != RAD_BF16 ||
        O->dtype != RAD_BF16)
        return R2D_NO(RAD_E_DTYPE);

    /* The `dtype` parameter must agree when it is spelled out; bf16 is what this row is. */
    const char* dts = r2d_gets(a, "dtype");
    if (dts && rad_dtype_parse(dts) != (uint32_t)RAD_BF16) return R2D_NO(RAD_E_DTYPE);

    const long long hd    = r2d_geti_or(a, "head_dim", r2d_dim(Q, -1));
    const long long gqa   = r2d_geti_or(a, "gqa", 1);
    const long long causal = r2d_geti_or(a, "causal", 0);
    const long long window = r2d_geti_or(a, "window", 0);
    const long long wright = r2d_geti_or(a, "window_right", 0);
    const long long block  = r2d_geti_or(a, "block", 0);
    const long long cdiv   = r2d_geti_or(a, "cu_div", 1);
    if (hd != 64 && hd != 128 && hd != 256) return R2D_NO(RAD_E_UNSUPPORTED);
    if (gqa < 1 || window < 0 || wright < 0 || block < 0 || cdiv < 1) return R2D_NO(RAD_E_SHAPE);
    if (wright > 0 && (causal || window == 0)) return R2D_NO(RAD_E_SHAPE);

    long long rows = 0, qh = 0, rows_k = 0, kvh = 0, rows_v = 0, kvhv = 0, rows_o = 0, oh = 0;
    if (!r2d_view3(Q, hd, &rows, &qh)) return R2D_NO(RAD_E_SHAPE);
    if (!r2d_view3(K, hd, &rows_k, &kvh)) return R2D_NO(RAD_E_SHAPE);
    if (!r2d_view3(V, hd, &rows_v, &kvhv)) return R2D_NO(RAD_E_SHAPE);
    if (!r2d_view3(O, hd, &rows_o, &oh)) return R2D_NO(RAD_E_SHAPE);
    if (kvh != kvhv || rows_k != rows || rows_v != rows || rows_o != rows || oh != qh)
        return R2D_NO(RAD_E_SHAPE);
    if (rows <= 0 || qh <= 0 || kvh <= 0 || qh % gqa != 0 || qh / gqa != kvh)
        return R2D_NO(RAD_E_SHAPE);

    long long n_seq = 1, q_len = rows;
    if (CU) {
        if (CU->dtype != RAD_I32 && CU->dtype != RAD_U32) return R2D_NO(RAD_E_DTYPE);
        if (CU->rank < 1 || CU->stride[CU->rank - 1] != 1) return R2D_NO(RAD_E_STRIDE);
        const long long n = CU->shape[CU->rank - 1];
        if (n < 2) return R2D_NO(RAD_E_SHAPE);
        n_seq = n - 1;
        q_len = 0;
    }

    const float dflt_scale = 1.0f / std::sqrt((float)hd);
    const float scale = (float)rad_args_getf_or(a, "scale", (double)dflt_scale);

    const long long units = rows * qh;
    const dim3 grid((unsigned)((units + 7) / 8));
    const dim3 blk(256u);
    const hipStream_t st = (hipStream_t)stream;
#define R2D_DENSE(EPL)                                                                            \
    do {                                                                                          \
        attn_dense_kernel<EPL><<<grid, blk, 0, st>>>(                                              \
            (const uint16_t*)Q->data, (const uint16_t*)K->data, (const uint16_t*)V->data,          \
            CU ? (const int32_t*)CU->data : nullptr, (uint16_t*)O->data, (int)rows, (int)qh,       \
            (int)kvh, (int)gqa, (int)hd, (int)causal, (int)window, (int)wright, (int)block,        \
            (int)cdiv, scale, (int)n_seq, (int)q_len);                                            \
    } while (0)

    if (hd == 64)       R2D_DENSE(2);
    else if (hd == 128) R2D_DENSE(4);
    else                R2D_DENSE(8);
#undef R2D_DENSE

    return hipGetLastError() == hipSuccess ? RAD_OK : R2D_NO(RAD_E_DEVICE);
}
