/* embed_exl3i.hip -- the device row of embed_exl3i (embed_exl3i.h): one workgroup of 256 threads a (token, 128
 * columns). The 64 tiles of the token's 128 x 128 block go to LDS as stored (8 strips x 8 tiles, m / 2 words each);
 * thread t takes column t % 128 and the block rows of half t / 128, decodes its 64 values one at a time from the ring
 * (exl3i_decode.h's state windows, the codebook as the oracle's) and sums them with the token's Hadamard signs, rows
 * ascending; then the two halves, the butterfly and the scales in the host row's order, so the two give the same bits.
 * Nothing is expanded: the record, suh and svh are read where the container put them. */
#include <cstring>
#include <hip/hip_runtime.h>

#include "embed_exl3i.h"
#include "exl3dense_device.hip.h"
#include "exl3i_decode.h"
#include "rad_plugin.h"

namespace {

using namespace exl3dense_kernel;

/* exl3_tile_to_pos: tile row r (k axis), column c (n axis) -> ring position */
__device__ __forceinline__ int tile_pos(int r, int c) {
    const int lane = 4 * (c % 8) + (r % 8) / 2;
    const int j = 4 * (c / 8) + ((r & 1) | ((r >> 3) << 1));
    return 8 * lane + j;
}

/* exl3i_codebook_value's f32 value of one state (mul1's fp16, its int8 grid or its int4 grid). */
template <int CB>
__device__ __forceinline__ float cb_value(unsigned state) {
    const float v = half_to_float(codebook_value(state, EXL3_CB_MUL1));
    if constexpr (CB == EXL3I_CB_MUL1) {
        return v;
    } else if constexpr (CB == EXL3I_CB_MUL1I8) {
        const float s4 = 4.0f * half_to_float(kMul1KInv), inv = 1.0f / s4;
        const float q = fminf(fmaxf(rintf(__fmul_rn(v, inv)), -127.0f), 127.0f);
        return half_to_float(f32_to_f16(__fmul_rn(q, s4)));
    } else {
        const float st = EXL3I_I4_ST, inv4 = EXL3I_I4_INV;
        const float q = fminf(fmaxf(rintf(__fsub_rn(__fmul_rn(v, inv4), 0.5f)), -8.0f), 7.0f);
        return half_to_float(f32_to_f16(__fmul_rn(__fadd_rn(q, 0.5f), st)));
    }
}

template <int CB>
__global__ __launch_bounds__(256) void embed_exl3i_kernel(EmbedExl3iCall c) {
    __shared__ unsigned words[32 * EXL3I_M_MAX];   /* 8 strips x 8 tiles x m / 2 words */
    __shared__ float part[128];
    __shared__ float v[128];
    const int t = (int)threadIdx.x, col = t & 127, half = t >> 7;
    const long long mi = blockIdx.x;
    const int g = (int)blockIdx.y;   /* columns [128 g, 128 g + 128) */
    unsigned short* xr = c.x + mi * c.x_pitch + 128LL * g;
    const long long id = c.tokens[mi];
    if (id < 0 || id >= c.n_vocab) {
        if (t < 128) xr[col] = 0;
        return;
    }
    const long long n = embed_exl3i_row(id, c.n_vocab, c.r16), b = n >> 7;
    const int j = (int)(n & 127), W = c.m >> 1, sw = 8 * W;
    for (int i = t; i < 8 * sw; i += 256) {
        const int st = i / sw;
        words[i] = c.record[(b * 8 + st) * c.row_words + (long long)g * sw + (i - st * sw)];
    }
    /* this thread's 16 ring windows (tile row col % 16, tile columns 0..15): the same in every strip */
    const int rt = col & 15, ka = c.m >> 4, nb = c.m & 15, R = 16 * c.m;
    int wa[16], wb[16];
    unsigned sh[16], salt[16];
#pragma unroll
    for (int ct = 0; ct < 16; ++ct) {
        const int p = tile_pos(rt, ct), q = p & 15;
        const int S = ka * (p + 1) + (p >> 4) * nb + (((q + 1) * nb) >> 4);   /* ring bits read through p */
        int start = S - 16;
        if (start < 0) start += R;
        wa[ct] = start >> 5;
        wb[ct] = wa[ct] + 1 == W ? 0 : wa[ct] + 1;
        sh[ct] = 48u - (unsigned)(start & 31);
        const int d = ka + ((((q + 1) * nb) >> 4) - ((q * nb) >> 4));
        salt[ct] = d ? 0u : (0x9E37u * (unsigned)(q + 1)) & 0xFFFFu;
    }
    __syncthreads();
    float acc = 0.f;
    const unsigned* tw0 = words + (col >> 4) * W;
    for (int s4 = 0; s4 < 4; ++s4) {
        const int st = half * 4 + s4;
        const unsigned* tw = tw0 + st * sw;
#pragma unroll
        for (int ct = 0; ct < 16; ++ct) {
            const int r = st * 16 + ct;
            const unsigned long long w2 = ((unsigned long long)tw[wa[ct]] << 32) | tw[wb[ct]];
            const unsigned state = ((unsigned)(w2 >> sh[ct]) & 0xFFFFu) ^ salt[ct];
            const float x = cb_value<CB>(state);
            acc = (__popc((unsigned)(j & r)) & 1) ? acc - x : acc + x;
        }
    }
    if (half) part[col] = acc;
    __syncthreads();
    if (!half) v[col] = acc + part[col];
    __syncthreads();
    for (int h = 1; h < 128; h <<= 1) {
        float p = 0.f, q = 0.f;
        const bool lo = t < 128 && (t & h) == 0;
        if (lo) { p = v[t]; q = v[t + h]; }
        __syncthreads();
        if (lo) { v[t] = p + q; v[t + h] = p - q; }
        __syncthreads();
    }
    if (!half)
        xr[col] = f32_to_bf16(__fmul_rn(__fmul_rn(__fmul_rn(v[col], 0.0078125f), half_to_float(c.suh[128 * g + col])),
                                        half_to_float(c.svh[n])));
}

}  /* namespace */

extern "C" int embed_exl3i_device_launch(const RadArgs* a, RadStream stream) {
    EmbedExl3iCall c;
    memset(&c, 0, sizeof c);   /* no stack garbage in the padding: a recorded launch replays byte for byte */
    const int rc = embed_exl3i_args(a, &c);
    if (rc != RAD_OK) return rc;
    if (c.M <= 0) return RAD_OK;
    if (c.M > 0x7fffffffLL || c.n_embd / 128 > 65535) return RAD_E_SHAPE;
    const dim3 grid((unsigned)c.M, (unsigned)(c.n_embd / 128));
    switch (c.cb) {
    case EXL3I_CB_MUL1:   hipLaunchKernelGGL(embed_exl3i_kernel<EXL3I_CB_MUL1>, grid, dim3(256), 0, (hipStream_t)stream, c); break;
    case EXL3I_CB_MUL1I8: hipLaunchKernelGGL(embed_exl3i_kernel<EXL3I_CB_MUL1I8>, grid, dim3(256), 0, (hipStream_t)stream, c); break;
    case EXL3I_CB_MUL1I4: hipLaunchKernelGGL(embed_exl3i_kernel<EXL3I_CB_MUL1I4>, grid, dim3(256), 0, (hipStream_t)stream, c); break;
    default: return RAD_E_INVAL;
    }
    return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}
