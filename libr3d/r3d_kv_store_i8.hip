/* Derived from libhalo/halo_model_bf16.hip, itself derived from libr4d/r4d_model_bf16.hip by the
 * libhalo rename transform (2026-10-26). The int8 KV store is libhalo's kv_store_i8 kernel, ported
 * to libr3d's primitives: one workgroup a (token, head), one dim a lane, the block reduction
 * through LDS. The arithmetic is libref's ref_kv_store / kv_i8_put (libref/ref_attn.cpp), which
 * kbench checks: the scale is the head's absmax / 127 rounded to f16 (clamped at 515 so 127 times
 * it stays an f16), the codes round(x / scale) against the rounded scale, clamped to +-127, and an
 * all-zero head stores scale 0 and codes 0. A negative or out-of-range slot stores nothing.
 *
 * The cache row is [K codes, V codes, K scale, V scale]: 2 * head_dim + 4 bytes.
 */

#include "r3d.h"
#include "r3d_args.h"
#include "r3d_common.h"
#include "r3d_launch.h"

#include <cmath>

namespace {

// The int8 store (abi/rad_builder.h): a head's K and its V each as int8 codes against one f16
// scale, the head's absmax / 127, written after the codes. One workgroup a (token, head) and one
// dim a lane, so the absmax is a block reduction through LDS. The scale is rounded to f16 first
// and the codes are taken against the rounded value, which is what a reader multiplies by; it is
// clamped so 127 times it stays an f16. An all-zero head stores scale 0 and codes 0.
//
// kv_i8_quant is a lane's part of that: its K and V codes and the head's two scales. It holds the
// block's barrier, so every lane of the block calls it, a padding row's included.
struct KvI8 { uint8_t k, v; uint16_t ks, vs; };
__device__ __forceinline__ KvI8 kv_i8_quant(const uint16_t* __restrict__ k,
                                            const uint16_t* __restrict__ v, uint32_t head_dim,
                                            uint32_t k_ld, uint32_t v_ld, float (*s_m)[32]) {
    const uint32_t t = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    const bool in = d < head_dim;
    const float kf = in ? bf16_to_f32(k[(size_t)t * k_ld + (size_t)h * head_dim + d]) : 0.0f;
    const float vf = in ? bf16_to_f32(v[(size_t)t * v_ld + (size_t)h * head_dim + d]) : 0.0f;
    float km = wave_max(fabsf(kf)), vm = wave_max(fabsf(vf));
    if ((d & 31u) == 0u) { s_m[0][d >> 5] = km; s_m[1][d >> 5] = vm; }
    __syncthreads();
    km = 0.0f; vm = 0.0f;
    for (uint32_t w = 0; w < blockDim.x / 32u; ++w) {
        km = fmaxf(km, s_m[0][w]);
        vm = fmaxf(vm, s_m[1][w]);
    }
    const __fp16 k16 = (__fp16)fminf(km / 127.0f, 515.0f);
    const __fp16 v16 = (__fp16)fminf(vm / 127.0f, 515.0f);
    const float ksc = (float)k16, vsc = (float)v16;
    const float kr = ksc > 0.0f ? rintf(kf / ksc) : 0.0f;
    const float vr = vsc > 0.0f ? rintf(vf / vsc) : 0.0f;
    KvI8 q;
    q.k  = (uint8_t)(int8_t)(int)fminf(fmaxf(kr, -127.0f), 127.0f);
    q.v  = (uint8_t)(int8_t)(int)fminf(fmaxf(vr, -127.0f), 127.0f);
    q.ks = __builtin_bit_cast(uint16_t, k16);
    q.vs = __builtin_bit_cast(uint16_t, v16);
    return q;
}
// A lane's bytes into a token's row of a head.
__device__ __forceinline__ void kv_i8_put(uint8_t* __restrict__ c, uint32_t head_dim, KvI8 q) {
    const uint32_t d = threadIdx.x;
    c[d]            = q.k;
    c[head_dim + d] = q.v;
    if (d == 0u) {
        *(uint16_t*)(c + 2 * head_dim)     = q.ks;
        *(uint16_t*)(c + 2 * head_dim + 2) = q.vs;
    }
}

#define R3D_KVI_PARAMS                                                                            \
    const uint16_t* __restrict__ k, const uint16_t* __restrict__ v,                              \
    const int32_t* __restrict__ slot, uint8_t* __restrict__ kv, uint32_t head_dim,               \
    uint32_t kv_heads, uint32_t block_size, uint32_t n_blocks, uint32_t k_ld, uint32_t v_ld
#define R3D_KVI_ARGS k, v, slot, kv, head_dim, kv_heads, block_size, n_blocks, k_ld, v_ld
__device__ __forceinline__ void kv_store_i8_body(R3D_KVI_PARAMS, float (*s_m)[32]) {
    const uint32_t t = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    const KvI8 q = kv_i8_quant(k, v, head_dim, k_ld, v_ld, s_m);
    const int32_t s = slot[t];
    if (d >= head_dim || s < 0 || (uint32_t)s / block_size >= n_blocks) return;
    const uint32_t blk = (uint32_t)s / block_size, off = (uint32_t)s % block_size;
    const size_t row = 2 * (size_t)head_dim + 4;
    kv_i8_put(kv + (((size_t)blk * kv_heads + h) * block_size + off) * row, head_dim, q);
}
__global__ __launch_bounds__(1024) void r3d_kv_store_i8_kernel(R3D_KVI_PARAMS) {
    __shared__ float s_m[2][32];
    kv_store_i8_body(R3D_KVI_ARGS, s_m);
}
#undef R3D_KVI_ARGS
#undef R3D_KVI_PARAMS

}  // namespace

/* Its operands: bf16 k / v, an i32 slot mapping and an int8 cache whose last extent is a token's
 * row, 2 * head_dim + 4 bytes. One workgroup a (token, head), head_dim rounded up to whole waves.
 * The cache is INOUT: only the mapped slots are written. The reference refuses a slot naming a
 * block past the cache on the host; the slots are in device memory, so the bound travels as
 * `n_blocks` and the kernel drops such a slot. */
extern "C" int r3d_rad_kv_store_i8(const RadArgs* a, RadStream s) {
    const RadTensor* k = r3d_opt(a, 0);
    const RadTensor* v = r3d_opt(a, 1);
    const RadTensor* sm = r3d_opt(a, 2);
    const RadTensor* kv = r3d_opt(a, 3);
    if (!k || !v || !sm || !kv) return R3D_NO(RAD_E_INVAL);
    if (k->dtype != RAD_BF16 || v->dtype != RAD_BF16 || sm->dtype != RAD_I32)
        return R3D_NO(RAD_E_DTYPE);
    if (kv->dtype != RAD_I8) return R3D_NO(RAD_E_DTYPE);

    const long long head_dim = r3d_geti_or(a, "head_dim", 0);
    const long long kv_heads = r3d_geti_or(a, "n_head_kv", 0);
    const long long block_size = r3d_geti_or(a, "block_size", 0);
    if (head_dim <= 0 || kv_heads <= 0 || block_size <= 0) return R3D_NO(RAD_E_SHAPE);
    if (head_dim % 4 || head_dim > 1024) return R3D_NO(RAD_E_SHAPE);

    /* The kernel writes dense rows, so the cache must be the rank-4 form the shape hook
     * describes: [n_blocks, kv_heads, block_size, 2 * head_dim + 4], contiguous. */
    if (kv->rank != 4) return R3D_NO(RAD_E_SHAPE);
    if (!r3d_contig(kv)) return R3D_NO(RAD_E_STRIDE);
    if (r3d_dim(kv, 1) != kv_heads || r3d_dim(kv, 2) != block_size ||
        r3d_dim(kv, 3) != 2 * head_dim + 4)
        return R3D_NO(RAD_E_SHAPE);
    const long long n_blocks = r3d_dim(kv, 0);

    const long long width = kv_heads * head_dim;
    long long Mk = 0, Mv = 0;
    const long long k_ld = r3d_rows_pitch(k, width, &Mk);
    const long long v_ld = r3d_rows_pitch(v, width, &Mv);
    if (k_ld < 0 || v_ld < 0 || k_ld > 0xffffffffLL || v_ld > 0xffffffffLL)
        return R3D_NO(RAD_E_STRIDE);
    const long long T = r3d_numel(sm);
    if (T <= 0 || Mk < T || Mv < T) return R3D_NO(RAD_E_SHAPE);

    const uint32_t thr = (uint32_t)((head_dim + 31) / 32 * 32);
    R3D_KLAUNCH(R3D_KNAME(r3d_kv_store_i8_kernel), dim3((uint32_t)T, (uint32_t)kv_heads),
                dim3(thr), (hipStream_t)(uintptr_t)s,
                (const uint16_t*)(uintptr_t)r3d_addr(k),
                (const uint16_t*)(uintptr_t)r3d_addr(v),
                (const int32_t*)(uintptr_t)r3d_addr(sm),
                (uint8_t*)(uintptr_t)r3d_addr(kv), (uint32_t)head_dim,
                (uint32_t)kv_heads, (uint32_t)block_size, (uint32_t)n_blocks,
                (uint32_t)k_ld, (uint32_t)v_ld);
    return RAD_OK;
}
