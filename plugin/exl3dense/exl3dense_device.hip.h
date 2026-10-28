/* exl3dense_device.hip.h -- the device parts both exl3dense kernels share: the codebook, the tile
 * geometry, the canonical-plane bit reader, the normalised Hadamard and the two roundings.
 *
 * One definition, because the dequant kernel and the fused linear must decode the same weight the
 * same way: any divergence here is a second spelling of exl3_decode.c, which is the oracle.
 */
#ifndef EXL3DENSE_DEVICE_HIP_H
#define EXL3DENSE_DEVICE_HIP_H

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#include "exl3dense.h"

namespace exl3dense_kernel {

/* exl3_decode.c's two fp16 constants, by their bits (codebook.cuh). */
constexpr unsigned short kMul1KInv  = 0x1EEEu;   /* ~1/147.7 */
constexpr unsigned short kMul1KBias = 0xC931u;   /* ~-10.39 */

__device__ __forceinline__ float half_to_float(unsigned short h) {
    return __half2float(__ushort_as_half(h));
}

/* rad_bf16_to_f32: a bf16 is the top half of the f32 of the same bits. */
__device__ __forceinline__ float bf16_to_float(unsigned short h) {
    return __uint_as_float((unsigned)h << 16);
}

/* exl3_codebook_value, with the one rounding exllamav3's fp16 instructions make. mul1 is the
 * 0x83DCD12D marker's codebook, never a multiplier on the weight. */
__device__ __forceinline__ unsigned short codebook_value(unsigned state, int codebook) {
    unsigned x = state & 0xFFFFu;
    if (codebook == EXL3_CB_MUL1) {
        const unsigned h = x * EXL3_MUL1_MARKER;
        const unsigned s = (h & 0xFFu) + ((h >> 8) & 0xFFu) + ((h >> 16) & 0xFFu) + (h >> 24);
        const __half a = __float2half_rn((float)(1024u + s));
        const __half kinv = __ushort_as_half(kMul1KInv);
        const __half kbias = __ushort_as_half(kMul1KBias);
        return __half_as_ushort(__hfma(a, kinv, kbias));
    }
    if (codebook == EXL3_CB_MCG) x *= EXL3_MCG_MARKER;
    else x = x * 89226354u + 64248484u;
    x = (x & 0x8FFF8FFFu) ^ 0x3B603B60u;
    return __half_as_ushort(__hadd(__ushort_as_half((unsigned short)(x & 0xFFFFu)),
                                   __ushort_as_half((unsigned short)(x >> 16))));
}

__device__ __forceinline__ void pos_to_tile(int p, int* r, int* c) {
    static const int off[4] = { 0, 1, 8, 9 };
    const int lane = p / 8, j = p % 8;
    *r = 2 * (lane % 4) + off[j % 4];
    *c = lane / 4 + 8 * (j / 4);
}

/* One K-bit symbol of the canonical codes plane, element (i, j), LSB-first along the row. */
__device__ __forceinline__ unsigned codes_get(const unsigned char* codes, long long row_bytes,
                                              int bits, long long i, long long j) {
    const unsigned char* row = codes + i * row_bytes;
    long long b = j * bits;
    unsigned v = 0;
    for (int t = 0; t < bits; ++t, ++b) v |= (unsigned)((row[b >> 3] >> (b & 7)) & 1u) << t;
    return v;
}

/* The 16-bit state ending at symbol p, circular within the tile (exl3_tile_states). */
__device__ __forceinline__ unsigned tile_state(const unsigned char* sym, int bits, int p) {
    const int back = (16 + bits - 1) / bits;
    const unsigned mask = (1u << bits) - 1u;
    unsigned acc = 0;
    for (int i = back - 1; i >= 0; --i)
        acc = (acc << bits) | (sym[(p - i + EXL3_TILE_POS) % EXL3_TILE_POS] & mask);
    return acc & 0xFFFFu;
}

constexpr float kHadScale = 0.08838834764831844055f;   /* (float)(1/sqrt(128)) */

/* exl3_had128 over one row's 128 values: stages 1, 2, .. 64 in f32, then one scale multiply. */
__device__ __forceinline__ void had128_row(float* x) {
    for (int h = 1; h < 128; h <<= 1)
        for (int i = 0; i < 128; i += 2 * h)
            for (int j = i; j < i + h; ++j) {
                const float a = x[j], b = x[j + h];
                x[j] = a + b;
                x[j + h] = a - b;
            }
    for (int i = 0; i < 128; ++i) x[i] *= kHadScale;
}

/* One 128-vector in shared memory, whole workgroup. `tid` < 64 handles one pair a stage. */
__device__ __forceinline__ void had128_shared(float* col, int tid) {
    for (int h = 1; h < 128; h <<= 1) {
        if (tid < 64) {
            const int block = tid / h, off = tid % h;
            const int i = block * (2 * h) + off;
            const float a = col[i], b = col[i + h];
            col[i] = a + b;
            col[i + h] = a - b;
        }
        __syncthreads();
    }
    col[tid] *= kHadScale;
    __syncthreads();
}

/* Decode the 128x128 trellis block whose output rows start at n0 and whose input columns start at
 * k0 into `what[n_local * 128 + k_local]`, the exact fp16 bits of W_hat. `sym` is EXL3_TILE_POS
 * bytes of shared scratch; the whole workgroup takes part and the caller synchronises afterwards.
 * This is exl3_decode_what_rows' gather, tile by tile. */
__device__ __forceinline__ void decode_what_block(const unsigned char* codes, long long codes_rb,
                                                  int bits, int codebook, long long n0,
                                                  long long k0, unsigned char* sym,
                                                  unsigned short* what) {
    const int tid = (int)threadIdx.x;
    for (int t = 0; t < 64; ++t) {
        const int tk = t & 7, tn = t >> 3;
        const long long nb = n0 + tn * 16, kb = k0 + tk * 16;
        for (int p = tid; p < EXL3_TILE_POS; p += 128) {
            int r, c;
            pos_to_tile(p, &r, &c);
            sym[p] = (unsigned char)codes_get(codes, codes_rb, bits, nb + c, kb + r);
        }
        __syncthreads();
        for (int p = tid; p < EXL3_TILE_POS; p += 128) {
            int r, c;
            pos_to_tile(p, &r, &c);
            what[(tn * 16 + c) * 128 + tk * 16 + r] =
                codebook_value(tile_state(sym, bits, p), codebook);
        }
        __syncthreads();
    }
}

/* The same block from the TILE-STREAM RECORD (exl3dense_rec.h): tile (tk, tn) is 8*bits MSB-first
 * u32 words at rec + (tk * nt + tn) * 8 * bits, tiles k-major, `nt` = N / 16. Symbol p of a tile is
 * stream bits [p * bits, (p + 1) * bits), so the fill is a bit-field read, not codes_get's gather
 * across 16 rows. `what` comes out exactly as decode_what_block's. */
__device__ __forceinline__ void decode_what_block_rec(const unsigned* rec, long long nt, int bits,
                                                      int codebook, long long n0, long long k0,
                                                      unsigned char* sym, unsigned short* what) {
    const int tid = (int)threadIdx.x;
    const unsigned mask = (1u << bits) - 1u;
    const int words = 8 * bits;
    for (int t = 0; t < 64; ++t) {
        const int tk = t & 7, tn = t >> 3;
        const unsigned* tw = rec + ((k0 / 16 + tk) * nt + (n0 / 16 + tn)) * words;
        for (int p = tid; p < EXL3_TILE_POS; p += 128) {
            const int b = p * bits, wi = b >> 5, sh = b & 31;
            const unsigned long long v =
                ((unsigned long long)tw[wi] << 32) | (wi + 1 < words ? tw[wi + 1] : 0u);
            sym[p] = (unsigned char)((unsigned)(v >> (64 - sh - bits)) & mask);
        }
        __syncthreads();
        for (int p = tid; p < EXL3_TILE_POS; p += 128) {
            int r, c;
            pos_to_tile(p, &r, &c);
            what[(tn * 16 + c) * 128 + tk * 16 + r] =
                codebook_value(tile_state(sym, bits, p), codebook);
        }
        __syncthreads();
    }
}

/* The core dtype of a K-bit canonical codes plane (exl3dense.h's exl3dense_codes_dtype is host
 * code; the device checks the joined entry the same way). */
__device__ __forceinline__ unsigned codes_dtype_of(int bits) {
    const unsigned dt[9] = { RAD_DT_INVALID, RAD_DT_INVALID, RAD_U2, RAD_U3, RAD_U4,
                             RAD_U5, RAD_U6, RAD_U7, RAD_U8 };
    return bits >= 2 && bits <= 8 ? dt[bits] : (unsigned)RAD_DT_INVALID;
}

/* rad_f32_to_bf16's IEEE RNE rule, bit for bit. */
__device__ __forceinline__ unsigned short f32_to_bf16(float f) {
    const unsigned u = __float_as_uint(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (unsigned short)((u >> 16) | 0x0040u);
    return (unsigned short)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

/* rad_f32_to_f16: IEEE RNE, subnormals kept, overflow to infinity -- the host's algorithm, written
 * out rather than left to __float2half_rn. The hardware conversion is the same rounding, but the
 * compiler is free to fuse the multiply that feeds it into one mixed-precision FMA
 * (`v_fma_mixlo_f16`), which rounds the exact product once where the contract rounds the f32
 * product and then the f16 value. That double rounding is visible: one element in 8448 differed by
 * 1 ulp against the host reference before this became integer arithmetic. */
__device__ __forceinline__ unsigned short f32_to_f16(float f) {
    const unsigned u = __float_as_uint(f);
    const unsigned s = (u >> 16) & 0x8000u;
    const unsigned a = u & 0x7fffffffu;
    if (a >= 0x7f800000u)
        return (unsigned short)(s | 0x7c00u | (a > 0x7f800000u ? ((a >> 13) & 0x3ffu) | 0x200u : 0u));
    if (a >= 0x47800000u) return (unsigned short)(s | 0x7c00u);
    if (a < 0x33000000u) return (unsigned short)s;
    {
        const int e = (int)(a >> 23) - 127;
        unsigned m = a & 0x7fffffu;
        if (e < -14) {
            const int sh = -14 - e + 13;
            unsigned lo, q, half;
            m |= 0x800000u;
            lo = m & ((1u << sh) - 1u);
            q = m >> sh;
            half = 1u << (sh - 1);
            if (lo > half || (lo == half && (q & 1u))) ++q;
            return (unsigned short)(s | q);
        }
        {
            unsigned q = m >> 13;
            const unsigned lo = m & 0x1fffu;
            unsigned he;
            if (lo > 0x1000u || (lo == 0x1000u && (q & 1u))) ++q;
            he = (unsigned)(e + 15);
            if (q == 0x400u) { q = 0; ++he; }
            if (he >= 0x1fu) return (unsigned short)(s | 0x7c00u);
            return (unsigned short)(s | (he << 10) | q);
        }
    }
}

}  /* namespace exl3dense_kernel */

#endif  /* EXL3DENSE_DEVICE_HIP_H */
