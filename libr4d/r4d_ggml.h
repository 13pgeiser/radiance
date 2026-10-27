// Shared device code for the GEMMs over llama.cpp's Q8_0, Q4_K and Q6_K (gemm_nt_q at q8_0a16,
// q4_ka16 and q6_ka16): one policy per form over the stored form r4d_layout.cpp writes (section
// "ggml": the planes' own bytes, codes in fragment order, scales raw in per-superblock records), so
// a kernel body is written once and instantiated per form.
//
// A policy serves one lane of one 16-row n-tile, the lane's weight row being n0 + lane % 16:
//
//   GS, UNIT, KPB, MIN   K per first-level scale, per scale record (a split takes whole units),
//                        per code load; whether the form subtracts a minimum
//   at(...)              the lane's pointers at a split's first K
//   rec(w, u)            unit u's scale record; codes(w, u, b) its b-th code load
//   bfrag(c, s)          k step s of a code load as an f16 WMMA B fragment, the codes exact
//   S(r, j), O(r, j)     group j's scale and minimum in f32, formed here: an f16 times a 6- or
//                        8-bit integer, exact (the layout stores the factors, r4d_layout.cpp)
//
// Codes to f16. `0x6400 | b` is exactly the f16 of 1024 + b, so a v_perm_b32 pairs two code bytes
// with that exponent byte and one v_pk_add_f16 of -(1024 + offset) leaves the code: |code| <= 128
// at every form, exact in f16, so the WMMA's products are exact. The offset is what makes a byte
// non-negative: Q8_0's sign flip (offset 128), Q6_K's bit 5 flip (32), none at Q4_K's u4.
//
// Also built for tests/r4d_emu: f16 as _Float16 vectors and bit casts rather than hip_fp16.h, and
// no inline assembly.
#pragma once
#include <hip/hip_runtime.h>
#include "r4d_common.h"
#include "r4d_ggml_form.h"
#include <cstdint>

typedef _Float16 ggml_v8h __attribute__((ext_vector_type(8)));
typedef _Float16 ggml_h2  __attribute__((ext_vector_type(2)));
typedef unsigned ggml_u4  __attribute__((ext_vector_type(4)));
typedef unsigned ggml_u2  __attribute__((ext_vector_type(2)));

// Address-space-qualified so the loads stay global_load, not flat_load (see
// r4d_gemm_w4a16_nt_m64.hip).
typedef __attribute__((address_space(1))) const ggml_u4* ggml_gu4;
typedef __attribute__((address_space(1))) const ggml_u2* ggml_gu2;

__device__ __forceinline__ v8f ggml_mma(ggml_v8h a, ggml_v8h b, v8f c) {
  return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
}

__device__ __forceinline__ float ggml_h2f(uint32_t h) {
  return (float)__builtin_bit_cast(_Float16, (uint16_t)h);
}

// Two dwords of code bytes, t0 holding fragment elements 0..3 and t1 elements 4..7, as one f16 B
// fragment. `nz` is -(1024 + offset) in both halves.
__device__ __forceinline__ ggml_v8h ggml_frag(uint32_t t0, uint32_t t1, uint32_t nz) {
  const uint32_t K64 = 0x64646464u;
  union { uint32_t u[4]; ggml_h2 h2[4]; ggml_v8h f; } x;
  x.u[0] = __builtin_amdgcn_perm(K64, t0, 0x05010400u);   // elements 0, 1
  x.u[1] = __builtin_amdgcn_perm(K64, t0, 0x05030402u);   // elements 2, 3
  x.u[2] = __builtin_amdgcn_perm(K64, t1, 0x05010400u);   // elements 4, 5
  x.u[3] = __builtin_amdgcn_perm(K64, t1, 0x05030402u);   // elements 6, 7
  const ggml_h2 z = __builtin_bit_cast(ggml_h2, nz);
#pragma unroll
  for (int i = 0; i < 4; i++) x.h2[i] += z;
  return x.f;
}

// Bit j of a 4-bit mask to bit 4 of byte j (r4d_gemm_w5a16_nt_m64.hip's spread16).
__device__ __forceinline__ uint32_t ggml_spread16(uint32_t n) {
  return ((n * 0x00204081u) & 0x01010101u) << 4;
}

// The u6 field j of a 48-bit run of eight, lowest bits first, as the u6 planes pack it.
__device__ __forceinline__ uint32_t ggml_u6(uint32_t lo, uint32_t hi, int j) {
  return (uint32_t)((((uint64_t)hi << 32) | lo) >> (6 * j)) & 63u;
}

// GS and UNIT, the form's group and unit (r4d_ggml_form.h).
template <int F> struct GgmlForm {
  static constexpr int GS = (int)r4d_ggml::kForms[F].group, UNIT = (int)r4d_ggml::kForms[F].unit;
};

template <int F> struct GgmlPolicy;

// Q8_0: the i8 codes at w8's slot, 16 bytes a lane per 32 K (k step s in bytes 8s..8s+7, element e
// at byte e), and one f16 scale per (row, 32 K) in a plane [N/16][K/32][16]. A unit is two groups,
// so its record is two scales.
template <> struct GgmlPolicy<r4d_ggml::Q8_0> : GgmlForm<r4d_ggml::Q8_0> {
  static constexpr int KPB = 32;
  static constexpr bool MIN = false;
  struct W { ggml_gu4 c; const uint16_t* s; };
  struct Rec { uint32_t d[2]; };
  typedef ggml_u4 Codes;
  static __device__ __forceinline__ W at(const void* wq, const void* ws, int, int K, int t, int k0,
                                         int lane) {
    const size_t blk = (size_t)t * (K / 32) + k0 / 32;
    return W{ (ggml_gu4)(const ggml_u4*)wq + blk * 32 + lane,
              (const uint16_t*)ws + blk * 16 + (lane & 15) };
  }
  static __device__ __forceinline__ Rec rec(const W& w, int u) {
    return Rec{ { ldg_u16(w.s + (size_t)u * 32), ldg_u16(w.s + (size_t)u * 32 + 16) } };
  }
  static __device__ __forceinline__ Codes codes(const W& w, int u, int b) {
    return w.c[(size_t)(u * 2 + b) * 32];
  }
  static __device__ __forceinline__ ggml_v8h bfrag(const Codes& c, int s) {
    return ggml_frag(c[2 * s] ^ 0x80808080u, c[2 * s + 1] ^ 0x80808080u, 0xE480E480u);
  }
  static __device__ __forceinline__ float S(const Rec& r, int j) { return ggml_h2f(r.d[j]); }
  static __device__ __forceinline__ float O(const Rec&, int) { return 0.f; }
};

// Q4_K: the u4 codes at w4's slot, 16 bytes a lane per 64 K (dword s = k step s, element e in
// nibble 2e for e < 4 and 2(e-4)+1 above), and one 16-byte record per (n-tile, superblock, row):
// the eight u6 scales (bytes 0-5), d (6-7), the eight u6 minimums (8-13), dmin (14-15).
template <> struct GgmlPolicy<r4d_ggml::Q4_K> : GgmlForm<r4d_ggml::Q4_K> {
  static constexpr int KPB = 64;
  static constexpr bool MIN = true;
  struct W { ggml_gu4 c, r; };
  typedef ggml_u4 Rec;
  typedef ggml_u4 Codes;
  static __device__ __forceinline__ W at(const void* wq, const void* ws, int, int K, int t, int k0,
                                         int lane) {
    return W{ (ggml_gu4)(const ggml_u4*)wq + ((size_t)t * (K / 64) + k0 / 64) * 32 + lane,
              (ggml_gu4)(const ggml_u4*)ws + ((size_t)t * (K / 256) + k0 / 256) * 16 +
                  (lane & 15) };
  }
  static __device__ __forceinline__ Rec rec(const W& w, int u) { return w.r[(size_t)u * 16]; }
  static __device__ __forceinline__ Codes codes(const W& w, int u, int b) {
    return w.c[(size_t)(u * 4 + b) * 32];
  }
  static __device__ __forceinline__ ggml_v8h bfrag(const Codes& c, int s) {
    return ggml_frag(c[s] & 0x0F0F0F0Fu, (c[s] >> 4) & 0x0F0F0F0Fu, 0xE400E400u);
  }
  static __device__ __forceinline__ float S(const Rec& r, int j) {
    return ggml_h2f(r[1] >> 16) * (float)ggml_u6(r[0], r[1], j);
  }
  static __device__ __forceinline__ float O(const Rec& r, int j) {
    return ggml_h2f(r[3] >> 16) * (float)ggml_u6(r[2], r[3], j);
  }
};

// Q6_K: the i6 codes' low four bits at w4's slot, then from dword N*K/8 two dwords per (n-tile,
// 64 K, lane), bit 4 and bit 5 of the lane's codes (byte s = k step s, bit e = element e): one
// 8-byte load beside the nibbles' 16. Per (n-tile, superblock, row) a 16-byte record of the sixteen
// i8 scales, and the record's f16 d in a stream from byte N*K/16 in the records' order.
template <> struct GgmlPolicy<r4d_ggml::Q6_K> : GgmlForm<r4d_ggml::Q6_K> {
  static constexpr int KPB = 64;
  static constexpr bool MIN = false;
  struct W { ggml_gu4 c, r; ggml_gu2 h; const uint16_t* d; };
  struct Rec { ggml_u4 sc; uint32_t d; };
  struct Codes { ggml_u4 lo; ggml_u2 hi; };
  static __device__ __forceinline__ W at(const void* wq, const void* ws, int N, int K, int t,
                                         int k0, int lane) {
    const size_t blk = (size_t)t * (K / 64) + k0 / 64;
    const size_t rec = ((size_t)t * (K / 256) + k0 / 256) * 16 + (lane & 15);
    return W{ (ggml_gu4)(const ggml_u4*)wq + blk * 32 + lane,
              (ggml_gu4)(const ggml_u4*)ws + rec,
              (ggml_gu2)(const ggml_u2*)((const uint32_t*)wq + (size_t)N * K / 8) + blk * 32 + lane,
              (const uint16_t*)((const uint8_t*)ws + (size_t)N * K / 16) + rec };
  }
  static __device__ __forceinline__ Rec rec(const W& w, int u) {
    return Rec{ w.r[(size_t)u * 16], ldg_u16(w.d + (size_t)u * 16) };
  }
  static __device__ __forceinline__ Codes codes(const W& w, int u, int b) {
    const size_t o = (size_t)(u * 4 + b) * 32;
    return Codes{ w.c[o], w.h[o] };
  }
  // The six-bit two's complement code with bit 5 flipped is code + 32, 0..63.
  static __device__ __forceinline__ ggml_v8h bfrag(const Codes& c, int s) {
    const uint32_t w = c.lo[s], b4 = c.hi[0] >> (8 * s), b5 = c.hi[1] >> (8 * s);
    const uint32_t t0 = ((w & 0x0F0F0F0Fu) | ggml_spread16(b4 & 15u) |
                         (ggml_spread16(b5 & 15u) << 1)) ^ 0x20202020u;
    const uint32_t t1 = (((w >> 4) & 0x0F0F0F0Fu) | ggml_spread16((b4 >> 4) & 15u) |
                         (ggml_spread16((b5 >> 4) & 15u) << 1)) ^ 0x20202020u;
    return ggml_frag(t0, t1, 0xE420E420u);
  }
  static __device__ __forceinline__ float S(const Rec& r, int j) {
    return ggml_h2f(r.d) * (float)(int)(int8_t)(r.sc[j >> 2] >> (8 * (j & 3)));
  }
  static __device__ __forceinline__ float O(const Rec&, int) { return 0.f; }
};
