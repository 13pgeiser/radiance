// exl3i_rate.hip.h -- the rate policies of exl3i's kernels: how a lane finds and decodes its fragment of one tile at
// rate m / 16 in codebook CB. The kernels (exl3i_nt.hip.h) take one as a template parameter R:
//   R::CBV              the codebook (the rate-free kernels are instantiated once a codebook translation unit)
//   R::NW               words a run of four positions reads (2 or 3)
//   R::K4               exl3r4d's K = 4 three-load form applies (integer K 4 only)
//   R::words(m)         u32 a tile (a constant for integer K, so the addressing folds as in exl3r4d)
//   R(lane, m)          the lane's plan: woff[2][NW] (word indices), the decode's state
//   decode(w)           the lane's v8h A fragment from its words w[run][x] = tile word woff[run][x]
//
// RateInt<BITS, CB>: integer K. exl3r4d's Plan<BITS> and decode_frag unchanged (its tuned forms), then, for mul1i8,
// each value rounded to the int8 grid exactly as the quantizer's codebook.cuh mul1_i8_round.
// RateFrac<CB, MODE>: fractional and sub-1 rates, the plan at run time (exl3i_plan.h, host-checked by
// tests/exl3i_plan_test.c): MODE 0 KA 1..4 (two words), 1 KA 0 (two words, the 0-bit steps' salt), 2 KA 5..7 (three).
// Values: common/exl3i_decode.h's codebooks, bit for bit (tests/exl3i_gpu_test.hip).
#pragma once
#include "exl3r4d_common.hip.h"
#include "exl3i_plan.h"

enum { EXL3I_DEV_CB_MUL1 = 0, EXL3I_DEV_CB_MUL1I8 = 1 };

// A pair of mul1 values rounded to the int8 grid: q = clamp(rint(f32(v) / (4 K_INV)), +-127), fp16(q * 4 K_INV).
static __device__ __forceinline__ unsigned exl3i_i8_pair(unsigned p) {
  const float s4 = 4.0f * (float)__builtin_bit_cast(_Float16, (unsigned short)0x1EEE), inv = 1.0f / s4;
  const v2h v = __builtin_bit_cast(v2h, p);
  const float q0 = fminf(fmaxf(rintf((float)v[0] * inv), -127.f), 127.f);
  const float q1 = fminf(fmaxf(rintf((float)v[1] * inv), -127.f), 127.f);
  return __builtin_bit_cast(unsigned, (v2h){(_Float16)(q0 * s4), (_Float16)(q1 * s4)});
}

// Two states (s0 low, s1 high) -> their fp16 pair: exl3r4d's packed hash and mul1 FMA, then CB's rounding.
template <int CB>
static __device__ __forceinline__ unsigned exl3i_value_pair(unsigned s0, unsigned s1) {
  unsigned h0, h1;
  hash_pair(s0 | s1 << 16, h0, h1);
  const _Float16 kinv = __builtin_bit_cast(_Float16, (unsigned short)0x1EEE);
  const _Float16 kbias = __builtin_bit_cast(_Float16, (unsigned short)0xC931);
  const unsigned a = sad_hi(h1, sad_lo(h0, 0x64006400u));
  const unsigned p = __builtin_bit_cast(unsigned, __builtin_elementwise_fma(__builtin_bit_cast(v2h, a), (v2h){kinv, kinv},
                                                                            (v2h){kbias, kbias}));
  if constexpr (CB == EXL3I_DEV_CB_MUL1I8) return exl3i_i8_pair(p);
  return p;
}

template <int BITS, int CB>
struct RateInt {
  static constexpr int CBV = CB;
  static constexpr int NW = Plan<BITS>::NW;
  static constexpr bool K4 = BITS == 4;
  static __device__ __forceinline__ constexpr int words(int) { return Plan<BITS>::WORDS; }
  int woff[2][NW];
  unsigned shift[2];
  __device__ __forceinline__ RateInt(int lane, int) {
    const Plan<BITS> P(lane);
#pragma unroll
    for (int r = 0; r < 2; r++) {
      shift[r] = P.shift[r];
#pragma unroll
      for (int x = 0; x < NW; x++) woff[r][x] = P.woff[r][x];
    }
  }
  __device__ __forceinline__ v8h decode(const unsigned (&w)[2][NW]) const {
    if constexpr (CB == EXL3I_DEV_CB_MUL1) {
      return decode_frag<BITS, NW>(w, shift);
    } else {
      union { v8h f; unsigned u[4]; } x;
      x.f = decode_frag<BITS, NW>(w, shift);
#pragma unroll
      for (int i = 0; i < 4; i++) x.u[i] = exl3i_i8_pair(x.u[i]);
      return x.f;
    }
  }
};

template <int CB, int MODE>
struct RateFrac {
  static constexpr int CBV = CB;
  static constexpr int NW = MODE == 2 ? 3 : 2;
  static constexpr bool K4 = false;
  static __device__ __forceinline__ int words(int m) { return m / 2; }
  int woff[2][NW];
  unsigned shift[2], off[2][4], xr[2][4];
  __device__ __forceinline__ RateFrac(int lane, int m) {
    Exl3iPlan P;
    exl3i_plan(&P, lane, m / 16, exl3i_mask_n(m % 16));
#pragma unroll
    for (int r = 0; r < 2; r++) {
      shift[r] = P.shift[r];
#pragma unroll
      for (int x = 0; x < NW; x++) woff[r][x] = P.woff[r][3 - NW + x];
#pragma unroll
      for (int i = 0; i < 4; i++) { off[r][i] = P.off[r][i]; xr[r][i] = P.xr[r][i]; }
    }
  }
  __device__ __forceinline__ void run(const unsigned (&w)[NW], int r, unsigned& p01, unsigned& p23) const {
    const unsigned lo = __builtin_amdgcn_alignbit(w[NW - 2], w[NW - 1], shift[r]);   // the 32 ring bits ending at e3
    [[maybe_unused]] unsigned mid = 0;
    if constexpr (MODE == 2) mid = __builtin_amdgcn_alignbit(__builtin_amdgcn_alignbit(w[0], w[1], shift[r]), lo, 16);
    unsigned st[4];
#pragma unroll
    for (int i = 0; i < 4; i++) {
      if constexpr (MODE == 2)
        st[i] = off[r][i] <= 16u ? __builtin_amdgcn_ubfe(lo, off[r][i], 16) : __builtin_amdgcn_ubfe(mid, off[r][i] - 16u, 16);
      else
        st[i] = __builtin_amdgcn_ubfe(lo, off[r][i], 16);
      if constexpr (MODE == 1) st[i] ^= xr[r][i];
    }
    p01 = exl3i_value_pair<CB>(st[0], st[1]);
    p23 = exl3i_value_pair<CB>(st[2], st[3]);
  }
  // element order as exl3r4d's decode_frag: run 0 -> u[0], u[2]; run 1 -> u[1], u[3]
  __device__ __forceinline__ v8h decode(const unsigned (&w)[2][NW]) const {
    union { unsigned u[4]; v8h f; } x;
    run(w[0], 0, x.u[0], x.u[2]);
    run(w[1], 1, x.u[1], x.u[3]);
    return x.f;
  }
};
