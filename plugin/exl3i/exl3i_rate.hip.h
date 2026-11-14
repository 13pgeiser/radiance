// exl3i_rate.hip.h -- the rate policies of exl3i's kernels: how a lane finds and decodes its fragment of one tile at
// rate m / 16 in codebook CB. The kernels (exl3i_nt.hip.h) take one as a template parameter R:
//   R::CBV              the codebook (the rate-free kernels are instantiated once a codebook translation unit)
//   R::NW               words a run of four positions reads (2 or 3)
//   R::K4               exl3r4d's K = 4 three-load form applies (integer K 4 only)
//   R::words(m)         u32 a tile (a constant for integer K, so the addressing folds as in exl3r4d)
//   R(lane, m)          the lane's plan: woff[2][NW] (word indices), the decode's state
//   decode(w)           the lane's v8h A fragment from its words w[run][x] = tile word woff[run][x]
//   decode8(w, d)       the same eight values as int8 grid indices (wdec8; mul1i8: q, mul1i4: 2q + 1): d[hw] byte e =
//                       element 4 hw + e
//   decode4(w)          the same eight values as mul1i4's int4 grid indices q (wdec4, A4), one dword: nibbles
//                       e0 e2 e4 e6 e1 e3 e5 e7 (exl3i_pack4)
//   madh(w, h)          mad only: the same eight positions' masked hashes (s A + B) & 0x3F3F3F3F, h[e] for element e
//                       (k = exl3i_frag16_k(lane, e)): the byte-sum GEMV's operands (exl3i_mad.hip.h), q = bytesum - 126
//
// RateInt<BITS, CB>: integer K. exl3r4d's Plan<BITS>; mul1 decodes by exl3r4d's decode_frag unchanged (its tuned
// forms), mul1i8 by the same state extraction and hash (exl3i_hash_run, a copy of decode_run's) and its closed forms
// (EXL3I_I8_CLOSED below), the values bit for bit the quantizer's codebook.cuh mul1_i8_round.
// RateFrac<CB, MODE>: fractional and sub-1 rates, the plan (exl3i_plan.h, host-checked by tests/exl3i_plan_test.c) read
// from a table the compiler builds (exl3i_plan_tab.h, tests/exl3i_plan_tab_test.cpp): MODE 0 KA 1..4 (two words), 1 KA 0
// (two words, the 0-bit steps' salt), 2 KA 5..7 (three).
// Values: common/exl3i_decode.h's codebooks, bit for bit (tests/exl3i_gpu_test.hip).
#pragma once
#include "exl3r4d_common.hip.h"
#include "exl3i_plan.h"
#include "exl3i_plan_tab.h"
#include "exl3i_a8.h"
#include "exl3i_decode.h"   // EXL3I_MAD_A / _B

enum { EXL3I_DEV_CB_MUL1 = 0, EXL3I_DEV_CB_MUL1I8 = 1, EXL3I_DEV_CB_MUL1I4 = 2, EXL3I_DEV_CB_MAD = 3 };
// The int8-grid codebooks (value q 4 K_INV): the decode form's DQ and the A8 plane take their q.
#define EXL3I_DEV_CB_I8GRID(cb) ((cb) == EXL3I_DEV_CB_MUL1I8 || (cb) == EXL3I_DEV_CB_MAD)

// mad (#177, exl3i_decode.h): one 16-bit state's masked hash, ((s A + B) mod 2^32) & 0x3F3F3F3F, A = 0xD0474B < 2^24:
// one v_mad_u32_u24 and one AND. Plain C: every caller's s is a ubfe / mask of 16 bits, so LLVM proves s A fits the u24
// multiply and selects v_mad_u32_u24 itself -- and, unlike an asm statement, models its latency (s_delay_alu; the asm
// form ran the GEMV ~15% slower, #177-02). EXL3I_MAD_ASM 1: the asm form (A / B timing).
#ifndef EXL3I_MAD_ASM
#define EXL3I_MAD_ASM 0
#endif
static __device__ __forceinline__ unsigned exl3i_mad_hash(unsigned s) {
#if EXL3I_MAD_ASM
  unsigned h;
  asm("v_mad_u32_u24 %0, %1, 0xd0474b, %2" : "=v"(h) : "v"(s), "v"(EXL3I_MAD_B));
  return h & 0x3F3F3F3Fu;
#else
  return ((s & 0xFFFFu) * EXL3I_MAD_A + EXL3I_MAD_B) & 0x3F3F3F3Fu;
#endif
}

// RateFrac's lane plans, built by the compiler (exl3i_plan_tab.h; one copy a translation unit). EXL3I_PLAN_RUNTIME 1
// (bench only): the run-time exl3i_plan() as before, for the A / B timing.
#ifndef EXL3I_PLAN_RUNTIME
#define EXL3I_PLAN_RUNTIME 0
#endif
static __constant__ exl3i_pt::Tab exl3i_plan_tab = exl3i_pt::build();

// mul1i8's decode (w29, kernel-opts P2 / D2). S = bytesum(state * 0x83DCD12D) in [0, 1020]; mul1's value is
// fp16(fp16(1024 + S) K_INV + K_BIAS), mul1i8's its int8 grid index q = clamp(rint(value / 4 K_INV), +-127) and
// value fp16(q 4 K_INV). Closed forms, checked for every S (tests/exl3i_twopass_host_test.c, section A2):
//   int8: q = max((S - 509) >> 2, -127), i.e. n = q + 128 = max((S + 3) >> 2, 1) and the byte n ^ 0x80;
//   f16:  fp16(1024 + n') = fp16((1024 + S)(1/4 + 2^-12) + 768) exactly (n' = (S + 3) >> 2, one FMA rounding to the
//         integers of [1024, 2048)), q = max(n' - 1152, -127) and fp16(q 4 K_INV) (exact steps), then the sign bit of
//         S <= 510: mul1's value is negative there, so rint gives -0 for q = 0 at S 509, 510 (the oracle's bits).
// EXL3I_I8_CLOSED: 1 (default) the closed forms; 0 the first form (mul1's fp16 value, then the rounding through f32
// and, in wdec8, back to an int through f32); 2 bench only: the f16 form without the -0 (equal values, a zero's sign
// differs at S 509, 510 -- not the oracle's bits).
#ifndef EXL3I_I8_CLOSED
#define EXL3I_I8_CLOSED 1
#endif
// Bench only (w29, #100): EXL3I_BENCH_IQRH 1 decodes mul1i8's slot with IQR-V4's hash codebook instead -- each state
// alone, (state * A + B) & 0x3F3F3F3F (one v_mad_u32_u24, one AND), bytesum - 126: int8 natively, f16 as (S - 126) / 64.
// NOT our values (a speed comparison on the same kernels). EXL3I_ABLATE_DECODE 1: the words straight into the fragment,
// no decode ALU (the floor a kernel's decode share is measured against). Neither is ever built into a served plugin.
#ifndef EXL3I_BENCH_IQRH
#define EXL3I_BENCH_IQRH 0
#endif
#ifndef EXL3I_ABLATE_DECODE
#define EXL3I_ABLATE_DECODE 0
#endif
#define EXL3I_IQRH_A 0xB5297Bu     /* libquant's tcq_a / tcq_b defaults (w27) */
#define EXL3I_IQRH_B 0x2545F491u

// mul1i4's decode (w34): from the same byte sum S, n = q + 8 = clamp((5 S - 504) >> 8, 0, 15), exactly the oracle's
// clamp(rint(f32(mul1 value) * INV4 - 0.5), -8, 7) + 8 for every S (its 15 steps at S 152, 204, ..., 869; checked for
// every state, tests/exl3i_twopass_host_test.c section I). The pair as (n0 | n1 << 16), four packed ops after the SADs.
// Its fp16 value fp16(f32(q + 1/2) ST4) (fin16): 2q + 1 made exact in fp16 (fp16(1024 + 2n + 1) by its bits, - 1040),
// then fma(2q + 1, A1, (2q + 1) A2) with A1 + A2 = ST4 / 2 to 22 bits (A1 fp16 0x318C, A2 the subnormal 0x806D): the
// oracle's bits for all 16 levels (a single fp16 FMA from n has none). The int8 plane's index (fin8, A8 on mul1i4)
// is 2q + 1 (values (2q + 1) ST4 / 2), the int4 plane's (decode4) q.
// The packed constants are in the asm text (an inline constant read for both halves with op_sel_hi 0, or one literal),
// never "s" operands: see hash_pair (exl3r4d_common.hip.h) for the SGPR hazard an asm's SGPR read hides (#175 w137).
static __device__ __forceinline__ unsigned exl3i_i4n(unsigned h0, unsigned h1) {
  unsigned s = sad_hi(h1, sad_lo(h0, 0u)), t;   // S0 | S1 << 16
  asm("v_pk_mad_i16 %0, %1, 5, 0xfe08fe08 op_sel_hi:[1,0,1]" : "=v"(t) : "v"(s));   // 5 S - 504
  asm("v_pk_ashrrev_i16 %0, 8, %1 op_sel_hi:[0,1]" : "=v"(s) : "v"(t));
  asm("v_pk_max_i16 %0, %1, 0" : "=v"(t) : "v"(s));
  asm("v_pk_min_i16 %0, %1, 15 op_sel_hi:[1,0]" : "=v"(s) : "v"(t));
  return s;
}

// Four exl3i_i4n pairs (p0 = elements 0, 1; p1 = 2, 3; p2 = 4, 5; p3 = 6, 7) -> one dword of int4 q: nibble i holds
// element 2i (i < 4) or 2(i - 4) + 1, as q = n - 8 (n ^ 8).
static __device__ __forceinline__ unsigned exl3i_pack4(unsigned p0, unsigned p1, unsigned p2, unsigned p3) {
  return (p0 | p1 << 4 | p2 << 8 | p3 << 12) ^ 0x88888888u;
}

// A pair of mul1 values rounded to the int8 grid: q = clamp(rint(f32(v) / (4 K_INV)), +-127), fp16(q * 4 K_INV).
static __device__ __forceinline__ unsigned exl3i_i8_pair(unsigned p) {
  const float s4 = 4.0f * (float)__builtin_bit_cast(_Float16, (unsigned short)0x1EEE), inv = 1.0f / s4;
  const v2h v = __builtin_bit_cast(v2h, p);
  const float q0 = fminf(fmaxf(rintf((float)v[0] * inv), -127.f), 127.f);
  const float q1 = fminf(fmaxf(rintf((float)v[1] * inv), -127.f), 127.f);
  return __builtin_bit_cast(unsigned, (v2h){(_Float16)(q0 * s4), (_Float16)(q1 * s4)});
}

// mul1's fp16 pair from two hashes (h0 low): exl3r4d's byte sums and FMA.
static __device__ __forceinline__ unsigned exl3i_mul1_fin(unsigned h0, unsigned h1) {
  const _Float16 kinv = __builtin_bit_cast(_Float16, (unsigned short)0x1EEE);
  const _Float16 kbias = __builtin_bit_cast(_Float16, (unsigned short)0xC931);
  const unsigned a = sad_hi(h1, sad_lo(h0, 0x64006400u));
  return __builtin_bit_cast(unsigned, __builtin_elementwise_fma(__builtin_bit_cast(v2h, a), (v2h){kinv, kinv},
                                                                (v2h){kbias, kbias}));
}

// The codebook's fp16 pair from two hashes (h0 low).
template <int CB>
static __device__ __forceinline__ unsigned exl3i_fin16(unsigned h0, unsigned h1) {
  if constexpr (CB == EXL3I_DEV_CB_MUL1) return exl3i_mul1_fin(h0, h1);
  else if constexpr (CB == EXL3I_DEV_CB_MUL1I4) {
    const unsigned n = exl3i_i4n(h0, h1);
    unsigned y;
    asm("v_pk_mad_u16 %0, %1, 2, 0x64016401 op_sel_hi:[1,0,1]" : "=v"(y) : "v"(n));   // fp16(1024 + 2n + 1)
    const _Float16 a1 = __builtin_bit_cast(_Float16, (unsigned short)0x318C);
    const _Float16 a2 = __builtin_bit_cast(_Float16, (unsigned short)0x806D);
    const v2h mp = __builtin_bit_cast(v2h, y) - (v2h){(_Float16)1040.0f, (_Float16)1040.0f};   // 2q + 1, exact
    const v2h in = mp * (v2h){a2, a2};
    return __builtin_bit_cast(unsigned, __builtin_elementwise_fma(mp, (v2h){a1, a1}, in));
  } else if constexpr (CB == EXL3I_DEV_CB_MAD) {
    // fp16(q 4 K_INV), q = S - 126 exact in fp16 (fp16(1024 + S) - 1150), one rounding of q times the step: the oracle's
    // bits (q 4 K_INV is exact in f32; a zero is +0 both ways)
    const unsigned a = sad_hi(h1, sad_lo(h0, 0x64006400u));   // fp16(1024 + S)
    const _Float16 ws = __builtin_bit_cast(_Float16, (unsigned short)0x26EE);   // 4 K_INV
    const v2h q = __builtin_bit_cast(v2h, a) - (v2h){(_Float16)1150.0f, (_Float16)1150.0f};
    return __builtin_bit_cast(unsigned, q * (v2h){ws, ws});
  } else if constexpr (EXL3I_BENCH_IQRH) {
    const unsigned a = sad_hi(h1, sad_lo(h0, 0x64006400u));   // fp16(1024 + S)
    const _Float16 c = (_Float16)0.015625f, b = (_Float16)(-1150.0f * 0.015625f);
    return __builtin_bit_cast(unsigned, __builtin_elementwise_fma(__builtin_bit_cast(v2h, a), (v2h){c, c}, (v2h){b, b}));
  } else if constexpr (EXL3I_I8_CLOSED == 0) {
    return exl3i_i8_pair(exl3i_mul1_fin(h0, h1));
  } else {
    const unsigned a = sad_hi(h1, sad_lo(h0, 0x64006400u));   // fp16(1024 + S)
    const _Float16 m = __builtin_bit_cast(_Float16, (unsigned short)0x3401);   // 1/4 + 2^-12
    const _Float16 ws = __builtin_bit_cast(_Float16, (unsigned short)0x26EE);  // 4 K_INV
    const v2h y = __builtin_elementwise_fma(__builtin_bit_cast(v2h, a), (v2h){m, m}, (v2h){(_Float16)768.0f, (_Float16)768.0f});
    const v2h d = y - (v2h){(_Float16)1152.0f, (_Float16)1152.0f}, lo = {(_Float16)-127.0f, (_Float16)-127.0f};
#if __has_builtin(__builtin_elementwise_maxnum)
    const v2h q = __builtin_elementwise_maxnum(d, lo);
#else
    const v2h q = __builtin_elementwise_max(d, lo);
#endif
    const unsigned v = __builtin_bit_cast(unsigned, q * (v2h){ws, ws});
    if constexpr (EXL3I_I8_CLOSED == 2) return v;
    unsigned sg;   // bit 15 of each half: S <= 510, i.e. fp16(1024 + S) < 0x65FF as u16
    asm("v_pk_sub_u16 %0, %1, 0x65ff65ff" : "=v"(sg) : "v"(a));
    return v | (sg & 0x80008000u);
  }
}

// DQ (the decode form, mul1i8): the pair's int8 grid indices q as exact fp16 integers, unscaled -- exl3i_fin16's closed
// form without the step's multiply and the zero's sign (the kernel multiplies its f32 sums by EXL3I_I8_STEP once).
// Two packed ops fewer a pair than fin16 and no sign fix: the weight is q * step exactly instead of fp16(q * step).
#define EXL3I_I8_STEP 0x26EEu   /* fp16 4 K_INV, mul1i8's (and mad's) grid step */
// mad: q = S - 126, one packed subtract.
template <int CB>
static __device__ __forceinline__ unsigned exl3i_fin16q(unsigned h0, unsigned h1) {
  const unsigned a = sad_hi(h1, sad_lo(h0, 0x64006400u));   // fp16(1024 + S)
  if constexpr (CB == EXL3I_DEV_CB_MAD)
    return __builtin_bit_cast(unsigned, __builtin_bit_cast(v2h, a) - (v2h){(_Float16)1150.0f, (_Float16)1150.0f});
  const _Float16 m = __builtin_bit_cast(_Float16, (unsigned short)0x3401);   // 1/4 + 2^-12
  const v2h y = __builtin_elementwise_fma(__builtin_bit_cast(v2h, a), (v2h){m, m}, (v2h){(_Float16)768.0f, (_Float16)768.0f});
  const v2h d = y - (v2h){(_Float16)1152.0f, (_Float16)1152.0f}, lo = {(_Float16)-127.0f, (_Float16)-127.0f};
#if __has_builtin(__builtin_elementwise_maxnum)
  return __builtin_bit_cast(unsigned, __builtin_elementwise_maxnum(d, lo));
#else
  return __builtin_bit_cast(unsigned, __builtin_elementwise_max(d, lo));
#endif
}
template <int CB, bool Q>
static __device__ __forceinline__ unsigned exl3i_fin16x(unsigned h0, unsigned h1) {
  if constexpr (Q) return exl3i_fin16q<CB>(h0, h1);
  else return exl3i_fin16<CB>(h0, h1);
}

// The codebook's int8 indices of two hashes as (n0 | n1 << 16), n = q + 128 in [1, 255] (exl3i_pack8 makes bytes).
template <int CB>
static __device__ __forceinline__ unsigned exl3i_fin8(unsigned h0, unsigned h1) {
  if constexpr (CB == EXL3I_DEV_CB_MUL1I4) {
    const unsigned n = exl3i_i4n(h0, h1);
    unsigned a;
    asm("v_pk_mad_u16 %0, %1, 2, 0x00710071 op_sel_hi:[1,0,1]" : "=v"(a) : "v"(n));   // 2n + 113 = 2q + 1 + 128
    return a;
  } else if constexpr (CB == EXL3I_DEV_CB_MAD || EXL3I_BENCH_IQRH) {   // mad: S + 2 = q + 128, S in [0, 252]
    return sad_hi(h1, sad_lo(h0, 0x00020002u));   // S + 2 = q + 128, S in [0, 252]
  } else {
    unsigned a = sad_hi(h1, sad_lo(h0, 0x00030003u)), n;   // S + 3
    asm("v_pk_lshrrev_b16 %0, 2, %1 op_sel_hi:[0,1]" : "=v"(n) : "v"(a));
    asm("v_pk_max_u16 %0, %1, 1 op_sel_hi:[1,0]" : "=v"(a) : "v"(n));
    return a;
  }
}

// Two exl3i_fin8 pairs (elements 0, 1 in lo, 2, 3 in hi) -> four int8 bytes.
static __device__ __forceinline__ unsigned exl3i_pack8(unsigned lo, unsigned hi) {
  return __builtin_amdgcn_perm(hi, lo, 0x06040200u) ^ 0x80808080u;
}

// IQR's hash of one 16-bit state.
static_assert(EXL3I_IQRH_A == 0xB5297Bu, "exl3i_iqrh_hash spells A in its asm");
static __device__ __forceinline__ unsigned exl3i_iqrh_hash(unsigned s) {
  unsigned h;
  asm("v_mad_u32_u24 %0, %1, 0xb5297b, %2" : "=v"(h) : "v"(s), "v"(EXL3I_IQRH_B));   // A = EXL3I_IQRH_A (one literal a VOP3)
  return h & 0x3F3F3F3Fu;
}

// Four states -> their hashes (mul1's packed pairs, or mad's / IQR's one a state; mad's masked).
template <int CB>
static __device__ __forceinline__ void exl3i_hash4(const unsigned (&st)[4], unsigned (&h)[4]) {
  if constexpr (CB == EXL3I_DEV_CB_MAD) {
#pragma unroll
    for (int i = 0; i < 4; i++) h[i] = exl3i_mad_hash(st[i]);
  } else if constexpr (EXL3I_BENCH_IQRH) {
#pragma unroll
    for (int i = 0; i < 4; i++) h[i] = exl3i_iqrh_hash(st[i]);
  } else {
    hash_pair(st[3] | st[1] << 16, h[3], h[1]);
    hash_pair(st[2] | st[0] << 16, h[2], h[0]);
  }
}

// exl3r4d's decode_run up to the hashes (the same extraction, word for word), for the codebooks past mul1: the run's
// four positions q0 .. q0 + 3 -> h[0..3]. mad hashes a state at a time from its own 16 bits (a ubfe each), so K = 4's
// packed-pair perm form is mul1's only.
template <int BITS, int NW, int CB = EXL3I_DEV_CB_MUL1I8>
static __device__ __forceinline__ void exl3i_hash_run(const unsigned (&w)[NW], unsigned s, unsigned (&h)[4]) {
  const unsigned lo = __builtin_amdgcn_alignbit(w[NW - 2], w[NW - 1], s);   // the 32 stream bits ending at e3
  if constexpr (BITS == 4 && !EXL3I_BENCH_IQRH && CB != EXL3I_DEV_CB_MAD) {
    const unsigned p31 = __builtin_amdgcn_perm(w[NW - 2], w[NW - 1], 0x02010100u + (s >> 4) * 0x02020202u);
    const unsigned lo4 = __builtin_amdgcn_alignbit(w[NW - 2], w[NW - 1], s + 4u);
    const unsigned p20 = __builtin_amdgcn_perm(lo4, lo4, 0x02010100u);
    hash_pair(p31, h[3], h[1]);
    hash_pair(p20, h[2], h[0]);
    return;
  }
  unsigned mid = 0;
  if constexpr (3 * BITS + 16 > 32) {
    const unsigned hi = NW == 3 ? __builtin_amdgcn_alignbit(w[0], w[1], s) : (w[0] >> s);
    mid = __builtin_amdgcn_alignbit(hi, lo, 16);   // bits 16..47 above e3 - 48
  }
  unsigned st[4];
#pragma unroll
  for (int i = 0; i < 4; i++) {
    const int off = (3 - i) * BITS;   // state i ends off bits below e3
    st[i] = off + 16 <= 32 ? __builtin_amdgcn_ubfe(lo, off, 16) : __builtin_amdgcn_ubfe(mid, off - 16, 16);
  }
  exl3i_hash4<CB>(st, h);
}

// The byte-sum GEMV's order: run r's state i is element e = 2 r + i (i < 2) or 4 + 2 r + i - 2 (decode_frag's).
static __device__ __forceinline__ void exl3i_madh_put(const unsigned (&hr)[4], int r, unsigned (&h)[8]) {
  h[2 * r] = hr[0];
  h[2 * r + 1] = hr[1];
  h[4 + 2 * r] = hr[2];
  h[5 + 2 * r] = hr[3];
}

// The ablation's fragment: the words themselves (the loads stay live, no decode ALU).
template <int NW>
static __device__ __forceinline__ v8h exl3i_ablate16(const unsigned (&w)[2][NW]) {
  union { unsigned u[4]; v8h f; } x;
  x.u[0] = w[0][0]; x.u[1] = w[1][0]; x.u[2] = w[0][NW - 1]; x.u[3] = w[1][NW - 1];
  return x.f;
}

// wdec8's bytes from a v8h of mul1i8 values (the first form: through f32, exl3i_a8_wq).
static __device__ __forceinline__ void exl3i_wq8(const v8h v, unsigned (&d)[2]) {
#pragma unroll
  for (int hw = 0; hw < 2; hw++) {
    unsigned b = 0;
#pragma unroll
    for (int e = 0; e < 4; e++) b |= (unsigned)(exl3i_a8_wq((float)v[4 * hw + e]) & 0xFF) << (8 * e);
    d[hw] = b;
  }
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
  // Q: mul1i8's unscaled indices (exl3i_fin16q; the decode form's DQ), else the codebook's fp16 values.
  template <bool Q = false>
  __device__ __forceinline__ v8h decode(const unsigned (&w)[2][NW]) const {
    static_assert(!Q || EXL3I_DEV_CB_I8GRID(CB), "DQ is the int8-grid codebooks'");
    if constexpr (EXL3I_ABLATE_DECODE) {
      return exl3i_ablate16<NW>(w);
    } else if constexpr (CB == EXL3I_DEV_CB_MUL1) {
      return decode_frag<BITS, NW>(w, shift);
    } else if constexpr (CB == EXL3I_DEV_CB_MUL1I8 && EXL3I_I8_CLOSED == 0 && !EXL3I_BENCH_IQRH && !Q) {
      union { v8h f; unsigned u[4]; } x;
      x.f = decode_frag<BITS, NW>(w, shift);
#pragma unroll
      for (int i = 0; i < 4; i++) x.u[i] = exl3i_i8_pair(x.u[i]);
      return x.f;
    } else {
      // element order as decode_frag: run 0 -> u[0], u[2]; run 1 -> u[1], u[3]
      union { unsigned u[4]; v8h f; } x;
#pragma unroll
      for (int r = 0; r < 2; r++) {
        unsigned h[4];
        exl3i_hash_run<BITS, NW, CB>(w[r], shift[r], h);
        x.u[r] = exl3i_fin16x<CB, Q>(h[0], h[1]);
        x.u[2 + r] = exl3i_fin16x<CB, Q>(h[2], h[3]);
      }
      return x.f;
    }
  }
  __device__ __forceinline__ void decode8(const unsigned (&w)[2][NW], unsigned (&d)[2]) const {
    if constexpr (EXL3I_ABLATE_DECODE) {
      d[0] = w[0][0] ^ w[1][0]; d[1] = w[0][NW - 1] ^ w[1][NW - 1];
    } else if constexpr (CB == EXL3I_DEV_CB_MUL1I8 && EXL3I_I8_CLOSED == 0 && !EXL3I_BENCH_IQRH) {
      exl3i_wq8(decode(w), d);
    } else {
      unsigned p[4];
#pragma unroll
      for (int r = 0; r < 2; r++) {
        unsigned h[4];
        exl3i_hash_run<BITS, NW, CB>(w[r], shift[r], h);
        p[r] = exl3i_fin8<CB>(h[0], h[1]);
        p[2 + r] = exl3i_fin8<CB>(h[2], h[3]);
      }
      d[0] = exl3i_pack8(p[0], p[1]);
      d[1] = exl3i_pack8(p[2], p[3]);
    }
  }
  __device__ __forceinline__ unsigned decode4(const unsigned (&w)[2][NW]) const {
    if constexpr (EXL3I_ABLATE_DECODE) {
      return w[0][0] ^ w[1][NW - 1];
    } else {
      unsigned p[4];
#pragma unroll
      for (int r = 0; r < 2; r++) {
        unsigned h[4];
        exl3i_hash_run<BITS, NW>(w[r], shift[r], h);
        p[r] = exl3i_i4n(h[0], h[1]);
        p[2 + r] = exl3i_i4n(h[2], h[3]);
      }
      return exl3i_pack4(p[0], p[1], p[2], p[3]);
    }
  }
  // mad: the eight masked hashes in element order (the byte-sum GEMV)
  __device__ __forceinline__ void madh(const unsigned (&w)[2][NW], unsigned (&h)[8]) const {
    static_assert(CB == EXL3I_DEV_CB_MAD, "madh is mad's");
#pragma unroll
    for (int r = 0; r < 2; r++) {
      unsigned hr[4];
      exl3i_hash_run<BITS, NW, CB>(w[r], shift[r], hr);
      exl3i_madh_put(hr, r, h);
    }
  }
};

template <int CB, int MODE>
struct RateFrac {
  static constexpr int CBV = CB;
  static constexpr int NW = MODE == 2 ? 3 : 2;
  static constexpr bool K4 = false;
  static __device__ __forceinline__ int words(int m) { return m / 2; }
  // off[r][i]: state i's offset below e3 (i 0..2; state 3 ends at e3, offset 0); xp[r]: the run's salts as the packed
  // pairs (0, 1), (2, 3) (MODE 1; 0 otherwise)
  int woff[2][NW];
  unsigned shift[2], off[2][3], xp[2][2];
  __device__ __forceinline__ RateFrac(int lane, int m) {
#if EXL3I_PLAN_RUNTIME
    Exl3iPlan P;
    exl3i_plan(&P, lane, m / 16, exl3i_mask_n(m % 16));
#pragma unroll
    for (int r = 0; r < 2; r++) {
      shift[r] = P.shift[r];
#pragma unroll
      for (int x = 0; x < NW; x++) woff[r][x] = P.woff[r][3 - NW + x];
#pragma unroll
      for (int i = 0; i < 3; i++) off[r][i] = P.off[r][i];
      xp[r][0] = P.xr[r][0] | P.xr[r][1] << 16;
      xp[r][1] = P.xr[r][2] | P.xr[r][3] << 16;
    }
#else
    // the lane's four dwords (and the salts at sub-1), read once
    const uint4 e = *(const uint4*)exl3i_plan_tab.e[m >> 1][lane];
    const unsigned ev[4] = {e.x, e.y, e.z, e.w};
    unsigned xv[4] = {0, 0, 0, 0};
    if constexpr (MODE == 1) {
      const uint4 x = *(const uint4*)exl3i_plan_tab.xr[m >> 1][lane];
      xv[0] = x.x; xv[1] = x.y; xv[2] = x.z; xv[3] = x.w;
    }
#pragma unroll
    for (int r = 0; r < 2; r++) {
      const unsigned w = ev[2 * r], o = ev[2 * r + 1];
      shift[r] = w >> 24;
#pragma unroll
      for (int x = 0; x < NW; x++) woff[r][x] = (int)((w >> (8 * (3 - NW + x))) & 0xFFu);
#pragma unroll
      for (int i = 0; i < 3; i++) off[r][i] = (o >> (8 * i)) & 0xFFu;
      xp[r][0] = xv[2 * r];
      xp[r][1] = xv[2 * r + 1];
    }
#endif
  }
  // The run's four states as the packed pairs the hash takes: p01 = s0 | s1 << 16, p23 = s2 | s3 << 16 (fractional K,
  // #175 w137). State i is the 16 bits at off[i] of the window ending at e3: lo (32 bits) at KA <= 4, {hi, lo} (64) at
  // KA 5..7 (off up to 24), so a_i = (window >> off[i]) is one shift / alignbit (v_alignbit reads the shift's low five
  // bits: off < 32), and each pair one v_perm of two low halves. Was four ubfe and two lshl_or a run (KA <= 4), and at
  // KA 5..7 both ubfe forms and a select a state (the offset's side of 16 is a lane's run-time value).
  __device__ __forceinline__ void pairs(const unsigned (&w)[NW], int r, unsigned& p01, unsigned& p23) const {
    const unsigned lo = __builtin_amdgcn_alignbit(w[NW - 2], w[NW - 1], shift[r]);   // the 32 stream bits ending at e3
    unsigned a[3];
    if constexpr (MODE == 2) {
      const unsigned hi = __builtin_amdgcn_alignbit(w[0], w[1], shift[r]);           // the 32 above them
#pragma unroll
      for (int i = 0; i < 3; i++) a[i] = __builtin_amdgcn_alignbit(hi, lo, off[r][i]);
    } else {
#pragma unroll
      for (int i = 0; i < 3; i++) a[i] = lo >> off[r][i];
    }
    p01 = __builtin_amdgcn_perm(a[1], a[0], 0x05040100u);
    p23 = __builtin_amdgcn_perm(lo, a[2], 0x05040100u);
    if constexpr (MODE == 1) { p01 ^= xp[r][0]; p23 ^= xp[r][1]; }
  }
  // A packed pair of states -> their hashes (low, high).
  static __device__ __forceinline__ void hash_p(unsigned p, unsigned& ha, unsigned& hb) {
    if constexpr (CB == EXL3I_DEV_CB_MAD) { ha = exl3i_mad_hash(p & 0xFFFFu); hb = exl3i_mad_hash(p >> 16); }
    else if constexpr (CB != EXL3I_DEV_CB_MUL1 && EXL3I_BENCH_IQRH) { ha = exl3i_iqrh_hash(p & 0xFFFFu); hb = exl3i_iqrh_hash(p >> 16); }
    else hash_pair(p, ha, hb);
  }
  // The run's four hashes. mad at KA >= 1: each state its own 16 bits straight from the window (a ubfe of lo at KA <= 4,
  // where every offset is <= 15; an alignbit of {hi, lo} and a mask at KA 5..7), no packed pairs; the sub-1 rates (their
  // salts are packed pairs) and mul1's packed hash through pairs().
  __device__ __forceinline__ void hashes(const unsigned (&w)[NW], int r, unsigned (&h)[4]) const {
    if constexpr (CB == EXL3I_DEV_CB_MAD && MODE != 1) {
      const unsigned lo = __builtin_amdgcn_alignbit(w[NW - 2], w[NW - 1], shift[r]);
      unsigned st[4];
      if constexpr (MODE == 2) {
        const unsigned hi = __builtin_amdgcn_alignbit(w[0], w[1], shift[r]);
#pragma unroll
        for (int i = 0; i < 3; i++) st[i] = __builtin_amdgcn_alignbit(hi, lo, off[r][i]) & 0xFFFFu;
      } else {
#pragma unroll
        for (int i = 0; i < 3; i++) st[i] = __builtin_amdgcn_ubfe(lo, off[r][i], 16);
      }
      st[3] = lo & 0xFFFFu;
      exl3i_hash4<CB>(st, h);
    } else {
      unsigned p01, p23;
      pairs(w, r, p01, p23);
      hash_p(p01, h[0], h[1]);
      hash_p(p23, h[2], h[3]);
    }
  }
  // mad: the eight masked hashes in element order (the byte-sum GEMV)
  __device__ __forceinline__ void madh(const unsigned (&w)[2][NW], unsigned (&h)[8]) const {
    static_assert(CB == EXL3I_DEV_CB_MAD, "madh is mad's");
#pragma unroll
    for (int r = 0; r < 2; r++) {
      unsigned hr[4];
      hashes(w[r], r, hr);
      exl3i_madh_put(hr, r, h);
    }
  }
  // element order as exl3r4d's decode_frag: run 0 -> u[0], u[2]; run 1 -> u[1], u[3]
  template <bool Q = false>
  __device__ __forceinline__ v8h decode(const unsigned (&w)[2][NW]) const {
    static_assert(!Q || EXL3I_DEV_CB_I8GRID(CB), "DQ is the int8-grid codebooks'");
    if constexpr (EXL3I_ABLATE_DECODE) return exl3i_ablate16<NW>(w);
    union { unsigned u[4]; v8h f; } x;
#pragma unroll
    for (int r = 0; r < 2; r++) {
      unsigned h[4];
      hashes(w[r], r, h);
      x.u[r] = exl3i_fin16x<CB, Q>(h[0], h[1]);
      x.u[2 + r] = exl3i_fin16x<CB, Q>(h[2], h[3]);
    }
    return x.f;
  }
  __device__ __forceinline__ void decode8(const unsigned (&w)[2][NW], unsigned (&d)[2]) const {
    if constexpr (EXL3I_ABLATE_DECODE) {
      d[0] = w[0][0] ^ w[1][0]; d[1] = w[0][NW - 1] ^ w[1][NW - 1];
    } else if constexpr (CB == EXL3I_DEV_CB_MUL1I8 && EXL3I_I8_CLOSED == 0 && !EXL3I_BENCH_IQRH) {
      exl3i_wq8(decode(w), d);
    } else {
      unsigned p[4];
#pragma unroll
      for (int r = 0; r < 2; r++) {
        unsigned h[4];
        hashes(w[r], r, h);
        p[r] = exl3i_fin8<CB>(h[0], h[1]);
        p[2 + r] = exl3i_fin8<CB>(h[2], h[3]);
      }
      d[0] = exl3i_pack8(p[0], p[1]);
      d[1] = exl3i_pack8(p[2], p[3]);
    }
  }
  __device__ __forceinline__ unsigned decode4(const unsigned (&w)[2][NW]) const {
    if constexpr (EXL3I_ABLATE_DECODE) {
      return w[0][0] ^ w[1][NW - 1];
    } else {
      unsigned p[4];
#pragma unroll
      for (int r = 0; r < 2; r++) {
        unsigned p01, p23, h[4];
        pairs(w[r], r, p01, p23);
        hash_p(p01, h[0], h[1]);
        hash_p(p23, h[2], h[3]);
        p[r] = exl3i_i4n(h[0], h[1]);
        p[2 + r] = exl3i_i4n(h[2], h[3]);
      }
      return exl3i_pack4(p[0], p[1], p[2], p[3]);
    }
  }
};
