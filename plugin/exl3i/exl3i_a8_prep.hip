// exl3i_a8_prep.hip -- the A8 path's two producer passes (exl3i_a8.h): the rows' rotation and int8 quantisation
// (actq), and the weight's decode into radiance's int8 fragment plane (wdec8). Both use exl3r4d's / exl3i's device
// code as is: rotate128_math (so a row's rotated values are the f16 path's, bit for bit, before they are quantised)
// and the rate policies' decode (exl3i_rate.hip.h: RateInt / RateFrac, codebook mul1i8), whose values the plane
// holds as their int8 grid index. Kernel names carry exl3i_ (exl3i_nt.hip.h).
#include <hip/hip_runtime.h>
#include <stdint.h>

#include "exl3r4d_common.hip.h"
#include "exl3i_rate.hip.h"
#include "exl3i_a8.h"
#include "exl3i_a8_dev.h"

// ============================================================================= actq
// One wave a (mat, row, group) task: the group's 128-feature blocks rotated as the f16 path's prep kernel rotates
// them (rotate128_math: fp16(x * suh), the transform in f32, x 1/sqrt(128), fp16), the group's absmax over the wave,
// then each value quantised (exl3i_a8_q) and the scale written once a 128-K block (repeated over the group). NB: the
// group's blocks held in registers (1, 2, 4, 8 = a8g128 .. a8g1024); 0: any count, rotated twice (absmax, then the
// values: a8t and the wider groups).
// The lane's four rotated halves as two v2h. NB: each dword is copied out of the vector before the bit cast:
// __builtin_bit_cast(v2h, v[1]) on an ext_vector element reads the vector's first element under the card's ROCm
// clang (core-10.1, 24.0.0git: the cast takes the base's address), so features 2, 3 came back as 0, 1 (w28).
static __device__ __forceinline__ void halves4(v2u v, v2h* a, v2h* b) {
  const unsigned w0 = v[0], w1 = v[1];
  *a = __builtin_bit_cast(v2h, w0);
  *b = __builtin_bit_cast(v2h, w1);
}

static __device__ __forceinline__ float amax4(v2u v) {
  v2h a, b;
  halves4(v, &a, &b);
  return fmaxf(fmaxf(fabsf((float)a[0]), fabsf((float)a[1])), fmaxf(fabsf((float)b[0]), fabsf((float)b[1])));
}

static __device__ __forceinline__ float wave_max(float m) {   // every lane gets the wave's max
  m = fmaxf(m, dpp_f<0x161>(m));
  m = fmaxf(m, dpp_f<0x162>(m));
  m = fmaxf(m, dpp_f<0x164>(m));
  m = fmaxf(m, dpp_f<0x168>(m));
  return fmaxf(m, x16_f(m));
}

static __device__ __forceinline__ unsigned quant4(v2u v, float inv) {
  v2h a, b;
  halves4(v, &a, &b);
  const int q0 = exl3i_a8_q((float)a[0], inv), q1 = exl3i_a8_q((float)a[1], inv);
  const int q2 = exl3i_a8_q((float)b[0], inv), q3 = exl3i_a8_q((float)b[1], inv);
  return (unsigned)(q0 & 0xFF) | (unsigned)(q1 & 0xFF) << 8 | (unsigned)(q2 & 0xFF) << 16 | (unsigned)(q3 & 0xFF) << 24;
}

template <int NB>
__global__ void __launch_bounds__(256) exl3i_a8_actq_kernel(Exl3iA8Args a) {
  const int lane = (int)threadIdx.x % WAVE32;
  const int wave = __builtin_amdgcn_readfirstlane((int)threadIdx.x / WAVE32);
  const int G = a.K / a.group, nbg = a.group / 128, nkb = a.K / 128;
  const long long task = (long long)blockIdx.x * 8 + wave, per = (long long)a.M * G;
  if (task >= per * a.mats) return;
  const int mat = (int)(task / per), row = (int)(task % per / G), g = (int)(task % G);
  const unsigned short* const xr = (const unsigned short*)a.x + (size_t)row * a.x_pitch;
  const _Float16* const su = (const _Float16*)(mat ? a.suh1 : a.suh);
  const bool f16 = a.x_bf16 == 0;
  const int kb0 = g * nbg;
  unsigned* const qo = (unsigned*)(a.aq + ((size_t)mat * a.M + row) * a.K) + kb0 * 32 + lane;
  float* const so = a.sa + ((size_t)mat * a.M + row) * nkb + kb0;
  auto rot = [&](int b) {
    const v2u x = *(const v2u*)(xr + (size_t)(kb0 + b) * 128 + 4 * lane);
    const v2u s = *(const v2u*)(su + (size_t)(kb0 + b) * 128 + 4 * lane);
    return rotate128_math(x, s, f16, lane);
  };
  if constexpr (NB > 0) {
    v2u v[NB];
    float m = 0.0f;
#pragma unroll
    for (int b = 0; b < NB; b++) { v[b] = rot(b); m = fmaxf(m, amax4(v[b])); }
    m = wave_max(m);
    const float inv = exl3i_a8_inv(m), sc = exl3i_a8_scale(m);
#pragma unroll
    for (int b = 0; b < NB; b++) {
      qo[b * 32] = quant4(v[b], inv);
      if (lane == 0) so[b] = sc;
    }
  } else {
    float m = 0.0f;
    for (int b = 0; b < nbg; b++) m = fmaxf(m, amax4(rot(b)));
    m = wave_max(m);
    const float inv = exl3i_a8_inv(m), sc = exl3i_a8_scale(m);
    for (int b = 0; b < nbg; b++) {
      qo[b * 32] = quant4(rot(b), inv);
      if (lane == 0) so[b] = sc;
    }
  }
}

extern "C" int exl3i_a8_actq(const Exl3iA8Args* a, void* stream) {
  if (!a || a->M < 1 || a->K % 128 || a->group < 128 || a->group % 128 || a->K % a->group) return RAD_E_SHAPE;
  if (a->mats == 2 && !a->suh1) return RAD_E_INVAL;
  const long long tasks = (long long)a->mats * a->M * (a->K / a->group);
  if ((tasks + 7) / 8 > 0x7FFFFFFFLL) return RAD_E_SHAPE;
  const void* fn;
  switch (a->group / 128) {
    case 1: fn = (const void*)exl3i_a8_actq_kernel<1>; break;
    case 2: fn = (const void*)exl3i_a8_actq_kernel<2>; break;
    case 4: fn = (const void*)exl3i_a8_actq_kernel<4>; break;
    case 8: fn = (const void*)exl3i_a8_actq_kernel<8>; break;
    default: fn = (const void*)exl3i_a8_actq_kernel<0>; break;
  }
  Exl3iA8Args q = *a;
  void* args[] = {&q};
  return hipLaunchKernel(fn, dim3((unsigned)((tasks + 7) / 8)), dim3(256), args, 0, (hipStream_t)stream) == hipSuccess
             ? RAD_OK : RAD_E_DEVICE;
}

// ============================================================================= wdec8
// One wave a (16-row tile, 64-k supertile) of the chunk, row tiles fastest (a block's eight waves read eight adjacent
// tiles of the k-major record): the four 16 x 16 tiles decoded by the rate policy straight to their int8 indices (mul1i8
// q, mul1i4 2q + 1)
// (decode8, decode_frag's element order: exl3i_rate.hip.h's closed form, or with EXL3I_I8_CLOSED 0 exl3i_a8_wq of the
// f16 values), one dword exchanged with lane ^ 16 a tile (exl3i_a8.h exl3i_wdec8_send / _frag), and the lane's 32 bytes
// stored whole: a wave writes its 1 KiB supertile contiguously.
template <class R>
__global__ void __launch_bounds__(256) exl3i_a8_wdec8_kernel(Exl3iA8Args a) {
  constexpr int NW = R::NW;
  const int WORDS = R::words(a.m);
  const int lane = (int)threadIdx.x % WAVE32;
  const int ntc = a.nc / 16, ntiles = a.N / 16, ksuper = a.K / 64;
  const size_t st = (size_t)blockIdx.x * 8 + threadIdx.x / WAVE32;
  if (st >= (size_t)ntc * ksuper) return;   // wave-uniform
  const int rt = (int)(st % ntc), ks = (int)(st / ntc);
  const R plan(lane, a.m);
  const gu8 codes = (gu8)(const unsigned char*)a.codes;
  const size_t tn = (size_t)a.c0 / 16 + rt;
  unsigned o[8];
#pragma unroll
  for (int t = 0; t < 4; t++) {
    const gu8 tb = codes + (((size_t)(4 * ks + t)) * ntiles + tn) * WORDS * 4;
    unsigned wd[2][NW];
#pragma unroll
    for (int r = 0; r < 2; r++)
#pragma unroll
      for (int x = 0; x < NW; x++) wd[r][x] = *(gu32)(tb + 4u * (unsigned)plan.woff[r][x]);
    unsigned d[2];
    plan.decode8(wd, d);
    const unsigned recv = (unsigned)__shfl_xor((int)exl3i_wdec8_send(lane, d[0], d[1]), 16, WAVE32);
    unsigned lo, hi;
    exl3i_wdec8_frag(lane, d[0], d[1], recv, &lo, &hi);
    o[2 * t] = lo;
    o[2 * t + 1] = hi;
  }
  unsigned char* const dst = (unsigned char*)a.wq + ((size_t)rt * ksuper + ks) * 1024 + lane * 32;
  *(v4u*)dst = (v4u){o[0], o[1], o[2], o[3]};
  *(v4u*)(dst + 16) = (v4u){o[4], o[5], o[6], o[7]};
}

template <class R>
static int wdec8_go(const Exl3iA8Args* a, void* stream) {
  const size_t st = (size_t)(a->nc / 16) * (a->K / 64);
  Exl3iA8Args q = *a;
  void* args[] = {&q};
  return hipLaunchKernel((const void*)exl3i_a8_wdec8_kernel<R>, dim3((unsigned)((st + 7) / 8)), dim3(256), args, 0,
                         (hipStream_t)stream) == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}

// The rate's policy, as exl3i_launch_cb picks it (codebook mul1i8, or mul1i4: its index 2q + 1).
template <int CB>
static int wdec8_cb(const Exl3iA8Args* a, void* stream) {
  const int m = a->m;
  if (m % 16 == 0) switch (m / 16) {
    case 1: return wdec8_go<RateInt<1, CB>>(a, stream);
    case 2: return wdec8_go<RateInt<2, CB>>(a, stream);
    case 3: return wdec8_go<RateInt<3, CB>>(a, stream);
    case 4: return wdec8_go<RateInt<4, CB>>(a, stream);
    case 5: return wdec8_go<RateInt<5, CB>>(a, stream);
    case 6: return wdec8_go<RateInt<6, CB>>(a, stream);
    case 7: return wdec8_go<RateInt<7, CB>>(a, stream);
    default: return wdec8_go<RateInt<8, CB>>(a, stream);
  }
  if (m < 16) return wdec8_go<RateFrac<CB, 1>>(a, stream);
  if (m < 80) return wdec8_go<RateFrac<CB, 0>>(a, stream);
  return wdec8_go<RateFrac<CB, 2>>(a, stream);
}

extern "C" int exl3i_a8_wdec8(const Exl3iA8Args* a, void* stream) {
  if (!a || a->K % 64 || a->N % 128 || a->c0 % 128 || a->nc % 128 || a->nc < 128 || a->c0 + a->nc > a->N)
    return RAD_E_SHAPE;
  const int m = a->m;
  if (m < 2 || m > 128 || m % 2) return RAD_E_DTYPE;
  if ((size_t)(a->nc / 16) * (a->K / 64) / 8 + 1 > 0x7FFFFFFFu) return RAD_E_SHAPE;
  if (a->cb == EXL3I_DEV_CB_MUL1I4) return wdec8_cb<EXL3I_DEV_CB_MUL1I4>(a, stream);
  return wdec8_cb<EXL3I_DEV_CB_MUL1I8>(a, stream);   /* mul1i8 (0: an older caller's zeroed block) */
}
