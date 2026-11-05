// exl3i_a4_prep.hip -- the A4 path's two producer passes (exl3i_a4.h): the rows' rotation and int4 quantisation
// (actq4), and the weight's decode into the int4 plane (wdec4). As exl3i_a8_prep.hip: rotate128_math (a row's rotated
// values are the f16 path's, bit for bit, before they are quantised) and the rate policies' decode (exl3i_rate.hip.h,
// codebook mul1i4: decode4). Kernel names carry exl3i_ (exl3i_nt.hip.h).
#include <hip/hip_runtime.h>
#include <stdint.h>

#include "exl3r4d_common.hip.h"
#include "exl3i_rate.hip.h"
#include "exl3i_a4.h"
#include "exl3i_a8_dev.h"

template <int CTRL>
static __device__ __forceinline__ int dpp_i(int v) {   // row_xmask / quad_perm on an int
  return __builtin_amdgcn_update_dpp(0, v, CTRL, 0xF, 0xF, false);
}
static __device__ __forceinline__ int x16_i(int v) {   // lane ^ 16
  return __builtin_amdgcn_permlanex16(v, v, 0x76543210, (int)0xFEDCBA98, false, false);
}

// ============================================================================= actq4
// One wave a (mat, row): the row's 128-feature blocks in order, each rotated as the f16 path's prep kernel rotates it
// (rotate128_math: four consecutive features a lane), then quantised in groups of G (64: a 16-lane row of the wave, so
// one block is two groups; 128: the wave). Per group: the absmax (row_xmask butterflies, + lane ^ 16 at 128), scale
// and q (exl3i_a4_scale / _q), the int sum of its q (the same butterflies), r = f32(scale x f32(sum)). Lane L holds
// inputs 4 (L & 3) + i of the block's 16-input block L >> 2; its four nibbles go to that block's dword (L & 1) at their
// positions (exl3i_i4_pos), lanes L and L ^ 2 (quad_perm) hold one dword's halves and the even one of them stores it.
// R, in group order: R = (R + r_(2b)) + r_(2b + 1) a block (G 64; lane 0 gets the odd group's r by lane ^ 16), R + r_b
// (G 128); lane 0 writes it once.
template <int G>
__global__ void __launch_bounds__(256) exl3i_a4_actq_kernel(Exl3iA8Args a) {
  const int lane = (int)threadIdx.x % WAVE32;
  const int wave = __builtin_amdgcn_readfirstlane((int)threadIdx.x / WAVE32);
  const long long task = (long long)blockIdx.x * 8 + wave;
  if (task >= (long long)a.mats * a.M) return;   // wave-uniform
  const int mat = (int)(task / a.M), row = (int)(task % a.M);
  const int nkb = a.K / 128, ngr = a.K / G, kq = lane & 3;
  const unsigned short* const xr = (const unsigned short*)a.x + (size_t)row * a.x_pitch + 4 * lane;
  const _Float16* const su = (const _Float16*)(mat ? a.suh1 : a.suh) + 4 * lane;
  const bool f16 = a.x_bf16 == 0;
  unsigned char* const qo = (unsigned char*)a.aq + ((size_t)mat * a.M + row) * (a.K / 2) + (lane >> 2) * 8 + (kq & 1) * 4;
  float* const so = a.sa + ((size_t)mat * a.M + row) * ngr;
  int sh[4];   // the lane's four nibble shifts (constant over the row)
#pragma unroll
  for (int i = 0; i < 4; i++) sh[i] = 4 * (exl3i_i4_pos(4 * kq + i) & 7);
  float R = 0.0f;
  v2u xn = *(const v2u*)xr, sn = *(const v2u*)su;
  for (int b = 0; b < nkb; b++) {
    const v2u x4 = xn, s4 = sn;
    if (b + 1 < nkb) { xn = *(const v2u*)(xr + (size_t)(b + 1) * 128); sn = *(const v2u*)(su + (size_t)(b + 1) * 128); }
    const v2u v = rotate128_math(x4, s4, f16, lane);
    const unsigned w0 = v[0], w1 = v[1];   // dwords copied out before any bit cast (exl3i_a8_prep.hip, halves4)
    float f[4];
    f[0] = (float)__builtin_bit_cast(_Float16, (unsigned short)(w0 & 0xFFFFu));
    f[1] = (float)__builtin_bit_cast(_Float16, (unsigned short)(w0 >> 16));
    f[2] = (float)__builtin_bit_cast(_Float16, (unsigned short)(w1 & 0xFFFFu));
    f[3] = (float)__builtin_bit_cast(_Float16, (unsigned short)(w1 >> 16));
    float m = fmaxf(fmaxf(fabsf(f[0]), fabsf(f[1])), fmaxf(fabsf(f[2]), fabsf(f[3])));
    m = fmaxf(m, dpp_f<0x161>(m));
    m = fmaxf(m, dpp_f<0x162>(m));
    m = fmaxf(m, dpp_f<0x164>(m));
    m = fmaxf(m, dpp_f<0x168>(m));
    if constexpr (G == 128) m = fmaxf(m, x16_f(m));
    const float inv = exl3i_a4_inv(m), sc = exl3i_a4_scale(m);
    unsigned part = 0;
    int s = 0;
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const int q = exl3i_a4_q(f[i], inv);
      s += q;
      part |= (unsigned)(q & 15) << sh[i];
    }
    s += dpp_i<0x161>(s);
    s += dpp_i<0x162>(s);
    s += dpp_i<0x164>(s);
    s += dpp_i<0x168>(s);
    if constexpr (G == 128) s += x16_i(s);
    const unsigned other = (unsigned)dpp_i<0x4E>((int)part);   // quad_perm [2, 3, 0, 1]: lane ^ 2
    if (kq < 2) *(unsigned*)(qo + (size_t)b * 64) = part | other;
    const float r = sc * (float)s;
    if constexpr (G == 64) {
      const float r1 = x16_f(r);
      if ((lane & 15) == 0) so[2 * b + (lane >> 4)] = sc;
      R = (R + r) + r1;   // lane 0: groups 2b, 2b + 1 in order
    } else {
      if (lane == 0) so[b] = sc;
      R = R + r;
    }
  }
  if (lane == 0) a.ra[(size_t)mat * a.M + row] = R;
}

extern "C" int exl3i_a4_actq(const Exl3iA8Args* a, void* stream) {
  if (!a || a->M < 1 || a->K % 256 || (a->group != 64 && a->group != 128)) return RAD_E_SHAPE;
  if (a->mats == 2 && !a->suh1) return RAD_E_INVAL;
  const long long tasks = (long long)a->mats * a->M;
  if ((tasks + 7) / 8 > 0x7FFFFFFFLL) return RAD_E_SHAPE;
  const void* fn = a->group == 64 ? (const void*)exl3i_a4_actq_kernel<64> : (const void*)exl3i_a4_actq_kernel<128>;
  Exl3iA8Args q = *a;
  void* args[] = {&q};
  return hipLaunchKernel(fn, dim3((unsigned)((tasks + 7) / 8)), dim3(256), args, 0, (hipStream_t)stream) == hipSuccess
             ? RAD_OK : RAD_E_DEVICE;
}

// ============================================================================= wdec4
// One wave a (16-row tile, 128-k supertile) of the chunk, row tiles fastest: the eight 16 x 16 tiles decoded by the
// rate policy straight to their int4 indices (decode4: a lane's eight values of a tile, one dword in the nibble order's
// half (l >> 4)), the WMMA step t's tiles 2t and 2t + 1 as one pair: each lane keeps its half of tile 2t + (l >> 4) and
// sends the other tile's to lane ^ 16 (exl3i_a8.h exl3i_wdec8_send / _frag, the same exchange as wdec8's), so lane l
// ends with both halves of tile 2t + (l >> 4) of its row; the lane's 32 bytes stored whole.
template <class R>
__global__ void __launch_bounds__(256) exl3i_a4_wdec4_kernel(Exl3iA8Args a) {
  constexpr int NW = R::NW;
  const int WORDS = R::words(a.m);
  const int lane = (int)threadIdx.x % WAVE32;
  const int ntc = a.nc / 16, ntiles = a.N / 16, ksuper = a.K / 128;
  const size_t st = (size_t)blockIdx.x * 8 + threadIdx.x / WAVE32;
  if (st >= (size_t)ntc * ksuper) return;   // wave-uniform
  const int rt = (int)(st % ntc), ks = (int)(st / ntc);
  const R plan(lane, a.m);
  const gu8 codes = (gu8)(const unsigned char*)a.codes;
  const size_t tn = (size_t)a.c0 / 16 + rt;
  unsigned o[8];
#pragma unroll
  for (int t = 0; t < 4; t++) {
    unsigned d[2];
#pragma unroll
    for (int u = 0; u < 2; u++) {
      const gu8 tb = codes + (((size_t)(8 * ks + 2 * t + u)) * ntiles + tn) * WORDS * 4;
      unsigned wd[2][NW];
#pragma unroll
      for (int r = 0; r < 2; r++)
#pragma unroll
        for (int x = 0; x < NW; x++) wd[r][x] = *(gu32)(tb + 4u * (unsigned)plan.woff[r][x]);
      d[u] = plan.decode4(wd);
    }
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
static int wdec4_go(const Exl3iA8Args* a, void* stream) {
  const size_t st = (size_t)(a->nc / 16) * (a->K / 128);
  Exl3iA8Args q = *a;
  void* args[] = {&q};
  return hipLaunchKernel((const void*)exl3i_a4_wdec4_kernel<R>, dim3((unsigned)((st + 7) / 8)), dim3(256), args, 0,
                         (hipStream_t)stream) == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}

// The rate's policy, as exl3i_launch_cb picks it (codebook mul1i4).
extern "C" int exl3i_a4_wdec4(const Exl3iA8Args* a, void* stream) {
  constexpr int CB = EXL3I_DEV_CB_MUL1I4;
  if (!a || a->K % 128 || a->N % 128 || a->c0 % 128 || a->nc % 128 || a->nc < 128 || a->c0 + a->nc > a->N)
    return RAD_E_SHAPE;
  const int m = a->m;
  if (m < 2 || m > 128 || m % 2 || a->cb != CB) return RAD_E_DTYPE;
  if ((size_t)(a->nc / 16) * (a->K / 128) / 8 + 1 > 0x7FFFFFFFu) return RAD_E_SHAPE;
  if (m % 16 == 0) switch (m / 16) {
    case 1: return wdec4_go<RateInt<1, CB>>(a, stream);
    case 2: return wdec4_go<RateInt<2, CB>>(a, stream);
    case 3: return wdec4_go<RateInt<3, CB>>(a, stream);
    case 4: return wdec4_go<RateInt<4, CB>>(a, stream);
    case 5: return wdec4_go<RateInt<5, CB>>(a, stream);
    case 6: return wdec4_go<RateInt<6, CB>>(a, stream);
    case 7: return wdec4_go<RateInt<7, CB>>(a, stream);
    default: return wdec4_go<RateInt<8, CB>>(a, stream);
  }
  if (m < 16) return wdec4_go<RateFrac<CB, 1>>(a, stream);
  if (m < 80) return wdec4_go<RateFrac<CB, 0>>(a, stream);
  return wdec4_go<RateFrac<CB, 2>>(a, stream);
}
