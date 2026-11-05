// exl3i_a4_gemm.hip -- the A4 path's GEMM (exl3i_a4.h): the iu4 x iu4 tile (exl3i_4a4.hip.h, the A8 tile at the byte
// level with a G-input activation-scale fold and the i4 grid's half step) over one column chunk's int4 plane. Its own
// translation unit, as exl3i_a8_gemm.hip (the tile's helpers are libr4d's).
#include <hip/hip_runtime.h>
#include <stdint.h>

#include "rad_types.h"
#include "exl3i_4a4.hip.h"
#include "exl3i_a4.h"
#include "exl3i_a8_dev.h"

// the A8 tile's register budget (6 waves a SIMD); the biased fold flushed every EXL3I_A4_RBF groups
template <uint32_t G>
__global__ __launch_bounds__(exl3i_8a8::kPWaves * exl3i_8a8::kWave) __attribute__((amdgpu_waves_per_eu(6, 6)))
void exl3i_a4_gemm_kernel(exl3i_4a4::Tile p) {
  exl3i_4a4::exl3_4a4_body<G, exl3i_4a4::kFoldBias, EXL3I_A4_RBF>(p);
}

extern "C" int exl3i_a4_rbf(void) { return EXL3I_A4_RBF; }

extern "C" int exl3i_a4_gemm(const Exl3iA8Args* a, void* stream) {
  using namespace exl3i_8a8;
  if (!a || a->M < 1 || a->K % 256 || a->N % 128 || a->c0 % 128 || a->nc % 128 || a->nc < 128 ||
      a->c0 + a->nc > a->N || (a->mats == 2 && a->N % 256) || (a->y_pitch * (a->y_dt == 1 ? 4 : 2)) % 16 ||
      (a->group != 64 && a->group != 128) || !a->ra)
    return RAD_E_SHAPE;
  if (a->y_dt < 0 || a->y_dt > 2) return RAD_E_DTYPE;
  exl3i_4a4::Tile p{};
  p.A = (const uint8_t*)a->aq;
  p.Sa = a->sa;
  p.Ua = nullptr;
  p.Ra = a->ra;
  p.W = (const uint8_t*)a->wq;
  p.svh = (const uint16_t*)a->svh;
  p.y = a->y;
  p.M = (uint32_t)a->M;
  p.K = (uint32_t)a->K;
  p.N = (uint32_t)a->N;
  p.c0 = (uint32_t)a->c0;
  p.mats = (uint32_t)a->mats;
  p.y_pitch = (uint32_t)a->y_pitch;
  p.y_dt = (uint32_t)a->y_dt;
  p.C = EXL3I_A4_ST * 0.08838834764831845f;   // ST4 / sqrt(128)
  const dim3 grid((unsigned)((a->M + kPBM - 1) / kPBM), (unsigned)(a->nc / kPBN));
  if (grid.y > 65535u) return RAD_E_SHAPE;
  void* args[] = {&p};
  const void* fn = a->group == 64 ? (const void*)exl3i_a4_gemm_kernel<64> : (const void*)exl3i_a4_gemm_kernel<128>;
  return hipLaunchKernel(fn, grid, dim3(kPWaves * kWave), args, 0, (hipStream_t)stream) == hipSuccess ? RAD_OK
                                                                                                    : RAD_E_DEVICE;
}
