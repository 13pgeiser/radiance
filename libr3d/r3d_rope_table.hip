/* r3d_rope_table.hip -- the cos/sin plane a fused prologue reads, written at each position's own
 * row of a [max_ctx, rot] table: rot values a row, cos for the first half and sin for the second.
 *
 * Ported from libhalo/halo_qk_norm_rope_gate.hip's rope_table body and shim, adapted to libr3d's
 * helpers and launch macros. The arithmetic is unchanged: `1.0f / powf(theta, 2i/den)` with `den`
 * the ladder's width (`rot` for `rotary`, `head_dim` for `head`), the position divided by `rscale`
 * in f32, `sincosf`, and the products consumed in f32 by the caller. The angles are `rope`'s
 * exactly; changing any of it changes the model's output.
 *
 * Only the rows `positions` names are written; a negative position, or one at or past the table's
 * height, writes nothing.
 */
#include "r3d.h"
#include "r3d_args.h"
#include "r3d_common.h"
#include "r3d_launch.h"
#include "r3dh_chain.h"
#include "rad_yarn.h"

#include <cmath>

namespace {

// Each position is written at its own row, so the table has a row per nameable position and only
// the rows a step touches are filled (kilobytes at decode, not the whole ~6 MB table). Rows nothing
// addresses are never read.
//
// The arithmetic is halo_model_bf16.hip's rope_kernel line for line, which makes the fusion
// bit-identical: `1.0f / powf(theta, 2i/den)` with `den` the ladder's width (`rot` for `rotary`,
// `head_dim` for `head`), the position divided by `rscale` in f32, `sincosf`, and the products
// consumed in f32 by the caller. Changing any of it changes the model's output.
#define R3D_ROPE_TABLE_PARAMS                                                                \
    const void* __restrict__ POS, void* __restrict__ CS, long rows, int rot, int den,           \
    float theta, float rscale, int cs_f32, int pos_i64, RadYarn yarn
__device__ __forceinline__ void r3d_rope_table_body(R3D_ROPE_TABLE_PARAMS) {
  const int m = blockIdx.x;
  const long pp = pos_i64 ? ((const long*)POS)[m] : (long)((const int*)POS)[m];
  // A padded row addresses no table row, and a position at or past the table's height writes
  // nothing (it would land in whatever the arena placed after the plane). libref and libavx skip
  // the same rows.
  if (pp < 0 || pp >= rows) return;
  const int half = rot >> 1;
  const float p = (float)pp / (rscale != 0.0f ? rscale : 1.0f);
  const size_t o = (size_t)pp * rot;
  for (int i = threadIdx.x; i < half; i += (int)blockDim.x) {
    const float inv = yarn.frequency(1.0f / powf(theta, (float)(2 * i) / (float)den), i);
    float c, s;
    sincosf(p * inv, &s, &c);
    if (yarn.factor != 0.0f) { c *= yarn.magnitude; s *= yarn.magnitude; }
    if (cs_f32) {
      ((float*)CS)[o + i] = c;
      ((float*)CS)[o + half + i] = s;
    } else {
      ((uint16_t*)CS)[o + i] = f32_to_bf16(c);
      ((uint16_t*)CS)[o + half + i] = f32_to_bf16(s);
    }
  }
}

// The kernel around the body.
template <class CH>
__global__ __launch_bounds__(64)
void r3d_rope_table_kernel(R3D_ROPE_TABLE_PARAMS) {
  if (CH::on) r3dh_chain_wait();
  r3d_rope_table_body(POS, CS, rows, rot, den, theta, rscale, cs_f32, pos_i64, yarn);
  if (CH::on) r3dh_chain_done();
}

static int r3d_rope_table_launch(long pos, long cs, int M, long rows, int rot, int den, float theta,
                                 float rscale, int cs_f32, int pos_i64, RadYarn yarn,
                                 long stream, bool chain) {
  if (!pos || !cs) return -1;
  if (M <= 0 || rows <= 0 || rot < 2 || (rot & 1) || den <= 0) return -2;
#define R3D_RT(CH_) R3D_KLAUNCH(R3D_KNAME(r3d_rope_table_kernel<CH_>), dim3((uint32_t)M), dim3(64), \
              (hipStream_t)(uintptr_t)stream, (const void*)(uintptr_t)pos,                          \
              (void*)(uintptr_t)cs, rows, rot, den, theta, rscale, cs_f32, pos_i64, yarn)
  if (chain && M <= 64) R3D_RT(r4dchain); else R3D_RT(HaloUnchained);   /* decode heights, as libhalo */
#undef R3D_RT
  return hipGetLastError() == hipSuccess ? 0 : -4;
}

}  /* namespace */

extern "C" int r3d_rad_rope_table(const RadArgs* args, RadStream stream) {
  const RadTensor* po = r3d_opt(args, 0);
  const RadTensor* cs = r3d_opt(args, 1);
  if (!po || !cs) return R3D_NO(RAD_E_INVAL);
  if (!r3d_contig(po) || !r3d_contig(cs)) return R3D_NO(RAD_E_STRIDE);
  if (cs->dtype != RAD_F32 && cs->dtype != RAD_BF16) return R3D_NO(RAD_E_DTYPE);
  if (po->dtype != RAD_I32 && po->dtype != RAD_I64) return R3D_NO(RAD_E_DTYPE);

  /* The row count is the operand's: `M` is declared as a band ceiling, but the call carries a
   * step's rows. */
  const long long M   = r3d_numel(po);
  const long long rot = r3d_geti_or(args, "rot", 0);
  if (M < 1 || rot < 2 || (rot & 1)) return R3D_NO(RAD_E_SHAPE);
  if (r3d_numel(cs) % rot) return R3D_NO(RAD_E_SHAPE);
  const long long rows = r3d_numel(cs) / rot;
  if (rows < 1) return R3D_NO(RAD_E_SHAPE);

  /* `ladder`: `rotary` (default) measures the base ladder in `rot`; `head` in `head_dim`, the
   * proportional variant. `rope_table` has no head_dim by default, so `head` needs the parameter. */
  const long long head_dim = r3d_geti_or(args, "head_dim", 0);
  const char* lad = r3d_gets(args, "ladder");
  long long den = rot;
  if (lad) {
    if (!std::strcmp(lad, "head")) {
      if (head_dim <= 0) return R3D_NO(RAD_E_SHAPE);
      den = head_dim;
    } else if (std::strcmp(lad, "rotary")) {
      return R3D_NO(RAD_E_UNSUPPORTED);
    }
  }

  const float theta  = (float)r3d_getf(args, "theta", 10000.0);
  const float rscale = (float)r3d_getf(args, "scale", 1.0);
  const RadYarn yarn = rad_yarn_args(args);
  if (!rad_yarn_valid(yarn) || (yarn.factor != 0.0f && rscale != 1.0f))
    return R3D_NO(RAD_E_INVAL);

  const int rc = r3d_rope_table_launch(
      (long)(uintptr_t)r3d_p(po), (long)(uintptr_t)r3d_wp(cs), (int)M, (long)rows, (int)rot, (int)den,
      theta, rscale, cs->dtype == RAD_F32 ? 1 : 0, po->dtype == RAD_I64 ? 1 : 0, yarn,
      (long)stream, r3d_geti_or(args, "chain", 0) != 0);
  return rc == 0 ? RAD_OK : R3D_NO(RAD_E_DEVICE);
}
