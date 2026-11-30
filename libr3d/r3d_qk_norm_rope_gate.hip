/* r3d_qk_norm_rope_gate.hip -- qk_norm_rope_gate: the gated-attention QKV preamble in one pass:
 * split [q|gate] per head, QK RMS norm over the head, partial NeoX RoPE from a precomputed
 * cos/sin table (rope_table's plane), and the gate copy.
 *
 * Ported from libhalo/halo_qk_norm_rope_gate.hip (the unchained, KV-less form), adapted to libr3d's
 * helpers. The norm's sum of squares is folded the way libr3d's rmsnorm_kernel folds a row of at
 * most 256 (lane l sums columns l, l+32, ... ascending, then wave_sum, then 1/sqrtf), so q, k and
 * the gate come out byte-identical to rmsnorm + rope + a gate copy. The norm output is rounded to
 * bf16 before the rotation, as the unfused chain does by storing it.
 *
 * One block per (token, head), 256 threads, one element per lane (head_dim 64, 128 or 256).
 */
#include "r3d.h"
#include "r3d_args.h"
#include "r3d_common.h"
#include "r3d_launch.h"
#include "r3dh_chain.h"

#include <cmath>
#include <cstdint>

namespace {

/* The paged cache the KV form writes: kv_store's operands and parameters in one argument, to stay
 * inside the emitter's parameter budget. Only the E4M3 form reads the descales. */
struct QkKvStore {
  const uint16_t* v;
  const int32_t*        slot;
  void*                 cache;
  int   v_pitch, block_size, n_blocks;
  float k_inv, v_inv;
  int   row;   /* fp8_v4 / k6_v4: a token's bytes in a page, 25 or 22 * HD / 16 */
  /* QK_KV_STREAMED only: the group's host mirror and per-layer residency map, as
   * kv_store_streamed takes them (libhalo/halo_model_bf16.hip). `blocks` is the mirror's block
   * count (the id space) while `n_blocks` stays the ring depth. */
  const int32_t*        res;
  void*                 host;
  int                   blocks;
};

/* The cache forms KV selects. The two streamed forms are the same store into two planes, E4M3
 * and bf16. */
enum { QK_KV_NONE = 0, QK_KV_FP8 = 1, QK_KV_BF16 = 2, QK_KV_F8V4 = 3, QK_KV_K6V4 = 4,
       QK_KV_STREAMED = 5, QK_KV_STREAMED_BF16 = 6, QK_KV_I8 = 7, QK_KV_STREAMED_I8 = 8 };
#define R3D_QK_NORM_ROPE_GATE_PARAMS                                                            \
    const uint16_t* __restrict__ QG, const uint16_t* __restrict__ K,                \
    uint16_t* __restrict__ QO, uint16_t* __restrict__ KO,                           \
    uint16_t* __restrict__ GO, const void* __restrict__ WQ,                               \
    const void* __restrict__ WK, const void* __restrict__ CS, const void* __restrict__ POS,     \
    long cs_rows, int nq, int nkv, int rot, float eps, float wadd, int qg_pitch,                \
    int k_pitch, int cs_f32, int pos_i64, int w_f32, QkKvStore kvs
template <int HD, int KV = QK_KV_NONE>
__device__ __forceinline__ void r3d_qk_norm_rope_gate_body(R3D_QK_NORM_ROPE_GATE_PARAMS) {
  constexpr int THR = 256;
  __shared__ float sq[THR];
  const int tok = blockIdx.x, h = blockIdx.y;
  const int t = threadIdx.x;
  const long p = pos_i64 ? ((const long*)POS)[tok] : (long)((const int*)POS)[tok];
  const int half = rot >> 1;
  const bool isk = h >= nq;
  const int lh = isk ? h - nq : h;
  const uint16_t* in = isk ? (K + (size_t)tok * k_pitch + (size_t)lh * HD)
                                 : (QG + (size_t)tok * qg_pitch + (size_t)lh * 2 * HD);
  // The gain is f32 in this engine's plugins and bf16 in vLLM's; its width follows the operand.
  const void* w = isk ? WK : WQ;
  uint16_t* out = isk ? (KO + ((size_t)tok * nkv + lh) * HD)
                            : (QO + ((size_t)tok * nq + lh) * HD);
  const float* csf = (const float*)CS;
  const uint16_t* csb = (const uint16_t*)CS;

  // Spelled once so this lane's element and its rotary partner cannot use different widths.
  auto gain = [&](int i) -> float {
    return w_f32 ? ((const float*)w)[i] : bf16_to_f32(((const uint16_t*)w)[i]);
  };
  // Rounded to bf16 before the rotation; see the bit-identity note at the top of this file.
  auto normed = [&](float v, float g, float inv) -> float {
    return bf16_to_f32(f32_to_bf16(v * inv * (g + wadd)));
  };

  // Everything the rotation reads is loaded before the reduction, so it is in flight during the
  // sum of squares: this lane's element and gain, its partner's, and its cos and sin. Indices are
  // clamped instead of guarding the loads (a lane past the head reads its last element; a lane past
  // the rotary range reads its own element and table column 0, which exists since rot >= 2), and
  // the values are used only where the guards below allow.
  const int tc = t < HD ? t : HD - 1;
  const bool rl = t < rot, first = t < half;
  const int pt = rl ? (first ? t + half : t - half) : tc;
  const int ci = rl ? (first ? t : t - half) : 0;
  // The table row is clamped: a padded row (negative) or a position past the table's height has no
  // row rope_table wrote, and must not read outside the plane.
  const size_t co = (size_t)(p < 0 ? 0 : (p < cs_rows ? p : cs_rows - 1)) * rot;
  const float vt = bf16_to_f32(in[tc]), gt = gain(tc);
  const float vp = bf16_to_f32(in[pt]), gp = gain(pt);
  const float c = cs_f32 ? csf[co + ci] : bf16_to_f32(csb[co + ci]);
  const float s = cs_f32 ? csf[co + half + ci] : bf16_to_f32(csb[co + half + ci]);

  // libr3d's rmsnorm bracketing for a row of at most 256: lane l folds columns l, l+32, ...
  // ascending from 0, then wave_sum. Each thread squares its element into LDS, and every thread
  // folds its own lane's column, so every wave holds the same sum.
  sq[t] = (t < HD) ? vt * vt : 0.0f;
  __syncthreads();
  float ss = 0.0f;
  for (int w = 0; w < HD / 32; ++w) ss += sq[w * 32 + (t & 31)];
  const float inv = 1.0f / sqrtf(wave_sum(ss) / (float)HD + eps);

  float res = 0.0f;
  if (t < HD) {
    res = normed(vt, gt, inv);
    if (rl) {
      const float xp = normed(vp, gp, inv);
      res = first ? (res * c - xp * s) : (xp * s + res * c);
    }
  }
  // Every lane must read its input before any lane writes back: the engine rotates `k` in place,
  // and a lane's partner is a memory read, so without this barrier it may already be overwritten.
  // The failure is a ~1% scatter of wrong elements that looks like rounding; halo_selftest's
  // byte-equality row catches it.
  __syncthreads();
  if (t < HD) {
    out[t] = f32_to_bf16(res);
    // `gate_out` is optional: a caller that reads the gate straight from the interleaved projection
    // (the fp8 block, via gate_quant_fp8) passes none.
    if (!isk && GO) GO[((size_t)tok * nq + lh) * HD + t] = in[HD + t];
  }
  /* KV_STORE_HOOK: ticket 04a inserts the int8 cache store here. */
  if constexpr (KV == QK_KV_I8 || KV == QK_KV_STREAMED_I8) {
    // The int8 cache (kv_store_i8's bytes): the head's k and v each as int8 codes against one f16
    // scale, the head's absmax / 127, taken over the block through LDS. `isk` is uniform over the
    // block, so every thread of a k head's block meets the barrier.
    if (isk) {
      __shared__ float s_m[2][THR / 32];
      const bool in = t < HD;
      const float kf = in ? bf16_to_f32(f32_to_bf16(res)) : 0.0f;
      const float vf =
          in ? bf16_to_f32(kvs.v[(size_t)tok * kvs.v_pitch + (size_t)lh * HD + t]) : 0.0f;
      float km = wave_max(fabsf(kf)), vm = wave_max(fabsf(vf));
      if ((t & 31) == 0) { s_m[0][t >> 5] = km; s_m[1][t >> 5] = vm; }
      __syncthreads();
      km = 0.0f; vm = 0.0f;
#pragma unroll
      for (int wv = 0; wv < THR / 32; ++wv) {
        km = fmaxf(km, s_m[0][wv]);
        vm = fmaxf(vm, s_m[1][wv]);
      }
      const int32_t sl = kvs.slot[tok];
      constexpr bool STREAMED = KV == QK_KV_STREAMED_I8;
      const uint32_t id_space = (uint32_t)(STREAMED ? kvs.blocks : kvs.n_blocks);
      if (in && sl >= 0 && (uint32_t)sl / (uint32_t)kvs.block_size < id_space) {
        const uint32_t blk = (uint32_t)sl / (uint32_t)kvs.block_size;
        const uint32_t off = (uint32_t)sl % (uint32_t)kvs.block_size;
        const size_t rowb = (size_t)(2 * HD + 4);
        const __fp16 k16 = (__fp16)fminf(km / 127.0f, 515.0f);
        const __fp16 v16 = (__fp16)fminf(vm / 127.0f, 515.0f);
        const float ksc = (float)k16, vsc = (float)v16;
        const float kr = ksc > 0.0f ? rintf(kf / ksc) : 0.0f;
        const float vr = vsc > 0.0f ? rintf(vf / vsc) : 0.0f;
        const unsigned char kc = (unsigned char)(signed char)(int)fminf(fmaxf(kr, -127.0f), 127.0f);
        const unsigned char vc = (unsigned char)(signed char)(int)fminf(fmaxf(vr, -127.0f), 127.0f);
        auto put = [&](unsigned char* c) {
          c[t]      = kc;
          c[HD + t] = vc;
          if (t == 0) {
            *(uint16_t*)(c + 2 * HD)     = __builtin_bit_cast(uint16_t, k16);
            *(uint16_t*)(c + 2 * HD + 2) = __builtin_bit_cast(uint16_t, v16);
          }
        };
        if constexpr (STREAMED) {
          const size_t o = ((size_t)lh * kvs.block_size + off) * rowb;
          const size_t brow = (size_t)nkv * kvs.block_size * rowb;
          put((unsigned char*)kvs.host + (size_t)blk * brow + o);
          const int32_t rs = kvs.res[blk];
          if (rs >= 0 && (uint32_t)rs < (uint32_t)kvs.n_blocks)
            put((unsigned char*)kvs.cache + (size_t)rs * brow + o);
        } else {
          put((unsigned char*)kvs.cache + (((size_t)blk * nkv + lh) * kvs.block_size + off) * rowb);
        }
      }
    }
  } else if constexpr (KV == QK_KV_BF16) {
    if (isk && t < HD) {
      const int32_t sl = kvs.slot[tok];
      if (sl >= 0 && (uint32_t)sl / (uint32_t)kvs.block_size < (uint32_t)kvs.n_blocks) {
        const uint32_t blk = (uint32_t)sl / (uint32_t)kvs.block_size;
        const uint32_t off = (uint32_t)sl % (uint32_t)kvs.block_size;
        const size_t rowb = (size_t)(2 * HD);
        const size_t at = ((size_t)blk * nkv * kvs.block_size + off) * rowb +
                          (size_t)lh * kvs.block_size * rowb;
        uint16_t* c = (uint16_t*)kvs.cache + at;
        c[t]      = f32_to_bf16(res);
        c[HD + t] = kvs.v[(size_t)tok * kvs.v_pitch + (size_t)lh * HD + t];
      }
    }
  }
}

template <int HD, int KV, class CH = HaloUnchained>
__global__ __launch_bounds__(256)
void r3d_qk_norm_rope_gate_kernel(R3D_QK_NORM_ROPE_GATE_PARAMS) {
  if (CH::on) r3dh_chain_wait();
  r3d_qk_norm_rope_gate_body<HD, KV>(QG, K, QO, KO, GO, WQ, WK, CS, POS, cs_rows, nq, nkv, rot,
                                     eps, wadd, qg_pitch, k_pitch, cs_f32, pos_i64, w_f32, kvs);
  if (CH::on) r3dh_chain_done();
}
#undef R3D_QK_NORM_ROPE_GATE_PARAMS

enum { QK_QGATE = 0, QK_K, QK_COSSIN, QK_POS, QK_WQ, QK_WK, QK_QOUT, QK_KOUT, QK_GOUT,
       QK_V, QK_SLOT, QK_CACHE, QK_RES, QK_HOST };

/* The body of both forms; KVF is the kv_store fold and `kvs` its cache, already checked. */
template <int KVF>
static int qk_body(const RadArgs* args, RadStream stream, const QkKvStore& kvs) {
  const RadTensor* qg = r3d_opt(args, QK_QGATE);
  const RadTensor* k  = r3d_opt(args, QK_K);
  const RadTensor* cs = r3d_opt(args, QK_COSSIN);
  const RadTensor* po = r3d_opt(args, QK_POS);
  const RadTensor* wq = r3d_opt(args, QK_WQ);
  const RadTensor* wk = r3d_opt(args, QK_WK);
  const RadTensor* qo = r3d_opt(args, QK_QOUT);
  const RadTensor* ko = r3d_opt(args, QK_KOUT);
  const RadTensor* go = r3d_opt(args, QK_GOUT);
  // The k-only form: `n_head` 0 means there is no [q|gate] projection to split (each head is a
  // plain `head_dim` run), so `q_gate`, `q_w` and `q_out` are absent and every head is served off
  // `k`. The kernel needs nothing for it: `isk` is `h >= nq`, so at nq 0 every block takes the k
  // path and the absent operands (null via r3d_p / r3d_wp) are never dereferenced.
  if (!k || !cs || !po || !wk || !ko) return R3D_NO(RAD_E_INVAL);
  if (!r3d_contig(cs) || !r3d_contig(po) || !r3d_contig(wk)) return R3D_NO(RAD_E_STRIDE);
  if (!r3d_contig(ko)) return R3D_NO(RAD_E_STRIDE);
  if (go && !r3d_contig(go)) return R3D_NO(RAD_E_STRIDE);

  const long long hd  = r3d_geti_or(args, "head_dim", 0);
  const long long nq  = r3d_geti_or(args, "n_head", 0);
  const long long nkv = r3d_geti_or(args, "n_head_kv", 0);
  const long long rot = r3d_geti_or(args, "rot", 0);
  if (nq < 0 || nkv < 1) return R3D_NO(RAD_E_SHAPE);
  if (nq >= 1 && (!qg || !wq || !qo)) return R3D_NO(RAD_E_INVAL);
  if (qg && (!r3d_contig(wq) || !r3d_contig(qo))) return R3D_NO(RAD_E_STRIDE);

  const long long qg_pitch = qg ? r3d_row_pitch(qg) : 0;
  const long long k_pitch  = r3d_row_pitch(k);
  if (qg_pitch < 0 || k_pitch < 0) return R3D_NO(RAD_E_STRIDE);

  // The row count is the operand's; which operand carries it depends on the form.
  const long long M = qg ? qg->shape[0] : k->shape[0];
  if (M < 1) return R3D_NO(RAD_E_SHAPE);
  if (hd != 64 && hd != 128 && hd != 256) return R3D_NO(RAD_E_SHAPE);   // the compiled set
  if (rot < 2 || (rot & 1) || rot > hd) return R3D_NO(RAD_E_SHAPE);
  const long long cs_rows = r3d_numel(cs) / rot;
  if (cs_rows < 1 || r3d_numel(cs) % rot) return R3D_NO(RAD_E_SHAPE);

  const float eps  = (float)r3d_getf(args, "eps", 1e-6);
  const float wadd = (float)r3d_getf(args, "wadd", 0.0);
  // The width flags come from the operands: a cos/sin table in f32 and positions in int64 are what
  // the tensors say they are.
  const int cs_f32  = (cs->dtype == RAD_F32) ? 1 : 0;
  const int pos_i64 = (po->dtype == RAD_I64) ? 1 : 0;
  // The norm gain's width is the operand's too (f32 in every architecture plugin here, bf16 in
  // vLLM). One flag serves both gains, so they must agree.
  if (wq && wq->dtype != wk->dtype) return R3D_NO(RAD_E_DTYPE);
  if (wk->dtype != RAD_F32 && wk->dtype != RAD_BF16) return R3D_NO(RAD_E_DTYPE);
  const int w_f32 = (wk->dtype == RAD_F32) ? 1 : 0;

  const int nh = (int)(nq + nkv);
  /* the chained form (r3dh_chain.h) where the row resolved with `chain`, at decode heights, as libhalo's launcher */
  const bool chain = r3d_geti_or(args, "chain", 0) != 0 && M <= 64;
#define R3D_QKG_E(H, CH_)                                                                          \
    R3D_KLAUNCH(R3D_KNAME(r3d_qk_norm_rope_gate_kernel<H, KVF, CH_>), dim3((uint32_t)M, (uint32_t)nh), \
                dim3(256), (hipStream_t)(uintptr_t)stream, (const uint16_t*)r3d_p(qg),           \
                (const uint16_t*)r3d_p(k), (uint16_t*)r3d_wp(qo), (uint16_t*)r3d_wp(ko),         \
                (uint16_t*)r3d_wp(go), r3d_p(wq), r3d_p(wk), r3d_p(cs), r3d_p(po),               \
                (long)cs_rows, (int)nq, (int)nkv, (int)rot, eps, wadd, (int)qg_pitch,            \
                (int)k_pitch, cs_f32, pos_i64, w_f32, kvs)
#define R3D_QKG_L(H) do { if (chain) R3D_QKG_E(H, r4dchain); else R3D_QKG_E(H, HaloUnchained); } while (0)
  switch (hd) {
    case 64:  R3D_QKG_L(64); break;
    case 128: R3D_QKG_L(128); break;
    default:  R3D_QKG_L(256); break;
  }
#undef R3D_QKG_L
#undef R3D_QKG_E
  return hipGetLastError() == hipSuccess ? RAD_OK : R3D_NO(RAD_E_DEVICE);
}

}  /* namespace */

extern "C" int r3d_rad_qk_norm_rope_gate(const RadArgs* args, RadStream stream) {
  return qk_body<QK_KV_NONE>(args, stream, QkKvStore{});
}

/* The prologue with the int8 KV store folded in: qk_norm_rope_gate's operands, then kv_store's `v`,
 * `slot_mapping` and `kv_cache` (kv_store's `k` is the prologue's own `k_out`). The cache is
 * [n_blocks, kv_heads, block_size, 2 * head_dim + 4] int8, one slot per prologue row; the bytes are
 * kv_store_i8's. */
extern "C" int r3d_rad_qk_norm_rope_gate_kv_store_i8(const RadArgs* args, RadStream stream) {
  const RadTensor* k  = r3d_opt(args, QK_K);
  const RadTensor* qg = r3d_opt(args, QK_QGATE);
  const RadTensor* v  = r3d_opt(args, QK_V);
  const RadTensor* sm = r3d_opt(args, QK_SLOT);
  const RadTensor* kv = r3d_opt(args, QK_CACHE);
  if (!k || !v || !sm || !kv) return R3D_NO(RAD_E_INVAL);
  if (v->dtype != RAD_BF16 || sm->dtype != RAD_I32 || kv->dtype != RAD_I8)
    return R3D_NO(RAD_E_DTYPE);
  if (!r3d_contig(sm) || !r3d_contig(kv)) return R3D_NO(RAD_E_STRIDE);

  const long long hd  = r3d_geti_or(args, "head_dim", 0);
  const long long nkv = r3d_geti_or(args, "n_head_kv", 0);
  const long long bs  = r3d_geti_or(args, "block_size", 0);
  if (hd <= 0 || nkv <= 0 || bs <= 0) return R3D_NO(RAD_E_SHAPE);
  if (kv->rank != 4 || kv->shape[1] != nkv || kv->shape[2] != bs || kv->shape[3] != 2 * hd + 4)
    return R3D_NO(RAD_E_SHAPE);
  const long long M = qg ? qg->shape[0] : k->shape[0];
  long long Mv = 0;
  const long long v_ld = r3d_rows_pitch(v, nkv * hd, &Mv);
  if (v_ld < 0) return R3D_NO(RAD_E_STRIDE);
  if (Mv < M || r3d_numel(sm) != M) return R3D_NO(RAD_E_SHAPE);

  QkKvStore kvs{};
  kvs.v          = (const uint16_t*)r3d_p(v);
  kvs.slot       = (const int32_t*)r3d_p(sm);
  kvs.cache      = r3d_wp(kv);
  kvs.v_pitch    = (int)v_ld;
  kvs.block_size = (int)bs;
  kvs.n_blocks   = (int)kv->shape[0];
  return qk_body<QK_KV_I8>(args, stream, kvs);
}

/* The prologue with the bf16 KV store folded in: qk_norm_rope_gate's operands, then kv_store's `v`,
 * `slot_mapping` and `kv_cache` (kv_store's `k` is the prologue's own `k_out`). The cache is
 * [n_blocks, kv_heads, block_size, 2 * head_dim] bf16, one slot per prologue row; the bytes are
 * kv_store_bf16's. */
extern "C" int r3d_rad_qk_norm_rope_gate_kv_store_bf16(const RadArgs* args, RadStream stream) {
  const RadTensor* k  = r3d_opt(args, QK_K);
  const RadTensor* qg = r3d_opt(args, QK_QGATE);
  const RadTensor* v  = r3d_opt(args, QK_V);
  const RadTensor* sm = r3d_opt(args, QK_SLOT);
  const RadTensor* kv = r3d_opt(args, QK_CACHE);
  if (!k || !v || !sm || !kv) return R3D_NO(RAD_E_INVAL);
  if (v->dtype != RAD_BF16 || sm->dtype != RAD_I32 || kv->dtype != RAD_BF16)
    return R3D_NO(RAD_E_DTYPE);
  if (!r3d_contig(sm) || !r3d_contig(kv)) return R3D_NO(RAD_E_STRIDE);

  const long long hd  = r3d_geti_or(args, "head_dim", 0);
  const long long nkv = r3d_geti_or(args, "n_head_kv", 0);
  const long long bs  = r3d_geti_or(args, "block_size", 0);
  if (hd <= 0 || nkv <= 0 || bs <= 0) return R3D_NO(RAD_E_SHAPE);
  if (kv->rank != 4 || kv->shape[1] != nkv || kv->shape[2] != bs || kv->shape[3] != 2 * hd)
    return R3D_NO(RAD_E_SHAPE);
  const long long M = qg ? qg->shape[0] : k->shape[0];
  long long Mv = 0;
  const long long v_ld = r3d_rows_pitch(v, nkv * hd, &Mv);
  if (v_ld < 0) return R3D_NO(RAD_E_STRIDE);
  if (Mv < M || r3d_numel(sm) != M) return R3D_NO(RAD_E_SHAPE);

  QkKvStore kvs{};
  kvs.v          = (const uint16_t*)r3d_p(v);
  kvs.slot       = (const int32_t*)r3d_p(sm);
  kvs.cache      = r3d_wp(kv);
  kvs.v_pitch    = (int)v_ld;
  kvs.block_size = (int)bs;
  kvs.n_blocks   = (int)kv->shape[0];
  return qk_body<QK_KV_BF16>(args, stream, kvs);
}
