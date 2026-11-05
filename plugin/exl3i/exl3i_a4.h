/* exl3i_a4.h -- exl3i's A4 prefill (W4A4, EXL3-V3 #46-03; plugin/exl3i/A4.md): what its host side, its device side and
 * its tests share. Plain C; the index maps and the quantiser's arithmetic are EXL3I_A4_HD (host and device compile the
 * same lines).
 *
 * THE PATH. A weight in codebook mul1i4 (the int4 grid, common/exl3i_decode.h) whose activation mode is a4g64 or
 * a4g128 (include/exl3_act.h) takes it at a launch of EXL3I_A8_MIN_ROWS real rows or more (the A8 path's threshold
 * and knob); below, the f16 path. One prefill step, per weight:
 *   1. actq4 (exl3i_a4_prep.hip): each row's x scaled by suh (suh.1 for a stacked gate_up's up half, a second plane)
 *      and rotated (rotate128_math, the f16 path's values bit for bit), then int4 with one f32 scale a (row, G inputs):
 *      scale = amax / 7, q = rint(clamp(v x 7 / amax, +-7)); aq [mats][M][K / 2] (the nibble order below), sa
 *      [mats][M][K / G] f32, and the row's half-step term ra [mats][M] f32: R = sum over its groups, in order, of
 *      f32(scale x f32(sum of the group's q)). One wave a row (so R's order is fixed).
 *   2. per column chunk (EXL3I_A8_CHUNK_BYTES of plane at most; one chunk at every trunk shape): wdec4
 *      (exl3i_a4_prep.hip) decodes the trellis once into the int4 plane, each value its grid index q (-8..7; the value
 *      is (q + 1/2) ST4);
 *   3. gemm (exl3i_a4_gemm.hip): the iu4 x iu4 tile (exl3i_4a4.hip.h), the activation scale folded every G inputs, the
 *      output Hadamard, + 64 R at each 128-row block's row 0 (the half step: x . (q + 1/2) = x . q + sum x / 2),
 *      x C = f32(ST4 x f32(1 / sqrt(128))), x svh, bf16 / f16 / f32.
 * The values A4 multiplies are the ideal grid (q + 1/2) ST4; mul1i4's fp16 values (what the f16 path and the quantiser
 * use) differ by at most 0.0017 of a step (fp16 rounding of (q + 1/2) ST4).
 *
 * THE NIBBLE ORDER. Within each 16-input block (one trellis tile's k) the 16 values sit at fragment positions p (byte
 * p / 2, low nibble for even p) with k = exl3i_i4_kl(p): p 0..7 k 0 2 8 10 1 3 9 11, p 8..15 k 4 6 12 14 5 7 13 15 --
 * the decoder's own element order (exl3i_rate.hip.h exl3i_pack4), so the weight decode packs without shuffles. The
 * activation rows use the same order, so the WMMA pairs the same inputs; the scale groups (64 or 128 inputs) are whole
 * blocks, so the permutation inside a block changes no sum. */
#ifndef EXL3I_A4_H
#define EXL3I_A4_H

#include <stdint.h>
#include "exl3i_a8.h"

#ifdef __HIPCC__
#define EXL3I_A4_HD __host__ __device__ __forceinline__
#else
#define EXL3I_A4_HD static inline
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* The tile's bias flush (exl3i_4a4.hip.h kFoldBias): every RBF groups. 1 (default): the fold's rounding ~0.15% of
 * A4's own activation noise power; 4: ~8% faster on the layer, ~2-4% of it (A4.md, step 1). A build-time choice; the
 * plugin reports it (exl3i_a4_rbf), the device test emulates it. */
#ifndef EXL3I_A4_RBF
#define EXL3I_A4_RBF 1
#endif

/* The inputs a scale of an A4 mode (exl3_act.h kind 3, a4g): 64 or 128, K a multiple of 256 (the tile's stage pair)
 * and of the group. 0 for anything else (refused). */
static inline int64_t exl3i_a4_group(int kind, int group, int64_t K) {
    if (kind == 3 && (group == 64 || group == 128) && K % 256 == 0 && K % group == 0) return group;
    return 0;
}

/* The A4 arena (as exl3i_a8.h's: the f16 path's region below the threshold shares the start). */
typedef struct Exl3iA4Plan {
    int64_t M, N, K;
    int32_t mats;      /* activation planes: 2 for a stacked gate_up */
    int32_t group;     /* 64 or 128 */
    int64_t ngr;       /* K / group */
    int64_t chunk;     /* weight columns a chunk: a multiple of 128 */
    int64_t aq_off, aq_bytes;   /* int4 [mats][M][K / 2] */
    int64_t sa_off, sa_bytes;   /* f32 [mats][M][ngr] */
    int64_t ra_off, ra_bytes;   /* f32 [mats][M] */
    int64_t w_off, w_bytes;     /* int4 plane of one chunk: [chunk / 16][K / 128][1024] */
    int64_t a4_bytes;           /* the A4 pieces' end (0 below the threshold) */
    int64_t f16_bytes;          /* the f16 path's region at min(M, threshold - 1) rows */
    int64_t total;
} Exl3iA4Plan;

/* 0, or -1: bad geometry (K not a positive multiple of 256, N of 128, N % 256 with stacked, M < 1, a group not 64 /
 * 128 dividing K, a chunk budget under one 128-column block). */
static inline int exl3i_a4_plan(int64_t M, int64_t N, int64_t K, int stacked, int64_t group, int64_t chunk_bytes,
                                int64_t min_rows, Exl3iA4Plan* p) {
    int64_t f16_rows, ch;
    if (!p || M < 1 || K < 256 || K % 256 || N < 128 || N % 128 || (stacked && N % 256) || min_rows < 1) return -1;
    if ((group != 64 && group != 128) || K % group) return -1;
    if (chunk_bytes < 128 * K / 2) return -1;
    p->M = M; p->N = N; p->K = K;
    p->mats = stacked ? 2 : 1;
    p->group = (int32_t)group;
    p->ngr = K / group;
    ch = chunk_bytes / (K / 2) / 128 * 128;
    p->chunk = ch < N ? ch : N;
    f16_rows = M < min_rows ? M : min_rows - 1;
    p->f16_bytes = exl3i_a8_align(f16_rows * 2 * K * 2);
    p->aq_off = p->sa_off = p->ra_off = p->w_off = p->aq_bytes = p->sa_bytes = p->ra_bytes = p->w_bytes = 0;
    p->a4_bytes = 0;
    if (M >= min_rows) {
        p->aq_bytes = exl3i_a8_align(p->mats * M * K / 2);
        p->sa_off = p->aq_off + p->aq_bytes;
        p->sa_bytes = exl3i_a8_align(p->mats * M * p->ngr * 4);
        p->ra_off = p->sa_off + p->sa_bytes;
        p->ra_bytes = exl3i_a8_align(p->mats * M * 4);
        p->w_off = p->ra_off + p->ra_bytes;
        p->w_bytes = exl3i_a8_align(p->chunk * K / 2);
        p->a4_bytes = p->w_off + p->w_bytes;
    }
    p->total = p->a4_bytes > p->f16_bytes ? p->a4_bytes : p->f16_bytes;
    return 0;
}

/* ---- the nibble order (above) ---- */
/* the input (0..15) of fragment position p (0..15) within a 16-input block, and its inverse */
EXL3I_A4_HD int exl3i_i4_kl(int p) {
    const int i = p & 7;
    return 4 * (p >> 3) + 2 * (i & 1) + 8 * ((i >> 1) & 1) + (i >> 2);
}
EXL3I_A4_HD int exl3i_i4_pos(int kl) {
    return 8 * ((kl >> 2) & 1) + 4 * (kl & 1) + ((kl >> 1) & 1) + 2 * ((kl >> 3) & 1);
}

/* The int4 plane: [N/16 row tiles][K/128 supertiles][32 lanes][32 bytes]; lane l's bytes 8 t .. 8 t + 7 are the
 * WMMA step t fragment (inputs 32 t .. 32 t + 31 of the supertile): the 16 inputs of tile T = 2 t + (l >> 4) of row
 * 16 rt + (l & 15), in the nibble order. The byte offset of W[n][k] (n chunk-local), its nibble in *nib. */
EXL3I_A4_HD int64_t exl3i_i4plane_off(int64_t n, int64_t k, int64_t K, int* nib) {
    const int64_t rt = n >> 4, ks = k >> 7;
    const int kk = (int)(k & 127), T = kk >> 4, p = exl3i_i4_pos(kk & 15), lane = (int)(n & 15) + 16 * (T & 1);
    *nib = p & 1;
    return (rt * (K >> 7) + ks) * 1024 + lane * 32 + 8 * (T >> 1) + (p >> 1);
}

/* An activation row's int4: [K / 2] bytes, 8 a 16-input block, the nibble order. The byte offset of input k. */
EXL3I_A4_HD int64_t exl3i_i4act_off(int64_t k, int* nib) {
    const int p = exl3i_i4_pos((int)(k & 15));
    *nib = p & 1;
    return 8 * (k >> 4) + (p >> 1);
}

/* ---- the activation quantiser: one (row, group), from the rotated f16 values as f32 ----
 * scale = amax / 7, q = rint(clamp(v x (7 / amax), +-7)); an all-zero group has scale 0 and q 0. IEEE f32, no
 * contraction (as exl3i_a8.h's). */
EXL3I_A4_HD float exl3i_a4_scale(float amax) { return amax / 7.0f; }
EXL3I_A4_HD float exl3i_a4_inv(float amax) { return amax > 0.0f ? 7.0f / amax : 0.0f; }
EXL3I_A4_HD int exl3i_a4_q(float v, float inv) {
    float q = v * inv;
    q = q < -7.0f ? -7.0f : q > 7.0f ? 7.0f : q;
    return (int)rintf(q);
}

/* C, the store's constant: f32(ST4 x f32(1 / sqrt(128))) (ST4 = common/exl3i_decode.h EXL3I_I4_ST). A8 on mul1i4
 * multiplies the int8 index 2q + 1 by ST4 / 2 instead of WS. */
#define EXL3I_A4_ST (2.6f / 7.5f)

#ifdef __cplusplus
}  /* extern "C" */
#endif

#endif /* EXL3I_A4_H */
