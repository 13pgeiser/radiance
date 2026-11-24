/* rad_kv_i4r.h -- the rotated int4 KV cache (`kv-cache-dtype: i4r`, RAD_I4R), defined once.
 *
 * A token's row in one head of an i4r group is head_dim + 4 bytes (rad_kv_row_elems):
 *
 *   [0, HD/2)          K's codes, 4 bits each, element 2j in bits 0-3 of byte j, 2j+1 in 4-7
 *   [HD/2, HD)         V's codes, the same packing
 *   [HD, HD + 2)       K's scale, f16
 *   [HD + 2, HD + 4)   V's scale, f16
 *
 * What is stored is not the head's K (or V) but its rotation y = R x, R = H D / sqrt(HD): D flips
 * the sign of element i where bit i of RAD_KV_I4R_SIGNS is set, H is the Sylvester Hadamard matrix
 * of order HD (a power of two, at most 256). R is orthogonal, so a reader needs no per-token
 * inverse: q . k = (R q) . (R k) and sum_i a_i v_i = R^T sum_i a_i (R v_i). An attention over an
 * i4r group rotates its query once and un-rotates its output once a (token, head) row; its operands
 * and its output stay in the model's basis, as at every other cache dtype.
 *
 * The rotation spreads a few large channels (keys' outliers are per channel and survive RoPE as a
 * pair of channels) over the whole head, so one scale a head suffices. D matters: a component that
 * is constant over the head's channels (a shared bias) is one Walsh function, and H alone would
 * put all of it into one coefficient.
 *
 * A code c (two's complement, -8..7) stands for (c + 0.5) * scale: sixteen levels, symmetric, no
 * zero (a midrise quantiser, ~10% less mean square error than the fifteen levels of a midtread one
 * on Gaussian data). The scale is the one of sixteen candidates, absmax * (32 - j) / 240 for
 * j = 0..15 rounded to f16 (clamped at 8192 so 7.5 times it stays an f16), whose codes give the
 * smallest squared error over the head; the first such candidate on a tie. Clipping the largest
 * values trades their error for a finer step everywhere else (about 25% less error than absmax / 7.5
 * on Gaussian rows). A code is floor(y * (1 / scale)) clamped to -8..7; a zero scale stores codes 0
 * (values 0).
 *
 * Every step is in f32 with one IEEE rounding an operation, in an order a GPU wave reproduces; the
 * two products that feed a sum (a level less its value, a square added to the error) are explicit
 * fused multiply-adds, so a compiler's contraction setting cannot change them: the transform's stages by ascending stride with (a + b, a - b) butterflies,
 * then the multiply by 1 / sqrt(HD) (exact at HD 4^k); a candidate's error summed per lane over its
 * HD/32 contiguous elements, then over lanes by an xor butterfly 1, 2, 4, 8, 16. A store kernel
 * that follows this writes the same bytes as rad_kv_i4r_quant.
 *
 * The rotation is switchable for an ablation, process-wide: RADIANCE_KV_I4R_ROTATE=kv (the default)
 * rotates K and V, =k K only (the query is still rotated, the output is not un-rotated), =none
 * neither (plain per-head int4, the same layout and the same scale search). Every library in the
 * process reads the one variable (rad_kv_i4r_rot_mask), so the store and every reader agree; a cache
 * written under one setting is meaningless under another, so it is a test switch, not a deployment
 * knob, and the host tier must not outlive a change (a restart drops it).
 *
 * Header-only C, no allocation: libref, libavx, the tests and the libr4d selftest share it. */
#ifndef RAD_KV_I4R_H
#define RAD_KV_I4R_H

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "rad_plugin.h"   /* rad_f32_to_f16, rad_f16_to_f32 */

#ifdef __cplusplus
extern "C" {
#endif

#define RAD_KV_I4R_MAX_HD 256
#define RAD_KV_I4R_LANES  32
#define RAD_KV_I4R_CANDS  16

/* D: bit i set flips element i. Fixed forever: a cache written under one table is read under it
 * (splitmix64 from 0x4934524b56313234, "I4RKV124"). */
static const uint32_t RAD_KV_I4R_SIGNS[8] = {
    0xa80e5d37u, 0xa09eeca0u, 0x74da0220u, 0x1e739660u,
    0x63a4ec35u, 0x42061f18u, 0x392919a2u, 0xb850ed2eu
};

/* A token's row in a head, bytes. */
static inline int64_t rad_kv_i4r_row_bytes(int64_t head_dim) { return head_dim + 4; }
/* The head widths the format is defined at: a power of two, 32 to 256. */
static inline int rad_kv_i4r_hd_ok(int64_t head_dim) {
    return head_dim >= 32 && head_dim <= RAD_KV_I4R_MAX_HD && (head_dim & (head_dim - 1)) == 0;
}
static inline int rad_kv_i4r_flip(int i) { return (int)((RAD_KV_I4R_SIGNS[i >> 5] >> (i & 31)) & 1u); }

/* 1 / sqrt(n) as f32: exact at 4^k (64: 1/8, 256: 1/16). */
static inline float rad_kv_i4r_norm(int n) { return 1.0f / sqrtf((float)n); }

/* The unnormalised Walsh-Hadamard transform in place, stages by ascending stride. */
static inline void rad_kv_i4r_wht(float* v, int n) {
    for (int h = 1; h < n; h <<= 1)
        for (int i = 0; i < n; i += 2 * h)
            for (int j = i; j < i + h; ++j) {
                const float a = v[j], b = v[j + h];
                v[j]     = a + b;
                v[j + h] = a - b;
            }
}
/* y = R x in place: flip, transform, normalise. */
static inline void rad_kv_i4r_fwd(float* v, int n) {
    for (int i = 0; i < n; ++i) if (rad_kv_i4r_flip(i)) v[i] = -v[i];
    rad_kv_i4r_wht(v, n);
    const float s = rad_kv_i4r_norm(n);
    for (int i = 0; i < n; ++i) v[i] = v[i] * s;
}
/* x = R^T y in place: transform, normalise, flip. */
static inline void rad_kv_i4r_inv(float* v, int n) {
    rad_kv_i4r_wht(v, n);
    const float s = rad_kv_i4r_norm(n);
    for (int i = 0; i < n; ++i) {
        v[i] = v[i] * s;
        if (rad_kv_i4r_flip(i)) v[i] = -v[i];
    }
}

/* Which halves are rotated: bit 0 K, bit 1 V (RAD_KV_I4R_ROT_K / _V). From RADIANCE_KV_I4R_ROTATE,
 * read once: "kv" or unset 3, "k" 1, "none" or "0" 0, anything else 3. */
enum { RAD_KV_I4R_ROT_K = 1, RAD_KV_I4R_ROT_V = 2 };
static inline int rad_kv_i4r_rot_parse(const char* e) {
    if (!e || !*e) return 3;
    if (!strcmp(e, "k")) return 1;
    if (!strcmp(e, "none") || !strcmp(e, "0")) return 0;
    return 3;
}
static inline int rad_kv_i4r_rot_mask(void) {
    static int m = -1;
    if (m < 0) m = rad_kv_i4r_rot_parse(getenv("RADIANCE_KV_I4R_ROTATE"));
    return m;
}
static inline const char* rad_kv_i4r_rot_name(int m) {
    return m == 3 ? "K and V rotated" : m == 1 ? "K rotated, V plain" : m == 0 ? "plain (unrotated)"
                                                                            : "V rotated, K plain";
}

/* Candidate j's multiplier on the absmax: (32 - j) / 240 as f32. */
static inline float rad_kv_i4r_cand(int j) { return (float)(32 - j) / 240.0f; }
/* A candidate scale, rounded to f16 and clamped. */
static inline uint16_t rad_kv_i4r_scale_of(float amax, int j) {
    float s = amax * rad_kv_i4r_cand(j);
    if (s > 8192.0f) s = 8192.0f;
    return rad_f32_to_f16(s);
}
/* y's code against a scale (as f32) and its reciprocal. */
static inline int rad_kv_i4r_code_of(float y, float s, float inv) {
    if (!(s > 0.0f)) return 0;
    float c = floorf(y * inv);
    if (c < -8.0f) c = -8.0f;
    if (c > 7.0f)  c = 7.0f;
    return (int)c;
}
static inline float rad_kv_i4r_level(int c, float s) { return ((float)c + 0.5f) * s; }

/* Quantise a rotated head y[0..n): n/2 code bytes at `codes`, the f16 scale returned. */
static inline uint16_t rad_kv_i4r_quant(const float* y, int n, uint8_t* codes) {
    const int vpl = n / RAD_KV_I4R_LANES;
    float am = 0.0f;
    for (int i = 0; i < n; ++i) am = fmaxf(am, fabsf(y[i]));
    uint16_t best = 0;
    float berr = 0.0f;
    for (int j = 0; j < RAD_KV_I4R_CANDS; ++j) {
        const uint16_t sh = rad_kv_i4r_scale_of(am, j);
        const float s = rad_f16_to_f32(sh), inv = s > 0.0f ? 1.0f / s : 0.0f;
        float lane[RAD_KV_I4R_LANES];
        for (int l = 0; l < RAD_KV_I4R_LANES; ++l) {
            float e = 0.0f;
            for (int k = 0; k < vpl; ++k) {
                const float x = y[l * vpl + k];
                const float d = s > 0.0f
                    ? fmaf((float)rad_kv_i4r_code_of(x, s, inv) + 0.5f, s, -x) : -x;
                e = fmaf(d, d, e);
            }
            lane[l] = e;
        }
        for (int m = 1; m < RAD_KV_I4R_LANES; m <<= 1) {
            float nx[RAD_KV_I4R_LANES];
            for (int l = 0; l < RAD_KV_I4R_LANES; ++l) nx[l] = lane[l] + lane[l ^ m];
            memcpy(lane, nx, sizeof lane);
        }
        if (j == 0 || lane[0] < berr) { berr = lane[0]; best = sh; }
    }
    const float s = rad_f16_to_f32(best), inv = s > 0.0f ? 1.0f / s : 0.0f;
    for (int i = 0; i < n; i += 2) {
        const int c0 = rad_kv_i4r_code_of(y[i], s, inv), c1 = rad_kv_i4r_code_of(y[i + 1], s, inv);
        codes[i >> 1] = (uint8_t)(((unsigned)c0 & 15u) | (((unsigned)c1 & 15u) << 4));
    }
    return best;
}

/* Element d's code (two's complement nibble) from a code plane. */
static inline int rad_kv_i4r_code(const uint8_t* codes, int d) {
    const int nib = (codes[d >> 1] >> ((d & 1) * 4)) & 15;
    return nib >= 8 ? nib - 16 : nib;
}

/* One head of K (half 0) or V (half 1) into its token's row `row` (head_dim + 4 bytes): x is the
 * head in the model's basis, rotated first when `rot` is set. */
static inline void rad_kv_i4r_put_rot(uint8_t* row, int n, int half, const float* x, int rot) {
    float y[RAD_KV_I4R_MAX_HD];
    memcpy(y, x, (size_t)n * sizeof(float));
    if (rot) rad_kv_i4r_fwd(y, n);
    const uint16_t sh = rad_kv_i4r_quant(y, n, row + (size_t)half * (n / 2));
    memcpy(row + n + 2 * half, &sh, 2);
}
/* ... rotated as the process's setting says (rad_kv_i4r_rot_mask). */
static inline void rad_kv_i4r_put(uint8_t* row, int n, int half, const float* x) {
    rad_kv_i4r_put_rot(row, n, half, x, (rad_kv_i4r_rot_mask() >> half) & 1);
}
/* The scale of K (half 0) or V (half 1) in a row. */
static inline float rad_kv_i4r_scale(const uint8_t* row, int n, int half) {
    uint16_t h;
    memcpy(&h, row + n + 2 * half, 2);
    return rad_f16_to_f32(h);
}
/* A row's K or V in the rotated basis: y[d] = (c + 0.5) * scale. */
static inline void rad_kv_i4r_get_rot(const uint8_t* row, int n, int half, float* y) {
    const float s = rad_kv_i4r_scale(row, n, half);
    const uint8_t* c = row + (size_t)half * (n / 2);
    for (int d = 0; d < n; ++d) y[d] = rad_kv_i4r_level(rad_kv_i4r_code(c, d), s);
}
/* ... and in the model's basis (un-rotated where `rot` says it was stored rotated). */
static inline void rad_kv_i4r_get_mode(const uint8_t* row, int n, int half, float* x, int rot) {
    rad_kv_i4r_get_rot(row, n, half, x);
    if (rot) rad_kv_i4r_inv(x, n);
}
static inline void rad_kv_i4r_get(const uint8_t* row, int n, int half, float* x) {
    rad_kv_i4r_get_mode(row, n, half, x, (rad_kv_i4r_rot_mask() >> half) & 1);
}

#ifdef __cplusplus
}
#endif
#endif /* RAD_KV_I4R_H */
