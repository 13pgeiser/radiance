#ifndef RAD_PHILOX_H
#define RAD_PHILOX_H

/* Counter-based Gaussian noise, the single definition every kernel library uses, so an image's
 * starting latent depends only on its seed: not on the batch it shares a pass with, the rank
 * count, or the order its rows are visited in.
 *
 * Element e of a seed's stream is Philox4x32-10 at counter (e / 4, 0) keyed by the 64-bit seed,
 * its four words made uniform in (0, 1) as ((w >> 8) + 0.5) * 2^-24 and paired by Box-Muller --
 * words 0 and 1 give elements 4g and 4g+1 (r cos t, r sin t), words 2 and 3 give 4g+2 and 4g+3.
 * f32 throughout. A library's libm may differ from another's in the last place of log, cos and
 * sin, so two libraries agree to a tolerance and each agrees with itself exactly. */
#include <stdint.h>
#include <string.h>
#include <math.h>

#if defined(__HIPCC__)
#define RAD_PHILOX_HD __host__ __device__ __forceinline__
#else
#define RAD_PHILOX_HD static inline
#endif

RAD_PHILOX_HD void rad_philox4x32_10(uint32_t c[4], uint32_t k0, uint32_t k1) {
    const uint32_t M0 = 0xD2511F53u, M1 = 0xCD9E8D57u, W0 = 0x9E3779B9u, W1 = 0xBB67AE85u;
    for (int r = 0; r < 10; ++r) {
        const uint64_t p0 = (uint64_t)M0 * c[0], p1 = (uint64_t)M1 * c[2];
        const uint32_t hi0 = (uint32_t)(p0 >> 32), lo0 = (uint32_t)p0;
        const uint32_t hi1 = (uint32_t)(p1 >> 32), lo1 = (uint32_t)p1;
        const uint32_t n0 = hi1 ^ c[1] ^ k0, n2 = hi0 ^ c[3] ^ k1;
        c[0] = n0; c[1] = lo1; c[2] = n2; c[3] = lo0;
        k0 += W0;
        k1 += W1;
    }
}

/* Element `e` of the standard-normal stream of `seed`. */
RAD_PHILOX_HD float rad_philox_normal(uint64_t seed, uint64_t e) {
    const uint64_t g = e >> 2;
    uint32_t c[4] = { (uint32_t)g, (uint32_t)(g >> 32), 0u, 0u };
    rad_philox4x32_10(c, (uint32_t)seed, (uint32_t)(seed >> 32));
    const int j = (int)(e & 3u);
    const uint32_t wa = c[(j >> 1) * 2], wb = c[(j >> 1) * 2 + 1];
    const float ua = ((float)(wa >> 8) + 0.5f) * (1.0f / 16777216.0f);
    const float ub = ((float)(wb >> 8) + 0.5f) * (1.0f / 16777216.0f);
    const float r = sqrtf(-2.0f * logf(ua));
    const float t = 6.28318530717958647692f * ub;
    return (j & 1) ? r * sinf(t) : r * cosf(t);
}

/* Element `e` of the standard-normal stream (seed, stream): the counter's upper half is `stream`,
 * so stream 0 is rad_philox_normal and each other value an independent stream of the same seed
 * (an audio window's noise is stream 1 + its index). */
RAD_PHILOX_HD float rad_philox_normal_s(uint64_t seed, uint64_t stream, uint64_t e) {
    const uint64_t g = e >> 2;
    uint32_t c[4] = { (uint32_t)g, (uint32_t)(g >> 32), (uint32_t)stream,
                      (uint32_t)(stream >> 32) };
    rad_philox4x32_10(c, (uint32_t)seed, (uint32_t)(seed >> 32));
    const int j = (int)(e & 3u);
    const uint32_t wa = c[(j >> 1) * 2], wb = c[(j >> 1) * 2 + 1];
    const float ua = ((float)(wa >> 8) + 0.5f) * (1.0f / 16777216.0f);
    const float ub = ((float)(wb >> 8) + 0.5f) * (1.0f / 16777216.0f);
    const float r = sqrtf(-2.0f * logf(ua));
    const float t = 6.28318530717958647692f * ub;
    return (j & 1) ? r * sinf(t) : r * cosf(t);
}

/* Element `e` of the uniform stream (seed, stream), in (0, 1): word e % 4 of the counter
 * (e / 4, stream) made uniform as the normal stream's words are. A sampler draws its pick from
 * it. */
RAD_PHILOX_HD float rad_philox_uniform_s(uint64_t seed, uint64_t stream, uint64_t e) {
    const uint64_t g = e >> 2;
    uint32_t c[4] = { (uint32_t)g, (uint32_t)(g >> 32), (uint32_t)stream,
                      (uint32_t)(stream >> 32) };
    rad_philox4x32_10(c, (uint32_t)seed, (uint32_t)(seed >> 32));
    return ((float)(c[e & 3u] >> 8) + 0.5f) * (1.0f / 16777216.0f);
}

/* Stochastic rounding of IEEE 754 binary32 to binary16 (returned as raw uint16_t bits) using a
 * uniform 16-bit unsigned integer `r16`. Exact binary16 values (including +/-0 and exact
 * subnormals) are preserved without perturbation; normal values add the low 13 bits of `r16` to
 * the magnitude bits before truncating (exact unbiased rounding); subnormal values scale by 2^24
 * and round up when the fractional part exceeds (r16 + 0.5) / 65536 (carrying cleanly into the
 * smallest normal 0x0400). Finite values below 65536 saturate at max finite f16 (0x7BFF) rather
 * than producing spurious infinity; infinities and NaNs are preserved. */
RAD_PHILOX_HD uint16_t rad_f32_to_f16_sr(float x, uint16_t r16) {
    uint32_t u;
    memcpy(&u, &x, sizeof(u));
    const uint16_t sign16 = (uint16_t)((u >> 16) & 0x8000u);
    const uint32_t abs_u  = u & 0x7FFFFFFFu;
    if (abs_u >= 0x7F800000u) {
        if (abs_u > 0x7F800000u) return (uint16_t)(sign16 | 0x7E00u);
        return (uint16_t)(sign16 | 0x7C00u);
    }
    if (abs_u >= 0x47800000u) {
        return (uint16_t)(sign16 | 0x7C00u);
    }
    if (abs_u >= 0x38800000u) {
        const uint32_t rounded = abs_u + ((uint32_t)r16 & 0x1FFFu);
        if (rounded >= 0x47800000u) return (uint16_t)(sign16 | 0x7BFFu);
        const uint32_t h_exp  = (rounded >> 23) - 112u;
        const uint32_t h_mant = (rounded >> 13) & 0x3FFu;
        return (uint16_t)(sign16 | (uint16_t)(h_exp << 10) | (uint16_t)h_mant);
    }
    float ax;
    memcpy(&ax, &abs_u, sizeof(ax));
    const float scaled = ax * 16777216.0f;
    uint32_t k = (uint32_t)scaled;
    const float frac = scaled - (float)k;
    const float thresh = ((float)r16 + 0.5f) * (1.0f / 65536.0f);
    if (frac > thresh) ++k;
    return (uint16_t)(sign16 | (uint16_t)k);
}

/* Mix per-step exogenous scalars (e.g. gate/beta raw inputs) and a step/token tag into a 32-bit
 * counter word for deterministic, batch-position-invariant stochastic rounding. Canonicalizes
 * -0.0f to +0.0f so zero has a single bit pattern across CPU and GPU backends. */
RAD_PHILOX_HD uint32_t rad_gdn_sr_mix(float a_val, float b_val, uint32_t tag) {
    const float ca = (a_val == 0.0f) ? 0.0f : a_val;
    const float cb = (b_val == 0.0f) ? 0.0f : b_val;
    uint32_t ua, ub;
    memcpy(&ua, &ca, sizeof(ua));
    memcpy(&ub, &cb, sizeof(ub));
    return ua ^ ((ub << 16) | (ub >> 16)) ^ (tag * 0x9E3779B9u);
}

/* Four-scalar variant for anchor-mode replay, mixing the last replayed factor's gate, beta, and
 * first key/value elements so the Philox counter still varies even if gate/beta saturate. */
RAD_PHILOX_HD uint32_t rad_gdn_sr_mix4(float g, float beta, float k0, float v0, uint32_t tag) {
    const float cg = (g    == 0.0f) ? 0.0f : g;
    const float cb = (beta == 0.0f) ? 0.0f : beta;
    const float ck = (k0   == 0.0f) ? 0.0f : k0;
    const float cv = (v0   == 0.0f) ? 0.0f : v0;
    uint32_t ug, ub, uk, uv;
    memcpy(&ug, &cg, sizeof(ug));
    memcpy(&ub, &cb, sizeof(ub));
    memcpy(&uk, &ck, sizeof(uk));
    memcpy(&uv, &cv, sizeof(uv));
    return ug ^ ((ub << 16) | (ub >> 16))
              ^ ((uk << 7)  | (uk >> 25))
              ^ ((uv << 23) | (uv >> 9))
              ^ (tag * 0x9E3779B9u);
}

/* Eight uniform 16-bit values for an 8-element aligned slice of a recurrent state matrix: one
 * Philox4x32-10 call yields 128 bits = 8 x uint16_t. Counter = (k_group, row, head, step_mix). */
RAD_PHILOX_HD void rad_philox_u16x8(uint64_t seed, uint32_t step_mix,
                                    uint32_t head, uint32_t row, uint32_t k_group,
                                    uint16_t out[8]) {
    uint32_t c[4] = { k_group, row, head, step_mix };
    rad_philox4x32_10(c, (uint32_t)seed, (uint32_t)(seed >> 32));
    out[0] = (uint16_t)(c[0] & 0xFFFFu);
    out[1] = (uint16_t)(c[0] >> 16);
    out[2] = (uint16_t)(c[1] & 0xFFFFu);
    out[3] = (uint16_t)(c[1] >> 16);
    out[4] = (uint16_t)(c[2] & 0xFFFFu);
    out[5] = (uint16_t)(c[2] >> 16);
    out[6] = (uint16_t)(c[3] & 0xFFFFu);
    out[7] = (uint16_t)(c[3] >> 16);
}

/* Scalar lookup agreeing bit-for-bit with rad_philox_u16x8 at element (row, k_col). */
RAD_PHILOX_HD uint16_t rad_philox_u16_at(uint64_t seed, uint32_t step_mix,
                                         uint32_t head, uint32_t row, uint32_t k_col) {
    uint32_t c[4] = { k_col >> 3, row, head, step_mix };
    rad_philox4x32_10(c, (uint32_t)seed, (uint32_t)(seed >> 32));
    const uint32_t lane = k_col & 7u;
    const uint32_t w = c[lane >> 1];
    return (uint16_t)((lane & 1u) ? (w >> 16) : (w & 0xFFFFu));
}

#endif /* RAD_PHILOX_H */
