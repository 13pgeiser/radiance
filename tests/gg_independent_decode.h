/* gg_independent_decode.h -- a second, independent decoder for the seven GGUF block types the
 * r4d_moe_ggml family reads.
 *
 * This is deliberately not lq::ggml::dequant_of / dq_<type>: it re-reads each block's bits and
 * applies the GGML format's arithmetic directly in double. The lattice tables (iq2_xxs, iq3_xxs,
 * iq1_s and iq4_nl's code values) are the format's data; everything else is written here. It is
 * the oracle half of gg_blocks_test and --ggmoecheck, so a decode bug has to agree with itself in
 * two separate implementations before it can pass.
 */
#ifndef GG_INDEPENDENT_DECODE_H
#define GG_INDEPENDENT_DECODE_H

#include "lq_ggml_port.h"

#include <cstdint>
#include <cstring>

namespace ggind {

/* IEEE f16 -> double, written out rather than calling libquant's f16_to_f32. */
inline double ind_f16(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1Fu, m = h & 0x3FFu;
    uint32_t bits;
    if (e == 0x1F) {
        bits = sign | 0x7F800000u | (m << 13);
    } else if (e != 0) {
        bits = sign | ((e + 112u) << 23) | (m << 13);
    } else if (m == 0) {
        bits = sign;
    } else {
        e = 113;
        while (!(m & 0x400u)) { m <<= 1; --e; }
        bits = sign | (e << 23) | ((m & 0x3FFu) << 13);
    }
    float f;
    std::memcpy(&f, &bits, 4);
    return (double)f;
}

inline void ind_scale_min_k4(int j, const uint8_t* q, uint8_t* d, uint8_t* m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (uint8_t)((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
        *m = (uint8_t)((q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4));
    }
}

/* Decode `k` values from `blocks` into `y` (double). `type` is a lq::ggml::GGML_TYPE_* value. */
inline void decode(uint32_t type, const void* blocks, double* y, int64_t k) {
    namespace q = lq::ggml;
    switch (type) {
    case q::GGML_TYPE_Q8_0: {
        const q::block_q8_0* x = (const q::block_q8_0*)blocks;
        for (int64_t i = 0; i < k / q::QK8_0; ++i) {
            const double d = ind_f16(x[i].d);
            for (int j = 0; j < q::QK8_0; ++j) y[i * q::QK8_0 + j] = d * (double)x[i].qs[j];
        }
        break;
    }
    case q::GGML_TYPE_Q5_K: {
        const q::block_q5_K* x = (const q::block_q5_K*)blocks;
        for (int64_t i = 0; i < k / q::QK_K; ++i) {
            const uint8_t* ql = x[i].qs;
            const uint8_t* qh = x[i].qh;
            const double d = ind_f16(x[i].d);
            const double mn = ind_f16(x[i].dmin);
            const int64_t base = i * q::QK_K;
            int is = 0;
            uint8_t sc, m;
            uint8_t u1 = 1, u2 = 2;
            for (int j = 0; j + 64 <= q::QK_K; j += 64) {
                ind_scale_min_k4(is + 0, x[i].scales, &sc, &m);
                const double d1 = d * sc;
                const double m1 = mn * m;
                ind_scale_min_k4(is + 1, x[i].scales, &sc, &m);
                const double d2 = d * sc;
                const double m2 = mn * m;
                for (int l = 0; l < 32; ++l)
                    y[base + j + l] = d1 * (double)((ql[l] & 0xF) + ((qh[l] & u1) ? 16 : 0)) - m1;
                for (int l = 0; l < 32; ++l)
                    y[base + j + 32 + l] = d2 * (double)((ql[l] >> 4) + ((qh[l] & u2) ? 16 : 0)) - m2;
                ql += 32;
                is += 2;
                u1 <<= 2;
                u2 <<= 2;
            }
        }
        break;
    }
    case q::GGML_TYPE_Q6_K: {
        const q::block_q6_K* x = (const q::block_q6_K*)blocks;
        for (int64_t i = 0; i < k / q::QK_K; ++i) {
            const double d = ind_f16(x[i].d);
            const uint8_t* ql = x[i].ql;
            const uint8_t* qh = x[i].qh;
            const int8_t* sc = x[i].scales;
            const int64_t base = i * q::QK_K;
            for (int n = 0; n < q::QK_K; n += 128) {
                for (int l = 0; l < 32; ++l) {
                    const int is = l / 16;
                    const int v1 = ((int)(ql[l + 0] & 0xF) | (((int)(qh[l] >> 0) & 3) << 4)) - 32;
                    const int v2 = ((int)(ql[l + 32] & 0xF) | (((int)(qh[l] >> 2) & 3) << 4)) - 32;
                    const int v3 = ((int)(ql[l + 0] >> 4) | (((int)(qh[l] >> 4) & 3) << 4)) - 32;
                    const int v4 = ((int)(ql[l + 32] >> 4) | (((int)(qh[l] >> 6) & 3) << 4)) - 32;
                    y[base + n + l + 0] = d * sc[is + 0] * (double)v1;
                    y[base + n + l + 32] = d * sc[is + 2] * (double)v2;
                    y[base + n + l + 64] = d * sc[is + 4] * (double)v3;
                    y[base + n + l + 96] = d * sc[is + 6] * (double)v4;
                }
                ql += 64;
                qh += 32;
                sc += 8;
            }
        }
        break;
    }
    case q::GGML_TYPE_IQ4_NL: {
        const q::block_iq4_nl* x = (const q::block_iq4_nl*)blocks;
        for (int64_t i = 0; i < k / q::QK4_NL; ++i) {
            const double d = ind_f16(x[i].d);
            for (int j = 0; j < q::QK4_NL / 2; ++j) {
                y[i * q::QK4_NL + j] = d * (double)q::kvalues_iq4nl[x[i].qs[j] & 0xF];
                y[i * q::QK4_NL + j + q::QK4_NL / 2] = d * (double)q::kvalues_iq4nl[x[i].qs[j] >> 4];
            }
        }
        break;
    }
    case q::GGML_TYPE_IQ2_XXS: {
        const q::block_iq2_xxs* x = (const q::block_iq2_xxs*)blocks;
        for (int64_t i = 0; i < k / q::QK_K; ++i) {
            const double d = ind_f16(x[i].d);
            const int64_t base = i * q::QK_K;
            uint32_t aux32[2];
            const uint8_t* aux8 = (const uint8_t*)aux32;
            for (int ib = 0; ib < q::QK_K / 32; ++ib) {
                std::memcpy(aux32, x[i].qs + 4 * ib, 2 * sizeof(uint32_t));
                const double db = d * (0.5 + (aux32[1] >> 28)) * 0.25;
                for (int l = 0; l < 4; ++l) {
                    const uint8_t* grid = (const uint8_t*)(q::iq2xxs_grid + aux8[l]);
                    const uint8_t signs = q::ksigns_iq2xs[(aux32[1] >> 7 * l) & 127];
                    for (int j = 0; j < 8; ++j)
                        y[base + ib * 32 + l * 8 + j] =
                            db * (double)grid[j] * ((signs & q::kmask_iq2xs[j]) ? -1.0 : 1.0);
                }
            }
        }
        break;
    }
    case q::GGML_TYPE_IQ3_XXS: {
        const q::block_iq3_xxs* x = (const q::block_iq3_xxs*)blocks;
        for (int64_t i = 0; i < k / q::QK_K; ++i) {
            const double d = ind_f16(x[i].d);
            const int64_t base = i * q::QK_K;
            const uint8_t* qs = x[i].qs;
            const uint8_t* scales_and_signs = qs + q::QK_K / 4;
            for (int ib = 0; ib < q::QK_K / 32; ++ib) {
                uint32_t aux32;
                std::memcpy(&aux32, scales_and_signs + 4 * ib, sizeof aux32);
                const double db = d * (0.5 + (aux32 >> 28)) * 0.5;
                for (int l = 0; l < 4; ++l) {
                    const uint8_t signs = q::ksigns_iq2xs[(aux32 >> 7 * l) & 127];
                    const uint8_t* grid1 = (const uint8_t*)(q::iq3xxs_grid + qs[2 * l + 0]);
                    const uint8_t* grid2 = (const uint8_t*)(q::iq3xxs_grid + qs[2 * l + 1]);
                    for (int j = 0; j < 4; ++j) {
                        y[base + ib * 32 + l * 8 + j] =
                            db * (double)grid1[j] * ((signs & q::kmask_iq2xs[j]) ? -1.0 : 1.0);
                        y[base + ib * 32 + l * 8 + 4 + j] =
                            db * (double)grid2[j] * ((signs & q::kmask_iq2xs[j + 4]) ? -1.0 : 1.0);
                    }
                }
                qs += 8;
            }
        }
        break;
    }
    case q::GGML_TYPE_IQ1_S: {
        const q::block_iq1_s* x = (const q::block_iq1_s*)blocks;
        for (int64_t i = 0; i < k / q::QK_K; ++i) {
            const double d = ind_f16(x[i].d);
            const int64_t base = i * q::QK_K;
            const uint8_t* qs = x[i].qs;
            const uint16_t* qh = x[i].qh;
            for (int ib = 0; ib < q::QK_K / 32; ++ib) {
                const double dl = d * (double)(2 * ((qh[ib] >> 12) & 7) + 1);
                const double delta = (qh[ib] & 0x8000) ? -q::IQ1S_DELTA : q::IQ1S_DELTA;
                for (int l = 0; l < 4; ++l) {
                    const int8_t* grid = (const int8_t*)(q::iq1s_grid + (qs[l] | (((qh[ib] >> 3 * l) & 7) << 8)));
                    for (int j = 0; j < 8; ++j)
                        y[base + ib * 32 + l * 8 + j] = dl * ((double)grid[j] + delta);
                }
                qs += 4;
            }
        }
        break;
    }
    default:
        break;
    }
}

}  // namespace ggind

#endif
