/* v20_rowtopk.hip -- exact per-row top-R over bf16 matrices for Vega 20 (MI60, gfx906, wave64).
 *
 * Wave64 port of libr4d/r4d_rowtopk_bf16.hip:
 *   - Two-stage register-list top-R with zero LDS and zero barriers:
 *       Stage 1: 4 independent wave64s per block (256 threads), each wave64 scanning one chunk of
 *                bf16 columns via 128-bit vector loads (8 bf16/lane = 1024B/wave64) and emitting
 *                the chunk's exact top-R 64-bit keys.
 *       Stage 2: 1 wave64 per row reducing nch*R survivors into final descending (val, idx) and
 *                optional [M, R, 2] (int32 global_id, float val) pairs for vocab-parallel merge.
 *   - Exact for ALL distributions (PT >= R in both stages: PT in {8, 16, 32}), descending with
 *     lower-column tie-break (-0.0 orders as +0.0, original bf16 sign preserved on output).
 *   - Strictly 6-stage wave64 butterfly (32..1) via v20_xor_lane_u64, 0 VGPR spills.
 *
 * Exports:
 *   - v20_rad_rowtopk_scratch
 *   - v20_rad_rowtopk_bf16
 *   - v20_row_topk_merge
 */

#include "v20_common.h"
#include "v20_args.h"

namespace {

constexpr int kTopkMaxR   = 32;
constexpr int kTopkWPB    = 4;  /* 4 independent wave64s/block = 256 threads */
constexpr int kTopkUnroll = 2;  /* 2 x 1024B = 2048B in flight per wave64 */

/* 64-bit order-preserving key: high 32 = float order image (-0 normalized to +0), low 32 = ~idx.
 * Larger key <=> larger value, or equal value with smaller column index. Never 0 for real bf16. */
__device__ __forceinline__ unsigned long long tk_key_bf16(uint16_t bf, uint32_t idx) {
    uint32_t u = (uint32_t)bf << 16;
    if ((u << 1) == 0u) u = 0u;
    u = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
    return ((unsigned long long)u << 32) | (unsigned long long)(0xFFFFFFFFu - idx);
}

/* 64-bit order-preserving key for f32 (used by vocab-parallel top-R merge).
 * Normalizes -0.0f to +0.0f so ties break to the lower id. For any valid id >= 0 (<= INT32_MAX),
 * low 32 bits are >= 0x80000000u, so the key is strictly non-zero and never collides with empty 0. */
__device__ __forceinline__ unsigned long long tk_key_f32(float v, uint32_t id) {
    uint32_t u = __float_as_uint(v);
    if ((u << 1) == 0u) u = 0u;
    u = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
    return ((unsigned long long)u << 32) | (unsigned long long)(0xFFFFFFFFu - id);
}

__device__ __forceinline__ float tk_val_f32(unsigned long long k) {
    uint32_t u = (uint32_t)(k >> 32);
    u = (u & 0x80000000u) ? (u & 0x7FFFFFFFu) : ~u;
    return __uint_as_float(u);
}

__device__ __forceinline__ uint32_t tk_idx(unsigned long long k) {
    return 0xFFFFFFFFu - (uint32_t)(k & 0xFFFFFFFFull);
}

template <int N>
__device__ __forceinline__ unsigned long long tk_xor_max(unsigned long long m) {
    const unsigned long long p = v20_xor_lane_u64<N>(m);
    return (p > m) ? p : m;
}

template <int PT>
__device__ __forceinline__ void tk_insert(unsigned long long* t, unsigned long long k) {
    if (k > t[PT - 1]) {
        unsigned long long c = k;
#pragma unroll
        for (int q = 0; q < PT; ++q) {
            const unsigned long long hi = (t[q] > c) ? t[q] : c;
            c    = (t[q] > c) ? c : t[q];
            t[q] = hi;
        }
    }
}

/* One wave64 reduction round (6-stage butterfly 32..1): returns winning key, owner drops head. */
template <int PT>
__device__ __forceinline__ unsigned long long tk_round(unsigned long long* t) {
    unsigned long long m = t[0];
    m = tk_xor_max<32>(m);
    m = tk_xor_max<16>(m);
    m = tk_xor_max<8>(m);
    m = tk_xor_max<4>(m);
    m = tk_xor_max<2>(m);
    m = tk_xor_max<1>(m);
    if (m != 0ull && t[0] == m) {
#pragma unroll
        for (int q = 0; q < PT - 1; ++q) t[q] = t[q + 1];
        t[PT - 1] = 0ull;
    }
    return m;
}

template <bool ALIGNED16>
__device__ __forceinline__ v20_u32x4 load_bf16x8(const uint16_t* __restrict__ p) {
    if constexpr (ALIGNED16) {
        return *(const __attribute__((address_space(1))) v20_u32x4*)p;
    } else {
        v20_u32x4 r;
        r.x = ldg_u16(p + 0) | (ldg_u16(p + 1) << 16);
        r.y = ldg_u16(p + 2) | (ldg_u16(p + 3) << 16);
        r.z = ldg_u16(p + 4) | (ldg_u16(p + 5) << 16);
        r.w = ldg_u16(p + 6) | (ldg_u16(p + 7) << 16);
        return r;
    }
}

template <int PT, bool ALIGNED16>
__global__ __launch_bounds__(kWave * kTopkWPB) void v20_rowtopk_stage1_kernel(
    const uint16_t* __restrict__ Y, unsigned long long* __restrict__ P,
    int N, int RC, int NCH, int CH) {
    const int m    = (int)blockIdx.y;
    const int c    = (int)blockIdx.x * kTopkWPB + (int)(threadIdx.x >> 6);
    if (c >= NCH) return;
    const int lane = (int)(threadIdx.x & (kWave - 1));
    const int c0   = c * CH;
    int c1         = c0 + CH;
    if (c1 > N) c1 = N;

    unsigned long long t[PT];
#pragma unroll
    for (int q = 0; q < PT; ++q) t[q] = 0ull;

    const uint16_t* row = Y + (size_t)m * N;
    const int v0        = c0 >> 3;
    const int v1        = c1 >> 3;
    const int step      = kWave * kTopkUnroll;
    int v               = v0 + lane;

    for (; v + step - kWave < v1; v += step) {
        v20_u32x4 p[kTopkUnroll];
#pragma unroll
        for (int u = 0; u < kTopkUnroll; ++u)
            p[u] = load_bf16x8<ALIGNED16>(row + (size_t)(v + u * kWave) * 8);
#pragma unroll
        for (int u = 0; u < kTopkUnroll; ++u) {
            const uint32_t base = (uint32_t)((v + u * kWave) * 8);
            const uint32_t w[4] = { p[u].x, p[u].y, p[u].z, p[u].w };
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                tk_insert<PT>(t, tk_key_bf16((uint16_t)(w[e] & 0xFFFFu), base + 2u * e));
                tk_insert<PT>(t, tk_key_bf16((uint16_t)(w[e] >> 16),     base + 2u * e + 1u));
            }
        }
    }
    for (; v < v1; v += kWave) {
        const v20_u32x4 p   = load_bf16x8<ALIGNED16>(row + (size_t)v * 8);
        const uint32_t base = (uint32_t)(v * 8);
        const uint32_t w[4] = { p.x, p.y, p.z, p.w };
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            tk_insert<PT>(t, tk_key_bf16((uint16_t)(w[e] & 0xFFFFu), base + 2u * e));
            tk_insert<PT>(t, tk_key_bf16((uint16_t)(w[e] >> 16),     base + 2u * e + 1u));
        }
    }
    for (int i = (v1 << 3) + lane; i < c1; i += kWave)
        tk_insert<PT>(t, tk_key_bf16((uint16_t)ldg_u16(row + i), (uint32_t)i));

    unsigned long long* out = P + ((size_t)m * NCH + c) * RC;
    for (int r = 0; r < RC; ++r) {
        const unsigned long long w = tk_round<PT>(t);
        if (lane == 0) out[r] = w;
    }
}

template <int PT>
__global__ __launch_bounds__(kWave) void v20_rowtopk_stage2_kernel(
    const uint16_t* __restrict__ X, const unsigned long long* __restrict__ P,
    float* __restrict__ OV, int32_t* __restrict__ OI, float* __restrict__ OP,
    int N, int off, int R, int n) {
    const int m    = (int)blockIdx.x;
    const int lane = (int)threadIdx.x;

    unsigned long long t[PT];
#pragma unroll
    for (int q = 0; q < PT; ++q) t[q] = 0ull;

    const unsigned long long* p = P + (size_t)m * n;
    int i = lane;
    for (; i + (kTopkUnroll - 1) * kWave < n; i += kTopkUnroll * kWave) {
        unsigned long long k[kTopkUnroll];
#pragma unroll
        for (int u = 0; u < kTopkUnroll; ++u) k[u] = p[i + u * kWave];
#pragma unroll
        for (int u = 0; u < kTopkUnroll; ++u) tk_insert<PT>(t, k[u]);
    }
    for (; i < n; i += kWave) tk_insert<PT>(t, p[i]);

    const uint16_t* xrow = X + (size_t)m * N;
    for (int r = 0; r < R; ++r) {
        const unsigned long long w = tk_round<PT>(t);
        if (lane == 0) {
            const uint32_t col = w ? tk_idx(w) : 0u;
            const float val    = w ? bf16_to_f32((uint16_t)ldg_u16(xrow + col)) : -INFINITY;
            const int32_t gid  = w ? ((int32_t)col + off) : -1;
            OV[(size_t)m * R + r] = val;
            OI[(size_t)m * R + r] = gid;
            if (OP) {
                float* const q = OP + ((size_t)m * R + r) * 2;
                __builtin_memcpy(q, &gid, sizeof(int32_t));
                q[1] = val;
            }
        }
    }
}

/* Vocab-parallel top-R merge: 1 wave64 per row over n = world_size * R (id, val) pairs.
 * Matches v20_rowtopk_stage2_kernel's pairs layout ([m, i, 0] = bit-copied int32 id,
 * [m, i, 1] = float val; id < 0 marks an empty slot). PT >= R ensures exact selection
 * for any distribution with zero LDS and zero scratch. */
template <int PT>
__global__ __launch_bounds__(kWave) void v20_rowtopk_merge_kernel(
    const float* __restrict__ G, float* __restrict__ OV, int32_t* __restrict__ OI,
    int R, int n) {
    const int m    = (int)blockIdx.x;
    const int lane = (int)threadIdx.x;

    unsigned long long t[PT];
#pragma unroll
    for (int q = 0; q < PT; ++q) t[q] = 0ull;

    const float* const row = G + (size_t)m * (size_t)n * 2u;
    for (int i = lane; i < n; i += kWave) {
        const float* const pair = row + (size_t)i * 2u;
        const uint32_t id_bits  = ldg_u32((const uint32_t*)pair);
        int32_t id;
        __builtin_memcpy(&id, &id_bits, sizeof(int32_t));
        if (id < 0) continue;
        const float val = ldg_f32(pair + 1);
        tk_insert<PT>(t, tk_key_f32(val, (uint32_t)id));
    }

    for (int r = 0; r < R; ++r) {
        const unsigned long long w = tk_round<PT>(t);
        if (lane == 0) {
            OV[(size_t)m * (size_t)R + (size_t)r] = w ? tk_val_f32(w) : -INFINITY;
            OI[(size_t)m * (size_t)R + (size_t)r] = w ? (int32_t)tk_idx(w) : -1;
        }
    }
}

int topk_chunk_width(int N, int NCH) {
    const int ch = ((N + NCH - 1) / NCH + 7) & ~7;
    return (ch < 8) ? 8 : ch;
}

int topk_parse(const RadArgs* a, const RadTensor** x, const RadTensor** idx,
               const RadTensor** val, long long* M, long long* N, long long* R,
               int* nch, int* ch) {
    if (!a) return V20_NO(RAD_E_INVAL);
    const char* dt = v20_gets(a, "dtype");
    if (dt && std::strcmp(dt, "bf16") != 0) return V20_NO(RAD_E_DTYPE);

    *x   = v20_opt(a, 0);
    *idx = v20_opt(a, 1);
    *val = v20_opt(a, 2);

    if (*x) {
        if (!v20_is_bf16(*x)) return V20_NO(RAD_E_DTYPE);
        if ((*x)->rank != 2 || !v20_contig(*x)) return V20_NO(RAD_E_STRIDE);
        *M = (*x)->shape[0];
        *N = (*x)->shape[1];
    } else {
        *M = v20_geti_or(a, "M", 0);
        *N = v20_geti_or(a, "N", 0);
    }
    *R = v20_geti_or(a, "R", 0);
    if (*M < 1 || *N < 8 || (*N % 8) != 0 || *R < 1 || *R > kTopkMaxR)
        return V20_NO(RAD_E_SHAPE);
    if (*M > 0x7fffffffLL || *N > 0x7fffffffLL) return V20_NO(RAD_E_SHAPE);

    int req_nch = (int)((*N + 2047) / 2048);
    if (req_nch < 1) req_nch = 1;
    *ch  = topk_chunk_width((int)*N, req_nch);
    *nch = ((int)*N + *ch - 1) / *ch;
    return RAD_OK;
}

}  /* namespace */

/* ================================================================== exported entry points */

extern "C" int64_t v20_rad_rowtopk_scratch(const RadArgs* a) {
    const RadTensor *x = nullptr, *idx = nullptr, *val = nullptr;
    long long M = 0, N = 0, R = 0;
    int nch = 0, ch = 0;
    const int rc = topk_parse(a, &x, &idx, &val, &M, &N, &R, &nch, &ch);
    if (rc != RAD_OK) return rc;
    return (int64_t)M * (int64_t)nch * (int64_t)R * (int64_t)sizeof(unsigned long long);
}

extern "C" int v20_rad_rowtopk_bf16(const RadArgs* a, RadStream stream) {
    const RadTensor *x = nullptr, *idx = nullptr, *val = nullptr;
    long long M = 0, N = 0, R = 0;
    int nch = 0, ch = 0;
    const int rc = topk_parse(a, &x, &idx, &val, &M, &N, &R, &nch, &ch);
    if (rc != RAD_OK) return rc;
    if (!x || !idx || !val) return V20_NO(RAD_E_INVAL);
    if (!v20_is_i32(idx) || !v20_is_f32(val)) return V20_NO(RAD_E_DTYPE);
    if (!v20_contig(idx) || !v20_contig(val)) return V20_NO(RAD_E_STRIDE);
    if (v20_numel(idx) < M * R || v20_numel(val) < M * R) return V20_NO(RAD_E_SHAPE);

    const int64_t need = (int64_t)M * (int64_t)nch * (int64_t)R * (int64_t)sizeof(unsigned long long);
    if (!a->scratch || a->scratch_bytes < need) return V20_NO(RAD_E_SCRATCH);

    const RadTensor* pairs = v20_opt(a, 3);
    const long long off    = v20_geti_or(a, "vocab_off", 0);
    if (off < 0 || off > 0x7fffffffLL) return V20_NO(RAD_E_SHAPE);
    if (pairs) {
        if (!v20_is_f32(pairs)) return V20_NO(RAD_E_DTYPE);
        if (!v20_contig(pairs)) return V20_NO(RAD_E_STRIDE);
        if (v20_numel(pairs) < M * R * 2) return V20_NO(RAD_E_SHAPE);
    }

    const uint16_t* Xp        = (const uint16_t*)v20_p(x);
    unsigned long long* Pp    = (unsigned long long*)a->scratch;
    float* OVp                = (float*)v20_wp(val);
    int32_t* OIp              = (int32_t*)v20_wp(idx);
    float* OPp                = pairs ? (float*)v20_wp(pairs) : nullptr;
    const bool aligned16      = v20_aligned(Xp, 16);
    const hipStream_t st      = (hipStream_t)stream;

    const dim3 g1((unsigned)((nch + kTopkWPB - 1) / kTopkWPB), (unsigned)M);
    const dim3 b1(kWave * kTopkWPB);
    const dim3 g2((unsigned)M);
    const dim3 b2(kWave);

#define V20_TK_LAUNCH(PTV)                                                                        \
    do {                                                                                          \
        if (aligned16) {                                                                          \
            v20_rowtopk_stage1_kernel<PTV, true><<<g1, b1, 0, st>>>(                              \
                Xp, Pp, (int)N, (int)R, nch, ch);                                                 \
        } else {                                                                                  \
            v20_rowtopk_stage1_kernel<PTV, false><<<g1, b1, 0, st>>>(                             \
                Xp, Pp, (int)N, (int)R, nch, ch);                                                 \
        }                                                                                         \
        v20_rowtopk_stage2_kernel<PTV><<<g2, b2, 0, st>>>(                                        \
            Xp, Pp, OVp, OIp, OPp, (int)N, (int)off, (int)R, nch * (int)R);                       \
    } while (0)

    if (R <= 8)       V20_TK_LAUNCH(8);
    else if (R <= 16) V20_TK_LAUNCH(16);
    else              V20_TK_LAUNCH(32);
#undef V20_TK_LAUNCH

    return hipGetLastError() == hipSuccess ? RAD_OK : V20_NO(RAD_E_DEVICE);
}

extern "C" int v20_row_topk_merge(const RadArgs* a, RadStream stream) {
    if (!a) return V20_NO(RAD_E_INVAL);
    const char* dt = v20_gets(a, "dtype");
    if (dt && std::strcmp(dt, "bf16") != 0 && std::strcmp(dt, "f32") != 0)
        return V20_NO(RAD_E_DTYPE);

    const RadTensor* g   = v20_opt(a, 0);
    const RadTensor* idx = v20_opt(a, 1);
    const RadTensor* val = v20_opt(a, 2);
    if (!g || !idx || !val) return V20_NO(RAD_E_INVAL);
    if (!v20_is_f32(g) || !v20_is_i32(idx) || !v20_is_f32(val)) return V20_NO(RAD_E_DTYPE);
    if (!v20_contig(g) || !v20_contig(idx) || !v20_contig(val)) return V20_NO(RAD_E_STRIDE);

    const long long R = v20_geti_or(a, "R", 0);
    const long long W = v20_geti_or(a, "world_size", 0);
    if (R < 1 || R > kTopkMaxR || W < 1) return V20_NO(RAD_E_SHAPE);
    if (W > 0x7fffffffLL / R) return V20_NO(RAD_E_SHAPE);

    /* `M` parameter is a band ceiling; derive the actual row count from `gathered`. */
    const long long M = (g->rank >= 2)
        ? g->shape[0]
        : (g->rank == 1 ? (v20_numel(g) / (W * R * 2)) : v20_geti_or(a, "M", 0));
    if (M < 1 || M > 0x7fffffffLL) return V20_NO(RAD_E_SHAPE);
    if (v20_numel(g) < M * W * R * 2) return V20_NO(RAD_E_SHAPE);
    if (v20_numel(idx) < M * R || v20_numel(val) < M * R) return V20_NO(RAD_E_SHAPE);

    const float* Gp      = (const float*)v20_p(g);
    float* OVp           = (float*)v20_wp(val);
    int32_t* OIp         = (int32_t*)v20_wp(idx);
    const hipStream_t st = (hipStream_t)stream;
    const dim3 grid((unsigned)M);
    const dim3 block(kWave);
    const int n = (int)(W * R);

    if (R <= 8) {
        v20_rowtopk_merge_kernel<8><<<grid, block, 0, st>>>(Gp, OVp, OIp, (int)R, n);
    } else if (R <= 16) {
        v20_rowtopk_merge_kernel<16><<<grid, block, 0, st>>>(Gp, OVp, OIp, (int)R, n);
    } else {
        v20_rowtopk_merge_kernel<32><<<grid, block, 0, st>>>(Gp, OVp, OIp, (int)R, n);
    }

    return hipGetLastError() == hipSuccess ? RAD_OK : V20_NO(RAD_E_DEVICE);
}
