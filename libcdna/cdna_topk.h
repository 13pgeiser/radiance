/* cdna_topk.h -- block-wide radix select of a row's k largest values (k <= 1024), shared by
 * sample_topk, sample_logprobs and row_topk.
 *
 * One 1024-thread block a row. The k largest in the reference's order (value descending, ties by
 * the lower index first; libref's topk_next) are found in about six passes over the row instead
 * of one full pass a candidate:
 *   1. Values map to order-preserving u32 keys (-0 folded into +0, as the float compare has it).
 *   2. Four 8-bit histogram passes narrow the key prefix to the exact k-th largest key T, and
 *      leave `rem`, how many keys equal to T the top k takes.
 *   3. Keys above T are gathered in any order; ties at T are taken lowest index first (a chunked
 *      pass with a block scan, skipped in the common case where every tie is taken).
 *   4. A bitonic sort of the <= 1024 candidates on (key, ~index) gives the reference's order.
 *
 * The caller supplies `for_each(f)`, which calls f(index, value) for every element of the row
 * (each thread a disjoint subset), and `load(index)` for the rare tie pass. */
#ifndef CDNA_TOPK_H
#define CDNA_TOPK_H

#include <hip/hip_runtime.h>
#include <stdint.h>

#include "cdna_common.h"

namespace cdna_topk {

enum : int { kBlock = 1024, kWaves = kBlock / kWave, kMaxK = 1024, kCap = 2048, kFastK = 256 };

struct Smem {
    union {
        uint32_t whist[kWaves][256];   /* a histogram a wave: logits crowd a few buckets, and one
                                          shared copy serialises 1024 threads on the same atomics */
        uint64_t buf[kCap];            /* the fast path's candidates above the bound */
    };
    uint32_t hist[256];
    uint32_t wave[kWaves];         /* tie pass: per-wave tie counts */
    uint64_t cand[kMaxK];          /* (key << 32) | ~index, sorted descending on return */
    uint32_t sel[3];               /* bucket, count above it, its count */
    uint32_t cnt;
    uint32_t cnt_gt;
};

__device__ __forceinline__ uint32_t key(float v)
{
    uint32_t f = __float_as_uint(v);
    if (f == 0x80000000u) f = 0u;                       /* -0 ties +0, as v == pv does */
    return (f & 0x80000000u) ? ~f : (f | 0x80000000u);
}

__device__ __forceinline__ float val(uint32_t k)
{
    return __uint_as_float((k & 0x80000000u) ? (k & 0x7fffffffu) : ~k);
}

__device__ __forceinline__ float cand_val(uint64_t e) { return val((uint32_t)(e >> 32)); }
__device__ __forceinline__ int32_t cand_idx(uint64_t e) { return (int32_t)(~(uint32_t)(e & 0xffffffffull)); }

/* Calls f(index, value) for every element of an f32 row: 16-byte loads, four in flight a thread,
 * when the row allows it (each pass is otherwise one dependent scalar load at a time). */
template <typename F>
__device__ __forceinline__ void for_each_f32(const float* __restrict__ row, int n, bool vec, F&& f)
{
    const int tid = (int)threadIdx.x;
    if (vec) {
        const float4* r4 = (const float4*)row;
        const int n4 = n >> 2;
        int i = tid;
        for (; i + 3 * kBlock < n4; i += 4 * kBlock) {
            float4 v[4];
#pragma unroll
            for (int u = 0; u < 4; ++u) v[u] = r4[i + u * kBlock];
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int c = (i + u * kBlock) << 2;
                f(c, v[u].x); f(c + 1, v[u].y); f(c + 2, v[u].z); f(c + 3, v[u].w);
            }
        }
        for (; i < n4; i += kBlock) {
            const float4 v = r4[i];
            const int c = i << 2;
            f(c, v.x); f(c + 1, v.y); f(c + 2, v.z); f(c + 3, v.w);
        }
    } else {
        for (int c = tid; c < n; c += kBlock) f(c, row[c]);
    }
}

/* Bitonic sort, descending, of a[0..P) (P a power of two), by the whole block; ends on a barrier. */
__device__ __forceinline__ void bitonic_desc(uint64_t* a, int P)
{
    const int tid = (int)threadIdx.x;
    for (int size = 2; size <= P; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            for (int i = tid; i < P; i += kBlock) {
                const int j = i ^ stride;
                if (j > i) {
                    const uint64_t x = a[i], y = a[j];
                    const bool desc = ((i & size) == 0);
                    if (desc ? (x < y) : (x > y)) { a[i] = y; a[j] = x; }
                }
            }
            __syncthreads();
        }
    }
}

/* Writes the `rem` lowest-index elements whose key is T to dst[base .. base + rem), as
 * (T << 32) | ~index. Each wave owns a contiguous segment and walks it 64 elements at a time,
 * coalesced; a ballot ranks the ties within a chunk, a scan of the per-wave counts orders the
 * segments. Two passes, no atomics. Every thread must call it. */
template <typename Load>
__device__ __forceinline__ void gather_ties(Smem& S, uint64_t* dst, uint32_t base, uint32_t T,
                                            uint32_t rem, int n, Load&& load)
{
    const int tid  = (int)threadIdx.x;
    const int lane = tid & (kWave - 1);
    const int wid  = tid / kWave;
    const int seg  = ((n + kWaves - 1) / kWaves + kWave - 1) & ~(kWave - 1);
    const int lo   = wid * seg;
    const int hi   = (lo + seg < n) ? (lo + seg) : n;
    uint32_t ct = 0u;
    for (int c0 = lo; c0 < hi; c0 += kWave) {
        const int c = c0 + lane;
        const bool t = (c < hi) && key(load(c)) == T;
        ct += (uint32_t)__popcll(__ballot(t));
    }
    if (lane == 0) S.wave[wid] = ct;
    __syncthreads();
    uint32_t off = 0u;
    for (int w = 0; w < wid; ++w) off += S.wave[w];
    const uint64_t lt = (lane == 0) ? 0ull : (~0ull >> (kWave - lane));
    for (int c0 = lo; c0 < hi && off < rem; c0 += kWave) {
        const int c = c0 + lane;
        const bool t = (c < hi) && key(load(c)) == T;
        const uint64_t b = __ballot(t);
        const uint32_t r = off + (uint32_t)__popcll(b & lt);
        if (t && r < rem) dst[base + r] = ((uint64_t)T << 32) | (uint64_t)(~(uint32_t)c);
        off += (uint32_t)__popcll(b);
    }
    __syncthreads();
}

/* Leaves the k largest (1 <= k <= min(n, kMaxK)) in S.cand[0..k), descending. Every thread of the
 * block must call it; it ends on a barrier.
 *
 * Fast path: the k-th largest of the 1024 per-thread maxima bounds the k-th largest element from
 * below (k distinct elements reach it), so only elements at or above it can be in the top k. For
 * small k they are barely more than k: one pass gathers them into LDS and a sort orders them --
 * two passes over the row with almost no atomics, where the radix passes contend on a few
 * histogram buckets. More than kCap above the bound (large k, or many equal values) falls back to
 * the radix select. */
template <typename ForEach, typename Load>
__device__ void select(Smem& S, int k, int n, ForEach&& for_each, Load&& load)
{
    const int tid = (int)threadIdx.x;

    /* At large k the bound is low and kCap overflows: straight to the radix select. */
    if (k <= kFastK) {
        uint32_t tmax = 0u;                              /* 0 is below every real key */
        for_each([&](int, float v) { const uint32_t kk = key(v); tmax = kk > tmax ? kk : tmax; });
        S.cand[tid] = ((uint64_t)tmax << 32) | (uint64_t)(uint32_t)tid;
        if (tid == 0) S.cnt = 0u;
        __syncthreads();
        bitonic_desc(S.cand, kBlock);
        const uint32_t L = (uint32_t)(S.cand[k - 1] >> 32);
        /* Everything at or above the bound, one wave-aggregated atomic a 64-element step that
         * has any (a masked row's -inf ties would otherwise all meet on one counter). */
        const int lane = tid & (kWave - 1);
        const uint64_t lt = (lane == 0) ? 0ull : (~0ull >> (kWave - lane));
        if (tid == 0) S.cnt_gt = 0u;
        __syncthreads();
        for_each([&](int c, float v) {
            const uint32_t kk = key(v);
            const bool ge = kk >= L;
            const uint64_t bm = __ballot(ge);
            if (bm) {
                const int leader = __ffsll((unsigned long long)bm) - 1;
                uint32_t base = 0u;
                if (lane == leader) base = atomicAdd(&S.cnt, (uint32_t)__popcll(bm));
                base = __shfl(base, leader, kWave);
                if (ge) {
                    const uint32_t slot = base + (uint32_t)__popcll(bm & lt);
                    if (slot < (uint32_t)kCap) S.buf[slot] = ((uint64_t)kk << 32) | (uint64_t)(~(uint32_t)c);
                    if (kk > L) atomicAdd(&S.cnt_gt, 1u);
                }
            }
        });
        __syncthreads();
        int cnt = (int)S.cnt;
        const int n_gt = (int)S.cnt_gt;
        bool ok = cnt <= kCap;
        if (!ok && n_gt <= kCap) {
            /* Too many ties at L to hold: the elements above it, then the lowest-index ties. */
            __syncthreads();
            if (tid == 0) S.cnt = 0u;
            __syncthreads();
            for_each([&](int c, float v) {
                const uint32_t kk = key(v);
                if (kk > L) S.buf[atomicAdd(&S.cnt, 1u)] = ((uint64_t)kk << 32) | (uint64_t)(~(uint32_t)c);
            });
            __syncthreads();
            cnt = n_gt;
            if (n_gt < k) {
                gather_ties(S, S.buf, (uint32_t)n_gt, L, (uint32_t)(k - n_gt), n, load);
                cnt = k;
            }
            ok = true;
        }
        if (ok) {
            int P = 1;
            while (P < cnt) P <<= 1;
            for (int i = cnt + tid; i < P; i += kBlock) S.buf[i] = 0ull;
            __syncthreads();
            bitonic_desc(S.buf, P);
            for (int i = tid; i < k; i += kBlock) S.cand[i] = S.buf[i];
            __syncthreads();
            return;
        }
        __syncthreads();
    }

    /* 2. Radix select of the k-th largest key, most significant digit first. */
    uint32_t prefix = 0u, mask = 0u, rem = (uint32_t)k, tie_total = 0u;
    for (int shift = 24; shift >= 0; shift -= 8) {
        uint32_t* wh = S.whist[tid / kWave];
        for (int i = tid; i < kWaves * 256; i += kBlock) (&S.whist[0][0])[i] = 0u;
        __syncthreads();
        for_each([&](int, float v) {
            const uint32_t kk = key(v);
            if ((kk & mask) == prefix) atomicAdd(&wh[(kk >> shift) & 0xffu], 1u);
        });
        __syncthreads();
        for (int i = tid; i < 256; i += kBlock) {
            uint32_t t = 0u;
#pragma unroll
            for (int w = 0; w < kWaves; ++w) t += S.whist[w][i];
            S.hist[i] = t;
        }
        __syncthreads();
        if (tid < kWave) {
            /* Lane l holds buckets 255-4l .. 252-4l, so lanes run from the top bucket down. */
            uint32_t h[4], loc = 0u;
#pragma unroll
            for (int j = 0; j < 4; ++j) { h[j] = S.hist[255 - 4 * tid - j]; loc += h[j]; }
            uint32_t inc = loc;
#pragma unroll
            for (int o = 1; o < kWave; o <<= 1) {
                const uint32_t t = __shfl_up(inc, o, kWave);
                if (tid >= o) inc += t;
            }
            const uint32_t before = inc - loc;          /* keys in the buckets above this lane's */
            if (before < rem && rem <= inc) {
                uint32_t above = before;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if (above + h[j] >= rem) {
                        S.sel[0] = (uint32_t)(255 - 4 * tid - j);
                        S.sel[1] = above;
                        S.sel[2] = h[j];
                        break;
                    }
                    above += h[j];
                }
            }
        }
        __syncthreads();
        prefix |= S.sel[0] << shift;
        mask   |= 0xffu << shift;
        rem    -= S.sel[1];
        tie_total = S.sel[2];
        __syncthreads();
    }
    const uint32_t T = prefix;
    const uint32_t n_gt = (uint32_t)k - rem;

    /* 3. Gather. Every tie taken (the usual case) -> one unordered pass over key >= T. */
    if (tid == 0) S.cnt = 0u;
    __syncthreads();
    const bool all_ties = (rem == tie_total);
    for_each([&](int c, float v) {
        const uint32_t kk = key(v);
        if (kk > T || (all_ties && kk == T)) {
            const uint32_t slot = atomicAdd(&S.cnt, 1u);
            S.cand[slot] = ((uint64_t)kk << 32) | (uint64_t)(~(uint32_t)c);
        }
    });
    if (!all_ties) gather_ties(S, S.cand, n_gt, T, rem, n, load);
    __syncthreads();

    /* 4. Bitonic sort, descending, of k candidates padded to a power of two with zeros
     * (key 0 is below every real key, which maps to at least 0x007fffff). */
    int P = 1;
    while (P < k) P <<= 1;
    for (int i = k + tid; i < P; i += kBlock) S.cand[i] = 0ull;
    __syncthreads();
    for (int size = 2; size <= P; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            for (int i = tid; i < P; i += kBlock) {
                const int j = i ^ stride;
                if (j > i) {
                    const uint64_t a = S.cand[i], b = S.cand[j];
                    const bool desc = ((i & size) == 0);
                    if (desc ? (a < b) : (a > b)) { S.cand[i] = b; S.cand[j] = a; }
                }
            }
            __syncthreads();
        }
    }
}

}  // namespace cdna_topk

#endif /* CDNA_TOPK_H */
