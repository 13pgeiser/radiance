/* r3dh_router_group_scatter.hip -- router_sigmoid_group_topk_scatter: the grouped sigmoid
 * router's selection, this rank's counting sort over the selected slots, and an ungated shared
 * arm's gate fill, in one launch at M = 1.
 *
 *   logits [1][n_expert] f32, bias [n_expert] f32
 *     -> ids [1][top_k] i32, weights [1][top_k] f32, sorted_tok [top_k] i32,
 *        expert_offset [n_local + 1] i32, expert_count [n_local] i32, gate? [1] bf16
 *
 * The selection arithmetic is r3d_router_group_topk.hip's verbatim (only the wave exchanges are
 * r3dh_xor_lane*), and the sort is r3dh_moe_sort.h's, so every output equals that pair's byte for
 * byte. One block of 256 threads, grid 1: the selection runs in wave 0 only, and the phase
 * barriers are block-wide `blk_bar()` because a wave reduction in a loop body miscompiles for
 * waves 1+ of a block on gfx11 (r3d_router_group_topk.hip's note); those waves only take part in
 * the sort, which is r3dh_moesort::scatter_small_place<8>.
 *
 * No r3d_common.h in this translation unit: it and r3dh_common.h both define swap16(float) with
 * different bodies (r3d_common.h:131, r3dh_common.h:158).
 */
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>

#include "r3dh.h"
#include "r3dh_args.h"
#include "r3dh_common.h"
#include "r3dh_launch.h"
#include "r3dh_moe_sort.h"

using r3dh_moesort::Protect;
using r3dh_moesort::ScatterLds;
using r3dh_moesort::kMaxExpert;
using r3dh_moesort::kScatterSmall;

constexpr uint32_t kScatWaves = 8;   /* 256 threads, the sort's one workgroup */

namespace {

static __device__ __forceinline__ void blk_bar() {
    __syncthreads();
    asm volatile("" ::: "memory");
}

/* (order-preserving rank, ~expert) as one 64-bit key: the rank's monotone bits (-0 folded to +0)
 * above the complemented expert, so a tie goes to the lower expert. A NaN rank keys 0, which no
 * round selects. r3d_router_group_topk.hip's r3d_router_rank_key, unchanged. */
__device__ __forceinline__ unsigned long long rg_rank_key(float rank, uint32_t e) {
    uint32_t u = __float_as_uint(rank);
    if (u == 0x80000000u) u = 0;
    const uint32_t k = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
    return rank == rank ? ((unsigned long long)k << 32) | (uint32_t)~e : 0ull;
}

/* The wave's largest key: the xor butterfly over 16, 8, 4, 2, 1, the halves exchanged as a 64-bit
 * shuffle does. Keys are unique (the low half is the expert), so the winner is unique and the
 * butterfly's order cannot matter. */
__device__ __forceinline__ unsigned long long rg_wave_max(unsigned long long b) {
    unsigned long long o;
    o = r3dh_xor_lane_u64<16>(b);
    b = b > o ? b : o;
    o = r3dh_xor_lane_u64<8>(b);
    b = b > o ? b : o;
    o = r3dh_xor_lane_u64<4>(b);
    b = b > o ? b : o;
    o = r3dh_xor_lane_u64<2>(b);
    b = b > o ? b : o;
    o = r3dh_xor_lane_u64<1>(b);
    b = b > o ? b : o;
    return b;
}

/* One butterfly round of the two best: the higher head, and the higher of the two tails and the
 * lower head. A NaN rank never reaches here -- a lane's own scan drops it on both `>` tests. */
template <int N>
__device__ __forceinline__ void rg_top2_merge(float& t0, float& t1) {
    const float o0 = r3dh_xor_lane<N>(t0), o1 = r3dh_xor_lane<N>(t1);
    const float hi = fmaxf(t0, o0), lo = fmaxf(fminf(t0, o0), fmaxf(t1, o1));
    t0 = hi;
    t1 = lo;
}

/* The wave's two best, in the order the reference's `for (mask = 16; mask; mask >>= 1)` runs. */
__device__ __forceinline__ void rg_top2_wave(float& t0, float& t1) {
    rg_top2_merge<16>(t0, t1);
    rg_top2_merge<8>(t0, t1);
    rg_top2_merge<4>(t0, t1);
    rg_top2_merge<2>(t0, t1);
    rg_top2_merge<1>(t0, t1);
}

/* One row: the selection in wave 0 (M is 1 by constraint), the sort over this rank's local
 * experts on all eight waves. OWN is a template bound because the keys are registers. */
template <int OWN>
__global__ __launch_bounds__(8 * 32) void r3dh_router_group_scatter_kernel(
    const float* __restrict__ logits, const float* __restrict__ bias, int32_t* __restrict__ ids,
    float* __restrict__ weights, int32_t* __restrict__ sorted, int32_t* __restrict__ off,
    int32_t* __restrict__ cnt, uint16_t* __restrict__ gate,
    long lp, long bp, long ip, long wp, uint32_t ne, uint32_t k, uint32_t ng, uint32_t kg,
    int norm, float factor, uint32_t n_local, int32_t base, Protect prot)
{
    const uint32_t tid = threadIdx.x, lane = tid & 31u, wave = tid >> 5u;
    __shared__ ScatterLds<kScatWaves> sl;
    __shared__ float s_score[32 * OWN];
    __shared__ float s_sel[32];
    __shared__ int32_t s_ids[32];
    const uint32_t gs = ne / ng;             // experts a group; the shim divided ne by ng exactly
    float p[OWN], rank[OWN];

    // a. The row's scores, staged so a kept weight is read back, not recomputed.
    if (wave == 0) {
#pragma unroll
        for (uint32_t i = 0; i < OWN; ++i) {
            const uint32_t e = lane + i * 32, s = e < ne ? e : 0;
            p[i] = 1.0f / (1.0f + expf(-logits[(size_t)0 * lp + s]));   // the reference's sigmoid
            rank[i] = e < ne ? p[i] + bias[(size_t)s * bp] : -INFINITY;
            s_score[lane * OWN + i] = p[i];
        }
    }
    blk_bar();

    // b1. The groups, largest sum first: lane g takes group g's two-best sum after the wave merge.
    unsigned long long mine = 0;
    if (wave == 0) {
        float group = -INFINITY;
        for (uint32_t g = 0; g < ng; ++g) {
            float t0 = -INFINITY, t1 = -INFINITY;
#pragma unroll
            for (uint32_t i = 0; i < OWN; ++i) {
                const uint32_t e = lane + i * 32;
                if (e < ne && e / gs == g) {
                    const float v = rank[i];
                    if (v > t0) {
                        t1 = t0;
                        t0 = v;
                    } else if (v > t1)
                        t1 = v;
                }
            }
            rg_top2_wave(t0, t1);
            if (lane == g) group = t0 + t1;
        }
        const unsigned long long gkey =
            lane < ng && group > -INFINITY ? rg_rank_key(group, lane) : 0ull;

        // The kg best groups, by key: bit g of `kept` says group g's experts are selectable.
        unsigned kept = 0;
        unsigned long long below = ~0ull;
        for (uint32_t j = 0; j < kg; ++j) {
            const unsigned long long best = rg_wave_max(gkey < below ? gkey : 0ull);
            if (best) kept |= 1u << (int)~(uint32_t)best;
            below = best;
        }

        // Then the top_k of the kept groups' experts, the same rounds on the experts' own keys.
        unsigned long long key[OWN];
#pragma unroll
        for (uint32_t i = 0; i < OWN; ++i) {
            const uint32_t e = lane + i * 32;
            key[i] = e < ne && ((kept >> (e / gs)) & 1u) ? rg_rank_key(rank[i], e) : 0ull;
        }
        below = ~0ull;
        for (uint32_t j = 0; j < k; ++j) {
            unsigned long long best = 0;
#pragma unroll
            for (uint32_t i = 0; i < OWN; ++i) {
                const unsigned long long c = key[i] < below ? key[i] : 0ull;
                best = c > best ? c : best;
            }
            best = rg_wave_max(best);
            if (lane == j) mine = best;
            below = best;
        }

        // The weights are the unbias'd scores, summed in round order (lane j parked round j's
        // winner), over the kept k only.
        const uint32_t e = mine ? (uint32_t)~(uint32_t)mine : 0u;
        const float chosen = s_score[(e & 31u) * OWN + (e >> 5)];
        s_sel[lane] = chosen;
    }
    blk_bar();

    // b2. The renormalisation and the selection's stores.
    if (wave == 0) {
        const uint32_t e = mine ? (uint32_t)~(uint32_t)mine : 0u;
        const float chosen = s_score[(e & 31u) * OWN + (e >> 5)];
        float total = 0.0f;
#pragma unroll
        for (uint32_t j = 0; j < 32; ++j)
            if (j < k) total += s_sel[j];
        const float mult = norm ? factor / (total + 1e-20f) : factor;
        if (lane < k) {
            ids[(size_t)0 * ip + lane] = (int32_t)e;
            weights[(size_t)0 * wp + lane] = chosen * mult;
            s_ids[lane] = (int32_t)e;
        }
    }
    blk_bar();

    // c. The counting sort, all 256 threads, from the parked slot list.
    for (uint32_t e = tid; e < n_local; e += blockDim.x) sl.cnt[e] = 0;
    for (uint32_t i = tid; i < k; i += blockDim.x) {
        const int32_t e = s_ids[i] - base;
        sl.e[i] = (e >= 0 && e < (int32_t)n_local) ? r3dh_moesort::sort_place(e, n_local, prot)
                                                   : -1;
    }
    blk_bar();
    r3dh_moesort::scatter_small_place<kScatWaves>(sorted, off, cnt, k, n_local, sl);
    if (gate && tid == 0) gate[0] = f32_to_bf16(1.0f);
}

}  // namespace

extern "C" int r3dh_rad_router_sigmoid_group_topk_scatter(const RadArgs* a, RadStream s)
{
    if (!a || a->n_t < 7) return R3DH_NO(RAD_E_INVAL);
    const RadTensor* lg = r3dh_opt(a, 0);
    const RadTensor* bs = r3dh_opt(a, 1);
    const RadTensor* id = r3dh_opt(a, 2);
    const RadTensor* w = r3dh_opt(a, 3);
    const RadTensor* sorted = r3dh_opt(a, 4);
    const RadTensor* off = r3dh_opt(a, 5);
    const RadTensor* cnt = r3dh_opt(a, 6);
    const RadTensor* gate = r3dh_opt(a, 7);
    if (!r3dh_p(lg) || !r3dh_p(bs) || !r3dh_wp(id) || !r3dh_wp(w) || !r3dh_wp(sorted) ||
        !r3dh_wp(off) || !r3dh_wp(cnt))
        return R3DH_NO(RAD_E_INVAL);

    const long long M = r3dh_geti_or(a, "M", 0);
    const long long ne = r3dh_geti_or(a, "n_expert", 0);
    const long long k = r3dh_geti_or(a, "top_k", 0);
    const long long ng = r3dh_geti_or(a, "n_group", 0);
    const long long kg = r3dh_geti_or(a, "topk_group", 0);
    const long long n_local = r3dh_geti_or(a, "n_local", ne);
    const long long base = r3dh_geti_or(a, "expert_base", 0);
    const int norm = (int)(r3dh_geti_or(a, "norm", 0) != 0);
    const double scale = r3dh_getf(a, "route_scale", 0.0);
    const float factor = (float)scale;

    /* The pair's geometry: r3d_router_group_topk.hip's rules, plus this op's single row and the
     * slice the sort is over. */
    if (M != 1 || ne < 1 || ne > (long long)kMaxExpert || k < 1 || k > 32 || ng < 1 || ng > 32 ||
        ne % ng || ne / ng < 2 || kg < 1 || kg > ng || k > kg * (ne / ng) ||
        !std::isfinite(scale) || scale <= 0)
        return R3DH_NO(RAD_E_SHAPE);
    if (n_local < 1 || n_local > ne || base < 0 || base + n_local > ne)
        return R3DH_NO(RAD_E_SHAPE);
    if (k > (long long)kScatterSmall) return R3DH_NO(RAD_E_SHAPE);

    if (lg->dtype != RAD_F32 || bs->dtype != RAD_F32 || w->dtype != RAD_F32 ||
        id->dtype != RAD_I32 || sorted->dtype != RAD_I32 || off->dtype != RAD_I32 ||
        cnt->dtype != RAD_I32)
        return R3DH_NO(RAD_E_DTYPE);
    if (gate && gate->dtype != RAD_BF16) return R3DH_NO(RAD_E_DTYPE);

    if (lg->rank != 2 || r3dh_dim(lg, 0) != 1 || r3dh_dim(lg, 1) != ne ||
        r3dh_stride(lg, 1) != 1 || r3dh_stride(lg, 0) < ne)
        return R3DH_NO(RAD_E_SHAPE);
    if (bs->rank != 1 || r3dh_dim(bs, 0) != ne || r3dh_stride(bs, 0) < 1)
        return R3DH_NO(RAD_E_SHAPE);
    if (id->rank != 2 || r3dh_dim(id, 0) != 1 || r3dh_dim(id, 1) != k ||
        r3dh_stride(id, 1) != 1 || r3dh_stride(id, 0) < k)
        return R3DH_NO(RAD_E_SHAPE);
    if (w->rank != 2 || r3dh_dim(w, 0) != 1 || r3dh_dim(w, 1) != k ||
        r3dh_stride(w, 1) != 1 || r3dh_stride(w, 0) < k)
        return R3DH_NO(RAD_E_SHAPE);
    if (!r3dh_contig(sorted) || !r3dh_contig(off) || !r3dh_contig(cnt))
        return R3DH_NO(RAD_E_STRIDE);
    if (r3dh_numel(sorted) < k || r3dh_numel(off) < n_local + 1 ||
        r3dh_numel(cnt) < n_local)
        return R3DH_NO(RAD_E_SHAPE);
    if (gate && (!r3dh_contig(gate) || r3dh_numel(gate) < 1)) return R3DH_NO(RAD_E_STRIDE);

    Protect prot;
    const int prc = r3dh_moesort::protect_of(a, n_local, &prot);
    if (prc != RAD_OK) return prc;

    const long lp = r3dh_stride(lg, 0), bp = r3dh_stride(bs, 0), ip = r3dh_stride(id, 0),
               wp = r3dh_stride(w, 0);
    const float* lgd = (const float*)r3dh_p(lg);
    const float* bpd = (const float*)r3dh_p(bs);
    int32_t* ipd = (int32_t*)r3dh_wp(id);
    float* wpd = (float*)r3dh_wp(w);
    int32_t* spd = (int32_t*)r3dh_wp(sorted);
    int32_t* opd = (int32_t*)r3dh_wp(off);
    int32_t* cpd = (int32_t*)r3dh_wp(cnt);
    uint16_t* gpd = (uint16_t*)r3dh_wp(gate);
    const dim3 grid(1), blk(8 * 32);   // M is 1: one row, one block

    // 9 keys a lane to 288 experts, 16 to 512; the standalone router's split.
    if (ne <= (long long)9 * 32)
        R3DH_KLAUNCH(r3dh_router_group_scatter_kernel<9>, grid, blk, (hipStream_t)s, lgd, bpd,
                    ipd, wpd, spd, opd, cpd, gpd, lp, bp, ip, wp, (uint32_t)ne, (uint32_t)k,
                    (uint32_t)ng, (uint32_t)kg, norm, factor, (uint32_t)n_local, (int32_t)base,
                    prot);
    else
        R3DH_KLAUNCH(r3dh_router_group_scatter_kernel<16>, grid, blk, (hipStream_t)s, lgd, bpd,
                    ipd, wpd, spd, opd, cpd, gpd, lp, bp, ip, wp, (uint32_t)ne, (uint32_t)k,
                    (uint32_t)ng, (uint32_t)kg, norm, factor, (uint32_t)n_local, (int32_t)base,
                    prot);
    return (int)hipGetLastError();
}
