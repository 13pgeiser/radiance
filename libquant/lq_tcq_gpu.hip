/* lq_tcq_gpu.hip -- GPTQ over a trellis grid on the card. See lq_gpu.h.
 *
 * One workgroup is one run of tcq_rows rows, and takes a 128-column block's columns in order as
 * the host loop does (lq_gptq.cpp, gptq_quantise_tcq): for each column the seam window's free
 * Viterbi, the tail-biting search from and to its state, the codes, the decoded values, the errors
 * and their feedback into the block's later columns. A second kernel applies the block's errors to
 * the columns after it (gptq_tail's arithmetic). The host chooses the next block's dyn=1 scales
 * from its columns while the card finishes the rest of the tail.
 *
 * The states are spread so the threads holding a group hold all its predecessors: state
 * st = q + t * Q with Q = 2^(L-k), t < 2^k, the group q's t-th, sits with q's lanes (one, or for
 * the wide codes a few adjacent ones, each with a share of t). A step is then each group's
 * cheapest predecessor (within a thread or across its lanes), one barrier, and each state's cost
 * from its own group's cheapest, read from LDS.
 */
#include "lq_gpu.h"
#include "lq_gptq.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

namespace lq {

namespace {

std::vector<int>& devices() {
    static std::vector<int> d;
    return d;
}

/* tcq_viterbi's cost of a state no path may start in. */
constexpr float kUnreached = 3.0e38f;

/* Everything one block launch reads, for the device's rows [0, nl). */
struct TcqArgs {
    float*         w;       /* [nl, K] the weight as the loop has left it */
    int32_t*       codes;   /* [nl, K] */
    float*         err;     /* [nl, 128] this block's errors, or null without a Hessian */
    const float*   u;       /* [K, K] the factor, or null */
    const float*   lut;     /* [2^L] the states' values */
    const float*   s;       /* [nl] the scale each row's values take in this block */
    const float*   rt;      /* [nl] tcq_rb's ratio, or null */
    const float*   sw;      /* [nl] tcq_hrow's sqrt(w_r) a row (Grid::tcq_sw), or null */
    uint8_t*       back;    /* per run, [rows, Q] each group's cheapest predecessor */
    int64_t        K, nl, b0, b1;
    int            T;
    int            x;       /* tcq_x: X rows of every four with a code one bit wider */
    bool           fused;   /* tcq_rb's rounding of the exact product (a computed code) */
    /* tcq_beam (tcq_beam_block): per run, [rows, M] a row's paths as state | parent slot << 20; the state bits, the
     * code bits, the beam's M, the computed code's A and B */
    uint32_t*      hist;
    uint64_t*      hist64;  /* the wide beam's (M > kBeamMax) history, the same entries as u64, or null */
    uint64_t*      gs;      /* the wide beam's paths, per run [kBeamMaxWide] in global memory, or null */
    int            L, kb, M;
    uint32_t       ma, mb;
    unsigned long long* prof;   /* LQ_BEAM_PROF: per run, kBeamPhases wall_clock64 totals, or null */
    unsigned long long* dedup;  /* per run, 2^(L - kb) slots, all ones: each group's least key while a row dedups */
};

/* A thread's E states' table values. With PACK they sit four to a register as the int8 they are
 * (the table holds integers in -127..127), for the wide forms. */
template <int E, bool PACK>
struct Lut {
    float    f[PACK ? 1 : E];
    uint32_t p[PACK ? E / 4 : 1];
    __device__ void set(int e, float v) {
        if (PACK) {
            const uint32_t b = (uint32_t)(uint8_t)(int8_t)(int)v;
            if (e % 4 == 0) p[e / 4] = b;
            else p[e / 4] |= b << (8 * (e % 4));
        } else {
            f[e] = v;
        }
    }
    __device__ float at(int e) const {
        if (PACK) return (float)(int8_t)(p[e / 4] >> (8 * (e % 4)));
        return f[e];
    }
};

/* A workgroup barrier that orders LDS alone: __syncthreads() also waits for every global store to
 * land and invalidates the vector cache. */
__device__ inline void lds_barrier() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

/* (cost, state) a is cheaper than b: the lower cost, a NaN above every number, then the lower
 * state. A total order, so any reduction order finds tcq_viterbi's state. */
__device__ inline bool cheaper(float ac, int ai, float bc, int bi) {
    const bool an = ac != ac, bn = bc != bc;
    if (an != bn) return bn;
    if (an) return ai < bi;
    return ac < bc || (ac == bc && ai < bi);
}

/* One run's block of columns for 2^L states and KB-bit codes: M groups a thread, SH lanes a group,
 * the table packed or not, WPE waves an EU (the compiler's register budget, 1 for its own), HR
 * tcq_rb, NB the groups' cheapest held in one LDS buffer or two (one: a second barrier a step, for
 * the state counts whose two do not fit). The geometry is compile-time, so a state's LDS address
 * is an immediate offset from the thread's. */
template <int L, int KB, int M, int SH, bool PACK, int WPE, bool HR, int NB = 2>
__global__ void __launch_bounds__((1 << (L - KB)) * SH / M)
__attribute__((amdgpu_waves_per_eu(WPE))) tcq_block(TcqArgs a) {
    /* SH lanes share a group's predecessors, BT each; a thread holds M groups' worth. */
    constexpr int B = 1 << KB, Q = 1 << (L - KB), TH = Q * SH / M, BT = B / SH, E = M * BT;
    constexpr int G = TH / SH;                    /* groups a slot of the thread's */
    /* The group of state st is st >> KB; it splits into the thread's part and a constant when
     * G and Q are multiples of B. */
    constexpr bool split = G % B == 0 && Q % B == 0;
    extern __shared__ float lds[];
    const int j = (int)threadIdx.x, gj = j / SH, hj = j % SH;
    const int64_t K = a.K;
    float* bestl = lds;                           /* [NB][Q] */
    float* xs = bestl + NB * Q;                   /* [T] the column */
    float* ss = xs + a.T;                         /* [T] */
    float* rs = ss + a.T;                         /* [T] */
    float* es = rs + a.T;                         /* [T] the rows' errors */
    int* path = (int*)(es + a.T);                 /* [T] */
    float* redc = (float*)(path + a.T);           /* [32] */
    int* redi = (int*)(redc + 32);                /* [32] */

    const int64_t n0 = (int64_t)blockIdx.x * a.T;
    const int n = (int)(a.nl - n0 < a.T ? a.nl - n0 : a.T);
    uint8_t* back = a.back + (size_t)blockIdx.x * (size_t)a.T * (size_t)Q;
    constexpr int c = (L + KB - 1) / KB;
    const int h = 8 * c < n / 2 ? 8 * c : n / 2;
    /* The thread's state e: group gj + (e / BT) * G, predecessor hj * BT + e % BT. */
    auto state = [&](int e) { return gj + (e / BT) * G + (hj * BT + e % BT) * Q; };
    auto group = [&](int e) {
        if constexpr (split)
            return (gj >> KB) + hj * BT * (Q / B) + ((e / BT) * G + (e % BT) * Q) / B;
        else return state(e) >> KB;
    };

    /* tcq_x: run row r (runs start at multiples of tcq_rows, a multiple of four) takes a code one
     * bit wider, whose 2^(KB+1) predecessors are the two groups q and q + Q/2, q = st >> (KB + 1):
     * the group's own layout serves it, each state's cheapest the lesser of the two groups'. */
    auto wide = [&](int r) {
        const int m = r & 3;
        return a.x && (m + 1) * a.x / 4 - m * a.x / 4 != 0;
    };

    Lut<E, PACK> lv;
#pragma unroll
    for (int e = 0; e < E; ++e) lv.set(e, a.lut[state(e)]);
    float cost[E];
    int buf = 0;

    /* A state's value in row r: s * lut, or under tcq_rb s * rint(lut * rt) (a computed code's
     * rounding of the exact product, rb_round). */
    auto value = [&](int e, float s, float rt) {
        return s * (HR ? (a.fused ? __builtin_fmaf(lv.at(e), rt, 12582912.0f) - 12582912.0f
                                  : __builtin_rintf(lv.at(e) * rt))
                       : lv.at(e));
    };
    /* Row r's first costs: from any state (start < 0), or from predecessor state `start`. */
    auto first = [&](int r, int start) {
        const float x = xs[r], s = ss[r], rt = HR ? rs[r] : 0.0f;
        const bool wr = wide(r);
#pragma unroll
        for (int e = 0; e < E; ++e) {
            const float d = x - value(e, s, rt);
            const bool from_start = wr ? (group(e) >> 1) == (start & (Q / 2 - 1))
                                       : group(e) == (start & (Q - 1));
            cost[e] = start < 0 || from_start ? d * d : kUnreached;
        }
    };
    /* One trellis step into row r (tcq_step): each group's cheapest predecessor, the first on a
     * tie, into LDS and `from`; then each state's squared error plus its group's cheapest.
     * Shared by SH lanes, the first scans from its first predecessor as tcq_step does, the others
     * from +inf, which no cost is below, and the lanes combine in predecessor order taking the
     * later only when strictly cheaper: the first of the lowest, as one scan would find. */
    auto step = [&](int r, uint8_t* from) {
        float* bl = bestl + (NB == 2 ? buf : 0) * Q;
        /* one buffer: every thread has read the last step's before any writes this one's */
        if constexpr (NB == 1) lds_barrier();
        /* A packed table is unpacked where it is used: hoisted out of the row loop it would hold
         * a register a state again. */
        if constexpr (PACK) {
#pragma unroll
            for (int q = 0; q < E / 4; ++q) asm volatile("" : "+v"(lv.p[q]));
        }
#pragma unroll
        for (int m = 0; m < M; ++m) {
            float b = SH == 1 || hj == 0 ? cost[m * BT] : __builtin_inff();
            int bt = SH == 1 || hj == 0 ? 0 : -1;
#pragma unroll
            for (int t = SH == 1 ? 1 : 0; t < BT; ++t) {
                const bool lt = cost[m * BT + t] < b;
                b = lt ? cost[m * BT + t] : b;
                bt = lt ? hj * BT + t : bt;
            }
#pragma unroll
            for (int o = 1; o < SH; o <<= 1) {
                const float ob = __shfl_xor(b, o);
                const int obt = __shfl_xor(bt, o);
                const bool hi = (j & o) != 0;
                const float lb = hi ? ob : b, hb = hi ? b : ob;
                const int lt = hi ? obt : bt, ht = hi ? bt : obt;
                b = hb < lb ? hb : lb;
                bt = hb < lb ? ht : lt;
            }
            if (SH == 1 || hj == 0) {
                bl[gj + m * G] = b;
                from[gj + m * G] = (uint8_t)bt;
            }
        }
        const float x = xs[r], s = ss[r], rt = HR ? rs[r] : 0.0f;
        if (wide(r)) {
            /* A wider code: predecessor t' < 2^(KB+1) of group q is q + t' * Q/2, group q's t-th
             * (t' = 2t) or group q + Q/2's (t' = 2t + 1); the first of the lowest, as tcq_step's
             * scan in t' order finds. The groups' choices are merged in `from` itself, so the
             * stores to it must land first. */
            __syncthreads();
            for (int q = j; q < Q / 2; q += TH) {
                const float ca = bl[q], cb = bl[q + Q / 2];
                const int ta = from[q], tb = from[q + Q / 2];
                from[q] = (uint8_t)(cb < ca || (cb == ca && tb < ta) ? 2 * tb + 1 : 2 * ta);
            }
#pragma unroll
            for (int e = 0; e < E; ++e) {
                const float d = x - value(e, s, rt);
                const int q = group(e) >> 1;
                const float ca = bl[q], cb = bl[q + Q / 2];
                cost[e] = d * d + (cb < ca ? cb : ca);
            }
        } else {
            /* The step exchanges only LDS; `from` is read after the run's last step, behind a
             * full barrier, so the stores to it need not land before this one. */
            lds_barrier();
#pragma unroll
            for (int e = 0; e < E; ++e) {
                const float d = x - value(e, s, rt);
                cost[e] = d * d + bl[group(e)];
            }
        }
        buf ^= 1;
    };
    /* The state before `st` in run row r, its choices in back row `br` (the seam window's rows
     * are stored in window order). */
    auto prev = [&](int st, int br, int r) {
        const bool wr = wide(r);
        const int q = st >> (KB + (wr ? 1 : 0));
        return q + (int)back[(size_t)br * Q + q] * (wr ? Q / 2 : Q);
    };

    for (int64_t i = a.b0; i < a.b1; ++i) {
        for (int r = j; r < n; r += TH) {
            /* tcq_hrow: the search's sw_r x_r and sw_r s_r (grid_tcq_run); the decode below
             * reads the plain ones back from a.w and a.s */
            xs[r] = a.sw ? a.w[(n0 + r) * K + i] * a.sw[n0 + r] : a.w[(n0 + r) * K + i];
            ss[r] = a.sw ? a.s[n0 + r] * a.sw[n0 + r] : a.s[n0 + r];
            if (HR) rs[r] = a.rt[n0 + r];
        }
        __syncthreads();

        /* The seam: the best free path over the run's last h rows then its first h, and its
         * state at the seam (grid_tcq_run). Window row ii is run row ii < h ? n - h + ii : ii - h. */
        first(n - h, -1);
        for (int ii = 1; ii < 2 * h; ++ii) step(ii < h ? n - h + ii : ii - h, back + (size_t)ii * Q);
        {
            float bc = cost[0];
            int bi = state(0);
#pragma unroll
            for (int e = 1; e < E; ++e)
                if (cheaper(cost[e], state(e), bc, bi)) { bc = cost[e]; bi = state(e); }
            for (int o = warpSize / 2; o > 0; o /= 2) {
                const float oc = __shfl_xor(bc, o);
                const int oi = __shfl_xor(bi, o);
                if (cheaper(oc, oi, bc, bi)) { bc = oc; bi = oi; }
            }
            if (j % warpSize == 0) { redc[j / warpSize] = bc; redi[j / warpSize] = bi; }
            /* tcq_viterbi scans from state 0 and moves only to a strictly lower cost, so a NaN at
             * state 0 keeps it; state 0 is thread 0's e = 0. */
            const bool nan0 = j == 0 && cost[0] != cost[0];
            __syncthreads();
            if (j == 0) {
                for (int wv = 1; wv < (TH + warpSize - 1) / warpSize; ++wv)
                    if (cheaper(redc[wv], redi[wv], bc, bi)) { bc = redc[wv]; bi = redi[wv]; }
                int st = nan0 ? 0 : bi;
                for (int r = 2 * h - 1; r >= h; --r) st = prev(st, r, r < h ? n - h + r : r - h);
                path[0] = st;
            }
            __syncthreads();
        }
        const int seam = path[0];
        __syncthreads();

        /* The run, from and to the seam's state. */
        first(0, seam);
        for (int r = 1; r < n; ++r) step(r, back + (size_t)r * Q);
        __syncthreads();
        if (j == 0) {
            int st = seam;
            path[n - 1] = st;
            for (int r = n - 1; r > 0; --r) {
                st = prev(st, r, r);
                path[r - 1] = st;
            }
        }
        __syncthreads();

        for (int r = j; r < n; r += TH) {
            const int st = path[r];
            const float v = a.lut[st];
            const float x0 = a.sw ? a.w[(n0 + r) * K + i] : xs[r];
            const float dq = (HR ? (a.fused ? __builtin_fmaf(v, rs[r], 12582912.0f) - 12582912.0f
                                            : __builtin_rintf(v * rs[r]))
                                 : v) * (a.sw ? a.s[n0 + r] : ss[r]);
            a.codes[(n0 + r) * K + i] = st & ((B << (wide(r) ? 1 : 0)) - 1);
            a.w[(n0 + r) * K + i] = dq;
            if (a.u) {
                const float e = (x0 - dq) / a.u[i * K + i];
                a.err[(n0 + r) * 128 + (i - a.b0)] = e;
                es[r] = e;
            }
        }
        __syncthreads();
        if (a.u && i + 1 < a.b1) {
            const int cols = (int)(a.b1 - i - 1);
            const float* ur = a.u + i * K + i + 1;
            for (int x = j; x < n * cols; x += TH) {
                const int r = x / cols, cc = x % cols;
                float* p = a.w + (n0 + r) * K + i + 1 + cc;
                *p = *p - es[r] * ur[cc];
            }
        }
        __syncthreads();
    }
}

/* gptq_tail on the card: w[r][j] -= e[r][t] * u[b0 + t][j] for t < nb, j over [j0, j1), each
 * element's terms one at a time in ascending t, a product then a subtraction. */
constexpr int kTailRows = 32, kTailCols = 256;
__global__ void __launch_bounds__(kTailCols) tcq_tail(float* w, const float* err, const float* u,
                                                      int64_t K, int64_t nl, int64_t j0, int64_t j1,
                                                      int64_t b0, int nb) {
    __shared__ float e[kTailRows][128];
    const int64_t r0 = (int64_t)blockIdx.y * kTailRows;
    const int rows = (int)(nl - r0 < kTailRows ? nl - r0 : kTailRows);
    for (int x = (int)threadIdx.x; x < kTailRows * 128; x += kTailCols) {
        const int r = x / 128, t = x % 128;
        e[r][t] = r < rows && t < nb ? err[(r0 + r) * 128 + t] : 0.0f;
    }
    __syncthreads();
    const int64_t jj = j0 + (int64_t)blockIdx.x * kTailCols + threadIdx.x;
    if (jj >= j1) return;
    float acc[kTailRows];
#pragma unroll
    for (int r = 0; r < kTailRows; ++r) acc[r] = r < rows ? w[(r0 + r) * K + jj] : 0.0f;
    for (int t = 0; t < nb; ++t) {
        const float ut = u[(b0 + t) * K + jj];
#pragma unroll
        for (int r = 0; r < kTailRows; ++r) acc[r] = acc[r] - e[r][t] * ut;
    }
#pragma unroll
    for (int r = 0; r < kTailRows; ++r)
        if (r < rows) w[(r0 + r) * K + jj] = acc[r];
}

/* ---- tcq_beam=M on the card: lq_grid.cpp's tcq_beam, the same codes ------------------------------------------
 *
 * One workgroup is one run, as tcq_block, its columns in order. A row's paths are M <= 4096 u64 keys in LDS: the
 * cost's f32 bits, the state (20 bits), the path's slot in the row (12 bits) -- states are distinct, so the order is
 * the host's (cost, state). A row: sort the last row's paths by (group, key), the group the state's low L - k bits,
 * and keep each group's first; each thread takes four of them into registers and walks their 2^k children. The M
 * least keys of the children are found exactly: a histogram of the keys (cost bits, then state) over bins narrowed
 * level by level until the bin the M-th key falls in holds at most kBeamBnd keys; every key below that bin is kept,
 * and the bin's keys are sorted and the first taken. A row's paths go to `hist` as state | parent slot << 20, which
 * the path is walked back through.
 *
 * The wide instance (M <= 8192, eight paths a thread) is the same search with the row's paths in global memory (8192
 * of them fill the LDS alone): a key there is cost bits << 33 | state << 13 | slot, a cost never being negative, and
 * the history u64. */
constexpr int kBeamThreads = 1024, kBeamPer = 4, kBeamMax = kBeamThreads * kBeamPer;
constexpr int kBeamPerWide = 8, kBeamMaxWide = kBeamThreads * kBeamPerWide;
constexpr int kBeamBins = 1024, kBeamBnd = 1024;
constexpr uint64_t kBeamNone = ~0ull;

/* A beam instance's keys, PER paths a thread: the slot's bits, and the history entry's type */
template <int PER>
struct BeamKey {
    static constexpr bool kWide = PER > kBeamPer;
    static constexpr int kSlot = kWide ? 13 : 12, kCost = 20 + kSlot;
    using Hist = typename std::conditional<kWide, uint64_t, uint32_t>::type;
    __device__ static uint64_t pack(uint32_t kb, uint32_t st, uint32_t slot) {
        return (uint64_t)kb << kCost | (uint64_t)st << kSlot | slot;
    }
    __device__ static uint32_t cost(uint64_t e) { return (uint32_t)(e >> kCost); }
    __device__ static uint32_t state(uint64_t e) { return (uint32_t)(e >> kSlot) & 0xFFFFFu; }
    __device__ static uint32_t slot(uint64_t e) { return (uint32_t)e & ((1u << kSlot) - 1u); }
};
/* LQ_BEAM_PROF's phases: dedup, first-row min, histogram levels, emission, boundary sort and take, walk, update, and
 * the counts of rows and of histogram passes */
constexpr int kBeamPhases = 9;

/* tcq_lut_mad's value of state st: bytesum((st * A + B) & 0x3F3F3F3F) - 126; st and A below 2^24, so the 24-bit
 * multiply is the product mod 2^32 */
__device__ inline float beam_hval(uint32_t h) {          /* h = st * A + B: the value, its bytes' sum - 126 */
    return (float)((int)__builtin_amdgcn_sad_u8(h & 0x3F3F3F3Fu, 0u, 0u) - 126);
}
__device__ inline float beam_value(uint32_t st, uint32_t A, uint32_t B) { return beam_hval(__umul24(st, A) + B); }

/* Sort keys[0, n) ascending by less(), n a power of two <= 1024 * kBeamPer * 2, every thread of the block. */
template <class Less>
__device__ inline void beam_sort(uint64_t* keys, uint32_t n, Less less) {
    const uint32_t j0 = threadIdx.x;
    for (uint32_t k = 2; k <= n; k <<= 1)
        for (uint32_t j = k >> 1; j > 0; j >>= 1) {
            for (uint32_t i = j0; i < n; i += kBeamThreads) {
                const uint32_t l = i ^ j;
                if (l > i) {
                    const uint64_t x = keys[i], y = keys[l];
                    const bool up = (i & k) == 0;
                    if (up ? less(y, x) : less(x, y)) { keys[i] = y; keys[l] = x; }
                }
            }
            lds_barrier();
        }
}

__device__ inline uint64_t beam_shfl64(uint64_t x, int m) {
    return ((uint64_t)(uint32_t)__shfl_xor((int)(x >> 32), m) << 32) | (uint32_t)__shfl_xor((int)(uint32_t)x, m);
}

/* Sort n keys ascending by less() (n a power of two), thread t holding keys 4t .. 4t + 3 in v: the pairs inside a
 * thread swap in registers, those inside a wave (4 .. 4 * warpSize - 1 apart) through lane shuffles, and only the
 * wider ones (4 * 32 apart and more, n > 128) through `lds` (n keys) -- every thread holding keys calls it, the
 * whole block when n > 128. Keys equal under less() (padding) may land in either order; distinct keys sort as
 * beam_sort sorts them. */
template <class Less>
__device__ inline void beam_rsort(uint64_t (&v)[4], uint32_t t, uint32_t n, Less less, uint64_t* lds) {
    for (uint32_t k = 2; k <= n; k <<= 1)
        for (uint32_t jj = k >> 1; jj > 0; jj >>= 1) {
            if (jj >= 128) {
#pragma unroll
                for (int r = 0; r < 4; ++r) lds[4 * t + r] = v[r];
                __syncthreads();
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const uint32_t i = 4 * t + (uint32_t)r;
                    const uint64_t p = lds[i ^ jj];
                    const bool keep_min = ((i & k) == 0) == (i < (i ^ jj));
                    v[r] = keep_min ? (less(p, v[r]) ? p : v[r]) : (less(v[r], p) ? p : v[r]);
                }
                __syncthreads();
            } else if (jj >= 4) {
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const uint32_t i = 4 * t + (uint32_t)r;
                    const uint64_t p = beam_shfl64(v[r], (int)(jj >> 2));
                    const bool keep_min = ((i & k) == 0) == (i < (i ^ jj));
                    v[r] = keep_min ? (less(p, v[r]) ? p : v[r]) : (less(v[r], p) ? p : v[r]);
                }
            } else {
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const int q = r ^ (int)jj;
                    if (q > r) {
                        const uint32_t i = 4 * t + (uint32_t)r;
                        const uint64_t a = v[r], b = v[q];
                        if (((i & k) == 0) ? less(b, a) : less(a, b)) { v[r] = b; v[q] = a; }
                    }
                }
            }
        }
}

__device__ inline uint32_t beam_pow2(uint32_t n) {
    uint32_t p = 1;
    while (p < n) p <<= 1;
    return p;
}

/* A block-wide inclusive scan of one u32 a thread (kBeamThreads of them), through `ws` (32 words of LDS). */
__device__ inline uint32_t beam_scan(uint32_t v, uint32_t* ws) {
    const int j = (int)threadIdx.x, lane = j % warpSize, wv = j / warpSize, nw = kBeamThreads / warpSize;
    for (int o = 1; o < warpSize; o <<= 1) {
        const uint32_t u = __shfl_up(v, o);
        if (lane >= o) v += u;
    }
    if (lane == warpSize - 1) ws[wv] = v;
    __syncthreads();
    if (wv == 0) {
        uint32_t t = lane < nw ? ws[lane] : 0u;
        for (int o = 1; o < warpSize; o <<= 1) {
            const uint32_t u = __shfl_up(t, o);
            if (lane >= o) t += u;
        }
        if (lane < nw) ws[lane] = t;
    }
    __syncthreads();
    const uint32_t r = v + (wv > 0 ? ws[wv - 1] : 0u);
    __syncthreads();
    return r;
}

__device__ inline uint64_t beam_min64(uint64_t v, uint64_t* ws) {
    const int j = (int)threadIdx.x, lane = j % warpSize, wv = j / warpSize, nw = kBeamThreads / warpSize;
    for (int o = warpSize / 2; o > 0; o /= 2) {
        const uint64_t u = ((uint64_t)(uint32_t)__shfl_xor((int)(v >> 32), o) << 32) |
                           (uint32_t)__shfl_xor((int)(uint32_t)v, o);
        v = u < v ? u : v;
    }
    if (lane == 0) ws[wv] = v;
    __syncthreads();
    uint64_t m = kBeamNone;
    for (int w2 = 0; w2 < nw; ++w2) m = ws[w2] < m ? ws[w2] : m;
    __syncthreads();
    return m;
}

/* A slot in counter `c` for each lane whose `pred` holds: one atomic a wave. Every lane of the wave calls it. */
__device__ inline uint32_t beam_slot(bool pred, uint32_t* c) {
    const unsigned long long m = __ballot(pred);
    if (!m) return 0u;
    const int lane = (int)__lane_id(), lead = __ffsll(m) - 1;
    uint32_t base = 0u;
    if (lane == lead) base = atomicAdd(c, (uint32_t)__popcll(m));
    base = (uint32_t)__shfl((int)base, lead);
    return base + (uint32_t)__popcll(m & ((1ull << lane) - 1ull));
}
__device__ inline uint32_t beam_wsum(uint32_t v) {
    for (int o = warpSize / 2; o > 0; o /= 2) v += (uint32_t)__shfl_xor((int)v, o);
    return v;
}
__device__ inline uint32_t beam_wmin(uint32_t v) {
    for (int o = warpSize / 2; o > 0; o /= 2) { const uint32_t u = (uint32_t)__shfl_xor((int)v, o); v = u < v ? u : v; }
    return v;
}
__device__ inline uint32_t beam_wmax(uint32_t v) {
    for (int o = warpSize / 2; o > 0; o /= 2) { const uint32_t u = (uint32_t)__shfl_xor((int)v, o); v = u > v ? u : v; }
    return v;
}

template <int PER>
__global__ void __launch_bounds__(kBeamThreads) tcq_beam_block(TcqArgs a) {
    using BK = BeamKey<PER>;
    using Hist = typename BK::Hist;
    extern __shared__ uint64_t lds64[];
    const int T = a.T;
    /* [kBeamThreads * PER] a row's paths: the LDS's first, or the run's in global memory */
    uint64_t* S = BK::kWide ? a.gs + (size_t)blockIdx.x * (size_t)(kBeamThreads * PER) : lds64;
    uint64_t* BND = BK::kWide ? lds64 : lds64 + kBeamMax;    /* [kBeamBnd] the boundary bin's keys */
    uint64_t* w64 = BND + kBeamBnd;                   /* [32] */
    uint32_t* H = (uint32_t*)(w64 + 32);              /* [kBeamBins] */
    uint32_t* ws = H + kBeamBins;                     /* [32] */
    uint32_t* cnt = ws + 32;                          /* [8]: kept, boundary, min and max cost bits */
    float* xs = (float*)(cnt + 8);                    /* [T] the column (tcq_hrow: weighted) */
    float* ss = xs + T;                               /* [T] */
    float* es = ss + T;                               /* [T] the rows' errors */
    int* path = (int*)(es + T);                       /* [T] */
    uint8_t* fb = (uint8_t*)(path + T);               /* [T] the end state's forced code bits a row */
    uint8_t* fv = fb + T;                             /* [T] and their value */

    const int j = (int)threadIdx.x;
    const int64_t K = a.K;
    const int L = a.L, M = a.M;
    const uint32_t mask = (uint32_t)(((uint64_t)1 << L) - 1), A = a.ma, Bm = a.mb;
    const int64_t n0 = (int64_t)blockIdx.x * T;
    const int n = (int)(a.nl - n0 < T ? a.nl - n0 : T);
    Hist* hist = (Hist*)(BK::kWide ? (void*)a.hist64 : (void*)a.hist) + (size_t)blockIdx.x * (size_t)T * (size_t)M;
    const int c = (L + a.kb - 1) / a.kb;
    const int h = 8 * c < n / 2 ? 8 * c : n / 2;
    auto wide = [&](int r) {
        const int m = r & 3;
        return a.x && (m + 1) * a.x / 4 - m * a.x / 4 != 0;
    };
    auto kbits = [&](int r) { return a.kb + (wide(r) ? 1 : 0); };
    unsigned long long pacc[kBeamPhases] = {}, plast = a.prof && j == 0 ? wall_clock64() : 0ull;
    auto tick = [&](int ph) {
        if (a.prof && j == 0) { const unsigned long long t = wall_clock64(); pacc[ph] += t - plast; plast = t; }
    };

    /* One search over nr rows, row ii being run row map(ii): from `start` (< 0: any state) to `end` (< 0: the
     * cheapest). Leaves the last row's least path's slot in cnt[4] and the row count of paths in cnt[5]. */
    auto search = [&](int nr, auto map, int start, int end) {
        if (j == 0) {
            int o = 0;
            for (int ii = nr - 1; ii >= 0; --ii) {
                const int k = kbits(map(ii));
                fb[ii] = 0;
                fv[ii] = 0;
                if (end >= 0 && o < L) {
                    const int nb = k < L - o ? k : L - o;
                    fb[ii] = (uint8_t)nb;
                    fv[ii] = (uint8_t)(((uint32_t)end >> o) & ((1u << nb) - 1u));
                    o += k;
                }
            }
        }
        __syncthreads();
        uint32_t m0 = 0, kbmin = 0, kbmax = 0;
        uint64_t pk[PER];
        bool alive[PER];
        for (int ii = 0; ii < nr; ++ii) {
            const int r = map(ii), kr = kbits(r);
            const float x = xs[r], s = ss[r];
            const uint32_t cm = (1u << fb[ii]) - 1u, cv = fv[ii];
            tick(6);                                   /* the row's start (attributed to the update phase) */
            if (a.prof && j == 0) ++pacc[7];
            if (ii > 0) {
                /* the last row's paths by group, each group's least key first; one a group goes on */
                const uint32_t gm = (uint32_t)(((uint64_t)1 << (L - kr)) - 1);
                /* each group's least key through the run's table: offer, read back, keep the holder, restore */
                unsigned long long* tab = a.dedup + (size_t)blockIdx.x * ((size_t)1 << (L - a.kb));
#pragma unroll
                for (int q = 0; q < PER; ++q) {
                    const uint32_t i = (uint32_t)j + (uint32_t)q * kBeamThreads;
                    pk[q] = i < m0 ? S[i] : kBeamNone;
                    if (i < m0) atomicMin(&tab[BK::state(pk[q]) & gm], (unsigned long long)pk[q]);
                }
                __syncthreads();
#pragma unroll
                for (int q = 0; q < PER; ++q) {
                    const uint32_t i = (uint32_t)j + (uint32_t)q * kBeamThreads;
                    alive[q] = i < m0 && atomicOr(&tab[BK::state(pk[q]) & gm], 0ull) == pk[q];
                }
                __syncthreads();
#pragma unroll
                for (int q = 0; q < PER; ++q)
                    if (alive[q]) atomicExch(&tab[BK::state(pk[q]) & gm], kBeamNone);
                __syncthreads();
            }
            /* every candidate of this thread: f(valid, cost, state, parent slot), the same calls in every lane (the
             * slots are taken a wave at a time), `valid` false where a lane has none */
            auto each = [&](auto&& f) {
                if (ii == 0) {
                    const uint32_t nc = start < 0 ? mask + 1u : (1u << kr);
                    for (uint32_t it = 0; it < (nc + kBeamThreads - 1) / kBeamThreads; ++it) {
                        const uint32_t q = (uint32_t)j + it * kBeamThreads;
                        const uint32_t st = start < 0 ? (q & mask) : ((((uint32_t)start << kr) | q) & mask);
                        const uint32_t cc = start < 0 ? (q & ((1u << kr) - 1u)) : q;
                        const bool ok = q < nc && (cc & cm) == cv;
                        const float d = x - s * beam_value(st, A, Bm);
                        f(ok, d * d, st, 0u);
                    }
                } else {
#pragma unroll
                    for (int q = 0; q < PER; ++q) {
                        const uint32_t ps = BK::state(pk[q]), slot = BK::slot(pk[q]);
                        const float pc = __uint_as_float(BK::cost(pk[q]));
                        const uint32_t base = (ps << kr) & mask;
                        uint32_t hh = __umul24(base, A) + Bm;
#pragma unroll 4
                        for (uint32_t cc = 0; cc < (1u << kr); ++cc) {
                            const float d = x - s * beam_hval(hh);
                            f(alive[q] && (cc & cm) == cv, d * d + pc, base | cc, slot);
                            hh += A;
                        }
                    }
                }
            };
            tick(0);
            /* The first row has no parents to bound its costs below: its least cost first. */
            if (ii == 0) {
                uint32_t lo = 0xFFFFFFFFu;
                each([&](bool ok, float cost, uint32_t, uint32_t) {
                    const uint32_t b = __float_as_uint(cost);
                    if (ok && b < lo) lo = b;
                });
                kbmin = (uint32_t)(beam_min64(lo, w64));
                kbmax = kbmin;
            }
            /* The M least keys (key64 = cost bits << 20 | state): level one bins the cost bits from the least
             * parent's (every child costs at least that), as wide as the last row's kept spread asks; a level whose
             * M-th key falls in a bin of more than kBeamBnd keys bins that bin's keys again, 10 bits finer. */
            tick(1);
            const uint64_t base = (uint64_t)kbmin << 20;
            int wbits = 20;
            {
                const uint32_t spread = kbmax - kbmin;
                int sh = 0;
                while (sh < 31 && ((uint64_t)spread << 2) >> sh >= (uint64_t)kBeamBins) ++sh;
                wbits += sh;
            }
            uint64_t ilo = base, blo = 0, bhi = 0;
            uint32_t below = 0, need = 0;
            bool level1 = true;
            for (;;) {
                if (a.prof && j == 0) ++pacc[8];
                for (int q = j; q < kBeamBins; q += kBeamThreads) H[q] = 0u;
                if (j == 0) cnt[0] = 0u;              /* level one: the keys past its last bin */
                __syncthreads();
                const uint64_t ihi = level1 ? kBeamNone : ilo + ((uint64_t)kBeamBins << wbits);
                uint32_t ov = 0u;
                /* level one in the cost bits alone: key64 - base = (cost bits - kbmin) << 20 | state */
                const int sh1 = wbits - 20;
                const uint64_t lim = (uint64_t)kbmin + ((uint64_t)kBeamBins << sh1);
                each([&](bool ok, float cost, uint32_t st, uint32_t) {
                    if (!ok) return;
                    const uint32_t kb = __float_as_uint(cost);
                    if (level1) {
                        if ((uint64_t)kb >= lim) ++ov;
                        else atomicAdd(&H[(kb - kbmin) >> sh1], 1u);
                        return;
                    }
                    const uint64_t k64 = (uint64_t)kb << 20 | st;
                    if (k64 < ilo || k64 >= ihi) return;
                    atomicAdd(&H[(k64 - ilo) >> wbits], 1u);
                });
                ov = beam_wsum(ov);
                if ((j % warpSize) == 0 && ov) atomicAdd(&cnt[0], ov);
                __syncthreads();
                const uint32_t hv = H[j], incl = beam_scan(hv, ws);
                if (level1) {
                    /* every candidate: the bins' and the overflow's (none lies below the least parent) */
                    if (j == kBeamThreads - 1) cnt[1] = incl + cnt[0];
                    __syncthreads();
                    const uint32_t total = cnt[1];
                    need = total < (uint32_t)M ? total : (uint32_t)M;
                    __syncthreads();
                    if (incl - hv < need && need <= incl) { cnt[2] = (uint32_t)j; cnt[3] = incl - hv; cnt[5] = hv; }
                    if (j == kBeamThreads - 1 && incl < need) { cnt[2] = 0xFFFFFFFFu; }
                } else {
                    if (below + incl - hv < need && need <= below + incl) {
                        cnt[2] = (uint32_t)j; cnt[3] = incl - hv; cnt[5] = hv;
                    }
                }
                __syncthreads();
                const uint32_t bt = cnt[2], ex = cnt[3], inbin = cnt[5];
                __syncthreads();
                if (bt == 0xFFFFFFFFu) {             /* level one's bins end before the M-th key: wider */
                    wbits += 4;
                    continue;
                }
                below += ex;
                ilo += (uint64_t)bt << wbits;
                if (inbin <= (uint32_t)kBeamBnd) {
                    blo = ilo;
                    bhi = ilo + ((uint64_t)1 << wbits);
                    break;
                }
                wbits = wbits > 10 ? wbits - 10 : 0;
                level1 = false;
            }
            tick(2);
            /* every key below the bin kept; the bin's keys sorted, the first need - below of them kept */
            if (j == 0) { cnt[0] = 0u; cnt[1] = 0u; cnt[6] = 0xFFFFFFFFu; cnt[7] = 0u; }
            __syncthreads();
            Hist* hr = hist + (size_t)ii * (size_t)M;
            uint32_t mn = 0xFFFFFFFFu, mx = 0u;
            const uint64_t kblo = blo >> 20, kbhi = (bhi - 1) >> 20;
            each([&](bool ok, float cost, uint32_t st, uint32_t slot) {
                const uint32_t kb = __float_as_uint(cost);
                bool lo = false, in = false;
                if (ok && (uint64_t)kb <= kbhi) {
                    if ((uint64_t)kb < kblo) {
                        lo = true;
                    } else {
                        const uint64_t k64 = (uint64_t)kb << 20 | st;
                        lo = k64 < blo;
                        in = !lo && k64 < bhi;
                    }
                }
                const uint32_t q = beam_slot(lo, &cnt[0]);
                if (lo) {
                    S[q] = BK::pack(kb, st, q);
                    hr[q] = (Hist)st | (Hist)slot << 20;
                    mn = kb < mn ? kb : mn;
                    mx = kb > mx ? kb : mx;
                }
                const uint32_t qb = beam_slot(in, &cnt[1]);
                if (in) BND[qb] = BK::pack(kb, st, slot);
            });
            mn = beam_wmin(mn);
            mx = beam_wmax(mx);
            if ((j % warpSize) == 0) {
                if (mn != 0xFFFFFFFFu) atomicMin(&cnt[6], mn);
                if (mx) atomicMax(&cnt[7], mx);
            }
            __syncthreads();
            tick(3);
            const uint32_t nbnd = cnt[1], take = need - below;
            if (nbnd <= 128u) {                          /* one wave sorts it in registers */
                if (j < 32) {
                    uint64_t v[4];
#pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        const uint32_t i = 4u * (uint32_t)j + (uint32_t)r;
                        v[r] = i < nbnd ? BND[i] : kBeamNone;
                    }
                    beam_rsort(v, (uint32_t)j, 128u, [](uint64_t p, uint64_t q) { return p < q; }, nullptr);
#pragma unroll
                    for (int r = 0; r < 4; ++r) BND[4u * (uint32_t)j + (uint32_t)r] = v[r];
                }
                __syncthreads();
            } else {
                const uint32_t PB = beam_pow2(nbnd);
                for (uint32_t q = nbnd + (uint32_t)j; q < PB; q += kBeamThreads) BND[q] = kBeamNone;
                lds_barrier();
                beam_sort(BND, PB, [](uint64_t p, uint64_t q) { return p < q; });
            }
            for (uint32_t q = (uint32_t)j; q < take; q += kBeamThreads) {
                const uint64_t e = BND[q];
                const uint32_t kb = BK::cost(e), st = BK::state(e), slot = BK::slot(e);
                S[below + q] = BK::pack(kb, st, below + q);
                hr[below + q] = (Hist)st | (Hist)slot << 20;
            }
            __syncthreads();
            if (j == 0) {
                uint32_t mn = cnt[6], mx = cnt[7];
                if (take > 0) {
                    const uint32_t b0 = BK::cost(BND[0]), b1 = BK::cost(BND[take - 1]);
                    mn = b0 < mn ? b0 : mn;
                    mx = b1 > mx ? b1 : mx;
                }
                cnt[6] = mn;
                cnt[7] = mx;
            }
            __syncthreads();
            tick(4);
            m0 = need;
            kbmin = cnt[6];
            kbmax = cnt[7];
            __syncthreads();
        }
        /* the last row's least key */
        uint64_t best = kBeamNone;
        for (uint32_t q = (uint32_t)j; q < m0; q += kBeamThreads) best = S[q] < best ? S[q] : best;
        best = beam_min64(best, w64);
        if (j == 0) cnt[4] = BK::slot(best);
        __syncthreads();
    };
    /* the state of run-search row ii's path from the last row's least, through hist (thread 0) */
    auto walk = [&](int nr, int upto, int* out) {
        uint32_t q = cnt[4];
        for (int ii = nr - 1; ii >= upto; --ii) {
            const Hist e = hist[(size_t)ii * (size_t)M + q];
            if (out) out[ii] = (int)(e & 0xFFFFFu);
            if (ii == upto) return (int)(e & 0xFFFFFu);
            q = (uint32_t)(e >> 20);
        }
        return -1;
    };

    for (int64_t i = a.b0; i < a.b1; ++i) {
        for (int r = j; r < n; r += kBeamThreads) {
            xs[r] = a.sw ? a.w[(n0 + r) * K + i] * a.sw[n0 + r] : a.w[(n0 + r) * K + i];
            ss[r] = a.sw ? a.s[n0 + r] * a.sw[n0 + r] : a.s[n0 + r];
        }
        __syncthreads();
        /* the seam: the least free path over the run's last h rows then its first h, its state at the seam */
        search(2 * h, [&](int ii) { return ii < h ? n - h + ii : ii - h; }, -1, -1);
        tick(6);
        if (j == 0) path[0] = walk(2 * h, h - 1, nullptr);
        tick(5);
        __syncthreads();
        const int seam = path[0];
        __syncthreads();
        /* the run, from and to the seam's state */
        search(n, [](int ii) { return ii; }, seam, seam);
        tick(6);
        if (j == 0) (void)walk(n, 0, path);
        tick(5);
        __syncthreads();

        for (int r = j; r < n; r += kBeamThreads) {
            const uint32_t st = (uint32_t)path[r];
            const float v = beam_value(st, A, Bm);
            const float x0 = a.sw ? a.w[(n0 + r) * K + i] : xs[r];
            const float dq = v * (a.sw ? a.s[n0 + r] : ss[r]);
            a.codes[(n0 + r) * K + i] = (int32_t)(st & ((1u << kbits(r)) - 1u));
            a.w[(n0 + r) * K + i] = dq;
            if (a.u) {
                const float e = (x0 - dq) / a.u[i * K + i];
                a.err[(n0 + r) * 128 + (i - a.b0)] = e;
                es[r] = e;
            }
        }
        __syncthreads();
        if (a.u && i + 1 < a.b1) {
            const int cols = (int)(a.b1 - i - 1);
            const float* ur = a.u + i * K + i + 1;
            for (int x = j; x < n * cols; x += kBeamThreads) {
                const int r = x / cols, cc = x % cols;
                float* p = a.w + (n0 + r) * K + i + 1 + cc;
                *p = *p - es[r] * ur[cc];
            }
        }
        __syncthreads();
    }
    tick(6);
    if (a.prof && j == 0)
        for (int q = 0; q < kBeamPhases; ++q) atomicAdd(&a.prof[q], pacc[q]);
}

/* the LDS tcq_beam_block takes for runs of T rows: the narrow instance's paths, and both's boundary and the rest */
constexpr size_t beam_lds(int T, bool wide) {
    return (size_t)8 * ((wide ? 0 : kBeamMax) + kBeamBnd + 32) + (size_t)4 * (kBeamBins + 32 + 8) + (size_t)16 * T +
           (size_t)2 * T;
}

using BlockKernel = void (*)(TcqArgs);

/* The forms built, each the fastest of its sweep over groups a thread (M), lanes a group (SH), a
 * packed table and an occupancy target (R9700, a 96-run weight of 5120 columns): fewer threads a
 * run let more runs share a WGP, until the states a thread holds spill. 1024 threads at most, the
 * wide codes' groups split over lanes. The 2^10-state forms are the default sizing, for tests. */
struct Form { int L, k; BlockKernel plain, rb; int threads, nb; };
#define LQ_FORM(l, kb, m, sh, pack, wpe)                                                         \
    { l, kb, tcq_block<l, kb, m, sh, pack, wpe, false>, tcq_block<l, kb, m, sh, pack, wpe, true>,  \
      (1 << (l - kb)) * sh / m, 2 }
#define LQ_FORM1(l, kb, m, sh, pack, wpe)                                                        \
    { l, kb, tcq_block<l, kb, m, sh, pack, wpe, false, 1>,                                        \
      tcq_block<l, kb, m, sh, pack, wpe, true, 1>, (1 << (l - kb)) * sh / m, 1 }
const Form kForms[] = {
    LQ_FORM(10, 2, 1, 1, false, 1), LQ_FORM(10, 3, 2, 1, false, 1), LQ_FORM(10, 4, 1, 1, false, 1),
    LQ_FORM(10, 5, 1, 1, false, 1),
    LQ_FORM(12, 2, 4, 1, false, 16), LQ_FORM(12, 3, 2, 1, false, 1), LQ_FORM(12, 4, 1, 1, false, 1),
    LQ_FORM(12, 5, 1, 1, false, 1), LQ_FORM(12, 6, 1, 2, false, 1), LQ_FORM(12, 7, 1, 8, false, 1),
    LQ_FORM(14, 2, 8, 1, false, 12), LQ_FORM(14, 3, 4, 1, false, 12), LQ_FORM(14, 4, 2, 1, false, 12),
    LQ_FORM(14, 5, 1, 1, false, 12), LQ_FORM(14, 6, 1, 2, false, 12), LQ_FORM(14, 7, 1, 2, true, 1),
    /* 2^16 states: a run's two cost buffers fit the LDS from 4-bit codes up, one at 3 bits; 2^15
     * states at 2 bits in one; not yet swept */
    LQ_FORM1(15, 2, 8, 1, true, 1), LQ_FORM1(16, 3, 8, 1, true, 1), LQ_FORM(16, 4, 4, 1, true, 1), LQ_FORM(16, 5, 2, 1, true, 1), LQ_FORM(16, 6, 1, 1, true, 1),
    LQ_FORM(16, 7, 1, 2, true, 1), LQ_FORM(16, 8, 1, 4, true, 1),
};
#undef LQ_FORM
#undef LQ_FORM1
/* the beam: one kernel for every L and k (both arguments), and its wide instance for M > kBeamMax */
const Form kBeamForm = { 0, 0, tcq_beam_block<kBeamPer>, nullptr, kBeamThreads, 0 };
const Form kBeamFormWide = { 0, 0, tcq_beam_block<kBeamPerWide>, nullptr, kBeamThreads, 0 };

const Form* pick_form(int L, int k) {
    for (const Form& f : kForms)
        if (f.L == L && f.k == k) return &f;
    return nullptr;
}

std::string hip_fail(const char* what, hipError_t e) {
    return std::string(what) + ": " + hipGetErrorString(e);
}

#define LQ_HIP(x)                                                                                 \
    do {                                                                                          \
        const hipError_t e_ = (x);                                                                \
        if (e_ != hipSuccess) { *why = hip_fail(#x, e_); return RAD_E_DEVICE; }                   \
    } while (0)

/* A device allocation freed with its scope. */
/* Free lists of buffers by size: a device's (key: the device) and the pinned host's (key -1). hipFree and hipHostFree
 * wait for the device's kernels under the runtime's lock, which stalled every other thread's launches; a buffer is
 * kept and taken again by the next weight that fits it (the smallest that does). */
struct BufPool {
    std::mutex m;
    std::multimap<std::pair<int, size_t>, void*> free;
    std::map<int, size_t> held;                       /* bytes kept a key */
    static constexpr size_t kCap = (size_t)6 << 30;
    /* the smallest kept buffer of at least `bytes` (and at most twice that and a MiB), its size into *got */
    void* take(int key, size_t bytes, size_t* got) {
        std::lock_guard<std::mutex> lk(m);
        auto it = free.lower_bound({ key, bytes });
        if (it == free.end() || it->first.first != key || it->first.second > 2 * bytes + ((size_t)1 << 20))
            return nullptr;
        void* q = it->second;
        *got = it->first.second;
        held[key] -= it->first.second;
        free.erase(it);
        return q;
    }
    void give(int key, size_t bytes, void* q) {
        {
            std::lock_guard<std::mutex> lk(m);
            if (held[key] + bytes <= kCap) {
                free.emplace(std::make_pair(key, bytes), q);
                held[key] += bytes;
                return;
            }
        }
        if (key >= 0) (void)hipFree(q);
        else (void)hipHostFree(q);
    }
    /* every kept buffer of `key` freed (a card that ran out) */
    void purge(int key) {
        std::vector<void*> qs;
        {
            std::lock_guard<std::mutex> lk(m);
            for (auto it = free.lower_bound({ key, 0 }); it != free.end() && it->first.first == key;) {
                qs.push_back(it->second);
                it = free.erase(it);
            }
            held[key] = 0;
        }
        for (void* q : qs) (void)(key >= 0 ? hipFree(q) : hipHostFree(q));
    }
};
inline BufPool& buf_pool() {
    static BufPool* p = new BufPool;     /* never destroyed: the buffers outlive every weight */
    return *p;
}

/* A device allocation from the pool, back to it with its scope. */
template <typename T>
struct DevBuf {
    T* p = nullptr;
    size_t cap = 0;
    int dev = -1;
    DevBuf() = default;
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    ~DevBuf() { if (p) buf_pool().give(dev, cap, p); }
    hipError_t alloc(size_t n) {
        const size_t want = n * sizeof(T) + (n ? 0 : 1);
        hipError_t e = hipGetDevice(&dev);
        if (e != hipSuccess) return e;
        /* a pooled buffer of at most twice the size, else a new one of exactly it */
        if (void* q = buf_pool().take(dev, want, &cap)) {
            p = (T*)q;
            return hipSuccess;
        }
        cap = want;
        e = hipMalloc((void**)&p, want);
        if (e == hipErrorOutOfMemory) {               /* the pool held the card: empty it and try again */
            (void)hipGetLastError();
            buf_pool().purge(dev);
            e = hipMalloc((void**)&p, want);
        }
        if (e != hipSuccess) p = nullptr;
        return e;
    }
};

/* Page-locked host memory freed with its scope. Every copy goes through it: the runtime's own
 * staging for pageable memory gave wrong bytes under copies from several threads to two cards at
 * once (two weights each split over both). */
template <typename T>
struct HostBuf {
    T* p = nullptr;
    size_t cap = 0;
    HostBuf() = default;
    HostBuf(const HostBuf&) = delete;
    HostBuf& operator=(const HostBuf&) = delete;
    ~HostBuf() { if (p) buf_pool().give(-1, cap, p); }
    hipError_t alloc(size_t n) {
        const size_t want = n * sizeof(T) + (n ? 0 : 1);
        if (void* q = buf_pool().take(-1, want, &cap)) {
            p = (T*)q;
            return hipSuccess;
        }
        cap = want;
        hipError_t e = hipHostMalloc((void**)&p, want);
        if (e != hipSuccess) {
            (void)hipGetLastError();
            buf_pool().purge(-1);
            e = hipHostMalloc((void**)&p, want);
        }
        if (e != hipSuccess) p = nullptr;
        return e;
    }
};

/* `bytes` from host `src` to device `dst` (or back with `down`) through `bounce`, kBounce bytes of
 * pinned memory, a chunk at a time on stream `s`. */
constexpr size_t kBounce = (size_t)32 << 20;
hipError_t bounce_copy(void* dst, const void* src, size_t bytes, bool down, uint8_t* bounce,
                       hipStream_t s) {
    for (size_t off = 0; off < bytes; off += kBounce) {
        const size_t n = std::min(kBounce, bytes - off);
        hipError_t e;
        if (down) {
            e = hipMemcpyAsync(bounce, (const uint8_t*)src + off, n, hipMemcpyDeviceToHost, s);
            if (e == hipSuccess) e = hipStreamSynchronize(s);
            if (e != hipSuccess) return e;
            std::memcpy((uint8_t*)dst + off, bounce, n);
        } else {
            std::memcpy(bounce, (const uint8_t*)src + off, n);
            e = hipMemcpyAsync((uint8_t*)dst + off, bounce, n, hipMemcpyHostToDevice, s);
            if (e == hipSuccess) e = hipStreamSynchronize(s);
            if (e != hipSuccess) return e;
        }
    }
    return hipSuccess;
}

/* A weight's stream (s1 is s0: no stream waits on another's event) and its three events, from a per-card pool:
 * hipStreamCreate loads a code object for the new queue and waits on the card under the loader's lock, which stalled
 * every other thread; a set is made once a card and taken again by the next weight. */
struct StreamSet {
    hipStream_t s = nullptr;
    hipEvent_t  next = nullptr, down = nullptr, rest = nullptr;
};
struct StreamPool {
    std::mutex m;
    std::multimap<int, StreamSet*> free;
};
inline StreamPool& stream_pool() {
    static StreamPool* p = new StreamPool;
    return *p;
}
struct Streams {
    hipStream_t s0 = nullptr, s1 = nullptr;
    hipEvent_t  next = nullptr, down = nullptr, rest = nullptr;
    StreamSet*  set = nullptr;
    int         dev = -1;
    /* the current card's set: a kept one, or a new one */
    hipError_t take() {
        hipError_t e = hipGetDevice(&dev);
        if (e != hipSuccess) return e;
        {
            std::lock_guard<std::mutex> lk(stream_pool().m);
            auto it = stream_pool().free.find(dev);
            if (it != stream_pool().free.end()) {
                set = it->second;
                stream_pool().free.erase(it);
            }
        }
        if (!set) {
            set = new StreamSet;
            if ((e = hipStreamCreateWithFlags(&set->s, hipStreamNonBlocking)) != hipSuccess ||
                (e = hipEventCreateWithFlags(&set->next, hipEventDisableTiming)) != hipSuccess ||
                (e = hipEventCreateWithFlags(&set->down, hipEventDisableTiming)) != hipSuccess ||
                (e = hipEventCreateWithFlags(&set->rest, hipEventDisableTiming)) != hipSuccess)
                return e;                             /* the set stays with this weight (not pooled) */
        }
        s0 = s1 = set->s;
        next = set->next;
        down = set->down;
        rest = set->rest;
        return hipSuccess;
    }
    ~Streams() {
        if (!set || !s0) return;                    /* a set whose making failed is not pooled */
        (void)hipStreamSynchronize(s0);
        std::lock_guard<std::mutex> lk(stream_pool().m);
        stream_pool().free.emplace(dev, set);
    }
};

/* Rows [ra, rb) of the weight on card `dev`: ra and rb are multiples of tcq_rows (rb may be N). */
int run_rows(const Grid& g, const Form& f, float* w, int32_t* codes, Scales& scales, int64_t ra,
             int64_t rb, int64_t K, const float* u, bool dynamic, int dev, std::string* why) {
    LQ_HIP(hipSetDevice(dev));
    const int T = (int)g.tcq_rows, L = g.tcq_L, k = g.tcq_k;
    const int Q = 1 << (L - k), TH = f.threads;
    int lanes = 0;
    LQ_HIP(hipDeviceGetAttribute(&lanes, hipDeviceAttributeWarpSize, dev));
    if (lanes <= 0 || TH % lanes) {
        *why = "tcq=" + std::to_string(L) + " with " + std::to_string(k) + "-bit codes is " +
               std::to_string(TH) + " threads a run, not whole waves of " + std::to_string(lanes);
        return RAD_E_UNSUPPORTED;
    }
    const int64_t nl = rb - ra, runs = (nl + T - 1) / T, nb = (K + 127) / 128;
    const bool wide = g.tcq_beam > kBeamMax;
    const size_t lds = g.tcq_beam ? beam_lds(T, wide) : (size_t)(f.nb * Q + 5 * T + 64) * sizeof(float);

    DevBuf<float> dw, derr, du, dlut, ds, drt, dsw;
    DevBuf<int32_t> dcodes;
    DevBuf<uint8_t> dback;
    DevBuf<unsigned long long> dprof, ddedup;
    DevBuf<uint64_t> dgs;
    if (g.tcq_beam) {
        const size_t slots = (size_t)runs << (L - k);
        LQ_HIP(ddedup.alloc(slots));
        LQ_HIP(hipMemset(ddedup.p, 0xFF, slots * sizeof(unsigned long long)));
    }
    if (wide) LQ_HIP(dgs.alloc((size_t)runs * (size_t)kBeamMaxWide));
    const bool prof = g.tcq_beam && std::getenv("LQ_BEAM_PROF");
    if (prof) {
        LQ_HIP(dprof.alloc(kBeamPhases));
        LQ_HIP(hipMemset(dprof.p, 0, kBeamPhases * sizeof(unsigned long long)));
    }
    LQ_HIP(dw.alloc((size_t)(nl * K)));
    LQ_HIP(dcodes.alloc((size_t)(nl * K)));
    LQ_HIP(dlut.alloc(g.tcq_lut.size()));
    LQ_HIP(ds.alloc((size_t)(nl * nb)));
    if (g.tcq_rb) LQ_HIP(drt.alloc((size_t)(nl * nb)));
    LQ_HIP(dback.alloc(g.tcq_beam ? (size_t)runs * (size_t)T * (size_t)g.tcq_beam *
                                        (wide ? sizeof(uint64_t) : sizeof(uint32_t))
                                  : (size_t)runs * (size_t)T * (size_t)Q));
    if (u) {
        LQ_HIP(derr.alloc((size_t)(2 * nl * 128)));
        LQ_HIP(du.alloc((size_t)(K * K)));
    }
    Streams st;
    LQ_HIP(st.take());

    HostBuf<uint8_t> bounce;
    HostBuf<float> hs, hrt, hblk;
    LQ_HIP(bounce.alloc(kBounce));
    LQ_HIP(hs.alloc((size_t)(nl * nb)));
    if (g.tcq_rb) LQ_HIP(hrt.alloc((size_t)(nl * nb)));
    if (dynamic) LQ_HIP(hblk.alloc((size_t)nl * 128));
    LQ_HIP(bounce_copy(dw.p, w + ra * K, (size_t)(nl * K) * sizeof(float), false, bounce.p, st.s0));
    LQ_HIP(bounce_copy(dlut.p, g.tcq_lut.data(), g.tcq_lut.size() * sizeof(float), false,
                       bounce.p, st.s0));
    if (u)
        LQ_HIP(bounce_copy(du.p, u, (size_t)(K * K) * sizeof(float), false, bounce.p, st.s0));
    if (!g.tcq_sw.empty()) {
        LQ_HIP(dsw.alloc((size_t)nl));
        LQ_HIP(bounce_copy(dsw.p, g.tcq_sw.data() + ra, (size_t)nl * sizeof(float), false,
                           bounce.p, st.s0));
    }

    std::vector<float> dummy(g.tcq_rb ? 0 : (size_t)T);
    int64_t down_c0 = 0, down_c1 = 0;   /* the columns the last block's download holds */
    bool rest_pending = false;
    for (int64_t bi = 0; bi < nb; ++bi) {
        const int64_t b0 = bi * 128, b1 = std::min(K, b0 + 128);
        if (dynamic) {
            /* The block's columns as the card left them, then each row's scale from them. */
            if (bi > 0) {
                LQ_HIP(hipEventSynchronize(st.down));
                const int64_t wc = down_c1 - down_c0;
                for (int64_t r = 0; r < nl; ++r)
                    std::memcpy(w + (ra + r) * K + down_c0, hblk.p + r * 128,
                                (size_t)wc * sizeof(float));
            }
            gptq_tcq_dyn_scales(g, w, K, scales, ra, rb, b0, b1);
        }
        float* hsb = hs.p + bi * nl;
        float* hrb = g.tcq_rb ? hrt.p + bi * nl : nullptr;
        for (int64_t r = ra; r < rb; r += T) {
            const int64_t n = std::min(rb, r + T) - r;
            gptq_tcq_col_scales(g, scales, r, n, b0, hsb + (r - ra),
                                hrb ? hrb + (r - ra) : dummy.data());
        }
        LQ_HIP(hipMemcpyAsync(ds.p + bi * nl, hsb, (size_t)nl * sizeof(float),
                              hipMemcpyHostToDevice, st.s0));
        if (hrb)
            LQ_HIP(hipMemcpyAsync(drt.p + bi * nl, hrb, (size_t)nl * sizeof(float),
                                  hipMemcpyHostToDevice, st.s0));

        TcqArgs a{};
        a.w = dw.p;
        a.codes = dcodes.p;
        a.err = u ? derr.p + (bi & 1) * nl * 128 : nullptr;
        a.u = u ? du.p : nullptr;
        a.lut = dlut.p;
        a.s = ds.p + bi * nl;
        a.rt = hrb ? drt.p + bi * nl : nullptr;
        a.sw = g.tcq_sw.empty() ? nullptr : dsw.p;
        a.back = dback.p;
        a.K = K;
        a.nl = nl;
        a.b0 = b0;
        a.b1 = b1;
        a.T = T;
        a.x = g.tcq_x;
        a.fused = g.tcq_mad;
        a.hist = wide ? nullptr : (uint32_t*)dback.p;
        a.hist64 = wide ? (uint64_t*)dback.p : nullptr;
        a.gs = wide ? dgs.p : nullptr;
        a.L = L;
        a.kb = k;
        a.M = (int)g.tcq_beam;
        a.ma = g.tcq_a;
        a.mb = g.tcq_b;
        a.prof = prof ? dprof.p : nullptr;
        a.dedup = g.tcq_beam ? ddedup.p : nullptr;
        void* args[] = { &a };
        LQ_HIP(hipLaunchKernel((const void*)(hrb ? f.rb : f.plain), dim3((unsigned)runs),
                               dim3((unsigned)TH), args, lds, st.s0));
        if (!u || b1 >= K) continue;

        /* The tail: the next block's columns first, so the host can take them while the card
         * applies the rest. The rest of block bi and the next block's run touch different
         * columns; the next block's first part waits for it. */
        const int64_t c1 = std::min(K, b1 + 128);
        const dim3 tb((unsigned)((c1 - b1 + kTailCols - 1) / kTailCols),
                      (unsigned)((nl + kTailRows - 1) / kTailRows));
        if (rest_pending) LQ_HIP(hipStreamWaitEvent(st.s0, st.rest, 0));
        hipLaunchKernelGGL(tcq_tail, tb, dim3(kTailCols), 0, st.s0, dw.p, a.err, du.p, K, nl, b1,
                           c1, b0, (int)(b1 - b0));
        LQ_HIP(hipGetLastError());
        LQ_HIP(hipEventRecord(st.next, st.s0));
        LQ_HIP(hipStreamWaitEvent(st.s1, st.next, 0));
        if (dynamic) {
            LQ_HIP(hipMemcpy2DAsync(hblk.p, 128 * sizeof(float), dw.p + b1,
                                    (size_t)K * sizeof(float), (size_t)(c1 - b1) * sizeof(float),
                                    (size_t)nl, hipMemcpyDeviceToHost, st.s1));
            LQ_HIP(hipEventRecord(st.down, st.s1));
            down_c0 = b1;
            down_c1 = c1;
        }
        if (c1 < K) {
            const dim3 rbk((unsigned)((K - c1 + kTailCols - 1) / kTailCols),
                           (unsigned)((nl + kTailRows - 1) / kTailRows));
            hipLaunchKernelGGL(tcq_tail, rbk, dim3(kTailCols), 0, st.s1, dw.p, a.err, du.p, K, nl,
                               c1, K, b0, (int)(b1 - b0));
            LQ_HIP(hipGetLastError());
        }
        LQ_HIP(hipEventRecord(st.rest, st.s1));
        rest_pending = true;
    }
    LQ_HIP(hipStreamSynchronize(st.s1));
    LQ_HIP(hipStreamSynchronize(st.s0));
    if (prof) {
        unsigned long long t[kBeamPhases];
        LQ_HIP(hipMemcpy(t, dprof.p, sizeof t, hipMemcpyDeviceToHost));
        const double rows = (double)(t[7] ? t[7] : 1), ms = 1e-5;      /* wall_clock64: 100 MHz */
        std::fprintf(stderr, "libquant: beam profile, %lld runs, %.0f rows a run, %.2f histogram passes a row; "
                             "us a row: dedup %.2f first %.2f levels %.2f emit %.2f boundary %.2f walk %.2f update %.2f\n",
                     (long long)runs, rows / (double)runs, (double)t[8] / rows, t[0] * 1e3 * ms / rows,
                     t[1] * 1e3 * ms / rows, t[2] * 1e3 * ms / rows, t[3] * 1e3 * ms / rows, t[4] * 1e3 * ms / rows,
                     t[5] * 1e3 * ms / rows, t[6] * 1e3 * ms / rows);
    }
    LQ_HIP(bounce_copy(w + ra * K, dw.p, (size_t)(nl * K) * sizeof(float), true, bounce.p, st.s0));
    LQ_HIP(bounce_copy(codes + ra * K, dcodes.p, (size_t)(nl * K) * sizeof(int32_t), true,
                       bounce.p, st.s0));
    return RAD_OK;
}

}  /* namespace */

int gpu_set_devices(const int* ids, int n) {
    int count = 0;
    if (n > 0 && hipGetDeviceCount(&count) != hipSuccess) count = 0;
    for (int i = 0; i < n; ++i)
        if (ids[i] < 0 || ids[i] >= count) {
            std::fprintf(stderr, "libquant: card %d is not there (%d visible)\n", ids[i], count);
            return RAD_E_DEVICE;
        }
    devices().assign(ids, ids + (n > 0 ? n : 0));
    return RAD_OK;
}

bool gpu_enabled() { return !devices().empty(); }

int gptq_tcq_gpu(const Grid& g, float* w, int32_t* codes, Scales& scales, int64_t N, int64_t K,
                 const float* u, bool dynamic, std::string* why) {
    const Form* f = pick_form(g.tcq_L, g.tcq_k);
    const int64_t T = g.tcq_rows;
    if (g.tcq_beam) {
        const bool wide = g.tcq_beam > kBeamMax;
        if (g.tcq_beam > kBeamMaxWide || !g.tcq_mad || g.tcq_L > 20 || g.tcq_rb ||
            g.tcq_k + (g.tcq_x ? 1 : 0) > 8 || beam_lds((int)T, wide) > 65536) {
            *why = "the card's beam takes a computed code (tcq_code=mad) of at most 20 state bits and 8-bit codes, "
                   "no tcq_rb, tcq_beam <= " + std::to_string(kBeamMaxWide) + " and runs that fit its LDS";
            return RAD_E_UNSUPPORTED;
        }
        f = wide ? &kBeamFormWide : &kBeamForm;
    }
    if (!f) {
        *why = "the card has no trellis kernel for tcq=" + std::to_string(g.tcq_L) + " with " +
               std::to_string(g.tcq_k) + "-bit codes";
        return RAD_E_UNSUPPORTED;
    }
    const int Q = 1 << (g.tcq_L - g.tcq_k);
    if ((size_t)(f->nb * Q + 5 * T + 64) * sizeof(float) > 65536) {
        *why = "a run's working set does not fit the card's 64 KB of LDS (tcq_rows=" +
               std::to_string(T) + ")";
        return RAD_E_UNSUPPORTED;
    }
    if (N % T == 1) {
        *why = "a run of one row (rows " + std::to_string(N) + ", tcq_rows " + std::to_string(T) +
               ") has no seam";
        return RAD_E_UNSUPPORTED;
    }
    /* A 128-column block's scale is one per row (gptq_tcq_col_scales at the block's first
     * column stands for all its columns). */
    if (!(scales.bc % 128 == 0 || scales.bc >= K)) {
        *why = "the card takes scale groups of a multiple of 128 columns, not " +
               std::to_string(scales.bc);
        return RAD_E_UNSUPPORTED;
    }

    /* A weight of many runs is split across the cards; a small one goes whole to the next card
     * in turn, so weights quantised side by side spread over them. */
    const std::vector<int>& dv = devices();
    const int64_t runs = (N + T - 1) / T;
    std::vector<std::pair<int64_t, int64_t>> part;
    std::vector<int> on;
    if (dv.size() > 1 && runs >= 32) {
        for (size_t d = 0; d < dv.size(); ++d) {
            const int64_t a = runs * (int64_t)d / (int64_t)dv.size() * T;
            const int64_t b = std::min(N, runs * (int64_t)(d + 1) / (int64_t)dv.size() * T);
            if (b > a) { part.emplace_back(a, b); on.push_back(dv[d]); }
        }
    } else {
        /* the calling thread's own card: each thread takes the next card on its first weight, so the converter's
         * workers (three a card for large weights, one a thread for small) keep every card fed */
        static std::atomic<unsigned> next_card{0};
        thread_local int own = -1;
        if (own < 0) own = (int)(next_card.fetch_add(1, std::memory_order_relaxed) % dv.size());
        const size_t pick = (size_t)own % dv.size();
        part.emplace_back(0, N);
        on.push_back(dv[pick]);
    }
    std::vector<int> st(part.size(), RAD_OK);
    std::vector<std::string> wy(part.size());
    if (part.size() == 1) {
        st[0] = run_rows(g, *f, w, codes, scales, 0, N, K, u, dynamic, on[0], &wy[0]);
    } else {
        std::vector<std::thread> th;
        for (size_t d = 0; d < part.size(); ++d)
            th.emplace_back([&, d] {
                st[d] = run_rows(g, *f, w, codes, scales, part[d].first, part[d].second, K, u,
                                 dynamic, on[d], &wy[d]);
            });
        for (std::thread& t : th) t.join();
    }
    for (size_t d = 0; d < part.size(); ++d)
        if (st[d] != RAD_OK) {
            *why = "card " + std::to_string(on[d]) + ": " + wy[d];
            return st[d];
        }
    return RAD_OK;
}

}  /* namespace lq */
