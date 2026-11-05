// bench_4a4.hip -- step 1 of the A4 path (A4.md): the iu4 x iu4 prefill tile (exl3i_4a4.hip.h) alone, against the A8
// path's GEMM (exl3i_a8_gemm.hip, radiance's i8a8 tile with EXL3's store) at the board's trunk shapes, plus a check of
// every A4 output byte against an exact host emulation of the tile's arithmetic (its fold, bias flushes, epilogue
// order and store). Operands are synthetic (hashes of their index, so the host recomputes any of them): int4
// activations ~N(0, 3) clamped to +-7 with one f32 scale a (row, G inputs), int4 weights ~N(0, 3.3) clamped to -8..7,
// svh ~U(0.5, 1.5); the A8 GEMM gets int8 operands ~N(0, 37) (as real ones: the card's power cap makes the timing
// depend a little on the operands' bit activity). Usage:
//   bench_4a4 [--m 2048[,M...] | --sweep] [--shapes gate_up,down,...] [--variants a8,g64b8,...] [--reps 20]
//             [--csv FILE] [--check] [--check-only]
// --sweep: M 512 768 1024 1536 2048 3072 4096. --check: before the timing, every A4 variant's output against the
// emulation (two small shapes in full: M not a multiple of 128, a stacked seam; then six rows of each timed shape at
// the first M), and each variant's rel rms against the exact GEMM of the same int4 operands (in double).
// Variants (each a template instance of the tile; the name says G, fold, flush):
//   a8        exl3i_a8_gemm (A8, g128, RB 32 fold) on the int8 plane
//   g64b1     A4 g64, biased-int fold, bias flushed every group (two FMAs a slot a group)
//   g64b2/b4  A4 g64, biased-int fold, flushed every 2 / 4 groups
//   g64b8     A4 g64, biased-int fold, flushed every 8 groups (one FMA a slot a group; the A8 tile's RB form)
//   g64b1d, g64sd, g64cd   g64b1 / g64s / g64c with two sets of group sums (a stage's two groups), five waves a SIMD
//   g64s      A4 g64, biased sums, the bias subtracted (exact) before one FMA a slot
//   g64c      A4 g64, v_cvt_f32_i32 + FMA
//   g64i      A4 g64, integer scales (u_row x c, c 1..255): one v_mad_i32_i24 a slot a group
//   g128b4    A4 g128, biased-int fold flushed every 4 groups (reference: half the folds)
//   g128s     A4 g128, as g64s
//   none      A4, no fold at all (int32 over all of K): the tile's ceiling
#include <hip/hip_runtime.h>
#include "rad_types.h"
#include "exl3i_4a4.hip.h"
#include "exl3i_a8.h"
#include "exl3i_a8_dev.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#define HIPCHECK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { std::fprintf(stderr, "%s: %s\n", #x, hipGetErrorString(e_)); std::exit(2); } } while (0)

struct Shape { const char* name; int N, K; bool stacked; };
static const Shape SHAPES[] = {
    { "gate_up", 34816, 5120, true }, { "down", 5120, 17408, false }, { "gdn_qkv", 10240, 5120, false },
    { "gdn_z", 6144, 5120, false }, { "attn_qg", 12288, 5120, false }, { "attn_k", 1024, 5120, false },
    { "attn_v", 1024, 5120, false }, { "attn_o", 5120, 6144, false }, { "ssm_out", 5120, 6144, false },
};
static const float ST = 2.6f / 7.5f;   // the i4 grid's step (quantize/exl3-patches 0006)

// ---- the operands, as functions of their index (host and device) ------------------------------------------------
__host__ __device__ inline uint32_t hsh(uint64_t x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return (uint32_t)(x ^ (x >> 31));
}
__host__ __device__ inline int gauss_i(uint32_t h, int div, int lo, int hi) {   // sum of 4 bytes, sd ~148, / div
    const int x = (int)(h & 255u) + (int)((h >> 8) & 255u) + (int)((h >> 16) & 255u) + (int)(h >> 24) - 510;
    int q = (x >= 0 ? x + div / 2 : x - div / 2) / div;
    return q < lo ? lo : q > hi ? hi : q;
}
__host__ __device__ inline int qa_of(uint64_t mat, uint64_t m, uint64_t k, uint64_t M, uint64_t K) {
    return gauss_i(hsh(((mat * M + m) * K + k) ^ (1ull << 60)), 50, -7, 7);
}
__host__ __device__ inline int qw_of(uint64_t n, uint64_t k, uint64_t K) { return gauss_i(hsh((n * K + k) ^ (2ull << 60)), 45, -8, 7); }
__host__ __device__ inline float sa_of(uint64_t mat, uint64_t m, uint64_t g, uint64_t M, uint64_t ng) {
    return 1e-2f * (0.5f + (float)(hsh(((mat * M + m) * ng + g) ^ (3ull << 60)) & 1023u) / 1024.0f);
}
__host__ __device__ inline int ca_of(uint64_t mat, uint64_t m, uint64_t g, uint64_t M, uint64_t ng) {
    return 1 + (int)(hsh(((mat * M + m) * ng + g) ^ (4ull << 60)) % 255u);
}
static const float UA = 1e-4f;   // kFoldInt's row unit (every row the same here)

// byte offset of W[n][k] in the int4 plane (n chunk-local), its nibble k & 1
static inline int64_t i4plane_off(int64_t n, int64_t k, int64_t K) {
    const int64_t rt = n >> 4, ks = k >> 7;
    const int kk = (int)(k & 127), t = kk >> 5, hh = (kk >> 4) & 1, j = (kk & 15) >> 1, lane = (int)(n & 15) + 16 * hh;
    return (rt * (K >> 7) + ks) * 1024 + lane * 32 + 8 * t + j;
}

__global__ void fill_plane4(uint8_t* W, int64_t N, int64_t K) {
    const int64_t o = (int64_t)blockIdx.x * blockDim.x + threadIdx.x, nst = K / 128;
    if (o >= N * K / 2) return;
    const int64_t rt = o / (nst * 1024), rem = o % (nst * 1024), ks = rem / 1024, r2 = rem % 1024;
    const int lane = (int)(r2 / 32), b = (int)(r2 % 32), t = b / 8, j = b % 8;
    const int64_t n = 16 * rt + (lane & 15), k = 128 * ks + 32 * t + 16 * (lane >> 4) + 2 * j;
    W[o] = (uint8_t)((qw_of(n, k, K) & 15) | (qw_of(n, k + 1, K) & 15) << 4);
}
__global__ void fill_act4(uint8_t* A, int64_t mats, int64_t M, int64_t K) {
    const int64_t o = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (o >= mats * M * K / 2) return;
    const int64_t row = o / (K / 2), b = o % (K / 2), mat = row / M, m = row % M;
    A[o] = (uint8_t)((qa_of(mat, m, 2 * b, M, K) & 15) | (qa_of(mat, m, 2 * b + 1, M, K) & 15) << 4);
}
__global__ void fill_scales(float* S, int* C, int64_t mats, int64_t M, int64_t ng) {
    const int64_t o = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (o >= mats * M * ng) return;
    const int64_t g = o % ng, row = o / ng, mat = row / M, m = row % M;
    S[o] = sa_of(mat, m, g, M, ng);
    C[o] = ca_of(mat, m, g, M, ng);
}
__global__ void fill_i8(uint8_t* p, int64_t n, uint64_t salt) {   // int8 ~N(0, 37): real A8 operands' spread (the power draw)
    const int64_t o = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (o < n) p[o] = (uint8_t)(int8_t)gauss_i(hsh((uint64_t)o ^ salt), 4, -127, 127);
}
__global__ void fill_f32(float* p, int64_t n, float v) {
    const int64_t o = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (o < n) p[o] = v;
}
template <class F, class... A>
static void launch1d(F f, int64_t n, A... a) {
    hipLaunchKernelGGL(f, dim3((unsigned)((n + 255) / 256)), dim3(256), 0, 0, a...);
    HIPCHECK(hipGetLastError());
}

// ---- the A4 kernels -----------------------------------------------------------------------------------------------
template <uint32_t G, int FOLD, uint32_t RBF>
__global__ __launch_bounds__(exl3i_8a8::kPWaves * exl3i_8a8::kWave) __attribute__((amdgpu_waves_per_eu(6, 6)))
void a4_kernel(exl3i_4a4::Tile p) {
    exl3i_4a4::exl3_4a4_body<G, FOLD, RBF>(p);
}
template <uint32_t G, int FOLD, uint32_t RBF>   // two sets of group sums, at five waves a SIMD (their registers)
__global__ __launch_bounds__(exl3i_8a8::kPWaves * exl3i_8a8::kWave) __attribute__((amdgpu_waves_per_eu(5, 5)))
void a4_kernel_db(exl3i_4a4::Tile p) {
    exl3i_4a4::exl3_4a4_body<G, FOLD, RBF, 2>(p);
}

struct Variant { const char* name; uint32_t G; int fold; uint32_t rbf; const void* fn; };
static const Variant VARIANTS[] = {
    { "a8", 128, -1, 0, nullptr },
    { "g64b1", 64, exl3i_4a4::kFoldBias, 1, (const void*)a4_kernel<64, exl3i_4a4::kFoldBias, 1> },
    { "g64b2", 64, exl3i_4a4::kFoldBias, 2, (const void*)a4_kernel<64, exl3i_4a4::kFoldBias, 2> },
    { "g64b4", 64, exl3i_4a4::kFoldBias, 4, (const void*)a4_kernel<64, exl3i_4a4::kFoldBias, 4> },
    { "g64b8", 64, exl3i_4a4::kFoldBias, 8, (const void*)a4_kernel<64, exl3i_4a4::kFoldBias, 8> },
    { "g64b1d", 64, exl3i_4a4::kFoldBias, 1, (const void*)a4_kernel_db<64, exl3i_4a4::kFoldBias, 1> },
    { "g64sd", 64, exl3i_4a4::kFoldSub, 1, (const void*)a4_kernel_db<64, exl3i_4a4::kFoldSub, 1> },
    { "g64cd", 64, exl3i_4a4::kFoldCvt, 1, (const void*)a4_kernel_db<64, exl3i_4a4::kFoldCvt, 1> },
    { "g64s", 64, exl3i_4a4::kFoldSub, 1, (const void*)a4_kernel<64, exl3i_4a4::kFoldSub, 1> },
    { "g64c", 64, exl3i_4a4::kFoldCvt, 1, (const void*)a4_kernel<64, exl3i_4a4::kFoldCvt, 1> },
    { "g64i", 64, exl3i_4a4::kFoldInt, 1, (const void*)a4_kernel<64, exl3i_4a4::kFoldInt, 1> },
    { "g128b4", 128, exl3i_4a4::kFoldBias, 4, (const void*)a4_kernel<128, exl3i_4a4::kFoldBias, 4> },
    { "g128s", 128, exl3i_4a4::kFoldSub, 1, (const void*)a4_kernel<128, exl3i_4a4::kFoldSub, 1> },
    { "none", 64, exl3i_4a4::kFoldNone, 1, (const void*)a4_kernel<64, exl3i_4a4::kFoldNone, 1> },
};

// ---- device buffers of one shape ------------------------------------------------------------------------------------
struct Dev {
    int64_t M = 0, N = 0, K = 0, mats = 1;
    uint8_t *A4 = nullptr, *W4 = nullptr, *A8 = nullptr, *W8 = nullptr;
    float *S64 = nullptr, *S128 = nullptr, *R64 = nullptr, *R128 = nullptr, *Ri = nullptr, *U = nullptr, *S8 = nullptr;
    int *C64 = nullptr, *C128 = nullptr;
    uint16_t* svh = nullptr;
    void* y = nullptr;
};

// R[mat][m] = sum over groups of scale x (sum of the group's int4 values), f32 in group order (the quantiser's term)
static float r_of(int64_t mat, int64_t m, int64_t M, int64_t K, uint32_t G, bool ints) {
    const int64_t ng = K / G;
    float r = 0.0f;
    for (int64_t g = 0; g < ng; ++g) {
        int s = 0;
        for (int64_t k = g * G; k < (g + 1) * G; ++k) s += qa_of(mat, m, k, M, K);
        const float as = ints ? UA * (float)ca_of(mat, m, g, M, ng) : sa_of(mat, m, g, M, ng);
        r += as * (float)s;
    }
    return r;
}

static Dev make_dev(int64_t M, int64_t N, int64_t K, bool stacked, bool want_a8) {
    Dev d;
    d.M = M; d.N = N; d.K = K; d.mats = stacked ? 2 : 1;
    const int64_t mats = d.mats;
    HIPCHECK(hipMalloc(&d.A4, mats * M * K / 2));
    HIPCHECK(hipMalloc(&d.W4, N * K / 2));
    launch1d(fill_act4, mats * M * K / 2, d.A4, mats, M, K);
    launch1d(fill_plane4, N * K / 2, d.W4, N, K);
    for (uint32_t G : { 64u, 128u }) {
        float*& S = G == 64 ? d.S64 : d.S128;
        int*& C = G == 64 ? d.C64 : d.C128;
        HIPCHECK(hipMalloc(&S, mats * M * (K / G) * 4));
        HIPCHECK(hipMalloc(&C, mats * M * (K / G) * 4));
        launch1d(fill_scales, mats * M * (K / G), S, C, mats, M, K / G);
    }
    std::vector<float> r64((size_t)(mats * M)), r128((size_t)(mats * M)), ri((size_t)(mats * M));
    for (int64_t mat = 0; mat < mats; ++mat)
        for (int64_t m = 0; m < M; ++m) {
            r64[(size_t)(mat * M + m)] = r_of(mat, m, M, K, 64, false);
            r128[(size_t)(mat * M + m)] = r_of(mat, m, M, K, 128, false);
            ri[(size_t)(mat * M + m)] = r_of(mat, m, M, K, 64, true);
        }
    for (auto pr : { std::make_pair(&d.R64, &r64), std::make_pair(&d.R128, &r128), std::make_pair(&d.Ri, &ri) }) {
        HIPCHECK(hipMalloc(pr.first, mats * M * 4));
        HIPCHECK(hipMemcpy(*pr.first, pr.second->data(), mats * M * 4, hipMemcpyHostToDevice));
    }
    HIPCHECK(hipMalloc(&d.U, mats * M * 4));
    launch1d(fill_f32, mats * M, d.U, mats * M, UA);
    std::vector<uint16_t> sv((size_t)N);
    for (int64_t n = 0; n < N; ++n) {
        const _Float16 h = (_Float16)(0.5f + (float)(hsh((uint64_t)n ^ (5ull << 60)) & 1023u) / 1024.0f);
        std::memcpy(&sv[(size_t)n], &h, 2);
    }
    HIPCHECK(hipMalloc(&d.svh, N * 2));
    HIPCHECK(hipMemcpy(d.svh, sv.data(), N * 2, hipMemcpyHostToDevice));
    HIPCHECK(hipMalloc(&d.y, M * N * 2));
    if (want_a8) {
        HIPCHECK(hipMalloc(&d.A8, mats * M * K));
        HIPCHECK(hipMalloc(&d.W8, N * K));
        HIPCHECK(hipMalloc(&d.S8, mats * M * (K / 128) * 4));
        launch1d(fill_i8, mats * M * K, d.A8, mats * M * K, 7ull << 60);
        launch1d(fill_i8, N * K, d.W8, N * K, 8ull << 60);
        launch1d(fill_f32, mats * M * (K / 128), d.S8, mats * M * (K / 128), 1e-3f);
    }
    HIPCHECK(hipDeviceSynchronize());
    return d;
}
static void free_dev(Dev& d) {
    for (void* p : { (void*)d.A4, (void*)d.W4, (void*)d.A8, (void*)d.W8, (void*)d.S64, (void*)d.S128, (void*)d.R64,
                     (void*)d.R128, (void*)d.Ri, (void*)d.U, (void*)d.S8, (void*)d.C64, (void*)d.C128, (void*)d.svh, d.y })
        if (p) HIPCHECK(hipFree(p));
    d = Dev();
}

// launch one variant over rows [0, M) of d (M <= d.M); the whole weight is one chunk
static int run(const Variant& v, const Dev& d, int64_t M) {
    if (v.fold < 0) {
        Exl3iA8Args a{};
        a.svh = d.svh; a.y = d.y; a.aq = (int8_t*)d.A8; a.sa = d.S8; a.wq = (int8_t*)d.W8;
        a.y_pitch = d.N; a.M = (int32_t)M; a.N = (int32_t)d.N; a.K = (int32_t)d.K; a.group = 128; a.mats = (int32_t)d.mats;
        a.y_dt = 0; a.c0 = 0; a.nc = (int32_t)d.N;
        return exl3i_a8_gemm(&a, nullptr);
    }
    exl3i_4a4::Tile p{};
    p.A = d.A4;
    p.Sa = v.fold == exl3i_4a4::kFoldInt ? (const float*)(v.G == 64 ? d.C64 : d.C128) : (v.G == 64 ? d.S64 : d.S128);
    p.Ua = d.U;
    p.Ra = v.fold == exl3i_4a4::kFoldInt ? d.Ri : (v.G == 64 ? d.R64 : d.R128);
    p.W = d.W4; p.svh = d.svh; p.y = d.y;
    p.M = (uint32_t)M; p.K = (uint32_t)d.K; p.N = (uint32_t)d.N; p.c0 = 0; p.mats = (uint32_t)d.mats;
    p.y_pitch = (uint32_t)d.N; p.y_dt = 0;
    p.C = ST * 0.08838834764831845f;
    // a launch's rows are its own: the activation planes are [mats][d.M][K / 2], so a smaller M reads planes laid out
    // at d.M rows -- fine for timing (mat 1's rows start at d.M); the check always runs at M = d.M
    void* args[] = { &p };
    const dim3 grid((unsigned)((M + 127) / 128), (unsigned)(d.N / 128));
    return hipLaunchKernel(v.fn, grid, dim3(256), args, 0, nullptr) == hipSuccess ? 0 : -1;
}

struct Stat { double med = 0, min = 0; int rc = 0; };
template <class F>
static Stat time_it(F&& f, int reps) {
    hipEvent_t a, b;
    HIPCHECK(hipEventCreate(&a)); HIPCHECK(hipEventCreate(&b));
    Stat s;
    for (int i = 0; i < 3; ++i) s.rc |= f();
    HIPCHECK(hipDeviceSynchronize());
    std::vector<double> t;
    for (int i = 0; i < reps; ++i) {
        HIPCHECK(hipEventRecord(a, 0));
        s.rc |= f();
        HIPCHECK(hipEventRecord(b, 0));
        HIPCHECK(hipEventSynchronize(b));
        float ms; HIPCHECK(hipEventElapsedTime(&ms, a, b));
        t.push_back(ms * 1000.0);
    }
    std::sort(t.begin(), t.end());
    s.med = t[t.size() / 2]; s.min = t[0];
    HIPCHECK(hipEventDestroy(a)); HIPCHECK(hipEventDestroy(b));
    return s;
}

// ---- the host emulation of one output row of a variant (the device's f32 arithmetic, op for op) ------------------
#pragma clang fp contract(off)
static uint16_t bf16_rne(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
static float bf16_f(uint16_t h) {
    const uint32_t u = (uint32_t)h << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
static float f16_f(uint16_t h) { _Float16 x; std::memcpy(&x, &h, 2); return (float)x; }

// One row m of d at every output column: the bf16 bytes the tile stores (out) and, in double, the exact
// st x svh x (x . (q + 1/2)) of the same operands (ex). sums: the row's int group sums [N][K / 64] (shared by variants).
static void row_sums(const Dev& d, int64_t m, std::vector<int>& sums) {
    const int64_t N = d.N, K = d.K, M = d.M, ng = K / 64;
    sums.assign((size_t)(N * ng), 0);
    std::vector<int> qa0((size_t)K), qa1((size_t)K);
    for (int64_t k = 0; k < K; ++k) { qa0[(size_t)k] = qa_of(0, m, k, M, K); qa1[(size_t)k] = d.mats == 2 ? qa_of(1, m, k, M, K) : 0; }
    for (int64_t n = 0; n < N; ++n) {
        const std::vector<int>& qa = (d.mats == 2 && n >= N / 2) ? qa1 : qa0;
        for (int64_t g = 0; g < ng; ++g) {
            int s = 0;
            for (int64_t k = g * 64; k < g * 64 + 64; ++k) s += qa[(size_t)k] * qw_of(n, k, K);
            sums[(size_t)(n * ng + g)] = s;
        }
    }
}
static void emulate_row(const Variant& v, const Dev& d, int64_t m, const std::vector<int>& sums, const std::vector<uint16_t>& sv,
                        std::vector<uint16_t>& out, std::vector<double>& ex) {
    const int64_t N = d.N, K = d.K, M = d.M, ng64 = K / 64, G = v.G, ng = K / G, per = G / 64;
    const bool ints = v.fold == exl3i_4a4::kFoldInt;
    const float B = 12582912.0f, C = ST * 0.08838834764831845f;
    out.assign((size_t)N, 0);
    ex.assign((size_t)N, 0.0);
    for (int64_t n0 = 0; n0 < N; n0 += 128) {
        const int64_t mat = (d.mats == 2 && n0 >= N / 2) ? 1 : 0;
        std::vector<float> as((size_t)ng);
        std::vector<int> cs((size_t)ng);
        for (int64_t g = 0; g < ng; ++g) {
            as[(size_t)g] = ints ? UA * (float)ca_of(mat, m, g, M, ng) : sa_of(mat, m, g, M, ng);
            cs[(size_t)g] = ca_of(mat, m, g, M, ng);
        }
        const float R = r_of(mat, m, M, K, (uint32_t)G, ints);
        float val[128];
        double vex[128];
        for (int64_t nl = 0; nl < 128; ++nl) {
            const int* s64 = &sums[(size_t)((n0 + nl) * ng64)];
            float o = 0.0f, corr = 0.0f;
            int oi = 0;
            double e = 0.0;
            for (int64_t g = 0; g < ng; ++g) {
                int s = 0;
                for (int64_t q = 0; q < per; ++q) s += s64[g * per + q];
                e += (double)as[(size_t)g] * (double)s;
                if (v.fold == exl3i_4a4::kFoldBias) {
                    if (g % v.rbf == 0 && g) { o = std::fmaf(-B, corr, o); corr = 0.0f; }
                    corr += as[(size_t)g];
                    o = std::fmaf(B + (float)s, as[(size_t)g], o);   // B + s: the biased int's float, exact
                } else if (v.fold == exl3i_4a4::kFoldCvt || v.fold == exl3i_4a4::kFoldSub) {   // (B + s) - B = s exactly
                    o = std::fmaf((float)s, as[(size_t)g], o);
                } else {
                    oi += s * cs[(size_t)g];
                }
            }
            if (v.fold == exl3i_4a4::kFoldBias) o = std::fmaf(-B, corr, o);
            if (ints) o = (float)oi * UA;
            val[nl] = o;
            vex[nl] = e + 0.5 * (double)R;   // the half step, exactly: R is the quantiser's f32 value
        }
        // the epilogue: slot index nl = 32 ww + 16 i + 8 h + t
        auto at = [&](int ww, int i, int h, int t) -> float& { return val[32 * ww + 16 * i + 8 * h + t]; };
        for (int ww = 0; ww < 4; ++ww)
            for (int i = 0; i < 2; ++i)
                for (int h = 0; h < 2; ++h)
                    for (int s = 1; s < 8; s <<= 1)
                        for (int t = 0; t < 8; ++t)
                            if (!(t & s)) {
                                const float a = at(ww, i, h, t), b = at(ww, i, h, t + s);
                                at(ww, i, h, t) = a + b;
                                at(ww, i, h, t + s) = a - b;
                            }
        for (int ww = 0; ww < 4; ++ww)
            for (int i = 0; i < 2; ++i)
                for (int t = 0; t < 8; ++t) {
                    const float lo = at(ww, i, 0, t), hi = at(ww, i, 1, t);
                    at(ww, i, 0, t) = std::fmaf(lo, 1.0f, hi);
                    at(ww, i, 1, t) = std::fmaf(hi, -1.0f, lo);
                }
        for (int ww = 0; ww < 4; ++ww)
            for (int h = 0; h < 2; ++h)
                for (int t = 0; t < 8; ++t) {
                    const float a = at(ww, 0, h, t), b = at(ww, 1, h, t);
                    at(ww, 0, h, t) = a + b;
                    at(ww, 1, h, t) = a - b;
                }
        float res[128];
        for (int ww = 0; ww < 4; ++ww)
            for (int i = 0; i < 2; ++i)
                for (int h = 0; h < 2; ++h)
                    for (int t = 0; t < 8; ++t) {
                        float r = 0.0f;
                        for (int w2 = 0; w2 < 4; ++w2) {
                            const float sg = (__builtin_popcount(ww & w2) & 1) ? -1.0f : 1.0f;
                            r = std::fmaf(sg, at(w2, i, h, t), r);
                        }
                        res[32 * ww + 16 * i + 8 * h + t] = r;
                    }
        res[0] = std::fmaf(64.0f, R, res[0]);
        for (int64_t nl = 0; nl < 128; ++nl) {
            const float sv1 = f16_f(sv[(size_t)(n0 + nl)]);
            out[(size_t)(n0 + nl)] = bf16_rne((res[nl] * C) * sv1);
            double h = 0.0;
            for (int64_t q = 0; q < 128; ++q) h += ((__builtin_popcountll(nl & q) & 1) ? -1.0 : 1.0) * vex[q];
            ex[(size_t)(n0 + nl)] = h * (double)ST * 0.08838834764831845 * (double)sv1;
        }
    }
}
#pragma clang fp contract(on)

// every A4 variant (but none) at rows `rows` of d: bytes vs the emulation, rel rms vs the exact GEMM
static int check(const Dev& d, const std::vector<int64_t>& rows, const char* tag, const std::string& vlist) {
    int fails = 0;
    std::vector<uint16_t> sv((size_t)d.N), dev((size_t)d.N), em;
    std::vector<double> ex;
    HIPCHECK(hipMemcpy(sv.data(), d.svh, d.N * 2, hipMemcpyDeviceToHost));
    std::vector<std::vector<int>> sums(rows.size());
    for (size_t r = 0; r < rows.size(); ++r) row_sums(d, rows[r], sums[r]);
    for (const Variant& v : VARIANTS) {
        if (v.fold < 0 || v.fold == exl3i_4a4::kFoldNone) continue;
        if (!vlist.empty() && ("," + vlist + ",").find(std::string(",") + v.name + ",") == std::string::npos) continue;
        HIPCHECK(hipMemset(d.y, 0xFF, d.M * d.N * 2));
        if (run(v, d, d.M)) { std::printf("  %-8s %s: launch failed\n", v.name, tag); ++fails; continue; }
        HIPCHECK(hipDeviceSynchronize());
        int64_t bad = 0, n_all = 0;
        double e2 = 0, s2 = 0, eb2 = 0;
        for (size_t r = 0; r < rows.size(); ++r) {
            HIPCHECK(hipMemcpy(dev.data(), (uint16_t*)d.y + rows[r] * d.N, d.N * 2, hipMemcpyDeviceToHost));
            emulate_row(v, d, rows[r], sums[r], sv, em, ex);
            for (int64_t n = 0; n < d.N; ++n) {
                bad += dev[(size_t)n] != em[(size_t)n];
                const double y = bf16_f(dev[(size_t)n]);
                e2 += (y - ex[(size_t)n]) * (y - ex[(size_t)n]);
                s2 += ex[(size_t)n] * ex[(size_t)n];
                const double yb = (double)bf16_f(bf16_rne((float)ex[(size_t)n]));   // the exact value's own bf16 rounding
                eb2 += (yb - ex[(size_t)n]) * (yb - ex[(size_t)n]);
                ++n_all;
            }
        }
        std::printf("  %-8s %-22s %8lld values, %6lld bytes differ from the emulation; rel rms vs exact %.3e (bf16 alone %.3e)  %s\n",
                    v.name, tag, (long long)n_all, (long long)bad, std::sqrt(e2 / s2), std::sqrt(eb2 / s2), bad ? "FAIL" : "ok");
        fails += bad != 0 || n_all == 0;
    }
    return fails;
}

int main(int argc, char** argv) {
    std::string shapes = "gate_up,down,gdn_qkv,gdn_z,attn_qg,attn_k,attn_v,attn_o,ssm_out", vlist = "", csvp = "";
    int reps = 20;
    bool do_check = false, check_only = false;
    std::vector<int> Ms = { 2048 };
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto val = [&]() { if (i + 1 >= argc) { std::fprintf(stderr, "%s wants a value\n", a.c_str()); std::exit(2); } return std::string(argv[++i]); };
        if (a == "--reps") reps = std::atoi(val().c_str());
        else if (a == "--shapes") shapes = val();
        else if (a == "--variants") vlist = val();
        else if (a == "--csv") csvp = val();
        else if (a == "--check") do_check = true;
        else if (a == "--check-only") do_check = check_only = true;
        else if (a == "--m") {
            const std::string v = val();
            Ms.clear();
            for (size_t p = 0; p <= v.size();) {
                size_t q = v.find(',', p);
                if (q == std::string::npos) q = v.size();
                Ms.push_back(std::atoi(v.substr(p, q - p).c_str()));
                p = q + 1;
            }
        } else if (a == "--sweep") Ms = { 512, 768, 1024, 1536, 2048, 3072, 4096 };
        else { std::fprintf(stderr, "unknown %s\n", a.c_str()); return 2; }
    }
    auto has = [](const std::string& list, const char* x) { return list.empty() || ("," + list + ",").find(std::string(",") + x + ",") != std::string::npos; };
    hipDeviceProp_t prop;
    HIPCHECK(hipGetDeviceProperties(&prop, 0));
    std::printf("bench_4a4: device %s %s; a8 = exl3i_a8_gemm (g128), A4 variants = exl3i_4a4.hip.h; y bf16; %d reps\n",
                prop.name, prop.gcnArchName, reps);
    int fails = 0;
    if (do_check) {
        std::printf("check: every byte against the host emulation\n");
        struct Small { int64_t M, N, K; bool st; };
        for (const Small& s : { Small{ 200, 512, 1024, true }, Small{ 640, 384, 2560, false } }) {
            Dev d = make_dev(s.M, s.N, s.K, s.st, false);
            std::vector<int64_t> rows;
            for (int64_t m = 0; m < s.M; ++m) rows.push_back(m);
            char tag[64];
            std::snprintf(tag, sizeof tag, "M%lld N%lld K%lld%s", (long long)s.M, (long long)s.N, (long long)s.K, s.st ? " st" : "");
            fails += check(d, rows, tag, vlist);
            free_dev(d);
        }
    }
    FILE* csv = csvp.empty() ? nullptr : std::fopen(csvp.c_str(), "w");
    if (csv) std::fprintf(csv, "shape,N,K,M,variant,us_median,us_min,tops,vs_a8,rc\n");
    std::map<std::string, std::map<int, std::map<std::string, double>>> T;
    const int Mmax = *std::max_element(Ms.begin(), Ms.end());
    for (const Shape& s : SHAPES) {
        if (!has(shapes, s.name)) continue;
        Dev d = make_dev(Mmax, s.N, s.K, s.stacked, true);
        if (do_check) {
            const std::vector<int64_t> rows = { 0, 1, 127, 205, Mmax / 2 + 5, Mmax - 1 };
            char tag[64];
            std::snprintf(tag, sizeof tag, "%s M%d 6 rows", s.name, Mmax);
            fails += check(d, rows, tag, vlist);
        }
        if (check_only) { free_dev(d); continue; }
        for (int M : Ms) {
            const double ops = 2.0 * M * s.N * s.K;
            double a8 = 0;
            for (const Variant& v : VARIANTS) {
                if (!has(vlist, v.name)) continue;
                const Stat st = time_it([&]() { return run(v, d, M); }, reps);
                if (v.fold < 0) a8 = st.med;
                const double tops = ops / (st.med * 1e-6) / 1e12;
                std::printf("%-8s %6d %6d %5d  %-7s %9.1f %9.1f us %7.1f TOPS  x%.2f vs a8%s\n", s.name, s.N, s.K, M, v.name, st.med,
                            st.min, tops, a8 > 0 ? a8 / st.med : 0.0, st.rc ? "  (launch failed)" : "");
                if (csv) std::fprintf(csv, "%s,%d,%d,%d,%s,%.2f,%.2f,%.1f,%.3f,%d\n", s.name, s.N, s.K, M, v.name, st.med, st.min, tops,
                                      a8 > 0 ? a8 / st.med : 0.0, st.rc);
                T[v.name][M][s.name] = st.med;
            }
        }
        free_dev(d);
    }
    // the decoder layer (gdn: gdn_qkv, gdn_z, ssm_out, gate_up, down; attention: attn_qg, attn_k, attn_v, attn_o, gate_up,
    // down; 48 : 16), where every shape was timed
    const char* gdn[] = { "gdn_qkv", "gdn_z", "ssm_out", "gate_up", "down" };
    const char* att[] = { "attn_qg", "attn_k", "attn_v", "attn_o", "gate_up", "down" };
    for (auto& vt : T)
        for (auto& mt : vt.second) {
            double g = 0, a = 0;
            bool all = true;
            for (const char* n : gdn) { auto it = mt.second.find(n); if (it == mt.second.end()) all = false; else g += it->second; }
            for (const char* n : att) { auto it = mt.second.find(n); if (it == mt.second.end()) all = false; else a += it->second; }
            if (all) std::printf("layer M %5d %-7s: GDN %8.1f us, attention %8.1f us, mean (48 : 16) %8.1f us\n", mt.first, vt.first.c_str(), g, a, (48 * g + 16 * a) / 64);
        }
    if (csv) std::fclose(csv);
    if (do_check) std::printf("check: %s (%d failing)\n", fails ? "FAIL" : "PASS", fails);
    return fails ? 1 : 0;
}
