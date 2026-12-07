/* r2d_tile64.h -- the 64 x 64 output tile both bf16 GEMMs in libr2d are built on.
 *
 *   y[M, N] = a[M, K] @ b[N, K]^T, f32 accumulation in ascending k, one narrowing per output
 *
 * 128 threads = 4 waves. Block tile 64 x 64, wave tile 32 x 32 (wave w: 32 rows at w>>1, 32
 * columns at w&1). Inside a wave the lanes are 8 rows x 4 columns, and a lane holds 4 rows
 * (lr + 8i) by 8 columns (lc + 4j) of that quarter: 32 f32 accumulators. Every output is owned by
 * one lane for the whole K, so the accumulation is a serial chain in ascending k -- libref's
 * definition -- with no cross-lane reduction anywhere.
 *
 * The stage stride is 20 dwords: 16 dwords of 32 bf16 plus 4 of padding. Rows land on banks
 * 20*i apart, whose low five bits are distinct for the 8 rows a lane group reads, so neither the
 * activation nor the weight fetch replays.
 *
 * A K tail stages zeros, and a zero product added to the chain is exact, so K need not be a
 * multiple of the tile.
 *
 * `Ep` is the store: `uint16_t ep(int m, int n, float acc)` returns the bf16 the output holds, so
 * gemm_nt's store (one narrowing) and gemm_nt_bias's (bias, activation, residual, each rounded as
 * a separate tensor would be) are the same kernel over one arithmetic core. It runs in the thread
 * that owns the element, which is what lets a residual be the output's own memory.
 */
#ifndef R2D_TILE64_H
#define R2D_TILE64_H

#include "r2d_common.h"

namespace r2d {

constexpr int kTileThreads = 128;
constexpr int kTileKC        = 32;          /* bf16 per K stage */
constexpr int kTilePad       = kTileKC / 2 + 4;
constexpr int kTileTM        = 64;
constexpr int kTileTN        = 64;

template <bool ALIGNED16, class Ep>
__global__ __launch_bounds__(kTileThreads) R2D_WAVES(2) void tile64_kernel(
    const uint16_t* __restrict__ A, const uint16_t* __restrict__ B,
    uint16_t* __restrict__ Y, int M, int N, int K, int a_ld, int b_ld, int y_ld, Ep ep) {
    __shared__ __align__(16) uint32_t sA[kTileTM][kTilePad];
    __shared__ __align__(16) uint32_t sB[kTileTN][kTilePad];

    const int tid  = (int)threadIdx.x;
    const int lane = tid & (kWave - 1);
    const int wave = tid / kWave;
    const int lr   = lane & 7;                  /* 0..7  -- 4 rows each */
    const int lc   = lane >> 3;                 /* 0..3  -- 8 columns each */

    /* The tile's base, which the cooperatively loaded LDS planes are laid out from, and the wave's
     * own quarter of it, which this lane's accumulators cover. */
    const int mblk = (int)blockIdx.y * kTileTM;
    const int nblk = (int)blockIdx.x * kTileTN;
    const int qm   = (wave >> 1) * 32;          /* this wave's quarter, inside the tile */
    const int qn   = (wave & 1) * 32;
    const int m0   = mblk + qm;
    const int n0   = nblk + qn;

    float acc[4][8];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[i][j] = 0.0f;

    constexpr int kUnits = kTileKC / 8;         /* 4 eight-element units a row */
    constexpr int kUnitsA = kTileTM * kUnits;   /* 256 */
    constexpr int kUnitsB = kTileTN * kUnits;   /* 256 */

    for (int k0 = 0; k0 < K; k0 += kTileKC) {
        for (int idx = tid; idx < kUnitsA; idx += kTileThreads) {
            const int r  = idx / kUnits;
            const int c8 = idx % kUnits;
            const int m  = mblk + r;
            const int k  = k0 + c8 * 8;
            uint32_t d0 = 0u, d1 = 0u, d2 = 0u, d3 = 0u;
            if (m < M && k < K) {
                const uint16_t* __restrict__ ap = A + (size_t)m * a_ld + k;
                if (k + 8 <= K && ALIGNED16) {
                    const r2d_u32x4 v =
                        *(const __attribute__((address_space(1))) r2d_u32x4*)ap;
                    d0 = v.x; d1 = v.y; d2 = v.z; d3 = v.w;
                } else {
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const uint32_t lo = (k + 2 * i < K) ? ldg_u16(ap + 2 * i) : 0u;
                        const uint32_t hi = (k + 2 * i + 1 < K) ? ldg_u16(ap + 2 * i + 1) : 0u;
                        const uint32_t d = lo | (hi << 16);
                        if (i == 0) d0 = d; else if (i == 1) d1 = d;
                        else if (i == 2) d2 = d; else d3 = d;
                    }
                }
            }
            sA[r][c8 * 4 + 0] = d0;
            sA[r][c8 * 4 + 1] = d1;
            sA[r][c8 * 4 + 2] = d2;
            sA[r][c8 * 4 + 3] = d3;
        }
        for (int idx = tid; idx < kUnitsB; idx += kTileThreads) {
            const int r  = idx / kUnits;
            const int c8 = idx % kUnits;
            const int n  = nblk + r;
            const int k  = k0 + c8 * 8;
            uint32_t d0 = 0u, d1 = 0u, d2 = 0u, d3 = 0u;
            if (n < N && k < K) {
                const uint16_t* __restrict__ bp = B + (size_t)n * b_ld + k;
                if (k + 8 <= K && ALIGNED16) {
                    const r2d_u32x4 v =
                        *(const __attribute__((address_space(1))) r2d_u32x4*)bp;
                    d0 = v.x; d1 = v.y; d2 = v.z; d3 = v.w;
                } else {
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const uint32_t lo = (k + 2 * i < K) ? ldg_u16(bp + 2 * i) : 0u;
                        const uint32_t hi = (k + 2 * i + 1 < K) ? ldg_u16(bp + 2 * i + 1) : 0u;
                        const uint32_t d = lo | (hi << 16);
                        if (i == 0) d0 = d; else if (i == 1) d1 = d;
                        else if (i == 2) d2 = d; else d3 = d;
                    }
                }
            }
            sB[r][c8 * 4 + 0] = d0;
            sB[r][c8 * 4 + 1] = d1;
            sB[r][c8 * 4 + 2] = d2;
            sB[r][c8 * 4 + 3] = d3;
        }
        __syncthreads();

#pragma unroll
        for (int s = 0; s < kTileKC / 8; ++s) {
            const int kc = s * 4;               /* the stage's dword offset for this 8-element step */
            uint32_t aw[4][4];
            uint32_t bw[8][4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const r2d_u32x4 v = *(const r2d_u32x4*)(&sA[qm + lr + 8 * i][kc]);
                aw[i][0] = v.x; aw[i][1] = v.y; aw[i][2] = v.z; aw[i][3] = v.w;
            }
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const r2d_u32x4 v = *(const r2d_u32x4*)(&sB[qn + lc + 4 * j][kc]);
                bw[j][0] = v.x; bw[j][1] = v.y; bw[j][2] = v.z; bw[j][3] = v.w;
            }
#pragma unroll
            for (int d = 0; d < 4; ++d) {
                float bv[8];
#pragma unroll
                for (int j = 0; j < 8; ++j) bv[j] = bf16w_lo(bw[j][d]);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float a = bf16w_lo(aw[i][d]);
#pragma unroll
                    for (int j = 0; j < 8; ++j) acc[i][j] = acc[i][j] + a * bv[j];
                }
#pragma unroll
                for (int j = 0; j < 8; ++j) bv[j] = bf16w_hi(bw[j][d]);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float a = bf16w_hi(aw[i][d]);
#pragma unroll
                    for (int j = 0; j < 8; ++j) acc[i][j] = acc[i][j] + a * bv[j];
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int m = m0 + lr + 8 * i;
        if (m >= M) continue;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int n = n0 + lc + 4 * j;
            if (n < N) Y[(size_t)m * y_ld + n] = ep(m, n, acc[i][j]);
        }
    }
}

/* gemm_nt's store: the product alone. */
struct StorePlain {
    __device__ __forceinline__ uint16_t operator()(int, int, float acc) const {
        return f32_to_bf16(acc);
    }
};

}  /* namespace r2d */

#endif /* R2D_TILE64_H */
