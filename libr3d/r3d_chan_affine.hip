/* r3d_chan_affine.hip -- per-channel affine from two parameter lists, bf16 and f32 rows:
 * y = x*mul[c] + add[c] (`fma`) or (x - add[c]) / mul[c] (`inv`), c = element index mod n <= 64.
 * `round` 1 keeps the lists and the first result in bf16; 0 keeps both in f32. The arithmetic is
 * libref's ref_chan_affine, bit for bit. */

#include <hip/hip_runtime.h>

#include "r3d.h"
#include "r3d_args.h"
#include "r3d_codecs.h"
#include "r3d_launch.h"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace {

constexpr int kT = 256;
inline unsigned blocks_for(int64_t n) { return (unsigned)((n + kT - 1) / kT); }
inline int st_of(hipError_t e) { return e == hipSuccess ? RAD_OK : R3D_NO(RAD_E_DEVICE); }
inline bool is_bf16(const RadTensor* t) { return t && t->dtype == RAD_BF16; }

__device__ __forceinline__ float bf2f(uint16_t h) { return bf16_to_f32(h); }
__device__ __forceinline__ float bfr(float v) { return bf16_to_f32(f32_to_bf16(v)); }

// ---------------------------------------------------------------------------- per-channel ops
// The two lists ride in the kernel arguments, whose segment the backend caps at 768 bytes; two
// lists of 64 channels (a latent's) take 512.
constexpr int kChanMax = 64;
struct ChanLists { float mul[kChanMax], add[kChanMax]; };

__device__ __forceinline__ float ca_ld(const uint16_t* p, size_t i) { return bf2f(p[i]); }
__device__ __forceinline__ float ca_ld(const float* p, size_t i) { return p[i]; }
__device__ __forceinline__ float ca_rd(const uint16_t*, float v) { return bfr(v); }
__device__ __forceinline__ float ca_rd(const float*, float v) { return v; }
__device__ __forceinline__ void ca_st(uint16_t* p, int64_t i, float v) { p[i] = f32_to_bf16(v); }
__device__ __forceinline__ void ca_st(float* p, int64_t i, float v) { p[i] = v; }
template <typename T>
__global__ __launch_bounds__(kT) void chan_affine_kernel(
    const T* __restrict__ x, T* __restrict__ y, int64_t total, int n, int x_ld, int inv, int rnd,
    ChanLists l) {
    const int64_t i = (int64_t)blockIdx.x * kT + threadIdx.x;
    if (i >= total) return;
    const int c = (int)(i % n);
    const float v = ca_ld(x, (size_t)(i / n) * x_ld + c);
    const float t = inv ? v - l.add[c] : v * l.mul[c];
    const float r = rnd ? ca_rd(y, t) : t;
    ca_st(y, i, inv ? r / l.mul[c] : r + l.add[c]);
}

// A parameter list of floats, each rounded to bf16 as the reference's bf16 tensor of it, or kept
// in f32 with `bf16` false.
int parse_bf16_list(const char* s, float* out, int max, bool bf16 = true) {
    int n = 0;
    while (s && *s && n < max) {
        char* end = nullptr;
        const double v = std::strtod(s, &end);
        if (end == s) break;
        float f = (float)v;
        if (bf16) {
            uint32_t u;
            std::memcpy(&u, &f, 4);
            u = (u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u;
            std::memcpy(&f, &u, 4);
        }
        out[n++] = f;
        s = end;
    }
    return n;
}

}  // namespace

/* Both rows: x and y bf16 (chan_affine_bf16) or both f32 (chan_affine_f32). `round` 0 keeps the
 * lists and the arithmetic in f32. */
extern "C" int r3d_rad_chan_affine(const RadArgs* a, RadStream s) {
    const RadTensor *x = r3d_opt(a, 0), *y = r3d_opt(a, 1);
    if (!x || !y) return R3D_NO(RAD_E_INVAL);
    const bool f32 = y->dtype == RAD_F32;
    if (x->dtype != y->dtype || (!f32 && !is_bf16(y))) return R3D_NO(RAD_E_DTYPE);
    const long long n = r3d_geti_or(a, "n", 0), rnd = r3d_geti_or(a, "round", 1);
    if (rnd < 0 || rnd > 1) return R3D_NO(RAD_E_INVAL);
    long long rx = 0;
    const long long xl = n > 0 ? r3d_rows_pitch(x, n, &rx) : -1;
    if (xl < 0 || !r3d_contig(y)) return R3D_NO(RAD_E_STRIDE);
    ChanLists l{};
    if (n <= 0 || n > kChanMax ||
        parse_bf16_list(r3d_gets(a, "mul"), l.mul, kChanMax, rnd != 0) != n ||
        parse_bf16_list(r3d_gets(a, "add"), l.add, kChanMax, rnd != 0) != n)
        return R3D_NO(RAD_E_SHAPE);
    const char* mode = r3d_gets(a, "mode");
    const int inv = mode && !std::strcmp(mode, "inv");
    if (!inv && mode && std::strcmp(mode, "fma")) return R3D_NO(RAD_E_INVAL);
    const long long total = r3d_numel(y);
    if (total <= 0 || total % n || rx * n < total) return R3D_NO(RAD_E_SHAPE);
    if (f32)
        R3D_KLAUNCH(R3D_KNAME(chan_affine_kernel<float>), dim3(blocks_for(total)), dim3(kT),
                    (hipStream_t)s, (const float*)x->data, (float*)y->data, (int64_t)total,
                    (int)n, (int)xl, inv, (int)rnd, l);
    else
        R3D_KLAUNCH(R3D_KNAME(chan_affine_kernel<uint16_t>), dim3(blocks_for(total)), dim3(kT),
                    (hipStream_t)s, (const uint16_t*)x->data, (uint16_t*)y->data,
                    (int64_t)total, (int)n, (int)xl, inv, (int)rnd, l);
    return st_of(hipGetLastError());
}

