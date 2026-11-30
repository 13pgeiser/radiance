/* r3dh_rope_axial.hip -- rope in place over a fused bf16 [q|k|v] row, every mode libhalo's rope kernel has; the row serves
 * axial: the vision tower's 2-D rotary over [C, M] component-major i32 positions, `sections` contiguous, each on its own
 * ladder theta^(-2j/(2*s_c)), neox pairing (i, i + rot/2), the V heads untouched.
 *
 * Copied from libhalo/halo_model_bf16.hip (rope_comp :591-603, rope_kernel :605-645, rope_launch :1308-1331, the plugin
 * entry :2234-2332), verbatim but for the halo_ -> r3dh_ rename and one deleted line (the f32 branch to the audio encoder).
 * The entry is renamed r3dh_rad_rope_axial. r3d_model_bf16.hip's rope rows (neox, gptj, mrope, imrope) are separate.
 */
#include "r3dh_args.h"
#include "r3dh_common.h"
#include "rad_yarn.h"
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>

namespace {
constexpr uint32_t kThreads = 256;

__device__ __forceinline__ int rope_comp(int mode, uint32_t i, const int* sec, int n_sec,
                                         uint32_t* j) {
    *j = i;
    if (mode == 3) {
        if (i % 3 == 1 && (int)i < 3 * sec[1]) return 1;
        if (i % 3 == 2 && (int)i < 3 * sec[2]) return 2;
        return 0;
    }
    int c = 0, start = 0;
    while (c + 1 < n_sec && (int)i >= start + sec[c]) { start += sec[c]; ++c; }
    *j = i - (uint32_t)start;
    return c;
}
__global__ __launch_bounds__(kThreads) void rope_kernel(
    uint16_t* __restrict__ qkv, const int32_t* __restrict__ pos,
    uint32_t head_dim, uint32_t n_rope_heads, uint32_t rot, uint32_t nfreq, int den, int gptj,
    float theta, float rscale, uint32_t row_pitch,
    int mode, int s0, int s1, int s2, int n_sec, uint32_t plane, RadYarn yarn, RadLlama3 l3) {
    const uint32_t m = blockIdx.x;
    const uint32_t half = rot / 2;
    const float div = rscale != 0.0f ? rscale : 1.0f;
    const float p0 = (float)pos[m] / div;
    const int sec[3] = { s0, s1, s2 };

    for (uint32_t t = threadIdx.x + blockIdx.y * kThreads; t < n_rope_heads * half;
         t += kThreads * gridDim.y) {
        const uint32_t h = t / half, i = t % half;
        uint16_t* __restrict__ hd = qkv + (size_t)m * row_pitch + (size_t)h * head_dim;
        float inv = 1.0f / powf(theta, (float)(2 * i) / (float)den);
        float p = p0;
        if (plane) {
            uint32_t j = i;
            const int c = rope_comp(mode, i, sec, n_sec, &j);
            p = (float)pos[(size_t)c * plane + m] / div;
            if (mode == 4)
                inv = 1.0f / powf(theta, (float)(2 * j) / (float)(2 * sec[c]));
        }
        inv = yarn.frequency(inv, (int)i);
        inv = l3.frequency(inv);
        /* The proportional ladder rotates the whole head with every frequency past nfreq zero
         * (HF's _compute_proportional_rope_parameters): pair i is (i, i + head_dim/2), and pairs
         * past nfreq turn by 0 (cos 1, sin 0), returning the value exactly. */
        if (i >= nfreq) inv = 0.0f;
        const float ang = p * inv;
        float c, s;
        sincosf(ang, &s, &c);
        if (yarn.factor != 0.0f) { c *= yarn.magnitude; s *= yarn.magnitude; }
        const uint32_t i0 = gptj ? 2 * i : i;
        const uint32_t i1 = gptj ? 2 * i + 1 : i + half;
        const float x0 = bf16_to_f32(hd[i0]), x1 = bf16_to_f32(hd[i1]);
        hd[i0] = f32_to_bf16(x0 * c - x1 * s);
        hd[i1] = f32_to_bf16(x0 * s + x1 * c);
    }
}
}  // namespace

/* bf16 is the only activation width this kernel reads; positions are i32 (or u32). */
static inline int dt_bf16(const RadTensor* t) { return (t && t->dtype == RAD_BF16) ? RAD_OK : RAD_E_DTYPE; }
static inline int dt_i32(const RadTensor* t) {
    return (t && (t->dtype == RAD_I32 || t->dtype == RAD_U32)) ? RAD_OK : RAD_E_DTYPE;
}
#define R3DH_NEED(x) do { const int _s = (x); if (_s != RAD_OK) return R3DH_NO(_s); } while (0)

// The single launch of rope_kernel. `yarn` with factor 0 is the plain rotary (the YaRN blend
// returns the frequency unchanged and no magnitude is applied), and so is `l3` with factor 0 (Llama
// 3's scaling, after YaRN's, which no caller combines with it). `den` is the ladder width (`rot`
// for `rotary`, `head_dim` for `head`); the plain entry passes `rot`.
static int rope_launch(long qkv, long pos, int M, int head_dim, int n_rope_heads, int rot, int den,
                       int gptj, float theta, float rscale, int row_pitch, int mode,
                       const int* sec, int n_sec, int plane, RadYarn yarn, long stream,
                       int nfreq = -1, RadLlama3 l3 = RadLlama3{}) {
    if (!qkv || !pos) return -1;
    if (M <= 0 || head_dim <= 0 || n_rope_heads <= 0) return -2;
    if (rot <= 0 || rot > head_dim || (rot & 1)) return -3;
    if (n_sec < 0 || n_sec > 3 || (n_sec && !sec)) return -3;
    if (!row_pitch) row_pitch = n_rope_heads * head_dim;
    const uint32_t pairs = (uint32_t)n_rope_heads * (uint32_t)(rot / 2);
    const uint32_t gy = (pairs + kThreads - 1) / kThreads;
    const int s0 = n_sec > 0 ? sec[0] : 0, s1 = n_sec > 1 ? sec[1] : 0, s2 = n_sec > 2 ? sec[2] : 0;
    if (nfreq < 0) nfreq = rot / 2;
    hipLaunchKernelGGL(rope_kernel, dim3((uint32_t)M, gy), dim3(kThreads), 0, (hipStream_t)stream,
                       (uint16_t*)qkv, (const int32_t*)pos, (uint32_t)head_dim,
                       (uint32_t)n_rope_heads, (uint32_t)rot, (uint32_t)nfreq, (int)den, gptj, theta,
                       rscale,
                       (uint32_t)row_pitch, mode, s0, s1, s2, n_sec, (uint32_t)plane, yarn, l3);
    return hipGetLastError() == hipSuccess ? 0 : -4;
}
enum { RP_QKV = 0, RP_POS };

extern "C" int r3dh_rad_rope_axial(const RadArgs* a, RadStream s) {
    const RadTensor* qkv = r3dh_opt(a, RP_QKV);
    const RadTensor* pos = r3dh_opt(a, RP_POS);
    if (!qkv || !pos) return R3DH_NO(RAD_E_INVAL);
    // ERNIE-5.5's rotated tail (rotary_offset) and inverse rotation: only 0 and 0 are here.
    if (r3dh_geti_or(a, "rotary_offset", 0) != 0 || r3dh_geti_or(a, "inverse", 0) != 0)
        return R3DH_NO(RAD_E_UNSUPPORTED);
    R3DH_NEED(dt_bf16(qkv));
    R3DH_NEED(dt_i32(pos));
    /* A component list is read at its own pitch: a [C, M] view of a [C, P] buffer (a tower's
     * per-pass rope positions) is row-contiguous with a leading stride wider than M. */
    if (pos->rank == 2 ? pos->stride[1] != 1 : pos->stride[0] != 1)
        return R3DH_NO(RAD_E_STRIDE);

    const long long head_dim  = r3dh_geti_or(a, "head_dim", 0);
    const long long n_head    = r3dh_geti_or(a, "n_head", 0);
    const long long n_head_kv = r3dh_geti_or(a, "n_head_kv", 0);
    const long long rot       = r3dh_geti_or(a, "rotary_dim", head_dim);
    if (head_dim <= 0 || n_head <= 0) return R3DH_NO(RAD_E_SHAPE);
    if (rot <= 0 || rot > head_dim || (rot & 1)) return R3DH_NO(RAD_E_SHAPE);

    /* `ladder`: `rotary` (default) measures the base ladder in `rot`; `head` in `head_dim` (the
     * proportional variant). */
    const char* lad = r3dh_gets(a, "ladder");
    long long den = rot;
    if (lad) {
        if (!std::strcmp(lad, "head")) den = head_dim;
        else if (std::strcmp(lad, "rotary")) return R3DH_NO(RAD_E_UNSUPPORTED);
    }
    /* `head` is HF's proportional RoPE: the rotation spans the whole head (pair i is
     * (i, i + head_dim/2)) and only the first rotary_dim/2 frequencies are non-zero. Pairing
     * (i, i + rot/2) instead turns the wrong channels (Gemma 4's global layers, 128 of 512) and
     * degrades long-range attention. */

    /* The mode sets how many components a position has. With [M] positions, mrope and imrope are
     * neox. With [C, M] positions and `sections`, each frequency reads its section's component
     * (docs/OPS.md, `rope`). */
    const char* mode = r3dh_gets(a, "mode");
    int gptj = 0, mc = 0;
    if (mode) {
        if (!std::strcmp(mode, "gptj")) gptj = 1;
        else if (!std::strcmp(mode, "mrope")) mc = 2;
        else if (!std::strcmp(mode, "imrope")) mc = 3;
        else if (!std::strcmp(mode, "axial")) mc = 4;
        else if (std::strcmp(mode, "neox")) return R3DH_NO(RAD_E_SCHEMA);
    }
    int sec[3] = { 0, 0, 0 }, n_sec = 0;
    for (const char* v = r3dh_gets(a, "sections"); v && *v;) {
        char* e = nullptr;
        const long x = std::strtol(v, &e, 10);
        if (e == v) break;
        if (x <= 0 || n_sec >= 3) return R3DH_NO(RAD_E_SHAPE);
        sec[n_sec++] = (int)x;
        v = e;
    }

    const long long row = (n_head + 2 * n_head_kv) * head_dim;
    long long M = 0;
    const long long pitch = r3dh_rows_pitch(qkv, row, &M);
    if (pitch < 0) return R3DH_NO(RAD_E_STRIDE);
    const bool multi = pos->rank >= 2;
    const long long Mp = multi ? pos->shape[1] : r3dh_numel(pos);
    if (Mp <= 0 || M < Mp) return R3DH_NO(RAD_E_SHAPE);
    int plane = 0;
    if (multi) {
        if (!mc || n_sec == 0) return R3DH_NO(RAD_E_SHAPE);
        if (pos->shape[0] < (mc == 3 ? 3 : n_sec)) return R3DH_NO(RAD_E_SHAPE);
        if (mc == 3 && n_sec != 3) return R3DH_NO(RAD_E_SHAPE);
        if (mc != 3 && [&] { int t = 0; for (int c = 0; c < n_sec; ++c) t += sec[c];
                             return t != (int)(rot / 2); }())
            return R3DH_NO(RAD_E_SHAPE);
        plane = (int)(pos->stride[0] >= pos->shape[1] ? pos->stride[0] : pos->shape[1]);
    }

    const float theta  = (float)r3dh_getf(a, "theta", 10000.0);
    const float rscale = (float)r3dh_getf(a, "scale", 1.0);
    const RadYarn yarn = rad_yarn_args(a);
    if (!rad_yarn_valid(yarn)) return R3DH_NO(RAD_E_INVAL);
    /* No model uses YaRN with the axial vision rotary or a linear position divide. */
    if (yarn.factor != 0.0f && (mc == 4 || rscale != 1.0f)) return R3DH_NO(RAD_E_UNSUPPORTED);
    /* Llama 3's scaling: one-component positions only, and never beside YaRN (libref refuses
     * both alike). */
    const RadLlama3 l3 = rad_llama3_args(a);
    if (!rad_llama3_valid(l3) || (l3.factor != 0.0f && yarn.factor != 0.0f))
        return R3DH_NO(RAD_E_INVAL);
    if (l3.factor != 0.0f && (mc == 4 || multi)) return R3DH_NO(RAD_E_UNSUPPORTED);
    /* The Q and K heads rotate; the trailing V heads do not. */
    long long rot_l = rot, nfreq = rot / 2;
    if (den == head_dim && rot < head_dim && !multi && !gptj && mc == 0) rot_l = head_dim;
    return rope_launch(r3dh_addr(qkv), r3dh_addr(pos), (int)Mp, (int)head_dim,
                       (int)(n_head + n_head_kv), (int)rot_l, (int)den, gptj, theta, rscale,
                       (int)pitch, mc, sec, n_sec, plane, yarn, (long)(uintptr_t)s,
                       (int)nfreq, l3) == 0
        ? RAD_OK
        : RAD_E_DEVICE;
}
