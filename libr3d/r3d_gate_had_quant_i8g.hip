/* r3d_gate_had_quant_i8g.hip -- gate_had_quant_i8g: act(gate) * x, a 128-wide block Hadamard and
 * the per-(row, group) int8 quantiser in one dispatch, the gate in its own operand. Group 128, or
 * IQ8R's 256: both 128-wide halves of a group are rotated on their own with one amax over the pair.
 *
 * Gated attention's out projection input: `x` is the attention output and the gate a column view of
 * the [q | gate] projection. A row is a (token, head) pair, so `x` is contiguous and the gate a fixed
 * pitch apart; the scale plane [T * n_head, head_dim / 128] is byte-identical to the
 * [T, n_head * head_dim / 128] the rotated (i8a8h) out projection reads. Unfused it is `sigmoid`,
 * `mul` and had_quant_act_i8g, and this is byte-identical to that chain:
 *
 *   - the activation is libr3d's (act_of in r3d_model_bf16.hip) and is rounded to bf16 before the
 *     multiply, as the stored activation is; the product is rounded to bf16 as `mul` stores it;
 *   - each group runs r3d_fwht_wave<128> and had_quant_act_i8g's scale and codes: amax / 127 of the
 *     rotated group (1 for an all-zero group), a code clamp(v * (1 / scale), +-127) rounded to
 *     nearest even, the codes row-major.
 *
 * `out_bf16` receives the UNROTATED product. One wave a (row, group), eight to a workgroup, with no
 * loop around the wave's lane exchanges (DPP in a loop body miscompiles on gfx1102; see
 * r3d_had_quant_act_i8g.hip).
 */
#include "r3d.h"
#include "r3d_args.h"
#include "r3d_common.h"
#include "r3d_launch.h"
#include "r3d_fwht.h"
#include "r3dh_chain.h"
#include <cmath>
#include <cstring>

namespace {

constexpr uint32_t kWaves = 8;
constexpr uint32_t kThreads = kWaves * kWave;
constexpr int kHad = 128, kVpl = kHad / 32;
constexpr float kTopI8 = 127.0f;

__device__ __forceinline__ float clamp_top(float c) {
    if (c > kTopI8) c = kTopI8;
    if (c < -kTopI8) c = -kTopI8;
    return c;
}

/* libr3d's act_of: mode 1 sigmoid, mode 0 silu. */
template <int MODE>
__device__ __forceinline__ float act(float x) {
    const float sg = 1.0f / (1.0f + expf(-x));
    return MODE == 1 ? sg : x * sg;
}

/* VEC: a lane's four columns of the gate, x and out_bf16 move as one 8-byte access (the launcher
 * checks the alignment); the values and their order are the same either way.
 * SUB: 128-wide blocks per scale group (1 for group 128, 2 for IQ8R's 256, both rotated on their
 * own with one amax over the pair). The `h` loops are unrolls over a compile-time count, so the
 * wave's exchanges stay in straight-line code. */
template <int MODE, bool VEC, int SUB>
__device__ __forceinline__ void gate_had_quant_i8g_body(
    const uint16_t* __restrict__ g, const uint16_t* __restrict__ x, uint16_t* __restrict__ y,
    uint8_t* __restrict__ q, float* __restrict__ s, uint32_t items, uint32_t nkb, uint32_t g_ld,
    uint32_t x_ld, uint32_t y_ld, uint32_t q_ld, uint32_t s_ld) {
    const uint32_t lane = threadIdx.x & (kWave - 1);
    const uint32_t item = blockIdx.x * kWaves + threadIdx.x / kWave;
    if (item >= items) return;   // a whole wave leaves; nothing below synchronises the block
    const uint32_t row = item / nkb, kb = item % nkb;
    const uint32_t c0 = kb * (kHad * SUB) + lane * kVpl;
    const uint16_t* gr = g + (size_t)row * g_ld + c0;
    const uint16_t* xr = x + (size_t)row * x_ld + c0;

    uint16_t ga[SUB][kVpl], xa[SUB][kVpl], ha[SUB][kVpl];
#pragma unroll
    for (int h = 0; h < SUB; ++h) {
        if (VEC) {
            const uint2 gw = *(const uint2*)(gr + h * kHad);
            const uint2 xw = *(const uint2*)(xr + h * kHad);
            ga[h][0] = gw.x & 0xffff; ga[h][1] = gw.x >> 16;
            ga[h][2] = gw.y & 0xffff; ga[h][3] = gw.y >> 16;
            xa[h][0] = xw.x & 0xffff; xa[h][1] = xw.x >> 16;
            xa[h][2] = xw.y & 0xffff; xa[h][3] = xw.y >> 16;
        } else {
#pragma unroll
            for (int j = 0; j < kVpl; ++j) {
                ga[h][j] = (uint16_t)ldg_u16(gr + h * kHad + j);
                xa[h][j] = (uint16_t)ldg_u16(xr + h * kHad + j);
            }
        }
    }
    float v[SUB][kVpl];
#pragma unroll
    for (int h = 0; h < SUB; ++h)
#pragma unroll
        for (int j = 0; j < kVpl; ++j) {
            const uint16_t ab = f32_to_bf16(act<MODE>(bf16_to_f32(ga[h][j])));
            ha[h][j] = f32_to_bf16(bf16_to_f32(ab) * bf16_to_f32(xa[h][j]));
            v[h][j] = bf16_to_f32(ha[h][j]);
        }
    if (y) {
        uint16_t* yr = y + (size_t)row * y_ld + c0;
#pragma unroll
        for (int h = 0; h < SUB; ++h) {
            if (VEC) {
                *(uint2*)(yr + h * kHad) =
                    make_uint2((uint32_t)ha[h][0] | (uint32_t)ha[h][1] << 16,
                               (uint32_t)ha[h][2] | (uint32_t)ha[h][3] << 16);
            } else {
#pragma unroll
                for (int j = 0; j < kVpl; ++j) yr[h * kHad + j] = ha[h][j];
            }
        }
    }
#pragma unroll
    for (int h = 0; h < SUB; ++h) r3d_fwht_wave<kHad>(v[h], (int)lane);
    float m = 0.0f;
#pragma unroll
    for (int h = 0; h < SUB; ++h)
#pragma unroll
        for (int j = 0; j < kVpl; ++j) m = fmaxf(m, fabsf(v[h][j]));
    m = fmaxf(m, r3d_xor_lane<16>(m));
    m = fmaxf(m, r3d_xor_lane<8>(m));
    m = fmaxf(m, r3d_xor_lane<4>(m));
    m = fmaxf(m, r3d_xor_lane<2>(m));
    m = fmaxf(m, r3d_xor_lane<1>(m));
    const float sc = m > 0.0f ? m * (1.0f / kTopI8) : 1.0f;   /* libref's q8_group */
    const float inv = 1.0f / sc;
    if (lane == 0) s[(size_t)row * s_ld + kb] = sc;
#pragma unroll
    for (int h = 0; h < SUB; ++h) {
        uint32_t word = 0;
#pragma unroll
        for (int j = 0; j < kVpl; ++j)
            word |= (uint32_t)(uint8_t)f32_to_i8_rtne(clamp_top(v[h][j] * inv)) << (8 * j);
        *(uint32_t*)(q + (size_t)row * q_ld + c0 + h * kHad) = word;   /* row-major */
    }
}

/* The kernel, and its chained form (r3dh_chain.h): the body's waves past the last item return, so the wait and the add bracket the call. */
template <int MODE, bool VEC, int SUB, class CH = HaloUnchained>
__global__ __launch_bounds__(kThreads) R3D_WAVES(kWaves) void gate_had_quant_i8g_kernel(
    const uint16_t* __restrict__ g, const uint16_t* __restrict__ x, uint16_t* __restrict__ y,
    uint8_t* __restrict__ q, float* __restrict__ s, uint32_t items, uint32_t nkb, uint32_t g_ld,
    uint32_t x_ld, uint32_t y_ld, uint32_t q_ld, uint32_t s_ld) {
    if (CH::on) r3dh_chain_wait();
    gate_had_quant_i8g_body<MODE, VEC, SUB>(g, x, y, q, s, items, nkb, g_ld, x_ld, y_ld, q_ld, s_ld);
    if (CH::on) r3dh_chain_done();
}

/* Elements between consecutive `width`-wide rows (libhalo's tq_pitch): a [.., heads, width]
 * operand steps by the stride of its second-to-last axis, a flat one by `width`. A column view of an
 * interleaved projection (the gate) is read this way. Outer axes must be uniformly spaced, or a
 * [T, n_head, head_dim] view would not flatten to T * n_head rows; -1 refuses. */
long long row_pitch_of(const RadTensor* t, long long width) {
    if (!t || t->rank < 1) return -1;
    if (t->shape[t->rank - 1] != width) return r3d_contig(t) ? width : -1;
    if (t->stride[t->rank - 1] != 1) return -1;
    if (t->rank == 1) return width;
    for (int i = (int)t->rank - 2; i >= 1; --i)
        if (t->stride[i - 1] != t->shape[i] * t->stride[i]) return -1;
    return t->stride[t->rank - 2];
}

}  // namespace

extern "C" {

/* Operands: gate, x, q, scale, out_bf16 (optional). */
int r3d_rad_gate_had_quant_i8g(const RadArgs* a, RadStream s)
{
    if (!a || a->n_t < 4) return R3D_NO(RAD_E_INVAL);
    const RadTensor* g = r3d_opt(a, 0), *x = r3d_opt(a, 1), *q = r3d_opt(a, 2), *sc = r3d_opt(a, 3);
    const RadTensor* y = r3d_has(r3d_opt(a, 4)) ? r3d_opt(a, 4) : nullptr;
    if (!r3d_p(g) || !r3d_p(x) || !r3d_wp(q) || !r3d_wp(sc)) return R3D_NO(RAD_E_INVAL);
    if (g->dtype != RAD_BF16 || x->dtype != RAD_BF16 || q->dtype != RAD_I8 || sc->dtype != RAD_F32)
        return R3D_NO(RAD_E_DTYPE);
    if (y && y->dtype != RAD_BF16) return R3D_NO(RAD_E_DTYPE);
    /* 128, or IQ8R's 256: one int8 scale per group, each 128-wide half rotated on its own. */
    const long long grp = r3d_geti_or(a, "group", 128);
    if (grp != 128 && grp != 256) return R3D_NO(RAD_E_SHAPE);
    /* M is numel(x) / n: `M` is the band's declared maximum, and a row is a (token, head) pair. */
    const long long n = r3d_geti_or(a, "n", 0);
    if (n <= 0 || n % grp || r3d_numel(x) % n) return R3D_NO(RAD_E_SHAPE);
    const long long M = r3d_numel(x) / n, nkb = n / grp;
    const int sub = (int)(grp / kHad);
    if (M <= 0 || M * nkb > 0x7fffffffLL) return R3D_NO(RAD_E_SHAPE);
    if (r3d_numel(g) < M * n || r3d_numel(q) < M * n || r3d_numel(sc) < M * nkb)
        return R3D_NO(RAD_E_SHAPE);
    if (y && r3d_numel(y) < M * n) return R3D_NO(RAD_E_SHAPE);
    const long long gp = row_pitch_of(g, n), xp = row_pitch_of(x, n), qp = row_pitch_of(q, n);
    const long long sp = row_pitch_of(sc, nkb), yp = y ? row_pitch_of(y, n) : 0;
    if (gp < 0 || xp < 0 || qp < 0 || sp < 0 || yp < 0) return R3D_NO(RAD_E_STRIDE);
    if (qp % 4) return R3D_NO(RAD_E_STRIDE);   // the codes go out as 4-byte words

    const char* actn = r3d_gets(a, "act");
    int mode = 1;   /* sigmoid: gated attention */
    if (actn && !std::strcmp(actn, "silu")) mode = 0;
    else if (actn && std::strcmp(actn, "sigmoid")) return R3D_NO(RAD_E_UNSUPPORTED);

    const uint32_t items = (uint32_t)(M * nkb);
    dim3 grid((items + kWaves - 1) / kWaves), blk(kThreads);
    const uint16_t* gptr = (const uint16_t*)r3d_p(g);
    const uint16_t* xptr = (const uint16_t*)r3d_p(x);
    uint16_t* yptr = y ? (uint16_t*)r3d_wp(y) : nullptr;
    uint8_t* qptr = (uint8_t*)r3d_wp(q);
    float* sptr = (float*)r3d_wp(sc);
    const auto a8 = [](const void* p) { return ((uintptr_t)p & 7) == 0; };
    const bool vec = a8(gptr) && a8(xptr) && gp % 4 == 0 && xp % 4 == 0 &&
                     (!yptr || (a8(yptr) && yp % 4 == 0));
    /* the chained form (r3dh_chain.h) where the row resolved with `chain`: libhalo's rule for the rotated gate quantiser (`chain && rot && M <= 64 * 32`), a row a (token, head) pair; M here is numel(x) / n */
    const bool chain = r3d_geti_or(a, "chain", 0) != 0 && M <= 64 * 32;
#define GHQ(MODE_, VEC_, SUB_) do { if (chain) GHQC(MODE_, VEC_, SUB_, r4dchain); else GHQC(MODE_, VEC_, SUB_, HaloUnchained); } while (0)
#define GHQC(MODE_, VEC_, SUB_, CH_)                                                                   \
    R3D_KLAUNCH(R3D_KNAME(gate_had_quant_i8g_kernel<MODE_, VEC_, SUB_, CH_>), grid, blk,              \
                (hipStream_t)s, gptr, xptr, yptr, qptr, sptr, items, (uint32_t)nkb,              \
                (uint32_t)gp, (uint32_t)xp, (uint32_t)yp, (uint32_t)qp, (uint32_t)sp)
#define GHQ3(MODE_, VEC_) if (sub == 2) GHQ(MODE_, VEC_, 2); else GHQ(MODE_, VEC_, 1)
    if (mode == 1) {
        if (vec) GHQ3(1, true); else GHQ3(1, false);
    } else {
        if (vec) GHQ3(0, true); else GHQ3(0, false);
    }
#undef GHQ3
#undef GHQC
#undef GHQ
    return (int)hipGetLastError();
}

}  // extern "C"
