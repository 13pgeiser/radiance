/* embed_q.hip -- a device row for `embed_lookup_q` over OUR container's form: the table a plain
 * fp8_e4m3 plane and the scale its own f32 tensor (radiance's libr4d row expects the affine
 * codes+scale encoding instead, so our form falls to libref's host gather).
 *
 * Bit-identical to libref's ref_embed_lookup_q: a code decodes to f32 exactly, the scale product
 * rounds once in f32, and f32->bf16 rounds to nearest even. An id outside [0, n_vocab) after the
 * offset writes a zero row; one thread takes a quad of entries (n_embd % 4 == 0).
 */
#include "exl3dense.h"

#include "rad_plugin.h"

#include <hip/hip_runtime.h>

namespace {

__device__ __forceinline__ float e4m3_to_f32(uint32_t b) {
    const uint32_t sign = (b >> 7) & 1u, exp = (b >> 3) & 0xFu, man = b & 7u;
    if (exp == 0u) {
        /* subnormal: man * 2^-9; zero stays zero (sign of zero irrelevant for our data) */
        const float v = (float)man * (1.0f / 512.0f);
        return sign ? -v : v;
    }
    /* exp 15 with mant 0 is 448 (our grid's absmax); man != 0 is NaN, which the cast never writes */
    const uint32_t bits = (sign << 31) | ((exp + 120u) << 23) | (man << 20);
    return __uint_as_float(bits);
}

__device__ __forceinline__ uint16_t f32_to_bf16_rne(float f) {
    uint32_t u = __float_as_uint(f);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

constexpr uint32_t kThreads = 256;

__global__ __launch_bounds__(kThreads) void embed_q_kernel(
    const int32_t* __restrict__ tok, const uint8_t* __restrict__ wte, const uint32_t* __restrict__ sc,
    uint16_t* __restrict__ x, uint32_t M, uint32_t n_embd, int32_t n_vocab, int32_t vocab_off) {
    const uint32_t per_row = n_embd >> 2;
    const uint64_t g = (uint64_t)blockIdx.x * kThreads + threadIdx.x;
    if (g >= (uint64_t)M * per_row) return;
    const uint32_t m = (uint32_t)(g / per_row), j = (uint32_t)(g % per_row) * 4u;
    const int32_t id = tok[m] - vocab_off;
    uint16_t* dst = x + (size_t)m * n_embd + j;
    if (id < 0 || id >= n_vocab) {
        *(uint2*)dst = make_uint2(0u, 0u);
        return;
    }
    const float s = sc ? __uint_as_float(*sc) : 1.0f;
    const size_t at = (size_t)id * n_embd + j;
    const uint32_t q = *(const uint32_t*)(wte + at);
    uint2 o;
    o.x = (uint32_t)f32_to_bf16_rne(e4m3_to_f32(q & 0xffu) * s) |
          ((uint32_t)f32_to_bf16_rne(e4m3_to_f32((q >> 8) & 0xffu) * s) << 16);
    o.y = (uint32_t)f32_to_bf16_rne(e4m3_to_f32((q >> 16) & 0xffu) * s) |
          ((uint32_t)f32_to_bf16_rne(e4m3_to_f32((q >> 24) & 0xffu) * s) << 16);
    *(uint2*)dst = o;
}

}  /* namespace */

/* The operands, by the op's schema (libr4d's oEmbedQ): 0 tokens, 1 wte, 2 scale, 3 x, 4 ahead. */
enum { EQ_TOK = 0, EQ_WTE = 1, EQ_SCALE = 2, EQ_X = 3, EQ_AHEAD = 4, EQ_N = 5 };

extern "C" int embed_q_launch(const RadArgs* a, RadStream stream) {
    if (!a || !a->t || a->n_t < EQ_N - 1) return RAD_E_INVAL;   /* ahead may be absent */
    const int64_t M = rad_args_geti_or(a, "M", 0);
    const int64_t n_embd = rad_args_geti_or(a, "n_embd", 0);
    const int64_t n_vocab = rad_args_geti_or(a, "n_vocab", 0);
    const int64_t vocab_off = rad_args_geti_or(a, "vocab_offset", 0);
    if (M <= 0 || n_embd <= 0 || n_vocab <= 0 || n_embd % 4 || vocab_off < 0) return RAD_E_SHAPE;
    if (M > (int64_t)0x7fffffff / (n_embd + 1)) return RAD_E_SHAPE;

    const RadTensor* tok = rad_arg_in(a, EQ_TOK);
    const RadTensor* wte = rad_arg_in(a, EQ_WTE);
    const RadTensor* sc = rad_arg_in(a, EQ_SCALE);
    const RadTensor* x = rad_arg_in(a, EQ_X);
    if (!tok || !wte || !x) return RAD_E_INVAL;

    /* one distinct status per operand, so the engine's refusal text names the operand */
    /* `M` is the band's capacity (RAD_PROLE_CAPACITY): the rows this step really holds are the
     * output's, as libref's gather takes them (numel(x) / n_embd). */
    if (x->rank < 2 || rad_tensor_rows(x) < 1) return RAD_E_NOMEM;
    const int64_t rows = rad_tensor_rows(x);
    if (rows > M) return RAD_E_SHAPE;
    if (tok->dtype != RAD_I32 || tok->rank < 1 || tok->stride[tok->rank - 1] != 1 ||
        rad_tensor_lastdim(tok) < rows)
        return RAD_E_STRIDE;                       /* tokens */
    if (wte->dtype != RAD_F8E4M3) return RAD_E_DTYPE;      /* table dtype */
    if (wte->rank != 2 || wte->shape[0] != n_vocab || wte->shape[1] != n_embd)
        return RAD_E_SHAPE;                        /* table shape */
    if (wte->stride[1] != 1 || wte->stride[0] != n_embd) return RAD_E_STRIDE;
    if (sc) {
        if (sc->dtype != RAD_F32 || sc->rank < 1 || rad_tensor_lastdim(sc) < 1 ||
            sc->stride[sc->rank - 1] != 1)
            return RAD_E_INVAL;                    /* scale */
        if (!rad_ptr_aligned(sc->data, 4)) return RAD_E_ALIGN;
    }
    if (x->dtype != RAD_BF16 || rad_tensor_lastdim(x) < n_embd || x->stride[x->rank - 1] != 1 ||
        !rad_ptr_aligned(x->data, 4))
        return RAD_E_NOMEM;                        /* output */
    if (!rad_ptr_aligned(wte->data, 4)) return RAD_E_ALIGN;

    const uint64_t work = (uint64_t)rows * (n_embd >> 2);
    const dim3 grid((unsigned)((work + kThreads - 1) / kThreads));
    hipStream_t s = (hipStream_t)stream;
    hipLaunchKernelGGL(embed_q_kernel, grid, dim3(kThreads), 0, s,
                       (const int32_t*)tok->data, (const uint8_t*)wte->data,
                       (const uint32_t*)(sc ? sc->data : nullptr), (uint16_t*)x->data,
                       (uint32_t)rows, (uint32_t)n_embd, (int32_t)n_vocab, (int32_t)vocab_off);
    return hipPeekAtLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}

extern "C" int embed_q_layout(const RadParam* p, int n_p, int operand, const RadEncoding* enc,
                   const int* sel, const RadTensor* pl, int n, RadLayout* out) {
    (void)p; (void)n_p; (void)sel; (void)pl; (void)n; (void)out;
    if (operand != EQ_WTE && operand != EQ_SCALE) return RAD_E_UNSUPPORTED;
    if (operand == EQ_WTE) {
        /* the table: exactly our plain fp8 plane */
        if (!rad_enc_is(enc, "plain") || enc->n_planes != 1 || enc->plane[0].dtype != RAD_F8E4M3)
            return RAD_E_DTYPE;
        return RAD_E_UNSUPPORTED;
    }
    /* the scale: a plain f32 tensor of at least one element */
    if (!rad_enc_is(enc, "plain") || enc->n_planes != 1 || enc->plane[0].dtype != RAD_F32)
        return RAD_E_DTYPE;
    return RAD_E_UNSUPPORTED;
}
