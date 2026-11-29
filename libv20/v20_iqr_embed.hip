/* v20_iqr_embed.hip -- IQR embedding lookup for Vega 20 (MI60, gfx906, strictly wave64).
 *
 * Wave64 port of libr4d/r4d_iqr_embed.hip:
 *   - Block dim3(128) = 2 wave64s per (token, 128-element group).
 *   - Decodes u4/u5 (and u2..u7) L=12 fwht128 trellis-LUT embeddings (tcq_rows=256, kE4m3Tensor,
 *     rot=1), plus Table/Zero/Signed embedding forms from V20_IQR_EMBED_FORMS.
 *   - Exact ascending-stride LDS FWHT-128 (h = 1..64) and RTNE bf16 rounding, matching libref
 *     and libr4d bit-for-bit under -ffp-contract=off.
 */

#include "v20_common.h"
#include "v20_args.h"
#include "v20_iqr.h"

namespace {

using namespace v20_iqr;

__device__ __forceinline__ uint32_t bits_at(const uint8_t* p, uint64_t o, uint32_t n) {
    const uint8_t* b = p + (o >> 3);
    const uint32_t w = (uint32_t)b[0] | ((uint32_t)b[1] << 8) | ((uint32_t)b[2] << 16);
    return (w >> (o & 7u)) & ((1u << n) - 1u);
}

template <uint32_t KIND, uint32_t B, uint32_t LV, uint32_t L, uint32_t LRB, uint32_t SC, uint32_t ROT>
__global__ __launch_bounds__(128) void iqr_embed_kernel(
    const int32_t* __restrict__ tok, const uint8_t* __restrict__ W, uint16_t* __restrict__ x,
    uint32_t n_embd, int32_t n_vocab, int32_t vocab_off, uint32_t x_ld, uint32_t run, float mult) {
    constexpr Form f{ KIND, B, LV, L, LRB, SC, 0, ROT };
    __shared__ float s_v[128];

    const uint32_t m = (uint32_t)blockIdx.x;
    const uint32_t g = (uint32_t)blockIdx.y;
    const uint32_t t = (uint32_t)threadIdx.x;
    const uint32_t k = g * 128u + t;

    const int32_t id = tok[m] - vocab_off;
    uint16_t* dst    = x + (size_t)m * x_ld + k;
    if (id < 0 || id >= n_vocab) {
        *dst = 0u;
        return;
    }

    const EmbedOff o   = embed_off(f, n_vocab, n_embd);
    const uint32_t nkb = n_embd / 128u;
    const uint32_t r   = (uint32_t)id;

    auto code = [&](uint32_t row, uint32_t col) -> uint32_t {
        return bits_at(W + (size_t)row * o.codes_row, (uint64_t)col * B, B);
    };

    const int8_t* aux = (const int8_t*)(W + o.aux);
    int32_t v = 0;
    if constexpr (KIND == kTable) {
        v = (int32_t)aux[code(r, k)];
    } else if constexpr (KIND == kGrid) {
        v = (int32_t)aux[code(r, k >> LV) * (1u << LV) + (k & ((1u << LV) - 1u))];
    } else if constexpr (KIND == kZero) {
        v = (int32_t)code(r, k) - (int32_t)((const uint8_t*)aux)[(size_t)r * nkb + g];
    } else if constexpr (KIND == kSigned) {
        v = (int32_t)(code(r, k) << (32u - B)) >> (32u - B);
    } else {
        /* Tail-biting trellis over `run` rows (256 for tcq_rows=256). */
        constexpr uint32_t C = (L + B - 1u) / B;
        const uint32_t mask  = run - 1u;
        const uint32_t r0    = r & ~mask;
        uint32_t st = 0u;
#pragma unroll
        for (uint32_t q = C; q-- > 0u;) {
            const uint32_t rr = r0 + ((r - r0 + run - q) & mask);
            st = ((st << B) | code(rr, k)) & ((1u << L) - 1u);
        }
        v = (int32_t)aux[st];
    }

    uint16_t own;
    if constexpr (SC == kBf16) {
        own = (uint16_t)ldg_u16((const uint16_t*)(W + o.sc) + (size_t)r * nkb + g);
    } else {
        const float s2 = ldg_f32((const float*)(W + o.s2) + (SC == kE4m3Row ? r : 0u));
        own = f32_to_bf16(s2 * e4m3_to_f32((W + o.sc)[(size_t)r * nkb + g]));
    }

    uint16_t sb = own;
    if constexpr (LRB != 0u) {
        sb = (uint16_t)ldg_u16((const uint16_t*)(W + o.blk) + (size_t)(r >> LRB) * nkb + g);
        const float so  = bf16_to_f32(own);
        const float sbf = bf16_to_f32(sb);
        v = (sbf > 0.0f) ? (int32_t)rintf(__fmul_rn((float)v, __fdiv_rn(so, sbf))) : 0;
    }

    float val = __fmul_rn((float)v, bf16_to_f32(sb));

    if constexpr (ROT != 0u) {
        s_v[t] = val;
        __syncthreads();
#pragma unroll
        for (uint32_t h = 1u; h < 128u; h <<= 1) {
            const float a = s_v[t & ~h];
            const float b = s_v[t | h];
            const float y = (t & h) ? __fsub_rn(a, b) : __fadd_rn(a, b);
            __syncthreads();
            s_v[t] = y;
            __syncthreads();
        }
        val = s_v[t];
    }

    uint16_t bits = f32_to_bf16(val);
    if (mult != 1.0f) bits = f32_to_bf16(bf16_to_f32(bits) * mult);
    *dst = bits;
}

}  /* namespace */

enum { EL_TOK = 0, EL_WTE = 1, EL_X = 2 };

extern "C" int v20_rad_embed_lookup_iqr(const RadArgs* a, RadStream stream) {
    if (!a) return V20_NO(RAD_E_INVAL);
    const RadTensor* tok = v20_opt(a, EL_TOK);
    const RadTensor* wte = v20_opt(a, EL_WTE);
    const RadTensor* x   = v20_opt(a, EL_X);
    if (!tok || !wte || !x) return V20_NO(RAD_E_INVAL);
    if (!v20_is_i32(tok) || !v20_is_bf16(x) || !is_weight_dtype(wte->dtype))
        return V20_NO(RAD_E_DTYPE);
    if (!v20_contig(tok)) return V20_NO(RAD_E_STRIDE);

    const long long n_embd  = v20_geti_or(a, "n_embd", 0);
    const long long n_vocab = v20_geti_or(a, "n_vocab", 0);
    const long long voff    = v20_geti_or(a, "vocab_offset", 0);
    if (n_embd <= 0 || (n_embd % 128) != 0 || n_vocab <= 0 || voff < 0)
        return V20_NO(RAD_E_SHAPE);

    long long M = 0;
    const long long x_ld = v20_rows_pitch(x, n_embd, &M);
    if (x_ld < n_embd) return V20_NO(RAD_E_STRIDE);
    if (M <= 0 || v20_numel(tok) < M) return V20_NO(RAD_E_SHAPE);

    const float mult     = (float)v20_getf(a, "mult", 1.0);
    const uint32_t wword = wte->dtype & kWordMask;
    const uint32_t kw    = kernel_word(wword);
    const Form f         = form(wword);

    uint32_t run = 256u;
    if (f.kind == kTrellis) {
        if (f.lrun < 4u || f.lrun > 15u) return V20_NO(RAD_E_SHAPE);
        run = 1u << f.lrun;
        if ((n_vocab % (long long)run) != 0) return V20_NO(RAD_E_SHAPE);
    }

    const dim3 grid((unsigned)M, (unsigned)(n_embd / 128));
    const hipStream_t st = (hipStream_t)stream;

#define V20_IQR_EGO(k, b, lv, l, lrb, sc, rot_)                                                   \
    if (kw == word(Form{ k, b, lv, l, lrb, sc, 0, rot_ })) {                                      \
        iqr_embed_kernel<k, b, lv, l, lrb, sc, rot_><<<grid, dim3(128), 0, st>>>(                 \
            (const int32_t*)v20_p(tok), (const uint8_t*)v20_p(wte), (uint16_t*)v20_wp(x),         \
            (uint32_t)n_embd, (int32_t)n_vocab, (int32_t)voff, (uint32_t)x_ld, run, mult);        \
    } else
    V20_IQR_EMBED_FORMS(V20_IQR_EGO) { return V20_NO(RAD_E_UNSUPPORTED); }
#undef V20_IQR_EGO

    return hipGetLastError() == hipSuccess ? RAD_OK : V20_NO(RAD_E_DEVICE);
}
