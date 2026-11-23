// embed_lookup over an IQR table (r4d_iqr.h's embed_off): the gather decodes each requested row
// from its codes, so VRAM holds the table at its codes' width.
//
// ref_embed_lookup's contract (r4d_model_bf16.hip's embed_lookup_kernel): x[m] is the table's row
// tok[m] - vocab_offset, a zero row for an id outside this rank's rows, times `mult` with one
// rounding. A row's value is the form's int8 value times its (row, 128) scale in f32, the 128-wide
// Hadamard undone in f32 on a rotated table (libquant's butterfly order: span 1, 2, .., 64, each
// pair (a, b) to (a + b, a - b)), rounded to bf16 to nearest even: the values the table's bf16
// widening at load produced, bit for bit.
//
// embed_lookup_vocab gathers the same rows from a table stored as up to four width classes of the
// vocabulary's rows, each class a table of these forms, found through the vocabulary-weighted
// head's row map (below).

#include "r4d.h"
#include "r4d_args.h"
#include "r4d_emit.h"
#include "r4d_fp8_wmma.h"
#include "r4d_iqr.h"
#include "r4d_iqr_dec.h"

namespace {

using namespace r4d_iqr;
using namespace r4d_iqr_dev;

/* `n` <= 16 bits of a byte stream from bit `o`. */
__device__ __forceinline__ uint32_t bits_at(const uint8_t* p, uint64_t o, uint32_t n) {
    const uint8_t* b = p + (o >> 3);
    const uint32_t w = (uint32_t)b[0] | (uint32_t)b[1] << 8 | (uint32_t)b[2] << 16;
    return (w >> (o & 7u)) & ((1u << n) - 1u);
}

/* Column g * 128 + t of row r of a table of `rows` rows, as bf16 bits: the block's 128 threads
 * call it together (the rotation's butterflies meet in `s_v`). */
template <uint32_t KIND, uint32_t B, uint32_t LV, uint32_t L, uint32_t LRB, uint32_t SC, uint32_t ROT>
__device__ __forceinline__ uint16_t embed_value(const uint8_t* __restrict__ W, uint32_t rows,
                                                uint32_t n_embd, uint32_t r, uint32_t g, uint32_t t,
                                                float* s_v, float mult) {
    constexpr Form f{ KIND, B, LV, L, LRB, SC, 0, ROT };
    const uint32_t k = g * 128u + t;
    const EmbedOff o = embed_off(f, rows, n_embd);
    const uint32_t nkb = n_embd / 128u;
    auto code = [&](uint32_t row, uint32_t col) {
        return bits_at(W + (size_t)row * o.codes_row, (uint64_t)col * B, B);
    };
    const int8_t* aux = (const int8_t*)(W + o.aux);
    int32_t v;
    if constexpr (KIND == kTable) {
        v = aux[code(r, k)];
    } else if constexpr (KIND == kGrid) {
        v = aux[code(r, k >> LV) * (1u << LV) + (k & ((1u << LV) - 1u))];
    } else if constexpr (KIND == kZero) {
        v = (int32_t)code(r, k) - (int32_t)((const uint8_t*)aux)[(size_t)r * nkb + g];
    } else if constexpr (KIND == kSigned) {
        v = (int32_t)(code(r, k) << (32u - B)) >> (32u - B);
    } else {
        /* The trellis: row r's state is its last ceil(L/B) codes in its column, the run's 256
         * rows wrapping (the launch refuses another run). */
        constexpr uint32_t C = (L + B - 1) / B, run = 256u;
        const uint32_t r0 = r / run * run;
        uint32_t st = 0;
#pragma unroll
        for (uint32_t q = C; q-- > 0;) {
            const uint32_t rr = r0 + (r - r0 + run - q) % run;
            st = ((st << B) | code(rr, k)) & ((1u << L) - 1u);
        }
        v = aux[st];
    }
    /* The row's scale as bf16 bits: its own, or its block's on a tcq_rb grid, against which the
     * value is rint(v * own / B). */
    uint32_t own;
    if constexpr (SC == kBf16) {
        own = ((const uint16_t*)(W + o.sc))[(size_t)r * nkb + g];
    } else {
        const float s2 = ((const float*)(W + o.s2))[SC == kE4m3Row ? r : 0u];
        own = bf16_bits(s2 * e4m3((W + o.sc)[(size_t)r * nkb + g]));
    }
    uint32_t sb = own;
    if constexpr (LRB != 0) {
        sb = ((const uint16_t*)(W + o.blk))[(size_t)(r >> LRB) * nkb + g];
        const float so = __uint_as_float(own << 16), sbf = __uint_as_float(sb << 16);
        v = sbf > 0.0f ? (int32_t)rintf(__fmul_rn((float)v, __fdiv_rn(so, sbf))) : 0;
    }
    float val = __fmul_rn((float)v, __uint_as_float(sb << 16));
    if constexpr (ROT != 0) {
        s_v[t] = val;
        __syncthreads();
#pragma unroll
        for (uint32_t h = 1; h < 128u; h <<= 1) {
            const float a = s_v[t & ~h], b = s_v[t | h];
            const float y = (t & h) ? __fsub_rn(a, b) : __fadd_rn(a, b);
            __syncthreads();
            s_v[t] = y;
            __syncthreads();
        }
        val = s_v[t];
    }
    uint32_t bits = bf16_bits(val);
    if (mult != 1.0f) bits = f32_to_bf16(__uint_as_float(bits << 16) * mult);
    return (uint16_t)bits;
}

template <uint32_t KIND, uint32_t B, uint32_t LV, uint32_t L, uint32_t LRB, uint32_t SC, uint32_t ROT>
__global__ __launch_bounds__(128) void iqr_embed_kernel(const int32_t* __restrict__ tok,
                                                        const uint8_t* __restrict__ W,
                                                        uint16_t* __restrict__ x, uint32_t n_embd,
                                                        int32_t n_vocab, int32_t vocab_off,
                                                        uint32_t x_ld, float mult) {
    __shared__ float s_v[128];
    const uint32_t m = blockIdx.x, g = blockIdx.y, t = threadIdx.x, k = g * 128u + t;
    const int32_t id = tok[m] - vocab_off;
    uint16_t* dst = x + (size_t)m * x_ld + k;
    if (id < 0 || id >= n_vocab) {
        *dst = 0;
        return;
    }
    *dst = embed_value<KIND, B, LV, L, LRB, SC, ROT>(W, (uint32_t)n_vocab, n_embd, (uint32_t)id, g,
                                                     t, s_v, mult);
}

/* ---- embed_lookup_vocab: the table as width classes of the vocabulary's rows -------------------
 *
 * Each class a table of its own rows in one of the forms above, and `vrow` each of the rank's ids'
 * class width (top four bits) and row in the class's whole tensor (bits 0 .. 27), of which this
 * rank holds rows [rank * rows, (rank + 1) * rows), rank = vocab_offset / n_vocab: the head's map
 * (r4d_logits_vocab.hip). One launch a class, every block finding its token's class: the class's
 * own launch decodes the row, class 0's writes the zero row of a token no class holds (padding,
 * another rank's id, a width no class has, a row off this rank), so each row is written once. */
constexpr uint32_t kVMaxClass = 4;

struct VCls {
    uint32_t bits[kVMaxClass];   /* code width */
    uint32_t rows[kVMaxClass];   /* rows on this rank */
    uint32_t n;                  /* classes */
};

template <uint32_t KIND, uint32_t B, uint32_t LV, uint32_t L, uint32_t LRB, uint32_t SC, uint32_t ROT>
__global__ __launch_bounds__(128) void iqr_embed_vocab_kernel(const int32_t* __restrict__ tok,
                                                              const int32_t* __restrict__ vrow,
                                                              const uint8_t* __restrict__ W,
                                                              uint16_t* __restrict__ x, VCls cls,
                                                              uint32_t ci, uint32_t n_embd,
                                                              int32_t n_vocab, int32_t vocab_off,
                                                              uint32_t x_ld, float mult) {
    __shared__ float s_v[128];
    const uint32_t m = blockIdx.x, g = blockIdx.y, t = threadIdx.x, k = g * 128u + t;
    const int32_t id = tok[m] - vocab_off;
    uint16_t* dst = x + (size_t)m * x_ld + k;
    /* the token's class (kVMaxClass: none) and row on this rank, uniform across the block; the
     * classes read at constant indices, so the argument block is never indexed at run time */
    uint32_t own = kVMaxClass, j = 0, rc = 0;
    if (id >= 0 && id < n_vocab) {
        const uint32_t w = (uint32_t)vrow[id], b = w >> 28;
        const uint32_t rank = (uint32_t)vocab_off / (uint32_t)n_vocab;
#pragma unroll
        for (uint32_t c = 0; c < kVMaxClass; ++c)
            if (c < cls.n && cls.bits[c] == b) {
                const uint32_t jj = (w & 0x0FFFFFFFu) - rank * cls.rows[c];
                if (jj < cls.rows[c]) {
                    own = c;
                    j = jj;
                    rc = cls.rows[c];
                }
            }
    }
    if (own != ci) {
        if (own == kVMaxClass && ci == 0u) *dst = 0;
        return;
    }
    *dst = embed_value<KIND, B, LV, L, LRB, SC, ROT>(W, rc, n_embd, j, g, t, s_v, mult);
}

}  // namespace

enum { EL_TOK = 0, EL_WTE, EL_X };

extern "C" int r4d_rad_embed_lookup_iqr(const RadArgs* a, RadStream stream) {
    const RadTensor* tok = r4d_opt(a, EL_TOK);
    const RadTensor* wte = r4d_opt(a, EL_WTE);
    const RadTensor* x = r4d_opt(a, EL_X);
    if (!tok || !wte || !x) return R4D_NO(RAD_E_INVAL);
    if (tok->dtype != RAD_I32 || x->dtype != RAD_BF16 || !is_weight_dtype(wte->dtype))
        return R4D_NO(RAD_E_DTYPE);
    if (!r4d_contig(tok)) return R4D_NO(RAD_E_STRIDE);
    const long long n_embd = r4d_geti_or(a, "n_embd", 0), n_vocab = r4d_geti_or(a, "n_vocab", 0);
    const long long voff = r4d_geti_or(a, "vocab_offset", 0);
    if (n_embd <= 0 || n_embd % 128 || n_vocab <= 0 || voff < 0) return R4D_NO(RAD_E_SHAPE);
    long long M = 0;
    const long long x_ld = r4d_rows_pitch(x, n_embd, &M);
    if (x_ld < 0) return R4D_NO(RAD_E_STRIDE);
    if (M <= 0 || r4d_numel(tok) < M) return R4D_NO(RAD_E_SHAPE);
    const float mult = (float)r4d_getf(a, "mult", 1.0);
    const uint32_t kw = kernel_word(wte->dtype & kWordMask);
    const Form f = form(wte->dtype & kWordMask);
    /* The run, which the kernel assumes, is libquant's tcq_rows = 256. */
    if (f.kind == kTrellis && f.lrun != 8u) return R4D_NO(RAD_E_SHAPE);
    const dim3 grid((uint32_t)M, (uint32_t)(n_embd / 128));
    int rc = RAD_E_UNSUPPORTED;
#define R4D_IQR_EGO(k, b, lv, l, lrb, sc, r)                                                     \
    if (kw == word(Form{ k, b, lv, l, lrb, sc, 0, r }))                                          \
        rc = R4D_EMIT(stream, (iqr_embed_kernel<k, b, lv, l, lrb, sc, r>), grid, dim3(128), 0,     \
                      (const int32_t*)tok->data, (const uint8_t*)wte->data, (uint16_t*)x->data,   \
                      (uint32_t)n_embd, (int32_t)n_vocab, (int32_t)voff, (uint32_t)x_ld, mult);   \
    else
    R4D_IQR_EMBED_FORMS(R4D_IQR_EGO) { return R4D_NO(RAD_E_UNSUPPORTED); }
#undef R4D_IQR_EGO
    return rc == RAD_OK && hipGetLastError() == hipSuccess ? RAD_OK : R4D_NO(RAD_E_DEVICE);
}

/* Operand order: the tokens, a weight a class, the map, the output (r4d_rows.cpp's oEmbedVocab). */
enum { EV_TOK = 0, EV_W0 = 1, EV_MAP = EV_W0 + (int)kVMaxClass, EV_X };

extern "C" int r4d_rad_embed_lookup_vocab_iqr(const RadArgs* a, RadStream stream) {
    const RadTensor* tok = r4d_opt(a, EV_TOK);
    const RadTensor* map = r4d_opt(a, EV_MAP);
    const RadTensor* x = r4d_opt(a, EV_X);
    if (!tok || !map || !x) return R4D_NO(RAD_E_INVAL);
    if (tok->dtype != RAD_I32 || map->dtype != RAD_I32 || x->dtype != RAD_BF16)
        return R4D_NO(RAD_E_DTYPE);
    if (!r4d_contig(tok) || !r4d_contig(map)) return R4D_NO(RAD_E_STRIDE);
    const long long n_embd = r4d_geti_or(a, "n_embd", 0), n_vocab = r4d_geti_or(a, "n_vocab", 0);
    const long long voff = r4d_geti_or(a, "vocab_offset", 0);
    if (n_embd <= 0 || n_embd % 128 || n_vocab <= 0 || voff < 0 || voff + n_vocab > 0x7FFFFFFFll)
        return R4D_NO(RAD_E_SHAPE);
    if (r4d_numel(map) != n_vocab) return R4D_NO(RAD_E_SHAPE);
    long long M = 0;
    const long long x_ld = r4d_rows_pitch(x, n_embd, &M);
    if (x_ld < 0) return R4D_NO(RAD_E_STRIDE);
    if (M <= 0 || r4d_numel(tok) < M) return R4D_NO(RAD_E_SHAPE);
    const float mult = (float)r4d_getf(a, "mult", 1.0);

    /* The classes: w<i> with rows<i> > 0, in order from class 0, of distinct widths. */
    static const char* kRows[kVMaxClass] = { "rows0", "rows1", "rows2", "rows3" };
    VCls cls{};
    const RadTensor* w[kVMaxClass] = {};
    uint32_t kw[kVMaxClass] = {};
    bool gap = false;
    for (uint32_t i = 0; i < kVMaxClass; ++i) {
        const RadTensor* wi = r4d_opt(a, EV_W0 + (int)i);
        const long long n = r4d_geti_or(a, kRows[i], 0);
        if (!wi && n == 0) {
            gap = true;
            continue;
        }
        if (gap || !wi) return R4D_NO(RAD_E_INVAL);
        /* the map's row field is 28 bits of the whole tensor's rows */
        if (n <= 0 || (voff / n_vocab + 1) * n > 0x10000000ll) return R4D_NO(RAD_E_SHAPE);
        if (!is_weight_dtype(wi->dtype) || !embed_built(wi->dtype & kWordMask))
            return R4D_NO(RAD_E_DTYPE);
        const Form f = form(wi->dtype & kWordMask);
        /* The run, which the kernel assumes, is libquant's tcq_rows = 256, whole in a class. */
        if (f.kind == kTrellis && (f.lrun != 8u || n % 256)) return R4D_NO(RAD_E_SHAPE);
        if (wi->shape[0] != n || wi->shape[1] != n_embd) return R4D_NO(RAD_E_SHAPE);
        if (!r4d_aligned(wi->data, 16)) return R4D_NO(RAD_E_ALIGN);
        for (uint32_t q = 0; q < cls.n; ++q)
            if (cls.bits[q] == f.bits) return R4D_NO(RAD_E_SHAPE);
        w[i] = wi;
        kw[i] = kernel_word(wi->dtype & kWordMask);
        cls.bits[i] = f.bits;
        cls.rows[i] = (uint32_t)n;
        cls.n = i + 1;
    }
    if (cls.n == 0) return R4D_NO(RAD_E_INVAL);

    const dim3 grid((uint32_t)M, (uint32_t)(n_embd / 128));
    for (uint32_t i = 0; i < cls.n; ++i) {
        int rc = RAD_E_UNSUPPORTED;
#define R4D_IQR_EVGO(k, b, lv, l, lrb, sc, r)                                                     \
        if (kw[i] == word(Form{ k, b, lv, l, lrb, sc, 0, r }))                                    \
            rc = R4D_EMIT(stream, (iqr_embed_vocab_kernel<k, b, lv, l, lrb, sc, r>), grid,         \
                          dim3(128), 0, (const int32_t*)tok->data, (const int32_t*)map->data,    \
                          (const uint8_t*)w[i]->data, (uint16_t*)x->data, cls, i,               \
                          (uint32_t)n_embd, (int32_t)n_vocab, (int32_t)voff, (uint32_t)x_ld,    \
                          mult);                                                                 \
        else
        R4D_IQR_EMBED_FORMS(R4D_IQR_EVGO) { return R4D_NO(RAD_E_UNSUPPORTED); }
#undef R4D_IQR_EVGO
        if (rc != RAD_OK) return R4D_NO(RAD_E_DEVICE);
    }
    return hipGetLastError() == hipSuccess ? RAD_OK : R4D_NO(RAD_E_DEVICE);
}
