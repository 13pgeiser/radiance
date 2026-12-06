/* multilingual_guard.cpp -- Zero-KL Gated Rank-2 Margin Multilingual Vocab Guard.
 *
 * Credit: Derived from and validated against `LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA`
 * (Apache 2.0).
 */
#include "multilingual_guard.h"
#include "../text/tokenizer.h"

#include "../rad_core.h"
#include "../util/simd.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#endif

namespace rad {
namespace {

static constexpr char    kMagic[8]      = { 'Q', '4', 'M', 'G', '0', '0', '0', '1' };
static constexpr int32_t kMaxDModel     = 65536;
static constexpr int32_t kMaxVocab      = 4194304;
static constexpr size_t  kMaxFileBytes  = 64u * 1024u * 1024u;
static constexpr int32_t kTileElems     = 1024;

inline uint16_t read_u16_le(const uint8_t* p) {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

inline uint32_t read_u32_le(const uint8_t* p) {
    return (uint32_t)p[0] |
           ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) |
           ((uint32_t)p[3] << 24);
}

inline float read_f32_le(const uint8_t* p) {
    const uint32_t u = read_u32_le(p);
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

inline float bf16_to_f32(uint16_t u) {
    const uint32_t bits = (uint32_t)u << 16;
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(float));
    return f;
}

inline float f16_to_f32(uint16_t h) {
    const uint32_t sign = ((uint32_t)h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            uint32_t m = mant;
            int32_t  e = -14;
            while ((m & 0x0400u) == 0) { m <<= 1; --e; }
            m &= 0x03FFu;
            bits = sign | ((uint32_t)(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(float));
    return f;
}

inline float dot_f32_row(const float* __restrict__ a, const float* __restrict__ b, int32_t n) {
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    int32_t i = 0;
    for (; i + 4 <= n; i += 4) {
        s0 += a[i]     * b[i];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
    }
    float s = (s0 + s1) + (s2 + s3);
    for (; i < n; ++i) s += a[i] * b[i];
    return s;
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx2,fma")))
static inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s  = _mm_add_ps(lo, hi);
    __m128 sh = _mm_movehdup_ps(s);
    s = _mm_add_ps(s, sh);
    sh = _mm_movehl_ps(sh, s);
    return _mm_cvtss_f32(_mm_add_ss(s, sh));
}

__attribute__((target("avx2,fma")))
static void project_tile_avx2(const float* __restrict__ A, int32_t K, int32_t D,
                              const float* __restrict__ tile, int32_t base, int32_t n,
                              float* __restrict__ out_scores) {
    int32_t k = 0;
    for (; k + 4 <= K; k += 4) {
        const float* __restrict__ r0 = A + (size_t)(k + 0) * (size_t)D + (size_t)base;
        const float* __restrict__ r1 = A + (size_t)(k + 1) * (size_t)D + (size_t)base;
        const float* __restrict__ r2 = A + (size_t)(k + 2) * (size_t)D + (size_t)base;
        const float* __restrict__ r3 = A + (size_t)(k + 3) * (size_t)D + (size_t)base;
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        int32_t i = 0;
        for (; i + 8 <= n; i += 8) {
            const __m256 x = _mm256_loadu_ps(tile + i);
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(r0 + i), x, a0);
            a1 = _mm256_fmadd_ps(_mm256_loadu_ps(r1 + i), x, a1);
            a2 = _mm256_fmadd_ps(_mm256_loadu_ps(r2 + i), x, a2);
            a3 = _mm256_fmadd_ps(_mm256_loadu_ps(r3 + i), x, a3);
        }
        float s0 = hsum256_ps(a0), s1 = hsum256_ps(a1), s2 = hsum256_ps(a2), s3 = hsum256_ps(a3);
        for (; i < n; ++i) {
            const float x = tile[i];
            s0 += r0[i] * x; s1 += r1[i] * x; s2 += r2[i] * x; s3 += r3[i] * x;
        }
        out_scores[k + 0] += s0;
        out_scores[k + 1] += s1;
        out_scores[k + 2] += s2;
        out_scores[k + 3] += s3;
    }
    for (; k < K; ++k) {
        const float* __restrict__ r0 = A + (size_t)k * (size_t)D + (size_t)base;
        __m256 a0 = _mm256_setzero_ps();
        int32_t i = 0;
        for (; i + 8 <= n; i += 8)
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(r0 + i), _mm256_loadu_ps(tile + i), a0);
        float s0 = hsum256_ps(a0);
        for (; i < n; ++i) s0 += r0[i] * tile[i];
        out_scores[k] += s0;
    }
}

__attribute__((target("avx512f")))
static void project_tile_avx512(const float* __restrict__ A, int32_t K, int32_t D,
                                const float* __restrict__ tile, int32_t base, int32_t n,
                                float* __restrict__ out_scores) {
    int32_t k = 0;
    for (; k + 4 <= K; k += 4) {
        const float* __restrict__ r0 = A + (size_t)(k + 0) * (size_t)D + (size_t)base;
        const float* __restrict__ r1 = A + (size_t)(k + 1) * (size_t)D + (size_t)base;
        const float* __restrict__ r2 = A + (size_t)(k + 2) * (size_t)D + (size_t)base;
        const float* __restrict__ r3 = A + (size_t)(k + 3) * (size_t)D + (size_t)base;
        __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
        __m512 a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
        int32_t i = 0;
        for (; i + 16 <= n; i += 16) {
            const __m512 x = _mm512_loadu_ps(tile + i);
            a0 = _mm512_fmadd_ps(_mm512_loadu_ps(r0 + i), x, a0);
            a1 = _mm512_fmadd_ps(_mm512_loadu_ps(r1 + i), x, a1);
            a2 = _mm512_fmadd_ps(_mm512_loadu_ps(r2 + i), x, a2);
            a3 = _mm512_fmadd_ps(_mm512_loadu_ps(r3 + i), x, a3);
        }
        float s0 = _mm512_reduce_add_ps(a0), s1 = _mm512_reduce_add_ps(a1);
        float s2 = _mm512_reduce_add_ps(a2), s3 = _mm512_reduce_add_ps(a3);
        for (; i < n; ++i) {
            const float x = tile[i];
            s0 += r0[i] * x; s1 += r1[i] * x; s2 += r2[i] * x; s3 += r3[i] * x;
        }
        out_scores[k + 0] += s0;
        out_scores[k + 1] += s1;
        out_scores[k + 2] += s2;
        out_scores[k + 3] += s3;
    }
    for (; k < K; ++k) {
        const float* __restrict__ r0 = A + (size_t)k * (size_t)D + (size_t)base;
        __m512 a0 = _mm512_setzero_ps();
        int32_t i = 0;
        for (; i + 16 <= n; i += 16)
            a0 = _mm512_fmadd_ps(_mm512_loadu_ps(r0 + i), _mm512_loadu_ps(tile + i), a0);
        float s0 = _mm512_reduce_add_ps(a0);
        for (; i < n; ++i) s0 += r0[i] * tile[i];
        out_scores[k] += s0;
    }
}
#endif

inline void project_tile_f32(const float* __restrict__ A, int32_t K, int32_t D,
                             const float* __restrict__ tile, int32_t base, int32_t n,
                             float* __restrict__ out_scores) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    const int lvl = simd::level();
    if (lvl >= simd::kAvx512) {
        project_tile_avx512(A, K, D, tile, base, n, out_scores);
        return;
    }
    if (lvl >= simd::kAvx2) {
        project_tile_avx2(A, K, D, tile, base, n, out_scores);
        return;
    }
#endif
    for (int32_t k = 0; k < K; ++k) {
        out_scores[k] += dot_f32_row(A + (size_t)k * (size_t)D + (size_t)base, tile, n);
    }
}

/* Tie-breaking order matching Radiance Sampler: higher logit wins; ties break to lower id. */
struct CandItem {
    int32_t idx; /* original slot index in caller array (or token id for full logits) */
    int32_t id;  /* global token id */
    float   val; /* raw or scaled logit */
};

/* Returns true if `a` is BETTER than `b` (min-heap root keeps the worst candidate so it can be
 * evicted whenever a better candidate arrives). */
inline bool cand_better(const CandItem& a, const CandItem& b) {
    if (a.val != b.val) return a.val > b.val;
    return a.id < b.id;
}

inline void heap_sift_down(CandItem* h, int32_t n, int32_t i) {
    for (;;) {
        int32_t worst = i;
        const int32_t l = 2 * i + 1;
        const int32_t r = l + 1;
        if (l < n && cand_better(h[worst], h[l])) worst = l;
        if (r < n && cand_better(h[worst], h[r])) worst = r;
        if (worst == i) break;
        std::swap(h[i], h[worst]);
        i = worst;
    }
}

inline void heap_sift_up(CandItem* h, int32_t i) {
    while (i > 0) {
        const int32_t p = (i - 1) >> 1;
        if (!cand_better(h[p], h[i])) break;
        std::swap(h[p], h[i]);
        i = p;
    }
}

/* Select up to `k` best finite candidates from `(cand_ids, cand_logits, n_cand)` into `out[0..k)`
 * with zero heap allocations. */
int32_t select_top_candidates(const int32_t* cand_ids, const float* cand_logits,
                              int32_t n_cand, int32_t n_vocab, int32_t k,
                              CandItem* out) {
    int32_t m = 0;
    for (int32_t i = 0; i < n_cand; ++i) {
        const int32_t id = cand_ids[i];
        const float   v  = cand_logits[i];
        if (id < 0 || id >= n_vocab || !std::isfinite(v)) continue;
        const CandItem item{ i, id, v };
        if (m < k) {
            out[m] = item;
            heap_sift_up(out, m);
            ++m;
        } else if (cand_better(item, out[0])) {
            out[0] = item;
            heap_sift_down(out, m, 0);
        }
    }
    return m;
}

/* Select up to `k` best finite logits from full-vocab `logits[0..n_vocab)` into `out[0..k)`
 * with zero heap allocations. */
int32_t select_top_vocab(const float* logits, int32_t n_vocab, int32_t k, CandItem* out) {
    int32_t m = 0;
    for (int32_t id = 0; id < n_vocab; ++id) {
        const float v = logits[id];
        if (!std::isfinite(v)) continue;
        const CandItem item{ id, id, v };
        if (m < k) {
            out[m] = item;
            heap_sift_up(out, m);
            ++m;
        } else if (cand_better(item, out[0])) {
            out[0] = item;
            heap_sift_down(out, m, 0);
        }
    }
    return m;
}

/* Compute Rank-2 True-Native-Script Competitive Margin weight `w_margin` in `[0, 1]` and
 * per-candidate penalties `pen_out[0..m)`. Returns false if the guard abstains (exact 0 delta). */
bool eval_margin_tie_breaker(const MultilingualGuard& guard,
                             const MultilingualGuardConfig& cfg,
                             MultilingualGuardState& state,
                             int32_t k_act, float g,
                             const CandItem* items, int32_t m,
                             float logit_scale,
                             float* pen_out,
                             float* w_margin_out,
                             int32_t* top1_id_out) {
    if (m <= 0 || k_act < 0 || k_act >= guard.n_groups() || !(g > 0.0f) ||
        !std::isfinite(g) || !(logit_scale > 0.0f) || !std::isfinite(logit_scale))
        return false;

    const uint8_t* tc = guard.token_class();
    int32_t top1_j = 0;
    float   z_top  = items[0].val * logit_scale;
    float   raw_z[kMultilingualGuardMaxTopK];
    uint8_t cls_buf[kMultilingualGuardMaxTopK];

    for (int32_t j = 0; j < m; ++j) {
        const float rz = items[j].val * logit_scale;
        if (!std::isfinite(rz)) return false;
        raw_z[j] = rz;
        if (j > 0 && (rz > z_top || (rz == z_top && items[j].id < items[top1_j].id))) {
            z_top = rz;
            top1_j = j;
        }
        const uint8_t c = tc[items[j].id];
        cls_buf[j] = c;
        float pen = guard.lut_penalty(c, k_act);
        if (cfg.enable_prompt_relax && state.is_prompt_relaxed(c)) pen = 0.0f;
        /* Strictly non-positive penalty invariant (zero sign inversion). */
        pen_out[j] = pen < 0.0f ? pen : 0.0f;
    }
    if (top1_id_out) *top1_id_out = items[top1_j].id;

    float w_margin = 1.0f;
    if (pen_out[top1_j] == 0.0f) {
        /* Top-1 is already native or neutral: gap = 0, safely damp foreign runner-ups. */
        w_margin = 1.0f;
    } else {
        /* Top-1 is FOREIGN: only intervene if a TRUE NATIVE-SCRIPT token (excluding always-zero
         * neutral punctuation/whitespace classes) is genuinely competitive within margin. */
        bool  has_native = false;
        float z_native   = -INFINITY;
        uint8_t is_nat[kMultilingualGuardMaxTopK];
        for (int32_t j = 0; j < m; ++j) {
            const uint8_t c = cls_buf[j];
            const bool nat = (pen_out[j] == 0.0f) &&
                             guard.is_true_native_class(c) &&
                             !(cfg.enable_prompt_relax && state.is_prompt_relaxed(c));
            is_nat[j] = nat ? 1u : 0u;
            if (nat && (!has_native || raw_z[j] > z_native)) {
                has_native = true;
                z_native   = raw_z[j];
            }
        }
        if (!has_native) {
            ++state.steps_margin_abstained;
            return false;
        }

        const float gap = std::max(0.0f, z_top - z_native);
        float p_native = 0.0f;
        if (cfg.native_prob_min > 0.0f) {
            double z_sum = 0.0, nat_sum = 0.0;
            for (int32_t j = 0; j < m; ++j) {
                const double w = std::exp((double)raw_z[j] - (double)z_top);
                z_sum += w;
                if (is_nat[j]) nat_sum += w;
            }
            p_native = (z_sum > 0.0) ? (float)(nat_sum / z_sum) : 0.0f;
        }

        if (gap <= cfg.margin_lo || (cfg.native_prob_min > 0.0f && p_native >= cfg.native_prob_min)) {
            w_margin = 1.0f;
        } else if (gap < cfg.margin_hi) {
            const float span = std::max(cfg.margin_hi - cfg.margin_lo, 1e-6f);
            w_margin = std::clamp((cfg.margin_hi - gap) / span, 0.0f, 1.0f);
        } else {
            ++state.steps_margin_abstained;
            return false;
        }
    }

    if (!(w_margin > 0.0f)) {
        ++state.steps_margin_abstained;
        return false;
    }
    *w_margin_out = w_margin;
    return true;
}

} /* anonymous namespace */

/* ------------------------------------------------------------------ MultilingualGuardConfig */

bool MultilingualGuardConfig::valid(std::string* why) const {
    auto fail = [&](const char* msg) {
        if (why) *why = msg;
        return false;
    };
    if (!std::isfinite(tau_on) || !std::isfinite(tau_off) ||
        !std::isfinite(scale_width) || !std::isfinite(ema_alpha) ||
        !std::isfinite(margin_lo) || !std::isfinite(margin_hi) ||
        !std::isfinite(native_prob_min) || !std::isfinite(switch_hysteresis))
        return fail("non-finite multilingual guard hyperparameter");
    if (tau_off < 0.0f || tau_on < tau_off)
        return fail("multilingual guard requires 0 <= tau_off <= tau_on");
    if (!(scale_width > 0.0f))
        return fail("multilingual guard requires scale_width > 0");
    if (!(ema_alpha > 0.0f) || ema_alpha > 1.0f)
        return fail("multilingual guard requires ema_alpha in (0, 1]");
    if (margin_lo < 0.0f || margin_hi < margin_lo)
        return fail("multilingual guard requires 0 <= margin_lo <= margin_hi");
    if (native_prob_min < 0.0f || native_prob_min > 1.0f)
        return fail("multilingual guard requires native_prob_min in [0, 1]");
    if (switch_hysteresis < 0.0f)
        return fail("multilingual guard requires switch_hysteresis >= 0");
    if (top_k < 1 || top_k > kMultilingualGuardMaxTopK)
        return fail("multilingual guard requires top_k in [1, 256]");
    return true;
}

/* ------------------------------------------------------------------ MultilingualGuardState */

void MultilingualGuardState::reset() {
    std::memset(ema_scores, 0, sizeof(ema_scores));
    ema_initialized        = false;
    active_group           = -1;
    schema_suspended       = false;
    in_code_fence          = false;
    in_tool_call           = false;
    external_suspended     = false;
    bt_run                 = 0;
    tilde_run              = 0;
    fence_char             = 0;
    tool_open_pos          = 0;
    tool_close_pos         = 0;
    std::memset(prompt_relaxed_mask, 0, sizeof(prompt_relaxed_mask));
    steps_total            = 0;
    steps_active           = 0;
    steps_suspended        = 0;
    steps_margin_abstained = 0;
    steps_margin_applied   = 0;
    top1_flips             = 0;
}

void MultilingualGuardState::observe_generated_text(std::string_view chunk) {
    static constexpr std::string_view kOpenTag  = "<tool_call>";
    static constexpr std::string_view kCloseTag = "</tool_call>";

    for (unsigned char ch : chunk) {
        if (in_tool_call) {
            if (ch == (unsigned char)kCloseTag[tool_close_pos]) {
                ++tool_close_pos;
                if (tool_close_pos == kCloseTag.size()) {
                    in_tool_call   = false;
                    tool_close_pos = 0;
                    tool_open_pos  = 0;
                }
            } else {
                tool_close_pos = (ch == '<') ? 1 : 0;
            }
            continue;
        }

        /* Track `<tool_call>` open tag outside fenced code blocks. */
        if (!in_code_fence) {
            if (ch == (unsigned char)kOpenTag[tool_open_pos]) {
                ++tool_open_pos;
                if (tool_open_pos == kOpenTag.size()) {
                    in_tool_call   = true;
                    tool_open_pos  = 0;
                    tool_close_pos = 0;
                    bt_run         = 0;
                    tilde_run      = 0;
                    continue;
                }
            } else {
                tool_open_pos = (ch == '<') ? 1 : 0;
            }
        }

        /* Track ``` and ~~~ code-fence toggles across arbitrary chunk boundaries. */
        if (ch == '`') {
            tilde_run = 0;
            if (!in_code_fence || fence_char == '`') {
                ++bt_run;
                if (bt_run == 3) {
                    in_code_fence = !in_code_fence;
                    fence_char    = in_code_fence ? '`' : 0;
                    bt_run        = 0;
                    tool_open_pos = 0;
                }
            }
        } else if (ch == '~') {
            bt_run = 0;
            if (!in_code_fence || fence_char == '~') {
                ++tilde_run;
                if (tilde_run == 3) {
                    in_code_fence = !in_code_fence;
                    fence_char    = in_code_fence ? '~' : 0;
                    tilde_run     = 0;
                    tool_open_pos = 0;
                }
            }
        } else {
            bt_run    = 0;
            tilde_run = 0;
        }
    }
}

void MultilingualGuardState::init_prompt_relax(const MultilingualGuard& guard,
                                               const int32_t* prompt_tokens,
                                               size_t n_prompt) {
    std::memset(prompt_relaxed_mask, 0, sizeof(prompt_relaxed_mask));
    if (!guard.loaded() || !prompt_tokens || n_prompt == 0) return;

    const int32_t  nv = guard.n_vocab();
    const uint8_t* tc = guard.token_class();
    uint32_t counts[kMultilingualGuardMaxClasses]{};
    int32_t  distinct = 0;
    int32_t  dom_cls  = -1;
    uint32_t dom_cnt  = 0;

    for (size_t i = 0; i < n_prompt; ++i) {
        const int32_t tok = prompt_tokens[i];
        if (tok < 0 || tok >= nv) continue;
        const uint8_t c = tc[tok];
        if (!guard.is_non_ascii_script_class(c)) continue;
        if (counts[c] == 0) ++distinct;
        ++counts[c];
        if (counts[c] > dom_cnt || (counts[c] == dom_cnt && (dom_cls < 0 || c < dom_cls))) {
            dom_cnt = counts[c];
            dom_cls = c;
        }
    }
    if (distinct < 2 || dom_cls < 0) return;

    const int32_t u = guard.n_classes();
    for (int32_t c = 0; c < u; ++c) {
        if (c != dom_cls && counts[c] >= 1)
            set_prompt_relaxed((uint8_t)c);
    }
}

/* ------------------------------------------------------------------ MultilingualGuard */

void MultilingualGuard::clear() {
    loaded_     = false;
    path_.clear();
    version_    = 0;
    n_groups_   = 0;
    d_model_    = 0;
    n_vocab_    = 0;
    n_classes_  = 0;
    file_bytes_ = 0;
    header_cfg_ = MultilingualGuardConfig{};
    a_proj_.clear();
    a_proj_bf16_.clear();
    token_class_.clear();
    class_lut_.clear();
    std::memset(class_is_script_, 0, sizeof(class_is_script_));
    std::memset(class_is_non_ascii_, 0, sizeof(class_is_non_ascii_));
}

int MultilingualGuard::load(const std::string& path, std::string* why) {
    clear();
    if (path.empty()) {
        if (why) *why = "multilingual guard path is empty";
        return RAD_E_INVAL;
    }

    /* Open non-blocking with O_CLOEXEC first so a FIFO/named pipe never blocks before fstat. */
    const int fd = ::open(path.c_str(), O_RDONLY | O_NONBLOCK | O_CLOEXEC);
    if (fd < 0) {
        if (why) *why = "could not open multilingual guard file: " + path;
        return RAD_E_IO;
    }
    struct stat st{};
    if (::fstat(fd, &st) != 0) {
        ::close(fd);
        if (why) *why = "could not stat multilingual guard file: " + path;
        return RAD_E_IO;
    }
    if (!S_ISREG(st.st_mode)) {
        ::close(fd);
        if (why) *why = "multilingual guard path is not a regular file: " + path;
        return RAD_E_INVAL;
    }
    if (st.st_size < (off_t)kMultilingualGuardHeaderBytes) {
        ::close(fd);
        if (why) *why = "multilingual guard file is truncated (< 64-byte header): " + path;
        return RAD_E_FORMAT;
    }
    if ((uint64_t)st.st_size > (uint64_t)kMaxFileBytes) {
        ::close(fd);
        if (why) *why = "multilingual guard file exceeds 64 MiB safety cap: " + path;
        return RAD_E_FORMAT;
    }

    const size_t fsz = (size_t)st.st_size;
    std::vector<uint8_t> buf(fsz);
    size_t got = 0;
    while (got < fsz) {
        const ssize_t n = ::read(fd, buf.data() + got, fsz - got);
        if (n < 0) {
            if (errno == EINTR) continue;
            ::close(fd);
            if (why) *why = "read error on multilingual guard file: " + path;
            return RAD_E_IO;
        }
        if (n == 0) break;
        got += (size_t)n;
    }
    uint8_t extra_byte = 0;
    ssize_t extra = 0;
    do {
        extra = ::read(fd, &extra_byte, 1);
    } while (extra < 0 && errno == EINTR);
    ::close(fd);
    if (got != fsz || extra != 0) {
        if (why) *why = "short, growing, or failed read on multilingual guard file: " + path;
        return RAD_E_IO;
    }
    return load_memory(buf.data(), buf.size(), path, why);
}

int MultilingualGuard::load_memory(const void* data, size_t size,
                                   const std::string& label, std::string* why) {
    clear();
    auto fail = [&](int code, const std::string& msg) {
        clear();
        if (why) *why = label + ": " + msg;
        return code;
    };

    if (!data || size < kMultilingualGuardHeaderBytes)
        return fail(RAD_E_FORMAT, "truncated header (need >= 64 bytes)");
    if (size > kMaxFileBytes)
        return fail(RAD_E_FORMAT, "payload exceeds 64 MiB safety limit");

    const uint8_t* p = static_cast<const uint8_t*>(data);
    if (std::memcmp(p, kMagic, sizeof(kMagic)) != 0)
        return fail(RAD_E_FORMAT, "bad magic (expected 'Q4MG0001')");

    const uint32_t ver   = read_u32_le(p + 8);
    const uint32_t K     = read_u32_le(p + 12);
    const uint32_t D     = read_u32_le(p + 16);
    const uint32_t V     = read_u32_le(p + 20);
    const uint32_t U     = read_u32_le(p + 24);
    const uint32_t flags = read_u32_le(p + 28);

    if (ver != 1u)
        return fail(RAD_E_FORMAT, "unsupported version " + std::to_string(ver) + " (expected 1)");
    if (flags != 0u)
        return fail(RAD_E_FORMAT, "unsupported non-zero header flags " + std::to_string(flags));
    if (K == 0u || K > (uint32_t)kMultilingualGuardMaxGroups)
        return fail(RAD_E_FORMAT, "n_groups out of range [1, 64]");
    if (D == 0u || D > (uint32_t)kMaxDModel)
        return fail(RAD_E_FORMAT, "d_model out of range [1, 65536]");
    if (V == 0u || V > (uint32_t)kMaxVocab)
        return fail(RAD_E_FORMAT, "n_vocab out of range [1, 4194304]");
    if (U == 0u || U > (uint32_t)kMultilingualGuardMaxClasses)
        return fail(RAD_E_FORMAT, "n_classes out of range [1, 256]");

    MultilingualGuardConfig hcfg;
    hcfg.tau_on      = read_f32_le(p + 32);
    hcfg.tau_off     = read_f32_le(p + 36);
    hcfg.scale_width = read_f32_le(p + 40);
    hcfg.margin_lo   = read_f32_le(p + 44);
    hcfg.margin_hi   = read_f32_le(p + 48);
    hcfg.ema_alpha   = read_f32_le(p + 52);
    for (int i = 56; i < 64; ++i) {
        if (p[i] != 0)
            return fail(RAD_E_FORMAT, "non-zero reserved header padding bytes");
    }
    std::string cfg_why;
    if (!hcfg.valid(&cfg_why))
        return fail(RAD_E_FORMAT, "invalid header params: " + cfg_why);

    /* Exact overflow-checked byte size verification. */
    const uint64_t a_elems   = (uint64_t)K * (uint64_t)D;
    const uint64_t a_bytes   = a_elems * 2ULL;
    const uint64_t tc_bytes  = (uint64_t)V;
    const uint64_t lut_elems = (uint64_t)U * (uint64_t)K;
    const uint64_t lut_bytes = lut_elems * 2ULL;
    const uint64_t expected  = (uint64_t)kMultilingualGuardHeaderBytes + a_bytes + tc_bytes + lut_bytes;
    if ((uint64_t)size != expected) {
        return fail(RAD_E_FORMAT,
                    "size mismatch (got " + std::to_string(size) +
                    " bytes, expected " + std::to_string(expected) + ")");
    }

    size_t off = kMultilingualGuardHeaderBytes;

    /* Decode & validate A_proj [K, D] bf16 -> f32 (reject NaN/Inf); keep exact raw bf16 for GPU. */
    std::vector<float>    a_f32((size_t)a_elems);
    std::vector<uint16_t> a_bf16((size_t)a_elems);
    for (uint64_t i = 0; i < a_elems; ++i) {
        const uint16_t raw = read_u16_le(p + off + (size_t)(i * 2ULL));
        const float    v   = bf16_to_f32(raw);
        if (!std::isfinite(v))
            return fail(RAD_E_FORMAT, "non-finite value (NaN/Inf) in A_proj");
        a_bf16[(size_t)i] = raw;
        a_f32[(size_t)i]  = v;
    }
    off += (size_t)a_bytes;

    /* Copy & bounds-check token_class [V] u8 (< U). */
    std::vector<uint8_t> tc((size_t)V);
    std::memcpy(tc.data(), p + off, (size_t)tc_bytes);
    for (uint32_t i = 0; i < V; ++i) {
        if ((uint32_t)tc[i] >= U)
            return fail(RAD_E_FORMAT, "token_class entry out of bounds (>= n_classes)");
    }
    off += (size_t)tc_bytes;

    /* Decode & validate class_lut [U, K] bf16 -> f32 (reject NaN/Inf and > 0.0f). */
    std::vector<float> lut_f32((size_t)lut_elems);
    uint8_t cis[kMultilingualGuardMaxClasses]{};
    uint8_t cna[kMultilingualGuardMaxClasses]{};
    for (uint32_t c = 0; c < U; ++c) {
        float mn = 0.0f;
        for (uint32_t k = 0; k < K; ++k) {
            const size_t idx = (size_t)c * (size_t)K + (size_t)k;
            const float  v   = bf16_to_f32(read_u16_le(p + off + idx * 2u));
            if (!std::isfinite(v))
                return fail(RAD_E_FORMAT, "non-finite value (NaN/Inf) in class_lut");
            if (v > 0.0f)
                return fail(RAD_E_FORMAT, "positive penalty entry in class_lut (must be <= 0.0f)");
            lut_f32[idx] = v;
            if (v < mn) mn = v;
        }
        cis[c]  = (mn < 0.0f)   ? 1u : 0u;
        cna[c]  = (mn <= -3.5f) ? 1u : 0u;
    }

    loaded_      = true;
    path_        = label;
    version_     = ver;
    n_groups_    = (int32_t)K;
    d_model_     = (int32_t)D;
    n_vocab_     = (int32_t)V;
    n_classes_   = (int32_t)U;
    file_bytes_  = size;
    header_cfg_  = hcfg;
    a_proj_      = std::move(a_f32);
    a_proj_bf16_ = std::move(a_bf16);
    token_class_ = std::move(tc);
    class_lut_   = std::move(lut_f32);
    std::memcpy(class_is_script_, cis, sizeof(cis));
    std::memcpy(class_is_non_ascii_, cna, sizeof(cna));
    return RAD_OK;
}

bool MultilingualGuard::project_scores(const float* h, float* out_scores) const {
    if (!loaded_ || !h || !out_scores) return false;
    const int32_t K = n_groups_;
    const int32_t D = d_model_;
    const float*  A = a_proj_.data();
    for (int32_t k = 0; k < K; ++k) out_scores[k] = 0.0f;
    project_tile_f32(A, K, D, h, 0, D, out_scores);
    bool ok = true;
    for (int32_t k = 0; k < K; ++k) {
        if (!std::isfinite(out_scores[k])) ok = false;
    }
    return ok;
}

bool MultilingualGuard::project_scores_bf16(const uint16_t* h_bf16, float* out_scores) const {
    if (!loaded_ || !h_bf16 || !out_scores) return false;
    const int32_t K = n_groups_;
    const int32_t D = d_model_;
    const float*  A = a_proj_.data();
    for (int32_t k = 0; k < K; ++k) out_scores[k] = 0.0f;

    /* Decode BF16 hidden state once per tile into L1-resident stack buffer (zero heap allocs). */
    float tile[kTileElems];
    for (int32_t base = 0; base < D; base += kTileElems) {
        const int32_t n = std::min(kTileElems, D - base);
        for (int32_t i = 0; i < n; ++i) tile[i] = bf16_to_f32(h_bf16[base + i]);
        project_tile_f32(A, K, D, tile, base, n, out_scores);
    }
    bool ok = true;
    for (int32_t k = 0; k < K; ++k) {
        if (!std::isfinite(out_scores[k])) ok = false;
    }
    return ok;
}

bool MultilingualGuard::project_scores_f16(const uint16_t* h_f16, float* out_scores) const {
    if (!loaded_ || !h_f16 || !out_scores) return false;
    const int32_t K = n_groups_;
    const int32_t D = d_model_;
    const float*  A = a_proj_.data();
    for (int32_t k = 0; k < K; ++k) out_scores[k] = 0.0f;

    float tile[kTileElems];
    for (int32_t base = 0; base < D; base += kTileElems) {
        const int32_t n = std::min(kTileElems, D - base);
        for (int32_t i = 0; i < n; ++i) tile[i] = f16_to_f32(h_f16[base + i]);
        project_tile_f32(A, K, D, tile, base, n, out_scores);
    }
    bool ok = true;
    for (int32_t k = 0; k < K; ++k) {
        if (!std::isfinite(out_scores[k])) ok = false;
    }
    return ok;
}

void MultilingualGuard::step_gate_scores(const MultilingualGuardConfig& cfg,
                                         MultilingualGuardState& state,
                                         const float* scores,
                                         int32_t* out_group,
                                         float* out_gate) const {
    if (out_group) *out_group = -1;
    if (out_gate)  *out_gate  = 0.0f;
    if (!loaded_ || !scores || !cfg.valid()) return;

    ++state.steps_total;
    const int32_t K = n_groups_;
    for (int32_t k = 0; k < K; ++k) {
        if (!std::isfinite(scores[k])) {
            /* Fail-closed on non-finite hidden state: do not corrupt EMA, emit 0 delta. */
            return;
        }
    }

    const float alpha = std::clamp(cfg.ema_alpha, 1e-6f, 1.0f);
    if (!state.ema_initialized) {
        for (int32_t k = 0; k < K; ++k) state.ema_scores[k] = scores[k];
        state.ema_initialized = true;
    } else {
        const float keep = 1.0f - alpha;
        for (int32_t k = 0; k < K; ++k)
            state.ema_scores[k] = keep * state.ema_scores[k] + alpha * scores[k];
    }

    if (state.is_suspended(cfg)) {
        ++state.steps_suspended;
        return;
    }

    int32_t k_best = 0;
    float   v_best = state.ema_scores[0];
    for (int32_t k = 1; k < K; ++k) {
        if (state.ema_scores[k] > v_best) {
            v_best = state.ema_scores[k];
            k_best = k;
        }
    }

    if (state.active_group >= K) state.active_group = -1;
    if (state.active_group < 0) {
        if (v_best >= cfg.tau_on) state.active_group = k_best;
    } else {
        const float v_cur = state.ema_scores[state.active_group];
        if (k_best != state.active_group &&
            v_best >= cfg.tau_on &&
            v_best > v_cur + cfg.switch_hysteresis) {
            state.active_group = k_best;
        } else if (v_cur < cfg.tau_off) {
            state.active_group = -1;
        }
    }

    if (state.active_group < 0) return;

    const float v_act = state.ema_scores[state.active_group];
    const float g = std::clamp((v_act - cfg.tau_off) / std::max(cfg.scale_width, 1e-6f),
                               0.0f, 1.0f);
    if (!(g > 0.0f)) return;

    ++state.steps_active;
    if (out_group) *out_group = state.active_group;
    if (out_gate)  *out_gate  = g;
}

void MultilingualGuard::step_gate(const MultilingualGuardConfig& cfg,
                                  MultilingualGuardState& state,
                                  const float* h,
                                  int32_t* out_group,
                                  float* out_gate,
                                  float* out_scores) const {
    if (out_group) *out_group = -1;
    if (out_gate)  *out_gate  = 0.0f;
    if (!loaded_ || !h || !cfg.valid()) return;
    float scores[kMultilingualGuardMaxGroups];
    const bool finite = project_scores(h, scores);
    if (out_scores) std::memcpy(out_scores, scores, (size_t)n_groups_ * sizeof(float));
    if (!finite) {
        ++state.steps_total;
        return;
    }
    step_gate_scores(cfg, state, scores, out_group, out_gate);
}

void MultilingualGuard::step_gate_bf16(const MultilingualGuardConfig& cfg,
                                       MultilingualGuardState& state,
                                       const uint16_t* h_bf16,
                                       int32_t* out_group,
                                       float* out_gate,
                                       float* out_scores) const {
    if (out_group) *out_group = -1;
    if (out_gate)  *out_gate  = 0.0f;
    if (!loaded_ || !h_bf16 || !cfg.valid()) return;
    float scores[kMultilingualGuardMaxGroups];
    const bool finite = project_scores_bf16(h_bf16, scores);
    if (out_scores) std::memcpy(out_scores, scores, (size_t)n_groups_ * sizeof(float));
    if (!finite) {
        ++state.steps_total;
        return;
    }
    step_gate_scores(cfg, state, scores, out_group, out_gate);
}

int32_t MultilingualGuard::compute_sparse_biases(const MultilingualGuardConfig& cfg,
                                                 MultilingualGuardState& state,
                                                 int32_t k_act, float g,
                                                 const int32_t* cand_ids,
                                                 const float* cand_logits,
                                                 int32_t n_cand, int32_t row,
                                                 int64_t vocab_lo, int64_t vocab_hi,
                                                 std::vector<int32_t>* out_pairs,
                                                 std::vector<float>* out_vals,
                                                 float logit_scale) const {
    if (!loaded_ || !cand_ids || !cand_logits || n_cand <= 0 || k_act < 0 || !(g > 0.0f) ||
        !cfg.valid())
        return 0;

    const int32_t k = std::clamp(cfg.top_k, 1, kMultilingualGuardMaxTopK);
    CandItem items[kMultilingualGuardMaxTopK];
    const int32_t m = select_top_candidates(cand_ids, cand_logits, n_cand, n_vocab_, k, items);
    if (m <= 0) return 0;

    float   pen[kMultilingualGuardMaxTopK];
    float   w_margin = 0.0f;
    int32_t top1_before = -1;
    if (!eval_margin_tie_breaker(*this, cfg, state, k_act, g, items, m, logit_scale,
                                 pen, &w_margin, &top1_before))
        return 0;

    const float eff_scale = (g * w_margin) / logit_scale;
    int32_t n_mod = 0;
    int32_t top1_after = items[0].id;
    float   best_after = -INFINITY;
    for (int32_t j = 0; j < m; ++j) {
        const float raw_delta = (pen[j] < 0.0f) ? (eff_scale * pen[j]) : 0.0f;
        const float delta     = std::isfinite(raw_delta) ? raw_delta : 0.0f;
        const float after     = items[j].val + delta;
        if (j == 0 || after > best_after || (after == best_after && items[j].id < top1_after)) {
            best_after = after;
            top1_after = items[j].id;
        }
        if (delta < 0.0f) {
            ++n_mod;
            if (out_pairs && out_vals &&
                (int64_t)items[j].id >= vocab_lo && (int64_t)items[j].id < vocab_hi) {
                out_pairs->push_back(row);
                out_pairs->push_back((int32_t)((int64_t)items[j].id - vocab_lo));
                out_vals->push_back(delta);
            }
        }
    }
    if (n_mod > 0) {
        ++state.steps_margin_applied;
        if (top1_after != top1_before) ++state.top1_flips;
    }
    return n_mod;
}

int32_t MultilingualGuard::apply_to_candidates(const MultilingualGuardConfig& cfg,
                                               MultilingualGuardState& state,
                                               int32_t k_act, float g,
                                               const int32_t* cand_ids,
                                               float* cand_logits,
                                               int32_t n_cand,
                                               float logit_scale) const {
    if (!loaded_ || !cand_ids || !cand_logits || n_cand <= 0 || k_act < 0 || !(g > 0.0f) ||
        !cfg.valid())
        return 0;

    const int32_t k = std::clamp(cfg.top_k, 1, kMultilingualGuardMaxTopK);
    CandItem items[kMultilingualGuardMaxTopK];
    const int32_t m = select_top_candidates(cand_ids, cand_logits, n_cand, n_vocab_, k, items);
    if (m <= 0) return 0;

    float   pen[kMultilingualGuardMaxTopK];
    float   w_margin = 0.0f;
    int32_t top1_before = -1;
    if (!eval_margin_tie_breaker(*this, cfg, state, k_act, g, items, m, logit_scale,
                                 pen, &w_margin, &top1_before))
        return 0;

    const float eff_scale = (g * w_margin) / logit_scale;
    int32_t n_mod = 0;
    int32_t top1_after = items[0].id;
    float   best_after = -INFINITY;
    for (int32_t j = 0; j < m; ++j) {
        const float raw_delta = (pen[j] < 0.0f) ? (eff_scale * pen[j]) : 0.0f;
        const float delta     = std::isfinite(raw_delta) ? raw_delta : 0.0f;
        const float after     = items[j].val + delta;
        if (j == 0 || after > best_after || (after == best_after && items[j].id < top1_after)) {
            best_after = after;
            top1_after = items[j].id;
        }
        if (delta < 0.0f) {
            cand_logits[items[j].idx] = after;
            ++n_mod;
        }
    }
    if (n_mod > 0) {
        ++state.steps_margin_applied;
        if (top1_after != top1_before) ++state.top1_flips;
    }
    return n_mod;
}

int32_t MultilingualGuard::apply_to_logits(const MultilingualGuardConfig& cfg,
                                           MultilingualGuardState& state,
                                           float* logits, int64_t n_vocab,
                                           const float* h) const {
    if (!loaded_ || !logits || !h || n_vocab != (int64_t)n_vocab_) return 0;
    int32_t k_act = -1;
    float   g     = 0.0f;
    step_gate(cfg, state, h, &k_act, &g);
    if (k_act < 0 || !(g > 0.0f)) return 0;

    const int32_t k = std::clamp(cfg.top_k, 1, kMultilingualGuardMaxTopK);
    CandItem items[kMultilingualGuardMaxTopK];
    const int32_t m = select_top_vocab(logits, n_vocab_, k, items);
    if (m <= 0) return 0;

    float   pen[kMultilingualGuardMaxTopK];
    float   w_margin = 0.0f;
    int32_t top1_before = -1;
    if (!eval_margin_tie_breaker(*this, cfg, state, k_act, g, items, m, 1.0f,
                                 pen, &w_margin, &top1_before))
        return 0;

    const float eff_scale = g * w_margin;
    int32_t n_mod = 0;
    int32_t top1_after = items[0].id;
    float   best_after = -INFINITY;
    for (int32_t j = 0; j < m; ++j) {
        const float delta = (pen[j] < 0.0f) ? (eff_scale * pen[j]) : 0.0f;
        const float after = items[j].val + delta;
        if (j == 0 || after > best_after || (after == best_after && items[j].id < top1_after)) {
            best_after = after;
            top1_after = items[j].id;
        }
        if (delta < 0.0f && std::isfinite(delta)) {
            logits[items[j].id] = after;
            ++n_mod;
        }
    }
    if (n_mod > 0) {
        ++state.steps_margin_applied;
        if (top1_after != top1_before) ++state.top1_flips;
    }
    return n_mod;
}

int32_t MultilingualGuard::apply_to_logits_bf16(const MultilingualGuardConfig& cfg,
                                                MultilingualGuardState& state,
                                                float* logits, int64_t n_vocab,
                                                const uint16_t* h_bf16) const {
    if (!loaded_ || !logits || !h_bf16 || n_vocab != (int64_t)n_vocab_) return 0;
    int32_t k_act = -1;
    float   g     = 0.0f;
    step_gate_bf16(cfg, state, h_bf16, &k_act, &g);
    if (k_act < 0 || !(g > 0.0f)) return 0;

    const int32_t k = std::clamp(cfg.top_k, 1, kMultilingualGuardMaxTopK);
    CandItem items[kMultilingualGuardMaxTopK];
    const int32_t m = select_top_vocab(logits, n_vocab_, k, items);
    if (m <= 0) return 0;

    float   pen[kMultilingualGuardMaxTopK];
    float   w_margin = 0.0f;
    int32_t top1_before = -1;
    if (!eval_margin_tie_breaker(*this, cfg, state, k_act, g, items, m, 1.0f,
                                 pen, &w_margin, &top1_before))
        return 0;

    const float eff_scale = g * w_margin;
    int32_t n_mod = 0;
    int32_t top1_after = items[0].id;
    float   best_after = -INFINITY;
    for (int32_t j = 0; j < m; ++j) {
        const float delta = (pen[j] < 0.0f) ? (eff_scale * pen[j]) : 0.0f;
        const float after = items[j].val + delta;
        if (j == 0 || after > best_after || (after == best_after && items[j].id < top1_after)) {
            best_after = after;
            top1_after = items[j].id;
        }
        if (delta < 0.0f && std::isfinite(delta)) {
            logits[items[j].id] = after;
            ++n_mod;
        }
    }
    if (n_mod > 0) {
        ++state.steps_margin_applied;
        if (top1_after != top1_before) ++state.top1_flips;
    }
    return n_mod;
}


std::shared_ptr<MguardFenceVocab> mguard_build_fence_vocab(
    const std::shared_ptr<const Vocab>& vocab) {
    if (!vocab || !vocab->ready() || vocab->n_tokens() <= 0) return nullptr;
    Tokenizer tok;
    const bool tok_ok = (tok.init(vocab) == RAD_OK);

    /* Resolve single-token special/control `<tool_call>` / `</tool_call>` IDs when present;
     * models without single-token IDs leave the vector empty so MguardFenceVocab activates exact
     * decoded byte-stream matching across arbitrary BPE splits and boundary merges. */
    auto resolve_single_tag = [&](const std::string& tag) -> std::vector<int32_t> {
        const int32_t single = vocab->find(tag);
        if (single >= 0) {
            if (!tok_ok || vocab->type(single) == RAD_TT_CONTROL) return { single };
            std::vector<int32_t> chk;
            if (tok.encode(tag, chk, false, true) == RAD_OK && chk.size() == 1 && chk[0] == single)
                return { single };
        }
        return {};
    };

    std::vector<int32_t> open_seq  = resolve_single_tag("<tool_call>");
    std::vector<int32_t> close_seq = resolve_single_tag("</tool_call>");
    return MguardFenceVocab::build(
        vocab->n_tokens(),
        [&](int32_t id) -> std::string {
            if (vocab->type(id) == RAD_TT_CONTROL) return {};
            if (tok_ok) return tok.piece(id, false);
            return vocab->text(id);
        },
        std::move(open_seq), std::move(close_seq));
}

} /* namespace rad */
