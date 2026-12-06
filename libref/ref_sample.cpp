/* ref_sample.cpp -- the sampler ops.
 *
 * Sampling runs as kernels, not on the host: at a 151K vocab and batch 256 the logits are ~77 MiB
 * per step, and copying them for a host chain would cost bandwidth and a synchronisation on the
 * step path (spec §13). core/sample/ keeps llama.cpp's chain as a host reference; this is an
 * independent second implementation of the same arithmetic, so comparing the two is meaningful.
 *
 * ============================== Every scalar is per row ==============================
 *
 * Sampling scalars (`rep`, `freq`, `pres`, `k`, `p`, `seed`, `pos`) arrive as data, in a `params`
 * operand of RadSampleParams rows, one per sampled position, uploaded once per step
 * (abi/rad_sample.h). As parameters they would be frozen at declare (see ref_registry.cpp).
 *
 * ============================== The candidate set ==============================
 *
 * `sample_topk` produces a fixed-width candidate set and the narrowing stages work in place. A
 * dropped candidate is index -1, value -infinity; kept candidates stay in place in descending
 * order, so a later stage can stop at the first -1 or skip holes (`sample_pick` skips).
 *
 * `cand_val` carries logits, not probabilities: each narrowing stage takes its own softmax over the
 * set, as llama.cpp does, so stages compose in any order.
 *
 * A row's top_k may be narrower than the buffer (a declare-time bound): top_k 40 in a 1024-wide
 * buffer gives 40 candidates and 984 holes.
 *
 * A greedy row (RAD_SP_GREEDY) has no candidates; its token is sample_argmax's. In a mixed batch
 * every stage runs over every row, so top-k and the merge write it an empty set, narrowing leaves
 * it alone, and the pick must not overwrite its token with a draw.
 */
#include "ref_common.h"
#include "ref_ops.h"

#include "rad_sample.h"
#include "mguard_wire.h"

#include <algorithm>
#include <cfloat>
#include <unordered_map>
#include <vector>

using namespace ref;

namespace {

/* The params operand, checked once. */
static inline int param_rows(const RadTensor* t, int64_t M, const RadSampleParams** out) {
    if (!t || !t->data) return RAD_E_INVAL;
    /* The row array is a byte blob declared as [rows, sizeof(RadSampleParams)/4] u32, the only way
     * the builder can express a per-row byte size. The dtype must be 32-bit: a 16-bit view could
     * pass a byte-count check and then misread every row. */
    if (t->dtype != RAD_U32 && t->dtype != RAD_I32 && t->dtype != RAD_F32) return RAD_E_DTYPE;
    if (numel(t) * 4 < M * (int64_t)sizeof(RadSampleParams)) return RAD_E_SHAPE;
    *out = (const RadSampleParams*)t->data;
    return RAD_OK;
}

struct LogitsCtx { const RadTensor* lg; int64_t n_vocab, M, hmax, voff; const RadSampleParams* p; };

static inline int logits_ctx(const RadArgs* a, int min_t, bool with_pr, bool with_hist,
                             LogitsCtx* o) {
    if (min_t > 0 && !have(a, min_t)) return RAD_E_INVAL;
    o->lg = &a->t[0];
    o->n_vocab = p_int(a, "n_vocab", o->lg->rank >= 2 ? o->lg->shape[o->lg->rank - 1] : 0);
    if (o->n_vocab <= 0 || (o->M = numel(o->lg) / o->n_vocab) <= 0) return RAD_E_SHAPE;
    o->p = nullptr;
    if (with_pr) RAD_REF_TRY(param_rows(&a->t[1], o->M, &o->p));
    o->hmax = with_hist ? numel(&a->t[2]) / o->M : 0;
    if (with_hist && o->hmax <= 0) return RAD_E_SHAPE;
    o->voff = p_int(a, "vocab_off", 0);
    return RAD_OK;
}

struct CandCtx { const RadTensor *ci, *cv; int64_t n_cand, M; const RadSampleParams* p; };

static inline int cand_ctx(const RadArgs* a, int min_t, int ci_i, int cv_i, int pr_i,
                           const RadTensor* tok, CandCtx* o) {
    if (!have(a, min_t)) return RAD_E_INVAL;
    o->ci = &a->t[ci_i]; o->cv = &a->t[cv_i];
    o->n_cand = p_int(a, "n_cand", o->ci->rank >= 2 ? o->ci->shape[o->ci->rank - 1] : 0);
    if (o->n_cand <= 0 || (o->M = numel(o->ci) / o->n_cand) <= 0 ||
        numel(o->cv) < o->M * o->n_cand || (tok && numel(tok) < o->M))
        return RAD_E_SHAPE;
    return param_rows(&a->t[pr_i], o->M, &o->p);
}

static inline float cand_max(const RadTensor* ci, const RadTensor* cv, int64_t ib, int64_t is,
                             int64_t vb, int64_t vs, int64_t n_cand) {
    float mx = -INFINITY;
    for (int64_t i = 0; i < n_cand; ++i)
        if (ld_int(ci->dtype, ci->data, ib + i * is) >= 0) {
            const float v = ldt(cv, vb + i * vs);
            if (v > mx) mx = v;
        }
    return mx;
}

static inline float cand_softmax_inv(const RadTensor* ci, const RadTensor* cv, int64_t ib,
                                     int64_t is, int64_t vb, int64_t vs, int64_t n_cand, float mx) {
    float sum = 0.0f;
    for (int64_t i = 0; i < n_cand; ++i)
        if (ld_int(ci->dtype, ci->data, ib + i * is) >= 0) sum += ref_exp(ldt(cv, vb + i * vs) - mx);
    return sum > 0.0f ? 1.0f / sum : 0.0f;
}

}  /* namespace */

/* ------------------------------------------------------------------ the history window */
/* The window both history stages read: `hist_off` and `hist_len` address the row's own row of the
 * history plane, clamped to it, and `last_n` keeps the tail of that span (the most recent tokens).
 * last_n 0 disables the stage for the row (returns false); negative keeps the whole span, as
 * llama.cpp's repeat_last_n and dry_penalty_last_n. */
static inline bool hist_window(const RadSampleParams& sp, int32_t last_n, int64_t hmax,
                               int64_t* ho_out, int64_t* hl_out) {
    if (last_n == 0) return false;
    int64_t hl = sp.hist_len;
    int64_t ho = sp.hist_off < 0 ? 0 : sp.hist_off;
    if (ho > hmax) ho = hmax;
    if (hl > hmax - ho) hl = hmax - ho;
    if (last_n > 0 && hl > last_n) {
        ho += hl - last_n;
        hl = last_n;
    }
    *ho_out = ho;
    *hl_out = hl;
    return hl > 0;
}

/* ------------------------------------------------------------------ sample_penalties */
/* llama.cpp's ordering, in one pass over the row's history:
 *
 *     repetition   logit = logit > 0 ? logit / rep : logit * rep       (once per distinct token)
 *     frequency    logit -= count * freq
 *     presence     logit -= pres                                        (once per distinct token)
 *
 * The repetition penalty is sign-dependent: dividing a negative logit would raise it, so it is
 * multiplied instead.
 *
 * History ids are global and the logits row is this rank's vocabulary shard, so a token's column is
 * its id less `vocab_off`; tokens outside the shard are other ranks'. */
int ref_sample_penalties(const RadArgs* a, RadStream) {
    LogitsCtx C;
    RAD_REF_TRY(logits_ctx(a, 3, true, true, &C));
    const auto [lg, n_vocab, M, hmax, voff, rp] = C;
    const RadTensor* hist = &a->t[2];

    REF_PAR_FOR(M * (n_vocab + hmax))
    for (int64_t m = 0; m < M; ++m) {
        const RadSampleParams& sp = rp[m];
        if (!(sp.flags & RAD_SP_PENALTY)) continue;
        const float rep = sp.rep_penalty, freq = sp.freq_penalty, pres = sp.pres_penalty;
        if (rep == 1.0f && freq == 0.0f && pres == 0.0f) continue;

        int64_t ho = 0, hl = 0;
        if (!hist_window(sp, sp.penalty_last_n, hmax, &ho, &hl)) continue;

        const int64_t hb = rowoff(hist, m, hmax) + ho * laststride(hist);
        const int64_t hs = laststride(hist);
        const int64_t lb = rowoff(lg, m, n_vocab), ls = laststride(lg);
        for (int64_t i = 0; i < hl; ++i) {
            const int64_t tok = ld_int(hist->dtype, hist->data, hb + i * hs);
            const int64_t col = tok - voff;
            if (tok < 0 || col < 0 || col >= n_vocab) continue;
            /* First occurrence only: penalties are per distinct token, the count carries the
             * multiplicity. O(hist^2) over a short history. */
            bool first = true;
            int64_t count = 0;
            for (int64_t j = 0; j < hl; ++j) {
                const int64_t t2 = ld_int(hist->dtype, hist->data, hb + j * hs);
                if (t2 != tok) continue;
                if (j < i) { first = false; break; }
                ++count;
            }
            if (!first) continue;
            float v = ldt(lg, lb + col * ls);
            v = v > 0.0f ? v / rep : v * rep;
            v -= (float)count * freq;
            v -= pres;
            stt(lg, lb + col * ls, v);
        }
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ sample_dry */
/* DRY ("don't repeat yourself"): a penalty on a token that would extend a suffix of the history
 * that occurred before, to stop phrase-level loops. llama.cpp's rule (llama_sampler_dry_apply):
 *
 *     for every earlier position j, n_j is how long a suffix of the window also ends at j, capped
 *     at the breaker limit; the token after j would extend that repeat. Each such token is
 *     penalised once, by multiplier * base^(L - allowed_length), L the longest n_j among the
 *     positions it follows.
 *
 * Only lengths >= `allowed_length` count, and a token that is itself a whole sequence breaker is
 * never penalised. Breaker facts come from the host, which has the vocabulary: the row's
 * `dry_rep_limit` (0 for none) and the optional `breakers` plane, one byte per history position,
 * nonzero for a single-token breaker.
 *
 * The penalty is computed by repeated multiplication, stopping short of overflow, so every
 * implementation computes the same float (llama.cpp clamps the exponent likewise). Columns are
 * global ids less `vocab_off`. Quadratic over the window. */
static inline float dry_penalty(float multiplier, float base, int64_t e) {
    float pen = multiplier;
    if (base == 1.0f) return pen;
    const float lim = FLT_MAX / base;
    for (int64_t i = 0; i < e; ++i) {
        if (pen > lim) break;
        pen *= base;
    }
    return pen;
}

int ref_sample_dry(const RadArgs* a, RadStream) {
    LogitsCtx C;
    RAD_REF_TRY(logits_ctx(a, 3, true, true, &C));
    const auto [lg, n_vocab, M, hmax, voff, rp] = C;
    const RadTensor *hist = &a->t[2], *brk = t_in(a, 3);
    /* The breaker plane matches the history position for position. */
    if (brk && numel(brk) < M * hmax) return RAD_E_SHAPE;

    REF_PAR_FOR(M * (n_vocab + hmax * hmax))
    for (int64_t m = 0; m < M; ++m) {
        const RadSampleParams& sp = rp[m];
        if (!(sp.flags & RAD_SP_DRY) || !(sp.dry_multiplier > 0.0f)) continue;
        const int64_t allowed = sp.dry_allowed_length > 0 ? sp.dry_allowed_length : 2;

        int64_t ho = 0, hl = 0;
        if (!hist_window(sp, sp.dry_penalty_last_n, hmax, &ho, &hl)) continue;
        if (hl <= allowed) continue;
        const int64_t cap = sp.dry_rep_limit > 0 && sp.dry_rep_limit < hl ? sp.dry_rep_limit : hl;
        if (cap < allowed) continue;

        const int64_t hb = rowoff(hist, m, hmax) + ho * laststride(hist);
        const int64_t hs = laststride(hist);
        const int64_t bb = brk ? rowoff(brk, m, hmax) + ho * laststride(brk) : 0;
        const int64_t bs = brk ? laststride(brk) : 0;
        const int64_t lb = rowoff(lg, m, n_vocab), ls = laststride(lg);
        auto tok_at = [&](int64_t i) {
            return ld_int(hist->dtype, hist->data, hb + i * hs);
        };
        auto exempt = [&](int64_t i) {
            return brk && ld_int(brk->dtype, brk->data, bb + i * bs) != 0;
        };

        /* The longest repeat each continuation token would extend. */
        std::unordered_map<int64_t, int64_t> longest;
        for (int64_t j = 0; j + 1 < hl; ++j) {
            const int64_t lim = j + 1 < cap ? j + 1 : cap;
            int64_t n = 0;
            while (n < lim && tok_at(j - n) == tok_at(hl - 1 - n)) ++n;
            if (n < allowed || exempt(j + 1)) continue;
            const int64_t next = tok_at(j + 1);
            const int64_t col  = next - voff;
            if (next < 0 || col < 0 || col >= n_vocab) continue;
            int64_t& L = longest[next];
            if (n > L) L = n;
        }

        const float base = sp.dry_base > 0.0f ? sp.dry_base : 1.75f;
        for (const auto& e : longest) {
            const int64_t off = lb + (e.first - voff) * ls;
            stt(lg, off, ldt(lg, off) - dry_penalty(sp.dry_multiplier, base, e.second - allowed));
        }
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ sample_ngram_ban */
/* The windowed no-repeat-ngram ban: Unlimited-OCR's `SlidingWindowNoRepeatNgramProcessor`
 * (modeling_unlimitedocr.py:353-383), which SGLang ships as
 * DeepseekOCRNoRepeatNGramLogitProcessor. With the row's history `s[0, hl)` (oldest first, `hl`
 * committed tokens including the one just emitted), `n` and `w` from the `ngram` plane (an i32
 * pair a row, {n-gram length, window}):
 *
 *     search_start = max(0, hl - w)          (w <= 0: the whole span)
 *     search_end   = hl - n + 1
 *     prefix       = s[hl - n + 1, hl)        (empty at n == 1)
 *     for idx in [search_start, search_end):
 *         if s[idx, idx + n - 1) == prefix:   ban s[idx + n - 1]
 *
 * A banned token's logit becomes -infinity, exactly as the reference writes it, so the argmax and
 * every later stage see the same distribution. The n-gram that spans the window boundary is one
 * of the searched ones, as in the reference: the window is applied to the START index, not to the
 * n-gram's end.
 *
 * Ids are global and columns are global less `vocab_off`; a banned token on another rank's shard
 * is that rank's to mask. Rows whose n is 0 (the default) are untouched, so a request without the
 * ban leaves the logits bit for bit as they were. The scan is O(w * n) a row and compares
 * integers, so every implementation (this one, libavx, libr4d) agrees by construction.
 *
 * The optional `whitelist` bitmask is the reference's whitelist: a token whose column bit is set
 * in the row's own plane row is removed from the banned set before the -inf writes
 * (`banned.difference_update(self.whitelist)`, modeling_unlimitedocr.py:379), so it is never
 * banned. Absent, nothing is exempt -- the default serving form, bit-identical to the ban
 * without the operand. */
int ref_sample_ngram_ban(const RadArgs* a, RadStream) {
    LogitsCtx C;
    RAD_REF_TRY(logits_ctx(a, 4, true, true, &C));
    const auto [lg, n_vocab, M, hmax, voff, rp] = C;
    const RadTensor *hist = &a->t[2], *ng = &a->t[3];
    const RadTensor* wl = a->n_t > 4 && a->t[4].data ? &a->t[4] : nullptr;
    /* One {n, window} pair a row. At least M pairs, so a plane shared by sparser row sets is not
     * read past its end. */
    if (numel(ng) < 2 * M) return RAD_E_SHAPE;
    const int64_t wwords = (n_vocab + 31) / 32;
    if (wl && wl->dtype != RAD_I32 && wl->dtype != RAD_U32) return RAD_E_DTYPE;
    if (wl && numel(wl) < M * wwords) return RAD_E_SHAPE;

    REF_PAR_FOR(M * hmax)
    for (int64_t m = 0; m < M; ++m) {
        const RadSampleParams& sp = rp[m];
        const int64_t nb = rowoff(ng, m, 2), ns = laststride(ng);
        const int64_t n = ld_int(ng->dtype, ng->data, nb);
        const int64_t win_req = ld_int(ng->dtype, ng->data, nb + ns);
        if (n <= 0) continue;

        /* The whole staged span; the window below keeps its tail. last_n -1 is hist_window's
         * "the whole span". */
        int64_t ho = 0, hl = 0;
        if (!hist_window(sp, -1, hmax, &ho, &hl)) continue;
        if (hl < n) continue;
        const int64_t win = win_req > 0 && win_req < hl ? win_req : hl;
        const int64_t search_start = hl - win;
        const int64_t search_end   = hl - n + 1;
        if (search_end <= search_start) continue;

        const int64_t hb = rowoff(hist, m, hmax) + ho * laststride(hist);
        const int64_t hs = laststride(hist);
        const int64_t lb = rowoff(lg, m, n_vocab), ls = laststride(lg);
        const int64_t wb = wl ? rowoff(wl, m, wwords) : 0, ws = wl ? laststride(wl) : 0;
        auto tok_at = [&](int64_t i) {
            return ld_int(hist->dtype, hist->data, hb + i * hs);
        };
        /* The reference removes the whitelist from the banned set before it writes; a column
         * whose bit is set in the row's whitelist words is therefore never written. */
        auto exempt = [&](int64_t col) {
            if (!wl) return false;
            const uint32_t word = (uint32_t)ld_int(wl->dtype, wl->data, wb + (col / 32) * ws);
            return ((word >> (uint32_t)(col % 32)) & 1u) != 0u;
        };
        /* n == 1 bans every token in the window: the prefix is empty, as in the reference.
         * The prefix is read once, not per search position: it is the same n-1 tokens
         * compared at every idx, and the row's history is short (the staged span). */
        const int64_t plen = n - 1, p0 = hl - plen;
        std::vector<int64_t> pref((size_t)plen);
        for (int64_t j = 0; j < plen; ++j) pref[(size_t)j] = tok_at(p0 + j);

        for (int64_t idx = search_start; idx < search_end; ++idx) {
            bool match = true;
            for (int64_t j = 0; j < plen; ++j) {
                if (tok_at(idx + j) != pref[(size_t)j]) { match = false; break; }
            }
            if (!match) continue;
            const int64_t tok = tok_at(idx + plen);
            const int64_t col = tok - voff;
            if (tok < 0 || col < 0 || col >= n_vocab) continue;
            if (exempt(col)) continue;
            stt(lg, lb + col * ls, -INFINITY);
        }
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ sample_temp */
/* temp <= 0 leaves the row untouched; greedy decoding is `sample_argmax`. */
int ref_sample_temp(const RadArgs* a, RadStream) {
    LogitsCtx C;
    RAD_REF_TRY(logits_ctx(a, 2, true, false, &C));

    REF_PAR_FOR(C.M * C.n_vocab)
    for (int64_t m = 0; m < C.M; ++m) {
        const float t = C.p[m].temp;
        if (!(t > 0.0f) || t == 1.0f) continue;
        const float inv = 1.0f / t;
        const int64_t lb = rowoff(C.lg, m, C.n_vocab), ls = laststride(C.lg);
        for (int64_t i = 0; i < C.n_vocab; ++i) stt(C.lg, lb + i * ls, ldt(C.lg, lb + i * ls) * inv);
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ sample_topk */
int ref_sample_topk(const RadArgs* a, RadStream) {
    LogitsCtx C;
    RAD_REF_TRY(logits_ctx(a, 4, true, false, &C));
    const RadTensor *lg = C.lg, *ci = &a->t[2], *cv = &a->t[3];
    const int64_t n_vocab = C.n_vocab, M = C.M, voff = C.voff;
    /* The candidate width is the buffer's (the declare-time bound), not the request's. */
    const int64_t n_cand = ci->rank >= 2 ? ci->shape[ci->rank - 1] : numel(ci) / M;
    if (n_cand <= 0 || numel(cv) < M * n_cand) return RAD_E_SHAPE;

    /* Optional vocab-parallel pair plane. cand_idx stays local (it indexes this rank's logits
     * row); `pairs` carries the same candidates as (u32 global id, f32 logit) with `vocab_off`
     * added, for the all-gather and sample_merge_topk. */
    const RadTensor* pp = a->n_t > 4 && a->t[4].data ? &a->t[4] : nullptr;
    if (pp && numel(pp) < M * 2 * n_cand) return RAD_E_SHAPE;

    REF_PAR_FOR(M * n_vocab * 4)
    for (int64_t m = 0; m < M; ++m) {
        /* The row's top_k, clamped to the buffer; <= 0 means the whole width. A greedy row takes
         * none. */
        int64_t k = C.p[m].top_k;
        if (k <= 0 || k > n_cand) k = n_cand;
        if (C.p[m].flags & RAD_SP_GREEDY) k = 0;

        const int64_t lb = rowoff(lg, m, n_vocab), ls = laststride(lg);
        const int64_t ib = rowoff(ci, m, n_cand), is = laststride(ci);
        const int64_t vb = rowoff(cv, m, n_cand), vs = laststride(cv);
        const int64_t pb = pp ? rowoff(pp, m, 2 * n_cand) : 0, ps = pp ? laststride(pp) : 0;
        float pv = INFINITY;
        int64_t pi = -1;
        for (int64_t r = 0; r < n_cand; ++r) {
            const bool ok = r < k && topk_next(lg, lb, ls, n_vocab, &pv, &pi);
            st_int(ci->dtype, ci->data, ib + r * is, ok ? pi : -1);
            stt(cv, vb + r * vs, ok ? pv : -INFINITY);
            if (!pp) continue;
            /* 0xffffffff is the hole (a negative signed id to the merge, -1 in cand_idx). */
            uint32_t bits;
            const float val = ok ? pv : -INFINITY;
            std::memcpy(&bits, &val, 4);
            st_int(pp->dtype, pp->data, pb + (2 * r) * ps,
                   ok ? (int64_t)(pi + voff) : (int64_t)0xffffffffu);
            st_int(pp->dtype, pp->data, pb + (2 * r + 1) * ps, (int64_t)bits);
        }
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ the narrowing stages */
namespace {

enum Narrow { NR_TOPP, NR_MINP, NR_TYPICAL, NR_XTC };

static int narrow(const RadArgs* a, Narrow which) {
    CandCtx C;
    RAD_REF_TRY(cand_ctx(a, 3, 0, 1, 2, nullptr, &C));
    const auto [ci, cv, n_cand, M, rp] = C;

    REF_PAR_FOR(M * n_cand * 4)
    for (int64_t m = 0; m < M; ++m) {
        const RadSampleParams& sp = rp[m];
        if (sp.flags & RAD_SP_GREEDY) continue;
        const int64_t ib = rowoff(ci, m, n_cand), is = laststride(ci);
        const int64_t vb = rowoff(cv, m, n_cand), vs = laststride(cv);

        auto drop = [&](int64_t i) {
            st_int(ci->dtype, ci->data, ib + i * is, -1);
            stt(cv, vb + i * vs, -INFINITY);
        };
        auto live = [&](int64_t i) {
            return ld_int(ci->dtype, ci->data, ib + i * is) >= 0;
        };

        const float mx = cand_max(ci, cv, ib, is, vb, vs, n_cand);
        if (mx == -INFINITY) continue;

        if (which == NR_MINP) {
            const float p = sp.min_p;
            if (!(p > 0.0f)) continue;
            /* Keep everything within a factor p of the most likely candidate: exp(v - max) >= p
             * is prob >= p * max_prob without forming the normaliser. */
            for (int64_t i = 0; i < n_cand; ++i) {
                if (!live(i)) continue;
                const float v = ldt(cv, vb + i * vs);
                if (v == mx) continue;                       /* the max always survives */
                if (ref_exp(v - mx) < p) drop(i);
            }
            continue;
        }

        /* The other three stages need normalised probabilities. */
        const float inv = cand_softmax_inv(ci, cv, ib, is, vb, vs, n_cand, mx);

        if (which == NR_TOPP) {
            const float p = sp.top_p;
            if (!(p < 1.0f) || !(p > 0.0f)) continue;
            /* Candidates arrive in descending order from sample_topk and are not re-sorted. Keep
             * the shortest prefix whose cumulative probability reaches p, at least one. */
            float cum = 0.0f;
            bool done = false;
            for (int64_t i = 0; i < n_cand; ++i) {
                if (!live(i)) continue;
                if (done) { drop(i); continue; }
                cum += ref_exp(ldt(cv, vb + i * vs) - mx) * inv;
                if (cum >= p) done = true;
            }
            continue;
        }

        if (which == NR_TYPICAL) {
            const float p = sp.typical_p;
            if (!(p < 1.0f) || !(p > 0.0f)) continue;
            /* Locally typical sampling: keep the candidates whose surprisal -log(prob) is closest
             * to the entropy until their mass reaches p. That order differs from the candidate
             * order, so this is a threshold on |surprisal - H| rather than a prefix: find the
             * smallest distance whose mass reaches p, keep everything at or below it. Ties are
             * kept (may overshoot p) so the result does not depend on candidate index. */
            /* q[i] is a live candidate's probability (0 for a dropped one), d[i] its distance. */
            std::vector<float> q((size_t)n_cand, 0.0f), d((size_t)n_cand, 0.0f);
            float H = 0.0f;
            for (int64_t i = 0; i < n_cand; ++i) {
                if (!live(i)) continue;
                q[(size_t)i] = ref_exp(ldt(cv, vb + i * vs) - mx) * inv;
                if (q[(size_t)i] > 0.0f) H -= q[(size_t)i] * ref_log(q[(size_t)i]);
            }
            for (int64_t i = 0; i < n_cand; ++i)
                if (q[(size_t)i] > 0.0f) d[(size_t)i] = ref_abs(-ref_log(q[(size_t)i]) - H);
            /* Scan the distances that occur (n_cand is at most about a thousand). */
            float cut = 0.0f;
            bool have_cut = false;
            for (int64_t c = 0; c < n_cand; ++c) {
                if (!(q[(size_t)c] > 0.0f)) continue;
                float mass = 0.0f;
                for (int64_t i = 0; i < n_cand; ++i)
                    if (q[(size_t)i] > 0.0f && d[(size_t)i] <= d[(size_t)c]) mass += q[(size_t)i];
                if (mass >= p && (!have_cut || d[(size_t)c] < cut)) {
                    cut = d[(size_t)c];
                    have_cut = true;
                }
            }
            if (!have_cut) continue;
            for (int64_t i = 0; i < n_cand; ++i)
                if (live(i) && (!(q[(size_t)i] > 0.0f) || d[(size_t)i] > cut)) drop(i);
            continue;
        }

        /* XTC ("exclude top choices"): with probability `xtc_probability`, drop every candidate
         * above `xtc_threshold` except the least likely of them, removing the obvious
         * continuations. The draw comes from the row's own stream, so it reproduces. */
        {
            if (!(sp.xtc_probability > 0.0f) || !(sp.xtc_threshold > 0.0f)) continue;
            if (rad_sample_uniform01(sp.seed ^ RAD_SAMPLE_KEY_XTC, sp.pos) >= sp.xtc_probability)
                continue;
            int64_t last_above = -1, n_above = 0;
            for (int64_t i = 0; i < n_cand; ++i) {
                if (!live(i)) continue;
                if (ref_exp(ldt(cv, vb + i * vs) - mx) * inv >= sp.xtc_threshold) {
                    last_above = i;
                    ++n_above;
                }
            }
            /* Needs at least two candidates above the threshold. */
            if (n_above < 2) continue;
            for (int64_t i = 0; i < n_cand; ++i) {
                if (!live(i) || i == last_above) continue;
                if (ref_exp(ldt(cv, vb + i * vs) - mx) * inv >= sp.xtc_threshold) drop(i);
            }
        }
    }
    return RAD_OK;
}

}  /* namespace */

int ref_sample_topp(const RadArgs* a, RadStream)    { return narrow(a, NR_TOPP); }
int ref_sample_minp(const RadArgs* a, RadStream)    { return narrow(a, NR_MINP); }
int ref_sample_typical(const RadArgs* a, RadStream) { return narrow(a, NR_TYPICAL); }
int ref_sample_xtc(const RadArgs* a, RadStream)     { return narrow(a, NR_XTC); }

/* ------------------------------------------------------------------ sample_mask */
/* GBNF grammar masking. The state machine stays on the host; a token bitmask per sequence (19 KiB
 * at a 151K vocab) is uploaded every step (spec §13).
 *
 * A set bit means allowed. Word w bit b covers token 32*w + b, least significant bit first.
 *
 * Each row names its mask row; unconstrained rows share the plane with `mask_row` -1. */
int ref_sample_mask(const RadArgs* a, RadStream) {
    LogitsCtx C;
    RAD_REF_TRY(logits_ctx(a, 3, true, false, &C));
    const RadTensor *lg = C.lg, *bm = &a->t[2];
    const int64_t n_vocab = C.n_vocab, M = C.M, words = (n_vocab + 31) / 32;
    const int64_t mask_rows = numel(bm) / (words > 0 ? words : 1);
    if (mask_rows <= 0) return RAD_E_SHAPE;

    REF_PAR_FOR(M * n_vocab)
    for (int64_t m = 0; m < M; ++m) {
        const RadSampleParams& sp = C.p[m];
        if (!(sp.flags & RAD_SP_MASK)) continue;
        const int64_t row = sp.mask_row;
        if (row < 0 || row >= mask_rows) continue;
        const int64_t lb = rowoff(lg, m, n_vocab), ls = laststride(lg);
        const int64_t bb = rowoff(bm, row, words), bs = laststride(bm);
        for (int64_t i = 0; i < n_vocab; ++i) {
            const uint32_t word = (uint32_t)ld_int(bm->dtype, bm->data, bb + (i / 32) * bs);
            if (!((word >> (i % 32)) & 1u)) stt(lg, lb + i * ls, -INFINITY);
        }
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ sample_pick */
int ref_sample_pick(const RadArgs* a, RadStream) {
    CandCtx C;
    RAD_REF_TRY(cand_ctx(a, 4, 0, 1, 2, &a->t[3], &C));
    const auto [ci, cv, n_cand, M, rp] = C;
    const RadTensor* tok = &a->t[3];

    REF_PAR_FOR(M * n_cand * 4)
    for (int64_t m = 0; m < M; ++m) {
        /* A greedy row's token is the argmax's, already written. */
        if (rp[m].flags & RAD_SP_GREEDY) continue;
        const int64_t ib = rowoff(ci, m, n_cand), is = laststride(ci);
        const int64_t vb = rowoff(cv, m, n_cand), vs = laststride(cv);

        const float mx = cand_max(ci, cv, ib, is, vb, vs, n_cand);
        if (mx == -INFINITY) { st_int(tok->dtype, tok->data, offlin(tok, m), -1); continue; }

        const float inv = cand_softmax_inv(ci, cv, ib, is, vb, vs, n_cand, mx);
        const float u = rad_sample_uniform01(rp[m].seed ^ RAD_SAMPLE_KEY_PICK, rp[m].pos);

        /* Inverse CDF in candidate order, accumulating in f32. The f32 probabilities may sum to
         * less than u < 1, so a draw that falls through takes the last candidate above
         * -infinity. Grammar-masked tokens sit at the set's tail at -infinity; they add nothing to
         * `cum` and must never be the fallback. */
        float cum = 0.0f;
        int64_t chosen = -1, last = -1;
        for (int64_t i = 0; i < n_cand; ++i) {
            const int64_t id = ld_int(ci->dtype, ci->data, ib + i * is);
            if (id < 0) continue;
            const float v = ldt(cv, vb + i * vs);
            if (v > -INFINITY) last = id;
            cum += ref_exp(v - mx) * inv;
            if (u < cum) { chosen = id; break; }
        }
        st_int(tok->dtype, tok->data, offlin(tok, m), chosen >= 0 ? chosen : last);
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ sample_argmax */
/* Greedy, ties to the lower token id, as in top-k selection, so greedy and top-1 agree. */
int ref_sample_argmax(const RadArgs* a, RadStream) {
    LogitsCtx C;
    RAD_REF_TRY(logits_ctx(a, 3, false, false, &C));
    const RadTensor *lg = C.lg, *tok = &a->t[2];
    const int64_t n_vocab = C.n_vocab, M = C.M;
    if (numel(tok) < M) return RAD_E_SHAPE;

    REF_PAR_FOR(M * n_vocab)
    for (int64_t m = 0; m < M; ++m) {
        const int64_t lb = rowoff(lg, m, n_vocab), ls = laststride(lg);
        float best = -INFINITY;
        int64_t bi = -1;
        for (int64_t i = 0; i < n_vocab; ++i) {
            const float v = ldt(lg, lb + i * ls);
            if (bi < 0 || v > best) { best = v; bi = i; }
        }
        st_int(tok->dtype, tok->data, offlin(tok, m), bi);
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ sample_logprobs */
/* A summary of the raw distribution for rows with RAD_SP_LOGPROBS: the max, the sum of
 * exp(l - max), and the k largest as (id, logit) pairs, descending, ties to the lower id, ids as
 * floats (exact below 2^24). Read before any sampling stage, as OpenAI's and llama-server's
 * logprobs report. Rows without the flag are not written. Under a split vocabulary ids are global
 * (+ `vocab_off`) and the host merges ranks; an unfilled slot is id -1, logit -infinity. The sum is
 * in double. Without `params` every row is written (a drafter's candidate logprobs). */
int ref_sample_logprobs(const RadArgs* a, RadStream) {
    if (a->n_t < 3 || !a->t[0].data || !a->t[2].data) return RAD_E_INVAL;
    LogitsCtx C;
    RAD_REF_TRY(logits_ctx(a, 0, false, false, &C));
    const RadTensor *lg = C.lg, *pr = &a->t[1], *st = &a->t[2];
    const int64_t n_vocab = C.n_vocab, M = C.M, voff = C.voff;
    const int64_t k = p_int(a, "k", 0), w = 2 + 2 * k;
    if (k <= 0 || numel(st) < M * w) return RAD_E_SHAPE;
    const RadSampleParams* rp = nullptr;
    if (pr->data) RAD_REF_TRY(param_rows(pr, M, &rp));

    REF_PAR_FOR(M * n_vocab * (k + 2))
    for (int64_t m = 0; m < M; ++m) {
        if (rp && !(rp[m].flags & RAD_SP_LOGPROBS)) continue;
        const int64_t lb = rowoff(lg, m, n_vocab), ls = laststride(lg);
        const int64_t sb = rowoff(st, m, w), ss = laststride(st);
        float mx = -INFINITY;
        for (int64_t i = 0; i < n_vocab; ++i) mx = std::max(mx, ldt(lg, lb + i * ls));
        double sum = 0.0;
        for (int64_t i = 0; i < n_vocab; ++i) sum += std::exp((double)ldt(lg, lb + i * ls) - mx);
        std::vector<std::pair<float, int64_t>> top;
        top.reserve((size_t)k + 1);
        auto above = [](const std::pair<float, int64_t>& x, const std::pair<float, int64_t>& y) {
            return x.first > y.first || (x.first == y.first && x.second < y.second);
        };
        for (int64_t i = 0; i < n_vocab; ++i) {
            const std::pair<float, int64_t> e{ ldt(lg, lb + i * ls), i };
            if ((int64_t)top.size() == k && !above(e, top.back())) continue;
            top.insert(std::upper_bound(top.begin(), top.end(), e, above), e);
            if ((int64_t)top.size() > k) top.pop_back();
        }
        stt(st, sb, mx);
        stt(st, sb + ss, (float)sum);
        for (int64_t j = 0; j < k; ++j) {
            const bool have_j = j < (int64_t)top.size();
            stt(st, sb + (2 + 2 * j) * ss, have_j ? (float)(top[(size_t)j].second + voff) : -1.0f);
            stt(st, sb + (3 + 2 * j) * ss, have_j ? top[(size_t)j].first : -INFINITY);
        }
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ sample_merge_topk */
/* The vocab-parallel merge. lm_head is vocab-sharded, so each rank runs top-k over its shard and
 * the candidate sets are all-gathered: k * world_size pairs, 2 KiB at k=64 and world_size=4, versus
 * ~77 MiB for a full-logits gather (spec §9, §13).
 *
 * `gathered` is [M, world_size * n_cand] (token id, logit) pairs as raw u32 words, ids already
 * global. The output is the single-rank path's descending candidate set, so later stages are
 * unchanged. */
int ref_sample_merge_topk(const RadArgs* a, RadStream) {
    CandCtx C;
    RAD_REF_TRY(cand_ctx(a, 4, 2, 3, 1, nullptr, &C));
    const auto [ci, cv, n_cand, M, rp] = C;
    const RadTensor* gt = &a->t[0];
    /* Each entry packs a u32 id and an f32 logit in a u32 buffer, so the logit is read by bit
     * pattern (`ldt` would convert 0x40800000 to 1.08e9, not 4.0). */
    if (gt->dtype != RAD_U32 && gt->dtype != RAD_I32) return RAD_E_DTYPE;
    const int64_t per_row = numel(gt) / M;
    const int64_t n_in = per_row / 2;
    if (n_in <= 0) return RAD_E_SHAPE;
    auto bits_to_f32 = [](int64_t w) {
        const uint32_t u = (uint32_t)w;
        float f;
        std::memcpy(&f, &u, 4);
        return f;
    };

    REF_PAR_FOR(M * n_in * 4)
    for (int64_t m = 0; m < M; ++m) {
        const int64_t gb = rowoff(gt, m, per_row), gs = laststride(gt);
        const int64_t ib = rowoff(ci, m, n_cand), is = laststride(ci);
        const int64_t vb = rowoff(cv, m, n_cand), vs = laststride(cv);

        /* Selection sort over the gathered pairs, n_cand times, ties to the lower id: O(n*k) as
         * in single-rank top-k, no scratch.
         *
         * The row's own top_k is re-applied: the gather holds up to world_size * k candidates and
         * nothing later narrows them, which at top_k 1 would let sample_pick draw among several
         * instead of returning the argmax. <= 0 means the whole width. */
        const int32_t tk = rp[m].top_k;
        const int64_t keep = (rp[m].flags & RAD_SP_GREEDY) ? 0
                           : (tk > 0 && (int64_t)tk < n_cand) ? (int64_t)tk : n_cand;

        float taken_v = INFINITY;
        int64_t taken_i = -1;
        for (int64_t r = 0; r < n_cand; ++r) {
            if (r >= keep) {
                st_int(ci->dtype, ci->data, ib + r * is, -1);
                stt(cv, vb + r * vs, -INFINITY);
                continue;
            }
            float best = -INFINITY;
            int64_t best_id = -1;
            for (int64_t j = 0; j < n_in; ++j) {
                /* As int32, so the 0xffffffff hole reads as -1 and is skipped. */
                const int64_t id = (int32_t)ld_int(gt->dtype, gt->data, gb + 2 * j * gs);
                const float   v  = bits_to_f32(ld_int(gt->dtype, gt->data, gb + (2 * j + 1) * gs));
                if (id < 0) continue;
                const bool after = v < taken_v || (v == taken_v && id > taken_i);
                if (!after) continue;
                if (best_id < 0 || v > best || (v == best && id < best_id)) {
                    best = v;
                    best_id = id;
                }
            }
            st_int(ci->dtype, ci->data, ib + r * is, best_id);
            stt(cv, vb + r * vs, best_id >= 0 ? best : -INFINITY);
            if (best_id < 0) continue;
            taken_v = best;
            taken_i = best_id;
        }
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ sample_mguard_gate */
static bool mguard_cfg_valid_gate(const RadMguardCfg& c, int64_t n_groups) {
    if (!std::isfinite(c.tau_on) || !std::isfinite(c.tau_off) ||
        !std::isfinite(c.scale_width) || !std::isfinite(c.ema_alpha) ||
        !std::isfinite(c.switch_hysteresis))
        return false;
    if (c.tau_off < 0.0f || c.tau_on < c.tau_off) return false;
    if (!(c.scale_width > 0.0f)) return false;
    if (!(c.ema_alpha > 0.0f) || c.ema_alpha > 1.0f) return false;
    if (c.switch_hysteresis < 0.0f) return false;
    if ((int64_t)c.n_groups != n_groups || n_groups < 1 || n_groups > kRadMguardMaxGroups)
        return false;
    return true;
}

static bool mguard_cfg_valid_apply(const RadMguardCfg& c) {
    if (!std::isfinite(c.margin_lo) || !std::isfinite(c.margin_hi) ||
        !std::isfinite(c.native_prob_min) || !std::isfinite(c.logit_scale))
        return false;
    if (c.margin_lo < 0.0f || c.margin_hi < c.margin_lo) return false;
    if (c.native_prob_min < 0.0f || c.native_prob_min > 1.0f) return false;
    if (!(c.logit_scale > 0.0f)) return false;
    if (c.n_groups == 0u || c.n_groups > (uint32_t)kRadMguardMaxGroups) return false;
    if (c.n_classes == 0u || c.n_classes > (uint32_t)kRadMguardMaxClasses) return false;
    if (c.n_vocab == 0u) return false;
    return true;
}

static inline bool ref_mguard_is_contig(const RadTensor* t) {
    if (!t || t->rank <= 0) return false;
    int64_t expect = 1;
    for (int d = t->rank - 1; d >= 0; --d) {
        if (t->shape[d] > 1 && t->stride[d] != expect) return false;
        expect *= t->shape[d];
    }
    return true;
}

int ref_sample_mguard_gate(const RadArgs* a, RadStream) {
    if (!have(a, 8)) return RAD_E_INVAL;
    const RadTensor* hid   = &a->t[0];
    const RadTensor* aproj = &a->t[1];
    const RadTensor* tcfg  = &a->t[2];
    const RadTensor* rdesc = &a->t[3];
    const RadTensor* sstat = &a->t[4];
    const RadTensor* rstat = &a->t[5];
    const RadTensor* rgate = &a->t[6];
    const RadTensor* sprm  = &a->t[7];
    const RadTensor* comm  = (a->n_t > 8 && a->t[8].data) ? &a->t[8] : nullptr;

    if (hid->dtype != RAD_BF16 && hid->dtype != RAD_F16 && hid->dtype != RAD_F32)
        return RAD_E_DTYPE;
    if (aproj->dtype != RAD_BF16 && aproj->dtype != RAD_F32)
        return RAD_E_DTYPE;
    if ((tcfg->dtype != RAD_U32 && tcfg->dtype != RAD_I32) ||
        (rdesc->dtype != RAD_U32 && rdesc->dtype != RAD_I32) ||
        (sstat->dtype != RAD_U32 && sstat->dtype != RAD_I32) ||
        (rstat->dtype != RAD_U32 && rstat->dtype != RAD_I32) ||
        (rgate->dtype != RAD_U32 && rgate->dtype != RAD_I32) ||
        (sprm->dtype != RAD_U32 && sprm->dtype != RAD_I32))
        return RAD_E_DTYPE;
    if (comm && comm->dtype != RAD_I32) return RAD_E_DTYPE;
    if (!ref_mguard_is_contig(tcfg) || !ref_mguard_is_contig(rdesc) ||
        !ref_mguard_is_contig(sstat) || !ref_mguard_is_contig(rstat) ||
        !ref_mguard_is_contig(rgate) || !ref_mguard_is_contig(sprm))
        return RAD_E_STRIDE;

    const int64_t D = p_int(a, "d_model", hid->rank >= 2 ? hid->shape[hid->rank - 1] : 0);
    const int64_t K = p_int(a, "n_groups", aproj->rank >= 2 ? aproj->shape[0] : 0);
    if (D <= 0 || K <= 0 || K > kRadMguardMaxGroups) return RAD_E_SHAPE;
    if (hid->rank < 2 || hid->shape[hid->rank - 1] != D) return RAD_E_SHAPE;
    if (aproj->rank < 2 || aproj->shape[aproj->rank - 1] != D) return RAD_E_SHAPE;
    if ((numel(hid) % D) != 0) return RAD_E_SHAPE;
    const int64_t M = numel(hid) / D;
    if (M <= 0 || numel(aproj) < K * D) return RAD_E_SHAPE;
    if (numel(tcfg) < kRadMguardCfgWords) return RAD_E_SHAPE;
    if (numel(rdesc) < M * kRadMguardRowDescWords) return RAD_E_SHAPE;
    if (numel(rgate) < M * kRadMguardGateWords) return RAD_E_SHAPE;
    const int64_t sp_words = (int64_t)(sizeof(RadSampleParams) / 4);
    if (numel(sprm) < M * sp_words) return RAD_E_SHAPE;
    const int64_t max_seqs = numel(sstat) / kRadMguardStateWords;
    const int64_t max_rows = numel(rstat) / kRadMguardStateWords;
    if (max_seqs <= 0 || max_rows < M) return RAD_E_SHAPE;

    auto* seq_u32 = static_cast<uint32_t*>(sstat->data);
    auto* row_u32 = static_cast<uint32_t*>(rstat->data);

    /* Stage 0: commit deferred speculative states from previous step before overwriting row_state. */
    if (comm) {
        if (comm->rank != 2 || comm->shape[1] != 2) return RAD_E_SHAPE;
        const int64_t C = comm->shape[0];
        const int64_t cs = laststride(comm);
        for (int64_t i = 0; i < C; ++i) {
            const int64_t cb  = rowoff(comm, i, 2);
            const int64_t dst = ld_int(comm->dtype, comm->data, cb);
            const int64_t src = ld_int(comm->dtype, comm->data, cb + cs);
            if (dst < 0 || dst >= max_seqs || src < 0 || src >= max_rows) continue;
            std::memmove(seq_u32 + (size_t)dst * kRadMguardStateWords,
                         row_u32 + (size_t)src * kRadMguardStateWords,
                         (size_t)kRadMguardStateWords * sizeof(uint32_t));
        }
    }

    RadMguardCfg cfg{};
    std::memcpy(&cfg, tcfg->data, sizeof(cfg));
    const bool cfg_ok = mguard_cfg_valid_gate(cfg, K);

    /* Read/write via byte offsets + memcpy so 4-byte-aligned RAD_U32/RAD_I32 buffers never cause
     * misaligned struct pointer UB (RadSampleParams requires 8-byte alignment). */
    const auto* desc_bytes = static_cast<const uint8_t*>(rdesc->data);
    auto*       gate_bytes = static_cast<uint8_t*>(rgate->data);
    auto*       sp_bytes   = static_cast<uint8_t*>(sprm->data);
    auto load_desc = [&](int64_t r) {
        RadMguardRowDesc d{};
        std::memcpy(&d, desc_bytes + (size_t)r * sizeof(RadMguardRowDesc), sizeof(d));
        return d;
    };
    auto store_gate = [&](int64_t r, const RadMguardGate& g) {
        std::memcpy(gate_bytes + (size_t)r * sizeof(RadMguardGate), &g, sizeof(g));
    };
    auto store_sp = [&](int64_t r, const RadSampleParams& sp) {
        std::memcpy(sp_bytes + (size_t)r * sizeof(RadSampleParams), &sp, sizeof(sp));
    };

    /* Pre-initialize every row to inactive/greedy so orphan child rows (parent_row >= 0 with no
     * covering root) never leak stale RAD_BUF_PERSIST values. */
    {
        const RadMguardGate idle_gate{ -1, 0.0f };
        RadSampleParams idle_sp{};
        idle_sp.flags = RAD_SP_GREEDY;
        idle_sp.top_k = 0;
        for (int64_t r = 0; r < M; ++r) {
            store_gate(r, idle_gate);
            store_sp(r, idle_sp);
        }
    }

    const int64_t hs = laststride(hid);
    const int64_t as = laststride(aproj);

    for (int64_t m = 0; m < M; ++m) {
        const RadMguardRowDesc d0 = load_desc(m);
        if (d0.parent_row >= 0) continue; /* speculative child handled by its root (or left idle if orphan) */
        if (d0.seq_slot < 0 || d0.seq_slot >= max_seqs) continue;

        int32_t n_pos = d0.n_pos;
        if (n_pos < 1) n_pos = 1;
        if (m + (int64_t)n_pos > M) n_pos = (int32_t)(M - m);

        for (int32_t j = 0; j < n_pos; ++j) {
            const int64_t r = m + (int64_t)j;
            const RadMguardRowDesc dr = load_desc(r);
            if (j > 0 && dr.parent_row < 0) break; /* never invade a subsequent root's span */

            float scores[kRadMguardMaxGroups];
            bool  all_finite = true;
            const int64_t hb = rowoff(hid, r, D);
            for (int64_t k = 0; k < K; ++k) {
                const int64_t ab = rowoff(aproj, k, D);
                float sum = 0.0f;
                for (int64_t i = 0; i < D; ++i) {
                    sum += ldt(aproj, ab + i * as) * ldt(hid, hb + i * hs);
                }
                scores[k] = sum;
                if (!std::isfinite(sum)) all_finite = false;
            }

            float    ema[kRadMguardMaxGroups]{};
            uint32_t ema_init = 0u;
            int32_t  act_grp  = -1;

            if ((dr.flags & kRadMguardFlagResetState) != 0u) {
                /* Fresh cold-start EMA (new sequence or post-</think> boundary). */
            } else if (j == 0) {
                const uint32_t* st = seq_u32 + (size_t)d0.seq_slot * kRadMguardStateWords;
                for (int64_t k = 0; k < K; ++k) ema[k] = rad_mg_u32_to_f32(st[k]);
                ema_init = st[kRadMguardStateInitOff];
                act_grp  = (int32_t)st[kRadMguardStateGroupOff];
            } else {
                const int64_t p = (dr.parent_row >= m && dr.parent_row < r) ? dr.parent_row : m;
                const uint32_t* st = row_u32 + (size_t)p * kRadMguardStateWords;
                for (int64_t k = 0; k < K; ++k) ema[k] = rad_mg_u32_to_f32(st[k]);
                ema_init = st[kRadMguardStateInitOff];
                act_grp  = (int32_t)st[kRadMguardStateGroupOff];
            }

            int32_t k_act = -1;
            float   g_out = 0.0f;
            if (cfg_ok && all_finite) {
                const float alpha = std::clamp(cfg.ema_alpha, 1e-6f, 1.0f);
                if (!ema_init) {
                    for (int64_t k = 0; k < K; ++k) ema[k] = scores[k];
                    ema_init = 1u;
                    act_grp  = -1;
                } else {
                    const float keep = 1.0f - alpha;
                    for (int64_t k = 0; k < K; ++k)
                        ema[k] = keep * ema[k] + alpha * scores[k];
                }

                if ((dr.flags & kRadMguardFlagSuspended) == 0u) {
                    int32_t k_best = 0;
                    float   v_best = ema[0];
                    for (int64_t k = 1; k < K; ++k) {
                        if (ema[k] > v_best) {
                            v_best = ema[k];
                            k_best = (int32_t)k;
                        }
                    }
                    if (act_grp >= (int32_t)K) act_grp = -1;
                    if (act_grp >= 0) {
                        const float v_cur = ema[act_grp];
                        const bool dead = (cfg.tau_on == cfg.tau_off)
                                              ? (v_cur <= cfg.tau_off) : (v_cur < cfg.tau_off);
                        if (dead) {
                            act_grp = -1;
                        } else if (k_best != act_grp &&
                                   v_best >= cfg.tau_on &&
                                   v_best > v_cur + cfg.switch_hysteresis) {
                            act_grp = k_best;
                        }
                    }
                    if (act_grp < 0) {
                        if (v_best >= cfg.tau_on && v_best > cfg.tau_off) act_grp = k_best;
                    }
                    if (act_grp >= 0) {
                        const float sw = std::max(cfg.scale_width, 1e-6f);
                        const float g  = std::clamp((ema[act_grp] - cfg.tau_off) / sw, 0.0f, 1.0f);
                        if (g > 0.0f) {
                            k_act = act_grp;
                            g_out = g;
                        }
                    }
                }
            }

            uint32_t* dst_r = row_u32 + (size_t)r * kRadMguardStateWords;
            for (int64_t k = 0; k < K; ++k) dst_r[k] = rad_mg_f32_to_u32(ema[k]);
            for (int64_t k = K; k < kRadMguardMaxGroups; ++k) dst_r[k] = 0u;
            dst_r[kRadMguardStateInitOff]  = ema_init;
            dst_r[kRadMguardStateGroupOff] = (uint32_t)act_grp;
            dst_r[66] = 0u;
            dst_r[67] = 0u;

            if (j == 0 && n_pos == 1 && (dr.flags & kRadMguardFlagCommitInplace) != 0u) {
                std::memmove(seq_u32 + (size_t)d0.seq_slot * kRadMguardStateWords,
                             dst_r, (size_t)kRadMguardStateWords * sizeof(uint32_t));
            }

            store_gate(r, RadMguardGate{ k_act, g_out });
            RadSampleParams sp{};
            if (k_act >= 0 && g_out > 0.0f) {
                sp.flags = 0u;
                sp.top_k = std::clamp(dr.top_k, 1, kRadMguardMaxTopK);
            } else {
                sp.flags = RAD_SP_GREEDY;
                sp.top_k = 0;
            }
            store_sp(r, sp);
        }
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ sample_mguard_apply */
int ref_sample_mguard_apply(const RadArgs* a, RadStream) {
    if (!have(a, 9)) return RAD_E_INVAL;
    const RadTensor* lg    = &a->t[0];
    const RadTensor* ci    = &a->t[1];
    const RadTensor* cv    = &a->t[2];
    const RadTensor* rgate = &a->t[3];
    const RadTensor* rdesc = &a->t[4];
    const RadTensor* tcfg  = &a->t[5];
    const RadTensor* tcls  = &a->t[6];
    const RadTensor* clut  = &a->t[7];
    const RadTensor* cscr  = &a->t[8];

    if (lg->dtype != RAD_F32 || cv->dtype != RAD_F32 || clut->dtype != RAD_F32)
        return RAD_E_DTYPE;
    if (ci->dtype != RAD_I32) return RAD_E_DTYPE;
    if ((rgate->dtype != RAD_U32 && rgate->dtype != RAD_I32) ||
        (rdesc->dtype != RAD_U32 && rdesc->dtype != RAD_I32) ||
        (tcfg->dtype != RAD_U32 && tcfg->dtype != RAD_I32))
        return RAD_E_DTYPE;
    if (tcls->dtype != RAD_U8 || cscr->dtype != RAD_U8) return RAD_E_DTYPE;
    if (!ref_mguard_is_contig(rgate) || !ref_mguard_is_contig(rdesc) ||
        !ref_mguard_is_contig(tcfg) || !ref_mguard_is_contig(tcls) ||
        !ref_mguard_is_contig(cscr))
        return RAD_E_STRIDE;

    const int64_t n_vocab = p_int(a, "n_vocab", lg->rank >= 2 ? lg->shape[lg->rank - 1] : 0);
    const int64_t n_cand  = p_int(a, "n_cand", ci->rank >= 2 ? ci->shape[ci->rank - 1] : 0);
    const int64_t voff    = p_int(a, "vocab_off", 0);
    if (n_vocab <= 0 || n_cand <= 0 || voff < 0) return RAD_E_SHAPE;
    if (lg->rank < 2 || lg->shape[lg->rank - 1] != n_vocab) return RAD_E_SHAPE;
    if (ci->rank < 2 || ci->shape[ci->rank - 1] != n_cand) return RAD_E_SHAPE;
    if (cv->rank < 2 || cv->shape[cv->rank - 1] != n_cand) return RAD_E_SHAPE;
    if ((numel(lg) % n_vocab) != 0) return RAD_E_SHAPE;
    const int64_t M = numel(lg) / n_vocab;
    if (M <= 0 || numel(ci) < M * n_cand || numel(cv) < M * n_cand) return RAD_E_SHAPE;
    if (numel(rgate) < M * kRadMguardGateWords || numel(rdesc) < M * kRadMguardRowDescWords)
        return RAD_E_SHAPE;
    if (numel(tcfg) < kRadMguardCfgWords || numel(cscr) < kRadMguardMaxClasses)
        return RAD_E_SHAPE;

    RadMguardCfg cfg{};
    std::memcpy(&cfg, tcfg->data, sizeof(cfg));
    if (cfg.n_vocab > (uint32_t)INT32_MAX) return RAD_E_SHAPE;
    if (!mguard_cfg_valid_apply(cfg)) return RAD_OK;

    const int32_t K = (int32_t)cfg.n_groups;
    const int32_t U = (int32_t)cfg.n_classes;
    const int32_t V = (int32_t)cfg.n_vocab;
    const int64_t lut_cols = (clut->rank >= 2) ? clut->shape[clut->rank - 1] : 0;
    const int64_t lut_rows = (lut_cols > 0) ? (numel(clut) / lut_cols) : 0;
    if (numel(tcls) < (int64_t)cfg.n_vocab || lut_cols < (int64_t)K || lut_rows < (int64_t)U)
        return RAD_E_SHAPE;

    const auto* gate_bytes = static_cast<const uint8_t*>(rgate->data);
    const auto* desc_bytes = static_cast<const uint8_t*>(rdesc->data);
    const auto* tc_ptr     = static_cast<const uint8_t*>(tcls->data);
    const auto* cs_ptr     = static_cast<const uint8_t*>(cscr->data);

    const int64_t ls  = laststride(lg);
    const int64_t is  = laststride(ci);
    const int64_t vs  = laststride(cv);
    const int64_t lus = laststride(clut);

    for (int64_t m = 0; m < M; ++m) {
        RadMguardGate gt{};
        std::memcpy(&gt, gate_bytes + (size_t)m * sizeof(RadMguardGate), sizeof(gt));
        if (gt.k_act < 0 || gt.k_act >= K || !(gt.g > 0.0f) || !std::isfinite(gt.g))
            continue;

        RadMguardRowDesc dr{};
        std::memcpy(&dr, desc_bytes + (size_t)m * sizeof(RadMguardRowDesc), sizeof(dr));
        const bool prelax = (dr.flags & kRadMguardFlagPromptRelax) != 0u;
        const int32_t k_lim = std::clamp(dr.top_k, 1, kRadMguardMaxTopK);
        const int32_t scan_n = (int32_t)std::min<int64_t>(n_cand, k_lim);

        const int64_t ib = rowoff(ci, m, n_cand);
        const int64_t vb = rowoff(cv, m, n_cand);

        int32_t ids[kRadMguardMaxTopK];
        float   rzs[kRadMguardMaxTopK];
        float   pens[kRadMguardMaxTopK];
        uint8_t isnat[kRadMguardMaxTopK];
        int32_t cnt = 0;
        int32_t top1_j = -1;
        float   z_top  = -INFINITY;
        bool    bad_rz = false;

        for (int32_t j = 0; j < scan_n; ++j) {
            const int32_t id = (int32_t)ld_int(ci->dtype, ci->data, ib + j * is);
            const float   v  = ldt(cv, vb + j * vs);
            if (id < 0 || id >= V || !std::isfinite(v)) continue;
            bool dup = false;
            for (int32_t p = 0; p < cnt; ++p) {
                if (ids[p] == id) { dup = true; break; }
            }
            if (dup) continue;
            const float rz = v * cfg.logit_scale;
            if (!std::isfinite(rz)) { bad_rz = true; break; }
            const uint8_t cls = tc_ptr[id];
            const bool relaxed = prelax && rad_mg_is_prompt_relaxed(dr.prompt_relaxed_mask, cls);
            float pen = 0.0f;
            if (!relaxed && (int32_t)cls < U) {
                const float raw_p = ldt(clut, rowoff(clut, cls, lut_cols) + gt.k_act * lus);
                if (raw_p < 0.0f && std::isfinite(raw_p)) pen = raw_p;
            }
            const bool nat = (pen == 0.0f) && ((int32_t)cls < U) &&
                             (cs_ptr[cls] != 0u) && !relaxed;
            if (top1_j < 0 || rz > z_top || (rz == z_top && id < ids[top1_j])) {
                z_top  = rz;
                top1_j = cnt;
            }
            ids[cnt]   = id;
            rzs[cnt]   = rz;
            pens[cnt]  = pen;
            isnat[cnt] = nat ? 1u : 0u;
            ++cnt;
        }
        if (bad_rz || cnt <= 0 || top1_j < 0) continue;

        float w_margin = 1.0f;
        if (pens[top1_j] < 0.0f) {
            bool  has_nat  = false;
            float z_native = -INFINITY;
            for (int32_t j = 0; j < cnt; ++j) {
                if (isnat[j] && (!has_nat || rzs[j] > z_native)) {
                    has_nat  = true;
                    z_native = rzs[j];
                }
            }
            if (!has_nat) continue;

            const float gap = std::max(0.0f, z_top - z_native);
            float p_native = 0.0f;
            if (cfg.native_prob_min > 0.0f) {
                double z_sum = 0.0, nat_sum = 0.0;
                for (int32_t j = 0; j < cnt; ++j) {
                    const double w = std::exp((double)rzs[j] - (double)z_top);
                    z_sum += w;
                    if (isnat[j]) nat_sum += w;
                }
                p_native = (z_sum > 0.0) ? (float)(nat_sum / z_sum) : 0.0f;
            }
            if (gap <= cfg.margin_lo ||
                (cfg.native_prob_min > 0.0f && p_native >= cfg.native_prob_min)) {
                w_margin = 1.0f;
            } else if (gap < cfg.margin_hi) {
                const float span = std::max(cfg.margin_hi - cfg.margin_lo, 1e-6f);
                w_margin = std::clamp((cfg.margin_hi - gap) / span, 0.0f, 1.0f);
            } else {
                continue;
            }
        }
        if (!(w_margin > 0.0f)) continue;

        const float   eff_scale = (gt.g * w_margin) / cfg.logit_scale;
        const int64_t lb        = rowoff(lg, m, n_vocab);
        for (int32_t j = 0; j < cnt; ++j) {
            if (!(pens[j] < 0.0f)) continue;
            const float delta = eff_scale * pens[j];
            if (!(delta < 0.0f) || !std::isfinite(delta)) continue;
            const int64_t lcol = (int64_t)ids[j] - voff;
            if (lcol < 0 || lcol >= n_vocab) continue;
            const int64_t off = lb + lcol * ls;
            const float   cur = ldt(lg, off);
            if (!std::isfinite(cur)) continue;
            stt(lg, off, cur + delta);
        }
    }
    return RAD_OK;
}

