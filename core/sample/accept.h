/* accept.h -- speculative acceptance. Verification is a declared op; acceptance is core sampler
 * logic (spec §10), so it lives beside the chain that produced the distributions it compares.
 *
 * Two exact acceptance mechanisms are provided:
 *
 *   1. Agreement with the target's own token (`accept_greedy`, `accept_tree`). A drafted token is
 *      accepted when it equals the token the target produced at that position: the argmax at
 *      temperature 0, the target's sampled draw above it. Both are exact, provided each verified
 *      position draws from its own RNG coordinate (`p.pos = n_out + k` in sampler.cpp): the first
 *      emitted token is the target's draw whether the draft agreed or not, and every later
 *      position is conditioned on a prefix accepted only because it matched. Exact given the same
 *      logits; a verify step computes logits at a different M than a decode step, so text matches
 *      a non-speculative run exactly at temperature 0 and mostly above it (see
 *      Engine::collect_step). Requires no draft probabilities (used by n-gram / prompt-lookup /
 *      uncoupled greedy drafts), at the cost of acceptance rate P(y == x) at positive
 *      temperatures.
 *
 *   2. Exact stochastic rejection sampling (`accept_reject_token`, `accept_reject`, and the
 *      cross-backend `sample_reject` op): when draft probability q(x) (and optionally full draft
 *      probabilities q(y) over the candidate set) is available, accepts x with probability
 *      min(1, p(x) / q(x)) and on rejection resamples from the exact normalized residual
 *      (p - q)_+. Preserves exact target marginal p(y) while raising acceptance rate to
 *      sum_y min(p(y), q(y)) = 1 - TV(p, q). Falls back cleanly to exact target draws when draft
 *      probabilities are unavailable.
 *
 * Note: coupled drafters (--draft-coupling) also support FP64 shortlist maximal coupling via
 * `mtp_couple_verify` / `mtp_trav_verify`. Accepting on argmax at a positive temperature is never
 * exact and is never used.
 *
 * Consumers of `n_accepted`: the scheduler frees paged KV blocks past the accepted position. The
 * linear-attention kernels do not recompute: the recurrent state and conv window have absorbed the
 * rejected tokens, and libr4d keeps the conv state as a rolling window of `conv_width-1 + n_spec`
 * entries read at the slot the last accepted token left. A rejection is a read-offset change, which
 * is why `num_accepted` is an operand of `gdn_conv_update` and `gdn_recurrent_update`
 * (docs/OPS.md, spec §10).
 */
#pragma once
#include "../rad_internal.h"

#include <cstdint>

namespace rad {

/* Acceptance by agreement over precomputed target tokens. `target` is [n_draft+1]: the token the
 * target produced at each verified position plus the bonus position past the last draft token.
 * It is the argmax at temperature 0 and the sampled draw above it; the name describes the
 * temperature-0 case, but the rule is exact for both (see the file header).
 *
 * Writes n_accepted+1 tokens into `out` (capacity n_draft+1) and sets *n_accepted. Returns
 * RAD_OK. Always emits at least one token: the target's own token after the last accepted one. */
int accept_greedy(const int32_t* draft, int n_draft, const int32_t* target,
                  int32_t* out, int32_t* n_accepted);

/* Exact stochastic rejection sampling for one verified position over a post-filter target
 * candidate distribution (cand_idx[0..n_cand), cand_val[0..n_cand)):
 *   - If draft_tok >= 0 and draft_q > 0 (finite): accepts draft_tok when p(draft_tok) >= qx or
 *     u_accept * qx < p(draft_tok), where qx = min(draft_q, 1.0). On rejection, resamples from
 *     the exact normalized residual max(0, p(y) - q(y)) using u_resid when draft_probs is
 *     supplied (or from p(y) * I[y != draft_tok] when draft_probs is null, exact for
 *     deterministic drafters q = delta_{draft_tok}).
 *   - If draft_probs is provided (and draft_idx is null), it must be [n_cand] aligned with
 *     cand_idx and give q(cand_idx[j]).
 *   - If both draft_probs and draft_idx are provided, they give a token-ID-indexed draft shortlist
 *     of width n_draft_cand covering the draft distribution's support (unused slots have
 *     draft_idx[k] < 0, omitted tokens are treated as q(y) = 0, and draft_q must equal
 *     q(draft_tok)); q(y) is looked up by token ID independently of target cand_idx ordering
 *     (zero-sync GPU compatible).
 *   - If draft_probs is null and draft_q >= 1.0 (deterministic point-mass proposal q = delta_x),
 *     q(y) = 0 for y != draft_tok is exact and rejection runs with min(1, p(x)) + p(y | y != x).
 *   - If draft_tok < 0, !(draft_q > 0), or (draft_probs == null && draft_q < 1.0) (stochastic
 *     draft without full q(y)): falls back cleanly to an exact draw from target distribution p
 *     using u_pick (guaranteeing zero mathematical bias).
 * Writes the emitted token to *out_tok and optionally sets *accepted (true iff draft_tok was
 * accepted). Returns RAD_OK or RAD_E_INVAL. */
int accept_reject_token(const int32_t* cand_idx, const float* cand_val, int64_t n_cand,
                        int32_t draft_tok, float draft_q, const float* draft_probs,
                        double u_accept, double u_resid, double u_pick,
                        int32_t* out_tok, bool* accepted = nullptr,
                        const int32_t* draft_idx = nullptr, int64_t n_draft_cand = 0);

/* Sequence-level exact stochastic rejection verification over `n_draft` draft tokens and
 * `n_draft + 1` target candidate rows (`cand_idx`, `cand_val` laid out as [n_draft + 1, n_cand],
 * and optional `draft_probs` / `draft_idx` laid out as [n_draft, stride] where stride is
 * `n_draft_cand` if `draft_idx != nullptr` else `n_cand`). Each verified position k uses
 * deterministic splitmix64 uniforms (RAD_SAMPLE_KEY_ACCEPT, RAD_SAMPLE_KEY_RESID,
 * RAD_SAMPLE_KEY_PICK) at (seed, pos_base + k). When `draft_q` is null, `draft_q[k] <= 0`, or
 * `draft_probs == null && draft_q[k] < 1.0`, position k falls back cleanly to an exact target
 * draw and agreement check. Writes n_accepted + 1 tokens into `out` and sets *n_accepted. */
int accept_reject(const int32_t* draft, const float* draft_q, const float* draft_probs,
                  int n_draft, const int32_t* cand_idx, const float* cand_val, int64_t n_cand,
                  uint64_t seed, uint64_t pos_base, int32_t* out, int32_t* n_accepted,
                  const int32_t* draft_idx = nullptr, int64_t n_draft_cand = 0);

/* The same rule over a tree (rad_drafter_tree). Node 0 is the verify's first row (the bonus token
 * it starts from); node j, 1 <= j <= n_draft, is draft[j - 1], verified at row j, and its parent
 * is node parent[j - 1] (< j), or node j - 1 when `parent` is null (a chain). `target[r]` is the
 * target's token after node r's row.
 *
 * From node 0, take the lowest-numbered child whose token is the target's at the current node,
 * while there is one. Writes the walk's nodes to path[0..n_accepted) and the emitted tokens to
 * out[0..n_accepted]: out[t] is the target's token at path[t - 1] (node 0 for t = 0), which equals
 * the accepted draft there, and out[n_accepted] is the bonus. The card's acceptance
 * (sched/advance_impl.h, ADV_ACCEPT) walks the same way. */
inline int accept_tree(const int32_t* draft, const int32_t* parent, int n_draft,
                       const int32_t* target, int32_t* out, int32_t* path, int32_t* n_accepted) {
    if (!draft || !target || !out || !path || !n_accepted || n_draft < 0) return RAD_E_INVAL;
    int32_t cur = 0, acc = 0;
    for (;;) {
        int32_t nxt = -1;
        for (int32_t j = cur + 1; j <= n_draft; ++j) {
            int32_t p = parent ? parent[j - 1] : j - 1;
            if (p < 0 || p >= j) p = j - 1;     /* as the builder and ADV_TRUNK read it */
            if (p == cur && draft[j - 1] == target[cur]) { nxt = j; break; }
        }
        if (nxt < 0) break;
        path[acc++] = nxt;
        cur = nxt;
    }
    for (int32_t t = 0; t <= acc; ++t) out[t] = target[t == 0 ? 0 : path[t - 1]];
    *n_accepted = acc;
    return RAD_OK;
}

/* Where a verify step's emission ends: at the first end-of-generation token among `out`'s
 * n_accepted + 1 tokens (accept_greedy's output), which is emitted, or after all of them. Returns
 * the number of accepted drafts to commit, at most `n_accepted`. A drafter that predicts the stop
 * token agrees with the target, so without the cut the run would continue into the next turn.
 * The card's acceptance (sched/advance_impl.h, ADV_ACCEPT) applies the same rule, and the engine
 * refuses a step where the two disagree. */
template <class IsEog>
inline int32_t accept_cut_at_eog(const int32_t* out, int32_t n_accepted, IsEog&& is_eog) {
    for (int32_t j = 0; j <= n_accepted; ++j)
        if (is_eog(out[j])) return j;
    return n_accepted;
}

}  /* namespace rad */
