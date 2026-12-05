/* accept.cpp -- acceptance for speculative decoding. See accept.h for the exactness rules.
 */
#include "accept.h"
#include "rad_sample.h"

#include <cmath>

namespace rad {

int accept_greedy(const int32_t* draft, int n_draft, const int32_t* target,
                  int32_t* out, int32_t* n_accepted) {
    if (!target || !out || !n_accepted || n_draft < 0) return RAD_E_INVAL;
    if (n_draft > 0 && !draft) return RAD_E_INVAL;

    int i = 0;
    for (; i < n_draft; ++i) {
        if (draft[i] != target[i]) break;
        out[i] = draft[i];
    }
    /* The target's token at position i is correct to emit either way: the bonus token on a full
     * run, the correction on a rejection. */
    out[i] = target[i];
    *n_accepted = i;
    return RAD_OK;
}

int accept_reject_token(const int32_t* cand_idx, const float* cand_val, int64_t n_cand,
                        int32_t draft_tok, float draft_q, const float* draft_probs,
                        double u_accept, double u_resid, double u_pick,
                        int32_t* out_tok, bool* accepted,
                        const int32_t* draft_idx, int64_t n_draft_cand) {
    if (!cand_idx || !cand_val || !out_tok || n_cand <= 0) return RAD_E_INVAL;
    if (draft_idx && (!draft_probs || n_draft_cand <= 0)) return RAD_E_INVAL;
    if (accepted) *accepted = false;

    float mx = -INFINITY;
    for (int64_t j = 0; j < n_cand; ++j) {
        if (cand_idx[j] < 0) continue;
        const float v = cand_val[j];
        if (!std::isfinite(v)) continue;
        if (v > mx) mx = v;
    }
    if (!std::isfinite(mx)) {
        *out_tok = -1;
        return RAD_OK;
    }

    double sum = 0.0;
    int32_t last_valid = -1;
    for (int64_t j = 0; j < n_cand; ++j) {
        const int32_t id = cand_idx[j];
        if (id < 0) continue;
        const float v = cand_val[j];
        if (!std::isfinite(v)) continue;
        last_valid = id;
        sum += std::exp((double)v - (double)mx);
    }
    if (!(sum > 0.0) || !std::isfinite(sum)) {
        *out_tok = last_valid;
        return RAD_OK;
    }

    auto draw_from_p = [&](double u) -> int32_t {
        double c = u * sum;
        int32_t last = last_valid;
        for (int64_t j = 0; j < n_cand; ++j) {
            const int32_t id = cand_idx[j];
            if (id < 0) continue;
            const float v = cand_val[j];
            if (!std::isfinite(v)) continue;
            const double w = std::exp((double)v - (double)mx);
            if (w > 0.0) {
                last = id;
                c -= w;
                if (c < 0.0) return id;
            }
        }
        return last;
    };

    const bool has_draft  = (draft_tok >= 0) && std::isfinite(draft_q) && (draft_q > 0.0f);
    const bool has_full_q = (draft_probs != nullptr);
    const bool det_q      = (!has_full_q && draft_q >= 1.0f);
    if (!has_draft || !(has_full_q || det_q)) {
        const int32_t y = draw_from_p(u_pick);
        *out_tok = y;
        if (accepted) *accepted = (draft_tok >= 0 && y == draft_tok);
        return RAD_OK;
    }

    double p_x = 0.0;
    for (int64_t j = 0; j < n_cand; ++j) {
        if (cand_idx[j] != draft_tok) continue;
        const float v = cand_val[j];
        if (!std::isfinite(v)) continue;
        p_x += std::exp((double)v - (double)mx) / sum;
    }

    const double qx = ((double)draft_q > 1.0) ? 1.0 : (double)draft_q;
    if (p_x >= qx || u_accept * qx < p_x) {
        *out_tok = draft_tok;
        if (accepted) *accepted = true;
        return RAD_OK;
    }

    auto lookup_q = [&](int64_t j, int32_t id) -> double {
        if (!draft_probs) return 0.0;
        if (draft_idx) {
            double q = 0.0;
            for (int64_t k = 0; k < n_draft_cand; ++k) {
                if (draft_idx[k] == id) {
                    const float dp = draft_probs[k];
                    if (std::isfinite(dp) && dp > 0.0f) q += (double)dp;
                }
            }
            return q;
        }
        const float dp = draft_probs[j];
        return (std::isfinite(dp) && dp > 0.0f) ? (double)dp : 0.0;
    };

    /* Rejected (p_x < qx): resample from exact normalized residual max(0, p - q). */
    double R = 0.0;
    for (int64_t j = 0; j < n_cand; ++j) {
        const int32_t id = cand_idx[j];
        if (id < 0 || id == draft_tok) continue;
        const float v = cand_val[j];
        if (!std::isfinite(v)) continue;
        const double pj = std::exp((double)v - (double)mx) / sum;
        const double qj = lookup_q(j, id);
        const double rj = pj - qj;
        if (rj > 0.0) R += rj;
    }

    if (R > 0.0 && std::isfinite(R)) {
        double c = u_resid * R;
        int32_t last_r = -1;
        for (int64_t j = 0; j < n_cand; ++j) {
            const int32_t id = cand_idx[j];
            if (id < 0 || id == draft_tok) continue;
            const float v = cand_val[j];
            if (!std::isfinite(v)) continue;
            const double pj = std::exp((double)v - (double)mx) / sum;
            const double qj = lookup_q(j, id);
            const double rj = pj - qj;
            if (rj > 0.0) {
                last_r = id;
                c -= rj;
                if (c < 0.0) {
                    *out_tok = id;
                    return RAD_OK;
                }
            }
        }
        *out_tok = last_r;
        return RAD_OK;
    }

    /* Residual collapsed to 0 (e.g. FP64 cancellation or mis-normalized q): fall back to p. */
    const int32_t y = draw_from_p(u_resid);
    *out_tok = y;
    if (accepted) *accepted = (y == draft_tok);
    return RAD_OK;
}

int accept_reject(const int32_t* draft, const float* draft_q, const float* draft_probs,
                  int n_draft, const int32_t* cand_idx, const float* cand_val, int64_t n_cand,
                  uint64_t seed, uint64_t pos_base, int32_t* out, int32_t* n_accepted,
                  const int32_t* draft_idx, int64_t n_draft_cand) {
    if (!cand_idx || !cand_val || !out || !n_accepted || n_draft < 0 || n_cand <= 0)
        return RAD_E_INVAL;
    if (n_draft > 0 && !draft) return RAD_E_INVAL;
    if (draft_idx && (!draft_probs || n_draft_cand <= 0)) return RAD_E_INVAL;

    const int64_t dp_stride = draft_idx ? n_draft_cand : n_cand;
    int acc = 0;
    for (; acc < n_draft; ++acc) {
        const uint64_t pos = pos_base + (uint64_t)acc;
        const double u_acc  = (double)rad_sample_uniform01(seed ^ RAD_SAMPLE_KEY_ACCEPT, pos);
        const double u_res  = (double)rad_sample_uniform01(seed ^ RAD_SAMPLE_KEY_RESID,  pos);
        const double u_pick = (double)rad_sample_uniform01(seed ^ RAD_SAMPLE_KEY_PICK,   pos);
        const float qx = draft_q ? draft_q[acc] : 0.0f;
        const float* dp = draft_probs ? (draft_probs + (int64_t)acc * dp_stride) : nullptr;
        const int32_t* di = draft_idx ? (draft_idx + (int64_t)acc * dp_stride) : nullptr;
        int32_t tok = -1;
        bool ok = false;
        const int st = accept_reject_token(cand_idx + (int64_t)acc * n_cand,
                                           cand_val + (int64_t)acc * n_cand,
                                           n_cand, draft[acc], qx, dp,
                                           u_acc, u_res, u_pick, &tok, &ok,
                                           di, draft_idx ? n_draft_cand : 0);
        if (st != RAD_OK) return st;
        out[acc] = tok;
        if (!ok) {
            *n_accepted = acc;
            return RAD_OK;
        }
    }

    /* All draft tokens accepted: emit the bonus token from target row n_draft. */
    const uint64_t pos = pos_base + (uint64_t)n_draft;
    const double u_pick = (double)rad_sample_uniform01(seed ^ RAD_SAMPLE_KEY_PICK, pos);
    int32_t bonus = -1;
    const int st = accept_reject_token(cand_idx + (int64_t)n_draft * n_cand,
                                       cand_val + (int64_t)n_draft * n_cand,
                                       n_cand, -1, 0.0f, nullptr,
                                       0.0, 0.0, u_pick, &bonus, nullptr);
    if (st != RAD_OK) return st;
    out[n_draft] = bonus;
    *n_accepted = n_draft;
    return RAD_OK;
}

}  /* namespace rad */
