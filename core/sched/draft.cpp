/* draft.cpp -- the static draft-depth policy and the adaptive one (`--draft-window adaptive`).
 * See draft.h.
 */
#include "draft.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>

namespace rad {

namespace {

/* Step-cost prior, a shape rather than a measurement: each draft adds 6% to a step (one serial
 * head round plus one verify row on a weight-bound step). Once anything is measured only its
 * ratios are used: an unmeasured depth is the nearest measured one scaled by prior(d) / prior(d'). */
constexpr double kCostSlope = 0.06;
double cost_prior(int d) { return 1.0 + kCostSlope * (double)d; }

/* A step-time mean is a running mean for the first steps, then a moving average with a half-life
 * of 32 steps: long enough to average out one-off costs (a tier copy, a recording, a prefix-cache
 * trim), short enough to follow a context growing by a few thousand tokens over a reply. */
constexpr double kCostHalfLife = 32.0;
/* Once a key has 4 samples, one step counts for at most 4x its mean. A step that waited on
 * something else (a first recording, an allocation, a host stall) says nothing about its depth's
 * cost. Below 4 samples the mean is not a trustworthy reference to clip against. */
constexpr double kCostOutlier = 4.0;
constexpr int64_t kCostClipAfter = 4;

/* The prior weighs as much as this many verifies. The (n+1)-th verify moves an estimate by
 * 1 / (n + k + 1), a running mean over prior and evidence, until that falls below the half-life's
 * step and the moving average takes over. Without it a sequence would spend its first ~16
 * verifies at the prior's window, most of a short answer. */
constexpr double kPriorWeight = 4.0;

/* The weight of the (n+1)-th sample in an estimate that is a running mean until 1 / (n + 1)
 * falls below a moving average's step at half-life `h` samples, and that average after. */
double settle_weight(double h, int64_t n) {
    return std::fmax(1.0 - std::exp2(-1.0 / h), 1.0 / (double)(n + 1));
}

/* The median of n samples (n > 0), on a copy: a paired probe's side, where one slow step (a host
 * stall, a tier copy) would move a mean of eight by several percent. */
double median(const double* v, int n) {
    double t[RAD_SCHED_MAX_SPEC];
    if (n > RAD_SCHED_MAX_SPEC) n = RAD_SCHED_MAX_SPEC;
    for (int i = 0; i < n; ++i) t[i] = v[i];
    std::sort(t, t + n);
    return n % 2 ? t[n / 2] : 0.5 * (t[n / 2 - 1] + t[n / 2]);
}

}  /* namespace */

int DraftController::configure(const Params& p) {
    if (p.max_depth < 0 || p.max_depth > RAD_SCHED_MAX_SPEC) {
        RAD_ERR("draft depth %d is outside 0..%d -- the verify kernel band is %d query rows",
                p.max_depth, RAD_SCHED_MAX_SPEC, RAD_SCHED_MAX_SPEC);
        return RAD_E_INVAL;
    }
    p_ = p;
    tot_drafted_ = tot_accepted_ = 0;
    for (int j = 0; j < RAD_SCHED_MAX_SPEC; ++j) { reach_[j] = 0; hit_[j] = 0; }
    seen_ = 0;

    adapt_ = p.adapt && p.max_depth > 0;
    alpha_ = 1.0 - std::exp2(-1.0 / kHalfLife);
    step_d_ = 0;
    step_w_ = 0;
    step_held_ = 0;
    prior_n_ = 0;
    for (int j = 0; j < RAD_SCHED_MAX_SPEC; ++j) prior_[j] = 0.0f;
    for (int d = 0; d <= RAD_SCHED_MAX_SPEC; ++d) {
        by_depth_[d] = 0;
        for (int c = 0; c < kCostClasses; ++c) {
            cost_ms_[d][c] = 0.0; cost_n_[d][c] = 0; cost_at_[d][c] = 0;
        }
    }
    for (int c = 0; c < kCostClasses; ++c) class_steps_[c] = 0;
    probe_d_ = probe_c_ = probe_from_ = probe_i_ = probe_total_ = probe_warm_ = pair_skip_ = 0;
    pair_n_[0] = pair_n_[1] = 0;
    for (int c = 0; c < kCostClasses; ++c)
        for (int d = 0; d <= RAD_SCHED_MAX_SPEC; ++d) { pair_ref_[c][d] = 0; pair_r_[c][d] = 0.0; }
    probes_ = 0;
    startup_left_ = p.warmup_steps > 0 ? p.warmup_steps : 0;
    if (adapt_)
        RAD_INFO("draft depth: adaptive, %d..%d; a sequence stops at the first draft emitted less "
                 "than %.0f%% of the time, and the depth moves at +%.0f%% at most every %d steps; "
                 "a neighbouring depth is timed for %d steps once its time is %d steps old; step "
                 "times are kept per row count from the %lld-th decode step",
                 kMinDepth, p_.max_depth, 100.0 * kDraftMinChance, 100.0 * kHyst, kHold,
                 kProbeSteps, kProbeEvery, (long long)startup_left_ + 1);
    return RAD_OK;
}

void DraftController::observe(int drafted, int accepted) {
    if (drafted <= 0) return;
    if (drafted > RAD_SCHED_MAX_SPEC) drafted = RAD_SCHED_MAX_SPEC;
    if (accepted < 0) accepted = 0;
    if (accepted > drafted) accepted = drafted;
    tot_drafted_  += drafted;
    tot_accepted_ += accepted;

    /* Position j is evaluated only if every earlier position was accepted: 0..accepted-1 are
     * evaluated and accepted, position `accepted` (if drafted) evaluated and rejected, and nothing
     * past it is reached. */
    const int last = accepted < drafted ? accepted : drafted - 1;
    for (int j = 0; j <= last; ++j) {
        ++reach_[j];
        if (j < accepted) ++hit_[j];
    }
    if (drafted > seen_) seen_ = drafted;
    if (adapt_) ++by_depth_[drafted];
}

/* ------------------------------------------------------------------ the step's cost */
int DraftController::cost_class(int n_rows) {
    if (n_rows < 1) return 0;
    return n_rows < kCostClasses ? n_rows - 1 : kCostClasses - 1;
}

void DraftController::step_time(int depth, int n_rows, double ms) {
    if (!adapt_ || depth < 1 || depth > p_.max_depth || n_rows < 1 || !(ms > 0.0) ||
        !std::isfinite(ms))
        return;
    /* The engine's own warm-up: its first decode steps say nothing about any depth. */
    if (startup_left_ > 0) {
        --startup_left_;
        return;
    }
    const int c = cost_class(n_rows);
    /* A probe in flight: past its warm-up, its depth's and its reference's steps, alternated, are
     * kept apart as a pair as well (plan_step reads their medians when the probe ends). */
    if (probe_d_ > 0 && c == probe_c_) {
        const int side = depth == probe_d_ ? 0 : depth == probe_from_ ? 1 : -1;
        if (side == 0 && pair_skip_ > 0) {
            --pair_skip_;
        } else if (side >= 0 && pair_skip_ == 0 && pair_n_[side] < 2 * kProbeSteps) {
            pair_v_[side][pair_n_[side]++] = ms;
        }
    }
    double&  m = cost_ms_[depth][c];
    int64_t& n = cost_n_[depth][c];
    if (n < kCostWarm) {
        /* The warm-up: its steps ran while their pass shapes recorded. Their mean stands until a
         * step past them arrives, so a key timed once still prices its depth. */
        m = n ? m + (ms - m) / (double)(n + 1) : ms;
    } else if (n == kCostWarm) {
        m = ms;                                   /* the first step past the warm-up restarts it */
    } else {
        const int64_t k = n - kCostWarm;          /* samples past the warm-up */
        if (k >= kCostClipAfter && ms > kCostOutlier * m) ms = kCostOutlier * m;
        m += settle_weight(kCostHalfLife, k) * (ms - m);
    }
    ++n;
    cost_at_[depth][c] = class_steps_[c];
}

bool DraftController::cost_trusted(int depth, int n_rows) const {
    if (depth < 1 || depth > RAD_SCHED_MAX_SPEC || n_rows < 1) return false;
    return cost_n_[depth][cost_class(n_rows)] >= (int64_t)(kCostWarm + kCostTrust);
}

int64_t DraftController::cost_samples(int depth, int n_rows) const {
    if (depth < 1 || depth > RAD_SCHED_MAX_SPEC || n_rows < 1) return 0;
    return cost_n_[depth][cost_class(n_rows)];
}

double DraftController::step_cost(int depth, int n_rows) const {
    if (depth < 1 || depth > RAD_SCHED_MAX_SPEC) return 0.0;
    const int c = n_rows >= 1 ? cost_class(n_rows) : 0;
    if (cost_n_[depth][c] > 0) return cost_ms_[depth][c];
    /* Nearest measured key: this class first (nearest depth, shallower on a tie), then the
     * nearest class. Only its ratio to the prior is borrowed, so D's comparison across depths in
     * one class follows the prior's shape until those depths are measured. */
    for (int dc = 0; dc < kCostClasses; ++dc) {
        for (int sgn = 0; sgn < 2; ++sgn) {
            const int k = sgn ? c + dc : c - dc;
            if (k < 0 || k >= kCostClasses || (dc == 0 && sgn)) continue;
            int best = -1;
            for (int d = 1; d <= p_.max_depth; ++d) {
                if (cost_n_[d][k] <= 0) continue;
                if (best < 0 || std::abs(d - depth) < std::abs(best - depth)) best = d;
            }
            if (best > 0) return cost_ms_[best][k] * cost_prior(depth) / cost_prior(best);
        }
    }
    return cost_prior(depth);
}

/* ------------------------------------------------------------------ one sequence */
int DraftController::stop_of(const float* a) const {
    double p = 1.0;
    int d = 0;
    while (d < p_.max_depth) {
        p *= (double)a[d];
        if (p < kDraftMinChance) break;
        ++d;
    }
    return d < kMinDepth ? kMinDepth : d;
}

double DraftController::prior_at(int j) const {
    if (j < 0 || j >= RAD_SCHED_MAX_SPEC) return 0.0;
    return prior_n_ >= kPriorMinSeqs ? (double)prior_[j] : kPrior;
}

void DraftController::start(DraftAdapt& s) const {
    /* From finished sequences once there are enough (adapt_retire), else the fixed kPrior. */
    for (int j = 0; j < p_.max_depth; ++j) {
        s.a[j] = (float)prior_at(j);
        s.n[j] = 0;
    }
    s.depth = stop_of(s.a);
    s.held  = 0;
}

void DraftController::adapt_retire(const DraftAdapt& s) {
    if (!adapt_ || s.depth <= 0 || (double)s.n[0] < kHalfLife) return;
    const double w = settle_weight(kPriorHalfLifeSeqs, prior_n_);
    for (int j = 0; j < p_.max_depth; ++j)
        prior_[j] = prior_n_ ? (float)((double)prior_[j] + w * ((double)s.a[j] - (double)prior_[j]))
                             : s.a[j];
    ++prior_n_;
}

double DraftController::yield(const DraftAdapt& s, int d) const {
    if (d > p_.max_depth) d = p_.max_depth;
    double e = 1.0, run = 1.0;
    for (int k = 1; k <= d; ++k) { run *= (double)s.a[k - 1]; e += run; }
    return e;
}

int DraftController::window_of(const DraftAdapt& s) const {
    if (!adapt_) return p_.max_depth;
    if (s.depth <= 0) return 0;
    const int D = step_d_ > 0 ? step_d_ : p_.max_depth;
    return s.depth < D ? s.depth : D;
}

int DraftController::window_for(DraftAdapt& s) const {
    if (!adapt_) return p_.max_depth;
    if (s.depth <= 0) start(s);
    return window_of(s);
}

int DraftController::adapt_observe(DraftAdapt& s, int drafted, int accepted) const {
    if (!adapt_) return p_.max_depth;
    if (s.depth <= 0) start(s);
    if (drafted <= 0) return s.depth;
    const int D = p_.max_depth;
    if (drafted > D) drafted = D;
    if (accepted < 0) accepted = 0;
    if (accepted > drafted) accepted = drafted;

    /* The positions this verify evaluated, by observe()'s rule. Positions past the first
     * rejection were never evaluated and are not updated here. */
    const int last = accepted < drafted ? accepted : drafted - 1;
    for (int j = 0; j <= last; ++j) {
        const double w = std::fmax(alpha_, 1.0 / ((double)s.n[j] + kPriorWeight + 1.0));
        const double x = j < accepted ? 1.0 : 0.0;
        s.a[j] = (float)((double)s.a[j] + w * (x - (double)s.a[j]));
        if (s.n[j] < UINT16_MAX) ++s.n[j];
    }
    /* Positions past the window drift toward its deepest one. Otherwise a sequence held shallow
     * by prose that turns into code would keep its stale deep estimates and never draft deep
     * enough to update them. Assumes acceptance decays smoothly with position; when wrong it costs
     * a move out and back. */
    const double edge = (double)s.a[drafted - 1];
    for (int j = drafted; j < D; ++j)
        s.a[j] = (float)((double)s.a[j] + alpha_ * (edge - (double)s.a[j]));

    /* The stop moves only past the hold: it is this sequence's share of the step's shape. */
    if (s.held < INT32_MAX) ++s.held;
    if (s.held < kHold) return s.depth;
    const int d = stop_of(s.a);
    if (d != s.depth) {
        s.depth = d;
        s.held  = 0;
    }
    return s.depth;
}

/* ------------------------------------------------------------------ the step */
int DraftController::plan_step(DraftAdapt* const* seq, int n_seq, int n_rows) {
    if (!adapt_ || n_seq <= 0) return step_d_;
    if (n_rows < n_seq) n_rows = n_seq;
    const int M = p_.max_depth;

    /* Expected tokens at each head depth: sum_i E_i(min(D, stop_i)), plus one per non-drafting
     * row. Candidates end at the deepest stop, since a deeper D changes nothing. */
    double tok[RAD_SCHED_MAX_SPEC + 1] = {};
    int top = kMinDepth;
    for (int i = 0; i < n_seq; ++i) {
        DraftAdapt& s = *seq[i];
        if (s.depth <= 0) start(s);
        if (s.depth > top) top = s.depth;
        double e = 1.0, run = 1.0;
        for (int d = 1; d <= M; ++d) {
            if (d <= s.depth) { run *= (double)s.a[d - 1]; e += run; }
            tok[d] += e;
        }
    }
    const double plain = (double)(n_rows - n_seq);
    if (top > M) top = M;
    const int c = cost_class(n_rows);
    ++class_steps_[c];

    /* A probe runs its warm-up at its depth, then alternates its depth and the one it left in
     * blocks (kProbeBlock), while the batch stays in its class and some stop still reaches both; otherwise it
     * ends early. Alternated, the two are timed at the same context and row mix, so their ratio
     * holds where their separate means, timed minutes apart, would not. When it ends with enough
     * of both, the ratio is kept both ways (`pair_*`), and D returns to where it was and is
     * chosen below. */
    if (probe_d_ > 0) {
        if (probe_i_ < probe_total_ && c == probe_c_ && probe_d_ <= top && probe_from_ <= top) {
            const int i = probe_i_++;
            step_d_ = (i < probe_warm_ || ((i - probe_warm_) / kProbeBlock) % 2 == 0) ? probe_d_
                                                                                     : probe_from_;
            step_w_ = step_d_ < top ? step_d_ : top;
            return step_d_;
        }
        if (pair_n_[0] >= kCostTrust && pair_n_[1] >= kCostTrust) {
            const double r = median(pair_v_[0], pair_n_[0]) / median(pair_v_[1], pair_n_[1]);
            if (std::isfinite(r) && r > 0.0) {
                pair_ref_[probe_c_][probe_d_] = (int8_t)probe_from_;
                pair_r_[probe_c_][probe_d_] = r;
                pair_ref_[probe_c_][probe_from_] = (int8_t)probe_d_;
                pair_r_[probe_c_][probe_from_] = 1.0 / r;
                RAD_DEBUG("draft window: depth %d costs %.3fx depth %d over %d rows (paired)",
                          probe_d_, r, probe_from_, n_rows);
            }
        }
        step_d_ = probe_from_;
        probe_d_ = probe_i_ = probe_total_ = probe_warm_ = pair_skip_ = 0;
        pair_n_[0] = pair_n_[1] = 0;
    }

    /* The first choice is the best on whatever is known, the prior included. After it, D moves
     * only to a depth paired with it by a probe, priced at D's time times the pair's ratio, or
     * else timed in this class past its warm-up: an estimate never moves D, a probe measures it
     * instead. */
    const int now = step_d_ < top ? step_d_ : top;
    auto paired = [&](int d) { return d != now && pair_ref_[c][d] == now && pair_r_[c][d] > 0.0; };
    auto cost_of = [&](int d) {
        return paired(d) ? step_cost(now, n_rows) * pair_r_[c][d] : step_cost(d, n_rows);
    };
    int best = kMinDepth;
    double best_g = -1.0;
    for (int d = kMinDepth; d <= top; ++d) {
        if (step_d_ > 0 && d != now && !paired(d) && !cost_trusted(d, n_rows)) continue;
        const double g = (tok[d] + plain) / cost_of(d);
        if (g > best_g) { best_g = g; best = d; }
    }

    /* Move only after kHold steps and only for kHyst more yield than the current depth. The
     * first drafting step takes the best outright. */
    if (step_d_ <= 0) {
        step_d_ = best;
        step_held_ = 0;
    } else {
        if (step_held_ < INT32_MAX) ++step_held_;
        const int cur = step_d_ < top ? step_d_ : top;
        const double cur_g = (tok[cur] + plain) / step_cost(cur, n_rows);
        if (best != cur && step_held_ >= kHold && best_g > cur_g * (1.0 + kHyst)) {
            RAD_DEBUG("draft window: head depth %d -> %d over %d drafting of %d rows (%.3f -> "
                      "%.3f tokens per unit of step cost)", step_d_, best, n_seq, n_rows, cur_g,
                      best_g);
            step_d_ = best;
            step_held_ = 0;
        }
    }

    /* No stop reaches past `top`, so a D above it already runs `top` rounds: D follows it down.
     * That changes no window, so it needs neither the hold nor a trusted time. */
    if (step_d_ > top) step_d_ = top;

    /* Once D has held, time a neighbouring depth whose time in this class is untrusted or stale:
     * the oldest of D-1 and D+1 (shallower on a tie), D+1 only where some stop reaches it. D's
     * own key must be trusted first, as the reference the probe is compared against. A probe runs
     * its key's warm-up only where the key has none behind it. */
    const int cur = step_d_ < top ? step_d_ : top;
    if (step_held_ >= kHold && cost_trusted(cur, n_rows)) {
        int pick = 0;
        int64_t pick_age = -1;
        const int cand[2] = { cur - 1, cur + 1 };
        for (int d : cand) {
            if (d < kMinDepth || d > top) continue;
            const int64_t age = cost_trusted(d, n_rows) ? class_steps_[c] - cost_at_[d][c]
                                                        : INT64_MAX;
            if (age >= kProbeEvery && age > pick_age) { pick = d; pick_age = age; }
        }
        if (pick > 0) {
            RAD_DEBUG("draft window: probing head depth %d (from %d) over %d rows: its time is %s",
                      pick, step_d_, n_rows, pick_age == INT64_MAX ? "untrusted" : "stale");
            const int64_t had = cost_n_[pick][c];
            const int warm = had < kCostWarm ? kCostWarm - (int)had : 0;
            probe_from_ = step_d_;
            probe_d_ = pick;
            probe_c_ = c;
            probe_warm_ = warm;
            probe_total_ = warm + 2 * kProbeSteps;
            probe_i_ = 1;                                  /* this step is the first */
            pair_skip_ = warm;
            pair_n_[0] = pair_n_[1] = 0;
            ++probes_;
            step_d_ = pick;
        }
    }
    step_w_ = step_d_ < top ? step_d_ : top;
    return step_d_;
}

}  /* namespace rad */
