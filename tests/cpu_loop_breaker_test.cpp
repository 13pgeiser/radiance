/* cpu_loop_breaker_test.cpp -- unit, parity, scoping, two-tier escalation, speculative/preemption,
 * zero-allocation, and single-core latency tests for the Zero-VRAM Pure-CPU Loop-Breaker (C1+C2)
 * (`core/cpu_loop_breaker.{h,cpp}`). */

#include "rad_test.h"
#include "cpu_loop_breaker.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <new>
#include <string>
#include <vector>

namespace {

static std::atomic<int>    g_track_alloc{ 0 };
static std::atomic<size_t> g_alloc_count{ 0 };

struct NoAllocScope {
    NoAllocScope() {
        g_alloc_count.store(0, std::memory_order_relaxed);
        g_track_alloc.fetch_add(1, std::memory_order_acq_rel);
    }
    ~NoAllocScope() {
        g_track_alloc.fetch_sub(1, std::memory_order_acq_rel);
    }
    size_t count() const { return g_alloc_count.load(std::memory_order_acquire); }
};

} /* anonymous namespace */

/* Complete ASan-safe global operator new/delete replacement set (matching tests/sched_test.cpp). */
#if defined(__GNUC__) && !defined(__clang__)
#  pragma GCC diagnostic ignored "-Wmismatched-new-delete"
#endif

void* operator new(std::size_t n) {
    if (g_track_alloc.load(std::memory_order_acquire) > 0)
        g_alloc_count.fetch_add(1, std::memory_order_relaxed);
    void* p = std::malloc(n ? n : 1);
    if (!p) throw std::bad_alloc();
    return p;
}
void* operator new[](std::size_t n) { return operator new(n); }
void* operator new(std::size_t n, const std::nothrow_t&) noexcept {
    if (g_track_alloc.load(std::memory_order_acquire) > 0)
        g_alloc_count.fetch_add(1, std::memory_order_relaxed);
    return std::malloc(n ? n : 1);
}
void* operator new[](std::size_t n, const std::nothrow_t& t) noexcept { return operator new(n, t); }
void operator delete(void* p, const std::nothrow_t&) noexcept { std::free(p); }
void operator delete[](void* p, const std::nothrow_t&) noexcept { std::free(p); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }

namespace rad {
namespace {

/* Synthetic tokenizer vocabulary covering C2 discourse cues plus BPE/SPM boundary cases. */
static LoopBreakerVocab make_test_vocab() {
    LoopBreakerVocab v;
    std::vector<std::string> pieces(1024, "x");
    pieces[10] = " Wait";
    pieces[11] = " Hmm";
    pieces[12] = " Actually";
    pieces[13] = " Hold";
    pieces[14] = " on";
    pieces[15] = " Let";
    pieces[16] = " me";
    pieces[17] = " reconsider";
    pieces[18] = " waiting";       /* inflected -> MUST NOT trigger */
    pieces[19] = "holding";        /* no word boundary -> MUST NOT trigger */
    pieces[20] = " doesn't";
    pieces[21] = " work";
    pieces[22] = " contradiction"; /* valid math proof term -> MUST NOT trigger */
    pieces[23] = " Alternatively";
    pieces[24] = " double";
    pieces[25] = "-check";
    pieces[26] = " No";
    pieces[27] = ",";
    pieces[28] = " try";
    pieces[29] = " again";
    pieces[30] = "'s";
    pieces[31] = " verify";
    pieces[32] = "\xC4\xA0" "wait";     /* raw BPE 'Ġwait' */
    pieces[33] = "\xE2\x96\x81" "hmm";  /* raw SPM '▁hmm' */
    pieces[34] = "Wait,";               /* punctuated strong pivot */
    pieces[998] = "<think>";
    pieces[999] = "</think>";
    v.build_from_pieces(pieces, 998, 999);
    return v;
}

static ReasoningSpan make_single_think_span(int32_t open_tok = 998, int32_t close_tok = 999,
                                            bool starts_open = true) {
    ReasoningSpan s{};
    s.open        = open_tok;
    s.close       = close_tok;
    s.starts_open = starts_open;
    s.set_open_seq(&open_tok, 1);
    s.set_close_seq(&close_tok, 1);
    return s;
}

static ReasoningSpan make_multi_bpe_think_span(bool starts_open = true) {
    ReasoningSpan s{};
    const int32_t oseq[3] = { 900, 901, 902 }; /* "<", "think", ">" */
    const int32_t cseq[3] = { 910, 901, 902 }; /* "</", "think", ">" */
    s.starts_open = starts_open;
    s.set_open_seq(oseq, 3);
    s.set_close_seq(cseq, 3);
    return s;
}

static CpuLoopConfig make_on_cfg(bool c2_exit = false) {
    CpuLoopConfig cfg{};
    cfg.mode            = LoopBreakerMode::On;
    cfg.c2_exit_enabled = c2_exit;
    cfg.sanitize();
    return cfg;
}

} /* namespace */

/* ------------------------------------------------------------------ 1. Vocab Cue Table */

TEST(vocab_cue_classification_and_boundary_rules) {
    const LoopBreakerVocab v = make_test_vocab();
    CHECK_EQ(v.cls[10], (uint8_t)LOOP_CLS_STRONG_PIVOT);
    CHECK_EQ(v.cls[11], (uint8_t)LOOP_CLS_STRONG_PIVOT);
    CHECK_EQ(v.cls[12], (uint8_t)LOOP_CLS_MOD_PIVOT);
    CHECK_EQ(v.cls[13], (uint8_t)LOOP_CLS_HOLD);
    CHECK_EQ(v.cls[14], (uint8_t)LOOP_CLS_ON);
    CHECK_EQ(v.cls[15], (uint8_t)LOOP_CLS_LET);
    CHECK_EQ(v.cls[16], (uint8_t)LOOP_CLS_ME_US);
    CHECK_EQ(v.cls[17], (uint8_t)LOOP_CLS_STRONG_PIVOT);
    CHECK_EQ(v.cls[18], (uint8_t)LOOP_CLS_NONE);  /* waiting */
    CHECK_EQ(v.cls[19], (uint8_t)LOOP_CLS_NONE);  /* holding */
    CHECK_EQ(v.cls[20], (uint8_t)LOOP_CLS_NEG);
    CHECK_EQ(v.cls[21], (uint8_t)LOOP_CLS_FAIL_WORD);
    CHECK_EQ(v.cls[22], (uint8_t)LOOP_CLS_NONE);  /* contradiction */
    CHECK_EQ(v.cls[23], (uint8_t)LOOP_CLS_MOD_PIVOT);
    CHECK_EQ(v.cls[24], (uint8_t)LOOP_CLS_DOUBLE_PFX);
    CHECK_EQ(v.cls[25], (uint8_t)LOOP_CLS_CHECK_WORD);
    CHECK_EQ(v.cls[26], (uint8_t)LOOP_CLS_NO);
    CHECK_EQ(v.cls[27], (uint8_t)LOOP_CLS_COMMA);
    CHECK_EQ(v.cls[28], (uint8_t)LOOP_CLS_RESTART_VERB);
    CHECK_EQ(v.cls[29], (uint8_t)LOOP_CLS_AGAIN);
    CHECK_EQ(v.cls[30], (uint8_t)LOOP_CLS_ME_US);
    CHECK_EQ(v.cls[32], (uint8_t)LOOP_CLS_STRONG_PIVOT); /* Ġwait */
    CHECK_EQ(v.cls[33], (uint8_t)LOOP_CLS_STRONG_PIVOT); /* ▁hmm */
    CHECK_EQ(v.cls[34], (uint8_t)LOOP_CLS_STRONG_PIVOT); /* Wait, */

    /* Non-ASCII non-metaspace bytes must safely return NONE, and raw metaspace "'s" matches
     * decoded " 's" (CLS_NONE) rather than bare "'s" (CLS_ME_US). */
    CHECK_EQ((int)LoopBreakerVocab::classify_token_piece("\xE4\xB8\xAD\xE6\x96\x87"),
             (int)LOOP_CLS_NONE);
    CHECK_EQ((int)LoopBreakerVocab::classify_token_piece(""), (int)LOOP_CLS_NONE);
    CHECK_EQ((int)LoopBreakerVocab::classify_token_piece(" 's"), (int)LOOP_CLS_NONE);
    CHECK_EQ((int)LoopBreakerVocab::classify_token_piece("\xC4\xA0's"), (int)LOOP_CLS_NONE);
    CHECK_EQ((int)LoopBreakerVocab::classify_token_piece("\xE2\x96\x81's"), (int)LOOP_CLS_NONE);

    /* C2 nudge list must be populated, bounded, and prioritize strong pivots cleanly. */
    CHECK(!v.c2_nudge_tokens.empty());
    CHECK(v.c2_nudge_tokens.size() <= LoopBreakerVocab::kMaxC2NudgeTokens);
    bool has_wait = false, has_hmm = false, has_actually = false;
    for (int32_t id : v.c2_nudge_tokens) {
        if (id == 10) has_wait = true;
        if (id == 11) has_hmm = true;
        if (id == 12) has_actually = true;
    }
    CHECK(has_wait && has_hmm && has_actually);
}

/* ------------------------------------------------------------------ 2. Arm C1 Parity & Robustness */

TEST(arm_c1_detects_prime_periods_and_recovers_exact_period) {
    const LoopBreakerVocab v = make_test_vocab();
    const CpuLoopConfig cfg = make_on_cfg();
    CpuLoopDetector det;

    const uint32_t prime_periods[] = { 1, 7, 13, 17, 19, 27, 64, 120 };
    for (uint32_t p : prime_periods) {
        det.reset(true);
        bool triggered = false;
        uint16_t det_p = 0;
        const uint32_t n_steps = p + 96u;
        for (uint32_t i = 0; i < n_steps; ++i) {
            const uint32_t tok = 100u + (i % p);
            const CpuLoopStepOut r = det.step(tok, v, cfg);
            if (r.tier == LOOP_TIER1_CYCLIC) triggered = true;
            if (r.c1_fuzzy_lag >= 0.99f && det_p == 0) det_p = r.c1_best_period;
        }
        CHECK(triggered);
        CHECK_EQ((uint32_t)det_p, p);
    }
}

TEST(arm_c1_detects_jittered_counter_and_indel_loops) {
    const LoopBreakerVocab v = make_test_vocab();
    const CpuLoopConfig cfg = make_on_cfg();
    CpuLoopDetector det;

    /* 15% jittered near-verbatim cycle (p = 27) -> caught via fuzzy lag bitmask. */
    det.reset(true);
    bool triggered_jitter = false;
    for (uint32_t rep = 0; rep < 6; ++rep) {
        for (uint32_t k = 0; k < 27; ++k) {
            uint32_t tok = 200u + k;
            if (rep > 0 && (k == 5 || k == 13 || k == 21 || k == 25))
                tok = 700u + rep * 31u + k;
            if (det.step(tok, v, cfg).tier == LOOP_TIER1_CYCLIC) triggered_jitter = true;
        }
    }
    CHECK(triggered_jitter);

    /* Incrementing counter loop ("Step 1 ... Step 2 ...") -> 1 changing token per 16-tok period. */
    det.reset(true);
    bool triggered_counter = false;
    for (uint32_t rep = 0; rep < 8; ++rep) {
        for (uint32_t k = 0; k < 16; ++k) {
            uint32_t tok = (k == 1) ? (800u + rep) : (300u + k);
            if (det.step(tok, v, cfg).tier == LOOP_TIER1_CYCLIC) triggered_counter = true;
        }
    }
    CHECK(triggered_counter);

    /* Phase-drifting insertion/deletion loop (+1..2 extra tokens per 40-tok copy) -> caught by rep6. */
    det.reset(true);
    bool triggered_indel = false;
    float peak_rep6 = 0.0f;
    for (uint32_t rep = 0; rep < 6; ++rep) {
        for (uint32_t k = 0; k < 40; ++k) {
            const CpuLoopStepOut r = det.step(400u + k, v, cfg);
            if (r.c1_rep6 > peak_rep6) peak_rep6 = r.c1_rep6;
            if (r.tier == LOOP_TIER1_CYCLIC) triggered_indel = true;
        }
        /* Insert 1 drifting token on odd cycles, 2 on even cycles */
        const uint32_t n_ins = (rep & 1u) ? 1u : 2u;
        for (uint32_t j = 0; j < n_ins; ++j) {
            const CpuLoopStepOut r = det.step(850u + rep * 7u + j, v, cfg);
            if (r.c1_rep6 > peak_rep6) peak_rep6 = r.c1_rep6;
            if (r.tier == LOOP_TIER1_CYCLIC) triggered_indel = true;
        }
    }
    CHECK(triggered_indel);
    CHECK(peak_rep6 >= cfg.tau_c1);
}

/* ------------------------------------------------------------------ 3. Arm C2 Spiral & Burn-In */

TEST(arm_c2_detects_hesitation_spiral_and_respects_burn_in) {
    const LoopBreakerVocab v = make_test_vocab();
    const CpuLoopConfig cfg = make_on_cfg();
    CpuLoopDetector det;

    /* Non-repeating hesitation spiral inside `<think>` (> 384 toks) -> must trigger Tier 2. */
    det.reset(true);
    bool triggered_c2 = false;
    bool fired_before_burn_in = false;
    float max_c1 = 0.0f;
    for (uint32_t i = 0; i < 600; ++i) {
        uint32_t tok = 300u + (i * 131u) % 600u;
        if (i % 35 == 0) tok = 11;       /* " Hmm" */
        else if (i % 35 == 12) tok = 10; /* " Wait" */
        else if (i % 35 == 24) tok = 13; /* " Hold" */
        else if (i % 35 == 25) tok = 14; /* " on" */
        const CpuLoopStepOut r = det.step(tok, v, cfg);
        if (r.c1_score > max_c1) max_c1 = r.c1_score;
        if (i + 1u < cfg.c2_burn_in && r.c2_score > 0.0f) fired_before_burn_in = true;
        if (r.tier == LOOP_TIER2_HES_SPIRAL) triggered_c2 = true;
    }
    CHECK(!fired_before_burn_in);
    CHECK(triggered_c2);
    CHECK(max_c1 < cfg.tau_c1);

    /* Multi-token FSM patterns: "Let me verify", "doesn't work", "double-check", "No, wait". */
    det.reset(true);
    bool triggered_fsm = false;
    for (uint32_t i = 0; i < 650; ++i) {
        uint32_t tok = 300u + (i * 137u) % 600u;
        const uint32_t m = i % 40u;
        if (m == 0) tok = 15;       /* Let */
        else if (m == 1) tok = 16;  /* me */
        else if (m == 2) tok = 31;  /* verify */
        else if (m == 12) tok = 20; /* doesn't */
        else if (m == 13) tok = 21; /* work */
        else if (m == 24) tok = 24; /* double */
        else if (m == 25) tok = 25; /* -check */
        else if (m == 32) tok = 26; /* No */
        else if (m == 33) tok = 27; /* , */
        else if (m == 34) tok = 12; /* Actually */
        if (det.step(tok, v, cfg).tier == LOOP_TIER2_HES_SPIRAL) triggered_fsm = true;
    }
    CHECK(triggered_fsm);

    /* Healthy `<think>` (500 toks, 3 occasional "Wait"s) -> MUST NOT trigger. */
    det.reset(true);
    for (uint32_t i = 0; i < 500; ++i) {
        uint32_t tok = 300u + (i * 149u) % 600u;
        if (i == 40 || i == 210 || i == 420) tok = 10;
        const CpuLoopStepOut r = det.step(tok, v, cfg);
        CHECK_EQ((int)r.tier, (int)LOOP_TIER_NONE);
    }
}

/* ------------------------------------------------------------------ 4. Strict <think> Scoping */

TEST(strict_think_scoping_zero_fp_on_code_json_csv_tables_outside_think) {
    const LoopBreakerVocab v = make_test_vocab();
    const CpuLoopConfig cfg = make_on_cfg(/*c2_exit=*/true);
    const ReasoningSpan span = make_single_think_span();

    /* 4 repetitive output archetypes after `</think>`: code getters, JSON array, CSV rows, MD table. */
    const std::vector<std::vector<uint32_t>> output_archetypes = {
        /* Repetitive C++ getters (p=11) */
        { 500, 501, 502, 503, 504, 505, 506, 507, 508, 509, 510 },
        /* Repetitive JSON objects (p=9) */
        { 520, 521, 522, 523, 524, 525, 526, 527, 528 },
        /* Repetitive CSV rows (p=7) */
        { 540, 541, 542, 543, 544, 545, 546 },
        /* Repetitive Markdown table rows (p=13) */
        { 560, 561, 562, 563, 564, 565, 566, 567, 568, 569, 570, 571, 572 },
    };

    for (const auto& pat : output_archetypes) {
        /* Case A: Sequence closed `</think>` before emitting repetitive structured output. */
        LoopBreakerSeqState ctrl;
        ctrl.reset(true);
        ctrl.on_leave_think();
        for (uint32_t i = 0; i < 300; ++i) {
            const uint32_t tok = pat[i % pat.size()];
            const LoopBreakerStepEvents ev = ctrl.commit_token(tok, /*in_think_now=*/false, v, cfg);
            CHECK_EQ(ev.det_out.c1_score, 0.0f);
            CHECK_EQ(ev.det_out.c2_score, 0.0f);
            CHECK(!ev.c1_stage1_entered && !ev.c1_stage2_entered && !ev.c2_nudge_entered);
            CHECK(!ctrl.active());
            LoopBreakerBias biases[16];
            CHECK_EQ(ctrl.plan_row_biases(/*in_think_now=*/false, span, 0, 0, v, cfg, biases, 16), 0u);
        }

        /* Case B: Active C1 loop inside `<think>` followed by `</think>` -> immediate clean reset,
         * ZERO leakage into subsequent repetitive code/JSON/CSV/table answer. */
        ctrl.reset(true);
        for (uint32_t i = 0; i < 120; ++i) {
            ctrl.commit_token(100u + (i % 13u), /*in_think_now=*/true, v, cfg);
        }
        CHECK(ctrl.active());
        ctrl.on_leave_think();
        CHECK(!ctrl.active());
        for (uint32_t i = 0; i < 200; ++i) {
            const uint32_t tok = pat[i % pat.size()];
            const LoopBreakerStepEvents ev = ctrl.commit_token(tok, /*in_think_now=*/false, v, cfg);
            CHECK_EQ(ev.det_out.c1_score, 0.0f);
            CHECK(!ctrl.active());
        }
    }
}

/* ------------------------------------------------------------------ 5. Two-Tier Escalation Policy */

TEST(c1_two_tier_stage1_to_stage2_escalation_and_hysteresis_release) {
    const LoopBreakerVocab v = make_test_vocab();
    const CpuLoopConfig cfg = make_on_cfg();
    const ReasoningSpan single_span = make_single_think_span();
    const ReasoningSpan multi_span  = make_multi_bpe_think_span();

    /* Part A: Persistent p=13 cycle -> enters Stage 1 (negative anti-cycle biases, NO `</think>`
     * boost), then after W_stage1 escalates to Stage 2 (smooth `</think>` soft ramp). */
    LoopBreakerSeqState ctrl;
    ctrl.reset(true);
    int s1_enters = 0, s2_enters = 0;
    bool checked_s1_biases = false;
    float s2_boost_start = -1.0f, s2_boost_mid = -1.0f, s2_boost_end = -1.0f;

    for (uint32_t i = 0; i < 260; ++i) {
        const uint32_t tok = 100u + (i % 13u);
        const LoopBreakerStepEvents ev = ctrl.commit_token(tok, true, v, cfg);
        if (ev.c1_stage1_entered) ++s1_enters;
        if (ev.c1_stage2_entered) ++s2_enters;

        LoopBreakerBias buf[LoopBreakerSeqState::kMaxBiasesPerRow];
        const uint32_t nb = ctrl.plan_row_biases(true, single_span, 0, 0, v, cfg, buf,
                                                 LoopBreakerSeqState::kMaxBiasesPerRow);
        if (ctrl.c1_stage == 1 && !checked_s1_biases) {
            CHECK(nb > 0);
            /* Next predicted cyclic token is 100 + ((i + 1) % 13). */
            const int32_t next_pred = 100 + (int32_t)((i + 1u) % 13u);
            bool saw_next_pen = false;
            const float want_pen = (ctrl.c1_active_period > 0) ? cfg.c1_next_tok_penalty
                                                               : cfg.c1_cycle_tok_penalty;
            for (uint32_t k = 0; k < nb; ++k) {
                CHECK(buf[k].bias < 0.0f);       /* Stage 1 is anti-cycle penalty only */
                CHECK(buf[k].tok != 999);        /* NEVER penalize `</think>` */
                if (buf[k].tok == next_pred && buf[k].bias <= want_pen + 1e-5f)
                    saw_next_pen = true;
            }
            CHECK(saw_next_pen);
            if (ctrl.c1_active_period == 13) checked_s1_biases = true;
        }
        if (ctrl.c1_stage == 2) {
            float close_b = -1.0f;
            for (uint32_t k = 0; k < nb; ++k) {
                if (buf[k].tok == 999) close_b = buf[k].bias;
            }
            CHECK(close_b >= cfg.stage2_bias_start - 1e-5f);
            CHECK(close_b <= cfg.stage2_bias_max + 1e-5f);
            if (ctrl.c1_stage2_steps == 0)  s2_boost_start = close_b;
            if (ctrl.c1_stage2_steps == 32) s2_boost_mid   = close_b;
            if (ctrl.c1_stage2_steps >= 64) s2_boost_end   = close_b;
        }
    }
    CHECK_EQ(s1_enters, 1);
    CHECK_EQ(s2_enters, 1);
    CHECK(checked_s1_biases);
    CHECK_NEAR(s2_boost_start, cfg.stage2_bias_start, 1e-4f);
    CHECK(s2_boost_mid > s2_boost_start && s2_boost_mid < s2_boost_end);
    CHECK_NEAR(s2_boost_end, cfg.stage2_bias_max, 1e-4f);

    /* Multi-token BPE `</think>` (`910, 901, 902`) advances close_matched cleanly in Stage 2. */
    for (uint8_t cm = 0; cm < 3; ++cm) {
        LoopBreakerBias buf[16];
        const uint32_t nb = ctrl.plan_row_biases(true, multi_span, cm, 0, v, cfg, buf, 16);
        CHECK(nb >= 1);
        CHECK_EQ(buf[0].tok, multi_span.effective_close_tok((int)cm));
        CHECK(buf[0].bias > 0.0f);
    }

    /* Part B: Cycle breaks during Stage 1 -> hysteresis releases cleanly, NEVER escalates to Stage 2. */
    ctrl.reset(true);
    bool entered_s1 = false;
    bool entered_s2 = false;
    for (uint32_t i = 0; i < 200; ++i) {
        const uint32_t tok = !entered_s1 ? (100u + (i % 13u)) : (300u + (i * 173u) % 600u);
        const LoopBreakerStepEvents ev = ctrl.commit_token(tok, true, v, cfg);
        if (ev.c1_stage1_entered) entered_s1 = true;
        if (ev.c1_stage2_entered) entered_s2 = true;
    }
    CHECK(entered_s1);
    CHECK(!entered_s2);
    CHECK_EQ((int)ctrl.c1_stage, 0);

    /* Part C: Relapsing C1 loop (breaks during Stage 1, releases, then resumes cycling within
     * c1_relapse_horizon) -> MUST escalate directly to Stage 2 instead of oscillating forever. */
    ctrl.reset(true);
    int rel_s1 = 0, rel_s2 = 0;
    bool released_once = false;
    uint32_t break_rem = 0;
    for (uint32_t i = 0; i < 320; ++i) {
        uint32_t tok;
        if (break_rem > 0) {
            tok = 300u + (i * 197u) % 600u; /* break out temporarily */
            --break_rem;
        } else {
            tok = 100u + (i % 13u);
        }
        const uint8_t prev_st = ctrl.c1_stage;
        const LoopBreakerStepEvents ev = ctrl.commit_token(tok, true, v, cfg);
        if (ev.c1_stage1_entered) {
            ++rel_s1;
            break_rem = 45; /* enough to clear rep6/fuzzy below tau_c1_release after min_steps */
        }
        if (prev_st == 1 && ctrl.c1_stage == 0) released_once = true;
        if (ev.c1_stage2_entered) ++rel_s2;
    }
    CHECK_EQ(rel_s1, 1);
    CHECK(released_once);
    CHECK_EQ(rel_s2, 1);
    CHECK_EQ((int)ctrl.c1_stage, 2);
}

TEST(c1_rep6_driven_loop_uses_recent_token_penalties_without_noise_period) {
    const LoopBreakerVocab v = make_test_vocab();
    const CpuLoopConfig cfg = make_on_cfg();
    const ReasoningSpan span = make_single_think_span();

    /* Period p = 15 with shared filler token every 5th slot:
     *   - For t in [52..61], lag p=15 is not yet eligible (t + 1 < 15 + 48 = 63), while lag p=5
     *     IS eligible and produces a nonzero noise best_period=5 with c1_fuzzy_lag ~ 0.19 < 0.45.
     *   - Meanwhile c1_rep6 clears >= 0.70 cleanly at t ~ 55..61 and triggers Stage 1.
     * Verifies c1_active_period stays 0 (noise period p=5 NOT latched) and plan_row_biases uses
     * the rep6 recent-token penalty path cleanly without ever penalizing `</think>`. */
    LoopBreakerSeqState ctrl;
    ctrl.reset(true);
    bool saw_rep6_stage1 = false;
    bool saw_noise_best_p = false;
    for (uint32_t i = 0; i < 62u; ++i) {
        const uint32_t k = i % 15u;
        const uint32_t tok = (k % 5u == 0u) ? 55u : (400u + k);
        const LoopBreakerStepEvents ev = ctrl.commit_token(tok, true, v, cfg);
        if (ctrl.c1_stage == 1 && ev.det_out.c1_fuzzy_lag < cfg.tau_c1_release &&
            ev.det_out.c1_rep6 >= cfg.tau_c1) {
            if (ev.det_out.c1_best_period > 0) saw_noise_best_p = true;
            CHECK_EQ((int)ctrl.c1_active_period, 0);
            LoopBreakerBias buf[LoopBreakerSeqState::kMaxBiasesPerRow];
            const uint32_t nb = ctrl.plan_row_biases(true, span, 0, 0, v, cfg, buf,
                                                     LoopBreakerSeqState::kMaxBiasesPerRow);
            CHECK(nb >= 10u);
            for (uint32_t bi = 0; bi < nb; ++bi) {
                CHECK(buf[bi].tok != 999);
                CHECK_NEAR(buf[bi].bias, cfg.c1_cycle_tok_penalty, 1e-5f);
            }
            saw_rep6_stage1 = true;
        }
    }
    CHECK(saw_rep6_stage1);
    CHECK(saw_noise_best_p);
}

TEST(fast_path_bit_exact_parity_with_naive_popcount_oracle) {
    const LoopBreakerVocab v = make_test_vocab();

    /* Independent naive popcount64 reference verifying exact bit-for-bit parity. */
    struct NaiveC1 {
        std::array<uint32_t, 256> tok_ring{};
        std::array<uint64_t, 128> match_bits{};
        uint32_t t = 0;
        void step(uint32_t tid, uint32_t c1_min_win, float* out_ex, float* out_fz, uint16_t* out_p) {
            tok_ring[t & 255u] = tid;
            const uint32_t max_lag = (t < 128u) ? t : 128u;
            float be = 0.0f, bf = 0.0f;
            uint16_t bp = 0;
            for (uint32_t p = 1; p <= max_lag; ++p) {
                const uint64_t eq = (tid == tok_ring[(t - p) & 255u]) ? 1ull : 0ull;
                const uint64_t mb = (match_bits[p - 1] << 1) | eq;
                match_bits[p - 1] = mb;
                const uint32_t m_p = (p < c1_min_win) ? c1_min_win : (p > 64u ? 64u : p);
                if (t + 1u >= p + m_p) {
                    const uint64_t mask_p = (m_p == 64u) ? ~0ull : ((1ull << m_p) - 1ull);
                    const uint64_t inv = ~mb;
                    const uint32_t er = (inv == 0) ? 64u : (uint32_t)__builtin_ctzll(inv);
                    const float ex = (er >= m_p) ? 1.0f : ((float)er / (float)m_p);
                    if (ex > be) be = ex;
                    const float fz = (float)__builtin_popcountll(mb & mask_p) / (float)m_p;
                    if (fz > bf) { bf = fz; bp = (uint16_t)p; }
                }
            }
            ++t;
            *out_ex = be; *out_fz = bf; *out_p = bp;
        }
    };

    CpuLoopConfig cfg = make_on_cfg();
    CpuLoopDetector det;
    det.reset(true);
    NaiveC1 ref{};

    /* Cross t=191 fast-path boundary, sporadic repeats across all lags 1..128, prime periods,
     * and a mid-stream c1_min_win switch (48 -> 32 -> 48). */
    uint32_t rng = 0x12345678u;
    for (uint32_t i = 0; i < 3000; ++i) {
        if (i == 1500) cfg.c1_min_win = 32;
        if (i == 2100) cfg.c1_min_win = 48;
        uint32_t tok;
        if (i >= 500 && i < 800) {
            tok = 100u + (i % 53u);
        } else if (i >= 1100 && i < 1400) {
            tok = 200u + (i % 97u);
        } else {
            rng = rng * 1664525u + 1013904223u;
            tok = 50u + ((rng >> 16) % 32u);
        }
        const CpuLoopStepOut got = det.step(tok, v, cfg);
        float re = 0.0f, rf = 0.0f;
        uint16_t rp = 0;
        ref.step(tok, cfg.c1_min_win, &re, &rf, &rp);
        CHECK_EQ(got.c1_exact_lag, re);
        CHECK_EQ(got.c1_fuzzy_lag, rf);
        CHECK_EQ(got.c1_best_period, rp);
    }
}

TEST(c2_default_gentle_nudge_only_vs_opt_in_c2_exit_and_c1_only_mode) {
    const LoopBreakerVocab v = make_test_vocab();
    const ReasoningSpan span = make_single_think_span();

    auto run_spiral = [&](const CpuLoopConfig& cfg, int* out_nudge, int* out_s2,
                          bool* saw_close_boost, bool* saw_neg_cue) {
        LoopBreakerSeqState ctrl;
        ctrl.reset(true);
        *out_nudge = 0;
        *out_s2 = 0;
        *saw_close_boost = false;
        *saw_neg_cue = false;
        for (uint32_t i = 0; i < 1200; ++i) {
            uint32_t tok = 300u + (i * 131u) % 600u;
            if (i % 30 == 0) tok = 11;       /* " Hmm" */
            else if (i % 30 == 10) tok = 10; /* " Wait" */
            else if (i % 30 == 20) tok = 13; /* " Hold" */
            else if (i % 30 == 21) tok = 14; /* " on" */
            const LoopBreakerStepEvents ev = ctrl.commit_token(tok, true, v, cfg);
            if (ev.c2_nudge_entered)  ++(*out_nudge);
            if (ev.c2_stage2_entered) {
                CHECK(ctrl.c2_sustain_steps >= cfg.c2_exit_sustain_tokens);
                ++(*out_s2);
            }

            LoopBreakerBias buf[LoopBreakerSeqState::kMaxBiasesPerRow];
            const uint32_t nb = ctrl.plan_row_biases(true, span, 0, 0, v, cfg, buf,
                                                     LoopBreakerSeqState::kMaxBiasesPerRow);
            for (uint32_t k = 0; k < nb; ++k) {
                if (buf[k].tok == 999 && buf[k].bias > 0.0f) *saw_close_boost = true;
                if (buf[k].tok == 10  && buf[k].bias < 0.0f) *saw_neg_cue = true;
            }
        }
    };

    /* 1. Default `--loop-breaker on` (c2_exit = false): gentle Stage-1 nudge ONLY, NEVER `</think>`. */
    {
        const CpuLoopConfig cfg = make_on_cfg(/*c2_exit=*/false);
        int nudges = 0, s2 = 0;
        bool close_boost = false, neg_cue = false;
        run_spiral(cfg, &nudges, &s2, &close_boost, &neg_cue);
        CHECK(nudges >= 1);
        CHECK_EQ(s2, 0);
        CHECK(!close_boost);
        CHECK(neg_cue);
    }

    /* 2. Opt-in `--loop-breaker on --loop-breaker-c2-exit` (c2_exit = true, sustain = 512):
     *    escalates to soft `</think>` only after >= 512 consecutive tokens above tau_C2. */
    {
        const CpuLoopConfig cfg = make_on_cfg(/*c2_exit=*/true);
        CHECK_EQ(cfg.c2_exit_sustain_tokens, 512u);
        int nudges = 0, s2 = 0;
        bool close_boost = false, neg_cue = false;
        run_spiral(cfg, &nudges, &s2, &close_boost, &neg_cue);
        CHECK(nudges >= 1);
        CHECK_EQ(s2, 1);
        CHECK(close_boost);
        CHECK(neg_cue);
    }

    /* 3. `--loop-breaker c1` (C1 only): C2 completely dormant on hesitation spiral. */
    {
        CpuLoopConfig cfg = make_on_cfg(/*c2_exit=*/true);
        cfg.mode = LoopBreakerMode::C1;
        int nudges = 0, s2 = 0;
        bool close_boost = false, neg_cue = false;
        run_spiral(cfg, &nudges, &s2, &close_boost, &neg_cue);
        CHECK_EQ(nudges, 0);
        CHECK_EQ(s2, 0);
        CHECK(!close_boost);
        CHECK(!neg_cue);
    }
}

/* ------------------------------------------------------------------ 6. Speculative & Preemption Safety */

TEST(speculative_commit_only_invariance_and_preemption_reprefill_safety) {
    const LoopBreakerVocab v = make_test_vocab();
    const CpuLoopConfig cfg = make_on_cfg();
    const ReasoningSpan span = make_single_think_span();

    /* Ground-truth sequence of 150 committed tokens inside `<think>`. */
    std::vector<uint32_t> committed;
    committed.reserve(150);
    for (uint32_t i = 0; i < 150; ++i) {
        committed.push_back(i < 60 ? (300u + (i * 139u) % 600u) : (100u + (i % 17u)));
    }

    /* Reference run: 1 committed token per step, no speculation, no preemption. */
    LoopBreakerSeqState ref_ctrl;
    ref_ctrl.reset(true);
    for (uint32_t tok : committed) {
        ref_ctrl.commit_token(tok, true, v, cfg);
    }

    /* Simulated Engine commit-only run with:
     *   - Initial prompt prefill (is_prefill=true -> prompt tokens NEVER fed into ring)
     *   - Speculative batches with rejected drafts (ONLY accepted+bonus committed to r_output)
     *   - Mid-generation preemption + re-prefill (is_prefill=true with output_seen == r_output.size()
     *     -> ZERO double-fed tokens and ZERO biases during re-prefill) */
    LoopBreakerSeqState sim_ctrl;
    ReasoningCount sim_think;
    sim_think.start(span, /*allow_multitoken=*/true);
    sim_ctrl.reset(sim_think.inside());
    size_t output_seen = 0;
    std::vector<int32_t> r_output;

    auto sync_step = [&](bool is_prefill, const std::vector<int32_t>& drafts) -> uint32_t {
        for (; output_seen < r_output.size(); ++output_seen) {
            const int32_t tok = r_output[output_seen];
            const bool prev_in = sim_think.inside();
            sim_think.push(span, tok);
            const bool now_in = sim_think.inside();
            if (prev_in && !now_in) {
                sim_ctrl.on_leave_think();
                continue;
            }
            if (!prev_in || !now_in || tok < 0) continue;
            sim_ctrl.commit_token((uint32_t)tok, true, v, cfg);
        }
        if (is_prefill || !sim_think.inside() || !sim_ctrl.active()) return 0u;
        uint32_t total_biases = 0;
        ReasoningCount row_rc = sim_think;
        for (size_t j = 0; j <= drafts.size(); ++j) {
            if (j > 0) row_rc.push(span, drafts[j - 1]);
            if (!row_rc.inside()) continue;
            LoopBreakerBias buf[LoopBreakerSeqState::kMaxBiasesPerRow];
            total_biases += sim_ctrl.plan_row_biases(
                true, span, row_rc.close_matched, (uint32_t)j, v, cfg, buf,
                LoopBreakerSeqState::kMaxBiasesPerRow);
        }
        return total_biases;
    };

    /* Initial prefill step: prompt is NOT fed, zero biases. */
    CHECK_EQ(sync_step(/*is_prefill=*/true, {}), 0u);

    size_t pos = 0;
    while (pos < committed.size()) {
        /* Simulate preemption re-prefill at pos == 95: must NOT double-feed or emit biases. */
        if (pos == 95) {
            const uint32_t before_toks = sim_ctrl.det.think_toks;
            CHECK_EQ(sync_step(/*is_prefill=*/true, {}), 0u);
            CHECK_EQ(sim_ctrl.det.think_toks, before_toks);
        }
        /* Speculative decode step: propose 3 drafts (some rejected, last draft tests `</think>`). */
        const std::vector<int32_t> fake_drafts = { 777, 999, 888 };
        (void)sync_step(/*is_prefill=*/false, fake_drafts);
        /* Commit 1..3 real tokens (rejected drafts 777/999/888 are NEVER appended to r_output). */
        const size_t n_commit = std::min<size_t>(1u + (pos % 3u), committed.size() - pos);
        for (size_t k = 0; k < n_commit; ++k) {
            r_output.push_back((int32_t)committed[pos++]);
        }
    }
    (void)sync_step(/*is_prefill=*/false, {});

    /* Bit-identical state between 1-tok-per-step reference and spec+preemption run. */
    CHECK_EQ(sim_ctrl.det.think_toks, ref_ctrl.det.think_toks);
    CHECK_EQ(sim_ctrl.c1_stage, ref_ctrl.c1_stage);
    CHECK_EQ(sim_ctrl.c1_active_period, ref_ctrl.c1_active_period);
    CHECK_EQ(sim_ctrl.last_c1_score, ref_ctrl.last_c1_score);
    CHECK_EQ(sim_ctrl.last_c2_score, ref_ctrl.last_c2_score);
    CHECK_EQ(sim_ctrl.det.hes_sum384_x2, ref_ctrl.det.hes_sum384_x2);

    /* Speculative row where a draft token closed `</think>` MUST emit 0 biases. */
    CHECK(sim_ctrl.active());
    ReasoningCount after_spec_close = sim_think;
    after_spec_close.push(span, 999); /* draft closed `</think>` */
    CHECK(!after_spec_close.inside());
    LoopBreakerBias buf[16];
    CHECK_EQ(sim_ctrl.plan_row_biases(after_spec_close.inside(), span,
                                      after_spec_close.close_matched, 1, v, cfg, buf, 16), 0u);
}

/* ------------------------------------------------------------------ 7. Default-OFF & Zero Hot-Path Allocs */

TEST(default_off_noop_and_zero_hot_path_heap_allocations) {
    const LoopBreakerVocab v = make_test_vocab();
    const ReasoningSpan span = make_single_think_span();

    /* Default CpuLoopConfig is OFF -> complete no-op. */
    CpuLoopConfig off_cfg{};
    CHECK_EQ((int)off_cfg.mode, (int)LoopBreakerMode::Off);
    CHECK(!off_cfg.c2_exit_enabled);

    LoopBreakerSeqState ctrl;
    ctrl.reset(true);
    LoopBreakerBias buf[LoopBreakerSeqState::kMaxBiasesPerRow];
    for (uint32_t i = 0; i < 120; ++i) {
        const LoopBreakerStepEvents ev = ctrl.commit_token(100u + (i % 7u), true, v, off_cfg);
        CHECK_EQ(ev.det_out.c1_score, 0.0f);
        CHECK_EQ(ev.det_out.c2_score, 0.0f);
        CHECK(!ctrl.active());
        CHECK_EQ(ctrl.plan_row_biases(true, span, 0, 0, v, off_cfg, buf,
                                      LoopBreakerSeqState::kMaxBiasesPerRow), 0u);
    }

    /* Hot-path zero heap allocations proof for active C1 + C2 + Stage 1 + Stage 2. */
    const CpuLoopConfig on_cfg = make_on_cfg(/*c2_exit=*/true);
    ctrl.reset(true);
    NoAllocScope no_alloc;
    for (uint32_t i = 0; i < 200; ++i) {
        (void)ctrl.commit_token(100u + (i % 13u), true, v, on_cfg);
        (void)ctrl.plan_row_biases(true, span, 0, 0, v, on_cfg, buf,
                                   LoopBreakerSeqState::kMaxBiasesPerRow);
    }
    ctrl.on_leave_think();
    ctrl.reset(true);
    for (uint32_t i = 0; i < 600; ++i) {
        const uint32_t tok = (i % 25 == 0) ? 10u : (300u + (i * 131u) % 600u);
        (void)ctrl.commit_token(tok, true, v, on_cfg);
        (void)ctrl.plan_row_biases(true, span, 0, 0, v, on_cfg, buf,
                                   LoopBreakerSeqState::kMaxBiasesPerRow);
    }
    CHECK_EQ(no_alloc.count(), (size_t)0);
}

/* ------------------------------------------------------------------ 8. Single-Core Latency Microbench */

TEST(single_core_step_latency_under_500ns) {
    LoopBreakerVocab v;
    v.cls.assign(248077, LOOP_CLS_NONE);
    v.cls[10] = LOOP_CLS_STRONG_PIVOT;
    v.cls[12] = LOOP_CLS_MOD_PIVOT;
    v.think_open_id  = 248068;
    v.think_close_id = 248069;

    constexpr size_t kN = 50000;
    std::vector<uint32_t> toks(kN);
    for (size_t i = 0; i < kN; ++i) {
        /* Realistic mixed stream: 25% common function/punctuation tokens (matching across lags) +
         * 75% content tokens so fast-path hit & miss branches are both exercised realistically. */
        toks[i] = ((i & 3u) == 0u) ? static_cast<uint32_t>(10u + ((i * 17u) % 64u))
                                   : static_cast<uint32_t>((i * 2654435761u) % 248000u);
    }

    const CpuLoopConfig cfg = make_on_cfg();
    CpuLoopDetector det;
    volatile float sink = 0.0f;

    /* Warmup */
    det.reset(true);
    for (uint32_t t : toks) sink += det.step(t, v, cfg).c1_score;

    constexpr int kIters = 4;
    const auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < kIters; ++it) {
        det.reset(true);
        for (uint32_t t : toks) {
            const CpuLoopStepOut r = det.step(t, v, cfg);
            sink += r.c1_score + r.c2_score;
        }
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double elapsed_ns = std::chrono::duration<double, std::nano>(t1 - t0).count();
    const double ns_per_step = elapsed_ns / static_cast<double>(kN * kIters);
    (void)sink;

    RAD_INFO("cpu_loop_breaker bench: %zu steps -> %.1f ns/step (%.2f M tok/s, sizeof=%zu B)",
             kN * kIters, ns_per_step, 1000.0 / ns_per_step, sizeof(CpuLoopDetector));

#if !defined(__SANITIZE_ADDRESS__) && !defined(__SANITIZE_UNDEFINED__) && !defined(RAD_ASAN_BUILD)
    CHECK(ns_per_step < 500.0);
#endif
}

} /* namespace rad */

RAD_TEST_MAIN()
