/* core/cpu_loop_breaker.h -- Opt-In Zero-VRAM Pure-CPU Streaming Loop-Breaker (Arm C1 + C2).
 *
 * Implements a pure-CPU two-arm loop detector and two-tier intervention policy scoped strictly
 * inside reasoning (`<think>...</think>`) blocks:
 *   - Arm C1 (Multi-Period Token-Ring + 64-bit Fuzzy Lag Bitmask + O(1) Direct-Mapped 6-Gram Ring):
 *       Detects exact verbatim, jittered (10-20% substitution), incrementing-counter, and
 *       phase-drifting insertion/deletion loops across all periods p in [1..128] (and rep6 up to
 *       224 tokens), with c1_min_win = 48 and tau_c1 = 0.70.
 *   - Arm C2 (O(1) Pre-Classified Vocab Cue Table + 3-State FSM + 384-Token Window & EMA):
 *       Detects sustained non-repeating hesitation/backtracking spirals inside `<think>` after
 *       c2_burn_in = 384 tokens with tau_c2 = 4.00.
 *   - Strict `<think>`-Scoping:
 *       Both arms are strictly suppressed outside `<think>...</think>` so repetitive valid code,
 *       JSON, CSV, Markdown tables, tool calls, and non-thinking prose are never touched.
 *   - Two-Tier Intervention Policy:
 *       Tier 1 (C1): Stage 1 gentle anti-cycle logit penalty on cyclic tokens for W_stage1 tokens;
 *                    if C1 persists after Stage 1, escalates to Stage 2 smooth soft `</think>` ramp.
 *       Tier 2 (C2): Default policy applies gentle Stage-1 suppression on top hesitation-restart
 *                    cue tokens for a bounded window + cooldown WITHOUT forcing `</think>` exit;
 *                    Stage-2 soft `</think>` ramp for C2 is strictly opt-in (--loop-breaker-c2-exit).
 *
 * Footprint & Performance:
 *   - GPU VRAM: 0 bytes/seq (zero extra device buffers, zero host-device syncs on healthy steps).
 *   - CPU RAM:  ~3.5 KiB/seq fixed-size state (zero hot-path heap allocations) + one shared
 *               read-only uint8_t[n_vocab] cue table (~242 KiB process-wide, built once at load).
 *   - Compute:  O(1) per committed token (~120 ns/step single-core CPU).
 */
#pragma once

#include "rad_core.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace rad {

class Vocab;

/* Opt-in operating mode (--loop-breaker off|on|c1; default off). */
enum class LoopBreakerMode : uint8_t {
    Off = 0,  /* Default: disabled completely (0% overhead, bit-identical stock). */
    On  = 1,  /* Arm C1 (cyclic) + Arm C2 (hesitation-density spiral). */
    C1  = 2,  /* Arm C1 only. */
};

inline bool loop_breaker_mode_parse(const char* s, LoopBreakerMode* out) {
    if (!s || !out) return false;
    if (std::strcmp(s, "off") == 0) { *out = LoopBreakerMode::Off; return true; }
    if (std::strcmp(s, "on")  == 0) { *out = LoopBreakerMode::On;  return true; }
    if (std::strcmp(s, "c1")  == 0) { *out = LoopBreakerMode::C1;  return true; }
    return false;
}

inline const char* loop_breaker_mode_name(LoopBreakerMode m) {
    switch (m) {
        case LoopBreakerMode::Off: return "off";
        case LoopBreakerMode::On:  return "on";
        case LoopBreakerMode::C1:  return "c1";
    }
    return "off";
}

/* Resolve single- or multi-token `<think>` / `</think>` token sequences (including boundary-glued
 * whitespace/newline BPE variants such as `>\n`, `>\n\n`, `\n</`) into `out_span`. Returns true
 * when at least a close sequence was resolved. */
bool resolve_think_sequences(const std::shared_ptr<const Vocab>& vocab,
                             const std::string& open_tag,
                             const std::string& close_tag,
                             ReasoningSpan* out_span);

/* Pre-classified discourse-pivot / hesitation cue classes (1 byte per vocab entry). */
enum LoopCueClass : uint8_t {
    LOOP_CLS_NONE         = 0,
    LOOP_CLS_STRONG_PIVOT = 1,  /* hmm, wait, reconsider, backtrack, stuck, confused, oops, nope */
    LOOP_CLS_MOD_PIVOT    = 2,  /* actually, alternatively, maybe, perhaps, differently, careful */
    LOOP_CLS_HOLD         = 3,  /* hold */
    LOOP_CLS_ON           = 4,  /* on */
    LOOP_CLS_LET          = 5,  /* let */
    LOOP_CLS_ME_US        = 6,  /* me, 's */
    LOOP_CLS_RESTART_VERB = 7,  /* think, try, check, redo, verify, re-evaluate, re-read, re-verify */
    LOOP_CLS_AGAIN        = 8,  /* again */
    LOOP_CLS_NEG          = 9,  /* doesn't, won't, isn't, not, don't, can't, didn't */
    LOOP_CLS_FAIL_WORD    = 10, /* work, right, sure, match, help, seem, fit */
    LOOP_CLS_DOUBLE_PFX   = 11, /* double */
    LOOP_CLS_CHECK_WORD   = 12, /* check, -check */
    LOOP_CLS_NO           = 13, /* no */
    LOOP_CLS_COMMA        = 14, /* , */
};

/* Shared read-only vocabulary cue table built ONCE at model load (0 B/seq). */
struct LoopBreakerVocab {
    static constexpr uint32_t kNoToken          = UINT32_MAX;
    static constexpr uint32_t kMaxC2NudgeTokens = 64;

    std::vector<uint8_t> cls;             /* [n_vocab] LoopCueClass per token id (~242 KiB @ 248K) */
    std::vector<int32_t> c2_nudge_tokens; /* Top hesitation-restart tokens for gentle C2 Stage-1 nudge */
    uint32_t             think_open_id  = kNoToken;
    uint32_t             think_close_id = kNoToken;

    /* Classify one decoded (or raw BPE/SPM metaspace-prefixed) token piece into LoopCueClass. */
    static LoopCueClass classify_token_piece(std::string_view s);

    /* Build from an in-memory piece table (unit tests). */
    void build_from_pieces(const std::vector<std::string>& id2str,
                           uint32_t open_id  = kNoToken,
                           uint32_t close_id = kNoToken);

    /* Build from an arbitrary piece callback (model-agnostic across any tokenizer). */
    void build_from_fn(int64_t n_vocab,
                       const std::function<std::string(int32_t)>& piece_fn,
                       uint32_t open_id  = kNoToken,
                       uint32_t close_id = kNoToken);

    /* Build once at engine bringup from the loaded Radiance Vocab (skips RAD_TT_CONTROL). */
    static std::shared_ptr<LoopBreakerVocab> build_from_vocab(
        const std::shared_ptr<const Vocab>& vocab,
        uint32_t open_id  = kNoToken,
        uint32_t close_id = kNoToken);
};

/* Configuration for detection thresholds and two-tier intervention parameters. */
struct CpuLoopConfig {
    LoopBreakerMode mode                  = LoopBreakerMode::Off;
    bool            scope_think_only      = true;   /* Strictly `<think>`-only */
    uint32_t        c1_min_win            = 48;     /* Min periodic agreement window (48..64 toks) */
    uint32_t        c2_burn_in            = 384;    /* Min `<think>` tokens before C2 can fire */
    float           tau_c1                = 0.70f;  /* Tier-1 verbatim/near-verbatim cycle threshold */
    float           tau_c1_release        = 0.45f;  /* Hysteresis release threshold for C1 Stage 1 */
    float           tau_c2                = 4.00f;  /* Tier-2 sustained hesitation spiral threshold */
    uint8_t         hes_cooldown          = 4;      /* Refractory cooldown between C2 cue hits */

    /* Tier-1 (C1) intervention policy: Stage 1 anti-cycle nudge -> Stage 2 soft `</think>` ramp. */
    uint32_t        c1_stage1_window      = 32;     /* Tokens in Stage 1 before escalating if persistent */
    uint32_t        c1_stage1_min_steps   = 8;      /* Min Stage-1 tokens before hysteresis release */
    uint32_t        c1_relapse_horizon    = 128;    /* Tokens after Stage-1 release where re-trigger = relapse */
    uint8_t         c1_max_stage1_episodes = 1;     /* Stage-1 episodes before a relapse escalates to Stage 2 */
    float           c1_next_tok_penalty   = -3.0f;  /* Penalty on exact next predicted cyclic token */
    float           c1_cycle_tok_penalty  = -1.5f;  /* Penalty on unique tokens in detected cycle */
    uint32_t        stage2_ramp_tokens    = 64;     /* Linear ramp width for soft `</think>` exit */
    float           stage2_bias_start     = 2.0f;   /* Initial soft `</think>` additive logit boost */
    float           stage2_bias_max       = 15.0f;  /* Ceiling soft `</think>` additive logit boost */

    /* Tier-2 (C2) intervention policy: gentle Stage-1 nudge only unless c2_exit_enabled is true. */
    bool            c2_exit_enabled        = false;  /* --loop-breaker-c2-exit (default false) */
    uint32_t        c2_nudge_window        = 48;     /* Bounded Stage-1 hesitation-nudge window (toks) */
    uint32_t        c2_retrigger_cooldown  = 96;     /* Cooldown before another C2 Stage-1 nudge */
    uint32_t        c2_exit_sustain_tokens = 512;    /* Consecutive toks >= tau_c2 for opt-in C2 Stage 2 */
    float           c2_nudge_penalty       = -1.5f;  /* Gentle penalty on top hesitation-restart cues */

    void sanitize();
};

enum LoopTriggerTier : uint8_t {
    LOOP_TIER_NONE        = 0,
    LOOP_TIER1_CYCLIC     = 1, /* Arm C1: verbatim / jittered / counter / phase-drifting cycle */
    LOOP_TIER2_HES_SPIRAL = 2, /* Arm C2: sustained non-repeating hesitation spiral */
};

struct CpuLoopStepOut {
    float           c1_exact_lag   = 0.0f;
    float           c1_fuzzy_lag   = 0.0f;
    float           c1_rep6        = 0.0f;
    float           c1_score       = 0.0f;
    float           c2_score       = 0.0f;
    uint16_t        c1_best_period = 0;
    LoopTriggerTier tier           = LOOP_TIER_NONE;
};

/* Per-sequence zero-VRAM streaming detector state (~3.54 KiB, zero heap allocations). */
struct CpuLoopDetector {
    static constexpr uint32_t kRingSize  = 256;
    static constexpr uint32_t kRingMask  = kRingSize - 1;
    static constexpr uint32_t kMaxLag    = 128;
    static constexpr uint32_t kNgTableSz = 256; /* Direct-mapped O(1) 6-gram tag table */
    static constexpr uint32_t kNgMask    = kNgTableSz - 1;
    static constexpr uint32_t kHesWin    = 384;

    struct NgSlot {
        uint16_t tag;
        uint16_t last_t;
    };

    /* --- Arm C1 state: 1024 + 1024 + 128 + 1024 + 16 = 3,216 B --- */
    std::array<uint32_t, kRingSize>  tok_ring{};
    std::array<uint64_t, kMaxLag>    match_bits{}; /* match_bits[p-1] for lag p in 1..128 */
    std::array<uint8_t,  kMaxLag>    match_cnt{};  /* exact O(1) incremental popcount per lag */
    std::array<NgSlot,   kNgTableSz> ng6_table{};
    uint64_t rep6_bits_lo = 0;
    uint64_t rep6_bits_hi = 0;

    /* --- Arm C2 state: 384 + 24 = 408 B --- */
    std::array<uint8_t, kHesWin> hes_ring{}; /* stores 0, 1 (0.5), or 2 (1.0) -> exact integer sum */
    uint32_t think_toks    = 0;
    uint16_t hes_pos       = 0;
    uint16_t hes_sum384_x2 = 0; /* exact 2x weighted sum over last 384 tokens */
    float    hes_ema       = 0.0f;
    uint8_t  prev2_cls     = LOOP_CLS_NONE;
    uint8_t  prev1_cls     = LOOP_CLS_NONE;
    uint8_t  cooldown_rem  = 0;
    uint8_t  rep6_cnt      = 0;
    uint8_t  last_c1_min_w = 0;
    bool     in_think      = true;

    void reset(bool start_in_think = true);

    static inline uint32_t mix32(uint32_t h) {
        h ^= (h >> 16);
        h *= 0x7FEB352Du;
        h ^= (h >> 15);
        h *= 0x846CA68Bu;
        h ^= (h >> 16);
        return h;
    }

    static inline uint32_t popcount64(uint64_t x) {
        return static_cast<uint32_t>(__builtin_popcountll(x));
    }

    static inline uint32_t trailing_ones64(uint64_t x) {
        const uint64_t inv = ~x;
        return (inv == 0) ? 64u : static_cast<uint32_t>(__builtin_ctzll(inv));
    }

    /* Standalone step using single-token vocab.think_open_id / vocab.think_close_id. */
    CpuLoopStepOut step(uint32_t tid, const LoopBreakerVocab& vocab, const CpuLoopConfig& cfg);

    /* Engine step where `<think>` scoping is tracked externally via Radiance's ReasoningCount
     * (handles single- and multi-token BPE `<think>` / `</think>` sequences cleanly). */
    CpuLoopStepOut step_scoped(uint32_t tid, bool in_think_now,
                               const LoopBreakerVocab& vocab, const CpuLoopConfig& cfg);

    /* Retrieve token pushed `lag_from_end` tokens ago (1 = most recent, p = next cyclic token). */
    inline uint32_t recent_token(uint32_t lag_from_end) const {
        if (lag_from_end == 0 || lag_from_end > think_toks || lag_from_end > kRingSize)
            return UINT32_MAX;
        return tok_ring[(think_toks - lag_from_end) & kRingMask];
    }

private:
    CpuLoopStepOut step_inner(uint32_t tid, const LoopBreakerVocab& vocab,
                              const CpuLoopConfig& cfg);
};

static_assert(sizeof(CpuLoopDetector) <= 3700,
              "CpuLoopDetector per-sequence CPU footprint must stay ~3.5 KiB");

/* Sparse per-token additive logit bias emitted by the loop-breaker controller. */
struct LoopBreakerBias {
    int32_t tok  = -1;
    float   bias = 0.0f;
};

/* Edge-triggered activation events from one committed token (used to update Prometheus counters). */
struct LoopBreakerStepEvents {
    CpuLoopStepOut det_out{};
    bool           c1_stage1_entered = false;
    bool           c1_stage2_entered = false;
    bool           c2_nudge_entered  = false;
    bool           c2_stage2_entered = false;
};

/* Per-sequence Two-Tier Intervention Controller wrapping CpuLoopDetector (zero heap allocs). */
struct LoopBreakerSeqState {
    static constexpr uint32_t kMaxBiasesPerRow   = 64;
    static constexpr uint32_t kMaxCyclePenTokens = 32;

    CpuLoopDetector det{};

    /* Tier-1 (C1) state: 0 = idle, 1 = Stage-1 anti-cycle penalty, 2 = Stage-2 soft `</think>` ramp. */
    uint8_t  c1_stage          = 0;
    uint8_t  c1_relapse_count  = 0;
    uint16_t c1_active_period  = 0;
    uint32_t c1_stage1_elapsed = 0;
    uint32_t c1_stage2_steps   = 0;
    uint32_t c1_last_release_t = 0;

    /* Tier-2 (C2) state: 0 = idle/cooldown, 1 = Stage-1 gentle nudge, 2 = opt-in Stage-2 ramp. */
    uint8_t  c2_stage         = 0;
    uint8_t  c2_had_stage1    = 0;
    uint32_t c2_nudge_rem     = 0;
    uint32_t c2_cooldown_rem  = 0;
    uint32_t c2_sustain_steps = 0;
    uint32_t c2_stage2_steps  = 0;

    float    last_c1_score    = 0.0f;
    float    last_c2_score    = 0.0f;

    void reset(bool start_in_think = true);

    /* Called when a sequence exits `</think>`: immediately clears all intervention stages so
     * no `<think>` loop intervention ever leaks into the answer phase. */
    void on_leave_think();

    bool active() const { return c1_stage != 0 || c2_stage != 0; }

    /* Advance detector and two-tier FSM on one strictly COMMITTED generated token.
     * Zero heap allocations. */
    LoopBreakerStepEvents commit_token(uint32_t tid, bool in_think_now,
                                       const LoopBreakerVocab& vocab,
                                       const CpuLoopConfig& cfg);

    /* Emit sparse additive logit biases for one logits row into caller-provided `out_buf`
     * (zero heap allocations, deduplicated, never penalizes `</think>` close tokens).
     * Returns the number of entries written (0 when outside `<think>` or inactive). */
    uint32_t plan_row_biases(bool in_think_now, const ReasoningSpan& rspan,
                             uint8_t close_matched, uint32_t spec_depth,
                             const LoopBreakerVocab& vocab, const CpuLoopConfig& cfg,
                             LoopBreakerBias* out_buf, uint32_t out_cap) const;
};

} /* namespace rad */
