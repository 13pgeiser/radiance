/* ttc.h -- Native C++ KV-shared parallel Test-Time Compute (TTC) helpers.
 *
 * Strictly opt-in (Off / N=1 by default). Zero Python proxy, zero exec(), 100% pure inference:
 *   - Per-request JSON body `"ttc": {...}` + HTTP headers `X-TTC-*` (JSON > headers > server defaults)
 *   - Automatic bypass to N=1 when tools/functions are present, non-chat, or internal judge recursion
 *   - Live scheduler-aware Elastic N admission respecting `max-ttc-seqs` & KV free-page safety floor
 *   - Nested-brace-safe `\boxed{...}` extraction, strict majority consensus (`>= N/2 + 1`) with
 *     immediate early cancellation of running sibling branches, and 1-shot internal Verification /
 *     Listwise Judge fallback on ties or general prompts.
 */
#pragma once
#include "../rad_core.h"
#include "http.h"
#include "oai.h"

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace rad::server {

/* Live scheduler & KV snapshot fed into Elastic N admission. */
struct TtcElasticInput {
    int     requested_n      = 1;
    bool    elastic          = true;
    int64_t max_ttc_seqs     = 0;     /* slot ceiling for TTC (0 = no slot cap) */
    int64_t active_seqs      = 0;     /* running + queued sequences BEFORE admitting this request */
    int64_t kv_tokens_used   = 0;
    int64_t kv_tokens_cached = 0;     /* evictable idle prefix-cache tokens */
    int64_t kv_tokens_total  = 0;     /* 0 = unknown/unlimited */
    double  kv_safety_floor  = 0.15;  /* drop to N=1 below 15% free KV */
    double  kv_caution_floor = 0.30;  /* cap at N<=2 below 30% free KV */
};

/* Resolved execution plan for a single request. */
struct TtcResolved {
    int         effective_n   = 1;
    TtcMode     mode          = TtcMode::Off; /* Math or General when active */
    bool        elastic       = true;
    bool        early_cancel  = true;
    bool        route_coupled = false; /* inspect CAST prefill route on Branch 0 before spawning siblings */
    int32_t     route_id      = -2;    /* -2=none, -1=abstain/OOD, >=0=primary CAST route index */
    std::string route_name;
    bool        active() const { return (effective_n > 1 || route_coupled) && mode != TtcMode::Off; }
    std::string bypass_reason;
};

struct TtcBranchSnapshot {
    int         index        = 0;
    bool        closed       = false;
    bool        finished_stop = false; /* Finish::Stop or Finish::StopString (preferred over Length) */
    std::string content;               /* final assistant content (reasoning already split or stripped) */
    std::string extracted;             /* cached normalized math answer */
};

struct TtcConsensusResult {
    bool        has_majority   = false;
    int         winner_index   = -1;
    std::string winning_answer;
    int         majority_count = 0;
    int         distinct_count = 0;
};

struct TtcJudgeCandidate {
    int         branch_index = 0;
    std::string answer_label; /* short normalized answer for math, empty for general */
    std::string text;         /* candidate response text (trimmed for judge context) */
};

const char* ttc_mode_name(TtcMode m);
bool        ttc_parse_mode(std::string_view s, TtcMode* out);
bool        ttc_parse_bool(std::string_view s, bool* out);

/* Parse optional `X-TTC-N`, `X-TTC-Mode`, `X-TTC-Elastic`, `X-TTC-Early-Cancel` headers into
 * fields of `*out` that were NOT already populated by the JSON body (JSON always wins). */
int ttc_apply_headers(const HttpRequest& req, TtcRequestOptions* out, ApiError* err);

/* Parse optional JSON `"ttc"` object from a chat request body into `*out`. */
int ttc_parse_json(const json& body, TtcRequestOptions* out, ApiError* err);

/* Compute live elastic N in [1, clamp(requested_n, 1, 16)]. */
int ttc_compute_elastic_n(const TtcElasticInput& in);

/* Deterministic prompt classifier for `mode == Auto` (returns true for math/proof/calculation). */
bool ttc_classify_prompt_is_math(std::string_view user_prompt);

/* Helpers for router-coupled `ttc_route_n` dispatch. */
bool        ttc_has_route_expansion(const std::vector<int>& route_n);
int         ttc_route_target_n(const std::vector<int>& route_n, int32_t route_id);
std::string ttc_route_label(const std::vector<std::string>& route_names, int32_t route_id);

/* Resolve full TTC execution plan for a chat request (route-coupled via `ttc_route_n`, explicit
 * per-request `ttc.n`, or static `ttc-max-n`; independent of thinking level / reasoning_effort). */
TtcResolved ttc_resolve(const TtcConfig& server_cfg, int64_t max_ttc_seqs,
                        const TtcRequestOptions& req_opt,
                        bool tools_present, bool multi_prompt_or_n, bool is_chat_oai,
                        std::string_view user_prompt, const SchedMetrics& sm,
                        int64_t server_in_flight);

/* Strip `<think>...</think>` reasoning blocks before extracting a final math answer. */
std::string ttc_strip_think(std::string_view text);

/* Nested-brace-safe last `\boxed{...}` / `\fbox{...}` / `FINAL ANSWER:` extractor. */
std::string ttc_extract_math_answer(std::string_view text);

/* Normalize an extracted math answer for consensus voting. */
std::string ttc_normalize_math_answer(std::string_view raw);

/* Evaluate strict majority (`>= total_n / 2 + 1`) across completed branches. */
TtcConsensusResult ttc_check_math_majority(const std::vector<TtcBranchSnapshot>& branches,
                                           int total_n);

/* Build concise internal judge prompt (Math Verification Judge or General Listwise Critic). */
std::string ttc_build_judge_prompt(TtcMode mode, std::string_view user_prompt,
                                   const std::vector<TtcJudgeCandidate>& candidates);

/* Parse 0-based winner index `[0, n_candidates)` from judge output, or -1 if malformed. */
int ttc_parse_judge_winner(std::string_view judge_text, int n_candidates);

}  /* namespace rad::server */
