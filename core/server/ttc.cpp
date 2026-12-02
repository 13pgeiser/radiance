/* ttc.cpp -- Native C++ KV-shared parallel Test-Time Compute (TTC) implementation. */
#include "ttc.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <map>
#include <sstream>

namespace rad::server {

namespace {

std::string_view trim_sv(std::string_view sv) {
    const size_t a = sv.find_first_not_of(" \t\r\n");
    if (a == std::string_view::npos) return {};
    const size_t b = sv.find_last_not_of(" \t\r\n");
    return sv.substr(a, b - a + 1);
}

std::string to_lower(std::string_view sv) {
    std::string s(sv);
    for (char& c : s) c = (char) std::tolower((unsigned char) c);
    return s;
}

bool contains_ci(std::string_view hay, std::string_view needle) {
    if (needle.empty() || hay.size() < needle.size()) return false;
    for (size_t i = 0; i + needle.size() <= hay.size(); ++i) {
        bool ok = true;
        for (size_t j = 0; j < needle.size(); ++j) {
            if (std::tolower((unsigned char) hay[i + j]) !=
                std::tolower((unsigned char) needle[j])) {
                ok = false;
                break;
            }
        }
        if (ok) return true;
    }
    return false;
}

/* Extract the balanced `{...}` content starting at `open_brace` (which must be `{`).
 * Returns true and sets `*out` to the interior substring when a matching `}` is found. */
bool extract_balanced_braces(std::string_view s, size_t open_brace, std::string* out) {
    if (open_brace >= s.size() || s[open_brace] != '{') return false;
    int depth = 0;
    for (size_t i = open_brace; i < s.size(); ++i) {
        const char c = s[i];
        if (c == '\\' && i + 1 < s.size() && (s[i + 1] == '{' || s[i + 1] == '}')) {
            ++i; /* escaped literal brace */
            continue;
        }
        if (c == '{') {
            ++depth;
        } else if (c == '}') {
            --depth;
            if (depth == 0) {
                *out = std::string(s.substr(open_brace + 1, i - open_brace - 1));
                return true;
            }
        }
    }
    return false;
}

}  /* namespace */

const char* ttc_mode_name(TtcMode m) {
    switch (m) {
        case TtcMode::Auto:    return "auto";
        case TtcMode::Math:    return "math";
        case TtcMode::General: return "general";
        default:               return "off";
    }
}

bool ttc_parse_mode(std::string_view s, TtcMode* out) {
    const std::string lo = to_lower(trim_sv(s));
    if (lo == "off" || lo == "none" || lo == "false" || lo == "0") { *out = TtcMode::Off;     return true; }
    if (lo == "auto")                                              { *out = TtcMode::Auto;    return true; }
    if (lo == "math")                                              { *out = TtcMode::Math;    return true; }
    if (lo == "general" || lo == "code")                           { *out = TtcMode::General; return true; }
    return false;
}

bool ttc_parse_bool(std::string_view s, bool* out) {
    const std::string lo = to_lower(trim_sv(s));
    if (lo == "true" || lo == "on" || lo == "1" || lo == "yes")  { *out = true;  return true; }
    if (lo == "false" || lo == "off" || lo == "0" || lo == "no") { *out = false; return true; }
    return false;
}

int ttc_parse_json(const json& body, TtcRequestOptions* out, ApiError* err) {
    const auto it = body.find("ttc");
    if (it == body.end() || it->is_null()) return RAD_OK;
    if (it->is_boolean()) {
        if (!it->get<bool>()) {
            out->mode = TtcMode::Off;
            out->n = 1;
        } else {
            out->mode = TtcMode::Auto;
        }
        return RAD_OK;
    }
    if (!it->is_object()) {
        *err = err_bad("ttc", "ttc must be an object or boolean");
        return RAD_E_INVAL;
    }
    if (const auto f = it->find("n"); f != it->end() && !f->is_null()) {
        if (!f->is_number_integer()) {
            *err = err_bad("ttc.n", "ttc.n must be an integer in [1, 16]");
            return RAD_E_INVAL;
        }
        const int64_t nv = f->get<int64_t>();
        if (nv < 1 || nv > 16) {
            *err = err_bad("ttc.n", "ttc.n must be in [1, 16]");
            return RAD_E_INVAL;
        }
        out->n = (int) nv;
    }
    if (const auto f = it->find("mode"); f != it->end() && !f->is_null()) {
        if (!f->is_string()) {
            *err = err_bad("ttc.mode", "ttc.mode must be off, auto, math or general");
            return RAD_E_INVAL;
        }
        TtcMode m = TtcMode::Off;
        if (!ttc_parse_mode(f->get<std::string>(), &m)) {
            *err = err_bad("ttc.mode", "ttc.mode must be off, auto, math or general");
            return RAD_E_INVAL;
        }
        out->mode = m;
    }
    if (const auto f = it->find("elastic"); f != it->end() && !f->is_null()) {
        if (!f->is_boolean()) {
            *err = err_bad("ttc.elastic", "ttc.elastic must be boolean");
            return RAD_E_INVAL;
        }
        out->elastic = f->get<bool>();
    }
    if (const auto f = it->find("early_cancel"); f != it->end() && !f->is_null()) {
        if (!f->is_boolean()) {
            *err = err_bad("ttc.early_cancel", "ttc.early_cancel must be boolean");
            return RAD_E_INVAL;
        }
        out->early_cancel = f->get<bool>();
    }
    return RAD_OK;
}

int ttc_apply_headers(const HttpRequest& req, TtcRequestOptions* out, ApiError* err) {
    if (!out->n.has_value()) {
        const auto it = req.headers.find("X-TTC-N");
        if (it != req.headers.end()) {
            const std::string raw(trim_sv(it->second));
            char* end = nullptr;
            const long long v = std::strtoll(raw.c_str(), &end, 10);
            if (raw.empty() || !end || *end != '\0' || v < 1 || v > 16) {
                *err = err_bad("ttc.n", "X-TTC-N must be an integer in [1, 16]");
                return RAD_E_INVAL;
            }
            out->n = (int) v;
        }
    }
    if (!out->mode.has_value()) {
        const auto it = req.headers.find("X-TTC-Mode");
        if (it != req.headers.end()) {
            TtcMode m = TtcMode::Off;
            if (!ttc_parse_mode(it->second, &m)) {
                *err = err_bad("ttc.mode", "X-TTC-Mode must be off, auto, math or general");
                return RAD_E_INVAL;
            }
            out->mode = m;
        }
    }
    if (!out->elastic.has_value()) {
        const auto it = req.headers.find("X-TTC-Elastic");
        if (it != req.headers.end()) {
            bool b = true;
            if (!ttc_parse_bool(it->second, &b)) {
                *err = err_bad("ttc.elastic", "X-TTC-Elastic must be true or false");
                return RAD_E_INVAL;
            }
            out->elastic = b;
        }
    }
    if (!out->early_cancel.has_value()) {
        const auto it = req.headers.find("X-TTC-Early-Cancel");
        if (it != req.headers.end()) {
            bool b = true;
            if (!ttc_parse_bool(it->second, &b)) {
                *err = err_bad("ttc.early_cancel", "X-TTC-Early-Cancel must be true or false");
                return RAD_E_INVAL;
            }
            out->early_cancel = b;
        }
    }
    return RAD_OK;
}

int ttc_compute_elastic_n(const TtcElasticInput& in) {
    int req_n = std::clamp(in.requested_n, 1, 16);
    if (req_n <= 1) return 1;

    const int64_t active = std::max<int64_t>(0, in.active_seqs);
    if (in.max_ttc_seqs > 0) {
        const int64_t room = std::max<int64_t>(1, in.max_ttc_seqs - active);
        req_n = std::min<int>(req_n, (int) room);
        if (req_n <= 1) return 1;
    }
    if (!in.elastic) return req_n;

    /* 1. KV free-page safety floor: evictable prefix cache counts as available headroom. */
    if (in.kv_tokens_total > 0) {
        const int64_t held_live = std::max<int64_t>(0, in.kv_tokens_used - in.kv_tokens_cached);
        const int64_t avail = std::max<int64_t>(0, in.kv_tokens_total - held_live);
        const double free_ratio = (double) avail / (double) in.kv_tokens_total;
        if (free_ratio < in.kv_safety_floor) return 1;
        if (free_ratio < in.kv_caution_floor) req_n = std::min(req_n, 2);
    }

    /* 2. Concurrency elasticity over max_ttc_seqs:
     *    - occupancy <= 0.25 (e.g. c=1..2 on max_ttc_seqs=16): full requested N
     *    - 0.25 < occupancy <= 0.55 (e.g. c=4): step smoothly to <= 2
     *    - occupancy > 0.55 (e.g. c=6..8): drop gracefully to N=1 */
    if (in.max_ttc_seqs > 0) {
        const double occ = (double) active / (double) in.max_ttc_seqs;
        if (occ > 0.55) return 1;
        if (occ > 0.25) req_n = std::min(req_n, 2);
    }
    return std::max(1, req_n);
}

bool ttc_classify_prompt_is_math(std::string_view user_prompt) {
    if (user_prompt.empty()) return false;
    /* Strong LaTeX / math formatting signals -> immediate math classification. */
    if (user_prompt.find("\\boxed") != std::string_view::npos ||
        user_prompt.find("\\frac") != std::string_view::npos ||
        user_prompt.find("\\sum") != std::string_view::npos ||
        user_prompt.find("\\sqrt") != std::string_view::npos ||
        user_prompt.find("\\binom") != std::string_view::npos ||
        user_prompt.find("\\int") != std::string_view::npos ||
        user_prompt.find("\\equiv") != std::string_view::npos ||
        user_prompt.find("\\pmod") != std::string_view::npos)
        return true;

    int score = 0;
    if (user_prompt.find('$') != std::string_view::npos) score += 2;
    static const char* const kMathPhrases[] = {
        "find the value", "find the number", "find the remainder", "find the sum",
        "find the product", "find the maximum", "find the minimum", "find all ",
        "how many", "what is the probability", "what is the remainder",
        "divided by 1000", "modulo", "polynomial", "quadratic", "triangle",
        "integer", "integers", "positive real", "prime", "divisor", "equation",
        "inequality", "sequence", "permutation", "combination", "geometry",
        "prove that", "evaluate", "compute ", "solve for ", "aime", "final answer"
    };
    for (const char* kw : kMathPhrases) {
        if (contains_ci(user_prompt, kw)) {
            ++score;
            if (score >= 2) return true;
        }
    }
    /* Avoid classifying pure code/refactoring prompts as math unless strong math score. */
    return false;
}

bool ttc_has_route_expansion(const std::vector<int>& route_n) {
    for (int n : route_n)
        if (n > 1) return true;
    return false;
}

int ttc_route_target_n(const std::vector<int>& route_n, int32_t route_id) {
    if (route_id < 0 || (size_t) route_id >= route_n.size()) return 1;
    return std::clamp(route_n[(size_t) route_id], 1, 16);
}

std::string ttc_route_label(const std::vector<std::string>& route_names, int32_t route_id) {
    if (route_id == -1) return "abstain";
    if (route_id < 0) return "none";
    if ((size_t) route_id < route_names.size() && !route_names[(size_t) route_id].empty())
        return route_names[(size_t) route_id];
    return "route_" + std::to_string(route_id);
}

TtcResolved ttc_resolve(const TtcConfig& server_cfg, int64_t max_ttc_seqs,
                        const TtcRequestOptions& req_opt,
                        bool tools_present, bool multi_prompt_or_n, bool is_chat_oai,
                        std::string_view user_prompt, const SchedMetrics& sm,
                        int64_t server_in_flight) {
    TtcResolved out;
    if (req_opt.internal) { out.bypass_reason = "internal"; return out; }
    if (!is_chat_oai)     { out.bypass_reason = "non_chat"; return out; }
    if (tools_present)    { out.bypass_reason = "tools";    return out; }
    if (multi_prompt_or_n){ out.bypass_reason = "multi_n";  return out; }

    const bool has_route_n = ttc_has_route_expansion(server_cfg.route_n);

    /* Resolve mode: explicit request > server default; if request sets n > 1 or route_n is active
     * with server mode Off, default cleanly to Auto. */
    TtcMode mode = req_opt.mode.has_value() ? *req_opt.mode : server_cfg.mode;
    if (!req_opt.mode.has_value() && mode == TtcMode::Off &&
        ((req_opt.n.has_value() && *req_opt.n > 1) || (!req_opt.n.has_value() && has_route_n))) {
        mode = TtcMode::Auto;
    }
    if (mode == TtcMode::Off) { out.bypass_reason = "off"; return out; }

    out.elastic      = req_opt.elastic.has_value() ? *req_opt.elastic : server_cfg.elastic;
    out.early_cancel = req_opt.early_cancel.has_value() ? *req_opt.early_cancel : server_cfg.early_cancel;

    /* Route-coupled zero-waste TTC: when no explicit per-request N is given and `ttc_route_n`
     * defines per-route branch counts, run Branch 0 prefill first and spawn siblings ONLY if the
     * latched CAST route requests N > 1. */
    if (!req_opt.n.has_value() && has_route_n) {
        out.route_coupled = true;
        out.effective_n   = 1;
        out.mode = (mode == TtcMode::Auto)
                       ? (ttc_classify_prompt_is_math(user_prompt) ? TtcMode::Math : TtcMode::General)
                       : mode;
        return out;
    }

    /* Static / explicit N path: explicit request > server ttc-max-n. */
    const int want_n = req_opt.n.has_value() ? *req_opt.n : server_cfg.max_n;
    if (want_n <= 1) { out.bypass_reason = "n<=1"; return out; }

    TtcElasticInput ein;
    ein.requested_n      = want_n;
    ein.elastic          = out.elastic;
    ein.max_ttc_seqs     = max_ttc_seqs;
    ein.active_seqs      = std::max<int64_t>(sm.running + sm.waiting,
                                             std::max<int64_t>(0, server_in_flight));
    ein.kv_tokens_used   = sm.kv_tokens_used;
    ein.kv_tokens_cached = sm.kv_tokens_cached;
    ein.kv_tokens_total  = sm.kv_tokens_total;

    const int eff_n = ttc_compute_elastic_n(ein);
    if (eff_n <= 1) {
        out.effective_n = 1;
        out.mode = TtcMode::Off;
        out.bypass_reason = "elastic_clamped";
        return out;
    }

    out.effective_n = eff_n;
    if (mode == TtcMode::Auto) {
        out.mode = ttc_classify_prompt_is_math(user_prompt) ? TtcMode::Math : TtcMode::General;
    } else {
        out.mode = mode;
    }
    return out;
}

std::string ttc_strip_think(std::string_view text) {
    std::string out;
    out.reserve(text.size());
    size_t pos = 0;
    while (pos < text.size()) {
        const size_t open = text.find("<think>", pos);
        if (open == std::string_view::npos) {
            /* Handle implicit open think block where only `</think>` appears. */
            if (pos == 0) {
                const size_t close = text.find("</think>");
                if (close != std::string_view::npos) {
                    out.append(text.substr(close + 8));
                    return out;
                }
            }
            out.append(text.substr(pos));
            break;
        }
        out.append(text.substr(pos, open - pos));
        const size_t close = text.find("</think>", open + 7);
        if (close == std::string_view::npos) break; /* unclosed think block -> discard tail */
        pos = close + 8;
    }
    return out;
}

std::string ttc_extract_math_answer(std::string_view text) {
    const std::string clean = ttc_strip_think(text);
    const std::string_view sv(clean);

    /* 1. Last nested-brace-balanced `\boxed{...}` or `\fbox{...}`. */
    std::string last_boxed;
    for (const char* cmd : { "\\boxed", "\\fbox" }) {
        const size_t clen = std::char_traits<char>::length(cmd);
        size_t pos = 0;
        while ((pos = sv.find(cmd, pos)) != std::string_view::npos) {
            size_t b = pos + clen;
            while (b < sv.size() && (sv[b] == ' ' || sv[b] == '\t')) ++b;
            std::string inner;
            if (extract_balanced_braces(sv, b, &inner)) last_boxed = std::move(inner);
            pos += clen;
        }
        if (!last_boxed.empty()) return last_boxed;
    }

    /* 2. Fallback: last `FINAL ANSWER:` / `Final Answer:` / `Answer:` marker. */
    std::string last_marker;
    static const char* const kMarkers[] = { "final answer:", "answer:" };
    for (const char* mk : kMarkers) {
        const size_t mlen = std::char_traits<char>::length(mk);
        size_t pos = 0;
        while (pos + mlen <= sv.size()) {
            bool match = true;
            for (size_t j = 0; j < mlen; ++j) {
                if (std::tolower((unsigned char) sv[pos + j]) != mk[j]) { match = false; break; }
            }
            if (match) {
                size_t start = pos + mlen;
                size_t end = sv.find('\n', start);
                if (end == std::string_view::npos) end = sv.size();
                const std::string_view line = trim_sv(sv.substr(start, end - start));
                if (!line.empty()) last_marker = std::string(line);
                pos = end;
            } else {
                ++pos;
            }
        }
        if (!last_marker.empty()) return last_marker;
    }
    return {};
}

std::string ttc_normalize_math_answer(std::string_view raw) {
    std::string s(trim_sv(raw));
    if (s.empty()) return s;

    /* Unwrap outer `$...$` or `\(...\)` or `\[...\]`. */
    auto strip_wrap = [&](std::string_view l, std::string_view r) {
        if (s.size() >= l.size() + r.size() &&
            s.compare(0, l.size(), l) == 0 &&
            s.compare(s.size() - r.size(), r.size(), r) == 0) {
            s = std::string(trim_sv(std::string_view(s).substr(l.size(), s.size() - l.size() - r.size())));
            return true;
        }
        return false;
    };
    while (strip_wrap("$$", "$$") || strip_wrap("$", "$") ||
           strip_wrap("\\(", "\\)") || strip_wrap("\\[", "\\]")) {}

    /* Unwrap outer `\text{...}`, `\mathrm{...}`, `\mathbf{...}`, `\textbf{...}`. */
    for (int pass = 0; pass < 3; ++pass) {
        bool changed = false;
        for (const char* cmd : { "\\text", "\\mathrm", "\\mathbf", "\\textbf", "\\operatorname" }) {
            const size_t clen = std::char_traits<char>::length(cmd);
            if (s.size() > clen + 2 && s.compare(0, clen, cmd) == 0 && s[clen] == '{') {
                std::string inner;
                if (extract_balanced_braces(s, clen, &inner) &&
                    clen + 2 + inner.size() == s.size()) {
                    s = std::string(trim_sv(inner));
                    changed = true;
                }
            }
        }
        if (!changed) break;
    }

    /* Strip `\left`, `\right`, `\,`, `\!`, `\;`, `\:`, `\ `. */
    auto erase_all = [&](std::string_view sub) {
        size_t p = 0;
        while ((p = s.find(sub, p)) != std::string::npos) s.erase(p, sub.size());
    };
    erase_all("\\left");
    erase_all("\\right");
    erase_all("\\,");
    erase_all("\\!");
    erase_all("\\;");
    erase_all("\\:");
    erase_all("\\ ");

    /* Replace `\dfrac` / `\tfrac` with `\frac`. */
    for (const char* fr : { "\\dfrac", "\\tfrac" }) {
        size_t p = 0;
        while ((p = s.find(fr, p)) != std::string::npos) s.replace(p, 6, "\\frac");
    }

    /* Trim trailing punctuation `.` or `,` (not decimal point inside number). */
    while (!s.empty() && (s.back() == '.' || s.back() == ',' || s.back() == ';')) {
        s.pop_back();
        s = std::string(trim_sv(s));
    }

    /* Collapse internal whitespace. */
    std::string collapsed;
    collapsed.reserve(s.size());
    bool in_ws = false;
    for (char c : s) {
        if (std::isspace((unsigned char) c)) {
            if (!in_ws) { collapsed.push_back(' '); in_ws = true; }
        } else {
            collapsed.push_back(c);
            in_ws = false;
        }
    }
    s = std::string(trim_sv(collapsed));

    /* If pure integer with thousands commas (e.g. "1,024" or "-0042"), normalize to canonical int. */
    {
        std::string no_comma;
        bool valid_int = !s.empty();
        size_t i = 0;
        if (i < s.size() && (s[i] == '+' || s[i] == '-')) {
            if (s[i] == '-') no_comma.push_back('-');
            ++i;
        }
        bool any_digit = false;
        for (; i < s.size(); ++i) {
            if (std::isdigit((unsigned char) s[i])) { no_comma.push_back(s[i]); any_digit = true; }
            else if (s[i] == ',') { /* strip thousands separator */ }
            else { valid_int = false; break; }
        }
        if (valid_int && any_digit) {
            const bool neg = !no_comma.empty() && no_comma[0] == '-';
            size_t d0 = neg ? 1 : 0;
            while (d0 + 1 < no_comma.size() && no_comma[d0] == '0') ++d0;
            std::string digits = no_comma.substr(d0);
            if (digits == "0") return "0";
            return neg ? ("-" + digits) : digits;
        }
    }

    /* Lowercase plain ASCII letters outside LaTeX commands. */
    bool in_cmd = false;
    for (char& c : s) {
        if (c == '\\') { in_cmd = true; continue; }
        if (in_cmd) {
            if (!std::isalpha((unsigned char) c)) in_cmd = false;
            continue;
        }
        c = (char) std::tolower((unsigned char) c);
    }
    return s;
}

TtcConsensusResult ttc_check_math_majority(const std::vector<TtcBranchSnapshot>& branches,
                                           int total_n) {
    TtcConsensusResult res;
    if (total_n <= 0) return res;
    const int needed = (total_n / 2) + 1;

    std::map<std::string, std::vector<int>> buckets;
    for (size_t i = 0; i < branches.size(); ++i) {
        const TtcBranchSnapshot& b = branches[i];
        if (!b.closed) continue;
        const std::string ans = !b.extracted.empty()
                                    ? b.extracted
                                    : ttc_normalize_math_answer(ttc_extract_math_answer(b.content));
        if (ans.empty()) continue;
        buckets[ans].push_back((int) i);
    }

    res.distinct_count = (int) buckets.size();
    std::string best_ans;
    int best_cnt = 0;
    for (const auto& kv : buckets) {
        if ((int) kv.second.size() > best_cnt) {
            best_cnt = (int) kv.second.size();
            best_ans = kv.first;
        }
    }
    res.majority_count = best_cnt;
    if (best_cnt >= needed && !best_ans.empty()) {
        res.has_majority = true;
        res.winning_answer = best_ans;
        /* Pick the cleanest winner in the majority bucket: prefer Finish::Stop, then shortest text. */
        const auto& idxs = buckets[best_ans];
        int win = idxs.front();
        for (int idx : idxs) {
            const auto& a = branches[(size_t) win];
            const auto& b = branches[(size_t) idx];
            if (b.finished_stop && !a.finished_stop) { win = idx; continue; }
            if (b.finished_stop == a.finished_stop && b.content.size() < a.content.size())
                win = idx;
        }
        res.winner_index = win;
    }
    return res;
}

std::string ttc_build_judge_prompt(TtcMode mode, std::string_view user_prompt,
                                   const std::vector<TtcJudgeCandidate>& candidates) {
    auto clip = [](std::string_view s, size_t max_chars) -> std::string {
        if (s.size() <= max_chars) return std::string(s);
        /* Keep head + tail so both setup and final answer/code remain visible. */
        const size_t head = max_chars / 2;
        const size_t tail = max_chars - head;
        return std::string(s.substr(0, head)) + "\n...[truncated]...\n" +
               std::string(s.substr(s.size() - tail));
    };

    std::ostringstream os;
    if (mode == TtcMode::Math) {
        os << "You are a strict mathematical verification judge. Multiple candidate solutions "
              "disagreed on the problem below. Verify the reasoning and arithmetic of each "
              "candidate carefully and select the single most mathematically sound candidate.\n\n"
              "### Problem\n" << clip(user_prompt, 2400) << "\n\n"
              "### Candidates\n";
        for (size_t i = 0; i < candidates.size(); ++i) {
            os << "#### Candidate " << (i + 1);
            if (!candidates[i].answer_label.empty())
                os << " (extracted answer: " << candidates[i].answer_label << ")";
            os << "\n" << clip(ttc_strip_think(candidates[i].text), 2400) << "\n\n";
        }
        os << "Respond concisely and end your response with a single line strictly in the format:\n"
              "WINNER: <number from 1 to " << candidates.size() << ">\n";
    } else {
        os << "You are a rigorous solution critic. Compare the candidate responses to the user "
              "request below for correctness, completeness, code/format quality, and adherence to "
              "instructions. Pick the single best candidate.\n\n"
              "### User Request\n" << clip(user_prompt, 2400) << "\n\n"
              "### Candidates\n";
        for (size_t i = 0; i < candidates.size(); ++i) {
            os << "#### Candidate " << (i + 1) << "\n"
               << clip(ttc_strip_think(candidates[i].text), 2400) << "\n\n";
        }
        os << "End your response with a single line strictly in the format:\n"
              "WINNER: <number from 1 to " << candidates.size() << ">\n";
    }
    return os.str();
}

int ttc_parse_judge_winner(std::string_view judge_text, int n_candidates) {
    if (n_candidates <= 0) return -1;
    const std::string clean = ttc_strip_think(judge_text);
    const std::string_view sv(clean);

    /* Prefer last explicit `WINNER: <k>` (case-insensitive). */
    int found = -1;
    static constexpr std::string_view kTag = "winner";
    size_t pos = 0;
    while (pos + kTag.size() <= sv.size()) {
        bool match = true;
        for (size_t j = 0; j < kTag.size(); ++j) {
            if (std::tolower((unsigned char) sv[pos + j]) != kTag[j]) { match = false; break; }
        }
        if (match) {
            size_t p = pos + kTag.size();
            while (p < sv.size() && (sv[p] == ' ' || sv[p] == '\t' || sv[p] == ':' ||
                                     sv[p] == '#' || sv[p] == '*' || sv[p] == '['))
                ++p;
            /* Skip optional word "Candidate " */
            if (p + 9 <= sv.size() && contains_ci(sv.substr(p, 9), "candidate")) {
                p += 9;
                while (p < sv.size() && (sv[p] == ' ' || sv[p] == '\t' || sv[p] == '#')) ++p;
            }
            if (p < sv.size() && std::isdigit((unsigned char) sv[p])) {
                int val = 0;
                while (p < sv.size() && std::isdigit((unsigned char) sv[p]) && val < 1000) {
                    val = val * 10 + (sv[p] - '0');
                    ++p;
                }
                if (val >= 1 && val <= n_candidates) found = val - 1;
            }
            pos += kTag.size();
        } else {
            ++pos;
        }
    }
    if (found >= 0) return found;

    /* Fallback: if the last non-empty line is strictly `[Candidate] <k>` (no prose ambiguity). */
    std::string_view tail = trim_sv(sv);
    const size_t nl = tail.rfind('\n');
    if (nl != std::string_view::npos) tail = trim_sv(tail.substr(nl + 1));
    while (!tail.empty() && (tail.front() == '*' || tail.front() == '#' || tail.front() == '['))
        tail.remove_prefix(1);
    while (!tail.empty() && (tail.back() == '*' || tail.back() == '.' || tail.back() == ']'))
        tail.remove_suffix(1);
    tail = trim_sv(tail);
    if (tail.size() >= 9 && contains_ci(tail.substr(0, 9), "candidate")) {
        tail.remove_prefix(9);
        tail = trim_sv(tail);
        if (!tail.empty() && (tail.front() == ':' || tail.front() == '#')) {
            tail.remove_prefix(1);
            tail = trim_sv(tail);
        }
    }
    if (!tail.empty()) {
        bool all_digits = true;
        int val = 0;
        for (char c : tail) {
            if (!std::isdigit((unsigned char) c)) { all_digits = false; break; }
            if (val < 1000) val = val * 10 + (c - '0');
        }
        if (all_digits && val >= 1 && val <= n_candidates) return val - 1;
    }
    return -1;
}

}  /* namespace rad::server */
