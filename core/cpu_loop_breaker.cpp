/* core/cpu_loop_breaker.cpp -- Opt-In Zero-VRAM Pure-CPU Streaming Loop-Breaker (Arm C1 + C2).
 *
 * Implements resolve_think_sequences, LoopBreakerVocab, CpuLoopDetector, and LoopBreakerSeqState
 * (core/cpu_loop_breaker.h). Zero GPU VRAM, zero hot-path heap allocations, O(1) per committed
 * token.
 */
#include "cpu_loop_breaker.h"

#include "text/tokenizer.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <utility>

namespace rad {

namespace {

inline bool is_in_list(std::string_view w, const char* const* list, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        if (w == list[i]) return true;
    }
    return false;
}

inline bool is_ascii_trim(unsigned char c) {
    return c == ' ' || c == '\t' || c == '\r' || c == '\n' ||
           c == '.' || c == ',' || c == ';' || c == ':' ||
           c == '!' || c == '?' || c == '"' || c == '\'' ||
           c == '(' || c == ')';
}

inline std::string trim_tag_ws(const std::string& s) {
    size_t lo = 0, hi = s.size();
    while (lo < hi && (s[lo] == ' ' || s[lo] == '\t' || s[lo] == '\r' || s[lo] == '\n')) ++lo;
    while (hi > lo && (s[hi - 1] == ' ' || s[hi - 1] == '\t' || s[hi - 1] == '\r' || s[hi - 1] == '\n')) --hi;
    return s.substr(lo, hi - lo);
}

inline bool is_close_seq_token(const ReasoningSpan& rspan, int32_t tok) {
    if (tok < 0 || !rspan.has_close_seq()) return false;
    const int clen = rspan.effective_close_len();
    for (int i = 0; i < clen; ++i) {
        if (rspan.effective_close_tok(i) == tok) return true;
    }
    for (uint8_t i = 0; i < rspan.close_first_alt_n; ++i) {
        if (rspan.close_first_alt[i] == tok) return true;
    }
    for (uint8_t i = 0; i < rspan.close_last_alt_n; ++i) {
        if (rspan.close_last_alt[i] == tok) return true;
    }
    return false;
}

inline bool append_unique_bias(LoopBreakerBias* out_buf, uint32_t* n_out, uint32_t out_cap,
                               int32_t tok, float bias) {
    if (!out_buf || !n_out || tok < 0 || !std::isfinite(bias) || bias == 0.0f) return false;
    for (uint32_t i = 0; i < *n_out; ++i) {
        if (out_buf[i].tok == tok) {
            return false;
        }
    }
    if (*n_out >= out_cap) return false;
    out_buf[*n_out] = LoopBreakerBias{ tok, bias };
    ++(*n_out);
    return true;
}

inline int nudge_priority_of(LoopCueClass c, std::string_view piece) {
    int base = -1;
    if (c == LOOP_CLS_STRONG_PIVOT) base = 0;
    else if (c == LOOP_CLS_MOD_PIVOT) base = 2;
    else if (c == LOOP_CLS_HOLD) base = 4;
    else return -1;

    /* Prefer clean restart pieces (leading space/newline/metaspace or capitalized word without
     * trailing punctuation) ahead of punctuated variants when capping at kMaxC2NudgeTokens. */
    bool trailing_punct = false;
    if (!piece.empty()) {
        const unsigned char last = static_cast<unsigned char>(piece.back());
        trailing_punct = (last == '.' || last == ',' || last == ';' || last == ':' ||
                          last == '!' || last == '?' || last == '"' || last == '\'' ||
                          last == '(' || last == ')');
    }
    return base + (trailing_punct ? 1 : 0);
}

} /* namespace */

/* ------------------------------------------------------------------ resolve_think_sequences */

bool resolve_think_sequences(const std::shared_ptr<const Vocab>& vocab,
                             const std::string& open_tag,
                             const std::string& close_tag,
                             ReasoningSpan* out_span) {
    if (!out_span) return false;
    *out_span = ReasoningSpan{};
    if (!vocab || !vocab->ready() || vocab->n_tokens() <= 0) return false;

    Tokenizer tok;
    const bool tok_ok = (tok.init(vocab) == RAD_OK);

    auto resolve_one = [&](const std::string& raw_tag, std::vector<int32_t>* seq_out,
                           std::vector<int32_t>* first_alts, std::vector<int32_t>* last_alts) -> bool {
        seq_out->clear();
        first_alts->clear();
        last_alts->clear();
        const std::string tag = trim_tag_ws(raw_tag);
        if (tag.empty()) return false;

        /* Fast path: exact single-token ID in vocab, verified reachable via encode() (or control). */
        const int32_t single = vocab->find(tag);
        bool single_ok = false;
        if (single >= 0) {
            if (!tok_ok || vocab->type(single) == RAD_TT_CONTROL) {
                single_ok = true;
            } else {
                std::vector<int32_t> chk;
                if (tok.encode(tag, chk, false, true) == RAD_OK && chk.size() == 1 && chk[0] == single)
                    single_ok = true;
            }
        }
        if (single_ok) {
            seq_out->push_back(single);
        } else {
            if (!tok_ok) return false;
            /* Multi-token BPE / SPM auto-tokenization: prefer mid-text stripped encodings so SPM /
             * ByteLevel BOS metaspace prefixes are excluded from the canonical sequence. */
            std::vector<int32_t> nl_ids, wrapped_ids, a_ids, anchored_ids, raw_ids;
            if (tok.encode("\n", nl_ids, false, true) == RAD_OK && !nl_ids.empty() &&
                tok.encode("\n" + tag + "\n", wrapped_ids, false, true) == RAD_OK &&
                wrapped_ids.size() > 2 * nl_ids.size()) {
                bool prefix_nl = true, suffix_nl = true;
                for (size_t i = 0; i < nl_ids.size(); ++i) {
                    if (wrapped_ids[i] != nl_ids[i]) prefix_nl = false;
                    if (wrapped_ids[wrapped_ids.size() - nl_ids.size() + i] != nl_ids[i])
                        suffix_nl = false;
                }
                if (prefix_nl && suffix_nl) {
                    std::vector<int32_t> inner(wrapped_ids.begin() + (ptrdiff_t)nl_ids.size(),
                                               wrapped_ids.end() - (ptrdiff_t)nl_ids.size());
                    if (!inner.empty() && inner.size() <= (size_t)kReasoningMaxSeq &&
                        tok.decode(inner, true) == tag) {
                        *seq_out = std::move(inner);
                    }
                }
            }
            if (seq_out->empty() &&
                tok.encode("a", a_ids, false, true) == RAD_OK && !a_ids.empty() &&
                tok.encode("a" + tag, anchored_ids, false, true) == RAD_OK &&
                anchored_ids.size() > a_ids.size()) {
                bool prefix_a = true;
                for (size_t i = 0; i < a_ids.size(); ++i)
                    if (anchored_ids[i] != a_ids[i]) { prefix_a = false; break; }
                if (prefix_a) {
                    std::vector<int32_t> inner(anchored_ids.begin() + (ptrdiff_t)a_ids.size(),
                                               anchored_ids.end());
                    if (!inner.empty() && inner.size() <= (size_t)kReasoningMaxSeq &&
                        tok.decode(inner, true) == tag) {
                        *seq_out = std::move(inner);
                    }
                }
            }
            if (seq_out->empty() &&
                tok.encode(tag, raw_ids, false, true) == RAD_OK &&
                !raw_ids.empty() && raw_ids.size() <= (size_t)kReasoningMaxSeq) {
                *seq_out = std::move(raw_ids);
            }
            if (seq_out->empty()) return false;
        }

        /* Probe boundary-glued whitespace/newline BPE variants (e.g. `>\n` or `>\n\n` beside `>`,
         * or `\n</` beside `</`) so natural output and prompt-tail tags match without losing
         * canonical single-token behavior. */
        if (tok_ok) {
            std::vector<int32_t> nl_ids;
            (void)tok.encode("\n", nl_ids, false, true);
            const size_t L = seq_out->size();
            auto probe_variant = [&](const std::string& cand, bool has_pfx, bool has_sfx) {
                std::vector<int32_t> vids;
                if (tok.encode(cand, vids, false, true) != RAD_OK || vids.empty()) return;
                size_t lo = 0, hi = vids.size();
                if (!nl_ids.empty()) {
                    while (hi - lo > L && hi - lo >= nl_ids.size()) {
                        bool match = true;
                        for (size_t i = 0; i < nl_ids.size(); ++i)
                            if (vids[lo + i] != nl_ids[i]) { match = false; break; }
                        if (!match) break;
                        lo += nl_ids.size();
                    }
                    while (hi - lo > L && hi - lo >= nl_ids.size()) {
                        bool match = true;
                        for (size_t i = 0; i < nl_ids.size(); ++i)
                            if (vids[hi - nl_ids.size() + i] != nl_ids[i]) { match = false; break; }
                        if (!match) break;
                        hi -= nl_ids.size();
                    }
                }
                if (hi - lo != L) return;
                if (L == 1) {
                    const int32_t t = vids[lo];
                    if (t != (*seq_out)[0]) {
                        if (has_sfx) last_alts->push_back(t);
                        else if (has_pfx) first_alts->push_back(t);
                    }
                    return;
                }
                if (L == 2) {
                    if (has_sfx && vids[lo] == (*seq_out)[0] && vids[lo + 1] != (*seq_out)[1])
                        last_alts->push_back(vids[lo + 1]);
                    if (has_pfx && vids[lo + 1] == (*seq_out)[1] && vids[lo] != (*seq_out)[0])
                        first_alts->push_back(vids[lo]);
                    return;
                }
                for (size_t i = 1; i + 1 < L; ++i)
                    if (vids[lo + i] != (*seq_out)[i]) return;
                if (!has_pfx && vids[lo] != (*seq_out)[0]) return;
                if (!has_sfx && vids[lo + L - 1] != (*seq_out)[L - 1]) return;
                if (has_pfx && vids[lo] != (*seq_out)[0])
                    first_alts->push_back(vids[lo]);
                if (has_sfx && vids[lo + L - 1] != (*seq_out)[L - 1])
                    last_alts->push_back(vids[lo + L - 1]);
            };
            probe_variant(tag + "\n",          false, true);
            probe_variant(tag + "\n\n",        false, true);
            probe_variant(tag + " ",           false, true);
            probe_variant("\n" + tag,          true,  false);
            probe_variant("\n\n" + tag,        true,  false);
            probe_variant(" " + tag,           true,  false);
            probe_variant("\n" + tag + "\n",   true,  true);
            probe_variant("\n" + tag + "\n\n", true,  true);
            if (!raw_tag.empty() && raw_tag != tag) probe_variant(raw_tag, true, true);
        }
        return true;
    };

    const std::string ctag = close_tag.empty() ? std::string("</think>") : close_tag;
    const std::string otag = open_tag.empty() ? std::string("<think>") : open_tag;

    std::vector<int32_t> cseq, cf_alt, cl_alt, oseq, of_alt, ol_alt;
    if (!resolve_one(ctag, &cseq, &cf_alt, &cl_alt)) return false;
    out_span->close = (cseq.size() == 1) ? cseq[0] : -1;
    out_span->set_close_seq(cseq.data(), (int)cseq.size());
    for (int32_t t : cf_alt) out_span->add_close_first_alt(t);
    for (int32_t t : cl_alt) out_span->add_close_last_alt(t);

    if (resolve_one(otag, &oseq, &of_alt, &ol_alt)) {
        out_span->open = (oseq.size() == 1) ? oseq[0] : -1;
        out_span->set_open_seq(oseq.data(), (int)oseq.size());
        for (int32_t t : of_alt) out_span->add_open_first_alt(t);
        for (int32_t t : ol_alt) out_span->add_open_last_alt(t);
    }
    return out_span->has_close_seq();
}

/* ------------------------------------------------------------------ LoopBreakerVocab */

LoopCueClass LoopBreakerVocab::classify_token_piece(std::string_view s) {
    if (s.empty()) return LOOP_CLS_NONE;
    if (s == ",") return LOOP_CLS_COMMA;
    if (s == "-check") return LOOP_CLS_CHECK_WORD;

    /* Normalize raw BPE leading 'Ġ' (U+0120: 0xC4 0xA0) or SentencePiece leading '▁'
     * (U+2581: 0xE2 0x96 0x81) to a word boundary while keeping exact parity on decoded UTF-8. */
    bool had_metaspace = false;
    if (s.size() >= 2 &&
        static_cast<unsigned char>(s[0]) == 0xC4u &&
        static_cast<unsigned char>(s[1]) == 0xA0u) {
        s.remove_prefix(2);
        had_metaspace = true;
    } else if (s.size() >= 3 &&
               static_cast<unsigned char>(s[0]) == 0xE2u &&
               static_cast<unsigned char>(s[1]) == 0x96u &&
               static_cast<unsigned char>(s[2]) == 0x81u) {
        s.remove_prefix(3);
        had_metaspace = true;
    }
    if (s.empty()) return LOOP_CLS_NONE;

    const unsigned char c0 = static_cast<unsigned char>(s[0]);
    const bool is_boundary = had_metaspace ||
                             c0 == ' ' || c0 == '\t' || c0 == '\r' || c0 == '\n' ||
                             c0 == '.' || c0 == ',' || c0 == ';' || c0 == ':' ||
                             c0 == '!' || c0 == '?' || c0 == '"' || c0 == '\'' ||
                             c0 == '(' || c0 == ')' || c0 == '-' ||
                             (c0 >= 'A' && c0 <= 'Z');
    if (!is_boundary && s != "'s") return LOOP_CLS_NONE;

    /* Strip leading/trailing whitespace & ASCII punctuation and lowercase into a stack buffer. */
    size_t lo = 0, hi = s.size();
    while (lo < hi && is_ascii_trim(static_cast<unsigned char>(s[lo]))) ++lo;
    while (hi > lo && is_ascii_trim(static_cast<unsigned char>(s[hi - 1]))) --hi;
    if (lo >= hi || (hi - lo) > 20) return LOOP_CLS_NONE;

    char buf[24];
    const size_t len = hi - lo;
    for (size_t i = 0; i < len; ++i) {
        const unsigned char ch = static_cast<unsigned char>(s[lo + i]);
        buf[i] = (ch >= 'A' && ch <= 'Z') ? static_cast<char>(ch + 32) : static_cast<char>(ch);
    }
    const std::string_view w(buf, len);

    if ((!had_metaspace && s == "'s") || w == "me") return LOOP_CLS_ME_US;

    static constexpr const char* kStrong[] = {
        "hmm", "hmmm", "hmmmm", "hm", "wait", "reconsider",
        "backtrack", "stuck", "confused", "oops", "nope"
    };
    static constexpr const char* kMod[] = {
        "actually", "alternatively", "maybe", "perhaps", "differently", "careful"
    };
    static constexpr const char* kRestart[] = {
        "think", "try", "check", "redo", "verify", "re-evaluate", "re-read", "re-verify"
    };
    static constexpr const char* kNeg[] = {
        "doesn't", "won't", "isn't", "not", "don't", "can't", "didn't"
    };
    static constexpr const char* kFail[] = {
        "work", "right", "sure", "match", "help", "seem", "fit"
    };

    if (is_in_list(w, kStrong, sizeof(kStrong) / sizeof(kStrong[0]))) return LOOP_CLS_STRONG_PIVOT;
    if (is_in_list(w, kMod, sizeof(kMod) / sizeof(kMod[0]))) return LOOP_CLS_MOD_PIVOT;
    if (w == "hold") return LOOP_CLS_HOLD;
    if (w == "on") return LOOP_CLS_ON;
    if (w == "let") return LOOP_CLS_LET;
    if (w == "double") return LOOP_CLS_DOUBLE_PFX;
    if (is_in_list(w, kRestart, sizeof(kRestart) / sizeof(kRestart[0]))) return LOOP_CLS_RESTART_VERB;
    if (w == "again") return LOOP_CLS_AGAIN;
    if (is_in_list(w, kNeg, sizeof(kNeg) / sizeof(kNeg[0]))) return LOOP_CLS_NEG;
    if (is_in_list(w, kFail, sizeof(kFail) / sizeof(kFail[0]))) return LOOP_CLS_FAIL_WORD;
    if (w == "no") return LOOP_CLS_NO;
    return LOOP_CLS_NONE;
}

void LoopBreakerVocab::build_from_fn(int64_t n_vocab,
                                     const std::function<std::string(int32_t)>& piece_fn,
                                     uint32_t open_id,
                                     uint32_t close_id) {
    think_open_id  = open_id;
    think_close_id = close_id;
    cls.clear();
    c2_nudge_tokens.clear();
    if (n_vocab <= 0 || !piece_fn) return;

    cls.assign(static_cast<size_t>(n_vocab), static_cast<uint8_t>(LOOP_CLS_NONE));
    std::vector<std::pair<int, int32_t>> nudge_cands;
    nudge_cands.reserve(128);

    for (int64_t i = 0; i < n_vocab; ++i) {
        const int32_t id = static_cast<int32_t>(i);
        const std::string piece = piece_fn(id);
        const LoopCueClass c = classify_token_piece(piece);
        cls[static_cast<size_t>(i)] = static_cast<uint8_t>(c);
        const int prio = nudge_priority_of(c, piece);
        if (prio >= 0) {
            nudge_cands.emplace_back(prio, id);
        }
    }

    std::sort(nudge_cands.begin(), nudge_cands.end(),
              [](const std::pair<int, int32_t>& a, const std::pair<int, int32_t>& b) {
                  if (a.first != b.first) return a.first < b.first;
                  return a.second < b.second;
              });
    const size_t keep = std::min<size_t>(nudge_cands.size(), kMaxC2NudgeTokens);
    c2_nudge_tokens.reserve(keep);
    for (size_t i = 0; i < keep; ++i) {
        c2_nudge_tokens.push_back(nudge_cands[i].second);
    }
}

void LoopBreakerVocab::build_from_pieces(const std::vector<std::string>& id2str,
                                         uint32_t open_id,
                                         uint32_t close_id) {
    build_from_fn(
        static_cast<int64_t>(id2str.size()),
        [&](int32_t id) -> std::string { return id2str[static_cast<size_t>(id)]; },
        open_id, close_id);
}

std::shared_ptr<LoopBreakerVocab> LoopBreakerVocab::build_from_vocab(
    const std::shared_ptr<const Vocab>& vocab,
    uint32_t open_id,
    uint32_t close_id) {
    if (!vocab || !vocab->ready() || vocab->n_tokens() <= 0) return nullptr;
    Tokenizer tok;
    const bool tok_ok = (tok.init(vocab) == RAD_OK);
    auto tbl = std::make_shared<LoopBreakerVocab>();
    tbl->build_from_fn(
        vocab->n_tokens(),
        [&](int32_t id) -> std::string {
            if (vocab->type(id) == RAD_TT_CONTROL) return {};
            if (tok_ok) return tok.piece(id, false);
            return vocab->text(id);
        },
        open_id, close_id);
    return tbl;
}

/* ------------------------------------------------------------------ CpuLoopConfig */

void CpuLoopConfig::sanitize() {
    if (c1_min_win < 1u) c1_min_win = 1u;
    if (c1_min_win > 64u) c1_min_win = 64u;
    if (!std::isfinite(tau_c1) || tau_c1 <= 0.0f || tau_c1 > 1.0f) tau_c1 = 0.70f;
    if (!std::isfinite(tau_c1_release) || tau_c1_release < 0.0f || tau_c1_release >= tau_c1)
        tau_c1_release = std::max(0.0f, tau_c1 - 0.25f);
    if (!std::isfinite(tau_c2) || tau_c2 <= 0.0f) tau_c2 = 4.00f;
    if (c1_stage1_window < 1u) c1_stage1_window = 1u;
    if (c1_stage1_min_steps > c1_stage1_window) c1_stage1_min_steps = c1_stage1_window;
    if (c1_max_stage1_episodes < 1u) c1_max_stage1_episodes = 1u;
    if (!std::isfinite(c1_next_tok_penalty) || c1_next_tok_penalty > 0.0f)
        c1_next_tok_penalty = -3.0f;
    if (!std::isfinite(c1_cycle_tok_penalty) || c1_cycle_tok_penalty > 0.0f)
        c1_cycle_tok_penalty = -1.5f;
    if (stage2_ramp_tokens < 1u) stage2_ramp_tokens = 1u;
    if (!std::isfinite(stage2_bias_start) || stage2_bias_start < 0.0f) stage2_bias_start = 2.0f;
    if (!std::isfinite(stage2_bias_max) || stage2_bias_max < stage2_bias_start)
        stage2_bias_max = std::max(stage2_bias_start, 15.0f);
    if (c2_nudge_window < 1u) c2_nudge_window = 1u;
    if (c2_exit_sustain_tokens < 1u) c2_exit_sustain_tokens = 1u;
    if (!std::isfinite(c2_nudge_penalty) || c2_nudge_penalty > 0.0f) c2_nudge_penalty = -1.5f;
}

/* ------------------------------------------------------------------ CpuLoopDetector */

void CpuLoopDetector::reset(bool start_in_think) {
    tok_ring.fill(0);
    match_bits.fill(0);
    match_cnt.fill(0);
    ng6_table.fill(NgSlot{ 0, 0 });
    rep6_bits_lo  = 0;
    rep6_bits_hi  = 0;
    hes_ring.fill(0);
    think_toks    = 0;
    hes_pos       = 0;
    hes_sum384_x2 = 0;
    hes_ema       = 0.0f;
    prev2_cls     = LOOP_CLS_NONE;
    prev1_cls     = LOOP_CLS_NONE;
    cooldown_rem  = 0;
    rep6_cnt      = 0;
    last_c1_min_w = 0;
    in_think      = start_in_think;
}

CpuLoopStepOut CpuLoopDetector::step(uint32_t tid, const LoopBreakerVocab& vocab,
                                     const CpuLoopConfig& cfg) {
    CpuLoopStepOut out{};
    if (vocab.think_open_id != LoopBreakerVocab::kNoToken && tid == vocab.think_open_id) {
        in_think = true;
        return out;
    }
    if (vocab.think_close_id != LoopBreakerVocab::kNoToken && tid == vocab.think_close_id) {
        in_think = false;
        return out;
    }
    if (cfg.scope_think_only && !in_think) {
        return out;
    }
    return step_inner(tid, vocab, cfg);
}

CpuLoopStepOut CpuLoopDetector::step_scoped(uint32_t tid, bool in_think_now,
                                            const LoopBreakerVocab& vocab,
                                            const CpuLoopConfig& cfg) {
    in_think = in_think_now;
    if (cfg.scope_think_only && !in_think_now) {
        return CpuLoopStepOut{};
    }
    return step_inner(tid, vocab, cfg);
}

CpuLoopStepOut CpuLoopDetector::step_inner(uint32_t tid, const LoopBreakerVocab& vocab,
                                           const CpuLoopConfig& cfg) {
    CpuLoopStepOut out{};

    const uint32_t t = think_toks;
    const uint32_t idx = t & kRingMask;
    tok_ring[idx] = tid;
    ++think_toks;

    /* --- ARM C1: Multi-period exact + fuzzy bitmask across ALL p in [1..128] --- */
    const uint32_t c1_min_win = std::clamp<uint32_t>(cfg.c1_min_win, 1u, 64u);
    if (last_c1_min_w != static_cast<uint8_t>(c1_min_win)) {
        last_c1_min_w = static_cast<uint8_t>(c1_min_win);
        if (t > 0u) {
            const uint32_t lim = (t < kMaxLag) ? t : kMaxLag;
            for (uint32_t p = 1; p <= lim; ++p) {
                const uint32_t m_p = (p < c1_min_win) ? c1_min_win : (p > 64u ? 64u : p);
                const uint64_t mask_p = (m_p == 64u) ? ~0ull : ((1ull << m_p) - 1ull);
                match_cnt[p - 1] = static_cast<uint8_t>(popcount64(match_bits[p - 1] & mask_p));
            }
        }
    }
    const uint32_t max_lag = (t < kMaxLag) ? t : kMaxLag;
    float best_exact = 0.0f;
    float best_fuzzy = 0.0f;
    uint16_t best_p  = 0;

    /* Fast path (steady state t >= 191 with c1_min_win == 48): eliminates variable shifts,
     * per-iteration float divisions, and redundant stores when a lag's 64-bit window is empty,
     * while staying 100% bit-identical to the general loop. */
    if (t >= 191u && c1_min_win == 48u) {
        uint32_t best_c48 = 0;
        uint16_t best_p48 = 0;
        for (uint32_t p = 1; p <= 48u; ++p) {
            const uint64_t eq     = (tid == tok_ring[(t - p) & kRingMask]) ? 1ull : 0ull;
            const uint64_t old_mb = match_bits[p - 1];
            if ((old_mb | eq) == 0ull) continue;
            const uint64_t mb     = (old_mb << 1) | eq;
            match_bits[p - 1]     = mb;

            const uint32_t cnt = static_cast<uint32_t>(match_cnt[p - 1]) +
                                 static_cast<uint32_t>(eq) -
                                 static_cast<uint32_t>((old_mb >> 47u) & 1ull);
            match_cnt[p - 1] = static_cast<uint8_t>(cnt);
            if (cnt > best_c48) {
                best_c48 = cnt;
                best_p48 = static_cast<uint16_t>(p);
            }
            if (eq) {
                const uint32_t er = trailing_ones64(mb);
                const float ex = (er >= 48u) ? 1.0f : (static_cast<float>(er) / 48.0f);
                if (ex > best_exact) best_exact = ex;
            }
        }
        if (best_c48 > 0u) {
            best_fuzzy = static_cast<float>(best_c48) / 48.0f;
            best_p     = best_p48;
        }

        for (uint32_t p = 49u; p <= 63u; ++p) {
            const uint64_t eq     = (tid == tok_ring[(t - p) & kRingMask]) ? 1ull : 0ull;
            const uint64_t old_mb = match_bits[p - 1];
            if ((old_mb | eq) == 0ull) continue;
            const uint64_t mb     = (old_mb << 1) | eq;
            match_bits[p - 1]     = mb;

            const uint32_t cnt = static_cast<uint32_t>(match_cnt[p - 1]) +
                                 static_cast<uint32_t>(eq) -
                                 static_cast<uint32_t>((old_mb >> (p - 1u)) & 1ull);
            match_cnt[p - 1] = static_cast<uint8_t>(cnt);
            if (cnt > 0u) {
                const float fz = static_cast<float>(cnt) / static_cast<float>(p);
                if (fz > best_fuzzy) {
                    best_fuzzy = fz;
                    best_p     = static_cast<uint16_t>(p);
                }
            }
            if (eq) {
                const uint32_t er = trailing_ones64(mb);
                const float ex = (er >= p) ? 1.0f : (static_cast<float>(er) / static_cast<float>(p));
                if (ex > best_exact) best_exact = ex;
            }
        }

        uint32_t best_c64 = 0;
        uint16_t best_p64 = 0;
        for (uint32_t p = 64u; p <= kMaxLag; ++p) {
            const uint64_t eq     = (tid == tok_ring[(t - p) & kRingMask]) ? 1ull : 0ull;
            const uint64_t old_mb = match_bits[p - 1];
            if ((old_mb | eq) == 0ull) continue;
            const uint64_t mb     = (old_mb << 1) | eq;
            match_bits[p - 1]     = mb;

            const uint32_t cnt = static_cast<uint32_t>(match_cnt[p - 1]) +
                                 static_cast<uint32_t>(eq) -
                                 static_cast<uint32_t>(old_mb >> 63u);
            match_cnt[p - 1] = static_cast<uint8_t>(cnt);
            if (cnt > best_c64) {
                best_c64 = cnt;
                best_p64 = static_cast<uint16_t>(p);
            }
            if (eq) {
                const uint32_t er = trailing_ones64(mb);
                const float ex = (er >= 64u) ? 1.0f : (static_cast<float>(er) / 64.0f);
                if (ex > best_exact) best_exact = ex;
            }
        }
        if (best_c64 > 0u) {
            const float fz64 = static_cast<float>(best_c64) / 64.0f;
            if (fz64 > best_fuzzy) {
                best_fuzzy = fz64;
                best_p     = best_p64;
            }
        }
    } else {
        for (uint32_t p = 1; p <= max_lag; ++p) {
            const uint64_t eq     = (tid == tok_ring[(t - p) & kRingMask]) ? 1ull : 0ull;
            const uint64_t old_mb = match_bits[p - 1];
            const uint64_t mb     = (old_mb << 1) | eq;
            match_bits[p - 1]     = mb;

            const uint32_t m_p     = (p < c1_min_win) ? c1_min_win : (p > 64u ? 64u : p);
            const uint32_t dropped = static_cast<uint32_t>((old_mb >> (m_p - 1u)) & 1ull);
            const uint32_t cnt     = static_cast<uint32_t>(match_cnt[p - 1]) +
                                     static_cast<uint32_t>(eq) - dropped;
            match_cnt[p - 1]       = static_cast<uint8_t>(cnt);

            if (t + 1u >= p + m_p) {
                if (eq) {
                    const uint32_t er = trailing_ones64(mb);
                    const float ex = (er >= m_p) ? 1.0f
                                                 : (static_cast<float>(er) / static_cast<float>(m_p));
                    if (ex > best_exact) best_exact = ex;
                }
                if (cnt > 0u) {
                    const float fz = static_cast<float>(cnt) / static_cast<float>(m_p);
                    if (fz > best_fuzzy) {
                        best_fuzzy = fz;
                        best_p = static_cast<uint16_t>(p);
                    }
                }
            }
        }
    }

    /* --- ARM C1_rep6: O(1) Direct-Mapped 6-gram hash probe (last 224 tokens) --- */
    uint64_t dup6 = 0;
    if (t >= 5u) {
        uint32_t h6 = 2166136261u;
        for (uint32_t k = 0; k < 6u; ++k) {
            h6 = (h6 ^ tok_ring[(t - k) & kRingMask]) * 16777619u;
        }
        h6 = mix32(h6);
        const uint32_t slot_i = h6 & kNgMask;
        const uint16_t tag = static_cast<uint16_t>((h6 >> 16) | 1u); /* non-zero tag */
        const uint16_t cur_t16 = static_cast<uint16_t>(t & 0xFFFFu);
        NgSlot& sl = ng6_table[slot_i];
        if (sl.tag == tag) {
            const uint16_t diff = static_cast<uint16_t>(cur_t16 - sl.last_t);
            if (diff >= 1u && diff <= 224u) {
                dup6 = 1u;
            }
        }
        sl.tag = tag;
        sl.last_t = cur_t16;
    }
    const uint64_t dropped6 = (rep6_bits_hi >> 63) & 1ull;
    const uint64_t carry6   = (rep6_bits_lo >> 63) & 1ull;
    rep6_bits_lo = (rep6_bits_lo << 1) | dup6;
    rep6_bits_hi = (rep6_bits_hi << 1) | carry6;
    rep6_cnt = static_cast<uint8_t>(static_cast<uint32_t>(rep6_cnt) +
                                    static_cast<uint32_t>(dup6) -
                                    static_cast<uint32_t>(dropped6));

    float rep6 = 0.0f;
    if (t >= 36u && rep6_cnt > 0u) {
        const uint32_t win6 = std::min<uint32_t>(t - 4u, 128u);
        rep6 = static_cast<float>(rep6_cnt) / static_cast<float>(win6);
    }

    const float c1_score = std::max(best_fuzzy, rep6);

    /* --- ARM C2: O(1) Vocab Cue Lookup + 3-state FSM + 384-tok ring & EMA --- */
    float c2_score = 0.0f;
    if (cfg.mode != LoopBreakerMode::C1) {
        const uint8_t cls = (tid < vocab.cls.size()) ? vocab.cls[tid]
                                                     : static_cast<uint8_t>(LOOP_CLS_NONE);
        uint8_t w_x2 = 0; /* 0 = 0.0, 1 = 0.5, 2 = 1.0 */
        if (cooldown_rem > 0) {
            --cooldown_rem;
        } else {
            if (cls == LOOP_CLS_STRONG_PIVOT) {
                w_x2 = 2;
            } else if (cls == LOOP_CLS_MOD_PIVOT) {
                w_x2 = 1;
            } else if (prev1_cls == LOOP_CLS_HOLD && cls == LOOP_CLS_ON) {
                w_x2 = 2;
            } else if (prev2_cls == LOOP_CLS_LET && prev1_cls == LOOP_CLS_ME_US &&
                       (cls == LOOP_CLS_RESTART_VERB || cls == LOOP_CLS_STRONG_PIVOT ||
                        cls == LOOP_CLS_DOUBLE_PFX)) {
                w_x2 = 2;
            } else if (prev1_cls == LOOP_CLS_RESTART_VERB && cls == LOOP_CLS_AGAIN) {
                w_x2 = 2;
            } else if (prev1_cls == LOOP_CLS_NEG && cls == LOOP_CLS_FAIL_WORD) {
                w_x2 = 2;
            } else if (prev1_cls == LOOP_CLS_DOUBLE_PFX &&
                       (cls == LOOP_CLS_CHECK_WORD || cls == LOOP_CLS_RESTART_VERB)) {
                w_x2 = 2;
            } else if (prev2_cls == LOOP_CLS_NO && prev1_cls == LOOP_CLS_COMMA &&
                       (cls == LOOP_CLS_STRONG_PIVOT || cls == LOOP_CLS_MOD_PIVOT)) {
                w_x2 = 2;
            }
            if (w_x2 > 0) cooldown_rem = cfg.hes_cooldown;
        }
        prev2_cls = prev1_cls;
        prev1_cls = cls;

        const uint8_t old_w = hes_ring[hes_pos];
        hes_ring[hes_pos] = w_x2;
        hes_pos = (hes_pos + 1u == kHesWin) ? 0u : static_cast<uint16_t>(hes_pos + 1u);
        hes_sum384_x2 = static_cast<uint16_t>(hes_sum384_x2 + w_x2 - old_w);

        const float w_f = static_cast<float>(w_x2) * 0.5f;
        constexpr float kAlpha = 1.0f / 256.0f;
        hes_ema = (1.0f - kAlpha) * hes_ema + kAlpha * (w_f * 256.0f);

        if (think_toks >= cfg.c2_burn_in) {
            const float w384_rate = (static_cast<float>(hes_sum384_x2) * 0.5f) * (256.0f / 384.0f);
            c2_score = 0.5f * w384_rate + 0.5f * hes_ema;
        }
    }

    out.c1_exact_lag   = best_exact;
    out.c1_fuzzy_lag   = best_fuzzy;
    out.c1_rep6        = rep6;
    out.c1_score       = c1_score;
    out.c2_score       = c2_score;
    out.c1_best_period = best_p;

    if (c1_score >= cfg.tau_c1) {
        out.tier = LOOP_TIER1_CYCLIC;
    } else if (cfg.mode != LoopBreakerMode::C1 && c2_score >= cfg.tau_c2) {
        out.tier = LOOP_TIER2_HES_SPIRAL;
    } else {
        out.tier = LOOP_TIER_NONE;
    }
    return out;
}

/* ------------------------------------------------------------------ LoopBreakerSeqState */

void LoopBreakerSeqState::reset(bool start_in_think) {
    det.reset(start_in_think);
    c1_stage          = 0;
    c1_relapse_count  = 0;
    c1_active_period  = 0;
    c1_stage1_elapsed = 0;
    c1_stage2_steps   = 0;
    c1_last_release_t = 0;
    c2_stage          = 0;
    c2_had_stage1     = 0;
    c2_nudge_rem      = 0;
    c2_cooldown_rem   = 0;
    c2_sustain_steps  = 0;
    c2_stage2_steps   = 0;
    last_c1_score     = 0.0f;
    last_c2_score     = 0.0f;
}

void LoopBreakerSeqState::on_leave_think() {
    det.in_think      = false;
    c1_stage          = 0;
    c1_relapse_count  = 0;
    c1_active_period  = 0;
    c1_stage1_elapsed = 0;
    c1_stage2_steps   = 0;
    c1_last_release_t = 0;
    c2_stage          = 0;
    c2_had_stage1     = 0;
    c2_nudge_rem      = 0;
    c2_cooldown_rem   = 0;
    c2_sustain_steps  = 0;
    c2_stage2_steps   = 0;
}

LoopBreakerStepEvents LoopBreakerSeqState::commit_token(uint32_t tid, bool in_think_now,
                                                        const LoopBreakerVocab& vocab,
                                                        const CpuLoopConfig& cfg) {
    LoopBreakerStepEvents ev{};
    if (cfg.mode == LoopBreakerMode::Off) return ev;

    if (cfg.scope_think_only && !in_think_now) {
        on_leave_think();
        return ev;
    }

    const CpuLoopStepOut out = det.step_scoped(tid, in_think_now, vocab, cfg);
    ev.det_out    = out;
    last_c1_score = out.c1_score;
    last_c2_score = out.c2_score;

    /* Only latch a specific period when fuzzy lag itself clears the hysteresis floor; otherwise
     * leave c1_active_period == 0 so rep6-driven phase-drifting loops use the recent-token path. */
    const uint16_t valid_period = (out.c1_best_period > 0 && out.c1_fuzzy_lag >= cfg.tau_c1_release)
                                      ? out.c1_best_period
                                      : static_cast<uint16_t>(0);

    /* ---- Tier 1 (Arm C1): Verbatim / near-verbatim cycle escalation FSM ---- */
    if (c1_stage == 0) {
        if (c1_relapse_count > 0 &&
            (det.think_toks - c1_last_release_t) > cfg.c1_relapse_horizon) {
            c1_relapse_count = 0;
        }
        if (out.c1_score >= cfg.tau_c1) {
            c1_active_period  = valid_period;
            c1_stage1_elapsed = 0;
            c1_stage2_steps   = 0;
            /* Tier 1 takes precedence over any active Tier-2 nudge. */
            if (c2_stage == 1) {
                c2_stage     = 0;
                c2_nudge_rem = 0;
            }
            if (c1_relapse_count >= cfg.c1_max_stage1_episodes) {
                /* Relapsing cycle after prior Stage-1 release within horizon -> escalate to Stage 2. */
                c1_stage             = 2;
                ev.c1_stage2_entered = true;
            } else {
                c1_stage             = 1;
                ev.c1_stage1_entered = true;
            }
        }
    } else if (c1_stage == 1) {
        c1_active_period = valid_period;
        ++c1_stage1_elapsed;
        if (c1_stage1_elapsed >= cfg.c1_stage1_min_steps && out.c1_score < cfg.tau_c1_release) {
            /* Cycle broken cleanly during Stage 1; record release time for relapse tracking. */
            c1_stage          = 0;
            c1_active_period  = 0;
            c1_stage1_elapsed = 0;
            c1_last_release_t = det.think_toks;
            if (c1_relapse_count < UINT8_MAX) ++c1_relapse_count;
        } else if (c1_stage1_elapsed >= cfg.c1_stage1_window) {
            if (out.c1_score >= cfg.tau_c1) {
                /* Cycle persisted through Stage 1 -> escalate to Stage 2 soft `</think>` ramp. */
                c1_stage             = 2;
                c1_stage2_steps      = 0;
                ev.c1_stage2_entered = true;
            } else {
                c1_stage          = 0;
                c1_active_period  = 0;
                c1_stage1_elapsed = 0;
                c1_last_release_t = det.think_toks;
                if (c1_relapse_count < UINT8_MAX) ++c1_relapse_count;
            }
        }
    } else if (c1_stage == 2) {
        c1_active_period = valid_period;
        ++c1_stage2_steps;
    }

    /* ---- Tier 2 (Arm C2): Hesitation-density spiral FSM (disabled in LoopBreakerMode::C1) ---- */
    if (cfg.mode == LoopBreakerMode::On) {
        if (out.c2_score >= cfg.tau_c2) {
            ++c2_sustain_steps;
        } else {
            c2_sustain_steps = 0;
        }

        if (c2_stage == 0) {
            if (c2_cooldown_rem > 0) --c2_cooldown_rem;
            if (c1_stage == 0 && out.c2_score >= cfg.tau_c2) {
                if (cfg.c2_exit_enabled && c2_had_stage1 &&
                    c2_sustain_steps >= cfg.c2_exit_sustain_tokens) {
                    c2_stage             = 2;
                    c2_stage2_steps      = 0;
                    ev.c2_stage2_entered = true;
                } else if (c2_cooldown_rem == 0) {
                    c2_stage            = 1;
                    c2_had_stage1       = 1;
                    c2_nudge_rem        = cfg.c2_nudge_window;
                    ev.c2_nudge_entered = true;
                }
            }
        } else if (c2_stage == 1) {
            if (c2_nudge_rem > 0) --c2_nudge_rem;
            if (c2_nudge_rem == 0) {
                if (cfg.c2_exit_enabled && c2_sustain_steps >= cfg.c2_exit_sustain_tokens) {
                    c2_stage             = 2;
                    c2_stage2_steps      = 0;
                    ev.c2_stage2_entered = true;
                } else {
                    c2_stage        = 0;
                    c2_cooldown_rem = cfg.c2_retrigger_cooldown;
                }
            }
        } else if (c2_stage == 2) {
            if (!cfg.c2_exit_enabled) {
                c2_stage = 0;
            } else {
                ++c2_stage2_steps;
            }
        }
    }

    return ev;
}

uint32_t LoopBreakerSeqState::plan_row_biases(bool in_think_now, const ReasoningSpan& rspan,
                                              uint8_t close_matched, uint32_t spec_depth,
                                              const LoopBreakerVocab& vocab,
                                              const CpuLoopConfig& cfg,
                                              LoopBreakerBias* out_buf,
                                              uint32_t out_cap) const {
    if (!out_buf || out_cap == 0 || cfg.mode == LoopBreakerMode::Off) return 0;
    if (cfg.scope_think_only && !in_think_now) return 0;
    if (c1_stage == 0 && c2_stage == 0) return 0;

    const uint32_t cap = std::min<uint32_t>(out_cap, kMaxBiasesPerRow);
    uint32_t n = 0;

    auto emit_stage2_close_boost = [&](uint32_t steps_in_stage2) {
        if (!rspan.has_close_seq()) return;
        const int clen = rspan.effective_close_len();
        const int idx = (close_matched < static_cast<uint8_t>(clen))
                            ? static_cast<int>(close_matched)
                            : 0;
        const int32_t close_tok = rspan.effective_close_tok(idx);
        if (close_tok < 0) return;
        const float denom = static_cast<float>(std::max<uint32_t>(1u, cfg.stage2_ramp_tokens));
        const float prog  = std::clamp(
            static_cast<float>(steps_in_stage2 + spec_depth) / denom, 0.0f, 1.0f);
        const float boost = cfg.stage2_bias_start + prog * (cfg.stage2_bias_max - cfg.stage2_bias_start);
        append_unique_bias(out_buf, &n, cap, close_tok, boost);
    };

    /* ---- Tier 1 (C1) has priority when active ---- */
    if (c1_stage == 2) {
        emit_stage2_close_boost(c1_stage2_steps);
        /* Also apply a gentle penalty on the exact next cyclic token so a greedy cycle cannot
         * out-compete the early soft `</think>` ramp. */
        if (c1_active_period > 0 && det.think_toks >= c1_active_period) {
            const uint32_t p   = c1_active_period;
            const uint32_t lag = p - (spec_depth % p);
            const uint32_t tid = det.recent_token(lag);
            if (tid != UINT32_MAX && tid <= static_cast<uint32_t>(INT32_MAX)) {
                const int32_t tok = static_cast<int32_t>(tid);
                if (!is_close_seq_token(rspan, tok)) {
                    append_unique_bias(out_buf, &n, cap, tok, cfg.c1_next_tok_penalty);
                }
            }
        }
        return n;
    }

    if (c1_stage == 1) {
        const uint32_t pen_cap = std::min<uint32_t>(cap, kMaxCyclePenTokens);
        if (c1_active_period > 0 && det.think_toks >= c1_active_period) {
            const uint32_t p = c1_active_period;
            /* Strongest gentle escape nudge on the exact predicted next cyclic token. */
            const uint32_t next_lag = p - (spec_depth % p);
            const uint32_t next_tid = det.recent_token(next_lag);
            if (next_tid != UINT32_MAX && next_tid <= static_cast<uint32_t>(INT32_MAX)) {
                const int32_t tok = static_cast<int32_t>(next_tid);
                if (!is_close_seq_token(rspan, tok)) {
                    append_unique_bias(out_buf, &n, pen_cap, tok, cfg.c1_next_tok_penalty);
                }
            }
            /* Gentle anti-cycle bias on remaining unique tokens within the recent cycle span. */
            const uint32_t span_len = std::min<uint32_t>(p, 64u);
            for (uint32_t k = 1; k <= span_len && n < pen_cap; ++k) {
                const uint32_t tid = det.recent_token(k);
                if (tid == UINT32_MAX || tid > static_cast<uint32_t>(INT32_MAX)) continue;
                const int32_t tok = static_cast<int32_t>(tid);
                if (is_close_seq_token(rspan, tok)) continue;
                append_unique_bias(out_buf, &n, pen_cap, tok, cfg.c1_cycle_tok_penalty);
            }
        } else {
            /* rep6-driven phase-drifting loop with no single fixed lag: penalize recent unique toks. */
            const uint32_t span_len = std::min<uint32_t>(det.think_toks, 32u);
            for (uint32_t k = 1; k <= span_len && n < pen_cap; ++k) {
                const uint32_t tid = det.recent_token(k);
                if (tid == UINT32_MAX || tid > static_cast<uint32_t>(INT32_MAX)) continue;
                const int32_t tok = static_cast<int32_t>(tid);
                if (is_close_seq_token(rspan, tok)) continue;
                append_unique_bias(out_buf, &n, pen_cap, tok, cfg.c1_cycle_tok_penalty);
            }
        }
        return n;
    }

    /* ---- Tier 2 (C2): Gentle hesitation-restart nudge (or opt-in Stage-2 soft `</think>` ramp) ---- */
    if (cfg.mode == LoopBreakerMode::On) {
        if (c2_stage == 2 && cfg.c2_exit_enabled) {
            emit_stage2_close_boost(c2_stage2_steps);
        }
        if (c2_stage == 1 || (c2_stage == 2 && cfg.c2_exit_enabled)) {
            for (int32_t tok : vocab.c2_nudge_tokens) {
                if (n >= cap) break;
                if (tok < 0 || is_close_seq_token(rspan, tok)) continue;
                append_unique_bias(out_buf, &n, cap, tok, cfg.c2_nudge_penalty);
            }
        }
    }

    return n;
}

} /* namespace rad */
