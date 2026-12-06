/* grammar.cpp -- the GBNF grammar backend and the JSON Schema entry point onto it.
 */
#include "grammar.h"
#include "gbnf.h"
#include "word_scan.h"

#include <json-schema-to-grammar.h>
#include "util/json.h"

#include <algorithm>
#include <cstring>
#include <exception>
#include <list>
#include <map>
#include <mutex>
#include <new>
#include <unordered_map>

namespace rad {

int64_t grammar_mask_words(int64_t n_vocab) { return bitmask_words(n_vocab); }

/* Maximum schema nesting, in objects and arrays. The converter recurses once per level and names
 * each rule after its full path, so output grows with the square of the depth (a 72 KB schema
 * 3,000 levels deep gives 67 MB of grammar) and deeper ones exhaust the admitting thread's memory
 * or stack. At this depth a schema converts in tens of milliseconds to a couple of megabytes. */
static constexpr size_t kMaxSchemaDepth = 512;

/* Iterative, because the values it must catch are too deep to recurse over. */
static size_t json_depth(const Json& root) {
    std::vector<std::pair<const Json*, size_t>> todo{ { &root, 1 } };
    size_t deepest = 0;
    while (!todo.empty()) {
        const auto [j, d] = todo.back();
        todo.pop_back();
        if (!j->is_structured()) continue;
        deepest = std::max(deepest, d);
        for (const auto& c : *j) todo.push_back({ &c, d + 1 });
    }
    return deepest;
}

namespace {

/* Converted grammars by schema text. A client resends its schema on every request, and
 * conversion is the expensive half of what the compiled-program cache downstream cannot
 * save (it keys on grammar text). Capped like that cache because keys come from clients;
 * only successful conversions are kept, and conversion runs outside the lock. */
struct SchemaCache {
    struct Entry {
        std::string gbnf;
        uint64_t    used = 0;
    };
    std::mutex                       mu;
    std::map<std::string, Entry>     by_schema;
    uint64_t                         clock = 0;
    static constexpr size_t kMaxEntries = 32;
    static constexpr size_t kMaxBytes   = 64ull << 20;  /* schema text plus grammar text */

    bool find(const std::string& schema, std::string* out) {
        std::lock_guard<std::mutex> lk(mu);
        const auto it = by_schema.find(schema);
        if (it == by_schema.end()) return false;
        it->second.used = ++clock;
        *out = it->second.gbnf;
        return true;
    }
    void put(const std::string& schema, const std::string& gbnf) {
        std::lock_guard<std::mutex> lk(mu);
        by_schema[schema] = Entry{ gbnf, ++clock };
        for (;;) {
            size_t bytes = 0;
            auto   victim = by_schema.end();
            for (auto it = by_schema.begin(); it != by_schema.end(); ++it) {
                bytes += it->first.size() + it->second.gbnf.size();
                if (victim == by_schema.end() || it->second.used < victim->second.used)
                    victim = it;
            }
            if ((by_schema.size() <= kMaxEntries && bytes <= kMaxBytes) ||
                by_schema.size() <= 1)
                break;
            by_schema.erase(victim);
        }
    }
};

SchemaCache& schema_cache() {
    static SchemaCache c;
    return c;
}

}  /* namespace */

/* Uses the vendored converter, the only JSON Schema compiler in the tree; its hardening for
 * client data is in vendor/patches 0003 and 0004. Client schemas reach it from /v1/completions
 * (`json_schema`, `response_format`) through the server's grammar bridge; on
 * /v1/chat/completions the chat template compiles them instead. The converter throws; errors
 * are returned as statuses. */
int grammar_from_json_schema(const std::string& schema_json, const std::string& root,
                             std::string* out_gbnf, std::string* err) {
    if (!out_gbnf) return RAD_E_INVAL;
    /* The converter always names its top rule "root"; any other name is refused rather than
     * silently ignored. */
    if (!root.empty() && root != "root") {
        if (err) *err = "this converter always names the top rule 'root'";
        return RAD_E_UNSUPPORTED;
    }
    if (schema_cache().find(schema_json, out_gbnf)) return RAD_OK;
    try {
        /* A bounded read: this entry point takes any text, whether or not its caller parsed
         * it under bounds before. The depth bound fires during the read, before a nested tree
         * exists to be dumped or destroyed, either of which recurses once per level. */
        bool over = false, deep = false;
        const auto schema = Json::parse_bounded(schema_json, 1 << 20, (int)kMaxSchemaDepth,
                                                &over, &deep);
        if (deep) {
            if (err) *err = "the schema nests more than " + std::to_string(kMaxSchemaDepth) +
                            " levels deep";
            return RAD_E_INVAL;
        }
        if (over) {
            if (err) *err = "the schema carries more than 2^20 values";
            return RAD_E_INVAL;
        }
        if (schema.is_discarded()) {
            if (err) *err = "the schema is not valid JSON";
            return RAD_E_INVAL;
        }
        if (json_depth(schema) > kMaxSchemaDepth) {
            if (err) *err = "the schema nests more than " + std::to_string(kMaxSchemaDepth) +
                            " levels deep";
            return RAD_E_INVAL;
        }
        *out_gbnf = json_schema_to_grammar(schema);
    } catch (const std::exception& e) {
        if (err) *err = e.what();
        return RAD_E_INVAL;
    }
    if (out_gbnf->empty()) {
        if (err) *err = "the schema compiled to an empty grammar";
        return RAD_E_INVAL;
    }
    schema_cache().put(schema_json, *out_gbnf);
    return RAD_OK;
}

/* ================================================================== the GBNF backend */

namespace {

class GbnfBackend : public GrammarBackend {
public:
    explicit GbnfBackend(std::unique_ptr<GbnfGrammar> g) : g_(std::move(g)) {}

    int  accept_token(int32_t token) override { return g_->accept_token(token); }
    int  accept_str(const std::string& s, bool quiet = false) override {
        return g_->accept_str(s, quiet);
    }
    int  fill_mask(uint32_t* m, int64_t n) const override { return g_->fill_mask(m, n); }
    bool complete() const override { return g_->complete(); }
    bool constrains() const override { return !g_->awaiting_trigger(); }
    uint64_t masks_walked() const override { return g_->masks_walked(); }

    /* The state is a stack set and a carried UTF-8 partial, both copyable, so a rewind is a copy
     * whose cost does not depend on how far the window went. */
    bool can_speculate() const override { return true; }
    int  push_state() override {
        try {
            g_->push_state();
            return RAD_OK;
        } catch (const std::bad_alloc&) {
            return RAD_E_NOMEM;
        }
    }
    int  rollback() override   { return g_->rollback(); }

    bool can_clone() const override { return g_ != nullptr; }
    std::unique_ptr<GrammarBackend> clone() const override {
        if (!g_) return nullptr;
        return std::make_unique<GbnfBackend>(g_->clone());
    }

private:
    std::unique_ptr<GbnfGrammar> g_;
};

/* Cached per-(vocab fingerprint, close_str) DFA + glued-tail index for multi-token BPE `</think>`
 * deferral. Built once per model/close marker (<1 ms on 150k vocab via `memchr` pre-filter) so
 * every request probes only the small deduplicated set of distinct non-empty post-`</think>` tails
 * and masks inadmissible glued tokens in O(1) for every DFA state with zero GBNF mask walks. */
struct CloseTailIndex {
    uint64_t                                               vocab_fp = 0;
    int64_t                                                n_tokens = 0;
    std::string                                            close_str;
    std::shared_ptr<const WordScanner>                     scanner;
    std::vector<std::string>                               unique_tails;
    std::vector<std::vector<std::pair<int32_t, uint32_t>>> by_state;
};

std::shared_ptr<const CloseTailIndex> get_close_tail_index(const VocabView* vocab,
                                                           const std::string& close_str) {
    if (!vocab || close_str.empty() || vocab->n_tokens() <= 0) return nullptr;
    const uint64_t fp = gbnf_vocab_fingerprint(vocab);
    const int64_t n_tok = vocab->n_tokens();

    static std::mutex mu;
    static std::list<std::shared_ptr<const CloseTailIndex>> cache;
    static constexpr size_t kMaxEntries = 16;

    {
        std::lock_guard<std::mutex> lk(mu);
        for (auto it = cache.begin(); it != cache.end(); ++it) {
            if ((*it)->vocab_fp == fp && (*it)->n_tokens == n_tok && (*it)->close_str == close_str) {
                if (it != cache.begin()) cache.splice(cache.begin(), cache, it);
                return *it;
            }
        }
    }

    auto sc = std::make_shared<WordScanner>();
    std::string dummy_err;
    if (sc->build({ close_str }, &dummy_err) != RAD_OK || sc->empty()) return nullptr;

    auto idx = std::make_shared<CloseTailIndex>();
    idx->vocab_fp  = fp;
    idx->n_tokens  = n_tok;
    idx->close_str = close_str;
    idx->scanner   = sc;
    const uint32_t n_states = sc->num_states();
    idx->by_state.resize(n_states);

    const unsigned char last_ch = (unsigned char)close_str.back();
    const uint64_t clen_bytes   = (uint64_t)close_str.size();
    std::unordered_map<std::string, uint32_t> tail_to_id;

    for (int32_t tok = 0; tok < (int32_t)n_tok; ++tok) {
        if (vocab->is_eog(tok)) continue;
        const std::string& piece = vocab->token_piece(tok);
        if (piece.empty() || !std::memchr(piece.data(), last_ch, piece.size())) continue;
        for (uint32_t s = 0; s < n_states; ++s) {
            /* Start virtual stream offset at clen_bytes so `off - out_len` never underflows even
             * when a match completes on byte 0 of `piece` from a non-zero partial state `s`. */
            WordScanner::State st{ s, clen_bytes };
            const uint64_t match_start = sc->feed(st, piece.data(), piece.size());
            if (match_start == WordScanner::npos) continue;
            const uint64_t match_end = match_start + clen_bytes;
            const size_t tail_off    =
                match_end > clen_bytes ? (size_t)(match_end - clen_bytes) : 0;
            if (tail_off >= piece.size()) continue;
            std::string tail = piece.substr(tail_off);
            auto ins = tail_to_id.emplace(tail, (uint32_t)idx->unique_tails.size());
            if (ins.second) idx->unique_tails.push_back(std::move(tail));
            idx->by_state[s].emplace_back(tok, ins.first->second);
        }
    }

    {
        std::lock_guard<std::mutex> lk(mu);
        for (auto it = cache.begin(); it != cache.end(); ++it) {
            if ((*it)->vocab_fp == fp && (*it)->n_tokens == n_tok && (*it)->close_str == close_str) {
                if (it != cache.begin()) cache.splice(cache.begin(), cache, it);
                return *it;
            }
        }
        cache.push_front(idx);
        if (cache.size() > kMaxEntries) cache.pop_back();
    }
    return idx;
}

/* Exact reset-on-mismatch UTF-8 codepoint trie matching `chatfmt.cpp::until_pattern({close_core,
 * breaks...})`. Unlike Aho-Corasick (`WordScanner`), `until_pattern` has NO failure transitions:
 * any mismatching codepoint `cp` from a non-root trie state `node > 0` consumes `prefix + cp`
 * atomically and resets directly to root `0` (so `<<tool_call>\n`, `</t<tool_call>\n`, and
 * `<tool_call><tool_call>\n` swallow the second `<` identically to eager `reasoning_expr`). */
class UntilTrieScanner {
public:
    enum class HitKind : uint8_t { None = 0, Break = 1, Close = 2 };

    struct State {
        uint32_t    node = 0;
        uint64_t    off  = 0;
        PartialUtf8 partial{};
    };

    struct Hit {
        HitKind  kind  = HitKind::None;
        uint64_t start = WordScanner::npos;
    };

    bool build(const std::string& close_core, const std::vector<std::string>& breaks) {
        nodes_.clear();
        nodes_.emplace_back();
        max_len_ = 0;
        auto add_word = [&](const std::string& w, HitKind k) -> bool {
            if (w.empty()) return false;
            uint32_t cur = 0;
            uint32_t bytes = 0;
            size_t i = 0;
            while (i < w.size()) {
                const uint8_t b = (uint8_t)w[i];
                uint32_t cp = b;
                size_t n = 1;
                if (b < 0x80u)                       { cp = b; n = 1; }
                else if (b >= 0xC2u && b <= 0xDFu)   { cp = b & 0x1Fu; n = 2; }
                else if (b >= 0xE0u && b <= 0xEFu)   { cp = b & 0x0Fu; n = 3; }
                else if (b >= 0xF0u && b <= 0xF4u)   { cp = b & 0x07u; n = 4; }
                else return false;
                if (i + n > w.size()) return false;
                for (size_t j = 1; j < n; ++j) {
                    const uint8_t cb = (uint8_t)w[i + j];
                    if ((cb & 0xC0u) != 0x80u) return false;
                    cp = (cp << 6) | (cb & 0x3Fu);
                    if (!utf8_step_ok(cp, (int)(n - 1 - j))) return false;
                }
                i += n;
                bytes += (uint32_t)n;
                uint32_t next = 0;
                for (const auto& kv : nodes_[cur].kids) {
                    if (kv.first == cp) { next = kv.second; break; }
                }
                if (next == 0) {
                    next = (uint32_t)nodes_.size();
                    nodes_.emplace_back();
                    nodes_[next].depth_bytes = bytes;
                    nodes_[cur].kids.emplace_back(cp, next);
                }
                cur = next;
            }
            if (nodes_[cur].kind == k) return true;
            if (nodes_[cur].kind != HitKind::None) return false;
            nodes_[cur].kind = k;
            if (bytes > max_len_) max_len_ = bytes;
            return true;
        };
        if (!close_core.empty() && !add_word(close_core, HitKind::Close)) return false;
        for (const std::string& b : breaks) {
            if (!add_word(b, HitKind::Break)) return false;
        }
        /* Reject overlapping prefix delimiters so every match is unambiguous. */
        for (const Node& nd : nodes_) {
            if (nd.kind != HitKind::None && !nd.kids.empty()) return false;
        }
        return max_len_ > 0;
    }

    uint32_t max_len() const { return max_len_; }

    Hit feed(State& st, const char* p, size_t n) const {
        for (size_t i = 0; i < n; ++i) {
            const uint8_t b = (uint8_t)p[i];
            ++st.off;
            uint32_t cp = 0;
            if (st.partial.n_remain > 0) {
                if ((b & 0xC0u) == 0x80u) {
                    const uint32_t next_val = (st.partial.value << 6) | (b & 0x3Fu);
                    const int next_rem = st.partial.n_remain - 1;
                    if (!utf8_step_ok(next_val, next_rem)) {
                        st.partial = PartialUtf8{};
                        st.node = 0;
                        continue;
                    }
                    if (next_rem > 0) {
                        st.partial.value    = next_val;
                        st.partial.n_remain = next_rem;
                        continue;
                    }
                    cp = next_val;
                    st.partial = PartialUtf8{};
                } else {
                    st.partial = PartialUtf8{};
                    st.node = 0;
                    if (b < 0x80u) {
                        cp = b;
                    } else if (b >= 0xC2u && b <= 0xDFu) {
                        st.partial = PartialUtf8{ b & 0x1Fu, 1 };
                        continue;
                    } else if (b >= 0xE0u && b <= 0xEFu) {
                        st.partial = PartialUtf8{ b & 0x0Fu, 2 };
                        continue;
                    } else if (b >= 0xF0u && b <= 0xF4u) {
                        st.partial = PartialUtf8{ b & 0x07u, 3 };
                        continue;
                    } else {
                        continue;
                    }
                }
            } else {
                if (b < 0x80u) {
                    cp = b;
                } else if (b >= 0xC2u && b <= 0xDFu) {
                    st.partial = PartialUtf8{ b & 0x1Fu, 1 };
                    continue;
                } else if (b >= 0xE0u && b <= 0xEFu) {
                    st.partial = PartialUtf8{ b & 0x0Fu, 2 };
                    continue;
                } else if (b >= 0xF0u && b <= 0xF4u) {
                    st.partial = PartialUtf8{ b & 0x07u, 3 };
                    continue;
                } else {
                    st.node = 0;
                    continue;
                }
            }
            uint32_t next = 0;
            for (const auto& kv : nodes_[st.node].kids) {
                if (kv.first == cp) { next = kv.second; break; }
            }
            if (next != 0) {
                st.node = next;
                const HitKind hk = nodes_[st.node].kind;
                if (hk != HitKind::None) {
                    return Hit{ hk, st.off - (uint64_t)nodes_[st.node].depth_bytes };
                }
            } else {
                /* Exact `until_pattern` reset-on-mismatch: consume `prefix + cp` and reset to 0. */
                st.node = 0;
            }
        }
        return Hit{};
    }

private:
    /* Mirror `gbnf.cpp::utf8_step_ok`: rejects overlong 3/4-byte forms, surrogates, >U+10FFFF. */
    static bool utf8_step_ok(uint32_t value, int n_remain_after) {
        if (n_remain_after == 2) return value >= 0x10u && value <= 0x10Fu;
        if (n_remain_after == 1) return value >= 0x20u && (value < 0x360u || value > 0x37Fu);
        return true;
    }

    struct Node {
        std::vector<std::pair<uint32_t, uint32_t>> kids;
        uint32_t depth_bytes = 0;
        HitKind  kind        = HitKind::None;
    };
    std::vector<Node> nodes_;
    uint32_t          max_len_ = 0;
};

/* Lossless <think>-deferred reasoner grammar wrapper (inspired by SGLang
 * `sgl-project/sglang`, `reasoner_grammar_backend.py`; clean-room C++ implementation).
 *
 * While inside `<think>...</think>`, `deferring_think()` is true (causing `Sampler::build_step()`
 * to suppress EOG in O(1) whenever `!complete()`) and `fill_mask()` performs zero GBNF walks.
 * - Single-token (`close_len == 1`, dedicated special `</think>`): matches strictly on
 *   `ReasoningCount` (`token == span_.close`); `constrains()` is always false during `<think>`
 *   so literal `</think>` prose never triggers prematurely.
 * - Multi-token BPE (`close_len > 1`): tracks the byte stream via `WordScanner` and uses the
 *   cached per-`(vocab, close_str)` `CloseTailIndex` to ban every vocabulary token whose glued
 *   post-`</think>` tail is rejected by `inner_` for the current DFA state `scan_.s` (in O(1),
 *   zero GBNF walks), while replaying any accepted glued tail into `inner_->accept_str()` on
 *   activation with full lazy-push speculative `rollback()` safety.
 * - Optional `breaks` (e.g. `<tool_call>\n` under `tool_choice: "required"`): mirrors eager
 *   `reasoning_expr`'s exact two-branch semantics (`Branch U` unclosed break via `UntilTrieScanner`
 *   matching `until_pattern({close_core, breaks...})` + `Branch C` closed `</think>` into
 *   `tool-call`). While inside `<think>`, `inner_` stays pristine at root with zero GBNF mask
 *   walks; ONLY if a break marker actually matches before `</think>` does it lazily clone
 *   `inner_` into `break_inner_` to track `Branch U` in parallel with `Branch C` (lifting EOG
 *   suppression as soon as `break_inner_->complete()`, discarding `break_inner_` cleanly if the
 *   break was mere prose inside `<think>`, and even preserving exact dual-branch union if
 *   `</think>` appears inside an unclosed tool argument string).
 * - Thread-safety precondition: each `DeferredThinkGrammar` instance is owned and driven
 *   single-threaded by the scheduler/sampler for one request (`fill_mask()` may transiently probe
 *   `mutable break_inner_` via `push_state()`/`accept_token()`/`rollback()`). */
class DeferredThinkGrammar final : public GrammarBackend {
public:
    DeferredThinkGrammar(std::unique_ptr<GrammarBackend> inner, const ReasoningSpan& span,
                         int64_t n_vocab, bool start_active, const VocabView* vocab,
                         std::vector<std::string> breaks = {})
        : inner_(std::move(inner)), span_(span), vocab_(vocab), n_vocab_(n_vocab) {
        if (vocab_) {
            n_vocab_ = (n_vocab_ > 0) ? std::min<int64_t>(n_vocab_, vocab_->n_tokens())
                                      : vocab_->n_tokens();
        }
        const int clen = span_.effective_close_len();
        /* Start active immediately if deferral is disabled, cannot close, inner is lazy
         * (`!constrains()`), a multi-token close lacks the vocabulary needed for exact
         * byte-stream / glued-tail handling, or reasoning breaks lack vocab/speculate/clone. */
        if (start_active || !span_.has_close_seq() || !span_.starts_open || !inner_->constrains() ||
            (clen > 1 && !vocab_) ||
            (!breaks.empty() && (!vocab_ || !inner_->can_speculate() || !inner_->can_clone()))) {
            active_ = true;
            rc_.st = ReasoningCount::Done;
            return;
        }
        active_ = false;
        rc_.start(span_, /*allow_multitoken=*/true);

        std::string close_str;
        if (vocab_ && (clen > 1 || !breaks.empty())) {
            for (int i = 0; i < clen; ++i) {
                const int32_t tid = span_.effective_close_tok(i);
                if (tid < 0 || tid >= vocab_->n_tokens()) {
                    active_ = true;
                    rc_.st = ReasoningCount::Done;
                    return;
                }
                close_str += vocab_->token_piece(tid);
            }
        }

        if (!breaks.empty()) {
            if (close_str.empty()) {
                active_ = true;
                rc_.st = ReasoningCount::Done;
                return;
            }
            auto bsc = std::make_shared<UntilTrieScanner>();
            if (!bsc->build(close_str, breaks)) {
                active_ = true;
                rc_.st = ReasoningCount::Done;
                return;
            }
            break_scanner_ = std::move(bsc);
        }

        /* Single-token special `</think>` closes strictly on `ReasoningCount` (`span_.close`). */
        if (clen <= 1) return;

        /* Multi-token BPE `</think>`: build exact per-DFA-state glued-tail ban lists. */
        index_ = get_close_tail_index(vocab_, close_str);
        if (!index_) {
            active_ = true;
            rc_.st = ReasoningCount::Done;
            break_scanner_.reset();
            return;
        }
        if (!index_->unique_tails.empty()) {
            if (!inner_->can_speculate()) {
                /* Cannot safely probe glued tails without push_state/rollback; activate eagerly. */
                active_ = true;
                rc_.st = ReasoningCount::Done;
                index_.reset();
                break_scanner_.reset();
                return;
            }
            std::vector<uint8_t> tail_banned(index_->unique_tails.size(), 0);
            for (size_t ti = 0; ti < index_->unique_tails.size(); ++ti) {
                if (inner_->push_state() == RAD_OK) {
                    const int pst = inner_->accept_str(index_->unique_tails[ti], /*quiet=*/true);
                    (void)inner_->rollback();
                    if (pst < 0) tail_banned[ti] = 1;
                } else {
                    tail_banned[ti] = 1;
                }
            }
            banned_by_state_.resize(index_->by_state.size());
            for (size_t s = 0; s < index_->by_state.size(); ++s) {
                for (const auto& [tok, ti] : index_->by_state[s]) {
                    if (tail_banned[ti]) banned_by_state_[s].push_back(tok);
                }
            }
        }
    }

    int accept_token(int32_t token) override {
        if (fatal_status_ < 0) return fatal_status_;
        if (token < 0 || (n_vocab_ > 0 && token >= n_vocab_) ||
            (vocab_ && token >= vocab_->n_tokens())) {
            return RAD_E_INVAL;
        }
        /* EOG acceptance is strictly read-only whenever we manage dormant/dual/dead state
         * (never mutating or killing an incomplete sibling branch). Active single-branch calls
         * delegate straight to `inner_->accept_token()` so direct `make_deferred_think_grammar()`
         * fallbacks wrapping an untriggered lazy backend keep `inner_`'s exact EOG semantics. */
        if (vocab_ && vocab_->is_eog(token) &&
            (!active_ || break_active_alive_ || !inner_alive_)) {
            return complete() ? RAD_OK : RAD_E_STATE;
        }

        try {
            if (!active_) {
                rc_.push(span_, token);

                bool        close_matched = false;
                uint64_t    close_start   = WordScanner::npos;
                std::string close_tail;
                if (index_ && vocab_) {
                    const std::string& piece = vocab_->token_piece(token);
                    const uint64_t piece_start = scan_.off;
                    const uint64_t start = index_->scanner->feed(scan_, piece.data(), piece.size());
                    if (start != WordScanner::npos) {
                        close_matched = true;
                        close_start   = start;
                        const uint64_t match_end = start + (uint64_t)index_->scanner->max_len();
                        const size_t   tail_off  =
                            match_end > piece_start ? (size_t)(match_end - piece_start) : 0;
                        if (tail_off < piece.size()) close_tail = piece.substr(tail_off);
                    }
                } else {
                    close_matched = (rc_.st == ReasoningCount::Done);
                }

                /* Track direct reasoning-break branch (`Branch U`) via exact reset-on-mismatch
                 * `UntilTrieScanner`, keeping `inner_` pristine at root until `</think>`. */
                if (break_scanner_ && vocab_) {
                    const std::string& piece = vocab_->token_piece(token);
                    if (break_state_ == BreakState::Watching) {
                        const uint64_t piece_start = break_scan_.off;
                        const UntilTrieScanner::Hit hit =
                            break_scanner_->feed(break_scan_, piece.data(), piece.size());
                        if (hit.kind == UntilTrieScanner::HitKind::Close) {
                            /* `close_core` matched in `until_pattern({close_core, breaks...})`
                             * before any break -> `Branch U` cannot enter `tool-call`. */
                            break_state_ = BreakState::Dead;
                            break_tail_.clear();
                            break_tail_off_ = break_scan_.off;
                        } else if (hit.kind == UntilTrieScanner::HitKind::Break &&
                                   (!close_matched || (index_ && hit.start < close_start))) {
                            const uint64_t bstart = hit.start;
                            std::string replay;
                            if (bstart < piece_start) {
                                if (bstart >= break_tail_off_) {
                                    const size_t off = (size_t)(bstart - break_tail_off_);
                                    if (off < break_tail_.size()) replay.append(break_tail_, off);
                                }
                                replay.append(piece);
                            } else {
                                const size_t off = (size_t)(bstart - piece_start);
                                if (off < piece.size()) replay.append(piece, off);
                            }
                            break_tail_.clear();
                            break_tail_off_ = break_scan_.off;
                            break_inner_ = inner_->clone();
                            if (!break_inner_) return fail_fatal(RAD_E_NOMEM);
                            const int bst = break_inner_->accept_str(replay, /*quiet=*/true);
                            if (bst == RAD_OK) {
                                break_state_ = BreakState::Alive;
                            } else if (is_fatal_status(bst)) {
                                break_inner_.reset(); /* Watching => null at all prior snapshots */
                                return fail_fatal(bst);
                            } else {
                                break_state_ = BreakState::Dead;
                                break_inner_.reset(); /* Watching => null at all prior snapshots */
                            }
                        } else if (!close_matched) {
                            const size_t keep = break_scanner_->max_len() > 1
                                                    ? (size_t)(break_scanner_->max_len() - 1)
                                                    : 0;
                            if (keep > 0) {
                                break_tail_.append(piece);
                                if (break_tail_.size() > keep) {
                                    break_tail_.erase(0, break_tail_.size() - keep);
                                }
                                break_tail_off_ = break_scan_.off - (uint64_t)break_tail_.size();
                            }
                        }
                    } else if (break_state_ == BreakState::Alive) {
                        const int bp = ensure_break_pushed();
                        if (bp < 0) return fail_fatal(bp);
                        const int bst = break_inner_->accept_token(token);
                        if (is_fatal_status(bst)) return fail_fatal(bst);
                        if (bst < 0) {
                            break_state_ = BreakState::Dead;
                            if (saved_.empty()) break_inner_.reset();
                        }
                    }
                }

                if (!close_matched) return RAD_OK;

                active_             = true;
                rc_.st              = ReasoningCount::Done;
                break_active_alive_ = (break_state_ == BreakState::Alive && break_inner_ != nullptr);
                inner_alive_        = true;
                if (!close_tail.empty()) {
                    const int ip = ensure_inner_pushed();
                    if (ip < 0) return fail_fatal(ip);
                    const int ist = inner_->accept_str(
                        close_tail, /*quiet=*/!saved_.empty() || break_active_alive_);
                    if (is_fatal_status(ist)) return fail_fatal(ist);
                    if (ist < 0) {
                        inner_alive_ = false;
                        if (break_active_alive_) return RAD_OK;
                        return ist;
                    }
                }
                return RAD_OK;
            }

            if (!break_active_alive_) {
                if (!inner_alive_) return RAD_E_STATE;
                const int ip = ensure_inner_pushed();
                if (ip < 0) return fail_fatal(ip);
                const int ist = inner_->accept_token(token);
                if (is_fatal_status(ist)) return fail_fatal(ist);
                return ist;
            }

            bool ran_inner = false, ran_break = false;
            int ist = RAD_E_STATE, bst = RAD_E_STATE;
            if (inner_alive_) {
                ran_inner = true;
                const int ip = ensure_inner_pushed();
                if (ip < 0) return fail_fatal(ip);
                ist = inner_->accept_token(token);
                if (is_fatal_status(ist)) return fail_fatal(ist);
                if (ist < 0) inner_alive_ = false;
            }
            if (break_active_alive_) {
                ran_break = true;
                const int bp = ensure_break_pushed();
                if (bp < 0) return fail_fatal(bp);
                bst = break_inner_->accept_token(token);
                if (is_fatal_status(bst)) return fail_fatal(bst);
                if (bst < 0) {
                    break_active_alive_ = false;
                    if (saved_.empty()) break_inner_.reset();
                }
            }
            if (inner_alive_ || break_active_alive_) return RAD_OK;
            if (ran_inner) return ist;
            if (ran_break) return bst;
            return RAD_E_STATE;
        } catch (const std::bad_alloc&) {
            return fail_fatal(RAD_E_NOMEM);
        }
    }

    int accept_str(const std::string& s, bool quiet = false) override {
        if (fatal_status_ < 0) return fatal_status_;
        if (!active_) return RAD_E_UNSUPPORTED;
        try {
            if (!break_active_alive_) {
                if (!inner_alive_) return RAD_E_STATE;
                const int ip = ensure_inner_pushed();
                if (ip < 0) return fail_fatal(ip);
                const int ist = inner_->accept_str(s, quiet);
                if (is_fatal_status(ist)) return fail_fatal(ist);
                return ist;
            }
            const bool dual = inner_alive_ && break_active_alive_;
            bool ran_inner = false, ran_break = false;
            int ist = RAD_E_STATE, bst = RAD_E_STATE;
            if (inner_alive_) {
                ran_inner = true;
                const int ip = ensure_inner_pushed();
                if (ip < 0) return fail_fatal(ip);
                ist = inner_->accept_str(s, dual ? true : quiet);
                if (is_fatal_status(ist)) return fail_fatal(ist);
                if (ist < 0) inner_alive_ = false;
            }
            if (break_active_alive_) {
                ran_break = true;
                const int bp = ensure_break_pushed();
                if (bp < 0) return fail_fatal(bp);
                bst = break_inner_->accept_str(s, dual ? true : quiet);
                if (is_fatal_status(bst)) return fail_fatal(bst);
                if (bst < 0) {
                    break_active_alive_ = false;
                    if (saved_.empty()) break_inner_.reset();
                }
            }
            if (inner_alive_ || break_active_alive_) return RAD_OK;
            if (ran_inner) return ist;
            if (ran_break) return bst;
            return RAD_E_STATE;
        } catch (const std::bad_alloc&) {
            return fail_fatal(RAD_E_NOMEM);
        }
    }

    int fill_mask(uint32_t* bitmask, int64_t n_words) const override {
        if (fatal_status_ < 0) return fatal_status_;
        try {
            if (!active_) {
                if (!bitmask) return RAD_E_INVAL;
                if (n_words < 0 || (n_vocab_ > 0 && n_words < bitmask_words(n_vocab_)))
                    return RAD_E_SHAPE;
                if (n_vocab_ > 0) {
                    const int64_t used = bitmask_words(n_vocab_);
                    std::fill(bitmask, bitmask + used, 0xFFFFFFFFu);
                    if (const int rem = (int)(n_vocab_ & 31))
                        bitmask[used - 1] = (1u << rem) - 1u;
                    if (n_words > used) std::fill(bitmask + used, bitmask + n_words, 0u);
                } else if (n_words > 0) {
                    std::fill(bitmask, bitmask + n_words, 0xFFFFFFFFu);
                }
                if (banning_glued_tail()) {
                    const bool probe_break = (break_state_ == BreakState::Alive && break_inner_ &&
                                              break_inner_->can_speculate());
                    for (int32_t id : banned_by_state_[scan_.s]) {
                        if (id < 0 || (n_vocab_ > 0 && id >= n_vocab_) || (id >> 5) >= n_words)
                            continue;
                        if (probe_break) {
                            const int ps = break_inner_->push_state();
                            if (is_fatal_status(ps)) return ps;
                            if (ps == RAD_OK) {
                                struct RollbackGuard {
                                    GrammarBackend* g;
                                    ~RollbackGuard() { (void)g->rollback(); }
                                } rg{ break_inner_.get() };
                                const int ast = break_inner_->accept_token(id);
                                if (is_fatal_status(ast)) return ast;
                                if (ast == RAD_OK) continue;
                            }
                        }
                        bitmask[id >> 5] &= ~(1u << (uint32_t)(id & 31));
                    }
                }
                return RAD_OK;
            }
            if (!break_active_alive_) {
                if (!inner_alive_) return RAD_E_STATE;
                return inner_->fill_mask(bitmask, n_words);
            }
            if (!inner_alive_) return break_inner_->fill_mask(bitmask, n_words);
            if (!bitmask) return RAD_E_INVAL;
            if (n_words < 0) return RAD_E_SHAPE;
            const int is = inner_->fill_mask(bitmask, n_words);
            if (is_fatal_status(is)) return is;
            std::vector<uint32_t> tmp((size_t)n_words, 0u);
            const int bs = break_inner_->fill_mask(tmp.data(), n_words);
            if (is_fatal_status(bs)) return bs;
            if (is >= 0 && bs >= 0) {
                for (int64_t w = 0; w < n_words; ++w) bitmask[w] |= tmp[(size_t)w];
                return RAD_OK;
            }
            if (is >= 0) return RAD_OK;
            if (bs >= 0) {
                if (n_words > 0)
                    std::memcpy(bitmask, tmp.data(), (size_t)n_words * sizeof(uint32_t));
                return RAD_OK;
            }
            return RAD_E_STATE;
        } catch (const std::bad_alloc&) {
            return RAD_E_NOMEM;
        }
    }

    bool complete() const override {
        if (fatal_status_ < 0) return false;
        if (active_) {
            return (inner_alive_ && inner_->complete()) ||
                   (break_active_alive_ && break_inner_ && break_inner_->complete());
        }
        return break_state_ == BreakState::Alive && break_inner_ && break_inner_->complete();
    }
    bool constrains() const override {
        if (fatal_status_ < 0) return true;
        if (active_) {
            /* Dead active grammar MUST keep `constrains() == true` so `Sampler::build_step()`
             * calls `fill_mask()`, receives `RAD_E_STATE`, and fails the request cleanly rather
             * than letting generation continue unconstrained. */
            if (!inner_alive_ && !break_active_alive_) return true;
            return (inner_alive_ && inner_->constrains()) ||
                   (break_active_alive_ && break_inner_ && break_inner_->constrains());
        }
        return banning_glued_tail();
    }
    bool     deferring_think() const override { return fatal_status_ >= 0 && !active_; }
    /* `break_inner_` is a clone of `inner_` sharing the same `GbnfProgram` counter, so
     * `inner_->masks_walked()` already reflects any walks performed by either branch. */
    uint64_t masks_walked() const override { return inner_->masks_walked(); }
    bool     can_speculate() const override { return inner_->can_speculate(); }

    int push_state() override {
        if (!inner_->can_speculate()) return RAD_E_UNSUPPORTED;
        try {
            saved_.push_back(Snapshot{ fatal_status_, active_, inner_alive_, break_active_alive_,
                                       rc_, scan_, break_scan_, break_tail_, break_tail_off_,
                                       break_state_, /*had_break_inner=*/break_inner_ != nullptr,
                                       /*inner_pushed=*/false, /*break_pushed=*/false });
            return RAD_OK;
        } catch (const std::bad_alloc&) {
            return RAD_E_NOMEM;
        }
    }

    int rollback() override {
        if (saved_.empty()) return RAD_E_STATE;
        Snapshot s = std::move(saved_.back());
        saved_.pop_back();
        int st = RAD_OK;
        if (s.inner_pushed) st = inner_->rollback();
        if (s.break_pushed) {
            const int bst = break_inner_ ? break_inner_->rollback() : RAD_E_STATE;
            if (st == RAD_OK) st = bst;
        } else if (!s.had_break_inner) {
            break_inner_.reset();
        }
        fatal_status_       = s.fatal_status;
        active_             = s.active;
        inner_alive_        = s.inner_alive;
        break_active_alive_ = s.break_active_alive;
        rc_                 = s.rc;
        scan_               = s.scan;
        break_scan_         = s.break_scan;
        break_tail_         = std::move(s.break_tail);
        break_tail_off_     = s.break_tail_off;
        break_state_        = s.break_state;
        /* If we unwound to committed state and the break branch is dead/idle, free its handle. */
        if (saved_.empty() &&
            ((!active_ && break_state_ != BreakState::Alive) ||
             (active_ && !break_active_alive_))) {
            break_inner_.reset();
        }
        return st;
    }

private:
    enum class BreakState : uint8_t { Watching = 0, Alive = 1, Dead = 2 };

    static bool is_fatal_status(int st) { return st < 0 && st != RAD_E_STATE; }

    /* Poison the wrapper on fatal accept errors (`RAD_E_FULL`, `RAD_E_NOMEM`, etc.) so the next
     * `Sampler::build_step()` sees `constrains() == true` and fails the request cleanly rather
     * than continuing with a desynchronized or half-union mask (rewound cleanly by `rollback()`
     * when hit on a speculative draft branch). */
    int fail_fatal(int st) {
        fatal_status_       = st;
        active_             = true;
        inner_alive_        = false;
        break_active_alive_ = false;
        break_state_        = BreakState::Dead;
        if (saved_.empty()) break_inner_.reset();
        return st;
    }

    /* Materialize lazy `inner_` snapshots for every trailing unpushed frame in `saved_`: all
     * contiguous frames at the top with `!inner_pushed` were captured at the exact same current
     * `inner_` state (no mutation occurred since the earliest of them), so pushing once per frame
     * gives every nesting depth >= 2 its own dedicated snapshot on `inner_`'s undo stack and stays
     * rollback-safe even if a mid-loop `push_state()` fails with `RAD_E_NOMEM`. */
    int ensure_inner_pushed() {
        size_t first = saved_.size();
        while (first > 0 && !saved_[first - 1].inner_pushed) --first;
        for (size_t i = first; i < saved_.size(); ++i) {
            const int ps = inner_->push_state();
            if (ps < 0) return ps;
            saved_[i].inner_pushed = true;
        }
        return RAD_OK;
    }

    /* Same invariant for `break_inner_`, stopping at the newest ancestor that predated
     * `break_inner_` creation (`!had_break_inner`) because rolling back to that frame resets
     * `break_inner_` rather than rolling it back. */
    int ensure_break_pushed() {
        if (!break_inner_) return RAD_E_STATE;
        size_t first = saved_.size();
        while (first > 0 && saved_[first - 1].had_break_inner &&
               !saved_[first - 1].break_pushed) {
            --first;
        }
        for (size_t i = first; i < saved_.size(); ++i) {
            const int ps = break_inner_->push_state();
            if (ps < 0) return ps;
            saved_[i].break_pushed = true;
        }
        return RAD_OK;
    }

    bool banning_glued_tail() const {
        return !active_ && scan_.s < banned_by_state_.size() && !banned_by_state_[scan_.s].empty();
    }

    struct Snapshot {
        int                     fatal_status       = RAD_OK;
        bool                    active             = false;
        bool                    inner_alive        = true;
        bool                    break_active_alive = false;
        ReasoningCount          rc{};
        WordScanner::State      scan{};
        UntilTrieScanner::State break_scan{};
        std::string             break_tail;
        uint64_t                break_tail_off     = 0;
        BreakState              break_state        = BreakState::Watching;
        bool                    had_break_inner    = false;
        bool                    inner_pushed       = false;
        bool                    break_pushed       = false;
    };

    std::unique_ptr<GrammarBackend>          inner_;
    mutable std::unique_ptr<GrammarBackend>  break_inner_; /* single-threaded per-request owner */
    ReasoningSpan                            span_;
    const VocabView*                         vocab_              = nullptr;
    int64_t                                  n_vocab_            = 0;
    ReasoningCount                           rc_{};
    std::shared_ptr<const CloseTailIndex>    index_;
    WordScanner::State                       scan_{};
    std::vector<std::vector<int32_t>>        banned_by_state_;
    std::shared_ptr<const UntilTrieScanner>  break_scanner_;
    UntilTrieScanner::State                  break_scan_{};
    std::string                              break_tail_;
    uint64_t                                 break_tail_off_     = 0;
    BreakState                               break_state_        = BreakState::Watching;
    int                                      fatal_status_       = RAD_OK;
    bool                                     active_             = false;
    bool                                     inner_alive_        = true;
    bool                                     break_active_alive_ = false;
    std::vector<Snapshot>                    saved_;
};

int gbnf_ctor(const GrammarSpec& spec, const VocabView& vocab,
              std::unique_ptr<GrammarBackend>* out, std::string* err) {
    std::string text = spec.text;

    /* A JSON Schema is compiled to GBNF and run on the same machine, not a second backend. */
    if (spec.kind == GrammarKind::JsonSchema) {
        std::string gbnf;
        const int st = grammar_from_json_schema(spec.text, spec.root, &gbnf, err);
        if (st < 0) return st;
        text = std::move(gbnf);
    }

    std::unique_ptr<GbnfGrammar> g;
    const int st = GbnfGrammar::create(text, spec.root.empty() ? "root" : spec.root, &vocab,
                                       spec.lazy, spec.trigger_words, spec.trigger_tokens,
                                       &g, err);
    if (st < 0) return st;

    if (!spec.prefix.empty()) {
        const int ps = g->accept_str(spec.prefix);
        if (ps < 0) {
            /* The grammar rejects the generation prompt; masking from here would use a state
             * that does not describe this request, so refuse. */
            if (err) *err = "the grammar does not admit this template's generation prompt, so it "
                            "cannot be positioned at the start of the reply";
            return ps;
        }
    }

    std::unique_ptr<GrammarBackend> backend = std::make_unique<GbnfBackend>(std::move(g));
    if (spec.defer_think && !spec.lazy && !spec.think_start_active &&
        spec.think_span.has_close_seq() && spec.think_span.starts_open) {
        backend = std::make_unique<DeferredThinkGrammar>(std::move(backend), spec.think_span,
                                                         vocab.n_tokens(), /*start_active=*/false,
                                                         &vocab, spec.think_breaks);
    }
    *out = std::move(backend);
    return RAD_OK;
}

}  /* namespace */

std::unique_ptr<GrammarBackend> make_deferred_think_grammar(
    std::unique_ptr<GrammarBackend> inner, const ReasoningSpan& span,
    int64_t n_vocab, bool start_active, const VocabView* vocab,
    std::vector<std::string> breaks) {
    if (!inner) return nullptr;
    return std::make_unique<DeferredThinkGrammar>(std::move(inner), span, n_vocab, start_active,
                                                  vocab, std::move(breaks));
}

int grammar_create(const GrammarSpec& spec, const VocabView& vocab,
                   std::unique_ptr<GrammarBackend>* out, std::string* err) {
    if (!out) return RAD_E_INVAL;
    if (spec.text.empty()) {
        if (err) *err = "empty grammar";
        return RAD_E_INVAL;
    }

    /* The compiler returns its own failures as statuses; only bad_alloc can escape. This runs on
     * the admission and scheduler threads, where an escaping exception would end every request. */
    try {
        return gbnf_ctor(spec, vocab, out, err);
    } catch (const std::bad_alloc&) {
        if (err) *err = "out of memory building the grammar";
        return RAD_E_NOMEM;
    }
}

}  /* namespace rad */
