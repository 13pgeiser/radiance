/* multilingual_guard.h -- Zero-KL Gated Rank-2 Margin Multilingual Vocab Guard.
 *
 * Compact lossless binary format (`360.88 KiB` for Qwen4-35B-A3B vs `13.85 MiB` dense LoRA)
 * derived from and crediting `LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA` (Apache 2.0).
 *
 * Binary payload layout (little-endian, exact file size verified on load):
 *   - Header (64 bytes):
 *       char     magic[8]      = "Q4MG0001"
 *       uint32_t version       = 1
 *       uint32_t n_groups      = K  (1..kMultilingualGuardMaxGroups; 29 for Qwen4)
 *       uint32_t d_model       = D  (1..65536; 2048 for Qwen4)
 *       uint32_t n_vocab       = V  (1..4194304; 248320 for Qwen4)
 *       uint32_t n_classes     = U  (1..256; 41 for Qwen4)
 *       uint32_t flags         = 0  (reserved; non-zero rejected)
 *       float    tau_on, tau_off, scale_width, margin_lo, margin_hi, ema_alpha
 *       uint8_t  pad[8]
 *   - A_proj      : [K, D] bfloat16 (row-major)
 *   - token_class : [V]    uint8    (each entry strictly < U)
 *   - class_lut   : [U, K] bfloat16 (row-major, strictly <= 0.0f)
 *
 * Runtime algorithm (opt-in via `--multilingual-guard <path>`, default OFF = 0% overhead,
 * zero heap allocations on the decode hot path):
 *   1. Project final pre-lm_head hidden state `h` against `A_proj[K, D]` -> `scores[K]`.
 *   2. Update per-sequence EMA + winner-take-all hysteresis (`tau_on`, `tau_off`, `scale_width`)
 *      with strictly non-negative gate `g = clamp((ema[k*] - tau_off) / scale_width, 0, 1)`
 *      (zero negative sign inversion) and Guard 1 (JSON/GBNF/tool schema) + Guard 2 (fenced
 *      code block / `<tool_call>`) auto-zero suspension.
 *   3. Rank-2 True-Native-Script Competitive Margin Tie-Breaker over top-K candidates:
 *      when top-1 is a foreign-script token, only apply `g * w_margin * class_lut[cls, k*]`
 *      if a true-native-script token (excluding neutral punctuation/whitespace classes) is
 *      competitive (`gap <= margin_lo`, `P_native >= native_prob_min`, or smooth ramp up to
 *      `margin_hi`), preserving intentional translations and UTF-8 examples.
 */
#pragma once

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

namespace rad {

static constexpr int32_t kMultilingualGuardMaxGroups   = 64;
static constexpr int32_t kMultilingualGuardMaxClasses  = 256;
static constexpr int32_t kMultilingualGuardMaxTopK     = 256;
static constexpr size_t  kMultilingualGuardHeaderBytes = 64;

/* Runtime hyperparameters for the Zero-KL Gated Rank-2 Margin Guard.
 * Default struct values match the report's recommended operating point
 * (`tau_on = 0.42f, tau_off = 0.22f, scale_width = 0.25f, ema_alpha = 0.35f,
 *   margin_lo = 2.5f, margin_hi = 3.5f, native_prob_min = 0.0f, top_k = 64`).
 * In `Engine::declare()`, the artifact binary header (`MultilingualGuard::header_config()`)
 * is the single source of truth for the 6 calibrated thresholds (`tau_on`, `tau_off`,
 * `scale_width`, `margin_lo`, `margin_hi`, `ema_alpha`).
 * `native_prob_min` defaults to `0.0f` (pure `[margin_lo, margin_hi]` ramp matching `guard_core.py`
 * and `MULTILINGUAL_GUARD_AB_REPORT.md`); set > 0.0f only when explicitly opting into top-K
 * native probability cluster activation. */
struct MultilingualGuardConfig {
    float   tau_on                 = 0.42f;
    float   tau_off                = 0.22f;
    float   scale_width            = 0.25f;
    float   ema_alpha              = 0.35f;
    float   margin_lo              = 2.5f;
    float   margin_hi              = 3.5f;
    float   native_prob_min        = 0.0f;
    float   switch_hysteresis      = 0.10f;
    int32_t top_k                  = 64;
    bool    enable_code_tool_guard = true;
    bool    enable_prompt_relax    = false;

    bool valid(std::string* why = nullptr) const;
};

class MultilingualGuard;
class Vocab;

/* Pre-scanned vocabulary table for Guard 2 (token-level markdown code-fence & <tool_call>
 * output guard suspension). Built once at model load from the decoded vocabulary; shared
 * read-only via std::shared_ptr across Engine steps with zero per-step allocation. */
struct MguardFenceVocab {
    static constexpr uint8_t kHasNewline   = 0x01; /* piece contains '\n' or '\r' */
    static constexpr uint8_t kHasFenceChar = 0x02; /* piece contains '`' or '~' */
    static constexpr uint8_t kLinePrefix   = 0x04; /* pure ws / blockquote '>' / short list marker */
    static constexpr uint8_t kToolOpen     = 0x08; /* single-token <tool_call> marker */
    static constexpr uint8_t kToolClose    = 0x10; /* single-token </tool_call> marker */
    static constexpr uint8_t kEmpty        = 0x20; /* empty piece (e.g., control / unknown token) */
    static constexpr uint8_t kHasToolText  = 0x40; /* piece may overlap text <tool_call> / </tool_call> */
    static constexpr uint8_t kAlwaysScan   = kHasNewline | kHasFenceChar | kHasToolText;
    static constexpr uint8_t kStorePiece   = kAlwaysScan | kLinePrefix;

    std::vector<uint8_t>  flags;      /* [n_vocab] */
    std::vector<uint32_t> piece_off;  /* [n_vocab + 1] offsets into piece_blob */
    std::string           piece_blob; /* decoded bytes ONLY for tokens with (flags & kStorePiece) */

    /* Match `<tool_call>` in the decoded byte stream when no single-token special ID exists.
     * `match_tool_close_text` stays true unconditionally so BPE-split `</tool_call>` (e.g.
     * `</`, `tool`, `_call`, `>` or `\n</`) always unlatches `in_tool_xml` even on models that
     * also define a single special close token. */
    bool match_tool_open_text  = false;
    bool match_tool_close_text = true;

    static bool is_line_prefix(std::string_view s) {
        if (s.empty()) return false;
        bool all_ws_or_bq = true;
        for (unsigned char c : s) {
            if (c != ' ' && c != '\t' && c != '>') { all_ws_or_bq = false; break; }
        }
        if (all_ws_or_bq) return true;
        size_t i = 0;
        while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '>')) ++i;
        if (i >= s.size()) return true;
        const unsigned char c = (unsigned char) s[i];
        if (c == '-' || c == '*' || c == '+' || c == '.' || c == ')') {
            ++i;
        } else if (c >= '0' && c <= '9') {
            int nd = 0;
            while (i < s.size() && s[i] >= '0' && s[i] <= '9' && nd < 3) { ++i; ++nd; }
            if (i < s.size() && (s[i] == '.' || s[i] == ')')) ++i;
        } else {
            return false;
        }
        while (i < s.size() && (s[i] == ' ' || s[i] == '\t')) ++i;
        return i == s.size();
    }

    static bool may_overlap_tool_tag(std::string_view s) {
        if (s.empty()) return false;
        if (s.find('<') != std::string_view::npos) return true;
        const unsigned char c0 = (unsigned char) s[0];
        if (c0 != '/' && c0 != 't' && c0 != 'o' && c0 != 'l' &&
            c0 != '_' && c0 != 'c' && c0 != 'a' && c0 != '>')
            return false;
        static constexpr std::string_view kTails[2] = { "tool_call>", "/tool_call>" };
        for (std::string_view tail : kTails) {
            for (size_t off = 0; off < tail.size(); ++off) {
                const std::string_view suf = tail.substr(off);
                if (s.size() <= suf.size()) {
                    if (suf.starts_with(s)) return true;
                } else {
                    if (s.starts_with(suf)) return true;
                }
            }
        }
        return false;
    }

    template <typename PieceFn>
    static std::shared_ptr<MguardFenceVocab> build(int32_t n_vocab, PieceFn&& piece_fn,
                                                 std::vector<int32_t> open_seq = {},
                                                 std::vector<int32_t> close_seq = {}) {
        auto v = std::make_shared<MguardFenceVocab>();
        if (n_vocab <= 0) return v;
        v->flags.assign((size_t) n_vocab, 0);
        v->piece_off.assign((size_t) n_vocab + 1, 0);
        const int32_t single_open  = (open_seq.size()  == 1) ? open_seq[0]  : -1;
        const int32_t single_close = (close_seq.size() == 1) ? close_seq[0] : -1;
        v->match_tool_open_text  = (single_open < 0);
        v->match_tool_close_text = true;

        for (int32_t id = 0; id < n_vocab; ++id) {
            v->piece_off[(size_t) id] = (uint32_t) v->piece_blob.size();
            uint8_t fl = 0;
            if (id == single_open)  fl |= kToolOpen;
            if (id == single_close) fl |= kToolClose;
            const std::string s = piece_fn(id);
            if (s.empty()) {
                fl |= kEmpty;
            } else {
                bool has_nl = false, has_fc = false;
                for (unsigned char c : s) {
                    if (c == '\n' || c == '\r') has_nl = true;
                    else if (c == '`' || c == '~') has_fc = true;
                }
                if (has_nl) fl |= kHasNewline;
                if (has_fc) fl |= kHasFenceChar;
                if (may_overlap_tool_tag(s)) fl |= kHasToolText;
                if (!has_nl && !has_fc && is_line_prefix(s)) fl |= kLinePrefix;
                if (fl & kStorePiece) v->piece_blob.append(s);
            }
            v->flags[(size_t) id] = fl;
        }
        v->piece_off[(size_t) n_vocab] = (uint32_t) v->piece_blob.size();
        return v;
    }

    std::string_view piece(int32_t id) const {
        if (id < 0 || (size_t) id >= flags.size()) return {};
        const uint32_t a = piece_off[(size_t) id];
        const uint32_t b = piece_off[(size_t) id + 1];
        return std::string_view(piece_blob.data() + a, (size_t)(b - a));
    }
};

/* Lightweight CommonMark backtick/tilde code-fence + <tool_call> automaton.
 * Handles CommonMark §4.5 fenced code blocks, §5.1 blockquote implicit exit, and §6.1
 * multi-line inline code spans (cleared only on matching backtick run or blank line). */
struct MguardFenceState {
    bool    in_code_fence        = false;
    bool    opening_line         = false;
    bool    opening_info_started = false;
    char    fence_char           = 0;     /* '`' or '~' when in_code_fence */
    int     open_fence_len       = 0;
    int     open_bq_depth        = 0;     /* '>' blockquote depth of opening fence */
    int     open_indent_col      = 0;     /* column of opening fence's first fence char */
    bool    at_line_start        = true;
    bool    line_has_content     = false; /* non-ws char seen on current line */
    int     cur_bq_depth         = 0;     /* '>' count on current line while at_line_start */
    int     cur_indent_col       = 0;     /* column on current line while at_line_start */
    uint8_t line_pfx_st          = 0;     /* 0=ws/'>', 1=digits, 2=list delim needs ws, 3=list pfx ready */
    uint8_t line_digits          = 0;     /* 0..3 digits in ordered list prefix */
    char    line_fence_ch        = 0;     /* '`' or '~' being accumulated at line start */
    int     line_fence_run       = 0;
    bool    closing_cand         = false;
    bool    closing_ws           = false;
    int     inline_bt_len        = 0;     /* >0 inside inline `code` span (may span non-blank lines) */
    int     inline_bt_run        = 0;     /* contiguous '`' run inside prose/inline code */
    bool    prev_was_cr          = false; /* coalesces '\r\n' into one line ending */
    bool    in_tool_xml          = false;
    uint8_t tool_open_pos        = 0;     /* byte progress in "<tool_call>" */
    uint8_t tool_close_pos       = 0;     /* byte progress in "</tool_call>" */

    bool suspended() const { return in_code_fence || in_tool_xml; }

    static int advance_col(int col, unsigned char ch) {
        return (ch == '\t') ? (col + (4 - (col & 3))) : (col + 1);
    }

    void close_code_fence() {
        in_code_fence = false;
        opening_line = false;
        opening_info_started = false;
        fence_char = 0;
        open_fence_len = 0;
        open_bq_depth = 0;
        open_indent_col = 0;
        closing_cand = false;
        closing_ws = false;
    }

    void settle_inline_backticks() {
        if (at_line_start && line_fence_run > 0 && line_fence_ch == '`') {
            if (inline_bt_len == 0) inline_bt_len = line_fence_run;
            else if (line_fence_run == inline_bt_len) inline_bt_len = 0;
            line_fence_run = 0;
            line_fence_ch = 0;
        } else if (inline_bt_run > 0) {
            if (inline_bt_len == 0) inline_bt_len = inline_bt_run;
            else if (inline_bt_run == inline_bt_len) inline_bt_len = 0;
            inline_bt_run = 0;
        }
    }

    void on_newline() {
        if (in_code_fence) {
            if (!opening_line &&
                (closing_cand ||
                 (open_bq_depth > 0 && at_line_start && line_fence_run == 0 &&
                  cur_bq_depth < open_bq_depth))) {
                close_code_fence();
            }
        } else {
            settle_inline_backticks();
            if (!line_has_content) {
                /* CommonMark §6.1: paragraph break (blank line) closes unclosed inline code spans. */
                inline_bt_len = 0;
            }
        }
        opening_line = false;
        opening_info_started = false;
        at_line_start = true;
        line_has_content = false;
        cur_bq_depth = 0;
        cur_indent_col = 0;
        line_pfx_st = 0;
        line_digits = 0;
        line_fence_ch = 0;
        line_fence_run = 0;
        closing_cand = false;
        closing_ws = false;
        inline_bt_run = 0;
        tool_open_pos = 0;
    }

    void reset_after_tool_close() {
        in_tool_xml = false;
        tool_open_pos = 0;
        tool_close_pos = 0;
        at_line_start = false;
        line_has_content = true;
        cur_bq_depth = 0;
        cur_indent_col = 0;
        line_pfx_st = 0;
        line_digits = 0;
        line_fence_ch = 0;
        line_fence_run = 0;
        closing_cand = false;
        closing_ws = false;
        inline_bt_len = 0;
        inline_bt_run = 0;
        prev_was_cr = false;
    }

    void settle_non_special_token() {
        prev_was_cr = false;
        tool_open_pos = 0;
        if (in_code_fence && opening_line) {
            opening_info_started = true;
            line_has_content = true;
            return;
        }
        if (in_code_fence && !opening_line && at_line_start &&
            open_bq_depth > 0 && line_fence_run == 0 && cur_bq_depth < open_bq_depth) {
            /* CommonMark §5.1: blockquote exited implicitly on a non-quoted line. */
            close_code_fence();
        }
        if (!in_code_fence) settle_inline_backticks();
        line_has_content = true;
        at_line_start = false;
        line_pfx_st = 0;
        line_digits = 0;
        line_fence_ch = 0;
        line_fence_run = 0;
        closing_cand = false;
        closing_ws = false;
    }

    void feed_char(unsigned char ch, bool match_open_text = false, bool match_close_text = true) {
        if (in_tool_xml) {
            /* Strictly isolated from markdown fence state while inside <tool_call>...</tool_call>. */
            if (match_close_text) {
                static constexpr std::string_view kCloseTag = "</tool_call>";
                if (ch == (unsigned char) kCloseTag[tool_close_pos]) {
                    ++tool_close_pos;
                    if (tool_close_pos == kCloseTag.size()) reset_after_tool_close();
                } else {
                    tool_close_pos = (ch == '<') ? 1 : 0;
                }
            }
            return;
        }
        if (ch == '\n') {
            if (prev_was_cr) { prev_was_cr = false; return; }
            on_newline();
            return;
        }
        if (ch == '\r') {
            prev_was_cr = true;
            on_newline();
            return;
        }
        prev_was_cr = false;

        if (!in_code_fence) {
            if (inline_bt_len > 0) {
                /* Inside an inline code span (CommonMark §6.1): spans may continue across single
                 * non-blank lines; line-start backticks close/continue the inline span rather than
                 * opening a code fence. */
                if (ch != ' ' && ch != '\t') {
                    line_has_content = true;
                    at_line_start = false;
                }
                if (ch == '`') {
                    ++inline_bt_run;
                    tool_open_pos = 0;
                    return;
                }
                if (inline_bt_run > 0) {
                    if (inline_bt_run == inline_bt_len) inline_bt_len = 0;
                    inline_bt_run = 0;
                }
                if (inline_bt_len > 0) return;
                /* Just closed inline code span on a non-backtick char; allow tag matching below. */
            } else if (at_line_start) {
                if (line_fence_run == 0) {
                    if (line_pfx_st == 0) {
                        if (ch == ' ' || ch == '\t') {
                            cur_indent_col = advance_col(cur_indent_col, ch);
                            return;
                        }
                        line_has_content = true;
                        if (ch == '>') {
                            ++cur_bq_depth;
                            cur_indent_col = advance_col(cur_indent_col, ch);
                            return;
                        }
                        if (ch == '`' || ch == '~') {
                            line_fence_ch = (char) ch;
                            line_fence_run = 1;
                            return;
                        }
                        if (ch == '-' || ch == '*' || ch == '+') {
                            cur_indent_col = advance_col(cur_indent_col, ch);
                            line_pfx_st = 2;
                            return;
                        }
                        if (ch >= '0' && ch <= '9') {
                            cur_indent_col = advance_col(cur_indent_col, ch);
                            line_pfx_st = 1;
                            line_digits = 1;
                            return;
                        }
                        at_line_start = false;
                    } else if (line_pfx_st == 1) {
                        if (ch != ' ' && ch != '\t') line_has_content = true;
                        if (ch >= '0' && ch <= '9' && line_digits < 3) {
                            cur_indent_col = advance_col(cur_indent_col, ch);
                            ++line_digits;
                            return;
                        }
                        if (ch == '.' || ch == ')') {
                            cur_indent_col = advance_col(cur_indent_col, ch);
                            line_pfx_st = 2;
                            return;
                        }
                        at_line_start = false;
                    } else if (line_pfx_st == 2) {
                        if (ch == ' ' || ch == '\t') {
                            cur_indent_col = advance_col(cur_indent_col, ch);
                            line_pfx_st = 3;
                            return;
                        }
                        line_has_content = true;
                        at_line_start = false;
                    } else { /* line_pfx_st == 3: after list marker + space */
                        if (ch == ' ' || ch == '\t') {
                            cur_indent_col = advance_col(cur_indent_col, ch);
                            return;
                        }
                        line_has_content = true;
                        if (ch == '`' || ch == '~') {
                            line_fence_ch = (char) ch;
                            line_fence_run = 1;
                            return;
                        }
                        at_line_start = false;
                    }
                    line_pfx_st = 0;
                    line_digits = 0;
                } else {
                    if ((char) ch == line_fence_ch) {
                        ++line_fence_run;
                        if (line_fence_run >= 3) {
                            in_code_fence = true;
                            fence_char = line_fence_ch;
                            open_fence_len = line_fence_run;
                            open_bq_depth = cur_bq_depth;
                            open_indent_col = cur_indent_col;
                            opening_line = true;
                            opening_info_started = false;
                            at_line_start = false;
                            line_pfx_st = 0;
                            line_digits = 0;
                            inline_bt_len = 0;
                            inline_bt_run = 0;
                            tool_open_pos = 0;
                        }
                        return;
                    }
                    /* 1..2 backticks at line start followed by non-backtick -> inline code span. */
                    if (line_fence_ch == '`') inline_bt_len = line_fence_run;
                    if (ch != ' ' && ch != '\t') line_has_content = true;
                    at_line_start = false;
                    line_pfx_st = 0;
                    line_digits = 0;
                    line_fence_ch = 0;
                    line_fence_run = 0;
                }
            }
            if (ch != ' ' && ch != '\t') line_has_content = true;
            /* Mid-line prose: track inline backtick spans & optional text <tool_call>. */
            if (ch == '`') {
                ++inline_bt_run;
                tool_open_pos = 0;
                return;
            }
            if (inline_bt_run > 0) {
                if (inline_bt_len == 0) inline_bt_len = inline_bt_run;
                else if (inline_bt_run == inline_bt_len) inline_bt_len = 0;
                inline_bt_run = 0;
            }
            if (match_open_text && inline_bt_len == 0) {
                static constexpr std::string_view kOpenTag = "<tool_call>";
                if (ch == (unsigned char) kOpenTag[tool_open_pos]) {
                    ++tool_open_pos;
                    if (tool_open_pos == kOpenTag.size()) {
                        in_tool_xml = true;
                        tool_open_pos = 0;
                        tool_close_pos = 0;
                    }
                } else {
                    tool_open_pos = (ch == '<') ? 1 : 0;
                }
            }
            return;
        }

        /* Inside an open code fence */
        if (opening_line) {
            if ((char) ch == fence_char && !opening_info_started) {
                ++open_fence_len;
            } else if (fence_char == '`' && ch == '`' && opening_info_started) {
                /* CommonMark §4.5: backticks are forbidden in the info string of a backtick code
                 * fence (e.g. "```foo``` is inline code"), so cancel the fence cleanly. */
                const int prev_bt = open_fence_len;
                close_code_fence();
                at_line_start = false;
                line_has_content = true;
                line_pfx_st = 0;
                line_digits = 0;
                line_fence_ch = 0;
                line_fence_run = 0;
                inline_bt_len = prev_bt;
                inline_bt_run = 1;
            } else {
                opening_info_started = true;
            }
            return;
        }
        if (at_line_start) {
            if (line_fence_run == 0 && (ch == ' ' || ch == '\t')) {
                cur_indent_col = advance_col(cur_indent_col, ch);
            } else if (line_fence_run == 0 && ch == '>') {
                ++cur_bq_depth;
                cur_indent_col = advance_col(cur_indent_col, ch);
            } else if (line_fence_run == 0 && open_bq_depth > 0 && cur_bq_depth < open_bq_depth) {
                /* CommonMark §5.1: fenced code block inside a blockquote terminates implicitly
                 * on any line with fewer leading '>' markers than open_bq_depth. Reprocess `ch`
                 * outside the code fence so normal prose or a new top-level fence parses cleanly. */
                close_code_fence();
                line_pfx_st = 0;
                line_digits = 0;
                line_fence_ch = 0;
                line_fence_run = 0;
                feed_char(ch, match_open_text, match_close_text);
            } else if ((char) ch == fence_char && !closing_cand) {
                /* CommonMark §4.5 container-depth & indent rule: a closing fence must match the
                 * opener's '>' blockquote depth and be indented at most open_indent_col + 3 so
                 * indented docstring fences or quoted fences inside code blocks never invert state. */
                if (line_fence_run == 0 &&
                    (cur_bq_depth != open_bq_depth || cur_indent_col > open_indent_col + 3)) {
                    at_line_start = false;
                    closing_cand = false;
                    closing_ws = false;
                    line_fence_run = 0;
                } else {
                    ++line_fence_run;
                    if (line_fence_run >= open_fence_len) closing_cand = true;
                }
            } else if ((char) ch == fence_char && closing_cand && !closing_ws) {
                /* Extra contiguous fence chars on a closing line are allowed (e.g. ```` closes ```). */
                ++line_fence_run;
            } else if (closing_cand && (ch == ' ' || ch == '\t')) {
                /* Arbitrary trailing spaces/tabs on closing fence line are allowed by CommonMark. */
                closing_ws = true;
            } else {
                at_line_start = false;
                closing_cand = false;
                closing_ws = false;
                line_fence_run = 0;
            }
        }
    }

    void feed_text(std::string_view sv, bool match_open_text = true, bool match_close_text = true) {
        for (unsigned char c : sv) feed_char(c, match_open_text, match_close_text);
    }

    void feed_token(int32_t tok, const MguardFenceVocab& v) {
        if (tok < 0 || (size_t) tok >= v.flags.size()) return;
        const uint8_t fl = v.flags[(size_t) tok];
        if (fl & MguardFenceVocab::kToolOpen) {
            if (in_code_fence && !opening_line && at_line_start &&
                open_bq_depth > 0 && line_fence_run == 0 && cur_bq_depth < open_bq_depth) {
                close_code_fence();
            }
            if (in_code_fence) {
                /* Inside a code fence (e.g. ```` ```<tool_call>\n ````): treat as non-fence text so
                 * a closing-fence candidate line is invalidated instead of closing the fence. */
                settle_non_special_token();
            } else if (!in_tool_xml) {
                /* Settle any pending backtick run first so inline mentions like `` `<tool_call>` ``
                 * on single-token-tool models (Qwen) never falsely latch in_tool_xml! */
                prev_was_cr = false;
                settle_inline_backticks();
                line_has_content = true;
                at_line_start = false;
                line_pfx_st = 0;
                line_digits = 0;
                line_fence_ch = 0;
                line_fence_run = 0;
                if (inline_bt_len == 0) {
                    in_tool_xml = true;
                    tool_open_pos = 0;
                    tool_close_pos = 0;
                }
            }
            return;
        }
        if (fl & MguardFenceVocab::kToolClose) {
            if (in_tool_xml) {
                reset_after_tool_close();
            } else {
                /* Stray `</tool_call>` outside tool XML (e.g. `` `</tool_call>` ``): settle any
                 * pending backtick run just like a normal non-empty token so backtick parity
                 * never corrupts subsequent tokens on the same line. */
                settle_non_special_token();
            }
            return;
        }
        if (fl & MguardFenceVocab::kEmpty) return;

        const bool need_scan =
            (fl & MguardFenceVocab::kAlwaysScan) != 0 ||
            ((fl & MguardFenceVocab::kLinePrefix) != 0 && !in_tool_xml && (at_line_start || closing_cand));
        if (need_scan) {
            const std::string_view sv = v.piece(tok);
            for (unsigned char c : sv)
                feed_char(c, v.match_tool_open_text, v.match_tool_close_text);
        } else if (in_tool_xml) {
            tool_close_pos = 0;
        } else {
            /* Fast path (>95% of vocab): non-empty token with no newline, no backtick/tilde, no
             * tool-tag overlap, and (if kLinePrefix) neither at_line_start nor closing_cand. */
            settle_non_special_token();
        }
    }
};

/* Fixed-size, zero-heap-allocation per-sequence runtime state for autoregressive decoding. */
struct MultilingualGuardState {
    float    ema_scores[kMultilingualGuardMaxGroups]{};
    bool     ema_initialized     = false;
    int32_t  active_group        = -1;

    /* Guard 1: active JSON/GBNF/tool schema suspension. */
    bool     schema_suspended    = false;
    /* Guard 2: fenced code block / <tool_call> suspension (CommonMark MguardFenceState for
     * standalone observe_generated_text() plus external hook for Engine's token-level tracker). */
    bool     in_code_fence       = false;
    bool     in_tool_call        = false;
    bool     external_suspended  = false;
    MguardFenceState fence_state{};

    /* Optional 256-bit prompt-script relaxation bitmask (class c in [0, 255]). */
    uint64_t prompt_relaxed_mask[4]{};

    /* Diagnostics (pure counters; zero allocations). */
    uint64_t steps_total            = 0;
    uint64_t steps_active           = 0;
    uint64_t steps_suspended        = 0;
    uint64_t steps_margin_abstained = 0;
    uint64_t steps_margin_applied   = 0;
    uint64_t top1_flips             = 0;

    void reset();

    void set_schema_suspended(bool on) { schema_suspended = on; }
    void set_external_suspended(bool on) { external_suspended = on; }

    bool is_suspended(const MultilingualGuardConfig& cfg) const {
        if (schema_suspended) return true;
        if (cfg.enable_code_tool_guard && (in_code_fence || in_tool_call || external_suspended))
            return true;
        return false;
    }

    bool is_prompt_relaxed(uint8_t cls) const {
        return ((prompt_relaxed_mask[cls >> 6] >> (cls & 63u)) & 1ULL) != 0;
    }
    void set_prompt_relaxed(uint8_t cls) {
        prompt_relaxed_mask[cls >> 6] |= (1ULL << (cls & 63u));
    }

    /* Streaming zero-allocation Guard 2 lexical tracker for standalone/direct callers.
     * Tracks ``` / ~~~ fence parity and <tool_call>...</tool_call> across arbitrary chunk splits. */
    void observe_generated_text(std::string_view chunk);

    /* Populate `prompt_relaxed_mask` with minority non-ASCII script classes explicitly present
     * in the prompt (zero heap allocations). */
    void init_prompt_relax(const MultilingualGuard& guard,
                           const int32_t* prompt_tokens, size_t n_prompt);
};

/* Immutable loaded multilingual guard artifact (shared read-only across all ranks/sequences). */
class MultilingualGuard {
public:
    MultilingualGuard() = default;

    /* Load & strictly validate a compact binary guard file from disk. */
    int load(const std::string& path, std::string* why = nullptr);

    /* Load & strictly validate from an in-memory buffer (used by unit tests and embedded assets). */
    int load_memory(const void* data, size_t size, const std::string& label,
                    std::string* why = nullptr);

    void clear();

    bool loaded() const { return loaded_; }
    const std::string& path() const { return path_; }

    uint32_t version()   const { return version_; }
    int32_t  n_groups()  const { return n_groups_; }
    int32_t  d_model()   const { return d_model_; }
    int32_t  n_vocab()   const { return n_vocab_; }
    int32_t  n_classes() const { return n_classes_; }
    size_t   file_bytes() const { return file_bytes_; }

    /* Hyperparameters stored in the artifact's 64-byte header (for inspection or optional use). */
    MultilingualGuardConfig header_config() const { return header_cfg_; }

    const float*    a_proj()          const { return a_proj_.data(); }
    const uint16_t* a_proj_bf16()     const { return a_proj_bf16_.data(); }
    const uint8_t*  token_class()     const { return token_class_.data(); }
    const float*    class_lut()       const { return class_lut_.data(); }
    const uint8_t*  class_is_script() const { return class_is_script_; }

    /* True if class `c` is a script class (not an always-zero neutral punctuation/space class). */
    bool is_true_native_class(uint8_t c) const {
        return c < (uint32_t)n_classes_ && class_is_script_[c] != 0;
    }
    /* True if class `c` is a non-ASCII script class (min penalty <= -3.5f). */
    bool is_non_ascii_script_class(uint8_t c) const {
        return c < (uint32_t)n_classes_ && class_is_non_ascii_[c] != 0;
    }
    float lut_penalty(uint8_t cls, int32_t group) const {
        if (cls >= (uint32_t)n_classes_ || group < 0 || group >= n_groups_) return 0.0f;
        return class_lut_[(size_t)cls * (size_t)n_groups_ + (size_t)group];
    }

    /* Step 1: Project hidden state `h` [d_model] against `A_proj[n_groups, d_model]` into
     * `out_scores[n_groups]`. Returns true iff every output score is finite (fail-closed on NaN/Inf).
     * Zero heap allocations. */
    bool project_scores(const float* h, float* out_scores) const;
    bool project_scores_bf16(const uint16_t* h_bf16, float* out_scores) const;
    bool project_scores_f16(const uint16_t* h_f16, float* out_scores) const;

    /* Step 2: Advance EMA + winner-take-all hysteresis on precomputed `scores[n_groups]`.
     * Sets `*out_group` (`-1` when inactive/suspended) and `*out_gate` in `[0.0f, 1.0f]`
     * (strictly non-negative, zero sign inversion). Zero heap allocations. */
    void step_gate_scores(const MultilingualGuardConfig& cfg, MultilingualGuardState& state,
                          const float* scores, int32_t* out_group, float* out_gate) const;

    /* Convenience Step 1+2 over f32 or bf16 hidden state. Zero heap allocations. */
    void step_gate(const MultilingualGuardConfig& cfg, MultilingualGuardState& state,
                   const float* h, int32_t* out_group, float* out_gate,
                   float* out_scores = nullptr) const;
    void step_gate_bf16(const MultilingualGuardConfig& cfg, MultilingualGuardState& state,
                        const uint16_t* h_bf16, int32_t* out_group, float* out_gate,
                        float* out_scores = nullptr) const;

    /* Step 3 (Candidate-Plane / Engine Path): Run the Rank-2 True-Native-Script Competitive Margin
     * Tie-Breaker on up to `top_k` candidates `(cand_ids[n_cand], cand_logits[n_cand])` for an
     * active gate `(k_act, g)`.
     *
     * Appends sparse `(row, tok - vocab_lo)` pairs to `out_pairs` and strictly negative finite
     * additive biases to `out_vals` for tokens falling in `[vocab_lo, vocab_hi)`.
     * Returns the number of foreign candidates penalized (across the whole vocabulary, even if
     * some belong to another TP shard); returns 0 on abstention or no-op.
     * Caller owns capacity of `out_pairs`/`out_vals` (pre-reserved => zero heap allocations). */
    int32_t compute_sparse_biases(const MultilingualGuardConfig& cfg,
                                  MultilingualGuardState& state,
                                  int32_t k_act, float g,
                                  const int32_t* cand_ids, const float* cand_logits,
                                  int32_t n_cand, int32_t row,
                                  int64_t vocab_lo, int64_t vocab_hi,
                                  std::vector<int32_t>* out_pairs,
                                  std::vector<float>* out_vals,
                                  float logit_scale = 1.0f) const;

    /* Step 3 (In-Place Candidate Path): Apply penalties directly to `cand_logits[0..n_cand)`.
     * Returns the number of modified candidates (0 on abstention or inactive). Zero heap allocs. */
    int32_t apply_to_candidates(const MultilingualGuardConfig& cfg,
                                MultilingualGuardState& state,
                                int32_t k_act, float g,
                                const int32_t* cand_ids, float* cand_logits,
                                int32_t n_cand, float logit_scale = 1.0f) const;

    /* End-to-End Full-Vocab Host Path: runs Steps 1+2+3 directly on `logits[0..n_vocab)` using
     * `h[0..d_model)`. Exact no-op (zero writes to `logits`) when inactive, suspended, or
     * abstained. Zero heap allocations. Returns the number of modified logits. */
    int32_t apply_to_logits(const MultilingualGuardConfig& cfg,
                            MultilingualGuardState& state,
                            float* logits, int64_t n_vocab,
                            const float* h) const;
    int32_t apply_to_logits_bf16(const MultilingualGuardConfig& cfg,
                                 MultilingualGuardState& state,
                                 float* logits, int64_t n_vocab,
                                 const uint16_t* h_bf16) const;

private:
    bool                    loaded_     = false;
    std::string             path_;
    uint32_t                version_    = 0;
    int32_t                 n_groups_   = 0;
    int32_t                 d_model_    = 0;
    int32_t                 n_vocab_    = 0;
    int32_t                 n_classes_  = 0;
    size_t                  file_bytes_ = 0;
    MultilingualGuardConfig header_cfg_{};

    std::vector<float>      a_proj_;             /* [n_groups, d_model] f32 */
    std::vector<uint16_t>   a_proj_bf16_;        /* [n_groups, d_model] exact raw bf16 for GPU upload */
    std::vector<uint8_t>    token_class_;        /* [n_vocab] u8 (< n_classes) */
    std::vector<float>      class_lut_;          /* [n_classes, n_groups] f32 (<= 0.0f) */
    uint8_t                 class_is_script_[kMultilingualGuardMaxClasses]{};
    uint8_t                 class_is_non_ascii_[kMultilingualGuardMaxClasses]{};
};

/* Multi-rank TP rendezvous for the multilingual guard.
 *
 * Ensures that under vocab-parallel TP (world_size > 1), every rank reaches an
 * identical enter/skip/abort decision BEFORE rank 0 blocks on `rad_stream_sync(cst)`
 * for `b_hout` readback AND before any rank enters `Sampler::probe_raw_topk()`
 * (which invokes a cross-rank `op_allgather_` followed by a synchronous stream sync):
 *  - Pre-sync gate (`wait_followers_before_sync`): rank 0 waits for all `world_size`
 *    ranks to pass `!mine`, `run_step()`, `build_cv`, `issue_scored_rows()`, and
 *    `pre_st` (or abort) BEFORE calling `rad_stream_sync(cst)`. This prevents rank 0
 *    from hanging in a GPU forward-pass `all_reduce` if a follower fails mid-enqueue,
 *    and is hidden behind GPU forward-pass execution on healthy steps.
 *  - Inactive fast path (`n_active == 0`): once rank 0 publishes `n_active == 0`,
 *    all ranks return immediately with zero candidate readback and zero logit writes.
 *  - Active path (`n_active > 0`): all ranks already confirmed arrival before rank 0's
 *    sync, so every rank enters `probe_raw_topk()` in lockstep.
 *  - Any rank failure on any path calls `abort(err)`, waking rank 0 (pre-sync) and
 *    all waiting followers immediately so no rank can ever deadlock.
 */
class MguardTpRendezvous {
public:
    struct Decision {
        int     status   = 0;
        int64_t n_active = 0;
        bool    aborted  = false;
    };

    /* Called once per step on the scheduler thread while all rank threads are parked. */
    void begin_step(size_t world_size) {
        std::lock_guard<std::mutex> lk(mu_);
        world_size_       = world_size > 0 ? world_size : 1;
        arrived_          = 0;
        pre_coll_arrived_ = 0;
        pre_coll_status_  = 0;
        aborted_          = false;
        status_           = 0;
        n_active_         = 0;
        ++want_epoch_;
    }

    uint64_t want_epoch() const {
        std::lock_guard<std::mutex> lk(mu_);
        return want_epoch_;
    }

    /* Callable by ANY rank on failure before reaching wait_followers_before_sync/wait_follower.
     * Preserves the first negative error code. */
    void abort(int err) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (world_size_ <= 1) return;
            if (status_ >= 0) status_ = (err < 0) ? err : -1;
            n_active_    = 0;
            aborted_     = true;
            ready_epoch_ = want_epoch_;
        }
        cv_.notify_all();
    }

    /* Called by rank 0 BEFORE any `rad_stream_sync(cst)` / D2H readback under TP.
     * Registers rank 0's arrival and waits until all `world_size` ranks have arrived
     * cleanly (meaning all followers enqueued their forward pass) or any rank aborted. */
    int wait_followers_before_sync() {
        std::unique_lock<std::mutex> lk(mu_);
        if (world_size_ <= 1) return 0;
        ++arrived_;
        cv_.wait(lk, [this] {
            return arrived_ >= world_size_ || aborted_;
        });
        if (aborted_ || status_ < 0) return (status_ < 0) ? status_ : -1;
        return 0;
    }

    /* Called by rank 0 (from RAII PublishGuard) after b_hout readback & gating (or early abort).
     * Returns the authoritative decision snapshot taken under the lock. */
    Decision publish_rank0(uint64_t epoch, int status, int64_t n_active) {
        Decision out{};
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (world_size_ <= 1) {
                return Decision{ status, (status >= 0) ? n_active : 0, status < 0 };
            }
            if (!aborted_) {
                status_   = status;
                n_active_ = (status >= 0) ? n_active : 0;
                if (status < 0) aborted_ = true;
            }
            ready_epoch_ = epoch;
            out.status   = status_;
            out.n_active = n_active_;
            out.aborted  = aborted_;
        }
        cv_.notify_all();
        return out;
    }

    /* Called by follower ranks (rank >= 1) to register arrival (waking rank 0's pre-sync
     * gate once all followers arrive) and wait for rank 0's authoritative decision. */
    Decision wait_follower(uint64_t epoch) {
        std::unique_lock<std::mutex> lk(mu_);
        ++arrived_;
        if (arrived_ >= world_size_) cv_.notify_all();
        cv_.wait(lk, [this, epoch] {
            return ready_epoch_ >= epoch || aborted_;
        });
        return Decision{ status_, n_active_, aborted_ };
    }

    /* Called by EVERY rank AFTER local pre-collective staging (`probe_raw_topk_stage`) and BEFORE
     * entering `op_allgather_` + `rad_stream_sync()` on the CPU fallback path. If any rank failed
     * locally before the collective, every rank observes the negative error code and aborts
     * cleanly without entering `op_allgather_`, preventing TP collective deadlocks. */
    int sync_before_collective(int local_status) {
        std::unique_lock<std::mutex> lk(mu_);
        if (world_size_ <= 1) return local_status;
        if (local_status < 0 && pre_coll_status_ >= 0) pre_coll_status_ = local_status;
        ++pre_coll_arrived_;
        if (pre_coll_arrived_ >= world_size_) cv_.notify_all();
        cv_.wait(lk, [this] {
            return pre_coll_arrived_ >= world_size_ || aborted_;
        });
        if (aborted_ && status_ < 0) return status_;
        return pre_coll_status_;
    }

private:
    mutable std::mutex      mu_;
    std::condition_variable cv_;
    size_t                  world_size_       = 1;
    size_t                  arrived_          = 0;
    size_t                  pre_coll_arrived_ = 0;
    int                     pre_coll_status_  = 0;
    bool                    aborted_          = false;
    uint64_t                want_epoch_       = 0;
    uint64_t                ready_epoch_      = 0;
    int                     status_           = 0;
    int64_t                 n_active_         = 0;
};

/* Build a pre-scanned MguardFenceVocab once at model load from the decoded vocabulary. */
std::shared_ptr<MguardFenceVocab> mguard_build_fence_vocab(
    const std::shared_ptr<const Vocab>& vocab);

} /* namespace rad */
