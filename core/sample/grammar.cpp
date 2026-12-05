/* grammar.cpp -- the GBNF grammar backend and the JSON Schema entry point onto it.
 */
#include "grammar.h"
#include "gbnf.h"

#include <json-schema-to-grammar.h>
#include "util/json.h"

#include <algorithm>
#include <cstdio>
#include <exception>
#include <map>
#include <mutex>
#include <new>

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

/* ================================================================== choice & regex -> GBNF */

namespace {

static constexpr size_t   kMaxChoices     = 4096;
static constexpr size_t   kMaxChoiceBytes = 1u << 20;
static constexpr size_t   kMaxRegexBytes  = 65536;
static constexpr size_t   kMaxRegexDepth  = 64;
static constexpr size_t   kMaxRegexOut    = 1u << 20;
static constexpr uint64_t kMaxRegexRepeat = 4096;

void append_hex2(std::string& out, uint8_t b) {
    static const char kHex[] = "0123456789abcdef";
    out += "\\x";
    out.push_back(kHex[(b >> 4) & 0xf]);
    out.push_back(kHex[b & 0xf]);
}

bool append_gbnf_quoted(std::string& out, const std::string& s, std::string* err) {
    out.push_back('"');
    for (size_t i = 0; i < s.size(); ) {
        const uint8_t c = (uint8_t)s[i];
        if (c == '"')       { out += "\\\""; ++i; }
        else if (c == '\\') { out += "\\\\"; ++i; }
        else if (c == '\n') { out += "\\n";  ++i; }
        else if (c == '\r') { out += "\\r";  ++i; }
        else if (c == '\t') { out += "\\t";  ++i; }
        else if (c < 0x20 || c == 0x7f) { append_hex2(out, c); ++i; }
        else if (c < 0x80)  { out.push_back((char)c); ++i; }
        else {
            /* Validate UTF-8 multi-byte sequence and Unicode scalar range before copying verbatim. */
            size_t len = 0;
            uint32_t cp = 0;
            if      ((c & 0xE0) == 0xC0) { len = 2; cp = c & 0x1Fu; }
            else if ((c & 0xF0) == 0xE0) { len = 3; cp = c & 0x0Fu; }
            else if ((c & 0xF8) == 0xF0) { len = 4; cp = c & 0x07u; }
            else {
                if (err) *err = "invalid UTF-8 byte in grammar literal";
                return false;
            }
            if (i + len > s.size()) {
                if (err) *err = "truncated UTF-8 sequence in grammar literal";
                return false;
            }
            for (size_t k = 1; k < len; ++k) {
                const uint8_t bk = (uint8_t)s[i + k];
                if ((bk & 0xC0) != 0x80) {
                    if (err) *err = "invalid UTF-8 continuation byte in grammar literal";
                    return false;
                }
                cp = (cp << 6) | (bk & 0x3Fu);
            }
            const bool overlong = (len == 2 && cp < 0x80u) ||
                                  (len == 3 && cp < 0x800u) ||
                                  (len == 4 && cp < 0x10000u);
            if (overlong || cp > 0x10FFFFu || (cp >= 0xD800u && cp <= 0xDFFFu)) {
                if (err) *err = "invalid Unicode scalar value in grammar literal";
                return false;
            }
            out.append(s, i, len);
            i += len;
        }
    }
    out.push_back('"');
    return true;
}

class RegexToGbnf {
public:
    RegexToGbnf(const std::string& src, std::string* out, std::string* err)
        : s_(src), out_(out), err_(err) {}

    int run() {
        if (s_.empty()) return fail(RAD_E_INVAL, "regex pattern must not be empty");
        if (s_.size() > kMaxRegexBytes)
            return fail(RAD_E_INVAL, "regex pattern exceeds maximum length of 65536 bytes");

        /* Strip optional leading ^ and trailing unescaped $, since GBNF constrains the full output. */
        size_t begin = 0, end = s_.size();
        if (begin < end && s_[begin] == '^') ++begin;
        if (end > begin && s_[end - 1] == '$') {
            size_t bs = 0;
            for (size_t k = end - 1; k > begin && s_[k - 1] == '\\'; --k) ++bs;
            if ((bs & 1u) == 0) --end;
        }
        p_ = begin;
        end_ = end;

        std::string body;
        const int rc = parse_alt(body);
        if (rc < 0) return rc;
        if (p_ != end_)
            return fail(RAD_E_INVAL, "unexpected character '" + std::string(1, s_[p_]) +
                                     "' at offset " + std::to_string(p_));
        if (body.empty()) body = "\"\"";
        *out_ = "root ::= " + body + "\n";
        return RAD_OK;
    }

private:
    const std::string& s_;
    size_t p_ = 0;
    size_t end_ = 0;
    size_t depth_ = 0;
    size_t out_bytes_ = 0;
    std::string* out_;
    std::string* err_;

    int fail(int code, const std::string& msg) {
        if (err_) *err_ = msg;
        return code;
    }

    int charge(size_t n) {
        out_bytes_ += n;
        if (out_bytes_ > kMaxRegexOut)
            return fail(RAD_E_INVAL, "regex expands past maximum GBNF size");
        return RAD_OK;
    }

    static bool is_hex(char c) {
        return ('0' <= c && c <= '9') || ('a' <= c && c <= 'f') || ('A' <= c && c <= 'F');
    }

    static int hex_val(char c) {
        if ('0' <= c && c <= '9') return c - '0';
        if ('a' <= c && c <= 'f') return c - 'a' + 10;
        return c - 'A' + 10;
    }

    static bool is_ascii_alpha(uint32_t cp) {
        return ('a' <= cp && cp <= 'z') || ('A' <= cp && cp <= 'Z');
    }

    int emit_class_char(uint32_t cp, std::string& dst) {
        if (cp == '\\')      dst += "\\\\";
        else if (cp == ']')  dst += "\\]";
        else if (cp == '[')  dst += "\\[";
        else if (cp == '"')  dst += "\\\"";
        else if (cp == '-')  dst += "\\x2d";
        else if (cp == '^')  dst += "\\x5e";
        else if (cp == '\n') dst += "\\n";
        else if (cp == '\r') dst += "\\r";
        else if (cp == '\t') dst += "\\t";
        else if (cp < 0x20 || cp == 0x7f) append_hex2(dst, (uint8_t)cp);
        else if (cp < 0x80)  dst.push_back((char)cp);
        else if (cp <= 0xffff) {
            char buf[8];
            std::snprintf(buf, sizeof buf, "\\u%04x", cp);
            dst += buf;
        } else {
            char buf[12];
            std::snprintf(buf, sizeof buf, "\\U%08x", cp);
            dst += buf;
        }
        return RAD_OK;
    }

    int emit_literal_cp(uint32_t cp, std::string& dst) {
        dst.push_back('"');
        if (cp == '\\')      dst += "\\\\";
        else if (cp == '"')  dst += "\\\"";
        else if (cp == '\n') dst += "\\n";
        else if (cp == '\r') dst += "\\r";
        else if (cp == '\t') dst += "\\t";
        else if (cp < 0x20 || cp == 0x7f) append_hex2(dst, (uint8_t)cp);
        else if (cp < 0x80)  dst.push_back((char)cp);
        else if (cp <= 0xffff) {
            char buf[8];
            std::snprintf(buf, sizeof buf, "\\u%04x", cp);
            dst += buf;
        } else {
            char buf[12];
            std::snprintf(buf, sizeof buf, "\\U%08x", cp);
            dst += buf;
        }
        dst.push_back('"');
        return RAD_OK;
    }

    int read_utf8_cp(uint32_t* out_cp) {
        if (p_ >= end_) return fail(RAD_E_INVAL, "unexpected end of regex");
        const uint8_t b0 = (uint8_t)s_[p_];
        if (b0 < 0x80) { *out_cp = b0; ++p_; return RAD_OK; }
        size_t len = 0;
        uint32_t cp = 0;
        if      ((b0 & 0xE0) == 0xC0) { len = 2; cp = b0 & 0x1Fu; }
        else if ((b0 & 0xF0) == 0xE0) { len = 3; cp = b0 & 0x0Fu; }
        else if ((b0 & 0xF8) == 0xF0) { len = 4; cp = b0 & 0x07u; }
        else return fail(RAD_E_INVAL, "invalid UTF-8 byte in regex");
        if (p_ + len > end_) return fail(RAD_E_INVAL, "truncated UTF-8 sequence in regex");
        for (size_t k = 1; k < len; ++k) {
            const uint8_t bk = (uint8_t)s_[p_ + k];
            if ((bk & 0xC0) != 0x80) return fail(RAD_E_INVAL, "invalid UTF-8 continuation in regex");
            cp = (cp << 6) | (bk & 0x3Fu);
        }
        const bool overlong = (len == 2 && cp < 0x80u) ||
                              (len == 3 && cp < 0x800u) ||
                              (len == 4 && cp < 0x10000u);
        if (overlong || cp > 0x10FFFFu || (cp >= 0xD800u && cp <= 0xDFFFu))
            return fail(RAD_E_INVAL, "invalid Unicode scalar value in regex");
        p_ += len;
        *out_cp = cp;
        return RAD_OK;
    }

    int parse_hex_escape(int digits, uint32_t* out_cp) {
        if (p_ + (size_t)digits > end_)
            return fail(RAD_E_INVAL, "truncated hex escape in regex");
        uint32_t v = 0;
        for (int i = 0; i < digits; ++i) {
            const char c = s_[p_++];
            if (!is_hex(c)) return fail(RAD_E_INVAL, "invalid hex escape in regex");
            v = (v << 4) | (uint32_t)hex_val(c);
        }
        if (digits == 4 && v >= 0xD800u && v <= 0xDFFFu)
            return fail(RAD_E_INVAL, "UTF-16 surrogate escape is not a valid Unicode scalar");
        *out_cp = v;
        return RAD_OK;
    }

    int parse_alt(std::string& dst) {
        std::string term;
        RAD_TRY(parse_concat(term));
        dst += term.empty() ? "\"\"" : term;
        while (p_ < end_ && s_[p_] == '|') {
            ++p_;
            std::string rhs;
            RAD_TRY(parse_concat(rhs));
            dst += " | ";
            dst += rhs.empty() ? "\"\"" : rhs;
            RAD_TRY(charge(rhs.size() + 3));
        }
        return RAD_OK;
    }

    int parse_concat(std::string& dst) {
        bool first = true;
        while (p_ < end_ && s_[p_] != ')' && s_[p_] != '|') {
            std::string piece;
            RAD_TRY(parse_quantified(piece));
            if (!first) dst.push_back(' ');
            first = false;
            dst += piece;
            RAD_TRY(charge(piece.size() + 1));
        }
        return RAD_OK;
    }

    int parse_quantified(std::string& dst) {
        RAD_TRY(parse_atom(dst));
        if (p_ >= end_) return RAD_OK;

        const char c = s_[p_];
        if (c == '*' || c == '+' || c == '?') {
            ++p_;
            dst.push_back(c);
            /* Optional non-greedy suffix (e.g. *?, +?, ??): same accepted language. */
            if (p_ < end_ && s_[p_] == '?') ++p_;
            if (p_ < end_ && (s_[p_] == '*' || s_[p_] == '+' || s_[p_] == '?'))
                return fail(RAD_E_INVAL, "stacked quantifiers in regex are not supported");
        } else if (c == '{') {
            const size_t save = p_;
            ++p_;
            if (p_ >= end_ || !('0' <= s_[p_] && s_[p_] <= '9'))
                return fail(RAD_E_INVAL, "invalid repetition quantifier at offset " + std::to_string(save));
            uint64_t lo = 0;
            while (p_ < end_ && '0' <= s_[p_] && s_[p_] <= '9') {
                lo = lo * 10 + (uint64_t)(s_[p_++] - '0');
                if (lo > kMaxRegexRepeat)
                    return fail(RAD_E_INVAL, "regex repetition count exceeds maximum of 4096");
            }
            if (p_ < end_ && s_[p_] == '}') {
                ++p_;
                dst += "{" + std::to_string(lo) + "}";
            } else if (p_ < end_ && s_[p_] == ',') {
                ++p_;
                if (p_ < end_ && s_[p_] == '}') {
                    ++p_;
                    dst += "{" + std::to_string(lo) + ",}";
                } else if (p_ < end_ && '0' <= s_[p_] && s_[p_] <= '9') {
                    uint64_t hi = 0;
                    while (p_ < end_ && '0' <= s_[p_] && s_[p_] <= '9') {
                        hi = hi * 10 + (uint64_t)(s_[p_++] - '0');
                        if (hi > kMaxRegexRepeat)
                            return fail(RAD_E_INVAL, "regex repetition count exceeds maximum of 4096");
                    }
                    if (p_ >= end_ || s_[p_] != '}')
                        return fail(RAD_E_INVAL, "unterminated repetition quantifier in regex");
                    ++p_;
                    if (hi < lo)
                        return fail(RAD_E_INVAL, "regex repetition minimum exceeds maximum");
                    dst += "{" + std::to_string(lo) + "," + std::to_string(hi) + "}";
                } else {
                    return fail(RAD_E_INVAL, "invalid repetition quantifier in regex");
                }
            } else {
                return fail(RAD_E_INVAL, "unterminated repetition quantifier in regex");
            }
            if (p_ < end_ && s_[p_] == '?') ++p_;
            if (p_ < end_ && (s_[p_] == '*' || s_[p_] == '+' || s_[p_] == '?'))
                return fail(RAD_E_INVAL, "stacked quantifiers in regex are not supported");
        }
        return RAD_OK;
    }

    int parse_class_escape(bool allow_shorthand, std::string& dst,
                           bool* is_shorthand, uint32_t* out_cp) {
        if (p_ >= end_) return fail(RAD_E_INVAL, "trailing backslash in regex character class");
        uint32_t e = 0;
        RAD_TRY(read_utf8_cp(&e));
        switch (e) {
            case 'd':
                if (!allow_shorthand) return fail(RAD_E_INVAL, "shorthand class cannot be a range endpoint");
                dst += "0-9"; *is_shorthand = true; return RAD_OK;
            case 'w':
                if (!allow_shorthand) return fail(RAD_E_INVAL, "shorthand class cannot be a range endpoint");
                dst += "a-zA-Z0-9_"; *is_shorthand = true; return RAD_OK;
            case 's':
                if (!allow_shorthand) return fail(RAD_E_INVAL, "shorthand class cannot be a range endpoint");
                dst += " \\t\\r\\n\\x0c\\x0b"; *is_shorthand = true; return RAD_OK;
            case 'D': case 'W': case 'S':
                if (!allow_shorthand) return fail(RAD_E_INVAL, "shorthand class cannot be a range endpoint");
                return fail(RAD_E_UNSUPPORTED,
                            "negated shorthand escapes (\\D, \\W, \\S) inside [...] are not supported");
            case 'n': *out_cp = '\n'; return RAD_OK;
            case 'r': *out_cp = '\r'; return RAD_OK;
            case 't': *out_cp = '\t'; return RAD_OK;
            case 'f': *out_cp = '\f'; return RAD_OK;
            case 'v': *out_cp = '\v'; return RAD_OK;
            case 'b': *out_cp = 0x08; return RAD_OK;
            case '0': *out_cp = 0x00; return RAD_OK;
            case 'x': return parse_hex_escape(2, out_cp);
            case 'u': return parse_hex_escape(4, out_cp);
            default:
                if (is_ascii_alpha(e) || ('1' <= e && e <= '9')) {
                    return fail(RAD_E_UNSUPPORTED,
                                std::string("unsupported regex escape \\") + (char)e);
                }
                *out_cp = e;
                return RAD_OK;
        }
    }

    int parse_class(std::string& dst) {
        ++p_;  /* consume '[' */
        bool neg = false;
        if (p_ < end_ && s_[p_] == '^') { neg = true; ++p_; }
        dst += neg ? "[^" : "[";
        bool any = false;
        bool first = true;
        while (p_ < end_) {
            if (s_[p_] == ']' && !first) {
                ++p_;
                if (!any) return fail(RAD_E_INVAL, "empty character class in regex");
                dst.push_back(']');
                return RAD_OK;
            }
            first = false;
            any = true;

            /* Parse one class item (either a shorthand set or a single codepoint, possibly a range). */
            bool is_shorthand = false;
            uint32_t lo = 0;
            if (s_[p_] == '\\') {
                ++p_;
                RAD_TRY(parse_class_escape(true, dst, &is_shorthand, &lo));
            } else {
                RAD_TRY(read_utf8_cp(&lo));
            }
            if (is_shorthand) continue;

            RAD_TRY(emit_class_char(lo, dst));
            if (p_ + 1 < end_ && s_[p_] == '-' && s_[p_ + 1] != ']') {
                ++p_;  /* consume '-' */
                uint32_t hi = 0;
                if (s_[p_] == '\\') {
                    ++p_;
                    bool dummy = false;
                    RAD_TRY(parse_class_escape(false, dst, &dummy, &hi));
                } else {
                    RAD_TRY(read_utf8_cp(&hi));
                }
                if (hi < lo) return fail(RAD_E_INVAL, "character range out of order in regex");
                dst.push_back('-');
                RAD_TRY(emit_class_char(hi, dst));
            }
        }
        return fail(RAD_E_INVAL, "unterminated character class '[' in regex");
    }

    int parse_atom(std::string& dst) {
        if (p_ >= end_) return fail(RAD_E_INVAL, "unexpected end of regex");
        const char c = s_[p_];
        if (c == '*' || c == '+' || c == '?' || c == '{')
            return fail(RAD_E_INVAL, "quantifier with nothing to repeat at offset " + std::to_string(p_));
        if (c == '^' || c == '$')
            return fail(RAD_E_UNSUPPORTED, "mid-pattern anchors (^ or $) are not supported in regex");
        if (c == '(') {
            if (++depth_ > kMaxRegexDepth)
                return fail(RAD_E_INVAL, "regex parentheses nest deeper than 64 levels");
            ++p_;
            if (p_ < end_ && s_[p_] == '?') {
                if (p_ + 1 < end_ && s_[p_ + 1] == ':') {
                    p_ += 2;
                } else {
                    return fail(RAD_E_UNSUPPORTED,
                                "unsupported regex group construct '(?...' (only '(?:...)' is supported)");
                }
            }
            std::string inner;
            RAD_TRY(parse_alt(inner));
            if (p_ >= end_ || s_[p_] != ')')
                return fail(RAD_E_INVAL, "unterminated '(' in regex");
            ++p_;
            --depth_;
            dst += "(" + inner + ")";
            return RAD_OK;
        }
        if (c == '[') return parse_class(dst);
        if (c == '.') {
            ++p_;
            dst += "[^\\r\\n]";
            return RAD_OK;
        }
        if (c == '\\') {
            ++p_;
            if (p_ >= end_) return fail(RAD_E_INVAL, "trailing backslash at end of regex");
            uint32_t e = 0;
            RAD_TRY(read_utf8_cp(&e));
            switch (e) {
                case 'd': dst += "[0-9]"; return RAD_OK;
                case 'D': dst += "[^0-9]"; return RAD_OK;
                case 'w': dst += "[a-zA-Z0-9_]"; return RAD_OK;
                case 'W': dst += "[^a-zA-Z0-9_]"; return RAD_OK;
                case 's': dst += "[ \\t\\r\\n\\x0c\\x0b]"; return RAD_OK;
                case 'S': dst += "[^ \\t\\r\\n\\x0c\\x0b]"; return RAD_OK;
                case 'n': dst += "\"\\n\""; return RAD_OK;
                case 'r': dst += "\"\\r\""; return RAD_OK;
                case 't': dst += "\"\\t\""; return RAD_OK;
                case 'f': dst += "\"\\x0c\""; return RAD_OK;
                case 'v': dst += "\"\\x0b\""; return RAD_OK;
                case 'x': { uint32_t cp = 0; RAD_TRY(parse_hex_escape(2, &cp)); return emit_literal_cp(cp, dst); }
                case 'u': { uint32_t cp = 0; RAD_TRY(parse_hex_escape(4, &cp)); return emit_literal_cp(cp, dst); }
                case 'b': case 'B': case 'A': case 'Z': case 'z':
                    return fail(RAD_E_UNSUPPORTED,
                                std::string("zero-width regex assertion \\") + (char)e + " is not supported");
                case '0': case '1': case '2': case '3': case '4':
                case '5': case '6': case '7': case '8': case '9':
                    return fail(RAD_E_UNSUPPORTED, "regex backreferences are not supported");
                default:
                    if (is_ascii_alpha(e)) {
                        return fail(RAD_E_UNSUPPORTED,
                                    std::string("unsupported regex escape \\") + (char)e);
                    }
                    return emit_literal_cp(e, dst);
            }
        }
        uint32_t cp = 0;
        RAD_TRY(read_utf8_cp(&cp));
        return emit_literal_cp(cp, dst);
    }
};

}  /* namespace */

int grammar_from_choice(const std::vector<std::string>& choices, std::string* out_gbnf,
                        std::string* err) {
    if (!out_gbnf) return RAD_E_INVAL;
    if (choices.empty()) {
        if (err) *err = "choice list must not be empty";
        return RAD_E_INVAL;
    }
    if (choices.size() > kMaxChoices) {
        if (err) *err = "choice list exceeds maximum of " + std::to_string(kMaxChoices) + " entries";
        return RAD_E_INVAL;
    }
    size_t total = 0;
    for (const auto& c : choices) {
        if (c.size() > kMaxChoiceBytes - total) {
            if (err) *err = "choice list exceeds maximum total size of 1 MiB";
            return RAD_E_INVAL;
        }
        total += c.size();
    }
    std::string out = "root ::= ";
    for (size_t i = 0; i < choices.size(); ++i) {
        if (i > 0) out += " | ";
        if (!append_gbnf_quoted(out, choices[i], err)) return RAD_E_INVAL;
    }
    out.push_back('\n');
    *out_gbnf = std::move(out);
    return RAD_OK;
}

int grammar_from_regex(const std::string& pattern, std::string* out_gbnf, std::string* err) {
    if (!out_gbnf) return RAD_E_INVAL;
    RegexToGbnf conv(pattern, out_gbnf, err);
    return conv.run();
}

/* ================================================================== the GBNF backend */

namespace {

class GbnfBackend : public GrammarBackend {
public:
    explicit GbnfBackend(std::unique_ptr<GbnfGrammar> g) : g_(std::move(g)) {}

    int  accept_token(int32_t token) override { return g_->accept_token(token); }
    int  fill_mask(uint32_t* m, int64_t n) const override { return g_->fill_mask(m, n); }
    bool complete() const override { return g_->complete(); }
    bool constrains() const override { return !g_->awaiting_trigger(); }
    uint64_t masks_walked() const override { return g_->masks_walked(); }

    /* The state is a stack set and a carried UTF-8 partial, both copyable, so a rewind is a copy
     * whose cost does not depend on how far the window went. */
    bool can_speculate() const override { return true; }
    int  push_state() override { g_->push_state(); return RAD_OK; }
    int  rollback() override   { return g_->rollback(); }

private:
    std::unique_ptr<GbnfGrammar> g_;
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

    *out = std::make_unique<GbnfBackend>(std::move(g));
    return RAD_OK;
}

}  /* namespace */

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
