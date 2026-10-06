#include "anth.h"
#include "json_partial.h"
#include "rad_internal.h"

#include <nlohmann/json.hpp>

#include <cstring>

namespace rad {
namespace server {

/* ================================================================== errors */

std::string anthropic_error_body(const ApiError& e) {
    /* The `type` follows the STATUS, the way Anthropic's own errors do: a refusal this server
     * carries as an invalid_request_error is one for Anthropic too, a 429 is an overloaded_error
     * and a 5xx is an api_error. The message is the sentence the OpenAI envelope carries,
     * because the refusal is the same refusal. */
    const char* t = "api_error";
    switch (e.status) {
    case 400: t = "invalid_request_error"; break;
    case 401: t = "authentication_error";  break;
    case 404: t = "not_found_error";       break;
    case 429: t = "overloaded_error";      break;
    default:  break;
    }
    json inner;
    inner["type"] = t;
    inner["message"] = e.message;
    json o;
    o["type"] = "error";
    o["error"] = std::move(inner);
    return o.dump();
}

const char* stop_reason_anthropic(Finish f) {
    switch (f) {
    case Finish::Length:     return "max_tokens";
    case Finish::StopString: return "stop_sequence";
    case Finish::ToolCalls:  return "tool_use";
    default:                 return "end_turn";
    }
}

/* ================================================================== the message body */

std::string messages_body(const OaiRequest& r, const std::vector<ChoiceOut>& choices,
                          const UsageOut& u, const TimingsOut& t) {
    const ChoiceOut& c = choices.front();

    /* The content blocks in the order the reply produced them: the reasoning block first when
     * there was one, the text, then the calls. A reply that carried nothing -- a stop at the
     * first token -- is a message with no blocks, as Anthropic sends it. */
    json content = json::array();
    if (!c.msg.reasoning.empty()) {
        json b;
        b["type"] = "thinking";
        b["thinking"] = c.msg.reasoning;
        content.push_back(std::move(b));
    }
    if (!c.msg.content.empty()) {
        json b;
        b["type"] = "text";
        b["text"] = c.msg.content;
        content.push_back(std::move(b));
    }
    for (const auto& tc : c.msg.tool_calls) {
        /* The call reached here with complete arguments -- the half-finished ones were cleared
         * to content before the body was asked for -- so the parse cannot fail. It is still
         * parsed, because a tool_use's input is an object and its arguments arrived as text. */
        json input = json::parse(tc.arguments, nullptr, false);
        if (input.is_discarded()) input = json::object();
        json b;
        b["type"] = "tool_use";
        b["id"] = tc.id;
        b["name"] = tc.name;
        b["input"] = std::move(input);
        content.push_back(std::move(b));
    }

    /* The split Anthropic keeps: the input excluding what the cache supplied, the cache reads
     * apart, the creation half zero because this server does not write cache entries. */
    json usage;
    usage["input_tokens"] = u.prompt - u.cached;
    usage["output_tokens"] = u.completion;
    usage["cache_creation_input_tokens"] = 0;
    usage["cache_read_input_tokens"] = u.cached;
    if (u.reasoning >= 0) {
        json det;
        det["thinking_tokens"] = u.reasoning;
        usage["output_tokens_details"] = std::move(det);
    }

    json o;
    o["id"] = r.id;
    o["type"] = "message";
    o["role"] = "assistant";
    o["model"] = r.model;
    o["content"] = std::move(content);
    o["stop_reason"] = stop_reason_anthropic(c.finish);
    if (c.stop_str.empty()) o["stop_sequence"] = nullptr;
    else o["stop_sequence"] = c.stop_str;
    o["usage"] = std::move(usage);
    if (t.valid) o["timings"] = timings_json(t);
    return o.dump();
}

/* ================================================================== the parse */

namespace {

/* The request's own top level. Everything else is a 400 that names the key, through the same
 * policy oai.h states: refused, not ignored. */
const char* kMessagesKeys[] = {
    "model", "messages", "system", "tools", "tool_choice", "stop_sequences",
    "max_tokens", "temperature", "top_p", "top_k", "stream", "thinking", "speed",
};

/* The labels the API carries and that do nothing anywhere here: routing, bookkeeping, the
 * billing and geography headers the SDKs add. Named so that "we ignore it" is a decision.
 * context_management asks the server to edit the conversation's own history (clear old tool
 * uses past a token trigger); a server that does not rewrite history answers the same
 * generation, and the client -- which sends it -- keeps its window with its own compaction,
 * so the policy is a token-saving no-op here rather than a refusal that stops the client.
 * output_config carries the client's effort policy ({"effort": "low"|"medium"|"high"|"xhigh"});
 * the sampler has no effort knob, and the client sends the policy as a quality hint, not a
 * contract -- a reply it can work with is the reply at the effort the model runs at. */
const char* kInertMessages[] = {
    "metadata", "service_tier", "billing_headers", "inference_geo_id",
    "context_management", "output_config",
};

struct RejectedMsg { const char* key; const char* why; };
const RejectedMsg kRejectedMessages[] = {
    { "logprobs",     "per-token logprobs are not implemented at any endpoint" },
    { "top_logprobs", "per-token logprobs are not implemented at any endpoint" },
    { "mcp_servers",  "MCP servers are not implemented; the tools they would expose can be sent "
                      "in `tools` and their results back as tool_result blocks" },
    { "container",    "the code execution container is not implemented" },
    { "betas",        "the beta feature flags are read from the `anthropic-beta` header, which "
                      "this endpoint takes and does not act on" },
};

#define ARRN(a) (sizeof(a) / sizeof((a)[0]))

bool in_list(const char* const* list, size_t n, const std::string& k) {
    for (size_t i = 0; i < n; ++i) if (k == list[i]) return true;
    return false;
}

int vet_messages_keys(const json& b, ApiError* err) {
    for (auto it = b.begin(); it != b.end(); ++it) {
        const std::string& k = it.key();
        if (in_list(kInertMessages, ARRN(kInertMessages), k)) continue;
        if (in_list(kMessagesKeys, ARRN(kMessagesKeys), k)) continue;
        for (const auto& r : kRejectedMessages)
            if (k == r.key) { *err = err_unsupported(k, r.why); return RAD_E_UNSUPPORTED; }
        *err = err_unsupported(
            k, "unrecognised parameter for this endpoint. A parameter the server does not "
               "implement is refused rather than ignored, so that a request that returns 200 "
               "means every field of it was honoured");
        return RAD_E_INVAL;
    }
    return RAD_OK;
}

/* An image block lowered to the data: URL the OpenAI side reads. A base64 source is the whole
 * story; a url source is passed through and refused with the same sentence the OpenAI side
 * refuses it with when the server does not fetch remote URLs. */
int image_url(const json& blk, std::string* url, ApiError* err) {
    auto s = blk.find("source");
    if (s == blk.end() || !s->is_object()) {
        *err = err_bad("messages[].content[].source", "an image block needs a `source`");
        return RAD_E_INVAL;
    }
    const std::string type = s->value("type", "");
    if (type == "base64") {
        const std::string media = s->value("media_type", "image/png");
        const std::string data  = s->value("data", "");
        if (data.empty()) {
            *err = err_bad("messages[].content[].source.data", "is empty");
            return RAD_E_INVAL;
        }
        *url = "data:" + media + ";base64," + data;
        return RAD_OK;
    }
    if (type == "url") {
        const std::string u = s->value("url", "");
        if (u.empty()) {
            *err = err_bad("messages[].content[].source.url", "is empty");
            return RAD_E_INVAL;
        }
        *url = u;
        return RAD_OK;
    }
    *err = err_bad("messages[].content[].source.type",
                   "must be \"base64\" or \"url\", got \"" + type + "\"");
    return RAD_E_INVAL;
}

/* The tool_result block's content, a string or an array of text and image blocks, lowered to
 * the string-or-parts content a tool message carries. */
int tool_result_content(const json& blk, json* out, ApiError* err) {
    auto c = blk.find("content");
    if (c == blk.end() || c->is_null()) {
        *out = std::string();
        return RAD_OK;
    }
    if (c->is_string()) { *out = *c; return RAD_OK; }
    if (!c->is_array()) {
        *err = err_bad("messages[].content[].content",
                       "a tool_result's content is a string or an array of text and image blocks");
        return RAD_E_INVAL;
    }
    json parts = json::array();
    for (const auto& p : *c) {
        const std::string type = p.value("type", "");
        if (type == "text") {
            json t;
            t["type"] = "text";
            if (!p.contains("text") || !p.at("text").is_string()) {
                *err = err_bad("messages[].content[].content[].text", "expected a string");
                return RAD_E_INVAL;
            }
            t["text"] = p.at("text");
            parts.push_back(std::move(t));
        } else if (type == "image") {
            std::string url;
            RAD_TRY(image_url(p, &url, err));
            json t;
            t["type"] = "image_url";
            json iu;
            iu["url"] = url;
            t["image_url"] = std::move(iu);
            parts.push_back(std::move(t));
        } else {
            *err = err_bad("messages[].content[].content[]",
                           "a tool_result carries text and image blocks only, got \"" + type + "\"");
            return RAD_E_INVAL;
        }
    }
    *out = std::move(parts);
    return RAD_OK;
}

/* A system text, a string or an array of text blocks: the top-level `system` field and a
 * mid-conversation system message spell it the same way. `where` names the field in the error. */
int system_text(const json& sys, const char* where, std::string* out, ApiError* err) {
    std::string s;
    if (sys.is_string()) {
        s = sys.get<std::string>();
    } else if (sys.is_array()) {
        for (const auto& blk : sys) {
            if (!blk.is_object() || blk.value("type", "") != "text" ||
                !blk.contains("text") || !blk.at("text").is_string()) {
                *err = err_bad(where, "a system text is a string or an array of "
                                      "{\"type\":\"text\",\"text\":...} blocks");
                return RAD_E_INVAL;
            }
            s += blk.at("text").get<std::string>();
        }
    } else {
        *err = err_bad(where, "is a string or an array of text blocks");
        return RAD_E_INVAL;
    }
    *out = std::move(s);
    return RAD_OK;
}

/* One message lowered to the OpenAI shape the template reads. User messages come back as one or
 * more messages -- a tool_result is its own tool message, in block order, and the text around
 * them stays a user message. Assistant messages come back as one, with the tool calls on it and
 * the thinking in reasoning_content, the field the vendored chat layer renders for earlier
 * turns. A system message comes back as a user message at its position: the templates read a
 * system message only where it leads, and a system message elsewhere in the conversation is the
 * conversation's content where it sits, not a preamble. (The leading run is the caller's to
 * read; it joins the system block ahead of the conversation.) */
int lower_message(const json& m, json* out_msgs, ApiError* err) {
    const std::string role = m.value("role", "");
    if (role == "system") {
        /* A system message at its position in the conversation, the mid-conversation-system
         * spelling the clients that carry the beta send: an instruction where it sits -- a
         * reminder re-sent at its place, the user's own input surfaced mid-turn -- not a
         * preamble. The templates read a system message only where it leads, so the
         * instruction lowers to the conversation's own role at its position: a user message,
         * in place, where the client put it. */
        auto cit = m.find("content");
        if (cit == m.end()) {
            *err = err_bad("messages[].content", "is required");
            return RAD_E_INVAL;
        }
        std::string s;
        RAD_TRY(system_text(*cit, "messages[].content", &s, err));
        if (s.empty()) {
            *err = err_bad("messages[].content", "must not be empty");
            return RAD_E_INVAL;
        }
        json msg;
        msg["role"] = "user";
        msg["content"] = s;
        out_msgs->push_back(std::move(msg));
        return RAD_OK;
    }
    if (role != "user" && role != "assistant") {
        *err = err_bad("messages[].role", "must be \"user\", \"assistant\" or \"system\", got \"" +
                                           role + "\"");
        return RAD_E_INVAL;
    }

    auto cit = m.find("content");
    if (cit == m.end()) {
        *err = err_bad("messages[].content", "is required");
        return RAD_E_INVAL;
    }
    if (cit->is_string()) {
        if (cit->get<std::string>().empty()) {
            *err = err_bad("messages[].content", "must not be empty");
            return RAD_E_INVAL;
        }
        json msg;
        msg["role"] = role;
        msg["content"] = *cit;
        out_msgs->push_back(std::move(msg));
        return RAD_OK;
    }
    if (!cit->is_array()) {
        *err = err_bad("messages[].content", "is a string or an array of content blocks");
        return RAD_E_INVAL;
    }

    if (role == "user") {
        json parts = json::array();
        bool any = false;
        auto flush = [&]() -> int {
            if (parts.empty()) return RAD_OK;
            json msg;
            msg["role"] = "user";
            msg["content"] = parts;
            parts = json::array();
            any = true;
            out_msgs->push_back(std::move(msg));
            return RAD_OK;
        };
        for (const auto& blk : *cit) {
            if (!blk.is_object()) {
                *err = err_bad("messages[].content[]", "expected a content block object");
                return RAD_E_INVAL;
            }
            const std::string type = blk.value("type", "");
            if (type == "text") {
                if (!blk.contains("text") || !blk.at("text").is_string()) {
                    *err = err_bad("messages[].content[].text", "expected a string");
                    return RAD_E_INVAL;
                }
                json t;
                t["type"] = "text";
                t["text"] = blk.at("text");
                parts.push_back(std::move(t));
            } else if (type == "image") {
                std::string url;
                RAD_TRY(image_url(blk, &url, err));
                json t;
                t["type"] = "image_url";
                json iu;
                iu["url"] = url;
                t["image_url"] = std::move(iu);
                parts.push_back(std::move(t));
            } else if (type == "tool_result") {
                RAD_TRY(flush());
                const std::string id = blk.value("tool_use_id", "");
                if (id.empty()) {
                    *err = err_bad("messages[].content[].tool_use_id", "is required");
                    return RAD_E_INVAL;
                }
                json content;
                RAD_TRY(tool_result_content(blk, &content, err));
                json msg;
                msg["role"] = "tool";
                msg["tool_call_id"] = id;
                msg["content"] = std::move(content);
                any = true;
                out_msgs->push_back(std::move(msg));
            } else {
                *err = err_bad("messages[].content[].type",
                               "a user message carries text, image and tool_result blocks, got "
                               "\"" + type + "\"");
                return RAD_E_INVAL;
            }
        }
        RAD_TRY(flush());
        if (!any) {
            *err = err_bad("messages[].content", "must not be empty");
            return RAD_E_INVAL;
        }
        return RAD_OK;
    }

    /* assistant */
    std::string text, reasoning;
    json calls = json::array();
    bool any = false;    /* at least one accepted block, so the message is not empty */
    bool kept = false;   /* something the template can render, so the message survives */
    for (const auto& blk : *cit) {
        if (!blk.is_object()) {
            *err = err_bad("messages[].content[]", "expected a content block object");
            return RAD_E_INVAL;
        }
        const std::string type = blk.value("type", "");
        if (type == "text") {
            if (!blk.contains("text") || !blk.at("text").is_string()) {
                *err = err_bad("messages[].content[].text", "expected a string");
                return RAD_E_INVAL;
            }
            text += blk.at("text").get<std::string>();
            any = kept = true;
        } else if (type == "thinking") {
            if (!blk.contains("thinking") || !blk.at("thinking").is_string()) {
                *err = err_bad("messages[].content[].thinking", "expected a string");
                return RAD_E_INVAL;
            }
            reasoning += blk.at("thinking").get<std::string>();
            any = kept = true;
        } else if (type == "redacted_thinking") {
            /* Its data is an opaque the caller must echo back and the template cannot read;
             * keeping it would only make the next request's template 400 on it. */
            any = true;
        } else if (type == "tool_use") {
            const std::string id = blk.value("id", "");
            const std::string name = blk.value("name", "");
            if (id.empty()) { *err = err_bad("messages[].content[].id", "a tool_use needs its id"); return RAD_E_INVAL; }
            if (name.empty()) { *err = err_bad("messages[].content[].name", "a tool_use needs its name"); return RAD_E_INVAL; }
            auto in = blk.find("input");
            if (in == blk.end() || !in->is_object()) {
                *err = err_bad("messages[].content[].input", "a tool_use's input is a JSON object");
                return RAD_E_INVAL;
            }
            json f;
            f["name"] = name;
            f["arguments"] = in->dump();
            json tc;
            tc["id"] = id;
            tc["type"] = "function";
            tc["function"] = std::move(f);
            calls.push_back(std::move(tc));
            any = kept = true;
        } else {
            *err = err_bad("messages[].content[].type",
                           "an assistant message carries text, thinking, redacted_thinking and "
                           "tool_use blocks, got \"" + type + "\"");
            return RAD_E_INVAL;
        }
    }
    if (!any) {
        *err = err_bad("messages[].content", "must not be empty");
        return RAD_E_INVAL;
    }
    if (!kept) {
        /* A turn of redacted_thinking only: nothing the template can render, so it is dropped
         * rather than sent as a message the template side refuses. */
        return RAD_OK;
    }
    json msg;
    msg["role"] = "assistant";
    if (!text.empty()) msg["content"] = text;
    if (!reasoning.empty()) msg["reasoning_content"] = reasoning;
    if (!calls.empty()) msg["tool_calls"] = std::move(calls);
    out_msgs->push_back(std::move(msg));
    return RAD_OK;
}

}  /* namespace */

int parse_messages_request(const std::string& body, const OaiDeps& d, const OaiLimits& lim,
                           OaiRequest* out, ApiError* err) {
    json b;
    RAD_TRY(parse_request_object(body, lim, &b, err));
    RAD_TRY(vet_messages_keys(b, err));

    std::string model = lim.model_id;
    {
        auto mit = b.find("model");
        if (mit == b.end() || mit->is_null()) {
            *err = err_bad("model", "is required");
            return RAD_E_INVAL;
        }
        if (!get_str(b, "model", &model, err)) return RAD_E_INVAL;
    }
    if (model.empty()) model = lim.model_id;

    /* max_tokens is REQUIRED and >= 1: the API makes it so, because without it a caller cannot
     * tell a model that ran to the context ceiling from one that stopped on its own. */
    int64_t max_tokens = 0;
    {
        auto it = b.find("max_tokens");
        if (it == b.end() || it->is_null()) {
            *err = err_bad("max_tokens", "is required");
            return RAD_E_INVAL;
        }
        if (!get_int(b, "max_tokens", &max_tokens, err)) return RAD_E_INVAL;
        if (max_tokens < 1) {
            *err = err_bad("max_tokens", "must be >= 1");
            return RAD_E_INVAL;
        }
    }

    bool stream = false;
    if (!get_bool(b, "stream", &stream, err)) return RAD_E_INVAL;

    /* The sampler fields, in the API's ranges: temperature tops out at 1, top_p and top_k are
     * the same bounds the sampler table already refuses past. */
    double dval;
    int64_t ival;
    auto mit = b.find("temperature");
    if (mit != b.end() && !mit->is_null()) {
        if (!get_num(b, "temperature", &dval, err)) return RAD_E_INVAL;
        if (dval < 0.0 || dval > 1.0) {
            *err = err_bad("temperature", "must be in [0, 1], got " + std::to_string(dval));
            return RAD_E_INVAL;
        }
    }
    auto pit = b.find("top_p");
    if (pit != b.end() && !pit->is_null()) {
        if (!get_num(b, "top_p", &dval, err)) return RAD_E_INVAL;
        if (dval <= 0.0 || dval > 1.0) {
            *err = err_bad("top_p", "must be in (0, 1]");
            return RAD_E_INVAL;
        }
    }
    auto kit = b.find("top_k");
    if (kit != b.end() && !kit->is_null()) {
        if (!get_int(b, "top_k", &ival, err)) return RAD_E_INVAL;
        if (ival < 0) {
            *err = err_bad("top_k", "must be >= 0");
            return RAD_E_INVAL;
        }
    }

    json stops = json::array();
    auto sst = b.find("stop_sequences");
    if (sst != b.end() && !sst->is_null()) {
        if (!sst->is_array()) {
            *err = err_bad("stop_sequences", "expected an array of strings");
            return RAD_E_INVAL;
        }
        for (const auto& s : *sst) {
            if (!s.is_string()) {
                *err = err_bad("stop_sequences", "expected an array of strings");
                return RAD_E_INVAL;
            }
            stops.push_back(s);
        }
    }

    /* The thinking block's three types, onto the spellings the OpenAI side reads. `adaptive`
     * says "reason, and stop when the answer does not need more" -- the enable without the
     * budget. */
    json think = json::object();
    auto tt = b.find("thinking");
    if (tt != b.end() && !tt->is_null()) {
        if (!tt->is_object()) {
            *err = err_bad("thinking", "expected an object with a `type`");
            return RAD_E_INVAL;
        }
        const std::string type = tt->value("type", "");
        if (type != "enabled" && type != "disabled" && type != "adaptive") {
            *err = err_bad("thinking.type", "must be \"enabled\", \"disabled\" or \"adaptive\","
                                             " got \"" + type + "\"");
            return RAD_E_INVAL;
        }
        if (type == "disabled") {
            think["enable_thinking"] = false;
        } else if (type == "adaptive") {
            think["enable_thinking"] = true;
        } else {
            int64_t budget = 0;
            auto bt = tt->find("budget_tokens");
            if (bt == tt->end() || bt->is_null()) {
                *err = err_bad("thinking.budget_tokens", "is required when thinking.type is "
                                                          "\"enabled\"");
                return RAD_E_INVAL;
            }
            if (!get_int(*tt, "budget_tokens", &budget, err)) return RAD_E_INVAL;
            if (budget < 1024) {
                *err = err_bad("thinking.budget_tokens", "must be at least 1024, got " +
                                                           std::to_string(budget));
                return RAD_E_INVAL;
            }
            think["enable_thinking"] = true;
            think["thinking_token_budget"] = budget;
        }
    }

    /* The tools, lowered to the function shape the template builds its call syntax from. The
     * input_schema is the parameters: a JSON Schema object, and the same one the grammar path
     * compiles when the template asks for it. */
    json tools = json::array();
    auto tolit = b.find("tools");
    if (tolit != b.end() && !tolit->is_null()) {
        if (!tolit->is_array()) {
            *err = err_bad("tools", "expected an array");
            return RAD_E_INVAL;
        }
        std::vector<std::string> names;
        for (const auto& t : *tolit) {
            if (!t.is_object()) {
                *err = err_bad("tools[]", "expected an object with `name` and `input_schema`");
                return RAD_E_INVAL;
            }
            const std::string name = t.value("name", "");
            if (name.empty()) {
                *err = err_bad("tools[].name", "is required");
                return RAD_E_INVAL;
            }
            names.push_back(name);
            auto is = t.find("input_schema");
            if (is == t.end() || !is->is_object()) {
                *err = err_bad("tools[].input_schema", "a tool needs its input_schema");
                return RAD_E_INVAL;
            }
            json f;
            f["name"] = name;
            if (t.contains("description") && t.at("description").is_string())
                f["description"] = t.at("description");
            f["parameters"] = *is;
            json o;
            o["type"] = "function";
            o["function"] = std::move(f);
            tools.push_back(std::move(o));
        }
        for (size_t i = 0; i < names.size(); ++i)
            for (size_t j = i + 1; j < names.size(); ++j)
                if (names[i] == names[j]) {
                    *err = err_bad("tools[].name", "tools must be unique by name, and \"" +
                                                    names[i] + "\" is named twice");
                    return RAD_E_INVAL;
                }
    }

    /* The tool_choice, onto the spellings the OpenAI side reads. `any` and a named tool land on
     * the forced-call path, which the OpenAI side refuses with its own sentence -- the same
     * refusal, in the envelope the caller reads. */
    json tool_choice = json("auto");
    auto tct = b.find("tool_choice");
    if (tct != b.end() && !tct->is_null()) {
        if (tct->is_string()) {
            const std::string v = tct->get<std::string>();
            if (v == "auto") tool_choice = "auto";
            else if (v == "any") tool_choice = "required";
            else if (v == "none") tool_choice = "none";
            else {
                *err = err_bad("tool_choice", "must be \"auto\", \"any\", \"none\" or an object, "
                                               "got \"" + v + "\"");
                return RAD_E_INVAL;
            }
        } else if (tct->is_object()) {
            const std::string v = tct->value("type", "");
            if (v == "tool") {
                const std::string name = tct->value("name", "");
                if (name.empty()) {
                    *err = err_bad("tool_choice.name", "a named tool_choice needs its name");
                    return RAD_E_INVAL;
                }
                json f;
                f["name"] = name;
                json o;
                o["type"] = "function";
                o["function"] = std::move(f);
                tool_choice = std::move(o);
            } else {
                *err = err_bad("tool_choice", "an object tool_choice is {\"type\":\"tool\","
                                               "\"name\":...}");
                return RAD_E_INVAL;
            }
        } else {
            *err = err_bad("tool_choice", "expected a string or an object");
            return RAD_E_INVAL;
        }
    }

    /* speed: `standard` is the tier this server runs, `fast` the one it does not. */
    auto sp = b.find("speed");
    if (sp != b.end() && !sp->is_null()) {
        if (!sp->is_string() || sp->get<std::string>() != "standard") {
            *err = err_unsupported("speed", "the \"fast\" speed tier is not implemented; send "
                                             "\"standard\"");
            return RAD_E_UNSUPPORTED;
        }
    }

    /* The system text, a string or an array of text blocks. The `system` field and any system
     * messages at the head of the conversation are one leading block ahead of the conversation:
     * the templates read a system message only where it leads. A system message elsewhere in
     * the conversation is the conversation's content at its position; lower_message renders
     * it in place. */
    std::string lead;
    auto sys = b.find("system");
    if (sys != b.end() && !sys->is_null()) {
        RAD_TRY(system_text(*sys, "system", &lead, err));
    }

    auto mit2 = b.find("messages");
    if (mit2 == b.end() || mit2->is_null()) {
        *err = err_bad("messages", "is required");
        return RAD_E_INVAL;
    }
    if (!mit2->is_array() || mit2->empty()) {
        *err = err_bad("messages", "must be a non-empty array");
        return RAD_E_INVAL;
    }
    const std::string last_role = mit2->back().value("role", std::string());
    if (last_role != "user" && last_role != "system") {
        *err = err_bad("messages", "the last message must be from the user, or a mid-conversation "
                                   "system message");
        return RAD_E_INVAL;
    }
    json msgs = json::array();
    auto add_lead = [&lead](const std::string& t) {
        if (!lead.empty()) lead += "\n\n";
        lead += t;
    };
    size_t i = 0;
    for (; i < mit2->size(); ++i) {
        const auto& m = (*mit2)[i];
        if (!m.is_object() || m.value("role", std::string()) != "system") break;
        auto cit = m.find("content");
        if (cit == m.end()) {
            *err = err_bad("messages[].content", "is required");
            return RAD_E_INVAL;
        }
        std::string s;
        RAD_TRY(system_text(*cit, "messages[].content", &s, err));
        if (s.empty()) {
            *err = err_bad("messages[].content", "must not be empty");
            return RAD_E_INVAL;
        }
        add_lead(s);
    }
    if (!lead.empty()) {
        json m;
        m["role"] = "system";
        m["content"] = std::move(lead);
        msgs.push_back(std::move(m));
    }
    for (; i < mit2->size(); ++i) RAD_TRY(lower_message((*mit2)[i], &msgs, err));

    /* The converted request. It carries only the fields this endpoint has a meaning for, and
     * the OpenAI parse reads the deployment's defaults for everything it omits -- the sampler
     * the checkpoint asked for, the template's kwargs -- exactly as the OpenAI endpoint would
     * for a request that named them. */
    json ob;
    ob["model"] = model;
    ob["max_tokens"] = max_tokens;
    ob["stream"] = stream;
    if (mit != b.end() && !mit->is_null()) ob["temperature"] = dval;
    if (pit != b.end() && !pit->is_null()) ob["top_p"] = dval;
    if (kit != b.end() && !kit->is_null()) ob["top_k"] = ival;
    if (!stops.empty()) ob["stop"] = std::move(stops);
    ob["messages"] = std::move(msgs);
    if (!tools.empty()) ob["tools"] = std::move(tools);
    ob["tool_choice"] = std::move(tool_choice);
    for (auto it = think.begin(); it != think.end(); ++it) ob[it.key()] = it.value();

    OaiRequest r;
    RAD_TRY(parse_chat_request(ob.dump(), d, lim, &r, err));
    r.endpoint = Endpoint::Messages;
    r.id = random_id("msg_");
    *out = std::move(r);
    return RAD_OK;
}

/* ================================================================== the stream */

AnthDeltaStream::AnthDeltaStream(const OaiRequest& r, const IReplyParser* parser,
                                 int64_t input_tokens, int64_t cache_read)
    : reader_(parser ? parser->open() : nullptr), id_(r.id), model_(r.model),
      created_(r.created), input_tokens_(input_tokens), cache_read_(cache_read) {}

std::string AnthDeltaStream::ev(const char* name, const json& data) {
    return std::string("event: ") + name + "\ndata: " + data.dump() + "\n\n";
}

std::string AnthDeltaStream::first_chunk() {
    json usage;
    usage["input_tokens"] = input_tokens_ - cache_read_;
    usage["output_tokens"] = 0;
    usage["cache_creation_input_tokens"] = 0;
    usage["cache_read_input_tokens"] = cache_read_;
    json msg;
    msg["id"] = id_;
    msg["type"] = "message";
    msg["role"] = "assistant";
    msg["model"] = model_;
    msg["content"] = json::array();
    msg["stop_reason"] = nullptr;
    msg["stop_sequence"] = nullptr;
    msg["usage"] = std::move(usage);
    json o;
    o["type"] = "message_start";
    o["message"] = std::move(msg);
    return ev("message_start", o);
}

void AnthDeltaStream::close_open(std::string* events) {
    if (open_index_ < 0) return;
    json o;
    o["type"] = "content_block_stop";
    o["index"] = open_index_;
    events->append(ev("content_block_stop", o));
    open_index_ = -1;
    open_type_.clear();
}

int AnthDeltaStream::open_block(const char* type, const std::string& id, const std::string& name,
                                std::string* events) {
    if (open_index_ >= 0 && open_type_ == type) return open_index_;
    close_open(events);
    open_index_ = next_index_++;
    open_type_ = type;
    json block;
    if (std::strcmp(type, "tool_use") == 0) {
        block["type"] = "tool_use";
        block["id"] = id;
        block["name"] = name;
        block["input"] = json::object();
    } else if (std::strcmp(type, "thinking") == 0) {
        block["type"] = "thinking";
        block["thinking"] = "";
    } else {
        block["type"] = "text";
        block["text"] = "";
    }
    json o;
    o["type"] = "content_block_start";
    o["index"] = open_index_;
    o["content_block"] = std::move(block);
    events->append(ev("content_block_start", o));
    return open_index_;
}

/* One event per increment, in the order the reader completed them. A call opens as a tool_use
 * block with the id and name the server minted -- the parser reads the model's text and the
 * model writes no ids -- and its arguments then flow as input_json_delta. */
std::string AnthDeltaStream::push(std::string_view appended, bool is_final) {
    if (finished_) return std::string();
    std::string out;
    if (!reader_) {
        /* Nothing to parse: the text is the answer, as it arrives. */
        if (!appended.empty()) {
            last_.content.append(appended);
            const int idx = open_block("text", std::string(), std::string(), &out);
            json d;
            d["type"] = "text_delta";
            d["text"] = std::string(appended);
            json o;
            o["type"] = "content_block_delta";
            o["index"] = idx;
            o["delta"] = std::move(d);
            out += ev("content_block_delta", o);
        }
        finished_ = is_final;
        return out;
    }
    ev_.clear();
    if (!appended.empty()) reader_->feed(appended, &ev_);
    if (is_final) reader_->finish(&ev_);
    for (const ReplyDelta& d : ev_) {
        switch (d.kind) {
        case ReplyDelta::Reasoning:
            if (d.text.empty()) continue;
            last_.reasoning += d.text;
            {
                const int idx = open_block("thinking", std::string(), std::string(), &out);
                json delta;
                delta["type"] = "thinking_delta";
                delta["thinking"] = d.text;
                json o;
                o["type"] = "content_block_delta";
                o["index"] = idx;
                o["delta"] = std::move(delta);
                out += ev("content_block_delta", o);
            }
            break;
        case ReplyDelta::Content:
            if (d.text.empty()) continue;
            last_.content += d.text;
            {
                const int idx = open_block("text", std::string(), std::string(), &out);
                json delta;
                delta["type"] = "text_delta";
                delta["text"] = d.text;
                json o;
                o["type"] = "content_block_delta";
                o["index"] = idx;
                o["delta"] = std::move(delta);
                out += ev("content_block_delta", o);
            }
            break;
        case ReplyDelta::CallBegin: {
            ToolCall tc;
            tc.id   = random_id("toolu_");
            tc.name = d.text;
            last_.tool_calls.push_back(std::move(tc));
            call_block_.push_back(
                open_block("tool_use", last_.tool_calls.back().id, last_.tool_calls.back().name,
                           &out));
            break;
        }
        case ReplyDelta::CallArgs: {
            if (d.text.empty() || d.call >= call_block_.size()) continue;
            if (d.call >= last_.tool_calls.size()) continue;
            last_.tool_calls[d.call].arguments += d.text;
            json delta;
            delta["type"] = "input_json_delta";
            delta["partial_json"] = d.text;
            json o;
            o["type"] = "content_block_delta";
            o["index"] = call_block_[d.call];
            o["delta"] = std::move(delta);
            out += ev("content_block_delta", o);
            break;
        }
        case ReplyDelta::CallEnd:
            continue;
        }
    }
    if (is_final) {
        finished_ = true;
        /* The reader's message is the reply by definition; the deltas above add up to it, and
         * the ids are the ones this stream minted. */
        ParsedMessage m = reader_->message();
        for (size_t i = 0; i < m.tool_calls.size() && i < last_.tool_calls.size(); ++i)
            m.tool_calls[i].id = last_.tool_calls[i].id;
        last_ = std::move(m);
    }
    return out;
}

Finish AnthDeltaStream::adjusted_finish(Finish f) const {
    return finish_from_parsed(f, last_);
}

std::string AnthDeltaStream::final_chunk(Finish f, const char* stop_sequence,
                                         int64_t completion_tokens, const TimingsOut* t) {
    /* The generation is over, so whatever the reader was holding is resolved now. A caller that
     * already said so gets nothing twice. */
    std::string out = push(std::string_view(), true);
    /* Whatever block the last increment opened is finished with the message. */
    close_open(&out);
    json delta;
    delta["stop_reason"] = stop_reason_anthropic(adjusted_finish(f));
    if (stop_sequence && *stop_sequence) delta["stop_sequence"] = stop_sequence;
    else delta["stop_sequence"] = nullptr;
    json usage;
    usage["output_tokens"] = completion_tokens;
    json o;
    o["type"] = "message_delta";
    o["delta"] = std::move(delta);
    o["usage"] = std::move(usage);
    if (t && t->valid) o["timings"] = timings_json(*t);
    out += ev("message_delta", o);
    json s;
    s["type"] = "message_stop";
    out += ev("message_stop", s);
    return out;
}

std::string AnthDeltaStream::error_event(const ApiError& e) {
    return "event: error\ndata: " + anthropic_error_body(e) + "\n\n";
}

}  /* namespace server */
}  /* namespace rad */
