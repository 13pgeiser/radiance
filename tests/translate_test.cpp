/* tests/translate_test.cpp -- a translated request is the chat request its text would be.
 *
 * /v1/messages and /v1/responses translate their body into a chat request and hand the object to
 * the chat parser (parse_chat_object), where they used to serialise it and parse the text again:
 * milliseconds of an agent turn's time to first token for a conversation of a few hundred
 * kilobytes. Nothing a client sees may move with it. These cases hold the two forms equal: the
 * same refusals at the same bounds, the same translation, and the same request out of it.
 */
#include "server_fakes.h"

#include <string>
#include <vector>

namespace {

/* A body of `depth` nested arrays around one value, under a key. */
std::string nested(int depth) {
    return "{\"a\":" + std::string((size_t)depth, '[') + "1" + std::string((size_t)depth, ']') + "}";
}

/* A body holding exactly `values` JSON values: the object, the array and its elements. */
std::string counted(int64_t values) {
    std::string s = "{\"a\":[";
    for (int64_t i = 0; i < values - 2; ++i) s += i ? ",1" : "1";
    return s + "]}";
}

/* The two parses agree on a body: both take it or both refuse it, in the same words. */
void same_verdict(const std::string& text, const OaiLimits& lim, const char* what) {
    json parsed;
    ApiError as_text, as_object;
    const int st_text = parse_request_object(text, lim, &parsed, &as_text);
    /* The same tree, built without the bound, as a translation builds one. */
    const json tree = json::parse(text);
    const int st_object = check_request_object(tree, lim, &as_object);
    if (st_text == st_object && as_text.message == as_object.message) return;
    CHECK_EQ(st_object, st_text);
    CHECK_EQ(as_object.message, as_text.message);
    fprintf(stderr, "    %s\n", what);
}

const char* const kAnthropic[] = {
    R"({"model":"m","max_tokens":9,"stop_sequences":["END"],
        "system":[{"type":"text","text":"x-anthropic-billing-header: cc_version=1; cch=a5145;"},
                  {"type":"text","text":"Be terse."}],
        "metadata":{"user_id":"user_1_session_9"},
        "thinking":{"type":"disabled"},
        "tools":[{"name":"get","description":"d","input_schema":{"type":"object",
                  "properties":{"c":{"type":"string"},"n":{"type":"integer"}},"required":["c"]}}],
        "tool_choice":{"type":"auto","disable_parallel_tool_use":true},
        "messages":[
          {"role":"user","content":"weather?"},
          {"role":"assistant","content":[{"type":"thinking","thinking":"Look it up."},
                                         {"type":"text","text":"Looking."},
                                         {"type":"tool_use","id":"t1","name":"get","input":{"c":"P"}}]},
          {"role":"user","content":[{"type":"tool_result","tool_use_id":"t1",
                                     "content":[{"type":"text","text":"sun "},{"type":"text","text":"all day"}]},
                                    {"type":"text","text":"thanks"}]}]})",
    R"({"model":"m","max_tokens":20,"temperature":0.25,"top_p":0.5,"top_k":7,"stream":true,
        "messages":[{"role":"system","content":"first"},{"role":"user","content":"hi"},
                    {"role":"system","content":"later","clear_at":"never"},
                    {"role":"assistant","content":"The"}]})",
};

const char* const kResponses[] = {
    R"({"model":"m","instructions":"Be brief.","max_output_tokens":12,"top_k":4,"temperature":0.5,
        "reasoning":{"effort":"low"},
        "tools":[{"type":"function","name":"read","parameters":{"type":"object",
                  "properties":{"path":{"type":"string"}},"required":["path"]}},
                 {"type":"namespace","name":"fs","tools":[{"type":"function","name":"ls",
                  "parameters":{"type":"object","properties":{}}}]},
                 {"type":"web_search"}],
        "tool_choice":"auto",
        "input":[{"role":"user","content":[{"type":"input_text","text":"read a"}]},
                 {"type":"reasoning","summary":[{"type":"summary_text","text":"I should read."}]},
                 {"type":"function_call","call_id":"c1","name":"read","arguments":"{\"path\":\"a\"}"},
                 {"type":"function_call_output","call_id":"c1","output":"contents of a"},
                 {"type":"message","role":"user","content":"now ls"}]})",
    R"({"model":"m","input":"hi","text":{"format":{"type":"json_schema","name":"s",
        "schema":{"type":"object","properties":{"n":{"type":"integer"}},"required":["n"]}}},
        "top_k":3})",
};

/* The fields of a parsed request a client's answer depends on. */
void same_request(const OaiRequest& a, const OaiRequest& b, const char* body) {
    const bool same =
        a.model == b.model && a.stream == b.stream && a.n == b.n && a.max_tokens == b.max_tokens &&
        a.stop == b.stop && a.n_client_stops == b.n_client_stops && a.continued == b.continued &&
        a.stops_after == b.stops_after && a.tools_present == b.tools_present &&
        a.n_messages == b.n_messages && a.n_tools == b.n_tools && a.last_user == b.last_user &&
        a.preserved_tokens == b.preserved_tokens && a.prompts.size() == b.prompts.size() &&
        (a.prompts.empty() || (a.prompts[0].text == b.prompts[0].text &&
                               a.prompts[0].tokens == b.prompts[0].tokens)) &&
        a.sp.temp == b.sp.temp && a.sp.top_p == b.sp.top_p &&
        a.sp.top_k == b.sp.top_k && a.sp.grammar == b.sp.grammar &&
        a.sp.grammar_lazy == b.sp.grammar_lazy;
    CHECK(same);
    if (!same) fprintf(stderr, "    %.80s\n", body);
}

/* Both forms of one translated request parse alike, into the same request. */
void same_parse(Fixture& f, const json& obj, const std::string& text, const char* body) {
    OaiRequest a, b;
    ApiError ea, eb;
    const int sa = parse_chat_object(obj, f.odeps(), f.limits(), &a, &ea);
    const int sb = parse_chat_request(text, f.odeps(), f.limits(), &b, &eb);
    CHECK_EQ(sa, sb);
    CHECK_EQ(ea.message, eb.message);
    if (sa < 0) fprintf(stderr, "    refused (%s): %.80s\n", ea.message.c_str(), body);
    CHECK_EQ(sa, RAD_OK);
    if (sa == RAD_OK && sb == RAD_OK) same_request(a, b, body);
}

}  /* namespace */

/* A translated body is refused exactly where the same body sent as text is: at the same depth,
 * at the same number of values, and in the same words, either side of each bound. */
TEST(a_translated_body_is_held_to_the_bounds_of_one_sent_as_text) {
    OaiLimits lim;
    for (int depth : { kJsonMaxDepth - 1, kJsonMaxDepth, kJsonMaxDepth + 1, kJsonMaxDepth + 2 })
        same_verdict(nested(depth), lim, ("depth " + std::to_string(depth)).c_str());
    const int64_t budget = json_value_budget(lim.max_ctx);
    for (int64_t values : { budget - 1, budget, budget + 1 })
        same_verdict(counted(values), lim, ("values " + std::to_string(values)).c_str());
    same_verdict("[1,2]", lim, "an array");
    same_verdict("\"text\"", lim, "a string");
}

/* The object a translation hands the chat parser is the text it used to serialise, and the chat
 * request parsed from it is the one parsed from that text, for Anthropic's and the Responses API's
 * bodies alike. */
TEST(a_translated_request_is_the_request_its_text_would_be) {
    Fixture f;
    const OaiLimits lim = f.limits();
    for (const char* body : kAnthropic) {
        json obj;
        std::string text, label_obj, label_text;
        bool cm_obj = false, cm_text = false;
        ApiError e;
        REQUIRE_EQ(anthropic_to_chat(body, lim, &obj, &label_obj, &e, &cm_obj), RAD_OK);
        REQUIRE_EQ(anthropic_to_chat(body, lim, &text, &label_text, &e, &cm_text), RAD_OK);
        CHECK_EQ(obj.dump(), text);
        CHECK_EQ(label_obj, label_text);
        CHECK_EQ(cm_obj, cm_text);
        same_parse(f, obj, text, body);
    }
    for (const char* body : kResponses) {
        json obj;
        std::string text, echo_obj, echo_text;
        std::map<std::string, std::pair<std::string, std::string>> ns_obj, ns_text;
        ApiError e;
        REQUIRE_EQ(responses_to_chat(body, lim, &obj, &echo_obj, &e, &ns_obj), RAD_OK);
        REQUIRE_EQ(responses_to_chat(body, lim, &text, &echo_text, &e, &ns_text), RAD_OK);
        CHECK_EQ(obj.dump(), text);
        CHECK_EQ(echo_obj, echo_text);
        CHECK(ns_obj == ns_text);
        same_parse(f, obj, text, body);
    }
}

/* The chat request each body translates into, byte for byte, as the translation wrote it before it
 * handed over the object instead of serialising it. The text form is that object serialised, so
 * comparing the two (above) cannot see a change to the translation itself; a literal can. */
TEST(a_translation_is_the_chat_request_it_always_was) {
    const OaiLimits lim;
    const char* const anthropic[] = {
        R"json({"messages":[{"role":"system","content":"x-anthropic-billing-header: cc_version=1; cch=fffff;\nBe terse."},{"role":"user","content":"weather?"},{"role":"assistant","content":"Looking.","tool_calls":[{"id":"t1","type":"function","function":{"name":"get","arguments":"{\"c\":\"P\"}"}}],"reasoning_content":"Look it up."},{"role":"tool","tool_call_id":"t1","content":"sun all day"},{"role":"user","content":[{"type":"text","text":"thanks"}]}],"tools":[{"type":"function","function":{"name":"get","parameters":{"type":"object","properties":{"c":{"type":"string"},"n":{"type":"integer"}},"required":["c"]},"description":"d"}}],"tool_choice":"auto","parallel_tool_calls":false,"model":"m","max_tokens":9,"stop":["END"],"enable_thinking":false})json",
        R"json({"messages":[{"role":"system","content":"first"},{"role":"user","content":[{"type":"text","text":"hi"},{"type":"text","text":"\nlater"}]},{"role":"assistant","content":"The"}],"model":"m","max_tokens":20,"temperature":0.25,"top_p":0.5,"top_k":7,"stream":true})json",
    };
    const char* const responses[] = {
        R"json({"model":"m","top_k":4,"temperature":0.5,"messages":[{"role":"system","content":"Be brief."},{"role":"user","content":[{"type":"text","text":"read a"}]},{"role":"assistant","content":"","reasoning_content":"I should read.","tool_calls":[{"id":"c1","type":"function","function":{"name":"read","arguments":"{\"path\":\"a\"}"}}]},{"role":"tool","tool_call_id":"c1","content":"contents of a"},{"role":"user","content":"now ls"}],"tools":[{"type":"function","function":{"name":"read","parameters":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}}},{"type":"function","function":{"name":"fs__ls","parameters":{"type":"object","properties":{}}}}],"tool_choice":"auto","max_tokens":12,"reasoning_effort":"low"})json",
        R"json({"model":"m","top_k":3,"messages":[{"role":"user","content":"hi"}],"response_format":{"type":"json_schema","json_schema":{"name":"s","schema":{"type":"object","properties":{"n":{"type":"integer"}},"required":["n"]}}}})json",
    };
    for (size_t i = 0; i < 2; ++i) {
        json obj;
        std::string label;
        ApiError e;
        bool cm = false;
        REQUIRE_EQ(anthropic_to_chat(kAnthropic[i], lim, &obj, &label, &e, &cm), RAD_OK);
        CHECK_EQ(obj.dump(), std::string(anthropic[i]));
        CHECK_EQ(label, std::string(i == 0 ? "user_1_session_9" : ""));
        CHECK(!cm);
    }
    for (size_t i = 0; i < 2; ++i) {
        json obj;
        std::string echo;
        std::map<std::string, std::pair<std::string, std::string>> ns;
        ApiError e;
        REQUIRE_EQ(responses_to_chat(kResponses[i], lim, &obj, &echo, &e, &ns), RAD_OK);
        CHECK_EQ(obj.dump(), std::string(responses[i]));
        CHECK_EQ(ns.size(), (size_t)(i == 0 ? 1 : 0));
    }
    std::string echo;
    std::map<std::string, std::pair<std::string, std::string>> ns;
    json obj;
    ApiError e;
    REQUIRE_EQ(responses_to_chat(kResponses[0], lim, &obj, &echo, &e, &ns), RAD_OK);
    CHECK(ns.at("fs__ls") == std::make_pair(std::string("fs"), std::string("ls")));
}

/* A field the Responses API does not define passes through to the chat request where the client
 * put it, as it did when the body was copied whole and its own fields erased; the conversation in
 * `input` is no longer copied only to be erased. */
TEST(a_responses_body_passes_its_other_fields_through_in_order) {
    const OaiLimits lim;
    json chat;
    std::string echo;
    ApiError e;
    REQUIRE_EQ(responses_to_chat(R"({"top_k":5,"input":"hi","seed":7,"store":false,
                                     "chat_template_kwargs":{"x":1},"max_output_tokens":3})",
                                 lim, &chat, &echo, &e),
               RAD_OK);
    std::vector<std::string> keys;
    for (auto it = chat.begin(); it != chat.end(); ++it) keys.push_back(it.key());
    const std::vector<std::string> want = { "top_k", "seed", "chat_template_kwargs", "messages",
                                            "max_tokens" };
    CHECK(keys == want);
    CHECK_EQ(chat["messages"].dump(), std::string(R"([{"role":"user","content":"hi"}])"));
}

/* Refusals reach the client from either form alike: what the translation refuses, it refuses
 * with nothing handed on, and what the chat parser refuses in the translated object it refuses
 * in its text. */
TEST(a_translated_request_is_refused_as_its_text_would_be) {
    Fixture f;
    const OaiLimits lim = f.limits();
    json obj;
    std::string label;
    ApiError e;
    CHECK(anthropic_to_chat(R"({"messages":[{"role":"user","content":[{"type":"document"}]}]})",
                            lim, &obj, &label, &e) < 0);
    CHECK_EQ(e.param, std::string("messages[].content[].type"));
    /* A top_k the chat parser refuses, passed through by the Responses API. */
    std::string echo;
    REQUIRE_EQ(responses_to_chat(R"({"input":"hi","top_k":-3})", lim, &obj, &echo, &e), RAD_OK);
    OaiRequest a, b;
    ApiError ea, eb;
    const int sa = parse_chat_object(obj, f.odeps(), lim, &a, &ea);
    const int sb = parse_chat_request(obj.dump(), f.odeps(), lim, &b, &eb);
    CHECK(sa < 0);
    CHECK_EQ(sa, sb);
    CHECK_EQ(ea.param, eb.param);
    CHECK_EQ(ea.message, eb.message);
}

RAD_TEST_MAIN()
