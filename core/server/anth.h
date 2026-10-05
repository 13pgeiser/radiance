/* core/server/anth.h -- the Anthropic Messages API, in and out.
 *
 * A second wire over the same generation machinery. The OpenAI endpoint is the reference shape:
 * this one translates an Anthropic request into the OaiRequest the OpenAI path builds -- through
 * the same chat template, the same grammar, the same sampler -- and translates the answer back
 * into Anthropic's message and stream shapes. Nothing here touches a step; the translation is
 * host work on the admitting thread, and once it is done the two endpoints are the same request.
 *
 * The same two rules as oai.h hold: errors are values, and a parameter this endpoint does not
 * honour is a 400 that names it, in Anthropic's error envelope rather than OpenAI's -- a client
 * that reads `error.type` and `error.message` gets the words of the refusal either way.
 *
 * The conversion is to OpenAI's message shape, and the reason is not convenience: IChatTemplate
 * and the vendored chat layer consume that shape, and re-rendering Anthropic's blocks here would
 * be a second chat template in the server that could drift from the one the model was tuned
 * against. So the blocks are lowered -- tool_use to tool_calls, tool_result to tool messages,
 * thinking to reasoning_content, images to data: URLs -- before the request meets the template,
 * and a request the template refuses is a 400 in the template's own words.
 */
#pragma once
#include "oai.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace rad {
namespace server {

/* Parse. `body` is a raw Anthropic Messages request; a malformed body is a 400 that says where.
 * On success `out` is the same OaiRequest parse_chat_request fills, with endpoint = Messages,
 * an id of the form `msg_...`, and exactly one prompt: the Anthropic API is single-choice, so
 * n stays one and the whole OpenAI side of the server serves it unchanged. */
int parse_messages_request(const std::string& body, const OaiDeps& d, const OaiLimits& lim,
                           OaiRequest* out, ApiError* err);

/* Anthropic's refusal envelope: {"type":"error","error":{"type":...,"message":...}}. The type
 * follows the status the way Anthropic's own errors do; the message is the same sentence the
 * OpenAI envelope carries, because the refusal is the same refusal. */
std::string anthropic_error_body(const ApiError& e);

/* The stop_reason a finished choice reports: end_turn, tool_use, max_tokens or stop_sequence. */
const char* stop_reason_anthropic(Finish f);

/* The message body for a finished request: the content blocks (thinking, text, tool_use in the
 * order the reply produced them), the stop reason, the stop string it hit, and the usage split
 * Anthropic keeps -- input excluding cache reads, cache reads apart. `choices` carries one. */
std::string messages_body(const OaiRequest& r, const std::vector<ChoiceOut>& choices,
                          const UsageOut& u, const TimingsOut& t = TimingsOut());

/* The stream over the same increments ChatDeltaStream reads, in Anthropic's event shapes:
 * message_start, the content_block_start / content_block_delta / content_block_stop of each
 * block it opens, message_delta carrying the stop reason and the output count, message_stop.
 *
 * Block indices run over the whole message, not per kind: a reply that reasons, answers and
 * calls a tool is blocks 0, 1 and 2, and a client reassembling the stream resolves them by
 * index. A block opens on its first delta; tool calls open with the id and name the server
 * minted, and their arguments flow as input_json_delta. */
class AnthDeltaStream : public DeltaStream {
public:
    /* `input_tokens` is the prompt's tokens and `cache_read` the part the prefix cache supplied,
     * as the stream opened. message_start carries the input half of the usage and goes out
     * before prefill is done, so both are what the sink knew at admission, and message_delta
     * carries the output half. */
    AnthDeltaStream(const OaiRequest& r, const IReplyParser* parser, int64_t input_tokens,
                    int64_t cache_read);

    std::string first_chunk() override;
    std::string push(std::string_view appended, bool is_final) override;
    std::string final_chunk(Finish f, const char* stop_sequence, int64_t completion_tokens,
                            const TimingsOut* t) override;
    const ParsedMessage& parsed() const override { return last_; }
    Finish adjusted_finish(Finish f) const override;
    std::string error_event(const ApiError& e) override;

private:
    /* One stream event: `event: <name>\ndata: <json>\n\n`. */
    std::string ev(const char* name, const json& data);
    /* `type` open if the block open is not one; a block already open of that type keeps its
     * index. `id` and `name` are used only by tool_use, which opens with its identity before any
     * of its arguments flow. Returns the block's index. */
    int open_block(const char* type, const std::string& id, const std::string& name,
                   std::string* events);
    void close_open(std::string* events);

    std::unique_ptr<IReplyReader> reader_;
    std::string id_, model_;
    int64_t     created_;
    /* The prompt's tokens and the part the prefix cache supplied, as the stream opened: the
     * message_start usage is sent before prefill is done, so this is the split the sink knew at
     * admission, and it is the whole prompt when the scheduler has not said yet. */
    int64_t     input_tokens_ = 0;
    int64_t     cache_read_ = 0;
    int         next_index_ = 0;
    int         open_index_ = -1;
    std::string open_type_;

    ParsedMessage           last_;
    std::vector<ReplyDelta> ev_;
    bool                    finished_ = false;
    /* The block index each call opened in, by the call's own index -- parallel to last_'s calls.
     * A call's block index is fixed when the call opens, and its arguments arrive over the pushes
     * that follow, so this cannot be rebuilt per push the way the index a block opens at is. */
    std::vector<int>        call_block_;
};

}  /* namespace server */
}  /* namespace rad */
