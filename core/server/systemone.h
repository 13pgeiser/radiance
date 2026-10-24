/* systemone.h -- POST /v1/systemone: d1's and d3's decisions, a distribution read off one position.
 *
 * d1 is a decision model. It is given a state (text, any JSON value, pictures, or a mix) and named
 * questions; each answer is a softmax over a few tokens at the position right after the assistant
 * header: `yes` / `no` for a noul, one code per option for a choice, one digit per level for a
 * score. Nothing is generated. The API and prompt are the model's own (prompt.py and api.py on the
 * Hub). The engine sees only Request::token_scores: read these ids' raw logits at the prompt's last
 * position.
 *
 * d3 is vLLM Semantic Router's code-readout family on a Qwen3.5 backbone. Its checkpoint carries
 * decision_config.json and readout.safetensors; the prompt lists every option under an answer code,
 * and the 255-way readout scores those codes at the last prompt position. A question's options are
 * the readout's first N rows, so Request::token_scores names rows 0..N-1. Attention is
 * noncausal in the full-attention layers and causal in the Gated DeltaNet layers.
 *
 * Served only when the container declares a decision type (`decision.type` = `d1` or `d3`); the HF
 * config does not declare it. A d3 package states it in decision_config.json.
 */
#pragma once

#include "oai.h"

#include <memory>
#include <string>
#include <vector>

namespace rad {
namespace server {

struct DecisionQuestion {
    std::string name, type;                     /* type: noul | choice | score */
    /* One entry per answer, in response order: "true"/"false", the option names, or the levels
     * "0".."n-1". */
    std::vector<std::string> labels;
    std::vector<std::string> legend;            /* score: each level's description */
    /* The ids read at the answer slot, and per answer the indices of its spellings among them;
     * an answer scores as its best spelling. */
    std::vector<int32_t>             candidates;
    std::vector<std::vector<size_t>> groups;
    std::vector<int32_t>             tokens;    /* the whole prompt */
};

struct DecisionConfig {
    std::string format_id, prompt = "d3", attention_mode = "causal";
    std::vector<std::string> codes;
    std::vector<int32_t>     token_ids;
    double                   temperature = 1.0;
    int64_t                  max_length = 0;
    int64_t                  readout_rows = 0;
};

/* The d3 metadata beside the model, from decision_config.json for a checkpoint directory or from
 * the container header for a .rad. */
int load_decision_config(const std::string& model_path, DecisionConfig* out, ApiError* err);

struct DecisionRequest {
    std::vector<DecisionQuestion> questions;
    /* The pictures, placed in the shared head of every question's prompt. */
    std::shared_ptr<mm::PromptMedia> media;
    /* How many leading tokens every question's prompt shares: the state, tokenised once. 0 for
     * a single question, which d1 tokenises as one text. */
    int32_t trunk = 0;
    /* Input tokens as d1 counts them: the shared head once plus each question's tail. */
    int64_t input_tokens = 0;
};

/* Parse and render. `max_ctx` bounds every question's prompt (one position stays free for the
 * token the request samples and discards). */
int parse_decision_request(const std::string& body, const OaiDeps& d, const OaiLimits& lim,
                           const std::string& model_id, DecisionRequest* out, ApiError* err);

/* d3's request. Each question is rendered with the d3 system prompt and the model's chat template
 * with thinking off; the options use the configured answer codes, and the readout rows are the
 * question's candidates. Pictures and video are out of scope and refused by name. */
int parse_decision_request_d3(const std::string& body, const OaiDeps& d, const OaiLimits& lim,
                              const std::string& model_id, const DecisionConfig& cfg,
                              DecisionRequest* out, ApiError* err);

/* The prompt text d3_format.render gives for one question, before tokenisation. */
std::string d3_render_prompt(const json& state, const json& question,
                             const std::vector<std::string>& codes, ApiError* err);

/* One question's answer from its candidates' raw logits: each answer scores its best spelling and
 * a softmax over the answers is the distribution. A non-finite logit is an error. */
int decision_answer(const DecisionQuestion& q, const std::vector<float>& logits, json* out,
                    ApiError* err);

/* d3's answer object: softmax at cfg.temperature over the question's code rows; confidence is one
 * minus the normalised entropy, and a score's value is the expected level. */
int decision_answer_d3(const DecisionQuestion& q, const std::vector<float>& logits,
                       double temperature, json* out, ApiError* err);

}  /* namespace server */
}  /* namespace rad */
