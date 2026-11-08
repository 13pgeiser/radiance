/* Muse Glimmer's reply format: the ATEM channel protocol its chat template renders.
 *
 * The template's generation prompt ends at `<|start|>assistant`, so the model opens its own
 * channels: `<to=self>` reasoning first, then the answer:
 *
 *   to=self<|message|> ...reasoning... <|eom|><|start|>assistant to=user<|message|> ...answer...
 *
 * `reasoning_close` carries the whole channel transition, so the answer's own header is consumed
 * with the reasoning block's close and the content begins at the answer's first byte.
 *
 * No tool-call dialect is declared: the ATEM calls (`<atem:function_calls>`/`<atem:invoke>`) are
 * not wired to the parser yet, and the engine refuses tool calls for this model rather than
 * misread them.
 */
#pragma once
#include "rad_builder.h"

namespace museglimmer {

inline const RadChatFormat* muse_chat_format() {
    static const RadChatFormat f = [] {
        RadChatFormat x{};
        x.struct_size = sizeof(x);
        x.name = "plugin:museglimmer";
        x.reasoning_open = "to=self<|message|>";
        x.reasoning_close = "<|eom|><|start|>assistant to=user<|message|>";
        x.reasoning_breaks = nullptr;
        x.n_reasoning_breaks = 0;
        /* The model opens its own channel; the prompt carries none. */
        x.reasoning_in_prompt = RAD_CHAT_THINK_NEVER;
        return x;
    }();
    return &f;
}

}  /* namespace museglimmer */