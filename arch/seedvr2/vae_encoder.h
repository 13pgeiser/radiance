// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "vae_blocks.h"
#include "vae_attention.h"

namespace seedvr2_vae_encode {
using namespace seedvr2_vae;

struct Bottleneck {
    Residual first, second;
    FrameAttention attention;
    rad_buf encoded;
    Layer moments;
    rad_op scale;
};
static Bottleneck tails[RAD_MAX_SLOTS];

static int declare(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx, rad_buf encoded,
                   bool temporal = false) {
    RAD_ARCH_TRY(declare_blocks(b, meta, ctx, 4, temporal));
    const int slot = rad_build_slot(ctx);
    const auto& e = encoders[slot];
    const auto& last = e.levels[3];
    auto& tail = tails[slot];
    const int64_t rows = seedvr2_vae_stem::stems[slot].capacity / 64;
    constexpr int ch = widths[3];
    rad_buf input = last.output;
    RAD_ARCH_TRY(declare_residual(b, tail.first, "encoder.mid_block.resnets.0",
                                  ch, ch, rows, e.stats, last.grid, input));

    RAD_ARCH_TRY(declare_attention(b, tail.attention, "encoder.mid_block", ch, rows, input, temporal ? rows : 1));
    Names names;
    RAD_ARCH_TRY(declare_residual(b, tail.second, "encoder.mid_block.resnets.1",
                                  ch, ch, rows, e.stats, last.grid, input));
    RAD_ARCH_TRY(declare_layer(b, tail.moments, names, "encoder.conv_norm_out", "encoder.conv_out",
                               "encoder.final_act", "encoder.moments", ch, 32, rows,
                               e.stats, last.grid, input));
    tail.encoded = encoded;
    if (!tail.encoded) return RAD_E_INVAL;
    tail.scale = scaling(b, rows, "fma", tail.moments.output, tail.encoded);
    return tail.scale ? RAD_OK : RAD_E_NOKERNEL;
}

static int encode(RadCtx* c, const RadBatch* batch) {
    const int slot = rad_slot(c);
    auto& tail = tails[slot];
    RAD_ARCH_TRY(issue_blocks(c, batch, 4));
    const auto& e = encoders[slot];
    const auto& last = e.levels[3];
    const int frames = last.shape[0], h = last.shape[1], w = last.shape[2];
    const int64_t rows = int64_t(frames) * h * w;
    rad_buf input = last.output;
    RAD_ARCH_TRY(issue_residual(c, tail.first, e.stats, last.grid, rows, input, frames));
    RAD_ARCH_TRY(issue_attention(c, tail.attention, h, w, input, frames));
    RAD_ARCH_TRY(issue_residual(c, tail.second, e.stats, last.grid, rows, input, frames));
    RAD_ARCH_TRY(issue_layer(c, tail.moments, e.stats, last.grid, rows, input, 0, frames));
    // The deterministic posterior mode is the first half of [mean | log variance].
    return RAD_ISSUE_N(c, tail.scale, rows, bcol(tail.moments.output, 0, 16, rows),
                       brows(tail.encoded, rows));
}
} // namespace seedvr2_vae_encode
