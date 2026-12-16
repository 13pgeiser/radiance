// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "vae_residual.h"
#include "vae_stem.h"

namespace seedvr2_vae {
using namespace rad::arch;

constexpr int widths[] = {128, 256, 512, 512};
struct Level {
    Residual blocks[2];
    rad_buf grid, output;
    int32_t shape[3];
    rad_weight down_weight, down_bias;
    rad_op down;
};
struct EncoderBlocks {
    Level levels[4];
    rad_buf stats;
};
static EncoderBlocks encoders[RAD_MAX_SLOTS];

static int declare_blocks(RadBuilder* b, const RadModelMeta*, const RadBuildCtx* ctx, int count, bool temporal = false) {
    RAD_ARCH_TRY(seedvr2_vae_stem::declare_stem(b, ctx, temporal));
    const int slot = rad_build_slot(ctx);
    const auto& stem = seedvr2_vae_stem::stems[slot];
    auto& e = encoders[slot];
    int64_t cap = stem.capacity;
    if (cap > 0xffff0000LL / (widths[0] * 2)) return RAD_E_SHAPE;
    e.stats = decl_b(b, "vae.group_stats", RAD_F32, {1, groups * (2 + 3 * 1024)});
    if (!e.stats) return RAD_E_INVAL;
    Names names;
    rad_buf input = stem.output;
    for (int i = 0; i < count; ++i) {
        auto& level = e.levels[i];
        const int ch = widths[i];
        const auto scope = names.f("encoder.down_blocks.%d", i);
        level.grid = i ? decl_b(b, names.f("%s.grid", scope), RAD_I32, {3}, RAD_BUF_PERSIST) : stem.grid;
        if (!level.grid) return RAD_E_INVAL;
        for (int j = 0; j < 2; ++j) {
            const int cin = i && !j ? widths[i - 1] : ch;
            RAD_ARCH_TRY(declare_residual(b, level.blocks[j], names.f("%s.resnets.%d", scope, j),
                                          cin, ch, cap, e.stats, level.grid, input));
        }
        if (i == 3) {
            level.output = input;
            break;
        }
        cap /= 4;
        const auto dw = names.f("%s.downsamplers.0.conv.weight", scope);
        level.down_weight = i ? weight(b, dw, {ch, ch, 3, 3, 3}) : weight(b, dw, {ch, ch, 3, 3});
        level.down_bias = weight(b, names.f("%s.downsamplers.0.conv.bias", scope), {ch});
        level.output = decl_b(b, names.f("%s.downsampled", scope), RAD_BF16, {cap, ch});
        if (!level.output || !level.down_weight || !level.down_bias) return RAD_E_INVAL;
        if (!i) {
            level.down = rw(b, RAD_OP(b, "conv2d_nhwc", RAD_PARAMS(RAD_RANGE("M", 1, cap),
                RAD_INT("cin", ch), RAD_INT("cout", ch), RAD_INT("k", 3), RAD_INT("stride", 2),
                RAD_STR("pad", "down"), RAD_INT("up", 1), RAD_STR("dtype", "bf16")),
                RAD_WEIGHTS(level.down_weight, level.down_bias)), {input}, {level.output});
        } else {
            level.down = rw(b, RAD_OP(b, "conv3d_ndhwc", RAD_PARAMS(RAD_RANGE("M", 1, cap),
                RAD_INT("cin", ch), RAD_INT("cout", ch), RAD_INT("k", 3), RAD_INT("kt", 3),
                RAD_INT("stride", 2), RAD_INT("stride_t", 2), RAD_STR("tpad", "causal"),
                RAD_STR("pad", "down"), RAD_STR("dtype", "bf16")),
                RAD_WEIGHTS(level.down_weight, level.down_bias)), {input, level.grid}, {level.output});
        }
        if (!level.down) return RAD_E_NOKERNEL;
        input = level.output;
    }
    return RAD_OK;
}

static int issue_blocks(RadCtx* c, const RadBatch* batch, int count) {
    RAD_ARCH_TRY(seedvr2_vae_stem::encode(c, batch));
    const auto& stem = seedvr2_vae_stem::stems[rad_slot(c)];
    auto& e = encoders[rad_slot(c)];
    int frames = stem.shape[0], h = stem.shape[1], w = stem.shape[2];
    rad_buf input = stem.output;
    for (int i = 0; i < count; ++i) {
        auto& level = e.levels[i];
        const int64_t plane = int64_t(h) * w;
        const int64_t rows = frames * plane;
        if (i) {
            level.shape[0] = frames;
            level.shape[1] = h;
            level.shape[2] = w;
            if (rad_memcpy_async(rad_buf_ptr(c, level.grid), level.shape, sizeof(level.shape), rad_stream(c)) < 0)
                return rad_step_fail(c, "SeedVR2 encoder level grid upload failed");
        }
        for (const auto& block : level.blocks)
            RAD_ARCH_TRY(issue_residual(c, block, e.stats, level.grid, rows, input, frames));
        if (i == 3) break;
        if (!i) {
            const auto* src = static_cast<const uint16_t*>(rad_buf_ptr(c, input));
            auto* dst = static_cast<uint16_t*>(rad_buf_ptr(c, level.output));
            for (int t = 0; t < frames; ++t) {
                RAD_ARCH_TRY(RAD_ISSUE_N(c, level.down, plane / 4,
                    RAD_P_T2(src + t * plane * widths[i], RAD_BF16, h, w * widths[i]),
                    RAD_W(level.down_weight), RAD_W(level.down_bias),
                    RAD_P_T2(dst + t * (plane / 4) * widths[i], RAD_BF16, h / 2, (w / 2) * widths[i])));
            }
        } else {
            frames = (frames + 1) / 2;
            const int64_t down_rows = frames * (plane / 4);
            RAD_ARCH_TRY(RAD_ISSUE_N(c, level.down, down_rows, brows(input, rows),
                RAD_W(level.down_weight), RAD_W(level.down_bias), RAD_B(level.grid), RAD_NONE,
                brows(level.output, down_rows)));
        }
        input = level.output;
        h /= 2;
        w /= 2;
    }
    return RAD_OK;
}
} // namespace seedvr2_vae
