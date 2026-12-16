// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "vae_attention.h"
#include "vae_upsample.h"

namespace seedvr2_vae_decoder_input {
using namespace seedvr2_vae;

constexpr int latent_channels = 16, features = 512;
constexpr int widths[] = {512, 512, 256, 128};
struct UpBlock {
    Residual blocks[3];
    Upsample up;
};
struct Decoder {
    int64_t capacity, pixel_capacity;
    rad_buf latent, scaled, grid, stem, stats;
    UpBlock levels[std::size(widths)];
    Layer output;
    Residual first, second;
    FrameAttention attention;
    int32_t shape[3];
    rad_weight kernel, bias;
    rad_op scale, conv;
};
static Decoder decoders[RAD_MAX_SLOTS];

static int declare_decoder(RadBuilder* b, const RadBuildCtx* ctx, bool temporal, int output_kind = RAD_BUF_TRANSIENT) {
    const int slot = rad_build_slot(ctx);
    if (ctx->rank || ctx->world_size != 1 || slot < 0 || slot >= RAD_MAX_SLOTS) return RAD_E_INVAL;
    if (ctx->max_tok < 1 || ctx->max_tok > 0xffff0000LL / (4 * features * 2)) return RAD_E_SHAPE;
    auto& d = decoders[slot];
    d.capacity = ctx->max_tok * 4;
    d.latent = decl_b(b, "dit.denoised_latent", RAD_BF16, {d.capacity, latent_channels}, RAD_BUF_PERSIST);
    d.scaled = decl_b(b, "decoder.unscaled_latent", RAD_BF16, {d.capacity, latent_channels});
    d.grid = decl_b(b, "decoder.grid", RAD_I32, {3}, RAD_BUF_PERSIST);
    d.stem = decl_b(b, "decoder.stem", RAD_BF16, {d.capacity, features});
    d.kernel = weight(b, "decoder.conv_in.weight", {features, latent_channels, 3, 3, 3});
    d.bias = weight(b, "decoder.conv_in.bias", {features});
    if (!d.latent || !d.scaled || !d.grid || !d.stem || !d.kernel || !d.bias) return RAD_E_INVAL;
    d.scale = scaling(b, d.capacity, "inv", d.latent, d.scaled);
    d.conv = rw(b, RAD_OP(b, "conv3d_ndhwc", RAD_PARAMS(RAD_RANGE("M", 1, d.capacity),
                RAD_INT("cin", latent_channels), RAD_INT("cout", features), RAD_INT("k", 3),
                RAD_INT("kt", 3), RAD_STR("tpad", "causal"), RAD_STR("dtype", "bf16")),
                RAD_WEIGHTS(d.kernel, d.bias)), {d.scaled, d.grid}, {d.stem});
    if (!d.scale || !d.conv) return RAD_E_NOKERNEL;
    d.stats = decl_b(b, "decoder.group_stats", RAD_F32, {1, groups * (2 + 3 * 1024)});
    if (!d.stats) return RAD_E_INVAL;
    rad_buf input = d.stem;
    RAD_ARCH_TRY(declare_residual(b, d.first, "decoder.mid_block.resnets.0",
                            features, features, d.capacity, d.stats, d.grid, input));
    RAD_ARCH_TRY(declare_attention(b, d.attention, "decoder.mid_block", features, d.capacity, input,
                                   temporal ? d.capacity : 1));
    RAD_ARCH_TRY(declare_residual(b, d.second, "decoder.mid_block.resnets.1",
                            features, features, d.capacity, d.stats, d.grid, input));
    Names names;
    int64_t cap = d.capacity;
    rad_buf grid = d.grid;
    int cin = features;
    for (size_t i = 0; i < std::size(widths); ++i) {
        const int ch = widths[i];
        auto& level = d.levels[i];
        const auto scope = names.f("decoder.up_blocks.%zu", i);
        const bool upsample = i + 1 < std::size(widths);
        const int st = temporal && i < 2 ? 2 : 1;
        if (cap > 0xffff0000LL / (2 * (upsample ? ch * 4 * st : cin))) return RAD_E_SHAPE;
        for (int j = 0; j < 3; ++j) {
            RAD_ARCH_TRY(declare_residual(b, level.blocks[j], names.f("%s.resnets.%d", scope, j),
                                         cin, ch, cap, d.stats, grid, input));
            cin = ch;
        }
        if (!upsample) break;
        RAD_ARCH_TRY(declare_upsample(b, level.up, names.f("%s.upsamplers.0", scope), ch, cap, grid, input,
                                      i < 2 ? 2 : 1, st));
        cap *= 4 * st;
        grid = level.up.grid;
    }
    d.pixel_capacity = cap;
    return declare_layer(b, d.output, names, "decoder.conv_norm_out", "decoder.conv_out",
                         "decoder.final_act", "decoder.rgb", cin, 3, cap, d.stats, grid, input, 0, output_kind);
}

struct Output {
    rad_buf pixels;
    rad_op pack;
};
static Output outputs[RAD_MAX_SLOTS];

static int declare_rgb8(RadBuilder* b, int slot) {
    const auto& decoder = decoders[slot];
    const auto rows = decoder.pixel_capacity;
    auto& out = outputs[slot];
    out.pixels = decl_b(b, "vae.rgb8", RAD_U8, {rows, 3}, RAD_BUF_PERSIST);
    if (!out.pixels) return RAD_E_INVAL;
    out.pack = rw(b, RAD_OP(b, "to_rgba8", RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", 3),
                  RAD_STR("dtype", "bf16")), RAD_NOWEIGHTS), {decoder.output.output}, {out.pixels});
    return out.pack ? RAD_OK : RAD_E_NOKERNEL;
}

static int issue_rgb8(RadCtx* c, int slot, int64_t rows) {
    const auto& out = outputs[slot];
    return RAD_ISSUE_N(c, out.pack, rows, brows(decoders[slot].output.output, rows), brows(out.pixels, rows));
}

static int decode_volume(RadCtx* c, int frames, int h, int w) {
    auto& d = decoders[rad_slot(c)];
    const int64_t rows = int64_t(frames) * h * w;
    d.shape[0] = frames;
    d.shape[1] = h;
    d.shape[2] = w;
    if (rad_memcpy_async(rad_buf_ptr(c, d.grid), d.shape, sizeof(d.shape), rad_stream(c)) < 0) {
        return rad_step_fail(c, "SeedVR2 decoder grid upload failed");
    }
    RAD_ARCH_TRY(RAD_ISSUE_N(c, d.scale, rows, brows(d.latent, rows), brows(d.scaled, rows)));
    RAD_ARCH_TRY(RAD_ISSUE_N(c, d.conv, rows, brows(d.scaled, rows), RAD_W(d.kernel), RAD_W(d.bias),
                    RAD_B(d.grid), RAD_NONE, brows(d.stem, rows)));
    rad_buf input = d.stem;
    RAD_ARCH_TRY(issue_residual(c, d.first, d.stats, d.grid, rows, input, frames));
    RAD_ARCH_TRY(issue_attention(c, d.attention, h, w, input, frames));
    RAD_ARCH_TRY(issue_residual(c, d.second, d.stats, d.grid, rows, input, frames));
    int height = h, width = w;
    rad_buf grid = d.grid;
    for (size_t i = 0; i < std::size(widths); ++i) {
        auto& level = d.levels[i];
        for (const auto& block : level.blocks)
            RAD_ARCH_TRY(issue_residual(c, block, d.stats, grid, int64_t(frames) * height * width, input, frames));
        if (i + 1 == std::size(widths)) break;
        RAD_ARCH_TRY(issue_upsample(c, level.up, grid, height, width, input, frames));
        frames = level.up.shape[0];
        grid = level.up.grid;
        height *= 2;
        width *= 2;
    }
    return issue_layer(c, d.output, d.stats, grid, int64_t(frames) * height * width, input, 0, frames);
}

static int decode(RadCtx* c, const RadBatch* batch) {
    auto& d = decoders[rad_slot(c)];
    const auto* tile = batch->gen_b;
    if (batch->gen != RAD_GEN_PASS_DECODE || !tile || tile->dec_height <= 0 || tile->dec_width <= 0 ||
        tile->dec_height % 16 || tile->dec_width % 16) {
        return rad_step_fail(c, "SeedVR2 decoder requires a 16-aligned still decode tile");
    }
    const int h = tile->dec_height / 8, w = tile->dec_width / 8;
    const int64_t rows = int64_t(h) * w;
    if (rows > d.capacity || batch->n_tok != rows / 4) {
        return rad_step_fail(c, "SeedVR2 decoder tile exceeds capacity or mismatches the patch count");
    }
    return decode_volume(c, 1, h, w);
}
} // namespace seedvr2_vae_decoder_input
