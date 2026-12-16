// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "vae_residual.h"

#include <vector>

namespace seedvr2_vae {
struct Upsample {
    rad_buf packed, shuffled, grid, output;
    int32_t shape[3];
    int channels, temporal_ratio;
    rad_weight linear, linear_bias, kernel, bias;
    rad_op project, shuffle, keep_head, conv;
};

/* upscale_conv's rows are (dy, dx, dt, c) over the checkpoint's `source_ratio` time phases;
 * d2s3d reads (c, dt, dy, dx) over the `temporal_ratio` phases kept (a still keeps the first). */
static int map_upscale(RadBuilder* b, const char* name, int ch, int source_ratio, int temporal_ratio) {
    std::vector<RowPiece> pieces;
    for (int c = 0; c < ch; ++c)
        for (int dt = 0; dt < temporal_ratio; ++dt)
            for (int p = 0; p < 4; ++p)
                pieces.push_back({name, (p * source_ratio + dt) * ch + c, 1});
    for (size_t i = 0; i < pieces.size(); i += 8)
        RAD_ARCH_TRY(map_rows(b, name, {pieces[i], pieces[i + 1], pieces[i + 2], pieces[i + 3],
                                        pieces[i + 4], pieces[i + 5], pieces[i + 6], pieces[i + 7]}));
    return RAD_OK;
}

static int declare_upsample(RadBuilder* b, Upsample& u, const char* scope, int ch, int64_t cap,
                            rad_buf grid, rad_buf& input, int source_ratio, int temporal_ratio) {
    Names names;
    if (temporal_ratio != 1 && temporal_ratio != source_ratio) return RAD_E_SHAPE;
    u.temporal_ratio = temporal_ratio;
    u.channels = ch;
    const int packed = ch * 4 * temporal_ratio;
    const int64_t out_cap = 4 * cap * temporal_ratio;
    const char* w = names.f("%s.upscale_conv.weight", scope);
    const char* bias = names.f("%s.upscale_conv.bias", scope);
    RAD_ARCH_TRY(map_upscale(b, w, ch, source_ratio, temporal_ratio));
    RAD_ARCH_TRY(map_upscale(b, bias, ch, source_ratio, temporal_ratio));
    u.linear = decl_w(b, w, RAD_BF16, {packed, ch}, RAD_ACCESS_PER_REQUEST, RAD_SHARD_NONE, grp_model());
    u.linear_bias = decl_w(b, bias, RAD_BF16, {packed}, RAD_ACCESS_PER_REQUEST, RAD_SHARD_NONE, grp_model());
    u.kernel = weight(b, names.f("%s.conv.weight", scope), {ch, ch, 3, 3, 3});
    u.bias = weight(b, names.f("%s.conv.bias", scope), {ch});
    u.packed = decl_b(b, names.f("%s.packed", scope), RAD_BF16, {cap, packed});
    u.shuffled = decl_b(b, names.f("%s.shuffled", scope), RAD_BF16, {out_cap, ch});
    u.output = decl_b(b, names.f("%s.output", scope), RAD_BF16, {out_cap, ch});
    u.grid = decl_b(b, names.f("%s.grid", scope), RAD_I32, {3}, RAD_BUF_PERSIST);
    if (!u.linear || !u.linear_bias || !u.kernel || !u.bias || !u.packed || !u.shuffled || !u.output || !u.grid)
        return RAD_E_INVAL;
    u.project = gemm_bias_op(b, cap, packed, ch, u.linear, u.linear_bias, input, u.packed);
    u.shuffle = rw(b, RAD_OP(b, "d2s3d", RAD_PARAMS(RAD_RANGE("M", 1, cap), RAD_INT("C", ch),
                   RAD_INT("st", temporal_ratio), RAD_INT("sh", 2), RAD_INT("sw", 2), RAD_INT("drop", 0),
                   RAD_STR("dtype", "bf16")), RAD_NOWEIGHTS), {u.packed, grid}, {u.shuffled});
    if (temporal_ratio == 2) {
        u.keep_head = cast_op(b, 4 * cap, ch, "bf16", "bf16", u.shuffled, u.shuffled);
        if (!u.keep_head) return RAD_E_NOKERNEL;
    }
    u.conv = rw(b, RAD_OP(b, "conv3d_ndhwc", RAD_PARAMS(RAD_RANGE("M", 1, out_cap), RAD_INT("cin", ch),
                RAD_INT("cout", ch), RAD_INT("k", 3), RAD_INT("kt", 3), RAD_STR("tpad", "causal"),
                RAD_STR("dtype", "bf16")), RAD_WEIGHTS(u.kernel, u.bias)), {u.shuffled, u.grid}, {u.output});
    input = u.output;
    return u.project && u.shuffle && u.conv ? RAD_OK : RAD_E_NOKERNEL;
}

static int issue_upsample(RadCtx* c, Upsample& u, rad_buf grid, int h, int w, rad_buf& input, int frames = 1) {
    const int64_t rows = int64_t(h) * w * frames;
    const int64_t plane = int64_t(h) * w * 4;
    u.shape[0] = 1 + (frames - 1) * u.temporal_ratio;
    const int64_t kept_rows = u.shape[0] * plane;
    u.shape[1] = 2 * h;
    u.shape[2] = 2 * w;
    if (rad_memcpy_async(rad_buf_ptr(c, u.grid), u.shape, sizeof(u.shape), rad_stream(c)) < 0)
        return rad_step_fail(c, "SeedVR2 decoder upsample grid upload failed");
    RAD_ARCH_TRY(RAD_ISSUE_N(c, u.project, rows, brows(input, rows), RAD_W(u.linear), RAD_W(u.linear_bias),
                             RAD_NONE, brows(u.packed, rows)));
    RAD_ARCH_TRY(RAD_ISSUE_N(c, u.shuffle, rows, brows(u.packed, rows), RAD_B(grid),
                             brows(u.shuffled, 4 * rows * u.temporal_ratio)));
    auto kept = brows(u.shuffled, kept_rows);
    if (u.temporal_ratio == 2) {
        // remove_head keeps the very first phase, then resumes at frame two.
        kept.offset = plane * u.channels;
        auto first = brows(u.shuffled, plane);
        auto second = first;
        second.offset = kept.offset;
        RAD_ARCH_TRY(RAD_ISSUE_N(c, u.keep_head, plane, first, second));
    }
    RAD_ARCH_TRY(RAD_ISSUE_N(c, u.conv, kept_rows, kept, RAD_W(u.kernel), RAD_W(u.bias),
                             RAD_B(u.grid), RAD_NONE, brows(u.output, kept_rows)));
    input = u.output;
    return RAD_OK;
}
} // namespace seedvr2_vae
