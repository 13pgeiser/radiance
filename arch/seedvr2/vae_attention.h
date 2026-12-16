// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "vae_residual.h"
#include <arch/rad_vae2d.h>
#include <vector>

namespace seedvr2_vae {
struct FrameAttention {
    Vae graph;
    rad_buf bounds, output;
    std::vector<int32_t> host_bounds;
};

static int declare_attention(RadBuilder* b, FrameAttention& frame, const char* scope, int channels,
                             int64_t rows, rad_buf& input, int64_t max_frames = 1) {
    Names names;
    auto& a = frame.graph;
    a = Vae{};
    a.b = b;
    a.nm = &names;
    a.scope = scope;
    a.base_px = rows;
    a.first_group = grp_model().layer;
    frame.host_bounds.resize(max_frames + 1);
    frame.bounds = decl_b(b, names.f("%s.frame_bounds", a.scope), RAD_I32, {max_frames + 1}, RAD_BUF_PERSIST);
    if (!frame.bounds) return RAD_E_INVAL;
    input = a.attention_gn({input, channels, 0}, names.f("%s.attentions.0", scope), groups, 1e-6).buf;
    for (const auto& op : a.ops)
        if (!op.op || !op.y.buf || ((op.kind == VOp::LIN || op.kind == VOp::GNORM) && (!op.w || !op.b)))
            return RAD_E_INVAL;
    // The first op normalises each HxW plane before the projections consume all frames.
    if (a.ops.empty() || a.ops.front().kind != VOp::GNORM) return RAD_E_INVAL;
    a.whole = {a.ops.front().x.buf, a.ops.front().y.buf};
    if (!a.gn_stats) return RAD_E_INVAL;
    RAD_ARCH_TRY(a.attn_reads(frame.bounds));
    a.nm = nullptr;
    a.b = nullptr;

    frame.output = input;
    return RAD_OK;
}

static int issue_attention(RadCtx* c, FrameAttention& frame, int h, int w, rad_buf& input, int frames = 1) {
    const int rows = h * w;
    for (int t = 0; t <= frames; ++t) frame.host_bounds[t] = t * rows;
    const auto bytes = (frames + 1) * sizeof(int32_t);
    if (rad_memcpy_async(rad_buf_ptr(c, frame.bounds), frame.host_bounds.data(), bytes, rad_stream(c)) < 0) {
        return rad_step_fail(c, "SeedVR2 VAE attention frame bounds upload failed");
    }
    const auto bounds = brows(frame.bounds, frames + 1);
    for (int t = 0; t < frames; ++t)
        frame.graph.issue(c, h, w, bounds, nullptr, 0, 1, int64_t(t) * h);
    frame.graph.issue(c, int64_t(frames) * h, w, bounds, nullptr, 1);
    input = frame.output;
    return RAD_OK;
}
} // namespace seedvr2_vae
