// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <arch/rad_arch.h>

#include <string>

namespace seedvr2_vae {
using namespace rad::arch;

constexpr int groups = 32;
struct Layer {
    int channels;
    rad_buf activated, output;
    rad_weight gamma, beta, weight, bias;
    rad_op norm, silu, conv;
};
struct Residual {
    Layer layers[2];
    rad_weight weight, bias;
    rad_buf projected;
    rad_op project;
};

static rad_weight weight(RadBuilder* b, const char* key, std::initializer_list<int64_t> shape,
                         uint32_t dtype = RAD_BF16) {
    if (map_copy(b, key, key) < 0) return {};
    return decl_w(b, key, dtype, shape, RAD_ACCESS_PER_REQUEST, RAD_SHARD_NONE, grp_model());
}

/* The latent's scaling (configs_3b/main.yaml): times 0.9152 after the encoder ("fma"), divided by
 * it before the decoder ("inv"), each rounded once to bf16 as the bf16 graph does. */
static rad_op scaling(RadBuilder* b, int64_t rows, const char* mode, rad_buf x, rad_buf y) {
    std::string mul, add;
    for (int i = 0; i < 16; ++i) {
        mul += " 0.9152";
        add += " 0";
    }
    return rw(b, RAD_OP(b, "chan_affine", RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", 16),
              RAD_STR("mul", mul.c_str() + 1), RAD_STR("add", add.c_str() + 1), RAD_STR("mode", mode),
              RAD_INT("round", 0), RAD_STR("dtype", "bf16")), RAD_NOWEIGHTS), {x}, {y});
}

static int declare_layer(RadBuilder* b, Layer& l, Names& names, const char* norm, const char* conv,
                         const char* act, const char* out, int cin, int cout, int64_t cap,
                         rad_buf stats, rad_buf grid, rad_buf input, rad_buf skip = 0, int output_kind = RAD_BUF_TRANSIENT) {
    l.channels = cin;
    l.gamma = weight(b, names.f("%s.weight", norm), {cin});
    l.beta = weight(b, names.f("%s.bias", norm), {cin});
    l.weight = weight(b, names.f("%s.weight", conv), {cout, cin, 3, 3, 3});
    l.bias = weight(b, names.f("%s.bias", conv), {cout});
    l.activated = decl_b(b, act, RAD_BF16, {cap, cin});
    l.output = decl_b(b, out, RAD_BF16, {cap, cout}, output_kind);
    if (!l.gamma || !l.beta || !l.weight || !l.bias || !l.activated || !l.output) return RAD_E_INVAL;
    l.norm = rw(b, RAD_OP(b, "group_norm", RAD_PARAMS(RAD_RANGE("M", 1, cap), RAD_INT("n", cin),
                RAD_INT("groups", groups), RAD_F64("eps", 1e-6), RAD_STR("act", "none"),
                RAD_STR("dtype", "bf16")), RAD_WEIGHTS(l.gamma, l.beta)),
                {input, stats}, {l.activated, stats});
    // The graph rounds the affine GroupNorm result before SiLU.
    l.silu = unary(b, "silu", cap, cin, l.activated, l.activated);
    l.conv = RAD_OP(b, "conv3d_ndhwc", RAD_PARAMS(RAD_RANGE("M", 1, cap), RAD_INT("cin", cin),
                RAD_INT("cout", cout), RAD_INT("k", 3), RAD_INT("kt", 3), RAD_STR("tpad", "causal"),
                RAD_STR("dtype", "bf16")), RAD_WEIGHTS(l.weight, l.bias));
    if (skip) rw(b, l.conv, {l.activated, grid, skip}, {l.output});
    else rw(b, l.conv, {l.activated, grid}, {l.output});
    return l.norm && l.silu && l.conv ? RAD_OK : RAD_E_NOKERNEL;
}

static int declare_residual(RadBuilder* b, Residual& r, const char* scope, int cin, int cout,
                            int64_t cap, rad_buf stats, rad_buf grid, rad_buf& input) {
    Names names;
    auto skip = input;
    r.projected = 0;
    if (cin != cout) {
        r.weight = weight(b, names.f("%s.conv_shortcut.weight", scope), {cout, cin});
        r.bias = weight(b, names.f("%s.conv_shortcut.bias", scope), {cout});
        r.projected = decl_b(b, names.f("%s.skip", scope), RAD_BF16, {cap, cout});
        if (!r.weight || !r.bias || !r.projected) return RAD_E_INVAL;
        r.project = gemm_bias_op(b, cap, cout, cin, r.weight, r.bias, input, r.projected);
        if (!r.project) return RAD_E_NOKERNEL;
        skip = r.projected;
    }
    for (int j = 0; j < 2; ++j) {
        auto& l = r.layers[j];
        RAD_ARCH_TRY(declare_layer(b, l, names, names.f("%s.norm%d", scope, j + 1),
            names.f("%s.conv%d", scope, j + 1), names.f("%s.act%d", scope, j + 1),
            names.f("%s.out%d", scope, j + 1), j ? cout : cin, cout, cap, stats, grid, input, j ? skip : 0));
        input = l.output;
    }
    return RAD_OK;
}

static int issue_layer(RadCtx* c, const Layer& l, rad_buf stats, rad_buf grid, int64_t rows,
                       rad_buf input, rad_buf skip = 0, int frames = 1) {
    const auto act = brows(l.activated, rows);
    const int64_t plane = rows / frames;
    for (int t = 0; t < frames; ++t) {
        auto x = brows(input, plane), y = brows(l.activated, plane);
        x.offset = y.offset = t * plane * l.channels;
        RAD_ARCH_TRY(RAD_ISSUE_N(c, l.norm, plane, x, RAD_W(l.gamma), RAD_W(l.beta), RAD_NONE, RAD_B(stats), y));
    }
    RAD_ARCH_TRY(RAD_ISSUE_N(c, l.silu, rows, act, act));
    return RAD_ISSUE_N(c, l.conv, rows, act, RAD_W(l.weight), RAD_W(l.bias),
                       RAD_B(grid), skip ? brows(skip, rows) : RAD_NONE, brows(l.output, rows));
}

static int issue_residual(RadCtx* c, const Residual& r, rad_buf stats, rad_buf grid, int64_t rows,
                          rad_buf& input, int frames = 1) {
    rad_buf skip = input;
    if (r.projected) {
        skip = r.projected;
        RAD_ARCH_TRY(RAD_ISSUE_N(c, r.project, rows, brows(input, rows), RAD_W(r.weight),
                                 RAD_W(r.bias), RAD_NONE, brows(skip, rows)));
    }
    RAD_ARCH_TRY(issue_layer(c, r.layers[0], stats, grid, rows, input, 0, frames));
    RAD_ARCH_TRY(issue_layer(c, r.layers[1], stats, grid, rows, r.layers[0].output, skip, frames));
    input = r.layers[1].output;
    return RAD_OK;
}
} // namespace seedvr2_vae
