/* tests/r4d_emu: the image filters' ops (gen_filter.hip) on the host SIMT emulator, held to libref's
 * (from $RADIANCE_HOME, which ctest sets) on the same operands: pitched rows, both dtypes where the
 * op takes them, y aliasing an input, a partial column block, and windows shifted and not. The
 * elementwise, layout and per-element sums follow libref's order and roundings, so add_scaled,
 * pixel_unshuffle, pixel_shuffle, attn_xca_apply and gate_mix are held to libref's bytes. GELU's
 * erf, the 32-lane and LDS trees and the streaming softmax sum in another order: conv2d_dw,
 * pool_rows_wide and attn_swin within a bf16 rounding step of libref's, attn_xca_map's f32 map
 * within 1e-5. gemm_nt_bias at bf16 for the K libr4d refuses (gen_gemm_bf16_nt_bias.hip) sums in
 * libref's order, so it is held to libref's bytes; Mish, sigmoid and GELU within a bf16 step. */
#include "rad_abi.h"
#include "gen_plugin.h"
#include "rad_plugin.h"
#include "emu_backend.h"
#include "emu_test_util.h"
#include "../plugin_loader.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using emu_test::Params;
using emu_test::Rng;
using emu_test::tens;

namespace {

int failures = 0;
KernelPlugin g_ref;

RadLaunchFn ref_op(const char* op) {
    const RadKernelInfo* k = g_ref.find_if([op](const RadKernelInfo* r) {
        return r->op && !std::strcmp(r->op, op);
    });
    return k ? k->launch : nullptr;
}

int run(RadLaunchFn fn, std::vector<RadTensor> ts, const Params& p) {
    RadArgs a{};
    a.t = ts.data(); a.n_t = (int)ts.size();
    a.p = p.p.data(); a.n_p = (int)p.p.size();
    return fn(&a, nullptr);
}

std::vector<uint16_t> bf(size_t n, Rng& r, float sc = 1.0f) {
    std::vector<uint16_t> v(n);
    for (auto& x : v) x = rad_f32_to_bf16(sc * r.normal());
    return v;
}
std::vector<float> f32(size_t n, Rng& r, float sc = 1.0f) {
    std::vector<float> v(n);
    for (auto& x : v) x = sc * r.normal();
    return v;
}

float val(uint16_t b) { return rad_bf16_to_f32(b); }
float val(float f) { return f; }

/* The emulated result against libref's: `ulps` 0 is byte for byte, else within that many bf16
 * steps of libref's value (f32 outputs: within `ulps` times 2^-8 of it, relative). */
template <typename T>
void held(const char* what, int rc_emu, int rc_ref, const std::vector<T>& got,
          const std::vector<T>& want, int ulps) {
    if (rc_emu != RAD_OK || rc_ref != RAD_OK) {
        std::printf("  %-52s launch emu %d ref %d  FAIL\n", what, rc_emu, rc_ref);
        ++failures;
        return;
    }
    size_t bad = 0;
    double worst = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        if (ulps == 0) {
            if (std::memcmp(&got[i], &want[i], sizeof(T)) != 0) ++bad;
            continue;
        }
        const double g = val(got[i]), w = val(want[i]);
        const double step = std::max(std::fabs(w), 1e-3) * (sizeof(T) == 2 ? 1.0 / 128 : 1e-5);
        const double e = std::fabs(g - w) / step;
        worst = std::max(worst, e);
        if (!(e <= ulps)) ++bad;
    }
    std::printf("  %-52s %s", what, ulps ? "" : "bytes ");
    if (ulps) std::printf("worst %.2f of %d  ", worst, ulps);
    std::printf("%s\n", bad ? "FAIL" : "PASS");
    if (bad) {
        std::printf("    %zu of %zu outputs off\n", bad, got.size());
        ++failures;
    }
}

template <typename T>
void add_scaled(bool inplace) {
    const bool f = sizeof(T) == 4;
    const uint32_t dt = f ? RAD_F32 : RAD_BF16;
    const int64_t M = 37, n = 45, P = 53;
    auto go = [&](RadLaunchFn fn) {
        Rng r(5);
        std::vector<T> A(M * P), B(M * P), Y(M * P, T{});
        for (size_t i = 0; i < A.size(); ++i) {
            if constexpr (sizeof(T) == 2) { A[i] = rad_f32_to_bf16(r.normal()); B[i] = rad_f32_to_bf16(r.normal()); }
            else { A[i] = r.normal(); B[i] = r.normal(); }
        }
        Params p; p.i("M", M); p.i("n", n); p.d("alpha", 0.2); p.str("dtype", f ? "f32" : "bf16");
        const int rc = run(fn, { tens(A.data(), dt, { M, n }, P), tens(B.data(), dt, { M, n }, P),
                                 tens(inplace ? A.data() : Y.data(), dt, { M, n }, P) }, p);
        return std::make_pair(rc, inplace ? A : Y);
    };
    char what[96];
    std::snprintf(what, sizeof what, "add_scaled %s%s, pitched", f ? "f32" : "bf16",
                  inplace ? ", y = a" : "");
    const auto e = go(gen_rad_add_scaled), w = go(ref_op("add_scaled"));
    held(what, e.first, w.first, e.second, w.second, 0);
}

void pixel_unshuffle(bool xf, bool yf) {
    Rng r(7);
    const int64_t C = 3, rr = 2, H = 8, W = 12, P = W * C + 5;
    const int64_t Ho = H / rr, Wo = W / rr, Co = C * rr * rr;
    std::vector<uint16_t> xb = bf(H * P, r);
    std::vector<float> xf32 = f32(H * P, r);
    std::vector<uint16_t> yb_e(Ho * Wo * Co), yb_r(Ho * Wo * Co);
    std::vector<float> yf_e(Ho * Wo * Co), yf_r(Ho * Wo * Co);
    const RadTensor x = xf ? tens(xf32.data(), RAD_F32, { H, W * C }, P)
                           : tens(xb.data(), RAD_BF16, { H, W * C }, P);
    Params p; p.i("M", H); p.i("C", C); p.i("r", rr); p.str("dtype", "bf16");
    auto yt = [&](bool ref) {
        return yf ? tens(ref ? yf_r.data() : yf_e.data(), RAD_F32, { Ho, Wo * Co })
                  : tens(ref ? yb_r.data() : yb_e.data(), RAD_BF16, { Ho, Wo * Co });
    };
    const int e = run(gen_rad_pixel_unshuffle, { x, yt(false) }, p);
    const int w = run(ref_op("pixel_unshuffle"), { x, yt(true) }, p);
    char what[96];
    std::snprintf(what, sizeof what, "pixel_unshuffle %s -> %s, r 2, pitched x", xf ? "f32" : "bf16",
                  yf ? "f32" : "bf16");
    if (yf) held(what, e, w, yf_e, yf_r, 0);
    else held(what, e, w, yb_e, yb_r, 0);
}

void pixel_shuffle(bool res, bool yf) {
    Rng r(11);
    const int64_t C = 3, rr = 4, H = 5, W = 7, P = W * C * rr * rr + 3, RP = W * C + 2;
    std::vector<uint16_t> xb = bf(H * P, r), rb = bf(H * RP, r);
    std::vector<uint16_t> yb_e(H * rr * W * rr * C), yb_r(yb_e.size());
    std::vector<float> yf_e(yb_e.size()), yf_r(yb_e.size());
    Params p; p.i("M", H); p.i("C", C); p.i("r", rr); p.str("dtype", "bf16");
    auto yt = [&](bool ref) {
        return yf ? tens(ref ? yf_r.data() : yf_e.data(), RAD_F32, { H * rr, W * rr * C })
                  : tens(ref ? yb_r.data() : yb_e.data(), RAD_BF16, { H * rr, W * rr * C });
    };
    const RadTensor x = tens(xb.data(), RAD_BF16, { H, W * C * rr * rr }, P);
    const RadTensor rt = res ? tens(rb.data(), RAD_BF16, { H, W * C }, RP) : RadTensor{};
    const int e = run(gen_rad_pixel_shuffle, { x, rt, yt(false) }, p);
    const int w = run(ref_op("pixel_shuffle"), { x, rt, yt(true) }, p);
    char what[96];
    std::snprintf(what, sizeof what, "pixel_shuffle bf16 -> %s, r 4%s, pitched", yf ? "f32" : "bf16",
                  res ? ", + res" : "");
    if (yf) held(what, e, w, yf_e, yf_r, 0);
    else held(what, e, w, yb_e, yb_r, 0);
}

void pool_rows_wide() {
    Rng r(13);
    const int64_t n = 40, k = 1536, rows = 2, P = 48;
    std::vector<uint16_t> x = bf(rows * k * P, r);
    std::vector<uint16_t> ye(rows * n), yr(rows * n);
    Params p; p.i("M", rows * k); p.i("n", n); p.i("k", k); p.d("mult", 1.5); p.str("dtype", "bf16");
    const RadTensor xt = tens(x.data(), RAD_BF16, { rows * k, n }, P);
    const int e = run(gen_rad_pool_rows_wide, { xt, tens(ye.data(), RAD_BF16, { rows, n }) }, p);
    const int w = run(ref_op("pool_rows"), { xt, tens(yr.data(), RAD_BF16, { rows, n }) }, p);
    held("pool_rows_wide k 1536, 40 columns, pitched x", e, w, ye, yr, 2);
}

void conv2d_dw(int k, bool wf, bool gelu, bool gate) {
    Rng r(17 + k);
    const int64_t n = 24, width = 10, H = 6, M = width * H, P = n + 8;
    std::vector<uint16_t> x = bf(M * P, r), g = bf(M * n, r);
    std::vector<uint16_t> wb = bf(n * k * k, r, 0.3f), bb = bf(n, r, 0.1f);
    std::vector<float> wf32 = f32(n * k * k, r, 0.3f), bf32 = f32(n, r, 0.1f);
    std::vector<uint16_t> ye(M * n), yr(M * n);
    Params p; p.i("M", M); p.i("n", n); p.i("width", width); p.i("k", k);
    p.str("act", gelu ? "gelu" : "none"); p.str("dtype", "bf16");
    const RadTensor wt = wf ? tens(wf32.data(), RAD_F32, { n, k * k }) : tens(wb.data(), RAD_BF16, { n, k * k });
    const RadTensor bt = wf ? tens(bf32.data(), RAD_F32, { n }) : tens(bb.data(), RAD_BF16, { n });
    const RadTensor gt = gate ? tens(g.data(), RAD_BF16, { M, n }) : RadTensor{};
    const RadTensor xt = tens(x.data(), RAD_BF16, { M, n }, P);
    const int e = run(gen_rad_conv2d_dw, { xt, wt, bt, gt, tens(ye.data(), RAD_BF16, { M, n }) }, p);
    const int w = run(ref_op("conv2d_dw"), { xt, wt, bt, gt, tens(yr.data(), RAD_BF16, { M, n }) }, p);
    char what[96];
    std::snprintf(what, sizeof what, "conv2d_dw k %d, %s weights%s%s, pitched x", k, wf ? "f32" : "bf16",
                  gelu ? ", gelu" : "", gate ? ", gate" : "");
    held(what, e, w, ye, yr, 1);
}

void attn_swin(int64_t hd, int64_t sh, int64_t sw, bool bias_f) {
    Rng r(19 + hd + sh);
    const int64_t nh = 2, C = hd * nh, H = 8, width = 16, wh = 4, ww = 8, M = H * width;
    const int64_t P = C + 6, T = (2 * wh - 1) * (2 * ww - 1);
    std::vector<uint16_t> q = bf(M * P, r), kk = bf(M * P, r), v = bf(M * P, r);
    std::vector<uint16_t> bb = bf(T * nh, r, 0.5f);
    std::vector<float> bf32 = f32(T * nh, r, 0.5f);
    std::vector<uint16_t> oe(M * C), orf(M * C);
    Params p; p.i("M", M); p.i("head_dim", hd); p.i("n_head", nh); p.i("width", width);
    p.i("win_h", wh); p.i("win_w", ww); p.i("shift_h", sh); p.i("shift_w", sw);
    p.d("scale", 1.0 / std::sqrt((double)hd)); p.str("dtype", "bf16");
    const RadTensor qt = tens(q.data(), RAD_BF16, { M, C }, P), kt = tens(kk.data(), RAD_BF16, { M, C }, P);
    const RadTensor vt = tens(v.data(), RAD_BF16, { M, C }, P);
    const RadTensor bt = bias_f ? tens(bf32.data(), RAD_F32, { T, nh }) : tens(bb.data(), RAD_BF16, { T, nh });
    const int e = run(gen_rad_attn_swin, { qt, kt, vt, bt, tens(oe.data(), RAD_BF16, { M, C }) }, p);
    const int w = run(ref_op("attn_swin"), { qt, kt, vt, bt, tens(orf.data(), RAD_BF16, { M, C }) }, p);
    char what[96];
    std::snprintf(what, sizeof what, "attn_swin head_dim %lld, shift (%lld, %lld), %s bias", (long long)hd,
                  (long long)sh, (long long)sw, bias_f ? "f32" : "bf16");
    held(what, e, w, oe, orf, 2);
}

void attn_xca(int64_t hd, bool temp_f) {
    Rng r(23 + hd);
    const int64_t nh = 2, C = hd * nh, M = 300, P = C + 4;
    std::vector<uint16_t> q = bf(M * P, r), kk = bf(M * P, r), v = bf(M * P, r);
    std::vector<uint16_t> tb = { rad_f32_to_bf16(0.8f), rad_f32_to_bf16(1.3f) };
    std::vector<float> tf = { 0.8f, 1.3f };
    std::vector<float> Ae(C * hd), Ar(C * hd);
    Params p; p.i("M", M); p.i("head_dim", hd); p.i("n_head", nh); p.str("dtype", "bf16");
    const RadTensor qt = tens(q.data(), RAD_BF16, { M, C }, P), kt = tens(kk.data(), RAD_BF16, { M, C }, P);
    const RadTensor tt = temp_f ? tens(tf.data(), RAD_F32, { nh }) : tens(tb.data(), RAD_BF16, { nh });
    const int e = run(gen_rad_attn_xca_map, { qt, kt, tt, tens(Ae.data(), RAD_F32, { C, hd }) }, p);
    const int w = run(ref_op("attn_xca_map"), { qt, kt, tt, tens(Ar.data(), RAD_F32, { C, hd }) }, p);
    char what[96];
    std::snprintf(what, sizeof what, "attn_xca_map head_dim %lld, M 300, %s temp", (long long)hd,
                  temp_f ? "f32" : "bf16");
    held(what, e, w, Ae, Ar, 1);
    /* Applied with libref's map, so both sides read the same A. */
    std::vector<uint16_t> oe(M * C), orf(M * C);
    const RadTensor At = tens(Ar.data(), RAD_F32, { C, hd }), vt = tens(v.data(), RAD_BF16, { M, C }, P);
    const int e2 = run(gen_rad_attn_xca_apply, { At, vt, tens(oe.data(), RAD_BF16, { M, C }) }, p);
    const int w2 = run(ref_op("attn_xca_apply"), { At, vt, tens(orf.data(), RAD_BF16, { M, C }) }, p);
    std::snprintf(what, sizeof what, "attn_xca_apply head_dim %lld, M 300, pitched v", (long long)hd);
    held(what, e2, w2, oe, orf, 0);
}

void gate_mix() {
    Rng r(29);
    const int64_t M = 70, n = 33, P = 40, GP = 3;
    std::vector<uint16_t> a = bf(M * P, r), b = bf(M * P, r), gc = bf(n, r), gr = bf(M * GP, r);
    std::vector<uint16_t> ye(M * n), yr(M * n);
    Params p; p.i("M", M); p.i("n", n); p.str("dtype", "bf16");
    const RadTensor at = tens(a.data(), RAD_BF16, { M, n }, P), bt = tens(b.data(), RAD_BF16, { M, n }, P);
    const RadTensor gct = tens(gc.data(), RAD_BF16, { 1, n }), grt = tens(gr.data(), RAD_BF16, { M, 1 }, GP);
    const int e = run(gen_rad_gate_mix, { at, gct, bt, grt, tens(ye.data(), RAD_BF16, { M, n }) }, p);
    const int w = run(ref_op("gate_mix"), { at, gct, bt, grt, tens(yr.data(), RAD_BF16, { M, n }) }, p);
    held("gate_mix, pitched a, b and gr", e, w, ye, yr, 0);
}

void gemm_bias(int64_t M, int64_t N, int64_t K, bool bias_f, const char* act, bool res, bool inplace,
               int ulps) {
    Rng r(31 + K);
    const int64_t P = K + 5, YP = N + 3;
    std::vector<uint16_t> A = bf(M * P, r), W = bf(N * K, r, 0.2f), bb = bf(N, r, 0.1f);
    std::vector<float> bf32 = f32(N, r, 0.1f);
    std::vector<uint16_t> R = bf(M * YP, r), ye(M * YP), yr(M * YP);
    if (inplace) { ye = R; yr = R; }
    Params p; p.i("M", M); p.i("N", N); p.i("K", K); p.str("act", act); p.str("dtype", "bf16");
    const RadTensor at = tens(A.data(), RAD_BF16, { M, K }, P), wt = tens(W.data(), RAD_BF16, { N, K });
    const RadTensor bt = bias_f ? tens(bf32.data(), RAD_F32, { N }) : tens(bb.data(), RAD_BF16, { N });
    auto rt = [&](std::vector<uint16_t>& y) {
        return res ? tens(inplace ? y.data() : R.data(), RAD_BF16, { M, N }, YP) : RadTensor{};
    };
    const int e = run(gen_rad_gemm_bf16_nt_bias, { at, wt, bt, rt(ye), tens(ye.data(), RAD_BF16, { M, N }, YP) }, p);
    const int w = run(ref_op("gemm_nt_bias"), { at, wt, bt, rt(yr), tens(yr.data(), RAD_BF16, { M, N }, YP) }, p);
    char what[96];
    std::snprintf(what, sizeof what, "gemm_nt_bias bf16 M %lld N %lld K %lld, %s bias, %s%s",
                  (long long)M, (long long)N, (long long)K, bias_f ? "f32" : "bf16", act,
                  res ? (inplace ? ", + res = y" : ", + res") : "");
    held(what, e, w, ye, yr, ulps);
}

}  // namespace

int main() {
    const char* home = std::getenv("RADIANCE_HOME");
    if (!home || !*home || !g_ref.open_named("libref", false)) {
        std::printf("FAIL libref not loadable (set RADIANCE_HOME)\n");
        return 1;
    }
    if (auto open = g_ref.sym<int (*)(void)>("rad_plugin_open")) open();   /* as the loader does */
    std::printf("image filter ops (r4d emulator) against libref:\n");
    add_scaled<uint16_t>(false);
    add_scaled<float>(false);
    add_scaled<uint16_t>(true);
    pixel_unshuffle(false, false);
    pixel_unshuffle(true, false);
    pixel_unshuffle(false, true);
    pixel_shuffle(true, false);
    pixel_shuffle(false, false);
    pixel_shuffle(true, true);
    pool_rows_wide();
    conv2d_dw(3, false, true, true);
    conv2d_dw(5, true, false, false);
    conv2d_dw(3, true, true, false);
    attn_swin(30, 0, 0, true);
    attn_swin(30, 2, 4, false);
    attn_swin(64, 2, 4, true);
    attn_xca(30, true);
    attn_xca(64, false);
    gate_mix();
    gemm_bias(300, 64, 27, false, "none", false, false, 0);
    gemm_bias(300, 64, 27, true, "none", false, false, 0);
    gemm_bias(300, 64, 27, false, "lrelu", false, false, 0);
    gemm_bias(300, 64, 27, true, "lrelu", false, false, 0);
    gemm_bias(130, 180, 180, false, "none", true, false, 0);
    gemm_bias(130, 45, 1620, false, "lrelu001", true, true, 0);
    gemm_bias(70, 64, 27, false, "mish", false, false, 1);
    gemm_bias(70, 64, 27, true, "sigmoid", false, false, 1);
    gemm_bias(70, 360, 180, false, "gelu", false, false, 1);
    std::printf("filter: %d failure(s)\n", failures);
    return failures ? 1 : 0;
}
