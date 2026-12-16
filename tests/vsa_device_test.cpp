/* Video sparse attention on the card: libr4d's vsa_select and attn_vsa rows against libref's
 * launch of the same ops. NABLA's top-CDF form (head_dim 64, 1 x 8 x 8 tiles, with and without its
 * window) and MiniMax-H3's top-k form (head_dim 128, 4 x 4 x 4): the selection is compared whole
 * and exactly, the attention over libref's selection within a relative L2 of 1e-2. Both plugins
 * are dlopen'd and each row found by name. `--perf [F H W]` then times the NABLA pair against
 * attn_dense_h64_bf16 at 28 heads over an F x H x W latent (default 31 x 32 x 48: a 121-frame
 * 512 x 768 tile of Kandinsky Video SR). Pass libr4d.so and libref.so; exits 77 with no card. */
#include "rad_abi.h"
#include "rad_plugin.h"
#include "rad_runtime.h"
#include "device_test_util.h"
#include "plugin_loader.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

using rad_devtest::Device;
using rad_devtest::hipcheck;
using rad_devtest::pf64;
using rad_devtest::pint;
using rad_devtest::tens;

struct Case {
    const char* name;
    int hd, bt, bh, bw, F, H, W, prefix, nh;
    double cdf, sparsity;   /* one of the two; the other negative */
    int sta[3];
};

/* Every operand of one case on the host: q, k and v at a fused projection's pitch, each tile's
 * q and k rows sharing a direction so the selection varies from tile to tile. */
struct Data {
    int R, width, pitch, P, V, N, kc;
    std::vector<uint16_t> qkv;
    std::vector<int32_t> segs, geom;
    std::vector<RadParam> sel_params, attn_params;
};

Data make(const Case& c) {
    Data d;
    d.R = c.prefix + c.F * c.H * c.W;
    d.width = c.nh * c.hd;
    d.pitch = 3 * d.width + 8;
    const int nb = (c.H + c.bh - 1) / c.bh, nc = (c.W + c.bw - 1) / c.bw;
    d.P = (c.prefix + 63) / 64;
    d.V = (c.F + c.bt - 1) / c.bt * nb * nc;
    d.N = d.P + d.V;
    d.kc = c.cdf > 0 ? d.V + 1 : (int)std::ceil((1.0 - c.sparsity) * d.V) + 1;
    std::mt19937 rng(17 + c.hd + c.F);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> dir((size_t)d.N * d.width * 2);
    for (auto& x : dir) x = 1.5f * nd(rng);
    d.qkv.resize((size_t)d.R * d.pitch);
    for (int r = 0; r < d.R; ++r) {
        int tile = r / 64;
        if (r >= c.prefix) {
            const int v = r - c.prefix, t = v / (c.H * c.W), h = v / c.W % c.H, w = v % c.W;
            tile = d.P + (t / c.bt * nb + h / c.bh) * nc + w / c.bw;
        }
        for (int j = 0; j < 3 * d.width; ++j) {
            const float base = j < 2 * d.width ? dir[(size_t)tile * 2 * d.width + j] : 0.0f;
            d.qkv[(size_t)r * d.pitch + j] = rad_f32_to_bf16(base + nd(rng));
        }
    }
    d.segs = c.prefix ? std::vector<int32_t>{ 0, c.prefix, d.R } : std::vector<int32_t>{ 0, d.R };
    d.geom.assign(RAD_VGEOM_N, 1000);
    d.geom[RAD_VGEOM_LAT_FRAMES] = c.F;
    d.geom[RAD_VGEOM_LAT_H] = c.H;
    d.geom[RAD_VGEOM_LAT_W] = c.W;
    d.attn_params = { pint("M", d.R), pint("head_dim", c.hd), pint("tile_t", c.bt), pint("tile_h", c.bh),
                      pint("tile_w", c.bw), pint("patch", 1) };
    d.sel_params = d.attn_params;
    if (c.cdf > 0) {
        d.sel_params.push_back(pf64("cdf", c.cdf));
    } else {
        d.sel_params.push_back(pf64("sparsity", c.sparsity));
        d.attn_params.push_back(pf64("sparsity", c.sparsity));
    }
    if (c.sta[0]) {
        d.sel_params.push_back(pint("sta_t", c.sta[0]));
        d.sel_params.push_back(pint("sta_h", c.sta[1]));
        d.sel_params.push_back(pint("sta_w", c.sta[2]));
    }
    return d;
}

/* One launch of vsa_select (`attn` false) or attn_vsa over buffers at the case's layout. */
int launch(const Case& c, const Data& d, int (*fn)(const RadArgs*, RadStream), bool attn,
           const uint16_t* qkv, const int32_t* segs, const int32_t* geom, int32_t* sel,
           uint16_t* out, int out_pitch, void* scratch = nullptr, int64_t scratch_bytes = 0) {
    auto opd = [&](int part) {
        return tens((void*)(qkv + part * d.width), RAD_BF16, { d.R, d.width }, { d.pitch, 1 });
    };
    RadTensor t[12] = { opd(0), opd(1), attn ? opd(2) : RadTensor{},
                        tens((void*)segs, RAD_I32, { (int64_t)d.segs.size() }),
                        tens((void*)geom, RAD_I32, { RAD_VGEOM_N }),
                        tens(sel, RAD_I32, { c.nh, d.N + 1, d.kc }), {}, {},
                        attn ? tens(out, RAD_BF16, { d.R, d.width }, { out_pitch, 1 }) : RadTensor{},
                        {}, {}, {} };
    const std::vector<RadParam>& ps = attn ? d.attn_params : d.sel_params;
    RadArgs a{};
    a.t = t; a.n_t = attn ? 12 : 7;
    a.p = ps.data(); a.n_p = (int)ps.size();
    a.scratch = scratch; a.scratch_bytes = scratch_bytes;
    return fn(&a, nullptr);
}

int fails = 0;

void check(bool ok, const char* name, const char* what, double value = 0.0) {
    std::printf("  %s %s: %s %g\n", ok ? "ok  " : "FAIL", name, what, value);
    fails += !ok;
}

double rel_l2(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b, int rows, int width, int pitch) {
    double num = 0.0, den = 0.0;
    for (int r = 0; r < rows; ++r)
        for (int j = 0; j < width; ++j) {
            const double x = rad_bf16_to_f32(a[(size_t)r * pitch + j]);
            const double y = rad_bf16_to_f32(b[(size_t)r * pitch + j]);
            num += (x - y) * (x - y);
            den += y * y;
        }
    return std::sqrt(num / (den > 0.0 ? den : 1.0));
}

void run(const Case& c, const KernelPlugin& r4d, const KernelPlugin& ref) {
    const Data d = make(c);
    const bool nabla = c.hd == 64;
    const RadKernelInfo* rs = ref.row("ref_vsa_select");
    const RadKernelInfo* ra = ref.row("ref_attn_vsa");
    const RadKernelInfo* ds = r4d.row(nabla ? "vsa_select_cdf_h64_bf16" : "vsa_select_h128_bf16");
    const RadKernelInfo* da = r4d.row(nabla ? "attn_vsa_h64_bf16" : "attn_vsa_h128_bf16");
    if (!rs || !ra || !ds || !da) { check(false, c.name, "rows present"); return; }
    auto scratch_fn = r4d.sym<int64_t (*)(const RadArgs*)>("r4d_rad_vsa_select_scratch");
    const int op = d.width + 24;
    std::vector<int32_t> sel_ref((size_t)c.nh * (d.N + 1) * d.kc, -7);
    std::vector<uint16_t> out_ref((size_t)d.R * op, 0x7fc0);
    check(launch(c, d, rs->launch, false, d.qkv.data(), d.segs.data(), d.geom.data(), sel_ref.data(),
                 nullptr, 0) == RAD_OK, c.name, "libref vsa_select");
    check(launch(c, d, ra->launch, true, d.qkv.data(), d.segs.data(), d.geom.data(), sel_ref.data(),
                 out_ref.data(), op) == RAD_OK, c.name, "libref attn_vsa");

    Device<uint16_t> dqkv(d.qkv), dout(std::vector<uint16_t>((size_t)d.R * op, 0x7fc0));
    Device<int32_t> dsegs(d.segs), dgeom(d.geom), dsel(std::vector<int32_t>(sel_ref.size(), -7));
    Device<int32_t> dsel_ref(sel_ref);
    RadArgs probe{};
    probe.p = d.sel_params.data(); probe.n_p = (int)d.sel_params.size();
    const int64_t sb = scratch_fn ? scratch_fn(&probe) : 0;
    void* scratch = nullptr;
    hipcheck(hipMalloc(&scratch, (size_t)sb), "scratch");
    check(launch(c, d, ds->launch, false, dqkv.p, dsegs.p, dgeom.p, dsel.p, nullptr, 0, scratch, sb) == RAD_OK,
          c.name, "r4d vsa_select");
    check(launch(c, d, da->launch, true, dqkv.p, dsegs.p, dgeom.p, dsel_ref.p, dout.p, op) == RAD_OK,
          c.name, "r4d attn_vsa");
    hipcheck(hipDeviceSynchronize(), "sync");
    (void)hipFree(scratch);
    const std::vector<int32_t> sel_dev = dsel.get();
    size_t diff = 0, kept = 0;
    for (size_t i = 0; i < sel_ref.size(); ++i) {
        diff += sel_ref[i] != sel_dev[i];
        kept += sel_ref[i] >= 0;
    }
    check(diff == 0, c.name, "selection entries that differ", (double)diff);
    std::printf("       %zu of %lld (head, query tile, video tile) pairs kept\n", kept,
                (long long)c.nh * d.V * d.V);
    const std::vector<uint16_t> out_dev = dout.get();
    check(rel_l2(out_dev, out_ref, d.R, d.width, op) < 1e-2, c.name, "attention rel_l2",
          rel_l2(out_dev, out_ref, d.R, d.width, op));
    bool gap = true;
    for (int r = 0; r < d.R; ++r)
        for (int j = d.width; j < op; ++j) gap &= out_dev[(size_t)r * op + j] == 0x7fc0;
    check(gap, c.name, "columns past the heads untouched");
}

/* Mean wall time of `fn` in ms over `iters` launches after one warm-up, synchronised. */
template <class Fn>
double time_ms(Fn&& fn, int iters) {
    fn();
    hipcheck(hipDeviceSynchronize(), "sync");
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) fn();
    hipcheck(hipDeviceSynchronize(), "sync");
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / iters;
}

void perf(const KernelPlugin& r4d, int F, int H, int W) {
    const Case c{ "NABLA perf", 64, 1, 8, 8, F, H, W, 0, 28, 0.8, -1, { 11, 7, 7 } };
    const Data d = make(c);
    const RadKernelInfo* ds = r4d.row("vsa_select_cdf_h64_bf16");
    const RadKernelInfo* da = r4d.row("attn_vsa_h64_bf16");
    const RadKernelInfo* dd = r4d.row("attn_dense_h64_bf16");
    auto scratch_fn = r4d.sym<int64_t (*)(const RadArgs*)>("r4d_rad_vsa_select_scratch");
    if (!ds || !da || !dd || !scratch_fn) { check(false, c.name, "rows present"); return; }
    const int op = d.width;
    Device<uint16_t> dqkv(d.qkv), dout(std::vector<uint16_t>((size_t)d.R * op, 0));
    Device<int32_t> dsegs(d.segs), dgeom(d.geom), dsel(std::vector<int32_t>((size_t)c.nh * (d.N + 1) * d.kc, -1));
    RadArgs probe{};
    probe.p = d.sel_params.data(); probe.n_p = (int)d.sel_params.size();
    const int64_t sb = scratch_fn(&probe);
    void* scratch = nullptr;
    hipcheck(hipMalloc(&scratch, (size_t)sb), "scratch");
    int rc = RAD_OK;
    const double t_sel = time_ms([&] {
        rc |= launch(c, d, ds->launch, false, dqkv.p, dsegs.p, dgeom.p, dsel.p, nullptr, 0, scratch, sb);
    }, 5);
    const double t_attn = time_ms([&] {
        rc |= launch(c, d, da->launch, true, dqkv.p, dsegs.p, dgeom.p, dsel.p, dout.p, op);
    }, 5);
    std::vector<int32_t> cu = { 0, d.R };
    Device<int32_t> dcu(cu);
    std::vector<RadParam> dp = { pint("M", d.R), pint("head_dim", 64), pint("gqa", 1), pint("causal", 0),
                                 rad_devtest::pstr("dtype", "bf16") };
    auto opd = [&](int part) {
        return tens((void*)(dqkv.p + part * d.width), RAD_BF16, { d.R, d.width }, { d.pitch, 1 });
    };
    const double t_dense = time_ms([&] {
        RadTensor t[5] = { opd(0), opd(1), opd(2), tens(dcu.p, RAD_I32, { 2 }),
                           tens(dout.p, RAD_BF16, { d.R, d.width }, { op, 1 }) };
        RadArgs a{};
        a.t = t; a.n_t = 5; a.p = dp.data(); a.n_p = (int)dp.size();
        rc |= dd->launch(&a, nullptr);
    }, 3);
    (void)hipFree(scratch);
    const std::vector<int32_t> sel = dsel.get();
    size_t kept = 0;
    for (int32_t x : sel) kept += x >= 0;
    const double density = (double)kept / ((double)c.nh * d.V * d.V);
    check(rc == RAD_OK, c.name, "launches");
    std::printf("perf %d x %d x %d latent, %d rows, 28 heads of 64, %d tiles of 1 x 8 x 8, cdf 0.8 + STA 11 x 7 x 7\n",
                F, H, W, d.R, d.V);
    std::printf("  kept tile pairs     %.1f%%\n", 100.0 * density);
    std::printf("  vsa_select          %8.2f ms  (scratch %.1f MiB, sel %.1f MiB)\n", t_sel,
                sb / 1048576.0, (double)sel.size() * 4 / 1048576.0);
    std::printf("  attn_vsa            %8.2f ms\n", t_attn);
    std::printf("  NABLA total         %8.2f ms\n", t_sel + t_attn);
    std::printf("  attn_dense_h64      %8.2f ms  (%.2fx the NABLA pair)\n", t_dense, t_dense / (t_sel + t_attn));
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) { std::fprintf(stderr, "usage: %s libr4d.so libref.so [--perf [F H W]]\n", argv[0]); return 2; }
    if (const int skip = rad_devtest::require_hip_device(argv[1])) return skip;
    KernelPlugin r4d, ref;
    if (!rad_devtest::open_r4d_and_ref(r4d, ref, argv[1], argv[2])) return 1;
    if (argc > 3 && !std::strcmp(argv[3], "--perf")) {
        const int F = argc > 6 ? std::atoi(argv[4]) : 31, H = argc > 6 ? std::atoi(argv[5]) : 32;
        const int W = argc > 6 ? std::atoi(argv[6]) : 48;
        perf(r4d, F, H, W);
        return fails ? 1 : 0;
    }
    const Case cases[] = {
        { "NABLA cdf 0.8, window 11 x 7 x 7", 64, 1, 8, 8, 13, 32, 48, 0, 4, 0.8, -1, { 11, 7, 7 } },
        { "NABLA cdf 0.5, no window", 64, 1, 8, 8, 5, 32, 48, 0, 4, 0.5, -1, { 0, 0, 0 } },
        { "NABLA cdf 0.8, a prefix, edge tiles", 64, 1, 8, 8, 3, 20, 44, 130, 3, 0.8, -1, { 3, 1, 3 } },
        { "H3 top-k sparsity 0.8", 128, 4, 4, 4, 8, 16, 24, 300, 2, -1, 0.8, { 0, 0, 0 } },
    };
    for (const Case& c : cases) run(c, r4d, ref);
    std::printf("%s: %d failure(s)\n", fails ? "FAIL" : "ok", fails);
    return fails ? 1 : 0;
}
