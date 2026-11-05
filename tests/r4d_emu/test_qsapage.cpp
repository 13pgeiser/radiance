/* tests/r4d_emu: window residency's pager, libr4d's qsa_page (r4d_qsa_page_u8.hip), on the host SIMT
 * emulator, held to libref's qsa_page byte for byte. libref is the oracle (docs/OPS.md), so the test
 * needs it: ctest sets $RADIANCE_HOME, and without one the test fails rather than checking nothing.
 *
 *   - the plain pager: two decode rows of a selection holding cold, resident and empty entries,
 *     two layers' views of a store, the wide (16-byte) and the byte copy. The emulator runs a
 *     workgroup's waves one after another, so a workgroup that rewrote its entry before its later
 *     waves had read it would leave those waves' share of the fragment uncopied.
 *   - the page cache (`tags`): a run of launches at Flash-Next's selection width (topk 512, 513
 *     pages a row) whose cold slots drift from launch to launch, the emulated plan and fill against
 *     libref's plan after every launch -- selection, pool, tags, both counters -- and every cold
 *     position's page holding its slot's bytes, as the uncached pager's would. Then the widest row
 *     the plan serves (topk 1024), and one page past it refused with nothing written. */
#include "rad_abi.h"
#include "rad_plugin.h"
#include "rad_runtime.h"
#include "r4d_plugin.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <random>
#include <string>
#include <vector>

extern "C" int r4d_rad_qsa_page(const RadArgs* a, RadStream stream);

namespace {

int g_fails = 0;
void fail(const std::string& what) {
    ++g_fails;
    if (g_fails <= 40) std::printf("FAIL %s\n", what.c_str());
}

/* libref's row for `op`, through the plugin's own exports, or null. */
RadLaunchFn load_libref(const char* op) {
    const char* home = std::getenv("RADIANCE_HOME");
    if (!home || !*home) return nullptr;
    const std::string p = std::string(home) + "/kernels/libref.so";
    void* h = dlopen(p.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!h) return nullptr;
    auto open = (int (*)(void))dlsym(h, "rad_plugin_open");
    if (open && open() < 0) return nullptr;
    auto cnt = (int (*)(void))dlsym(h, "rad_kernel_count");
    auto at = (const RadKernelInfo* (*)(int))dlsym(h, "rad_kernel_at");
    if (!cnt || !at) return nullptr;
    for (int i = 0; i < cnt(); ++i) {
        const RadKernelInfo* k = at(i);
        if (k && k->op && !std::strcmp(k->op, op)) return k->launch;
    }
    return nullptr;
}

RadTensor plane(void* buf, uint32_t dt, int64_t rows, int64_t width, int64_t pitch) {
    RadTensor t{};
    t.data = buf;
    t.dtype = dt;
    t.rank = 2;
    t.shape[0] = rows;
    t.shape[1] = width;
    t.stride[0] = pitch;
    t.stride[1] = 1;
    return t;
}

/* The plain pager over one layer's view of a two-layer store: `bb` bytes a fragment (a multiple of
 * 16 takes the wide copy, an odd one the byte copy), the selection of two decode rows. */
void check_page(RadLaunchFn ref_page, std::mt19937& rng, int64_t bb) {
    const int64_t layers = 2, slots = 5, blocks = 12;
    std::vector<uint8_t> store((size_t)(slots * layers * bb));
    for (auto& b : store) b = (uint8_t)rng();
    for (int64_t layer : { 0, 1 }) {
        const int32_t sel0[] = { rad_kv_cold_entry(3), 4, -1, rad_kv_cold_entry(0),
                                 rad_kv_cold_entry(4), 6, rad_kv_cold_entry(1), -1 };
        const int32_t scr[] = { 7, 0, 0, 8, 9, 0, 10, 0 };
        std::vector<int32_t> sw(sel0, sel0 + 8), se(sel0, sel0 + 8), sc(scr, scr + 8);
        std::vector<uint8_t> pw((size_t)(blocks * bb), 0xEE), pe = pw;
        int64_t cw = 5, ce = 5;
        auto go = [&](RadLaunchFn fn, std::vector<int32_t>& sel, std::vector<uint8_t>& pool, int64_t* ctr) {
            RadTensor t[5] = {
                plane(sel.data(), RAD_I32, 2, 4, 4),
                plane(store.data() + layer * bb, RAD_U8, slots, bb, layers * bb),
                plane(pool.data(), RAD_U8, blocks, bb, bb),
                plane(sc.data(), RAD_I32, 2, 4, 4),
                {} };
            t[4].data = ctr; t[4].dtype = RAD_I64; t[4].rank = 1; t[4].shape[0] = 1; t[4].stride[0] = 1;
            RadParam p[5]{};
            p[0] = { "M", RAD_P_INT, 2, 0, nullptr, 0.0 };
            p[1] = { "topk", RAD_P_INT, 3, 0, nullptr, 0.0 };
            p[2] = { "blocks", RAD_P_INT, blocks, 0, nullptr, 0.0 };
            p[3] = { "seqs", RAD_P_INT, 2, 0, nullptr, 0.0 };
            p[4] = { "block_bytes", RAD_P_INT, bb, 0, nullptr, 0.0 };
            RadArgs a{};
            a.t = t; a.n_t = 5; a.p = p; a.n_p = 5;
            return fn(&a, nullptr);
        };
        const int rr = go(ref_page, sw, pw, &cw), re = go(r4d_rad_qsa_page, se, pe, &ce);
        const std::string name = "qsa_page, " + std::to_string(bb) + "-byte fragments, layer " +
                                 std::to_string(layer);
        if (rr != RAD_OK || re != RAD_OK) {
            fail(name + ": libref " + std::to_string(rr) + ", emulated " + std::to_string(re));
            continue;
        }
        int64_t diff = 0, written = 0;
        for (size_t i = 0; i < pw.size(); ++i) diff += pw[i] != pe[i];
        for (size_t i = 0; i < pe.size(); ++i) written += pe[i] != 0xEE;
        const bool same_sel = sw == se, same_ctr = cw == ce && ce == 9;
        if (diff) fail(name + ": " + std::to_string(diff) + " pool bytes differ from libref");
        if (!same_sel) fail(name + ": the selection differs from libref's");
        if (!same_ctr) fail(name + ": the counter is " + std::to_string(ce) + ", libref's " + std::to_string(cw));
        /* A pager that wrote nothing would agree with a libref that wrote nothing. */
        if (written < 3 * bb) fail(name + ": the pages were barely written");
        std::printf("  %-58s %s\n", name.c_str(), diff || !same_sel || !same_ctr ? "DIFFERS" : "libref's bytes");
    }
}

/* The page cache over `launches` launches of two decode rows at `topk`, whose cold slots drift
 * (most kept, some swapped, positions shuffled). */
void check_page_cache(RadLaunchFn ref_page, std::mt19937& rng, int64_t topk, int launches) {
    const int64_t M = 2, w = topk + 1, res = 16;
    const int64_t slots = 3 * w, bb = 64;
    const int64_t blocks = res + M * w;
    std::vector<uint8_t> store((size_t)(slots * bb));
    for (auto& b : store) b = (uint8_t)rng();
    std::vector<int32_t> scr((size_t)(M * w));
    for (int64_t i = 0; i < M * w; ++i) scr[(size_t)i] = (int32_t)(res + i);
    std::shuffle(scr.begin(), scr.end(), rng);
    std::vector<uint8_t> pw((size_t)(blocks * bb), 0xEE), pe = pw;
    std::vector<int32_t> tw((size_t)(M * w), 0), te = tw;
    int64_t cw[2] = { 3, 9 }, ce[2] = { 3, 9 };
    std::vector<std::vector<int32_t>> prev((size_t)M);
    std::vector<int32_t> sv;
    auto go = [&](RadLaunchFn fn, std::vector<int32_t>& sel, std::vector<uint8_t>& pool,
                  std::vector<int32_t>& tags, int64_t* ctr, int64_t mw) {
        RadTensor t[7] = {
            plane(sel.data(), RAD_I32, M, mw, mw),
            plane(store.data(), RAD_U8, slots, bb, bb),
            plane(pool.data(), RAD_U8, blocks, bb, bb),
            plane(scr.data(), RAD_I32, M, mw, mw),
            {}, plane(tags.data(), RAD_I32, M, mw, mw), {} };
        for (int k : { 4, 6 }) {
            t[k].data = ctr + (k == 6); t[k].dtype = RAD_I64; t[k].rank = 1; t[k].shape[0] = 1; t[k].stride[0] = 1;
        }
        RadParam p[5]{};
        p[0] = { "M", RAD_P_INT, M, 0, nullptr, 0.0 };
        p[1] = { "topk", RAD_P_INT, mw - 1, 0, nullptr, 0.0 };
        p[2] = { "blocks", RAD_P_INT, blocks, 0, nullptr, 0.0 };
        p[3] = { "seqs", RAD_P_INT, M, 0, nullptr, 0.0 };
        p[4] = { "block_bytes", RAD_P_INT, bb, 0, nullptr, 0.0 };
        RadArgs a{};
        a.t = t; a.n_t = 7; a.p = p; a.n_p = 5;
        return fn(&a, nullptr);
    };
    int64_t hits_floor = 0;
    for (int l = 0; l < launches; ++l) {
        sv.clear();
        for (int64_t m = 0; m < M; ++m) {
            std::vector<int32_t> cold;
            for (int32_t s : prev[(size_t)m]) if (rng() % 8) cold.push_back(s);
            const int64_t n_cold = w * 3 / 4;
            while ((int64_t)cold.size() < n_cold) {
                const int32_t s = (int32_t)(rng() % (uint32_t)slots);
                if (std::find(cold.begin(), cold.end(), s) == cold.end()) cold.push_back(s);
            }
            cold.resize((size_t)n_cold);
            for (int32_t s : cold)
                hits_floor += std::find(prev[(size_t)m].begin(), prev[(size_t)m].end(), s) !=
                              prev[(size_t)m].end();
            std::vector<int32_t> row;
            for (int32_t s : cold) row.push_back(rad_kv_cold_entry(s));
            while ((int64_t)row.size() < w) row.push_back(rng() % 3 ? (int32_t)(rng() % res) : -1);
            std::shuffle(row.begin(), row.end(), rng);
            sv.insert(sv.end(), row.begin(), row.end());
            prev[(size_t)m] = cold;
        }
        std::vector<int32_t> sw = sv, se = sv;
        const int rr = go(ref_page, sw, pw, tw, cw, w), re = go(r4d_rad_qsa_page, se, pe, te, ce, w);
        const std::string name = "qsa_page with tags, topk " + std::to_string(topk) + ", launch " +
                                 std::to_string(l);
        if (rr != RAD_OK || re != RAD_OK) {
            fail(name + ": libref " + std::to_string(rr) + ", emulated " + std::to_string(re));
            return;
        }
        int64_t diff = 0, wrong = 0;
        for (size_t i = 0; i < pw.size(); ++i) diff += pw[i] != pe[i];
        /* Every cold position names a page holding its slot's bytes: what the uncached pager would
         * have put in front of the attention. */
        for (size_t i = 0; i < sv.size(); ++i) {
            if (sv[i] > -2) continue;
            const int64_t slot = -2 - sv[i];
            if (se[i] < 0 || std::memcmp(pe.data() + (int64_t)se[i] * bb, store.data() + slot * bb,
                                         (size_t)bb))
                ++wrong;
        }
        const bool same = sw == se && tw == te && cw[0] == ce[0] && cw[1] == ce[1];
        if (diff) fail(name + ": " + std::to_string(diff) + " pool bytes differ from libref");
        if (!same) fail(name + ": the selection, tags or counters differ from libref's");
        if (wrong) fail(name + ": " + std::to_string(wrong) + " cold positions name a page without their slot's bytes");
        if (l + 1 == launches) {
            if (ce[1] - 9 < hits_floor)
                fail(name + ": " + std::to_string(ce[1] - 9) + " hits, fewer than the " +
                     std::to_string(hits_floor) + " slots shared with the previous launch");
            std::printf("  %-58s %s (%lld of %lld cold entries hit)\n", name.c_str(),
                        diff || !same || wrong ? "DIFFERS" : "libref's bytes",
                        (long long)(ce[1] - 9), (long long)(ce[0] - 3));
        }
    }
    if (topk != 1024) return;
    /* One page past the plan's LDS: refused, nothing written. */
    std::vector<int32_t> big((size_t)(M * (w + 1)), -1), bs((size_t)(M * (w + 1)), 0);
    big[0] = rad_kv_cold_entry(0);
    std::vector<int32_t> keep = scr;
    scr.assign((size_t)(M * (w + 1)), (int32_t)res);
    std::vector<uint8_t> pk = pe;
    if (go(r4d_rad_qsa_page, big, pe, bs, ce, w + 1) == RAD_OK) fail("a row of 1026 pages was not refused");
    if (pe != pk || big[0] != rad_kv_cold_entry(0)) fail("the refused row wrote");
    scr = keep;
}

}  // namespace

int main() {
    const RadLaunchFn ref_page = load_libref("qsa_page");
    if (!ref_page) {
        std::printf("FAIL libref's qsa_page is not loadable from $RADIANCE_HOME/kernels (%s); the "
                    "oracle is required\n", std::getenv("RADIANCE_HOME") ? "set" : "unset");
        return 1;
    }
    std::mt19937 rng(20261);
    check_page(ref_page, rng, 2048);   /* Flash-Next's fp8 fragment at --tp 2: the wide copy */
    check_page(ref_page, rng, 37);     /* an odd length: the byte copy */
    check_page_cache(ref_page, rng, 512, 6);
    check_page_cache(ref_page, rng, 1024, 2);
    if (g_fails) {
        std::printf("%d failure(s)\n", g_fails);
        return 1;
    }
    std::printf("all qsa_page cases hold libref's bytes\n");
    return 0;
}
