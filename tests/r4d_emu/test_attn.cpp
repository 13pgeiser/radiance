/* Drives libr4d's windowed attn_paged entry points (r4d_attn_paged_window.hip) through the SIMT
 * emulator and checks every output element against a port of libref's ref_attn_paged (same mask
 * predicates, f64 accumulation). The attn_paged_sink entries too: a sink logit a query head joins
 * the reference's maximum and sum. */
#include "rad_abi.h"
#include "rad_plugin.h"
#include "r4d_plugin.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>

static std::mt19937 rng(1234);
extern int emu_grids;
extern int emu_last_block;   /* threads a block of the last grid: 512 is the WMMA kernel */
static float nrm() { static std::normal_distribution<float> d(0.f, 1.f); return d(rng); }

static RadTensor tens(void* p, uint32_t dt, std::vector<int64_t> shape) {
    RadTensor t{}; t.data = p; t.dtype = dt; t.rank = (uint32_t)shape.size();
    int64_t st = 1;
    for (int i = (int)shape.size() - 1; i >= 0; --i) { t.shape[i] = shape[i]; t.stride[i] = st; st *= shape[i]; }
    return t;
}

struct Case {
    std::string name;
    int hd, gqa, kvh;
    bool i8, causal, ragged, descale;    /* i8: the int8 cache, codes and two f16 scales a slot */
    int window;
    std::vector<int> qlen, ctx;          /* per sequence */
    int missing_block = -1;              /* sequence 0's block index to mark -1, or -1 */
    long long max_ctx = 0;               /* 0: not passed */
    int64_t scratch = 0;                 /* 0: no scratch */
    int qpitch_extra = 0;                /* q as a column slice of a wider buffer */
    int expect_wmma = -1;                /* 1: must take the WMMA kernel, 0: must not, -1: either */
    bool ahead = false;                  /* non-causal, the window bounds the keys behind only */
    bool sink = false;                   /* attn_paged_sink: a sink logit a query head */
};

using Fn = int (*)(const RadArgs*, RadStream);
static Fn pick(int hd, int gqa, bool i8, bool ahead) {
    if (ahead) {
#define A(G) if (hd == 256 && gqa == G) return i8 ? r4d_rad_attn_window_ahead_h256_gqa##G##_i8 : r4d_rad_attn_window_ahead_h256_gqa##G##_bf16;
        A(1) A(2) A(4) A(8)
#undef A
        return nullptr;
    }
#define P(H, G) if (hd == H && gqa == G) return i8 ? r4d_rad_attn_window_h##H##_gqa##G##_i8 : r4d_rad_attn_window_h##H##_gqa##G##_bf16;
    P(128, 1) P(128, 4) P(256, 1) P(256, 2) P(256, 4) P(256, 8) P(512, 1) P(512, 2) P(512, 4) P(512, 8)
    P(512, 16)
#undef P
    return nullptr;
}
static Fn pick_sink(int hd, int gqa, bool i8) {
    if (hd == 64 && gqa == 8)
        return i8 ? r4d_rad_attn_window_sink_h64_gqa8_i8 : r4d_rad_attn_window_sink_h64_gqa8_bf16;
    if (hd == 128 && gqa == 8)
        return i8 ? r4d_rad_attn_window_sink_h128_gqa8_i8 : r4d_rad_attn_window_sink_h128_gqa8_bf16;
    if (hd == 128 && gqa == 16)
        return i8 ? r4d_rad_attn_window_sink_h128_gqa16_i8 : r4d_rad_attn_window_sink_h128_gqa16_bf16;
    return nullptr;
}

static int run(const Case& c) {
    const int n_seq = (int)c.qlen.size(), HD = c.hd, kvh = c.kvh, qh = kvh * c.gqa;
    int rows = 0; for (int q : c.qlen) rows += q;
    /* blocks: each sequence gets ceil(ctx/16) blocks at shuffled ids */
    int maxb = 0; for (int x : c.ctx) maxb = std::max(maxb, (x + 15) / 16);
    maxb += 1;  /* a spare column: the table is wider than any sequence needs */
    const int nblocks = n_seq * maxb + 3;
    std::vector<int> ids(nblocks); for (int i = 0; i < nblocks; ++i) ids[i] = i;
    std::shuffle(ids.begin(), ids.end(), rng);
    std::vector<int> bt(n_seq * maxb, -1);
    int nx = 0;
    for (int s = 0; s < n_seq; ++s) for (int b = 0; b < (c.ctx[s] + 15) / 16; ++b) bt[s * maxb + b] = ids[nx++];
    if (c.missing_block >= 0) bt[c.missing_block] = -1;
    /* the cache, filled everywhere -- including slots past each context, with NaN in some, so a
     * kernel that reads a masked key's V without guarding is caught */
    const int64_t slot = 2 * HD, nel = (int64_t)nblocks * kvh * 16 * slot;
    std::vector<float> kvf(nel);
    std::vector<uint16_t> kvb(nel);
    for (int64_t i = 0; i < nel; ++i) { kvb[i] = rad_f32_to_bf16(nrm()); kvf[i] = rad_bf16_to_f32(kvb[i]); }
    /* The int8 cache's bytes, as kv_store_i8 lays a slot out: K codes, V codes, K's f16 scale, V's.
     * Each slot's two rows get their own magnitude, so a kernel that used one scale for another
     * key's codes is caught; kvf holds code times scale, what the reference reads. */
    const int64_t slot8 = 2 * HD + 4;
    std::vector<uint8_t> kvi(c.i8 ? (size_t)((int64_t)nblocks * kvh * 16 * slot8) : 0);
    if (c.i8)
        for (int64_t r = 0; r < (int64_t)nblocks * kvh * 16; ++r)
            for (int half = 0; half < 2; ++half) {
                const float mag = 0.25f + (float)(rng() % 64) / 8.0f;
                std::vector<float> v((size_t)HD);
                float am = 0.0f;
                for (int d = 0; d < HD; ++d) { v[(size_t)d] = nrm() * mag; am = std::max(am, std::fabs(v[(size_t)d])); }
                const _Float16 s16 = (_Float16)(am / 127.0f);
                const float sc = (float)s16;
                for (int d = 0; d < HD; ++d) {
                    const float q = sc > 0.0f ? std::rint(v[(size_t)d] / sc) : 0.0f;
                    const int8_t code = (int8_t)std::fmin(std::fmax(q, -127.0f), 127.0f);
                    kvi[(size_t)(r * slot8 + half * HD + d)] = (uint8_t)code;
                    kvf[(size_t)(r * slot + half * HD + d)] = (float)code * sc;
                }
                std::memcpy(&kvi[(size_t)(r * slot8 + 2 * HD + 2 * half)], &s16, 2);
            }
    /* poison: every slot at or past a sequence's context in its last block, and every block no
     * table names */
    std::vector<char> named(nblocks, 0);
    for (int s = 0; s < n_seq; ++s) for (int b = 0; b < maxb; ++b) if (bt[s * maxb + b] >= 0) named[bt[s * maxb + b]] = 1;
    /* An int8 slot is poisoned through its scales (an f16 NaN each), which every element of it is
     * multiplied by. */
    auto poison = [&](int64_t i) {
        if (c.i8) {
            const int64_t r = i / slot;
            const uint16_t nan16 = 0x7e00;
            std::memcpy(&kvi[(size_t)(r * slot8 + 2 * HD)], &nan16, 2);
            std::memcpy(&kvi[(size_t)(r * slot8 + 2 * HD + 2)], &nan16, 2);
        } else { kvb[i] = 0x7fc0; }
        kvf[i] = NAN;
    };
    for (int blk = 0; blk < nblocks; ++blk) if (!named[blk]) for (int64_t i = 0; i < kvh * 16 * slot; ++i) poison((int64_t)blk * kvh * 16 * slot + i);
    for (int s = 0; s < n_seq; ++s) {
        const int last = (c.ctx[s] - 1) / 16, blk = bt[s * maxb + last];
        if (blk < 0) continue;
        for (int o = c.ctx[s] % 16 ? c.ctx[s] % 16 : 16; o < 16; ++o)
            for (int h = 0; h < kvh; ++h) for (int d = 0; d < slot; ++d) poison((((int64_t)blk * kvh + h) * 16 + o) * slot + d);
    }
    const int qcols = qh * HD + c.qpitch_extra;
    std::vector<uint16_t> qb((size_t)rows * qcols); std::vector<float> qf(qb.size());
    for (size_t i = 0; i < qb.size(); ++i) { qb[i] = rad_f32_to_bf16(nrm()); qf[i] = rad_bf16_to_f32(qb[i]); }
    std::vector<int> su(c.ctx), cu(n_seq + 1, 0);
    for (int s = 0; s < n_seq; ++s) cu[s + 1] = cu[s] + c.qlen[s];
    std::vector<float> kd(n_seq * kvh, 1.f), vd(n_seq * kvh, 1.f);
    if (c.descale) for (auto* v : {&kd, &vd}) for (auto& x : *v) x = 0.5f + (float)(rng() % 100) / 100.f;
    std::vector<uint16_t> out((size_t)rows * qh * HD, 0xffff);
    std::vector<char> scratch(c.scratch + 64);
    char* sp = scratch.data() + ((16 - ((uintptr_t)scratch.data() & 15)) & 15);

    /* Sinks spread around the scores' scale, a few far above them (the sink takes the maximum) and
     * one far below (it vanishes). */
    std::vector<float> sinks(qh);
    for (int h = 0; h < qh; ++h) sinks[h] = h % 5 == 3 ? 6.f + nrm() : h % 7 == 6 ? -40.f : 1.5f * nrm();
    RadTensor t[9];
    t[0] = tens(qb.data(), RAD_BF16, {rows, qh * HD}); t[0].stride[0] = qcols;
    t[1] = c.i8 ? tens(kvi.data(), RAD_I8, {nblocks, kvh, 16, slot8})
                : tens(kvb.data(), RAD_BF16, {nblocks, kvh, 16, slot});
    t[2] = tens(bt.data(), RAD_I32, {n_seq, maxb});
    t[3] = tens(su.data(), RAD_I32, {n_seq});
    t[4] = c.descale ? tens(kd.data(), RAD_F32, {n_seq, kvh}) : RadTensor{};
    t[5] = c.descale ? tens(vd.data(), RAD_F32, {n_seq, kvh}) : RadTensor{};
    t[6] = c.ragged ? tens(cu.data(), RAD_I32, {n_seq + 1}) : RadTensor{};
    t[7] = tens(out.data(), RAD_BF16, {rows, qh, HD});
    if (c.sink) { t[8] = t[7]; t[7] = tens(sinks.data(), RAD_F32, {qh}); }
    int qmax = 0; for (int q : c.qlen) qmax = std::max(qmax, q);
    std::vector<RadParam> p;
    auto pi = [&](const char* k, long long v) { RadParam x{}; x.key = k; x.kind = RAD_P_INT; x.ival = v; p.push_back(x); };
    auto ps = [&](const char* k, const char* v) { RadParam x{}; x.key = k; x.kind = RAD_P_STR; x.sval = v; p.push_back(x); };
    auto pf = [&](const char* k, double v) { RadParam x{}; x.key = k; x.kind = RAD_P_F64; x.dval = v; p.push_back(x); };
    pi("q_len", qmax + 3);  /* the band bound, above the step's max */
    pi("head_dim", HD); pi("gqa", c.gqa); pi("block_size", 16); pi("causal", c.causal && !c.ahead); pi("window", c.window);
    ps("q_dtype", "bf16"); ps("kv_dtype", c.i8 ? "i8" : "bf16");
    const double scale = 1.0 / std::sqrt((double)HD) * 1.3;   /* not the default: the param must be read */
    pf("scale", scale); pi("n_head", qh); pi("max_seqs", n_seq);
    if (c.max_ctx) pi("max_ctx", c.max_ctx);
    RadArgs a{}; a.t = t; a.n_t = c.sink ? 9 : 8; a.p = p.data(); a.n_p = (int)p.size();
    a.scratch = c.scratch ? sp : nullptr; a.scratch_bytes = c.scratch;
    Fn fn = c.sink ? pick_sink(HD, c.gqa, c.i8) : pick(HD, c.gqa, c.i8, c.ahead);
    if (!fn) { std::printf("%-44s no entry point for this geometry\n", c.name.c_str()); return 1; }
    const int g0 = emu_grids;
    const int rc = fn(&a, nullptr);
    const int launches = emu_grids - g0;
    if (rc != RAD_OK) { std::printf("%-44s launch returned %d\n", c.name.c_str(), rc); return 1; }

    /* the reference */
    double max_err = 0, max_ref = 0, se = 0, sr = 0; long bad = 0, nan_out = 0;
    for (int s = 0; s < n_seq; ++s) for (int i = 0; i < c.qlen[s]; ++i) for (int h = 0; h < qh; ++h) {
        const int tok = cu[s] + i, kh = h / c.gqa, pos = c.ctx[s] - c.qlen[s] + i;
        auto visible = [&](int j) {
            if (c.causal ? j > pos : j >= c.ctx[s]) return false;
            if (c.window > 0) { const int d = pos - j; if (c.causal ? d >= c.window : (d >= c.window || (!c.ahead && d <= -c.window))) return false; }
            return bt[s * maxb + j / 16] >= 0;
        };
        std::vector<double> sc(c.ctx[s], -INFINITY); double mx = -INFINITY;
        for (int j = 0; j < c.ctx[s]; ++j) {
            if (!visible(j)) continue;
            const int64_t kb = (((int64_t)bt[s * maxb + j / 16] * kvh + kh) * 16 + j % 16) * slot;
            double dot = 0; for (int d = 0; d < HD; ++d) dot += (double)qf[(size_t)tok * qcols + h * HD + d] * kvf[kb + d] * kd[s * kvh + kh];
            sc[j] = dot * scale; mx = std::max(mx, sc[j]);
        }
        std::vector<double> acc(HD, 0.0); double sum = 0;
        const bool any = mx > -INFINITY;
        if (c.sink && any) mx = std::max(mx, (double)sinks[h]);
        if (any)
            for (int j = 0; j < c.ctx[s]; ++j) {
                if (sc[j] == -INFINITY) continue;
                const double w = std::exp(sc[j] - mx); sum += w;
                const int64_t kb = (((int64_t)bt[s * maxb + j / 16] * kvh + kh) * 16 + j % 16) * slot;
                for (int d = 0; d < HD; ++d) acc[d] += w * kvf[kb + HD + d] * vd[s * kvh + kh];
            }
        if (c.sink && any) sum += std::exp((double)sinks[h] - mx);
        for (int d = 0; d < HD; ++d) {
            const double ref = sum > 0 ? acc[d] / sum : 0.0;
            const float got = rad_bf16_to_f32(out[((size_t)tok * qh + h) * HD + d]);
            if (std::isnan(got)) { ++nan_out; continue; }
            const double e = std::fabs(got - ref);
            max_err = std::max(max_err, e); max_ref = std::max(max_ref, std::fabs(ref));
            se += e * e; sr += ref * ref;
            if (e > 1e-2 * std::max(1.0, std::fabs(ref)) + 4e-3 * std::fabs(ref)) ++bad;
        }
    }
    const double rel = std::sqrt(se / std::max(sr, 1e-30));
    const bool ok = bad == 0 && nan_out == 0 && rel < 5e-3;
    std::printf("%-44s rows %4d %s rel_l2 %.2e  max_abs %.2e  bad %ld  nan %ld  %s\n", c.name.c_str(), rows,
                launches > 1 ? "split" : emu_last_block == 512 ? "wmma " : "     ", rel, max_err, bad, nan_out,
                ok ? "PASS" : "FAIL");
    if (c.expect_wmma >= 0 && (emu_last_block == 512) != (c.expect_wmma == 1)) {
        std::printf("%-44s took the %s kernel, expected the %s one\n", c.name.c_str(),
                    emu_last_block == 512 ? "WMMA" : "scalar", c.expect_wmma ? "WMMA" : "scalar");
        return 1;
    }
    return ok ? 0 : 1;
}

int main(int argc, char** argv) {
    const int64_t s64  = r4d_rad_attn_window_h64_scratch(nullptr);
    const int64_t s128 = r4d_rad_attn_window_h128_scratch(nullptr);
    const int64_t s256 = r4d_rad_attn_window_h256_scratch(nullptr), s512 = r4d_rad_attn_window_h512_scratch(nullptr);
    std::vector<Case> cases = {
        /* Unlimited-OCR's decoder: h128 MHA, the fused q|k|v plane read at its pitch */
        {"h128 gqa1 decode split", 128, 1, 1, false, true, false, false, 0, {1}, {700}, -1, 0, s128},
        {"h128 gqa1 swa w64 verify16", 128, 1, 1, false, true, false, false, 64, {16}, {1100}},
        {"h128 gqa1 noncausal full", 128, 1, 1, false, false, false, false, 0, {3}, {77}},
        {"wmma h128 gqa1 prefill 200 of 900", 128, 1, 1, false, true, false, false, 0, {200}, {900},
         -1, 0, 0, 0, 1},
        {"wmma h128 gqa1 q-pitch slice", 128, 1, 1, false, true, false, false, 0, {96}, {150}, -1,
         0, 0, 512, 1},
        {"wmma h128 gqa1 swa w1024 ragged", 128, 1, 1, false, true, true, false, 1024, {150, 70},
         {300, 70}, -1, 0, 0, 0, 1},
        /* LFM3: h128, 16 query heads over 4 KV heads; full layers and a 256-token sliding window.
         * Prefill and chunked prefill past the decode leg's band, ragged steps with decode rows, a
         * query whose window starts inside the context, int8 cache */
        {"h128 gqa4 kvh4 full verify17 split", 128, 4, 4, false, true, false, false, 0, {17}, {300}, -1, 262144, s128},
        {"h128 gqa4 kvh4 swa w256 ragged", 128, 4, 4, false, true, true, false, 256, {1, 5, 40}, {600, 77, 300}},
        {"h128 gqa4 kvh2 swa w256 i8+descale split", 128, 4, 2, true, true, false, true, 256, {20}, {700}, -1, 4096, s128},
        {"h128 gqa4 kvh4 noncausal missing-block", 128, 4, 4, false, false, true, false, 0, {4, 2}, {37, 20}, 1},
        {"wmma h128 gqa4 kvh4 full prefill 200 of 900", 128, 4, 4, false, true, false, false, 0, {200}, {900},
         -1, 0, 0, 0, 1},
        {"wmma h128 gqa4 kvh4 swa w256 prefill 300 of 900", 128, 4, 4, false, true, false, false, 256, {300},
         {900}, -1, 0, 0, 0, 1},
        {"wmma h128 gqa4 kvh4 swa w256 ragged + decode rows", 128, 4, 4, false, true, true, false, 256,
         {150, 1, 70}, {500, 50, 70}, -1, 0, 0, 0, 1},
        {"wmma h128 gqa4 kvh2 swa w256 i8+descale", 128, 4, 2, true, true, true, true, 256, {100, 90},
         {400, 90}, -1, 0, 0, 0, 1},
        /* Gemma 4 sliding: h256 gqa2, causal, windowed; a ragged mixed step */
        {"h256 gqa2 swa w64 ragged bf16", 256, 2, 2, false, true, true, false, 64, {1, 5, 40}, {200, 77, 140}},
        {"h256 gqa2 swa w64 ragged i8+descale", 256, 2, 2, true, true, true, true, 64, {1, 5, 40}, {200, 77, 140}},
        /* the real window, a context past it, a verify-sized query */
        {"h256 gqa2 swa w1024 verify16", 256, 2, 1, false, true, false, false, 1024, {16}, {1100}},
        /* split-KV decode: one row a sequence, long context, scratch present */
        {"h256 gqa2 swa w1024 decode split", 256, 2, 2, false, true, true, false, 1024, {1, 1}, {1300, 40}, -1, 0, s256},
        /* Gemma 4 full: h512, causal, no window, at the three TP ratios */
        {"h512 gqa8 full ragged bf16", 512, 8, 1, false, true, true, false, 0, {2, 7}, {90, 33}},
        {"h512 gqa8 full decode split i8", 512, 8, 1, true, true, false, true, 0, {1}, {700}, -1, 4096, s512},
        {"h512 gqa4 full verify16 split", 512, 4, 1, false, true, false, false, 0, {16}, {300}, -1, 1024, s512},
        /* the serving case: max_ctx 262144 gives a decode step 64 splits, most of them empty */
        {"h512 gqa4 full decode, 64 splits, short ctx", 512, 4, 1, false, true, false, false, 0, {4}, {37}, -1, 262144, s512},
        {"h256 gqa2 swa w1024 verify, ragged, splits", 256, 2, 2, true, true, true, true, 1024, {3, 5}, {20, 900}, -1, 262144, s256},
        {"h512 gqa2 full ragged", 512, 2, 2, false, true, true, false, 0, {3, 1, 9}, {50, 64, 9}},
        /* Gemma 4 12B full at TP1: 16 q heads over its one kv head, one position a tile; the
         * assistant's full layer is the same geometry at one row a sequence */
        {"h512 gqa16 full ragged bf16", 512, 16, 1, false, true, true, false, 0, {3, 1, 9}, {50, 64, 9}},
        {"h512 gqa16 full decode split i8", 512, 16, 1, true, true, false, true, 0, {1}, {700}, -1, 4096, s512},
        {"h512 gqa16 full verify16 split", 512, 16, 1, false, true, false, false, 0, {16}, {300}, -1, 1024, s512},
        {"h512 gqa16 full decode, 3 seqs, 64 splits", 512, 16, 1, false, true, true, false, 0, {1, 1, 1}, {40, 90, 300}, -1, 262144, s512},
        {"h512 gqa16 kvh2 noncausal missing-block", 512, 16, 2, false, false, true, false, 0, {4, 2}, {37, 20}, 1},
        /* the coverage the rows claim beyond Gemma: non-causal, two-sided window, a missing block */
        {"h256 gqa4 noncausal w20 missing-block", 256, 4, 1, false, false, true, false, 20, {6, 2}, {70, 30}, 2},
        {"h512 gqa1 noncausal full", 512, 1, 1, false, false, false, false, 0, {4}, {37}},
        {"h256 gqa8 causal q-pitch slice", 256, 8, 1, false, true, false, false, 0, {5}, {21}, -1, 0, 0, 512},
        /* no scratch where a split was wanted: falls back to the unsplit kernel */
        {"h256 gqa2 decode, split wanted, no scratch", 256, 2, 1, false, true, false, false, 0, {1}, {500}},
        /* Prefill-shaped: the WMMA kernel (a 64-row query, or longer) */
        {"wmma h512 gqa4 prefill 200 of 900", 512, 4, 1, false, true, false, false, 0, {200}, {900}, -1, 262144, s512, 0, 1},
        {"wmma h512 gqa8 prefill i8+descale", 512, 8, 1, true, true, false, true, 0, {130}, {130}, -1, 0, 0, 0, 1},
        {"wmma h512 gqa2 kvh2 ragged + decode rows", 512, 2, 2, false, true, true, false, 0, {150, 1, 70}, {300, 50, 70}, -1, 0, 0, 0, 1},
        {"wmma h512 gqa1 noncausal", 512, 1, 1, false, false, false, false, 0, {64}, {100}, -1, 0, 0, 0, 1},
        {"wmma h512 gqa16 prefill 200 of 900", 512, 16, 1, false, true, false, false, 0, {200}, {900}, -1, 262144, s512, 0, 1},
        {"wmma h512 gqa16 ragged + decode rows i8+descale", 512, 16, 1, true, true, true, true, 0, {150, 1, 70}, {300, 50, 70}, -1, 0, 0, 0, 1},
        {"wmma h256 gqa2 swa w1024 prefill 300 of 1500", 256, 2, 2, false, true, false, false, 1024, {300}, {1500}, -1, 0, 0, 0, 1},
        {"wmma h256 gqa2 swa w64 ragged i8+descale", 256, 2, 2, true, true, true, true, 64, {100, 90}, {250, 90}, -1, 0, 0, 0, 1},
        {"wmma h256 gqa4 noncausal w20 missing-block", 256, 4, 1, false, false, true, false, 20, {80, 70}, {200, 70}, 3, 0, 0, 0, 1},
        {"wmma h256 gqa8 causal q-pitch slice", 256, 8, 1, false, true, false, false, 0, {64}, {64}, -1, 0, 0, 512, 1},
        {"wmma h256 gqa1 causal w5 i8", 256, 1, 1, true, true, false, false, 5, {96}, {150}, -1, 0, 0, 0, 1},
        /* Gemma 4's picture runs, read again non-causally up to the run's end: 280 rows after a short
         * prefix, after one the window cuts, q at the fused plane's pitch, a run's tail after a prefix hit */
        {"wmma h256 gqa2 picture 280 of 300", 256, 2, 2, false, false, false, false, 1024, {280}, {300}, -1, 0, 0, 0, 1},
        {"wmma h256 gqa2 picture 280 of 1500 i8", 256, 2, 2, true, false, false, true, 1024, {280}, {1500}, -1, 0, 0, 0, 1},
        {"wmma h256 gqa2 picture q-pitch slice", 256, 2, 2, false, false, false, false, 1024, {96}, {120}, -1, 0, 0, 512, 1},
        {"h256 gqa2 picture tail split", 256, 2, 2, false, false, false, false, 1024, {10}, {1300}, -1, 0, s256, 0, 0},
        /* a picture longer than the window, whose rows read every later key (attn_paged_ahead): the
         * window is 20 here, the rows 70 to 100, and the scalar, split and WMMA kernels all take it */
        {"h256 gqa2 ahead w20 verify-like", 256, 2, 2, false, false, false, false, 20, {6}, {70}, -1, 0, 0, 0, 0, true},
        {"h256 gqa2 ahead w20 ragged i8", 256, 2, 2, true, false, true, true, 20, {3, 1, 9}, {50, 64, 40}, -1, 0, 0, 0, 0, true},
        {"h256 gqa1 ahead w5 missing-block", 256, 1, 1, false, false, true, false, 5, {4, 2}, {37, 20}, 1, 0, 0, 0, 0, true},
        {"h256 gqa4 ahead w20 split", 256, 4, 1, false, false, false, false, 20, {5}, {300}, -1, 4096, s256, 0, 0, true},
        {"wmma h256 gqa2 ahead w20 picture 100 of 100", 256, 2, 2, false, false, false, false, 20, {100}, {100}, -1, 0, 0, 0, 1, true},
        {"wmma h256 gqa2 ahead w20 picture 90 of 300 i8", 256, 2, 2, true, false, false, true, 20, {90}, {300}, -1, 0, 0, 0, 1, true},
        /* the int8 cache (kv_store_i8's slots) at Gemma 4 26B-A4B's two geometries: decode with the
         * split, a ragged verify, prefill on the WMMA kernel with a missing block, the sliding
         * window, a picture's non-causal rows and the open-ended window */
        {"h512 gqa8 i8 decode split", 512, 8, 1, true, true, false, false, 0, {1}, {700}, -1, 4096, s512, 0, -1, false},
        {"h512 gqa8 i8 verify ragged", 512, 8, 1, true, true, true, false, 0, {16, 3}, {300, 70}, -1, 0, 0, 0, 0, false},
        {"wmma h512 gqa8 i8 prefill 130", 512, 8, 1, true, true, false, false, 0, {130}, {130}, -1, 0, 0, 0, 1, false},
        {"wmma h512 gqa8 i8 ragged missing-block", 512, 8, 1, true, true, true, false, 0, {200, 70}, {900, 70}, 3, 0, 0, 0, 1, false},
        {"h256 gqa2 i8 swa w64 ragged", 256, 2, 2, true, true, true, false, 64, {1, 5, 40}, {200, 77, 140}, -1, 0, 0, 0, -1, false},
        {"h256 gqa2 i8 decode split", 256, 2, 2, true, true, false, false, 1024, {1}, {1300}, -1, 4096, s256, 0, -1, false},
        {"wmma h256 gqa2 i8 swa w1024 prefill 300 of 1500", 256, 2, 2, true, true, false, false, 1024, {300}, {1500}, -1, 0, 0, 0, 1, false},
        {"wmma h256 gqa2 i8 picture 280 of 1500", 256, 2, 2, true, false, false, false, 1024, {280}, {1500}, -1, 0, 0, 0, 1, false},
        {"h256 gqa2 i8 ahead w20 ragged", 256, 2, 2, true, false, true, false, 20, {3, 1, 9}, {50, 64, 40}, -1, 0, 0, 0, 0, true},
        {"wmma h256 gqa2 i8 ahead w20 picture 90 of 300", 256, 2, 2, true, false, false, false, 20, {90}, {300}, -1, 0, 0, 0, 1, true},
        /* LiLiCorr's drafter (attn_paged_sink): 32 query heads over 2 KV heads at h128 (16 over 1 at
         * TP 2), a block of 8 non-causal rows past the context, a 1024-token window; one sequence
         * and a batch, unsplit and split, a bf16 and an int8 cache, and a prefill-shaped launch
         * that takes the WMMA kernel (with and without int8 descales) */
        {"sink h128 gqa16 kvh2 block8 w1024", 128, 16, 2, false, false, false, false, 1024, {8}, {1500},
         -1, 0, 0, 0, -1, false, true},
        {"sink h128 gqa16 kvh1 block8 x3 split", 128, 16, 1, false, false, true, false, 1024, {8, 8, 8},
         {900, 40, 2100}, -1, 262144, s128, 0, -1, false, true},
        {"sink h128 gqa16 kvh2 i8+descale split", 128, 16, 2, true, false, false, true, 1024, {8}, {1300},
         -1, 262144, s128, 0, -1, false, true},
        {"sink h128 gqa16 prefill-shaped takes WMMA", 128, 16, 1, false, false, false, false, 1024, {96},
         {400}, -1, 0, 0, 0, 1, false, true},
        {"sink h128 gqa16 missing-block", 128, 16, 1, false, false, false, false, 1024, {8}, {70}, 1,
         0, 0, 0, -1, false, true},
        /* and at TP 4, 8 query heads over the rank's replicated KV head */
        {"sink h128 gqa8 kvh1 block8 w1024", 128, 8, 1, false, false, false, false, 1024, {8}, {1500},
         -1, 0, 0, 0, -1, false, true},
        {"sink h128 gqa8 kvh1 block8 x3 split", 128, 8, 1, false, false, true, false, 1024, {8, 8, 8},
         {900, 40, 2100}, -1, 262144, s128, 0, -1, false, true},
        {"sink h128 gqa8 kvh1 i8+descale split", 128, 8, 1, true, false, false, true, 1024, {8}, {1300},
         -1, 262144, s128, 0, -1, false, true},
        {"sink h128 gqa8 prefill-shaped takes WMMA", 128, 8, 1, false, false, false, false, 1024, {96},
         {400}, -1, 0, 0, 0, 1, false, true},
        {"sink h128 gqa8 prefill-shaped WMMA i8+descale", 128, 8, 1, true, false, false, true, 1024,
         {96}, {400}, -1, 0, 0, 0, 1, false, true},
        {"sink h128 gqa16 prefill-shaped WMMA i8+descale", 128, 16, 1, true, false, false, true, 1024,
         {96}, {400}, -1, 0, 0, 0, 1, false, true},
        /* Recursive Flint (arch/flint): 32 query heads over 4 KV heads at h128 (gqa 8 at TP 1 and
         * 2), causal, a sink on every layer; the sliding layers' 513-token window and the full
         * layers' none. Prefill on the WMMA kernel, ragged with decode rows beside it and with a
         * missing block, and decode on the scalar kernel's split, at both caches. */
        {"sink h128 gqa8 kvh4 causal w513 prefill 300 of 1200", 128, 8, 4, false, true, false, false,
         513, {300}, {1200}, -1, 0, 0, 0, 1, false, true},
        {"sink h128 gqa8 kvh4 causal w513 prefill 300 of 1200 i8", 128, 8, 4, true, true, false, false,
         513, {300}, {1200}, -1, 0, 0, 0, 1, false, true},
        {"sink h128 gqa8 kvh2 causal full prefill 200 of 900 i8", 128, 8, 2, true, true, false, false,
         0, {200}, {900}, -1, 0, 0, 0, 1, false, true},
        {"sink h128 gqa8 kvh2 causal full ragged + decode rows", 128, 8, 2, false, true, true, false,
         0, {150, 1, 70}, {300, 50, 70}, -1, 0, 0, 0, 1, false, true},
        {"sink h128 gqa8 kvh2 causal w513 ragged missing-block i8", 128, 8, 2, true, true, true, false,
         513, {130, 70}, {700, 70}, 3, 0, 0, 0, 1, false, true},
        {"sink h128 gqa8 kvh4 causal w513 decode split i8", 128, 8, 4, true, true, true, false, 513,
         {1, 1}, {1300, 40}, -1, 262144, s128, 0, -1, false, true},
        {"sink h128 gqa8 kvh4 causal full decode split", 128, 8, 4, false, true, true, false, 0,
         {1, 1}, {1300, 40}, -1, 262144, s128, 0, -1, false, true},
        /* OpenAI GPT-OSS (arch/gptoss): 64 query heads over 8 KV heads at h64 (gqa 8), causal,
         * learned sink on every layer, alternating 128-token sliding window and full attention. */
        {"sink h64 gqa8 kvh2 causal w128 decode split", 64, 8, 2, false, true, true, false, 128,
         {1, 1}, {600, 40}, -1, 131072, s64, 0, 0, false, true},
        {"sink h64 gqa8 kvh2 causal w128 decode split i8", 64, 8, 2, true, true, true, false, 128,
         {1, 1}, {600, 40}, -1, 131072, s64, 0, 0, false, true},
        {"sink h64 gqa8 kvh2 causal full decode split", 64, 8, 2, false, true, true, false, 0,
         {1, 1}, {600, 40}, -1, 131072, s64, 0, 0, false, true},
        {"sink h64 gqa8 kvh2 causal w128 prefill 200 of 600", 64, 8, 2, false, true, false, false,
         128, {200}, {600}, -1, 0, 0, 0, 1, false, true},
        {"sink h64 gqa8 kvh2 causal w128 prefill 200 of 600 i8", 64, 8, 2, true, true, false, false,
         128, {200}, {600}, -1, 0, 0, 0, 1, false, true},
        {"sink h64 gqa8 kvh2 causal full prefill 200 of 600", 64, 8, 2, false, true, false, false,
         0, {200}, {600}, -1, 0, 0, 0, 1, false, true},
        {"sink h64 gqa8 kvh2 causal full ragged + decode", 64, 8, 2, false, true, true, false,
         0, {150, 1, 70}, {300, 50, 70}, -1, 0, 0, 0, 1, false, true},
        {"sink h64 gqa8 kvh2 causal w128 missing-block i8", 64, 8, 2, true, true, true, false,
         128, {130, 70}, {400, 70}, 3, 0, 0, 0, 1, false, true},
        /* and what must stay scalar: a verify batch, many sequences, a few rows each */
        {"scalar: 8 x verify16, ragged", 512, 4, 1, false, true, true, false, 0, {16, 16, 16, 16, 16, 16, 16, 16},
         {40, 50, 60, 70, 80, 90, 100, 110}, -1, 262144, s512, 0, 0},
    };
    if (argc > 1 && std::string(argv[1]) == "sweep") {
        const int n = argc > 2 ? std::atoi(argv[2]) : 200;
        int fails = 0, splits = 0, wmmas = 0;
        const int hds[2] = {256, 512}, gqas[4] = {1, 2, 4, 8};
        for (int it = 0; it < n; ++it) {
            Case c;
            c.hd = hds[rng() % 2]; c.gqa = gqas[rng() % 4]; c.kvh = 1 + rng() % 3;
            c.i8 = rng() % 2; c.causal = rng() % 4 != 0; c.ragged = rng() % 2; c.descale = rng() % 2;
            c.window = rng() % 3 == 0 ? 0 : 1 + rng() % 200;
            const int ns = 1 + rng() % 4;
            const bool pre = rng() % 3 == 0;         /* prefill-shaped: the WMMA kernel */
            const int qspan = pre ? 160 : 40, qmin = pre ? 64 : 1;
            const int ql = qmin + rng() % qspan;
            for (int s = 0; s < ns; ++s) {
                int q = c.ragged ? (int)(rng() % 3 == 0 ? 0 : qmin + rng() % qspan) : ql;
                if (c.ragged && s == 0 && q == 0) q = 1;
                c.qlen.push_back(q);
                c.ctx.push_back(q + (int)(rng() % 400));
            }
            if (rng() % 2) c.scratch = c.hd == 256 ? s256 : s512;
            if (rng() % 2) c.max_ctx = 512;
            if (rng() % 5 == 0) c.missing_block = (int)(rng() % ((c.ctx[0] + 15) / 16));
            c.name = "sweep " + std::to_string(it) + " h" + std::to_string(c.hd) + " g" + std::to_string(c.gqa) +
                     " kvh" + std::to_string(c.kvh) + (c.i8 ? " i8" : " bf16") + (c.causal ? " c" : " nc") +
                     " w" + std::to_string(c.window) + (c.ragged ? " rag" : "");
            const int g0 = emu_grids;
            fails += run(c);
            splits += emu_grids - g0 > 1;
            wmmas += emu_last_block == 512;
        }
        std::printf("sweep: %d cases, %d took the split path, %d the WMMA kernel, %d failure(s)\n", n, splits,
                    wmmas, fails);
        return fails ? 1 : 0;
    }
    /* [--shard k/n] [name filter]: --shard runs every n-th case from the k-th, so ctest can split
     * the run into parallel entries. */
    int shard = 0, shards = 1;
    const char* filter = nullptr;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--shard" && i + 1 < argc) {
            if (std::sscanf(argv[++i], "%d/%d", &shard, &shards) != 2 || shards < 1 || shard < 0 ||
                shard >= shards) {
                std::fprintf(stderr, "--shard takes k/n with 0 <= k < n\n");
                return 2;
            }
        } else {
            filter = argv[i];
        }
    }
    int fails = 0;
    for (size_t i = 0; i < cases.size(); ++i) {
        const Case& c = cases[i];
        if ((int)(i % (size_t)shards) != shard) continue;
        if (filter && c.name.find(filter) == std::string::npos) continue;
        fails += run(c);
    }
    std::printf("%d failure(s)\n", fails);
    return fails ? 1 : 0;
}
