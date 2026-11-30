/* Drives libr4d's windowed attn_paged entry points (r4d_attn_paged_window.hip) through the SIMT
 * emulator and checks every output element against a port of libref's ref_attn_paged (same mask
 * predicates, f64 accumulation). The attn_paged_sink entries too: a sink logit a query head joins
 * the reference's maximum and sum. */
#include "rad_abi.h"
#include "rad_plugin.h"
#include "r4d_plugin.h"
#include "r4d.h"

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
    int entry = 0;                       /* 0: the window unit, 1: the prefill unit (h256 gqa1) */
    int alpha = 0;                       /* 0: nrm() data, 1: the card selftest's 2001-value alphabet */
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
    if (hd == 128 && gqa == 8)
        return i8 ? r4d_rad_attn_window_sink_h128_gqa8_i8 : r4d_rad_attn_window_sink_h128_gqa8_bf16;
    if (hd == 128 && gqa == 16)
        return i8 ? r4d_rad_attn_window_sink_h128_gqa16_i8 : r4d_rad_attn_window_sink_h128_gqa16_bf16;
    return nullptr;
}

static int run(const Case& c) {
    const int n_seq = (int)c.qlen.size(), HD = c.hd, kvh = c.kvh, qh = kvh * c.gqa;
    int rows = 0; for (int q : c.qlen) rows += q;
    /* alpha 1: the card selftest's values, a 2001-value alphabet over [-4, 4): the wider score
     * range peaks the softmax far harder than nrm(), so the f16 path's worst case shows */
    auto gen = [&c]() { return c.alpha ? (float)((int)(rng() % 2001) - 1000) / 250.0f : nrm(); };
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
    for (int64_t i = 0; i < nel; ++i) { kvb[i] = rad_f32_to_bf16(gen()); kvf[i] = rad_bf16_to_f32(kvb[i]); }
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
    for (size_t i = 0; i < qb.size(); ++i) { qb[i] = rad_f32_to_bf16(gen()); qf[i] = rad_bf16_to_f32(qb[i]); }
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
    Fn fn = c.entry == 1 ? r4d_rad_attn_prefill_h256_gqa1_bf16
                         : c.sink ? pick_sink(HD, c.gqa, c.i8) : pick(HD, c.gqa, c.i8, c.ahead);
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
extern "C" int r4d_attn_prefill_h256_gqa1_partial(const R4DArgs* a, hipStream_t s);
extern "C" int r4d_attn_prefill_h256_gqa1_partial_merge(const R4DArgs* a, const float* block,
                                                       hipStream_t s);
extern "C" int r4d_attn_prefill_h256_gqa1_combine(const R4DArgs* a, hipStream_t s);

/* The two-partial merge (r4d_prefill_partial_merge): the running state plus one block partial.
 * Both tables are seeded with known values - row 0 the ordinary case, row 1 an empty running
 * state (the zero weight cut), row 2 an empty block (the same cut), row 3 both empty - and the
 * merged O/m/l is checked against an f64 (O, m, l) combine. The O/m/l partial is the unnormalised
 * form the O_PSPLIT store writes, so the merge leaves it a partial: the final combine applies the
 * bf16 normalise, not this kernel. */
static int run_merge_case() {
    constexpr int HD = 256, ROWS = 4;
    const size_t m_off = (size_t)ROWS * HD, l_off = m_off + ROWS;
    const size_t nbytes = (size_t)ROWS * (HD + 2) * 4;
    std::vector<char> run(nbytes, 0), blk(nbytes, 0);
    float* o_run = (float*)run.data();
    float* m_run = (float*)run.data() + m_off;
    float* l_run = (float*)run.data() + l_off;
    float* o_blk = (float*)blk.data();
    float* m_blk = (float*)blk.data() + m_off;
    float* l_blk = (float*)blk.data() + l_off;
    float m0[ROWS], m1[ROWS], l0[ROWS], l1[ROWS];
    for (int r = 0; r < ROWS; ++r) {
        for (int d = 0; d < HD; ++d) {
            o_run[(size_t)r * HD + d] = 0.02f * (float)((d * 3 + r) % 11) - 0.05f;
            o_blk[(size_t)r * HD + d] = 0.03f * (float)((d * 5 + r) % 7) - 0.06f;
        }
        m0[r] = 1.5f + 0.25f * r;
        m1[r] = 2.0f + 0.25f * r;
        l0[r] = 2.5f + 0.5f * r;
        l1[r] = 1.25f + 0.5f * r;
    }
    m0[1] = -3.0e38f; l0[1] = 0.0f;      /* the empty running state */
    m1[2] = -3.0e38f; l1[2] = 0.0f;      /* the empty block */
    m0[3] = -3.0e38f; m1[3] = -3.0e38f;  /* both empty */
    l0[3] = 0.0f; l1[3] = 0.0f;
    std::vector<float> o_run_seed(ROWS * HD), o_blk_seed(ROWS * HD);
    for (int i = 0; i < ROWS * HD; ++i) { o_run_seed[i] = o_run[i]; o_blk_seed[i] = o_blk[i]; }
    for (int r = 0; r < ROWS; ++r) { m_run[r] = m0[r]; m_blk[r] = m1[r]; l_run[r] = l0[r]; l_blk[r] = l1[r]; }
    R4DArgs a{};
    a.head_dim = HD; a.block_size = 16; a.q_heads = 1; a.kv_heads = 1;
    a.num_seqs = 1; a.q_len = ROWS; a.total_q = ROWS; a.causal = 0;
    a.splits = 1; a.scratch = run.data();
    const int rc = r4d_attn_prefill_h256_gqa1_partial_merge(&a, (const float*)blk.data(), nullptr);
    if (rc != 0) { std::printf("two-partial merge: launch returned %d\n", rc); return 1; }
    int bad = 0;
    for (int r = 0; r < ROWS; ++r) {
        const double mg = std::max((double)m0[r], (double)m1[r]);
        const double w0 = m0[r] <= -3.0e38f ? 0.0 : std::exp2(m0[r] - mg);
        const double w1 = m1[r] <= -3.0e38f ? 0.0 : std::exp2(m1[r] - mg);
        const double ref_l = w0 * l0[r] + w1 * l1[r];
        auto tol = [](double ref) { return 0.002 + 0.008 * std::fabs(ref); };
        for (int d = 0; d < HD; ++d) {
            const double ref = w0 * o_run_seed[(size_t)r * HD + d] + w1 * o_blk_seed[(size_t)r * HD + d];
            if (std::fabs((double)o_run[(size_t)r * HD + d] - ref) > tol(ref)) ++bad;
        }
        if (std::fabs((double)((const float*)run.data() + m_off)[r] - mg) > 0.001) ++bad;
        if (std::fabs((double)((const float*)run.data() + l_off)[r] - ref_l) > tol(ref_l)) ++bad;
    }
    std::printf("%-44s two-partial merge %s\n", "two-partial merge (f64 combine)",
                bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}

/* One history segment of the decompressed chain: its keys as a paged cache, identity table. */
struct ChainSeg {
    int ctx, nblk;
    std::vector<uint16_t> kv;
    std::vector<float> kvf;
    std::vector<int> bt, su;
};
static ChainSeg make_seg(int ctx, int qh) {
    constexpr int HD = 256, BS = 16;
    const size_t slot = 2 * HD;
    ChainSeg s{};
    s.ctx = ctx;
    s.nblk = (ctx + BS - 1) / BS;
    s.kv.resize((size_t)s.nblk * (size_t)qh * BS * slot);
    s.kvf.resize(s.kv.size());
    for (size_t i = 0; i < s.kv.size(); ++i) {
        s.kv[i] = rad_f32_to_bf16(nrm());
        s.kvf[i] = rad_bf16_to_f32(s.kv[i]);
    }
    s.bt.resize(s.nblk);
    for (int b = 0; b < s.nblk; ++b) s.bt[b] = b;
    s.su = {ctx};
    return s;
}

/* The decompressed chain end to end (the note's 1.5): the causal chunk launch seeds the running
 * state, two non-causal history-block launches merge into it one at a time, and the final
 * combine normalises to bf16. Checked against one f64 softmax over all three segments: each row
 * sees its own chunk keys causally and every history key. At one head the cache is a flat
 * [blk][token] row; at four heads it is [blk][head], the selftest check's layout. */
static int run_chain_case(int qh) {
    constexpr int HD = 256, ROWS = 256;
    constexpr int CTX_A = ROWS;    /* the chunk: one key a row, the causal form */
    constexpr int CTX_B = 256;     /* history block 1, non-causal */
    constexpr int CTX_C = 128;     /* history block 2, non-causal */
    const size_t slot = 2 * HD;
    const double scale = 1.0 / std::sqrt((double)HD) * 1.3;
    ChainSeg A = make_seg(CTX_A, qh), B = make_seg(CTX_B, qh), C = make_seg(CTX_C, qh);
    std::vector<uint16_t> qb((size_t)ROWS * qh * HD);
    std::vector<float> qf(qb.size());
    for (size_t i = 0; i < qb.size(); ++i) {
        qb[i] = rad_f32_to_bf16(nrm());
        qf[i] = rad_bf16_to_f32(qb[i]);
    }
    auto args_for = [&](const ChainSeg& s, void* scratch, void* out, int causal) {
        R4DArgs a{};
        a.q = qb.data();
        a.kv = s.kv.data();
        a.block_table = s.bt.data();
        a.seqused_k = s.su.data();
        a.out = out;
        a.scratch = scratch;
        a.num_seqs = 1;
        a.q_len = ROWS;
        a.total_q = ROWS;
        a.q_heads = qh;
        a.kv_heads = qh;
        a.head_dim = HD;
        a.block_size = 16;
        a.max_blocks = s.nblk;
        a.kv_block_stride = (long)qh * 16 * slot; /* the cache is [blk][head] */
        a.kv_head_stride = 16 * slot;
        a.scale = (float)scale;
        a.splits = 1;
        a.max_ctx = s.ctx;
        a.causal = causal;
        return a;
    };
    const size_t tbl = (size_t)ROWS * qh * (HD + 2);
    std::vector<float> run(tbl), blk(tbl), dummy(tbl);
    std::fill(run.begin(), run.end(), 0.0f);
    std::vector<uint16_t> out((size_t)ROWS * qh * HD, 0xffff);
    R4DArgs a_run = args_for(A, run.data(), dummy.data(), 1);
    R4DArgs a_blk_b = args_for(B, blk.data(), dummy.data(), 0);
    R4DArgs a_blk_c = args_for(C, blk.data(), dummy.data(), 0);
    R4DArgs a_out = args_for(A, run.data(), out.data(), 1);
    const int rc1 = r4d_attn_prefill_h256_gqa1_partial(&a_run, nullptr);
    const int rc2 = r4d_attn_prefill_h256_gqa1_partial(&a_blk_b, nullptr);
    const int rc3 = r4d_attn_prefill_h256_gqa1_partial_merge(&a_run, blk.data(), nullptr);
    const int rc4 = r4d_attn_prefill_h256_gqa1_partial(&a_blk_c, nullptr);
    const int rc5 = r4d_attn_prefill_h256_gqa1_partial_merge(&a_run, blk.data(), nullptr);
    const int rc6 = r4d_attn_prefill_h256_gqa1_combine(&a_out, nullptr);
    if (rc1 || rc2 || rc3 || rc4 || rc5 || rc6) {
        std::printf("three-segment chain qh%d: launch returned %d %d %d %d %d %d\n", qh,
                    rc1, rc2, rc3, rc4, rc5, rc6);
        return 1;
    }
    double max_err = 0, max_ref = 0, se = 0, sr = 0;
    long bad = 0, nan_out = 0;
    for (int i = 0; i < ROWS; ++i)
        for (int h = 0; h < qh; ++h) {
            struct Item { double s; const float* v; };
            std::vector<Item> items;
            double mx = -INFINITY;
            auto add = [&](const ChainSeg& s, int j) {
                const size_t kb = (((size_t)(j / 16) * qh + (size_t)h) * 16 + (size_t)(j % 16)) * slot;
                double dot = 0;
                for (int d = 0; d < HD; ++d)
                    dot += (double)qf[((size_t)i * qh + (size_t)h) * HD + d] * s.kvf[kb + d];
                items.push_back({dot * scale, s.kvf.data() + kb + HD});
                mx = std::max(mx, dot * scale);
            };
            for (int j = 0; j <= i; ++j) add(A, j);          /* the chunk, causal */
            for (int j = 0; j < CTX_B; ++j) add(B, j);       /* history block 1, all of it */
            for (int j = 0; j < CTX_C; ++j) add(C, j);       /* history block 2, all of it */
            double sum = 0;
            std::vector<double> acc(HD, 0.0);
            for (const Item& it : items) {
                const double w = std::exp(it.s - mx);
                sum += w;
                for (int d = 0; d < HD; ++d) acc[d] += w * it.v[d];
            }
            for (int d = 0; d < HD; ++d) {
                const double ref = sum > 0 ? acc[d] / sum : 0.0;
                const float got = rad_bf16_to_f32(out[((size_t)i * qh + (size_t)h) * HD + d]);
                if (std::isnan(got)) { ++nan_out; continue; }
                const double e = std::fabs(got - ref);
                max_err = std::max(max_err, e);
                max_ref = std::max(max_ref, std::fabs(ref));
                se += e * e;
                sr += ref * ref;
                if (e > 1e-2 * std::max(1.0, std::fabs(ref)) + 4e-3 * std::fabs(ref)) ++bad;
            }
        }
    const double rel = std::sqrt(se / std::max(sr, 1e-30));
    const bool ok = bad == 0 && nan_out == 0 && rel < 5e-3;
    std::printf("%-44s rows %4d x qh%2d rel_l2 %.2e  max_abs %.2e  bad %ld  nan %ld  %s\n",
                "three-segment chain (f64 softmax)", ROWS, qh, rel, max_err, bad, nan_out,
                ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

/* The decompressed chain with two sequences of different lengths (the multi-sequence path):
 * each sequence's rows (cu_seqlens) sit in its own block-table row and its own key region, the
 * chunk launch is causal within a sequence, the two history launches non-causal per sequence,
 * and the combine reads every row. Sequence 0 ends before the last block: its extent there is 0,
 * the launch stores the empty partial (O = 0, m = -3e38, l = 0), and the merge keeps its
 * running state. Checked against one f64 softmax per row over its own sequence's segments.
 * Each launch takes its own table (key position to its segment's blocks). */
static int run_chain_ragged(int qh) {
    constexpr int HD = 256, BS = 16;
    constexpr int R0 = 128, R1 = 160;  /* the two chunks */
    constexpr int CB0 = 256, CB1 = 192;  /* history block 1, per sequence */
    constexpr int CC0 = 0, CC1 = 64;     /* history block 2: sequence 0 ends before it */
    constexpr int RQ = R0 + R1;
    const size_t slot = 2 * HD;
    const double scale = 1.0 / std::sqrt((double)HD) * 1.3;
    const int cu[3] = {0, R0, RQ};
    const int ctx[2][3] = {{R0, CB0, CC0}, {R1, CB1, CC1}};
    const int nblk[2][3] = {{R0 / BS, CB0 / BS, CC0 / BS}, {R1 / BS, CB1 / BS, CC1 / BS}};
    const int tot0 = nblk[0][0] + nblk[0][1] + nblk[0][2];
    /* The segments' keys, sequence first, each sequence's own block region. */
    const int base[2][3] = {{0, nblk[0][0], nblk[0][0] + nblk[0][1]},
                            {tot0, tot0 + nblk[1][0], tot0 + nblk[1][0] + nblk[1][1]}};
    const int total_blk = tot0 + nblk[1][0] + nblk[1][1] + nblk[1][2];
    const int nblk_max = total_blk;
    std::vector<uint16_t> kv((size_t)total_blk * qh * BS * slot);
    std::vector<float> kvf(kv.size());
    for (size_t i = 0; i < kv.size(); ++i) {
        kv[i] = rad_f32_to_bf16(nrm());
        kvf[i] = rad_bf16_to_f32(kv[i]);
    }
    /* Each launch takes its own table, as the chain's scratch does: the table maps the key's
     * position to the launch's own segment's blocks, the rows pitch by the total block count,
     * as the scratch's identity table does. */
    std::vector<int> bt[3];
    for (int seg = 0; seg < 3; ++seg) {
        bt[seg].assign((size_t)2 * nblk_max, -1);
        for (int s = 0; s < 2; ++s)
            for (int b = 0; b < nblk[s][seg]; ++b) bt[seg][(size_t)s * nblk_max + b] = base[s][seg] + b;
    }
    std::vector<uint16_t> qb((size_t)RQ * qh * HD);
    std::vector<float> qf(qb.size());
    for (size_t i = 0; i < qb.size(); ++i) {
        qb[i] = rad_f32_to_bf16(nrm());
        qf[i] = rad_bf16_to_f32(qb[i]);
    }
    auto args_for = [&](const int* seg_bt, const int* seg_su, void* scratch, void* out,
                        int causal, int ctx_sel) {
        R4DArgs a{};
        a.q = qb.data();
        a.kv = kv.data();
        a.block_table = seg_bt;
        a.seqused_k = seg_su;
        a.cu_q = cu;
        a.out = out;
        a.scratch = scratch;
        a.num_seqs = 2;
        a.q_len = R1;  /* the batch maximum: grid.x, a shorter sequence exits inside */
        a.total_q = RQ;
        a.q_heads = qh;
        a.kv_heads = qh;
        a.head_dim = HD;
        a.block_size = BS;
        a.max_blocks = nblk_max;
        a.kv_block_stride = (long)qh * BS * slot; /* the cache is [blk][head] */
        a.kv_head_stride = BS * slot;
        a.scale = (float)scale;
        a.splits = 1;
        a.max_ctx = std::max(ctx[0][ctx_sel], ctx[1][ctx_sel]);
        a.causal = causal;
        return a;
    };
    const size_t tbl = (size_t)RQ * qh * (HD + 2);
    std::vector<float> run(tbl), blk(tbl), dummy(tbl);
    std::fill(run.begin(), run.end(), 0.0f);
    std::vector<uint16_t> out((size_t)RQ * qh * HD, 0xffff);
    const int su_chunk[2] = {R0, R1};
    const int su_b[2] = {CB0, CB1};
    const int su_c[2] = {CC0, CC1};
    R4DArgs a_run  = args_for(bt[0].data(), su_chunk, run.data(), dummy.data(), 1, 0);
    R4DArgs a_blk_b = args_for(bt[1].data(), su_b, blk.data(), dummy.data(), 0, 1);
    R4DArgs a_blk_c = args_for(bt[2].data(), su_c, blk.data(), dummy.data(), 0, 2);
    R4DArgs a_out  = args_for(bt[0].data(), su_chunk, run.data(), out.data(), 1, 0);
    const int rc1 = r4d_attn_prefill_h256_gqa1_partial(&a_run, nullptr);
    const int rc2 = r4d_attn_prefill_h256_gqa1_partial(&a_blk_b, nullptr);
    const int rc3 = r4d_attn_prefill_h256_gqa1_partial_merge(&a_run, blk.data(), nullptr);
    const int rc4 = r4d_attn_prefill_h256_gqa1_partial(&a_blk_c, nullptr);
    const int rc5 = r4d_attn_prefill_h256_gqa1_partial_merge(&a_run, blk.data(), nullptr);
    const int rc6 = r4d_attn_prefill_h256_gqa1_combine(&a_out, nullptr);
    if (rc1 || rc2 || rc3 || rc4 || rc5 || rc6) {
        std::printf("ragged two-sequence chain qh%d: launch returned %d %d %d %d %d %d\n", qh,
                    rc1, rc2, rc3, rc4, rc5, rc6);
        return 1;
    }
    double max_err = 0, max_ref = 0, se = 0, sr = 0;
    long bad = 0, nan_out = 0;
    for (int g = 0; g < RQ; ++g)
        for (int h = 0; h < qh; ++h) {
            const int s = g < R0 ? 0 : 1, i = g - cu[s];
            struct Item { double s; const float* v; };
            std::vector<Item> items;
            double mx = -INFINITY;
            auto add = [&](int seg, int j) {
                const int k = base[s][seg] * qh * BS * slot + (j / BS) * qh * BS * slot + h * BS * slot
                              + (j % BS) * slot;
                double dot = 0;
                for (int d = 0; d < HD; ++d)
                    dot += (double)qf[((size_t)g * qh + (size_t)h) * HD + d] * kvf[k + d];
                items.push_back({dot * scale, kvf.data() + k + HD});
                mx = std::max(mx, dot * scale);
            };
            for (int j = 0; j <= i; ++j) add(0, j);          /* the chunk, causal, own sequence */
            for (int j = 0; j < ctx[s][1]; ++j) add(1, j);    /* history block 1 */
            for (int j = 0; j < ctx[s][2]; ++j) add(2, j);    /* history block 2 */
            double sum = 0;
            std::vector<double> acc(HD, 0.0);
            for (const Item& it : items) {
                const double w = std::exp(it.s - mx);
                sum += w;
                for (int d = 0; d < HD; ++d) acc[d] += w * it.v[d];
            }
            for (int d = 0; d < HD; ++d) {
                const double ref = sum > 0 ? acc[d] / sum : 0.0;
                const float got = rad_bf16_to_f32(out[((size_t)g * qh + (size_t)h) * HD + d]);
                if (std::isnan(got)) { ++nan_out; continue; }
                const double e = std::fabs(got - ref);
                max_err = std::max(max_err, e);
                max_ref = std::max(max_ref, std::fabs(ref));
                se += e * e;
                sr += ref * ref;
                if (e > 1e-2 * std::max(1.0, std::fabs(ref)) + 4e-3 * std::fabs(ref)) ++bad;
            }
        }
    const double rel = std::sqrt(se / std::max(sr, 1e-30));
    const bool ok = bad == 0 && nan_out == 0 && rel < 5e-3;
    std::printf("%-44s rows %4d x qh%2d rel_l2 %.2e  max_abs %.2e  bad %ld  nan %ld  %s\n",
                "ragged two-sequence chain (f64 softmax)", RQ, qh, rel, max_err, bad, nan_out,
                ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

/* Exercises the RadArgs entry points (r4d_rad_attn_partial, r4d_rad_attn_partial_merge,
 * r4d_rad_attn_combine) with Ling's 1/sqrt(192) scale over 256-padded queries and a two-sequence
 * ragged batch, checking against an f64 softmax reference. */
static int run_rad_chain_case(int qh) {
    constexpr int HD = 256, BS = 16, slot = 2 * HD;
    constexpr int R0 = 32, R1 = 48, RQ = R0 + R1;
    constexpr int H0 = 32, H1 = 64;
    const int nblk_slot = 4;
    const int total_blks = 2 * nblk_slot;
    const double scale = 1.0 / std::sqrt(192.0);
    std::mt19937 rng(0x52414443u + (unsigned)qh);
    auto nrm = [&] { return std::normal_distribution<float>(0.0f, 0.3f)(rng); };

    std::vector<uint16_t> qb((size_t)RQ * qh * HD, 0);
    std::vector<float> qf(qb.size(), 0.0f);
    for (int r = 0; r < RQ; ++r)
        for (int h = 0; h < qh; ++h)
            for (int d = 0; d < 192; ++d) {
                const size_t idx = ((size_t)r * qh + (size_t)h) * HD + d;
                qb[idx] = rad_f32_to_bf16(nrm());
                qf[idx] = rad_bf16_to_f32(qb[idx]);
            }

    auto fill_kv = [&](std::vector<uint16_t>& kv, std::vector<float>& kvf) {
        kv.assign((size_t)total_blks * qh * BS * slot, 0);
        kvf.assign(kv.size(), 0.0f);
        for (int p = 0; p < total_blks; ++p)
            for (int h = 0; h < qh; ++h)
                for (int t = 0; t < BS; ++t) {
                    const size_t base = (((size_t)p * qh + (size_t)h) * BS + t) * slot;
                    for (int d = 0; d < 192; ++d) {
                        kv[base + d] = rad_f32_to_bf16(nrm());
                        kvf[base + d] = rad_bf16_to_f32(kv[base + d]);
                    }
                    for (int d = 0; d < 128; ++d) {
                        kv[base + HD + d] = rad_f32_to_bf16(nrm());
                        kvf[base + HD + d] = rad_bf16_to_f32(kv[base + HD + d]);
                    }
                }
    };
    std::vector<uint16_t> kv_c, kv_h;
    std::vector<float> kvf_c, kvf_h;
    fill_kv(kv_c, kvf_c);
    fill_kv(kv_h, kvf_h);

    /* Identity page table with -1 past each slot's pages (matching pages_fill). */
    std::vector<int> pages((size_t)2 * total_blks, -1);
    for (int s = 0; s < 2; ++s)
        for (int p = 0; p < nblk_slot; ++p) pages[(size_t)s * total_blks + p] = s * nblk_slot + p;
    const int cu[3] = {0, R0, RQ};
    const int su_c[2] = {R0, R1};
    const int su_h[2] = {H0, H1};
    const size_t tbl = (size_t)RQ * qh * (HD + 2);
    std::vector<float> run(tbl, 0.0f), blk(tbl, 0.0f);
    std::vector<uint16_t> out((size_t)RQ * qh * HD, 0xffff);

    auto mk = [](void* ptr, uint32_t dt, std::initializer_list<int64_t> sh) {
        RadTensor t{};
        t.data = ptr;
        t.dtype = dt;
        t.rank = (int)sh.size();
        int i = 0;
        for (int64_t v : sh) t.shape[i++] = v;
        int64_t st = 1;
        for (int k = t.rank - 1; k >= 0; --k) { t.stride[k] = st; st *= t.shape[k]; }
        return t;
    };
    auto pi = [](const char* k, int64_t v) { RadParam p{}; p.key = k; p.kind = RAD_P_INT; p.ival = v; return p; };
    auto pf = [](const char* k, double v)  { RadParam p{}; p.key = k; p.kind = RAD_P_F64; p.dval = v; return p; };
    auto ps = [](const char* k, const char* v) { RadParam p{}; p.key = k; p.kind = RAD_P_STR; p.sval = v; return p; };

    RadTensor t_q = mk(qb.data(), RAD_BF16, {RQ, qh, HD});
    RadTensor t_bt = mk(pages.data(), RAD_I32, {2, total_blks});
    RadTensor t_cu = mk((void*)cu, RAD_I32, {3});
    RadTensor t_run = mk(run.data(), RAD_F32, {RQ, qh, HD + 2});
    RadTensor t_blk = mk(blk.data(), RAD_F32, {RQ, qh, HD + 2});
    RadTensor t_out = mk(out.data(), RAD_BF16, {RQ, qh, HD});

    auto call_partial = [&](std::vector<uint16_t>& kv, const int* su, RadTensor dst, int causal) {
        RadTensor ts[6] = {t_q, mk(kv.data(), RAD_BF16, {total_blks, qh, BS, slot}),
                           t_bt, mk((void*)su, RAD_I32, {2}), t_cu, dst};
        RadParam ps_[8] = {pi("M", RQ), pi("heads", qh), pi("head_dim", HD),
                           pi("block_size", BS), pi("n_seq", 2), pi("causal", causal),
                           pf("scale", scale), ps("dtype", "bf16")};
        RadArgs a{}; a.t = ts; a.n_t = 6; a.p = ps_; a.n_p = 8;
        return r4d_rad_attn_partial(&a, nullptr);
    };
    const int rc1 = call_partial(kv_c, su_c, t_run, 1);
    const int rc2 = call_partial(kv_h, su_h, t_blk, 0);
    /* The engine's issue passes the M band's high in the param, not the row count (rad_abi.h:
     * the ranges collapsed); the launch takes the row count from the tensor. */
    RadTensor tm[2] = {t_run, t_blk};
    RadParam pm[4] = {pi("M", 8192), pi("heads", qh), pi("head_dim", HD), ps("dtype", "f32")};
    RadArgs am{}; am.t = tm; am.n_t = 2; am.p = pm; am.n_p = 4;
    const int rc3 = r4d_rad_attn_partial_merge(&am, nullptr);
    RadTensor tc[2] = {t_run, t_out};
    RadParam pc[4] = {pi("M", 8192), pi("heads", qh), pi("head_dim", HD), ps("dtype", "bf16")};
    RadArgs ac{}; ac.t = tc; ac.n_t = 2; ac.p = pc; ac.n_p = 4;
    const int rc4 = r4d_rad_attn_combine(&ac, nullptr);
    if (rc1 || rc2 || rc3 || rc4) {
        std::printf("rad chain qh%d: launch returned %d %d %d %d  FAIL\n", qh, rc1, rc2, rc3, rc4);
        return 1;
    }

    double max_err = 0, se = 0, sr = 0;
    long bad = 0, nan_out = 0;
    for (int g = 0; g < RQ; ++g)
        for (int h = 0; h < qh; ++h) {
            const int s = g < R0 ? 0 : 1, i = g - cu[s];
            const int hist = s == 0 ? H0 : H1;
            struct Item { double sc; const float* v; };
            std::vector<Item> items;
            double mx = -INFINITY;
            auto add = [&](const std::vector<float>& kf, int j) {
                const int pg = s * nblk_slot + j / BS;
                const size_t k = ((((size_t)pg * qh + (size_t)h) * BS + (j % BS)) * slot);
                double dot = 0;
                for (int d = 0; d < HD; ++d)
                    dot += (double)qf[((size_t)g * qh + (size_t)h) * HD + d] * kf[k + d];
                items.push_back({dot * scale, kf.data() + k + HD});
                mx = std::max(mx, dot * scale);
            };
            for (int j = 0; j <= i; ++j) add(kvf_c, j);
            for (int j = 0; j < hist; ++j) add(kvf_h, j);
            double sum = 0;
            std::vector<double> acc(HD, 0.0);
            for (const Item& it : items) {
                const double w = std::exp(it.sc - mx);
                sum += w;
                for (int d = 0; d < HD; ++d) acc[d] += w * it.v[d];
            }
            for (int d = 0; d < HD; ++d) {
                const double ref = sum > 0 ? acc[d] / sum : 0.0;
                const float got = rad_bf16_to_f32(out[((size_t)g * qh + (size_t)h) * HD + d]);
                if (std::isnan(got)) { ++nan_out; continue; }
                const double e = std::fabs(got - ref);
                max_err = std::max(max_err, e);
                se += e * e;
                sr += ref * ref;
                if (e > 1e-2 * std::max(1.0, std::fabs(ref)) + 4e-3 * std::fabs(ref)) ++bad;
            }
        }
    const double rel = std::sqrt(se / std::max(sr, 1e-30));
    const bool ok = bad == 0 && nan_out == 0 && rel < 5e-3;
    std::printf("%-44s rows %4d x qh%2d rel_l2 %.2e  max_abs %.2e  bad %ld  nan %ld  %s\n",
                "rad_args two-seq chain (scale 1/sqrt(192))", RQ, qh, rel, max_err, bad, nan_out,
                ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

int main(int argc, char** argv) {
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
        /* and what must stay scalar: a verify batch, many sequences, a few rows each */
        {"scalar: 8 x verify16, ragged", 512, 4, 1, false, true, true, false, 0, {16, 16, 16, 16, 16, 16, 16, 16},
         {40, 50, 60, 70, 80, 90, 100, 110}, -1, 262144, s512, 0, 0},
        /* The decompressed prefill row (attn_prefill_h256_gqa1_bf16kv): causal at depth, the
         * split-KV merge, ragged, a missing page, and the non-causal segment. The card's full
         * shape (M 2048 over 64k) is the card's to run; these are the same code at emu scale. */
        {"prefill h256 gqa1 96 of 4096", 256, 1, 1, false, true, false, false, 0, {96}, {4096},
         -1, 0, 0, 0, -1, false, false, 1},
        {"prefill h256 gqa1 split 96 of 4096", 256, 1, 1, false, true, false, false, 0, {96}, {4096},
         -1, 0, 8388608, 0, -1, false, false, 1},
        {"prefill h256 gqa1 ragged 64+40 of 1500/40", 256, 1, 1, false, true, true, false, 0,
         {64, 40}, {1500, 40}, -1, 0, 0, 0, -1, false, false, 1},
        {"prefill h256 gqa1 missing page", 256, 1, 1, false, true, false, false, 0, {64}, {400},
         2, 0, 0, 0, -1, false, false, 1},
        {"prefill h256 gqa1 non-causal 96 of 900", 256, 1, 1, false, false, false, false, 0,
         {96}, {900}, -1, 0, 0, 0, -1, false, false, 1},
        {"prefill h256 gqa1 non-causal missing page", 256, 1, 1, false, false, false, false, 0,
         {96}, {900}, 5, 0, 0, 0, -1, false, false, 1},
        {"prefill h256 gqa1 split ragged 104 of 1500/40", 256, 1, 1, false, true, true, false, 0,
         {64, 40}, {1500, 40}, -1, 0, 8388608, 0, -1, false, false, 1},
        /* Card-geometry dense subcases (the r4d_selftest h256 gqa1 dense check at 4 KV heads,
         * no cu tensor): the same shapes at emu scale, with the card's 2001-value alphabet values
         * (the peaked-softmax data), so the emu's max_abs is the host measure of the row's f16
         * deviation at the card's geometry - causal at 8k depth with a missing page, the
         * non-causal segment with a missing page, and the small causal step. */
        {"prefill h256 gqa1 kvh4 causal 128+128 of 8192/4096 missing", 256, 1, 4, false, true, false,
         false, 0, {128, 128}, {8192, 4096}, 200, 0, 0, 0, -1, false, false, 1, 1},
        {"prefill h256 gqa1 kvh4 non-causal 64 of 2048 missing", 256, 1, 4, false, false, false,
         false, 0, {64}, {2048}, 126, 0, 0, 0, -1, false, false, 1, 1},
        {"prefill h256 gqa1 kvh4 causal 7 of 249", 256, 1, 4, false, true, false,
         false, 0, {7}, {249}, -1, 0, 0, 0, -1, false, false, 1, 1},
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
    /* The two-partial merge and the three-segment chain run once, outside the shard loop: direct
     * checks of the entry points, not row-table cases. */
    int fails = run_merge_case() + run_chain_case(1) + run_chain_case(4)
                + run_chain_ragged(1) + run_chain_ragged(4)
                + run_rad_chain_case(2) + run_rad_chain_case(4);
    for (size_t i = 0; i < cases.size(); ++i) {
        const Case& c = cases[i];
        if ((int)(i % (size_t)shards) != shard) continue;
        if (filter && c.name.find(filter) == std::string::npos) continue;
        fails += run(c);
    }
    std::printf("%d failure(s)\n", fails);
    return fails ? 1 : 0;
}
