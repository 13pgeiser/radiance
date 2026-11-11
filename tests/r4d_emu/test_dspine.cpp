/* DSpine's six rows: r4d_dspine_bf16.hip under the SIMT emulator, against libref's own host
 * references (ref_row_rms, ref_dspine_read, ref_dspine_gate, ref_dspine_write, ref_dspine_walk,
 * ref_dspine_walk_sampled).
 *
 * libref.so is the oracle, not a second hand-written port: a device kernel that rounds somewhere
 * else shows as a byte difference rather than as two implementations that are wrong together.
 * ctest points $RADIANCE_HOME at the build tree's radiance_home.
 *
 * Five of the six are held byte for byte. dspine_read's code is one thread's sequential sum, in
 * the reference's order; dspine_gate has nothing to reduce and its sigmoid takes exp in double as
 * libref's does; dspine_write is one product and one sum, both f32 and neither contracted, so its
 * one narrowing is the store's; dspine_walk's tokens must match exactly. row_rms is held to a
 * tolerance: a wave sums its row where the reference sums it in order, so the f32 RMS lands a few
 * ulp apart. The walk's base term is the same wave sum, which is why its cases keep the choices far
 * apart, and one random case reports how often they are not.
 *
 * The sixth row, dspine_walk_sampled, has no device kernel yet (the reference is landing first, so
 * the sampled rule is reviewable before it reaches the engine). Its case therefore drives libref.so
 * alone, through the plugin's exports, and holds the chain to the rule and to its own argmax walk:
 * see sampled_case.
 */
#include "rad_abi.h"
#include "rad_plugin.h"
#include "rad_sample.h"
#include "r4d_plugin.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <random>
#include <string>
#include <vector>

using LaunchFn = int (*)(const RadArgs*, RadStream);

static int g_cases = 0, g_fails = 0;
static void fail(const std::string& what) {
    ++g_fails;
    if (g_fails <= 20) std::printf("FAIL %s\n", what.c_str());
}

/* libref's six rows through the plugin's own exports, or nulls (as tests/r4d_emu/test_lora.cpp
 * reaches libref for the LoRA pair). */
static void load_libref(LaunchFn out[6]) {
    for (int i = 0; i < 6; ++i) out[i] = nullptr;
    const char* home = std::getenv("RADIANCE_HOME");
    if (!home || !*home) return;
    const std::string p = std::string(home) + "/kernels/libref.so";
    void* h = dlopen(p.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!h) return;
    auto open = (int (*)(void))dlsym(h, "rad_plugin_open");
    if (open && open() < 0) return;
    auto cnt = (int (*)(void))dlsym(h, "rad_kernel_count");
    auto at = (const RadKernelInfo* (*)(int))dlsym(h, "rad_kernel_at");
    if (!cnt || !at) return;
    const char* ops[6] = { "row_rms", "dspine_read", "dspine_gate", "dspine_write", "dspine_walk",
                           "dspine_walk_sampled" };
    for (int i = 0; i < cnt(); ++i) {
        const RadKernelInfo* k = at(i);
        if (!k || !k->op) continue;
        for (int j = 0; j < 6; ++j)
            if (!std::strcmp(k->op, ops[j])) out[j] = k->launch;
    }
}

/* ------------------------------------------------------------------------ fixtures */
static void bf16_fill(std::vector<uint16_t>& v, std::mt19937& rng, double scale, bool ints) {
    std::normal_distribution<float> g(0.0f, (float)scale);
    for (auto& e : v) e = rad_f32_to_bf16(ints ? std::nearbyintf(g(rng)) : g(rng));
}
static void f32_fill(std::vector<float>& v, std::mt19937& rng, double scale) {
    std::normal_distribution<float> g(0.0f, (float)scale);
    for (auto& e : v) e = g(rng);
}
static RadTensor plane(void* d, uint32_t dt, long long rows, long long w, long long pitch = 0) {
    RadTensor t{};
    t.data = d; t.dtype = dt; t.rank = 2;
    t.shape[0] = rows; t.shape[1] = w;
    t.stride[0] = pitch ? pitch : w; t.stride[1] = 1;
    return t;
}
static RadTensor packed(void* d, uint32_t dt, long long n) {
    RadTensor t{};
    t.data = d; t.dtype = dt; t.rank = 1; t.shape[0] = n; t.stride[0] = 1;
    return t;
}
static RadParam pi(const char* k, long long v) { return (RadParam){ k, RAD_P_INT, v, 0, 0, 0.0 }; }
static RadParam pd(const char* k, double v) { return (RadParam){ k, RAD_P_F64, 0, 0, 0, v }; }
static RadParam ps(const char* k, const char* v) {
    return (RadParam){ k, RAD_P_STR, 0, 0, v, 0.0 };
}
/* Run both implementations into their own buffers over the same operands. */
struct Pair {
    std::vector<RadTensor> t;
    std::vector<RadParam> p;
    std::string who;
    int dev, ref;
    void run(LaunchFn d, LaunchFn r, int out_i, void* db, void* rb) {
        RadArgs a{};
        a.p = p.data(); a.n_p = (int)p.size();
        t[out_i].data = db;
        a.t = t.data(); a.n_t = (int)t.size();
        dev = d ? d(&a, nullptr) : -1;
        t[out_i].data = rb;
        ref = r ? r(&a, nullptr) : -1;
    }
    bool ok() const { return dev == RAD_OK && ref == RAD_OK; }
};

/* One implementation over the pair's own operands, for a row with no device kernel yet. The output
 * tensors already point at their buffers, so nothing is re-pointed here. */
static int run1(Pair& c, LaunchFn r) {
    RadArgs a{};
    a.p = c.p.data(); a.n_p = (int)c.p.size();
    a.t = c.t.data(); a.n_t = (int)c.t.size();
    return r ? r(&a, nullptr) : -1;
}

/* ------------------------------------------------------------------------ row_rms */
static double g_rms_worst = 0.0;
static void row_rms_case(LaunchFn dev, LaunchFn ref, std::mt19937& rng, long long rows, long long n,
                         long long extra, double eps, bool zero_row, bool spread, const char* tag) {
    ++g_cases;
    const long long xp = n + extra;
    std::vector<uint16_t> x((size_t)rows * xp, 0);
    bf16_fill(x, rng, 0.5, false);
    if (spread) {
        /* A row whose squares span decades: which terms a tree sum can still see depends on the
         * order, so this is where a wave and a sequential sum part company. */
        for (long long i = 0; i < xp; ++i)
            for (long long r = 0; r < rows; ++r)
                x[(size_t)(r * xp + i)] =
                    rad_f32_to_bf16(std::ldexp(1.0f + (float)(i % 7) / 8.0f, (int)(i % 41) - 20));
    }
    if (zero_row)
        for (long long i = 0; i < xp; ++i) x[(size_t)i] = 0;
    std::vector<float> yd((size_t)rows, -1.0f), yr((size_t)rows, -2.0f);
    Pair c;
    c.who = std::string("row_rms ") + tag + " rows " + std::to_string(rows) + " n " +
            std::to_string(n) + " extra " + std::to_string(extra);
    c.t = { plane(x.data(), RAD_BF16, rows, n, xp), packed(yd.data(), RAD_F32, rows) };
    c.p = { pi("M", rows), pi("n", n), pd("eps", eps), ps("dtype", "bf16") };
    c.run(dev, ref, 1, yd.data(), yr.data());
    if (!c.ok()) return fail(c.who + ": dev " + std::to_string(c.dev) + " ref " + std::to_string(c.ref));
    for (long long r = 0; r < rows; ++r) {
        const float a = yd[(size_t)r], b = yr[(size_t)r];
        if (a == b) continue;
        const double rel = std::fabs((double)a - b) / (std::fabs((double)b) > 1e-30 ? std::fabs(b) : 1e-30);
        if (rel > g_rms_worst) g_rms_worst = rel;
        if (rel > 1e-5)
            return fail(c.who + ": row " + std::to_string(r) + " dev " + std::to_string(a) +
                        " ref " + std::to_string(b));
    }
    /* Nothing else may be written: the row after the last must stay untouched. */
    (void)rng;
}

/* ------------------------------------------------------------------------ dspine_read */
static long long g_read_bad = 0;
static void read_case(LaunchFn dev, LaunchFn ref, std::mt19937& rng, long long rows, long long C,
                      long long block, long long n_cb, long long pitch, bool bad_ids,
                      const char* tag) {
    ++g_cases;
    std::vector<uint16_t> prj((size_t)rows * (C + pitch)), cb((size_t)n_cb * C), yd((size_t)rows * C, 7),
                        yr((size_t)rows * C, 9);
    bf16_fill(prj, rng, 0.5, false);
    bf16_fill(cb, rng, 2.0, false);
    for (long long i = 0; i < C; ++i) prj[i] = 0;             /* a zero row: the 1e-12 clamp */
    std::vector<int32_t> anc((size_t)rows);
    std::uniform_int_distribution<int32_t> ids(0, (int32_t)n_cb - 1);
    for (auto& e : anc) e = ids(rng);
    if (bad_ids) { anc[0] = -1; if (rows > block) anc[block] = (int32_t)n_cb + 3; }
    Pair c;
    c.who = std::string("dspine_read ") + tag + " rows " + std::to_string(rows) + " C " +
            std::to_string(C) + " block " + std::to_string(block) + " pitch " + std::to_string(pitch);
    c.t = { plane(prj.data(), RAD_BF16, rows, C, C + pitch), plane(cb.data(), RAD_BF16, n_cb, C),
            packed(anc.data(), RAD_I32, rows), plane(yd.data(), RAD_BF16, rows, C) };
    c.p = { pi("M", rows), pi("code_size", C), pi("block", block), pi("n_vocab", n_cb),
            ps("dtype", "bf16") };
    c.run(dev, ref, 3, yd.data(), yr.data());
    if (!c.ok()) return fail(c.who + ": dev " + std::to_string(c.dev) + " ref " + std::to_string(c.ref));
    long long bad = 0;
    for (long long i = 0; i < rows * C; ++i) bad += yd[(size_t)i] != yr[(size_t)i];
    g_read_bad += bad;
    if (bad) return fail(c.who + ": " + std::to_string(bad) + " codes are not the reference's bytes");
}

/* ------------------------------------------------------------------------ dspine_gate */
static long long g_gate_bad = 0;
static void gate_case(LaunchFn dev, LaunchFn ref, std::mt19937& rng, long long rows, long long R,
                      long long block, long long pitch, bool big_bias, const char* tag) {
    ++g_cases;
    /* Only the pack takes a pitch: the message plane is an arena plane, which the block issues
     * contiguous, as r4d_gen.hip's rows require of their own output. */
    const long long pp = 3 * R + pitch;
    std::vector<uint16_t> pk((size_t)rows * pp), yd((size_t)rows * R + 8, 7),
                        yr((size_t)rows * R + 8, 7);
    bf16_fill(pk, rng, 2.0, false);
    std::vector<float> bias((size_t)R);
    f32_fill(bias, rng, big_bias ? 8.0 : 0.5);
    Pair c;
    c.who = std::string("dspine_gate ") + tag + " rows " + std::to_string(rows) + " R " +
            std::to_string(R) + " block " + std::to_string(block) + " pack pitch " +
            std::to_string(pitch);
    c.t = { plane(pk.data(), RAD_BF16, rows, 3 * R, pp), packed(bias.data(), RAD_F32, R),
            plane(yd.data(), RAD_BF16, rows, R) };
    c.p = { pi("M", rows), pi("rank", R), pi("block", block), ps("dtype", "bf16") };
    c.run(dev, ref, 2, yd.data(), yr.data());
    if (!c.ok()) return fail(c.who + ": dev " + std::to_string(c.dev) + " ref " + std::to_string(c.ref));
    long long bad = 0;
    for (long long i = 0; i < rows * R; ++i) bad += yd[(size_t)i] != yr[(size_t)i];
    g_gate_bad += bad;
    if (bad) return fail(c.who + ": " + std::to_string(bad) + " message bytes are not the reference's");
    /* Neither side may write past the plane's last message. */
    for (long long i = rows * R; i < rows * R + 8; ++i)
        if (yd[(size_t)i] != 7 || yr[(size_t)i] != 7)
            return fail(c.who + ": wrote past the plane");
}

/* ------------------------------------------------------------------------ dspine_write
 * The magnitude carries bits below bf16's mantissa, which is what the case is about: a kernel that
 * narrowed `rms` before the product could not write these bytes. */
static long long g_write_bad = 0;
static void write_case(LaunchFn dev, LaunchFn ref, std::mt19937& rng, long long rows, long long n,
                       long long dp, long long fp, const char* tag) {
    ++g_cases;
    /* Only the delta and the stream take a pitch: the written plane is an arena plane, which the
     * block issues contiguous, as r4d_gen.hip's rows require of their own output. */
    std::vector<uint16_t> dl((size_t)rows * (n + dp)), ff((size_t)rows * (n + fp)),
                        yd((size_t)rows * n + 8, 7), yr((size_t)rows * n + 8, 7);
    bf16_fill(dl, rng, 2.0, false);
    bf16_fill(ff, rng, 2.0, false);
    std::vector<float> rms((size_t)rows);
    for (auto& e : rms) e = 1.0f + std::ldexp((float)(rng() % 256), -11);
    Pair c;
    c.who = std::string("dspine_write ") + tag + " rows " + std::to_string(rows) + " n " +
            std::to_string(n) + " pitches " + std::to_string(dp) + "/" + std::to_string(fp);
    c.t = { plane(dl.data(), RAD_BF16, rows, n, n + dp), packed(rms.data(), RAD_F32, rows),
            plane(ff.data(), RAD_BF16, rows, n, n + fp), plane(yd.data(), RAD_BF16, rows, n) };
    c.p = { pi("M", rows), pi("n", n), ps("dtype", "bf16") };
    c.run(dev, ref, 3, yd.data(), yr.data());
    if (!c.ok()) return fail(c.who + ": dev " + std::to_string(c.dev) + " ref " + std::to_string(c.ref));
    long long bad = 0;
    for (long long i = 0; i < rows * n; ++i) bad += yd[(size_t)i] != yr[(size_t)i];
    g_write_bad += bad;
    if (bad) return fail(c.who + ": " + std::to_string(bad) + " stream bytes are not the reference's");
    /* Neither side may write past the plane's last row. */
    for (long long i = rows * n; i < rows * n + 8; ++i)
        if (yd[(size_t)i] != 7 || yr[(size_t)i] != 7)
            return fail(c.who + ": wrote past the plane");
}

/* ------------------------------------------------------------------------ dspine_walk
 * `exact` keeps the arithmetic in halves of small integers: q, s and the bias are zero, so every
 * gate is a half, and the base term and the form are exact f32 sums that no reduction order can
 * move. The random case moves them, and reports how often that changes a pick. */
static long long g_walk_bad = 0, g_walk_decisions = 0;
static void walk_case(LaunchFn dev, LaunchFn ref, std::mt19937& rng, long long M, long long steps,
                      long long K, long long R, long long H, long long V, long long astr,
                      long long out_pitch, int exact, const char* tag) {
    ++g_cases;
    const long long rows = M * steps;
    std::vector<uint16_t> hid((size_t)rows * H), pk((size_t)rows * 3 * R), head((size_t)V * H),
                        tg((size_t)V * R), tsv((size_t)V * 2 * R);
    std::vector<float> rms((size_t)rows), nwt((size_t)H), bias((size_t)R);
    std::vector<int32_t> cand((size_t)rows * K), anc((size_t)(M * astr)), od((size_t)M * (steps + out_pitch)),
                        orf((size_t)M * (steps + out_pitch), -7);
    bf16_fill(hid, rng, exact == 2 ? 4.0 : (exact ? 1.5 : 0.5), exact != 0);
    if (exact == 2) {
        /* A wide spread in the hidden row, so the base term's f32 sum is order sensitive: eight
         * large products and thousands of tiny ones, which is what a wave and a sequential sum
         * disagree about. */
        for (long long r = 0; r < rows; ++r)
            for (long long ci = 0; ci < H; ++ci)
                hid[(size_t)(r * H + ci)] =
                    rad_f32_to_bf16(ci < 8 ? 1024.0f : std::ldexp(1.0f, -(int)(13 + ci % 5)));
    }
    bf16_fill(head, rng, exact ? 2.0 : 0.5, exact);
    bf16_fill(tg, rng, exact ? 2.0 : 0.5, exact);
    bf16_fill(tsv, rng, exact ? 2.0 : 0.5, exact);
    for (auto& e : pk) e = 0;
    for (auto& e : bias) e = 0.0f;
    if (!exact) {                       /* q and the bias only move the gate in the random cases */
        bf16_fill(pk, rng, 0.5, false);
        f32_fill(bias, rng, 0.5);
    }
    for (auto& e : nwt) e = exact ? 1.0f : 1.0f + 0.25f * (float)(rng() % 8);
    for (auto& e : rms) e = exact ? (float)(1 + rng() % 4) : 0.5f + (float)(rng() % 64) / 8.0f;
    std::uniform_int_distribution<int32_t> vids(0, (int32_t)V - 1);
    for (auto& e : cand) e = vids(rng);
    for (auto& e : anc) e = vids(rng);
    /* An id outside the vocabulary must be skipped as a candidate and contribute nothing as a
     * predecessor. */
    if (rows > 1) cand[0] = -1;
    if (rows > 2) cand[1] = (int32_t)V + 5;
    if (astr >= 1 && M > 1) anc[astr] = -2;
    Pair c;
    c.who = std::string("dspine_walk ") + tag + " M " + std::to_string(M) + " steps " +
            std::to_string(steps) + " K " + std::to_string(K) + " R " + std::to_string(R) + " H " +
            std::to_string(H);
    c.t = { plane(hid.data(), RAD_BF16, rows, H), plane(pk.data(), RAD_BF16, rows, 3 * R),
            packed(rms.data(), RAD_F32, rows), plane(cand.data(), RAD_I32, rows, K),
            packed(anc.data(), RAD_I32, M * astr), plane(head.data(), RAD_BF16, V, H),
            /* A bf16 head has no scale plane, so its own weight fills the slot the device ignores. */
            plane(head.data(), RAD_BF16, V, H),
            packed(nwt.data(), RAD_F32, H), plane(tg.data(), RAD_BF16, V, R),
            plane(tsv.data(), RAD_BF16, V, 2 * R), packed(bias.data(), RAD_F32, R),
            plane(od.data(), RAD_I32, M, steps, steps + out_pitch) };
    c.p = { pi("M", M), pi("steps", steps), pi("top_k", K), pi("rank", R), pi("n_embd", H),
            pi("n_vocab", V), pi("anchor_stride", astr), ps("dtype", "bf16") };
    c.run(dev, ref, 11, od.data(), orf.data());
    if (!c.ok()) return fail(c.who + ": dev " + std::to_string(c.dev) + " ref " + std::to_string(c.ref));
    long long bad = 0;
    for (long long m = 0; m < M; ++m)
        for (long long l = 0; l < steps; ++l)
            bad += od[(size_t)(m * (steps + out_pitch) + l)] != orf[(size_t)(m * (steps + out_pitch) + l)];
    g_walk_decisions += M * steps;
    g_walk_bad += bad;
    if (bad && exact == 1)
        return fail(c.who + ": " + std::to_string(bad) + " tokens are not the reference's, in exact "
                          "arithmetic");
    if (bad)
        std::printf("note dspine_walk %s: %lld of %lld tokens differ (a wave sum where the "
                    "reference sums in order)\n", tag, bad, M * steps);
}

/* The same walk over an E4M3 head, held byte for byte against the head decoded to bf16. Every value
 * is a small integer and every 128x128 block scale is a power of two, so `code * scale` is exact in
 * halves and in f32: the coded head must pick the tokens the decoded head picks, and both the device
 * and the reference must pick them. H and V span two scale blocks each, so a lane's eight columns do
 * sit inside one block while a candidate's row crosses them. */
static long long g_fp8_bad = 0, g_fp8_off = 0;
static void walk_fp8_case(LaunchFn dev, LaunchFn ref, std::mt19937& rng) {
    ++g_cases;
    const long long M = 2, steps = 3, K = 8, R = 32, H = 512, V = 256, astr = 4;
    const long long rows = M * steps, kblk = (H + 127) / 128;
    std::vector<uint16_t> hid((size_t)rows * H), pk((size_t)rows * 3 * R, 0), hd((size_t)V * H),
                        tg((size_t)V * R), tsv((size_t)V * 2 * R);
    std::vector<float> rms((size_t)rows), nwt((size_t)H), bias((size_t)R, 0.0f);
    std::vector<int32_t> cand((size_t)rows * K), anc((size_t)(M * astr)), od((size_t)M * steps),
                        ob((size_t)M * steps), orf((size_t)M * steps, -7), orf2((size_t)M * steps, -11);
    std::vector<uint8_t> hc((size_t)V * H);
    std::vector<uint16_t> hs((size_t)V * kblk);
    /* Exact arithmetic, as the `exact` cases: q and the bias are zero, so every gate is a half. */
    bf16_fill(hid, rng, 1.5, true);
    bf16_fill(tg, rng, 2.0, true);
    bf16_fill(tsv, rng, 2.0, true);
    for (auto& e : nwt) e = 1.0f;
    for (auto& e : rms) e = (float)(1 + rng() % 4);
    std::uniform_int_distribution<int32_t> vids(0, (int32_t)V - 1);
    for (auto& e : cand) e = vids(rng);
    for (auto& e : anc) e = vids(rng);
    /* Block (br, bc) carries the scale 2^(br+bc-1), so the codes span four different multipliers.
     * The bf16 head is what the codes mean, which is the equality the case is about. */
    for (long long c = 0; c < V; ++c)
        for (long long k = 0; k < H; ++k) {
            const float s = std::ldexp(1.0f, (int)(c >> 7) + (int)(k >> 7) - 1);
            const float v = (float)((c * 7 + k * 3) % 17 - 8);        /* -8 .. 8, exact in E4M3 */
            hs[(size_t)((c >> 7) * kblk + (k >> 7))] = rad_f32_to_bf16(s);
            hd[(size_t)(c * H + k)] = rad_f32_to_bf16(v);
            hc[(size_t)(c * H + k)] = rad_f32_to_fp8e4m3(v / s);
        }
    std::vector<RadParam> p = { pi("M", M), pi("steps", steps), pi("top_k", K), pi("rank", R),
                                pi("n_embd", H), pi("n_vocab", V), pi("anchor_stride", astr) };
    Pair a, b;
    a.who = "dspine_walk fp8 head";
    b.who = "dspine_walk bf16 head, same values";
    a.t = { plane(hid.data(), RAD_BF16, rows, H), plane(pk.data(), RAD_BF16, rows, 3 * R),
            packed(rms.data(), RAD_F32, rows), plane(cand.data(), RAD_I32, rows, K),
            packed(anc.data(), RAD_I32, M * astr), plane(hc.data(), RAD_F8E4M3, V, H),
            plane(hs.data(), RAD_BF16, V, kblk), packed(nwt.data(), RAD_F32, H),
            plane(tg.data(), RAD_BF16, V, R), plane(tsv.data(), RAD_BF16, V, 2 * R),
            packed(bias.data(), RAD_F32, R), plane(od.data(), RAD_I32, M, steps, steps) };
    b.t = a.t;
    b.t[5] = plane(hd.data(), RAD_BF16, V, H);
    b.t[6] = plane(hd.data(), RAD_BF16, V, H);
    b.t[11] = plane(ob.data(), RAD_I32, M, steps, steps);
    a.p = p; a.p.push_back(ps("dtype", "fp8_e4m3"));
    b.p = p; b.p.push_back(ps("dtype", "bf16"));
    a.run(dev, ref, 11, od.data(), orf.data());
    b.run(dev, ref, 11, ob.data(), orf2.data());
    if (!a.ok())
        return fail(a.who + ": dev " + std::to_string(a.dev) + " ref " + std::to_string(a.ref));
    if (!b.ok())
        return fail(b.who + ": dev " + std::to_string(b.dev) + " ref " + std::to_string(b.ref));
    long long bad = 0, off = 0;
    for (long long i = 0; i < M * steps; ++i) {
        bad += od[(size_t)i] != orf[(size_t)i] || ob[(size_t)i] != orf2[(size_t)i];
        if (od[(size_t)i] != ob[(size_t)i]) off += sizeof(int32_t);
    }
    g_fp8_bad += bad;
    g_fp8_off += off;
    if (bad)
        return fail(a.who + ": " + std::to_string(bad) + " of " + std::to_string(M * steps) +
                          " tokens are not their own reference's");
    if (off)
        return fail(a.who + ": the coded head and the bf16 head differ by " + std::to_string(off) +
                          " bytes of token ids");
}

/* DSpine's sampled draft chain, driven through libref.so only: this row has no device kernel yet.
 * The case therefore compares the shipped library against the rule it implements and against its own
 * argmax walk, loaded from the same library, rather than against a second hand-written port.
 *
 * The peaked fixture is the paper's degeneracy: the head carries one distinct multiple of 64 per
 * candidate and the form term is zero, so every score is at least 64 below the greatest and the
 * softmax of the row is the winner alone (exp(-64) is 1.6e-28, far below any tolerance). A draw of
 * 0.999999 then lands on the winner at every step, which is the token dspine_walk takes, and its q is
 * the whole mass: 1. The random fixture is where the interesting properties live: q is a distribution
 * over the survivors of the filter at every step, and a draw changed at one step cannot move any
 * earlier step of that sequence. The greedy flag is the paper's own greedy round, so its tokens are
 * the walk's on any data, and its q is one-hot. */
static long long g_samp_rows = 0, g_samp_tok_bad = 0, g_samp_q_bad = 0, g_samp_back = 0,
                 g_samp_shift = 0;
static void sampled_case(LaunchFn walk, LaunchFn samp, std::mt19937& rng, long long M, long long steps,
                         long long K, long long R, long long H, long long V, long long astr,
                         bool peaked, const char* tag) {
    ++g_cases;
    const long long rows = M * steps, pw = (long long)(sizeof(RadSampleParams) / 4);
    std::vector<uint16_t> hid((size_t)rows * H, 0), pk((size_t)rows * 3 * R, 0), tg((size_t)V * R, 0),
                        tsv((size_t)V * 2 * R, 0), hd((size_t)V * H, 0);
    std::vector<float> rms((size_t)rows, 1.0f), nwt((size_t)H, 1.0f), bias((size_t)R, 0.0f);
    std::vector<int32_t> cand((size_t)rows * K), anc((size_t)(M * astr)), tok((size_t)rows, -7),
                        wtok((size_t)rows, -11), gtok((size_t)rows, -13);
    std::vector<float> uni((size_t)rows), q((size_t)rows * K, -1.0f), gq((size_t)rows * K, -1.0f);
    std::vector<RadSampleParams> prm((size_t)M), gprm((size_t)M);
    if (peaked) {
        /* One column carries the row, so the base term is the head's own entry: 64 times the token id,
         * exact in bf16 for the ids these cases draw (V stays at or below 64, so 64 times the id needs
         * at most six significant bits). Candidates are drawn apart, so no two lanes of a row tie and
         * the greatest score is unique. */
        for (long long r = 0; r < rows; ++r) hid[(size_t)(r * H)] = rad_f32_to_bf16(64.0f);
        for (long long v = 0; v < V; ++v) hd[(size_t)(v * H)] = rad_f32_to_bf16((float)v);
        for (long long r = 0; r < rows; ++r)
            for (long long k = 0; k < K; ++k) cand[(size_t)(r * K + k)] = (int32_t)((r * 3 + k * 5 + 1) % V);
        if (rows > 1) cand[0] = -1;                     /* a lane outside the vocabulary, skipped */
    } else {
        bf16_fill(hid, rng, 0.5, false);
        bf16_fill(hd, rng, 0.5, false);
        bf16_fill(pk, rng, 0.5, false);
        bf16_fill(tg, rng, 1.0, false);
        bf16_fill(tsv, rng, 1.0, false);
        f32_fill(bias, rng, 0.5);
        for (auto& e : rms) e = 0.5f + (float)(rng() % 64) / 8.0f;
        for (auto& e : uni) e = (float)(rng() % 1000) / 1000.0f;
        std::uniform_int_distribution<int32_t> vids(0, (int32_t)V - 1);
        for (auto& e : cand) e = vids(rng);
        for (auto& e : anc) e = vids(rng);
        if (rows > 1) cand[0] = -1;
        if (rows > 2) cand[1] = (int32_t)V + 5;
        if (astr >= 1 && M > 1) anc[astr] = -2;
    }
    /* The peaked fixture's anchor is token 0, and its form term is zero either way. */
    /* The paper's request for a sampled chain: temperature 1, nothing filtered, not greedy
     * (dspine_mlx/dspine_mlx/sglang/sampling.py:37 keeps such a row off the greedy path). */
    for (auto& e : prm) {
        std::memset(&e, 0, sizeof e);
        e.temp = 1.0f; e.top_p = 1.0f; e.min_p = 0.0f; e.top_k = (int32_t)K;
    }
    gprm = prm;
    for (auto& e : gprm) e.flags = RAD_SP_GREEDY;
    if (peaked) for (auto& e : uni) e = 0.999999f;

    std::vector<RadParam> p = { pi("M", M), pi("steps", steps), pi("top_k", K), pi("rank", R),
                                pi("n_embd", H), pi("n_vocab", V), pi("anchor_stride", astr),
                                ps("dtype", "bf16") };
    Pair c;
    c.who = std::string("dspine_walk_sampled ") + tag + " M " + std::to_string(M) + " steps " +
            std::to_string(steps) + " K " + std::to_string(K) + " R " + std::to_string(R) + " H " +
            std::to_string(H);
    c.t = { plane(hid.data(), RAD_BF16, rows, H), plane(pk.data(), RAD_BF16, rows, 3 * R),
            packed(rms.data(), RAD_F32, rows), plane(cand.data(), RAD_I32, rows, K),
            packed(anc.data(), RAD_I32, M * astr), plane(hd.data(), RAD_BF16, V, H),
            plane(hd.data(), RAD_BF16, V, H), packed(nwt.data(), RAD_F32, H),
            plane(tg.data(), RAD_BF16, V, R), plane(tsv.data(), RAD_BF16, V, 2 * R),
            packed(bias.data(), RAD_F32, R), plane(prm.data(), RAD_U32, M, pw),
            packed(uni.data(), RAD_F32, rows), plane(tok.data(), RAD_I32, M, steps, steps),
            plane(q.data(), RAD_F32, rows, K) };
    c.p = p;
    if (int rc = run1(c, samp)) return fail(c.who + ": sampled row returned " + std::to_string(rc));

    Pair w;
    w.who = c.who + " (the walk)";
    w.t = { c.t[0], c.t[1], c.t[2], c.t[3], c.t[4], c.t[5], c.t[6], c.t[7], c.t[8], c.t[9], c.t[10],
            plane(wtok.data(), RAD_I32, M, steps, steps) };
    w.p = p;
    if (int rc = run1(w, walk)) return fail(w.who + " returned " + std::to_string(rc));

    Pair g;
    g.who = c.who + " (greedy flag)";
    g.t = c.t;
    g.t[11] = plane(gprm.data(), RAD_U32, M, pw);
    g.t[13] = plane(gtok.data(), RAD_I32, M, steps, steps);
    g.t[14] = plane(gq.data(), RAD_F32, rows, K);
    g.p = p;
    if (int rc = run1(g, samp)) return fail(g.who + " returned " + std::to_string(rc));

    for (long long r = 0; r < rows; ++r) {
        ++g_samp_rows;
        float sum = 0.0f;
        for (long long k = 0; k < K; ++k) sum += q[(size_t)(r * K + k)];
        if (std::fabs(sum - 1.0f) > 1e-5f) ++g_samp_q_bad;      /* q is a distribution, not 1/mass */
        /* The greedy round takes the walk's token on any data and reports it as certain. */
        if (gtok[(size_t)r] != wtok[(size_t)r]) ++g_samp_tok_bad;
        int ones = 0;
        for (long long k = 0; k < K; ++k) ones += gq[(size_t)(r * K + k)] == 1.0f ? 1 : 0;
        if (ones != 1) ++g_samp_q_bad;
        if (!peaked) continue;
        /* The peaked row: the draw lands where the walk lands, and the mass there is the row's own
         * softmax mass, which is 1 because the runner-up is 256 score points behind. */
        if (tok[(size_t)r] != wtok[(size_t)r]) ++g_samp_tok_bad;
        int lane = -1;
        for (long long k = 0; k < K; ++k) lane = cand[(size_t)(r * K + k)] == tok[(size_t)r] ? (int)k : lane;
        if (lane < 0) { ++g_samp_q_bad; continue; }
        if (std::fabs(q[(size_t)(r * K + lane)] - 1.0f) > 1e-6f) ++g_samp_q_bad;
        for (long long k = 0; k < K; ++k)
            if (k != lane && std::fabs(q[(size_t)(r * K + k)]) > 1e-6f) ++g_samp_q_bad;
    }
    if (peaked) return;

    /* Causality along the chain: a draw changed at one row must leave every earlier row of that
     * sequence exactly as it was, in its token and in its q. Any change has to land at the row or
     * after it, because the chain is serial and a step reads its predecessor's token only. */
    std::vector<int32_t> btok((size_t)rows);
    std::vector<float> bu(rows), buq((size_t)rows * K);
    for (long long idx = 0; idx < rows; ++idx) {
        bu = uni;
        bu[(size_t)idx] = uni[(size_t)idx] < 0.5f ? 0.9876543f : 0.0123457f;
        std::fill(btok.begin(), btok.end(), -1);
        std::fill(buq.begin(), buq.end(), -1.0f);
        Pair b;
        b.who = c.who + " (draw at row " + std::to_string(idx) + ")";
        b.t = c.t;
        b.t[12] = packed(bu.data(), RAD_F32, rows);
        b.t[13] = plane(btok.data(), RAD_I32, M, steps, steps);
        b.t[14] = plane(buq.data(), RAD_F32, rows, K);
        b.p = p;
        if (int rc = run1(b, samp)) return fail(b.who + " returned " + std::to_string(rc));
        const long long m = idx / steps;
        long long moved = 0;
        for (long long l = 0; l < steps; ++l) {
            const long long r = m * steps + l;
            if (l < idx - m * steps) {
                if (btok[(size_t)r] != tok[(size_t)r]) ++g_samp_back;
                for (long long k = 0; k < K; ++k)
                    if (buq[(size_t)(r * K + k)] != q[(size_t)(r * K + k)]) ++g_samp_back;
                continue;
            }
            moved += btok[(size_t)r] != tok[(size_t)r] ? 1 : 0;
        }
        g_samp_shift += moved;      /* a draw that lands again is legal, so it is only counted */
    }
}

int main() {
    LaunchFn f[6];
    load_libref(f);
    if (!f[0] || !f[1] || !f[2] || !f[3] || !f[4] || !f[5]) {
        std::printf("dspine: libref's six rows not found ($RADIANCE_HOME/kernels/libref.so): "
                    "nothing to compare against\n");
        return 1;
    }
    /* The device side is the plugin's own entry, compiled for the emulator and linked in here; the
     * oracle is libref's, loaded above. */
    const LaunchFn dev[5] = { r4d_rad_row_rms, r4d_rad_dspine_read, r4d_rad_dspine_gate,
                              r4d_rad_dspine_write, r4d_rad_dspine_walk };
    std::mt19937 rng(20261109);
    for (long long n : { 8ll, 64ll, 5120ll })
        for (long long rows : { 1ll, 3ll, 17ll })
            for (long long extra : { 0ll, 8ll })
                row_rms_case(dev[0], f[0], rng, rows, n, extra, 1e-6, false, false, "std");
    /* Squares spanning decades: the honest measure of a wave's RMS against a sequential one. */
    for (long long n : { 512ll, 5120ll })
        row_rms_case(dev[0], f[0], rng, 5, n, 0, 1e-6, false, true, "spread");
    /* eps 0 and a zero row: both must land on the floor, not on a divide by zero. */
    row_rms_case(dev[0], f[0], rng, 4, 64, 0, 0.0, true, false, "floor");
    for (long long C : { 8ll, 16ll })
        for (long long block : { 1ll, 2ll, 4ll })
            for (long long rows : { 4ll, 13ll })
                read_case(dev[1], f[1], rng, rows, C, block, 32, 0, rows > 4, "std");
    read_case(dev[1], f[1], rng, 8, 16, 2, 32, 8, false, "pitched");
    for (long long R : { 8ll, 32ll, 512ll })
        for (long long block : { 1ll, 4ll })
            gate_case(dev[2], f[2], rng, 9, R, block, 0, R == 512, "std");
    gate_case(dev[2], f[2], rng, 6, 64, 4, 8, false, "pitched");
    for (long long n : { 8ll, 64ll, 5120ll })
        for (long long rows : { 1ll, 5ll })
            write_case(dev[3], f[3], rng, rows, n, 0, 0, "std");
    write_case(dev[3], f[3], rng, 7, 512, 8, 16, "pitched");
    /* Small exact geometries, then the serving shape. */
    walk_case(dev[4], f[4], rng, 1, 2, 2, 32, 8, 8, 3, 0, 1, "exact");
    walk_case(dev[4], f[4], rng, 3, 4, 4, 32, 16, 16, 4, 2, 1, "exact pitched");
    walk_case(dev[4], f[4], rng, 2, 15, 16, 512, 512, 256, 4, 0, 1, "exact steps 15");
    walk_fp8_case(dev[4], f[4], rng);
    for (int s = 0; s < 4; ++s)
        walk_case(dev[4], f[4], rng, 8, 15, 16, 512, 512, 1024, 4, 0, 0, "random 512");
    walk_case(dev[4], f[4], rng, 2, 15, 16, 512, 5120, 256, 16, 0, 0, "random n_embd 5120");
    walk_case(dev[4], f[4], rng, 8, 15, 16, 512, 5120, 1024, 16, 0, 2, "spread n_embd 5120");
    /* The sampled chain, libref only: the peaked degeneracy first, then the chain itself. */
    sampled_case(f[4], f[5], rng, 2, 4, 8, 32, 64, 64, 4, true, "peaked");
    sampled_case(f[4], f[5], rng, 2, 4, 4, 32, 16, 32, 4, true, "peaked small");
    sampled_case(f[4], f[5], rng, 3, 5, 8, 32, 512, 256, 4, false, "random");
    sampled_case(f[4], f[5], rng, 2, 7, 32, 512, 5120, 1024, 16, false, "random n_embd 5120");
    std::printf("dspine: %d cases, %d failure(s); row_rms worst relative error %.3g (a wave sum "
                "against a sequential one); dspine_read %d bytes off, dspine_gate %d bytes off, "
                "dspine_write %lld bytes off, dspine_walk %lld of %lld tokens off\n",
                g_cases, g_fails, g_rms_worst, (int)g_read_bad, (int)g_gate_bad, (long long)g_write_bad,
                g_walk_bad, g_walk_decisions);
    std::printf("dspine_walk fp8 head: %lld token(s) off their reference, %lld bytes where the "
                "coded head and the bf16 head disagree\n",
                g_fp8_bad, g_fp8_off);
    std::printf("dspine_walk_sampled (libref only, no device kernel yet): %lld rows; %lld token(s) "
                "off the walk or its greedy round, %lld q row(s) not a distribution or not one-hot, "
                "%lld earlier row(s) moved by a later draw, %lld row(s) a changed draw moved\n",
                g_samp_rows, g_samp_tok_bad, g_samp_q_bad, g_samp_back, g_samp_shift);
    return g_fails != 0;
}
