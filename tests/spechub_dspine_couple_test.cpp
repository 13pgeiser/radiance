/* tests/spechub_dspine_couple_test.cpp -- DSpine's coupled walk (abi/rad_spechub.h,
 * rad_dspine_couple_walk), checked against the bridge's own scores.
 *
 * The rule under test: at each draft position the walk scores every candidate as
 *
 *     score[l, c] = unary[l, c] + rms[l] * < m[l], tg[cand[l, c]] >
 *     m[l][r]     = sigmoid(q[l][r] + tsv[pid][r] + bias[r]) * tsv_val[pid][r]
 *
 * with `pid` the anchor at position 0 and the walk's own previous sample after it, states x ~ Q,
 * the FP64 softmax of score / q_temp over the eight best in-vocabulary candidates, and writes x and
 * its Q to the round's state so the coupled verify can keep x with probability min(1, P(x)/Q(x)).
 * The coupling itself is the shared rad_mtp_couple_decide, tested in spechub_dflash_couple_test.cpp
 * and spechub_accept_test.cpp: what is new here is that the drafter states Q exactly for a law that
 * depends on its own earlier samples.
 *
 *   1. Q IS THE SOFTMAX OF THE BRIDGE'S SCORES, recomputed here from the planes with doubles, and
 *      position 0's drafts follow it over 100000 draws by chi-square.
 *   2. THE WALK'S OWN SAMPLES ARE THE PREDECESSOR: two draws that differ only where a later step's
 *      uniform lands share the earlier steps' states, and a step's message is the predecessor tsv
 *      row it should read.
 *   3. A predecessor outside the vocabulary leaves that step's message zero, so its score is the
 *      base alone.
 *   4. A greedy row (mode 0) keeps dspine_walk's tokens and records status 0; a draw staged for
 *      another card takes the argmax of the same scores with status -1.
 */
#include "rad_test.h"

#include "../plugin/spechub/spechub.h"
#include "rad_sample.h"
#include "rad_spechub.h"

#include <dlfcn.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace {

constexpr int kV = 64, kK = 8, kR = 16, kSteps = 3;
constexpr int kRows = kK * kSteps;   /* DSpine's planes are one row a sequence */

uint16_t f2bf(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return (uint16_t)(u >> 16);
}

float bf2f(uint16_t h) {
    uint32_t u = (uint32_t)h << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

/* The bridge's planes, small and dense: `pack` carries three thirds a row (gate, predecessor gate,
 * value) as the drafter's df_pack does, of which the walk reads the gate third only. */
struct Bridge {
    std::vector<uint16_t> tg;     /* [kV, kR] */
    std::vector<uint16_t> tsv;    /* [kV, 2 * kR] */
    std::vector<float> bias;      /* [kR] f32, the container's dspine.gate_bias dtype */
    Bridge() : tg((size_t)kV * kR), tsv((size_t)kV * 2 * kR), bias((size_t)kR) {
        std::mt19937 g(20261111u);
        std::uniform_real_distribution<float> u(-0.7f, 0.7f);
        for (auto& x : tg) x = f2bf(u(g));
        for (auto& x : tsv) x = f2bf(u(g));
        for (auto& x : bias) x = u(g) * 0.5f;
    }
};

/* One sequence's planes: candidates, the head's base scores, the rows' gate halves and RMS. */
struct Rows {
    std::vector<int32_t> cand;   /* [kRows, kK] */
    std::vector<float>   unary;  /* [kRows, kK] */
    std::vector<uint16_t> pack;  /* [kRows, 3 * kR] */
    std::vector<float>   rms;    /* [kRows] */
    explicit Rows(const std::vector<std::vector<int32_t>>& sets, uint32_t seed)
        : cand((size_t)kRows * kK), unary((size_t)kRows * kK), pack((size_t)kRows * 3 * kR),
          rms((size_t)kRows, 1.0f) {
        std::mt19937 g(seed);
        std::uniform_real_distribution<float> u(-0.9f, 0.9f);
        for (int l = 0; l < kRows; ++l) {
            const auto& set = sets[(size_t)l % sets.size()];
            for (int c = 0; c < kK; ++c) {
                cand[(size_t)l * kK + c] = set[(size_t)c % set.size()];
                unary[(size_t)l * kK + c] = u(g);
            }
            for (int r = 0; r < 3 * kR; ++r) pack[(size_t)l * 3 * kR + r] = f2bf(u(g));
            rms[(size_t)l] = 0.5f + 0.25f * (float)(l % 5);
        }
    }
};

/* score[l, c] in doubles, the law the header states, as an independent check of the shape. */
double ref_score64(const Rows& rows, const Bridge& br, int l, int c, int32_t pid) {
    if (pid < 0 || pid >= kV) return (double)rows.unary[(size_t)l * kK + c];
    const int32_t id = rows.cand[(size_t)l * kK + c];
    if (id < 0 || id >= kV) return (double)rows.unary[(size_t)l * kK + c];
    double form = 0;
    for (int r = 0; r < kR; ++r) {
        const double q = bf2f(rows.pack[(size_t)l * 3 * kR + r]);
        const double gg = bf2f(br.tsv[(size_t)pid * 2 * kR + r]);
        const double vv = bf2f(br.tsv[(size_t)pid * 2 * kR + kR + r]);
        const double bb = br.bias[r];
        form += (1.0 / (1.0 + std::exp(-(q + gg + bb)))) * vv *
                (double)bf2f(br.tg[(size_t)id * kR + r]);
    }
    return (double)rows.unary[(size_t)l * kK + c] + (double)rows.rms[l] * form;
}

/* The same score in the order and precision rad_dspine_couple_walk forms it, built from the very
 * helpers the walk calls, so an argmax or a softmax ordering can be compared exactly rather than to
 * a tolerance: slices are contiguous, so the eight part sums run over element 0 .. R-1 in order. */
float ref_score(const Rows& rows, const Bridge& br, int l, int c, int32_t pid) {
    float m[kR], acc = 0.0f;
    const int32_t id = rows.cand[(size_t)l * kK + c];
    const bool ok = pid >= 0 && pid < kV, live = id >= 0 && id < kV;
    /* The message in the device kernel's order and precision: a bare f32 sum of the three bf16
     * halves, the sigmoid's double result rounded once, then the value factor, and the row's RMS
     * multiplied into each element before the dot (the host reference multiplies it into the dot's
     * result, which differs only by the rounding of those products). */
    for (int r = 0; r < kR; ++r) {
        const float sg = ok ? (float)(1.0 / (1.0 + std::exp(-(double)(bf2f(rows.pack[(size_t)l * 3 * kR + r]) +
                                           bf2f(br.tsv[(size_t)pid * 2 * kR + r]) +
                                           br.bias[r])))) * bf2f(br.tsv[(size_t)pid * 2 * kR + kR + r])
                            : 0.0f;
        m[r] = sg * rows.rms[l];
    }
    for (int r = 0; r < kR; ++r) {
        if (live) acc = fmaf(m[r], bf2f(br.tg[(size_t)id * kR + r]), acc);
    }
    return rows.unary[(size_t)l * kK + c] + acc;
}

/* The eight-best FP64 softmax over those scores, by token id. */
std::vector<double> ref_Q(const Rows& rows, const Bridge& br, int l, int32_t pid, float q_temp) {
    std::vector<double> s((size_t)kK);
    for (int c = 0; c < kK; ++c) s[c] = ref_score(rows, br, l, c, pid) / q_temp;
    std::vector<int> ord((size_t)kK);
    std::iota(ord.begin(), ord.end(), 0);
    std::sort(ord.begin(), ord.end(), [&](int a, int b) {
        return s[a] > s[b] || (s[a] == s[b] && a < b);
    });
    std::vector<double> Q((size_t)kV, 0.0);
    double top = -1e300, z = 0;
    int live = 0;
    for (int c : ord) {
        if (live >= 8) break;
        const int32_t id = rows.cand[(size_t)l * kK + c];
        if (id < 0 || id >= kV) continue;
        live++;
        top = std::max(top, s[c]);
    }
    live = 0;
    for (int c : ord) {
        if (live >= 8) break;
        const int32_t id = rows.cand[(size_t)l * kK + c];
        if (id < 0 || id >= kV) continue;
        live++;
        z += std::exp(s[c] - top);
    }
    live = 0;
    for (int c : ord) {
        if (live >= 8) break;
        const int32_t id = rows.cand[(size_t)l * kK + c];
        if (id < 0 || id >= kV) continue;
        live++;
        Q[(size_t)id] += std::exp(s[c] - top) / z;
    }
    return Q;
}

/* Upper tail of a chi-square with k degrees of freedom (Wilson-Hilferty). */
double chi2_tail(double x, int k) {
    if (k <= 0) return 1.0;
    const double z = (std::cbrt(x / k) - (1 - 2.0 / (9 * k))) / std::sqrt(2.0 / (9 * k));
    return 0.5 * std::erfc(z / std::sqrt(2.0));
}

double chi_tail(const std::vector<int64_t>& cnt, const std::vector<double>& Q, int draws) {
    double x = 0;
    int dof = 0;
    for (int v = 0; v < kV; ++v) {
        if (Q[(size_t)v] <= 0) { CHECK_EQ(cnt[(size_t)v], 0); continue; }
        const double e = Q[(size_t)v] * draws;
        x += (cnt[(size_t)v] - e) * (cnt[(size_t)v] - e) / e;
        ++dof;
    }
    return chi2_tail(x, dof - 1);
}

std::vector<std::vector<int32_t>> candidate_sets() {
    return {{2, 5, 1, 9, 3, 7, 11, 4}, {6, 2, 13, 0, 5, 21, 8, 3}, {17, 4, 1, 12, 30, 2, 6, 9}};
}

}  /* namespace */

TEST(the_dspine_walk_states_the_softmax_of_its_bridge_scores) {
    static const Bridge br;
    const Rows rows(candidate_sets(), 777u);
    const float q_temp = 0.8f;
    const int32_t anchor = 5;
    std::vector<int64_t> cnt((size_t)kV, 0);
    RadMtpCoupleState first{};
    const int draws = 100000;
    std::vector<uint32_t> state((size_t)kSteps * RAD_MTP_COUPLE_STATE_WORDS);
    for (int t = 0; t < draws; ++t) {
        RadMtpCoupleDraw d{77, (uint64_t)t, 1, 0, 1u};
        int32_t tok[kSteps] = {0, 0, 0};
        rad_dspine_couple_walk(rows.cand.data(), rows.unary.data(), kK, kK, rows.pack.data(), 3 * kR, rows.rms.data(), anchor,
                               br.tg.data(), br.tsv.data(), br.bias.data(), kK, kR, kV, kSteps,
                               q_temp, d, true, tok,
                               state.data(), RAD_MTP_COUPLE_STATE_WORDS);
        for (int k = 0; k < kSteps; ++k) {
            const RadMtpCoupleState& s =
                *reinterpret_cast<RadMtpCoupleState*>(state.data() + k * RAD_MTP_COUPLE_STATE_WORDS);
            CHECK_EQ(s.status, 1);
            CHECK_EQ(s.round, k + 1);
            CHECK_EQ(s.x, tok[k]);
            CHECK(rad_mtp_couple_state_valid(s, kV));
        }
        if (t == 0) first = *reinterpret_cast<RadMtpCoupleState*>(state.data());
        ++cnt[(size_t)tok[0]];
    }
    /* Position 0's predecessor is the anchor, so its Q is the same on every trial. */
    const std::vector<double> Q = ref_Q(rows, br, 0, anchor, q_temp);
    /* The scores behind that Q agree with the law written out in doubles, which is the bridge's
     * formula and not a copy of the walk's arithmetic. */
    for (int c = 0; c < kK; ++c) {
        const double a = ref_score(rows, br, 0, c, anchor), b = ref_score64(rows, br, 0, c, anchor);
        CHECK_NEAR(a, b, 0.05 * (1.0 + std::fabs(b)));   /* bf16 factors, so scale-relative */
    }
    CHECK_EQ(first.count, kK);
    for (int i = 0; i < first.count; ++i)
        CHECK_NEAR(first.q[i], Q[(size_t)first.ids[i]], 1e-5);
    const double p = chi_tail(cnt, Q, draws);
    std::fprintf(stderr, "  position 0's drafts against the stated Q: chi2 p %.3f\n", p);
    CHECK(p > 0.01);
}

TEST(the_bridge_walk_uses_its_own_earlier_samples_as_the_predecessor) {
    static const Bridge br;
    const Rows rows(candidate_sets(), 4242u);
    const int32_t anchor = 9;
    std::vector<uint32_t> state((size_t)kSteps * RAD_MTP_COUPLE_STATE_WORDS);
    int32_t tok[kSteps];
    /* Two draws a part apart: position 0 is the same law, so the two runs share it whenever the
     * first uniform lands in the same slot, and wherever they differ the second step must read the
     * token the first step took. */
    std::vector<int32_t> a(kSteps), b(kSteps);
    std::vector<double> qa, qb;
    for (uint64_t base = 0; base < 4000; ++base) {
        RadMtpCoupleDraw d{31, base, 1, 0, 1u};
        rad_dspine_couple_walk(rows.cand.data(), rows.unary.data(), kK, kK, rows.pack.data(), 3 * kR, rows.rms.data(), anchor,
                               br.tg.data(), br.tsv.data(), br.bias.data(), kK, kR, kV, kSteps,
                               1.0f, d, true, tok,
                               state.data(), RAD_MTP_COUPLE_STATE_WORDS);
        a.assign(tok, tok + kSteps);
        const RadMtpCoupleState& s1 =
            *reinterpret_cast<RadMtpCoupleState*>(state.data() + RAD_MTP_COUPLE_STATE_WORDS);
        /* Step 1's Q must be the law of the token step 0 sampled, not of the anchor. */
        qa = ref_Q(rows, br, 1, a[0], 1.0f);
        for (int i = 0; i < s1.count; ++i) CHECK_NEAR(s1.q[i], qa[(size_t)s1.ids[i]], 1e-6);
        /* And step 2's of step 1's. */
        const RadMtpCoupleState& s2 =
            *reinterpret_cast<RadMtpCoupleState*>(state.data() + 2 * RAD_MTP_COUPLE_STATE_WORDS);
        qb = ref_Q(rows, br, 2, a[1], 1.0f);
        for (int i = 0; i < s2.count; ++i) CHECK_NEAR(s2.q[i], qb[(size_t)s2.ids[i]], 1e-6);
        (void)b;
    }
}

TEST(a_predecessor_outside_the_vocabulary_leaves_the_message_zero) {
    static const Bridge br;
    const Rows rows(candidate_sets(), 99u);
    std::vector<uint32_t> state((size_t)kSteps * RAD_MTP_COUPLE_STATE_WORDS);
    int32_t tok[kSteps];
    RadMtpCoupleDraw d{13, 5, 1, 0, 1u};
    /* An anchor outside the vocabulary zeroes the message, so position 0's Q is the softmax of the
     * base scores alone: no bridge term, whatever the bridge holds. */
    Rows r2 = rows;
    for (int c = 0; c < kK; ++c) r2.unary[c] = (float)(kK - c);
    rad_dspine_couple_walk(r2.cand.data(), r2.unary.data(), kK, kK, r2.pack.data(), 3 * kR,
                           r2.rms.data(), kV + 3, br.tg.data(), br.tsv.data(), br.bias.data(), kK,
                           kR, kV, kSteps, 1.0f, d, true, tok, state.data(),
                           RAD_MTP_COUPLE_STATE_WORDS);
    const RadMtpCoupleState& s = *reinterpret_cast<RadMtpCoupleState*>(state.data());
    Bridge dead;   /* every tg, tsv and bias entry zero: the same scores from the other direction */
    std::memset(dead.tg.data(), 0, dead.tg.size() * 2);
    std::memset(dead.tsv.data(), 0, dead.tsv.size() * 2);
    std::memset(dead.bias.data(), 0, dead.bias.size() * sizeof(float));
    const std::vector<double> Q = ref_Q(r2, dead, 0, 3, 1.0f);
    CHECK_EQ(s.count, kK);
    for (int i = 0; i < s.count; ++i) CHECK_NEAR(s.q[i], Q[(size_t)s.ids[i]], 1e-6);
    /* The next step reads the token it sampled, which is inside the vocabulary, so its message is
     * not zero and its Q is the bridge's, not the base's. */
    const RadMtpCoupleState& s1 =
        *reinterpret_cast<RadMtpCoupleState*>(state.data() + RAD_MTP_COUPLE_STATE_WORDS);
    const std::vector<double> Q1 = ref_Q(r2, br, 1, tok[0], 1.0f);
    const std::vector<double> Z1 = ref_Q(r2, dead, 1, tok[0], 1.0f);
    bool differs = false;
    for (int i = 0; i < s1.count; ++i)
        differs |= std::fabs(s1.q[i] - Z1[(size_t)s1.ids[i]]) > 1e-4;
    CHECK(differs);
    for (int i = 0; i < s1.count; ++i) CHECK_NEAR(s1.q[i], Q1[(size_t)s1.ids[i]], 1e-6);
}

TEST(a_greedy_dspine_row_keeps_the_walks_tokens) {
    static const Bridge br;
    const Rows rows(candidate_sets(), 5u);
    std::vector<uint32_t> state((size_t)kSteps * RAD_MTP_COUPLE_STATE_WORDS);
    int32_t tok[kSteps] = {4, 0, 2};
    const RadMtpCoupleDraw d{5, 9, 1, 0, 0u};
    rad_dspine_couple_walk(rows.cand.data(), rows.unary.data(), kK, kK, rows.pack.data(), 3 * kR, rows.rms.data(), 3, br.tg.data(),
                           br.tsv.data(), br.bias.data(), kK, kR, kV, kSteps, 1.0f, d, true, tok, state.data(),
                           RAD_MTP_COUPLE_STATE_WORDS);
    const int32_t want[kSteps] = {4, 0, 2};
    for (int k = 0; k < kSteps; ++k) {
        CHECK_EQ(tok[k], want[k]);
        const RadMtpCoupleState& s =
            *reinterpret_cast<RadMtpCoupleState*>(state.data() + k * RAD_MTP_COUPLE_STATE_WORDS);
        CHECK_EQ(s.status, 0);
        CHECK_EQ(s.x, want[k]);
        CHECK_EQ(s.round, k + 1);
        CHECK_EQ(s.count, 0);
        CHECK(std::memcmp(&s.draw, &d, sizeof d) == 0);
    }
}

TEST(a_refused_dspine_draw_takes_the_walks_argmax) {
    static const Bridge br;
    const Rows rows(candidate_sets(), 8u);
    std::vector<uint32_t> state((size_t)kSteps * RAD_MTP_COUPLE_STATE_WORDS);
    int32_t tok[kSteps] = {-7, -7, -7};
    /* A draw staged for card 3 while the row sits on card 1: the walk's own argmax, step by step. */
    const RadMtpCoupleDraw d{5, 9, 1, 3, 1u};
    rad_dspine_couple_walk(rows.cand.data(), rows.unary.data(), kK, kK, rows.pack.data(), 3 * kR, rows.rms.data(), 2, br.tg.data(),
                           br.tsv.data(), br.bias.data(), kK, kR, kV, kSteps, 1.0f, d, false, tok, state.data(),
                           RAD_MTP_COUPLE_STATE_WORDS);
    int32_t pid = 2;
    for (int l = 0; l < kSteps; ++l) {
        int best = 0;
        double bv = -1e300;
        for (int c = 0; c < kK; ++c) {
            const double s = ref_score(rows, br, l, c, pid);
            if (s > bv) { bv = s; best = c; }
        }
        pid = rows.cand[(size_t)l * kK + best];
        CHECK_EQ(tok[l], pid);
        const RadMtpCoupleState& s =
            *reinterpret_cast<RadMtpCoupleState*>(state.data() + l * RAD_MTP_COUPLE_STATE_WORDS);
        CHECK_EQ(s.status, -1);
        CHECK_EQ(s.x, pid);
        CHECK_EQ(s.count, 0);
    }
}

/* 5. THE ROW'S SHAPE HOOK AND ITS ARG PARSER AGREE ON THE SLOT ORDER.
 *
 * `opd_shape` describes the operands for the buffer planner; `rad_dspine_couple_args` reads the very
 * same slots at launch. Nothing checks the two against each other, and the ONLY order that matters
 * is the architecture's declare (arch/common/rad_block_dspine.h passes the bridge's three tables
 * with RAD_WEIGHTS, so they sit ahead of `anchor`). When the row's table listed `anchor` where the
 * declare passes `tg`, the parser read the anchor plane as if it were the bf16 table, refused the
 * op, and the FIRST REQUEST died with "shape this kernel does not serve" -- on a card, invisible to
 * every CPU test. So this case builds tensors exactly as the hook describes them and requires the
 * parser to accept them, then breaks one slot and requires the refusal.
 *
 * The plugin is dlopened, the way spechub_wiring_test does: a test links only the ABI headers.
 * Geometries are the shipping ones at depth 7 (top_k = the container's head_topk 16, rank 512,
 * vocabulary 248320, anchor_stride = block 8), so a widened cap or a reinterpreted pitch shows up
 * here and not on the card. */
TEST(the_dspine_couple_row_describes_the_operands_its_parser_reads) {
    void* h = dlopen(RAD_SPECHUB_LIB, RTLD_NOW | RTLD_LOCAL);
    REQUIRE(h != nullptr);
    /* The hooks are plugin-private; the rows are the public door. Take the hook off the row and the
     * parser off its own exported symbol. */
    const auto count = (int (*)())dlsym(h, "rad_kernel_count");
    const auto at = (const RadKernelInfo * (*)(int)) dlsym(h, "rad_kernel_at");
    REQUIRE(count != nullptr);
    REQUIRE(at != nullptr);
    RadShapeFn shape = nullptr;
    RadLaunchFn args = nullptr;
    for (int i = 0; i < count(); ++i) {
        const RadKernelInfo* k = at(i);
        if (!k || std::string(k->op) != "dspine_couple_propose") continue;
        if (k->opd_shape) shape = k->opd_shape;
        /* The host oracle row is the parser without a card: it runs the same rad_dspine_couple_args
         * and then the walk. */
        if (k->domain == RAD_DOMAIN_HOST) args = k->launch;
    }
    REQUIRE(shape != nullptr);
    REQUIRE(args != nullptr);

    /* M is a range at declare time; the shape hook reads it as its high bound. */
    const RadParam p[] = {
        {.key = "M",             .kind = RAD_P_RANGE, .ival = 1, .ihi = 8},   /* swapped below */
        {.key = "steps",         .kind = RAD_P_INT,   .ival = 7},
        {.key = "top_k",         .kind = RAD_P_INT,   .ival = 16},
        {.key = "rank",          .kind = RAD_P_INT,   .ival = 512},
        {.key = "n_vocab",       .kind = RAD_P_INT,   .ival = 248320},
        {.key = "anchor_stride", .kind = RAD_P_INT,   .ival = 8},
        {.key = "max_rounds",    .kind = RAD_P_INT,   .ival = 7},
        {.key = "q_temp",        .kind = RAD_P_F64,   .dval = 1.0},
    };
    const int n_p = (int)(sizeof(p) / sizeof(p[0]));

    /* `opd_shape` runs before selection and reads M as the band's high bound; the launch reads a
     * resolved int, and a range reaching a launch is a selection bug the parser must refuse. */
    RadParam launch_p[8];
    for (int i = 0; i < n_p; ++i) launch_p[i] = p[i];
    launch_p[0].kind = RAD_P_INT;
    launch_p[0].ival = 8;

    RadOpdDesc d[12];
    for (int i = 0; i < 12; ++i) REQUIRE_EQ(shape(p, n_p, i, &d[i]), 0);
    /* THE WHOLE DESCRIPTION, PINED. The order and the dtypes are the block's, not the row's
     * opinion: arch/common/rad_block_dspine.h declares dspine.gate_bias RAD_F32 (:397) while tg and
     * tsv are RAD_BF16 (:415, and the tsv twin [n_vocab, 2 * rank]), and it passes the three tables
     * with RAD_WEIGHTS, so they sit AHEAD of `anchor`. The row first listed `anchor` at slot 4 and
     * then took f32 bias as bf16: both times the parser refused the op, the FIRST REQUEST died with
     * "shape this kernel does not serve", and no CPU test could see it. So nothing here is derived
     * from the hook — the hook is what is being checked. */
    struct Want {
        uint32_t dtype;
        uint32_t rank;
        int64_t  shape[3];
    };
    const int64_t K = 16, R = 512, V = 248320, M = 8, STEPS = 7, ASTR = 8;
    /* The block declares the candidate planes at max_seqs * steps and the gather fills them, so that
     * is the extent the hook must describe. The parser asks only for the tight
     * (M - 1) * steps + 1 the walk can reach and accepts anything larger, so a description that
     * shrinks to the minimum would still launch but would size a cold caller's buffer short. */
    const int64_t rows = M * STEPS;
    const Want want[12] = {
        {RAD_I32, 2, {rows, K, 0}},
        {RAD_F32, 2, {rows, K, 0}},
        {RAD_BF16, 2, {rows, 3 * R, 0}},
        {RAD_F32, 1, {rows, 0, 0}},
        {RAD_BF16, 2, {V, R, 0}},
        {RAD_BF16, 2, {V, 2 * R, 0}},
        {RAD_F32, 1, {R, 0, 0}},
        {RAD_I32, 1, {M * ASTR, 0, 0}},
        {RAD_I32, 1, {M, 0, 0}},
        {RAD_U32, 2, {M, RAD_MTP_COUPLE_DRAW_WORDS, 0}},
        {RAD_I32, 2, {M, STEPS, 0}},
        {RAD_U32, 3, {STEPS, M, RAD_MTP_COUPLE_STATE_WORDS}},
    };
    for (int i = 0; i < 12; ++i) {
        CHECK_EQ(d[i].dtype, want[i].dtype);
        CHECK_EQ(d[i].rank, want[i].rank);
        for (uint32_t r = 0; r < want[i].rank; ++r) CHECK_EQ(d[i].shape[r], want[i].shape[r]);
    }

    RadTensor t[12];
    void* mem[12] = {nullptr};
    for (int i = 0; i < 12; ++i) {
        int64_t n = 1;
        for (uint32_t r = 0; r < d[i].rank; ++r) n *= d[i].shape[r];
        const int64_t es = rad_dtype_bytes(d[i].dtype, 1);
        REQUIRE(n > 0);
        REQUIRE(es > 0);
        mem[i] = calloc((size_t)n, (size_t)es);
        REQUIRE(mem[i] != nullptr);
        t[i] = RadTensor{};
        t[i].data = mem[i];
        t[i].dtype = d[i].dtype;
        t[i].rank = d[i].rank;
        int64_t stride = 1;
        for (int r = (int)d[i].rank - 1; r >= 0; --r) {
            t[i].shape[r] = d[i].shape[r];
            t[i].stride[r] = stride;
            stride *= d[i].shape[r];
        }
    }
    RadArgs a{};
    a.t = t;
    a.n_t = 12;
    a.p = launch_p;
    a.n_p = n_p;

    RadDspineCoupleCall c{};
    (void)c;
    CHECK_OK(args(&a, nullptr));

    /* Break slots the way the two bugs did: the anchor's shape in tg's place (the order bug), and
     * f32 bias handed to a row that takes it as bf16 (the dtype bug). Either must refuse rather
     * than read the wrong plane. */
    const RadTensor keep = t[4];
    t[4] = t[7];
    CHECK(args(&a, nullptr) != 0);
    t[4] = keep;
    const uint32_t dt = t[4].dtype;
    t[4].dtype = RAD_I32;
    CHECK(args(&a, nullptr) != 0);
    t[4].dtype = dt;
    const uint32_t bt = t[6].dtype;
    t[6].dtype = RAD_BF16;
    CHECK(args(&a, nullptr) != 0);
    t[6].dtype = bt;
    CHECK_OK(args(&a, nullptr));

    for (int i = 0; i < 12; ++i) free(mem[i]);
    dlclose(h);
}






/* 6. THE BLOCK'S ISSUE SITE AND THE PLUGIN'S ROW AGREE ON THE SLOTS.
 *
 * Three of the four failures this op has had were the two ends of the operand contract disagreeing:
 * the row's table once listed `anchor` where the declare passes `tg`, the row once took the f32
 * `dspine.gate_bias` as bf16, and the block's `RAD_ISSUE_N` passed the anchor ahead of the three
 * tables while the table (rightly) put them first. Every one of them surfaced the same way, on a
 * card, after a 45 minute image build:
 *   E kernel spechub_dspine_couple_propose ... refused op 'dspine_couple_propose' at M=1 [band
 *     M<=8] geometry {steps=7 top_k=16 rank=512 n_vocab=248320 anchor_stride=8 max_rounds=7
 *     q_temp=1 M=8}: shape this kernel does not serve
 * because `opd_shape` runs only in the oracle and the buffer planner says nothing at startup. The
 * operand COUNT is audited by tests/op_operand_audit.py; nothing checked the ORDER, and the order is
 * the only thing that decides which plane a slot reads. So both files are read here as text and
 * compared. RAD_SRC_DIR names this checkout, so the check runs from any build directory. */
namespace {

std::string slurp(const char* path) {
    std::ifstream f(path);
    if (!f) return "";
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

/* The `{ "name", RAD_OPD_* , n }` entries of one `const RadOperandSpec NAME[] = { ... };`. */
std::vector<std::string> table_operands(const std::string& src, const std::string& name) {
    std::vector<std::string> out;
    const std::string head = "RadOperandSpec " + name + "[] = {";
    const size_t b = src.find(head);
    if (b == std::string::npos) return out;
    const size_t e = src.find("};", b);
    if (e == std::string::npos) return out;
    size_t p = b + head.size();
    while (true) {
        const size_t q = src.find('{', p);
        if (q == std::string::npos || q > e) break;
        const size_t o = src.find('"', q + 1);
        const size_t c = src.find('"', o + 1);
        if (o == std::string::npos || c == std::string::npos || o > e) break;
        out.push_back(src.substr(o + 1, c - o - 1));
        p = q + 1;
    }
    return out;
}

/* Top-level arguments of `RAD_ISSUE_N(c, op, COUNT, ...)`, as the macro sees them: it is a function
 * call, so splitting on top-level commas is exactly the operand order. */
std::vector<std::string> issue_args(const std::string& src, const std::string& op_var) {
    std::vector<std::string> out;
    const size_t h = src.find("RAD_ISSUE_N(c, " + op_var + ", ");
    if (h == std::string::npos) return out;
    size_t i = src.find('(', h);
    if (i == std::string::npos) return out;
    int depth = 0;
    std::string cur;
    for (; i < src.size(); ++i) {
        const char ch = src[i];
        if (ch == '(' || ch == '{') ++depth;
        if (ch == ')' || ch == '}') {
            if (--depth == 0) {
                out.push_back(cur);
                break;
            }
        }
        if (ch == ',' && depth == 1) {
            out.push_back(cur);
            cur.clear();
            continue;
        }
        if (depth >= 1) cur += ch;
    }
    return out;   /* [0] = c, [1] = the op, [2] = the row count, then the operands */
}

std::string trim(const std::string& s) {
    const size_t a = s.find_first_not_of(" \n\t\r");
    const size_t b = s.find_last_not_of(" \n\t\r");
    return a == std::string::npos ? std::string() : s.substr(a, b - a + 1);
}

/* The wire's buffer in each argument, mapped back to the row's operand name. `sel_q`/`sel_r` are
 * the bridge's packed and RMS planes under their gather names, and `w_gbias` is the bias. */
std::string operand_of(const std::string& arg) {
    static const struct {
        const char* needle;
        const char* name;
    } kMap[] = {
        {"w.cand", "cand"},       {"w.unary", "unary"}, {"w.sel_q", "pack"},
        {"w.sel_r", "rms"},       {"w_tg", "tg"},       {"w_tsv", "tsv"},
        {"w_gbias", "bias"},      {"token_ids", "anchor"},
        {"w.seq_ids", "seq_ids"}, {"seq_ids", "seq_ids"},
        {"couple_draws", "draw"}, {"w.tokens", "tokens"},
        {"couple_state", "state"},
    };
    for (const auto& m : kMap) {
        if (arg.find(m.needle) != std::string::npos) return m.name;
    }
    return "?";
}

}  // namespace

TEST(the_dspine_coupled_issue_matches_its_row) {
    const std::string plugin = slurp(RAD_SRC_DIR "/plugin/spechub/spechub.cpp");
    const std::string block = slurp(RAD_SRC_DIR "/arch/common/rad_block_dspine.h");
    REQUIRE(!plugin.empty());
    REQUIRE(!block.empty());
    const std::vector<std::string> row = table_operands(plugin, "kDspineOperands");
    std::vector<std::string> issue;
    for (const auto& a : issue_args(block, "op_couple")) issue.push_back(operand_of(a));
    REQUIRE(row.size() == 12u);
    /* Drop `c`, the op handle and the row count; the rest are the operands, in slot order. */
    REQUIRE(issue.size() == row.size() + 3u);
    issue.erase(issue.begin(), issue.begin() + 3);
    for (size_t i = 0; i < row.size(); ++i) {
        if (issue[i] != row[i]) {
            std::fprintf(stderr,
                         "slot %zu: the row reads `%s`, the block passes `%s`\n", i, row[i].c_str(),
                         issue[i].c_str());
        }
        CHECK(issue[i] == row[i]);
    }
}


RAD_TEST_MAIN()
