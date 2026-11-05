/* kv_autoquant_test.cpp -- AutoQuant's per-layer KV assignment (core/kv_autoquant.h) and its
 * calibration driver, rad-autoquant (tools/rad_autoquant.cpp).
 *
 * The solver is held to exhaustive search over synthetic sensitivities: within the budget, of
 * least summed KL, and the same answer every time. The driver is run as a deployment runs it, but
 * against a stand-in for the engine: a shell script that answers each KL-mode run with a mean KL
 * summed from a per-(layer, layout) table, the model of additive costs the solver assumes. The
 * real engine cannot take the stand-in's place on the host: no plugin the host backend serves
 * declares its cache per layer, and libref has no rows for the packed layouts. So the driver's
 * measuring, solving and recipe are checked here, and what the engine measures is the KL mode's
 * own tests' (kld_test, engine_e2e_test).
 */
#include "rad_test.h"
#include "tiny_model.h"

#include "kv_autoquant.h"
#include "rad_core.h"

#include <sys/stat.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <vector>

using namespace rad;

namespace {

/* A K-to-V map file (kv_vpred_parse) for layers 3 and 7 at head_dim 2, one KV head: what a
 * `vpred FILE` line and rad-autoquant's --vpred read. */
const std::string kVpredFile = "kv_vpred 1 head_dim 2 kv_heads 1 rows 9\n"
                               "layer 3 head 0 bias 1 2\nlayer 3 head 0 row 0 1 2\n"
                               "layer 3 head 0 row 1 3 4\nlayer 7 head 0 bias 0 0\n"
                               "layer 7 head 0 row 0 0.5 0\nlayer 7 head 0 row 1 0 0.5\n";

/* The recipe layouts at their prices (bits a group of 32 K and 32 V elements). */
KvCandidate fp8(double kl = 0)   { return { RAD_KVQ_NONE, 512, kl }; }
KvCandidate v4(double kl)        { return { RAD_KVQ_V4,   400, kl }; }
KvCandidate k6v4(double kl)      { return { RAD_KVQ_K6V4, 352, kl }; }
KvCandidate k4h(double kl)       { return { RAD_KVQ_K4H,  288, kl }; }
KvCandidate k4hv2h(double kl)    { return { RAD_KVQ_K4HV2H, 224, kl }; }

/* Every assignment, for the least summed KL within `budget`; -1 when none fits. */
double brute_force(const std::vector<std::vector<KvCandidate>>& layers, int64_t budget) {
    double best = -1;
    std::vector<size_t> at(layers.size(), 0);
    for (;;) {
        int64_t bits = 0;
        double kl = 0;
        for (size_t l = 0; l < layers.size(); ++l) {
            bits += layers[l][at[l]].bits;
            kl += layers[l][at[l]].kl;
        }
        if (bits <= budget && (best < 0 || kl < best)) best = kl;
        size_t l = 0;
        while (l < layers.size() && ++at[l] == layers[l].size()) at[l++] = 0;
        if (l == layers.size()) return best;
    }
}

/* Every assignment, for the fewest bits whose summed KL is within `max_kl`, and the least KL of
 * those; bits -1 when none is. */
std::pair<int64_t, double> brute_force_kl(const std::vector<std::vector<KvCandidate>>& layers,
                                          double max_kl) {
    int64_t best_bits = -1;
    double best_kl = 0;
    std::vector<size_t> at(layers.size(), 0);
    for (;;) {
        int64_t bits = 0;
        double kl = 0;
        for (size_t l = 0; l < layers.size(); ++l) {
            bits += layers[l][at[l]].bits;
            kl += layers[l][at[l]].kl;
        }
        if (kl <= max_kl * (1 + 1e-12) &&
            (best_bits < 0 || bits < best_bits || (bits == best_bits && kl < best_kl))) {
            best_bits = bits;
            best_kl = kl;
        }
        size_t l = 0;
        while (l < layers.size() && ++at[l] == layers[l].size()) at[l++] = 0;
        if (l == layers.size()) return { best_bits, best_kl };
    }
}

std::vector<int> kvq_of(const std::vector<std::vector<KvCandidate>>& layers,
                        const KvAssignment& a) {
    std::vector<int> q;
    for (size_t l = 0; l < layers.size(); ++l) q.push_back(layers[l][(size_t)a.pick[l]].kvq);
    return q;
}

}  /* namespace */

/* ================================================================== the solver */

TEST(the_layout_table_prices_each_recipe_layout_widest_first) {
    CHECK(kv_layouts() == std::vector<int>({ RAD_KVQ_BF16, RAD_KVQ_I8H, RAD_KVQ_NONE, RAD_KVQ_V4,
                                             RAD_KVQ_K6V4, RAD_KVQ_K5V4, RAD_KVQ_K4H,
                                             RAD_KVQ_K4HV2H }));
    /* fp8's 8 bits an element, and the 25/32, 22/32, 18/32 and 14/32 of it docs/GUIDE.md §4.4
     * states; i8h at 258/256 of it (an f16 scale a 256-dim head is 2 bits a group of 32); bf16 at
     * twice it, 16 bits an element and no scale. */
    CHECK_EQ(kv_layout_group_bits(RAD_KVQ_BF16), 1024);
    CHECK_EQ(kv_layout_group_bits(RAD_KVQ_I8H), 516);
    CHECK_EQ(kv_layout_group_bits(RAD_KVQ_NONE), 512);
    CHECK_EQ(kv_layout_group_bits(RAD_KVQ_V4), 400);
    CHECK_EQ(kv_layout_group_bits(RAD_KVQ_K6V4), 352);
    CHECK_EQ(kv_layout_group_bits(RAD_KVQ_K5V4), 320);   /* 20/32 of fp8, 5.0 bits */
    CHECK_EQ(kv_layout_group_bits(RAD_KVQ_K4H), 288);
    CHECK_EQ(kv_layout_group_bits(RAD_KVQ_K4HV2H), 224);
    CHECK_EQ(kv_layout_group_bits(99), -1);
    for (int q : kv_layouts()) CHECK_EQ(kv_layout_of(kv_layout_name(q)), q);
}

/* Synthetic sensitivities, a thousand instances of up to six layers, each against every budget
 * from the narrowest assignment to past the widest: the solver's bits never exceed the budget and
 * its KL is exhaustive search's, to the rounding of a different summation order. */
TEST(the_solver_finds_the_least_kl_within_the_budget_on_synthetic_sensitivities) {
    std::mt19937 rng(20261102);
    std::uniform_real_distribution<double> u(0.0, 1e-3);
    int cases = 0;
    for (int t = 0; t < 1000; ++t) {
        const size_t n = 1 + (size_t)(rng() % 6);
        std::vector<std::vector<KvCandidate>> layers(n);
        for (auto& c : layers) {
            /* Narrower costs at least as much as wider, as a real layer does; a third of the
             * layers tolerate k6_v4 for free, so ties are exercised too. */
            const double a = u(rng), b = (rng() % 3 == 0) ? 0.0 : a + u(rng);
            c = { fp8(), v4(rng() % 3 == 0 ? 0.0 : a), k6v4(std::max(a, b)) };
        }
        const int64_t lo = 352 * (int64_t)n, hi = 512 * (int64_t)n + 16;
        for (int64_t budget = lo; budget <= hi; budget += 8) {
            KvAssignment a;
            REQUIRE_EQ(kv_autoquant_solve(layers, budget, &a), RAD_OK);
            REQUIRE_EQ(a.pick.size(), n);
            int64_t bits = 0;
            double kl = 0;
            for (size_t l = 0; l < n; ++l) {
                REQUIRE(a.pick[l] >= 0 && a.pick[l] < 3);
                bits += layers[l][(size_t)a.pick[l]].bits;
                kl += layers[l][(size_t)a.pick[l]].kl;
            }
            CHECK_EQ(a.bits, bits);
            CHECK(a.bits <= budget);
            CHECK_EQ(a.kl, kl);
            CHECK_NEAR(a.kl, brute_force(layers, budget), 1e-15);
            ++cases;
        }
    }
    CHECK(cases > 10000);
}

/* Where a greedy exchange (narrow whichever layer costs least per bit saved, until the budget
 * holds) goes wrong. At 864 bits over two layers 160 must go: greedy narrows layer 0 to fp8_v4
 * first (0.0001 for 112 bits), and the 48 still missing then cost a second narrowing, 0.00105 or
 * 0.0010 in all, where layer 1 alone at k6_v4 saves the 160 for 0.00095. */
TEST(the_solver_takes_the_optimum_a_greedy_exchange_misses) {
    const std::vector<std::vector<KvCandidate>> layers = {
        { fp8(), v4(0.0001), k6v4(0.0100) },
        { fp8(), v4(0.0009), k6v4(0.00095) },
    };
    KvAssignment a;
    REQUIRE_EQ(kv_autoquant_solve(layers, 864, &a), RAD_OK);
    CHECK(kvq_of(layers, a) == std::vector<int>({ RAD_KVQ_NONE, RAD_KVQ_K6V4 }));
    CHECK_EQ(a.bits, (int64_t)864);
    CHECK_NEAR(a.kl, 0.00095, 1e-15);
    /* With 112 to give up, layer 0's fp8_v4 is the cheap way. */
    REQUIRE_EQ(kv_autoquant_solve(layers, 512 + 400, &a), RAD_OK);
    CHECK(kvq_of(layers, a) == std::vector<int>({ RAD_KVQ_V4, RAD_KVQ_NONE }));
    CHECK_NEAR(a.kl, 0.0001, 1e-15);
}

/* The budget's ends, the tie-break and determinism. A layer that narrows for free stays wide
 * unless the budget needs its bits: the candidate order (widest first) decides a tie, so a
 * measurement that sees no cost does not narrow a layer for nothing. */
TEST(the_solver_keeps_ties_wide_and_answers_the_same_every_time) {
    const std::vector<std::vector<KvCandidate>> layers = {
        { fp8(), v4(0.0), k6v4(0.0) },
        { fp8(), v4(0.0002), k6v4(0.0009) },
        { fp8(), v4(0.0), k6v4(0.0003) },
    };
    KvAssignment a;
    REQUIRE_EQ(kv_autoquant_solve(layers, 3 * 512, &a), RAD_OK);
    CHECK(kvq_of(layers, a) == std::vector<int>({ RAD_KVQ_NONE, RAD_KVQ_NONE, RAD_KVQ_NONE }));
    CHECK_EQ(a.kl, 0.0);
    REQUIRE_EQ(kv_autoquant_solve(layers, 1000000, &a), RAD_OK);   /* past the widest */
    CHECK_EQ(a.bits, (int64_t)3 * 512);
    REQUIRE_EQ(kv_autoquant_solve(layers, 3 * 352, &a), RAD_OK);   /* only the narrowest fits */
    CHECK(kvq_of(layers, a) == std::vector<int>({ RAD_KVQ_K6V4, RAD_KVQ_K6V4, RAD_KVQ_K6V4 }));
    /* 112 bits to give up: layer 0's k6_v4 is free and enough. */
    REQUIRE_EQ(kv_autoquant_solve(layers, 3 * 512 - 160, &a), RAD_OK);
    CHECK(kvq_of(layers, a) == std::vector<int>({ RAD_KVQ_K6V4, RAD_KVQ_NONE, RAD_KVQ_NONE }));
    CHECK_EQ(a.kl, 0.0);

    std::mt19937 rng(7);
    std::uniform_real_distribution<double> u(0.0, 1e-3);
    std::vector<std::vector<KvCandidate>> big(64);
    for (auto& c : big) c = { fp8(), v4(u(rng)), k6v4(u(rng)) };
    KvAssignment x, y;
    REQUIRE_EQ(kv_autoquant_solve(big, 64 * 384, &x), RAD_OK);
    REQUIRE_EQ(kv_autoquant_solve(big, 64 * 384, &y), RAD_OK);
    CHECK(x.pick == y.pick);
    CHECK_EQ(x.bits, y.bits);
    CHECK_EQ(x.kl, y.kl);
    CHECK(x.bits <= 64 * 384);
}

TEST(the_solver_refuses_what_it_cannot_assign) {
    KvAssignment a;
    a.pick = { 1 };
    CHECK_EQ(kv_autoquant_solve({}, 512, &a), RAD_E_INVAL);
    CHECK(a.pick.empty());
    CHECK_EQ(kv_autoquant_solve({ {} }, 512, &a), RAD_E_INVAL);
    CHECK_EQ(kv_autoquant_solve({ { { RAD_KVQ_NONE, 0, 0.0 } } }, 512, &a), RAD_E_INVAL);
    CHECK_EQ(kv_autoquant_solve({ { fp8(), v4(std::nan("")) } }, 512, &a), RAD_E_INVAL);
    CHECK_EQ(kv_autoquant_solve({ { fp8(), v4(INFINITY) } }, 512, &a), RAD_E_INVAL);
    CHECK_EQ(kv_autoquant_solve({ { fp8(), k6v4(0.1) } }, 351, &a), RAD_E_INVAL);
    CHECK(a.pick.empty());
    CHECK_EQ(kv_autoquant_solve({ { fp8(), k6v4(0.1) } }, 352, &a), RAD_OK);
}

/* The converse question on the same synthetic sensitivities: for limits from nothing to past the
 * narrowest assignment's sum, the fewest bits within the limit and the least KL at those bits,
 * as exhaustive search finds them. */
TEST(the_kl_solver_finds_the_fewest_bits_within_the_limit_on_synthetic_sensitivities) {
    std::mt19937 rng(20261103);
    std::uniform_real_distribution<double> u(0.0, 1e-3);
    int cases = 0;
    for (int t = 0; t < 500; ++t) {
        const size_t n = 1 + (size_t)(rng() % 5);
        std::vector<std::vector<KvCandidate>> layers(n);
        for (auto& c : layers) {
            const double a = u(rng), b = a + u(rng), d = b + u(rng);
            c = { fp8(), v4(rng() % 3 == 0 ? 0.0 : a), k6v4(b), k4h(d), k4hv2h(d + u(rng)) };
        }
        double most = 0;
        for (auto& c : layers) most += c.back().kl;
        for (int k = 0; k <= 40; ++k) {
            const double limit = most * 1.1 * k / 40.0;
            KvAssignment a;
            REQUIRE_EQ(kv_autoquant_solve_kl(layers, limit, &a), RAD_OK);
            REQUIRE_EQ(a.pick.size(), n);
            int64_t bits = 0;
            double kl = 0;
            for (size_t l = 0; l < n; ++l) {
                bits += layers[l][(size_t)a.pick[l]].bits;
                kl += layers[l][(size_t)a.pick[l]].kl;
            }
            CHECK_EQ(a.bits, bits);
            CHECK_EQ(a.kl, kl);
            CHECK(a.kl <= limit * (1 + 1e-12));
            const auto [want_bits, want_kl] = brute_force_kl(layers, limit);
            CHECK_EQ(a.bits, want_bits);
            CHECK_NEAR(a.kl, want_kl, 1e-15);
            ++cases;
        }
    }
    CHECK(cases > 10000);
}

/* The two questions agree: the least KL within B bits, asked back as a limit, is met by B bits or
 * fewer; a limit copied from a solved cost is met by that cost's assignment despite rounding. A
 * limit under every assignment is not found, and a limit that is not a KL is refused. */
TEST(the_kl_solver_agrees_with_the_budget_solver_and_refuses_what_it_cannot_meet) {
    const std::vector<std::vector<KvCandidate>> layers = {
        { fp8(), v4(0.0001), k6v4(0.0100) },
        { fp8(), v4(0.0009), k6v4(0.00095) },
    };
    KvAssignment a, b;
    REQUIRE_EQ(kv_autoquant_solve(layers, 864, &a), RAD_OK);
    REQUIRE_EQ(kv_autoquant_solve_kl(layers, a.kl, &b), RAD_OK);
    CHECK(b.bits <= a.bits);
    CHECK(kvq_of(layers, b) == std::vector<int>({ RAD_KVQ_NONE, RAD_KVQ_K6V4 }));
    /* No room at all: every layer stays wide. All the room: every layer narrowest. */
    REQUIRE_EQ(kv_autoquant_solve_kl(layers, 0.0, &b), RAD_OK);
    CHECK(kvq_of(layers, b) == std::vector<int>({ RAD_KVQ_NONE, RAD_KVQ_NONE }));
    REQUIRE_EQ(kv_autoquant_solve_kl(layers, 1.0, &b), RAD_OK);
    CHECK_EQ(b.bits, (int64_t)2 * 352);

    const std::vector<std::vector<KvCandidate>> costly = { { fp8(0.002), k6v4(0.003) } };
    b.pick = { 1 };
    CHECK_EQ(kv_autoquant_solve_kl(costly, 0.001, &b), RAD_E_NOTFOUND);
    CHECK(b.pick.empty());
    CHECK_EQ(kv_autoquant_solve_kl(costly, 0.002, &b), RAD_OK);
    CHECK_EQ(kv_autoquant_solve_kl(layers, -1e-3, &b), RAD_E_INVAL);
    CHECK_EQ(kv_autoquant_solve_kl(layers, std::nan(""), &b), RAD_E_INVAL);
    CHECK_EQ(kv_autoquant_solve_kl(layers, INFINITY, &b), RAD_E_INVAL);
    CHECK_EQ(kv_autoquant_solve_kl({}, 0.1, &b), RAD_E_INVAL);
}

/* ================================================================== the card's costs */

namespace {

/* What rad-autoquant v1 measured on the card (tests/data/autoquant/flashnext_v1_costs.txt): the
 * all-fp8 base, and each of Flash-Next's 12 attention layers alone in each plain layout no wider
 * than fp8, as the solver's candidates widest first (costs above the base, clamped at 0 as the
 * driver does); and the recipes measured afterwards. i8h had no runs then, so it is no candidate
 * here. */
struct Card {
    double base = -1;
    std::vector<int> layers;
    std::vector<std::vector<KvCandidate>> cand;
    std::map<std::string, double> recipe;
};

Card card() {
    Card c;
    std::map<int, std::map<std::string, double>> kl;
    std::istringstream in(tiny::read_text(std::string(RAD_AUTOQUANT_FIXTURES) +
                                          "/flashnext_v1_costs.txt"));
    for (std::string line; std::getline(in, line);) {
        std::istringstream w(line);
        std::string a, b;
        if (!(w >> a) || a[0] == '#') continue;
        if (a == "base") { w >> c.base; continue; }
        if (a == "recipe") { double bits, m; w >> b >> bits >> m; c.recipe[b] = m; continue; }
        double m = 0;
        w >> b >> m;
        kl[std::stoi(a)][b] = m;
    }
    for (const auto& [l, by] : kl) {
        c.layers.push_back(l);
        std::vector<KvCandidate> v = { fp8() };
        for (int q : kv_layouts())
            if (by.count(kv_layout_name(q)))
                v.push_back({ q, kv_layout_group_bits(q), std::max(0.0, by.at(kv_layout_name(q)) - c.base) });
        c.cand.push_back(v);
    }
    return c;
}

/* Bits a group of 32 K and 32 V elements, summed over n layers, for an average of `b`. */
int64_t budget_of(double b, size_t n) { return (int64_t)std::llround(b * 64 * (double)n); }

/* A measurement that does not add up: the summed costs times 1 + g for every narrowed layer past
 * the first, g fitted to the card's 5.5-bit recipe (10 layers narrowed, 0.0101 measured above the
 * base where the costs summed to 0.00868). */
double non_additive(const std::vector<std::vector<KvCandidate>>& c, const KvAssignment& a, double g) {
    int k = 0;
    for (size_t l = 0; l < c.size(); ++l) k += c[l][(size_t)a.pick[l]].kvq != RAD_KVQ_NONE;
    return a.kl * (1 + g * std::max(0, k - 1));
}

}  /* namespace */

/* The two questions are one table read two ways, held on the card's own costs: at each budget the
 * v1 recipes were solved for, the least-KL assignment's KL, taken as a limit, is met by no more
 * bits, and at those bits by nothing of lower KL. The 5.5-bit one is the recipe v1 wrote, measured
 * 0.0363 against a predicted 0.0349: the error the measured fit exists for. */
TEST(on_the_cards_costs_the_kl_solver_answers_the_bit_budget_backwards) {
    const Card c = card();
    REQUIRE_EQ(c.layers.size(), (size_t)12);
    CHECK_NEAR(c.base, 0.026249, 1e-9);
    for (const auto& l : c.cand) REQUIRE_EQ(l.size(), (size_t)5);
    const size_t n = c.layers.size();
    KvAssignment a;
    REQUIRE_EQ(kv_autoquant_solve(c.cand, budget_of(5.5, n), &a), RAD_OK);
    CHECK(kvq_of(c.cand, a) ==
          std::vector<int>({ RAD_KVQ_K6V4, RAD_KVQ_K6V4, RAD_KVQ_K6V4, RAD_KVQ_NONE, RAD_KVQ_K6V4,
                             RAD_KVQ_K4H, RAD_KVQ_NONE, RAD_KVQ_K6V4, RAD_KVQ_K4H, RAD_KVQ_K4H,
                             RAD_KVQ_K4H, RAD_KVQ_K4H }));
    CHECK_NEAR(c.base + a.kl, 0.0349, 5e-5);
    CHECK(c.recipe.at("aq-b5.5") - (c.base + a.kl) > 0.001);

    for (double b : { 7.0, 6.0, 5.5, 5.0, 4.5, 4.0 }) {
        KvAssignment w, x, y;
        REQUIRE_EQ(kv_autoquant_solve(c.cand, budget_of(b, n), &w), RAD_OK);
        REQUIRE_EQ(kv_autoquant_solve_kl(c.cand, w.kl, &x), RAD_OK);
        CHECK(x.bits <= w.bits);
        CHECK(x.kl <= w.kl * (1 + 1e-12));
        REQUIRE_EQ(kv_autoquant_solve(c.cand, x.bits, &y), RAD_OK);
        CHECK_EQ(x.kl, y.kl);
        /* 16 bits, the layouts' common divisor, fewer: over the limit or not assignable at all. */
        if (kv_autoquant_solve(c.cand, x.bits - 16, &y) == RAD_OK) CHECK(y.kl > w.kl);
    }
    /* Past every cost all layers go to the narrowest; at no room, every layer fp8. */
    REQUIRE_EQ(kv_autoquant_solve_kl(c.cand, 1.0, &a), RAD_OK);
    CHECK_EQ(a.bits, (int64_t)n * 224);
    REQUIRE_EQ(kv_autoquant_solve_kl(c.cand, 0.0, &a), RAD_OK);
    CHECK_EQ(a.bits, (int64_t)n * 512);
    CHECK_EQ(a.kl, 0.0);
    KvAssignment x, y;
    REQUIRE_EQ(kv_autoquant_solve_kl(c.cand, 0.007, &x), RAD_OK);
    REQUIRE_EQ(kv_autoquant_solve_kl(c.cand, 0.007, &y), RAD_OK);
    CHECK(x.pick == y.pick);
    CHECK_EQ(x.kl, y.kl);
}

/* Equal bits and equal KL: the earlier candidate, so a free rotation or V mean is not taken for
 * nothing; the variants' order (plain first) is the tie-break the driver relies on. */
TEST(the_kl_solver_keeps_the_plain_variant_where_rotation_or_the_mean_buy_nothing) {
    const std::vector<std::vector<KvCandidate>> tie = {
        { fp8(), { RAD_KVQ_NONE | (int)RAD_KVQ_ROTATED, 512, 0.0 }, k6v4(0.001),
          { RAD_KVQ_K6V4 | (int)RAD_KVQ_VMEAN, 352, 0.001 } } };
    KvAssignment a;
    REQUIRE_EQ(kv_autoquant_solve_kl(tie, 0.0, &a), RAD_OK);
    CHECK_EQ(a.pick[0], 0);
    REQUIRE_EQ(kv_autoquant_solve_kl(tie, 0.001, &a), RAD_OK);
    CHECK_EQ(a.pick[0], 2);
}

/* ================================================================== the measured fit */

/* The fit on the card's costs, at the limit the 5.5-bit recipe was predicted to meet: the first
 * solution measures over, each round's room is below the last rejected prediction and scaled by
 * allowed / measured, no assignment comes back, the bits rise, and it ends within the limit in a
 * few rounds. With costs that do add up, it is the KL solver's answer in one round. */
TEST(the_fit_tightens_a_non_additive_cost_until_the_measurement_is_within_the_limit) {
    const Card c = card();
    const double g = ((0.0363 - c.base) / 0.00868 - 1) / 9;
    const double limit = 0.00868;
    std::vector<KvRound> trail;
    int calls = 0;
    const KvMeasure measure = [&](const KvAssignment& a, std::vector<KvCheck>* ch) {
        ++calls;
        ch->push_back({ non_additive(c.cand, a, g), limit });
        return (int)RAD_OK;
    };
    REQUIRE_EQ(kv_autoquant_fit(c.cand, limit, 6, measure, &trail), RAD_OK);
    REQUIRE(trail.size() >= 2);
    CHECK_EQ(calls, (int)trail.size());
    CHECK(!trail[0].within);
    CHECK(trail.back().within);
    CHECK(trail.size() <= 4);
    CHECK(non_additive(c.cand, trail.back().pick, g) <= limit);
    for (size_t r = 1; r < trail.size(); ++r) {
        CHECK(trail[r].allowed < trail[r - 1].pick.kl);
        CHECK(trail[r].allowed < trail[r - 1].allowed);
        CHECK(trail[r].pick.bits > trail[r - 1].pick.bits);
        CHECK(trail[r].pick.pick != trail[r - 1].pick.pick);
        /* The rejected prediction times allowed / measured. */
        CHECK_NEAR(trail[r].allowed, trail[r - 1].pick.kl * limit /
                                         non_additive(c.cand, trail[r - 1].pick, g), 1e-15);
    }
    /* Still far below fp8 everywhere: 12 x 8 bits is 6144. */
    CHECK(trail.back().pick.bits < 12 * 512 * 3 / 4);

    REQUIRE_EQ(kv_autoquant_fit(c.cand, limit, 6, [&](const KvAssignment& a, std::vector<KvCheck>* ch) {
        ch->push_back({ a.kl, limit });
        return (int)RAD_OK;
    }, &trail), RAD_OK);
    REQUIRE_EQ(trail.size(), (size_t)1);
    KvAssignment want;
    REQUIRE_EQ(kv_autoquant_solve_kl(c.cand, limit, &want), RAD_OK);
    CHECK(trail[0].pick.pick == want.pick);
    CHECK(trail[0].within);
}

/* Where the fit stops short: after its rounds; where a rejected assignment predicted no cost (the
 * costs have nothing left to give up); before a solution of no fewer bits than the cap; and on a
 * measurement's error. The tightest failing check sets the next room, a top-1 check as much as the
 * KL one. */
TEST(the_fit_stops_after_its_rounds_on_a_free_assignment_at_the_cap_and_on_a_failed_run) {
    const std::vector<std::vector<KvCandidate>> c = {
        { fp8(), v4(0.0), k6v4(0.002) }, { fp8(), v4(0.001), k6v4(0.003) } };
    std::vector<KvRound> trail;
    /* Always twice what is allowed on KL, and four times on top-1. */
    const KvMeasure over = [&](const KvAssignment& a, std::vector<KvCheck>* ch) {
        ch->push_back({ 2 * a.kl + 1e-4, a.kl + 0.5e-4 });
        ch->push_back({ 4e-3, 1e-3 });
        return (int)RAD_OK;
    };
    REQUIRE_EQ(kv_autoquant_fit(c, 0.0055, 10, over, &trail), RAD_OK);
    REQUIRE_EQ(trail.size(), (size_t)3);
    CHECK_NEAR(trail[0].pick.kl, 0.005, 1e-15);
    CHECK_NEAR(trail[1].allowed, 0.005 / 4, 1e-15);
    CHECK(!trail.back().within);
    CHECK_EQ(trail.back().pick.kl, 0.0);   /* layer 0's free fp8_v4: nothing left to give up */
    CHECK(kvq_of(c, trail.back().pick) == std::vector<int>({ RAD_KVQ_V4, RAD_KVQ_NONE }));
    REQUIRE_EQ(kv_autoquant_fit(c, 0.0055, 1, over, &trail), RAD_OK);
    CHECK_EQ(trail.size(), (size_t)1);
    /* A cap at the first solution's bits measures nothing; one past them, the rounds under it. */
    REQUIRE_EQ(kv_autoquant_fit(c, 0.0055, 10, over, &trail, 704), RAD_OK);
    CHECK(trail.empty());
    REQUIRE_EQ(kv_autoquant_fit(c, 0.0055, 10, over, &trail, 801), RAD_OK);
    REQUIRE_EQ(trail.size(), (size_t)2);
    CHECK_EQ(trail[1].pick.bits, (int64_t)800);
    CHECK_EQ(kv_autoquant_fit(c, 0.005, 0, over, &trail), RAD_E_INVAL);
    CHECK_EQ(kv_autoquant_fit(c, -1.0, 3, over, &trail), RAD_E_INVAL);
    CHECK_EQ(kv_autoquant_fit(c, 0.005, 3, [](const KvAssignment&, std::vector<KvCheck>*) {
        return (int)RAD_E_IO;
    }, &trail), RAD_E_IO);
    CHECK(trail.empty());
}

/* ================================================================== the confidence interval */

/* Independent positions: the batch-means half-width is the textbook 1.96 sigma / sqrt(n), to the
 * noise of estimating it from 32 batches. Correlated positions (an AR(1) run, rho 0.9): wider by
 * about sqrt((1 + rho) / (1 - rho)) = 4.4, which the spread of single positions misses. Documents
 * of very different means: the documents are strata, so the half-width is the noise within them,
 * not the spread between them. */
TEST(the_interval_from_the_rows_is_batch_means_with_the_documents_as_strata) {
    std::mt19937 rng(11);
    std::normal_distribution<double> z(0.0, 1.0);
    const size_t n = 32768;
    std::vector<double> iid(n), ar(n), docs(n);
    double p = 0;
    for (size_t i = 0; i < n; ++i) {
        iid[i] = 0.03 + 0.05 * z(rng);
        p = 0.9 * p + std::sqrt(1 - 0.81) * z(rng);
        ar[i] = 0.03 + 0.05 * p;
        docs[i] = (i < n / 2 ? 0.01 : 0.09) + 0.05 * z(rng);
    }
    const double textbook = 1.96 * 0.05 / std::sqrt((double)n);
    KvInterval a;
    REQUIRE_EQ(kv_autoquant_interval(iid, {}, &a), RAD_OK);
    CHECK_EQ(a.df, (int64_t)31);
    CHECK_NEAR(a.mean, 0.03, 4 * textbook);
    CHECK(a.half > 0.7 * textbook && a.half < 1.3 * textbook);
    REQUIRE_EQ(kv_autoquant_interval(ar, {}, &a), RAD_OK);
    CHECK(a.half > 3 * textbook && a.half < 6 * textbook);
    REQUIRE_EQ(kv_autoquant_interval(docs, { (int64_t)n / 2, (int64_t)n / 2 }, &a), RAD_OK);
    CHECK_EQ(a.df, (int64_t)30);
    CHECK_NEAR(a.mean, 0.05, 4 * textbook);
    CHECK(a.half > 0.7 * textbook && a.half < 1.3 * textbook);
    /* As one document, the two halves' offset is all the spread there is. */
    REQUIRE_EQ(kv_autoquant_interval(docs, {}, &a), RAD_OK);
    CHECK(a.half > 10 * textbook);

    CHECK_NEAR(kv_autoquant_t975(1), 12.706, 1e-3);
    CHECK_NEAR(kv_autoquant_t975(11), 2.201, 1e-3);
    CHECK_NEAR(kv_autoquant_t975(28), 2.048, 1e-3);
    CHECK_NEAR(kv_autoquant_t975(31), 2.040, 1e-3);
    CHECK_NEAR(kv_autoquant_t975(120), 1.980, 1e-3);
    CHECK_NEAR(kv_autoquant_t975(1000000), 1.960, 1e-3);

    CHECK_EQ(kv_autoquant_interval(iid, { 100, 200 }, &a), RAD_E_INVAL);
    CHECK_EQ(kv_autoquant_interval({ 0.1 }, {}, &a), RAD_E_INVAL);
    CHECK_EQ(kv_autoquant_interval({ 0.1, NAN, 0.2 }, {}, &a), RAD_E_INVAL);
    CHECK_EQ(kv_autoquant_interval({}, {}, &a), RAD_E_INVAL);
    REQUIRE_EQ(kv_autoquant_interval({ 0.1, 0.3 }, {}, &a), RAD_OK);
    CHECK_EQ(a.mean, 0.2);
    CHECK_EQ(a.df, (int64_t)1);
}

/* The second pass's variant order on the card's own uniform runs (Flash-Next --tp 2, prep/aq/m8
 * aq2-work, the kept variants): bf16 4.9e-8, i8h 0.023552, fp8 0.026249, k6_v4 rotated vmean
 * 0.030866, k4h_v4 vmean 0.039379, k4h_v2h vmean 0.083314. fp8 lies 0.0025 above the line from
 * i8h to k6_v4 rotated vmean: a step onto it saves 4 bits a group for 0.0027, where mixing its
 * neighbours reaches its bits for less. i8h lies just above the line from bf16 to k6_v4 rotated
 * vmean too (0.023552 against 0.023333 at 516 bits), so the order is bf16 > k6_v4 rotated vmean >
 * k4h_v4 vmean > k4h_v2h vmean, and a layer in i8h or fp8 (B2 every layer i8h, the card's
 * --max-kl 0.0262 answer) steps to k6_v4 rotated vmean, the next entry with fewer bits. With
 * i8h a little lower it is on the order (bf16 > i8h > k6_v4 rotated vmean). Of equal bits the
 * lower KL stands; a wider variant past the least KL is no step down; points on a line stay;
 * one candidate is its own order; none, none. */
TEST(the_variant_order_is_the_lower_hull_of_uniform_kl_over_bits_widest_first) {
    const int R = RAD_KVQ_ROTATED, M = RAD_KVQ_VMEAN;
    std::vector<KvCandidate> card = {
        { RAD_KVQ_BF16, 1024, 4.9e-8 }, { RAD_KVQ_I8H | R, 516, 0.023552 }, { RAD_KVQ_NONE, 512, 0.026249 },
        { RAD_KVQ_K6V4 | R | M, 352, 0.030866 }, { RAD_KVQ_K4H | R | M, 288, 0.039379 },
        { RAD_KVQ_K4HV2H | R | M, 224, 0.083314 } };
    CHECK(kv_autoquant_hull(card) == std::vector<size_t>({ 0, 3, 4, 5 }));
    /* Listed in any order, the same order back. */
    std::vector<KvCandidate> shuffled = { card[4], card[2], card[0], card[5], card[1], card[3] };
    std::vector<int32_t> got;
    for (size_t i : kv_autoquant_hull(shuffled)) got.push_back(shuffled[i].kvq);
    CHECK(got == std::vector<int32_t>({ card[0].kvq, card[3].kvq, card[4].kvq, card[5].kvq }));
    /* i8h at 0.0230, under that line: on the order; fp8 still off it. */
    card[1].kl = 0.0230;
    CHECK(kv_autoquant_hull(card) == std::vector<size_t>({ 0, 1, 3, 4, 5 }));
    /* Equal bits: the lower KL (k6_v4 rotated vmean over k6_v4), an exact tie the earlier. */
    CHECK(kv_autoquant_hull({ { 1, 512, 0.02 }, { 2, 352, 0.04 }, { 3, 352, 0.03 }, { 4, 352, 0.03 } }) ==
          std::vector<size_t>({ 0, 2 }));
    /* A wider variant that measures worse than a narrower one is no step down. */
    CHECK(kv_autoquant_hull({ { 1, 1024, 0.05 }, { 2, 512, 0.02 }, { 3, 352, 0.04 } }) ==
          std::vector<size_t>({ 1, 2 }));
    /* Collinear: 0.01 per 100 bits all the way, every point kept. */
    CHECK(kv_autoquant_hull({ { 1, 500, 0.0 }, { 2, 400, 0.01 }, { 3, 300, 0.02 } }) ==
          std::vector<size_t>({ 0, 1, 2 }));
    CHECK(kv_autoquant_hull({ { 1, 512, 0.02 } }) == std::vector<size_t>({ 0 }));
    CHECK(kv_autoquant_hull({}).empty());
}

/* ================================================================== the variants */

/* The candidates come from the layout table and the recipe parser: each layout plain, `vmean`,
 * `vpred`, `rotated` and with either, where the parser takes the words and they make another
 * cache. bf16 takes no word, so it is one variant; fp8 has no integer V to centre; i8h, k4h_v4
 * and k4h_v2h are rotated by their names; vpred predicts V from k4h's int4 K only. k5_v4, a
 * default candidate since #22, sits after k6_v4 with the same words. Each is a recipe line
 * config_parse loads, with its means or maps, as the flags the variant names. */
TEST(every_variant_is_a_recipe_line_the_server_loads_as_that_variant) {
    const int R = RAD_KVQ_ROTATED, M = RAD_KVQ_VMEAN, P = RAD_KVQ_VPRED;
    std::vector<int32_t> plain, centred, predicted;
    for (const KvVariant& v : kv_autoquant_variants(false)) plain.push_back(v.kvq);
    CHECK(plain == std::vector<int32_t>({ RAD_KVQ_BF16, RAD_KVQ_I8H | R, RAD_KVQ_NONE, RAD_KVQ_NONE | R,
                                          RAD_KVQ_V4, RAD_KVQ_V4 | R, RAD_KVQ_K6V4,
                                          RAD_KVQ_K6V4 | R, RAD_KVQ_K5V4, RAD_KVQ_K5V4 | R,
                                          RAD_KVQ_K4H | R, RAD_KVQ_K4HV2H | R }));
    for (const KvVariant& v : kv_autoquant_variants(true)) centred.push_back(v.kvq);
    CHECK(centred == std::vector<int32_t>({
              RAD_KVQ_BF16, RAD_KVQ_I8H | R, RAD_KVQ_I8H | R | M, RAD_KVQ_NONE, RAD_KVQ_NONE | R, RAD_KVQ_V4,
              RAD_KVQ_V4 | M, RAD_KVQ_V4 | R, RAD_KVQ_V4 | R | M, RAD_KVQ_K6V4, RAD_KVQ_K6V4 | M,
              RAD_KVQ_K6V4 | R, RAD_KVQ_K6V4 | R | M, RAD_KVQ_K5V4, RAD_KVQ_K5V4 | M,
              RAD_KVQ_K5V4 | R, RAD_KVQ_K5V4 | R | M, RAD_KVQ_K4H | R, RAD_KVQ_K4H | R | M,
              RAD_KVQ_K4HV2H | R, RAD_KVQ_K4HV2H | R | M }));
    /* With the maps alone: the two k4h layouts gain `vpred`, nothing else does. */
    for (const KvVariant& v : kv_autoquant_variants(false, false, true)) predicted.push_back(v.kvq);
    CHECK(predicted == std::vector<int32_t>({ RAD_KVQ_BF16, RAD_KVQ_I8H | R, RAD_KVQ_NONE, RAD_KVQ_NONE | R,
                                              RAD_KVQ_V4, RAD_KVQ_V4 | R, RAD_KVQ_K6V4,
                                              RAD_KVQ_K6V4 | R, RAD_KVQ_K5V4, RAD_KVQ_K5V4 | R,
                                              RAD_KVQ_K4H | R, RAD_KVQ_K4H | R | P,
                                              RAD_KVQ_K4HV2H | R, RAD_KVQ_K4HV2H | R | P }));
    const std::vector<KvVariant> all = kv_autoquant_variants(true, false, true);
    REQUIRE_EQ(all.size(), (size_t)23);
    CHECK_EQ(all[0].words, std::string("bf16"));
    CHECK_EQ(all[1].words, std::string("i8h"));
    CHECK_EQ(all[8].words, std::string("fp8_v4 rotated vmean"));
    CHECK_EQ(all[16].words, std::string("k5_v4 rotated vmean"));
    CHECK_EQ(all[17].words, std::string("k4h_v4"));
    CHECK_EQ(all[18].words, std::string("k4h_v4 vmean"));
    CHECK_EQ(all[19].words, std::string("k4h_v4 vpred"));
    CHECK_EQ(all[22].words, std::string("k4h_v2h vpred"));
    CHECK_EQ(all[19].kvq, (int32_t)(RAD_KVQ_K4H | R | P));

    tiny::TempDir dir("autoquant-variants");
    REQUIRE(dir.ok());
    REQUIRE(tiny::write_text(dir / "m.kvmean", "kv_vmean 1 head_dim 2 kv_heads 1 rows 9\n"
                                               "layer 3 head 0 0.5 -0.25\nlayer 7 head 0 1 2\n"));
    REQUIRE(tiny::write_text(dir / "m.kvpred", kVpredFile));
    for (const KvVariant& v : all) {
        CHECK_EQ(v.bits, kv_layout_group_bits(v.kvq & RAD_KVQ_LAYOUT));
        const std::string recipe = dir / "r.kvrecipe";
        REQUIRE(tiny::write_text(recipe, std::string(v.kvq & M ? "vmean m.kvmean\n" : "") +
                                             (v.kvq & P ? "vpred m.kvpred\n" : "") +
                                             "layer 3 " + v.words + "\nlayer 7 fp8\n"));
        Config c;
        Argv a({ "--model", "/m/x.rad", "--kv-cache-dtype", "fp8", "--kv-recipe", recipe });
        const int rc = config_parse(a.argc(), a.argv.data(), &c);
        CHECK_EQ(rc, RAD_OK);
        if (rc != RAD_OK) { fprintf(stderr, "    variant '%s'\n", v.words.c_str()); continue; }
        REQUIRE_EQ(c.kv_recipe.size(), (size_t)8);
        CHECK_EQ(c.kv_recipe[3], v.kvq);
        CHECK_EQ(c.kv_recipe[7], (int32_t)RAD_KVQ_NONE);
    }
}

RAD_TEST_MAIN()
