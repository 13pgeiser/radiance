/* r4d_selftest_sched_test.cpp -- r4d_selftest's row plan, card visibility and child scheduler
 * (libr4d/r4d_selftest_sched.h), on the host, with a fake spawner and fake children.
 *
 * No process is started and no card is touched. The fake keeps its own clock and its own list of
 * live children, and from that list it measures what each physical card actually carried; the
 * cases assert those peaks, not only the scheduler's own count.
 *
 *   Plan        each row kind's request; unknown rows take every card alone; no-fit is a skip
 *   Admission   one-card rows at most `jobs` a card; multi-card rows alone on their cards and one
 *               at a time; exclusive rows alone on the machine; a waiting wide row holds its cards
 *   Failure     a failed spawn returns its cards at once; EINTR is retried; a hung child is
 *               killed at its deadline; any fault stops the pass and the rest are NOT RUN
 *   Visibility  inherited filters checked, never widened; an empty one stays empty
 */
#include "rad_test.h"

#include "r4d_kfd.h"
#include "r4d_selftest_sched.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <csignal>
#include <unistd.h>
#include <thread>
#include <filesystem>
#include <map>
#include <string>
#include <vector>

namespace {

/* Linux wait statuses, as waitpid writes them. */
int exited(int code) { return (code & 0xff) << 8; }
int signalled(int sig) { return sig & 0x7f; }

/* A fake child's script. */
struct Script {
    Script() {}
    Script(double s) : secs(s) {}  /* a run time alone */
    double secs = 1.0;     /* run time */
    int status = 0;        /* wait status when it ends by itself */
    std::string out;       /* what it writes */
    bool spawn_fails = false;
    bool hangs = false;    /* never ends by itself */
    bool stuck = false;    /* does not go even after SIGKILL */
    double print_at = 0;   /* when its output becomes visible to peek() */
};

struct Live {
    int row;
    std::vector<int> cards;
    double end;      /* when it ends; < 0 never */
    int status;
};

struct FakeIO : R4DSchedIO {
    int cards = 4;
    std::map<int, Script> script;  /* by row; absent rows take the defaults */
    double t = 0;
    long next_pid = 1000;
    std::map<long, Live> live;
    std::map<long, std::string> outs;
    std::vector<int> peak;           /* per card, the most live children seeing it */
    int peak_live = 0;
    int eintr = 0;                   /* reaps that fail with EINTR before the real ones */
    std::vector<std::pair<double, int>> spawned;  /* (time, row) */
    std::vector<std::vector<int>> seen_live_at_spawn;  /* the rows live when each spawned */
    std::vector<long> killed;
    /* The monitor: SDMA queues each child holds on each card it sees, and the parent's. */
    int sdma_per_child = 2, parent_sdma = 0;
    bool sample_fails = false;
    double spike_at = -1;            /* from this time, card 0 reports `spike` SDMA queues */
    int spike = 0;
    int samples = 0;

    explicit FakeIO(int c) : cards(c), peak((size_t)c, 0) {}

    bool spawn(int row, const std::vector<int>& cs, long* pid, std::string* why) override {
        const Script s = script.count(row) ? script[row] : Script();
        if (s.spawn_fails) { *why = "posix_spawn: Resource temporarily unavailable"; return false; }
        std::vector<int> rows;
        for (const auto& kv : live) rows.push_back(kv.second.row);
        seen_live_at_spawn.push_back(rows);
        *pid = next_pid++;
        live[*pid] = { row, cs, s.hangs ? -1.0 : t + s.secs, s.status };
        outs[*pid] = s.out;
        print_at[*pid] = t + s.print_at;
        spawned.push_back({ t, row });
        measure();
        return true;
    }
    int reap(long* pid, int* status, int* err) override {
        if (eintr > 0) { --eintr; *err = EINTR; return -1; }
        for (auto it = live.begin(); it != live.end(); ++it) {
            if (it->second.end < 0 || it->second.end > t) continue;
            *pid = it->first;
            *status = it->second.status;
            live.erase(it);
            return 1;
        }
        if (live.empty()) { *err = ECHILD; return -1; }
        return 0;
    }
    void kill(long pid) override {
        killed.push_back(pid);
        auto it = live.find(pid);
        if (it == live.end()) return;
        const Script s = script.count(it->second.row) ? script[it->second.row] : Script();
        if (s.stuck) return;
        it->second.end = t;
        it->second.status = signalled(9);
    }
    std::string output(long pid) override { return outs[pid]; }
    std::map<long, double> print_at;
    bool peek(long pid, std::string* text) override {
        if (!live.count(pid) || t < print_at[pid]) { text->clear(); return true; }
        *text = outs[pid];
        return true;
    }
    double now() override { return t; }
    void sleep(double s) override { t += s; }
    bool sample(std::vector<std::array<int, 3>>* q, std::string* why) override {
        ++samples;
        if (sample_fails) { *why = "proc/77/queues: Permission denied"; return false; }
        q->assign((size_t)cards, std::array<int, 3>{ { 0, 0, 0 } });
        for (int c = 0; c < cards; ++c) (*q)[(size_t)c][1] = parent_sdma;
        for (const auto& kv : live)
            for (const int c : kv.second.cards) {
                (*q)[(size_t)c][0] += 1;
                (*q)[(size_t)c][1] += sdma_per_child;
            }
        if (spike_at >= 0 && t >= spike_at) (*q)[0][1] = spike;
        return true;
    }
    void measure() {
        std::vector<int> n((size_t)cards, 0);
        for (const auto& kv : live)
            for (const int c : kv.second.cards) ++n[(size_t)c];
        for (int c = 0; c < cards; ++c) peak[(size_t)c] = std::max(peak[(size_t)c], n[(size_t)c]);
        peak_live = std::max(peak_live, (int)live.size());
    }
};

/* Requests through the plan, as the selftest makes them. */
R4DRequest req(R4DPlanKind kind, int world, int cards, unsigned flags = 0, bool one_card = false) {
    static R4DPlanRow row;
    row = { "x", kind, world, flags };
    return r4d_plan_request(&row, cards, one_card);
}

struct Run {
    R4DSchedConfig cfg;
    FakeIO io;
    std::vector<R4DRequest> reqs;
    std::vector<int> order;     /* rows in the order done() saw them */
    std::vector<std::string> log;
    R4DSched* s = nullptr;
    explicit Run(int cards, int jobs = 2) : io(cards) {
        cfg.cards = cards;
        cfg.jobs = jobs;
        cfg.row_timeout = 600;
        cfg.abort_grace = 30;
        cfg.kill_wait = 10;
        cfg.tick = 0.5;
    }
    int add(const R4DRequest& q, const Script& sc = Script()) {
        reqs.push_back(q);
        io.script[(int)reqs.size() - 1] = sc;
        return (int)reqs.size() - 1;
    }
    R4DSched& go() {
        std::vector<int> rows;
        for (int i = 0; i < (int)reqs.size(); ++i) rows.push_back(i);
        s = new R4DSched(cfg, &io);
        s->run(rows, reqs, [&](int r) { order.push_back(r); },
               [&](const std::string& l) { log.push_back(l); });
        return *s;
    }
    ~Run() { delete s; }
    int count(R4DRowState st) const {
        int n = 0;
        for (const R4DRowRun& x : s->res) n += x.state == st;
        return n;
    }
};

}  // namespace

/* ------------------------------------------------------------------ the plan */

TEST(each_plan_kind_makes_its_request) {
    R4DRequest q = req(R4D_PLAN_ONE, 0, 4);
    CHECK_EQ(q.k, 1);
    CHECK(!q.lock_own && !q.lock_all && !q.nofit);
    q = req(R4D_PLAN_ONE, 0, 4, R4D_PLAN_EXCLUSIVE);
    CHECK_EQ(q.k, 1);
    CHECK(q.lock_all);
    q = req(R4D_PLAN_WORLD, 2, 4);
    CHECK_EQ(q.k, 2);
    CHECK(q.lock_own && !q.lock_all);
    q = req(R4D_PLAN_WORLD, 3, 4);
    CHECK_EQ(q.k, 3);
    q = req(R4D_PLAN_ALL, 0, 4);
    CHECK_EQ(q.k, 4);
    CHECK(q.lock_all);
    /* A row the plan does not name: every card, alone. */
    q = r4d_plan_request(nullptr, 4, false);
    CHECK_EQ(q.k, 4);
    CHECK(q.lock_all);
    CHECK_EQ(std::string(q.klass), std::string("unknown"));
    /* A WORLD row with no width is not trusted. */
    q = req(R4D_PLAN_WORLD, 0, 4);
    CHECK_EQ(q.k, 4);
    CHECK(q.lock_all);
}

TEST(a_world_wider_than_the_run_does_not_fit) {
    R4DRequest q = req(R4D_PLAN_WORLD, 8, 4);
    CHECK(q.nofit);
    CHECK(q.why.find("needs 8") != std::string::npos);
    /* No cards at all: nothing fits, unknown rows included. */
    CHECK(r4d_plan_request(nullptr, 0, false).nofit);
    CHECK(req(R4D_PLAN_ONE, 0, 0).nofit);
}

/* R4D_SELFTEST_ONE_CARD runs the eight-rank pattern rows as streams on one card, alone on it;
 * with eight cards, or without the flag on the row, the row needs its eight cards. */
TEST(one_card_mode_is_its_own_class) {
    R4DRequest q = req(R4D_PLAN_WORLD, 8, 4, R4D_PLAN_ONE_CARD, true);
    CHECK_EQ(q.k, 1);
    CHECK(q.lock_own);
    CHECK(!q.lock_all);
    CHECK_EQ(std::string(q.klass), std::string("one-card"));
    CHECK(req(R4D_PLAN_WORLD, 8, 4, R4D_PLAN_ONE_CARD, false).nofit);
    CHECK(req(R4D_PLAN_WORLD, 8, 4, 0, true).nofit);
    CHECK_EQ(req(R4D_PLAN_WORLD, 8, 8, R4D_PLAN_ONE_CARD, true).k, 8);
}

TEST(the_coverage_check_lists_rows_missing_from_the_plan_and_stale_entries) {
    static const R4DPlanRow t[] = {
        { "a", R4D_PLAN_ONE, 0, 0 }, { "b", R4D_PLAN_WORLD, 2, 0 }, { "gone", R4D_PLAN_ONE, 0, 0 },
        { "a", R4D_PLAN_ONE, 0, 0 },
    };
    const std::vector<std::string> rows = { "a", "b", "c", "d" };
    const std::vector<std::string> miss = r4d_plan_missing(t, 4, rows);
    REQUIRE_EQ(miss.size(), (size_t)2);
    CHECK_EQ(miss[0], std::string("c"));
    CHECK_EQ(miss[1], std::string("d"));
    const std::vector<std::string> stale = r4d_plan_stale(t, 4, rows);
    REQUIRE_EQ(stale.size(), (size_t)2);
    CHECK_EQ(stale[0], std::string("gone"));
    CHECK_EQ(stale[1], std::string("a (twice)"));
    CHECK(r4d_plan_find(t, 4, "b") == &t[1]);
    CHECK(r4d_plan_find(t, 4, "c") == nullptr);
}

/* ------------------------------------------------------------------ admission */

TEST(one_card_rows_run_at_most_jobs_a_card) {
    for (const int jobs : { 1, 2, 3 }) {
        Run r(4, jobs);
        for (int i = 0; i < 40; ++i) r.add(req(R4D_PLAN_ONE, 0, 4), Script{ 1.0 + (i % 5) * 0.7 });
        R4DSched& s = r.go();
        CHECK_EQ(r.count(R4D_ROW_OK), 40);
        CHECK_EQ(r.io.peak_live, 4 * jobs);
        for (int c = 0; c < 4; ++c) {
            CHECK_EQ(r.io.peak[(size_t)c], jobs);
            CHECK_EQ(s.peak_used[(size_t)c], jobs);
        }
        /* Each child saw one card. */
        for (const R4DRowRun& x : s.res) CHECK_EQ(x.cards.size(), (size_t)1);
        CHECK(r.io.live.empty());
    }
}

TEST(multi_card_rows_are_alone_on_their_cards_and_one_at_a_time) {
    Run r(4, 2);
    std::vector<int> w2, w3, w4;
    for (int i = 0; i < 3; ++i) w2.push_back(r.add(req(R4D_PLAN_WORLD, 2, 4), Script{ 3.0 }));
    for (int i = 0; i < 2; ++i) w3.push_back(r.add(req(R4D_PLAN_WORLD, 3, 4), Script{ 2.0 }));
    w4.push_back(r.add(req(R4D_PLAN_WORLD, 4, 4), Script{ 2.0 }));
    for (int i = 0; i < 12; ++i) r.add(req(R4D_PLAN_ONE, 0, 4), Script{ 1.5 });
    R4DSched& s = r.go();
    CHECK_EQ(r.count(R4D_ROW_OK), (int)r.reqs.size());
    for (const int k : w2) CHECK_EQ(s.res[(size_t)k].cards.size(), (size_t)2);
    for (const int k : w3) CHECK_EQ(s.res[(size_t)k].cards.size(), (size_t)3);
    CHECK_EQ(s.res[(size_t)w4[0]].cards.size(), (size_t)4);
    /* Whenever a multi-card row started, no other child shared any of its cards, and no other
     * multi-card row was running anywhere. */
    for (size_t i = 0; i < r.io.spawned.size(); ++i) {
        const int row = r.io.spawned[i].second;
        if (r.reqs[(size_t)row].k < 2) continue;
        for (const int other : r.io.seen_live_at_spawn[i]) {
            CHECK(r.reqs[(size_t)other].k < 2);
            for (const int c : s.res[(size_t)other].cards)
                for (const int m : s.res[(size_t)row].cards) CHECK(c != m);
        }
    }
    /* A card never carried more than `jobs` children, a multi-card one counting once. */
    for (int c = 0; c < 4; ++c) CHECK(r.io.peak[(size_t)c] <= 2);
}

TEST(exclusive_and_unknown_rows_run_alone_on_the_machine) {
    Run r(4, 2);
    const int u = r.add(r4d_plan_request(nullptr, 4, false), Script{ 2.0 });
    const int a = r.add(req(R4D_PLAN_ALL, 0, 4), Script{ 2.0 });
    const int e = r.add(req(R4D_PLAN_ONE, 0, 4, R4D_PLAN_EXCLUSIVE), Script{ 2.0 });
    for (int i = 0; i < 10; ++i) r.add(req(R4D_PLAN_ONE, 0, 4), Script{ 1.0 });
    R4DSched& s = r.go();
    CHECK_EQ(r.count(R4D_ROW_OK), 13);
    for (size_t i = 0; i < r.io.spawned.size(); ++i) {
        const int row = r.io.spawned[i].second;
        if (row == u || row == a || row == e) CHECK(r.io.seen_live_at_spawn[i].empty());
    }
    /* And nothing started while one of them ran: each ran from its start to its end alone. */
    for (const int x : { u, a, e }) {
        const double t0 = s.res[(size_t)x].t0, t1 = t0 + s.res[(size_t)x].secs;
        for (const auto& sp : r.io.spawned)
            if (sp.second != x) CHECK(sp.first < t0 || sp.first >= t1);
    }
    CHECK_EQ(s.res[(size_t)u].cards.size(), (size_t)4);
    CHECK_EQ(s.res[(size_t)a].cards.size(), (size_t)4);
    CHECK_EQ(s.res[(size_t)e].cards.size(), (size_t)1);
}

/* An unknown row sees every card, and a card is never shared with it. */
TEST(an_unknown_row_takes_every_card) {
    Run r(4, 2);
    for (int i = 0; i < 3; ++i) r.add(r4d_plan_request(nullptr, 4, false), Script{ 1.0 });
    R4DSched& s = r.go();
    CHECK_EQ(r.count(R4D_ROW_OK), 3);
    CHECK_EQ(r.io.peak_live, 1);
    for (int c = 0; c < 4; ++c) CHECK_EQ(s.peak_used[(size_t)c], 1);
}

TEST(a_one_card_mode_row_is_alone_on_its_card_but_not_the_machine) {
    Run r(2, 2);
    const int x = r.add(req(R4D_PLAN_WORLD, 8, 2, R4D_PLAN_ONE_CARD, true), Script{ 5.0 });
    for (int i = 0; i < 6; ++i) r.add(req(R4D_PLAN_ONE, 0, 2), Script{ 1.0 });
    R4DSched& s = r.go();
    CHECK_EQ(r.count(R4D_ROW_OK), 7);
    const int card = s.res[(size_t)x].cards[0];
    const double t0 = s.res[(size_t)x].t0, t1 = t0 + s.res[(size_t)x].secs;
    bool beside = false;
    for (int k = 0; k < 7; ++k) {
        if (k == x) continue;
        const R4DRowRun& o = s.res[(size_t)k];
        const bool overlap = o.t0 < t1 && o.t0 + o.secs > t0;
        if (overlap) {
            beside = true;
            CHECK(o.cards[0] != card);
        }
    }
    CHECK(beside);  /* the other card kept working */
}

TEST(serial_runs_one_child_at_a_time) {
    Run r(4, 2);
    r.cfg.max_running = 1;
    for (int i = 0; i < 8; ++i) r.add(req(R4D_PLAN_ONE, 0, 4));
    r.add(req(R4D_PLAN_WORLD, 2, 4));
    r.add(r4d_plan_request(nullptr, 4, false));
    R4DSched& s = r.go();
    CHECK_EQ(r.count(R4D_ROW_OK), 10);
    CHECK_EQ(r.io.peak_live, 1);
    CHECK_EQ(s.peak_running, 1);
    /* Still narrowed: the serial pass gives each row its own cards, not every card. */
    CHECK_EQ(s.res[0].cards.size(), (size_t)1);
    CHECK_EQ(s.res[8].cards.size(), (size_t)2);
    CHECK_EQ(s.res[9].cards.size(), (size_t)4);
}

/* Two three-card rows on four cards: while the first runs, the second waits for the multi-card
 * slot and holds the cards it would take, so no one-card row starts on the free card. */
TEST(a_waiting_multi_card_row_holds_its_cards_against_one_card_rows) {
    Run r(4, 2);
    const int w1 = r.add(req(R4D_PLAN_WORLD, 3, 4), Script{ 4.0 });
    const int w2 = r.add(req(R4D_PLAN_WORLD, 3, 4), Script{ 4.0 });
    for (int i = 0; i < 6; ++i) r.add(req(R4D_PLAN_ONE, 0, 4), Script{ 1.0 });
    R4DSched& s = r.go();
    CHECK_EQ(r.count(R4D_ROW_OK), 8);
    const double w2_start = s.res[(size_t)w2].t0;
    CHECK(w2_start > s.res[(size_t)w1].t0);
    for (const auto& sp : r.io.spawned)
        if (sp.second != w1 && sp.second != w2) CHECK(sp.first >= w2_start);
}

/* Listed last, a four-card row is still not left waiting behind a stream of one-card rows. */
TEST(a_wide_row_listed_last_is_not_starved) {
    Run r(4, 2);
    for (int i = 0; i < 30; ++i) r.add(req(R4D_PLAN_ONE, 0, 4), Script{ 2.0 + (i % 3) });
    const int w = r.add(req(R4D_PLAN_WORLD, 4, 4), Script{ 1.0 });
    R4DSched& s = r.go();
    CHECK_EQ(r.count(R4D_ROW_OK), 31);
    CHECK_EQ(r.io.spawned.front().second, w);
    CHECK_EQ(s.res[(size_t)w].cards.size(), (size_t)4);
}

TEST(a_row_that_does_not_fit_is_skipped_without_a_child) {
    Run r(4, 2);
    const int w8 = r.add(req(R4D_PLAN_WORLD, 8, 4));
    r.add(req(R4D_PLAN_ONE, 0, 4));
    R4DSched& s = r.go();
    CHECK_EQ((int)s.res[(size_t)w8].state, (int)R4D_ROW_NOFIT);
    CHECK(s.res[(size_t)w8].why.find("needs 8") != std::string::npos);
    CHECK_EQ(r.io.spawned.size(), (size_t)1);
    CHECK_EQ(r.count(R4D_ROW_OK), 1);
}

/* A request no placement can hold (here a card cap of 0) ends the run instead of waiting. */
TEST(a_request_nothing_can_place_is_reported_not_waited_on) {
    Run r(4, 0);
    r.add(req(R4D_PLAN_ONE, 0, 4));
    R4DRequest bad;
    bad.k = 5;
    r.add(bad);
    R4DSched& s = r.go();
    CHECK_EQ(r.count(R4D_ROW_NOT_RUN), 2);
    CHECK(r.io.spawned.empty());
    CHECK(!s.fault.hit);
}

/* ------------------------------------------------------------------ failure */

TEST(a_failed_spawn_returns_its_cards_at_once) {
    Run r(1, 1);
    Script bad;
    bad.spawn_fails = true;
    const int x = r.add(req(R4D_PLAN_ONE, 0, 1), bad);
    const int w = r.add(r4d_plan_request(nullptr, 1, false), bad);
    for (int i = 0; i < 4; ++i) r.add(req(R4D_PLAN_ONE, 0, 1));
    R4DSched& s = r.go();
    CHECK_EQ((int)s.res[(size_t)x].state, (int)R4D_ROW_SPAWN_FAILED);
    CHECK_EQ((int)s.res[(size_t)w].state, (int)R4D_ROW_SPAWN_FAILED);
    CHECK(s.res[(size_t)x].why.find("posix_spawn") != std::string::npos);
    CHECK_EQ(r.count(R4D_ROW_OK), 4);
    /* The card was free again the same instant: the next row started at time 0. */
    CHECK_EQ(r.io.spawned.front().first, 0.0);
    CHECK_EQ(r.io.peak[0], 1);
    CHECK(!s.fault.hit);
}

TEST(an_interrupted_wait_is_retried) {
    Run r(2, 2);
    r.io.eintr = 5;
    for (int i = 0; i < 6; ++i) r.add(req(R4D_PLAN_ONE, 0, 2));
    R4DSched& s = r.go();
    CHECK_EQ(r.count(R4D_ROW_OK), 6);
    CHECK_EQ(r.io.eintr, 0);
    CHECK(!s.fault.hit);
}

TEST(a_hung_child_is_killed_at_its_deadline_and_stops_the_pass) {
    Run r(4, 2);
    r.cfg.row_timeout = 20;
    Script hang;
    hang.hangs = true;
    const int h = r.add(req(R4D_PLAN_ONE, 0, 4), hang);
    for (int i = 0; i < 40; ++i) r.add(req(R4D_PLAN_ONE, 0, 4), Script{ 15.0 });
    R4DSched& s = r.go();
    REQUIRE(s.fault.hit);
    CHECK_EQ(s.fault.row, h);
    CHECK_EQ(s.fault.pid, s.res[(size_t)h].pid);
    CHECK(s.fault.why.find("no exit after 20 s") != std::string::npos);
    CHECK_EQ((int)s.res[(size_t)h].state, (int)R4D_ROW_FAULT);
    /* Nothing started after the deadline; the rows started at 15 s were let finish inside the
     * grace, after it. */
    for (const auto& sp : r.io.spawned) CHECK(sp.first <= 20.0 + r.cfg.tick);
    int after = 0;
    for (const R4DRowRun& x : s.res)
        if (x.state == R4D_ROW_OK && x.t0 + x.secs > 20.0 + r.cfg.tick) ++after;
    CHECK(after > 0);
    CHECK(r.count(R4D_ROW_NOT_RUN) > 0);
    CHECK_EQ(r.count(R4D_ROW_PENDING) + r.count(R4D_ROW_RUNNING), 0);
    for (const R4DRowRun& x : s.res)
        if (x.state == R4D_ROW_NOT_RUN && x.pid == 0)
            CHECK(x.why.find("NOT RUN: device fault in row 0") != std::string::npos);
    CHECK(r.io.live.empty());
}

/* After a fault the others get the grace period, then SIGKILL; one that ignores even that is
 * given up on, and the run still ends. */
TEST(children_that_outlive_the_grace_are_killed_and_a_stuck_one_is_given_up) {
    Run r(4, 2);
    Script crash;
    crash.secs = 1;
    crash.status = signalled(11);
    Script longer;
    longer.secs = 1000;
    Script stuck;
    stuck.hangs = true;
    stuck.stuck = true;
    const int c = r.add(req(R4D_PLAN_ONE, 0, 4), crash);
    const int l = r.add(req(R4D_PLAN_ONE, 0, 4), longer);
    const int st = r.add(req(R4D_PLAN_ONE, 0, 4), stuck);
    R4DSched& s = r.go();
    REQUIRE(s.fault.hit);
    CHECK_EQ(s.fault.row, c);
    CHECK(s.fault.why.find("signal 11") != std::string::npos);
    CHECK_EQ((int)s.res[(size_t)l].state, (int)R4D_ROW_NOT_RUN);
    CHECK_EQ((int)s.res[(size_t)st].state, (int)R4D_ROW_NOT_RUN);
    CHECK(s.res[(size_t)st].why.find("not reaped") != std::string::npos);
    CHECK_EQ(r.io.killed.size(), (size_t)2);
    /* Grace (30 s) and the kill wait (10 s) after the crash at 1 s. */
    CHECK(r.io.t >= 41.0 && r.io.t < 43.0);
}

TEST(any_device_or_runtime_fault_stops_the_pass) {
    struct Case { const char* what; Script s; const char* expect; };
    Script sig;
    sig.status = signalled(6);
    Script line;
    line.status = exited(0);
    line.out = "  ok    x\nMemory access fault by GPU node-2 (Agent handle: 0x1) on address 0x0.\n";
    Script hsa;
    hsa.status = exited(1);
    hsa.out = "  FAIL  y\nHSA_STATUS_ERROR_OUT_OF_RESOURCES: The runtime failed to allocate\n";
    Script vis;
    vis.status = exited(R4D_CH_VIS);
    Script odd;
    odd.status = exited(127);
    const Case cases[] = {
        { "signal", sig, "signal 6" },
        { "ROCr page fault line", line, "Memory access fault" },
        { "queue allocation", hsa, "OUT_OF_RESOURCES" },
        { "visibility", vis, "outside its mask" },
        { "odd exit", odd, "child exit 127" },
    };
    for (const Case& k : cases) {
        Run r(2, 1);
        Script first = k.s;
        first.secs = 1;
        const int f = r.add(req(R4D_PLAN_ONE, 0, 2), first);
        r.add(req(R4D_PLAN_ONE, 0, 2), Script{ 3.0 });
        for (int i = 0; i < 10; ++i) r.add(req(R4D_PLAN_ONE, 0, 2), Script{ 3.0 });
        R4DSched& s = r.go();
        REQUIRE(s.fault.hit);
        CHECK_EQ(s.fault.row, f);
        CHECK(s.fault.why.find(k.expect) != std::string::npos);
        CHECK_EQ((int)s.res[(size_t)f].state, (int)R4D_ROW_FAULT);
        /* The row beside it finished; the ten behind were never started. */
        CHECK_EQ((int)s.res[1].state, (int)R4D_ROW_OK);
        CHECK_EQ(r.count(R4D_ROW_NOT_RUN), 10);
        CHECK_EQ(r.io.spawned.size(), (size_t)2);
    }
}

namespace {

int g_rc = 0;
int g_calls = 0;
int fake_launch(const void* args, void* stream) { (void)args; (void)stream; ++g_calls; return g_rc; }
int fake_init(const void* p, int n, int rank, int world, void** inst) {
    (void)p; (void)n; (void)rank; (void)world; (void)inst;
    return g_rc;
}

}  // namespace

/* RAD_E_DEVICE from a guarded entry point marks the child, with nothing printed by the case;
 * RAD_E_NOMEM, a refused shape and RAD_OK do not. */
TEST(a_device_status_is_recorded_where_it_is_returned) {
    using L = R4DStatusGuard<int (*)(const void*, void*)>;
    using I = R4DStatusGuard<int (*)(const void*, int, int, int, void**)>;
    r4d_device_fault_reset();
    auto l = L::wrap(7, fake_launch, "gemm_x");
    auto in = I::wrap(7, fake_init, "gemm_x");
    CHECK(l != fake_launch);
    std::string what;
    for (const int rc : { 0, -6, -1, -18 }) {  /* ok, RAD_E_NOMEM, RAD_E_SHAPE, RAD_E_UNSUPPORTED */
        g_rc = rc;
        CHECK_EQ(l(nullptr, nullptr), rc);
        CHECK_EQ(in(nullptr, 0, 0, 1, nullptr), rc);
        CHECK(!r4d_device_fault_seen(&what));
    }
    CHECK_EQ(r4d_child_exit(1, 0, false), (int)R4D_CH_FAIL);  /* a mismatch or OOM stays a FAIL */
    g_rc = kR4DRadEDevice;
    CHECK_EQ(l(nullptr, nullptr), kR4DRadEDevice);
    REQUIRE(r4d_device_fault_seen(&what));
    CHECK_EQ(what, std::string("gemm_x returned RAD_E_DEVICE"));
    CHECK_EQ(r4d_child_exit(0, 0, true), (int)R4D_CH_DEVICE);
    CHECK_EQ(r4d_child_exit(3, 1, true), (int)R4D_CH_DEVICE);
    /* The first fault is the one named. */
    r4d_device_fault_note("later");
    CHECK(r4d_device_fault_seen(&what));
    CHECK_EQ(what, std::string("gemm_x returned RAD_E_DEVICE"));
    r4d_device_fault_reset();
    CHECK(!r4d_device_fault_seen(&what));
    /* Each slot calls its own function; no slot or past the table is left as it was. */
    CHECK(L::wrap(1024, fake_launch, "x") == fake_launch);
    CHECK(L::wrap(3, nullptr, "x") == nullptr);
    CHECK_EQ(g_calls, 5);
}

/* RAD_E_DEVICE is a fault except inside an expected refusal (a case's deliberate invalid call),
 * and there only HEALTHY clears it: libr4d returns it for a refusal (R4D_TRY), and a clean card
 * afterwards does not prove one elsewhere. */
static int g_probe_verdict = R4D_PROBE_HEALTHY;
static int g_probes = 0;
static int fake_probe(std::string* what) {
    ++g_probes;
    if (what) *what = g_probe_verdict == R4D_PROBE_FAULT ? "hipDeviceSynchronize on device 1: "
                                                           "hipErrorIllegalAddress"
                                                         : "hipGetDevice: hipErrorInvalidValue";
    return g_probe_verdict;
}
TEST(a_device_status_is_cleared_only_in_an_expected_refusal_on_healthy_cards) {
    using L = R4DStatusGuard<int (*)(const void*, void*)>;
    auto l = L::wrap(9, fake_launch, "gemm_mxfp4a8_decode");
    std::string what;
    r4d_device_fault_reset();
    r4d_device_probe() = fake_probe;
    g_probes = 0;
    g_probe_verdict = R4D_PROBE_HEALTHY;
    g_rc = kR4DRadEDevice;
    /* Outside a refusal scope: a fault, healthy cards or not, and the probe is not asked. */
    CHECK_EQ(l(nullptr, nullptr), kR4DRadEDevice);
    CHECK_EQ(g_probes, 0);
    REQUIRE(r4d_device_fault_seen(&what));
    CHECK_EQ(what, std::string("gemm_mxfp4a8_decode returned RAD_E_DEVICE"));
    r4d_device_fault_reset();
    /* Inside one, healthy: the case's own result. Other statuses never probe. */
    {
        R4DExpectRefusal scope;
        CHECK_EQ(l(nullptr, nullptr), kR4DRadEDevice);
        CHECK_EQ(g_probes, 1);
        CHECK(!r4d_device_fault_seen(&what));
        for (const int rc : { 0, -6, -1, -18 }) {
            g_rc = rc;
            CHECK_EQ(l(nullptr, nullptr), rc);
        }
        CHECK_EQ(g_probes, 1);
        g_rc = kR4DRadEDevice;
    }
    CHECK_EQ(r4d_refusal_depth(), 0);
    /* The scope has closed: strict again. */
    CHECK_EQ(l(nullptr, nullptr), kR4DRadEDevice);
    CHECK_EQ(g_probes, 1);
    CHECK(r4d_device_fault_seen(nullptr));
    r4d_device_fault_reset();
    /* The scope is the thread's own: a rank thread beside it stays strict. */
    {
        R4DExpectRefusal scope;
        bool other = false;
        std::thread t([&] { l(nullptr, nullptr); other = r4d_refusal_depth() == 0; });
        t.join();
        CHECK(other);
        CHECK(r4d_device_fault_seen(nullptr));
    }
    r4d_device_fault_reset();
    /* FAULT and UNKNOWN inside a refusal are faults, named with what the probe found. */
    {
        R4DExpectRefusal scope;
        g_probe_verdict = R4D_PROBE_FAULT;
        CHECK_EQ(l(nullptr, nullptr), kR4DRadEDevice);
        REQUIRE(r4d_device_fault_seen(&what));
        CHECK_EQ(what, std::string("gemm_mxfp4a8_decode returned RAD_E_DEVICE in an expected "
                                   "refusal, then the probe found a fault: hipDeviceSynchronize "
                                   "on device 1: hipErrorIllegalAddress"));
        r4d_device_fault_reset();
        g_probe_verdict = R4D_PROBE_UNKNOWN;
        CHECK_EQ(l(nullptr, nullptr), kR4DRadEDevice);
        REQUIRE(r4d_device_fault_seen(&what));
        CHECK(what.find("no proof of health: hipGetDevice") != std::string::npos);
        r4d_device_fault_reset();
        /* No probe installed: fail closed. */
        r4d_device_probe() = nullptr;
        CHECK(r4d_device_status_faulted("x", &what));
        CHECK_EQ(what, std::string("x returned RAD_E_DEVICE in an expected refusal, with no "
                                   "device probe"));
    }
    CHECK_EQ(r4d_child_exit(0, 0, true), (int)R4D_CH_DEVICE);
    g_probe_verdict = R4D_PROBE_HEALTHY;
    r4d_device_fault_reset();
}

/* r4d_probe_devices over a fake runtime: each call's failure, by kind. 0 is success; 700 is a
 * device-class error (illegal address), 1 an ordinary one (invalid value). */
struct FakeHip {
    int get_rc = 0, cur = 1, count_rc = 0, n = 2, set_rc = 0, set_fail_at = -1, sync_rc = 0,
        sync_fail_at = -1, peek_rc = 0, restore_rc = 0;
    std::vector<int> sets, syncs;
    int now = -1;
};
static FakeHip g_hip;
static const R4DProbeApi kFakeHip = {
    [](int* d) { *d = g_hip.get_rc ? -1 : g_hip.cur; return g_hip.get_rc; },
    [](int* n) { *n = g_hip.n; return g_hip.count_rc; },
    [](int d) {
        const bool restore = g_hip.sets.size() >= (size_t)std::max(g_hip.n, 0) && d == g_hip.cur;
        g_hip.sets.push_back(d);
        if (restore && g_hip.restore_rc) return g_hip.restore_rc;
        if (d == g_hip.set_fail_at) return g_hip.set_rc;
        g_hip.now = d;
        return 0;
    },
    [] { g_hip.syncs.push_back(g_hip.now); return g_hip.now == g_hip.sync_fail_at ? g_hip.sync_rc : 0; },
    [] { return g_hip.peek_rc; },
    [](int e) { return e == 700; },
    [](int e) { return e == 700 ? "hipErrorIllegalAddress" : e == 1 ? "hipErrorInvalidValue" : "?"; },
};
static int probe_with(const FakeHip& h, std::string* what) {
    g_hip = h;
    return r4d_probe_devices(kFakeHip, what);
}
TEST(the_probe_is_healthy_only_when_every_call_succeeded) {
    std::string what;
    FakeHip h;
    /* Every card synchronised, the thread's device put back. */
    CHECK_EQ(probe_with(h, &what), (int)R4D_PROBE_HEALTHY);
    CHECK(g_hip.syncs == std::vector<int>({ 0, 1 }));
    REQUIRE(!g_hip.sets.empty());
    CHECK_EQ(g_hip.sets.back(), 1);
    { FakeHip x = h; x.get_rc = 1;
      CHECK_EQ(probe_with(x, &what), (int)R4D_PROBE_UNKNOWN);
      CHECK_EQ(what, std::string("hipGetDevice: hipErrorInvalidValue")); }
    { FakeHip x = h; x.count_rc = 1;
      CHECK_EQ(probe_with(x, &what), (int)R4D_PROBE_UNKNOWN);
      CHECK(g_hip.syncs.empty()); }
    { FakeHip x = h; x.n = 0;
      CHECK_EQ(probe_with(x, &what), (int)R4D_PROBE_UNKNOWN);
      CHECK_EQ(what, std::string("hipGetDeviceCount: no device to check")); }
    { FakeHip x = h; x.set_fail_at = 0; x.set_rc = 1;  /* card 0 not selected: not checked */
      CHECK_EQ(probe_with(x, &what), (int)R4D_PROBE_UNKNOWN);
      CHECK_EQ(what, std::string("hipSetDevice on device 0: hipErrorInvalidValue")); }
    { FakeHip x = h; x.set_fail_at = 0; x.set_rc = 700;
      CHECK_EQ(probe_with(x, &what), (int)R4D_PROBE_FAULT); }
    { FakeHip x = h; x.sync_fail_at = 1; x.sync_rc = 1;  /* an unlisted sync error proves nothing */
      CHECK_EQ(probe_with(x, &what), (int)R4D_PROBE_UNKNOWN);
      CHECK_EQ(what, std::string("hipDeviceSynchronize on device 1: hipErrorInvalidValue")); }
    { FakeHip x = h; x.sync_fail_at = 0; x.sync_rc = 700;  /* a fault stops the loop */
      CHECK_EQ(probe_with(x, &what), (int)R4D_PROBE_FAULT);
      CHECK(g_hip.syncs == std::vector<int>({ 0 }));
      CHECK_EQ(g_hip.sets.back(), 1);  /* and the device is still put back */ }
    { FakeHip x = h; x.peek_rc = 700;
      CHECK_EQ(probe_with(x, &what), (int)R4D_PROBE_FAULT);
      CHECK_EQ(what, std::string("hipPeekAtLastError (this thread): hipErrorIllegalAddress")); }
    { FakeHip x = h; x.peek_rc = 1;
      CHECK_EQ(probe_with(x, &what), (int)R4D_PROBE_UNKNOWN); }
    { FakeHip x = h; x.restore_rc = 1;
      CHECK_EQ(probe_with(x, &what), (int)R4D_PROBE_UNKNOWN);
      CHECK_EQ(what, std::string("hipSetDevice (restore) on device 1: hipErrorInvalidValue")); }
    /* FAULT outranks an earlier UNKNOWN, and names the call that found it. */
    { FakeHip x = h; x.set_fail_at = 0; x.set_rc = 1; x.sync_fail_at = 1; x.sync_rc = 700;
      CHECK_EQ(probe_with(x, &what), (int)R4D_PROBE_FAULT);
      CHECK_EQ(what, std::string("hipDeviceSynchronize on device 1: hipErrorIllegalAddress")); }
}

/* The parent's side: exit 4 with nothing a pattern would catch is a fault and stops the pass;
 * an out-of-memory FAIL is retried, not a fault. */
TEST(a_device_exit_status_stops_the_pass_and_oom_does_not) {
    {
        Run r(2, 1);
        Script dev;
        dev.status = exited(R4D_CH_DEVICE);
        dev.out = "  FAIL  moe_gather, a column a thread -- rc=-15\n";
        const int f = r.add(req(R4D_PLAN_ONE, 0, 2), dev);
        for (int i = 0; i < 6; ++i) r.add(req(R4D_PLAN_ONE, 0, 2), Script{ 3.0 });
        R4DSched& s = r.go();
        REQUIRE(s.fault.hit);
        CHECK_EQ(s.fault.row, f);
        CHECK(s.fault.why.find("device or runtime error") != std::string::npos);
        CHECK_EQ((int)s.res[(size_t)f].state, (int)R4D_ROW_FAULT);
        CHECK(r.count(R4D_ROW_NOT_RUN) >= 4);
    }
    {
        Run r(2, 1);
        Script oom;
        oom.status = exited(R4D_CH_FAIL);
        oom.out = "  FAIL  hipMalloc at r4d_selftest.cpp:9: out of memory\n  FAIL  x -- rc=-6\n";
        const int f = r.add(req(R4D_PLAN_ONE, 0, 2), oom);
        for (int i = 0; i < 6; ++i) r.add(req(R4D_PLAN_ONE, 0, 2));
        R4DSched& s = r.go();
        CHECK(!s.fault.hit);
        CHECK_EQ((int)s.res[(size_t)f].state, (int)R4D_ROW_FAIL);
        CHECK_EQ(r.count(R4D_ROW_OK), 6);
    }
}

/* An ordinary FAIL is not a fault: the pass goes on, and the row can be run again alone. */
TEST(an_ordinary_failure_does_not_stop_the_pass) {
    Run r(2, 2);
    Script fail;
    fail.status = exited(1);
    fail.out = "  FAIL  z -- 3 elements differ\n";
    const int f = r.add(req(R4D_PLAN_ONE, 0, 2), fail);
    for (int i = 0; i < 5; ++i) r.add(req(R4D_PLAN_ONE, 0, 2));
    Script skip;
    skip.status = exited(2);
    const int k = r.add(req(R4D_PLAN_ONE, 0, 2), skip);
    R4DSched& s = r.go();
    CHECK(!s.fault.hit);
    CHECK_EQ((int)s.res[(size_t)f].state, (int)R4D_ROW_FAIL);
    CHECK_EQ(s.res[(size_t)f].out, fail.out);  /* its output is kept for the report */
    CHECK_EQ((int)s.res[(size_t)k].state, (int)R4D_ROW_SKIP);
    CHECK_EQ(r.count(R4D_ROW_OK), 5);
}

/* A child that prints a fault line and stays alive: admissions stop when the line appears, not
 * at its exit or deadline, and it is killed after the grace period. */
TEST(a_fault_line_from_a_live_child_stops_admissions_at_once) {
    Run r(4, 1);
    r.cfg.row_timeout = 600;
    r.cfg.abort_grace = 5;
    r.cfg.kill_wait = 2;
    Script f;
    f.hangs = true;
    f.print_at = 2.0;
    f.out = "  ok    first check\nMemory access fault by GPU node-2 (Agent handle: 0x1) on address 0x0.\n";
    const int x = r.add(req(R4D_PLAN_ONE, 0, 4), f);
    for (int i = 0; i < 30; ++i) r.add(req(R4D_PLAN_ONE, 0, 4), Script{ 0.75 });
    R4DSched& s = r.go();
    REQUIRE(s.fault.hit);
    CHECK_EQ(s.fault.row, x);
    CHECK(s.fault.why.find("Memory access fault") != std::string::npos);
    CHECK_EQ((int)s.res[(size_t)x].state, (int)R4D_ROW_FAULT);
    CHECK_EQ(s.res[(size_t)x].out, f.out);  /* kept for the report */
    /* Other cards' rows kept starting until the line appeared, and none after. */
    double last = 0;
    for (const auto& sp : r.io.spawned) last = std::max(last, sp.first);
    CHECK(last >= 1.0);
    CHECK(last <= 2.0);
    CHECK(r.count(R4D_ROW_NOT_RUN) > 0);
    /* Killed after the grace, not at the 600 s deadline; the run ended soon after. */
    CHECK_EQ(r.io.killed.size(), (size_t)1);
    CHECK(r.io.t < 2.0 + 5.0 + 2.0 + 1.0);
}

/* A ONE row that fails on card 2 is retried on card 2, not on the idle card 0 the chooser would
 * pick; a WORLD row keeps its cards and their order; a failed spawn is placed afresh. */
TEST(a_retry_runs_on_the_cards_the_failed_run_had) {
    Run r(4, 1);
    for (int i = 0; i < 2; ++i) r.add(req(R4D_PLAN_ONE, 0, 4), Script{ 1.0 });
    Script fail;
    fail.status = exited(1);
    const int f = r.add(req(R4D_PLAN_ONE, 0, 4), fail);
    R4DSched& s = r.go();
    REQUIRE_EQ((int)s.res[(size_t)f].state, (int)R4D_ROW_FAIL);
    REQUIRE_EQ(s.res[(size_t)f].cards.size(), (size_t)1);
    CHECK_EQ(s.res[(size_t)f].cards[0], 2);

    /* The serial retry pass, as the selftest runs it. */
    R4DSchedConfig lone = r.cfg;
    lone.max_running = 1;
    FakeIO io(4);
    std::vector<R4DRequest> again = r.reqs;
    again[(size_t)f] = r4d_retry_request(r.reqs[(size_t)f], s.res[(size_t)f]);
    R4DSched s2(lone, &io);
    s2.run({ f }, again, [](int) {}, [](const std::string&) {});
    CHECK_EQ((int)s2.res[(size_t)f].state, (int)R4D_ROW_OK);
    REQUIRE_EQ(s2.res[(size_t)f].cards.size(), (size_t)1);
    CHECK_EQ(s2.res[(size_t)f].cards[0], 2);

    /* A WORLD(2) pin keeps its order; a spawn failure keeps none. */
    R4DRowRun w;
    w.state = R4D_ROW_FAIL;
    w.cards = { 3, 1 };
    const R4DRequest wq = r4d_retry_request(req(R4D_PLAN_WORLD, 2, 4), w);
    REQUIRE_EQ(wq.pin.size(), (size_t)2);
    FakeIO io2(4);
    R4DSched s3(lone, &io2);
    std::vector<R4DRequest> one = { wq };
    s3.run({ 0 }, one, [](int) {}, [](const std::string&) {});
    REQUIRE_EQ(s3.res[0].cards.size(), (size_t)2);
    CHECK_EQ(s3.res[0].cards[0], 3);
    CHECK_EQ(s3.res[0].cards[1], 1);
    R4DRowRun sf;
    sf.state = R4D_ROW_SPAWN_FAILED;
    sf.cards = { 2 };
    CHECK(r4d_retry_request(req(R4D_PLAN_ONE, 0, 4), sf).pin.empty());
    /* A pin naming a card the run does not have is never placed, and is said. */
    R4DRequest bad = req(R4D_PLAN_ONE, 0, 4);
    bad.pin = { 7 };
    FakeIO io3(4);
    R4DSched s4(lone, &io3);
    std::vector<R4DRequest> b = { bad };
    s4.run({ 0 }, b, [](int) {}, [](const std::string&) {});
    CHECK_EQ((int)s4.res[0].state, (int)R4D_ROW_NOT_RUN);
    CHECK(io3.spawned.empty());
}

/* ------------------------------------------------------------------ the queue monitor */

TEST(the_monitor_stops_the_pass_over_its_limit) {
    Run r(4, 2);
    r.cfg.monitor = true;
    r.cfg.sdma_budget.assign(4, 8);
    r.cfg.xgmi_budget.assign(4, 0);
    r.io.spike_at = 3.0;
    r.io.spike = 9;
    for (int i = 0; i < 40; ++i) r.add(req(R4D_PLAN_ONE, 0, 4), Script{ 2.0 });
    R4DSched& s = r.go();
    REQUIRE(s.fault.hit);
    CHECK(s.fault.why.find("card 0 holds 9 live SDMA queues") != std::string::npos);
    REQUIRE_EQ(s.fault.cards.size(), (size_t)1);
    CHECK_EQ(s.fault.cards[0], 0);
    for (const auto& sp : r.io.spawned) CHECK(sp.first <= 3.0);
    CHECK(r.count(R4D_ROW_NOT_RUN) > 0);
    CHECK_EQ(s.peak_queues[0][1], 9);
}

TEST(the_monitor_records_peaks_within_its_limit) {
    Run r(4, 2);
    r.cfg.monitor = true;
    r.cfg.sdma_budget.assign(4, 8);
    r.cfg.xgmi_budget.assign(4, 0);
    r.io.parent_sdma = 1;
    for (int i = 0; i < 16; ++i) r.add(req(R4D_PLAN_ONE, 0, 4), Script{ 2.0 });
    R4DSched& s = r.go();
    CHECK(!s.fault.hit);
    CHECK_EQ(r.count(R4D_ROW_OK), 16);
    for (int c = 0; c < 4; ++c) {
        CHECK_EQ(s.peak_queues[(size_t)c][1], 1 + 2 * 2);  /* the parent and two children */
        CHECK_EQ(s.peak_queues[(size_t)c][0], 2);
    }
    CHECK(r.io.samples > 0);
}

/* An unreadable sample is not zero: the rest of the pass runs one child at a time. */
TEST(an_unreadable_monitor_serialises_the_rest) {
    Run r(4, 2);
    r.cfg.monitor = true;
    r.io.sample_fails = true;
    for (int i = 0; i < 12; ++i) r.add(req(R4D_PLAN_ONE, 0, 4), Script{ 2.0 });
    R4DSched& s = r.go();
    CHECK(!s.fault.hit);
    CHECK_EQ(r.count(R4D_ROW_OK), 12);
    REQUIRE(!r.log.empty());
    CHECK(r.log[0].find("one child at a time") != std::string::npos);
    /* The first sample is taken before any child: one at a time from the very first spawn. */
    CHECK_EQ(s.peak_running, 1);
    CHECK_EQ(r.io.peak_live, 1);
    for (size_t i = 0; i < r.io.spawned.size(); ++i) CHECK(r.io.seen_live_at_spawn[i].empty());
    CHECK_EQ(r.io.samples, 1);  /* and it is not read again once it has proved unreadable */
}

/* Over the limit before anything starts (another process holds the queues): no child at all. */
TEST(a_card_over_the_limit_before_the_first_spawn_starts_nothing) {
    Run r(4, 2);
    r.cfg.monitor = true;
    r.cfg.sdma_budget.assign(4, 8);
    r.cfg.xgmi_budget.assign(4, 0);
    r.io.spike_at = 0;
    r.io.spike = 12;
    for (int i = 0; i < 6; ++i) r.add(req(R4D_PLAN_ONE, 0, 4));
    R4DSched& s = r.go();
    REQUIRE(s.fault.hit);
    CHECK_EQ(s.fault.row, -1);
    CHECK(s.fault.why.find("card 0 holds 12 live SDMA queues") != std::string::npos);
    CHECK(r.io.spawned.empty());
    CHECK_EQ(r.count(R4D_ROW_NOT_RUN), 6);
}

/* ------------------------------------------------------------------ visibility */

TEST(inherited_filters_are_checked_and_an_empty_one_stays_empty) {
    R4DVisEnv v = r4d_vis_check_env(nullptr, nullptr, nullptr, nullptr);
    CHECK(!v.empty && !v.malformed);
    v = r4d_vis_check_env("0,2", nullptr, "GPU-f40ab8ec1cc96f1e,1", nullptr);
    CHECK(!v.empty && !v.malformed);
    v = r4d_vis_check_env("", nullptr, nullptr, nullptr);
    CHECK(v.empty);
    CHECK(!v.malformed);
    v = r4d_vis_check_env(nullptr, nullptr, "", nullptr);
    CHECK(v.empty);
    for (const char* bad : { "0,,1", "0,", ",0", "a", "-1", "0 1", "GPU-", "GPU-xyz", "1,1",
                             "GPU-AB,gpu-ab", "99999" }) {
        v = r4d_vis_check_env(nullptr, nullptr, bad, nullptr);
        CHECK(v.malformed);
        CHECK(v.why.find("ROCR_VISIBLE_DEVICES") != std::string::npos);
    }
    CHECK(r4d_vis_check_env(nullptr, "0,0", nullptr, nullptr).malformed);
    CHECK(r4d_vis_check_env(nullptr, nullptr, nullptr, "x").malformed);
}

namespace {

R4DKfdTopology topo4() {
    R4DKfdTopology t;
    t.known = true;
    const struct { uint32_t id; const char* bdf; uint64_t u; } n[] = {
        { 23810, "0000:43:00.0", 0xf40ab8ec1cc96f1eULL }, { 3701, "0000:46:00.0", 0x783d84d57b40d60cULL },
        { 33599, "0000:23:00.0", 0x8c12340f4375d7d7ULL }, { 44339, "0000:03:00.0", 0xe5add3c57998466fULL },
    };
    for (const auto& x : n) {
        R4DKfdNode g;
        g.gpu_id = x.id;
        g.bdf = x.bdf;
        g.unique_id = x.u;
        g.sdma_engines = 2;
        g.sdma_xgmi_engines = 0;
        g.sdma_queues_per_engine = 6;
        g.cp_queues = 4;
        t.gpus.push_back(g);
    }
    return t;
}

}  // namespace

namespace {

R4DHipProbe probe4() {
    R4DHipProbe p;
    p.count = 4;
    const char* bus[] = { "0000:03:00.0", "0000:23:00.0", "0000:43:00.0", "0000:46:00.0" };
    for (int d = 0; d < 4; ++d) {
        R4DHipProbe::Dev v;
        v.ordinal = d;
        v.arch = "gfx1201";
        v.bus = bus[d];
        v.uuid = "e5add3c57998466f";
        p.devs.push_back(v);
    }
    return p;
}

}  // namespace

TEST(discovery_fails_closed_on_any_error_but_no_device) {
    std::vector<R4DHipCard> cards;
    std::string why;
    CHECK_EQ((int)r4d_hip_discover(probe4(), &cards, &why), (int)R4D_DISC_OK);
    CHECK_EQ(cards.size(), (size_t)4);
    /* The count query failed for another reason than "no device": not a skip. */
    R4DHipProbe p;
    p.count_err = "hipErrorNotInitialized (initialization error)";
    CHECK_EQ((int)r4d_hip_discover(p, &cards, &why), (int)R4D_DISC_ERROR);
    CHECK(why.find("hipGetDeviceCount") != std::string::npos);
    /* hipErrorNoDevice, or a count of 0: the rows skip. */
    p.count_no_device = true;
    CHECK_EQ((int)r4d_hip_discover(p, &cards, &why), (int)R4D_DISC_NONE);
    R4DHipProbe z;
    CHECK_EQ((int)r4d_hip_discover(z, &cards, &why), (int)R4D_DISC_NONE);
    /* One card's properties failed: the run fails naming the call and the ordinal, rather than
     * running on three cards. */
    R4DHipProbe q = probe4();
    q.devs[2].props_err = "hipErrorInvalidDevice (invalid device ordinal)";
    q.devs[2].arch.clear();
    CHECK_EQ((int)r4d_hip_discover(q, &cards, &why), (int)R4D_DISC_ERROR);
    CHECK(why.find("hipGetDeviceProperties(device 2)") != std::string::npos);
    CHECK(cards.empty());
    q = probe4();
    q.devs[1].bus_err = "hipErrorUnknown";
    CHECK_EQ((int)r4d_hip_discover(q, &cards, &why), (int)R4D_DISC_ERROR);
    CHECK(why.find("hipDeviceGetPCIBusId(device 1)") != std::string::npos);
    q = probe4();
    q.devs[3].uuid_err = "hipErrorNotSupported";
    CHECK_EQ((int)r4d_hip_discover(q, &cards, &why), (int)R4D_DISC_ERROR);
    CHECK(why.find("hipDeviceGetUuid(device 3)") != std::string::npos);
    /* Fewer devices queried than counted. */
    q = probe4();
    q.devs.pop_back();
    CHECK_EQ((int)r4d_hip_discover(q, &cards, &why), (int)R4D_DISC_ERROR);
    /* An unsupported arch is left out: an integrated GPU beside the cards, or only it. */
    q = probe4();
    q.devs[0].arch = "gfx1151";
    q.devs[0].bus_err = "never asked";
    CHECK_EQ((int)r4d_hip_discover(q, &cards, &why), (int)R4D_DISC_OK);
    CHECK_EQ(cards.size(), (size_t)3);
    CHECK_EQ(cards[0].ordinal, 1);
    R4DHipProbe igpu;
    igpu.count = 1;
    R4DHipProbe::Dev v;
    v.ordinal = 0;
    v.arch = "gfx1151";
    igpu.devs.push_back(v);
    CHECK_EQ((int)r4d_hip_discover(igpu, &cards, &why), (int)R4D_DISC_NONE);
    CHECK(why.find("no gfx1200/gfx1201") != std::string::npos);
    /* An id HIP gives that is not hex is not used (the KFD's stands alone), and is no error. */
    q = probe4();
    q.devs[0].uuid = std::string("\x01\x02 not hex at all", 16);
    CHECK_EQ((int)r4d_hip_discover(q, &cards, &why), (int)R4D_DISC_OK);
    CHECK(cards[0].uuid.empty());
    CHECK_EQ(cards[1].uuid, std::string("e5add3c57998466f"));
}

TEST(each_card_maps_to_one_address_and_one_id) {
    /* HIP's order is bus order; the topology's is not. */
    const std::vector<R4DHipCard> hip = { { 0, "0000:03:00.0", "e5add3c57998466f" },
                                          { 1, "0000:23:00.0", "" },
                                          { 2, "0000:43:00.0", "F40AB8EC1CC96F1E" },
                                          { 3, "46:00.0", "" } };
    const R4DVisMap m = r4d_vis_map(hip, topo4());
    REQUIRE(m.known);
    CHECK(m.capacity_known);
    REQUIRE_EQ(m.cards.size(), (size_t)4);
    CHECK_EQ(m.cards[0].gpu_id, (uint32_t)44339);
    CHECK_EQ(m.cards[0].uuid, std::string("GPU-e5add3c57998466f"));
    /* HIP's spelling is kept (it is ROCr's); the KFD's only checks it. */
    CHECK_EQ(m.cards[2].uuid, std::string("GPU-F40AB8EC1CC96F1E"));
    CHECK_EQ(m.cards[1].uuid, std::string("GPU-8c12340f4375d7d7"));
    CHECK_EQ(m.cards[3].bdf, std::string("0000:46:00.0"));
    CHECK_EQ(m.cards[3].gpu_id, (uint32_t)3701);
    CHECK_EQ(m.cards[1].sdma, 12LL);
    CHECK_EQ(m.cards[1].sdma_xgmi, 0LL);
}

TEST(an_ambiguous_or_unmatched_card_is_unknown_visibility) {
    /* Two HIP devices at one address. */
    CHECK(!r4d_vis_map(std::vector<R4DHipCard>{ { 0, "0000:03:00.0", "" }, { 1, "0000:03:00.0", "" } },
                       topo4()).known);
    /* A bus id that is not one. */
    CHECK(!r4d_vis_map(std::vector<R4DHipCard>{ { 0, "pci-3", "" } }, topo4()).known);
    /* HIP and the KFD disagree on the id. */
    const R4DVisMap d = r4d_vis_map(std::vector<R4DHipCard>{ { 0, "0000:03:00.0", "0000000000000001" } }, topo4());
    CHECK(!d.known);
    CHECK(d.why.find("HIP names it") != std::string::npos);
    /* A card the topology does not list. */
    CHECK(!r4d_vis_map(std::vector<R4DHipCard>{ { 0, "0001:03:00.0", "" } }, topo4()).known);
    /* No topology and no id from HIP: nothing to narrow a child to. */
    R4DKfdTopology none;
    none.why = "no KFD";
    const R4DVisMap n = r4d_vis_map(std::vector<R4DHipCard>{ { 0, "0000:03:00.0", "" } }, none);
    CHECK(!n.known);
    /* Two cards with one id. */
    R4DKfdTopology t = topo4();
    t.gpus[1].unique_id = t.gpus[0].unique_id;
    CHECK(!r4d_vis_map(std::vector<R4DHipCard>{ { 0, "0000:43:00.0", "" }, { 1, "0000:46:00.0", "" } }, t).known);
}

/* Without the KFD topology the cards can still be narrowed by HIP's ids, but the capacity is
 * unknown (the selftest then runs one child at a time). */
TEST(an_unknown_topology_leaves_visibility_but_not_capacity) {
    R4DKfdTopology none;
    none.why = "nodes: No such file or directory";
    const R4DVisMap m = r4d_vis_map(std::vector<R4DHipCard>{ { 0, "0000:03:00.0", "e5add3c57998466f" } }, none);
    CHECK(m.known);
    CHECK(!m.capacity_known);
    CHECK(m.capacity_why.find("No such file") != std::string::npos);
    CHECK_EQ(m.cards[0].uuid, std::string("GPU-e5add3c57998466f"));
    CHECK_EQ(m.cards[0].gpu_id, (uint32_t)0);
}

TEST(a_child_sees_exactly_its_cards_and_nothing_inherited_widens_it) {
    const char* env[] = { "PATH=/usr/bin", "HIP_VISIBLE_DEVICES=0,1,2,3", "CUDA_VISIBLE_DEVICES=1",
                          "ROCR_VISIBLE_DEVICES=GPU-aaaa,GPU-bbbb", "GPU_DEVICE_ORDINAL=0",
                          "R4D_SELFTEST_CARDS=old", "HOME=/x", nullptr };
    const std::vector<std::string> e =
        r4d_vis_child_env(env, { "GPU-e5add3c57998466f", "GPU-8c12340f4375d7d7" },
                          { "0000:03:00.0", "0000:23:00.0" });
    int rocr = 0;
    for (const std::string& v : e) {
        CHECK(v.rfind("HIP_VISIBLE_DEVICES=", 0) != 0);
        CHECK(v.rfind("CUDA_VISIBLE_DEVICES=", 0) != 0);
        CHECK(v.rfind("GPU_DEVICE_ORDINAL=", 0) != 0);
        if (v.rfind("ROCR_VISIBLE_DEVICES=", 0) == 0) {
            ++rocr;
            CHECK_EQ(v, std::string("ROCR_VISIBLE_DEVICES=GPU-e5add3c57998466f,GPU-8c12340f4375d7d7"));
        }
        if (v.rfind("R4D_SELFTEST_CARDS=", 0) == 0)
            CHECK_EQ(v, std::string("R4D_SELFTEST_CARDS=0000:03:00.0,0000:23:00.0"));
    }
    CHECK_EQ(rocr, 1);
    CHECK_EQ(e.size(), (size_t)5);
    CHECK_EQ(e.back(), "R4D_SELFTEST_PARENT=" + std::to_string((long)getpid()));
}

TEST(the_child_checks_what_it_was_given) {
    std::string why;
    CHECK(r4d_vis_child_ok("0000:03:00.0", { "0000:03:00.0" }, &why));
    CHECK(r4d_vis_child_ok("0000:03:00.0,0000:23:00.0", { "0000:03:00.0", "0000:23:00.0" }, &why));
    /* HIP's bus id spelling, upper case, is the same card. */
    CHECK(r4d_vis_child_ok("0000:4a:00.0", { "0000:4A:00.0" }, &why));
    CHECK(!r4d_vis_child_ok("0000:03:00.0", { "0000:03:00.0", "0000:23:00.0" }, &why));
    CHECK(why.find("sees 0000:03:00.0,0000:23:00.0") != std::string::npos);
    CHECK(!r4d_vis_child_ok("0000:03:00.0", {}, &why));
    CHECK(why.find("no card") != std::string::npos);
    CHECK(!r4d_vis_child_ok("0000:03:00.0,0000:23:00.0", { "0000:23:00.0", "0000:03:00.0" }, &why));
}

TEST(fault_lines_are_found_and_ordinary_output_is_not_one) {
    CHECK(r4d_fault_line("  ok    a\n  FAIL  b -- 3 differ\n  skip  c -- no peer\n").empty());
    CHECK(r4d_fault_line("  FAIL  hipMemcpy at r4d_selftest.cpp:9: out of memory\n").empty());
    CHECK_EQ(r4d_fault_line("x\n  FAIL  hipMemcpy at r4d_selftest.cpp:9: an illegal memory access was encountered\ny\n"),
             std::string("  FAIL  hipMemcpy at r4d_selftest.cpp:9: an illegal memory access was encountered"));
    CHECK(!r4d_fault_line("Memory access fault by GPU node-1").empty());
    CHECK(!r4d_fault_line("HSA_STATUS_ERROR_EXCEPTION: An HSAIL operation resulted in a hardware exception.").empty());
}

/* ------------------------------------------------------------------ the real spawner
 *
 * R4DProcessIO with /bin/sh children: real posix_spawn, memfd output, waitpid and SIGKILL, and no
 * card (the children run shell, never HIP). */

namespace {

std::vector<R4DVisCard> two_cards() {
    std::vector<R4DVisCard> v(2);
    v[0].bdf = "0000:03:00.0";
    v[0].uuid = "GPU-e5add3c57998466f";
    v[0].gpu_id = 44339;
    v[1].bdf = "0000:23:00.0";
    v[1].uuid = "GPU-8c12340f4375d7d7";
    v[1].gpu_id = 33599;
    return v;
}

struct Shell {
    R4DSchedConfig cfg;
    R4DProcessIO io;
    std::vector<std::string> scripts;
    std::vector<R4DRequest> reqs;
    std::vector<std::string> log;
    R4DSched* s = nullptr;
    Shell() {
        cfg.cards = 2;
        cfg.jobs = 2;
        cfg.tick = 0.01;
        cfg.row_timeout = 20;
        cfg.abort_grace = 0.5;
        cfg.kill_wait = 2;
        io.cards = two_cards();
        io.argv = [this](int k) {
            if (scripts[(size_t)k] == "@missing") return std::vector<std::string>{ "/nonexistent/r4d_selftest" };
            return std::vector<std::string>{ "/bin/sh", "-c", scripts[(size_t)k] };
        };
    }
    ~Shell() { delete s; }
    int add(const R4DRequest& q, const std::string& sh) {
        reqs.push_back(q);
        scripts.push_back(sh);
        return (int)reqs.size() - 1;
    }
    R4DSched& go() {
        std::vector<int> rows;
        for (int i = 0; i < (int)reqs.size(); ++i) rows.push_back(i);
        s = new R4DSched(cfg, &io);
        s->run(rows, reqs, [](int) {}, [this](const std::string& l) { log.push_back(l); });
        return *s;
    }
};

}  // namespace

TEST(real_children_are_narrowed_and_their_output_and_codes_kept) {
    /* What the parent was started with must not reach the child. */
    setenv("HIP_VISIBLE_DEVICES", "0,1,2,3", 1);
    setenv("CUDA_VISIBLE_DEVICES", "3", 1);
    Shell sh;
    const char* show = "echo \"rocr=$ROCR_VISIBLE_DEVICES cards=$R4D_SELFTEST_CARDS "
                       "hip=${HIP_VISIBLE_DEVICES-unset} cuda=${CUDA_VISIBLE_DEVICES-unset}\"";
    const int a = sh.add(req(R4D_PLAN_ONE, 0, 2), std::string(show) + "; exit 0");
    const int w = sh.add(req(R4D_PLAN_WORLD, 2, 2), std::string(show) + "; exit 2");
    const int f = sh.add(req(R4D_PLAN_ONE, 0, 2), "echo '  FAIL  x -- differs' >&2; exit 1");
    R4DSched& s = sh.go();
    unsetenv("HIP_VISIBLE_DEVICES");
    unsetenv("CUDA_VISIBLE_DEVICES");
    CHECK(!s.fault.hit);
    CHECK_EQ((int)s.res[(size_t)a].state, (int)R4D_ROW_OK);
    CHECK_EQ((int)s.res[(size_t)w].state, (int)R4D_ROW_SKIP);
    CHECK_EQ((int)s.res[(size_t)f].state, (int)R4D_ROW_FAIL);
    /* The two-card row ran first, so the one-card row had card 0 to itself. */
    CHECK_EQ(s.res[(size_t)w].out, std::string("rocr=GPU-e5add3c57998466f,GPU-8c12340f4375d7d7 "
                                                "cards=0000:03:00.0,0000:23:00.0 hip=unset cuda=unset\n"));
    CHECK(s.res[(size_t)a].out.find(" hip=unset cuda=unset\n") != std::string::npos);
    CHECK_EQ(s.res[(size_t)a].out.find("rocr=GPU-"), (size_t)0);
    CHECK(s.res[(size_t)a].out.find(",") == std::string::npos);  /* one card */
    CHECK_EQ(s.res[(size_t)f].out, std::string("  FAIL  x -- differs\n"));  /* stderr kept too */
    CHECK(sh.io.fds.empty());
}

TEST(real_children_never_exceed_jobs_a_card) {
    Shell sh;
    for (int i = 0; i < 12; ++i) sh.add(req(R4D_PLAN_ONE, 0, 2), "sleep 0.05");
    R4DSched& s = sh.go();
    CHECK(!s.fault.hit);
    int ok_rows = 0;
    for (const R4DRowRun& x : s.res) ok_rows += x.state == R4D_ROW_OK;
    CHECK_EQ(ok_rows, 12);
    CHECK(s.peak_used[0] <= 2 && s.peak_used[1] <= 2);
    CHECK(s.peak_running <= 4);
}

TEST(a_real_hung_child_is_killed_and_the_rest_are_not_run) {
    Shell sh;
    sh.cfg.row_timeout = 0.3;
    sh.cfg.max_running = 1;
    const int h = sh.add(req(R4D_PLAN_ONE, 0, 2), "echo started; exec sleep 30");
    for (int i = 0; i < 3; ++i) sh.add(req(R4D_PLAN_ONE, 0, 2), "exit 0");
    const auto t0 = std::chrono::steady_clock::now();
    R4DSched& s = sh.go();
    const double took = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    REQUIRE(s.fault.hit);
    CHECK_EQ(s.fault.row, h);
    CHECK_EQ((int)s.res[(size_t)h].state, (int)R4D_ROW_FAULT);
    CHECK_EQ(s.res[(size_t)h].out, std::string("started\n"));  /* what it printed is kept */
    for (int i = 1; i < 4; ++i) CHECK_EQ((int)s.res[(size_t)i].state, (int)R4D_ROW_NOT_RUN);
    CHECK(took < 5.0);
}

TEST(a_real_crash_and_a_failed_spawn) {
    {
        Shell sh;
        sh.cfg.max_running = 1;
        const int c = sh.add(req(R4D_PLAN_ONE, 0, 2), "kill -SEGV $$");
        sh.add(req(R4D_PLAN_ONE, 0, 2), "exit 0");
        R4DSched& s = sh.go();
        REQUIRE(s.fault.hit);
        CHECK_EQ(s.fault.row, c);
        CHECK(s.fault.why.find("signal 11") != std::string::npos);
        CHECK_EQ((int)s.res[1].state, (int)R4D_ROW_NOT_RUN);
    }
    {
        Shell sh;
        const int m = sh.add(req(R4D_PLAN_ONE, 0, 2), "@missing");
        sh.add(req(R4D_PLAN_ONE, 0, 2), "exit 0");
        R4DSched& s = sh.go();
        CHECK(!s.fault.hit);
        CHECK_EQ((int)s.res[(size_t)m].state, (int)R4D_ROW_SPAWN_FAILED);
        CHECK(s.res[(size_t)m].why.find("posix_spawn") != std::string::npos);
        CHECK_EQ((int)s.res[1].state, (int)R4D_ROW_OK);
        CHECK(sh.io.fds.empty());
    }
}

/* The monitor's sample from a fake sysfs tree: every process's queues on the run's cards. */
TEST(the_real_monitor_reads_every_process_on_the_run_s_cards) {
    std::string tmpl = radtest::tmp_path("kfdproc.XXXXXX");
    REQUIRE(mkdtemp(tmpl.data()) != nullptr);
    auto put = [&](const std::string& rel, const std::string& text) {
        const std::string p = tmpl + rel;
        std::filesystem::create_directories(std::filesystem::path(p).parent_path());
        FILE* f = std::fopen(p.c_str(), "w");
        std::fputs(text.c_str(), f);
        std::fclose(f);
    };
    auto q = [&](long pid, int n, int type, unsigned gpu) {
        const std::string d = "/sys/class/kfd/kfd/proc/" + std::to_string(pid) + "/queues/" + std::to_string(n);
        put(d + "/type", std::to_string(type));
        put(d + "/gpuid", std::to_string(gpu));
    };
    q(100, 0, 0, 44339);
    q(100, 1, 1, 44339);
    q(100, 2, 1, 33599);
    q(200, 0, 1, 44339);
    q(200, 1, 4, 33599);
    q(200, 2, 1, 9999);  /* a card outside the run */
    R4DProcessIO io;
    io.cards = two_cards();
    io.root = tmpl;
    std::vector<std::array<int, 3>> per;
    std::string why;
    REQUIRE(io.sample(&per, &why));
    REQUIRE_EQ(per.size(), (size_t)2);
    CHECK_EQ(per[0][0], 1);
    CHECK_EQ(per[0][1], 2);
    CHECK_EQ(per[1][1], 1);
    CHECK_EQ(per[1][2], 1);
    /* A process whose queues cannot be read makes the sample unknown, not zero. */
    put("/sys/class/kfd/kfd/proc/300/queues/0/type", "x");
    put("/sys/class/kfd/kfd/proc/300/queues/0/gpuid", "44339");
    CHECK(!io.sample(&per, &why));
    CHECK(!why.empty());
    /* A card without a KFD id cannot be monitored. */
    R4DProcessIO io2;
    io2.cards = two_cards();
    io2.cards[1].gpu_id = 0;
    io2.root = tmpl;
    CHECK(!io2.sample(&per, &why));
    std::error_code ec;
    std::filesystem::remove_all(tmpl, ec);
}

TEST(a_real_child_s_fault_line_is_seen_while_it_runs) {
    Shell sh;
    sh.cfg.abort_grace = 0.3;
    sh.cfg.kill_wait = 2;
    const int f = sh.add(req(R4D_PLAN_ONE, 0, 2),
                         "echo 'HSA_STATUS_ERROR_OUT_OF_RESOURCES: queue'; exec sleep 30");
    for (int i = 0; i < 20; ++i) sh.add(req(R4D_PLAN_ONE, 0, 2), "sleep 0.2");
    const auto t0 = std::chrono::steady_clock::now();
    R4DSched& s = sh.go();
    const double took = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    REQUIRE(s.fault.hit);
    CHECK_EQ(s.fault.row, f);
    CHECK_EQ((int)s.res[(size_t)f].state, (int)R4D_ROW_FAULT);
    CHECK(s.res[(size_t)f].out.find("OUT_OF_RESOURCES") != std::string::npos);
    int not_run = 0;
    for (const R4DRowRun& x : s.res) not_run += x.state == R4D_ROW_NOT_RUN;
    CHECK(not_run >= 15);
    CHECK(took < 5.0);
    CHECK(sh.io.fds.empty());
}

/* A child that started a process of its own: the kill reaches both, since each child leads its
 * own process group and the group is what is killed. */
TEST(a_killed_child_takes_what_it_started_with_it) {
    Shell sh;
    sh.cfg.row_timeout = 0.4;
    const int h = sh.add(req(R4D_PLAN_ONE, 0, 2),
                         "sleep 60 & echo \"grandchild $!\"; exec sleep 60");
    R4DSched& s = sh.go();
    REQUIRE(s.fault.hit);
    CHECK_EQ((int)s.res[(size_t)h].state, (int)R4D_ROW_FAULT);
    const std::string& out = s.res[(size_t)h].out;
    REQUIRE(out.rfind("grandchild ", 0) == 0);
    const pid_t g = (pid_t)std::atol(out.c_str() + 11);
    REQUIRE(g > 0);
    /* Gone, or a zombie waiting for whoever adopted it: never still running. */
    bool dead = false;
    for (int i = 0; i < 200 && !dead; ++i) {
        FILE* f = std::fopen(("/proc/" + std::to_string(g) + "/stat").c_str(), "r");
        if (!f) { dead = true; break; }
        char buf[512] = { 0 };
        const size_t n = std::fread(buf, 1, sizeof buf - 1, f);
        std::fclose(f);
        const char* rp = std::strrchr(buf, ')');
        if (n && rp && rp[1] == ' ' && (rp[2] == 'Z' || rp[2] == 'X')) dead = true;
        else usleep(10000);
    }
    if (!dead) ::kill(g, SIGKILL);  /* leave nothing behind, then fail */
    CHECK(dead);
}

/* The child's parent check: registered, and still the parent that started it, or exit 5. */
TEST(a_child_whose_parent_is_not_the_one_that_started_it_runs_nothing) {
    std::string why;
    CHECK_EQ(r4d_child_parent_ok("4242", true, 4242, &why), (int)R4D_CH_OK);
    /* The parent died between the spawn and the registration: init or a subreaper adopted it. */
    CHECK_EQ(r4d_child_parent_ok("4242", true, 1, &why), (int)R4D_CH_ORPHAN);
    CHECK(why.find("the parent is 1, not 4242") != std::string::npos);
    CHECK_EQ(r4d_child_parent_ok("4242", false, 4242, &why), (int)R4D_CH_ORPHAN);
    CHECK(why.find("PR_SET_PDEATHSIG") != std::string::npos);
    CHECK_EQ(r4d_child_parent_ok(nullptr, true, 4242, &why), (int)R4D_CH_ORPHAN);
    CHECK_EQ(r4d_child_parent_ok("", true, 4242, &why), (int)R4D_CH_ORPHAN);
    CHECK_EQ(r4d_child_parent_ok("42x", true, 42, &why), (int)R4D_CH_ORPHAN);
    CHECK_EQ(r4d_child_parent_ok("-1", true, -1, &why), (int)R4D_CH_ORPHAN);

    /* The parent's side: a fake child that exits 5 is a fault, and the rows behind it never start. */
    Run r(2, 1);
    Script orphan;
    orphan.status = exited(R4D_CH_ORPHAN);
    orphan.out = "  FAIL  x -- the parent is 1, not 4242: the run that started this child has gone\n";
    const int f = r.add(req(R4D_PLAN_ONE, 0, 2), orphan);
    r.add(req(R4D_PLAN_ONE, 0, 2), Script{ 3.0 });
    for (int i = 0; i < 4; ++i) r.add(req(R4D_PLAN_ONE, 0, 2), Script{ 3.0 });
    R4DSched& s = r.go();
    REQUIRE(s.fault.hit);
    CHECK_EQ(s.fault.row, f);
    CHECK(s.fault.why.find("tie its life") != std::string::npos);
    CHECK_EQ((int)s.res[(size_t)f].state, (int)R4D_ROW_FAULT);
    CHECK_EQ(r.count(R4D_ROW_NOT_RUN), 4);
}

/* More rows than guard slots fails the static phase, naming the count; a child refuses a row it
 * could not wrap, and one with no entry point has nothing to wrap. */
TEST(rows_past_the_guard_slots_fail_closed) {
    std::string why;
    CHECK(r4d_guard_rows_fit(599, &why));
    CHECK(r4d_guard_rows_fit(kR4DGuardSlots, &why));
    CHECK(!r4d_guard_rows_fit(kR4DGuardSlots + 1, &why));
    CHECK(why.find("1025 rows, 1024 status-guard slots") != std::string::npos);
    CHECK(r4d_guard_row_ok(0, true, &why));
    CHECK(r4d_guard_row_ok(kR4DGuardSlots - 1, true, &why));
    CHECK(!r4d_guard_row_ok(kR4DGuardSlots, true, &why));
    CHECK(why.find("row 1024 has no status-guard slot") != std::string::npos);
    CHECK(r4d_guard_row_ok(kR4DGuardSlots + 5, false, &why));
    /* And the guard itself leaves such a row's function as it was, which is why it is refused. */
    using L = R4DStatusGuard<int (*)(const void*, void*)>;
    CHECK(L::wrap(kR4DGuardSlots, fake_launch, "x") == fake_launch);
    CHECK(L::wrap(kR4DGuardSlots - 1, fake_launch, "x") != fake_launch);
}

RAD_TEST_MAIN()
