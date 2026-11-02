/* xprefetch_test.cpp -- the expert prefetch's host pieces that run without a card: the host
 * thread's wait for a plan to write its mailbox (xp_wait_seq) and the switches that choose how the
 * prefetch runs (xp_mode_of). The device half needs a card's spare DMA engine
 * (rad_xp_supported), which the host backend does not have. */
#include "rad_test.h"

#include "runtime/xprefetch.h"

#include <time.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <thread>

using namespace rad;
using namespace std::chrono_literals;

namespace {

int64_t thread_cpu_ns() {
    timespec ts{};
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts);
    return (int64_t)ts.tv_sec * 1000000000ll + ts.tv_nsec;
}

}  /* namespace */

/* The host thread waits for each plan's mailbox while the card runs the pass, and a decode pass is
 * issued a step ahead, so it waits nearly all the time. It used to poll without pause and took a
 * core per rank; now it sleeps between polls, and still sees the word as soon as a poll comes. */
TEST(the_prefetch_thread_sleeps_while_it_waits_for_a_plan) {
    volatile uint32_t word = 5;
    std::atomic<bool> stop{false};
    CHECK(xp_wait_seq(&word, 5, &stop, 1000000000ll, false));       /* already there */
    CHECK(xp_wait_seq(&word, 3, &stop, 1000000000ll, false));       /* a later request wrote it */

    std::atomic<int64_t> wrote_at{0};
    std::thread plan([&] {
        std::this_thread::sleep_for(40ms);
        word = 6;
        wrote_at = std::chrono::steady_clock::now().time_since_epoch().count();
    });
    const auto w0 = std::chrono::steady_clock::now();
    const int64_t c0 = thread_cpu_ns();
    const bool got = xp_wait_seq(&word, 6, &stop, 5000000000ll, false);
    const int64_t cpu = thread_cpu_ns() - c0;
    const auto w1 = std::chrono::steady_clock::now();
    const int64_t wall = std::chrono::duration_cast<std::chrono::nanoseconds>(w1 - w0).count();
    plan.join();
    CHECK(got);
    CHECK(wall >= 35000000ll);
    /* Polling without pause would spend the whole wait on a core. */
    CHECK(cpu < wall / 4);
    /* It saw the write at its next poll, not at the limit (a loaded machine may delay the
     * wake-up itself, so the bound is loose). */
    CHECK(w1.time_since_epoch().count() - wrote_at.load() < 200000000ll);

    /* Serial-number order across the 32-bit wrap. */
    word = 0xfffffff0u;
    CHECK(!xp_wait_seq(&word, 0x10u, &stop, 1000000ll, false));
    word = 0x10u;
    CHECK(xp_wait_seq(&word, 0x10u, &stop, 1000000ll, false));

    /* The limit, and the thread's stop flag, end a wait for a plan that never comes. */
    const auto t1 = std::chrono::steady_clock::now();
    CHECK(!xp_wait_seq(&word, 0x11u, &stop, 2000000ll, false));
    CHECK(std::chrono::steady_clock::now() - t1 >= 2ms);
    stop = true;
    const auto t2 = std::chrono::steady_clock::now();
    CHECK(!xp_wait_seq(&word, 0x11u, &stop, 5000000000ll, false));
    CHECK(std::chrono::steady_clock::now() - t2 < 1s);

    /* RADIANCE_XP_SPIN keeps the old poll, which sees the word too. */
    stop = false;
    std::thread late([&] {
        std::this_thread::sleep_for(3ms);
        word = 0x11u;
    });
    CHECK(xp_wait_seq(&word, 0x11u, &stop, 5000000000ll, true));
    late.join();
}

/* RADIANCE_XP=0 turns the prefetch off, RADIANCE_XP_LANE1 moves its kernels onto the second lane,
 * and anything else (or nothing) leaves it on its own queue. */
TEST(the_prefetch_switches_choose_off_its_own_queue_or_the_second_lane) {
    CHECK(xp_mode_of(nullptr, nullptr) == XpMode::Queue);
    CHECK(xp_mode_of("", "") == XpMode::Queue);
    CHECK(xp_mode_of("1", nullptr) == XpMode::Queue);
    CHECK(xp_mode_of("0", nullptr) == XpMode::Off);
    CHECK(xp_mode_of("off", "1") == XpMode::Off);
    CHECK(xp_mode_of(nullptr, "1") == XpMode::Lane1);
    CHECK(xp_mode_of("1", "1") == XpMode::Lane1);
    CHECK(xp_mode_of(nullptr, "0") == XpMode::Queue);
    CHECK(xp_mode_of(nullptr, "off") == XpMode::Queue);
    CHECK(xp_mode_of(nullptr, "false") == XpMode::Queue);
    CHECK(xp_mode_of(nullptr, "no") == XpMode::Queue);
}

RAD_TEST_MAIN()
