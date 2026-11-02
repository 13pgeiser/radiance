/* wake_signal_test.cpp -- the arrival signal (runtime/wake_signal.h): an event count a consumer
 * sleeps on, rung by the producers of the queue it found empty. */
#include "rad_test.h"

#include "runtime/wake_signal.h"

#include <atomic>
#include <chrono>
#include <thread>
#include <vector>

/* A notify after the epoch was read ends the wait at once, however the two interleave; without
 * one the wait runs to its timeout. */
TEST(a_wake_signal_returns_at_once_for_a_notify_after_its_epoch_was_read) {
    rad::WakeSignal w;
    const uint32_t e = w.epoch();
    w.notify();
    const auto t0 = std::chrono::steady_clock::now();
    CHECK(w.wait(e, 10000000000LL));
    CHECK(std::chrono::steady_clock::now() - t0 < std::chrono::seconds(1));
    const uint32_t e2 = w.epoch();
    CHECK(e2 != e);
    const auto t1 = std::chrono::steady_clock::now();
    CHECK(!w.wait(e2, 5000000));
    CHECK(std::chrono::steady_clock::now() - t1 >= std::chrono::milliseconds(5));
}

/* A sleeper is woken by a notify from another thread, every time: 2000 rounds, each sleeping with
 * a 10 s timeout, so one lost wake-up would show as a 10 s case. */
TEST(a_wake_signal_wakes_its_sleeper_every_time) {
    rad::WakeSignal w;
    std::atomic<uint32_t> armed{0};
    std::atomic<int> woken{0}, late{0};
    const int rounds = 2000;
    std::thread sleeper([&] {
        for (int r = 0; r < rounds; ++r) {
            const uint32_t e = w.epoch();
            armed.store((uint32_t)r + 1, std::memory_order_release);
            const auto t0 = std::chrono::steady_clock::now();
            if (w.wait(e, 10000000000LL)) woken.fetch_add(1);
            if (std::chrono::steady_clock::now() - t0 > std::chrono::seconds(2)) late.fetch_add(1);
        }
    });
    for (int r = 0; r < rounds; ++r) {
        while (armed.load(std::memory_order_acquire) < (uint32_t)r + 1) std::this_thread::yield();
        w.notify();
    }
    sleeper.join();
    CHECK_EQ(woken.load(), rounds);
    CHECK_EQ(late.load(), 0);
}

/* Several sleepers, one notify: every one of them wakes. */
TEST(one_notify_wakes_every_sleeper) {
    rad::WakeSignal w;
    const uint32_t e = w.epoch();
    std::atomic<int> woken{0}, asleep{0};
    std::vector<std::thread> th;
    for (int i = 0; i < 3; ++i)
        th.emplace_back([&] {
            asleep.fetch_add(1);
            if (w.wait(e, 10000000000LL)) woken.fetch_add(1);
        });
    while (asleep.load() < 3) std::this_thread::yield();
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    w.notify();
    for (auto& t : th) t.join();
    CHECK_EQ(woken.load(), 3);
}

RAD_TEST_MAIN()
