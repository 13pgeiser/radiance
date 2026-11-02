/* park.cpp -- see park.h. */
#include "park.h"

#include <climits>
#include <ctime>
#if defined(__linux__)
#include <linux/futex.h>
#include <sys/syscall.h>
#include <unistd.h>
#else
#include <chrono>
#include <thread>
#endif

namespace rad {

/* The kernel waits on the word's address, so the atomic must be the bare word. */
static_assert(sizeof(std::atomic<uint32_t>) == sizeof(uint32_t), "a futex word is 32 bits");
static_assert(std::atomic<uint32_t>::is_always_lock_free, "a futex word must be lock-free");

int64_t park_now_ns() {
    timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t)ts.tv_sec * 1000000000 + ts.tv_nsec;
}

void park_wait(std::atomic<uint32_t>& word, uint32_t seen, int64_t timeout_ns) {
#if defined(__linux__)
    timespec ts{};
    timespec* tp = nullptr;
    if (timeout_ns >= 0) {
        ts.tv_sec  = (time_t)(timeout_ns / 1000000000);
        ts.tv_nsec = (long)(timeout_ns % 1000000000);
        tp = &ts;
    }
    /* Private: every waiter is a thread of this process. The kernel compares the word with `seen`
     * under its hash-bucket lock, so a change made before a wake is never slept through. EINTR,
     * EAGAIN (the word moved) and ETIMEDOUT all just return. */
    (void)syscall(SYS_futex, reinterpret_cast<uint32_t*>(&word), FUTEX_WAIT_PRIVATE, seen, tp,
                  nullptr, 0);
#else
    if (word.load(std::memory_order_acquire) != seen) return;
    const int64_t slice = 50000;
    std::this_thread::sleep_for(std::chrono::nanoseconds(
        timeout_ns >= 0 && timeout_ns < slice ? timeout_ns : slice));
#endif
}

void park_wake_all(std::atomic<uint32_t>& word) {
#if defined(__linux__)
    (void)syscall(SYS_futex, reinterpret_cast<uint32_t*>(&word), FUTEX_WAKE_PRIVATE, INT_MAX,
                  nullptr, nullptr, 0);
#else
    (void)word;
#endif
}

bool spin_while(const std::atomic<uint32_t>& word, uint32_t seen, int64_t spin_ns) {
    if (word.load(std::memory_order_acquire) != seen) return true;
    if (spin_ns <= 0) return false;
    const int64_t until = park_now_ns() + spin_ns;
    do {
        /* The clock read costs ~20 ns through the vDSO; amortise it over a few pauses (each
         * ~10-140 cycles by microarchitecture), which keeps the overshoot under a microsecond. */
        for (int i = 0; i < 16; ++i) {
            cpu_relax();
            if (word.load(std::memory_order_acquire) != seen) return true;
        }
    } while (park_now_ns() < until);
    return word.load(std::memory_order_acquire) != seen;
}

}  /* namespace rad */
