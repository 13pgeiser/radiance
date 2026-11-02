/* wake_signal.h -- an event count: a consumer that found its queue empty sleeps until a producer
 * says something arrived, or a timeout.
 *
 * The consumer reads epoch() before it looks at the queue and hands the value to wait(); a
 * notify() anywhere after that read makes the wait return at once, so no arrival is lost however
 * the two interleave. notify() costs one atomic increment, a lock held for nothing, and a
 * condition-variable broadcast that makes no system call while nobody sleeps.
 *
 * The lock is what makes the sleep lossless: notify() takes it between the increment and the
 * broadcast, so a consumer that tested the epoch under it and is about to sleep either saw the
 * increment or is already asleep when the broadcast comes. It is held only by those two bodies.
 */
#pragma once
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <mutex>

namespace rad {

class WakeSignal {
public:
    uint32_t epoch() const { return epoch_.load(std::memory_order_acquire); }

    /* After the arrival is visible (its lock released, or at least its store made). */
    void notify() {
        epoch_.fetch_add(1, std::memory_order_release);
        { std::lock_guard<std::mutex> lk(m_); }
        cv_.notify_all();
    }

    /* Sleeps until the epoch moves past `seen` or `timeout_ns` passes. True when it moved. */
    bool wait(uint32_t seen, int64_t timeout_ns) {
        std::unique_lock<std::mutex> lk(m_);
        return cv_.wait_for(lk, std::chrono::nanoseconds(timeout_ns > 0 ? timeout_ns : 0), [&] {
            return epoch_.load(std::memory_order_acquire) != seen;
        });
    }

private:
    std::atomic<uint32_t>   epoch_{0};
    std::mutex              m_;
    std::condition_variable cv_;
};

}  /* namespace rad */
