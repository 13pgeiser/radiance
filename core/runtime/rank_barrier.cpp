/* rank_barrier.cpp -- see rank_barrier.h for why this parks on a futex, and for the opt-in spin. */
#include "rank_barrier.h"

#include "util/hostthreads.h"

namespace rad {

RankBarrier::RankBarrier(int n_ranks, int spin_us)
    : n_((uint32_t)(n_ranks < 1 ? 1 : n_ranks)),
      spin_ns_(spin_us < 0 ? hostthreads::barrier_spin_ns() : (int64_t)spin_us * 1000) {}

void RankBarrier::wake_parked(bool all) {
    /* seq_cst: the bump of wake_ and this load pair with a waiter's increment of parked_ and its
     * re-check (Dekker), so either the waiter sees the bump or this sees the waiter. */
    if (all || parked_.load(std::memory_order_seq_cst) != 0) park_wake_all(wake_);
}

void RankBarrier::arrive_and_wait() {
    /* The generation before the abort test: an abort() bumps it after setting the flag, so a
     * thread that misses the flag still sees the generation move and does not wait forever. */
    const uint32_t g = gen_.load(std::memory_order_acquire);
    if (aborted_.load(std::memory_order_acquire)) return;

    if (arrived_.fetch_add(1, std::memory_order_acq_rel) + 1 == n_) {
        /* Last one in resets the count and flips the generation, so a rank that re-enters at once
         * counts toward the next generation and waits on it instead of racing through. The resets
         * are ordered before the flip, which every waiter and re-entrant acquires. A prewake
         * covers the one release it was for. */
        arrived_.store(0, std::memory_order_relaxed);
        prewake_until_.store(0, std::memory_order_relaxed);
        gen_.fetch_add(1, std::memory_order_seq_cst);
        wake_.fetch_add(1, std::memory_order_seq_cst);
        wake_parked(false);
        return;
    }

    int64_t spin = spin_ns_;
    for (;;) {
        if (spin_while(gen_, g, spin)) return;
        /* Park. `w` is read before announcing, so a release or prewake after it changes the word
         * and park_wait returns at once. */
        const uint32_t w = wake_.load(std::memory_order_acquire);
        parked_.fetch_add(1, std::memory_order_seq_cst);
        bool sleep = gen_.load(std::memory_order_seq_cst) == g;
        if (sleep && prewake_until_.load(std::memory_order_seq_cst) > park_now_ns()) sleep = false;
        if (sleep) {
            parks_.fetch_add(1, std::memory_order_relaxed);
            park_wait(wake_, w);
        }
        parked_.fetch_sub(1, std::memory_order_release);
        if (gen_.load(std::memory_order_acquire) != g) return;
        /* Woken by a prewake (or a signal): spin until its window closes, then park again. */
        const int64_t left = prewake_until_.load(std::memory_order_acquire) - park_now_ns();
        spin = left > 0 ? left : 0;
    }
}

void RankBarrier::prewake(int64_t spin_ns) {
    if (spin_ns <= 0) return;
    prewake_until_.store(park_now_ns() + spin_ns, std::memory_order_seq_cst);
    wake_.fetch_add(1, std::memory_order_seq_cst);
    wake_parked(false);
}

void RankBarrier::abort() {
    aborted_.store(true, std::memory_order_seq_cst);
    gen_.fetch_add(1, std::memory_order_seq_cst);
    wake_.fetch_add(1, std::memory_order_seq_cst);
    wake_parked(true);
}

}  /* namespace rad */
