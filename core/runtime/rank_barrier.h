/* rank_barrier.h -- the release point for the tensor-parallel rank threads.
 *
 * Radiance is one process with one thread per rank, each owning one device (spec §1), so the step
 * batch is shared by pointer rather than serialised to other processes. The barrier only
 * establishes happens-before between the scheduler's release and each rank's first rad_issue, and
 * between the ranks' last issue and the scheduler's next batch build. An IPC broadcast of the batch
 * would cost tens of microseconds per step.
 *
 * Generation-based (sense reversal), so a fast rank re-entering for the next step cannot slip
 * through a barrier its slower peers have not left yet.
 *
 * Parks on a futex word (park.h): a waiter sleeps in the kernel until the last arrival wakes the
 * sleepers with one FUTEX_WAKE, and with none at all when nobody is asleep. A mutex and condition
 * variable would wake every waiter into the mutex to re-take it one at a time. By default a waiter
 * parks at once, which costs no CPU beyond the mutex version's.
 *
 * Opt-in: RADIANCE_BARRIER_SPIN_US=N (default 0, off) makes a waiter spin on the generation for up
 * to N us before it parks. A release inside the window meets no wake-up, as a join behind a short
 * issue can (the sampler's chain behind a step issued ahead, a draft round's head pass); it costs
 * every wait up to N us of CPU, and a step the card runs for milliseconds waits out the whole
 * window at each crossing, so it is off: measured at --tp 1 it raised server CPU per decode step
 * by 19-100 % with no gain in throughput.
 */
#pragma once
#include "../rad_core.h"
#include "park.h"

#include <atomic>

namespace rad {

class RankBarrier {
public:
    /* `spin_us` < 0 takes RADIANCE_BARRIER_SPIN_US (hostthreads.h; 0 unless set). */
    explicit RankBarrier(int n_ranks, int spin_us = -1);

    RankBarrier(const RankBarrier&) = delete;
    RankBarrier& operator=(const RankBarrier&) = delete;

    void arrive_and_wait();

    /* Release everyone regardless of how many have arrived, and make every later arrival return
     * at once. Called on shutdown and on a device fault, so ranks are not left parked on a barrier
     * an exited rank can no longer complete; the engine must be able to exit (spec §17). */
    void abort();

    /* The card has gone idle and the next release follows within the host's turn (commit, plan,
     * staging): wake the parked waiters now and have them spin until that release, at most
     * `spin_ns`, then park again. Their wake-up then overlaps the host's work instead of
     * following the release with the card idle (RADIANCE_RANK_PREWAKE_US). A waiter that arrives
     * inside the window spins for the rest of it; the next release closes it. Ordering is
     * unchanged: only a release lets anyone pass. */
    void prewake(int64_t spin_ns);

    int64_t spin_ns() const { return spin_ns_; }
    /* Waits that slept in the kernel, cumulative; the rest were met by the spin. For tests. */
    uint64_t parks() const { return parks_.load(std::memory_order_relaxed); }

private:
    /* Wakes everyone on wake_; with `all` regardless of whether anyone is counted as parked. */
    void wake_parked(bool all);

    const uint32_t n_;
    const int64_t  spin_ns_;
    /* Arrivals at the current generation. Own line: every arrival writes it. */
    alignas(64) std::atomic<uint32_t> arrived_{0};
    /* The generation: bumped by each release and by abort(). Waiters spin on it. */
    alignas(64) std::atomic<uint32_t> gen_{0};
    /* The futex word parked waiters sleep on, bumped by every release, abort and prewake, so a
     * wake is never slept through (park_wait compares it). Apart from gen_ so a prewake can wake
     * the sleepers without letting them pass. */
    alignas(64) std::atomic<uint32_t> wake_{0};
    std::atomic<uint32_t> parked_{0};        /* waiters asleep or about to be */
    std::atomic<int64_t>  prewake_until_{0}; /* park_now_ns() until which waiters spin */
    std::atomic<bool>     aborted_{false};
    std::atomic<uint64_t> parks_{0};
};

}  /* namespace rad */
