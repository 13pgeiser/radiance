/* park.h -- how one host thread waits for another: spin while the wait is short, then sleep in the
 * kernel on a futex word until one FUTEX_WAKE.
 *
 * A mutex and condition variable are the obvious tool and the wrong one on the step path. A
 * condvar parks at once even when the other side is microseconds away, and every waiter it wakes
 * must re-take the mutex one at a time. A park costs the waiter its wake-up (5-25 us on Zen from
 * C1/C2, 50-150 us from an Intel deep C-state) and the waker a syscall; a spin costs the CPU it
 * spins for and nothing else. Spinning for about what a park costs and then parking is never worse
 * than twice the better of the two (the competitive argument for spin-then-block), so the spin
 * windows here are tens of microseconds, not milliseconds.
 *
 * The futex word is a std::atomic<uint32_t>, a plain aligned 32-bit word wherever this builds
 * (asserted in park.cpp). Linux only, like the rest of core/; elsewhere a park degrades to a short
 * sleep, which is correct but slow.
 */
#pragma once
#include <atomic>
#include <cstdint>

namespace rad {

/* One iteration of a spin loop: frees the sibling hyperthread and the core's power budget. */
inline void cpu_relax() {
#if defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#elif defined(__aarch64__)
    asm volatile("yield" ::: "memory");
#endif
}

/* The monotonic clock, nanoseconds. */
int64_t park_now_ns();

/* Sleeps while `word` holds `seen`, at most `timeout_ns` (negative: no limit). Returns on a wake,
 * at once when the word no longer holds `seen`, at the timeout, or spuriously (a signal): the
 * caller re-tests its condition. */
void park_wait(std::atomic<uint32_t>& word, uint32_t seen, int64_t timeout_ns = -1);
/* Wakes every thread parked on `word`. A caller changes the word first, so a thread about to park
 * returns at once instead of missing the wake. */
void park_wake_all(std::atomic<uint32_t>& word);

/* Spins while `word == seen`, at most `spin_ns`. True when the word moved. */
bool spin_while(const std::atomic<uint32_t>& word, uint32_t seen, int64_t spin_ns);

}  /* namespace rad */
