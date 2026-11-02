#include "sink.h"

#include <algorithm>
#include <chrono>
#include <climits>
#include <ctime>
#include <thread>
#if defined(__linux__)
#include <linux/futex.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace rad {
namespace server {

static int64_t now_ns() {
    using namespace std::chrono;
    return duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count();
}

/* The consumer's sleep, on the wake word (sink.h). The kernel compares the word with `seen` under
 * its hash-bucket lock, so a bump made before the wake is never slept through. Private: every
 * waiter is a thread of this process. EINTR, EAGAIN (the word moved) and ETIMEDOUT all just
 * return, and the caller re-tests. Linux only, like the rest of core/; elsewhere a short sleep
 * stands in, which is correct but slow. */
static_assert(sizeof(std::atomic<uint32_t>) == sizeof(uint32_t), "a futex word is 32 bits");
static_assert(std::atomic<uint32_t>::is_always_lock_free, "a futex word must be lock-free");

static void futex_wait(std::atomic<uint32_t>& word, uint32_t seen, int64_t timeout_ns) {
#if defined(__linux__)
    timespec ts;
    ts.tv_sec  = (time_t)(timeout_ns / 1000000000);
    ts.tv_nsec = (long)(timeout_ns % 1000000000);
    (void)syscall(SYS_futex, reinterpret_cast<uint32_t*>(&word), FUTEX_WAIT_PRIVATE, seen, &ts,
                  nullptr, 0);
#else
    if (word.load(std::memory_order_acquire) != seen) return;
    std::this_thread::sleep_for(std::chrono::nanoseconds(timeout_ns < 50000 ? timeout_ns : 50000));
#endif
}

static void futex_wake_all(std::atomic<uint32_t>& word) {
#if defined(__linux__)
    (void)syscall(SYS_futex, reinterpret_cast<uint32_t*>(&word), FUTEX_WAKE_PRIVATE, INT_MAX,
                  nullptr, nullptr, 0);
#else
    (void)word;
#endif
}

const char* finish_reason_oai(Finish f) {
    switch (f) {
        case Finish::Stop:
        case Finish::StopString: return "stop";
        case Finish::Length:     return "length";
        case Finish::ToolCalls:  return "tool_calls";
        case Finish::Cancelled:  return "abort";   /* vLLM's spelling; dashboards key off it */
        case Finish::Error:      return "error";
        case Finish::None:       return "";
    }
    return "";
}

static size_t round_pow2(size_t n) {
    size_t p = 1;
    while (p < n) p <<= 1;
    return p;
}

Sink::Sink(size_t capacity) {
    size_t cap = round_pow2(capacity < 16 ? 16 : capacity);
    ring_.resize(cap);
    mask_ = cap - 1;
    t_start_ns_ = now_ns();
}

Sink::~Sink() {
    /* Only a sink the producer terminated can have a finish's wake-up in flight, and only a held
     * one a held wake-up. */
    auto busy = [&] {
        return held_.load(std::memory_order_acquire) != 0 ||
               (finish_.load(std::memory_order_acquire) != (int)Finish::None &&
                !quiesced_.load(std::memory_order_acquire));
    };
    for (int spins = 0; busy(); ++spins) {
        /* The window is a few instructions wide, so a short spin covers it; the sleep keeps a
         * descheduled producer, or a held wake-up waiting for its commit, from burning a core. */
        if (spins > 256) std::this_thread::sleep_for(std::chrono::microseconds(20));
    }
}

int64_t Sink::age_ns() const { return now_ns() - t_start_ns_; }

void Sink::notify() {
    n_wakes_.fetch_add(1, std::memory_order_relaxed);
    /* seq_cst pairs this with wait()'s announcement (Dekker): either the consumer's re-test sees
     * the bump, or this load sees the consumer and wakes it. A consumer that is awake costs no
     * syscall. */
    wake_.fetch_add(1, std::memory_order_seq_cst);
    if (sleepers_.load(std::memory_order_seq_cst) != 0) futex_wake_all(wake_);
}

void Sink::wake_held() {
    notify();
    /* The producer's last touch for this hold; the destructor waits for it. */
    held_.fetch_sub(1, std::memory_order_release);
}

void Sink::enable_logprobs(int n) {
    alt_w_ = n > 0 ? n : 0;
    alts_.assign(ring_.size() * (size_t)alt_w_, SinkAlt{});
    alt_n_.assign(ring_.size(), 0);
}

bool Sink::push(int32_t token, const TokenLogprobs* lp, bool quiet) {
    const uint64_t h = head_.load(std::memory_order_relaxed);
    const uint64_t t = tail_.load(std::memory_order_acquire);
    if (h - t > mask_) {
        /* The consumer is not draining; fail rather than leave a hole in the stream. */
        overflow_.store(true, std::memory_order_release);
        fail(RAD_E_FULL, nullptr, quiet);
        return false;
    }
    const size_t slot = (size_t)(h & mask_);
    ring_[slot] = SinkToken{ token, lp ? lp->logprob : 0.0f, 0 };
    if (alt_w_ > 0) {
        const int n = lp ? std::min(lp->n_top, alt_w_) : 0;
        for (int j = 0; j < n; ++j)
            alts_[slot * (size_t)alt_w_ + (size_t)j] = SinkAlt{ lp->top_id[j], lp->top_lp[j] };
        alt_n_[slot] = n;
    }
    head_.store(h + 1, std::memory_order_release);

    const int64_t t_now = now_ns() - t_start_ns_;
    if (h == 0) t_first_.store(t_now, std::memory_order_release);
    t_last_.store(t_now, std::memory_order_release);

    if (!quiet) notify();
    return true;
}

void Sink::finish(Finish f, bool quiet) {
    int expected = (int)Finish::None;
    /* First terminal state wins: a cancel racing an EOS must not be reported twice. */
    if (finish_.compare_exchange_strong(expected, (int)f, std::memory_order_acq_rel)) {
        if (!quiet) notify();
        /* The producer's last write to this object outside a hold, which the destructor waits
         * on. It must follow the notify: it publishes that the wake word is no longer in use. A
         * quiet finish is covered by its hold, released after the held wake-up. */
        quiesced_.store(true, std::memory_order_release);
    }
}

void Sink::fail(int rad_status, const char* why, bool quiet) {
    status_.store(rad_status, std::memory_order_release);
    why_.store(why, std::memory_order_release);
    finish(Finish::Error, quiet);
}

void Sink::set_prompt_stats(int32_t n_prompt, int32_t n_cached) {
    n_prompt_.store(n_prompt, std::memory_order_release);
    n_cached_.store(n_cached, std::memory_order_release);
}

void Sink::set_prompt_progress(int32_t processed, int32_t total, int32_t cached) {
    prog_total_.store(total, std::memory_order_release);
    prog_cached_.store(cached, std::memory_order_release);
    prog_done_.store(processed, std::memory_order_release);
    if (wants_progress_.load(std::memory_order_relaxed)) notify();
}

void Sink::mark_admitted() {
    if (t_admit_.load(std::memory_order_relaxed) < 0)
        t_admit_.store(now_ns() - t_start_ns_, std::memory_order_release);
}

/* One producer, so a load and a store suffice. */
void Sink::add_drafts(int32_t n, int32_t accepted) {
    n_draft_.store(n_draft_.load(std::memory_order_relaxed) + n, std::memory_order_release);
    n_draft_acc_.store(n_draft_acc_.load(std::memory_order_relaxed) + accepted,
                       std::memory_order_release);
}

size_t Sink::read(SinkToken* out, size_t max, SinkAlt* alts) {
    const uint64_t t = tail_.load(std::memory_order_relaxed);
    const uint64_t h = head_.load(std::memory_order_acquire);
    size_t n = (size_t)(h - t);
    if (n > max) n = max;
    for (size_t i = 0; i < n; ++i) {
        const size_t slot = (size_t)((t + i) & mask_);
        out[i] = ring_[slot];
        if (!alts || alt_w_ <= 0) continue;
        out[i].n_alt = alt_n_[slot];
        for (int j = 0; j < alt_n_[slot]; ++j)
            alts[i * (size_t)alt_w_ + (size_t)j] = alts_[slot * (size_t)alt_w_ + (size_t)j];
    }
    if (n) tail_.store(t + n, std::memory_order_release);
    return n;
}

bool Sink::wait(int timeout_ms) {
    auto ready = [&] {
        return head_.load(std::memory_order_acquire) != tail_.load(std::memory_order_relaxed)
            || finish_.load(std::memory_order_acquire) != (int)Finish::None
            || cancel_.load(std::memory_order_acquire)
            || (wants_progress_.load(std::memory_order_relaxed)
                && prog_done_.load(std::memory_order_acquire)
                       != prog_seen_.load(std::memory_order_relaxed));
    };
    if (ready()) return true;
    const int64_t until = now_ns() + (int64_t)(timeout_ms > 0 ? timeout_ms : 0) * 1000000;
    for (;;) {
        /* The word before announcing the sleep, the state after: a push after the read changes
         * the word, so futex_wait returns at once, and a push before the announcement is seen by
         * the re-test. */
        const uint32_t w = wake_.load(std::memory_order_acquire);
        sleepers_.fetch_add(1, std::memory_order_seq_cst);
        const int64_t left = until - now_ns();
        if (left > 0 && !ready() && wake_.load(std::memory_order_seq_cst) == w)
            futex_wait(wake_, w, left);
        sleepers_.fetch_sub(1, std::memory_order_relaxed);
        /* A wake-up with nothing new (a held one delivered after the tokens were read) sleeps
         * again for the rest of the timeout. */
        if (ready() || now_ns() >= until) break;
    }
    return ready();
}

void Sink::request_cancel() {
    cancel_.store(true, std::memory_order_release);
    notify();
}

}  /* namespace server */
}  /* namespace rad */
