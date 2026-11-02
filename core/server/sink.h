/* core/server/sink.h -- the per-request channel from the scheduler thread to the HTTP thread.
 *
 * `Request::sink` is the void* hook for this (rad_core.h). One scheduler thread writes and one
 * HTTP thread reads, so it is a lock-free single-producer single-consumer ring: relaxed load of
 * the head, store into a slot, release store of the head. The producer never allocates or
 * blocks, so a slow HTTP client cannot delay a step for the whole batch.
 *
 * No lock at all. The wake-up is a futex word (sink.cpp): the producer bumps it and wakes the
 * consumer only when the consumer has said it is going to sleep, and the consumer re-tests the
 * ring after saying so, so no wake-up is lost and the scheduler never waits on anything an HTTP
 * thread holds. (A condition variable notified without its mutex, as this was, could lose one
 * between the consumer's test and its sleep, and that token waited out the poll.) The consumer
 * still wakes every RAD_SINK_POLL_MS, the streaming path's client-liveness poll.
 *
 * A wake-up can be held (hold(), wake_held()): Scheduler::commit pushes every token of a step with
 * the sinks quiet and wakes each consumer once, after it has released the scheduler's lock. A
 * consumer woken mid-commit would run while the step thread still holds that lock, and one woken
 * by the first of a verify step's tokens would race the rest of them.
 *
 * Tokens, not text: detokenisation is stateful and per-request (spec §12) and belongs on the HTTP
 * thread, and the producer's write stays a fixed-size SinkToken.
 */
#pragma once
#include "rad_core.h"

#include <atomic>
#include <cstdint>
#include <vector>

namespace rad {
namespace server {

/* How long the consumer sleeps before re-testing. Also the connection-liveness poll interval. */
static constexpr int RAD_SINK_POLL_MS = 25;

enum class Finish : int {
    None = 0,      /* still running */
    Stop,          /* EOS */
    StopString,    /* a stop string matched */
    Length,        /* max_tokens */
    ToolCalls,     /* the parser found a complete tool call and the model stopped */
    Cancelled,     /* client went away, or /cancel */
    Error,         /* the engine failed the request; `status` says why */
};

/* The OpenAI `finish_reason` string. Cancelled has no OpenAI spelling; it is "abort" as in vLLM,
 * which dashboards key off. */
const char* finish_reason_oai(Finish f);

struct SinkToken {
    int32_t token = 0;
    float   logprob = 0.0f;   /* the token's logprob; 0 unless the request asked for logprobs */
    int32_t n_alt = 0;        /* how many alternatives read() wrote for this token */
};

/* One of a token's most likely alternatives, with its logprob. */
struct SinkAlt {
    int32_t id = 0;
    float   logprob = 0.0f;
};

class Sink {
public:
    /* `capacity` is rounded up to a power of two. 8192 tokens is 80 s of slack at 100 tok/s, far
     * more than a live consumer falls behind. Overflow fails the request rather than dropping
     * tokens from the middle of the stream. */
    explicit Sink(size_t capacity = 8192);

    /* Waits until the producer has stopped touching this object.
     *
     * Observing `done()` is not enough: the producer publishes the terminal state and only then
     * wakes the consumer, and freeing the sink in between is a use-after-free in the wake. The
     * producer's last act is to set a quiesced flag, and a held wake-up (hold()) is released only
     * after it was delivered; this waits for both. The windows are a few instructions, or for a
     * held wake-up the rest of a commit (or, with RADIANCE_SINK_WAKE_LATE, a host turn). */
    ~Sink();

    /* ------------------------------------------------------------------ producer: scheduler
     *
     * `quiet`: change the state without waking the consumer, for a caller that holds a wake-up
     * (hold()) and delivers it later. */

    /* Returns false only on overflow, which also marks the request failed. `lp` is the token's
     * logprobs when the request asked for them (enable_logprobs), and null otherwise. */
    bool push(int32_t token, const TokenLogprobs* lp = nullptr, bool quiet = false);

    /* Terminal and idempotent: the first call wins, so a cancel racing a natural stop does not
     * produce two finish reasons. */
    void finish(Finish f, bool quiet = false);
    /* `why` is a client-readable sentence that outlives the sink (a literal), or null. */
    void fail(int rad_status, const char* why = nullptr, bool quiet = false);

    /* A wake-up owed: the producer will call wake_held() once for this hold, and the sink is not
     * freed until it has. Taken while the request is live (its sink cannot be freed before it
     * is terminal), before any quiet call it covers. */
    void hold() { held_.fetch_add(1, std::memory_order_relaxed); }
    /* Delivers the wake-up and lets go; the producer's last touch for this hold. */
    void wake_held();
    /* Wake-ups sent, quiet calls excepted. Cumulative; for tests. */
    uint64_t wakes() const { return n_wakes_.load(std::memory_order_relaxed); }

    /* The scheduler polls this to learn the client hung up, then frees the blocks (spec §14).
     * IScheduler::cancel() also tells it; this is the cheap path with no lookup. */
    bool cancel_requested() const { return cancel_.load(std::memory_order_acquire); }

    /* Admission accounting, set once by the scheduler when the prompt is placed. */
    void set_prompt_stats(int32_t n_prompt, int32_t n_cached);

    /* Marks the first step the scheduler gives this request, where its prompt phase starts, so
     * queue time is not counted as prefill. A preempted request keeps its first mark. */
    void mark_admitted();
    /* One verify step: `n` draft tokens proposed, `accepted` taken. Summed per request for
     * /metrics' draft counters. */
    void add_drafts(int32_t n, int32_t accepted);
    /* Prompt tokens processed of `total`, `cached` of them from the prefix cache. Set at
     * admission and after every prefill step; streamed as llama-server's `prompt_progress` when
     * a request asks for it. A sink wakes its consumer for an advance only if want_progress() was
     * called (the request has return_progress, and its stream loop sends one chunk per advance);
     * any other sink stays silent, since for it progress ends no wait and a wake-up would cost
     * the scheduler a syscall and the consumer a wake-up that goes back to sleep. */
    void set_prompt_progress(int32_t processed, int32_t total, int32_t cached);
    /* Consumer, before the request is submitted: this sink's progress is streamed, so an advance
     * wakes it and wait() counts a progress the consumer has not yet read as ready. */
    void want_progress() { wants_progress_.store(true, std::memory_order_relaxed); }
    /* Reading the progress marks it as seen, so wait() does not return for it again. */
    int32_t progress_processed() const {
        const int32_t d = prog_done_.load(std::memory_order_acquire);
        prog_seen_.store(d, std::memory_order_relaxed);
        return d;
    }
    int32_t progress_total() const    { return prog_total_.load(std::memory_order_acquire); }
    int32_t progress_cached() const   { return prog_cached_.load(std::memory_order_acquire); }

    /* ------------------------------------------------------------------ consumer: HTTP */

    /* Copies up to `max` tokens out and returns how many; never blocks. With `alts`, token i's
     * n_alt alternatives go to alts[i * alt_width()], which needs room for max * alt_width(). */
    size_t read(SinkToken* out, size_t max, SinkAlt* alts = nullptr);

    /* Sleeps until there is something to read, the request is terminal, or `timeout_ms` elapses.
     * Returns true if there is now something to look at. */
    bool wait(int timeout_ms = RAD_SINK_POLL_MS);

    bool   done() const { return finish_.load(std::memory_order_acquire) != (int)Finish::None; }
    Finish finish_reason() const { return (Finish)finish_.load(std::memory_order_acquire); }
    int    status() const { return status_.load(std::memory_order_acquire); }
    const char* why() const { return why_.load(std::memory_order_acquire); }
    bool   overflowed() const { return overflow_.load(std::memory_order_acquire); }

    /* Called by the HTTP thread when the peer disappears. Frees nothing: the server also calls
     * IScheduler::cancel(id); this only stops the producer sooner. */
    void request_cancel();

    /* Timings, in steady-clock nanoseconds since the sink was constructed. -1 until observed. */
    int64_t t_first_token_ns() const { return t_first_.load(std::memory_order_acquire); }
    int64_t t_last_token_ns() const  { return t_last_.load(std::memory_order_acquire); }
    int64_t t_admitted_ns() const    { return t_admit_.load(std::memory_order_acquire); }
    int64_t age_ns() const;
    /* The steady clock at construction, which the times above count from; puts two sinks'
     * times on one axis. */
    int64_t t_start_ns() const { return t_start_ns_; }

    int64_t n_drafted() const        { return n_draft_.load(std::memory_order_acquire); }
    int64_t n_draft_accepted() const { return n_draft_acc_.load(std::memory_order_acquire); }

    int64_t n_produced() const { return (int64_t)head_.load(std::memory_order_acquire); }
    int32_t n_prompt() const { return n_prompt_.load(std::memory_order_acquire); }
    int32_t n_cached() const { return n_cached_.load(std::memory_order_acquire); }

    /* Allocates the alternatives ring, `n` per token, beside the token ring. Only requests that
     * ask for logprobs get one: at RAD_MAX_LOGPROBS it is twenty times the token ring. The
     * consumer calls this before handing the request to the scheduler. */
    void enable_logprobs(int n);
    int  alt_width() const { return alt_w_; }

    /* The engine's request id, so a dropped connection can reach IScheduler::cancel. */
    uint64_t id = 0;

    /* An embedding request's pooled vector; empty for generating requests. Written once by the
     * engine before the request finishes and read only after done(): finish()'s release store
     * and done()'s acquire load publish it. */
    void set_embedding(const float* v, int64_t n) { embd_.assign(v, v + n); }
    const std::vector<float>& embedding() const { return embd_; }

private:
    void notify();

    std::vector<SinkToken> ring_;
    size_t                 mask_ = 0;

    std::atomic<uint64_t> head_{0};      /* produced count; producer writes, both read */
    std::atomic<uint64_t> tail_{0};      /* consumed count; consumer writes, both read */

    std::atomic<int>      finish_{(int)Finish::None};
    std::atomic<int>      status_{RAD_OK};
    std::atomic<const char*> why_{nullptr};
    std::atomic<bool>     overflow_{false};
    std::atomic<bool>     cancel_{false};
    std::atomic<bool>     quiesced_{false};   /* the producer will not touch this object again */

    std::atomic<int64_t>  t_first_{-1};
    std::atomic<int64_t>  t_last_{-1};
    std::atomic<int64_t>  t_admit_{-1};
    std::atomic<int64_t>  n_draft_{0};
    std::atomic<int64_t>  n_draft_acc_{0};
    int64_t               t_start_ns_ = 0;

    std::atomic<int32_t>  n_prompt_{0};
    std::atomic<int32_t>  n_cached_{0};
    std::atomic<int32_t>  prog_done_{-1};
    std::atomic<int32_t>  prog_total_{0};
    std::atomic<int32_t>  prog_cached_{0};
    std::atomic<bool>     wants_progress_{false};
    mutable std::atomic<int32_t> prog_seen_{-1};   /* consumer: last progress read */
    std::vector<SinkAlt>  alts_;                 /* [capacity * alt_w_], parallel to ring_ */
    std::vector<int32_t>  alt_n_;                /* [capacity] */
    int                   alt_w_ = 0;
    std::vector<float>    embd_;

    /* The wake-up (see the top of this file): bumped by every notify; the consumer sleeps on it. */
    std::atomic<uint32_t> wake_{0};
    std::atomic<uint32_t> sleepers_{0};          /* consumers asleep on wake_, or about to be */
    std::atomic<uint32_t> held_{0};              /* hold()s not yet matched by wake_held() */
    std::atomic<uint64_t> n_wakes_{0};
};

/* The scheduler's call sites, so core/sched needs no casts. A null sink means nobody is
 * listening (an offline or benchmark request). */
inline bool sink_push(void* s, int32_t token, const TokenLogprobs* lp = nullptr,
                      bool quiet = false) {
    return s ? static_cast<Sink*>(s)->push(token, lp, quiet) : true;
}
inline void sink_finish(void* s, Finish f, bool quiet = false) {
    if (s) static_cast<Sink*>(s)->finish(f, quiet);
}
inline void sink_fail(void* s, int rad_status, const char* why = nullptr, bool quiet = false) {
    if (s) static_cast<Sink*>(s)->fail(rad_status, why, quiet);
}
inline void sink_hold(void* s) {
    if (s) static_cast<Sink*>(s)->hold();
}
inline void sink_wake_held(void* s) {
    if (s) static_cast<Sink*>(s)->wake_held();
}
inline bool sink_cancelled(const void* s) {
    return s && static_cast<const Sink*>(s)->cancel_requested();
}
inline void sink_prompt_stats(void* s, int32_t n_prompt, int32_t n_cached) {
    if (s) static_cast<Sink*>(s)->set_prompt_stats(n_prompt, n_cached);
}
inline void sink_admitted(void* s) {
    if (s) static_cast<Sink*>(s)->mark_admitted();
}
inline void sink_prompt_progress(void* s, int32_t processed, int32_t total, int32_t cached) {
    if (s) static_cast<Sink*>(s)->set_prompt_progress(processed, total, cached);
}
inline void sink_drafts(void* s, int32_t n, int32_t accepted) {
    if (s) static_cast<Sink*>(s)->add_drafts(n, accepted);
}
inline void sink_embedding(void* s, const float* v, int64_t n) {
    if (s) static_cast<Sink*>(s)->set_embedding(v, n);
}

}  /* namespace server */
}  /* namespace rad */
