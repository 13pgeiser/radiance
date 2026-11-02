/* burst.h -- a burst of requests, and what keeps its parsing off the cores the step loop needs.
 *
 * A request body is parsed, rendered through the chat template, tokenised and its media prepared
 * on an HTTP worker, and only then does admit() ask whether the queue has room (server.cpp). A
 * burst beyond --max-queued-requests spends every refused request's parse on the same cores as the
 * step loop and the rank threads, which sleep most of a step and want a core within microseconds
 * of waking. Each setting below trades something for those threads' latency, so all three are off
 * until set (docs/GUIDE.md section 8), and none changes what a client is told except the first,
 * whose difference is stated:
 *
 *   RADIANCE_REFUSE_BEFORE_PARSE  1: a request that arrives while the admission queue has no place
 *                                 left at all is answered 429 before its body is parsed. A body
 *                                 the parse would refuse (malformed, a field out of range) is
 *                                 then told 429 too, until a place frees, not the parser's 400
 *   RADIANCE_PARSE_SLOTS          at most N request bodies of 64 KiB or more are parsed at once;
 *                                 a smaller one never waits
 *   RADIANCE_HTTP_NICE            each HTTP worker runs N nice levels (1-19) lower than it
 *                                 started, which needs no privilege
 *
 * Every variable is read once. A value that does not parse or is out of range is refused with a
 * warning naming the range, and the default stands.
 */
#pragma once
#include <cstddef>
#include <string>

namespace rad {
namespace server {
namespace burst {

/* RADIANCE_REFUSE_BEFORE_PARSE; false unless set to 1. Read on each call: the server asks once,
 * when it is constructed. */
bool refuse_before_parse();
/* RADIANCE_PARSE_SLOTS; 0 (no bound) unless set. */
int  parse_slots();

/* One of the RADIANCE_PARSE_SLOTS places, held around a request body's parse (the JSON, up to
 * three template renders, tokenisation and media preparation: tens of milliseconds of a core for a
 * cold long prompt). A burst of those beyond the cores takes the CPU the step loop and the rank
 * threads wake up to, and every running stream's step waits for it. With the bound set, a body of
 * kHeavyBody or more waits here, asleep, while N others parse; a smaller one (a short chat, a
 * probe) never waits. That trades the burst's own time to first token for the running streams'
 * steps. Released as soon as the parse is done, never held while the request is served. */
class ParseSlot {
public:
    static constexpr size_t kHeavyBody = 64 * 1024;
    explicit ParseSlot(size_t body_bytes);
    ~ParseSlot() { release(); }
    ParseSlot(const ParseSlot&) = delete;
    ParseSlot& operator=(const ParseSlot&) = delete;
    void release();
    bool held() const { return held_; }
    /* Places taken now, for tests. */
    static int busy();

private:
    bool held_ = false;
};

/* First thing on each HTTP worker: RADIANCE_HTTP_NICE, relative to the nice value the worker
 * started with (a thread inherits its creator's). */
void http_worker();

/* RADIANCE_PARSE_SLOTS and RADIANCE_HTTP_NICE when set, with their values, for the startup log;
 * empty when neither is. */
std::string describe();

}  /* namespace burst */
}  /* namespace server */
}  /* namespace rad */
