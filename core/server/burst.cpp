/* burst.cpp -- see burst.h. */
#include "burst.h"

#include "rad_internal.h"

#include <atomic>
#include <cerrno>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <unistd.h>

namespace rad {
namespace server {
namespace burst {

namespace {

/* An integer variable in [lo, hi]; `def` when unset or empty. A value that does not parse or is
 * out of range is refused with a warning naming the range, and the default stands. */
int64_t env_int(const char* name, int64_t def, int64_t lo, int64_t hi) {
    const char* v = std::getenv(name);
    if (!v || !*v) return def;
    char* end = nullptr;
    errno = 0;
    const long long x = std::strtoll(v, &end, 10);
    if (errno || end == v || *end || x < lo || x > hi) {
        RAD_WARN("%s=%s ignored: expected an integer in [%lld, %lld]", name, v, (long long)lo,
                 (long long)hi);
        return def;
    }
    return x;
}

/* Read at first use rather than at static initialisation, so a refusal is logged by a logger
 * that exists. The two settings a request or a worker consults are read once; the third is
 * asked for once, by the server's constructor. */
struct Settings {
    int parse_slots = 0;
    int http_nice = 0;
};

const Settings& settings() {
    static const Settings s = [] {
        Settings t;
        t.parse_slots = (int)env_int("RADIANCE_PARSE_SLOTS", 0, 0, 4096);
        t.http_nice   = (int)env_int("RADIANCE_HTTP_NICE", 0, 0, 19);
        return t;
    }();
    return s;
}

/* Moves the calling thread `by` nice levels from where it is. Linux keeps the nice value per
 * thread, so the process's other threads keep theirs. */
int renice_self(int by) {
    const id_t tid = (id_t)syscall(SYS_gettid);
    errno = 0;
    const int cur = getpriority(PRIO_PROCESS, tid);
    if (cur == -1 && errno) return -errno;
    int to = cur + by;
    if (to < -20) to = -20;
    if (to > 19) to = 19;
    return setpriority(PRIO_PROCESS, tid, to) == 0 ? 0 : -errno;
}

struct ParseGate {
    std::mutex              m;
    std::condition_variable cv;
    int                     busy = 0;
};

ParseGate& parse_gate() {
    static ParseGate g;
    return g;
}

}  /* namespace */

bool refuse_before_parse() { return env_int("RADIANCE_REFUSE_BEFORE_PARSE", 0, 0, 1) != 0; }
int  parse_slots()         { return settings().parse_slots; }

ParseSlot::ParseSlot(size_t body_bytes) {
    const int n = settings().parse_slots;
    if (n <= 0 || body_bytes < kHeavyBody) return;
    ParseGate& g = parse_gate();
    std::unique_lock<std::mutex> lk(g.m);
    g.cv.wait(lk, [&] { return g.busy < n; });
    ++g.busy;
    held_ = true;
}

void ParseSlot::release() {
    if (!held_) return;
    held_ = false;
    ParseGate& g = parse_gate();
    {
        std::lock_guard<std::mutex> lk(g.m);
        --g.busy;
    }
    g.cv.notify_one();
}

int ParseSlot::busy() {
    ParseGate& g = parse_gate();
    std::lock_guard<std::mutex> lk(g.m);
    return g.busy;
}

void http_worker() {
    const int by = settings().http_nice;
    if (by == 0) return;
    if (const int e = renice_self(by); e < 0) {
        /* Once: every worker would say the same. */
        static std::atomic<bool> said{false};
        if (!said.exchange(true))
            RAD_WARN("RADIANCE_HTTP_NICE=%d: the HTTP workers keep their priority: %s", by,
                     std::strerror(-e));
    }
}

std::string describe() {
    const Settings& t = settings();
    std::string s;
    auto add = [&](const char* name, int64_t v, bool set) {
        if (set) s += fmt("%s%s=%lld", s.empty() ? "" : ", ", name, (long long)v);
    };
    add("RADIANCE_PARSE_SLOTS", t.parse_slots, t.parse_slots > 0);
    add("RADIANCE_HTTP_NICE", t.http_nice, t.http_nice != 0);
    return s;
}

}  /* namespace burst */
}  /* namespace server */
}  /* namespace rad */
