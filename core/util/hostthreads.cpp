/* hostthreads.cpp -- see hostthreads.h. */
#include "util/hostthreads.h"

#include "rad_internal.h"

#include <atomic>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <unistd.h>

namespace rad {
namespace hostthreads {

namespace {

/* An integer variable in [lo, hi]; `def` when unset or empty. A value that does not parse or is
 * out of range is refused with a warning naming the range, and the default stands: a typo must
 * not silently become a spin of zero or of a second. */
int64_t env_int(const char* name, int64_t def, int64_t lo, int64_t hi, bool* set = nullptr) {
    if (set) *set = false;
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
    if (set) *set = true;
    return x;
}

/* Read at first use rather than at static initialisation, so a refusal is logged by a logger
 * that exists. */
struct Settings {
    bool    barrier_set = false;
    int64_t barrier_spin_us = 0;
    int64_t prewake_us = 0;
    int64_t wait_spin_us = 0;
    int     engine_nice = 0;
    int64_t cpu_latency_us = -1;
};

const Settings& settings() {
    static const Settings s = [] {
        Settings t;
        t.barrier_spin_us = env_int("RADIANCE_BARRIER_SPIN_US", 0, 0, 100000, &t.barrier_set);
        t.prewake_us      = env_int("RADIANCE_RANK_PREWAKE_US", 0, 0, 1000000);
        t.wait_spin_us    = env_int("RADIANCE_WAIT_SPIN_US", 0, 0, 100000);
        /* Relative, so up to 39 levels either way spans the whole range from anywhere. */
        t.engine_nice     = (int)env_int("RADIANCE_ENGINE_NICE", 0, -39, 39);
        t.cpu_latency_us  = env_int("RADIANCE_CPU_DMA_LATENCY_US", -1, 0, 2000000);
        return t;
    }();
    return s;
}

thread_local bool t_engine = false;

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

}  /* namespace */

int64_t barrier_spin_ns() { return settings().barrier_spin_us * 1000; }
int64_t rank_prewake_ns() { return settings().prewake_us * 1000; }
int64_t wait_spin_ns()    { return t_engine ? settings().wait_spin_us * 1000 : 0; }

void engine_thread() {
    t_engine = true;
    const int by = settings().engine_nice;
    if (by == 0) return;
    if (const int e = renice_self(by); e < 0) {
        /* Once: every rank thread would say the same. */
        static std::atomic<bool> said{false};
        if (!said.exchange(true))
            RAD_WARN("RADIANCE_ENGINE_NICE=%d: the engine threads keep their priority: %s%s", by,
                     std::strerror(-e),
                     e == -EPERM || e == -EACCES
                         ? " (raising a thread's priority needs CAP_SYS_NICE or RLIMIT_NICE: "
                           "docker run --cap-add SYS_NICE, systemd LimitNICE=)"
                         : "");
    }
}

void hold_cpu_latency() {
    const int64_t want = settings().cpu_latency_us;
    if (want < 0) return;
    static std::atomic<bool> done{false};
    if (done.exchange(true)) return;
    /* The request lasts while the descriptor is open. It is never closed, so it ends with the
     * process. The value is a binary s32 in microseconds (the kernel's pm_qos_interface). */
    const int fd = open("/dev/cpu_dma_latency", O_WRONLY | O_CLOEXEC);
    const int32_t us = (int32_t)want;
    if (fd < 0 || write(fd, &us, sizeof us) != (ssize_t)sizeof us) {
        const int e = errno;
        if (fd >= 0) close(fd);
        RAD_WARN("RADIANCE_CPU_DMA_LATENCY_US=%d: no CPU latency request: /dev/cpu_dma_latency: "
                 "%s%s", (int)us, std::strerror(e),
                 e == EACCES || e == EPERM
                     ? " (root only by default; disabling the deep idle states once does the same, "
                       "docs/PREPARING_YOUR_RIG.md)"
                     : "");
        return;
    }
    RAD_INFO("cpu: idle states slower than %d us to leave are off while the engine runs "
             "(RADIANCE_CPU_DMA_LATENCY_US)", (int)us);
}

std::string describe() {
    const Settings& t = settings();
    std::string s;
    auto add = [&](const char* name, int64_t v, bool set) {
        if (set) s += fmt("%s%s=%lld", s.empty() ? "" : ", ", name, (long long)v);
    };
    add("RADIANCE_BARRIER_SPIN_US", t.barrier_spin_us, t.barrier_set);
    add("RADIANCE_RANK_PREWAKE_US", t.prewake_us, t.prewake_us > 0);
    add("RADIANCE_WAIT_SPIN_US", t.wait_spin_us, t.wait_spin_us > 0);
    add("RADIANCE_ENGINE_NICE", t.engine_nice, t.engine_nice != 0);
    add("RADIANCE_CPU_DMA_LATENCY_US", t.cpu_latency_us, t.cpu_latency_us >= 0);
    return s;
}

}  /* namespace hostthreads */
}  /* namespace rad */
