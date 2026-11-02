/* hostthreads_test.cpp -- the host threads' settings (util/hostthreads.h): read once from the
 * environment, refused when they do not parse or are out of range, and applied per thread. */
#include "rad_test.h"

#include "runtime/rank_barrier.h"
#include "util/hostthreads.h"

#include <algorithm>
#include <cstdlib>
#include <string>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <thread>
#include <unistd.h>

namespace ht = rad::hostthreads;

namespace {
int my_nice() { return getpriority(PRIO_PROCESS, (id_t)syscall(SYS_gettid)); }
}  /* namespace */

/* One case: the settings are read once, at the first use of any, so every variable is set before
 * that use. */
TEST(the_host_thread_settings_come_from_the_environment_once) {
    setenv("RADIANCE_BARRIER_SPIN_US", "35", 1);
    setenv("RADIANCE_RANK_PREWAKE_US", "abc", 1);       /* not a number: refused, so off */
    setenv("RADIANCE_WAIT_SPIN_US", "40", 1);
    setenv("RADIANCE_ENGINE_NICE", "2", 1);             /* lowering needs no privilege */
    setenv("RADIANCE_CPU_DMA_LATENCY_US", "-5", 1);     /* out of range: refused, so none */

    CHECK_EQ(ht::barrier_spin_ns(), (int64_t)35000);
    CHECK_EQ(rad::RankBarrier(2).spin_ns(), (int64_t)35000);
    CHECK_EQ(ht::rank_prewake_ns(), (int64_t)0);
    /* Read once: a later change is not seen. */
    setenv("RADIANCE_BARRIER_SPIN_US", "99", 1);
    CHECK_EQ(ht::barrier_spin_ns(), (int64_t)35000);

    /* The wait poll is the engine threads' alone, and so is their nice. */
    CHECK_EQ(ht::wait_spin_ns(), (int64_t)0);
    std::thread([] {
        const int before = my_nice();
        CHECK_EQ(ht::wait_spin_ns(), (int64_t)0);
        ht::engine_thread();
        CHECK_EQ(ht::wait_spin_ns(), (int64_t)40000);
        CHECK_EQ(my_nice(), std::min(before + 2, 19));
    }).join();
    CHECK_EQ(ht::wait_spin_ns(), (int64_t)0);

    const std::string d = ht::describe();
    CHECK(d.find("RADIANCE_BARRIER_SPIN_US=35") != std::string::npos);
    CHECK(d.find("RADIANCE_WAIT_SPIN_US=40") != std::string::npos);
    CHECK(d.find("RADIANCE_ENGINE_NICE=2") != std::string::npos);
    CHECK(d.find("RADIANCE_RANK_PREWAKE_US") == std::string::npos);
    CHECK(d.find("RADIANCE_CPU_DMA_LATENCY_US") == std::string::npos);
    ht::hold_cpu_latency();                              /* refused: does nothing */
}

RAD_TEST_MAIN()
