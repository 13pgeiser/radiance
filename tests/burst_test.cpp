/* burst_test.cpp -- the settings that keep a burst's parsing off the step loop's cores
 * (server/burst.h): read from the environment, refused when they do not parse or are out of
 * range, and applied per thread. */
#include "rad_test.h"

#include "server/burst.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <string>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <thread>
#include <unistd.h>

namespace burst = rad::server::burst;

namespace {
int my_nice() { return getpriority(PRIO_PROCESS, (id_t)syscall(SYS_gettid)); }
}  /* namespace */

/* The server asks for the refusal once, when it is constructed: unset, 0, and a value that is not
 * 0 or 1 (refused, with a warning) leave it off. */
TEST(refusing_before_the_parse_is_off_unless_the_variable_says_1) {
    unsetenv("RADIANCE_REFUSE_BEFORE_PARSE");
    CHECK(!burst::refuse_before_parse());
    for (const char* v : { "", "0", "2", "-1", "yes", "1x" }) {
        setenv("RADIANCE_REFUSE_BEFORE_PARSE", v, 1);
        CHECK(!burst::refuse_before_parse());
    }
    setenv("RADIANCE_REFUSE_BEFORE_PARSE", "1", 1);
    CHECK(burst::refuse_before_parse());
    unsetenv("RADIANCE_REFUSE_BEFORE_PARSE");
}

/* The other two are read once, at the first use of either, so both are set before it. */
TEST(the_parse_bound_and_the_worker_nice_come_from_the_environment_once) {
    setenv("RADIANCE_PARSE_SLOTS", "1", 1);
    setenv("RADIANCE_HTTP_NICE", "3", 1);               /* lowering needs no privilege */

    CHECK_EQ(burst::parse_slots(), 1);
    /* Read once: a later change is not seen. */
    setenv("RADIANCE_PARSE_SLOTS", "7", 1);
    CHECK_EQ(burst::parse_slots(), 1);

    /* The nice is the worker thread's alone, and relative to where it started. */
    const int mine = my_nice();
    std::thread([&] {
        const int before = my_nice();
        burst::http_worker();
        CHECK_EQ(my_nice(), std::min(before + 3, 19));
    }).join();
    CHECK_EQ(my_nice(), mine);

    const std::string d = burst::describe();
    CHECK(d.find("RADIANCE_PARSE_SLOTS=1") != std::string::npos);
    CHECK(d.find("RADIANCE_HTTP_NICE=3") != std::string::npos);

    /* RADIANCE_PARSE_SLOTS=1: a second heavy body waits while one parses; a small one never
     * does, and a released slot lets the waiter in. */
    {
        burst::ParseSlot a(burst::ParseSlot::kHeavyBody);
        CHECK(a.held());
        CHECK_EQ(burst::ParseSlot::busy(), 1);
        burst::ParseSlot small(burst::ParseSlot::kHeavyBody - 1);
        CHECK(!small.held());
        std::atomic<bool> in{false};
        std::thread second([&] {
            burst::ParseSlot b(burst::ParseSlot::kHeavyBody);
            in.store(true);
        });
        std::this_thread::sleep_for(std::chrono::milliseconds(30));
        CHECK(!in.load());
        a.release();
        CHECK(!a.held());
        second.join();
        CHECK(in.load());
        CHECK_EQ(burst::ParseSlot::busy(), 0);
    }
}

RAD_TEST_MAIN()
