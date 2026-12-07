/* caps_cache_test.cpp -- capabilities remembered across restarts (core/fleet/caps_cache.h): a
 * model's last-open capabilities describe its cold card while its configuration and file are
 * unchanged, and nothing otherwise. No device, no model: a scratch file stands in for the weights. */
#include "rad_test.h"

#include "fleet/caps_cache.h"
#include "fleet/config.h"

#include <unistd.h>

#include <cstdio>
#include <fstream>
#include <string>

using namespace rad;

namespace {

std::string scratch(const char* tag) {
    return std::string("/tmp/rad_caps_cache_") + tag + "_" + std::to_string(::getpid());
}

void write(const std::string& path, const std::string& text) { std::ofstream(path) << text; }

}  // namespace

TEST(remembered_capabilities_follow_the_configuration_and_file) {
    const std::string weights = scratch("model"), file = scratch("cache");
    std::remove(file.c_str());
    write(weights, "weights");
    fleet::ModelEntry e;
    e.name = "painter";
    e.cfg.model = weights;
    e.args = { "--tp", "1" };
    const std::string caps = R"({"image_generation":true})";
    {
        fleet::CapsCache cache(file);
        CHECK(cache.recall(e).empty());
        cache.remember("painter", caps);
        cache.remember("unknown", caps);  /* never configured: not kept */
    }
    {
        fleet::CapsCache cache(file);
        CHECK_EQ(cache.recall(e), caps);
        fleet::ModelEntry other = e;
        other.name = "unknown";
        CHECK(cache.recall(other).empty());
        fleet::ModelEntry changed = e;
        changed.args = { "--tp", "2" };
        CHECK(cache.recall(changed).empty());
    }
    write(weights, "new weights");
    CHECK(fleet::CapsCache(file).recall(e).empty());
    CHECK(fleet::CapsCache("").recall(e).empty());
    std::remove(weights.c_str());
    std::remove(file.c_str());
}

RAD_TEST_MAIN()
