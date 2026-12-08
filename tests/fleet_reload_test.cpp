/* POST /admin/reload (Fleet::reload) restates what the front shows of each model without loading
 * one: here, the metadata its /v1/models cards carry. */
#include "rad_test.h"
#include "engine_priv.h"
#include "server/server.h"
#include "../core/fleet/fleet.cpp"
#include "cpp-httplib/httplib.h"

#include <fstream>
#include <thread>

namespace rad::fleet {
namespace {

struct FleetReloadTestAccess {
    static void reload_restates_metadata() {
        const std::string path = radtest::tmp_path("fleet-reload-metadata.yaml");
        const std::string head = "server: {host: 127.0.0.1, port: 0}\nmodels:\n";
        FleetConfig cfg;
        REQUIRE_EQ(parse(head + "  q: {model: /m/q.rad, aliases: [chat], metadata: {tier: slow}}\n",
                         "reload-metadata.yaml", &cfg), RAD_OK);
        cfg.path = path;
        Fleet fleet(cfg);
        for (const auto& e : cfg.models)
            fleet.front_.add(e.name, e.aliases, cfg.load_timeout_ms, false, {}, false, {}, {},
                             e.metadata);
        std::thread serve([&] { fleet.front_.run(); });
        for (int i = 0; i < 200 && !fleet.front_.port(); ++i)
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        REQUIRE(fleet.front_.port() > 0);
        httplib::Client client("127.0.0.1", fleet.front_.port());
        auto metadata = [&](const char* id) {
            const auto r = client.Get(std::string("/v1/models/") + id);
            if (!r || r->status != 200) return std::string("unanswered");
            const json card = json::parse(r->body, nullptr, false);
            return card.contains("metadata") ? card["metadata"].dump() : std::string();
        };
        CHECK_EQ(metadata("chat"), "{\"tier\":\"slow\"}");

        std::ofstream(path) << head << "  q: {model: /m/q.rad, aliases: [chat], metadata: {tier: fast}}\n"
                                       "  coding: {pool: [q], metadata: {tier: any}}\n";
        CHECK(fleet.reload().empty());
        CHECK_EQ(metadata("chat"), "{\"tier\":\"fast\"}");
        CHECK_EQ(metadata("coding"), "{\"tier\":\"any\"}");

        std::ofstream(path) << head << "  q: {model: /m/q.rad, aliases: [chat]}\n";
        CHECK(fleet.reload().empty());
        CHECK_EQ(metadata("q"), "");
        fleet.front_.stop();
        serve.join();
    }
};

}  // namespace
}  // namespace rad::fleet

TEST(reload_restates_metadata) {
    rad::fleet::FleetReloadTestAccess::reload_restates_metadata();
}

RAD_TEST_MAIN()
