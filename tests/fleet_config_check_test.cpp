/* Fleet::check, the validation POST /admin/reload/check answers with: reload's own checks on
 * candidate text, with the file on disk and the running fleet left as they were. */
#include "rad_test.h"
#include "../core/fleet/fleet.cpp"
#include <fstream>
#include <sstream>

namespace rad::fleet {
namespace {
struct FleetConfigCheckTestAccess {
    static void exercise() {
        const std::string original = "models:\n  primary:\n    model: /m/primary.rad\n";
        const std::string path = radtest::tmp_path("fleet-config-check.yaml");
        std::ofstream(path) << original;
        FleetConfig config;
        REQUIRE_EQ(parse(original, path, &config), RAD_OK);
        Fleet fleet(config);
        auto on_disk = [&] { std::stringstream s; s << std::ifstream(path).rdbuf(); return s.str(); };
        auto unchanged = [&] {
            CHECK_EQ(on_disk(), original);
            CHECK_EQ(fleet.models_.size(), (size_t)1);
            CHECK(fleet.find("primary") != nullptr);
            CHECK(fleet.find("secondary") == nullptr);
            CHECK_EQ(fleet.fc_.models.size(), (size_t)1);
        };

        FleetConfig nf;
        CHECK_EQ(fleet.check(original + "  secondary:\n    model: /m/secondary.rad\n", path, &nf), "");
        CHECK_EQ(nf.models.size(), (size_t)2);
        unchanged();

        /* Errors name the candidate as the caller does, not the file on disk. */
        const std::string typo = fleet.check(original + "    max-num-seq: 2\n", "<request body>", &nf);
        CHECK(typo.rfind("the file does not load: <request body>:4:", 0) == 0);
        CHECK(typo.find("max-num-seq") != std::string::npos);
        unchanged();

        CHECK_EQ(fleet.check("server:\n  port: 9999\n" + original, path, &nf),
                 "server: and cards: changes need a restart");
        unchanged();
    }
};
} // namespace
} // namespace rad::fleet
TEST(check_validates_candidate_text_without_touching_file_or_fleet) {
    rad::fleet::FleetConfigCheckTestAccess::exercise();
}
RAD_TEST_MAIN()
