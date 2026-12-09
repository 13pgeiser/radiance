/* hsdecide_test.cpp -- hs-decide-1-flash's prompt, answers and refusals (core/server/hsdecide.h),
 * against tests/data/golden/hsdecide_cases.json, which tests/mkhsdecidegolden.py makes from the
 * hindsight-decision package itself: every token id and every answer value, with no tokenizer and
 * no weights (each question's slot row is a fixed function of its index).
 */
#include "rad_test.h"
#include "server/hsdecide.h"

#include "util/json.h"

#include <cmath>
#include <cstdio>
#include <fstream>
#include <map>
#include <string>
#include <vector>

using namespace rad;
using namespace rad::server;

namespace {

const json& fixtures() {
    static const json f = [] {
        std::ifstream in(std::string(RAD_GOLDEN_FIXTURES) + "/hsdecide_cases.json");
        return json::parse(in);
    }();
    return f;
}

/* mkhsdecidegolden.py's FakeTok, rule for rule. */
struct FakeTok : ITokenizer {
    std::map<std::string, int32_t> whole;
    const std::vector<std::pair<std::string, int32_t>> specials = {
        { "<|endoftext|>", 256 }, { "<|im_start|>", 257 }, { "<|im_end|>", 258 } };
    FakeTok() {
        int32_t id = 300;
        for (const char* s : { "no", "No", " no", " No", "yes", "Yes", " yes", " Yes" }) whole[s] = id++;
        for (int i = 0; i < 26; ++i) {
            const char c = (char)('A' + i);
            whole[std::string(" ") + c] = 310 + i;
            for (int j = 0; j < 26; ++j) {
                const char d = (char)('A' + j);
                if ((c + d) % 7) whole[std::string{ c, d }] = 1000 + 26 * i + j;
                if ((3 * c + d) % 11) whole[std::string{ ' ', c, d }] = 2000 + 26 * i + j;
            }
        }
    }
    std::vector<int32_t> bytes(const std::string& s) const {
        std::vector<int32_t> v;
        for (unsigned char c : s) v.push_back((int32_t)c);
        return v;
    }
    std::vector<int32_t> seg(const std::string& s) const {
        auto it = whole.find(s);
        return it != whole.end() ? std::vector<int32_t>{ it->second } : bytes(s);
    }
    std::vector<int32_t> encode(const std::string& text, bool, bool parse_special) const override {
        bool has = false;
        for (const auto& sp : specials) has = has || text.find(sp.first) != std::string::npos;
        if (!parse_special) return has ? bytes(text) : seg(text);
        std::vector<int32_t> out;
        std::string rest = text;
        while (!rest.empty()) {
            size_t at = std::string::npos;
            const std::pair<std::string, int32_t>* hit = nullptr;
            for (const auto& sp : specials) {
                const size_t p = rest.find(sp.first);
                if (p < at) { at = p; hit = &sp; }
            }
            const std::string s = rest.substr(0, at);
            if (!s.empty()) { const auto v = seg(s); out.insert(out.end(), v.begin(), v.end()); }
            if (!hit) break;
            out.push_back(hit->second);
            rest = rest.substr(at + hit->first.size());
        }
        return out;
    }
    std::string decode(const std::vector<int32_t>&) const override { return ""; }
    int32_t eos() const override { return 256; }
    int32_t bos() const override { return -1; }
    std::unique_ptr<IDetokenizer> detokenizer(const std::vector<std::string>&,
                                              const std::vector<std::string>&) const override {
        return nullptr;
    }
};

}  /* namespace */

TEST(the_choice_codes_are_the_packages) {
    FakeTok tok;
    std::vector<std::string> codes;
    REQUIRE_EQ(hsdecide_codes(tok, &codes), RAD_OK);
    const json& want = fixtures()["pair_codes"];
    REQUIRE_EQ(codes.size(), want.size());
    size_t bad = 0;
    while (bad < codes.size() && codes[bad] == want[bad].get<std::string>()) ++bad;
    if (bad < codes.size())
        fprintf(stderr, "    code %zu: got '%s', want '%s'\n", bad, codes[bad].c_str(),
                want[bad].get<std::string>().c_str());
    CHECK(bad == codes.size());
}

TEST(every_fixture_request_renders_the_packages_ids) {
    FakeTok tok;
    std::vector<std::string> codes;
    REQUIRE_EQ(hsdecide_codes(tok, &codes), RAD_OK);
    size_t ci = 0;
    for (const json& c : fixtures()["cases"]) {
        ++ci;
        OaiLimits lim;
        lim.model_id = "hs-decide-1-flash";
        HsDecideRequest r;
        ApiError e;
        const int rc = parse_hsdecide_request(c["request"].dump(), tok, lim, "hs-decide-1-flash",
                                              codes, 131072, &r, &e);
        if (rc != RAD_OK)
            fprintf(stderr, "    case %zu refused: %s\n", ci, e.message.c_str());
        CHECK_EQ(rc, RAD_OK);
        if (rc != RAD_OK) continue;
        const std::vector<int32_t> want = c["ids"].get<std::vector<int32_t>>();
        if (r.ids != want) {
            size_t i = 0;
            while (i < r.ids.size() && i < want.size() && r.ids[i] == want[i]) ++i;
            fprintf(stderr, "    case %zu ids differ at %zu: got %lld, want %lld (%zu vs %zu)\n",
                    ci, i, i < r.ids.size() ? (long long)r.ids[i] : -1LL,
                    i < want.size() ? (long long)want[i] : -1LL, r.ids.size(), want.size());
        }
        CHECK(r.ids == want);
        CHECK_EQ((long long)r.trunk, c["trunk"].get<long long>());
        const json& gs = c["questions"];
        REQUIRE_EQ(r.questions.size(), gs.size());
        for (size_t k = 0; k < r.questions.size(); ++k) {
            const HsDecideQuestion& q = r.questions[k];
            const json& gq = gs[k];
            CHECK(q.name == gq["id"].get<std::string>());
            CHECK_EQ((long long)q.slot, gq["slot"].get<long long>());
            REQUIRE_EQ(q.groups.size(), gq["groups"].size());
            for (size_t j = 0; j < q.groups.size(); ++j) {
                std::vector<int32_t> mapped;
                for (size_t at : q.groups[j]) mapped.push_back(q.candidates[at]);
                const std::vector<int32_t> gw = gq["groups"][j].get<std::vector<int32_t>>();
                if (mapped != gw)
                    fprintf(stderr, "    case %zu question %zu group %zu differs\n", ci, k, j);
                CHECK(mapped == gw);
            }
        }
    }
}

TEST(every_fixture_answer_is_the_packages) {
    FakeTok tok;
    std::vector<std::string> codes;
    REQUIRE_EQ(hsdecide_codes(tok, &codes), RAD_OK);
    const std::vector<int32_t> cls = fixtures()["classifier_ids"].get<std::vector<int32_t>>();
    size_t ci = 0;
    for (const json& c : fixtures()["cases"]) {
        ++ci;
        OaiLimits lim;
        lim.model_id = "hs-decide-1-flash";
        HsDecideRequest r;
        ApiError e;
        REQUIRE_EQ(parse_hsdecide_request(c["request"].dump(), tok, lim, "hs-decide-1-flash",
                                          codes, 131072, &r, &e), RAD_OK);
        const json& answers = c["response"]["answers"];
        REQUIRE_EQ(r.questions.size(), c["questions"].size());
        for (size_t k = 0; k < r.questions.size(); ++k) {
            const HsDecideQuestion& q = r.questions[k];
            const json& want = answers[q.name];
            REQUIRE(want.is_object());
            const std::vector<double> row = c["rows"][k].get<std::vector<double>>();
            std::vector<double> logits;
            for (int32_t id : q.candidates) {
                size_t at = 0;
                while (at < cls.size() && cls[at] != id) ++at;
                REQUIRE(at < cls.size());
                logits.push_back(row[at]);
            }
            json a;
            const int rc = hsdecide_answer(q, logits, &a, &e);
            if (rc != RAD_OK)
                fprintf(stderr, "    case %zu question %zu refused: %s\n", ci, k, e.message.c_str());
            REQUIRE_EQ(rc, RAD_OK);
            CHECK(a["type"] == want["type"]);
            if (q.type == "noul") {
                CHECK_NEAR(a["noul"].get<double>(), want["noul"].get<double>(), 1e-9);
            } else {
                CHECK_NEAR(a["confidence"].get<double>(), want["confidence"].get<double>(), 1e-9);
                const json gp = a["probabilities"], wp = want["probabilities"];
                REQUIRE_EQ(gp.size(), wp.size());
                for (const auto& kv : wp.items()) {
                    if (!gp.contains(kv.key())) { CHECK(gp.contains(kv.key())); continue; }
                    CHECK_NEAR(gp[kv.key()].get<double>(), kv.value().get<double>(), 1e-9);
                }
                if (q.type == "choice") {
                    CHECK(a["choice"] == want["choice"]);
                } else {
                    CHECK_NEAR(a["score"].get<double>(), want["score"].get<double>(), 1e-9);
                    CHECK(a["legend"] == want["legend"]);
                }
            }
        }
    }
}

TEST(what_the_release_refuses_is_refused_and_too_much_is_max_tokens_exceeded) {
    FakeTok tok;
    std::vector<std::string> codes;
    REQUIRE_EQ(hsdecide_codes(tok, &codes), RAD_OK);
    auto refuse = [](const json& request, int64_t limit, std::vector<std::string>* codes_) {
        FakeTok t;
        OaiLimits lim;
        lim.model_id = "hs-decide-1-flash";
        HsDecideRequest r;
        ApiError e;
        const int rc = parse_hsdecide_request(request.dump(), t, lim, "hs-decide-1-flash", *codes_,
                                              limit, &r, &e);
        return std::make_pair(rc, e);
    };
    for (const json& c : fixtures()["invalid"]) {
        const std::string kind = c["kind"].get<std::string>();
        const std::pair<int, ApiError> got =
            refuse(c["request"], c["max_request_tokens"].get<int64_t>(), &codes);
        if (got.first >= 0) fprintf(stderr, "    %s was accepted\n", kind.c_str());
        CHECK(got.first < 0);
        if (kind == "overflow") {
            CHECK_EQ(got.second.status, 400);
            CHECK(got.second.code == "max_tokens_exceeded");
            CHECK(has(got.second.dump(), "max_tokens_exceeded"));
        } else if (kind == "unanswerable") {
            CHECK_EQ(got.second.status, 422);
        } else {
            CHECK_EQ(got.second.status, 400);
            CHECK(got.second.code.empty());
        }
    }
    {
        json qs = json::object();
        for (int i = 0; i <= (int)kMaxDecisionQuestions; ++i)
            qs["q" + std::to_string(i)] = { { "type", "noul" }, { "instructions", "Is it so?" } };
        const std::pair<int, ApiError> got = refuse({ { "state", "s" }, { "questions", qs } }, 131072, &codes);
        CHECK(got.first < 0);
        CHECK_EQ(got.second.status, 400);
        CHECK(got.second.code == "max_tokens_exceeded");
        CHECK(has(got.second.dump(), "max_tokens_exceeded"));
    }
    {
        json req = json::object();
        req["state"] = "s";
        req["questions"] = json::object();
        req["questions"]["a"] = { { "type", "noul" } };
        req["assets"] = json::object();
        req["assets"]["a"] = json::object();
        const std::pair<int, ApiError> got = refuse(req, 131072, &codes);
        CHECK(got.first < 0);
        CHECK_EQ(got.second.status, 422);
    }
}

RAD_TEST_MAIN()
