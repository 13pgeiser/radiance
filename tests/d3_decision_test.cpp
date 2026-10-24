/* d3_decision_test.cpp -- vLLM Semantic Router's d3 code-readout decisions (/v1/systemone).
 *
 * The first case builds a d3 package (a tiny Qwen3.5 backbone, a short readout and the package's
 * decision_config.json) on the fly and starts the real radiance binary on it: the checkpoint
 * detection, the qwen35 plugin's dense noncausal attention, the readout head and the HTTP adapter
 * all run. The second is a property test of the mask, not a number match: with two documents that
 * share a prefix, a position in that prefix changes when the suffix changes only if the
 * full-attention layers are noncausal. The third compares d3_format.render's text for several
 * requests with the fixture recorded from /data/ref/d3_format.py. The fourth converts the same
 * tiny package to a container and checks the two serving paths agree. The last, when the real
 * checkpoint and the vendor's golden answers are present, serves /data/d3-edge and compares every
 * probability.
 */
#include "rad_test.h"
#include "tiny_model.h"

#include "server/systemone.h"

#include <nlohmann/json.hpp>

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/stat.h>

#include <algorithm>
#include <condition_variable>
#include <cstring>
#include <fstream>
#include <sstream>
#include <filesystem>
#include <mutex>
#include <thread>

using rad::server::ApiError;
using rad::server::DecisionConfig;
using rad::server::DecisionQuestion;
using rad::server::DecisionRequest;
using rad::server::parse_decision_request_d3;
using rad::server::d3_render_prompt;
using rad::server::decision_answer_d3;

namespace {

using ojson = nlohmann::ordered_json;
using json = nlohmann::json;

/* The tiny package's readout has six rows, enough for C(3) + a noul + a score of three. */
constexpr int kSmallCodes = 6;

std::string codes_json(int n) {
    ojson a = ojson::array();
    static const char* const kCodes[] = { "A", "B", "C", "D", "E", "F", "G", "H" };
    for (int i = 0; i < n; ++i) a.push_back(kCodes[i]);
    return a.dump();
}

/* A tiny qwen35 package with d3's decision_config.json and readout.safetensors. The backbone's
 * own lm_head is left in place: a d3 program must read the readout instead. */
std::string write_tiny_d3(const std::string& dir, const char* mode, uint64_t seed = 7) {
    tiny::Qwen35 s;
    s.layers = 4;
    s.hidden = 64;
    s.heads = 4;
    s.kv_heads = 4;
    s.head_dim = 32;
    s.ffn = 128;
    s.vocab = 320;
    s.interval = 2;
    s.seed = seed;
    if (!tiny::write_qwen35(dir, s)) return std::string();
    /* The real d3 package is a bare `language_model.*` trunk; the conditional-generation tiny
     * writer nests it under `model.`. Rename the tensors so the plugin's d3 prefix is exercised. */
    {
        auto ts = tiny::read_safetensors(dir + "/model.safetensors");
        if (ts.empty()) return std::string();
        for (tiny::Tensor& t : ts)
            if (t.name.rfind("model.language_model.", 0) == 0)
                t.name = t.name.substr(6);
        if (!tiny::write_safetensors(dir + "/model.safetensors", ts)) return std::string();
    }
    tiny::Rng r(seed + 1000);
    if (!tiny::write_safetensors(dir + "/readout.safetensors",
                                 { tiny::noise("weight", { kSmallCodes, s.hidden }, r, 0.5f,
                                               0.0f, "F32") }))
        return std::string();
    ojson c;
    c["format_version"] = 1;
    c["format_id"] = "d3-code-readout-v1";
    c["prompt"] = "d3";
    c["base_model"] = "tiny/qwen35";
    c["codes"] = ojson::parse(codes_json(kSmallCodes));
    ojson ids = ojson::array();
    for (int i = 0; i < kSmallCodes; ++i) ids.push_back(65 + i);
    c["token_ids"] = ids;
    c["temperature"] = 1.0;
    c["attention_mode"] = mode;
    c["pooling"] = "last";
    c["readout_dtype"] = "float32";
    if (!tiny::write_text(dir + "/decision_config.json", c.dump(2))) return std::string();
    return dir;
}

std::vector<std::string> engine_env(int vram_mib = 2048) {
    return { "ROCR_VISIBLE_DEVICES=99", "RADIANCE_HOST_VRAM_MIB=" + std::to_string(vram_mib),
             "OMP_WAIT_POLICY=passive", "OMP_NUM_THREADS=2",
             std::string("RADIANCE_HOME=") + RAD_E2E_HOME };
}

std::vector<std::string> engine_argv(const std::string& model,
                                     const std::vector<std::string>& args) {
    std::vector<std::string> a = { RAD_E2E_SERVER, "--model", model, "--kernels", "libref",
                                   "--debug-accept-reference-kernels" };
    a.insert(a.end(), args.begin(), args.end());
    return a;
}

struct Server {
    tiny::Child child;
    std::thread drain;
    std::mutex mu;
    std::condition_variable cv;
    std::string log;
    bool eof = false;
    int port = 0;

    bool start(const std::string& model, const std::vector<std::string>& args,
               const std::vector<std::string>& env = {}) {
        std::vector<std::string> a = { "--host", "127.0.0.1", "--port", "0" };
        a.insert(a.end(), args.begin(), args.end());
        if (!child.start(engine_argv(model, a), env.empty() ? engine_env() : env)) return false;
        drain = std::thread([this] {
            char buf[4096];
            for (;;) {
                const ssize_t n = ::read(child.fd, buf, sizeof buf);
                if (n < 0 && errno == EINTR) continue;
                std::lock_guard<std::mutex> lk(mu);
                if (n <= 0) { eof = true; cv.notify_all(); return; }
                log.append(buf, (size_t)n);
                cv.notify_all();
            }
        });
        static const std::string kTag = "listening on http://127.0.0.1:";
        std::unique_lock<std::mutex> lk(mu);
        cv.wait(lk, [&] { return eof || log.find(kTag) != std::string::npos; });
        const size_t at = log.find(kTag);
        if (at != std::string::npos) port = std::atoi(log.c_str() + at + kTag.size());
        return port > 0;
    }

    std::string output() {
        std::lock_guard<std::mutex> lk(mu);
        return log;
    }

    int stop() {
        if (child.pid <= 0) return -1;
        kill(child.pid, SIGTERM);
        if (drain.joinable()) drain.join();
        close(child.fd);
        child.fd = -1;
        std::string rest;
        return child.wait(&rest);
    }

    ~Server() {
        if (child.pid > 0) kill(child.pid, SIGKILL);
        if (drain.joinable()) drain.join();
    }
};

/* One POST on its own loopback connection. */
bool http_post(int port, const std::string& path, const std::string& body, int* status,
               std::string* out) {
    const int fd = ::socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if (fd < 0) return false;
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_port = htons((uint16_t)port);
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (::connect(fd, (sockaddr*)&a, sizeof a) != 0) { ::close(fd); return false; }
    std::string req = "POST " + path + " HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n"
                      "Content-Type: application/json\r\nContent-Length: " +
                      std::to_string(body.size()) + "\r\n\r\n" + body;
    for (size_t off = 0; off < req.size();) {
        const ssize_t n = ::send(fd, req.data() + off, req.size() - off, MSG_NOSIGNAL);
        if (n <= 0) { ::close(fd); return false; }
        off += (size_t)n;
    }
    std::string raw;
    char buf[16384];
    for (;;) {
        const ssize_t n = ::recv(fd, buf, sizeof buf, 0);
        if (n <= 0) break;
        raw.append(buf, (size_t)n);
    }
    ::close(fd);
    const size_t h = raw.find("\r\n\r\n");
    if (raw.compare(0, 9, "HTTP/1.1 ") != 0 || h == std::string::npos) return false;
    *status = std::atoi(raw.c_str() + 9);
    *out = raw.substr(h + 4);
    return true;
}

ojson systemone(int port, const ojson& body, int* status = nullptr) {
    int st = -1;
    std::string out;
    if (!http_post(port, "/v1/systemone", body.dump(), &st, &out)) return ojson();
    if (status) *status = st;
    return ojson::parse(out, nullptr, false);
}

const char* const kTinyRequest =
    R"({"state": "Is this a test?", "questions": {
        "kind": {"type": "choice", "instructions": "What is it?",
                 "criteria": {"one": "first", "two": "second", "three": null}},
        "yes": {"type": "noul", "instructions": "Is it a test?"},
        "how": {"type": "score", "instructions": "How much?",
                "criteria": ["low", "middle", "high"]}}})";

/* One question, so usage.input_tokens is exactly its prompt length. The concurrency case uses it
 * to size a step budget between one and two prompts. */
const char* const kTinyOneQuestion =
    R"({"state": "Is this a test?", "questions": {
        "yes": {"type": "noul", "instructions": "Is it a test?"}}})";

double sum_probabilities(const ojson& answer) {
    double sum = 0;
    for (auto it = answer["probabilities"].begin(); it != answer["probabilities"].end(); ++it)
        sum += it.value().get<double>();
    return sum;
}

}  /* namespace */

/* A d3 directory loads through the real checkpoint path and answers with a distribution over its
 * options. The second call is the first again, bit for bit: no state survives a question. */
TEST(a_tiny_d3_package_loads_and_answers) {
    tiny::TempDir d("d3syn");
    REQUIRE(d.ok());
    REQUIRE(!write_tiny_d3(d.path, "noncausal_full_attention").empty());
    Server s;
    REQUIRE(s.start(d.path, { "--max-model-len", "2048", "--max-num-batched-tokens", "1024" }));
    int status = 0;
    const ojson body = ojson::parse(kTinyRequest);
    const ojson first = systemone(s.port, body, &status);
    if (status != 200) fprintf(stderr, "    response: %s\n", first.dump().c_str());
    REQUIRE_EQ(status, 200);
    REQUIRE(first.contains("answers"));
    CHECK(first.contains("model"));
    const ojson& a = first["answers"];
    REQUIRE(a.contains("kind") && a.contains("yes") && a.contains("how"));
    CHECK_EQ(a["kind"]["type"].get<std::string>(), "choice");
    CHECK(a["kind"]["choice"].get<std::string>() == std::string("one") ||
          a["kind"]["choice"].get<std::string>() == std::string("two") ||
          a["kind"]["choice"].get<std::string>() == std::string("three"));
    CHECK_NEAR(sum_probabilities(a["kind"]), 1.0, 1e-6);
    CHECK_NEAR(sum_probabilities(a["how"]), 1.0, 1e-6);
    CHECK(a["yes"]["noul"].get<double>() >= 0.0 && a["yes"]["noul"].get<double>() <= 1.0);
    CHECK(a["how"]["score"].get<double>() >= 0.0 && a["how"]["score"].get<double>() <= 2.0);
    CHECK_EQ(first["usage"]["output_tokens"].get<int>(), 0);

    const ojson second = systemone(s.port, body, &status);
    REQUIRE_EQ(status, 200);
    CHECK_EQ(second.dump(), first.dump());

    /* The vision and video towers are out of scope, and a malformed question is the request's
     * error, not a crash. */
    ojson media = body;
    media["images"] = ojson::array({ "data:image/png;base64,AAAA" });
    systemone(s.port, media, &status);
    CHECK_EQ(status, 501);
    ojson malformed = ojson::parse(R"({"questions": {"q": {"instructions": "x"}}})");
    systemone(s.port, malformed, &status);
    CHECK_EQ(status, 400);
    CHECK_EQ(s.stop(), 0);
}

/* Several d3 decisions arriving at once under a step budget that holds two and not three. Each
 * prompt must be admitted whole or wait, never packed and cut. Every answer is 200 and equal to
 * the sequential one, which is the same body sent alone first. */
TEST(concurrent_d3_decisions_with_a_small_step_budget_all_answer) {
    tiny::TempDir d("d3conc");
    REQUIRE(d.ok());
    REQUIRE(!write_tiny_d3(d.path, "noncausal_full_attention").empty());
    const ojson body = ojson::parse(kTinyOneQuestion);

    /* Measure one prompt on a budget that is generous for a single question, then restart with
     * 2.5 times that prompt: two fit a step and the rest must wait for another. */
    int64_t prompt = 0;
    {
        Server s;
        REQUIRE(s.start(d.path, { "--max-model-len", "2048",
                                  "--max-num-batched-tokens", "1024" }));
        int status = 0;
        const ojson first = systemone(s.port, body, &status);
        if (status != 200) fprintf(stderr, "    response: %s\n", first.dump().c_str());
        REQUIRE_EQ(status, 200);
        REQUIRE(first.contains("usage"));
        prompt = first["usage"]["input_tokens"].get<int64_t>();
        REQUIRE(prompt > 0);
        CHECK_EQ(s.stop(), 0);
    }
    const int64_t budget = std::max<int64_t>(prompt * 5 / 2, 64);
    REQUIRE(budget < prompt * 3);   /* three prompts never share a step */

    /* A budget below one prompt is the request's error, answered 400 with the option to raise. */
    {
        const int64_t small = std::max<int64_t>(64, prompt * 3 / 4);
        REQUIRE(small < prompt);
        Server bad;
        REQUIRE(bad.start(d.path, { "--max-model-len", "2048",
                                    "--max-num-batched-tokens", std::to_string(small),
                                    "--no-prefix-cache" }));
        int status = 0;
        const ojson reply = systemone(bad.port, body, &status);
        CHECK_EQ(status, 400);
        CHECK(reply.dump().find("--max-num-batched-tokens") != std::string::npos);
        CHECK_EQ(bad.stop(), 0);
    }

    Server s;
    REQUIRE(s.start(d.path, { "--max-model-len", "2048",
                              "--max-num-batched-tokens", std::to_string(budget),
                              "--no-prefix-cache" }));
    const int n = 4;
    std::vector<ojson> sequential((size_t)n);
    for (int i = 0; i < n; ++i) {
        int status = 0;
        sequential[(size_t)i] = systemone(s.port, body, &status);
        if (status != 200)
            fprintf(stderr, "    sequential response: %s\n", sequential[(size_t)i].dump().c_str());
        REQUIRE_EQ(status, 200);
    }

    std::vector<int> status((size_t)n, -1);
    std::vector<ojson> answers((size_t)n);
    std::mutex mu;
    std::condition_variable cv;
    int ready = 0;
    bool go = false;
    std::vector<std::thread> threads;
    for (int i = 0; i < n; ++i) {
        threads.emplace_back([&, i] {
            {
                std::unique_lock<std::mutex> lk(mu);
                ++ready;
                cv.notify_all();
                cv.wait(lk, [&] { return go; });
            }
            answers[(size_t)i] = systemone(s.port, body, &status[(size_t)i]);
        });
    }
    {
        std::unique_lock<std::mutex> lk(mu);
        cv.wait(lk, [&] { return ready == n; });
        go = true;
        cv.notify_all();
    }
    for (std::thread& t : threads) t.join();

    for (int i = 0; i < n; ++i) {
        if (status[(size_t)i] != 200)
            fprintf(stderr, "    concurrent response %d: %s\n", i,
                    answers[(size_t)i].dump().c_str());
        CHECK_EQ(status[(size_t)i], 200);
        CHECK_EQ(answers[(size_t)i]["answers"].dump(),
                 sequential[(size_t)i]["answers"].dump());
    }
    CHECK_EQ(s.stop(), 0);
}

/* The mask, directly: two prompts share a prefix and differ only after it. At a prefix position,
 * a noncausal full-attention layer may read the different suffix, so the code distribution must
 * change; a causal one may not, so it must be byte-identical. Both runs use KLD mode, which asks
 * the plugin for the readout at every prompt position, not only the last. */
TEST(noncausal_full_attention_reads_the_suffix_and_causal_does_not) {
    tiny::TempDir root("d3mask");
    REQUIRE(root.ok());
    const std::string nc = root / "nc", causal = root / "causal";
    REQUIRE(mkdir(nc.c_str(), 0755) == 0);
    REQUIRE(mkdir(causal.c_str(), 0755) == 0);
    REQUIRE(!write_tiny_d3(nc, "noncausal_full_attention").empty());
    REQUIRE(!write_tiny_d3(causal, "causal").empty());

    const std::string prefix = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu ";
    const std::string suffix_a = "one two three four five six seven eight nine ten.";
    const std::string suffix_b = "red green blue cyan magenta yellow black white.";
    const std::string corpus = root / "corpus.jsonl";
    REQUIRE(tiny::write_text(corpus, json{ { "prompt", prefix + suffix_a }, { "source", "a" } }.dump() +
                                         "\n" +
                                         json{ { "prompt", prefix + suffix_b }, { "source", "b" } }.dump() +
                                         "\n"));
    const int64_t at = (int64_t)prefix.size() - 1;

    auto record = [&](const std::string& model, const std::string& out) {
        std::string log;
        const int st = tiny::run(engine_argv(model, { "--kld-record", out, "--kld-corpus", corpus,
                                                      "--no-prefix-cache",
                                                      "--max-num-batched-tokens", "512",
                                                      "--max-model-len", "2048" }),
                                 engine_env(), &log, 120);
        if (st != 0) fprintf(stderr, "    child exited %d:\n%s\n", st, log.c_str());
        return st;
    };
    auto row = [&](const std::string& out) -> std::pair<std::string, std::string> {
        const json m = json::parse(tiny::read_text(out + "/kld.json"), nullptr, false);
        if (!m.is_object()) throw std::runtime_error("no kld.json");
        const int64_t width = m["n_vocab"].get<int64_t>();
        const int64_t row0 = m["docs"][1]["row0"].get<int64_t>();
        const int64_t n = m["docs"][0]["tokens"].get<int64_t>();
        if (at < 0 || at >= n - 1) throw std::runtime_error("the prefix position is not scored");
        const std::string bytes = tiny::read_text(out + "/logp.f16");
        if (bytes.size() < (size_t)((row0 + at + 1) * width * 2))
            throw std::runtime_error("logp.f16 is short");
        const auto take = [&](int64_t r) {
            return bytes.substr((size_t)(r * width * 2), (size_t)(width * 2));
        };
        return std::pair<std::string, std::string>(take(at), take(row0 + at));
    };

    REQUIRE_EQ(record(nc, root / "nc_rec"), 0);
    REQUIRE_EQ(record(causal, root / "causal_rec"), 0);
    const auto p = row(root / "nc_rec");
    const auto q = row(root / "causal_rec");
    CHECK(p.first != p.second);           /* the suffix reached position `at` */
    CHECK_EQ(q.first, q.second);          /* and did not with a causal mask */
}

/* d3_format.render's text, from tests/data/d3/prompts.json, recorded once from the pure functions
 * in /data/ref/d3_format.py and the Qwen3.5 chat template's fixed wrapper. */
TEST(the_d3_prompt_text_matches_d3_format) {
    std::string text;
    {
        std::ifstream f(RAD_D3_FIXTURE);
        REQUIRE(f.good());
        std::stringstream ss;
        ss << f.rdbuf();
        text = ss.str();
    }
    const ojson cases = ojson::parse(text, nullptr, false);
    REQUIRE(cases.is_array());
    REQUIRE(!cases.empty());
    for (const ojson& c : cases) {
        ApiError err;
        const std::string got = d3_render_prompt(c["state"], c["question"],
                                                 c["codes"].get<std::vector<std::string>>(), &err);
        CHECK_EQ(got, c["prompt"].get<std::string>());
    }
}

/* One package, two paths: the checkpoint directory as it stands and a .rad rad-convert made from
 * it with --set decision.type=d3. The readout went into the container, and the answers agree. */
TEST(a_tiny_d3_container_and_directory_give_the_same_answers) {
    tiny::TempDir d("d3rad");
    REQUIRE(d.ok());
    const std::string src = d / "src";
    REQUIRE(mkdir(src.c_str(), 0755) == 0);
    REQUIRE(!write_tiny_d3(src, "noncausal_full_attention").empty());
    const std::string rad = d / "tiny-d3.rad";
    std::string log;
    const int st = tiny::run({ RAD_E2E_CONVERT, src, "-o", rad, "--kernels", "libref", "--set",
                               "decision.type=d3" },
                             engine_env(), &log, 120);
    if (st != 0) fprintf(stderr, "    rad-convert exited %d:\n%s\n", st, log.c_str());
    REQUIRE_EQ(st, 0);

    const ojson body = ojson::parse(kTinyRequest);
    Server a, b;
    REQUIRE(a.start(src, { "--max-model-len", "2048" }));
    REQUIRE(b.start(rad, { "--max-model-len", "2048" }));
    int sa = 0, sb = 0;
    const ojson ra = systemone(a.port, body, &sa);
    const ojson rb = systemone(b.port, body, &sb);
    REQUIRE_EQ(sa, 200);
    REQUIRE_EQ(sb, 200);
    CHECK_EQ(ra["answers"].dump(), rb["answers"].dump());
    CHECK_EQ(a.stop(), 0);
    CHECK_EQ(b.stop(), 0);
}

/* d3's answer formulas, hand-derived: a softmax at temperature 1, P(true) for a noul, the
 * expected level for a score, and one minus the normalised entropy for confidence. */
TEST(d3_answers_follow_the_vendors_formulas) {
    DecisionQuestion score;
    score.name = "s";
    score.type = "score";
    score.labels = { "0", "1", "2" };
    score.legend = { "low", "middle", "high" };
    score.candidates = { 0, 1, 2 };
    score.groups = { { 0 }, { 1 }, { 2 } };
    ojson a;
    ApiError err;
    REQUIRE_EQ(decision_answer_d3(score, { 0.0f, (float)std::log(2.0), 0.0f }, 1.0, &a, &err),
               RAD_OK);
    CHECK_NEAR(a["probabilities"]["0"].get<double>(), 0.25, 1e-6);
    CHECK_NEAR(a["probabilities"]["1"].get<double>(), 0.5, 1e-6);
    CHECK_NEAR(a["probabilities"]["2"].get<double>(), 0.25, 1e-6);
    CHECK_NEAR(a["score"].get<double>(), 1.0, 1e-6);
    const double entropy = -(0.25 * std::log(0.25) + 0.5 * std::log(0.5) +
                             0.25 * std::log(0.25));
    CHECK_NEAR(a["confidence"].get<double>(), 1.0 - entropy / std::log(3.0), 1e-6);
    CHECK_EQ(a["legend"]["1"].get<std::string>(), "middle");

    DecisionQuestion noul;
    noul.name = "n";
    noul.type = "noul";
    noul.labels = { "false", "true" };
    noul.candidates = { 0, 1 };
    noul.groups = { { 0 }, { 1 } };
    REQUIRE_EQ(decision_answer_d3(noul, { 0.0f, (float)std::log(3.0) }, 1.0, &a, &err), RAD_OK);
    CHECK_NEAR(a["noul"].get<double>(), 0.75, 1e-6);
    CHECK(!a.contains("probabilities"));
}

/* The real d3-edge checkpoint against the vendor's own CPU answers. `slow`: the 0.8B backbone runs
 * on libref. The golden's model field is not compared: radiance reports its served identifier. */
TEST(d3_edge_matches_the_vendors_golden) {
    const std::string model = "/data/d3-edge";
    const std::string golden_path = "/data/golden/d3_ref_edge.json";
    struct stat st {};
    if (::stat((model + "/decision_config.json").c_str(), &st) != 0 ||
        ::stat(golden_path.c_str(), &st) != 0)
        SKIP("the d3-edge checkpoint or its golden answers are not installed");

    std::string text;
    {
        std::ifstream f(golden_path);
        REQUIRE(f.good());
        std::stringstream ss;
        ss << f.rdbuf();
        text = ss.str();
    }
    const ojson golden = ojson::parse(text, nullptr, false);
    REQUIRE(golden.is_array());

    Server s;
    REQUIRE(s.start(model, { "--max-model-len", "4096", "--max-num-batched-tokens", "4096",
                             "--no-prefix-cache" },
                    engine_env(8192)));
    for (const ojson& c : golden) {
        int status = 0;
        const ojson reply = systemone(s.port, ojson::parse(c["request"].dump()), &status);
        if (status != 200) fprintf(stderr, "    response: %s\n", reply.dump().c_str());
        REQUIRE_EQ(status, 200);
        const ojson& want = c["answer"];
        CHECK_EQ(reply["model"].get<std::string>(), want["model"].get<std::string>());
        CHECK_EQ(reply["usage"]["input_tokens"].get<int64_t>(),
                 want["usage"]["input_tokens"].get<int64_t>());
        for (auto it = want["answers"].begin(); it != want["answers"].end(); ++it) {
            const std::string name = it.key();
            const ojson& w = it.value();
            REQUIRE(reply["answers"].contains(name));
            const ojson& got = reply["answers"][name];
            if (w["type"] == "choice") {
                CHECK_EQ(got["choice"].get<std::string>(), w["choice"].get<std::string>());
                for (auto p = w["probabilities"].begin(); p != w["probabilities"].end(); ++p) {
                    const double mine = got["probabilities"][p.key()].get<double>();
                    const double ref = p.value().get<double>();
                    if (std::fabs(mine - ref) > 0.03)
                        fprintf(stderr, "    %s/%s: ref %.9f ours %.9f\n", name.c_str(),
                                p.key().c_str(), ref, mine);
                    CHECK_NEAR(mine, ref, 0.03);
                }
            } else if (w["type"] == "noul") {
                const double mine = got["noul"].get<double>();
                const double ref = w["noul"].get<double>();
                if (std::fabs(mine - ref) > 0.03)
                    fprintf(stderr, "    %s: ref %.9f ours %.9f\n", name.c_str(), ref, mine);
                CHECK_NEAR(mine, ref, 0.03);
            }
        }
    }
    CHECK_EQ(s.stop(), 0);
}

RAD_TEST_MAIN()
