/* modernbert_e2e_test.cpp -- /v1/embeddings on a tiny ModernBertModel and /v1/classify on a tiny
 * ModernBertForSequenceClassification, end to end on the CPU.
 *
 * A tiny ModernBertModel (config.json saying model_type modernbert, model.safetensors with the
 * release's tensor names, and a byte tokenizer), converted with no flags and served by the
 * radiance binary on the host backend. The vectors are checked against
 * tests/data/golden/modernbert_tiny_embed.json, transformers' own ModernBertModel on the same
 * checkpoint in float32, made by tests/mkmodernbertgolden.py from the directory this test writes
 * (RAD_E2E_KEEP=1 keeps it). The golden carries the weights' hash, so a golden for other weights
 * is refused by name.
 *
 * What one run covers: rad-convert claiming a modernbert checkpoint; each input's sequence on the
 * embedding path; the encoder (its full and sliding layers, the two rotary thetas), its mean
 * pooling and the L2 normalisation on libref; and the capability report. The golden records how
 * far its rows sit from the same weights attending globally throughout, so a plugin that ignored
 * the sliding window could not pass here.
 */
#include "decision_e2e.h"

#include <sys/stat.h>

#include <cmath>
#include <fstream>

using namespace decision_e2e;

namespace {

struct TinyMb { bool classify; const char* pooling; const char* act; int64_t labels; };

/* A tiny ModernBERT in transformers' own layout: hidden 64 in one head of 64, feed-forward 96, three
 * layers (full, sliding, sliding over local_attention 8), the two rotary thetas different so a
 * swapped one shows. A ModernBertModel names its tensors bare; a ModernBertForSequenceClassification
 * puts the encoder under `model.` and adds head.dense, head.norm and classifier. Layer 0 has no
 * attn_norm. The byte tokenizer's <|im_start|> (257) and <|im_end|> (258) stand in for <bos>/<eos>. */
bool write_tiny_modernbert(const std::string& dir, const TinyMb& s, uint64_t seed) {
    const int64_t E = 64, F = 96, L = 3, V = 320;
    tiny::Rng r(seed);
    std::vector<tiny::Tensor> ts;
    const std::string p = s.classify ? "model." : "";
    auto gain = [&](const std::string& n, int64_t k) { ts.push_back(tiny::noise(n, { k }, r, 0.1f, 1.0f)); };
    auto lin = [&](const std::string& n, int64_t o, int64_t i, float g = 1.0f) {
        ts.push_back(tiny::linear(n, o, i, r, g));
    };
    ts.push_back(tiny::noise(p + "embeddings.tok_embeddings.weight", { V, E }, r, 1.0f));
    gain(p + "embeddings.norm.weight", E);
    for (int64_t l = 0; l < L; ++l) {
        const std::string b = p + "layers." + std::to_string(l) + ".";
        if (l > 0) gain(b + "attn_norm.weight", E);
        lin(b + "attn.Wqkv.weight", 3 * E, E);
        lin(b + "attn.Wo.weight", E, E);
        gain(b + "mlp_norm.weight", E);
        lin(b + "mlp.Wi.weight", 2 * F, E);
        lin(b + "mlp.Wo.weight", E, F);
    }
    gain(p + "final_norm.weight", E);
    if (s.classify) {
        lin("head.dense.weight", E, E);
        gain("head.norm.weight", E);
        lin("classifier.weight", s.labels, E, 4.0f);
        /* Near one, so a head that drops the bias is off by about one on every logit. */
        ts.push_back(tiny::noise("classifier.bias", { s.labels }, r, 0.1f, 1.0f));
    }
    json c;
    c["architectures"] = json::array({ s.classify ? "ModernBertForSequenceClassification" : "ModernBertModel" });
    c["model_type"] = "modernbert";
    c["vocab_size"] = V; c["hidden_size"] = E; c["intermediate_size"] = F;
    c["num_hidden_layers"] = L; c["num_attention_heads"] = 1; c["max_position_embeddings"] = 128;
    c["hidden_activation"] = s.act; c["classifier_activation"] = s.act; c["classifier_pooling"] = s.pooling;
    c["classifier_bias"] = false; c["norm_bias"] = false; c["attention_bias"] = false;
    c["mlp_bias"] = false; c["decoder_bias"] = true;
    c["norm_eps"] = 1e-5; c["layer_norm_eps"] = 1e-5;
    c["local_attention"] = 8; c["global_attn_every_n_layers"] = 3;
    c["layer_types"] = json::array({ "full_attention", "sliding_attention", "sliding_attention" });
    c["rope_parameters"] = { { "full_attention", { { "rope_theta", 160000 }, { "rope_type", "default" } } },
                             { "sliding_attention", { { "rope_theta", 10000 }, { "rope_type", "default" } } } };
    c["global_rope_theta"] = 160000.0; c["local_rope_theta"] = 10000.0;
    c["pad_token_id"] = 0; c["bos_token_id"] = 257; c["eos_token_id"] = 258;
    c["cls_token_id"] = 257; c["sep_token_id"] = 258;
    c["position_embedding_type"] = "sans_pos"; c["tie_word_embeddings"] = true; c["dtype"] = "float32";
    if (s.classify) {
        json id2 = json::object(), l2 = json::object();
        for (int64_t i = 0; i < s.labels; ++i) {
            id2[std::to_string(i)] = "LABEL_" + std::to_string(i);
            l2["LABEL_" + std::to_string(i)] = i;
        }
        c["id2label"] = id2; c["label2id"] = l2;
    }
    return tiny::write_checkpoint(dir, c, ts);
}

}  /* namespace */

TEST(a_modernbert_embedder_matches_transformers) {
    const bool keep = std::getenv("RAD_E2E_KEEP") != nullptr;
    tiny::TempDir dir{ "modernbert", keep };
    REQUIRE(dir.ok());
    const std::string ck = dir / "modernbert-tiny";
    REQUIRE_EQ(mkdir(ck.c_str(), 0755), 0);
    REQUIRE(write_tiny_modernbert(ck, { false, "mean", "gelu", 0 }, 21));
    if (keep)
        fprintf(stderr, "    the tiny ModernBERT (embed) is kept at %s (tests/mkmodernbertgolden.py)\n",
                ck.c_str());

    const std::string rad = dir / "modernbert-tiny.rad";
    std::string log;
    const int st = tiny::run({ RAD_E2E_CONVERT, ck, "-o", rad }, engine_env(), &log, 300);
    if (st != 0) fprintf(stderr, "    rad-convert exited %d:\n%s\n", st, tail(log).c_str());
    REQUIRE_EQ(st, 0);

    std::ifstream gf(RAD_MODERNBERT_GOLDENS "/modernbert_tiny_embed.json");
    if (!gf.is_open())
        fprintf(stderr, "    no golden at %s: run this test with RAD_E2E_KEEP=1, then "
                        "tests/mkmodernbertgolden.py on the kept directory\n",
                RAD_MODERNBERT_GOLDENS "/modernbert_tiny_embed.json");
    REQUIRE(gf.is_open());
    const json gold = json::parse(gf);
    const std::string wf = hex16(fnv1a(ck + "/model.safetensors"));
    if (gold["weights_fnv"] != wf)
        fprintf(stderr, "    the golden was made from other weights (%s here): regenerate it with "
                        "tests/mkmodernbertgolden.py\n", wf.c_str());
    REQUIRE(gold["weights_fnv"] == wf);

    Server s;
    REQUIRE(s.start(rad, { "--max-num-seqs", "4", "--max-num-batched-tokens", "512" }));
    int status = 0;
    double worst = 0.0;
    for (size_t i = 0; i < gold["inputs"].size(); ++i) {
        const json a = call(s.port, "POST", "/v1/embeddings",
                            json{ { "input", gold["inputs"][i] } }, &status);
        if (status != 200) fprintf(stderr, "    input %zu: HTTP %d %s\n", i, status, a.dump().c_str());
        CHECK_EQ(status, 200);
        if (status != 200) continue;
        const std::vector<double> got = a["data"][0]["embedding"].get<std::vector<double>>();
        const std::vector<double> want = gold["rows"][i].get<std::vector<double>>();
        CHECK_EQ(got.size(), want.size());
        if (got.size() != want.size()) continue;
        double dot = 0.0, na = 0.0, nb = 0.0, w = 0.0;
        for (size_t j = 0; j < got.size(); ++j) {
            dot += got[j] * want[j];
            na += got[j] * got[j];
            nb += want[j] * want[j];
            w = std::max(w, std::fabs(got[j] - want[j]));
        }
        const double cosine = dot / (std::sqrt(na) * std::sqrt(nb));
        fprintf(stderr, "    input %zu: cosine %.6f, largest difference %.4f\n", i, cosine, w);
        CHECK(cosine > 0.999);
        worst = std::max(worst, w);
    }
    CHECK(worst < 0.03);

    const json models = call(s.port, "GET", "/v1/models", json(), &status);
    CHECK_EQ(status, 200);
    CHECK(models["data"][0]["capabilities"]["embedding"] == true);

    CHECK_EQ(s.stop(), 0);
}

TEST(a_modernbert_classifier_matches_transformers) {
    const bool keep = std::getenv("RAD_E2E_KEEP") != nullptr;
    tiny::TempDir dir{ "modernbert-cls", keep };
    REQUIRE(dir.ok());
    const std::string ck = dir / "modernbert-tiny-cls";
    REQUIRE_EQ(mkdir(ck.c_str(), 0755), 0);
    REQUIRE(write_tiny_modernbert(ck, { true, "cls", "gelu_pytorch_tanh", 3 }, 22));
    if (keep)
        fprintf(stderr, "    the tiny ModernBERT (classify) is kept at %s (tests/mkmodernbertgolden.py)\n",
                ck.c_str());

    const std::string rad = dir / "modernbert-tiny-cls.rad";
    std::string log;
    const int st = tiny::run({ RAD_E2E_CONVERT, ck, "-o", rad }, engine_env(), &log, 300);
    if (st != 0) fprintf(stderr, "    rad-convert exited %d:\n%s\n", st, tail(log).c_str());
    REQUIRE_EQ(st, 0);

    std::ifstream gf(RAD_MODERNBERT_GOLDENS "/modernbert_tiny_classify.json");
    if (!gf.is_open())
        fprintf(stderr, "    no golden at %s: run this test with RAD_E2E_KEEP=1, then "
                        "tests/mkmodernbertgolden.py on the kept directory\n",
                RAD_MODERNBERT_GOLDENS "/modernbert_tiny_classify.json");
    REQUIRE(gf.is_open());
    const json gold = json::parse(gf);
    CHECK(gold["window_sensitivity"].get<double>() > 1.0);
    const std::string wf = hex16(fnv1a(ck + "/model.safetensors"));
    if (gold["weights_fnv"] != wf)
        fprintf(stderr, "    the golden was made from other weights (%s here): regenerate it with "
                        "tests/mkmodernbertgolden.py\n", wf.c_str());
    REQUIRE(gold["weights_fnv"] == wf);

    Server s;
    REQUIRE(s.start(rad, { "--max-num-seqs", "4", "--max-num-batched-tokens", "512" }));
    int status = 0;
    for (size_t i = 0; i < 3 && i < gold["inputs"].size(); ++i) {
        const json a = call(s.port, "POST", "/v1/classify",
                            json{ { "input", gold["inputs"][i] }, { "use_activation", false } },
                            &status);
        if (status != 200) fprintf(stderr, "    input %zu: HTTP %d %s\n", i, status, a.dump().c_str());
        CHECK_EQ(status, 200);
        if (status != 200) continue;
        const std::vector<double> got = a["data"][0]["probs"].get<std::vector<double>>();
        const std::vector<double> want = gold["rows"][i].get<std::vector<double>>();
        CHECK_EQ(got.size(), want.size());
        if (got.size() != want.size()) continue;
        size_t got_top = 0, want_top = 0;
        for (size_t k = 0; k < got.size(); ++k) {
            fprintf(stderr, "    input %zu logit %zu: got %.5f, want %.5f\n", i, k, got[k], want[k]);
            /* bf16 against float32. The encoder's rounding, about 1.5% a coordinate, reaches a logit through
             * a classifier of gain 4: PyTorch's own bfloat16 model is off by 0.05 rms and up to 0.08 on these
             * rows. 0.25 is five times that rms, a quarter of what a dropped bias moves a logit, and a
             * twentieth of what attending globally in a sliding layer does (the golden's window_sensitivity). */
            CHECK(std::fabs(got[k] - want[k]) < 0.25);
            if (got[k] > got[got_top]) got_top = k;
            if (want[k] > want[want_top]) want_top = k;
        }
        CHECK_EQ(got_top, want_top);
    }

    CHECK_EQ(s.stop(), 0);
}

RAD_TEST_MAIN()
