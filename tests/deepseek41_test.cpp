/* deepseek41_test.cpp -- DeepSeek-V4.1's declared caches under --kv-cache-dtype, asserted statically
 * against the recording builder of arch_fakes.h. */
#define RAD_ARCH_NO_EXPORTS 1

#include "arch_fakes.h"

#include <cstring>
#include <map>
#include <string>

/* ==================================================================== the plugin under test */

/* The chat format is not exercised here; the step only for looped depth. */
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#include "../arch/deepseek41/deepseek41.cpp"
#pragma GCC diagnostic pop

namespace {

/* A small DeepSeek-V4.1 in llama.cpp's GGUF keys: three layers at compress ratios 0, r, r (the kv
 * and index source at layer 1), the 512-wide latent and 128-wide index keys the kernels serve,
 * everything else narrow (an expert whole 128 x 128 scale blocks on each of three ranks). Two
 * output groups, so a third rank is attention-zero. One ratio a model: the recording builder has
 * one block size for every group, and a compressed group's must be its ratio. */
struct Ds41Meta {
    std::vector<std::string> k, v;
    std::vector<const char*> kp, vp;
    RadModelMeta meta{};
    /* `vision_cfg`: the config's vision_config stated, as in a container converted without the
     * tower's weights. `dspark`: one DSpark stage (blk.3) proposing blocks of 3, fed from layers
     * 1 and 2. `n_layer`: layers at ratios 0, r, r, ... (looped depth takes 4). */
    explicit Ds41Meta(int r, bool vision_cfg = false, bool dspark = false, int n_layer = 3) {
        std::string ratios = "0";
        for (int l = 1; l < n_layer; ++l) ratios += "," + std::to_string(r);
        const std::string layers = std::to_string(n_layer);
        const std::pair<const char*, const char*> kv[] = {
            { "deepseek41.block_count", layers.c_str() },
            { "deepseek41.embedding_length", "256" },
            { "deepseek41.attention.head_count", "4" },
            { "deepseek41.attention.key_length", "512" },
            { "deepseek41.rope.dimension_count", "64" },
            { "deepseek41.attention.q_lora_rank", "64" },
            { "deepseek41.attention.output_group_count", "2" },
            { "deepseek41.attention.output_lora_rank", "64" },
            { "deepseek41.attention.sliding_window", "128" },
            { "deepseek41.expert_count", "12" },
            { "deepseek41.expert_used_count", "2" },
            { "deepseek41.expert_feed_forward_length", "384" },
            { "deepseek41.hyper_connection.count", "4" },
            { "deepseek41.hyper_connection.sinkhorn_iterations", "3" },
            { "deepseek41.hyper_connection.epsilon", "1e-6" },
            { "deepseek41.attention.indexer.head_count", "4" },
            { "deepseek41.attention.indexer.key_length", "128" },
            { "deepseek41.attention.indexer.top_k", "64" },
            { "deepseek41.attention.compress_rope_freq_base", "160000" },
            { "deepseek41.attention.compress_ratios", ratios.c_str() },
            { "deepseek41.attention.kv_source_layers", "1" },
            { "deepseek41.attention.indexer.source_layers", "1" },
        };
        for (const auto& e : kv) { k.push_back(e.first); v.push_back(e.second); }
        if (vision_cfg) { k.push_back("vision_config.hidden_size"); v.push_back("1152"); }
        if (dspark) {
            const std::pair<const char*, const char*> dk[] = {
                { "deepseek41.nextn_predict_layers", "1" },
                { "deepseek41.dspark.block_size", "3" },
                { "deepseek41.dspark.noise_token_id", "5" },
                { "deepseek41.dspark.target_layers", "1,2" },
                { "deepseek41.dspark.markov_rank", "32" },
            };
            for (const auto& e : dk) { k.push_back(e.first); v.push_back(e.second); }
        }
        for (size_t i = 0; i < k.size(); ++i) { kp.push_back(k[i].c_str()); vp.push_back(v[i].c_str()); }
        meta.arch_id = "deepseek41";
        meta.n_layers = n_layer;
        meta.n_embd = 256;
        meta.n_head = 4;
        meta.n_head_kv = 1;
        meta.head_dim = 512;
        meta.n_vocab = 1200;
        meta.n_expert = 12;
        meta.n_expert_used = 2;
        meta.n_expert_shared = 1;
        meta.rms_eps = 1e-6f;
        meta.rope_theta = 10000.0f;
        meta.n_kv = (int)kp.size();
        meta.kv_key = kp.data();
        meta.kv_val = vp.data();
    }
};

/* The routed experts as plain bf16 planes: the bf16 grouped GEMMs on the bf16 activation. */
void ds41_encs(RadBuilder& b) {
    const RadEncoding plain = rad_enc_plain(RAD_BF16);
    b.encs = { { "ffn_gate_up_exps", plain }, { "ffn_down_exps", plain } };
}

RadBuildCtx ds41_ctx(int kv_dtype, int rank, int world) {
    RadBuildCtx c{};
    c.rank = rank;
    c.world_size = world;
    c.max_tok = 64;
    c.max_seqs = 2;
    c.max_ctx = 4096;
    c.max_spec = 0;
    c.kv_dtype = kv_dtype;
    return c;
}

/* Ops of a sizing declare at `R` tokens that differ from the real declare's: another op at the same
 * index, or a fixed parameter that moved (a capacity -- qsa_work's work -- may only be no larger),
 * as the core checks them. Each is printed. */
int ops_differing(const RadBuilder& full, const RadBuilder& small, int64_t R) {
    if (small.ops.size() != full.ops.size()) {
        fprintf(stderr, "    R %lld: %zu ops, real %zu\n", (long long)R, small.ops.size(), full.ops.size());
        return 1;
    }
    int differ = 0;
    for (size_t i = 0; i < full.ops.size(); ++i) {
        if (small.ops[i].op != full.ops[i].op) {
            fprintf(stderr, "    R %lld: op %zu is '%s', real '%s'\n", (long long)R, i, small.ops[i].op.c_str(),
                    full.ops[i].op.c_str());
            ++differ;
            continue;
        }
        if (small.ops[i].p.size() != full.ops[i].p.size()) {
            ++differ;
            continue;
        }
        for (size_t k = 0; k < full.ops[i].p.size(); ++k) {
            const RecParam& a = full.ops[i].p[k];
            const RecParam& b = small.ops[i].p[k];
            if (a.kind == RAD_P_RANGE) continue;
            if (full.ops[i].op == "qsa_work" && a.key == "work" && b.ival <= a.ival) continue;
            if (a.ival != b.ival || a.sval != b.sval || a.dval != b.dval) {
                fprintf(stderr, "    R %lld: op %zu '%s' param '%s': %lld real, %lld small\n", (long long)R, i,
                        full.ops[i].op.c_str(), a.key.c_str(), a.ival, b.ival);
                ++differ;
            }
        }
    }
    return differ;
}

}  // namespace

/* --kv-cache-dtype fp8 narrows the compressed latent and index-key groups alone to block-scaled
 * E4M3 entries: each group is E4M3 at the entry's bytes (544 latent, 144 index keys, over 2r halves
 * of the r slots of a block), every entry_store packs in its group's format and every reader
 * (attn_sparse_sink at ratio > 0, index_score) names it. The window and the compressor's tail keep
 * bf16 and f32, and bf16 (or no dtype) declares the bf16 groups with no format anywhere. The
 * attention-zero rank (rank 2 of 3: two output groups) declares the same groups and stores. */
TEST(ds41_fp8_kv_cache_narrows_the_latent_and_index_groups_only) {
    for (int r : { 1, 2 })
    for (int world : { 1, 3 })
        for (int kv_dtype : { (int)RAD_DT_INVALID, (int)RAD_BF16, (int)RAD_F8E4M3 }) {
            Ds41Meta dm(r);
            const bool narrow = kv_dtype == RAD_F8E4M3;
            const int rank = world - 1;
            RadBuilder b;
            b.kv_block = r;
            ds41_encs(b);
            const RadBuildCtx build = ds41_ctx(kv_dtype, rank, world);
            int rc = RAD_OK;
            const std::string err = stderr_of([&] { rc = deepseek41::declare(&b, &dm.meta, &build); });
            if (rc != RAD_OK) std::fprintf(stderr, "%s", err.c_str());
            REQUIRE_EQ(rc, RAD_OK);
            std::map<std::string, const RecKV*> groups;
            for (const auto& g : b.kv_groups) groups[g.name] = &g;
            {
                const std::string cn = "kv_compressed_r" + std::to_string(r);
                const std::string in = "kv_index_r" + std::to_string(r);
                REQUIRE(groups.count(cn) && groups.count(in));
                const RecKV* cg = groups[cn];
                const RecKV* ig = groups[in];
                CHECK_EQ(cg->d.dtype, narrow ? (uint32_t)RAD_F8E4M3 : (uint32_t)RAD_BF16);
                CHECK_EQ(cg->d.head_dim, (narrow ? 544 : 512) / r / 2);
                CHECK_EQ(ig->d.dtype, narrow ? (uint32_t)RAD_F8E4M3 : (uint32_t)RAD_BF16);
                CHECK_EQ(ig->d.head_dim, (narrow ? 144 : 128) / r / 2);
            }
            REQUIRE(groups.count("kv_window"));
            CHECK_EQ(groups["kv_window"]->d.dtype, (uint32_t)RAD_BF16);
            if (r > 1) {           /* the compressor's ring of a ratio above 1 */
                REQUIRE(groups.count("kv_comp_tail_r2"));
                CHECK_EQ(groups["kv_comp_tail_r2"]->d.dtype, (uint32_t)RAD_F32);
            }
            int lat_st = 0, idx_st = 0, attn_c = 0, attn_w = 0, scores = 0, bad = 0;
            for (const auto& o : b.ops) {
                if (o.op == "entry_store") {
                    const long long n = pint(&o, "n");
                    const std::string want = !narrow ? "<absent>" : (n == 512 ? "e4m3_e4m3_16" : "e4m3_ue8m0_32");
                    lat_st += n == 512;
                    idx_st += n == 128;
                    if (pstr(&o, "format") != want) ++bad;
                } else if (o.op == "attn_sparse_sink") {
                    const bool comp = pint(&o, "ratio") > 0;
                    (comp ? attn_c : attn_w) += 1;
                    if (pstr(&o, "latent_format") != (narrow && comp ? "e4m3_e4m3_16" : "<absent>")) ++bad;
                } else if (o.op == "index_score") {
                    ++scores;
                    if (pstr(&o, "key_format") != (narrow ? "e4m3_ue8m0_32" : "<absent>")) ++bad;
                }
            }
            CHECK_EQ(bad, 0);
            CHECK_EQ(lat_st, 1);   /* one store a kv source (layer 1) */
            CHECK_EQ(idx_st, 1);
            if (rank == 0) {       /* an attention rank reads them: 2 compressing layers, 1 window-only,
                                    * the index source's runs of rows scored */
                CHECK_EQ(attn_c, 2);
                CHECK_EQ(attn_w, 1);
                CHECK(scores >= 1);
            }
            bool noted = false;
            for (const auto& n : b.notes) noted |= n.find("KV cache fp8") != std::string::npos;
            CHECK_EQ(noted, narrow);
        }
}

/* Text-only serving (max_enc_patches 0, which the engine sets when the container has no tower's
 * weights) declares no image-span router correction, even when the metadata states a
 * vision_config: such a container carries no exp_probs_b_vl, and its routers read the text bias. */
TEST(ds41_text_only_serving_declares_no_image_span_router_bias) {
    for (bool vision_cfg : { false, true }) {
        Ds41Meta dm(2, vision_cfg);
        RadBuilder b;
        b.kv_block = 2;
        ds41_encs(b);
        const RadBuildCtx build = ds41_ctx(RAD_BF16, 0, 1);
        int rc = RAD_OK;
        const std::string err = stderr_of([&] { rc = deepseek41::declare(&b, &dm.meta, &build); });
        if (rc != RAD_OK) std::fprintf(stderr, "%s", err.c_str());
        REQUIRE_EQ(rc, RAD_OK);
        int text = 0, image = 0;
        for (const auto& w : b.weights) {
            const std::string& n = w.name;
            const auto ends = [&](const char* t) {
                const size_t m = std::strlen(t);
                return n.size() >= m && n.compare(n.size() - m, m, t) == 0;
            };
            text += ends(".glm_router.correction");
            image += ends(".glm_router.correction_vl");
        }
        CHECK(text > 0);
        CHECK_EQ(image, 0);
    }
}

/* The file stager reads a routed layer's file-tier experts by the layer's routing counts, copied
 * back at its first expert op from the buffer the last route report named. It takes them only from
 * a RAD_BUF_PERSIST buffer, whose address is the same in every pass (Ctx::route_counts_device), and
 * reads every layer whole otherwise: all of a rank's on-disk experts, every decode step. The trunk's
 * counts are declared persistent, at one rank and at three. */
TEST(ds41_routing_counts_are_persistent_so_the_file_stager_reads_only_what_routes) {
    for (int world : { 1, 3 }) {
        Ds41Meta dm(2);
        RadBuilder b;
        b.kv_block = 2;
        ds41_encs(b);
        const RadBuildCtx build = ds41_ctx(RAD_BF16, world - 1, world);
        int rc = RAD_OK;
        const std::string err = stderr_of([&] { rc = deepseek41::declare(&b, &dm.meta, &build); });
        if (rc != RAD_OK) std::fprintf(stderr, "%s", err.c_str());
        REQUIRE_EQ(rc, RAD_OK);
        int n = 0;
        for (const auto& buf : b.bufs) {
            const std::string& s = buf.name;
            const std::string tail = "expert_counts";
            if (s.size() < tail.size() || s.compare(s.size() - tail.size(), tail.size(), tail) != 0)
                continue;
            CHECK_EQ(buf.d.kind, (int)RAD_BUF_PERSIST);
            ++n;
        }
        CHECK(n >= 1);
    }
}

/* Only bf16 and fp8 caches are served; the probe says fp8 is one. */
TEST(ds41_kv_cache_dtypes_other_than_bf16_and_fp8_are_refused) {
    Ds41Meta dm(2);
    for (int kv_dtype : { (int)RAD_I8, (int)RAD_F16 }) {
        RadBuilder b;
        b.kv_block = 2;
        ds41_encs(b);
        const RadBuildCtx build = ds41_ctx(kv_dtype, 0, 1);
        int rc = RAD_OK;
        const std::string err = stderr_of([&] { rc = deepseek41::declare(&b, &dm.meta, &build); });
        CHECK_EQ(rc, RAD_E_UNSUPPORTED);
        CHECK(err.find("--kv-cache-dtype") != std::string::npos);
    }
    RadArchProbe pb{};
    REQUIRE_EQ(deepseek41::probe(&dm.meta, &pb), RAD_OK);
    CHECK_EQ(pb.kv_fp8_ok, 1);
}

/* The engine's arena levels declare again at a smaller max_tok (RadBuildCtx::shape_probe): the
 * plugin offers it (probe), a sizing declare leaves the real declare's model in place (the step
 * reads it), names the same buffers with the same widths and no more rows, and keeps the
 * compressor's work rows (comp_stage, comp_page, comp_bpos and the compressed rows the step issues
 * at the real m.work) at their full height. */
TEST(ds41_sizing_declares_keep_the_real_model_and_the_work_rows) {
    {
        Ds41Meta dm(2);
        RadArchProbe pb{};
        REQUIRE_EQ(deepseek41::probe(&dm.meta, &pb), RAD_OK);
        CHECK_EQ(pb.shape_probe_ok, 1);
    }
    for (int world : { 1, 3 }) {
        Ds41Meta dm(2);
        const int rank = world - 1;
        RadBuildCtx c = ds41_ctx(RAD_BF16, rank, world);
        c.max_tok = 512;
        RadBuilder full;
        full.kv_block = 2;
        ds41_encs(full);
        REQUIRE_EQ(deepseek41::declare(&full, &dm.meta, &c), RAD_OK);
        const deepseek41::Model* real = deepseek41::models[rank].get();
        REQUIRE(real != nullptr);
        const int64_t work = real->work;
        CHECK_EQ(work, (int64_t)(512 + 2));
        for (int64_t R : { 64, 256 }) {
            RadBuildCtx q = c;
            q.max_tok = R;
            q.shape_probe = 1;
            RadBuilder small;
            small.kv_block = 2;
            ds41_encs(small);
            REQUIRE_EQ(deepseek41::declare(&small, &dm.meta, &q), RAD_OK);
            CHECK(deepseek41::models[rank].get() == real);
            CHECK_EQ(real->work, work);
            CHECK_EQ(real->g.max_tok, (int64_t)512);
            REQUIRE_EQ(small.bufs.size(), full.bufs.size());
            int smaller = 0;
            for (size_t i = 0; i < full.bufs.size(); ++i) {
                const RecBuf& a = full.bufs[i];
                const RecBuf& b = small.bufs[i];
                CHECK_EQ(a.name, b.name);
                CHECK_EQ(a.d.rank, b.d.rank);
                CHECK_EQ(a.d.kind, b.d.kind);
                for (uint32_t d = 1; d < a.d.rank; ++d) CHECK_EQ(b.d.shape[d], a.d.shape[d]);
                if (a.d.rank > 0) {
                    CHECK(b.d.shape[0] <= a.d.shape[0]);
                    smaller += b.d.shape[0] < a.d.shape[0];
                }
                for (const char* w : { "comp_stage", "comp_page", "comp_bpos", "comp_pooled", "comp_latent",
                                       "comp_latent_normed", "index_k", "index_k_normed" })
                    if (a.name.find(w) != std::string::npos && a.name.size() - a.name.find(w) == std::strlen(w))
                        CHECK_EQ(b.d.shape[0], a.d.shape[0]);
            }
            CHECK(smaller > 0);
        }
        /* the step still runs on the real model after the sizing declares */
        auto k = kit(full, { 1, 1 }, { 30 });
        auto passes = run_passes(full, deepseek41::step, { k.get() }, rank, world);
        CHECK(steps_ok(passes));
    }
}

/* The core compares a sizing declare's ops with the real declare's: the same op at every index, and
 * the same fixed parameters (a capacity -- qsa_work's work -- may only be no larger). At a deep
 * context the indexer scores a step in several runs, one index_score op each; a smaller max_tok must
 * name the same runs. */
TEST(ds41_sizing_declares_name_the_real_graph_at_a_deep_context) {
    Ds41Meta dm(2);
    const int world = 1, rank = 0;
    RadBuildCtx c = ds41_ctx(RAD_BF16, rank, world);
    c.max_tok = 1024;
    c.max_ctx = 524288;   /* 262145 compressed rows: 256-row index runs, four a 1024-token step */
    RadBuilder full;
    full.kv_block = 2;
    ds41_encs(full);
    REQUIRE_EQ(deepseek41::declare(&full, &dm.meta, &c), RAD_OK);
    CHECK(deepseek41::models[rank]->iparts > 1);
    for (int64_t R : { 256, 512 }) {
        RadBuildCtx q = c;
        q.max_tok = R;
        q.shape_probe = 1;
        RadBuilder small;
        small.kv_block = 2;
        ds41_encs(small);
        REQUIRE_EQ(deepseek41::declare(&small, &dm.meta, &q), RAD_OK);
        CHECK_EQ(ops_differing(full, small, R), 0);
        REQUIRE_EQ(small.bufs.size(), full.bufs.size());
        for (size_t i = 0; i < full.bufs.size(); ++i) {
            for (uint32_t d = 1; d < full.bufs[i].d.rank; ++d)
                CHECK_EQ(small.bufs[i].d.shape[d], full.bufs[i].d.shape[d]);
            if (full.bufs[i].d.rank > 0) CHECK(small.bufs[i].d.shape[0] <= full.bufs[i].d.shape[0]);
        }
    }
}

/* With the DSpark drafter on, sizing declares are taken too. The query pass's planes (block rows a
 * drafting sequence, Q of them) keep the real height at every level the core asks for (none is
 * below max_seqs * (1 + depth) rows, so none is below Q); the context pass's planes follow the
 * step's rows like the trunk's; and the graph is the real one. */
TEST(ds41_sizing_declares_with_the_drafter_keep_its_query_planes) {
    for (int world : { 1, 3 }) {
        Ds41Meta dm(2, false, true);
        const int rank = world - 1;
        RadBuildCtx c = ds41_ctx(RAD_BF16, rank, world);
        /* Q = 32 x 3 = 96 query rows. The levels are the ones the core asks for here: from
         * max_seqs * (1 + depth) = 128 rows rounded up to a power of two, at least 256, then x4
         * below max_tok (Engine::probe_arena_levels); a level below Q never comes. */
        c.max_tok = 2048;
        c.max_seqs = 32;
        c.max_spec = 3;
        RadBuilder full;
        full.kv_block = 2;
        ds41_encs(full);
        REQUIRE_EQ(deepseek41::declare(&full, &dm.meta, &c), RAD_OK);
        const deepseek41::Model* real = deepseek41::models[rank].get();
        REQUIRE(real != nullptr);
        REQUIRE(real->dsp.on);
        CHECK_EQ(real->dsp.Q, (int64_t)96);
        for (int64_t R : { 256, 1024 }) {
            RadBuildCtx q = c;
            q.max_tok = R;
            q.shape_probe = 1;
            RadBuilder small;
            small.kv_block = 2;
            ds41_encs(small);
            REQUIRE_EQ(deepseek41::declare(&small, &dm.meta, &q), RAD_OK);
            CHECK(deepseek41::models[rank].get() == real);
            REQUIRE(deepseek41::probe_model != nullptr);
            CHECK(deepseek41::probe_model->dsp.on);
            CHECK_EQ(deepseek41::probe_model->dsp.Q, real->dsp.Q);
            CHECK_EQ(ops_differing(full, small, R), 0);
            REQUIRE_EQ(small.bufs.size(), full.bufs.size());
            int query = 0, context = 0;
            for (size_t i = 0; i < full.bufs.size(); ++i) {
                const RecBuf& a = full.bufs[i];
                const RecBuf& b = small.bufs[i];
                CHECK_EQ(a.name, b.name);
                for (uint32_t d = 1; d < a.d.rank; ++d) CHECK_EQ(b.d.shape[d], a.d.shape[d]);
                if (a.d.rank == 0 || a.name.find("dspark_") == std::string::npos) continue;
                bool ctx_rows = false;
                for (const char* w : { "dspark_src", "dspark_main", "dspark_main_normed", "dspark_ctx_kv",
                                       "dspark_ctx_kv_normed" })
                    ctx_rows = ctx_rows || (a.name.size() >= std::strlen(w) &&
                                            a.name.compare(a.name.size() - std::strlen(w), std::strlen(w), w) == 0);
                if (ctx_rows) {
                    CHECK_EQ(b.d.shape[0], (int64_t)R);
                    ++context;
                } else {
                    CHECK_EQ(b.d.shape[0], a.d.shape[0]);
                    ++query;
                }
            }
            CHECK(query > 0);
            CHECK(context > 0);
        }
    }
}

/* ==================================================================== looped depth */
namespace {

/* The loop knobs (deepseek41.cpp read_loop) for one scope; null leaves a knob unset. */
struct LoopEnv {
    static constexpr const char* keys[] = { "RADIANCE_DS41_LOOP_DEPTH", "RADIANCE_DS41_LOOP_CORE",
                                            "RADIANCE_DS41_LOOP_CD_OMEGA", "RADIANCE_DS41_LOOP_CD_REF",
                                            "RADIANCE_DS41_LOOP_ADAPTER" };
    LoopEnv(const char* depth, const char* core = nullptr, const char* omega = nullptr,
            const char* ref = nullptr, const char* adapter = nullptr) {
        const char* v[] = { depth, core, omega, ref, adapter };
        for (int i = 0; i < 5; ++i) {
            if (v[i]) setenv(keys[i], v[i], 1);
            else unsetenv(keys[i]);
        }
    }
    ~LoopEnv() { for (const char* k : keys) unsetenv(k); }
};

/* A declare of the 4-layer model (kv and index source at layer 1) on `rank` of `world` under the
 * current knobs, and a decode and a prefill step over it. */
struct LoopRun {
    RadBuilder b;
    int rc = RAD_OK;
    std::unique_ptr<Kit> dec, pre;
    std::vector<std::unique_ptr<RadCtx>> steps;
    /* `served`: the fake source holds the adapter sidecar's loop.* weights (plain bf16). */
    LoopRun(int rank, int world, bool served = false) {
        Ds41Meta dm(2, false, false, 4);
        b.kv_block = 2;
        ds41_encs(b);
        if (served) b.encs.push_back({ "loop.", rad_enc_plain(RAD_BF16) });
        const RadBuildCtx build = ds41_ctx(RAD_BF16, rank, world);
        const std::string err = stderr_of([&] { rc = deepseek41::declare(&b, &dm.meta, &build); });
        if (rc != RAD_OK) { std::fprintf(stderr, "%s", err.c_str()); return; }
        dec = kit(b, { 1, 1 }, {});
        pre = kit(b, {}, { 8 }, 0);
        steps = run_passes(b, deepseek41::step, { dec.get(), pre.get() }, rank, world);
    }
    uint64_t hash() const { return graph_hash(b) ^ issue_hash(b, steps, { dec.get(), pre.get() }); }
    /* The step lint's findings with every number dropped: the stock step already has some under
     * the recording builder, so the loop is held to adding no new kind. */
    std::set<std::string> lint() const {
        std::set<std::string> out;
        for (std::string f : lint_step(b, view(steps))) {
            f.erase(std::remove_if(f.begin(), f.end(), [](char ch) { return ch >= '0' && ch <= '9'; }), f.end());
            out.insert(f);
        }
        return out;
    }
};
/* Findings in `got` that `stock` does not have, printed; their count. */
size_t new_lint(const std::set<std::string>& got, const std::set<std::string>& stock) {
    size_t n = 0;
    for (const auto& f : got)
        if (!stock.count(f) && ++n <= 12) std::fprintf(stderr, "    new lint: %s\n", f.c_str());
    return n;
}

}  // namespace

/* Depth 1, stated or not, declares and issues the stock program, whatever the other knobs say. */
TEST(ds41_loop_depth_1_is_the_stock_program) {
    for (int world : { 1, 3 }) {
        uint64_t stock = 0;
        {
            LoopEnv env(nullptr);
            LoopRun s(world - 1, world);
            REQUIRE_EQ(s.rc, RAD_OK);
            CHECK(steps_ok(s.steps));
            CHECK(s.b.kv_groups.size() > 0);
            for (const auto& g : s.b.kv_groups) CHECK(g.name.find("kv_window_p") == std::string::npos);
            stock = s.hash();
        }
        LoopEnv env("1", "2:3", nullptr, "first");
        LoopRun one(world - 1, world);
        REQUIRE_EQ(one.rc, RAD_OK);
        CHECK_EQ(one.hash(), stock);
    }
}

/* Depth 2 over core 2:3: a second window bound to layer 2 alone, and the step runs layer 2 twice,
 * the second time on that window, from the anchor loaded after the first pass. On the
 * attention-zero rank (rank 2 of 3) the window is declared, bound and zeroed, and never issued. */
TEST(ds41_loop_depth_2_runs_the_core_twice_on_its_own_window) {
    for (int world : { 1, 3 }) {
        const int rank = world - 1;
        const bool zero = world == 3;
        size_t stock_casts = 0;
        std::set<std::string> stock_lint;
        {
            LoopEnv env(nullptr);
            LoopRun s(rank, world);
            REQUIRE_EQ(s.rc, RAD_OK);
            stock_casts = (size_t)count_issued(issued_ops(s.b, *s.steps[0]), "cast");
            stock_lint = s.lint();
        }
        LoopEnv env("2", "2:3");
        LoopRun lr(rank, world);
        REQUIRE_EQ(lr.rc, RAD_OK);
        CHECK(steps_ok(lr.steps));
        CHECK_EQ(new_lint(lr.lint(), stock_lint), (size_t)0);
        CHECK_EQ(count_op(lr.b, "lora_shrink_w"), 0);   /* no adapter: no LoRA */
        const auto& m = *deepseek41::models[rank];
        REQUIRE_EQ(m.win_p.size(), (size_t)1);
        const rad_kvgroup p1 = m.win_p[0];
        CHECK_EQ(lr.b.kv_groups[p1 - 1].name, std::string("kv_window_p1"));
        CHECK_EQ(lr.b.kv_groups[p1 - 1].zero, zero);
        std::vector<int> bound;
        for (const auto& [l, g] : lr.b.binds)
            if (g == p1) bound.push_back(l);
        CHECK(bound == std::vector<int>({ 2 }));
        bool noted = false;
        for (const auto& n : lr.b.notes) noted |= n.find("looped depth") != std::string::npos;
        CHECK(noted);
        for (const auto& c : lr.steps) {
            /* window ops a group: stores and attention on m.win at 4 layers, on p1 at layer 2 */
            int st[2] = {}, at[2] = {}, layer_p1 = -1;
            long first_p1 = -1, load = -1, save = -1;
            for (size_t i = 0; i < c->issues.size(); ++i) {
                const RecIssue& is = c->issues[i];
                const RecOp* o = lr.b.op_of(is.op);
                if (is.op == m.load_h && load < 0) load = (long)i;
                if (is.op == m.save_h) save = (long)i;
                if (!o || (o->op != "kv_store" && o->op != "attn_sparse_sink")) continue;
                for (const RadOperand& d : is.opd) {
                    if (d.kind != RAD_OPK_KV || (d.handle != m.win && d.handle != p1)) continue;
                    const int k = d.handle == p1;
                    (o->op == "kv_store" ? st : at)[k] += 1;
                    if (k) { layer_p1 = (int)d.offset; if (first_p1 < 0) first_p1 = (long)i; }
                }
            }
            CHECK(save >= 0 && load > save);
            CHECK_EQ(count_issued(issued_ops(lr.b, *c), "cast"), (int)stock_casts + 4);
            if (zero) {
                CHECK_EQ(st[0] + st[1] + at[0] + at[1], 0);
                continue;
            }
            CHECK_EQ(st[0], 4); CHECK_EQ(at[0], 4);
            CHECK_EQ(st[1], 1); CHECK_EQ(at[1], 1);
            CHECK_EQ(layer_p1, 2);
            CHECK(first_p1 > load);
        }
    }
}

/* With an adapter, the core's (layer 2) and the coda's (layer 3) attention gets a LoRA a site
 * behind wq_a, wkv, wq_b, each wo_a group of the rank and wo_b, and the shared expert three (w1,
 * w3, w2, MoeQ::SharedLora): issued on pass 1 of the core and on the coda, never on pass 0; wq_b's
 * B^T split like attn_q_b's rows, wo_b's A^T like attn_output_b's columns. On the attention-zero
 * rank only the shared expert's. Pass 1 enters through Entry_p1 (prep, the rank-128 shrink and
 * expand, mix) issued after pass 0 and before pass 1's first LoRA, in place of the anchor load. */
TEST(ds41_loop_attention_lora_on_later_passes_and_the_coda) {
    for (int world : { 1, 3 }) {
        for (int rank : { 0, world - 1 }) {
            const bool zero = world == 3 && rank == 2;
            std::set<std::string> stock_lint;
            {
                LoopEnv env(nullptr);
                stock_lint = LoopRun(rank, world).lint();
            }
            LoopEnv env("2", "2:3", nullptr, nullptr, "/adapter");
            LoopRun lr(rank, world, true);
            REQUIRE_EQ(lr.rc, RAD_OK);
            CHECK(steps_ok(lr.steps));
            CHECK_EQ(new_lint(lr.lint(), stock_lint), (size_t)0);
            const auto& m = *deepseek41::models[rank];
            const int sites = (zero ? 0 : 4 + (int)m.gr) + (m.g.n_ff > 0 ? 3 : 0);
            /* two layers' sites, and Entry's one pair */
            CHECK_EQ(count_op(lr.b, "lora_shrink_w"), 2 * sites + 1);
            CHECK_EQ(count_op(lr.b, "lora_expand_w"), 2 * sites + 1);
            CHECK_EQ(count_op(lr.b, "ds41_loop_cd"), 0);   /* omega 0: LoopCD is identity */
            if (!zero) {
                for (int l : { 2, 3 }) {
                    const RecWeight* qa = find_w(lr.b, "blk." + std::to_string(l) + ".loop.wq_a.lora_a");
                    REQUIRE(qa);
                    CHECK_EQ(qa->d.shape[0], 16);
                    CHECK_EQ(qa->d.shape[1], 256);
                }
                CHECK(!find_w(lr.b, "blk.1.loop.wq_a.lora_a"));
                const RecWeight* qb = find_w(lr.b, "blk.2.loop.wq_b.lora_b");
                const RecWeight* bq = find_w(lr.b, "blk.2.attn_q_b.weight");
                const RecWeight* ob = find_w(lr.b, "blk.2.loop.wo_b.lora_a");
                const RecWeight* bo = find_w(lr.b, "blk.2.attn_output_b.weight");
                REQUIRE(qb && bq && ob && bo);
                CHECK_EQ(qb->d.shard, bq->d.shard);
                CHECK_EQ(qb->span_lo, bq->span_lo);
                CHECK_EQ(qb->span_hi, bq->span_hi);
                CHECK_EQ(ob->d.shard, bo->d.shard);
                CHECK_EQ(ob->span_lo, bo->span_lo);
                CHECK_EQ(ob->span_hi, bo->span_hi);
            }
            for (const auto& c : lr.steps) {
                const auto v = issued_ops(lr.b, *c);
                CHECK_EQ(count_issued(v, "lora_shrink_w"), 2 * sites + 1);
                CHECK_EQ(count_issued(v, "lora_expand_w"), 2 * sites + 1);
                CHECK_EQ(count_issued(v, "ds41_loop_entry_prep"), 1);
                CHECK_EQ(count_issued(v, "ds41_loop_entry_mix"), 1);
                long save_s0 = -1, mix = -1, first = -1, load_h = -1, last_p0 = -1;
                for (size_t i = 0; i < c->issues.size(); ++i) {
                    const auto op = c->issues[i].op;
                    if (op == m.load_h) load_h = (long)i;
                    if (op == m.save_s0) save_s0 = (long)i;
                    if (op == m.e_mix) mix = (long)i;
                    if (v[i] == "lora_shrink_w" && op != m.e_shrink && first < 0) first = (long)i;
                    if (mix < 0 && op == m.layers[2].post_f) last_p0 = (long)i;
                }
                CHECK_EQ(load_h, -1L);   /* Entry replaces the anchor load */
                CHECK(last_p0 >= 0 && save_s0 > last_p0 && mix > save_s0);
                if (sites) CHECK(first > mix);
            }
        }
    }
}

/* LoopCD with omega != 0: pass 0's output saved after pass 0, one ds41_loop_cd after pass 1 over
 * h0 and it, before the coda's first op; with no adapter pass 1 still starts from the anchor. */
TEST(ds41_loop_cd_pushes_the_last_pass_before_the_coda) {
    for (bool adapter : { false, true }) {
        LoopEnv env("2", "2:3", "0.3", nullptr, adapter ? "/adapter" : nullptr);
        LoopRun lr(0, 1, adapter);
        REQUIRE_EQ(lr.rc, RAD_OK);
        CHECK(steps_ok(lr.steps));
        const auto& m = *deepseek41::models[0];
        REQUIRE(m.cd && m.save_s0);
        const RecOp* o = lr.b.op_of(m.cd);
        REQUIRE(o);
        for (const auto& c : lr.steps) {
            long cd = -1, coda = -1, s0 = -1, n_cd = 0;
            for (size_t i = 0; i < c->issues.size(); ++i) {
                const auto op = c->issues[i].op;
                if (op == m.cd) { cd = (long)i; ++n_cd; }
                if (op == m.save_s0) s0 = (long)i;
                if (op == m.layers[3].post_f && coda < 0) coda = (long)i;
            }
            CHECK_EQ(n_cd, 1L);
            CHECK(s0 >= 0 && cd > s0 && (coda < 0 || cd < coda));
        }
    }
}

/* Four ranks: a layer whose next one declares the fused all-reduce + post + collapse
 * (ar_pcn_a) leaves its MoE output unreduced for it. Looped depth enters the core and the coda
 * unfused, so the layers before them (1 and 2 here) keep their own MoE all-reduce. */
TEST(ds41_loop_boundary_layers_keep_their_moe_all_reduce_at_tp4) {
    bool stock[4] = {}, loop[4] = {};
    for (bool looped : { false, true }) {
        LoopEnv env(looped ? "2" : nullptr, looped ? "2:3" : nullptr);
        Ds41Meta dm(2, false, false, 4);
        MetaKV mk(dm.meta);   /* an even count of whole experts a rank */
        mk.set("deepseek41.expert_count", "16");
        mk.m.n_expert = 16;
        RadBuilder b;
        b.kv_block = 2;
        ds41_encs(b);
        const RadBuildCtx build = ds41_ctx(RAD_BF16, 0, 4);
        int rc = RAD_OK;
        const std::string err = stderr_of([&] { rc = deepseek41::declare(&b, mk.meta(), &build); });
        if (rc != RAD_OK) std::fprintf(stderr, "%s", err.c_str());
        REQUIRE_EQ(rc, RAD_OK);
        const auto& m = *deepseek41::models[0];
        for (int l = 0; l < 4; ++l) (looped ? loop : stock)[l] = m.layers[(size_t)l].moe.ar_out;
    }
    CHECK(stock[0] && stock[1] && stock[2] && !stock[3]);   /* the fused form is declared here */
    CHECK(loop[0] && !loop[1] && !loop[2] && !loop[3]);
}

/* What the loop cannot run yet, or not at all, is refused at declare. */
TEST(ds41_loop_refuses_cores_and_knobs_it_cannot_run) {
    struct Case { const char *depth, *core, *omega, *ref; int rc; };
    const Case cases[] = {
        { "2", "1:2", nullptr, nullptr, RAD_E_UNSUPPORTED },  /* a kv source in the core */
        { "2", "2:4", nullptr, nullptr, RAD_E_INVAL },        /* no coda */
        { "2", "0:2", nullptr, nullptr, RAD_E_INVAL },        /* no prelude */
        { "2", nullptr, nullptr, nullptr, RAD_E_INVAL },      /* the default 24:36 in 4 layers */
        { "3", "2:3", nullptr, nullptr, RAD_E_INVAL },        /* depth 1 and 2 only */
        { "0", "2:3", nullptr, nullptr, RAD_E_INVAL },
        { "x", nullptr, nullptr, nullptr, RAD_E_INVAL },
        { "1", nullptr, nullptr, "last", RAD_E_INVAL },
    };
    for (const Case& k : cases) {
        LoopEnv env(k.depth, k.core, k.omega, k.ref);
        Ds41Meta dm(2, false, false, 4);
        RadBuilder b;
        b.kv_block = 2;
        ds41_encs(b);
        const RadBuildCtx build = ds41_ctx(RAD_BF16, 0, 1);
        CHECK_EQ(stderr_of_rc([&] { return deepseek41::declare(&b, &dm.meta, &build); }), k.rc);
    }
}

/* ==================================================================== shared-expert LoRA */
namespace {

using namespace rad::arch;

/* Layer 0's MoE declared twice more on a declared model's wire, as decl_layer declares it: `base`
 * as stock and `lora` with MoeQ::SharedLora (rank 16). The shared expert is 1280 wide, five
 * 256-blocks, so four ranks split it 512/256/256/256 (shared_slice). */
struct ShexpLora {
    static constexpr int64_t R = 16;
    RadBuilder b;
    int rc = RAD_OK;
    deepseek41::Model* m = nullptr;
    MoeQ base{}, lora{};
    size_t b0 = 0, b1 = 0, l0 = 0, l1 = 0;   /* each declare's ops [lo, hi) of b.ops */
    rad_weight A[3] = {}, B[3] = {};
    rad_buf slot = 0, scale = 0, t = 0;
    ShexpLora(int rank, int world) {
        Ds41Meta dm(2, false, false, 4);
        MetaKV mk(dm.meta);
        mk.set("deepseek41.expert_count", "16");
        mk.set("deepseek41.expert_feed_forward_length", "1280");
        mk.m.n_expert = 16;
        b.kv_block = 2;
        ds41_encs(b);
        const RadBuildCtx build = ds41_ctx(RAD_BF16, rank, world);
        const std::string err = stderr_of([&] { rc = deepseek41::declare(&b, mk.meta(), &build); });
        if (rc != RAD_OK) { std::fprintf(stderr, "%s", err.c_str()); return; }
        m = deepseek41::models[rank].get();
        const auto& g = m->g;
        MoeQ::Src s;
        s.norm = nullptr;
        deepseek41::moe_names(*m, 0, &s);
        s.cfg.n_expert_all = m->c.n_expert;
        s.cfg.n_expert = m->ne_rank;
        s.cfg.expert_base = m->ne_base;
        s.cfg.probed_expert = s.cfg.expert_base;
        s.cfg.top_k = m->c.top_k;
        s.cfg.n_ff_exp = m->c.n_ff;
        s.cfg.n_ff_shared = g.n_ff;
        s.cfg.shared_lo = m->sh_lo;
        s.cfg.shared_hi = m->sh_hi;
        s.cfg.rows = g.max_tok;
        s.cfg.norm_topk = m->c.norm_topk;
        s.cfg.sigmoid_router = 1;
        s.cfg.router_score = "sqrtsoftplus";
        s.cfg.route_scale = m->c.route_scale;
        s.cfg.swiglu_limit = m->c.swiglu_limit;
        s.cfg.shared_ungated = 1;
        auto decl = [&](MoeQ& q) {
            MoeQ::Src x = s;
            int r = MoeQ::probe(&b, m->nm, 0, x, &x.cfg);
            return r != RAD_OK ? r : q.declare(&b, m->nm, g, 0, m->mw, x, false, false);
        };
        b0 = b.ops.size();
        rc = stderr_of_rc([&] { return decl(base); });
        b1 = b.ops.size();
        if (rc != RAD_OK) return;
        const int64_t D = g.n_embd, F = g.n_ff;
        const RadWeightGroup grp = grp_layer(0);
        const char* an[3] = { "lora.w1.a", "lora.w3.a", "lora.w2.a" };
        const char* bn[3] = { "lora.w1.b", "lora.w3.b", "lora.w2.b" };
        const int64_t K[3] = { D, D, F }, N[3] = { F, F, D };
        for (int i = 0; i < 3; ++i) {
            A[i] = decl_w(&b, an[i], RAD_BF16, { R, K[i] }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp);
            B[i] = decl_w(&b, bn[i], RAD_BF16, { N[i], R }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp);
        }
        slot = decl_b(&b, "lora.slot", RAD_I32, { g.max_tok }, RAD_BUF_PERSIST);
        scale = decl_b(&b, "lora.scale", RAD_F32, { 1, std::max(D, F) }, RAD_BUF_PERSIST);
        t = decl_b(&b, "lora.t", RAD_F32, { g.max_tok, R });
        lora.sh_lora = { A[0], B[0], A[1], B[1], A[2], B[2], slot, scale, t, R };
        l0 = b.ops.size();
        rc = stderr_of_rc([&] { return decl(lora); });
        l1 = b.ops.size();
    }
    /* One step of `q` over `k`, on a context of its own. */
    std::unique_ptr<RadCtx> run(const MoeQ& q, const Kit& k, int rank, int world) {
        auto c = std::make_unique<RadCtx>();
        c->b = &b;
        c->batch = &k.b;
        c->rank = rank;
        c->world = world;
        q.step(c.get(), &k.b);
        return c;
    }
};

/* An op's name and parameters, the part of graph_hash() two declares of one layer share. */
std::string op_sig(const RecOp& o) {
    std::string s = o.op;
    for (const RecParam& p : o.p)
        s += " " + p.key + "=" + std::to_string(p.ival) + ":" + std::to_string(p.ihi) + ":" + p.sval;
    return s;
}

bool is_lora(const RadBuilder& b, const RecIssue& i) {
    const RecOp* o = b.op_of(i.op);
    return o && o->op.rfind("lora_", 0) == 0;
}

}  // namespace

/* Without SharedLora the block declares nothing new; with it, it declares the stock graph plus a
 * lora_shrink / lora_expand pair a site (w1, w3 over the normed input into this rank's gate and
 * up halves, w2 over its SwiGLU product into the shared output), at one slot and rank 16, over
 * the caller's weights and buffers. At four ranks the rank's width is its uneven slice. */
TEST(ds41_shexp_lora_declares_a_shrink_expand_pair_a_site) {
    for (int world : { 1, 4 })
        for (int rank = 0; rank < world; ++rank) {
            ShexpLora s(rank, world);
            REQUIRE_EQ(s.rc, RAD_OK);
            const int64_t D = s.m->g.n_embd, F = s.m->g.n_ff;
            CHECK_EQ(F, world == 1 ? 1280 : rank == 0 ? 512 : 256);
            CHECK_EQ(s.m->sh_hi - s.m->sh_lo, world == 1 ? 0 : F);
            /* the hook-free block is untouched by the hook's existence */
            CHECK_EQ(s.base.op_lsh[0], (rad_op)0);
            std::vector<std::string> stock, rest;
            for (size_t i = s.b0; i < s.b1; ++i) stock.push_back(op_sig(s.b.ops[i]));
            int n_lora = 0;
            for (size_t i = s.l0; i < s.l1; ++i) {
                if (s.b.ops[i].op.rfind("lora_", 0) == 0) { ++n_lora; continue; }
                rest.push_back(op_sig(s.b.ops[i]));
            }
            CHECK_EQ(n_lora, 6);
            CHECK(rest == stock);
            const auto& w = s.m->mw;
            const rad_buf X[3] = { w.h.x, w.h.x, w.sff.x }, Y[3] = { w.sgu, w.sgu, w.sout };
            const int64_t K[3] = { D, D, F }, N[3] = { F, F, D };
            for (int i = 0; i < 3; ++i) {
                const RecOp* sh = s.b.op_of(s.lora.op_lsh[i]);
                const RecOp* ex = s.b.op_of(s.lora.op_lex[i]);
                REQUIRE(sh && ex);
                CHECK_EQ(sh->op, std::string("lora_shrink_w"));
                CHECK_EQ(ex->op, std::string("lora_expand_w"));
                CHECK_EQ(pint(sh, "K"), K[i]);
                CHECK_EQ(pint(ex, "N"), N[i]);
                for (const RecOp* o : { sh, ex }) {
                    CHECK_EQ(pint(o, "R"), ShexpLora::R);
                    CHECK_EQ(pint(o, "S"), 1);
                    CHECK_EQ(pstr(o, "dtype"), std::string("bf16"));
                }
                CHECK(sh->w == std::vector<rad_weight>({ s.A[i] }));
                CHECK(ex->w == std::vector<rad_weight>({ s.B[i] }));
                CHECK(sh->reads == std::vector<rad_buf>({ X[i], s.slot }));
                CHECK(sh->writes == std::vector<rad_buf>({ s.t }));
                CHECK(ex->reads == std::vector<rad_buf>({ s.t, s.slot, s.scale, Y[i] }));
                CHECK(ex->writes == std::vector<rad_buf>({ Y[i] }));
            }
        }
}

/* Switched off, the hooked block issues exactly the stock block's launches; switched on, the w1
 * and w3 pairs follow the shared gate_up and precede SwiGLU, the w2 pair follows the shared down
 * and precedes the gather and the all-reduce, each over the step's rows with the right slices:
 * the gate half [0, F) and the up half [F, 2F) of `sgu` at its 2F row pitch. */
TEST(ds41_shexp_lora_issues_only_when_switched_on) {
    for (int world : { 1, 4 })
        for (int rank : { 0, world - 1 }) {
            ShexpLora s(rank, world);
            REQUIRE_EQ(s.rc, RAD_OK);
            const int64_t F = s.m->g.n_ff;
            const auto& w = s.m->mw;
            const auto dec = kit(s.b, { 1, 1 }, {});
            const auto pre = kit(s.b, {}, { 8 }, 0);
            for (const Kit* k : { dec.get(), pre.get() }) {
                const int64_t T = k->b.n_tok;
                auto c0 = s.run(s.base, *k, rank, world);
                s.lora.sh_lora_on = false;
                auto c1 = s.run(s.lora, *k, rank, world);
                s.lora.sh_lora_on = true;
                auto c2 = s.run(s.lora, *k, rank, world);
                s.lora.sh_lora_on = false;
                for (const auto* c : { c0.get(), c1.get(), c2.get() }) CHECK(c->step_fail.empty());
                std::vector<std::unique_ptr<RadCtx>> v0, v1;
                v0.push_back(std::move(c0));
                v1.push_back(std::move(c1));
                CHECK_EQ(issue_hash(s.b, v0, { k }), issue_hash(s.b, v1, { k }));
                /* on: the stock launches with six lora launches inserted */
                const auto& is = c2->issues;
                std::vector<std::string> on_rest;
                std::vector<size_t> at;
                for (size_t i = 0; i < is.size(); ++i) {
                    if (is_lora(s.b, is[i])) at.push_back(i);
                    else on_rest.push_back(s.b.op_of(is[i].op)->op);
                }
                CHECK(on_rest == issued_ops(s.b, *v0[0]));
                REQUIRE_EQ(at.size(), (size_t)6);
                CHECK(at[1] == at[0] + 1 && at[2] == at[1] + 1 && at[3] == at[2] + 1 &&
                      at[5] == at[4] + 1);
                auto touches = [&](size_t i, rad_buf h) {
                    for (const RadOperand& d : is[i].opd)
                        if (d.kind == RAD_OPK_BUF && d.handle == h) return true;
                    return false;
                };
                /* w1/w3 between the shared gate_up and SwiGLU, w2 behind the shared down */
                REQUIRE(at[0] > 0 && at[3] + 1 < is.size() && at[4] > 0);
                CHECK(touches(at[0] - 1, w.sgu) && touches(at[0] - 1, w.h.x));
                size_t swiglu = at[3] + 1;   /* the routed arm's own launches may come between */
                while (swiglu < is.size() && !touches(swiglu, w.sgu)) ++swiglu;
                CHECK(swiglu < at[4] && touches(swiglu, w.sff.x));
                CHECK(touches(at[4] - 1, w.sff.x) && touches(at[4] - 1, w.sout));
                size_t gather = 0, ar = 0;
                for (size_t i = 0; i < is.size(); ++i) {
                    if (is[i].op == s.lora.op_gather) gather = i;
                    if (is[i].op == s.lora.op_ar) ar = i;
                }
                CHECK(gather > at[5]);
                CHECK_EQ(ar != 0, world > 1);
                if (ar) CHECK(ar > at[5]);
                /* operands: shrink (a, a_scale, slot, lora_a, t), expand (t, slot, lora_b, scale, y) */
                const rad_buf X[3] = { w.h.x, w.h.x, w.sff.x };
                for (int site = 0; site < 3; ++site) {
                    const RecIssue& sh = is[at[2 * site]];
                    const RecIssue& ex = is[at[2 * site + 1]];
                    CHECK_EQ(sh.op, s.lora.op_lsh[site]);
                    CHECK_EQ(ex.op, s.lora.op_lex[site]);
                    CHECK_EQ(sh.n, T);
                    CHECK_EQ(ex.n, T);
                    REQUIRE_EQ(sh.opd.size(), (size_t)5);
                    REQUIRE_EQ(ex.opd.size(), (size_t)5);
                    CHECK(sh.opd[0].handle == X[site] && sh.opd[0].offset == 0 && sh.opd[0].rows == T);
                    CHECK_EQ(sh.opd[1].kind, (uint32_t)RAD_OPK_NONE);
                    CHECK(sh.opd[2].handle == s.slot && sh.opd[2].rows == T);
                    CHECK(sh.opd[3].kind == RAD_OPK_WEIGHT && sh.opd[3].handle == s.A[site]);
                    CHECK(sh.opd[4].handle == s.t && sh.opd[4].rows == T);
                    CHECK(ex.opd[0].handle == s.t && ex.opd[1].handle == s.slot);
                    CHECK(ex.opd[2].kind == RAD_OPK_WEIGHT && ex.opd[2].handle == s.B[site]);
                    CHECK(ex.opd[3].handle == s.scale);
                    const RadOperand& y = ex.opd[4];
                    CHECK_EQ(y.rows, T);
                    if (site < 2) {
                        CHECK_EQ(y.handle, w.sgu);
                        CHECK_EQ(y.offset, site * F);
                        CHECK_EQ(y.cols, F);
                    } else {
                        CHECK_EQ(y.handle, w.sout);
                        CHECK_EQ(y.offset, 0);
                        CHECK_EQ(y.cols, 0);
                    }
                }
            }
        }
}

/* The adapter's weights (ds41_loop_adapter.h): with RADIANCE_DS41_LOOP_ADAPTER at depth 2, every
 * core and coda layer (2 and 3 here) declares A^T [16, in] and B^T [out, 16] a site, at this rank's
 * extents and spans, plus pass 1's Entry; without the knob, or at depth 1, nothing named *loop.*.
 * Four ranks over two output groups: ranks 0 and 1 attend (one group, two heads each), 2 and 3 are
 * attention-zero and declare the shared-expert sites alone. The shared width 1280 is five
 * 256-blocks, split 512/256/256/256, and the four ranks' spans tile it. The knob with no loop
 * weights served is refused. */
TEST(ds41_loop_adapter_weights_are_declared_at_the_ranks_slices) {
    const RadEncoding plain = rad_enc_plain(RAD_BF16);
    struct Got { std::vector<int64_t> shape; int shard; bool span; int64_t lo, hi; int layer; };
    auto run = [&](const char* depth, const char* adapter, int rank, int world, bool served,
                   std::map<std::string, Got>* out) {
        LoopEnv env(depth, "2:3", nullptr, nullptr, adapter);
        Ds41Meta dm(2, false, false, 4);
        MetaKV mk(dm.meta);
        mk.set("deepseek41.expert_count", "16").set("deepseek41.expert_feed_forward_length", "1280");
        mk.m.n_expert = 16;
        RadBuilder b;
        b.kv_block = 2;
        ds41_encs(b);
        if (served) b.encs.push_back({ "loop.", plain });
        const RadBuildCtx build = ds41_ctx(RAD_BF16, rank, world);
        int rc = RAD_OK;
        const std::string err = stderr_of([&] { rc = deepseek41::declare(&b, mk.meta(), &build); });
        if (rc != RAD_OK && served) std::fprintf(stderr, "%s", err.c_str());
        if (out)
            for (const RecWeight& w : b.weights)
                if (w.name.find("loop.") != std::string::npos)
                    (*out)[w.name] = { std::vector<int64_t>(w.d.shape, w.d.shape + w.d.rank), (int)w.d.shard,
                                       w.span_set, w.span_lo, w.span_hi, w.d.group.layer };
        return rc;
    };
    for (const char* depth : { "1", "2" }) {
        std::map<std::string, Got> none;
        CHECK_EQ(run(depth, nullptr, 0, 1, true, &none), RAD_OK);
        CHECK(none.empty());
    }
    std::map<std::string, Got> tmp;
    CHECK_EQ(run("1", "/a.rad", 0, 1, false, &tmp), RAD_OK);   /* depth 1: the knob reads nothing */
    CHECK(tmp.empty());
    CHECK_EQ(run("2", "/a.rad", 0, 1, false, nullptr), RAD_E_NOTFOUND);

    const int64_t D = 256, q = 64, kv = 512, o = 64, r = 16;
    std::vector<std::pair<int64_t, int64_t>> sh_spans;
    for (int world : { 1, 4 })
        for (int rank = 0; rank < world; ++rank) {
            std::map<std::string, Got> got;
            REQUIRE_EQ(run("2", "/a.rad", rank, world, true, &got), RAD_OK);
            const bool tp = world > 1, zero = rank >= 2 && tp;
            const int64_t HD = tp ? 2 * kv : 4 * kv, gr = tp ? 1 : 2, ar = zero ? 1 : rank;
            const int64_t f_lo = !tp ? 0 : rank == 0 ? 0 : 256 * (rank + 1), f_hi = !tp ? 1280 : 256 * (rank + 2);
            if (tp && rank == 0) CHECK_EQ(f_hi, (int64_t)512);
            /* name -> shape, shard, span */
            std::map<std::string, Got> want;
            auto put = [&](const std::string& n, std::vector<int64_t> sh, int shard = RAD_SHARD_NONE, int64_t lo = 0,
                           int64_t hi = 0, int layer = -1) {
                want[n] = { sh, tp ? shard : RAD_SHARD_NONE, tp && shard != RAD_SHARD_NONE, tp ? lo : 0, tp ? hi : 0, layer };
            };
            for (int l : { 2, 3 }) {
                const std::string p = "blk." + std::to_string(l) + ".loop.";
                if (!zero) {
                    put(p + "wq_a.lora_a", { r, D }, 0, 0, 0, l);
                    put(p + "wq_a.lora_b", { q, r }, 0, 0, 0, l);
                    put(p + "wkv.lora_a", { r, D }, 0, 0, 0, l);
                    put(p + "wkv.lora_b", { kv, r }, 0, 0, 0, l);
                    put(p + "wq_b.lora_a", { r, q }, 0, 0, 0, l);
                    put(p + "wq_b.lora_b", { HD, r }, RAD_SHARD_ROW, ar * HD, (ar + 1) * HD, l);
                    for (int64_t j = 0; j < gr; ++j) {
                        const std::string g = p + "wo_a.g" + std::to_string(ar * gr + j);
                        put(g + ".lora_a", { r, HD / gr }, 0, 0, 0, l);
                        put(g + ".lora_b", { o, r }, 0, 0, 0, l);
                    }
                    put(p + "wo_b.lora_a", { r, gr * o }, RAD_SHARD_COL, ar * gr * o, (ar + 1) * gr * o, l);
                    put(p + "wo_b.lora_b", { D, r }, 0, 0, 0, l);
                }
                for (const char* s : { "shexp_w1", "shexp_w3" }) {
                    put(p + s + ".lora_a", { r, D }, 0, 0, 0, l);
                    put(p + s + ".lora_b", { f_hi - f_lo, r }, RAD_SHARD_ROW, f_lo, f_hi, l);
                }
                put(p + "shexp_w2.lora_a", { r, f_hi - f_lo }, RAD_SHARD_COL, f_lo, f_hi, l);
                put(p + "shexp_w2.lora_b", { D, r }, 0, 0, 0, l);
            }
            put("loop.entry.p1.a", { 128, 2 * D });
            put("loop.entry.p1.b", { D, 128 });
            put("loop.entry.p1.tanh_gs", { 4, D });
            put("loop.entry.p1.gm", { 4, D });
            CHECK_EQ(got.size(), want.size());
            for (const auto& [n, w] : want) {
                const auto it = got.find(n);
                if (it == got.end()) { std::fprintf(stderr, "    missing %s (rank %d of %d)\n", n.c_str(), rank, world); CHECK(false); continue; }
                const Got& h = it->second;
                const bool same = h.shape == w.shape && h.shard == w.shard && h.span == w.span && h.lo == w.lo &&
                                  h.hi == w.hi && h.layer == w.layer;
                if (!same) std::fprintf(stderr, "    %s (rank %d of %d) differs\n", n.c_str(), rank, world);
                CHECK(same);
            }
            const auto& m = *deepseek41::models[rank];
            CHECK_EQ(m.loop_w.layer.size(), (size_t)4);
            CHECK(!m.loop_w.layer[1].site[deepseek41::kLoopShW2].a && m.loop_w.layer[3].site[deepseek41::kLoopShW2].a);
            CHECK_EQ(m.loop_w.layer[2].wo_a.size(), zero ? (size_t)0 : (size_t)gr);
            CHECK(m.loop_w.entry_a && m.loop_w.entry_gm);
            if (tp) sh_spans.push_back({ got["blk.2.loop.shexp_w2.lora_a"].lo, got["blk.2.loop.shexp_w2.lora_a"].hi });
        }
    /* the four ranks' shared-expert spans tile the width */
    REQUIRE_EQ(sh_spans.size(), (size_t)4);
    int64_t at = 0;
    for (const auto& [lo, hi] : sh_spans) { CHECK_EQ(lo, at); at = hi; }
    CHECK_EQ(at, (int64_t)1280);
}

RAD_TEST_MAIN()
