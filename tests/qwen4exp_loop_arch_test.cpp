/* Recording-builder checks for the loop-aware architecture pass key. */
#define RAD_ARCH_NO_EXPORTS 1
#include "arch_fakes.h"
#include "../arch/qwen4exp_fp8/qwen4exp_fp8.cpp"

namespace {
const char* keys[] = {
    "full_attention_interval", "hc_count", "hc_lowrank", "heads_per_ngram", "hidden_act",
    "indexer_budget", "indexer_compress_ratio", "indexer_head_dim", "indexer_n_heads",
    "linear_conv_kernel_dim", "linear_key_head_dim", "linear_num_key_heads", "linear_num_value_heads",
    "linear_value_head_dim", "make_ngram_vocab_size_divisible_by", "moe_intermediate_size",
    "mtp_num_hidden_layers", "ngram_size", "ngram_vocab_size_base", "num_experts", "num_experts_per_tok",
    "output_gate_type", "partial_rotary_factor", "ple_conv_kernel_size", "ple_embed_dim", "ple_layer_ids",
    "shared_expert_intermediate_size", "split_ngram_parts", "rope_parameters.partial_rotary_factor", "eos_token_id",
    "loop.adapter_loaded", "loop.core_start", "loop.core_end", "loop.coda_layers", "loop.entry_rank",
    "loop.mixer_rank", "loop.lora_rank", "loop.coda_lora_rank", "loop.mixer_mode", "loop.rms_match_ns"
};
const char* values[] = {
    "4", "4", "320", "8", "silu", "2048", "4", "128", "4", "4", "128", "16", "48", "128",
    "128", "640", "1", "3", "20000000", "512", "10", "sigmoid", "0.25", "4", "2560", "2", "640",
    "128", "0.25", "248044", "1", "2", "6", "2", "16", "16", "16", "16", "mprev", "0"
};
RadModelMeta loop_meta() {
    RadModelMeta m{};
    m.arch_id = "qwen4exp"; m.name = "test-loop"; m.quant = "";
    m.n_layers = 48; m.n_embd = 2560; m.n_head = 24; m.n_head_kv = 2; m.head_dim = 256;
    m.n_ff = 640; m.n_vocab = 248320; m.n_ctx_train = 262144;
    m.rms_eps = 1e-6f; m.rope_theta = 1e7f; m.rope_scale = 1.f;
    m.n_kv = (int)(sizeof(keys)/sizeof(keys[0])); m.kv_key = keys; m.kv_val = values;
    return m;
}
RadBuildCtx loop_ctx(int rank = 0, int world = 1) {
    RadBuildCtx c = build_ctx(rank, world);
    c.max_tok = 64; c.max_seqs = 4; c.max_ctx = 200000; c.max_spec = 2;
    return c;
}
std::set<int> kv_layers(const RadCtx& ctx) {
    std::set<int> layers;
    for (const auto& issue : ctx.issues)
        for (const auto& op : issue.opd)
            if (op.kind == RAD_OPK_KV) layers.insert((int)op.offset);
    return layers;
}
}

TEST(loop_declare_binds_mtp_and_virtual_layers_separately) {
    RadBuilder b; RadModelMeta meta = loop_meta(); RadBuildCtx build = loop_ctx();
    REQUIRE_EQ(qwen4exp_fp8::declare(&b, &meta, &build), RAD_OK);
    std::set<int> bindings;
    for (const auto& binding : b.binds) bindings.insert(binding.first);
    CHECK(bindings.count(48) != 0);
    for (int l=49;l<=52;++l) CHECK(bindings.count(l) != 0);

    auto fixture = kit(b, {1}, {});
    RadBatch& batch = fixture->b;
    RadCtx one{}; one.b = &b; one.batch = &batch;
    batch.loop_passes = 1; qwen4exp_fp8::step(&one, &batch);
    CHECK(one.step_fail.empty());
    const auto ordinary = kv_layers(one);
    for (int l=49;l<=52;++l) CHECK(ordinary.count(l) == 0);
    RadCtx two{}; two.b = &b; two.batch = &batch;
    batch.loop_passes = 2; qwen4exp_fp8::step(&two, &batch);
    CHECK(two.step_fail.empty());
    const auto doubled = kv_layers(two);
    CHECK(doubled.count(48) == 0);
    for (int l=49;l<=52;++l) CHECK(doubled.count(l) != 0);
    const auto& model = qwen4exp_fp8::g_model[0];
    bool after_entry = false;
    std::set<int> virtual_after;
    for (const auto& issue : two.issues) {
        if (issue.op == model.loop.op_entry_prep) after_entry = true;
        for (const auto& operand : issue.opd) {
            if (operand.kind != RAD_OPK_KV || operand.offset < 49) continue;
            CHECK(after_entry);
            virtual_after.insert((int)operand.offset);
        }
    }
    REQUIRE(after_entry);
    for (int l=49;l<=52;++l) CHECK(virtual_after.count(l) != 0);
}

TEST(loop_tp3_shards_attention_gdn_and_shared_expert) {
    RadModelMeta meta = loop_meta();
    for (int rank=0;rank<3;++rank) {
        RadBuilder b; RadBuildCtx c = loop_ctx(rank,3);
        REQUIRE_EQ(qwen4exp_fp8::declare(&b, &meta, &c), RAD_OK);
        const auto& model = qwen4exp_fp8::g_model[rank];
        CHECK_EQ(model.g.attn_zero, rank == 2);
        CHECK_EQ(model.gcfg.n_head_k, rank == 2 ? 6 : 5);
        CHECK_EQ(model.gcfg.n_head_v, rank == 2 ? 18 : 15);
        const RecWeight* gdn = find_w(b, "blk.0.ssm_inz.weight");
        REQUIRE(gdn != nullptr); REQUIRE_EQ(gdn->n_part_spans, 4);
        CHECK_EQ(gdn->part_hi[0] - gdn->part_lo[0], model.gcfg.n_head_k * 128);
        CHECK_EQ(gdn->part_hi[2] - gdn->part_lo[2], model.gcfg.n_head_v * 128);
        const RecWeight* shared = find_w(b, "blk.0.ffn_gate_up_shexp.weight");
        REQUIRE(shared != nullptr); REQUIRE(shared->span_set);
        CHECK_EQ(shared->span_lo, model.moecfg.shared_lo);
        CHECK_EQ(shared->span_hi, model.moecfg.shared_hi);
        CHECK_EQ(shared->span_hi - shared->span_lo, rank == 0 ? 128 : 256);
        const RecWeight* loop_inz = find_w(b, "loop.pass1.2.ssm_inz.lora_b");
        REQUIRE(loop_inz != nullptr); REQUIRE_EQ(loop_inz->n_part_spans, 4);
        CHECK_EQ(loop_inz->part_hi[0] - loop_inz->part_lo[0], model.gcfg.n_head_k * 128);
        CHECK_EQ(loop_inz->part_hi[2] - loop_inz->part_lo[2], model.gcfg.n_head_v * 128);
        const RecWeight* loop_sh_gu = find_w(b, "loop.pass1.2.sh_gu.lora_b");
        REQUIRE(loop_sh_gu != nullptr); REQUIRE_EQ(loop_sh_gu->n_part_spans, 2);
        CHECK_EQ(loop_sh_gu->part_hi[0] - loop_sh_gu->part_lo[0], rank == 0 ? 128 : 256);
        const RecWeight* loop_sh_dn = find_w(b, "loop.pass1.2.sh_dn.lora_a");
        REQUIRE(loop_sh_dn != nullptr); REQUIRE(loop_sh_dn->span_set);
        CHECK_EQ(loop_sh_dn->span_hi - loop_sh_dn->span_lo, rank == 0 ? 128 : 256);
        const RecWeight* loop_qg = find_w(b, "loop.pass1.3.attn_qg.lora_b");
        if (rank == 2) {
            CHECK(loop_qg == nullptr);
        } else {
            REQUIRE(loop_qg != nullptr); REQUIRE(loop_qg->span_set);
            CHECK_EQ(loop_qg->span_hi - loop_qg->span_lo, 2 * model.g.q_dim());
        }
    }
}

TEST(loop_proj_runs_after_entry) {
    RadModelMeta meta = loop_meta();
    std::vector<float> dirs((size_t)meta.n_layers * meta.n_embd, 0.f);
    std::vector<float> scales((size_t)meta.n_layers, 1.f);
    RadControlVector cv{};
    cv.dir = dirs.data(); cv.scales = scales.data(); cv.n_embd = meta.n_embd; cv.n_layers = meta.n_layers;
    RadBuilder b; RadBuildCtx build = loop_ctx(); build.cvec = &cv;
    REQUIRE_EQ(qwen4exp_fp8::declare(&b, &meta, &build), RAD_OK);
    auto& model = qwen4exp_fp8::g_model[0];
    auto fixture = kit(b, {1}, {});
    RadBatch& batch = fixture->b;
    batch.loop_passes = 2; batch.control_vector = 1;
    RadCtx run{}; run.b = &b; run.batch = &batch;
    qwen4exp_fp8::step(&run, &batch);
    REQUIRE(run.step_fail.empty());
    size_t entry = run.issues.size();
    for (size_t i=0;i<run.issues.size();++i) if (run.issues[i].op == model.loop.op_entry_prep) entry = i;
    REQUIRE(entry < run.issues.size());
    for (int l=2;l<6;++l) {
        const auto& layer = model.layers[(size_t)l];
        int proj = 0;
        for (size_t i=0;i<run.issues.size();++i) {
            const auto op = run.issues[i].op;
            if (layer.proj.op && op == layer.proj.op) { ++proj; CHECK(i > entry); }
        }
        CHECK_EQ(proj, 1);
    }
}

TEST(loop_t2_verify_binds_virtual_kv_and_num_accepted) {
    RadBuilder b; RadModelMeta meta = loop_meta(); RadBuildCtx build = loop_ctx();
    REQUIRE_EQ(qwen4exp_fp8::declare(&b, &meta, &build), RAD_OK);
    auto& model = qwen4exp_fp8::g_model[0];
    auto fixture = kit(b, {3}, {});
    RadBatch& batch = fixture->b;
    batch.loop_passes = 2; batch.draft_pass = 0;
    RadCtx run{}; run.b = &b; run.batch = &batch;
    qwen4exp_fp8::step(&run, &batch);
    REQUIRE(run.step_fail.empty());
    std::set<int> gdn_v_layers, attn_v_layers;
    int gdn_v_ops = 0;
    for (const auto& issue : run.issues) {
        int kv_layer = -1;
        bool has_nacc = false;
        for (const auto& opd : issue.opd) {
            if (opd.kind == RAD_OPK_KV && opd.offset >= 49) kv_layer = (int)opd.offset;
            if (opd.kind == RAD_OPK_RAW && opd.raw == (const void*)batch.num_accepted) has_nacc = true;
        }
        if (kv_layer >= 49 && (issue.opd.size() > 5)) {
            const RecOp* rec = b.op_of(issue.op);
            if (rec && (rec->op.rfind("gdn_", 0) == 0)) {
                ++gdn_v_ops;
                CHECK(has_nacc);
                gdn_v_layers.insert(kv_layer);
            } else if (rec && (rec->op.rfind("attn_", 0) == 0 || rec->op.find("kv_store") != std::string::npos)) {
                attn_v_layers.insert(kv_layer);
            }
        }
    }
    CHECK(gdn_v_ops >= 3);
    CHECK(gdn_v_layers.count(49) != 0);
    CHECK(gdn_v_layers.count(50) == 0);
    CHECK(gdn_v_layers.count(51) != 0);
    CHECK(gdn_v_layers.count(52) != 0);
    CHECK(attn_v_layers.count(50) != 0);

    RadCtx pctx{}; pctx.b = &b;
    model.loop.on = true;
    RadBatch lp1 = batch; lp1.loop_passes = 1; lp1.draft_pass = 0;
    RadBatch lp2 = batch; lp2.loop_passes = 2; lp2.draft_pass = 0;
    CHECK(qwen4exp_fp8::pass_key(&pctx, &lp1, nullptr) != qwen4exp_fp8::pass_key(&pctx, &lp2, nullptr));
    lp1.draft_pass = 1; lp2.draft_pass = 1;
    CHECK_EQ(qwen4exp_fp8::pass_key(&pctx, &lp1, nullptr), qwen4exp_fp8::pass_key(&pctx, &lp2, nullptr));
}

TEST(loop_pass_changes_the_architecture_key) {
    RadBuilder builder;
    RadCtx ctx{};
    ctx.b = &builder;
    RadBatch batch{};
    batch.phase = RAD_PHASE_DECODE;
    auto& model = qwen4exp_fp8::g_model[rad_slot(&ctx)];
    model.loop.on = true;
    batch.loop_passes = 1;
    const uint64_t single = qwen4exp_fp8::pass_key(&ctx, &batch, nullptr);
    batch.loop_passes = 2;
    const uint64_t doubled = qwen4exp_fp8::pass_key(&ctx, &batch, nullptr);
    CHECK(single != doubled);
    model.loop.on = false;
    CHECK_EQ(qwen4exp_fp8::pass_key(&ctx, &batch, nullptr), single);
}

RAD_TEST_MAIN()
