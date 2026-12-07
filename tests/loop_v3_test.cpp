/* Request and cache identity checks for loop adapters. */
#include "server_fakes.h"
#include "sched/mem_iface.h"
#include "mem/kv.h"
#include "mem/pools.h"
#include "mem/prefix.h"
#include "rad_abi.h"
#include "rad_plugin.h"
#define SCHED_FAKES_KV_ONLY
#include "sched_fakes.h"
#include <dlfcn.h>

namespace {
struct FloatTensor {
    std::vector<float> data;
    RadTensor t{};
    FloatTensor(int rows, int cols, float fill) : data((size_t)rows * cols + 1, fill) {
        t.data = data.data(); t.dtype = RAD_F32; t.rank = 2;
        t.shape[0] = rows; t.shape[1] = cols; t.stride[0] = cols; t.stride[1] = 1;
        data.back() = 12345.f;
    }
};
struct RefPlugin {
    void* h = nullptr;
    int (*count)() = nullptr;
    const RadKernelInfo* (*at)(int) = nullptr;
    RefPlugin() {
        const char* home = std::getenv("RADIANCE_HOME");
        if (home) h = dlopen((std::string(home) + "/kernels/libref.so").c_str(), RTLD_NOW | RTLD_LOCAL);
        if (h) { count = (int (*)())dlsym(h, "rad_kernel_count"); at = (const RadKernelInfo* (*)(int))dlsym(h, "rad_kernel_at"); }
    }
    ~RefPlugin() { if (h) dlclose(h); }
    int run(const char* op, std::vector<RadTensor> ts, std::vector<RadParam> ps) {
        if (!count || !at) return RAD_E_NOKERNEL;
        for (int i = 0; i < count(); ++i) {
            const RadKernelInfo* k = at(i);
            if (k && k->launch && std::strcmp(k->op, op) == 0) {
                RadArgs a{}; a.t = ts.data(); a.n_t = (int)ts.size(); a.p = ps.data(); a.n_p = (int)ps.size();
                a.world_size = 1;
                return k->launch(&a, nullptr);
            }
        }
        return RAD_E_NOKERNEL;
    }
};

struct Tensor {
    std::vector<uint32_t> storage;
    RadTensor t{};
    Tensor(uint32_t dtype, int rows, int cols) : storage((size_t)rows * cols + 4, 0) {
        t.data = storage.data(); t.dtype = dtype; t.rank = 2;
        t.shape[0] = rows; t.shape[1] = cols; t.stride[0] = cols; t.stride[1] = 1;
    }
    void set(int i, float v) { rad_store_f32(t.data, t.dtype, i, v); }
    size_t bytes() const { return (size_t)t.shape[0] * t.shape[1] * (t.dtype == RAD_BF16 ? 2 : 4); }
};
}

TEST(loop_router_fused_matches_unfused) {
    RefPlugin ref;
    for (bool gate : {false, true}) {
        constexpr int M = 3, K = 4, E = 4, R = 2, TOP = 2;
        Tensor x(RAD_BF16,M,K), w(RAD_BF16,E,K), gw(RAD_BF16,1,K), mid(RAD_BF16,M,R), lw(RAD_BF16,E,R);
        Tensor logits(RAD_BF16,M,E), plain(RAD_BF16,M,E), g0(RAD_BF16,M,1), g1(RAD_BF16,M,1);
        Tensor ids0(RAD_I32,M,TOP), ids1(RAD_I32,M,TOP), prob0(RAD_BF16,M,TOP), prob1(RAD_BF16,M,TOP);
        Tensor sorted0(RAD_I32,M,TOP), sorted1(RAD_I32,M,TOP), off0(RAD_I32,1,E+1), off1(RAD_I32,1,E+1), count0(RAD_I32,1,E), count1(RAD_I32,1,E);
        for (int i=0;i<M*K;++i) x.set(i, float((i%7)-3)*0.125f);
        for (int i=0;i<E*K;++i) w.set(i, float((i%9)-4)*0.125f);
        for (int i=0;i<K;++i) gw.set(i, float(i+1)*0.125f);
        for (int i=0;i<M*R;++i) mid.set(i, float(i+1)*0.125f);
        for (int i=0;i<E*R;++i) lw.set(i, float(i-3)*0.125f);
        auto p = std::vector<RadParam>{RAD_INT("M",64),RAD_INT("K",K),RAD_INT("n_expert",E),RAD_INT("n_local",E),RAD_INT("top_k",TOP),RAD_INT("norm",1),RAD_INT("R",R),RAD_STR("dtype","bf16")};
        REQUIRE_EQ(ref.run("router_gemm_lora_topk_scatter", {x.t,w.t,gate?gw.t:RadTensor{},mid.t,lw.t,logits.t,ids0.t,prob0.t,sorted0.t,off0.t,count0.t,gate?g0.t:RadTensor{}},p),RAD_OK);
        auto gemm = std::vector<RadParam>{RAD_INT("M",M),RAD_INT("N",E),RAD_INT("K",K),RAD_STR("dtype","bf16")};
        REQUIRE_EQ(ref.run("gemm_nt",{x.t,w.t,plain.t},gemm),RAD_OK);
        auto add = std::vector<RadParam>{RAD_INT("M",64),RAD_INT("N",E),RAD_INT("K",R),RAD_STR("dtype","bf16")};
        REQUIRE_EQ(ref.run("loop_v3_lora_b_add",{mid.t,lw.t,plain.t,plain.t},add),RAD_OK);
        REQUIRE_EQ(ref.run("router_topk_scatter",{plain.t,ids1.t,prob1.t,sorted1.t,off1.t,count1.t},p),RAD_OK);
        if (gate) { gemm[1] = RAD_INT("N",1); REQUIRE_EQ(ref.run("gemm_nt",{x.t,gw.t,g1.t},gemm),RAD_OK); CHECK_EQ(std::memcmp(g0.t.data,g1.t.data,g0.bytes()),0); }
        for (const auto& pair : {std::pair<Tensor*,Tensor*>{&logits,&plain},{&ids0,&ids1},{&prob0,&prob1},{&sorted0,&sorted1},{&off0,&off1},{&count0,&count1}})
            CHECK_EQ(std::memcmp(pair.first->t.data,pair.second->t.data,pair.first->bytes()),0);
    }
}

TEST(loop_reference_projection_kernels) {
    RefPlugin ref;
    FloatTensor x(3, 2, 1), w(2, 2, 1), y(3, 2, 1), z(3, 2, 0), a(2, 2, 1), b(2, 2, 1);
    auto params = std::vector<RadParam>{RAD_INT("M", 64), RAD_INT("N", 2), RAD_INT("K", 2), RAD_STR("dtype", "f32")};
    REQUIRE_EQ(ref.run("loop_v3_lora_b_add", {x.t,w.t,y.t,y.t}, params), RAD_OK);
    for (int i = 0; i < 6; ++i) CHECK_EQ(y.data[i], 3.f);
    CHECK_EQ(y.data.back(), 12345.f);
    REQUIRE_EQ(ref.run("loop_v3_mixer_apply", {x.t,w.t,y.t,w.t,y.t}, params), RAD_OK);
    for (int i = 0; i < 6; ++i) CHECK_EQ(y.data[i], 5.f);
    REQUIRE_EQ(ref.run("loop_v3_entry_a_sum", {x.t,w.t,x.t,w.t,z.t}, params), RAD_OK);
    for (int i = 0; i < 6; ++i) CHECK_EQ(z.data[i], 4.f);
    for (int n : {2, 3}) {
        auto p = std::vector<RadParam>{RAD_INT("M", 64), RAD_INT("N0", 2), RAD_INT("N1", 2), RAD_INT("N2", 2), RAD_INT("K", 2), RAD_STR("dtype", "f32")};
        std::vector<RadTensor> in{x.t,w.t,a.t}; if (n == 3) in.push_back(b.t);
        in.push_back(z.t); in.push_back(y.t); if (n == 3) in.push_back(x.t);
        REQUIRE_EQ(ref.run(n == 2 ? "loop_v3_lora_a2" : "loop_v3_lora_a3", in, p), RAD_OK);
        for (int i = 0; i < 6; ++i) { CHECK_EQ(z.data[i], 2.f); CHECK_EQ(y.data[i], 2.f); }
    }
}

TEST(loop_reference_norm_and_entry) {
    RefPlugin ref;
    for (int match : {0, 1}) {
        FloatTensor anchor(3, 2, 2), prev(3, 2, 1), weight(1, 2, 1), norm_s(1, 2, 2), gate(1, 2, 0.5f), na(3, 2, 0), ns(3, 2, 0);
        auto p = std::vector<RadParam>{RAD_INT("M", 64), RAD_INT("hc", 1), RAD_INT("d", 2), RAD_F64("eps", 0), RAD_INT("rms_match_ns", match), RAD_STR("dtype", "f32")};
        REQUIRE_EQ(ref.run("loop_v3_entry_prep", {anchor.t,prev.t,weight.t,norm_s.t,gate.t,na.t,ns.t,prev.t}, p), RAD_OK);
        for (int i = 0; i < 6; ++i) { CHECK_NEAR(na.data[i], 1.f, 1e-6); CHECK_NEAR(ns.data[i], 2.f, 1e-6); CHECK_NEAR(prev.data[i], match ? 2.f : 3.f, 1e-6); }
        CHECK_EQ(prev.data.back(), 12345.f);
        REQUIRE_EQ(ref.run("loop_v3_grouped_rmsnorm", {anchor.t,weight.t,na.t}, p), RAD_OK);
        for (int i = 0; i < 6; ++i) CHECK_NEAR(na.data[i], 1.f, 1e-6);
    }
}

TEST(loop_reference_multiple_b_and_ab) {
    RefPlugin ref;
    for (int n : {2, 3}) {
        FloatTensor mid(3, 2, 1), w(2, 2, 1), y0(3, 2, 1), y1(3, 2, 1), y2(3, 2, 1);
        auto p = std::vector<RadParam>{RAD_INT("M", 64), RAD_INT("N0", 2), RAD_INT("N1", 2), RAD_INT("N2", 2), RAD_INT("K", 2), RAD_STR("dtype", "f32")};
        std::vector<RadTensor> ts{mid.t,w.t,y0.t,mid.t,w.t,y1.t};
        if (n == 3) { ts.push_back(mid.t); ts.push_back(w.t); ts.push_back(y2.t); }
        ts.push_back(y0.t); ts.push_back(y1.t); if (n == 3) ts.push_back(y2.t);
        REQUIRE_EQ(ref.run(n == 2 ? "loop_v3_lora_b2_add" : "loop_v3_lora_b3_add", ts, p), RAD_OK);
        for (int i = 0; i < 6; ++i) { CHECK_EQ(y0.data[i], 3.f); CHECK_EQ(y1.data[i], 3.f); if (n == 3) CHECK_EQ(y2.data[i], 3.f); }
        CHECK_EQ(y0.data.back(), 12345.f);
    }
    FloatTensor x(3, 2, 1), wa(16, 2, 1), wb(2, 16, 1), y(3, 2, 1);
    auto p = std::vector<RadParam>{RAD_INT("M", 64), RAD_INT("N", 2), RAD_INT("K", 2), RAD_STR("dtype", "f32")};
    REQUIRE_EQ(ref.run("loop_v3_lora_ab_add", {x.t,wa.t,wb.t,y.t,y.t}, p), RAD_OK);
    for (int i = 0; i < 6; ++i) CHECK_EQ(y.data[i], 33.f);
    CHECK_EQ(y.data.back(), 12345.f);
}

TEST(loop_request_parsing) {
    Fixture f;
    for (bool adapter : {false, true}) {
        OaiLimits lim = f.limits();
        lim.has_loop_adapter = adapter;
        for (const auto& c : {std::pair<const char*, int>{"\"reasoning_effort\":\"xhigh\"", adapter ? 2 : 1},
                              {"\"reasoning_effort\":\"xhigh\",\"loop_passes\":1", 1},
                              {"\"reasoning_effort\":\"low\",\"loop_passes\":2", 2}}) {
            OaiRequest r; ApiError e;
            std::string body = std::string("{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],") + c.first + "}";
            int rc = parse_chat_request(body, f.odeps(), lim, &r, &e);
            if (c.second == 2 && !adapter) { CHECK_EQ(rc, RAD_E_INVAL); CHECK_EQ(e.status, 400); }
            else { CHECK_EQ(rc, RAD_OK); CHECK_EQ(r.loop_passes, c.second); }
        }
        for (const char* value : {"0", "3", "\"x\"", "1.5"}) {
            for (bool chat : {false, true}) {
                OaiRequest r; ApiError e;
                std::string body = chat ? "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]," : "{\"prompt\":\"hi\",";
                body += std::string("\"loop_passes\":") + value + "}";
                int rc = chat ? parse_chat_request(body, f.odeps(), lim, &r, &e)
                              : parse_completion_request(body, f.odeps(), lim, &r, &e);
                CHECK_EQ(rc, RAD_E_INVAL); CHECK_EQ(e.status, 400);
            }
        }
        for (int value : {0, 1, 2}) {
            OaiRequest r; ApiError e;
            std::string body = value ? "{\"prompt\":\"hi\",\"loop_passes\":" + std::to_string(value) + "}" : "{\"prompt\":\"hi\"}";
            int rc = parse_completion_request(body, f.odeps(), lim, &r, &e);
            if (value == 2 && !adapter) { CHECK_EQ(rc, RAD_E_INVAL); CHECK_EQ(e.status, 400); }
            else { CHECK_EQ(rc, RAD_OK); CHECK_EQ(r.loop_passes, value ? value : 1); }
        }
    }
}

TEST(loop_media_identity) {
    Request r{};
    std::vector<MMContentKey> keys;
    r.loop_passes = 1;
    media_keys(r, &keys, 0, 123);
    CHECK(keys.empty());
    r.loop_passes = 2;
    media_keys(r, &keys, 0, 123);
    REQUIRE_EQ(keys.size(), 1u);
    CHECK(keys[0].hash != 0);
    const auto hash = keys[0].hash;
    media_keys(r, &keys, 0, 124);
    REQUIRE_EQ(keys.size(), 1u);
    CHECK(keys[0].hash != hash);
}

TEST(loop_scheduler_batches_are_homogeneous_and_fair) {
    Program prog;
    prog.ops.emplace_back(); prog.buffers.emplace_back();
    prog.meta.n_ctx_train = 512; prog.meta.n_vocab = 1024;
    KVGroupInfo group;
    group.name = "full"; group.decl.kind = RAD_KV_FULL; group.block_size = 16;
    prog.kv_groups.push_back(group);
    Config cfg;
    cfg.max_tok = 32; cfg.max_seqs = 4; cfg.max_ctx = 512; cfg.n_spec = 0;
    cfg.checkpoint_interval = 256; cfg.prefix_cache = true; cfg.prefix_exact = false; cfg.prefill_room_gate = false;
    sched_fake::FakeKV kv;
    kv.setup(prog.kv_groups, cfg.max_ctx, 256, 16);
    sched_fake::FakePC pc;
    pc.kv = &kv; pc.groups = {0};
    Scheduler sch;
    REQUIRE_EQ(rad_dev_set(0), RAD_OK);
    RadStream stream = nullptr;
    REQUIRE_EQ(rad_stream_create(&stream, 0), RAD_OK);
    std::vector<BatchBuilder::RankIO> rio{{0, stream, &prog}};
    REQUIRE_EQ(sch.init(prog,cfg,&kv,&pc,rio), RAD_OK);
    for (int depth : {1, 2}) {
        auto r = std::make_unique<Request>();
        r->id = (uint64_t)depth; r->loop_passes = depth; r->max_tokens = 4;
        r->prompt = {10,11,12,13};
        REQUIRE_EQ(sch.add(std::move(r)), RAD_OK);
    }
    std::vector<int> depths;
    for (int step = 0; step < 24; ++step) {
        const RadBatch* batch = sch.step();
        if (!batch) break;
        REQUIRE(batch->draft_pass == 0);
        REQUIRE(batch->loop_passes == 1 || batch->loop_passes == 2);
        const auto& plan = sch.plan();
        REQUIRE(!plan.e.empty());
        for (const auto& entry : plan.e) { REQUIRE(entry.req != nullptr); CHECK_EQ(entry.req->loop_passes, batch->loop_passes); }
        depths.push_back(batch->loop_passes);
        std::vector<int32_t> accepted(plan.e.size(),0), tokens(plan.e.size(),7);
        std::vector<uint8_t> eos(plan.e.size(),0);
        Scheduler::StepResult result;
        result.n_seq = (int)plan.e.size(); result.n_accepted = accepted.data(); result.token = tokens.data(); result.eos = eos.data();
        REQUIRE_EQ(sch.commit(result), RAD_OK);
    }
    REQUIRE(depths.size() >= 4);
    for (size_t i=1;i<depths.size();++i) CHECK(depths[i] != depths[i-1]);
    REQUIRE(sch.find(1) != nullptr);
    REQUIRE(sch.find(2) != nullptr);
    CHECK_EQ((int)sch.find(1)->state, (int)ReqState::Finished);
    CHECK_EQ((int)sch.find(2)->state, (int)ReqState::Finished);
    sch.fini();
    rad_stream_destroy(stream);
}

TEST(loop_prefix_cache_isolation) {
    Config cfg;
    cfg.vram_weights_mib = 1; cfg.vram_kv_mib = 1; cfg.gpu_headroom_mib = 1;
    cfg.host_pool_mib = 0; cfg.max_seqs = 8; cfg.checkpoint_interval = 64; cfg.prefix_cache = true;
    Pools pools;
    REQUIRE_EQ(pools.configure(cfg, 0, &rad_malloc_allocator(), &rad_malloc_allocator()), RAD_OK);
    KVGroupInfo group;
    group.name = "full"; group.decl.kind = RAD_KV_FULL; group.decl.dtype = RAD_BF16;
    group.decl.n_head_kv = 2; group.decl.head_dim = 8; group.block_size = 16; group.layers = {0, 1};
    KVManager kv;
    REQUIRE_EQ(kv.configure({KVGroupInfo{}, group}, cfg, pools.kv()), RAD_OK);
    PrefixCache pc;
    REQUIRE_EQ(pc.configure(cfg, &kv, cfg.checkpoint_interval), RAD_OK);
    PCBinding<PrefixCache> binding(&pc);
    binding.loop_salt_id = 123;
    Request two;
    two.id = 1; two.loop_passes = 2;
    for (int i = 0; i < 64; ++i) two.prompt.push_back(100 + i);
    REQUIRE_EQ(kv.add_sequence(two.id), RAD_OK);
    REQUIRE_EQ(kv.ensure(two.id, 64), RAD_OK);
    std::vector<std::vector<int32_t>> tables;
    for (int32_t g : pc.cached_groups()) tables.push_back(kv.block_table(two.id, g));
    REQUIRE_EQ(binding.insert(two, tables, 64), RAD_OK);
    kv.free_sequence(two.id);
    Request one = two; one.id = 2; one.loop_passes = 1;
    Request repeat = two; repeat.id = 3;
    one.prompt.push_back(999);
    repeat.prompt.push_back(999);
    CHECK_EQ(binding.lookup(one, nullptr, nullptr).n_attn_tokens, 0);
    CHECK_EQ(binding.lookup(repeat, nullptr, nullptr).n_attn_tokens, 64);
}

RAD_TEST_MAIN()
