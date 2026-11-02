/* sched_test.cpp -- the scheduler, chunker, step batch, derivations and draft controller, against
 * fakes for core/mem and the device layer (sched_fakes.h).
 */
#include "rad_test.h"

#include "mm/cache.h"
#include "mm/processor.h"
#include "sched/mtp_couple_bind.h"
#include "sched/scheduler.h"
#include "sched/advance_impl.h"
#include "sched/derive.h"
#include "server/sink.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <new>
#include <string>
#include <thread>

#include <unistd.h>

using namespace rad;

/* ================================================================== allocation counter */
/* The step path must not allocate. Counting through a replaced global operator new is the only
 * reliable check: review can miss a vector that grows on the ten-thousandth request, which shows
 * up as an unreproducible latency spike. */
static long g_allocs = 0;
static bool g_counting = false;

/* malloc/free is a matched pair for a replaced global new/delete, but GCC's
 * -Wmismatched-new-delete does not model the replacement and reports every inlined delete in this
 * translation unit as a free() on a pointer that came from new. */
#if defined(__GNUC__) && !defined(__clang__)
#  pragma GCC diagnostic ignored "-Wmismatched-new-delete"
#endif

void* operator new(size_t n) {
    if (g_counting) ++g_allocs;
    void* p = std::malloc(n ? n : 1);
    if (!p) throw std::bad_alloc();
    return p;
}
void* operator new[](size_t n) { return operator new(n); }
/* The nothrow forms too (std::get_temporary_buffer uses them): left to the runtime, their blocks
 * would reach the free() below, a mismatch under ASan, and their allocations would go uncounted. */
void* operator new(size_t n, const std::nothrow_t&) noexcept {
    if (g_counting) ++g_allocs;
    return std::malloc(n ? n : 1);
}
void* operator new[](size_t n, const std::nothrow_t& t) noexcept { return operator new(n, t); }
void  operator delete(void* p, const std::nothrow_t&) noexcept { std::free(p); }
void  operator delete[](void* p, const std::nothrow_t&) noexcept { std::free(p); }
void  operator delete(void* p) noexcept { std::free(p); }
void  operator delete[](void* p) noexcept { std::free(p); }
void  operator delete(void* p, size_t) noexcept { std::free(p); }
void  operator delete[](void* p, size_t) noexcept { std::free(p); }

#include "sched_fakes.h"

using namespace sched_fake;

namespace {

/* ------------------------------------------------------------------ a declared program */
/* A paged group beside a linear one: the chunk geometry reconciles the two, so a second paged
 * group would add nothing.
 *
 * The op carries a schema because that is where the chunk parameter is identified
 * (RAD_PROLE_SEQ_CHUNK). The geometry and the kernel's constraint must name the same key, since a
 * constraint on a key the geometry lacks does not hold (rad_abi.h). */
static const RadParamSpec g_gdn_ps[] = {
    { "M",     RAD_P_INT, RAD_REQUIRED, RAD_PROLE_NONE },
    { "chunk", RAD_P_INT, RAD_DERIVED,  RAD_PROLE_SEQ_CHUNK },
};
static const RadOpSchema g_gdn_schema = { "gdn_chunk_scan", g_gdn_ps, 2, nullptr, 0, "test" };
static RadConstraint g_gdn_c[] = { RAD_CDIV("chunk", 64) };
static RadKernelInfo g_gdn_ki;
static KernelRow     g_gdn_row;

struct Fixture {
    Program prog;
    Config  cfg;
    FakeKV  kv;
    FakePC  pc;
    Scheduler sch;
    std::vector<void*> owned;

    ~Fixture() { sch.fini(); for (void* p : owned) std::free(p); }

    void build(int64_t blocks = 4096, int64_t states = 64, int64_t max_tok = 512,
               int64_t max_ctx = 4096, bool windowed = false, bool linear = true) {
        g_gdn_ki = RadKernelInfo{};
        g_gdn_ki.name = "gdn_fake";
        g_gdn_ki.op = "gdn_chunked";
        g_gdn_ki.constraints = g_gdn_c;
        g_gdn_ki.n_constraints = 1;
        g_gdn_row = KernelRow{ &g_gdn_ki, "fake", 0, 0 };

        prog.meta.n_ctx_train = 4096;
        /* Above the 1000 + i the requests below spell: admission refuses ids past the
         * vocabulary, and these prompts must be admissible. */
        prog.meta.n_vocab = 65536;

        /* index 0 is the sentinel every handle table in Program carries */
        prog.ops.emplace_back();
        prog.buffers.emplace_back();

        KVGroupInfo attn;
        attn.name = "attn";
        attn.decl.kind = RAD_KV_FULL;
        attn.block_size = 16;
        prog.kv_groups.push_back(attn);

        /* `linear` false: a full-attention trunk, as Gemma 4's (with `windowed`, its sliding
         * layers), and no GDN op or state buffers below. */
        if (linear) {
            KVGroupInfo lin;
            lin.name = "gdn";
            lin.decl.kind = RAD_KV_LINEAR;
            lin.decl.state_dim[0] = 128; lin.decl.state_dim[1] = 128;
            prog.kv_groups.push_back(lin);

            KVGroupInfo conv;
            conv.name = "conv";
            conv.decl.kind = RAD_KV_CONV;
            conv.decl.conv_width = 4;
            prog.kv_groups.push_back(conv);
        }

        /* A windowed paged group, as sliding-window checkpoints pair with a full group. Not
         * prefix-cached: prefix.cpp indexes only groups whose blocks below the window stay put.
         * Tests wanting a prefix cache over a WINDOW+FULL pair trim pc.groups to the cached ones. */
        if (windowed) {
            KVGroupInfo win;
            win.name = "swa";
            win.decl.kind = RAD_KV_WINDOW;
            win.decl.window = 64;
            win.block_size = 16;
            win.layers = { 2 };   /* bound to a trunk layer, the group a trunk attention reads;
                                   * a drafter's own group is bound at the trunk's layer count and
                                   * above (rad_bind_layer_kv at the drafter declare) */
            prog.kv_groups.push_back(win);
            prog.meta.n_layers = 16;   /* trunk layers 0..15; the drafter tests' appended group
                                        * stays unbound, and unbound is not trunk-owned */
        }

        if (linear) {
            OpInfo op;
            op.op = "gdn_chunk_scan";
            op.schema = &g_gdn_schema;
            Band b;
            b.hi = 4096;
            b.dom[RAD_DOMAIN_DEVICE].row = &g_gdn_row;
            /* The architecture plugin's declared geometry, in arch/common/rad_block_gdn.h's
             * spelling, the key its schema marks RAD_PROLE_SEQ_CHUNK. Both this and the kernel's
             * constraint contribute. */
            b.dom[RAD_DOMAIN_DEVICE].geom.set_i("chunk", 64);
            op.bands.push_back(b);
            prog.ops.push_back(op);

            add_derived("seq_start", "seq_start_index", 257);
            add_derived("chunk_bounds", "state_chunk_bounds", 4097);
            add_derived("conv_idx", "conv_state_index", 256);
        }

        cfg.max_tok = max_tok;
        cfg.max_seqs = 32;
        cfg.max_ctx = max_ctx;
        cfg.checkpoint_interval = 256;
        cfg.prefix_cache = true;
        /* The fixture runs --prefix-resume nearest (a tail snapshot at the last quantum
         * boundary, a hit at any snapshot or block); the exact-resume tests set prefix_exact
         * (--prefix-resume exact, the engine's default) themselves. */
        cfg.prefix_exact = false;
        /* Config::n_spec defaults to -1 (`auto`), which engine_bringup resolves; this fixture
         * skips that, and DraftController::configure refuses a negative depth. Speculation tests
         * set their own depth. */
        cfg.n_spec = 0;

        kv.setup(prog.kv_groups, cfg.max_ctx, blocks, states);
        pc.kv = &kv;
        pc.groups.clear();
        for (size_t i = 0; i < prog.kv_groups.size(); ++i)
            if (kv.geom.g[i].paged) pc.groups.push_back((int32_t)i);
    }

    void add_derived(const char* name, const char* derive, int64_t n, rad_kvgroup kv = 0) {
        BufferInfo b;
        b.name = name;
        b.decl.dtype = RAD_I32;
        b.decl.rank = 1;
        b.decl.shape[0] = n;
        b.decl.kind = RAD_BUF_DERIVED;
        b.decl.derive = derive;
        b.decl.kv = kv;
        b.bytes = n * 4;
        void* p = std::calloc(1, (size_t)b.bytes);
        owned.push_back(p);
        b.ptr = p;
        prog.buffers.push_back(b);
    }

    int start() {
        std::vector<BatchBuilder::RankIO> rio;
        rio.push_back({ 0, nullptr, &prog });
        const int st = sch.init(prog, cfg, &kv, &pc, rio);
        /* A kept KV refusal expires after kRefusalRetryUs of wall time. The cases that count how
         * often a refused request is asked take it never to expire, so a loaded machine that
         * stalls one for a quarter second cannot fail it; the case about the bound sets its own. */
        sch.set_refusal_retry_us(INT64_C(1) << 40);
        return st;
    }

    const int32_t* derived(const char* name) const {
        for (const BufferInfo& b : prog.buffers)
            if (b.name == name) return (const int32_t*)b.ptr;
        return nullptr;
    }

    uint64_t next_id = 1;
    /* A request for prompt tokens 1000, 1001, ... */
    std::unique_ptr<Request> request(int n_prompt, int max_tokens) {
        auto r = std::make_unique<Request>();
        r->id = next_id++;
        r->max_tokens = max_tokens;
        r->prompt.resize((size_t)n_prompt);
        for (int i = 0; i < n_prompt; ++i) r->prompt[(size_t)i] = 1000 + i;
        return r;
    }
    /* Its id, or 0 when the scheduler refused it. */
    uint64_t add(std::unique_ptr<Request> r) {
        const uint64_t id = r->id;
        return sch.add(std::move(r)) < 0 ? 0 : id;
    }

    uint64_t submit(int n_prompt, int max_tokens = 64, int priority = 0, bool ignore_eos = false) {
        auto r = request(n_prompt, max_tokens);
        r->priority = priority;
        r->ignore_eos = ignore_eos;
        return add(std::move(r));
    }

    /* One whose prompt carries a picture the encoder has not run yet: it waits in the queue until
     * `*item` says it is encoded. */
    uint64_t submit_unencoded(int n_prompt, int max_tokens, std::shared_ptr<mm::Item>* item) {
        auto r = request(n_prompt, max_tokens);
        *item = std::make_shared<mm::Item>();
        r->media = std::make_shared<mm::PromptMedia>();
        r->media->items.push_back(mm::Placed{*item, 0});
        return add(std::move(r));
    }

    /* The same, with the server's sink attached, for what a request tells its client. */
    uint64_t submit_to(server::Sink* sink, int n_prompt, int max_tokens) {
        auto r = request(n_prompt, max_tokens);
        r->sink = sink;
        return add(std::move(r));
    }

    /* Commit the planned step: every entry sampled `token`, ended when `eos`, and accepted
     * `acc(entry)` drafts (none when `acc` is empty). */
    int commit(int32_t token, uint8_t eos = 0,
               const std::function<int32_t(const StepEntry&)>& acc = nullptr) {
        const StepPlan& p = sch.plan();
        std::vector<int32_t> a(p.e.size(), 0), t(p.e.size(), token);
        std::vector<uint8_t> e(p.e.size(), eos);
        if (acc)
            for (size_t i = 0; i < p.e.size(); ++i) a[i] = acc(p.e[i]);
        Scheduler::StepResult r;
        r.n_seq = (int)p.e.size();
        r.n_accepted = a.data();
        r.token = t.data();
        r.eos = e.data();
        return sch.commit(r);
    }

    /* Commit a step in which every sequence produced one token and none ended. */
    void commit_plain(int32_t token = 7) { CHECK_OK(commit(token)); }
};

/* A uniformly random number of `e`'s drafts accepted, 0..n_spec, from an LCG. */
int32_t random_accept(uint32_t& rng, const StepEntry& e) {
    rng = rng * 1664525u + 1013904223u;
    return e.n_spec > 0 ? (int32_t)((rng >> 16) % (uint32_t)(e.n_spec + 1)) : 0;
}

}  /* namespace */

/* ================================================================== the fakes are linked */
/* Every check below reads device memory as host memory through the weak fakes. One device call
 * core/ makes and the fakes lack pulls the real backend's dispatch.cpp.o into the link, which
 * replaces every fake; the binary then still runs, on another backend, and proves something
 * else. */
TEST(the_device_fakes_are_the_ones_linked) {
    g_fake_device = false;
    void* p = rad_dev_alloc(16, RAD_MEM_DEVICE);
    CHECK(p != nullptr);
    CHECK(g_fake_device);
    rad_dev_free(p, RAD_MEM_DEVICE);
}

/* ================================================================== geometry + chunking */
TEST(chunk_geometry_is_computed_not_configured) {
    Fixture f;
    f.build();
    CHECK_OK(f.start());
    const ChunkGeometry& g = f.sch.geometry();
    CHECK_EQ(g.attn_block, 16);           /* off the paged group */
    CHECK_EQ(g.state_chunk, 64);          /* off the resolved GDN kernel's DIV constraint */
    CHECK_EQ(g.quantum, 64);              /* lcm */
    CHECK_EQ(g.checkpoint_interval, 256); /* already a multiple of the quantum */
    CHECK_EQ(g.min_max_tok, 64);
}

TEST(chunk_geometry_rounds_the_checkpoint_interval_up_to_a_legal_chunk) {
    Fixture f;
    f.build();
    f.cfg.checkpoint_interval = 200;      /* not a multiple of 64 */
    CHECK_OK(f.start());
    CHECK_EQ(f.sch.geometry().checkpoint_interval, 256);
}

/* A model with no linear state checkpoints only for a trunk window: the snapshot of the window
 * behind a prompt's tail is what a prefix hit resumes from. A drafter's own window alone takes no
 * checkpoint and leaves the hit at any block: draft refill recomputes it. */
TEST(chunk_geometry_snapshots_a_trunk_window_and_not_a_drafters) {
    for (int drafter = 0; drafter < 2; ++drafter) {
        Program prog;
        prog.meta.n_layers = 16;
        prog.kv_groups.emplace_back();
        KVGroupInfo attn;
        attn.name = "attn";
        attn.decl.kind = RAD_KV_FULL;
        attn.block_size = 16;
        attn.layers = { 0 };
        prog.kv_groups.push_back(attn);
        KVGroupInfo win;
        win.name = "swa";
        win.decl.kind = RAD_KV_WINDOW;
        win.decl.window = 64;
        win.block_size = 16;
        win.layers = { drafter ? 16 : 1 };
        win.drafter = drafter != 0;
        prog.kv_groups.push_back(win);
        Config cfg;
        cfg.max_tok = 512;
        cfg.checkpoint_interval = 256;
        cfg.prefix_cache = true;
        ChunkGeometry g;
        CHECK_OK(chunk_geometry_resolve(prog, cfg, &g));
        CHECK_EQ(g.checkpoint_interval, drafter ? 0ll : 256ll);
        CHECK(g.window_ckpt == !drafter);
        /* Bring-up asks the same before the geometry is resolved (window_snapshots), and puts a
         * block drafter's window in the snapshot only where it answers yes: a full-attention
         * trunk takes no snapshot for its drafter's window alone. */
        CHECK(window_snapshots(prog, cfg) == g.window_ckpt);
        cfg.prefix_cache = false;
        CHECK(!window_snapshots(prog, cfg));
    }
}

TEST(chunk_geometry_refuses_a_budget_it_cannot_serve) {
    Fixture f;
    f.build();
    f.cfg.max_tok = 32;                   /* below one quantum */
    log_set_level(Log::Error);
    CHECK_EQ(f.start(), RAD_E_INVAL);
}

/* Gemma-like FULL + WINDOW, with no recurrent state. A prompt-tail snapshot alone
 * cannot serve a request whose last few hundred tokens changed: it is past the
 * divergence. Keep periodic snapshots as well, so lookup can resume below it. */
TEST(window_prefill_writes_interval_snapshots_before_the_tail) {
    for (const char* policy : { "geometric-backoff", "keep-all" }) {
        Fixture f;
        f.build(4096, 64, 512, 4096, /*windowed=*/true);
        f.prog.kv_groups.erase(f.prog.kv_groups.begin() + 1, f.prog.kv_groups.begin() + 3);
        f.prog.ops.resize(1);             /* remove the recurrent scan and its chunk constraint */
        f.prog.buffers.resize(1);         /* its derived conv/state indices do not apply either */
        f.kv.setup(f.prog.kv_groups, f.cfg.max_ctx, 4096, 64);
        f.pc.groups = { 0 };
        f.cfg.checkpoint_policy = policy;
        REQUIRE_EQ(f.start(), RAD_OK);
        CHECK(f.sch.geometry().window_ckpt);
        CHECK(f.sch.geometry().window_periodic);

        int64_t pos = 0;
        std::vector<int64_t> snapshots;
        while (pos < 1100) {
            int64_t ckpt = -1;
            const int64_t n = f.sch.plan_chunk(pos, 1100, 512, &ckpt);
            REQUIRE(n > 0);
            pos += n;
            if (ckpt > 0) {
                /* An interval snapshot ends its chunk; the tail's rides inside the last one. */
                CHECK(ckpt == pos || pos == 1100);
                CHECK(ckpt > pos - n);
                snapshots.push_back(ckpt);
            }
        }
        const std::vector<int64_t> expected = { 256, 512, 768, 1024, 1072 };
        CHECK(snapshots == expected);

        /* An aligned prompt must still snapshot before its last block: that block's
         * generation marker changes when the client replays the assistant reply. The snapshot
         * is taken inside the chunk, which is not split for it. */
        int64_t ckpt = -1;
        CHECK_EQ(f.sch.plan_chunk(768, 1024, 512, &ckpt), 256ll);
        CHECK_EQ(ckpt, 1008ll);
        /* A shared step may end before the boundary; the next chunk must reach it. */
        CHECK_EQ(f.sch.plan_chunk(0, 1100, 160, &ckpt), 160ll);
        CHECK_EQ(ckpt, -1ll);
        CHECK_EQ(f.sch.plan_chunk(160, 1100, 160, &ckpt), 96ll);
        CHECK_EQ(ckpt, 256ll);
    }
}

/* tip-only is a window snapshot opt-out, not just retention after paying for
 * copies which will be discarded. Match the original unsplit prefill schedule. */
TEST(tip_only_window_prefill_writes_only_the_tail_snapshot) {
    Fixture f;
    f.build(4096, 64, 512, 4096, /*windowed=*/true);
    f.prog.kv_groups.erase(f.prog.kv_groups.begin() + 1, f.prog.kv_groups.begin() + 3);
    f.prog.ops.resize(1);
    f.prog.buffers.resize(1);
    f.kv.setup(f.prog.kv_groups, f.cfg.max_ctx, 4096, 64);
    f.pc.groups = { 0 };
    f.cfg.checkpoint_policy = "tip-only";
    REQUIRE_EQ(f.start(), RAD_OK);
    CHECK(f.sch.geometry().window_ckpt);
    CHECK(!f.sch.geometry().window_periodic);

    int64_t ckpt = -1;
    CHECK_EQ(f.sch.plan_chunk(0, 1100, 512, &ckpt), 512ll);
    CHECK_EQ(ckpt, -1ll);
    CHECK_EQ(f.sch.plan_chunk(512, 1100, 512, &ckpt), 512ll);
    CHECK_EQ(ckpt, -1ll);
    CHECK_EQ(f.sch.plan_chunk(1024, 1100, 512, &ckpt), 76ll);
    CHECK_EQ(ckpt, 1072ll);
    CHECK_EQ(f.sch.plan_chunk(1072, 1100, 512, &ckpt), 28ll);
    CHECK_EQ(ckpt, -1ll);

    CHECK_EQ(f.sch.plan_chunk(768, 1024, 512, &ckpt), 256ll);
    CHECK_EQ(ckpt, 1008ll);
    CHECK_EQ(f.sch.plan_chunk(0, 256, 512, &ckpt), 256ll);
    CHECK_EQ(ckpt, -1ll);
    /* Explicit request checkpoints must still be honored. */
    CHECK_EQ(f.sch.plan_chunk(0, 1100, 512, &ckpt, 256), 256ll);
    CHECK_EQ(ckpt, 256ll);

    f.submit(1100, 1);
    for (int i = 0; i < 8 && f.sch.step(); ++i) f.commit_plain();
    CHECK_EQ(f.pc.reserved, 1);
    CHECK_EQ(f.sch.metrics().checkpoints_written, 1ll);
}

/* A hit that ends at a head other prompts share (CacheHit::branch_at) and resumes nothing there:
 * the request takes a snapshot at that point (Request::checkpoint_at), so the requests after it
 * skip the head. TranslateGemma's chunks: the same instructions, then a different text each. Not
 * when a snapshot already resumes within Scheduler::kSharedHeadMin of it, nor for an ordinary hit. */
TEST(a_hit_at_a_shared_head_takes_a_snapshot_there) {
    {   /* a window model, tip-only: the head's snapshot comes in addition to the tail's */
        Fixture f;
        f.build(4096, 64, 512, 4096, /*windowed=*/true);
        f.prog.kv_groups.erase(f.prog.kv_groups.begin() + 1, f.prog.kv_groups.begin() + 3);
        f.prog.ops.resize(1);
        f.prog.buffers.resize(1);
        f.kv.setup(f.prog.kv_groups, f.cfg.max_ctx, 4096, 64);
        f.pc.groups = { 0 };
        f.cfg.checkpoint_policy = "tip-only";
        REQUIRE_EQ(f.start(), RAD_OK);
        f.pc.seed(640);
        f.pc.branch_at = 640;
        const uint64_t a = f.submit(1100, 1);
        CHECK(f.sch.step() != nullptr);
        CHECK_EQ(f.sch.find(a)->n_computed, (int64_t)0);
        CHECK_EQ(f.sch.find(a)->checkpoint_at, (int64_t)640);
        f.commit_plain();
        for (int i = 0; i < 8 && f.sch.step(); ++i) f.commit_plain();
        CHECK_EQ(f.sch.metrics().checkpoints_written, 2ll);
        const std::vector<int64_t> want = { 640, 1072 };
        CHECK(f.pc.committed == want);
    }
    for (int c = 0; c < 3; ++c) {   /* a hybrid model, interval 256, quantum 64 */
        Fixture f;
        f.build();
        CHECK_OK(f.start());
        f.pc.seed(640);
        if (c == 1) { f.pc.lin = 512; f.pc.src = 3; }   /* resumes 128 short: not worth a split */
        f.pc.branch_at = c == 2 ? 0 : 640;              /* an ordinary hit: no branch */
        const uint64_t a = f.submit(1100, 1);
        CHECK(f.sch.step() != nullptr);
        CHECK_EQ(f.sch.find(a)->n_computed, (int64_t)(c == 1 ? 512 : 0));
        CHECK_EQ(f.sch.find(a)->checkpoint_at, (int64_t)(c == 0 ? 640 : 0));
    }
}

TEST(tip_only_does_not_disable_recurrent_interval_checkpoints) {
    Fixture f;
    f.build();
    f.cfg.checkpoint_policy = "tip-only";
    REQUIRE_EQ(f.start(), RAD_OK);
    CHECK(!f.sch.geometry().window_ckpt);
    int64_t ckpt = -1;
    CHECK_EQ(f.sch.plan_chunk(0, 1100, 512, &ckpt), 256ll);
    CHECK_EQ(ckpt, 256ll);
}

TEST(prefill_chunks_split_at_the_checkpoint_interval) {
    Fixture f;
    f.build();
    CHECK_OK(f.start());

    int64_t ck = -1;
    /* The budget would allow 512 tokens; the split takes 256 so the chunk ends on the interval. */
    CHECK_EQ(f.sch.plan_chunk(0, 1000, 512, &ck), 256);
    CHECK_EQ(ck, 256);

    CHECK_EQ(f.sch.plan_chunk(256, 1000, 512, &ck), 256);
    CHECK_EQ(ck, 512);

    /* The final chunk ends at the prompt's last quantum boundary and writes a checkpoint there, so
     * the next turn of a conversation resumes from it instead of from 768. The remainder, under a
     * quantum, is the next chunk and writes none: the accepted cost of owning the boundaries. */
    CHECK_EQ(f.sch.plan_chunk(768, 1000, 512, &ck), 192);
    CHECK_EQ(ck, 960);
    CHECK_EQ(f.sch.plan_chunk(960, 1000, 512, &ck), 40);
    CHECK_EQ(ck, -1);
    /* A prompt that ends less than a quantum past where the chunk starts has no boundary to
     * split at, and one inside the first interval is cheap enough to prefill again. */
    CHECK_EQ(f.sch.plan_chunk(768, 830, 512, &ck), 62);
    CHECK_EQ(ck, -1);
    CHECK_EQ(f.sch.plan_chunk(0, 200, 512, &ck), 200);
    CHECK_EQ(ck, -1);
    /* And a prompt ending on a quantum boundary takes its checkpoint at the end, unsplit. */
    CHECK_EQ(f.sch.plan_chunk(768, 960, 512, &ck), 192);
    CHECK_EQ(ck, 960);

    /* A budget short of the interval still ends on a quantum, never in the middle of a tile. */
    CHECK_EQ(f.sch.plan_chunk(0, 1000, 100, &ck), 64);
    CHECK_EQ(ck, -1);

    /* A budget that cannot hold one quantum schedules nothing rather than a misaligned chunk. */
    CHECK_EQ(f.sch.plan_chunk(0, 1000, 50, &ck), 0);
}

/* A request's own checkpoint (Request::checkpoint_at): the end of a head other requests share, on
 * the quantum below it. It splits a chunk as the interval does and gives way to nothing. */
TEST(prefill_chunks_split_where_the_request_asks_for_a_checkpoint) {
    Fixture f;
    f.build();
    CHECK_OK(f.start());

    int64_t ck = -1;
    /* Inside the first interval, where nothing else would write one: split at 128, the quantum
     * under 150, then the rest with none. */
    CHECK_EQ(f.sch.plan_chunk(0, 200, 512, &ck, 150), 128);
    CHECK_EQ(ck, 128);
    CHECK_EQ(f.sch.plan_chunk(128, 200, 512, &ck, 150), 72);
    CHECK_EQ(ck, -1);
    /* Past the interval checkpoint that comes first, and before the next one. */
    CHECK_EQ(f.sch.plan_chunk(0, 1000, 512, &ck, 600), 256);
    CHECK_EQ(ck, 256);
    CHECK_EQ(f.sch.plan_chunk(512, 1000, 512, &ck, 600), 64);
    CHECK_EQ(ck, 576);
    /* On a boundary the chunk would end on anyway, it is that boundary's checkpoint. */
    CHECK_EQ(f.sch.plan_chunk(0, 1000, 512, &ck, 256), 256);
    CHECK_EQ(ck, 256);
    /* A head shorter than a quantum has no boundary to keep. */
    CHECK_EQ(f.sch.plan_chunk(0, 200, 512, &ck, 40), 200);
    CHECK_EQ(ck, -1);
    /* And a budget short of it still ends on a quantum, the checkpoint left for a later chunk. */
    CHECK_EQ(f.sch.plan_chunk(0, 1000, 100, &ck, 150), 64);
    CHECK_EQ(ck, -1);
    CHECK_EQ(f.sch.plan_chunk(64, 1000, 512, &ck, 150), 64);
    CHECK_EQ(ck, 128);
}

TEST(prefill_chunks_span_intervals_on_the_same_pieces) {
    Fixture f;
    f.build();                            /* interval 256, budget 512 */
    f.cfg.prefill_span = 2;
    CHECK_OK(f.start());
    CHECK_EQ(f.sch.geometry().span, 2);

    int64_t ck = -1;
    /* The first interval is never spanned. */
    CHECK_EQ(f.sch.plan_chunk(0, 2000, 512, &ck), 256);
    CHECK_EQ(ck, 256);
    /* From a boundary past it, two intervals and a checkpoint at the end; the one between them
     * is not written. */
    CHECK_EQ(f.sch.plan_chunk(256, 2000, 512, &ck), 512);
    CHECK_EQ(ck, 768);
    CHECK_EQ(f.sch.plan_chunk(1280, 2000, 512, &ck), 512);
    CHECK_EQ(ck, 1792);
    /* The tail checkpoint where a span of 1 puts it. */
    CHECK_EQ(f.sch.plan_chunk(1792, 2000, 512, &ck), 192);
    CHECK_EQ(ck, 1984);
    /* A last chunk that reaches the prompt's end runs through to its tail checkpoint: the pieces
     * are [512, 768) and [768, 960), as a span of 1 cuts them. */
    CHECK_EQ(f.sch.plan_chunk(512, 1000, 512, &ck), 448);
    CHECK_EQ(ck, 960);
    /* And without one, it stops on the last boundary it crosses, where a span of 1 writes the
     * prompt's deepest checkpoint; the rest is the next chunk. */
    CHECK_EQ(f.sch.plan_chunk(512, 830, 512, &ck), 256);
    CHECK_EQ(ck, 768);
    CHECK_EQ(f.sch.plan_chunk(768, 830, 512, &ck), 62);
    CHECK_EQ(ck, -1);
    /* A budget short of the span steps back to the last boundary it crosses. */
    CHECK_EQ(f.sch.plan_chunk(256, 2000, 500, &ck), 256);
    CHECK_EQ(ck, 512);
    /* Off the interval (a resume from a tail checkpoint) the chunk ends at the next boundary. */
    CHECK_EQ(f.sch.plan_chunk(960, 3000, 512, &ck), 64);
    CHECK_EQ(ck, 1024);
}

/* A span moves no checkpoint and no piece, from a prompt's start or from any checkpoint a turn
 * resumes from: every chunk end and checkpoint it makes is one a span of 1 makes, and the deepest
 * checkpoint (where the next turn resumes) is the same. */
TEST(a_span_writes_a_subset_of_the_checkpoints_and_the_same_deepest_one) {
    struct Walk { std::vector<int64_t> ends, cks; };
    auto walk = [](Fixture& f, int64_t from, int64_t target) {
        Walk w;
        for (int64_t n = from; n < target; ) {
            int64_t ck = -1;
            const int64_t c = f.sch.plan_chunk(n, target, f.cfg.max_tok, &ck);
            if (c <= 0) break;
            n += c;
            w.ends.push_back(n);
            if (ck >= 0) w.cks.push_back(ck);
        }
        return w;
    };
    Fixture one;
    one.build();                          /* interval 256, budget 512, quantum 64 */
    CHECK_OK(one.start());
    Fixture two;
    two.build();
    two.cfg.prefill_span = 2;
    CHECK_OK(two.start());
    int bad_end = 0, bad_ck = 0, bad_deep = 0, spanned = 0;
    for (int64_t target = 1; target <= 2600; target += 7) {
        const Walk ref = walk(one, 0, target);
        /* From the start, and from every checkpoint a span of 1 leaves to resume from. */
        std::vector<int64_t> from = { 0 };
        for (int64_t c : ref.cks) if (c < target) from.push_back(c);
        for (int64_t s0 : from) {
            const Walk a = walk(one, s0, target);
            const Walk b = walk(two, s0, target);
            for (int64_t e : b.ends)
                bad_end += std::find(a.ends.begin(), a.ends.end(), e) == a.ends.end();
            for (int64_t c : b.cks)
                bad_ck += std::find(a.cks.begin(), a.cks.end(), c) == a.cks.end();
            const int64_t da = a.cks.empty() ? -1 : a.cks.back();
            const int64_t db = b.cks.empty() ? -1 : b.cks.back();
            bad_deep += da != db;
            spanned += b.ends.size() < a.ends.size();
        }
    }
    CHECK_EQ(bad_end, 0);
    CHECK_EQ(bad_ck, 0);
    CHECK_EQ(bad_deep, 0);
    CHECK(spanned > 0);

    /* One prompt by hand: the first interval alone, then two a chunk, and the last chunk to the
     * tail checkpoint a span of 1 writes (1664) with the rest, under a quantum, after it. */
    int64_t ck = -1;
    CHECK_EQ(two.sch.plan_chunk(0, 1700, 512, &ck), 256);    CHECK_EQ(ck, 256);
    CHECK_EQ(two.sch.plan_chunk(256, 1700, 512, &ck), 512);  CHECK_EQ(ck, 768);
    CHECK_EQ(two.sch.plan_chunk(768, 1700, 512, &ck), 512);  CHECK_EQ(ck, 1280);
    CHECK_EQ(two.sch.plan_chunk(1280, 1700, 512, &ck), 384); CHECK_EQ(ck, 1664);
    CHECK_EQ(two.sch.plan_chunk(1664, 1700, 512, &ck), 36);  CHECK_EQ(ck, -1);
}

/* A span is for a prefill alone in its step. Alone it takes two intervals; while another request
 * is in the engine (admitted, prefilling or decoding) no step is longer than the shared budget, one
 * interval here; alone again it spans again from the next boundary. */
TEST(a_span_is_taken_only_by_a_prefill_alone_in_its_step) {
    Fixture f;
    f.build();                            /* interval 256, budget 512 */
    f.cfg.prefill_span = 2;
    CHECK_OK(f.start());
    CHECK_EQ(f.sch.geometry().shared_tok, 256);
    const uint64_t a = f.submit(3000, 4);
    CHECK(f.sch.step() != nullptr);
    CHECK_EQ(f.sch.plan().e[0].n_tokens, 256);           /* the first interval */
    f.commit_plain();
    CHECK(f.sch.step() != nullptr);
    CHECK_EQ(f.sch.plan().e[0].n_tokens, 512);           /* alone: a span */
    f.commit_plain();
    const uint64_t b = f.submit(100, 3);
    int with_b = 0, wide_with_b = 0, spans_after = 0;
    for (int k = 0; k < 40; ++k) {
        if (!f.sch.step()) break;
        const StepPlan& p = f.sch.plan();
        bool has_b = false;
        int64_t a_tok = 0;
        for (const StepEntry& e : p.e) {
            if (e.seq == b) has_b = true;
            if (e.seq == a) a_tok = e.n_tokens;
        }
        if (has_b) {
            ++with_b;
            if (p.n_tok > 256 || a_tok > 256) ++wide_with_b;
        } else if (with_b > 0 && a_tok > 256) {
            ++spans_after;                /* b has finished: a is alone again */
        }
        f.commit_plain();
    }
    CHECK(with_b >= 3);
    CHECK_EQ(wide_with_b, 0);
    CHECK(spans_after >= 1);
}

/* With a shortest spanning prefill set (set_span_min), a shorter prompt alone in the engine takes
 * one interval a step, and a longer one spans through to its last intervals. */
TEST(a_span_min_keeps_a_short_prompt_at_one_interval) {
    Fixture f;
    f.build();                            /* interval 256, budget 512 */
    f.cfg.prefill_span = 2;
    CHECK_OK(f.start());
    f.sch.set_span_min(2048);
    const uint64_t a = f.submit(1500, 2);
    int wide = 0, steps = 0;
    for (int k = 0; k < 40; ++k) {
        if (!f.sch.step()) break;
        for (const StepEntry& e : f.sch.plan().e)
            if (e.seq == a && e.is_prefill) { ++steps; wide += e.n_tokens > 256; }
        f.commit_plain();
    }
    CHECK(steps >= 5);
    CHECK_EQ(wide, 0);
    const uint64_t b = f.submit(3000, 2);
    int spans = 0, last_pf = 0;
    for (int k = 0; k < 40; ++k) {
        if (!f.sch.step()) break;
        for (const StepEntry& e : f.sch.plan().e)
            if (e.seq == b && e.is_prefill) { spans += e.n_tokens > 256; last_pf = e.n_tokens; }
        f.commit_plain();
    }
    CHECK(spans >= 4);
    CHECK(last_pf > 0);
}

/* A shared step under a span is planned as a deployment without one plans it: with two requests
 * from the start, every step they share is the same, entry for entry, at budget 512 with a span of
 * two as at budget 256 with none, --busy-prefill-chunk's shares included. */
TEST(a_shared_step_under_a_span_is_planned_as_without_one) {
    std::vector<std::vector<std::pair<uint64_t, int32_t>>> plans[2];
    for (int m = 0; m < 2; ++m) {
        Fixture f;
        f.build(/*blocks=*/4096, /*states=*/64, /*max_tok=*/m == 0 ? 512 : 256);
        if (m == 0) f.cfg.prefill_span = 2;
        CHECK_OK(f.start());
        const uint64_t a = f.submit(3000, 4);
        const uint64_t b = f.submit(300, 6);
        (void)a;
        for (int k = 0; k < 40; ++k) {
            if (!f.sch.step()) break;
            std::vector<std::pair<uint64_t, int32_t>> row;
            bool has_b = false;
            for (const StepEntry& e : f.sch.plan().e) {
                row.push_back({ e.seq, e.n_tokens });
                has_b = has_b || e.seq == b;
            }
            if (!has_b) break;            /* b has finished: from here a is alone */
            plans[m].push_back(row);
            f.commit_plain();
        }
    }
    CHECK(plans[0].size() >= 4);
    CHECK(plans[0] == plans[1]);
}

/* Window snapshots do not support spans, and a model without checkpoints has no interval.
 * The shared budget still follows the flag, as the engine states it to the plugin
 * (RadBuildCtx::max_mixed_tok), and steps that share it admit as before. */
TEST(a_span_needs_an_interval_grid) {
    Program prog;
    prog.meta.n_layers = 16;
    prog.kv_groups.emplace_back();
    KVGroupInfo attn;
    attn.name = "attn";
    attn.decl.kind = RAD_KV_FULL;
    attn.block_size = 16;
    attn.layers = { 0 };
    prog.kv_groups.push_back(attn);
    KVGroupInfo win;
    win.name = "swa";
    win.decl.kind = RAD_KV_WINDOW;
    win.decl.window = 64;
    win.block_size = 16;
    win.layers = { 1 };
    prog.kv_groups.push_back(win);
    Config cfg;
    cfg.max_tok = 512;
    cfg.checkpoint_interval = 256;
    cfg.prefix_cache = true;
    cfg.prefill_span = 2;
    ChunkGeometry g;
    CHECK_OK(chunk_geometry_resolve(prog, cfg, &g));
    CHECK(g.window_ckpt);
    CHECK_EQ(g.span, 1ll);
    CHECK_EQ(g.shared_tok, 256ll);

    Fixture f;
    f.build();
    f.cfg.checkpoint_interval = 0;
    f.cfg.prefill_span = 2;
    CHECK_OK(f.start());
    CHECK_EQ(f.sch.geometry().span, 1ll);
    f.submit(100, 3);
    f.submit(100, 3);
    CHECK(f.sch.step() != nullptr);
    CHECK_EQ((int64_t)f.sch.plan().e.size(), 2ll);
}

/* A Gemma-like model (a sliding window over a full-attention trunk, no linear state) resumes a
 * prefix hit only from a window snapshot at an earlier prompt's tail. One is taken wherever that
 * position, a block short of the prompt's end, is kWindowSnapshotMin or more, at the default
 * 2048-token interval too, so a short conversation's next turn resumes: the shortest prompt takes
 * its snapshot at the floor and one token less takes none, and a prompt past an interval takes the
 * one it always did. An interval under the floor is the floor. A 1000-token prompt runs whole, its
 * snapshot taken inside the chunk: the window's rows are still held when it ends, so unlike linear
 * state nothing makes the prompt split there. */
TEST(a_window_snapshot_is_taken_at_the_tail_of_a_short_prompt_too) {
    Fixture f;
    f.build(4096, 64, /*max_tok=*/2048, 4096, /*windowed=*/true, /*linear=*/false);
    f.cfg.checkpoint_interval = 2048;
    CHECK_OK(f.start());
    CHECK(f.sch.geometry().window_ckpt);
    const int64_t Q = f.sch.geometry().quantum, back = std::max<int64_t>(Q, 16);
    const int64_t floor = Scheduler::kWindowSnapshotMin, shortest = floor + back;
    CHECK_EQ(floor % Q, (int64_t)0);
    CHECK_EQ(f.sch.tail_checkpoint(shortest), floor);
    CHECK_EQ(f.sch.tail_checkpoint(shortest - 1), (int64_t)-1);
    CHECK_EQ(f.sch.tail_checkpoint(400), (int64_t)-1);
    CHECK_EQ(f.sch.tail_checkpoint(3000), (3000 - back) / Q * Q);
    const int64_t t = (1000 - back) / Q * Q;
    CHECK_EQ(f.sch.tail_checkpoint(1000), t);
    f.submit(1000, 8);
    const RadBatch* b = f.sch.step();
    CHECK(b != nullptr);
    CHECK_EQ(b->n_tok, 1000);
    CHECK_EQ(b->n_checkpoints, 1);
    CHECK_EQ(b->checkpoint_tok[0], t - 1);

    Fixture g;
    g.build(4096, 64, /*max_tok=*/2048, 4096, /*windowed=*/true, /*linear=*/false);
    g.cfg.checkpoint_interval = 256;
    CHECK_OK(g.start());
    const int64_t I = g.sch.geometry().checkpoint_interval;
    CHECK_EQ(I, (int64_t)256);
    CHECK_EQ(g.sch.tail_checkpoint(I + back), I);
    CHECK_EQ(g.sch.tail_checkpoint(I + back - 1), (int64_t)-1);
}

/* A prompt longer than the step budget takes its window snapshot inside its last chunk: the chunks
 * before it are the budget's, and the last runs to the prompt's end with the snapshot at its tail
 * row. */
TEST(a_long_prompt_takes_its_window_snapshot_inside_its_last_chunk) {
    Fixture f;
    f.build(4096, 64, /*max_tok=*/512, 4096, /*windowed=*/true, /*linear=*/false);
    f.cfg.checkpoint_interval = 2048;
    CHECK_OK(f.start());
    const int64_t Q = f.sch.geometry().quantum, back = std::max<int64_t>(Q, 16);
    const int64_t t = (1000 - back) / Q * Q;
    f.submit(1000, 8);
    const RadBatch* b = f.sch.step();
    CHECK(b != nullptr);
    CHECK_EQ(b->n_tok, 512);
    CHECK_EQ(b->n_checkpoints, 0);
    f.commit_plain();
    b = f.sch.step();
    CHECK(b != nullptr);
    CHECK_EQ(b->n_tok, 1000 - 512);
    CHECK_EQ(b->n_checkpoints, 1);
    CHECK_EQ(b->checkpoint_tok[0], t - 512 - 1);
}

/* Under load a prompt's chunks are held back for the speculating decode rows behind it. Every prompt
 * takes its window snapshot once, at its tail row, in whichever chunk carries that row: the final
 * one, or a held-back one cut short of the prompt's end on a quantum. */
TEST(a_window_snapshot_under_load_lands_at_the_tail_whatever_chunk_carries_it) {
    for (int64_t n = 600; n <= 1000; n += 24) {
        Fixture f;
        f.build(4096, 64, /*max_tok=*/256, 8192, /*windowed=*/true, /*linear=*/false);
        f.cfg.checkpoint_interval = 2048;
        f.cfg.n_spec = 7;
        f.cfg.busy_prefill_chunk = -1;
        CHECK_OK(f.start());
        const int64_t Q = f.sch.geometry().quantum, back = std::max<int64_t>(Q, 16);
        const int64_t t = (n - back) / Q * Q;
        for (int d = 0; d < 4; ++d) f.submit(40, 4000);
        for (int k = 0; k < 2; ++k) { CHECK(f.sch.step() != nullptr); f.commit_plain(11); }
        const uint64_t p = f.submit(n, 8);
        int snaps = 0;
        for (int k = 0; k < 64 && f.sch.find(p) && f.sch.find(p)->n_computed < n; ++k) {
            CHECK(f.sch.step() != nullptr);
            for (const StepEntry& e : f.sch.plan().e) {
                if (e.seq != p || e.ckpt_slot < 0) continue;
                ++snaps;
                if (!(e.ctx_len < t && e.ctx_len + e.n_tokens >= t && e.ctx_len + e.ckpt_tok + 1 == t))
                    fprintf(stderr, "    n %lld: chunk [%d, %d), snapshot at %d, tail %lld\n",
                            (long long)n, (int)e.ctx_len, (int)(e.ctx_len + e.n_tokens),
                            (int)(e.ctx_len + e.ckpt_tok + 1), (long long)t);
                CHECK((int64_t)e.ctx_len < t && (int64_t)e.ctx_len + e.n_tokens >= t);
                CHECK_EQ((int64_t)e.ctx_len + e.ckpt_tok + 1, t);
            }
            f.commit_plain(11);
        }
        if (snaps != 1) fprintf(stderr, "    n %lld: %d snapshots\n", (long long)n, snaps);
        CHECK_EQ(snaps, 1);
    }
}

/* ================================================================== exact resume */
/* --prefix-resume exact (the default): a hit resumes only where an idle server's cold prefill of
 * the same prompt starts a chunk, and a prompt's tail snapshot is where its last chunk starts. A
 * kernel may round a row differently at another chunk length (spec §17: the split-K count is
 * chosen from M), so a hit is bit-identical to a cold run only when it recomputes the cold run's
 * own chunks. */

/* The chunk ends and checkpoints an idle server plans for an `L`-token prompt from `from`. */
struct Cut { std::vector<int64_t> ends, ckpts; };
static Cut cut_from(const Scheduler& s, int64_t from, int64_t L, int64_t budget) {
    Cut c;
    for (int64_t pos = from; pos < L;) {
        int64_t ck = -1;
        const int64_t n = s.plan_chunk(pos, L, budget, &ck);
        if (n <= 0) break;
        pos += n;
        c.ends.push_back(pos);
        if (ck > 0) c.ckpts.push_back(ck);
    }
    return c;
}
static std::vector<int64_t> ends_after(const Cut& c, int64_t from) {
    std::vector<int64_t> v;
    for (int64_t e : c.ends) if (e > from) v.push_back(e);
    return v;
}

/* Which geometry: 0 the GDN hybrid at interval 256 / budget 512 (chunks split at the interval);
 * 1 interval 1024 past a 512 budget; 2 a span of 2; 3 a sliding-window model with periodic
 * snapshots; 4 the same, tip-only (no interval split); 5 full attention alone (no snapshots). */
static void exact_fixture(Fixture& f, int kind) {
    const bool window = kind == 3 || kind == 4, attn_only = kind == 5;
    f.build(4096, 64, 512, 8192, window, !attn_only);
    if (window) {
        /* As the window tests above: drop the GDN hybrid's linear and conv groups and its scan. */
        f.prog.kv_groups.erase(f.prog.kv_groups.begin() + 1, f.prog.kv_groups.begin() + 3);
        f.prog.ops.resize(1);
        f.prog.buffers.resize(1);
        f.kv.setup(f.prog.kv_groups, f.cfg.max_ctx, 4096, 64);
        f.pc.groups = { 0 };
        if (kind == 4) f.cfg.checkpoint_policy = "tip-only";
    }
    if (kind == 1) f.cfg.checkpoint_interval = 1024;
    if (kind == 2) f.cfg.prefill_span = 2;
    f.cfg.prefix_exact = true;
}

TEST(exact_resume_grid_is_the_chunk_an_idle_prefill_cuts) {
    struct Want { int kind; int64_t interval, grid, origin; };
    for (const Want w : { Want{ 0, 256, 256, 0 }, Want{ 1, 1024, 512, 0 }, Want{ 2, 256, 512, 256 },
                          Want{ 3, 256, 256, 0 }, Want{ 4, 256, 512, 0 }, Want{ 5, 0, 512, 0 } }) {
        Fixture f;
        exact_fixture(f, w.kind);
        REQUIRE_EQ(f.start(), RAD_OK);
        const ChunkGeometry& g = f.sch.geometry();
        CHECK(g.exact);
        CHECK_EQ(g.checkpoint_interval, w.interval);
        CHECK_EQ(g.grid, w.grid);
        CHECK_EQ(g.grid_origin, w.origin);
    }
    /* Nearest, or no prefix cache: no grid, every position its own floor. */
    for (int off = 0; off < 2; ++off) {
        Fixture f;
        exact_fixture(f, 0);
        if (off) f.cfg.prefix_cache = false; else f.cfg.prefix_exact = false;
        REQUIRE_EQ(f.start(), RAD_OK);
        CHECK(!f.sch.geometry().exact);
        CHECK_EQ(f.sch.geometry().grid_floor(300), 300);
    }
    Fixture f;
    exact_fixture(f, 2);
    REQUIRE_EQ(f.start(), RAD_OK);
    const ChunkGeometry& g = f.sch.geometry();   /* 0, 256, 768, 1280, ... */
    CHECK_EQ(g.grid_floor(255), 0);
    CHECK_EQ(g.grid_floor(256), 256);
    CHECK_EQ(g.grid_floor(767), 256);
    CHECK_EQ(g.grid_floor(1000), 768);
    CHECK(!g.on_grid(512));
}

/* An interval past the budget that is not a multiple of the budget's chunk would put the chunk
 * after every checkpoint off the cold run's grid: exact rounds it up, with a warning that names
 * both ways out; nearest keeps it. */
TEST(exact_rounds_an_interval_off_the_chunk_up_to_a_multiple_of_it) {
    for (int exact = 0; exact < 2; ++exact) {
        Fixture f;
        f.build();                            /* quantum 64 */
        f.cfg.checkpoint_interval = 768;      /* past the 512 budget, not a multiple of it */
        f.cfg.prefix_exact = exact != 0;
        log_set_level(Log::Error);
        REQUIRE_EQ(f.start(), RAD_OK);
        CHECK_EQ(f.sch.geometry().checkpoint_interval, exact ? 1024 : 768);
        if (exact) CHECK_EQ(f.sch.geometry().grid, 512);
    }
    /* A budget off the quantum chunks at the quantum below it: 500 -> 448, and the interval goes
     * to the next multiple of 448. */
    Fixture f;
    f.build(4096, 64, /*max_tok=*/500);
    f.cfg.checkpoint_interval = 1024;
    f.cfg.prefix_exact = true;
    log_set_level(Log::Error);
    REQUIRE_EQ(f.start(), RAD_OK);
    CHECK_EQ(f.sch.geometry().checkpoint_interval, 1344);
    CHECK_EQ(f.sch.geometry().grid, 448);
    int64_t ck = -1;
    CHECK_EQ(f.sch.plan_chunk(0, 5000, 500, &ck), 448);
    CHECK_EQ(f.sch.plan_chunk(896, 5000, 500, &ck), 448);
    CHECK_EQ(ck, 1344);
}

/* The tail snapshot is where the prompt's last chunk starts, a boundary an idle chunk already
 * ends on: no extra step, and an exact repeat re-prefills that last chunk whole. */
TEST(an_exact_tail_snapshot_is_where_the_last_chunk_starts) {
    Fixture f;
    exact_fixture(f, 1);                      /* interval 1024, chunks of 512 */
    REQUIRE_EQ(f.start(), RAD_OK);
    Cut c = cut_from(f.sch, 0, 1800, 512);
    CHECK((c.ends == std::vector<int64_t>{ 512, 1024, 1536, 1800 }));
    CHECK((c.ckpts == std::vector<int64_t>{ 1024, 1536 }));
    /* Its last chunk starting on the interval: that checkpoint is the tail's. */
    c = cut_from(f.sch, 0, 1100, 512);
    CHECK((c.ends == std::vector<int64_t>{ 512, 1024, 1100 }));
    CHECK((c.ckpts == std::vector<int64_t>{ 1024 }));
    /* One ending on the grid: the last chunk is [1536, 2048), and its end is an interval. */
    c = cut_from(f.sch, 0, 2048, 512);
    CHECK((c.ckpts == std::vector<int64_t>{ 1024, 1536, 2048 }));
    /* Inside the first interval nothing (as under nearest: cheap to prefill again). */
    c = cut_from(f.sch, 0, 900, 512);
    CHECK(c.ckpts.empty());
    /* A step sharing its budget may straddle the tail: split there, the snapshot written. */
    int64_t ck = -1;
    CHECK_EQ(f.sch.plan_chunk(1400, 1800, 512, &ck), 136);
    CHECK_EQ(ck, 1536);
    /* A budget short of a quantum boundary past it leaves it for the next chunk. */
    CHECK_EQ(f.sch.plan_chunk(1024, 1800, 100, &ck), 64);
    CHECK_EQ(ck, -1);

    /* Nearest cuts the same prompt's last chunk at its last quantum boundary instead. */
    Fixture n;
    n.build();
    n.cfg.checkpoint_interval = 1024;
    REQUIRE_EQ(n.start(), RAD_OK);
    c = cut_from(n.sch, 0, 1800, 512);
    CHECK((c.ends == std::vector<int64_t>{ 512, 1024, 1536, 1792, 1800 }));
    CHECK((c.ckpts == std::vector<int64_t>{ 1024, 1792 }));
}

/* The property itself, over every geometry and many prompt lengths: every checkpoint is on the
 * grid and is a chunk start of the cold run of the prompt that wrote it and of any longer prompt
 * it prefixes (an agent's next turn), and from it the hit cuts exactly the cold run's chunks. */
TEST(an_exact_hit_from_any_checkpoint_recomputes_the_cold_runs_own_chunks) {
    for (int kind = 0; kind < 6; ++kind) {
        Fixture f;
        exact_fixture(f, kind);
        REQUIRE_EQ(f.start(), RAD_OK);
        const ChunkGeometry& g = f.sch.geometry();
        int checked = 0;
        for (int64_t L = 100; L <= 3000; L += 37) {
            const Cut cold = cut_from(f.sch, 0, L, 512);
            for (int64_t c : cold.ckpts) {
                CHECK(g.on_grid(c));
                if (c >= L) continue;
                CHECK(std::find(cold.ends.begin(), cold.ends.end(), c) != cold.ends.end());
                CHECK(cut_from(f.sch, c, L, 512).ends == ends_after(cold, c));
                for (int64_t L2 : { L + 1, L + 300, L + 1500 }) {
                    const Cut cold2 = cut_from(f.sch, 0, L2, 512);
                    CHECK(std::find(cold2.ends.begin(), cold2.ends.end(), c) != cold2.ends.end());
                    CHECK(cut_from(f.sch, c, L2, 512).ends == ends_after(cold2, c));
                }
                ++checked;
            }
        }
        CHECK(kind == 5 ? checked == 0 : checked > 20);
    }
    /* What nearest gives up: its tail snapshot at a 1000-token prompt's last quantum boundary
     * (960) is no chunk start of the 1500-token turn after it, which a cold run cuts at 768 and
     * 1024, so a hit there recomputes [960, 1024) as a chunk of its own. */
    Fixture n;
    n.build();
    REQUIRE_EQ(n.start(), RAD_OK);
    const Cut c1000 = cut_from(n.sch, 0, 1000, 512);
    CHECK(std::find(c1000.ckpts.begin(), c1000.ckpts.end(), 960) != c1000.ckpts.end());
    const Cut c1500 = cut_from(n.sch, 0, 1500, 512);
    CHECK(std::find(c1500.ends.begin(), c1500.ends.end(), 960) == c1500.ends.end());
    CHECK(std::find(c1500.ends.begin(), c1500.ends.end(), 768) != c1500.ends.end());
    CHECK_EQ(cut_from(n.sch, 960, 1500, 512).ends.front(), 1024);
}

/* At admission: a hit at a snapshot resumes there (plan_chunk put it on the grid); a hit with no
 * snapshot to resume from (full attention alone) steps back to the grid, the blocks above it
 * left to the cache and recomputed in the cold run's chunk. */
TEST(an_exact_hit_steps_back_to_the_grid_and_prefills_the_cold_chunks) {
    for (int exact = 0; exact < 2; ++exact) {
        Fixture f;
        exact_fixture(f, 5);                  /* chunks of 512, no snapshots */
        f.cfg.prefix_exact = exact != 0;
        REQUIRE_EQ(f.start(), RAD_OK);
        f.pc.seed(784);                       /* 49 blocks */
        const uint64_t a = f.submit(1300, 8);
        const RadBatch* b = f.sch.step();
        REQUIRE(b != nullptr);
        CHECK_EQ(f.sch.find(a)->n_computed, exact ? 512 : 784);
        CHECK_EQ(b->ctx_lens[0], exact ? 512 : 784);
        CHECK_EQ(b->n_tok, 512);              /* [512, 1024) as the cold run, or [784, 1296) */
        CHECK_EQ((int)f.kv.block_table(a, 0).size(), exact ? 64 : 81);
        CHECK_EQ(f.sch.metrics().hit_cut_tokens, exact ? 272 : 0);
    }
    /* With snapshots the hit is at one: kept as is, restored from its slot. */
    Fixture f;
    exact_fixture(f, 1);
    REQUIRE_EQ(f.start(), RAD_OK);
    f.pc.seed(1600);
    f.pc.lin = 1536;                          /* a tail snapshot, on the 512 grid */
    f.pc.src = 3;
    const uint64_t a = f.submit(1800, 8);
    const RadBatch* b = f.sch.step();
    REQUIRE(b != nullptr);
    CHECK_EQ(f.sch.find(a)->n_computed, 1536);
    CHECK_EQ(b->n_tok, 264);                  /* the cold run's last chunk, whole */
    CHECK_EQ(f.sch.plan().e[0].ckpt_restore, 3);
}

/* A cold prompt at the scheduler: the last chunk is not split at the end, and an exact repeat's
 * hit at the tail snapshot is that chunk. */
TEST(an_exact_cold_prefill_keeps_its_last_chunk_whole) {
    Fixture f;
    exact_fixture(f, 0);                      /* interval 256, chunks of 256 */
    REQUIRE_EQ(f.start(), RAD_OK);
    f.submit(1000, 1);
    std::vector<int64_t> toks, ckpts;
    for (int i = 0; i < 8; ++i) {
        const RadBatch* b = f.sch.step();
        if (!b) break;
        toks.push_back(b->n_tok);
        for (int k = 0; k < b->n_checkpoints; ++k)
            ckpts.push_back(b->ctx_lens[0] + b->checkpoint_tok[k] + 1);
        f.commit_plain();
    }
    CHECK((toks == std::vector<int64_t>{ 256, 256, 256, 232 }));
    CHECK((ckpts == std::vector<int64_t>{ 256, 512, 768 }));
}

TEST(a_chunk_ending_on_a_checkpoint_carries_it_into_the_batch) {
    Fixture f;
    f.build();
    CHECK_OK(f.start());
    f.submit(1000, 8);

    const RadBatch* b = f.sch.step();
    CHECK(b != nullptr);
    CHECK_EQ(b->n_tok, 256);
    CHECK_EQ(b->n_checkpoints, 1);
    /* The snapshot is the state after the chunk's last token, which the split put at the interval
     * boundary. */
    CHECK_EQ(b->checkpoint_tok[0], 255);
    CHECK_EQ(b->checkpoint_slot[0], 0);
    CHECK_EQ(b->phase, RAD_PHASE_PREFILL);
}

/* ================================================================== admission */
TEST(admission_refuses_when_the_kv_pool_is_short) {
    Fixture f;
    f.build(/*blocks=*/20, /*states=*/64);   /* 20 x 16 = 320 tokens of paged KV */
    CHECK_OK(f.start());

    f.submit(160, 8);      /* 10 blocks */
    f.submit(160, 8);      /* 10 blocks -- exactly fills the pool */
    f.submit(160, 8);      /* must not be admitted */

    const RadBatch* b = f.sch.step();
    CHECK(b != nullptr);
    CHECK_EQ(b->n_seq, 2);
    CHECK_EQ(f.kv.free_blocks(0), 0);

    SchedMetrics m = f.sch.metrics();
    CHECK_EQ(m.running, 2);
    CHECK_EQ(m.queue_depth, 1);
    CHECK_EQ(m.admitted, 2);
}

/* A request the pool refused is not asked again while nothing could change the answer: its
 * restore, its lookup over the prompt and the eviction walk ran once (Scheduler::KVRefusal). It is
 * asked again when the cache gains an entry (the epoch), and admitted the step the room it needs
 * comes back, the same step as a scheduler asking every step admits it. */
namespace {
struct RefusedRun { int64_t lookups_waiting = 0, lookups_after_seed = 0; int admitted_at = -1; };
RefusedRun refused_head(bool epoch_on) {
    RefusedRun out;
    Fixture f;
    f.build(/*blocks=*/24, /*states=*/64);
    f.kv.epoch_on = epoch_on;
    CHECK_OK(f.start());
    (void)f.submit(160, 30);                        /* 10 blocks; ends after 30 tokens */
    CHECK(f.sch.step() != nullptr);
    f.commit_plain();
    const uint64_t b = f.submit(240, 8);            /* 15 blocks, of the 13 beside the first */
    for (int k = 1; k < 64 && out.admitted_at < 0; ++k) {
        const int64_t before = f.pc.lookups;
        if (k == 12) f.pc.seed(16);                 /* the cache takes an entry */
        const bool stepped = f.sch.step() != nullptr;
        CHECK(stepped);
        if (!stepped) break;
        const int64_t asked = f.pc.lookups - before;
        if (k >= 2 && k < 12) out.lookups_waiting += asked;
        if (k == 12) out.lookups_after_seed = asked;
        if (f.sch.find(b)->state == ReqState::Running) out.admitted_at = k;
        f.commit_plain();
    }
    return out;
}
}  /* namespace */

TEST(a_refused_head_is_asked_again_only_once_its_answer_could_change) {
    const RefusedRun kept = refused_head(true), asked = refused_head(false);
    CHECK_EQ(kept.lookups_waiting, 0);              /* ten steps of the first decoding beside it */
    CHECK_EQ(asked.lookups_waiting, 10);
    CHECK_EQ(kept.lookups_after_seed, 1);           /* a cache insert could lengthen its hit */
    CHECK(kept.admitted_at > 12);                   /* the first request's end gives the room */
    CHECK_EQ(kept.admitted_at, asked.admitted_at);
}

/* The record is a cache, so it expires: a refused request is asked again after kRefusalRetryUs
 * even when nothing moved, which keeps what an attempt refreshes (its chain's place in the LRU, the
 * idle clock retention and the TTL read) no staler than that. The bound is set short here, so the
 * case does not sleep a quarter second; the others never let it pass (Fixture::start). */
TEST(a_kept_refusal_is_asked_again_after_its_retry_bound) {
    Fixture f;
    f.build(/*blocks=*/24, /*states=*/64);
    CHECK_OK(f.start());
    (void)f.submit(160, 30);
    CHECK(f.sch.step() != nullptr);
    f.commit_plain();
    (void)f.submit(240, 8);
    REQUIRE(f.sch.step() != nullptr);               /* refused, asked once */
    f.commit_plain();
    const int64_t before = f.pc.lookups;
    REQUIRE(f.sch.step() != nullptr);
    f.commit_plain();
    CHECK_EQ(f.pc.lookups, before);                 /* standing */
    f.sch.set_refusal_retry_us(20000);
    usleep(30000);
    REQUIRE(f.sch.step() != nullptr);
    CHECK_EQ(f.pc.lookups, before + 1);             /* the bound passed */
    CHECK(Scheduler::kRefusalRetryUs <= 250000);    /* the real one: a quarter of the shortest TTL */
}

/* Room can come back with nothing the scheduler does: an elastic pool's live mark rising, the
 * expert slab returning blocks it was lent. The record counts room before it answers
 * (refusal_room), so the refused request is asked at the next step and admitted then, as a
 * scheduler asking every step admits it. Here twelve blocks out on loan come back while the
 * request waits. */
namespace {
int admitted_after_a_loan(bool epoch_on) {
    Fixture f;
    f.build(/*blocks=*/32, /*states=*/64);
    f.kv.epoch_on = epoch_on;
    CHECK_OK(f.start());
    std::vector<int32_t> lent;
    for (int i = 0; i < 12; ++i) lent.push_back(f.kv.grab(0));
    (void)f.submit(160, 30);                        /* 11 blocks once it decodes */
    CHECK(f.sch.step() != nullptr);
    f.commit_plain();
    const uint64_t b = f.submit(240, 8);            /* 15 blocks, of the 9 left */
    for (int k = 1; k < 32; ++k) {
        if (k == 6)
            for (int32_t blk : lent) f.kv.release(0, blk);
        const bool stepped = f.sch.step() != nullptr;
        CHECK(stepped);
        if (!stepped) return -1;
        if (f.sch.find(b)->state == ReqState::Running) return k;
        f.commit_plain();
    }
    return -1;
}
}  /* namespace */

TEST(a_kept_refusal_is_asked_again_when_room_comes_back_unasked) {
    CHECK_EQ(admitted_after_a_loan(false), 6);
    CHECK_EQ(admitted_after_a_loan(true), 6);
}

/* A prefill commits a snapshot every interval, and a snapshot can give a waiting request a deeper
 * hit only where it lies on that request's own chain (Scheduler::on_refused_chain). So a refused
 * request is not asked again for another conversation's snapshots while that one prefills, and is
 * asked again for each one inside its own prompt that a conversation sharing its tokens commits.
 * Either way it is admitted the step a scheduler asking every step admits it. Here the waiting
 * request is an embedding input (whole or not at all), so it waits beside a prompt prefilled one
 * 64-token interval a step. */
namespace {
struct ChainRun { int64_t lookups = 0; int windows = 0, admitted_at = -1; };
ChainRun refused_beside_a_prefill(bool epoch_on, bool shared) {
    ChainRun out;
    Fixture f;
    f.build(/*blocks=*/90, /*states=*/64, /*max_tok=*/2048);
    f.cfg.checkpoint_interval = 64;
    f.kv.epoch_on = epoch_on;
    CHECK_OK(f.start());
    (void)f.submit(1400, 2);                        /* 88 blocks, 64 tokens a step */
    uint64_t b = 0;
    for (int k = 0; k < 64 && out.admitted_at < 0; ++k) {
        if (k == 8) {
            /* 64 blocks, more than the 54 left beside the first's next chunk. */
            auto r = f.request(1024, 1);
            r->embed = true;
            if (!shared)
                for (int32_t& t : r->prompt) t += 5000;
            b = f.add(std::move(r));
            CHECK(b != 0);
            if (!b) return out;
        }
        const int64_t before = f.pc.lookups;
        const bool stepped = f.sch.step() != nullptr;
        CHECK(stepped);
        if (!stepped) break;
        /* From the first refusal until the first request's prompt is placed: its room only falls
         * and its chunks commit a snapshot each, seven of them (576 to 960) below 1024. */
        if (k > 8 && k < 22) {
            out.lookups += f.pc.lookups - before;
            ++out.windows;
        }
        if (b && f.sch.find(b) && f.sch.find(b)->state != ReqState::Waiting) out.admitted_at = k;
        f.commit_plain();
    }
    return out;
}
}  /* namespace */

TEST(a_kept_refusal_stands_through_another_conversations_snapshots) {
    const ChainRun other = refused_beside_a_prefill(true, false);
    const ChainRun same = refused_beside_a_prefill(true, true);
    CHECK_EQ(other.windows, 13);
    CHECK_EQ(other.lookups, 0);                     /* another chain: never asked again */
    CHECK_EQ(same.lookups, 7);                      /* each snapshot inside its own prompt */
    CHECK(other.admitted_at > 21);
    CHECK_EQ(other.admitted_at, refused_beside_a_prefill(false, false).admitted_at);
    CHECK_EQ(same.admitted_at, refused_beside_a_prefill(false, true).admitted_at);
    const ChainRun asked = refused_beside_a_prefill(false, false);
    CHECK_EQ(asked.lookups, asked.windows);         /* asking every step: once a step */
}

/* With two prefix-cached groups a block only the cache holds need not be one an eviction frees
 * (an entry is evictable only once its blocks in every group are), so no refusal is kept and the
 * refused request is asked every step, as before the record. */
TEST(no_refusal_is_kept_over_two_cached_groups) {
    Fixture f;
    f.build(/*blocks=*/24, /*states=*/64, 512, 4096, /*windowed=*/true);
    CHECK_OK(f.start());
    REQUIRE_EQ(f.pc.groups.size(), 2u);
    (void)f.submit(160, 30);
    CHECK(f.sch.step() != nullptr);
    f.commit_plain();
    (void)f.submit(240, 8);
    REQUIRE(f.sch.step() != nullptr);
    f.commit_plain();
    const int64_t before = f.pc.lookups;
    for (int k = 0; k < 4; ++k) {
        REQUIRE(f.sch.step() != nullptr);
        f.commit_plain();
    }
    CHECK_EQ(f.pc.lookups, before + 4);
}

/* An observer reads the copy the engine thread published, never the live state, so what it sees
 * changes only at a publication, and a publication carries exactly what the live readers say. */
TEST(observers_read_what_the_engine_thread_published) {
    Fixture f;
    f.build(/*blocks=*/20, /*states=*/64);
    CHECK_OK(f.start());
    f.submit(160, 8);
    f.submit(160, 8);
    f.submit(160, 8);
    CHECK(f.sch.step() != nullptr);

    std::vector<Scheduler::ReqStat> seen(8), live(8);
    CHECK_EQ(f.sch.observed_metrics().admitted, 0);            /* nothing published yet */
    CHECK_EQ(f.sch.observed_requests(seen.data(), 8), 0);

    f.sch.publish(/*idle=*/false);
    const SchedMetrics o = f.sch.observed_metrics();
    const SchedMetrics m = f.sch.metrics();
    CHECK_EQ(o.running, m.running);
    CHECK_EQ(o.queue_depth, m.queue_depth);
    CHECK_EQ(o.admitted, 2);
    const int n = f.sch.observed_requests(seen.data(), 8);
    CHECK_EQ(n, f.sch.requests(live.data(), 8));
    CHECK_EQ(n, 3);
    for (int i = 0; i < n; ++i) {
        CHECK_EQ(seen[(size_t)i].id, live[(size_t)i].id);
        CHECK_EQ(seen[(size_t)i].state, live[(size_t)i].state);
        CHECK_EQ(seen[(size_t)i].prompt_tokens, live[(size_t)i].prompt_tokens);
    }

    /* An idle publication inside 20 ms of the last one is skipped; a step's is not when it
     * changed what an observer counts, here the queue. */
    f.submit(160, 8);
    f.sch.publish(/*idle=*/true);
    CHECK_EQ(f.sch.observed_metrics().queue_depth, 1);
    f.sch.publish(/*idle=*/false);
    CHECK_EQ(f.sch.observed_metrics().queue_depth, 2);
    CHECK_EQ(f.sch.observed_requests(seen.data(), 8), 4);
}

/* A step that only moved decode progress (tokens, rates) is published once kPublishUs has passed
 * since the last publication, not at once: building the copy walks every live request under the
 * step lock. One that added, admitted, ended or reaped a request, or committed a prefill chunk, is
 * published at once, so the queue and the request table an observer reads are a step old at
 * most. */
TEST(a_step_that_only_moved_decode_progress_is_published_after_the_interval) {
    Fixture f;
    f.build(/*blocks=*/64, /*states=*/64);
    CHECK_OK(f.start());
    const uint64_t a = f.submit(40, 64);
    REQUIRE(f.sch.step() != nullptr);
    f.commit_plain(5);                                  /* the prefill: the first token */
    std::vector<Scheduler::ReqStat> seen(8);
    const auto t0 = std::chrono::steady_clock::now();
    f.sch.publish(/*idle=*/false);
    REQUIRE_EQ(f.sch.observed_requests(seen.data(), 8), 1);
    CHECK_EQ(seen[0].output_tokens, (int64_t)1);

    REQUIRE(f.sch.step() != nullptr);
    f.commit_plain(6);                                  /* a decode step: progress only */
    f.sch.publish(/*idle=*/false);
    const bool inside = std::chrono::steady_clock::now() - t0 <
                        std::chrono::microseconds(Scheduler::kPublishUs - 2000);
    REQUIRE_EQ(f.sch.observed_requests(seen.data(), 8), 1);
    /* On a host so loaded that the interval passed anyway, the copy is simply current. */
    CHECK_EQ(seen[0].output_tokens, (int64_t)(inside ? 1 : 2));

    usleep((useconds_t)(Scheduler::kPublishUs + 5000));
    f.sch.publish(/*idle=*/false);
    REQUIRE_EQ(f.sch.observed_requests(seen.data(), 8), 1);
    CHECK_EQ(seen[0].output_tokens, (int64_t)2);

    /* A new request changes the queue: published at once. */
    const uint64_t b = f.submit(40, 64);
    f.sch.publish(/*idle=*/false);
    CHECK_EQ(f.sch.observed_metrics().queue_depth, 1);
    /* Its admission and prefill chunk: at once. */
    REQUIRE(f.sch.step() != nullptr);
    f.commit_plain(7);
    f.sch.publish(/*idle=*/false);
    CHECK_EQ(f.sch.observed_metrics().queue_depth, 0);
    CHECK_EQ(f.sch.observed_metrics().running, 2);
    /* An end: at once. */
    REQUIRE(f.sch.step() != nullptr);
    CHECK_OK(f.commit(8, /*eos=*/1));
    f.sch.publish(/*idle=*/false);
    CHECK_EQ(f.sch.observed_metrics().finished, 2);
    CHECK_EQ(f.sch.observed_metrics().running, 0);
    (void)a;
    (void)b;
}

/* ================================================================== a commit's wake-ups */
/* A commit tells each sink quietly and wakes its client once, after the step lock is released: a
 * verify step's five tokens are one wake-up, not five, and its end is that same wake-up. Nothing
 * is left held afterwards, so the sink may be freed at once. */
TEST(a_commit_wakes_each_client_once_for_all_it_pushed) {
    auto sink = std::make_unique<server::Sink>();
    Fixture f;
    f.build();
    f.cfg.n_spec = 4;
    CHECK_OK(f.start());
    const uint64_t id = f.submit_to(sink.get(), 40, /*max_tokens=*/64);
    REQUIRE(f.sch.step() != nullptr);
    uint64_t w = sink->wakes();
    f.commit_plain(5);                                  /* progress and the first token */
    CHECK_EQ(sink->wakes(), w + 1);
    CHECK(!f.sch.wakes_held());

    int32_t draft[4] = { 21, 22, 23, 24 };
    CHECK_OK(f.sch.set_draft(id, draft, 4));
    REQUIRE(f.sch.step() != nullptr);
    w = sink->wakes();
    CHECK_OK(f.commit(9, 0, [](const StepEntry& e) { return e.n_spec; }));   /* all accepted */
    CHECK_EQ(sink->n_produced(), (int64_t)6);
    CHECK_EQ(sink->wakes(), w + 1);

    REQUIRE(f.sch.step() != nullptr);
    w = sink->wakes();
    CHECK_OK(f.commit(10, /*eos=*/1));
    CHECK(sink->done());
    CHECK_EQ(sink->wakes(), w + 1);
    CHECK(!f.sch.wakes_held());
    server::SinkToken got[16];
    CHECK_EQ(sink->read(got, 16), (size_t)7);
    sink.reset();                                       /* returns: no wake-up is owed */
    CHECK_OK(f.sch.reap(id));
}

/* A chunk that only moves the prompt's progress wakes nobody, and neither does the admission:
 * progress ends no client's wait (Sink::wait), so the scheduler makes no syscall for it. The
 * chunk that places the rest of the prompt and samples the first token wakes the client once. */
TEST(a_prefill_chunk_that_samples_nothing_wakes_nobody) {
    auto sink = std::make_unique<server::Sink>();
    Fixture f;
    f.build();
    CHECK_OK(f.start());
    /* Past the step's 512-token budget, so the prompt takes more than one chunk. */
    const uint64_t id = f.submit_to(sink.get(), 600, /*max_tokens=*/8);
    int chunks = 0;
    while (sink->n_produced() == 0 && chunks < 8) {
        /* Before the step: the first one admits the request, which reports progress too. */
        const uint64_t w = sink->wakes();
        REQUIRE(f.sch.step() != nullptr);
        f.commit_plain(5);
        ++chunks;
        CHECK(!f.sch.wakes_held());
        if (sink->n_produced() == 0) {
            CHECK(sink->progress_processed() > 0);
            CHECK(sink->progress_processed() < 600);
            CHECK_EQ(sink->wakes(), w);
        } else {
            CHECK_EQ(sink->progress_processed(), 600);
            CHECK_EQ(sink->wakes(), w + 1);
        }
    }
    CHECK(chunks >= 2);
    CHECK_EQ(sink->n_produced(), (int64_t)1);
    REQUIRE(f.sch.step() != nullptr);
    CHECK_OK(f.commit(6, /*eos=*/1));
    CHECK(sink->done());
    sink.reset();                                       /* returns: no wake-up is owed */
    CHECK_OK(f.sch.reap(id));
}

/* RADIANCE_SINK_WAKE_LATE: a commit with nothing issued behind it keeps its wake-ups for the
 * engine to deliver after the next release; the tokens are in the sink already. One that has a
 * step issued ahead delivers at once, since the card is busy anyway. */
TEST(late_wake_ups_wait_for_deliver_wakes_only_when_nothing_is_issued_ahead) {
    auto sink = std::make_unique<server::Sink>();
    Fixture f;
    f.build();
    CHECK_OK(f.start());
    f.sch.set_late_wakes(true);
    const uint64_t id = f.submit_to(sink.get(), 40, /*max_tokens=*/64);
    REQUIRE(f.sch.step() != nullptr);
    const uint64_t w = sink->wakes();
    f.commit_plain(5);
    CHECK_EQ(sink->n_produced(), (int64_t)1);
    CHECK_EQ(sink->wakes(), w);
    CHECK(f.sch.wakes_held());
    f.sch.deliver_wakes();
    CHECK_EQ(sink->wakes(), w + 1);
    CHECK(!f.sch.wakes_held());
    f.sch.deliver_wakes();                              /* idempotent */
    CHECK_EQ(sink->wakes(), w + 1);

    /* A step issued ahead of this one's commit: delivered at once. That step's own commit has
     * nothing behind it and holds them again. */
    f.sch.find(id)->speculation_fixed = true;
    REQUIRE(f.sch.step() != nullptr);
    REQUIRE(f.sch.step_next() != nullptr);
    const uint64_t w2 = sink->wakes();
    f.commit_plain(6);
    CHECK_EQ(sink->wakes(), w2 + 1);
    CHECK(!f.sch.wakes_held());
    f.sch.promote_next();
    f.commit_plain(7);
    CHECK_EQ(sink->n_produced(), (int64_t)3);
    CHECK_EQ(sink->wakes(), w2 + 1);
    CHECK(f.sch.wakes_held());
    f.sch.deliver_wakes();
    CHECK_EQ(sink->wakes(), w2 + 2);
}

/* RADIANCE_SINK_WAKE_LATE is read when the scheduler starts: "1" holds the wake-ups, and unset,
 * "0" and a value that is not 0 or 1 (refused) do not. */
TEST(the_late_wake_setting_comes_from_the_environment) {
    struct { const char* value; bool late; } cases[] = {
        { nullptr, false }, { "", false }, { "0", false }, { "1", true }, { "yes", false },
    };
    for (const auto& c : cases) {
        if (c.value) setenv("RADIANCE_SINK_WAKE_LATE", c.value, 1);
        else         unsetenv("RADIANCE_SINK_WAKE_LATE");
        auto sink = std::make_unique<server::Sink>();
        Fixture f;
        f.build();
        CHECK_OK(f.start());
        const uint64_t id = f.submit_to(sink.get(), 40, /*max_tokens=*/64);
        REQUIRE(f.sch.step() != nullptr);
        f.commit_plain(5);
        CHECK_EQ(f.sch.wakes_held(), c.late);
        f.sch.deliver_wakes();
        CHECK_EQ(sink->n_produced(), (int64_t)1);
        (void)id;
    }
    unsetenv("RADIANCE_SINK_WAKE_LATE");
}

/* A request that ends in a commit and publishes a long context to the prefix cache first wakes the
 * clients the commit has served so far: the insert hashes the whole context under the lock, and
 * their tokens are already in. A short context does not delay anyone enough to matter, and a
 * late-wake setting keeps the wake-ups for after the next release either way. */
TEST(a_long_insert_at_the_end_of_a_request_is_preceded_by_the_wake_ups_held_so_far) {
    for (const int mode : { 0, 1, 2 }) {        /* long, short, long with late wake-ups */
        auto a = std::make_unique<server::Sink>();
        auto b = std::make_unique<server::Sink>();
        Fixture f;
        /* No linear state, so no checkpoint interval caps a chunk: the long prompt is one chunk. */
        f.build(/*blocks=*/4096, /*states=*/64, /*max_tok=*/20000, /*max_ctx=*/20480,
                /*windowed=*/false, /*linear=*/false);
        CHECK_OK(f.start());
        f.sch.set_late_wakes(mode == 2);
        const uint64_t ia = f.submit_to(a.get(), 40, /*max_tokens=*/64);
        const uint64_t ib = f.submit_to(b.get(), mode == 1 ? 400 : 17000, /*max_tokens=*/2);
        for (int i = 0; i < 8 && (a->n_produced() == 0 || b->n_produced() == 0); ++i) {
            REQUIRE(f.sch.step() != nullptr);
            f.commit_plain(5);
            f.sch.deliver_wakes();              /* what the engine does behind the next release */
        }
        REQUIRE_EQ(a->n_produced(), (int64_t)1);
        REQUIRE_EQ(b->n_produced(), (int64_t)1);

        uint64_t seen = ~0ull;
        int64_t tokens = 0;
        f.pc.on_insert = [&](const Request& r, int64_t n) {
            if (r.id != ib) return;
            seen = a->wakes();
            tokens = n;
        };
        REQUIRE(f.sch.step() != nullptr);
        const uint64_t before = a->wakes();
        f.commit_plain(6);                      /* A's second token; B ends by length */
        CHECK(b->done());
        CHECK(!a->done());
        REQUIRE(seen != ~0ull);
        CHECK(tokens >= (mode == 1 ? 400 : 17000));
        /* Delivered ahead of the insert when it is long and wake-ups are not late; otherwise
         * after the commit, or at the next release. */
        CHECK_EQ(seen, mode == 0 ? before + 1 : before);
        if (mode == 2) {
            CHECK(f.sch.wakes_held());
            CHECK_EQ(a->wakes(), before);
            f.sch.deliver_wakes();
        }
        CHECK(!f.sch.wakes_held());
        CHECK_EQ(a->wakes(), before + 1);        /* once for its token, however it was reached */
        CHECK_EQ(a->n_produced(), (int64_t)2);
        server::SinkToken got[4];
        CHECK_EQ(b->read(got, 4), (size_t)2);
        b.reset();
        CHECK_OK(f.sch.reap(ib));
        (void)ia;
    }
}

/* The sequences of one API request are added under one lock hold, each accepted or refused on its
 * own: a duplicate id is refused without taking its neighbours with it. */
TEST(add_all_queues_a_set_under_one_lock_and_refuses_members_singly) {
    Fixture f;
    f.build(/*blocks=*/20, /*states=*/64);
    CHECK_OK(f.start());

    std::unique_ptr<Request> rs[3];
    for (int i = 0; i < 3; ++i) {
        rs[i] = std::make_unique<Request>();
        rs[i]->id = f.next_id++;
        rs[i]->max_tokens = 8;
        rs[i]->prompt.assign(32, 1000 + i);
    }
    rs[2]->id = rs[0]->id;
    int rc[3] = { -1, -1, -1 };
    f.sch.add_all(rs, 3, rc);
    CHECK_EQ(rc[0], RAD_OK);
    CHECK_EQ(rc[1], RAD_OK);
    CHECK_EQ(rc[2], RAD_E_DUPLICATE);

    const RadBatch* b = f.sch.step();
    CHECK(b != nullptr);
    CHECK_EQ(b->n_seq, 2);
    CHECK_EQ(f.sch.metrics().admitted, 2);
}

/* ================================================================== the arrival signal */
/* add() and add_all() ring it once the request is queued, so a step loop asleep on it starts the
 * request at once; a refused request rings nothing, and a set rings once. */
TEST(adding_a_request_rings_the_arrival_signal_and_a_refused_one_does_not) {
    Fixture f;
    f.build();
    CHECK_OK(f.start());
    uint32_t e = f.sch.arrival_epoch();
    CHECK(!f.sch.wait_arrival(e, 1000000));            /* nothing arrived: the 1 ms runs out */
    CHECK(f.sch.add(f.request(0, 4)) < 0);              /* an empty prompt is refused */
    CHECK_EQ(f.sch.arrival_epoch(), e);
    CHECK(f.submit(40, 4) != 0);
    CHECK(f.sch.arrival_epoch() != e);
    const auto t0 = std::chrono::steady_clock::now();
    CHECK(f.sch.wait_arrival(e, 10000000000LL));
    CHECK(std::chrono::steady_clock::now() - t0 < std::chrono::seconds(1));

    e = f.sch.arrival_epoch();
    std::unique_ptr<Request> rs[3] = { f.request(40, 4), f.request(40, 4), f.request(40, 4) };
    int rc[3] = { 1, 1, 1 };
    f.sch.add_all(rs, 3, rc);
    for (int x : rc) CHECK_OK(x);
    CHECK_EQ(f.sch.arrival_epoch(), e + 1);
}

/* The step loop's idle wait: asleep with a long timeout, it is woken by a request from another
 * thread and finds the request in the next step. */
TEST(an_idle_wait_on_the_arrival_signal_ends_when_a_request_arrives) {
    Fixture f;
    f.build();
    CHECK_OK(f.start());
    CHECK(f.sch.step() == nullptr);
    const uint32_t e = f.sch.arrival_epoch();
    std::atomic<bool> woke{false};
    const auto t0 = std::chrono::steady_clock::now();
    std::thread idle([&] { woke = f.sch.wait_arrival(e, 10000000000LL); });
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    const uint64_t id = f.submit(40, 4);
    idle.join();
    CHECK(woke.load());
    CHECK(std::chrono::steady_clock::now() - t0 < std::chrono::seconds(5));
    const RadBatch* b = f.sch.step();
    REQUIRE(b != nullptr);
    CHECK_EQ(f.sch.plan().e[0].req->id, id);
}

/* A scored prompt (Request::token_scores) names real vocabulary rows, and drafts nothing. */
TEST(a_scored_request_names_real_vocabulary_rows) {
    Fixture f;
    f.build(/*blocks=*/20, /*states=*/64);
    CHECK_OK(f.start());
    const int32_t n_vocab = (int32_t)f.prog.meta.n_vocab;
    REQUIRE(n_vocab > 2);
    std::unique_ptr<Request> rs[4];
    const std::vector<std::vector<int32_t>> ids = { { 1, 2 }, {}, { n_vocab }, { -1 } };
    for (int i = 0; i < 4; ++i) {
        rs[i] = std::make_unique<Request>();
        rs[i]->id = f.next_id++;
        rs[i]->max_tokens = 1;
        rs[i]->prompt.assign(16, 7);
        rs[i]->token_scores = std::make_shared<TokenScores>();
        rs[i]->token_scores->tokens = ids[(size_t)i];
    }
    Request* kept = rs[0].get();
    int rc[4] = { -1, -1, -1, -1 };
    f.sch.add_all(rs, 4, rc);
    CHECK_EQ(rc[0], RAD_OK);
    CHECK_EQ(rc[1], RAD_E_INVAL);
    CHECK_EQ(rc[2], RAD_E_INVAL);
    CHECK_EQ(rc[3], RAD_E_INVAL);
    CHECK(!kept->may_speculate);
}

/* The candidate COUNT is capped as well as their values: a scored step stages the union of
 * these lists as pinned host rows, so their size must not be a client's choice at the seam.
 * 4096 is orders above what a decision request names (its written answers, a few dozen), so
 * exactly the cap admits and one past it is refused by name. */
TEST(a_scored_request_names_at_most_the_candidate_cap) {
    Fixture f;
    f.build(/*blocks=*/20, /*states=*/64);
    CHECK_OK(f.start());
    std::unique_ptr<Request> rs[2];
    for (int i = 0; i < 2; ++i) {
        rs[i] = std::make_unique<Request>();
        rs[i]->id = f.next_id++;
        rs[i]->max_tokens = 1;
        rs[i]->prompt.assign(16, 7);
        rs[i]->token_scores = std::make_shared<TokenScores>();
        rs[i]->token_scores->tokens.assign(4096 + i, 1);
    }
    int rc[2] = { -1, -1 };
    f.sch.add_all(rs, 2, rc);
    CHECK_EQ(rc[0], RAD_OK);         /* exactly the cap */
    CHECK_EQ(rc[1], RAD_E_INVAL);    /* one past it */
}

/* The prompt itself names real vocabulary rows too: raw id arrays arrive verbatim from the
 * request body, and an id past the embedding table must die at admission, never staged into a
 * pass -- the embedding gather would fail the step, a failed step is a device fault, and a
 * device fault stops the engine (spec §17). One bad number must not be a server kill. */
TEST(a_prompt_names_real_vocabulary_rows) {
    Fixture f;
    f.build(/*blocks=*/20, /*states=*/64);
    CHECK_OK(f.start());
    const int32_t n_vocab = (int32_t)f.prog.meta.n_vocab;
    std::unique_ptr<Request> rs[5];
    const std::vector<std::vector<int32_t>> ids = { { 1, 2, n_vocab - 1 }, { n_vocab }, { -1 },
                                                    { 7, INT32_MAX }, { 0, 1, 2, n_vocab + 9 } };
    int rc[5] = { -1, -1, -1, -1, -1 };
    for (int i = 0; i < 5; ++i) {
        rs[i] = std::make_unique<Request>();
        rs[i]->id = f.next_id++;
        rs[i]->max_tokens = 1;
        rs[i]->prompt = ids[(size_t)i];
    }
    f.sch.add_all(rs, 5, rc);
    CHECK_EQ(rc[0], RAD_OK);
    for (int i = 1; i < 5; ++i) CHECK_EQ(rc[i], RAD_E_INVAL);
}

TEST(a_prefix_hit_starts_the_request_at_the_last_usable_checkpoint) {
    Fixture f;
    f.build();
    CHECK_OK(f.start());
    f.pc.seed(304);       /* the attention blocks match 304 tokens deep (19 blocks) */
    f.pc.lin = 256;       /* but the last linear checkpoint is at 256 */
    f.pc.src = 3;
    int64_t free_before = f.kv.free_blocks(0);

    uint64_t a = f.submit(1000, 8);
    const RadBatch* b = f.sch.step();
    CHECK(b != nullptr);
    /* Recompute resumes from the checkpoint rather than replaying only the linear layers over
     * (256, 300], because RadBatch carries one query length for every KV group. The chunk still
     * ends on the next interval, so the next checkpoint is still written. */
    CHECK_EQ(f.sch.find(a)->n_computed, 256);
    CHECK_EQ(b->ctx_lens[0], 256);
    CHECK_EQ(b->n_tok, 256);
    CHECK_EQ(b->n_checkpoints, 1);
    CHECK_EQ(b->checkpoint_tok[0], 255);

    /* The recurrent half of the hit is carried exactly once. The adopted blocks describe the
     * attention layers; the linear ones resume from this slot alone, so an entry that skipped 256
     * tokens without naming a snapshot would continue from whatever the slot last held. */
    CHECK_EQ(f.sch.plan().e[0].ckpt_restore, 3);

    /* The hit is claimed, not merely counted: the sequence adopted the cache's 16 blocks, which
     * cost the pool nothing since the cache already held them, then allocated only the 16 new
     * blocks its 256-token chunk needs. An unadopted hit would attend to blocks it does not own. */
    CHECK_EQ((int)f.kv.block_table(a, 0).size(), 32);
    CHECK_EQ(f.kv.block_table(a, 0)[0], f.pc.seeded[0][0]);
    CHECK_EQ(f.kv.free_blocks(0), free_before - 16);

    SchedMetrics m = f.sch.metrics();
    CHECK_EQ(m.prompt_tokens, 1000);
    CHECK_EQ(m.attn_cached_tokens, 304);     /* what the block cache matched */
    CHECK_EQ(m.linear_cached_tokens, 256);   /* what was actually skipped */
    CHECK_EQ(m.checkpoints_written, 1);
    /* The checkpoint shortfall: the 48 cached tokens above the snapshot are computed again. */
    CHECK_EQ(m.hit_cut_tokens, 48);
    CHECK_EQ(m.hit_cut_no_snapshot, 0);
    CHECK_EQ(m.hit_cut_resumed_below, 0);    /* within an interval: a turn's ordinary tail */

    /* The snapshot this step takes is not offered to anyone until the step has run: the
     * reservation happens when the chunk is planned, the state exists only afterwards. */
    CHECK(f.pc.committed.empty());
    f.commit_plain();
    CHECK_EQ((int)f.pc.committed.size(), 1);
    CHECK_EQ(f.pc.committed[0], 512);        /* ctx_len 256 + ckpt_tok 255 + 1 */
}

/* A hit that resumes more than an interval below the attention blocks is counted with its own
 * reason: the snapshots in between are gone, or a restore brought back only part of the chain,
 * and hit_cut_tokens alone would not say how many admissions it was. */
TEST(a_hit_resuming_far_below_its_blocks_is_counted_as_cut) {
    Fixture f;
    f.build();
    CHECK_OK(f.start());
    f.pc.seed(784);       /* 49 blocks */
    f.pc.lin = 256;       /* 528 tokens below, past the 256-token interval */
    f.pc.src = 3;

    uint64_t a = f.submit(1000, 8);
    CHECK(f.sch.step() != nullptr);
    CHECK_EQ(f.sch.find(a)->n_computed, 256);
    const SchedMetrics m = f.sch.metrics();
    CHECK_EQ(m.hit_cut_resumed_below, 1);
    CHECK_EQ(m.hit_cut_no_snapshot, 0);
    CHECK_EQ(m.hit_cut_tokens, 528);
}

/* A restore that came back cut is counted once, by the admission it served: a request refused
 * and asked again restores again, and only the attempt that admits it counts. A manager with no
 * epoch, so the refused request is asked every step (Scheduler::KVRefusal keeps the refusal while
 * nothing changes, as here). */
TEST(a_cut_restore_is_counted_once_per_admission) {
    Fixture f;
    f.build(/*blocks=*/12, /*states=*/64);
    f.kv.epoch_on = false;
    CHECK_OK(f.start());
    f.pc.restore_result = RestoreResult::Cut;

    uint64_t a = f.submit(160, 8);                  /* ten blocks of twelve */
    CHECK(f.sch.step() != nullptr);
    f.commit_plain();
    CHECK_EQ(f.sch.metrics().prefix_restore_cuts, 1);

    uint64_t b = f.submit(160, 8);                  /* no room beside a: refused, asked again */
    (void)f.sch.step();
    (void)f.sch.step();
    CHECK(f.pc.restores.size() >= 3);
    CHECK_EQ(f.sch.find(b)->n_computed, 0);
    CHECK_EQ(f.sch.metrics().prefix_restore_cuts, 1);
    (void)a;
}

/* A restore in flight (RADIANCE_TIER_ASYNC_RESTORE) holds neither the queue nor the step: the
 * request keeps its place and looks nothing up, the one behind it is admitted, and it is admitted
 * at the attempt that collects its restore, the only one that counts it. */
TEST(a_restore_in_flight_waits_without_holding_the_queue) {
    Fixture f;
    f.build();
    CHECK_OK(f.start());
    f.pc.restore_result = RestoreResult::Cut;

    uint64_t a = f.submit(160, 8);
    uint64_t b = f.submit(160, 8);
    f.pc.in_flight[a] = 2;                          /* two attempts find it on its way */

    CHECK(f.sch.step() != nullptr);
    REQUIRE_EQ(f.sch.plan().e.size(), (size_t)1);
    CHECK_EQ(f.sch.plan().e[0].seq, b);             /* b went ahead */
    CHECK_EQ(f.pc.lookups, 1ll);                    /* b's; a looked nothing up */
    CHECK_EQ(f.sch.find(a)->n_computed, 0);
    CHECK_EQ(f.sch.metrics().prefix_restore_cuts, 1);   /* b's own cut restore */
    f.commit_plain();

    CHECK(f.sch.step() != nullptr);                 /* still on its way: b decodes alone */
    REQUIRE_EQ(f.sch.plan().e.size(), (size_t)1);
    CHECK_EQ(f.sch.plan().e[0].seq, b);
    f.commit_plain();

    CHECK(f.sch.step() != nullptr);                 /* collected: a is admitted */
    REQUIRE_EQ(f.sch.plan().e.size(), (size_t)2);
    CHECK_EQ(f.sch.plan().e[1].seq, a);
    CHECK(f.sch.plan().e[1].is_prefill);
    CHECK_EQ(f.sch.metrics().prefix_restore_cuts, 2);
    CHECK_EQ(f.sch.metrics().running, 2);
}

/* A hit that skipped tokens with no snapshot to resume from would corrupt the linear state, so it
 * is refused outright rather than served with a zeroed state. */
TEST(a_hit_with_no_checkpoint_slot_reuses_nothing) {
    Fixture f;
    f.build();
    CHECK_OK(f.start());
    f.pc.seed(304);
    f.pc.lin = 256;
    f.pc.src = -1;        /* the cache found a prefix but no snapshot covering it */

    uint64_t a = f.submit(1000, 8);
    CHECK(f.sch.step() != nullptr);
    CHECK_EQ(f.sch.find(a)->n_computed, 0);
    CHECK_EQ(f.sch.metrics().linear_cached_tokens, 0);
    /* Counted once, with its reason and the whole hit as the shortfall. */
    CHECK_EQ(f.sch.metrics().hit_cut_no_snapshot, 1);
    CHECK_EQ(f.sch.metrics().hit_cut_tokens, 304);
}

/* A restore from a slot the store gave back is never built. The cache keeps a handed-out snapshot
 * until the restoring step has run, so this is a guard: the step is abandoned, the request gives
 * its hit back and requeues, and the next step prefills it from a fresh lookup. */
TEST(a_restore_from_a_slot_the_store_gave_back_is_prefilled_again) {
    Fixture f;
    f.build();
    CHECK_OK(f.start());
    f.pc.seed(304);
    f.pc.lin = 256;
    f.pc.src = 3;
    f.kv.ck_gone = {3};
    const int64_t free_before = f.kv.free_blocks(0);

    const uint64_t a = f.submit(1000, 8);
    CHECK(f.sch.step() == nullptr);
    CHECK_EQ(f.sch.find(a)->n_computed, 0);
    CHECK_EQ((int)f.sch.find(a)->state, (int)ReqState::Waiting);
    CHECK_EQ(f.kv.free_blocks(0), free_before);      /* the adopted blocks went back */

    /* The next lookup finds no snapshot, and the request runs from zero. */
    f.pc.src = -1;
    f.kv.ck_gone.clear();
    const RadBatch* b = f.sch.step();
    REQUIRE(b != nullptr);
    CHECK_EQ(b->ctx_lens[0], 0);
    CHECK_EQ(f.sch.plan().e[0].ckpt_restore, -1);
}

TEST(a_hit_that_no_checkpoint_covers_replays_from_zero) {
    Fixture f;
    f.build();
    CHECK_OK(f.start());
    f.pc.seed(192);
    f.pc.lin = 0;         /* nothing checkpointed yet */

    uint64_t a = f.submit(1000, 8);
    CHECK(f.sch.step() != nullptr);
    CHECK_EQ(f.sch.find(a)->n_computed, 0);
    CHECK_EQ(f.sch.metrics().linear_cached_tokens, 0);
}

/* A hit is refused on a model with a paged group the prefix cache does not index. Here the
 * windowed group is paged, bound to a trunk layer, and skipped by the cache (prefix.cpp recycles
 * its blocks below the window), which pc.groups = {0} reproduces. The hit is deep and
 * checkpoint-covered, so every other clamp passes it. Adopting it would cover group 0 only, while
 * the windowed trunk layers read positions below ctx_len this sequence never wrote: the previous
 * request's KV, read as this one's prefix. No tail recompute repairs a trunk hole. */
TEST(a_hit_on_a_model_with_a_windowed_group_reuses_nothing) {
    Fixture f;
    f.build(4096, 64, 512, 4096, /*windowed=*/true);
    f.pc.groups = {0};    /* a cache over the FULL group only (windowed groups are not
                           * prefix-cacheable); must precede start(), which reads it once */
    CHECK_OK(f.start());
    f.pc.seed(304);       /* a deep, block-aligned attention hit: 19 blocks */
    f.pc.lin = 256;       /* its linear state checkpoints at 256: the resume point exists */
    f.pc.src = 3;         /* and names a snapshot, so no checkpoint clamp applies */

    uint64_t a = f.submit(300, 8);
    const RadBatch* b = f.sch.step();
    REQUIRE(b != nullptr);

    /* The whole hit is refused, not trimmed: the request runs from zero. */
    CHECK_EQ(f.sch.find(a)->n_computed, 0);
    CHECK_EQ(f.sch.find(a)->n_cached, 0);
    CHECK_EQ(b->ctx_lens[0], 0);
    CHECK_EQ(f.sch.plan().e[0].ckpt_restore, -1);

    /* Nothing is adopted: the 16 blocks covering the 256-token chunk are all freshly grabbed. */
    CHECK_EQ((int)f.kv.block_table(a, 0).size(), 16);
    CHECK(std::find(f.pc.seeded[0].begin(), f.pc.seeded[0].end(),
                    f.kv.block_table(a, 0)[0]) == f.pc.seeded[0].end());

    /* The cache still reported the match, and the metrics say so: this is a real hit the
     * scheduler refused, not a lookup that found nothing. */
    SchedMetrics m = f.sch.metrics();
    CHECK_EQ(m.attn_cached_tokens, 304);
    CHECK_EQ(m.linear_cached_tokens, 0);
}

/* The same model with the trunk's window in the checkpoint slot (KVGroupPlan::win_snap beside
 * linear state, as DeepSeek-V4.1's sliding layers beside its compressor state): the hit resumes at
 * the snapshot, which restores the linear state and the window together, and the cached group's
 * blocks are adopted. */
TEST(a_hit_on_a_hybrid_whose_slot_carries_the_window_resumes_at_the_snapshot) {
    Fixture f;
    f.build(4096, 64, 512, 4096, /*windowed=*/true);
    const int32_t swa = 3;
    f.kv.snap = { swa };
    f.pc.groups = { 0 };
    CHECK_OK(f.start());
    f.pc.seed(304);
    f.pc.lin = 256;
    f.pc.src = 3;

    const uint64_t a = f.submit(300, 8);
    const RadBatch* b = f.sch.step();
    REQUIRE(b != nullptr);
    CHECK_EQ(f.sch.find(a)->n_computed, 256);
    CHECK_EQ(b->ctx_lens[0], 256);
    CHECK_EQ(f.sch.plan().e[0].ckpt_restore, 3);
    CHECK_EQ(f.kv.block_table(a, 0)[0], f.pc.seeded[0][0]);
    const SchedMetrics m = f.sch.metrics();
    CHECK_EQ(m.linear_cached_tokens, 256);
    CHECK_EQ(m.hit_cut_window, 0);

    /* A hit with no snapshot under it still reuses nothing: the window has nowhere to come from. */
    Fixture g;
    g.build(4096, 64, 512, 4096, /*windowed=*/true);
    g.kv.snap = { swa };
    g.pc.groups = { 0 };
    CHECK_OK(g.start());
    g.pc.seed(304);
    g.pc.lin = 0;
    g.pc.src = -1;
    const uint64_t c = g.submit(300, 8);
    REQUIRE(g.sch.step() != nullptr);
    CHECK_EQ(g.sch.find(c)->n_computed, 0);
}

/* A trunk group the cache does not index and no slot carries is a hole no snapshot fills: a full
 * group left out refuses the hit even where the window is in the slot. */
TEST(a_trunk_group_neither_cached_nor_in_the_slot_refuses_the_hit) {
    Fixture f;
    f.build(4096, 64, 512, 4096, /*windowed=*/true);
    KVGroupInfo k;
    k.name = "fine";
    k.decl.kind = RAD_KV_FULL;
    k.block_size = 16;
    k.layers = { 3 };
    f.prog.kv_groups.push_back(k);
    f.kv.setup(f.prog.kv_groups, f.cfg.max_ctx, 4096, 64);
    f.kv.snap = { 3 };
    f.pc.groups = { 0 };
    CHECK_OK(f.start());
    f.pc.seed(304);
    f.pc.lin = 256;
    f.pc.src = 3;
    const uint64_t a = f.submit(300, 8);
    REQUIRE(f.sch.step() != nullptr);
    CHECK_EQ(f.sch.find(a)->n_computed, 0);
    CHECK_EQ(f.sch.metrics().hit_cut_window, 1);
}

/* Groups at two block sizes: a hit adopts each group's own blocks (the 8-token group twice as
 * many), and the cache's reserve is asked for in entries, from the group furthest short. */
TEST(a_hit_over_mixed_block_sizes_adopts_each_groups_own_blocks) {
    Fixture f;
    f.build(4096, 64);
    KVGroupInfo k;
    k.name = "fine";
    k.decl.kind = RAD_KV_FULL;
    k.block_size = 8;
    f.prog.kv_groups.push_back(k);
    const int32_t fine = 3;
    f.kv.setup(f.prog.kv_groups, f.cfg.max_ctx, 4096, 64);
    f.pc.groups = { 0, fine };
    CHECK_OK(f.start());
    CHECK_EQ(f.sch.geometry().quantum % 16, 0ll);
    f.pc.seed(304);                                   /* 19 blocks of 16, 38 of 8 */
    f.pc.lin = 256;
    f.pc.src = 3;
    const uint64_t a = f.submit(1000, 8);
    REQUIRE(f.sch.step() != nullptr);
    CHECK_EQ(f.sch.find(a)->n_computed, 256);
    const std::vector<int32_t> t0 = f.kv.block_table(a, 0), t1 = f.kv.block_table(a, fine);
    CHECK_EQ((int)t0.size(), 32);                     /* 16 adopted + 16 for the 256-token chunk */
    CHECK_EQ((int)t1.size(), 64);                     /* 32 adopted + 32 */
    for (int i = 0; i < 16; ++i) CHECK_EQ(t0[(size_t)i], f.pc.seeded[0][(size_t)i]);
    for (int i = 0; i < 32; ++i) CHECK_EQ(t1[(size_t)i], f.pc.seeded[1][(size_t)i]);
}

TEST(the_cache_trim_over_mixed_block_sizes_asks_for_entries) {
    Fixture f;
    f.build(/*blocks=*/64, /*states=*/64);
    KVGroupInfo k;
    k.name = "fine";
    k.decl.kind = RAD_KV_FULL;
    k.block_size = 8;
    f.prog.kv_groups.push_back(k);
    f.kv.setup(f.prog.kv_groups, f.cfg.max_ctx, 64, 64);
    f.pc.groups = { 0, 3 };
    CHECK_OK(f.start());
    f.pc.evict_grant = 1 << 20;
    f.submit(160, /*max_tokens=*/1);                 /* 10 + 20 blocks, finishes on the first commit */
    f.submit(176, /*max_tokens=*/64);                /* 11 + 22 each, still running after it */
    f.submit(176, /*max_tokens=*/64);
    REQUIRE(f.sch.step() != nullptr);
    CHECK_EQ(f.kv.held_blocks(0), 32ll);             /* 32 free against a reserve of 16 */
    CHECK_EQ(f.kv.held_blocks(3), 64ll);             /* none free against 16: 8 entries of 2 */
    f.commit_plain();
    REQUIRE(f.pc.trims.size() == 1u);
    CHECK_EQ(f.pc.trims[0], 8ll);
}

/* A request whose media is not encoded yet waits, and only it does: it is not admitted without
 * its rows, and the request behind it is asked and runs. Once its items are encoded it is
 * admitted where it stood. */
TEST(a_request_waiting_on_its_encoder_lets_the_queue_past_it) {
    Fixture f;
    f.build();
    CHECK_OK(f.start());
    std::shared_ptr<mm::Item> ia, ic;
    const uint64_t a = f.submit_unencoded(160, 8, &ia);
    const uint64_t b = f.submit(160, 8);
    const uint64_t c = f.submit_unencoded(160, 8, &ic);

    const RadBatch* s1 = f.sch.step();
    CHECK(s1 != nullptr);
    CHECK_EQ(s1->n_seq, 1);
    CHECK_EQ((int)f.sch.find(a)->state, (int)ReqState::Waiting);
    CHECK_EQ((int)f.sch.find(b)->state, (int)ReqState::Running);
    CHECK_EQ((int)f.sch.find(c)->state, (int)ReqState::Waiting);
    /* Each waiting one was looked up once: the hit says which of its items it must wait for. */
    CHECK_EQ(f.pc.lookups, 3);
    uint64_t q[8];
    int n = f.sch.queue_snapshot(q, 8);
    REQUIRE_EQ(n, 2);
    CHECK_EQ(q[0], a);                            /* still in the order they came */
    CHECK_EQ(q[1], c);
    f.commit_plain();

    /* Asked again every step, and admitted the step its items are in. */
    ia->encoded = true;
    const RadBatch* s2 = f.sch.step();
    CHECK(s2 != nullptr);
    CHECK_EQ(s2->n_seq, 2);
    CHECK_EQ((int)f.sch.find(a)->state, (int)ReqState::Running);
    CHECK_EQ((int)f.sch.find(c)->state, (int)ReqState::Waiting);
    f.commit_plain();

    ic->encoded = true;
    const RadBatch* s3 = f.sch.step();
    CHECK(s3 != nullptr);
    CHECK_EQ(s3->n_seq, 3);
    CHECK_EQ((int)f.sch.find(c)->state, (int)ReqState::Running);
    CHECK_EQ(f.sch.queue_snapshot(q, 8), 0);
    CHECK_EQ(f.sch.metrics().admitted, 3);
}

/* ================================================================== encoder passes */
namespace {

/* A request of `n` prompt tokens whose media items sit at [tok, tok + len) of it, none encoded:
 * each item's expansion is that long (what tells admission whether a prefix hit covers it). The
 * items carry no rotary runs, so the builder reads none of their rows. */
uint64_t submit_media(Fixture& f, int n, const std::vector<std::pair<int32_t, int32_t>>& at,
                      std::vector<std::shared_ptr<mm::Item>>* items) {
    auto r = f.request(n, 8);
    r->media = std::make_shared<mm::PromptMedia>();
    items->clear();
    for (size_t i = 0; i < at.size(); ++i) {
        auto it = std::make_shared<mm::Item>();
        it->expand.assign((size_t)at[i].second, 7);
        it->key_hi = 0x1000 + i;
        r->media->items.push_back(mm::Placed{ it, at[i].first });
        items->push_back(it);
    }
    return f.add(std::move(r));
}

/* An item of `n` segments of `p` patches each (a 1 x p grid), patch_dim 4. */
std::shared_ptr<mm::Item> segmented(int32_t n, int32_t p) {
    auto it = std::make_shared<mm::Item>();
    it->n_seg = n;
    it->grid_h = 1;
    it->grid_w = p;
    it->rows_h = 1;
    it->rows_w = p;
    it->seg_rows = p;
    it->n_patch = (int64_t)n * p;
    it->patch_dim = 4;
    it->pixels.assign((size_t)(it->n_patch * 4), 1);
    return it;
}

RadEncoderDecl pass_decl(int64_t max_patches, bool one_grid = false) {
    RadEncoderDecl e{};
    e.modalities = RAD_MM_IMAGE;
    e.patch_dim = 4;
    e.merge = 1;
    e.n_embd = 4;
    e.max_patches = max_patches;
    e.one_grid = one_grid ? 1 : 0;
    return e;
}

/* The passes planned over `items`, at most `max_passes` (0: all), each part as `i:seg0+n_seg` with
 * `i` its item's index in `names` (default `items`). */
std::string passes_of(std::vector<mm::Item*> items, const RadEncoderDecl& e, int max_passes = 0,
                      const std::vector<mm::Item*>* names = nullptr) {
    if (!names) names = &items;
    std::string out;
    size_t at = 0;
    int32_t grid = 0;
    std::vector<BatchBuilder::EncoderPart> parts;
    for (int n = 0; max_passes <= 0 || n < max_passes; ++n) {
        if (BatchBuilder::plan_encoder_pass(items, &at, &grid, e, &parts) < 0) return "error";
        if (parts.empty()) break;
        out += "[";
        for (const auto& p : parts)
            for (size_t i = 0; i < names->size(); ++i)
                if (p.item == (*names)[i])
                    out += fmt("%zu:%d+%d ", i, (int)p.seg0, (int)p.n_seg);
        out += "]";
    }
    return out;
}

/* A call's rounds as text: each round is its encoder's letter (V picture, A audio) and its passes
 * "[i:seg0+n_seg ...]", `i` the item's index in `names`; rounds are told apart by "|". */
std::string call_of(const std::vector<BatchBuilder::EncoderRound>& rounds,
                    const std::vector<mm::Item*>& names) {
    std::string out;
    for (size_t r = 0; r < rounds.size(); ++r) {
        out += (r ? "|" : "");
        out += rounds[r].audio ? "A" : "V";
        for (const auto& parts : rounds[r].passes) {
            out += "[";
            for (const auto& p : parts)
                for (size_t i = 0; i < names.size(); ++i)
                    if (p.item == names[i]) out += fmt("%zu:%d+%d ", i, (int)p.seg0, (int)p.n_seg);
            out += "]";
        }
    }
    return out;
}

/* A scheduler over two host ranks with an image encoder of passes of up to 128 patches declared:
 * what data-parallel encoding needs (the switch is read at init). */
int init_two_ranks(Fixture& f) {
    f.build(/*blocks=*/4096, /*states=*/64, /*max_tok=*/64);
    f.prog.encoder.modalities = RAD_MM_IMAGE;
    f.prog.encoder.n_embd = 4;
    f.prog.encoder.patch_dim = 4;
    f.prog.encoder.merge = 1;
    f.prog.encoder.max_patches = 128;
    std::vector<BatchBuilder::RankIO> rio;
    rio.push_back({ 0, nullptr, &f.prog });
    rio.push_back({ 1, nullptr, &f.prog });
    return f.sch.init(f.prog, f.cfg, &f.kv, &f.pc, rio);
}

}  /* namespace */

/* What a pass budget leaves goes back ahead of what was queued since, in its own order. */
TEST(items_given_back_to_the_encoder_queue_go_ahead_of_later_ones) {
    Fixture f;
    f.build();
    CHECK_OK(f.start());
    std::vector<std::shared_ptr<mm::Item>> i1, i2, i3;
    REQUIRE(submit_media(f, 160, { { 0, 32 } }, &i1) != 0);
    REQUIRE(submit_media(f, 160, { { 0, 32 } }, &i2) != 0);
    CHECK(f.sch.step() == nullptr);
    std::vector<std::shared_ptr<mm::Item>> q;
    f.sch.take_encodes(&q);
    REQUIRE_EQ(q.size(), (size_t)2);
    CHECK(q[0] == i1[0]);
    CHECK(q[1] == i2[0]);
    REQUIRE(submit_media(f, 160, { { 0, 32 } }, &i3) != 0);
    CHECK(f.sch.step() == nullptr);
    CHECK(f.sch.encodes_pending());
    std::vector<std::shared_ptr<mm::Item>> back = { q[1] };
    f.sch.return_encodes(&back);
    CHECK(back.empty());
    f.sch.take_encodes(&q);
    REQUIRE_EQ(q.size(), (size_t)2);
    CHECK(q[0] == i2[0]);
    CHECK(q[1] == i3[0]);
    /* Queued once each: the steps above asked for i2 and i3 again and queued neither twice. */
    CHECK(!f.sch.encodes_pending());
}

/* Whole segments in queue order, as many as a pass holds; an item split by a full pass goes on
 * where it stopped, and a pass budget that plans one pass a call gets the same passes from the
 * items' cursors. A zero-segment item takes no part and does not end the packing behind it. */
TEST(encoder_passes_pack_whole_segments_in_queue_order) {
    auto a = segmented(3, 40), z = segmented(0, 40), b = segmented(2, 40), c = segmented(1, 100);
    const RadEncoderDecl e = pass_decl(100);
    const std::vector<mm::Item*> all = { a.get(), z.get(), b.get(), c.get() };
    const std::string whole = passes_of(all, e);
    CHECK_EQ(whole, std::string("[0:0+2 ][0:2+1 2:0+1 ][2:1+1 ][3:0+1 ]"));
    /* One pass a call, each call over what the last left (run_encodes under --mm-encode-passes
     * 1): the same passes. */
    for (auto* it : all) it->enc_next = 0;
    std::string one_at_a_time;
    for (int k = 0; k < 8; ++k) {
        std::vector<mm::Item*> left;
        for (auto* it : all)
            if (it->enc_next < it->n_seg) left.push_back(it);
        if (left.empty()) break;
        one_at_a_time += passes_of(left, e, 1, &all);
    }
    CHECK_EQ(one_at_a_time, whole);
    CHECK_EQ(a->enc_next, 3);
    CHECK_EQ(b->enc_next, 2);
    CHECK_EQ(c->enc_next, 1);
    /* A segment no pass can hold is refused by name, not split. */
    auto big = segmented(1, 120);
    CHECK_EQ(passes_of({ big.get() }, e), std::string("error"));
}

/* RadEncoderDecl::one_grid: a pass is one geometry, and a view separator joins the pass of the
 * view before it. A pass that opens with a separator (the pass before it was full) compares the
 * next view with the grid before the separator, so a view of another grid starts a pass of its
 * own and leaves the separator alone in its pass, as the packing always did. */
TEST(a_one_grid_pass_keeps_its_geometry_across_a_separator) {
    auto it = std::make_shared<mm::Item>();
    it->patch_dim = 4;
    it->grid_h = 4;
    it->rows_h = 4;
    it->segments = { { 4, 10, 0, false }, { 4, 10, 40, false }, { 1, 2, 80, true },
                     { 8, 5, 82, false } };
    it->n_seg = 4;
    it->n_patch = 122;
    it->pixels.assign((size_t)(it->n_patch * 4), 1);
    const RadEncoderDecl e = pass_decl(80, /*one_grid=*/true);
    CHECK_EQ(passes_of({ it.get() }, e), std::string("[0:0+2 ][0:2+1 ][0:3+1 ]"));
    it->enc_next = 0;
    const RadEncoderDecl roomy = pass_decl(200, /*one_grid=*/true);
    CHECK_EQ(passes_of({ it.get() }, roomy), std::string("[0:0+3 ][0:3+1 ]"));
}

/* Under a pass budget the two encoders take turns at going first, so a steady stream of pictures
 * cannot hold back the audio clip queued behind them for as long as it lasts, which the
 * vision-first order did. Without a budget it is vision first and every pass is planned, as it
 * always was; each encoder's passes are in queue order either way. */
TEST(a_budgeted_encoder_call_starts_with_the_encoder_that_went_second_last_time) {
    auto v = segmented(3, 100), a = segmented(1, 100);
    a->kind = mm::Kind::Audio;
    const RadEncoderDecl vis = pass_decl(100);
    RadEncoderDecl aud = pass_decl(100);
    aud.modalities = RAD_MM_AUDIO;
    const std::vector<mm::Item*> all = { v.get(), a.get() };
    std::vector<BatchBuilder::EncoderRound> rounds;

    BatchBuilder::EncoderCall carry;
    CHECK_OK(BatchBuilder::plan_encoder_call(all, vis, aud, 0, 1, &carry, &rounds));
    CHECK_EQ(call_of(rounds, all), std::string("V[0:0+1 ]|V[0:1+1 ]|V[0:2+1 ]|A[1:0+1 ]"));
    CHECK_EQ(carry.first, 0);

    v->enc_next = a->enc_next = 0;
    std::string calls;
    for (int k = 0; k < 6; ++k) {
        std::vector<mm::Item*> left;
        for (auto* it : all)
            if (it->enc_next < it->n_seg) left.push_back(it);
        if (left.empty()) break;
        CHECK_OK(BatchBuilder::plan_encoder_call(left, vis, aud, 1, 1, &carry, &rounds));
        calls += call_of(rounds, all) + " ";
    }
    CHECK_EQ(calls, std::string("V[0:0+1 ] A[1:0+1 ] V[0:1+1 ] V[0:2+1 ] "));
    CHECK_EQ(carry.first, 0);                     /* a call that leaves nothing starts over */

    /* Rounds are up to `width` passes of one encoder, and the budget counts passes. */
    v->enc_next = a->enc_next = 0;
    CHECK_OK(BatchBuilder::plan_encoder_call(all, vis, aud, 3, 2, &carry, &rounds));
    CHECK_EQ(call_of(rounds, all), std::string("V[0:0+1 ][0:1+1 ]|V[0:2+1 ]"));
    CHECK_OK(BatchBuilder::plan_encoder_call({ a.get() }, vis, aud, 3, 2, &carry, &rounds));
    CHECK_EQ(call_of(rounds, all), std::string("A[1:0+1 ]"));

    /* An item for an encoder the program lacks is refused by name. */
    RadEncoderDecl none{};
    v->enc_next = a->enc_next = 0;
    CHECK_EQ(BatchBuilder::plan_encoder_call({ a.get() }, vis, none, 0, 1, &carry, &rounds),
             (int)RAD_E_STATE);
}

/* A call cut short by the budget picks the pass geometry up where the last left it, so the passes
 * a budgeted run cuts are the unbudgeted run's: the item below has a view separator spilled out of
 * a full pass, and the view after it, of another grid, starts a pass of its own. A call that began
 * with no geometry would put the separator and that view in one pass. */
TEST(a_one_grid_pass_split_by_the_budget_is_cut_as_a_whole_call_cuts_it) {
    auto it = std::make_shared<mm::Item>();
    it->patch_dim = 4;
    it->grid_h = 4;
    it->rows_h = 4;
    it->segments = { { 4, 10, 0, false }, { 4, 10, 40, false }, { 1, 2, 80, true },
                     { 8, 5, 82, false } };
    it->n_seg = 4;
    it->n_patch = 122;
    it->pixels.assign((size_t)(it->n_patch * 4), 1);
    const RadEncoderDecl e = pass_decl(80, /*one_grid=*/true);
    const RadEncoderDecl none{};
    const std::vector<mm::Item*> all = { it.get() };
    std::vector<BatchBuilder::EncoderRound> rounds;

    BatchBuilder::EncoderCall carry;
    CHECK_OK(BatchBuilder::plan_encoder_call(all, e, none, 0, 1, &carry, &rounds));
    CHECK_EQ(call_of(rounds, all), std::string("V[0:0+2 ]|V[0:2+1 ]|V[0:3+1 ]"));

    it->enc_next = 0;
    carry = BatchBuilder::EncoderCall{};
    std::string calls;
    for (int k = 0; k < 4 && it->enc_next < it->n_seg; ++k) {
        CHECK_OK(BatchBuilder::plan_encoder_call(all, e, none, 1, 1, &carry, &rounds));
        calls += call_of(rounds, all) + " ";
    }
    CHECK_EQ(calls, std::string("V[0:0+2 ] V[0:2+1 ] V[0:3+1 ] "));

    /* What the carried geometry prevents: the second call alone, with none. */
    it->enc_next = 2;
    BatchBuilder::EncoderCall fresh;
    CHECK_OK(BatchBuilder::plan_encoder_call(all, e, none, 1, 1, &fresh, &rounds));
    CHECK_EQ(call_of(rounds, all), std::string("V[0:2+2 ]"));
}

/* An encoder pass's rows come back through a step's pinned staging, two halves of it in turn,
 * scattered over the items' rows in order whatever the chunk and span boundaries. With 64 tokens
 * of 4-element rows the staging is 512 bytes: 256-byte chunks against spans of 300, 0 and 500. */
TEST(encoder_rows_are_read_back_through_the_staging_in_chunks) {
    Fixture f;
    f.build(/*blocks=*/4096, /*states=*/64, /*max_tok=*/64);
    f.prog.encoder.modalities = RAD_MM_IMAGE;
    f.prog.encoder.n_embd = 4;
    f.prog.encoder.patch_dim = 4;
    f.prog.encoder.merge = 1;
    f.prog.encoder.max_patches = 128;
    CHECK_OK(f.start());
    std::vector<uint8_t> src(800);
    for (size_t i = 0; i < src.size(); ++i) src[i] = (uint8_t)(i * 7 + 3);
    std::vector<uint8_t> x(300, 0), y(1, 0xee), z(500, 0);
    const BatchBuilder::RowSpan spans[] = { { x.data(), 300 }, { y.data(), 0 }, { z.data(), 500 } };
    CHECK_OK(f.sch.read_encoder_rows(0, src.data(), spans, 3));
    CHECK(std::equal(x.begin(), x.end(), src.begin()));
    CHECK(std::equal(z.begin(), z.end(), src.begin() + 300));
    CHECK_EQ((int)y[0], 0xee);
    CHECK_EQ(f.sch.read_encoder_rows(1, src.data(), spans, 3), (int)RAD_E_STATE);
}

/* RADIANCE_MM_DATA_PARALLEL turns data-parallel encoding on for a clear yes only. It is a switch
 * for a path no card has validated: "off", "false" or "no" must not read as on (a bare "is it set
 * and not 0" does), and a value that is neither is left off with a warning that names it. */
TEST(the_data_parallel_switch_is_on_for_a_clear_yes_only) {
    const struct { const char* value; int ranks; } cases[] = {
        { "1", 2 }, { "on", 2 }, { "true", 2 }, { "YES", 2 },
        { "0", 1 }, { "off", 1 }, { "False", 1 }, { "no", 1 }, { "", 1 }, { "banana", 1 } };
    for (const auto& c : cases) {
        setenv("RADIANCE_MM_DATA_PARALLEL", c.value, 1);
        Fixture f;
        int st = RAD_E_STATE;
        const Log level = log_level();
        log_set_level(Log::Warn);
        const std::string err = stderr_of([&] { st = init_two_ranks(f); });
        log_set_level(level);
        unsetenv("RADIANCE_MM_DATA_PARALLEL");
        REQUIRE_EQ(st, (int)RAD_OK);
        if (f.sch.encoder_ranks() != c.ranks) fprintf(stderr, "    value '%s'\n", c.value);
        CHECK_EQ(f.sch.encoder_ranks(), c.ranks);
        CHECK_EQ(has(err, "RADIANCE_MM_DATA_PARALLEL=banana"), std::string(c.value) == "banana");
    }
    Fixture f;
    REQUIRE_EQ(init_two_ranks(f), (int)RAD_OK);
    CHECK_EQ(f.sch.encoder_ranks(), 1);
}

/* An item split over the passes of one round: each rank stages its own segments from its own
 * buffers, and the rows each rank's pass makes (read from that rank's arena) land in place in the
 * item's one buffer, whichever rank made them. Three segments of 40 patches at 80 a pass are the
 * first two on rank 0 and the third on rank 1. */
TEST(an_item_split_over_a_data_parallel_round_gets_its_rows_in_place) {
    setenv("RADIANCE_MM_DATA_PARALLEL", "1", 1);
    Fixture f;
    const int st = init_two_ranks(f);
    unsetenv("RADIANCE_MM_DATA_PARALLEL");
    REQUIRE_EQ(st, (int)RAD_OK);
    REQUIRE_EQ(f.sch.encoder_ranks(), 2);
    auto a = segmented(3, 40);
    for (size_t i = 0; i < a->pixels.size(); ++i) a->pixels[i] = (uint16_t)(100 + i);
    RadEncoderDecl e = f.prog.encoder;
    e.max_patches = 80;
    std::vector<BatchBuilder::EncoderRound> rounds;
    const std::vector<mm::Item*> all = { a.get() };
    BatchBuilder::EncoderCall carry;
    CHECK_OK(BatchBuilder::plan_encoder_call(all, e, RadEncoderDecl{}, 0, 2, &carry, &rounds));
    REQUIRE_EQ(rounds.size(), (size_t)1);
    REQUIRE_EQ(rounds[0].passes.size(), (size_t)2);
    CHECK_EQ(call_of(rounds, all), std::string("V[0:0+2 ][0:2+1 ]"));

    const RadBatch* r0 = f.sch.build_encoder_dp(rounds[0].passes, 3, e);
    REQUIRE(r0 != nullptr);
    const RadBatch* r1 = f.sch.batch_for(1);
    REQUIRE(r1 != nullptr);
    CHECK_EQ(r0->enc_n_patch, (int64_t)80);
    CHECK_EQ(r1->enc_n_patch, (int64_t)40);
    CHECK_EQ(r1->enc_n_seg, (int64_t)1);
    const uint16_t* p0 = static_cast<const uint16_t*>(r0->enc_pixels);
    const uint16_t* p1 = static_cast<const uint16_t*>(r1->enc_pixels);
    CHECK_EQ((int)p0[0], 100);
    CHECK_EQ((int)p1[0], 100 + 80 * 4);                  /* the third segment's first patch */
    CHECK_EQ((int)p1[40 * 4 - 1], 100 + 120 * 4 - 1);

    /* Each pass's output, as its rank's arena holds it, and where the rows go. */
    std::vector<uint8_t> out0(640), out1(320);
    for (size_t i = 0; i < out0.size(); ++i) out0[i] = (uint8_t)(i * 3 + 1);
    for (size_t i = 0; i < out1.size(); ++i) out1[i] = (uint8_t)(i * 5 + 2);
    std::vector<BatchBuilder::RowSpan> sp0, sp1;
    BatchBuilder::row_spans(rounds[0].passes[0], 4, &sp0);
    BatchBuilder::row_spans(rounds[0].passes[1], 4, &sp1);
    REQUIRE(sp0.size() == 1u && sp1.size() == 1u);
    REQUIRE(!a->embd.empty());
    CHECK_EQ((int64_t)a->embd.size(), (int64_t)(120 * 4));
    CHECK(sp0[0].ptr == a->embd.data());
    CHECK_EQ(sp0[0].bytes, (int64_t)640);
    CHECK(sp1[0].ptr == a->embd.data() + 80 * 4);
    CHECK_EQ(sp1[0].bytes, (int64_t)320);
    CHECK_OK(f.sch.read_encoder_rows(0, out0.data(), sp0.data(), 1));
    CHECK_OK(f.sch.read_encoder_rows(1, out1.data(), sp1.data(), 1));
    const uint8_t* rows = reinterpret_cast<const uint8_t*>(a->embd.data());
    CHECK(std::equal(out0.begin(), out0.end(), rows));
    CHECK(std::equal(out1.begin(), out1.end(), rows + 640));
}

/* RADIANCE_MM_PAGEABLE_READBACK copies a pass's rows straight into the destination, as before the
 * pinned staging: the same rows, whatever the spans. */
TEST(the_pageable_readback_gives_the_rows_the_staging_gives) {
    setenv("RADIANCE_MM_PAGEABLE_READBACK", "1", 1);
    Fixture f;
    f.build(/*blocks=*/4096, /*states=*/64, /*max_tok=*/64);
    f.prog.encoder.modalities = RAD_MM_IMAGE;
    f.prog.encoder.n_embd = 4;
    f.prog.encoder.patch_dim = 4;
    f.prog.encoder.merge = 1;
    f.prog.encoder.max_patches = 128;
    const int st = f.start();
    unsetenv("RADIANCE_MM_PAGEABLE_READBACK");
    REQUIRE_EQ(st, (int)RAD_OK);
    std::vector<uint8_t> src(800);
    for (size_t i = 0; i < src.size(); ++i) src[i] = (uint8_t)(i * 7 + 3);
    std::vector<uint8_t> x(300, 0), y(1, 0xee), z(500, 0);
    const BatchBuilder::RowSpan spans[] = { { x.data(), 300 }, { y.data(), 0 }, { z.data(), 500 } };
    CHECK_OK(f.sch.read_encoder_rows(0, src.data(), spans, 3));
    CHECK(std::equal(x.begin(), x.end(), src.begin()));
    CHECK(std::equal(z.begin(), z.end(), src.begin() + 300));
    CHECK_EQ((int)y[0], 0xee);
    CHECK_EQ(f.sch.read_encoder_rows(1, src.data(), spans, 3), (int)RAD_E_STATE);
}

/* RADIANCE_MM_DATA_PARALLEL: pass r of a round runs on rank r alone, from that rank's own
 * staging, and a rank past the round's passes gets an encoder batch with no patches, which the
 * rank loop runs nothing for. Each rank's batch names its own pass's patches and segments. */
TEST(data_parallel_encoder_passes_give_each_rank_its_own) {
    setenv("RADIANCE_MM_DATA_PARALLEL", "1", 1);
    Fixture f;
    const int st = init_two_ranks(f);
    unsetenv("RADIANCE_MM_DATA_PARALLEL");
    REQUIRE_EQ(st, (int)RAD_OK);
    REQUIRE_EQ(f.sch.encoder_ranks(), 2);

    auto a = segmented(2, 40), b = segmented(1, 30);
    for (size_t i = 0; i < a->pixels.size(); ++i) a->pixels[i] = (uint16_t)(1000 + i);
    for (size_t i = 0; i < b->pixels.size(); ++i) b->pixels[i] = (uint16_t)(5000 + i);
    const RadEncoderDecl e = f.prog.encoder;
    std::vector<std::vector<BatchBuilder::EncoderPart>> round = {
        { { a.get(), 0, 2 } }, { { b.get(), 0, 1 } } };
    const RadBatch* r0 = f.sch.build_encoder_dp(round, 7, e);
    REQUIRE(r0 != nullptr);
    const RadBatch* r1 = f.sch.batch_for(1);
    REQUIRE(r1 != nullptr);
    CHECK_EQ(r0->enc_n_patch, (int64_t)80);
    CHECK_EQ(r0->enc_n_seg, (int64_t)2);
    CHECK_EQ(r0->step, 7);
    CHECK_EQ(r1->enc_n_patch, (int64_t)30);
    CHECK_EQ(r1->enc_n_seg, (int64_t)1);
    CHECK_EQ(r1->step, 8);
    CHECK(r0->enc_pixels != r1->enc_pixels);
    const uint16_t* p0 = static_cast<const uint16_t*>(r0->enc_pixels);
    const uint16_t* p1 = static_cast<const uint16_t*>(r1->enc_pixels);
    CHECK_EQ((int)p0[0], 1000);
    CHECK_EQ((int)p0[80 * 4 - 1], 1000 + 80 * 4 - 1);
    CHECK_EQ((int)p1[0], 5000);
    CHECK_EQ((int)p1[30 * 4 - 1], 5000 + 30 * 4 - 1);
    CHECK_EQ(r1->enc_cu[1], 30);
    CHECK_EQ(r1->enc_seg_w[0], 30);

    /* One pass: rank 1 is told to run nothing. */
    round.resize(1);
    REQUIRE(f.sch.build_encoder_dp(round, 9, e) != nullptr);
    r1 = f.sch.batch_for(1);
    REQUIRE(r1 != nullptr);
    CHECK_EQ(r1->enc, (int32_t)RAD_MM_IMAGE);
    CHECK_EQ(r1->enc_n_patch, (int64_t)0);
    /* More passes than ranks is refused rather than dropped. */
    round = { { { a.get(), 0, 1 } }, { { a.get(), 1, 1 } }, { { b.get(), 0, 1 } } };
    CHECK(f.sch.build_encoder_dp(round, 10, e) == nullptr);
}

/* ================================================================== media a prefix hit covers */

/* A resent conversation: its earlier picture lies inside the prefix the cache holds, its new one
 * past it. Only the new one is queued for the encoder; the request is admitted at the hit once
 * that one is encoded, and the earlier picture is never encoded at all -- nothing reads the rows
 * of an item below the first computed position. */
TEST(a_picture_inside_a_prefix_hit_is_not_encoded) {
    Fixture f;
    f.build(4096, 64, 512, 4096, /*windowed=*/false, /*linear=*/false);
    CHECK_OK(f.start());
    f.pc.seed(160);
    std::vector<std::shared_ptr<mm::Item>> it;
    const uint64_t a = submit_media(f, 320, { { 16, 64 }, { 200, 40 } }, &it);
    REQUIRE(a != 0);

    CHECK(f.sch.step() == nullptr);
    CHECK_EQ((int)f.sch.find(a)->state, (int)ReqState::Waiting);
    CHECK_EQ(f.pc.lookups, 1);
    CHECK(f.sch.encodes_pending());
    std::vector<std::shared_ptr<mm::Item>> q;
    f.sch.take_encodes(&q);
    REQUIRE_EQ(q.size(), (size_t)1);
    CHECK(q[0] == it[1]);
    CHECK(!it[0]->queued);
    /* An attention-only hit holds refcounted blocks only, so the refused attempt kept it. */
    CHECK_EQ(f.sch.find(a)->n_computed, 160);

    it[1]->encoded = true;
    const RadBatch* b = f.sch.step();
    REQUIRE(b != nullptr);
    CHECK_EQ((int)f.sch.find(a)->state, (int)ReqState::Running);
    CHECK_EQ(b->ctx_lens[0], 160);
    CHECK_EQ(f.pc.lookups, 1);
    CHECK(!it[0]->encoded);
    CHECK(!f.sch.encodes_pending());
}

/* A picture the hit ends inside has rows the first chunk reads, so it is encoded. */
TEST(a_picture_a_prefix_hit_ends_inside_is_encoded) {
    Fixture f;
    f.build(4096, 64, 512, 4096, /*windowed=*/false, /*linear=*/false);
    CHECK_OK(f.start());
    f.pc.seed(160);
    std::vector<std::shared_ptr<mm::Item>> it;
    const uint64_t a = submit_media(f, 320, { { 16, 64 }, { 100, 100 } }, &it);
    CHECK(f.sch.step() == nullptr);
    std::vector<std::shared_ptr<mm::Item>> q;
    f.sch.take_encodes(&q);
    REQUIRE_EQ(q.size(), (size_t)1);
    CHECK(q[0] == it[1]);
    it[1]->encoded = true;
    REQUIRE(f.sch.step() != nullptr);
    CHECK_EQ((int)f.sch.find(a)->state, (int)ReqState::Running);
    CHECK_EQ(f.sch.find(a)->n_computed, 160);
}

/* All the unencoded media is covered: the request runs in the step that looks the hit up, with
 * nothing queued, where it used to wait a step behind a pass for the picture. */
TEST(a_request_whose_unencoded_media_a_hit_covers_runs_at_once) {
    Fixture f;
    f.build(4096, 64, 512, 4096, /*windowed=*/false, /*linear=*/false);
    CHECK_OK(f.start());
    f.pc.seed(160);
    std::vector<std::shared_ptr<mm::Item>> it;
    const uint64_t a = submit_media(f, 320, { { 16, 64 } }, &it);
    const RadBatch* b = f.sch.step();
    REQUIRE(b != nullptr);
    CHECK_EQ((int)f.sch.find(a)->state, (int)ReqState::Running);
    CHECK_EQ(b->ctx_lens[0], 160);
    CHECK(!f.sch.encodes_pending());
    CHECK(!it[0]->queued);
    CHECK(!it[0]->encoded);
}

/* With recurrent state the hit resumes at a snapshot, here 256 of a 304-token attention hit, and
 * the picture across 256 is read. The refused attempt gives the snapshot hit back (its slot may
 * be retired before the next step); the next attempt finds it again and resumes there. */
TEST(a_snapshot_hit_waits_for_the_picture_it_resumes_inside) {
    Fixture f;
    f.build();
    CHECK_OK(f.start());
    f.pc.seed(304);
    f.pc.lin = 256;
    f.pc.src = 3;
    const int64_t free_before = f.kv.free_blocks(0);
    std::vector<std::shared_ptr<mm::Item>> it;
    const uint64_t a = submit_media(f, 600, { { 16, 64 }, { 240, 48 } }, &it);
    CHECK(f.sch.step() == nullptr);
    CHECK_EQ(f.pc.lookups, 1);
    CHECK_EQ(f.sch.find(a)->n_computed, 0);
    CHECK_EQ(f.kv.free_blocks(0), free_before);
    std::vector<std::shared_ptr<mm::Item>> q;
    f.sch.take_encodes(&q);
    REQUIRE_EQ(q.size(), (size_t)1);
    CHECK(q[0] == it[1]);
    /* Asked again while that picture is still being encoded (a pass budget spreads it over
     * steps): passed over with no lookup, which would only redo the restore and the adopt. */
    CHECK(f.sch.step() == nullptr);
    CHECK_EQ(f.pc.lookups, 1);
    CHECK(!f.sch.encodes_pending());

    it[1]->encoded = true;
    REQUIRE(f.sch.step() != nullptr);
    CHECK_EQ(f.pc.lookups, 2);
    CHECK_EQ(f.sch.find(a)->n_computed, 256);
    CHECK_EQ(f.sch.plan().e[0].ckpt_restore, 3);
    CHECK(!it[0]->encoded);
    CHECK_EQ(f.sch.metrics().linear_cached_tokens, 256);
}

/* A request cancelled while the media its hit left waits on the encoder leaves no floor behind in
 * its slot: the next request there is looked up and its media queued like any other's. */
TEST(a_media_floor_does_not_outlive_its_request) {
    Fixture f;
    f.build();
    CHECK_OK(f.start());
    f.pc.seed(304);
    f.pc.lin = 256;
    f.pc.src = 3;
    std::vector<std::shared_ptr<mm::Item>> it, it2;
    const uint64_t a = submit_media(f, 600, { { 240, 48 } }, &it);
    CHECK(f.sch.step() == nullptr);                /* a waits, the hit's floor at 256 */
    std::vector<std::shared_ptr<mm::Item>> q;
    f.sch.take_encodes(&q);
    CHECK_OK(f.sch.cancel(a));
    CHECK_OK(f.sch.reap(a));
    REQUIRE(submit_media(f, 600, { { 240, 48 } }, &it2) != 0);   /* a's slot */
    CHECK(f.sch.step() == nullptr);
    CHECK_EQ(f.pc.lookups, 2);
    f.sch.take_encodes(&q);
    REQUIRE_EQ(q.size(), (size_t)1);
    CHECK(q[0] == it2[0]);
}

/* The n choices of a request and the questions of a /v1/systemone share one PromptMedia, items
 * included. One resumes from a snapshot inside a picture and waits for it (here at 256 of a
 * picture across [240, 288)); a sibling over the same media finds a hit past the picture (1024),
 * runs, and has no use for it. The sibling must not take the picture out of the encoder queue under
 * the first, which would wait on a pass nobody queues for as long as its client does. */
TEST(a_hit_covering_a_picture_a_sibling_waits_on_leaves_it_queued) {
    Fixture f;
    f.build();
    CHECK_OK(f.start());
    f.pc.seed(304);
    f.pc.lin = 256;
    f.pc.src = 3;
    std::vector<std::shared_ptr<mm::Item>> it;
    const uint64_t a = submit_media(f, 1100, { { 240, 48 } }, &it);
    REQUIRE(a != 0);
    CHECK(f.sch.step() == nullptr);                /* a waits, the hit's floor at 256 */
    CHECK(it[0]->queued);
    CHECK(f.sch.encodes_pending());

    f.pc.seed(1024);
    f.pc.lin = 1024;
    auto r = f.request(1100, 8);
    r->media = f.sch.find(a)->media;               /* the same items */
    const uint64_t b = f.add(std::move(r));
    REQUIRE(b != 0);
    const RadBatch* s2 = f.sch.step();
    REQUIRE(s2 != nullptr);
    CHECK_EQ((int)f.sch.find(b)->state, (int)ReqState::Running);
    CHECK_EQ(f.sch.find(b)->n_computed, 1024);
    CHECK_EQ((int)f.sch.find(a)->state, (int)ReqState::Waiting);
    CHECK(it[0]->queued);
    CHECK(f.sch.encodes_pending());
    f.commit_plain();

    std::vector<std::shared_ptr<mm::Item>> q;
    f.sch.take_encodes(&q);
    REQUIRE_EQ(q.size(), (size_t)1);
    CHECK(q[0] == it[0]);
    it[0]->encoded = true;
    REQUIRE(f.sch.step() != nullptr);
    CHECK_EQ((int)f.sch.find(a)->state, (int)ReqState::Running);
    CHECK(!f.sch.encodes_pending());
}

/* A request waiting at its floor asks for what it still needs to be queued, not only whether it is
 * encoded: an item that left the queue without being encoded (whatever took it out) comes back
 * instead of leaving the request waiting for nothing. */
TEST(a_request_waiting_at_its_floor_queues_an_item_missing_from_the_queue_again) {
    Fixture f;
    f.build();
    CHECK_OK(f.start());
    f.pc.seed(304);
    f.pc.lin = 256;
    f.pc.src = 3;
    std::vector<std::shared_ptr<mm::Item>> it;
    const uint64_t a = submit_media(f, 600, { { 240, 48 } }, &it);
    CHECK(f.sch.step() == nullptr);
    std::vector<std::shared_ptr<mm::Item>> q;
    f.sch.take_encodes(&q);
    REQUIRE_EQ(q.size(), (size_t)1);
    it[0]->queued = false;                         /* gone from the queue, not encoded */
    CHECK(f.sch.step() == nullptr);
    CHECK(f.sch.encodes_pending());
    CHECK(it[0]->queued);
    f.sch.take_encodes(&q);
    REQUIRE_EQ(q.size(), (size_t)1);
    CHECK(q[0] == it[0]);
    it[0]->encoded = true;
    REQUIRE(f.sch.step() != nullptr);
    CHECK_EQ((int)f.sch.find(a)->state, (int)ReqState::Running);
    CHECK_EQ(f.pc.lookups, 2);                     /* the first step's and the admitting one's */
}

/* A media request whose lookup found nothing to reuse needs all of its media, and is passed over
 * while that is encoded without a lookup each step: each one hashes the whole prompt under the
 * scheduler's lock. It is looked up again in the step that admits it. */
TEST(a_media_request_whose_lookup_found_nothing_is_not_looked_up_while_it_waits) {
    Fixture f;
    f.build();
    CHECK_OK(f.start());
    std::vector<std::shared_ptr<mm::Item>> it;
    const uint64_t a = submit_media(f, 300, { { 16, 64 }, { 200, 40 } }, &it);
    CHECK(f.sch.step() == nullptr);
    CHECK_EQ(f.pc.lookups, 1);
    std::vector<std::shared_ptr<mm::Item>> q;
    f.sch.take_encodes(&q);
    REQUIRE_EQ(q.size(), (size_t)2);
    /* Encoded over several steps (a pass budget): asked again, and not looked up. */
    it[0]->encoded = true;
    CHECK(f.sch.step() == nullptr);
    CHECK(f.sch.step() == nullptr);
    CHECK_EQ(f.pc.lookups, 1);
    CHECK_EQ((int)f.sch.find(a)->state, (int)ReqState::Waiting);
    it[1]->encoded = true;
    REQUIRE(f.sch.step() != nullptr);
    CHECK_EQ(f.pc.lookups, 2);
    CHECK_EQ((int)f.sch.find(a)->state, (int)ReqState::Running);
    CHECK_EQ(f.sch.find(a)->n_computed, 0);
}

/* Refused before its hit is known (here the step's budget has 12 tokens left, under one quantum):
 * the request may need any of its items, so all are queued now, while it waits, and it is skipped
 * rather than holding the queue -- what a request waiting on its encoder always got. */
TEST(a_picture_request_refused_before_its_lookup_encodes_all_its_media) {
    Fixture f;
    f.build(4096, 64, 512, 4096, /*windowed=*/false, /*linear=*/false);
    f.cfg.busy_prefill_chunk = 0;
    CHECK_OK(f.start());
    f.pc.seed(160);
    const uint64_t t = f.submit(660, 8);           /* 160 hit, then the step's 500 */
    std::vector<std::shared_ptr<mm::Item>> it;
    const uint64_t a = submit_media(f, 320, { { 16, 64 }, { 200, 40 } }, &it);
    const RadBatch* b = f.sch.step();
    REQUIRE(b != nullptr);
    REQUIRE_EQ((int)f.sch.plan().e.size(), 1);
    CHECK_EQ(f.sch.plan().e[0].seq, t);
    CHECK_EQ(f.sch.plan().e[0].n_tokens, 500);
    CHECK_EQ((int)f.sch.find(a)->state, (int)ReqState::Waiting);
    CHECK_EQ(f.pc.lookups, 1);                     /* t's only */
    std::vector<std::shared_ptr<mm::Item>> q;
    f.sch.take_encodes(&q);
    REQUIRE_EQ(q.size(), (size_t)2);
    CHECK(q[0] == it[0]);
    CHECK(q[1] == it[1]);
    f.commit_plain();

    it[0]->encoded = it[1]->encoded = true;
    REQUIRE(f.sch.step() != nullptr);
    CHECK_EQ((int)f.sch.find(a)->state, (int)ReqState::Running);
    CHECK_EQ(f.sch.find(a)->n_computed, 160);
}

/* Refused after its hit settled the media (here the pool cannot hold its first chunk): what the hit
 * covers stays unencoded, and the request is the queue's head like any other the pool refuses. */
TEST(a_picture_request_refused_for_room_after_its_hit_encodes_nothing_the_hit_covers) {
    Fixture f;
    f.build(/*blocks=*/30, 64, 512, 4096, /*windowed=*/false, /*linear=*/false);
    f.cfg.busy_prefill_chunk = 0;
    CHECK_OK(f.start());
    f.pc.seed(160);                                /* 10 of the 30 blocks */
    const uint64_t t = f.submit(300, 8);           /* the hit, then 140 tokens: 9 blocks more */
    std::vector<std::shared_ptr<mm::Item>> it;
    const uint64_t a = submit_media(f, 400, { { 16, 64 } }, &it);
    REQUIRE(t != 0 && a != 0);
    const RadBatch* b = f.sch.step();              /* a: 15 blocks wanted, 11 free */
    REQUIRE(b != nullptr);
    REQUIRE_EQ((int)f.sch.plan().e.size(), 1);
    CHECK_EQ(f.sch.plan().e[0].seq, t);
    CHECK_EQ((int)f.sch.find(a)->state, (int)ReqState::Waiting);
    CHECK_EQ(f.pc.lookups, 2);
    CHECK(!f.sch.encodes_pending());
    CHECK(!it[0]->queued);
}

/* The same content already encoded for an item some request still holds: a new request's item is
 * given those rows (one buffer between them) and runs without a pass. Once no item holds them and
 * the cache keeps nothing (--mm-cache-mib 0), they are gone and the next one is queued. */
TEST(an_item_another_live_item_has_the_rows_of_takes_them) {
    Fixture f;
    f.build();
    mm::MediaCache cache(/*n_embd_image=*/4, /*n_embd_audio=*/0, /*max_bytes=*/0);
    f.sch.set_media_cache(&cache);
    CHECK_OK(f.start());
    auto picture = [] {
        auto it = std::make_shared<mm::Item>();
        it->n_seg = 1;
        it->seg_rows = 10;
        it->key_hi = 0xabc;
        it->key_lo = 0xdef;
        it->expand.assign(12, 7);
        return it;
    };
    auto held = picture();
    held->embd = mm::Rows::alloc(10 * 4);
    held->encoded = true;
    cache.publish(*held);

    auto r = f.request(160, 8);
    r->media = std::make_shared<mm::PromptMedia>();
    auto mine = picture();
    r->media->items.push_back(mm::Placed{ mine, 0 });
    const uint64_t a = f.add(std::move(r));
    REQUIRE(f.sch.step() != nullptr);
    CHECK_EQ((int)f.sch.find(a)->state, (int)ReqState::Running);
    CHECK(mine->encoded);
    CHECK(mine->embd.data() == held->embd.data());
    CHECK(!f.sch.encodes_pending());
    CHECK_EQ(cache.stats().attached, 1);
    f.commit_plain();

    held.reset();
    mine->embd = mm::Rows{};
    auto r2 = f.request(160, 8);
    r2->media = std::make_shared<mm::PromptMedia>();
    auto again = picture();
    r2->media->items.push_back(mm::Placed{ again, 0 });
    const uint64_t b = f.add(std::move(r2));
    CHECK(f.sch.step() != nullptr);
    CHECK_EQ((int)f.sch.find(b)->state, (int)ReqState::Waiting);
    CHECK(!again->encoded);
    CHECK(f.sch.encodes_pending());
}

/* A request cancelled while its picture waits for the encoder leaves nothing for the encoder to
 * do: once the request is reaped only the queue holds the item, and the call that takes it drops
 * it, with a pass budget or without, instead of running a pass for nobody. */
TEST(a_picture_queued_for_a_cancelled_request_is_dropped_by_the_encoder_call) {
    Fixture f;
    f.build();
    CHECK_OK(f.start());
    std::vector<std::shared_ptr<mm::Item>> it;
    const uint64_t a = submit_media(f, 160, { { 16, 64 } }, &it);
    REQUIRE(a != 0);
    CHECK(f.sch.step() == nullptr);
    CHECK(f.sch.encodes_pending());
    CHECK_OK(f.sch.cancel(a));
    CHECK_OK(f.sch.reap(a));
    it.clear();                                    /* the test's own references */
    std::vector<std::shared_ptr<mm::Item>> q;
    f.sch.take_encodes(&q);
    REQUIRE_EQ(q.size(), (size_t)1);
    CHECK_EQ(q[0].use_count(), 1);
    mm::EncodeGroups g;
    mm::group_encodes(&q, nullptr, &g);
    CHECK_EQ(g.dropped, 1);
    CHECK(g.lead.empty());
    CHECK(q.empty());
}

/* A picture queued before the hit was known -- the request was refused before its lookup, so all
 * its media went to the encoder while it waited -- leaves the queue once admission finds a hit
 * over it, and what a pass budget had encoded of it is dropped, instead of costing passes nobody
 * reads. */
TEST(a_picture_a_hit_turns_out_to_cover_leaves_the_encoder_queue) {
    Fixture f;
    f.build(4096, 64, 512, 4096, /*windowed=*/false, /*linear=*/false);
    f.cfg.busy_prefill_chunk = 0;
    CHECK_OK(f.start());
    f.pc.seed(160);
    REQUIRE(f.submit(660, 8) != 0);                /* 160 hit, then the step's 500 */
    std::vector<std::shared_ptr<mm::Item>> it;
    const uint64_t a = submit_media(f, 320, { { 16, 64 }, { 200, 40 } }, &it);
    REQUIRE(f.sch.step() != nullptr);
    CHECK_EQ((int)f.sch.find(a)->state, (int)ReqState::Waiting);
    std::vector<std::shared_ptr<mm::Item>> q;
    f.sch.take_encodes(&q);
    REQUIRE_EQ(q.size(), (size_t)2);
    f.commit_plain();
    /* A budget of passes finished the second picture and left the first after one of its two
     * segments, back in the queue. */
    it[1]->encoded = true;
    it[0]->n_seg = 2;
    it[0]->enc_next = 1;
    it[0]->embd = mm::Rows::alloc(8);
    std::vector<std::shared_ptr<mm::Item>> back = { it[0] };
    f.sch.return_encodes(&back);
    REQUIRE(f.sch.encodes_pending());
    REQUIRE(f.sch.step() != nullptr);
    CHECK_EQ((int)f.sch.find(a)->state, (int)ReqState::Running);
    CHECK_EQ(f.sch.find(a)->n_computed, 160);
    CHECK(!f.sch.encodes_pending());
    CHECK(!it[0]->queued);
    CHECK(!it[0]->encoded);
    CHECK_EQ(it[0]->enc_next, 0);
    CHECK(it[0]->embd.empty());
}

/* The builder reads no row of a picture a hit covers: a request resuming at 160 past a picture at
 * [16, 80) that was never encoded stages the rows of the one at [200, 240) at the tokens that take
 * them, in the trunk's pass and in the draft head's, which reads one token further on. Reaching
 * the first picture would fail the step (it has no rows). */
TEST(a_step_resuming_past_a_picture_stages_only_the_rows_it_reads) {
    Fixture f;
    f.build(4096, 64, 512, 4096, /*windowed=*/false, /*linear=*/false);
    f.prog.encoder.modalities = RAD_MM_IMAGE;
    f.prog.encoder.n_embd = 4;
    f.prog.encoder.patch_dim = 4;
    f.prog.encoder.merge = 1;
    f.prog.encoder.max_patches = 128;
    f.cfg.n_spec = 4;
    f.prog.drafter.kind  = RAD_DRAFT_SERIAL;
    f.prog.drafter.depth = 4;
    CHECK_OK(f.start());
    f.pc.seed(160);
    /* A picture of `rows` rows between its two markers, placed at `tok`. */
    auto picture = [](int32_t rows) {
        auto it = std::make_shared<mm::Item>();
        it->n_seg = 1;
        it->seg_rows = rows;
        it->expand.assign((size_t)rows + 2, 7);
        return it;
    };
    auto first = picture(62), second = picture(38);
    second->embd = mm::Rows::alloc(38 * 4);
    for (int64_t i = 0; i < 38 * 4; ++i) second->embd[(size_t)i] = (uint16_t)(500 + i);
    second->encoded = true;
    auto req = f.request(320, 4);
    req->media = std::make_shared<mm::PromptMedia>();
    req->media->items.push_back(mm::Placed{ first, 16 });
    req->media->items.push_back(mm::Placed{ second, 200 });
    const int32_t runs[2][3] = { { 17, 62, 0 }, { 201, 38, 1 } };   /* tok, n, item */
    for (const auto& rn : runs) {
        mm::RopeLayout::Run run;
        run.tok = rn[0]; run.n = rn[1]; run.w = rn[1]; run.base = rn[0]; run.item = rn[2];
        req->media->rope.runs.push_back(run);
    }
    const uint64_t a = f.add(std::move(req));
    REQUIRE(a != 0);

    /* Batch row q reads token first_tok + q + shift; the second picture's row r is at 201 + r. */
    auto check_pass = [&](const RadBatch* b, int64_t first_tok, int64_t shift) {
        int64_t want = 0;
        for (int64_t q = 0; q < b->n_tok; ++q) {
            const int64_t ti = first_tok + q + shift;
            if (ti < 201 || ti >= 239) continue;
            REQUIRE(want < b->n_mm_rows);
            CHECK_EQ(b->mm_rows[want], (int32_t)q);
            const uint16_t* e = static_cast<const uint16_t*>(b->mm_embd) + want * 4;
            CHECK_EQ((int)e[0], (int)(500 + (ti - 201) * 4));
            ++want;
        }
        CHECK_EQ(b->n_mm_rows, (int64_t)38);
        CHECK_EQ(want, (int64_t)38);
    };
    const RadBatch* b = f.sch.step();
    REQUIRE(b != nullptr);
    CHECK_EQ((int)f.sch.find(a)->state, (int)ReqState::Running);
    CHECK_EQ(b->ctx_lens[0], 160);
    REQUIRE_EQ(b->n_tok, (int64_t)160);
    check_pass(b, 160, 0);
    int rounds = 4;
    Scheduler::SerialRow rows[4];
    (void)f.sch.serial_begin(&rounds, rows, 4);
    const RadBatch* hb = f.sch.serial_batch(0, 1);
    REQUIRE(hb != nullptr);
    CHECK_EQ(hb->ctx_lens[0], 160);
    check_pass(hb, hb->ctx_lens[0], /*shift=*/1);
    f.sch.serial_end(0);
    CHECK(!first->encoded);
    CHECK(!first->queued);
    CHECK(!f.sch.encodes_pending());
}

/* ================================================================== preemption */
TEST(preemption_takes_the_lowest_priority_victim_and_requeues_it_to_the_front) {
    Fixture f;
    f.build(/*blocks=*/20, /*states=*/64);
    CHECK_OK(f.start());

    uint64_t a = f.submit(160, 64, /*priority=*/0);   /* arrives first, low priority */
    uint64_t b = f.submit(160, 64, /*priority=*/5);   /* arrives second, high priority */
    uint64_t c = f.submit(160, 64, /*priority=*/0);   /* stays waiting */
    CHECK(a && b && c);

    const RadBatch* s1 = f.sch.step();
    CHECK(s1 != nullptr);
    CHECK_EQ(s1->n_seq, 2);
    f.commit_plain();

    /* Both now decode at position 160, a block boundary: the next token needs a new block and
     * the pool has none. The victim must be A (lowest priority, and re-admitted last anyway),
     * not the head-of-line B. */
    const RadBatch* s2 = f.sch.step();
    CHECK(s2 != nullptr);
    CHECK_EQ(s2->n_seq, 1);

    CHECK_EQ((int)f.sch.find(a)->state, (int)ReqState::Preempted);
    CHECK_EQ((int)f.sch.find(b)->state, (int)ReqState::Running);
    CHECK_EQ(f.sch.find(a)->n_computed, 0);      /* preemption is by recompute */
    CHECK_EQ(f.sch.find(a)->state_slot, -1);

    /* Requeued to the front: it keeps its original arrival, so it sits ahead of C, which arrived
     * later at the same priority. */
    uint64_t q[8];
    int n = f.sch.queue_snapshot(q, 8);
    CHECK_EQ(n, 2);
    CHECK_EQ(q[0], a);
    CHECK_EQ(q[1], c);

    CHECK_EQ(f.sch.metrics().preemptions, 1);
    CHECK_EQ(f.sch.metrics().preempted_waiting, 1);
}

/* A preemption victim's computed prompt goes to the prefix cache, not the free list: the row that
 * needed room takes exactly its shortfall from it, and the victim, re-admitted the same step as
 * when its blocks were freed (they count as its room while only the cache holds them), resumes
 * from what stayed cached instead of from zero. Full attention, so a hit resumes at any block.
 * The fake cache keeps only what the preemption published (keep_published around it): what a
 * later close publishes, and the quarter trim, are the real cache's business. */
namespace {
struct PublishRun {
    int preempted_at = -1, readmitted_at = -1;
    int32_t resumed_at = -1;        /* the victim's n_cached at re-admission */
    int64_t published = -1;         /* the tokens its publication covered */
    int64_t evicted_at_preemption = -1;
    size_t  chain_left = 0;         /* blocks of its prompt still cached after that step */
    int64_t preemptions = 0;
    std::vector<int32_t> out_a, out_b;
};
PublishRun publish_run(bool keep, int32_t prompt_b) {
    PublishRun run;
    Fixture f;
    f.build(/*blocks=*/44, /*states=*/64, /*max_tok=*/512, /*max_ctx=*/4096, false,
            /*linear=*/false);
    f.pc.keep_published = keep;
    CHECK_OK(f.start());
    /* b is the later arrival, so the victim. */
    const uint64_t a = f.submit(320, 40), b = f.submit(prompt_b, 40);
    for (int k = 0; k < 300; ++k) {
        if (!f.sch.step()) break;
        const Request* rb = f.sch.find(b);
        if (run.preempted_at < 0 && rb->state == ReqState::Preempted) {
            run.preempted_at = k;
            run.evicted_at_preemption = f.pc.evicted;
            run.chain_left = f.pc.chains.empty() ? 0 : f.pc.chains.back().blocks.size();
            for (const FakePC::Published& p : f.pc.published)
                if (p.seq == b) run.published = p.n_tokens;
            f.pc.keep_published = false;
        }
        if (run.preempted_at >= 0 && run.readmitted_at < 0 && rb->state == ReqState::Running) {
            run.readmitted_at = k;
            run.resumed_at = (int32_t)rb->n_cached;
        }
        f.commit_plain();
        if (f.sch.find(a)->state == ReqState::Finished &&
            f.sch.find(b)->state == ReqState::Finished)
            break;
    }
    run.preemptions = f.sch.metrics().preemptions;
    run.out_a = f.sch.find(a)->output;
    run.out_b = f.sch.find(b)->output;
    return run;
}
}  /* namespace */

TEST(a_preemption_publishes_the_victims_prompt_and_evicts_only_the_shortfall) {
    for (const int32_t pb : { 320, 384 }) {
        const PublishRun r = publish_run(true, pb);
        CHECK_EQ(r.preemptions, 1ll);
        REQUIRE(r.preempted_at >= 0);
        /* Decoding (320), the prompt and not its output; mid-prompt (384, preempted on its
         * second chunk), the part computed. */
        CHECK_EQ(r.published, pb == 320 ? 320ll : 192ll);
        /* What the row that needed room was short of, a block or two, not a round of 256. */
        CHECK(r.evicted_at_preemption <= 2);
        CHECK_EQ(r.chain_left + (size_t)r.evicted_at_preemption, (size_t)(r.published / 16));
    }
}

/* A prefill chunk that preempts a decoder needs more than the decoder's output blocks: it takes
 * its shortfall from the decoder's published prompt, deepest blocks first, and the rest stays. */
TEST(a_prefill_that_preempts_takes_only_its_shortfall_from_the_victims_prompt) {
    Fixture f;
    f.build(/*blocks=*/44, /*states=*/64, /*max_tok=*/256, /*max_ctx=*/4096, false,
            /*linear=*/false);
    f.pc.keep_published = true;
    CHECK_OK(f.start());
    const uint64_t b = f.submit(320, 64, /*priority=*/0);
    for (int k = 0; k < 4 && f.sch.find(b)->output.empty(); ++k) {
        REQUIRE(f.sch.step() != nullptr);
        f.commit_plain();
    }
    REQUIRE(!f.sch.find(b)->output.empty());
    const uint64_t a = f.submit(640, 8, /*priority=*/1);     /* ahead of b in the running set */
    int64_t evicted = -1;
    size_t left = 0;
    for (int k = 0; k < 6 && evicted < 0; ++k) {
        REQUIRE(f.sch.step() != nullptr);
        if (f.sch.find(b)->state == ReqState::Preempted) {
            evicted = f.pc.evicted;
            left = f.pc.chains.empty() ? 0 : f.pc.chains.back().blocks.size();
            bool chunk = false;
            for (const StepEntry& e : f.sch.plan().e) chunk = chunk || (e.seq == a && e.is_prefill);
            CHECK(chunk);                                     /* the chunk ran */
        }
        f.commit_plain();
    }
    /* A's second chunk wants 15 blocks with 8 free and b's one output block freed: 6 short. */
    CHECK_EQ(evicted, 6ll);
    CHECK_EQ(left, (size_t)14);
}

/* The room a victim's published prompt is to its gate: with the pool held by the cache (the
 * victim's own chain, and the conversation of a request cancelled since), a victim whose blocks
 * went to the cache is re-admitted exactly when one whose blocks were freed would be, and resumes
 * from its chain. The gate's state-slot check (can_grow) does not undo the room it counted. */
TEST(a_victims_published_prompt_is_its_room_in_a_full_pool) {
    auto run = [](bool keep_victim, int32_t* resumed) {
        Fixture f;
        f.build(/*blocks=*/44, /*states=*/64, /*max_tok=*/512, /*max_ctx=*/4096, false,
                /*linear=*/false);
        f.pc.keep_published = keep_victim;
        CHECK_OK(f.start());
        const uint64_t a = f.submit(320, 400);
        auto rb = f.request(320, 40);
        for (int32_t& t : rb->prompt) t += 20000;        /* a text of its own */
        const uint64_t b = f.add(std::move(rb));
        for (int k = 0; k < 300 && f.sch.find(b)->state != ReqState::Preempted; ++k) {
            if (!f.sch.step()) return -1;
            f.commit_plain();
        }
        if (f.sch.find(b)->state != ReqState::Preempted) return -1;
        f.pc.keep_published = true;                      /* a's conversation stays cached */
        if (f.sch.cancel(a) < 0 || f.sch.reap(a) < 0) return -1;
        for (int k = 0; k < 4; ++k) {
            if (f.sch.step() && f.sch.find(b)->state == ReqState::Running) {
                *resumed = (int32_t)f.sch.find(b)->n_cached;
                return k;
            }
            if (f.sch.plan().e.size()) f.commit_plain();
        }
        return -2;
    };
    int32_t kept_at = -1, freed_at = -1;
    const int kept = run(true, &kept_at), freed = run(false, &freed_at);
    CHECK_EQ(freed, 0);
    CHECK_EQ(kept, freed);
    CHECK_EQ(freed_at, 0);
    CHECK(kept_at > 0);
}

TEST(a_preempted_request_resumes_from_the_prompt_it_published) {
    for (const int32_t pb : { 320, 384 }) {
        const PublishRun kept = publish_run(true, pb), freed = publish_run(false, pb);
        CHECK_EQ(freed.preemptions, 1ll);
        CHECK_EQ(kept.preempted_at, freed.preempted_at);
        CHECK_EQ(kept.readmitted_at, freed.readmitted_at);   /* its blocks counted as room */
        CHECK(kept.readmitted_at > kept.preempted_at);
        CHECK_EQ(freed.resumed_at, 0);
        /* Its whole kept chain, less the block holding the prompt's last token when the chain
         * covers the prompt (one token is left to compute). */
        const int32_t chain = (int32_t)kept.chain_left * 16;
        CHECK_EQ(kept.resumed_at, chain >= pb ? chain - 16 : chain);
        CHECK(kept.resumed_at > 0);
        CHECK(kept.out_a == freed.out_a);
        CHECK(kept.out_b == freed.out_b);
        CHECK_EQ(kept.out_b.size(), (size_t)40);
        if (!(kept.resumed_at > 0 && kept.readmitted_at == freed.readmitted_at))
            fprintf(stderr, "    prompt %d: kept preempted %d readmitted %d at %d (%lld evicted, "
                    "%zu left); freed %d / %d\n", pb, kept.preempted_at, kept.readmitted_at,
                    kept.resumed_at, (long long)kept.evicted_at_preemption, kept.chain_left,
                    freed.preempted_at, freed.readmitted_at);
    }
}

/* ================================================================== the step batch */
/* A PREEMPTED PREFILL WAITS FOR ROOM FOR THE WHOLE RECOMPUTE plus one block per running
 * sequence. Admitting it on a shortfall is what makes the prefill loop: the next decode takes
 * the block it just reserved, its next chunk is refused, and preempt_back() resets it again. */
TEST(a_preempted_prefill_waits_for_the_whole_prompt_and_running_headroom) {
    Fixture f;
    f.build(/*blocks=*/26, /*states=*/64);   /* 26 x 16 = 416 tokens */
    f.cfg.preempt_wait_ms = 60000;           /* old gate test: no fallback in its 80 steps */
    CHECK_OK(f.start());

    uint64_t a = f.submit(287, 64, /*priority=*/5);
    uint64_t b = f.submit(128, 64, /*priority=*/0);

    /* A takes 287 tokens (18 blocks), B 128 (8): the pool is full. */
    CHECK(f.sch.step() != nullptr);
    CHECK_EQ(f.sch.plan().e.size(), 2);
    f.commit_plain();

    /* B's next token needs a new block; it is the lowest-priority victim and is reset. */
    CHECK(f.sch.step() != nullptr);
    CHECK_EQ((int)f.sch.find(b)->state, (int)ReqState::Preempted);
    CHECK_EQ(f.sch.find(b)->n_computed, 0);
    CHECK_EQ(f.sch.metrics().preemptions, 1);
    f.commit_plain();

    /* One block the fake pool has free and no sequence holds: the victim's own blocks plus one.
     * The gate still wants one block of headroom beside the running A. */
    f.kv.total[0] += 1;
    f.kv.refcnt[0].push_back(0);
    f.kv.freelist[0].push_back(26);

    /* B stays in the queue while A runs; it must not be admitted into a pool that has no room
     * for its whole prompt plus A's next block. */
    uint64_t q[8];
    CHECK_EQ(f.sch.queue_snapshot(q, 8), 1);
    CHECK_EQ(q[0], b);
    CHECK_EQ((int)f.sch.find(b)->state, (int)ReqState::Preempted);

    for (int i = 0; i < 80 && f.sch.find(a)->state != ReqState::Finished; ++i) {
        CHECK(f.sch.step() != nullptr);
        CHECK_EQ((int)f.sch.find(b)->state, (int)ReqState::Preempted);
        CHECK_EQ(f.sch.find(b)->n_computed, 0);
        f.commit_plain();
    }
    CHECK_EQ((int)f.sch.find(a)->state, (int)ReqState::Finished);

    /* A's blocks are back; B can now prefill its whole prompt. */
    CHECK(f.sch.step() != nullptr);
    CHECK_EQ((int)f.sch.find(b)->state, (int)ReqState::Running);
    CHECK_EQ(f.sch.find(b)->n_computed, 0);
    CHECK_EQ(f.sch.metrics().preemptions, 1);
    f.commit_plain();
}

/* The whole-recompute predicate counts blocks the cache can lend back, not entries it already
 * holds. With nothing running, the old gate never entered its victim loop, so a pool filled by
 * finished conversations kept an overdue preempted request in Preempted forever -- the daily's
 * "deadlocked at preempted" incident. The overdue pass reclaims cache entries before judging fit. */
TEST(a_preempted_prefill_reclaims_cache_blocks_with_no_running_request) {
    Fixture f;
    f.build(/*blocks=*/26, /*states=*/64);   /* 26 x 16 = 416 tokens */
    f.cfg.preempt_wait_ms = 0;
    f.cfg.max_seqs = 3;
    CHECK_OK(f.start());

    const uint64_t b = f.submit(287, 64, /*priority=*/0);
    const uint64_t a = f.submit(128, 64, /*priority=*/5);

    /* Both prompts fill the pool; B's next token is refused and B is preempted. */
    REQUIRE(f.sch.step() != nullptr);
    CHECK_EQ(f.sch.plan().e.size(), (size_t)2);
    f.commit_plain();
    REQUIRE(f.sch.step() != nullptr);
    CHECK_EQ((int)f.sch.find(b)->state, (int)ReqState::Preempted);
    CHECK_EQ((int)f.sch.find(a)->state, (int)ReqState::Running);
    f.commit_plain();

    /* Nothing runs after A goes: B is the only sequence, at zero, overdue. Put the pool's free
     * blocks in the cache so B's whole recompute no longer fits the free list alone. */
    CHECK_OK(f.sch.cancel(a));
    CHECK_OK(f.sch.reap(a));
    f.pc.evict_frees = true;
    f.pc.evict_grant = 1 << 20;
    f.pc.seed(160);                          /* 10 blocks cached, 16 left free */

    REQUIRE(f.sch.step() != nullptr);
    CHECK_EQ((int)f.sch.find(b)->state, (int)ReqState::Running);
    CHECK(f.pc.evict_calls > 0);
    CHECK_EQ(f.sch.metrics().preempted_waiting, 0);
    f.commit_plain();
}

/* A leaked state slot (held by nobody, missing from the free list) used to make can_grow false
 * forever once nothing was running. The overdue pass puts the slot back and admits. */
TEST(an_idle_overdue_prefill_reclaims_a_leaked_state_slot) {
    Fixture f;
    f.build(/*blocks=*/26, /*states=*/4);
    f.cfg.preempt_wait_ms = 0;
    f.cfg.max_seqs = 2;
    CHECK_OK(f.start());

    const uint64_t b = f.submit(287, 64, /*priority=*/0);
    const uint64_t a = f.submit(128, 64, /*priority=*/5);
    REQUIRE(f.sch.step() != nullptr);
    f.commit_plain();
    REQUIRE(f.sch.step() != nullptr);
    CHECK_EQ((int)f.sch.find(b)->state, (int)ReqState::Preempted);
    f.commit_plain();
    CHECK_OK(f.sch.cancel(a));
    CHECK_OK(f.sch.reap(a));

    for (size_t i = 0; i < f.kv.gs.size(); ++i)
        if (!f.kv.geom.g[i].paged) f.kv.state_free[i].clear();

    REQUIRE(f.sch.step() != nullptr);
    CHECK_EQ((int)f.sch.find(b)->state, (int)ReqState::Running);
    CHECK_EQ(f.sch.metrics().preempted_waiting, 0);
    f.commit_plain();
}

/* can_grow on an id the manager has forgotten is false. That must not park an idle engine:
 * admit adds the sequence. */
TEST(an_idle_overdue_prefill_is_admitted_when_its_kv_sequence_is_gone) {
    Fixture f;
    f.build(/*blocks=*/26, /*states=*/4);
    f.cfg.preempt_wait_ms = 0;
    f.cfg.max_seqs = 2;
    CHECK_OK(f.start());

    const uint64_t b = f.submit(287, 64, /*priority=*/0);
    const uint64_t a = f.submit(128, 64, /*priority=*/5);
    REQUIRE(f.sch.step() != nullptr);
    f.commit_plain();
    REQUIRE(f.sch.step() != nullptr);
    CHECK_EQ((int)f.sch.find(b)->state, (int)ReqState::Preempted);
    f.commit_plain();
    CHECK_OK(f.sch.cancel(a));
    CHECK_OK(f.sch.reap(a));
    f.kv.seqs.erase(b);

    REQUIRE(f.sch.step() != nullptr);
    CHECK_EQ((int)f.sch.find(b)->state, (int)ReqState::Running);
    CHECK(f.kv.has_sequence(b));
    f.commit_plain();
}

/* Two prefills that cannot both stay up. Resetting the higher-priority one so the lower one can
 * start just swaps who is at zero, and the higher one is admitted again. The higher one must
 * finish its prompt and keep it. */
TEST(a_preempted_prefill_does_not_reset_a_higher_priority_prefill) {
    Fixture f;
    f.build(/*blocks=*/18, /*states=*/64, /*max_tok=*/256);
    f.cfg.checkpoint_interval = 64;
    f.cfg.preempt_wait_ms = 0;
    f.cfg.max_seqs = 2;
    CHECK_OK(f.start());
    f.pc.evict_frees = true;
    f.pc.evict_grant = 6;
    f.pc.seed(96);

    const uint64_t a = f.submit(192, 16, /*priority=*/5);
    const uint64_t b = f.submit(128, 16, /*priority=*/0);

    int64_t a_peak = 0;
    bool a_reset = false;
    for (int i = 0; i < 8; ++i) {
        if (!f.sch.step()) break;
        f.commit_plain();
        const Request* ra = f.sch.find(a);
        if (!ra) continue;
        if (ra->n_computed < a_peak) a_reset = true;
        if (ra->n_computed > a_peak) a_peak = ra->n_computed;
    }
    CHECK(!a_reset);
    CHECK(a_peak >= 192);
    CHECK_EQ((int)f.sch.find(a)->state, (int)ReqState::Running);
    CHECK_EQ((int)f.sch.find(b)->state, (int)ReqState::Preempted);
}

/* Every program carries a sentinel KV group at index 0: decl.kind 0 (RAD_KV_FULL), block size 1, no
 * layers, and the manager's plan for it pages nothing, so it holds no blocks. The gate must not ask
 * that group for the prompt's blocks: it has none to give, and the preempted request would wait
 * for ever (engine_e2e_test's preemption case hung on it, with nothing left running). Here the
 * group is appended, not at index 0, so the fixture's bindings stay where they are. */
TEST(a_preempted_prefill_ignores_a_kv_group_that_holds_no_blocks) {
    Fixture f;
    f.build(/*blocks=*/26, /*states=*/64);   /* 26 x 16 = 416 tokens */
    KVGroupInfo none;                        /* as the sentinel: kind 0, no block size, no layers */
    none.name = "none";
    f.prog.kv_groups.push_back(none);
    f.kv.setup(f.prog.kv_groups, f.cfg.max_ctx, 26, 64);
    const size_t ng = f.prog.kv_groups.size() - 1;
    f.kv.geom.g[ng].paged = false;           /* the manager pages nothing there ... */
    f.kv.total[ng] = 0;                      /* ... and owns no block of it */
    f.kv.freelist[ng].clear();
    f.kv.refcnt[ng].clear();
    for (int k = 63; k >= 0; --k) f.kv.state_free[ng].push_back(k);
    f.cfg.preempt_wait_ms = 60000;
    CHECK_OK(f.start());

    uint64_t a = f.submit(287, 64, /*priority=*/5);
    uint64_t b = f.submit(128, 64, /*priority=*/0);
    CHECK(f.sch.step() != nullptr);
    CHECK_EQ(f.sch.plan().e.size(), 2);
    f.commit_plain();
    CHECK(f.sch.step() != nullptr);                /* B's next block: B is preempted */
    CHECK_EQ((int)f.sch.find(b)->state, (int)ReqState::Preempted);
    f.commit_plain();

    for (int i = 0; i < 80 && f.sch.find(a)->state != ReqState::Finished; ++i) {
        CHECK(f.sch.step() != nullptr);
        f.commit_plain();
    }
    CHECK_EQ((int)f.sch.find(a)->state, (int)ReqState::Finished);

    /* A's blocks are back and nothing runs: B prefills its whole prompt again. */
    CHECK(f.sch.step() != nullptr);
    CHECK_EQ((int)f.sch.find(b)->state, (int)ReqState::Running);
    f.commit_plain();
}

/* The gate's wait is bounded: after --preempt-wait-ms an overdue preempted prefill gets room by

 * preempting the lowest-priority running request before the step is planned, so it cannot queue
 * forever behind a long decode (the 710 s stall in the daily's log). */
TEST(a_preempted_prefill_falls_back_to_a_running_victim_after_the_wait) {
    Fixture f;
    f.build(/*blocks=*/26, /*states=*/64);   /* 26 x 16 = 416 tokens */
    f.cfg.preempt_wait_ms = 0;               /* fallback on the next step */
    CHECK_OK(f.start());

    uint64_t a = f.submit(287, 64, /*priority=*/5);
    uint64_t b = f.submit(128, 64, /*priority=*/0);

    /* A and B fill the pool; B's next token needs a block and B is the victim. */
    CHECK(f.sch.step() != nullptr);
    CHECK_EQ(f.sch.plan().e.size(), 2);
    f.commit_plain();
    CHECK(f.sch.step() != nullptr);
    CHECK_EQ((int)f.sch.find(b)->state, (int)ReqState::Preempted);
    f.commit_plain();

    /* B is the lower priority. Making room for it by resetting A just swaps who is at zero, and
     * A is re-admitted at once. B stays queued; A keeps what it has built. */
    CHECK(f.sch.step() != nullptr);
    CHECK_EQ((int)f.sch.find(b)->state, (int)ReqState::Preempted);
    CHECK_EQ((int)f.sch.find(a)->state, (int)ReqState::Running);
    CHECK_EQ(f.sch.metrics().preemptions, 1);
    CHECK(f.sch.find(a)->n_computed > 0);
    f.commit_plain();
}

/* A lower-priority overdue prefill may stay queued while a higher-priority runner keeps its
 * blocks. Forcing that runner off just swaps who is at zero. The priority-5 request must not be
 * the one left in Preempted while someone else still runs. */
TEST(overdue_preempted_prefills_keep_forcing_until_one_fits) {
    Fixture f;
    f.build(/*blocks=*/20, /*states=*/64);   /* 20 x 16 = 320 tokens */
    f.cfg.preempt_wait_ms = 0;
    f.cfg.max_seqs = 3;
    CHECK_OK(f.start());

    uint64_t a = f.submit(160, 16, /*priority=*/5);
    uint64_t b = f.submit(80, 16, /*priority=*/3);
    uint64_t c = f.submit(48, 16, /*priority=*/0);
    CHECK(f.sch.step() != nullptr);
    f.commit_plain();

    /* Fill until the pool refuses someone. Then the overdue path must not leave every preempted
     * request waiting while a runner keeps the blocks. */
    for (int i = 0; i < 8; ++i) {
        if (!f.sch.step()) break;
        f.commit_plain();
    }
    const Request* ra = f.sch.find(a);
    CHECK(ra);
    CHECK(ra->state != ReqState::Preempted || f.sch.metrics().running == 0);
    CHECK(f.sch.metrics().running + f.sch.metrics().preempted_waiting > 0);
    (void)b; (void)c;
}

TEST(a_mixed_step_has_the_right_boundaries_and_slot_mapping) {
    Fixture f;
    f.build();
    CHECK_OK(f.start());

    uint64_t a = f.submit(100, 64);
    CHECK(a);
    const RadBatch* s1 = f.sch.step();
    CHECK(s1 != nullptr);
    CHECK_EQ(s1->n_tok, 100);
    f.commit_plain(4242);

    /* A is decoding at position 100; B arrives and prefills 64 tokens in the same step. */
    uint64_t b = f.submit(64, 64);
    CHECK(b);
    const RadBatch* s2 = f.sch.step();
    CHECK(s2 != nullptr);
    CHECK_EQ(s2->phase, RAD_PHASE_MIXED);
    CHECK_EQ(s2->n_seq, 2);
    CHECK_EQ(s2->n_tok, 65);

    CHECK_EQ(s2->cu_seqlens[0], 0);
    CHECK_EQ(s2->cu_seqlens[1], 1);
    CHECK_EQ(s2->cu_seqlens[2], 65);
    CHECK_EQ(s2->q_lens[0], 1);
    CHECK_EQ(s2->q_lens[1], 64);
    CHECK_EQ(s2->ctx_lens[0], 100);
    CHECK_EQ(s2->ctx_lens[1], 0);
    CHECK_EQ(s2->max_q_len, 64);
    /* A ceiling on a coarse grid, not the exact longest context: 100 rounds up to the 1024-token
     * floor, so the step's arguments stay put while the context grows under it. */
    CHECK_EQ(s2->max_ctx_len, 1024);

    /* The decode row feeds the token that was sampled last step, not a prompt token. */
    CHECK_EQ(s2->token_ids[0], 4242);
    CHECK_EQ(s2->positions[0], 100);
    CHECK_EQ(s2->token_ids[1], 1000);
    CHECK_EQ(s2->positions[1], 0);

    /* Slot mapping for the paged group: block id times block size plus the offset in the block.
     * Position 100 is block 6, offset 4. */
    const RadKVGroupBatch& g0 = s2->kv[0];
    CHECK_EQ(g0.block_size, 16);
    const std::vector<int32_t>& bta = f.kv.block_table(a, 0);
    const std::vector<int32_t>& btb = f.kv.block_table(b, 0);
    CHECK_EQ(g0.slot_mapping[0], bta[6] * 16 + 4);
    /* B's first prefill token is the first slot of its first block. */
    CHECK_EQ(g0.slot_mapping[1], btb[0] * 16);
    /* Block tables are one row per sequence, pitched from the step's context bound: 1024 tokens
     * plus the longest query (64) and the draft lookahead (2) is 1090 tokens, 69 blocks of 16,
     * rounded up to the bound's 64-block grid: 128. Columns past a row's own blocks read -1. */
    CHECK_EQ(g0.block_table_pitch, 128);
    CHECK_EQ(g0.block_table[0], bta[0]);
    CHECK_EQ(g0.block_table[6], bta[6]);
    CHECK_EQ(g0.block_table[7], -1);
    CHECK_EQ(g0.block_table[128], btb[0]);
    CHECK_EQ(g0.seqused[0], 101);
    CHECK_EQ(g0.seqused[1], 64);

    /* The linear group is per sequence, not per token: every token of a sequence maps to its one
     * state instance, and the block table row is that slot. */
    const RadKVGroupBatch& g1 = s2->kv[1];
    CHECK_EQ(g1.slot_mapping[0], f.kv.state_slot(a, 1));
    CHECK_EQ(g1.slot_mapping[1], f.kv.state_slot(b, 1));
    CHECK_EQ(g1.state_index[0], f.kv.state_slot(a, 1));
    CHECK(f.kv.state_slot(a, 1) >= 0);
}

TEST(derived_metadata_is_computed_once_per_step_into_the_arena) {
    Fixture f;
    f.build();
    CHECK_OK(f.start());

    f.submit(100, 64);
    CHECK(f.sch.step() != nullptr);
    f.commit_plain();
    f.submit(64, 64);
    const RadBatch* b = f.sch.step();
    CHECK(b != nullptr);

    const int32_t* ss = f.derived("seq_start");
    CHECK(ss != nullptr);
    CHECK_EQ(ss[0], 0);
    CHECK_EQ(ss[1], 1);
    CHECK_EQ(ss[2], 65);

    /* Chunk bounds never cross a sequence and split on absolute multiples of the chunk length.
     * The decode row spans 100..100 and the prefill row 0..63, so neither crosses 64: one chunk
     * each, boundaries at 0, 1, 65. */
    const int32_t* cb = f.derived("chunk_bounds");
    CHECK(cb != nullptr);
    CHECK_EQ(cb[0], 0);
    CHECK_EQ(cb[1], 1);
    CHECK_EQ(cb[2], 65);

    /* The conv index is the state slot's base in a rolling window of width-1 + num_spec + 1 = 4,
     * plus the cursor the accepted count moves. */
    const int32_t* ci = f.derived("conv_idx");
    CHECK(ci != nullptr);
    const StepPlan& p = f.sch.plan();
    int32_t cslot = f.kv.state_slot(p.e[0].seq, 2);   /* group 2 is the conv group */
    CHECK(cslot >= 0);
    CHECK_EQ(ci[0], cslot * 4 + (p.e[0].conv_cursor % 4));
}

/* RadBatch::lora_slot: every row of a sequence carries its request's runtime LoRA slot, -1 for a
 * base request, in the step's row order (decode rows first). A step with no adapter row carries
 * none, so the core issues no adapter op on it. */
TEST(the_step_batch_carries_each_rows_adapter_slot) {
    Fixture f;
    f.build();
    f.cfg.lora.max_loras = 2;
    CHECK_OK(f.start());

    f.submit(16, 1);
    const RadBatch* base = f.sch.step();
    CHECK(base != nullptr);
    CHECK_EQ(base->n_tok, (int64_t)16);
    CHECK(base->lora_slot == nullptr);
    f.commit_plain();

    auto r = f.request(100, 64);
    r->lora_slot = 1;
    r->lora_uid = 7;
    CHECK(f.add(std::move(r)) != 0);
    const RadBatch* b = f.sch.step();
    CHECK(b != nullptr);
    CHECK(b->lora_slot != nullptr);
    CHECK_EQ(b->n_tok, (int64_t)100);
    for (int64_t i = 0; i < b->n_tok; ++i) CHECK_EQ(b->lora_slot[i], 1);
    f.commit_plain();

    f.submit(64, 64);
    b = f.sch.step();
    CHECK(b != nullptr);
    CHECK_EQ(b->n_tok, (int64_t)65);
    CHECK_EQ(b->lora_slot[0], 1);                          /* the adapter request's decode row */
    for (int64_t i = 1; i < 65; ++i) CHECK_EQ(b->lora_slot[i], -1);   /* the base prefill */
}

/* The slots a step's rows name (Scheduler::step_lora_slots: bit s for slot s), which the engine
 * hands every rank for the opt-in idle-pool skip (Ctx::set_lora_slots). Base rows name none, and
 * 0 leaves every pool on; each adapter in a mixed step sets its own bit once, whatever its row
 * count; a slot past bit 63 stands for itself and every other, so every bit; a batch the
 * scheduler did not build is no step of any adapter. */
TEST(a_step_names_the_adapter_slots_its_rows_run) {
    Fixture f;
    f.build(/*blocks=*/4096, /*states=*/64);
    f.cfg.lora.max_loras = 70;
    CHECK_OK(f.start());
    auto with_slot = [&](int n_prompt, int slot) {
        auto r = f.request(n_prompt, 64);
        r->lora_slot = slot;
        r->lora_uid = 100 + (uint64_t)slot;
        return f.add(std::move(r));
    };

    f.submit(16, 64);                                      /* a base request */
    const RadBatch* b = f.sch.step();
    REQUIRE(b != nullptr);
    CHECK(b->lora_slot == nullptr);
    CHECK_EQ(f.sch.step_lora_slots(b), (uint64_t)0);
    f.commit_plain();

    /* The base request decodes beside two adapters' prefills. */
    REQUIRE(with_slot(24, 1) != 0);
    REQUIRE(with_slot(24, 3) != 0);
    b = f.sch.step();
    REQUIRE(b != nullptr);
    REQUIRE(b->lora_slot != nullptr);
    CHECK_EQ(f.sch.step_lora_slots(b), ((uint64_t)1 << 1) | ((uint64_t)1 << 3));
    f.commit_plain();

    /* The next step has the others decoding and a slot-65 prefill: every bit. */
    REQUIRE(with_slot(20, 65) != 0);
    b = f.sch.step();
    REQUIRE(b != nullptr);
    CHECK_EQ(f.sch.step_lora_slots(b), ~(uint64_t)0);

    RadBatch other{};
    CHECK_EQ(f.sch.step_lora_slots(&other), (uint64_t)0);
    CHECK_EQ(f.sch.step_lora_slots(nullptr), (uint64_t)0);
}

/* A draft pass carries no slot array, adapter rows or not: the core issues no adapter op on one
 * (the trunk verifies its proposals with the adapter), and the array would only make the same
 * drafter pass a second pass key (Ctx::pass_key reads the pointer) on steps with an adapter row. */
TEST(a_draft_pass_carries_no_adapter_slot) {
    Fixture f;
    f.build(/*blocks=*/4096, /*states=*/64);
    f.cfg.n_spec = 4;
    f.cfg.lora.max_loras = 2;
    CHECK_OK(f.start());

    auto r = f.request(160, 64);
    r->lora_slot = 1;
    r->lora_uid = 7;
    const uint64_t a = f.add(std::move(r));
    REQUIRE(a != 0);
    CHECK(f.sch.step() != nullptr);
    f.commit_plain(11);
    int32_t draft[4] = { 21, 22, 23, 24 };
    CHECK_OK(f.sch.set_draft(a, draft, 4));
    const RadBatch* b = f.sch.step();
    REQUIRE(b != nullptr);
    REQUIRE(b->lora_slot != nullptr);                        /* the trunk runs the adapter */
    for (int64_t i = 0; i < b->n_tok; ++i) CHECK_EQ(b->lora_slot[i], 1);
    CHECK_EQ(f.sch.step_lora_slots(b), (uint64_t)1 << 1);

    int rounds = 4;
    Scheduler::SerialRow rows[4];
    CHECK_EQ(f.sch.serial_begin(&rounds, rows, 4), 1);
    const RadBatch* hb = f.sch.serial_batch(0, 1);
    REQUIRE(hb != nullptr);
    CHECK(hb->draft_pass < 0);
    CHECK(hb->lora_slot == nullptr);
    CHECK_EQ(f.sch.step_lora_slots(hb), (uint64_t)0);        /* and names no slot */
    const RadBatch* r2 = f.sch.serial_batch(2, 1);
    REQUIRE(r2 != nullptr);
    CHECK(r2->lora_slot == nullptr);
    CHECK_EQ(f.sch.step_lora_slots(r2), (uint64_t)0);
    f.sch.serial_end(2);
}

/* With no adapters served the field is null and the step slab is byte for byte what it was before
 * the field existed: the slot array is the only thing adapters add to it. */
TEST(no_adapters_no_slot_array) {
    Fixture f;
    f.build();
    CHECK_OK(f.start());
    f.submit(32, 8);
    const RadBatch* b = f.sch.step();
    CHECK(b != nullptr);
    CHECK(b->lora_slot == nullptr);

    Config on = f.cfg;
    on.lora.max_loras = 2;
    const int64_t off_bytes = BatchBuilder::device_bytes(f.prog, f.cfg, f.kv.geom);
    const int64_t on_bytes  = BatchBuilder::device_bytes(f.prog, on, f.kv.geom);
    CHECK(off_bytes > 0);
    CHECK_EQ(on_bytes - off_bytes, (f.cfg.max_tok * 4 + 255) / 256 * 256);
}

TEST(state_chunk_bounds_split_a_long_prefill_at_absolute_multiples) {
    DeriveInput in;
    StepPlan plan;
    int32_t cu[2] = { 0, 200 };
    std::vector<int32_t> pos(200);
    for (int i = 0; i < 200; ++i) pos[(size_t)i] = 100 + i;   /* starts mid-chunk on purpose */
    in.plan = &plan;
    in.cu_seqlens = cu;
    in.positions = pos.data();
    in.n_tok = 200;
    in.n_seq = 1;
    in.state_chunk = 64;

    int idx = derive_index("state_chunk_bounds");
    CHECK(idx >= 0);
    int32_t out[16];
    int64_t n = 0;
    CHECK_OK(derive_row(idx)->fn(in, out, 16, &n));
    /* Absolute 128, 192, 256 fall inside [100, 300): local 28, 92, 156, then the tail. */
    CHECK_EQ(n, 5);
    CHECK_EQ(out[0], 0);
    CHECK_EQ(out[1], 28);
    CHECK_EQ(out[2], 92);
    CHECK_EQ(out[3], 156);
    CHECK_EQ(out[4], 200);

    CHECK_EQ(derive_index("no_such_derivation"), -1);
}

/* ================================================================== cancellation */
TEST(cancellation_frees_blocks_immediately) {
    Fixture f;
    f.build(/*blocks=*/20, /*states=*/64);
    CHECK_OK(f.start());

    int64_t before = f.kv.free_blocks(0);
    uint64_t a = f.submit(160, 64);
    CHECK(f.sch.step() != nullptr);
    CHECK_EQ(f.kv.free_blocks(0), before - 10);
    f.commit_plain();

    /* Freed now, not at completion or at the next step: a cancelled request that kept its pool
     * share until it would have finished would shrink the pool under exactly the load that
     * produces cancellations. */
    CHECK_OK(f.sch.cancel(a));
    CHECK_EQ(f.kv.free_blocks(0), before);
    CHECK_EQ((int)f.sch.find(a)->state, (int)ReqState::Cancelled);
    CHECK_EQ(f.sch.metrics().running, 0);
    CHECK_EQ(f.sch.metrics().cancelled, 1);
    CHECK_OK(f.sch.reap(a));

    /* The one exception is a step still on the device, and it defers by one step, not one
     * request: releasing a block a running kernel is writing hands it to a new sequence
     * mid-step, which shows up as a quality problem rather than a crash. */
    uint64_t b = f.submit(160, 64);
    CHECK(f.sch.step() != nullptr);
    CHECK_EQ(f.kv.free_blocks(0), before - 10);
    CHECK_OK(f.sch.cancel(b));
    CHECK_EQ((int)f.sch.find(b)->state, (int)ReqState::Cancelled);
    CHECK_EQ(f.sch.metrics().running, 0);          /* out of the running set at once */
    CHECK_EQ(f.kv.free_blocks(0), before - 10);    /* but the blocks are still the device's */
    f.commit_plain();
    CHECK_EQ(f.kv.free_blocks(0), before);
    /* The commit must not append the token the step sampled for a request cancelled while that
     * step was running. */
    CHECK_EQ((int)f.sch.find(b)->output.size(), 0);
    CHECK_EQ((int)f.sch.find(b)->state, (int)ReqState::Cancelled);
}

/* A release of a conversation with a request of it in flight is refused, whether that request
 * is queued or running: the cache would skip its blocks as live and the request's close would
 * publish the whole chain again, so the client would have been told of a release that did not
 * happen. Once the request is gone the release reaches the cache with what the client asked. */
TEST(a_session_release_waits_for_the_conversations_own_request) {
    Fixture f;
    f.build(/*blocks=*/40, /*states=*/64);
    CHECK_OK(f.start());

    auto r = f.request(160, 64);
    r->session_label = "chat-7";
    const uint64_t a = f.add(std::move(r));
    CHECK(a != 0);

    SessionRelease out;
    /* Queued, not yet admitted. */
    CHECK_EQ(f.sch.release_session("chat-7", 0, 0, &out), RAD_E_STATE);
    CHECK_EQ(f.sch.release_session("", a, 0, &out), RAD_E_STATE);
    CHECK_EQ(f.pc.released_calls.size(), 0u);

    /* Running. */
    CHECK(f.sch.step() != nullptr);
    f.commit_plain();
    CHECK_EQ(f.sch.release_session("chat-7", 0, 32, &out), RAD_E_STATE);
    /* Another conversation is not in its way. */
    CHECK_OK(f.sch.release_session("chat-8", 0, 0, &out));
    REQUIRE_EQ(f.pc.released_calls.size(), 1u);
    CHECK(f.pc.released_calls[0].label == "chat-8");

    /* Finished: the release goes through with label, id and the kept prefix as given. */
    CHECK_OK(f.sch.cancel(a));
    CHECK_OK(f.sch.reap(a));
    CHECK_OK(f.sch.release_session("chat-7", 0, 48, &out));
    REQUIRE_EQ(f.pc.released_calls.size(), 2u);
    CHECK(f.pc.released_calls[1].label == "chat-7");
    CHECK_EQ(f.pc.released_calls[1].keep_tokens, 48ll);
    CHECK_EQ(out.entries, 5ll);

    /* Nothing named is a bad request, not a cache call. */
    CHECK_EQ(f.sch.release_session("", 0, 0, &out), RAD_E_INVAL);
    CHECK_EQ(f.pc.released_calls.size(), 2u);
}

/* A reap while the step is still on the device. Common: the server reaps as soon as a sink
 * finishes, and cancelling finishes it, so every mid-decode disconnect lands here. Releasing the
 * Request now would destroy it under commit(); returning its slot now would let a newly admitted
 * request take the entry and receive another client's sampled token. */
TEST(a_reap_during_the_open_step_is_deferred_to_commit) {
    Fixture f;
    f.build(/*blocks=*/20, /*states=*/64);
    CHECK_OK(f.start());

    const int64_t before = f.kv.free_blocks(0);
    uint64_t a = f.submit(160, 64);
    CHECK(f.sch.step() != nullptr);
    CHECK_EQ(f.kv.free_blocks(0), before - 10);

    /* What Server::cancel_all and Server::retire do back to back on a disconnect. */
    CHECK_OK(f.sch.cancel(a));
    CHECK_OK(f.sch.reap(a));

    /* The Request and its slot outlive the reap by exactly one commit: neither the id nor the
     * blocks are released while a StepEntry still points at them. */
    CHECK(f.sch.find(a) != nullptr);
    CHECK_EQ((int)f.sch.find(a)->state, (int)ReqState::Cancelled);
    CHECK_EQ(f.kv.free_blocks(0), before - 10);

    /* A request admitted in that window must not be given the slot the open step is holding. */
    uint64_t b = f.submit(160, 64);
    CHECK(f.sch.find(b) != nullptr);

    f.commit_plain();
    CHECK(f.sch.find(a) == nullptr);              /* released now, and exactly once */
    CHECK_EQ(f.kv.free_blocks(0), before);

    /* The request admitted in the window is untouched by the commit that reaped the other. */
    CHECK(f.sch.find(b) != nullptr);
    CHECK_EQ((int)f.sch.find(b)->output.size(), 0);
    CHECK(f.sch.step() != nullptr);
    CHECK_EQ(f.kv.free_blocks(0), before - 10);
    f.commit_plain();
    CHECK(f.sch.find(b) != nullptr);
    CHECK_OK(f.sch.cancel(b));
    CHECK_OK(f.sch.reap(b));
    CHECK_EQ(f.kv.free_blocks(0), before);
}

/* ============================================ a block drafter's own cache across a prefix hit */
TEST(a_prefix_hit_does_not_stop_a_full_attention_drafter) {
    Fixture f;
    f.build();
    f.cfg.n_spec = 7;                 /* copied into the scheduler at init, so it goes first */
    CHECK_OK(f.start());

    /* A real hit, both halves: the attention blocks and the linear checkpoint must reach the same
     * depth, or the scheduler recomputes from 0, ctx_len is 0 and the test passes vacuously. */
    f.pc.seed(256);
    f.pc.lin = 256;
    f.pc.src = 3;

    uint64_t a = f.submit(272, 64);
    CHECK(f.sch.step() != nullptr);                    /* recomputes 0..256 off the checkpoint */
    CHECK_EQ(f.sch.find(a)->n_computed, 256);
    f.commit_plain();
    CHECK(f.sch.step() != nullptr);                    /* 256..272, and this one yields a token */
    CHECK_EQ(f.sch.find(a)->n_computed, 272);
    /* Non-zero is the point: this is the floor the guard would take after a hit. */
    CHECK(f.sch.plan().e[0].ctx_len > 0);
    f.commit_plain(11);

    /* Window 0 is a drafter attending over its whole history, so it can never wait for the window
     * to slide past the hit. Every paged group here is prefix-cached, so the adopted blocks were
     * written by the previous sequence's own context pass: no hole, floor 0. A windowed drafter
     * whose group the cache skips is the draft-refill cases below. */
    Scheduler::BlockRow rows[4];
    CHECK_EQ(f.sch.block_begin(/*block=*/8, /*depth=*/7, /*window=*/0, /*mask=*/99, rows, 4), 1);
    CHECK_EQ((int)rows[0].seq, (int)a);
}

/* ====================================== a prefix hit and a windowed block drafter (draft refill)
 * The drafter's own windowed KV group is not prefix-cached, so a hit leaves it without K and V for
 * the cached tokens. The scheduler ends such a hit one drafter window before the prompt's end, at
 * a checkpoint, so the recompute covers the window and the drafter drafts from the first decode. */
namespace {
struct RefillRun {
    int64_t n_after_first = 0;     /* n_computed after the admitting step */
    int rows = -1;                 /* drafting rows block_begin offers at the first decode step */
    SchedMetrics m;
};
RefillRun refill_run(int n_prompt, int32_t seeded, int64_t ckpt_lo = 0) {
    Fixture f;
    f.build(/*blocks=*/4096, /*states=*/64, /*max_tok=*/512, /*max_ctx=*/8192);
    f.cfg.n_spec = 7;
    f.prog.drafter.kind = RAD_DRAFT_BLOCK;
    f.prog.drafter.window = 512;
    KVGroupInfo w;                 /* the drafter's own group: paged, windowed, not prefix-cached,
                                    * unbound. The trunk clamp reads bound trunk layers only
                                    * (scheduler.h, hit_holes_trunk_), so it leaves this hole to
                                    * the refill. */
    w.name = "draft";
    w.decl.kind = RAD_KV_WINDOW;
    w.decl.window = 512;
    w.block_size = 16;
    f.prog.kv_groups.push_back(w);
    f.kv.setup(f.prog.kv_groups, f.cfg.max_ctx, 4096, 64);
    f.pc.groups = { 0 };
    f.pc.ckpt_lo = ckpt_lo;
    CHECK_OK(f.start());
    if (seeded > 0) { f.pc.seed(seeded); f.pc.lin = seeded; f.pc.src = 3; }
    RefillRun r;
    const uint64_t a = f.submit(n_prompt, 64);
    Scheduler::BlockRow rows[4];
    for (int st = 0; st < 40; ++st) {
        CHECK(f.sch.step() != nullptr);
        if (st == 0) r.n_after_first = f.sch.find(a)->n_computed;
        f.commit_plain(11);
        const int n = f.sch.block_begin(8, 7, 512, 99, rows, 4);
        f.sch.block_end();
        if (!f.sch.find(a)->output.empty()) { r.rows = n; break; }
    }
    r.m = f.sch.metrics();
    return r;
}
}  /* namespace */

TEST(the_refill_window_is_the_retention_policys_drafter_floor) {
    /* tip-only keeps a snapshot this deep below the tip, or a refill-capped hit has nothing to end
     * on and the request decodes without drafts (KeepTipOnly). Without a refill the floor is 0. */
    for (int spec : { 7, 0 }) {
        Fixture f;
        f.build(/*blocks=*/4096, /*states=*/64, /*max_tok=*/512, /*max_ctx=*/8192);
        f.cfg.n_spec = spec;
        f.prog.drafter.kind = RAD_DRAFT_BLOCK;
        f.prog.drafter.window = 512;
        KVGroupInfo w;
        w.name = "draft";
        w.decl.kind = RAD_KV_WINDOW;
        w.decl.window = 512;
        w.block_size = 16;
        f.prog.kv_groups.push_back(w);
        f.kv.setup(f.prog.kv_groups, f.cfg.max_ctx, 4096, 64);
        f.pc.groups = { 0 };
        CHECK_OK(f.start());
        CHECK_EQ(f.pc.drafter_floor, spec ? (int64_t)512 : (int64_t)0);
    }
}

TEST(a_prefix_hit_ends_a_drafter_window_before_the_prompt_and_the_drafter_drafts_at_once) {
    const RefillRun r = refill_run(/*prompt=*/1100, /*seeded=*/1024);
    /* The cap is 1100 - 512 = 588: attention 576, and the checkpoint under it 512. */
    CHECK_EQ(r.n_after_first, 512);
    CHECK_EQ(r.rows, 1);
    CHECK_EQ(r.m.draft_refills, (int64_t)1);
    CHECK_EQ(r.m.draft_refill_tokens, (int64_t)512);
    CHECK_EQ(r.m.linear_cached_tokens, (int64_t)512);    /* what was actually skipped */
}

TEST(a_prefix_hit_already_a_window_back_is_kept_whole) {
    /* 5000 - 512 is past the 1024-token hit, so the drafter's window is recomputed anyway. */
    const RefillRun r = refill_run(5000, 1024);
    CHECK_EQ(r.n_after_first, 1024);
    CHECK_EQ(r.m.draft_refills, (int64_t)0);
    CHECK_EQ(r.rows, 1);
}

TEST(a_prefix_hit_with_no_checkpoint_near_the_cap_is_kept_whole) {
    /* No checkpoint below 2048: the cap would give back all 2048 tokens, more than two windows,
     * so the whole hit stands and the drafter waits for its window as it would without a cap. */
    const RefillRun r = refill_run(2200, 2048, /*ckpt_lo=*/2048);
    CHECK_EQ(r.m.draft_refills, (int64_t)0);
    CHECK_EQ(r.m.linear_cached_tokens, (int64_t)2048);
    CHECK_EQ(r.rows, 0);
}

/* A Gemma-like model: a full-attention trunk with a sliding window and no linear state, so a hit
 * resumes from the window snapshot taken at an earlier prompt's tail (ChunkGeometry::window_ckpt),
 * and a windowed block drafter. When that snapshot carries the trunk's window only, draft refill
 * cannot cut the hit (no snapshot a window back), the whole hit stands and the drafter waits for
 * its window; when it carries the drafter's window too (a block drafter on the card's driver,
 * KVManager::set_drafter_window_snapshot), there is no hole, no refill, and the drafter drafts from
 * the first decode. */
TEST(a_prefix_hit_whose_window_snapshot_carries_the_drafters_window_drafts_at_once) {
    for (int with_drafter = 0; with_drafter < 2; ++with_drafter) {
        Fixture f;
        f.build(/*blocks=*/4096, /*states=*/64, /*max_tok=*/512, /*max_ctx=*/8192,
                /*windowed=*/true, /*linear=*/false);
        f.cfg.n_spec = 7;
        f.prog.drafter.kind = RAD_DRAFT_BLOCK;
        f.prog.drafter.window = 512;
        KVGroupInfo w;
        w.name = "draft";
        w.decl.kind = RAD_KV_WINDOW;
        w.decl.window = 512;
        w.block_size = 16;
        f.prog.kv_groups.push_back(w);
        f.kv.setup(f.prog.kv_groups, f.cfg.max_ctx, 4096, 64);
        const int32_t swa = 1, draft = 2;
        f.kv.snap = with_drafter ? std::vector<int32_t>{ swa, draft } : std::vector<int32_t>{ swa };
        f.pc.groups = { 0 };
        f.pc.ckpt_lo = 2048;          /* the earlier prompt's tail snapshot, none below it */
        CHECK_OK(f.start());
        CHECK(f.sch.geometry().window_ckpt);
        f.pc.seed(2048); f.pc.lin = 2048; f.pc.src = 3;
        const uint64_t a = f.submit(2200, 64);
        Scheduler::BlockRow rows[4];
        int n_rows = -1;
        for (int st = 0; st < 40; ++st) {
            CHECK(f.sch.step() != nullptr);
            if (st == 0) CHECK_EQ(f.sch.find(a)->n_computed, (int64_t)2048);
            f.commit_plain(11);
            const int n = f.sch.block_begin(8, 7, 512, 99, rows, 4);
            f.sch.block_end();
            if (!f.sch.find(a)->output.empty()) { n_rows = n; break; }
        }
        CHECK_EQ(f.sch.metrics().draft_refills, (int64_t)0);
        CHECK_EQ(n_rows, with_drafter ? 1 : 0);
    }
}

/* z-lab's DFlash on the Gemma 4 31B: a full-attention block drafter (no window), whose own group the
 * prefix cache indexes like the trunk's full layers. A hit resumes the trunk's window from the
 * window snapshot, so no paged group is left with a hole and the drafter drafts from the first
 * decode. Counting the trunk's window as a hole would put the drafter's floor at the hit, and a
 * drafter with no window to slide would not draft again that turn. */
TEST(a_full_attention_drafter_drafts_at_once_after_a_hit_the_window_snapshot_resumes) {
    for (int counted = 0; counted < 2; ++counted) {
        Fixture f;
        f.build(/*blocks=*/4096, /*states=*/64, /*max_tok=*/512, /*max_ctx=*/8192,
                /*windowed=*/true, /*linear=*/false);
        f.cfg.n_spec = 7;
        f.prog.drafter.kind = RAD_DRAFT_BLOCK;
        f.prog.drafter.window = 0;
        KVGroupInfo d;
        d.name = "draft";
        d.decl.kind = RAD_KV_FULL;
        d.block_size = 16;
        f.prog.kv_groups.push_back(d);
        f.kv.setup(f.prog.kv_groups, f.cfg.max_ctx, 4096, 64);
        const int32_t swa = 1, draft = 2;
        f.kv.snap = { swa };
        f.kv.snap_reported = counted != 0;
        f.pc.groups = { 0, draft };
        f.pc.ckpt_lo = 2048;
        CHECK_OK(f.start());
        CHECK(f.sch.geometry().window_ckpt);
        f.pc.seed(2048); f.pc.lin = 2048; f.pc.src = 3;
        const uint64_t a = f.submit(2200, 64);
        Scheduler::BlockRow rows[4];
        int n_rows = -1;
        for (int st = 0; st < 40; ++st) {
            CHECK(f.sch.step() != nullptr);
            if (st == 0) CHECK_EQ(f.sch.find(a)->n_computed, (int64_t)2048);
            f.commit_plain(11);
            const int n = f.sch.block_begin(8, 7, 0, 99, rows, 4);
            f.sch.block_end();
            if (!f.sch.find(a)->output.empty()) { n_rows = n; break; }
        }
        CHECK_EQ(f.sch.metrics().draft_refills, (int64_t)0);
        CHECK_EQ(n_rows, counted ? 1 : 0);
    }
}

/* The short block's switch (--draft-short-from): on from the threshold, off again two below, and
 * off at one decoding sequence whatever the threshold, where the long block pays. From 2 (a tree's
 * auto) a load of 2, 1, 1 runs it, then not; from 8, 8 then 7 keeps it and 6 drops it. */
TEST(the_short_block_switches_off_at_one_sequence) {
    bool on = false;
    on = Scheduler::short_block_on(on, 2, 2); CHECK(on);
    on = Scheduler::short_block_on(on, 1, 2); CHECK(!on);
    on = Scheduler::short_block_on(on, 1, 2); CHECK(!on);
    on = Scheduler::short_block_on(on, 0, 2); CHECK(!on);
    on = Scheduler::short_block_on(false, 8, 8); CHECK(on);
    on = Scheduler::short_block_on(on, 7, 8); CHECK(on);
    on = Scheduler::short_block_on(on, 6, 8); CHECK(!on);
    on = Scheduler::short_block_on(on, 7, 8); CHECK(!on);
    CHECK(Scheduler::short_block_on(false, 1, 1));   /* from 1: every sequence runs it */
    CHECK(!Scheduler::short_block_on(true, 0, 1));
}

TEST(no_prefix_hit_gives_nothing_back) {
    const RefillRun r = refill_run(1100, 0);
    CHECK_EQ(r.m.draft_refills, (int64_t)0);
    CHECK_EQ(r.rows, 1);
}

/* ================================================================== speculation */
TEST(rejection_rolls_back_paged_kv_and_moves_the_linear_read_offset) {
    Fixture f;
    f.build(/*blocks=*/4096, /*states=*/64);
    f.cfg.n_spec = 4;
    CHECK_OK(f.start());

    uint64_t a = f.submit(160, 64);
    CHECK(f.sch.step() != nullptr);
    f.commit_plain(11);

    int32_t draft[4] = { 21, 22, 23, 24 };
    CHECK_OK(f.sch.set_draft(a, draft, 4));

    const RadBatch* b = f.sch.step();
    CHECK(b != nullptr);
    CHECK_EQ(b->n_spec, 4);
    CHECK_EQ(b->n_tok, 5);
    CHECK_EQ(b->q_lens[0], 5);
    CHECK_EQ(b->token_ids[0], 11);
    CHECK_EQ(b->token_ids[1], 21);
    CHECK_EQ(b->token_ids[4], 24);

    int64_t blocks_before = f.kv.free_blocks(0);
    int32_t cursor_before = f.sch.plan().e[0].conv_cursor;

    /* Two of the four drafts survive. */
    CHECK_EQ((int)f.sch.plan().e.size(), 1);
    CHECK_OK(f.commit(99, 0, [](const StepEntry&) { return 2; }));

    const Request* ra = f.sch.find(a);
    /* Three tokens committed: the two accepted drafts and the bonus. */
    CHECK_EQ((int)ra->output.size(), 4);
    CHECK_EQ(ra->output[1], 21);
    CHECK_EQ(ra->output[2], 22);
    CHECK_EQ(ra->output[3], 99);
    CHECK_EQ(ra->n_computed, 163);
    CHECK_EQ(ra->n_accepted, 2);
    /* Paged KV gave back blocks for the rejected tail; the state slot did not move, since a linear
     * rollback is a read offset, not a free. */
    CHECK(f.kv.free_blocks(0) >= blocks_before);
    CHECK(f.kv.state_slot(a, 1) >= 0);

    /* The conv cursor advanced by 1 + accepted, modulo the rolling window. */
    f.submit(1, 1);   /* only to force a plan rebuild below */
    const RadBatch* b2 = f.sch.step();
    CHECK(b2 != nullptr);
    int32_t W = 4 - 1 + 4 + 1;
    CHECK_EQ(f.sch.plan().e[0].conv_cursor, (cursor_before + 3) % W);
}

/* THE COUPLED BIND AFTER A REAL COMMIT.
 *
 * Engine::finish_serial_drafter binds each round at the request's committed output length, read
 * from the plan after commit -- the value the next Sampler::build_step stages that row at. This
 * drives the same rule (sched/mtp_couple_bind.h) against the real Scheduler::commit: a live
 * commit, a max_tokens cut, and a card reused by a new request afterwards.
 *
 * The old engine formula (the draw's pre-commit base + the slot's one-based n_acc) agrees on every
 * commit of a request that is still running, and drifts by exactly the tokens a cut withheld. A
 * commit that emits fewer than the card accepted has closed the request; its plan entry is carried
 * for the bind, but the request will never sample again. Binding it would put a coupled verify on
 * a terminal row, which reads as a live round in the log without being one. */
TEST(the_coupled_bind_skips_a_request_the_commit_closed) {
    Fixture f;
    f.build();
    f.cfg.n_spec = 3;
    CHECK_OK(f.start());
    const int64_t vocab = f.prog.meta.n_vocab;

    int32_t draft[3] = { 21, 22, 23 };
    auto readback = [&](uint64_t seq, uint64_t base, int rounds) {
        RadMtpCoupleDraw d{};
        d.seq  = seq;
        d.base = base;
        d.mode = 1;
        std::vector<RadMtpCoupleState> rb((size_t)rounds);
        for (int rd = 1; rd <= rounds; ++rd) {
            RadMtpCoupleState& s = rb[(size_t)(rd - 1)];
            s.draw   = d;
            s.round  = rd;
            s.status = 1;
            s.count  = 1;
            s.x      = draft[rd - 1];       /* what the card holds for that round */
            for (int i = 0; i < 8; ++i) s.ids[i] = -1;
            s.ids[0] = s.x;
            s.q[0]   = 1.0;
        }
        return rb;
    };
    auto slot = [&]() {
        StepSlot S{};
        S.acc = 3;
        S.n_acc = 4;
        for (int rd = 1; rd <= 3; ++rd) S.tok[rd] = draft[rd - 1];
        return S;
    };

    /* ---- a live commit: three drafts accepted, the request keeps running. */
    const uint64_t a = f.submit(160, 64);
    CHECK(f.sch.step() != nullptr);
    f.commit_plain(11);
    CHECK_OK(f.sch.set_draft(a, draft, 3));
    REQUIRE(f.sch.step() != nullptr);
    const uint64_t a_base = f.sch.find(a)->output.size();   /* the draw's pre-commit coordinate */
    CHECK_OK(f.commit(9, 0, [](const StepEntry&) { return 3; }));
    REQUIRE(f.sch.find(a) != nullptr);
    CHECK_EQ((int)f.sch.find(a)->state, (int)ReqState::Running);
    CHECK_EQ((int)f.sch.find(a)->output.size(), (int)a_base + 4);

    MtpCoupleBindPoint pa;
    pa.found = f.sch.committed_seq(a, &pa.n_out, &pa.live);
    CHECK(pa.found);
    CHECK(pa.live);
    CHECK_EQ(pa.n_out, (uint64_t)f.sch.find(a)->output.size());

    const std::vector<RadMtpCoupleState> rba = readback(a, a_base, 3);
    const StepSlot Sa = slot();
    RadMtpCoupleState bound[RAD_MTP_COUPLE_MAX_ROUNDS]{};
    int n_bound = -1;
    std::string why;
    CHECK_EQ(mtp_couple_bind_rounds(pa, rba[0].draw, rba.data(), 1, 3, Sa, vocab, bound,
                                    &n_bound, &why), RAD_OK);
    CHECK_EQ(n_bound, 3);
    for (int k = 0; k < 3; ++k) {
        /* The next build stages row k at n_out + k. */
        CHECK_EQ(bound[k].pos, pa.n_out + (uint64_t)k);
        CHECK(rad_mtp_couple_binds(bound[k], a, rba[0].draw.seed, pa.n_out, k, draft[k], vocab));
    }
    /* The old formula on the same data: identical, because this commit emitted its whole
     * acceptance. */
    for (int k = 0; k < 3; ++k)
        CHECK_EQ(a_base + 4 + (uint64_t)k, pa.n_out + (uint64_t)k);

    /* ---- a cut commit: the card accepted three drafts, the budget lets two through. */
    const uint64_t b = f.submit(160, /*max_tokens=*/3);
    CHECK(f.sch.step() != nullptr);
    f.commit_plain(11);                                     /* b's first output token */
    CHECK_OK(f.sch.set_draft(a, draft, 3));
    CHECK_OK(f.sch.set_draft(b, draft, 3));
    REQUIRE(f.sch.step() != nullptr);
    const uint64_t b_base = f.sch.find(b)->output.size();
    CHECK_OK(f.commit(9, 0, [&](const StepEntry& e) { return e.seq == b ? 3 : 0; }));
    REQUIRE(f.sch.find(b) != nullptr);
    CHECK_EQ((int)f.sch.find(b)->state, (int)ReqState::Finished);
    CHECK_EQ((int)f.sch.find(b)->output.size(), 3);          /* 1 + 2, not 1 + 4 */

    /* The commit snapshot still names b -- the terminal step is carried into the bind -- but it is
     * not live: nothing binds, so no coupled verify is staged for a request that is gone. */
    MtpCoupleBindPoint pb;
    pb.found = f.sch.committed_seq(b, &pb.n_out, &pb.live);
    CHECK(pb.found);
    CHECK(!pb.live);
    CHECK_EQ(pb.n_out, (uint64_t)f.sch.find(b)->output.size());

    const std::vector<RadMtpCoupleState> rbb = readback(b, b_base, 3);
    const StepSlot Sb = slot();
    CHECK_EQ(mtp_couple_bind_rounds(pb, rbb[0].draw, rbb.data(), 1, 3, Sb, vocab, bound,
                                    &n_bound, &why), RAD_OK);
    CHECK_EQ(n_bound, 0);
    /* THE OLD FORMULA would have bound b's rounds at base + n_acc + k -- two past the length it
     * actually committed, on a row no build will stage. */
    for (int k = 0; k < 3; ++k) {
        const uint64_t old_pos = b_base + 4 + (uint64_t)k;
        CHECK(old_pos != pb.n_out + (uint64_t)k);
        RadMtpCoupleState stale = rbb[(size_t)k];
        stale.pos = old_pos;
        CHECK(!rad_mtp_couple_binds(stale, b, rbb[0].draw.seed, pb.n_out, k, draft[k], vocab));
    }

    /* ---- reuse: the next request on a card binds at its own length, and the closed request's
     * rounds are not accepted by it. */
    const uint64_t c = f.submit(160, 64);
    CHECK(f.sch.step() != nullptr);
    f.commit_plain(11);
    CHECK_OK(f.sch.set_draft(c, draft, 3));
    REQUIRE(f.sch.step() != nullptr);
    const uint64_t c_base = f.sch.find(c)->output.size();
    CHECK_OK(f.commit(9, 0, [](const StepEntry&) { return 3; }));
    MtpCoupleBindPoint pc;
    pc.found = f.sch.committed_seq(c, &pc.n_out, &pc.live);
    CHECK(pc.found);
    CHECK(pc.live);
    CHECK_EQ(pc.n_out, (uint64_t)f.sch.find(c)->output.size());
    CHECK_EQ(pc.n_out, c_base + 4);
    CHECK(!rad_mtp_couple_binds(rbb[0], c, rbb[0].draw.seed, pc.n_out, 0, draft[0], vocab));
    RadMtpCoupleState own = readback(c, c_base, 1)[0];
    own.pos = rad_mtp_couple_verify_pos(pc.n_out, 1);
    CHECK(rad_mtp_couple_binds(own, c, own.draw.seed, pc.n_out, 0, draft[0], vocab));
}

/* THE BIND POINT OUTLIVES A REAP.
 *
 * commit() retires the step, and a request it finished that the next step does not carry is pinned
 * by nothing any more. The server calls reap() from an HTTP thread as soon as it sees the finish,
 * and reap() destroys the Request -- while Engine::finish_serial_drafter still has to bind that
 * row. The bind point is therefore copied by commit under the scheduler lock
 * (Scheduler::committed_seq), not read off the plan's StepEntry::req, which is dangling by then.
 * This reaps a non-carried terminal request between commit and bind: the plan-pointer version
 * could only answer by reading freed memory, and the snapshot answers from the copy.
 */
TEST(the_committed_bind_point_outlives_a_reap) {
    Fixture f;
    f.build();
    f.cfg.n_spec = 3;
    CHECK_OK(f.start());
    const int64_t vocab = f.prog.meta.n_vocab;

    int32_t draft[3] = { 21, 22, 23 };
    const uint64_t a = f.submit(160, 64);                  /* live through the commit */
    const uint64_t b = f.submit(160, /*max_tokens=*/3);    /* closed on it by the cut */
    CHECK(f.sch.step() != nullptr);
    f.commit_plain(11);
    CHECK_OK(f.sch.set_draft(a, draft, 3));
    CHECK_OK(f.sch.set_draft(b, draft, 3));
    REQUIRE(f.sch.step() != nullptr);
    CHECK_OK(f.commit(9, 0, [&](const StepEntry& e) { return e.seq == b ? 3 : 0; }));
    CHECK_EQ((int)f.sch.find(b)->state, (int)ReqState::Finished);
    CHECK_EQ((int)f.sch.find(a)->state, (int)ReqState::Running);

    /* The server's reap lands between commit and bind: b's Request is destroyed here. */
    CHECK_OK(f.sch.reap(b));
    CHECK(f.sch.find(b) == nullptr);

    MtpCoupleBindPoint pb;
    pb.found = f.sch.committed_seq(b, &pb.n_out, &pb.live);
    CHECK(pb.found);
    CHECK(!pb.live);                                       /* terminal: nothing binds */
    CHECK_EQ(pb.n_out, (uint64_t)3);

    MtpCoupleBindPoint pa;
    pa.found = f.sch.committed_seq(a, &pa.n_out, &pa.live);
    CHECK(pa.found);
    CHECK(pa.live);
    CHECK_EQ(pa.n_out, (uint64_t)f.sch.find(a)->output.size());

    RadMtpCoupleState rb[RAD_MTP_COUPLE_MAX_ROUNDS]{};
    RadMtpCoupleState out[RAD_MTP_COUPLE_MAX_ROUNDS]{};
    StepSlot S{};
    S.acc = 3;
    S.n_acc = 4;
    for (int rd = 1; rd <= 3; ++rd) S.tok[rd] = draft[rd - 1];
    int n_bound = -1;
    std::string why;
    CHECK_EQ(mtp_couple_bind_rounds(pb, RadMtpCoupleDraw{}, rb, 1, 3, S, vocab, out, &n_bound,
                                    &why), RAD_OK);
    CHECK_EQ(n_bound, 0);
}

/* A decode benchmark needs the request to last as long as asked, not as long as the model
 * chooses. EOS still stops an ordinary request, and max_tokens still stops one ignoring EOS. */
TEST(ignore_eos_runs_to_max_tokens_and_nothing_else_changes) {
    Fixture f;
    f.build();
    CHECK_OK(f.start());

    uint64_t plain = f.submit(8, /*max_tokens=*/4);
    uint64_t keep  = f.submit(8, /*max_tokens=*/4, /*priority=*/0, /*ignore_eos=*/true);
    CHECK(f.sch.step() != nullptr);
    f.commit_plain(7);                  /* both prefilled, one token each */

    /* Every sequence emits end-of-generation on this step. */
    CHECK_EQ((int)f.sch.plan().e.size(), 2);
    CHECK(f.sch.step() != nullptr);
    CHECK_OK(f.commit(9, 1));

    CHECK_EQ((int)f.sch.find(plain)->state, (int)ReqState::Finished);
    CHECK_EQ(f.sch.find(plain)->finish_reason, std::string("stop"));
    CHECK_EQ((int)f.sch.find(keep)->state, (int)ReqState::Running);

    /* It ends on the budget instead, and says so. */
    while (f.sch.find(keep)->state == ReqState::Running && f.sch.step() != nullptr)
        CHECK_OK(f.commit(9, 1));
    const Request* rk = f.sch.find(keep);
    CHECK_EQ((int)rk->state, (int)ReqState::Finished);
    CHECK_EQ(rk->finish_reason, std::string("length"));
    CHECK_EQ((int)rk->output.size(), 4);
}

/* Decode rows come first in a mixed step: a block that treats the two kinds differently needs each
 * as a contiguous run, since cu_seqlens is read as cu[n] and cu[n+1]. `running_` is walked in
 * priority order, so without the sort a high-priority prefill lands ahead of a decoding row. */
TEST(a_mixed_step_puts_its_decode_rows_first) {
    Fixture f;
    f.build(/*blocks=*/4096, /*states=*/64);
    CHECK_OK(f.start());

    uint64_t b = f.submit(1000, 64, /*priority=*/1);   /* several chunks, sorts first */
    uint64_t a = f.submit(160,  64, /*priority=*/0);   /* one chunk, then decodes */

    const RadBatch* s0 = f.sch.step();
    CHECK(s0 != nullptr);
    CHECK_EQ((int)f.sch.plan().e.size(), 2);
    CHECK_EQ(f.sch.plan().n_seq_decode, 0);            /* both prefill: nothing decodes yet */
    f.commit_plain(11);

    /* a finished its prompt and is decoding; b is on its second chunk and still outranks it. */
    const RadBatch* s1 = f.sch.step();
    CHECK(s1 != nullptr);
    CHECK_EQ((int)f.sch.plan().e.size(), 2);
    CHECK_EQ(f.sch.plan().e[0].seq, a);                /* the decode row, despite the priority */
    CHECK_EQ(f.sch.plan().e[0].is_prefill, false);
    CHECK_EQ(f.sch.plan().e[1].seq, b);
    CHECK_EQ(f.sch.plan().e[1].is_prefill, true);
    CHECK_EQ(f.sch.plan().n_seq_decode, 1);
    CHECK_EQ(s1->n_seq_decode, 1);
    CHECK_EQ(s1->phase, RAD_PHASE_MIXED);
    /* The per-half bounds: a decodes one row, b's chunk is the interval. */
    CHECK_EQ(s1->max_q_len_decode, 1);
    CHECK_EQ(s1->max_q_len_prefill, 256);
    CHECK_EQ(s1->max_q_len, 256);

    /* The entry index followed the row. `entry` is how a request finds its own result, so a sort
     * that leaves it behind hands one request another's token. */
    f.commit_plain(12);
    CHECK_EQ((int)f.sch.find(a)->output.size(), 2);    /* 11 from the prefill, 12 from the decode */
    CHECK_EQ(f.sch.find(a)->output[1], 12);
    CHECK_EQ((int)f.sch.find(b)->output.size(), 0);    /* still prefilling: no token yet */
}

/* A step carrying a prefill chunk still takes a draft: the blocks issue the recurrent path over
 * the decode half, because the chunked path has no num_accepted operand to roll a rejection back
 * with. These are the two shapes a refusal would fire on. */
TEST(a_queued_request_does_not_suppress_the_draft) {
    Fixture f;
    f.build(/*blocks=*/4096, /*states=*/64);
    f.cfg.n_spec = 4;
    f.cfg.max_seqs = 3;                      /* a slot is free, so the queue will be admitted */
    CHECK_OK(f.start());

    uint64_t a = f.submit(160, 64);
    uint64_t b = f.submit(160, 64);
    CHECK(f.sch.step() != nullptr);
    f.commit_plain(11);

    f.submit(160, 64);
    CHECK_EQ(f.sch.metrics().queue_depth, 1);

    int32_t draft[4] = { 21, 22, 23, 24 };
    CHECK_OK(f.sch.set_draft(a, draft, 4));
    CHECK_OK(f.sch.set_draft(b, draft, 4));

    const RadBatch* s = f.sch.step();
    CHECK(s != nullptr);
    CHECK_EQ(s->n_spec, 4);                  /* the draft survives the admission */
    CHECK_EQ((int)f.sch.plan().e.size(), 3); /* and the third was admitted into the same step */
    CHECK_EQ(f.sch.metrics().queue_depth, 0);
    CHECK_EQ(s->phase, RAD_PHASE_MIXED);
    /* The decode rows sorted first and carry the window; the prefill chunk carries none. */
    CHECK_EQ(s->n_seq_decode, 2);
    CHECK_EQ(f.sch.plan().e[0].n_spec, 4);
    CHECK_EQ(f.sch.plan().e[1].n_spec, 4);
    CHECK_EQ(f.sch.plan().e[2].n_spec, 0);
    /* Two decode rows of 1 + 4, so the blocks split after 10 tokens and then the chunk. A wrong
     * split lets a per-token op reach into the other half. */
    CHECK_EQ(s->n_tok_decode, 10);
    CHECK_EQ(s->max_q_len_decode, 5);
    CHECK_EQ(s->max_q_len_prefill, 160);
}

TEST(a_running_prefill_does_not_suppress_the_draft) {
    Fixture f;
    f.build(/*blocks=*/4096, /*states=*/64);
    f.cfg.n_spec = 4;
    CHECK_OK(f.start());

    uint64_t a = f.submit(160,  64);
    f.submit(1000, 64);                      /* several chunks: mixed for the next few steps */
    CHECK(f.sch.step() != nullptr);
    f.commit_plain(11);

    int32_t draft[4] = { 21, 22, 23, 24 };
    CHECK_OK(f.sch.set_draft(a, draft, 4));

    const RadBatch* s = f.sch.step();
    CHECK(s != nullptr);
    CHECK_EQ(s->phase, RAD_PHASE_MIXED);
    CHECK_EQ(s->n_spec, 4);
    CHECK_EQ(s->n_seq_decode, 1);
    CHECK_EQ(s->n_tok_decode, 5);
    CHECK_EQ(f.sch.plan().e[0].seq, a);
    CHECK_EQ(f.sch.plan().e[0].n_spec, 4);
}

/* ================================================================== a prefill sharing a step */
/* --busy-prefill-chunk. The starving shape: a checkpoint interval as large as the step budget,
 * so a long prefill's chunk can take the whole step every step. Here 512 and 512, quantum 64; the
 * sequence is long enough for many full chunks. */
static void share_fixture(Fixture& f, int64_t mode) {
    f.build(/*blocks=*/4096, /*states=*/64, /*max_tok=*/512, /*max_ctx=*/4096);
    f.cfg.checkpoint_interval = 512;
    f.cfg.busy_prefill_chunk = mode;
}

/* With `off`, once the long prefill owns the step a newly arriving request is not even admitted
 * until it ends. */
TEST(off_a_long_prefill_keeps_a_new_request_out_of_every_step) {
    Fixture f;
    share_fixture(f, /*off=*/0);
    CHECK_OK(f.start());
    uint64_t a = f.submit(3500, 64);
    CHECK(f.sch.step() != nullptr);
    CHECK_EQ(f.sch.plan().e[0].n_tokens, 512);
    f.commit_plain();
    uint64_t b = f.submit(100, 64);
    for (int k = 0; k < 4; ++k) {
        CHECK(f.sch.step() != nullptr);
        CHECK_EQ((int)f.sch.plan().e.size(), 1);
        CHECK_EQ(f.sch.plan().e[0].seq, a);
        CHECK_EQ(f.sch.plan().e[0].n_tokens, 512);
        f.commit_plain();
    }
    CHECK_EQ(f.sch.metrics().queue_depth, 1);
    CHECK(f.sch.find(b) != nullptr);
    CHECK_EQ(f.sch.metrics().prefill_chunks_capped, 0);
}

/* auto: the same arrival is admitted in the next step, and its prompt finishes in two. */
TEST(auto_a_request_arriving_during_a_long_prefill_is_admitted_at_once) {
    Fixture f;
    share_fixture(f, /*auto=*/-1);
    CHECK_OK(f.start());
    uint64_t a = f.submit(3500, 64);
    CHECK(f.sch.step() != nullptr);
    CHECK_EQ(f.sch.plan().e[0].n_tokens, 512);       /* alone: the whole step */
    f.commit_plain();
    uint64_t b = f.submit(100, 64);
    CHECK(f.sch.step() != nullptr);
    CHECK_EQ((int)f.sch.plan().e.size(), 2);
    CHECK_EQ(f.sch.metrics().queue_depth, 0);
    int64_t a_tok = 0, b_tok = 0;
    for (const StepEntry& e : f.sch.plan().e) {
        if (e.seq == a) a_tok = e.n_tokens;
        if (e.seq == b) b_tok = e.n_tokens;
    }
    CHECK(a_tok >= 64 && a_tok % 64 == 0);
    CHECK(b_tok > 0);
    CHECK(a_tok + b_tok <= 512);
    CHECK_EQ(f.sch.metrics().prefill_chunks_capped, 1);
    f.commit_plain(11);
    /* b's 100 tokens are done by the next step and it decodes beside the prefill from then on */
    for (int k = 0; k < 4; ++k) {
        CHECK(f.sch.step() != nullptr);
        bool saw_b = false;
        for (const StepEntry& e : f.sch.plan().e) if (e.seq == b) saw_b = true;
        CHECK(saw_b);
        f.commit_plain(12);
    }
    CHECK((int)f.sch.find(b)->output.size() >= 2);
}

/* A decode row behind a long prefill in running_ (the prefill outranks it) is planned every step
 * under auto; under off it is left out of every step that begins on an interval boundary. */
static int decode_rows_seen(int64_t mode) {
    Fixture f;
    share_fixture(f, mode);
    CHECK_OK(f.start());
    uint64_t b = f.submit(100, 512, /*priority=*/0);
    CHECK(f.sch.step() != nullptr);            /* b's whole prompt: it decodes from the next step */
    f.commit_plain(11);
    f.submit(3500, 64, /*priority=*/1);        /* outranks b: walked first */
    int seen = 0;
    for (int k = 0; k < 8; ++k) {
        CHECK(f.sch.step() != nullptr);
        for (const StepEntry& e : f.sch.plan().e) if (e.seq == b && !e.is_prefill) ++seen;
        f.commit_plain(12);
    }
    return seen;
}

TEST(auto_a_decode_row_behind_a_long_prefill_gets_every_step) {
    CHECK_EQ(decode_rows_seen(-1), 8);
    CHECK(decode_rows_seen(0) < 8);
}

/* With nothing else waiting the cap does not apply, and a lone prefill is planned chunk for chunk
 * the same under both modes, which keeps every single-request gate unchanged. */
TEST(auto_a_lone_prefill_is_planned_as_before) {
    std::vector<int32_t> plans[2];
    for (int m = 0; m < 2; ++m) {
        Fixture f;
        share_fixture(f, m == 0 ? 0 : -1);
        CHECK_OK(f.start());
        f.submit(3000, 4);
        for (int k = 0; k < 10; ++k) {
            if (!f.sch.step()) break;
            plans[m].push_back(f.sch.plan().e[0].n_tokens);
            f.commit_plain();
        }
        CHECK_EQ(f.sch.metrics().prefill_chunks_capped, 0);
    }
    CHECK(plans[0] == plans[1]);
}

/* An explicit N holds the chunk to N while something waits. */
TEST(an_explicit_busy_prefill_chunk_holds_the_chunk_to_it) {
    Fixture f;
    share_fixture(f, 128);
    CHECK_OK(f.start());
    uint64_t a = f.submit(3500, 64);
    CHECK(f.sch.step() != nullptr);
    CHECK_EQ(f.sch.plan().e[0].n_tokens, 512);       /* alone */
    f.commit_plain();
    f.submit(100, 64);
    CHECK(f.sch.step() != nullptr);
    for (const StepEntry& e : f.sch.plan().e)
        if (e.seq == a) CHECK_EQ(e.n_tokens, 128);
}

/* ================================================================== decode-only steps between chunks */
/* --prefill-interleave. A sequence decodes while a 2000-token prompt prefills in 256-token chunks
 * (the checkpoint interval). Each step's shape is 'C' when it carries a chunk of the prompt and
 * 'D' when it carries decode rows only; `staged` records prefill_continues() after each step,
 * which arms the prefill stager for the next one. */
struct Interleaved {
    std::string shape;
    std::string staged;
    int64_t steps_held = 0;
};

static Interleaved interleave_run(int64_t n, bool decoder, int steps) {
    Fixture f;
    f.build();
    f.cfg.prefill_interleave = n;
    CHECK_OK(f.start());
    f.sch.set_stage_rows(64);
    if (decoder) {
        f.submit(100, 512);
        CHECK(f.sch.step() != nullptr);
        f.commit_plain(11);
    }
    const uint64_t p = f.submit(2000, 4);
    Interleaved out;
    for (int k = 0; k < steps; ++k) {
        if (!f.sch.step()) break;
        bool chunk = false;
        for (const StepEntry& e : f.sch.plan().e) if (e.seq == p && e.is_prefill) chunk = true;
        out.shape += chunk ? 'C' : 'D';
        out.staged += f.sch.prefill_continues() ? '+' : '-';
        f.commit_plain(12);
    }
    out.steps_held = f.sch.metrics().steps_held;
    return out;
}

/* Between a commit and the next step (where an encoder pass is prepared) the committed step's
 * plan names a request the scheduler may already have released: a client cancelled it and the
 * server reaped it. prefill_continues() reads only an open step's plan. */
TEST(prefill_continues_reads_no_committed_plan) {
    Fixture f;
    f.build();
    CHECK_OK(f.start());
    f.sch.set_stage_rows(64);
    const uint64_t p = f.submit(2000, 4);
    CHECK(f.sch.step() != nullptr);
    CHECK(f.sch.prefill_continues());
    f.commit_plain(12);
    CHECK_OK(f.sch.cancel(p));
    CHECK_OK(f.sch.reap(p));
    CHECK(!f.sch.prefill_continues());
}

TEST(interleave_off_puts_a_chunk_in_every_step) {
    const Interleaved r = interleave_run(0, /*decoder=*/true, 8);
    CHECK_EQ(r.shape, std::string("CCCCCCCC"));
    CHECK_EQ(r.staged, std::string("+++++++-"));      /* the eighth chunk is the last */
    CHECK_EQ(r.steps_held, 0);
}

/* N decode-only steps after each chunk, which admit nothing, and the stager is not armed for a
 * chunk the next step will hold: its staged experts would be dropped. */
TEST(interleave_runs_n_decode_only_steps_after_each_chunk) {
    const Interleaved r = interleave_run(2, /*decoder=*/true, 10);
    CHECK_EQ(r.shape, std::string("CDDCDDCDDC"));
    CHECK_EQ(r.staged, std::string("----------"));
    CHECK_EQ(r.steps_held, 6);
}

/* Nothing decodes beside a lone prefill, so nothing is held. */
TEST(interleave_leaves_a_lone_prefill_alone) {
    const Interleaved r = interleave_run(2, /*decoder=*/false, 8);
    CHECK_EQ(r.shape, std::string("CCCCCCCC"));
    CHECK_EQ(r.steps_held, 0);
}

/* After a prompt's last chunk there is nothing to interleave: the next request is admitted in the
 * next step. */
TEST(interleave_does_not_hold_after_a_prompts_last_chunk) {
    Fixture f;
    f.build();
    f.cfg.prefill_interleave = 2;
    CHECK_OK(f.start());
    f.submit(100, 512);
    CHECK(f.sch.step() != nullptr);
    f.commit_plain(11);
    f.submit(200, 4);                      /* one chunk, beside the decoder */
    CHECK(f.sch.step() != nullptr);
    CHECK_EQ(f.sch.plan().phase, RAD_PHASE_MIXED);
    f.commit_plain(12);
    const uint64_t q = f.submit(300, 4);
    CHECK(f.sch.step() != nullptr);
    bool admitted = false;
    for (const StepEntry& e : f.sch.plan().e) if (e.seq == q && e.is_prefill) admitted = true;
    CHECK(admitted);
    CHECK_EQ(f.sch.metrics().steps_held, 0);
}

/* A decode-only step of the hold may be issued ahead; it counts toward N and as a held step, and
 * once the hold is spent the next step is a full one that carries the chunk. */
TEST(interleave_counts_steps_issued_ahead_and_then_serves_the_chunk) {
    Fixture f;
    f.build();
    f.cfg.prefill_interleave = 2;
    CHECK_OK(f.start());
    const uint64_t d = f.submit(100, 512);
    CHECK(f.sch.step() != nullptr);
    f.commit_plain(11);
    f.sch.find(d)->speculation_fixed = true;
    const uint64_t p = f.submit(2000, 4);
    CHECK(f.sch.step() != nullptr);                     /* chunk beside the decoder */
    CHECK(f.sch.step_next() == nullptr);                /* a prompt continues: no issuing ahead */
    f.commit_plain(12);

    CHECK(f.sch.step() != nullptr);                     /* held: the decoder alone */
    CHECK_EQ((int)f.sch.plan().e.size(), 1);
    CHECK(f.sch.step_next() != nullptr);                /* the hold's second step, ahead */
    f.commit_plain(12);
    f.sch.promote_next();
    CHECK_EQ(f.sch.metrics().steps_held, 2);
    CHECK(f.sch.step_next() == nullptr);                /* the hold is spent */
    f.commit_plain(12);

    CHECK(f.sch.step() != nullptr);
    bool chunk = false;
    for (const StepEntry& e : f.sch.plan().e) if (e.seq == p && e.is_prefill) chunk = true;
    CHECK(chunk);
}

/* The arithmetic at a real deployment's shape: a 2048-token step and interval, the stager arming
 * at 1025 tokens (so a held-back chunk keeps 1024 and its step-mates take the rest). */
TEST(busy_cap_keeps_the_stager_floor_and_never_leaves_a_runt) {
    Fixture f;
    f.build(/*blocks=*/8192, /*states=*/64, /*max_tok=*/2048, /*max_ctx=*/8192);
    f.cfg.checkpoint_interval = 2048;
    CHECK_OK(f.start());
    f.sch.set_stage_rows(1025);
    /* nothing reserved: the budget */
    CHECK_EQ(f.sch.busy_cap(0, 100000, 2048, 0), 2048);
    /* a little reserved at an interval boundary: 2048 - 272 would leave a 272-token runt before
     * the boundary, so the interval splits in two staged halves instead */
    CHECK_EQ(f.sch.busy_cap(0, 100000, 2048, 272), 1024);
    /* half way to the boundary the rest of the interval already fits under the cap */
    CHECK(f.sch.busy_cap(1024, 100000, 2048, 272) >= 1024);
    CHECK_EQ(f.sch.plan_chunk(1024, 100000, f.sch.busy_cap(1024, 100000, 2048, 272), nullptr), 1024);
    /* more reserved than the floor allows for: the floor */
    CHECK_EQ(f.sch.busy_cap(0, 100000, 2048, 1500), 1024);
    /* a prompt's last stretch, shorter than the cap: all of it */
    CHECK_EQ(f.sch.plan_chunk(0, 1500, f.sch.busy_cap(0, 1500, 2048, 272), nullptr), 1500);
    /* a budget already under the floor: never more than the budget */
    CHECK_EQ(f.sch.busy_cap(0, 100000, 512, 64), 512);
    /* decode rows alone behind it (2 rows x (1 + 3 drafts)): no split; the chunk ends a quantum
     * short of the boundary (1984) and the next step takes the remaining 64, the pair a prefill
     * already runs with decode rows ahead of it */
    CHECK_EQ(f.sch.busy_cap(0, 100000, 2048, 8, false, /*rows_only=*/true), 2040);
    CHECK_EQ(f.sch.plan_chunk(0, 100000, f.sch.busy_cap(0, 100000, 2048, 8, false, true), nullptr), 1984);
    /* the same reserve with a share in it splits the interval */
    CHECK_EQ(f.sch.busy_cap(0, 100000, 2048, 8 + 256, false, false), 1024);
}

/* The share left for a request that then does not start (its media is not encoded yet) goes back
 * to the chunk that made room for it: the step is planned as if nothing had waited. */
TEST(auto_a_share_nobody_takes_goes_back_to_the_prefill) {
    Fixture f;
    share_fixture(f, -1);
    CHECK_OK(f.start());
    uint64_t a = f.submit(3500, 64);
    CHECK(f.sch.step() != nullptr);
    f.commit_plain();
    std::shared_ptr<mm::Item> ib;
    REQUIRE(f.submit_unencoded(100, 64, &ib) != 0);
    CHECK(f.sch.step() != nullptr);
    REQUIRE_EQ((int)f.sch.plan().e.size(), 1);
    CHECK_EQ(f.sch.plan().e[0].seq, a);
    CHECK_EQ(f.sch.plan().e[0].n_tokens, 512);
    CHECK_EQ(f.sch.metrics().prefill_chunks_capped, 0);
    CHECK_EQ(f.sch.metrics().queue_depth, 1);
}

/* An explicit N also holds a chunk back for rows planned ahead of it (the operator trades prefill
 * speed for every other row's latency); auto leaves those alone. */
TEST(an_explicit_busy_prefill_chunk_applies_to_rows_ahead_auto_does_not) {
    for (int64_t mode : { (int64_t)-1, (int64_t)128 }) {
        Fixture f;
        share_fixture(f, mode);
        CHECK_OK(f.start());
        uint64_t b = f.submit(100, 512, /*priority=*/1);   /* outranks the prefill: planned first */
        CHECK(f.sch.step() != nullptr);
        f.commit_plain(11);
        uint64_t a = f.submit(3500, 64, /*priority=*/0);
        CHECK(f.sch.step() != nullptr);                    /* b decodes, a is admitted behind it */
        f.commit_plain(12);
        int64_t most = 0; bool saw_b = true;
        for (int k = 0; k < 3; ++k) {
            CHECK(f.sch.step() != nullptr);
            bool here = false;
            for (const StepEntry& e : f.sch.plan().e) {
                if (e.seq == a) most = std::max<int64_t>(most, e.n_tokens);
                if (e.seq == b) here = true;
            }
            saw_b = saw_b && here;
            f.commit_plain(12);
        }
        CHECK(saw_b);
        if (mode > 0) CHECK_EQ(most, 128);
        else          CHECK(most > 128);
    }
}

TEST(busy_cap_is_the_budget_when_off) {
    Fixture f;
    f.build(/*blocks=*/8192, /*states=*/64, /*max_tok=*/2048, /*max_ctx=*/8192);
    f.cfg.checkpoint_interval = 2048;
    f.cfg.busy_prefill_chunk = 0;
    CHECK_OK(f.start());
    f.sch.set_stage_rows(1025);
    CHECK_EQ(f.sch.busy_cap(0, 100000, 2048, 272), 2048);
    CHECK_EQ(f.sch.busy_cap(0, 100000, 2048, 1500), 2048);
}

namespace {
/* A small deterministic coin: true with probability `pr`. */
struct Coin {
    uint64_t s = 12345;
    bool operator()(double pr) {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        return ((double)((s >> 33) & 0xFFFFFF) / (double)0x1000000) < pr;
    }
};
}  /* namespace */

TEST(the_draft_depth_is_the_configured_one_whatever_the_acceptance_trace) {
    DraftController c;
    DraftController::Params p;
    p.max_depth = 8;
    CHECK_OK(c.configure(p));
    CHECK_EQ(c.next_depth(), 8);

    /* A workload that rejects almost everything. A dynamic policy would collapse the depth here;
     * this one does not move: the depth is the flag. */
    Coin coin;
    for (int t = 0; t < 4000; ++t) {
        int d = c.next_depth();
        CHECK_EQ(d, 8);
        int a = 0;
        while (a < d && coin(0.1)) ++a;
        c.observe(d, a);
    }
    CHECK_EQ(c.next_depth(), 8);
    CHECK(c.acceptance() > 0.0f && c.acceptance() < 0.3f);

    /* The accounting is exact and charged per drafted token, not per step: it is what a scraped
     * acceptance rate divides by. */
    DraftController d2;
    DraftController::Params q;
    q.max_depth = 8;
    CHECK_OK(d2.configure(q));
    for (int i = 0; i < 100; ++i) d2.observe(8, 0);
    CHECK_EQ(d2.drafted(), 800);
    CHECK_EQ(d2.accepted(), 0);
    CHECK_NEAR(d2.acceptance(), 0.0, 1e-9);
    d2.observe(2, 5);                 /* accepted past the draft is clamped, not counted */
    CHECK_EQ(d2.accepted(), 2);
    CHECK_EQ(d2.drafted(), 802);

    /* Depth 0 is speculation off, and it configures. */
    DraftController d3;
    DraftController::Params z;
    z.max_depth = 0;
    CHECK_OK(d3.configure(z));
    CHECK_EQ(d3.next_depth(), 0);
}

/* ------------------------------------------------------------------ the adaptive window
 * --draft-window adaptive (draft.h). The controller cases turn the policy on through Params, which
 * is what Scheduler::init does with a serial drafter; the scheduler cases start a Fixture whose
 * program declares one and whose Config asks for the window. */

namespace {
DraftController adaptive_controller(int max_depth) {
    DraftController c;
    DraftController::Params p;
    p.max_depth = max_depth;
    p.adapt = true;
    CHECK_OK(c.configure(p));
    return c;
}

/* An estimate as a test states it: acceptance `a0` at the first position and `rest` after it,
 * started, with its stop where the controller puts it. */
DraftAdapt estimate(const DraftController& c, double a0, double rest) {
    DraftAdapt s;
    s.a[0] = (float)a0;
    for (int j = 1; j < RAD_SCHED_MAX_SPEC; ++j) s.a[j] = (float)rest;
    /* The stop draft.h states: the deepest draft emitted at least kDraftMinChance of the time. */
    double p = 1.0;
    int d = 0;
    while (d < c.next_depth()) {
        p *= (double)s.a[d];
        if (p < DraftController::kDraftMinChance) break;
        ++d;
    }
    s.depth = d < DraftController::kMinDepth ? DraftController::kMinDepth : d;
    return s;
}

/* What a scheduler fixture with the adaptive window looks like: a serial head of `depth`
 * declared by the program, --num-speculative-tokens `depth`, --draft-window adaptive. */
void adaptive_fixture(Fixture& f, int depth) {
    f.build(/*blocks=*/4096, /*states=*/64);
    f.cfg.n_spec = depth;
    f.cfg.draft_window = DraftWindow::Adaptive;
    f.prog.drafter.kind = RAD_DRAFT_SERIAL;
    f.prog.drafter.depth = depth;
}

/* What `fn` logs at Info and above: the log lines a case checks for. */
std::string info_of(const std::function<void()>& fn) {
    const Log level = log_level();
    log_set_level(Log::Info);
    std::string text = stderr_of(fn);
    log_set_level(level);
    return text;
}
}  /* namespace */

TEST(the_adaptive_window_follows_each_sequences_own_acceptance) {
    DraftController c = adaptive_controller(6);
    CHECK(c.adaptive());
    CHECK_EQ(c.next_depth(), 6);                 /* the ceiling is still the flag */
    CHECK_EQ(c.step_depth(), 0);                 /* no step has chosen D: the ceiling stands */

    /* Nothing measured yet: both start from the prior, which drafts the whole window. */
    DraftAdapt code, summary;
    CHECK_EQ(c.window_for(code), 6);
    CHECK_EQ(c.window_for(summary), 6);

    /* Two texts through one controller. The drafter almost always agrees on one; on the other it
     * agrees at the first position and rarely after it. Each stop follows its own text. */
    Coin coin;
    for (int t = 0; t < 600; ++t) {
        int d = c.window_for(code), a = 0;
        while (a < d && coin(0.95)) ++a;
        c.observe(d, a);
        c.adapt_observe(code, d, a);

        d = c.window_for(summary);
        a = 0;
        while (a < d && coin(a == 0 ? 0.6 : 0.2)) ++a;
        c.observe(d, a);
        c.adapt_observe(summary, d, a);
    }
    CHECK_EQ(c.window_for(code), 6);
    CHECK(c.window_for(summary) >= 1);
    CHECK(c.window_for(summary) <= 2);
    CHECK(code.a[0] > 0.85f);
    CHECK_NEAR(summary.a[0], 0.6, 0.2);
    CHECK(c.yield(code, 6) > c.yield(summary, 6));
    /* The global hazard is still counted, and the windows the verifies carried. */
    CHECK(c.reached(0) == 1200);
    CHECK(c.verified_at(6) >= 600);
    CHECK(c.verified_at(1) + c.verified_at(2) > 0);
    CHECK_EQ(c.verified_at(1) + c.verified_at(2) + c.verified_at(3) + c.verified_at(4) +
             c.verified_at(5) + c.verified_at(6), (int64_t)1200);

    /* A stop that went shallow comes back when the text changes: the positions it stopped
     * drafting drift toward the deepest it still drafts, so a text the drafter predicts again is
     * found without anyone drafting deep first. */
    for (int t = 0; t < 600; ++t) {
        const int d = c.window_for(summary);
        int a = 0;
        while (a < d && coin(0.95)) ++a;
        c.adapt_observe(summary, d, a);
    }
    CHECK_EQ(c.window_for(summary), 6);
}

/* A stop moves only past the hold: it is the sequence's share of the step's pass shape, and a
 * shape following every flicker of its estimate would re-record its passes for nothing
 * (runtime/ctx.h). It never goes below one draft, or the estimate could never recover. */
TEST(the_adaptive_window_moves_only_past_its_hold_and_never_below_one_draft) {
    DraftController c = adaptive_controller(6);
    DraftAdapt s;
    CHECK_EQ(c.window_for(s), 6);
    for (int t = 0; t < DraftController::kHold - 1; ++t) CHECK_EQ(c.adapt_observe(s, 6, 0), 6);
    CHECK(c.adapt_observe(s, 6, 0) < 6);                       /* the kHold-th moves */

    for (int t = 0; t < 400; ++t) c.adapt_observe(s, c.window_for(s), 0);
    CHECK_EQ(c.window_for(s), DraftController::kMinDepth);

    /* Off, the window is the flag and an observation is not taken. */
    DraftController off;
    DraftController::Params q;
    q.max_depth = 5;
    CHECK_OK(off.configure(q));
    CHECK(!off.adaptive());
    DraftAdapt w;
    CHECK_EQ(off.window_for(w), 5);
    CHECK_EQ(off.adapt_observe(w, 5, 0), 5);
    CHECK_EQ(w.depth, 0);
    off.observe(5, 2);
    CHECK_EQ(off.verified_at(5), (int64_t)0);
    off.step_time(3, 1, 12.0);                                  /* and no step is timed */
    CHECK_EQ(off.cost_samples(3, 1), (int64_t)0);

    /* Adaptive with no speculation is no policy at all. */
    DraftController zero = adaptive_controller(0);
    CHECK(!zero.adaptive());
}

/* Once steps are planned in cycles, every stop and D move on one re-evaluation cycle (the first,
 * then every kHold-th), not whenever one sequence's own hold ends: each move is a new pass shape
 * for the whole step, so sequences whose holds end on different steps would otherwise change the
 * step's shape once per sequence. The stops still follow their own estimates. */
TEST(the_adaptive_window_moves_every_stop_on_a_common_cycle) {
    DraftController c = adaptive_controller(6);
    DraftAdapt x, y;
    DraftAdapt* both[2] = { &x, &y };
    int wx = c.window_for(x), wy = c.window_for(y);
    CHECK_EQ(wx, 6);
    CHECK_EQ(wy, 6);
    int moves = 0;
    std::vector<int64_t> moved_at;
    for (int cyc = 1; cyc <= 6 * DraftController::kHold; ++cyc) {
        CHECK(c.plan_step(both, 2, 2) > 0);
        CHECK_EQ(c.cycles(), (int64_t)cyc);
        CHECK_EQ(c.reevaluated(), (cyc - 1) % DraftController::kHold == 0);
        const int nx = c.window_of(x), ny = c.window_of(y);
        if (nx != wx || ny != wy) {
            /* A window may move only on a re-evaluation. */
            CHECK(c.reevaluated());
            moved_at.push_back(cyc);
            ++moves;
        }
        wx = nx;
        wy = ny;
        /* Each verify every cycle, all drafts rejected; y starts three cycles after x, so their
         * holds end three verifies apart. */
        c.adapt_observe(x, wx, 0);
        if (cyc > 3) c.adapt_observe(y, wy, 0);
    }
    CHECK(moves > 0);
    for (int64_t at : moved_at) CHECK_EQ((at - 1) % DraftController::kHold, (int64_t)0);
    /* Both followed their own rejections all the way down, cadence or not. */
    CHECK_EQ(c.window_of(x), DraftController::kMinDepth);
    CHECK_EQ(c.window_of(y), DraftController::kMinDepth);
}

/* The step cost is measured. A key (the step's deepest window, its class of running sequences)
 * with samples is its own mean; one without borrows the nearest measured key's, scaled by the
 * prior's shape; with nothing measured it is the prior. Same times, same choice. */
TEST(the_adaptive_window_prices_a_step_from_measured_step_times) {
    DraftController c = adaptive_controller(6);
    CHECK_NEAR(c.step_cost(1, 1), 1.06, 1e-12);                /* the prior */
    CHECK_NEAR(c.step_cost(6, 1), 1.36, 1e-12);

    for (int i = 0; i < 10; ++i) c.step_time(3, 1, 12.0);
    CHECK_EQ(c.cost_samples(3, 1), (int64_t)10);
    CHECK_NEAR(c.step_cost(3, 1), 12.0, 1e-9);
    CHECK_NEAR(c.step_cost(5, 1), 12.0 * 1.30 / 1.18, 1e-9);   /* borrowed, the prior's shape */
    CHECK_NEAR(c.step_cost(3, 9), 12.0, 1e-9);                 /* the nearest class */
    CHECK_EQ(c.cost_samples(3, 9), (int64_t)0);
    /* The classes: 1, 2-3, 4-7, 8-15, 16 and up. */
    c.step_time(3, 2, 20.0);
    CHECK_NEAR(c.step_cost(3, 3), 20.0, 1e-9);
    CHECK_NEAR(c.step_cost(3, 4), 20.0, 1e-9);                 /* 4-7 borrows from 2-3 */
    c.step_time(3, 16, 40.0);
    CHECK_NEAR(c.step_cost(3, 1000), 40.0, 1e-9);
    CHECK_NEAR(c.step_cost(3, 9), 40.0, 1e-9);                 /* 8-15: the nearest, 16 and up */

    /* A step that waited on something else counts for at most four times the mean. */
    const double before = c.step_cost(3, 1);
    c.step_time(3, 1, 1.0e6);
    CHECK(c.step_cost(3, 1) <= before * 4.0);
    CHECK(c.step_cost(3, 1) > before);

    /* Nonsense is not a sample. */
    c.step_time(0, 1, 5.0);
    c.step_time(7, 1, 5.0);
    c.step_time(2, 1, -1.0);
    c.step_time(2, 0, 5.0);
    CHECK_EQ(c.cost_samples(2, 1), (int64_t)0);

    /* One sequence that accepts nearly everything: on the prior the whole window pays... */
    DraftController p = adaptive_controller(6);
    DraftAdapt s = estimate(p, 0.9, 0.9);
    DraftAdapt* one[1] = { &s };
    CHECK_EQ(p.plan_step(one, 1, 1), 6);
    /* ...and where the steps past three were measured dear, three is what pays. */
    DraftController m = adaptive_controller(6);
    const double t[7] = { 0, 10.0, 11.0, 12.0, 30.0, 30.0, 30.0 };
    for (int d = 1; d <= 6; ++d) m.step_time(d, 1, t[d]);
    DraftAdapt u = estimate(m, 0.9, 0.9);
    DraftAdapt* mu[1] = { &u };
    CHECK_EQ(m.plan_step(mu, 1, 1), 3);
    CHECK_EQ(m.window_for(u), 3);
    /* Deterministic: the same times and the same estimate give the same depth. */
    DraftController m2 = adaptive_controller(6);
    for (int d = 1; d <= 6; ++d) m2.step_time(d, 1, t[d]);
    DraftAdapt u2 = estimate(m2, 0.9, 0.9);
    DraftAdapt* mu2[1] = { &u2 };
    CHECK_EQ(m2.plan_step(mu2, 1, 1), 3);
}

/* The head depth is the step's. A serial head runs as many rounds as the step's deepest window,
 * so a sequence that accepts deep is worth deep rounds only while its neighbours' loss to them
 * (every round is a pass over every drafting row) does not outweigh it. */
TEST(the_adaptive_window_chooses_the_head_depth_over_the_whole_batch) {
    DraftController c = adaptive_controller(6);
    DraftAdapt deep = estimate(c, 0.95, 0.95);
    DraftAdapt shallow = estimate(c, 0.5, 0.15);
    CHECK_EQ(deep.depth, 6);
    CHECK_EQ(shallow.depth, 1);                 /* its second draft is emitted 7.5 % of the time */

    /* Side by side on the prior: deep rounds pay for the deep sequence, and the shallow one stops
     * at its own first draft under them. */
    DraftAdapt* two[2] = { &deep, &shallow };
    CHECK_EQ(c.plan_step(two, 2, 2), 6);
    CHECK_EQ(c.window_for(deep), 6);
    CHECK_EQ(c.window_for(shallow), 1);

    /* The same deep sequence among seven shallow ones, at a class whose steps were measured to
     * grow by three units per round: eight rows pay for the rounds, and the one that gains does not
     * repay it. Every window comes down to one. */
    DraftController b = adaptive_controller(6);
    for (int d = 1; d <= 6; ++d) b.step_time(d, 8, 10.0 + 3.0 * d);
    DraftAdapt bd = estimate(b, 0.95, 0.95);
    DraftAdapt bs[7];
    DraftAdapt* eight[8] = { &bd };
    for (int i = 0; i < 7; ++i) { bs[i] = estimate(b, 0.5, 0.15); eight[i + 1] = &bs[i]; }
    CHECK_EQ(b.plan_step(eight, 8, 8), 1);
    CHECK_EQ(b.window_for(bd), 1);
    /* Alone at its own class, unmeasured, the same sequence takes the whole window. */
    DraftController a = adaptive_controller(6);
    for (int d = 1; d <= 6; ++d) a.step_time(d, 8, 10.0 + 3.0 * d);
    DraftAdapt ad = estimate(a, 0.95, 0.95);
    DraftAdapt* lone[1] = { &ad };
    CHECK(a.plan_step(lone, 1, 1) > 1);

    /* Rows that do not draft are part of the step: they emit a token whatever D is and pay for
     * every round. Here three plain rows beside one drafting row at the same measured class. */
    DraftController r = adaptive_controller(6);
    for (int d = 1; d <= 6; ++d) r.step_time(d, 4, 10.0 + 3.0 * d);
    DraftAdapt rd = estimate(r, 0.95, 0.95);
    DraftAdapt* rone[1] = { &rd };
    const int with_plain = r.plan_step(rone, 1, 4);
    DraftController r2 = adaptive_controller(6);
    for (int d = 1; d <= 6; ++d) r2.step_time(d, 4, 10.0 + 3.0 * d);
    DraftAdapt rd2 = estimate(r2, 0.95, 0.95);
    DraftAdapt* rone2[1] = { &rd2 };
    const int alone = r2.plan_step(rone2, 1, 1);    /* class 1 unmeasured: borrows class 4-7 */
    CHECK(with_plain <= alone);

    /* D moves past a hold and a hysteresis. The first step that drafts takes the best outright;
     * after that a better depth waits kHold steps. */
    DraftController h = adaptive_controller(6);
    DraftAdapt hs = estimate(h, 0.95, 0.95);
    DraftAdapt* hone[1] = { &hs };
    CHECK_EQ(h.plan_step(hone, 1, 1), 6);
    for (int d = 1; d <= 6; ++d) h.step_time(d, 1, d <= 2 ? 10.0 : 40.0);
    for (int t = 0; t < DraftController::kHold - 1; ++t) CHECK_EQ(h.plan_step(hone, 1, 1), 6);
    CHECK_EQ(h.plan_step(hone, 1, 1), 2);
    /* No drafting sequence: D stays where it is. */
    CHECK_EQ(h.plan_step(hone, 0, 3), 2);
}

/* The flag, for a drafting head (serial or block) or prompt lookup alone. --draft-window adaptive
 * with no speculation keeps the configured depth and says so at startup. The default is the fixed
 * window. */
TEST(the_adaptive_window_is_a_flag_for_a_drafting_head_and_said_when_there_is_none) {
    {
        Fixture f;
        adaptive_fixture(f, 4);
        int st = RAD_E_STATE;
        const std::string log = info_of([&] { st = f.start(); });
        CHECK_OK(st);
        CHECK(f.sch.draft().adaptive());
        CHECK(log.find("draft depth: adaptive") != std::string::npos);
    }
    {
        Fixture f;
        adaptive_fixture(f, 4);
        f.cfg.draft_window = DraftWindow::Fixed;
        CHECK_OK(f.start());
        CHECK(!f.sch.draft().adaptive());
        Config d;
        CHECK(d.draft_window == kDraftWindowDefault);      /* the default */
    }
    /* A block drafter takes the policy with its rounds fixed. It proposes its whole block in one
     * pass, and each sequence verifies the block's prefix up to its own window: the whole block
     * while its estimate is the prior, one draft once its drafts stop being taken. Startup says so. */
    {
        Fixture f;
        adaptive_fixture(f, 4);
        f.prog.drafter.kind = RAD_DRAFT_BLOCK;
        int st = RAD_E_STATE;
        const std::string log = info_of([&] { st = f.start(); });
        CHECK_OK(st);
        CHECK(f.sch.draft().adaptive());
        CHECK(log.find("draft depth: adaptive") != std::string::npos);
        CHECK(log.find("with a block drafter") != std::string::npos);
        CHECK(log.find("the window is fixed") == std::string::npos);

        const uint64_t a = f.submit(160, 2000);
        CHECK(f.sch.step() != nullptr);
        f.commit_plain(11);
        int32_t draft[4] = { 21, 22, 23, 24 };
        CHECK_OK(f.sch.set_draft(a, draft, 4));
        CHECK_EQ(f.sch.find(a)->n_draft, 4);
        for (int t = 0; t < 64; ++t) {               /* no draft is ever taken */
            REQUIRE(f.sch.step() != nullptr);
            f.commit_plain(9);
            CHECK_OK(f.sch.set_draft(a, draft, 4));
        }
        CHECK_EQ(f.sch.find(a)->n_draft, 1);
        REQUIRE(f.sch.step() != nullptr);
        for (const StepEntry& e : f.sch.plan().e) CHECK_EQ(e.n_spec, 1);
        CHECK(f.sch.metrics().draft_adaptive);
        CHECK(f.sch.metrics().draft_verify_depth[4] > 0);
        CHECK(f.sch.metrics().draft_verify_depth[1] > 0);
    }
    /* Prompt lookup as the only drafter takes the policy as a block drafter does: each of its
     * drafts is a verify row (prompt_lookup_alone_follows_its_own_acceptance). */
    {
        Fixture f;
        adaptive_fixture(f, 4);
        f.prog.drafter.kind = RAD_DRAFT_NONE;
        f.prog.drafter.depth = 0;
        int st = RAD_E_STATE;
        const std::string log = info_of([&] { st = f.start(); });
        CHECK_OK(st);
        CHECK(f.sch.draft().adaptive());
        CHECK(log.find("--draft-window adaptive with prompt lookup only") != std::string::npos);
        CHECK(log.find("the window is fixed") == std::string::npos);

        const uint64_t a = f.submit(160, 64);
        CHECK(f.sch.step() != nullptr);
        f.commit_plain(11);
        int32_t draft[4] = { 21, 22, 23, 24 };
        CHECK_OK(f.sch.set_draft(a, draft, 4));
        CHECK_EQ(f.sch.find(a)->n_draft, 4);
        CHECK(f.sch.metrics().draft_adaptive);
    }
    {
        Fixture f;
        adaptive_fixture(f, 4);
        f.cfg.n_spec = 0;
        const std::string log = info_of([&] { CHECK_OK(f.start()); });
        CHECK(!f.sch.draft().adaptive());
        CHECK(log.find("does not speculate") != std::string::npos);
    }
}

/* Each sequence has its own stop, and the rounds follow the deepest. The step issued ahead of a
 * commit verifies, per sequence, the first rounds up to its own window, and the drafter's longer
 * proposal is cut to that count rather than refused as a mismatch. */
TEST(the_adaptive_window_is_per_sequence_and_the_rounds_follow_the_deepest) {
    Fixture f;
    adaptive_fixture(f, 4);
    CHECK_OK(f.start());
    REQUIRE(f.sch.draft().adaptive());

    const uint64_t a = f.submit(160, 2000);
    const uint64_t b = f.submit(160, 2000);
    CHECK(f.sch.step() != nullptr);
    f.commit_plain(11);

    /* `a`'s drafts are never taken and `b`'s always are. */
    int32_t draft[4] = { 21, 22, 23, 24 };
    auto commit_ab = [&]() {
        CHECK_OK(f.commit(9, 0, [&](const StepEntry& e) { return e.seq == b ? e.n_spec : 0; }));
    };
    for (int t = 0; t < 64; ++t) {
        CHECK_OK(f.sch.set_draft(a, draft, 4));
        CHECK_OK(f.sch.set_draft(b, draft, 4));
        REQUIRE(f.sch.step() != nullptr);
        commit_ab();
    }

    CHECK_OK(f.sch.set_draft(a, draft, 4));
    CHECK_OK(f.sch.set_draft(b, draft, 4));
    const RadBatch* s = f.sch.step();
    REQUIRE(s != nullptr);
    CHECK_EQ(f.sch.draft().step_depth(), 4);
    CHECK_EQ(s->n_spec, 4);
    CHECK_EQ(s->n_tok, 2 + 5);
    for (const StepEntry& e : f.sch.plan().e) CHECK_EQ(e.n_spec, e.seq == a ? 1 : 4);
    CHECK_NEAR(f.sch.metrics().draft_depth_adaptive, 2.5, 1e-6);

    /* The head runs for the deepest. */
    int rounds = 4;
    Scheduler::SerialRow rows[4];
    CHECK_EQ(f.sch.serial_begin(&rounds, rows, 4), 2);
    CHECK_EQ(rounds, 4);
    REQUIRE(f.sch.serial_batch(0, 1) != nullptr);
    for (int rd = 2; rd <= rounds; ++rd) REQUIRE(f.sch.serial_batch(rd, 1) != nullptr);

    /* The step issued ahead: `a` verifies one of the four rounds, `b` all four. */
    f.sch.find(a)->speculation_fixed = true;
    f.sch.find(b)->speculation_fixed = true;
    f.sch.expect_draft(a, rounds);
    f.sch.expect_draft(b, rounds);
    const RadBatch* nb = f.sch.step_next();
    REQUIRE(nb != nullptr);
    CHECK_EQ(nb->n_spec, 4);
    CHECK_EQ(nb->n_tok, 2 + 5);

    /* Its commit, the watermark, and the proposals published for the step already on the card:
     * four rounds' worth to both, and each keeps what its step was planned to verify. */
    commit_ab();
    f.sch.serial_end(rounds);
    CHECK_OK(f.sch.set_draft(a, draft, rounds));
    CHECK_OK(f.sch.set_draft(b, draft, rounds));
    CHECK_EQ(f.sch.find(a)->n_draft, 1);
    CHECK_EQ(f.sch.find(b)->n_draft, 4);
    f.sch.promote_next();
    for (const StepEntry& e : f.sch.plan().e) CHECK_EQ(e.n_spec, e.seq == a ? 1 : 4);
    CHECK(f.sch.metrics().draft_verify_depth[1] > 0);
    CHECK(f.sch.metrics().draft_verify_depth[4] > 0);
}

/* A new sequence starts from the finished sequences, one vote each. Pooled verifies measure deep
 * positions almost only on texts good enough to reach them; here two texts the head predicts and
 * two it does not set the prior together. Until four have finished, the fixed prior applies. */
TEST(the_adaptive_window_starts_a_sequence_from_finished_sequences_not_pooled_verifies) {
    DraftController c = adaptive_controller(6);
    /* The pooled counts a deep-drafting good text leaves: position 5 accepted 95 % of the times
     * it was reached. They do not set the prior. */
    for (int t = 0; t < 1000; ++t) c.observe(6, 6);
    CHECK_NEAR(c.prior_at(5), DraftController::kPrior, 1e-9);
    DraftAdapt fresh;
    (void)c.window_for(fresh);
    CHECK_NEAR(fresh.a[5], DraftController::kPrior, 1e-6);

    auto finished = [&](double a0, double rest) {
        DraftAdapt s = estimate(c, a0, rest);
        s.n[0] = 100;
        return s;
    };
    /* Too few verifies to be more than its own prior: not counted. */
    DraftAdapt young = finished(0.1, 0.1);
    young.n[0] = 3;
    c.adapt_retire(young);
    c.adapt_retire(finished(0.95, 0.95));
    c.adapt_retire(finished(0.95, 0.95));
    c.adapt_retire(finished(0.3, 0.2));
    CHECK_NEAR(c.prior_at(5), DraftController::kPrior, 1e-9);   /* three: not yet */
    c.adapt_retire(finished(0.3, 0.2));
    CHECK_NEAR(c.prior_at(0), (0.95 + 0.95 + 0.3 + 0.3) / 4.0, 1e-6);
    CHECK_NEAR(c.prior_at(5), (0.95 + 0.95 + 0.2 + 0.2) / 4.0, 1e-6);
    DraftAdapt next;
    (void)c.window_for(next);
    CHECK_NEAR(next.a[5], (0.95 + 0.95 + 0.2 + 0.2) / 4.0, 1e-6);
    /* An unstarted estimate is not a sequence to count. */
    c.adapt_retire(DraftAdapt{});
    CHECK_NEAR(c.prior_at(5), (0.95 + 0.95 + 0.2 + 0.2) / 4.0, 1e-6);

    /* And through the scheduler: four requests whose head drafts are all refused finish, and the
     * fifth starts at one draft where the first four started at the whole window. */
    Fixture f;
    adaptive_fixture(f, 4);
    CHECK_OK(f.start());
    std::vector<uint64_t> ids;
    for (int i = 0; i < 4; ++i) ids.push_back(f.submit(160, 48));
    REQUIRE(f.sch.step() != nullptr);
    f.commit_plain(11);
    CHECK_NEAR(f.sch.metrics().draft_depth_adaptive, 0.0, 1e-6);     /* none drafted yet */
    int32_t draft[4] = { 21, 22, 23, 24 };
    for (uint64_t id : ids) CHECK_OK(f.sch.set_draft(id, draft, 4));
    CHECK_NEAR(f.sch.metrics().draft_depth_adaptive, 4.0, 1e-6);
    for (int t = 0; t < 200 && f.sch.metrics().finished < 4; ++t) {
        for (uint64_t id : ids)
            if (f.sch.find(id)) (void)f.sch.set_draft(id, draft, 4);
        REQUIRE(f.sch.step() != nullptr);
        f.commit_plain(11);
    }
    CHECK_EQ(f.sch.metrics().finished, (int64_t)4);
    CHECK(f.sch.draft().prior_at(0) < 0.2);
    /* The step depth came down with them; a fresh sequence starting at the fixed prior would take
     * it back to four at its first cycle (the hold has long passed), and this one does not. */
    CHECK_EQ(f.sch.draft().step_depth(), 1);
    const uint64_t e = f.submit(160, 48);
    REQUIRE(f.sch.step() != nullptr);
    f.commit_plain(11);
    CHECK_OK(f.sch.set_draft(e, draft, 4));
    REQUIRE(f.sch.step() != nullptr);                  /* its first cycle chooses D */
    f.commit_plain(11);
    CHECK_EQ(f.sch.draft().step_depth(), 1);
    CHECK_OK(f.sch.set_draft(e, draft, 4));
    CHECK_EQ(f.sch.find(e)->n_draft, 1);
}

/* Prompt lookup is not the head. An n-gram fallback draft counts in the reported acceptance but
 * stays out of the sequence's estimate, which prices the head's next window: refused lookups leave
 * the window alone, refused head drafts bring it down. */
TEST(the_adaptive_window_is_not_fed_by_prompt_lookup) {
    Fixture f;
    adaptive_fixture(f, 4);
    CHECK_OK(f.start());
    REQUIRE(f.sch.draft().adaptive());

    /* A prompt that repeats, so the lookup always has a continuation to propose. */
    auto r = std::make_unique<Request>();
    r->id = f.next_id++;
    r->max_tokens = 2000;
    r->prompt.resize(160);
    for (int i = 0; i < 160; ++i) r->prompt[(size_t)i] = 100 + i % 8;
    const uint64_t a = r->id;
    CHECK_OK(f.sch.add(std::move(r)));
    REQUIRE(f.sch.step() != nullptr);
    f.commit_plain(100);                               /* the pattern goes on */

    int lookups = 0;
    for (int t = 0; t < 4 * DraftController::kHold; ++t) {
        REQUIRE(f.sch.step() != nullptr);              /* nothing published: the lookup fills */
        const StepEntry& e = f.sch.plan().e[0];
        if (e.n_spec > 0) {
            CHECK(e.ngram);
            CHECK(e.n_spec <= f.sch.draft().step_window());
            ++lookups;
        }
        f.commit_plain(100 + (t + 1) % 8);             /* every lookup refused */
    }
    CHECK(lookups >= 2 * DraftController::kHold);
    const SchedMetrics m = f.sch.metrics();
    CHECK(m.draft_tokens > 0);                         /* reported, as ever */
    CHECK(m.draft_pos_reached[0] >= lookups);
    CHECK_EQ(m.draft_accepted, (int64_t)0);
    CHECK_NEAR(m.draft_depth_adaptive, 4.0, 1e-6);     /* the head's window did not move */

    /* The head's own refusals are what move it. */
    int32_t draft[4] = { 21, 22, 23, 24 };
    for (int t = 0; t < 4 * DraftController::kHold; ++t) {
        CHECK_OK(f.sch.set_draft(a, draft, 4));
        REQUIRE(f.sch.step() != nullptr);
        CHECK(!f.sch.plan().e[0].ngram);
        f.commit_plain(100 + (t + 1) % 8);
    }
    CHECK_NEAR(f.sch.metrics().draft_depth_adaptive, 1.0, 1e-6);
}

/* With prompt lookup the only drafter, its drafts are what the adaptive window measures: refused
 * lookups bring each sequence's window, and the lookup's proposals, down to one draft. */
TEST(prompt_lookup_alone_follows_its_own_acceptance) {
    Fixture f;
    adaptive_fixture(f, 4);
    f.prog.drafter.kind = RAD_DRAFT_NONE;
    f.prog.drafter.depth = 0;
    CHECK_OK(f.start());
    REQUIRE(f.sch.draft().adaptive());

    auto r = std::make_unique<Request>();
    r->id = f.next_id++;
    r->max_tokens = 2000;
    r->prompt.resize(160);
    for (int i = 0; i < 160; ++i) r->prompt[(size_t)i] = 100 + i % 8;
    CHECK_OK(f.sch.add(std::move(r)));
    REQUIRE(f.sch.step() != nullptr);
    f.commit_plain(100);

    int first = 0, last = 0, lookups = 0;
    for (int t = 0; t < 6 * DraftController::kHold; ++t) {
        REQUIRE(f.sch.step() != nullptr);
        const StepEntry& e = f.sch.plan().e[0];
        if (e.n_spec > 0) {
            CHECK(e.ngram);
            /* What the pattern says comes next, the period continued. */
            CHECK_EQ(e.draft[0], 100 + (t + 1) % 8);
            if (!first) first = e.n_spec;
            last = e.n_spec;
            ++lookups;
        }
        f.commit_plain(100 + (t + 1) % 8);             /* every lookup refused */
    }
    CHECK_EQ(lookups, 6 * DraftController::kHold);
    CHECK_EQ(first, 4);
    CHECK_EQ(last, 1);
    CHECK_NEAR(f.sch.metrics().draft_depth_adaptive, 1.0, 1e-6);
}

/* ------------------------------------------------------------------ prompt lookup's verify gate */
/* A held proposal is scored against the text that follows, as a verify would have scored it: its
 * accepted count is the common prefix. One proposal at a time; the next is taken once it ends. */
TEST(the_lookup_gate_scores_a_held_proposal_against_the_text_that_follows) {
    LookupGate g;
    g.configure(4);
    LookupSeq q;
    /* The priors: a short match waits, a long one drafts. */
    CHECK_NEAR(g.expect(q, 0, 4), 4 * LookupGate::kPriorShort, 1e-6);
    CHECK_NEAR(g.expect(q, 1, 4), 4 * LookupGate::kPriorLong, 1e-6);
    CHECK_EQ(LookupGate::class_of(LookupGate::kLongMatch - 1), 0);
    CHECK_EQ(LookupGate::class_of(LookupGate::kLongMatch), 1);

    std::vector<int32_t> text(10, 1);                  /* the sequence so far: 10 tokens */
    TokenSeq ts;
    auto view = [&]() {
        ts.a = text.data();
        ts.na = (int64_t)text.size();
    };
    const int32_t prop[4] = { 5, 6, 7, 8 };
    g.offer(q, 10, prop, 4, 2);
    g.held(q, 4);
    const int32_t other[4] = { 40, 41, 42, 43 };
    g.offer(q, 10, other, 4, 9);                       /* pending already: counted, not taken */
    CHECK_EQ(q.proposed, (int64_t)2);
    CHECK_EQ(q.pend_cls, 0);

    text.push_back(5);                                 /* the first came true; no verdict yet */
    view();
    g.advance(q, ts);
    CHECK(q.pend_pos >= 0);
    CHECK_NEAR(q.s[0][0], 0.0, 1e-6);
    text.push_back(6);
    text.push_back(9);                                 /* two came true, the third did not */
    view();
    g.advance(q, ts);
    CHECK(q.pend_pos < 0);
    /* The prior weighs two proposals: the first evaluated moves each position a third. */
    const double w = 1.0 / (LookupGate::kPriorWeight + 1.0);
    CHECK_NEAR(q.s[0][0], w, 1e-6);
    CHECK_NEAR(q.s[0][1], w, 1e-6);
    CHECK_NEAR(q.s[0][2], 0.0, 1e-6);
    CHECK_NEAR(q.s[0][3], 0.0, 1e-6);
    CHECK_NEAR(q.s[1][0], LookupGate::kPriorLong, 1e-6);   /* the other class untouched */
    CHECK_EQ(q.held_hits, (int64_t)2);
    CHECK_EQ(g.held_hits(), (int64_t)2);
    CHECK_EQ(g.held_count(), (int64_t)1);
    CHECK_EQ(g.held_drafts(), (int64_t)4);

    /* A proposal that comes true whole ends at its last token; a verified one counts no held
     * hits but feeds the estimate the same way. */
    const int64_t at = (int64_t)text.size();
    const int32_t whole[4] = { 11, 12, 13, 14 };
    g.offer(q, at, whole, 4, 3);
    for (int32_t t : whole) text.push_back(t);
    view();
    g.advance(q, ts);
    CHECK(q.pend_pos < 0);
    CHECK(q.s[0][3] > 0.0f);
    CHECK_EQ(q.held_hits, (int64_t)2);

    /* Evidence is what moves a short match into drafting: a run of proposals that come true. */
    LookupGate g2;
    g2.configure(4);
    LookupSeq r;
    CHECK(!g2.pays(g2.expect(r, 0, 4), 4, 1, 1.0));
    std::vector<int32_t> s2(4, 1);
    for (int i = 0; i < 6; ++i) {
        const int32_t p2[4] = { 2, 3, 4, 5 };
        g2.offer(r, (int64_t)s2.size(), p2, 4, 2);
        for (int32_t t : p2) s2.push_back(t);
        TokenSeq t2;
        t2.a = s2.data();
        t2.na = (int64_t)s2.size();
        g2.advance(r, t2);
    }
    CHECK(g2.expect(r, 0, 4) > 2.9);   /* 6 / (6 + 2) a position */
    CHECK(g2.pays(g2.expect(r, 0, 4), 4, 1, 1.0));
}

/* What a verify costs: the measured step time at the step's rows with the drafts against without
 * them; between timed row counts a line, outside them the nearest scaled by the prior's shape. */
TEST(the_lookup_gate_prices_a_verify_by_measured_step_times) {
    LookupGate g;
    g.configure(4);
    /* Untimed: the prior shape, 6% a row, so a whole window pays at a quarter of a token. */
    CHECK_NEAR(g.step_cost(5) / g.step_cost(1), 1.0 + 4 * LookupGate::kRowCost, 1e-9);
    CHECK(g.pays(0.3, 4, 1, 1.0));
    CHECK(!g.pays(0.2, 4, 1, 1.0));
    CHECK(!g.pays(0.0, 4, 1, 1.0));

    /* One row timed: a verify is priced off it on the prior's shape. */
    for (int i = 0; i < 8; ++i) g.step_time(1, 10.0);
    CHECK_EQ(g.cost_samples(1), (int64_t)8);
    CHECK_NEAR(g.step_cost(5), 10.0 * (1.0 + 4 * LookupGate::kRowCost), 1e-9);

    /* Both timed: 2.5x for four drafts (a MoE reading each row's experts). 1 + E must beat it. */
    for (int i = 0; i < 8; ++i) g.step_time(5, 25.0);
    CHECK_NEAR(g.step_cost(5), 25.0, 1e-9);
    CHECK_NEAR(g.step_cost(3), 17.5, 1e-9);            /* between: the line */
    CHECK(!g.pays(1.4, 4, 1, 1.0));
    CHECK(g.pays(1.6, 4, 1, 1.0));
    /* Past the last timed count: the prior's shape from there. */
    CHECK_NEAR(g.step_cost(9), 25.0 * (1.0 + 8 * LookupGate::kRowCost) /
                                   (1.0 + 4 * LookupGate::kRowCost), 1e-9);
    /* In a step of eight rows already expecting eight tokens, the same drafts weigh against the
     * whole step: marginal cost over the step's rate. */
    for (int i = 0; i < 8; ++i) g.step_time(8, 30.0);
    for (int i = 0; i < 8; ++i) g.step_time(12, 36.0);
    CHECK(!g.pays(1.5, 4, 8, 8.0));                    /* 1.5 / 8 < 36 / 30 - 1 */
    CHECK(g.pays(1.7, 4, 8, 8.0));

    /* A step that waited on something else counts as at most four times the mean. */
    g.step_time(1, 1000.0);
    CHECK(g.step_cost(1) < 10.0 + 40.0 / 8.0);
    /* Junk is ignored. */
    g.step_time(0, 5.0);
    g.step_time(2, -1.0);
    CHECK_EQ(g.cost_samples(2), (int64_t)0);
    /* Wide steps share keys in bands of 32 rows past 128. */
    g.step_time(200, 80.0);
    g.step_time(210, 90.0);
    CHECK_EQ(g.cost_samples(205), (int64_t)2);
}

/* The index says how far the match behind a proposal runs back, up to the cap. */
TEST(prompt_lookup_reports_how_far_its_match_runs_back) {
    NgramIndex ix;
    /* 1 2 3 4 5 6 7 8 9 | 30 31 | 5 6 7 8 9: the last four match 5 6 7 8 9 at its first place,
     * which runs five back; 30 31 then follows. */
    std::vector<int32_t> s = { 1, 2, 3, 4, 5, 6, 7, 8, 9, 30, 31, 5, 6, 7, 8, 9 };
    TokenSeq ts;
    ts.a = s.data();
    ts.na = (int64_t)s.size();
    int32_t out[4];
    int m = -1;
    CHECK_EQ(ix.propose(ts, 2, 4, 4, out, &m, 8), 4);
    CHECK_EQ(out[0], 30);
    CHECK_EQ(m, 5);
    /* A copy that runs back further is cut at the cap. */
    std::vector<int32_t> c;
    for (int i = 0; i < 20; ++i) c.push_back(100 + i);
    for (int i = 0; i < 12; ++i) c.push_back(100 + i);
    TokenSeq tc;
    tc.a = c.data();
    tc.na = (int64_t)c.size();
    NgramIndex ic;
    CHECK_EQ(ic.propose(tc, 2, 4, 4, out, &m, 8), 4);
    CHECK_EQ(out[0], 112);
    CHECK_EQ(m, 8);
    /* Without the out-parameter nothing changes. */
    NgramIndex id;
    CHECK_EQ(id.propose(tc, 2, 4, 4, out), 4);
}

namespace {
/* A lookup-only deployment (no draft head) at window `depth`, the fixed window (the default). */
void lookup_fixture(Fixture& f, int depth) {
    f.build(/*blocks=*/4096, /*states=*/64);
    f.cfg.n_spec = depth;
    f.prog.drafter.kind = RAD_DRAFT_NONE;
    f.prog.drafter.depth = 0;
}
}  /* namespace */

/* Prompt lookup alone, the gate on by default. Text that copies a stretch it has seen drafts at
 * once and keeps drafting while its drafts come true; text that only repeats bigrams it has seen,
 * whose proposals do not come true, is never verified, yet every proposal is still scored; and a
 * reply that turns from the second kind into the first drafts as soon as it does. The text is
 * the same either way: the emitted token is the fixture's, whatever was verified. */
TEST(prompt_lookup_alone_holds_back_proposals_that_do_not_pay) {
    Fixture f;
    lookup_fixture(f, 4);
    std::string log = info_of([&]() { CHECK_OK(f.start()); });
    CHECK(log.find("prompt lookup: a proposal is verified when") != std::string::npos);
    CHECK(!f.sch.draft().adaptive());

    /* A copy: an 8-token period, 160 tokens of it; the reply goes on with it. */
    auto r = std::make_unique<Request>();
    r->id = f.next_id++;
    r->max_tokens = 2000;
    r->prompt.resize(160);
    for (int i = 0; i < 160; ++i) r->prompt[(size_t)i] = 100 + i % 8;
    CHECK_OK(f.sch.add(std::move(r)));
    REQUIRE(f.sch.step() != nullptr);
    f.commit_plain(100);
    f.sch.step_finished();                               /* a prefill step: not a sample */
    for (int64_t rows = 1; rows <= 5; ++rows)
        CHECK_EQ(f.sch.lookup_gate().cost_samples(rows), (int64_t)0);
    int64_t pos = 161;                                   /* the next token's place in the period */
    auto truth = [&](int64_t p) { return (int32_t)(100 + p % 8); };
    int verified = 0;
    for (int t = 0; t < 24; ++t) {
        REQUIRE(f.sch.step() != nullptr);
        const StepEntry& e = f.sch.plan().e[0];
        int32_t a = 0;
        if (e.n_spec > 0) {
            CHECK(e.ngram);
            ++verified;
            while (a < e.n_spec && e.draft[a] == truth(pos + a)) ++a;
        }
        CHECK_OK(f.commit(truth(pos + a), 0, [a](const StepEntry&) { return a; }));
        f.sch.step_finished();                           /* a decode step of 1 + 4 rows, timed */
        pos += a + 1;
    }
    CHECK_EQ(verified, 24);
    CHECK_EQ(f.sch.lookup_gate().cost_samples(5), (int64_t)24);
    SchedMetrics m = f.sch.metrics();
    CHECK_EQ(m.lookup_held, (int64_t)0);
    CHECK_EQ(m.lookup_proposals, (int64_t)24);
    CHECK_EQ(m.draft_accepted, m.draft_tokens);

    /* Recurring bigrams: the prompt holds every pair of the reply 200, 201, 202, ... followed by
     * a 50, so after each token the lookup proposes 50 on a two-token match, and it never comes
     * true. */
    Fixture g;
    lookup_fixture(g, 4);
    CHECK_OK(g.start());
    auto q = std::make_unique<Request>();
    q->id = g.next_id++;
    q->max_tokens = 2000;
    for (int i = 0; i < 60; ++i) {
        q->prompt.push_back(200 + i);
        q->prompt.push_back(201 + i);
        q->prompt.push_back(50);
    }
    q->prompt.push_back(199);
    CHECK_OK(g.sch.add(std::move(q)));
    REQUIRE(g.sch.step() != nullptr);
    g.commit_plain(200);
    int proposals = 0;
    for (int t = 0; t < 40; ++t) {
        REQUIRE(g.sch.step() != nullptr);
        CHECK_EQ(g.sch.plan().e[0].n_spec, 0);           /* held, every one */
        g.commit_plain(201 + t);
        ++proposals;
    }
    m = g.sch.metrics();
    CHECK_EQ(m.draft_tokens, (int64_t)0);
    CHECK(m.lookup_proposals >= proposals - 1);
    CHECK_EQ(m.lookup_held, m.lookup_proposals);
    CHECK_EQ(m.lookup_held_drafts, 4 * m.lookup_held);
    CHECK_EQ(m.lookup_held_hits, (int64_t)0);

    /* The reply now copies its own stretch 201.. from the start: a long match, drafted at once. */
    std::vector<int32_t> copy;
    for (int i = 0; i < 40; ++i) copy.push_back(200 + i);
    size_t k = 0;
    int drafted_steps = 0, steps = 0;
    while (k < copy.size() && steps < 40) {
        REQUIRE(g.sch.step() != nullptr);
        const StepEntry& e = g.sch.plan().e[0];
        int32_t a = 0;
        if (e.n_spec > 0) {
            ++drafted_steps;
            while (a < e.n_spec && k + (size_t)a < copy.size() &&
                   e.draft[a] == copy[k + (size_t)a])
                ++a;
        }
        CHECK_OK(g.commit(copy[std::min(k + (size_t)a, copy.size() - 1)], 0,
                          [a](const StepEntry&) { return a; }));
        k += (size_t)a + 1;
        ++steps;
    }
    CHECK(drafted_steps > 0);
    CHECK(g.sch.metrics().draft_accepted > 0);
}

namespace {
/* Prompt lookup by scanning: the longest pattern first, its latest earlier occurrence, the
 * proposal continued past the end with its own tokens. The index must answer exactly this. */
int scan_propose(const std::vector<int32_t>& s, int nmin, int nmax, int depth, int32_t* out) {
    const int64_t L = (int64_t)s.size();
    if (L < 2) return 0;
    for (int n = (int)std::min<int64_t>(nmax, L - 1); n >= nmin; --n)
        for (int64_t e = L - 2; e >= n - 1; --e) {
            bool ok = true;
            for (int k = 0; k < n && ok; ++k) ok = s[(size_t)(e - k)] == s[(size_t)(L - 1 - k)];
            if (!ok) continue;
            for (int d = 0; d < depth; ++d) {
                const int64_t i = e + 1 + d;
                out[d] = i < L ? s[(size_t)i] : out[i - L];
            }
            return depth;
        }
    return 0;
}
}  /* namespace */

/* The index against the scan, over sequences grown a few tokens at a time across the prompt /
 * output seam, on alphabets small enough to repeat often and large enough to miss, at several
 * pattern ranges; then a change of range and a shorter sequence, which rebuild it. */
TEST(prompt_lookup_index_answers_what_a_scan_answers) {
    uint32_t rng = 12345;
    auto next = [&](uint32_t mod) { rng = rng * 1664525u + 1013904223u; return (rng >> 8) % mod; };
    const int kRanges[][2] = { { 1, 1 }, { 1, 4 }, { 2, 4 }, { 3, 7 }, { 15, 15 } };
    int64_t hits = 0, misses = 0;
    for (const uint32_t alphabet : { 2u, 5u, 40u, 3000u }) {
        for (const auto& rg : kRanges) {
            std::vector<int32_t> seq;
            const int64_t np = 50 + next(200);
            NgramIndex ix;
            ix.reset(7);
            while (seq.size() < 1500) {
                const int add = 1 + (int)next(6);
                for (int k = 0; k < add; ++k) {
                    /* Runs and copies as well as noise, so long patterns recur. */
                    if (seq.size() > 20 && next(4) == 0) {
                        const size_t from = next((uint32_t)seq.size() - 10);
                        for (int c = 0; c < 6; ++c) seq.push_back(seq[from + (size_t)c]);
                    } else {
                        seq.push_back((int32_t)next(alphabet));
                    }
                }
                TokenSeq ts;
                ts.a = seq.data();
                ts.na = std::min<int64_t>(np, (int64_t)seq.size());
                ts.b = seq.data() + ts.na;
                ts.nb = (int64_t)seq.size() - ts.na;
                int32_t want[8] = {}, got[8] = {};
                const int depth = 1 + (int)next(8);
                const int w = scan_propose(seq, rg[0], rg[1], depth, want);
                const int g = ix.propose(ts, rg[0], rg[1], depth, got);
                CHECK_EQ(g, w);
                if (g == w) CHECK(std::memcmp(got, want, sizeof(int32_t) * (size_t)w) == 0);
                (w ? hits : misses) += 1;
            }
            CHECK_EQ(ix.indexed(), (int64_t)seq.size() - 1);
            CHECK(ix.bytes() <= (size_t)(16 * (rg[1] - rg[0] + 1)) * seq.size() + 8192);
        }
    }
    CHECK(hits > 100);
    CHECK(misses > 100);

    /* Another range, then a shorter sequence (another request in the slot): both rebuild. */
    std::vector<int32_t> a = { 1, 2, 3, 9, 1, 2, 3 };
    TokenSeq ta{ a.data(), (int64_t)a.size(), nullptr, 0 };
    NgramIndex ix;
    int32_t out[4] = {};
    CHECK_EQ(ix.propose(ta, 2, 4, 2, out), 2);
    CHECK_EQ(out[0], 9);
    CHECK_EQ(out[1], 1);
    CHECK_EQ(ix.propose(ta, 4, 4, 2, out), 0);         /* no 4-gram recurs */
    std::vector<int32_t> b = { 5, 6, 5 };
    TokenSeq tb{ b.data(), (int64_t)b.size(), nullptr, 0 };
    CHECK_EQ(ix.propose(tb, 1, 4, 3, out), 3);         /* period 2, continued: 6 5 6 */
    CHECK_EQ(out[0], 6);
    CHECK_EQ(out[1], 5);
    CHECK_EQ(out[2], 6);
}

/* A prompt indexed ahead of its first lookup (NgramIndex::prepare) is the index that lookup would
 * have built: every later proposal is the same, and the first one adds only what the sequence
 * grew by since, not the prompt again. */
TEST(prompt_lookup_continues_an_index_prepared_from_the_prompt) {
    uint32_t rng = 777;
    auto next = [&](uint32_t mod) { rng = rng * 1664525u + 1013904223u; return (rng >> 8) % mod; };
    for (const uint32_t alphabet : { 3u, 30u, 3000u }) {
        std::vector<int32_t> seq;
        for (int i = 0; i < 2000; ++i) {
            if (i > 40 && next(5) == 0) {
                const size_t from = next((uint32_t)seq.size() - 12);
                for (int c = 0; c < 8; ++c) seq.push_back(seq[from + (size_t)c]);
            } else {
                seq.push_back((int32_t)next(alphabet));
            }
        }
        const int64_t np = 1200;
        NgramIndex lazy, ready;
        lazy.reset(9);
        TokenSeq prompt{ seq.data(), np, nullptr, 0 };
        ready.prepare(9, prompt, 2, 4, np - 1);
        CHECK_EQ(ready.indexed(), np - 1);
        const int64_t prepared = ready.inserts();
        for (int64_t len = np + 1; len <= (int64_t)seq.size(); len += 1 + (int64_t)next(4)) {
            TokenSeq ts{ seq.data(), np, seq.data() + np, len - np };
            int32_t a[8] = {}, b[8] = {};
            int ma = -1, mb = -1;
            const int na = lazy.propose(ts, 2, 4, 8, a, &ma, 8);
            const int nb = ready.propose(ts, 2, 4, 8, b, &mb, 8);
            CHECK_EQ(na, nb);
            CHECK_EQ(ma, mb);
            if (na == nb) CHECK(std::memcmp(a, b, sizeof(int32_t) * (size_t)na) == 0);
            /* One position's three n-grams, not the prompt's. */
            if (len == np + 1) CHECK_EQ(ready.inserts() - prepared, 3);
        }
        CHECK_EQ(ready.indexed(), lazy.indexed());
        CHECK_EQ(ready.inserts(), lazy.inserts());
    }
}

/* With prompt lookup as the only drafter a prompt is indexed on the thread that adds it, so the
 * first decode step's lookup does not index the whole context under the step lock: only while the
 * request will be admitted at once, so a deep queue holds no tables. With a draft head, which
 * leaves lookup to the sequences it declines, nothing is built ahead. */
TEST(prompt_lookup_indexes_a_prompt_on_the_thread_that_adds_it) {
    {
        Fixture f;
        f.build();
        f.cfg.n_spec = 4;
        f.cfg.max_seqs = 2;
        CHECK_OK(f.start());
        const uint64_t a = f.submit(600, 8), b = f.submit(400, 8), c = f.submit(300, 8);
        CHECK_EQ(f.sch.ngram_indexed(a), 599ll);
        CHECK_EQ(f.sch.ngram_indexed(b), 399ll);
        CHECK_EQ(f.sch.ngram_indexed(c), 0ll);      /* two wait for the two slots: not ahead */
        /* Through its prefill to its first decode step, whose lookup adds the rest. */
        for (int k = 0; k < 8 && f.sch.find(a)->output.size() < 2; ++k) {
            REQUIRE(f.sch.step() != nullptr);
            f.commit_plain();
        }
        CHECK_EQ(f.sch.ngram_indexed(a), (int64_t)f.sch.find(a)->prompt.size() +
                                         (int64_t)f.sch.find(a)->output.size() - 2);
    }
    {
        Fixture f;
        f.build();
        f.cfg.n_spec = 0;                           /* no speculation at all */
        CHECK_OK(f.start());
        CHECK_EQ(f.sch.ngram_indexed(f.submit(600, 8)), 0ll);
    }
    {
        /* add_all, as the server adds: each request in turn against the slots left. */
        Fixture f;
        f.build();
        f.cfg.n_spec = 4;
        f.cfg.max_seqs = 2;
        CHECK_OK(f.start());
        std::unique_ptr<Request> rs[3] = { f.request(200, 8), f.request(200, 8),
                                           f.request(200, 8) };
        const uint64_t ids[3] = { rs[0]->id, rs[1]->id, rs[2]->id };
        int rc[3] = {};
        f.sch.add_all(rs, 3, rc);
        for (int i = 0; i < 3; ++i) CHECK_OK(rc[i]);
        CHECK_EQ(f.sch.ngram_indexed(ids[0]), 199ll);
        CHECK_EQ(f.sch.ngram_indexed(ids[1]), 199ll);
        CHECK_EQ(f.sch.ngram_indexed(ids[2]), 0ll);
    }
}

/* A lookup costs the n-grams the last commit added, not a pass over the context: over a 400k-token
 * prompt that never repeats a 2-gram, the first lookup indexes it once and the next thousand
 * lookups, a token apart, together take a small fraction of that. */
TEST(prompt_lookup_does_not_scan_the_context) {
    std::vector<int32_t> seq;
    seq.reserve(401000);
    for (int i = 0; i < 400000; ++i) seq.push_back(i);   /* every token distinct: always a miss */
    NgramIndex ix;
    int32_t out[8];
    TokenSeq ts{ seq.data(), (int64_t)seq.size(), nullptr, 0 };
    const auto t0 = std::chrono::steady_clock::now();
    CHECK_EQ(ix.propose(ts, 2, 4, 8, out), 0);
    const auto t1 = std::chrono::steady_clock::now();
    for (int i = 0; i < 1000; ++i) {
        seq.push_back(1000000 + i);
        TokenSeq t2{ seq.data(), (int64_t)seq.size(), nullptr, 0 };
        CHECK_EQ(ix.propose(t2, 2, 4, 8, out), 0);
    }
    const auto t2 = std::chrono::steady_clock::now();
    const double build = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const double steps = std::chrono::duration<double, std::milli>(t2 - t1).count();
    fprintf(stderr, "    index 400k tokens: %.1f ms; 1000 lookups after: %.3f ms (%.1f MiB)\n", build,
            steps, (double)ix.bytes() / 1048576.0);
    CHECK(steps < build);
    CHECK_EQ(ix.indexed(), (int64_t)seq.size() - 1);
}

/* The scheduler's half of the cost: a decode step that verified drafts is timed at its deepest
 * window and row count, and the next cycle's head depth reads it. Measured dear past one round at
 * two rows, both windows (and the rounds) come down to one. */
TEST(the_adaptive_window_times_its_steps_and_the_next_cycle_reads_them) {
    Fixture f;
    adaptive_fixture(f, 4);
    CHECK_OK(f.start());
    REQUIRE(f.sch.draft().adaptive());

    const uint64_t a = f.submit(160, 2000);
    const uint64_t b = f.submit(160, 2000);
    /* Every draft taken, so both stops stay at the whole window and only the cost moves D. */
    auto commit_all = [&]() {
        CHECK_OK(f.commit(9, 0, [](const StepEntry& e) { return e.is_prefill ? 0 : e.n_spec; }));
    };
    REQUIRE(f.sch.step() != nullptr);                  /* both prompts */
    commit_all();
    f.sch.step_finished();                             /* a prefill step: not a sample */
    for (int d = 1; d <= 4; ++d) CHECK_EQ(f.sch.draft().cost_samples(d, 2), (int64_t)0);

    int32_t draft[4] = { 21, 22, 23, 24 };
    CHECK_OK(f.sch.set_draft(a, draft, 4));
    CHECK_OK(f.sch.set_draft(b, draft, 4));
    REQUIRE(f.sch.step() != nullptr);
    CHECK_EQ(f.sch.plan().n_spec, 4);
    commit_all();
    f.sch.step_finished();
    CHECK_EQ(f.sch.draft().cost_samples(4, 2), (int64_t)1);

    /* The hold, then a cycle that reads steps past one round as four times dearer. */
    for (int d = 1; d <= 4; ++d)
        for (int i = 0; i < 64; ++i) f.sch.draft().step_time(d, 2, d == 1 ? 10.0 : 40.0);
    for (int t = 0; t < DraftController::kHold + 1; ++t) {
        CHECK_OK(f.sch.set_draft(a, draft, 4));
        CHECK_OK(f.sch.set_draft(b, draft, 4));
        REQUIRE(f.sch.step() != nullptr);
        commit_all();
    }
    CHECK_EQ(f.sch.draft().step_depth(), 1);
    CHECK_OK(f.sch.set_draft(a, draft, 4));
    CHECK_OK(f.sch.set_draft(b, draft, 4));
    REQUIRE(f.sch.step() != nullptr);
    for (const StepEntry& e : f.sch.plan().e) CHECK_EQ(e.n_spec, 1);
    int rounds = 4;
    Scheduler::SerialRow rows[4];
    CHECK_EQ(f.sch.serial_begin(&rounds, rows, 4), 2);
    CHECK_EQ(rounds, 1);
    f.sch.serial_end(0);
    CHECK_NEAR(f.sch.metrics().draft_depth_adaptive, 1.0, 1e-6);
}

/* ================================================================== the step path */
/* The single-sequence decode floor the dashboard reads. Timing is real wall clock, so the
 * assertions hold on any machine: a step of a shape that must not sample leaves the floor at zero
 * (a min only goes down, so a wrong sample must be caught while the floor is unset), and a
 * single-sequence step sets it. */
TEST(the_decode_floor_estimator_does_not_latch_a_degenerate_bracket) {
    /* A synthetic stream: the fixture runs steps in microseconds and cannot produce a degenerate
     * 1.34 ms bracket among 15 ms steps. */
    using Est = rad::DecodeFloor;

    /* A min over raw brackets would latch a single degenerate sample; a min over window means
     * dilutes it with the steps sharing its window. */
    {
        Est est;
        const int64_t real = 15'000'000, degenerate = 1'340'000;
        est.update(degenerate);                    /* same degenerate, same position */
        for (int i = 0; i < 500; ++i) est.update(real);
        const int64_t floor = est.best();
        CHECK(floor > 0);
        CHECK(floor > degenerate);                 /* did NOT latch the degenerate */
        CHECK(floor >= real * 3 / 4 && floor <= real);
    }

    /* A high rate of degenerates (one in four; a checkpoint every 256 tokens makes them recur):
     * the floor must track the real step time, not merely beat the degenerate. */
    {
        Est est;
        const int64_t real = 15'000'000, degenerate = 1'340'000;
        for (int i = 0; i < 400; ++i) est.update((i % 4 == 0) ? degenerate : real);
        const int64_t floor = est.best();
        CHECK(floor >= real * 90 / 100);           /* tracks the real step, not the poison */
        CHECK(floor <= real);
    }

    /* A steady stream with no degenerates: the floor equals the true floor. */
    {
        Est est;
        const int64_t real = 14'500'000;
        for (int i = 0; i < 200; ++i) est.update(real);
        CHECK_EQ(est.best(), real);
    }
}

TEST(the_decode_floor_rejects_degenerate_brackets_so_the_floor_is_the_true_floor) {
    /* Window means dilute a lone degenerate but not a recurrent one. At a ~1.4% degenerate rate
     * (a decode step issued ahead behind a long host commit: prefill, or a KV checkpoint) a min
     * over hundreds of windows catches one holding two or three, and lands ~10% below the true
     * floor. So a candidate far below the running mean of accepted steps is rejected: degenerates
     * sit at ~9% of the mean and real steps at ~96%, and the 0.5 threshold is the gap's midpoint. */
    using Est = rad::DecodeFloor;
    const int64_t true_floor = 14'400'000, typical = 15'000'000, degen = 1'340'000;

    /* ~1.4% degenerates, the rest jittered between the true floor and the typical step. The
     * floor must land near the true floor, not the contaminated window mean. */
    Est est;
    uint32_t rng = 12345;
    for (int i = 0; i < 400 * Est::kWindow; ++i) {
        rng = rng * 1664525u + 1013904223u;
        const bool d = ((rng >> 16) % 1000u) < 14u;                 /* ~1.4% */
        int64_t ns;
        if (d) ns = degen;
        else {
            rng = rng * 1664525u + 1013904223u;
            ns = true_floor + (int64_t)((rng >> 8) % (typical - true_floor + 1));  /* floor..typical */
        }
        est.update(ns);
    }
    const int64_t floor = est.best();
    /* Within 5% of the true floor. The un-rejected estimator lands ~10% low here, so this fails
     * without the rejection gate. */
    CHECK(floor >= true_floor * 95 / 100);
    CHECK(floor <= true_floor * 115 / 100);

    /* The gate needs a window of accepted samples before it can judge one, so a degenerate first
     * window must be recorded by neither side, or the floor latches an unreachable value. */
    {
        Est est;
        for (int i = 0; i < Est::kWindow; ++i) est.update(degen);   /* whole first window poisoned */
        CHECK_EQ(est.best(), (int64_t)0);
        CHECK_EQ(est.recent(), (int64_t)0);
        for (int i = 0; i < 40 * Est::kWindow; ++i) est.update(typical);
        CHECK(est.best() >= typical * 95 / 100);   /* floor came from a gated window, not bootstrap */
    }

    /* The gate does not reject real steps: a clean stream records the true floor. */
    Est clean;
    for (int i = 0; i < 100 * Est::kWindow; ++i) clean.update(true_floor);
    CHECK_EQ(clean.best(), true_floor);
}

TEST(the_decode_floor_reports_a_recent_window_for_like_for_like_drift) {
    /* "How fast now" against "how fast ever" from different instruments (the engine's floor, the
     * browser's per-poll mean) disagree by order statistics alone: a min over hundreds of windows
     * sits below a min over the last sixty samples on a flat engine. So the engine reports both
     * sides from the same stream and window size. */
    using Est = rad::DecodeFloor;
    const int64_t base = 15'000'000;

    /* A steady engine with realistic run-to-run jitter: the recent window and the floor are both
     * window means of the same population, so they must agree closely. */
    {
        Est est;
        for (int i = 0; i < 400 * Est::kWindow; ++i) {
            const int64_t jitter = ((i % 7) - 3) * 200'000;      /* +/- 0.6 ms, deterministic */
            est.update(base + jitter);
        }
        const int64_t floor = est.best(), recent = est.recent();
        CHECK(floor > 0);
        CHECK(recent > 0);
        /* The gap must be small: the deadband is sized against it. */
        const int64_t gap_pct = 100 * (recent - floor) / floor;
        CHECK(gap_pct < 3);
    }

    /* A degraded engine: the recent window rises and the floor keeps the best. */
    {
        Est est;
        for (int i = 0; i < 200 * Est::kWindow; ++i) est.update(base);
        const int64_t floor = est.best();
        for (int i = 0; i < 20 * Est::kWindow; ++i) est.update(base * 6 / 5);   /* 20% slower */
        const int64_t recent = est.recent();
        CHECK(recent > floor * 115 / 100);
        /* The floor does not follow the degradation. */
        CHECK_EQ(est.best(), floor);
    }

    /* Before any window completes there is no recent reading -- the page must not divide by it. */
    {
        Est est;
        for (int i = 0; i < Est::kWindow - 1; ++i) est.update(base);
        CHECK_EQ(est.recent(), (int64_t)0);
        est.update(base);                        /* completes window 1: the un-gated warmup */
        CHECK_EQ(est.recent(), (int64_t)0);      /* warmup is recorded by neither side */
        for (int i = 0; i < Est::kWindow; ++i) est.update(base);
        CHECK(est.recent() > 0);
    }
}

TEST(the_decode_floor_records_only_single_sequence_decode_steps) {
    Fixture f;
    f.build(/*blocks=*/4096, /*states=*/64);
    CHECK_OK(f.start());

    /* A prefill step samples nothing. Budget 320 tokens: this test walks 1 prefill + one window,
     * at most six windows until the floor is set and one more, 257 steps. */
    uint64_t a = f.submit(160, 320, /*priority=*/0, /*ignore_eos=*/true);
    REQUIRE(f.sch.step() != nullptr);
    f.commit_plain(11);
    f.sch.step_finished();
    CHECK_EQ(f.sch.metrics().step_ns_decode_best, (int64_t)0);

    /* The floor is a min over window means of single-sequence decode steps, so it stays 0 until a
     * full window (DecodeFloor::kWindow) has run. */
    for (int i = 1; i < rad::DecodeFloor::kWindow; ++i) {
        REQUIRE(f.sch.step() != nullptr);
        CHECK_EQ(f.sch.plan().n_seq_decode, 1);
        CHECK_EQ(f.sch.plan().phase, RAD_PHASE_DECODE);
        f.commit_plain(12);
        f.sch.step_finished();
    }
    CHECK_EQ(f.sch.metrics().step_ns_decode_best, (int64_t)0);

    /* The step that completes the FIRST window leaves the floor unset: window 1 is the un-gated
     * warmup (the rejection gate needs a window of accepted samples before it can judge one), so
     * it is recorded by neither side. */
    REQUIRE(f.sch.step() != nullptr);
    f.commit_plain(13);
    f.sch.step_finished();
    CHECK_EQ(f.sch.metrics().step_ns_decode_best, (int64_t)0);

    /* The first gated window sets the floor: positive, and no larger than the cumulative decode
     * time it was drawn from. The fixture's steps take microseconds and vary widely, so the gate
     * may reject some and the window take more than kWindow steps to fill. */
    for (int i = 0; i < 6 * rad::DecodeFloor::kWindow && !f.sch.metrics().step_ns_decode_best;
         ++i) {
        REQUIRE(f.sch.step() != nullptr);
        f.commit_plain(14);
        f.sch.step_finished();
    }
    const int64_t floor1 = f.sch.metrics().step_ns_decode_best;
    CHECK(floor1 > 0);
    CHECK(floor1 <= f.sch.metrics().step_ns_decode);

    /* A further full window can only lower the floor or leave it: it is a min over windows. */
    for (int i = 0; i < rad::DecodeFloor::kWindow; ++i) {
        REQUIRE(f.sch.step() != nullptr);
        f.commit_plain(15);
        f.sch.step_finished();
    }
    const int64_t floor2 = f.sch.metrics().step_ns_decode_best;
    CHECK(floor2 > 0);
    CHECK(floor2 <= floor1);
    (void)a;
}

TEST(the_decode_floor_ignores_a_decode_step_issued_behind_a_prefill) {
    /* The decode step issued behind the prefill's host-side staging is a real single-sequence
     * decode step: it is eligible, and the window mean dilutes its short bracket. Decode steps
     * that begin with it produce a floor. The fixture's steps take microseconds and vary widely,
     * so the gate may reject some and a window take more than kWindow steps to fill. */
    Fixture f;
    f.build(/*blocks=*/4096, /*states=*/64);
    CHECK_OK(f.start());

    uint64_t a = f.submit(160, 256, /*priority=*/0, /*ignore_eos=*/true);
    REQUIRE(f.sch.step() != nullptr);          /* prefill */
    f.commit_plain(21);
    f.sch.step_finished();

    /* Window 1 (holding the prefill-following step) is the un-gated warmup, so the floor only
     * appears once a gated window completes. */
    for (int i = 0; i < 6 * rad::DecodeFloor::kWindow && !f.sch.metrics().step_ns_decode_best;
         ++i) {
        REQUIRE(f.sch.step() != nullptr);
        CHECK_EQ(f.sch.plan().phase, RAD_PHASE_DECODE);
        CHECK_EQ(f.sch.plan().n_seq_decode, 1);
        CHECK(f.sch.plan().n_tok_decode >= 1); /* a token DID advance; token count is not the guard */
        f.commit_plain(22);
        f.sch.step_finished();
    }
    /* The window filled, counting the prefill-following step: the floor is set. */
    CHECK(f.sch.metrics().step_ns_decode_best > 0);
    (void)a;
}

TEST(the_decode_floor_ignores_batched_and_mixed_steps) {
    Fixture f;
    f.build(/*blocks=*/4096, /*states=*/64);
    CHECK_OK(f.start());

    /* Two requests prefilled, then decoding TOGETHER: every decode step here carries two rows, so
     * the floor must still be unset at the end -- a batched step is a different measurement and
     * keying the floor to it would report the batch arriving as drift. */
    uint64_t a = f.submit(160, 64);
    uint64_t b = f.submit(160, 64);
    REQUIRE(f.sch.step() != nullptr);                  /* both prompts */
    f.commit_plain(11);
    f.sch.step_finished();
    for (int i = 0; i < 4; ++i) {
        REQUIRE(f.sch.step() != nullptr);
        CHECK_EQ(f.sch.plan().n_seq_decode, 2);
        CHECK_EQ(f.sch.plan().phase, RAD_PHASE_DECODE);
        f.commit_plain(12);
        f.sch.step_finished();
    }
    CHECK(f.sch.metrics().steps_decode > 0);            /* decode steps really ran ... */
    CHECK_EQ(f.sch.metrics().step_ns_decode_best, (int64_t)0);   /* ... and none of them sampled */
    (void)a; (void)b;
}

TEST(the_decode_floor_ignores_a_lone_decode_row_inside_a_mixed_step) {
    Fixture f;
    f.build(/*blocks=*/4096, /*states=*/64);
    CHECK_OK(f.start());

    /* The subtle case: a mixed step carrying exactly ONE decode row alongside a prefill chunk.
     * n_seq_decode is 1, so a check on the row count alone would sample it -- but that row shared
     * the step with a chunk an order of magnitude dearer, and its time is not the mechanical floor.
     * The phase gate is what excludes it. */
    uint64_t b = f.submit(1000, 64, /*priority=*/1);    /* several chunks */
    uint64_t a = f.submit(160,  64, /*priority=*/0);    /* one chunk, then decodes */
    REQUIRE(f.sch.step() != nullptr);                   /* both prompts */
    f.commit_plain(11);
    f.sch.step_finished();

    REQUIRE(f.sch.step() != nullptr);                   /* a decodes, b still chunking */
    CHECK_EQ(f.sch.plan().n_seq_decode, 1);
    CHECK_EQ(f.sch.plan().phase, RAD_PHASE_MIXED);
    f.commit_plain(12);
    f.sch.step_finished();
    CHECK_EQ(f.sch.metrics().step_ns_decode_best, (int64_t)0);
    (void)a; (void)b;
}

TEST(the_step_path_does_not_allocate) {
    Fixture f;
    f.build(/*blocks=*/4096, /*states=*/64);
    CHECK_OK(f.start());

    for (int i = 0; i < 6; ++i) f.submit(64, 4096);

    /* Warm up: the first steps grow the request's block vector and its output, each sized once.
     * What must be zero is the steady-state step. */
    for (int i = 0; i < 12; ++i) {
        CHECK(f.sch.step() != nullptr);
        f.commit_plain();
    }

    g_allocs = 0;
    g_counting = true;
    for (int i = 0; i < 40; ++i) {
        const RadBatch* b = f.sch.step();
        if (!b) break;
        const StepPlan& p = f.sch.plan();
        Scheduler::StepResult r;
        static int32_t acc[64], tok[64];
        static uint8_t eos[64];
        for (size_t k = 0; k < p.e.size(); ++k) { acc[k] = 0; tok[k] = 5; eos[k] = 0; }
        r.n_seq = (int)p.e.size();
        r.n_accepted = acc; r.token = tok; r.eos = eos;
        f.sch.commit(r);
    }
    g_counting = false;

    /* Zero, not "few": an allocator call here is a declare-phase bug (IMPLEMENTATION.md). */
    CHECK_EQ(g_allocs, 0L);
}

/* The same for a mixed step: decode rows beside a prefill chunk, which the step reorders (decode
 * rows first) and checkpoints. A reordering through a temporary buffer reaches the allocator on
 * every such step. */
TEST(a_mixed_step_does_not_allocate) {
    Fixture f;
    f.build(/*blocks=*/4096, /*states=*/64);
    CHECK_OK(f.start());
    for (int i = 0; i < 6; ++i) f.submit(64, 4096);
    for (int i = 0; i < 4; ++i) {
        CHECK(f.sch.step() != nullptr);
        f.commit_plain();
    }
    /* A long prompt behind them, admitted before the count starts: the fakes' own bookkeeping
     * (the cache's checkpoint log) is sized here too. */
    f.pc.committed.reserve(64);
    f.submit(3000, 8, /*priority=*/5);             /* ahead of them, so the step reorders */
    REQUIRE(f.sch.step() != nullptr);
    f.commit_plain();

    g_allocs = 0;
    g_counting = true;
    int mixed = 0;
    for (int i = 0; i < 8; ++i) {
        if (!f.sch.step()) break;
        mixed += f.sch.plan().phase == RAD_PHASE_MIXED;
        const StepPlan& p = f.sch.plan();
        Scheduler::StepResult r;
        static int32_t acc[64], tok[64];
        static uint8_t eos[64];
        for (size_t k = 0; k < p.e.size(); ++k) { acc[k] = 0; tok[k] = 5; eos[k] = 0; }
        r.n_seq = (int)p.e.size();
        r.n_accepted = acc; r.token = tok; r.eos = eos;
        f.sch.commit(r);
    }
    g_counting = false;
    CHECK_EQ(mixed, 8);
    CHECK_EQ(g_allocs, 0L);
}

/* The card's block tables are staged as changed entries, so they are checked whole after every
 * build: a paged row reads the manager's table then -1 to the pitch, a state row reads the slot.
 * The run exercises appends at block crossings, rollbacks of rejected drafts, rows reused after a
 * request ends, and a late prefill; a row staged from a stale picture would read a wrong block. */
TEST(the_cards_block_tables_match_the_manager_after_every_build) {
    Fixture f;
    f.build(/*blocks=*/4096, /*states=*/64);
    f.cfg.n_spec = 4;
    CHECK_OK(f.start());

    std::vector<uint64_t> ids;
    ids.push_back(f.submit(40, 9));
    ids.push_back(f.submit(70, 200));
    ids.push_back(f.submit(17, 90));
    uint32_t rng = 12345;
    int checked = 0;
    for (int step = 0; step < 80; ++step) {
        if (step == 6) ids.push_back(f.submit(33, 120));
        if (step == 20) ids.push_back(f.submit(90, 60));
        for (uint64_t id : ids) {
            int32_t draft[4] = { 31, 32, 33, 34 };
            (void)f.sch.set_draft(id, draft, 4);
        }
        const RadBatch* b = f.sch.step();
        if (!b) break;
        const StepPlan& p = f.sch.plan();
        for (int gi = 0; gi < b->n_kv_groups; ++gi) {
            const RadKVGroupBatch& g = b->kv[gi];
            for (int64_t i = 0; i < b->n_seq; ++i) {
                const uint64_t seq = p.e[(size_t)i].seq;
                const int32_t* row = g.block_table + i * g.block_table_pitch;
                if (!f.kv.geom.g[(size_t)gi].paged) {
                    CHECK_EQ(row[0], f.kv.state_slot(seq, gi));
                    continue;
                }
                const std::vector<int32_t>& bt = f.kv.block_table(seq, gi);
                for (int64_t j = 0; j < g.block_table_pitch; ++j)
                    CHECK_EQ(row[j], j < (int64_t)bt.size() ? bt[(size_t)j] : -1);
                ++checked;
            }
        }
        CHECK_OK(f.commit(5, 0, [&](const StepEntry& e) { return random_accept(rng, e); }));
    }
    /* The run reached steady decode with rows to compare, not an empty loop. */
    CHECK(checked > 100);
}

/* A build uploads each array's live head, not the max_tok-sized prefix every array is carved at:
 * a decode step of two sequences reads a few words of each, while the prefix holds a prefill's
 * worth of tokens, positions and slots (and its read-ahead). The heads read the step's values;
 * what lies past them on the card is left as it was. */
TEST(a_build_uploads_each_arrays_live_head_and_not_its_tail) {
    Fixture f;
    f.build(/*blocks=*/4096, /*states=*/64);
    CHECK_OK(f.start());
    f.submit(40, 64);
    f.submit(70, 64);

    g_fake_ranged_bytes = 0;
    const RadBatch* pf = f.sch.step();
    REQUIRE(pf != nullptr);
    REQUIRE_EQ(pf->n_tok, (int64_t)110);
    const int64_t pf_bytes = g_fake_ranged_bytes;
    /* The prefill's heads: 110 tokens and positions, a slot a token in every group. */
    CHECK(pf_bytes >= 110 * 4 * 2);
    f.commit_plain();

    /* Mark the card's token array past where the decode step's head ends. The arrays sit at the
     * same place on the card for every build. */
    int32_t* tok = const_cast<int32_t*>(pf->token_ids);
    const int64_t cap = 3 * f.cfg.max_tok;                 /* the step's and its read-ahead's */
    for (int64_t i = 2; i < cap; ++i) tok[i] = 0x5a5a5a5a;

    g_fake_ranged_bytes = 0;
    const RadBatch* d = f.sch.step();
    REQUIRE(d != nullptr);
    REQUIRE_EQ(d->n_tok, (int64_t)2);
    REQUIRE(d->token_ids == pf->token_ids);
    /* The heads are the step's. */
    CHECK_EQ(d->token_ids[0], 7);
    CHECK_EQ(d->token_ids[1], 7);
    CHECK_EQ(d->positions[0], 40);
    CHECK_EQ(d->positions[1], 70);
    CHECK_EQ(d->cu_seqlens[0], 0);
    CHECK_EQ(d->cu_seqlens[1], 1);
    CHECK_EQ(d->cu_seqlens[2], 2);
    CHECK_EQ(d->q_lens[0], 1);
    CHECK_EQ(d->ctx_lens[1], 70);
    CHECK_EQ(d->kv[0].seqused[1], 71);
    /* The tail is untouched: a whole-prefix copy would have written the ring's bytes over it. */
    int64_t kept = 0;
    for (int64_t i = 2; i < cap; ++i) kept += tok[i] == 0x5a5a5a5a;
    CHECK_EQ(kept, cap - 2);
    /* And the upload is a fraction of the prefill's, which itself is no more than its heads. The
     * token array alone is 6 KiB carved. */
    CHECK(g_fake_ranged_bytes < 8 * 1024);
    CHECK(g_fake_ranged_bytes < pf_bytes);
}

/* A build's flight, the event that says its host span may be written again, rides on the upload
 * (rad_memcpy_ranges_record): one record a rank, on the copy, and no record packet of its own. The
 * derivations, which also read the span, are copied out before it, so the upload is the span's last
 * reader and the derived buffers still hold the step's values. */
TEST(a_builds_flight_rides_on_its_upload) {
    Fixture f;
    f.build(/*blocks=*/4096, /*states=*/64);
    CHECK_OK(f.start());
    f.submit(40, 64);
    f.submit(70, 64);
    REQUIRE(f.sch.step() != nullptr);
    f.commit_plain();

    g_fake_records = 0;
    g_fake_ranged_records = 0;
    const RadBatch* d = f.sch.step();
    REQUIRE(d != nullptr);
    CHECK_EQ(g_fake_ranged_records, (int64_t)1);           /* one rank */
    CHECK_EQ(g_fake_records, (int64_t)0);
    /* seq_start_index: each sequence's first token row. */
    const int32_t* ss = f.derived("seq_start");
    REQUIRE(ss != nullptr);
    CHECK_EQ(ss[0], 0);
    CHECK_EQ(ss[1], 1);
}

/* The upload carries each array's live head and nothing else, so an array a build fills that no
 * head names would never reach the card, and nothing but a kernel reading a stale word would show
 * it. Here the staging ring and the slab are born as poison: a word of the span that still reads
 * poison after a build was not written, and one the build wrote that still reads poison (or
 * anything else) on the card was not uploaded. Every word below the block tables that a build
 * wrote must read the same on the card, for each kind of step whose build fills arrays of its own:
 * a tree verify's parents, an adapter step's slots, encoder rows' rotary planes and targets, the
 * plugin's words. The host-only regions at the end of the arrays (the derivations' staging, none
 * here, and the conv slots) are filled and never uploaded, and are left out. */
namespace {
constexpr uint8_t kPoisonByte = 0xa5;
constexpr int32_t kPoisonWord = (int32_t)0xa5a5a5a5;

struct PoisonedBuilder {
    BatchBuilder bb;
    explicit PoisonedBuilder(Fixture& f) {
        ChunkGeometry geo;
        CHECK_OK(chunk_geometry_resolve(f.prog, f.cfg, &geo));
        KVGeom kvg = KVGeom::of(f.prog.kv_groups);
        for (size_t i = 0; i < kvg.g.size(); ++i) {
            const int64_t w = f.kv.state_index_width((int32_t)i);
            if (w > 0) kvg.g[i].sidx_width = w;
        }
        std::vector<BatchBuilder::RankIO> rio;
        rio.push_back({ 0, nullptr, &f.prog });
        g_fake_fill = kPoisonByte;
        CHECK_OK(bb.init(f.prog, f.cfg, geo, kvg, rio));
        g_fake_fill = -1;
    }
    ~PoisonedBuilder() { bb.fini(); }
};

/* A fixture of two paged groups (full and windowed), no derived buffer and no conv group. */
void poisoned_fixture(Fixture& f) {
    f.build(/*blocks=*/4096, /*states=*/64, /*max_tok=*/64, /*max_ctx=*/4096,
            /*windowed=*/true, /*linear=*/false);
}

StepEntry poisoned_entry(Fixture& f, uint64_t seq, int card, int n_tokens, int ctx_len) {
    CHECK_OK(f.kv.add_sequence(seq));
    CHECK_OK(f.kv.ensure(seq, ctx_len + n_tokens + 16));
    StepEntry e;
    e.seq = seq;
    e.card = card;
    e.n_tokens = n_tokens;
    e.ctx_len = ctx_len;
    return e;
}

/* `b` is the batch `build` returned for rank 0, whose upload was the latest. */
void expect_every_written_word_uploaded(const Fixture& f, const RadBatch* b, const char* what) {
    REQUIRE(b != nullptr);
    REQUIRE(g_fake_last_src != nullptr);
    const char* const slab = static_cast<const char*>(g_fake_last_dst);
    const char* const span = static_cast<const char*>(g_fake_last_src);
    /* The first block table opens the part of the slab that is not a mirror of the span. Before
     * it, last, come the host-only regions: the derivations' staging (none here) and the conv slot
     * of every group and sequence, which build_groups resets to -1 for the derivations to read and
     * which never crosses. */
    const int64_t tables = reinterpret_cast<const char*>(b->kv[0].block_table) - slab;
    const int64_t conv = ((int64_t)f.cfg.max_seqs * b->n_kv_groups * 4 + 255) / 256 * 256;
    const int64_t below = tables - conv;
    REQUIRE(below > 0);
    int64_t written = 0, missed = 0, first = -1;
    for (int64_t o = 0; o + 4 <= below; o += 4) {
        int32_t h, d;
        std::memcpy(&h, span + o, 4);
        std::memcpy(&d, slab + o, 4);
        if (h == kPoisonWord) continue;
        ++written;
        if (d != h && missed++ == 0) first = o;
    }
    if (missed)
        fprintf(stderr, "    %s: %lld of the %lld words the build wrote are not on the card, the "
                "first at byte %lld of %lld\n", what, (long long)missed, (long long)written,
                (long long)first, (long long)below);
    CHECK(written > 0);
    CHECK_EQ(missed, (int64_t)0);
}
}  // namespace

TEST(a_builds_every_written_word_below_the_block_tables_is_uploaded) {
    /* A mixed step: a decode row, a verify block with drafts, a prefill chunk that takes a
     * checkpoint, and a history pass's row that names its logits and carries a round-1 row. */
    {
        Fixture f;
        poisoned_fixture(f);
        PoisonedBuilder pb(f);
        const int32_t draft[2] = { 31, 32 };
        StepPlan p;
        p.reset();
        StepEntry a = poisoned_entry(f, 1, 0, 1, 79);
        a.produces_token = true;
        StepEntry v = poisoned_entry(f, 2, 1, 3, 40);
        v.produces_token = true;
        v.n_spec = 2;
        v.n_draft = 2;
        v.draft = draft;
        StepEntry c = poisoned_entry(f, 3, 2, 24, 0);
        c.is_prefill = true;
        c.ckpt_tok = 23;
        c.ckpt_slot = 5;
        StepEntry h = poisoned_entry(f, 4, 3, 2, 10);
        h.hidden_row = 3;
        h.draft_out = true;
        for (const StepEntry& e : { a, v, c, h }) {
            p.e.push_back(e);
            p.n_tok += e.n_tokens;
        }
        p.n_spec = 2;
        expect_every_written_word_uploaded(f, pb.bb.build(p, f.kv, 0), "a mixed step");
        /* The same sequences as a decode step afterwards, in the part of the ring the first
         * build did not use. */
        p.reset();
        a.ctx_len = 80;
        a.is_prefill = false;
        p.e.push_back(a);
        p.n_tok = 1;
        expect_every_written_word_uploaded(f, pb.bb.build(p, f.kv, 1), "a decode step");
    }
    /* A tree verify stages every verify block's parents. */
    {
        Fixture f;
        poisoned_fixture(f);
        PoisonedBuilder pb(f);
        const int32_t draft[3] = { 31, 32, 33 };
        const int32_t parent[3] = { 0, 0, 2 };
        StepPlan p;
        p.reset();
        StepEntry v = poisoned_entry(f, 1, 0, 4, 40);
        v.produces_token = true;
        v.n_spec = 3;
        v.n_draft = 3;
        v.draft = draft;
        v.draft_parent = parent;
        p.e.push_back(v);
        p.n_tok = 4;
        p.n_spec = 3;
        p.spec_is_tree = true;
        const RadBatch* b = pb.bb.build(p, f.kv, 0);
        expect_every_written_word_uploaded(f, b, "a tree step");
        REQUIRE(b != nullptr && b->spec_parent != nullptr);
        CHECK_EQ(b->spec_parent[0], -1);                 /* the anchor */
        CHECK_EQ(b->spec_parent[1], 0);
        CHECK_EQ(b->spec_parent[3], 2);                  /* draft 3 hangs off draft 2's row */
    }
    /* An adapter step: each row's slot. */
    {
        Fixture f;
        poisoned_fixture(f);
        f.cfg.lora.max_loras = 2;
        PoisonedBuilder pb(f);
        Request r;
        r.prompt.assign(8, 1);
        r.lora_slot = 1;
        r.lora_uid = 7;
        StepPlan p;
        p.reset();
        StepEntry e = poisoned_entry(f, 1, 0, 8, 0);
        e.req = &r;
        e.is_prefill = true;
        e.produces_token = true;
        p.e.push_back(e);
        p.n_tok = 8;
        const RadBatch* b = pb.bb.build(p, f.kv, 0);
        expect_every_written_word_uploaded(f, b, "an adapter step");
        REQUIRE(b != nullptr && b->lora_slot != nullptr);
        CHECK_EQ(b->lora_slot[7], 1);
    }
    /* Encoder rows: the rotary planes, which every row of the step has, and the rows' targets. */
    {
        Fixture f;
        poisoned_fixture(f);
        f.prog.encoder.modalities = RAD_MM_IMAGE;
        f.prog.encoder.n_embd = 4;
        f.prog.encoder.patch_dim = 4;
        f.prog.encoder.merge = 1;
        f.prog.encoder.max_patches = 128;
        PoisonedBuilder pb(f);
        auto item = std::make_shared<mm::Item>();
        item->n_seg = 1;
        item->seg_rows = 20;
        item->encoded = true;
        item->embd = mm::Rows::alloc(20 * 4);
        for (size_t i = 0; i < item->embd.size(); ++i) item->embd[i] = (uint16_t)i;
        Request r;
        r.prompt.assign(64, 1);
        r.media = std::make_shared<mm::PromptMedia>();
        r.media->items.push_back(mm::Placed{ item, 10 });
        mm::RopeLayout::Run run;
        run.tok = 10; run.n = 20; run.w = 5; run.base = 10; run.shift = -15; run.item = 0;
        r.media->rope.runs.push_back(run);
        StepPlan p;
        p.reset();
        StepEntry e = poisoned_entry(f, 1, 0, 40, 0);
        e.req = &r;
        e.is_prefill = true;
        p.e.push_back(e);
        p.n_tok = 40;
        const RadBatch* b = pb.bb.build(p, f.kv, 0);
        expect_every_written_word_uploaded(f, b, "a step with encoder rows");
        REQUIRE(b != nullptr);
        CHECK_EQ(b->n_mm_rows, (int64_t)20);
        CHECK_EQ(b->mm_rows[19], 29);
        CHECK_EQ(b->rope_pos[40 + 12], 10);              /* token 12 of the picture's grid: */
        CHECK_EQ(b->rope_pos[2 * 40 + 12], 12);          /* row 0, column 2 */
    }
    /* The plugin's words: the words and their sequence offsets. */
    {
        Fixture f;
        poisoned_fixture(f);
        f.prog.plugin_words = 8;
        PoisonedBuilder pb(f);
        Request r;
        r.prompt.assign(8, 1);
        r.plugin_words = { 0, 7, 8, 9 };
        StepPlan p;
        p.reset();
        StepEntry e = poisoned_entry(f, 1, 0, 8, 0);
        e.req = &r;
        e.is_prefill = true;
        e.produces_token = true;
        p.e.push_back(e);
        p.n_tok = 8;
        const RadBatch* b = pb.bb.build(p, f.kv, 0);
        expect_every_written_word_uploaded(f, b, "a step with the plugin's words");
        REQUIRE(b != nullptr);
        CHECK_EQ(b->n_plugin_words, (int64_t)4);
        CHECK_EQ(b->plugin_words[3], 9);
        CHECK_EQ(b->plugin_cu[1], 4);
    }
}

/* A streamed group's prefill stage copies what the step's own sequences' tables name
 * (kvstream/stage.h, "Volume"), so the engine reads the step's sequences off the batch it is about
 * to run: the build's rows in order, for that batch only. */
TEST(a_built_batch_names_its_own_sequences_in_row_order) {
    Fixture f;
    f.build(/*blocks=*/4096, /*states=*/64);
    CHECK_OK(f.start());
    f.submit(40, 9);
    f.submit(70, 20);
    int checked = 0;
    for (int step = 0; step < 12; ++step) {
        if (step == 3) f.submit(33, 12);
        const RadBatch* b = f.sch.step();
        if (!b) break;
        const StepPlan& p = f.sch.plan();
        const std::vector<uint64_t>* seqs = f.sch.step_seqs(b);
        REQUIRE(seqs != nullptr);
        REQUIRE_EQ(seqs->size(), p.e.size());
        for (size_t i = 0; i < p.e.size(); ++i) CHECK_EQ((*seqs)[i], p.e[i].seq);
        ++checked;
        CHECK_OK(f.commit(0, 0));
    }
    CHECK(checked > 5);
    RadBatch other{};
    CHECK(f.sch.step_seqs(&other) == nullptr);
    CHECK(f.sch.step_seqs(nullptr) == nullptr);
}

/* A streamed group's residency map and ring bookkeeping live in each rank's KV pool,
 * but the manager the builder is given is rank 0's, so its pointers are rank 0's addresses. A
 * two-rank batch must name rank r's own copies or device r resolves through device 0's memory
 * (a page-not-present fault at --tp 2). The host mirror is the exception: RAD_MEM_HOST_MAPPED's
 * device view is its host address on every card, so it is the same pointer on both ranks.
 *
 * The bases are fake and no map is dereferenced: what is under test is the rebasing arithmetic,
 * not two cards. Both ranks use device 0 so the test runs on the host backend. */
TEST(a_two_rank_batch_rebases_stream_maps_into_each_ranks_pool_and_shares_the_mirror) {
    Fixture f;
    f.build();
    ChunkGeometry geo;
    CHECK_OK(chunk_geometry_resolve(f.prog, f.cfg, &geo));
    KVGeom kvg = KVGeom::of(f.prog.kv_groups);
    for (size_t i = 0; i < kvg.g.size(); ++i) {
        const int64_t w = f.kv.state_index_width((int32_t)i);
        if (w > 0) kvg.g[i].sidx_width = w;
    }

    /* Two pools' worth of address space, only ever differenced, never dereferenced. */
    alignas(16) char pool0[0x200], pool1[0x200];
    char* const base[2] = { pool0, pool1 };
    const int64_t res_off = 0x40, sblk_off = 0x80, sst_off = 0xc0, ctl_off = 0x100;
    alignas(16) uint8_t mirror[0x100];
    f.kv.streams = true;
    f.kv.stream.host        = mirror;
    f.kv.stream.res         = (int32_t*)(base[0] + res_off);
    f.kv.stream.slot_block  = (int32_t*)(base[0] + sblk_off);
    f.kv.stream.slot_state  = (int32_t*)(base[0] + sst_off);
    f.kv.stream.ctl         = (int32_t*)(base[0] + ctl_off);
    f.kv.stream.block_bytes = 64;
    f.kv.stream.slots       = 8;

    BatchBuilder bb;
    std::vector<BatchBuilder::RankIO> rio;
    rio.push_back({ 0, nullptr, &f.prog, base[0] });
    rio.push_back({ 0, nullptr, &f.prog, base[1] });
    CHECK_OK(bb.init(f.prog, f.cfg, geo, kvg, rio));

    CHECK_OK(f.kv.add_sequence(1));
    CHECK_OK(f.kv.ensure(1, 80));
    StepPlan p;
    p.reset();
    StepEntry e;
    e.seq = 1;
    e.card = 0;
    e.n_tokens = 1;
    e.ctx_len = 79;
    p.e.push_back(e);
    p.n_tok = 1;
    REQUIRE(bb.build(p, f.kv, 0) != nullptr);

    for (int r = 0; r < 2; ++r) {
        const RadBatch* b = bb.batch_for(r);
        REQUIRE(b != nullptr);
        const RadKVStream* s = b->kv[0].stream;
        REQUIRE(s != nullptr);
        CHECK_EQ((void*)s->res,        (void*)(base[r] + res_off));
        CHECK_EQ((void*)s->slot_block, (void*)(base[r] + sblk_off));
        CHECK_EQ((void*)s->slot_state, (void*)(base[r] + sst_off));
        CHECK_EQ((void*)s->ctl,        (void*)(base[r] + ctl_off));
        /* Same mirror address, and the geometry is rank-independent. */
        CHECK_EQ((void*)s->host, (void*)mirror);
        CHECK_EQ(s->block_bytes, (int64_t)64);
        CHECK_EQ(s->slots, (int64_t)8);
        /* Groups that do not stream keep a null view. */
        for (int gi = 1; gi < b->n_kv_groups; ++gi)
            CHECK(b->kv[gi].stream == nullptr);
    }
    bb.fini();
}

/* A request's words for the plugin (Request::plugin_words) ride the prefill step that samples
 * its first token, with that row's index in word 0; a sequence without words, or one not at that
 * step, has an empty range. A request past the declared bound fails the build. */
TEST(a_requests_plugin_words_ride_the_step_that_samples_its_first_token) {
    Fixture f;
    f.build();
    f.prog.plugin_words = 8;
    ChunkGeometry geo;
    CHECK_OK(chunk_geometry_resolve(f.prog, f.cfg, &geo));
    KVGeom kvg = KVGeom::of(f.prog.kv_groups);
    for (size_t i = 0; i < kvg.g.size(); ++i) {
        const int64_t w = f.kv.state_index_width((int32_t)i);
        if (w > 0) kvg.g[i].sidx_width = w;
    }
    BatchBuilder bb;
    std::vector<BatchBuilder::RankIO> rio;
    rio.push_back({ 0, nullptr, &f.prog });
    CHECK_OK(bb.init(f.prog, f.cfg, geo, kvg, rio));
    for (uint64_t id = 1; id <= 3; ++id) {
        CHECK_OK(f.kv.add_sequence(id));
        CHECK_OK(f.kv.ensure(id, 80));
    }
    Request r1, r2, r3;
    r1.prompt.assign(8, 1);
    r2.prompt.assign(8, 1);
    r2.plugin_words = { 0, 7, 8, 9 };
    r3.prompt.assign(8, 1);
    r3.plugin_words = { 0, 5 };

    StepPlan p;
    p.reset();
    auto entry = [&](uint64_t id, const Request* r, bool last) {
        StepEntry e;
        e.seq = id;
        e.card = (int32_t)id - 1;
        e.req = r;
        e.n_tokens = 8;
        e.ctx_len = 0;
        e.is_prefill = true;
        e.produces_token = last;
        p.e.push_back(e);
        p.n_tok += 8;
    };
    entry(1, &r1, true);     /* no words */
    entry(2, &r2, true);     /* words, sampled this step */
    entry(3, &r3, false);    /* words, but a mid-prompt chunk */
    const RadBatch* b = bb.build(p, f.kv, 0);
    REQUIRE(b != nullptr);
    CHECK_EQ(b->n_plugin_words, (int64_t)4);
    REQUIRE(b->plugin_cu_h != nullptr);
    CHECK_EQ(b->plugin_cu_h[0], 0);
    CHECK_EQ(b->plugin_cu_h[1], 0);
    CHECK_EQ(b->plugin_cu_h[2], 4);
    CHECK_EQ(b->plugin_cu_h[3], 4);
    /* Sequence 1 took logits row 0, so sequence 2's words open with row 1. */
    CHECK_EQ(b->plugin_words_h[0], 1);
    CHECK_EQ(b->plugin_words_h[1], 7);
    CHECK_EQ(b->plugin_words_h[3], 9);
    CHECK(b->plugin_words != nullptr && b->plugin_cu != nullptr);

    /* No sequence carries words: every field is null. */
    p.reset();
    entry(1, &r1, true);
    b = bb.build(p, f.kv, 1);
    REQUIRE(b != nullptr);
    CHECK_EQ(b->n_plugin_words, (int64_t)0);
    CHECK(b->plugin_words == nullptr && b->plugin_cu_h == nullptr);

    /* Past the bound: the build fails rather than overrun the slab. */
    r3.plugin_words.assign(9, 0);
    p.reset();
    entry(3, &r3, true);
    CHECK(bb.build(p, f.kv, 2) == nullptr);
    bb.fini();
}

/* A sequence that leaves a row and returns to it is restaged whole. Its change marks are taken
 * wherever it is written, so the old row's copy goes stale; restaging only later changes would
 * keep entries a rollback replaced earlier. The scheduler's own passes reorder rows, so this
 * drives the builder directly with explicit row orders. */
TEST(a_sequence_back_in_a_row_it_left_is_restaged_whole) {
    Fixture f;
    f.build();
    ChunkGeometry geo;
    CHECK_OK(chunk_geometry_resolve(f.prog, f.cfg, &geo));
    KVGeom kvg = KVGeom::of(f.prog.kv_groups);
    for (size_t i = 0; i < kvg.g.size(); ++i) {
        const int64_t w = f.kv.state_index_width((int32_t)i);
        if (w > 0) kvg.g[i].sidx_width = w;
    }
    BatchBuilder bb;
    std::vector<BatchBuilder::RankIO> rio;
    rio.push_back({ 0, nullptr, &f.prog });
    CHECK_OK(bb.init(f.prog, f.cfg, geo, kvg, rio));

    for (uint64_t id = 1; id <= 3; ++id) {
        CHECK_OK(f.kv.add_sequence(id));
        CHECK_OK(f.kv.ensure(id, 80));
    }
    StepPlan p;
    auto build = [&](std::initializer_list<uint64_t> rows) {
        p.reset();
        int32_t card = 0;
        for (uint64_t id : rows) {
            StepEntry e;
            e.seq = id;
            e.card = card++;
            e.n_tokens = 1;
            e.ctx_len = (int32_t)f.kv.seqs[id].n - 1;
            p.e.push_back(e);
            p.n_tok += 1;
        }
        const RadBatch* b = bb.build(p, f.kv, 0);
        CHECK(b != nullptr);
        if (!b) return;
        const RadKVGroupBatch& g = b->kv[0];
        for (int64_t i = 0; i < b->n_seq; ++i) {
            const std::vector<int32_t>& bt = f.kv.block_table(p.e[(size_t)i].seq, 0);
            const int32_t* row = g.block_table + i * g.block_table_pitch;
            for (int64_t j = 0; j < g.block_table_pitch; ++j)
                CHECK_EQ(row[j], j < (int64_t)bt.size() ? bt[(size_t)j] : -1);
        }
    };

    build({ 1, 2, 3 });
    /* Sequence 3's last three blocks are handed to another sequence and replaced: its table keeps
     * its length and changes below it. */
    CHECK_OK(f.kv.rollback(3, 32));
    CHECK_OK(f.kv.add_sequence(4));
    CHECK_OK(f.kv.ensure(4, 48));
    CHECK_OK(f.kv.ensure(3, 80));
    build({ 1, 3 });      /* 3 staged in row 1, its marks taken there */
    build({ 1, 2, 3 });   /* and back in row 2, which still holds its old blocks */
    bb.fini();
}

/* Two conv groups, each derivation reading its own window. With one shared slot array and window,
 * only the last-declared RAD_KV_CONV group would be filled and the other's row would stay -1.
 * (Today only `conv_state_index` reads these, and no architecture calls it; conv kernels use the
 * per-group RadKVGroupBatch::state_index.) The widths differ because `conv_state_index` returns
 * `slot * window + cursor % window`, and only differing depths expose the wrong group's.
 */
TEST(each_conv_group_derives_against_its_own_window) {
    auto two_groups = [](Fixture& f) {
        KVGroupInfo conv2;
        conv2.name = "conv_deep";
        conv2.decl.kind = RAD_KV_CONV;
        conv2.decl.conv_width = 10;
        f.prog.kv_groups.push_back(conv2);
        f.kv.setup(f.prog.kv_groups, f.cfg.max_ctx, 4096, 64);
    };

    /* ---- an unnamed group is refused, not guessed at ----------------------------------------- */
    {
        Fixture f;
        f.build();                       /* declares `conv_idx` with no group -- fine at one */
        two_groups(f);
        /* The refusal logs at Error by design; the line is expected here. */
        CHECK_EQ(f.start(), RAD_E_INVAL);
    }

    /* ---- named, and each reads its own ------------------------------------------------------- */
    Fixture f;
    f.build();
    two_groups(f);
    /* Group 2 is the width-4 conv build() declared; group 3 is the deep one just added. */
    for (BufferInfo& b : f.prog.buffers) if (b.name == "conv_idx") b.decl.kv = 2;
    f.add_derived("conv_idx_deep", "conv_state_index", 256, 3);
    CHECK_OK(f.start());

    CHECK(f.submit(4) != 0);
    CHECK(f.sch.step() != nullptr);

    const int32_t* a = f.derived("conv_idx");
    const int32_t* c = f.derived("conv_idx_deep");
    CHECK(a != nullptr);
    CHECK(c != nullptr);
    /* Neither is -1. Under one shared slot array the group that is not last-declared gets -1 for
     * every sequence, so this keeps the derivation working for the first architecture to call it. */
    if (a && c) {
        CHECK(a[0] >= 0);
        CHECK(c[0] >= 0);
    }
}

/* ================================================================== the derivation registry
 *
 * A derivation named in a schema but missing here is refused by name at declare, with the known
 * list printed (spec §2.3); otherwise a kernel would read whatever the arena last held. So every
 * row is reachable by name and has a function, and an unknown name resolves to -1, not row 0.
 */
TEST(every_derivation_is_reachable_by_name_and_an_unknown_one_is_not) {
    const int n = derive_count();
    CHECK(n > 0);

    for (int i = 0; i < n; ++i) {
        const DeriveRow* r = derive_row(i);
        CHECK(r != nullptr);
        if (!r) continue;
        CHECK(r->name && *r->name);
        CHECK(r->fn != nullptr);          /* a row with no function would resolve and then write
                                           * nothing, the failure above */
        CHECK(r->doc && *r->doc);         /* it is printed in the refusal's known list */
        CHECK_EQ(derive_index(r->name), i);
    }

    /* Names are unique, or derive_index would answer with the first row and the second could
       never be selected. */
    for (int i = 0; i < n; ++i)
        for (int j = i + 1; j < n; ++j)
            CHECK(std::strcmp(derive_row(i)->name, derive_row(j)->name) != 0);

    /* -1 for a name the core does not know, not 0, which is a valid index. */
    CHECK_EQ(derive_index("not_a_derivation"), -1);
    CHECK_EQ(derive_index(""), -1);
    CHECK_EQ(derive_index(nullptr), -1);
    /* A near miss on a real name is still a miss: a typo is reported, not approximated. */
    CHECK_EQ(derive_index("seq_start_idx"), -1);

    /* An index outside the table gives null, not a read past it. */
    CHECK(derive_row(-1) == nullptr);
    CHECK(derive_row(n) == nullptr);
    CHECK(derive_row(n + 1000) == nullptr);
}

/* ================================================================== request lifetime */

/* A preempted request loses its draft window. The sampler sizes rows from Request::n_draft, and
 * the request returns as a one-row prefill; a stale window of four would stage five rows and shift
 * every later request onto its neighbour's row. */
TEST(a_preempted_request_comes_back_with_no_draft_window) {
    Fixture f;
    f.build(/*blocks=*/20, /*states=*/64);
    f.cfg.n_spec = 4;
    CHECK_OK(f.start());

    uint64_t a = f.submit(160, 64, /*priority=*/0);
    uint64_t b = f.submit(160, 64, /*priority=*/5);
    CHECK(f.sch.step() != nullptr);
    f.commit_plain();

    int32_t draft[4] = { 21, 22, 23, 24 };
    CHECK_OK(f.sch.set_draft(a, draft, 4));
    CHECK_EQ(f.sch.find(a)->n_draft, 4);

    /* Both need a new block at 160 and the pool has none: A, the lower priority, is taken. */
    CHECK(f.sch.step() != nullptr);
    CHECK_EQ((int)f.sch.find(a)->state, (int)ReqState::Preempted);
    CHECK_EQ(f.sch.find(a)->n_draft, 0);
    CHECK(f.sch.find(a)->draft == nullptr);
    f.commit_plain();

    /* When it is admitted again, the window it carries is its entry's. */
    CHECK_OK(f.sch.cancel(b));
    CHECK_OK(f.sch.reap(b));
    REQUIRE(f.sch.step() != nullptr);
    CHECK_EQ((int)f.sch.find(a)->state, (int)ReqState::Running);
    CHECK_EQ(f.sch.plan().e[0].n_spec, 0);
    CHECK_EQ(f.sch.find(a)->n_draft, 0);
}

/* Each terminal id is handed over once: take_completed swaps the list out under the lock. A
 * reference into scheduler storage that nothing cleared would have every finished request walked
 * again on every step, without the lock, while an HTTP thread's cancel appends to it. */
TEST(terminal_requests_are_taken_once) {
    Fixture f;
    f.build();
    CHECK_OK(f.start());

    uint64_t a = f.submit(8, /*max_tokens=*/1);
    uint64_t b = f.submit(8, /*max_tokens=*/64);
    CHECK(f.sch.step() != nullptr);
    f.commit_plain();                               /* A reaches its one token */
    CHECK_OK(f.sch.cancel(b));

    std::vector<uint64_t> done;
    f.sch.take_completed(&done);
    CHECK_EQ((int)done.size(), 2);
    CHECK(done[0] == a);
    CHECK(done[1] == b);
    f.sch.take_completed(&done);
    CHECK_EQ((int)done.size(), 0);
}

/* Every row names one of the card's step slots. Slots are taken on arrival, so queued requests
 * and arrivals during a pending reap are numbered past max_seqs; the advance indexes max_seqs
 * StepSlots by the row's card index, never by that slot number. */
TEST(every_row_names_one_of_the_cards_step_slots) {
    Fixture f;
    f.build();
    f.cfg.max_seqs = 2;
    CHECK_OK(f.start());

    for (int i = 0; i < 6; ++i) CHECK(f.submit(8, /*max_tokens=*/1) != 0);
    for (int round = 0; round < 3; ++round) {
        CHECK(f.sch.step() != nullptr);
        const StepPlan& p = f.sch.plan();
        CHECK_EQ((int)p.e.size(), 2);
        CHECK(p.e[0].card >= 0 && p.e[0].card < 2);
        CHECK(p.e[1].card >= 0 && p.e[1].card < 2);
        CHECK(p.e[0].card != p.e[1].card);
        /* Nothing was reaped, so the later rounds' slots did run past max_seqs. */
        if (round > 0) CHECK(p.e[0].slot >= 2 && p.e[1].slot >= 2);
        f.commit_plain();                           /* each reaches its one token */
    }
    CHECK_EQ(f.sch.metrics().queue_depth, 0);
}

/* The context pass mirrors the trunk step row for row: the drafter reads hidden states
 * positionally, so a sequence the commit finished keeps its rows (as padding that stores nothing),
 * or every later sequence would draft from its neighbour's states. */
/* The load a block drafter's short block is chosen by counts the running sequences the step just
 * run produced a token for, not one it finished; the choice switches on at the threshold and off
 * only two below it. */
TEST(a_block_drafters_short_block_follows_the_decoded_sequences_with_hysteresis) {
    Fixture f;
    f.build();
    f.cfg.n_spec = 7;
    CHECK_OK(f.start());
    uint64_t a = f.submit(160, /*max_tokens=*/1);
    f.submit(160, 64);
    f.submit(160, 64);
    CHECK(f.sch.step() != nullptr);
    CHECK_EQ((int)f.sch.plan().e.size(), 3);
    f.commit_plain();
    CHECK_EQ((int)f.sch.find(a)->state, (int)ReqState::Finished);
    CHECK_EQ(f.sch.decoded_seqs(), 2);

    bool on = false;
    const int64_t from = 16;
    const int64_t load[] = { 15, 16, 15, 14, 15, 13, 14, 16 };
    const bool want[]    = { 0,  1,  1,  0,  0,  0,  0,  1 };
    for (size_t i = 0; i < sizeof load / sizeof load[0]; ++i) {
        on = Scheduler::short_block_on(on, load[i], from);
        CHECK_EQ(on, want[i]);
    }
}

TEST(a_block_drafter_context_pass_keeps_the_rows_of_a_finished_sequence) {
    Fixture f;
    f.build();
    f.cfg.n_spec = 7;
    CHECK_OK(f.start());

    uint64_t a = f.submit(160, /*max_tokens=*/1);
    uint64_t b = f.submit(160, 64);
    CHECK(f.sch.step() != nullptr);
    CHECK_EQ((int)f.sch.plan().e.size(), 2);
    f.commit_plain();
    CHECK_EQ((int)f.sch.find(a)->state, (int)ReqState::Finished);

    Scheduler::BlockRow rows[4];
    CHECK_EQ(f.sch.block_begin(/*block=*/8, /*depth=*/7, /*window=*/0, /*mask=*/99, rows, 4), 1);
    CHECK(rows[0].seq == b);

    const RadBatch* cb = f.sch.block_context(1);
    REQUIRE(cb != nullptr);
    CHECK_EQ(cb->n_seq, 2);
    CHECK_EQ(cb->n_tok, 320);
    CHECK_EQ(cb->cu_seqlens[1], 160);
    CHECK_EQ(cb->kv[0].slot_mapping[0], -1);        /* A's rows store nothing */
    CHECK(cb->kv[0].slot_mapping[160] >= 0);        /* B's rows are B's */

    const RadBatch* qb = f.sch.block_query(1);
    REQUIRE(qb != nullptr);
    CHECK_EQ(qb->n_seq, 1);
    f.sch.block_end();
}

/* A restore the pool cannot hold whole waits one step while a closed sequence still holds blocks
 * until the next commit: its conversation's VRAM may be the room the restore needs. It waits once,
 * and with nothing deferred it is not asked to come back whole. */
TEST(a_restore_waits_one_step_for_a_deferred_release_before_it_is_cut) {
    Fixture f;
    f.build(/*blocks=*/4096, /*states=*/64);
    f.cfg.n_spec = 7;
    CHECK_OK(f.start());
    f.pc.decline_whole = true;

    uint64_t a = f.submit(160, 64);
    CHECK(f.sch.step() != nullptr);
    f.commit_plain();
    CHECK_EQ(f.pc.restores_whole.size(), (size_t)1);
    CHECK(!f.pc.restores_whole[0]);                  /* nothing deferred: no wait asked */

    Scheduler::BlockRow rows[4];
    CHECK_EQ(f.sch.block_begin(8, 7, 0, 99, rows, 4), 1);
    CHECK(f.sch.block_context(1) != nullptr);
    CHECK_OK(f.sch.cancel(a));
    f.sch.block_end();
    REQUIRE(f.sch.has_deferred());

    uint64_t b = f.submit(200, 8);
    (void)f.sch.step();
    REQUIRE_EQ(f.pc.restores_whole.size(), (size_t)2);
    CHECK(f.pc.restores_whole[1]);
    CHECK_EQ(f.sch.find(b)->n_computed, 0);
    CHECK_EQ(f.sch.metrics().running, 0);

    /* Once only: the next attempt takes what the pool holds, deferred release or not. */
    CHECK(f.sch.step() != nullptr);
    REQUIRE_EQ(f.pc.restores_whole.size(), (size_t)3);
    CHECK(!f.pc.restores_whole[2]);
    CHECK_EQ(f.sch.metrics().running, 1);
}

/* The wait is once per request, not once per slot. Two conversations taking turns reuse the slots
 * their earlier turns held, so a turn landing in a slot whose last tenant waited must still wait. */
TEST(a_request_in_a_reused_slot_still_waits_for_a_deferred_release) {
    Fixture f;
    f.build(/*blocks=*/4096, /*states=*/64);
    f.cfg.n_spec = 7;
    CHECK_OK(f.start());
    f.pc.decline_whole = true;
    Scheduler::BlockRow rows[4];
    /* Closes a running sequence while a drafter pass still names its blocks. */
    auto close_deferred = [&](uint64_t id) {
        CHECK_EQ(f.sch.block_begin(8, 7, 0, 99, rows, 4), 1);
        CHECK(f.sch.block_context(1) != nullptr);
        CHECK_OK(f.sch.cancel(id));
        f.sch.block_end();
        REQUIRE(f.sch.has_deferred());
    };

    uint64_t a = f.submit(160, 64);
    CHECK(f.sch.step() != nullptr);
    f.commit_plain();
    close_deferred(a);

    uint64_t b = f.submit(200, 64);
    (void)f.sch.step();                               /* waits a step */
    CHECK(f.sch.step() != nullptr);                   /* then is admitted */
    f.commit_plain();
    REQUIRE_EQ(f.pc.restores_whole.size(), (size_t)3);
    CHECK(f.pc.restores_whole[1]);
    REQUIRE(!f.sch.has_deferred());

    uint64_t x = f.submit(120, 64);
    CHECK(f.sch.step() != nullptr);
    f.commit_plain();
    CHECK_EQ(f.sch.metrics().running, 2);
    CHECK_OK(f.sch.cancel(b));                        /* nothing in flight: released at once */
    CHECK_OK(f.sch.reap(b));                          /* b's slot is the next one handed out */
    close_deferred(x);

    const size_t before = f.pc.restores_whole.size();
    uint64_t c = f.submit(240, 8);
    (void)f.sch.step();
    REQUIRE_EQ(f.pc.restores_whole.size(), before + 1);
    CHECK(f.pc.restores_whole.back());
    CHECK_EQ(f.sch.find(c)->n_computed, 0);
}

/* A cancel between two drafter passes (built one at a time, lock released between) must not free
 * the blocks: the query pass would get a block-table row of -1 under a non-zero length. */
TEST(a_cancel_between_drafter_passes_keeps_the_blocks_until_the_passes_are_built) {
    Fixture f;
    f.build(/*blocks=*/4096, /*states=*/64);
    f.cfg.n_spec = 7;
    CHECK_OK(f.start());

    const int64_t before = f.kv.free_blocks(0);
    uint64_t a = f.submit(160, 64);
    CHECK(f.sch.step() != nullptr);
    f.commit_plain();

    Scheduler::BlockRow rows[4];
    CHECK_EQ(f.sch.block_begin(8, 7, 0, 99, rows, 4), 1);
    CHECK(f.sch.block_context(1) != nullptr);

    CHECK_OK(f.sch.cancel(a));
    CHECK_EQ((int)f.sch.find(a)->state, (int)ReqState::Cancelled);
    CHECK(f.kv.has_sequence(a));                     /* not freed under the passes */

    const RadBatch* qb = f.sch.block_query(1);
    REQUIRE(qb != nullptr);
    CHECK(qb->kv[0].block_table[0] >= 0);            /* a real block, not -1 */
    f.sch.block_end();

    /* The drafter is done with it, so it is released at the next commit, or here for an idle
     * engine that runs none. */
    CHECK(f.sch.has_deferred());
    f.sch.release_deferred();
    CHECK(!f.kv.has_sequence(a));
    CHECK_EQ(f.kv.free_blocks(0), before);
    CHECK(!f.sch.has_deferred());
    CHECK_OK(f.sch.reap(a));
    CHECK(f.sch.find(a) == nullptr);
}

/* On the card the drafter's rows are taken before the commit and released after it, so a cancel
 * between the two passes is still held when the commit retires the step. The commit must not free
 * the blocks while block_begin's rows name them; block_end hands them to the next sweep. */
TEST(a_cancel_between_card_drafter_passes_keeps_the_blocks_past_the_commit) {
    Fixture f;
    f.build(/*blocks=*/4096, /*states=*/64);
    f.cfg.n_spec = 7;
    CHECK_OK(f.start());

    const int64_t before = f.kv.free_blocks(0);
    uint64_t a = f.submit(160, 64);
    CHECK(f.sch.step() != nullptr);

    Scheduler::BlockRow rows[4];
    CHECK_EQ(f.sch.block_begin(8, 7, 0, 99, rows, 4, /*on_card=*/true), 1);
    CHECK(f.sch.block_context(1) != nullptr);

    CHECK_OK(f.sch.cancel(a));
    CHECK(f.kv.has_sequence(a));

    const RadBatch* qb = f.sch.block_query(1);
    REQUIRE(qb != nullptr);
    CHECK(qb->kv[0].block_table[0] >= 0);
    f.commit_plain();
    CHECK(f.kv.has_sequence(a));                     /* the rows still name it */
    f.sch.block_end();

    CHECK(f.sch.has_deferred());
    f.sch.release_deferred();
    CHECK(!f.kv.has_sequence(a));
    CHECK_EQ(f.kv.free_blocks(0), before);
    CHECK_OK(f.sch.reap(a));
    CHECK(f.sch.find(a) == nullptr);
}

/* A failed admission gives back its checkpoint hit. The slot is named by id only and may be
 * reassigned between attempts, so trusting the old id would restore another sequence's recurrent
 * state. The next attempt looks the prompt up again, and the admission is counted once. */
TEST(a_failed_admission_gives_back_its_checkpoint_hit) {
    Fixture f;
    f.build(/*blocks=*/40, /*states=*/64);
    CHECK_OK(f.start());

    uint64_t r = f.submit(160, 64);  /* 10 blocks, and a miss */
    CHECK(f.sch.step() != nullptr);
    f.commit_plain();
    CHECK_EQ(f.pc.lookups, 1);

    f.pc.seed(256);                  /* 16 blocks the cache holds */
    f.pc.lin = 256;
    f.pc.src = 3;

    /* A adopts the 16 cached blocks and needs 16 more for its first chunk; 13 are left. */
    uint64_t a = f.submit(600, 8);
    CHECK(f.sch.step() != nullptr);
    CHECK_EQ((int)f.sch.plan().e.size(), 1);
    CHECK_EQ(f.pc.lookups, 2);
    CHECK_EQ((int)f.sch.find(a)->state, (int)ReqState::Waiting);
    CHECK_EQ(f.sch.find(a)->n_computed, 0);          /* the hit went back */
    CHECK_EQ((int)f.kv.block_table(a, 0).size(), 0);
    CHECK_EQ(f.sch.metrics().prompt_tokens, 160);   /* not counted until it is admitted */
    f.commit_plain();

    /* Meanwhile the cache's snapshot at 256 moved to another slot. */
    f.pc.src = 5;
    CHECK_OK(f.sch.cancel(r));
    CHECK_OK(f.sch.reap(r));

    REQUIRE(f.sch.step() != nullptr);
    CHECK_EQ(f.pc.lookups, 3);
    CHECK_EQ(f.sch.find(a)->n_computed, 256);
    CHECK_EQ(f.sch.plan().e[0].ckpt_restore, 5);
    SchedMetrics m = f.sch.metrics();
    CHECK_EQ(m.prompt_tokens, 160 + 600);
    CHECK_EQ(m.attn_cached_tokens, 256);
    CHECK_EQ(m.linear_cached_tokens, 256);
}

/* A refused lookahead stops drafting, not the row: the history pass writes the draft head's K and
 * V for positions the sequence already holds, and a dropped row would leave them unwritten for
 * good, since the next step's history starts at its own context. */
TEST(a_refused_lookahead_still_runs_the_history_pass) {
    Fixture f;
    f.build(/*blocks=*/10, /*states=*/64);          /* exactly the prompt; nothing to look ahead into */
    f.cfg.n_spec = 4;
    CHECK_OK(f.start());

    f.submit(160, 64);
    CHECK(f.sch.step() != nullptr);
    f.commit_plain();

    int rounds = 4;
    Scheduler::SerialRow rows[4];
    CHECK_EQ(f.sch.serial_begin(&rounds, rows, 4), 0);   /* nobody drafts */
    const RadBatch* hb = f.sch.serial_batch(0, 1);
    REQUIRE(hb != nullptr);
    CHECK_EQ(hb->n_tok, 160);                             /* but the history is written */
    f.sch.serial_end(0);
}

/* Draft round 1 rides the history pass. A drafting verifier owes the head's history at all
 * 1 + n_spec verified positions, and the card repeats the last committed one past it, so the
 * run's last row is round 1's input: the pass names that row, and round 1 has no pass of its own. */
TEST(the_history_pass_carries_draft_round_one) {
    Fixture f;
    f.build(/*blocks=*/4096, /*states=*/64);
    f.cfg.n_spec = 4;
    CHECK_OK(f.start());

    const uint64_t a = f.submit(160, 64);
    CHECK(f.sch.step() != nullptr);
    f.commit_plain(11);
    int32_t draft[4] = { 21, 22, 23, 24 };
    CHECK_OK(f.sch.set_draft(a, draft, 4));
    const RadBatch* b = f.sch.step();
    REQUIRE(b != nullptr);
    CHECK_EQ(b->n_spec, 4);

    int rounds = 4;
    Scheduler::SerialRow rows[4];
    CHECK_EQ(f.sch.serial_begin(&rounds, rows, 4), 1);
    CHECK_EQ((int)rows[0].seq, (int)a);

    const RadBatch* hb = f.sch.serial_batch(0, 1);
    REQUIRE(hb != nullptr);
    CHECK(hb->draft_pass < 0);
    CHECK_EQ(hb->n_tok, 5);                    /* every verified position, the last included */
    CHECK_EQ(hb->n_draft_out, 1);
    CHECK_EQ(hb->draft_out_ids[0], 4);         /* the run's last row */

    CHECK(f.sch.serial_batch(1, 1) == nullptr);
    const RadBatch* r2 = f.sch.serial_batch(2, 1);
    REQUIRE(r2 != nullptr);
    CHECK_EQ(r2->draft_pass, 2);
    CHECK_EQ(r2->n_tok, 1);
    CHECK_EQ(r2->n_draft_out, 0);
    f.sch.serial_end(2);
}

/* The serial driver's two shapes over one verify step. A head with its own cache owes the history
 * of every verified position and steps one position per round; a head reading the trunk's cache
 * (rad_drafter_shared_kv) owes nothing, runs one row per drafting sequence and does not step.
 * Qwen's MTP head uses the first shape, which must not change. */
namespace {
struct SerialShape {
    int     hist_tok = 0, hist_out = 0, hist_dout = 0;
    int32_t hist_ctx = 0, hist_row = 0;
    int32_t round_ctx[4] = {0, 0, 0, 0};
};

void serial_shape(bool shared, SerialShape& r) {
    Fixture f;
    f.build(/*blocks=*/4096, /*states=*/64);
    f.cfg.n_spec = 4;
    f.prog.drafter.kind  = RAD_DRAFT_SERIAL;
    f.prog.drafter.depth = 4;
    f.prog.drafter_shared_kv = shared;
    CHECK_OK(f.start());

    const uint64_t a = f.submit(160, 64);
    CHECK(f.sch.step() != nullptr);
    f.commit_plain(11);
    int32_t draft[4] = { 21, 22, 23, 24 };
    CHECK_OK(f.sch.set_draft(a, draft, 4));
    const RadBatch* b = f.sch.step();
    REQUIRE(b != nullptr);
    CHECK_EQ(b->n_spec, 4);

    int rounds = 4;
    Scheduler::SerialRow rows[4];
    CHECK_EQ(f.sch.serial_begin(&rounds, rows, 4), 1);
    const RadBatch* hb = f.sch.serial_batch(0, 1);
    REQUIRE(hb != nullptr);
    CHECK(hb->draft_pass < 0);
    r.hist_tok  = (int)hb->n_tok;
    r.hist_out  = (int)hb->n_out;
    r.hist_dout = (int)hb->n_draft_out;
    r.hist_ctx  = hb->ctx_lens[0];
    r.hist_row  = hb->out_ids[0];
    for (int rd = 2; rd <= 3; ++rd) {
        const RadBatch* rb = f.sch.serial_batch(rd, 1);
        REQUIRE(rb != nullptr);
        CHECK_EQ(rb->n_tok, 1);
        r.round_ctx[rd] = rb->ctx_lens[0];
    }
    f.sch.serial_end(3);
}
}  /* namespace */

TEST(a_head_with_a_cache_of_its_own_is_staged_as_it_always_was) {
    SerialShape o;
    serial_shape(false, o);
    CHECK_EQ(o.hist_tok, 5);                    /* every verified position */
    CHECK_EQ(o.hist_out, 5);                    /* one trunk row each */
    CHECK_EQ(o.hist_dout, 1);
    CHECK_EQ(o.hist_ctx, 160);                  /* the history starts at the first verified one */
    CHECK_EQ(o.hist_row, 0);                    /* the verify step's first row */
    CHECK_EQ(o.round_ctx[2], 165);              /* the furthest round 2 can sit: one past the last */
    CHECK_EQ(o.round_ctx[3], 166);              /* ...and the head steps one position a round */
}

TEST(a_head_with_no_cache_of_its_own_runs_one_row_and_stays_put) {
    SerialShape s;
    serial_shape(true, s);
    CHECK_EQ(s.hist_tok, 1);                    /* round 1 alone */
    CHECK_EQ(s.hist_out, 1);
    CHECK_EQ(s.hist_dout, 1);
    CHECK_EQ(s.hist_ctx, 164);                  /* the furthest the committed position can be */
    CHECK_EQ(s.hist_row, 0);                    /* the run's first trunk row; the card adds acc */
    CHECK_EQ(s.round_ctx[2], 164);              /* and every round stays there */
    CHECK_EQ(s.round_ctx[3], 164);
}

/* A head with no cache of its own is owed no history: a prefill chunk that drafts nothing runs no
 * pass for it, while a head with its own cache is given the whole chunk. */
TEST(a_head_with_no_cache_of_its_own_runs_no_pass_when_nothing_drafts) {
    for (int shared = 0; shared < 2; ++shared) {
        Fixture f;
        f.build(/*blocks=*/10, /*states=*/64);      /* exactly the prompt: nothing to look ahead into */
        f.cfg.n_spec = 4;
        f.prog.drafter.kind  = RAD_DRAFT_SERIAL;
        f.prog.drafter.depth = 4;
        f.prog.drafter_shared_kv = shared != 0;
        CHECK_OK(f.start());
        f.submit(160, 64);
        CHECK(f.sch.step() != nullptr);
        f.commit_plain();
        int rounds = 4;
        Scheduler::SerialRow rows[4];
        CHECK_EQ(f.sch.serial_begin(&rounds, rows, 4), 0);
        const RadBatch* hb = f.sch.serial_batch(0, 1);
        if (shared) {
            CHECK(hb == nullptr);
        } else {
            REQUIRE(hb != nullptr);
            CHECK_EQ(hb->n_tok, 160);
        }
        f.sch.serial_end(0);
    }
}

/* A step is issued ahead of a commit only once the commit cannot change the request's
 * speculation: a request the sampler has not started (grammar unchecked) is not issued ahead; one
 * with a rewinding grammar, or none, is. */
TEST(a_step_is_issued_ahead_only_once_the_requests_speculation_is_fixed) {
    Fixture f;
    f.build();
    CHECK_OK(f.start());

    const uint64_t id = f.submit(8, 64);
    CHECK(f.sch.step() != nullptr);                 /* the prompt */
    f.commit_plain();
    CHECK(f.sch.step() != nullptr);                 /* the first decode */
    CHECK(f.sch.step_next() == nullptr);            /* the sampler has not started it */

    Request* r = f.sch.find(id);
    REQUIRE(r != nullptr);
    r->sp.grammar = "root ::= \"a\"";
    r->speculation_fixed = true;                    /* a grammar whose backend rewinds */
    CHECK(f.sch.step_next() != nullptr);
}

/* No step is issued ahead behind one that ends every request it carries: its rows would
 * belong to finished requests, and a request arriving after the last token would wait out its
 * forward pass. The verify ends a request most likely when its drafts hold an end-of-generation
 * id, certainly when its first token is the request's last (max_tokens), and possibly when that
 * token and its accepted drafts reach max_tokens. An ignore_eos request's drafted end ends
 * nothing, nor do drafts without one, and a request that even every draft accepted leaves short
 * of max_tokens goes on. The refusal reserves nothing for the step it does not issue. */
TEST(no_step_is_issued_ahead_behind_one_that_ends_its_requests) {
    constexpr int32_t kEog = 2;
    int32_t ends[4] = { 21, kEog, 23, 24 }, goes_on[4] = { 21, 22, 23, 24 };
    /* One request: its prompt's token committed, then the verify of `draft`. */
    auto ahead = [&](const int32_t* draft, int max_tokens, bool ignore_eos) -> bool {
        Fixture f;
        f.build();
        f.cfg.n_spec = 4;
        CHECK_OK(f.start());
        f.sch.set_eog({ kEog, 3 });
        const uint64_t id = f.submit(160, max_tokens, 0, ignore_eos);
        CHECK(f.sch.step() != nullptr);
        f.commit_plain(11);
        CHECK_OK(f.sch.set_draft(id, draft, 4));
        const bool verify = f.sch.step() != nullptr;
        CHECK(verify);
        if (!verify) return false;
        CHECK_EQ(f.sch.plan().e[0].n_spec, 4);
        f.sch.find(id)->speculation_fixed = true;
        f.sch.expect_draft(id, 4);
        const int64_t free_before = f.kv.free_blocks(0);
        const bool issued = f.sch.step_next() != nullptr;
        if (!issued) CHECK_EQ(f.kv.free_blocks(0), free_before);
        return issued;
    };
    CHECK(ahead(goes_on, 64, false));
    CHECK(!ahead(ends, 64, false));               /* a drafted end */
    CHECK(ahead(ends, 64, true));                 /* ignore_eos: an end-of-text like any token */
    CHECK(!ahead(goes_on, 2, false));             /* one token committed, its next the last */
    CHECK(!ahead(goes_on, 6, false));             /* 1 + its token + 4 accepted drafts reach it */
    CHECK(ahead(goes_on, 7, false));              /* all four accepted leave it a token short */

    /* Two requests: one ends, the other goes on, so the step is issued ahead for both. */
    Fixture f;
    f.build();
    f.cfg.n_spec = 4;
    CHECK_OK(f.start());
    f.sch.set_eog({ kEog });
    const uint64_t a = f.submit(160, 64), b = f.submit(160, 64);
    CHECK(f.sch.step() != nullptr);
    f.commit_plain(11);
    CHECK_OK(f.sch.set_draft(a, ends, 4));
    CHECK_OK(f.sch.set_draft(b, goes_on, 4));
    REQUIRE(f.sch.step() != nullptr);
    f.sch.find(a)->speculation_fixed = true;
    f.sch.find(b)->speculation_fixed = true;
    const RadBatch* nb = f.sch.step_next();
    REQUIRE(nb != nullptr);
    CHECK_EQ(nb->n_seq, 2);
}

/* The context bounds a sequence whatever max_tokens says, "no limit" included. Positions past the
 * last one the deployment can address have no rotary row or block-table column; a sequence
 * running into them would corrupt memory instead of stopping. */
TEST(a_sequence_stops_at_the_context_whatever_max_tokens_says) {
    Fixture f;
    f.build();
    f.cfg.max_ctx = 170;
    f.cfg.n_spec = 4;
    CHECK_OK(f.start());

    uint64_t a = f.submit(160, /*max_tokens=*/0);        /* unlimited */
    CHECK(f.sch.step() != nullptr);
    f.commit_plain();

    int32_t draft[4] = { 21, 22, 23, 24 };
    for (int guard = 0; guard < 32 && f.sch.find(a)->state == ReqState::Running; ++guard) {
        CHECK_OK(f.sch.set_draft(a, draft, 4));
        REQUIRE(f.sch.step() != nullptr);
        const StepEntry& e = f.sch.plan().e[0];
        CHECK(e.ctx_len + e.n_tokens <= 170);           /* no position at or past the end */
        /* Every draft accepted, the most a step can emit, so the bound must cut it short. */
        CHECK_OK(f.commit(9, 0, [](const StepEntry& x) { return x.n_spec; }));
    }
    const Request* ra = f.sch.find(a);
    CHECK_EQ((int)ra->state, (int)ReqState::Finished);
    CHECK_EQ(ra->finish_reason, std::string("length"));
    CHECK_EQ((int)(ra->prompt.size() + ra->output.size()), 170);

    /* A prompt that fills the context has nothing to generate into and is never run. */
    uint64_t full = f.submit(170, 8);
    CHECK(f.sch.step() == nullptr);
    CHECK_EQ((int)f.sch.find(full)->state, (int)ReqState::Failed);

    /* Asking for more than the context holds reserves only what it can hold. */
    uint64_t big = f.submit(8, 2147483647);
    CHECK(f.sch.find(big)->output.capacity() <= (size_t)(170 + RAD_SCHED_MAX_SPEC));
}

/* The cache's reserve is measured against what is held, not what is backed. An elastic pool that
 * has handed its unused top back to the card reads almost no free blocks however little is held,
 * and trimming against that would drain the whole cache after every request. */
TEST(the_cache_trim_does_not_mistake_released_vram_for_occupancy) {
    Fixture f;
    f.build(/*blocks=*/40, /*states=*/64);
    CHECK_OK(f.start());
    f.pc.evict_grant = 1 << 20;
    f.kv.unbacked = 30;                              /* the pool gave 30 blocks back */

    f.submit(160, /*max_tokens=*/1);                 /* holds 10 of 40 */
    CHECK(f.sch.step() != nullptr);
    f.commit_plain();                                /* finishes and publishes */
    CHECK_EQ((int)f.pc.published.size(), 1);
    CHECK_EQ(f.pc.evict_calls, 0);
    CHECK(f.pc.trims.empty());
}

/* When live sequences hold more than the reserve allows, the trim asks for the shortfall once.
 * Nothing the cache can give closes it entirely, and a loop evicting until it did would also take
 * the conversation this close has just published. */
TEST(the_cache_trim_asks_for_the_shortfall_and_not_for_the_whole_cache) {
    Fixture f;
    f.build(/*blocks=*/40, /*states=*/64);
    CHECK_OK(f.start());
    f.pc.evict_grant = 1 << 20;

    f.submit(160, /*max_tokens=*/1);                 /* 10 blocks, finishes on the first commit */
    f.submit(176, /*max_tokens=*/64);                /* 11 blocks each, still running after it */
    f.submit(176, /*max_tokens=*/64);
    CHECK(f.sch.step() != nullptr);
    CHECK_EQ(f.kv.held_blocks(0), 32ll);             /* 8 free against a reserve of 10 */
    f.commit_plain();
    CHECK_EQ((int)f.pc.published.size(), 1);
    REQUIRE(f.pc.trims.size() == 1u);
    CHECK_EQ(f.pc.trims[0], 2ll);
    CHECK_EQ(f.pc.evict_calls, 0);
}

/* --prefix-cache-reserve step: a finished turn leaves only one step's room free, so idle
 * conversations stay cached where the quarter would trim them; a pool that lends its free blocks
 * to the expert slab keeps the quarter. A 400-block pool with 300 blocks cached and a turn of 10
 * finishing: the quarter (100) is 10 short, one step's room (four blocks for a 64-token chunk and
 * two for each of four sequences, 12) is not. */
TEST(the_step_reserve_keeps_idle_conversations_the_quarter_would_trim) {
    auto trims = [](bool step, bool lends) {
        Fixture f;
        f.build(/*blocks=*/400, /*states=*/64, /*max_tok=*/64);
        f.cfg.max_seqs = 4;
        f.cfg.prefix_reserve_step = step;
        CHECK_OK(f.start());
        f.sch.set_pool_lends(lends);
        f.pc.seed(4800);                              /* 300 blocks of idle conversations */
        f.submit(160, /*max_tokens=*/1);              /* 10 blocks, finishes on its first token */
        for (int k = 0; k < 4 && f.pc.published.empty(); ++k) {
            if (!f.sch.step()) break;
            f.commit_plain();
        }
        CHECK_EQ((int)f.pc.published.size(), 1);
        return f.pc.trims;
    };
    const std::vector<int64_t> quarter = trims(false, false), step = trims(true, false),
                               lending = trims(true, true);
    REQUIRE_EQ(quarter.size(), 1u);
    CHECK_EQ(quarter[0], 10ll);
    CHECK(step.empty());
    CHECK(lending == quarter);
}

/* Under --prefix-cache-reserve step a preempted request counts the blocks only the cache holds as
 * room for its recompute, as admission evicts them for it: that mode keeps no free quarter for it
 * to wait for. Under the quarter it waits for free blocks (or --preempt-wait-ms). Its own
 * published prompt counts either way, but this one's output is most of what it recomputes. */
TEST(the_step_reserve_lets_a_preempted_request_count_the_caches_blocks) {
    auto readmitted = [](bool step) {
        Fixture f;
        f.build(/*blocks=*/24, /*states=*/64, 512, 4096, false, /*linear=*/false);
        f.cfg.prefix_reserve_step = step;
        CHECK_OK(f.start());
        const uint64_t b = f.submit(32, 400, /*priority=*/0);   /* decodes long, then the victim */
        const uint64_t a = f.submit(160, 400, /*priority=*/5);
        for (int k = 0; k < 400 && f.sch.find(b)->state != ReqState::Preempted; ++k) {
            if (!f.sch.step()) return -1;
            f.commit_plain();
        }
        if (f.sch.find(b)->state != ReqState::Preempted) return -1;
        if (f.sch.cancel(a) < 0 || f.sch.reap(a) < 0) return -1;
        /* The pool's free blocks into the cache, so b's recompute fits only with them. */
        f.pc.evict_frees = true;
        f.pc.evict_grant = 1 << 20;
        f.pc.seed((int32_t)(f.kv.free_blocks(0) - 4) * 16);
        const RadBatch* s1 = f.sch.step();
        return s1 && f.sch.find(b)->state == ReqState::Running ? 1 : 0;
    };
    CHECK_EQ(readmitted(false), 0);
    CHECK_EQ(readmitted(true), 1);
}

/* The cache gives way to a new request as it does to a running one. With nothing running no other
 * path takes blocks back from the cache, so a pool full of finished conversations would keep the
 * request waiting forever. */
TEST(an_admission_short_of_blocks_takes_them_from_the_cache) {
    Fixture f;
    f.build(/*blocks=*/20, /*states=*/64);
    CHECK_OK(f.start());
    f.pc.seed(240);                                  /* 15 of 20 held by finished conversations */
    f.pc.attn = 0;                                   /* and none of them is this prompt */
    f.pc.evict_frees = true;
    f.pc.evict_grant = 1 << 20;
    const uint64_t a = f.submit(160, 8);             /* 10 blocks, 5 free */
    CHECK(f.sch.step() != nullptr);
    CHECK_EQ((int)f.sch.find(a)->state, (int)ReqState::Running);
    CHECK(f.pc.evict_calls >= 1);
    CHECK(f.pc.holds.empty());
}

/* A refused admission holds what its restore brought back and lets go once the request is gone,
 * so the next attempt finds the chain on the card instead of copying it again. */
TEST(a_refused_admission_holds_its_chain_until_the_request_goes) {
    Fixture f;
    f.build(/*blocks=*/20, /*states=*/64);
    CHECK_OK(f.start());
    f.pc.seed(240);
    f.pc.attn = 0;
    const uint64_t a = f.submit(160, 8);             /* the cache gives nothing back */
    CHECK(f.sch.step() == nullptr);
    CHECK_EQ((int)f.sch.find(a)->state, (int)ReqState::Waiting);
    REQUIRE_EQ(f.pc.holds.size(), 1u);
    CHECK_EQ(f.pc.holds[0], a);
    CHECK_OK(f.sch.cancel(a));
    CHECK(std::find(f.pc.releases.begin(), f.pc.releases.end(), a) != f.pc.releases.end());
}

/* An engine that has stopped answers every request it held and refuses new ones, rather than
 * leaving their connections waiting on a step that will never come. */
TEST(shutdown_fails_what_is_queued_and_refuses_what_follows) {
    Fixture f;
    f.build(/*blocks=*/20, /*states=*/64);
    CHECK_OK(f.start());

    const int64_t before = f.kv.free_blocks(0);
    uint64_t a = f.submit(160, 64);
    CHECK(f.sch.step() != nullptr);
    uint64_t b = f.submit(160, 64);

    f.sch.shutdown("stopped");
    CHECK_EQ((int)f.sch.find(a)->state, (int)ReqState::Failed);
    CHECK_EQ((int)f.sch.find(b)->state, (int)ReqState::Failed);
    CHECK_EQ(f.kv.free_blocks(0), before);
    CHECK(f.submit(8, 8) == 0);
    CHECK(f.sch.step() == nullptr);
}

/* Each of those requests says what stopped it: the sink carries the status and the sentence the
 * server puts in the 500, rather than a generic "ok". */
TEST(shutdown_fails_each_sink_with_the_status_that_stopped_the_engine) {
    server::Sink running, waiting, late;
    Fixture f;
    f.build(/*blocks=*/20, /*states=*/64);
    CHECK_OK(f.start());

    CHECK(f.submit_to(&running, 160, 64) != 0);
    CHECK(f.sch.step() != nullptr);
    CHECK(f.submit_to(&waiting, 160, 64) != 0);

    f.sch.shutdown("the engine stopped", RAD_E_UNSUPPORTED);
    CHECK(f.submit_to(&late, 8, 8) == 0);
    for (server::Sink* s : { &running, &waiting, &late }) {
        CHECK(s->done());
        CHECK_EQ((int)s->finish_reason(), (int)server::Finish::Error);
        CHECK_EQ(s->status(), (int)RAD_E_UNSUPPORTED);
        CHECK_EQ(std::string(s->why() ? s->why() : ""), std::string("the engine stopped"));
    }
}

/* A request's own draft counts and admission time reach its sink, so a response can report them
 * (aggregate counters cannot be split between overlapping requests). The counts are the same
 * proposed/accepted numbers /metrics sums. */
TEST(a_sink_carries_its_requests_admission_and_draft_counts) {
    server::Sink sink;
    Fixture f;
    f.build(/*blocks=*/4096, /*states=*/64);
    f.cfg.n_spec = 4;
    CHECK_OK(f.start());

    const uint64_t id = f.submit_to(&sink, 40, 60);
    CHECK(id != 0);
    CHECK(sink.t_admitted_ns() < 0);
    int64_t drafted = 0, accepted = 0;
    uint32_t rng = 99;
    for (int step = 0; step < 40 && !sink.done(); ++step) {
        int32_t draft[4] = { 31, 32, 33, 34 };
        (void)f.sch.set_draft(id, draft, 4);
        const RadBatch* b = f.sch.step();
        if (!b) break;
        CHECK(sink.t_admitted_ns() >= 0);
        CHECK_OK(f.commit(5, 0, [&](const StepEntry& e) {
            const int32_t acc = random_accept(rng, e);
            if (!e.is_prefill && e.n_spec > 0) {
                drafted += e.n_spec;
                accepted += acc;
            }
            return acc;
        }));
    }
    CHECK(drafted > 0);
    CHECK_EQ(sink.n_drafted(), drafted);
    CHECK_EQ(sink.n_draft_accepted(), accepted);
}

/* ================================================================== the step issued ahead */
/* A scripted model both pipelines follow. Entry i of step t accepts ahead_acc(seq, t) of its
 * drafts, then draws ahead_tok(seq, t); the drafts verified at step t are ahead_draft(seq, t, j).
 * Every token is distinct from every other and from the prompts, so prompt lookup proposes
 * nothing and a misplaced token cannot match by accident. */
namespace {
uint32_t ahead_mix(uint64_t a, uint64_t b) {
    uint64_t x = a * 0x9E3779B97F4A7C15ull ^ (b + 0x632BE59BD9B4E019ull);
    x ^= x >> 29; x *= 0xBF58476D1CE4E5B9ull; x ^= x >> 32;
    return (uint32_t)x;
}
int32_t ahead_tok(uint64_t seq, int t) { return 20000 + (int32_t)seq * 1000 + t; }
int32_t ahead_draft(uint64_t seq, int t, int j) {
    return 100000 + (int32_t)seq * 10000 + t * 10 + j;
}
int32_t ahead_acc(uint64_t seq, int t, int n_spec) {
    return n_spec > 0 ? (int32_t)(ahead_mix(seq, (uint64_t)t) % (uint32_t)(n_spec + 1)) : 0;
}

/* A build's per-row arrays as the card holds them (device memory is host memory here). Each
 * slot is checked against the build's own block table, since two runs that allocated blocks in
 * a different order hold different block ids for the same position. */
struct BatchRows {
    std::vector<uint64_t> seq;
    std::vector<int32_t>  tok, pos, cu, q, ctx, acc, used;
    int bad_slots = 0;
    bool operator==(const BatchRows& o) const {
        return seq == o.seq && tok == o.tok && pos == o.pos && cu == o.cu && q == o.q &&
               ctx == o.ctx && acc == o.acc && used == o.used;
    }
};

BatchRows read_rows(const RadBatch* b, const StepPlan& p, const FakeKV& kv) {
    BatchRows r;
    for (int64_t i = 0; i < b->n_seq; ++i) {
        r.seq.push_back(p.e[(size_t)i].seq);
        r.q.push_back(b->q_lens[i]);
        r.ctx.push_back(b->ctx_lens[i]);
        r.acc.push_back(b->num_accepted ? b->num_accepted[i] : 1);
    }
    for (int64_t i = 0; i <= b->n_seq; ++i) r.cu.push_back(b->cu_seqlens[i]);
    for (int64_t t = 0; t < b->n_tok; ++t) {
        r.tok.push_back(b->token_ids[t]);
        r.pos.push_back(b->positions[t]);
    }
    for (int g = 0; g < b->n_kv_groups; ++g) {
        const RadKVGroupBatch& G = b->kv[g];
        for (int64_t i = 0; i < b->n_seq; ++i) {
            r.used.push_back(G.seqused[i]);
            const int32_t* bt = G.block_table + i * G.block_table_pitch;
            for (int32_t t = b->cu_seqlens[i]; t < b->cu_seqlens[i + 1]; ++t) {
                const int64_t p_ = b->positions[t];
                int64_t want = -1;
                if (kv.geom.g[(size_t)g].paged) {
                    const int64_t bi = p_ / G.block_size;
                    if (bi < G.block_table_pitch && bt[bi] >= 0)
                        want = bt[bi] * G.block_size + p_ % G.block_size;
                } else {
                    want = kv.state_slot(r.seq[(size_t)i], g);
                }
                if (want < 0 || G.slot_mapping[t] != want) ++r.bad_slots;
            }
        }
    }
    return r;
}

struct AheadRun {
    std::vector<BatchRows> steps;
    std::vector<std::vector<int32_t>> out;
    std::vector<int64_t> held;      /* paged blocks each sequence holds at the end */
    int ahead = 0;                  /* steps that ran issued ahead */
    int card_host_disagree = 0;
};

void ahead_setup(Fixture& f, int n_spec, std::vector<uint64_t>& ids) {
    f.build();
    f.cfg.n_spec = n_spec;
    CHECK_OK(f.start());
    for (int n : { 40, 56, 72 }) {
        auto r = f.request(n, 0);
        r->speculation_fixed = true;     /* no grammar: the commit cannot change speculation */
        ids.push_back(f.add(std::move(r)));
    }
}

int ahead_commit(Fixture& f, int t) {
    const StepPlan& p = f.sch.plan();
    std::vector<int32_t> a(p.e.size()), tok(p.e.size());
    std::vector<uint8_t> eos(p.e.size(), 0);
    for (size_t i = 0; i < p.e.size(); ++i) {
        a[i] = ahead_acc(p.e[i].seq, t, p.e[i].n_spec);
        tok[i] = ahead_tok(p.e[i].seq, t);
    }
    Scheduler::StepResult r;
    r.n_seq = (int)p.e.size();
    r.n_accepted = a.data();
    r.token = tok.data();
    r.eos = eos.data();
    return f.sch.commit(r);
}

void ahead_publish(Fixture& f, const std::vector<uint64_t>& ids, int n_spec, int t) {
    for (uint64_t id : ids) {
        int32_t d[8];
        for (int j = 0; j < n_spec; ++j) d[j] = ahead_draft(id, t, j);
        if (n_spec > 0) CHECK_OK(f.sch.set_draft(id, d, n_spec));
    }
}

void ahead_finish(Fixture& f, const std::vector<uint64_t>& ids, AheadRun& run) {
    for (uint64_t id : ids) {
        run.out.push_back(f.sch.find(id)->output);
        run.held.push_back((int64_t)f.kv.block_table(id, 0).size());
    }
}

/* Every step built by step() after the commit. */
AheadRun ahead_reference(int n_spec, int steps) {
    Fixture f;
    std::vector<uint64_t> ids;
    ahead_setup(f, n_spec, ids);
    AheadRun run;
    const RadBatch* b = f.sch.step();
    if (!b) return run;
    run.steps.push_back(read_rows(b, f.sch.plan(), f.kv));
    for (int t = 0; t < steps; ++t) {
        CHECK_OK(ahead_commit(f, t));
        ahead_publish(f, ids, n_spec, t + 1);
        b = f.sch.step();
        if (!b) break;
        run.steps.push_back(read_rows(b, f.sch.plan(), f.kv));
    }
    ahead_finish(f, ids, run);
    return run;
}

/* The engine's order with a step issued ahead (Engine::step_loop): the step's sampler, the card's
 * acceptance into the StepSlots, the draft head's proposals into them, expect_draft and
 * step_next, the trunk advance on the new build, then the commit, the drafter's set_draft and
 * promote_next. */
AheadRun ahead_pipelined(int n_spec, int steps) {
    Fixture f;
    std::vector<uint64_t> ids;
    ahead_setup(f, n_spec, ids);
    AheadRun run;
    std::vector<StepSlot> slots((size_t)f.cfg.max_seqs);
    const RadBatch* b = f.sch.step();
    if (!b) return run;
    run.steps.push_back(read_rows(b, f.sch.plan(), f.kv));
    for (int t = 0; t < steps; ++t) {
        /* The sampler's rows for step t: the drafts it agrees with, then its own token. */
        const StepPlan& p = f.sch.plan();
        std::vector<int32_t> y((size_t)b->n_out + 1, -1);
        for (const StepEntry& e : p.e) {
            if (e.dev_out < 0) continue;
            const int32_t a = ahead_acc(e.seq, t, e.n_spec);
            for (int j = 0; j <= e.n_spec; ++j)
                y[(size_t)(e.dev_out + j)] = j < a ? ahead_draft(e.seq, t, j) : ahead_tok(e.seq, t);
        }
        AdvanceArgs acc = f.sch.advance_args(0);
        acc.mode = ADV_ACCEPT;
        acc.st = slots.data();
        acc.src = y.data();
        for (int i = 0; i < acc.n_seq; ++i) adv_row(acc, i);
        for (const StepEntry& e : p.e) {
            const StepSlot& S = slots[(size_t)e.card];
            if (S.acc != ahead_acc(e.seq, t, e.n_spec) || S.tok[0] != ahead_tok(e.seq, t))
                ++run.card_host_disagree;
            /* The draft head's proposals for step t + 1 (ADV_ROUND / ADV_TAKE on a card). */
            for (int j = 0; j < n_spec; ++j)
                slots[(size_t)e.card].tok[1 + j] = ahead_draft(e.seq, t + 1, j);
            if (n_spec > 0) f.sch.expect_draft(e.seq, n_spec);
        }
        const RadBatch* nb = f.sch.step_next();
        if (nb) {
            AdvanceArgs tr = f.sch.advance_args(0);
            tr.mode = ADV_TRUNK;
            tr.st = slots.data();
            for (int i = 0; i < tr.n_seq; ++i) adv_row(tr, i);
        }
        CHECK_OK(ahead_commit(f, t));
        ahead_publish(f, ids, n_spec, t + 1);
        if (nb) {
            f.sch.promote_next();
            b = nb;
            ++run.ahead;
        } else {
            b = f.sch.step();
            if (!b) break;
        }
        run.steps.push_back(read_rows(b, f.sch.plan(), f.kv));
    }
    ahead_finish(f, ids, run);
    return run;
}
}  /* namespace */

/* A step issued ahead is the step the scheduler would have built after the commit: the same
 * tokens, positions, slots (each through its own table), lengths, context and num_accepted on
 * every row, once the card's advance has filled in what the host only bounded. The host sizes
 * such a step at the furthest context it can reach and the card's acceptance places it; a
 * disagreement puts K/V at wrong positions or reads the wrong token, and the output is silently
 * wrong. Run with drafts (a serial head's pipeline) and without (no drafter). */
TEST(a_step_issued_ahead_equals_the_step_built_after_the_commit) {
    for (int n_spec : { 0, 4 }) {
        const int T = 24;
        const AheadRun a = ahead_reference(n_spec, T);
        const AheadRun b = ahead_pipelined(n_spec, T);
        CHECK_EQ(b.ahead, T);                       /* every step after the first ran ahead */
        CHECK_EQ(b.card_host_disagree, 0);
        REQUIRE_EQ(a.steps.size(), b.steps.size());
        REQUIRE_EQ(a.steps.size(), (size_t)T + 1);
        for (size_t t = 0; t < a.steps.size(); ++t) {
            const bool same = a.steps[t] == b.steps[t];
            CHECK(same);
            if (!same) std::fprintf(stderr, "    n_spec %d: step %zu differs\n", n_spec, t);
            CHECK_EQ(a.steps[t].bad_slots, 0);
            CHECK_EQ(b.steps[t].bad_slots, 0);
        }
        CHECK(a.out == b.out);
        /* The pipelined run holds blocks up to the furthest position a step issued ahead could
         * reach, and gives back rejected drafts' blocks only on a commit nothing runs ahead of:
         * never fewer than the reference, and at most one block more. */
        REQUIRE_EQ(a.held.size(), b.held.size());
        for (size_t i = 0; i < a.held.size(); ++i) {
            CHECK(b.held[i] >= a.held[i]);
            CHECK(b.held[i] <= a.held[i] + 1);
        }
    }
}

/* ================================================================== --issue-ahead eager */
namespace {
/* A model whose text depends on the position alone: sequence `seq`'s output token q is
 * eager_tok(seq, q), and it ends with an end of text where eager_eos(seq, q) says, an end the
 * scheduler cannot predict. Every request's text and end are then the same however the scheduler
 * batches, so two schedules can be compared by their text. */
int32_t eager_tok(uint64_t seq, int64_t q) { return 30000 + (int32_t)seq * 500 + (int32_t)q; }
bool    eager_eos(uint64_t seq, int64_t q) {
    return q >= 6 && ahead_mix(seq, (uint64_t)q) % 7 == 0;
}

struct EagerRun {
    std::vector<std::vector<int32_t>> out;
    int steps = 0, ahead = 0, ahead_queued = 0, left_out = 0;
    int misplaced = 0, bad_slots = 0, unfinished = 0;
};

/* The engine's order (Engine::step_loop) with every step the scheduler allows issued ahead: the
 * step's sampler, the card's acceptance, step_next and the trunk advance on its build, the commit,
 * then promote_next, or step() when nothing was issued. Ten requests through four sequence slots,
 * each ending at max_tokens (which the scheduler predicts) or at an end of text (which it does
 * not). */
EagerRun eager_run(bool eager) {
    EagerRun run;
    Fixture f;
    f.build();
    f.cfg.max_seqs = 4;
    f.cfg.issue_ahead_eager = eager;
    CHECK_OK(f.start());
    std::vector<uint64_t> ids;
    for (int i = 0; i < 10; ++i) {
        auto r = f.request(40 + 8 * i, 8 + 3 * i);
        r->speculation_fixed = true;
        ids.push_back(f.add(std::move(r)));
    }
    std::vector<StepSlot> slots((size_t)f.cfg.max_seqs);
    const RadBatch* b = f.sch.step();
    for (int k = 0; b && k < 600; ++k) {
        ++run.steps;
        const StepPlan& p = f.sch.plan();
        const size_t rows = p.e.size();
        std::vector<int32_t> y((size_t)b->n_out + 1, -1), tok(rows, 0), acc(rows, 0);
        std::vector<uint8_t> eos(rows, 0);
        for (size_t i = 0; i < rows; ++i) {
            const StepEntry& e = p.e[i];
            if (e.dev_out < 0) continue;
            const Request* r = f.sch.find(e.seq);
            const int64_t q = r ? (int64_t)r->output.size() : 0;
            tok[i] = y[(size_t)e.dev_out] = eager_tok(e.seq, q);
            eos[i] = eager_eos(e.seq, q);
        }
        AdvanceArgs ac = f.sch.advance_args(0);
        ac.mode = ADV_ACCEPT;
        ac.st = slots.data();
        ac.src = y.data();
        for (int i = 0; i < ac.n_seq; ++i) adv_row(ac, i);
        const bool queued = f.sch.metrics().queue_depth > 0;
        const RadBatch* nb = f.sch.step_next();
        if (nb) {
            AdvanceArgs tr = f.sch.advance_args(0);
            tr.mode = ADV_TRUNK;
            tr.st = slots.data();
            for (int i = 0; i < tr.n_seq; ++i) adv_row(tr, i);
            ++run.ahead;
            if (queued) ++run.ahead_queued;
            if ((size_t)nb->n_seq < rows) ++run.left_out;
        }
        Scheduler::StepResult res;
        res.n_seq = (int)rows;
        res.n_accepted = acc.data();
        res.token = tok.data();
        res.eos = eos.data();
        CHECK_OK(f.sch.commit(res));
        if (nb) {
            f.sch.promote_next();
            b = nb;
        } else {
            b = f.sch.step();
        }
        if (!b) break;
        /* Every decode row of the step now open continues its committed text: the last token
         * committed, at the position after it, whoever placed it (the builder, or the card's
         * advance behind a step issued ahead). */
        const StepPlan& q = f.sch.plan();
        for (size_t i = 0; i < q.e.size(); ++i) {
            const StepEntry& e = q.e[i];
            if (e.is_prefill) continue;
            const Request* r = f.sch.find(e.seq);
            const int32_t at = b->cu_seqlens[i];
            if (!r || r->output.empty() || b->token_ids[at] != r->output.back() ||
                b->positions[at] != (int32_t)r->n_computed)
                ++run.misplaced;
        }
        run.bad_slots += read_rows(b, q, f.kv).bad_slots;
    }
    for (uint64_t id : ids) {
        const Request* r = f.sch.find(id);
        run.out.push_back(r ? r->output : std::vector<int32_t>{});
        if (!r || r->state != ReqState::Finished) ++run.unfinished;
    }
    return run;
}
}  /* namespace */

/* --issue-ahead eager issues the next step ahead while requests wait that the full step could not
 * admit (every sequence slot taken), and behind a request that just ended, leaving its row out;
 * auto issues neither. Every row is still where the committed text puts it, every slot where its
 * table puts it, and every request's text and end are the same, since a step issued ahead verifies
 * what the full step would have. */
TEST(eager_issues_ahead_where_the_full_step_could_not_change_the_batch) {
    const EagerRun a = eager_run(false), e = eager_run(true);
    CHECK_EQ(a.ahead_queued, 0);
    CHECK_EQ(a.left_out, 0);
    CHECK(e.ahead_queued > 0);
    CHECK(e.left_out > 0);
    CHECK(e.ahead > a.ahead);
    for (const EagerRun* r : { &a, &e }) {
        CHECK_EQ(r->misplaced, 0);
        CHECK_EQ(r->bad_slots, 0);
        CHECK_EQ(r->unfinished, 0);
    }
    CHECK(a.out == e.out);
    if (!(e.ahead_queued > 0 && e.left_out > 0))
        fprintf(stderr, "    auto %d steps, %d ahead; eager %d steps, %d ahead, %d queued, %d "
                "left out\n", a.steps, a.ahead, e.steps, e.ahead, e.ahead_queued, e.left_out);
}

/* What eager refuses while requests wait: a free sequence slot with a request the step could
 * admit, a running request predicted to end at the commit in flight (its next token is its
 * last), a row whose request already ended, a preempted request past --preempt-wait-ms, and one
 * whose media is not encoded. */
TEST(eager_leaves_the_next_step_to_the_full_step_where_it_could_admit) {
    auto two_running = [](Fixture& f, int max_tokens, int64_t max_seqs = 2) {
        f.build();
        f.cfg.max_seqs = max_seqs;
        f.cfg.issue_ahead_eager = true;
        CHECK_OK(f.start());
        for (int mt : { max_tokens, 64 }) {
            auto r = f.request(40, mt);
            r->speculation_fixed = true;
            f.add(std::move(r));
        }
        CHECK(f.sch.step() != nullptr);
        f.commit_plain();
        CHECK(f.sch.step() != nullptr);              /* both decoding, every slot taken */
    };
    {
        Fixture f;
        two_running(f, 64);
        CHECK(f.submit(40, 8) != 0);
        CHECK(f.sch.step_next() != nullptr);         /* no slot for it: blocked */
    }
    {
        Fixture f;
        two_running(f, 64, /*max_seqs=*/3);
        CHECK(f.submit(40, 8) != 0);
        CHECK(f.sch.step_next() == nullptr);         /* a free slot and room: the step admits */
    }
    {
        Fixture f;
        two_running(f, 2);                           /* the step in flight brings its last token */
        CHECK(f.submit(40, 8) != 0);
        CHECK(f.sch.step_next() == nullptr);         /* an end is predicted: a slot comes free */
    }
    {
        Fixture f;
        two_running(f, 64);
        /* Cancelled while the step in flight carries it: its slot comes back at that commit. */
        CHECK_OK(f.sch.cancel(f.sch.plan().e[0].seq));
        CHECK(f.submit(40, 8) != 0);
        CHECK(f.sch.step_next() == nullptr);
    }
    {
        Fixture f;
        two_running(f, 64);
        CHECK_OK(f.sch.cancel(f.sch.plan().e[0].seq));
        CHECK(f.sch.step_next() != nullptr);         /* no queue: its row is left out */
        CHECK_EQ((int)f.sch.plan().e.size(), 2);
    }
    {
        Fixture f;
        two_running(f, 64);
        std::shared_ptr<mm::Item> item;
        CHECK(f.submit_unencoded(40, 8, &item) != 0);
        CHECK(f.sch.step_next() == nullptr);         /* the encoder runs between full steps */
    }
    /* A request preempted for room that cannot prefill yet waits beside a step issued ahead,
     * until --preempt-wait-ms (here 0: at once) makes the full step reclaim for it. */
    for (const int64_t wait_ms : { (int64_t)5000, (int64_t)0 }) {
        Fixture f;
        f.build(/*blocks=*/26, /*states=*/64);
        f.cfg.preempt_wait_ms = wait_ms;
        f.cfg.issue_ahead_eager = true;
        CHECK_OK(f.start());
        auto ra = f.request(287, 64);
        ra->priority = 5;
        ra->speculation_fixed = true;
        f.add(std::move(ra));
        auto rb = f.request(128, 64);
        rb->speculation_fixed = true;
        const uint64_t b = f.add(std::move(rb));
        CHECK(f.sch.step() != nullptr);
        f.commit_plain();
        CHECK(f.sch.step() != nullptr);              /* b's next token preempts it */
        CHECK_EQ((int)f.sch.find(b)->state, (int)ReqState::Preempted);
        CHECK_EQ(f.sch.step_next() != nullptr, wait_ms != 0);
    }
}

/* A queue head the pool refused blocks the step ahead only until its refusal could change:
 * while the kept refusal stands (Scheduler::KVRefusal) eager issues ahead, and once room comes
 * back the full step asks the head again. */
TEST(eager_issues_ahead_while_the_heads_kv_refusal_stands) {
    for (const bool eager : { false, true }) {
        Fixture f;
        f.build(/*blocks=*/24, /*states=*/64);
        f.cfg.issue_ahead_eager = eager;
        CHECK_OK(f.start());
        auto ra = f.request(160, 30);
        ra->speculation_fixed = true;
        const uint64_t a = f.add(std::move(ra));
        REQUIRE(f.sch.step() != nullptr);
        f.commit_plain();
        const uint64_t b = f.submit(240, 8);           /* 15 blocks of the 13 beside a */
        REQUIRE(f.sch.step() != nullptr);              /* a decodes; b is asked and refused */
        CHECK_EQ((int)f.sch.find(b)->state, (int)ReqState::Waiting);
        const RadBatch* nb = f.sch.step_next();
        CHECK_EQ(nb != nullptr, eager);
        if (!nb) continue;
        CHECK_EQ(nb->n_seq, 1);
        f.commit_plain();
        f.sch.promote_next();
        /* Room comes back (a cancelled while the step ahead carries it): the next full step is
         * left to ask b. */
        CHECK_OK(f.sch.cancel(a));
        CHECK(f.sch.step_next() == nullptr);
    }
}

/* With prompt lookup as the only drafter, eager issues plain steps ahead while the last commit's
 * lookup finds nothing that pays, and builds the step after one that does after the commit, where
 * the lookup verifies. Never behind a step that verifies lookup drafts. The text is the model's
 * either way; auto issues nothing ahead. */
namespace {
struct LookupRun {
    std::vector<int32_t> out;
    int steps = 0, ahead = 0, verify_steps = 0, ahead_behind_verify = 0, misplaced = 0;
};
/* A reply of novel tokens, then a copy of a stretch of its prompt, then novel tokens again. */
int32_t lookup_tok(const std::vector<int32_t>& prompt, int64_t q) {
    if (q >= 20 && q < 80) return prompt[(size_t)(q - 20 + 16)];
    return 50000 + (int32_t)q;
}
LookupRun lookup_run(bool eager) {
    LookupRun run;
    Fixture f;
    f.build();
    f.cfg.n_spec = 4;
    f.cfg.issue_ahead_eager = eager;
    CHECK_OK(f.start());
    auto req = f.request(160, 110);
    for (int i = 0; i < 160; ++i) req->prompt[(size_t)i] = 40000 + (int32_t)((i * 37) % 160);
    req->speculation_fixed = true;
    const std::vector<int32_t> prompt = req->prompt;
    const uint64_t id = f.add(std::move(req));
    std::vector<StepSlot> slots((size_t)f.cfg.max_seqs);
    const RadBatch* b = f.sch.step();
    for (int k = 0; b && k < 400; ++k) {
        ++run.steps;
        const StepPlan& p = f.sch.plan();
        const size_t rows = p.e.size();
        std::vector<int32_t> y((size_t)b->n_out + 1, -1), tok(rows, 0), acc(rows, 0);
        std::vector<uint8_t> eos(rows, 0);
        bool verifies = false;
        for (size_t i = 0; i < rows; ++i) {
            const StepEntry& e = p.e[i];
            if (e.dev_out < 0) continue;
            const int64_t q0 = (int64_t)f.sch.find(e.seq)->output.size();
            int32_t a = 0;
            while (a < e.n_spec && e.draft && e.draft[a] == lookup_tok(prompt, q0 + a)) ++a;
            for (int j = 0; j <= e.n_spec; ++j)
                y[(size_t)(e.dev_out + j)] = lookup_tok(prompt, q0 + j);
            acc[i] = a;
            tok[i] = lookup_tok(prompt, q0 + a);
            verifies = verifies || e.n_spec > 0;
        }
        if (verifies) ++run.verify_steps;
        AdvanceArgs ac = f.sch.advance_args(0);
        ac.mode = ADV_ACCEPT;
        ac.st = slots.data();
        ac.src = y.data();
        for (int i = 0; i < ac.n_seq; ++i) adv_row(ac, i);
        /* The engine asks for a step ahead with prompt lookup alone only under eager
         * (Engine::step_loop, pipelining_). */
        const RadBatch* nb = eager ? f.sch.step_next() : nullptr;
        if (nb) {
            AdvanceArgs tr = f.sch.advance_args(0);
            tr.mode = ADV_TRUNK;
            tr.st = slots.data();
            for (int i = 0; i < tr.n_seq; ++i) adv_row(tr, i);
            ++run.ahead;
            if (verifies) ++run.ahead_behind_verify;
        }
        Scheduler::StepResult res;
        res.n_seq = (int)rows;
        res.n_accepted = acc.data();
        res.token = tok.data();
        res.eos = eos.data();
        CHECK_OK(f.sch.commit(res));
        if (nb) {
            f.sch.promote_next();
            b = nb;
        } else {
            b = f.sch.step();
        }
        if (!b) break;
        const StepPlan& q = f.sch.plan();
        for (size_t i = 0; i < q.e.size(); ++i) {
            const Request* r = f.sch.find(q.e[i].seq);
            const int32_t at = b->cu_seqlens[i];
            if (!r || r->output.empty() || b->token_ids[at] != r->output.back() ||
                b->positions[at] != (int32_t)r->n_computed)
                ++run.misplaced;
        }
    }
    run.out = f.sch.find(id)->output;
    return run;
}
}  /* namespace */

TEST(eager_pipelines_prompt_lookup_alone_between_its_verifies) {
    const LookupRun a = lookup_run(false), e = lookup_run(true);
    CHECK_EQ(a.out.size(), (size_t)110);
    CHECK(a.out == e.out);
    CHECK(e.ahead > 10);                             /* the novel stretches run ahead */
    CHECK(e.verify_steps > 0);                       /* the copied stretch is verified */
    CHECK_EQ(e.ahead_behind_verify, 0);
    CHECK_EQ(a.misplaced, 0);
    CHECK_EQ(e.misplaced, 0);
    CHECK(e.steps < a.steps + 4);                    /* a verify a step late, no more */
    if (!(e.ahead > 10 && e.verify_steps > 0))
        fprintf(stderr, "    auto %d steps (%d verify); eager %d steps (%d verify, %d ahead)\n",
                a.steps, a.verify_steps, e.steps, e.verify_steps, e.ahead);
}

/* ================================================================== a block drafter on the card */
namespace {
/* Every pass of a block drafter's run: each step's trunk batch, then its context and query
 * passes, as the card holds them once its advances have run. */
struct BlockRun {
    std::vector<BatchRows> trunk, context, query;
    std::vector<std::vector<int32_t>> out;
    int ahead = 0;
    int card_host_disagree = 0;
};
constexpr int kBlk = 8, kBlkDepth = 7;
constexpr int32_t kBlkMask = 99;

/* The host's driver: both passes built after the commit, from the committed sequence. */
BlockRun block_reference(int steps, int blk = kBlk, int depth = kBlkDepth) {
    Fixture f;
    std::vector<uint64_t> ids;
    ahead_setup(f, kBlkDepth, ids);
    BlockRun run;
    const RadBatch* b = f.sch.step();
    if (!b) return run;
    run.trunk.push_back(read_rows(b, f.sch.plan(), f.kv));
    Scheduler::BlockRow rows[4];
    for (int t = 0; t < steps; ++t) {
        CHECK_OK(ahead_commit(f, t));
        CHECK_EQ(f.sch.block_begin(blk, depth, 0, kBlkMask, rows, 4), 3);
        const RadBatch* cb = f.sch.block_context(t + 1);
        if (!cb) { CHECK(cb != nullptr); return run; }
        run.context.push_back(read_rows(cb, f.sch.plan(), f.kv));
        const RadBatch* qb = f.sch.block_query(t + 1);
        if (!qb) { CHECK(qb != nullptr); return run; }
        /* The query plan is the scheduler's own; its rows are the drafting sequences in order. */
        StepPlan qp;
        for (int i = 0; i < 3; ++i) { StepEntry e; e.seq = rows[i].seq; qp.e.push_back(e); }
        run.query.push_back(read_rows(qb, qp, f.kv));
        f.sch.block_end();
        ahead_publish(f, ids, depth, t + 1);
        b = f.sch.step();
        if (!b) break;
        run.trunk.push_back(read_rows(b, f.sch.plan(), f.kv));
    }
    for (uint64_t id : ids) run.out.push_back(f.sch.find(id)->output);
    return run;
}

/* The card's driver (Engine::issue_block_drafter): the step's acceptance into the StepSlots, both
 * passes built before the commit with the query rows placed by ADV_BLOCK, the proposals into the
 * slots (ADV_BTAKE), expect_draft and step_next with ADV_TRUNK, then the commit, block_end, the
 * drafts published and promote_next. */
BlockRun block_pipelined(int steps, int blk = kBlk, int depth = kBlkDepth) {
    Fixture f;
    std::vector<uint64_t> ids;
    ahead_setup(f, kBlkDepth, ids);
    BlockRun run;
    std::vector<StepSlot> slots((size_t)f.cfg.max_seqs);
    const RadBatch* b = f.sch.step();
    if (!b) return run;
    run.trunk.push_back(read_rows(b, f.sch.plan(), f.kv));
    Scheduler::BlockRow rows[4];
    for (int t = 0; t < steps; ++t) {
        const StepPlan& p = f.sch.plan();
        std::vector<int32_t> y((size_t)b->n_out + 1, -1);
        for (const StepEntry& e : p.e) {
            if (e.dev_out < 0) continue;
            const int32_t a = ahead_acc(e.seq, t, e.n_spec);
            for (int j = 0; j <= e.n_spec; ++j)
                y[(size_t)(e.dev_out + j)] = j < a ? ahead_draft(e.seq, t, j) : ahead_tok(e.seq, t);
        }
        AdvanceArgs acc = f.sch.advance_args(0);
        acc.mode = ADV_ACCEPT;
        acc.st = slots.data();
        acc.src = y.data();
        for (int i = 0; i < acc.n_seq; ++i) adv_row(acc, i);
        for (const StepEntry& e : p.e) {
            const StepSlot& S = slots[(size_t)e.card];
            if (S.acc != ahead_acc(e.seq, t, e.n_spec) || S.tok[0] != ahead_tok(e.seq, t))
                ++run.card_host_disagree;
        }

        CHECK_EQ(f.sch.block_begin(blk, depth, 0, kBlkMask, rows, 4, /*on_card=*/true), 3);
        const RadBatch* cb = f.sch.block_context(t + 1);
        if (!cb) { CHECK(cb != nullptr); return run; }
        run.context.push_back(read_rows(cb, f.sch.plan(), f.kv));
        const RadBatch* qb = f.sch.block_query(t + 1);
        if (!qb) { CHECK(qb != nullptr); return run; }
        AdvanceArgs q = f.sch.advance_args(0);
        q.mode = ADV_BLOCK;
        q.st = slots.data();
        for (int i = 0; i < q.n_seq; ++i) adv_row(q, i);
        StepPlan qp;
        for (int i = 0; i < 3; ++i) { StepEntry e; e.seq = rows[i].seq; qp.e.push_back(e); }
        run.query.push_back(read_rows(qb, qp, f.kv));
        /* The block's proposals for step t + 1, taken behind the anchor, at the drafter's pitch
         * (its own block's depth): a short block fills a row's front. */
        std::vector<int32_t> prop((size_t)3 * kBlkDepth);
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < depth; ++j)
                prop[(size_t)(i * kBlkDepth + j)] = ahead_draft(rows[i].seq, t + 1, j);
        AdvanceArgs tk = f.sch.advance_args(0);
        tk.mode = ADV_BTAKE;
        tk.round = depth;
        tk.src = prop.data();
        tk.src_pitch = kBlkDepth;
        tk.st = slots.data();
        for (int i = 0; i < tk.n_seq; ++i) adv_row(tk, i);
        for (int i = 0; i < 3; ++i) f.sch.expect_draft(rows[i].seq, depth);

        const RadBatch* nb = f.sch.step_next();
        if (nb) {
            AdvanceArgs tr = f.sch.advance_args(0);
            tr.mode = ADV_TRUNK;
            tr.st = slots.data();
            for (int i = 0; i < tr.n_seq; ++i) adv_row(tr, i);
        }
        CHECK_OK(ahead_commit(f, t));
        f.sch.block_end();
        ahead_publish(f, ids, depth, t + 1);
        if (nb) {
            f.sch.promote_next();
            b = nb;
            ++run.ahead;
        } else {
            b = f.sch.step();
            if (!b) break;
        }
        run.trunk.push_back(read_rows(b, f.sch.plan(), f.kv));
    }
    for (uint64_t id : ids) run.out.push_back(f.sch.find(id)->output);
    return run;
}
}  /* namespace */

/* A block drafter on the card runs the passes the host's driver runs after the commit: the same
 * trunk steps, and context and query passes with the same positions, lengths and slots once the
 * card's advances have filled in what the host only bounded, and the same query tokens. Its query
 * block is staged before the step's acceptance is known, at the furthest anchor; a wrong position
 * drafts from the wrong place (acceptance collapses, no error) and a wrong slot writes the
 * drafter's K/V into another block. Every step after the first runs issued ahead.
 *
 * The context pass's token ids are not compared: that pass reads hidden states and no ids
 * (Scheduler::block_context), and staged before the commit, its accepted positions are not in the
 * sequence yet. */
TEST(a_block_drafter_on_the_card_runs_the_passes_the_hosts_driver_runs) {
    const int T = 24;
    const BlockRun a = block_reference(T);
    const BlockRun b = block_pipelined(T);
    CHECK_EQ(b.ahead, T);
    CHECK_EQ(b.card_host_disagree, 0);
    REQUIRE_EQ(a.trunk.size(), (size_t)T + 1);
    REQUIRE_EQ(a.trunk.size(), b.trunk.size());
    REQUIRE_EQ(a.context.size(), b.context.size());
    REQUIRE_EQ(a.query.size(), b.query.size());
    for (size_t t = 0; t < a.trunk.size(); ++t) {
        CHECK(a.trunk[t] == b.trunk[t]);
        CHECK_EQ(b.trunk[t].bad_slots, 0);
    }
    for (size_t t = 0; t < a.context.size(); ++t) {
        BatchRows ca = a.context[t], cb = b.context[t];
        ca.tok.clear();
        cb.tok.clear();
        const bool same_c = ca == cb, same_q = a.query[t] == b.query[t];
        CHECK(same_c);
        CHECK(same_q);
        if (!same_c || !same_q)
            std::fprintf(stderr, "    step %zu: context %s, query %s\n", t,
                         same_c ? "same" : "differs", same_q ? "same" : "differs");
        CHECK_EQ(a.context[t].bad_slots, 0);
        CHECK_EQ(b.context[t].bad_slots, 0);
        CHECK_EQ(a.query[t].bad_slots, 0);
        CHECK_EQ(b.query[t].bad_slots, 0);
    }
    CHECK(a.out == b.out);
}

/* The same at DFlash2's short block (--draft-short-from: 4 rows, 3 proposals), which the card's driver
 * runs once enough sequences decode (Engine::block_shape): the query pass of the short block, its
 * proposals taken from the front of each row at the drafter's pitch, and the step issued ahead
 * verifying 3 of them. */
TEST(a_block_drafters_short_block_on_the_card_runs_the_passes_the_hosts_driver_runs) {
    const int T = 24;
    const BlockRun a = block_reference(T, 4, 3);
    const BlockRun b = block_pipelined(T, 4, 3);
    CHECK_EQ(b.ahead, T);
    CHECK_EQ(b.card_host_disagree, 0);
    REQUIRE_EQ(a.trunk.size(), (size_t)T + 1);
    REQUIRE_EQ(a.trunk.size(), b.trunk.size());
    REQUIRE_EQ(a.context.size(), b.context.size());
    REQUIRE_EQ(a.query.size(), b.query.size());
    for (size_t t = 0; t < a.trunk.size(); ++t) {
        CHECK(a.trunk[t] == b.trunk[t]);
        CHECK_EQ(b.trunk[t].bad_slots, 0);
    }
    for (size_t t = 0; t < a.context.size(); ++t) {
        BatchRows ca = a.context[t], cb = b.context[t];
        ca.tok.clear();
        cb.tok.clear();
        const bool same_c = ca == cb, same_q = a.query[t] == b.query[t];
        CHECK(same_c);
        CHECK(same_q);
        if (!same_c || !same_q)
            std::fprintf(stderr, "    step %zu: context %s, query %s\n", t,
                         same_c ? "same" : "differs", same_q ? "same" : "differs");
        CHECK_EQ(a.context[t].bad_slots, 0);
        CHECK_EQ(b.context[t].bad_slots, 0);
        CHECK_EQ(a.query[t].bad_slots, 0);
        CHECK_EQ(b.query[t].bad_slots, 0);
    }
    CHECK(a.out == b.out);
}

/* ================================================================== the token budget per token */
/* A verify step emits up to 1 + n_spec tokens at once. The budget (max_tokens, and the context)
 * is applied token by token before each reaches the sink: trimming `output` afterwards would leave
 * the overshoot already streamed, and the same prompt at the same max_tokens would come back
 * longer with speculation on. `output` alone cannot show this; the sink is the client's view. */
TEST(a_verify_step_at_the_max_tokens_edge_streams_exactly_max_tokens) {
    server::Sink sink;
    Fixture f;
    f.build();
    f.cfg.n_spec = 4;
    CHECK_OK(f.start());
    const uint64_t id = f.submit_to(&sink, 40, /*max_tokens=*/3);
    REQUIRE(f.sch.step() != nullptr);
    f.commit_plain(5);
    int32_t draft[4] = { 21, 22, 23, 24 };
    CHECK_OK(f.sch.set_draft(id, draft, 4));
    REQUIRE(f.sch.step() != nullptr);
    CHECK_EQ(f.sch.plan().e[0].n_spec, 4);
    CHECK_OK(f.commit(9, 0, [](const StepEntry& e) { return e.n_spec; }));   /* all accepted */

    CHECK_EQ(sink.n_produced(), (int64_t)3);
    server::SinkToken got[8];
    REQUIRE_EQ(sink.read(got, 8), (size_t)3);
    CHECK_EQ(got[0].token, 5); CHECK_EQ(got[1].token, 21); CHECK_EQ(got[2].token, 22);
    CHECK_EQ((int)sink.finish_reason(), (int)server::Finish::Length);
    const Request* r = f.sch.find(id);
    CHECK_EQ((int)r->output.size(), 3);
    CHECK_EQ(r->finish_reason, std::string("length"));
}

/* The context bounds the stream the same way, with no max_tokens at all. */
TEST(a_verify_step_at_the_context_edge_streams_exactly_the_room_left) {
    server::Sink sink;
    Fixture f;
    f.build();
    f.cfg.max_ctx = 170;
    f.cfg.n_spec = 4;
    CHECK_OK(f.start());
    const uint64_t id = f.submit_to(&sink, 160, /*max_tokens=*/0);
    REQUIRE(f.sch.step() != nullptr);
    f.commit_plain(5);
    int32_t draft[4] = { 21, 22, 23, 24 };
    for (int guard = 0; guard < 8 && !sink.done(); ++guard) {
        CHECK_OK(f.sch.set_draft(id, draft, 4));
        REQUIRE(f.sch.step() != nullptr);
        CHECK_OK(f.commit(9, 0, [](const StepEntry& e) { return e.n_spec; }));
    }
    CHECK(sink.done());
    CHECK_EQ(sink.n_produced(), (int64_t)10);           /* 170 - 160 */
    CHECK_EQ((int)f.sch.find(id)->output.size(), 10);
    CHECK_EQ((int)sink.finish_reason(), (int)server::Finish::Length);
}

/* An end-of-generation token ends an ordinary request after its accepted drafts and the token are
 * streamed; with ignore_eos the request runs on, and the same tokens reach the client. */
TEST(an_end_of_generation_token_after_accepted_drafts_ends_the_request_after_them) {
    for (int ignore = 0; ignore < 2; ++ignore) {
        server::Sink sink;
        Fixture f;
        f.build();
        f.cfg.n_spec = 4;
        CHECK_OK(f.start());
        auto r = f.request(40, 64);
        r->sink = &sink;
        r->ignore_eos = ignore != 0;
        const uint64_t id = f.add(std::move(r));
        REQUIRE(f.sch.step() != nullptr);
        f.commit_plain(5);
        int32_t draft[4] = { 21, 22, 23, 24 };
        CHECK_OK(f.sch.set_draft(id, draft, 4));
        REQUIRE(f.sch.step() != nullptr);
        CHECK_OK(f.commit(9, /*eos=*/1, [](const StepEntry&) { return 2; }));
        CHECK_EQ(sink.n_produced(), (int64_t)4);          /* 5, then 21 22 9 */
        if (ignore) {
            CHECK(!sink.done());
            CHECK_EQ((int)f.sch.find(id)->state, (int)ReqState::Running);
        } else {
            CHECK_EQ((int)sink.finish_reason(), (int)server::Finish::Stop);
            CHECK_EQ(f.sch.find(id)->finish_reason, std::string("stop"));
        }
    }
}

/* ================================================================== a recycled slot */
/* Slots are recycled, and every piece of drafter state must start over with the request in it. A
 * serial head's history watermark left from the slot's last tenant empties the next prompt's
 * history pass, so the head drafts against another request's K/V and greedy output varies from
 * request to request with speculation on. */
TEST(a_request_in_a_recycled_slot_runs_its_serial_heads_whole_history) {
    Fixture f;
    f.build();
    f.cfg.n_spec = 4;
    f.prog.drafter.kind  = RAD_DRAFT_SERIAL;
    f.prog.drafter.depth = 4;
    CHECK_OK(f.start());

    auto history = [&](int expect_rows) {
        int rounds = 4;
        Scheduler::SerialRow rows[4];
        (void)f.sch.serial_begin(&rounds, rows, 4);
        const RadBatch* hb = f.sch.serial_batch(0, 1);
        if (expect_rows >= 0) {
            CHECK(hb != nullptr);
            if (hb) CHECK_EQ(hb->n_tok, expect_rows);
        }
    };
    const uint64_t a = f.submit(160, 2);
    REQUIRE(f.sch.step() != nullptr);
    history(160);
    f.commit_plain(11);
    f.sch.serial_end(1);
    REQUIRE(f.sch.step() != nullptr);              /* the decode that finishes it */
    history(-1);
    f.commit_plain(12);
    f.sch.serial_end(1);
    CHECK_EQ((int)f.sch.find(a)->state, (int)ReqState::Finished);
    CHECK_OK(f.sch.reap(a));

    f.submit(96, 8);                               /* takes the slot A left */
    REQUIRE(f.sch.step() != nullptr);
    history(96);
    f.commit_plain(13);
    f.sch.serial_end(1);
}

/* The same for a block drafter's filled range: a range left from the slot's last tenant (here a
 * prefix hit's floor at 512) would keep the next request's drafter waiting for a window that
 * never slides past it. */
TEST(a_request_in_a_recycled_slot_starts_its_block_drafters_cache_from_nothing) {
    Fixture f;
    f.build(/*blocks=*/4096, /*states=*/64, /*max_tok=*/512, /*max_ctx=*/8192);
    f.cfg.n_spec = 7;
    f.prog.drafter.kind = RAD_DRAFT_BLOCK;
    f.prog.drafter.window = 512;
    KVGroupInfo w;                                 /* the drafter's own group, not prefix-cached */
    w.name = "draft";
    w.decl.kind = RAD_KV_WINDOW;
    w.decl.window = 512;
    w.block_size = 16;
    f.prog.kv_groups.push_back(w);
    f.kv.setup(f.prog.kv_groups, f.cfg.max_ctx, 4096, 64);
    f.pc.groups = { 0 };
    CHECK_OK(f.start());

    /* A: a hit resumed at 512 leaves its drafter's cache starting there. */
    f.pc.seed(1024); f.pc.lin = 1024; f.pc.src = 3;
    const uint64_t a = f.submit(1100, 1);
    Scheduler::BlockRow rows[4];
    for (int st = 0; st < 8 && f.sch.find(a)->state != ReqState::Finished; ++st) {
        REQUIRE(f.sch.step() != nullptr);
        if (st == 0) CHECK_EQ(f.sch.plan().e[0].ctx_len, 512);
        f.commit_plain(11);
        (void)f.sch.block_begin(8, 7, 512, 99, rows, 4);
        f.sch.block_end();
    }
    CHECK_EQ((int)f.sch.find(a)->state, (int)ReqState::Finished);
    CHECK_OK(f.sch.reap(a));

    /* B, no hit, in A's slot: its drafter's cache starts at its own first row. */
    f.pc.attn = 0; f.pc.lin = 0; f.pc.src = -1;
    const uint64_t b = f.submit(96, 8);
    REQUIRE(f.sch.step() != nullptr);
    f.commit_plain(11);
    CHECK_EQ(f.sch.block_begin(8, 7, 512, 99, rows, 4), 1);
    CHECK_EQ((int)rows[0].seq, (int)b);
    f.sch.block_end();
}

/* ================================================================== num_accepted */
/* num_accepted is one-based on every row and staged on every step: 1 on every prefill row (first
 * chunk, warm chunk, or admission), the previous verify's accepted count + 1 on a decode row, and
 * the card's array equal to the plan whether or not the step drafted. A prefill row at 0 has a
 * warm chunk read its rolling windows at -1 (a foreign token, or the slot before); an array
 * staged only on drafting steps leaves the linear kernels a stale count. Both are silent. */
TEST(num_accepted_is_one_based_on_every_row_and_staged_on_every_step) {
    Fixture f;
    f.build();
    f.cfg.n_spec = 4;
    CHECK_OK(f.start());
    const uint64_t big = f.submit(600, 4);          /* three chunks: 256, 256, 88 */
    const uint64_t spec = f.submit(40, 200);
    const uint64_t plain = f.submit(48, 200);
    auto r = f.sch.find(plain);
    r->may_speculate = false;
    std::unordered_map<uint64_t, int32_t> last_acc;
    uint32_t rng = 777;
    int prefill_rows = 0, verify_rows = 0, plain_rows = 0;
    for (int step = 0; step < 30; ++step) {
        int32_t draft[4] = { 31, 32, 33, 34 };
        if (f.sch.find(spec) && f.sch.find(spec)->n_computed > 0) (void)f.sch.set_draft(spec, draft, 4);
        const RadBatch* b = f.sch.step();
        if (!b) break;
        REQUIRE(b->num_accepted != nullptr);
        const StepPlan& p = f.sch.plan();
        for (size_t i = 0; i < p.e.size(); ++i) {
            const StepEntry& e = p.e[i];
            CHECK(e.n_accepted >= 1);
            CHECK_EQ(b->num_accepted[i], e.n_accepted);
            if (e.is_prefill) {
                CHECK_EQ(e.n_accepted, 1);
                ++prefill_rows;
            } else {
                CHECK_EQ(e.n_accepted, last_acc[e.seq] + 1);
                if (e.n_spec > 0) ++verify_rows; else ++plain_rows;
            }
        }
        CHECK_OK(f.commit(7, 0, [&](const StepEntry& e) {
            const int32_t a = random_accept(rng, e);
            if (!e.is_prefill) last_acc[e.seq] = a;
            return a;
        }));
    }
    (void)big;
    CHECK(prefill_rows >= 5);
    CHECK(verify_rows > 5);
    CHECK(plain_rows > 5);
}

/* ================================================================== an embedding input */
/* An embedding input is admitted whole in one step even on a model that checkpoints its linear
 * state: the checkpoint splits do not apply to an input that never resumes. Split there, the
 * whole-or-nothing rule refused it every step, and as the head of the queue it held back every
 * request behind it for good. */
TEST(an_embedding_input_longer_than_the_checkpoint_interval_is_admitted_whole) {
    Fixture f;
    f.build();                                     /* linear state, interval 256, max_tok 512 */
    CHECK_OK(f.start());
    auto r = f.request(300, 1);
    r->embed = true;
    const uint64_t e = f.add(std::move(r));
    const uint64_t n = f.submit(40, 4);
    REQUIRE(e != 0);
    const RadBatch* b = f.sch.step();
    REQUIRE(b != nullptr);
    CHECK_EQ((int)f.sch.find(e)->state, (int)ReqState::Running);
    CHECK_EQ((int)f.sch.find(n)->state, (int)ReqState::Running);
    bool whole = false;
    for (const StepEntry& x : f.sch.plan().e)
        if (x.seq == e) whole = x.n_tokens == 300 && x.produces_token && x.ckpt_slot < 0;
    CHECK(whole);
}

/* The shared context check serves every embedding architecture. Exact-limit inputs need no
 * following generation slot, while generation keeps that slot and both refuse an overflow. */
TEST(the_context_boundary_distinguishes_embeddings_from_generation) {
    for (bool embed : {false, true}) {
        for (int length : {169, 170, 171}) {
            Fixture f;
            f.build(/*blocks=*/4096, /*states=*/64, /*max_tok=*/512, /*max_ctx=*/170,
                    /*windowed=*/false, /*linear=*/false);
            REQUIRE_EQ(f.start(), RAD_OK);
            auto r = f.request(length, 1);
            r->embed = embed;
            const uint64_t id = f.add(std::move(r));
            REQUIRE(id != 0);
            const RadBatch* batch = f.sch.step();
            const bool fits = length < 170 || (embed && length == 170);
            if (fits) {
                REQUIRE(batch != nullptr);
                CHECK_EQ(batch->n_tok, length);
                CHECK_EQ((int)f.sch.find(id)->state, (int)ReqState::Running);
            } else {
                CHECK(batch == nullptr);
                CHECK_EQ((int)f.sch.find(id)->state, (int)ReqState::Failed);
            }
        }
    }
}

/* ================================================================== speculation gates */
/* A request that may not speculate (a constraining grammar that cannot snapshot) gets no draft
 * from either drafter: set_draft takes nothing and prompt lookup proposes nothing, though its
 * text repeats. A draft for it makes the sampler refuse the step. */
TEST(a_request_that_may_not_speculate_gets_no_draft_from_either_drafter) {
    Fixture f;
    f.build();
    f.cfg.n_spec = 4;
    CHECK_OK(f.start());
    auto r = std::make_unique<Request>();
    r->id = f.next_id++;
    r->max_tokens = 200;
    r->may_speculate = false;
    r->prompt.resize(160);
    for (int i = 0; i < 160; ++i) r->prompt[(size_t)i] = 100 + i % 8;
    const uint64_t a = r->id;
    CHECK_OK(f.sch.add(std::move(r)));
    REQUIRE(f.sch.step() != nullptr);
    f.commit_plain(100);
    int32_t draft[4] = { 101, 102, 103, 104 };
    for (int t = 0; t < 20; ++t) {
        CHECK_OK(f.sch.set_draft(a, draft, 4));
        CHECK_EQ(f.sch.find(a)->n_draft, 0);
        REQUIRE(f.sch.step() != nullptr);
        CHECK_EQ(f.sch.plan().e[0].n_spec, 0);
        CHECK_EQ(f.sch.plan().e[0].n_draft, 0);
        f.commit_plain(100 + (t + 1) % 8);           /* the pattern goes on */
    }
    CHECK_EQ(f.sch.metrics().draft_tokens, (int64_t)0);
}

/* ================================================================== the step issued ahead, ends */
/* A request carried by a step issued ahead outlives its end by that step: a cancel and reap keep
 * its blocks and its Request until the step ahead has committed, and take_completed withholds its
 * id until then, because that step still writes its blocks and its sampler is staged after this
 * commit. Released early, a block the step ahead writes goes to a new sequence (cross-request KV
 * corruption) and the sampler state goes away under a staged step. */
TEST(a_cancel_while_a_step_runs_ahead_keeps_the_request_until_that_step_commits) {
    Fixture f;
    f.build(/*blocks=*/20, /*states=*/64);
    CHECK_OK(f.start());
    const int64_t before = f.kv.free_blocks(0);
    auto r = f.request(40, 64);
    r->speculation_fixed = true;
    const uint64_t a = f.add(std::move(r));
    REQUIRE(f.sch.step() != nullptr);
    f.commit_plain();
    REQUIRE(f.sch.step() != nullptr);
    REQUIRE(f.sch.step_next() != nullptr);
    const int64_t held = f.kv.free_blocks(0);
    CHECK(held < before);

    CHECK_OK(f.sch.cancel(a));
    CHECK_OK(f.sch.reap(a));
    std::vector<uint64_t> done, all;
    f.sch.take_completed(&done);
    all.insert(all.end(), done.begin(), done.end());
    CHECK(done.empty());
    CHECK(f.sch.find(a) != nullptr);
    CHECK_EQ(f.kv.free_blocks(0), held);

    f.commit_plain();                              /* the step in flight */
    f.sch.take_completed(&done);
    all.insert(all.end(), done.begin(), done.end());
    CHECK(done.empty());
    CHECK_EQ(f.kv.free_blocks(0), held);           /* the step ahead still writes them */
    CHECK(f.sch.find(a) != nullptr);

    f.sch.promote_next();
    f.commit_plain();                              /* the step ahead */
    CHECK(f.sch.find(a) == nullptr);
    CHECK_EQ(f.kv.free_blocks(0), before);
    f.sch.take_completed(&done);
    all.insert(all.end(), done.begin(), done.end());
    f.sch.take_completed(&done);
    all.insert(all.end(), done.begin(), done.end());
    CHECK_EQ(all.size(), (size_t)1);
    CHECK(!all.empty() && all[0] == a);
}

/* A request that finishes at the commit of a step whose successor is already issued keeps its
 * blocks for that successor, which writes them, and returns them at its commit. The end is one
 * the scheduler could not see coming (an end-of-text it did not draft): a step known to end the
 * request issues nothing ahead (no_step_is_issued_ahead_behind_one_that_ends_its_requests). */
TEST(a_request_finishing_under_a_step_issued_ahead_keeps_its_blocks_for_that_step) {
    Fixture f;
    f.build(/*blocks=*/20, /*states=*/64);
    CHECK_OK(f.start());
    const int64_t before = f.kv.free_blocks(0);
    auto r = f.request(40, /*max_tokens=*/64);
    r->speculation_fixed = true;
    const uint64_t a = f.add(std::move(r));
    REQUIRE(f.sch.step() != nullptr);
    f.commit_plain();
    REQUIRE(f.sch.step() != nullptr);
    REQUIRE(f.sch.step_next() != nullptr);
    const int64_t held = f.kv.free_blocks(0);
    CHECK_OK(f.commit(7, /*eos=*/1));              /* the second token, an end of text: finished */
    CHECK_EQ((int)f.sch.find(a)->state, (int)ReqState::Finished);
    CHECK_EQ(f.kv.free_blocks(0), held);
    f.sch.promote_next();
    f.commit_plain();
    CHECK_EQ(f.kv.free_blocks(0), before);
    CHECK_EQ((int)f.sch.find(a)->output.size(), 2);   /* the step ahead emitted nothing */
}

/* A SCORED row (Request::token_scores) the step in flight brings to max_tokens gets no step issued
 * ahead: it would be a forward pass for a request that finishes at the commit. The step after the
 * commit is planned as usual. */
TEST(no_step_is_issued_ahead_for_a_scored_request_the_step_in_flight_finishes) {
    Fixture f;
    f.build(/*blocks=*/20, /*states=*/64);
    CHECK_OK(f.start());
    const int64_t before = f.kv.free_blocks(0);
    auto r = f.request(40, /*max_tokens=*/2);
    r->speculation_fixed = true;
    r->token_scores = std::make_shared<TokenScores>();
    r->token_scores->tokens = { 1, 2 };
    const uint64_t a = f.add(std::move(r));
    REQUIRE(f.sch.step() != nullptr);
    f.commit_plain();
    REQUIRE(f.sch.step() != nullptr);
    CHECK(f.sch.step_next() == nullptr);
    f.commit_plain();                              /* the second token: finished */
    CHECK_EQ((int)f.sch.find(a)->state, (int)ReqState::Finished);
    CHECK_EQ(f.kv.free_blocks(0), before);
    CHECK_EQ((int)f.sch.find(a)->output.size(), 2);
    CHECK(f.sch.step() == nullptr);
}

/* A row without token_scores whose step in flight leaves a token to decode is an ordinary decode:
 * the step ahead is issued. (A request any step in flight finishes gets none, scored or not.) */
TEST(a_non_scored_row_keeps_the_step_issued_ahead) {
    Fixture f;
    f.build(/*blocks=*/20, /*states=*/64);
    CHECK_OK(f.start());
    auto r = f.request(40, /*max_tokens=*/3);
    r->speculation_fixed = true;
    const uint64_t a = f.add(std::move(r));
    REQUIRE(f.sch.step() != nullptr);
    f.commit_plain();
    REQUIRE(f.sch.step() != nullptr);
    CHECK(f.sch.step_next() != nullptr);
    f.commit_plain();
    f.sch.promote_next();
    f.commit_plain();                              /* the step ahead: the third token */
    CHECK_EQ((int)f.sch.find(a)->output.size(), 3);
}

/* ================================================================== terminal paths */
/* A lone request that outgrows the whole pool fails with the reason the client sees and gives its
 * blocks back; nothing is preempted, since there is nobody to preempt and preempting itself would
 * loop. */
TEST(a_request_no_pool_can_hold_fails_kv_exhausted_and_frees_its_blocks) {
    server::Sink sink;
    Fixture f;
    f.build(/*blocks=*/10, /*states=*/64);         /* 160 tokens */
    CHECK_OK(f.start());
    const int64_t before = f.kv.free_blocks(0);
    const uint64_t a = f.submit_to(&sink, 150, 64);
    for (int t = 0; t < 20 && !sink.done(); ++t) {
        if (!f.sch.step()) break;
        f.commit_plain();
    }
    CHECK(sink.done());
    CHECK_EQ((int)f.sch.find(a)->state, (int)ReqState::Failed);
    CHECK_EQ(f.sch.find(a)->finish_reason, std::string("kv_exhausted"));
    CHECK_EQ(sink.status(), (int)RAD_E_FULL);
    CHECK_EQ(f.kv.free_blocks(0), before);
    CHECK_EQ(f.sch.metrics().preemptions, 0);
    CHECK(f.sch.step() == nullptr);
}

/* The lowest-priority running request that cannot grow while the requests ahead of it hold the
 * pool is preempted by recompute and waits for them, rather than failed: it fits the pool on its
 * own, so failing it returns an error for a request the engine can serve. It re-enters at the
 * front of the queue and runs once they finish. Only a request running alone is failed. */
TEST(the_last_request_short_of_a_block_yields_to_the_requests_ahead_of_it) {
    server::Sink sink;
    Fixture f;
    f.build(/*blocks=*/20, /*states=*/64);         /* 320 tokens */
    CHECK_OK(f.start());
    std::vector<uint64_t> ahead;
    for (int i = 0; i < 3; ++i) ahead.push_back(f.submit(70, 2));   /* 5 blocks, room to 80 */
    const uint64_t last = f.submit_to(&sink, 80, 4);                /* 5 blocks, full at 80 */
    REQUIRE(f.sch.step() != nullptr);
    CHECK_EQ(f.sch.plan().e.size(), (size_t)4);
    CHECK_EQ(f.kv.free_blocks(0), (int64_t)0);
    f.commit_plain();

    /* The last needs a sixth block for position 80 and the pool has none. */
    REQUIRE(f.sch.step() != nullptr);
    CHECK_EQ(f.sch.plan().e.size(), (size_t)3);
    CHECK_EQ((int)f.sch.find(last)->state, (int)ReqState::Preempted);
    CHECK(f.sch.find(last)->finish_reason.empty());
    CHECK(!sink.done());
    CHECK_EQ(f.sch.metrics().preemptions, 1);
    uint64_t q[4];
    CHECK_EQ(f.sch.queue_snapshot(q, 4), 1);
    CHECK_EQ(q[0], last);
    for (uint64_t id : ahead) CHECK_EQ((int)f.sch.find(id)->state, (int)ReqState::Running);
    f.commit_plain();                              /* the three finish (max_tokens 2) */

    for (int t = 0; t < 8 && !sink.done(); ++t) {
        if (!f.sch.step()) break;
        f.commit_plain();
    }
    CHECK(sink.done());
    CHECK_EQ((int)sink.finish_reason(), (int)server::Finish::Length);
    CHECK_EQ(sink.n_produced(), (int64_t)4);
}

/* A prompt the KV pool cannot hold even alone is refused when it is submitted, with the sink
 * failed and the reason naming the pool's size, and the queue behind it moves on. Admitted, it
 * would wait at the head of the queue forever (admission takes only what the pool holds), and
 * its client would get no reply at all. A prompt of exactly the pool's size runs. */
TEST(a_prompt_the_kv_pool_can_never_hold_is_refused_when_submitted) {
    server::Sink refused, fits;
    Fixture f;
    f.build(/*blocks=*/20, /*states=*/64);         /* 320 tokens, under the 4096 context */
    CHECK_OK(f.start());
    auto r = f.request(321, 8);
    r->sink = &refused;
    CHECK_EQ(f.sch.add(std::move(r)), (int)RAD_E_FULL);
    CHECK(refused.done());
    CHECK_EQ((int)refused.finish_reason(), (int)server::Finish::Error);
    CHECK_EQ(refused.status(), (int)RAD_E_FULL);
    CHECK(has(refused.why() ? refused.why() : "", "maximum context length is 320 tokens"));

    const uint64_t ok = f.submit_to(&fits, 320, 1);
    REQUIRE(ok != 0);
    for (int t = 0; t < 4 && !fits.done(); ++t) {      /* two chunks: 256, then 64 */
        REQUIRE(f.sch.step() != nullptr);
        CHECK_EQ(f.sch.plan().e[0].seq, ok);
        f.commit_plain();
    }
    CHECK(fits.done());
    CHECK_EQ(fits.n_produced(), (int64_t)1);
    CHECK_EQ((int)fits.finish_reason(), (int)server::Finish::Length);
}

/* A client that hung up is closed Cancelled at the next commit, and its blocks go back then. */
TEST(a_client_hang_up_closes_the_request_cancelled_at_the_next_commit) {
    server::Sink sink;
    Fixture f;
    f.build(/*blocks=*/20, /*states=*/64);
    CHECK_OK(f.start());
    const int64_t before = f.kv.free_blocks(0);
    const uint64_t a = f.submit_to(&sink, 40, 64);
    REQUIRE(f.sch.step() != nullptr);
    sink.request_cancel();
    f.commit_plain();
    CHECK_EQ((int)f.sch.find(a)->state, (int)ReqState::Cancelled);
    CHECK_EQ((int)sink.finish_reason(), (int)server::Finish::Cancelled);
    CHECK_EQ(f.kv.free_blocks(0), before);
}

/* A sink the client stopped draining fails the request rather than drop tokens from the middle of
 * the stream, and the request's blocks go back. */
TEST(a_sink_overflow_fails_the_request_and_returns_its_blocks) {
    server::Sink sink(16);                         /* the smallest ring: 16 tokens */
    Fixture f;
    f.build(/*blocks=*/20, /*states=*/64);
    CHECK_OK(f.start());
    const int64_t before = f.kv.free_blocks(0);
    const uint64_t a = f.submit_to(&sink, 40, 64);
    for (int t = 0; t < 30 && !sink.done(); ++t) {
        REQUIRE(f.sch.step() != nullptr);
        f.commit_plain();
    }
    CHECK(sink.overflowed());
    CHECK_EQ((int)f.sch.find(a)->state, (int)ReqState::Failed);
    CHECK_EQ(f.sch.find(a)->finish_reason, std::string("sink_overflow"));
    CHECK_EQ((int)sink.finish_reason(), (int)server::Finish::Error);
    CHECK_EQ(f.kv.free_blocks(0), before);
}

/* A token whose requested logprobs could not be computed fails the request, and neither it nor
 * anything after it reaches the client: a token without the logprobs it was asked for would be a
 * silently incomplete answer. Both the prefill's token and an accepted draft's. */
TEST(a_token_whose_logprobs_failed_fails_the_request_and_is_not_sent) {
    for (int verify = 0; verify < 2; ++verify) {
        server::Sink sink;
        Fixture f;
        f.build();
        f.cfg.n_spec = 4;
        CHECK_OK(f.start());
        auto r = f.request(40, 64);
        r->sink = &sink;
        r->sp.n_probs = 0;
        const uint64_t id = f.add(std::move(r));
        REQUIRE(f.sch.step() != nullptr);
        if (verify) {
            f.commit_plain(5);
            int32_t draft[4] = { 21, 22, 23, 24 };
            CHECK_OK(f.sch.set_draft(id, draft, 4));
            REQUIRE(f.sch.step() != nullptr);
        }
        /* Rows: the first emitted token's logprobs are good; the second's failed. */
        TokenLogprobs lp[6];
        for (auto& x : lp) { x.token = 1; x.logprob = -0.5f; }
        lp[1].token = -1;
        if (!verify) lp[0].token = -1;
        int32_t acc = 3, tok = 9, first = 0;
        uint8_t eos = 0;
        Scheduler::StepResult res;
        res.n_seq = 1;
        res.n_accepted = &acc;
        res.token = &tok;
        res.eos = &eos;
        res.lp = lp;
        res.first_row = &first;
        const int64_t had = sink.n_produced();
        CHECK_OK(f.sch.commit(res));
        CHECK_EQ(sink.n_produced(), had + (verify ? 1 : 0));   /* only the good one */
        CHECK_EQ((int)f.sch.find(id)->state, (int)ReqState::Failed);
        CHECK_EQ(sink.status(), (int)RAD_E_STATE);
    }
}

/* Priority before arrival: a later, higher-priority request is admitted first. */
TEST(a_later_higher_priority_request_is_admitted_first) {
    Fixture f;
    f.build();
    f.cfg.max_seqs = 1;
    CHECK_OK(f.start());
    const uint64_t lo = f.submit(40, 4, /*priority=*/0);
    const uint64_t hi = f.submit(40, 4, /*priority=*/3);
    uint64_t q[4];
    REQUIRE_EQ(f.sch.queue_snapshot(q, 4), 2);
    CHECK_EQ(q[0], hi);
    CHECK_EQ(q[1], lo);
    REQUIRE(f.sch.step() != nullptr);
    CHECK_EQ(f.sch.plan().e.size(), (size_t)1);
    CHECK_EQ(f.sch.plan().e[0].seq, hi);
    CHECK_EQ((int)f.sch.find(lo)->state, (int)ReqState::Waiting);
}

/* The head of the queue blocks admission behind it: a smaller request that would fit waits too,
 * so a large request cannot be starved by a stream of small ones. */
TEST(the_head_of_the_queue_blocks_admission_behind_it) {
    Fixture f;
    f.build(/*blocks=*/20, /*states=*/64);
    CHECK_OK(f.start());
    const uint64_t x = f.submit(160, 64);          /* 10 of 20 blocks */
    REQUIRE(f.sch.step() != nullptr);
    f.commit_plain();
    const uint64_t head = f.submit(200, 4);        /* 13 blocks: does not fit beside x */
    const uint64_t small = f.submit(16, 4);        /* 1 block: would */
    REQUIRE(f.sch.step() != nullptr);
    CHECK_EQ((int)f.sch.find(x)->state, (int)ReqState::Running);
    CHECK_EQ((int)f.sch.find(head)->state, (int)ReqState::Waiting);
    CHECK_EQ((int)f.sch.find(small)->state, (int)ReqState::Waiting);
    CHECK_EQ(f.sch.plan().e.size(), (size_t)1);
}

/* ================================================================== preemption continues */
/* Preemption by recompute is the one path that re-prefills output tokens. The re-admitted request
 * stages prompt ++ output at positions 0.., its conv cursor starts over, and its client's stream
 * goes on with no token repeated or skipped. */
TEST(a_preempted_request_continues_its_stream_exactly) {
    server::Sink sink;
    Fixture f;
    f.build(/*blocks=*/20, /*states=*/64);
    CHECK_OK(f.start());
    auto r = f.request(160, 64);
    r->sink = &sink;
    const uint64_t a = f.add(std::move(r));
    const uint64_t b = f.submit(160, 64, /*priority=*/5);
    REQUIRE(f.sch.step() != nullptr);
    f.commit_plain(100);
    CHECK_EQ(sink.n_produced(), (int64_t)1);
    REQUIRE(f.sch.step() != nullptr);              /* both need a block at 160: a is preempted */
    CHECK_EQ((int)f.sch.find(a)->state, (int)ReqState::Preempted);
    f.commit_plain(101);
    CHECK_EQ(sink.n_produced(), (int64_t)1);
    CHECK_OK(f.sch.cancel(b));
    CHECK_OK(f.sch.reap(b));

    const RadBatch* rb = f.sch.step();
    REQUIRE(rb != nullptr);
    REQUIRE_EQ(f.sch.plan().e.size(), (size_t)1);
    const StepEntry& e = f.sch.plan().e[0];
    CHECK_EQ(e.seq, a);
    CHECK_EQ(e.ctx_len, 0);
    CHECK_EQ(e.n_tokens, 161);
    CHECK_EQ(e.conv_cursor, 0);
    CHECK(e.produces_token);
    REQUIRE_EQ(rb->n_tok, (int64_t)161);
    bool staged = true;
    for (int i = 0; i < 160; ++i)
        staged = staged && rb->token_ids[i] == 1000 + i && rb->positions[i] == i;
    CHECK(staged);
    CHECK_EQ(rb->token_ids[160], 100);
    CHECK_EQ(rb->positions[160], 160);
    f.commit_plain(102);
    REQUIRE(f.sch.step() != nullptr);
    f.commit_plain(103);
    CHECK_EQ(sink.n_produced(), (int64_t)3);
    server::SinkToken got[4];
    REQUIRE_EQ(sink.read(got, 4), (size_t)3);
    CHECK_EQ(got[0].token, 100); CHECK_EQ(got[1].token, 102); CHECK_EQ(got[2].token, 103);
    const std::vector<int32_t> want = { 100, 102, 103 };
    CHECK(f.sch.find(a)->output == want);
}

/* With a runtime window the ring rewrites its slots in place, so a recompute cannot prefill the
 * output it replays: the prompt runs in chunks that end at the floor, then each output token a step,
 * attending as its decode step did, and the stream still goes on exactly. */
TEST(a_preempted_ring_sequence_replays_its_output_a_token_a_step) {
    server::Sink sink;
    Fixture f;
    f.build(/*blocks=*/20, /*states=*/64);
    f.kv.ring_w = 16;
    CHECK_OK(f.start());
    auto r = f.request(160, 64);
    r->sink = &sink;
    const uint64_t a = f.add(std::move(r));
    const uint64_t b = f.submit(160, 64, /*priority=*/5);
    REQUIRE(f.sch.step() != nullptr);
    CHECK(f.kv.has_runtime_window(a));
    CHECK_EQ(f.kv.ring_floor[a], 160);
    f.commit_plain(100);
    REQUIRE(f.sch.step() != nullptr);              /* both need a block at 160: a is preempted */
    CHECK_EQ((int)f.sch.find(a)->state, (int)ReqState::Preempted);
    f.commit_plain(101);
    CHECK_OK(f.sch.cancel(b));
    CHECK_OK(f.sch.reap(b));

    /* Re-armed at the prompt's end; the prompt runs in chunks that end at it and sample
     * nothing. */
    int64_t at = 0;
    for (int k = 0; k < 8 && at < 160; ++k) {
        REQUIRE(f.sch.step() != nullptr);
        REQUIRE_EQ(f.sch.plan().e.size(), (size_t)1);
        CHECK_EQ(f.sch.plan().e[0].ctx_len, at);
        at += f.sch.plan().e[0].n_tokens;
        CHECK(at <= 160);
        CHECK(!f.sch.plan().e[0].produces_token);
        f.commit_plain(0);
    }
    CHECK_EQ(at, 160);
    CHECK_EQ(f.kv.ring_floor[a], 160);
    /* The replayed output token on its own, which samples the next. */
    const RadBatch* rb = f.sch.step();
    REQUIRE(rb != nullptr);
    CHECK_EQ(f.sch.plan().e[0].ctx_len, 160);
    CHECK_EQ(f.sch.plan().e[0].n_tokens, 1);
    CHECK(f.sch.plan().e[0].produces_token);
    CHECK_EQ(rb->token_ids[0], 100);
    CHECK_EQ(rb->positions[0], 160);
    f.commit_plain(102);
    const std::vector<int32_t> want = { 100, 102 };
    CHECK(f.sch.find(a)->output == want);
    CHECK_EQ(sink.n_produced(), (int64_t)2);
}

/* ================================================================== media rows across chunks */
/* A prompt whose tokens 50..149 are one picture's 100 encoder rows, prefilled in 64-token chunks:
 * each chunk stages exactly the rows of the picture it covers, at the batch rows of those tokens,
 * and a history pass (which reads one token on) the rows one further. A wrong offset gives the
 * model another part of the picture while the output stays fluent. Row r of the item holds the
 * value r * 4 + column, so a misplaced row reads as a wrong number. */
TEST(media_rows_are_staged_by_chunk_at_the_tokens_that_take_them) {
    Fixture f;
    f.build(/*blocks=*/4096, /*states=*/64, /*max_tok=*/64);
    f.prog.encoder.modalities = RAD_MM_IMAGE;
    f.prog.encoder.n_embd = 4;
    f.prog.encoder.patch_dim = 4;
    f.prog.encoder.merge = 1;
    f.prog.encoder.max_patches = 128;
    f.cfg.n_spec = 4;
    f.prog.drafter.kind  = RAD_DRAFT_SERIAL;
    f.prog.drafter.depth = 4;
    CHECK_OK(f.start());

    auto item = std::make_shared<mm::Item>();
    item->n_seg = 1;
    item->seg_rows = 100;
    item->encoded = true;
    item->embd = mm::Rows::alloc(100 * 4);
    for (int r = 0; r < 100; ++r)
        for (int c = 0; c < 4; ++c) item->embd[(size_t)(r * 4 + c)] = (uint16_t)(r * 4 + c);
    auto req = f.request(200, 4);
    req->media = std::make_shared<mm::PromptMedia>();
    req->media->items.push_back(mm::Placed{ item, 50 });
    mm::RopeLayout::Run run;
    run.tok = 50; run.n = 100; run.w = 10; run.base = 50; run.shift = -40; run.item = 0;
    req->media->rope.runs.push_back(run);
    f.add(std::move(req));

    /* Batch row q of a pass: the item row it must carry, or -1 for a text row. */
    auto check_pass = [&](const RadBatch* b, int64_t first_tok, int64_t shift, int64_t n) {
        int64_t want = 0;
        for (int64_t q = 0; q < n; ++q) {
            const int64_t ti = first_tok + q + shift;
            if (ti < 50 || ti >= 150) continue;
            REQUIRE(want < b->n_mm_rows);
            CHECK_EQ(b->mm_rows[want], (int32_t)q);
            const uint16_t* e = static_cast<const uint16_t*>(b->mm_embd) + want * 4;
            for (int c = 0; c < 4; ++c) CHECK_EQ((int)e[c], (int)((ti - 50) * 4 + c));
            ++want;
        }
        CHECK_EQ(b->n_mm_rows, want);
    };
    for (int chunk = 0; chunk < 4; ++chunk) {
        const RadBatch* b = f.sch.step();
        REQUIRE(b != nullptr);
        REQUIRE_EQ(b->n_tok, (int64_t)(chunk < 3 ? 64 : 8));
        check_pass(b, 64 * chunk, 0, b->n_tok);
        if (chunk == 0) {
            /* M-RoPE: a picture token at its grid cell, a text token before it at its index. */
            CHECK_EQ(b->rope_mixed, 1);
            const int64_t n = b->n_tok;
            CHECK_EQ(b->rope_pos[61], 50); CHECK_EQ(b->rope_pos[n + 61], 51);
            CHECK_EQ(b->rope_pos[2 * n + 61], 51);
            CHECK_EQ(b->rope_pos[49], 49); CHECK_EQ(b->rope_pos[2 * n + 49], 49);
            int rounds = 4;
            Scheduler::SerialRow rows[4];
            (void)f.sch.serial_begin(&rounds, rows, 4);
            const RadBatch* hb = f.sch.serial_batch(0, 1);
            REQUIRE(hb != nullptr);
            REQUIRE_EQ(hb->n_tok, (int64_t)64);
            check_pass(hb, 0, /*shift=*/1, 64);
            f.sch.serial_end(0);
        }
        f.commit_plain();
    }
}

/* ================================================================== scored rows (KL mode) */
/* In KL mode a scored prompt names a logits row at every position it prefills, after the
 * sampler's rows and in entry order, which is the order Engine::score_rows maps back. A row
 * miscounted here scores the wrong position against the reference and biases every comparison
 * the instrument makes. */
TEST(scored_prompt_rows_follow_the_sampler_rows_in_entry_order) {
    Fixture f;
    f.build();
    f.cfg.kld_record = "/nonexistent";             /* only kld() is read here */
    CHECK_OK(f.start());
    auto x = f.request(600, 4);
    x->score = true;
    const uint64_t xid = f.add(std::move(x));
    const uint64_t y = f.submit(40, 8);
    const RadBatch* b = f.sch.step();
    REQUIRE(b != nullptr);
    /* X's first chunk (0..255, no token) then Y's whole prompt (256..295, one sampled row). */
    REQUIRE_EQ(f.sch.plan().e.size(), (size_t)2);
    CHECK_EQ(f.sch.plan().e[0].seq, xid);
    REQUIRE_EQ(b->n_out, (int64_t)(1 + 256));
    CHECK_EQ(b->out_ids[0], 295);
    bool ok = true;
    for (int j = 0; j < 256; ++j) ok = ok && b->out_ids[1 + j] == j;
    CHECK(ok);
    f.commit_plain();

    /* Y decodes first (decode rows lead), then X's second chunk. */
    b = f.sch.step();
    REQUIRE(b != nullptr);
    REQUIRE_EQ(f.sch.plan().e.size(), (size_t)2);
    CHECK_EQ(f.sch.plan().e[0].seq, y);
    REQUIRE_EQ(b->n_out, (int64_t)(1 + 256));
    CHECK_EQ(b->out_ids[0], 0);
    ok = true;
    for (int j = 0; j < 256; ++j) ok = ok && b->out_ids[1 + j] == 1 + j;
    CHECK(ok);
}

/* ================================================================== the linear-state chunk walk */
/* state_chunk_bounds and state_chunk_seq against a per-token definition: tokens belong to the same
 * chunk exactly when they are in the same sequence and the same absolute multiple of C. A chunk
 * crossing a sequence or a multiple carries a partial tile's state into the next chunk, which
 * corrupts the recurrent state silently. A cap one short is refused without a write past it. */
TEST(the_state_chunk_walk_matches_a_per_token_definition) {
    const DeriveRow* bounds = derive_row(derive_index("state_chunk_bounds"));
    const DeriveRow* seqs = derive_row(derive_index("state_chunk_seq"));
    REQUIRE(bounds && seqs);
    const uint32_t seed = 0xC4A11u;
    uint32_t rng = seed;
    auto next = [&](uint32_t n) { rng = rng * 1664525u + 1013904223u; return (rng >> 8) % n; };
    int bad = 0;
    for (int c = 0; c < 2000 && !bad; ++c) {
        const int64_t C = (int64_t)1 << (2 * next(4));          /* 1, 4, 16, 64 */
        const int n_seq = 1 + (int)next(6);
        std::vector<int32_t> cu(1, 0), pos;
        for (int s = 0; s < n_seq; ++s) {
            const int32_t p0 = (int32_t)next(300), len = (int32_t)next(5) == 0 ? 0 : (int32_t)next(80);
            for (int32_t j = 0; j < len; ++j) pos.push_back(p0 + j);
            cu.push_back(cu.back() + len);
        }
        /* The definition: a new chunk wherever (sequence, position / C) changes. */
        std::vector<int32_t> want_b(1, 0), want_s;
        for (int s = 0; s < n_seq; ++s)
            for (int32_t t = cu[(size_t)s]; t < cu[(size_t)s + 1]; ++t) {
                const bool last = t + 1 == cu[(size_t)s + 1] ||
                                  pos[(size_t)t + 1] / C != pos[(size_t)t] / C;
                if (last) { want_b.push_back(t + 1); want_s.push_back(s); }
            }
        DeriveInput in;
        in.cu_seqlens = cu.data();
        in.positions = pos.data();
        in.n_tok = (int64_t)pos.size();
        in.n_seq = n_seq;
        in.state_chunk = C;
        for (int which = 0; which < 2 && !bad; ++which) {
            const DeriveRow* row = which ? seqs : bounds;
            const std::vector<int32_t>& want = which ? want_s : want_b;
            const int64_t need = (int64_t)want.size();
            std::vector<int32_t> out((size_t)need + 8, 0x7ead);
            int64_t n = -1;
            const int st = row->fn(in, out.data(), need, &n);
            bool ok = st == RAD_OK && n == need &&
                      std::equal(want.begin(), want.end(), out.begin());
            if (need > 0) {
                std::vector<int32_t> canary((size_t)need + 8, 0x7ead);
                int64_t m = -1;
                ok = ok && row->fn(in, canary.data(), need - 1, &m) == RAD_E_FULL;
                for (size_t k = (size_t)need - 1; k < canary.size(); ++k)
                    ok = ok && canary[k] == 0x7ead;
            }
            if (!ok) {
                bad = 1;
                std::fprintf(stderr, "    seed 0x%x case %d: %s, C %lld, %d sequences, %zu tokens\n",
                             seed, c, row->name, (long long)C, n_seq, pos.size());
            }
        }
    }
    CHECK_EQ(bad, 0);
}

/* ================================================================== the pass's host bounds */
/* Every row of every build, issued ahead or not, has a block-table column for every position it
 * can write: the card writes slot -1 past the pitch, which silently drops a verified token's K/V.
 * And the two host-side bounds a recorded pass is keyed by, max_ctx_len and the pitch, cross
 * their buckets on the same builds; apart, each crossing re-records every pass twice. */
TEST(every_row_has_a_table_column_and_the_pass_bounds_cross_buckets_together) {
    Fixture f;
    f.build(/*blocks=*/4096, /*states=*/64, /*max_tok=*/512, /*max_ctx=*/16384);
    f.cfg.n_spec = 4;
    CHECK_OK(f.start());
    auto r = f.request(1000, 0);
    r->speculation_fixed = true;
    const uint64_t id = f.add(std::move(r));
    uint32_t rng = 4242;
    int32_t last_ctx = -1;
    int64_t last_pitch = -1;
    int ahead_builds = 0, crossings = 0, bad_cover = 0, apart = 0;
    auto check = [&](const RadBatch* b) {
        const RadKVGroupBatch& g = b->kv[0];
        for (int64_t i = 0; i < b->n_seq; ++i) {
            if (g.block_table_pitch * g.block_size < (int64_t)b->ctx_lens[i] + b->q_lens[i]) ++bad_cover;
            if (b->ctx_lens[i] > b->max_ctx_len) ++bad_cover;
        }
        if (b->n_seq == 1 && b->q_lens[0] == 5) {        /* steady decode: one shape */
            if (last_ctx >= 0 && (b->max_ctx_len != last_ctx) != (g.block_table_pitch != last_pitch))
                ++apart;
            if (last_ctx >= 0 && b->max_ctx_len != last_ctx) ++crossings;
            last_ctx = b->max_ctx_len;
            last_pitch = g.block_table_pitch;
        }
    };
    int32_t draft[4] = { 31, 32, 33, 34 };
    bool open = false;                               /* a step issued ahead is current */
    for (int t = 0; t < 3000; ++t) {
        const RadBatch* b = nullptr;
        if (!open) {
            (void)f.sch.set_draft(id, draft, 4);
            b = f.sch.step();
            REQUIRE(b != nullptr);
            check(b);
        }
        open = false;
        const bool ahead = t % 3 == 0 && f.sch.plan().e[0].produces_token;
        const RadBatch* nb = nullptr;
        if (ahead) {
            f.sch.expect_draft(id, 4);
            nb = f.sch.step_next();
            if (nb) { check(nb); ++ahead_builds; }
        }
        CHECK_OK(f.commit(5, 0, [&](const StepEntry& e) { return random_accept(rng, e); }));
        if (nb) {
            CHECK_OK(f.sch.set_draft(id, draft, 4));
            f.sch.promote_next();
            open = true;
        }
    }
    CHECK_EQ(bad_cover, 0);
    CHECK_EQ(apart, 0);
    CHECK(crossings >= 4);
    CHECK(ahead_builds > 500);
}

/* ================================================================== a wider state index */
/* A state group whose kernel reads more than one column per sequence (the anchor scheme's
 * committed and scratch slots) gets the manager's whole row at the group's pitch on every build,
 * through rows reused after a request ends and sequences moving between rows. A stale or
 * misaligned column reads another sequence's recurrent state. */
TEST(a_wider_state_index_row_is_the_managers_row_on_every_build) {
    Fixture f;
    f.build(/*blocks=*/4096, /*states=*/64);
    f.kv.sidx_width = 2;
    f.cfg.n_spec = 4;
    CHECK_OK(f.start());
    std::vector<uint64_t> ids;
    ids.push_back(f.submit(40, 9));
    ids.push_back(f.submit(70, 200));
    ids.push_back(f.submit(17, 90));
    uint32_t rng = 2468;
    int checked = 0;
    for (int step = 0; step < 80; ++step) {
        if (step == 6) ids.push_back(f.submit(33, 120));
        if (step == 20) ids.push_back(f.submit(90, 60));
        for (uint64_t id : ids) {
            int32_t draft[4] = { 31, 32, 33, 34 };
            (void)f.sch.set_draft(id, draft, 4);
        }
        const RadBatch* b = f.sch.step();
        if (!b) break;
        const StepPlan& p = f.sch.plan();
        for (int gi = 0; gi < b->n_kv_groups; ++gi) {
            const RadKVGroupBatch& g = b->kv[gi];
            if (f.kv.geom.g[(size_t)gi].paged) continue;
            REQUIRE_EQ(g.state_index_pitch, (int64_t)2);
            for (int64_t i = 0; i < b->n_seq; ++i) {
                int32_t want[2] = { -2, -2 };
                CHECK_EQ(f.kv.state_index_row(p.e[(size_t)i].seq, gi, want, 2), 2);
                CHECK_EQ(g.state_index[i * 2], want[0]);
                CHECK_EQ(g.state_index[i * 2 + 1], want[1]);
                CHECK(want[0] >= 0);
                ++checked;
            }
        }
        CHECK_OK(f.commit(5, 0, [&](const StepEntry& e) { return random_accept(rng, e); }));
    }
    CHECK(checked > 100);
}

RAD_TEST_MAIN()

/* ================================================================== the plan without a span */
namespace {

/* A 64-bit FNV-1a fingerprint of a step: every plan entry the batch builder reads and every array
 * of the RadBatch it built, each over the extent the step fills. */
struct StepFp {
    uint64_t h = 1469598103934665603ull;
    void raw(const void* p, size_t n) {
        const auto* c = (const unsigned char*)p;
        for (size_t i = 0; i < n; ++i) { h ^= c[i]; h *= 1099511628211ull; }
    }
    void i(int64_t v) { raw(&v, sizeof v); }
    void arr(const int32_t* p, int64_t n) {
        i(p ? n : -1);
        if (p) for (int64_t k = 0; k < n; ++k) i(p[k]);
    }
    void step(const StepPlan& p, const RadBatch& b) {
        i((int64_t)p.e.size());
        for (const StepEntry& e : p.e) {
            i((int64_t)e.seq); i(e.n_tokens); i(e.ctx_len); i(e.n_spec); i(e.is_prefill);
            i(e.ckpt_tok); i(e.ckpt_slot); i(e.ckpt_restore);
        }
        i(b.phase); i(b.n_tok); i(b.n_seq); i(b.n_out); i(b.n_ahead); i(b.max_q_len);
        i(b.max_ctx_len); i(b.n_seq_decode); i(b.n_tok_decode); i(b.n_checkpoints);
        arr(b.token_ids, b.n_tok + b.n_ahead);
        arr(b.positions, b.n_tok);
        arr(b.cu_seqlens, b.n_seq + 1);
        arr(b.q_lens, b.n_seq);
        arr(b.ctx_lens, b.n_seq);
        arr(b.out_ids, b.n_out);
        arr(b.checkpoint_tok, b.n_checkpoints);
        arr(b.checkpoint_slot, b.n_checkpoints);
        i(b.n_kv_groups);
        for (int g = 0; g < b.n_kv_groups; ++g) {
            const RadKVGroupBatch& k = b.kv[g];
            arr(k.slot_mapping, k.slot_mapping ? b.n_tok : 0);
            arr(k.seqused, k.seqused ? b.n_seq : 0);
            i(k.block_table_pitch);
            arr(k.block_table, k.block_table ? b.n_seq * k.block_table_pitch : 0);
            i(k.state_index_pitch);
            arr(k.state_index, k.state_index ? b.n_seq * std::max<int64_t>(k.state_index_pitch, 1)
                                             : 0);
        }
    }
};

/* Long and short prompts arriving while others prefill and decode, every step fingerprinted. */
uint64_t scripted_steps(int64_t max_tok, int64_t interval, int64_t busy, int* n_steps) {
    Fixture f;
    f.build(/*blocks=*/4096, /*states=*/64, max_tok, /*max_ctx=*/8192);
    f.cfg.checkpoint_interval = interval;
    f.cfg.busy_prefill_chunk = busy;
    CHECK_OK(f.start());
    struct Arrival { int at, n_prompt, max_tokens; };
    const Arrival arrivals[] = { { 0, 3000, 6 }, { 0, 200, 9 }, { 3, 1500, 4 }, { 5, 40, 20 },
                                 { 9, 2600, 3 }, { 12, 700, 5 }, { 30, 5000, 2 } };
    StepFp fp;
    *n_steps = 0;
    for (int k = 0; k < 600; ++k) {
        for (const Arrival& a : arrivals)
            if (a.at == k) CHECK(f.submit(a.n_prompt, a.max_tokens) != 0);
        const RadBatch* b = f.sch.step();
        if (!b) {
            if (k > 30) break;
            continue;
        }
        fp.step(f.sch.plan(), *b);
        ++*n_steps;
        f.commit_plain();
    }
    return fp.h;
}

}  /* namespace */

/* Without a span the scheduler plans and stages the pinned steps: the fingerprints of a scripted
 * workload's every step (plan entries and RadBatch arrays) at budgets of one, two and four
 * intervals, with --busy-prefill-chunk auto, off and fixed, taken from the scheduler as it was
 * before --prefill-span with batch.cpp's two read-ahead chunks (k_ahead_chunks). */
TEST(without_a_span_the_scheduler_plans_and_stages_the_pinned_steps) {
    struct Case { int64_t max_tok, interval, busy; uint64_t want; };
    const Case cases[] = {
        { 256, 256, -1, 0x5a54a247b5ba614eull }, { 512, 256, -1, 0x82a560f95b47a8a1ull }, { 1024, 256, -1, 0x5336de4e63911e26ull },
        { 1024, 256, 0, 0x5336de4e63911e26ull }, { 1024, 256, 128, 0xd14e26bf5be5aa5dull }, { 2048, 512, -1, 0x740799e030270f82ull },
    };
    for (const Case& c : cases) {
        int n = 0;
        const uint64_t h = scripted_steps(c.max_tok, c.interval, c.busy, &n);
        fprintf(stderr, "    pin: max_tok %lld interval %lld busy %lld: %d steps, 0x%016llxull\n",
                (long long)c.max_tok, (long long)c.interval, (long long)c.busy, n,
                (unsigned long long)h);
        CHECK(n > 20);
        CHECK_EQ(h, c.want);
    }
}

/* ================================================================== a kept refusal, end to end */
namespace {
/* A workload whose pool is far too small: requests queue behind refused heads, decoders verify
 * drafts and roll rejected ones back, sequences are preempted and re-admitted, one is cancelled
 * while it waits, and (with `hit`) every prompt hits a seeded cache entry the pool can evict,
 * resuming from a snapshot on a hybrid trunk. Every step fingerprinted (StepFp). */
struct RefusalTrace {
    uint64_t fp = 0;
    int64_t  lookups = 0;
    int      steps = 0;
    std::vector<int> states;
    std::vector<size_t> outputs;
};
RefusalTrace refusal_trace(bool epoch_on, bool linear, bool hit) {
    RefusalTrace t;
    Fixture f;
    f.build(/*blocks=*/40, /*states=*/64, /*max_tok=*/256, /*max_ctx=*/4096, false, linear);
    f.cfg.n_spec = 4;
    f.cfg.max_seqs = 8;
    f.kv.epoch_on = epoch_on;
    CHECK_OK(f.start());
    if (hit) {
        f.pc.seed(64);
        f.pc.evict_frees = true;
        f.pc.evict_grant = 1 << 20;
        if (linear) { f.pc.lin = 64; f.pc.src = 0; }
    }
    struct Arrival { int at, n_prompt, max_tokens, priority; };
    const Arrival arrivals[] = { { 0, 200, 40, 0 }, { 0, 150, 60, 0 }, { 2, 300, 20, 0 },
                                 { 3, 120, 80, 1 }, { 5, 260, 30, 0 }, { 8, 90, 50, 0 },
                                 { 13, 310, 25, 2 }, { 21, 180, 45, 0 }, { 34, 220, 15, 0 } };
    std::vector<uint64_t> ids;
    uint32_t rng = 777;
    StepFp fp;
    for (int k = 0; k < 600; ++k) {
        for (const Arrival& a : arrivals)
            if (a.at == k) ids.push_back(f.submit(a.n_prompt, a.max_tokens, a.priority));
        if (k == 40 && ids.size() > 7 && f.sch.find(ids[7]) &&
            f.sch.find(ids[7])->state != ReqState::Running)
            (void)f.sch.cancel(ids[7]);
        for (uint64_t id : ids) {
            const int32_t d[4] = { 31, 32, 33, 34 };
            (void)f.sch.set_draft(id, d, 4);
        }
        const RadBatch* b = f.sch.step();
        if (!b) {
            if (k > 60) break;
            continue;
        }
        fp.step(f.sch.plan(), *b);
        ++t.steps;
        CHECK_OK(f.commit(5, 0, [&](const StepEntry& e) { return random_accept(rng, e); }));
    }
    t.fp = fp.h;
    t.lookups = f.pc.lookups;
    for (uint64_t id : ids) {
        const Request* r = f.sch.find(id);
        t.states.push_back(r ? (int)r->state : -1);
        t.outputs.push_back(r ? r->output.size() : 0);
    }
    return t;
}
}  /* namespace */

/* The kept refusal decides admission exactly as asking every step does (Scheduler::KVRefusal):
 * every step of a workload that keeps refused heads waiting, on a full-attention and a hybrid
 * trunk, cold and with hits, plans and stages the same batch with the record as without it, and
 * every request ends the same. The record did its work: fewer lookups. */
TEST(a_kept_refusal_admits_exactly_as_asking_every_step_does) {
    for (const bool linear : { false, true })
        for (const bool hit : { false, true }) {
            const RefusalTrace kept = refusal_trace(true, linear, hit);
            const RefusalTrace asked = refusal_trace(false, linear, hit);
            const bool same = kept.fp == asked.fp && kept.steps == asked.steps &&
                              kept.states == asked.states && kept.outputs == asked.outputs;
            if (!same || !(kept.lookups < asked.lookups))
                fprintf(stderr, "    linear %d hit %d: %d steps %016llx, %lld lookups kept; "
                        "%d steps %016llx, %lld lookups asked\n", (int)linear, (int)hit, kept.steps,
                        (unsigned long long)kept.fp, (long long)kept.lookups, asked.steps,
                        (unsigned long long)asked.fp, (long long)asked.lookups);
            CHECK(same);
            CHECK(kept.steps > 40);
            CHECK(kept.lookups < asked.lookups);
            int finished = 0;
            for (int s : kept.states) finished += s == (int)ReqState::Finished;
            CHECK(finished >= 6);
        }
}
