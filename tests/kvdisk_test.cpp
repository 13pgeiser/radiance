/* kvdisk_test.cpp -- the durable KV tier's store (core/mem/kvdisk.h): slots over O_DIRECT files,
 * the writer thread's batch order, the reader pool's verify, capacity eviction, a failed write
 * giving its slot back, and a full queue skipping instead of blocking. Host memory only, in the
 * test's temporary directory (buffered where the filesystem refuses O_DIRECT).
 */
#include "rad_test.h"

#include "mem/kvdisk.h"

#include <atomic>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <random>
#include <string>
#include <thread>
#include <vector>

using namespace rad;

namespace {

constexpr int64_t kPayload = 3000;           /* pitch 4096 */
constexpr int64_t kCkPayload = 9000;         /* pitch 12288 */

struct Aligned {
    void* p = nullptr;
    explicit Aligned(size_t bytes) { if (posix_memalign(&p, 4096, bytes) != 0) p = nullptr; std::memset(p, 0, bytes); }
    ~Aligned() { std::free(p); }
    char* at(int64_t off) const { return (char*)p + off; }
};

KJKey K(uint64_t k) { return { k, k ^ 0x5555 }; }

DiskTier::Config cfg(const std::string& dir, int64_t blocks, int64_t ckpts) {
    DiskTier::Config c;
    c.dir = dir;
    c.fp.add("test", "1");
    c.block_payload = kPayload;
    c.block_pitch = slot_pitch(kPayload);
    c.block_slots = blocks;
    c.ckpt_payload = kCkPayload;
    c.ckpt_pitch = slot_pitch(kCkPayload);
    c.ckpt_slots = ckpts;
    c.block_tokens = 4;
    c.readers = 8;
    c.allow_buffered = true;
    c.sync = false;            /* tmpfs or a CI disk: the order is what is tested, not the flush */
    return c;
}

void fill(char* p, uint64_t seed) {
    std::mt19937_64 g(seed);
    for (int64_t i = 0; i < kPayload; i += 8) {
        const uint64_t v = g();
        std::memcpy(p + i, &v, (size_t)std::min<int64_t>(8, kPayload - i));
    }
}

std::string fresh(const char* leaf) {
    const std::string d = radtest::tmp_path(leaf);
    std::filesystem::remove_all(d);
    return d;
}

void drain_all(DiskTier& t, std::vector<DiskTier::Landed>* l, std::vector<DiskTier::Evicted>* e,
               std::vector<DiskTier::Fetched>* f) {
    t.quiesce();
    t.drain(l, e, f);
}

}  /* namespace */

/* Many entries written, the store closed and reopened, every entry read back bit-identical, and
 * the boot live set carrying parents, depths and tokens. */
TEST(disk_write_reopen_read_identical) {
    const std::string d = fresh("rt");
    const int64_t n = radtest::scaled<int64_t>(3000, 10000);
    const int64_t P = slot_pitch(kPayload);
    Aligned src((size_t)(n * P)), dst((size_t)(n * P));
    {
        DiskTier t;
        CHECK_OK(t.open(cfg(d, n + 16, 4)));
        CHECK(t.enabled());
        for (int64_t i = 0; i < n; ++i) {
            fill(src.at(i * P), (uint64_t)i * 7 + 1);
            const int32_t toks[4] = { (int32_t)i, 1, 2, 3 };
            CHECK(t.put_block(K((uint64_t)i + 1), K((uint64_t)i), i, toks, 4, src.at(i * P), (int32_t)i) ==
                  DiskTier::Put::Queued);
        }
        std::vector<DiskTier::Landed> landed;
        drain_all(t, &landed, nullptr, nullptr);
        CHECK_EQ((int64_t)landed.size(), n);
        int64_t good = 0;
        for (const auto& l : landed) good += l.ok;
        CHECK_EQ(good, n);
        CHECK_EQ(t.used_slots(KJ_BLOCKS), n);
        /* Already on disk: not queued again. */
        CHECK(t.put_block(K(1), K(0), 0, nullptr, 0, src.at(0), 0) == DiskTier::Put::OnDisk);
        t.close();
    }
    DiskTier t;
    CHECK_OK(t.open(cfg(d, n + 16, 4)));
    CHECK_EQ((int64_t)t.boot_blocks().size(), n);
    for (const auto& b : t.boot_blocks()) {
        CHECK(b.key == K(b.parent.hi + 1));
        CHECK_EQ(b.depth, (int64_t)b.parent.hi);
        CHECK_EQ(b.tokens[0], (int32_t)b.depth);
        CHECK_EQ(b.n_tok, 4);
    }
    std::vector<DiskTier::Read> reads((size_t)n);
    for (int64_t i = 0; i < n; ++i) {
        DiskTier::Read& r = reads[(size_t)i];
        r.store = KJ_BLOCKS;
        r.key = K((uint64_t)i + 1);
        r.pos = i;
        r.n_tok = 4;
        r.tokens[0] = (int32_t)i; r.tokens[1] = 1; r.tokens[2] = 2; r.tokens[3] = 3;
        r.dst = dst.at(i * P);
        r.dst_slot = (int32_t)i;
    }
    const uint64_t id = t.fetch(reads);
    std::vector<DiskTier::Fetched> f;
    drain_all(t, nullptr, nullptr, &f);
    CHECK_EQ(f.size(), (size_t)1);
    if (f.empty()) return;
    CHECK_EQ(f[0].id, id);
    int64_t ok = 0;
    for (const auto& r : f[0].reads) ok += r.ok;
    CHECK_EQ(ok, n);
    CHECK(std::memcmp(src.p, dst.p, (size_t)(n * P)) == 0);
    CHECK_EQ(t.stats().verify_failures.load(), 0);
}

/* A full store gives up its least valuable entry: the oldest chain, its deepest block first; a
 * TOUCH makes a chain the newest again. Evictions are reported for the engine. */
TEST(disk_capacity_eviction_order) {
    const std::string d = fresh("evict");
    const int64_t P = slot_pitch(kPayload);
    Aligned src((size_t)(32 * P));
    DiskTier t;
    CHECK_OK(t.open(cfg(d, 6, 2)));
    /* One publish stamp per chain, as the engine gives it; each entry its own writer batch, as
     * a chain arriving over several tier ticks would be. */
    auto put_chain = [&](uint64_t base, int len) {
        const uint64_t stamp = wall_ns_now();
        for (int i = 0; i < len; ++i) {
            fill(src.at((int64_t)i * P), base + (uint64_t)i);
            CHECK(t.put_block(K(base + (uint64_t)i), i ? K(base + (uint64_t)i - 1) : KJKey{}, i, nullptr, 0,
                              src.at((int64_t)i * P), i, stamp) == DiskTier::Put::Queued);
            t.quiesce();
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(2));   /* a later wall clock */
    };
    put_chain(100, 3);       /* A: 100 101 102 */
    put_chain(200, 3);       /* B: 200 201 202; store full */
    t.touch(K(102));         /* A is now the most recent */
    t.quiesce();
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
    put_chain(300, 2);       /* C needs two slots: B's deepest two go */
    std::vector<DiskTier::Evicted> ev;
    t.drain(nullptr, &ev, nullptr);
    CHECK_EQ(ev.size(), (size_t)2);
    if (ev.size() == 2) {
        CHECK(ev[0].key == K(202));
        CHECK(ev[1].key == K(201));
    }
    CHECK(t.has(KJ_BLOCKS, K(100)) && t.has(KJ_BLOCKS, K(102)) && t.has(KJ_BLOCKS, K(200)));
    CHECK(!t.has(KJ_BLOCKS, K(201)));
    CHECK(t.has(KJ_BLOCKS, K(301)));
    CHECK_EQ(t.stats().evictions.load(), 2);
    /* The order survives a restart (journal: ADD wall clocks + the TOUCH). */
    t.close();
    DiskTier u;
    CHECK_OK(u.open(cfg(d, 6, 2)));
    Aligned more((size_t)P);
    fill(more.at(0), 999);
    CHECK(u.put_block(K(999), KJKey{}, 0, nullptr, 0, more.at(0), 0) == DiskTier::Put::Queued);
    u.quiesce();
    std::vector<DiskTier::Evicted> ev2;
    u.drain(nullptr, &ev2, nullptr);
    CHECK_EQ(ev2.size(), (size_t)1);
    if (!ev2.empty()) CHECK(ev2[0].key == K(200));
}

/* Writes and reads at once; a read of a key being evicted or never written is a miss, not a
 * wrong payload. */
TEST(disk_concurrent_write_and_read) {
    const std::string d = fresh("conc");
    const int64_t P = slot_pitch(kPayload);
    const int64_t n = 512;
    Aligned src((size_t)(n * P)), dst((size_t)(n * P));
    DiskTier t;
    CHECK_OK(t.open(cfg(d, 256, 2)));     /* half the keys get evicted along the way */
    for (int64_t i = 0; i < 128; ++i) {
        fill(src.at(i * P), (uint64_t)i);
        (void)t.put_block(K((uint64_t)i + 1), KJKey{}, 0, nullptr, 0, src.at(i * P), (int32_t)i);
    }
    t.quiesce();
    std::atomic<bool> done{false};
    std::thread w([&] {
        for (int64_t i = 128; i < n; ++i) {
            fill(src.at(i * P), (uint64_t)i);
            (void)t.put_block(K((uint64_t)i + 1), KJKey{}, 0, nullptr, 0, src.at(i * P), (int32_t)i);
        }
        done = true;
    });
    int64_t ok = 0, miss = 0, wrong = 0;
    for (int round = 0; round < 20; ++round) {
        std::vector<DiskTier::Read> reads;
        for (int64_t i = 0; i < n; i += 3) {
            DiskTier::Read r;
            r.key = K((uint64_t)i + 1);
            r.dst = dst.at(i * P);
            reads.push_back(r);
        }
        (void)t.fetch(reads);
        std::vector<DiskTier::Fetched> f;
        while (f.empty()) { t.drain(nullptr, nullptr, &f); std::this_thread::yield(); }
        for (const auto& r : f[0].reads) {
            if (!r.ok) { ++miss; continue; }
            const int64_t i = (int64_t)(r.key.hi - 1);
            if (std::memcmp(dst.at(i * P), src.at(i * P), (size_t)kPayload) == 0) ++ok; else ++wrong;
        }
    }
    w.join();
    t.quiesce();
    CHECK_EQ(wrong, 0);
    CHECK(ok > 0);
    CHECK_EQ(t.used_slots(KJ_BLOCKS), 256);
    (void)miss;
}

/* A failed write gives its slot back and reports the source slot as not written; the next write
 * takes the slot. */
TEST(disk_failed_write_gives_slot_back) {
    const std::string d = fresh("fail");
    const int64_t P = slot_pitch(kPayload);
    Aligned src((size_t)(4 * P));
    DiskTier::Config c = cfg(d, 4, 2);
    std::atomic<bool> fail{true};
    c.fail_write = [&](int store, int32_t slot) { return fail.load() && store == KJ_BLOCKS && slot == 0; };
    DiskTier t;
    CHECK_OK(t.open(c));
    fill(src.at(0), 1);
    fill(src.at(P), 2);
    CHECK(t.put_block(K(1), KJKey{}, 0, nullptr, 0, src.at(0), 10) == DiskTier::Put::Queued);
    CHECK(t.put_block(K(2), KJKey{}, 0, nullptr, 0, src.at(P), 11) == DiskTier::Put::Queued);
    std::vector<DiskTier::Landed> l;
    drain_all(t, &l, nullptr, nullptr);
    CHECK_EQ(l.size(), (size_t)2);
    if (l.size() == 2) {
        CHECK(!l[0].ok);
        CHECK_EQ(l[0].src_slot, 10);
        CHECK(l[1].ok);
    }
    CHECK(!t.has(KJ_BLOCKS, K(1)));
    CHECK_EQ(t.used_slots(KJ_BLOCKS), 1);
    fail = false;
    CHECK(t.put_block(K(1), KJKey{}, 0, nullptr, 0, src.at(0), 10) == DiskTier::Put::Queued);
    l.clear();
    drain_all(t, &l, nullptr, nullptr);
    CHECK(l.size() == 1 && l[0].ok);
    CHECK(t.has(KJ_BLOCKS, K(1)));
    CHECK_EQ(t.used_slots(KJ_BLOCKS), 2);
}

/* A full queue skips (counted) instead of blocking the engine. */
TEST(disk_queue_full_skips) {
    const std::string d = fresh("queue");
    const int64_t P = slot_pitch(kPayload);
    Aligned src((size_t)(8 * P));
    DiskTier::Config c = cfg(d, 16, 2);
    c.queue_blocks = 3;
    c.start_paused = true;
    DiskTier t;
    CHECK_OK(t.open(c));
    int queued = 0, skipped = 0;
    for (int i = 0; i < 6; ++i) {
        const auto p = t.put_block(K((uint64_t)i + 1), KJKey{}, 0, nullptr, 0, src.at((int64_t)i * P), i);
        queued += p == DiskTier::Put::Queued;
        skipped += p == DiskTier::Put::Skipped;
    }
    CHECK_EQ(queued, 3);
    CHECK_EQ(skipped, 3);
    CHECK_EQ(t.stats().skipped.load(), 3);
    t.pause(false);
    t.quiesce();
    CHECK_EQ(t.used_slots(KJ_BLOCKS), 3);
}

/* Snapshots, FREE and RESET reach the journal: after a restart a freed key and everything before
 * a reset are gone. A changed fingerprint starts cold. */
TEST(disk_free_reset_fingerprint) {
    const std::string d = fresh("free");
    const int64_t P = slot_pitch(kPayload), CP = slot_pitch(kCkPayload);
    Aligned src((size_t)(4 * P)), ck((size_t)(2 * CP)), back((size_t)CP);
    {
        DiskTier t;
        CHECK_OK(t.open(cfg(d, 8, 4)));
        for (int i = 0; i < 3; ++i) {
            fill(src.at((int64_t)i * P), (uint64_t)i);
            (void)t.put_block(K((uint64_t)i + 1), KJKey{}, 0, nullptr, 0, src.at((int64_t)i * P), i);
        }
        std::memset(ck.at(0), 0x5a, (size_t)kCkPayload);
        CHECK(t.put_ckpt(K(77), 2048, ck.at(0), 3) == DiskTier::Put::Queued);
        t.free_key(KJ_BLOCKS, K(2));
        t.quiesce();
        CHECK(!t.has(KJ_BLOCKS, K(2)));
        CHECK(t.has(KJ_CKPTS, K(77)));
    }
    {
        DiskTier t;
        CHECK_OK(t.open(cfg(d, 8, 4)));
        CHECK_EQ(t.boot_blocks().size(), (size_t)2);
        CHECK_EQ(t.boot_ckpts().size(), (size_t)1);
        if (!t.boot_ckpts().empty()) CHECK_EQ(t.boot_ckpts()[0].pos, 2048);
        std::vector<DiskTier::Read> rd(1);
        rd[0].store = KJ_CKPTS;
        rd[0].key = K(77);
        rd[0].pos = 2048;
        rd[0].dst = back.at(0);
        (void)t.fetch(rd);
        std::vector<DiskTier::Fetched> f;
        drain_all(t, nullptr, nullptr, &f);
        CHECK(f.size() == 1 && f[0].reads[0].ok);
        CHECK(std::memcmp(back.at(0), ck.at(0), (size_t)kCkPayload) == 0);
        /* Asked under the wrong position: a miss. */
        rd[0].pos = 4096;
        (void)t.fetch(rd);
        f.clear();
        drain_all(t, nullptr, nullptr, &f);
        CHECK(f.size() == 1 && !f[0].reads[0].ok);
        t.reset();
        t.quiesce();
        CHECK_EQ(t.used_slots(KJ_BLOCKS), 0);
    }
    {
        DiskTier t;
        CHECK_OK(t.open(cfg(d, 8, 4)));
        CHECK_EQ(t.boot_blocks().size(), (size_t)0);
        CHECK_EQ(t.boot_ckpts().size(), (size_t)0);
        (void)t.put_block(K(5), KJKey{}, 0, nullptr, 0, src.at(0), 0);
        t.quiesce();
    }
    {
        DiskTier::Config c = cfg(d, 8, 4);
        c.fp.add("kv_dtype", "bf16");
        DiskTier t;
        CHECK_OK(t.open(c));
        CHECK(t.gate().cold);
        CHECK_EQ(t.boot_blocks().size(), (size_t)0);
    }
}

/* Not enough room on the filesystem: the tier stays off and says why. */
TEST(disk_refuses_without_room) {
    const std::string d = fresh("room");
    DiskTier::Config c = cfg(d, 8, 2);
    c.keep_free_bytes = (int64_t)1 << 62;
    DiskTier t;
    CHECK(t.open(c) != RAD_OK);
    CHECK(!t.enabled());
    CHECK(t.report().find("must stay free") != std::string::npos);
}

RAD_TEST_MAIN()
