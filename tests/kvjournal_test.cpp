/* kvjournal_test.cpp -- the durable KV tier's journal, slot headers, fingerprint gate and lock
 * (core/mem/kvjournal.h), host-only, in the test's temporary directory.
 *
 * The cases: round trip, torn tail truncated so the next append lands aligned, a flipped byte
 * skipped, a crash between a slot write and its ADD turning into a miss, duplicate ADDs resolved by
 * epoch, a fingerprint change quarantining the journal, compaction preserving the state, and the
 * lock refusing a second holder.
 */
#include "rad_test.h"

#include "mem/kvjournal.h"

#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

using namespace rad;

namespace {

KJRecord add(int store, int32_t slot, uint64_t k, uint64_t epoch, uint64_t parent = 0,
             int64_t pos = 0, uint64_t wall = 1) {
    KJRecord r;
    r.kind = (uint8_t)KJKind::Add;
    r.store = (uint8_t)store;
    r.slot = slot;
    r.epoch = epoch;
    r.wall_ns = wall;
    r.set_key({ k, k * 3 + 1 });
    if (parent) r.set_parent({ parent, parent * 3 + 1 });
    r.pos = pos;
    r.n_tok = 4;
    for (int i = 0; i < 4; ++i) r.tokens[i] = (int32_t)(k * 10 + (uint64_t)i);
    return r;
}
KJRecord free_rec(int store, int32_t slot, uint64_t k, uint64_t epoch) {
    KJRecord r;
    r.kind = (uint8_t)KJKind::Free;
    r.store = (uint8_t)store;
    r.slot = slot;
    r.epoch = epoch;
    r.set_key({ k, k * 3 + 1 });
    return r;
}
KJKey key(uint64_t k) { return { k, k * 3 + 1 }; }

std::string fresh_dir(const char* leaf) {
    const std::string d = radtest::tmp_path(leaf);
    std::filesystem::remove_all(d);
    std::filesystem::create_directories(d);
    return d;
}

JournalIndex replay(const std::string& path, KVJournal::ReplayStats* st = nullptr,
                    int64_t slots = 64) {
    JournalIndex ix(slots, slots);
    KVJournal j;
    CHECK_OK(j.open(path));
    CHECK_OK(j.replay([&](const KJRecord& r) { ix.apply(r); }, st));
    return ix;
}

}  /* namespace */

TEST(crc32c_known_vector) {
    /* RFC 3720 B.4: 32 bytes of zeros -> 0x8a9136aa; "123456789" -> 0xe3069283. */
    uint8_t z[32] = {};
    CHECK_EQ(crc32c(z, sizeof z), 0x8a9136aau);
    CHECK_EQ(crc32c("123456789", 9), 0xe3069283u);
    /* Chaining equals one call. */
    const char* s = "hello, durable kv tier";
    const size_t n = std::strlen(s);
    CHECK_EQ(crc32c(s + 5, n - 5, crc32c(s, 5)), crc32c(s, n));
}

TEST(sha256_known_vector) {
    CHECK(sha256_hex("abc") ==
          std::string("ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"));
    CHECK(sha256_hex("") ==
          std::string("e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"));
}

/* (a) append, close, replay: the same live set. */
TEST(journal_round_trip) {
    const std::string d = fresh_dir("rt");
    const std::string p = d + "/journal.bin";
    {
        KVJournal j;
        CHECK_OK(j.open(p));
        CHECK_OK(j.replay(nullptr, nullptr));
        std::vector<KJRecord> recs;
        for (int i = 0; i < 10; ++i) recs.push_back(add(KJ_BLOCKS, i, 100 + (uint64_t)i, 1 + (uint64_t)i, i ? 99 + (uint64_t)i : 0, i));
        recs.push_back(add(KJ_CKPTS, 3, 109, 11, 0, 2048));
        recs.push_back(free_rec(KJ_BLOCKS, 4, 104, 12));
        CHECK_OK(j.append(recs.data(), recs.size()));
        CHECK_OK(j.sync());
        CHECK_EQ(j.size(), (int64_t)(recs.size() * sizeof(KJRecord)));
    }
    KVJournal::ReplayStats st;
    JournalIndex ix = replay(p, &st);
    CHECK_EQ(st.records, 12);
    CHECK_EQ(st.skipped, 0);
    CHECK_EQ(st.torn_bytes, 0);
    CHECK_EQ(ix.live(KJ_BLOCKS), 9);
    CHECK_EQ(ix.live(KJ_CKPTS), 1);
    CHECK(ix.find(KJ_BLOCKS, key(104)) == nullptr);
    const KJLive* l = ix.find(KJ_BLOCKS, key(107));
    CHECK(l != nullptr);
    if (l) {
        CHECK_EQ(l->slot, 7);
        CHECK_EQ(l->pos, 7);
        CHECK(l->parent == key(106));
        CHECK_EQ(l->tokens[2], (int32_t)(107 * 10 + 2));
    }
    CHECK_EQ(ix.find(KJ_CKPTS, key(109))->pos, 2048);
    CHECK_EQ(ix.max_epoch(), 12u);
}

/* (b) a partial record at the end is cut, and the next append lands on a record boundary, so a
 * replay sees both the old and the new records. */
TEST(journal_torn_tail_truncated_then_aligned) {
    const std::string d = fresh_dir("torn");
    const std::string p = d + "/journal.bin";
    {
        KVJournal j;
        CHECK_OK(j.open(p));
        CHECK_OK(j.replay(nullptr, nullptr));
        KJRecord a = add(KJ_BLOCKS, 0, 1, 1), b = add(KJ_BLOCKS, 1, 2, 2);
        CHECK_OK(j.append(&a, 1));
        CHECK_OK(j.append(&b, 1));
        CHECK_OK(j.sync());
    }
    /* Tear the second record: keep 128 + 50 bytes. */
    CHECK_EQ(::truncate(p.c_str(), 128 + 50), 0);
    {
        KVJournal j;
        CHECK_OK(j.open(p));
        KVJournal::ReplayStats st;
        JournalIndex ix(64, 64);
        CHECK_OK(j.replay([&](const KJRecord& r) { ix.apply(r); }, &st));
        CHECK_EQ(st.records, 1);
        CHECK_EQ(st.torn_bytes, 50);
        CHECK_EQ(j.size(), 128);
        CHECK(ix.find(KJ_BLOCKS, key(1)) != nullptr);
        CHECK(ix.find(KJ_BLOCKS, key(2)) == nullptr);
        KJRecord c = add(KJ_BLOCKS, 2, 3, 3);
        CHECK_OK(j.append(&c, 1));
        CHECK_OK(j.sync());
    }
    struct stat sb{};
    CHECK_EQ(::stat(p.c_str(), &sb), 0);
    CHECK_EQ((int64_t)sb.st_size, 256);
    KVJournal::ReplayStats st;
    JournalIndex ix = replay(p, &st);
    CHECK_EQ(st.records, 2);
    CHECK_EQ(st.torn_bytes, 0);
    CHECK(ix.find(KJ_BLOCKS, key(1)) != nullptr);
    CHECK(ix.find(KJ_BLOCKS, key(3)) != nullptr);
}

/* (c) a flipped byte in the middle: that record is skipped, the rest applies; a bad record at
 * the end is treated as the torn tail. */
TEST(journal_flipped_byte_skipped) {
    const std::string d = fresh_dir("flip");
    const std::string p = d + "/journal.bin";
    {
        KVJournal j;
        CHECK_OK(j.open(p));
        CHECK_OK(j.replay(nullptr, nullptr));
        std::vector<KJRecord> recs;
        for (int i = 0; i < 5; ++i) recs.push_back(add(KJ_BLOCKS, i, 10 + (uint64_t)i, 1 + (uint64_t)i));
        CHECK_OK(j.append(recs.data(), recs.size()));
        CHECK_OK(j.sync());
    }
    auto flip = [&](int64_t off) {
        const int fd = ::open(p.c_str(), O_RDWR);
        uint8_t c = 0;
        CHECK_EQ(::pread(fd, &c, 1, off), 1);
        c ^= 0x40;
        CHECK_EQ(::pwrite(fd, &c, 1, off), 1);
        ::close(fd);
    };
    flip(2 * 128 + 40);    /* record 2's key */
    flip(4 * 128 + 70);    /* the last record */
    KVJournal::ReplayStats st;
    JournalIndex ix = replay(p, &st);
    CHECK_EQ(st.records, 3);
    CHECK_EQ(st.skipped, 1);
    CHECK_EQ(st.torn_bytes, 128);
    CHECK(ix.find(KJ_BLOCKS, key(12)) == nullptr);
    CHECK(ix.find(KJ_BLOCKS, key(13)) != nullptr);
    CHECK(ix.find(KJ_BLOCKS, key(14)) == nullptr);
}

/* (d) crash simulation: K_new's payload and header reached slot 5, but the process died before
 * its ADD; the journal still maps K_old to slot 5. The header verify rejects K_old -> a miss,
 * never K_new's bytes under K_old. And the writer's order (FREE synced before the overwrite)
 * means a replay that saw the FREE has no key at slot 5 at all. */
TEST(slot_crash_between_write_and_add_is_a_miss) {
    const int64_t payload = 60320;
    const int64_t pitch = slot_pitch(payload);
    CHECK_EQ(pitch, 61440);
    std::vector<uint8_t> slot((size_t)pitch);
    uint8_t fp[16];
    for (int i = 0; i < 16; ++i) fp[i] = (uint8_t)(i * 7 + 1);
    const int32_t told[4] = { 1, 2, 3, 4 }, tnew[4] = { 5, 6, 7, 8 };
    for (size_t i = 0; i < (size_t)payload; ++i) slot[i] = (uint8_t)(i * 31);
    slot_seal(slot.data(), pitch, payload, KJ_BLOCKS, fp, key(77), key(76), 3, tnew, 4, 9);
    CHECK_EQ(slot_verify(slot.data(), pitch, payload, KJ_BLOCKS, fp, key(77), 3, tnew, 4), SLOT_OK);
    /* The journal's view: K_old (key 55) at slot 5. */
    CHECK_EQ(slot_verify(slot.data(), pitch, payload, KJ_BLOCKS, fp, key(55), 3, told, 4),
             SLOT_WRONG_KEY);
    /* Same key, other tokens (a collision): a miss. */
    CHECK_EQ(slot_verify(slot.data(), pitch, payload, KJ_BLOCKS, fp, key(77), 3, told, 4),
             SLOT_WRONG_TOKENS);
    /* Another fingerprint. */
    uint8_t fp2[16];
    std::memcpy(fp2, fp, 16);
    fp2[3] ^= 1;
    CHECK_EQ(slot_verify(slot.data(), pitch, payload, KJ_BLOCKS, fp2, key(77), 3, tnew, 4),
             SLOT_WRONG_FP);
    /* A torn payload under a complete header. */
    slot[1000] ^= 0xff;
    CHECK_EQ(slot_verify(slot.data(), pitch, payload, KJ_BLOCKS, fp, key(77), 3, tnew, 4),
             SLOT_BAD_PAYLOAD);
    slot[1000] ^= 0xff;
    /* A torn header. */
    slot[(size_t)pitch - 100] ^= 1;
    CHECK_EQ(slot_verify(slot.data(), pitch, payload, KJ_BLOCKS, fp, key(77), 3, tnew, 4),
             SLOT_BAD_HEADER);

    /* The journal side: FREE(K_old) synced, then the crash. */
    JournalIndex ix(16, 16);
    ix.apply(add(KJ_BLOCKS, 5, 55, 1));
    ix.apply(free_rec(KJ_BLOCKS, 5, 55, 2));
    CHECK(ix.find(KJ_BLOCKS, key(55)) == nullptr);
    CHECK(!ix.at(KJ_BLOCKS, 5).valid());
}

/* (e) duplicate ADD: the later epoch wins, and its old slot is freed. An ADD over an occupied
 * slot evicts the previous key. An out-of-order older ADD is ignored. */
TEST(journal_duplicate_add_last_epoch_wins) {
    JournalIndex ix(16, 16);
    ix.apply(add(KJ_BLOCKS, 1, 5, 10));
    ix.apply(add(KJ_BLOCKS, 2, 5, 11));
    CHECK_EQ(ix.find(KJ_BLOCKS, key(5))->slot, 2);
    CHECK(!ix.at(KJ_BLOCKS, 1).valid());
    ix.apply(add(KJ_BLOCKS, 3, 5, 9));      /* older epoch */
    CHECK_EQ(ix.find(KJ_BLOCKS, key(5))->slot, 2);
    ix.apply(add(KJ_BLOCKS, 2, 6, 12));     /* over slot 2 */
    CHECK(ix.find(KJ_BLOCKS, key(5)) == nullptr);
    CHECK_EQ(ix.find(KJ_BLOCKS, key(6))->slot, 2);
    /* A FREE naming a different key than the slot holds is ignored. */
    ix.apply(free_rec(KJ_BLOCKS, 2, 5, 13));
    CHECK(ix.find(KJ_BLOCKS, key(6)) != nullptr);
    /* A slot past the store's size is ignored. */
    ix.apply(add(KJ_BLOCKS, 99, 7, 14));
    CHECK(ix.find(KJ_BLOCKS, key(7)) == nullptr);
    CHECK_EQ(ix.max_epoch(), 14u);
}

TEST(journal_touch_and_reset) {
    JournalIndex ix(16, 16);
    ix.apply(add(KJ_BLOCKS, 0, 1, 1, 0, 0, 100));
    ix.apply(add(KJ_BLOCKS, 1, 2, 2, 1, 1, 100));
    ix.apply(add(KJ_BLOCKS, 2, 3, 3, 2, 2, 100));
    ix.apply(add(KJ_BLOCKS, 3, 9, 4, 0, 0, 100));     /* another chain */
    ix.apply(add(KJ_CKPTS, 0, 2, 5, 0, 8, 100));      /* a snapshot at block 2's key */
    KJRecord t;
    t.kind = (uint8_t)KJKind::Touch;
    t.set_key(key(3));
    t.wall_ns = 500;
    t.epoch = 6;
    ix.apply(t);
    CHECK_EQ(ix.find(KJ_BLOCKS, key(1))->wall_ns, 500u);
    CHECK_EQ(ix.find(KJ_BLOCKS, key(2))->wall_ns, 500u);
    CHECK_EQ(ix.find(KJ_BLOCKS, key(3))->wall_ns, 500u);
    CHECK_EQ(ix.find(KJ_BLOCKS, key(9))->wall_ns, 100u);
    CHECK_EQ(ix.find(KJ_CKPTS, key(2))->wall_ns, 500u);
    KJRecord rs;
    rs.kind = (uint8_t)KJKind::Reset;
    rs.store = KJ_BLOCKS;
    rs.epoch = 7;
    ix.apply(rs);
    CHECK_EQ(ix.live(KJ_BLOCKS), 0);
    CHECK_EQ(ix.live(KJ_CKPTS), 1);
    rs.store = KJ_ALL;
    ix.apply(rs);
    CHECK_EQ(ix.live(KJ_CKPTS), 0);
}

/* (f) a fingerprint change quarantines the journal and starts cold; the same fingerprint reuses
 * it; a missing tier.json beside a journal is treated as a change. */
TEST(gate_fingerprint_mismatch_quarantines) {
    const std::string d = fresh_dir("gate") + "/model";
    TierFingerprint a, b;
    a.add("kv_dtype", "i8");
    a.add("rope", "yarn:2");
    b.add("kv_dtype", "bf16");
    b.add("rope", "yarn:2");
    CHECK(a.sha_hex() != b.sha_hex());
    {
        TierGate g;
        CHECK_OK(tier_gate_open(d, a, &g));
        CHECK(g.cold);
        CHECK(g.quarantined.empty());
        struct stat st{};
        CHECK_EQ(::stat(d.c_str(), &st), 0);
        CHECK_EQ((int)(st.st_mode & 0777), 0700);
        std::ofstream(d + "/journal.bin") << std::string(128, 'x');
        tier_gate_close(&g);
    }
    {
        TierGate g;
        CHECK_OK(tier_gate_open(d, a, &g));
        CHECK(!g.cold);
        tier_gate_close(&g);
    }
    {
        TierGate g;
        CHECK_OK(tier_gate_open(d, b, &g));
        CHECK(g.cold);
        CHECK(!g.quarantined.empty());
        CHECK(!std::filesystem::exists(d + "/journal.bin"));
        CHECK(std::filesystem::exists(g.quarantined));
        std::ifstream f(d + "/tier.json");
        std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        CHECK(tier_json_sha(text) == b.sha_hex());
        CHECK(text.find("\"kv_dtype\": \"bf16\"") != std::string::npos);
        tier_gate_close(&g);
    }
}

/* (g) compaction: the rewritten journal replays to exactly the state the long one did. */
TEST(journal_compaction_preserves_state) {
    const std::string d = fresh_dir("compact");
    const std::string p = d + "/journal.bin";
    JournalIndex before(64, 64);
    {
        KVJournal j;
        CHECK_OK(j.open(p));
        CHECK_OK(j.replay(nullptr, nullptr));
        std::vector<KJRecord> recs;
        uint64_t e = 0;
        for (int round = 0; round < 6; ++round)
            for (int s = 0; s < 32; ++s) {
                recs.push_back(free_rec(KJ_BLOCKS, s, 1000 * (uint64_t)round + (uint64_t)s - 1000, ++e));
                recs.push_back(add(KJ_BLOCKS, s, 1000 * (uint64_t)(round + 1) + (uint64_t)s, ++e,
                                   0, s, 10 * (uint64_t)round));
            }
        for (int s = 0; s < 4; ++s) recs.push_back(add(KJ_CKPTS, s, 50 + (uint64_t)s, ++e, 0, 2048 * (s + 1)));
        KJRecord t;
        t.kind = (uint8_t)KJKind::Touch;
        t.set_key(key(6005));
        t.wall_ns = 777;
        t.epoch = ++e;
        recs.push_back(t);
        for (const KJRecord& r : recs) before.apply(r);
        CHECK_OK(j.append(recs.data(), recs.size()));
        CHECK_OK(j.sync());
    }
    CHECK_OK(KVJournal::rewrite(p, before.as_records()));
    KVJournal::ReplayStats st;
    JournalIndex after = replay(p, &st);
    CHECK_EQ(st.records, 36);
    for (int s = 0; s < 2; ++s) {
        CHECK_EQ(after.live(s), before.live(s));
        for (const auto& kv : before.entries(s)) {
            const KJLive* l = after.find(s, kv.first);
            CHECK(l != nullptr);
            if (!l) continue;
            CHECK_EQ(l->slot, kv.second.slot);
            CHECK_EQ(l->pos, kv.second.pos);
            CHECK_EQ(l->wall_ns, kv.second.wall_ns);
            CHECK_EQ(l->epoch, kv.second.epoch);
        }
    }
    CHECK_EQ(after.find(KJ_BLOCKS, key(6005))->wall_ns, 777u);
    CHECK_EQ(after.max_epoch(), before.max_epoch() - 1);   /* the TOUCH's epoch is folded away */
}

/* (h) a second holder of the lock is refused, and gets it once the first lets go. */
TEST(gate_lock_is_exclusive) {
    const std::string d = fresh_dir("lock") + "/m";
    TierFingerprint a;
    a.add("x", "1");
    TierGate g1, g2;
    CHECK_OK(tier_gate_open(d, a, &g1));
    CHECK_EQ(tier_gate_open(d, a, &g2), RAD_E_STATE);
    CHECK(g2.lock_fd < 0);
    tier_gate_close(&g1);
    CHECK_OK(tier_gate_open(d, a, &g2));
    tier_gate_close(&g2);
}

RAD_TEST_MAIN()
