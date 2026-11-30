#include "mem/kvdisk.h"

#include "rad_internal.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <unordered_set>

#include <fcntl.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <unistd.h>

namespace rad {

namespace {
constexpr int64_t kRunBytes = 8ll << 20;     /* one pread/pwrite at most */
constexpr uint64_t kTouchEveryNs = 60ull * 1000000000ull;
constexpr uint64_t kTtlEveryNs = 10ull * 1000000000ull;
}  /* namespace */

DiskTier::~DiskTier() { close(); }

/* ------------------------------------------------------------------ open / close */

int DiskTier::open_store(int s, const std::string& path, int64_t pitch, int64_t n_slots) {
    Store& st = st_[s];
    int flags = RAD_DIO_READ | RAD_DIO_WRITE | RAD_DIO_CREATE;
    if (cfg_.allow_buffered) flags |= RAD_DIO_ALLOW_BUFFERED;
    if (st.file.open(path.c_str(), flags) != RAD_OK) return RAD_E_IO;
    const int64_t want = pitch * n_slots;
    const int64_t have = st.file.size();
    if (have != want) {
        /* The capacity is the configured one, not the file's: a changed --prefix-cache-disk-gib
         * resizes the file. Slots past the new end are dropped from the index (JournalIndex ignores
         * them); the pitch is in the fingerprint, so a slot that survives is laid out as before. */
        if (have > 0)
            RAD_INFO("kv disk tier: %s is %s, resized to %s (%lld slots)", path.c_str(),
                     humanb(have).c_str(), humanb(want).c_str(), (long long)n_slots);
        if (::ftruncate(st.file.fd(), (off_t)want) != 0) {
            RAD_ERR("kv disk tier: cannot size %s to %s: %s", path.c_str(), humanb(want).c_str(),
                    std::strerror(errno));
            return RAD_E_IO;
        }
    }
    /* Preallocated, never sparse: a sparse tier fills the drive behind everyone's back (the
     * vLLM lane's 11-01 ENOSPC). Cheap on a file already allocated. */
    const int fa = ::posix_fallocate(st.file.fd(), 0, (off_t)want);
    if (fa != 0) {
        RAD_ERR("kv disk tier: cannot preallocate %s for %s: %s", humanb(want).c_str(), path.c_str(),
                std::strerror(fa));
        return RAD_E_IO;
    }
    (void)::fchmod(st.file.fd(), 0600);
    st.slots.assign((size_t)n_slots, Slot{});
    st.index.clear();
    st.index.reserve((size_t)std::min<int64_t>(n_slots, 1 << 22));
    st.freelist.clear();
    st.group.clear();
    st.head = st.tail = -1;
    st.live = 0;
    return RAD_OK;
}

static int64_t allocated_bytes(const std::string& path) {
    struct stat sb{};
    if (::stat(path.c_str(), &sb) != 0) return 0;
    return (int64_t)sb.st_blocks * 512;
}

int DiskTier::open(const Config& c) {
    close();
    cfg_ = c;
    report_.clear();
    auto off = [&](const std::string& why, int rc) {
        report_ = "kv disk tier: off -- " + why;
        tier_gate_close(&gate_);
        for (Store& st : st_) st.file.close();
        journal_.close();
        return rc;
    };
    if (cfg_.dir.empty()) return off("no directory", RAD_E_INVAL);
    if (cfg_.block_payload <= 0 || cfg_.block_slots <= 0 ||
        cfg_.block_pitch < cfg_.block_payload + kSlotHeaderBytes || cfg_.block_pitch % 4096 != 0)
        return off("bad block slot geometry", RAD_E_INVAL);
    if (cfg_.ckpt_slots > 0 && (cfg_.ckpt_payload <= 0 || cfg_.ckpt_pitch % 4096 != 0 ||
                                cfg_.ckpt_pitch < cfg_.ckpt_payload + kSlotHeaderBytes))
        return off("bad snapshot slot geometry", RAD_E_INVAL);
    if (cfg_.block_tokens <= 0 || cfg_.block_tokens > kKJTokens)
        return off(fmt("a cache entry of %d tokens; the journal records at most %d", cfg_.block_tokens,
                       kKJTokens), RAD_E_UNSUPPORTED);
    cfg_.fp.fp16(fp16_);

    const int g = tier_gate_open(cfg_.dir, cfg_.fp, &gate_);
    if (g != RAD_OK) return off(gate_.why, g);

    const std::string bp = cfg_.dir + "/blocks.bin", cp = cfg_.dir + "/ckpts.bin",
                      jp = cfg_.dir + "/journal.bin";
    /* Room: what fallocate will still take, against the space that must stay free. */
    {
        struct statvfs vs{};
        if (::statvfs(cfg_.dir.c_str(), &vs) != 0) return off("statvfs failed", RAD_E_IO);
        const int64_t avail = (int64_t)vs.f_bavail * (int64_t)vs.f_frsize;
        const int64_t need = std::max<int64_t>(0, cfg_.block_pitch * cfg_.block_slots - allocated_bytes(bp)) +
                             std::max<int64_t>(0, cfg_.ckpt_pitch * cfg_.ckpt_slots - allocated_bytes(cp));
        if (avail - need < cfg_.keep_free_bytes)
            return off(fmt("%s free on %s, the tier still needs %s and %s must stay free",
                           humanb(avail).c_str(), cfg_.dir.c_str(), humanb(need).c_str(),
                           humanb(cfg_.keep_free_bytes).c_str()), RAD_E_NOMEM);
    }
    if (open_store(KJ_BLOCKS, bp, cfg_.block_pitch, cfg_.block_slots) != RAD_OK)
        return off("cannot open " + bp, RAD_E_IO);
    if (cfg_.ckpt_slots > 0 && open_store(KJ_CKPTS, cp, cfg_.ckpt_pitch, cfg_.ckpt_slots) != RAD_OK)
        return off("cannot open " + cp, RAD_E_IO);
    if (journal_.open(jp) != RAD_OK) return off("cannot open " + jp, RAD_E_IO);

    /* Replay. */
    const uint64_t t0 = rad_mono_ns();
    JournalIndex ix(cfg_.block_slots, cfg_.ckpt_slots);
    KVJournal::ReplayStats rs;
    if (journal_.replay([&](const KJRecord& r) { ix.apply(r); }, &rs) != RAD_OK)
        return off("cannot read " + jp, RAD_E_IO);
    epoch_ = ix.max_epoch() + 1;

    for (int s = 0; s < 2; ++s) {
        Store& st = st_[s];
        std::vector<int32_t> order;
        order.reserve(ix.entries(s).size());
        for (const auto& kv : ix.entries(s)) {
            const KJLive& L = kv.second;
            if (L.slot < 0 || (size_t)L.slot >= st.slots.size()) continue;
            Slot& sl = st.slots[(size_t)L.slot];
            sl.key = L.key;
            sl.parent = L.parent;
            sl.wall_ns = L.wall_ns;
            sl.pos = L.pos;
            sl.state = 1;
            st.index.emplace(L.key, L.slot);
            ++st.live;
            order.push_back(L.slot);
            if (s == KJ_BLOCKS) {
                BlockRec b;
                b.key = L.key; b.parent = L.parent; b.depth = L.pos; b.wall_ns = L.wall_ns;
                b.n_tok = L.n_tok;
                std::memcpy(b.tokens, L.tokens, sizeof b.tokens);
                boot_blocks_.push_back(b);
            } else {
                boot_ckpts_.push_back({ L.key, L.pos, L.wall_ns });
            }
        }
        /* Least valuable first: oldest use, deeper first among equals. */
        std::sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
            const Slot& x = st.slots[(size_t)a];
            const Slot& y = st.slots[(size_t)b];
            return x.wall_ns != y.wall_ns ? x.wall_ns < y.wall_ns : x.pos > y.pos;
        });
        for (int32_t i : order) lru_insert(st, i);
        /* Descending, so pops hand out ascending ids and a batch lands in consecutive slots. */
        for (int64_t i = (int64_t)st.slots.size() - 1; i >= 0; --i)
            if (st.slots[(size_t)i].state == 0) st.freelist.push_back((int32_t)i);
    }
    const int64_t live = st_[0].live + st_[1].live;

    /* Compaction: a journal far larger than its live set is rewritten once, here. */
    bool compacted = false;
    if (journal_.size() > 2 * live * (int64_t)sizeof(KJRecord) + (64ll << 20)) {
        journal_.close();
        if (KVJournal::rewrite(jp, ix.as_records()) != RAD_OK) return off("compaction failed", RAD_E_IO);
        if (journal_.open(jp) != RAD_OK || journal_.replay(nullptr, nullptr) != RAD_OK)
            return off("cannot reopen " + jp, RAD_E_IO);
        compacted = true;
    }
    const double replay_s = (double)(rad_mono_ns() - t0) * 1e-9;

    stop_ = false;
    rstop_ = false;
    paused_ = cfg_.start_paused;
    writer_ = std::thread([this] { writer_main(); });
    const int nr = std::max(1, cfg_.readers);
    for (int i = 0; i < nr; ++i) readers_.emplace_back([this] { reader_main(); });
    enabled_ = true;

    report_ = fmt("kv disk tier: %s, fingerprint %.12s (%s)%s\n"
                  "kv disk tier: blocks %lld slots of %s (%s), snapshots %lld slots of %s (%s)\n"
                  "kv disk tier: journal replayed %lld records in %.2f s (%lld bad skipped, %lld torn "
                  "bytes cut%s): %lld entries (%lld tokens) and %lld snapshots on disk\n"
                  "kv disk tier: holds conversation content on disk, unencrypted (mode 0600)",
                  cfg_.dir.c_str(), cfg_.fp.sha_hex().c_str(), gate_.why.c_str(),
                  gate_.quarantined.empty() ? "" : (", old journal quarantined to " + gate_.quarantined).c_str(),
                  (long long)cfg_.block_slots, humanb(cfg_.block_pitch).c_str(),
                  humanb(cfg_.block_slots * cfg_.block_pitch).c_str(),
                  (long long)cfg_.ckpt_slots, humanb(cfg_.ckpt_pitch).c_str(),
                  humanb(cfg_.ckpt_slots * cfg_.ckpt_pitch).c_str(),
                  (long long)rs.records, replay_s, (long long)rs.skipped, (long long)rs.torn_bytes,
                  compacted ? ", compacted" : "",
                  (long long)st_[0].live, (long long)(st_[0].live * cfg_.block_tokens),
                  (long long)st_[1].live);
    return RAD_OK;
}

void DiskTier::release_boot() {
    std::vector<BlockRec>().swap(boot_blocks_);
    std::vector<CkptRec>().swap(boot_ckpts_);
}

void DiskTier::close() {
    if (writer_.joinable()) {
        {
            std::lock_guard lk(qmu_);
            stop_ = true;
            paused_ = false;
        }
        qcv_.notify_all();
        writer_.join();
    }
    if (!readers_.empty()) {
        {
            std::lock_guard lk(rmu_);
            rstop_ = true;
        }
        rcv_.notify_all();
        for (auto& t : readers_) t.join();
        readers_.clear();
    }
    journal_.close();
    for (Store& st : st_) {
        st.file.close();
        std::vector<Slot>().swap(st.slots);
        st.index.clear();
        st.freelist.clear();
        st.head = st.tail = -1;
        st.live = 0;
        st.group.clear();
    }
    tier_gate_close(&gate_);
    q_.clear();
    q_blocks_ = q_ckpts_ = 0;
    touched_.clear();
    rq_.clear();
    landed_.clear();
    evicted_.clear();
    fetched_.clear();
    release_boot();
    enabled_ = false;
}

/* ------------------------------------------------------------------ the LRU */

void DiskTier::lru_unlink(Store& st, int32_t i) {
    Slot& s = st.slots[(size_t)i];
    auto g = st.group.find(s.wall_ns);
    if (g != st.group.end() && g->second == i) {
        if (s.next >= 0 && st.slots[(size_t)s.next].wall_ns == s.wall_ns) g->second = s.next;
        else st.group.erase(g);
    }
    if (s.prev >= 0) st.slots[(size_t)s.prev].next = s.next; else if (st.head == i) st.head = s.next;
    if (s.next >= 0) st.slots[(size_t)s.next].prev = s.prev; else if (st.tail == i) st.tail = s.prev;
    s.prev = s.next = -1;
}

void DiskTier::lru_push_back(Store& st, int32_t i) {
    Slot& s = st.slots[(size_t)i];
    s.prev = st.tail;
    s.next = -1;
    if (st.tail >= 0) st.slots[(size_t)st.tail].next = i; else st.head = i;
    st.tail = i;
}

void DiskTier::lru_insert_after(Store& st, int32_t after, int32_t i) {
    Slot& s = st.slots[(size_t)i];
    if (after < 0) {
        s.prev = -1;
        s.next = st.head;
        if (st.head >= 0) st.slots[(size_t)st.head].prev = i; else st.tail = i;
        st.head = i;
        return;
    }
    Slot& a = st.slots[(size_t)after];
    s.prev = after;
    s.next = a.next;
    if (a.next >= 0) st.slots[(size_t)a.next].prev = i; else st.tail = i;
    a.next = i;
}

void DiskTier::lru_insert(Store& st, int32_t i) {
    Slot& s = st.slots[(size_t)i];
    auto fits_after = [&](int32_t j) {
        const Slot& t = st.slots[(size_t)j];
        return t.wall_ns < s.wall_ns || (t.wall_ns == s.wall_ns && t.pos >= s.pos);
    };
    int32_t after;
    auto g = st.group.find(s.wall_ns);
    if (st.tail < 0 || fits_after(st.tail)) {
        after = st.tail;                                  /* the common case: newest */
    } else if (g != st.group.end() && s.pos >= st.slots[(size_t)g->second].pos) {
        after = st.slots[(size_t)g->second].prev;         /* deeper than its stamp's front */
    } else {
        after = st.tail;                                  /* rare: an older stamp arriving late */
        for (int64_t guard = 0; after >= 0 && !fits_after(after) && guard < (1 << 22); ++guard)
            after = st.slots[(size_t)after].prev;
    }
    lru_insert_after(st, after, i);
    if (s.prev < 0 || st.slots[(size_t)s.prev].wall_ns != s.wall_ns) st.group[s.wall_ns] = i;
}

void DiskTier::release_slot_locked(Store& st, int32_t i) {
    Slot& s = st.slots[(size_t)i];
    s.state = 0;
    s.key = KJKey{};
    s.parent = KJKey{};
    if (s.pins > 0) { s.free_later = true; return; }
    st.freelist.push_back(i);
}

KJRecord DiskTier::rec(KJKind k, int store, int32_t slot, const KJKey& key) {
    KJRecord r;
    r.kind = (uint8_t)k;
    r.store = (uint8_t)store;
    r.slot = slot;
    r.epoch = epoch_++;
    r.wall_ns = wall_ns_now();
    r.set_key(key);
    return r;
}

int32_t DiskTier::take_slot_locked(int s, std::vector<KJRecord>* jr) {
    Store& st = st_[s];
    while (!st.freelist.empty()) {
        const int32_t i = st.freelist.back();
        st.freelist.pop_back();
        const Slot& sl = st.slots[(size_t)i];
        if (sl.state == 0 && sl.pins == 0) return i;
    }
    /* Full: the least valuable live slot no reader holds. */
    int32_t i = st.head;
    for (int guard = 0; i >= 0 && guard < 4096; ++guard) {
        const Slot& sl = st.slots[(size_t)i];
        if (sl.state == 1 && sl.pins == 0) break;
        i = sl.next;
    }
    if (i < 0 || st.slots[(size_t)i].state != 1 || st.slots[(size_t)i].pins != 0) return -1;
    Slot& v = st.slots[(size_t)i];
    const KJKey victim = v.key;
    st.index.erase(victim);
    lru_unlink(st, i);
    --st.live;
    v.state = 0;
    v.key = KJKey{};
    jr->push_back(rec(KJKind::Free, s, i, victim));
    stats_.evictions.fetch_add(1, std::memory_order_relaxed);
    {
        std::lock_guard dl(dmu_);
        evicted_.push_back({ s, victim });
    }
    return i;
}

/* ------------------------------------------------------------------ the engine side */

DiskTier::Put DiskTier::put_block(const KJKey& key, const KJKey& parent, int64_t depth,
                                  const int32_t* toks, int n_tok, void* src, int32_t src_slot,
                                  uint64_t use_wall_ns) {
    if (!enabled_) return Put::Off;
    {
        std::lock_guard lk(mu_);
        if (st_[KJ_BLOCKS].index.count(key)) {
            stats_.dedup.fetch_add(1, std::memory_order_relaxed);
            return Put::OnDisk;
        }
    }
    Op op;
    op.kind = OpKind::Write;
    op.store = KJ_BLOCKS;
    op.key = key;
    op.parent = parent;
    op.pos = depth;
    op.n_tok = std::max(0, std::min(n_tok, kKJTokens));
    if (toks && op.n_tok) std::memcpy(op.tokens, toks, (size_t)op.n_tok * sizeof(int32_t));
    op.src = src;
    op.src_slot = src_slot;
    op.use_wall = use_wall_ns;
    std::lock_guard lk(qmu_);
    if (q_blocks_ >= cfg_.queue_blocks) {
        stats_.skipped.fetch_add(1, std::memory_order_relaxed);
        return Put::Skipped;
    }
    q_.push_back(op);
    ++q_blocks_;
    qcv_.notify_one();
    return Put::Queued;
}

DiskTier::Put DiskTier::put_ckpt(const KJKey& key, int64_t pos, void* src, int32_t src_slot,
                                 uint64_t use_wall_ns) {
    if (!enabled_ || cfg_.ckpt_slots <= 0) return Put::Off;
    {
        std::lock_guard lk(mu_);
        if (st_[KJ_CKPTS].index.count(key)) {
            stats_.dedup.fetch_add(1, std::memory_order_relaxed);
            return Put::OnDisk;
        }
    }
    Op op;
    op.kind = OpKind::Write;
    op.store = KJ_CKPTS;
    op.key = key;
    op.pos = pos;
    op.src = src;
    op.src_slot = src_slot;
    op.use_wall = use_wall_ns;
    std::lock_guard lk(qmu_);
    if (q_ckpts_ >= cfg_.queue_ckpts) {
        stats_.skipped.fetch_add(1, std::memory_order_relaxed);
        return Put::Skipped;
    }
    q_.push_back(op);
    ++q_ckpts_;
    qcv_.notify_one();
    return Put::Queued;
}

void DiskTier::free_key(int store, const KJKey& key) {
    if (!enabled_ || store < 0 || store > 1) return;
    Op op;
    op.kind = OpKind::Free;
    op.store = (uint8_t)store;
    op.key = key;
    std::lock_guard lk(qmu_);
    q_.push_back(op);
    qcv_.notify_one();
}

void DiskTier::touch(const KJKey& tip) {
    if (!enabled_ || !tip.valid()) return;
    const uint64_t now = rad_mono_ns();
    std::lock_guard lk(qmu_);
    auto it = touched_.find(tip);
    if (it != touched_.end() && now - it->second < kTouchEveryNs) return;
    if (touched_.size() > 65536) touched_.clear();
    touched_[tip] = now;
    Op op;
    op.kind = OpKind::Touch;
    op.key = tip;
    q_.push_back(op);
    qcv_.notify_one();
}

void DiskTier::reset() {
    if (!enabled_) return;
    Op op;
    op.kind = OpKind::Reset;
    std::lock_guard lk(qmu_);
    q_.push_back(op);
    touched_.clear();
    qcv_.notify_one();
}

bool DiskTier::has(int store, const KJKey& key) const {
    if (!enabled_ || store < 0 || store > 1) return false;
    std::lock_guard lk(mu_);
    return st_[store].index.count(key) > 0;
}

int64_t DiskTier::used_slots(int store) const {
    if (store < 0 || store > 1) return 0;
    std::lock_guard lk(mu_);
    return st_[store].live;
}

bool DiskTier::busy() const {
    {
        std::lock_guard lk(qmu_);
        if (!q_.empty() || writing_) return true;
    }
    return reads_inflight_.load() > 0;
}

void DiskTier::quiesce() {
    for (int i = 0; i < 600000 && busy(); ++i) std::this_thread::sleep_for(std::chrono::microseconds(500));
}

void DiskTier::pause(bool p) {
    {
        std::lock_guard lk(qmu_);
        paused_ = p;
    }
    qcv_.notify_all();
}

void DiskTier::drain(std::vector<Landed>* landed, std::vector<Evicted>* evicted,
                     std::vector<Fetched>* fetched) {
    std::lock_guard lk(dmu_);
    if (landed) { landed->insert(landed->end(), landed_.begin(), landed_.end()); landed_.clear(); }
    if (evicted) { evicted->insert(evicted->end(), evicted_.begin(), evicted_.end()); evicted_.clear(); }
    if (fetched) {
        for (Fetched& f : fetched_) fetched->push_back(std::move(f));
        fetched_.clear();
    }
}

/* ------------------------------------------------------------------ the writer */

void DiskTier::writer_main() {
    uint64_t last_ttl = rad_mono_ns();
    for (;;) {
        std::vector<Op> batch;
        {
            std::unique_lock lk(qmu_);
            qcv_.wait_for(lk, std::chrono::seconds(1),
                          [&] { return stop_ || (!paused_ && !q_.empty()); });
            if (stop_ && (q_.empty() || paused_)) break;
            if (!paused_) {
                int64_t bytes = 0;
                while (!q_.empty() && (batch.empty() || bytes < cfg_.batch_bytes)) {
                    Op& op = q_.front();
                    if (op.kind == OpKind::Write) {
                        bytes += pitch(op.store);
                        if (op.store == KJ_BLOCKS) --q_blocks_; else --q_ckpts_;
                    }
                    batch.push_back(op);
                    q_.pop_front();
                }
            }
            writing_ = !batch.empty();
        }
        if (!batch.empty()) process(batch);
        const uint64_t now = rad_mono_ns();
        if (cfg_.ttl_s > 0 && now - last_ttl >= kTtlEveryNs) {
            last_ttl = now;
            std::vector<KJRecord> jr;
            ttl_sweep(&jr);
            flush_journal(&jr);
        }
        {
            std::lock_guard lk(qmu_);
            writing_ = false;
        }
        idle_cv_.notify_all();
    }
}

void DiskTier::flush_journal(std::vector<KJRecord>* jr) {
    if (jr->empty()) return;
    const uint64_t t0 = rad_mono_ns();
    if (journal_.append(jr->data(), jr->size()) != RAD_OK)
        RAD_WARN("kv disk tier: journal append failed (%zu records): %s", jr->size(), std::strerror(errno));
    if (cfg_.sync) (void)journal_.sync();
    stats_.sync_ns.fetch_add((int64_t)(rad_mono_ns() - t0), std::memory_order_relaxed);
    jr->clear();
}

void DiskTier::ttl_sweep(std::vector<KJRecord>* jr) {
    const uint64_t cutoff = wall_ns_now() - (uint64_t)cfg_.ttl_s * 1000000000ull;
    std::lock_guard lk(mu_);
    for (int s = 0; s < 2; ++s) {
        Store& st = st_[s];
        int32_t i = st.head;
        while (i >= 0) {
            Slot& sl = st.slots[(size_t)i];
            const int32_t next = sl.next;
            if (sl.wall_ns >= cutoff) break;
            if (sl.state == 1 && sl.pins == 0) {
                const KJKey k = sl.key;
                st.index.erase(k);
                lru_unlink(st, i);
                --st.live;
                release_slot_locked(st, i);
                jr->push_back(rec(KJKind::Free, s, i, k));
                stats_.ttl_evictions.fetch_add(1, std::memory_order_relaxed);
                std::lock_guard dl(dmu_);
                evicted_.push_back({ s, k });
            }
            i = next;
        }
    }
}

void DiskTier::process(std::vector<Op>& batch) {
    std::vector<KJRecord> jr;
    std::vector<Op> writes;
    for (Op& op : batch) {
        if (op.kind == OpKind::Write) { writes.push_back(op); continue; }
        if (!writes.empty()) { do_writes(writes, &jr); writes.clear(); }
        std::lock_guard lk(mu_);
        switch (op.kind) {
            case OpKind::Free: {
                Store& st = st_[op.store];
                auto it = st.index.find(op.key);
                if (it == st.index.end()) break;
                const int32_t i = it->second;
                st.index.erase(it);
                lru_unlink(st, i);
                --st.live;
                release_slot_locked(st, i);
                jr.push_back(rec(KJKind::Free, op.store, i, op.key));
                stats_.frees.fetch_add(1, std::memory_order_relaxed);
                break;
            }
            case OpKind::Touch: {
                const uint64_t now = wall_ns_now();
                Store& bs = st_[KJ_BLOCKS];
                Store& cs = st_[KJ_CKPTS];
                KJKey k = op.key;
                /* Tip first, root last: the root ends the most recent, so a long conversation
                 * still loses its tail before its start. */
                for (int64_t n = 0; k.valid() && n <= bs.live; ++n) {
                    auto ck = cs.index.find(k);
                    if (ck != cs.index.end()) {
                        lru_unlink(cs, ck->second);
                        cs.slots[(size_t)ck->second].wall_ns = now;
                        lru_insert(cs, ck->second);
                    }
                    auto it = bs.index.find(k);
                    if (it == bs.index.end()) break;
                    Slot& sl = bs.slots[(size_t)it->second];
                    lru_unlink(bs, it->second);
                    sl.wall_ns = now;
                    lru_insert(bs, it->second);
                    k = sl.parent;
                }
                KJRecord r = rec(KJKind::Touch, KJ_BLOCKS, -1, op.key);
                r.wall_ns = now;
                jr.push_back(r);
                stats_.touches.fetch_add(1, std::memory_order_relaxed);
                break;
            }
            case OpKind::Reset: {
                for (int s = 0; s < 2; ++s) {
                    Store& st = st_[s];
                    for (size_t i = 0; i < st.slots.size(); ++i) {
                        if (st.slots[i].state != 1) continue;
                        st.slots[i].prev = st.slots[i].next = -1;
                        release_slot_locked(st, (int32_t)i);
                    }
                    st.index.clear();
                    st.group.clear();
                    st.head = st.tail = -1;
                    st.live = 0;
                }
                KJRecord r = rec(KJKind::Reset, KJ_ALL, -1, KJKey{});
                jr.push_back(r);
                break;
            }
            case OpKind::Write: break;
        }
    }
    if (!writes.empty()) do_writes(writes, &jr);
    flush_journal(&jr);
}

void DiskTier::do_writes(std::vector<Op>& w, std::vector<KJRecord>* jr) {
    const uint64_t t0 = rad_mono_ns();
    const size_t n = w.size();
    std::vector<int32_t> slot(n, -1);
    std::vector<char> dup(n, 0), ok(n, 0);
    std::vector<uint64_t> ep(n, 0);
    /* 1. Slots: a key already on disk (or twice in this batch) is not written again. */
    {
        std::lock_guard lk(mu_);
        std::unordered_set<KJKey, KJKeyHash> seen[2];
        for (size_t i = 0; i < n; ++i) {
            const Op& op = w[i];
            Store& st = st_[op.store];
            if (st.index.count(op.key) || !seen[op.store].insert(op.key).second) { dup[i] = 1; continue; }
            const int32_t s = take_slot_locked(op.store, jr);
            if (s < 0) continue;
            Slot& sl = st.slots[(size_t)s];
            sl.state = 2;
            sl.key = op.key;
            sl.parent = op.parent;
            sl.pos = op.pos;
            slot[i] = s;
        }
    }
    /* 2. Victims' FREE records are durable before their slots are overwritten. */
    flush_journal(jr);
    /* 3. The slots, header in the tail; runs of consecutive slots from contiguous sources go in
     * one pwrite. */
    for (size_t i = 0; i < n; ++i) {
        if (slot[i] < 0) continue;
        const Op& op = w[i];
        ep[i] = epoch_++;
        slot_seal(op.src, pitch(op.store), payload(op.store), op.store, fp16_, op.key, op.parent,
                  op.pos, op.tokens, op.n_tok, ep[i]);
    }
    bool wrote[2] = { false, false };
    for (size_t i = 0; i < n;) {
        if (slot[i] < 0) { ++i; continue; }
        const int s = w[i].store;
        const int64_t P = pitch(s);
        if (cfg_.fail_write && cfg_.fail_write(s, slot[i])) { ++i; continue; }
        size_t j = i + 1;
        while (j < n && slot[j] >= 0 && w[j].store == s && slot[j] == slot[j - 1] + 1 &&
               (char*)w[j].src == (char*)w[j - 1].src + P && (int64_t)(j - i + 1) * P <= kRunBytes &&
               !(cfg_.fail_write && cfg_.fail_write(s, slot[j])))
            ++j;
        const int rc = st_[s].file.write_at(w[i].src, (int64_t)slot[i] * P, (int64_t)(j - i) * P);
        if (rc == RAD_OK) {
            for (size_t k = i; k < j; ++k) ok[k] = 1;
            wrote[s] = true;
            stats_.bytes_written.fetch_add((int64_t)(j - i) * P, std::memory_order_relaxed);
        } else {
            stats_.write_errors.fetch_add((int64_t)(j - i), std::memory_order_relaxed);
        }
        i = j;
    }
    /* 4. Data durable, 5. then the ADDs. */
    const uint64_t t1 = rad_mono_ns();
    if (cfg_.sync)
        for (int s = 0; s < 2; ++s)
            if (wrote[s]) (void)::fdatasync(st_[s].file.fd());
    /* One clock for the batch, so its chains are ordered by depth alone among themselves. */
    const uint64_t now = wall_ns_now();
    for (size_t i = 0; i < n; ++i) {
        if (!ok[i]) continue;
        const Op& op = w[i];
        KJRecord r;
        r.kind = (uint8_t)KJKind::Add;
        r.store = op.store;
        r.slot = slot[i];
        r.epoch = ep[i];
        r.wall_ns = op.use_wall ? op.use_wall : now;
        r.set_key(op.key);
        r.set_parent(op.parent);
        r.pos = op.pos;
        r.n_tok = (uint16_t)op.n_tok;
        std::memcpy(r.tokens, op.tokens, sizeof r.tokens);
        jr->push_back(r);
    }
    flush_journal(jr);
    stats_.sync_ns.fetch_add((int64_t)(rad_mono_ns() - t1), std::memory_order_relaxed);
    /* 6. Findable, and the sources released. Shallowest first: lru_insert then puts each deeper
     * entry at its stamp group's front in O(1), and the deepest ends least valuable. */
    {
        std::lock_guard lk(mu_);
        std::vector<size_t> good;
        for (size_t i = 0; i < n; ++i) {
            if (slot[i] < 0) continue;
            Store& st = st_[w[i].store];
            if (!ok[i]) { release_slot_locked(st, slot[i]); continue; }
            good.push_back(i);
        }
        std::stable_sort(good.begin(), good.end(), [&](size_t a, size_t b) {
            return w[a].store != w[b].store ? w[a].store < w[b].store : w[a].pos < w[b].pos;
        });
        for (size_t i : good) {
            Store& st = st_[w[i].store];
            Slot& sl = st.slots[(size_t)slot[i]];
            sl.state = 1;
            sl.wall_ns = w[i].use_wall ? w[i].use_wall : now;
            st.index[w[i].key] = slot[i];
            ++st.live;
            lru_insert(st, slot[i]);
        }
    }
    int64_t nw = 0;
    {
        std::lock_guard dl(dmu_);
        for (size_t i = 0; i < n; ++i) {
            const bool good = dup[i] || ok[i];
            if (ok[i]) ++nw;
            landed_.push_back({ w[i].store, w[i].key, w[i].src_slot, good });
        }
    }
    stats_.writes.fetch_add(nw, std::memory_order_relaxed);
    stats_.batches.fetch_add(1, std::memory_order_relaxed);
    stats_.write_ns.fetch_add((int64_t)(rad_mono_ns() - t0), std::memory_order_relaxed);
}

/* ------------------------------------------------------------------ the readers */

uint64_t DiskTier::fetch(std::vector<Read> reads) {
    auto job = std::make_shared<ReadJob>();
    job->id = next_fetch_.fetch_add(1);
    job->reads = std::move(reads);
    const size_t n = job->reads.size();
    job->slot.assign(n, -1);
    if (enabled_) {
        std::lock_guard lk(mu_);
        for (size_t i = 0; i < n; ++i) {
            const Read& r = job->reads[i];
            if (r.store < 0 || r.store > 1 || !r.dst) continue;
            Store& st = st_[r.store];
            auto it = st.index.find(r.key);
            if (it == st.index.end()) continue;
            ++st.slots[(size_t)it->second].pins;
            job->slot[i] = it->second;
        }
    }
    std::vector<ReadTask> tasks;
    for (size_t i = 0; i < n;) {
        size_t j = i + 1;
        if (job->slot[i] >= 0) {
            const int s = job->reads[i].store;
            const int64_t P = pitch(s);
            while (j < n && job->slot[j] >= 0 && job->reads[j].store == s &&
                   job->slot[j] == job->slot[j - 1] + 1 &&
                   (char*)job->reads[j].dst == (char*)job->reads[j - 1].dst + P &&
                   (int64_t)(j - i + 1) * P <= kRunBytes)
                ++j;
        }
        tasks.push_back({ job, i, j - i });
        i = j;
    }
    const uint64_t id = job->id;
    if (tasks.empty()) {
        std::lock_guard dl(dmu_);
        fetched_.push_back({ id, std::move(job->reads) });
        return id;
    }
    job->left.store((int64_t)tasks.size());
    reads_inflight_.fetch_add(1);
    {
        std::lock_guard lk(rmu_);
        for (ReadTask& t : tasks) rq_.push_back(std::move(t));
    }
    rcv_.notify_all();
    return id;
}

void DiskTier::reader_main() {
    for (;;) {
        ReadTask t;
        {
            std::unique_lock lk(rmu_);
            rcv_.wait(lk, [&] { return rstop_ || !rq_.empty(); });
            if (rq_.empty()) return;
            t = std::move(rq_.front());
            rq_.pop_front();
        }
        ReadJob& J = *t.job;
        const int32_t s0 = J.slot[t.first];
        if (s0 < 0) {
            for (size_t k = t.first; k < t.first + t.n; ++k) {
                J.reads[k].ok = false;
                J.reads[k].verdict = -1;
            }
            stats_.read_misses.fetch_add((int64_t)t.n, std::memory_order_relaxed);
        } else {
            const int s = J.reads[t.first].store;
            const int64_t P = pitch(s), PL = payload(s);
            const int rc = st_[s].file.read_at(J.reads[t.first].dst, (int64_t)s0 * P, (int64_t)t.n * P);
            for (size_t k = t.first; k < t.first + t.n; ++k) {
                Read& r = J.reads[k];
                if (rc != RAD_OK) { r.ok = false; r.verdict = SLOT_BAD_HEADER; continue; }
                r.verdict = slot_verify(r.dst, P, PL, (uint8_t)s, fp16_, r.key, r.pos, r.tokens, r.n_tok);
                r.ok = r.verdict == SLOT_OK;
                if (!r.ok) stats_.verify_failures.fetch_add(1, std::memory_order_relaxed);
            }
            stats_.reads.fetch_add((int64_t)t.n, std::memory_order_relaxed);
            stats_.bytes_read.fetch_add((int64_t)t.n * P, std::memory_order_relaxed);
            std::lock_guard lk(mu_);
            Store& st = st_[s];
            for (size_t k = t.first; k < t.first + t.n; ++k) {
                Slot& sl = st.slots[(size_t)J.slot[k]];
                if (sl.pins > 0) --sl.pins;
                if (sl.pins == 0 && sl.free_later) {
                    sl.free_later = false;
                    st.freelist.push_back(J.slot[k]);
                }
            }
        }
        if (J.left.fetch_sub(1) == 1) {
            {
                std::lock_guard dl(dmu_);
                fetched_.push_back({ J.id, std::move(J.reads) });
            }
            reads_inflight_.fetch_sub(1);
        }
    }
}

}  /* namespace rad */
