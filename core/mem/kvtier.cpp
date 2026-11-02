#include "mem/kvtier.h"

#include "rad_internal.h"

#include <algorithm>
#include <cstdio>
#include <unordered_set>

namespace rad {

const char* kv_tier_name(KVTier t) {
    switch (t) {
        case KVTier::Device: return "device";
        case KVTier::Host:   return "host";
    }
    return "?";
}

/* ------------------------------------------------------------------ IdleTiers */

int IdleTiers::configure(const Config& c) {
    std::lock_guard lk(mu_);
    reset();
    cfg_ = c;

    if (cfg_.host_cap_bytes > 0 && cfg_.entry_bytes > 0) {
        const int st = arena_.open(cfg_.entry_bytes, cfg_.host_cap_bytes);
        if (st != RAD_OK) {
            RAD_WARN("kv tiers: no pinned host memory for %s, the host tier is off",
                     humanb(cfg_.host_cap_bytes).c_str());
            cfg_.host_cap_bytes = 0;
        }
    } else {
        cfg_.host_cap_bytes = 0;
    }

    char buf[512];
    if (!host_on()) {
        report_ = "kv tiers: off (no --prefix-cache-mib); a finished conversation's KV stays in "
                  "VRAM until the cache evicts it";
    } else {
        std::snprintf(buf, sizeof buf,
                      "kv tiers: a finished conversation's KV is copied to host memory at once "
                      "(%s, %lld entries, %lld tokens of context) and its VRAM is given up when "
                      "the expert loan or a request wants it; a full host tier drops its least "
                      "recently used entries, the end of a conversation before its start. One "
                      "entry is %s",
                      humanb(arena_.cap_bytes()).c_str(), (long long)arena_.capacity(),
                      (long long)(arena_.capacity() * cfg_.block_tokens),
                      humanb(cfg_.entry_bytes).c_str());
        report_ = buf;
        if (cfg_.ckpt_bytes > 0) {
            std::snprintf(buf, sizeof buf,
                          "\nkv tiers: a session's linear state is saved to host memory -- %lld "
                          "snapshot slot(s) of %s -- and a full store retires the least recently "
                          "used",
                          (long long)cfg_.ckpt_slots, humanb(cfg_.ckpt_bytes).c_str());
            report_ += buf;
        }
    }
    return RAD_OK;
}

void IdleTiers::close() {
    std::lock_guard lk(mu_);
    reset();
}

void IdleTiers::reset() {
    recs_.clear();
    sessions_.clear();
    roots_.clear();
    tips_.clear();
    host_lru_.clear();
    wb_q_.clear();
    clean_q_.clear();
    room_.clear();
    wb_stuck_ = false;
    arena_.close();
    cfg_ = Config{};
    report_.clear();
}

std::string IdleTiers::report() const { return report_; }

void IdleTiers::unlist(Rec& r) {
    if (!r.listed) return;
    host_lru_.erase(r.it);
    r.listed = false;
}

/* Host records only: device records, clean or not, are ordered by the prefix cache's LRU (see the
 * one-record rule in the header). */
/* A use: stamps the record and moves a listed (host) one to the back of its list. */
void IdleTiers::touch(const BlockHash& key, Rec& r, uint64_t now_ns) {
    r.used_ns = now_ns;
    if (r.listed) {
        unlist(r);
        relist(key, r);
    }
}

void IdleTiers::relist(const BlockHash& key, Rec& r) {
    if (r.pending || r.tier == KVTier::Device || r.listed) return;
    r.it = host_lru_.emplace_hint(host_lru_.end(), LruKey{ r.used_ns, r.depth }, key);
    r.listed = true;
}

bool IdleTiers::wants_copy(const Rec& r) const {
    if (r.pending || r.doomed) return false;
    return host_on() && r.tier == KVTier::Device && r.host_slot < 0 && !r.blocks.empty();
}

void IdleTiers::queue_copy(const BlockHash& key, Rec& r) {
    if (r.queued || !wants_copy(r)) return;
    wb_q_.push_back(key);
    r.queued = true;
}

void IdleTiers::give_slot(int32_t slot) {
    if (slot < 0) return;
    arena_.free(slot);
    wb_stuck_ = false;
}

void IdleTiers::free_host(Rec& r) {
    give_slot(r.host_slot);
    r.host_slot = -1;
}

void IdleTiers::queue_clean(const BlockHash& key, Rec& r) {
    if (r.clean_q) return;
    clean_q_.push_back(key);
    r.clean_q = true;
}

/* ------------------------------------------------------------------ the linear half */

void IdleTiers::note_snapshot(const BlockHash& key, int32_t slot, int64_t pos) {
    if (slot < 0) return;
    std::lock_guard lk(mu_);
    Rec& r = recs_[key];
    r.ck_slot = slot;
    r.ck_pos = pos;
}

void IdleTiers::release_snapshot(const BlockHash& key) {
    std::lock_guard lk(mu_);
    auto it = recs_.find(key);
    if (it == recs_.end()) return;
    Rec& r = it->second;
    r.ck_slot = -1;
    /* A record that only existed for the snapshot goes with it. note_snapshot creates one
     * mid-request; a request that never publishes (a rebased block table, a cancel before the
     * first whole block) would otherwise leave an unreachable empty record. */
    if (!r.pending && r.tier == KVTier::Device && r.blocks.empty() && r.host_slot < 0)
        recs_.erase(it);
}

/* ------------------------------------------------------------------ the cache's notices */

void IdleTiers::note_used(const BlockHash& key, const std::vector<int32_t>& blocks, uint64_t now_ns,
                          int64_t depth) {
    if (!host_on()) return;
    std::lock_guard lk(mu_);
    used_locked(key, blocks, now_ns, depth);
}

void IdleTiers::note_used(const BlockHash* keys, const std::vector<int32_t>* const* blocks,
                          int64_t n, uint64_t now_ns) {
    if (!host_on() || !keys || !blocks || n <= 0) return;
    std::lock_guard lk(mu_);
    for (int64_t i = 0; i < n; ++i) used_locked(keys[i], *blocks[i], now_ns, i);
}

void IdleTiers::used_locked(const BlockHash& key, const std::vector<int32_t>& blocks,
                            uint64_t now_ns, int64_t depth) {
    Rec& r = recs_[key];
    if (r.tier == KVTier::Device && !r.pending) r.blocks = blocks;
    /* Before touch, which files a host record under it. */
    r.depth = depth;
    /* For a device record this is a timestamp and a hash insert, cheap enough for the publish
     * path. */
    touch(key, r, now_ns);
    queue_copy(key, r);
}

void IdleTiers::note_hits(const BlockHash* keys, int64_t n, uint64_t now_ns) {
    if (!host_on() || !keys || n <= 0) return;
    std::lock_guard lk(mu_);
    for (int64_t i = 0; i < n; ++i) {
        auto it = recs_.find(keys[i]);
        if (it != recs_.end()) touch(keys[i], it->second, now_ns);
    }
}

void IdleTiers::rebound(const BlockHash& key, const std::vector<int32_t>& blocks, uint64_t now_ns,
                        int64_t depth) {
    if (!host_on()) return;
    std::lock_guard lk(mu_);
    Rec& r = recs_[key];
    if (r.pending) return;
    unlist(r);
    free_host(r);
    r.tier = KVTier::Device;
    r.blocks = blocks;
    r.used_ns = now_ns;
    r.depth = depth;
    queue_copy(key, r);
}

bool IdleTiers::doomed(const BlockHash& key) const {
    std::lock_guard lk(mu_);
    auto it = recs_.find(key);
    return it == recs_.end() || it->second.doomed;
}

IdleTiers::Stats IdleTiers::stats() const {
    std::lock_guard lk(mu_);
    Stats s = stats_;
    /* Derived from the arena, clean copies included, so no separate counter can drift. */
    s.host_bytes = arena_.used_slots() * cfg_.entry_bytes;
    return s;
}

/* A chain whose first block has gone can never be hit (see roots_). Every row on the list goes, so
 * each is erased with its tip and the list goes once, rather than one id at a time out of a list
 * that held thousands of conversations behind one system prompt. */
void IdleTiers::drop_rooted(const BlockHash& key) {
    auto ro = roots_.find(key);
    if (ro == roots_.end()) return;
    for (const RootRow& rr : ro->second) {
        auto it = sessions_.find(rr.id);
        if (it == sessions_.end()) continue;
        untip(rr.id, it->second);
        sessions_.erase(it);
    }
    roots_.erase(ro);
}

/* Called wherever an entry goes for good: forget(), and the sites here that drop an off-device
 * entry and tell the cache. */
void IdleTiers::gone(const BlockHash& key) {
    drop_rooted(key);
    auto ti = tips_.find(key);
    if (ti == tips_.end()) return;
    gone_ids_ = ti->second;             /* the cuts below refile the rows */
    for (uint64_t id : gone_ids_) {
        auto it = sessions_.find(id);
        if (it == sessions_.end()) continue;
        const Session& s = it->second;
        const int64_t len = (int64_t)s.chain.size();
        if (len == 0 || s.chain.back() != key) continue;
        const int64_t keep = len - 1;
        /* Whole blocks; without the block size (a bare tier in a test) the share of the tokens. */
        const int64_t toks = cfg_.block_tokens > 0 ? keep * cfg_.block_tokens
                                                   : s.n_tokens * keep / len;
        cut_row(it, keep, toks, /*evicted=*/true);
    }
}

bool IdleTiers::any_off_device() const {
    std::lock_guard lk(mu_);
    return !host_lru_.empty();
}

void IdleTiers::off_device(const BlockHash* keys, int64_t n, std::vector<char>* out) const {
    out->assign((size_t)std::max<int64_t>(n, 0), 0);
    if (!keys || n <= 0) return;
    std::lock_guard lk(mu_);
    for (int64_t i = 0; i < n; ++i) {
        auto it = recs_.find(keys[i]);
        if (it != recs_.end() && !it->second.pending && it->second.tier != KVTier::Device)
            (*out)[(size_t)i] = 1;
    }
}

void IdleTiers::forget(const BlockHash& key) {
    std::lock_guard lk(mu_);
    gone(key);
    auto it = recs_.find(key);
    if (it == recs_.end()) return;
    Rec& r = it->second;
    if (r.pending) {
        /* Mid-transfer: erasing now would be a use-after-free. report() cleans up. */
        r.doomed = true;
        return;
    }
    unlist(r);
    free_host(r);
    recs_.erase(it);
}

KVTier IdleTiers::tier_of(const BlockHash& key) const {
    std::lock_guard lk(mu_);
    auto it = recs_.find(key);
    return it == recs_.end() ? KVTier::Device : it->second.tier;
}

bool IdleTiers::resident_off_device(const BlockHash& key) const {
    std::lock_guard lk(mu_);
    auto it = recs_.find(key);
    if (it == recs_.end()) return false;
    return !it->second.pending && it->second.tier != KVTier::Device;
}

/* ------------------------------------------------------------------ copy on idle */

bool IdleTiers::writeback_waiting() const {
    std::lock_guard lk(mu_);
    /* Not while nothing can move: an arena full of copies of entries still in VRAM offers nothing
     * to drop, so wait until a slot is freed or a VRAM copy is given up. */
    if (wb_stuck_ && arena_.full()) return false;
    return !wb_q_.empty() && host_on();
}

bool IdleTiers::starved() const {
    std::lock_guard lk(mu_);
    return !room_.empty();
}

void IdleTiers::plan_writeback(int64_t max_entries, std::vector<TierJob>* out) {
    if (!host_on() || max_entries <= 0) return;
    std::lock_guard lk(mu_);
    const size_t first = out->size();
    while (!wb_q_.empty() && (int64_t)(out->size() - first) < max_entries) {
        const BlockHash key = wb_q_.front();
        wb_q_.pop_front();
        auto it = recs_.find(key);
        if (it == recs_.end()) continue;
        Rec& r = it->second;
        r.queued = false;
        if (!wants_copy(r)) continue;
        TierJob j;
        j.kind = TierJob::Kind::WriteBack;
        j.key = key;
        j.bytes = cfg_.entry_bytes;
        j.blocks = r.blocks;
        out->push_back(std::move(j));
    }

    /* Allocate host slots for the whole batch as runs, so each run crosses the link as one copy.
     * Jobs past where the arena ran out are refused; see below. */
    const int64_t want = (int64_t)(out->size() - first);
    std::vector<int32_t> slots;
    slots.reserve((size_t)want);
    while ((int64_t)slots.size() < want) {
        int32_t got = 0;
        const int32_t s = arena_.alloc_run((int32_t)(want - (int64_t)slots.size()), &got);
        if (s < 0) break;
        for (int32_t k = 0; k < got; ++k) slots.push_back(s + k);
    }
    size_t next = 0;
    std::vector<BlockHash> refused;
    for (size_t i = first; i < out->size();) {
        TierJob& j = (*out)[i];
        if (next < slots.size()) {
            j.host_slot = slots[next++];
            ++i;
            continue;
        }
        refused.push_back(j.key);
        out->erase(out->begin() + (long)i);
    }
    if (want > 0 && slots.empty()) wb_stuck_ = true;
    for (size_t i = first; i < out->size(); ++i) {
        Rec& r = recs_[(*out)[i].key];
        unlist(r);
        r.pending = true;
    }
    if (refused.empty()) return;

    /* A refused copy is worth making room for only by dropping a host entry worth less than it.
     * The most valuable refused copies are matched with the least valuable host entries; one
     * that finds none leaves the queue, since any room made for it would cost more than it
     * saves: it would drop a conversation's start to keep its end, or a newer conversation to
     * keep an older one. Its entry stays in VRAM only and is copied again when a turn uses it. */
    const LruOrder less;
    std::vector<std::pair<LruKey, BlockHash>> by_value;
    by_value.reserve(refused.size());
    for (const BlockHash& k : refused) {
        const Rec& r = recs_[k];
        by_value.push_back({ LruKey{ r.used_ns, r.depth }, k });
    }
    std::sort(by_value.begin(), by_value.end(),
              [&less](const auto& a, const auto& b) { return less(b.first, a.first); });
    std::unordered_set<BlockHash, BlockHashHash> keep;
    int64_t held = 0;
    auto victim = host_lru_.begin();
    for (const auto& kv : by_value) {
        if (victim != host_lru_.end() && less(victim->first, kv.first)) {
            room_.push_back(kv.first);
            keep.insert(kv.second);
            ++victim;
        } else {
            ++held;
        }
    }
    /* Requeue at the front, in order, so the oldest is still copied first. */
    for (auto it = refused.rbegin(); it != refused.rend(); ++it) {
        if (!keep.count(*it)) continue;
        auto ri = recs_.find(*it);
        if (ri == recs_.end() || ri->second.queued) continue;
        wb_q_.push_front(*it);
        ri->second.queued = true;
    }
    if (held == 0) return;
    stats_.held_back += held;
    const uint64_t now = rad_mono_ns();
    if (held_back_warned_ns_ == 0 || now - held_back_warned_ns_ >= 60ull * 1000000000ull) {
        held_back_warned_ns_ = now;
        RAD_WARN("kv tiers: %lld entries (%lld tokens of context) got no host copy: the host "
                 "tier (--prefix-cache-mib, %s, %lld tokens) is full of context used more "
                 "recently or nearer the start of its conversation. They stay in VRAM only and "
                 "are prefilled again once VRAM gives them up; a larger --prefix-cache-mib holds "
                 "more. Counted in /sessions moved.held_back",
                 (long long)held, (long long)(held * cfg_.block_tokens),
                 humanb(arena_.cap_bytes()).c_str(),
                 (long long)(arena_.capacity() * cfg_.block_tokens));
    }
}

void IdleTiers::take_clean(std::vector<BlockHash>* out) {
    std::lock_guard lk(mu_);
    for (const BlockHash& k : clean_q_) {
        auto it = recs_.find(k);
        if (it == recs_.end()) continue;
        it->second.clean_q = false;
        out->push_back(k);
    }
    clean_q_.clear();
}

bool IdleTiers::droppable(const BlockHash& key) const {
    std::lock_guard lk(mu_);
    auto it = recs_.find(key);
    if (it == recs_.end()) return false;
    const Rec& r = it->second;
    return !r.pending && !r.doomed && r.tier == KVTier::Device && r.host_slot >= 0;
}

void IdleTiers::drop_commit(const BlockHash& key) {
    std::lock_guard lk(mu_);
    auto it = recs_.find(key);
    if (it == recs_.end()) return;
    Rec& r = it->second;
    if (r.tier != KVTier::Device) return;
    r.tier = KVTier::Host;
    ++stats_.dropped;
    wb_stuck_ = false;       /* a host record is what a capacity drop takes */
    relist(key, r);
}

/* ------------------------------------------------------------------ capacity and expiry */

void IdleTiers::plan(int budget, std::vector<TierJob>* out) {
    if (!host_on() || budget <= 0) return;
    std::lock_guard lk(mu_);
    /* Drop one entry for each copy refused, least valuable first, and only one worth less than
     * the copy it makes room for (room_ runs most valuable first, the list least valuable first,
     * so the first pair that fails ends the plan). Looping until the arena has room would empty
     * the tier, since a queued drop frees its slot only when the engine reports it. */
    const int64_t want = std::min<int64_t>((int64_t)room_.size(), budget);
    const LruOrder less;
    for (int64_t k = 0; k < want && !host_lru_.empty();) {
        if (!less(host_lru_.begin()->first, room_[(size_t)k])) break;
        auto ri = recs_.find(host_lru_.begin()->second);
        if (ri == recs_.end()) { host_lru_.erase(host_lru_.begin()); continue; }
        Rec& r = ri->second;
        TierJob j;
        j.kind = TierJob::Kind::DropHost;
        j.key = ri->first;
        j.host_slot = r.host_slot;
        j.bytes = cfg_.entry_bytes;
        unlist(r);
        r.pending = true;
        out->push_back(std::move(j));
        ++k;
    }
    room_.clear();
}

void IdleTiers::expired(uint64_t cutoff_ns, size_t max, std::vector<BlockHash>* out) const {
    std::lock_guard lk(mu_);
    /* The list holds no pending record (relist), so every key here can go now. */
    for (auto it = host_lru_.begin();
         it != host_lru_.end() && it->first.used_ns < cutoff_ns && out->size() < max; ++it)
        out->push_back(it->second);
}

bool IdleTiers::plan_promote(const BlockHash& key, TierJob* out) {
    std::lock_guard lk(mu_);
    auto it = recs_.find(key);
    if (it == recs_.end()) return false;
    Rec& r = it->second;
    if (r.pending || r.doomed || r.tier != KVTier::Host) return false;

    *out = TierJob{};
    out->kind = TierJob::Kind::ToDevice;
    out->key = key;
    out->host_slot = r.host_slot;
    out->bytes = cfg_.entry_bytes;
    ++stats_.host_hits;
    unlist(r);
    r.pending = true;
    return true;
}

void IdleTiers::report(const TierJob& job, bool ok, uint64_t now_ns) {
    std::lock_guard lk(mu_);
    auto it = recs_.find(job.key);
    if (it == recs_.end()) {
        /* Only the job names a write-back's slot. */
        if (job.kind == TierJob::Kind::WriteBack) give_slot(job.host_slot);
        return;
    }
    Rec& r = it->second;
    r.pending = false;
    /* An unstarted promotion is not a failure: nothing was tried. */
    if (!ok && (job.kind != TierJob::Kind::ToDevice || job.started)) ++stats_.failures;

    /* A record forgotten mid-transfer is finished off here, before the per-kind handling. */
    if (r.doomed) {
        /* The job's slot may or may not be the record's: a write-back's slot belongs to the job
         * until it reports. Free each distinct slot once. */
        if (job.host_slot >= 0 && job.host_slot != r.host_slot) give_slot(job.host_slot);
        free_host(r);
        recs_.erase(it);
        return;
    }

    switch (job.kind) {
        case TierJob::Kind::WriteBack: {
            if (job.host_slot >= 0) {
                if (ok && r.tier == KVTier::Device && r.host_slot < 0) {
                    r.host_slot = job.host_slot;
                    ++stats_.to_host;
                } else {
                    give_slot(job.host_slot);
                }
            }
            relist(job.key, r);
            /* Clean now: the cache is asked whether the VRAM copy can go. */
            if (r.tier == KVTier::Device && r.host_slot >= 0) queue_clean(job.key, r);
            /* A copy that failed is tried again. */
            queue_copy(job.key, r);
            return;
        }

        case TierJob::Kind::ToDevice:
            if (ok) {
                r.tier = KVTier::Device;
                r.blocks = job.blocks;
                /* The host copy is kept, so the entry is clean on landing. */
                r.host_slot = job.host_slot;
                /* A request is about to hit it. */
                if (now_ns) r.used_ns = now_ns;
                ++stats_.promoted;
                queue_clean(job.key, r);
                return;
            }
            if (!job.started) {
                /* Never started: the reservation ran out first. It stays on the host tier. */
                relist(job.key, r);
                return;
            }
            /* A started promotion that failed may have scattered some layers and not others, so
             * the entry is dropped to force a miss, and the cache is told so it stops naming the
             * blocks. */
            if (job.host_slot >= 0 && job.host_slot != r.host_slot) give_slot(job.host_slot);
            free_host(r);
            recs_.erase(it);
            gone(job.key);
            if (on_drop_) on_drop_(job.key);
            return;

        case TierJob::Kind::DropHost:
            free_host(r);
            ++stats_.host_drops;
            recs_.erase(it);
            gone(job.key);
            if (on_drop_) on_drop_(job.key);
            return;
    }
}


/* ------------------------------------------------------------------ the session view */

/* The row index. A row is in sessions_, on its root's list at root_ix (its RootRow repeating its
 * length and last block) and in tips_ under its last block; these keep the three in step. */

void IdleTiers::add_row(uint64_t id, const BlockHash* chain, int64_t n, int64_t n_tokens,
                        uint64_t first_seen_ns, uint64_t last_used_ns, std::string label) {
    Session& s = sessions_[id];
    s.n_tokens = n_tokens;
    s.first_seen_ns = first_seen_ns;
    s.last_used_ns = last_used_ns;
    s.chain.assign(chain, chain + n);
    s.label = std::move(label);
    std::vector<RootRow>& v = roots_[chain[0]];
    s.root_ix = v.size();
    v.push_back(RootRow{ id, n, chain[n - 1], last_used_ns });
    tip_add(id, s);
}

void IdleTiers::tip_add(uint64_t id, Session& s) {
    std::vector<uint64_t>& v = tips_[s.chain.back()];
    s.tip_ix = v.size();
    v.push_back(id);
}

IdleTiers::RootRow* IdleTiers::root_row(const Session& s, uint64_t id) {
    if (s.chain.empty()) return nullptr;
    auto ri = roots_.find(s.chain[0]);
    if (ri == roots_.end()) return nullptr;
    std::vector<RootRow>& v = ri->second;
    if (s.root_ix < v.size() && v[s.root_ix].id == id) return &v[s.root_ix];
    for (RootRow& rr : v) if (rr.id == id) return &rr;
    return nullptr;
}

void IdleTiers::unroot(RootMap::iterator ri, size_t ix) {
    std::vector<RootRow>& v = ri->second;
    if (ix + 1 < v.size()) {
        v[ix] = v.back();
        auto moved = sessions_.find(v[ix].id);
        if (moved != sessions_.end()) moved->second.root_ix = ix;
    }
    v.pop_back();
    if (v.empty()) roots_.erase(ri);
}

void IdleTiers::untip(uint64_t id, const Session& s) {
    if (s.chain.empty()) return;
    auto ti = tips_.find(s.chain.back());
    if (ti == tips_.end()) return;
    std::vector<uint64_t>& v = ti->second;
    size_t ix = s.tip_ix;
    if (ix >= v.size() || v[ix] != id)
        for (ix = 0; ix < v.size() && v[ix] != id; ++ix) {}
    if (ix >= v.size()) return;
    if (ix + 1 < v.size()) {
        v[ix] = v.back();
        auto moved = sessions_.find(v[ix]);
        if (moved != sessions_.end()) moved->second.tip_ix = ix;
    }
    v.pop_back();
    if (v.empty()) tips_.erase(ti);
}

void IdleTiers::erase_row(SessionMap::iterator it) {
    const Session& s = it->second;
    if (!s.chain.empty()) {
        auto ri = roots_.find(s.chain[0]);
        if (ri != roots_.end()) {
            const std::vector<RootRow>& v = ri->second;
            size_t ix = s.root_ix;
            if (ix >= v.size() || v[ix].id != it->first)
                for (ix = 0; ix < v.size() && v[ix].id != it->first; ++ix) {}
            if (ix < v.size()) unroot(ri, ix);
        }
        untip(it->first, s);
    }
    sessions_.erase(it);
}

void IdleTiers::cut_row(SessionMap::iterator it, int64_t keep_blocks, int64_t keep_tokens,
                        bool evicted) {
    if (keep_blocks <= 0) { erase_row(it); return; }
    Session& s = it->second;
    if ((int64_t)s.chain.size() <= keep_blocks) return;
    RootRow* rr = root_row(s, it->first);
    untip(it->first, s);
    /* An eviction's cut remembers where the conversation went on; a release's leaves a stub the
     * next turn may extend however it likes (a compaction keeps the prefix and replaces the
     * rest). */
    s.cut_next = evicted ? s.chain[(size_t)keep_blocks] : BlockHash{};
    s.chain.resize((size_t)keep_blocks);
    s.n_tokens = keep_tokens;
    tip_add(it->first, s);
    if (rr) {
        rr->len = keep_blocks;
        rr->tip = s.chain.back();
    }
}

void IdleTiers::note_session(uint64_t id, const std::vector<BlockHash>& chain, int64_t n_tokens,
                             uint64_t now_ns, const std::string& label) {
    note_session(id, chain.data(), (int64_t)chain.size(), n_tokens, now_ns, label);
}

void IdleTiers::note_session(uint64_t id, const BlockHash* chain, int64_t n, int64_t n_tokens,
                             uint64_t now_ns, const std::string& label, bool tip_new) {
    if (!chain || n <= 0) return;
    std::lock_guard lk(mu_);

    /* A session is a leaf of the prefix trie. Each turn arrives under a new request id, so the
     * candidates are the sessions sharing this root:
     *
     *   - a chain this one extends is no longer a leaf and is absorbed;
     *   - a chain that extends this one means this is not a leaf either (a preempted request
     *     republishing shorter). Several conversations may extend it, so the most recent one is
     *     touched and no row is added.
     *
     * Either test is one compare of chained hashes (see the declaration), read off the root's
     * list for the first. */
    uint64_t first_seen = 0;
    /* A label persists across later turns that send none. */
    std::string kept_label = label;
    bool absorbed = false;
    auto take = [&](const Session& s) {
        if (first_seen == 0 || s.first_seen_ns < first_seen) first_seen = s.first_seen_ns;
        if (kept_label.empty()) kept_label = s.label;
    };
    auto ri = roots_.find(chain[0]);
    for (size_t i = 0; ri != roots_.end() && i < ri->second.size();) {
        const RootRow rr = ri->second[i];
        if (rr.len <= 0 || rr.len > n || chain[rr.len - 1] != rr.tip) { ++i; continue; }
        auto it = sessions_.find(rr.id);
        if (it == sessions_.end()) {
            unroot(ri, i);                 /* a stale entry; cannot happen, costs nothing */
        } else {
            /* A row eviction cut back is this conversation only if the chain goes on where the
             * cut was; otherwise it is another conversation over the prefix they share. */
            const Session& r = it->second;
            if (!r.cut_next.valid() || (rr.len < n && chain[rr.len] == r.cut_next)) take(r);
            erase_row(it);                 /* entry i now holds what was the last */
            absorbed = true;
        }
        ri = roots_.find(chain[0]);        /* the list may have gone with its last row */
    }

    if (!absorbed && !tip_new && ri != roots_.end()) {
        Session* newest = nullptr;
        RootRow* newest_rr = nullptr;
        for (RootRow& rr : ri->second) {
            /* A row as long as this chain extends it only by being it, and was absorbed above. */
            if (rr.len <= n) continue;
            auto it = sessions_.find(rr.id);
            if (it == sessions_.end() || (int64_t)it->second.chain.size() < n ||
                it->second.chain[(size_t)n - 1] != chain[n - 1])
                continue;
            if (!newest || it->second.last_used_ns > newest->last_used_ns) {
                newest = &it->second;
                newest_rr = &rr;
            }
        }
        if (newest) {
            newest->last_used_ns = now_ns;
            newest_rr->last_used_ns = now_ns;
            if (!label.empty()) newest->label = label;
            return;
        }
    }

    /* A row this request published before (a request publishes once; a test may twice) is this
     * one's earlier self: replaced, keeping its start and label. Left beside the new one, its
     * root's list would name the id twice, and a drop of its old root would take the new row. */
    auto mine = sessions_.find(id);
    if (mine != sessions_.end()) {
        take(mine->second);
        erase_row(mine);
    }
    add_row(id, chain, n, n_tokens, first_seen ? first_seen : now_ns, now_ns,
            std::move(kept_label));

    /* The root's bound: the least recently used other row goes, chosen off the root's list. */
    ri = roots_.find(chain[0]);
    if (ri != roots_.end() && ri->second.size() > kSessionRowsPerRoot) {
        const RootRow* victim = nullptr;
        for (const RootRow& rr : ri->second) {
            if (rr.id == id) continue;
            if (!victim || rr.last_used_ns < victim->last_used_ns) victim = &rr;
        }
        if (victim) {
            auto it = sessions_.find(victim->id);
            if (it != sessions_.end()) erase_row(it);
            else unroot(ri, (size_t)(victim - ri->second.data()));   /* stale, as above */
        }
    }
}

void IdleTiers::find_sessions(const std::string& label, uint64_t id,
                              std::vector<SessionChain>* out) const {
    out->clear();
    std::lock_guard lk(mu_);
    auto put = [&](uint64_t sid, const Session& s) {
        SessionChain c;
        c.id = sid;
        c.label = s.label;
        c.chain = s.chain;
        out->push_back(std::move(c));
    };
    if (id != 0) {
        auto it = sessions_.find(id);
        if (it != sessions_.end()) put(it->first, it->second);
        return;
    }
    if (label.empty()) return;
    for (const auto& kv : sessions_)
        if (kv.second.label == label) put(kv.first, kv.second);
}

int64_t IdleTiers::shared_prefix_blocks(const std::vector<BlockHash>& chain,
                                        const std::vector<uint64_t>& except) const {
    if (chain.empty()) return 0;
    std::lock_guard lk(mu_);
    auto ro = roots_.find(chain[0]);
    if (ro == roots_.end()) return 0;
    int64_t most = 0;
    for (const RootRow& rr : ro->second) {
        if (std::find(except.begin(), except.end(), rr.id) != except.end()) continue;
        auto it = sessions_.find(rr.id);
        if (it == sessions_.end()) continue;
        const std::vector<BlockHash>& other = it->second.chain;
        /* The common prefix by bisection: chained hashes agree at a block exactly when the
         * prefixes up to it do, so agreement is monotone along the chain. `lo` blocks agree. */
        size_t lo = 0, hi = std::min(chain.size(), other.size());
        while (lo < hi) {
            const size_t mid = lo + (hi - lo + 1) / 2;
            if (chain[mid - 1] == other[mid - 1]) lo = mid;
            else hi = mid - 1;
        }
        if ((int64_t)lo > most) most = (int64_t)lo;
    }
    return most;
}

void IdleTiers::cut_session(uint64_t id, int64_t keep_blocks, int64_t keep_tokens) {
    std::lock_guard lk(mu_);
    auto it = sessions_.find(id);
    if (it == sessions_.end()) return;
    if (keep_blocks <= 0) { erase_row(it); return; }
    cut_row(it, keep_blocks, keep_tokens, /*evicted=*/false);
    /* What the release left is a stub, whatever cut it on the way (the release's own forgets cut
     * it as eviction would): the client chose it, and the next turn may extend it as it likes. */
    it->second.cut_next = BlockHash{};
}

std::vector<IdleTiers::SessionInfo> IdleTiers::sessions(Occupancy* occ) const {
    /* One slice's hold on the lock (YieldingMutex). */
    struct Slice {
        YieldingMutex& m;
        explicit Slice(YieldingMutex& mu) : m(mu) { m.lock_after_others(); }
        ~Slice() { m.unlock(); }
    };
    /* Records per slice: a few microseconds of hash lookups, the longest an engine thread waits. */
    constexpr size_t kSliceRecords = 64;

    /* The rows' ids first, a slice of buckets at a time, so a table of thousands of rows never
     * holds the lock for its whole length. A row erased after its bucket was read is left out
     * below; one added behind the walk is missed, as it would be had it come a moment later. A
     * rehash between slices moves rows between buckets, so the walk then starts over: a growing
     * table rehashes a logarithmic number of times. */
    std::vector<uint64_t> ids;
    std::string model;
    for (size_t nb = 0, b = 0;;) {
        Slice lk(mu_);
        if (nb != sessions_.bucket_count()) {
            nb = sessions_.bucket_count();
            b = 0;
            ids.clear();
            ids.reserve(sessions_.size());
            model = model_;
        }
        for (size_t visited = 0; b < nb && visited < kSliceRecords; ++b, ++visited)
            for (auto it = sessions_.begin(b); it != sessions_.end(b); ++it, ++visited)
                ids.push_back(it->first);
        if (b >= nb) break;
    }
    std::vector<SessionInfo> out(ids.size());
    for (size_t k = 0; k < ids.size(); ++k) out[k].id = ids[k];
    /* Distinct snapshots reached by the walk, for Occupancy. The store itself is the engine's and
     * is not read from this thread. One per checkpoint interval, so the set stays small. */
    std::unordered_set<BlockHash, BlockHashHash> host_snaps;
    size_t kept = 0;
    for (size_t k = 0; k < out.size(); ++k) {
        SessionInfo& si = out[k];
        si.model = model;
        /* The histogram is computed, never stored, since blocks move a few at a time. The session
         * is looked up again each slice: in between it may have been absorbed, cut or dropped,
         * and a row that is gone is left out. Its own fields are read in its first slice. */
        bool vanished = false;
        for (size_t at = 0;;) {
            Slice lk(mu_);
            const auto it = sessions_.find(si.id);
            if (it == sessions_.end()) { vanished = true; break; }
            if (at == 0) {
                si.n_tokens = it->second.n_tokens;
                si.first_seen_ns = it->second.first_seen_ns;
                si.label = it->second.label;
                si.last_used_ns = it->second.last_used_ns;
                si.bytes = (int64_t)it->second.chain.size() * cfg_.entry_bytes;
            }
            const std::vector<BlockHash>& chain = it->second.chain;
            const size_t end = std::min(chain.size(), at + kSliceRecords);
            for (; at < end; ++at) {
                const BlockHash& h = chain[at];
                auto ri = recs_.find(h);
                if (ri == recs_.end()) { ++si.on_device; continue; }
                const Rec& rr = ri->second;
                if (rr.pending) si.moving = true;
                switch (rr.tier) {
                    case KVTier::Device: ++si.on_device; break;
                    case KVTier::Host:   ++si.on_host;   break;
                }
                /* Snapshots are in host memory whatever tier the blocks are on. */
                if (rr.ck_slot >= 0) {
                    ++si.snapshots;
                    if (occ) host_snaps.insert(h);
                    if (rr.ck_pos > si.resume_tokens) si.resume_tokens = rr.ck_pos;
                }
            }
            if (at >= chain.size()) break;
        }
        if (vanished) continue;
        si.snap_bytes = si.snapshots * cfg_.ckpt_bytes;
        if (kept != k) out[kept] = std::move(si);
        ++kept;
    }
    out.resize(kept);
    std::sort(out.begin(), out.end(),
              [](const SessionInfo& a, const SessionInfo& b) {
                  return a.last_used_ns > b.last_used_ns;
              });
    if (occ) {
        Slice lk(mu_);
        occ->host_bytes = arena_.used_slots() * cfg_.entry_bytes +
                          (int64_t)host_snaps.size() * cfg_.ckpt_bytes;
        /* Block arena plus snapshot store, the same scope as `host_bytes`. */
        occ->host_cap_bytes = (host_on() ? cfg_.host_cap_bytes : 0) +
                              cfg_.ckpt_slots * cfg_.ckpt_bytes;
    }
    return out;
}
}  /* namespace rad */
