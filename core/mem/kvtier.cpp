#include "mem/kvtier.h"

#include "rad_internal.h"

#include <algorithm>
#include <sys/statvfs.h>
#include <cstdio>
#include <unordered_set>

namespace rad {

const char* kv_tier_name(KVTier t) {
    switch (t) {
        case KVTier::Device: return "device";
        case KVTier::Host:   return "host";
        case KVTier::Disk:   return "disk";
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

    /* The disk tier sits under the host tier and takes only what it gives up, so it needs one, and
     * one that holds a whole conversation. A conversation read back from disk passes through host
     * memory on its way to VRAM, and its next turn's copies come back there. A host tier smaller
     * than the conversation gives up its start while the rest is still arriving, so a long
     * conversation would be written again on every turn instead of once. One conversation, not
     * --max-model-len over --max-num-seqs: a single sequence may reach the full length. */
    if (host_on() && cfg_.disk_cap_bytes > 0 && cfg_.min_host_tokens > 0 && cfg_.block_tokens > 0 &&
        arena_.capacity() * cfg_.block_tokens < cfg_.min_host_tokens) {
        const int64_t need = (cfg_.min_host_tokens + cfg_.block_tokens - 1) / cfg_.block_tokens *
                             cfg_.entry_bytes;
        RAD_ERR("kv tiers: --prefix-cache-spill needs a host tier that holds one --max-model-len "
                "conversation (%lld tokens); --prefix-cache-mib holds %lld. Give it at least %lld "
                "MiB, or leave the disk tier off",
                (long long)cfg_.min_host_tokens, (long long)(arena_.capacity() * cfg_.block_tokens),
                (long long)(need / (1 << 20) + 1));
        arena_.close();
        cfg_.host_cap_bytes = 0;
        return RAD_E_INVAL;
    }
    if (host_on() && cfg_.disk_cap_bytes > 0 && !cfg_.disk_dir.empty()) {
        /* The write budget is never unlimited. A drive's rated endurance is about its size times
         * 0.3 a day over its warranty for consumer TLC (600 TBW for 1 TB over five years), less
         * for QLC; the file system's size stands in for the drive's. A tenth a day spends a third
         * of that rating, three tenths all of it. */
        struct statvfs fs{};
        const int64_t fs_bytes = statvfs(cfg_.disk_dir.c_str(), &fs) == 0
                                     ? (int64_t)fs.f_blocks * (int64_t)fs.f_frsize : 0;
        const int64_t most = fs_bytes * 3 / 10;
        if (cfg_.disk_write_per_day <= 0) {
            cfg_.disk_write_per_day = fs_bytes / 10;
            if (fs_bytes <= 0)
                RAD_WARN("kv tiers: cannot size the file system under %s; the disk tier writes "
                         "nothing unless --prefix-cache-spill-max-gb-per-day is given",
                         cfg_.disk_dir.c_str());
        } else if (fs_bytes > 0 && cfg_.disk_write_per_day > most) {
            RAD_WARN("kv tiers: --prefix-cache-spill-max-gb-per-day is above three tenths of the "
                     "file system under %s (%s) a day, which wears a consumer drive out within "
                     "its warranty; cut to %s a day",
                     cfg_.disk_dir.c_str(), humanb(fs_bytes).c_str(), humanb(most).c_str());
            cfg_.disk_write_per_day = most;
        }
        budget_.set_per_day(cfg_.disk_write_per_day, rad_mono_ns());
        if (cfg_.min_host_tokens > 0 && cfg_.disk_min_tokens > cfg_.min_host_tokens / 4) {
            RAD_WARN("kv tiers: --prefix-cache-spill-min-tokens %lld is above a quarter of "
                     "--max-model-len; cut to %lld, since a conversation that long already costs "
                     "far more to compute again than to read back",
                     (long long)cfg_.disk_min_tokens, (long long)(cfg_.min_host_tokens / 4));
            cfg_.disk_min_tokens = cfg_.min_host_tokens / 4;
        }
        if (cfg_.disk_min_resumes < 1) cfg_.disk_min_resumes = 1;
        disk_.set_budget(&budget_);
        ck_disk_.set_budget(&budget_);
        if (disk_.open(cfg_.disk_dir, "kv-blocks", cfg_.entry_bytes, cfg_.disk_cap_bytes) != RAD_OK) {
            RAD_WARN("kv tiers: the disk tier is off; an entry the full host tier gives up is "
                     "dropped");
            cfg_.disk_cap_bytes = 0;
        } else {
            /* Said at every start, whatever the settings: the most this configuration can write,
             * and what that does to a drive. Over any 24 hours the bucket lets through 1.25 days'
             * worth; over months, the daily rate. */
            const int64_t day = cfg_.disk_write_per_day;
            const double five_years = (double)day * 365.0 * 5.0;
            char rating[160] = "";
            if (fs_bytes > 0)
                std::snprintf(rating, sizeof rating,
                              ", %.0f%% of the endurance a consumer TLC drive of %s is rated for "
                              "(0.3 of its size a day for five years; QLC less)",
                              100.0 * (double)day / ((double)fs_bytes * 0.3), humanb(fs_bytes).c_str());
            RAD_WARN("kv tiers: WARNING: the disk tier under %s writes up to %s a day (%s in any 24 "
                     "hours), %.1f TB over five years%s. Every byte written wears the drive: a worn "
                     "drive turns read-only or fails, and if it holds the system, the host goes "
                     "with it. Lower --prefix-cache-spill-max-gb-per-day, put the spill on a drive "
                     "you can replace, and watch its SMART 'Percentage Used'",
                     cfg_.disk_dir.c_str(), humanb(day).c_str(),
                     humanb(day + day / WriteBudget::kBurstDiv).c_str(), five_years / 1e12, rating);
        }
        if (disk_.enabled() && cfg_.ckpt_bytes > 0 && cfg_.disk_ckpt_slots > 0 &&
            ck_disk_.open(cfg_.disk_dir, "kv-snapshots", cfg_.ckpt_bytes,
                          cfg_.ckpt_bytes * cfg_.disk_ckpt_slots) != RAD_OK) {
            RAD_WARN("kv tiers: no snapshot file on disk; a snapshot the full store gives up is "
                     "dropped, and a conversation on disk resumes from one still in host memory");
        }
    } else if (cfg_.disk_cap_bytes > 0 && !host_on()) {
        RAD_WARN("kv tiers: --prefix-cache-spill needs the host tier (--prefix-cache-mib); it is off");
        cfg_.disk_cap_bytes = 0;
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
        if (disk_on()) {
            std::snprintf(buf, sizeof buf,
                          "\nkv tiers: an entry the full host tier gives up moves to disk under %s "
                          "(%s, %lld tokens of context, %s), and keeps its copy when read back; a full "
                          "disk tier drops its least recently used entries",
                          cfg_.disk_dir.c_str(), humanb(disk_.cap_bytes()).c_str(),
                          (long long)(disk_.capacity() * cfg_.block_tokens),
                          disk_.direct() ? "O_DIRECT" : "through the page cache");
            report_ += buf;
            std::snprintf(buf, sizeof buf,
                          "\nkv tiers: only an entry whose conversation came back %lld time(s) "
                          "after a pause of at least %llds (--prefix-cache-spill-resumes, "
                          "--prefix-cache-spill-resume-secs), in a chain of at least %lld tokens "
                          "(--prefix-cache-spill-min-tokens), goes to disk; the disk tier writes "
                          "at most %s a day (both files, --prefix-cache-spill-max-gb-per-day), and "
                          "past that an entry the full host tier gives up is dropped. Mind the "
                          "drive's rated endurance (TBW)",
                          (long long)cfg_.disk_min_resumes,
                          (long long)(cfg_.disk_resume_ns / 1000000000ull),
                          (long long)cfg_.disk_min_tokens,
                          humanb(cfg_.disk_write_per_day).c_str());
            report_ += buf;
            if (ck_disk_.enabled()) {
                std::snprintf(buf, sizeof buf,
                              "\nkv tiers: a snapshot the full store gives up moves to disk -- %lld "
                              "slot(s), %s",
                              (long long)ck_disk_.capacity(), humanb(ck_disk_.cap_bytes()).c_str());
                report_ += buf;
            }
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
    host_lru_.clear();
    disk_lru_.clear();
    clean_lru_.clear();
    ghosts_.clear();
    ghost_q_.clear();
    demoting_ = 0;
    wb_q_.clear();
    clean_q_.clear();
    room_.clear();
    wb_stuck_ = false;
    arena_.close();
    disk_.close();
    ck_disk_.close();
    cfg_ = Config{};
    report_.clear();
}

std::string IdleTiers::report() const { return report_; }

void IdleTiers::unlist(Rec& r) {
    if (!r.listed) return;
    lru_of(r).erase(r.it);
    r.listed = false;
}

/* A use: stamps the record and moves a listed one to the back of its list. */
void IdleTiers::touch(const BlockHash& key, Rec& r, uint64_t now_ns) {
    r.used_ns = now_ns;
    if (r.listed) {
        unlist(r);
        relist(key, r);
    }
}

/* Off-device records, and clean device records whose host copy a disk tier could take. Other
 * device records are ordered by the prefix cache's LRU (see the one-record rule in the header). */
void IdleTiers::relist(const BlockHash& key, Rec& r) {
    if (r.pending || r.listed) return;
    /* A clean copy is a victim only when it may go to disk: dropping it would only ask for
     * another copy, as with no disk tier. */
    if (r.tier == KVTier::Device &&
        (r.host_slot < 0 || (r.disk_slot < 0 && !disk_eligible(r))))
        return;
    HostLru& l = lru_of(r);
    r.it = l.emplace_hint(l.end(), LruKey{ r.used_ns, r.depth }, key);
    r.listed = true;
}

bool IdleTiers::wants_copy(const Rec& r) const {
    if (r.pending || r.doomed) return false;
    return host_on() && r.tier == KVTier::Device && r.host_slot < 0 && r.disk_slot < 0 &&
           !r.blocks.empty();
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

void IdleTiers::free_disk(Rec& r) {
    disk_.free(r.disk_slot);
    r.disk_slot = -1;
}

void IdleTiers::ghost(const BlockHash& key, const Rec& r) {
    if (!disk_on()) return;
    auto [g, fresh] = ghosts_.emplace(key, Ghost{ r.span, r.seen_ns, r.resumes });
    if (!fresh) {
        g->second.span = std::max(g->second.span, r.span);
        g->second.seen_ns = std::max(g->second.seen_ns, r.seen_ns);
        g->second.resumes = std::max(g->second.resumes, r.resumes);
        return;
    }
    ghost_q_.push_back(key);
    while ((int64_t)ghost_q_.size() > disk_.capacity()) {
        ghosts_.erase(ghost_q_.front());
        ghost_q_.pop_front();
    }
}

void IdleTiers::lose(std::unordered_map<BlockHash, Rec, BlockHashHash>::iterator it) {
    const BlockHash key = it->first;
    ghost(key, it->second);
    unlist(it->second);
    free_host(it->second);
    free_disk(it->second);
    recs_.erase(it);
    drop_rooted(key);
    if (on_drop_) on_drop_(key);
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
    if (!r.pending && r.tier == KVTier::Device && r.blocks.empty() && r.host_slot < 0 &&
        r.disk_slot < 0)
        recs_.erase(it);
}

/* ------------------------------------------------------------------ the cache's notices */

void IdleTiers::note_used(const BlockHash& key, const std::vector<int32_t>& blocks, uint64_t now_ns,
                          int64_t depth, int64_t chain_blocks) {
    if (!host_on()) return;
    std::lock_guard lk(mu_);
    Rec& r = recs_[key];
    if (r.tier == KVTier::Device && !r.pending) r.blocks = blocks;
    r.span = std::max({ r.span, depth + 1, chain_blocks });
    if (!ghosts_.empty()) {
        auto g = ghosts_.find(key);
        if (g != ghosts_.end()) {
            r.span = std::max(r.span, g->second.span);
            r.seen_ns = std::max(r.seen_ns, g->second.seen_ns);
            r.resumes = std::max(r.resumes, g->second.resumes);
            ghosts_.erase(g);
        }
    }
    /* Before touch, which files a host record under it. */
    r.depth = depth;
    seen(key, r, now_ns);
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
        if (it == recs_.end()) continue;
        Rec& r = it->second;
        touch(keys[i], r, now_ns);
        r.span = std::max(r.span, n);
        seen(keys[i], r, now_ns);
    }
}

void IdleTiers::seen(const BlockHash& key, Rec& r, uint64_t now_ns) {
    if (r.seen_ns && now_ns >= r.seen_ns + cfg_.disk_resume_ns && r.resumes < INT32_MAX) {
        ++r.resumes;
        if (r.resumes == cfg_.disk_min_resumes) relist(key, r);   /* a clean copy may become a victim */
    }
    r.seen_ns = std::max(r.seen_ns, now_ns);
}

bool IdleTiers::resumed(const BlockHash& key) const {
    std::lock_guard lk(mu_);
    auto it = recs_.find(key);
    return it != recs_.end() && it->second.resumes >= cfg_.disk_min_resumes;
}

void IdleTiers::rebound(const BlockHash& key, const std::vector<int32_t>& blocks, uint64_t now_ns,
                        int64_t depth) {
    if (!host_on()) return;
    std::lock_guard lk(mu_);
    Rec& r = recs_[key];
    if (r.pending) return;
    unlist(r);
    free_host(r);
    free_disk(r);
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
    s.disk_bytes = disk_.used_slots() * cfg_.entry_bytes;
    s.disk_written_bytes = budget_.written();
    s.disk_write_per_day = budget_.per_day();
    s.disk_write_left = budget_.left(rad_mono_ns());
    return s;
}

/* A chain whose first block has gone can never be hit (see roots_). Called wherever an entry goes
 * for good: forget(), and the sites here that drop an off-device entry and tell the cache. */
void IdleTiers::drop_rooted(const BlockHash& key) {
    auto ro = roots_.find(key);
    if (ro == roots_.end()) return;
    const std::vector<uint64_t> ids = ro->second;       /* drop_session rewrites the list */
    for (uint64_t id : ids) drop_session(id);
}

void IdleTiers::forget(const BlockHash& key) {
    std::lock_guard lk(mu_);
    drop_rooted(key);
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
    free_disk(r);
    ghost(key, r);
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
    /* Victims in value order across the host-only and clean lists: two cursors, the lesser
     * head first. */
    auto hv = host_lru_.begin();
    auto cv = clean_lru_.begin();
    const auto host_first = [&] {
        return hv != host_lru_.end() && (cv == clean_lru_.end() || !less(cv->first, hv->first));
    };
    /* Entries on their way to disk are off the list but give their slots back when the write
     * lands. Each one is room a refused copy can wait for: without counting them, a host tier
     * whose victims are all still being written would hold back every copy of a conversation
     * VRAM is about to give up, and it would reach neither host memory nor disk. */
    int64_t landing = demoting_;
    /* With a disk tier a host entry that makes room moves down rather than going, so a copy may
     * displace one worth more than itself: host memory keeps what VRAM gave up last, and the
     * disk keeps the rest (plan() still drops none worth more than the copy). A conversation a
     * request is reading back is not displaced (may_move_down). */
    for (const auto& kv : by_value) {
        const LruKey* victim = host_first() ? &hv->first
                             : cv != clean_lru_.end() ? &cv->first : nullptr;
        if (victim && (less(*victim, kv.first) || may_move_down(*victim))) {
            room_.push_back(kv.first);
            keep.insert(kv.second);
            if (host_first()) ++hv; else ++cv;
        } else if (landing > 0) {
            room_.push_back(kv.first);
            keep.insert(kv.second);
            --landing;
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
    return !r.pending && !r.doomed && r.tier == KVTier::Device &&
           (r.host_slot >= 0 || r.disk_slot >= 0);
}

void IdleTiers::drop_commit(const BlockHash& key) {
    std::lock_guard lk(mu_);
    auto it = recs_.find(key);
    if (it == recs_.end()) return;
    Rec& r = it->second;
    if (r.tier != KVTier::Device) return;
    /* Off the clean list before the tier changes, since the tier names the list. */
    unlist(r);
    r.tier = r.host_slot >= 0 ? KVTier::Host : KVTier::Disk;
    ++stats_.dropped;
    wb_stuck_ = false;       /* a host record is what a capacity drop takes */
    relist(key, r);
}

/* ------------------------------------------------------------------ capacity and expiry */

void IdleTiers::plan(int budget, std::vector<TierJob>* out) {
    if (!host_on() || budget <= 0) return;
    std::lock_guard lk(mu_);
    /* Give up one entry's host slot for each copy refused, least valuable first, and only one
     * worth less than the copy it makes room for (room_ most valuable first, the list least
     * valuable first, so the first pair that fails ends the plan). Looping until the arena has
     * room would empty the tier, since a queued job frees its slot only when the engine reports
     * it; for the same reason the copies a write to disk still out will make room for are not
     * asked for again. room_ is sorted here: plan_writeback adds in value order, plan_fetch at the
     * top. */
    const LruOrder less;
    std::sort(room_.begin(), room_.end(), [&less](const LruKey& a, const LruKey& b) { return less(b, a); });
    const int64_t want = std::min<int64_t>((int64_t)room_.size() - demoting_, budget);
    for (int64_t k = 0; k < want;) {
        HostLru* l = least_list();
        if (!l) break;
        const bool worth_less = less(l->begin()->first, room_[(size_t)k]);
        if (!worth_less && !may_move_down(l->begin()->first)) break;
        auto ri = recs_.find(l->begin()->second);
        if (ri == recs_.end()) { l->erase(l->begin()); continue; }
        Rec& r = ri->second;
        /* Already on disk from an earlier trip: it leaves host memory without a write. */
        if (r.disk_slot >= 0) {
            keep_down(ri);
            ++k;
            continue;
        }
        /* Down to disk when it has a slot for an entry worth this much, else dropped, and only
         * one worth less than the copy is dropped. A clean entry's copy is never dropped: its
         * entry, still in VRAM, would only ask for another. */
        const bool worthy = disk_worthy(r);
        const int32_t disk_slot = worthy ? disk_slot_for(LruKey{ r.used_ns, r.depth }) : -1;
        if (disk_slot < 0 && (!worth_less || r.tier == KVTier::Device)) break;
        if (disk_on() && !worthy) ++stats_.cold_drops;
        plan_down(ri, disk_slot, out);
        ++k;
    }
    room_.clear();
}

void IdleTiers::plan_reserve(int budget, std::vector<TierJob>* out) {
    if (!disk_on() || budget <= 0) return;
    std::lock_guard lk(mu_);
    const int64_t want = std::max<int64_t>(1, arena_.capacity() / kReserveDiv);
    /* Moves still out free their slots when they land; counting them keeps a plan per tick from
     * moving the same shortfall down again. */
    int64_t free = arena_.capacity() - arena_.used_slots() + demoting_;
    for (int k = 0; free < want && k < budget;) {
        HostLru* l = least_list();
        if (!l) break;
        const LruKey v = l->begin()->first;
        if (fetch_ns_ != 0 && v.used_ns >= fetch_ns_) break;
        auto ri = recs_.find(l->begin()->second);
        if (ri == recs_.end()) { l->erase(l->begin()); continue; }
        Rec& r = ri->second;
        if (r.disk_slot >= 0) {
            keep_down(ri);
            ++free;
            ++k;
            continue;
        }
        /* An entry not worth a write is dropped here as the next copy would drop it. A clean
         * copy is not: dropping it would drop its VRAM entry too. */
        if (!disk_worthy(r)) {
            if (r.tier == KVTier::Device) break;
            ++stats_.cold_drops;
            plan_down(ri, -1, out);
            ++free;
            ++k;
            continue;
        }
        const int32_t disk_slot = disk_slot_for(v);
        if (disk_slot < 0) break;
        plan_down(ri, disk_slot, out);
        ++free;
        ++k;
    }
}

bool IdleTiers::disk_worthy(const Rec& r) {
    if (!disk_eligible(r)) return false;
    if (cfg_.disk_min_tokens <= 0 || cfg_.block_tokens <= 0) return true;
    const int64_t left = budget_.left(rad_mono_ns());
    if (left <= 0) return false;
    const double need = (double)cfg_.disk_min_tokens * (double)budget_.burst() / (double)left;
    return (double)(r.span * cfg_.block_tokens) >= need;
}

void IdleTiers::keep_down(std::unordered_map<BlockHash, Rec, BlockHashHash>::iterator ri) {
    Rec& r = ri->second;
    unlist(r);
    free_host(r);
    if (r.tier == KVTier::Host) r.tier = KVTier::Disk;
    ++stats_.disk_kept;
    relist(ri->first, r);
}

void IdleTiers::plan_down(std::unordered_map<BlockHash, Rec, BlockHashHash>::iterator ri,
                          int32_t disk_slot, std::vector<TierJob>* out) {
    Rec& r = ri->second;
    TierJob j;
    j.key = ri->first;
    j.host_slot = r.host_slot;
    j.bytes = cfg_.entry_bytes;
    j.disk_slot = disk_slot;
    j.kind = j.disk_slot >= 0 ? TierJob::Kind::ToDisk : TierJob::Kind::DropHost;
    if (j.disk_slot >= 0) ++demoting_;
    unlist(r);
    r.pending = true;
    out->push_back(std::move(j));
}

IdleTiers::HostLru* IdleTiers::least_list() {
    const LruOrder less;
    if (host_lru_.empty()) return clean_lru_.empty() ? nullptr : &clean_lru_;
    if (clean_lru_.empty()) return &host_lru_;
    return less(clean_lru_.begin()->first, host_lru_.begin()->first) ? &clean_lru_ : &host_lru_;
}

int32_t IdleTiers::disk_slot_for(const LruKey& v) {
    /* A spent write budget makes no room: dropping a disk entry for a write that cannot happen
     * would lose both. */
    if (!disk_.can_write()) return -1;
    int32_t s = disk_.alloc();
    if (s >= 0) return s;
    /* Full: the least valuable disk entry makes room, if it is worth less than the newcomer. A
     * pending one is on no list, so every listed one can go now. */
    const LruOrder less;
    while (s < 0 && !disk_lru_.empty() && less(disk_lru_.begin()->first, v)) {
        auto ri = recs_.find(disk_lru_.begin()->second);
        if (ri == recs_.end()) { disk_lru_.erase(disk_lru_.begin()); continue; }
        ++stats_.disk_drops;
        lose(ri);
        s = disk_.alloc();
    }
    return s;
}

int64_t IdleTiers::plan_fetch(const BlockHash* keys, int64_t n, uint64_t now_ns,
                              std::vector<TierJob>* out) {
    if (!disk_on() || !keys || n <= 0) return 0;
    std::lock_guard lk(mu_);
    fetch_ns_ = std::max(fetch_ns_, now_ns);
    int64_t left = 0;
    bool room_asked = false;
    for (int64_t i = 0; i < n; ++i) {
        auto it = recs_.find(keys[i]);
        if (it == recs_.end()) continue;
        Rec& r = it->second;
        if (r.pending || r.doomed || r.tier != KVTier::Disk) continue;
        const int32_t slot = arena_.alloc();
        if (slot < 0) {
            /* Ask for the rest at once, as a copy used at `now_ns`: anything idle in host memory is
             * worth less than a conversation a request is waiting for. The deepest depth, so the
             * caller's own chain, stamped `now_ns` too (Engine::fetch_disk), is never the room. */
            if (!room_asked) {
                for (int64_t k = i; k < n; ++k) room_.push_back(LruKey{ now_ns, INT64_MAX });
                room_asked = true;
            }
            ++left;
            continue;
        }
        TierJob j;
        j.kind = TierJob::Kind::FromDisk;
        j.key = keys[i];
        j.host_slot = slot;
        j.disk_slot = r.disk_slot;
        j.bytes = cfg_.entry_bytes;
        unlist(r);
        r.pending = true;
        out->push_back(std::move(j));
    }
    return left;
}

int64_t IdleTiers::demoting() const {
    std::lock_guard lk(mu_);
    return demoting_;
}

int64_t IdleTiers::disk_entries() const {
    std::lock_guard lk(mu_);
    return disk_.used_slots();
}

void IdleTiers::expired(uint64_t cutoff_ns, size_t max, std::vector<BlockHash>* out) const {
    std::lock_guard lk(mu_);
    /* The lists hold no pending record (relist), so every key here can go now. */
    for (const HostLru* l : { &host_lru_, &disk_lru_ })
        for (auto it = l->begin();
             it != l->end() && it->first.used_ns < cutoff_ns && out->size() < max; ++it)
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
    if (job.kind == TierJob::Kind::ToDisk && demoting_ > 0) --demoting_;
    /* An unstarted promotion is not a failure: nothing was tried. */
    if (!ok && (job.kind != TierJob::Kind::ToDevice || job.started)) ++stats_.failures;

    /* A record forgotten mid-transfer is finished off here, before the per-kind handling. */
    if (r.doomed) {
        /* The job's slot may or may not be the record's: a write-back's slot belongs to the job
         * until it reports. Free each distinct slot once. */
        if (job.host_slot >= 0 && job.host_slot != r.host_slot) give_slot(job.host_slot);
        if (job.disk_slot >= 0 && job.disk_slot != r.disk_slot) disk_.free(job.disk_slot);
        free_host(r);
        free_disk(r);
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
                relist(job.key, r);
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
            free_disk(r);
            recs_.erase(it);
            drop_rooted(job.key);
            if (on_drop_) on_drop_(job.key);
            return;

        case TierJob::Kind::DropHost:
            ++stats_.host_drops;
            lose(it);
            return;

        case TierJob::Kind::ToDisk:
            if (ok) {
                /* Off host memory from here: the host slot goes back to the copies waiting for
                 * it. A clean entry stays in VRAM with its copy on disk. */
                free_host(r);
                if (r.tier != KVTier::Device) r.tier = KVTier::Disk;
                r.disk_slot = job.disk_slot;
                ++stats_.to_disk;
                relist(job.key, r);
                return;
            }
            disk_.free(job.disk_slot);
            /* A clean entry keeps its host copy. */
            if (r.tier == KVTier::Device) { relist(job.key, r); return; }
            /* The write failed: the entry was leaving host memory anyway, so it is dropped. */
            ++stats_.host_drops;
            lose(it);
            return;

        case TierJob::Kind::FromDisk:
            if (ok) {
                /* The disk copy stays (Rec::disk_slot): leaving host memory again costs no
                 * write. The restore that follows keeps the host copy. */
                r.tier = KVTier::Host;
                r.host_slot = job.host_slot;
                if (now_ns) r.used_ns = now_ns;
                ++stats_.from_disk;
                relist(job.key, r);
                return;
            }
            /* A failed or mismatched read: the disk copy is not trusted and the entry is computed
             * again. */
            give_slot(job.host_slot);
            lose(it);
            return;
    }
}


/* ------------------------------------------------------------------ the session view */

/* Two chains are the same conversation when one is a prefix of the other: blocks are content
 * addressed, so turn N's chain is turn N-1's plus more. */
static bool chain_extends(const std::vector<BlockHash>& shorter,
                          const std::vector<BlockHash>& longer) {
    if (shorter.size() > longer.size()) return false;
    for (size_t i = 0; i < shorter.size(); ++i) if (shorter[i] != longer[i]) return false;
    return true;
}

void IdleTiers::note_session(uint64_t id, const std::vector<BlockHash>& chain, int64_t n_tokens,
                             uint64_t now_ns, const std::string& label) {
    if (chain.empty()) return;
    std::lock_guard lk(mu_);

    /* A session is a leaf of the prefix trie. Each turn arrives under a new request id, so the
     * candidates are the sessions sharing this root (a handful at most):
     *
     *   - a chain this one extends is no longer a leaf and is absorbed;
     *   - a chain that extends this one means this is not a leaf either (a preempted request
     *     republishing shorter). Several conversations may extend it, so the most recent one is
     *     touched and no row is added. */
    uint64_t first_seen = 0;
    /* A label persists across later turns that send none. */
    std::string kept_label = label;
    bool absorbed = false;
    std::vector<uint64_t>& at_root = roots_[chain[0]];
    for (size_t i = 0; i < at_root.size();) {
        auto it = sessions_.find(at_root[i]);
        if (it == sessions_.end()) { at_root.erase(at_root.begin() + (long)i); continue; }
        if (!chain_extends(it->second.chain, chain)) { ++i; continue; }
        if (first_seen == 0 || it->second.first_seen_ns < first_seen)
            first_seen = it->second.first_seen_ns;
        if (kept_label.empty()) kept_label = it->second.label;
        sessions_.erase(it);
        at_root.erase(at_root.begin() + (long)i);
        absorbed = true;
    }

    if (!absorbed) {
        Session* newest = nullptr;
        for (uint64_t sid : at_root) {
            auto it = sessions_.find(sid);
            if (it == sessions_.end() || !chain_extends(chain, it->second.chain)) continue;
            if (!newest || it->second.last_used_ns > newest->last_used_ns) newest = &it->second;
        }
        if (newest) {
            newest->last_used_ns = now_ns;
            if (!label.empty()) newest->label = label;
            return;
        }
    }

    Session& s = sessions_[id];
    s.last_used_ns = now_ns;
    s.n_tokens = n_tokens;
    s.first_seen_ns = first_seen ? first_seen : now_ns;
    s.chain = chain;
    s.label = std::move(kept_label);
    at_root.push_back(id);
}

void IdleTiers::drop_session(uint64_t id) {
    auto it = sessions_.find(id);
    if (it == sessions_.end()) return;
    if (!it->second.chain.empty()) {
        auto ri = roots_.find(it->second.chain[0]);
        if (ri != roots_.end()) {
            std::vector<uint64_t>& v = ri->second;
            v.erase(std::remove(v.begin(), v.end(), id), v.end());
            if (v.empty()) roots_.erase(ri);
        }
    }
    sessions_.erase(it);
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

    std::vector<SessionInfo> out;
    {
        Slice lk(mu_);
        out.reserve(sessions_.size());
        for (const auto& kv : sessions_) {
            SessionInfo si;
            si.id = kv.first;
            si.model = model_;
            si.n_tokens = kv.second.n_tokens;
            si.first_seen_ns = kv.second.first_seen_ns;
            si.label = kv.second.label;
            si.last_used_ns = kv.second.last_used_ns;
            si.bytes = (int64_t)kv.second.chain.size() * cfg_.entry_bytes;
            out.push_back(std::move(si));
        }
    }
    /* Distinct snapshots reached by the walk, for Occupancy. The store itself is the engine's and
     * is not read from this thread. One per checkpoint interval, so the set stays small. */
    std::unordered_set<BlockHash, BlockHashHash> host_snaps;
    size_t kept = 0;
    for (size_t k = 0; k < out.size(); ++k) {
        SessionInfo& si = out[k];
        /* The histogram is computed, never stored, since blocks move a few at a time. The session
         * is looked up again each slice: in between it may have been absorbed or dropped, and a
         * row that is gone is left out. */
        bool gone = false;
        for (size_t at = 0;;) {
            Slice lk(mu_);
            const auto it = sessions_.find(si.id);
            if (it == sessions_.end()) { gone = true; break; }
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
                    case KVTier::Disk:   ++si.on_disk;   break;
                }
                /* The view counts snapshots in host memory, whatever tier the blocks are on. */
                if (rr.ck_slot >= 0) {
                    ++si.snapshots;
                    if (occ) host_snaps.insert(h);
                    if (rr.ck_pos > si.resume_tokens) si.resume_tokens = rr.ck_pos;
                }
            }
            if (at >= chain.size()) break;
        }
        if (gone) continue;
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
        occ->disk_bytes = disk_.used_slots() * cfg_.entry_bytes +
                          ck_disk_.used_slots() * ck_disk_.slot_bytes();
        occ->disk_cap_bytes = disk_.cap_bytes() + ck_disk_.cap_bytes();
    }
    return out;
}
}  /* namespace rad */
