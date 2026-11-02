#include "runtime/kvcompact.h"

#include "rad_internal.h"

#include <algorithm>
#include <climits>

namespace rad {

/* One range copies one workgroup's worth (aql_copy_ranges); a long fragment is cut into pieces of
 * this many bytes so no workgroup carries a whole large page alone. */
static constexpr int64_t kCompactPiece = 16 << 10;

int64_t kv_compact_ranges(const KVManager& kv, const std::vector<int32_t>& entry_groups,
                          int64_t max_entries) {
    int64_t per = 0;
    for (int32_t g : entry_groups) {
        const KVGroupPlan* p = kv.plan(g);
        if (!p || !p->paged()) return 0;
        if (p->zero) continue;
        const int64_t frag = p->layer_bytes_per_block();
        if (frag <= 0 || frag % 4 != 0) return 0;
        per += p->n_layers * ((frag + kCompactPiece - 1) / kCompactPiece);
    }
    return per * std::max<int64_t>(0, max_entries);
}

int kv_compact_copy(const KVManager& kv, const std::vector<PrefixCache::BlockMove>& moves,
                    RadCopyRange* ranges, int64_t cap, RadStream s) {
    if (moves.empty()) return RAD_OK;
    if (!ranges || cap <= 0) return RAD_E_INVAL;
    int64_t need = 0;
    for (const PrefixCache::BlockMove& m : moves) {
        const KVGroupPlan* p = kv.plan(m.group);
        if (!p || !p->paged()) return RAD_E_STATE;
        if (p->zero || !p->base) continue;            /* this rank keeps no shard of it */
        const int64_t frag = p->layer_bytes_per_block();
        if (frag <= 0 || frag % 4 != 0) return RAD_E_UNSUPPORTED;
        /* Both ids below this rank's live mark: one above it is lent to the expert slab, and a
         * copy into it would overwrite weights in use (TierExec::blocks_backed's rule). */
        const int64_t live = kv.live_blocks(m.group);
        if (m.from < 0 || m.to < 0 || m.from >= live || m.to >= live) return RAD_E_STATE;
        need += p->n_layers * ((frag + kCompactPiece - 1) / kCompactPiece);
    }
    /* A group's copy is at most the whole pass, so one bound covers every launch's count. */
    if (need > cap || need > INT_MAX) return RAD_E_FULL;
    /* Groups in the order they first appear, one copy each over its own pool. */
    int64_t used = 0;
    std::vector<int32_t> done;
    for (const PrefixCache::BlockMove& first : moves) {
        const int32_t g = first.group;
        if (std::find(done.begin(), done.end(), g) != done.end()) continue;
        done.push_back(g);
        const KVGroupPlan* p = kv.plan(g);
        if (p->zero || !p->base) continue;
        const int64_t frag = p->layer_bytes_per_block(), stride = p->layer_stride();
        const int64_t at = used;
        for (const PrefixCache::BlockMove& m : moves) {
            if (m.group != g) continue;
            for (int64_t l = 0; l < p->n_layers; ++l)
                for (int64_t o = 0; o < frag; o += kCompactPiece) {
                    RadCopyRange& r = ranges[used++];
                    r.src = l * stride + (int64_t)m.from * frag + o;
                    r.dst = l * stride + (int64_t)m.to * frag + o;
                    r.bytes = std::min<int64_t>(kCompactPiece, frag - o);
                }
        }
        RAD_TRY(rad_memcpy_ranges_async(p->base, p->base, 0, ranges + at, (int)(used - at), s));
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ the pass */

KvCompact::~KvCompact() {
    for (RankBuf& b : buf_) {
        if (b.ranges) rad_dev_free(b.ranges, RAD_MEM_HOST_PINNED);
        if (b.ev) rad_event_destroy(b.ev);
    }
}

int KvCompact::init(std::vector<Rank> ranks, const std::vector<int32_t>& entry_groups,
                    int64_t pass_bytes, std::string* why) {
    ranks_ = std::move(ranks);
    buf_.clear();
    if (ranks_.empty() || entry_groups.empty()) {
        if (why) *why = "no rank or no cached group";
        return RAD_OK;
    }
    /* A rank's entry is the pages it carves, and ranks differ: heads divide unevenly, and a rank
     * may keep no shard of a group at all. The pass is sized by the largest, so that no rank copies
     * more than `pass_bytes`. */
    int64_t entry = 1;
    for (const Rank& r : ranks_) {
        int64_t e = 0;
        for (int32_t g : entry_groups)
            if (const KVGroupPlan* p = r.kv->plan(g)) e += p->zero ? 0 : p->bytes_per_block;
        entry = std::max(entry, e);
    }
    max_entries = std::min<int64_t>(4096, std::max<int64_t>(16, pass_bytes / entry));
    buf_.resize(ranks_.size());
    for (size_t i = 0; i < ranks_.size(); ++i) {
        buf_[i].cap = kv_compact_ranges(*ranks_[i].kv, entry_groups, max_entries);
        if (buf_[i].cap <= 0) {
            if (why) *why = "a cached group's page is not a whole number of words";
            return RAD_OK;
        }
    }
    for (size_t i = 0; i < ranks_.size(); ++i) {
        RAD_TRY(rad_dev_set(ranks_[i].device));
        RankBuf& b = buf_[i];
        b.ranges = (RadCopyRange*)rad_dev_alloc(b.cap * (int64_t)sizeof(RadCopyRange),
                                                RAD_MEM_HOST_PINNED);
        if (!b.ranges || rad_event_create(&b.ev) != RAD_OK) {
            (void)rad_dev_set(ranks_[0].device);
            if (why)
                *why = "no pinned memory (" + humanb(b.cap * (int64_t)sizeof(RadCopyRange)) +
                       ") or event for rank " + std::to_string(i) + "'s range list";
            return RAD_OK;
        }
    }
    RAD_TRY(rad_dev_set(ranks_[0].device));
    return RAD_OK;
}

int KvCompact::pass(PrefixCache& pc, int64_t* moved) {
    *moved = 0;
    if (out) return RAD_E_STATE;
    pc.plan_compaction(max_entries, &moves_);
    if (moves_.empty()) return RAD_OK;
    /* Every rank's copies are queued before the cache takes the new ids. */
    int st = RAD_OK;
    for (size_t i = 0; i < ranks_.size() && st == RAD_OK; ++i) {
        RankBuf& b = buf_[i];
        if ((st = rad_dev_set(ranks_[i].device)) != RAD_OK) break;
        st = kv_compact_copy(*ranks_[i].kv, moves_, b.ranges, b.cap, ranks_[i].compute);
        if (st == RAD_OK) st = rad_event_record(b.ev, ranks_[i].compute);
    }
    if (st != RAD_OK) {
        /* The entries keep their old blocks. A copy some rank queued into the new ones must have
         * run before they are free to be lent, so this failure path waits for it on the host. The
         * lists stay allocated until ~KvCompact. */
        for (Rank& r : ranks_)
            if (rad_dev_set(r.device) == RAD_OK) (void)rad_stream_sync(r.compute);
        (void)rad_dev_set(ranks_[0].device);
        pc.abort_compaction(moves_);
        moves_.clear();
        return st;
    }
    (void)rad_dev_set(ranks_[0].device);
    pc.commit_compaction(moves_);
    out = true;
    *moved = (int64_t)moves_.size();
    blocks += *moved;
    ++passes;
    return RAD_OK;
}

KvCompact::Settled KvCompact::settle(const std::vector<int>& queries) {
    bool failed = false;
    for (int q : queries) {
        if (q == 0) return Settled::Running;
        if (q < 0) failed = true;
    }
    return failed ? Settled::Failed : Settled::Done;
}

KvCompact::Settled KvCompact::poll() const {
    std::vector<int> q(ranks_.size(), RAD_E_DEVICE);
    for (size_t i = 0; i < ranks_.size(); ++i)
        if (rad_dev_set(ranks_[i].device) == RAD_OK) q[i] = rad_event_query(buf_[i].ev);
    (void)rad_dev_set(ranks_[0].device);
    return settle(q);
}

void KvCompact::release() {
    for (const PrefixCache::BlockMove& m : moves_) ranks_[0].kv->release_block(m.group, m.from);
    moves_.clear();
    out = false;
}

void KvCompact::fail(PrefixCache& pc) {
    /* An error from an event says nothing about which copies ran. Waiting for every stream says
     * whether they all have; if one cannot be waited for, a late copy could still write the blocks
     * it was given, and they stay reserved. */
    bool drained = true;
    for (Rank& r : ranks_)
        drained = rad_dev_set(r.device) == RAD_OK && rad_stream_sync(r.compute) == RAD_OK && drained;
    (void)rad_dev_set(ranks_[0].device);
    pc.revert_compaction(moves_, drained);
    moves_.clear();
    out = false;
}

}  /* namespace rad */
