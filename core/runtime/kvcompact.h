/* kvcompact.h -- RADIANCE_KV_COMPACT: the copies of a pass, and the pass.
 *
 * The KV loan stops at the highest held block and the allocator hands out the lowest free one, so
 * a conversation published at a load peak keeps its high blocks after the peak. Without a host
 * tier only pressure or the TTL takes it out of VRAM, and every free block below it stays out of
 * the expert slab meanwhile. PrefixCache::plan_compaction picks cache-only entries off the top and
 * reserves lower blocks for them; Engine::compact_tick decides when, and KvCompact runs the pass.
 * kv_compact_copy moves the bytes, on one rank: every planned block, in every layer of its group,
 * from its old id to its new one, as one ranged copy per group (rad_memcpy_ranges_async, the
 * kernel the block-table upload uses) on the rank's compute stream.
 *
 * The compute stream is the order. Every step that read the old blocks is ahead of the copy and
 * every write by the old blocks' next owners comes after it; without a host tier no other stream
 * reads a cache-only block. The one other writer is the expert slab's, on the mover's stream once
 * a block is lent, so the old blocks go back only after every rank's copy has run.
 *
 * Here rather than in core/mem, which has no stream (the split of KVManager and BlockCopy, and of
 * IdleTiers and TierExec).
 */
#pragma once
#include "device/device.h"
#include "mem/kv.h"
#include "mem/prefix.h"

#include <cstdint>
#include <string>
#include <vector>

namespace rad {

/* The ranges one pass of up to `max_entries` entries over `entry_groups` takes on this rank, for
 * sizing the pinned list kv_compact_copy fills. 0 when the ranged copy cannot move these groups:
 * a page that is not a whole number of four-byte words, or a group that is not paged. */
int64_t kv_compact_ranges(const KVManager& kv, const std::vector<int32_t>& entry_groups,
                          int64_t max_entries);

/* Queues the copies of `moves` on `s`. `ranges` is pinned host memory of `cap` entries the copy
 * reads when it runs, so the caller refills it only after the stream has passed the copy. Checked
 * whole before anything is queued: RAD_E_FULL when the list is too short, RAD_E_STATE when an id
 * is past this rank's live mark (lent to the expert slab, whose weights a copy would overwrite),
 * and nothing is queued either way. */
int     kv_compact_copy(const KVManager& kv, const std::vector<PrefixCache::BlockMove>& moves,
                        RadCopyRange* ranges, int64_t cap, RadStream s);

/* A pass across the ranks: plan, queue on every rank's compute stream, commit; then, once every
 * rank's copies have run, give the old blocks back. One pass is out at a time. The engine's step
 * thread calls everything here with the rank threads parked and (except poll) the scheduler's
 * lock held, as for the rest of the tier work; the copies are queued from that thread because the
 * compute stream's order is what makes them safe. */
struct KvCompact {
    struct Rank {
        KVManager* kv = nullptr;        /* this rank's plan of the cached groups; rank 0's is the one that counts */
        RadStream  compute = nullptr;   /* its step stream */
        int        device = 0;
    };
    KvCompact() = default;
    KvCompact(const KvCompact&) = delete;
    KvCompact& operator=(const KvCompact&) = delete;
    ~KvCompact();

    /* Sizes a pass and takes each rank's pinned range list and event. A pass moves up to
     * `pass_bytes` of entries on the rank whose entry is largest (a rank that keeps no shard of a
     * group, rad_kv_group_zero, has a smaller one), 16 to 4096 entries. Returns RAD_OK with
     * `*why` set to a reason when nothing can be compacted (a page that is not a whole number of
     * four-byte words, no pinned memory), and nothing is taken then. */
    int init(std::vector<Rank> ranks, const std::vector<int32_t>& entry_groups, int64_t pass_bytes,
             std::string* why);

    /* A pass: plans up to max_entries cache-only entries (PrefixCache::plan_compaction), queues
     * their copies on every rank and commits, so the cache names the new blocks and the old ones
     * stay parked. `*moved` is the blocks moved: 0 when nothing is worth moving, and then nothing
     * was queued. RAD_E_STATE while a pass is out. When queueing fails the plan is aborted, the
     * entries keep their blocks, and a copy some rank had already queued is waited for on the host
     * before its destination is given back; the error is returned. */
    int pass(PrefixCache& pc, int64_t* moved);

    /* Where the pass that is out stands: Running while any rank's copies may still be running,
     * Done once every rank's have run, Failed when one rank's event reports an error and none is
     * still running. Queries each rank's event, so it must not be called without a pass out. */
    enum class Settled { Running, Done, Failed };
    Settled poll() const;
    /* poll() from the ranks' event queries (rad_event_query): 0 running, negative an error. */
    static Settled settle(const std::vector<int>& queries);
    /* Done: the old blocks go back to the pool (rank 0's manager). */
    void release();
    /* Failed: the copies' result is unknown. Waits for every rank's stream on the host, puts the
     * entries back on the blocks they were copied from (their bytes were only read), and frees the
     * blocks copied into if every stream drained, keeps them reserved if not. The pass is over. */
    void fail(PrefixCache& pc);

    bool     out = false;          /* a pass is out: its old blocks are parked */
    int64_t  max_entries = 0;      /* entries one pass moves */
    uint64_t next_ns = 0;          /* the earliest next pass */
    int64_t  blocks = 0, passes = 0;   /* moved so far, for the log */

private:
    struct RankBuf { RadCopyRange* ranges = nullptr; RadEvent ev = nullptr; int64_t cap = 0; };
    std::vector<Rank> ranks_;
    std::vector<RankBuf> buf_;
    /* The pass out: its copies may still be running until every rank's event says so. */
    std::vector<PrefixCache::BlockMove> moves_;
};

}  /* namespace rad */
