/* tierexec.h -- executes KV tier transfers.
 *
 * core/mem/kvtier.h decides what moves and hands out TierJobs; this runs them. core/mem has no
 * stream and must not get one, because the design avoids host synchronisation on the step path
 * (spec §5.4). Same split as KVManager and BlockCopy.
 *
 * Nothing here waits on the host. Copies are enqueued and ordered by events:
 *   - a copy out waits on the transfer stream for everything the compute stream had been given
 *     when it was issued (including the step that wrote the blocks) and signals an event the
 *     engine polls between steps. The engine keeps building steps meanwhile and the scheduler
 *     lock is not held;
 *   - a restore in makes the compute stream wait for it, so the step reading the restored blocks
 *     runs after they land. Under RADIANCE_TIER_ASYNC_RESTORE it signals a ticket instead, and the
 *     request it is for is admitted once every rank's ticket has landed (TierRestores, below);
 *     the steps in between run beside it.
 *
 * Transfer shape. A paged pool is layer-major: layer l of group g owns
 * `[base + l*layer_stride, + layer_stride)` and a block in it is at
 * `block * layer_bytes_per_block()`. A logical block is thus `n_layers` fragments of a few hundred
 * bytes, too small to move one at a time. Within a layer, blocks are dense rows of a matrix, so
 * packing a set is `gather_rows` and restoring it is `scatter_rows`: one launch per (group, layer)
 * per staging batch.
 *
 * Staging layout. Device staging is `max_batch * entry_bytes`; one entry is [group][layer][fragment]
 * end to end, the replicated groups first. For a given (group, layer) the destination rows sit at
 * stride `entry_bytes` from a base in the first entry, which is `gather_rows`'s `y` pitch, so one
 * launch writes every entry's fragment in place and the host side is one strided copy per window
 * per run of consecutive arena slots.
 *
 * The host slot. Under tensor parallelism a slot holds the whole engine's entry. A group every
 * rank holds whole (rad_kv_group_replicated) is in the slot once, in one window at its front
 * that rank 0 writes and every rank reads back; the groups each rank holds a shard of follow,
 * one window per rank. slot_layout() is the one place the arithmetic lives.
 */
#pragma once
#include "device/device.h"
#include "mem/kv.h"
#include "mem/kvtier.h"
#include "plugin/registry.h"
#include "rad_core.h"
#include "sched/mem_iface.h"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace rad {

class TierExec {
public:
    ~TierExec();
    /* `groups` is PrefixCache::entry_groups(): the group of each block an entry holds, in the
     * order of the entry's `blocks` vector (a group with blocks shorter than the entry is listed
     * once per block). The staging layout is derived from them here only.
     * `max_batch` is the staging buffer in entries, `max_copy` the most entries per copy out and
     * `max_chain` the longest restore chain; the index buffers are sized from the last two. */
    int  configure(Registry* reg, KVManager* kv, IdleTiers* tiers,
                   const std::vector<int32_t>& groups, int max_batch, int64_t max_copy,
                   int64_t max_chain, bool leader, int device, int64_t slot_off,
                   RadStream shared);

    /* One shared host slot across the ranks. `[0, rep_bytes)` is the replicated window, the
     * replicated cached groups in cached-group order; rank r's own groups follow at
     * `own_off[r]`, `own_bytes[r]` wide (uneven heads and rad_kv_group_zero make these differ).
     * `entry_bytes` is the largest rank's staging entry, rep_bytes + own_bytes, which sizes()
     * takes. Checked here: a group replicated on one rank is replicated, not zero and the same
     * width on every rank, since every rank reads the one window back; a violation stops bringup
     * with the group named (RAD_E_STATE). */
    struct SlotLayout {
        int64_t slot_bytes = 0;
        int64_t rep_bytes = 0;
        int64_t entry_bytes = 0;
        std::vector<int64_t> own_off, own_bytes;
        std::vector<std::string> replicated;   /* the replicated groups' names, for the report */
    };
    static int slot_layout(const std::vector<const KVManager*>& ranks,
                           const std::vector<int32_t>& groups, SlotLayout* out);
    void close();
    bool enabled() const { return enabled_; }
    int  device() const { return device_; }
    std::string report() const { return report_; }

    /* configure()'s sizes from one entry's bytes on this rank, the longest context and the block
     * size, and the VRAM device_init() takes for them. The VRAM budget reserves device_bytes() and
     * bringup configures with sizes(), so the two cannot drift apart. */
    struct Sizes { int max_batch = 0; int64_t max_copy = 0, max_chain = 0; };
    static Sizes   sizes(int64_t entry_bytes, int64_t max_ctx, int64_t block_size);
    static int64_t device_bytes(int64_t entry_bytes, int n_groups, const Sizes& s);

    /* Planning and transfer are separate for tensor parallelism. The policy describes conversations,
     * which are not sharded; the transfer is per rank, since each rank holds its own shard of every
     * block. The leader plans, every rank runs the same job list, and the leader reports once. A
     * follower consulting the policy itself would find records already pending and silently move
     * nothing, corrupting KV on one card only. */

    /* ---------------- copy on idle ----------------
     *
     * Enqueues a batch of WriteBack jobs on this rank, ordered after everything `compute` had been
     * given; `copy_state` says when it has landed. One batch at a time: the engine issues the next
     * only after this one reports, so the staging and index buffers are reused without a wait. */
    int  issue_copy(std::vector<TierJob>& jobs, RadStream compute);
    /* 1 when nothing is out or the last batch has landed, 0 while it is in flight, negative when
     * the transfer stream reported an error. Taking the answer clears it. */
    int  copy_state();
    /* copy_state after waiting for the batch to land, for a caller that needs the host copy
     * first (an eviction that would otherwise lose the entry). */
    int  wait_copy();
    /* Waits until everything this rank enqueued has landed. Used before a block is given back on a
     * failure path, where a late in-flight copy would overwrite its next owner's writes. */
    void quiesce();

    /* ---------------- restore ----------------
     *
     * Enqueues a chain of ToDevice jobs in chain order and makes `compute` wait for them. The
     * leader chooses every block first, recalling the loan for the whole chain at once; a chain
     * the pool cannot hold is cut where the reservation ran out and the rest left unstarted.
     * `ok[i]` is whether job i was fully enqueued on this rank. */
    int  issue_restore(std::vector<TierJob>& jobs, RadStream compute, std::vector<char>* ok);
    /* Leader only. Gives back a failed restore's blocks and reports every job to the policy.
     * `now_ns` is the pass time; a promotion counts as a use. `settled`: everything any rank
     * queued against the jobs' blocks is known to have landed (a restore in flight whose tickets
     * have all signalled), so giving them back waits for nothing; otherwise it waits for this
     * rank's transfer stream first (quiesce). */
    void report_pass(std::vector<TierJob>& jobs, const std::vector<char>& ok, uint64_t now_ns,
                     bool settled = false);

    /* ---------------- a restore in flight (RADIANCE_TIER_ASYNC_RESTORE) ----------------
     *
     * issue_restore without the compute stream's wait: the chain lands on the transfer stream while
     * steps run, and `*ticket` names it (-1 when nothing was enqueued, which reads as landed). The
     * jobs are reserved, cut and started exactly as issue_restore's, and are reported only once
     * every rank has landed (restore_state); until then their records are pending, so no lookup
     * hits them, no eviction takes them and no other restore plans them.
     *
     * A ticket holds an event until restore_join, so at most kRing restores are out on a rank, and
     * restore_room says whether another can start without a host wait (a free ticket, and an index
     * region whose last upload has run). Refused, issue_restore_async reserves nothing and returns
     * RAD_E_FULL. */
    bool restore_room() const;
    int  issue_restore_async(std::vector<TierJob>& jobs, std::vector<char>* ok, int* ticket);
    /* 1 once the restore has landed, 0 while it is in flight, negative when the transfer stream
     * reported an error. */
    int  restore_state(int ticket);
    /* Orders `compute` after the restore, as issue_restore does, and frees the ticket. */
    void restore_join(int ticket, RadStream compute);

    /* A lookup hit off-device: the job that would bring it back, or false when the entry is not
     * off-device or already has work outstanding. */
    bool plan_promote(const BlockHash& key, TierJob* out);           /* leader only */

    /* ---------------- RADIANCE_DEBUG_TIER_VERIFY, the replicated window ----------------
     *
     * A replicated group's bytes are the plugin's claim. Under the variable a follower gathers the
     * replicated groups it would otherwise leave to the leader into a pinned scratch beside the
     * copy and hashes them once landed; the engine, once every rank has landed, takes each sum
     * and has the leader compare it with the window it wrote. Off, a follower moves nothing for
     * the replicated groups. */
    bool verifying_replicated() const { return verify_ && rep_bytes_ > 0; }
    /* Follower: the sum of the replicated bytes it gathered for `key` in the last copy out, taken
     * once. False when there is none (not verifying, no replicated group, or not in that copy). */
    bool take_replicated_sum(const BlockHash& key, uint64_t* sum);
    /* Leader: compares `follower_sum` from rank `rank` with the window the slot holds for job
     * `j`; a mismatch is logged and counted (Stats::rep_mismatch). */
    bool verify_replicated(const TierJob& j, int rank, uint64_t follower_sum);

    struct Stats {
        int64_t passes = 0, jobs = 0, bytes_out = 0, bytes_in = 0;
        int64_t quiesces = 0;                        /* host waits for the transfer stream */
        int64_t rep_checked = 0, rep_mismatch = 0;   /* verify_replicated's tallies */
        int64_t dma_lists = 0;                       /* batches moved as copy lists */
    };
    const Stats& stats() const { return st_; }

private:
    struct GroupInfo {
        int32_t  g = -1;
        int64_t  n_layers = 0;
        int64_t  frag = 0;          /* layer_bytes_per_block() */
        int64_t  layer_stride = 0;
        int64_t  n_blocks = 0;
        void*    base = nullptr;
        int64_t  off = 0;           /* this group's start inside one entry's staging bytes */
        /* rad_kv_group_zero: no shard on this rank. Kept in place because a job's block ids are
         * one per cached group in the same order on every rank; it moves no bytes. */
        bool     zero = false;
        /* rad_kv_group_replicated: staged at the front of the entry and in the slot's replicated
         * window; a follower gathers it only to verify, and scatters it on every restore. */
        bool     replicated = false;
        Resolved gather, scatter;
    };

    /* Builds the staging and index buffers, events and transfer stream lazily on the first pass
     * with a job, never at bringup (see the definition for the cost). */
    int  device_init();
    /* Frees what device_init() allocated; the stream is the caller's to drain first. */
    void release_device();
    /* Whether every id this rank is about to address belongs to the cache. The kernels only bound
     * ids by the carve, [0, n_blocks), but blocks above live_blocks() are lent to the expert slab,
     * and a restore into one overwrites weights in use. That corrupts output silently, so it is
     * checked here, where the job can still be refused. */
    bool blocks_backed(const std::vector<int32_t>& blocks, const char* what);
    void warn_once(const char* what, int st);
    int  run_rows(const Resolved& r, bool scatter, const GroupInfo& gi, int64_t layer,
                  void* stage_base, const int32_t* d_idx, int64_t n_jobs);
    /* One strided copy per window per run of consecutive arena slots, `n` entries starting at job
     * `first` of `order`. To host when `out` (the replicated window from the leader only), from
     * host otherwise. Under RADIANCE_TIER_DMA the batch is one copy list instead. */
    int  copy_runs(const std::vector<TierJob*>& order, size_t first, int64_t n, bool out);
    void add_rows(char* dst, int64_t dpitch, const char* src, int64_t spitch, int64_t width,
                  int64_t rows);
    /* Whether this rank gathers group `gi` for a copy out: its own groups always, a replicated
     * one as the leader or to verify. */
    bool gathers(const GroupInfo& gi) const {
        return !gi.zero && (!gi.replicated || leader_ || verify_rep_);
    }
    /* The hash of one entry as the slot holds it: the replicated window, then this rank's own. */
    uint64_t entry_sum(const char* slot) const;
    int  enqueue_copy(std::vector<TierJob>& jobs, RadStream compute);
    /* Both restores' body: the leader's reservation and cut, then every batch on the transfer
     * stream. `*queued` says whether anything was enqueued for a reader to wait on. */
    int  enqueue_restore(std::vector<TierJob>& jobs, std::vector<char>* ok, bool* queued);

    bool      enabled_ = false;
    bool      leader_ = false;   /* this rank chooses block ids; the others follow */
    bool      warned_ = false;
    /* Separate from `warned_`: an unaddressable id is a broken invariant, not a transfer failure.
     * Logged once, since the pass retries the refusal every tick. */
    bool      warned_unbacked_ = false;
    /* This rank's card. Allocations and launches use the current device, and the engine loop leaves
     * the last rank's device current, so it is set explicitly. */
    int       device_ = -1;
    /* This rank's windows of a shared host slot (SlotLayout): its own groups at `slot_off_`,
     * `own_bytes_` wide, and the replicated groups at the slot's front, `rep_bytes_` wide, which
     * only the leader writes. The staging entry is [replicated][own], entry_bytes_ in all. */
    int64_t   slot_off_ = 0;
    int64_t   slot_bytes_ = 0;   /* the whole shared slot */
    int64_t   rep_bytes_ = 0;
    int64_t   own_bytes_ = 0;
    Registry* reg_ = nullptr;
    KVManager* kv_ = nullptr;
    IdleTiers* tiers_ = nullptr;
    std::vector<GroupInfo> gi_;
    int64_t   entry_bytes_ = 0;
    int       max_batch_ = 0;
    int64_t   max_copy_ = 0;
    int64_t   max_chain_ = 0;
    void*     stage_ = nullptr;     /* device, max_batch_ * entry_bytes_ */
    /* ---- the block indices ----
     *
     * One region for the copy out and a ring of kRing for restores, pinned on the host and mirrored
     * on the device. A region may be refilled only after the upload that last read it has run. One
     * copy is out at a time, so its region is always free; several restores can be issued per step,
     * so each takes the next ring region and waits on its event (the upload kRing restores ago). */
    static constexpr int kRing = 4;
    int32_t*  idx_host_ = nullptr;  /* pinned: copy region, then kRing restore regions */
    int32_t*  idx_dev_ = nullptr;
    int64_t   copy_idx_ = 0;        /* entries a copy region holds, per group */
    int64_t   chain_idx_ = 0;       /* entries a restore region holds, per group */
    RadEvent  ring_ev_[kRing] = {};
    bool      ring_used_[kRing] = {};
    int       ring_next_ = 0;
    RadEvent  ev_compute_ = nullptr;  /* the compute stream, as a copy out found it */
    RadEvent  ev_copy_ = nullptr;     /* the last copy out, landed */
    RadEvent  ev_restore_ = nullptr;  /* the last restore, landed */
    /* Restores in flight: each ticket's event marks its restore landed. `ticket_synced_`: the
     * event could not be recorded, so the issue waited on the host instead. */
    RadEvent  ticket_ev_[kRing] = {};
    bool      ticket_used_[kRing] = {};
    bool      ticket_synced_[kRing] = {};
    bool      copy_out_ = false;
    /* Transfer stream. Each stream costs a hardware queue, and a fourth queue costs this card 65% of
     * its decode step, so the tier borrows the expert mover's maintenance stream
     * (Mover::transfer_stream) when there is one. `own_stream_` tells close() whether to destroy it. */
    RadStream stream_ = nullptr;
    RadStream shared_ = nullptr;
    bool      own_stream_ = false;
    std::vector<TierJob*> order_;
    /* ---- RADIANCE_TIER_DMA ----
     *
     * The host side of a batch as one copy list on the card's DMA engine (rad_memcpy_list_async)
     * instead of a 2-D copy kernel per window. The kernel's grid is a workgroup per 4 KiB of a
     * row, so a 16 MiB batch holds thousands of workgroups' worth of CU slots for the link's
     * duration, beside the decode steps a copy out runs next to; the engine moves 28.7 GB/s there
     * at no cost to the kernels, where copy kernels got 2.3 GB/s (aql.cpp, "the DMA lane"). The
     * gathers and scatters stay kernels: they are VRAM to VRAM. Opt in: the queue change has not
     * been measured on a card yet, and the DMA engine is shared with the mover's and the prefill
     * stager's lists. `segs_` is reserved at device_init, so building a batch's list allocates
     * nothing here; the backend copies it once into its own list (a_memcpy_list_async). */
    bool      dma_ = false;
    std::vector<RadCopySeg> segs_;
    /* ---- RADIANCE_DEBUG_TIER_VERIFY ----
     *
     * Round-trip check: hashes each entry going out and coming back and names the entry when they
     * differ, separating "the tier moved wrong bytes" from a downstream fault. A diagnostic, not a
     * guard: host hashing costs on every entry. Off unless set. The round trip is the leader's
     * (the map is keyed by an object followers do not own); a follower's part is the replicated
     * window, above. A copy out is hashed once landed (first seen by copy_state). */
    bool      verify_ = false;
    bool      verify_rep_ = false;    /* a follower gathering the replicated groups to verify */
    std::unordered_map<BlockHash, uint64_t, BlockHashHash> out_sum_;
    std::unordered_map<BlockHash, uint64_t, BlockHashHash> rep_sum_;   /* follower */
    struct VerifyNote { BlockHash key; int32_t host_slot = -1; int64_t ord = -1; };
    std::vector<VerifyNote> verify_pending_;
    char*     vrep_ = nullptr;        /* pinned, max_copy_ * rep_bytes_: a follower's gather */
    void      verify_note(const BlockHash& key, const char* slot);
    void      verify_check(const BlockHash& key, const char* slot);

    std::string report_;
    Stats     st_;
};

/* ================================================================== a restore across the ranks
 *
 * The leader plans (IdleTiers::plan_promote) and reserves, every rank moves its shard into the same
 * block ids, and once all have the leader reports every job and the cache takes each entry that
 * came back at its new blocks. restore() is an admission attempt's whole part in it (Engine::serve
 * installs it as the binding's restore_fn). It restores at once, the reading step waiting on the
 * device (land() below), or, under RADIANCE_TIER_ASYNC_RESTORE, in flight:
 *
 *   an admission attempt:   restore() issues the chain  -->  in flight, the request waits
 *   every rank has landed:  tick() or the next attempt finishes it (each compute stream ordered
 *                           after its scatter, the report, the rebind)
 *   the next attempt:       restore() takes it: whatever of the chain is off the card still (the
 *                           pool cut it, a trim took some back) goes the same way, and the
 *                           answer is Whole, or Cut if any restore of it was
 *
 * While in flight the request waits (RestoreResult::Pending, the scheduler's kAdmitWait) and the
 * steps of the running sequences go on beside the copy instead of behind it: on Flash-Next at TP2
 * a 100K-token turn is ~26-30 ms of link that every co-running stream otherwise waits for in the
 * admission step. The request itself is admitted at the first step after its chain has landed, so
 * its first token can come up to one step later; the trade is TTFT for the others' ITL, so it is
 * opt in.
 *
 * The bookkeeping is what makes it safe to leave the chain in flight: until the report its records
 * are pending, so a lookup stops at them, eviction and expiry pass them by and no second restore
 * plans them (a release that forgets one meanwhile is settled by the report, which gives its blocks
 * back); its blocks are reserved, at refcount one, so the allocator, the loan and the trims cannot
 * reach them. Rank 0's cache, manager and tiers take the report; the engine holds the scheduler's
 * lock around every call, as around a restore at once. */
class TierRestores {
public:
    struct Rank { TierExec* x = nullptr; RadStream compute = nullptr; };
    void bind(std::vector<Rank> ranks, PrefixCache* pc, KVManager* kv, IdleTiers* tiers);
    bool bound() const { return !ranks_.empty(); }

    /* RADIANCE_TIER_ASYNC_RESTORE as a setting: asked for by any value but empty or "0", and never
     * under --deterministic, where the step a restored request joins would depend on when the card
     * finishes its copy, and with it the batches every co-running request is computed in, as the
     * heat engine's moves would. `*refused` is set when it was asked for and that said no. */
    static bool async_wanted(const char* value, bool deterministic, bool* refused = nullptr);
    void set_async(bool on) { async_ = on; }
    bool async() const { return async_; }

    /* The restore of one admission attempt, for the binding's restore_fn. `step_is_empty`: the
     * step being planned holds no other sequence, so a host wait stalls only this request.
     * Without async() the restore runs at once. With it:
     *
     *   - the request's own restore still in flight: Pending;
     *   - another request's restore in flight over a chain this prompt reaches (PrefixCache::
     *     restoring): Pending, so the lookup does not stop where it is in flight and this prefill
     *     what is about to land;
     *   - an empty step: at once;
     *   - a rank with no free ticket or index region: Pending, nothing reserved;
     *   - otherwise the chain (or the tail of it a finished restore left, or a trim took back) is
     *     held against drop_clean and issued in flight, and the answer is Pending.
     *
     * A restore the pool cut stays cut: the answer is Cut once nothing is left to bring back, for
     * the part restored earlier as for the rest. A whole_only attempt (the room is not there yet
     * for the chain) is Declined without touching the earlier restore's result, which the attempt
     * after it still finds. Nothing is brought back when there is nothing to run it on, and the
     * answer is Whole. */
    RestoreResult restore(PCBinding<PrefixCache>& b, const Request& req, uint64_t salt,
                          bool whole_only, bool step_is_empty);

    /* The report and rebind of a restore every rank has finished, either kind: the leader reports
     * each job (a failed one gives its blocks back), and every entry that came back is rebound to
     * its new blocks; one the cache no longer holds gives them back too. False when any job did
     * not come back. `settled` as for TierExec::report_pass: a restore at once is not (its copies
     * may still be running behind the compute stream's wait), a landed one in flight is. */
    bool land(std::vector<TierJob>& jobs, const std::vector<char>& ok, bool settled = false) const;

    /* Whether every rank can take one more restore in flight without a host wait. */
    bool room() const;
    /* Starts `jobs` for request `req` on every rank: 1 when it is in flight, 0 when a rank had no
     * room (nothing was reserved), negative when nothing could be enqueued or there is nothing to
     * run it on. Unless it is in flight the jobs are reported back at once, unstarted ones to the
     * host tier unchanged, as a cut restore's tail is. `cut`: the plan was already short of the
     * chain, or the request's earlier restore was; a finished restore of `req` is folded into the
     * new one. `host_ns` is the step thread's time so far, for note_restore. */
    int  issue(uint64_t req, std::vector<TierJob>&& jobs, bool cut, int64_t host_ns);
    /* The request's restore: -1 when there is none, 0 while it is in flight, 1 once it has
     * finished, with `*cut` whether any of the chain did not come back. A landed one is finished
     * here if tick() has not yet. The result stays until take(). */
    int  result(uint64_t req, bool* cut, uint64_t now_ns);
    /* The request has its result: forgets it. */
    void take(uint64_t req);
    /* result() and take() in one: what the request's next attempt asks. */
    int  collect(uint64_t req, bool* cut, uint64_t now_ns);
    /* Whether a restore that has not finished is out. */
    bool in_flight() const;
    /* Finishes every restore every rank has landed, and forgets a finished one no request has
     * collected for `stale_ns` (its request has gone; what it brought back stays in the cache). */
    void tick(uint64_t now_ns, uint64_t stale_ns = 60ull * 1000000000ull);
    size_t size() const { return recs_.size(); }

private:
    struct Rec {
        uint64_t req = 0;
        std::vector<TierJob> jobs;
        std::vector<char> ok;          /* job i enqueued on every rank */
        std::vector<int> ticket;       /* each rank's */
        bool     cut = false;
        bool     done = false;
        int64_t  host_ns = 0;          /* the step thread's time on it */
        uint64_t done_ns = 0;
    };
    /* 1 when every rank has landed, 0 while any is in flight, negative when one failed (then
     * every job fails: the shards would disagree). */
    int  poll(const Rec& r) const;
    void finish(Rec& r, int landed, uint64_t now_ns);
    void lead_device() const;

    std::vector<Rank> ranks_;
    PrefixCache* pc_ = nullptr;
    KVManager*   kv_ = nullptr;
    IdleTiers*   tiers_ = nullptr;
    std::vector<Rec> recs_;
    bool async_ = false;
    std::vector<MMContentKey> mm_;     /* a request's media keys, kept for their capacity */
};

}  /* namespace rad */
