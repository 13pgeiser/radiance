/* kvdisk.h -- the durable KV tier's store: fixed slots in two preallocated O_DIRECT files on the
 * journal drive, a writer thread, a reader pool and the add-only journal (kvjournal.h) that lets
 * a restarted engine find what an earlier one wrote.
 *
 * ============================== IT HOLDS CONVERSATION CONTENT ON DISK, UNENCRYPTED ==============
 * See kvjournal.h. The engine says so at startup whenever --prefix-cache-disk-dir is set.
 * ================================================================================================
 *
 *   <dir>/LOCK        flock: one engine per tier (a second one runs with the tier off)
 *   <dir>/tier.json   the fingerprint (kvjournal.h TierFingerprint), readable
 *   <dir>/blocks.bin  N_b slots of align_up(entry payload + 256, 4096): one prefix-cache entry each
 *   <dir>/ckpts.bin   N_c slots of align_up(snapshot payload + 256, 4096): one linear-state snapshot
 *   <dir>/journal.bin which key is in which slot
 *
 * A slot is a byte image of a host-tier slot (all ranks' shards end to end) with the header in its
 * tail padding, so the source of a write and the target of a read is the pinned host slot itself:
 * no bounce, no second copy.
 *
 * Nothing here runs on the engine's step path: put_*, free_key, touch and fetch only append to a
 * queue (a full queue skips the write and counts it; the entry simply stays RAM/VRAM-only), and the
 * results come back through drain(), which the engine calls from its tier tick.
 *
 * Writer order for a batch (crash safety):
 *   1. pick slots (free list, else the least valuable live slot: oldest last use, deeper first);
 *   2. FREE every victim in the journal, fdatasync it;
 *   3. pwrite the slots (payload + header, the header CRC covering the payload);
 *   4. fdatasync the data file (O_DIRECT does not flush the drive's volatile cache);
 *   5. ADD every new key, fdatasync the journal;
 *   6. only then is the key findable and the source slot released (drain()).
 */
#pragma once
#include "device/directio.h"
#include "mem/kvjournal.h"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace rad {

class DiskTier {
public:
    struct Config {
        std::string dir;                 /* the tier root, model name included */
        TierFingerprint fp;
        int64_t block_payload = 0, block_pitch = 0, block_slots = 0;
        int64_t ckpt_payload = 0, ckpt_pitch = 0, ckpt_slots = 0;
        int     block_tokens = 0;        /* <= kKJTokens */
        int64_t ttl_s = 0;               /* --prefix-cache-disk-ttl; 0 is capacity only */
        int64_t keep_free_bytes = 0;     /* refuse to open when fallocating would leave less */
        int     readers = 16;
        int64_t queue_blocks = 1 << 20;  /* queued block writes before a put is skipped */
        int64_t queue_ckpts = 64;
        int64_t batch_bytes = 64ll << 20;
        bool    allow_buffered = false;  /* tests on a filesystem without O_DIRECT */
        bool    sync = true;             /* fdatasync data + journal per batch */
        /* Test hooks. */
        std::function<bool(int store, int32_t slot)> fail_write;
        bool    start_paused = false;
    };

    /* What the journal held at open, for the engine to rehydrate its indexes from. */
    struct BlockRec {
        KJKey key, parent;
        int64_t depth = 0;
        uint64_t wall_ns = 0;
        int n_tok = 0;
        int32_t tokens[kKJTokens] = {};
    };
    struct CkptRec {
        KJKey key;
        int64_t pos = 0;
        uint64_t wall_ns = 0;
    };

    enum class Put { Queued, OnDisk, Skipped, Off };

    /* A fetch's reads, filled in by the readers: `ok` with the bytes in `dst` verified. */
    struct Read {
        int     store = KJ_BLOCKS;
        KJKey   key;
        int64_t pos = 0;                 /* snapshot position or block depth (in the header) */
        int     n_tok = 0;
        int32_t tokens[kKJTokens] = {};
        void*   dst = nullptr;           /* pitch bytes, 4096-aligned */
        int32_t dst_slot = -1;           /* the caller's host slot, carried through */
        bool    ok = false;
        int     verdict = -1;            /* SlotVerdict; -1 not found on disk */
    };
    struct Fetched {
        uint64_t id = 0;
        std::vector<Read> reads;
    };
    /* A write that finished (ok) or failed; `src_slot` is the caller's host slot to release. */
    struct Landed {
        int     store = KJ_BLOCKS;
        KJKey   key;
        int32_t src_slot = -1;
        bool    ok = false;
    };
    struct Evicted {
        int   store = KJ_BLOCKS;
        KJKey key;
    };

    struct Stats {
        std::atomic<int64_t> writes{0}, bytes_written{0}, skipped{0}, dedup{0}, write_errors{0};
        std::atomic<int64_t> reads{0}, bytes_read{0}, read_misses{0}, verify_failures{0};
        std::atomic<int64_t> evictions{0}, ttl_evictions{0}, frees{0}, touches{0};
        std::atomic<int64_t> batches{0}, write_ns{0}, sync_ns{0};
    };

    DiskTier() = default;
    ~DiskTier();
    DiskTier(const DiskTier&) = delete;
    DiskTier& operator=(const DiskTier&) = delete;

    /* RAD_OK with the tier running; anything else leaves it off (the engine serves without it). */
    int  open(const Config& c);
    void close();
    bool enabled() const { return enabled_; }
    const Config& config() const { return cfg_; }
    std::string report() const { return report_; }
    const TierGate& gate() const { return gate_; }

    /* The live set the journal replayed at open. The engine adopts it, then calls release_boot(). */
    const std::vector<BlockRec>& boot_blocks() const { return boot_blocks_; }
    const std::vector<CkptRec>& boot_ckpts() const { return boot_ckpts_; }
    void release_boot();

    /* ---- the engine side; never blocks on I/O ----
     * `src` is a pinned slot of pitch bytes which the caller keeps unchanged and allocated until
     * the write reports through drain() (Landed). The writer writes the header into its tail. */
    /* `use_wall_ns` is the entry's last use on the wall clock (a publish stamps a whole chain with
     * one clock), which orders the disk's eviction: oldest use first, deeper first among equals.
     * 0 takes the write's own time. */
    Put put_block(const KJKey& key, const KJKey& parent, int64_t depth, const int32_t* toks,
                  int n_tok, void* src, int32_t src_slot, uint64_t use_wall_ns = 0);
    Put put_ckpt(const KJKey& key, int64_t pos, void* src, int32_t src_slot,
                 uint64_t use_wall_ns = 0);
    /* The key is gone (a client's delete, a failed read): FREE it, in order after any write of it
     * already queued. */
    void free_key(int store, const KJKey& key);
    /* A hit used the chain ending at `tip`: stamp it and its ancestors, at most once a minute per
     * tip. */
    void touch(const KJKey& tip);
    /* Everything goes (POST /reset_prefix_cache). */
    void reset();
    bool has(int store, const KJKey& key) const;

    /* Read `reads` (each dst one pitch of the store) on the reader pool; the result comes back
     * through drain(). Returns the fetch id. */
    uint64_t fetch(std::vector<Read> reads);
    /* Results since the last call. */
    void drain(std::vector<Landed>* landed, std::vector<Evicted>* evicted,
               std::vector<Fetched>* fetched);
    /* Writes or reads outstanding. */
    bool busy() const;
    /* Wait (tests, shutdown) until nothing is queued or in flight. */
    void quiesce();
    void pause(bool p);

    const Stats& stats() const { return stats_; }
    int64_t used_slots(int store) const;
    int64_t capacity(int store) const { return store == KJ_BLOCKS ? cfg_.block_slots : cfg_.ckpt_slots; }
    int64_t pitch(int store) const { return store == KJ_BLOCKS ? cfg_.block_pitch : cfg_.ckpt_pitch; }
    int64_t payload(int store) const { return store == KJ_BLOCKS ? cfg_.block_payload : cfg_.ckpt_payload; }
    const uint8_t* fp16() const { return fp16_; }

private:
    struct Slot {
        KJKey    key, parent;
        uint64_t wall_ns = 0;
        int64_t  pos = 0;
        int32_t  prev = -1, next = -1;
        uint16_t pins = 0;
        uint8_t  state = 0;          /* 0 free, 1 live, 2 being written */
        bool     free_later = false; /* freed while pinned: to the free list on the last unpin */
    };
    struct Store {
        DirectFile file;
        std::vector<Slot> slots;
        std::unordered_map<KJKey, int32_t, KJKeyHash> index;
        std::vector<int32_t> freelist;
        int32_t head = -1, tail = -1;   /* LRU: head least valuable */
        int64_t live = 0;
        /* The first (least valuable) slot of each use stamp on the list: a chain published with one
         * stamp and written over several batches inserts its deeper entries at its group's front
         * in O(1) instead of walking the list. */
        std::unordered_map<uint64_t, int32_t> group;
    };
    enum class OpKind : uint8_t { Write, Free, Touch, Reset };
    struct Op {
        OpKind  kind = OpKind::Write;
        uint8_t store = KJ_BLOCKS;
        KJKey   key, parent;
        int64_t pos = 0;
        int     n_tok = 0;
        int32_t tokens[kKJTokens] = {};
        void*   src = nullptr;
        int32_t src_slot = -1;
        uint64_t use_wall = 0;
    };
    struct ReadJob {
        uint64_t id = 0;
        std::vector<Read> reads;
        std::vector<int32_t> slot;      /* resolved at submission, pinned */
        std::atomic<int64_t> left{0};
    };
    struct ReadTask {
        std::shared_ptr<ReadJob> job;
        size_t first = 0, n = 0;        /* a run: consecutive disk slots and destinations */
    };

    int  open_store(int s, const std::string& path, int64_t pitch, int64_t n_slots);
    void lru_unlink(Store& st, int32_t i);
    void lru_push_back(Store& st, int32_t i);
    /* Where its (wall_ns, pos) puts it: oldest first, deeper first among equals. */
    void lru_insert(Store& st, int32_t i);
    void lru_insert_after(Store& st, int32_t after, int32_t i);
    void release_slot_locked(Store& st, int32_t i);
    int32_t take_slot_locked(int s, std::vector<KJRecord>* frees);
    void writer_main();
    void reader_main();
    void process(std::vector<Op>& batch);
    void do_writes(std::vector<Op>& w, std::vector<KJRecord>* jr);
    void flush_journal(std::vector<KJRecord>* jr);
    void ttl_sweep(std::vector<KJRecord>* jr);
    KJRecord rec(KJKind k, int store, int32_t slot, const KJKey& key);

    Config cfg_;
    bool enabled_ = false;
    std::string report_;
    TierGate gate_;
    uint8_t fp16_[16] = {};
    KVJournal journal_;
    std::vector<BlockRec> boot_blocks_;
    std::vector<CkptRec> boot_ckpts_;

    /* Index, slots and LRU: the writer, the readers and the engine's has()/fetch(). */
    mutable std::mutex mu_;
    Store st_[2];
    uint64_t epoch_ = 0;

    /* The writer's queue. */
    mutable std::mutex qmu_;
    std::condition_variable qcv_, idle_cv_;
    std::deque<Op> q_;
    int64_t q_blocks_ = 0, q_ckpts_ = 0;
    bool writing_ = false, paused_ = false, stop_ = false;
    std::unordered_map<KJKey, uint64_t, KJKeyHash> touched_;   /* tip -> last TOUCH, mono ns */
    std::thread writer_;

    /* The readers. */
    std::mutex rmu_;
    std::condition_variable rcv_;
    std::deque<ReadTask> rq_;
    bool rstop_ = false;
    std::vector<std::thread> readers_;
    std::atomic<uint64_t> next_fetch_{1};
    std::atomic<int64_t> reads_inflight_{0};

    /* Results. */
    std::mutex dmu_;
    std::vector<Landed> landed_;
    std::vector<Evicted> evicted_;
    std::vector<Fetched> fetched_;

    Stats stats_;
};

}  /* namespace rad */
