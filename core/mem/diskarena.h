/* diskarena.h -- fixed-size slots in a file, the tier below host memory.
 *
 * Backs the disk tier of the prefix cache (core/mem/kvtier.h): one store for cache entries and one
 * for linear-state snapshots, with the slot sizes of the host stores they take from (HostArena).
 * The tier is a victim cache. An entry or snapshot gets a slot here only when host memory gives it
 * up. A snapshot gives its slot back when read into host memory again; an entry keeps it, since a
 * block never changes and leaving host memory again then costs no write. A server whose host tier
 * stays below seven eighths full writes nothing.
 *
 * The file is created, sized with fallocate and unlinked at open: a full drive shows at startup
 * rather than mid-transfer, and the contents die with the process, crash included. Nothing is read
 * back across a restart, so no on-disk index or model key is needed; within a process a slot is
 * named only by the record that owns it.
 *
 * Each slot carries a checksum taken on write and checked on read. A wrong byte in a KV block
 * reads as fluent, plausible, wrong text (kvtier.h), so a read that does not match fails and the
 * owner drops the entry instead of serving it.
 *
 * Transfers run on DiskIO's threads, never on the step thread. The allocator is not thread-safe:
 * its owner (IdleTiers under its mutex, PrefixCache on the engine thread) serialises every call.
 * A slot is freed only once no transfer names it, so the threads never share one. */
#pragma once
#include "rad_core.h"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace rad {

/* A cap on what the disk tier writes, both files together (--prefix-cache-spill-max-gb-per-day):
 * a bucket that holds a quarter of a day's bytes and refills at a day's bytes per 86400 s. A burst
 * may spend six hours' worth at once, a steady stream gets the daily rate, and over any 24 hours
 * the drive takes at most 1.25 days' worth. A slot is charged when it is handed out for a write
 * (DiskArena::alloc); one the budget cannot pay for is refused, and its owner drops the entry as
 * it would with no disk tier. There is no unlimited setting: a budget of 0 writes nothing.
 * Thread-safe. */
class WriteBudget {
public:
    static constexpr int64_t kBurstDiv = 4;
    void set_per_day(int64_t bytes, uint64_t now_ns);
    int64_t per_day() const { return per_day_; }
    /* What the bucket holds when full: a quarter of a day's bytes. */
    int64_t burst() const { return cap_; }
    /* Whether `bytes` can be written now; refills first. */
    bool can(int64_t bytes, uint64_t now_ns);
    /* Charges `bytes` if the bucket holds them. */
    bool take(int64_t bytes, uint64_t now_ns);
    /* What the bucket holds now. */
    int64_t left(uint64_t now_ns);
    int64_t written() const { return written_.load(std::memory_order_relaxed); }

private:
    void refill(uint64_t now_ns);   /* under mu_ */

    std::mutex mu_;
    int64_t per_day_ = 0;
    int64_t cap_ = 0;               /* per_day_ / kBurstDiv */
    double  level_ = 0.0;           /* bytes the bucket holds */
    uint64_t last_ns_ = 0;
    std::atomic<int64_t> written_{0};
};

class DiskArena {
public:
    ~DiskArena();
    /* A file of cap_bytes / slot_bytes slots under `dir`. `what` names it in messages and in the
     * file name. RAD_E_IO when the directory cannot hold it. */
    int  open(const std::string& dir, const char* what, int64_t slot_bytes, int64_t cap_bytes);
    void close();
    bool enabled() const { return fd_ >= 0; }

    int64_t slot_bytes() const { return slot_bytes_; }
    int64_t capacity()   const { return cap_slots_; }
    int64_t used_slots() const { return used_; }
    int64_t cap_bytes()  const { return slot_bytes_ * cap_slots_; }
    bool    full()       const { return used_ >= cap_slots_; }
    /* Whether reads and writes bypass the page cache (O_DIRECT). */
    bool    direct()     const { return direct_fd_ >= 0; }

    /* The write budget both files share; none means unlimited (the arena's own tests only). */
    void set_budget(WriteBudget* b) { budget_ = b; }
    /* Whether the budget can pay for one slot's write now. An owner asks before it makes room,
     * so a spent budget never drops what is already on disk for a write it cannot make. */
    bool can_write();
    /* -1 when full or when the budget cannot pay for the write. Victim policy is the owner's. */
    int32_t alloc();
    void    free(int32_t slot);
    bool    in_use(int32_t slot) const { return slot >= 0 && slot < cap_slots_ && is_used(slot); }

    /* One slot between the file and `host`, slot_bytes() long. Called from DiskIO's threads. */
    int write_slot(int32_t slot, const void* host);
    int read_slot(int32_t slot, void* host);

private:
    bool is_used(int64_t s) const { return (bits_[(size_t)(s >> 6)] >> (s & 63)) & 1ull; }
    int  io(bool write, int32_t slot, void* host);

    int     fd_ = -1;          /* buffered; also the fallback for unaligned buffers */
    int     direct_fd_ = -1;   /* O_DIRECT on the same file, when the file system allows it */
    std::string what_;
    int64_t slot_bytes_ = 0;
    int64_t cap_slots_ = 0;
    int64_t used_ = 0;
    int64_t cursor_ = 0;
    std::vector<uint64_t> bits_;
    WriteBudget* budget_ = nullptr;
    /* Per slot, written and read only by the thread moving that slot. */
    std::vector<uint64_t> sums_;
};

/* One transfer between host memory and a DiskArena slot. `tag` is the submitter's. */
struct DiskOp {
    uint64_t   tag = 0;
    bool       write = false;
    DiskArena* arena = nullptr;
    int32_t    slot = -1;
    void*      host = nullptr;
    int        st = RAD_OK;    /* set when done */
    /* Ahead of every op not marked so: a snapshot leaving a store the next step may fill, or a
     * read a request waits on, must not queue behind a conversation's worth of entries moving
     * down. */
    bool       urgent = false;
};

/* A few threads draining a queue of DiskOps. The engine submits between steps and collects what
 * finished on its next tick; nothing here takes the scheduler's lock. */
class DiskIO {
public:
    ~DiskIO();
    void start(int n_threads);
    void stop();
    bool running() const { return !threads_.empty(); }
    void submit(const DiskOp& op);
    /* Finished ops since the last call, in completion order. */
    void take_done(std::vector<DiskOp>* out);
    /* Submitted and not yet taken back. */
    int64_t in_flight() const { return in_flight_.load(std::memory_order_acquire); }

    struct Stats { int64_t bytes_out = 0, bytes_in = 0, failures = 0; };
    Stats stats() const;

private:
    void run();

    mutable std::mutex      mu_;
    std::condition_variable cv_;
    std::deque<DiskOp>      queue_;
    std::vector<DiskOp>     done_;
    std::vector<std::thread> threads_;
    bool                    stop_ = false;
    std::atomic<int64_t>    in_flight_{0};
    Stats                   st_;
};

}  /* namespace rad */
