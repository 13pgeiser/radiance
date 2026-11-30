/* parcel.h -- a prompt's computed prefix on its way from the engine that prefilled it to the
 * engine that decodes from it (docs/DISAGG.md).
 *
 * Two engines of one model on disjoint cards split a request: one runs the prompt, the other
 * generates. What crosses is what the prefix cache would hold of the prompt, in the form the idle
 * tiers already move (core/mem/kvtier.h): one slot per cache entry, every rank's shard of every
 * cached group end to end (TierExec::SlotLayout), and one snapshot of the state no block holds
 * (recurrent state, a sliding window), laid out as a slot of the snapshot store is
 * (KVManager::checkpoint_copy). The producer gathers its sequence's blocks into the parcel's
 * slots; the consumer scatters them into blocks of its own and indexes them in its prefix cache,
 * so its admission finds an ordinary hit that ends where the parcel does.
 *
 * Pinned host memory is the meeting place because it is the one memory every card of the process
 * addresses (core/device/aql.cpp pins a range for every agent), so neither engine needs a pointer
 * into the other's pools, and the two copies are the tiers' own gather and scatter. A parcel
 * belongs to neither engine: it is slots of a pool that outlives both ends of the handoff, held by
 * whoever still needs the bytes and returned when the last holder lets go.
 *
 * The pool is the producer's to size (--handoff-pool-mib): a prefill engine can hold as many
 * prompts in flight as it has slots for, and a prompt the pool cannot take is not handed off (the
 * decode engine prefills it itself). */
#pragma once
#include "mem/hostarena.h"
#include "rad_core.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <vector>

namespace rad {

/* What fixes the meaning of a parcel's bytes. Two engines whose `geom_matches` holds share the
 * same architecture, vocabulary, tensor-parallel width, cache dtypes, speculation state shape and
 * per-rank KV/snapshot layout, which is all a slot and a snapshot depend on; `sig` folds in
 * everything the sizes alone would not tell apart (architecture, dims, vocab, each rank's window
 * in a slot, each cached group's fragment). `container_sig` identifies the container itself (path
 * and model name); matching across different containers (disaggregated quantization) requires
 * explicit opt-in (`mixed_quant` / --handoff-mixed-quant). */
struct ParcelLayout {
    int64_t  slot_bytes = 0;     /* one entry: TierExec::SlotLayout::slot_bytes */
    int64_t  block_tokens = 0;   /* tokens an entry covers: PrefixCache::block_size */
    int64_t  snap_bytes = 0;     /* one snapshot, every rank's shard; 0 with no state to carry */
    uint64_t sig = 0;
    uint64_t container_sig = 0;  /* container path + model name */
    bool     mixed_quant = false;

    bool geom_matches(const ParcelLayout& o) const {
        return slot_bytes == o.slot_bytes && block_tokens == o.block_tokens &&
               snap_bytes == o.snap_bytes && sig == o.sig;
    }
    bool matches(const ParcelLayout& o, bool allow_mixed = false) const {
        return geom_matches(o) &&
               (allow_mixed || container_sig == o.container_sig);
    }
    bool operator==(const ParcelLayout& o) const {
        return geom_matches(o) && container_sig == o.container_sig;
    }
    bool operator!=(const ParcelLayout& o) const { return !(*this == o); }
    bool valid() const { return slot_bytes > 0 && block_tokens > 0; }
};

class ParcelPool;

struct KVParcel {
    enum : int { Filling = 0, Ready = 1 };   /* state; negative is the error that ended it */
    /* Admission attempts a consumer makes room for a parcel on before it gives the parcel up and
     * computes the prompt itself. A request the pool has no room for waits a step and is asked
     * again, and a sequence that finished meanwhile is room; without a bound a request that can
     * never fit would walk its chain every step. */
    static constexpr int kImportTries = 16;

    ~KVParcel();

    ParcelLayout layout;
    /* The prefix ends at `n_tokens`, where the snapshot stands; the blocks are those of
     * [first_token, n_tokens), both whole entries. The consumer says where its own cache stops
     * holding the prompt, so a conversation's next turn carries only what the turn added, not the
     * history both ends already hold. */
    int64_t first_token = 0;
    int64_t n_tokens = 0;
    /* Slot of entry first_entry() + i in the pool's block arena. Consecutive where the arena had a
     * run, so a batch crosses the link in one strided copy per run. */
    std::vector<int32_t> slots;
    int32_t snap_slot = -1;          /* in the pool's snapshot arena; -1 with no state to carry */

    int64_t n_entries() const { return (int64_t)slots.size(); }
    int64_t first_entry() const { return layout.block_tokens > 0 ? first_token / layout.block_tokens : 0; }
    int64_t end_entry() const { return first_entry() + n_entries(); }
    HostArena* arena() const;        /* the block arena the slots index */
    void* snapshot() const;          /* snap_bytes of pinned memory, or null */
    int64_t bytes() const { return n_entries() * layout.slot_bytes + (snap_slot >= 0 ? layout.snap_bytes : 0); }

    /* Producer to consumer. `has_snapshot` is written before `state` turns Ready and read only
     * after, as are the timings. */
    std::atomic<int> state{Filling};
    bool     has_snapshot = false;
    uint64_t export_ns = 0;          /* from the prompt's last step to the last copy landed */

    /* The consumer's, under its scheduler's lock: a request admitted twice (a refused attempt, a
     * second choice of the same prompt) imports once. */
    bool     imported = false;
    int      import_tries = 0;       /* attempts that found the pool short of room (kImportTries) */
    int64_t  imported_entries = 0;
    uint64_t import_ns = 0;

private:
    friend class ParcelPool;
    std::shared_ptr<ParcelPool> pool_;
};

class ParcelPool : public std::enable_shared_from_this<ParcelPool> {
public:
    /* `cap_bytes` of pinned host memory for blocks, and `max_parcels` snapshots beside it when the
     * layout carries state. RAD_E_NOMEM when the host does not pin it. */
    int open(const ParcelLayout& layout, int64_t cap_bytes, int64_t max_parcels);
    /* The parcels a prefill end may have out at once, each with a snapshot the pool pins. A
     * parcel is out from its prompt's admission there until the decode end's request is done with
     * it, so twice the sequences either end runs at once covers both ends' share. */
    static int64_t parcels_for(int64_t max_seqs) { return std::max<int64_t>(4, 2 * max_seqs); }
    bool enabled() const { return blocks_.enabled(); }
    const ParcelLayout& layout() const { return layout_; }

    /* A parcel for the blocks of a prompt's tokens [first_token, n_tokens) and the state at
     * n_tokens (whole entries; the range may be empty, the state alone crossing), or null when the
     * pool has no room for all of it: a prefix handed over in part resumes nowhere on a model with
     * state. Any thread. */
    std::shared_ptr<KVParcel> take(int64_t first_token, int64_t n_tokens);

    HostArena& blocks() { return blocks_; }
    HostArena& snaps()  { return snaps_; }

    struct Stats {
        int64_t taken = 0, refused = 0;      /* parcels handed out, and asks the pool was full for */
        int64_t in_use_bytes = 0, cap_bytes = 0;
        int64_t parcels = 0;                 /* out now */
    };
    Stats stats() const;

private:
    friend struct KVParcel;
    void give_back(KVParcel& p);

    mutable std::mutex mu_;
    ParcelLayout layout_;
    HostArena blocks_, snaps_;
    Stats st_;
};

}  /* namespace rad */
