/* copypass.h -- the idle tiers' copies to host memory across the ranks, a batch at a time.
 *
 * IdleTiers plans the write-backs (core/mem/kvtier.h) and each rank's TierExec runs its shard of a
 * batch (tierexec.h). One batch is out at a time, on every rank's transfer stream: Engine::tier_tick
 * polls it between steps, reports it once every rank has landed and starts the next. `land()` does
 * the same on the calling thread, for the one caller that cannot leave a copy to the tick: a pool
 * under pressure, which would otherwise erase an entry whose copy is only waiting for the link.
 *
 * Here rather than in the engine so that the policy of that wait is a function of its inputs and
 * runs against the host backend's real streams in mem_test.
 */
#pragma once
#include "runtime/tierexec.h"

#include <cstdint>
#include <vector>

namespace rad {

struct CopyPass {
    std::vector<TierJob> copy;        /* the batch out, empty when none is */
    std::vector<int>     copy_st;     /* per rank: 0 in flight, 1 landed, negative failed */
    int64_t              max_copy = 0;   /* entries in a batch */

    struct Rank {
        TierExec* x = nullptr;
        RadStream compute = nullptr;  /* the rank's step stream: a copy out is ordered after it */
        int       device = 0;         /* the card the calling thread goes back to: rank 0's */
    };
    struct Landed {
        int64_t entries = 0;          /* entries whose host copy landed on every rank */
        int     batches = 0;          /* batches waited for, the failed ones too */
        int     failed = 0;           /* of which failed */
    };
    /* The ranks land() runs on; the engine fills them on the first call. */
    std::vector<Rank> ranks;

    /* Lands waiting write-backs on this thread, the batch in flight first and then the next ones,
     * until at least `want` entries have landed, nothing is waiting, or `max_batches` batches have
     * been waited for; a batch is ~64 MiB a rank, ~2.5 ms of link. The caller holds the
     * scheduler's lock (the report touches rank 0's cache and tiers) and trims after the call,
     * not after each batch (make_room in sched/mem_iface.h).
     *
     * A batch fails when any rank's copy does, and then none of its entries has a host copy; the
     * tiers queue them again behind the others (IdleTiers::report), so the next batch holds other
     * entries and usually lands. A failure that is not one entry's, a card that has stopped
     * answering, would fail every batch and cost a host wait each: two failures in a row end the
     * call. */
    Landed land(const std::vector<Rank>& ranks, IdleTiers& tiers, int64_t want, int max_batches);
};

}  /* namespace rad */
