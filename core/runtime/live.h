/* live.h -- the issue-time hazard window: the recorded passes' overlap rule (Ctx::haz_mark)
 * applied to a pass while it is issued, opt-in with RADIANCE_LIVE_OVERLAP=1.
 *
 * Why: dispatch() keeps the AQL barrier bit on every packet it writes, so a pass that runs live (a
 * mixed step, a first sighting, a recording or an audit, a generator pass) runs every kernel
 * strictly after the one before, while the same pass played from its tape lets an independent
 * dispatch start beside the ones in flight. Blocks interleave independent work on one queue and
 * rely on that (rad_block_moe_fp8.h, the shared and routed arms); ~1500 dispatches a pass, a tenth
 * or more elidable at ~1-2 us each, is ~0.2-0.6 ms a live pass.
 *
 * How: per queue, the ops in flight since its last ordered packet, as haz_mark walks a closed
 * tape. Before an op's launch, admit() says whether its first dispatch may join them: it reads
 * nothing they write and writes nothing they read or write, nothing opaque is among them or in
 * it, and the run of unordered dispatches is below kTapeOverlapRun (the bound argument slots are
 * reclaimed on). The backend then gets an offer for this thread's next packet on the queue
 * (stream_overlap_next), which only a plain kernel dispatch without a completion signal takes (a
 * chained kernel keeps its own rule), only as the packet the mark counted up to, and only while
 * the queue's run of packets without the barrier bit, chained ones included, stays within
 * kTapeOverlapRun. after() reads what the launch wrote: one dispatch that took the offer joins the
 * set; anything else ends it, behind the op's last dispatch, or with nothing known in flight
 * behind an event packet or another thread's packet.
 * Anything written on the queue between two ops (an event, a table patch, a mover wait, another
 * thread's packet) shows as a packet count that moved, and the next op is ordered.
 *
 * Off by default: whether the hazard model covers every case can only be shown by running models
 * on a card, and live passes are not checked against a recording the way played ones are.
 */
#pragma once
#include <cstdint>
#include <utility>

#include "device/device.h"

namespace rad {

/* What one device op reads and writes, as haz_note takes it from its operands and scratch. */
struct LiveOp {
    static constexpr int kMax = 33;              /* every operand and the scratch */
    std::pair<uintptr_t, uintptr_t> rd[kMax], wr[kMax];
    int  n_rd = 0, n_wr = 0;
    bool opaque = true;                          /* cannot be bounded: ordered on both sides */

    /* Copies the ranges in use. An op names a handful of the kMax slots, so the window keeps what
     * it needs, not a kilobyte per op. */
    void assign(const LiveOp& o) {
        n_rd = o.n_rd;
        n_wr = o.n_wr;
        opaque = o.opaque;
        for (int i = 0; i < n_rd; ++i) rd[i] = o.rd[i];
        for (int i = 0; i < n_wr; ++i) wr[i] = o.wr[i];
    }
};

/* The ops in flight on one queue since its last ordered packet. */
class LiveWindow {
public:
    /* Nothing is known about the queue: the next op is ordered. */
    void reset() { valid_ = false; }
    /* Before op `c` is launched, with `mark` the queue's packet count now: whether its first
     * dispatch may go out without the barrier bit. */
    bool admit(const LiveOp& c, uint64_t mark) {
        if (!valid_ || mark != mark_) { n_ = 0; run_ = 0; opaque_ = true; }
        if (opaque_ || c.opaque || run_ >= kTapeOverlapRun) return false;
        for (int i = 0; i < n_; ++i)
            if (conflict(c, op_[i])) return false;
        return true;
    }
    /* After it: the count before (`mark0`) and after (`mark`) the launch, and the latest packet's
     * kind (RAD_PKT_*). Returns whether the op's dispatch went out unordered. */
    bool after(const LiveOp& c, uint64_t mark0, uint64_t mark, unsigned last) {
        const bool was_valid = valid_;
        valid_ = true;
        mark_ = mark;
        if (mark == mark0) {
            if (!was_valid) { n_ = 0; run_ = 0; opaque_ = true; }
            return false;                        /* nothing written here */
        }
        /* The latest packet is an event packet, or another thread's: what it waits for, and what
         * a foreign one touches, are unknown here. */
        if (!(last & RAD_PKT_DISPATCH) || !(last & RAD_PKT_MINE)) {
            n_ = 0; run_ = 0; opaque_ = true;
            return false;
        }
        if (mark - mark0 == 1 && (last & RAD_PKT_UNORDERED)) {
            if (n_ > kTapeOverlapRun) {          /* never: admit() bounds the run */
                n_ = 0; run_ = 0; opaque_ = true;
                return true;
            }
            op_[n_++].assign(c);
            ++run_;
            return true;
        }
        /* Ordered behind everything before it: the op's last dispatch starts the new set. */
        op_[0].assign(c);
        n_ = 1;
        run_ = 0;
        opaque_ = c.opaque;
        return false;
    }
    int  in_flight() const { return n_; }
    int  run() const { return run_; }

private:
    static bool overlap(const std::pair<uintptr_t, uintptr_t>* a, int na,
                        const std::pair<uintptr_t, uintptr_t>* b, int nb) {
        for (int i = 0; i < na; ++i)
            for (int j = 0; j < nb; ++j)
                if (a[i].first < b[j].second && b[j].first < a[i].second) return true;
        return false;
    }
    static bool conflict(const LiveOp& c, const LiveOp& f) {
        return overlap(c.rd, c.n_rd, f.wr, f.n_wr) || overlap(c.wr, c.n_wr, f.rd, f.n_rd) ||
               overlap(c.wr, c.n_wr, f.wr, f.n_wr);
    }
    LiveOp   op_[kTapeOverlapRun + 1];
    int      n_ = 0, run_ = 0;
    bool     opaque_ = true, valid_ = false;
    uint64_t mark_ = 0;
};

}  /* namespace rad */
