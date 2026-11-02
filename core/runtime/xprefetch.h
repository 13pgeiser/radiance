/* xprefetch.h -- next-layer expert prefetch at decode: what the host half (xprefetch.cpp) and the
 * kernels (xprefetch.hip) share.
 *
 * Under expert-tiered placement, a routed layer's GEMMs read off-card experts from the pinned host
 * pool across the link. A layer's router input predicts the next routed layer's choice well, so at
 * each routed layer the prefetch applies the next layer's router to this layer's router input,
 * copies the likeliest pinned-pool experts onto the card with the DMA engine, and points the next
 * layer's weight tables at the copies just before its GEMMs.
 *
 * Results never change: a copy holds the bytes of the pool slot it came from, and an entry is
 * redirected only where it still names that slot (compare-and-swap; a heat-engine move wins) and
 * only once the copy has landed. Late copies go unused; nothing waits for them.
 *
 * Pieces, per routed layer l predicting l+1:
 *   - at l's router input (Ctx::xp_predict): on its own stream, riding behind the compute dispatch
 *     that reads the input, xp_logits applies l+1's router and xp_plan writes the chosen copies to
 *     a mailbox in pinned host memory;
 *   - after l's routed down GEMM (Ctx::xp_mark): a ride on the compute stream that the DMA list
 *     polls, so the copies cross the link under l+1's attention, not under l's streamed experts;
 *   - a host thread hands each mailbox to the prefetch DMA queue: wait for the mark, copy, then
 *     write the request number to the group's done word;
 *   - before l+1's routed GEMMs (Ctx::xp_step, compute stream): restore the previous layer's
 *     entries (its GEMMs are earlier in the stream) and redirect l+1's if the done word matches.
 * The ring holds kXpGroups layers of kXpSlots copies; a group is reused three layers later, after
 * the step that restored its entries. */
#pragma once
#include <atomic>
#include <cstdint>

namespace rad {

/* How the prefetch runs. Off (RADIANCE_XP=0) opens nothing: no queue, no ring, no host thread. Its
 * own queue is the default. Lane1 (RADIANCE_XP_LANE1=1) issues xp_logits and xp_plan on the
 * second compute lane instead, built at bring-up if the plugin has not, so the engine holds three
 * compute queues a card (the step's, the second lane's, the mover's) where it held four. A card
 * leaves user queues a few hardware slots (four by default, docs/GUIDE.md §8) and time-slices
 * queues past them, and a qwen35moe model under expert_tiered builds the second lane for its
 * delta-net projections. On the lane the prefetch's kernels queue between the step's own, behind
 * an event on the router's input (not the ride, which could deadlock against a lane join).
 * Neither switch has been measured against the default, which stays. */
enum class XpMode { Off, Queue, Lane1 };
/* From the two variables' values (null when unset). */
XpMode xp_mode_of(const char* xp, const char* lane1);
/* From the environment, read once. */
XpMode xp_mode();

/* The host thread's wait for the plan to write a mailbox: until the word at `w` reaches `want` in
 * serial-number order, `*stop` is set, or `limit_ns` passes; true when it reached. With `spin`
 * the thread polls without pause (RADIANCE_XP_SPIN=1, as it always did); otherwise it polls for
 * a few microseconds, then sleeps between polls (see the definition). */
bool xp_wait_seq(const volatile uint32_t* w, uint32_t want, const std::atomic<bool>* stop,
                 int64_t limit_ns, bool spin);

constexpr int kXpSlots    = 2;    /* copies a layer: the link fits about two units between the marks */
constexpr int kXpGroups   = 3;
constexpr int kXpMaxRows  = 16;   /* decode passes; a wider pass makes no prediction */
constexpr int kXpMaxK     = 16;
constexpr int kXpMaxNe    = 512;
constexpr int kXpMaxPools = 4;
constexpr int kXpParts    = 4;    /* the weights one expert's unit is made of */

/* One copied unit: its table entries, what they held and what they hold while patched, and where the
 * layer's routing counts say whether the step used it. */
struct XpRec {
    void**         ent[kXpParts];
    void*          oldv[kXpParts];
    void*          newv[kXpParts];
    const int32_t* cnt;
    int32_t        place;
    int32_t        pad;
};
struct XpJob {
    uint64_t src, dst, bytes, tag;    /* tag: the request's number, written after the rest */
};
/* A group's mailbox, in pinned host memory: xp_plan writes the jobs, then `seq`. */
struct XpBox {
    XpJob             jobs[kXpSlots];
    int32_t           n;
    volatile uint32_t seq;
};
struct XpPools {
    uint64_t lo[kXpMaxPools], hi[kXpMaxPools], stride[kXpMaxPools];
    int32_t  n;
};
/* Restored records: [0] units copied, [1] of them the step routed; [2] units planned. */
struct XpStats {
    unsigned int copied, routed, planned, pad;
};

/* Device bytes the prefetch takes for `layers` routed layers with largest expert unit `unit` bytes:
 * the ring and its side buffers (exactly what Ctx::xp_open allocates), each rounded to the card's
 * 2 MiB allocation grain. */
inline int64_t xp_device_bytes(int64_t unit, int64_t layers) {
    constexpr int64_t kGrain = (int64_t)2 << 20;
    auto grains = [](int64_t b) { return (b + kGrain - 1) / kGrain * kGrain; };
    const int64_t ring  = (int64_t)kXpGroups * kXpSlots * unit;
    const int64_t small = (int64_t)sizeof(XpRec) * kXpGroups * kXpSlots + 4 * kXpGroups + (int64_t)sizeof(XpStats) +
                          4 * (int64_t)kXpGroups * kXpMaxRows * kXpMaxNe + layers * kXpMaxNe * kXpParts * 8 +
                          layers * kXpMaxNe * 4;
    return grains(ring) + grains(small);
}

}  /* namespace rad */

extern "C" int rad_xp_logits_launch(const uint16_t* h, const uint16_t* w, float* logits, uint32_t rows,
                                    uint32_t n_embd, uint32_t ne, void* stream);
extern "C" int rad_xp_plan_launch(const float* logits, uint32_t rows, uint32_t ne, uint32_t k,
                                  void** const* map, const int32_t* place, const int32_t* cnt,
                                  rad::XpPools pools, uint64_t ring, uint64_t ring_stride, rad::XpRec* rec,
                                  int32_t* nrec, rad::XpBox* box, uint32_t seq, rad::XpStats* stats,
                                  void* stream);
extern "C" int rad_xp_step_launch(const rad::XpRec* rrec, const int32_t* rn, const rad::XpRec* prec,
                                  const int32_t* pn, const uint32_t* done, uint32_t seq, void* stream);
