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
#include <functional>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>

namespace rad {

class P2PParcelArena;
class P2PStreamSink;

/* One contiguous sub-slice mapping bytes from a prefill rank's layer into a decode rank's layer.
 * Used for arbitrary heterogeneous M -> N tensor-parallel handoff slicing (paged KV, recurrent
 * state, sliding-window snapshots, and multi-part stacked conv channels). */
struct ParcelSliceSpan {
    int32_t pre_rank = 0;
    int64_t pre_off = 0;   /* offset inside prefill rank's layer (or channel index for conv) */
    int64_t dec_off = 0;   /* offset inside decode rank's layer (or channel index for conv) */
    int64_t len = 0;       /* span length (bytes, or channels for conv) */
};

/* Intersect a decode rank's logical interval [d_lo, d_lo + d_len) against all prefill ranks'
 * intervals [pre_off[r], pre_off[r] + pre_len[r]). When prefill ranks overlap (e.g. replicated
 * heads), deterministically sources each sub-interval from the lowest covering prefill rank so
 * concurrent prefill ranks write strictly disjoint ranges on decode. Returns false if any sub-
 * range of [d_lo, d_lo + d_len) is uncovered. */
inline bool parcel_intersect_intervals(const std::vector<int64_t>& pre_off,
                                       const std::vector<int64_t>& pre_len,
                                       int64_t d_lo, int64_t d_len,
                                       std::vector<ParcelSliceSpan>* out = nullptr) {
    if (out) out->clear();
    if (d_len <= 0) return true;
    if (d_lo < 0 || pre_off.size() != pre_len.size() || pre_off.empty()) return false;
    const int64_t d_hi = d_lo + d_len;
    int64_t cur = d_lo;
    while (cur < d_hi) {
        int32_t best_r = -1;
        int64_t best_p_lo = 0, best_p_hi = 0;
        for (size_t r = 0; r < pre_off.size(); ++r) {
            if (pre_len[r] <= 0 || pre_off[r] < 0) continue;
            const int64_t p_lo = pre_off[r];
            const int64_t p_hi = p_lo + pre_len[r];
            if (p_lo <= cur && cur < p_hi) {
                best_r = (int32_t)r;
                best_p_lo = p_lo;
                best_p_hi = p_hi;
                break; /* lowest covering rank wins deterministically */
            }
        }
        if (best_r < 0) return false;
        const int64_t take = std::min(d_hi, best_p_hi) - cur;
        if (take <= 0) return false;
        if (out) out->push_back({ best_r, cur - best_p_lo, cur - d_lo, take });
        cur += take;
    }
    return true;
}

/* What fixes the meaning of a parcel's bytes. Two engines whose `geom_matches` holds share the
 * same architecture, vocabulary, tensor-parallel width, cache dtypes, speculation state shape and
 * per-rank KV/snapshot layout, which is all a slot and a snapshot depend on; `sig` folds in
 * everything the sizes alone would not tell apart (architecture, dims, vocab, each rank's window
 * in a slot, each cached group's fragment). `container_sig` identifies the container itself (path
 * and model name); matching across different containers (disaggregated quantization) requires
 * explicit opt-in (`mixed_quant` / --handoff-mixed-quant). */
struct ParcelLayout {
    /* Per-group logical layout for general heterogeneous TP slicing (arbitrary M -> N prefill to
     * decode, including uneven remainder_place splits) and conv-window width adaptation (e.g.
     * prefill n_spec=0 -> decode n_spec=3). Exact same-TP, same-spec pairs skip slicing entirely
     * via geom_matches(). */
    struct PagedGroup {
        int64_t n_layers = 0;
        int64_t block_size = 0;
        int64_t per_head_bytes = 0;     /* layer_bytes_per_block / n_head_kv */
        int64_t total_layer_bytes = 0;  /* logical TP=1 layer_bytes_per_block */
        bool    replicated = false;     /* every rank holds all heads identically */
        int64_t pre_group_off = 0;      /* rank 0 byte offset inside a host slot (compat) */
        std::vector<int64_t> rank_host_off;     /* byte offset inside a host slot per rank */
        std::vector<int64_t> rank_group_off;    /* byte offset inside rank r's TierExec staging slot */
        std::vector<int64_t> rank_layer_off;    /* byte offset inside total_layer_bytes per rank */
        std::vector<int64_t> rank_layer_bytes;  /* this rank's layer_bytes_per_block */
    };
    struct SnapGroup {
        int32_t kind = 0;               /* RAD_KV_LINEAR, RAD_KV_CONV, or RAD_KV_WINDOW */
        int32_t group_idx = -1;         /* KVManager plan index (or -1 if unspecified) */
        int64_t n_layers = 0;
        int64_t conv_width = 0;         /* RAD_KV_CONV: kernel width */
        int64_t conv_slots = 0;         /* RAD_KV_CONV: rolling window entries (width-1 + n_spec) */
        int64_t elem_bytes = 0;         /* RAD_KV_CONV: dtype element bytes */
        int64_t window_blocks = 0;      /* RAD_KV_WINDOW (win_snap): number of window blocks */
        int64_t total_layer_bytes = 0;  /* logical TP=1 layer bytes (state or window block) */
        bool    replicated = false;
        bool    drafter = false;
        /* RAD_KV_CONV stacked channel parts per rank (from the conv1d weight's row_parts, e.g.
         * Qwen3.5/3.8 GDN [q|k|v] = {k_dim, k_dim, v_dim}). When `rank_conv_parts` is populated
         * (sized tp), it carries exact per-rank part sizes (supporting uneven splits); otherwise
         * `conv_parts` applies uniformly to every rank. */
        std::vector<int64_t> conv_parts;
        std::vector<std::vector<int64_t>> rank_conv_parts;
        std::vector<int64_t> rank_off;          /* byte offset inside rank r's checkpoint shard */
        std::vector<int64_t> rank_layer_off;    /* byte offset inside total_layer_bytes per rank */
        std::vector<int64_t> rank_layer_bytes;  /* rank r's layer_bytes_per_state / block */
    };

    /* Resolve effective per-rank byte offsets inside `total_layer_bytes` for a LINEAR/WINDOW
     * SnapGroup. Uses explicit `rank_layer_off` when populated; otherwise infers monotonic offsets
     * for replicated or evenly sharded groups (refusing uneven RAD_KV_LINEAR without explicit
     * head offsets so undeclared remainder_place splits are never mis-sliced). */
    static bool snap_effective_offs(const SnapGroup& g, int32_t tp_n, std::vector<int64_t>* offs) {
        offs->assign((size_t)tp_n, 0);
        if ((int32_t)g.rank_layer_bytes.size() != tp_n || g.total_layer_bytes <= 0) return false;
        if ((int32_t)g.rank_layer_off.size() == tp_n) {
            for (int32_t r = 0; r < tp_n; ++r) {
                const int64_t ro = g.rank_layer_off[(size_t)r];
                const int64_t rb = g.rank_layer_bytes[(size_t)r];
                if (ro < 0 || rb < 0 || ro + rb > g.total_layer_bytes) return false;
                (*offs)[(size_t)r] = ro;
            }
            return true;
        }
        int64_t sum = 0;
        bool all_full = true, all_eq = true;
        const int64_t r0 = g.rank_layer_bytes[0];
        for (int32_t r = 0; r < tp_n; ++r) {
            const int64_t rb = g.rank_layer_bytes[(size_t)r];
            if (rb < 0 || rb > g.total_layer_bytes) return false;
            if (rb != g.total_layer_bytes) all_full = false;
            if (rb != r0) all_eq = false;
            sum += rb;
        }
        if (g.replicated || all_full) {
            if (!all_full) return false;
            return true; /* all zeros */
        }
        if (g.kind == RAD_KV_LINEAR && !all_eq) return false;
        if (sum != g.total_layer_bytes) return false;
        int64_t off = 0;
        for (int32_t r = 0; r < tp_n; ++r) {
            (*offs)[(size_t)r] = off;
            off += g.rank_layer_bytes[(size_t)r];
        }
        return true;
    }

    /* Resolve effective per-rank stacked channel parts `out[r][p]` and per-part total channels
     * `part_totals[p]` for a RAD_KV_CONV SnapGroup. */
    static bool conv_effective_parts(const SnapGroup& g, int32_t tp_n,
                                     std::vector<std::vector<int64_t>>* out,
                                     std::vector<int64_t>* part_totals) {
        out->clear();
        part_totals->clear();
        if (g.elem_bytes <= 0 || g.conv_slots <= 0 || (int32_t)g.rank_layer_bytes.size() != tp_n)
            return false;
        const int64_t cb = g.conv_slots * g.elem_bytes;
        int64_t tot_ch = 0;
        if (g.replicated) {
            if (g.rank_layer_bytes[0] <= 0 || g.rank_layer_bytes[0] % cb != 0) return false;
            tot_ch = g.rank_layer_bytes[0] / cb;
            for (int32_t r = 1; r < tp_n; ++r)
                if (g.rank_layer_bytes[(size_t)r] != g.rank_layer_bytes[0]) return false;
        } else {
            for (int32_t r = 0; r < tp_n; ++r) {
                if (g.rank_layer_bytes[(size_t)r] < 0 || g.rank_layer_bytes[(size_t)r] % cb != 0)
                    return false;
                tot_ch += g.rank_layer_bytes[(size_t)r] / cb;
            }
        }
        if (tot_ch <= 0) return false;
        out->resize((size_t)tp_n);
        if ((int32_t)g.rank_conv_parts.size() == tp_n && !g.rank_conv_parts[0].empty()) {
            const size_t np = g.rank_conv_parts[0].size();
            for (int32_t r = 0; r < tp_n; ++r) {
                if (g.rank_conv_parts[(size_t)r].size() != np) return false;
                if (g.rank_layer_bytes[(size_t)r] % cb != 0) return false;
                int64_t rsum = 0;
                for (int64_t c : g.rank_conv_parts[(size_t)r]) {
                    if (c < 0) return false;
                    rsum += c;
                }
                if (rsum != g.rank_layer_bytes[(size_t)r] / cb) return false;
                (*out)[(size_t)r] = g.rank_conv_parts[(size_t)r];
            }
            part_totals->assign(np, 0);
            for (size_t p = 0; p < np; ++p) {
                if (g.replicated) {
                    (*part_totals)[p] = (*out)[0][p];
                    for (int32_t r = 1; r < tp_n; ++r)
                        if ((*out)[(size_t)r][p] != (*part_totals)[p]) return false;
                } else {
                    for (int32_t r = 0; r < tp_n; ++r) (*part_totals)[p] += (*out)[(size_t)r][p];
                }
            }
        } else if (g.replicated || tp_n == 1) {
            std::vector<int64_t> parts = !g.conv_parts.empty() ? g.conv_parts : std::vector<int64_t>{ tot_ch };
            int64_t psum = 0;
            for (int64_t c : parts) { if (c < 0) return false; psum += c; }
            if (psum != tot_ch) return false;
            for (int32_t r = 0; r < tp_n; ++r) {
                if (g.rank_layer_bytes[(size_t)r] != tot_ch * cb) return false;
                (*out)[(size_t)r] = parts;
            }
            *part_totals = parts;
        } else {
            if (g.conv_parts.empty()) return false;
            const size_t np = g.conv_parts.size();
            int64_t rsum = 0;
            for (int64_t c : g.conv_parts) { if (c <= 0) return false; rsum += c; }
            if (rsum * tp_n != tot_ch) return false;
            part_totals->assign(np, 0);
            for (size_t p = 0; p < np; ++p) (*part_totals)[p] = g.conv_parts[p] * tp_n;
            for (int32_t r = 0; r < tp_n; ++r) {
                if (g.rank_layer_bytes[(size_t)r] != rsum * cb) return false;
                (*out)[(size_t)r] = g.conv_parts;
            }
        }
        int64_t check_tot = 0;
        for (int64_t t : *part_totals) check_tot += t;
        return check_tot == tot_ch;
    }

    /* Align effective conv parts across prefill and decode, validating channel totals when
     * promoting a single-part TP=1 or replicated side to match a multi-part stacked side. */
    static bool conv_align_parts(const SnapGroup& pg, int32_t pre_tp,
                                 const SnapGroup& dg, int32_t dec_tp,
                                 std::vector<std::vector<int64_t>>* pp,
                                 std::vector<std::vector<int64_t>>* dp,
                                 std::vector<int64_t>* tot) {
        std::vector<int64_t> ptot, dtot;
        if (!conv_effective_parts(pg, pre_tp, pp, &ptot) ||
            !conv_effective_parts(dg, dec_tp, dp, &dtot))
            return false;
        auto sum_v = [](const std::vector<int64_t>& v) {
            int64_t s = 0;
            for (int64_t x : v) s += x;
            return s;
        };
        if ((*pp)[0].size() == 1 && (*dp)[0].size() > 1 && (pre_tp == 1 || pg.replicated)) {
            if (sum_v(dtot) != ptot[0]) return false;
            for (auto& v : *pp) v = dtot;
            ptot = dtot;
        } else if ((*dp)[0].size() == 1 && (*pp)[0].size() > 1 && (dec_tp == 1 || dg.replicated)) {
            if (sum_v(ptot) != dtot[0]) return false;
            for (auto& v : *dp) v = ptot;
            dtot = ptot;
        }
        if (ptot != dtot) return false;
        if (tot) *tot = std::move(ptot);
        return true;
    }

    int64_t  slot_bytes = 0;     /* one entry: TierExec::SlotLayout::slot_bytes */
    int64_t  block_tokens = 0;   /* tokens an entry covers: PrefixCache::block_size */
    int64_t  snap_bytes = 0;     /* one snapshot, every rank's shard; 0 with no state to carry */
    uint64_t sig = 0;
    uint64_t base_sig = 0;       /* TP- and conv_slots-invariant model/vocab/dtype/rope signature */
    uint64_t container_sig = 0;  /* container path + model name */
    int32_t  tp = 1;
    bool     mixed_quant = false;
    std::vector<int> devices;              /* physical device ordinal per rank */
    std::shared_ptr<P2PParcelArena> p2p_arena;      /* optional decode-side VRAM staging for P2P push */
    std::shared_ptr<P2PStreamSink>  p2p_stream_sink; /* optional decode-side receiver for chunk streaming */
    std::vector<int64_t> rank_ck_off;
    std::vector<int64_t> rank_ck_bytes;
    std::vector<PagedGroup> paged_groups;
    std::vector<SnapGroup>  snap_groups;

    bool geom_matches(const ParcelLayout& o) const {
        return slot_bytes == o.slot_bytes && block_tokens == o.block_tokens &&
               snap_bytes == o.snap_bytes && sig == o.sig;
    }
    /* Directional compatibility: `this` (prefill producer, TP=M) can be sliced/adapted into `dec`
     * (decode consumer, TP=N) for arbitrary M >= 1, N >= 1 (including 1->2, 1->3, 1->4, 2->3,
     * 2->4, 4->2, uneven remainder_place head splits, partial KV replication, multi-part [q|k|v]
     * conv slicing, and prefill conv_slots <= decode conv_slots zero-padding). */
    bool can_slice_to(const ParcelLayout& dec) const {
        if (!valid() || !dec.valid()) return false;
        if (base_sig == 0 || base_sig != dec.base_sig || block_tokens != dec.block_tokens)
            return false;
        if (tp <= 0 || dec.tp <= 0) return false;
        if ((int32_t)rank_ck_off.size() != tp || (int32_t)rank_ck_bytes.size() != tp ||
            (int32_t)dec.rank_ck_off.size() != dec.tp ||
            (int32_t)dec.rank_ck_bytes.size() != dec.tp)
            return false;
        if (paged_groups.size() != dec.paged_groups.size() ||
            snap_groups.size() != dec.snap_groups.size())
            return false;
        for (size_t i = 0; i < paged_groups.size(); ++i) {
            const PagedGroup& pg = paged_groups[i];
            const PagedGroup& dg = dec.paged_groups[i];
            if (pg.n_layers != dg.n_layers || pg.block_size != dg.block_size ||
                pg.per_head_bytes <= 0 || pg.per_head_bytes != dg.per_head_bytes ||
                pg.total_layer_bytes <= 0 || pg.total_layer_bytes != dg.total_layer_bytes)
                return false;
            if ((int32_t)pg.rank_layer_off.size() != tp ||
                (int32_t)pg.rank_layer_bytes.size() != tp ||
                (int32_t)dg.rank_layer_off.size() != dec.tp ||
                (int32_t)dg.rank_layer_bytes.size() != dec.tp)
                return false;
            for (int32_t r = 0; r < tp; ++r) {
                const int64_t rb = pg.rank_layer_bytes[(size_t)r];
                const int64_t ro = pg.rank_layer_off[(size_t)r];
                if (rb < 0 || ro < 0 || rb % pg.per_head_bytes != 0 ||
                    ro % pg.per_head_bytes != 0 || ro + rb > pg.total_layer_bytes)
                    return false;
            }
            for (int32_t r = 0; r < dec.tp; ++r) {
                const int64_t rb = dg.rank_layer_bytes[(size_t)r];
                const int64_t ro = dg.rank_layer_off[(size_t)r];
                if (rb < 0 || ro < 0 || rb % pg.per_head_bytes != 0 ||
                    ro % pg.per_head_bytes != 0 || ro + rb > pg.total_layer_bytes)
                    return false;
                if (dg.replicated && (rb != pg.total_layer_bytes || ro != 0)) return false;
                if (!parcel_intersect_intervals(pg.rank_layer_off, pg.rank_layer_bytes, ro, rb))
                    return false;
            }
        }
        for (size_t i = 0; i < snap_groups.size(); ++i) {
            const SnapGroup& pg = snap_groups[i];
            const SnapGroup& dg = dec.snap_groups[i];
            if (pg.kind != dg.kind || pg.n_layers != dg.n_layers ||
                pg.drafter != dg.drafter || pg.window_blocks != dg.window_blocks)
                return false;
            if ((int32_t)pg.rank_off.size() != tp || (int32_t)pg.rank_layer_bytes.size() != tp ||
                (int32_t)dg.rank_off.size() != dec.tp ||
                (int32_t)dg.rank_layer_bytes.size() != dec.tp)
                return false;
            if (pg.kind == RAD_KV_CONV) {
                if (pg.conv_width != dg.conv_width || pg.elem_bytes <= 0 ||
                    pg.elem_bytes != dg.elem_bytes || pg.conv_slots <= 0 ||
                    dg.conv_slots < pg.conv_slots)
                    return false;
                std::vector<std::vector<int64_t>> pp, dp;
                std::vector<int64_t> ptot;
                if (!conv_align_parts(pg, tp, dg, dec.tp, &pp, &dp, &ptot))
                    return false;
                const size_t np = ptot.size();
                for (size_t p = 0; p < np; ++p) {
                    std::vector<int64_t> p_off((size_t)tp, 0), p_len((size_t)tp, 0);
                    int64_t po = 0;
                    for (int32_t pr = 0; pr < tp; ++pr) {
                        p_off[(size_t)pr] = pg.replicated ? 0 : po;
                        p_len[(size_t)pr] = pp[(size_t)pr][p];
                        if (!pg.replicated) po += p_len[(size_t)pr];
                    }
                    int64_t doff = 0;
                    for (int32_t dr = 0; dr < dec.tp; ++dr) {
                        const int64_t d_lo = dg.replicated ? 0 : doff;
                        const int64_t d_len = dp[(size_t)dr][p];
                        if (!parcel_intersect_intervals(p_off, p_len, d_lo, d_len)) return false;
                        if (!dg.replicated) doff += d_len;
                    }
                }
            } else {
                if (pg.total_layer_bytes <= 0 || pg.total_layer_bytes != dg.total_layer_bytes)
                    return false;
                std::vector<int64_t> p_offs, d_offs;
                if (!snap_effective_offs(pg, tp, &p_offs) ||
                    !snap_effective_offs(dg, dec.tp, &d_offs))
                    return false;
                for (int32_t dr = 0; dr < dec.tp; ++dr) {
                    if (!parcel_intersect_intervals(p_offs, pg.rank_layer_bytes,
                                                    d_offs[(size_t)dr],
                                                    dg.rank_layer_bytes[(size_t)dr]))
                        return false;
                }
            }
        }
        return true;
    }
    bool compatible_with(const ParcelLayout& dec) const {
        return geom_matches(dec) || can_slice_to(dec);
    }
    bool matches(const ParcelLayout& dec, bool allow_mixed = false) const {
        return compatible_with(dec) &&
               (allow_mixed || container_sig == dec.container_sig);
    }
    bool operator==(const ParcelLayout& o) const {
        return geom_matches(o) && container_sig == o.container_sig;
    }
    bool operator!=(const ParcelLayout& o) const { return !(*this == o); }
    bool valid() const { return slot_bytes > 0 && block_tokens > 0; }
};

/* Slice/adapt a producer parcel's snapshot (`src`, layout `pre`) into the consumer's checkpoint
 * slot (`dst`, layout `dec`). Caller must ensure `pre.can_slice_to(dec)` (or `geom_matches`). */
void slice_parcel_snapshot(void* dst, const ParcelLayout& dec,
                           const void* src, const ParcelLayout& pre);

/* Decode-side VRAM staging arena for direct GPU-to-GPU P2P KV handoff.
 *
 * Each decode rank owns one contiguous RAD_MEM_DEVICE slab sized in slots of that rank's
 * TierExec entry_bytes; a shared free-list hands out slot indices across all decode ranks in
 * contiguous runs. The prefill engine writes directly into these slots via PCIe P2P posted writes
 * (either 1D contiguous for same-TP, or 2D strided slicing for TP=1 -> TP=W), and the decode
 * engine scatters them locally at HBM bandwidth with zero PCIe traffic on its step thread. */
class P2PParcelArena {
public:
    ~P2PParcelArena() { close(); }

    int  open(const std::vector<int>& devices, const std::vector<int64_t>& rank_entry_bytes,
              int64_t bytes_per_card);
    /* Open per-rank unpaged VRAM snapshot slabs alongside the KV ring so GDN/recurrent/window
     * checkpoints can cross directly over PCIe P2P without bouncing through host RAM on the TTFT
     * critical path. If `streams` is non-empty, each rank's slab is zero-initialized once on its
     * stream so wider decode conv lookahead slots remain zero. */
    int  open_snaps(const std::vector<int64_t>& rank_snap_bytes, int64_t max_snaps,
                    const std::vector<RadStream>& streams = {});
    void close();

    bool    enabled() const { return cap_slots_ > 0 && !ranks_.empty(); }
    int     tp() const { return (int)ranks_.size(); }
    int     rank_device(int r) const { return (r >= 0 && r < tp()) ? ranks_[(size_t)r].device : -1; }
    int64_t rank_entry_bytes(int r) const { return (r >= 0 && r < tp()) ? ranks_[(size_t)r].entry_bytes : 0; }
    int64_t capacity_slots() const { return cap_slots_; }
    int64_t cap_bytes_per_card() const { return cap_bytes_per_card_; }
    void*   rank_at(int r, int32_t slot) const {
        if (r < 0 || r >= tp() || slot < 0 || slot >= cap_slots_) return nullptr;
        const RankSlab& rk = ranks_[(size_t)r];
        return rk.base ? (char*)rk.base + (int64_t)slot * rk.entry_bytes : nullptr;
    }

    bool    snaps_enabled() const { return cap_snaps_ > 0 && !snap_ranks_.empty(); }
    int64_t capacity_snaps() const { return cap_snaps_; }
    int64_t snap_bytes_per_card() const { return snap_bytes_per_card_; }
    int64_t rank_snap_bytes(int r) const {
        return (r >= 0 && r < (int)snap_ranks_.size()) ? snap_ranks_[(size_t)r].entry_bytes : 0;
    }
    void*   snap_at(int r, int32_t slot) const {
        if (r < 0 || r >= (int)snap_ranks_.size() || slot < 0 || slot >= cap_snaps_) return nullptr;
        const RankSlab& rk = snap_ranks_[(size_t)r];
        return rk.base ? (char*)rk.base + (int64_t)slot * rk.entry_bytes : nullptr;
    }
    int32_t alloc_snap();
    void    free_snap(int32_t slot);
    int64_t free_snaps_count() const;

    bool alloc_runs(int64_t n, std::vector<int32_t>* out);
    void free_slots(const std::vector<int32_t>& ids);
    int64_t free_slots_count() const;

    /* Register/unregister a wakeup callback invoked whenever free_slots() returns slots to the
     * arena. Callers MUST unregister before destroying any state referenced by the callback. */
    uint64_t add_wake(std::function<void()> fn);
    void     remove_wake(uint64_t id);

private:
    void close_locked();

    struct RankSlab {
        int     device = -1;
        void*   base = nullptr;
        int64_t entry_bytes = 0;
    };
    mutable std::mutex mu_;
    std::vector<RankSlab> ranks_;
    std::vector<uint8_t>  used_;
    int64_t cap_slots_ = 0;
    int64_t free_count_ = 0;
    int64_t cursor_ = 0;
    int64_t cap_bytes_per_card_ = 0;
    std::vector<RankSlab> snap_ranks_;
    std::vector<uint8_t>  snap_used_;
    int64_t cap_snaps_ = 0;
    int64_t snap_free_count_ = 0;
    int64_t snap_cursor_ = 0;
    int64_t snap_bytes_per_card_ = 0;
    std::mutex wake_mu_;
    uint64_t next_wake_id_ = 1;
    std::vector<std::pair<uint64_t, std::function<void()>>> wakes_;
};

class ParcelPool;
struct KVParcel;

/* One completed prefill chunk pushed directly into decode VRAM via P2P while prefill continues.
 * Decode scatters `slots` locally in HBM into its PrefixCache and immediately frees `slots` back
 * to `parcel->p2p_arena`, keeping VRAM staging bounded for arbitrarily long prompts. */
struct P2PStreamChunk {
    std::shared_ptr<KVParcel> parcel;
    int64_t from_entry = 0;          /* inclusive entry index */
    int64_t to_entry = 0;            /* exclusive entry index */
    std::vector<int32_t> slots;      /* to_entry - from_entry slot ids in parcel->p2p_arena */
    std::shared_ptr<const std::vector<int32_t>> prompt;
};

/* Thread-safe handoff queue from prefill engine(s) to one decode engine's step loop. */
class P2PStreamSink {
public:
    using WakeFn = std::function<void()>;
    explicit P2PStreamSink(WakeFn wake) : wake_(std::move(wake)) {}
    ~P2PStreamSink() { close(); }

    bool push(P2PStreamChunk&& c);
    void take_all(std::vector<P2PStreamChunk>* out);
    bool pending() const { return pending_.load(std::memory_order_acquire) > 0; }
    void close();

private:
    mutable std::mutex mu_;
    std::vector<P2PStreamChunk> queue_;
    std::atomic<int64_t> pending_{0};
    WakeFn wake_;
    bool closed_ = false;
};

struct KVParcel {
    enum : int { Filling = 0, Ready = 1 };   /* state; negative is the error that ended it */
    /* Admission attempts a consumer makes room for a parcel on before it gives the parcel up and
     * computes the prompt itself. A request the pool has no room for waits a step and is asked
     * again, and a sequence that finished meanwhile is room; without a bound a request that can
     * never fit would walk its chain every step. */
    static constexpr int kImportTries = 16;

    ~KVParcel();

    ParcelLayout layout;
    /* When non-null, `slots` index this decode-side P2P VRAM arena instead of `pool_->blocks()`.
     * Prefill writes directly into decode VRAM via P2P posted writes (using `p2p_target_layout`
     * when TP=1 -> TP=W slicing on the fly); decode restores locally from HBM. */
    std::shared_ptr<P2PParcelArena> p2p_arena;
    std::shared_ptr<P2PStreamSink>  p2p_stream_sink;
    ParcelLayout p2p_target_layout;
    bool is_p2p() const { return p2p_arena != nullptr; }
    /* Return any P2P staging slots held directly by this parcel immediately once decode has
     * finished scattering them (idempotent; safe before ~KVParcel()). */
    void release_p2p_slots() {
        if (p2p_arena && !slots.empty()) {
            p2p_arena->free_slots(slots);
            slots.clear();
        }
    }
    /* Direct P2P VRAM snapshot slot in `p2p_arena` (-1 when snapshot travelled through host RAM).
     * Atomically exchanged on release so ~KVParcel() and explicit release can never double-free. */
    std::atomic<int32_t> p2p_snap_slot{-1};
    bool p2p_snap_ready = false;
    void release_p2p_snap() {
        const int32_t s = p2p_snap_slot.exchange(-1, std::memory_order_acq_rel);
        if (s >= 0 && p2p_arena) p2p_arena->free_snap(s);
    }
    /* When true, intermediate prefill chunks are allocated on demand from `p2p_arena`, pushed over
     * P2P while subsequent chunks compute, and drained into decode PrefixCache via `p2p_stream_sink`
     * (recycling staging slots immediately). Only `[tail_first_entry, end_entry())` stay in `slots`
     * for final `handoff_import`. */
    bool p2p_streaming = false;
    int64_t tail_first_entry = 0;
    std::shared_ptr<const std::vector<int32_t>> stream_prompt;
    std::atomic<bool> stream_failed{false};
    std::atomic<bool> export_failed_counted{false};
    std::atomic<int64_t> streamed_entries{0};
    std::atomic<int64_t> streamed_chunks{0};
    /* The prefix ends at `n_tokens`, where the snapshot stands; the blocks are those of
     * [first_token, n_tokens), both whole entries. The consumer says where its own cache stops
     * holding the prompt, so a conversation's next turn carries only what the turn added, not the
     * history both ends already hold. */
    int64_t first_token = 0;
    int64_t n_tokens = 0;
    /* Slot of entry tail_first_entry + i in the pool's block arena (or p2p_arena when is_p2p()).
     * For non-streaming parcels tail_first_entry == first_entry(); for streaming P2P parcels,
     * entries [first_entry(), tail_first_entry) were already streamed to decode PrefixCache. */
    std::vector<int32_t> slots;
    int32_t snap_slot = -1;          /* in the pool's snapshot arena; -1 with no state to carry */

    int64_t first_entry() const { return layout.block_tokens > 0 ? first_token / layout.block_tokens : 0; }
    int64_t end_entry() const { return layout.block_tokens > 0 ? n_tokens / layout.block_tokens : 0; }
    int64_t n_entries() const { return std::max<int64_t>(0, end_entry() - first_entry()); }
    HostArena* arena() const;        /* the host block arena, or null when is_p2p() */
    void* snapshot() const;          /* snap_bytes of pinned memory, or null */
    int64_t bytes() const { return n_entries() * layout.slot_bytes + (snap_slot >= 0 ? layout.snap_bytes : 0); }
    int64_t host_bytes() const { return (is_p2p() ? 0 : n_entries() * layout.slot_bytes) + (snap_slot >= 0 ? layout.snap_bytes : 0); }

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
    /* Like take(), but allocates KV block slots from the consumer's P2P VRAM arena (`want.p2p_arena`)
     * while keeping only the snapshot slot in host memory. Returns null without incrementing
     * `refused` when the P2P arena is temporarily full, so the caller can fall back to take(). */
    std::shared_ptr<KVParcel> take_p2p(const ParcelLayout& want, int64_t first_token,
                                       int64_t n_tokens);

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
