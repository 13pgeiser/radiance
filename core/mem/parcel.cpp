/* parcel.cpp -- see parcel.h. */
#include "mem/parcel.h"

#include "device/device.h"
#include "rad_device.h"
#include "rad_internal.h"

#include <cstring>

namespace rad {

void slice_parcel_snapshot(void* dst, const ParcelLayout& dec,
                           const void* src, const ParcelLayout& pre) {
    if (!dst || !src) return;
    if (pre.geom_matches(dec)) {
        std::memcpy(dst, src, (size_t)dec.snap_bytes);
        return;
    }
    const char* sbase = static_cast<const char*>(src);
    char* dbase = static_cast<char*>(dst);

    for (size_t gi = 0; gi < dec.snap_groups.size(); ++gi) {
        const ParcelLayout::SnapGroup& pg = pre.snap_groups[gi];
        const ParcelLayout::SnapGroup& dg = dec.snap_groups[gi];
        const int64_t nl = dg.n_layers;

        if (dg.kind == RAD_KV_CONV) {
            const int64_t pre_cb = pg.conv_slots * pg.elem_bytes;
            const int64_t dec_cb = dg.conv_slots * dg.elem_bytes;
            const int64_t pad_cb = dec_cb - pre_cb;
            auto copy_ch = [&](char* d, const char* s, int64_t nch) {
                if (pad_cb == 0) {
                    std::memcpy(d, s, (size_t)(nch * dec_cb));
                } else {
                    for (int64_t c = 0; c < nch; ++c) {
                        std::memcpy(d + c * dec_cb, s + c * pre_cb, (size_t)pre_cb);
                        std::memset(d + c * dec_cb + pre_cb, 0, (size_t)pad_cb);
                    }
                }
            };
            std::vector<std::vector<int64_t>> pp, dp;
            std::vector<int64_t> ptot;
            if (!ParcelLayout::conv_align_parts(pg, pre.tp, dg, dec.tp, &pp, &dp, &ptot))
                continue;
            const size_t np = ptot.size();
            /* Per-rank channel offset of each part inside that rank's conv layer buffer. */
            std::vector<int64_t> pre_rank_ch_cur((size_t)pre.tp, 0);
            std::vector<int64_t> dec_rank_ch_cur((size_t)dec.tp, 0);
            std::vector<ParcelSliceSpan> spans;
            for (size_t p = 0; p < np; ++p) {
                std::vector<int64_t> p_off((size_t)pre.tp, 0), p_len((size_t)pre.tp, 0);
                int64_t po = 0;
                for (int32_t pr = 0; pr < pre.tp; ++pr) {
                    p_off[(size_t)pr] = pg.replicated ? 0 : po;
                    p_len[(size_t)pr] = pp[(size_t)pr][p];
                    if (!pg.replicated) po += p_len[(size_t)pr];
                }
                int64_t doff = 0;
                for (int32_t dr = 0; dr < dec.tp; ++dr) {
                    const int64_t d_lo = dg.replicated ? 0 : doff;
                    const int64_t d_len = dp[(size_t)dr][p];
                    if (!dg.replicated) doff += d_len;
                    if (d_len <= 0) continue;
                    if (!parcel_intersect_intervals(p_off, p_len, d_lo, d_len, &spans)) continue;
                    char* dg_p = dbase + dec.rank_ck_off[(size_t)dr] + dg.rank_off[(size_t)dr];
                    const int64_t db = dg.rank_layer_bytes[(size_t)dr];
                    for (const ParcelSliceSpan& sp : spans) {
                        const char* sg_p = sbase + pre.rank_ck_off[(size_t)sp.pre_rank] +
                                           pg.rank_off[(size_t)sp.pre_rank];
                        const int64_t pb = pg.rank_layer_bytes[(size_t)sp.pre_rank];
                        const int64_t src_ch = pre_rank_ch_cur[(size_t)sp.pre_rank] + sp.pre_off;
                        const int64_t dst_ch = dec_rank_ch_cur[(size_t)dr] + sp.dec_off;
                        for (int64_t l = 0; l < nl; ++l)
                            copy_ch(dg_p + l * db + dst_ch * dec_cb,
                                    sg_p + l * pb + src_ch * pre_cb, sp.len);
                    }
                }
                for (int32_t pr = 0; pr < pre.tp; ++pr) pre_rank_ch_cur[(size_t)pr] += pp[(size_t)pr][p];
                for (int32_t dr = 0; dr < dec.tp; ++dr) dec_rank_ch_cur[(size_t)dr] += dp[(size_t)dr][p];
            }
        } else if (dg.kind == RAD_KV_WINDOW) {
            const int64_t wb = dg.window_blocks;
            std::vector<int64_t> p_offs, d_offs;
            if (!ParcelLayout::snap_effective_offs(pg, pre.tp, &p_offs) ||
                !ParcelLayout::snap_effective_offs(dg, dec.tp, &d_offs))
                continue;
            std::vector<ParcelSliceSpan> spans;
            for (int32_t dr = 0; dr < dec.tp; ++dr) {
                const int64_t db = dg.rank_layer_bytes[(size_t)dr];
                if (db <= 0) continue;
                if (!parcel_intersect_intervals(p_offs, pg.rank_layer_bytes,
                                                d_offs[(size_t)dr], db, &spans))
                    continue;
                char* dg_p = dbase + dec.rank_ck_off[(size_t)dr] + dg.rank_off[(size_t)dr];
                for (const ParcelSliceSpan& sp : spans) {
                    const char* sg_p = sbase + pre.rank_ck_off[(size_t)sp.pre_rank] +
                                       pg.rank_off[(size_t)sp.pre_rank];
                    const int64_t pb = pg.rank_layer_bytes[(size_t)sp.pre_rank];
                    for (int64_t j = 0; j < wb; ++j)
                        for (int64_t l = 0; l < nl; ++l)
                            std::memcpy(dg_p + (j * nl + l) * db + sp.dec_off,
                                        sg_p + (j * nl + l) * pb + sp.pre_off, (size_t)sp.len);
                }
            }
        } else {
            /* RAD_KV_LINEAR: arbitrary M -> N interval intersection */
            std::vector<int64_t> p_offs, d_offs;
            if (!ParcelLayout::snap_effective_offs(pg, pre.tp, &p_offs) ||
                !ParcelLayout::snap_effective_offs(dg, dec.tp, &d_offs))
                continue;
            std::vector<ParcelSliceSpan> spans;
            for (int32_t dr = 0; dr < dec.tp; ++dr) {
                const int64_t db = dg.rank_layer_bytes[(size_t)dr];
                if (db <= 0) continue;
                if (!parcel_intersect_intervals(p_offs, pg.rank_layer_bytes,
                                                d_offs[(size_t)dr], db, &spans))
                    continue;
                char* dg_p = dbase + dec.rank_ck_off[(size_t)dr] + dg.rank_off[(size_t)dr];
                for (const ParcelSliceSpan& sp : spans) {
                    const char* sg_p = sbase + pre.rank_ck_off[(size_t)sp.pre_rank] +
                                       pg.rank_off[(size_t)sp.pre_rank];
                    const int64_t pb = pg.rank_layer_bytes[(size_t)sp.pre_rank];
                    for (int64_t l = 0; l < nl; ++l)
                        std::memcpy(dg_p + l * db + sp.dec_off,
                                    sg_p + l * pb + sp.pre_off, (size_t)sp.len);
                }
            }
        }
    }
}

int P2PParcelArena::open(const std::vector<int>& devices,
                         const std::vector<int64_t>& rank_entry_bytes,
                         int64_t bytes_per_card) {
    std::lock_guard<std::mutex> lk(mu_);
    close_locked();
    if (devices.empty() || devices.size() != rank_entry_bytes.size() || bytes_per_card <= 0)
        return RAD_E_INVAL;
    int64_t max_eb = 0;
    for (int64_t eb : rank_entry_bytes) {
        if (eb < 0) return RAD_E_INVAL;
        if (eb > max_eb) max_eb = eb;
    }
    if (max_eb <= 0) return RAD_E_INVAL;
    const int64_t cap = bytes_per_card / max_eb;
    if (cap <= 0) return RAD_E_INVAL;

    const int prev_dev = dev_current();
    ranks_.resize(devices.size());
    int st = RAD_OK;
    {
        /* Owner 0 keeps shared P2P staging out of single-engine VMem paging so peer GPUs enabled
         * via rad_dev_enable_peer can write to it directly via PCIe P2P. */
        EngineScope unpaged(0, "");
        for (size_t r = 0; r < devices.size(); ++r) {
            ranks_[r].device = devices[r];
            ranks_[r].entry_bytes = rank_entry_bytes[r];
            if (rank_entry_bytes[r] <= 0) continue;
            if (rad_dev_set(devices[r]) != RAD_OK) { st = RAD_E_DEVICE; break; }
            ranks_[r].base = rad_dev_alloc(cap * rank_entry_bytes[r], RAD_MEM_DEVICE);
            if (!ranks_[r].base) { st = RAD_E_NOMEM; break; }
        }
    }
    if (st != RAD_OK) {
        for (RankSlab& rk : ranks_) {
            if (rk.base) {
                (void)rad_dev_set(rk.device);
                rad_dev_free(rk.base, RAD_MEM_DEVICE);
                rk.base = nullptr;
            }
        }
        ranks_.clear();
        if (prev_dev >= 0) (void)rad_dev_set(prev_dev);
        return st;
    }
    if (prev_dev >= 0) (void)rad_dev_set(prev_dev);
    cap_slots_ = cap;
    free_count_ = cap;
    cursor_ = 0;
    cap_bytes_per_card_ = cap * max_eb;
    used_.assign((size_t)cap, 0);
    return RAD_OK;
}

int P2PParcelArena::open_snaps(const std::vector<int64_t>& rank_snap_bytes, int64_t max_snaps,
                               const std::vector<RadStream>& streams) {
    std::lock_guard<std::mutex> lk(mu_);
    if (ranks_.empty() || rank_snap_bytes.size() != ranks_.size() || max_snaps <= 0)
        return RAD_E_INVAL;
    if (!streams.empty() && streams.size() != ranks_.size()) return RAD_E_INVAL;
    int64_t max_sb = 0;
    for (int64_t sb : rank_snap_bytes) {
        if (sb < 0) return RAD_E_INVAL;
        if (sb > max_sb) max_sb = sb;
    }
    if (max_sb <= 0) return RAD_E_INVAL;

    const int prev_dev = dev_current();
    for (RankSlab& rk : snap_ranks_) {
        if (rk.base) {
            (void)rad_dev_set(rk.device);
            rad_dev_free(rk.base, RAD_MEM_DEVICE);
            rk.base = nullptr;
        }
    }
    snap_ranks_.assign(ranks_.size(), RankSlab{});
    int st = RAD_OK;
    {
        EngineScope unpaged(0, "");
        for (size_t r = 0; r < ranks_.size(); ++r) {
            snap_ranks_[r].device = ranks_[r].device;
            snap_ranks_[r].entry_bytes = rank_snap_bytes[r];
            if (rank_snap_bytes[r] <= 0) continue;
            if (rad_dev_set(ranks_[r].device) != RAD_OK) { st = RAD_E_DEVICE; break; }
            const int64_t bytes = max_snaps * rank_snap_bytes[r];
            snap_ranks_[r].base = rad_dev_alloc(bytes, RAD_MEM_DEVICE);
            if (!snap_ranks_[r].base) { st = RAD_E_NOMEM; break; }
            if (!streams.empty() && streams[r]) {
                if (rad_memset_async(snap_ranks_[r].base, 0, bytes, streams[r]) != RAD_OK ||
                    rad_stream_sync(streams[r]) != RAD_OK) {
                    st = RAD_E_DEVICE;
                    break;
                }
            }
        }
    }
    if (st != RAD_OK) {
        for (RankSlab& rk : snap_ranks_) {
            if (rk.base) {
                (void)rad_dev_set(rk.device);
                rad_dev_free(rk.base, RAD_MEM_DEVICE);
                rk.base = nullptr;
            }
        }
        snap_ranks_.clear();
        snap_used_.clear();
        cap_snaps_ = 0;
        snap_free_count_ = 0;
        snap_cursor_ = 0;
        snap_bytes_per_card_ = 0;
        if (prev_dev >= 0) (void)rad_dev_set(prev_dev);
        return st;
    }
    if (prev_dev >= 0) (void)rad_dev_set(prev_dev);
    cap_snaps_ = max_snaps;
    snap_free_count_ = max_snaps;
    snap_cursor_ = 0;
    snap_bytes_per_card_ = max_snaps * max_sb;
    snap_used_.assign((size_t)max_snaps, 0);
    return RAD_OK;
}

void P2PParcelArena::close() {
    std::lock_guard<std::mutex> lk(mu_);
    close_locked();
}

void P2PParcelArena::close_locked() {
    const int prev_dev = dev_current();
    bool switched = false;
    for (RankSlab& rk : snap_ranks_) {
        if (rk.base) {
            (void)rad_dev_set(rk.device);
            switched = true;
            rad_dev_free(rk.base, RAD_MEM_DEVICE);
            rk.base = nullptr;
        }
    }
    for (RankSlab& rk : ranks_) {
        if (rk.base) {
            (void)rad_dev_set(rk.device);
            switched = true;
            rad_dev_free(rk.base, RAD_MEM_DEVICE);
            rk.base = nullptr;
        }
    }
    if (switched && prev_dev >= 0) (void)rad_dev_set(prev_dev);
    snap_ranks_.clear();
    snap_used_.clear();
    cap_snaps_ = 0;
    snap_free_count_ = 0;
    snap_cursor_ = 0;
    snap_bytes_per_card_ = 0;
    ranks_.clear();
    used_.clear();
    cap_slots_ = 0;
    free_count_ = 0;
    cursor_ = 0;
    cap_bytes_per_card_ = 0;
}

int32_t P2PParcelArena::alloc_snap() {
    std::lock_guard<std::mutex> lk(mu_);
    if (cap_snaps_ <= 0 || snap_free_count_ <= 0) return -1;
    for (int64_t i = 0; i < cap_snaps_; ++i) {
        const int64_t pos = (snap_cursor_ + i) % cap_snaps_;
        if (!snap_used_[(size_t)pos]) {
            snap_used_[(size_t)pos] = 1;
            --snap_free_count_;
            snap_cursor_ = (pos + 1) % cap_snaps_;
            return (int32_t)pos;
        }
    }
    return -1;
}

void P2PParcelArena::free_snap(int32_t slot) {
    bool freed = false;
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (slot >= 0 && slot < cap_snaps_ && snap_used_[(size_t)slot]) {
            snap_used_[(size_t)slot] = 0;
            ++snap_free_count_;
            freed = true;
        }
    }
    if (freed) {
        std::lock_guard<std::mutex> wlk(wake_mu_);
        for (auto& kv : wakes_)
            if (kv.second) kv.second();
    }
}

int64_t P2PParcelArena::free_snaps_count() const {
    std::lock_guard<std::mutex> lk(mu_);
    return snap_free_count_;
}

bool P2PParcelArena::alloc_runs(int64_t n, std::vector<int32_t>* out) {
    out->clear();
    if (n <= 0) return true;
    std::lock_guard<std::mutex> lk(mu_);
    if (cap_slots_ <= 0 || n > free_count_) return false;
    out->reserve((size_t)n);
    int64_t pos = cursor_;
    int64_t scanned = 0;
    while ((int64_t)out->size() < n && scanned < cap_slots_) {
        if (!used_[(size_t)pos]) {
            used_[(size_t)pos] = 1;
            out->push_back((int32_t)pos);
        }
        ++pos;
        if (pos == cap_slots_) pos = 0;
        ++scanned;
    }
    if ((int64_t)out->size() < n) {
        for (int32_t id : *out) used_[(size_t)id] = 0;
        out->clear();
        return false;
    }
    free_count_ -= n;
    cursor_ = pos;
    return true;
}

void P2PParcelArena::free_slots(const std::vector<int32_t>& ids) {
    if (ids.empty()) return;
    bool freed = false;
    {
        std::lock_guard<std::mutex> lk(mu_);
        for (int32_t id : ids) {
            if (id >= 0 && id < cap_slots_ && used_[(size_t)id]) {
                used_[(size_t)id] = 0;
                ++free_count_;
                freed = true;
            }
        }
    }
    if (freed) {
        std::lock_guard<std::mutex> wlk(wake_mu_);
        for (auto& kv : wakes_)
            if (kv.second) kv.second();
    }
}

uint64_t P2PParcelArena::add_wake(std::function<void()> fn) {
    if (!fn) return 0;
    std::lock_guard<std::mutex> wlk(wake_mu_);
    const uint64_t id = next_wake_id_++;
    wakes_.emplace_back(id, std::move(fn));
    return id;
}

void P2PParcelArena::remove_wake(uint64_t id) {
    if (id == 0) return;
    std::lock_guard<std::mutex> wlk(wake_mu_);
    wakes_.erase(std::remove_if(wakes_.begin(), wakes_.end(),
                                [id](const auto& kv) { return kv.first == id; }),
                 wakes_.end());
}

int64_t P2PParcelArena::free_slots_count() const {
    std::lock_guard<std::mutex> lk(mu_);
    return free_count_;
}

bool P2PStreamSink::push(P2PStreamChunk&& c) {
    std::lock_guard<std::mutex> lk(mu_);
    if (closed_) {
        if (c.parcel && c.parcel->p2p_arena && !c.slots.empty())
            c.parcel->p2p_arena->free_slots(c.slots);
        c.slots.clear();
        return false;
    }
    queue_.push_back(std::move(c));
    pending_.store((int64_t)queue_.size(), std::memory_order_release);
    /* Invoke wake_ under mu_ so close() clearing wake_ under mu_ guarantees no concurrent call
     * can outlive Engine::~Engine() / Scheduler destruction. */
    if (wake_) wake_();
    return true;
}

void P2PStreamSink::take_all(std::vector<P2PStreamChunk>* out) {
    if (!out) return;
    out->clear();
    std::lock_guard<std::mutex> lk(mu_);
    out->swap(queue_);
    pending_.store(0, std::memory_order_release);
}

void P2PStreamSink::close() {
    std::vector<P2PStreamChunk> dropped;
    {
        std::lock_guard<std::mutex> lk(mu_);
        closed_ = true;
        wake_ = nullptr;
        dropped.swap(queue_);
        pending_.store(0, std::memory_order_release);
    }
    for (P2PStreamChunk& c : dropped) {
        if (c.parcel && c.parcel->p2p_arena && !c.slots.empty())
            c.parcel->p2p_arena->free_slots(c.slots);
        c.slots.clear();
    }
}

KVParcel::~KVParcel() {
    release_p2p_snap();
    if (pool_) pool_->give_back(*this);
}

HostArena* KVParcel::arena() const { return (pool_ && !p2p_arena) ? &pool_->blocks() : nullptr; }

void* KVParcel::snapshot() const {
    return pool_ && snap_slot >= 0 ? pool_->snaps().at(snap_slot) : nullptr;
}

int ParcelPool::open(const ParcelLayout& layout, int64_t cap_bytes, int64_t max_parcels) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!layout.valid() || cap_bytes < layout.slot_bytes || max_parcels <= 0) return RAD_E_INVAL;
    RAD_TRY(blocks_.open(layout.slot_bytes, cap_bytes));
    if (layout.snap_bytes > 0) {
        const int st = snaps_.open(layout.snap_bytes, layout.snap_bytes * max_parcels);
        if (st != RAD_OK) { blocks_.close(); return st; }
    }
    layout_ = layout;
    st_ = Stats{};
    st_.cap_bytes = blocks_.cap_bytes() + (snaps_.enabled() ? snaps_.cap_bytes() : 0);
    return RAD_OK;
}

std::shared_ptr<KVParcel> ParcelPool::take(int64_t first_token, int64_t n_tokens) {
    std::lock_guard<std::mutex> lk(mu_);
    const int64_t bt = layout_.block_tokens;
    if (!blocks_.enabled() || n_tokens <= 0 || first_token < 0 || first_token > n_tokens ||
        n_tokens % bt != 0 || first_token % bt != 0)
        return nullptr;
    const int64_t n = (n_tokens - first_token) / bt;
    const bool snap = layout_.snap_bytes > 0;
    if (n == 0 && !snap) return nullptr;             /* nothing to carry */
    if (n > blocks_.free_slots() || (snap && snaps_.full())) { ++st_.refused; return nullptr; }

    auto p = std::make_shared<KVParcel>();
    p->layout = layout_;
    p->first_token = first_token;
    p->n_tokens = n_tokens;
    p->tail_first_entry = first_token / bt;
    p->slots.reserve((size_t)n);
    while ((int64_t)p->slots.size() < n) {
        int32_t got = 0;
        const int64_t want = std::min<int64_t>(n - (int64_t)p->slots.size(), INT32_MAX);
        const int32_t s = blocks_.alloc_run((int32_t)want, &got);
        if (s < 0 || got <= 0) break;
        for (int32_t i = 0; i < got; ++i) p->slots.push_back(s + i);
    }
    if (snap) p->snap_slot = snaps_.alloc();
    if ((int64_t)p->slots.size() < n || (snap && p->snap_slot < 0)) {
        /* Counted free above under this lock, so only a broken arena comes here. */
        for (int32_t s : p->slots) blocks_.free(s);
        if (p->snap_slot >= 0) snaps_.free(p->snap_slot);
        p->slots.clear();
        p->snap_slot = -1;
        ++st_.refused;
        return nullptr;
    }
    p->pool_ = shared_from_this();
    ++st_.taken;
    ++st_.parcels;
    st_.in_use_bytes += p->host_bytes();
    return p;
}

std::shared_ptr<KVParcel> ParcelPool::take_p2p(const ParcelLayout& want, int64_t first_token,
                                               int64_t n_tokens) {
    if (!want.p2p_arena || !want.p2p_arena->enabled()) return nullptr;
    std::lock_guard<std::mutex> lk(mu_);
    const int64_t bt = layout_.block_tokens;
    if (!blocks_.enabled() || n_tokens <= 0 || first_token < 0 || first_token > n_tokens ||
        n_tokens % bt != 0 || first_token % bt != 0)
        return nullptr;
    const int64_t n = (n_tokens - first_token) / bt;
    const bool snap = layout_.snap_bytes > 0;
    if (n == 0 && !snap) return nullptr;
    if (snap && snaps_.full()) return nullptr;

    const bool streaming = want.p2p_stream_sink && want.p2p_arena->capacity_slots() >= 2;
    std::vector<int32_t> p2p_slots;
    if (!streaming && n > 0 && !want.p2p_arena->alloc_runs(n, &p2p_slots)) return nullptr;

    auto p = std::make_shared<KVParcel>();
    p->layout = layout_;
    p->p2p_arena = want.p2p_arena;
    p->p2p_stream_sink = want.p2p_stream_sink;
    p->p2p_target_layout = want;
    p->p2p_target_layout.p2p_arena.reset();       /* avoid self-cycle / extra ref */
    p->p2p_target_layout.p2p_stream_sink.reset();
    p->p2p_streaming = streaming;
    p->first_token = first_token;
    p->n_tokens = n_tokens;
    p->tail_first_entry = first_token / bt;
    p->slots = std::move(p2p_slots);
    if (snap) {
        p->snap_slot = snaps_.alloc();
        if (p->snap_slot < 0) {
            p->p2p_arena->free_slots(p->slots);
            p->slots.clear();
            return nullptr;
        }
    }
    p->pool_ = shared_from_this();
    ++st_.taken;
    ++st_.parcels;
    st_.in_use_bytes += p->host_bytes();
    return p;
}

void ParcelPool::give_back(KVParcel& p) {
    std::lock_guard<std::mutex> lk(mu_);
    st_.in_use_bytes -= p.host_bytes();
    --st_.parcels;
    if (p.p2p_arena) {
        p.p2p_arena->free_slots(p.slots);
        p.p2p_arena.reset();
    } else {
        for (int32_t s : p.slots) blocks_.free(s);
    }
    if (p.snap_slot >= 0) snaps_.free(p.snap_slot);
    p.slots.clear();
    p.snap_slot = -1;
}

ParcelPool::Stats ParcelPool::stats() const {
    std::lock_guard<std::mutex> lk(mu_);
    return st_;
}

}  /* namespace rad */
