/* parcel.cpp -- see parcel.h. */
#include "mem/parcel.h"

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
    const bool same_tp = (pre.tp == dec.tp);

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
            if (same_tp) {
                for (int32_t r = 0; r < dec.tp; ++r) {
                    const char* sg = sbase + pre.rank_ck_off[(size_t)r] + pg.rank_off[(size_t)r];
                    char* dg_p = dbase + dec.rank_ck_off[(size_t)r] + dg.rank_off[(size_t)r];
                    const int64_t pb = pg.rank_layer_bytes[(size_t)r];
                    const int64_t db = dg.rank_layer_bytes[(size_t)r];
                    const int64_t nch = pb / pre_cb;
                    for (int64_t l = 0; l < nl; ++l)
                        copy_ch(dg_p + l * db, sg + l * pb, nch);
                }
            } else {
                const char* sg = sbase + pre.rank_ck_off[0] + pg.rank_off[0];
                const int64_t pb = pg.total_layer_bytes;
                const int64_t pre_ch = pb / pre_cb;
                for (int32_t r = 0; r < dec.tp; ++r) {
                    char* dg_p = dbase + dec.rank_ck_off[(size_t)r] + dg.rank_off[(size_t)r];
                    const int64_t db = dg.rank_layer_bytes[(size_t)r];
                    if (dg.replicated) {
                        for (int64_t l = 0; l < nl; ++l)
                            copy_ch(dg_p + l * db, sg + l * pb, pre_ch);
                    } else {
                        for (int64_t l = 0; l < nl; ++l) {
                            const char* sl = sg + l * pb;
                            char* dl = dg_p + l * db;
                            int64_t part_base = 0;
                            int64_t dst_ch = 0;
                            for (int64_t c_p : dg.conv_parts) {
                                const int64_t src_ch = part_base + (int64_t)r * c_p;
                                copy_ch(dl + dst_ch * dec_cb, sl + src_ch * pre_cb, c_p);
                                part_base += (int64_t)dec.tp * c_p;
                                dst_ch += c_p;
                            }
                        }
                    }
                }
            }
        } else if (dg.kind == RAD_KV_WINDOW) {
            const int64_t wb = dg.window_blocks;
            if (same_tp) {
                for (int32_t r = 0; r < dec.tp; ++r) {
                    const int64_t bytes = wb * nl * dg.rank_layer_bytes[(size_t)r];
                    if (bytes <= 0) continue;
                    std::memcpy(dbase + dec.rank_ck_off[(size_t)r] + dg.rank_off[(size_t)r],
                                sbase + pre.rank_ck_off[(size_t)r] + pg.rank_off[(size_t)r],
                                (size_t)bytes);
                }
            } else {
                const char* sg = sbase + pre.rank_ck_off[0] + pg.rank_off[0];
                const int64_t pb = pg.total_layer_bytes;
                int64_t slice_off = 0;
                for (int32_t r = 0; r < dec.tp; ++r) {
                    char* dg_p = dbase + dec.rank_ck_off[(size_t)r] + dg.rank_off[(size_t)r];
                    const int64_t db = dg.rank_layer_bytes[(size_t)r];
                    const int64_t ro = dg.replicated ? 0 : slice_off;
                    if (db > 0) {
                        for (int64_t j = 0; j < wb; ++j)
                            for (int64_t l = 0; l < nl; ++l)
                                std::memcpy(dg_p + (j * nl + l) * db,
                                            sg + (j * nl + l) * pb + ro, (size_t)db);
                    }
                    if (!dg.replicated) slice_off += db;
                }
            }
        } else {
            /* RAD_KV_LINEAR: [n_layers, n_head_v, state_dim[0], state_dim[1]] */
            if (same_tp) {
                for (int32_t r = 0; r < dec.tp; ++r) {
                    const int64_t bytes = nl * dg.rank_layer_bytes[(size_t)r];
                    if (bytes <= 0) continue;
                    std::memcpy(dbase + dec.rank_ck_off[(size_t)r] + dg.rank_off[(size_t)r],
                                sbase + pre.rank_ck_off[(size_t)r] + pg.rank_off[(size_t)r],
                                (size_t)bytes);
                }
            } else {
                const char* sg = sbase + pre.rank_ck_off[0] + pg.rank_off[0];
                const int64_t pb = pg.total_layer_bytes;
                int64_t sum = 0;
                for (int32_t r = 0; r < dec.tp; ++r) sum += dg.rank_layer_bytes[(size_t)r];
                const bool is_rep = (sum != pb);
                int64_t slice_off = 0;
                for (int32_t r = 0; r < dec.tp; ++r) {
                    char* dg_p = dbase + dec.rank_ck_off[(size_t)r] + dg.rank_off[(size_t)r];
                    const int64_t db = dg.rank_layer_bytes[(size_t)r];
                    const int64_t ro = is_rep ? 0 : slice_off;
                    if (db > 0) {
                        for (int64_t l = 0; l < nl; ++l)
                            std::memcpy(dg_p + l * db, sg + l * pb + ro, (size_t)db);
                    }
                    if (!is_rep) slice_off += db;
                }
            }
        }
    }
}

KVParcel::~KVParcel() {
    if (pool_) pool_->give_back(*this);
}

HostArena* KVParcel::arena() const { return pool_ ? &pool_->blocks() : nullptr; }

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
    st_.in_use_bytes += p->bytes();
    return p;
}

void ParcelPool::give_back(KVParcel& p) {
    std::lock_guard<std::mutex> lk(mu_);
    st_.in_use_bytes -= p.bytes();
    --st_.parcels;
    for (int32_t s : p.slots) blocks_.free(s);
    if (p.snap_slot >= 0) snaps_.free(p.snap_slot);
    p.slots.clear();
    p.snap_slot = -1;
}

ParcelPool::Stats ParcelPool::stats() const {
    std::lock_guard<std::mutex> lk(mu_);
    return st_;
}

}  /* namespace rad */
