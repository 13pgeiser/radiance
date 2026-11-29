/* parcel.cpp -- see parcel.h. */
#include "mem/parcel.h"

#include "rad_internal.h"

namespace rad {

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
