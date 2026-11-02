/* cache.cpp -- the encoder's output by content, and prepared media by its bytes (cache.h). */
#include "mm/cache.h"

#include <algorithm>
#include <cstring>

namespace rad {
namespace mm {

uint64_t mix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}

Hash128 hash128(const void* data, size_t n, uint64_t seed) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    uint64_t a = 0x6a09e667f3bcc908ull ^ mix64(seed);
    uint64_t b = 0xbb67ae8584caa73bull ^ mix64(seed ^ 0x5851f42d4c957f2dull);
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        uint64_t w0, w1;
        std::memcpy(&w0, p + i, 8);
        std::memcpy(&w1, p + i + 8, 8);
        a = mix64(a ^ w0) + w1;
        b = mix64(b ^ w1) ^ w0;
    }
    for (; i < n; ++i) { a = mix64(a ^ p[i]); b = mix64(b + p[i]); }
    return { mix64(a ^ (uint64_t)n), mix64(b + (uint64_t)n) };
}

RowsKey rows_key(const Item& it) {
    /* Everything BatchBuilder::build_encoder stages besides the patches the content key hashes:
     * Item::coords reads valid, chunk_staged, chunk_read, grid_h, rows_h and patch_raster, the
     * segment table n_seg, seg_rows and the per-segment sizes (in the content key), and the pass
     * reads n_patch and patch_dim. */
    /* The kind picks the encoder (audio, or vision); the content key has it too. */
    uint64_t g = mix64((uint64_t)it.n_patch ^ (uint64_t)it.patch_dim << 40 ^
                       (uint64_t)it.kind << 60);
    g = mix64(g ^ ((uint64_t)(uint32_t)it.n_seg << 32 | (uint32_t)it.seg_rows));
    g = mix64(g ^ ((uint64_t)(uint32_t)it.rows_h << 32 | (uint32_t)it.rows_w));
    g = mix64(g ^ ((uint64_t)(uint32_t)it.valid << 32 | (uint32_t)it.chunk_staged));
    g = mix64(g ^ ((uint64_t)(uint32_t)it.chunk_read << 32 | (it.patch_raster ? 2u : 0u) |
                   (it.rope_1d ? 1u : 0u)));
    for (const Item::Segment& s : it.segments) g = mix64(g ^ (s.sep ? 1u : 0u));
    return { it.key_hi, it.key_lo, g };
}

MediaCache::MediaCache(int64_t n_embd_image, int64_t n_embd_audio, int64_t max_bytes)
    : n_embd_image_(n_embd_image), n_embd_audio_(n_embd_audio),
      max_bytes_(max_bytes > 0 ? max_bytes : 0) {}

Rows MediaCache::find_locked(const RowsKey& k, int64_t n) {
    if (auto it = kept_.find(k); it != kept_.end()) {
        if (it->second->rows.n != n) return {};
        lru_.splice(lru_.begin(), lru_, it->second);
        return it->second->rows;
    }
    auto lv = live_.find(k);
    if (lv == live_.end() || lv->second.n != n) return {};
    Rows r;
    r.buf = lv->second.buf.lock();
    if (!r.buf) { live_.erase(lv); return {}; }
    r.n = n;
    /* Used again while still held: the likeliest rows to be asked for once more. */
    keep_locked(k, r);
    return r;
}

void MediaCache::keep_locked(const RowsKey& k, const Rows& r) {
    if (!retains() || r.empty()) return;
    if (auto it = kept_.find(k); it != kept_.end()) {
        lru_.splice(lru_.begin(), lru_, it->second);
        return;
    }
    const int64_t bytes = r.n * (int64_t)sizeof(uint16_t) + (int64_t)sizeof(Entry);
    /* A buffer larger than the whole budget would only push everything else out, then itself. */
    if (bytes > max_bytes_) return;
    Entry e;
    e.is_rows = true;
    e.rk = k;
    e.rows = r;
    e.bytes = bytes;
    lru_.push_front(std::move(e));
    kept_[k] = lru_.begin();
    bytes_ += bytes;
    evict_locked();
}

void MediaCache::evict_locked() {
    while (bytes_ > max_bytes_ && !lru_.empty()) {
        Entry& e = lru_.back();
        if (e.is_rows) kept_.erase(e.rk);
        else           memo_.erase(e.pk);
        bytes_ -= e.bytes;
        lru_.pop_back();
    }
}

bool MediaCache::attach(Item& it) {
    if (it.encoded) return true;
    const int64_t n = it.n_rows() * width(it);
    if (n <= 0) return false;
    const RowsKey k = rows_key(it);
    Rows r;
    {
        std::lock_guard<std::mutex> lk(mu_);
        r = find_locked(k, n);
        if (r.empty()) return false;
        ++attached_;
    }
    it.embd = std::move(r);
    it.encoded = true;
    /* As an encoded item's: nothing reads the patches again. */
    it.pixels.clear();
    it.pixels.shrink_to_fit();
    return true;
}

void MediaCache::publish(const Item& it) {
    if (!it.encoded || it.embd.empty()) return;
    const RowsKey k = rows_key(it);
    std::lock_guard<std::mutex> lk(mu_);
    live_[k] = Live{ it.embd.buf, it.embd.n };
    /* Expired entries are swept when the index has doubled since the last sweep, so a sweep costs
     * O(1) a publish over time. */
    if (live_.size() >= sweep_at_) {
        for (auto lv = live_.begin(); lv != live_.end(); )
            lv = lv->second.buf.expired() ? live_.erase(lv) : std::next(lv);
        sweep_at_ = std::max<size_t>(256, 2 * live_.size());
    }
    keep_locked(k, it.embd);
}

std::shared_ptr<Item> MediaCache::prepared(const Hash128& k) {
    if (!retains()) return nullptr;
    std::shared_ptr<const Item> tmpl;
    Rows r;
    {
        std::lock_guard<std::mutex> lk(mu_);
        auto m = memo_.find(k);
        if (m == memo_.end()) return nullptr;
        lru_.splice(lru_.begin(), lru_, m->second);
        tmpl = m->second->tmpl;
        /* An item with no rows (an audio clip too short for one) was encoded when it was made. */
        if (!tmpl->encoded) {
            r = find_locked(rows_key(*tmpl), tmpl->n_rows() * width(*tmpl));
            if (r.empty()) return nullptr;
        }
        ++prepared_;
    }
    auto out = std::make_shared<Item>(*tmpl);
    if (!out->encoded) {
        out->embd = std::move(r);
        out->encoded = true;
    }
    return out;
}

void MediaCache::remember(const Hash128& k, Item& it) {
    if (!retains()) return;
    /* Everything but the patches, which the memo never serves (a hit is an encoded item): they
     * are moved aside for the copy rather than copied, so a field Item gains is kept too. The
     * per-request state starts over in each item made from it. */
    std::vector<uint16_t> pixels = std::move(it.pixels);
    auto t = std::make_shared<Item>(it);
    it.pixels = std::move(pixels);
    t->pixels.clear();
    t->pixels.shrink_to_fit();
    t->embd = Rows{};
    t->queued = false;
    t->enc_next = 0;
    t->encoded = it.encoded && it.n_rows() == 0;
    const int64_t bytes = (int64_t)sizeof(Item) + (int64_t)sizeof(Entry) +
                          (int64_t)(t->expand.size() + t->seg_at.size() + t->row_tokens.size()) *
                              (int64_t)sizeof(int32_t) +
                          (int64_t)(t->segments.size() * sizeof(Item::Segment));
    std::lock_guard<std::mutex> lk(mu_);
    if (bytes > max_bytes_) return;
    if (auto m = memo_.find(k); m != memo_.end()) {
        bytes_ -= m->second->bytes;
        lru_.erase(m->second);
        memo_.erase(m);
    }
    Entry e;
    e.is_rows = false;
    e.pk = k;
    e.tmpl = std::move(t);
    e.bytes = bytes;
    lru_.push_front(std::move(e));
    memo_[k] = lru_.begin();
    bytes_ += bytes;
    evict_locked();
}

void group_encodes(std::vector<std::shared_ptr<Item>>* items, MediaCache* cache,
                   EncodeGroups* out) {
    *out = EncodeGroups{};
    std::unordered_map<RowsKey, size_t, RowsKeyHash> by_key;
    for (std::shared_ptr<Item>& ip : *items) {
        Item& it = *ip;
        if (it.encoded) continue;
        /* Only the queue holds it: its request ended (cancelled, failed) while it waited. */
        if (ip.use_count() == 1) { ++out->dropped; continue; }
        if (cache && cache->attach(it)) { ++out->shared; continue; }
        const auto [k, fresh] = by_key.try_emplace(rows_key(it), out->lead.size());
        if (!fresh) {
            out->follow.emplace_back(std::move(ip), k->second);
            continue;
        }
        out->lead.push_back(std::move(ip));
    }
    items->clear();
}

int64_t settle_encodes(EncodeGroups* g, MediaCache* cache,
                       std::vector<std::shared_ptr<Item>>* left) {
    for (const std::shared_ptr<Item>& ip : g->lead) {
        Item& it = *ip;
        if (it.enc_next < it.n_seg) { left->push_back(ip); continue; }
        it.encoded = true;
        it.pixels.clear();
        it.pixels.shrink_to_fit();
        if (cache) cache->publish(it);
    }
    int64_t served = 0;
    for (auto& [ip, li] : g->follow) {
        const Item& l = *g->lead[li];
        if (!l.encoded) { left->push_back(std::move(ip)); continue; }
        ip->embd = l.embd;
        ip->encoded = true;
        ip->pixels.clear();
        ip->pixels.shrink_to_fit();
        ++served;
    }
    if (cache && served > 0) cache->note_followed(served);
    return served;
}

void MediaCache::note_followed(int64_t n) {
    std::lock_guard<std::mutex> lk(mu_);
    followed_ += n;
}

MediaCache::Stats MediaCache::stats() const {
    std::lock_guard<std::mutex> lk(mu_);
    Stats s;
    s.attached = attached_;
    s.followed = followed_;
    s.prepared = prepared_;
    s.kept_bytes = bytes_;
    s.kept_rows = (int64_t)kept_.size();
    s.live = (int64_t)live_.size();
    return s;
}

}  /* namespace mm */
}  /* namespace rad */
