/* encoder_cache.cpp -- bounded cross-request multimodal encoder output LRU cache. */
#include "mm/encoder_cache.h"
#include "util/simd.h"

#include <climits>
#include <cstring>

namespace rad {
namespace mm {

namespace {

inline uint64_t mix64(uint64_t x) noexcept {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ull;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}

void hash_bytes_128(const uint8_t* p, size_t n, uint64_t seed_a, uint64_t seed_b,
                    uint64_t* out_hi, uint64_t* out_lo) noexcept {
    uint64_t a = seed_a;
    uint64_t b = seed_b;
    uint64_t lane[8] = {
        0xc2b2ae3d27d4eb4full,       0x9e3779b185ebca87ull,
        0xc2b2ae3d27d4eb4full ^ n,   0x165667b19e3779f9ull,
        0x85ebca77c2b2ae63ull,       0x27d4eb2f165667c5ull,
        0x9e3779b97f4a7c15ull ^ n,   0x94d049bb133111ebull
    };
    const size_t stripes = n / 64;
    if (stripes > 0) simd::stripe_acc_u64x8(lane, p, stripes);
    for (int j = 0; j < 8; ++j) {
        a = mix64(a ^ lane[j]) + (uint64_t)j;
        b = mix64(b + lane[j]) ^ (uint64_t)(j + 8);
    }
    size_t i = stripes * 64;
    for (; i + 16 <= n; i += 16) {
        uint64_t w0 = 0, w1 = 0;
        std::memcpy(&w0, p + i, 8);
        std::memcpy(&w1, p + i + 8, 8);
        a = mix64(a ^ w0) + w1;
        b = mix64(b ^ w1) ^ w0;
    }
    for (; i < n; ++i) {
        a = mix64(a ^ p[i]);
        b = mix64(b + p[i]);
    }
    *out_hi = mix64(a ^ (uint64_t)n);
    *out_lo = mix64(b + (uint64_t)n);
}

inline uint64_t fold64(uint64_t h, uint64_t v) noexcept {
    return mix64(h ^ mix64(v + 0x9e3779b97f4a7c15ull));
}

}  /* namespace */

EncoderCacheKey EncoderCache::make_key(const Item& it, const RadEncoderDecl& enc,
                                       const std::string& enc_name) {
    EncoderCacheKey k{};
    if (it.key_hi == 0 && it.key_lo == 0 && it.pixels.empty()) return k;
    if (enc.n_embd <= 0 || enc.n_aux < 0 || enc.n_aux > RAD_ENCODER_MAX_AUX) return k;

    int64_t out_rows = 0;
    if (!it.types.empty()) {
        if (enc.n_aux > 0) return k;
        if (it.expand.size() != it.types.size()) return k;
        out_rows = (int64_t)it.expand.size();
    } else {
        if (!it.segments.empty() && it.rows_h > 0 && it.grid_h < it.rows_h) return k;
        out_rows = it.n_rows();
    }
    if (out_rows <= 0) return k;
    const int64_t planes = 1 + (int64_t)enc.n_aux;
    if (enc.n_embd > INT64_MAX / (int64_t)sizeof(uint16_t) / planes) return k;
    const int64_t denom = enc.n_embd * (int64_t)sizeof(uint16_t) * planes;
    if (out_rows > INT64_MAX / denom) return k;

    k.kind = (int32_t)it.kind;
    k.grid_t = it.grid_t;
    k.grid_h = it.grid_h;
    k.grid_w = it.grid_w;
    k.n_seg = it.n_seg;
    k.seg_rows = it.seg_rows;
    k.rows_h = it.rows_h;
    k.rows_w = it.rows_w;
    k.valid = it.valid;
    k.chunk_staged = it.chunk_staged;
    k.chunk_read = it.chunk_read;
    k.seg_prefix = it.seg_prefix;
    k.n_patch = it.n_patch;
    k.patch_dim = it.patch_dim;
    k.n_embd = enc.n_embd;
    k.n_aux = enc.n_aux;
    k.expected_embd_elems = out_rows * enc.n_embd;
    k.flags = (uint8_t)((it.patch_raster ? 1u : 0u) |
                        (it.prefix_at_origin ? 2u : 0u) |
                        (!it.types.empty() ? 4u : 0u) |
                        (enc.one_grid != 0 ? 8u : 0u) |
                        (enc.bidirectional != 0 ? 16u : 0u));

    /* Primary 128-bit content hash: use Processor's precomputed 128-bit patch key when present,
     * otherwise hash the raw preprocessed pixel/frame buffer directly. */
    if (it.key_hi != 0 || it.key_lo != 0) {
        k.hash_hi = it.key_hi;
        k.hash_lo = it.key_lo;
    } else {
        const uint8_t* bytes = reinterpret_cast<const uint8_t*>(it.pixels.data());
        const size_t nbytes = it.pixels.size() * sizeof(uint16_t);
        const uint64_t sa = 0x6a09e667f3bcc908ull ^
                            mix64(((uint64_t)(uint32_t)it.grid_t << 42) ^
                                  ((uint64_t)(uint32_t)it.grid_h << 21) ^
                                  (uint64_t)(uint32_t)it.grid_w);
        const uint64_t sb = 0xbb67ae8584caa73bull ^ mix64((uint64_t)(uint32_t)it.kind + 1u);
        hash_bytes_128(bytes, nbytes, sa, sb, &k.hash_hi, &k.hash_lo);
        if (k.hash_hi == 0 && k.hash_lo == 0) k.hash_lo = 1;
    }

    /* Fold segment layout, typed span layout, and encoder configuration into meta_hash so
     * differing tilings, typed spans, or encoder configs never alias. */
    uint64_t mh = 0x517cc1b727220a95ull;
    mh = fold64(mh, (uint64_t)it.segments.size());
    for (const Item::Segment& sg : it.segments) {
        mh = fold64(mh, ((uint64_t)(uint32_t)sg.h << 32) | (uint32_t)sg.w);
        mh = fold64(mh, (uint64_t)sg.patch0 ^ (sg.sep ? 0x100000001ull : 0ull));
    }
    mh = fold64(mh, (uint64_t)it.types.size());
    if (!it.types.empty()) {
        uint64_t thi = 0, tlo = 0;
        hash_bytes_128(it.types.data(), it.types.size(), 0x3c6ef372fe94f82bull,
                       0xa54ff53a5f1d36f1ull, &thi, &tlo);
        mh = fold64(mh, thi);
        mh = fold64(mh, tlo);
        mh = fold64(mh, (uint64_t)it.expand.size());
    }
    mh = fold64(mh, (uint64_t)enc.modalities);
    mh = fold64(mh, (uint64_t)enc.patch_dim);
    mh = fold64(mh, (uint64_t)enc.merge);
    mh = fold64(mh, (uint64_t)enc.max_patches);
    mh = fold64(mh, (uint64_t)enc.n_embd);
    mh = fold64(mh, (uint64_t)enc.n_aux);
    mh = fold64(mh, (uint64_t)enc.one_grid);
    mh = fold64(mh, (uint64_t)enc.bidirectional);
    mh = fold64(mh, (uint64_t)enc.span_rows);
    if (!enc_name.empty()) {
        uint64_t nhi = 0, nlo = 0;
        hash_bytes_128(reinterpret_cast<const uint8_t*>(enc_name.data()), enc_name.size(),
                       0x510e527fade682d1ull, 0x9b05688c2b3e6c1full, &nhi, &nlo);
        mh = fold64(mh, nhi);
        mh = fold64(mh, nlo);
    }
    k.meta_hash = mh;
    return k;
}

size_t EncoderCache::payload_bytes(const std::vector<uint16_t>& embd,
                                   const std::vector<std::vector<uint16_t>>& aux_embd) {
    size_t total = embd.size() * sizeof(uint16_t);
    for (const auto& plane : aux_embd) {
        const size_t pb = plane.size() * sizeof(uint16_t);
        if (pb > SIZE_MAX - total) return SIZE_MAX;
        total += pb;
    }
    return total;
}

void EncoderCache::evict_until_locked(size_t target_bytes) {
    while (used_bytes_ > target_bytes && !lru_.empty()) {
        const Entry& victim = lru_.back();
        const size_t vbytes = victim.payload ? victim.payload->bytes : 0;
        map_.erase(victim.key);
        used_bytes_ = used_bytes_ >= vbytes ? used_bytes_ - vbytes : 0;
        ++evictions_;
        evicted_bytes_ += vbytes;
        lru_.pop_back();
    }
}

void EncoderCache::set_max_bytes(size_t max_bytes) {
    std::lock_guard<std::mutex> lk(mu_);
    max_bytes_ = max_bytes;
    if (max_bytes_ == 0) {
        map_.clear();
        lru_.clear();
        used_bytes_ = 0;
    } else {
        evict_until_locked(max_bytes_);
    }
}

size_t EncoderCache::max_bytes() const {
    std::lock_guard<std::mutex> lk(mu_);
    return max_bytes_;
}

void EncoderCache::clear() {
    std::lock_guard<std::mutex> lk(mu_);
    map_.clear();
    lru_.clear();
    used_bytes_ = 0;
}

bool EncoderCache::contains(const EncoderCacheKey& key) const {
    if (!key.valid_key()) return false;
    std::lock_guard<std::mutex> lk(mu_);
    if (max_bytes_ == 0) return false;
    auto it = map_.find(key);
    if (it == map_.end()) return false;
    const std::shared_ptr<const Payload>& p = it->second->payload;
    return p && (int64_t)p->embd.size() == key.expected_embd_elems &&
           (int32_t)p->aux_embd.size() == key.n_aux;
}

bool EncoderCache::lookup(const EncoderCacheKey& key, Item* dst, bool count_miss) {
    if (!dst || !key.valid_key()) return false;
    std::shared_ptr<const Payload> hit;
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (max_bytes_ == 0) {
            if (count_miss) ++misses_;
            return false;
        }
        auto it = map_.find(key);
        if (it == map_.end()) {
            if (count_miss) ++misses_;
            return false;
        }
        const std::shared_ptr<const Payload>& p = it->second->payload;
        if (!p || (int64_t)p->embd.size() != key.expected_embd_elems ||
            (int32_t)p->aux_embd.size() != key.n_aux) {
            if (count_miss) ++misses_;
            return false;
        }
        lru_.splice(lru_.begin(), lru_, it->second);
        hit = p;
        ++hits_;
        hit_bytes_ += p->bytes;
    }
    dst->embd = hit->embd;
    dst->aux_embd = hit->aux_embd;
    return true;
}

bool EncoderCache::insert(const EncoderCacheKey& key, const std::vector<uint16_t>& embd,
                          const std::vector<std::vector<uint16_t>>& aux_embd) {
    if (!key.valid_key()) return false;
    if ((int64_t)embd.size() != key.expected_embd_elems) return false;
    if ((int32_t)aux_embd.size() != key.n_aux) return false;
    for (const auto& plane : aux_embd) {
        if (plane.size() != embd.size()) return false;
    }
    const size_t bytes = payload_bytes(embd, aux_embd);
    if (bytes == 0 || bytes == SIZE_MAX) return false;

    /* Quick budget check before allocating payload copies. */
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (max_bytes_ == 0 || bytes > max_bytes_) return false;
    }

    auto payload = std::make_shared<Payload>();
    payload->embd = embd;
    payload->aux_embd = aux_embd;
    payload->bytes = bytes;

    std::lock_guard<std::mutex> lk(mu_);
    if (max_bytes_ == 0 || bytes > max_bytes_) return false;
    auto existing = map_.find(key);
    if (existing != map_.end()) {
        const size_t old_bytes = existing->second->payload ? existing->second->payload->bytes : 0;
        used_bytes_ = used_bytes_ >= old_bytes ? used_bytes_ - old_bytes : 0;
        lru_.erase(existing->second);
        map_.erase(existing);
    }
    if (bytes <= max_bytes_) {
        evict_until_locked(max_bytes_ - bytes);
    }
    /* Reserve and rollback on throw so map_.emplace can never orphan a list node on bad_alloc. */
    map_.reserve(map_.size() + 1);
    lru_.push_front(Entry{ key, std::move(payload) });
    try {
        map_.emplace(key, lru_.begin());
    } catch (...) {
        lru_.pop_front();
        throw;
    }
    used_bytes_ += bytes;
    return true;
}

EncoderCache::Stats EncoderCache::stats() const {
    std::lock_guard<std::mutex> lk(mu_);
    Stats s;
    s.hits = hits_;
    s.misses = misses_;
    s.evictions = evictions_;
    s.entries = (int64_t)map_.size();
    s.used_bytes = used_bytes_;
    s.max_bytes = max_bytes_;
    s.hit_bytes = hit_bytes_;
    s.evicted_bytes = evicted_bytes_;
    return s;
}

}  /* namespace mm */
}  /* namespace rad */
