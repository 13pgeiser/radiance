/* encoder_cache.h -- bounded cross-request LRU cache for multimodal encoder outputs (spec §11).
 *
 * Vision and audio encoder outputs are a pure function of an Item's preprocessed patches,
 * geometry/modality flags and the active encoder declaration. Caching the host-resident bf16
 * embedding rows (and any DeepStack auxiliary tap planes) by a strong content + geometry +
 * encoder-config key lets repeated media across turns or requests skip the vision/audio tower
 * even when KV prefix caching cannot reuse the prompt position.
 *
 * Thread safety: an internal mutex guards the LRU list and lookup table. Cached payloads are
 * immutable and shared via std::shared_ptr<const Payload>, so lookup copies into the caller's
 * Item outside the lock without risking use-after-free on concurrent eviction.
 */
#pragma once
#include "mm/processor.h"
#include "rad_builder.h"

#include <cstddef>
#include <cstdint>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace rad {
namespace mm {

struct EncoderCacheKey {
    uint64_t hash_hi = 0;
    uint64_t hash_lo = 0;
    uint64_t meta_hash = 0;
    int32_t  kind = 0;
    int32_t  grid_t = 0;
    int32_t  grid_h = 0;
    int32_t  grid_w = 0;
    int32_t  n_seg = 0;
    int32_t  seg_rows = 0;
    int32_t  rows_h = 0;
    int32_t  rows_w = 0;
    int32_t  valid = 0;
    int32_t  chunk_staged = 0;
    int32_t  chunk_read = 0;
    int32_t  seg_prefix = 0;
    int64_t  n_patch = 0;
    int64_t  patch_dim = 0;
    int64_t  n_embd = 0;
    int32_t  n_aux = 0;
    int64_t  expected_embd_elems = 0;
    uint8_t  flags = 0;

    bool valid_key() const {
        return (hash_hi != 0 || hash_lo != 0) && expected_embd_elems > 0 && n_embd > 0 &&
               n_aux >= 0 && n_aux <= RAD_ENCODER_MAX_AUX;
    }

    bool operator==(const EncoderCacheKey& o) const = default;
};

struct EncoderCacheKeyHash {
    size_t operator()(const EncoderCacheKey& k) const noexcept {
        uint64_t h = k.hash_hi ^ (k.hash_lo * 0x9e3779b97f4a7c15ull) ^
                     (k.meta_hash * 0xc2b2ae3d27d4eb4full);
        h ^= (uint64_t)(uint32_t)k.kind << 1;
        h ^= (uint64_t)k.expected_embd_elems * 0x165667b19e3779f9ull;
        h ^= (uint64_t)k.n_embd * 0x85ebca77c2b2ae63ull;
        h ^= h >> 33;
        return (size_t)h;
    }
};

class EncoderCache {
public:
    static constexpr size_t kDefaultMaxBytes = (size_t)256 << 20;   /* 256 MiB */

    struct Stats {
        int64_t hits = 0;
        int64_t misses = 0;
        int64_t evictions = 0;
        int64_t entries = 0;
        size_t  used_bytes = 0;
        size_t  max_bytes = 0;
        size_t  hit_bytes = 0;
        size_t  evicted_bytes = 0;
    };

    explicit EncoderCache(size_t max_bytes = kDefaultMaxBytes) : max_bytes_(max_bytes) {}

    /* Build a cache key from the item's preprocessed patches/content hash, geometry, modality,
     * segment/type layout, and the target encoder declaration. Returns an invalid key
     * (!valid_key()) for uncacheable items (e.g. empty synthetic items with zero content key or
     * overflow/invalid encoder dimensions). */
    static EncoderCacheKey make_key(const Item& it, const RadEncoderDecl& enc,
                                    const std::string& enc_name = std::string());

    /* Update the byte budget (0 disables caching and clears all entries). Evicts LRU entries
     * until used_bytes <= max_bytes. */
    void set_max_bytes(size_t max_bytes);
    size_t max_bytes() const;

    /* Drop all cached entries without resetting cumulative hit/miss/eviction counters. */
    void clear();

    /* Side-effect-free existence check: returns true iff `key` has a valid cached payload without
     * mutating LRU order or hit/miss statistics. */
    bool contains(const EncoderCacheKey& key) const;

    /* Look up `key`. On hit, populates `dst->embd` and `dst->aux_embd` with exact copies of the
     * cached bf16 buffers, promotes the entry to MRU, and returns true. Does not mutate
     * `dst->encoded` or `dst->pixels`; callers decide when to mark the item encoded. When
     * `count_miss` is false, a miss does not increment the miss counter (useful for secondary
     * lookups after an earlier probe already counted the miss). */
    bool lookup(const EncoderCacheKey& key, Item* dst, bool count_miss = true);

    /* Insert encoded output rows (`embd` and `aux_embd`) under `key`. Evicts LRU entries as needed
     * to stay within `max_bytes`. Returns false without evicting existing entries if caching is
     * disabled, the entry is invalid, or the entry alone exceeds `max_bytes`. */
    bool insert(const EncoderCacheKey& key, const std::vector<uint16_t>& embd,
                const std::vector<std::vector<uint16_t>>& aux_embd);

    Stats stats() const;

private:
    struct Payload {
        std::vector<uint16_t>              embd;
        std::vector<std::vector<uint16_t>> aux_embd;
        size_t                             bytes = 0;
    };
    struct Entry {
        EncoderCacheKey              key;
        std::shared_ptr<const Payload> payload;
    };

    static size_t payload_bytes(const std::vector<uint16_t>& embd,
                                const std::vector<std::vector<uint16_t>>& aux_embd);
    void evict_until_locked(size_t target_bytes);

    mutable std::mutex mu_;
    size_t max_bytes_ = kDefaultMaxBytes;
    size_t used_bytes_ = 0;
    std::list<Entry> lru_;   /* front = MRU, back = LRU */
    std::unordered_map<EncoderCacheKey, std::list<Entry>::iterator, EncoderCacheKeyHash> map_;
    int64_t hits_ = 0;
    int64_t misses_ = 0;
    int64_t evictions_ = 0;
    size_t  hit_bytes_ = 0;
    size_t  evicted_bytes_ = 0;
};

}  /* namespace mm */
}  /* namespace rad */
