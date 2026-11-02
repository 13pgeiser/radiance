/* cache.h -- what the encoder already computed, by content, and media already prepared, by its
 * bytes (spec §11).
 *
 * A client resends every picture of a conversation with every turn, and one picture can reach the
 * server in several requests at once. Two costs need not be paid again:
 *
 *   - The tower pass. An item's rows are a function of its encoder input, which RowsKey names: the
 *     content key (patches, grid, tiling, kind) and the rest of what the pass's staging reads from
 *     the item. Items with one key take one buffer (Rows is shared). The index of rows some item
 *     still holds is always kept: it costs a map entry a picture and no memory the items do not
 *     hold anyway, and it is what lets two live requests with one picture run the tower once.
 *     Keeping rows after every item holding them is gone is --mm-cache-mib's, off by default,
 *     because it trades host memory for passes.
 *
 *   - The host processing on the request's worker (decode, resample, patch staging, the content
 *     key), tens of milliseconds a picture, one picture after another. With --mm-cache-mib,
 *     MultimodalBridge looks the bytes and every processing option up here first (`prepared`),
 *     and when the rows of what they made are still kept it gets a fresh item that is already
 *     encoded, its patches never made.
 *
 * Neither changes what a request computes: a key names the encoder's whole input, and the rows a
 * key gets are rows the tower made from that input. Which pass made them can move their last bits
 * where a kernel's rounding depends on the pass's size, as it already depends on what else is
 * queued with a picture; the prefix cache accepts the same when it serves the KV computed from one
 * encoding to every request with the key.
 *
 * Thread safe: request workers look prepared media up while the step thread admits and encodes.
 */
#pragma once
#include "mm/processor.h"

#include <cstdint>
#include <list>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <utility>
#include <vector>

namespace rad {
namespace mm {

/* The identity of an encoder input. `hi`/`lo` are the item's content key; `geo` folds in what the
 * staging reads besides the patches (Item::coords and the segment table: an audio clip's real and
 * staged frames, the patch order, the rows a segment makes), which the content key leaves out. */
struct RowsKey {
    uint64_t hi = 0, lo = 0, geo = 0;
    bool operator==(const RowsKey&) const = default;
};
struct RowsKeyHash {
    size_t operator()(const RowsKey& k) const {
        return (size_t)(k.hi ^ (k.lo * 0x9e3779b97f4a7c15ull) ^ (k.geo * 0xc2b2ae3d27d4eb4full));
    }
};
RowsKey rows_key(const Item& it);

/* A 128-bit hash: two independent 64-bit lanes, as the content key's. The memo below serves one
 * picture's processing for another on a collision, so 64 bits are not enough. */
struct Hash128 {
    uint64_t hi = 0, lo = 0;
    bool operator==(const Hash128&) const = default;
};
struct Hash128Hash {
    size_t operator()(const Hash128& k) const {
        return (size_t)(k.hi ^ (k.lo * 0x9e3779b97f4a7c15ull));
    }
};
uint64_t mix64(uint64_t x);
Hash128  hash128(const void* p, size_t n, uint64_t seed);

class MediaCache {
public:
    /* `n_embd_image` and `n_embd_audio` are the row widths of the program's two encoders (0 for
     * one it does not declare); `max_bytes` is what may be kept past the items holding it
     * (--mm-cache-mib), 0 for nothing. */
    MediaCache(int64_t n_embd_image, int64_t n_embd_audio, int64_t max_bytes);

    bool    retains() const { return max_bytes_ > 0; }
    int64_t max_bytes() const { return max_bytes_; }

    /* An unencoded item whose rows exist: kept here, or held by a live item with its key (the same
     * picture in another request). The rows are attached, the item marked encoded and its patches
     * dropped, as an item the engine encodes is. The caller owns the item (the step thread, for a
     * queued request's). */
    bool attach(Item& it);
    /* An item just encoded: its rows are indexed for later items with its key and, when the cache
     * retains, kept until the budget needs the room. */
    void publish(const Item& it);

    /* The prepared-media memo, used only when the cache retains. `remember` keeps what a
     * processing call made from bytes hashed as `k` (bytes and every option the processor read),
     * without its patches (it.pixels is moved aside for the copy and put back, so the caller must
     * not share `it` yet); `prepared` returns a fresh item from it with its rows attached, or null
     * when the memo has nothing for `k` or the rows are no longer kept, and the bytes must be
     * processed again. */
    std::shared_ptr<Item> prepared(const Hash128& k);
    void                  remember(const Hash128& k, Item& it);

    struct Stats {
        int64_t attached = 0;        /* items that got earlier rows instead of a pass */
        int64_t followed = 0;        /* items that took the rows of a pass run for their twin */
        int64_t prepared = 0;        /* processing calls the memo answered */
        int64_t kept_bytes = 0;      /* rows and templates kept, against max_bytes */
        int64_t kept_rows = 0;       /* row buffers kept */
        int64_t live = 0;            /* keys in the live index, expired ones included */
    };
    Stats stats() const;
    /* `n` items took rows a pass made for another item of their key in the same call
     * (settle_encodes). */
    void note_followed(int64_t n);

private:
    struct Entry {
        bool                        is_rows = true;
        RowsKey                     rk;
        Hash128                     pk;
        Rows                        rows;
        std::shared_ptr<const Item> tmpl;
        int64_t                     bytes = 0;
    };
    using Lru = std::list<Entry>;
    struct Live {
        std::weak_ptr<uint16_t[]> buf;
        int64_t                   n = 0;
    };

    int64_t width(const Item& it) const {
        return it.kind == Kind::Audio ? n_embd_audio_ : n_embd_image_;
    }
    /* With mu_ held: the rows for `k` of `n` elements, kept or live, or empty. */
    Rows find_locked(const RowsKey& k, int64_t n);
    void keep_locked(const RowsKey& k, const Rows& r);
    void evict_locked();

    const int64_t n_embd_image_, n_embd_audio_, max_bytes_;
    mutable std::mutex mu_;
    Lru lru_;                                                   /* most recent first */
    std::unordered_map<RowsKey, Lru::iterator, RowsKeyHash> kept_;
    std::unordered_map<Hash128, Lru::iterator, Hash128Hash> memo_;
    std::unordered_map<RowsKey, Live, RowsKeyHash>          live_;
    size_t  sweep_at_ = 256;
    int64_t bytes_ = 0;
    int64_t attached_ = 0, followed_ = 0, prepared_ = 0;
};

/* What an encoder call (Engine::run_encodes) does with the items it took off the queue. */
struct EncodeGroups {
    /* The items that run passes, in queue order. */
    std::vector<std::shared_ptr<Item>> lead;
    /* Items with the key of `lead[second]`: they take its rows once it is encoded, and run no pass
     * of their own. */
    std::vector<std::pair<std::shared_ptr<Item>, size_t>> follow;
    int64_t dropped = 0;       /* held by nothing but the queue: their requests ended */
    int64_t shared = 0;        /* given rows that exist already, live or kept */
};

/* Sorts the queue a call took (`*items`, left empty) into what to encode and what to share: an
 * encoded item is skipped; one only the queue holds is dropped (its request was cancelled or
 * failed while it waited); one whose rows exist takes them (`cache`, when there is one); of the
 * rest, the first item of each RowsKey leads and the others follow it, so one content queued twice
 * runs one pass. */
void group_encodes(std::vector<std::shared_ptr<Item>>* items, MediaCache* cache, EncodeGroups* out);

/* After the call's passes: a leader whose segments are all encoded (Item::enc_next past the last)
 * is marked encoded, drops its patches and publishes its rows to `cache`, and its followers take
 * the rows too. What is not done -- a leader a pass budget left part encoded, and the followers
 * behind it -- is appended to `*left` in queue order, leaders first, for the next call. Returns
 * how many followers took rows. */
int64_t settle_encodes(EncodeGroups* g, MediaCache* cache,
                       std::vector<std::shared_ptr<Item>>* left);

}  /* namespace mm */
}  /* namespace rad */
