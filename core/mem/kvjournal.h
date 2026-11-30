/* kvjournal.h -- the durable KV tier's on-disk bookkeeping: an add-only CRC'd journal that says
 * which key sits in which disk slot, the header every disk slot carries, the fingerprint that
 * decides whether a tier written by an earlier process may be served, and the directory gate
 * (lock + fingerprint + quarantine). Host-only, no device code: the disk store (kvdisk.h) and the
 * engine's bringup build on it.
 *
 * ============================== IT HOLDS CONVERSATION CONTENT ON DISK, UNENCRYPTED ==============
 * A KV block is a lossless function of the prompt, and the token ids are stored beside it so a hit
 * can be verified. The directory is made 0700 and every file 0600; there is no encryption.
 * ================================================================================================
 *
 * Journal: fixed 128-byte little-endian records, each CRC32C'd over its first 124 bytes.
 *
 *   ADD    a key now lives in a slot of a store (blocks or snapshots). The last ADD of a key wins
 *          by epoch, and an ADD over a slot evicts whatever key the slot held before.
 *   FREE   the key in that slot is gone. Written and synced BEFORE the slot is overwritten, so a
 *          crash between the two can never leave the journal naming new bytes under an old key.
 *   TOUCH  a hit used the chain ending at this key: the key and every ancestor on disk are stamped.
 *   RESET  everything in the store (or both) before this record is void.
 *
 * Replay never trusts the tail: a partial record, or a run of bad records at the end, is cut off
 * and the file truncated to the last good boundary before anything is appended (an append after a
 * torn tail would misalign every later record). A bad record in the middle is skipped.
 *
 * Every slot also carries its own header (SlotHeader, in the slot's tail padding) with the key,
 * the fingerprint, the token ids and a CRC32C of the payload, so even a journal that disagrees with
 * the slot can only produce a miss.
 */
#pragma once
#include "rad_core.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace rad {

/* ------------------------------------------------------------------ checksums */
/* CRC32C (Castagnoli), SSE4.2 when the CPU has it, a table otherwise. `crc` chains calls. */
uint32_t crc32c(const void* data, size_t n, uint32_t crc = 0);

/* SHA-256, for the fingerprint. */
class Sha256 {
public:
    Sha256();
    void update(const void* data, size_t n);
    void final(uint8_t out[32]);
private:
    void block(const uint8_t* p);
    uint32_t h_[8];
    uint8_t  buf_[64];
    uint64_t len_ = 0;
    size_t   fill_ = 0;
};
std::string sha256_hex(const std::string& s);

/* ------------------------------------------------------------------ keys */
/* A 128-bit key, the same bits as the prefix cache's BlockHash (core/mem/prefix.h); kept separate
 * so this layer has no dependency on the cache. Zero is "no key". */
struct KJKey {
    uint64_t hi = 0, lo = 0;
    bool operator==(const KJKey& o) const { return hi == o.hi && lo == o.lo; }
    bool operator!=(const KJKey& o) const { return !(*this == o); }
    bool valid() const { return hi != 0 || lo != 0; }
};
struct KJKeyHash {
    size_t operator()(const KJKey& k) const { return (size_t)(k.lo ^ (k.hi * 0x9e3779b97f4a7c15ull)); }
};

/* ------------------------------------------------------------------ journal records */
constexpr uint32_t kKJMagic = 0x524a4b52u;   /* "RKJR" little-endian */
constexpr int      kKJTokens = 8;            /* a block entry's token ids; the tier needs block_size <= 8 */

enum class KJKind : uint8_t { Add = 1, Free = 2, Touch = 3, Reset = 4 };
enum KJStore : uint8_t { KJ_BLOCKS = 0, KJ_CKPTS = 1, KJ_ALL = 255 };

struct KJRecord {
    uint32_t magic = kKJMagic;
    uint8_t  kind = 0;
    uint8_t  store = 0;
    uint16_t n_tok = 0;
    int32_t  slot = -1;
    uint32_t pad0 = 0;
    uint64_t epoch = 0;          /* monotonic per tier, persisted through the records themselves */
    uint64_t wall_ns = 0;        /* CLOCK_REALTIME: the last use (ADD: the write; TOUCH: the hit) */
    uint64_t key_hi = 0, key_lo = 0;
    uint64_t par_hi = 0, par_lo = 0;
    int64_t  pos = 0;            /* a snapshot's token position, a block's depth in its chain */
    int32_t  tokens[kKJTokens] = {};
    uint8_t  pad1[20] = {};
    uint32_t crc = 0;            /* crc32c over bytes [0, 124) */

    KJKey key() const { return { key_hi, key_lo }; }
    KJKey parent() const { return { par_hi, par_lo }; }
    void set_key(const KJKey& k) { key_hi = k.hi; key_lo = k.lo; }
    void set_parent(const KJKey& k) { par_hi = k.hi; par_lo = k.lo; }
};
static_assert(sizeof(KJRecord) == 128, "journal records are 128 bytes");

void kj_seal(KJRecord* r);
bool kj_ok(const KJRecord& r);

/* The append-only file. Buffered I/O with explicit fdatasync: records are small and the journal is
 * read once at boot. Not thread-safe; the disk store's writer thread owns it. */
class KVJournal {
public:
    struct ReplayStats {
        int64_t records = 0;      /* good records applied */
        int64_t skipped = 0;      /* bad records in the middle, skipped */
        int64_t torn_bytes = 0;   /* cut off the end: a partial record or a run of bad ones */
        int64_t file_bytes = 0;   /* before the cut */
    };
    ~KVJournal();
    /* Creates the file (0600) when missing. */
    int  open(const std::string& path);
    void close();
    bool is_open() const { return fd_ >= 0; }
    /* Read every record from the start, hand the good ones to `fn` in file order, cut a torn tail
     * and leave the file positioned for append. Call once, before any append. */
    int  replay(const std::function<void(const KJRecord&)>& fn, ReplayStats* st);
    /* Appends sealed copies of `n` records at the end; not durable until sync(). */
    int  append(const KJRecord* recs, size_t n);
    int  sync();
    int64_t size() const { return end_; }
    /* Write `recs` to `path`.new, fsync it, rename it over `path` and fsync the directory: the
     * compaction at boot. The journal must be closed (or reopened after). */
    static int rewrite(const std::string& path, const std::vector<KJRecord>& recs);

private:
    int fd_ = -1;
    int64_t end_ = 0;
    std::string path_;
};

/* ------------------------------------------------------------------ the replayed state */
/* What the journal says is on disk, per store: key -> slot plus what boot rehydration needs. A pure
 * state machine, so replay and the writer agree by construction and tests can drive it. */
struct KJLive {
    KJKey    key, parent;
    int32_t  slot = -1;
    int64_t  pos = 0;            /* snapshot position or block depth */
    uint64_t epoch = 0;
    uint64_t wall_ns = 0;        /* last use, wall clock */
    uint8_t  n_tok = 0;
    int32_t  tokens[kKJTokens] = {};
};

class JournalIndex {
public:
    JournalIndex(int64_t block_slots = 0, int64_t ckpt_slots = 0) { resize(block_slots, ckpt_slots); }
    void resize(int64_t block_slots, int64_t ckpt_slots);
    /* Apply one record. Records naming a slot past the store's size are ignored (a store that
     * shrank). */
    void apply(const KJRecord& r);
    uint64_t max_epoch() const { return max_epoch_; }
    int64_t  live(int store) const { return (int64_t)map_[store].size(); }
    const KJLive* find(int store, const KJKey& k) const;
    const std::unordered_map<KJKey, KJLive, KJKeyHash>& entries(int store) const { return map_[store]; }
    /* The live set as ADD records, for compaction. */
    std::vector<KJRecord> as_records() const;
    int64_t slots(int store) const { return (int64_t)by_slot_[store].size(); }
    /* Key in a slot (invalid key if free). */
    KJKey at(int store, int32_t slot) const;

private:
    void erase(int store, const KJKey& k);
    void stamp_chain(const KJKey& tip, uint64_t wall_ns);
    std::unordered_map<KJKey, KJLive, KJKeyHash> map_[2];
    std::vector<KJKey> by_slot_[2];
    uint64_t max_epoch_ = 0;
};

/* ------------------------------------------------------------------ the slot header */
constexpr uint32_t kSlotMagic = 0x53564b52u;   /* "RKVS" */
constexpr uint16_t kSlotVersion = 1;
constexpr int64_t  kSlotHeaderBytes = 256;

struct SlotHeader {
    uint32_t magic = kSlotMagic;
    uint16_t version = kSlotVersion;
    uint8_t  kind = 0;              /* KJ_BLOCKS or KJ_CKPTS */
    uint8_t  n_tok = 0;
    uint64_t payload_bytes = 0;
    uint8_t  fp[16] = {};
    uint64_t key_hi = 0, key_lo = 0, par_hi = 0, par_lo = 0;
    int64_t  pos = 0;
    int32_t  tokens[16] = {};
    uint64_t epoch = 0;
    uint32_t payload_crc = 0;
    uint8_t  pad[104] = {};
    uint32_t hdr_crc = 0;           /* crc32c over bytes [0, 252) */
};
static_assert(sizeof(SlotHeader) == kSlotHeaderBytes, "slot headers are 256 bytes");

/* A slot of `pitch` bytes: payload at the start, the header in the last kSlotHeaderBytes. The
 * pitch is align_up(payload + header, 4096) (slot_pitch), so the slot is O_DIRECT-sized. */
inline int64_t slot_pitch(int64_t payload) {
    return (payload + kSlotHeaderBytes + 4095) / 4096 * 4096;
}
/* Fill and seal the header at the end of `slot` (computes the payload CRC over `payload` bytes). */
void slot_seal(void* slot, int64_t pitch, int64_t payload, uint8_t kind, const uint8_t fp[16],
               const KJKey& key, const KJKey& parent, int64_t pos, const int32_t* toks,
               int n_tok, uint64_t epoch);
/* Why a slot read back is not the one asked for; 0 when it is. */
enum SlotVerdict : int {
    SLOT_OK = 0, SLOT_BAD_HEADER = 1, SLOT_WRONG_FP = 2, SLOT_WRONG_KEY = 3, SLOT_WRONG_TOKENS = 4,
    SLOT_BAD_PAYLOAD = 5,
};
int slot_verify(const void* slot, int64_t pitch, int64_t payload, uint8_t kind,
                const uint8_t fp[16], const KJKey& key, int64_t pos, const int32_t* toks,
                int n_tok);
const char* slot_verdict_name(int v);

/* ------------------------------------------------------------------ the fingerprint */
/* Every setting that changes a cached block's or snapshot's bytes, as ordered key=value fields.
 * Its SHA-256 gates the tier at boot; its first 16 bytes go in every slot header. */
struct TierFingerprint {
    std::vector<std::pair<std::string, std::string>> fields;
    void add(const std::string& k, const std::string& v) { fields.push_back({ k, v }); }
    std::string canonical() const;      /* "k=v\n" per field, in order */
    std::string sha_hex() const;
    void fp16(uint8_t out[16]) const;
    /* tier.json: format, sha256 and the fields, for a human. */
    std::string json() const;
};
/* The "sha256" value of a tier.json, or "" if absent or unreadable. */
std::string tier_json_sha(const std::string& text);

/* Write a file atomically: tmp + fsync + rename + fsync of the directory. Mode 0600. */
int write_file_atomic(const std::string& path, const std::string& data);

/* ------------------------------------------------------------------ the directory gate */
/* Opens (makes, 0700) `dir`, takes an exclusive non-blocking flock on dir/LOCK, and compares
 * dir/tier.json with `fp`. A mismatch (or no tier.json beside an existing journal) renames the
 * journal to journal.quarantined-<unix seconds> and writes the new tier.json: the tier starts cold.
 * The data files are kept for reuse. */
struct TierGate {
    int  lock_fd = -1;
    bool cold = false;              /* the journal must not be replayed (missing or quarantined) */
    std::string quarantined;        /* path the old journal went to, if any */
    std::string why;                /* for the log */
};
/* RAD_OK, RAD_E_STATE when another process holds the lock, RAD_E_IO otherwise. */
int tier_gate_open(const std::string& dir, const TierFingerprint& fp, TierGate* out);
void tier_gate_close(TierGate* g);

uint64_t wall_ns_now();

}  /* namespace rad */
