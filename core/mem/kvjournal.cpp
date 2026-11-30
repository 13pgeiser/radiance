#include "mem/kvjournal.h"

#include "rad_internal.h"

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <ctime>

#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>

#if defined(__x86_64__)
#include <nmmintrin.h>
#endif

namespace rad {

/* ------------------------------------------------------------------ CRC32C */
namespace {

struct Crc32cTable {
    uint32_t t[8][256];
    Crc32cTable() {
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) c = (c >> 1) ^ (0x82F63B78u & (0u - (c & 1u)));
            t[0][i] = c;
        }
        for (uint32_t i = 0; i < 256; ++i)
            for (int s = 1; s < 8; ++s) t[s][i] = (t[s - 1][i] >> 8) ^ t[0][t[s - 1][i] & 0xff];
    }
};
const Crc32cTable& crc_table() { static const Crc32cTable t; return t; }

uint32_t crc32c_table(const uint8_t* p, size_t n, uint32_t c) {
    const Crc32cTable& T = crc_table();
    while (n >= 8) {
        uint64_t v;
        std::memcpy(&v, p, 8);
        v ^= c;
        c = T.t[7][v & 0xff] ^ T.t[6][(v >> 8) & 0xff] ^ T.t[5][(v >> 16) & 0xff] ^
            T.t[4][(v >> 24) & 0xff] ^ T.t[3][(v >> 32) & 0xff] ^ T.t[2][(v >> 40) & 0xff] ^
            T.t[1][(v >> 48) & 0xff] ^ T.t[0][v >> 56];
        p += 8; n -= 8;
    }
    while (n--) c = (c >> 8) ^ T.t[0][(c ^ *p++) & 0xff];
    return c;
}

#if defined(__x86_64__)
__attribute__((target("sse4.2")))
uint32_t crc32c_hw(const uint8_t* p, size_t n, uint32_t c) {
    uint64_t c64 = c;
    while (n >= 8) {
        uint64_t v;
        std::memcpy(&v, p, 8);
        c64 = _mm_crc32_u64(c64, v);
        p += 8; n -= 8;
    }
    uint32_t c32 = (uint32_t)c64;
    while (n--) c32 = _mm_crc32_u8(c32, *p++);
    return c32;
}
bool have_sse42() {
    static const bool b = __builtin_cpu_supports("sse4.2");
    return b;
}
#endif

}  /* namespace */

uint32_t crc32c(const void* data, size_t n, uint32_t crc) {
    uint32_t c = ~crc;
    const uint8_t* p = (const uint8_t*)data;
#if defined(__x86_64__)
    if (have_sse42()) return ~crc32c_hw(p, n, c);
#endif
    return ~crc32c_table(p, n, c);
}

/* ------------------------------------------------------------------ SHA-256 */
namespace {
constexpr uint32_t kK[64] = {
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
};
inline uint32_t rotr(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }
}  /* namespace */

Sha256::Sha256() {
    const uint32_t init[8] = { 0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                               0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19 };
    std::memcpy(h_, init, sizeof h_);
}

void Sha256::block(const uint8_t* p) {
    uint32_t w[64];
    for (int i = 0; i < 16; ++i)
        w[i] = (uint32_t)p[4 * i] << 24 | (uint32_t)p[4 * i + 1] << 16 |
               (uint32_t)p[4 * i + 2] << 8 | (uint32_t)p[4 * i + 3];
    for (int i = 16; i < 64; ++i) {
        const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
        const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = h_[0], b = h_[1], c = h_[2], d = h_[3], e = h_[4], f = h_[5], g = h_[6], h = h_[7];
    for (int i = 0; i < 64; ++i) {
        const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
        const uint32_t ch = (e & f) ^ (~e & g);
        const uint32_t t1 = h + S1 + ch + kK[i] + w[i];
        const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
        const uint32_t mj = (a & b) ^ (a & c) ^ (b & c);
        const uint32_t t2 = S0 + mj;
        h = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
    }
    h_[0] += a; h_[1] += b; h_[2] += c; h_[3] += d; h_[4] += e; h_[5] += f; h_[6] += g; h_[7] += h;
}

void Sha256::update(const void* data, size_t n) {
    const uint8_t* p = (const uint8_t*)data;
    len_ += n;
    while (n > 0) {
        const size_t take = std::min(n, 64 - fill_);
        std::memcpy(buf_ + fill_, p, take);
        fill_ += take; p += take; n -= take;
        if (fill_ == 64) { block(buf_); fill_ = 0; }
    }
}

void Sha256::final(uint8_t out[32]) {
    const uint64_t bits = len_ * 8;
    const uint8_t one = 0x80, zero = 0;
    update(&one, 1);
    while (fill_ != 56) update(&zero, 1);
    uint8_t lb[8];
    for (int i = 0; i < 8; ++i) lb[i] = (uint8_t)(bits >> (56 - 8 * i));
    update(lb, 8);
    for (int i = 0; i < 8; ++i) {
        out[4 * i] = (uint8_t)(h_[i] >> 24); out[4 * i + 1] = (uint8_t)(h_[i] >> 16);
        out[4 * i + 2] = (uint8_t)(h_[i] >> 8); out[4 * i + 3] = (uint8_t)h_[i];
    }
}

std::string sha256_hex(const std::string& s) {
    Sha256 h;
    h.update(s.data(), s.size());
    uint8_t d[32];
    h.final(d);
    static const char* hx = "0123456789abcdef";
    std::string out(64, '0');
    for (int i = 0; i < 32; ++i) { out[2 * i] = hx[d[i] >> 4]; out[2 * i + 1] = hx[d[i] & 15]; }
    return out;
}

uint64_t wall_ns_now() {
    struct timespec ts{};
    clock_gettime(CLOCK_REALTIME, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

/* ------------------------------------------------------------------ records */

void kj_seal(KJRecord* r) {
    r->magic = kKJMagic;
    r->crc = crc32c(r, offsetof(KJRecord, crc));
}

bool kj_ok(const KJRecord& r) {
    return r.magic == kKJMagic && r.kind >= (uint8_t)KJKind::Add && r.kind <= (uint8_t)KJKind::Reset &&
           r.crc == crc32c(&r, offsetof(KJRecord, crc));
}

/* ------------------------------------------------------------------ the journal file */

KVJournal::~KVJournal() { close(); }

int KVJournal::open(const std::string& path) {
    close();
    fd_ = ::open(path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0600);
    if (fd_ < 0) {
        RAD_ERR("kv journal: cannot open %s: %s", path.c_str(), std::strerror(errno));
        return RAD_E_IO;
    }
    path_ = path;
    struct stat st{};
    end_ = ::fstat(fd_, &st) == 0 ? (int64_t)st.st_size : 0;
    return RAD_OK;
}

void KVJournal::close() {
    if (fd_ >= 0) ::close(fd_);
    fd_ = -1;
    end_ = 0;
}

int KVJournal::replay(const std::function<void(const KJRecord&)>& fn, ReplayStats* st) {
    if (fd_ < 0) return RAD_E_STATE;
    ReplayStats s;
    struct stat sb{};
    if (::fstat(fd_, &sb) != 0) return RAD_E_IO;
    s.file_bytes = (int64_t)sb.st_size;
    const int64_t n_rec = s.file_bytes / (int64_t)sizeof(KJRecord);
    /* Read in 1 MiB slices. Bad records are only counted as skipped once a good one follows them;
     * a bad run at the end is the torn tail. */
    constexpr int64_t kSlice = 8192;
    std::vector<KJRecord> buf((size_t)kSlice);
    int64_t last_good = -1, bad_run = 0;
    for (int64_t at = 0; at < n_rec;) {
        const int64_t take = std::min<int64_t>(kSlice, n_rec - at);
        const size_t bytes = (size_t)take * sizeof(KJRecord);
        size_t done = 0;
        while (done < bytes) {
            const ssize_t r = ::pread(fd_, (char*)buf.data() + done, bytes - done,
                                      (off_t)(at * (int64_t)sizeof(KJRecord) + (int64_t)done));
            if (r < 0 && errno == EINTR) continue;
            if (r <= 0) return RAD_E_IO;
            done += (size_t)r;
        }
        for (int64_t i = 0; i < take; ++i) {
            const KJRecord& r = buf[(size_t)i];
            if (!kj_ok(r)) { ++bad_run; continue; }
            s.skipped += bad_run;
            bad_run = 0;
            last_good = at + i;
            ++s.records;
            if (fn) fn(r);
        }
        at += take;
    }
    const int64_t keep = (last_good + 1) * (int64_t)sizeof(KJRecord);
    s.torn_bytes = s.file_bytes - keep;
    if (s.torn_bytes > 0) {
        if (::ftruncate(fd_, (off_t)keep) != 0) return RAD_E_IO;
        if (::fdatasync(fd_) != 0) return RAD_E_IO;
    }
    end_ = keep;
    if (st) *st = s;
    return RAD_OK;
}

int KVJournal::append(const KJRecord* recs, size_t n) {
    if (fd_ < 0) return RAD_E_STATE;
    if (n == 0) return RAD_OK;
    std::vector<KJRecord> sealed(recs, recs + n);
    for (KJRecord& r : sealed) kj_seal(&r);
    const size_t bytes = n * sizeof(KJRecord);
    size_t done = 0;
    while (done < bytes) {
        const ssize_t w = ::pwrite(fd_, (const char*)sealed.data() + done, bytes - done,
                                   (off_t)(end_ + (int64_t)done));
        if (w < 0 && errno == EINTR) continue;
        if (w <= 0) {
            /* Whatever landed is a partial record at worst, which the next replay cuts. Keep the
             * end where it was so the next append overwrites it. */
            return RAD_E_IO;
        }
        done += (size_t)w;
    }
    end_ += (int64_t)bytes;
    return RAD_OK;
}

int KVJournal::sync() {
    if (fd_ < 0) return RAD_E_STATE;
    return ::fdatasync(fd_) == 0 ? RAD_OK : RAD_E_IO;
}

static int fsync_dir_of(const std::string& path) {
    const size_t sl = path.find_last_of('/');
    const std::string dir = sl == std::string::npos ? "." : (sl == 0 ? "/" : path.substr(0, sl));
    const int d = ::open(dir.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (d < 0) return RAD_E_IO;
    const int rc = ::fsync(d);
    ::close(d);
    return rc == 0 ? RAD_OK : RAD_E_IO;
}

int write_file_atomic(const std::string& path, const std::string& data) {
    const std::string tmp = path + ".tmp";
    const int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
    if (fd < 0) return RAD_E_IO;
    size_t done = 0;
    while (done < data.size()) {
        const ssize_t w = ::write(fd, data.data() + done, data.size() - done);
        if (w < 0 && errno == EINTR) continue;
        if (w <= 0) { ::close(fd); ::unlink(tmp.c_str()); return RAD_E_IO; }
        done += (size_t)w;
    }
    if (::fsync(fd) != 0) { ::close(fd); ::unlink(tmp.c_str()); return RAD_E_IO; }
    ::close(fd);
    if (::rename(tmp.c_str(), path.c_str()) != 0) { ::unlink(tmp.c_str()); return RAD_E_IO; }
    return fsync_dir_of(path);
}

int KVJournal::rewrite(const std::string& path, const std::vector<KJRecord>& recs) {
    std::string data;
    data.resize(recs.size() * sizeof(KJRecord));
    for (size_t i = 0; i < recs.size(); ++i) {
        KJRecord r = recs[i];
        kj_seal(&r);
        std::memcpy(&data[i * sizeof(KJRecord)], &r, sizeof r);
    }
    return write_file_atomic(path, data);
}

/* ------------------------------------------------------------------ the replayed state */

void JournalIndex::resize(int64_t block_slots, int64_t ckpt_slots) {
    by_slot_[KJ_BLOCKS].assign((size_t)std::max<int64_t>(0, block_slots), KJKey{});
    by_slot_[KJ_CKPTS].assign((size_t)std::max<int64_t>(0, ckpt_slots), KJKey{});
    map_[0].clear();
    map_[1].clear();
}

const KJLive* JournalIndex::find(int store, const KJKey& k) const {
    if (store < 0 || store > 1) return nullptr;
    auto it = map_[store].find(k);
    return it == map_[store].end() ? nullptr : &it->second;
}

KJKey JournalIndex::at(int store, int32_t slot) const {
    if (store < 0 || store > 1 || slot < 0 || (size_t)slot >= by_slot_[store].size()) return {};
    return by_slot_[store][(size_t)slot];
}

void JournalIndex::erase(int store, const KJKey& k) {
    auto it = map_[store].find(k);
    if (it == map_[store].end()) return;
    const int32_t s = it->second.slot;
    if (s >= 0 && (size_t)s < by_slot_[store].size() && by_slot_[store][(size_t)s] == k)
        by_slot_[store][(size_t)s] = KJKey{};
    map_[store].erase(it);
}

void JournalIndex::stamp_chain(const KJKey& tip, uint64_t wall_ns) {
    /* Walk the parents on disk; bounded by the live count so a corrupted cycle cannot loop. */
    KJKey k = tip;
    for (size_t n = 0; k.valid() && n <= map_[KJ_BLOCKS].size(); ++n) {
        auto it = map_[KJ_BLOCKS].find(k);
        auto ck = map_[KJ_CKPTS].find(k);
        if (ck != map_[KJ_CKPTS].end() && ck->second.wall_ns < wall_ns) ck->second.wall_ns = wall_ns;
        if (it == map_[KJ_BLOCKS].end()) break;
        if (it->second.wall_ns < wall_ns) it->second.wall_ns = wall_ns;
        k = it->second.parent;
    }
}

void JournalIndex::apply(const KJRecord& r) {
    if (r.epoch > max_epoch_) max_epoch_ = r.epoch;
    const KJKind kind = (KJKind)r.kind;
    if (kind == KJKind::Reset) {
        for (int s = 0; s < 2; ++s) {
            if (r.store != KJ_ALL && r.store != s) continue;
            map_[s].clear();
            std::fill(by_slot_[s].begin(), by_slot_[s].end(), KJKey{});
        }
        return;
    }
    if (kind == KJKind::Touch) {
        stamp_chain(r.key(), r.wall_ns);
        return;
    }
    if (r.store > 1) return;
    const int s = r.store;
    if (r.slot < 0 || (size_t)r.slot >= by_slot_[s].size()) return;
    const KJKey key = r.key();
    if (kind == KJKind::Free) {
        /* Free whatever the slot holds when the record names no key; else only that key there. */
        const KJKey there = by_slot_[s][(size_t)r.slot];
        if (!there.valid()) return;
        if (key.valid() && there != key) return;
        erase(s, there);
        return;
    }
    if (kind != KJKind::Add || !key.valid()) return;
    auto it = map_[s].find(key);
    if (it != map_[s].end()) {
        /* Duplicate key: the last ADD by epoch wins. */
        if (it->second.epoch > r.epoch) return;
        erase(s, key);
    }
    /* An ADD over an occupied slot evicts its previous key (the FREE should have said so; this is
     * the defence for a journal that lost it). */
    const KJKey prev = by_slot_[s][(size_t)r.slot];
    if (prev.valid()) erase(s, prev);
    KJLive L;
    L.key = key;
    L.parent = r.parent();
    L.slot = r.slot;
    L.pos = r.pos;
    L.epoch = r.epoch;
    L.wall_ns = r.wall_ns;
    L.n_tok = (uint8_t)std::min<int>(r.n_tok, kKJTokens);
    std::memcpy(L.tokens, r.tokens, sizeof L.tokens);
    map_[s].emplace(key, L);
    by_slot_[s][(size_t)r.slot] = key;
}

std::vector<KJRecord> JournalIndex::as_records() const {
    std::vector<KJRecord> out;
    out.reserve(map_[0].size() + map_[1].size());
    for (int s = 0; s < 2; ++s)
        for (const auto& kv : map_[s]) {
            const KJLive& L = kv.second;
            KJRecord r;
            r.kind = (uint8_t)KJKind::Add;
            r.store = (uint8_t)s;
            r.slot = L.slot;
            r.epoch = L.epoch;
            r.wall_ns = L.wall_ns;
            r.set_key(L.key);
            r.set_parent(L.parent);
            r.pos = L.pos;
            r.n_tok = L.n_tok;
            std::memcpy(r.tokens, L.tokens, sizeof r.tokens);
            out.push_back(r);
        }
    /* Epoch order, so a replay of the compacted file applies them as they were written. */
    std::sort(out.begin(), out.end(),
              [](const KJRecord& a, const KJRecord& b) { return a.epoch < b.epoch; });
    return out;
}

/* ------------------------------------------------------------------ the slot header */

void slot_seal(void* slot, int64_t pitch, int64_t payload, uint8_t kind, const uint8_t fp[16],
               const KJKey& key, const KJKey& parent, int64_t pos, const int32_t* toks,
               int n_tok, uint64_t epoch) {
    SlotHeader h;
    h.kind = kind;
    h.n_tok = (uint8_t)std::max(0, std::min(n_tok, 16));
    h.payload_bytes = (uint64_t)payload;
    std::memcpy(h.fp, fp, 16);
    h.key_hi = key.hi; h.key_lo = key.lo;
    h.par_hi = parent.hi; h.par_lo = parent.lo;
    h.pos = pos;
    if (toks && h.n_tok) std::memcpy(h.tokens, toks, (size_t)h.n_tok * sizeof(int32_t));
    h.epoch = epoch;
    h.payload_crc = crc32c(slot, (size_t)payload);
    h.hdr_crc = crc32c(&h, offsetof(SlotHeader, hdr_crc));
    std::memcpy((char*)slot + pitch - kSlotHeaderBytes, &h, sizeof h);
}

int slot_verify(const void* slot, int64_t pitch, int64_t payload, uint8_t kind,
                const uint8_t fp[16], const KJKey& key, int64_t pos, const int32_t* toks,
                int n_tok) {
    if (pitch < payload + kSlotHeaderBytes) return SLOT_BAD_HEADER;
    SlotHeader h;
    std::memcpy(&h, (const char*)slot + pitch - kSlotHeaderBytes, sizeof h);
    if (h.magic != kSlotMagic || h.version != kSlotVersion ||
        h.hdr_crc != crc32c(&h, offsetof(SlotHeader, hdr_crc)))
        return SLOT_BAD_HEADER;
    if (std::memcmp(h.fp, fp, 16) != 0) return SLOT_WRONG_FP;
    if (h.kind != kind || h.key_hi != key.hi || h.key_lo != key.lo || h.pos != pos ||
        h.payload_bytes != (uint64_t)payload)
        return SLOT_WRONG_KEY;
    const int nt = std::max(0, std::min(n_tok, 16));
    if (h.n_tok != nt || (nt && std::memcmp(h.tokens, toks, (size_t)nt * sizeof(int32_t)) != 0))
        return SLOT_WRONG_TOKENS;
    if (crc32c(slot, (size_t)payload) != h.payload_crc) return SLOT_BAD_PAYLOAD;
    return SLOT_OK;
}

const char* slot_verdict_name(int v) {
    switch (v) {
        case SLOT_OK: return "ok";
        case SLOT_BAD_HEADER: return "bad header";
        case SLOT_WRONG_FP: return "another fingerprint";
        case SLOT_WRONG_KEY: return "another key";
        case SLOT_WRONG_TOKENS: return "other tokens";
        case SLOT_BAD_PAYLOAD: return "payload crc";
    }
    return "?";
}

/* ------------------------------------------------------------------ the fingerprint */

std::string TierFingerprint::canonical() const {
    std::string s = "format=RKVJ1\n";
    for (const auto& kv : fields) s += kv.first + "=" + kv.second + "\n";
    return s;
}

std::string TierFingerprint::sha_hex() const { return sha256_hex(canonical()); }

void TierFingerprint::fp16(uint8_t out[16]) const {
    const std::string c = canonical();
    Sha256 h;
    h.update(c.data(), c.size());
    uint8_t d[32];
    h.final(d);
    std::memcpy(out, d, 16);
}

static std::string json_escape(const std::string& s) {
    std::string o;
    for (char c : s) {
        if (c == '"' || c == '\\') { o += '\\'; o += c; }
        else if ((unsigned char)c < 0x20) { char b[8]; std::snprintf(b, sizeof b, "\\u%04x", c); o += b; }
        else o += c;
    }
    return o;
}

std::string TierFingerprint::json() const {
    std::string s = "{\n  \"format\": \"RKVJ1\",\n  \"sha256\": \"" + sha_hex() + "\",\n  \"fields\": {\n";
    for (size_t i = 0; i < fields.size(); ++i)
        s += "    \"" + json_escape(fields[i].first) + "\": \"" + json_escape(fields[i].second) +
             "\"" + (i + 1 < fields.size() ? ",\n" : "\n");
    s += "  }\n}\n";
    return s;
}

std::string tier_json_sha(const std::string& text) {
    const std::string tag = "\"sha256\": \"";
    const size_t at = text.find(tag);
    if (at == std::string::npos) return "";
    const size_t b = at + tag.size();
    const size_t e = text.find('"', b);
    if (e == std::string::npos || e - b != 64) return "";
    return text.substr(b, e - b);
}

/* ------------------------------------------------------------------ the directory gate */

static bool read_file(const std::string& path, std::string* out) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    char buf[4096];
    size_t n;
    out->clear();
    while ((n = std::fread(buf, 1, sizeof buf, f)) > 0) out->append(buf, n);
    std::fclose(f);
    return true;
}

static bool exists(const std::string& p) {
    struct stat st{};
    return ::stat(p.c_str(), &st) == 0;
}

static int mkdirs(const std::string& dir) {
    std::string cur;
    size_t at = 0;
    while (at <= dir.size()) {
        const size_t sl = dir.find('/', at);
        cur = dir.substr(0, sl == std::string::npos ? dir.size() : sl);
        if (!cur.empty() && !exists(cur) && ::mkdir(cur.c_str(), 0700) != 0 && errno != EEXIST)
            return RAD_E_IO;
        if (sl == std::string::npos) break;
        at = sl + 1;
    }
    return RAD_OK;
}

int tier_gate_open(const std::string& dir, const TierFingerprint& fp, TierGate* out) {
    *out = TierGate{};
    if (dir.empty()) return RAD_E_INVAL;
    if (mkdirs(dir) != RAD_OK) {
        out->why = fmt("cannot make %s: %s", dir.c_str(), std::strerror(errno));
        return RAD_E_IO;
    }
    (void)::chmod(dir.c_str(), 0700);
    const std::string lock = dir + "/LOCK";
    const int fd = ::open(lock.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0600);
    if (fd < 0) {
        out->why = fmt("cannot open %s: %s", lock.c_str(), std::strerror(errno));
        return RAD_E_IO;
    }
    if (::flock(fd, LOCK_EX | LOCK_NB) != 0) {
        ::close(fd);
        out->why = fmt("%s is held by another process (an engine still running, or a restart "
                       "overlapping this one)", lock.c_str());
        return RAD_E_STATE;
    }
    out->lock_fd = fd;

    const std::string tj = dir + "/tier.json", jr = dir + "/journal.bin";
    std::string text;
    const bool have_json = read_file(tj, &text);
    const std::string old_sha = have_json ? tier_json_sha(text) : std::string();
    const std::string sha = fp.sha_hex();
    const bool have_journal = exists(jr);
    if (have_json && old_sha == sha) {
        out->cold = !have_journal;
        out->why = have_journal ? "fingerprint matches" : "no journal yet";
        return RAD_OK;
    }
    out->cold = true;
    out->why = have_json ? fmt("fingerprint changed (%.12s -> %.12s)", old_sha.c_str(), sha.c_str())
                         : std::string(have_journal ? "no tier.json beside the journal" : "new tier");
    if (have_journal) {
        const std::string q = fmt("%s/journal.quarantined-%lld", dir.c_str(),
                                  (long long)(wall_ns_now() / 1000000000ull));
        if (::rename(jr.c_str(), q.c_str()) != 0) {
            out->why += fmt("; cannot quarantine the journal: %s", std::strerror(errno));
            tier_gate_close(out);
            return RAD_E_IO;
        }
        out->quarantined = q;
    }
    if (write_file_atomic(tj, fp.json()) != RAD_OK) {
        out->why += "; cannot write tier.json";
        tier_gate_close(out);
        return RAD_E_IO;
    }
    return RAD_OK;
}

void tier_gate_close(TierGate* g) {
    if (g->lock_fd >= 0) ::close(g->lock_fd);   /* closing drops the flock */
    g->lock_fd = -1;
}

}  /* namespace rad */
