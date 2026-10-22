/* diskarena.cpp -- see diskarena.h. */
#include "mem/diskarena.h"

#include "rad_internal.h"

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace rad {

/* O_DIRECT needs the offset, length and buffer on this boundary (core/device/directio.h). */
static constexpr int64_t kDioAlign = 4096;

void WriteBudget::set_per_day(int64_t bytes, uint64_t now_ns) {
    std::lock_guard lk(mu_);
    per_day_ = std::max<int64_t>(0, bytes);
    level_ = (double)per_day_;
    last_ns_ = now_ns;
}

void WriteBudget::refill(uint64_t now_ns) {
    if (now_ns > last_ns_) {
        level_ = std::min((double)per_day_,
                          level_ + (double)per_day_ * (double)(now_ns - last_ns_) / 86400e9);
        last_ns_ = now_ns;
    }
}

bool WriteBudget::can(int64_t bytes, uint64_t now_ns) {
    std::lock_guard lk(mu_);
    if (per_day_ == 0) return true;
    refill(now_ns);
    return level_ >= (double)bytes;
}

bool WriteBudget::take(int64_t bytes, uint64_t now_ns) {
    std::lock_guard lk(mu_);
    if (per_day_ > 0) {
        refill(now_ns);
        if (level_ < (double)bytes) return false;
        level_ -= (double)bytes;
    }
    written_.fetch_add(bytes, std::memory_order_relaxed);
    return true;
}

int64_t WriteBudget::left(uint64_t now_ns) {
    std::lock_guard lk(mu_);
    refill(now_ns);
    return per_day_ == 0 ? 0 : (int64_t)level_;
}

DiskArena::~DiskArena() { close(); }

bool DiskArena::can_write() {
    return enabled() && (!budget_ || budget_->can(slot_bytes_, rad_mono_ns()));
}

int DiskArena::open(const std::string& dir, const char* what, int64_t slot_bytes,
                    int64_t cap_bytes) {
    close();
    if (dir.empty() || slot_bytes <= 0 || cap_bytes < slot_bytes) return RAD_E_INVAL;
    what_ = what ? what : "disk tier";
    const int64_t n = cap_bytes / slot_bytes;
    char path[4096];
    std::snprintf(path, sizeof path, "%s/radiance-%s-%ld.tier", dir.c_str(), what_.c_str(),
                  (long)getpid());

    fd_ = ::open(path, O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
    if (fd_ < 0) {
        RAD_ERR("kv tiers: cannot create %s: %s", path, std::strerror(errno));
        return RAD_E_IO;
    }
    /* Reserved now, so a drive without the room fails here and not on a write at full load. */
    const int fa = posix_fallocate(fd_, 0, (off_t)(n * slot_bytes));
    if (fa != 0) {
        RAD_ERR("kv tiers: cannot reserve %s for the %s in %s: %s", humanb(n * slot_bytes).c_str(),
                what_.c_str(), dir.c_str(), std::strerror(fa));
        ::unlink(path);
        close();
        return RAD_E_IO;
    }
    /* O_DIRECT where the file system takes it: the page cache would be a second copy of every
     * byte and would evict the mapped .rad's pages (directio.h). */
    direct_fd_ = ::open(path, O_RDWR | O_DIRECT | O_CLOEXEC);
    /* Unlinked at once: the space goes back when the process ends, however it ends. */
    ::unlink(path);

    slot_bytes_ = slot_bytes;
    cap_slots_ = n;
    used_ = 0;
    cursor_ = 0;
    bits_.assign((size_t)((n + 63) / 64), 0ull);
    sums_.assign((size_t)n, 0ull);
    return RAD_OK;
}

void DiskArena::close() {
    if (direct_fd_ >= 0) ::close(direct_fd_);
    if (fd_ >= 0) ::close(fd_);
    direct_fd_ = fd_ = -1;
    slot_bytes_ = cap_slots_ = used_ = cursor_ = 0;
    bits_.clear();
    sums_.clear();
}

/* Next free slot at or after the cursor, wrapping once (HostArena::alloc_run, one slot). */
int32_t DiskArena::alloc() {
    if (!enabled() || full()) return -1;
    /* Not full, so the scan below finds a slot: the charge is never for nothing. */
    if (budget_ && !budget_->take(slot_bytes_, rad_mono_ns())) return -1;
    for (int pass = 0; pass < 2; ++pass) {
        const int64_t lo = pass == 0 ? cursor_ : 0;
        const int64_t hi = pass == 0 ? cap_slots_ : cursor_;
        for (int64_t i = lo; i < hi;) {
            const uint64_t w = bits_[(size_t)(i >> 6)];
            if ((i & 63) == 0 && w == ~0ull) { i += 64; continue; }
            if (!is_used(i)) {
                bits_[(size_t)(i >> 6)] |= 1ull << (i & 63);
                ++used_;
                cursor_ = i + 1 >= cap_slots_ ? 0 : i + 1;
                return (int32_t)i;
            }
            ++i;
        }
    }
    return -1;
}

void DiskArena::free(int32_t slot) {
    if (!in_use(slot)) return;
    bits_[(size_t)(slot >> 6)] &= ~(1ull << (slot & 63));
    --used_;
}

/* Eight bytes at a time; the tail, if any, byte by byte. Fast enough to run beside the drive. */
static uint64_t slot_sum(const void* p, int64_t n) {
    uint64_t h = 0x9e3779b97f4a7c15ull ^ (uint64_t)n;
    const unsigned char* b = (const unsigned char*)p;
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        uint64_t w;
        std::memcpy(&w, b + i, 8);
        h = (h ^ w) * 0xff51afd7ed558ccdull;
        h ^= h >> 32;
    }
    for (; i < n; ++i) h = (h ^ b[i]) * 0x100000001b3ull;
    return h;
}

int DiskArena::io(bool write, int32_t slot, void* host) {
    if (!enabled() || slot < 0 || slot >= cap_slots_ || !host) return RAD_E_INVAL;
    const off_t off = (off_t)slot * (off_t)slot_bytes_;
    const bool aligned = direct_fd_ >= 0 && slot_bytes_ % kDioAlign == 0 &&
                         ((uintptr_t)host % (uintptr_t)kDioAlign) == 0;
    const int fd = aligned ? direct_fd_ : fd_;
    int64_t done = 0;
    while (done < slot_bytes_) {
        const ssize_t k = write
            ? ::pwrite(fd, (const char*)host + done, (size_t)(slot_bytes_ - done), off + done)
            : ::pread(fd, (char*)host + done, (size_t)(slot_bytes_ - done), off + done);
        if (k < 0 && errno == EINTR) continue;
        if (k <= 0) {
            RAD_WARN("kv tiers: %s of slot %d in the %s failed: %s", write ? "write" : "read",
                     (int)slot, what_.c_str(), k < 0 ? std::strerror(errno) : "short transfer");
            return RAD_E_IO;
        }
        done += k;
    }
    return RAD_OK;
}

int DiskArena::write_slot(int32_t slot, const void* host) {
    const int st = io(true, slot, const_cast<void*>(host));
    if (st == RAD_OK) sums_[(size_t)slot] = slot_sum(host, slot_bytes_);
    return st;
}

int DiskArena::read_slot(int32_t slot, void* host) {
    const int st = io(false, slot, host);
    if (st != RAD_OK) return st;
    if (slot_sum(host, slot_bytes_) != sums_[(size_t)slot]) {
        RAD_WARN("kv tiers: slot %d of the %s read back different from what was written; the "
                 "entry is dropped and computed again", (int)slot, what_.c_str());
        return RAD_E_IO;
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ DiskIO */

DiskIO::~DiskIO() { stop(); }

void DiskIO::start(int n_threads) {
    stop();
    stop_ = false;
    for (int i = 0; i < std::max(1, n_threads); ++i) threads_.emplace_back([this] { run(); });
}

/* Waits for the queue to drain: a transfer abandoned mid-way would leave its host slot named by a
 * thread after the arena that owns it is freed. */
void DiskIO::stop() {
    if (threads_.empty()) return;
    {
        std::lock_guard lk(mu_);
        stop_ = true;
    }
    cv_.notify_all();
    for (std::thread& t : threads_) t.join();
    threads_.clear();
    std::lock_guard lk(mu_);
    queue_.clear();
    done_.clear();
    in_flight_.store(0, std::memory_order_release);
}

void DiskIO::submit(const DiskOp& op) {
    in_flight_.fetch_add(1, std::memory_order_acq_rel);
    {
        std::lock_guard lk(mu_);
        if (op.urgent) {
            /* Behind the urgent ops already queued, so they keep their order. */
            auto at = queue_.begin();
            while (at != queue_.end() && at->urgent) ++at;
            queue_.insert(at, op);
        } else {
            queue_.push_back(op);
        }
    }
    cv_.notify_one();
}

void DiskIO::take_done(std::vector<DiskOp>* out) {
    out->clear();
    std::lock_guard lk(mu_);
    if (done_.empty()) return;
    out->swap(done_);
    in_flight_.fetch_sub((int64_t)out->size(), std::memory_order_acq_rel);
}

DiskIO::Stats DiskIO::stats() const {
    std::lock_guard lk(mu_);
    return st_;
}

void DiskIO::run() {
    for (;;) {
        DiskOp op;
        {
            std::unique_lock lk(mu_);
            cv_.wait(lk, [this] { return stop_ || !queue_.empty(); });
            if (queue_.empty()) return;          /* stop_ and drained */
            op = queue_.front();
            queue_.pop_front();
        }
        op.st = !op.arena ? RAD_E_INVAL
              : op.write  ? op.arena->write_slot(op.slot, op.host)
                          : op.arena->read_slot(op.slot, op.host);
        std::lock_guard lk(mu_);
        if (op.st != RAD_OK)      ++st_.failures;
        else if (op.write)        st_.bytes_out += op.arena->slot_bytes();
        else                      st_.bytes_in  += op.arena->slot_bytes();
        done_.push_back(op);
    }
}

}  /* namespace rad */
