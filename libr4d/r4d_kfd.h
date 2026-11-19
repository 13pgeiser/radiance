#pragma once
// r4d_kfd.h: the KFD's topology and live user queues, read from sysfs (host only).
//
// r4d_selftest reads these to map each card it runs on to the KFD's gpu_id and to watch the
// queues its children hold. Everything is read under `root` ("" on a real machine, a directory
// tree in tests), from the files the amdkfd driver publishes:
//
//   /sys/class/kfd/kfd/topology/nodes/N/gpu_id       0 for a CPU node
//   /sys/class/kfd/kfd/topology/nodes/N/properties   "key value" lines: location_id, domain,
//                                                    unique_id, num_sdma_engines, ...
//   /sys/class/kfd/kfd/proc/<pid>/queues/<q>/type    0 compute, 1 SDMA, 4 SDMA over XGMI,
//                                                    5 SDMA on a named engine
//   /sys/class/kfd/kfd/proc/<pid>/queues/<q>/gpuid
//
// Nothing a file does not say is guessed. A count that could not be read is -1, never 0, and a
// read that is incomplete says so (`known` false, or R4D_KFD_UNKNOWN) with the reason, so a caller
// can fail closed. The PCI address is matched with its domain, as core/diag/sysinfo.cpp
// (read_kfd) and core/device/aql.cpp (the HIP device to agent match) match it.
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <dirent.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

// One GPU node of the topology.
struct R4DKfdNode {
  int node = -1;                 // the topology directory's number
  uint32_t gpu_id = 0;           // the KFD's id, the `gpuid` a live queue names
  std::string bdf;               // "0000:03:00.0", lower case, domain included
  uint64_t unique_id = 0;        // 0 when the node does not say
  long long sdma_engines = -1;   // -1: not readable
  long long sdma_xgmi_engines = -1;
  long long sdma_queues_per_engine = -1;
  long long cp_queues = -1;
  long long gfx_target_version = -1;

  // The regular (type 1) and XGMI (type 4) SDMA queues the topology reports, kept apart:
  // the driver allocates them from separate pools. -1 when either factor is unknown.
  long long sdma_queues() const {
    return sdma_engines < 0 || sdma_queues_per_engine < 0 ? -1
                                                          : sdma_engines * sdma_queues_per_engine;
  }
  long long sdma_xgmi_queues() const {
    return sdma_xgmi_engines < 0 || sdma_queues_per_engine < 0
               ? -1
               : sdma_xgmi_engines * sdma_queues_per_engine;
  }
  // ROCr's name for the agent, as ROCR_VISIBLE_DEVICES takes it: "GPU-" and the unique id in
  // sixteen hex digits. Empty when the node has no unique id.
  std::string uuid() const {
    if (!unique_id) return std::string();
    char b[32];
    std::snprintf(b, sizeof b, "GPU-%016llx", (unsigned long long)unique_id);
    return b;
  }
};

struct R4DKfdTopology {
  bool known = false;            // every GPU node read in full, and no two share an id or address
  std::string why;               // when not known
  std::vector<R4DKfdNode> gpus;  // the GPU nodes in directory order
};

// A file's whole text. False when it cannot be opened or read; *err is the errno.
inline bool r4d_kfd_slurp(const std::string& path, std::string* out, int* err) {
  const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) { if (err) *err = errno; return false; }
  out->clear();
  char b[4096];
  for (;;) {
    const ssize_t n = ::read(fd, b, sizeof b);
    if (n < 0) {
      if (errno == EINTR) continue;
      if (err) *err = errno;
      ::close(fd);
      return false;
    }
    if (n == 0) break;
    out->append(b, (size_t)n);
  }
  ::close(fd);
  return true;
}

// A whole unsigned decimal, surrounding white space allowed (sysfs writes some values without
// a newline). False for anything else, an empty file included.
inline bool r4d_kfd_u64(const std::string& s, uint64_t* v) {
  size_t i = 0, e = s.size();
  while (i < e && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n')) ++i;
  while (e > i && (s[e - 1] == ' ' || s[e - 1] == '\t' || s[e - 1] == '\n')) --e;
  if (i == e) return false;
  uint64_t x = 0;
  for (size_t k = i; k < e; ++k) {
    if (s[k] < '0' || s[k] > '9') return false;
    const uint64_t d = (uint64_t)(s[k] - '0');
    if (x > (UINT64_MAX - d) / 10) return false;
    x = x * 10 + d;
  }
  *v = x;
  return true;
}

// The entries of a directory, without . and ..; false when it cannot be listed (*err the errno).
inline bool r4d_kfd_list(const std::string& dir, std::vector<std::string>* out, int* err) {
  DIR* d = ::opendir(dir.c_str());
  if (!d) { if (err) *err = errno; return false; }
  out->clear();
  errno = 0;
  while (const dirent* e = ::readdir(d)) {
    if (!std::strcmp(e->d_name, ".") || !std::strcmp(e->d_name, "..")) continue;
    out->emplace_back(e->d_name);
  }
  const int rerr = errno;
  ::closedir(d);
  if (rerr) { if (err) *err = rerr; return false; }
  return true;
}

inline bool r4d_kfd_is_number(const std::string& s) {
  if (s.empty()) return false;
  for (char c : s)
    if (c < '0' || c > '9') return false;
  return true;
}

// The topology's GPU nodes. Any GPU node whose gpu_id, address or queue counts cannot be read
// makes the whole topology unknown: a partial map would let a card go unaccounted.
inline R4DKfdTopology r4d_kfd_topology(const std::string& root) {
  R4DKfdTopology t;
  const std::string nodes = root + "/sys/class/kfd/kfd/topology/nodes";
  std::vector<std::string> names;
  int err = 0;
  if (!r4d_kfd_list(nodes, &names, &err)) {
    t.why = nodes + ": " + std::strerror(err);
    return t;
  }
  std::vector<int> order;
  for (const std::string& n : names)
    if (r4d_kfd_is_number(n)) order.push_back(std::atoi(n.c_str()));
  for (size_t i = 1; i < order.size(); ++i)
    for (size_t j = i; j > 0 && order[j] < order[j - 1]; --j) std::swap(order[j], order[j - 1]);
  if (order.empty()) { t.why = nodes + ": no nodes"; return t; }
  for (const int n : order) {
    const std::string dir = nodes + "/" + std::to_string(n);
    std::string text;
    uint64_t id = 0;
    if (!r4d_kfd_slurp(dir + "/gpu_id", &text, &err)) {
      t.why = dir + "/gpu_id: " + std::strerror(err);
      return t;
    }
    if (!r4d_kfd_u64(text, &id) || id > UINT32_MAX) {
      t.why = dir + "/gpu_id: not a number";
      return t;
    }
    if (id == 0) continue;  // a CPU node
    R4DKfdNode g;
    g.node = n;
    g.gpu_id = (uint32_t)id;
    if (!r4d_kfd_slurp(dir + "/properties", &text, &err)) {
      t.why = dir + "/properties: " + std::strerror(err);
      return t;
    }
    long long loc = -1, dom = -1;
    size_t at = 0;
    while (at < text.size()) {
      size_t nl = text.find('\n', at);
      if (nl == std::string::npos) nl = text.size();
      const std::string l = text.substr(at, nl - at);
      at = nl + 1;
      const size_t sp = l.find_first_of(" \t");
      if (sp == std::string::npos) continue;
      const std::string k = l.substr(0, sp);
      uint64_t v = 0;
      // unique_id is a 64-bit hash, so every value is read unsigned and narrowed where it fits.
      if (!r4d_kfd_u64(l.substr(sp + 1), &v)) continue;
      if (k == "unique_id") { g.unique_id = v; continue; }
      if (v > (uint64_t)INT64_MAX) continue;
      long long* into = k == "location_id"                ? &loc
                      : k == "domain"                     ? &dom
                      : k == "num_sdma_engines"           ? &g.sdma_engines
                      : k == "num_sdma_xgmi_engines"      ? &g.sdma_xgmi_engines
                      : k == "num_sdma_queues_per_engine" ? &g.sdma_queues_per_engine
                      : k == "num_cp_queues"              ? &g.cp_queues
                      : k == "gfx_target_version"         ? &g.gfx_target_version
                                                          : nullptr;
      if (into) *into = (long long)v;
    }
    if (loc < 0 || dom < 0 || loc > 0xffff || dom > 0xffff) {
      t.why = dir + "/properties: no location_id or domain";
      return t;
    }
    if (g.sdma_queues() < 0 || g.sdma_xgmi_queues() < 0 || g.cp_queues < 0) {
      t.why = dir + "/properties: no SDMA or CP queue counts";
      return t;
    }
    char b[32];
    std::snprintf(b, sizeof b, "%04llx:%02llx:%02llx.%llx", dom, (loc >> 8) & 0xff,
                  (loc >> 3) & 0x1f, loc & 7);
    g.bdf = b;
    for (const R4DKfdNode& o : t.gpus) {
      if (o.gpu_id == g.gpu_id) { t.why = "two nodes with gpu_id " + std::to_string(g.gpu_id); return t; }
      if (o.bdf == g.bdf) { t.why = "two nodes at " + g.bdf; return t; }
      if (g.unique_id && o.unique_id == g.unique_id) { t.why = "two nodes with one unique_id"; return t; }
    }
    t.gpus.push_back(g);
  }
  t.known = true;
  return t;
}

inline const R4DKfdNode* r4d_kfd_by_bdf(const R4DKfdTopology& t, const std::string& bdf) {
  for (const R4DKfdNode& g : t.gpus)
    if (g.bdf == bdf) return &g;
  return nullptr;
}

inline const R4DKfdNode* r4d_kfd_by_gpu_id(const R4DKfdTopology& t, uint32_t id) {
  for (const R4DKfdNode& g : t.gpus)
    if (g.gpu_id == id) return &g;
  return nullptr;
}

struct R4DKfdQueue {
  uint32_t gpu_id = 0;
  int type = -1;  // the driver's kfd_queue_type: 0 compute, 1 SDMA, 4 SDMA over XGMI, 5 SDMA by id
};

enum R4DKfdRead {
  R4D_KFD_OK = 0,       // the process's queues, read in full (possibly none)
  R4D_KFD_NONE = 1,     // no KFD context: the process has not opened the driver, or has exited
  R4D_KFD_UNKNOWN = 2,  // something could not be read; the count is not known, not zero
};

// One listed queue `q` under the queues directory `qdir`: R4D_KFD_OK with *out filled,
// R4D_KFD_NONE when the queue was destroyed after it was listed (its directory is gone), and
// R4D_KFD_UNKNOWN for anything else. A missing attribute in a queue directory that is still there
// is an incomplete view, not a destroyed queue, so it is unknown.
inline R4DKfdRead r4d_kfd_queue_one(const std::string& qdir, const std::string& q, R4DKfdQueue* out,
                                    std::string* why) {
  std::string ty, id;
  int e1 = 0, e2 = 0;
  const bool a = r4d_kfd_slurp(qdir + "/" + q + "/type", &ty, &e1);
  const bool b = a && r4d_kfd_slurp(qdir + "/" + q + "/gpuid", &id, &e2);
  if (!a || !b) {
    const int e = !a ? e1 : e2;
    struct stat st;
    if (e == ENOENT && ::stat((qdir + "/" + q).c_str(), &st) != 0 && errno == ENOENT)
      return R4D_KFD_NONE;  // destroyed while read
    if (why) *why = qdir + "/" + q + (!a ? "/type: " : "/gpuid: ") + std::strerror(e);
    return R4D_KFD_UNKNOWN;
  }
  uint64_t t = 0, g = 0;
  if (!r4d_kfd_u64(ty, &t) || !r4d_kfd_u64(id, &g) || t > 255 || g > UINT32_MAX) {
    if (why) *why = qdir + "/" + q + ": not a type and gpuid";
    return R4D_KFD_UNKNOWN;
  }
  out->type = (int)t;
  out->gpu_id = (uint32_t)g;
  return R4D_KFD_OK;
}

// The live user queues of `pid`. A queue destroyed while it is read is left out (it no longer
// counts); any other failure, a permission error or a partial queue directory included, is
// R4D_KFD_UNKNOWN with the reason.
inline R4DKfdRead r4d_kfd_queues(const std::string& root, long pid, std::vector<R4DKfdQueue>* out,
                                 std::string* why) {
  out->clear();
  const std::string pdir = root + "/sys/class/kfd/kfd/proc/" + std::to_string(pid);
  struct stat st;
  if (::stat(pdir.c_str(), &st) != 0) {
    if (errno == ENOENT) return R4D_KFD_NONE;
    if (why) *why = pdir + ": " + std::strerror(errno);
    return R4D_KFD_UNKNOWN;
  }
  const std::string qdir = pdir + "/queues";
  std::vector<std::string> qs;
  int err = 0;
  if (!r4d_kfd_list(qdir, &qs, &err)) {
    // The context went away between the two reads: the process is gone, not unreadable.
    if (err == ENOENT && ::stat(pdir.c_str(), &st) != 0 && errno == ENOENT) return R4D_KFD_NONE;
    if (why) *why = qdir + ": " + std::strerror(err);
    return R4D_KFD_UNKNOWN;
  }
  for (const std::string& q : qs) {
    if (!r4d_kfd_is_number(q)) continue;
    R4DKfdQueue x;
    const R4DKfdRead rd = r4d_kfd_queue_one(qdir, q, &x, why);
    if (rd == R4D_KFD_NONE) continue;
    if (rd == R4D_KFD_UNKNOWN) return R4D_KFD_UNKNOWN;
    out->push_back(x);
  }
  return R4D_KFD_OK;
}

// Every process with a KFD context. False (with the reason) when the directory cannot be listed.
inline bool r4d_kfd_pids(const std::string& root, std::vector<long>* pids, std::string* why) {
  const std::string dir = root + "/sys/class/kfd/kfd/proc";
  std::vector<std::string> names;
  int err = 0;
  pids->clear();
  if (!r4d_kfd_list(dir, &names, &err)) {
    if (why) *why = dir + ": " + std::strerror(err);
    return false;
  }
  for (const std::string& n : names)
    if (r4d_kfd_is_number(n)) pids->push_back(std::atol(n.c_str()));
  return true;
}

// Queues by card and type: [card][0] compute, [1] SDMA, [2] SDMA over XGMI, [3] any other type.
// A queue on a named engine (type 5) is counted as SDMA: the driver takes it from the engines the
// regular queues use, unless the engine is an XGMI one, which no card here has. `cards` lists each
// card's gpu_id; a queue on a gpu_id not listed is not counted here.
struct R4DKfdCounts {
  std::vector<std::vector<int>> n;  // [card][4]
  explicit R4DKfdCounts(size_t cards = 0) : n(cards, std::vector<int>(4, 0)) {}
};

inline void r4d_kfd_count(const std::vector<R4DKfdQueue>& qs, const std::vector<uint32_t>& cards,
                          R4DKfdCounts* c) {
  for (const R4DKfdQueue& q : qs)
    for (size_t i = 0; i < cards.size(); ++i) {
      if (cards[i] != q.gpu_id) continue;
      const int slot = q.type == 0 ? 0 : q.type == 1 || q.type == 5 ? 1 : q.type == 4 ? 2 : 3;
      ++c->n[i][(size_t)slot];
    }
}
