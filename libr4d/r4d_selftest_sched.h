#pragma once
// r4d_selftest_sched.h: r4d_selftest's row plan, card visibility and child scheduler (host only).
//
// r4d_selftest runs every row in a child process of its own. Each child opens the HIP runtime on
// every card it can see, and each process holds queues on each card it opens; the driver's queue
// pools are per card and small (16 SDMA queues on an R9700), and on this driver an exhausted
// pool has been followed by an MES hang that only a reboot clears. So the parent bounds what its
// children can open before it starts them, never by retrying after a refusal:
//
//   - the row plan says how many cards each row needs (one, a world of n, all, or unknown);
//   - each child sees exactly its cards (ROCR_VISIBLE_DEVICES, by the cards' stable ids);
//   - a child is started only when every card it will see has room, and its reservation is
//     returned only when it is reaped;
//   - after any device or runtime fault nothing more is started.
//
// Nothing here calls HIP or touches a card, so all of it is checked on the host
// (tests/r4d_selftest_sched_test.cpp): the scheduler with a fake spawner and fake children, and
// the real spawner (R4DProcessIO) with shell children and a fake sysfs tree.
#include <algorithm>
#include <array>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <functional>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include <spawn.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>

#include "r4d_kfd.h"

extern char** environ;

// ------------------------------------------------------------------ the row plan

enum R4DPlanKind {
  R4D_PLAN_UNKNOWN = 0,  // not audited: every card, alone on the machine
  R4D_PLAN_ONE,          // one card, any one
  R4D_PLAN_WORLD,        // `world` cards, one rank on each
  R4D_PLAN_ALL,          // every card, alone on the machine
};

enum : unsigned {
  // Alone on the machine, whatever it sees.
  R4D_PLAN_EXCLUSIVE = 1u,
  // A WORLD row that, with R4D_SELFTEST_ONE_CARD set and fewer cards than its world, runs its
  // ranks as streams on one card (ar_pattern_run): one card, nothing else on it.
  R4D_PLAN_ONE_CARD = 2u,
};

struct R4DPlanRow {
  const char* name;
  R4DPlanKind kind;
  int world;       // WORLD only
  unsigned flags;  // R4D_PLAN_EXCLUSIVE, R4D_PLAN_ONE_CARD
};

inline const R4DPlanRow* r4d_plan_find(const R4DPlanRow* t, size_t n, const std::string& name) {
  for (size_t i = 0; i < n; ++i)
    if (name == t[i].name) return &t[i];
  return nullptr;
}

// The plugin rows the plan does not name. They run as UNKNOWN; listing them keeps a stale plan
// visible.
inline std::vector<std::string> r4d_plan_missing(const R4DPlanRow* t, size_t n,
                                                 const std::vector<std::string>& rows) {
  std::vector<std::string> out;
  for (const std::string& r : rows)
    if (!r4d_plan_find(t, n, r)) out.push_back(r);
  return out;
}

// Plan entries no plugin row has (a renamed or removed row), and names the plan gives twice.
inline std::vector<std::string> r4d_plan_stale(const R4DPlanRow* t, size_t n,
                                               const std::vector<std::string>& rows) {
  std::vector<std::string> out;
  for (size_t i = 0; i < n; ++i) {
    if (std::find(rows.begin(), rows.end(), std::string(t[i].name)) == rows.end())
      out.push_back(t[i].name);
    for (size_t j = 0; j < i; ++j)
      if (!std::strcmp(t[i].name, t[j].name)) out.push_back(std::string(t[i].name) + " (twice)");
  }
  return out;
}

// What one child asks of the scheduler.
struct R4DRequest {
  int k = 0;              // cards the child sees
  bool lock_own = false;  // nothing else on its cards while it runs
  bool lock_all = false;  // nothing else on the machine while it runs
  bool nofit = false;     // the run cannot place it; `why` says so
  std::string why;
  const char* klass = "unknown";  // for the report: one, world, all, unknown, one-card
  // When set, exactly these cards in this rank order, not any `k` the scheduler picks: a retry
  // runs where the failed run ran.
  std::vector<int> pin;
};

// A row's request on a run of `cards` cards. A null `row` is UNKNOWN.
inline R4DRequest r4d_plan_request(const R4DPlanRow* row, int cards, bool one_card_mode) {
  R4DRequest q;
  if (cards <= 0) {
    q.nofit = true;
    q.why = "no gfx1200/gfx1201 device";
    return q;
  }
  const R4DPlanKind kind = row ? row->kind : R4D_PLAN_UNKNOWN;
  const unsigned flags = row ? row->flags : 0u;
  switch (kind) {
    case R4D_PLAN_ONE:
      q.k = 1;
      q.klass = "one";
      break;
    case R4D_PLAN_WORLD:
      if (row->world < 1) {  // a plan that names no width cannot be trusted
        q.k = cards;
        q.lock_all = true;
        q.klass = "unknown";
        return q;
      }
      if ((flags & R4D_PLAN_ONE_CARD) && one_card_mode && cards < row->world) {
        q.k = 1;
        q.lock_own = true;
        q.klass = "one-card";
        break;
      }
      if (row->world > cards) {
        q.nofit = true;
        q.why = "needs " + std::to_string(row->world) + " gfx1201 cards, the run has " +
                std::to_string(cards);
        q.klass = "world";
        return q;
      }
      q.k = row->world;
      q.lock_own = true;
      q.klass = "world";
      break;
    case R4D_PLAN_ALL:
      q.k = cards;
      q.lock_all = true;
      q.klass = "all";
      return q;
    case R4D_PLAN_UNKNOWN:
    default:
      q.k = cards;
      q.lock_all = true;
      q.klass = "unknown";
      return q;
  }
  if (flags & R4D_PLAN_EXCLUSIVE) q.lock_all = true;
  return q;
}

// ------------------------------------------------------------------ visibility

// Inherited device filters (HIP_VISIBLE_DEVICES, CUDA_VISIBLE_DEVICES, ROCR_VISIBLE_DEVICES,
// GPU_DEVICE_ORDINAL; null when unset). The parent's own device list already reflects them; this
// only says whether they are well formed and whether one of them is explicitly empty. The check is
// syntax only: the narrowing comes from the set of cards HIP itself reports to the parent, which
// is all a child is ever given, so an entry the runtime ignored can only shrink that set.
struct R4DVisEnv {
  bool empty = false;      // a filter is set to "": no card at all, never every card
  bool malformed = false;  // a filter the parent cannot vouch for: refuse to start GPU children
  std::string why;
};

// One filter entry: a decimal ordinal or GPU-<hex>.
inline bool r4d_vis_token_ok(const std::string& t) {
  if (t.empty()) return false;
  if (t.size() > 4 && (t.compare(0, 4, "GPU-") == 0 || t.compare(0, 4, "gpu-") == 0)) {
    if (t.size() - 4 > 32) return false;
    for (size_t i = 4; i < t.size(); ++i)
      if (!std::isxdigit((unsigned char)t[i])) return false;
    return true;
  }
  if (t.size() > 4) return false;
  for (char c : t)
    if (c < '0' || c > '9') return false;
  return true;
}

inline R4DVisEnv r4d_vis_check_env(const char* hip, const char* cuda, const char* rocr,
                                   const char* gpu_ordinal) {
  R4DVisEnv v;
  const char* names[] = { "HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES",
                          "GPU_DEVICE_ORDINAL" };
  const char* vals[] = { hip, cuda, rocr, gpu_ordinal };
  for (int i = 0; i < 4; ++i) {
    if (!vals[i]) continue;
    const std::string s = vals[i];
    if (s.empty()) {
      v.empty = true;
      if (v.why.empty()) v.why = std::string(names[i]) + " is set and empty";
      continue;
    }
    std::vector<std::string> seen;
    size_t at = 0;
    for (;;) {
      const size_t c = s.find(',', at);
      std::string t = s.substr(at, c == std::string::npos ? std::string::npos : c - at);
      if (!r4d_vis_token_ok(t)) {
        v.malformed = true;
        v.why = std::string(names[i]) + "=" + s + ": \"" + t + "\" is not an ordinal or GPU-<hex>";
        return v;
      }
      for (char& ch : t) ch = (char)std::tolower((unsigned char)ch);
      if (std::find(seen.begin(), seen.end(), t) != seen.end()) {
        v.malformed = true;
        v.why = std::string(names[i]) + "=" + s + ": \"" + t + "\" twice";
        return v;
      }
      seen.push_back(t);
      if (c == std::string::npos) break;
      at = c + 1;
    }
  }
  return v;
}

// A card as the parent's HIP runtime reports it.
struct R4DHipCard {
  int ordinal = -1;
  std::string bus;   // hipDeviceGetPCIBusId's text, e.g. "0000:03:00.0"
  std::string uuid;  // hipDeviceGetUuid's 16 bytes when they are hex digits, else ""
};

// What the parent's HIP runtime answered, call by call, before any of it is trusted: the selftest
// fills it from HIP, the tests by hand. An error string is empty when the call succeeded.
struct R4DHipProbe {
  std::string count_err;        // hipGetDeviceCount's error, "" on success
  bool count_no_device = false; // that error is hipErrorNoDevice: no card, not a failure
  int count = 0;
  struct Dev {
    int ordinal = -1;
    std::string props_err;  // hipGetDeviceProperties
    std::string arch;       // gcnArchName
    std::string bus_err;    // hipDeviceGetPCIBusId
    std::string bus;
    std::string uuid_err;   // hipDeviceGet or hipDeviceGetUuid
    std::string uuid;       // the 16 bytes as text
  };
  std::vector<Dev> devs;
};

enum R4DDiscovery {
  R4D_DISC_OK = 0,  // `cards` is every supported card the runtime has
  R4D_DISC_NONE,    // no card, or none of a supported arch: the device rows skip
  R4D_DISC_ERROR,   // a query failed: no GPU child may start, and the run fails
};

inline bool r4d_arch_supported(const std::string& a) {
  return a.compare(0, 7, "gfx1201") == 0 || a.compare(0, 7, "gfx1200") == 0;
}

// The run's cards from the probe. Only an explicit "no device" or an unsupported arch skips; any
// other failed query fails closed, naming the call and the ordinal, so a discovery error is never
// read as "no card" and a card is never silently left out (which would turn a four-card row into
// a no-fit skip).
inline R4DDiscovery r4d_hip_discover(const R4DHipProbe& p, std::vector<R4DHipCard>* cards,
                                     std::string* why) {
  cards->clear();
  if (!p.count_err.empty() && !p.count_no_device) {
    *why = "hipGetDeviceCount: " + p.count_err;
    return R4D_DISC_ERROR;
  }
  if (p.count_no_device || p.count <= 0) {
    *why = "no HIP device";
    return R4D_DISC_NONE;
  }
  if ((int)p.devs.size() != p.count) {
    *why = "hipGetDeviceCount says " + std::to_string(p.count) + " devices, " +
           std::to_string(p.devs.size()) + " were queried";
    return R4D_DISC_ERROR;
  }
  for (const R4DHipProbe::Dev& d : p.devs) {
    const std::string at = "(device " + std::to_string(d.ordinal) + "): ";
    if (!d.props_err.empty()) { *why = "hipGetDeviceProperties" + at + d.props_err; cards->clear(); return R4D_DISC_ERROR; }
    if (!r4d_arch_supported(d.arch)) continue;
    if (!d.bus_err.empty()) { *why = "hipDeviceGetPCIBusId" + at + d.bus_err; cards->clear(); return R4D_DISC_ERROR; }
    if (!d.uuid_err.empty()) { *why = "hipDeviceGetUuid" + at + d.uuid_err; cards->clear(); return R4D_DISC_ERROR; }
    R4DHipCard c;
    c.ordinal = d.ordinal;
    c.bus = d.bus;
    // HIP's 16 bytes are the KFD unique id in hex on ROCm; anything else is not used, and the
    // KFD's id stands alone.
    bool hex = d.uuid.size() == 16;
    for (char ch : d.uuid) hex = hex && std::isxdigit((unsigned char)ch) != 0;
    if (hex) c.uuid = d.uuid;
    cards->push_back(c);
  }
  if (cards->empty()) {
    *why = "no gfx1200/gfx1201 device";
    return R4D_DISC_NONE;
  }
  return R4D_DISC_OK;
}

// A card of the run: what the child is told to see, and what the monitor reads.
struct R4DVisCard {
  int ordinal = -1;   // the parent's HIP ordinal
  std::string bdf;    // canonical: "dddd:bb:dd.f", lower case
  std::string uuid;   // "GPU-<16 hex>": the child's ROCR_VISIBLE_DEVICES entry
  uint32_t gpu_id = 0;  // the KFD's id, 0 when the topology is unknown
  long long sdma = -1, sdma_xgmi = -1, cp = -1;  // the topology's queue counts, -1 unknown
};

struct R4DVisMap {
  bool known = false;  // every card has one address and one id: children can be narrowed
  std::string why;
  bool capacity_known = false;  // the KFD topology covers every card (the monitor can run)
  std::string capacity_why;
  std::vector<R4DVisCard> cards;
};

// "0000:03:00.0" in any case, or a bus id without its domain ("03:00.0", domain 0), to the
// canonical form. False for anything else.
inline bool r4d_vis_bdf(const std::string& s, std::string* out) {
  unsigned d = 0, b = 0, dv = 0, f = 0;
  char tail = 0;
  int n = std::sscanf(s.c_str(), "%x:%x:%x.%x%c", &d, &b, &dv, &f, &tail);
  if (n != 4) {
    d = 0;
    n = std::sscanf(s.c_str(), "%x:%x.%x%c", &b, &dv, &f, &tail);
    if (n != 3 || std::count(s.begin(), s.end(), ':') != 1) return false;
  } else if (std::count(s.begin(), s.end(), ':') != 2) {
    return false;
  }
  if (d > 0xffff || b > 0xff || dv > 0x1f || f > 7) return false;
  char buf[32];
  std::snprintf(buf, sizeof buf, "%04x:%02x:%02x.%x", d, b, dv, f);
  *out = buf;
  return true;
}

// Each card's address and id, from the parent's HIP list and the KFD topology. Unknown visibility (a malformed or
// repeated address, two cards with one id, a card the topology lists under another id, or no id
// at all) is `known` false: no GPU child may start. An unknown topology alone leaves the
// visibility known when HIP names every card's id, but the capacity unknown.
inline R4DVisMap r4d_vis_map(const std::vector<R4DHipCard>& hip, const R4DKfdTopology& topo) {
  R4DVisMap m;
  m.capacity_known = topo.known;
  if (!topo.known) m.capacity_why = "KFD topology: " + topo.why;
  for (const R4DHipCard& h : hip) {
    R4DVisCard c;
    c.ordinal = h.ordinal;
    if (!r4d_vis_bdf(h.bus, &c.bdf)) {
      m.why = "HIP device " + std::to_string(h.ordinal) + ": bus id \"" + h.bus + "\"";
      return m;
    }
    for (const R4DVisCard& o : m.cards)
      if (o.bdf == c.bdf) { m.why = "two HIP devices at " + c.bdf; return m; }
    // HIP's id comes from ROCr's own name for the agent, so its spelling is the one
    // ROCR_VISIBLE_DEVICES will be compared with; the KFD's is the cross-check.
    const std::string hu = h.uuid.empty() ? std::string() : "GPU-" + h.uuid;
    auto lower = [](std::string x) {
      for (char& ch : x) ch = (char)std::tolower((unsigned char)ch);
      return x;
    };
    std::string ku;
    if (topo.known) {
      const R4DKfdNode* n = r4d_kfd_by_bdf(topo, c.bdf);
      if (!n) {
        m.why = "HIP device " + std::to_string(h.ordinal) + " (" + c.bdf +
                ") is not in the KFD topology";
        return m;
      }
      c.gpu_id = n->gpu_id;
      c.sdma = n->sdma_queues();
      c.sdma_xgmi = n->sdma_xgmi_queues();
      c.cp = n->cp_queues;
      ku = n->uuid();
    }
    if (!hu.empty() && !ku.empty() && lower(hu) != lower(ku)) {
      m.why = c.bdf + ": HIP names it " + hu + ", the KFD " + ku;
      return m;
    }
    c.uuid = !hu.empty() ? hu : ku;
    if (c.uuid.empty()) {
      m.why = c.bdf + ": no unique id from HIP or the KFD, so a child cannot be narrowed to it";
      return m;
    }
    for (const R4DVisCard& o : m.cards)
      if (lower(o.uuid) == lower(c.uuid)) { m.why = c.bdf + " and " + o.bdf + " share " + c.uuid; return m; }
    m.cards.push_back(c);
  }
  m.known = true;
  return m;
}

// The child's environment: the parent's, with every device filter replaced by exactly its cards
// (ROCR_VISIBLE_DEVICES by id, in rank order) and R4D_SELFTEST_CARDS naming their addresses so
// the child can check what it sees. HIP's and CUDA's ordinals are dropped: in the child they
// would index the narrowed list, so an inherited value no longer means what it meant.
inline std::vector<std::string> r4d_vis_child_env(const char* const* envp,
                                                  const std::vector<std::string>& uuids,
                                                  const std::vector<std::string>& bdfs) {
  static const char* drop[] = { "HIP_VISIBLE_DEVICES=", "CUDA_VISIBLE_DEVICES=",
                                "ROCR_VISIBLE_DEVICES=", "GPU_DEVICE_ORDINAL=",
                                "R4D_SELFTEST_CARDS=", "R4D_SELFTEST_PARENT=" };
  std::vector<std::string> out;
  for (const char* const* e = envp; e && *e; ++e) {
    bool keep = true;
    for (const char* d : drop)
      if (!std::strncmp(*e, d, std::strlen(d))) keep = false;
    if (keep) out.emplace_back(*e);
  }
  std::string u, b;
  for (size_t i = 0; i < uuids.size(); ++i) u += (i ? "," : "") + uuids[i];
  for (size_t i = 0; i < bdfs.size(); ++i) b += (i ? "," : "") + bdfs[i];
  out.push_back("ROCR_VISIBLE_DEVICES=" + u);
  out.push_back("R4D_SELFTEST_CARDS=" + b);
  // Who the child must find as its parent once it has asked to die with it (r4d_child_parent_ok).
  out.push_back("R4D_SELFTEST_PARENT=" + std::to_string((long)::getpid()));
  return out;
}

// The child's check of what it was given: every device its runtime lists, in order, against the
// parent's R4D_SELFTEST_CARDS. A child that sees a card outside its mask, or misses one, has
// escaped the budget; it must not run.
inline bool r4d_vis_child_ok(const std::string& expected, const std::vector<std::string>& seen,
                             std::string* why) {
  std::vector<std::string> want;
  size_t at = 0;
  while (at <= expected.size()) {
    const size_t c = expected.find(',', at);
    const std::string t = expected.substr(at, c == std::string::npos ? std::string::npos : c - at);
    if (!t.empty()) want.push_back(t);
    if (c == std::string::npos) break;
    at = c + 1;
  }
  std::vector<std::string> got;
  for (const std::string& s : seen) {
    std::string b;
    got.push_back(r4d_vis_bdf(s, &b) ? b : s);
  }
  if (got == want) return true;
  std::string w, g;
  for (size_t i = 0; i < want.size(); ++i) w += (i ? "," : "") + want[i];
  for (size_t i = 0; i < got.size(); ++i) g += (i ? "," : "") + got[i];
  if (why) *why = "sees " + (g.empty() ? std::string("no card") : g) + ", was given " + w;
  return false;
}

// ------------------------------------------------------------------ faults in a child's output

// The first line of a child's output that says the device or the runtime failed, or "". A row
// that printed one is a fault even if it exited cleanly: its card is suspect.
inline std::string r4d_fault_line(const std::string& out) {
  static const char* pats[] = {
    "Memory access fault",         // ROCr's GPU page fault
    "HSA_STATUS_ERROR",            // any ROCr runtime error, OUT_OF_RESOURCES included
    "No more SDMA queue",          // the driver's queue allocator, if it reaches the child
    "illegal memory access",       // hipErrorIllegalAddress's text
    "unspecified launch failure",  // hipErrorLaunchFailure's text
    "hipErrorIllegalAddress",
    "hipErrorLaunchFailure",
  };
  size_t at = 0;
  while (at < out.size()) {
    size_t nl = out.find('\n', at);
    if (nl == std::string::npos) nl = out.size();
    const std::string l = out.substr(at, nl - at);
    for (const char* p : pats)
      if (l.find(p) != std::string::npos) return l;
    at = nl + 1;
  }
  return std::string();
}

// ------------------------------------------------------------------ the scheduler

// Child exit codes: 0 clean, 1 at least one FAIL, 2 only skips, 3 the child saw cards outside
// its mask (it ran nothing), 4 the device or the runtime failed under it (a sticky HIP error, or
// RAD_E_DEVICE outside an expected refusal, or inside one when the probe does not find every
// card healthy, whatever the row printed). Anything else, or a signal, is a crash. Only 1 is a row result that
// may be run again; 3, 4 and crashes stop the run.
enum { R4D_CH_OK = 0, R4D_CH_FAIL = 1, R4D_CH_SKIP = 2, R4D_CH_VIS = 3, R4D_CH_DEVICE = 4,
       R4D_CH_ORPHAN = 5 };

// The child's check that it will die with the parent, made before any HIP call: the
// PR_SET_PDEATHSIG registration succeeded (`registered`), and its parent is still the process
// that started it (`expected`, R4D_SELFTEST_PARENT, against getppid()). The registration covers
// a parent that dies after it; the parent check covers one that died between the spawn and the
// registration, when the child was already handed to another parent. R4D_CH_OK, or R4D_CH_ORPHAN
// with the reason: the child must run nothing.
inline int r4d_child_parent_ok(const char* expected, bool registered, long ppid, std::string* why) {
  if (!registered) {
    if (why) *why = "PR_SET_PDEATHSIG failed";
    return R4D_CH_ORPHAN;
  }
  if (!expected || !*expected) {
    if (why) *why = "no R4D_SELFTEST_PARENT";
    return R4D_CH_ORPHAN;
  }
  char* end = nullptr;
  errno = 0;
  const long want = std::strtol(expected, &end, 10);
  if (errno || end == expected || *end || want <= 0) {
    if (why) *why = std::string("R4D_SELFTEST_PARENT=") + expected + " is not a pid";
    return R4D_CH_ORPHAN;
  }
  if (ppid != want) {
    if (why) *why = "the parent is " + std::to_string(ppid) + ", not " + std::to_string(want) +
                    ": the run that started this child has gone";
    return R4D_CH_ORPHAN;
  }
  return R4D_CH_OK;
}

// ------------------------------------------------------------------ device faults in the child

// The plugin ABI's RAD_E_DEVICE (rad_types.h): "the device layer refused or faulted". This header
// does not include the ABI, so the value is restated, and r4d_selftest.cpp checks it.
constexpr int kR4DRadEDevice = -15;

// A status's meaning where it is returned: RAD_E_DEVICE says the device layer refused or faulted.
// Every other negative status (a shape refused, RAD_E_NOMEM, a mismatch the case reports) is the
// row's own result.
inline bool r4d_rad_status_is_device(int rc) { return rc == kR4DRadEDevice; }

// The child's record of a device or runtime fault: set from any thread (the collective cases run
// a thread a rank), read once at exit.
struct R4DDeviceFault {
  std::mutex mu;
  bool hit = false;
  std::string what;  // the first one
};
inline R4DDeviceFault& r4d_device_fault() {
  static R4DDeviceFault f;
  return f;
}
inline void r4d_device_fault_note(const std::string& what) {
  R4DDeviceFault& f = r4d_device_fault();
  std::lock_guard<std::mutex> g(f.mu);
  if (!f.hit) f.what = what;
  f.hit = true;
}
inline bool r4d_device_fault_seen(std::string* what) {
  R4DDeviceFault& f = r4d_device_fault();
  std::lock_guard<std::mutex> g(f.mu);
  if (what) *what = f.what;
  return f.hit;
}
inline void r4d_device_fault_reset() {
  R4DDeviceFault& f = r4d_device_fault();
  std::lock_guard<std::mutex> g(f.mu);
  f.hit = false;
  f.what.clear();
}

// RAD_E_DEVICE alone does not tell a refusal from a fault: libr4d returns it for any exception an
// entry point catches (R4D_TRY in r4d_gemm_args.h), a caller error that a case provokes on purpose
// included. A clean card afterwards does not prove a refusal either: an entry point may consume a
// non-sticky HIP error (hipGetLastError) before it returns RAD_E_DEVICE. So RAD_E_DEVICE stays a
// fault everywhere except inside an expected-refusal scope (R4DExpectRefusal), which a case opens
// around one call it makes invalid on purpose and whose check accepts any non-OK status. There,
// and only there, the device probe decides: HEALTHY makes the status the case's own result; FAULT
// or UNKNOWN is a fault. No probe installed (a host test, a build without HIP) is a fault: fail
// closed. Collectives never open the scope, so the probe never waits on a peer rank.
enum R4DProbeResult { R4D_PROBE_HEALTHY = 0, R4D_PROBE_FAULT = 1, R4D_PROBE_UNKNOWN = 2 };
using R4DDeviceProbe = int (*)(std::string* what);
inline R4DDeviceProbe& r4d_device_probe() {
  static R4DDeviceProbe p = nullptr;
  return p;
}
inline int& r4d_refusal_depth() {
  thread_local int d = 0;
  return d;
}
struct R4DExpectRefusal {
  R4DExpectRefusal() { ++r4d_refusal_depth(); }
  ~R4DExpectRefusal() { --r4d_refusal_depth(); }
  R4DExpectRefusal(const R4DExpectRefusal&) = delete;
  R4DExpectRefusal& operator=(const R4DExpectRefusal&) = delete;
};

// The probe over the runtime's calls, so each outcome is testable without HIP. Every card the
// thread sees is selected and synchronised, the thread's saved error is peeked (non-consuming: the
// case's own checks still see it), and the thread's device is restored. HEALTHY only when every call succeeded and at
// least one card was checked; a device-class error from any call is FAULT; any other failure,
// including a failed restore, is UNKNOWN. `what` names the call, the card and the error.
struct R4DProbeApi {
  int (*get_device)(int* d);
  int (*count)(int* n);
  int (*set_device)(int d);
  int (*sync)();
  int (*peek)();
  bool (*is_device_error)(int e);
  const char* (*name)(int e);
};
inline int r4d_probe_devices(const R4DProbeApi& api, std::string* what) {
  int verdict = R4D_PROBE_HEALTHY;
  std::string first;
  // FAULT outranks UNKNOWN outranks HEALTHY; `first` is the call that set the verdict.
  auto rank = [](int v) { return v == R4D_PROBE_FAULT ? 2 : v == R4D_PROBE_UNKNOWN ? 1 : 0; };
  auto note = [&](const char* call, int d, int e) {
    const int v = api.is_device_error(e) ? R4D_PROBE_FAULT : R4D_PROBE_UNKNOWN;
    if (rank(v) <= rank(verdict)) return;
    verdict = v;
    first = std::string(call) + (d >= 0 ? " on device " + std::to_string(d) : std::string()) +
            ": " + api.name(e);
  };
  int cur = -1, n = 0, e = 0;
  if ((e = api.get_device(&cur)) != 0) note("hipGetDevice", -1, e);
  if ((e = api.count(&n)) != 0) {
    note("hipGetDeviceCount", -1, e);
    n = 0;
  } else if (n <= 0 && verdict == R4D_PROBE_HEALTHY) {
    verdict = R4D_PROBE_UNKNOWN;
    first = "hipGetDeviceCount: no device to check";
  }
  for (int d = 0; d < n && verdict != R4D_PROBE_FAULT; ++d) {
    if ((e = api.set_device(d)) != 0) {
      note("hipSetDevice", d, e);
      continue;
    }
    if ((e = api.sync()) != 0) note("hipDeviceSynchronize", d, e);
  }
  // The saved error is the thread's, not a card's: one peek, no card named.
  if ((e = api.peek()) != 0) note("hipPeekAtLastError (this thread)", -1, e);
  if (cur >= 0) {
    if ((e = api.set_device(cur)) != 0) note("hipSetDevice (restore)", cur, e);
  } else if (verdict == R4D_PROBE_HEALTHY) {
    verdict = R4D_PROBE_UNKNOWN;
    first = "hipGetDevice: the thread's device is unknown, so it cannot be restored";
  }
  if (what) *what = first;
  return verdict;
}

// Whether RAD_E_DEVICE from `who` is a device fault; when it is, `what` says why.
inline bool r4d_device_status_faulted(const char* who, std::string* what) {
  const std::string w = std::string(who ? who : "a row") + " returned RAD_E_DEVICE";
  if (r4d_refusal_depth() <= 0) {
    if (what) *what = w;
    return true;
  }
  R4DDeviceProbe p = r4d_device_probe();
  if (!p) {
    if (what) *what = w + " in an expected refusal, with no device probe";
    return true;
  }
  std::string found;
  const int v = p(&found);
  if (v == R4D_PROBE_HEALTHY) return false;
  if (what)
    *what = w + " in an expected refusal, then the probe found " +
            (v == R4D_PROBE_FAULT ? "a fault: " : "no proof of health: ") + found;
  return true;
}

// The child's exit code: a device fault outranks the row's own FAIL and skip lines.
inline int r4d_child_exit(int fails, int skips, bool device_fault) {
  if (device_fault) return R4D_CH_DEVICE;
  return fails ? R4D_CH_FAIL : skips ? R4D_CH_SKIP : R4D_CH_OK;
}

// Status guards for a plugin's entry points: `wrap(i, f, name)` returns a function with f's
// signature that calls f and records RAD_E_DEVICE from it (unless r4d_device_status_faulted clears
// an expected refusal), so a launch or init that fails on the device is caught however the case
// reports the status (or whether it prints it at all). Plain C
// function pointers carry no context, so each slot `i` is its own instantiation, and a row past
// the table's size cannot be wrapped: r4d_guard_rows_fit fails the static phase for such a
// plugin, and a child refuses a row it could not wrap (r4d_guard_row_ok). Fn is the entry point's
// type, returning int.
constexpr int kR4DGuardSlots = 1024;

// Whether every one of a plugin's `rows` gets a guard slot; false with the count when not.
inline bool r4d_guard_rows_fit(int rows, std::string* why) {
  if (rows <= kR4DGuardSlots) return true;
  if (why)
    *why = std::to_string(rows) + " rows, " + std::to_string(kR4DGuardSlots) +
           " status-guard slots: raise kR4DGuardSlots";
  return false;
}

// Whether a child may run row `index`: its entry points were wrapped (an index within the slots,
// or a row with neither launch nor init to wrap). False with the reason: the child runs nothing.
inline bool r4d_guard_row_ok(int index, bool has_entry, std::string* why) {
  if (!has_entry || (index >= 0 && index < kR4DGuardSlots)) return true;
  if (why)
    *why = "row " + std::to_string(index) + " has no status-guard slot (" +
           std::to_string(kR4DGuardSlots) + "): a device error from it could pass as a FAIL";
  return false;
}

template <class Fn> struct R4DStatusGuard;
template <class... A> struct R4DStatusGuard<int (*)(A...)> {
  using Fn = int (*)(A...);
  static constexpr int kSlots = kR4DGuardSlots;
  static Fn& real(int i) {
    static Fn t[kSlots] = {};
    return t[i];
  }
  static const char*& name(int i) {
    static const char* t[kSlots] = {};
    return t[i];
  }
  template <int I> static int call(A... a) {
    const int rc = real(I)(a...);
    std::string what;
    if (r4d_rad_status_is_device(rc) && r4d_device_status_faulted(name(I), &what))
      r4d_device_fault_note(what);
    return rc;
  }
  template <int... I> static Fn slot(int i, std::integer_sequence<int, I...>) {
    static const Fn t[] = { &call<I>... };
    return t[i];
  }
  static Fn wrap(int i, Fn f, const char* nm) {
    if (!f || i < 0 || i >= kSlots) return f;
    real(i) = f;
    name(i) = nm;
    return slot(i, std::make_integer_sequence<int, kSlots>{});
  }
};

// What the scheduler does to the world. The real one starts processes; the tests' fake does not.
struct R4DSchedIO {
  virtual ~R4DSchedIO() {}
  // Start `row` seeing `cards` (indices into the run's cards, in rank order). False, with the
  // reason, when nothing was started.
  virtual bool spawn(int row, const std::vector<int>& cards, long* pid, std::string* why) = 0;
  // One finished child, without blocking: 1 with its pid and wait status, 0 when none has
  // finished, -1 with the errno (EINTR is retried; ECHILD means no child is left).
  virtual int reap(long* pid, int* status, int* err) = 0;
  virtual void kill(long pid) = 0;
  // What the child wrote; asked once, when it is reaped or given up on.
  virtual std::string output(long pid) = 0;
  // What a running child has written so far, without consuming it, so a fault line is seen while
  // the child is still alive. False when it cannot be read (then only the reap sees it).
  virtual bool peek(long pid, std::string* text) {
    (void)pid;
    (void)text;
    return false;
  }
  virtual double now() = 0;
  virtual void sleep(double s) = 0;
  // Live queues on each card, [compute, SDMA, XGMI SDMA], counted over every process. False
  // when they cannot all be read.
  virtual bool sample(std::vector<std::array<int, 3>>* per_card, std::string* why) {
    (void)per_card;
    (void)why;
    return false;
  }
};

struct R4DSchedConfig {
  int cards = 0;
  int jobs = 2;               // one-card rows at once on a card
  int max_running = 0;        // children at once on the machine; 0 no cap beyond the cards'
  double row_timeout = 600;   // seconds a child may run
  double abort_grace = 30;    // after a fault, seconds the running children may take to finish
  double kill_wait = 10;      // after SIGKILL, seconds to wait for the reap
  double tick = 0.05;         // seconds between polls
  bool monitor = false;       // sample the queues every tick
  // Per card, the most live queues of each SDMA kind before the pass is stopped; -1 no limit.
  std::vector<int> sdma_budget, xgmi_budget;
};

enum R4DRowState {
  R4D_ROW_PENDING = 0,
  R4D_ROW_RUNNING,
  R4D_ROW_OK,
  R4D_ROW_SKIP,
  R4D_ROW_FAIL,          // the row's own FAIL lines: may be run again alone
  R4D_ROW_SPAWN_FAILED,  // never started: may be tried again alone
  R4D_ROW_FAULT,         // a device or runtime fault: the pass stops
  R4D_ROW_NOT_RUN,       // not started, or stopped, because of a fault elsewhere
  R4D_ROW_NOFIT,         // the run's cards cannot hold it (its request says why): a skip
};

struct R4DRowRun {
  R4DRowState state = R4D_ROW_PENDING;
  long pid = 0;
  std::vector<int> cards;
  double t0 = 0, secs = 0;
  std::string out;  // what the child wrote
  std::string why;  // for FAIL, FAULT, NOT_RUN and SPAWN_FAILED
  int status = 0;
  bool killed = false;
  bool live_fault = false;  // a fault line was seen while it ran
  size_t scanned = 0;       // how far its output has been searched for one
  double kill_t = 0;
};

struct R4DFault {
  bool hit = false;
  int row = -1;
  long pid = 0;
  std::vector<int> cards;
  std::string why;
};

// The request a row's retry makes: a row that failed while running keeps its physical cards and
// their rank order, so a card-specific failure is not hidden by a pass on another card. A row
// that never started (a failed spawn) had no placement to keep, and is placed afresh.
inline R4DRequest r4d_retry_request(const R4DRequest& q, const R4DRowRun& x) {
  R4DRequest r = q;
  if (x.state == R4D_ROW_FAIL && !x.cards.empty()) r.pin = x.cards;
  return r;
}

// The pending order: a request that locks every card first, then the widest, then one that locks
// its card before one that shares it, each in row order. The larger mask goes first.
inline int r4d_sched_rank(const R4DRequest& q, int cards) {
  return (q.lock_all ? (cards + 1) * 2 : q.k * 2) + (q.lock_own ? 1 : 0);
}

class R4DSched {
 public:
  R4DSched(const R4DSchedConfig& cfg, R4DSchedIO* io) : cfg_(cfg), io_(io) {}

  // Runs `rows` (indices into `req`, which holds every row's request). `done(row)` is called once
  // per row as soon as its final state is known; `log` gets one line per event worth printing.
  void run(const std::vector<int>& rows, const std::vector<R4DRequest>& req,
           const std::function<void(int)>& done, const std::function<void(const std::string&)>& log) {
    const int C = cfg_.cards;
    res.assign(req.size(), R4DRowRun());
    used_.assign((size_t)C, 0);
    locked_.assign((size_t)C, 0);
    peak_used.assign((size_t)C, 0);
    peak_queues.assign((size_t)C, std::array<int, 3>{ { 0, 0, 0 } });
    lock_all_ = false;
    multi_ = 0;
    peak_running = 0;
    fault = R4DFault();
    std::vector<int> pending;
    for (const int r : rows) {
      if (!req[(size_t)r].nofit) { pending.push_back(r); continue; }
      res[(size_t)r].why = req[(size_t)r].why;
      res[(size_t)r].state = R4D_ROW_NOFIT;
      done(r);
    }
    std::stable_sort(pending.begin(), pending.end(), [&](int a, int b) {
      return r4d_sched_rank(req[(size_t)a], C) > r4d_sched_rank(req[(size_t)b], C);
    });
    std::vector<int> running;
    bool aborting = false, monitor_off = !cfg_.monitor;
    double abort_t0 = 0;
    auto note_fault = [&](int r, long pid, const std::vector<int>& cards, const std::string& why) {
      const std::string said = r >= 0 ? describe(r, why) : why;
      if (fault.hit) {
        log("also: " + said);
        return;
      }
      fault.hit = true;
      fault.row = r;
      fault.pid = pid;
      fault.cards = cards;
      fault.why = why;
      aborting = true;
      abort_t0 = io_->now();
      log("device fault: " + said + "; nothing more is started");
    };
    auto release = [&](int r) {
      const R4DRequest& q = req[(size_t)r];
      for (const int c : res[(size_t)r].cards) {
        --used_[(size_t)c];
        if (q.lock_own || q.lock_all) locked_[(size_t)c] = 0;
      }
      if (q.lock_all) lock_all_ = false;
      if (q.k > 1 && !q.lock_all) --multi_;
    };
    auto finish = [&](int r, R4DRowState st, const std::string& why) {
      R4DRowRun& x = res[(size_t)r];
      x.state = st;
      if (!why.empty()) x.why = why;
      done(r);
    };

    // The queue monitor: a sample of every card's live queues. Unreadable means one child at a
    // time from then on; over the limit is a fault. It runs once before the first child is
    // admitted, so neither is found only after a burst of admissions.
    auto monitor = [&]() {
      if (monitor_off || aborting) return;
      std::vector<std::array<int, 3>> q;
      std::string why;
      if (!io_->sample(&q, &why) || (int)q.size() != C) {
        monitor_off = true;
        if (cfg_.max_running != 1) {
          cfg_.max_running = 1;
          log("queue monitor: " + (why.empty() ? std::string("unreadable") : why) +
              "; one child at a time from here on");
        }
      } else {
        for (int c = 0; c < C && !aborting; ++c) {
          for (int t = 0; t < 3; ++t)
            peak_queues[(size_t)c][(size_t)t] =
                std::max(peak_queues[(size_t)c][(size_t)t], q[(size_t)c][(size_t)t]);
          const int b1 = c < (int)cfg_.sdma_budget.size() ? cfg_.sdma_budget[(size_t)c] : -1;
          const int b4 = c < (int)cfg_.xgmi_budget.size() ? cfg_.xgmi_budget[(size_t)c] : -1;
          const bool over1 = b1 >= 0 && q[(size_t)c][1] > b1;
          const bool over4 = b4 >= 0 && q[(size_t)c][2] > b4;
          if (!over1 && !over4) continue;
          int on = -1;
          for (const int r : running)
            for (const int k : res[(size_t)r].cards)
              if (k == c && on < 0) on = r;
          const std::string what = over1 ? "SDMA" : "XGMI SDMA";
          const int have = over1 ? q[(size_t)c][1] : q[(size_t)c][2];
          const int lim = over1 ? b1 : b4;
          note_fault(on, on >= 0 ? res[(size_t)on].pid : 0, std::vector<int>{ c },
                     "card " + std::to_string(c) + " holds " + std::to_string(have) + " live " +
                         what + " queues, over the monitor's limit of " + std::to_string(lim));
        }
      }
    };
    monitor();

    // A running child's output, searched as it grows: a fault line stops admissions now, not at
    // the child's exit or deadline. The text stays in the capture for the report.
    auto watch = [&]() {
      for (const int r : running) {
        R4DRowRun& x = res[(size_t)r];
        if (x.killed || x.live_fault) continue;
        std::string text;
        if (!io_->peek(x.pid, &text) || text.size() <= x.scanned) continue;
        const std::string line = r4d_fault_line(text.substr(x.scanned));
        const size_t nl = text.rfind('\n');
        if (nl != std::string::npos && nl + 1 > x.scanned) x.scanned = nl + 1;
        if (line.empty()) continue;
        x.live_fault = true;
        x.why = line;
        note_fault(r, x.pid, x.cards, line);
      }
    };

    for (;;) {
      watch();
      // ---- admit
      if (!aborting) {
        const bool idle = running.empty();
        const size_t before = pending.size();
        std::vector<char> blocked((size_t)C, 0);
        for (size_t i = 0; i < pending.size();) {
          if (cfg_.max_running > 0 && (int)running.size() >= cfg_.max_running) break;
          const int r = pending[i];
          const R4DRequest& q = req[(size_t)r];
          std::vector<int> pick;
          if (!choose(q, blocked, running.empty(), &pick)) {
            // A waiting row that needs its cards to itself holds them against later, smaller
            // rows, so a stream of one-card rows cannot starve it.
            if (q.lock_all) break;
            if (q.lock_own)
              for (const int c : q.pin.empty() ? prospective(q.k) : q.pin) blocked[(size_t)c] = 1;
            ++i;
            continue;
          }
          pending.erase(pending.begin() + (long)i);
          R4DRowRun& x = res[(size_t)r];
          x.cards = pick;
          for (const int c : pick) {
            ++used_[(size_t)c];
            if (q.lock_own || q.lock_all) locked_[(size_t)c] = 1;
            peak_used[(size_t)c] = std::max(peak_used[(size_t)c], used_[(size_t)c]);
          }
          if (q.lock_all) lock_all_ = true;
          if (q.k > 1 && !q.lock_all) ++multi_;
          long pid = 0;
          std::string why;
          if (!io_->spawn(r, pick, &pid, &why)) {
            release(r);  // never started: its reservation goes back now
            finish(r, R4D_ROW_SPAWN_FAILED, why.empty() ? "could not start the child" : why);
            continue;
          }
          x.pid = pid;
          x.t0 = io_->now();
          x.state = R4D_ROW_RUNNING;
          running.push_back(r);
          peak_running = std::max(peak_running, (int)running.size());
        }
        // Nothing running and nothing placed: what is left can never be placed. Said, not
        // waited on.
        if (idle && running.empty() && !pending.empty() && pending.size() == before) {
          for (const int r : pending) {
            log("row " + std::to_string(r) + ": no placement fits it on " + std::to_string(C) +
                " card(s)");
            finish(r, R4D_ROW_NOT_RUN, "no placement fits it");
          }
          pending.clear();
        }
      }
      if (running.empty() && (aborting || pending.empty())) break;

      // ---- reap
      bool reaped = false;
      for (;;) {
        long pid = 0;
        int st = 0, err = 0;
        const int rc = io_->reap(&pid, &st, &err);
        if (rc == 0) break;
        if (rc < 0) {
          if (err == EINTR) continue;
          if (err == ECHILD && !running.empty()) {
            // Children the parent started and can no longer wait for: their state is unknown.
            for (const int r : running) {
              release(r);
              res[(size_t)r].out = io_->output(res[(size_t)r].pid);
              note_fault(r, res[(size_t)r].pid, res[(size_t)r].cards, "lost track of a child");
              finish(r, R4D_ROW_FAULT, "lost: waitpid has no child");
            }
            running.clear();
            reaped = true;
          }
          break;
        }
        auto it = std::find_if(running.begin(), running.end(),
                               [&](int r) { return res[(size_t)r].pid == pid; });
        if (it == running.end()) continue;
        const int r = *it;
        running.erase(it);
        reaped = true;
        release(r);
        R4DRowRun& x = res[(size_t)r];
        x.secs = io_->now() - x.t0;
        x.status = st;
        x.out = io_->output(pid);
        classify(r, st, aborting, note_fault, finish);
      }
      if (running.empty() && (aborting || pending.empty())) break;

      // ---- deadlines
      const double now = io_->now();
      for (const int r : running) {
        R4DRowRun& x = res[(size_t)r];
        if (x.killed) continue;
        if (now - x.t0 > cfg_.row_timeout) {
          char b[64];
          std::snprintf(b, sizeof b, "no exit after %.0f s", cfg_.row_timeout);
          x.why = b;
          x.killed = true;
          x.kill_t = now;
          io_->kill(x.pid);
          note_fault(r, x.pid, x.cards, b);
        } else if (aborting && now - abort_t0 > cfg_.abort_grace) {
          x.why = "stopped: the pass stopped at a device fault";
          x.killed = true;
          x.kill_t = now;
          io_->kill(x.pid);
          log("killed pid " + std::to_string(x.pid) + " (row " + std::to_string(r) + ")");
        }
      }
      // A child that does not go after SIGKILL is stuck in the driver; it keeps its reservation
      // and, once every child left has been killed and waited for, the run gives up on them.
      bool stuck = !running.empty();
      for (const int r : running) {
        const R4DRowRun& x = res[(size_t)r];
        if (!x.killed || now - x.kill_t <= cfg_.kill_wait) stuck = false;
      }
      if (stuck) {
        for (const int r : running) {
          R4DRowRun& x = res[(size_t)r];
          x.secs = now - x.t0;
          x.out = io_->output(x.pid);
          log("pid " + std::to_string(x.pid) + " was not reaped; giving up on it");
          finish(r, r == fault.row ? R4D_ROW_FAULT : R4D_ROW_NOT_RUN,
                 x.why.empty() ? "not reaped" : x.why + ", not reaped");
        }
        running.clear();
        aborting = true;
        break;
      }

      // ---- the queue monitor: a backstop, not the budget
      monitor();

      if (!reaped) io_->sleep(cfg_.tick);
    }
    for (const int r : pending) finish(r, R4D_ROW_NOT_RUN, not_run_why());
  }

  std::vector<R4DRowRun> res;     // by row
  R4DFault fault;
  std::vector<int> peak_used;     // per card: the most children holding it at once
  int peak_running = 0;
  std::vector<std::array<int, 3>> peak_queues;  // per card: the monitor's highest counts

  std::string not_run_why() const {
    if (!fault.hit) return "not run";
    std::string s = "NOT RUN: device fault in ";
    s += fault.row >= 0 ? "row " + std::to_string(fault.row) : std::string("the pass");
    if (fault.pid) s += ", pid " + std::to_string(fault.pid);
    s += ", card(s) " + cards_text(fault.cards);
    return s;
  }

  static std::string cards_text(const std::vector<int>& cards) {
    std::string s;
    for (size_t i = 0; i < cards.size(); ++i) s += (i ? "," : "") + std::to_string(cards[i]);
    return s.empty() ? std::string("-") : s;
  }

 private:
  R4DSchedConfig cfg_;
  R4DSchedIO* io_;
  std::vector<int> used_;     // per card: children that see it
  std::vector<char> locked_;  // per card: held by a child that needs it alone
  bool lock_all_ = false;     // a child holds the machine
  int multi_ = 0;             // multi-card children running

  std::string describe(int r, const std::string& why) const {
    return "row " + std::to_string(r) + " (pid " + std::to_string(res[(size_t)r].pid) +
           ", card(s) " + cards_text(res[(size_t)r].cards) + "): " + why;
  }

  // The cards a waiting lock_own request would take: the least used, lowest index first.
  std::vector<int> prospective(int k) const {
    std::vector<int> idx((size_t)cfg_.cards);
    for (int c = 0; c < cfg_.cards; ++c) idx[(size_t)c] = c;
    std::stable_sort(idx.begin(), idx.end(),
                     [&](int a, int b) { return used_[(size_t)a] < used_[(size_t)b]; });
    idx.resize((size_t)std::min(k, cfg_.cards));
    return idx;
  }

  bool choose(const R4DRequest& q, const std::vector<char>& blocked, bool idle,
              std::vector<int>* pick) const {
    const int C = cfg_.cards;
    pick->clear();
    if (q.k < 1 || q.k > C) return false;
    if (!q.pin.empty()) {
      // A pinned placement: the same cards in the same order, under the same rules.
      if ((int)q.pin.size() != q.k) return false;
      for (size_t i = 0; i < q.pin.size(); ++i) {
        const int c = q.pin[i];
        if (c < 0 || c >= C) return false;
        for (size_t j = 0; j < i; ++j)
          if (q.pin[j] == c) return false;
      }
      if (q.lock_all) {
        if (!idle || lock_all_) return false;
        for (int c = 0; c < C; ++c)
          if (blocked[(size_t)c]) return false;
      } else {
        if (lock_all_) return false;
        if (q.lock_own && q.k > 1 && multi_ > 0) return false;
        for (const int c : q.pin) {
          if (blocked[(size_t)c] || locked_[(size_t)c]) return false;
          if (q.lock_own ? used_[(size_t)c] != 0 : used_[(size_t)c] >= cfg_.jobs) return false;
        }
      }
      *pick = q.pin;
      return true;
    }
    if (q.lock_all) {
      if (!idle || lock_all_) return false;
      for (int c = 0; c < C; ++c)
        if (blocked[(size_t)c]) return false;
      for (int c = 0; c < q.k; ++c) pick->push_back(c);
      return true;
    }
    if (lock_all_) return false;
    if (q.lock_own) {
      if (q.k > 1 && multi_ > 0) return false;  // one multi-card row at a time
      for (int c = 0; c < C && (int)pick->size() < q.k; ++c)
        if (!used_[(size_t)c] && !blocked[(size_t)c]) pick->push_back(c);
      if ((int)pick->size() == q.k) return true;
      pick->clear();
      return false;
    }
    int best = -1;
    for (int c = 0; c < C; ++c) {
      if (locked_[(size_t)c] || blocked[(size_t)c] || used_[(size_t)c] >= cfg_.jobs) continue;
      if (best < 0 || used_[(size_t)c] < used_[(size_t)best]) best = c;
    }
    if (best < 0) return false;
    pick->push_back(best);
    return true;
  }

  template <class NoteFault, class Finish>
  void classify(int r, int st, bool aborting, NoteFault& note_fault, Finish& finish) {
    R4DRowRun& x = res[(size_t)r];
    if (x.killed) {
      // Killed by the parent: for its deadline (already the fault), or after another's fault.
      finish(r, fault.row == r || x.live_fault ? R4D_ROW_FAULT : R4D_ROW_NOT_RUN, x.why);
      return;
    }
    const bool exited = (st & 0x7f) == 0;
    const int code = (st >> 8) & 0xff;
    const int sig = st & 0x7f;
    if (!exited) {
      const std::string why = "child died: signal " + std::to_string(sig);
      note_fault(r, x.pid, x.cards, why);
      finish(r, R4D_ROW_FAULT, why);
      return;
    }
    if (code == R4D_CH_VIS) {
      const std::string why = "the child saw cards outside its mask";
      note_fault(r, x.pid, x.cards, why);
      finish(r, R4D_ROW_FAULT, why);
      return;
    }
    if (code == R4D_CH_ORPHAN) {
      const std::string why = "the child could not tie its life to the parent's";
      note_fault(r, x.pid, x.cards, why);
      finish(r, R4D_ROW_FAULT, why);
      return;
    }
    if (code == R4D_CH_DEVICE) {
      const std::string line = r4d_fault_line(x.out);
      const std::string why = "the child reported a device or runtime error" +
                              (line.empty() ? std::string() : ": " + line);
      note_fault(r, x.pid, x.cards, why);
      finish(r, R4D_ROW_FAULT, why);
      return;
    }
    if (code != R4D_CH_OK && code != R4D_CH_FAIL && code != R4D_CH_SKIP) {
      const std::string why = "child exit " + std::to_string(code);
      note_fault(r, x.pid, x.cards, why);
      finish(r, R4D_ROW_FAULT, why);
      return;
    }
    const std::string line = r4d_fault_line(x.out);
    if (!line.empty()) {
      note_fault(r, x.pid, x.cards, line);
      finish(r, R4D_ROW_FAULT, line);
      return;
    }
    (void)aborting;
    finish(r, code == R4D_CH_OK ? R4D_ROW_OK : code == R4D_CH_SKIP ? R4D_ROW_SKIP : R4D_ROW_FAIL,
           std::string());
  }
};

// ------------------------------------------------------------------ the real hands

// posix_spawn with the child narrowed to its cards (r4d_vis_child_env), leading a process group of
// its own, and its stdout and stderr in a memfd of its own, waitpid without blocking, SIGKILL to
// the child's process group, and the KFD's live queues on
// the run's cards, read under `root` ("" on a real machine). `argv(row)` is the child's command
// line; argv[0] is the file executed. posix_spawn, not fork: the parent's HIP runtime has threads
// up, and only exec resets them.
struct R4DProcessIO : R4DSchedIO {
  std::function<std::vector<std::string>(int)> argv;
  std::vector<R4DVisCard> cards;
  std::string root;
  std::vector<std::pair<long, int>> fds;  // pid, memfd

  ~R4DProcessIO() override {
    for (const auto& f : fds) ::close(f.second);
  }
  bool spawn(int row, const std::vector<int>& cs, long* pid, std::string* why) override {
    std::vector<std::string> a = argv(row);
    if (a.empty()) { *why = "no command line"; return false; }
    std::vector<char*> av;
    for (std::string& x : a) av.push_back(x.data());
    av.push_back(nullptr);
    std::vector<std::string> uuids, bdfs;
    for (const int c : cs) {
      uuids.push_back(cards[(size_t)c].uuid);
      bdfs.push_back(cards[(size_t)c].bdf);
    }
    std::vector<std::string> env_s = r4d_vis_child_env(environ, uuids, bdfs);
    std::vector<char*> env;
    for (std::string& v : env_s) env.push_back(v.data());
    env.push_back(nullptr);
    const int fd = memfd_create("r4d_selftest_row", MFD_CLOEXEC);
    if (fd < 0) { *why = std::string("memfd_create: ") + std::strerror(errno); return false; }
    posix_spawn_file_actions_t fa;
    posix_spawn_file_actions_init(&fa);
    posix_spawn_file_actions_adddup2(&fa, fd, 1);
    posix_spawn_file_actions_adddup2(&fa, fd, 2);
    // Each child leads a process group of its own, so a kill reaches anything it started too.
    posix_spawnattr_t at;
    posix_spawnattr_init(&at);
    posix_spawnattr_setflags(&at, POSIX_SPAWN_SETPGROUP);
    posix_spawnattr_setpgroup(&at, 0);
    pid_t p = 0;
    const int rc = posix_spawn(&p, av[0], &fa, &at, av.data(), env.data());
    posix_spawnattr_destroy(&at);
    posix_spawn_file_actions_destroy(&fa);
    if (rc != 0) {
      ::close(fd);
      *why = std::string("posix_spawn: ") + std::strerror(rc);
      return false;
    }
    fds.push_back({ (long)p, fd });
    *pid = (long)p;
    return true;
  }
  int reap(long* pid, int* status, int* err) override {
    const pid_t w = ::waitpid(-1, status, WNOHANG);
    if (w > 0) { *pid = (long)w; return 1; }
    if (w == 0) return 0;
    *err = errno;
    return -1;
  }
  // The child's whole process group (it leads one), then the child itself in case the group was
  // already gone.
  void kill(long pid) override {
    ::kill(-(pid_t)pid, SIGKILL);
    ::kill((pid_t)pid, SIGKILL);
  }
  bool peek(long pid, std::string* text) override {
    for (const auto& f : fds) {
      if (f.first != pid) continue;
      const off_t len = ::lseek(f.second, 0, SEEK_END);
      text->clear();
      if (len <= 0) return len == 0;
      text->resize((size_t)len);
      const ssize_t got = ::pread(f.second, &(*text)[0], (size_t)len, 0);
      if (got < 0) return false;
      text->resize((size_t)got);
      return true;
    }
    return false;
  }
  std::string output(long pid) override {
    std::string o;
    for (size_t i = 0; i < fds.size(); ++i) {
      if (fds[i].first != pid) continue;
      const int fd = fds[i].second;
      const off_t len = ::lseek(fd, 0, SEEK_END);
      if (len > 0) {
        o.resize((size_t)len);
        if (::pread(fd, &o[0], (size_t)len, 0) != len) o = "(the child's output could not be read)\n";
      }
      ::close(fd);
      fds.erase(fds.begin() + (long)i);
      break;
    }
    return o;
  }
  double now() override {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
  }
  void sleep(double s) override {
    timespec ts{ (time_t)s, (long)((s - (double)(time_t)s) * 1e9) };
    while (::nanosleep(&ts, &ts) != 0 && errno == EINTR) {}
  }
  // Every process's live queues on the run's cards, the parent's and other users' included: the
  // driver's pools do not care whose a queue is. A process that is gone holds none; one that
  // cannot be read makes the sample unknown.
  bool sample(std::vector<std::array<int, 3>>* per_card, std::string* why) override {
    std::vector<long> pids;
    if (!r4d_kfd_pids(root, &pids, why)) return false;
    std::vector<uint32_t> ids;
    for (const R4DVisCard& c : cards) {
      if (!c.gpu_id) { *why = c.bdf + " has no KFD gpu_id"; return false; }
      ids.push_back(c.gpu_id);
    }
    R4DKfdCounts n(ids.size());
    for (const long p : pids) {
      std::vector<R4DKfdQueue> qs;
      if (r4d_kfd_queues(root, p, &qs, why) == R4D_KFD_UNKNOWN) return false;
      r4d_kfd_count(qs, ids, &n);
    }
    per_card->assign(ids.size(), std::array<int, 3>{ { 0, 0, 0 } });
    for (size_t c = 0; c < ids.size(); ++c)
      for (int t = 0; t < 3; ++t) (*per_card)[c][(size_t)t] = n.n[c][(size_t)t];
    return true;
  }
};
