/* r4d_attn_list_test.cpp -- attn_paged_list (r4d_attn_paged_list_h256_gqa6.hip) on a card.
 *
 *     r4d_attn_list_test <libr4d.so> [--bench] [--bench-only] [--sizes]
 *
 * Calls the entry points by symbol (dlsym), so it needs no engine and no row table: the dense
 * attn_paged decode (r4d_rad_attn_decode_h256_*) is the oracle for full lists, a host f32 attention
 * over the same cache for random ones.
 *
 *   full    a list of every position up to the row's own equals attn_paged (bf16, fp8 with
 *           per-sequence descales, fp8_v4, k6_v4): one row, a single page, a single key, a ragged
 *           batch of three sequences (bit-exact: same split count), and verify rows (several rows a
 *           sequence, each its own causal list; attn_paged splits them differently, so within
 *           1e-3 + one bf16 step, both checked against the host reference too).
 *   random  sink 4 + 4096 random + window 512 keys (sel_max 4612) at 32k and 128k context, counts
 *           below sel_max with -1 padding, a zero-count row, two sequences of two rows (ragged),
 *           against the host reference (bf16, fp8); the dense kernel's own error against the same
 *           reference is printed beside it.
 *   --bench microseconds a call, one decode row: dense attn_paged at 32k / 128k / 512k against the
 *           list at 4612 keys, bf16 and fp8. Calls rotate over up to 16 layers' caches (a 4 GiB
 *           budget, one layer at 512k) and 16 lists, so the on-die cache does not hold a layer.
 *
 * The caches are filled from a hash of the element index, so the host reference recomputes any
 * key without a copy of a 1-2 GiB cache. Page tables are random permutations. Exit 0 when every
 * check passes.
 */
#include "rad_abi.h"

#include <hip/hip_runtime_api.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <random>
#include <string>
#include <vector>

namespace {

constexpr int HD = 256, GQA = 6, QH = 24, KVH = 4, BS = 16;

#define HIPCK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { \
    std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, hipGetErrorString(e_)); \
    std::exit(2); } } while (0)

typedef int (*LaunchFn)(const RadArgs*, RadStream);
typedef int64_t (*ScratchFn)(const RadArgs*);

/* cache kinds: 0 bf16, 1 fp8 e4m3, 2 fp8_v4, 3 k6_v4 */
const char* kKindName[4] = {"bf16", "fp8", "fp8_v4", "k6_v4"};
const int   kRow[4]      = {512, 512, 400, 352};       /* a token's row: elements (bf16) or bytes */
const int   kElem[4]     = {2, 1, 1, 1};

struct Lib {
    void* h = nullptr;
    LaunchFn dense[4], list[4];
    ScratchFn dense_scr[4], list_scr;
    template <class F> F sym(const char* n) {
        F f = (F)dlsym(h, n);
        if (!f) { std::fprintf(stderr, "missing symbol %s\n", n); std::exit(2); }
        return f;
    }
    explicit Lib(const char* path) {
        h = dlopen(path, RTLD_LAZY | RTLD_LOCAL);
        if (!h) { std::fprintf(stderr, "%s\n", dlerror()); std::exit(2); }
        const char* dn[4] = {"r4d_rad_attn_decode_h256_bf16", "r4d_rad_attn_decode_h256_fp8",
                             "r4d_rad_attn_decode_h256_fp8v4", "r4d_rad_attn_decode_h256_k6v4"};
        const char* ds[4] = {"r4d_rad_attn_decode_h256_scratch", "r4d_rad_attn_decode_h256_scratch",
                             "r4d_rad_attn_decode_h256_v4_scratch",
                             "r4d_rad_attn_decode_h256_k6_scratch"};
        const char* ln[4] = {"r4d_rad_attn_list_h256_bf16", "r4d_rad_attn_list_h256_fp8",
                             "r4d_rad_attn_list_h256_fp8v4", "r4d_rad_attn_list_h256_k6v4"};
        for (int k = 0; k < 4; ++k) {
            dense[k] = sym<LaunchFn>(dn[k]);
            dense_scr[k] = sym<ScratchFn>(ds[k]);
            list[k] = sym<LaunchFn>(ln[k]);
        }
        list_scr = sym<ScratchFn>("r4d_rad_attn_list_h256_scratch");
    }
};

/* ---- deterministic values ------------------------------------------------------------------- */
inline uint64_t mix(uint64_t x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}
inline uint16_t f2bf(float f) {
    uint32_t u; std::memcpy(&u, &f, 4);
    u += 0x7fff + ((u >> 16) & 1);
    return (uint16_t)(u >> 16);
}
inline float bf2f(uint16_t b) { uint32_t u = (uint32_t)b << 16; float f; std::memcpy(&f, &u, 4); return f; }
inline float e4m3(uint8_t c) {
    const int e = (c >> 3) & 15, m = c & 7;
    const float v = e ? std::ldexp(1.0f + m / 8.0f, e - 7) : std::ldexp(m / 8.0f, -6);
    return (c & 0x80) ? -v : v;
}
/* magnitude <= 1.875, never the NaN code */
inline uint8_t e4m3_code(uint64_t h) { return (uint8_t)((h % 0x40) | (((h >> 8) & 1) << 7)); }

/* Element i of a cache of `kind` (a bf16 element, or a byte). */
inline uint16_t cache_bf16(uint64_t seed, uint64_t i) {
    const uint64_t h = mix(seed ^ (i * 0x100000001B3ull));
    return f2bf(((float)(h & 0xffff) / 65536.0f - 0.5f) * 2.0f);
}
inline uint8_t cache_byte(int kind, uint64_t seed, uint64_t i) {
    const uint64_t h = mix(seed ^ (i * 0x100000001B3ull));
    const int b = (int)(i % (uint64_t)kRow[kind]);
    if (kind == 1) return e4m3_code(h);
    if (kind == 2) {                      /* E4M3 K | int4 V | f16 V scales (0.0625) */
        if (b < 256) return e4m3_code(h);
        if (b >= 384) return (b & 1) ? 0x2c : 0x00;
        return (uint8_t)h;
    }
    if (b >= 320) return (b & 1) ? 0x2c : 0x00;   /* k6_v4: K and V scales at 320 and 336 */
    return (uint8_t)h;
}

/* ---- a batch: sequences, pages, queries ------------------------------------------------------ */
struct Batch {
    std::vector<int> ctx, qlen;           /* per sequence; ctx includes this step's rows */
    int rows = 0, width = 0, pages = 0;
    std::vector<int> bt, cu;              /* [seqs, width], [seqs + 1] */
    std::vector<float> kds, vds;          /* [seqs, KVH] */
    std::vector<uint16_t> q;              /* [rows, QH, HD] */
    int seqs() const { return (int)ctx.size(); }
};

Batch make_batch(const std::vector<int>& ctx, const std::vector<int>& qlen, uint64_t seed) {
    Batch b;
    b.ctx = ctx; b.qlen = qlen;
    std::mt19937_64 rng(seed);
    b.cu.push_back(0);
    int need = 0;
    for (size_t s = 0; s < ctx.size(); ++s) {
        b.rows += qlen[s];
        b.cu.push_back(b.rows);
        const int np = (ctx[s] + BS - 1) / BS;
        b.width = std::max(b.width, np);
        need += np;
    }
    b.pages = need + 7;                   /* a few pages no sequence owns */
    std::vector<int> perm(b.pages);
    for (int i = 0; i < b.pages; ++i) perm[i] = i;
    std::shuffle(perm.begin(), perm.end(), rng);
    b.bt.assign((size_t)ctx.size() * b.width, -1);
    int at = 0;
    for (size_t s = 0; s < ctx.size(); ++s)
        for (int p = 0; p < (ctx[s] + BS - 1) / BS; ++p) b.bt[s * b.width + p] = perm[at++];
    std::uniform_real_distribution<float> u(0.5f, 1.5f);
    for (size_t i = 0; i < ctx.size() * KVH; ++i) { b.kds.push_back(u(rng)); b.vds.push_back(u(rng)); }
    b.q.resize((size_t)b.rows * QH * HD);
    for (size_t i = 0; i < b.q.size(); ++i) {
        const uint64_t h = mix(seed * 31 + i);
        b.q[i] = f2bf(((float)(h & 0xffff) / 65536.0f - 0.5f) * 16.0f);
    }
    return b;
}

/* A device cache of `pages` pages, filled from the hash in 64 MiB pieces. */
struct Dev {
    void* p = nullptr; size_t n = 0;
    Dev() = default;
    explicit Dev(size_t bytes) : n(bytes) { if (bytes) HIPCK(hipMalloc(&p, bytes)); }
    ~Dev() { if (p) (void)hipFree(p); }
    Dev(const Dev&) = delete;
    Dev& operator=(const Dev&) = delete;
    Dev(Dev&& o) noexcept : p(o.p), n(o.n) { o.p = nullptr; o.n = 0; }
    Dev& operator=(Dev&& o) noexcept {
        if (this != &o) { if (p) (void)hipFree(p); p = o.p; n = o.n; o.p = nullptr; o.n = 0; }
        return *this;
    }
    template <class T> void put(const std::vector<T>& v) {
        HIPCK(hipMemcpy(p, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice));
    }
};
size_t cache_bytes(int kind, int pages) { return (size_t)pages * KVH * BS * kRow[kind] * kElem[kind]; }
void fill_cache(Dev& d, int kind, int pages, uint64_t seed) {
    const uint64_t elems = (uint64_t)pages * KVH * BS * kRow[kind];
    const uint64_t piece = (64ull << 20) / kElem[kind];
    std::vector<uint8_t> h(piece * kElem[kind]);
    for (uint64_t i0 = 0; i0 < elems; i0 += piece) {
        const uint64_t n = std::min(piece, elems - i0);
        if (kind == 0) {
            uint16_t* w = (uint16_t*)h.data();
            for (uint64_t i = 0; i < n; ++i) w[i] = cache_bf16(seed, i0 + i);
        } else {
            for (uint64_t i = 0; i < n; ++i) h[i] = cache_byte(kind, seed, i0 + i);
        }
        HIPCK(hipMemcpy((uint8_t*)d.p + i0 * kElem[kind], h.data(), n * kElem[kind],
                        hipMemcpyHostToDevice));
    }
}

/* ---- the calls ------------------------------------------------------------------------------- */
RadTensor ten(void* p, uint32_t dt, std::initializer_list<int64_t> shape) {
    RadTensor t{};
    t.data = p; t.dtype = dt; t.rank = (uint32_t)shape.size();
    int i = 0;
    for (int64_t s : shape) t.shape[i++] = s;
    int64_t acc = 1;
    for (int j = (int)t.rank - 1; j >= 0; --j) { t.stride[j] = acc; acc *= t.shape[j]; }
    return t;
}
RadParam pint(const char* k, long long v) { RadParam p{}; p.key = k; p.kind = RAD_P_INT; p.ival = v; return p; }

struct Call {
    std::vector<RadTensor> t;
    std::vector<RadParam> p;
    RadArgs a{};
    void seal(void* scratch, int64_t bytes) {
        a.t = t.data(); a.n_t = (int)t.size(); a.p = p.data(); a.n_p = (int)p.size();
        a.scratch = scratch; a.scratch_bytes = bytes; a.world_size = 1; a.kv_used_max_h = -1;
    }
};

/* Device operands of one batch. */
struct DevBatch {
    Dev q, bt, su, cu, kds, vds, out, sel, cnt, scratch;
    int64_t scratch_bytes = 0;
};

void upload(DevBatch& d, const Batch& b) {
    d.q = Dev(b.q.size() * 2); d.q.put(b.q);
    d.bt = Dev(b.bt.size() * 4); d.bt.put(b.bt);
    std::vector<int> su(b.ctx);
    d.su = Dev(su.size() * 4); d.su.put(su);
    d.cu = Dev(b.cu.size() * 4); d.cu.put(b.cu);
    d.kds = Dev(b.kds.size() * 4); d.kds.put(b.kds);
    d.vds = Dev(b.vds.size() * 4); d.vds.put(b.vds);
    d.out = Dev(b.q.size() * 2);
}

uint32_t kv_dtype(int kind) { return kind == 0 ? RAD_BF16 : kind == 1 ? RAD_F8E4M3 : RAD_U8; }

/* attn_paged's operands; `list` adds sel_slots / sel_count. */
Call make_call(const Batch& b, DevBatch& d, const Dev& kv, int kind, bool ragged, bool desc,
               int max_ctx, bool list, int sel_max) {
    Call c;
    c.t.push_back(ten(d.q.p, RAD_BF16, {b.rows, QH, HD}));
    c.t.push_back(ten(kv.p, kv_dtype(kind), {b.pages, KVH, BS, kRow[kind]}));
    c.t.push_back(ten(d.bt.p, RAD_I32, {b.seqs(), b.width}));
    c.t.push_back(ten(d.su.p, RAD_I32, {b.seqs()}));
    c.t.push_back(ten(desc ? d.kds.p : nullptr, RAD_F32, {b.seqs(), KVH}));
    c.t.push_back(ten(desc ? d.vds.p : nullptr, RAD_F32, {b.seqs(), KVH}));
    c.t.push_back(ten(ragged ? d.cu.p : nullptr, RAD_I32, {b.seqs() + 1}));
    c.t.push_back(ten(d.out.p, RAD_BF16, {b.rows, QH, HD}));
    int band = 1;
    for (int ql : b.qlen) band = std::max(band, ql);
    c.p = {pint("q_len", band), pint("head_dim", HD), pint("gqa", GQA), pint("block_size", BS),
           pint("causal", 1), pint("window", 0), pint("max_ctx", max_ctx)};
    if (list) {
        c.t.push_back(ten(d.sel.p, RAD_I32, {b.rows, sel_max}));
        c.t.push_back(ten(d.cnt.p, RAD_I32, {b.rows}));
        c.p.push_back(pint("sel_max", sel_max));
    }
    return c;
}

std::vector<uint16_t> run(const Lib& L, const Batch& b, DevBatch& d, const Dev& kv, int kind,
                          bool ragged, bool desc, int max_ctx, bool list, int sel_max) {
    Call c = make_call(b, d, kv, kind, ragged, desc, max_ctx, list, sel_max);
    c.seal(nullptr, 0);
    const int64_t need = list ? L.list_scr(&c.a) : L.dense_scr[kind](&c.a);
    if (need < 0) { std::fprintf(stderr, "scratch hook rc %lld\n", (long long)need); std::exit(2); }
    if (need > d.scratch_bytes) { d.scratch = Dev((size_t)need); d.scratch_bytes = need; }
    c.seal(d.scratch.p, d.scratch_bytes);
    HIPCK(hipMemset(d.out.p, 0xff, d.out.n));       /* NaN: an unwritten row shows */
    const int rc = list ? L.list[kind](&c.a, nullptr) : L.dense[kind](&c.a, nullptr);
    if (rc != 0) { std::fprintf(stderr, "launch rc %d\n", rc); std::exit(2); }
    HIPCK(hipDeviceSynchronize());
    std::vector<uint16_t> o(b.q.size());
    HIPCK(hipMemcpy(o.data(), d.out.p, o.size() * 2, hipMemcpyDeviceToHost));
    return o;
}

/* ---- host reference: f32 attention of row r over its list ------------------------------------ */
std::vector<float> reference(const Batch& b, int kind, uint64_t seed, bool desc,
                             const std::vector<int>& sel, int sel_max,
                             const std::vector<int>& cnt) {
    std::vector<float> out((size_t)b.rows * QH * HD, 0.0f);
    std::vector<float> k(HD), s;
    for (int sq = 0; sq < b.seqs(); ++sq)
        for (int r = b.cu[sq]; r < b.cu[sq + 1]; ++r) {
            const int n = cnt[r];
            for (int kh = 0; kh < KVH; ++kh) {
                const float kd = desc ? b.kds[sq * KVH + kh] : 1.0f;
                const float vd = desc ? b.vds[sq * KVH + kh] : 1.0f;
                std::vector<float> keys((size_t)n * HD), vals((size_t)n * HD);
                for (int j = 0; j < n; ++j) {
                    const int pos = sel[(size_t)r * sel_max + j];
                    const int pg = b.bt[(size_t)sq * b.width + pos / BS];
                    const uint64_t base = (((uint64_t)pg * KVH + kh) * BS + pos % BS) * kRow[kind];
                    for (int dd = 0; dd < HD; ++dd) {
                        keys[(size_t)j * HD + dd] = (kind == 0 ? bf2f(cache_bf16(seed, base + dd))
                                                     : e4m3(cache_byte(kind, seed, base + dd))) * kd;
                        vals[(size_t)j * HD + dd] = (kind == 0 ? bf2f(cache_bf16(seed, base + HD + dd))
                                                     : e4m3(cache_byte(kind, seed, base + HD + dd))) * vd;
                    }
                }
                for (int g = 0; g < GQA; ++g) {
                    const int h = kh * GQA + g;
                    const uint16_t* qp = &b.q[((size_t)r * QH + h) * HD];
                    s.assign(n, 0.0f);
                    float m = -INFINITY;
                    for (int j = 0; j < n; ++j) {
                        double acc = 0;
                        for (int dd = 0; dd < HD; ++dd) acc += (double)bf2f(qp[dd]) * keys[(size_t)j * HD + dd];
                        s[j] = (float)acc / 16.0f;
                        m = std::max(m, s[j]);
                    }
                    double l = 0;
                    for (int j = 0; j < n; ++j) { s[j] = std::exp(s[j] - m); l += s[j]; }
                    float* op = &out[((size_t)r * QH + h) * HD];
                    for (int j = 0; j < n; ++j) {
                        const float w = (float)(s[j] / l);
                        for (int dd = 0; dd < HD; ++dd) op[dd] += w * vals[(size_t)j * HD + dd];
                    }
                }
            }
        }
    return out;
}

/* ---- comparisons ------------------------------------------------------------------------------ */
int g_fail = 0;
/* maxulp: the largest difference over (1e-3 + one bf16 step at the reference value), the step
 * 2^(e - 7) for |ref| in [2^e, 2^(e+1)). A difference within it is 1e-3 absolute or one output
 * rounding: near zero the output is a cancelling sum, so a step there says nothing. */
struct Diff { double maxabs = 0, maxref = 0, maxulp = 0; long nan = 0; };
inline double bf16_ulp(double v) {
    v = std::max(std::fabs(v), 1.0 / (1 << 20));
    return 1e-3 + std::ldexp(1.0, (int)std::floor(std::log2(v)) - 7);
}
Diff diff_dev(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b) {
    Diff d;
    for (size_t i = 0; i < a.size(); ++i) {
        const float x = bf2f(a[i]), y = bf2f(b[i]);
        if (!std::isfinite(x) || !std::isfinite(y)) { ++d.nan; continue; }
        d.maxabs = std::max(d.maxabs, (double)std::fabs(x - y));
        d.maxref = std::max(d.maxref, (double)std::fabs(y));
        d.maxulp = std::max(d.maxulp, std::fabs(x - y) / bf16_ulp(y));
    }
    return d;
}
Diff diff_ref(const std::vector<uint16_t>& a, const std::vector<float>& r) {
    Diff d;
    for (size_t i = 0; i < a.size(); ++i) {
        const float x = bf2f(a[i]);
        if (!std::isfinite(x)) { ++d.nan; continue; }
        d.maxabs = std::max(d.maxabs, (double)std::fabs(x - r[i]));
        d.maxref = std::max(d.maxref, (double)std::fabs(r[i]));
        d.maxulp = std::max(d.maxulp, std::fabs(x - r[i]) / bf16_ulp(r[i]));
    }
    return d;
}
/* Passes when max|diff| <= tol, or, with `ulps` > 0, when every element is within `ulps` times
 * (1e-3 + one bf16 step) of the reference. */
void report(const char* what, const Diff& d, double tol, double ulps = 0) {
    const bool ok = d.nan == 0 && (d.maxabs <= tol || (ulps > 0 && d.maxulp <= ulps));
    std::printf("  %-4s %-58s max|diff| %.3e, %.2f of 1e-3+ulp (max|ref| %.3f)%s\n", ok ? "ok" : "FAIL",
                what, d.maxabs, d.maxulp, d.maxref, d.nan ? " NONFINITE" : "");
    if (!ok) ++g_fail;
}

/* Full causal lists: row i of a sequence sees positions 0 .. ctx - qlen + i. */
void full_lists(const Batch& b, int sel_max, std::vector<int>& sel, std::vector<int>& cnt) {
    sel.assign((size_t)b.rows * sel_max, -1);
    cnt.assign(b.rows, 0);
    for (int sq = 0; sq < b.seqs(); ++sq)
        for (int i = 0; i < b.qlen[sq]; ++i) {
            const int r = b.cu[sq] + i, n = b.ctx[sq] - b.qlen[sq] + i + 1;
            cnt[r] = n;
            for (int j = 0; j < n; ++j) sel[(size_t)r * sel_max + j] = j;
        }
}

void attach_lists(DevBatch& d, const std::vector<int>& sel, const std::vector<int>& cnt) {
    d.sel = Dev(sel.size() * 4); d.sel.put(sel);
    d.cnt = Dev(cnt.size() * 4); d.cnt.put(cnt);
}

/* `ulps` 0: bit-exact (same split count); else within that many bf16 steps of attn_paged. */
void test_full(const Lib& L, const char* what, const std::vector<int>& ctx,
               const std::vector<int>& qlen, bool ragged, double ulps) {
    const Batch b = make_batch(ctx, qlen, 0x5eed + ctx[0]);
    int mc = 0;
    for (int c : ctx) mc = std::max(mc, c);
    const int max_ctx = b.width * BS;            /* dense default; the list width matches it */
    std::vector<int> sel, cnt;
    full_lists(b, max_ctx, sel, cnt);
    for (int kind = 0; kind < 4; ++kind) {
        Dev kv(cache_bytes(kind, b.pages));
        fill_cache(kv, kind, b.pages, 0xC0FFEE + kind);
        DevBatch d;
        upload(d, b);
        attach_lists(d, sel, cnt);
        const bool desc = kind == 1;
        const auto dense = run(L, b, d, kv, kind, ragged, desc, max_ctx, false, 0);
        const auto list  = run(L, b, d, kv, kind, ragged, desc, max_ctx, true, max_ctx);
        char name[160];
        std::snprintf(name, sizeof name, "full %s %s", kKindName[kind], what);
        report(name, diff_dev(list, dense), 0.0, ulps);
        if (ulps > 0 && kind < 2) {      /* both against the host f32 attention */
            const auto ref = reference(b, kind, 0xC0FFEE + kind, desc, sel, max_ctx, cnt);
            std::snprintf(name, sizeof name, "  list vs host f32 (%s)", kKindName[kind]);
            report(name, diff_ref(list, ref), 1e-2);
            std::snprintf(name, sizeof name, "  attn_paged vs host f32 (%s)", kKindName[kind]);
            report(name, diff_ref(dense, ref), 1e-2);
        }
    }
}

/* sink + random + window lists, ascending; count = sel_max - drop, padded with -1. */
void lsa_lists(const Batch& b, int sel_max, int topk, uint64_t seed, std::vector<int>& sel,
               std::vector<int>& cnt, const std::vector<int>& drop) {
    std::mt19937_64 rng(seed);
    sel.assign((size_t)b.rows * sel_max, -1);
    cnt.assign(b.rows, 0);
    for (int sq = 0; sq < b.seqs(); ++sq)
        for (int i = 0; i < b.qlen[sq]; ++i) {
            const int r = b.cu[sq] + i, pos = b.ctx[sq] - b.qlen[sq] + i;
            std::vector<int> v;
            for (int j = 0; j < 4; ++j) v.push_back(j);
            const int wlo = std::max(4, pos + 1 - 512);
            for (int j = wlo; j <= pos; ++j) v.push_back(j);
            std::vector<char> taken(pos + 1, 0);
            for (int j : v) taken[j] = 1;
            std::uniform_int_distribution<int> u(4, std::max(4, wlo - 1));
            for (int got = 0; got < topk && wlo > 4 + topk;) {
                const int p = u(rng);
                if (!taken[p]) { taken[p] = 1; v.push_back(p); ++got; }
            }
            std::sort(v.begin(), v.end());
            const int n = std::max(0, std::min((int)v.size(), sel_max) - drop[r]);
            cnt[r] = n;
            for (int j = 0; j < n; ++j) sel[(size_t)r * sel_max + j] = v[j];
        }
}

void test_random(const Lib& L, int ctx_len) {
    const int sel_max = 4612;
    /* two sequences, two rows each (a decode row and a verify row), ragged */
    const Batch b = make_batch({ctx_len, ctx_len - 1000}, {2, 2}, 0xABC + ctx_len);
    std::vector<int> sel, cnt;
    lsa_lists(b, sel_max, 4096, 7 + ctx_len, sel, cnt, {0, 1, 237, sel_max});  /* last row: count 0 */
    for (int kind = 0; kind < 2; ++kind) {
        Dev kv(cache_bytes(kind, b.pages));
        const uint64_t seed = 0xFEED + kind;
        fill_cache(kv, kind, b.pages, seed);
        DevBatch d;
        upload(d, b);
        attach_lists(d, sel, cnt);
        const bool desc = kind == 1;
        const auto list = run(L, b, d, kv, kind, true, desc, b.width * BS, true, sel_max);
        const auto ref  = reference(b, kind, seed, desc, sel, sel_max, cnt);
        char name[160];
        std::snprintf(name, sizeof name, "random %s ctx %d, 4612-key lists, counts 4612/4611/4375/0",
                      kKindName[kind], ctx_len);
        report(name, diff_ref(list, ref), 1e-2);
        /* the zero-count row is zeros */
        bool zero = true;
        for (int i = 0; i < QH * HD; ++i) zero = zero && list[(size_t)3 * QH * HD + i] == 0;
        std::printf("  %-4s %s count-0 row is zeros\n", zero ? "ok" : "FAIL", kKindName[kind]);
        if (!zero) ++g_fail;
        /* the dense kernel's own error against the same reference, on full causal lists */
        std::vector<int> fsel, fcnt;
        full_lists(b, b.width * BS, fsel, fcnt);
        const auto dense = run(L, b, d, kv, kind, true, desc, b.width * BS, false, 0);
        const auto fref  = reference(b, kind, seed, desc, fsel, b.width * BS, fcnt);
        std::snprintf(name, sizeof name, "(baseline) dense attn_paged %s ctx %d vs host",
                      kKindName[kind], ctx_len);
        report(name, diff_ref(dense, fref), 1e-2);
    }
}

/* ---- microbenchmark ---------------------------------------------------------------------------- */
void bench(const Lib& L) {
    std::printf("\nbench: us a call, one decode row (24 q heads over 4 kv heads), mean over the "
                "rotation\n");
    std::printf("  %-6s %-8s %10s %10s %8s %7s\n", "cache", "context", "dense", "list4612", "ratio",
                "layers");
    const int sel_max = 4612;
    for (int kind = 0; kind < 2; ++kind)
        for (int ctx_len : {32768, 131072, 524288}) {
            const Batch b = make_batch({ctx_len}, {1}, 99);
            const size_t lb = cache_bytes(kind, b.pages);
            const int layers = (int)std::max<size_t>(1, std::min<size_t>(16, (4ull << 30) / lb));
            std::vector<Dev> kv;
            for (int l = 0; l < layers; ++l) {
                kv.emplace_back(lb);
                HIPCK(hipMemset(kv.back().p, 0x38, lb));        /* 1.0 in e4m3; small in bf16 */
            }
            DevBatch d;
            upload(d, b);
            /* 16 different lists, rotated with the layers */
            const int nl = 16;
            std::vector<Dev> sels, cnts;
            for (int i = 0; i < nl; ++i) {
                std::vector<int> sel, cnt;
                lsa_lists(b, sel_max, 4096, 1000 + i, sel, cnt, {0});
                sels.emplace_back(sel.size() * 4); sels.back().put(sel);
                cnts.emplace_back(cnt.size() * 4); cnts.back().put(cnt);
            }
            d.sel = Dev(4); d.cnt = Dev(4);
            /* scratch for both forms */
            std::vector<Call> dc(layers), lc(nl);
            int64_t need = 0;
            for (int l = 0; l < layers; ++l) {
                dc[l] = make_call(b, d, kv[l], kind, false, kind == 1, 262144 * 4, false, 0);
                dc[l].seal(nullptr, 0);
                need = std::max(need, L.dense_scr[kind](&dc[l].a));
            }
            for (int i = 0; i < nl; ++i) {
                lc[i] = make_call(b, d, kv[i % layers], kind, false, kind == 1, 262144 * 4, true, sel_max);
                lc[i].t[8].data = sels[i].p;
                lc[i].t[9].data = cnts[i].p;
                lc[i].seal(nullptr, 0);
                need = std::max(need, L.list_scr(&lc[i].a));
            }
            {   /* room for the forced split counts below */
                Call c = lc[0];
                c.p.push_back(pint("splits", 256));
                c.seal(nullptr, 0);
                need = std::max(need, L.list_scr(&c.a));
            }
            Dev scr((size_t)need);
            for (auto& c : dc) c.seal(scr.p, need);
            for (auto& c : lc) c.seal(scr.p, need);
            hipEvent_t e0, e1;
            HIPCK(hipEventCreate(&e0)); HIPCK(hipEventCreate(&e1));
            auto time = [&](std::vector<Call>& cs, bool list, int iters) {
                for (int w = 0; w < 3; ++w)
                    for (auto& c : cs) (list ? L.list[kind] : L.dense[kind])(&c.a, nullptr);
                HIPCK(hipDeviceSynchronize());
                HIPCK(hipEventRecord(e0, nullptr));
                for (int it = 0; it < iters; ++it)
                    (list ? L.list[kind] : L.dense[kind])(&cs[it % cs.size()].a, nullptr);
                HIPCK(hipEventRecord(e1, nullptr));
                HIPCK(hipEventSynchronize(e1));
                float ms = 0;
                HIPCK(hipEventElapsedTime(&ms, e0, e1));
                return 1000.0 * ms / iters;
            };
            const int it_d = ctx_len >= 524288 ? 64 : 256;
            const double td = time(dc, false, it_d);
            const double tl = time(lc, true, 512);
            std::printf("  %-6s %-8d %10.1f %10.1f %7.1fx %7d", kKindName[kind], ctx_len, td, tl,
                        td / tl, layers);
            /* the list form at forced split counts (the law gives 64 at one row) */
            for (int sp : {16, 32, 128, 256}) {
                for (auto& c : lc) { c.p.push_back(pint("splits", sp)); c.seal(scr.p, need); }
                const int64_t n2 = L.list_scr(&lc[0].a);
                if (n2 <= need) std::printf("  s%d %.1f", sp, time(lc, true, 512));
                for (auto& c : lc) { c.p.pop_back(); c.seal(scr.p, need); }
            }
            std::printf("\n");
            HIPCK(hipEventDestroy(e0)); HIPCK(hipEventDestroy(e1));
        }
}

/* --sizes: the list form's time against its length, one decode row at 128k (the fixed cost of
 * the two launches and the per-tile latency show at the short end). */
void bench_sizes(const Lib& L) {
    std::printf("\nbench: us a call against the list length, one decode row, ctx 131072\n");
    const int ctx_len = 131072;
    for (int kind = 0; kind < 2; ++kind) {
        const Batch b = make_batch({ctx_len}, {1}, 99);
        const size_t lb = cache_bytes(kind, b.pages);
        Dev kv(lb);
        HIPCK(hipMemset(kv.p, 0x38, lb));
        DevBatch d;
        upload(d, b);
        std::printf("  %-6s", kKindName[kind]);
        for (int n : {16, 256, 1024, 4612, 16384}) {
            std::mt19937_64 rng(n);
            std::vector<int> pos(ctx_len);
            for (int i = 0; i < ctx_len; ++i) pos[i] = i;
            std::vector<Dev> sels, cnts;
            std::vector<Call> lc(16);
            for (int i = 0; i < 16; ++i) {
                std::shuffle(pos.begin(), pos.end(), rng);
                std::vector<int> sel(pos.begin(), pos.begin() + n), cnt{n};
                std::sort(sel.begin(), sel.end());
                sels.emplace_back(sel.size() * 4); sels.back().put(sel);
                cnts.emplace_back(4); cnts.back().put(cnt);
            }
            d.sel = Dev(4); d.cnt = Dev(4);
            int64_t need = 0;
            for (int i = 0; i < 16; ++i) {
                lc[i] = make_call(b, d, kv, kind, false, kind == 1, 262144 * 4, true, n);
                lc[i].t[8].data = sels[i].p;
                lc[i].t[9].data = cnts[i].p;
                lc[i].seal(nullptr, 0);
                need = std::max(need, L.list_scr(&lc[i].a));
            }
            Dev scr((size_t)need);
            for (auto& c : lc) c.seal(scr.p, need);
            hipEvent_t e0, e1;
            HIPCK(hipEventCreate(&e0)); HIPCK(hipEventCreate(&e1));
            for (int w = 0; w < 3; ++w) for (auto& c : lc) L.list[kind](&c.a, nullptr);
            HIPCK(hipDeviceSynchronize());
            const int iters = 512;
            HIPCK(hipEventRecord(e0, nullptr));
            for (int it = 0; it < iters; ++it) L.list[kind](&lc[it % 16].a, nullptr);
            HIPCK(hipEventRecord(e1, nullptr));
            HIPCK(hipEventSynchronize(e1));
            float ms = 0;
            HIPCK(hipEventElapsedTime(&ms, e0, e1));
            std::printf("  n%d %.1f", n, 1000.0 * ms / iters);
            HIPCK(hipEventDestroy(e0)); HIPCK(hipEventDestroy(e1));
        }
        std::printf("\n");
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: %s <libr4d.so> [--bench] [--bench-only] [--sizes]\n", argv[0]); return 2; }
    bool do_bench = false, only = false, sizes = false;
    for (int i = 2; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--bench")) do_bench = true;
        if (!std::strcmp(argv[i], "--bench-only")) do_bench = only = true;
        if (!std::strcmp(argv[i], "--sizes")) sizes = only = true;
    }
    Lib L(argv[1]);
    HIPCK(hipSetDevice(0));
    if (!only) {
        std::printf("attn_paged_list against attn_paged (full lists)\n");
        test_full(L, "one row, ctx 1000", {1000}, {1}, false, 0.0);
        test_full(L, "one row, single page (ctx 10)", {10}, {1}, false, 0.0);
        test_full(L, "one row, single key (ctx 1)", {1}, {1}, false, 0.0);
        test_full(L, "one row, ctx 32768", {32768}, {1}, false, 0.0);
        test_full(L, "ragged batch: 3 seqs (5000, 37, 20000), cu_seqlens", {5000, 37, 20000},
                  {1, 1, 1}, true, 0.0);
        /* several rows a sequence: attn_paged runs them in one workgroup with its own segments, so
         * the merge rounds differently: within 1e-3 + one bf16 step, and as close to a host f32
         * attention as attn_paged is. */
        test_full(L, "verify rows: (3000 x3, 700 x2), cu_seqlens", {3000, 700}, {3, 2}, true, 1.0);
        test_full(L, "verify rows, uniform q_len 4 (2 seqs)", {4000, 2500}, {4, 4}, false, 1.0);
        std::printf("attn_paged_list against a host f32 reference (random lists)\n");
        test_random(L, 32768);
        test_random(L, 131072);
    }
    if (do_bench) bench(L);
    if (sizes) bench_sizes(L);
    std::printf("%s (%d failure%s)\n", g_fail ? "FAILED" : "PASSED", g_fail, g_fail == 1 ? "" : "s");
    return g_fail ? 1 : 0;
}
