// test_a4.hip -- the A4 path's device test (exl3i_a4.h, A4.md): the rows through the plugin ABI (layout / relayout
// hooks, scratch hook, launch), the planes they leave in the op's scratch read back and compared with the C reference
// (tests/exl3i_a4_ref.c) byte for byte, then the outputs against the device arithmetic's emulation (byte for byte) and
// against references. Usage:
//   test_a4 EXL3I.so [--quick]
// Sections (each prints its line; the last line is PASS or FAIL with the count, FAIL also when nothing was checked):
//   A  A4 planes, rates m = 2..128 (mul1i4, [256, 512], M 512, g64 and g128): the int4 weight plane (wdec4), the int4
//      activations, their f32 scales and the rows' half-step term (actq4) byte for byte; y byte for byte against the
//      device arithmetic's emulation (exl3i_ref_a4_gemm_dev at the plugin's bias flush), against the quantised
//      operands' exact GEMM (rel rms) and x . W^T (an int4 activation's error, loose)
//   B  mul1i4 on the other rows: T2's f16 plane (the fp16 closed form) and nt_pass against x . W^T; A8 on mul1i4 (its
//      int8 plane 2q + 1 byte for byte, y byte for byte against the A8 emulation at ST4 / 2)
//   C  the selftest matrix (design v3.md §1c.4) on the A4 row: real rows 1 / 15 / 511 / 512 / 513 / 952 / 2048 in a
//      band declared at 2048, y bf16 / f16 / f32, a f16 / bf16 with a padded pitch, the GDN ssm_out input [T, 48, 128],
//      the stacked seam, a4g128, K1..K3 and fractional / sub-1 rates, several chunks (EXL3I_A8_CHUNK_MB), two scratch
//      sizes byte-identical, a replay byte-identical, finite outputs; below 512 rows the A4 row's output byte-identical
//      to the f16 row's; the threshold knob
//   D  refusals through the ABI: A4 on mul1i8, K % 256, rows past the scratch, act spellings
//   R  real weights (EXL3I_REAL=FILE[:FILE...], the importer's planes of real i4 tensors, e.g. w53's i4smoke .exi):
//      section A's checks (a4g64, a4g128 where the rate allows) and section B's on each, cropped to 512 rows a part
// The plugin's build id is printed first: a result belongs to that build.
#include <hip/hip_runtime.h>
#include "exl3i.h"
#include "exl3i_a8.h"
#include "exl3i_a4.h"
#include "exl3i_decode.h"
#include "exl3_decode.h"
#include "exl3i_twopass_ref.h"
#include "exl3i_a4_ref.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <string>
#include <vector>

#define HIPCHECK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { std::fprintf(stderr, "%s: %s\n", #x, hipGetErrorString(e_)); std::exit(2); } } while (0)

static int FAILS = 0, CHECKED = 0;
static bool QUICK = false;
static void fail(const std::string& what) { ++FAILS; std::fprintf(stderr, "FAIL: %s\n", what.c_str()); }
static bool expect(bool ok, const std::string& what) { ++CHECKED; if (!ok) fail(what); return ok; }

static uint64_t RNG = 0x2545F4914F6CDD1Dull;
static uint32_t rnd() { RNG ^= RNG << 13; RNG ^= RNG >> 7; RNG ^= RNG << 17; return (uint32_t)(RNG >> 16); }
static float rndn() { float s = 0; for (int i = 0; i < 4; ++i) s += (rnd() & 0xFFFF) / 65536.0f; return (s - 2.0f) * 1.7320508f; }
static uint16_t f2h(float f) { return exl3_half_from_double((double)f); }
static float h2f(uint16_t u) { return exl3_half_to_float(u); }
static uint16_t f2bf(float f) { uint32_t u; std::memcpy(&u, &f, 4); u += 0x7FFF + ((u >> 16) & 1); return (uint16_t)(u >> 16); }
static float bf2f(uint16_t b) { uint32_t u = (uint32_t)b << 16; float f; std::memcpy(&f, &u, 4); return f; }
static void dfree(void* p) { if (p) (void)hipFree(p); }
static void* upload(const void* h, size_t n) { void* d; HIPCHECK(hipMalloc(&d, n ? n : 256)); if (n) HIPCHECK(hipMemcpy(d, h, n, hipMemcpyHostToDevice)); return d; }
static std::string rate_s(int m) { char b[16]; return exl3i_rate_str(m, b); }
static const char* dtn(uint32_t dt) { return dt == RAD_F32 ? "f32" : dt == RAD_F16 ? "f16" : dt == RAD_BF16 ? "bf16" : "?"; }

// ============================================================================= the plugin
static void* PH = nullptr;
static const RadKernelInfo *RF = nullptr, *RA = nullptr, *R4 = nullptr;   // exl3i_gemm_nt, _a8, _a4
static int RBF = 0;   // the plugin's A4 bias flush (exl3i_a4_rbf)
static const RadPluginInfo* INFO = nullptr;

static void open_plugin(const char* path) {
    PH = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!PH) { std::fprintf(stderr, "dlopen %s: %s\n", path, dlerror()); std::exit(2); }
    auto ver = (uint32_t (*)())dlsym(PH, "rad_plugin_abi_version");
    auto inf = (const RadPluginInfo* (*)())dlsym(PH, "rad_plugin_info");
    auto cnt = (int (*)())dlsym(PH, "rad_kernel_count");
    auto at = (const RadKernelInfo* (*)(int))dlsym(PH, "rad_kernel_at");
    if (!ver || !inf || !cnt || !at || ver() != RAD_ABI_VERSION) { std::fprintf(stderr, "%s: not an ABI %d plugin\n", path, RAD_ABI_VERSION); std::exit(2); }
    INFO = inf();
    for (int i = 0; i < cnt(); ++i) {
        if (!std::strcmp(at(i)->name, "exl3i_gemm_nt")) RF = at(i);
        if (!std::strcmp(at(i)->name, "exl3i_gemm_nt_a8")) RA = at(i);
        if (!std::strcmp(at(i)->name, "exl3i_gemm_nt_a4")) R4 = at(i);
    }
    auto rbf = (int (*)())dlsym(PH, "exl3i_a4_rbf");
    if (!RF || !RA || !R4 || !rbf) { std::fprintf(stderr, "%s: rows exl3i_gemm_nt, _a8, _a4 and exl3i_a4_rbf wanted\n", path); std::exit(2); }
    RBF = rbf();
}

// ============================================================================= a weight, stored through the hooks
struct Weight {
    int m, cb, N, K;
    bool stacked;
    std::vector<uint32_t> rec;
    std::vector<uint16_t> suh, suh1, svh;
    std::vector<float> W;   // the oracle's decode [N][K] (made on demand)
    Exl3iView view() const {
        Exl3iView v{};
        v.rows = N; v.cols = K; v.m = m; v.cb = cb; v.record = rec.data(); v.suh = suh.data();
        v.suh1 = stacked ? suh1.data() : nullptr; v.svh = svh.data();
        return v;
    }
    const std::vector<float>& decoded() {
        if (W.empty()) {
            W.resize((size_t)N * K);
            Exl3iView v = view();
            if (exl3i_decode_rows(&v, 0, N, W.data()) != 0) { std::fprintf(stderr, "oracle decode failed\n"); std::exit(2); }
        }
        return W;
    }
};

static Weight make_weight(int m, int cb, int N, int K, bool stacked) {
    Weight w{m, cb, N, K, stacked, {}, {}, {}, {}, {}};
    w.rec.resize((size_t)(N / 16) * exl3i_row_words(K, m));
    for (auto& x : w.rec) x = rnd() ^ (rnd() << 16);
    auto scales = [](std::vector<uint16_t>& v, int n) {
        v.resize(n);
        for (auto& x : v) x = f2h((rnd() & 1 ? -1.f : 1.f) * (0.5f + (rnd() & 1023) / 1024.f));
    };
    scales(w.suh, K); scales(w.svh, N); scales(w.suh1, K);
    return w;
}

struct Params {
    char rate[16], codebook[16], act[16];
    std::vector<RadParam> p;
    Params(int64_t M, int N, int K, const char* rt, const char* cb, const char* ac) {
        std::snprintf(rate, sizeof rate, "%s", rt); std::snprintf(codebook, sizeof codebook, "%s", cb);
        std::snprintf(act, sizeof act, "%s", ac);
        p = { RAD_INT("M", M), RAD_INT("N", N), RAD_INT("K", K), RAD_STR("rate", rate), RAD_STR("codebook", codebook),
              RAD_STR("act", act) };
    }
};

static RadTensor tensor(void* d, uint32_t dt, int64_t r0, int64_t r1, int64_t pitch = -1) {
    RadTensor t{};
    t.data = d; t.dtype = dt; t.rank = 2; t.shape[0] = r0; t.shape[1] = r1; t.stride[0] = pitch < 0 ? r1 : pitch; t.stride[1] = 1;
    return t;
}

struct Dev {
    void *rec = nullptr, *suh = nullptr, *suh1 = nullptr, *svh = nullptr;
    ~Dev() { dfree(rec); dfree(suh); dfree(suh1); dfree(svh); }
};

static int store_weight(const RadKernelInfo* row, const Weight& w, const Params& pa, Dev* d) {
    RadEncoding e;
    if (exl3i_encoding_make(w.m, w.cb, w.stacked, w.N, w.K, &e) != RAD_OK) return RAD_E_INVAL;
    struct { int opd, plane; const void* data; uint32_t dt; int64_t r, c; void** out; } ops[4] = {
        { EXL3I_OPD_RECORD, EXL3I_PLANE_RECORD, w.rec.data(), RAD_U32, w.N / 16, exl3i_row_words(w.K, w.m), &d->rec },
        { EXL3I_OPD_SUH, EXL3I_PLANE_SUH, w.suh.data(), RAD_F16, 1, w.K, &d->suh },
        { EXL3I_OPD_SVH, EXL3I_PLANE_SVH, w.svh.data(), RAD_F16, w.N, 1, &d->svh },
        { EXL3I_OPD_SUH1, EXL3I_PLANE_SUH1, w.suh1.data(), RAD_F16, 1, w.K, &d->suh1 },
    };
    for (int i = 0; i < (w.stacked ? 4 : 3); ++i) {
        RadTensor pl = tensor((void*)ops[i].data, ops[i].dt, ops[i].r, ops[i].c);
        RadLayout L;
        int sel = ops[i].plane;
        int rc = row->layout(pa.p.data(), (int)pa.p.size(), ops[i].opd, &e, &sel, &pl, 1, &L);
        if (rc != RAD_OK) return rc;
        std::vector<char> buf((size_t)L.bytes);
        rc = row->relayout(pa.p.data(), (int)pa.p.size(), ops[i].opd, &e, &sel, &pl, 1, buf.data(), L.bytes);
        if (rc != RAD_OK) return rc;
        *ops[i].out = upload(buf.data(), buf.size());
    }
    return RAD_OK;
}

// ============================================================================= x, a launch, its scratch
struct Run {
    int M; uint32_t xdt, ydt; int xpad; bool x3d;
};

struct Xin {
    std::vector<uint16_t> raw;   // [M][pitch] as the device reads it
    std::vector<float> f;        // [M][K] the values
    int64_t pitch;
    void* dev = nullptr;
    ~Xin() { dfree(dev); }
};

static void make_x(const Run& r, int K, Xin* x) {
    x->pitch = K + r.xpad;
    x->raw.assign((size_t)r.M * x->pitch, 0);
    x->f.resize((size_t)r.M * K);
    for (int i = 0; i < r.M; ++i) {
        const float rowscale = 0.25f + (float)(rnd() % 16) / 4.0f;   // rows of different size (per-token scales differ)
        for (int k = 0; k < K; ++k) {
            const float v = rndn() * rowscale * ((k % 97 == 3) ? 6.0f : 1.0f);   // a few larger channels
            const uint16_t u = r.xdt == RAD_F16 ? f2h(v) : f2bf(v);
            x->raw[(size_t)i * x->pitch + k] = u;
            x->f[(size_t)i * K + k] = r.xdt == RAD_F16 ? h2f(u) : bf2f(u);
        }
    }
    x->dev = upload(x->raw.data(), x->raw.size() * 2);
}

struct Out {
    int rc = 0;
    std::vector<char> y;
    std::vector<char> scratch;   // the op's scratch after the launch (when asked)
    int64_t scratch_bytes = 0;
};

// One launch through `row`, the band declared at Md rows. extra: bytes past the hook's answer.
static Out launch(const RadKernelInfo* row, const Params& pa, const Weight& w, const Dev& d, const Run& r, const Xin& x,
                  bool keep_scratch, int64_t extra = 0, int repeat = 1) {
    Out o;
    RadTensor t[6]{};
    t[0] = tensor(x.dev, r.xdt, r.M, w.K, x.pitch);
    if (r.x3d) { t[0].rank = 3; t[0].shape[1] = w.K / 128; t[0].shape[2] = 128; t[0].stride[0] = x.pitch; t[0].stride[1] = 128; t[0].stride[2] = 1; }
    t[1] = tensor(d.rec, EXL3I_DT_TILES, w.N / 16, exl3i_row_words(w.K, w.m));
    t[2] = tensor(d.suh, RAD_F16, 1, w.K);
    t[3] = tensor(d.svh, RAD_F16, w.N, 1);
    t[4] = tensor(w.stacked ? d.suh1 : nullptr, RAD_F16, 1, w.K);
    const size_t yb = (size_t)r.M * w.N * rad_dtype_bytes(r.ydt, 1);
    void* dy; HIPCHECK(hipMalloc(&dy, yb)); HIPCHECK(hipMemset(dy, 0xCD, yb));
    t[5] = tensor(dy, r.ydt, r.M, w.N);
    RadArgs a{};
    a.t = t; a.n_t = 6; a.p = pa.p.data(); a.n_p = (int)pa.p.size(); a.world_size = 1;
    const int64_t sb = row->scratch ? row->scratch(&a) : 0;
    if (sb < 0) { o.rc = (int)sb; dfree(dy); return o; }
    o.scratch_bytes = sb + extra;
    void* sc = nullptr;
    if (o.scratch_bytes > 0) { HIPCHECK(hipMalloc(&sc, (size_t)o.scratch_bytes)); HIPCHECK(hipMemset(sc, 0x5A, (size_t)o.scratch_bytes)); }
    a.scratch = sc; a.scratch_bytes = o.scratch_bytes;
    for (int i = 0; i < repeat; ++i) o.rc = row->launch(&a, nullptr);
    HIPCHECK(hipDeviceSynchronize());
    o.y.resize(yb);
    HIPCHECK(hipMemcpy(o.y.data(), dy, yb, hipMemcpyDeviceToHost));
    if (keep_scratch && o.scratch_bytes > 0) {
        o.scratch.resize((size_t)o.scratch_bytes);
        HIPCHECK(hipMemcpy(o.scratch.data(), sc, (size_t)o.scratch_bytes, hipMemcpyDeviceToHost));
    }
    dfree(dy); dfree(sc);
    return o;
}

static float out_val(const std::vector<char>& y, uint32_t dt, size_t i) {
    if (dt == RAD_F32) { float f; std::memcpy(&f, y.data() + 4 * i, 4); return f; }
    uint16_t u; std::memcpy(&u, y.data() + 2 * i, 2);
    return dt == RAD_F16 ? h2f(u) : bf2f(u);
}
static double ulp_of(uint32_t dt, double v) {
    v = std::fabs(v);
    if (dt == RAD_F32) return 0.0;
    const int e = v > 0 ? (int)std::floor(std::log2(v)) : -14;
    return std::ldexp(1.0, (e < -14 ? -14 : e) - (dt == RAD_F16 ? 10 : 7));
}

// y against a reference: rel rms err, worst element over (ulp(y) + tol_abs x rms), finiteness
struct Cmp { double rel = 0, worst = 0; bool finite = true; };
static Cmp compare(const std::vector<char>& y, uint32_t dt, const std::vector<double>& ref, double tol_abs) {
    Cmp c;
    double sr = 0, se = 0;
    for (double v : ref) sr += v * v;
    const double rms = std::sqrt(sr / ref.size());
    for (size_t i = 0; i < ref.size(); ++i) {
        const double v = out_val(y, dt, i), d = v - ref[i];
        if (!std::isfinite(v)) c.finite = false;
        se += d * d;
        const double q = std::fabs(d) / (ulp_of(dt, ref[i]) + tol_abs * rms);
        if (q > c.worst) c.worst = q;
    }
    c.rel = std::sqrt(se / ref.size()) / rms;
    return c;
}

static std::vector<double> exact_ref(Weight& w, const Xin& x, int M) {
    const std::vector<float>& W = w.decoded();
    std::vector<double> ref((size_t)M * w.N);
    for (int i = 0; i < M; ++i)
        for (int n = 0; n < w.N; ++n) {
            double s = 0;
            const float* xr = &x.f[(size_t)i * w.K];
            const float* wr = &W[(size_t)n * w.K];
            for (int k = 0; k < w.K; ++k) s += (double)xr[k] * wr[k];
            ref[(size_t)i * w.N + n] = s;
        }
    return ref;
}

// The A4 / A8 arenas at real rows T as nt.c lays them out (the knobs as nt.c reads them).
static int64_t min_rows() { const char* mr = std::getenv("EXL3I_A8_MIN_ROWS"); return mr ? std::atoll(mr) : EXL3I_A8_MIN_ROWS; }
static int64_t chunk_bytes() { const char* cm = std::getenv("EXL3I_A8_CHUNK_MB"); return cm ? std::atoll(cm) << 20 : EXL3I_A8_CHUNK_BYTES; }
static Exl3iA4Plan a4_plan(int64_t T, const Weight& w, int64_t group) {
    Exl3iA4Plan p{};
    exl3i_a4_plan(T, w.N, w.K, w.stacked, group, chunk_bytes(), min_rows(), &p);
    return p;
}
static Exl3iA8Plan a8_plan(int64_t T, const Weight& w, int64_t group) {
    Exl3iA8Plan p{};
    exl3i_a8_plan(T, w.N, w.K, w.stacked, group, chunk_bytes(), min_rows(), &p);
    return p;
}

// x rows as one [M][K] 16-bit block (the reference's input; the padded pitch dropped)
static std::vector<uint16_t> x_rows(const Xin& x, int M, int K) {
    std::vector<uint16_t> r((size_t)M * K);
    for (int i = 0; i < M; ++i) std::memcpy(&r[(size_t)i * K], &x.raw[(size_t)i * x.pitch], (size_t)K * 2);
    return r;
}

// ============================================================================= an A4 case end to end
struct A4Case {
    int m = 32, N = 256, K = 512, Md = 2048;
    bool stacked = false;
    const char* act = "a4g64";
    int64_t group = 64;
    Run r{512, RAD_F16, RAD_F16, 0, false};
    bool planes = false;        // compare the scratch's planes byte for byte
    bool exact = true;          // also against x . W^T
    int64_t extra = 0;
    const Weight* given = nullptr;   // a weight to use (section R) instead of a random one at m, N, K
};

struct A4Res { bool ok = false; std::vector<char> y; double rel_q = 0, rel_x = 0; };

static A4Res a4_case(const A4Case& c, const std::string& tag) {
    A4Res res;
    Weight w = c.given ? *c.given : make_weight(c.m, EXL3I_CB_MUL1I4, c.N, c.K, c.stacked);
    Params pa(c.Md, c.N, c.K, rate_s(c.m).c_str(), "mul1i4", c.act);
    Dev d;
    if (!expect(store_weight(R4, w, pa, &d) == RAD_OK, tag + ": the layout hooks refused")) return res;
    Xin x;
    make_x(c.r, c.K, &x);
    Out o = launch(R4, pa, w, d, c.r, x, c.planes, c.extra);
    if (!expect(o.rc == RAD_OK, tag + ": launch returned " + std::to_string(o.rc))) return res;
    res.y = o.y;
    const int M = c.r.M;
    const Exl3iA4Plan p = a4_plan(M, w, c.group);
    const bool a4 = M >= min_rows();
    bool ok = true;
    if (a4) {
        const int mats = c.stacked ? 2 : 1;
        std::vector<uint16_t> xr = x_rows(x, M, c.K);
        std::vector<uint8_t> aq((size_t)mats * M * c.K / 2);
        std::vector<float> sa((size_t)mats * M * (c.K / c.group)), ra((size_t)mats * M);
        exl3i_ref_actq4(xr.data(), c.K, c.r.xdt == RAD_BF16, w.suh.data(), w.suh1.data(), mats, M, c.K, c.group, aq.data(),
                        sa.data(), ra.data());
        std::vector<uint8_t> w4((size_t)c.N * c.K / 2);
        Exl3iView v = w.view();
        exl3i_ref_i4plane(&v, 0, c.N, w4.data());
        if (c.planes) {
            const char* s = o.scratch.data();
            ok &= expect(!std::memcmp(s + p.aq_off, aq.data(), aq.size()), tag + ": int4 activations differ from the reference");
            ok &= expect(!std::memcmp(s + p.sa_off, sa.data(), sa.size() * 4), tag + ": activation scales differ from the reference");
            ok &= expect(!std::memcmp(s + p.ra_off, ra.data(), ra.size() * 4), tag + ": the rows' half-step terms differ from the reference");
            if (p.chunk >= c.N)
                ok &= expect(!std::memcmp(s + p.w_off, w4.data(), w4.size()), tag + ": the int4 weight plane differs from the reference");
            else {
                const int64_t c0 = (c.N - 1) / p.chunk * p.chunk, nc = c.N - c0;
                std::vector<uint8_t> last((size_t)(nc * c.K / 2));
                exl3i_ref_i4plane(&v, c0, nc, last.data());
                ok &= expect(!std::memcmp(s + p.w_off, last.data(), last.size()), tag + ": the last chunk's int4 plane differs");
            }
        }
        {   // y byte for byte against the device's arithmetic emulated
            const int ydc = c.r.ydt == RAD_F32 ? 1 : c.r.ydt == RAD_F16 ? 2 : 0;
            const size_t eb = rad_dtype_bytes(c.r.ydt, 1);
            std::vector<char> yd(o.y.size());
            exl3i_ref_a4_gemm_dev(aq.data(), sa.data(), ra.data(), w4.data(), w.svh.data(), mats, M, c.N, c.K, c.group, RBF, ydc,
                                  yd.data(), c.N);
            size_t nd = 0;
            for (size_t i = 0; i < yd.size() / eb; ++i) nd += std::memcmp(&yd[i * eb], &o.y[i * eb], eb) != 0;
            ok &= expect(nd == 0, tag + ": y differs from the device arithmetic's emulation in " + std::to_string(nd) + " of " +
                                      std::to_string(yd.size() / eb) + " values");
        }
        std::vector<double> ref((size_t)M * c.N);
        exl3i_ref_a4_gemm(aq.data(), sa.data(), w4.data(), w.svh.data(), mats, M, c.N, c.K, c.group, ref.data());
        const Cmp q = compare(o.y, c.r.ydt, ref, 6e-3);
        const double lim = RBF == 1 ? 1e-2 : 4e-2;   // the fold's rounding (A4.md) and the store's
        res.rel_q = q.rel;
        char s[200];
        std::snprintf(s, sizeof s, "%s: vs the quantised operands rel rms %.3g (limit %.3g)%s", tag.c_str(), q.rel, lim,
                      q.finite ? "" : ", NOT FINITE");
        ok &= expect(q.finite && q.rel < lim, s);
    }
    if (c.exact) {
        const std::vector<double> ref = exact_ref(w, x, M);
        const Cmp e = compare(o.y, c.r.ydt, ref, a4 ? 0.8 : 4e-3);
        const double lim = a4 ? 0.2 : (c.r.ydt == RAD_BF16 ? 4e-3 : 1.5e-3);
        res.rel_x = e.rel;
        char s[200];
        std::snprintf(s, sizeof s, "%s: vs x . W^T rel rms %.3g (limit %.3g), worst %.3g x tolerance%s", tag.c_str(), e.rel, lim,
                      e.worst, e.finite ? "" : ", NOT FINITE");
        ok &= expect(e.finite && e.rel < lim && (a4 || e.worst <= 1.0), s);
    }
    res.ok = ok;
    return res;
}

// ============================================================================= A: the A4 planes at every rate
static void test_a4_planes() {
    int n = 0, bad = 0;
    double wq = 0, wx = 0;
    for (int m = 2; m <= 128; m += QUICK ? 14 : 2) {
        for (int G = 64; G <= 128; G += 64) {
            if (G == 128 && m % 8) continue;
            A4Case c;
            c.m = m; c.group = G; c.act = G == 64 ? "a4g64" : "a4g128";
            c.r = Run{512, (m / 2) % 2 ? RAD_BF16 : RAD_F16, RAD_F16, 0, false}; c.planes = true; c.Md = 512;
            const A4Res r = a4_case(c, "A m " + std::to_string(m) + " (K" + rate_s(m) + ") g" + std::to_string(G));
            ++n; bad += !r.ok;
            wq = std::max(wq, r.rel_q); wx = std::max(wx, r.rel_x);
        }
    }
    std::printf("A A4 planes: %d cases (rates x g64 / g128), [256, 512], M 512, bias flush %d: %d failed (int4 weight plane, "
                "int4 activations, scales, half-step terms byte for byte; y byte for byte; worst rel rms %.3g vs quantised "
                "operands, %.3g vs x . W^T)\n", n, RBF, bad, wq, wx);
}

// ============================================================================= B: mul1i4 on the f16 and A8 rows
// One mul1i4 weight on the f16 row (T2's plane and y, nt_pass) and the A8 row (its plane and y); the counts into n / bad.
static void other_rows(Weight& w, const std::string& tag, int* pn, int* pbad, double* pwt, double* pwn) {
    int& n = *pn; int& bad = *pbad; double& wt = *pwt; double& wn = *pwn;
    const int m = w.m, N = w.N, K = w.K;
    Dev d;
    Params pf(512, N, K, rate_s(m).c_str(), "mul1i4", "f16");
    if (!expect(store_weight(RF, w, pf, &d) == RAD_OK, tag + ": hooks")) return;
    {   // T2 at 512 rows: its f16 plane (fin16) byte for byte, y against x . W^T
        const Run r{512, RAD_BF16, RAD_F32, 0, false};
        Xin x;
        make_x(r, K, &x);
        unsetenv("EXL3I_T2_OFF");
        Out o = launch(RF, pf, w, d, r, x, true);
        bool ok = expect(o.rc == RAD_OK, tag + ": T2 launch");
        if (ok) {
            std::vector<uint16_t> f16((size_t)N * K);
            Exl3iView v = w.view();
            exl3i_ref_f16plane(&v, 0, N, f16.data());
            const int64_t xr_bytes = ((int64_t)512 * 2 * K * 2 + 255) / 256 * 256;
            ok &= expect(!std::memcmp(o.scratch.data() + xr_bytes, f16.data(), f16.size() * 2), tag + ": T2's f16 plane (mul1i4) differs");
            const Cmp e = compare(o.y, RAD_F32, exact_ref(w, x, 512), 1e-3);
            wt = std::max(wt, e.rel);
            ok &= expect(e.finite && e.rel < 1.5e-3, tag + ": T2 y vs x . W^T rel rms " + std::to_string(e.rel));
        }
        ++n; bad += !ok;
    }
    {   // nt_pass at 100 rows
        const Run r{100, RAD_F16, RAD_BF16, 0, false};
        Xin x;
        make_x(r, K, &x);
        Out o = launch(RF, pf, w, d, r, x, false);
        const Cmp e = compare(o.y, RAD_BF16, exact_ref(w, x, 100), 4e-3);
        wn = std::max(wn, e.rel);
        ++n; bad += !expect(o.rc == RAD_OK && e.finite && e.rel < 4e-3 && e.worst <= 1.0, tag + ": nt_pass y vs x . W^T rel rms " + std::to_string(e.rel));
    }
    {   // A8 on mul1i4: the int8 plane (2q + 1) and y byte for byte
        Params pa(512, N, K, rate_s(m).c_str(), "mul1i4", "a8g128");
        Dev da;
        store_weight(RA, w, pa, &da);
        const Run r{512, RAD_F16, RAD_BF16, 0, false};
        Xin x;
        make_x(r, K, &x);
        Out o = launch(RA, pa, w, da, r, x, true);
        bool ok = expect(o.rc == RAD_OK, tag + ": A8 launch");
        if (ok) {
            const int mats = w.stacked ? 2 : 1;
            const Exl3iA8Plan p = a8_plan(512, w, 128);
            std::vector<uint16_t> xr = x_rows(x, 512, K);
            std::vector<int8_t> aq((size_t)mats * 512 * K), w8((size_t)N * K);
            std::vector<float> sa((size_t)mats * 512 * (K / 128));
            exl3i_ref_actq(xr.data(), K, 0, w.suh.data(), w.suh1.data(), mats, 512, K, 128, aq.data(), sa.data());
            Exl3iView v = w.view();
            exl3i_ref_i8plane(&v, 0, N, w8.data());
            ok &= expect(!std::memcmp(o.scratch.data() + p.w_off, w8.data(), w8.size()), tag + ": A8's int8 plane (2q + 1) differs");
            std::vector<char> yd(o.y.size());
            exl3i_ref_a8_gemm_dev_cb(aq.data(), sa.data(), w8.data(), w.svh.data(), mats, 512, N, K, EXL3I_CB_MUL1I4, 0, yd.data(), N);
            ok &= expect(yd == o.y, tag + ": A8 on mul1i4: y differs from the emulation");
            const Cmp e = compare(o.y, RAD_BF16, exact_ref(w, x, 512), 0.12);
            ok &= expect(e.finite && e.rel < 2.5e-2, tag + ": A8 on mul1i4 vs x . W^T rel rms " + std::to_string(e.rel));
        }
        ++n; bad += !ok;
    }
}

static void test_other_rows() {
    int n = 0, bad = 0;
    double wt = 0, wn = 0;
    for (int m : { 2, 8, 16, 24, 32, 40, 48, 64, 128 }) {
        const int N = m % 16 == 8 ? 512 : 256, K = 256;   // stacked: the seam on T2's 256-column block (N/2 % 256)
        Weight w = make_weight(m, EXL3I_CB_MUL1I4, N, K, m % 16 == 8);
        const std::string tag = "B m " + std::to_string(m);
        other_rows(w, tag, &n, &bad, &wt, &wn);
        if (m % 16 == 8) {   // stacked with the seam inside T2's block (N 256): nt_pass at 512 rows, right (the guard)
            Weight ws = make_weight(m, EXL3I_CB_MUL1I4, 256, K, true);
            Params ps(512, 256, K, rate_s(m).c_str(), "mul1i4", "f16");
            Dev dss;
            store_weight(RF, ws, ps, &dss);
            const Run r{512, RAD_BF16, RAD_F32, 0, false};
            Xin x;
            make_x(r, K, &x);
            Out o = launch(RF, ps, ws, dss, r, x, false);
            const Cmp e = compare(o.y, RAD_F32, exact_ref(ws, x, 512), 1e-3);
            ++n; bad += !expect(o.rc == RAD_OK && e.finite && e.rel < 1.5e-3, tag + ": stacked N 256 at 512 rows (T2's seam guard) rel rms " + std::to_string(e.rel));
        }
    }
    std::printf("B mul1i4 on the f16 and A8 rows: %d cases, %d failed (T2's f16 plane byte for byte, worst rel rms vs x . W^T: "
                "T2 %.3g, nt_pass %.3g; A8's 2q + 1 plane and y byte for byte)\n", n, bad, wt, wn);
}

// ============================================================================= C: the selftest matrix
static void test_matrix() {
    int n = 0, bad = 0;
    auto go = [&](const A4Case& c, const std::string& tag) { const A4Res r = a4_case(c, tag); ++n; bad += !r.ok; return r; };
    const int Ms[] = { 1, 15, 511, 512, 513, 952, 2048 };
    const uint32_t ydts[] = { RAD_BF16, RAD_F16, RAD_F32 };
    int i = 0;
    for (int M : Ms) {
        if (QUICK && M > 1024) continue;
        A4Case c;
        c.m = 40; c.N = 512; c.K = 512; c.Md = 2048; c.stacked = i % 2 == 1;
        c.r = Run{M, i % 2 ? RAD_BF16 : RAD_F16, ydts[i % 3], i % 4 == 2 ? 64 : 0, false};
        c.planes = true; c.exact = true;
        go(c, "C M " + std::to_string(M) + " in a 2048 band, y " + dtn(c.r.ydt) + (c.stacked ? ", stacked" : "") + (c.r.xpad ? ", padded" : ""));
        ++i;
    }
    for (int M : { 1, 17, 511 }) {   // below 512: the A4 row's output = the f16 row's
        Weight w = make_weight(48, EXL3I_CB_MUL1I4, 256, 512, false);
        Params pa(2048, 256, 512, "3", "mul1i4", "a4g64"), pf(2048, 256, 512, "3", "mul1i4", "f16");
        Dev da, df;
        store_weight(R4, w, pa, &da);
        store_weight(RF, w, pf, &df);
        const Run r{M, RAD_BF16, RAD_BF16, 0, false};
        Xin x;
        make_x(r, 512, &x);
        setenv("EXL3I_T2_OFF", "1", 1);
        Out oa = launch(R4, pa, w, da, r, x, false), of = launch(RF, pf, w, df, r, x, false);
        unsetenv("EXL3I_T2_OFF");
        ++n;
        bad += !expect(oa.rc == RAD_OK && of.rc == RAD_OK && oa.y == of.y, "C M " + std::to_string(M) + ": the A4 row below 512 rows is not the f16 row's output");
    }
    for (int M : { 600, 33 }) {   // the GDN ssm_out input, [T, 48, 128] read as [T, 6144]
        A4Case c;
        c.m = 32; c.N = 256; c.K = 6144; c.r = Run{M, RAD_BF16, RAD_BF16, 0, true}; c.planes = M >= 512;
        go(c, "C ssm_out 3-D input M " + std::to_string(M));
    }
    for (int K : { 1024, 2560 }) {   // a4g128
        A4Case c;
        c.m = 48; c.N = 256; c.K = K; c.act = "a4g128"; c.group = 128; c.r = Run{640, RAD_F16, RAD_BF16, 0, false}; c.planes = true;
        go(c, "C a4g128 K " + std::to_string(K));
    }
    for (int m : { 2, 8, 14, 16, 18, 24, 30, 32, 36, 40, 44, 48, 64, 128 }) {   // rates, stacked (the seam), y f32
        if (QUICK && m % 16) continue;
        A4Case c;
        c.m = m; c.N = 512; c.K = 512; c.stacked = true; c.r = Run{1024, RAD_BF16, RAD_F32, 0, false}; c.exact = !QUICK;
        go(c, "C rate K" + rate_s(m) + " stacked M 1024");
    }
    setenv("EXL3I_A8_CHUNK_MB", "1", 1);   // 1 MB of int4 plane at K 1024 = 2048 columns; N 5120 -> 3 chunks
    {
        A4Case c;
        c.m = 32; c.N = 5120; c.K = 1024; c.stacked = true; c.r = Run{777, RAD_F16, RAD_BF16, 0, false}; c.planes = true; c.exact = !QUICK;
        go(c, "C three chunks (EXL3I_A8_CHUNK_MB=1), stacked");
    }
    unsetenv("EXL3I_A8_CHUNK_MB");
    {   // two scratch sizes and a replay: byte-identical
        A4Case c;
        c.m = 32; c.N = 768; c.K = 1024; c.r = Run{2048, RAD_BF16, RAD_BF16, 0, false}; c.exact = false;
        const uint64_t seed = RNG;
        const A4Res a = go(c, "C M 2048 (16 bands, the raster groups)");
        RNG = seed;
        c.extra = 64 << 20;
        const A4Res b = go(c, "C M 2048, scratch + 64 MB");
        ++n;
        bad += !expect(a.ok && b.ok && a.y == b.y, "C two scratch sizes: outputs differ");
        Weight w = make_weight(32, EXL3I_CB_MUL1I4, 768, 1024, false);
        Params pa(4096, 768, 1024, "2", "mul1i4", "a4g64");
        Dev d;
        store_weight(R4, w, pa, &d);
        const Run r{4096, RAD_BF16, RAD_BF16, 0, false};
        Xin x;
        make_x(r, 1024, &x);
        Out o1 = launch(R4, pa, w, d, r, x, false), o2 = launch(R4, pa, w, d, r, x, false, 0, 3);
        ++n;
        bad += !expect(o1.rc == RAD_OK && o2.rc == RAD_OK && o1.y == o2.y, "C M 4096: a replay (three launches) differs from one");
    }
    setenv("EXL3I_A8_MIN_ROWS", "16", 1);   // the threshold knob
    for (int M : { 16, 100, 256 }) {
        A4Case c;
        c.m = 32; c.N = 256; c.K = 512; c.Md = 256; c.r = Run{M, RAD_F16, RAD_BF16, 0, false}; c.planes = true;
        go(c, "C EXL3I_A8_MIN_ROWS=16, M " + std::to_string(M));
    }
    unsetenv("EXL3I_A8_MIN_ROWS");
    std::printf("C selftest matrix: %d cases, %d failed\n", n, bad);
}

// ============================================================================= D: refusals through the ABI
static void test_refusals() {
    int n = 0, bad = 0;
    auto want = [&](int got, int w, const std::string& what) { ++n; bad += !expect(got == w, "D " + what + ": got " + std::to_string(got) + ", want " + std::to_string(w)); };
    Exl3iGeom g;
    for (const char* ac : { "a4g32", "a4g96", "a4g0064", "A4G64" }) {
        Params p(1, 256, 256, "2", "mul1i4", ac);
        want(exl3i_geom_parse(p.p.data(), 6, &g), RAD_E_DTYPE, std::string("act ") + ac);
    }
    { Params p(2048, 256, 1152, "2", "mul1i4", "a4g64"); RadArgs a{}; a.p = p.p.data(); a.n_p = 6;
      want(R4->scratch(&a) < 0, 1, "scratch: a4g64 with K 1152"); }
    { Params p(2048, 256, 256, "2", "mul1i8", "a4g64"); RadArgs a{}; a.p = p.p.data(); a.n_p = 6;
      want(R4->scratch(&a) < 0, 1, "scratch: A4 on mul1i8"); }
    {   // A4 on mul1i8 at launch, rows past the scratch
        Weight w = make_weight(32, EXL3I_CB_MUL1I8, 256, 256, false);
        Params pf(2048, 256, 256, "2", "mul1i8", "f16"), pa(2048, 256, 256, "2", "mul1i8", "a4g64");
        Dev d;
        store_weight(RF, w, pf, &d);
        const Run r{600, RAD_F16, RAD_BF16, 0, false};
        Xin x;
        make_x(r, 256, &x);
        RadTensor t[6]{};
        t[0] = tensor(x.dev, RAD_F16, 600, 256); t[1] = tensor(d.rec, EXL3I_DT_TILES, 16, exl3i_row_words(256, 32));
        t[2] = tensor(d.suh, RAD_F16, 1, 256); t[3] = tensor(d.svh, RAD_F16, 256, 1); t[4] = tensor(nullptr, RAD_F16, 1, 256);
        void* dy; HIPCHECK(hipMalloc(&dy, 4096 * 256 * 2)); t[5] = tensor(dy, RAD_BF16, 600, 256);
        void* sc; HIPCHECK(hipMalloc(&sc, 64 << 20));
        RadArgs a{}; a.t = t; a.n_t = 6; a.p = pa.p.data(); a.n_p = 6; a.scratch = sc; a.scratch_bytes = 64 << 20; a.world_size = 1;
        want(R4->launch(&a, nullptr), RAD_E_UNSUPPORTED, "launch: A4 on mul1i8");
        Weight w4 = make_weight(32, EXL3I_CB_MUL1I4, 256, 256, false);
        Params p4(512, 256, 256, "2", "mul1i4", "a4g64");
        Dev d4;
        store_weight(R4, w4, p4, &d4);
        const Run r4{4096, RAD_F16, RAD_BF16, 0, false};
        Xin x4;
        make_x(r4, 256, &x4);
        t[0] = tensor(x4.dev, RAD_F16, 4096, 256); t[1] = tensor(d4.rec, EXL3I_DT_TILES, 16, exl3i_row_words(256, 32));
        t[2] = tensor(d4.suh, RAD_F16, 1, 256); t[3] = tensor(d4.svh, RAD_F16, 256, 1); t[5] = tensor(dy, RAD_BF16, 4096, 256);
        a.p = p4.p.data();
        a.scratch_bytes = R4->scratch(&a);
        want(R4->launch(&a, nullptr), RAD_E_SCRATCH, "launch: 4096 rows in a band declared at 512");
        HIPCHECK(hipDeviceSynchronize());
        dfree(dy); dfree(sc);
    }
    std::printf("D refusals: %d checks, %d failed\n", n, bad);
}

// ============================================================================= R: real weights
// The importer's planes of real tensors (EXL3I_REAL=FILE[:FILE...]; "EXI1", int32 m, cb, N, K, stacked, then the record
// u32, suh f16, suh.1 f16 when stacked, svh f16: w53's i4smoke), each part cropped to its first `cap` rows (its record
// rows and svh; the scales and K whole), through section A's and section B's checks.
static bool load_exi(const std::string& path, int64_t cap, Weight* w) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    char mg[4];
    int32_t h[5];
    bool ok = std::fread(mg, 1, 4, f) == 4 && !std::memcmp(mg, "EXI1", 4) && std::fread(h, 4, 5, f) == 5;
    const int m = h[0], cb = h[1], N = h[2], K = h[3], st = h[4], parts = st ? 2 : 1;
    ok = ok && exl3i_rate_ok(m) && cb >= 0 && N > 0 && K > 0 && N % (128 * parts) == 0 && K % 128 == 0;
    if (!ok) { std::fclose(f); return false; }
    const int64_t rw = exl3i_row_words(K, m), n = N / parts, keep = std::min<int64_t>(n, cap);
    std::vector<uint32_t> rec((size_t)(N / 16) * rw);
    std::vector<uint16_t> suh(K), suh1(K), svh(N);
    ok = std::fread(rec.data(), 4, rec.size(), f) == rec.size() && std::fread(suh.data(), 2, K, f) == (size_t)K &&
         (!st || std::fread(suh1.data(), 2, K, f) == (size_t)K) && std::fread(svh.data(), 2, N, f) == (size_t)N;
    std::fclose(f);
    if (!ok) return false;
    *w = Weight{m, cb, (int)(keep * parts), K, st != 0, {}, suh, st ? suh1 : suh, {}, {}};
    for (int p = 0; p < parts; ++p) {
        w->rec.insert(w->rec.end(), rec.begin() + (size_t)(p * n / 16) * rw, rec.begin() + (size_t)((p * n + keep) / 16) * rw);
        w->svh.insert(w->svh.end(), svh.begin() + p * n, svh.begin() + p * n + keep);
    }
    return true;
}

static void test_real() {
    const char* env = std::getenv("EXL3I_REAL");
    if (!env || !*env) { std::printf("R real weights: none (EXL3I_REAL unset)\n"); return; }
    int n = 0, bad = 0, nw = 0;
    double wq = 0, wx = 0, wt = 0, wn = 0;
    const std::string list = env;
    for (size_t a = 0, b; a < list.size(); a = b + 1) {
        b = list.find(':', a);
        if (b == std::string::npos) b = list.size();
        const std::string path = list.substr(a, b - a);
        Weight w;
        if (!expect(load_exi(path, 512, &w), "R " + path + ": not an EXI1 file")) { ++n; ++bad; continue; }
        if (!expect(w.cb == EXL3I_CB_MUL1I4, "R " + path + ": not mul1i4")) { ++n; ++bad; continue; }
        ++nw;
        const std::string tag = "R " + path.substr(path.rfind('/') + 1) + " (K" + rate_s(w.m) + " [" + std::to_string(w.N) +
                                ", " + std::to_string(w.K) + "]" + (w.stacked ? " stacked" : "") + ")";
        for (int G = 64; G <= 128; G += 64) {
            if (G == 128 && w.m % 8) continue;
            A4Case c;
            c.given = &w; c.m = w.m; c.N = w.N; c.K = w.K; c.stacked = w.stacked; c.Md = 2048;
            c.group = G; c.act = G == 64 ? "a4g64" : "a4g128";
            c.r = Run{512, RAD_BF16, RAD_BF16, 0, false}; c.planes = true;
            const A4Res r = a4_case(c, tag + " g" + std::to_string(G));
            ++n; bad += !r.ok;
            wq = std::max(wq, r.rel_q); wx = std::max(wx, r.rel_x);
        }
        other_rows(w, tag, &n, &bad, &wt, &wn);
    }
    std::printf("R real weights: %d weights, %d cases, %d failed (A4 planes and y byte for byte, worst rel rms %.3g vs "
                "quantised operands, %.3g vs x . W^T; T2's f16 plane, A8's 2q + 1 plane and y byte for byte, worst rel rms "
                "T2 %.3g, nt_pass %.3g)\n", nw, n, bad, wq, wx, wt, wn);
}

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: test_a4 EXL3I.so [--quick]\n"); return 2; }
    QUICK = argc > 2 && !std::strcmp(argv[2], "--quick");
    unsetenv("EXL3I_A8_MIN_ROWS"); unsetenv("EXL3I_A8_CHUNK_MB"); unsetenv("EXL3I_T2_OFF");
    open_plugin(argv[1]);
    hipDeviceProp_t prop;
    HIPCHECK(hipGetDeviceProperties(&prop, 0));
    std::printf("exl3i %s -- %s; device %s %s; A4 bias flush %d%s\n", INFO->version, INFO->description, prop.name,
                prop.gcnArchName, RBF, QUICK ? "; --quick" : "");
    test_a4_planes();
    test_other_rows();
    test_matrix();
    test_refusals();
    test_real();
    if (CHECKED == 0) { std::printf("TEST_A4 FAIL (0 checks)\n"); return 1; }
    std::printf("TEST_A4 %s (%d checks%s)\n", FAILS ? "FAIL" : "PASS", CHECKED, FAILS ? (", " + std::to_string(FAILS) + " failed").c_str() : "");
    return FAILS != 0;
}
