/* tests/r4d_emu: the vocabulary tables over llama.cpp's Q8_0, Q4_K and Q6_K
 * (r4d_ggml_vocab_bf16.hip) on the host SIMT emulator.
 *
 * Tables are drawn as integers and stored by the real hooks (ggml_cases.h), their super-scales over
 * all of f16 and their first rows holding every code value at every position; a launch reads the
 * table at the layout's dtype, as the engine does. Every case checks the kernel that ran by name
 * (`chain` takes the chained form up to 64 rows), a wider pitch's pad and the row past M.
 *
 * The gather is held to the bit: libref's gather reads the core's decode of the planes narrowed to
 * bf16, and kbench holds embed_lookup to a tolerance of 0.0. The reference is the drawn value in
 * double -- every product has at most 24 significant bits and Q4_K's one subtraction is exact in
 * double, so its f32 rounding is the f32 subtraction's -- narrowed to bf16, and for a `mult` other
 * than one multiplied and narrowed again.
 *
 * The head is held to a sum in double within the worst case of its f32 roundings, and a row's
 * logits alone to their bits in the batch.
 *
 * Last, the refusals through the shims. None may launch.
 */
#include "rad_abi.h"
#include "rad_plugin.h"
#include "r4d_plugin.h"
#include "r4d.h"
#include "r4d_args.h"
#include "ggml_cases.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using ggml_cases::Drawn;
using ggml_cases::pf64;
using ggml_cases::pint;
using ggml_cases::pstr;
using ggml_cases::tensor;

extern const char* emu_last_kernel;
extern int emu_last_block;

static const int kQ8_0 = r4d_ggml::Q8_0, kQ4_K = r4d_ggml::Q4_K, kQ6_K = r4d_ggml::Q6_K;

/* A table [V][K] as the hooks store it, and the dtype its layout gives it. */
struct Stored {
    Drawn w;
    std::vector<uint8_t> bytes;
    uint32_t dtype = 0;
};

static int store(int form, int V, int K, uint32_t seed, Stored* s, const char** why) {
    std::mt19937 rng(seed);
    s->w = ggml_cases::draw(form, V, K, rng, 0, 31, true);
    const RadParam lp[4] = { pint("M", 1), pint("n_embd", K), pint("n_vocab", V),
                             pstr("dtype", "bf16") };
    static const ggml_cases::Hooks hooks = { r4d_rad_layout_ggml_rows, r4d_rad_relayout_ggml_rows,
                                             r4d_rad_unrelayout_ggml_rows };
    RadLayout L{};
    if (ggml_cases::store(hooks, lp, 4, 1, s->w, 0, s->w.enc.n_planes, &s->bytes, why, &L))
        return 1;
    s->dtype = L.dtype;
    return 0;
}

/* A launch's three operands and its parameters, `chain` as the engine sets it where chaining is
 * on. */
struct Launch {
    RadTensor t[3];
    RadParam p[7];
    int n_p = 0;
    RadArgs a{};
    RadArgs* args() {
        a.t = t;
        a.n_t = 3;
        a.p = p;
        a.n_p = n_p;
        a.world_size = 1;
        return &a;
    }
};

static Launch gather(int32_t* tok, int M, void* table, uint32_t dt, int V, int K, void* x,
                     int64_t x_ld, long long voff, double mult, bool chain) {
    Launch l;
    l.t[0] = tensor(tok, RAD_I32, M, 0);
    l.t[1] = tensor(table, dt, V, K);
    l.t[2] = tensor(x, RAD_BF16, M, K, x_ld);
    for (const RadParam& q : { pint("M", M), pint("n_embd", K), pint("n_vocab", V),
                               pstr("dtype", "bf16"), pint("vocab_offset", voff),
                               pf64("mult", mult), pint("chain", chain) })
        l.p[l.n_p++] = q;
    return l;
}

static Launch head(void* x, int M, int64_t x_ld, void* w, uint32_t dt, int N, int K, void* y,
                   int64_t y_ld, bool chain) {
    Launch l;
    l.t[0] = tensor(x, RAD_BF16, M, K, x_ld);
    l.t[1] = tensor(w, dt, N, K);
    l.t[2] = tensor(y, RAD_F32, M, N, y_ld);
    for (const RadParam& q : { pint("M", M), pint("n_vocab", N), pint("n_embd", K),
                               pstr("dtype", "bf16"), pint("chain", chain) })
        l.p[l.n_p++] = q;
    return l;
}

/* The kernel the launch must have run, by name and block size. */
static bool ran(const char* base, const char* chained, int form, bool chain, int M,
                const char* nm) {
    const std::string want = ggml_cases::kernel(chain && M <= 64 ? chained : base, form);
    if (want == emu_last_kernel && emu_last_block == 256) return true;
    std::printf("FAIL %s: ran %s with %d threads, want %s with 256\n", nm, emu_last_kernel,
                emu_last_block, want.c_str());
    return false;
}

/* ------------------------------------------------------------------ the gather */

struct Case {
    int form, V, K;
    long long voff;
    double mult;
    int pad;          /* elements between one output row and the next, past n_embd */
    bool chain;
};

static int run_case(const Case& c, int seed) {
    char nm[128];
    std::snprintf(nm, sizeof nm, "%s V=%d K=%d voff=%lld mult=%g pad=%d%s",
                  ggml_cases::kFormName[c.form], c.V, c.K, c.voff, c.mult, c.pad,
                  c.chain ? " chain" : "");
    Stored s;
    const char* why = "";
    if (store(c.form, c.V, c.K, (uint32_t)(5000 + seed), &s, &why)) {
        std::printf("FAIL %s: %s\n", nm, why);
        return 1;
    }

    /* every row once, in an order coprime to V, then the edges */
    std::vector<int32_t> ids;
    for (int m = 0; m < c.V; ++m) ids.push_back((int32_t)(c.voff + (m * 37 + 11) % c.V));
    for (const int32_t e : { -1, (int32_t)(c.voff - 1 - (c.voff == 0 ? 4 : 0)), (int32_t)c.voff,
                             (int32_t)(c.voff + c.V - 1), (int32_t)(c.voff + c.V),
                             (int32_t)(c.voff + c.V + 4096), (int32_t)0x7ffffff0 })
        ids.push_back(e);
    const int M = (int)ids.size(), ld = c.K + c.pad;
    std::vector<uint16_t> x((size_t)(M + 1) * ld, 0xFFFF);         /* bf16 NaN, and a row past M */
    emu_last_kernel = "";
    emu_last_block = 0;
    Launch l = gather(ids.data(), M, s.bytes.data(), s.dtype, c.V, c.K, x.data(), ld, c.voff,
                      c.mult, c.chain);
    const int rc = r4d_rad_embed_lookup_ggml(l.args(), nullptr);
    if (rc != RAD_OK) {
        std::printf("FAIL %s: rc %d\n", nm, rc);
        return 1;
    }
    if (!ran("r4d_ggml_vocab_embed_kernel", "r4dchain_ggml_vocab_embed", c.form, c.chain, M, nm))
        return 1;

    const float mult = (float)c.mult;
    long long wrong = 0, compared = 0;
    for (int m = 0; m < M; ++m) {
        const long long row = (long long)ids[(size_t)m] - c.voff;
        const bool have = row >= 0 && row < c.V;
        for (int k = 0; k < c.K; ++k) {
            uint16_t want = 0;
            if (have) {
                want = rad_f32_to_bf16((float)s.w.w((int)row, k));
                if (mult != 1.0f) want = rad_f32_to_bf16(rad_bf16_to_f32(want) * mult);
            }
            const uint16_t got = x[(size_t)m * ld + k];
            ++compared;
            if (got != want) {
                if (wrong++ < 4)
                    std::printf("FAIL %s: x[%d][%d] = 0x%04x, want 0x%04x (id %d)\n", nm, m, k, got,
                                want, ids[(size_t)m]);
            }
        }
        for (int k = c.K; k < ld; ++k)
            if (x[(size_t)m * ld + k] != 0xFFFF) {
                std::printf("FAIL %s: the pitch's pad of row %d was written\n", nm, m);
                ++wrong;
                break;
            }
    }
    for (int k = 0; k < ld; ++k)
        if (x[(size_t)M * ld + k] != 0xFFFF) {
            std::printf("FAIL %s: the row past M was written\n", nm);
            ++wrong;
            break;
        }
    std::printf("%s %s: %lld element(s) against the host decode, %lld differ\n",
                wrong ? "FAIL" : "ok  ", nm, compared, wrong);
    return wrong ? 1 : 0;
}

static int run_cases() {
    static const Case all[] = {
        /* the narrowest width of each form, a whole table, no scaling */
        { kQ8_0, 272, 32, 0, 1.0, 0, false },
        { kQ4_K, 272, 256, 0, 1.0, 0, false },
        { kQ6_K, 272, 256, 0, 1.0, 0, false },
        /* a width of three blocks (Q8_0: not a multiple of 64), under a vocab shard and in a wider
         * pitch, scaled by Gemma's sqrt(512) rounded as a double */
        { kQ8_0, 272, 96, 7, 22.625, 24, false },
        { kQ4_K, 272, 768, 7, 22.625, 24, false },
        { kQ6_K, 272, 768, 7, 22.625, 24, false },
        /* a 27B's width: five hundred and ten threads' worth of groups over 256 threads */
        { kQ4_K, 272, 5120, 3, 22.625, 0, false },
        /* `chain` at the top of the decode heights (64 ids) and just above them */
        { kQ6_K, 57, 256, 0, 1.0, 0, true },
        { kQ6_K, 58, 256, 0, 1.0, 0, true },
    };
    int fails = 0, n = 0;
    for (const Case& c : all) fails += run_case(c, n++);
    std::printf("%d gather case(s), %d failure(s)\n", n, fails);
    return fails;
}

/* ------------------------------------------------------------------ the head */

/* A bf16 activation: either sign, 2^-6 up to 2^4, about one in seventeen a zero. */
static uint16_t act_bf16(std::mt19937& rng) {
    const uint32_t h = rng();
    if (h % 17 == 3) return (uint16_t)(h & 0x8000u);
    const uint32_t e = 121 + (h >> 4) % 10;
    return (uint16_t)((h & 0x8000u) | (e << 7) | ((h >> 8) & 127u));
}

struct HeadCase {
    int form, K, N, M;
    int x_pad, y_pad;     /* elements past a row of the activation and of the logits */
    bool chain;
};

static const uint32_t kNanBits = 0x7fc00000u;

static int run_head_case(const HeadCase& c, int seed) {
    char nm[160];
    std::snprintf(nm, sizeof nm, "%s head K=%d N=%d M=%d x_pad=%d y_pad=%d%s",
                  ggml_cases::kFormName[c.form], c.K, c.N, c.M, c.x_pad, c.y_pad,
                  c.chain ? " chain" : "");
    Stored s;
    const char* why = "";
    if (store(c.form, c.N, c.K, (uint32_t)(7000 + seed), &s, &why)) {
        std::printf("FAIL %s: %s\n", nm, why);
        return 1;
    }
    std::mt19937 rng((uint32_t)(9000 + seed));
    const int x_ld = c.K + c.x_pad, y_ld = c.N + c.y_pad;
    std::vector<uint16_t> x((size_t)c.M * x_ld);
    for (uint16_t& v : x) v = act_bf16(rng);
    std::vector<uint32_t> y((size_t)(c.M + 1) * y_ld, kNanBits);    /* and a row past M */
    emu_last_kernel = "";
    emu_last_block = 0;
    Launch l = head(x.data(), c.M, x_ld, s.bytes.data(), s.dtype, c.N, c.K, y.data(), y_ld,
                    c.chain);
    const int rc = r4d_rad_logits_gemm_ggml(l.args(), nullptr);
    if (rc != RAD_OK) {
        std::printf("FAIL %s: rc %d\n", nm, rc);
        return 1;
    }
    if (!ran("r4d_ggml_vocab_logits_kernel", "r4dchain_ggml_vocab_logits", c.form, c.chain, c.M,
             nm))
        return 1;

    /* the f32 chain an output passes: Q4_K's subtraction, the product, eight adds a step of a
     * lane, one a step into its accumulator and five of the butterfly; each rounds at most 2^-24
     * of the magnitudes summed so far */
    const double ops = c.K / 256 + 16.0;
    int fails = 0;
    double worst = 0;
    std::vector<double> wrow((size_t)c.K), wmag((size_t)c.K);
    for (int n = 0; n < c.N; ++n) {
        for (int k = 0; k < c.K; ++k) {
            wrow[(size_t)k] = s.w.w(n, k);
            wmag[(size_t)k] = s.w.mag(n, k);
        }
        for (int m = 0; m < c.M; ++m) {
            double ref = 0, mag = 0;
            for (int k = 0; k < c.K; ++k) {
                const double xv = rad_bf16_to_f32(x[(size_t)m * x_ld + k]);
                ref += xv * wrow[(size_t)k];
                mag += std::fabs(xv) * wmag[(size_t)k];
            }
            float got;
            std::memcpy(&got, &y[(size_t)m * y_ld + n], 4);
            const double err = std::fabs((double)got - ref);
            const double tol = 2.0 * ops * std::ldexp(mag, -24) + std::ldexp(1.0, -133);
            if (!(err <= tol)) {
                if (fails < 4)
                    std::printf("FAIL %s: y[%d][%d] = %.9g, want %.9g (tolerance %.3g)\n", nm, m,
                                n, (double)got, ref, tol);
                ++fails;
            }
            worst = std::max(worst, err / tol);
        }
    }
    bool pad = true, past = true;
    for (int m = 0; m < c.M; ++m)
        for (int n = c.N; n < y_ld; ++n) pad = pad && y[(size_t)m * y_ld + n] == kNanBits;
    for (int n = 0; n < y_ld; ++n) past = past && y[(size_t)c.M * y_ld + n] == kNanBits;
    if (!pad) std::printf("FAIL %s: the pitch's pad was written\n", nm);
    if (!past) std::printf("FAIL %s: the row past M was written\n", nm);
    fails += !pad + !past;
    if (c.M > 1) {
        /* the last row alone: its logits must not depend on the rows beside it */
        const int last = c.M - 1;
        std::vector<uint32_t> y1((size_t)c.N, kNanBits);
        Launch l1 = head(x.data() + (size_t)last * x_ld, 1, x_ld, s.bytes.data(), s.dtype, c.N,
                         c.K, y1.data(), c.N, false);
        const int r1 = r4d_rad_logits_gemm_ggml(l1.args(), nullptr);
        if (r1 != RAD_OK || std::memcmp(y1.data(), &y[(size_t)last * y_ld], (size_t)c.N * 4)) {
            std::printf("FAIL %s: row %d alone gives other bits (rc %d)\n", nm, last, r1);
            ++fails;
        }
    }
    std::printf("%s %s: worst error %.3f of its bound\n", fails ? "FAIL" : "ok  ", nm, worst);
    return fails ? 1 : 0;
}

static int run_head_cases() {
    static const HeadCase all[] = {
        /* one row; three blocks of Q8_0, so lanes 12 and up hold nothing */
        { kQ8_0, 96, 37, 1, 0, 0, false },
        /* one pass exactly, and one row past it, in wider pitches */
        { kQ4_K, 256, 37, 8, 0, 3, false },
        { kQ6_K, 256, 37, 9, 8, 0, false },
        /* `chain` at the top of the decode heights, and just above them */
        { kQ4_K, 512, 21, 64, 0, 0, true },
        { kQ6_K, 768, 21, 65, 0, 5, true },
        /* twenty-five passes; Q8_0's 288 is a whole step and a block of the next */
        { kQ8_0, 288, 11, 200, 16, 1, false },
        /* a 27B's width */
        { kQ4_K, 5120, 9, 9, 0, 0, false },
    };
    int fails = 0, n = 0;
    for (const HeadCase& c : all) fails += run_head_case(c, n++);
    std::printf("%d head case(s), %d failure(s)\n", n, fails);
    return fails;
}

/* ------------------------------------------------------------------ refusals */

static int run_refusals() {
    const int V = 48, K = 256, M = 4;
    Stored s;
    const char* why = "";
    if (store(kQ4_K, V, K, 77, &s, &why)) {
        std::printf("FAIL refusals: %s\n", why);
        return 1;
    }
    std::vector<uint8_t> misaligned(s.bytes.size() + 16, 0);
    std::vector<int32_t> ids((size_t)V, 3);
    std::vector<float> f32((size_t)V * 2 * K, 0.f);
    std::vector<uint16_t> b16((size_t)V * 2 * K, 0);
    uint8_t* const t = s.bytes.data();
    struct R {
        const char* what;
        int want;
        int (*shim)(const RadArgs*, RadStream);
        Launch l;
    };
    auto g = [&](int Kn, uint32_t dt, uint8_t* tab = nullptr) {
        return gather(ids.data(), V, tab ? tab : t, dt, V, Kn, b16.data(), Kn, 0, 1.0, false);
    };
    auto h = [&](int Kn, uint32_t dt, uint8_t* tab = nullptr) {
        return head(b16.data(), M, Kn, tab ? tab : t, dt, V, Kn, f32.data(), V, false);
    };
    const auto G = r4d_rad_embed_lookup_ggml, H = r4d_rad_logits_gemm_ggml;
    std::vector<R> all;
    all.push_back({ "gather: a bf16 table", RAD_E_DTYPE, G, g(K, RAD_BF16) });
    all.push_back({ "gather: f32 tokens", RAD_E_DTYPE, G, g(K, s.dtype) });
    all.back().l.t[0].dtype = RAD_F32;
    all.back().l.t[0].data = f32.data();
    all.push_back({ "gather: f32 output", RAD_E_DTYPE, G, g(K, s.dtype) });
    all.back().l.t[2].dtype = RAD_F32;
    all.back().l.t[2].data = f32.data();
    all.push_back({ "gather: a width off the superblock", RAD_E_SHAPE, G, g(288, s.dtype) });
    all.push_back({ "gather: a table shorter than n_vocab", RAD_E_SHAPE, G, g(K, s.dtype) });
    all.back().l.t[1].shape[0] = V / 2;
    all.push_back({ "gather: tokens fewer than the output's rows", RAD_E_SHAPE, G, g(K, s.dtype) });
    all.back().l.t[0].shape[0] = V / 2;
    all.push_back({ "gather: a strided table", RAD_E_STRIDE, G, g(K, s.dtype) });
    all.back().l.t[1].stride[0] = 2 * K;
    all.push_back({ "gather: a table off 16 bytes", RAD_E_ALIGN, G,
                    g(K, s.dtype, misaligned.data() + 4) });
    all.push_back({ "head: the GEMM's stored dtype", RAD_E_DTYPE, H, h(K, R4D_DT_Q6_K_FRAG) });
    all.push_back({ "head: an f16 activation", RAD_E_DTYPE, H, h(K, s.dtype) });
    all.back().l.t[0].dtype = RAD_F16;
    all.push_back({ "head: bf16 logits", RAD_E_DTYPE, H, h(K, s.dtype) });
    all.back().l.t[2].dtype = RAD_BF16;
    all.push_back({ "head: a width off the superblock", RAD_E_SHAPE, H, h(288, s.dtype) });
    all.push_back({ "head: a head shorter than n_vocab", RAD_E_SHAPE, H, h(K, s.dtype) });
    all.back().l.t[1].shape[0] = V / 2;
    all.push_back({ "head: logits fewer than the activation's rows", RAD_E_SHAPE, H,
                    h(K, s.dtype) });
    all.back().l.t[2].shape[0] = M / 2;
    all.push_back({ "head: a strided activation row", RAD_E_STRIDE, H, h(K, s.dtype) });
    all.back().l.t[0].stride[1] = 2;
    all.push_back({ "head: a head off 16 bytes", RAD_E_ALIGN, H,
                    h(K, s.dtype, misaligned.data() + 4) });
    int fails = 0;
    for (R& r : all) {
        emu_last_kernel = "";
        const int rc = r.shim(r.l.args(), nullptr);
        if (rc != r.want || emu_last_kernel[0]) {
            std::printf("FAIL refusal %s: rc %d, want %d%s\n", r.what, rc, r.want,
                        emu_last_kernel[0] ? ", and it launched" : "");
            ++fails;
        }
    }
    /* the raw entries take the form as a number */
    const long tp = (long)(uintptr_t)ids.data(), wp = (long)(uintptr_t)t,
               xp = (long)(uintptr_t)b16.data();
    int raw = 0, bad = 0;
    auto unknown = [&](int rc) { ++raw; bad += rc != RAD_E_DTYPE; };
    emu_last_kernel = "";
    unknown(r4d_embed_lookup_ggml_bf16(tp, wp, xp, M, K, V, 0, K, 1.0f, r4d_ggml::kNumForms, 0));
    unknown(r4d_logits_gemm_ggml(xp, wp, (long)(uintptr_t)f32.data(), M, K, V, K, V,
                                 r4d_ggml::kNumForms, 0));
    if (bad || emu_last_kernel[0]) {
        std::printf("FAIL raw refusal of an unknown form\n");
        ++fails;
    }
    std::printf("%d refusal(s), %d failure(s)\n", (int)all.size() + raw, fails);
    return fails;
}

int main() {
    int fails = run_cases();
    fails += run_head_cases();
    fails += run_refusals();
    if (fails) std::printf("FAIL ggml_rows (%d)\n", fails);
    return fails ? 1 : 0;
}
