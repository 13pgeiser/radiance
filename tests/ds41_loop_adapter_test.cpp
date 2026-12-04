/* ds41_loop_adapter_test.cpp -- the looped-depth adapter sidecars tools/ds41_loop_adapter.py and
 * rad-sidecar --add write (docs/LOOPED-DEPTH.md §3), read back as the engine reads them: every name
 * deepseek41 declares (arch/deepseek41/ds41_loop_adapter.h) at its unsharded shape and dtype, and a
 * few tensors' sums and elements against values computed in python (numpy, float64) from the
 * adapter's original fp32 safetensors (Looped-DeepSeek-V4.1-Flash, root = R5-A step 300). The
 * zeroed sidecar holds the same A and zeros for every B and both gates.
 *
 * The files live outside the tree: $RADIANCE_DS41_LOOP_SIDECAR_DIR, else
 * $HOME/models/loop-adapters/rad; absent, the cases skip. */
#include "rad_test.h"
#include "format/radfile.h"

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>
#include <sys/stat.h>

using rad::RadFile;

namespace {

std::string sidecar(const char* file) {
    const char* d = std::getenv("RADIANCE_DS41_LOOP_SIDECAR_DIR");
    const char* h = std::getenv("HOME");
    return (d ? std::string(d) : std::string(h ? h : "") + "/models/loop-adapters/rad") + "/" + file;
}
bool exists(const std::string& p) { struct stat st; return ::stat(p.c_str(), &st) == 0; }

/* name -> [rows, cols], dtype: every weight deepseek41 declares from the sidecar, unsharded. */
std::map<std::string, std::pair<std::pair<int64_t, int64_t>, uint32_t>> declared() {
    std::map<std::string, std::pair<std::pair<int64_t, int64_t>, uint32_t>> m;
    struct Site { std::string s; int64_t in, out; };
    std::vector<Site> sites = { { "wq_a", 5120, 1280 }, { "wkv", 5120, 512 }, { "wq_b", 1280, 32768 },
                                { "wo_b", 8192, 5120 }, { "shexp_w1", 5120, 2304 }, { "shexp_w2", 2304, 5120 },
                                { "shexp_w3", 5120, 2304 } };
    for (int j = 0; j < 8; ++j) sites.push_back({ "wo_a.g" + std::to_string(j), 4096, 1024 });
    for (int l = 24; l < 40; ++l)
        for (const Site& s : sites) {
            const std::string p = "blk." + std::to_string(l) + ".loop." + s.s;
            m[p + ".lora_a"] = { { 16, s.in }, RAD_BF16 };
            m[p + ".lora_b"] = { { s.out, 16 }, RAD_BF16 };
        }
    m["loop.entry.p1.a"] = { { 128, 10240 }, RAD_BF16 };
    m["loop.entry.p1.b"] = { { 5120, 128 }, RAD_BF16 };
    m["loop.entry.p1.tanh_gs"] = { { 4, 5120 }, RAD_F32 };
    m["loop.entry.p1.gm"] = { { 4, 5120 }, RAD_F32 };
    return m;
}

/* element i of a plain bf16 or f32 entry */
double value(const RadFile& f, const RadFileEntry& e, int64_t i) {
    const uint8_t* p = f.data(f.plane(e, 0));
    if (f.encoding(e).plane[0].dtype == RAD_F32) {
        float v;
        std::memcpy(&v, p + 4 * i, 4);
        return v;
    }
    uint16_t h;
    std::memcpy(&h, p + 2 * i, 2);
    const uint32_t u = (uint32_t)h << 16;
    float v;
    std::memcpy(&v, &u, 4);
    return v;
}

/* Every name at its shape and plain dtype, and nothing else. */
void check_names(const RadFile& f) {
    const auto want = declared();
    CHECK_EQ(std::string(f.str(f.header().arch_id)), std::string("deepseek41"));
    int64_t added = 0;
    CHECK(f.get_i("sidecar.added_entries", &added));
    CHECK_EQ(added, (int64_t)want.size());
    CHECK_EQ(f.entry_count(), (int64_t)want.size());
    for (const auto& [n, w] : want) {
        const RadFileEntry* e = f.find(n);
        if (!e) { std::fprintf(stderr, "    missing %s\n", n.c_str()); CHECK(false); continue; }
        const RadEncoding& enc = f.encoding(*e);
        const bool ok = e->rank == 2 && e->shape[0] == w.first.first && e->shape[1] == w.first.second &&
                        rad_enc_is(&enc, "plain") && enc.n_planes == 1 && enc.plane[0].dtype == w.second &&
                        e->expert < 0;
        if (!ok) std::fprintf(stderr, "    %s: rank %u [%lld, %lld]\n", n.c_str(), e->rank, (long long)e->shape[0],
                              (long long)e->shape[1]);
        CHECK(ok);
    }
}

}  // namespace

/* The R5-A step 300 sidecar: names and shapes, then sums (bf16 rounding moves each value by at most
 * 2^-8 of itself, so a sum by at most 2^-8 of the sum of magnitudes) and four elements each, against
 * python's numbers over the original fp32 tensors, transposed. tanh_gs is tanh(gs), kept f32. */
TEST(ds41_loop_sidecar_holds_the_adapter_transposed_under_the_declared_names) {
    const std::string path = sidecar("ds41-loop-r5a300.rad");
    if (!exists(path)) SKIP("%s not found (docs/LOOPED-DEPTH.md §3 writes it)", path.c_str());
    RadFile f;
    REQUIRE_EQ(f.open(path.c_str()), RAD_OK);
    check_names(f);
    struct Pt { int64_t r, c; double v; };
    struct Want { const char* name; int64_t rows, cols; double sum, abs, sq; Pt pt[4]; };
    /* python3 + numpy over Looped-DeepSeek-V4.1-Flash/{core,coda}/adapter.safetensors, entry.safetensors */
    const Want wants[] = {
        { "blk.24.loop.wq_b.lora_b", 32768, 16, -0.166300121, 120.6468565, 0.04434830107, { { 0, 0, 0.000195709799 }, { 1, 3, -0.000163487799 }, { 32767, 15, 8.68838979e-05 }, { 16384, 5, 0.000487434299 } } },
        { "blk.39.loop.wo_a.g7.lora_a", 16, 4096, -2.759910991, 513.7536735, 5.402834076, { { 0, 0, -0.0124951135 }, { 1, 3, 0.00626452314 }, { 15, 4095, 0.0086949328 }, { 8, 1365, 0.0117873605 } } },
        { "blk.30.loop.shexp_w2.lora_a", 16, 2304, -1.02120465, 384.0996607, 5.355879638, { { 0, 0, 0.0157992952 }, { 1, 3, 0.00497103948 }, { 15, 2303, 0.0119462581 }, { 8, 768, 0.0109056728 } } },
        { "blk.36.loop.shexp_w1.lora_b", 2304, 16, -0.4958878547, 15.49957669, 0.010370357, { { 0, 0, 0.000190415725 }, { 1, 3, -0.000111829584 }, { 2303, 15, 0.000375705218 }, { 1152, 5, 0.000237842338 } } },
        { "loop.entry.p1.a", 128, 10240, 13.23995395, 10494.30956, 131.9136537, { { 0, 0, 0.00552490959 }, { 1, 3, -0.00227717846 }, { 127, 10239, -0.0100804111 }, { 64, 3413, 0.00877633691 } } },
        { "loop.entry.p1.tanh_gs", 4, 5120, -8.55433827, 328.7441567, 8.102138577, { { 0, 0, 0.0149275384 }, { 1, 3, -0.0209989371 }, { 3, 5119, 0.00274679911 }, { 2, 1706, -0.00111711305 } } },
        { "loop.entry.p1.gm", 4, 5120, 8.581407824, 441.45607, 15.3945325, { { 0, 0, -0.00665493123 }, { 1, 3, 0.00991887692 }, { 3, 5119, 0.0125155561 }, { 2, 1706, 0.025788473 } } },
    };
    for (const Want& w : wants) {
        const RadFileEntry* e = f.find(w.name);
        REQUIRE(e != nullptr);
        REQUIRE(e->shape[0] == w.rows && e->shape[1] == w.cols);
        const bool f32 = f.encoding(*e).plane[0].dtype == RAD_F32;
        const double rel = f32 ? 1e-6 : 1.0 / 256;
        double sum = 0, abs = 0, sq = 0;
        for (int64_t i = 0; i < w.rows * w.cols; ++i) {
            const double v = value(f, *e, i);
            sum += v;
            abs += std::fabs(v);
            sq += v * v;
        }
        CHECK_NEAR(sum, w.sum, rel * w.abs);
        CHECK_NEAR(abs, w.abs, rel * w.abs);
        CHECK_NEAR(sq, w.sq, 2 * rel * w.sq);
        for (const Pt& p : w.pt) CHECK_NEAR(value(f, *e, p.r * w.cols + p.c), p.v, rel * std::fabs(p.v) + 1e-12);
    }
}

/* The zeroed sidecar: the same names, the same A bytes, every B and both gates zero. */
TEST(ds41_loop_zeroed_sidecar_zeroes_every_b_and_the_gates) {
    const std::string pz = sidecar("ds41-loop-zero.rad"), pn = sidecar("ds41-loop-r5a300.rad");
    if (!exists(pz) || !exists(pn)) SKIP("%s or %s not found", pz.c_str(), pn.c_str());
    RadFile z, n;
    REQUIRE_EQ(z.open(pz.c_str()), RAD_OK);
    REQUIRE_EQ(n.open(pn.c_str()), RAD_OK);
    check_names(z);
    for (int64_t i = 0; i < z.entry_count(); ++i) {
        const RadFileEntry& e = z.entry(i);
        const std::string name = z.str(e.name);
        const RadFileEntry* m = n.find(name);
        REQUIRE(m != nullptr);
        const RadFilePlane& pz0 = z.plane(e, 0);
        const bool zero = name.size() > 2 && (name.compare(name.size() - 2, 2, ".b") == 0 ||
                                              name.find("lora_b") != std::string::npos ||
                                              name.find("tanh_gs") != std::string::npos ||
                                              name.compare(name.size() - 3, 3, ".gm") == 0);
        const uint8_t* d = z.data(pz0);
        bool ok = true;
        if (zero) {
            for (uint64_t k = 0; k < pz0.bytes && ok; ++k) ok = d[k] == 0;
        } else {
            ok = pz0.bytes == n.plane(*m, 0).bytes && std::memcmp(d, n.data(n.plane(*m, 0)), pz0.bytes) == 0;
        }
        if (!ok) std::fprintf(stderr, "    %s: %s\n", name.c_str(), zero ? "not zero" : "differs from the adapter's");
        CHECK(ok);
    }
}

RAD_TEST_MAIN()
