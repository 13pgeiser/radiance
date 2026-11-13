// test_aq.hip -- AQ (exl3i_abi.h version 3) on the card: exl3i_actq's planes against the host reference quantiser
// (exl3i_ref_actq: the A8 path's own a8g128 arithmetic) byte for byte, and the dense op's A8 output with aq (its planes
// at aq_plane of aq_planes) against its output quantising itself, byte for byte. Usage: test_aq EXL3I.so
// Cases: gate_up (stacked, planes 1-2 of 3), gdn_qkv (plane 0 of 2), attn_k (plane 2 of 3), down (K 17408, 1 plane),
// at 512 / 600 / 2048 rows, a bf16 and f16. Last line PASS / FAIL.
#include <hip/hip_runtime.h>
#include "exl3i.h"
#include "exl3i_decode.h"
#include "exl3i_twopass_ref.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <string>
#include <vector>

#define HIPCHECK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { std::fprintf(stderr, "%s: %s\n", #x, hipGetErrorString(e_)); std::exit(2); } } while (0)

static uint64_t RNG = 0xA5A5A5A55A5A5A5Aull;
static uint32_t rnd() { RNG ^= RNG << 13; RNG ^= RNG >> 7; RNG ^= RNG << 17; return (uint32_t)(RNG >> 16); }
static uint16_t f2h(float f) { _Float16 h = (_Float16)f; uint16_t u; std::memcpy(&u, &h, 2); return u; }
static uint16_t f2bf(float f) { uint32_t u; std::memcpy(&u, &f, 4); u += 0x7FFF + ((u >> 16) & 1); return (uint16_t)(u >> 16); }

static const RadKernelInfo *RA = nullptr, *RQ = nullptr;
static int FAILS = 0;

static RadTensor tensor(void* d, uint32_t dt, int64_t r0, int64_t r1) {
    RadTensor t{};
    t.data = d; t.dtype = dt; t.rank = 2; t.shape[0] = r0; t.shape[1] = r1; t.stride[0] = r1; t.stride[1] = 1;
    return t;
}
static void* dput(const void* h, size_t n) { void* d; HIPCHECK(hipMalloc(&d, n)); HIPCHECK(hipMemcpy(d, h, n, hipMemcpyHostToDevice)); return d; }

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: test_aq EXL3I.so\n"); return 2; }
    void* h = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!h) { std::fprintf(stderr, "dlopen: %s\n", dlerror()); return 2; }
    auto inf = (const RadPluginInfo* (*)())dlsym(h, "rad_plugin_info");
    auto cnt = (int (*)())dlsym(h, "rad_kernel_count");
    auto at = (const RadKernelInfo* (*)(int))dlsym(h, "rad_kernel_at");
    for (int i = 0; i < cnt(); ++i) {
        if (!std::strcmp(at(i)->name, "exl3i_gemm_nt_a8")) RA = at(i);
        if (!std::strcmp(at(i)->name, "exl3i_actq")) RQ = at(i);
    }
    if (!RA || !RQ) { std::fprintf(stderr, "rows exl3i_gemm_nt_a8 and exl3i_actq wanted\n"); return 2; }
    std::printf("exl3i %s -- test_aq\n", inf()->version);
    struct Case { const char* name; int N, K; bool stacked; int plane, planes; };
    const Case cases[] = { { "gate_up", 34816, 5120, true, 1, 3 }, { "gdn_qkv", 10240, 5120, false, 0, 2 },
                           { "attn_k", 1024, 5120, false, 2, 3 }, { "down", 5120, 17408, false, 0, 1 } };
    int n = 0;
    for (const Case& c : cases)
        for (int T : { 512, 600, 2048 })
            for (int xbf : { 1, 0 }) {
                const int m = 40, K = c.K, N = c.N, np = c.planes;
                const int64_t rb = exl3i_aq_row_bytes(K, np), nkb = K / 128;
                // the weight (random trellis, mul1i8, K2.5) through the hooks
                RadEncoding e;
                exl3i_encoding_make(m, EXL3I_CB_MUL1I8, c.stacked, N, K, &e);
                const int W = exl3i_row_words(K, m);
                std::vector<uint32_t> rec((size_t)(N / 16) * W);
                for (auto& x : rec) x = rnd() ^ (rnd() << 16);
                char rt[16];
                exl3i_rate_str(m, rt);
                auto params = [&](bool with_aq) {
                    std::vector<RadParam> p = { RAD_INT("M", 2048), RAD_INT("N", N), RAD_INT("K", K), RAD_STR("rate", rt),
                                                RAD_STR("codebook", "mul1i8"), RAD_STR("act", "a8g128") };
                    if (with_aq) { p.push_back(RAD_INT("aq_plane", c.plane)); p.push_back(RAD_INT("aq_planes", np)); }
                    return p;
                };
                auto p0 = params(false);
                RadTensor pl = tensor(rec.data(), RAD_U32, N / 16, W);
                RadLayout L;
                int sel = EXL3I_PLANE_RECORD;
                if (RA->layout(p0.data(), 6, EXL3I_OPD_RECORD, &e, &sel, &pl, 1, &L) != RAD_OK) { std::printf("layout refused\n"); return 1; }
                std::vector<char> rl((size_t)L.bytes);
                RA->relayout(p0.data(), 6, EXL3I_OPD_RECORD, &e, &sel, &pl, 1, rl.data(), L.bytes);
                // np scale vectors (the consumer's at plane, plane + 1 when stacked), x
                std::vector<std::vector<uint16_t>> sv(np, std::vector<uint16_t>(K));
                for (auto& v : sv) for (auto& q : v) q = f2h((rnd() & 1 ? -1.f : 1.f) * (0.5f + (rnd() & 1023) / 1024.f));
                std::vector<uint16_t> svh(N);
                for (auto& q : svh) q = f2h((rnd() & 1 ? -1.f : 1.f) * (0.5f + (rnd() & 1023) / 1024.f));
                std::vector<uint16_t> xh((size_t)T * K);
                for (auto& q : xh) { float f = ((int)(rnd() & 0xFFFF) - 32768) / 8192.0f; q = xbf ? f2bf(f) : f2h(f); }
                void *drec = dput(rl.data(), rl.size()), *dx = dput(xh.data(), xh.size() * 2), *dsvh = dput(svh.data(), N * 2);
                std::vector<void*> ds(np);
                for (int i = 0; i < np; ++i) ds[i] = dput(sv[i].data(), K * 2);
                void *daq, *dy0, *dy1;
                HIPCHECK(hipMalloc(&daq, (size_t)T * rb));
                HIPCHECK(hipMalloc(&dy0, (size_t)T * N * 2));
                HIPCHECK(hipMalloc(&dy1, (size_t)T * N * 2));
                // 1. exl3i_actq -> daq; against the host reference, plane by plane
                {
                    RadParam pq[3] = { RAD_INT("M", 2048), RAD_INT("K", K), RAD_INT("planes", np) };
                    RadTensor t[EXL3I_AQ_N_OPD]{};
                    t[0] = tensor(dx, xbf ? RAD_BF16 : RAD_F16, T, K);
                    for (int i = 0; i < np; ++i) t[1 + i] = tensor(ds[i], RAD_F16, 1, K);
                    t[5] = tensor(daq, RAD_U8, T, rb);
                    RadArgs a{};
                    a.p = pq; a.n_p = 3; a.t = t; a.n_t = EXL3I_AQ_N_OPD; a.world_size = 1;
                    if (RQ->launch(&a, nullptr) != RAD_OK) { std::printf("actq launch failed\n"); ++FAILS; }
                    HIPCHECK(hipDeviceSynchronize());
                    std::vector<uint8_t> got((size_t)T * rb);
                    HIPCHECK(hipMemcpy(got.data(), daq, got.size(), hipMemcpyDeviceToHost));
                    long bad = 0;
                    std::vector<int8_t> rq((size_t)T * K);
                    std::vector<float> rs((size_t)T * nkb);
                    for (int i = 0; i < np; ++i) {
                        exl3i_ref_actq(xh.data(), K, xbf, sv[i].data(), sv[i].data(), 1, T, K, 128, rq.data(), rs.data());
                        for (int r = 0; r < T; ++r) {
                            bad += std::memcmp(got.data() + (size_t)r * rb + (size_t)i * K, rq.data() + (size_t)r * K, K) != 0;
                            bad += std::memcmp(got.data() + (size_t)r * rb + (size_t)np * K + (size_t)i * nkb * 4, rs.data() + (size_t)r * nkb, nkb * 4) != 0;
                        }
                    }
                    std::printf("%-8s T %4d x %-4s planes %d: actq rows differing from the reference %ld%s\n", c.name, T, xbf ? "bf16" : "f16",
                                np, bad, bad ? "  FAIL" : "");
                    FAILS += bad != 0; ++n;
                }
                // 2. the dense op without and with aq: y byte for byte
                auto dense = [&](bool with_aq, void* y) {
                    auto p = params(with_aq);
                    RadTensor t[7]{};
                    t[0] = tensor(dx, xbf ? RAD_BF16 : RAD_F16, T, K);
                    t[1] = tensor(drec, EXL3I_DT_TILES, N / 16, W);
                    t[2] = tensor(ds[c.plane], RAD_F16, 1, K);
                    t[3] = tensor(dsvh, RAD_F16, N, 1);
                    t[4] = tensor(c.stacked ? ds[c.plane + 1] : nullptr, RAD_F16, 1, K);
                    t[5] = tensor(y, RAD_BF16, T, N);
                    t[6] = tensor(with_aq ? daq : nullptr, RAD_U8, T, rb);
                    RadArgs a{};
                    a.p = p.data(); a.n_p = (int)p.size(); a.t = t; a.n_t = 7; a.world_size = 1;
                    const int64_t sb = RA->scratch(&a);
                    void* sc = nullptr;
                    if (sb > 0) HIPCHECK(hipMalloc(&sc, (size_t)sb));
                    HIPCHECK(hipMemset(sc, 0xA5, (size_t)sb));   // stale arena bytes: an aq launch must not read them
                    a.scratch = sc; a.scratch_bytes = sb;
                    const int rc = RA->launch(&a, nullptr);
                    HIPCHECK(hipDeviceSynchronize());
                    if (sc) HIPCHECK(hipFree(sc));
                    return rc;
                };
                const int r0 = dense(false, dy0), r1 = dense(true, dy1);
                std::vector<uint16_t> y0((size_t)T * N), y1((size_t)T * N);
                HIPCHECK(hipMemcpy(y0.data(), dy0, y0.size() * 2, hipMemcpyDeviceToHost));
                HIPCHECK(hipMemcpy(y1.data(), dy1, y1.size() * 2, hipMemcpyDeviceToHost));
                long diff = 0;
                for (size_t i = 0; i < y0.size(); ++i) diff += y0[i] != y1[i];
                std::printf("%-8s T %4d x %-4s plane %d of %d: dense with aq vs quantising itself: %ld of %zu outputs differ%s\n",
                            c.name, T, xbf ? "bf16" : "f16", c.plane, np, diff, y0.size(), (r0 || r1 || diff) ? "  FAIL" : "");
                FAILS += r0 != RAD_OK || r1 != RAD_OK || diff != 0; ++n;
                HIPCHECK(hipFree(drec)); HIPCHECK(hipFree(dx)); HIPCHECK(hipFree(dsvh)); HIPCHECK(hipFree(daq));
                HIPCHECK(hipFree(dy0)); HIPCHECK(hipFree(dy1));
                for (void* d : ds) HIPCHECK(hipFree(d));
            }
    std::printf("%d checks\n%s (%d failures)\n", n, FAILS ? "TEST_AQ FAIL" : "TEST_AQ PASS", FAILS);
    return FAILS ? 1 : 0;
}
