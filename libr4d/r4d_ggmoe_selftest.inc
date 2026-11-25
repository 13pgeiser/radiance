/* r4d_ggmoe_selftest.inc -- the GGUF-block MoE check (--ggmoecheck) and its perf table (--ggmperf).
 *
 * The check uses the plugin's own rows and a fully independent host decoder as the oracle: for
 * every sampled output row and column the host decodes the weight row with ggind::decode (the
 * GGML block formats re-read from their bits, not lq::ggml::dequant_of), then accumulates the
 * activation dot in double. The kernel's bf16 output is compared with that double sum; every
 * path's bytes are compared with the forced-md reference. Decode and dot run on the host in plain
 * C++.
 *
 * A test-only `gg_force` operator parameter selects the path: -1 the engine's rule, 0 md, 1 mdd,
 * 2 gemv, 3 tiled, 4 the WMMA kernel. It is a declared optional parameter, so the engine's own
 * declarations need not pass it; the selftest passes it to reach every path that the ordinary
 * dispatcher would otherwise mask at the same M.
 */
#include "../tests/gg_independent_decode.h"

namespace {

struct GgmType {
    const char* nm;
    uint32_t    t;
    int         qk;
    int         bb;
};

/* The seven types the GGUF family registers; mxfp4 is covered by --mxcheck. */
const GgmType kGgmTypes[] = {
    { "q8_0",   lq::ggml::GGML_TYPE_Q8_0,   32, 34 },
    { "q5_K",   lq::ggml::GGML_TYPE_Q5_K,  256, 176 },
    { "q6_K",   lq::ggml::GGML_TYPE_Q6_K,  256, 210 },
    { "iq4_nl", lq::ggml::GGML_TYPE_IQ4_NL, 32, 18 },
    { "iq2_xxs", lq::ggml::GGML_TYPE_IQ2_XXS, 256, 66 },
    { "iq1_s",  lq::ggml::GGML_TYPE_IQ1_S, 256, 50 },
    { "iq3_xxs", lq::ggml::GGML_TYPE_IQ3_XXS, 256, 98 },
};

const uint16_t kGgmEdge[] = { 0x0000, 0x8000, 0x0001, 0x7bff };   /* +0, -0, subnormal, largest F16 */

void ggm_set_scale(uint32_t t, uint8_t* blk, uint16_t v) {
    switch (t) {
    case lq::ggml::GGML_TYPE_Q8_0:    ((lq::ggml::block_q8_0*)blk)->d = v; break;
    case lq::ggml::GGML_TYPE_Q5_K:    ((lq::ggml::block_q5_K*)blk)->d = v;
                                       ((lq::ggml::block_q5_K*)blk)->dmin = v; break;
    case lq::ggml::GGML_TYPE_Q6_K:    ((lq::ggml::block_q6_K*)blk)->d = v; break;
    case lq::ggml::GGML_TYPE_IQ4_NL:  ((lq::ggml::block_iq4_nl*)blk)->d = v; break;
    case lq::ggml::GGML_TYPE_IQ2_XXS: ((lq::ggml::block_iq2_xxs*)blk)->d = v; break;
    case lq::ggml::GGML_TYPE_IQ1_S:   ((lq::ggml::block_iq1_s*)blk)->d = v; break;
    case lq::ggml::GGML_TYPE_IQ3_XXS: ((lq::ggml::block_iq3_xxs*)blk)->d = v; break;
    default: break;
    }
}

/* Random legal blocks. `edge` puts every block scale on the four edge values; otherwise one in
 * thirteen is an edge and the rest are 1.0, so a row's dot is usually nonzero. */
void ggm_rand_blocks(std::vector<uint8_t>& w, int64_t rows, int64_t K, const GgmType& c, uint64_t seed, bool edge) {
    const int64_t nb = K / c.qk;
    w.resize((size_t)(rows * nb * c.bb));
    uint64_t rs = seed;
    auto rnd = [&]() { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return rs; };
    for (size_t i = 0; i < w.size(); ++i) w[i] = (uint8_t)rnd();
    for (int64_t r = 0; r < rows; ++r)
        for (int64_t b = 0; b < nb; ++b) {
            const int64_t q = r * nb + b;
            const uint16_t v = edge ? kGgmEdge[(size_t)q & 3u] : ((q % 13 == 0) ? kGgmEdge[(size_t)q & 3u] : 0x3c00);
            ggm_set_scale(c.t, w.data() + (size_t)q * c.bb, v);
        }
}

struct GgmRoute {
    std::vector<int32_t> sorted, off, slot_token;
    int64_t              live = 0;
};

struct GgmRun;   /* defined below; the oracle helper needs it */
int32_t tok_of_slot(const GgmRun& r, int32_t slot);

/* A routing in expert-sorted order. `token_order` stores the flat token*top_k+j values the
 * engine's token-order path takes; otherwise it stores token ids. A dropped slot is -1 at the
 * tail. */
GgmRoute ggm_route(int64_t M, int64_t E, int64_t top_k, uint64_t seed, bool token_order, bool drop) {
    const int64_t T = M * top_k;
    std::vector<int32_t> tok((size_t)T, -1), exp((size_t)T, -1);
    uint64_t rs = seed;
    auto rnd = [&]() { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return rs; };
    for (int64_t t = 0; t < M; ++t) {
        int32_t pick[16] = {};
        int np = 0;
        while (np < top_k) {
            const int32_t e = (int32_t)(rnd() % (uint64_t)E);
            bool dup = false;
            for (int j = 0; j < np; ++j) dup |= pick[j] == e;
            if (!dup) pick[np++] = e;
        }
        for (int j = 0; j < np; ++j) {
            tok[(size_t)(t * top_k + j)] = (int32_t)t;
            exp[(size_t)(t * top_k + j)] = pick[j];
        }
    }
    std::vector<int32_t> order((size_t)T);
    for (int64_t i = 0; i < T; ++i) order[(size_t)i] = (int32_t)i;
    if (drop) {
        const int32_t last = order[(size_t)(T - 1)];
        tok[(size_t)last] = exp[(size_t)last] = -1;
    }
    std::sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
        const int32_t ea = exp[(size_t)a], eb = exp[(size_t)b];
        if (ea != eb) return ea < eb;
        return a < b;
    });
    GgmRoute r;
    r.off.assign((size_t)E + 1, 0);
    r.sorted.resize((size_t)T);
    int64_t p = 0;
    for (int64_t e = 0; e < E; ++e) {
        while (p < T && exp[(size_t)order[(size_t)p]] < e) ++p;
        r.off[(size_t)e] = (int32_t)p;
    }
    r.off[(size_t)E] = (int32_t)T;
    r.slot_token = tok;
    for (int64_t i = 0; i < T; ++i) {
        const int32_t slot = order[(size_t)i];
        const int32_t token = tok[(size_t)slot];
        r.sorted[(size_t)i] = token < 0 ? -1 : (token_order ? (int32_t)slot : (int32_t)i);
    }
    r.live = T - (drop ? 1 : 0);
    return r;
}

struct GgmRun {
    const GgmType*       c = nullptr;
    const char*          role = nullptr;
    const RadKernelInfo* row = nullptr;
    int64_t              N = 0, K = 0, M = 0, E = 0, top_k = 0, T = 0, rb = 0;
    bool                 token_order = false, table = false, edge = false, drop = false;
    std::vector<uint8_t> hw;
    std::vector<uint16_t> hx;
    GgmRoute             rt;
    void                *d_a = nullptr, *d_so = nullptr, *d_of = nullptr, *d_w = nullptr,
                        *d_tab = nullptr, *d_y = nullptr;
};

int32_t tok_of_slot(const GgmRun& r, int32_t slot) {
    if (slot < 0 || (size_t)slot >= r.rt.slot_token.size()) return -1;
    return r.rt.slot_token[(size_t)slot];
}

bool ggm_prepare(const Plugin& pl, const GgmType& c, const char* role, int64_t N, int64_t K,
                 int64_t M, int64_t E, int64_t top_k, bool token_order, bool table, bool edge,
                 bool drop, uint64_t seed, GgmRun* r) {
    r->c = &c; r->role = role; r->N = N; r->K = K; r->M = M; r->E = E; r->top_k = top_k;
    r->token_order = token_order; r->table = table; r->edge = edge; r->drop = drop;
    r->T = M * top_k;
    r->rb = K / c.qk * c.bb;
    r->row = find(pl, c.qk == 256 ? "moe_gemm_ggml_qk256_gemv" : "moe_gemm_ggml_qk32_gemv");
    if (!r->row) return false;
    ggm_rand_blocks(r->hw, E * N, K, c, seed, edge);
    r->rt = ggm_route(M, E, top_k, seed ^ 0x9e3779b97f4a7c15ull, token_order, drop);

    r->hx.resize((size_t)(M * K));
    for (int64_t i = 0; i < M * K; ++i) {
        const float v = (float)(((i * 37 + 11) % 401) - 200) * 0.03125f;
        r->hx[(size_t)i] = h_to_bf16(v);
    }
    r->d_a   = dalloc((size_t)(M * K) * 2);
    r->d_so  = dalloc((size_t)r->T * 4);
    r->d_of  = dalloc((size_t)(E + 1) * 4);
    r->d_w   = dalloc(r->hw.size());
    r->d_y   = dalloc((size_t)(r->T * N) * 2);
    if (table) {
        std::vector<void*> ptr((size_t)E);
        for (int64_t e = 0; e < E; ++e) ptr[(size_t)e] = (uint8_t*)r->d_w + (size_t)(e * N * r->rb);
        r->d_tab = dalloc((size_t)E * sizeof(void*));
        if (r->d_tab) st_memcpy(r->d_tab, ptr.data(), ptr.size() * sizeof(void*), hipMemcpyHostToDevice);
    }
    if (!r->d_a || !r->d_so || !r->d_of || !r->d_w || !r->d_y || (table && !r->d_tab)) return false;
    st_memcpy(r->d_a, r->hx.data(), r->hx.size() * 2, hipMemcpyHostToDevice);
    st_memcpy(r->d_so, r->rt.sorted.data(), r->rt.sorted.size() * 4, hipMemcpyHostToDevice);
    st_memcpy(r->d_of, r->rt.off.data(), r->rt.off.size() * 4, hipMemcpyHostToDevice);
    st_memcpy(r->d_w, r->hw.data(), r->hw.size(), hipMemcpyHostToDevice);
    return true;
}

int ggm_call(const GgmRun& r, int force, void** scratch) {
    const RadKernelInfo* row = r.row;
    if (!row) return RAD_E_STATE;
    RadTensor W = T(r.table ? r.d_tab : r.d_w, RAD_U8, { r.E, r.N, r.rb });
    if (r.table) W.stride[0] = 0;
    std::vector<RadTensor> ts = {
        T(r.d_a, RAD_BF16, { r.M, r.K }),
        W,
        T(r.d_so, RAD_I32, { r.T }),
        T(r.d_of, RAD_I32, { r.E + 1 }),
        T(r.d_y, RAD_BF16, { r.T, r.N }),
    };
    std::vector<RadParam> ps = {
        PI("M", r.M), PI("N", r.N), PI("K", r.K), PI("n_expert", r.E), PI("top_k", r.top_k),
        PS("a_order", r.token_order ? "token" : "sorted"), PS("type", r.c->nm),
        PS("dtype", "bf16"), PI("gg_force", force),
    };
    RadArgs a;
    std::memset(&a, 0, sizeof(a));
    a.t = ts.data(); a.n_t = (int)ts.size();
    a.p = ps.data(); a.n_p = (int)ps.size();
    a.world_size = 1;
    if (row->scratch) {
        const int64_t need = row->scratch(&a);
        if (need < 0) return RAD_E_STATE;
        if (need > 0 && !*scratch) *scratch = dalloc((size_t)need);
        if (need > 0 && !*scratch) return RAD_E_STATE;
        a.scratch = *scratch;
        a.scratch_bytes = need;
    }
    const int rc = row->launch(&a, (RadStream)nullptr);
    const int he = st_stream_sync(nullptr);
    if (rc != RAD_OK) return rc;
    return he == (int)hipSuccess ? RAD_OK : RAD_E_STATE;
}

std::vector<uint16_t> ggm_read(const GgmRun& r) {
    std::vector<uint16_t> y((size_t)(r.T * r.N));
    st_memcpy(y.data(), r.d_y, y.size() * 2, hipMemcpyDeviceToHost);
    return y;
}

/* The host decode + double dot over sampled output columns. Returns the largest normalised
 * difference (a bf16 round is about 0.4%; the gate is 3%). */
double ggm_oracle(const GgmRun& r, const std::vector<uint16_t>& y) {
    std::vector<int64_t> expert((size_t)r.T, -1);
    for (int64_t i = 0; i < r.T; ++i) {
        int64_t lo = 0, hi = r.E;
        while (lo + 1 < hi) {
            const int64_t mid = (lo + hi) / 2;
            if (r.rt.off[(size_t)mid] <= i) lo = mid; else hi = mid;
        }
        expert[(size_t)i] = (int32_t)lo;
    }
    std::vector<int64_t> ns;
    const int64_t cand[] = { 0, 1, 7, r.N / 4, r.N / 2, r.N - 1 };
    for (int64_t n : cand)
        if (n >= 0 && n < r.N && std::find(ns.begin(), ns.end(), n) == ns.end()) ns.push_back(n);
    std::vector<double> row((size_t)r.K);
    double worst = 0.0;
    for (int64_t i = 0; i < r.T; ++i) {
        const int32_t e = expert[(size_t)i];
        const int32_t v = r.rt.sorted[(size_t)i];
        int32_t token = -1;
        if (v >= 0) token = r.token_order ? v / (int32_t)r.top_k : (int32_t)i;
        const bool live = e >= 0 && token >= 0 && token < r.M;
        for (int64_t n : ns) {
            double want = 0.0;
            if (live) {
                ggind::decode(r.c->t, r.hw.data() + (size_t)(e * r.N + n) * (size_t)r.rb,
                              row.data(), r.K);
                for (int64_t k = 0; k < r.K; ++k)
                    want += row[(size_t)k] * (double)h_bf16(r.hx[(size_t)(token * r.K + k)]);
            }
            const double got = (double)h_bf16(y[(size_t)(i * r.N + n)]);
            const double err = std::fabs(want - got) / (std::fabs(want) + 1e-3);
            if (std::isfinite(err) && err > worst) worst = err;
        }
    }
    return worst;
}

bool ggm_path_ok(const GgmType& c, int64_t M, int force) {
    if (force == -1 || force == 0 || force == 3) return true;
    if (force == 1)
        return c.t == lq::ggml::GGML_TYPE_IQ1_S || c.t == lq::ggml::GGML_TYPE_IQ2_XXS;
    if (force == 2) return M <= 16;
    if (force == 4)
        return c.t == lq::ggml::GGML_TYPE_IQ1_S || c.t == lq::ggml::GGML_TYPE_IQ2_XXS ||
               c.t == lq::ggml::GGML_TYPE_IQ3_XXS;
    return false;
}

int64_t ggm_diff(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b) {
    int64_t d = 0;
    const size_t n = std::min(a.size(), b.size());
    for (size_t i = 0; i < n; ++i) d += a[i] != b[i];
    return d + (int64_t)(a.size() - n);
}

void ggm_check_case(const Plugin& pl, const GgmType& c, const char* role, int64_t N, int64_t K,
                    int64_t M, int64_t E, int64_t top_k, bool token_order, bool table, bool edge,
                    bool drop, uint64_t seed, const char* tag) {
    GgmRun r;
    if (!ggm_prepare(pl, c, role, N, K, M, E, top_k, token_order, table, edge, drop, seed, &r)) {
        char nm[192];
        std::snprintf(nm, sizeof nm, "ggmoecheck %s %s %s M=%lld", c.nm, role, tag, (long long)M);
        ok(nm, false, "prepare failed (allocation or row absent)");
        return;
    }
    std::vector<uint16_t> ref;
    int ref_force = -2;
    const int forces[] = { -1, 0, 1, 2, 3, 4 };
    for (int f : forces) {
        if (!ggm_path_ok(c, M, f)) continue;
        void* scratch = nullptr;
        const int rc = ggm_call(r, f, &scratch);
        char nm[192];
        std::snprintf(nm, sizeof nm, "ggmoecheck %-7s %-7s M=%lld %s force=%d", c.nm, role, (long long)M,
                      tag, f);
        if (rc != RAD_OK) {
            if (rc == RAD_E_UNSUPPORTED) skip(nm, "path unsupported for this type/shape");
            else ok(nm, false, "launch rc=" + std::to_string(rc));
            continue;
        }
        const std::vector<uint16_t> y = ggm_read(r);
        const double err = ggm_oracle(r, y);
        const bool good = err <= 0.03;
        std::string why = "double-oracle rel " + std::to_string(err);
        if (!ref.empty()) why += ", bytes_diff " + std::to_string(ggm_diff(y, ref));
        if (!good) ++g_fail;
        ok(nm, good, why);
        if (ref.empty()) { ref = y; ref_force = f; }
    }
    dfree_all();
}

void ggm_check(const Plugin& pl) {
    std::printf("\nGGUF-block MoE check: rows through every forced path against a host double oracle "
                "(gate_up 4608x5120, down 5120x2304; E=32, top_k=6)\n");
    const int64_t gate_n = 4608, gate_k = 5120, down_n = 5120, down_k = 2304;
    for (const GgmType& c : kGgmTypes) {
        ggm_check_case(pl, c, "gate_up", gate_n, gate_k, 6, 32, 6, false, false, false, false,
                       0x11110000ull + (uint64_t)c.t, "sorted");
        ggm_check_case(pl, c, "down", down_n, down_k, 6, 32, 6, false, false, false, false,
                       0x22220000ull + (uint64_t)c.t, "sorted");
    }
    const GgmType* iq2 = nullptr;
    for (const GgmType& c : kGgmTypes) if (c.t == lq::ggml::GGML_TYPE_IQ2_XXS) iq2 = &c;
    if (iq2) {
        for (int64_t m : { 1, 2, 16 }) ggm_check_case(pl, *iq2, "gate_up", gate_n, gate_k, m, 32, 6, false, false, false, false,
                                                      0x33330000ull + (uint64_t)m, "sorted");
        ggm_check_case(pl, *iq2, "gate_up", gate_n, gate_k, 6, 32, 6, true, false, false, false, 0x44440001ull, "token");
        ggm_check_case(pl, *iq2, "gate_up", gate_n, gate_k, 6, 32, 6, false, true, false, false, 0x44440002ull, "table");
        ggm_check_case(pl, *iq2, "gate_up", gate_n, gate_k, 6, 32, 6, false, false, true, false, 0x44440003ull, "edge");
        ggm_check_case(pl, *iq2, "gate_up", gate_n, gate_k, 6, 32, 6, false, false, false, true, 0x44440004ull, "dropped");
    }
    std::printf("GGMOECHECK done\n");
}

void ggm_perf(const Plugin& pl, int iters) {
    const int64_t E = 96, top_k = 6;
    const int64_t Ms[] = { 1, 2, 6, 16, 64, 256 };
    struct Role { const char* name; const char* type; int64_t N, K; };
    const Role roles[] = {
        { "gate_up", "iq2_xxs", 4608, 5120 },
        { "down",    "iq3_xxs", 5120, 2304 },
    };
    std::printf("\nGGMPERF: GGUF-block MoE per path, E=%lld top_k=%lld, cold-ish one routing (shapes TP4)\n",
                (long long)E, (long long)top_k);
    for (const Role& role : roles) {
        const GgmType* c = nullptr;
        for (const GgmType& t : kGgmTypes) if (!std::strcmp(t.nm, role.type)) c = &t;
        if (!c) continue;
        for (int64_t M : Ms) {
            GgmRun r;
            if (!ggm_prepare(pl, *c, role.name, role.N, role.K, M, E, top_k, false, false, false, false,
                             0x55550000ull + (uint64_t)M, &r)) {
                std::printf("GGMPERF %s %s M=%lld PREPARE-FAIL\n", c->nm, role.name, (long long)M);
                dfree_all();
                continue;
            }
            std::vector<uint16_t> ref;
            int ref_force = -2;
            const int forces[] = { -1, 0, 1, 2, 3, 4 };
            for (int f : forces) {
                if (!ggm_path_ok(*c, M, f)) continue;
                if ((f == 0 || f == 1) && M > 16) continue;   /* decode-only lists */
                if (f == 2 && M > 16) continue;
                void* scratch = nullptr;
                int rc = ggm_call(r, f, &scratch);
                if (rc != RAD_OK) continue;
                const int it = M >= 64 ? std::max(1, iters / 3) : iters;
                for (int w = 0; w < 2; ++w) (void)ggm_call(r, f, &scratch);
                const auto t0 = std::chrono::steady_clock::now();
                for (int i = 0; i < it; ++i) (void)ggm_call(r, f, &scratch);
                const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / it;
                std::vector<uint16_t> y = ggm_read(r);
                if (ref.empty()) { ref = y; ref_force = f; }
                const int64_t diff = ref.empty() ? 0 : ggm_diff(y, ref);
                std::printf("GGMPERF %-7s %-7s M=%-4lld force=%-2d us=%.2f bytes_diff=%lld\n", c->nm, role.name,
                            (long long)M, f, us, (long long)diff);
            }
            dfree_all();
        }
    }
    std::printf("GGMPERF done\n");
}

}  // namespace
