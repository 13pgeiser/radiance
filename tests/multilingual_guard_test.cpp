/* multilingual_guard_test.cpp -- unit & integration tests for the Zero-KL Gated
 * Rank-2 Margin Multilingual Vocab Guard (`core/sample/multilingual_guard.{h,cpp}`). */

#include "rad_test.h"
#include "build/rad_build.h"
#include "device/device.h"
#include "engine.h"
#include "plugin/registry.h"
#include "runtime/ctx.h"
#include "sample/grammar.h"
#include "sample/multilingual_guard.h"
#include "sample/sampler.h"
#include "sample/vocab_view.h"
#include "util/simd.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <sys/stat.h>
#include <thread>
#include <vector>

namespace {

/* Optional allocation counter for proving zero hot-path heap allocations. */
static std::atomic<int>    g_track_alloc{ 0 };
static std::atomic<size_t> g_alloc_count{ 0 };

struct NoAllocScope {
    NoAllocScope() {
        g_alloc_count.store(0, std::memory_order_relaxed);
        g_track_alloc.fetch_add(1, std::memory_order_acq_rel);
    }
    ~NoAllocScope() {
        g_track_alloc.fetch_sub(1, std::memory_order_acq_rel);
    }
    size_t count() const { return g_alloc_count.load(std::memory_order_acquire); }
};

} /* anonymous namespace */

/* Complete ASan-safe global operator new/delete replacement set (matching tests/sched_test.cpp). */
#if defined(__GNUC__) && !defined(__clang__)
#  pragma GCC diagnostic ignored "-Wmismatched-new-delete"
#endif

void* operator new(std::size_t n) {
    if (g_track_alloc.load(std::memory_order_acquire) > 0)
        g_alloc_count.fetch_add(1, std::memory_order_relaxed);
    void* p = std::malloc(n ? n : 1);
    if (!p) throw std::bad_alloc();
    return p;
}
void* operator new[](std::size_t n) { return operator new(n); }
void* operator new(std::size_t n, const std::nothrow_t&) noexcept {
    if (g_track_alloc.load(std::memory_order_acquire) > 0)
        g_alloc_count.fetch_add(1, std::memory_order_relaxed);
    return std::malloc(n ? n : 1);
}
void* operator new[](std::size_t n, const std::nothrow_t& t) noexcept { return operator new(n, t); }
void operator delete(void* p, const std::nothrow_t&) noexcept { std::free(p); }
void operator delete[](void* p, const std::nothrow_t&) noexcept { std::free(p); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
#if defined(__cpp_aligned_new)
void* operator new(std::size_t n, std::align_val_t al) {
    if (g_track_alloc.load(std::memory_order_acquire) > 0)
        g_alloc_count.fetch_add(1, std::memory_order_relaxed);
    const std::size_t a = std::max<std::size_t>((std::size_t)al, sizeof(void*));
    void* p = nullptr;
    if (posix_memalign(&p, a, n ? n : 1) != 0 || !p) throw std::bad_alloc();
    return p;
}
void* operator new[](std::size_t n, std::align_val_t al) { return operator new(n, al); }
void* operator new(std::size_t n, std::align_val_t al, const std::nothrow_t&) noexcept {
    if (g_track_alloc.load(std::memory_order_acquire) > 0)
        g_alloc_count.fetch_add(1, std::memory_order_relaxed);
    const std::size_t a = std::max<std::size_t>((std::size_t)al, sizeof(void*));
    void* p = nullptr;
    return (posix_memalign(&p, a, n ? n : 1) == 0) ? p : nullptr;
}
void* operator new[](std::size_t n, std::align_val_t al, const std::nothrow_t& t) noexcept {
    return operator new(n, al, t);
}
void operator delete(void* p, std::align_val_t) noexcept { std::free(p); }
void operator delete[](void* p, std::align_val_t) noexcept { std::free(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t, const std::nothrow_t&) noexcept { std::free(p); }
void operator delete[](void* p, std::align_val_t, const std::nothrow_t&) noexcept { std::free(p); }
#endif

namespace rad {
namespace {

inline uint16_t f32_to_bf16_bits(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    const uint32_t exp = (u >> 23) & 0xFFu;
    if (exp == 0xFFu) {
        /* Preserve NaN / Inf in BF16. */
        return (uint16_t)((u >> 16) | ((u & 0x007FFFFFu) ? 0x0040u : 0u));
    }
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}

inline uint16_t f32_to_f16_bits(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    const uint16_t sign = (uint16_t)((u >> 16) & 0x8000u);
    const int32_t  exp  = (int32_t)((u >> 23) & 0xFFu) - 127;
    const uint32_t mant = u & 0x007FFFFFu;
    if (exp == 128) return (uint16_t)(sign | 0x7C00u | (mant ? 0x0200u : 0u));
    if (exp > 15)   return (uint16_t)(sign | 0x7C00u);
    if (exp >= -14) {
        return (uint16_t)(sign | ((uint16_t)(exp + 15) << 10) | (uint16_t)(mant >> 13));
    }
    if (exp >= -24) {
        const uint32_t m = (mant | 0x00800000u) >> (uint32_t)(-14 - exp + 13);
        return (uint16_t)(sign | (uint16_t)m);
    }
    return sign;
}

inline void write_u16_le(std::vector<uint8_t>& out, uint16_t v) {
    out.push_back((uint8_t)(v & 0xFFu));
    out.push_back((uint8_t)((v >> 8) & 0xFFu));
}

inline void write_u32_le(std::vector<uint8_t>& out, uint32_t v) {
    out.push_back((uint8_t)(v & 0xFFu));
    out.push_back((uint8_t)((v >> 8) & 0xFFu));
    out.push_back((uint8_t)((v >> 16) & 0xFFu));
    out.push_back((uint8_t)((v >> 24) & 0xFFu));
}

inline void write_f32_le(std::vector<uint8_t>& out, float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    write_u32_le(out, u);
}

/* Build a clean synthetic Q4MG0001 artifact:
 *   K = 3 groups (0 = ko, 1 = ja, 2 = ru)
 *   D = 8 hidden dims (row k of A_proj is unit basis vector e_k)
 *   V = 64 vocab tokens:
 *     - class 0 (tokens 0..15):  Simplified Hanzi (penalized -4.8125 for all groups)
 *     - class 1 (tokens 16..31): Korean Hangul    (0 for ko, -4.8125 for ja/ru)
 *     - class 2 (tokens 32..47): Japanese Kana    (0 for ja, -4.8125 for ko/ru)
 *     - class 3 (tokens 48..55): Russian Cyrillic (0 for ru, -4.8125 for ko/ja)
 *     - class 4 (tokens 56..63): Neutral punct/ws (0 for ALL groups -> NOT true-native!) */
struct SyntheticFixture {
    static constexpr uint32_t K = 3;
    static constexpr uint32_t D = 8;
    static constexpr uint32_t V = 64;
    static constexpr uint32_t U = 5;

    static std::vector<uint8_t> build_bytes(uint32_t version = 1, uint32_t flags = 0,
                                            float tau_on = 0.42f, float tau_off = 0.22f,
                                            float scale_width = 0.25f, float margin_lo = 2.5f,
                                            float margin_hi = 3.5f, float ema_alpha = 0.35f) {
        std::vector<uint8_t> buf;
        buf.reserve(64 + K * D * 2 + V + U * K * 2);
        const char magic[8] = { 'Q', '4', 'M', 'G', '0', '0', '0', '1' };
        buf.insert(buf.end(), magic, magic + 8);
        write_u32_le(buf, version);
        write_u32_le(buf, K);
        write_u32_le(buf, D);
        write_u32_le(buf, V);
        write_u32_le(buf, U);
        write_u32_le(buf, flags);
        write_f32_le(buf, tau_on);
        write_f32_le(buf, tau_off);
        write_f32_le(buf, scale_width);
        write_f32_le(buf, margin_lo);
        write_f32_le(buf, margin_hi);
        write_f32_le(buf, ema_alpha);
        for (int i = 0; i < 8; ++i) buf.push_back(0);
        CHECK_EQ(buf.size(), (size_t)64);

        /* A_proj [K, D]: row k = e_k */
        for (uint32_t k = 0; k < K; ++k) {
            for (uint32_t d = 0; d < D; ++d) {
                write_u16_le(buf, f32_to_bf16_bits(k == d ? 1.0f : 0.0f));
            }
        }

        /* token_class [V] */
        for (uint32_t t = 0; t < V; ++t) {
            uint8_t cls = 4;
            if (t < 16)      cls = 0; /* Hanzi */
            else if (t < 32) cls = 1; /* Korean */
            else if (t < 48) cls = 2; /* Japanese */
            else if (t < 56) cls = 3; /* Russian */
            else             cls = 4; /* Neutral */
            buf.push_back(cls);
        }

        /* class_lut [U, K] */
        const float lut[U][K] = {
            { -4.8125f, -4.8125f, -4.8125f }, /* 0: Hanzi */
            {  0.0f,    -4.8125f, -4.8125f }, /* 1: Korean */
            { -4.8125f,  0.0f,    -4.8125f }, /* 2: Japanese */
            { -4.8125f, -4.8125f,  0.0f    }, /* 3: Russian */
            {  0.0f,     0.0f,     0.0f    }, /* 4: Neutral */
        };
        for (uint32_t c = 0; c < U; ++c) {
            for (uint32_t k = 0; k < K; ++k) {
                write_u16_le(buf, f32_to_bf16_bits(lut[c][k]));
            }
        }
        return buf;
    }

    static std::vector<uint8_t> build_custom_shape(uint32_t K_c, uint32_t D_c) {
        std::vector<uint8_t> buf;
        const uint32_t V_c = 16, U_c = 2;
        const char magic[8] = { 'Q', '4', 'M', 'G', '0', '0', '0', '1' };
        buf.insert(buf.end(), magic, magic + 8);
        write_u32_le(buf, 1);
        write_u32_le(buf, K_c);
        write_u32_le(buf, D_c);
        write_u32_le(buf, V_c);
        write_u32_le(buf, U_c);
        write_u32_le(buf, 0);
        write_f32_le(buf, 0.42f);
        write_f32_le(buf, 0.22f);
        write_f32_le(buf, 0.25f);
        write_f32_le(buf, 2.5f);
        write_f32_le(buf, 3.5f);
        write_f32_le(buf, 0.35f);
        for (int i = 0; i < 8; ++i) buf.push_back(0);
        for (uint32_t k = 0; k < K_c; ++k) {
            for (uint32_t d = 0; d < D_c; ++d) {
                const float v = ((float)((k * 17u + d * 13u) % 29u) - 14.0f) * 0.0625f;
                write_u16_le(buf, f32_to_bf16_bits(v));
            }
        }
        for (uint32_t t = 0; t < V_c; ++t) buf.push_back((uint8_t)(t & 1u));
        for (uint32_t c = 0; c < U_c; ++c) {
            for (uint32_t k = 0; k < K_c; ++k) {
                write_u16_le(buf, f32_to_bf16_bits(c == 0 ? -4.0f : 0.0f));
            }
        }
        return buf;
    }
};

static bool file_exists(const char* p) {
    struct stat st{};
    return p && *p && ::stat(p, &st) == 0 && S_ISREG(st.st_mode);
}

static bool write_file_bytes(const std::string& path, const std::vector<uint8_t>& data) {
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return false;
    const size_t nw = data.empty() ? 0 : std::fwrite(data.data(), 1, data.size(), f);
    std::fclose(f);
    return nw == data.size();
}

/* ------------------------------------------------------------------ 1. Validation & Disk Load */

TEST(binary_loader_rejects_corrupted_truncated_and_nan_artifacts) {
    const std::vector<uint8_t> good =
        SyntheticFixture::build_bytes(1, 0, 0.43f, 0.21f, 0.27f, 2.4f, 3.6f, 0.37f);
    MultilingualGuard g;
    std::string why;
    CHECK_EQ(g.load_memory(good.data(), good.size(), "good", &why), RAD_OK);
    CHECK(g.loaded());
    CHECK_EQ(g.n_groups(), 3);
    CHECK_EQ(g.d_model(), 8);
    CHECK_EQ(g.n_vocab(), 64);
    CHECK_EQ(g.n_classes(), 5);
    CHECK(!g.is_true_native_class(4)); /* Neutral class excluded */
    CHECK(g.is_true_native_class(1));
    CHECK(g.is_non_ascii_script_class(0));

    /* Verify header_config() preserves all 6 calibrated header hyperparameters verbatim. */
    const MultilingualGuardConfig hcfg = g.header_config();
    CHECK_NEAR(hcfg.tau_on,      0.43f, 1e-6f);
    CHECK_NEAR(hcfg.tau_off,     0.21f, 1e-6f);
    CHECK_NEAR(hcfg.scale_width, 0.27f, 1e-6f);
    CHECK_NEAR(hcfg.margin_lo,   2.4f,  1e-6f);
    CHECK_NEAR(hcfg.margin_hi,   3.6f,  1e-6f);
    CHECK_NEAR(hcfg.ema_alpha,   0.37f, 1e-6f);
    CHECK_EQ(hcfg.native_prob_min, 0.0f); /* Default OFF (matches proven guard_core.py) */

    /* Self-contained disk load() test using radtest::tmpdir(). */
    {
        const std::string dir = radtest::tmpdir();
        const std::string ok_path = radtest::tmp_path("mguard_valid.bin");
        const std::string tr_path = radtest::tmp_path("mguard_trunc.bin");
        CHECK(write_file_bytes(ok_path, good));
        auto trunc = good;
        trunc.pop_back();
        CHECK(write_file_bytes(tr_path, trunc));

        MultilingualGuard gd;
        CHECK_EQ(gd.load(ok_path, &why), RAD_OK);
        CHECK(gd.loaded());
        CHECK_EQ(gd.file_bytes(), good.size());
        CHECK_NEAR(gd.header_config().tau_on, 0.43f, 1e-6f);

        CHECK_EQ(gd.load(tr_path, &why), (int)RAD_E_FORMAT);
        CHECK(!gd.loaded());
        CHECK_EQ(gd.load(dir, &why), (int)RAD_E_INVAL);
        CHECK_EQ(gd.load(dir + "/missing.bin", &why), (int)RAD_E_IO);
    }

    /* Bad magic, version, flags, non-zero pad bytes */
    {
        auto b = good;
        b[0] = 'X';
        CHECK_EQ(g.load_memory(b.data(), b.size(), "bad_magic", &why), (int)RAD_E_FORMAT);
        CHECK(!g.loaded());
    }
    {
        auto b = SyntheticFixture::build_bytes(/*version=*/2);
        CHECK_EQ(g.load_memory(b.data(), b.size(), "bad_ver", &why), (int)RAD_E_FORMAT);
    }
    {
        auto b = SyntheticFixture::build_bytes(/*version=*/1, /*flags=*/1);
        CHECK_EQ(g.load_memory(b.data(), b.size(), "bad_flags", &why), (int)RAD_E_FORMAT);
    }
    {
        auto b = good;
        b[60] = 0x01; /* non-zero reserved pad byte */
        CHECK_EQ(g.load_memory(b.data(), b.size(), "bad_pad", &why), (int)RAD_E_FORMAT);
    }
    /* Truncated header, truncated payload, trailing garbage */
    CHECK_EQ(g.load_memory(good.data(), 32, "trunc_hdr", &why), (int)RAD_E_FORMAT);
    CHECK_EQ(g.load_memory(good.data(), good.size() - 1, "trunc_pay", &why), (int)RAD_E_FORMAT);
    {
        auto b = good;
        b.push_back(0);
        CHECK_EQ(g.load_memory(b.data(), b.size(), "extra_byte", &why), (int)RAD_E_FORMAT);
    }
    /* Invalid header floats */
    {
        auto b = SyntheticFixture::build_bytes(1, 0, std::nanf(""), 0.22f, 0.25f);
        CHECK_EQ(g.load_memory(b.data(), b.size(), "nan_hdr", &why), (int)RAD_E_FORMAT);
    }
    {
        auto b = SyntheticFixture::build_bytes(1, 0, 0.20f, 0.30f, 0.25f);
        CHECK_EQ(g.load_memory(b.data(), b.size(), "bad_tau", &why), (int)RAD_E_FORMAT);
    }
    {
        auto b = SyntheticFixture::build_bytes(1, 0, 0.42f, 0.22f, 0.0f);
        CHECK_EQ(g.load_memory(b.data(), b.size(), "bad_width", &why), (int)RAD_E_FORMAT);
    }
    /* NaN / Inf in A_proj */
    {
        auto b = good;
        const uint16_t qnan = 0x7FC0u;
        b[64] = (uint8_t)(qnan & 0xFFu);
        b[65] = (uint8_t)(qnan >> 8);
        CHECK_EQ(g.load_memory(b.data(), b.size(), "nan_a", &why), (int)RAD_E_FORMAT);
    }
    {
        auto b = good;
        const uint16_t inf = 0x7F80u;
        b[64] = (uint8_t)(inf & 0xFFu);
        b[65] = (uint8_t)(inf >> 8);
        CHECK_EQ(g.load_memory(b.data(), b.size(), "inf_a", &why), (int)RAD_E_FORMAT);
    }
    /* Out-of-bounds token_class (>= n_classes) */
    {
        auto b = good;
        const size_t tc_off = 64 + SyntheticFixture::K * SyntheticFixture::D * 2;
        b[tc_off + 5] = (uint8_t)SyntheticFixture::U;
        CHECK_EQ(g.load_memory(b.data(), b.size(), "oob_tc", &why), (int)RAD_E_FORMAT);
    }
    /* NaN and positive (> 0) entry in class_lut */
    {
        auto b = good;
        const size_t lut_off = 64 + SyntheticFixture::K * SyntheticFixture::D * 2 + SyntheticFixture::V;
        const uint16_t qnan = 0x7FC0u;
        b[lut_off] = (uint8_t)(qnan & 0xFFu);
        b[lut_off + 1] = (uint8_t)(qnan >> 8);
        CHECK_EQ(g.load_memory(b.data(), b.size(), "nan_lut", &why), (int)RAD_E_FORMAT);
    }
    {
        auto b = good;
        const size_t lut_off = 64 + SyntheticFixture::K * SyntheticFixture::D * 2 + SyntheticFixture::V;
        const uint16_t pos = f32_to_bf16_bits(1.0f);
        b[lut_off] = (uint8_t)(pos & 0xFFu);
        b[lut_off + 1] = (uint8_t)(pos >> 8);
        CHECK_EQ(g.load_memory(b.data(), b.size(), "pos_lut", &why), (int)RAD_E_FORMAT);
    }
}

/* ------------------------------------------------------------------ 2. F16 & Cross-ISA Parity */

TEST(projection_f16_and_cross_isa_simd_levels_agree_on_non_aligned_shapes) {
    /* Non-multiple-of-4 K=7 and non-multiple-of-16 D=23 exercises every SIMD & tail loop. */
    const auto bytes = SyntheticFixture::build_custom_shape(7, 23);
    MultilingualGuard g;
    CHECK_EQ(g.load_memory(bytes.data(), bytes.size(), "non_aligned"), RAD_OK);

    /* Include normals, negative zero, and subnormal values in F16. */
    std::vector<float>    h_f32(23, 0.0f);
    std::vector<uint16_t> h_f16(23, 0);
    std::vector<uint16_t> h_bf16(23, 0);
    for (int d = 0; d < 23; ++d) {
        if (d == 0) {
            h_f16[d] = 0x8000u; /* -0.0f */
            h_f32[d] = -0.0f;
        } else if (d == 1) {
            h_f16[d] = 0x0001u; /* smallest positive F16 subnormal: 2^-24 */
            h_f32[d] = std::ldexp(1.0f, -24);
        } else if (d == 2) {
            h_f16[d] = 0x800Au; /* negative F16 subnormal: -10 * 2^-24 */
            h_f32[d] = -std::ldexp(10.0f, -24);
        } else {
            const float v = ((float)((d * 7) % 15) - 7.0f) * 0.125f;
            h_f16[d] = f32_to_f16_bits(v);
            h_f32[d] = v;
        }
        h_bf16[d] = f32_to_bf16_bits(h_f32[d]);
    }

    /* Reference scalar projection. */
    const int orig_lvl = simd::level();
    simd::force_level(simd::kScalar);
    float ref_f32[kMultilingualGuardMaxGroups]{};
    float ref_f16[kMultilingualGuardMaxGroups]{};
    CHECK(g.project_scores(h_f32.data(), ref_f32));
    CHECK(g.project_scores_f16(h_f16.data(), ref_f16));
    for (int k = 0; k < 7; ++k) {
        CHECK_NEAR(ref_f16[k], ref_f32[k], 1e-5f);
    }

    /* Non-finite F16 (NaN / Inf) fails closed cleanly. */
    {
        auto h_nan = h_f16;
        h_nan[3] = 0x7E00u; /* F16 qNaN */
        float sc[kMultilingualGuardMaxGroups]{};
        CHECK(!g.project_scores_f16(h_nan.data(), sc));
    }
    {
        auto h_inf = h_f16;
        h_inf[3] = 0x7C00u; /* F16 +Inf */
        float sc[kMultilingualGuardMaxGroups]{};
        CHECK(!g.project_scores_f16(h_inf.data(), sc));
    }

    /* Force every supported SIMD level (kScalar, kAvx2, kAvx512) and verify parity. */
    for (int lvl : { (int)simd::kScalar, (int)simd::kAvx2, (int)simd::kAvx512 }) {
        simd::force_level(lvl);
        float sc_f32[kMultilingualGuardMaxGroups]{};
        float sc_bf16[kMultilingualGuardMaxGroups]{};
        float sc_f16[kMultilingualGuardMaxGroups]{};
        CHECK(g.project_scores(h_f32.data(), sc_f32));
        CHECK(g.project_scores_bf16(h_bf16.data(), sc_bf16));
        CHECK(g.project_scores_f16(h_f16.data(), sc_f16));
        for (int k = 0; k < 7; ++k) {
            CHECK_NEAR(sc_f32[k], ref_f32[k], 1e-5f);
            CHECK_NEAR(sc_f16[k], ref_f32[k], 1e-5f);
            CHECK_NEAR(sc_bf16[k], ref_f32[k], 1e-3f);
        }
    }
    simd::force_level(orig_lvl);
}

/* ------------------------------------------------------------------ 3. Inactive & Non-Inversion */

TEST(inactive_negative_projection_and_guard1_guard2_produce_exact_zero_delta) {
    const auto bytes = SyntheticFixture::build_bytes();
    MultilingualGuard g;
    CHECK_EQ(g.load_memory(bytes.data(), bytes.size(), "syn"), RAD_OK);
    const MultilingualGuardConfig cfg = g.header_config();

    std::vector<float> base_logits(SyntheticFixture::V, 0.0f);
    base_logits[0]  = 10.0f; /* Hanzi */
    base_logits[16] = 9.0f;  /* Korean */
    base_logits[32] = 8.0f;  /* Japanese */

    /* (a) EN / Code / zh-CN low scores (< tau_on) -> exact 0.0f delta. */
    {
        MultilingualGuardState st;
        auto logits = base_logits;
        const float h_en[8] = { 0.10f, 0.15f, -0.05f, 0, 0, 0, 0, 0 };
        CHECK_EQ(g.apply_to_logits(cfg, st, logits.data(), (int64_t)logits.size(), h_en), 0);
        CHECK(logits == base_logits);
        CHECK_EQ(st.active_group, -1);
    }

    /* (b) Negative sign-inversion proof: strong negative projection (-5.0f) MUST NOT boost Hanzi! */
    {
        MultilingualGuardState st;
        auto logits = base_logits;
        const float h_neg[8] = { -5.0f, -4.0f, -3.0f, 0, 0, 0, 0, 0 };
        int32_t k_act = -99;
        float   gate  = -99.0f;
        g.step_gate(cfg, st, h_neg, &k_act, &gate);
        CHECK_EQ(k_act, -1);
        CHECK_EQ(gate, 0.0f);
        CHECK_EQ(g.apply_to_logits(cfg, st, logits.data(), (int64_t)logits.size(), h_neg), 0);
        CHECK(logits == base_logits);
    }

    /* (c) Non-finite hidden state -> fail-closed, EMA uncorrupted. */
    {
        MultilingualGuardState st;
        auto logits = base_logits;
        const float h_nan[8] = { std::nanf(""), 1.0f, 0, 0, 0, 0, 0, 0 };
        CHECK_EQ(g.apply_to_logits(cfg, st, logits.data(), (int64_t)logits.size(), h_nan), 0);
        CHECK(logits == base_logits);
        CHECK(!st.ema_initialized);
    }

    /* (d) Guard 1: active JSON/GBNF/tool schema auto-zeros even on strong Korean hidden state. */
    {
        MultilingualGuardState st;
        st.set_schema_suspended(true);
        auto logits = base_logits;
        const float h_ko[8] = { 1.0f, 0.0f, 0.0f, 0, 0, 0, 0, 0 };
        CHECK_EQ(g.apply_to_logits(cfg, st, logits.data(), (int64_t)logits.size(), h_ko), 0);
        CHECK(logits == base_logits);
        CHECK_EQ(st.steps_suspended, (uint64_t)1);
    }

    /* (e) Guard 2: code fence (``` split across chunks) and <tool_call>...</tool_call>. */
    {
        MultilingualGuardState st;
        const float h_ko[8] = { 1.0f, 0.0f, 0.0f, 0, 0, 0, 0, 0 };

        st.observe_generated_text("Here is code:\n`");
        CHECK(!st.in_code_fence);
        st.observe_generated_text("``python\nx = 1\n");
        CHECK(st.in_code_fence);
        auto logits = base_logits;
        CHECK_EQ(g.apply_to_logits(cfg, st, logits.data(), (int64_t)logits.size(), h_ko), 0);
        CHECK(logits == base_logits);

        st.observe_generated_text("```\nDone.");
        CHECK(!st.in_code_fence);
        CHECK(g.apply_to_logits(cfg, st, logits.data(), (int64_t)logits.size(), h_ko) > 0);

        st.observe_generated_text("<tool_");
        CHECK(!st.in_tool_call);
        st.observe_generated_text("call>{\"name\":\"f\"}");
        CHECK(st.in_tool_call);
        logits = base_logits;
        CHECK_EQ(g.apply_to_logits(cfg, st, logits.data(), (int64_t)logits.size(), h_ko), 0);
        CHECK(logits == base_logits);

        st.observe_generated_text("</tool_call>");
        CHECK(!st.in_tool_call);
        CHECK(g.apply_to_logits(cfg, st, logits.data(), (int64_t)logits.size(), h_ko) > 0);
    }
}

/* ------------------------------------------------------------------ 4. Rank-2 Margin & Sharding */

TEST(rank2_true_native_margin_suppresses_leaks_and_preserves_intentional_translations) {
    const auto bytes = SyntheticFixture::build_bytes();
    MultilingualGuard g;
    CHECK_EQ(g.load_memory(bytes.data(), bytes.size(), "syn"), RAD_OK);
    const MultilingualGuardConfig cfg = g.header_config(); /* native_prob_min == 0.0f by default */
    const float h_ko[8] = { 1.0f, 0.0f, 0.0f, 0, 0, 0, 0, 0 };

    /* (a) Leaking Hanzi top-1 (10.0) with competitive Korean rank-2 (8.5, gap = 1.5 <= 2.5):
     * MUST suppress Hanzi by -4.8125 so Korean token 16 wins! */
    {
        MultilingualGuardState st;
        std::vector<float> logits(SyntheticFixture::V, -20.0f);
        logits[0]  = 10.0f; /* Hanzi leak */
        logits[16] = 8.5f;  /* Korean native rank-2 */
        logits[56] = 9.5f;  /* Neutral punctuation */
        const int32_t mod = g.apply_to_logits(cfg, st, logits.data(), (int64_t)logits.size(), h_ko);
        CHECK(mod >= 1);
        CHECK_NEAR(logits[0], 10.0f - 4.8125f, 1e-4f);
        CHECK_EQ(logits[16], 8.5f);
        CHECK_EQ(logits[56], 9.5f);
        CHECK_EQ(st.top1_flips, (uint64_t)1);
    }

    /* (b) Intentional Hanzi translation: Hanzi top-1 (10.0) vs cluster of 4 Korean tokens at 6.0
     * (gap = 4.0 >= margin_hi=3.5). With default native_prob_min=0.0f -> MUST ABSTAIN! */
    {
        MultilingualGuardState st;
        const int32_t ids[6]  = { 0, 16, 17, 18, 19, 56 };
        float         vals[6] = { 10.0f, 6.0f, 6.0f, 6.0f, 6.0f, 9.5f };
        CHECK_EQ(g.apply_to_candidates(cfg, st, 0, 1.0f, ids, vals, 6), 0);
        CHECK_EQ(vals[0], 10.0f);
        CHECK_EQ(st.steps_margin_abstained, (uint64_t)1);
    }

    /* (c) Opt-in native_prob_min=0.05f triggers when cluster probability mass >= 5%. */
    {
        MultilingualGuardConfig prob_cfg = cfg;
        prob_cfg.native_prob_min = 0.05f;
        MultilingualGuardState st;
        const int32_t ids[5]  = { 0, 16, 17, 18, 19 };
        float         vals[5] = { 10.0f, 6.4f, 6.4f, 6.4f, 6.4f }; /* P_native ~= 0.098 >= 0.05 */
        CHECK_EQ(g.apply_to_candidates(prob_cfg, st, 0, 1.0f, ids, vals, 5), 1);
        CHECK_NEAR(vals[0], 10.0f - 4.8125f, 1e-4f);
    }

    /* (d) Intentional foreign token with ONLY neutral punctuation in top-K -> MUST ABSTAIN! */
    {
        MultilingualGuardState st;
        const int32_t ids[3]  = { 0, 56, 57 };
        float         vals[3] = { 10.0f, 9.8f, 9.5f };
        CHECK_EQ(g.apply_to_candidates(cfg, st, 0, 1.0f, ids, vals, 3), 0);
        CHECK_EQ(vals[0], 10.0f);
        CHECK_EQ(st.steps_margin_abstained, (uint64_t)1);
    }

    /* (e) Smooth linear taper in (margin_lo=2.5, margin_hi=3.5) and logit_scale != 1.0f! */
    {
        MultilingualGuardState st;
        const int32_t ids[2]  = { 0, 16 };
        /* Scaled logits at temp = 0.5 (raw_z = val * 0.5): raw 10.0 vs 7.0 -> gap = 3.0 -> w = 0.5.
         * Delta in scaled space = (0.5 * -4.8125) / 0.5 = -4.8125! */
        float vals[2] = { 20.0f, 14.0f };
        CHECK_EQ(g.apply_to_candidates(cfg, st, 0, 1.0f, ids, vals, 2, /*logit_scale=*/0.5f), 1);
        CHECK_NEAR(vals[0], 20.0f - 4.8125f, 1e-4f);
        CHECK_EQ(vals[1], 14.0f);

        /* At temp = 2.0 (raw_z = val * 2.0): raw 10.0 vs 8.0 -> gap = 2.0 <= 2.5 -> w = 1.0.
         * Delta in scaled space = -4.8125 / 2.0 = -2.40625! */
        float vals2[2] = { 5.0f, 4.0f };
        CHECK_EQ(g.apply_to_candidates(cfg, st, 0, 1.0f, ids, vals2, 2, /*logit_scale=*/2.0f), 1);
        CHECK_NEAR(vals2[0], 5.0f - 4.8125f / 2.0f, 1e-4f);
    }

    /* (f) Vocab-sharded compute_sparse_biases: global top-K has Hanzi 0 (shard 0), Korean 16
     * (shard 0), and Japanese 34 (shard 1). Each shard receives ONLY its own local columns! */
    {
        const int32_t ids[3]  = { 0, 16, 34 };
        const float   vals[3] = { 10.0f, 8.5f, 8.0f }; /* gap = 1.5 <= 2.5 -> both 0 & 34 penalized */
        MultilingualGuardState st0, st1;
        std::vector<int32_t> p0, p1;
        std::vector<float>   v0, v1;
        /* Rank 0 owns [0, 32), Rank 1 owns [32, 64). */
        CHECK_EQ(g.compute_sparse_biases(cfg, st0, 0, 1.0f, ids, vals, 3, /*row=*/1,
                                         0, 32, &p0, &v0), 2);
        CHECK_EQ(g.compute_sparse_biases(cfg, st1, 0, 1.0f, ids, vals, 3, /*row=*/1,
                                         32, 64, &p1, &v1), 2);
        CHECK_EQ(v0.size(), (size_t)1);
        CHECK_EQ(p0[0], 1);  CHECK_EQ(p0[1], 0); /* local col 0 on shard 0 */
        CHECK_NEAR(v0[0], -4.8125f, 1e-4f);

        CHECK_EQ(v1.size(), (size_t)1);
        CHECK_EQ(p1[0], 1);  CHECK_EQ(p1[1], 2); /* global 34 - vocab_off 32 = local col 2 */
        CHECK_NEAR(v1[0], -4.8125f, 1e-4f);
    }

    /* (g) Prompt-script relaxation: prompt in Korean (3 tokens) quoting 1 Russian token relaxes
     * Russian class 3 while still suppressing unquoted Hanzi class 0! */
    {
        MultilingualGuardConfig pr_cfg = cfg;
        pr_cfg.enable_prompt_relax = true;
        MultilingualGuardState st;
        const int32_t prompt[4] = { 16, 17, 18, 48 }; /* 3x ko (cls 1), 1x ru (cls 3) */
        st.init_prompt_relax(g, prompt, 4);
        CHECK(!st.is_prompt_relaxed(1));
        CHECK(st.is_prompt_relaxed(3));
        CHECK(!st.is_prompt_relaxed(0));

        const int32_t ids[3]  = { 16, 48, 0 };
        float         vals[3] = { 10.0f, 9.0f, 8.5f };
        CHECK_EQ(g.apply_to_candidates(pr_cfg, st, 0, 1.0f, ids, vals, 3), 1);
        CHECK_EQ(vals[0], 10.0f);
        CHECK_EQ(vals[1], 9.0f);
        CHECK_NEAR(vals[2], 8.5f - 4.8125f, 1e-4f);
    }
}

/* ------------------------------------------------------------------ 5. Hysteresis & Zero-Alloc */

TEST(hysteresis_latch_switch_and_zero_hotpath_allocations) {
    const auto bytes = SyntheticFixture::build_bytes(1, 0, 0.42f, 0.22f, 0.25f, 2.5f, 3.5f, 0.50f);
    MultilingualGuard g;
    CHECK_EQ(g.load_memory(bytes.data(), bytes.size(), "syn"), RAD_OK);
    const MultilingualGuardConfig cfg = g.header_config(); /* tau_on=0.42, tau_off=0.22, width=0.25, ema=0.50 */

    MultilingualGuardState st;
    int32_t k_act = -1;
    float   gate  = 0.0f;

    /* Step 1: below tau_on (0.35 < 0.42) -> inactive. */
    const float h1[8] = { 0.35f, 0, 0, 0, 0, 0, 0, 0 };
    g.step_gate(cfg, st, h1, &k_act, &gate);
    CHECK_EQ(k_act, -1);
    CHECK_EQ(gate, 0.0f);

    /* Step 2: push EMA above tau_on: 0.5*0.35 + 0.5*0.65 = 0.50 >= 0.42 -> latches group 0! */
    const float h2[8] = { 0.65f, 0, 0, 0, 0, 0, 0, 0 };
    g.step_gate(cfg, st, h2, &k_act, &gate);
    CHECK_EQ(k_act, 0);
    CHECK_NEAR(gate, 1.0f, 1e-5f);

    /* Step 3 (switch_hysteresis block): challenger group 1 reaches EMA=0.55 vs cur=0.50 (margin
     * 0.05 <= switch_hysteresis=0.10) -> MUST STAY on group 0! */
    const float h_weak_ch[8] = { 0.50f, 1.10f, 0, 0, 0, 0, 0, 0 };
    g.step_gate(cfg, st, h_weak_ch, &k_act, &gate);
    CHECK_EQ(k_act, 0);

    /* Step 4 (switch_hysteresis switch): challenger group 1 reaches EMA=0.775 vs cur=0.45
     * (margin 0.325 > 0.10 and >= tau_on) -> MUST SWITCH to group 1! */
    const float h_strong_ch[8] = { 0.40f, 1.00f, 0, 0, 0, 0, 0, 0 };
    g.step_gate(cfg, st, h_strong_ch, &k_act, &gate);
    CHECK_EQ(k_act, 1);
    CHECK_NEAR(gate, 1.0f, 1e-5f);

    /* Step 5: dip group 1 to 0.3875 >= tau_off (0.22) -> stays latched on group 1! */
    const float h_dip[8] = { 0.0f, 0.0f, 0, 0, 0, 0, 0, 0 };
    g.step_gate(cfg, st, h_dip, &k_act, &gate);
    CHECK_EQ(k_act, 1);
    CHECK_NEAR(gate, (0.3875f - 0.22f) / 0.25f, 1e-4f);

    /* Step 6: drop group 1 to 0.19375 < tau_off (0.22) -> unlatches! */
    g.step_gate(cfg, st, h_dip, &k_act, &gate);
    CHECK_EQ(k_act, -1);
    CHECK_EQ(gate, 0.0f);

    /* Hot-path zero heap allocations verification! */
    std::vector<float> logits(SyntheticFixture::V, 0.0f);
    logits[0]  = 10.0f;
    logits[16] = 9.0f;
    std::vector<int32_t> pairs;
    std::vector<float>   vals;
    pairs.reserve(128);
    vals.reserve(64);
    const int32_t cids[2] = { 0, 16 };
    float         cvals[2] = { 10.0f, 9.0f };
    uint16_t      h_bf16[8];
    uint16_t      h_f16[8];
    for (int i = 0; i < 8; ++i) {
        h_bf16[i] = f32_to_bf16_bits(h2[i]);
        h_f16[i]  = f32_to_f16_bits(h2[i]);
    }

    {
        NoAllocScope guard_alloc;
        for (int it = 0; it < 32; ++it) {
            logits[0] = 10.0f;
            logits[16] = 9.0f;
            cvals[0] = 10.0f;
            cvals[1] = 9.0f;
            pairs.clear();
            vals.clear();
            float scores[kMultilingualGuardMaxGroups];
            st.observe_generated_text("hello");
            g.project_scores_f16(h_f16, scores);
            g.step_gate(cfg, st, h2, &k_act, &gate);
            g.step_gate_bf16(cfg, st, h_bf16, &k_act, &gate);
            g.apply_to_logits(cfg, st, logits.data(), (int64_t)logits.size(), h2);
            g.apply_to_candidates(cfg, st, 0, 1.0f, cids, cvals, 2);
            g.compute_sparse_biases(cfg, st, 0, 1.0f, cids, cvals, 2, 0, 0, 64, &pairs, &vals);
        }
        CHECK_EQ(guard_alloc.count(), (size_t)0);
    }
}

/* ------------------------------------------------------------------ 6. Real Qwen4 Artifact */

TEST(real_qwen4_multilingual_guard_v1_artifact_loads_and_executes_fast) {
    const char* path = std::getenv("RAD_TEST_MGUARD_BIN");
    if (!path || !*path || !file_exists(path)) {
        RAD_INFO("skipping optional real artifact check (RAD_TEST_MGUARD_BIN unset)");
        return;
    }

    MultilingualGuard g;
    std::string why;
    CHECK_EQ(g.load(path, &why), RAD_OK);
    CHECK(g.loaded());
    CHECK_EQ(g.version(), 1u);
    CHECK_EQ(g.n_groups(), 29);
    CHECK_EQ(g.d_model(), 2048);
    CHECK_EQ(g.n_vocab(), 248320);
    CHECK_EQ(g.n_classes(), 41);
    CHECK_EQ(g.file_bytes(), (size_t)369546);

    /* Verify BF16 and F32 projections agree on a vector aligned with group 15 (ko). */
    double norm2 = 0.0;
    for (int32_t d = 0; d < g.d_model(); ++d) {
        const double a = (double)g.a_proj()[15u * (size_t)g.d_model() + (size_t)d];
        norm2 += a * a;
    }
    CHECK(norm2 > 0.0);
    const float scale = (float)(0.85 / norm2);
    std::vector<uint16_t> h_bf16((size_t)g.d_model());
    std::vector<float>    h_f32((size_t)g.d_model());
    for (int32_t d = 0; d < g.d_model(); ++d) {
        const float v = g.a_proj()[15u * (size_t)g.d_model() + (size_t)d] * scale;
        h_bf16[(size_t)d] = f32_to_bf16_bits(v);
        uint32_t bits = (uint32_t)h_bf16[(size_t)d] << 16;
        std::memcpy(&h_f32[(size_t)d], &bits, 4);
    }
    float s_f32[kMultilingualGuardMaxGroups]{};
    float s_bf16[kMultilingualGuardMaxGroups]{};
    CHECK(g.project_scores(h_f32.data(), s_f32));
    CHECK(g.project_scores_bf16(h_bf16.data(), s_bf16));
    for (int32_t k = 0; k < g.n_groups(); ++k) {
        CHECK_NEAR(s_f32[k], s_bf16[k], 1e-4f);
    }
    CHECK(s_f32[15] > 0.5f);

    const MultilingualGuardConfig cfg = g.header_config();
    MultilingualGuardState st;
    int32_t k_act = -1;
    float   gate  = 0.0f;
    const auto t0 = std::chrono::steady_clock::now();
    {
        NoAllocScope guard_alloc;
        for (int i = 0; i < 1000; ++i) {
            g.step_gate_bf16(cfg, st, h_bf16.data(), &k_act, &gate);
        }
        CHECK_EQ(guard_alloc.count(), (size_t)0);
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / 1000.0;
    CHECK_EQ(k_act, 15);
    CHECK(gate > 0.0f);
    RAD_INFO("qwen4_multilingual_guard_v1.bin: step_gate_bf16 avg = %.2f us/step (K=29, D=2048)", us);
}

/* ------------------------------------------------------------------ 7. Builder & Sampler E2E */

TEST(builder_keep_logits_hidden_is_opt_in_and_plan_level_consistent) {
    Registry reg;
    if (reg.load_plugin(home() + "/kernels/libref.so", 0) < 0)
        ARTIFACT_MISSING(home() + "/kernels/libref.so");

    auto run_build = [&](bool keep_hidden, const Program* ref, int64_t max_tok) {
        RadModelMeta meta{};
        meta.arch_id = "mg_builder_test";
        meta.name    = "mg_builder_test";
        meta.n_vocab = SyntheticFixture::V;
        meta.n_embd  = SyntheticFixture::D;
        RadBuildCtx bc{};
        bc.rank = 0; bc.world_size = 1; bc.max_seqs = 2; bc.max_tok = max_tok; bc.max_ctx = 64;
        bc.shape_probe = (ref != nullptr) ? 1 : 0;
        bc.scope = "";
        Builder b(reg, meta, bc);
        if (ref) b.set_reference(ref);
        b.set_keep_logits_hidden(keep_hidden);

        RadBufDecl hd{};
        hd.dtype = RAD_BF16; hd.rank = 2; hd.shape[0] = 2; hd.shape[1] = SyntheticFixture::D;
        hd.kind = RAD_BUF_TRANSIENT; hd.domain = RAD_DOMAIN_DEVICE;
        const rad_buf b_hout = rad_decl_buffer(&b, "hout", &hd);
        CHECK(b_hout != RAD_NULL_HANDLE);

        RadBufDecl ld{};
        ld.dtype = RAD_F32; ld.rank = 2; ld.shape[0] = 2; ld.shape[1] = SyntheticFixture::V;
        ld.kind = RAD_BUF_TRANSIENT; ld.domain = RAD_DOMAIN_DEVICE;
        const rad_buf b_logits = rad_decl_buffer(&b, "logits", &ld);
        CHECK(b_logits != RAD_NULL_HANDLE);
        CHECK_EQ(rad_declare_logits(&b, b_logits), RAD_OK);

        RadWeightDecl wd{};
        wd.dtype = RAD_BF16; wd.rank = 2; wd.shape[0] = SyntheticFixture::V;
        wd.shape[1] = SyntheticFixture::D; wd.access = RAD_ACCESS_VOCAB;
        const rad_weight w_head = rad_decl_weight(&b, "output.weight", &wd);
        CHECK(w_head != RAD_NULL_HANDLE);

        RadParam lp[] = {
            { "M", RAD_P_RANGE, 1, 2, nullptr },
            { "n_vocab", RAD_P_INT, (long long)SyntheticFixture::V, 0, nullptr },
            { "n_embd", RAD_P_INT, (long long)SyntheticFixture::D, 0, nullptr },
            { "dtype", RAD_P_STR, 0, 0, "bf16" },
        };
        const rad_op op_lg = rad_decl_op(&b, "logits_gemm", lp, 4, &w_head, 1);
        CHECK(op_lg != RAD_NULL_HANDLE);
        CHECK_EQ(rad_op_reads(&b, op_lg, &b_hout, 1), RAD_OK);
        CHECK_EQ(rad_op_writes(&b, op_lg, &b_logits, 1), RAD_OK);

        SamplerConfig sc{};
        sc.n_vocab = SyntheticFixture::V;
        sc.n_vocab_local = SyntheticFixture::V;
        sc.max_seqs = 2;
        sc.max_tok = 4;
        sc.max_candidates = 32;
        sc.multilingual_guard = keep_hidden;
        sc.multilingual_guard_top_k = 16;
        Sampler smp;
        CHECK_EQ(smp.declare(&b, sc), RAD_OK);
        CHECK_EQ(b.finish(), RAD_OK);
        return std::make_pair(std::move(b.program()), b_hout);
    };

    auto [prog_off, hout_off] = run_build(false, nullptr, 4);
    CHECK_EQ(prog_off.logits_hidden_buf, (rad_buf)RAD_NULL_HANDLE);
    const int32_t last_op_off = (int32_t)prog_off.ops.size() - 1;
    CHECK(prog_off.buffers[hout_off].last_use < last_op_off);

    auto [prog_on, hout_on] = run_build(true, nullptr, 4);
    CHECK_EQ(prog_on.logits_hidden_buf, hout_on);
    const int32_t last_op_on = (int32_t)prog_on.ops.size() - 1;
    CHECK_EQ(prog_on.buffers[hout_on].last_use, last_op_on);

    /* Verify sizing probe (plan_level / set_reference) matches buffer list and liveness. */
    auto [prog_probe, hout_probe] = run_build(true, &prog_on, 2);
    CHECK_EQ(prog_probe.buffers.size(), prog_on.buffers.size());
    CHECK_EQ(prog_probe.logits_hidden_buf, hout_probe);
    CHECK_EQ(prog_probe.buffers[hout_probe].last_use, (int32_t)prog_probe.ops.size() - 1);
}

TEST(sampler_probe_raw_topk_and_mguard_logit_bias_flip_leaking_hanzi_on_libref) {
    const auto bytes = SyntheticFixture::build_bytes();
    MultilingualGuard g;
    CHECK_EQ(g.load_memory(bytes.data(), bytes.size(), "syn"), RAD_OK);
    const MultilingualGuardConfig mcfg = g.header_config();

    Registry reg;
    if (reg.load_plugin(home() + "/kernels/libref.so", 0) < 0)
        ARTIFACT_MISSING(home() + "/kernels/libref.so");

    RadModelMeta meta{};
    meta.arch_id = "mguard_sampler_test";
    meta.name    = "mguard_sampler_test";
    meta.n_vocab = SyntheticFixture::V;
    meta.n_embd  = SyntheticFixture::D;
    RadBuildCtx bctx{};
    bctx.rank = 0;
    bctx.world_size = 1;
    bctx.max_tok = 4;
    bctx.max_seqs = 2;
    bctx.max_ctx = 64;
    bctx.scope = "";

    Builder b(reg, meta, bctx);
    RadBufDecl ld{};
    ld.dtype = RAD_F32; ld.rank = 2; ld.shape[0] = 2; ld.shape[1] = SyntheticFixture::V;
    ld.kind = RAD_BUF_PERSIST; ld.domain = RAD_DOMAIN_DEVICE;
    const rad_buf b_logits = rad_decl_buffer(&b, "logits", &ld);
    CHECK(b_logits != RAD_NULL_HANDLE);
    CHECK_EQ(rad_declare_logits(&b, b_logits), RAD_OK);

    RadBufDecl td{};
    td.dtype = RAD_I32; td.rank = 2; td.shape[0] = 2; td.shape[1] = 1;
    td.kind = RAD_BUF_PERSIST; td.domain = RAD_DOMAIN_DEVICE;
    const rad_buf b_tok = rad_decl_buffer(&b, "tokens", &td);
    CHECK(b_tok != RAD_NULL_HANDLE);

    SamplerConfig sc{};
    sc.n_vocab = SyntheticFixture::V;
    sc.n_vocab_local = SyntheticFixture::V;
    sc.max_seqs = 2;
    sc.max_tok = 4;
    sc.max_hist = 64;
    sc.max_candidates = 12; /* deliberately smaller than top_k=64 to test mguard_k() clamping! */
    sc.multilingual_guard = true;
    sc.multilingual_guard_top_k = 64;

    Sampler smp;
    CHECK_EQ(smp.declare(&b, sc), RAD_OK);
    CHECK_EQ(b.finish(), RAD_OK);
    CHECK(smp.has_mguard_probe());
    CHECK_EQ(smp.mguard_k(), (int64_t)12);

    Program prog = std::move(b.program());
    Ctx ctx;
    CtxDesc cd{};
    cd.program = &prog;
    cd.record_passes = false;
    CHECK_EQ(ctx.init(cd), RAD_OK);
    for (size_t i = 1; i < prog.ops.size(); ++i)
        CHECK_EQ(ctx.set_op_domain((rad_op)i, RAD_DOMAIN_HOST), RAD_OK);

    Request r0, r1;
    r0.id = 1; r0.sp.temp = 0.0f;
    r1.id = 2; r1.sp.temp = 0.0f;
    std::string err;
    CHECK_EQ(smp.begin_request(r0.id, r0.sp, &err), RAD_OK);
    CHECK_EQ(smp.begin_request(r1.id, r1.sp, &err), RAD_OK);
    std::vector<Request*> reqs = { &r0, &r1 };
    CHECK_EQ(smp.build_step(reqs, 1), RAD_OK);

    float* lp = static_cast<float*>(ctx.buf_ptr(b_logits));
    CHECK(lp != nullptr);
    for (int i = 0; i < 2 * (int)SyntheticFixture::V; ++i) lp[i] = -10.0f;
    lp[0]  = 10.0f;
    lp[16] = 8.5f;
    lp[SyntheticFixture::V + 0]  = 10.0f;
    lp[SyntheticFixture::V + 16] = 8.5f;

    const int32_t k = (int32_t)smp.mguard_k();
    const uint8_t active[2] = { 1, 0 };
    std::vector<int32_t> cids((size_t)(2 * k), -1);
    std::vector<float>   cvals((size_t)(2 * k), -INFINITY);
    CHECK_EQ(smp.probe_raw_topk(&ctx, b_logits, 2, active, k, cids.data(), cvals.data()), RAD_OK);
    CHECK_EQ(cids[0], 0);
    CHECK_EQ(cids[1], 16);

    MultilingualGuardState st0;
    std::vector<int32_t> pairs;
    std::vector<float>   vals;
    CHECK(g.compute_sparse_biases(mcfg, st0, /*k_act=*/0, /*g=*/1.0f,
                                  cids.data(), cvals.data(), k, /*row=*/0,
                                  0, SyntheticFixture::V, &pairs, &vals) >= 1);
    for (size_t j = 0; j < vals.size(); ++j) {
        const int32_t row = pairs[2 * j];
        const int32_t col = pairs[2 * j + 1];
        float& cur = lp[(size_t)row * (size_t)SyntheticFixture::V + (size_t)col];
        if (std::isfinite(cur) && std::isfinite(vals[j])) cur += vals[j];
    }

    CHECK_EQ(smp.run(&ctx, b_logits, b_tok), RAD_OK);
    CHECK_EQ(rad_stream_sync(ctx.stream()), RAD_OK);

    const int32_t* toks = static_cast<const int32_t*>(ctx.buf_ptr(b_tok));
    CHECK(toks != nullptr);
    CHECK_EQ(toks[0], 16); /* Row 0 flipped cleanly from Hanzi 0 -> Korean 16! */
    CHECK_EQ(toks[1], 0);  /* Row 1 untouched (inactive -> kept 0)! */

    ctx.shutdown();
}

TEST(vocab_parallel_two_rank_probe_raw_topk_and_cross_shard_margin_flip) {
    const auto bytes = SyntheticFixture::build_bytes();
    MultilingualGuard g;
    CHECK_EQ(g.load_memory(bytes.data(), bytes.size(), "syn"), RAD_OK);
    const MultilingualGuardConfig mcfg = g.header_config();

    Registry reg;
    if (reg.load_plugin(home() + "/kernels/libref.so", 0) < 0)
        ARTIFACT_MISSING(home() + "/kernels/libref.so");

    /* Rank 0 owns [0, 32) (Hanzi 0..15, Korean 16..31).
     * Rank 1 owns [32, 64) (Japanese 32..47, Russian 48..55, Neutral 56..63).
     * Row 0 is active Japanese (group 1): leaking Hanzi 0 (on Rank 0, logit 10.0) competes with
     * true-native Japanese 32 (on Rank 1, logit 8.5 -> cross-shard gap = 1.5 <= 2.5!).
     * Row 1 is inactive (identical logits -> must stay at 0!). */
    struct RankHarness {
        Program prog;
        Sampler smp;
        Ctx     ctx;
        rad_buf b_logits = 0;
        rad_buf b_tok    = 0;
        int     st       = RAD_OK;
        int32_t tok0     = -1;
        int32_t tok1     = -1;
    };
    RankHarness rh[2];

    /* Declare concurrently so ref_collective_init rendezvous across both ranks succeeds. */
    std::thread decl_th[2];
    for (int r = 0; r < 2; ++r) {
        decl_th[r] = std::thread([&, r] {
            RadModelMeta meta{};
            meta.arch_id = "mguard_vp_test";
            meta.name    = "mguard_vp_test";
            meta.n_vocab = SyntheticFixture::V;
            meta.n_embd  = SyntheticFixture::D;
            RadBuildCtx bc{};
            bc.rank = r; bc.world_size = 2; bc.max_tok = 4; bc.max_seqs = 2; bc.max_ctx = 64;
            bc.scope = "";
            Builder b(reg, meta, bc);
            RadBufDecl ld{};
            ld.dtype = RAD_F32; ld.rank = 2; ld.shape[0] = 2; ld.shape[1] = 32;
            ld.kind = RAD_BUF_PERSIST; ld.domain = RAD_DOMAIN_DEVICE;
            rh[r].b_logits = rad_decl_buffer(&b, "logits", &ld);
            if (!rh[r].b_logits || rad_declare_logits(&b, rh[r].b_logits) < 0) {
                rh[r].st = RAD_E_STATE; return;
            }
            RadBufDecl td{};
            td.dtype = RAD_I32; td.rank = 2; td.shape[0] = 2; td.shape[1] = 1;
            td.kind = RAD_BUF_PERSIST; td.domain = RAD_DOMAIN_DEVICE;
            rh[r].b_tok = rad_decl_buffer(&b, "tokens", &td);
            SamplerConfig sc{};
            sc.n_vocab = SyntheticFixture::V;
            sc.n_vocab_local = 32;
            sc.vocab_off = r * 32;
            sc.rank = r;
            sc.world_size = 2;
            sc.max_seqs = 2;
            sc.max_tok = 4;
            sc.max_hist = 64;
            sc.max_candidates = 16;
            sc.multilingual_guard = true;
            sc.multilingual_guard_top_k = 16;
            rh[r].st = rh[r].smp.declare(&b, sc);
            if (rh[r].st < 0) return;
            rh[r].st = b.finish();
            if (rh[r].st < 0) return;
            rh[r].prog = std::move(b.program());
        });
    }
    for (int r = 0; r < 2; ++r) decl_th[r].join();
    REQUIRE_EQ(rh[0].st, RAD_OK);
    REQUIRE_EQ(rh[1].st, RAD_OK);
    CHECK(rh[0].smp.has_mguard_probe());
    CHECK(rh[1].smp.has_mguard_probe());

    for (int r = 0; r < 2; ++r) {
        CtxDesc cd{};
        cd.program = &rh[r].prog;
        cd.rank = r;
        cd.world_size = 2;
        cd.record_passes = false;
        REQUIRE_EQ(rh[r].ctx.init(cd), RAD_OK);
        for (size_t i = 1; i < rh[r].prog.ops.size(); ++i)
            REQUIRE_EQ(rh[r].ctx.set_op_domain((rad_op)i, RAD_DOMAIN_HOST), RAD_OK);

        Request q0, q1;
        q0.id = 1; q0.sp.temp = 0.0f;
        q1.id = 2; q1.sp.temp = 0.0f;
        std::string err;
        REQUIRE_EQ(rh[r].smp.begin_request(q0.id, q0.sp, &err), RAD_OK);
        REQUIRE_EQ(rh[r].smp.begin_request(q1.id, q1.sp, &err), RAD_OK);
        std::vector<Request*> reqs = { &q0, &q1 };
        REQUIRE_EQ(rh[r].smp.build_step(reqs, 1), RAD_OK);

        float* lp = static_cast<float*>(rh[r].ctx.buf_ptr(rh[r].b_logits));
        for (int i = 0; i < 2 * 32; ++i) lp[i] = -10.0f;
        if (r == 0) {
            lp[0]      = 10.0f; /* row 0: Hanzi 0 (leak) */
            lp[32 + 0] = 10.0f; /* row 1: Hanzi 0 (inactive) */
        } else {
            lp[0]      = 8.5f;  /* row 0: global 32 (Japanese native rank-2!) */
            lp[32 + 0] = 8.5f;  /* row 1: global 32 (inactive) */
        }
    }

    std::thread run_th[2];
    for (int r = 0; r < 2; ++r) {
        run_th[r] = std::thread([&, r] {
            const uint8_t active[2] = { 1, 0 };
            const int32_t k = (int32_t)rh[r].smp.mguard_k();
            std::vector<int32_t> cids((size_t)(2 * k), -1);
            std::vector<float>   cvals((size_t)(2 * k), -INFINITY);
            int st = rh[r].smp.probe_raw_topk(&rh[r].ctx, rh[r].b_logits, 2, active, k,
                                              cids.data(), cvals.data());
            if (st < 0) { rh[r].st = st; return; }

            MultilingualGuardState mst;
            std::vector<int32_t> pairs;
            std::vector<float>   vals;
            const int64_t voff = (int64_t)r * 32;
            g.compute_sparse_biases(mcfg, mst, /*k_act=*/1 /*ja*/, /*g=*/1.0f,
                                    cids.data(), cvals.data(), k, /*row=*/0,
                                    voff, voff + 32, &pairs, &vals);
            if (!vals.empty()) {
                float* lp_r = static_cast<float*>(rh[r].ctx.buf_ptr(rh[r].b_logits));
                for (size_t j = 0; j < vals.size(); ++j) {
                    const int32_t row = pairs[2 * j];
                    const int32_t col = pairs[2 * j + 1];
                    float& cur = lp_r[(size_t)row * 32u + (size_t)col];
                    if (std::isfinite(cur) && std::isfinite(vals[j])) cur += vals[j];
                }
            }
            st = rh[r].smp.run(&rh[r].ctx, rh[r].b_logits, rh[r].b_tok);
            if (st < 0) { rh[r].st = st; return; }
            st = rad_stream_sync(rh[r].ctx.stream());
            rh[r].st = st;
            if (st >= 0) {
                const int32_t* t = static_cast<const int32_t*>(rh[r].ctx.buf_ptr(rh[r].b_tok));
                rh[r].tok0 = t[0];
                rh[r].tok1 = t[1];
            }
        });
    }
    for (int r = 0; r < 2; ++r) run_th[r].join();
    CHECK_EQ(rh[0].st, RAD_OK);
    CHECK_EQ(rh[1].st, RAD_OK);
    CHECK_EQ(rh[0].tok0, 32); /* Cross-shard flip: Hanzi 0 (Rank 0) -> Japanese 32 (Rank 1)! */
    CHECK_EQ(rh[1].tok0, 32);
    CHECK_EQ(rh[0].tok1, 0);  /* Inactive row 1 untouched on both ranks! */
    CHECK_EQ(rh[1].tok1, 0);

    for (int r = 0; r < 2; ++r) rh[r].ctx.shutdown();
}

TEST(tp_rendezvous_all_abort_and_active_paths_never_deadlock) {
    MguardTpRendezvous tp;
    constexpr size_t W = 4;

    /* 1. Active happy path: all 4 ranks arrive pre-sync, rank 0 syncs + publishes, all enter collective. */
    {
        tp.begin_step(W);
        const uint64_t ep = tp.want_epoch();
        std::atomic<int> synced{0};
        std::atomic<int> entered{0};
        std::thread th[W];
        int res[W]{};
        for (size_t r = 0; r < W; ++r) {
            th[r] = std::thread([&, r] {
                MguardTpRendezvous::Decision dec{};
                if (r == 0) {
                    int st = tp.wait_followers_before_sync();
                    if (st >= 0) synced.fetch_add(1, std::memory_order_relaxed);
                    dec = tp.publish_rank0(ep, st, st >= 0 ? 2 : 0);
                } else {
                    dec = tp.wait_follower(ep);
                }
                if (dec.aborted || dec.status < 0) { res[r] = dec.status; return; }
                if (dec.n_active == 0) { res[r] = RAD_OK; return; }
                entered.fetch_add(1, std::memory_order_relaxed);
                res[r] = RAD_OK;
            });
        }
        for (size_t r = 0; r < W; ++r) th[r].join();
        CHECK_EQ(synced.load(), 1);
        CHECK_EQ(entered.load(), (int)W);
        for (size_t r = 0; r < W; ++r) CHECK_EQ(res[r], RAD_OK);
    }

    /* 2. Follower aborts BEFORE rank 0 reaches pre-sync gate: rank 0 NEVER calls stream_sync. */
    {
        tp.begin_step(W);
        const uint64_t ep = tp.want_epoch();
        std::atomic<int> synced{0};
        std::atomic<int> entered{0};
        std::atomic<bool> f1_aborted{false};
        std::thread th[W];
        int res[W]{};
        for (size_t r = 0; r < W; ++r) {
            th[r] = std::thread([&, r] {
                if (r == 1) {
                    tp.abort(RAD_E_DEVICE);
                    f1_aborted.store(true, std::memory_order_release);
                    res[r] = RAD_E_DEVICE;
                    return;
                }
                if (r == 0) {
                    while (!f1_aborted.load(std::memory_order_acquire)) std::this_thread::yield();
                    int st = tp.wait_followers_before_sync();
                    if (st >= 0) synced.fetch_add(1, std::memory_order_relaxed);
                    auto dec = tp.publish_rank0(ep, st, st >= 0 ? 3 : 0);
                    res[r] = dec.aborted || dec.status < 0 ? dec.status : RAD_OK;
                    if (!dec.aborted && dec.status >= 0 && dec.n_active > 0)
                        entered.fetch_add(1, std::memory_order_relaxed);
                    return;
                }
                auto dec = tp.wait_follower(ep);
                if (dec.aborted || dec.status < 0) { res[r] = dec.status; return; }
                if (dec.n_active > 0) entered.fetch_add(1, std::memory_order_relaxed);
                res[r] = RAD_OK;
            });
        }
        for (size_t r = 0; r < W; ++r) th[r].join();
        CHECK_EQ(synced.load(), 0);
        CHECK_EQ(entered.load(), 0);
        for (size_t r = 0; r < W; ++r) CHECK_EQ(res[r], RAD_E_DEVICE);
    }

    /* 3. Follower aborts AFTER rank 0 enters wait_followers_before_sync() (simulating late
     *    follower !mine or mid-run_step failure): rank 0 wakes and NEVER enters stream_sync! */
    {
        tp.begin_step(W);
        const uint64_t ep = tp.want_epoch();
        std::atomic<int> synced{0};
        std::atomic<int> entered{0};
        std::atomic<bool> r0_waiting{false};
        std::thread th[W];
        int res[W]{};
        for (size_t r = 0; r < W; ++r) {
            th[r] = std::thread([&, r] {
                if (r == 3) {
                    while (!r0_waiting.load(std::memory_order_acquire)) std::this_thread::yield();
                    std::this_thread::sleep_for(std::chrono::milliseconds(2));
                    tp.abort(RAD_E_NOMEM);
                    res[r] = RAD_E_NOMEM;
                    return;
                }
                MguardTpRendezvous::Decision dec{};
                if (r == 0) {
                    r0_waiting.store(true, std::memory_order_release);
                    int st = tp.wait_followers_before_sync();
                    if (st >= 0) synced.fetch_add(1, std::memory_order_relaxed);
                    dec = tp.publish_rank0(ep, st, st >= 0 ? 2 : 0);
                } else {
                    dec = tp.wait_follower(ep);
                }
                if (dec.aborted || dec.status < 0) { res[r] = dec.status; return; }
                if (dec.n_active > 0) entered.fetch_add(1, std::memory_order_relaxed);
                res[r] = RAD_OK;
            });
        }
        for (size_t r = 0; r < W; ++r) th[r].join();
        CHECK_EQ(synced.load(), 0);
        CHECK_EQ(entered.load(), 0);
        for (size_t r = 0; r < W; ++r) CHECK_EQ(res[r], RAD_E_NOMEM);
    }

    /* 4. Rank 0 fails (abort before pre-sync OR stream_sync error after pre-sync):
     *    all followers wake cleanly with the error and 0 ranks enter collective. */
    for (int mode = 0; mode < 2; ++mode) {
        tp.begin_step(W);
        const uint64_t ep = tp.want_epoch();
        std::atomic<int> entered{0};
        std::thread th[W];
        int res[W]{};
        for (size_t r = 0; r < W; ++r) {
            th[r] = std::thread([&, r] {
                if (r == 0) {
                    if (mode == 0) {
                        tp.abort(RAD_E_STATE);
                        res[r] = RAD_E_STATE;
                    } else {
                        int st = tp.wait_followers_before_sync();
                        CHECK_EQ(st, RAD_OK);
                        auto dec = tp.publish_rank0(ep, RAD_E_DEVICE, 0);
                        res[r] = dec.status;
                    }
                    return;
                }
                auto dec = tp.wait_follower(ep);
                if (dec.aborted || dec.status < 0) { res[r] = dec.status; return; }
                if (dec.n_active > 0) entered.fetch_add(1, std::memory_order_relaxed);
                res[r] = RAD_OK;
            });
        }
        for (size_t r = 0; r < W; ++r) th[r].join();
        CHECK_EQ(entered.load(), 0);
        const int want = (mode == 0) ? RAD_E_STATE : RAD_E_DEVICE;
        for (size_t r = 0; r < W; ++r) CHECK_EQ(res[r], want);
    }

    /* 5. Inactive fast path (n_active == 0): after pre-sync arrival, rank 0 publishes n_active=0
     *    and all ranks skip collective with RAD_OK. */
    {
        tp.begin_step(W);
        const uint64_t ep = tp.want_epoch();
        std::atomic<int> entered{0};
        std::thread th[W];
        int res[W]{};
        for (size_t r = 0; r < W; ++r) {
            th[r] = std::thread([&, r] {
                MguardTpRendezvous::Decision dec{};
                if (r == 0) {
                    int st = tp.wait_followers_before_sync();
                    dec = tp.publish_rank0(ep, st, 0);
                } else {
                    dec = tp.wait_follower(ep);
                }
                if (dec.aborted || dec.status < 0) { res[r] = dec.status; return; }
                if (dec.n_active > 0) entered.fetch_add(1, std::memory_order_relaxed);
                res[r] = RAD_OK;
            });
        }
        for (size_t r = 0; r < W; ++r) th[r].join();
        CHECK_EQ(entered.load(), 0);
        for (size_t r = 0; r < W; ++r) CHECK_EQ(res[r], RAD_OK);
    }
}

TEST(extreme_subnormal_logit_scale_never_corrupts_top1_flips) {
    /* 1. All foreign penalties overflow to -Inf at logit_scale = 1e-38f -> 0 modifications, 0 flips. */
    {
        const auto bytes = SyntheticFixture::build_bytes();
        MultilingualGuard g;
        CHECK_EQ(g.load_memory(bytes.data(), bytes.size(), "syn"), RAD_OK);
        const MultilingualGuardConfig cfg = g.header_config();

        MultilingualGuardState st;
        const int32_t ids[4]  = { 0 /*Hanzi*/, 16 /*Korean*/, 56 /*Neutral*/, 1 };
        float         vals[4] = { 10.0f, 9.0f, 5.0f, 4.0f };
        const int32_t n_mod = g.apply_to_candidates(cfg, st, /*k_act=*/0, /*g=*/1.0f,
                                                    ids, vals, 4, /*logit_scale=*/1e-38f);
        CHECK_EQ(n_mod, 0);
        CHECK_EQ(st.top1_flips, 0u);
        CHECK_EQ(vals[0], 10.0f);
        CHECK_EQ(vals[1], 9.0f);

        std::vector<int32_t> pairs;
        std::vector<float>   bvals;
        const int32_t n_sp = g.compute_sparse_biases(cfg, st, /*k_act=*/0, /*g=*/1.0f,
                                                     ids, vals, 4, /*row=*/0,
                                                     0, SyntheticFixture::V,
                                                     &pairs, &bvals, /*logit_scale=*/1e-38f);
        CHECK_EQ(n_sp, 0);
        CHECK(pairs.empty());
        CHECK(bvals.empty());
        CHECK_EQ(st.top1_flips, 0u);
    }

    /* 2. Mixed overflow + finite penalty: top-1 Hanzi (pen = -5.0f -> overflows to -Inf at
     *    logit_scale = 1e-38f) stays unmodified at 10.0f while runner-up foreign Russian token
     *    (pen = -1/128 -> finite -7.8125e35f) IS modified (n_mod == 1). Verifies top1_flips
     *    stays 0 (was spuriously incremented to 1 if -Inf leaked into `after`). */
    {
        auto bytes = SyntheticFixture::build_bytes();
        /* Patch class_lut[cls=3 (Russian), group=0 (Korean)] = -0.0078125f (-1/128, exact BF16). */
        const size_t lut_off = 64
            + (size_t)SyntheticFixture::K * (size_t)SyntheticFixture::D * 2
            + (size_t)SyntheticFixture::V;
        const size_t entry_off = lut_off + ((size_t)3 * (size_t)SyntheticFixture::K + 0) * 2;
        const uint16_t bf_small = f32_to_bf16_bits(-0.0078125f);
        bytes[entry_off + 0] = (uint8_t)(bf_small & 0xffu);
        bytes[entry_off + 1] = (uint8_t)((bf_small >> 8) & 0xffu);

        MultilingualGuard g;
        CHECK_EQ(g.load_memory(bytes.data(), bytes.size(), "syn_mixed"), RAD_OK);
        const MultilingualGuardConfig cfg = g.header_config();

        MultilingualGuardState st;
        const int32_t ids[3]  = { 0 /*Hanzi*/, 16 /*Korean*/, 48 /*Russian*/ };
        float         vals[3] = { 10.0f, 9.0f, 8.0f };
        const int32_t n_mod = g.apply_to_candidates(cfg, st, /*k_act=*/0, /*g=*/1.0f,
                                                    ids, vals, 3, /*logit_scale=*/1e-38f);
        CHECK_EQ(n_mod, 1);
        CHECK_EQ(st.top1_flips, 0u);
        CHECK_EQ(vals[0], 10.0f);
        CHECK_EQ(vals[1], 9.0f);
        CHECK(vals[2] < 8.0f && std::isfinite(vals[2]));

        MultilingualGuardState st_sp;
        const float raw_vals[3] = { 10.0f, 9.0f, 8.0f };
        std::vector<int32_t> pairs;
        std::vector<float>   bvals;
        const int32_t n_sp = g.compute_sparse_biases(cfg, st_sp, /*k_act=*/0, /*g=*/1.0f,
                                                     ids, raw_vals, 3, /*row=*/0,
                                                     0, SyntheticFixture::V,
                                                     &pairs, &bvals, /*logit_scale=*/1e-38f);
        CHECK_EQ(n_sp, 1);
        CHECK_EQ(bvals.size(), 1u);
        CHECK_EQ(pairs.size(), 2u);
        CHECK_EQ(pairs[1], 48);
        CHECK(std::isfinite(bvals[0]) && bvals[0] < 0.0f);
        CHECK_EQ(st_sp.top1_flips, 0u);
    }
}

TEST(zero_sync_gpu_op_exact_parity_vs_cpu_across_all_regimes) {
    const auto bytes = SyntheticFixture::build_bytes();
    MultilingualGuard g;
    CHECK_EQ(g.load_memory(bytes.data(), bytes.size(), "syn_gpu"), RAD_OK);
    const MultilingualGuardConfig mcfg = g.header_config();

    /* 1. Verify RAD_OP_OPT declines reference-only libref with ZERO device_holes(). */
    {
        Registry reg_ref;
        const std::string ref_path = home() + "/kernels/libref.so";
        if (reg_ref.load_plugin(ref_path, 0) < 0)
            ARTIFACT_MISSING(ref_path);
        RadModelMeta meta{};
        meta.arch_id = "mguard_opt_probe"; meta.name = "mguard_opt_probe";
        meta.n_vocab = SyntheticFixture::V; meta.n_embd = SyntheticFixture::D;
        RadBuildCtx bctx{};
        bctx.rank = 0; bctx.world_size = 1; bctx.max_tok = 4; bctx.max_seqs = 2; bctx.max_ctx = 32;
        bctx.scope = "";
        Builder b(reg_ref, meta, bctx);
        RadBufDecl ld{};
        ld.dtype = RAD_F32; ld.rank = 2; ld.shape[0] = 2; ld.shape[1] = SyntheticFixture::V;
        ld.kind = RAD_BUF_PERSIST; ld.domain = RAD_DOMAIN_DEVICE;
        const rad_buf b_logits = rad_decl_buffer(&b, "logits", &ld);
        CHECK_EQ(rad_declare_logits(&b, b_logits), RAD_OK);
        SamplerConfig sc{};
        sc.n_vocab = SyntheticFixture::V; sc.n_vocab_local = SyntheticFixture::V;
        sc.max_seqs = 2; sc.max_tok = 4; sc.max_hist = 16; sc.max_candidates = 16;
        sc.multilingual_guard = true; sc.multilingual_guard_top_k = 16;
        sc.multilingual_guard_d_model = g.d_model();
        sc.multilingual_guard_n_groups = g.n_groups();
        sc.multilingual_guard_n_classes = g.n_classes();
        Sampler smp;
        CHECK_EQ(smp.declare(&b, sc), RAD_OK);
        CHECK_EQ(b.finish(), RAD_OK);
        CHECK(!smp.has_mguard_gpu());
        CHECK(b.program().device_holes(/*host_only=*/true).empty());
        for (const Program::Miss* ms : b.program().device_holes(/*host_only=*/false)) {
            CHECK(ms->op != "sample_mguard_gate");
            CHECK(ms->op != "sample_mguard_apply");
        }
    }

    /* 2. Full Sampler::upload_mguard_tables + Sampler::run_mguard_gpu parity across all 8 regimes
     *    on libavx (order 0) + libref (order 1), verifying max |Δlogit| <= 1e-4 and 0 flips! */
    {
        Registry reg;
        reg.set_no_device_code(true);
        const std::string ref_path = home() + "/kernels/libref.so";
        const std::string avx_path = home() + "/kernels/libavx.so";
        if (reg.load_plugin(avx_path, 0) < 0) ARTIFACT_MISSING(avx_path);
        if (reg.load_plugin(ref_path, 1) < 0) ARTIFACT_MISSING(ref_path);

        RadModelMeta meta{};
        meta.arch_id = "mguard_gpu_parity";
        meta.name    = "mguard_gpu_parity";
        meta.n_vocab = SyntheticFixture::V;
        meta.n_embd  = SyntheticFixture::D;
        RadBuildCtx bctx{};
        bctx.rank = 0;
        bctx.world_size = 1;
        bctx.max_tok = 16;
        bctx.max_seqs = 8;
        bctx.max_ctx = 64;
        bctx.scope = "";

        Builder b(reg, meta, bctx);
        const int64_t M = 8;
        RadBufDecl hd{};
        hd.dtype = RAD_BF16; hd.rank = 2; hd.shape[0] = M; hd.shape[1] = SyntheticFixture::D;
        hd.kind = RAD_BUF_PERSIST; hd.domain = RAD_DOMAIN_DEVICE;
        const rad_buf b_hid = rad_decl_buffer(&b, "hidden", &hd);
        CHECK(b_hid != RAD_NULL_HANDLE);

        RadBufDecl ld{};
        ld.dtype = RAD_F32; ld.rank = 2; ld.shape[0] = M; ld.shape[1] = SyntheticFixture::V;
        ld.kind = RAD_BUF_PERSIST; ld.domain = RAD_DOMAIN_DEVICE;
        const rad_buf b_logits = rad_decl_buffer(&b, "logits", &ld);
        CHECK(b_logits != RAD_NULL_HANDLE);
        CHECK_EQ(rad_declare_logits(&b, b_logits), RAD_OK);

        SamplerConfig sc{};
        sc.n_vocab = SyntheticFixture::V;
        sc.n_vocab_local = SyntheticFixture::V;
        sc.max_seqs = 8;
        sc.max_tok = 16;
        sc.max_hist = 32;
        sc.max_candidates = 32;
        sc.multilingual_guard = true;
        sc.multilingual_guard_top_k = 16;
        sc.multilingual_guard_d_model = g.d_model();
        sc.multilingual_guard_n_groups = g.n_groups();
        sc.multilingual_guard_n_classes = g.n_classes();

        Sampler smp;
        CHECK_EQ(smp.declare(&b, sc), RAD_OK);
        CHECK_EQ(b.finish(), RAD_OK);
        CHECK(smp.has_mguard_gpu());
        CHECK(b.program().device_holes(/*host_only=*/true).empty());

        Program prog = std::move(b.program());
        Ctx ctx;
        CtxDesc cd{};
        cd.program = &prog;
        cd.record_passes = false;
        CHECK_EQ(ctx.init(cd), RAD_OK);
        for (size_t i = 1; i < prog.ops.size(); ++i)
            CHECK_EQ(ctx.set_op_domain((rad_op)i, RAD_DOMAIN_HOST), RAD_OK);
        CHECK_EQ(smp.upload_mguard_tables(&ctx, g, mcfg), RAD_OK);

        auto* hp = static_cast<uint16_t*>(ctx.buf_ptr(b_hid));
        auto* lp = static_cast<float*>(ctx.buf_ptr(b_logits));
        CHECK(hp != nullptr && lp != nullptr);

        /* 8 simultaneous rows exercising every regime:
         *  0: Korean active, spurious Hanzi leak (gap=1.0 <= margin_lo) -> penalized!
         *  1: EN/Code/zh-CN inactive (h=0) -> exact 0 delta!
         *  2: Korean active, intentional translation (gap=5.0 >= margin_hi) -> abstained (0 delta)!
         *  3: Korean active, smooth ramp (gap=3.0 in (margin_lo, margin_hi)) -> 0.5x penalty!
         *  4: Korean active, Guard-1/2 suspended -> exact 0 delta (EMA still advances)!
         *  5: Korean active, GBNF -inf masked foreign token + finite leak -> -inf stays -inf!
         *  6: Korean active, prompt-relaxed Hanzi class -> 0 delta on Hanzi!
         *  7: NaN hidden state -> fail-closed 0 delta! */
        std::vector<uint16_t> h_host((size_t)(M * SyntheticFixture::D), 0u);
        std::vector<float>    l_init((size_t)(M * SyntheticFixture::V), -5.0f);
        auto set_h = [&](int row, int dim, float val) {
            h_host[(size_t)row * (size_t)SyntheticFixture::D + (size_t)dim] = f32_to_bf16_bits(val);
        };
        set_h(0, 0, 0.90f);
        set_h(1, 0, 0.05f);
        set_h(2, 0, 0.90f);
        set_h(3, 0, 0.90f);
        set_h(4, 0, 0.90f);
        set_h(5, 0, 0.90f);
        set_h(6, 0, 0.90f);
        h_host[(size_t)7 * (size_t)SyntheticFixture::D + 0] = 0x7FC0u; /* qNaN BF16 */

        auto set_l = [&](int row, int tok, float val) {
            l_init[(size_t)row * (size_t)SyntheticFixture::V + (size_t)tok] = val;
        };
        /* Row 0: Hanzi(0)=10.0 vs Korean(16)=9.0 (gap=1.0) */
        set_l(0, 0, 10.0f); set_l(0, 16, 9.0f); set_l(0, 1, 8.5f);
        /* Row 1: EN/inactive */
        set_l(1, 0, 10.0f); set_l(1, 16, 9.0f);
        /* Row 2: intentional translation (gap=5.0) */
        set_l(2, 0, 15.0f); set_l(2, 16, 10.0f);
        /* Row 3: smooth ramp (gap=3.0 => w_margin = 0.5) */
        set_l(3, 0, 13.0f); set_l(3, 16, 10.0f);
        /* Row 4: suspended */
        set_l(4, 0, 10.0f); set_l(4, 16, 9.0f);
        /* Row 5: GBNF -inf masked foreign tok 2 + finite leak tok 0 */
        set_l(5, 0, 10.0f); set_l(5, 16, 9.0f); set_l(5, 2, -INFINITY);
        /* Row 6: Russian (class 3, tok 48) is top-1 while prompt-relaxed Hanzi (class 0, tok 0)
         * is close runner-up and Korean native (class 1, tok 16) is far behind (> margin_hi):
         * exercises the `!relaxed` native-exclusion branch (prompt-relaxed Hanzi MUST NOT count as
         * a native script to penalize Russian -> guard must abstain cleanly!). */
        set_l(6, 48, 10.0f); set_l(6, 0, 9.5f); set_l(6, 16, 4.0f);
        /* Row 7: NaN hidden state */
        set_l(7, 0, 10.0f); set_l(7, 16, 9.0f);

        std::memcpy(hp, h_host.data(), h_host.size() * sizeof(uint16_t));
        std::memcpy(lp, l_init.data(), l_init.size() * sizeof(float));

        std::vector<RadMguardRowDesc> descs((size_t)M);
        for (int m = 0; m < (int)M; ++m) {
            descs[(size_t)m] = RadMguardRowDesc{};
            descs[(size_t)m].seq_slot   = m;
            descs[(size_t)m].parent_row = -1;
            descs[(size_t)m].n_pos      = 1;
            descs[(size_t)m].top_k      = 16;
            descs[(size_t)m].flags      = kRadMguardFlagResetState | kRadMguardFlagCommitInplace;
        }
        descs[4].flags |= kRadMguardFlagSuspended;
        descs[6].flags |= kRadMguardFlagPromptRelax;
        descs[6].prompt_relaxed_mask[0] = (1u << 0); /* relax class 0 (Hanzi) */

        CHECK_EQ(smp.run_mguard_gpu(&ctx, b_hid, b_logits, M, descs.data(), nullptr, 0), RAD_OK);
        CHECK_EQ(rad_stream_sync(ctx.stream()), RAD_OK);
        /* Verify Row 6 abstained cleanly (Russian tok 48 untouched because relaxed Hanzi is excluded
         * from native script eligibility). */
        CHECK_EQ(lp[6 * SyntheticFixture::V + 48], 10.0f);

        /* Compare every single logit against CPU MultilingualGuard::apply_to_logits_bf16! */
        double max_diff = 0.0;
        for (int m = 0; m < (int)M; ++m) {
            std::vector<float> cpu_l(l_init.begin() + (size_t)m * (size_t)SyntheticFixture::V,
                                     l_init.begin() + (size_t)(m + 1) * (size_t)SyntheticFixture::V);
            MultilingualGuardConfig cfg_m = mcfg;
            cfg_m.top_k = 16;
            MultilingualGuardState st;
            if (m == 4) st.set_schema_suspended(true);
            if (m == 6) {
                cfg_m.enable_prompt_relax = true;
                st.set_prompt_relaxed(0);
            }
            g.apply_to_logits_bf16(cfg_m, st, cpu_l.data(), SyntheticFixture::V,
                                   h_host.data() + (size_t)m * (size_t)SyntheticFixture::D);

            int32_t cpu_arg = 0, gpu_arg = 0;
            for (int v = 0; v < (int)SyntheticFixture::V; ++v) {
                const float cv = cpu_l[(size_t)v];
                const float gv = lp[(size_t)m * (size_t)SyntheticFixture::V + (size_t)v];
                if (std::isinf(cv) && std::isinf(gv)) {
                    CHECK_EQ(std::signbit(cv), std::signbit(gv));
                } else {
                    CHECK(std::isfinite(cv) && std::isfinite(gv));
                    max_diff = std::max(max_diff, (double)std::fabs(cv - gv));
                }
                if (cv > cpu_l[(size_t)cpu_arg]) cpu_arg = v;
                if (gv > lp[(size_t)m * (size_t)SyntheticFixture::V + (size_t)gpu_arg]) gpu_arg = v;
            }
            CHECK_EQ(gpu_arg, cpu_arg);
        }
        CHECK(max_diff <= 1e-4);
        CHECK(lp[0 * SyntheticFixture::V + 16] > lp[0 * SyntheticFixture::V + 0]);
        CHECK_EQ(lp[2 * SyntheticFixture::V + 0], 15.0f);
        CHECK(std::isinf(lp[5 * SyntheticFixture::V + 2]) && lp[5 * SyntheticFixture::V + 2] < 0.0f);
    }
}

TEST(zero_sync_gpu_speculative_tree_deferred_commit_and_tp_shard_parity) {
    const auto bytes = SyntheticFixture::build_bytes();
    MultilingualGuard g;
    CHECK_EQ(g.load_memory(bytes.data(), bytes.size(), "syn_spec"), RAD_OK);
    MultilingualGuardConfig mcfg = g.header_config();
    mcfg.top_k = 16;

    Registry reg;
    reg.set_no_device_code(true);
    if (reg.load_plugin(home() + "/kernels/libavx.so", 0) < 0)
        ARTIFACT_MISSING(home() + "/kernels/libavx.so");
    if (reg.load_plugin(home() + "/kernels/libref.so", 1) < 0)
        ARTIFACT_MISSING(home() + "/kernels/libref.so");

    /* 1. Speculative tree (root=0, child1->0, child2->0, child3->1) + deferred commit of row 1:
     *    rejected branch (row 2 & row 3) MUST NOT corrupt step 2's committed sequence state! */
    {
        RadModelMeta meta{};
        meta.arch_id = "mguard_tree";
        meta.name    = "mguard_tree";
        meta.n_vocab = SyntheticFixture::V;
        meta.n_embd  = SyntheticFixture::D;
        RadBuildCtx bctx{};
        bctx.rank = 0; bctx.world_size = 1; bctx.max_tok = 8; bctx.max_seqs = 2; bctx.max_ctx = 32;
        bctx.scope = "";

        Builder b(reg, meta, bctx);
        RadBufDecl hd{};
        hd.dtype = RAD_F32; hd.rank = 2; hd.shape[0] = 4; hd.shape[1] = SyntheticFixture::D;
        hd.kind = RAD_BUF_PERSIST; hd.domain = RAD_DOMAIN_DEVICE;
        const rad_buf b_hid = rad_decl_buffer(&b, "hidden", &hd);
        RadBufDecl ld{};
        ld.dtype = RAD_F32; ld.rank = 2; ld.shape[0] = 4; ld.shape[1] = SyntheticFixture::V;
        ld.kind = RAD_BUF_PERSIST; ld.domain = RAD_DOMAIN_DEVICE;
        const rad_buf b_logits = rad_decl_buffer(&b, "logits", &ld);
        CHECK_EQ(rad_declare_logits(&b, b_logits), RAD_OK);

        SamplerConfig sc{};
        sc.n_vocab = SyntheticFixture::V; sc.n_vocab_local = SyntheticFixture::V;
        sc.max_seqs = 2; sc.max_spec = 3; sc.max_tok = 8; sc.max_hist = 16; sc.max_candidates = 16;
        sc.multilingual_guard = true; sc.multilingual_guard_top_k = 16;
        sc.multilingual_guard_d_model = g.d_model();
        sc.multilingual_guard_n_groups = g.n_groups();
        sc.multilingual_guard_n_classes = g.n_classes();

        Sampler smp;
        CHECK_EQ(smp.declare(&b, sc), RAD_OK);
        CHECK_EQ(b.finish(), RAD_OK);
        CHECK(smp.has_mguard_gpu());
        Program prog = std::move(b.program());
        Ctx ctx;
        CtxDesc cd{}; cd.program = &prog; cd.record_passes = false;
        CHECK_EQ(ctx.init(cd), RAD_OK);
        for (size_t i = 1; i < prog.ops.size(); ++i)
            CHECK_EQ(ctx.set_op_domain((rad_op)i, RAD_DOMAIN_HOST), RAD_OK);
        CHECK_EQ(smp.upload_mguard_tables(&ctx, g, mcfg), RAD_OK);

        float* hp = static_cast<float*>(ctx.buf_ptr(b_hid));
        float* lp = static_cast<float*>(ctx.buf_ptr(b_logits));
        std::fill(hp, hp + 4 * SyntheticFixture::D, 0.0f);
        std::fill(lp, lp + 4 * SyntheticFixture::V, -5.0f);
        /* Step 1 tree with DISTINCT row-0 vs row-1 states so committing {0,0} vs {0,1} produces
         * strictly different Step-2 outputs (falsifiable tree test!):
         *  row 0 (root):      Korean dim 0 = 0.20 (< tau_on=0.42 -> inactive on Step 1!)
         *  row 1 (parent=0):  Korean dim 0 = 0.90 (EMA = 0.65*0.2 + 0.35*0.9 = 0.445 >= tau_on -> ACTIVE!)
         *  row 2 (parent=0):  Russian dim 2 = 2.0 (EMA_ru = 0.70 >= tau_on -> Russian active, REJECTED!)
         *  row 3 (parent=1):  Russian dim 2 = 2.0 (EMA_ru = 0.70 > EMA_ko + 0.10 -> Russian active, REJECTED!) */
        auto run_tree_step1 = [&]() {
            std::fill(hp, hp + 4 * SyntheticFixture::D, 0.0f);
            std::fill(lp, lp + 4 * SyntheticFixture::V, -5.0f);
            hp[0 * SyntheticFixture::D + 0] = 0.20f;
            hp[1 * SyntheticFixture::D + 0] = 0.90f;
            hp[2 * SyntheticFixture::D + 2] = 2.00f;
            hp[3 * SyntheticFixture::D + 2] = 2.00f;
            for (int r = 0; r < 4; ++r) {
                lp[r * SyntheticFixture::V + 0]  = 10.0f; /* Hanzi */
                lp[r * SyntheticFixture::V + 16] = 9.0f;  /* Korean */
                lp[r * SyntheticFixture::V + 48] = 9.0f;  /* Russian */
            }
            RadMguardRowDesc d1[4]{};
            for (int r = 0; r < 4; ++r) {
                d1[r].seq_slot = 0;
                d1[r].top_k    = 16;
            }
            d1[0].parent_row = -1; d1[0].n_pos = 4; d1[0].flags = kRadMguardFlagResetState;
            d1[1].parent_row = 0;  d1[1].n_pos = 0;
            d1[2].parent_row = 0;  d1[2].n_pos = 0;
            d1[3].parent_row = 1;  d1[3].n_pos = 0;
            CHECK_EQ(smp.run_mguard_gpu(&ctx, b_hid, b_logits, 4, d1, nullptr, 0), RAD_OK);
            CHECK_EQ(rad_stream_sync(ctx.stream()), RAD_OK);
        };

        /* Verify Step 1 logits across ALL 4 tree rows (0, 1, 2, 3)! */
        run_tree_step1();
        CHECK_EQ(lp[0 * SyntheticFixture::V + 0], 10.0f); /* row 0: inactive (0.20 < tau_on) */
        CHECK(lp[1 * SyntheticFixture::V + 0] < 10.0f);   /* row 1: Korean active -> Hanzi penalized */
        CHECK_EQ(lp[1 * SyntheticFixture::V + 16], 9.0f); /* row 1: Korean native untouched */
        CHECK(lp[2 * SyntheticFixture::V + 0] < 10.0f);   /* row 2: Russian active -> Hanzi penalized */
        CHECK(lp[2 * SyntheticFixture::V + 16] < 9.0f);   /* row 2: Russian active -> Korean penalized */
        CHECK_EQ(lp[2 * SyntheticFixture::V + 48], 9.0f); /* row 2: Russian native untouched */
        CHECK(lp[3 * SyntheticFixture::V + 0] < 10.0f);   /* row 3: Russian active -> Hanzi penalized */
        CHECK_EQ(lp[3 * SyntheticFixture::V + 48], 9.0f); /* row 3: Russian native untouched */

        /* Step 2A: commit {slot=0, src_row=1} (accepted path 0->1), feed neutral h=[0..]:
         * EMA_ko = 0.65 * 0.445 = 0.28925 >= tau_off=0.22 -> STAYS ACTIVE with partial gate g! */
        std::fill(hp, hp + SyntheticFixture::D, 0.0f);
        std::fill(lp, lp + SyntheticFixture::V, -5.0f);
        lp[0] = 10.0f; lp[16] = 9.0f;
        RadMguardRowDesc d2{};
        d2.seq_slot = 0; d2.parent_row = -1; d2.n_pos = 1; d2.top_k = 16;
        d2.flags = kRadMguardFlagCommitInplace;
        const int32_t commit_row1[2] = { 0, 1 };
        CHECK_EQ(smp.run_mguard_gpu(&ctx, b_hid, b_logits, 1, &d2, commit_row1, 1), RAD_OK);
        CHECK_EQ(rad_stream_sync(ctx.stream()), RAD_OK);
        const float lp0_from_row1 = lp[0];

        /* CPU oracle along accepted path 0 -> 1 -> step2 */
        MultilingualGuardState cst;
        float h0[SyntheticFixture::D]{}; h0[0] = 0.20f;
        float h1[SyntheticFixture::D]{}; h1[0] = 0.90f;
        float hz[SyntheticFixture::D]{};
        int32_t k_tmp = -1; float g_tmp = 0.0f;
        g.step_gate(mcfg, cst, h0, &k_tmp, &g_tmp);
        g.step_gate(mcfg, cst, h1, &k_tmp, &g_tmp);
        std::vector<float> cpu_l((size_t)SyntheticFixture::V, -5.0f);
        cpu_l[0] = 10.0f; cpu_l[16] = 9.0f;
        g.apply_to_logits(mcfg, cst, cpu_l.data(), SyntheticFixture::V, hz);

        CHECK(std::fabs(lp0_from_row1 - cpu_l[0]) <= 1e-4f);
        CHECK(lp0_from_row1 < 10.0f);

        /* Step 2B (falsifiability check): re-run identical Step 1, commit {slot=0, src_row=0}
         * instead of row 1 -> row 0 never latched, so Step 2 MUST leave lp[0] == 10.0f! */
        run_tree_step1();
        std::fill(hp, hp + SyntheticFixture::D, 0.0f);
        std::fill(lp, lp + SyntheticFixture::V, -5.0f);
        lp[0] = 10.0f; lp[16] = 9.0f;
        const int32_t commit_row0[2] = { 0, 0 };
        CHECK_EQ(smp.run_mguard_gpu(&ctx, b_hid, b_logits, 1, &d2, commit_row0, 1), RAD_OK);
        CHECK_EQ(rad_stream_sync(ctx.stream()), RAD_OK);
        const float lp0_from_row0 = lp[0];
        CHECK_EQ(lp0_from_row0, 10.0f);
        CHECK(std::fabs(lp0_from_row0 - lp0_from_row1) > 0.5f);
    }

    /* 2. TP=2 sharded sample_mguard_apply parity on BOTH libref and libavx: each rank owns half
     *    the vocabulary, receives identical global top-16 candidates, and merged logits match CPU! */
    for (const char* lib_name : { "libref.so", "libavx.so" }) {
        Registry r_one;
        const std::string lp_path = home() + "/kernels/" + lib_name;
        if (r_one.load_plugin(lp_path, 0) < 0) ARTIFACT_MISSING(lp_path);

        const int64_t half_v = SyntheticFixture::V / 2;
        std::vector<float> full_logits((size_t)SyntheticFixture::V, -5.0f);
        full_logits[0]  = 10.0f; /* Hanzi on rank 0 [0, half_v) */
        full_logits[16] = 9.0f;  /* Korean native on rank 0 */
        full_logits[48] = 8.5f;  /* Russian foreign on rank 1 [half_v, V) */

        std::vector<float> cpu_logits = full_logits;
        MultilingualGuardState cst;
        float h_kor[SyntheticFixture::D]{}; h_kor[0] = 0.90f;
        g.apply_to_logits(mcfg, cst, cpu_logits.data(), SyntheticFixture::V, h_kor);

        /* Exact top-16 candidates (higher logit wins, ties break to lower id). */
        std::vector<std::pair<float, int32_t>> sorted_toks;
        for (int32_t id = 0; id < (int32_t)SyntheticFixture::V; ++id)
            sorted_toks.emplace_back(full_logits[(size_t)id], id);
        std::sort(sorted_toks.begin(), sorted_toks.end(),
                  [](const auto& a, const auto& b) {
                      return a.first != b.first ? (a.first > b.first) : (a.second < b.second);
                  });
        std::vector<int32_t> cand_ids(16, -1);
        std::vector<float>   cand_vals(16, -INFINITY);
        for (int i = 0; i < 16; ++i) {
            cand_ids[(size_t)i]  = sorted_toks[(size_t)i].second;
            cand_vals[(size_t)i] = sorted_toks[(size_t)i].first;
        }

        RadMguardCfg wcfg{};
        wcfg.tau_on = mcfg.tau_on; wcfg.tau_off = mcfg.tau_off;
        wcfg.scale_width = mcfg.scale_width; wcfg.ema_alpha = mcfg.ema_alpha;
        wcfg.margin_lo = mcfg.margin_lo; wcfg.margin_hi = mcfg.margin_hi;
        wcfg.native_prob_min = mcfg.native_prob_min;
        wcfg.switch_hysteresis = mcfg.switch_hysteresis;
        wcfg.n_groups = (uint32_t)g.n_groups();
        wcfg.n_classes = (uint32_t)g.n_classes();
        wcfg.n_vocab = (uint32_t)g.n_vocab();
        wcfg.logit_scale = 1.0f;

        RadMguardGate gt{ 0, 1.0f };
        RadMguardRowDesc rd{};
        rd.seq_slot = 0; rd.parent_row = -1; rd.n_pos = 1; rd.top_k = 16;

        std::vector<float> merged((size_t)SyntheticFixture::V, 0.0f);
        for (int rank = 0; rank < 2; ++rank) {
            const int64_t voff = (int64_t)rank * half_v;
            std::vector<float> shard(full_logits.begin() + voff, full_logits.begin() + voff + half_v);

            Geometry ga;
            ga.set_i("M", 1);
            ga.set_i("n_vocab", half_v);
            ga.set_i("n_cand", 16);
            ga.set_i("vocab_off", voff);
            const Resolved res = r_one.resolve("sample_mguard_apply", ga, RAD_DOMAIN_HOST);
            CHECK(res.row != nullptr && res.row->info != nullptr && res.row->info->launch != nullptr);

            RadTensor ts[9]{};
            auto set2 = [&](int idx, void* ptr, uint32_t dt, int64_t d0, int64_t d1) {
                ts[idx].data = ptr; ts[idx].dtype = dt; ts[idx].rank = 2;
                ts[idx].shape[0] = d0; ts[idx].shape[1] = d1;
                ts[idx].stride[0] = d1; ts[idx].stride[1] = 1;
            };
            auto set1 = [&](int idx, void* ptr, uint32_t dt, int64_t d0) {
                ts[idx].data = ptr; ts[idx].dtype = dt; ts[idx].rank = 1;
                ts[idx].shape[0] = d0; ts[idx].stride[0] = 1;
            };
            set2(0, shard.data(), RAD_F32, 1, half_v);
            set2(1, cand_ids.data(), RAD_I32, 1, 16);
            set2(2, cand_vals.data(), RAD_F32, 1, 16);
            set2(3, &gt, RAD_U32, 1, kRadMguardGateWords);
            set2(4, &rd, RAD_U32, 1, kRadMguardRowDescWords);
            set1(5, &wcfg, RAD_U32, kRadMguardCfgWords);
            set1(6, const_cast<uint8_t*>(g.token_class()), RAD_U8, g.n_vocab());
            set2(7, const_cast<float*>(g.class_lut()), RAD_F32, g.n_classes(), g.n_groups());
            set1(8, const_cast<uint8_t*>(g.class_is_script()), RAD_U8, kRadMguardMaxClasses);

            RadArgs args{};
            args.t = ts; args.n_t = 9; args.p = ga.params(); args.n_p = ga.n_params(); args.world_size = 2; args.rank = rank;
            CHECK_EQ(res.row->info->launch(&args, nullptr), RAD_OK);
            std::copy(shard.begin(), shard.end(), merged.begin() + voff);
        }

        for (int v = 0; v < (int)SyntheticFixture::V; ++v) {
            CHECK(std::fabs(merged[(size_t)v] - cpu_logits[(size_t)v]) <= 1e-4f);
        }
        CHECK(merged[0] < 10.0f);  /* Hanzi penalized on rank 0 */
        CHECK(merged[48] < 8.5f);  /* Russian penalized on rank 1 */
        CHECK_EQ(merged[16], 9.0f);/* Korean untouched */
    }
}

TEST(zero_sync_gpu_zero_init_state_all_suspended_unguarded_and_optional_noschema) {
    const auto bytes = SyntheticFixture::build_bytes();
    MultilingualGuard g;
    REQUIRE_EQ(g.load_memory(bytes.data(), bytes.size(), "syn_gpu_edge"), RAD_OK);

    const std::string ref_path = home() + "/kernels/libref.so";
    const std::string avx_path = home() + "/kernels/libavx.so";

    /* (A) P1-2 & P2-8: zero-initialized seq_state (ema_init==0, active_group==0) WITHOUT
     * kRadMguardFlagResetState must NOT falsely activate group 0 when score is in
     * (tau_off=0.22, tau_on=0.42); and unguarded seq_slot < 0 with n_pos=3 must zero all 3 rows. */
    for (const std::string& libp : { ref_path, avx_path }) {
        Registry reg;
        reg.set_no_device_code(true);
        if (reg.load_plugin(libp, 0) < 0) {
            if (libp == ref_path) ARTIFACT_MISSING(libp);
            continue; /* libavx.so may be absent on non-x86 hosts; still run Subtests (B)-(C) */
        }

        Geometry gg;
        gg.set_i("M", 4);
        gg.set_i("d_model", SyntheticFixture::D);
        gg.set_i("n_groups", SyntheticFixture::K);
        const Resolved res = reg.resolve("sample_mguard_gate", gg, RAD_DOMAIN_HOST);
        REQUIRE(res.row != nullptr && res.row->info != nullptr && res.row->info->launch != nullptr);

        /* Row 0: score[0] = 0.30 in (0.22, 0.42), zero-init state, NO ResetState flag.
         * Rows 1..3: unguarded group (seq_slot = -1, n_pos = 3, children parent_row = 1). */
        std::vector<float> hid((size_t)(4 * SyntheticFixture::D), 0.0f);
        hid[0] = 0.30f;

        RadMguardCfg cfg{};
        cfg.tau_on = 0.42f; cfg.tau_off = 0.22f; cfg.scale_width = 0.25f;
        cfg.ema_alpha = 0.35f; cfg.margin_lo = 2.5f; cfg.margin_hi = 3.5f;
        cfg.native_prob_min = 0.0f; cfg.switch_hysteresis = 0.10f;
        cfg.n_groups = (uint32_t)g.n_groups();
        cfg.n_classes = (uint32_t)g.n_classes();
        cfg.n_vocab = (uint32_t)g.n_vocab();
        cfg.logit_scale = 1.0f;

        RadMguardRowDesc desc[4]{};
        desc[0].seq_slot = 0; desc[0].parent_row = -1; desc[0].n_pos = 1; desc[0].top_k = 16;
        desc[0].flags = kRadMguardFlagCommitInplace; /* deliberately NO ResetState! */
        desc[1].seq_slot = -1; desc[1].parent_row = -1; desc[1].n_pos = 3; desc[1].top_k = 16;
        desc[2].seq_slot = -1; desc[2].parent_row = 1;  desc[2].n_pos = 0; desc[2].top_k = 16;
        desc[3].seq_slot = -1; desc[3].parent_row = 1;  desc[3].n_pos = 0; desc[3].top_k = 16;

        std::vector<uint32_t> sstat((size_t)(2 * kRadMguardStateWords), 0u); /* ema_init=0, act_grp=0! */
        std::vector<uint32_t> rstat((size_t)(4 * kRadMguardStateWords), 0u);
        RadMguardGate gates[4];
        for (int i = 0; i < 4; ++i) gates[i] = RadMguardGate{ 99, 9.0f };
        RadSampleParams sps[4];
        std::memset(sps, 0x55, sizeof(sps));

        RadTensor ts[9]{};
        auto set2 = [&](int idx, void* ptr, uint32_t dt, int64_t d0, int64_t d1) {
            ts[idx].data = ptr; ts[idx].dtype = dt; ts[idx].rank = 2;
            ts[idx].shape[0] = d0; ts[idx].shape[1] = d1;
            ts[idx].stride[0] = d1; ts[idx].stride[1] = 1;
        };
        auto set1 = [&](int idx, void* ptr, uint32_t dt, int64_t d0) {
            ts[idx].data = ptr; ts[idx].dtype = dt; ts[idx].rank = 1;
            ts[idx].shape[0] = d0; ts[idx].stride[0] = 1;
        };
        set2(0, hid.data(), RAD_F32, 4, SyntheticFixture::D);
        set2(1, const_cast<uint16_t*>(g.a_proj_bf16()), RAD_BF16, SyntheticFixture::K, SyntheticFixture::D);
        set1(2, &cfg, RAD_U32, kRadMguardCfgWords);
        set2(3, desc, RAD_U32, 4, kRadMguardRowDescWords);
        set2(4, sstat.data(), RAD_U32, 2, kRadMguardStateWords);
        set2(5, rstat.data(), RAD_U32, 4, kRadMguardStateWords);
        set2(6, gates, RAD_U32, 4, kRadMguardGateWords);
        set2(7, sps, RAD_U32, 4, (int64_t)(sizeof(RadSampleParams) / 4));

        RadArgs args{};
        args.t = ts; args.n_t = 9; args.p = gg.params(); args.n_p = gg.n_params(); args.world_size = 1;
        REQUIRE_EQ(res.row->info->launch(&args, nullptr), RAD_OK);

        /* Row 0: score 0.30 < tau_on=0.42 -> MUST stay inactive even though zero-init had word 65 == 0! */
        CHECK_EQ(gates[0].k_act, -1);
        CHECK_EQ(gates[0].g, 0.0f);
        CHECK((sps[0].flags & RAD_SP_GREEDY) != 0u);
        CHECK_EQ(sstat[kRadMguardStateInitOff], 1u);
        CHECK_EQ((int32_t)sstat[kRadMguardStateGroupOff], -1);

        /* Rows 1..3: unguarded n_pos=3 -> ALL 3 rows zeroed cleanly! */
        for (int r = 1; r < 4; ++r) {
            CHECK_EQ(gates[r].k_act, -1);
            CHECK_EQ(gates[r].g, 0.0f);
            CHECK((sps[r].flags & RAD_SP_GREEDY) != 0u);
            CHECK_EQ(sps[r].top_k, 0);
        }
    }

    /* (B) P2-7: all-suspended step via Sampler::run_mguard_gpu updates EMA while leaving logits
     * untouched, so the following unsuspended step sees the EMA warm-up cleanly. */
    {
        Registry reg;
        reg.set_no_device_code(true);
        if (reg.load_plugin(avx_path, 0) < 0) ARTIFACT_MISSING(avx_path);
        if (reg.load_plugin(ref_path, 1) < 0) ARTIFACT_MISSING(ref_path);
        RadModelMeta meta{};
        meta.arch_id = "mguard_all_susp"; meta.name = "mguard_all_susp";
        meta.n_vocab = SyntheticFixture::V;
        meta.n_embd  = SyntheticFixture::D;
        RadBuildCtx bc{};
        bc.world_size = 1; bc.max_tok = 4; bc.max_seqs = 2; bc.max_ctx = 64; bc.scope = "";
        Builder b(reg, meta, bc);
        RadBufDecl hd{};
        hd.dtype = RAD_F32; hd.rank = 2; hd.shape[0] = 2; hd.shape[1] = SyntheticFixture::D;
        hd.kind = RAD_BUF_PERSIST; hd.domain = RAD_DOMAIN_DEVICE;
        rad_buf b_hid = rad_decl_buffer(&b, "hid", &hd);
        RadBufDecl ld{};
        ld.dtype = RAD_F32; ld.rank = 2; ld.shape[0] = 2; ld.shape[1] = SyntheticFixture::V;
        ld.kind = RAD_BUF_PERSIST; ld.domain = RAD_DOMAIN_DEVICE;
        rad_buf b_log = rad_decl_buffer(&b, "logits", &ld);
        REQUIRE(b_hid && b_log && rad_declare_logits(&b, b_log) == RAD_OK);

        SamplerConfig sc{};
        sc.n_vocab = SyntheticFixture::V; sc.n_vocab_local = SyntheticFixture::V;
        sc.max_seqs = 2; sc.max_tok = 4; sc.max_hist = 64; sc.max_candidates = 16;
        sc.multilingual_guard = true;
        sc.multilingual_guard_top_k = 16;
        sc.multilingual_guard_d_model = SyntheticFixture::D;
        sc.multilingual_guard_n_groups = SyntheticFixture::K;
        sc.multilingual_guard_n_classes = SyntheticFixture::U;
        Sampler smp;
        REQUIRE_EQ(smp.declare(&b, sc), RAD_OK);
        REQUIRE_EQ(b.finish(), RAD_OK);
        REQUIRE(smp.has_mguard_gpu());

        Program prog = std::move(b.program());
        Ctx ctx;
        CtxDesc cd{}; cd.program = &prog; cd.world_size = 1; cd.record_passes = false;
        REQUIRE_EQ(ctx.init(cd), RAD_OK);
        for (size_t i = 1; i < prog.ops.size(); ++i)
            REQUIRE_EQ(ctx.set_op_domain((rad_op)i, RAD_DOMAIN_HOST), RAD_OK);

        MultilingualGuardConfig mcfg = g.header_config();
        mcfg.top_k = 16;
        REQUIRE_EQ(smp.upload_mguard_tables(&ctx, g, mcfg), RAD_OK);

        float* hp = static_cast<float*>(ctx.buf_ptr(b_hid));
        float* lp = static_cast<float*>(ctx.buf_ptr(b_log));
        std::fill(hp, hp + 2 * SyntheticFixture::D, 0.0f);
        hp[0] = 1.0f; /* strong group 0 */
        std::fill(lp, lp + 2 * SyntheticFixture::V, -5.0f);
        lp[0] = 10.0f; lp[16] = 9.0f; /* Hanzi leak vs Korean native */

        /* Step 1: suspended -> skips top-k/apply (logits untouched), but warms EMA to 1.0! */
        RadMguardRowDesc rd{};
        rd.seq_slot = 0; rd.parent_row = -1; rd.n_pos = 1; rd.top_k = 16;
        rd.flags = kRadMguardFlagResetState | kRadMguardFlagCommitInplace | kRadMguardFlagSuspended;
        REQUIRE_EQ(smp.run_mguard_gpu(&ctx, b_hid, b_log, 1, &rd, nullptr, 0), RAD_OK);
        REQUIRE_EQ(rad_stream_sync(ctx.stream()), RAD_OK);
        CHECK_EQ(lp[0], 10.0f);

        /* Step 2: unsuspended with score=0.10 -> EMA = 0.65*1.0 + 0.35*0.10 = 0.685 >= tau_on -> fires! */
        hp[0] = 0.10f;
        rd.flags = kRadMguardFlagCommitInplace;
        REQUIRE_EQ(smp.run_mguard_gpu(&ctx, b_hid, b_log, 1, &rd, nullptr, 0), RAD_OK);
        REQUIRE_EQ(rad_stream_sync(ctx.stream()), RAD_OK);
        CHECK(lp[0] < 10.0f);
        CHECK_EQ(lp[16], 9.0f);
        ctx.shutdown();
    }

    /* (C) P2-5: rad_decl_op_optional cleanly declines (0 errors, 0 holes) when no loaded plugin
     * declares the optional op's schema. */
    {
        const std::string base_path = home() + "/testkernels/radtest_base.so";
        Registry reg;
        reg.set_no_device_code(true);
        if (reg.load_plugin(base_path, 0) < 0) ARTIFACT_MISSING(base_path);
        RadModelMeta meta{};
        meta.arch_id = "mguard_opt_noschema"; meta.name = "mguard_opt_noschema";
        meta.n_vocab = SyntheticFixture::V;
        meta.n_embd  = SyntheticFixture::D;
        RadBuildCtx bc{};
        bc.world_size = 1; bc.max_tok = 4; bc.max_seqs = 2; bc.max_ctx = 64; bc.scope = "";
        Builder b(reg, meta, bc);
        RadParam pg[3] = {
            RadParam{ "M", RAD_P_RANGE, 1, 4, nullptr },
            RadParam{ "d_model", RAD_P_INT, SyntheticFixture::D, 0, nullptr },
            RadParam{ "n_groups", RAD_P_INT, SyntheticFixture::K, 0, nullptr },
        };
        const rad_op h = rad_decl_op_optional(&b, "sample_mguard_gate", pg, 3, nullptr, 0);
        CHECK_EQ(h, RAD_NULL_HANDLE);
        CHECK_EQ(b.finish(), RAD_OK);
        CHECK(b.program().device_holes(/*host_only=*/true).empty());
        CHECK(b.program().device_holes(/*host_only=*/false).empty());
    }
}

/* ================================================================== Round-2 Adversarial QA Tests */

TEST(fence_vocab_and_state_commonmark_tool_and_think_coverage) {
    /* Synthetic vocab with single-token <tool_call> (id=10) & </tool_call> (id=11) PLUS BPE pieces. */
    const std::vector<std::string> pieces = {
        "Normal", " prose", "\n", "`", "```", "````", "``````",
        "python", "> ", "x = 1", "<tool_call>", "</tool_call>",
        "</", "tool", "_call", ">", "Use ", "print(1)", " ", "foo"
    };
    auto fv = MguardFenceVocab::build(
        (int32_t)pieces.size(),
        [&](int32_t id) { return pieces[(size_t)id]; },
        /*open_seq=*/{ 10 }, /*close_seq=*/{ 11 });
    REQUIRE(fv != nullptr);
    CHECK(!fv->match_tool_open_text);
    CHECK(fv->match_tool_close_text); /* MUST stay true for BPE-split </tool_call>! */

    /* 1. Single-token <tool_call> closed by BPE-split </, tool, _call, > unlatches cleanly. */
    {
        MguardFenceState st;
        st.feed_token(10, *fv); /* <tool_call> */
        CHECK(st.in_tool_xml);
        st.feed_token(12, *fv); /* </ */
        st.feed_token(13, *fv); /* tool */
        st.feed_token(14, *fv); /* _call */
        CHECK(st.in_tool_xml);
        st.feed_token(15, *fv); /* > */
        CHECK(!st.in_tool_xml);
        CHECK(!st.suspended());
    }

    /* 2. Stray kToolClose inside inline backticks `` `</tool_call>` `` must settle pending
     * backtick run so a real <tool_call> on the same line still latches cleanly. */
    {
        MguardFenceState st;
        st.feed_token(3, *fv);  /* ` */
        st.feed_token(11, *fv); /* stray </tool_call> */
        CHECK(!st.in_tool_xml);
        st.feed_token(3, *fv);  /* ` */
        st.feed_token(18, *fv); /* space */
        CHECK_EQ(st.inline_bt_len, 0);
        st.feed_token(10, *fv); /* real <tool_call> */
        CHECK(st.in_tool_xml);
    }

    /* 3. CommonMark §5.1 blockquote implicit exit (blank line & non-quoted prose). */
    {
        MguardFenceState st;
        st.feed_text("> ```python\n> x = 1\n\nNormal prose\n```\nMore prose\n");
        /* After blank line -> fence closed; Normal prose was unguarded; ``` opened new fence. */
        CHECK(st.in_code_fence);

        MguardFenceState st2;
        st2.feed_text("> ```python\n> x = 1\n");
        CHECK(st2.in_code_fence);
        st2.feed_text("\nNormal prose\n");
        CHECK(!st2.in_code_fence);

        /* Direct exit without blank line on non-quoted line (both feed_text and fast-path feed_token). */
        MguardFenceState st3;
        st3.feed_token(8, *fv);  /* "> " */
        st3.feed_token(4, *fv);  /* "```" */
        st3.feed_token(7, *fv);  /* "python" */
        st3.feed_token(2, *fv);  /* "\n" */
        st3.feed_token(8, *fv);  /* "> " */
        st3.feed_token(9, *fv);  /* "x = 1" */
        st3.feed_token(2, *fv);  /* "\n" */
        CHECK(st3.in_code_fence);
        st3.feed_token(0, *fv);  /* "Normal" (fast-path token, cur_bq_depth=0 < open_bq_depth=1!) */
        CHECK(!st3.in_code_fence);
    }

    /* 4. CommonMark §6.1 multi-line inline code span does NOT invert fence parity! */
    {
        MguardFenceState st;
        st.feed_text("Use ```python\nprint(1)\n```\nNormal prose\n");
        CHECK(!st.in_code_fence);
        CHECK_EQ(st.inline_bt_len, 0);

        /* Paragraph break (blank line) clears unclosed inline backtick so next fence works. */
        MguardFenceState st2;
        st2.feed_text("Lone ` backtick\n\n```python\ncode()\n```\nNormal prose\n");
        CHECK(!st2.in_code_fence);
        CHECK_EQ(st2.inline_bt_len, 0);
    }

    /* 5. Standalone MultilingualGuardState::observe_generated_text() handles 4/6-backtick fences,
     * mid-line backticks, and inline `<tool_call>` cleanly via MguardFenceState. */
    {
        MultilingualGuardState ms;
        ms.observe_generated_text("Use ``` mid-line and `<tool_call>` here.\n");
        CHECK(!ms.in_code_fence);
        CHECK(!ms.in_tool_call);

        ms.observe_generated_text("````markdown\n```\ninside\n```\n````\nNormal prose.\n");
        CHECK(!ms.in_code_fence);

        ms.observe_generated_text("``````\n````\nstill inside\n``````\nAfter 6-backtick.\n");
        CHECK(!ms.in_code_fence);
    }
}

TEST(builder_two_stage_lm_head_and_optional_typo_diagnostics) {
    Registry reg;
    reg.set_no_device_code(true);
    const std::string ref_path = home() + "/kernels/libref.so";
    if (reg.load_plugin(ref_path, 0) < 0) ARTIFACT_MISSING(ref_path);

    /* (A) P1 #7: Two-stage lm_head: gemm_nt (bf16) -> logit_bf16 [M, V] -> cast -> logits [M, V]. */
    {
        RadModelMeta meta{};
        meta.arch_id = "two_stage_lmhead"; meta.name = "two_stage_lmhead";
        meta.n_vocab = 64; meta.n_embd = 16;
        RadBuildCtx bc{};
        bc.world_size = 1; bc.max_tok = 4; bc.max_seqs = 2; bc.max_ctx = 32; bc.scope = "";
        Builder b(reg, meta, bc);
        b.set_keep_logits_hidden(true);

        RadBufDecl hd{};
        hd.dtype = RAD_BF16; hd.rank = 2; hd.shape[0] = 4; hd.shape[1] = 16;
        hd.kind = RAD_BUF_TRANSIENT; hd.domain = RAD_DOMAIN_HOST;
        const rad_buf b_hid = rad_decl_buffer(&b, "logit_input", &hd);

        RadBufDecl lb{};
        lb.dtype = RAD_BF16; lb.rank = 2; lb.shape[0] = 4; lb.shape[1] = 64;
        lb.kind = RAD_BUF_TRANSIENT; lb.domain = RAD_DOMAIN_HOST;
        const rad_buf b_lbf16 = rad_decl_buffer(&b, "logit_bf16", &lb);

        RadBufDecl lf{};
        lf.dtype = RAD_F32; lf.rank = 2; lf.shape[0] = 4; lf.shape[1] = 64;
        lf.kind = RAD_BUF_TRANSIENT; lf.domain = RAD_DOMAIN_HOST;
        const rad_buf b_logits = rad_decl_buffer(&b, "logits", &lf);

        RadWeightDecl wd{};
        wd.dtype = RAD_BF16; wd.rank = 2; wd.shape[0] = 64; wd.shape[1] = 16;
        wd.access = RAD_ACCESS_VOCAB;
        const rad_weight w_lm = rad_decl_weight(&b, "lm_head.weight", &wd);

        RadParam gp[4] = {
            RadParam{ "M", RAD_P_RANGE, 1, 4, nullptr },
            RadParam{ "N", RAD_P_INT, 64, 0, nullptr },
            RadParam{ "K", RAD_P_INT, 16, 0, nullptr },
            RadParam{ "dtype", RAD_P_STR, 0, 0, "bf16" },
        };
        const rad_op op_gemm = rad_decl_op(&b, "gemm_nt", gp, 4, &w_lm, 1);
        REQUIRE(op_gemm != RAD_NULL_HANDLE);
        CHECK_EQ(rad_op_reads(&b, op_gemm, &b_hid, 1), RAD_OK);
        CHECK_EQ(rad_op_writes(&b, op_gemm, &b_lbf16, 1), RAD_OK);

        RadParam cp[4] = {
            RadParam{ "M", RAD_P_RANGE, 1, 4, nullptr },
            RadParam{ "n", RAD_P_INT, 64, 0, nullptr },
            RadParam{ "from", RAD_P_STR, 0, 0, "bf16" },
            RadParam{ "to", RAD_P_STR, 0, 0, "f32" },
        };
        const rad_op op_cast = rad_decl_op(&b, "cast", cp, 4, nullptr, 0);
        REQUIRE(op_cast != RAD_NULL_HANDLE);
        CHECK_EQ(rad_op_reads(&b, op_cast, &b_lbf16, 1), RAD_OK);
        CHECK_EQ(rad_op_writes(&b, op_cast, &b_logits, 1), RAD_OK);

        CHECK_EQ(rad_declare_logits(&b, b_logits), RAD_OK);
        CHECK_EQ(b.finish(), RAD_OK);
        CHECK_EQ(b.program().logits_hidden_buf, b_hid);
        /* (A2) Single-stage trunk + later MTP drafter sharing logits_buf MUST select trunk b_hid! */
        {
            Builder b(reg, meta, bc);
            b.set_keep_logits_hidden(true);
            RadBufDecl hd{};
            hd.dtype = RAD_BF16; hd.rank = 2; hd.shape[0] = 4; hd.shape[1] = 16;
            hd.kind = RAD_BUF_TRANSIENT; hd.domain = RAD_DOMAIN_HOST;
            const rad_buf b_hid     = rad_decl_buffer(&b, "trunk_hout", &hd);
            const rad_buf b_mtp_hid = rad_decl_buffer(&b, "mtp_hout", &hd);
            RadBufDecl lf{};
            lf.dtype = RAD_F32; lf.rank = 2; lf.shape[0] = 4; lf.shape[1] = 64;
            lf.kind = RAD_BUF_TRANSIENT; lf.domain = RAD_DOMAIN_HOST;
            const rad_buf b_logits = rad_decl_buffer(&b, "logits", &lf);
            RadWeightDecl wd{};
            wd.dtype = RAD_BF16; wd.rank = 2; wd.shape[0] = 64; wd.shape[1] = 16;
            wd.access = RAD_ACCESS_VOCAB;
            const rad_weight w_lm = rad_decl_weight(&b, "lm_head.weight", &wd);
            RadParam gp[4] = {
                RadParam{ "M", RAD_P_RANGE, 1, 4, nullptr },
                RadParam{ "N", RAD_P_INT, 64, 0, nullptr },
                RadParam{ "K", RAD_P_INT, 16, 0, nullptr },
                RadParam{ "dtype", RAD_P_STR, 0, 0, "bf16" },
            };
            const rad_op op_trunk = rad_decl_op(&b, "gemm_nt", gp, 4, &w_lm, 1);
            REQUIRE(op_trunk != RAD_NULL_HANDLE);
            CHECK_EQ(rad_op_reads(&b, op_trunk, &b_hid, 1), RAD_OK);
            CHECK_EQ(rad_op_writes(&b, op_trunk, &b_logits, 1), RAD_OK);
            /* Later-declared MTP drafter also writes b_logits from b_mtp_hid! */
            const rad_op op_mtp = rad_decl_op(&b, "gemm_nt", gp, 4, &w_lm, 1);
            REQUIRE(op_mtp != RAD_NULL_HANDLE);
            CHECK_EQ(rad_op_reads(&b, op_mtp, &b_mtp_hid, 1), RAD_OK);
            CHECK_EQ(rad_op_writes(&b, op_mtp, &b_logits, 1), RAD_OK);
            CHECK_EQ(rad_declare_logits(&b, b_logits), RAD_OK);
            CHECK_EQ(b.finish(), RAD_OK);
            CHECK_EQ(b.program().logits_hidden_buf, b_hid);
            CHECK(b.program().logits_hidden_buf != b_mtp_hid);
        }

        /* (A3) Two-stage trunk (gemm_nt -> logit_bf16 -> cast -> logits) + later MTP drafter! */
        {
            Builder b(reg, meta, bc);
            b.set_keep_logits_hidden(true);
            RadBufDecl hd{};
            hd.dtype = RAD_BF16; hd.rank = 2; hd.shape[0] = 4; hd.shape[1] = 16;
            hd.kind = RAD_BUF_TRANSIENT; hd.domain = RAD_DOMAIN_HOST;
            const rad_buf b_hid     = rad_decl_buffer(&b, "trunk_hout", &hd);
            const rad_buf b_mtp_hid = rad_decl_buffer(&b, "mtp_hout", &hd);
            RadBufDecl lb{};
            lb.dtype = RAD_BF16; lb.rank = 2; lb.shape[0] = 4; lb.shape[1] = 64;
            lb.kind = RAD_BUF_TRANSIENT; lb.domain = RAD_DOMAIN_HOST;
            const rad_buf b_lbf16 = rad_decl_buffer(&b, "logit_bf16", &lb);
            RadBufDecl lf{};
            lf.dtype = RAD_F32; lf.rank = 2; lf.shape[0] = 4; lf.shape[1] = 64;
            lf.kind = RAD_BUF_TRANSIENT; lf.domain = RAD_DOMAIN_HOST;
            const rad_buf b_logits = rad_decl_buffer(&b, "logits", &lf);
            RadWeightDecl wd{};
            wd.dtype = RAD_BF16; wd.rank = 2; wd.shape[0] = 64; wd.shape[1] = 16;
            wd.access = RAD_ACCESS_VOCAB;
            const rad_weight w_lm = rad_decl_weight(&b, "lm_head.weight", &wd);
            RadParam gp[4] = {
                RadParam{ "M", RAD_P_RANGE, 1, 4, nullptr },
                RadParam{ "N", RAD_P_INT, 64, 0, nullptr },
                RadParam{ "K", RAD_P_INT, 16, 0, nullptr },
                RadParam{ "dtype", RAD_P_STR, 0, 0, "bf16" },
            };
            const rad_op op_gemm = rad_decl_op(&b, "gemm_nt", gp, 4, &w_lm, 1);
            REQUIRE(op_gemm != RAD_NULL_HANDLE);
            CHECK_EQ(rad_op_reads(&b, op_gemm, &b_hid, 1), RAD_OK);
            CHECK_EQ(rad_op_writes(&b, op_gemm, &b_lbf16, 1), RAD_OK);
            RadParam cp[4] = {
                RadParam{ "M", RAD_P_RANGE, 1, 4, nullptr },
                RadParam{ "n", RAD_P_INT, 64, 0, nullptr },
                RadParam{ "from", RAD_P_STR, 0, 0, "bf16" },
                RadParam{ "to", RAD_P_STR, 0, 0, "f32" },
            };
            const rad_op op_cast = rad_decl_op(&b, "cast", cp, 4, nullptr, 0);
            REQUIRE(op_cast != RAD_NULL_HANDLE);
            CHECK_EQ(rad_op_reads(&b, op_cast, &b_lbf16, 1), RAD_OK);
            CHECK_EQ(rad_op_writes(&b, op_cast, &b_logits, 1), RAD_OK);
            /* Later-declared MTP drafter writes b_logits directly from b_mtp_hid! */
            const rad_op op_mtp = rad_decl_op(&b, "gemm_nt", gp, 4, &w_lm, 1);
            REQUIRE(op_mtp != RAD_NULL_HANDLE);
            CHECK_EQ(rad_op_reads(&b, op_mtp, &b_mtp_hid, 1), RAD_OK);
            CHECK_EQ(rad_op_writes(&b, op_mtp, &b_logits, 1), RAD_OK);
            CHECK_EQ(rad_declare_logits(&b, b_logits), RAD_OK);
            CHECK_EQ(b.finish(), RAD_OK);
            CHECK_EQ(b.program().logits_hidden_buf, b_hid);
            CHECK(b.program().logits_hidden_buf != b_mtp_hid);
        }
    }

    /* (B) P2 #3: rad_decl_op_optional() MUST still emit diagnostics on typo op names! */
    {
        RadModelMeta meta{};
        meta.arch_id = "typo_check"; meta.name = "typo_check";
        meta.n_vocab = 64; meta.n_embd = 16;
        RadBuildCtx bc{};
        bc.world_size = 1; bc.max_tok = 4; bc.max_seqs = 2; bc.max_ctx = 32; bc.scope = "";
        Builder b(reg, meta, bc);
        RadParam tp[2] = {
            RadParam{ "M", RAD_P_RANGE, 1, 4, nullptr },
            RadParam{ "n_vocab", RAD_P_INT, 64, 0, nullptr },
        };
        const rad_op h = rad_decl_op_optional(&b, "sample_topkk_TYPO", tp, 2, nullptr, 0);
        CHECK_EQ(h, RAD_NULL_HANDLE);
        CHECK(b.finish() < 0);
        CHECK(!b.errors().empty());
    }
}

TEST(tp_gpu_exact_gate_and_pre_collective_abort_no_deadlock) {
    /* (A) P0 #2: mguard_tp_gpu_exact_ok rejects non-exact wire & non-deterministic AR kernels. */
    {
        Program prog;
        prog.ops.resize(2);
        prog.ops[1].op = "all_reduce";
        RadKernelInfo ki_exact{}; ki_exact.name = "ar_oneshot_2rank_exact";
        RadKernelInfo ki_wht6{};  ki_wht6.name  = "ar_oneshot_2rank_wht6";
        RadKernelInfo ki_rccl{};  ki_rccl.name  = "rccl_all_reduce_ring";
        KernelRow kr_exact{}; kr_exact.info = &ki_exact;
        KernelRow kr_wht6{};  kr_wht6.info  = &ki_wht6;
        KernelRow kr_rccl{};  kr_rccl.info  = &ki_rccl;

        Band bd{};
        bd.dom[RAD_DOMAIN_DEVICE].row = &kr_exact;
        prog.ops[1].bands = { bd };
        CHECK(mguard_tp_gpu_exact_ok(/*tp_wire_exact=*/1, prog));
        CHECK(!mguard_tp_gpu_exact_ok(/*tp_wire_exact=*/0, prog)); /* --tp-wire wht6 rejected! */

        prog.ops[1].bands[0].dom[RAD_DOMAIN_DEVICE].row = &kr_wht6;
        CHECK(!mguard_tp_gpu_exact_ok(1, prog));

        prog.ops[1].bands[0].dom[RAD_DOMAIN_DEVICE].row = &kr_rccl;
        CHECK(!mguard_tp_gpu_exact_ok(1, prog));

        /* Fused ar_* op with wire != 0 (lossy wire) MUST be rejected even if tp_wire_exact == 1. */
        prog.ops[1].op = "ar_rmsnorm_quant_fp8";
        prog.ops[1].bands[0].dom[RAD_DOMAIN_DEVICE].row = &kr_exact;
        prog.ops[1].base.set_i("wire", 6);
        CHECK(!mguard_tp_gpu_exact_ok(1, prog));
        prog.ops[1].base.set_i("wire", 0);
        CHECK(mguard_tp_gpu_exact_ok(1, prog));
    }

    /* (B) P1 #3: 2-rank pre-collective failure injection via sync_before_collective():
     * Rank 1 fails locally before op_allgather_ -> Rank 0 MUST wake with error (no deadlock)! */
    {
        MguardTpRendezvous rdv;
        rdv.begin_step(2);
        const uint64_t ep = rdv.want_epoch();
        int r0_st = RAD_OK, r1_st = RAD_OK;
        std::thread t0([&] {
            CHECK_EQ(rdv.wait_followers_before_sync(), RAD_OK);
            const auto d = rdv.publish_rank0(ep, RAD_OK, /*n_active=*/1);
            CHECK(!d.aborted && d.n_active == 1);
            /* Rank 0 succeeded local probe_raw_topk_stage(), enters pre-collective sync. */
            r0_st = rdv.sync_before_collective(RAD_OK);
        });
        std::thread t1([&] {
            const auto d = rdv.wait_follower(ep);
            CHECK(!d.aborted && d.n_active == 1);
            /* Rank 1 failed in rad_memcpy_async / op_topk_ BEFORE op_allgather_! */
            r1_st = rdv.sync_before_collective(RAD_E_DEVICE);
        });
        t0.join();
        t1.join();
        CHECK_EQ(r0_st, RAD_E_DEVICE);
        CHECK_EQ(r1_st, RAD_E_DEVICE);
    }
}

TEST(k1_artifact_hysteresis_edge_cases_and_lazy_grammar_constrains) {
    /* (A) P2 #4: K = 1 artifact must mark unpenalized class as valid native script (not 100% abstain). */
    {
        const uint32_t K = 1, D = 8, V = 16, U = 2;
        std::vector<uint8_t> buf(64 + K * D * 2 + V + U * K * 2, 0);
        std::memcpy(buf.data(), "Q4MG0001", 8);
        auto wu32 = [&](size_t off, uint32_t v) { std::memcpy(buf.data() + off, &v, 4); };
        auto wf32 = [&](size_t off, float v)    { std::memcpy(buf.data() + off, &v, 4); };
        auto wbf  = [&](size_t off, float v)    { uint16_t b = f32_to_bf16_bits(v); std::memcpy(buf.data() + off, &b, 2); };
        wu32(8, 1); wu32(12, K); wu32(16, D); wu32(20, V); wu32(24, U); wu32(28, 0);
        wf32(32, 0.42f); wf32(36, 0.22f); wf32(40, 0.25f);
        wf32(44, 2.5f);  wf32(48, 3.5f);  wf32(52, 0.35f);
        wbf(64, 1.0f); /* A_proj[0, 0] = 1.0 */
        for (uint32_t v = 0; v < V; ++v) buf[64 + K * D * 2 + v] = (v < 8) ? 0 : 1;
        const size_t lut_off = 64 + K * D * 2 + V;
        wbf(lut_off + 0, -5.0f); /* class 0 foreign */
        wbf(lut_off + 2,  0.0f); /* class 1 native */

        MultilingualGuard g;
        REQUIRE_EQ(g.load_memory(buf.data(), buf.size(), "k1_test"), RAD_OK);
        CHECK(g.is_true_native_class(1));
        MultilingualGuardState st;
        std::vector<float> logits(V, -5.0f);
        logits[0] = 10.0f; /* foreign top-1 */
        logits[8] = 9.0f;  /* native rank-2 within margin */
        float h[8]{}; h[0] = 1.0f;
        const int32_t n_mod = g.apply_to_logits(g.header_config(), st, logits.data(), V, h);
        CHECK(n_mod > 0);
        CHECK(logits[0] < 10.0f);
    }

    /* (B) P2 #5: Hysteresis dying-group switch & tau_on == tau_off == 0.0f zero-hidden edge cases. */
    {
        const auto bytes = SyntheticFixture::build_bytes();
        MultilingualGuard g;
        REQUIRE_EQ(g.load_memory(bytes.data(), bytes.size(), "hyst_edge"), RAD_OK);

        /* Dying group (v_cur < tau_off) must NOT block rival >= tau_on even when switch_hysteresis is large. */
        MultilingualGuardConfig cfg = g.header_config();
        cfg.switch_hysteresis = 0.50f; /* >= tau_on - tau_off */
        cfg.ema_alpha = 1.0f;
        MultilingualGuardState st;
        float sc1[3] = { 0.80f, 0.00f, 0.00f };
        int32_t ka = -1; float gv = 0.0f;
        g.step_gate_scores(cfg, st, sc1, &ka, &gv);
        CHECK_EQ(ka, 0);
        float sc2[3] = { 0.10f, 0.45f, 0.00f }; /* group 0 dying (< 0.22), group 1 qualifying (>= 0.42) */
        g.step_gate_scores(cfg, st, sc2, &ka, &gv);
        CHECK_EQ(ka, 1);
        CHECK(gv > 0.0f);

        /* tau_on == tau_off == 0.0f with all-zero hidden must NOT latch active_group = 0. */
        MultilingualGuardConfig cfg0 = g.header_config();
        cfg0.tau_on = 0.0f; cfg0.tau_off = 0.0f; cfg0.ema_alpha = 1.0f;
        MultilingualGuardState st0;
        float scz[3] = { 0.0f, 0.0f, 0.0f };
        g.step_gate_scores(cfg0, st0, scz, &ka, &gv);
        CHECK_EQ(st0.active_group, -1);
        CHECK_EQ(ka, -1);
        float sc_rival[3] = { 0.0f, 0.05f, 0.0f }; /* rival below switch_hysteresis=0.10 MUST still activate! */
        g.step_gate_scores(cfg0, st0, sc_rival, &ka, &gv);
        CHECK_EQ(ka, 1);
        CHECK(gv > 0.0f);
    }

    /* (C) P1 #4: Lazy grammar does NOT constrain prose before trigger fires. */
    {
        SimpleVocab vv({ "hello", "<tool_call>", "{", "}" });
        GrammarSpec gs;
        gs.text = "root ::= \"{\" \"}\"";
        gs.lazy = true;
        gs.trigger_tokens = { 1 };
        std::unique_ptr<GrammarBackend> gr;
        std::string gerr;
        REQUIRE_EQ(grammar_create(gs, vv, &gr, &gerr), RAD_OK);
        REQUIRE(gr != nullptr);
        CHECK(!gr->constrains()); /* unconstrained during prose -> Guard 1 must NOT suspend! */
    }
}

TEST(kernel_misaligned_u32_orphan_rows_dups_topk_clamp_and_validation) {
    const auto bytes = SyntheticFixture::build_bytes();
    MultilingualGuard g;
    REQUIRE_EQ(g.load_memory(bytes.data(), bytes.size(), "kern_hard"), RAD_OK);

    const std::string ref_path = home() + "/kernels/libref.so";
    const std::string avx_path = home() + "/kernels/libavx.so";

    for (const std::string& libp : { ref_path, avx_path }) {
        Registry reg;
        reg.set_no_device_code(true);
        if (reg.load_plugin(libp, 0) < 0) {
            if (libp == ref_path) ARTIFACT_MISSING(libp);
            continue;
        }
        Geometry gg;
        gg.set_i("M", 2); gg.set_i("d_model", SyntheticFixture::D); gg.set_i("n_groups", SyntheticFixture::K);
        const Resolved rg = reg.resolve("sample_mguard_gate", gg, RAD_DOMAIN_HOST);
        REQUIRE(rg.row && rg.row->info && rg.row->info->launch);

        Geometry ga;
        ga.set_i("M", 1); ga.set_i("n_vocab", SyntheticFixture::V); ga.set_i("n_cand", 4);
        const Resolved ra = reg.resolve("sample_mguard_apply", ga, RAD_DOMAIN_HOST);
        REQUIRE(ra.row && ra.row->info && ra.row->info->launch);

        /* (1) P1 #9 + P1 #11: addr % 8 == 4 RAD_U32 buffer (UBSan misaligned check!) AND orphan
         * child row 1 (parent_row=0 while row 0 has n_pos=1) must clear stale outputs! */
        std::vector<uint32_t> sp_backing(1 + 2 * (sizeof(RadSampleParams) / 4), 0x55555555u);
        uint32_t* sp_mis = sp_backing.data();
        if ((reinterpret_cast<uintptr_t>(sp_mis) & 7u) == 0u) ++sp_mis; /* force addr % 8 == 4! */
        REQUIRE_EQ(reinterpret_cast<uintptr_t>(sp_mis) & 7u, (uintptr_t)4u);

        std::vector<uint32_t> desc_backing(1 + 2 * kRadMguardRowDescWords, 0u);
        uint32_t* desc_mis = desc_backing.data();
        if ((reinterpret_cast<uintptr_t>(desc_mis) & 7u) == 0u) ++desc_mis;

        std::vector<uint32_t> gate_backing(1 + 2 * kRadMguardGateWords, 0x3F7D70A4u);
        uint32_t* gate_mis = gate_backing.data();
        if ((reinterpret_cast<uintptr_t>(gate_mis) & 7u) == 0u) ++gate_mis;
        /* Seed stale gate on orphan row 1: {77, 0.99f} */
        RadMguardGate stale_g{ 77, 0.99f };
        std::memcpy(gate_mis + kRadMguardGateWords, &stale_g, sizeof(stale_g));

        RadMguardRowDesc d[2]{};
        d[0].seq_slot = 0; d[0].parent_row = -1; d[0].n_pos = 1; d[0].top_k = 0; /* test top_k<=0 */
        d[0].flags = kRadMguardFlagResetState | kRadMguardFlagCommitInplace;
        d[1].seq_slot = 0; d[1].parent_row = 0;  d[1].n_pos = 0; d[1].top_k = 16; /* ORPHAN child! */
        std::memcpy(desc_mis, d, sizeof(d));

        RadMguardCfg cfg{};
        cfg.tau_on = 0.42f; cfg.tau_off = 0.22f; cfg.scale_width = 0.25f;
        cfg.ema_alpha = 0.35f; cfg.margin_lo = 2.5f; cfg.margin_hi = 3.5f;
        cfg.switch_hysteresis = 0.10f; cfg.n_groups = SyntheticFixture::K;
        cfg.n_classes = SyntheticFixture::U; cfg.n_vocab = SyntheticFixture::V; cfg.logit_scale = 1.0f;

        std::vector<float> hid((size_t)(2 * SyntheticFixture::D), 0.0f);
        hid[0] = 1.0f;
        std::vector<uint32_t> sstat((size_t)(2 * kRadMguardStateWords), 0u);
        std::vector<uint32_t> rstat((size_t)(2 * kRadMguardStateWords), 0u);

        RadTensor tg[9]{};
        auto set2 = [&](RadTensor* arr, int idx, void* ptr, uint32_t dt, int64_t d0, int64_t d1) {
            arr[idx].data = ptr; arr[idx].dtype = dt; arr[idx].rank = 2;
            arr[idx].shape[0] = d0; arr[idx].shape[1] = d1;
            arr[idx].stride[0] = d1; arr[idx].stride[1] = 1;
        };
        auto set1 = [&](RadTensor* arr, int idx, void* ptr, uint32_t dt, int64_t d0) {
            arr[idx].data = ptr; arr[idx].dtype = dt; arr[idx].rank = 1;
            arr[idx].shape[0] = d0; arr[idx].stride[0] = 1;
        };
        set2(tg, 0, hid.data(), RAD_F32, 2, SyntheticFixture::D);
        set2(tg, 1, const_cast<uint16_t*>(g.a_proj_bf16()), RAD_BF16, SyntheticFixture::K, SyntheticFixture::D);
        set1(tg, 2, &cfg, RAD_U32, kRadMguardCfgWords);
        set2(tg, 3, desc_mis, RAD_U32, 2, kRadMguardRowDescWords);
        set2(tg, 4, sstat.data(), RAD_U32, 2, kRadMguardStateWords);
        set2(tg, 5, rstat.data(), RAD_U32, 2, kRadMguardStateWords);
        set2(tg, 6, gate_mis, RAD_U32, 2, kRadMguardGateWords);
        set2(tg, 7, sp_mis, RAD_U32, 2, (int64_t)(sizeof(RadSampleParams) / 4));

        RadArgs ag{}; ag.t = tg; ag.n_t = 9; ag.p = gg.params(); ag.n_p = gg.n_params(); ag.world_size = 1;
        REQUIRE_EQ(rg.row->info->launch(&ag, nullptr), RAD_OK);

        RadMguardGate out_g[2]{};
        std::memcpy(out_g, gate_mis, sizeof(out_g));
        RadSampleParams out_sp[2]{};
        std::memcpy(out_sp, sp_mis, sizeof(out_sp));
        CHECK_EQ(out_g[0].k_act, 0);
        CHECK_EQ(out_sp[0].top_k, 1); /* dr.top_k == 0 clamped to 1 */
        /* Orphan child row 1 MUST be cleanly zeroed (not stale {77, 0.99} / 0x55555555)! */
        CHECK_EQ(out_g[1].k_act, -1);
        CHECK_EQ(out_g[1].g, 0.0f);
        CHECK_EQ((uint32_t)out_sp[1].flags, (uint32_t)RAD_SP_GREEDY);
        CHECK_EQ(out_sp[1].top_k, 0);

        /* (2) P1 #11: Duplicate cand_idx {0, 0, 16} applies 1x penalty (NOT 2x!) and dr.top_k == 0
         * clamps to 1 in apply (not 256!). */
        std::vector<float> logits(SyntheticFixture::V, -5.0f);
        logits[0] = 10.0f; logits[16] = 9.0f;
        int32_t cids[4] = { 0, 0, 16, -1 };
        float   cvals[4] = { 10.0f, 10.0f, 9.0f, -INFINITY };
        RadMguardGate gt1{ 0, 1.0f };
        RadMguardRowDesc dr1{}; dr1.top_k = 4;
        RadTensor ta[9]{};
        set2(ta, 0, logits.data(), RAD_F32, 1, SyntheticFixture::V);
        set2(ta, 1, cids, RAD_I32, 1, 4);
        set2(ta, 2, cvals, RAD_F32, 1, 4);
        set2(ta, 3, &gt1, RAD_U32, 1, kRadMguardGateWords);
        set2(ta, 4, &dr1, RAD_U32, 1, kRadMguardRowDescWords);
        set1(ta, 5, &cfg, RAD_U32, kRadMguardCfgWords);
        set1(ta, 6, const_cast<uint8_t*>(g.token_class()), RAD_U8, SyntheticFixture::V);
        set2(ta, 7, const_cast<float*>(g.class_lut()), RAD_F32, SyntheticFixture::U, SyntheticFixture::K);
        set1(ta, 8, const_cast<uint8_t*>(g.class_is_script()), RAD_U8, kRadMguardMaxClasses);
        RadArgs aa{}; aa.t = ta; aa.n_t = 9; aa.p = ga.params(); aa.n_p = ga.n_params(); aa.world_size = 1;
        REQUIRE_EQ(ra.row->info->launch(&aa, nullptr), RAD_OK);
        const float expected_once = 10.0f + g.lut_penalty(0, 0);
        CHECK(std::fabs(logits[0] - expected_once) <= 1e-4f); /* 1x penalty, NOT 2x! */

        /* Verify dr.top_k == 0 clamps to 1 in apply (does NOT scan slot 2 native tok 16 -> abstains!). */
        logits[0] = 10.0f; logits[16] = 9.0f;
        dr1.top_k = 0;
        REQUIRE_EQ(ra.row->info->launch(&aa, nullptr), RAD_OK);
        CHECK_EQ(logits[0], 10.0f); /* abstained because scan_n == 1 saw only foreign tok 0! */

        /* (3) P2 #7: Reject shape[rank-1] != cols and cfg.n_vocab > INT32_MAX! */
        dr1.top_k = 4;
        ta[1].shape[1] = 8; /* mismatch vs n_cand=4 */
        CHECK_EQ(ra.row->info->launch(&aa, nullptr), RAD_E_SHAPE);
        ta[1].shape[1] = 4;
        cfg.n_vocab = 0x80000001u;
        CHECK_EQ(ra.row->info->launch(&aa, nullptr), RAD_E_SHAPE);

        /* Reject overlapping row stride on INOUT logits when M > 1 (prevents parallel data race). */
        if (libp == avx_path) {
            cfg.n_vocab = SyntheticFixture::V;
            std::vector<float> lg2((size_t)(2 * SyntheticFixture::V), 0.0f);
            std::vector<int32_t> ci2(8, 0);
            std::vector<float> cv2(8, 0.0f);
            RadMguardGate gt2[2] = { gt1, gt1 };
            RadMguardRowDesc dr2[2] = { dr1, dr1 };
            Geometry ga2;
            ga2.set_i("M", 2); ga2.set_i("n_vocab", SyntheticFixture::V); ga2.set_i("n_cand", 4);
            const Resolved ra2 = reg.resolve("sample_mguard_apply", ga2, RAD_DOMAIN_HOST);
            REQUIRE(ra2.row && ra2.row->info && ra2.row->info->launch);
            RadTensor ta2[9]{};
            set2(ta2, 0, lg2.data(), RAD_F32, 2, SyntheticFixture::V);
            ta2[0].stride[0] = SyntheticFixture::V / 2; /* overlapping! */
            set2(ta2, 1, ci2.data(), RAD_I32, 2, 4);
            set2(ta2, 2, cv2.data(), RAD_F32, 2, 4);
            set2(ta2, 3, gt2, RAD_U32, 2, kRadMguardGateWords);
            set2(ta2, 4, dr2, RAD_U32, 2, kRadMguardRowDescWords);
            set1(ta2, 5, &cfg, RAD_U32, kRadMguardCfgWords);
            set1(ta2, 6, const_cast<uint8_t*>(g.token_class()), RAD_U8, SyntheticFixture::V);
            set2(ta2, 7, const_cast<float*>(g.class_lut()), RAD_F32, SyntheticFixture::U, SyntheticFixture::K);
            set1(ta2, 8, const_cast<uint8_t*>(g.class_is_script()), RAD_U8, kRadMguardMaxClasses);
            RadArgs aa2{}; aa2.t = ta2; aa2.n_t = 9; aa2.p = ga2.params(); aa2.n_p = ga2.n_params(); aa2.world_size = 1;
            CHECK_EQ(ra2.row->info->launch(&aa2, nullptr), RAD_E_STRIDE);
        }
    }

    /* Also verify CPU compute_sparse_biases deduplicates {0, 0, 16} -> 1x bias entry! */
    {
        MultilingualGuardState st;
        int32_t cids[3] = { 0, 0, 16 };
        float   cvals[3] = { 10.0f, 10.0f, 9.0f };
        std::vector<int32_t> pairs;
        std::vector<float>   vals;
        const int32_t nmod = g.compute_sparse_biases(
            g.header_config(), st, 0, 1.0f, cids, cvals, 3, 0, 0, SyntheticFixture::V,
            &pairs, &vals);
        CHECK_EQ(nmod, 1);
        CHECK_EQ(vals.size(), (size_t)1u);
    }
}

#ifdef RAD_HAVE_HIP
TEST(live_gpu_r4d_and_generic_mguard_kernels) {
    if (rad_dev_count() <= 0) {
        std::printf("  [skip] no GPU device available\n");
        return;
    }
    REQUIRE_EQ(rad_dev_set(0), RAD_OK);
    const auto bytes = SyntheticFixture::build_bytes();
    MultilingualGuard g;
    REQUIRE_EQ(g.load_memory(bytes.data(), bytes.size(), "gpu_live"), RAD_OK);

    const std::string ref_path = home() + "/kernels/libref.so";
    Registry reg_ref;
    reg_ref.set_no_device_code(true);
    if (reg_ref.load_plugin(ref_path, 0) < 0) ARTIFACT_MISSING(ref_path);

    int tested_gpu_libs = 0;
    for (const char* lib_name : { "libr4d.so", "libgeneric.so" }) {
        const std::string gp = home() + "/kernels/" + lib_name;
        struct stat st{};
        if (::stat(gp.c_str(), &st) != 0) continue;

        Registry reg;
        if (reg.load_plugin(gp, 0) < 0) continue;

        Geometry gg;
        gg.set_i("M", 4); gg.set_i("d_model", SyntheticFixture::D); gg.set_i("n_groups", SyntheticFixture::K);
        const Resolved rg = reg.resolve("sample_mguard_gate", gg, RAD_DOMAIN_DEVICE);
        if (!rg.row || !rg.row->info || !rg.row->info->launch) continue;

        Geometry ga;
        ga.set_i("M", 4); ga.set_i("n_vocab", SyntheticFixture::V); ga.set_i("n_cand", 8);
        const Resolved ra = reg.resolve("sample_mguard_apply", ga, RAD_DOMAIN_DEVICE);
        REQUIRE(ra.row && ra.row->info && ra.row->info->launch);

        RadStream stream = nullptr;
        REQUIRE_EQ(rad_stream_create(&stream, 0), RAD_OK);

        /* Allocate device buffers for 4 rows:
         * row 0: root (h=0.20, n_pos=2) -> row 1: child (h=0.90)
         * row 2: orphan child (parent_row=0, NOT covered by row 0's n_pos=2!) -> must be zeroed!
         * row 3: active root (h=1.00, top_k=8) -> tested with duplicate cand_idx {0, 0, 16} */
        const int64_t M = 4, D = SyntheticFixture::D, K = SyntheticFixture::K;
        const int64_t V = SyntheticFixture::V, U = SyntheticFixture::U, NC = 8;
        const size_t sp_words = sizeof(RadSampleParams) / 4;

        std::vector<uint16_t> h_bf16((size_t)(M * D), 0u);
        h_bf16[0 * D + 0] = f32_to_bf16_bits(0.20f);
        h_bf16[1 * D + 0] = f32_to_bf16_bits(0.90f);
        h_bf16[2 * D + 0] = f32_to_bf16_bits(1.00f);
        h_bf16[3 * D + 0] = f32_to_bf16_bits(1.00f);

        RadMguardCfg cfg{};
        cfg.tau_on = 0.42f; cfg.tau_off = 0.22f; cfg.scale_width = 0.25f;
        cfg.ema_alpha = 0.35f; cfg.margin_lo = 2.5f; cfg.margin_hi = 3.5f;
        cfg.switch_hysteresis = 0.10f; cfg.n_groups = (uint32_t)K;
        cfg.n_classes = (uint32_t)U; cfg.n_vocab = (uint32_t)V; cfg.logit_scale = 1.0f;

        RadMguardRowDesc desc[4]{};
        desc[0].seq_slot = 0; desc[0].parent_row = -1; desc[0].n_pos = 2; desc[0].top_k = 8;
        desc[0].flags = kRadMguardFlagResetState;
        desc[1].seq_slot = 0; desc[1].parent_row = 0;  desc[1].n_pos = 0; desc[1].top_k = 8;
        desc[2].seq_slot = 0; desc[2].parent_row = 0;  desc[2].n_pos = 0; desc[2].top_k = 8; /* ORPHAN! */
        desc[3].seq_slot = 1; desc[3].parent_row = -1; desc[3].n_pos = 1; desc[3].top_k = 8;
        desc[3].flags = kRadMguardFlagResetState | kRadMguardFlagCommitInplace;

        auto dalloc = [](size_t nbytes) -> void* { return rad_dev_alloc((int64_t)nbytes, RAD_MEM_DEVICE); };
        void* d_hid   = dalloc((size_t)(M * D) * 2);
        void* d_aproj = dalloc((size_t)(K * D) * 2);
        void* d_cfg   = dalloc(sizeof(cfg));
        void* d_desc  = dalloc(sizeof(desc));
        void* d_sstat = dalloc((size_t)(4 * kRadMguardStateWords) * 4);
        void* d_rstat = dalloc((size_t)(M * kRadMguardStateWords) * 4);
        void* d_gate  = dalloc((size_t)(M * kRadMguardGateWords) * 4);
        void* d_sp    = dalloc((size_t)(M * sp_words) * 4);
        void* d_lg    = dalloc((size_t)(M * V) * 4);
        void* d_ci    = dalloc((size_t)(M * NC) * 4);
        void* d_cv    = dalloc((size_t)(M * NC) * 4);
        void* d_tc    = dalloc((size_t)V);
        void* d_lut   = dalloc((size_t)(U * K) * 4);
        void* d_cs    = dalloc(kRadMguardMaxClasses);
        REQUIRE(d_hid && d_aproj && d_cfg && d_desc && d_sstat && d_rstat && d_gate &&
                d_sp && d_lg && d_ci && d_cv && d_tc && d_lut && d_cs);

        /* Pre-seed stale garbage in d_gate & d_sp so orphan row 2 clearing is proven on GPU! */
        RadMguardGate stale[4] = { {77,0.9f}, {77,0.9f}, {77,0.9f}, {77,0.9f} };
        REQUIRE_EQ(rad_memcpy_async(d_hid, h_bf16.data(), (int64_t)(h_bf16.size() * 2), stream), RAD_OK);
        REQUIRE_EQ(rad_memcpy_async(d_aproj, g.a_proj_bf16(), K * D * 2, stream), RAD_OK);
        REQUIRE_EQ(rad_memcpy_async(d_cfg, &cfg, (int64_t)sizeof(cfg), stream), RAD_OK);
        REQUIRE_EQ(rad_memcpy_async(d_desc, desc, (int64_t)sizeof(desc), stream), RAD_OK);
        REQUIRE_EQ(rad_memset_async(d_sstat, 0, 4 * kRadMguardStateWords * 4, stream), RAD_OK);
        REQUIRE_EQ(rad_memset_async(d_rstat, 0, M * kRadMguardStateWords * 4, stream), RAD_OK);
        REQUIRE_EQ(rad_memcpy_async(d_gate, stale, (int64_t)sizeof(stale), stream), RAD_OK);
        REQUIRE_EQ(rad_memset_async(d_sp, 0x55, (int64_t)(M * sp_words * 4), stream), RAD_OK);

        RadTensor tg[9]{};
        auto set2 = [&](RadTensor* arr, int idx, void* ptr, uint32_t dt, int64_t d0, int64_t d1) {
            arr[idx].data = ptr; arr[idx].dtype = dt; arr[idx].rank = 2;
            arr[idx].shape[0] = d0; arr[idx].shape[1] = d1;
            arr[idx].stride[0] = d1; arr[idx].stride[1] = 1;
        };
        auto set1 = [&](RadTensor* arr, int idx, void* ptr, uint32_t dt, int64_t d0) {
            arr[idx].data = ptr; arr[idx].dtype = dt; arr[idx].rank = 1;
            arr[idx].shape[0] = d0; arr[idx].stride[0] = 1;
        };
        set2(tg, 0, d_hid, RAD_BF16, M, D);
        set2(tg, 1, d_aproj, RAD_BF16, K, D);
        set1(tg, 2, d_cfg, RAD_U32, kRadMguardCfgWords);
        set2(tg, 3, d_desc, RAD_U32, M, kRadMguardRowDescWords);
        set2(tg, 4, d_sstat, RAD_U32, 4, kRadMguardStateWords);
        set2(tg, 5, d_rstat, RAD_U32, M, kRadMguardStateWords);
        set2(tg, 6, d_gate, RAD_U32, M, kRadMguardGateWords);
        set2(tg, 7, d_sp, RAD_U32, M, (int64_t)sp_words);
        RadArgs ag{}; ag.t = tg; ag.n_t = 9; ag.p = gg.params(); ag.n_p = gg.n_params(); ag.world_size = 1;
        REQUIRE_EQ(rg.row->info->launch(&ag, stream), RAD_OK);

        /* Stage 2: logits + duplicate cand_idx {0, 0, 16, ...} on row 3! */
        std::vector<float> h_lg((size_t)(M * V), -5.0f);
        std::vector<int32_t> h_ci((size_t)(M * NC), -1);
        std::vector<float>   h_cv((size_t)(M * NC), -INFINITY);
        for (int r = 0; r < (int)M; ++r) {
            h_lg[(size_t)r * (size_t)V + 0]  = 10.0f;
            h_lg[(size_t)r * (size_t)V + 16] = 9.0f;
            h_ci[(size_t)r * (size_t)NC + 0] = 0;  h_cv[(size_t)r * (size_t)NC + 0] = 10.0f;
            h_ci[(size_t)r * (size_t)NC + 1] = 0;  h_cv[(size_t)r * (size_t)NC + 1] = 10.0f; /* DUP! */
            h_ci[(size_t)r * (size_t)NC + 2] = 16; h_cv[(size_t)r * (size_t)NC + 2] = 9.0f;
        }
        REQUIRE_EQ(rad_memcpy_async(d_lg, h_lg.data(), (int64_t)(h_lg.size() * 4), stream), RAD_OK);
        REQUIRE_EQ(rad_memcpy_async(d_ci, h_ci.data(), (int64_t)(h_ci.size() * 4), stream), RAD_OK);
        REQUIRE_EQ(rad_memcpy_async(d_cv, h_cv.data(), (int64_t)(h_cv.size() * 4), stream), RAD_OK);
        REQUIRE_EQ(rad_memcpy_async(d_tc, g.token_class(), V, stream), RAD_OK);
        REQUIRE_EQ(rad_memcpy_async(d_lut, g.class_lut(), U * K * 4, stream), RAD_OK);
        REQUIRE_EQ(rad_memcpy_async(d_cs, g.class_is_script(), kRadMguardMaxClasses, stream), RAD_OK);

        RadTensor ta[9]{};
        set2(ta, 0, d_lg, RAD_F32, M, V);
        set2(ta, 1, d_ci, RAD_I32, M, NC);
        set2(ta, 2, d_cv, RAD_F32, M, NC);
        set2(ta, 3, d_gate, RAD_U32, M, kRadMguardGateWords);
        set2(ta, 4, d_desc, RAD_U32, M, kRadMguardRowDescWords);
        set1(ta, 5, d_cfg, RAD_U32, kRadMguardCfgWords);
        set1(ta, 6, d_tc, RAD_U8, V);
        set2(ta, 7, d_lut, RAD_F32, U, K);
        set1(ta, 8, d_cs, RAD_U8, kRadMguardMaxClasses);
        RadArgs aa{}; aa.t = ta; aa.n_t = 9; aa.p = ga.params(); aa.n_p = ga.n_params(); aa.world_size = 1;
        REQUIRE_EQ(ra.row->info->launch(&aa, stream), RAD_OK);

        RadMguardGate out_g[4]{};
        RadSampleParams out_sp[4]{};
        std::vector<float> out_lg((size_t)(M * V), 0.0f);
        REQUIRE_EQ(rad_memcpy_async(out_g, d_gate, (int64_t)sizeof(out_g), stream), RAD_OK);
        REQUIRE_EQ(rad_memcpy_async(out_sp, d_sp, (int64_t)sizeof(out_sp), stream), RAD_OK);
        REQUIRE_EQ(rad_memcpy_async(out_lg.data(), d_lg, (int64_t)(out_lg.size() * 4), stream), RAD_OK);
        REQUIRE_EQ(rad_stream_sync(stream), RAD_OK);

        CHECK_EQ(out_g[0].k_act, -1); /* 0.20 < tau_on */
        CHECK_EQ(out_g[1].k_act, 0);  /* child EMA 0.445 >= tau_on */
        CHECK(out_g[1].g > 0.0f);
        CHECK_EQ(out_g[2].k_act, -1); /* orphan child row zeroed on GPU! */
        CHECK_EQ(out_g[2].g, 0.0f);
        CHECK_EQ((uint32_t)out_sp[2].flags, (uint32_t)RAD_SP_GREEDY);
        CHECK_EQ(out_g[3].k_act, 0);
        CHECK(std::fabs(out_g[3].g - 1.0f) <= 1e-5f);
        /* Row 3 duplicate cand_idx {0, 0, 16}: EXACT 1x penalty (zero 2x / zero parallel race)! */
        const float exp_row3 = 10.0f + g.lut_penalty(0, 0);
        CHECK(std::fabs(out_lg[3 * V + 0] - exp_row3) <= 1e-4f);
        CHECK_EQ(out_lg[3 * V + 16], 9.0f);
        CHECK_EQ(out_lg[0 * V + 0], 10.0f);
        CHECK(out_lg[1 * V + 0] < 10.0f);
        CHECK_EQ(out_lg[2 * V + 0], 10.0f);

        /* Verify GPU shim rejects overlapping row pitch (lg_ld < n_vocab) on INOUT logits! */
        ta[0].stride[0] = V / 2;
        CHECK_EQ(ra.row->info->launch(&aa, stream), RAD_E_STRIDE);

        rad_stream_destroy(stream);
        rad_dev_free(d_hid, RAD_MEM_DEVICE); rad_dev_free(d_aproj, RAD_MEM_DEVICE);
        rad_dev_free(d_cfg, RAD_MEM_DEVICE); rad_dev_free(d_desc, RAD_MEM_DEVICE);
        rad_dev_free(d_sstat, RAD_MEM_DEVICE); rad_dev_free(d_rstat, RAD_MEM_DEVICE);
        rad_dev_free(d_gate, RAD_MEM_DEVICE); rad_dev_free(d_sp, RAD_MEM_DEVICE);
        rad_dev_free(d_lg, RAD_MEM_DEVICE); rad_dev_free(d_ci, RAD_MEM_DEVICE);
        rad_dev_free(d_cv, RAD_MEM_DEVICE); rad_dev_free(d_tc, RAD_MEM_DEVICE);
        rad_dev_free(d_lut, RAD_MEM_DEVICE); rad_dev_free(d_cs, RAD_MEM_DEVICE);
        ++tested_gpu_libs;
    }
    CHECK(tested_gpu_libs >= 1);
}
#endif

TEST(post_think_ema_reset_latches_on_token1_without_lag) {
    /* Reproduces English <think> -> </think> -> non-English answer token 1:
     * During English <think>, scores are near 0.0f for 10 steps (cold EMA). Without resetting EMA
     * at </think>, a strong target-language score (0.80) on token 1 only reaches
     * 0.35 * 0.80 = 0.28 < tau_on=0.42 (missing token 1!). With kRadMguardFlagResetState on the
     * post-</think> row (both root j=0 AND speculative child j=1), token 1 snaps ema = 0.80 >= 0.42
     * and latches immediately on token 1 identically to think=OFF! */
    const auto bytes = SyntheticFixture::build_bytes();
    MultilingualGuard g;
    REQUIRE_EQ(g.load_memory(bytes.data(), bytes.size(), "think_ema"), RAD_OK);

    const std::string ref_path = home() + "/kernels/libref.so";
    const std::string avx_path = home() + "/kernels/libavx.so";
    for (const std::string& libp : { ref_path, avx_path }) {
        Registry reg;
        reg.set_no_device_code(true);
        if (reg.load_plugin(libp, 0) < 0) {
            if (libp == ref_path) ARTIFACT_MISSING(libp);
            continue;
        }
        Geometry gg;
        gg.set_i("M", 2); gg.set_i("d_model", SyntheticFixture::D); gg.set_i("n_groups", SyntheticFixture::K);
        const Resolved rg = reg.resolve("sample_mguard_gate", gg, RAD_DOMAIN_HOST);
        REQUIRE(rg.row && rg.row->info && rg.row->info->launch);

        RadMguardCfg cfg{};
        cfg.tau_on = 0.42f; cfg.tau_off = 0.22f; cfg.scale_width = 0.25f;
        cfg.ema_alpha = 0.35f; cfg.margin_lo = 2.5f; cfg.margin_hi = 3.5f;
        cfg.switch_hysteresis = 0.10f; cfg.n_groups = SyntheticFixture::K;
        cfg.n_classes = SyntheticFixture::U; cfg.n_vocab = SyntheticFixture::V; cfg.logit_scale = 1.0f;

        /* Row 0: English <think> closing token (score = 0.0 -> EMA = 0.0, ema_init = 1).
         * Row 1 (spec child of row 0): Token 1 of German/Korean answer (score[0] = 0.80) WITH
         * kRadMguardFlagResetState set on child row 1! */
        std::vector<float> hid((size_t)(2 * SyntheticFixture::D), 0.0f);
        hid[1 * SyntheticFixture::D + 0] = 0.80f;
        std::vector<uint32_t> sstat((size_t)(2 * kRadMguardStateWords), 0u);
        std::vector<uint32_t> rstat((size_t)(2 * kRadMguardStateWords), 0u);
        RadMguardGate gates[2]{};
        RadSampleParams sps[2]{};

        RadMguardRowDesc desc[2]{};
        desc[0].seq_slot = 0; desc[0].parent_row = -1; desc[0].n_pos = 2; desc[0].top_k = 16;
        desc[0].flags = kRadMguardFlagResetState;
        desc[1].seq_slot = 0; desc[1].parent_row = 0;  desc[1].n_pos = 0; desc[1].top_k = 16;
        desc[1].flags = 0u; /* First WITHOUT ResetState: EMA = 0.35 * 0.80 = 0.28 < 0.42 -> lags! */

        RadTensor tg[9]{};
        auto set2 = [&](int idx, void* ptr, uint32_t dt, int64_t d0, int64_t d1) {
            tg[idx].data = ptr; tg[idx].dtype = dt; tg[idx].rank = 2;
            tg[idx].shape[0] = d0; tg[idx].shape[1] = d1;
            tg[idx].stride[0] = d1; tg[idx].stride[1] = 1;
        };
        auto set1 = [&](int idx, void* ptr, uint32_t dt, int64_t d0) {
            tg[idx].data = ptr; tg[idx].dtype = dt; tg[idx].rank = 1;
            tg[idx].shape[0] = d0; tg[idx].stride[0] = 1;
        };
        set2(0, hid.data(), RAD_F32, 2, SyntheticFixture::D);
        set2(1, const_cast<uint16_t*>(g.a_proj_bf16()), RAD_BF16, SyntheticFixture::K, SyntheticFixture::D);
        set1(2, &cfg, RAD_U32, kRadMguardCfgWords);
        set2(3, desc, RAD_U32, 2, kRadMguardRowDescWords);
        set2(4, sstat.data(), RAD_U32, 2, kRadMguardStateWords);
        set2(5, rstat.data(), RAD_U32, 2, kRadMguardStateWords);
        set2(6, gates, RAD_U32, 2, kRadMguardGateWords);
        set2(7, sps, RAD_U32, 2, (int64_t)(sizeof(RadSampleParams) / 4));
        RadArgs ag{}; ag.t = tg; ag.n_t = 9; ag.p = gg.params(); ag.n_p = gg.n_params(); ag.world_size = 1;

        REQUIRE_EQ(rg.row->info->launch(&ag, nullptr), RAD_OK);
        CHECK_EQ(gates[0].k_act, -1);
        CHECK_EQ(gates[1].k_act, -1); /* Without post-</think> reset, token 1 misses! */

        /* Now WITH post-</think> kRadMguardFlagResetState on row 1: latches immediately on token 1! */
        desc[1].flags = kRadMguardFlagResetState;
        REQUIRE_EQ(rg.row->info->launch(&ag, nullptr), RAD_OK);
        CHECK_EQ(gates[0].k_act, -1);
        CHECK_EQ(gates[1].k_act, 0);
        CHECK(std::fabs(gates[1].g - 1.0f) <= 1e-5f);
    }
}

} /* namespace */
} /* namespace rad */

RAD_TEST_MAIN()
