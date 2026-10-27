/* quant_ggml_test.cpp -- libquant's `ggml` quantiser through the plugin registry, read back
 * through the core's decoder.
 *
 * The quantiser claims its codes and scales are llama.cpp's own, at the commit vendor/UPSTREAM
 * names (06938ac12, ggml-quants.c built as ggml-base builds it): the same weights and imatrix
 * through llama.cpp's quantize_<type> and through this port give identical GGUF blocks for all
 * nineteen types, and llama.cpp's dequantize_row_<type> equals enc_decode_rows of these planes
 * value for value. llama.cpp's quantisers are not in this build, so bit_exact_against_llama_cpp
 * pins hashes of those planes for this file's inputs; any code or scale that moves fails there.
 * The error bounds carry margin and catch a wrong plane layout, which decodes to noise.
 */
#include "quant_fixture.h"
#include "format/ggml_planes.h"
#include "rad_planes.h"

#include <dlfcn.h>

#include <algorithm>
#include <cstdint>

using namespace rad;
using namespace qfix;

namespace {

struct Type {
    const char* name;
    const char* enc;        /* the canonical spelling of its encoding */
    bool        needs_im;   /* llama.cpp's search has no path without an imatrix */
    int64_t     block;      /* values one GGUF block covers */
    double      bound;      /* rel_err on every_type_decodes_within_its_bound's weight */
};

/* Bounds are 1.3x the larger of the plain and imatrix errors on that weight (its first 8 rows for
 * the iq1_* and iq2_* types, all 32 for the rest). Its 0.2% outliers
 * at 10x widen every block they land in, hence q4_0's error of 0.11 rather than the 0.07 a
 * clean Gaussian gives. */
const Type kTypes[] = {
    { "q4_0", "i4*f16[1x32]", false, 32, 0.141 },
    { "q4_1", "affine:codes=u4[1x1],scale=f16[1x32],min=f16[1x32]", false, 32, 0.110 },
    { "q5_0", "i5*f16[1x32]", false, 32, 0.073 },
    { "q5_1", "affine:codes=u5[1x1],scale=f16[1x32],min=f16[1x32]", false, 32, 0.053 },
    { "q8_0", "i8*f16[1x32]", false, 32, 0.0090 },
    { "q2_K", "affine:codes=u2[1x1],scale=u4[1x16],scale.1=f16[1x256],min=u4[1x16],"
              "min.1=f16[1x256]", false, 256, 0.407 },
    { "q3_K", "i3*i6[1x16]*f16[1x256]", false, 256, 0.223 },
    { "q4_K", "affine:codes=u4[1x1],scale=u6[1x32],scale.1=f16[1x256],min=u6[1x32],"
              "min.1=f16[1x256]", false, 256, 0.103 },
    { "q5_K", "affine:codes=u5[1x1],scale=u6[1x32],scale.1=f16[1x256],min=u6[1x32],"
              "min.1=f16[1x256]", false, 256, 0.052 },
    { "q6_K", "i6*i8[1x16]*f16[1x256]", false, 256, 0.028 },
    { "iq4_nl", "affine:codes=u4[1x1],table=i8{1x16},scale=f16[1x32]", false, 32, 0.116 },
    { "iq4_xs", "affine:codes=u4[1x1],table=i8{1x16},scale=i6[1x32],scale.1=f16[1x256]", false,
      256, 0.118 },
    { "iq2_xxs", "affine:codes=u8[1x8],grid=u8{256x8},signs=u1[1x1],scale=u5[1x32],"
                 "scale.1=f16[1x256],scale.2=f32[*x*]", true, 256, 0.558 },
    { "iq2_xs", "affine:codes=u9[1x8],grid=u8{512x8},signs=u1[1x1],scale=u5[1x16],"
                "scale.1=f16[1x256],scale.2=f32[*x*]", true, 256, 0.468 },
    { "iq2_s", "affine:codes=u10[1x8],grid=u8{1024x8},signs=u1[1x1],scale=u5[1x16],"
               "scale.1=f16[1x256],scale.2=f32[*x*]", false, 256, 0.429 },
    { "iq3_xxs", "affine:codes=u8[1x4],grid=u8{256x4},signs=u1[1x1],scale=u5[1x32],"
                 "scale.1=f16[1x256],scale.2=f32[*x*]", false, 256, 0.318 },
    { "iq3_s", "affine:codes=u9[1x4],grid=u8{512x4},signs=u1[1x1],scale=u5[1x32],"
               "scale.1=f16[1x256]", false, 256, 0.242 },
    { "iq1_s", "affine:codes=u11[1x8],grid=i8{2048x8},scale=u4[1x32],scale.1=f16[1x256],"
               "zero=bf16[1x32]", true, 256, 0.751 },
    { "iq1_m", "affine:codes=u11[1x8],grid=i8{2048x8},scale=u4[1x16],scale.1=f16[1x256],"
               "zero=bf16[1x8]", false, 256, 0.770 },
};

/* llama.cpp's iq1_* and iq2_* types, whose searches are exhaustive over a neighbour grid. */
bool grid_search(const Type& t) {
    return !std::strncmp(t.name, "iq1_", 4) || !std::strncmp(t.name, "iq2_", 4);
}

/* One `ggml` type through quant_fixture.h's quantise, `blk` rows per call (0: the quantiser's
 * own row_block, one row for `ggml`). */
Quantised quantise_ggml(const char* type, int64_t rows, int64_t cols, const std::vector<float>& w,
                        const float* imp, int64_t blk = 0) {
    Opts o;
    o.s("type", type);
    return quantise(quantizer("ggml"), o, "blk.0.ffn_down.weight", rows, cols, w, imp, blk);
}

/* A column importance as an imatrix holds one: positive, and uneven enough to steer a search. */
std::vector<float> importance(int64_t cols, uint64_t seed) {
    const std::vector<float> d = draw(cols, seed);
    std::vector<float> imp((size_t)cols);
    for (int64_t c = 0; c < cols; ++c) imp[(size_t)c] = 0.05f + 40.0f * std::fabs(d[(size_t)c]);
    return imp;
}

uint64_t fnv1a(const Quantised& q) {
    uint64_t h = 0xcbf29ce484222325ull;
    for (const auto& p : q.planes) h = fnv(p, h);
    return h;
}

/* The relative error under the imatrix's weighting: what a search given the imatrix minimises. */
double weighted_err(const std::vector<float>& w, const std::vector<float>& d,
                    const std::vector<float>& imp, int64_t cols) {
    double num = 0, den = 0;
    for (size_t i = 0; i < w.size(); ++i) {
        const double wi = imp[i % (size_t)cols], e = (double)w[i] - d[i];
        num += wi * e * e;
        den += wi * (double)w[i] * w[i];
    }
    return std::sqrt(num / den);
}

int encoding_status(const char* type, int64_t rows, int64_t cols, uint32_t rank = 2) {
    const RadQuantizerInfo* q = quantizer("ggml");
    Opts o;
    if (type) o.s("type", type);
    RadQuantWeight qw = weight_of("blk.0.attn_q.weight", rows, cols, nullptr);
    if (rank == 1) {
        qw.rank = 1;
        qw.shape[0] = cols;
    }
    RadEncoding e;
    return q->encoding(o.data(), o.n(), &qw, &e);
}

}  /* namespace */

TEST(ggml_writes_each_type_as_its_affine_planes) {
    NEED_LIBQUANT();
    const RadQuantizerInfo* q = quantizer("ggml");
    REQUIRE(q != nullptr);
    for (const Type& t : kTypes) {
        Opts o;
        o.s("type", t.name);
        const RadQuantWeight qw = weight_of("w", 4, 512, nullptr);
        RadEncoding e;
        REQUIRE_EQ(q->encoding(o.data(), o.n(), &qw, &e), RAD_OK);
        CHECK(rad_enc_valid(&e));
        CHECK_EQ(enc_name(e), std::string(t.enc));
        CHECK_EQ(q->row_block(o.data(), o.n(), &qw), (int64_t)1);
    }
}

/* The core cannot call libquant, so a GGUF is read through its own copy of the encodings
 * (core/format/ggml_planes.h); this holds every type of the copy to the quantiser's. */
TEST(the_reader_names_the_planes_the_quantiser_writes) {
    NEED_LIBQUANT();
    const RadQuantizerInfo* q = quantizer("ggml");
    REQUIRE(q != nullptr);
    for (const ggml_planes::Type& t : ggml_planes::kTypes) {
        Opts o;
        o.s("type", gguf_dtype(t.ggml)->name);
        const RadQuantWeight qw = weight_of("w", 4, 512, nullptr);
        RadEncoding written, read;
        REQUIRE_EQ(q->encoding(o.data(), o.n(), &qw, &written), RAD_OK);
        REQUIRE(ggml_plane_encoding(t.ggml, &read));
        CHECK_EQ(enc_name(read), enc_name(written));
        CHECK(rad_enc_equal(&read, &written));
    }
}

TEST(every_type_decodes_within_its_bound) {
    NEED_LIBQUANT();
    const int64_t C = 1024;
    const std::vector<float> w32 = draw(32 * C, 11, 10.0f);
    const std::vector<float> imp = importance(C, 12);
    for (const Type& t : kTypes) {
        /* The 1- and 2-bit grid types search llama.cpp's neighbour grids exhaustively, so they are
         * measured on the first 8 rows (8192 values) and the rest on all 32. */
        const int64_t R = grid_search(t) ? 8 : 32;
        const std::vector<float> w(w32.begin(), w32.begin() + R * C);
        double e[2] = { 0, 0 };
        for (int m = 0; m < 2; ++m) {
            if (m == 0 && t.needs_im) continue;
            Quantised qz = quantise_ggml(t.name, R, C, w, m ? imp.data() : nullptr, 8);
            REQUIRE_EQ(qz.status, RAD_OK);
            const std::vector<float> d = decode(qz, R, C);
            REQUIRE(!d.empty());
            e[m] = rel_err(w, d);
            CHECK(e[m] < t.bound);
        }
        std::fprintf(stderr, "    %-8s rel_err plain %.4f, imatrix %.4f\n", t.name, e[0], e[1]);
    }
}

TEST(the_imatrix_reaches_the_search) {
    NEED_LIBQUANT();
    /* With importances the search minimises the importance-weighted error, so every type that
     * has a search must lower it measurably (2.5-25% on this weight). q8_0 has no search
     * (llama.cpp rounds to nearest either way) and must not change at all. */
    const int64_t R = 32, C = 1024;
    const std::vector<float> w = draw(R * C, 11, 10.0f);
    const std::vector<float> imp = importance(C, 12);
    for (const Type& t : kTypes) {
        if (t.needs_im) continue;
        Quantised a = quantise_ggml(t.name, R, C, w, nullptr, 8);
        Quantised b = quantise_ggml(t.name, R, C, w, imp.data(), 8);
        REQUIRE_EQ(a.status, RAD_OK);
        REQUIRE_EQ(b.status, RAD_OK);
        if (!std::strcmp(t.name, "q8_0")) {
            CHECK(a.planes == b.planes);
            continue;
        }
        const double ea = weighted_err(w, decode(a, R, C), imp, C);
        const double eb = weighted_err(w, decode(b, R, C), imp, C);
        CHECK(eb < 0.99 * ea);
    }
}

TEST(q8_0_is_round_to_nearest_against_amax_over_127) {
    NEED_LIBQUANT();
    /* One format restated from its definition rather than from the port: without an imatrix,
     * llama.cpp's q8_0 is d = amax/127, code roundf(x * (1/d)), d stored as f16. */
    const int64_t R = 4, C = 256;
    const std::vector<float> w = draw(R * C, 21, 6.0f);
    Quantised q = quantise_ggml("q8_0", R, C, w, nullptr);
    REQUIRE_EQ(q.status, RAD_OK);
    int off = 0;
    for (int64_t r = 0; r < R; ++r)
        for (int64_t b = 0; b < C / 32; ++b) {
            float amax = 0;
            const float* x = w.data() + r * C + 32 * b;
            for (int64_t j = 0; j < 32; ++j) amax = std::fmax(amax, std::fabs(x[j]));
            const float d = amax / 127, id = d ? 1.0f / d : 0.0f;
            uint16_t s;
            std::memcpy(&s, q.planes[1].data() + 2 * (r * (C / 32) + b), 2);
            off += s != rad_f32_to_f16(d);
            for (int64_t j = 0; j < 32; ++j) {
                const int8_t code = (int8_t)q.planes[0][(size_t)(r * C + 32 * b + j)];
                off += code != (int8_t)std::roundf(x[j] * id);
            }
        }
    CHECK_EQ(off, 0);
}

TEST(quantisation_is_deterministic_and_rows_are_independent) {
    NEED_LIBQUANT();
    /* A row's planes do not depend on which call carried it, nor on the thread that ran it. */
    const int64_t R = 12, C = 768;
    const std::vector<float> w = draw(R * C, 31, 10.0f);
    const std::vector<float> imp = importance(C, 32);
    for (const char* t : { "q4_K", "q5_1", "iq4_xs", "iq2_xxs", "iq3_s", "iq1_m" }) {
        Quantised one = quantise_ggml(t, R, C, w, imp.data(), 1);
        Quantised odd = quantise_ggml(t, R, C, w, imp.data(), 5);
        Quantised all = quantise_ggml(t, R, C, w, imp.data(), R);
        Quantised again = quantise_ggml(t, R, C, w, imp.data(), R);
        REQUIRE_EQ(one.status, RAD_OK);
        CHECK(one.planes == odd.planes);
        CHECK(one.planes == all.planes);
        CHECK(all.planes == again.planes);
    }
}

TEST(bit_exact_against_llama_cpp) {
    NEED_LIBQUANT();
    /* FNV-1a of every plane's bytes, in plane order, for the [8 x 512] weight below without (0)
     * and with (1) the importances below; each confirmed equal to llama.cpp's own blocks and
     * dequantisation (see the file header). */
    struct Pin { const char* type; int imatrix; uint64_t fnv; };
    const Pin kPins[] = {
        { "q4_0", 0, 0xafebf0225eb23c08ull },    { "q4_0", 1, 0x249e07415953dc83ull },
        { "q4_1", 0, 0x249f8507ccb28e84ull },    { "q4_1", 1, 0x861511021f1487d2ull },
        { "q5_0", 0, 0x68804fa0a750a161ull },    { "q5_0", 1, 0xe6de81cdcfa44e86ull },
        { "q5_1", 0, 0x2d8c51fe36496843ull },    { "q5_1", 1, 0xbd0ad8622f10a79eull },
        { "q8_0", 0, 0xe7fcb3f3b4ac3c32ull },    { "q8_0", 1, 0xe7fcb3f3b4ac3c32ull },
        { "q2_K", 0, 0x4126a37ae0eee6b7ull },    { "q2_K", 1, 0x6787af0669a459deull },
        { "q3_K", 0, 0xeda92060a51bdbd8ull },    { "q3_K", 1, 0x6bfc5154fab3c858ull },
        { "q4_K", 0, 0x1d7b53e854a01425ull },    { "q4_K", 1, 0x162638ae5f75f636ull },
        { "q5_K", 0, 0xd3ad81aef94faccdull },    { "q5_K", 1, 0x35ede462bc992c26ull },
        { "q6_K", 0, 0x27555bd1e0400234ull },    { "q6_K", 1, 0xa66725529adadf63ull },
        { "iq4_nl", 0, 0x9a5857bd0a27cf6eull },  { "iq4_nl", 1, 0xeda63216d5ce2c6bull },
        { "iq4_xs", 0, 0xe563a372ddd7506full },  { "iq4_xs", 1, 0x9b31075d3303262bull },
        { "iq2_xxs", 1, 0xd86fa2fa5fd2ecb3ull }, { "iq2_xs", 1, 0x5dcb565c62932519ull },
        { "iq2_s", 0, 0x892bc05ac8bbf27bull },   { "iq2_s", 1, 0x3a60de31653861e1ull },
        { "iq3_xxs", 0, 0xb7bb19b90de20079ull }, { "iq3_xxs", 1, 0xc0f103a573450456ull },
        { "iq3_s", 0, 0x7feeb3c566708bebull },   { "iq3_s", 1, 0xae2be8d72969b54aull },
        { "iq1_s", 1, 0xd527fc0b9d1bbb0aull },
        { "iq1_m", 0, 0xba4b5b012fb32412ull },   { "iq1_m", 1, 0x691e880c1d50e84dull },
    };
    const int64_t R = 8, C = 512;
    const std::vector<float> w = draw(R * C, 0x6a6, 8.0f);
    const std::vector<float> imp = importance(C, 0x1b1);
    for (const Pin& p : kPins) {
        Quantised q = quantise_ggml(p.type, R, C, w, p.imatrix ? imp.data() : nullptr);
        REQUIRE_EQ(q.status, RAD_OK);
        const uint64_t h = fnv1a(q);
        if (h != p.fnv)
            std::fprintf(stderr, "    %s imatrix=%d: fnv 0x%016llx, pinned 0x%016llx\n", p.type,
                         p.imatrix, (unsigned long long)h, (unsigned long long)p.fnv);
        CHECK(h == p.fnv);
    }
}

TEST(the_shared_planes_hold_llama_cpps_tables) {
    NEED_LIBQUANT();
    const int64_t R = 2, C = 256;
    const std::vector<float> w = draw(R * C, 41);
    const std::vector<float> imp = importance(C, 42);
    /* kvalues_iq4nl */
    Quantised nl = quantise_ggml("iq4_nl", R, C, w, nullptr);
    REQUIRE_EQ(nl.status, RAD_OK);
    const int8_t kv[16] = { -127, -104, -83, -65, -49, -35, -22, -10,
                            1, 13, 25, 38, 53, 69, 89, 113 };
    REQUIRE_EQ(nl.planes[1].size(), (size_t)16);
    CHECK(std::memcmp(nl.planes[1].data(), kv, 16) == 0);
    /* iq2xxs_grid[0] and [255], iq3xxs_grid[1], iq1s_grid[0] and [2047], and the per-tensor 1/8
     * and 1/4 */
    Quantised x2 = quantise_ggml("iq2_xxs", R, C, w, imp.data());
    Quantised x3 = quantise_ggml("iq3_xxs", R, C, w, nullptr);
    Quantised s1 = quantise_ggml("iq1_s", R, C, w, imp.data());
    REQUIRE_EQ(x2.status, RAD_OK);
    REQUIRE_EQ(x3.status, RAD_OK);
    REQUIRE_EQ(s1.status, RAD_OK);
    const uint8_t g2_0[8] = { 8, 8, 8, 8, 8, 8, 8, 8 };
    const uint8_t g2_255[8] = { 8, 25, 8, 8, 25, 43, 43, 43 };
    CHECK(std::memcmp(x2.planes[1].data(), g2_0, 8) == 0);
    CHECK(std::memcmp(x2.planes[1].data() + 255 * 8, g2_255, 8) == 0);
    const uint8_t g3_1[4] = { 20, 4, 4, 4 };
    CHECK(std::memcmp(x3.planes[1].data() + 4, g3_1, 4) == 0);
    const int8_t g1_0[8] = { -1, -1, -1, -1, -1, -1, -1, -1 };
    const int8_t g1_last[8] = { 1, 1, 1, 1, 1, 1, 1, 1 };
    CHECK(std::memcmp(s1.planes[1].data(), g1_0, 8) == 0);
    CHECK(std::memcmp(s1.planes[1].data() + 2047 * 8, g1_last, 8) == 0);
    float k2, k3;
    std::memcpy(&k2, x2.planes[5].data(), 4);
    std::memcpy(&k3, x3.planes[5].data(), 4);
    CHECK_EQ(k2, 0.125f);
    CHECK_EQ(k3, 0.25f);
}

TEST(a_weight_the_type_cannot_tile_is_declined) {
    NEED_LIBQUANT();
    CHECK_EQ(encoding_status("q4_0", 4, 96), RAD_OK);
    CHECK_EQ(encoding_status("q4_0", 4, 100), RAD_E_UNSUPPORTED);
    CHECK_EQ(encoding_status("q4_K", 4, 512), RAD_OK);
    CHECK_EQ(encoding_status("q4_K", 4, 512 + 32), RAD_E_UNSUPPORTED);
    CHECK_EQ(encoding_status("iq4_nl", 4, 2880), RAD_OK);
    CHECK_EQ(encoding_status("iq4_xs", 4, 2880), RAD_E_UNSUPPORTED);
    /* a vector is declined, not an error */
    CHECK_EQ(encoding_status("q8_0", 1, 256, 1), RAD_E_UNSUPPORTED);
}

TEST(a_type_is_named_in_any_case_and_an_unknown_one_is_an_error) {
    NEED_LIBQUANT();
    CHECK_EQ(encoding_status("Q4_K", 4, 256), RAD_OK);
    CHECK_EQ(encoding_status("IQ2_XXS", 4, 256), RAD_OK);
    CHECK_EQ(encoding_status("q4_9", 4, 256), RAD_E_INVAL);
    CHECK_EQ(encoding_status("q4", 4, 256), RAD_E_INVAL);
    CHECK_EQ(encoding_status(nullptr, 4, 256), RAD_E_INVAL);
    const int64_t R = 3, C = 256;
    const std::vector<float> w = draw(R * C, 51);
    Quantised a = quantise_ggml("q4_K", R, C, w, nullptr);
    Quantised b = quantise_ggml("Q4_k", R, C, w, nullptr);
    REQUIRE_EQ(a.status, RAD_OK);
    REQUIRE_EQ(b.status, RAD_OK);
    CHECK(rad_enc_equal(&a.enc, &b.enc));
    CHECK(a.planes == b.planes);
}

TEST(the_imatrix_types_refuse_to_run_without_one) {
    NEED_LIBQUANT();
    const int64_t R = 2, C = 256;
    const std::vector<float> w = draw(R * C, 61);
    for (const Type& t : kTypes) {
        /* the encoding is asked at declare, where there is never an imatrix, so it answers */
        CHECK_EQ(encoding_status(t.name, R, C), RAD_OK);
        Quantised q = quantise_ggml(t.name, R, C, w, nullptr);
        CHECK_EQ(q.status, t.needs_im ? RAD_E_INVAL : RAD_OK);
    }
}

TEST(quantize_refuses_rows_outside_the_weight) {
    NEED_LIBQUANT();
    const RadQuantizerInfo* q = quantizer("ggml");
    Opts o;
    o.s("type", "q8_0");
    const RadQuantWeight qw = weight_of("w", 4, 64, nullptr);
    std::vector<float> src(5 * 64, 0.5f);
    std::vector<uint8_t> codes(5 * 64), scale(5 * 2 * 2);
    void* pp[2] = { codes.data(), scale.data() };
    CHECK_EQ(q->quantize(o.data(), o.n(), &qw, src.data(), 2, 3, pp), RAD_E_SHAPE);
    CHECK_EQ(q->quantize(o.data(), o.n(), &qw, src.data(), -1, 1, pp), RAD_E_SHAPE);
    CHECK_EQ(q->quantize(o.data(), o.n(), &qw, src.data(), 0, 4, pp), RAD_OK);
}

namespace {

/* The row `name` of a kernel plugin, null when it has none. */
const RadKernelInfo* row_of(void* so, const char* name) {
    const auto count = (int (*)(void))dlsym(so, "rad_kernel_count");
    const auto at = (const RadKernelInfo* (*)(int))dlsym(so, "rad_kernel_at");
    if (!count || !at) return nullptr;
    for (int i = 0; i < count(); ++i)
        if (std::strcmp(at(i)->name, name) == 0) return at(i);
    return nullptr;
}

/* A dense row-major tensor over `d`. */
RadTensor tensor(void* d, uint32_t dt, std::initializer_list<int64_t> s) {
    RadTensor t{};
    t.data = d;
    t.dtype = dt;
    for (int64_t e : s) t.shape[t.rank++] = e;
    int64_t st = 1;
    for (int i = (int)t.rank - 1; i >= 0; --i) {
        t.stride[i] = st;
        st *= t.shape[i];
    }
    return t;
}

/* Every plane of `w` over a [rows, cols] weight, in encoding order, as the loader hands them. */
std::vector<RadTensor> planes_of(Quantised& w, int64_t rows, int64_t cols) {
    std::vector<RadTensor> pl;
    for (int i = 0; i < w.enc.n_planes; ++i) {
        int64_t pr = 0, pc = 0;
        rad_enc_plane_dims(&w.enc.plane[i], rows, cols, &pr, &pc);
        pl.push_back(tensor(w.planes[(size_t)i].data(), w.enc.plane[i].dtype, { pr, pc }));
    }
    return pl;
}

}  /* namespace */

/* libref's gemm_nt_q row at q8_0a16, q4_ka16 and q6_ka16 over the quantiser's own planes: the
 * layout hooks store the codes in the reference form and b_scale as the engine hands it over, the
 * planes joined where there are several, and the product over that is the product over the
 * reference form the core's selection reader gives a tool, to the bit, and the core decoder's
 * weight against an exact f16 activation, summed in double. N = 40 and M = 13 are not multiples of
 * anything; K = 512 is two superblocks. */
TEST(ggml_libref_gemm_reads_the_planes_as_the_decode_does) {
    NEED_LIBQUANT();
    const std::string lib = home() + "/kernels/libref.so";
    void* so = dlopen(lib.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!so) ARTIFACT_MISSING(lib + " (does not load: " + dlerror() + ")");
    const RadKernelInfo* k = row_of(so, "ref_gemm_nt_q");
    REQUIRE(k && k->layout && k->relayout && k->unrelayout && k->opd_shape && k->launch);

    struct Form {
        const char* type;
        const char* dtype;
        int64_t     group;
        uint32_t    codes;      /* the reference form's dtype for b */
        std::vector<int> scales;      /* b_scale's planes */
        std::vector<int> not_scales;  /* a selection b_scale refuses */
    };
    const Form forms[3] = {
        { "q8_0", "q8_0a16", 32, RAD_I8, { 1 }, { 0, 1 } },
        { "q4_K", "q4_ka16", 32, RAD_U8, { 1, 2, 3, 4 }, { 1, 2, 3 } },
        { "q6_K", "q6_ka16", 16, RAD_I8, { 1, 2 }, { 2, 1 } },
    };
    const int64_t M = 13, N = 40, K = 512;
    Quantised w[3];
    std::vector<RadTensor> planes[3];
    for (int f = 0; f < 3; ++f) {
        w[f] = quantise_ggml(forms[f].type, N, K, draw(N * K, 71 + (uint64_t)f, 8.0f), nullptr);
        REQUIRE_EQ(w[f].status, RAD_OK);
        planes[f] = planes_of(w[f], N, K);
    }
    auto pick = [&](int f, const std::vector<int>& sel) {
        std::vector<RadTensor> p;
        for (int i : sel) p.push_back(planes[f][(size_t)i]);
        return p;
    };
    auto logical = [&](int f, const std::vector<int>& sel, uint32_t dt, int64_t n, void* out) {
        std::vector<int64_t> rows, cols;
        std::vector<const void*> data;
        for (int i : sel) {
            const RadTensor& pl = planes[f][(size_t)i];
            rows.push_back(pl.shape[0]);
            cols.push_back(pl.shape[1]);
            data.push_back(pl.data);
        }
        return enc_selection_logical(w[f].enc, sel.data(), (int)sel.size(), rows.data(),
                                     cols.data(), data.data(), dt, n, out, nullptr);
    };

    for (int f = 0; f < 3; ++f) {
        const Form& fm = forms[f];
        const std::vector<float> wd = decode(w[f], N, K);
        REQUIRE_EQ(wd.size(), (size_t)(N * K));
        Opts g;
        g.i("M", M).i("N", N).i("K", K).i("group", fm.group).s("dtype", fm.dtype);

        const int csel[1] = { 0 };
        const std::vector<RadTensor> cp = pick(f, { 0 }), sp = pick(f, fm.scales);
        /* b_scale over several planes is stored joined, Q8_0's one plane as it is */
        const bool joined = fm.scales.size() > 1;
        RadLayout lc{}, ls{};
        REQUIRE_EQ(k->layout(g.data(), g.n(), 2, &w[f].enc, csel, cp.data(), 1, &lc), (int)RAD_OK);
        REQUIRE_EQ(k->layout(g.data(), g.n(), 3, &w[f].enc, fm.scales.data(), sp.data(),
                             (int)sp.size(), &ls),
                   joined ? (int)RAD_OK : (int)RAD_E_UNSUPPORTED);
        REQUIRE_EQ(lc.bytes, N * K);
        RadOpdDesc ds{};
        REQUIRE_EQ(k->opd_shape(g.data(), g.n(), 3, &ds), (int)RAD_OK);
        CHECK_EQ(ds.dtype, (uint32_t)RAD_F32);
        const int64_t spr = ds.shape[1];
        bool minimum = false;
        for (int i : fm.scales)
            minimum = minimum || std::strncmp(w[f].enc.plane[i].role, "min", 3) == 0;
        CHECK_EQ(spr, K / fm.group * (minimum ? 2 : 1));
        std::vector<uint8_t> b((size_t)lc.bytes);
        std::vector<uint8_t> bs = joined ? std::vector<uint8_t>((size_t)ls.bytes) : w[f].planes[1];
        REQUIRE_EQ(k->relayout(g.data(), g.n(), 2, &w[f].enc, csel, cp.data(), 1, b.data(),
                               lc.bytes),
                   (int)RAD_OK);
        if (joined) {
            CHECK(ls.tag && std::strcmp(ls.tag, RAD_PLANES_TAG) == 0);
            REQUIRE_EQ(k->relayout(g.data(), g.n(), 3, &w[f].enc, fm.scales.data(), sp.data(),
                                   (int)sp.size(), bs.data(), ls.bytes),
                       (int)RAD_OK);
        }

        /* the core's selection reader hands a tool the codes as stored, and the products */
        std::vector<uint8_t> lb(b.size());
        std::vector<float> lbs((size_t)(N * spr));
        CHECK_EQ(logical(f, { 0 }, fm.codes, N * K, lb.data()), (int)RAD_OK);
        CHECK(lb == b);
        CHECK_EQ(logical(f, fm.scales, RAD_F32, (int64_t)lbs.size(), lbs.data()), (int)RAD_OK);

        /* the stored codes pack back to their plane, and the joined scales to theirs */
        std::vector<uint8_t> back(w[f].planes[0].size());
        const RadTensor bt = tensor(back.data(), w[f].enc.plane[0].dtype, { N, K });
        REQUIRE_EQ(k->unrelayout(g.data(), g.n(), 2, &w[f].enc, csel, b.data(), lc.bytes, &bt, 1),
                   (int)RAD_OK);
        CHECK(back == w[f].planes[0]);
        if (joined) {
            std::vector<std::vector<uint8_t>> sback;
            std::vector<RadTensor> st = sp;
            for (int i : fm.scales) sback.emplace_back(w[f].planes[(size_t)i].size(), 0xA5);
            for (size_t i = 0; i < st.size(); ++i) st[i].data = sback[i].data();
            REQUIRE_EQ(k->unrelayout(g.data(), g.n(), 3, &w[f].enc, fm.scales.data(), bs.data(),
                                     ls.bytes, st.data(), (int)st.size()),
                       (int)RAD_OK);
            for (size_t i = 0; i < st.size(); ++i)
                CHECK(sback[i] == w[f].planes[(size_t)fm.scales[i]]);
        }

        /* the shape hook describes the codes as stored */
        RadOpdDesc d{};
        REQUIRE_EQ(k->opd_shape(g.data(), g.n(), 2, &d), (int)RAD_OK);
        CHECK_EQ(d.dtype, lc.dtype);
        CHECK_EQ(d.shape[1], lc.shape[1]);

        /* a quarter-step activation f16 holds exactly; b_scale once as the engine hands it, at the
         * view's declared extents ([N, K] over several planes, Q8_0's plane as it is), and once as
         * a tool does, the products */
        std::vector<uint16_t> a((size_t)(M * K));
        for (int64_t i = 0; i < M * K; ++i)
            a[(size_t)i] = rad_f32_to_f16(0.25f * (float)((i * 7) % 27 - 13));
        auto launch = [&](const RadTensor& scales, std::vector<float>* y) {
            y->assign((size_t)(M * N), NAN);
            RadTensor t[7] = { tensor(a.data(), RAD_F16, { M, K }),
                               RadTensor{},
                               tensor(b.data(), fm.codes, { N, K }),
                               scales,
                               tensor(y->data(), RAD_F32, { M, N }),
                               RadTensor{},
                               RadTensor{} };
            RadArgs args{};
            args.t = t;
            args.n_t = 7;
            args.p = g.data();
            args.n_p = g.n();
            return k->launch(&args, nullptr);
        };
        std::vector<float> y, yl;
        REQUIRE_EQ(launch(tensor(bs.data(), sp[0].dtype, { N, joined ? K : K / fm.group }), &y),
                   (int)RAD_OK);
        REQUIRE_EQ(launch(tensor(lbs.data(), RAD_F32, { N, spr }), &yl), (int)RAD_OK);
        CHECK(std::memcmp(y.data(), yl.data(), y.size() * sizeof(float)) == 0);

        double err = 0, mag = 0;
        for (int64_t m = 0; m < M; ++m)
            for (int64_t n = 0; n < N; ++n) {
                double r = 0;
                for (int64_t c = 0; c < K; ++c)
                    r += (double)rad_f16_to_f32(a[(size_t)(m * K + c)]) *
                         (double)wd[(size_t)(n * K + c)];
                err = std::max(err, std::fabs((double)y[(size_t)(m * N + n)] - r));
                mag = std::max(mag, std::fabs(r));
            }
        CHECK(mag > 0);
        CHECK(err <= 1e-5 * mag);

        /* a selection b_scale does not take, another form's encoding and another group (the dense
         * rows' 128) are the row's refusals */
        const std::vector<RadTensor> np = pick(f, fm.not_scales);
        CHECK_EQ(k->layout(g.data(), g.n(), 3, &w[f].enc, fm.not_scales.data(), np.data(),
                           (int)np.size(), &ls),
                 (int)RAD_E_DTYPE);
        const int other = (f + 1) % 3;
        CHECK_EQ(k->layout(g.data(), g.n(), 2, &w[other].enc, csel, pick(other, { 0 }).data(), 1,
                           &lc),
                 (int)RAD_E_DTYPE);
        Opts g128;
        g128.i("M", M).i("N", N).i("K", K).i("group", 128).s("dtype", fm.dtype);
        CHECK_EQ(k->layout(g128.data(), g128.n(), 2, &w[f].enc, csel, cp.data(), 1, &lc),
                 (int)RAD_E_DTYPE);
        CHECK_EQ(k->opd_shape(g128.data(), g128.n(), 3, &ds), (int)RAD_E_UNSUPPORTED);
    }
    dlclose(so);
}

/* libref's logits_gemm and embed_lookup over a Q8_0, Q4_K and Q6_K table as the quantiser writes
 * it, every plane selected in encoding order. Both rows' layout hooks join it to the same bytes, so
 * a table tied to its head is one stored weight, and the joined form inverts to the planes. Over
 * the joined table the head's product is its product over the core decoder's f32 head to the bit,
 * the reference rad-kbench's oracle builds when a device row stores the head
 * (core/runtime/oracle.cpp), and the gather is the plain row's gather over the decode stored as a
 * bf16 table, to the bit, at mult 1 and at another mult; ids of -1 and outside this rank's slice
 * (vocab_offset 7) give zero rows. libavx refuses every such table at embed_lookup and the two
 * K-quant heads, so it serves no band of them, and its Q8_0 head reads the joined table within
 * logits_gemm's bf16 tolerance of the decode's product; libref refuses a K-quant it does not join
 * and a scale chain out of order. V = 40 rows of E = 512 (two superblocks), M = 13 head rows. */
TEST(ggml_libref_head_and_gather_read_the_joined_table_as_the_decode_does) {
    NEED_LIBQUANT();
    const std::string ref_lib = home() + "/kernels/libref.so";
    const std::string avx_lib = home() + "/kernels/libavx.so";
    void* rso = dlopen(ref_lib.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!rso) ARTIFACT_MISSING(ref_lib + " (does not load: " + dlerror() + ")");
    void* aso = dlopen(avx_lib.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!aso) {
        const std::string why = dlerror();
        dlclose(rso);
        ARTIFACT_MISSING(avx_lib + " (does not load: " + why + ")");
    }
    const RadKernelInfo* head = row_of(rso, "ref_logits_gemm");
    const RadKernelInfo* gather = row_of(rso, "ref_embed_lookup");
    const RadKernelInfo* avx_head = row_of(aso, "avx_logits_gemm");
    const RadKernelInfo* avx_gather = row_of(aso, "avx_embed_lookup");
    REQUIRE(head && head->layout && head->relayout && head->unrelayout && head->launch);
    REQUIRE(gather && gather->layout && gather->relayout && gather->launch);
    REQUIRE(avx_head && avx_head->layout && avx_head->launch && avx_gather && avx_gather->layout);

    const int64_t V = 40, E = 512, M = 13, voff = 7;
    Opts g;
    g.i("M", M).i("n_vocab", V).i("n_embd", E).s("dtype", "bf16");

    /* a bf16 activation of either sign over several octaves, exact as stored */
    const std::vector<float> xd = draw(M * E, 5, 8.0f);
    std::vector<uint16_t> x((size_t)(M * E));
    for (int64_t i = 0; i < M * E; ++i) rad_store_f32(x.data(), RAD_BF16, i, xd[(size_t)i]);
    auto logits = [&](const RadKernelInfo* row, const RadTensor& t, std::vector<float>* y) {
        y->assign((size_t)(M * V), NAN);
        RadTensor ts[3] = { tensor(x.data(), RAD_BF16, { M, E }), t,
                            tensor(y->data(), RAD_F32, { M, V }) };
        RadArgs args{};
        args.t = ts;
        args.n_t = 3;
        args.p = g.data();
        args.n_p = g.n();
        return row->launch(&args, nullptr);
    };
    /* global ids: padding, the slice's first and last row, rows inside it, and ids below and past
     * the slice */
    std::vector<int32_t> ids = { -1, 7, 46, 20, 33, 3, 47, 12, 7, 29 };
    const int64_t I = (int64_t)ids.size();
    auto gathered = [&](const RadTensor& wte, double mult, std::vector<uint16_t>* out) {
        Opts gp;
        gp.i("M", I).i("n_vocab", V).i("n_embd", E).i("vocab_offset", voff).s("dtype", "bf16");
        if (mult != 1.0) gp.f("mult", mult);
        out->assign((size_t)(I * E), 0xFFFF);
        RadTensor ts[3] = { tensor(ids.data(), RAD_I32, { I }), wte,
                            tensor(out->data(), RAD_BF16, { I, E }) };
        RadArgs args{};
        args.t = ts;
        args.n_t = 3;
        args.p = gp.data();
        args.n_p = gp.n();
        return gather->launch(&args, nullptr);
    };

    for (const char* type : { "q8_0", "q4_K", "q6_K" }) {
        const bool kquant = std::strcmp(type, "q8_0") != 0;
        Quantised w = quantise_ggml(type, V, E, draw(V * E, 91, 8.0f), nullptr);
        REQUIRE_EQ(w.status, RAD_OK);
        const int n = w.enc.n_planes;
        std::vector<int> sel;
        for (int i = 0; i < n; ++i) sel.push_back(i);
        const std::vector<RadTensor> planes = planes_of(w, V, E);

        RadLayout lay{}, lt{};
        REQUIRE_EQ(head->layout(g.data(), g.n(), 1, &w.enc, sel.data(), planes.data(), n, &lay),
                   (int)RAD_OK);
        REQUIRE_EQ(gather->layout(g.data(), g.n(), 1, &w.enc, sel.data(), planes.data(), n, &lt),
                   (int)RAD_OK);
        CHECK(lay.tag && std::strcmp(lay.tag, RAD_PLANES_TAG) == 0);
        REQUIRE_EQ(lt.bytes, lay.bytes);
        std::vector<uint8_t> joined((size_t)lay.bytes), tied((size_t)lt.bytes);
        REQUIRE_EQ(head->relayout(g.data(), g.n(), 1, &w.enc, sel.data(), planes.data(), n,
                                  joined.data(), lay.bytes),
                   (int)RAD_OK);
        REQUIRE_EQ(gather->relayout(g.data(), g.n(), 1, &w.enc, sel.data(), planes.data(), n,
                                    tied.data(), lt.bytes),
                   (int)RAD_OK);
        CHECK(tied == joined);
        std::vector<std::vector<uint8_t>> back;
        std::vector<RadTensor> bt = planes;
        for (int i = 0; i < n; ++i) back.emplace_back(w.planes[(size_t)i].size(), 0xA5);
        for (int i = 0; i < n; ++i) bt[(size_t)i].data = back[(size_t)i].data();
        REQUIRE_EQ(head->unrelayout(g.data(), g.n(), 1, &w.enc, sel.data(), joined.data(),
                                    lay.bytes, bt.data(), n),
                   (int)RAD_OK);
        for (int i = 0; i < n; ++i) CHECK(back[(size_t)i] == w.planes[(size_t)i]);

        /* the joined table as the engine hands it, at its declared shape, and its decode */
        const RadTensor jt = tensor(joined.data(), lay.dtype, { V, E });
        std::vector<float> wd = decode(w, V, E), yj, yd;
        REQUIRE_EQ(wd.size(), (size_t)(V * E));
        REQUIRE_EQ(logits(head, jt, &yj), (int)RAD_OK);
        REQUIRE_EQ(logits(head, tensor(wd.data(), RAD_F32, { V, E }), &yd), (int)RAD_OK);
        CHECK(std::memcmp(yj.data(), yd.data(), yj.size() * sizeof(float)) == 0);
        double mag = 0;
        for (float v : yj) mag = std::max(mag, (double)std::fabs(v));
        CHECK(std::isfinite(mag) && mag > 0);

        std::vector<uint16_t> wb((size_t)(V * E));
        for (int64_t i = 0; i < V * E; ++i) rad_store_f32(wb.data(), RAD_BF16, i, wd[(size_t)i]);
        for (const double mult : { 1.0, 1.7 }) {
            std::vector<uint16_t> xj, xb;
            REQUIRE_EQ(gathered(jt, mult, &xj), (int)RAD_OK);
            REQUIRE_EQ(gathered(tensor(wb.data(), RAD_BF16, { V, E }), mult, &xb), (int)RAD_OK);
            CHECK(xj == xb);
            int64_t zero_rows = 0, live = 0;
            for (int64_t m = 0; m < I; ++m) {
                bool zero = true;
                for (int64_t i = 0; i < E; ++i)
                    zero = zero && (xj[(size_t)(m * E + i)] & 0x7FFF) == 0;
                const int64_t id = ids[(size_t)m] - voff;
                if (id < 0 || id >= V) zero_rows += zero;
                else live += !zero;
            }
            CHECK_EQ(zero_rows, (int64_t)3);
            CHECK_EQ(live, (int64_t)7);
        }

        RadLayout al{};
        CHECK_EQ(avx_head->layout(g.data(), g.n(), 1, &w.enc, sel.data(), planes.data(), n, &al),
                 kquant ? (int)RAD_E_DTYPE : (int)RAD_OK);
        if (!kquant) {
            /* rad-kbench's logits_gemm tolerance at bf16, rel_l2 8e-3 */
            std::vector<float> ya;
            REQUIRE_EQ(logits(avx_head, jt, &ya), (int)RAD_OK);
            double num = 0, den = 0;
            for (size_t i = 0; i < ya.size(); ++i) {
                const double d = (double)ya[i] - (double)yd[i];
                num += d * d;
                den += (double)yd[i] * (double)yd[i];
            }
            CHECK(den > 0 && std::sqrt(num / den) <= 8e-3);
        }
        CHECK_EQ(avx_gather->layout(g.data(), g.n(), 1, &w.enc, sel.data(), planes.data(), n, &al),
                 (int)RAD_E_DTYPE);
        if (kquant) {
            /* the scale chain's two levels swapped */
            std::vector<int> swapped = sel;
            std::swap(swapped[1], swapped[2]);
            std::vector<RadTensor> sp;
            for (int i : swapped) sp.push_back(planes[(size_t)i]);
            CHECK_EQ(head->layout(g.data(), g.n(), 1, &w.enc, swapped.data(), sp.data(), n, &al),
                     (int)RAD_E_DTYPE);
            CHECK_EQ(gather->layout(g.data(), g.n(), 1, &w.enc, swapped.data(), sp.data(), n, &al),
                     (int)RAD_E_DTYPE);
        }
    }

    /* a K-quant libref does not join */
    Quantised q5 = quantise_ggml("q5_K", V, E, draw(V * E, 92, 8.0f), nullptr);
    REQUIRE_EQ(q5.status, RAD_OK);
    std::vector<int> sel5;
    for (int i = 0; i < q5.enc.n_planes; ++i) sel5.push_back(i);
    const std::vector<RadTensor> p5 = planes_of(q5, V, E);
    RadLayout l5{};
    CHECK_EQ(head->layout(g.data(), g.n(), 1, &q5.enc, sel5.data(), p5.data(), q5.enc.n_planes,
                          &l5),
             (int)RAD_E_DTYPE);
    CHECK_EQ(gather->layout(g.data(), g.n(), 1, &q5.enc, sel5.data(), p5.data(), q5.enc.n_planes,
                            &l5),
             (int)RAD_E_DTYPE);
    dlclose(aso);
    dlclose(rso);
}

RAD_TEST_MAIN()
