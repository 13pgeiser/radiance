/* exl3quant_test.cpp -- the `exl3` quantiser through its plugin ABI, the way rad-convert drives it: dlopen the
 * built .so, take rad_quant_at(0), call encoding / row_block / quantize / decode. The fixture is built here,
 * in C++ (no python): a three-layer EXL3 export in turboderp's layout with a K per tensor
 * (1, 2, 3, 4, 5, 8), one 3inst tensor, one .bias defect, so the one-recipe ladder path (bits absent:
 * K from the source) is what is exercised, beside the explicit-bits checks and the R12 refusals. */
#include "rad_quant.h"
#include "exl3_encoding.h"
#include "exl3i_encoding.h"
#include "exl3_layout.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace {

int FAILS = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        ++FAILS;
        std::fprintf(stderr, "FAIL: %s\n", what);
    }
}

const RadQuantizerInfo* Q = nullptr;
std::string DIR;   /* the fixture directory */

int64_t trellis_elts(int k, int n, int K) { return (int64_t)(k / 16) * (n / 16) * (16 * K); }

void put(const std::string& rel, const void* p, size_t n) {
    FILE* f = std::fopen((DIR + "/" + rel).c_str(), "wb");
    if (!f) { std::fprintf(stderr, "cannot write %s\n", rel.c_str()); exit(2); }
    std::fwrite(p, 1, n, f);
    std::fclose(f);
}

void put_str(const std::string& rel, const std::string& s) { put(rel, s.data(), s.size()); }

/* One fixture tensor into the safetensors: its header entry (collected) and its bytes. */
struct ST {
    std::string header;   /* the JSON member */
    std::vector<char> data;
};

std::vector<ST> st_all;
uint64_t st_off = 0;   /* the file's data_offsets are relative to the end of the header */

void st_tensor(const std::string& name, const std::string& dtype, const std::vector<int64_t>& shape,
              const std::vector<char>& bytes) {
    ST t;
    std::string sh;
    for (size_t i = 0; i < shape.size(); ++i)
        sh += (i ? "," : "") + std::to_string(shape[i]);
    t.header = "\"" + name + "\": {\"dtype\": \"" + dtype + "\", \"shape\": [" + sh +
              + "], \"data_offsets\": [" + std::to_string(st_off) + ", " +
              std::to_string(st_off + bytes.size()) + "]}";
    t.data = bytes;
    st_all.push_back(t);
    st_off += bytes.size();
}

template <typename T>
void st_num(const std::string& name, const std::string& dtype, const std::vector<int64_t>& shape,
           const std::vector<T>& v) {
    std::vector<char> b(v.size() * sizeof(T));
    std::memcpy(b.data(), v.data(), b.size());
    st_tensor(name, dtype, shape, b);
}

/* A fixture projection: the trellis (a symbol per (i, j) by `sym`), suh, svh and the marker. */
void proj(const std::string& base, int k, int n, int K, const std::string& marker,
          bool bias = false) {
    const int64_t nw = trellis_elts(k, n, K);
    std::vector<char> tr(nw * 2);
    const int mod = 1 << K;
    for (int64_t a = 0; a < k / 16; ++a)
        for (int64_t b = 0; b < n / 16; ++b)
            for (int w = 0; w < 16; ++w) {
                const int s = ((int)(a * 16 + w) * 7 + (int)(b * 16) * 3) % mod;
                const int16_t v = (int16_t)(s * (1 << (K - 1)));   /* any 16*K-bit window: valid */
                std::memcpy(tr.data() + (a * (n / 16) + b) * (16 * K) * 2 + w * 2, &v, 2);
            }
    st_tensor(base + ".trellis", "I16", {k / 16, n / 16, 16 * K}, tr);
    std::vector<int16_t> suh(k);
    for (int i = 0; i < k; ++i) suh[i] = (int16_t)(1024 + i);
    st_num(base + ".suh", "F16", {k}, suh);
    std::vector<int16_t> svh(n);
    for (int i = 0; i < n; ++i) svh[i] = (int16_t)(2048 + i);
    st_num(base + ".svh", "F16", {n}, svh);
    if (!marker.empty() && marker != "3inst") {
        const uint32_t m = marker == "mul1" ? 0x83DCD12Du : 0xCBAC1FEDu;
        st_num(base + "." + marker, "I32", {}, std::vector<int32_t>{(int32_t)m});
    }
    if (bias) {
        std::vector<int16_t> bz(n, 7);
        st_num(base + ".bias", "F16", {n}, bz);
    }
}

void build_fixture() {
    DIR = std::tmpnam(nullptr);
    std::string d = DIR;
    if (std::system(("mkdir -p '" + d + "' 2>&1").c_str()) != 0) { std::fprintf(stderr, "mkdir\n"); exit(2); }

    const std::string cfg =
        "{ \"quantization_config\": { \"quant_method\": \"exl3\" }, "
        "  \"text_config\": { \"num_hidden_layers\": 3 } }";
    put_str("config.json", cfg);

    proj("model.language_model.layers.0.self_attn.q_proj", 256, 256, 3, "mul1");
    proj("model.language_model.layers.0.self_attn.k_proj", 256, 256, 2, "mul1");
    proj("model.language_model.layers.0.self_attn.v_proj", 256, 256, 3, "mul1", true);   /* the .bias defect */
    proj("model.language_model.layers.1.mlp.gate_proj",   256, 512, 4, "mul1");
    proj("model.language_model.layers.1.mlp.up_proj",     256, 512, 4, "mul1");
    proj("model.language_model.layers.1.mlp.down_proj",   256, 256, 4, "mul1");
    proj("model.language_model.layers.1.linear_attn.in_proj_qkv", 256, 1024, 5, "mul1");
    proj("model.language_model.layers.1.linear_attn.in_proj_z",   256, 256,  8, "3inst");
    proj("lm_head", 256, 128, 1, "mul1");

    /* model.safetensors: [8: header len][header json][data] */
    std::string h = "{\"__metadata__\": {\"format\": \"pt\"}";
    for (size_t i = 0; i < st_all.size(); ++i) h += "," + st_all[i].header;
    h += "}";
    uint64_t len = (uint64_t)h.size();
    std::string body;
    body.append(8, (char)0);
    for (int i = 0; i < 8; ++i) body[i] = (char)(len >> (8 * i));
    body += h;
    for (auto& t : st_all) body.append(t.data.data(), t.data.size());
    put("model.safetensors", body.data(), body.size());
}

/* The options, with the string pointers fixed up. */
struct Opts {
    std::vector<RadParam> p;
    std::vector<std::string> keep;
    Opts& s(const char* k, const std::string& v) {
        keep.push_back(v);
        RadParam r{}; r.key = k; r.kind = RAD_P_STR; r.sval = nullptr;
        p.push_back(r);
        return *this;
    }
    Opts& i(const char* k, long long v) {
        RadParam r{}; r.key = k; r.kind = RAD_P_INT; r.ival = v;
        p.push_back(r);
        return *this;
    }
    const RadParam* data() {
        size_t j = 0;
        for (auto& r : p)
            if (r.kind == RAD_P_STR) r.sval = keep[j++].c_str();
        return p.data();
    }
    int n() const { return (int)p.size(); }
};

Opts base(const std::string& src) { return Opts().s("src", src); }

RadQuantWeight weight(const char* name, int64_t rows, int64_t cols) {
    RadQuantWeight w{};
    w.name = (char*)name;
    w.rows = rows;
    w.cols = cols;
    w.rank = 2;
    return w;
}

int enc(const std::string& name, int64_t rows, int64_t cols, Opts& o, RadEncoding* e) {
    RadQuantWeight w = weight(name.c_str(), rows, cols);
    return Q->encoding(o.data(), o.n(), &w, e);
}

int dec(const RadEncoding* e, const std::string& name, int64_t rows, int64_t cols,
       const void* const* planes, std::vector<float>* out) {
    RadQuantWeight w = weight(name.c_str(), rows, cols);
    out->assign((size_t)rows * cols, 0.f);
    return Q->decode(e, &w, planes, 0, rows, out->data());
}

void test_auto() {   /* bits absent: K from the source, per weight (the ladder path) */
    Opts o = base(DIR);
    RadEncoding e;

    check(enc("blk.0.attn_qg.weight", 256, 256, o, &e) == RAD_OK, "auto: attn_qg encodes");
    int bits = 0, cb = 0, stk = 0;
    check(exl3_encoding_read(&e, &bits, &cb, &stk) == RAD_OK && bits == 3 && cb == EXL3_CB_MUL1,
          "auto: attn_qg is K=3 mul1");
    check(enc("blk.0.attn_k.weight", 256, 256, o, &e) == RAD_OK &&
          exl3_encoding_read(&e, &bits, &cb, &stk) == RAD_OK && bits == 2, "auto: attn_k is K=2");
    check(enc("blk.1.ffn_down.weight", 256, 256, o, &e) == RAD_OK &&
          exl3_encoding_read(&e, &bits, &cb, &stk) == RAD_OK && bits == 4, "auto: ffn_down is K=4");
    check(enc("blk.1.ssm_qkv.weight", 1024, 256, o, &e) == RAD_OK &&
          exl3_encoding_read(&e, &bits, &cb, &stk) == RAD_OK && bits == 5, "auto: ssm_qkv is K=5");
    Opts o3 = base(DIR).s("codebook", "3inst");
    check(enc("blk.1.ssm_z.weight", 256, 256, o3, &e) == RAD_OK &&
          exl3_encoding_read(&e, &bits, &cb, &stk) == RAD_OK && bits == 8 && cb == EXL3_CB_3INST,
          "auto: ssm_z is K=8 3inst (codebook=3inst)");
    check(enc("output.weight", 128, 256, o, &e) == RAD_OK &&
          exl3_encoding_read(&e, &bits, &cb, &stk) == RAD_OK && bits == 1, "auto: output.weight is K=1");
    check(enc("blk.1.ffn_gate_up.weight", 1024, 256, o, &e) == RAD_OK &&
          exl3_encoding_read(&e, &bits, &cb, &stk) == RAD_OK && bits == 4 && stk == 1 &&
          e.n_planes == 4, "auto: stacked gate_up is K=4 with the suh.1 plane");

    /* K=1 through the full path: the trellis of the all-zero-symbol head */
    Opts o1 = base(DIR);
    RadQuantWeight h = weight("output.weight", 128, 256);
    check(enc("output.weight", 128, 256, o1, &e) == RAD_OK, "k1: encodes");
    std::vector<std::vector<char>> plane(4, std::vector<char>(1, 0));
    const int64_t rb = exl3_codes_row_bytes(256, 1);
    plane[EXL3_PLANE_CODES].assign((size_t)128 * rb, 0);
    plane[EXL3_PLANE_SUH].assign(256 * 2, 0);
    plane[EXL3_PLANE_SVH].assign(128 * 2, 0);
    void* ptr[4] = { plane[0].data(), plane[1].data(), plane[2].data(), plane[3].data() };
    check(Q->quantize(o1.data(), o1.n(), &h, nullptr, 0, 128, ptr) == RAD_OK, "k1: quantises");

    /* the imported planes: the codes are the fixture's own trellis through the layout */
    {
        std::vector<char> tr(trellis_elts(256, 128, 1) * 2, 0);
        for (int a = 0; a < 16; ++a)
            for (int b = 0; b < 8; ++b)
                for (int w = 0; w < 16; ++w) {
                    const int s = ((a * 16 + w) * 7 + (b * 16) * 3) % 2;
                    const int16_t v = (int16_t)(s * 1);
                    std::memcpy(tr.data() + (a * 8 + b) * 16 * 2 + w * 2, &v, 2);
                }
        std::vector<char> want((size_t)128 * rb);
        check(exl3_record_to_codes(reinterpret_cast<const uint16_t*>(tr.data()), 128, 256, 1,
                                  reinterpret_cast<uint8_t*>(want.data()), rb) == EXL3_OK,
              "k1: the layout repacks the fixture");
        check(std::memcmp(want.data(), plane[EXL3_PLANE_CODES].data(), want.size()) == 0,
              "k1: the imported codes plane is the source trellis");
    }
    /* suh/svh verbatim: the fixture's suh[i] = 1024+i, svh[i] = 2048+i, f16 */
    {
        int16_t v;
        std::memcpy(&v, plane[EXL3_PLANE_SUH].data() + 10 * 2, 2);
        check(v == 1034, "k1: suh is the source's");
        std::memcpy(&v, plane[EXL3_PLANE_SVH].data() + 5 * 2, 2);
        check(v == 2053, "k1: svh is the source's");
    }
    std::vector<float> out;
    check(dec(&e, "output.weight", 128, 256,
              (const void* const*)ptr, &out) == RAD_OK, "k1: the plugin decodes");
    /* the substrate's own decode of the same planes agrees */
    Exl3View vv;
    std::memset(&vv, 0, sizeof vv);
    vv.rows = 128; vv.cols = 256; vv.bits = 1; vv.codebook = EXL3_CB_MUL1;
    vv.codes = reinterpret_cast<const uint8_t*>(plane[EXL3_PLANE_CODES].data());
    vv.suh = reinterpret_cast<const uint16_t*>(plane[EXL3_PLANE_SUH].data());
    vv.svh = reinterpret_cast<const uint16_t*>(plane[EXL3_PLANE_SVH].data());
    std::vector<float> ref(128 * 256);
    check(exl3_decode_rows(&vv, 0, 128, ref.data()) == EXL3_OK, "k1: the substrate decodes");
    float mx = 0;
    for (size_t i = 0; i < out.size(); ++i) mx = std::fmax(mx, std::fabs(out[i] - ref[i]));
    check(mx < 1e-30f, "k1: plugin decode equals the substrate's on the same planes");
}

void test_explicit() {
    Opts ok2 = base(DIR).i("bits", 3);
    Opts bad2 = base(DIR).i("bits", 2);
    RadEncoding e;
    check(enc("blk.0.attn_qg.weight", 256, 256, ok2, &e) == RAD_OK, "explicit: bits=3 on the K=3 tensor");
    check(enc("blk.0.attn_qg.weight", 256, 256, bad2, &e) == RAD_E_DTYPE,
          "explicit: bits=2 on the K=3 tensor is E_DTYPE");
    Opts bad9 = base(DIR).i("bits", 9);
    check(enc("blk.0.attn_qg.weight", 256, 256, bad9, &e) == RAD_E_INVAL, "bits=9 is E_INVAL");
    Opts mcg = base(DIR).s("codebook", "mcg");
    check(enc("blk.0.attn_qg.weight", 256, 256, mcg, &e) == RAD_E_DTYPE,
          "codebook=mcg on a mul1 source is E_DTYPE");
    Opts no3 = base(DIR).s("codebook", "3inst");
    check(enc("blk.1.ssm_z.weight", 256, 256, no3, &e) == RAD_OK, "codebook=3inst on the 3inst tensor");
    Opts nosrc;
    nosrc.i("bits", 3);
    check(enc("blk.0.attn_qg.weight", 256, 256, nosrc, &e) == RAD_E_INVAL, "src= required");
}

void test_refusals() {
    Opts o = base(DIR);
    RadEncoding e;
    /* the .bias is refused in quantize (the encoding sees name + shape + options alone) */
    check(enc("blk.0.attn_v.weight", 256, 256, o, &e) == RAD_OK, "attn_v (with .bias) encodes");
    {
        std::vector<std::vector<char>> plane(4, std::vector<char>(1, 0));
        const int64_t rb = exl3_codes_row_bytes(256, 3);
        plane[EXL3_PLANE_CODES].assign((size_t)256 * rb, 0);
        plane[EXL3_PLANE_SUH].assign(256 * 2, 0);
        plane[EXL3_PLANE_SVH].assign(256 * 2, 0);
        void* ptr[4] = { plane[0].data(), plane[1].data(), plane[2].data(), plane[3].data() };
        RadQuantWeight w = weight("blk.0.attn_v.weight", 256, 256);
        check(Q->quantize(o.data(), o.n(), &w, nullptr, 0, 256, ptr) == RAD_E_UNSUPPORTED,
              "a .bias in the source is E_UNSUPPORTED in quantize");
    }
    check(enc("blk.7.attn_qg.weight", 256, 256, o, &e) == RAD_E_NOTFOUND,
          "layer 7 of a 3-layer source is E_NOTFOUND");
    check(enc("foo.weight", 256, 256, o, &e) == RAD_E_UNSUPPORTED, "an unmapped name is E_UNSUPPORTED");
    check(enc("blk.0.ssm_in.weight", 10416, 256, o, &e) == RAD_E_UNSUPPORTED,
          "ssm_in is refused by name");
    check(enc("blk.0.attn_qg.weight", 300, 256, o, &e) == RAD_E_SHAPE,
          "rows not in 128s is E_SHAPE");
    check(enc("blk.0.attn_qg.weight", 256, 257, o, &e) == RAD_E_SHAPE, "cols not in 128s is E_SHAPE");
    RadQuantWeight rbw = weight("blk.0.attn_qg.weight", 256, 256);
    check(Q->row_block(nullptr, 0, &rbw) == 0, "row_block is 0");
}

void test_quantize_partial() {
    Opts o = base(DIR);
    RadEncoding e;
    check(enc("blk.0.attn_qg.weight", 256, 256, o, &e) == RAD_OK, "enc");
    std::vector<std::vector<char>> plane(4, std::vector<char>(1, 0));
    const int64_t rb = exl3_codes_row_bytes(256, 3);
    plane[EXL3_PLANE_CODES].assign((size_t)256 * rb, 0);
    plane[EXL3_PLANE_SUH].assign(256 * 2, 0);
    plane[EXL3_PLANE_SVH].assign(256 * 2, 0);
    void* ptr[4] = { plane[0].data(), plane[1].data(), plane[2].data(), plane[3].data() };
    RadQuantWeight w = weight("blk.0.attn_qg.weight", 256, 256);
    check(Q->quantize(o.data(), o.n(), &w, nullptr, 0, 128, ptr) == RAD_E_STATE,
          "a partial row range is E_STATE");
    check(Q->quantize(o.data(), o.n(), &w, nullptr, 0, 256, ptr) == RAD_OK, "whole: quantises");
}

/* ------------------------------------------------------------------ exl3i (any rate, mul1 / mul1i8) */

const RadQuantizerInfo* QI = nullptr;
std::string DIRI;   /* an ourq-style level: fractional trellises, stamp.json codebook i8 */

/* A projection at rate m / 16: pseudo-random record words (any bit ring is a valid trellis) */
std::vector<char> proj_i(const std::string& base, int k, int n, int m, const std::string& marker, uint32_t seed) {
    std::vector<char> tr((size_t)(k / 16) * (n / 16) * m * 2);
    uint32_t x = seed;
    for (size_t i = 0; i + 4 <= tr.size(); i += 4) { x = x * 1664525u + 1013904223u; std::memcpy(tr.data() + i, &x, 4); }
    st_tensor(base + ".trellis", "I16", {k / 16, n / 16, m}, tr);
    std::vector<int16_t> suh(k), svh(n);
    for (int i = 0; i < k; ++i) suh[i] = (int16_t)(0x3C00 + (i % 64));   /* ~1.0 */
    for (int i = 0; i < n; ++i) svh[i] = (int16_t)(0x3C00 - (i % 32));
    st_num(base + ".suh", "F16", {k}, suh);
    st_num(base + ".svh", "F16", {n}, svh);
    if (!marker.empty()) st_num(base + "." + marker, "I32", {}, std::vector<int32_t>{(int32_t)(marker == "mul1" ? 0x83DCD12Du : 0xCBAC1FEDu)});
    return tr;
}

std::vector<char> TR_DOWN, TR_GATE, TR_UP, TR_AB;

void build_fixture_i() {
    st_all.clear(); st_off = 0;
    DIRI = std::tmpnam(nullptr);
    std::string save = DIR; DIR = DIRI;
    if (std::system(("mkdir -p '" + DIRI + "' 2>&1").c_str()) != 0) { std::fprintf(stderr, "mkdir\n"); exit(2); }
    put_str("config.json", "{ \"quantization_config\": { \"quant_method\": \"exl3\" }, \"text_config\": { \"num_hidden_layers\": 2 } }");
    put_str("stamp.json", "[{\"stamp\": \"x\", \"args\": {\"codebook\": \"mul1\"}}, {\"stamp\": \"y\", \"args\": {\"codebook\": \"i8\"}}]");
    TR_DOWN = proj_i("model.language_model.layers.0.mlp.down_proj", 256, 128, 40, "mul1", 1);     /* K2.5 */
    TR_GATE = proj_i("model.language_model.layers.0.mlp.gate_proj", 128, 256, 36, "mul1", 2);     /* K2.25 */
    TR_UP   = proj_i("model.language_model.layers.0.mlp.up_proj",   128, 256, 36, "mul1", 3);
    proj_i("model.language_model.layers.0.self_attn.q_proj", 128, 128, 2,   "mul1", 4);           /* K0.125 */
    proj_i("model.language_model.layers.0.self_attn.k_proj", 128, 128, 128, "mul1", 5);           /* K8 */
    proj_i("model.language_model.layers.0.self_attn.v_proj", 128, 128, 37,  "mul1", 6);           /* odd: no rate */
    proj_i("model.language_model.layers.0.linear_attn.in_proj_z", 128, 128, 40, "", 7);           /* 3inst */
    proj_i("model.language_model.layers.1.mlp.gate_proj", 128, 256, 36, "mul1", 8);               /* parts disagree */
    proj_i("model.language_model.layers.1.mlp.up_proj",   128, 256, 40, "mul1", 9);
    TR_AB = proj_i("model.language_model.layers.1.linear_attn.in_proj_ab", 256, 128, 64, "mul1", 10);   /* a | b, K4 */
    std::string h = "{\"__metadata__\": {\"format\": \"pt\"}";
    for (auto& t : st_all) h += "," + t.header;
    h += "}";
    std::string body(8, (char)0);
    for (int i = 0; i < 8; ++i) body[i] = (char)((uint64_t)h.size() >> (8 * i));
    body += h;
    for (auto& t : st_all) body.append(t.data.data(), t.data.size());
    put("model.safetensors", body.data(), body.size());
    DIR = save;
}

int enc_i(const std::string& name, int64_t rows, int64_t cols, Opts& o, RadEncoding* e) {
    RadQuantWeight w = weight(name.c_str(), rows, cols);
    return QI->encoding(o.data(), o.n(), &w, e);
}

/* quantize into planes sized from the encoding; plane[i] the bytes */
int quant_i(const RadEncoding& e, const std::string& name, int64_t rows, int64_t cols, Opts& o,
            std::vector<std::vector<char>>* plane) {
    plane->assign(e.n_planes, {});
    std::vector<void*> ptr(e.n_planes);
    for (int i = 0; i < e.n_planes; ++i) {
        (*plane)[i].assign((size_t)rad_enc_plane_bytes(&e.plane[i], rows, cols), 0);
        ptr[i] = (*plane)[i].data();
    }
    RadQuantWeight w = weight(name.c_str(), rows, cols);
    return QI->quantize(o.data(), o.n(), &w, nullptr, 0, rows, ptr.data());
}

/* W_hat straight from an exllamav3 trellis [k/16][n/16][m] (tile order as stored), radiance's [n][k] view */
std::vector<float> what_from_source(const std::vector<char>& tr, int k, int n, int m, int cb) {
    std::vector<float> w((size_t)n * k);
    const int kt = k / 16, nt = n / 16;
    uint16_t val[256];
    for (int tk = 0; tk < kt; ++tk)
        for (int tn = 0; tn < nt; ++tn) {
            std::vector<uint32_t> words(m / 2);
            std::memcpy(words.data(), tr.data() + ((size_t)tk * nt + tn) * m * 2, (size_t)m * 2);
            exl3i_decode_tile(words.data(), m, cb, val, nullptr);
            for (int p = 0; p < 256; ++p) {
                int r, c;
                exl3_pos_to_tile(p, &r, &c);
                w[(size_t)(tn * 16 + c) * k + tk * 16 + r] = exl3_half_to_float(val[p]);
            }
        }
    return w;
}

void test_exl3i() {
    build_fixture_i();
    Opts o = base(DIRI);
    o.s("codebook", "mul1i8");
    RadEncoding e;
    int m = 0, cb = 0, stk = 0;
    int64_t r = 0, c = 0;
    char ts[64];

    /* encodings */
    check(enc_i("blk.0.ffn_down.weight", 128, 256, o, &e) == RAD_OK, "exl3i: down encodes");
    check(exl3i_encoding_read(&e, &m, &cb, &stk, &r, &c) == RAD_OK && m == 40 && cb == EXL3I_CB_MUL1I8 && !stk &&
          r == 128 && c == 256, "exl3i: down is K2.5 mul1i8 [128, 256]");
    check(!std::strcmp(e.transform, "mul1i8/h128/k2.5"), "exl3i: transform spelling");
    check(rad_enc_valid(&e) == 1, "exl3i: the encoding is valid for the core");
    std::snprintf(ts, sizeof ts, "%lld", (long long)e.plane[EXL3I_PLANE_RECORD].extent[1]);
    check(e.plane[EXL3I_PLANE_RECORD].extent[0] == 8 && e.plane[EXL3I_PLANE_RECORD].extent[1] == 16 * 20,
          "exl3i: record table [rows/16, (cols/16) m/2]");
    check(enc_i("blk.0.ffn_gate_up.weight", 512, 128, o, &e) == RAD_OK &&
          exl3i_encoding_read(&e, &m, &cb, &stk, &r, &c) == RAD_OK && m == 36 && stk == 1, "exl3i: gate_up stacked K2.25");
    check(enc_i("blk.0.attn_qg.weight", 128, 128, o, &e) == RAD_OK &&
          exl3i_encoding_read(&e, &m, nullptr, nullptr, nullptr, nullptr) == RAD_OK && m == 2 &&
          !std::strcmp(e.transform, "mul1i8/h128/k0.125"), "exl3i: sub-1 K0.125");
    check(enc_i("blk.0.attn_k.weight", 128, 128, o, &e) == RAD_OK &&
          exl3i_encoding_read(&e, &m, nullptr, nullptr, nullptr, nullptr) == RAD_OK && m == 128, "exl3i: integer K8");

    /* refusals */
    check(enc_i("blk.0.attn_v.weight", 128, 128, o, &e) == RAD_E_FORMAT, "exl3i: an odd 16 K (37) is E_FORMAT");
    check(enc_i("blk.0.ssm_z.weight", 128, 128, o, &e) == RAD_E_DTYPE, "exl3i: no mul1 marker (3inst) is E_DTYPE");
    check(enc_i("blk.1.ffn_gate_up.weight", 512, 128, o, &e) == RAD_E_DTYPE, "exl3i: stacked parts at two rates");
    Opts nocb = base(DIRI);
    check(enc_i("blk.0.ffn_down.weight", 128, 256, nocb, &e) == RAD_E_INVAL, "exl3i: codebook= is required");
    Opts plain = base(DIRI);
    plain.s("codebook", "mul1");
    check(enc_i("blk.0.ffn_down.weight", 128, 256, plain, &e) == RAD_E_DTYPE, "exl3i: codebook against stamp.json");
    Opts r25 = base(DIRI), r225 = base(DIRI), rbad = base(DIRI);
    r25.s("codebook", "mul1i8").s("rate", "2.5");
    r225.s("codebook", "mul1i8").s("rate", "2.25");
    rbad.s("codebook", "mul1i8").s("rate", "2.50");
    check(enc_i("blk.0.ffn_down.weight", 128, 256, r25, &e) == RAD_OK, "exl3i: rate=2.5 on the K2.5 tensor");
    check(enc_i("blk.0.ffn_down.weight", 128, 256, r225, &e) == RAD_E_DTYPE, "exl3i: rate=2.25 on K2.5 is E_DTYPE");
    check(enc_i("blk.0.ffn_down.weight", 128, 256, rbad, &e) == RAD_E_INVAL, "exl3i: rate=2.50 (not canonical) is E_INVAL");
    Opts xc = base(DIRI);
    xc.s("codebook", "mcg");
    check(enc_i("blk.0.ffn_down.weight", 128, 256, xc, &e) == RAD_E_INVAL, "exl3i: codebook=mcg is E_INVAL");
    check(enc_i("blk.0.ffn_down.weight", 100, 256, o, &e) == RAD_E_SHAPE, "exl3i: rows not in 128s");

    /* the import: down, record rows in k order, scales copied; the decode against the source's tiles */
    {
        check(enc_i("blk.0.ffn_down.weight", 128, 256, o, &e) == RAD_OK, "exl3i: down encodes (2)");
        std::vector<std::vector<char>> pl;
        check(quant_i(e, "blk.0.ffn_down.weight", 128, 256, o, &pl) == RAD_OK, "exl3i: down imports");
        bool zero = true;
        for (char b : pl[EXL3I_PLANE_CODES]) zero = zero && !b;
        check(zero, "exl3i: the codes plane is zero");
        const auto ref = what_from_source(TR_DOWN, 256, 128, 40, EXL3I_CB_MUL1I8);
        Exl3iView v{};
        v.rows = 128; v.cols = 256; v.m = 40; v.cb = EXL3I_CB_MUL1I8;
        v.record = reinterpret_cast<const uint32_t*>(pl[EXL3I_PLANE_RECORD].data());
        std::vector<float> got((size_t)128 * 256);
        check(exl3i_decode_what_rows(&v, 0, 128, got.data()) == 0 && got == ref,
              "exl3i: W_hat from the record = W_hat from the source's tiles");
        uint16_t s0 = 0, v0 = 0;
        std::memcpy(&s0, pl[EXL3I_PLANE_SUH].data() + 2 * 5, 2);
        std::memcpy(&v0, pl[EXL3I_PLANE_SVH].data() + 2 * 7, 2);
        check(s0 == 0x3C05 && v0 == 0x3C00 - 7, "exl3i: suh / svh are the source's");
        std::vector<const void*> cp;
        for (auto& p : pl) cp.push_back(p.data());
        RadQuantWeight w = weight("blk.0.ffn_down.weight", 128, 256);
        std::vector<float> full((size_t)128 * 256), want((size_t)128 * 256);
        v.suh = reinterpret_cast<const uint16_t*>(pl[EXL3I_PLANE_SUH].data());
        v.svh = reinterpret_cast<const uint16_t*>(pl[EXL3I_PLANE_SVH].data());
        check(QI->decode(&e, &w, cp.data(), 0, 128, full.data()) == RAD_OK, "exl3i: the decode hook decodes");
        check(exl3i_decode_rows(&v, 0, 128, want.data()) == 0 && full == want, "exl3i: decode hook = the oracle");
        RadEncoding ex;
        exl3_encoding_make(3, EXL3_CB_MUL1, 0, &ex);
        check(QI->decode(&ex, &w, cp.data(), 0, 128, full.data()) == RAD_E_UNSUPPORTED,
              "exl3i: the decode hook declines an exl3 encoding");
    }
    /* stacked: gate rows, then up rows; suh / suh.1 */
    {
        check(enc_i("blk.0.ffn_gate_up.weight", 512, 128, o, &e) == RAD_OK, "exl3i: gate_up encodes (2)");
        std::vector<std::vector<char>> pl;
        check(quant_i(e, "blk.0.ffn_gate_up.weight", 512, 128, o, &pl) == RAD_OK, "exl3i: gate_up imports");
        const auto g = what_from_source(TR_GATE, 128, 256, 36, EXL3I_CB_MUL1I8);
        const auto u = what_from_source(TR_UP, 128, 256, 36, EXL3I_CB_MUL1I8);
        Exl3iView v{};
        v.rows = 512; v.cols = 128; v.m = 36; v.cb = EXL3I_CB_MUL1I8;
        v.record = reinterpret_cast<const uint32_t*>(pl[EXL3I_PLANE_RECORD].data());
        std::vector<float> got((size_t)512 * 128);
        check(exl3i_decode_what_rows(&v, 0, 512, got.data()) == 0, "exl3i: gate_up W_hat decodes");
        check(std::vector<float>(got.begin(), got.begin() + 256 * 128) == g &&
              std::vector<float>(got.begin() + 256 * 128, got.end()) == u, "exl3i: gate rows then up rows");
        check(pl.size() == 5 && pl[EXL3I_PLANE_SUH1].size() == 256, "exl3i: suh.1 present");
    }
    /* the GDN's fused a | b (#178-02): ssm_ab imports the quantizer's in_proj_ab key, one trellis */
    {
        check(enc_i("blk.1.ssm_ab.weight", 128, 256, o, &e) == RAD_OK &&
              exl3i_encoding_read(&e, &m, &cb, &stk, &r, &c) == RAD_OK && m == 64 && cb == EXL3I_CB_MUL1I8 && !stk &&
              r == 128 && c == 256, "exl3i: ssm_ab is K4 mul1i8 [128, 256] from in_proj_ab");
        std::vector<std::vector<char>> pl;
        check(quant_i(e, "blk.1.ssm_ab.weight", 128, 256, o, &pl) == RAD_OK, "exl3i: ssm_ab imports");
        Exl3iView v{};
        v.rows = 128; v.cols = 256; v.m = 64; v.cb = EXL3I_CB_MUL1I8;
        v.record = reinterpret_cast<const uint32_t*>(pl[EXL3I_PLANE_RECORD].data());
        std::vector<float> got((size_t)128 * 256);
        check(exl3i_decode_what_rows(&v, 0, 128, got.data()) == 0 &&
              got == what_from_source(TR_AB, 256, 128, 64, EXL3I_CB_MUL1I8), "exl3i: ssm_ab W_hat = the source's tiles");
        check(enc_i("blk.0.ssm_ab.weight", 128, 256, o, &e) != RAD_OK, "exl3i: a layer without in_proj_ab is refused");
    }
}

/* ------------------------------------------------------------------ exl3i, codebook mul1i4 (ourq --codebook i4) */

std::string DIRI4, DIRI8C;   /* ourq levels stamped i4 (the i4 ladder) and i8c (no exl3i codebook) */
std::vector<char> TR4_DOWN, TR4_GATE, TR4_UP, TR4_O;

/* a one-file level in `dir` with the given stamp.json; fills the trellises it is asked for */
void build_level_i4(std::string* dir, const char* stamp, bool full) {
    st_all.clear(); st_off = 0;
    *dir = std::tmpnam(nullptr);
    std::string save = DIR; DIR = *dir;
    if (std::system(("mkdir -p '" + *dir + "' 2>&1").c_str()) != 0) { std::fprintf(stderr, "mkdir\n"); exit(2); }
    put_str("config.json", "{ \"quantization_config\": { \"quant_method\": \"exl3\" }, \"text_config\": { \"num_hidden_layers\": 1 } }");
    put_str("stamp.json", stamp);
    TR4_DOWN = proj_i("model.language_model.layers.0.mlp.down_proj", 256, 128, 32, "mul1", 11);    /* K2 */
    if (full) {
        TR4_GATE = proj_i("model.language_model.layers.0.mlp.gate_proj", 128, 256, 48, "mul1", 12);  /* K3 */
        TR4_UP   = proj_i("model.language_model.layers.0.mlp.up_proj",   128, 256, 48, "mul1", 13);
        TR4_O    = proj_i("model.language_model.layers.0.self_attn.o_proj", 128, 128, 8, "mul1", 14);  /* K0.5 */
    }
    std::string h = "{\"__metadata__\": {\"format\": \"pt\"}";
    for (auto& t : st_all) h += "," + t.header;
    h += "}";
    std::string body(8, (char)0);
    for (int i = 0; i < 8; ++i) body[i] = (char)((uint64_t)h.size() >> (8 * i));
    body += h;
    for (auto& t : st_all) body.append(t.data.data(), t.data.size());
    put("model.safetensors", body.data(), body.size());
    DIR = save;
}

/* the int4 grid: 16 half-integer levels (q + 0.5) ST4, q in -8..7 */
bool on_i4_grid(const std::vector<float>& w) {
    for (float x : w) {
        const float q = x / EXL3I_I4_ST - 0.5f;
        const float r = std::nearbyint(q);
        if (r < -8 || r > 7 || std::fabs(q - r) > 1e-2f) return false;
    }
    return true;
}

void test_exl3i_i4() {
    build_level_i4(&DIRI4, "[{\"stamp\": \"x\", \"args\": {\"codebook\": \"i8\"}}, "
                          "{\"stamp\": \"y\", \"args\": {\"codebook\": \"i4\"}}]", true);
    build_level_i4(&DIRI8C, "[{\"stamp\": \"z\", \"args\": {\"codebook\": \"i8c\"}}]", false);
    Opts o = base(DIRI4);
    o.s("codebook", "mul1i4");
    RadEncoding e;
    int m = 0, cb = 0, stk = 0;
    int64_t r = 0, c = 0;

    /* encodings: the transform names the codebook, the rate from the trellis */
    check(enc_i("blk.0.ffn_down.weight", 128, 256, o, &e) == RAD_OK, "exl3i i4: down encodes");
    check(exl3i_encoding_read(&e, &m, &cb, &stk, &r, &c) == RAD_OK && m == 32 && cb == EXL3I_CB_MUL1I4 && !stk &&
          r == 128 && c == 256, "exl3i i4: down is K2 mul1i4 [128, 256]");
    check(!std::strcmp(e.transform, "mul1i4/h128/k2"), "exl3i i4: transform spelling mul1i4/h128/k2");
    check(rad_enc_valid(&e) == 1, "exl3i i4: the encoding is valid for the core");
    check(enc_i("blk.0.ffn_gate_up.weight", 512, 128, o, &e) == RAD_OK &&
          exl3i_encoding_read(&e, &m, &cb, &stk, nullptr, nullptr) == RAD_OK && m == 48 && stk == 1 &&
          cb == EXL3I_CB_MUL1I4 && !std::strcmp(e.transform, "mul1i4/h128/k3"), "exl3i i4: gate_up stacked K3");
    check(enc_i("blk.0.attn_output.weight", 128, 128, o, &e) == RAD_OK &&
          !std::strcmp(e.transform, "mul1i4/h128/k0.5"), "exl3i i4: sub-1 K0.5");

    /* refusals: the stamp says i4, so mul1 / mul1i8 are refused; an i8c level has no exl3i codebook */
    Opts o8 = base(DIRI4), o1 = base(DIRI4), oc = base(DIRI8C), oc8 = base(DIRI8C), obad = base(DIRI4);
    o8.s("codebook", "mul1i8");
    o1.s("codebook", "mul1");
    oc.s("codebook", "mul1i4");
    oc8.s("codebook", "mul1i8");
    obad.s("codebook", "mul1i2");
    check(enc_i("blk.0.ffn_down.weight", 128, 256, o8, &e) == RAD_E_DTYPE, "exl3i i4: codebook=mul1i8 on an i4 level");
    check(enc_i("blk.0.ffn_down.weight", 128, 256, o1, &e) == RAD_E_DTYPE, "exl3i i4: codebook=mul1 on an i4 level");
    check(enc_i("blk.0.ffn_down.weight", 128, 256, oc, &e) == RAD_E_DTYPE, "exl3i i4: an i8c level, codebook=mul1i4");
    check(enc_i("blk.0.ffn_down.weight", 128, 256, oc8, &e) == RAD_E_DTYPE, "exl3i i4: an i8c level, codebook=mul1i8");
    check(enc_i("blk.0.ffn_down.weight", 128, 256, obad, &e) == RAD_E_INVAL, "exl3i i4: codebook=mul1i2 is E_INVAL");
    /* the i8 level (test_exl3i's) refuses mul1i4 */
    Opts o48 = base(DIRI);
    o48.s("codebook", "mul1i4");
    check(enc_i("blk.0.ffn_down.weight", 128, 256, o48, &e) == RAD_E_DTYPE, "exl3i i4: codebook=mul1i4 on an i8 level");

    /* the import: down K2, W_hat = the source's tiles in mul1i4, every value on the int4 grid; decode hook = oracle */
    {
        check(enc_i("blk.0.ffn_down.weight", 128, 256, o, &e) == RAD_OK, "exl3i i4: down encodes (2)");
        std::vector<std::vector<char>> pl;
        check(quant_i(e, "blk.0.ffn_down.weight", 128, 256, o, &pl) == RAD_OK, "exl3i i4: down imports");
        const auto ref = what_from_source(TR4_DOWN, 256, 128, 32, EXL3I_CB_MUL1I4);
        Exl3iView v{};
        v.rows = 128; v.cols = 256; v.m = 32; v.cb = EXL3I_CB_MUL1I4;
        v.record = reinterpret_cast<const uint32_t*>(pl[EXL3I_PLANE_RECORD].data());
        std::vector<float> got((size_t)128 * 256);
        check(exl3i_decode_what_rows(&v, 0, 128, got.data()) == 0 && got == ref,
              "exl3i i4: W_hat from the record = W_hat from the source's tiles");
        check(on_i4_grid(got), "exl3i i4: every W_hat value is on the int4 grid");
        const auto ref8 = what_from_source(TR4_DOWN, 256, 128, 32, EXL3I_CB_MUL1I8);
        check(ref8 != ref, "exl3i i4: the mul1i8 reading of the same record differs");
        std::vector<const void*> cp;
        for (auto& p : pl) cp.push_back(p.data());
        RadQuantWeight w = weight("blk.0.ffn_down.weight", 128, 256);
        std::vector<float> full((size_t)128 * 256), want((size_t)128 * 256);
        v.suh = reinterpret_cast<const uint16_t*>(pl[EXL3I_PLANE_SUH].data());
        v.svh = reinterpret_cast<const uint16_t*>(pl[EXL3I_PLANE_SVH].data());
        check(QI->decode(&e, &w, cp.data(), 0, 128, full.data()) == RAD_OK, "exl3i i4: the decode hook decodes");
        check(exl3i_decode_rows(&v, 0, 128, want.data()) == 0 && full == want, "exl3i i4: decode hook = the oracle");
    }
    /* stacked K3: gate rows then up rows, in mul1i4 */
    {
        check(enc_i("blk.0.ffn_gate_up.weight", 512, 128, o, &e) == RAD_OK, "exl3i i4: gate_up encodes (2)");
        std::vector<std::vector<char>> pl;
        check(quant_i(e, "blk.0.ffn_gate_up.weight", 512, 128, o, &pl) == RAD_OK, "exl3i i4: gate_up imports");
        const auto g = what_from_source(TR4_GATE, 128, 256, 48, EXL3I_CB_MUL1I4);
        const auto u = what_from_source(TR4_UP, 128, 256, 48, EXL3I_CB_MUL1I4);
        Exl3iView v{};
        v.rows = 512; v.cols = 128; v.m = 48; v.cb = EXL3I_CB_MUL1I4;
        v.record = reinterpret_cast<const uint32_t*>(pl[EXL3I_PLANE_RECORD].data());
        std::vector<float> got((size_t)512 * 128);
        check(exl3i_decode_what_rows(&v, 0, 512, got.data()) == 0 &&
              std::vector<float>(got.begin(), got.begin() + 256 * 128) == g &&
              std::vector<float>(got.begin() + 256 * 128, got.end()) == u, "exl3i i4: gate rows then up rows");
        check(on_i4_grid(got), "exl3i i4: gate_up on the int4 grid");
    }
    /* sub-1 K0.5: the salted 0-bit steps read the int4 grid too */
    {
        check(enc_i("blk.0.attn_output.weight", 128, 128, o, &e) == RAD_OK, "exl3i i4: attn_output encodes");
        std::vector<std::vector<char>> pl;
        check(quant_i(e, "blk.0.attn_output.weight", 128, 128, o, &pl) == RAD_OK, "exl3i i4: attn_output imports");
        const auto ref = what_from_source(TR4_O, 128, 128, 8, EXL3I_CB_MUL1I4);
        Exl3iView v{};
        v.rows = 128; v.cols = 128; v.m = 8; v.cb = EXL3I_CB_MUL1I4;
        v.record = reinterpret_cast<const uint32_t*>(pl[EXL3I_PLANE_RECORD].data());
        std::vector<float> got((size_t)128 * 128);
        check(exl3i_decode_what_rows(&v, 0, 128, got.data()) == 0 && got == ref && on_i4_grid(got),
              "exl3i i4: K0.5 W_hat = the source's tiles, on the grid");
    }
}

/* ------------------------------------------------------------------ exl3i, codebook mad (#177-02 / -03) */

#define EXL3I_A8_WS_TEST 0.027069091796875f   /* 4 K_INV (fp16 0x1EEE), exact */
std::string DIRM[6];   /* mad / hash levels, one a stamp form (good and bad constants) */

void test_exl3i_mad() {
    static const char* const stamps[6] = {
        "[{\"stamp\": \"r\", \"args\": {\"codebook\": \"mad\", \"mad\": {\"a\": \"0xd0474b\", \"b\": \"0x2545f491\"}}}]",   /* rxq */
        "[{\"stamp\": \"o\", \"args\": {\"codebook\": \"mad\", \"mad_a\": 13649739, \"mad_b\": 625341585}}]",          /* ourq */
        "[{\"stamp\": \"h\", \"args\": {\"codebook\": \"hash\", \"hash\": \"d0474b-2545f491\"}}]",                      /* w139 */
        "[{\"stamp\": \"x\", \"args\": {\"codebook\": \"mad\", \"mad\": {\"a\": \"0xb5297b\", \"b\": \"0x2545f491\"}}}]",   /* other a */
        "[{\"stamp\": \"y\", \"args\": {\"codebook\": \"mad\", \"mad_a\": 13649739, \"mad_b\": 1}}]",                  /* other b */
        "[{\"stamp\": \"z\", \"args\": {\"codebook\": \"hash\", \"hash\": \"d0474b-2545f491-m1bdfe861\"}}]",            /* a map */
    };
    for (int i = 0; i < 6; ++i) build_level_i4(&DIRM[i], stamps[i], i == 0);
    RadEncoding e;
    int m = 0, cb = 0;
    for (int i = 0; i < 6; ++i) {
        Opts o = base(DIRM[i]);
        o.s("codebook", "mad");
        const int rc = enc_i("blk.0.ffn_down.weight", 128, 256, o, &e);
        char msg[96];
        std::snprintf(msg, sizeof msg, "exl3i mad: stamp form %d %s", i, i < 3 ? "accepted" : "refused (another code)");
        check(i < 3 ? rc == RAD_OK && exl3i_encoding_read(&e, &m, &cb, nullptr, nullptr, nullptr) == RAD_OK &&
                          cb == EXL3I_CB_MAD && m == 32 && !std::strcmp(e.transform, "mad/h128/k2")
                    : rc == RAD_E_DTYPE, msg);
        Opts o8 = base(DIRM[i]);
        o8.s("codebook", "mul1i8");
        std::snprintf(msg, sizeof msg, "exl3i mad: stamp form %d refuses codebook=mul1i8", i);
        check(enc_i("blk.0.ffn_down.weight", 128, 256, o8, &e) == RAD_E_DTYPE, msg);
    }
    Opts oi8 = base(DIRI);   /* an i8 level refuses mad */
    oi8.s("codebook", "mad");
    check(enc_i("blk.0.ffn_down.weight", 128, 256, oi8, &e) == RAD_E_DTYPE, "exl3i mad: codebook=mad on an i8 level");
    /* the import: W_hat = the source's tiles read in mad, every value on the int8 grid; decode hook = the oracle */
    Opts o = base(DIRM[0]);
    o.s("codebook", "mad");
    check(enc_i("blk.0.ffn_gate_up.weight", 512, 128, o, &e) == RAD_OK && !std::strcmp(e.transform, "mad/h128/k3"),
          "exl3i mad: gate_up stacked K3 (mad/h128/k3)");
    check(enc_i("blk.0.ffn_down.weight", 128, 256, o, &e) == RAD_OK, "exl3i mad: down encodes (2)");
    std::vector<std::vector<char>> pl;
    check(quant_i(e, "blk.0.ffn_down.weight", 128, 256, o, &pl) == RAD_OK, "exl3i mad: down imports");
    const auto ref = what_from_source(TR4_DOWN, 256, 128, 32, EXL3I_CB_MAD);
    Exl3iView v{};
    v.rows = 128; v.cols = 256; v.m = 32; v.cb = EXL3I_CB_MAD;
    v.record = reinterpret_cast<const uint32_t*>(pl[EXL3I_PLANE_RECORD].data());
    std::vector<float> got((size_t)128 * 256);
    bool grid = true;
    check(exl3i_decode_what_rows(&v, 0, 128, got.data()) == 0 && got == ref, "exl3i mad: W_hat from the record = the source's tiles");
    for (float x : got) {   /* x = fp16(q 4 K_INV) for an integer q, |q| <= 126 */
        const float q = std::nearbyint(x / EXL3I_A8_WS_TEST);
        grid = grid && std::fabs(q) <= 126.0f && (float)(_Float16)(q * EXL3I_A8_WS_TEST) == x;
    }
    check(grid, "exl3i mad: every W_hat value is fp16(q 4 K_INV), |q| <= 126");
    std::vector<const void*> cp;
    for (auto& p : pl) cp.push_back(p.data());
    RadQuantWeight w = weight("blk.0.ffn_down.weight", 128, 256);
    std::vector<float> full((size_t)128 * 256), want((size_t)128 * 256);
    v.suh = reinterpret_cast<const uint16_t*>(pl[EXL3I_PLANE_SUH].data());
    v.svh = reinterpret_cast<const uint16_t*>(pl[EXL3I_PLANE_SVH].data());
    check(QI->decode(&e, &w, cp.data(), 0, 128, full.data()) == RAD_OK, "exl3i mad: the decode hook decodes");
    check(exl3i_decode_rows(&v, 0, 128, want.data()) == 0 && full == want, "exl3i mad: decode hook = the oracle");
}

/* ------------------------------------------------------------------ exl3i, rows=r16 (the head in R16 order, #155) */

std::string DIRR, DIRR_BAD;   /* ourq head levels stamped with head_perm: the R16 file / an identity file */

void put_npy_i64(const std::string& path, const std::vector<int64_t>& v) {
    std::string d = "{'descr': '<i8', 'fortran_order': False, 'shape': (" + std::to_string(v.size()) + ",), }";
    while ((10 + d.size() + 1) % 64) d += ' ';
    d += '\n';
    std::string f = std::string("\x93NUMPY\x01\x00", 8);
    f += (char)(d.size() & 0xFF); f += (char)(d.size() >> 8);
    f += d;
    f.append(reinterpret_cast<const char*>(v.data()), v.size() * 8);
    FILE* o = std::fopen(path.c_str(), "wb");
    if (!o) { std::fprintf(stderr, "cannot write %s\n", path.c_str()); exit(2); }
    std::fwrite(f.data(), 1, f.size(), o);
    std::fclose(o);
}

/* a head level: lm_head [256, 128] at K4, stamp.json args.head_perm = dir/R16.npy, written as `perm` */
std::vector<char> TRH;
void build_level_head(std::string* dir, const std::vector<int64_t>& perm, bool npy) {
    st_all.clear(); st_off = 0;
    *dir = std::tmpnam(nullptr);
    std::string save = DIR; DIR = *dir;
    if (std::system(("mkdir -p '" + *dir + "' 2>&1").c_str()) != 0) { std::fprintf(stderr, "mkdir\n"); exit(2); }
    put_str("config.json", "{ \"quantization_config\": { \"quant_method\": \"exl3\" }, \"text_config\": { \"num_hidden_layers\": 1 } }");
    put_str("stamp.json", "[{\"stamp\": \"h\", \"args\": {\"codebook\": \"i8\", \"head_perm\": \"" + *dir + "/R16.npy\"}}]");
    if (npy) put_npy_i64(*dir + "/R16.npy", perm);
    TRH = proj_i("lm_head", 128, 256, 64, "mul1", 21);
    std::string h = "{\"__metadata__\": {\"format\": \"pt\"}";
    for (auto& t : st_all) h += "," + t.header;
    h += "}";
    std::string body(8, (char)0);
    for (int i = 0; i < 8; ++i) body[i] = (char)((uint64_t)h.size() >> (8 * i));
    body += h;
    for (auto& t : st_all) body.append(t.data.data(), t.data.size());
    put("model.safetensors", body.data(), body.size());
    DIR = save;
}

void test_exl3i_r16() {
    const int64_t N = 256, K = 128;
    std::vector<int64_t> r16(N), ident(N);
    for (int64_t s = 0; s < N; ++s) { r16[s] = exl3i_r16_row(s, N); ident[s] = s; }
    build_level_head(&DIRR_BAD, ident, true);
    build_level_head(&DIRR, r16, true);   /* last: TRH is this level's trellis */
    Opts o = base(DIRR), nat = base(DIRR), bad = base(DIRR_BAD), plain = base(DIRI), junk = base(DIRR);
    o.s("codebook", "mul1i8").s("rows", "r16");
    nat.s("codebook", "mul1i8");
    bad.s("codebook", "mul1i8").s("rows", "r16");
    plain.s("codebook", "mul1i8").s("rows", "r16");
    junk.s("codebook", "mul1i8").s("rows", "r8");
    RadEncoding e;
    int r = -1, m = 0;
    check(enc_i("output.weight", N, K, o, &e) == RAD_OK && exl3i_encoding_read_r16(&e, &m, 0, 0, 0, 0, &r) == RAD_OK && r == 1 &&
          m == 64 && !std::strcmp(e.transform, "mul1i8/h128/k4/r16"), "exl3i r16: the head encodes as mul1i8/h128/k4/r16");
    check(enc_i("output.weight", N, K, nat, &e) == RAD_E_DTYPE, "exl3i r16: a head_perm level without rows=r16 is refused");
    check(enc_i("output.weight", N, K, bad, &e) == RAD_E_DTYPE, "exl3i r16: a head_perm file that is not R16 is refused");
    check(enc_i("blk.0.ffn_down.weight", 128, 256, plain, &e) == RAD_E_DTYPE, "exl3i r16: rows=r16 without a head_perm is refused");
    check(enc_i("output.weight", N, K, junk, &e) == RAD_E_INVAL, "exl3i r16: rows=r8 is E_INVAL");
    /* the import: the record in stored (R16) order, unchanged; the decode hook answers vocabulary rows */
    check(enc_i("output.weight", N, K, o, &e) == RAD_OK, "exl3i r16: encodes (2)");
    std::vector<std::vector<char>> pl;
    check(quant_i(e, "output.weight", N, K, o, &pl) == RAD_OK, "exl3i r16: imports");
    Exl3iView v{};
    v.rows = N; v.cols = K; v.m = 64; v.cb = EXL3I_CB_MUL1I8;
    v.record = reinterpret_cast<const uint32_t*>(pl[EXL3I_PLANE_RECORD].data());
    v.suh = reinterpret_cast<const uint16_t*>(pl[EXL3I_PLANE_SUH].data());
    v.svh = reinterpret_cast<const uint16_t*>(pl[EXL3I_PLANE_SVH].data());
    std::vector<float> stored((size_t)N * K), logical((size_t)N * K), part((size_t)40 * K);
    check(exl3i_decode_rows(&v, 0, N, stored.data()) == 0, "exl3i r16: the stored rows decode");
    std::vector<const void*> cp;
    for (auto& p : pl) cp.push_back(p.data());
    RadQuantWeight w = weight("output.weight", N, K);
    check(QI->decode(&e, &w, cp.data(), 0, N, logical.data()) == RAD_OK, "exl3i r16: the decode hook decodes");
    bool ok = true;
    for (int64_t s = 0; s < N; ++s) ok = ok && !std::memcmp(&logical[(size_t)exl3i_r16_row(s, N) * K], &stored[(size_t)s * K], K * 4);
    check(ok, "exl3i r16: decode hook row exl3i_r16_row(s) = stored row s, every s");
    check(QI->decode(&e, &w, cp.data(), 100, 40, part.data()) == RAD_OK &&
          !std::memcmp(part.data(), &logical[(size_t)100 * K], part.size() * 4), "exl3i r16: a row range of the decode hook");
    for (const std::string* d : {&DIRR, &DIRR_BAD}) std::remove((*d + "/R16.npy").c_str());
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) { std::fprintf(stderr, "usage: exl3quant_test <exl3quant.so>\n"); return 2; }
    void* h = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!h) { std::fprintf(stderr, "dlopen: %s\n", dlerror()); return 2; }
    auto ver = (uint32_t (*)())dlsym(h, "rad_plugin_abi_version");
    auto inf = (const RadPluginInfo* (*)())dlsym(h, "rad_plugin_info");
    auto nq = (int (*)())dlsym(h, "rad_quant_count");
    auto at = (const RadQuantizerInfo* (*)(int))dlsym(h, "rad_quant_at");
    check(ver && inf && nq && at, "the plugin's ABI entry points");
    check(ver() == RAD_ABI_VERSION, "the plugin's ABI matches this radiance");
    const RadPluginInfo* pi = inf();
    check(pi && pi->kind == RAD_PLUGIN_QUANT && !std::strcmp(pi->name, "exl3_quant"), "it is the quant plugin");
    check(nq() == 2, "two quantisers");
    Q = at(0);
    check(Q && !std::strcmp(Q->name, "exl3"), "rad_quant_at(0) is exl3");
    QI = at(1);
    check(QI && !std::strcmp(QI->name, "exl3i") && QI->decode, "rad_quant_at(1) is exl3i, with a decoder");

    build_fixture();
    test_auto();
    test_explicit();
    test_refusals();
    test_quantize_partial();
    test_exl3i();
    test_exl3i_i4();
    test_exl3i_mad();
    test_exl3i_r16();

    for (const std::string* d : {&DIR, &DIRI, &DIRI4, &DIRI8C, &DIRR, &DIRR_BAD, &DIRM[0], &DIRM[1], &DIRM[2], &DIRM[3], &DIRM[4], &DIRM[5]}) {
        std::remove((*d + "/config.json").c_str());
        std::remove((*d + "/stamp.json").c_str());
        std::remove((*d + "/model.safetensors").c_str());
        ::rmdir(d->c_str());
    }
    std::fprintf(stderr, "%s: %d failure(s)\n", FAILS ? "FAIL" : "ok", FAILS);
    return FAILS ? 1 : 0;
}
