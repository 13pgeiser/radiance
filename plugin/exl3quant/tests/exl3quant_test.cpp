/* exl3quant_test.cpp -- the `exl3` quantiser through its plugin ABI, the way rad-convert drives it: dlopen the
 * built .so, take rad_quant_at(0), call encoding / row_block / quantize / decode. The fixture is built here,
 * in C++ (no python): a three-layer EXL3 export in turboderp's layout with a K per tensor
 * (1, 2, 3, 4, 5, 8), one 3inst tensor, one .bias defect, so the one-recipe ladder path (bits absent:
 * K from the source) is what is exercised, beside the explicit-bits checks and the R12 refusals. */
#include "rad_quant.h"
#include "exl3_encoding.h"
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
    check(nq() == 1, "one quantiser");
    Q = at(0);
    check(Q && !std::strcmp(Q->name, "exl3"), "rad_quant_at(0) is exl3");

    build_fixture();
    test_auto();
    test_explicit();
    test_refusals();
    test_quantize_partial();

    std::remove((DIR + "/config.json").c_str());
    std::remove((DIR + "/model.safetensors").c_str());
    ::rmdir(DIR.c_str());
    std::fprintf(stderr, "%s: %d failure(s)\n", FAILS ? "FAIL" : "ok", FAILS);
    return FAILS ? 1 : 0;
}
