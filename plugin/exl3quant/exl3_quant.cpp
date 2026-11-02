/* exl3_quant.cpp -- the `exl3` quantiser: IMPORTS an exllamav3 export (turboderp's EXL3
 * conversions of Qwen3.8-27B, one per size point) into the canonical EXL3 encoding
 * (exl3import/include/exl3_encoding.h) for the qwen35_exl3 architecture of this tree.
 *
 *   blk.*.attn_qg.weight    exl3 src=$EXL3_SRC
 *
 * Nothing is quantised: exllamav3's trellis is the checkpoint's, read from `src=DIR`
 * (config.json + safetensors, its own index). `bits=` (1..8) must agree with the source's
 * trellis (last dimension 16*K); absent, K is read from the source per weight (the ladder:
 * one recipe serves every size point, each weight at its own K). `codebook=` (mul1, mcg,
 * 3inst, default mul1) must agree with the source's marker. A name that is not one of the
 * mapped weights is DECLINED (RAD_E_UNSUPPORTED) and the next recipe rule decides it.
 *
 * WHICH NAMES (the qwen35_exl3 architecture of this tree):
 *   blk.<L>.attn_qg.weight    ->  self_attn.q_proj            (query AND gate, one tensor)
 *   blk.<L>.attn_k.weight     ->  self_attn.k_proj
 *   blk.<L>.attn_v.weight     ->  self_attn.v_proj
 *   blk.<L>.attn_output.weight->  self_attn.o_proj
 *   blk.<L>.ffn_gate.weight   ->  mlp.gate_proj
 *   blk.<L>.ffn_up.weight     ->  mlp.up_proj
 *   blk.<L>.ffn_down.weight   ->  mlp.down_proj
 *   blk.<L>.ssm_qkv.weight    ->  linear_attn.in_proj_qkv
 *   blk.<L>.ssm_z.weight      ->  linear_attn.in_proj_z
 *   blk.<L>.ssm_out.weight    ->  linear_attn.out_proj
 *   output.weight             ->  lm_head                     (top-level; the embed fallback is plain)
 *   blk.<L>.ssm_in.weight is REFUSED by name: 10416 rows at this model is not in 128s, so the
 *   architecture serves ssm_qkv exl3 beside plain a/b (the GDN ops' optional gate/beta operands).
 * The MoE forms (blk.<L>.ffn_*_exps.<E>.weight) are kept for the qwen4exp architecture.
 */
#include "rad_quant.h"
#include "rad_abi_layout.h"
#include "exl3_encoding.h"
#include "exl3_layout.h"
#include "exl3_src.h"

#include <cinttypes>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

void say(const char* weight, const std::string& why) {
    std::fprintf(stderr, "radiance: exl3: '%s': %s\n", weight ? weight : "?", why.c_str());
}

struct Opts {
    std::string src;
    int bits = -1;   /* -1: auto, the source's K per weight */
    int codebook = EXL3_CB_MUL1;
};

const char kName[] = "exl3";
const RadQuantOption kOptions[] = {
    {"src", RAD_P_STR, nullptr,
     "directory of the EXL3 checkpoint the planes are imported from (exllamav3's layout, e.g. "
     "turboderp's conversion): config.json with quantization_config.quant_method exl3, and safetensors"},
    {"bits", RAD_P_INT, nullptr,
     "K, bits a weight, 1..8: every imported trellis must be K (its last dimension 16*K). Absent, "
     "K is the source's, per weight (the size ladder)"},
    {"codebook", RAD_P_STR, "mul1",
     "mul1 | mcg | 3inst; every imported projection's marker must name it (.mul1 / .mcg / none)"},
};

/* The options, typed by the converter from kOptions. */
bool read_opts(const RadParam* o, int n, Opts* out, std::string* why) {
    for (int i = 0; i < n; ++i) {
        const char* k = o[i].key;
        if (!std::strcmp(k, "src") && o[i].kind == RAD_P_STR && o[i].sval) out->src = o[i].sval;
        else if (!std::strcmp(k, "bits") && o[i].kind == RAD_P_INT) out->bits = (int)o[i].ival;
        else if (!std::strcmp(k, "codebook") && o[i].kind == RAD_P_STR && o[i].sval) {
            out->codebook = exl3_codebook_from_name(o[i].sval);
            if (out->codebook < 0) {
                *why = std::string("codebook=") + o[i].sval + " is not one of mul1, mcg, 3inst";
                return false;
            }
        } else {
            *why = std::string("option '") + k + "' is not one this quantiser takes (src, bits, codebook)";
            return false;
        }
    }
    if (out->src.empty()) { *why = "src=DIR (the EXL3 checkpoint) is required"; return false; }
    if (out->bits > 0 && (out->bits < EXL3_GEMM_BITS_MIN || out->bits > EXL3_GEMM_BITS_MAX)) {
        *why = "bits=" + std::to_string(out->bits) + ": EXL3 dtypes exist for K 1..8 (exl3k1..exl3k8)";
        return false;
    }
    return true;
}

/* blk.<L>.ffn_gate_up_exps.<E>.weight | blk.<L>.ffn_down_exps.<E>.weight */
struct Name {
    enum Kind { kMoE, kDense, kMtp, kHead } kind = kMoE;
    int layer = -1;
    long long expert = -1;
    bool stacked = false;
    bool fused = false;    /* ssm_in: recognised, refused by name in encoding() */
    const char* part[2] = { nullptr, nullptr };   /* dense: the checkpoint projection(s) */
};

struct DenseRule {
    const char* name;
    const char* part[2];
    bool stacked;
};

static const DenseRule kDense[] = {
    { "attn_qg", { "self_attn.q_proj", nullptr }, false },
    { "attn_k", { "self_attn.k_proj", nullptr }, false },
    { "attn_v", { "self_attn.v_proj", nullptr }, false },
    { "attn_out", { "self_attn.o_proj", nullptr }, false },
    { "attn_output", { "self_attn.o_proj", nullptr }, false },
    { "ffn_gate_up", { "mlp.gate_proj", "mlp.up_proj" }, true },
    { "ffn_gate", { "mlp.gate_proj", nullptr }, false },   /* the qwen35_exl3 containers' name */
    { "ffn_up", { "mlp.up_proj", nullptr }, false },
    { "ffn_down", { "mlp.down_proj", nullptr }, false },
    { "ssm_qkv", { "linear_attn.in_proj_qkv", nullptr }, false },
    { "ssm_inz", { "linear_attn.in_proj_qkv", nullptr }, false },   /* legacy: qkv only, the rest plain */
    { "ssm_z", { "linear_attn.in_proj_z", nullptr }, false },
    { "ssm_out", { "linear_attn.out_proj", nullptr }, false },
};

bool parse_name(const char* s, Name* out) {
    int at = -1;
    if (!s) return false;
    if (std::strcmp(s, "output.weight") == 0) {
        out->kind = Name::kHead;
        out->part[0] = "lm_head";
        return true;
    }
    if (std::sscanf(s, "blk.%d.ffn_gate_up_exps.%lld.weight%n", &out->layer, &out->expert, &at) == 2 &&
        at > 0 && s[at] == 0) {
        out->stacked = true;
        return out->layer >= 0 && out->expert >= 0;
    }
    if (at = -1, std::sscanf(s, "blk.%d.ffn_down_exps.%lld.weight%n", &out->layer, &out->expert, &at) ==
               2 &&
        at > 0 && s[at] == 0)
        return out->layer >= 0 && out->expert >= 0;
    char part[4104];
    /* %[^...] rather than %[!...]: this host's scanf does not treat `!` as the set negator. */
    if (at = -1, std::sscanf(s, "blk.%d.ssm_in.weight%n", &out->layer, &at) == 1 && at > 0 &&
        s[at] == 0)
        return (out->kind = Name::kDense, out->fused = true, out->layer >= 0);
    if (at = -1, std::sscanf(s, "blk.%d.%4095[^.\n\t]%n", &out->layer, part, &at) == 2 && at > 0 &&
        std::strcmp(s + at, ".weight") == 0)
        for (const auto& r : kDense) {
            if (std::strcmp(part, r.name)) continue;
            out->kind = Name::kDense;
            out->stacked = r.stacked;
            out->part[0] = r.part[0];
            out->part[1] = r.part[1];
            return out->layer >= 0;
        }
    if (at = -1, std::sscanf(s, "mtp.%4095[^.\n\t]%n", part, &at) == 1 && at > 0 &&
        std::strcmp(s + at, ".weight") == 0)
        for (const auto& r :
             { DenseRule{ "mlp_gate_up", { "mlp.gate_proj", "mlp.up_proj" }, true },
               DenseRule{ "mlp_down", { "mlp.down_proj", nullptr }, false } }) {
            if (std::strcmp(part, r.name)) continue;
            out->kind = Name::kMtp;
            out->stacked = r.stacked;
            out->part[0] = r.part[0];
            out->part[1] = r.part[1];
            return true;
        }
    return false;
}

/* The prefix a dense/mtp weight's projections live under, and its source layer bound. */
int prefix_for(const Name& nm, exl3::Source* s, char* prefix, size_t n) {
    if (nm.kind == Name::kHead)
        prefix[0] = 0;   /* the head is a top-level tensor (lm_head) */
    else if (nm.kind == Name::kMtp) std::snprintf(prefix, n, "mtp.layers.0");
    else if (nm.layer < s->n_layers())
        std::snprintf(prefix, n, "model.language_model.layers.%d", nm.layer);
    else {
        say(nm.layer >= 0 ? "" : "?", "layer " + std::to_string(nm.layer) + " is past the source's " +
                                     std::to_string(s->n_layers()) + " layers");
        return RAD_E_NOTFOUND;
    }
    return RAD_OK;
}

struct Part {
    const char* proj;    /* gate_proj | up_proj | down_proj ... */
    int64_t row0, rows;  /* its rows of the logical weight */
    int suh_plane;
};

/* The K a projection's trellis states, from its last dimension: -1 with `why` on a refusal. */
int trellis_bits(exl3::Source* s, const std::string& base, int* cb, std::string* why) {
    exl3::Tensor t;
    const int f = s->find(base + ".trellis", &t, why);
    if (f < 0) return RAD_E_IO;
    if (f == 0) { *why = base + ".trellis is not in the source"; return RAD_E_NOTFOUND; }
    if (t.dtype != "I16" || t.shape.size() != 3) {
        *why = base + ".trellis is " + t.dtype + " of rank " + std::to_string(t.shape.size()) +
               "; exllamav3 writes I16 [k/16, n/16, 16*K]";
        return RAD_E_FORMAT;
    }
    if (t.shape[2] % 16 == 8) {
        *why = base + ".trellis has a last dimension of " + std::to_string(t.shape[2]) +
               ": half-integer K = " + std::to_string(t.shape[2] / 16) + ".5 (exllamav3 1.5.2), "
               "which nothing here decodes";
        return RAD_E_UNSUPPORTED;
    }
    if (t.shape[2] % 16 != 0) {
        *why = base + ".trellis has a last dimension of " + std::to_string(t.shape[2]) + ", not 16*K";
        return RAD_E_FORMAT;
    }
    const int bits = (int)(t.shape[2] / 16);
    if (bits < EXL3_GEMM_BITS_MIN || bits > EXL3_GEMM_BITS_MAX) {
        *why = base + " is K=" + std::to_string(bits) + " (trellis last dimension " +
               std::to_string(t.shape[2]) + "); this reads K 1..8";
        return RAD_E_DTYPE;
    }
    /* The codebook a projection's marker names: 1 found (in *cb), or a refusal (status, `why`). */
    static const struct { const char* tag; uint32_t value; int cb; } kMarkers[] = {
        {"mul1", EXL3_MUL1_MARKER, EXL3_CB_MUL1}, {"mcg", EXL3_MCG_MARKER, EXL3_CB_MCG}};
    int found = 0;
    *cb = EXL3_CB_3INST;   /* no marker: exllamav3's 3inst */
    for (const auto& m : kMarkers) {
        exl3::Tensor mt;
        uint32_t v = 0;
        const int mf = s->find(base + "." + m.tag, &mt, why);
        if (mf < 0) return RAD_E_IO;
        if (mf == 0) continue;
        if (mt.dtype != "I32" || !mt.shape.empty() || mt.bytes() != 4) {
            *why = base + "." + m.tag + " is " + mt.dtype + " of rank " + std::to_string(mt.shape.size()) +
                   "; a codebook marker is an I32 scalar";
            return RAD_E_FORMAT;
        }
        if (!s->read(mt, &v, why)) return RAD_E_IO;
        if (v != m.value) {
            char buf[160];
            std::snprintf(buf, sizeof buf, " holds 0x%08" PRIX32 ", not the %s marker 0x%08" PRIX32,
                         v, m.tag, m.value);
            *why = base + "." + m.tag + buf;
            return RAD_E_FORMAT;
        }
        *cb = m.cb;
        ++found;
    }
    if (found > 1) {
        *why = base + " carries both the mul1 and the mcg marker; a projection has one codebook";
        return RAD_E_FORMAT;
    }
    return bits;
}

/* The K this weight takes: the source's per part (which must agree across a stacked weight), or
 * bits= when the recipe names it (checked against the source). */
int resolve_bits(exl3::Source* s, const Name& nm, const Opts& op, char* prefix, size_t n,
                std::string* why) {
    const int n_part = nm.part[1] ? 2 : 1;
    int bits = -1;
    for (int i = 0; i < n_part; ++i) {
        const std::string base = prefix[0] ? std::string(prefix) + "." + nm.part[i] : nm.part[i];
        int cb = 0;
        const int kb = trellis_bits(s, base, &cb, why);
        if (kb < 0) return kb;
        if (cb != op.codebook) {
            *why = base + " is codebook " + exl3_codebook_name(cb) + " (by its marker); the recipe "
               "says codebook=" + exl3_codebook_name(op.codebook);
            return RAD_E_DTYPE;
        }
        if (bits < 0) bits = kb;
        else if (bits != kb) {
            *why = "a stacked weight's parts are K=" + std::to_string(bits) + " and K=" +
                   std::to_string(kb) + "; one encoding names one K";
            return RAD_E_DTYPE;
        }
    }
    if (op.bits > 0 && op.bits != bits) {
        *why = "is K=" + std::to_string(bits) + " in the source; the recipe says bits=" +
               std::to_string(op.bits);
        return RAD_E_DTYPE;
    }
    return bits;
}

int encoding(const RadParam* o, int n_o, const RadQuantWeight* w, RadEncoding* out) {
    Name nm;
    Opts op;
    std::string why;
    if (!parse_name(w->name, &nm)) return RAD_E_UNSUPPORTED;
    if (nm.fused) {
        say(w->name, "ssm_in is served as ssm_qkv (exl3) beside plain a/b: the fused 10416-row "
                     "weight is not in 128s at this model");
        return RAD_E_UNSUPPORTED;
    }
    if (!read_opts(o, n_o, &op, &why)) { say(w->name, why); return RAD_E_INVAL; }
    if (w->rank != 2 || w->rows <= 0 || w->cols <= 0 || w->rows % EXL3_HAD || w->cols % EXL3_HAD ||
        (nm.stacked && w->rows % (2 * EXL3_HAD))) {
        say(w->name, "a [" + std::to_string(w->rows) + ", " + std::to_string(w->cols) + "] weight: EXL3 needs "
                     "rows and columns in 128s (both rotations), a stacked gate_up's halves too");
        return RAD_E_SHAPE;
    }
    if (nm.stacked && w->rows / 2 % EXL3_HAD)
        say(w->name, "a stacked weight's halves must be in 128s");
    exl3::Source* s = exl3::Source::open(op.src, &why);
    if (!s) { say(w->name, why); return RAD_E_FORMAT; }
    char prefix[160];
    const int st = prefix_for(nm, s, prefix, sizeof prefix);
    if (st != RAD_OK) return st;
    int bits;
    if ((bits = resolve_bits(s, nm, op, prefix, sizeof prefix, &why)) < 0) {
        say(w->name, why);
        return bits;
    }
    return exl3_encoding_make(bits, op.codebook, nm.stacked, out);
}

int64_t row_block(const RadParam*, int, const RadQuantWeight*) { return 0; }

/* ------------------------------------------------------------------ the import */

/* One tensor, checked for dtype and shape, read into dst. */
int fetch(exl3::Source* s, const std::string& name, const char* dtype, std::vector<int64_t> shape, void* dst,
          std::string* why) {
    exl3::Tensor t;
    const int f = s->find(name, &t, why);
    if (f < 0) return RAD_E_IO;
    if (f == 0) { *why = name + " is not in the source"; return RAD_E_NOTFOUND; }
    if (t.dtype != dtype || t.shape != shape) {
        std::string want, got;
        for (int64_t d : shape) want += (want.empty() ? "" : ", ") + std::to_string(d);
        for (int64_t d : t.shape) got += (got.empty() ? "" : ", ") + std::to_string(d);
        *why = name + " is " + t.dtype + " [" + got + "]; the weight needs " + dtype + " [" + want + "]";
        return RAD_E_SHAPE;
    }
    return s->read(t, dst, why) ? RAD_OK : RAD_E_IO;
}

int import_part(exl3::Source* s, const std::string& prefix, const Part& p, int bits, int codebook,
                const RadQuantWeight* w, void* const* planes, std::string* why) {
    const std::string base = prefix[0] ? prefix + "." + p.proj : p.proj;   /* the head is top-level */
    const int64_t k = w->cols, n = p.rows;
    int cb = 0;

    /* K, the marker and the tensor's basic form, in one checked read. */
    const int kb = trellis_bits(s, base, &cb, why);
    if (kb < 0) return kb;
    exl3::Tensor t;
    int st = s->find(base + ".trellis", &t, why);
    if (st < 0) return RAD_E_IO;
    exl3::Tensor b;
    if ((st = s->find(base + ".bias", &b, why)) != 0) {
        if (st < 0) return RAD_E_IO;
        *why = base + " has a .bias; the EXL3 expert ops have no bias term";
        return RAD_E_UNSUPPORTED;
    }
    if (cb != codebook) {
        *why = base + " is codebook " + exl3_codebook_name(cb) + " (by its marker); the recipe says codebook=" +
               exl3_codebook_name(codebook);
        return RAD_E_DTYPE;
    }
    if (kb != bits) {
        *why = base + " is K=" + std::to_string(kb) + " (trellis last dimension " +
               std::to_string(t.shape[2]) + "); this weight is K=" + std::to_string(bits);
        return RAD_E_DTYPE;
    }
    if (t.shape[0] * 16 != k || t.shape[1] * 16 != n) {
        *why = base + ".trellis is [" + std::to_string(t.shape[0]) + ", " + std::to_string(t.shape[1]) +
               ", " + std::to_string(t.shape[2]) + "], tiles of a [" + std::to_string(t.shape[0] * 16) + ", " +
               std::to_string(t.shape[1] * 16) + "] weight; this part of '" + w->name + "' is k=" +
               std::to_string(k) + " in, n=" + std::to_string(n) + " out";
        return RAD_E_SHAPE;
    }

    /* suh and svh straight into their planes; the trellis through the layout into the codes plane */
    uint16_t* svh = static_cast<uint16_t*>(planes[EXL3_PLANE_SVH]) + p.row0;
    const int fs = fetch(s, base + ".suh", "F16", {k}, planes[p.suh_plane], why);
    if (fs != RAD_OK) return fs;
    if (fetch(s, base + ".svh", "F16", {n}, svh, why) != RAD_OK) return RAD_E_SHAPE;
    std::vector<uint16_t> trellis((size_t)(t.bytes() / 2));
    if (!s->read(t, trellis.data(), why)) return RAD_E_IO;
    const int64_t rb = exl3_codes_row_bytes(k, bits);
    uint8_t* codes = static_cast<uint8_t*>(planes[EXL3_PLANE_CODES]) + p.row0 * rb;
    if (exl3_record_to_codes(trellis.data(), n, k, bits, codes, rb) != EXL3_OK) {
        *why = base + ": the trellis does not fit the codes plane";
        return RAD_E_SHAPE;
    }
    return RAD_OK;
}

int quantize(const RadParam* o, int n_o, const RadQuantWeight* w, float* /* ignored: import */,
             int64_t row0, int64_t rows, void* const* planes) {
    Name nm;
    Opts op;
    std::string why;
    if (!parse_name(w->name, &nm)) { say(w->name, "is not a mapped dense, MTP, head or expert weight");
        return RAD_E_UNSUPPORTED; }
    if (!read_opts(o, n_o, &op, &why)) { say(w->name, why); return RAD_E_INVAL; }
    if (nm.fused) { say(w->name, "ssm_in is served as ssm_qkv beside plain a/b (see the recipe)");
        return RAD_E_UNSUPPORTED; }
    if (row0 != 0 || rows != w->rows) {
        say(w->name, "rows [" + std::to_string(row0) + ", " + std::to_string(row0 + rows) + ") of " +
                     std::to_string(w->rows) + ": this quantiser takes a weight whole (row_block 0)");
        return RAD_E_STATE;
    }
    exl3::Source* s = exl3::Source::open(op.src, &why);
    if (!s) { say(w->name, why); return RAD_E_FORMAT; }
    char prefix[160];
    const int st = prefix_for(nm, s, prefix, sizeof prefix);
    if (st != RAD_OK) return st;
    int bits;
    if ((bits = resolve_bits(s, nm, op, prefix, sizeof prefix, &why)) < 0) {
        say(w->name, why);
        return bits;
    }

    if (nm.kind == Name::kMoE) {
        if (nm.layer < s->n_layers())
            std::snprintf(prefix, sizeof prefix, "model.language_model.layers.%d.mlp.experts.%lld",
                          nm.layer, nm.expert);
        else if (nm.layer == s->n_layers())
            std::snprintf(prefix, sizeof prefix, "mtp.layers.0.mlp.experts.%lld", nm.expert);
        else {
            say(w->name, "layer " + std::to_string(nm.layer) + " is past the source's " +
                         std::to_string(s->n_layers()) + " layers and its MTP head (layer " +
                         std::to_string(s->n_layers()) + ")");
            return RAD_E_NOTFOUND;
        }
        const Part gate_up[2] = {{"gate_proj", 0, rows / 2, EXL3_PLANE_SUH},
                                 {"up_proj", rows / 2, rows / 2, EXL3_PLANE_SUH1}};
        const Part down[1] = {{"down_proj", 0, rows, EXL3_PLANE_SUH}};
        const Part* parts = nm.stacked ? gate_up : down;
        for (int i = 0; i < (nm.stacked ? 2 : 1); ++i) {
            const int rc = import_part(s, prefix, parts[i], bits, op.codebook, w, planes, &why);
            if (rc != RAD_OK) { say(w->name, why); return rc; }
        }
        return RAD_OK;
    }

    const int n_part = nm.part[1] ? 2 : 1;
    for (int i = 0; i < n_part; ++i) {
        const Part p{ nm.part[i], i == 0 ? 0 : w->rows / 2, nm.part[1] ? w->rows / 2 : w->rows,
                      i == 0 ? EXL3_PLANE_SUH : EXL3_PLANE_SUH1 };
        const int rc = import_part(s, prefix, p, bits, op.codebook, w, planes, &why);
        if (rc != RAD_OK) { say(w->name, why); return rc; }
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ the decoder (oracle, kbench, error report) */

int decode(const RadEncoding* e, const RadQuantWeight* w, const void* const* planes, int64_t row0,
           int64_t rows, float* out) {
    int bits = 0, cb = 0, stacked = 0;
    const int st = exl3_encoding_read(e, &bits, &cb, &stacked);
    if (st != RAD_OK) return st;   /* RAD_E_UNSUPPORTED: not ours; RAD_E_FORMAT: says exl3, is not */
    Exl3View v;
    std::memset(&v, 0, sizeof v);
    v.rows = w->rows;
    v.cols = w->cols;
    v.bits = bits;
    v.codebook = cb;
    v.codes = static_cast<const uint8_t*>(planes[EXL3_PLANE_CODES]);
    v.suh = static_cast<const uint16_t*>(planes[EXL3_PLANE_SUH]);
    v.svh = static_cast<const uint16_t*>(planes[EXL3_PLANE_SVH]);
    v.suh1 = stacked ? static_cast<const uint16_t*>(planes[EXL3_PLANE_SUH1]) : nullptr;
    switch (exl3_decode_rows(&v, row0, rows, out)) {
        case EXL3_OK: return RAD_OK;
        case EXL3_E_SHAPE: return RAD_E_SHAPE;
        case EXL3_E_NOMEM: return RAD_E_NOMEM;
        default: return RAD_E_INVAL;
    }
}

const RadQuantizerInfo kQuant[] = {{
    kName,
    "imports EXL3 (exllamav3 trellis) dense and expert weights from src=DIR into the canonical "
    "exl3 encoding; K per weight from the source when bits= is absent (the size ladder), "
    "decodes for the oracle",
    kOptions, (int)(sizeof kOptions / sizeof kOptions[0]),
    encoding, row_block, quantize, decode,
}};

const RadPluginInfo kInfo = {
    RAD_PLUGIN_QUANT, "exl3_quant", "0.2.0",
    "the exl3 quantiser: EXL3 weights imported from an exllamav3 checkpoint (K 1..8)", "host",
};

}  // namespace

extern "C" uint32_t rad_plugin_abi_version(void) { return RAD_ABI_VERSION; }
RAD_PLUGIN_ABI_LAYOUT_EXPORT
extern "C" const RadPluginInfo* rad_plugin_info(void) { return &kInfo; }
extern "C" int rad_quant_count(void) { return 1; }
extern "C" const RadQuantizerInfo* rad_quant_at(int i) { return i == 0 ? &kQuant[0] : nullptr; }
