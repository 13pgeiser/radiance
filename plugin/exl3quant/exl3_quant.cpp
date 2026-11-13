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
 *   blk.<L>.ssm_ab.weight     ->  linear_attn.in_proj_ab      (a | b | padding to 128 rows, as one trellis: the
 *                                                              quantizer's fused key; qwen35_exl3 maps it, #178-02)
 *   output.weight             ->  lm_head                     (top-level; the embed fallback is plain)
 *   token_embd.weight         ->  model.language_model.embed_tokens   (exl3i only: a trellis token table, served by
 *                                 exl3dense's embed_exl3i from the stored record; the exl3 quantiser declines it)
 *   blk.<L>.ssm_in.weight is REFUSED by name: 10416 rows at this model is not in 128s, so the
 *   architecture serves ssm_qkv exl3 beside plain a/b (the GDN ops' optional gate/beta operands).
 * The MoE forms (blk.<L>.ffn_*_exps.<E>.weight) are kept for the qwen4exp architecture.
 */
#include "rad_quant.h"
#include "rad_abi_layout.h"
#include "exl3_encoding.h"
#include "exl3_layout.h"
#include "exl3_src.h"
#include "exl3i_encoding.h"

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
    enum Kind { kMoE, kDense, kMtp, kHead, kEmbed } kind = kMoE;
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
    { "ssm_ab", { "linear_attn.in_proj_ab", nullptr }, false },   /* a | b | padding, one trellis (#178-02) */
};

bool parse_name(const char* s, Name* out) {
    int at = -1;
    if (!s) return false;
    if (std::strcmp(s, "output.weight") == 0) {
        out->kind = Name::kHead;
        out->part[0] = "lm_head";
        return true;
    }
    if (std::strcmp(s, "token_embd.weight") == 0) {   /* exl3i only (encoding / quantize decline it) */
        out->kind = Name::kEmbed;
        out->part[0] = "model.language_model.embed_tokens";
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
    if (nm.kind == Name::kHead || nm.kind == Name::kEmbed)
        prefix[0] = 0;   /* the head and the token table are top-level tensors (lm_head, the full embed_tokens name) */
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
    if (!parse_name(w->name, &nm) || nm.kind == Name::kEmbed) return RAD_E_UNSUPPORTED;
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
    if (!parse_name(w->name, &nm) || nm.kind == Name::kEmbed) { say(w->name, "is not a mapped dense, MTP, head or expert weight");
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

/* ================================================================== exl3i: EXL3-V3's weights (any rate m / 16)
 *
 *   blk.*.ffn_down.weight    exl3i src=$LEVEL_DIR codebook=mul1i8
 *
 * IMPORTS a trellis written by our quantizer (rad-exl3-mix quantize/ourq.py: exllamav3's layout, one level a directory,
 * fractional K included) or by exllamav3 into the exl3i encoding (include/exl3i_encoding.h). Nothing is quantised.
 * The rate comes from the trellis' last dimension, 16 K = m (even, 2..128; a stacked weight's parts must agree;
 * rate= checks it when given). The codebook cannot be read off the trellis -- the int8-rounded one and the int4 grid
 * leave the same mul1 marker -- so codebook= is required, and checked against the level's stamp.json (ourq's settings:
 * codebook i8 = mul1i8, i4 = mul1i4, mul1 = mul1, mad = mad (#177-03: rxq / ourq --codebook mad; the a / b the stamp
 * records, args.mad or args.mad_a / mad_b, must be exl3i's), hash = mad (#177 w139's stage-3 levels: ourq / rxq
 * --codebook hash, exl3hashm's default A and B with no output map; ourq's args.hash tag, when there, must say so); any
 * other, e.g. i8c, has no exl3i codebook and is refused) when the directory has one. Same weight names as `exl3`, plus
 * token_embd.weight (the source's model.language_model.embed_tokens trellis, e.g. ourq's head path run on the token
 * table with an identity input Hessian and its keys renamed): served by exl3dense's embed_exl3i, which decodes the
 * token's 128-row block from the stored record (no load-time expansion). */

struct OptsI {
    std::string src;
    int m = -1;    /* rate=: m / 16, or -1 (the source's) */
    int cb = -1;   /* codebook=, required */
    int r16 = 0;   /* rows=r16: the rows are stored in R16 order (the head, #155; exl3i_encoding.h version 3) */
};

const char kNameI[] = "exl3i";
const RadQuantOption kOptionsI[] = {
    {"src", RAD_P_STR, nullptr,
     "the level directory the planes are imported from: ourq.py's output (or any exllamav3 layout): config.json, "
     "model.safetensors.index.json and safetensors shards"},
    {"codebook", RAD_P_STR, nullptr,
     "mul1 | mul1i8 | mul1i4 | mad (required: the trellis does not say which; checked against src/stamp.json when present)"},
    {"rate", RAD_P_STR, nullptr, "K as text (2.25, 0.5, 4): every imported trellis must be at this rate"},
    {"rows", RAD_P_STR, nullptr,
     "natural (default) | r16: the rows were quantized in R16 order (ourq --head-perm R16.npy, the head; checked against "
     "src/stamp.json and the permutation file when readable) and stay so; the kernel un-permutes its output"},
};

bool read_opts_i(const RadParam* o, int n, OptsI* out, std::string* why) {
    for (int i = 0; i < n; ++i) {
        const char* k = o[i].key;
        if (!std::strcmp(k, "src") && o[i].kind == RAD_P_STR && o[i].sval) out->src = o[i].sval;
        else if (!std::strcmp(k, "codebook") && o[i].kind == RAD_P_STR && o[i].sval) {
            out->cb = exl3i_codebook_from_name(o[i].sval);
            if (out->cb < 0) { *why = std::string("codebook=") + o[i].sval + " is not mul1, mul1i8, mul1i4 or mad"; return false; }
        } else if (!std::strcmp(k, "rate") && o[i].kind == RAD_P_STR && o[i].sval) {
            out->m = exl3i_rate_parse(o[i].sval);
            if (out->m < 0) { *why = std::string("rate=") + o[i].sval + " is not a rate (1/8 steps, 0.125 .. 8)"; return false; }
        } else if (!std::strcmp(k, "rows") && o[i].kind == RAD_P_STR && o[i].sval) {
            if (!std::strcmp(o[i].sval, "r16")) out->r16 = 1;
            else if (!std::strcmp(o[i].sval, "natural")) out->r16 = 0;
            else { *why = std::string("rows=") + o[i].sval + " is not natural or r16"; return false; }
        } else {
            *why = std::string("option '") + k + "' is not one this quantiser takes (src, codebook, rate, rows)";
            return false;
        }
    }
    if (out->src.empty()) { *why = "src=DIR (the level) is required"; return false; }
    if (out->cb < 0) { *why = "codebook= is required (mul1, mul1i8, mul1i4 or mad: the trellis does not say)"; return false; }
    return true;
}

/* The level's own record of its codebook (ourq.py's stamp.json: a list of runs, the last one's args.codebook):
 * true when it agrees with cb or the directory has no stamp; false with `why` otherwise. */
bool stamp_agrees(const std::string& dir, int cb, std::string* why) {
    std::string text, err;
    if (!exl3::read_file(dir + "/stamp.json", &text, &err)) return true;   /* exllamav3 / turboderp: no stamp */
    exl3::Json j;
    if (!exl3::parse_json(text.data(), text.data() + text.size(), &j, &err) || j.kind != exl3::Json::Arr || j.arr.empty()) {
        *why = dir + "/stamp.json: not ourq's stamp list" + (err.empty() ? "" : " (" + err + ")");
        return false;
    }
    const exl3::Json* args = j.arr.back().get("args");
    const exl3::Json* c = args ? args->get("codebook") : nullptr;
    const std::string have = c && c->kind == exl3::Json::Str ? c->str : "mul1";   /* ourq's default */
    const int hc = have == "i8" ? EXL3I_CB_MUL1I8 : have == "i4" ? EXL3I_CB_MUL1I4 : have == "mul1" ? EXL3I_CB_MUL1
                 : have == "mad" || have == "hash" ? EXL3I_CB_MAD : -1;
    if (hc == EXL3I_CB_MAD && args) {
        /* the code's constants where the level records them -- rxq: args.mad {a, b} as hex text; ourq --codebook mad:
         * args.mad_a / mad_b; ourq --codebook hash (#177 w139): args.hash "A-B[-map]" -- must be exl3i's (no output map) */
        char want[32];
        std::snprintf(want, sizeof want, "%06x-%08x", (unsigned)EXL3I_MAD_A, (unsigned)EXL3I_MAD_B);
        auto num = [](const exl3::Json* j, unsigned long long* v) {
            if (!j) return false;
            if (j->kind == exl3::Json::Num) { *v = (unsigned long long)j->num; return true; }
            if (j->kind == exl3::Json::Str) { char* e = nullptr; *v = std::strtoull(j->str.c_str(), &e, 0); return e && !*e && !j->str.empty(); }
            return false;
        };
        const exl3::Json* t = args->get("hash");
        const exl3::Json* m = args->get("mad");
        unsigned long long a = EXL3I_MAD_A, b = EXL3I_MAD_B;
        bool ok = true;
        if (t) ok = t->kind == exl3::Json::Str && t->str == want;
        if (ok && m) ok = m->kind == exl3::Json::Obj && num(m->get("a"), &a) && num(m->get("b"), &b);
        if (ok && args->get("mad_a")) ok = num(args->get("mad_a"), &a);
        if (ok && args->get("mad_b")) ok = num(args->get("mad_b"), &b);
        if (!ok || a != EXL3I_MAD_A || b != EXL3I_MAD_B) {
            *why = dir + " was quantized with another mad / hash code (stamp.json's a, b or hash tag); codebook=mad is " + want;
            return false;
        }
    }
    if (hc != cb) {
        *why = dir + " was quantized with codebook " + have + " (stamp.json); the recipe says codebook=" +
               exl3i_codebook_name(cb);
        return false;
    }
    return true;
}

/* The level's record of a row permutation (ourq.py --head-perm: stamp.json's last run, args.head_perm, the .npy path;
 * stored row j = natural row perm[j]) against rows=: r16 wants one whose file, when readable, is exactly the R16 closed
 * form (exl3i_r16_row) for `rows` rows; natural wants none. True when they agree (or the directory has no stamp). */
bool read_npy_i64(const std::string& path, std::vector<int64_t>* v, std::string* why) {
    std::string t, err;
    if (!exl3::read_file(path, &t, &err)) { *why = path + ": " + err; return false; }
    if (t.size() < 10 || t.compare(0, 6, "\x93NUMPY") != 0) { *why = path + ": not a .npy file"; return false; }
    const size_t hl = (unsigned char)t[6] == 1 ? (size_t)(unsigned char)t[8] | (size_t)(unsigned char)t[9] << 8
                                                : (size_t)(unsigned char)t[8] | (size_t)(unsigned char)t[9] << 8 |
                                                      (size_t)(unsigned char)t[10] << 16 | (size_t)(unsigned char)t[11] << 24;
    const size_t off = ((unsigned char)t[6] == 1 ? 10 : 12) + hl;
    if (off > t.size()) { *why = path + ": a truncated .npy header"; return false; }
    const std::string h = t.substr(0, off);
    const bool i8 = h.find("'<i8'") != std::string::npos, i4 = h.find("'<i4'") != std::string::npos;
    if ((!i8 && !i4) || h.find("'fortran_order': False") == std::string::npos) { *why = path + ": not a C-order int64 / int32 vector"; return false; }
    const size_t es = i8 ? 8 : 4, n = (t.size() - off) / es;
    v->resize(n);
    for (size_t i = 0; i < n; ++i) {
        int64_t x = 0;
        if (i8) std::memcpy(&x, t.data() + off + i * 8, 8);
        else { int32_t y; std::memcpy(&y, t.data() + off + i * 4, 4); x = y; }
        (*v)[i] = x;
    }
    return true;
}

bool perm_agrees(const std::string& dir, int r16, int64_t rows, std::string* why) {
    std::string text, err;
    if (!exl3::read_file(dir + "/stamp.json", &text, &err)) {
        if (r16) { *why = dir + " has no stamp.json: rows=r16 wants ourq's record of the head permutation"; return false; }
        return true;
    }
    exl3::Json j;
    if (!exl3::parse_json(text.data(), text.data() + text.size(), &j, &err) || j.kind != exl3::Json::Arr || j.arr.empty()) {
        *why = dir + "/stamp.json: not ourq's stamp list";
        return false;
    }
    const exl3::Json* args = j.arr.back().get("args");
    const exl3::Json* hp = args ? args->get("head_perm") : nullptr;
    const bool has = hp && hp->kind == exl3::Json::Str && !hp->str.empty();
    if (!r16) {
        if (has) { *why = dir + " was quantized with head_perm " + hp->str + " (stamp.json): give rows=r16"; return false; }
        return true;
    }
    if (!has) { *why = "rows=r16, but " + dir + "/stamp.json records no head_perm"; return false; }
    std::vector<int64_t> p;
    std::string e2;
    if (!read_npy_i64(hp->str, &p, &e2)) {
        std::fprintf(stderr, "exl3i: %s (the stamp's head_perm) unreadable here (%s): rows=r16 taken from the recipe\n",
                     hp->str.c_str(), e2.c_str());
        return true;
    }
    if ((int64_t)p.size() != rows) { *why = hp->str + " has " + std::to_string(p.size()) + " rows; the weight " + std::to_string(rows); return false; }
    for (int64_t s = 0; s < rows; ++s)
        if (p[s] != exl3i_r16_row(s, rows)) {
            *why = hp->str + " is not the R16 order (stored row " + std::to_string(s) + " = natural row " + std::to_string(p[s]) +
                   ", R16 says " + std::to_string(exl3i_r16_row(s, rows)) + ")";
            return false;
        }
    return true;
}

/* m of one projection's trellis (I16 [k/16, n/16, m]) and its marker (mul1: all three codebooks write it). */
int trellis_m(exl3::Source* s, const std::string& base, int64_t k, int64_t n, exl3::Tensor* t, std::string* why) {
    const int f = s->find(base + ".trellis", t, why);
    if (f < 0) return RAD_E_IO;
    if (f == 0) { *why = base + ".trellis is not in the source"; return RAD_E_NOTFOUND; }
    if (t->dtype != "I16" || t->shape.size() != 3) {
        *why = base + ".trellis is " + t->dtype + " of rank " + std::to_string(t->shape.size()) + "; want I16 [k/16, n/16, 16 K]";
        return RAD_E_FORMAT;
    }
    const int64_t m = t->shape[2];
    if (m > 1000 || !exl3i_rate_ok((int)m)) {
        *why = base + ".trellis has a last dimension of " + std::to_string(m) + ": not 16 K for a rate in 1/8 steps up to 8";
        return RAD_E_FORMAT;
    }
    if (t->shape[0] * 16 != k || t->shape[1] * 16 != n) {
        *why = base + ".trellis is [" + std::to_string(t->shape[0]) + ", " + std::to_string(t->shape[1]) + ", " +
               std::to_string(m) + "]: tiles of a [" + std::to_string(t->shape[0] * 16) + ", " + std::to_string(t->shape[1] * 16) +
               "] weight; this part is k=" + std::to_string(k) + " in, n=" + std::to_string(n) + " out";
        return RAD_E_SHAPE;
    }
    exl3::Tensor mt;
    uint32_t v = 0;
    const int mf = s->find(base + ".mul1", &mt, why);
    if (mf < 0) return RAD_E_IO;
    if (mf == 0 || mt.dtype != "I32" || mt.bytes() != 4 || !s->read(mt, &v, why) || v != EXL3_MUL1_MARKER) {
        *why = base + " has no mul1 marker (exl3i reads the mul1 trellis and its int8 / int4 rounded forms only)";
        return RAD_E_DTYPE;
    }
    return (int)m;
}

int resolve_i(const RadQuantWeight* w, const Name& nm, const OptsI& op, exl3::Source* s, const char* prefix, int* m,
              std::string* why) {
    const int n_part = nm.part[1] ? 2 : 1;
    *m = -1;
    for (int i = 0; i < n_part; ++i) {
        const std::string base = prefix[0] ? std::string(prefix) + "." + nm.part[i] : nm.part[i];
        exl3::Tensor t;
        const int mm = trellis_m(s, base, w->cols, n_part == 2 ? w->rows / 2 : w->rows, &t, why);
        if (mm < 0) return mm;
        if (*m >= 0 && *m != mm) {
            char a[16], b[16];
            *why = "a stacked weight's parts are K=" + std::string(exl3i_rate_str(*m, a)) + " and K=" + exl3i_rate_str(mm, b);
            return RAD_E_DTYPE;
        }
        *m = mm;
    }
    if (op.m > 0 && op.m != *m) {
        char a[16], b[16];
        *why = std::string("is K=") + exl3i_rate_str(*m, a) + " in the source; the recipe says rate=" + exl3i_rate_str(op.m, b);
        return RAD_E_DTYPE;
    }
    return RAD_OK;
}

/* the shared front of encoding / quantize: name, options, source, stamp, prefix, rate */
int front_i(const RadParam* o, int n_o, const RadQuantWeight* w, Name* nm, OptsI* op, exl3::Source** s, char* prefix,
            size_t np, int* m) {
    std::string why;
    if (!parse_name(w->name, nm) || nm->kind == Name::kMoE) return RAD_E_UNSUPPORTED;
    if (nm->fused) { say(w->name, "ssm_in is served as ssm_qkv beside plain a/b"); return RAD_E_UNSUPPORTED; }
    if (!read_opts_i(o, n_o, op, &why)) { say(w->name, why); return RAD_E_INVAL; }
    if (w->rank != 2 || w->rows <= 0 || w->cols <= 0 || w->rows % EXL3_HAD || w->cols % EXL3_HAD ||
        (nm->stacked && w->rows % (2 * EXL3_HAD))) {
        say(w->name, "a [" + std::to_string(w->rows) + ", " + std::to_string(w->cols) + "] weight: EXL3 needs rows and "
                     "columns in 128s (both rotations), a stacked gate_up's halves too");
        return RAD_E_SHAPE;
    }
    *s = exl3::Source::open(op->src, &why);
    if (!*s) { say(w->name, why); return RAD_E_FORMAT; }
    if (!stamp_agrees(op->src, op->cb, &why)) { say(w->name, why); return RAD_E_DTYPE; }
    if (op->r16 && (nm->stacked || w->rows % 128)) { say(w->name, "rows=r16: rows in 128s, not stacked"); return RAD_E_SHAPE; }
    if (!perm_agrees(op->src, op->r16, w->rows, &why)) { say(w->name, why); return RAD_E_DTYPE; }
    int st = prefix_for(*nm, *s, prefix, np);
    if (st != RAD_OK) return st;
    if ((st = resolve_i(w, *nm, *op, *s, prefix, m, &why)) != RAD_OK) { say(w->name, why); return st; }
    return RAD_OK;
}

int encoding_i(const RadParam* o, int n_o, const RadQuantWeight* w, RadEncoding* out) {
    Name nm;
    OptsI op;
    exl3::Source* s = nullptr;
    char prefix[160];
    int m = -1;
    const int st = front_i(o, n_o, w, &nm, &op, &s, prefix, sizeof prefix, &m);
    if (st != RAD_OK) return st;
    return op.r16 ? exl3i_encoding_make_r16(m, op.cb, nm.stacked, w->rows, w->cols, out)
                  : exl3i_encoding_make(m, op.cb, nm.stacked, w->rows, w->cols, out);
}

int quantize_i(const RadParam* o, int n_o, const RadQuantWeight* w, float*, int64_t row0, int64_t rows,
               void* const* planes) {
    Name nm;
    OptsI op;
    exl3::Source* s = nullptr;
    char prefix[160];
    int m = -1;
    std::string why;
    if (row0 != 0 || rows != w->rows) {
        say(w->name, "this quantiser takes a weight whole (row_block 0)");
        return RAD_E_STATE;
    }
    const int st = front_i(o, n_o, w, &nm, &op, &s, prefix, sizeof prefix, &m);
    if (st != RAD_OK) return st;
    const int n_part = nm.part[1] ? 2 : 1;
    const int64_t k = w->cols, n = w->rows / n_part, rw = exl3i_row_words(k, m), tw = m / 2;
    uint32_t* rec = static_cast<uint32_t*>(planes[EXL3I_PLANE_RECORD]);
    uint16_t* svh = static_cast<uint16_t*>(planes[EXL3I_PLANE_SVH]);
    for (int i = 0; i < n_part; ++i) {
        const std::string base = prefix[0] ? std::string(prefix) + "." + nm.part[i] : nm.part[i];
        exl3::Tensor t;
        if (trellis_m(s, base, k, n, &t, &why) != m) { say(w->name, why); return RAD_E_FORMAT; }
        exl3::Tensor b;
        const int bf = s->find(base + ".bias", &b, &why);
        if (bf != 0) { say(w->name, bf < 0 ? why : base + " has a .bias; the EXL3 linears have none"); return RAD_E_UNSUPPORTED; }
        void* suh = planes[i == 0 ? EXL3I_PLANE_SUH : EXL3I_PLANE_SUH1];
        if (fetch(s, base + ".suh", "F16", {k}, suh, &why) != RAD_OK ||
            fetch(s, base + ".svh", "F16", {n}, svh + i * n, &why) != RAD_OK) { say(w->name, why); return RAD_E_SHAPE; }
        /* exllamav3's [k/16][n/16][m] int16 = tile (tk, tn) at (tk nt + tn) m / 2 words -> table row tn, k order */
        std::vector<uint32_t> tr((size_t)(t.bytes() / 4));
        if (!s->read(t, tr.data(), &why)) { say(w->name, why); return RAD_E_IO; }
        const int64_t kt = k / 16, nt = n / 16;
        for (int64_t tn = 0; tn < nt; ++tn)
            for (int64_t tk = 0; tk < kt; ++tk)
                std::memcpy(rec + (i * nt + tn) * rw + tk * tw, tr.data() + (tk * nt + tn) * tw, (size_t)tw * 4);
    }
    return RAD_OK;   /* codes: one zero bit a row, already zeroed */
}

int decode_i(const RadEncoding* e, const RadQuantWeight* w, const void* const* planes, int64_t row0, int64_t rows,
             float* out) {
    int m = 0, cb = 0, stacked = 0, r16 = 0;
    int64_t r = 0, c = 0;
    const int st = exl3i_encoding_read_r16(e, &m, &cb, &stacked, &r, &c, &r16);
    if (st != RAD_OK) return st;
    if (w && (w->rows != r || w->cols != c)) return RAD_E_SHAPE;
    Exl3iView v;
    std::memset(&v, 0, sizeof v);
    v.rows = r; v.cols = c; v.m = m; v.cb = cb;
    v.record = static_cast<const uint32_t*>(planes[EXL3I_PLANE_RECORD]);
    v.suh = static_cast<const uint16_t*>(planes[EXL3I_PLANE_SUH]);
    v.svh = static_cast<const uint16_t*>(planes[EXL3I_PLANE_SVH]);
    v.suh1 = stacked ? static_cast<const uint16_t*>(planes[EXL3I_PLANE_SUH1]) : nullptr;
    if (r16) {   /* logical (vocabulary) row v is stored row s = (v % (r / 8)) / 16 * 128 + v / (r / 8) * 16 + v % 16: decode
                  * each needed 128-row stored block once (the output rotation spans it) and take its rows */
        if (row0 < 0 || rows < 0 || row0 + rows > r) return RAD_E_SHAPE;
        std::vector<float> blk((size_t)128 * c);
        int64_t have = -1;
        for (int64_t i = 0; i < rows; ++i) {
            const int64_t lv = row0 + i, e8 = r / 8, s = (lv % e8) / 16 * 128 + lv / e8 * 16 + lv % 16, b = s / 128;
            if (b != have) {
                const int rc = exl3i_decode_rows(&v, b * 128, 128, blk.data());
                if (rc) return rc == -2 ? RAD_E_SHAPE : rc == -3 ? RAD_E_NOMEM : RAD_E_INVAL;
                have = b;
            }
            std::memcpy(out + i * c, blk.data() + (s - b * 128) * c, (size_t)c * sizeof(float));
        }
        return RAD_OK;
    }
    switch (exl3i_decode_rows(&v, row0, rows, out)) {
        case 0: return RAD_OK;
        case -2: return RAD_E_SHAPE;
        case -3: return RAD_E_NOMEM;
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
}, {
    kNameI,
    "imports EXL3-V3 trellises (any rate in 1/8 steps, mul1, the int8-rounded mul1i8 or the int4-grid mul1i4) from "
    "src=DIR (our quantizer's level, exllamav3's layout) into the exl3i encoding; decodes for the oracle",
    kOptionsI, (int)(sizeof kOptionsI / sizeof kOptionsI[0]),
    encoding_i, row_block, quantize_i, decode_i,
}};

const RadPluginInfo kInfo = {
    RAD_PLUGIN_QUANT, "exl3_quant", "0.3.0",
    "the exl3 and exl3i quantisers: EXL3 weights imported from an exllamav3-layout checkpoint (exl3: K 1..8; exl3i: "
    "any rate in 1/8 steps, mul1 / mul1i8 / mul1i4)", "host",
};

}  // namespace

extern "C" uint32_t rad_plugin_abi_version(void) { return RAD_ABI_VERSION; }
RAD_PLUGIN_ABI_LAYOUT_EXPORT
extern "C" const RadPluginInfo* rad_plugin_info(void) { return &kInfo; }
extern "C" int rad_quant_count(void) { return 2; }
extern "C" const RadQuantizerInfo* rad_quant_at(int i) { return i >= 0 && i < 2 ? &kQuant[i] : nullptr; }
