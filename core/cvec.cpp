/* cvec.cpp -- loading and validating a GGUF control vector (core/cvec.h). The reader is
 * core/text/gguf.cpp, which maps the file and sizes its tensors. */
#include "cvec.h"
#include "rad_core.h"

#include "text/gguf.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <sys/stat.h>
#include <unistd.h>

#include "util/json.h"

namespace rad {
namespace {

/* FNV-1a, continued from `h`. */
uint64_t fnv(const void* p, size_t n, uint64_t h = 1469598103934665603ull) {
    const uint8_t* b = (const uint8_t*) p;
    for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 1099511628211ull; }
    return h;
}

/* FNV-1a over the table, so two different vectors never share a cache partition. */
uint64_t hash_table(const ControlVector& cv) {
    uint64_t h = fnv(cv.dir.data(), cv.dir.size() * sizeof(float));
    h = fnv(cv.scales.data(), cv.scales.size() * sizeof(float), h);
    if (cv.dir_streams > 1) h = fnv(&cv.dir_streams, sizeof(cv.dir_streams), h);
    if (cv.has_condition()) {
        h = fnv("cond", 4, h);
        h = fnv(&cv.condition_layer, sizeof(cv.condition_layer), h);
        h = fnv(&cv.condition_threshold, sizeof(cv.condition_threshold), h);
        const uint8_t flags = (cv.condition_invert ? 1u : 0u) | (cv.condition_has_mu ? 2u : 0u);
        h = fnv(&flags, sizeof(flags), h);
        h = fnv(cv.condition_w.data(), cv.condition_w.size() * sizeof(float), h);
        if (cv.condition_has_mu && !cv.condition_mu.empty())
            h = fnv(cv.condition_mu.data(), cv.condition_mu.size() * sizeof(float), h);
    }
    return h ? h : 1ull;
}

}  /* namespace */

std::string control_vector_sidecar_path(const std::string& model_path) {
    const size_t slash = model_path.find_last_of("/\\");
    const size_t dot   = model_path.find_last_of('.');
    const bool has_ext = dot != std::string::npos && (slash == std::string::npos || dot > slash);
    return (has_ext ? model_path.substr(0, dot) : model_path) + ".control-vector.gguf";
}

namespace {

bool file_present(const std::string& p) {
    std::ifstream f(p, std::ios::binary);
    if (!f) return false;
    f.seekg(0, std::ios::end);
    return f.tellg() > 0;
}

}  /* namespace */

int control_vector_discover(const std::string& model_path, const std::string& arch,
                            const std::string& radiance_home, std::string* found,
                            std::string* tried) {
    if (!found) return RAD_E_INVAL;
    found->clear();
    if (tried) tried->clear();

    std::vector<std::string> cand;
    const size_t slash = model_path.find_last_of("/\\");
    const std::string dir = slash == std::string::npos ? std::string(".") : model_path.substr(0, slash);
    if (!model_path.empty()) {
        cand.push_back(control_vector_sidecar_path(model_path));
        /* One file for a directory of containers: each quant of the family shares the directions,
         * since the file names the architecture and its width, not the quantisation. */
        cand.push_back(dir + "/control-vector.gguf");
    }
    if (!arch.empty() && !radiance_home.empty()) {
        size_t at = 0;
        while (at <= radiance_home.size()) {
            const size_t colon = radiance_home.find(':', at);
            const std::string home = radiance_home.substr(
                at, colon == std::string::npos ? std::string::npos : colon - at);
            if (!home.empty())
                cand.push_back(home + "/vectors/" + arch + "-control-vector.gguf");
            if (colon == std::string::npos) break;
            at = colon + 1;
        }
    }

    for (const std::string& p : cand) {
        if (tried) {
            if (!tried->empty()) *tried += ", ";
            *tried += p;
        }
        if (file_present(p)) { *found = p; return RAD_OK; }
    }
    return RAD_OK;
}


const char* control_vector_mode_name(CvecMode m) {
    if (m == CvecMode::Cast) return "cast";
    return m == CvecMode::Add ? "add" : "project";
}

bool control_vector_mode_parse(const std::string& s, CvecMode* out) {
    if (s == "project") { if (out) *out = CvecMode::Project; return true; }
    if (s == "add")     { if (out) *out = CvecMode::Add;     return true; }
    if (s == "cast")    { if (out) *out = CvecMode::Cast;    return true; }
    return false;
}

/* The package's own JSON beside the vector (`<stem>.json`), the only place the operation's
 * parameters are stated: `{"mode": "project", "scale": 1.0, "layer_range": [4, 44]}` for the
 * published Flash-Next vector, or `{"mode": "cast", "cast": {...}}` for CAST auto-routing. */
namespace {

struct PackageJson {
    int                      first = 0, last = -1;   /* -1: not stated */
    float                    scale = 1.0f;
    CvecMode                 mode  = CvecMode::Project;
    /* Optional conditional projection fields (mode == Project; condition_layer < 0 => unconditional). */
    int                      condition_layer     = -1;
    float                    condition_threshold = 0.0f;
    bool                     condition_threshold_set = false;
    bool                     condition_invert    = false;
    int                      cast_router_layer = -1;
    int                      cast_n_routes = 0;
    int                      cast_n_experts = 0;
    int64_t                  cast_think_after = 24;
    int64_t                  cast_think_ramp_start = -1;
    int64_t                  cast_think_ramp_end = -1;
    float                    cast_prefill_out_boost = 1.0f;
    int32_t                  cast_prefill_suffix_k = 0;
    bool                     cast_reroute_on_think_close = false;
    bool                     cast_per_token_route = false;
    float                    cast_min_margin = 0.0f;
    float                    cast_soft_margin = 0.0f;
    float                    cast_top2_min_score = 0.0f;
    bool                     cast_top2_compat_set = false;
    struct CompatEnd {
        int         idx = -1;
        std::string name;
    };
    std::vector<std::pair<CompatEnd, CompatEnd>> cast_top2_compat;
    std::vector<std::string> cast_route_names;
    std::vector<std::string> cast_expert_names;
    std::vector<float>       cast_router_bias;
    std::vector<int32_t>     cast_rmap;
    /* CAST v3+ optional metadata */
    int32_t                  cast_default_inject_mode = kCastInjectAdditive;
    std::vector<int32_t>     cast_expert_inject_mode;
    bool                     cast_target_proj_scalar_set = false;
    float                    cast_target_proj_scalar = 0.0f;
    std::vector<float>       cast_target_proj_per_expert;
    std::vector<std::vector<float>> cast_expert_targets;
    std::vector<bool>        cast_expert_has_proj;
    std::vector<bool>        cast_expert_has_cos;
    float                    cast_ood_max_dist = 0.0f;
    bool                     cast_has_ood_whiten_mode = false;
    int                      cast_ood_whiten_mode = 0;
    int32_t                  cast_post_tool_token = -1;
    CastThinkExitConfig      cast_think_exit;
    bool                     cast_think_exit_pid_full_set = false;
    std::map<std::string, CastThinkExitConfig> cast_think_exit_by_effort;
    std::map<std::string, bool>                cast_think_exit_effort_pid_full_set;
    std::vector<int>                           cast_ttc_route_n;
    struct GateSpec {
        CastTokenGateConfig cfg;
        std::string         expert_name;
    };
    std::vector<GateSpec>    cast_token_gates;
    /* Top-level soft-ramp "token_gates" object (Code-000 compatible schema). */
    struct TopGateSpec {
        std::string        name;
        float              tau_lo = 0.0f;
        float              tau_hi = 0.0f;
        float              scale  = 1.0f;
        float              sign   = 1.0f;
        int32_t            phase_mask = 7; /* 0..7: bit0=think_early(2), bit1=think_late(3), bit2=output(4) */
        int32_t            inject_mode = kCastInjectAdditive;
        bool               has_target_proj = false;
        bool               has_target_cos  = false;
        std::vector<float> target_vals;
        bool               has_gate_layer = false;
        int                gate_layer = -1;
        bool               has_layer_range = false;
        int                first = -1;
        int                last  = -1;
        bool               has_pid = false;
        float              kp    = 1.0f;
        float              ki    = 0.0f;
        float              kd    = 0.0f;
        float              gamma = 0.0f;
        float              i_max = 0.0f;
        float              u_max = 1.0f;
    };
    bool                     has_top_token_gates = false;
    bool                     has_tgate_gate_layer = false;
    int                      tgate_gate_layer = -1;
    int                      tgate_first = -1;
    int                      tgate_last  = -1;
    float                    tgate_scale = 1.0f;
    int64_t                  tgate_think_after = -1;
    std::vector<TopGateSpec> top_token_gates;
};

static bool parse_cast_inject_mode(const Json& v, int32_t* out) {
    if (v.is_number_integer()) {
        const int m = v.get<int>();
        if (m < 0 || m > 3) return false;
        *out = (int32_t) m;
        return true;
    }
    if (v.is_string()) {
        const std::string s = v.get<std::string>();
        if (s == "additive")                { *out = kCastInjectAdditive;              return true; }
        if (s == "norm_preserving")         { *out = kCastInjectNormPreserving;        return true; }
        if (s == "clamped_norm_preserving") { *out = kCastInjectClampedNormPreserving; return true; }
        if (s == "clamped_norm_cos")        { *out = kCastInjectClampedNormCos;        return true; }
    }
    return false;
}

static bool parse_target_entry(const Json& v, std::vector<float>* out,
                               const std::string& label, std::string* why) {
    out->clear();
    if (v.is_number()) {
        const double dv = v.get<double>();
        if (!std::isfinite(dv)) {
            if (why) *why = label + " must be finite";
            return false;
        }
        out->push_back((float) dv);
        return true;
    }
    if (v.is_array() && !v.empty()) {
        out->reserve(v.size());
        for (const auto& item : v) {
            if (!item.is_number()) {
                if (why) *why = label + " array entries must be numbers";
                return false;
            }
            const double dv = item.get<double>();
            if (!std::isfinite(dv)) {
                if (why) *why = label + " array entries must be finite";
                return false;
            }
            out->push_back((float) dv);
        }
        return true;
    }
    if (why) *why = label + " must be a number or non-empty array of numbers";
    return false;
}

static float resolve_layer_target(const std::vector<float>& vals, int64_t layer,
                                  int64_t first, int64_t last, int64_t n_model_layers,
                                  const std::string& label, std::string* why, bool* ok) {
    if (vals.size() == 1) return vals[0];
    const int64_t span = last - first + 1;
    if ((int64_t) vals.size() == span && layer >= first && layer <= last)
        return vals[(size_t)(layer - first)];
    if ((int64_t) vals.size() == n_model_layers && layer >= 0 && layer < n_model_layers)
        return vals[(size_t) layer];
    if (ok) *ok = false;
    if (why) {
        *why = label + " has length " + std::to_string(vals.size()) +
               "; expected 1, layer_range span (" + std::to_string(span) +
               "), or n_layers (" + std::to_string(n_model_layers) + ")";
    }
    return 0.0f;
}

static float f16_bits_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t)(h >> 15) << 31;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 127 - 14;
            while ((mant & 0x400u) == 0) { mant <<= 1; --exp; }
            mant &= 0x3FFu;
            bits = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

static int32_t f32_to_i32_bits(float f) {
    int32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    return bits;
}

int read_package_json(const std::string& gguf_path, PackageJson* out, std::string* why) {
    *out = PackageJson{};
    std::string stem = gguf_path;
    const size_t dot = stem.find_last_of('.');
    const size_t slash = stem.find_last_of("/\\");
    if (dot != std::string::npos && (slash == std::string::npos || dot > slash))
        stem = stem.substr(0, dot);
    const std::string path = stem + ".json";
    std::ifstream f(path);
    if (!f) return RAD_OK;
    try {
        const Json j = Json::parse(f);
        if (const auto m = j.find("mode"); m != j.end()) {
            if (!m->is_string() || !control_vector_mode_parse(m->get<std::string>(), &out->mode)) {
                *why = "control vector " + path + ": mode '" +
                       (m->is_string() ? m->get<std::string>() : m->dump()) +
                       "'; only 'project', 'add', and 'cast' are implemented";
                return RAD_E_UNSUPPORTED;
            }
        }
        if (const auto r = j.find("layer_range"); r != j.end() && r->is_array() && r->size() == 2 &&
                                                  (*r)[0].is_number_integer() &&
                                                  (*r)[1].is_number_integer()) {
            out->first = (*r)[0].get<int>();
            out->last  = (*r)[1].get<int>();
        }
        if (const auto s = j.find("scale"); s != j.end() && s->is_number())
            out->scale = (float) s->get<double>();
        if (const auto cl = j.find("condition_layer"); cl != j.end() && !cl->is_null()) {
            if (!cl->is_number_integer()) {
                *why = "control vector " + path + ": condition_layer must be an integer";
                return RAD_E_INVAL;
            }
            out->condition_layer = cl->get<int>();
        }
        if (const auto ct = j.find("condition_threshold"); ct != j.end() && !ct->is_null()) {
            if (!ct->is_number()) {
                *why = "control vector " + path + ": condition_threshold must be a number in [-1, 1]";
                return RAD_E_INVAL;
            }
            const double tv = ct->get<double>();
            if (!std::isfinite(tv) || tv < -1.0 || tv > 1.0) {
                *why = "control vector " + path + ": condition_threshold must be finite and in [-1.0, 1.0]";
                return RAD_E_INVAL;
            }
            out->condition_threshold = (float) tv;
            out->condition_threshold_set = true;
        }
        if (const auto ci = j.find("condition_invert"); ci != j.end() && !ci->is_null()) {
            if (!ci->is_boolean()) {
                *why = "control vector " + path + ": condition_invert must be a boolean";
                return RAD_E_INVAL;
            }
            out->condition_invert = ci->get<bool>();
        }
        if (out->mode == CvecMode::Cast) {
            const auto cj = j.find("cast");
            if (cj == j.end() || !cj->is_object()) {
                *why = "control vector " + path + ": mode 'cast' requires a 'cast' object";
                return RAD_E_INVAL;
            }
            if (const auto v = cj->find("router_layer"); v != cj->end() && v->is_number_integer())
                out->cast_router_layer = v->get<int>();
            if (const auto v = cj->find("n_routes"); v != cj->end() && v->is_number_integer())
                out->cast_n_routes = v->get<int>();
            if (const auto v = cj->find("n_experts"); v != cj->end() && v->is_number_integer())
                out->cast_n_experts = v->get<int>();
            if (const auto v = cj->find("think_after"); v != cj->end() && v->is_number_integer())
                out->cast_think_after = std::max<int64_t>(0, v->get<int64_t>());
            if (const auto v = cj->find("think_ramp_start"); v != cj->end() && v->is_number_integer())
                out->cast_think_ramp_start = std::max<int64_t>(0, v->get<int64_t>());
            if (const auto v = cj->find("think_ramp_end"); v != cj->end() && v->is_number_integer())
                out->cast_think_ramp_end = std::max<int64_t>(0, v->get<int64_t>());
            if (const auto v = cj->find("prefill_out_boost"); v != cj->end() && v->is_number())
                out->cast_prefill_out_boost = (float) v->get<double>();
            if (const auto v = cj->find("prefill_suffix_k"); v != cj->end()) {
                if (!v->is_number_integer()) {
                    *why = "control vector " + path + ": cast.prefill_suffix_k must be an integer";
                    return RAD_E_INVAL;
                }
                const int64_t k = v->get<int64_t>();
                if (k < 0 || k > 4096) {
                    *why = "control vector " + path + ": cast.prefill_suffix_k must be in [0, 4096]";
                    return RAD_E_INVAL;
                }
                out->cast_prefill_suffix_k = (int32_t) k;
            }
            if (const auto v = cj->find("reroute_on_think_close"); v != cj->end() && v->is_boolean())
                out->cast_reroute_on_think_close = v->get<bool>();
            if (const auto v = cj->find("per_token_route"); v != cj->end() && v->is_boolean())
                out->cast_per_token_route = v->get<bool>();
            if (const auto v = cj->find("min_margin"); v != cj->end() && v->is_number())
                out->cast_min_margin = (float) v->get<double>();
            if (const auto v = cj->find("soft_margin"); v != cj->end() && v->is_number())
                out->cast_soft_margin = std::max(0.0f, (float) v->get<double>());
            if (const auto v = cj->find("top2_min_score"); v != cj->end() && v->is_number())
                out->cast_top2_min_score = std::max(0.0f, (float) v->get<double>());
            if (const auto v = cj->find("top2_compat"); v != cj->end() && v->is_array()) {
                out->cast_top2_compat_set = true;
                for (const auto& pair : *v) {
                    if (!pair.is_array() || pair.size() != 2) {
                        *why = "control vector " + path + ": cast.top2_compat entries must be 2-element arrays";
                        return RAD_E_INVAL;
                    }
                    PackageJson::CompatEnd a, b;
                    auto parse_end = [](const Json& x, PackageJson::CompatEnd* e) -> bool {
                        if (x.is_number_integer()) { e->idx = x.get<int>(); return true; }
                        if (x.is_string()) { e->name = x.get<std::string>(); return true; }
                        return false;
                    };
                    if (!parse_end(pair[0], &a) || !parse_end(pair[1], &b)) {
                        *why = "control vector " + path + ": cast.top2_compat elements must be route indices or names";
                        return RAD_E_INVAL;
                    }
                    out->cast_top2_compat.push_back({ std::move(a), std::move(b) });
                }
            }
            if (const auto v = cj->find("route_names"); v != cj->end() && v->is_array())
                for (const auto& x : *v)
                    if (x.is_string()) out->cast_route_names.push_back(x.get<std::string>());
            if (const auto v = cj->find("expert_names"); v != cj->end() && v->is_array())
                for (const auto& x : *v)
                    if (x.is_string()) out->cast_expert_names.push_back(x.get<std::string>());
            if (const auto v = cj->find("router_bias"); v != cj->end() && v->is_array())
                for (const auto& x : *v)
                    if (x.is_number()) out->cast_router_bias.push_back((float) x.get<double>());
            if (const auto v = cj->find("route_map"); v != cj->end() && v->is_array()) {
                for (const auto& row : *v) {
                    if (!row.is_array() || row.size() != 3) {
                        *why = "control vector " + path + ": cast.route_map rows must have 3 ints";
                        return RAD_E_INVAL;
                    }
                    for (int k = 0; k < 3; ++k)
                        out->cast_rmap.push_back(row[(size_t) k].get<int32_t>());
                }
            }
            /* CAST v3+: per-stream steering geometry (inject_mode + target_proj / expert_target_proj / expert_target_cos). */
            if (const auto v = cj->find("inject_mode"); v != cj->end()) {
                if (!parse_cast_inject_mode(*v, &out->cast_default_inject_mode)) {
                    *why = "control vector " + path + ": cast.inject_mode must be 'additive', 'norm_preserving', 'clamped_norm_preserving', 'clamped_norm_cos', or 0..3";
                    return RAD_E_INVAL;
                }
            }
            if (const auto v = cj->find("expert_inject_mode"); v != cj->end()) {
                if (!v->is_array()) {
                    *why = "control vector " + path + ": cast.expert_inject_mode must be an array";
                    return RAD_E_INVAL;
                }
                for (const auto& x : *v) {
                    int32_t m = 0;
                    if (!parse_cast_inject_mode(x, &m)) {
                        *why = "control vector " + path + ": invalid entry in cast.expert_inject_mode";
                        return RAD_E_INVAL;
                    }
                    out->cast_expert_inject_mode.push_back(m);
                }
            }
            if (const auto v = cj->find("target_proj"); v != cj->end()) {
                if (v->is_number()) {
                    out->cast_target_proj_scalar_set = true;
                    out->cast_target_proj_scalar = (float) v->get<double>();
                } else if (v->is_array()) {
                    for (const auto& x : *v) {
                        if (!x.is_number()) {
                            *why = "control vector " + path + ": cast.target_proj array elements must be numbers";
                            return RAD_E_INVAL;
                        }
                        out->cast_target_proj_per_expert.push_back((float) x.get<double>());
                    }
                } else {
                    *why = "control vector " + path + ": cast.target_proj must be a number or array of numbers";
                    return RAD_E_INVAL;
                }
            }
            if (const auto etp = cj->find("expert_target_proj"); etp != cj->end() && !etp->is_null()) {
                if (!etp->is_array()) {
                    *why = "control vector " + path + ": cast.expert_target_proj must be an array";
                    return RAD_E_INVAL;
                }
                out->cast_expert_has_proj.assign(etp->size(), false);
                out->cast_expert_targets.resize(etp->size());
                for (size_t ei = 0; ei < etp->size(); ++ei) {
                    if ((*etp)[ei].is_null()) continue;
                    std::string twhy;
                    if (!parse_target_entry((*etp)[ei], &out->cast_expert_targets[ei],
                                            "control vector " + path + ": cast.expert_target_proj[" +
                                                std::to_string(ei) + "]",
                                            &twhy)) {
                        *why = twhy;
                        return RAD_E_INVAL;
                    }
                    out->cast_expert_has_proj[ei] = true;
                }
            }
            if (const auto etc = cj->find("expert_target_cos"); etc != cj->end() && !etc->is_null()) {
                if (!etc->is_array()) {
                    *why = "control vector " + path + ": cast.expert_target_cos must be an array";
                    return RAD_E_INVAL;
                }
                if (out->cast_expert_has_proj.size() < etc->size())
                    out->cast_expert_has_proj.resize(etc->size(), false);
                out->cast_expert_has_cos.assign(etc->size(), false);
                if (out->cast_expert_targets.size() < etc->size())
                    out->cast_expert_targets.resize(etc->size());
                for (size_t ei = 0; ei < etc->size(); ++ei) {
                    if ((*etc)[ei].is_null()) continue;
                    if (out->cast_expert_has_proj[ei]) {
                        *why = "control vector " + path + ": expert " + std::to_string(ei) +
                               " cannot set both expert_target_proj and expert_target_cos";
                        return RAD_E_INVAL;
                    }
                    std::string twhy;
                    if (!parse_target_entry((*etc)[ei], &out->cast_expert_targets[ei],
                                            "control vector " + path + ": cast.expert_target_cos[" +
                                                std::to_string(ei) + "]",
                                            &twhy)) {
                        *why = twhy;
                        return RAD_E_INVAL;
                    }
                    out->cast_expert_has_cos[ei] = true;
                }
            }
            /* CAST v3+: OOD subspace abstention threshold & whitening mode. */
            if (const auto v = cj->find("ood_max_dist"); v != cj->end() && v->is_number())
                out->cast_ood_max_dist = (float) v->get<double>();
            else if (const auto v2 = cj->find("ood_tau"); v2 != cj->end() && v2->is_number())
                out->cast_ood_max_dist = (float) v2->get<double>();
            if (const auto owm = cj->find("ood_whiten_mode"); owm != cj->end() && !owm->is_null()) {
                if (!owm->is_string()) {
                    *why = "control vector " + path + ": cast.ood_whiten_mode must be a string";
                    return RAD_E_INVAL;
                }
                const std::string ws = owm->get<std::string>();
                out->cast_has_ood_whiten_mode = true;
                if (ws == "none") out->cast_ood_whiten_mode = 0;
                else if (ws == "diag_inv_std") out->cast_ood_whiten_mode = 1;
                else if (ws == "diag_mahalanobis") out->cast_ood_whiten_mode = 2;
                else {
                    *why = "control vector " + path + ": cast.ood_whiten_mode '" + ws +
                           "' must be 'none', 'diag_inv_std', or 'diag_mahalanobis'";
                    return RAD_E_INVAL;
                }
            }
            if (const auto v = cj->find("post_tool_token"); v != cj->end() && v->is_number_integer())
                out->cast_post_tool_token = v->get<int32_t>();
            /* CAST v3+: Commit-only Leaky-PID multi-gate (K <= 4). */
            if (const auto v = cj->find("token_gates"); v != cj->end()) {
                if (!v->is_array() || (int) v->size() > kCastMaxTokenGates) {
                    *why = "control vector " + path + ": cast.token_gates must be an array of at most " +
                           std::to_string(kCastMaxTokenGates) + " gate objects";
                    return RAD_E_INVAL;
                }
                for (const auto& gj : *v) {
                    if (!gj.is_object()) {
                        *why = "control vector " + path + ": cast.token_gates entries must be objects";
                        return RAD_E_INVAL;
                    }
                    PackageJson::GateSpec gs{};
                    if (const auto f = gj.find("kp"); f != gj.end() && f->is_number())
                        gs.cfg.kp = (float) f->get<double>();
                    if (const auto f = gj.find("ki"); f != gj.end() && f->is_number())
                        gs.cfg.ki = (float) f->get<double>();
                    if (const auto f = gj.find("kd"); f != gj.end() && f->is_number())
                        gs.cfg.kd = (float) f->get<double>();
                    if (const auto f = gj.find("gamma"); f != gj.end() && f->is_number())
                        gs.cfg.gamma = (float) f->get<double>();
                    else if (const auto f2 = gj.find("decay"); f2 != gj.end() && f2->is_number())
                        gs.cfg.gamma = (float) f2->get<double>();
                    if (const auto f = gj.find("i_max"); f != gj.end() && f->is_number())
                        gs.cfg.i_max = (float) f->get<double>();
                    if (const auto f = gj.find("u_max"); f != gj.end() && f->is_number())
                        gs.cfg.u_max = (float) f->get<double>();
                    if (const auto f = gj.find("threshold"); f != gj.end() && f->is_number())
                        gs.cfg.threshold = (float) f->get<double>();
                    else if (const auto f2 = gj.find("thresh"); f2 != gj.end() && f2->is_number())
                        gs.cfg.threshold = (float) f2->get<double>();
                    if (const auto f = gj.find("bias"); f != gj.end() && f->is_number())
                        gs.cfg.bias = (float) f->get<double>();
                    if (const auto f = gj.find("phase_mask"); f != gj.end() && f->is_number_integer())
                        gs.cfg.phase_mask = (uint32_t) (f->get<int64_t>() & 0xFF);
                    if (const auto f = gj.find("expert_idx"); f != gj.end()) {
                        if (f->is_number_integer()) gs.cfg.expert_idx = f->get<int32_t>();
                        else if (f->is_string())     gs.expert_name    = f->get<std::string>();
                        else {
                            *why = "control vector " + path + ": cast.token_gates[].expert_idx must be int or string";
                            return RAD_E_INVAL;
                        }
                    }
                    if (const auto f = gj.find("inject_mode"); f != gj.end()) {
                        if (!parse_cast_inject_mode(*f, &gs.cfg.inject_mode)) {
                            *why = "control vector " + path + ": invalid cast.token_gates[].inject_mode";
                            return RAD_E_INVAL;
                        }
                    }
                    if (const auto f = gj.find("target_proj"); f != gj.end() && f->is_number())
                        gs.cfg.target_proj = (float) f->get<double>();
                    if (const auto f = gj.find("target_cos"); f != gj.end() && !f->is_null()) {
                        if (gj.find("target_proj") != gj.end() && !(*gj.find("target_proj")).is_null()) {
                            *why = "control vector " + path + ": cast.token_gates[] cannot set both target_proj and target_cos";
                            return RAD_E_INVAL;
                        }
                        if (!f->is_number()) {
                            *why = "control vector " + path + ": cast.token_gates[].target_cos must be a number";
                            return RAD_E_INVAL;
                        }
                        gs.cfg.target_proj = (float) f->get<double>();
                        if (gs.cfg.inject_mode == kCastInjectClampedNormPreserving)
                            gs.cfg.inject_mode = kCastInjectClampedNormCos;
                    }
                    out->cast_token_gates.push_back(std::move(gs));
                }
            }
            auto parse_think_exit_obj = [&](const Json& te, const std::string& pfx,
                                            CastThinkExitConfig* cfg, bool* pid_full_set) -> int {
                if (!te.is_object()) {
                    *why = "control vector " + path + ": " + pfx + " must be a JSON object";
                    return RAD_E_INVAL;
                }
                if (const auto f = te.find("enabled"); f != te.end()) {
                    if (!f->is_boolean()) {
                        *why = "control vector " + path + ": " + pfx + ".enabled must be boolean";
                        return RAD_E_INVAL;
                    }
                    cfg->enabled = f->get<bool>();
                }
                auto read_int = [&](const char* k1, const char* k2, int32_t* dst,
                                    int64_t lo, int64_t hi) -> int {
                    auto f = te.find(k1);
                    if (f == te.end() && k2) f = te.find(k2);
                    if (f == te.end() || f->is_null()) return RAD_OK;
                    if (!f->is_number_integer()) {
                        *why = "control vector " + path + ": " + pfx + "." + std::string(k1) +
                               " must be an integer";
                        return RAD_E_INVAL;
                    }
                    const int64_t val = f->get<int64_t>();
                    if (val < lo || val > hi) {
                        *why = "control vector " + path + ": " + pfx + "." + std::string(k1) +
                               " out of range";
                        return RAD_E_INVAL;
                    }
                    *dst = (int32_t) val;
                    return RAD_OK;
                };
                auto read_flt = [&](const char* k1, const char* k2, float* dst,
                                    float lo, float hi, bool* was_set = nullptr) -> int {
                    auto f = te.find(k1);
                    if (f == te.end() && k2) f = te.find(k2);
                    if (f == te.end() || f->is_null()) return RAD_OK;
                    if (!f->is_number()) {
                        *why = "control vector " + path + ": " + pfx + "." + std::string(k1) +
                               " must be a number";
                        return RAD_E_INVAL;
                    }
                    const float val = (float) f->get<double>();
                    if (!std::isfinite(val) || val < lo || val > hi) {
                        *why = "control vector " + path + ": " + pfx + "." + std::string(k1) +
                               " out of range";
                        return RAD_E_INVAL;
                    }
                    *dst = val;
                    if (was_set) *was_set = true;
                    return RAD_OK;
                };
                RAD_TRY(read_int("think_close_token", "think_close_token_id",
                                 &cfg->think_close_token, -1, 10000000));
                RAD_TRY(read_int("min_think_tokens", nullptr, &cfg->min_think_tokens, 0, 1048576));
                RAD_TRY(read_int("pid_gate_index", nullptr, &cfg->pid_gate_index, -1,
                                 kCastMaxTokenGates - 1));
                RAD_TRY(read_flt("pid_threshold", "pid_u_threshold", &cfg->pid_threshold, 0.0f, 100.0f));
                RAD_TRY(read_flt("pid_full", nullptr, &cfg->pid_full, 0.0f, 100.0f, pid_full_set));
                RAD_TRY(read_int("max_think_tokens", "soft_think_budget", &cfg->max_think_tokens, 0,
                                 1048576));
                RAD_TRY(read_int("reserve_output_tokens", nullptr, &cfg->reserve_output_tokens, 0,
                                 1048576));
                RAD_TRY(read_int("ramp_tokens", nullptr, &cfg->ramp_tokens, 1, 1048576));
                RAD_TRY(read_flt("bias_start", "base_boost", &cfg->bias_start, 0.0f, 100.0f));
                RAD_TRY(read_flt("bias_max", "max_boost", &cfg->bias_max, 0.0f, 100.0f));
                if (cfg->bias_max < cfg->bias_start) {
                    *why = "control vector " + path + ": " + pfx + ".bias_max must be >= bias_start";
                    return RAD_E_INVAL;
                }
                return RAD_OK;
            };
            if (const auto te = cj->find("think_exit"); te != cj->end()) {
                RAD_TRY(parse_think_exit_obj(*te, "cast.think_exit", &out->cast_think_exit,
                                             &out->cast_think_exit_pid_full_set));
            }
            if (const auto tebe = cj->find("think_exit_by_effort"); tebe != cj->end()) {
                if (!tebe->is_object()) {
                    *why = "control vector " + path + ": cast.think_exit_by_effort must be a JSON object";
                    return RAD_E_INVAL;
                }
                for (auto it = tebe->begin(); it != tebe->end(); ++it) {
                    std::string ek = it.key();
                    for (char& c : ek) c = (char) std::tolower((unsigned char) c);
                    if (ek != "low" && ek != "medium" && ek != "high" && ek != "xhigh") {
                        *why = "control vector " + path + ": cast.think_exit_by_effort key '" +
                               it.key() + "' must be one of low, medium, high, xhigh";
                        return RAD_E_INVAL;
                    }
                    CastThinkExitConfig eff_cfg = out->cast_think_exit;
                    bool eff_pid_full_set = out->cast_think_exit_pid_full_set;
                    RAD_TRY(parse_think_exit_obj(it.value(),
                                                 "cast.think_exit_by_effort." + ek,
                                                 &eff_cfg, &eff_pid_full_set));
                    out->cast_think_exit_by_effort[ek] = eff_cfg;
                    out->cast_think_exit_effort_pid_full_set[ek] = eff_pid_full_set;
                }
            }
            /* Optional router-coupled TTC branch counts per route (`cast.ttc_route_n`: [n_routes] ints in 1..16). */
            if (const auto trn = cj->find("ttc_route_n"); trn != cj->end() && !trn->is_null()) {
                if (!trn->is_array() || trn->empty()) {
                    *why = "control vector " + path + ": cast.ttc_route_n must be a non-empty array of integers in [1, 16]";
                    return RAD_E_INVAL;
                }
                for (const auto& item : *trn) {
                    if (!item.is_number_integer()) {
                        *why = "control vector " + path + ": cast.ttc_route_n entries must be integers in [1, 16]";
                        return RAD_E_INVAL;
                    }
                    const int64_t nv = item.get<int64_t>();
                    if (nv < 1 || nv > 16) {
                        *why = "control vector " + path + ": cast.ttc_route_n entries must be in [1, 16]";
                        return RAD_E_INVAL;
                    }
                    out->cast_ttc_route_n.push_back((int) nv);
                }
            }
            /* Top-level soft-ramp "token_gates" object (Code-000 compatible schema). */
            if (const auto tgj = j.find("token_gates"); tgj != j.end() && !tgj->is_null()) {
                if (!tgj->is_object()) {
                    *why = "control vector " + path + ": top-level 'token_gates' must be a JSON object";
                    return RAD_E_INVAL;
                }
                if (!out->cast_token_gates.empty()) {
                    *why = "control vector " + path + ": specify either cast.token_gates or top-level token_gates, not both";
                    return RAD_E_INVAL;
                }
                out->has_top_token_gates = true;
                if (const auto glj = tgj->find("gate_layer"); glj != tgj->end() && !glj->is_null()) {
                    if (!glj->is_number_integer()) {
                        *why = "control vector " + path + ": token_gates.gate_layer must be an integer";
                        return RAD_E_INVAL;
                    }
                    const int64_t gl = glj->get<int64_t>();
                    if (gl < 1) {
                        *why = "control vector " + path + ": token_gates.gate_layer must be >= 1";
                        return RAD_E_INVAL;
                    }
                    out->has_tgate_gate_layer = true;
                    out->tgate_gate_layer = (int) gl;
                }
                if (const auto lr = tgj->find("layer_range"); lr != tgj->end() && !lr->is_null()) {
                    if (!lr->is_array() || lr->size() != 2 || !(*lr)[0].is_number_integer() ||
                        !(*lr)[1].is_number_integer()) {
                        *why = "control vector " + path + ": token_gates.layer_range must be [first, last]";
                        return RAD_E_INVAL;
                    }
                    out->tgate_first = (*lr)[0].get<int>();
                    out->tgate_last  = (*lr)[1].get<int>();
                }
                if (const auto sc = tgj->find("scale"); sc != tgj->end() && !sc->is_null()) {
                    if (!sc->is_number()) {
                        *why = "control vector " + path + ": token_gates.scale must be a number";
                        return RAD_E_INVAL;
                    }
                    out->tgate_scale = (float) sc->get<double>();
                }
                if (const auto ta = tgj->find("think_after"); ta != tgj->end() && !ta->is_null()) {
                    if (!ta->is_number_integer()) {
                        *why = "control vector " + path + ": token_gates.think_after must be an integer";
                        return RAD_E_INVAL;
                    }
                    out->tgate_think_after = std::max<int64_t>(0, ta->get<int64_t>());
                }
                const auto gs = tgj->find("gates");
                if (gs == tgj->end() || !gs->is_array() || gs->empty()) {
                    *why = "control vector " + path + ": token_gates.gates must be a non-empty array";
                    return RAD_E_INVAL;
                }
                if ((int) gs->size() > kCastMaxTokenGates) {
                    *why = "control vector " + path + ": token_gates carries " +
                           std::to_string(gs->size()) + " gates; at most " +
                           std::to_string(kCastMaxTokenGates) + " are supported";
                    return RAD_E_INVAL;
                }
                for (size_t gi = 0; gi < gs->size(); ++gi) {
                    const auto& g = (*gs)[gi];
                    if (!g.is_object()) {
                        *why = "control vector " + path + ": each token_gates.gates entry must be an object";
                        return RAD_E_INVAL;
                    }
                    PackageJson::TopGateSpec spec{};
                    spec.name = g.value("name", "gate_" + std::to_string(gi));
                    if (const auto v = g.find("tau_lo"); v != g.end()) {
                        if (!v->is_number()) {
                            *why = "control vector " + path + ": gate '" + spec.name + "' tau_lo must be a number";
                            return RAD_E_INVAL;
                        }
                        spec.tau_lo = (float) v->get<double>();
                    }
                    if (const auto v = g.find("tau_hi"); v != g.end()) {
                        if (!v->is_number()) {
                            *why = "control vector " + path + ": gate '" + spec.name + "' tau_hi must be a number";
                            return RAD_E_INVAL;
                        }
                        spec.tau_hi = (float) v->get<double>();
                    } else {
                        spec.tau_hi = spec.tau_lo;
                    }
                    if (const auto v = g.find("scale"); v != g.end()) {
                        if (!v->is_number()) {
                            *why = "control vector " + path + ": gate '" + spec.name + "' scale must be a number";
                            return RAD_E_INVAL;
                        }
                        spec.scale = (float) v->get<double>();
                    }
                    if (const auto v = g.find("sign"); v != g.end()) {
                        if (!v->is_number()) {
                            *why = "control vector " + path + ": gate '" + spec.name + "' sign must be a number";
                            return RAD_E_INVAL;
                        }
                        spec.sign = (float) v->get<double>();
                    }
                    if (const auto v = g.find("phase_mask"); v != g.end()) {
                        if (!v->is_number_integer()) {
                            *why = "control vector " + path + ": gate '" + spec.name + "' phase_mask must be an integer";
                            return RAD_E_INVAL;
                        }
                        spec.phase_mask = v->get<int32_t>();
                    }
                    if (const auto v = g.find("inject_mode"); v != g.end() && !v->is_null()) {
                        if (!parse_cast_inject_mode(*v, &spec.inject_mode)) {
                            *why = "control vector " + path + ": gate '" + spec.name +
                                   "' inject_mode must be 'additive', 'norm_preserving', 'clamped_norm_preserving', or 'clamped_norm_cos'";
                            return RAD_E_INVAL;
                        }
                    }
                    if (const auto v = g.find("target_proj"); v != g.end() && !v->is_null()) {
                        std::string twhy;
                        if (!parse_target_entry(*v, &spec.target_vals,
                                                "control vector " + path + ": gate '" + spec.name + "' target_proj",
                                                &twhy)) {
                            *why = twhy;
                            return RAD_E_INVAL;
                        }
                        spec.has_target_proj = true;
                    }
                    if (const auto v = g.find("target_cos"); v != g.end() && !v->is_null()) {
                        if (spec.has_target_proj) {
                            *why = "control vector " + path + ": gate '" + spec.name +
                                   "' cannot set both target_proj and target_cos";
                            return RAD_E_INVAL;
                        }
                        std::string twhy;
                        if (!parse_target_entry(*v, &spec.target_vals,
                                                "control vector " + path + ": gate '" + spec.name + "' target_cos",
                                                &twhy)) {
                            *why = twhy;
                            return RAD_E_INVAL;
                        }
                        spec.has_target_cos = true;
                    }
                    if (spec.inject_mode == kCastInjectClampedNormPreserving) {
                        if (spec.has_target_cos) spec.inject_mode = kCastInjectClampedNormCos;
                        else if (!spec.has_target_proj) {
                            *why = "control vector " + path + ": gate '" + spec.name +
                                   "' inject_mode 'clamped_norm_preserving' requires target_proj or target_cos";
                            return RAD_E_INVAL;
                        }
                    } else if (spec.inject_mode == kCastInjectClampedNormCos && !spec.has_target_cos) {
                        *why = "control vector " + path + ": gate '" + spec.name +
                               "' inject_mode 'clamped_norm_cos' requires target_cos";
                        return RAD_E_INVAL;
                    }
                    if (const auto v = g.find("gate_layer"); v != g.end() && !v->is_null()) {
                        if (!v->is_number_integer()) {
                            *why = "control vector " + path + ": gate '" + spec.name + "' gate_layer must be an integer";
                            return RAD_E_INVAL;
                        }
                        const int64_t gl = v->get<int64_t>();
                        if (gl < 1) {
                            *why = "control vector " + path + ": gate '" + spec.name + "' gate_layer must be >= 1";
                            return RAD_E_INVAL;
                        }
                        spec.has_gate_layer = true;
                        spec.gate_layer = (int) gl;
                    }
                    if (const auto lr = g.find("layer_range"); lr != g.end() && !lr->is_null()) {
                        if (!lr->is_array() || lr->size() != 2 || !(*lr)[0].is_number_integer() ||
                            !(*lr)[1].is_number_integer()) {
                            *why = "control vector " + path + ": gate '" + spec.name + "' layer_range must be [first, last]";
                            return RAD_E_INVAL;
                        }
                        spec.has_layer_range = true;
                        spec.first = (*lr)[0].get<int>();
                        spec.last  = (*lr)[1].get<int>();
                    }
                    if (const auto pj = g.find("pid"); pj != g.end() && !pj->is_null()) {
                        if (!pj->is_object()) {
                            *why = "control vector " + path + ": gate '" + spec.name + "' pid must be an object";
                            return RAD_E_INVAL;
                        }
                        auto read_pidf = [&](const char* k, float dflt, float* dst) -> bool {
                            const auto it = pj->find(k);
                            if (it == pj->end() || it->is_null()) { *dst = dflt; return true; }
                            if (!it->is_number()) {
                                *why = "control vector " + path + ": gate '" + spec.name + "' pid." + k + " must be a number";
                                return false;
                            }
                            const float fv = (float) it->get<double>();
                            if (!std::isfinite(fv)) {
                                *why = "control vector " + path + ": gate '" + spec.name + "' pid." + k + " must be finite";
                                return false;
                            }
                            *dst = fv;
                            return true;
                        };
                        spec.has_pid = true;
                        if (!read_pidf("kp", 1.0f, &spec.kp) ||
                            !read_pidf("ki", 0.0f, &spec.ki) ||
                            !read_pidf("kd", 0.0f, &spec.kd) ||
                            !read_pidf("gamma", 0.0f, &spec.gamma) ||
                            !read_pidf("i_max", 0.0f, &spec.i_max) ||
                            !read_pidf("u_max", 1.0f, &spec.u_max))
                            return RAD_E_INVAL;
                    }
                    out->top_token_gates.push_back(std::move(spec));
                }
            }
        }
    } catch (const std::exception& e) {
        *why = "control vector " + path + ": not readable JSON (" + e.what() + ")";
        return RAD_E_INVAL;
    }
    return RAD_OK;
}

}  /* namespace */

namespace {

/* Validate an open container and keep its directions. `path` names it in messages; `pj` is the
 * package's JSON, or its defaults, and `pj_why` why it was refused ("" when it was not). `upload`
 * adds the checks for bytes an admin request brought: plain-decimal tensor names, and lengths
 * that stay finite in f32. A file the deployment found for itself is read as it always was. */
int read_vector(const GgufFile& f, const std::string& path, const PackageJson& pj,
                const std::string& pj_why, bool upload, const std::string& arch, int64_t n_embd,
                int64_t n_model_layers, const CvecTune& tune, ControlVector* out,
                std::string* err, int64_t n_hc = 1) {
    const auto fail = [err](const std::string& why) {
        if (err) *err = why;
        return RAD_E_INVAL;
    };
    const int64_t hc_max = n_hc > 1 ? n_hc : 1;
    std::string a;
    if (!f.get_str("general.architecture", &a) || a != "controlvector")
        return fail("control vector " + path + ": general.architecture is '" + a +
                    "', not 'controlvector' -- this is not a control vector");

    /* The hint is optional in llama.cpp's generator, but when a file states one it must be this
     * model's architecture: a direction is a basis vector inferred from that architecture's
     * residual stream, and nothing else. */
    std::string hint;
    if (f.get_str("controlvector.model_hint", &hint) && !hint.empty() && !arch.empty() &&
        hint != arch)
        return fail("control vector " + path + ": the vector is for architecture '" + hint +
                    "', this container is '" + arch + "' -- a direction from another model's "
                    "residual basis would move hidden states along a meaningless axis");

    if (!pj_why.empty()) return fail(pj_why);

    /* ---- CAST auto-routing package (mode == "cast") ---- */
    if (pj.mode == CvecMode::Cast) {
        const int R = pj.cast_n_routes;
        const int E = pj.cast_n_experts;
        const int rl = pj.cast_router_layer;
        if (R < 1 || R > kCastMaxRoutes)
            return fail("control vector " + path + ": cast.n_routes must be 1.." +
                        std::to_string(kCastMaxRoutes));
        if (E < 1 || E > kCastMaxExperts)
            return fail("control vector " + path + ": cast.n_experts must be 1.." +
                        std::to_string(kCastMaxExperts));
        if (rl < 1 || rl >= n_model_layers)
            return fail("control vector " + path + ": cast.router_layer outside model layers");
        if ((int) pj.cast_router_bias.size() != R)
            return fail("control vector " + path + ": cast.router_bias length != n_routes");
        if ((int) pj.cast_rmap.size() != R * 3)
            return fail("control vector " + path + ": cast.route_map length != n_routes * 3");
        if (!pj.cast_ttc_route_n.empty() && (int) pj.cast_ttc_route_n.size() != R)
            return fail("control vector " + path + ": cast.ttc_route_n length != n_routes");
        for (int32_t e : pj.cast_rmap)
            if (e < -1 || e >= E)
                return fail("control vector " + path + ": cast.route_map expert index out of range");

        int64_t per_stream_kv = 0;
        const bool kv_per_stream =
            f.get_i64("controlvector.per_stream", &per_stream_kv) && per_stream_kv != 0;

        const GgufTensor* t_mu = f.tensor("router.mu");
        const GgufTensor* t_w  = f.tensor("router.w");
        if (!t_mu || !t_w)
            return fail("control vector " + path + ": CAST package missing router.mu or router.w");
        const bool mu_avg = (t_mu->n_dims == 1 && t_mu->ne[0] == n_embd);
        const bool mu_full = hc_max > 1 && (
            (t_mu->n_dims == 2 && t_mu->ne[0] == n_embd && t_mu->ne[1] == hc_max) ||
            (t_mu->n_dims == 1 && t_mu->ne[0] == hc_max * n_embd));
        if (gguf_to_rad_dtype(t_mu->ggml_type) != RAD_F32 || (!mu_avg && !mu_full))
            return fail("control vector " + path + ": router.mu must be F32 [n_embd]" +
                        (hc_max > 1 ? " or F32 [n_embd, hc] / [hc * n_embd]" : ""));
        const bool w_avg = (t_w->n_dims == 2 && t_w->ne[0] == n_embd && t_w->ne[1] == R);
        const bool w_full = hc_max > 1 && (
            (t_w->n_dims == 2 && t_w->ne[0] == n_embd && t_w->ne[1] == hc_max * R) ||
            (t_w->n_dims == 2 && t_w->ne[0] == hc_max * n_embd && t_w->ne[1] == R));
        if (gguf_to_rad_dtype(t_w->ggml_type) != RAD_F32 || (!w_avg && !w_full))
            return fail("control vector " + path + ": router.w must be F32 [n_embd, n_routes]" +
                        (hc_max > 1 ? " or F32 [n_embd, hc * n_routes] / [hc * n_embd, n_routes]" : ""));
        if (mu_full != w_full)
            return fail("control vector " + path +
                        ": router.mu and router.w must both be stream-averaged or both full-stream");
        const bool router_full_stream = mu_full;
        const int64_t router_streams  = router_full_stream ? hc_max : 1;
        const int64_t router_w        = router_full_stream ? (hc_max * n_embd) : n_embd;
        const float* d_mu = (const float*) f.tensor_data(*t_mu);
        const float* d_w  = (const float*) f.tensor_data(*t_w);
        if (!d_mu || !d_w)
            return fail("control vector " + path + ": router.mu/router.w outside file");
        for (int64_t i = 0; i < router_w; ++i)
            if (!std::isfinite(d_mu[i]))
                return fail("control vector " + path + ": non-finite value in router.mu");
        for (int64_t i = 0; i < (int64_t) R * router_w; ++i)
            if (!std::isfinite(d_w[i]))
                return fail("control vector " + path + ": non-finite value in router.w");

        const GgufTensor* t_ood        = f.tensor("router.ood_basis");
        const GgufTensor* t_ood_wh     = f.tensor("router.ood_whiten");
        const GgufTensor* t_ood_is     = f.tensor("router.ood_inv_std");
        if (t_ood_wh && t_ood_is)
            return fail("control vector " + path + ": specify only one of router.ood_whiten or router.ood_inv_std");
        const GgufTensor* t_ood_whiten = t_ood_wh ? t_ood_wh : t_ood_is;
        const GgufTensor* t_gate_w     = f.tensor("gate.w");
        const GgufTensor* t_gate_b     = f.tensor("gate.b");
        const int K_gates = (int) pj.cast_token_gates.size();
        const int K_top   = pj.has_top_token_gates ? (int) pj.top_token_gates.size() : 0;
        bool has_gate_dirs = false;
        int64_t tgate_dir_first = -1, tgate_dir_last = -1;

        int64_t n_dir = 0, dir_first = -1, dir_last = -1, cast_w = 0;
        for (const GgufTensor& t : f.tensors()) {
            if (t.name == "router.mu" || t.name == "router.w" || t.name == "router.ood_basis" ||
                t.name == "router.ood_whiten" || t.name == "router.ood_inv_std" ||
                t.name == "gate.w" || t.name == "gate.b")
                continue;
            if (t.name == "tgate.mu" || t.name == "tgate.c") {
                if (!pj.has_top_token_gates)
                    return fail("control vector " + path + ": " + t.name + " requires top-level 'token_gates' in JSON");
                continue;
            }
            if (t.name.rfind("tgate.dir.", 0) == 0) {
                if (!pj.has_top_token_gates)
                    return fail("control vector " + path + ": " + t.name + " requires top-level 'token_gates' in JSON");
                const std::string rest = t.name.substr(10);
                int64_t layer = -1;
                if (!rest.empty() && rest[0] == 'g') {
                    const size_t dot = rest.find('.');
                    if (dot != std::string::npos && dot > 1) {
                        int64_t gi = -1;
                        try {
                            gi = std::stoll(rest.substr(1, dot - 1));
                            layer = std::stoll(rest.substr(dot + 1));
                        } catch (...) { gi = -1; layer = -1; }
                        if (gi < 0 || gi >= K_top)
                            return fail("control vector " + path + ": " + t.name + " gate index out of range");
                    }
                } else {
                    try { layer = std::stoll(rest); } catch (...) { layer = -1; }
                }
                if (layer < 1 || layer >= n_model_layers)
                    return fail("control vector " + path + ": " + t.name + " outside model layers");
                if (tgate_dir_first < 0 || layer < tgate_dir_first) tgate_dir_first = layer;
                if (layer > tgate_dir_last) tgate_dir_last = layer;
                continue;
            }
            if (t.name.rfind("target_proj.", 0) == 0) {
                const std::string num = t.name.substr(12);
                int64_t layer = -1;
                try { layer = std::stoll(num); } catch (...) { layer = -1; }
                if (layer < 1 || layer >= n_model_layers)
                    return fail("control vector " + path + ": " + t.name + " outside model layers");
                if (gguf_to_rad_dtype(t.ggml_type) != RAD_F32)
                    return fail("control vector " + path + ": " + t.name + " must be F32");
                const bool ok_1d = (t.n_dims == 1 && t.ne[0] == E);
                const bool ok_2d = (t.n_dims == 2 && (t.ne[0] == 1 || (hc_max > 1 && t.ne[0] == hc_max)) && t.ne[1] == E);
                if (!ok_1d && !ok_2d)
                    return fail("control vector " + path + ": " + t.name + " must be F32 [n_experts] or [1|hc, n_experts]");
                continue;
            }
            if (t.name.rfind("gate.dir.", 0) == 0) {
                if (K_gates <= 0)
                    return fail("control vector " + path + ": " + t.name + " requires cast.token_gates");
                const std::string num = t.name.substr(9);
                int64_t layer = -1;
                try { layer = std::stoll(num); } catch (...) { layer = -1; }
                if (layer < 1 || layer >= n_model_layers)
                    return fail("control vector " + path + ": " + t.name + " outside model layers");
                const bool g_bcast  = (t.ne[0] == n_embd) &&
                                      ((t.n_dims == 2 && t.ne[1] == K_gates) || (t.n_dims == 1 && K_gates == 1));
                const bool g_ps_our = (hc_max > 1 && t.ne[0] == hc_max * n_embd) &&
                                      ((t.n_dims == 2 && t.ne[1] == K_gates) || (t.n_dims == 1 && K_gates == 1));
                const bool g_ps_c0  = (hc_max > 1 && t.n_dims == 2 && t.ne[0] == n_embd &&
                                       t.ne[1] == hc_max * K_gates);
                if (gguf_to_rad_dtype(t.ggml_type) != RAD_F32 || (!g_bcast && !g_ps_our && !g_ps_c0))
                    return fail("control vector " + path + ": " + t.name + " must be F32 [width, K]");
                has_gate_dirs = true;
                continue;
            }
            if (t.name.rfind("direction.", 0) != 0)
                return fail("control vector " + path + ": unexpected tensor '" + t.name + "'");
            const std::string num = t.name.substr(10);
            int64_t layer = -1;
            try { layer = std::stoll(num); } catch (...) { layer = -1; }
            if (layer < 1 || layer >= n_model_layers)
                return fail("control vector " + path + ": " + t.name + " outside model layers");
            const bool is_bcast  = (t.n_dims == 2 && t.ne[0] == n_embd && t.ne[1] == E);
            const bool is_ps_our = (hc_max > 1 && t.n_dims == 2 && t.ne[0] == hc_max * n_embd && t.ne[1] == E);
            const bool is_ps_c0  = (hc_max > 1 && t.n_dims == 2 && t.ne[0] == n_embd && t.ne[1] == hc_max * E);
            if (gguf_to_rad_dtype(t.ggml_type) != RAD_F32 || (!is_bcast && !is_ps_our && !is_ps_c0))
                return fail("control vector " + path + ": " + t.name +
                            " must be F32 [n_embd, n_experts]" +
                            (hc_max > 1 ? ", F32 [hc * n_embd, n_experts], or F32 [n_embd, hc * n_experts]" : ""));
            const int64_t eff_w = is_bcast ? n_embd : (hc_max * n_embd);
            if (cast_w == 0) cast_w = eff_w;
            else if (eff_w != cast_w)
                return fail("control vector " + path + ": " + t.name +
                            " width mixes broadcast [n_embd] and per-stream [hc * n_embd]");
            if (dir_first < 0 || layer < dir_first) dir_first = layer;
            if (layer > dir_last) dir_last = layer;
            ++n_dir;
        }
        if (n_dir == 0) return fail("control vector " + path + ": no direction.<l> tensors");
        if (kv_per_stream && hc_max > 1 && cast_w == n_embd)
            return fail("control vector " + path +
                        ": controlvector.per_stream=1 requires per-stream direction.<l> tensors");
        const int64_t cast_streams = (cast_w == n_embd) ? 1 : hc_max;
        int first = pj.last < 0 ? (int) dir_first : pj.first;
        int last  = pj.last < 0 ? (int) dir_last  : pj.last;
        if (tune.first) first = *tune.first;
        if (tune.last)  last  = *tune.last;
        const float scale = tune.strength ? *tune.strength : pj.scale;
        if (first < 1 || last < first || last >= n_model_layers)
            return fail("control vector " + path + ": invalid CAST layer_range");
        if (scale == 0.0f || !std::isfinite(scale))
            return fail("control vector " + path + ": invalid CAST scale");

        /* Optional OOD basis and whitening validation. */
        int ood_raw_rank = 0;
        int ood_pad_rank = 0;
        float ood_tau = std::isfinite(pj.cast_ood_max_dist) ? std::max(0.0f, pj.cast_ood_max_dist) : 0.0f;
        std::vector<float> ood_whiten_vec;
        if (t_ood_whiten) {
            const bool wh_1d = (t_ood_whiten->n_dims == 1 && t_ood_whiten->ne[0] == router_w);
            const bool wh_2d = router_full_stream &&
                               (t_ood_whiten->n_dims == 2 && t_ood_whiten->ne[0] == n_embd &&
                                t_ood_whiten->ne[1] == hc_max);
            if (gguf_to_rad_dtype(t_ood_whiten->ggml_type) != RAD_F32 || (!wh_1d && !wh_2d))
                return fail("control vector " + path + ": " + t_ood_whiten->name +
                            " must be F32 [" + std::to_string(router_w) + "]" +
                            (router_full_stream ? " or F32 [n_embd, hc]" : ""));
            const float* wp = (const float*) f.tensor_data(*t_ood_whiten);
            if (!wp)
                return fail("control vector " + path + ": " + t_ood_whiten->name + " outside file");
            ood_whiten_vec.resize((size_t) router_w);
            for (int64_t i = 0; i < router_w; ++i) {
                if (!std::isfinite(wp[i]) || wp[i] <= 0.0f)
                    return fail("control vector " + path + ": " + t_ood_whiten->name +
                                " entries must be finite and > 0");
                ood_whiten_vec[(size_t) i] = wp[i];
            }
        }
        const int ood_whiten_mode = pj.cast_has_ood_whiten_mode
                                        ? pj.cast_ood_whiten_mode
                                        : (!ood_whiten_vec.empty() ? 1 : 0);
        if (ood_whiten_mode > 0 && ood_whiten_vec.empty())
            return fail("control vector " + path +
                        ": cast.ood_whiten_mode requires router.ood_whiten / router.ood_inv_std");
        if (t_ood) {
            const auto ood_dt = gguf_to_rad_dtype(t_ood->ggml_type);
            int64_t parsed_ood_rank = 0;
            if (t_ood->n_dims == 2 && t_ood->ne[0] == router_w &&
                t_ood->ne[1] >= 1 && t_ood->ne[1] <= kCastMaxOodRank) {
                parsed_ood_rank = t_ood->ne[1];
            } else if (router_full_stream && t_ood->n_dims == 2 && t_ood->ne[0] == n_embd &&
                       t_ood->ne[1] >= hc_max && (t_ood->ne[1] % hc_max) == 0 &&
                       (t_ood->ne[1] / hc_max) <= kCastMaxOodRank) {
                parsed_ood_rank = t_ood->ne[1] / hc_max;
            }
            if ((ood_dt != RAD_F32 && ood_dt != RAD_F16) || parsed_ood_rank <= 0)
                return fail("control vector " + path + ": router.ood_basis must be F32/F16 [" +
                            std::to_string(router_w) + ", 1.." +
                            std::to_string(kCastMaxOodRank) + "]");
            if (!f.tensor_data(*t_ood))
                return fail("control vector " + path + ": router.ood_basis outside file");
            if (ood_tau > 0.0f || ood_whiten_mode > 0) {
                ood_raw_rank = (int) parsed_ood_rank;
                ood_pad_rank = cast_ood_code_to_rank(cast_ood_rank_to_code(ood_raw_rank));
            }
        }
        const bool ood_active = (ood_pad_rank > 0) || (ood_whiten_mode > 0);

        /* Optional token gates validation (either cast.token_gates or top-level token_gates). */
        int E_total = E;
        if (K_gates > 0) {
            if (!t_gate_w)
                return fail("control vector " + path + ": cast.token_gates requires tensor gate.w");
            const auto gw_dt = gguf_to_rad_dtype(t_gate_w->ggml_type);
            const bool gw_ok = (t_gate_w->n_dims == 2 && t_gate_w->ne[0] == n_embd && t_gate_w->ne[1] == K_gates) ||
                               (t_gate_w->n_dims == 1 && K_gates == 1 && t_gate_w->ne[0] == n_embd);
            if ((gw_dt != RAD_F32 && gw_dt != RAD_F16) || !gw_ok || !f.tensor_data(*t_gate_w))
                return fail("control vector " + path + ": gate.w must be F32/F16 [n_embd, K]");
            if (t_gate_b) {
                if (gguf_to_rad_dtype(t_gate_b->ggml_type) != RAD_F32 || t_gate_b->n_dims != 1 ||
                    t_gate_b->ne[0] != K_gates || !f.tensor_data(*t_gate_b))
                    return fail("control vector " + path + ": gate.b must be F32 [K]");
            }
            if (has_gate_dirs) {
                if (E + K_gates > kCastMaxExperts)
                    return fail("control vector " + path + ": n_experts + n_gates exceeds " +
                                std::to_string(kCastMaxExperts));
                E_total = E + K_gates;
            }
        }

        int tg_gate_layer = rl;
        int tg_first_min = first, tg_last_max = last;
        std::vector<int> tg_g_first, tg_g_last;
        bool tg_full_stream = false;
        int64_t tg_probe_w = n_embd;
        std::vector<float> tg_mu_f32, tg_c_f32;
        if (K_top > 0) {
            if (E + K_top > kCastMaxExperts)
                return fail("control vector " + path + ": n_experts + token_gates exceeds " +
                            std::to_string(kCastMaxExperts));
            if (!std::isfinite(pj.tgate_scale) || pj.tgate_scale == 0.0f)
                return fail("control vector " + path + ": token_gates.scale must be finite and non-zero");
            const int default_gl = pj.has_tgate_gate_layer ? pj.tgate_gate_layer : rl;
            if (default_gl < 1 || default_gl >= n_model_layers)
                return fail("control vector " + path + ": token_gates.gate_layer out of range");
            tg_gate_layer = -1;
            const int def_first = pj.tgate_last >= 0 ? pj.tgate_first : (tgate_dir_first >= 0 ? (int) tgate_dir_first : first);
            const int def_last  = pj.tgate_last >= 0 ? pj.tgate_last  : (tgate_dir_last >= 0  ? (int) tgate_dir_last  : last);
            tg_g_first.resize((size_t) K_top);
            tg_g_last.resize((size_t) K_top);
            for (int g = 0; g < K_top; ++g) {
                const auto& sp = pj.top_token_gates[(size_t) g];
                const int gl = sp.has_gate_layer ? sp.gate_layer : default_gl;
                if (gl < 1 || gl >= n_model_layers)
                    return fail("control vector " + path + ": gate '" + sp.name + "' gate_layer out of range");
                if (tg_gate_layer < 0) tg_gate_layer = gl;
                else if (gl != tg_gate_layer)
                    return fail("control vector " + path + ": all token_gates must share one gate_layer");
                const int gf = sp.has_layer_range ? sp.first : def_first;
                const int glast = sp.has_layer_range ? sp.last : def_last;
                if (gf < 1 || glast < gf || glast >= n_model_layers)
                    return fail("control vector " + path + ": gate '" + sp.name + "' invalid layer_range");
                tg_g_first[(size_t) g] = gf;
                tg_g_last[(size_t) g]  = glast;
                if (gf < tg_first_min) tg_first_min = gf;
                if (glast > tg_last_max) tg_last_max = glast;
                if (!std::isfinite(sp.tau_lo) || !std::isfinite(sp.tau_hi) ||
                    !std::isfinite(sp.scale) || !std::isfinite(sp.sign))
                    return fail("control vector " + path + ": gate '" + sp.name + "' has non-finite parameter");
                if (sp.tau_hi < sp.tau_lo)
                    return fail("control vector " + path + ": gate '" + sp.name + "' has tau_hi < tau_lo");
                if (sp.phase_mask < 0 || sp.phase_mask > 7)
                    return fail("control vector " + path + ": gate '" + sp.name + "' phase_mask must be in 0..7");
                if (sp.has_pid && (sp.gamma < 0.0f || sp.gamma > 1.0f || sp.i_max < 0.0f || sp.u_max < 0.0f))
                    return fail("control vector " + path + ": gate '" + sp.name + "' invalid PID parameters");
            }
            const GgufTensor* t_tmu = f.tensor("tgate.mu");
            const GgufTensor* t_tc  = f.tensor("tgate.c");
            if (!t_tmu || !t_tc)
                return fail("control vector " + path + ": token_gates requires 'tgate.mu' and 'tgate.c' tensors");
            auto match_tg_probe = [&](const GgufTensor* t, bool* is_full) -> bool {
                if (gguf_to_rad_dtype(t->ggml_type) != RAD_F32) return false;
                const bool full_c0  = hc_max > 1 && t->n_dims == 2 && t->ne[0] == n_embd && t->ne[1] == hc_max * K_top;
                const bool full_our = hc_max > 1 && ((t->n_dims == 2 && t->ne[0] == hc_max * n_embd && t->ne[1] == K_top) ||
                                                     (t->n_dims == 1 && K_top == 1 && t->ne[0] == hc_max * n_embd));
                const bool avg_2d   = (t->n_dims == 2 && t->ne[0] == n_embd && t->ne[1] == K_top) ||
                                      (t->n_dims == 1 && K_top == 1 && t->ne[0] == n_embd);
                if (full_c0 || full_our) { *is_full = true; return true; }
                if (avg_2d)              { *is_full = false; return true; }
                return false;
            };
            bool mu_full = false, c_full = false;
            if (!match_tg_probe(t_tmu, &mu_full) || !match_tg_probe(t_tc, &c_full) || mu_full != c_full)
                return fail("control vector " + path + ": tgate.mu and tgate.c must be F32 [n_embd, hc*K], [hc*n_embd, K], or [n_embd, K]");
            tg_full_stream = mu_full;
            tg_probe_w = tg_full_stream ? (hc_max * n_embd) : n_embd;
            const float* mup = (const float*) f.tensor_data(*t_tmu);
            const float* cp  = (const float*) f.tensor_data(*t_tc);
            if (!mup || !cp)
                return fail("control vector " + path + ": tgate.mu / tgate.c lie outside the file");
            tg_mu_f32.resize((size_t)(K_top * tg_probe_w));
            tg_c_f32.resize((size_t)(K_top * tg_probe_w));
            for (int g = 0; g < K_top; ++g) {
                double norm2 = 0.0;
                for (int64_t j = 0; j < tg_probe_w; ++j) {
                    const float mv = mup[(size_t)(g * tg_probe_w + j)];
                    const float cv_ = cp[(size_t)(g * tg_probe_w + j)];
                    if (!std::isfinite(mv))
                        return fail("control vector " + path + ": non-finite tgate.mu");
                    if (!std::isfinite(cv_))
                        return fail("control vector " + path + ": non-finite tgate.c");
                    tg_mu_f32[(size_t)(g * tg_probe_w + j)] = mv;
                    tg_c_f32[(size_t)(g * tg_probe_w + j)]  = cv_;
                    norm2 += (double) cv_ * (double) cv_;
                }
                const double norm = std::sqrt(norm2);
                if (norm <= 1e-12)
                    return fail("control vector " + path + ": tgate.c gate " + std::to_string(g) + " has zero norm");
                if (std::fabs(norm - 1.0) > 1e-3) {
                    const double inv_n = 1.0 / norm;
                    for (int64_t j = 0; j < tg_probe_w; ++j)
                        tg_c_f32[(size_t)(g * tg_probe_w + j)] = (float)((double) tg_c_f32[(size_t)(g * tg_probe_w + j)] * inv_n);
                }
            }
            E_total = E + K_top;
        }

        /* Validate per-expert steering geometry metadata. */
        std::vector<int32_t> expert_modes((size_t) E_total, pj.cast_default_inject_mode);
        if (!pj.cast_expert_inject_mode.empty()) {
            if ((int) pj.cast_expert_inject_mode.size() != E)
                return fail("control vector " + path + ": cast.expert_inject_mode length != n_experts");
            for (int e = 0; e < E; ++e) expert_modes[(size_t) e] = pj.cast_expert_inject_mode[(size_t) e];
        }
        if (!pj.cast_target_proj_per_expert.empty() && (int) pj.cast_target_proj_per_expert.size() != E)
            return fail("control vector " + path + ": cast.target_proj array length != n_experts");
        if (!pj.cast_expert_has_proj.empty() && (int) pj.cast_expert_has_proj.size() != E)
            return fail("control vector " + path + ": cast.expert_target_proj length != n_experts");
        if (!pj.cast_expert_has_cos.empty() && (int) pj.cast_expert_has_cos.size() != E)
            return fail("control vector " + path + ": cast.expert_target_cos length != n_experts");
        for (int e = 0; e < E; ++e) {
            const bool has_cos = (size_t) e < pj.cast_expert_has_cos.size() && pj.cast_expert_has_cos[(size_t) e];
            if (expert_modes[(size_t) e] == kCastInjectClampedNormPreserving && has_cos)
                expert_modes[(size_t) e] = kCastInjectClampedNormCos;
            if (expert_modes[(size_t) e] == kCastInjectClampedNormCos && !has_cos)
                return fail("control vector " + path + ": expert " + std::to_string(e) +
                            " clamped_norm_cos requires expert_target_cos");
        }
        for (int g = 0; g < K_top; ++g)
            expert_modes[(size_t)(E + g)] = pj.top_token_gates[(size_t) g].inject_mode;
        bool has_steer_geom = false;
        for (int e = 0; e < E_total; ++e)
            if (expert_modes[(size_t) e] != kCastInjectAdditive) has_steer_geom = true;

        const int cast_first_eff = (K_top > 0) ? tg_first_min : first;
        const int cast_last_eff  = (K_top > 0) ? tg_last_max  : last;

        out->n_embd = n_embd;
        out->n_layers = n_model_layers;
        out->n_dirs = n_dir;
        out->dir_streams = 1;
        out->first = cast_first_eff;
        out->last = cast_last_eff;
        out->user_scale = scale;
        out->mode = CvecMode::Cast;
        out->path = path;
        out->dir.assign((size_t)(n_model_layers * n_embd), 0.0f);
        out->scales.assign((size_t)n_model_layers, 0.0f);
        out->norms.assign((size_t)n_model_layers, 0.0f);

        out->cast_loaded = true;
        out->cast_router_layer = rl;
        out->cast_n_routes = R;
        out->cast_n_experts = E_total;
        out->cast_dir_streams = cast_streams;
        out->cast_router_streams = router_streams;
        out->cast_router_full_stream = router_full_stream;
        out->cast_first = cast_first_eff;
        out->cast_last = cast_last_eff;
        out->cast_think_after = (pj.tgate_think_after >= 0 && pj.cast_think_after == 24)
                                    ? pj.tgate_think_after
                                    : pj.cast_think_after;
        out->cast_think_ramp_start = pj.cast_think_ramp_start >= 0 ? pj.cast_think_ramp_start : out->cast_think_after;
        out->cast_think_ramp_end   = pj.cast_think_ramp_end >= 0 ? pj.cast_think_ramp_end : out->cast_think_ramp_start;
        if (out->cast_think_ramp_end < out->cast_think_ramp_start)
            out->cast_think_ramp_end = out->cast_think_ramp_start;
        if (!std::isfinite(pj.cast_prefill_out_boost) || pj.cast_prefill_out_boost <= 0.0f ||
            pj.cast_prefill_out_boost > 4.0f)
            return fail("control vector " + path + ": cast.prefill_out_boost must be in (0, 4]");
        out->cast_prefill_out_boost = pj.cast_prefill_out_boost;
        out->cast_prefill_suffix_k = pj.cast_prefill_suffix_k;
        out->cast_reroute_on_think_close = pj.cast_reroute_on_think_close;
        out->cast_per_token_route = pj.cast_per_token_route;
        out->cast_min_margin = pj.cast_min_margin;
        out->cast_soft_margin = std::isfinite(pj.cast_soft_margin) ? std::max(0.0f, pj.cast_soft_margin) : 0.0f;
        out->cast_top2_min_score = std::isfinite(pj.cast_top2_min_score) ? std::max(0.0f, pj.cast_top2_min_score) : 0.0f;
        out->cast_route_names = pj.cast_route_names;
        out->cast_expert_names = pj.cast_expert_names;
        out->cast_rmap = pj.cast_rmap;
        out->cast_has_steer_geom = has_steer_geom;
        out->cast_expert_inject_mode = expert_modes;
        out->cast_ood_rank = ood_pad_rank;
        out->cast_ood_raw_rank = ood_raw_rank;
        out->cast_ood_max_dist = ood_active ? ood_tau : 0.0f;
        out->cast_ood_whiten_mode = ood_whiten_mode;
        out->cast_post_tool_token = pj.cast_post_tool_token;
        out->cast_gate_layer = (K_top > 0) ? tg_gate_layer : rl;
        out->cast_gate_full_stream = (K_top > 0) ? tg_full_stream : false;
        out->cast_gate_per_gate_mu = (K_top > 0);

        /* Router table: [mu (router_w), W[0..R-1] (R * router_w), bias[0..R-1] (R), compat_bits[0..R-1] (R)]
         * plus optional [tau_ood (1), U_ood (ood_pad_rank * router_w), inv_std (ood_whiten_mode > 0 ? router_w : 0)]. */
        const size_t base_rtbl = (size_t)((1 + R) * router_w + 2 * R);
        const size_t ood_extra = ood_active
            ? (size_t)(1 + ood_pad_rank * router_w + (ood_whiten_mode > 0 ? router_w : 0))
            : 0u;
        const size_t full_rtbl = base_rtbl + ood_extra;
        out->cast_router_data.assign(full_rtbl, 0.0f);
        std::memcpy(out->cast_router_data.data(), d_mu, (size_t)router_w * sizeof(float));
        std::memcpy(out->cast_router_data.data() + router_w, d_w, (size_t)(R * router_w) * sizeof(float));
        std::memcpy(out->cast_router_data.data() + (1 + R) * router_w,
                    pj.cast_router_bias.data(), (size_t)R * sizeof(float));
        if (ood_active) {
            out->cast_router_data[base_rtbl] = ood_tau;
            if (ood_pad_rank > 0 && t_ood) {
                float* u_dst = out->cast_router_data.data() + base_rtbl + 1;
                const int64_t n_copy = (int64_t) ood_raw_rank * router_w;
                if (gguf_to_rad_dtype(t_ood->ggml_type) == RAD_F32) {
                    std::memcpy(u_dst, f.tensor_data(*t_ood), (size_t) n_copy * sizeof(float));
                } else {
                    const uint16_t* src16 = (const uint16_t*) f.tensor_data(*t_ood);
                    for (int64_t i = 0; i < n_copy; ++i) u_dst[i] = f16_bits_to_f32(src16[i]);
                }
            }
            if (ood_whiten_mode > 0 && !ood_whiten_vec.empty()) {
                float* w_dst = out->cast_router_data.data() + base_rtbl + 1 + (size_t) ood_pad_rank * (size_t) router_w;
                std::memcpy(w_dst, ood_whiten_vec.data(), (size_t) router_w * sizeof(float));
            }
        }

        /* Expert table: [n_layers, E_total, cast_w] pre-scaled by `scale`, zero outside [first, last]. */
        out->cast_dir_data.assign((size_t)(n_model_layers * E_total * cast_w), 0.0f);
        for (int64_t l = first; l <= last; ++l) {
            const GgufTensor* t = f.tensor("direction." + std::to_string(l));
            if (!t)
                return fail("control vector " + path + ": missing direction." + std::to_string(l));
            const float* src = (const float*) f.tensor_data(*t);
            if (!src) return fail("control vector " + path + ": direction." + std::to_string(l) + " outside file");
            float* dst = out->cast_dir_data.data() + (size_t)(l * E_total * cast_w);
            for (int64_t i = 0; i < E * cast_w; ++i) dst[i] = src[i] * scale;
            if (has_gate_dirs) {
                if (const GgufTensor* tg = f.tensor("gate.dir." + std::to_string(l))) {
                    const int64_t tg_eff_w =
                        (hc_max > 1 && tg->n_dims == 2 && tg->ne[0] == n_embd && tg->ne[1] == hc_max * K_gates)
                            ? (hc_max * n_embd)
                            : tg->ne[0];
                    if (tg_eff_w != cast_w)
                        return fail("control vector " + path + ": gate.dir." + std::to_string(l) + " width mismatch");
                    const float* gsrc = (const float*) f.tensor_data(*tg);
                    if (!gsrc) return fail("control vector " + path + ": gate.dir." + std::to_string(l) + " outside file");
                    float* gdst = dst + (size_t)(E * cast_w);
                    for (int64_t i = 0; i < K_gates * cast_w; ++i) gdst[i] = gsrc[i] * scale;
                }
            }
            out->scales[(size_t)l] = 1.0f;
            out->norms[(size_t)l] = 1.0f;
        }
        /* Load top-level token_gates directions (tgate.dir.<l> / tgate.dir.g<g>.<l>) into virtual experts E..E+K_top-1. */
        if (K_top > 0) {
            for (int64_t l = cast_first_eff; l <= cast_last_eff; ++l) {
                const GgufTensor* td = f.tensor("tgate.dir." + std::to_string(l));
                const float* combined_src = nullptr;
                int64_t combined_w = 0;
                if (td) {
                    const bool td_bcast  = (td->ne[0] == n_embd) &&
                                           ((td->n_dims == 2 && td->ne[1] == K_top) || (td->n_dims == 1 && K_top == 1));
                    const bool td_ps_our = (hc_max > 1 && td->ne[0] == hc_max * n_embd) &&
                                           ((td->n_dims == 2 && td->ne[1] == K_top) || (td->n_dims == 1 && K_top == 1));
                    const bool td_ps_c0  = (hc_max > 1 && td->n_dims == 2 && td->ne[0] == n_embd &&
                                            td->ne[1] == hc_max * K_top);
                    if (gguf_to_rad_dtype(td->ggml_type) != RAD_F32 || (!td_bcast && !td_ps_our && !td_ps_c0))
                        return fail("control vector " + path + ": " + td->name + " invalid shape/dtype");
                    combined_w = td_bcast ? n_embd : (hc_max * n_embd);
                    combined_src = (const float*) f.tensor_data(*td);
                    if (!combined_src)
                        return fail("control vector " + path + ": " + td->name + " outside file");
                }
                for (int g = 0; g < K_top; ++g) {
                    if (l < tg_g_first[(size_t) g] || l > tg_g_last[(size_t) g]) continue;
                    const GgufTensor* pg = f.tensor("tgate.dir.g" + std::to_string(g) + "." + std::to_string(l));
                    const float* src = nullptr;
                    int64_t src_w = 0;
                    std::string tname;
                    if (pg) {
                        const bool pg_bcast  = (pg->n_dims == 1 && pg->ne[0] == n_embd);
                        const bool pg_ps_our = (hc_max > 1 && pg->n_dims == 1 && pg->ne[0] == hc_max * n_embd);
                        const bool pg_ps_c0  = (hc_max > 1 && pg->n_dims == 2 && pg->ne[0] == n_embd && pg->ne[1] == hc_max);
                        if (gguf_to_rad_dtype(pg->ggml_type) != RAD_F32 || (!pg_bcast && !pg_ps_our && !pg_ps_c0))
                            return fail("control vector " + path + ": " + pg->name + " invalid shape/dtype");
                        src_w = pg_bcast ? n_embd : (hc_max * n_embd);
                        src = (const float*) f.tensor_data(*pg);
                        tname = pg->name;
                        if (!src)
                            return fail("control vector " + path + ": " + tname + " outside file");
                    } else if (combined_src) {
                        src = combined_src + (size_t)(g * combined_w);
                        src_w = combined_w;
                        tname = td->name;
                    } else {
                        return fail("control vector " + path + ": token_gates layer_range includes layer " +
                                    std::to_string(l) + ", which has no tgate.dir." + std::to_string(l));
                    }
                    if (src_w != cast_w && !(src_w == n_embd && cast_streams > 1))
                        return fail("control vector " + path + ": " + tname + " width mismatch");
                    const float dir_scale = pj.tgate_scale * (pj.top_token_gates[(size_t) g].scale < 0.0f ? -1.0f : 1.0f);
                    float* dst = out->cast_dir_data.data() + (size_t)((l * E_total + (E + g)) * cast_w);
                    if (src_w == cast_w) {
                        for (int64_t i = 0; i < cast_w; ++i) {
                            if (!std::isfinite(src[i]))
                                return fail("control vector " + path + ": " + tname + " has a non-finite element");
                            dst[i] = src[i] * dir_scale;
                        }
                    } else {
                        for (int64_t s = 0; s < cast_streams; ++s) {
                            for (int64_t i = 0; i < n_embd; ++i) {
                                if (!std::isfinite(src[i]))
                                    return fail("control vector " + path + ": " + tname + " has a non-finite element");
                                dst[s * n_embd + i] = src[i] * dir_scale;
                            }
                        }
                    }
                    out->scales[(size_t) l] = 1.0f;
                    out->norms[(size_t) l]  = 1.0f;
                }
            }
        }

        /* Per-layer x per-stream target_proj/target_cos + extended rmap packing when steering geometry is active. */
        if (has_steer_geom) {
            out->cast_target_proj.assign((size_t)(n_model_layers * E_total * cast_streams), 0.0f);
            for (int64_t l = 0; l < n_model_layers; ++l) {
                for (int e = 0; e < E; ++e) {
                    float tv = pj.cast_target_proj_scalar_set ? pj.cast_target_proj_scalar : 0.0f;
                    if (!pj.cast_target_proj_per_expert.empty())
                        tv = pj.cast_target_proj_per_expert[(size_t) e];
                    const bool has_et = ((size_t) e < pj.cast_expert_has_proj.size() && pj.cast_expert_has_proj[(size_t) e]) ||
                                        ((size_t) e < pj.cast_expert_has_cos.size() && pj.cast_expert_has_cos[(size_t) e]);
                    if (has_et && l >= first && l <= last) {
                        bool ok = true;
                        std::string twhy;
                        tv = resolve_layer_target(pj.cast_expert_targets[(size_t) e], l,
                                                  first, last, n_model_layers,
                                                  "control vector " + path + ": expert " + std::to_string(e) + " target",
                                                  &twhy, &ok);
                        if (!ok) return fail(twhy);
                    }
                    for (int64_t s = 0; s < cast_streams; ++s)
                        out->cast_target_proj[(size_t)((l * E_total + e) * cast_streams + s)] = tv;
                }
                for (int g = 0; g < K_top; ++g) {
                    const auto& sp = pj.top_token_gates[(size_t) g];
                    const int sm = sp.inject_mode;
                    if ((sm == kCastInjectClampedNormPreserving || sm == kCastInjectClampedNormCos) &&
                        l >= tg_g_first[(size_t) g] && l <= tg_g_last[(size_t) g]) {
                        bool ok = true;
                        std::string twhy;
                        const float tv = resolve_layer_target(sp.target_vals, l,
                                                              tg_g_first[(size_t) g], tg_g_last[(size_t) g],
                                                              n_model_layers,
                                                              "control vector " + path + ": gate '" + sp.name + "' target",
                                                              &twhy, &ok);
                        if (!ok) return fail(twhy);
                        for (int64_t s = 0; s < cast_streams; ++s)
                            out->cast_target_proj[(size_t)((l * E_total + (E + g)) * cast_streams + s)] = tv;
                    }
                }
                if (const GgufTensor* tp = f.tensor("target_proj." + std::to_string(l))) {
                    const float* tsrc = (const float*) f.tensor_data(*tp);
                    if (!tsrc)
                        return fail("control vector " + path + ": target_proj." + std::to_string(l) + " outside file");
                    if (tp->n_dims == 1 || tp->ne[0] == 1) {
                        for (int e = 0; e < E; ++e)
                            for (int64_t s = 0; s < cast_streams; ++s)
                                out->cast_target_proj[(size_t)((l * E_total + e) * cast_streams + s)] = tsrc[e];
                    } else if (tp->ne[0] == cast_streams) {
                        for (int e = 0; e < E; ++e)
                            for (int64_t s = 0; s < cast_streams; ++s)
                                out->cast_target_proj[(size_t)((l * E_total + e) * cast_streams + s)] =
                                    tsrc[(size_t)(e * cast_streams + s)];
                    } else {
                        return fail("control vector " + path + ": target_proj." + std::to_string(l) +
                                    " stream count mismatch");
                    }
                }
            }
            /* Append [inject_mode[0..E_total-1], float_bits(target_proj[n_layers, E_total, cast_streams])] to cast_rmap. */
            out->cast_rmap.reserve((size_t)(R * 3 + E_total) + out->cast_target_proj.size());
            for (int e = 0; e < E_total; ++e) out->cast_rmap.push_back(expert_modes[(size_t) e]);
            for (float tv : out->cast_target_proj) out->cast_rmap.push_back(f32_to_i32_bits(tv));
        }

        /* Pack commit-only Leaky-PID or top-level soft-ramp token gates if configured. */
        if (K_gates > 0) {
            out->cast_gates.reserve((size_t) K_gates);
            const float* gb = t_gate_b ? (const float*) f.tensor_data(*t_gate_b) : nullptr;
            for (int k = 0; k < K_gates; ++k) {
                CastTokenGateConfig g = pj.cast_token_gates[(size_t) k].cfg;
                const std::string& ename = pj.cast_token_gates[(size_t) k].expert_name;
                if (!ename.empty()) {
                    int found_e = -1;
                    for (int e = 0; e < (int) out->cast_expert_names.size() && e < E; ++e)
                        if (out->cast_expert_names[(size_t) e] == ename) { found_e = e; break; }
                    if (found_e < 0)
                        return fail("control vector " + path + ": token_gates[" + std::to_string(k) +
                                    "] unknown expert '" + ename + "'");
                    g.expert_idx = found_e;
                }
                if (g.expert_idx < 0 && has_gate_dirs) g.expert_idx = E + k;
                if (g.expert_idx < -1 || g.expert_idx >= E_total)
                    return fail("control vector " + path + ": token_gates[" + std::to_string(k) +
                                "] expert_idx out of range");
                if (gb) g.bias = gb[k];
                if (!std::isfinite(g.gamma) || g.gamma < 0.0f || g.gamma > 1.0f)
                    return fail("control vector " + path + ": token_gates[" + std::to_string(k) +
                                "] gamma must be in [0, 1]");
                if (!std::isfinite(g.i_max) || g.i_max < 0.0f || !std::isfinite(g.u_max) || g.u_max < 0.0f)
                    return fail("control vector " + path + ": token_gates[" + std::to_string(k) +
                                "] i_max and u_max must be >= 0");
                out->cast_gates.push_back(g);
            }
            std::vector<float> gw_f32((size_t)(K_gates * n_embd), 0.0f);
            if (gguf_to_rad_dtype(t_gate_w->ggml_type) == RAD_F32) {
                std::memcpy(gw_f32.data(), f.tensor_data(*t_gate_w), gw_f32.size() * sizeof(float));
            } else {
                const uint16_t* src16 = (const uint16_t*) f.tensor_data(*t_gate_w);
                for (size_t i = 0; i < gw_f32.size(); ++i) gw_f32[i] = f16_bits_to_f32(src16[i]);
            }
            std::vector<float> gate_mu((size_t) n_embd, 0.0f);
            if (router_full_stream) {
                const double inv_hc = 1.0 / (double) hc_max;
                for (int64_t j = 0; j < n_embd; ++j) {
                    double acc = 0.0;
                    for (int64_t s = 0; s < hc_max; ++s) acc += (double) d_mu[s * n_embd + j];
                    gate_mu[(size_t) j] = (float) (acc * inv_hc);
                }
            }
            cast_pack_gate_table(out->cast_gates, rl, n_embd,
                                 router_full_stream ? gate_mu.data() : d_mu, gw_f32.data(),
                                 kCastMaxTokenGates, &out->cast_gate_tbl);
        } else if (K_top > 0) {
            out->cast_gates.reserve((size_t) K_top);
            for (int g = 0; g < K_top; ++g) {
                const auto& sp = pj.top_token_gates[(size_t) g];
                CastTokenGateConfig cfg{};
                cfg.soft_ramp   = true;
                cfg.threshold   = sp.tau_lo;
                cfg.tau_hi      = sp.tau_hi;
                cfg.sign        = sp.sign;
                cfg.scale       = std::fabs(sp.scale);
                cfg.bias        = 0.0f;
                /* Map Code-000 phase_mask (bits 0..2 = think_early/think_late/output) -> internal bits 2..4. */
                cfg.phase_mask  = ((uint32_t)(sp.phase_mask & 0x7)) << 2;
                cfg.expert_idx  = E + g;
                cfg.inject_mode = sp.inject_mode;
                cfg.target_proj = (!sp.target_vals.empty()) ? sp.target_vals[0] : 0.0f;
                if (sp.has_pid) {
                    cfg.kp    = sp.kp;
                    cfg.ki    = sp.ki;
                    cfg.kd    = sp.kd;
                    cfg.gamma = sp.gamma;
                    cfg.i_max = sp.i_max;
                    cfg.u_max = sp.u_max;
                } else {
                    cfg.kp    = 1.0f;
                    cfg.ki    = 0.0f;
                    cfg.kd    = 0.0f;
                    cfg.gamma = 0.0f;
                    cfg.i_max = 0.0f;
                    cfg.u_max = 1.0f;
                }
                out->cast_gates.push_back(cfg);
            }
            cast_pack_gate_table(out->cast_gates, tg_gate_layer, n_embd,
                                 tg_mu_f32.data(), tg_c_f32.data(),
                                 kCastMaxTokenGates, &out->cast_gate_tbl,
                                 tg_full_stream, /*per_gate_mu=*/true, hc_max);
        }

        /* Precompute pairwise top-2 compatibility bitmask (0..65535 exact in fp32) once at load. */
        std::vector<uint32_t> compat_mask((size_t)R, 0u);
        if (pj.cast_top2_compat_set) {
            auto resolve_end = [&](const PackageJson::CompatEnd& e) -> int {
                if (e.idx >= 0) return e.idx < R ? e.idx : -1;
                for (int r = 0; r < R && r < (int)out->cast_route_names.size(); ++r)
                    if (out->cast_route_names[(size_t)r] == e.name) return r;
                return -1;
            };
            for (const auto& pr : pj.cast_top2_compat) {
                const int ra = resolve_end(pr.first);
                const int rb = resolve_end(pr.second);
                if (ra < 0 || rb < 0)
                    return fail("control vector " + path + ": cast.top2_compat references unknown route");
                if (ra != rb) {
                    compat_mask[(size_t)ra] |= (1u << rb);
                    compat_mask[(size_t)rb] |= (1u << ra);
                }
            }
        } else if (out->cast_top2_min_score > 0.0f) {
            std::vector<double> norm2((size_t)E, 0.0);
            for (int64_t l = first; l <= last; ++l) {
                for (int e = 0; e < E; ++e) {
                    const float* p = out->cast_dir_data.data() + (size_t)((l * E_total + e) * cast_w);
                    double s = 0.0;
                    for (int64_t j = 0; j < cast_w; ++j) s += (double)p[j] * (double)p[j];
                    norm2[(size_t)e] += s;
                }
            }
            auto out_expert = [&](int r) -> int {
                const int e0 = out->cast_rmap[(size_t)(r * 3 + 0)];
                const int e1 = out->cast_rmap[(size_t)(r * 3 + 1)];
                const int e2 = out->cast_rmap[(size_t)(r * 3 + 2)];
                if (e0 < 0 && e1 < 0 && e2 < 0) return -1;  /* neutral_strict / Stock route */
                if (e2 >= 0 && e2 < E) return e2;
                if (e1 >= 0 && e1 < E) return e1;
                if (e0 >= 0 && e0 < E) return e0;
                return -1;
            };
            for (int a = 0; a < R; ++a) {
                const int ea = out_expert(a);
                if (ea < 0 || norm2[(size_t)ea] <= 0.0) continue;
                for (int b = a + 1; b < R; ++b) {
                    const int eb = out_expert(b);
                    if (eb < 0 || eb == ea || norm2[(size_t)eb] <= 0.0) continue;
                    double dot = 0.0;
                    for (int64_t l = first; l <= last; ++l) {
                        const float* pa = out->cast_dir_data.data() + (size_t)((l * E_total + ea) * cast_w);
                        const float* pb = out->cast_dir_data.data() + (size_t)((l * E_total + eb) * cast_w);
                        for (int64_t j = 0; j < cast_w; ++j) dot += (double)pa[j] * (double)pb[j];
                    }
                    const double cos_ab = dot / std::sqrt(norm2[(size_t)ea] * norm2[(size_t)eb]);
                    if (std::fabs(cos_ab) < 0.22) {
                        compat_mask[(size_t)a] |= (1u << b);
                        compat_mask[(size_t)b] |= (1u << a);
                    }
                }
            }
        }
        float* compat_dst = out->cast_router_data.data() + (size_t)((1 + R) * router_w + R);
        for (int r = 0; r < R; ++r) compat_dst[r] = (float)compat_mask[(size_t)r];
        uint64_t ch = fnv("cast", 4);
        ch = fnv(out->cast_router_data.data(), out->cast_router_data.size() * sizeof(float), ch);
        ch = fnv(out->cast_dir_data.data(), out->cast_dir_data.size() * sizeof(float), ch);
        ch = fnv(out->cast_rmap.data(), out->cast_rmap.size() * sizeof(int32_t), ch);
        if (out->cast_dir_streams > 1)
            ch = fnv(&out->cast_dir_streams, sizeof(out->cast_dir_streams), ch);
        if (out->cast_router_full_stream)
            ch = fnv(&out->cast_router_streams, sizeof(out->cast_router_streams), ch);
        if (out->cast_think_ramp_start != out->cast_think_after ||
            out->cast_think_ramp_end != out->cast_think_after ||
            out->cast_prefill_out_boost != 1.0f || out->cast_reroute_on_think_close ||
            out->cast_per_token_route || out->cast_soft_margin > 0.0f ||
            out->cast_top2_min_score > 0.0f) {
            ch = fnv(&out->cast_think_ramp_start, sizeof(out->cast_think_ramp_start), ch);
            ch = fnv(&out->cast_think_ramp_end, sizeof(out->cast_think_ramp_end), ch);
            ch = fnv(&out->cast_prefill_out_boost, sizeof(out->cast_prefill_out_boost), ch);
            const uint8_t rr = (out->cast_reroute_on_think_close ? 1 : 0) |
                               (out->cast_per_token_route ? 2 : 0);
            ch = fnv(&rr, sizeof(rr), ch);
            ch = fnv(&out->cast_soft_margin, sizeof(out->cast_soft_margin), ch);
            if (out->cast_top2_min_score > 0.0f)
                ch = fnv(&out->cast_top2_min_score, sizeof(out->cast_top2_min_score), ch);
        }
        if (out->cast_has_steer_geom) {
            const uint8_t sg = 1;
            ch = fnv(&sg, sizeof(sg), ch);
        }
        if (out->has_cast_ood()) {
            ch = fnv(&out->cast_ood_rank, sizeof(out->cast_ood_rank), ch);
            if (out->cast_ood_whiten_mode > 0)
                ch = fnv(&out->cast_ood_whiten_mode, sizeof(out->cast_ood_whiten_mode), ch);
        }
        if (out->has_cast_gates()) {
            ch = fnv(out->cast_gate_tbl.data(), out->cast_gate_tbl.size() * sizeof(float), ch);
            if (out->cast_gate_layer >= 1 && out->cast_gate_layer != out->cast_router_layer)
                ch = fnv(&out->cast_gate_layer, sizeof(out->cast_gate_layer), ch);
        }
        if (out->cast_post_tool_token >= 0)
            ch = fnv(&out->cast_post_tool_token, sizeof(out->cast_post_tool_token), ch);
        if (out->cast_prefill_suffix_k > 0)
            ch = fnv(&out->cast_prefill_suffix_k, sizeof(out->cast_prefill_suffix_k), ch);
        /* Server-side router-coupled TTC branch counts: touches zero KV/hidden state, so it
         * deliberately leaves cast_salt (prefix-cache identity) unchanged. */
        out->cast_ttc_route_n = pj.cast_ttc_route_n;
        /* Stage-2 zero-KV </think> sampler exit: pure sampler logit bias, touches zero KV state,
         * so it deliberately leaves cast_salt (prefix-cache identity) unchanged. */
        auto finalize_think_exit = [&](CastThinkExitConfig* te, bool pid_full_set) {
            if (!pid_full_set &&
                te->pid_gate_index >= 0 &&
                (size_t) te->pid_gate_index < out->cast_gates.size()) {
                const float umax = out->cast_gates[(size_t) te->pid_gate_index].u_max;
                if (std::isfinite(umax) && umax > te->pid_threshold)
                    te->pid_full = umax;
            }
            te->sanitize();
        };
        out->cast_think_exit = pj.cast_think_exit;
        finalize_think_exit(&out->cast_think_exit, pj.cast_think_exit_pid_full_set);
        out->cast_think_exit_by_effort.clear();
        for (const auto& kv : pj.cast_think_exit_by_effort) {
            CastThinkExitConfig ec = kv.second;
            const auto fit = pj.cast_think_exit_effort_pid_full_set.find(kv.first);
            const bool pset = (fit != pj.cast_think_exit_effort_pid_full_set.end()) && fit->second;
            finalize_think_exit(&ec, pset);
            out->cast_think_exit_by_effort[kv.first] = ec;
        }
        out->cast_salt = ch | 1ull;
        return RAD_OK;
    }

    /* The file's directions: direction.<l>, one dimensional, F32, either n_embd (broadcast) or
     * hc * n_embd (per-stream when hc > 1), plus optional conditional projection tensors
     * `condition.w` ([n_embd] or [hc*n_embd] F32) and `condition.mu` ([n_embd] F32). Anything else
     * is refused rather than skipped, because a quietly missing layer is a differently steered model. */
    int64_t n_dir = 0, dir_first = -1, dir_last = -1, dir_w = 0;
    const GgufTensor* t_cond_w  = nullptr;
    const GgufTensor* t_cond_mu = nullptr;
    for (const GgufTensor& t : f.tensors()) {
        if (t.name == "condition.w") {
            const bool w_ok = (t.ne[0] == n_embd) || (hc_max > 1 && t.ne[0] == hc_max * n_embd);
            if (t.n_dims != 1 || !w_ok || gguf_to_rad_dtype(t.ggml_type) != RAD_F32)
                return fail("control vector " + path +
                            ": condition.w must be a 1D F32 tensor of width n_embd" +
                            (hc_max > 1 ? " or hc * n_embd" : ""));
            t_cond_w = &t;
            continue;
        }
        if (t.name == "condition.mu") {
            if (t.n_dims != 1 || t.ne[0] != n_embd || gguf_to_rad_dtype(t.ggml_type) != RAD_F32)
                return fail("control vector " + path +
                            ": condition.mu must be a 1D F32 tensor of width n_embd");
            t_cond_mu = &t;
            continue;
        }
        if (t.name.rfind("direction.", 0) != 0)
            return fail("control vector " + path + ": tensor '" + t.name +
                        "' is not a direction.<layer> entry");
        /* An upload's names are plain decimal and nothing else: "direction.07" or "direction.7x"
         * would be counted as layer 7 here and never found by that name below. */
        const std::string num = t.name.substr(std::min<size_t>(10, t.name.size()));
        const bool plain = !num.empty() && num.size() <= 9 && !(num.size() > 1 && num[0] == '0') &&
                           num.find_first_not_of("0123456789") == std::string::npos;
        int64_t layer = 0;
        bool numbered = !upload || plain;
        if (numbered) {
            try {
                layer = std::stoll(num);
            } catch (...) {
                numbered = false;
            }
        }
        if (!numbered)
            return fail("control vector " + path + ": tensor name '" + t.name +
                        "' does not end in a layer number");
        /* 1 .. n_layers-1: the table is indexed by layer (row 0 is unused, the format carrying no
         * direction for it), so direction.<n_layers> would write one row past it. */
        if (layer < 1 || layer >= n_model_layers)
            return fail("control vector " + path + ": direction." + std::to_string(layer) +
                        " is outside this model's " + std::to_string(n_model_layers) + " layers");
        const bool is_1d_bcast = (t.n_dims == 1 && t.ne[0] == n_embd) ||
                                 (t.n_dims == 2 && t.ne[0] == n_embd && t.ne[1] == 1);
        const bool is_1d_ps    = (hc_max > 1 && t.n_dims == 1 && t.ne[0] == hc_max * n_embd);
        const bool is_2d_ps    = (hc_max > 1 && t.n_dims == 2 && t.ne[0] == n_embd && t.ne[1] == hc_max);
        if (!is_1d_bcast && !is_1d_ps && !is_2d_ps) {
            if (t.n_dims == 2 && t.ne[0] == n_embd && t.ne[1] > 1)
                return fail("control vector " + path + ": " + t.name + " has multi-rank shape [" +
                            std::to_string(t.ne[0]) + ", " + std::to_string(t.ne[1]) +
                            "]; ABI 46 loads one direction per slot (split multi-rank bases into "
                            "separate slots and stack via control_vector: [...])");
            return fail("control vector " + path + ": " + t.name + " is shape [" +
                        std::to_string(t.ne[0]) + "] with rank " + std::to_string(t.n_dims) +
                        "; this model's residual streams are " + std::to_string(n_embd) +
                        (hc_max > 1 ? (" (or " + std::to_string(hc_max * n_embd) + " / [" +
                                       std::to_string(n_embd) + ", " + std::to_string(hc_max) +
                                       "] per-stream)")
                                    : "") +
                        " wide and a direction is one row of that");
        }
        const int64_t eff_w = is_1d_bcast ? n_embd : (hc_max * n_embd);
        if (dir_w == 0) dir_w = eff_w;
        else if (eff_w != dir_w)
            return fail("control vector " + path + ": " + t.name +
                        " width mixes broadcast [n_embd] and per-stream [hc * n_embd]");
        if (gguf_to_rad_dtype(t.ggml_type) != RAD_F32)
            return fail("control vector " + path + ": " + t.name +
                        " is not F32 -- only an f32 direction is read");
        if (dir_first < 0 || layer < dir_first) dir_first = layer;
        if (layer > dir_last)                  dir_last  = layer;
        ++n_dir;
    }
    if (n_dir == 0) return fail("control vector " + path + ": the file holds no directions");
    int64_t noncast_ps_kv = 0;
    if (f.get_i64("controlvector.per_stream", &noncast_ps_kv) && noncast_ps_kv != 0 &&
        hc_max > 1 && dir_w == n_embd)
        return fail("control vector " + path +
                    ": controlvector.per_stream=1 requires per-stream direction.<l> tensors");
    const int64_t streams = (dir_w == n_embd) ? 1 : hc_max;

    /* The package's parameters: its JSON, else every direction the file carries at scale 1, as
     * llama.cpp applies a control vector given no layer range. The caller's own come first. */
    if (!pj_why.empty()) return fail(pj_why);
    int first = pj.first, last = pj.last;
    float scale = pj.scale;
    CvecMode mode = pj.mode;
    int cond_layer = pj.condition_layer;
    float cond_tau = pj.condition_threshold;
    bool cond_inv = pj.condition_invert;
    if (last < 0) { first = (int) dir_first; last = (int) dir_last; }
    if (tune.first) first = *tune.first;
    if (tune.last) last = *tune.last;
    if (tune.strength) scale = *tune.strength;
    if (tune.mode) mode = *tune.mode;
    if (tune.condition_layer) cond_layer = *tune.condition_layer;
    if (tune.condition_threshold) cond_tau = *tune.condition_threshold;
    if (tune.condition_invert) cond_inv = *tune.condition_invert;
    if (cond_layer >= 0) {
        if (mode != CvecMode::Project)
            return fail("control vector " + path +
                        ": conditional gating (condition_layer >= 0) is only supported for mode 'project'");
        if (cond_layer < 1 || cond_layer >= n_model_layers)
            return fail("control vector " + path + ": condition_layer " + std::to_string(cond_layer) +
                        " must be -1 or in [1, " + std::to_string(n_model_layers - 1) + "]");
        if (!std::isfinite(cond_tau) || cond_tau < -1.0f || cond_tau > 1.0f)
            return fail("control vector " + path +
                        ": condition_threshold must be finite and in [-1.0, 1.0]");
    } else if (cond_layer < -1) {
        return fail("control vector " + path + ": condition_layer must be -1 or a valid layer index");
    }
    if (first < 1 || last < first)
        return fail("control vector " + path + ": the layer range " + std::to_string(first) + ":" +
                    std::to_string(last) + " is empty");
    if (last >= n_model_layers)
        return fail("control vector " + path + ": the layer range " + std::to_string(first) + ":" +
                    std::to_string(last) + " runs past this model's " +
                    std::to_string(n_model_layers) + " layers");
    if (mode == CvecMode::Project) {
        if (!(scale > 0.0f) || !std::isfinite(scale))
            return fail("control vector " + path + ": its scale is not a positive number");
    } else {
        if (scale == 0.0f || !std::isfinite(scale))
            return fail("control vector " + path + ": its scale must be a finite nonzero number");
    }

    out->n_embd = n_embd;
    /* Indexed by layer: rows 0..n_layers-1. Row 0 stays zero, the format carrying no direction
     * for layer 0, and every row a model can name exists. */
    out->n_layers = n_model_layers;
    out->n_dirs = n_dir;
    out->dir_streams = streams;
    out->first = first;
    out->last = last;
    out->user_scale = scale;
    out->mode = mode;
    out->path = path;
    out->dir.assign((size_t) (out->n_layers * dir_w), 0.0f);
    out->scales.assign((size_t) out->n_layers, 0.0f);
    out->norms.assign((size_t) out->n_layers, 0.0f);

    double worst = 0.0;
    for (int64_t l = 1; l <= n_model_layers; ++l) {
        const GgufTensor* t = f.tensor("direction." + std::to_string(l));
        if (!t) continue;
        const float* d = (const float*) f.tensor_data(*t);
        if (!d) return fail("control vector " + path + ": " + t->name + " lies outside the file");

        std::vector<float> row((size_t) dir_w);
        std::memcpy(row.data(), d, (size_t) dir_w * sizeof(float));
        std::vector<double> snorm((size_t) streams, 0.0);
        double max_norm = 0.0;
        for (int64_t s = 0; s < streams; ++s) {
            double nn = 0.0;
            for (int64_t i = 0; i < n_embd; ++i) {
                const double v = (double) row[(size_t) (s * n_embd + i)];
                nn += v * v;
            }
            snorm[(size_t) s] = std::sqrt(nn);
            if (!std::isfinite(snorm[(size_t) s]))
                return fail("control vector " + path + ": " + t->name + " has no direction");
            if (snorm[(size_t) s] > max_norm) max_norm = snorm[(size_t) s];
        }
        if (!(max_norm > 0.0) || !std::isfinite(max_norm))
            return fail("control vector " + path + ": " + t->name + " has no direction");

        float* dst = &out->dir[(size_t) (l * dir_w)];
        bool finite = std::isfinite((float) max_norm) && std::isfinite((float) max_norm * scale);
        for (int64_t s = 0; s < streams; ++s) {
            const double ns = snorm[(size_t) s];
            if (ns == 0.0) {
                std::memset(dst + s * n_embd, 0, (size_t) n_embd * sizeof(float));
                continue;
            }
            /* Add: scale_l * dst[s] = (max_norm * scale) * (v_s / max_norm) = scale * v_s.
             * Project: scale_l * (h_s . dst[s]) * dst[s] = scale * ns * (h_s . u_s) * u_s,
             * where u_s = v_s / ns; for streams == 1 both reduce to v / norm. */
            const float inv = (mode == CvecMode::Add || streams == 1)
                ? (float) (1.0 / max_norm)
                : (float) (std::sqrt(ns / max_norm) / ns);
            for (int64_t i = 0; i < n_embd; ++i) {
                dst[s * n_embd + i] = row[(size_t) (s * n_embd + i)] * inv;
                finite = finite && std::isfinite(dst[s * n_embd + i]);
            }
        }
        if (upload && !finite)
            return fail("control vector " + path + ": " + t->name +
                        " has a length this format's f32 cannot normalise");
        out->norms[(size_t) l] = (float) max_norm;
        /* Zero outside the range: a layer is steered exactly when its scale is nonzero
         * (abi/rad_builder.h, RadControlVector), and a file carries directions for layers the
         * package's JSON leaves out. The row is kept so a range change needs no new upload. */
        out->scales[(size_t) l] = (l >= first && l <= last) ? (float) max_norm * scale : 0.0f;

        /* A layer inside the range with no direction would silently be unsteered. */
        if (l >= first && l <= last) worst = std::max(worst, std::fabs(max_norm - 1.0));
    }
    for (int64_t l = first; l <= last; ++l)
        if (out->scales[(size_t) l] == 0.0f)
            return fail("control vector " + path + ": the range " + std::to_string(first) + ":" +
                        std::to_string(last) + " includes layer " + std::to_string(l) +
                        ", which has no direction in the file");

    /* Optional conditional projection probe vector (Lee et al. 2024 CAST-style cos(h - mu, c_hat) >= tau).
     * Defaults to direction.<condition_layer> (averaged across hc streams if per-stream, normalized to
     * unit length) when condition.w is omitted from the GGUF. */
    if (cond_layer >= 1) {
        std::vector<float> cw((size_t) n_embd, 0.0f);
        auto extract_unit = [&](const GgufTensor& src_t, const char* what) -> int {
            const float* src = (const float*) f.tensor_data(src_t);
            if (!src) return fail("control vector " + path + ": " + what + " lies outside the file");
            const int64_t s_cnt =
                (hc_max > 1 && (src_t.ne[0] == hc_max * n_embd ||
                                (src_t.n_dims == 2 && src_t.ne[0] == n_embd && src_t.ne[1] == hc_max)))
                    ? hc_max
                    : 1;
            const double inv_s = 1.0 / (double) s_cnt;
            double nn = 0.0;
            for (int64_t j = 0; j < n_embd; ++j) {
                double acc = 0.0;
                for (int64_t s = 0; s < s_cnt; ++s) acc += (double) src[s * n_embd + j];
                const double v = acc * inv_s;
                cw[(size_t) j] = (float) v;
                nn += v * v;
            }
            const double norm = std::sqrt(nn);
            if (!(norm > 0.0) || !std::isfinite(norm))
                return fail("control vector " + path + ": " + what + " has zero or non-finite norm");
            const float inv_n = (float) (1.0 / norm);
            for (int64_t j = 0; j < n_embd; ++j) {
                cw[(size_t) j] *= inv_n;
                if (!std::isfinite(cw[(size_t) j]))
                    return fail("control vector " + path + ": " + what + " cannot be normalised");
            }
            return RAD_OK;
        };
        if (t_cond_w) {
            RAD_TRY(extract_unit(*t_cond_w, "condition.w"));
            out->condition_custom_w = true;
        } else {
            const GgufTensor* td = f.tensor("direction." + std::to_string(cond_layer));
            if (!td)
                return fail("control vector " + path + ": condition_layer " +
                            std::to_string(cond_layer) + " requires either condition.w or direction." +
                            std::to_string(cond_layer));
            RAD_TRY(extract_unit(*td, td->name.c_str()));
            out->condition_custom_w = false;
        }
        out->condition_mu.assign((size_t) n_embd, 0.0f);
        out->condition_has_mu = false;
        if (t_cond_mu) {
            const float* mu_src = (const float*) f.tensor_data(*t_cond_mu);
            if (!mu_src) return fail("control vector " + path + ": condition.mu lies outside the file");
            for (int64_t j = 0; j < n_embd; ++j) {
                if (!std::isfinite(mu_src[j]))
                    return fail("control vector " + path + ": condition.mu contains non-finite values");
                out->condition_mu[(size_t) j] = mu_src[j];
            }
            out->condition_has_mu = true;
        }
        out->condition_layer     = cond_layer;
        out->condition_threshold = cond_tau;
        out->condition_invert    = cond_inv;
        out->condition_w         = std::move(cw);
    }

    if (mode == CvecMode::Project && worst > 1e-2)
        RAD_WARN("control vector: %s: the directions are not unit-normalised (worst |norm - 1| "
                 "= %.4f); each is divided by its own norm, so the operation is unchanged",
                 path.c_str(), worst);
    return RAD_OK;
}

}  /* namespace */

int control_vector_load(const std::string& path, const std::string& arch, int64_t n_embd,
                        int64_t n_model_layers, ControlVector* out, std::string* err,
                        const CvecTune& tune, int64_t n_hc) {
    if (!out) return RAD_E_INVAL;
    *out = ControlVector{};
    GgufFile f;
    if (f.open(path.c_str()) != RAD_OK) {
        if (err) *err = "control vector " + path + ": cannot read it as a GGUF container";
        return RAD_E_INVAL;
    }
    PackageJson pj;
    std::string why;
    if (read_package_json(path, &pj, &why) == RAD_OK) why.clear();
    return read_vector(f, path, pj, why, false, arch, n_embd, n_model_layers, tune, out, err, n_hc);
}

namespace {

std::string strength_rule(CvecMode mode = CvecMode::Project) {
    const std::string cap = std::to_string((int) kCvecMaxStrength);
    return mode == CvecMode::Add
        ? "an uploaded additive strength must be nonzero and between -" + cap + " and " + cap
        : "an uploaded strength must be above 0 and at most " + cap;
}

int load_buffer(std::vector<uint8_t> bytes, const std::string& label, const PackageJson& pj,
                const std::string& arch, int64_t n_embd, int64_t n_model_layers,
                const CvecTune& tune, ControlVector* out, std::string* err, int64_t n_hc = 1) {
    if ((int64_t) bytes.size() > kCvecUploadMaxBytes) {
        if (err) *err = "control vector " + label + ": larger than " +
                        std::to_string(kCvecUploadMaxBytes >> 20) + " MiB";
        return RAD_E_INVAL;
    }
    GgufFile f;
    if (f.open_memory(std::move(bytes), label) != RAD_OK) {
        if (err) *err = "control vector " + label + ": cannot read it as a GGUF container";
        return RAD_E_INVAL;
    }
    RAD_TRY(read_vector(f, label, pj, std::string(), true, arch, n_embd, n_model_layers, tune, out,
                        err, n_hc));
    if (!(std::fabs(out->user_scale) <= kCvecMaxStrength)) {
        if (err) *err = "control vector " + label + ": " + strength_rule(out->mode);
        return RAD_E_INVAL;
    }
    return RAD_OK;
}

}  /* namespace */

int control_vector_load_bytes(std::vector<uint8_t> bytes, const std::string& label,
                              const std::string& arch, int64_t n_embd, int64_t n_model_layers,
                              ControlVector* out, std::string* err, const CvecTune& tune,
                              int64_t n_hc) {
    if (!out) return RAD_E_INVAL;
    *out = ControlVector{};
    return load_buffer(std::move(bytes), label, PackageJson{}, arch, n_embd, n_model_layers, tune,
                       out, err, n_hc);
}

int control_vector_load_upload(const std::string& path, const std::string& arch, int64_t n_embd,
                               int64_t n_model_layers, ControlVector* out, std::string* err,
                               const CvecTune& tune, int64_t n_hc) {
    if (!out) return RAD_E_INVAL;
    *out = ControlVector{};
    const auto fail = [err, &path](const std::string& why) {
        if (err) *err = "control vector " + path + ": " + why;
        return RAD_E_INVAL;
    };
    /* Non-blocking, so a FIFO is refused below rather than waited on. */
    const int fd = ::open(path.c_str(), O_RDONLY | O_NONBLOCK | O_CLOEXEC);
    if (fd < 0) return fail(std::string("cannot open it: ") + std::strerror(errno));
    struct stat st{};
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
        ::close(fd);
        return fail("not a regular file");
    }
    if (st.st_size <= 0 || st.st_size > kCvecUploadMaxBytes) {
        ::close(fd);
        return fail("its size is not between 1 byte and " +
                    std::to_string(kCvecUploadMaxBytes >> 20) + " MiB");
    }
    std::vector<uint8_t> bytes((size_t) st.st_size);
    size_t at = 0;
    while (at < bytes.size()) {
        const ssize_t n = ::read(fd, bytes.data() + at, bytes.size() - at);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) break;
        at += (size_t) n;
    }
    ::close(fd);
    if (at != bytes.size()) return fail("it could not be read whole");
    /* A JSON beside it that is no regular file would block the read as well. */
    std::string stem = path;
    const size_t dot = stem.find_last_of('.'), slash = stem.find_last_of("/\\");
    if (dot != std::string::npos && (slash == std::string::npos || dot > slash))
        stem = stem.substr(0, dot);
    struct stat js{};
    if (::stat((stem + ".json").c_str(), &js) == 0 &&
        (!S_ISREG(js.st_mode) || js.st_size > kCvecUploadMaxBytes))
        return fail("the JSON beside it is not a small regular file");
    PackageJson pj;
    std::string why;
    if (read_package_json(path, &pj, &why) != RAD_OK) {
        if (err) *err = why;
        return RAD_E_INVAL;
    }
    return load_buffer(std::move(bytes), path, pj, arch, n_embd, n_model_layers, tune, out, err,
                       n_hc);
}

static float i32_bits_to_f32(int32_t v) {
    float f = 0.0f;
    std::memcpy(&f, &v, sizeof(f));
    return f;
}

void cond_proj_pack_slot(const ControlVector& cv, int64_t n_embd, std::vector<float>* out) {
    if (!out || n_embd <= 0) return;
    const int64_t stride = cond_proj_slot_stride(n_embd);
    out->assign((size_t) stride, 0.0f);
    if (!cv.has_condition()) {
        (*out)[0] = i32_bits_to_f32(-1);
        return;
    }
    (*out)[0] = i32_bits_to_f32((int32_t) cv.condition_layer);
    (*out)[1] = cv.condition_threshold;
    (*out)[2] = i32_bits_to_f32(cv.condition_invert ? 1 : 0);
    (*out)[3] = i32_bits_to_f32(cv.condition_has_mu ? 1 : 0);
    std::memcpy(out->data() + kCondProjHeaderElems, cv.condition_w.data(), (size_t) n_embd * sizeof(float));
    if (cv.condition_has_mu && (int64_t) cv.condition_mu.size() == n_embd) {
        std::memcpy(out->data() + kCondProjHeaderElems + n_embd, cv.condition_mu.data(),
                    (size_t) n_embd * sizeof(float));
    }
}

RadControlVector control_vector_view(const ControlVector& cv, const float* dir_device,
                                     const CastDevice* cast_dev) {
    RadControlVector v{};
    v.dir = dir_device;
    v.scales = cv.scales.data();
    v.n_embd = cv.n_embd;
    v.n_layers = cv.n_layers;
    if (cv.dir_streams > 1) v.cast_flags |= (1u << 14);
    if (cast_dev && cast_dev->base && cv.has_cast()) {
        v.cast_dir          = cast_dev->dir;
        v.cast_router       = cast_dev->router;
        v.cast_rmap         = cast_dev->rmap;
        v.cast_seq_route    = cast_dev->seq_route;
        v.cast_router_layer = cv.cast_router_layer;
        v.cast_n_routes     = cv.cast_n_routes;
        v.cast_n_experts    = cv.cast_n_experts;
        v.cast_max_slots    = kCastMaxSeqSlots + kCastPerTokCap;
        v.cast_first        = cv.cast_first;
        v.cast_last         = cv.cast_last;
        v.cast_min_margin   = cv.cast_min_margin;
        const int64_t sm_q  = std::clamp<int64_t>((int64_t) std::llround((double) cv.cast_soft_margin * 1000.0), 0, 4095);
        const int64_t t2_q  = (cv.cast_top2_min_score > 0.0f)
            ? std::clamp<int64_t>((int64_t) std::llround((double) cv.cast_top2_min_score * 1000.0), 1, 4095)
            : 0;
        v.cast_flags       |= 1u | ((uint32_t) t2_q << 1) | ((uint32_t) sm_q << 16);
        if (cv.cast_has_steer_geom)  v.cast_flags |= (1u << 13);
        if (cv.cast_dir_streams > 1) v.cast_flags |= (1u << 15);
        if (cv.has_cast_gates())     v.cast_flags |= (1u << 28);
        if (cv.has_cast_ood())       v.cast_flags |= (cast_ood_rank_to_code(cv.cast_ood_rank) << 29);
    }
    const bool pack_gate_layer =
        cv.has_cast_gates() && cv.cast_gate_layer >= 1 && cv.cast_gate_layer != cv.cast_router_layer;
    if (cv.cond_n_slots > 0 || cv.cast_router_full_stream || cv.cast_ood_whiten_mode > 0 ||
        cv.cast_gate_full_stream || cv.cast_gate_per_gate_mu || pack_gate_layer) {
        const uint64_t lo = (uint64_t) v.cast_max_slots & 0xFFFFFFFFull;
        uint64_t hi = (uint64_t) (uint32_t) (cv.cond_n_slots & 0xFFFF);
        if (cv.cast_router_full_stream) hi |= (1ull << 16);                                     /* bit 48 */
        hi |= ((uint64_t)(cv.cast_ood_whiten_mode & 3) << 17);                                  /* bits 49..50 */
        if (cv.cast_gate_full_stream)   hi |= (1ull << 19);                                     /* bit 51 */
        if (cv.cast_gate_per_gate_mu)   hi |= (1ull << 20);                                     /* bit 52 */
        if (pack_gate_layer)            hi |= ((uint64_t)(cv.cast_gate_layer & 0x3FF) << 21);   /* bits 53..62 */
        v.cast_max_slots = (int64_t) ((hi << 32) | lo);
    }
    return v;
}

bool control_vector_upload_cast(const ControlVector& cv, int rank, CastDevice* out) {
    if (!out || !cv.has_cast()) return false;
    *out = CastDevice{};
    auto align64 = [](int64_t x) { return (x + 63) & ~63ll; };
    const int64_t b_dir    = (int64_t) cv.cast_dir_data.size() * 4;
    const int64_t b_router = (int64_t) cv.cast_router_data.size() * 4;
    const int64_t b_rmap   = (int64_t) cv.cast_rmap.size() * 4;
    const int64_t b_seq    = kCastSeqRouteBytes;
    const bool need_ood    = cv.has_cast_ood();
    const bool need_gates  = cv.has_cast_gates();
    const int64_t off_dir    = 0;
    const int64_t off_router = align64(off_dir + b_dir);
    const int64_t off_rmap   = align64(off_router + b_router);
    const int64_t off_seq    = align64(off_rmap + b_rmap);
    int64_t tail = off_seq + b_seq;
    const int64_t off_ood         = off_seq + kCastOodDistOffBytes;
    const int64_t off_gate_state  = off_seq + kCastGateStateOffBytes;
    const int64_t off_gate_scores = off_seq + kCastGateScoresOffBytes;
    const int64_t off_gate_u      = off_seq + kCastGateUOffBytes;
    const int64_t off_gate_tbl    = off_seq + kCastGateTblOffBytes;
    const int64_t b_gate_tbl      = need_gates ? (int64_t) cv.cast_gate_tbl.size() * 4 : 0;
    if (need_gates) {
        tail = off_gate_tbl + b_gate_tbl;
    } else if (need_ood) {
        tail = off_ood + kCastOodDistBytes;
    }
    const int64_t total = align64(tail);

    std::vector<uint8_t> staging((size_t) total, 0);
    std::memcpy(staging.data() + off_dir,    cv.cast_dir_data.data(),    (size_t) b_dir);
    std::memcpy(staging.data() + off_router, cv.cast_router_data.data(), (size_t) b_router);
    std::memcpy(staging.data() + off_rmap,   cv.cast_rmap.data(),        (size_t) b_rmap);
    int32_t* seq_init = (int32_t*)(staging.data() + off_seq);
    for (int i = 0; i < kCastMaxSeqSlots + kCastPerTokCap; ++i) seq_init[i] = -1;
    if (need_gates) {
        float* sc_init = (float*)(staging.data() + off_gate_scores);
        const int64_t n_sc = (int64_t) kCastPerTokCap * kCastMaxTokenGates;
        for (int64_t i = 0; i < n_sc; ++i) sc_init[i] = std::nanf("");
        std::memcpy(staging.data() + off_gate_tbl, cv.cast_gate_tbl.data(), (size_t) b_gate_tbl);
    }

    void* d = rad_dev_alloc(total, RAD_MEM_DEVICE);
    if (!d) {
        RAD_ERR("control vector CAST: rank %d: could not allocate %.2f MiB", rank,
                (double) total / (1024.0 * 1024.0));
        return false;
    }
    RadStream s = nullptr;
    if (rad_stream_create(&s, 0) < 0) {
        rad_dev_free(d, RAD_MEM_DEVICE);
        return false;
    }
    const int rc = rad_memcpy_async(d, staging.data(), total, s);
    rad_stream_sync(s);
    rad_stream_destroy(s);
    if (rc < 0) {
        RAD_ERR("control vector CAST: rank %d: upload failed: %s", rank, rad_dev_last_error());
        rad_dev_free(d, RAD_MEM_DEVICE);
        return false;
    }
    uint8_t* p = (uint8_t*) d;
    out->base        = d;
    out->dir         = (const float*)(p + off_dir);
    out->router      = (const float*)(p + off_router);
    out->rmap        = (const int32_t*)(p + off_rmap);
    out->seq_route   = (int32_t*)(p + off_seq);
    out->ood_dist    = (need_ood || need_gates) ? (float*)(p + off_ood) : nullptr;
    out->gate_state  = need_gates ? (float*)(p + off_gate_state) : nullptr;
    out->gate_scores = need_gates ? (float*)(p + off_gate_scores) : nullptr;
    out->gate_u      = need_gates ? (float*)(p + off_gate_u) : nullptr;
    out->gate_tbl    = need_gates ? (const float*)(p + off_gate_tbl) : nullptr;
    out->bytes       = total;
    return true;
}

void cast_pack_gate_table(const std::vector<CastTokenGateConfig>& gates,
                          int gate_layer, int64_t n_embd,
                          const float* mu, const float* w,
                          int stride, std::vector<float>* out,
                          bool full_stream, bool per_gate_mu, int64_t hc) {
    if (!out || n_embd <= 0 || stride <= 0) return;
    const int K = std::min<int>((int) gates.size(), std::min(stride, kCastMaxTokenGates));
    const bool fs = full_stream && hc > 1;
    const int64_t gw = fs ? (hc * n_embd) : n_embd;
    const int64_t mu_vecs = per_gate_mu ? stride : 1;
    out->assign((size_t)(kCastGateTblHeaderElems + (mu_vecs + stride) * gw), 0.0f);
    (*out)[0] = (float) K;
    (*out)[1] = (float) gate_layer;
    (*out)[2] = (float)((per_gate_mu ? 1 : 0) | (fs ? 2 : 0));
    for (int k = 0; k < kCastMaxTokenGates; ++k) {
        float* cfg = out->data() + 16 + k * 16;
        if (k < K) {
            const CastTokenGateConfig& g = gates[(size_t) k];
            cfg[0]  = g.kp;
            cfg[1]  = g.ki;
            cfg[2]  = g.kd;
            cfg[3]  = g.gamma;
            cfg[4]  = g.i_max;
            cfg[5]  = g.u_max;
            cfg[6]  = g.threshold;
            cfg[7]  = g.bias;
            cfg[8]  = (float) (g.phase_mask & 0xFFu);
            cfg[9]  = (float) g.expert_idx;
            cfg[10] = (float) g.inject_mode;
            cfg[11] = g.target_proj;
            cfg[12] = g.soft_ramp ? 1.0f : 0.0f;
            cfg[13] = g.tau_hi;
            cfg[14] = g.sign;
            cfg[15] = g.scale;
        } else {
            cfg[8]  = 0.0f;   /* phase_mask = 0 => never eligible */
            cfg[9]  = -1.0f;  /* expert_idx = -1 */
        }
    }
    if (mu) {
        const size_t mu_elems = (size_t)((per_gate_mu ? K : 1) * gw);
        std::memcpy(out->data() + kCastGateTblHeaderElems, mu, mu_elems * sizeof(float));
    }
    if (w && K > 0)
        std::memcpy(out->data() + kCastGateTblHeaderElems + mu_vecs * gw, w,
                    (size_t)(K * gw) * sizeof(float));
}

int cast_pid_commit_rows(const std::vector<CastTokenGateConfig>& gates,
                         int stride, int card, int max_slots,
                         const float* row_scores, int n_committed_rows,
                         float* pid_state, float* pid_last_u) {
    if (!row_scores || !pid_state || card < 0 || card >= max_slots ||
        n_committed_rows <= 0 || stride <= 0)
        return 0;
    const int K = std::min<int>((int) gates.size(), stride);
    int updated = 0;
    for (int j = 0; j < n_committed_rows; ++j) {
        for (int k = 0; k < K; ++k) {
            const float sc = row_scores[(size_t)(j * stride + k)];
            if (!std::isfinite(sc)) continue; /* phase-ineligible row => no state advance */
            const CastTokenGateConfig& g = gates[(size_t) k];
            float* st = pid_state + (size_t)((card * stride + k) * 2);
            if (g.soft_ramp) {
                float e_t = 0.0f;
                if (g.tau_hi > g.threshold) {
                    const float t = (sc - g.threshold) / (g.tau_hi - g.threshold);
                    e_t = t < 0.0f ? 0.0f : (t > 1.0f ? 1.0f : t);
                } else {
                    e_t = (sc >= g.threshold) ? 1.0f : 0.0f;
                }
                const bool pid_on = (g.ki != 0.0f || g.kd != 0.0f || g.gamma != 0.0f);
                if (!pid_on) {
                    if (pid_last_u) pid_last_u[(size_t)(card * stride + k)] = e_t * g.scale;
                    st[0] = 0.0f;
                    st[1] = e_t;
                } else {
                    const float u_raw = g.kp * e_t + g.ki * st[0] + g.kd * (e_t - st[1]);
                    float I_next = g.gamma * st[0] + e_t;
                    if (I_next < 0.0f) I_next = 0.0f;
                    if (I_next > g.i_max) I_next = g.i_max;
                    if (pid_last_u) {
                        float u_c = u_raw < 0.0f ? 0.0f : (u_raw > g.u_max ? g.u_max : u_raw);
                        pid_last_u[(size_t)(card * stride + k)] = u_c * g.scale;
                    }
                    st[0] = I_next;
                    st[1] = e_t;
                }
                ++updated;
                continue;
            }
            const float e = sc - g.threshold;
            float I_next = g.gamma * st[0] + e;
            if (I_next < 0.0f) I_next = 0.0f;
            if (I_next > g.i_max) I_next = g.i_max;
            if (pid_last_u) {
                const float p_term = g.kp * (e > 0.0f ? e : 0.0f);
                const float i_term = g.ki * I_next;
                const float d_err  = e - st[1];
                const float d_term = g.kd * (d_err > 0.0f ? d_err : 0.0f);
                float u = p_term + i_term + d_term;
                if (u < 0.0f) u = 0.0f;
                if (u > g.u_max) u = g.u_max;
                pid_last_u[(size_t)(card * stride + k)] = u;
            }
            st[0] = I_next;
            st[1] = e;
            ++updated;
        }
    }
    return updated;
}

void control_vector_free_cast(CastDevice* cd) {
    if (cd && cd->base) {
        rad_dev_free(cd->base, RAD_MEM_DEVICE);
        *cd = CastDevice{};
    }
}

const float* control_vector_upload(const ControlVector& cv, int rank) {
    if (!cv.loaded()) return nullptr;
    const int64_t bytes = (int64_t) cv.dir.size() * 4;
    void* d = rad_dev_alloc(bytes, RAD_MEM_DEVICE);
    if (!d) {
        RAD_ERR("control vector: rank %d: could not allocate %.2f MiB on the card for the "
                "directions", rank, (double) bytes / (1024.0 * 1024.0));
        return nullptr;
    }
    RadStream s = nullptr;
    if (rad_stream_create(&s, 0) < 0) {
        rad_dev_free(d, RAD_MEM_DEVICE);
        return nullptr;
    }
    const int rc = rad_memcpy_async(d, cv.dir.data(), bytes, s);
    rad_stream_sync(s);
    rad_stream_destroy(s);
    if (rc < 0) {
        RAD_ERR("control vector: rank %d: uploading the directions failed: %s", rank,
                rad_dev_last_error());
        rad_dev_free(d, RAD_MEM_DEVICE);
        return nullptr;
    }
    return (const float*) d;
}

uint64_t control_vector_salt(const ControlVector& cv) {
    if (!cv.loaded()) return 0;
    if (cv.mode == CvecMode::Cast && cv.cast_salt) return cv.cast_salt;
    uint64_t h = hash_table(cv);
    if (cv.mode == CvecMode::Add) h = fnv("add", 3, h);
    return h | 1ull;
}

uint64_t control_vector_combine_salt(uint64_t first, uint64_t second) {
    if (second == 0) return first;
    uint64_t h = fnv(&first, sizeof(first));
    h = fnv(&second, sizeof(second), h);
    h = fnv("stack2", 6, h);
    return h | 1ull;
}

int control_vector_check_kernels(const Program& p, std::string* why, uint64_t required) {
    for (size_t i = 1; i < p.ops.size(); ++i) {
        const OpInfo& oi = p.ops[i];
        if (oi.op != "hc_project") continue;
        for (const Band& b : oi.bands)
            for (const Resolved& r : b.dom) {
                if (!r.row || !r.row->info ||
                    (r.row->info->capabilities & required) == required)
                    continue;
                if (why) {
                    const uint64_t miss = required & ~r.row->info->capabilities;
                    *why = std::string("kernel '") + r.row->info->name + "' of '" + r.row->plugin +
                           (miss & RAD_KERNEL_CAP_CVEC_ROW_OFFSET
                                ? "' does not take a per-row direction offset, so it would project "
                                  "every slot along slot 0; build the kernel libraries with this "
                                  "engine"
                                : "' does not support additive control-vector steering; build the "
                                  "kernel libraries with this engine");
                }
                return RAD_E_UNSUPPORTED;
            }
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ slots */
std::vector<float> control_vector_base_scales(const ControlVector& cv) {
    std::vector<float> base = cv.scales;
    for (float& b : base)
        b = b == 0.0f ? 1.0f : std::fabs(b);
    if (!base.empty()) base[0] = 0.0f;
    return base;
}

int control_vector_fold(const ControlVector& cv, std::vector<float>* rows, std::string* err,
                        const std::vector<float>* base, int64_t target_streams) {
    const auto fail = [err](const std::string& why) {
        if (err) *err = why;
        return RAD_E_INVAL;
    };
    const int64_t src_streams = cv.dir_streams > 1 ? cv.dir_streams : 1;
    const int64_t dst_streams = target_streams > 0 ? target_streams : src_streams;
    const int64_t src_w = cv.n_embd * src_streams;
    const int64_t dst_w = cv.n_embd * dst_streams;
    if (!cv.loaded() || (int64_t) cv.norms.size() != cv.n_layers ||
        (int64_t) cv.dir.size() != cv.n_layers * src_w ||
        (base && (int64_t) base->size() != cv.n_layers))
        return fail("control vector: no directions to fold");
    if (src_streams != dst_streams && src_streams != 1)
        return fail("control vector: stream count mismatch (" + std::to_string(src_streams) +
                    " vs " + std::to_string(dst_streams) + ")");
    const float strength = cv.user_scale;
    if (cv.mode == CvecMode::Project) {
        if (!(strength > 0.0f) || !std::isfinite(strength))
            return fail("control vector: its scale is not a positive number");
    } else {
        if (strength == 0.0f || !std::isfinite(strength))
            return fail("control vector: its scale must be a finite nonzero number");
    }
    if (cv.first < 1 || cv.last < cv.first || cv.last >= cv.n_layers)
        return fail("control vector: the layer range " + std::to_string(cv.first) + ":" +
                    std::to_string(cv.last) + " is empty or outside layers 1.." +
                    std::to_string(cv.n_layers - 1));
    rows->assign((size_t) (cv.n_layers * dst_w), 0.0f);
    for (int64_t l = cv.first; l <= cv.last; ++l) {
        const float norm = cv.norms[(size_t) l];
        if (norm == 0.0f)
            return fail("control vector: the range includes layer " + std::to_string(l) +
                        ", which has no direction in the file");
        const float b = base ? (*base)[(size_t) l] : 1.0f;
        /* Project appears quadratically (sqrt), add appears linearly (signed). */
        const float g = cv.mode == CvecMode::Add ? (norm * strength) / b
                                                 : std::sqrt((norm * strength) / b);
        if (!std::isfinite(g) || (cv.mode == CvecMode::Project ? !(g > 0.0f) : g == 0.0f))
            return fail("control vector: layer " + std::to_string(l) + "'s scale is out of range");
        if (src_streams == dst_streams) {
            for (int64_t i = 0; i < dst_w; ++i)
                (*rows)[(size_t) (l * dst_w + i)] = cv.dir[(size_t) (l * src_w + i)] * g;
        } else {
            /* Broadcast [n_embd] identically across all dst_streams streams. */
            for (int64_t s = 0; s < dst_streams; ++s)
                for (int64_t i = 0; i < cv.n_embd; ++i)
                    (*rows)[(size_t) (l * dst_w + s * cv.n_embd + i)] =
                        cv.dir[(size_t) (l * cv.n_embd + i)] * g;
        }
    }
    return RAD_OK;
}

bool control_vector_name_ok(const std::string& name) {
    if (name.empty() || name.size() > 64) return false;
    for (const char c : name)
        if (!((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') ||
              c == '.' || c == '_' || c == '-'))
            return false;
    return name != "true" && name != "false" && name != "on" && name != "off";
}

struct CvecSlots::State {
    struct Slot {
        std::string   name;           /* "": free */
        ControlVector cv;             /* the directions kept for a re-tune */
        uint64_t      salt = 0;
        int           refs = 0;
        bool          busy = false;   /* being written */
        bool          failed = false;
    };
    std::mutex              change;   /* one install, re-tune or removal at a time */
    mutable std::mutex      mu;       /* everything below */
    std::condition_variable cv;       /* a slot stopped being busy, or the table closed */
    std::vector<Slot>       slots;
    std::string             arch;
    int64_t                 n_embd = 0, n_layers = 0, n_hc = 1;
    std::vector<float>      base;             /* the table's scale per layer */
    bool                    allow_add = true; /* kernels advertise RAD_KERNEL_CAP_CVEC_ADD */
    bool                    closed = false;

    int find(const std::string& name) const {
        for (size_t i = 0; i < slots.size(); ++i)
            if (!slots[i].name.empty() && slots[i].name == name) return (int) i;
        return -1;
    }

    /* The write of a validated vector into `slot`, which the caller found free to change and holds
     * `change` for. `lk` holds `mu` on entry and exit. */
    int write_slot(std::unique_lock<std::mutex>& lk, int slot, const std::string& name,
                   const ControlVector& next, const std::vector<float>& rows,
                   const std::vector<float>& cond_rec, const CondWriter& write, std::string* err) {
        Slot& x = slots[(size_t) slot];
        const bool fresh = x.name.empty();
        x.name = name;
        x.busy = true;                /* from here a request naming it waits */
        lk.unlock();
        int rc = RAD_E_DEVICE;
        try {
            rc = write(slot, rows, cond_rec, err);
        } catch (const std::exception& e) {
            if (err) *err = std::string("control vector: writing the slot failed: ") + e.what();
        }
        ControlVector keep;
        uint64_t salt = 0;
        if (rc == RAD_OK) {
            keep = next;
            salt = fnv(base.data(), base.size() * sizeof(float),
                       fnv(rows.data(), rows.size() * sizeof(float)));
            if (next.mode == CvecMode::Add) salt = fnv("add", 3, salt);
            if (next.has_condition()) {
                salt = fnv("cond", 4, salt);
                salt = fnv(cond_rec.data(), cond_rec.size() * sizeof(float), salt);
            }
            salt |= 1ull;
        }
        lk.lock();
        x.busy = false;
        if (rc == RAD_OK) {
            x.cv = std::move(keep);
            x.salt = salt;
            x.failed = false;
        } else if (rc == RAD_E_STATE) {
            if (fresh) x = Slot{};    /* nothing was written: as it was */
        } else {
            x.failed = true;
            x.salt = 0;
            RAD_ERR("control vector: slot %d ('%s') could not be written and is unusable until it "
                    "is uploaded again or deleted", slot, name.c_str());
        }
        cv.notify_all();
        return rc;
    }

    /* Why slot `i` may not be changed now, as RAD_E_STATE, else RAD_OK. Under `mu`. */
    int changeable(int i, std::string* err) const {
        const Slot& x = slots[(size_t) i];
        if (closed) {
            if (err) *err = "the engine is stopping";
            return RAD_E_STATE;
        }
        if (x.refs > 0) {
            if (err) *err = "control vector '" + x.name + "' is in use by " +
                            std::to_string(x.refs) + " request" + (x.refs == 1 ? "" : "s") +
                            " (running or queued); retry when they have finished";
            return RAD_E_STATE;
        }
        return RAD_OK;
    }
};

bool CvecSlots::fits(int n, int64_t n_layers, int64_t n_embd, int64_t n_hc) {
    if (n < 1 || n > kCvecMaxSlots || n_layers < 1 || n_embd < 1 || n_hc < 1 || n_hc > 8) return false;
    int64_t width = 0, block = 0, all = 0;
    if (__builtin_mul_overflow(n_embd, n_hc, &width) ||
        __builtin_mul_overflow(n_layers, width, &block) ||
        __builtin_mul_overflow(block, (int64_t) n, &all))
        return false;
    return all <= (int64_t) INT32_MAX - 1;
}

CvecSlots::CvecSlots(int n, const std::string& arch, int64_t n_embd, int64_t n_layers,
                     std::vector<float> base_scales, bool allow_add, int64_t n_hc)
    : s_(std::make_shared<State>()) {
    const int64_t hc = n_hc > 1 ? n_hc : 1;
    s_->slots.resize(fits(n, n_layers, n_embd, hc) ? (size_t) n : 0);
    s_->arch = arch;
    s_->n_embd = n_embd;
    s_->n_layers = n_layers;
    s_->n_hc = hc;
    s_->allow_add = allow_add;
    if (base_scales.empty() && !s_->slots.empty()) {
        base_scales.assign((size_t) n_layers, 1.0f);
        base_scales[0] = 0.0f;
    }
    s_->base = std::move(base_scales);
}

int     CvecSlots::size() const { return (int) s_->slots.size(); }
int64_t CvecSlots::block_elems() const { return s_->n_layers * s_->n_embd * s_->n_hc; }
int64_t CvecSlots::n_embd() const { return s_->n_embd; }
int64_t CvecSlots::n_layers() const { return s_->n_layers; }
int64_t CvecSlots::n_hc() const { return s_->n_hc; }
const std::string& CvecSlots::arch() const { return s_->arch; }
void CvecSlots::set_allow_add(bool ok) {
    std::lock_guard<std::mutex> lk(s_->mu);
    s_->allow_add = ok;
}
bool CvecSlots::allow_add() const {
    std::lock_guard<std::mutex> lk(s_->mu);
    return s_->allow_add;
}

int CvecSlots::seed(const std::string& name, const ControlVector& cv, std::string* err) {
    return install(name, cv, [](int, const std::vector<float>&, std::string*) { return RAD_OK; },
                   err);
}

int CvecSlots::acquire(const std::string& name, Lease* out, std::string* err,
                       std::chrono::milliseconds wait) {
    *out = Lease{};
    const auto until = std::chrono::steady_clock::now() + wait;
    std::shared_ptr<State> s = s_;
    int slot = -1;
    uint64_t salt = 0;
    CvecMode mode = CvecMode::Project;
    int cond_layer = -1;
    {
        std::unique_lock<std::mutex> lk(s->mu);
        for (;;) {
            if (s->closed) {
                if (err) *err = "the engine is stopping";
                return RAD_E_STATE;
            }
            slot = s->find(name);
            if (slot < 0) {
                if (err) *err = "no control vector named '" + name + "' is loaded";
                return RAD_E_NOTFOUND;
            }
            const State::Slot& x = s->slots[(size_t) slot];
            if (!x.busy) {
                if (x.failed) {
                    if (err) *err = "control vector '" + name + "' is unusable: its last upload "
                                    "failed; upload it again";
                    return RAD_E_STATE;
                }
                break;
            }
            if (std::chrono::steady_clock::now() >= until) {
                if (err) *err = "control vector '" + name + "' is being changed; retry";
                return RAD_E_STATE;
            }
            s->cv.wait_until(lk, until);
        }
        State::Slot& x = s->slots[(size_t) slot];
        ++x.refs;
        salt = x.salt;
        mode = x.cv.mode;
        cond_layer = x.cv.has_condition() ? x.cv.condition_layer : -1;
    }
    out->slot = slot;
    out->offset = (int32_t) ((int64_t) slot * block_elems());
    out->salt = salt;
    out->mode = mode;
    out->condition_layer = cond_layer;
    /* Made outside the lock: the deleter takes it, and runs at once if the allocation fails. The
     * pointer is not null, so that a held claim tests true (Scheduler::add_locked asks). */
    out->hold = std::shared_ptr<void>(s.get(), [s, slot](void*) {
        std::lock_guard<std::mutex> lk(s->mu);
        --s->slots[(size_t) slot].refs;
    });
    return RAD_OK;
}

int CvecSlots::install(const std::string& name, const ControlVector& cv, const Writer& write,
                       std::string* err) {
    return install_cond(name, cv,
                        [&write](int slot, const std::vector<float>& rows,
                                 const std::vector<float>&, std::string* e) {
                            return write(slot, rows, e);
                        },
                        err);
}

int CvecSlots::install_cond(const std::string& name, const ControlVector& cv,
                            const CondWriter& write, std::string* err) {
    if (!control_vector_name_ok(name)) {
        if (err) *err = kCvecNameRule;
        return RAD_E_INVAL;
    }
    if (cv.n_embd != s_->n_embd || cv.n_layers != s_->n_layers) {
        if (err) *err = "control vector: its shape is not this model's";
        return RAD_E_INVAL;
    }
    if (cv.mode == CvecMode::Add && !allow_add()) {
        if (err) *err = "additive control-vector steering is not supported by the loaded kernel "
                        "libraries; rebuild the kernel plugins with this engine";
        return RAD_E_UNSUPPORTED;
    }
    std::vector<float> rows;
    if (const int rc = control_vector_fold(cv, &rows, err, &s_->base, s_->n_hc); rc != RAD_OK) return rc;
    std::vector<float> cond_rec;
    cond_proj_pack_slot(cv, s_->n_embd, &cond_rec);
    std::lock_guard<std::mutex> one(s_->change);
    std::unique_lock<std::mutex> lk(s_->mu);
    int slot = s_->find(name);
    if (slot < 0) {
        for (size_t i = 0; i < s_->slots.size() && slot < 0; ++i)
            if (s_->slots[i].name.empty()) slot = (int) i;
        if (slot < 0) {
            if (err) *err = "all " + std::to_string(s_->slots.size()) + " control-vector slots "
                            "are taken (--control-vector-slots); delete one or replace one by name";
            return RAD_E_FULL;
        }
    }
    if (const int rc = s_->changeable(slot, err); rc != RAD_OK) return rc;
    return s_->write_slot(lk, slot, name, cv, rows, cond_rec, write, err);
}

int CvecSlots::retune(const std::string& name, const CvecTune& tune, const Writer& write,
                      std::string* err) {
    return retune_cond(name, tune,
                       [&write](int slot, const std::vector<float>& rows,
                                const std::vector<float>&, std::string* e) {
                           return write(slot, rows, e);
                       },
                       err);
}

int CvecSlots::retune_cond(const std::string& name, const CvecTune& tune, const CondWriter& write,
                           std::string* err) {
    std::lock_guard<std::mutex> one(s_->change);
    std::unique_lock<std::mutex> lk(s_->mu);
    const int slot = s_->find(name);
    if (slot < 0) {
        if (err) *err = "no control vector named '" + name + "' is loaded";
        return RAD_E_NOTFOUND;
    }
    if (const int rc = s_->changeable(slot, err); rc != RAD_OK) return rc;
    if (s_->slots[(size_t) slot].failed) {
        if (err) *err = "control vector '" + name + "' is unusable: its last upload failed; "
                        "upload it again";
        return RAD_E_STATE;
    }
    ControlVector next = s_->slots[(size_t) slot].cv;
    if (tune.first) next.first = *tune.first;
    if (tune.last) next.last = *tune.last;
    if (tune.mode) next.mode = *tune.mode;
    if (tune.strength) next.user_scale = *tune.strength;
    if (tune.condition_layer) next.condition_layer = *tune.condition_layer;
    if (tune.condition_threshold) next.condition_threshold = *tune.condition_threshold;
    if (tune.condition_invert) next.condition_invert = *tune.condition_invert;
    if (next.mode == CvecMode::Add && !s_->allow_add) {
        if (err) *err = "additive control-vector steering is not supported by the loaded kernel "
                        "libraries; rebuild the kernel plugins with this engine";
        return RAD_E_UNSUPPORTED;
    }
    if (tune.strength) {
        const float s = *tune.strength;
        const bool ok = next.mode == CvecMode::Add
                            ? (s != 0.0f && std::isfinite(s) && std::fabs(s) <= kCvecMaxStrength)
                            : (s > 0.0f && std::isfinite(s) && s <= kCvecMaxStrength);
        if (!ok) {
            if (err) *err = "control vector '" + name + "': " + strength_rule(next.mode);
            return RAD_E_INVAL;
        }
    }
    if (next.condition_layer >= 0) {
        if (next.mode != CvecMode::Project) {
            if (err) *err = "control vector '" + name + "': conditional gating requires mode 'project'";
            return RAD_E_INVAL;
        }
        if (next.condition_layer < 1 || next.condition_layer >= next.n_layers) {
            if (err) *err = "control vector '" + name + "': condition_layer out of range";
            return RAD_E_INVAL;
        }
        if (!std::isfinite(next.condition_threshold) ||
            next.condition_threshold < -1.0f || next.condition_threshold > 1.0f) {
            if (err) *err = "control vector '" + name + "': condition_threshold must be in [-1.0, 1.0]";
            return RAD_E_INVAL;
        }
        if (!next.condition_custom_w || (int64_t) next.condition_w.size() != next.n_embd) {
            if (next.norms[(size_t) next.condition_layer] == 0.0f) {
                if (err) *err = "control vector '" + name + "': layer " +
                                std::to_string(next.condition_layer) + " has no direction";
                return RAD_E_INVAL;
            }
            const int64_t streams = next.dir_streams > 1 ? next.dir_streams : 1;
            const int64_t dw = next.dir_width();
            const float* row = next.dir.data() + (size_t) (next.condition_layer * dw);
            std::vector<float> cw((size_t) next.n_embd, 0.0f);
            double nn = 0.0;
            const double inv_s = 1.0 / (double) streams;
            for (int64_t j = 0; j < next.n_embd; ++j) {
                double acc = 0.0;
                for (int64_t s = 0; s < streams; ++s) acc += (double) row[s * next.n_embd + j];
                const double v = acc * inv_s;
                cw[(size_t) j] = (float) v;
                nn += v * v;
            }
            const double norm = std::sqrt(nn);
            if (!(norm > 0.0) || !std::isfinite(norm)) {
                if (err) *err = "control vector '" + name + "': condition direction has zero norm";
                return RAD_E_INVAL;
            }
            const float inv_n = (float) (1.0 / norm);
            for (int64_t j = 0; j < next.n_embd; ++j) cw[(size_t) j] *= inv_n;
            next.condition_w = std::move(cw);
            if (!next.condition_has_mu) next.condition_mu.assign((size_t) next.n_embd, 0.0f);
        }
    } else if (next.condition_layer < -1) {
        if (err) *err = "control vector '" + name + "': condition_layer must be -1 or a valid layer";
        return RAD_E_INVAL;
    }
    std::vector<float> rows;
    if (const int rc = control_vector_fold(next, &rows, err, &s_->base, s_->n_hc); rc != RAD_OK) return rc;
    for (int64_t l = 0; l < next.n_layers; ++l)
        next.scales[(size_t) l] = (l >= next.first && l <= next.last)
                                      ? next.norms[(size_t) l] * next.user_scale : 0.0f;
    std::vector<float> cond_rec;
    cond_proj_pack_slot(next, s_->n_embd, &cond_rec);
    return s_->write_slot(lk, slot, name, next, rows, cond_rec, write, err);
}

bool CvecSlots::slot_cond_meta(int slot, std::string* name, int* layer, float* tau,
                               bool* invert) const {
    std::lock_guard<std::mutex> lk(s_->mu);
    if (slot < 0 || (size_t) slot >= s_->slots.size()) return false;
    const State::Slot& x = s_->slots[(size_t) slot];
    if (x.name.empty() || x.failed || !x.cv.has_condition()) return false;
    if (name) *name = x.name;
    if (layer) *layer = x.cv.condition_layer;
    if (tau) *tau = x.cv.condition_threshold;
    if (invert) *invert = x.cv.condition_invert;
    return true;
}

int CvecSlots::enable_default(std::atomic<bool>* flag, std::string* err) {
    std::lock_guard<std::mutex> lk(s_->mu);
    const int i = s_->find(kCvecDefaultSlot);
    const char* why = s_->closed                      ? "the engine is stopping"
                      : i < 0                         ? "the default control-vector slot is empty; "
                                                        "upload a vector named 'default' first"
                      : s_->slots[(size_t) i].busy    ? "the default control-vector slot is being "
                                                        "changed; retry"
                      : s_->slots[(size_t) i].failed  ? "the last upload of the default "
                                                        "control-vector slot failed; upload it again"
                                                      : nullptr;
    if (why) {
        if (err) *err = why;
        return RAD_E_STATE;
    }
    flag->store(true);
    return RAD_OK;
}

int CvecSlots::remove(const std::string& name, std::string* err,
                      const std::atomic<bool>* default_on) {
    std::lock_guard<std::mutex> one(s_->change);
    std::lock_guard<std::mutex> lk(s_->mu);
    const int slot = s_->find(name);
    if (slot < 0) {
        if (err) *err = "no control vector named '" + name + "' is loaded";
        return RAD_E_NOTFOUND;
    }
    if (const int rc = s_->changeable(slot, err); rc != RAD_OK) return rc;
    /* Under the mutex enable_default holds, so the default is never on with its slot deleted. */
    if (name == kCvecDefaultSlot && default_on && default_on->load()) {
        if (err) *err = "control vector '" + name + "' serves the runtime default, which is on; "
                        "turn it off (POST /admin/control-vector {\"enabled\": false}) before "
                        "deleting it";
        return RAD_E_STATE;
    }
    s_->slots[(size_t) slot] = State::Slot{};
    s_->cv.notify_all();
    return RAD_OK;
}

bool CvecSlots::has(const std::string& name) const {
    std::lock_guard<std::mutex> lk(s_->mu);
    return s_->find(name) >= 0;
}

int CvecSlots::in_use(const std::string& name) const {
    std::lock_guard<std::mutex> lk(s_->mu);
    const int i = s_->find(name);
    return i < 0 ? 0 : s_->slots[(size_t) i].refs;
}

bool CvecSlots::info(const std::string& name, int* first, int* last, float* strength,
                     std::string* source, CvecMode* mode) const {
    std::lock_guard<std::mutex> lk(s_->mu);
    const int i = s_->find(name);
    if (i < 0 || s_->slots[(size_t) i].failed || !s_->slots[(size_t) i].cv.loaded()) return false;
    const ControlVector& cv = s_->slots[(size_t) i].cv;
    *first = cv.first;
    *last = cv.last;
    *strength = cv.user_scale;
    *source = cv.path;
    if (mode) *mode = cv.mode;
    return true;
}

std::string CvecSlots::json() const {
    std::lock_guard<std::mutex> lk(s_->mu);
    Json o;
    o["slots"] = (int) s_->slots.size();
    o["default_name"] = kCvecDefaultSlot;
    Json list = Json::array();
    for (size_t i = 0; i < s_->slots.size(); ++i) {
        const State::Slot& x = s_->slots[i];
        if (x.name.empty()) continue;
        Json e;
        e["slot"] = (int) i;
        e["name"] = x.name;
        e["state"] = x.busy ? "changing" : x.failed ? "failed" : "ready";
        e["in_use"] = x.refs;
        if (x.cv.loaded() && !x.failed) {
            e["mode"] = control_vector_mode_name(x.cv.mode);
            e["first"] = x.cv.first;
            e["last"] = x.cv.last;
            e["strength"] = x.cv.user_scale;
            e["directions"] = x.cv.n_dirs;
            e["source"] = x.cv.path;
            e["salt"] = fmt("%016llx", (unsigned long long) x.salt);
            if (x.cv.has_condition()) {
                e["condition_layer"] = x.cv.condition_layer;
                e["condition_threshold"] = x.cv.condition_threshold;
                e["condition_invert"] = x.cv.condition_invert;
            }
        }
        list.push_back(std::move(e));
    }
    o["vectors"] = std::move(list);
    return o.dump();
}

void CvecSlots::close() {
    std::lock_guard<std::mutex> lk(s_->mu);
    s_->closed = true;
    s_->cv.notify_all();
}

}  /* namespace rad */
