/* cvec.h -- control vectors: one GGUF direction per layer, projected out of the residual stream.
 *
 * The format is llama.cpp's `controlvector` GGUF: `direction.<l>` tensors of f32, n_embd wide. The
 * operation is llama.cpp's `--cvec-mode project`
 *
 *     h <- h - s_l (h . v_l) v_l          v_l = d_l / |d_l|,  s_l = |d_l| * package scale
 *
 * applied by an architecture plugin that declares RadArchProbe::control_vector_ok (qwen4exp_fp8
 * issues `hc_project` on every stream of its gated residual). The layer range and scale come from
 * the package's JSON beside the file; without one, every direction the file carries steers at
 * scale 1.
 *
 * The vector shipped in data/vectors/ is a refusal-direction projection for Qwen3.8-Flash-Next:
 * with it on, the model declines far fewer requests. It is loaded only with --control-vector, and
 * each request can name its own choice.
 *
 * With --control-vector-slots N the deployment holds N directions tables on each card instead of
 * one, filled and replaced while it serves (CvecSlots below), and a request names the slot it
 * wants. Without the flag nothing here but the loader runs.
 *
 * A file is refused unless
 *
 *   - `general.architecture` is `controlvector`,
 *   - `controlvector.model_hint`, when present, is this model's architecture id,
 *   - every tensor is `direction.<l>`, F32, one dimension, exactly the model's `n_embd`, and
 *     1 <= l < the model's layer count (an upload's `<l>` written in plain decimal),
 *   - every direction has a finite, nonzero length,
 *   - the layer range lies inside the model and every layer in it has a direction.
 */
#pragma once
#include "rad_internal.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

namespace rad {

/* The largest vector file an admin upload may be, and the largest strength an upload or a re-tune
 * may state (a file the deployment found at startup keeps its own). The published vector is under
 * half a MiB; a strength past a handful destroys the model. */
inline constexpr int64_t kCvecUploadMaxBytes = 32ll << 20;
inline constexpr float   kCvecMaxStrength    = 16.0f;
inline constexpr int     kCvecMaxSlots       = 64;
/* Maximum number of control-vector slots stacked on a single request. */
inline constexpr int     kCvecMaxStack       = 3;
inline constexpr int     kCastMaxSeqSlots    = 256;
inline constexpr int     kCastPerTokCap      = 4096;
inline constexpr int     kCastMaxRoutes      = 16;
inline constexpr int     kCastMaxExperts     = 16;
inline constexpr int     kCastMaxTokenGates  = 4;
inline constexpr int     kCastMaxOodRank     = 128;

/* Conditional projection (Lee et al. 2024 CAST-style gating on any mode="project" slot).
 * Tail arena appended inside `cv->dir` past `cond_n_slots * n_layers * dir_w` floats (zero ABI
 * change to RadControlVector; `cond_n_slots` is encoded in bits 32..47 of `cast_max_slots`, and
 * `router_full_stream` in bit 48).
 * Per-slot descriptor layout (`cond_proj_slot_stride(n_embd)` floats, 64B aligned):
 *   [0] = condition_layer (i32 bits; -1 = unconditional)
 *   [1] = condition_threshold (f32 tau in [-1, 1])
 *   [2] = condition_invert (i32 bits; 0 = cos >= tau, 1 = cos <= tau)
 *   [3] = condition_has_mu (i32 bits; 0 or 1)
 *   [4..15] = reserved (0)
 *   [16 .. 16 + n_embd - 1] = c_hat[n_embd] (unit-normalized f32)
 *   [16 + n_embd .. 16 + 2*n_embd - 1] = mu[n_embd] (f32; zeros when has_mu == 0)
 * Followed immediately by `cond_state` (`2 * 256 * cond_n_slots` floats):
 *   [0 .. 256 * cond_n_slots - 1]                  = int32_t active[card * cond_n_slots + slot]
 *   [256 * cond_n_slots .. 2 * 256 * cond_n_slots] = float   score [card * cond_n_slots + slot] */
inline constexpr int     kCondProjMaxSeqSlots = 256;
inline constexpr int64_t kCondProjHeaderElems = 16;

inline int64_t cond_proj_align16(int64_t x) { return (x + 15ll) & ~15ll; }
inline int64_t cond_proj_slot_stride(int64_t n_embd) {
    return cond_proj_align16(kCondProjHeaderElems + 2 * n_embd);
}
inline int64_t cond_proj_dir_elems(int n_slots, int64_t n_layers, int64_t dir_w) {
    return cond_proj_align16((int64_t) n_slots * n_layers * dir_w);
}
inline int64_t cond_proj_tbl_elems(int n_slots, int64_t n_embd) {
    return (int64_t) n_slots * cond_proj_slot_stride(n_embd);
}
inline int64_t cond_proj_state_elems(int n_slots) {
    return 2ll * kCondProjMaxSeqSlots * (int64_t) n_slots;
}
inline int64_t cond_proj_total_elems(int n_slots, int64_t n_layers, int64_t dir_w, int64_t n_embd) {
    return cond_proj_dir_elems(n_slots, n_layers, dir_w) +
           cond_proj_tbl_elems(n_slots, n_embd) +
           cond_proj_align16(cond_proj_state_elems(n_slots));
}

/* CAST v3+ inject_mode values (0 = default legacy additive, 0% overhead). */
enum : int32_t {
    kCastInjectAdditive              = 0,
    kCastInjectNormPreserving        = 1,
    kCastInjectClampedNormPreserving = 2,
    kCastInjectClampedNormCos        = 3,
};

/* CAST v3+ OOD basis rank encoding into cast_flags bits 29..31 (0 = off; zero-padded up to bucket). */
inline uint32_t cast_ood_rank_to_code(int rank) {
    if (rank <= 0)   return 0u;
    if (rank <= 4)   return 1u;
    if (rank <= 8)   return 2u;
    if (rank <= 16)  return 3u;
    if (rank <= 32)  return 4u;
    if (rank <= 48)  return 5u;
    if (rank <= 64)  return 6u;
    return 7u;
}

inline int cast_ood_code_to_rank(uint32_t code) {
    static constexpr int kTbl[8] = { 0, 4, 8, 16, 32, 48, 64, 128 };
    return kTbl[code & 7u];
}

/* Fixed 64-byte-aligned byte offsets past `cast_seq_route` inside `CastDevice::base`
 * (zero ABI change to RadControlVector). */
inline constexpr int64_t kCastSeqRouteBytes    = (int64_t)(kCastMaxSeqSlots + kCastPerTokCap) * 4; /* 17408 (64B aligned) */
inline constexpr int64_t kCastOodDistOffBytes  = kCastSeqRouteBytes;                               /* +1024 B ([256] f32) */
inline constexpr int64_t kCastOodDistBytes     = (int64_t)kCastMaxSeqSlots * 4;                    /* 1024 */
inline constexpr int64_t kCastGateStateOffBytes  = kCastOodDistOffBytes + kCastOodDistBytes;       /* +8192 B ([256, 4, 2] f32) */
inline constexpr int64_t kCastGateStateBytes     = (int64_t)kCastMaxSeqSlots * kCastMaxTokenGates * 2 * 4;
inline constexpr int64_t kCastGateScoresOffBytes = kCastGateStateOffBytes + kCastGateStateBytes;   /* +65536 B ([4096, 4] f32) */
inline constexpr int64_t kCastGateScoresBytes    = (int64_t)kCastPerTokCap * kCastMaxTokenGates * 4;
inline constexpr int64_t kCastGateUOffBytes      = kCastGateScoresOffBytes + kCastGateScoresBytes; /* +65536 B ([4096, 4] f32) */
inline constexpr int64_t kCastGateUBytes         = (int64_t)kCastPerTokCap * kCastMaxTokenGates * 4;
inline constexpr int64_t kCastGateTblOffBytes    = kCastGateUOffBytes + kCastGateUBytes;           /* header(16) + cfg(64) + mu(n) + W(4*n) */
inline constexpr int64_t kCastGateTblHeaderElems = 16 + kCastMaxTokenGates * 16;                   /* 80 floats */

/* Commit-only Leaky-PID or soft-ramp token gate configuration (K <= 4). */
struct CastTokenGateConfig {
    float    kp          = 0.0f;
    float    ki          = 0.0f;
    float    kd          = 0.0f;
    float    gamma       = 0.9f;
    float    i_max       = 4.0f;
    float    u_max       = 2.0f;
    float    threshold   = 0.0f;
    float    bias        = 0.0f;
    uint32_t phase_mask  = 0x7Cu; /* bits 2..6 (think_early, think_late, output, prefill_out, reroute); bit 7 (0x80) = require post_tool */
    int32_t  expert_idx  = -1;    /* expert index in cast_dir [0..cast_n_experts-1] */
    int32_t  inject_mode = kCastInjectAdditive;
    float    target_proj = 0.0f;
    /* Soft-ramp token gate mode (tau_lo..tau_hi, sign, scale; soft_ramp == false preserves legacy PID). */
    bool     soft_ramp   = false;
    float    tau_hi      = 0.0f;
    float    sign        = 1.0f;
    float    scale       = 1.0f;
};
/* The slot a request that says `true`, the runtime default and --control-vector-variant use. */
inline constexpr const char* kCvecDefaultSlot = "default";
/* Reserved slot alias for sequence-latched CAST auto-routing. */
inline constexpr const char* kCvecAutoSlot    = "auto";
/* How long a request waits for the slot it names to finish being written. */
inline constexpr std::chrono::milliseconds kCvecBusyWait{2000};

/* How a control vector modifies each residual stream:
 *   Project: h <- h - s_l (h . v_l) v_l   (directional ablation; strength > 0)
 *   Add:     h <- h + s_l v_l             (additive steering; strength != 0, sign steers toward/away)
 *   Cast:    L_r ridge probe -> seq-latched route -> phase-gated additive expert */
enum class CvecMode : uint8_t { Project = 0, Add = 1, Cast = 2 };

const char* control_vector_mode_name(CvecMode m);
bool        control_vector_mode_parse(const std::string& s, CvecMode* out);

/* A caller's own layer range, strength, mode, and optional conditional projection settings, each
 * in place of the package JSON's where given. */
struct CvecTune {
    std::optional<int>      first, last;
    std::optional<float>    strength;
    std::optional<CvecMode> mode;
    std::optional<int>      condition_layer;      /* -1 = unconditional; 1..n_layers-1 = conditional */
    std::optional<float>    condition_threshold;  /* cosine threshold tau in [-1.0, 1.0] */
    std::optional<bool>     condition_invert;     /* false => cos >= tau; true => cos <= tau */
    bool empty() const {
        return !first && !last && !strength && !mode &&
               !condition_layer && !condition_threshold && !condition_invert;
    }
};

/* Stage-2 Zero-KV `</think>` sampler logit-bias exit (100% opt-in; default disabled = 0 overhead).
 * Operates purely on sampler logits while `in_think && t_think >= min_think_tokens` using committed
 * Leaky-PID `u` and/or a token safety ceiling (`max_think_tokens`), never mutating residual hidden
 * states or KV cache and never overriding `-inf` grammar masks. */
struct CastThinkExitConfig {
    bool    enabled           = false;
    int32_t think_close_token = -1;     /* < 0 => auto-infer from reasoning.close / tokenizer */
    int32_t min_think_tokens  = 2048;   /* hard floor: NEVER fires while t_think < min_think_tokens */
    int32_t pid_gate_index    = 0;      /* 0..kCastMaxTokenGates-1, or -1 to disable PID trigger */
    float   pid_threshold     = 0.15f;  /* minimum committed PID `u` to trigger soft ramp */
    float   pid_full          = 1.0f;   /* PID `u` where ramp reaches bias_max (> pid_threshold) */
    int32_t max_think_tokens      = 0;      /* optional absolute ceiling (0 = disabled); ramps at t_think >= max */
    int32_t reserve_output_tokens = 0;      /* optional adaptive ceiling relative to request max_tokens (0 = disabled) */
    int32_t ramp_tokens           = 256;    /* linear ramp width for smooth paragraph-boundary exit (>= 1) */
    float   bias_start            = 2.0f;   /* starting additive logit boost when triggered */
    float   bias_max              = 15.0f;  /* maximum additive logit boost at full progress */

    void sanitize() {
        if (min_think_tokens < 0) min_think_tokens = 0;
        if (pid_gate_index < -1 || pid_gate_index >= kCastMaxTokenGates) pid_gate_index = -1;
        if (!std::isfinite(pid_threshold) || pid_threshold < 0.0f) pid_threshold = 0.0f;
        if (!std::isfinite(pid_full) || pid_full <= pid_threshold) pid_full = pid_threshold + 1.0f;
        if (max_think_tokens < 0) max_think_tokens = 0;
        if (reserve_output_tokens < 0) reserve_output_tokens = 0;
        if (ramp_tokens < 1) ramp_tokens = 1;
        if (!std::isfinite(bias_start) || bias_start < 0.0f) bias_start = 0.0f;
        if (!std::isfinite(bias_max) || bias_max < bias_start) bias_max = bias_start;
    }
};

/* What a loaded vector keeps on the host, before it is uploaded per rank. `dir` is
 * [n_layers * n_embd] f32, unit rows, row 0 unused (the format has no direction for layer 0);
 * `scales[l]` is |d_l| * user scale, or 0 where the layer is outside the loaded range. */
class Program;

struct ControlVector {
    std::vector<float> dir;
    std::vector<float> scales;
    std::vector<float> norms;         /* |d_l| for every direction carried, 0 where none */
    int64_t n_embd = 0;
    int64_t n_layers = 0;
    int64_t n_dirs = 0;               /* directions the file carried (47 for the published one) */
    int64_t dir_streams = 1;          /* 1 = broadcast [n_embd], >1 = per-stream [hc * n_embd] */
    int     first = -1, last = -1;    /* inclusive layer range */
    float   user_scale = 1.0f;
    CvecMode mode = CvecMode::Project;
    std::string path;

    /* Conditional projection (mode == CvecMode::Project; condition_layer < 0 => unconditional). */
    int                condition_layer     = -1;
    float              condition_threshold = 0.0f;
    bool               condition_invert    = false;
    bool               condition_has_mu    = false;
    bool               condition_custom_w  = false; /* true if explicit condition.w tensor was in GGUF */
    std::vector<float> condition_w;                 /* [n_embd] f32 unit-normalized probe direction */
    std::vector<float> condition_mu;                /* [n_embd] f32 optional mean (zeros if !has_mu) */
    int                cond_n_slots        = 0;     /* >0 when dir carries the conditional tail arena */

    /* CAST auto-routing package (populated when mode == CvecMode::Cast, or attached alongside slots). */
    bool                     cast_loaded = false;
    int                      cast_router_layer = -1;
    int                      cast_n_routes = 0;
    int                      cast_n_experts = 0;
    int64_t                  cast_dir_streams = 1;    /* 1 = broadcast [n_embd], >1 = per-stream [hc * n_embd] */
    int64_t                  cast_router_streams = 1; /* 1 = stream-mean [n_embd], >1 = full-stream [hc * n_embd] */
    bool                     cast_router_full_stream = false; /* true when router operates on full hc * n_embd state */
    int                      cast_first = -1, cast_last = -1;
    int64_t                  cast_think_after = 24;
    int64_t                  cast_think_ramp_start = 24;
    int64_t                  cast_think_ramp_end = 24;
    float                    cast_prefill_out_boost = 1.0f;
    int32_t                  cast_prefill_suffix_k = 0;
    bool                     cast_reroute_on_think_close = false;
    bool                     cast_per_token_route = false;
    float                    cast_min_margin = 0.0f;
    float                    cast_soft_margin = 0.0f;
    float                    cast_top2_min_score = 0.0f;
    std::vector<std::string> cast_route_names;
    std::vector<std::string> cast_expert_names;
    std::vector<float>       cast_router_data;  /* [(1 + n_routes) * cast_router_width() + 2 * n_routes (+ 1 + ood_rank * cast_router_width())] f32 */
    std::vector<float>       cast_dir_data;     /* [n_layers * n_experts * cast_dir_width()] f32 (pre-scaled) */
    std::vector<int32_t>     cast_rmap;         /* [n_routes * 3 (+ n_experts + n_layers * n_experts * cast_dir_streams when steer_geom)] i32 */
    uint64_t                 cast_salt = 0;

    /* CAST v3+ extensions (all zero/empty on v1/v2 packages -> bit-exact backward compatibility). */
    bool                             cast_has_steer_geom = false; /* true if any expert uses inject_mode != 0 */
    std::vector<int32_t>             cast_expert_inject_mode;     /* [n_experts], 0=additive, 1=norm_preserving, 2=clamped_norm_preserving */
    std::vector<float>               cast_target_proj;            /* [n_layers * n_experts * cast_dir_streams] f32 */
    int                              cast_ood_rank = 0;           /* padded bucket rank in {0,4,8,16,32,48,64,128} */
    int                              cast_ood_raw_rank = 0;       /* original tensor rank R */
    float                            cast_ood_max_dist = 0.0f;    /* tau_ood > 0 enables OOD abstention */
    int                              cast_ood_whiten_mode = 0;    /* 0=none, 1=diag_inv_std, 2=diag_mahalanobis */
    int32_t                          cast_post_tool_token = -1;   /* optional token id marking post-<tool_response> turns */
    int                              cast_gate_layer = -1;        /* < 0 => same as cast_router_layer */
    bool                             cast_gate_full_stream = false; /* true when gate probes operate on hc * n_embd */
    bool                             cast_gate_per_gate_mu = false; /* true when gate_tbl stores K distinct mu vectors */
    std::vector<CastTokenGateConfig> cast_gates;                  /* K <= 4 commit-only Leaky-PID or soft-ramp token gates */
    std::vector<float>               cast_gate_tbl;               /* [80 + (per_gate_mu ? 2*stride : 1+stride) * gw] f32 */
    CastThinkExitConfig              cast_think_exit;             /* Stage-2 zero-KV </think> sampler exit (default off) */
    std::map<std::string, CastThinkExitConfig> cast_think_exit_by_effort; /* optional low/medium/high/xhigh overrides */
    std::vector<int>                 cast_ttc_route_n;            /* optional per-route TTC branch counts [n_routes], each 1..16 */

    bool loaded() const { return n_layers > 0 && n_embd > 0; }
    bool has_condition() const {
        return mode == CvecMode::Project && condition_layer >= 1 &&
               (int64_t) condition_w.size() == n_embd;
    }
    bool has_cast() const { return cast_loaded && cast_n_routes > 0 && cast_n_experts > 0; }
    bool has_cast_ood() const {
        return has_cast() && (cast_ood_rank > 0 || cast_ood_whiten_mode > 0);
    }
    bool has_cast_gates() const { return has_cast() && !cast_gates.empty() && !cast_gate_tbl.empty(); }
    bool has_cast_ttc_route_n() const { return has_cast() && !cast_ttc_route_n.empty(); }
    bool has_think_exit() const {
        if (!has_cast()) return false;
        if (cast_think_exit.enabled) return true;
        for (const auto& kv : cast_think_exit_by_effort)
            if (kv.second.enabled) return true;
        return false;
    }
    /* Resolve active Stage-2 </think> exit config for a request's `reasoning_effort` (case-insensitive).
     * Falls back cleanly to base `cast_think_exit` when effort is empty or unmapped. */
    const CastThinkExitConfig& think_exit_for_effort(const std::string& effort) const {
        if (!effort.empty() && !cast_think_exit_by_effort.empty()) {
            std::string lo = effort;
            for (char& c : lo) c = (char) std::tolower((unsigned char) c);
            const auto it = cast_think_exit_by_effort.find(lo);
            if (it != cast_think_exit_by_effort.end()) return it->second;
        }
        return cast_think_exit;
    }
    int64_t dir_width() const { return n_embd * (dir_streams > 1 ? dir_streams : 1); }
    int64_t cast_dir_width() const { return n_embd * (cast_dir_streams > 1 ? cast_dir_streams : 1); }
    int64_t cast_router_width() const {
        return n_embd * (cast_router_full_stream && cast_router_streams > 1 ? cast_router_streams : 1);
    }
    /* Whether layer `l` is steered, i.e. a kernel has something to project. Mirror of the loader's
     * range check, used by the architecture plugin at declare. */
    bool covers(int64_t l) const {
        return loaded() && l >= first && l <= last && l < (int64_t) scales.size() &&
               scales[(size_t) l] != 0.0f;
    }
};

/* Compute scalar `</think>` logit boost for one sampled row from committed state.
 * Returns 0.0f whenever disabled, outside `<think>`, below `min_think_tokens`, or untriggered.
 * Combines max progress of:
 *   1. Leaky-PID gate output (`pid_gate_index >= 0 && pid_u >= pid_threshold`),
 *   2. Absolute ceiling (`max_think_tokens > 0 && t_think >= max_think_tokens`),
 *   3. Adaptive per-request reserve (`reserve_output_tokens > 0 && req_max_tokens > reserve_output_tokens`,
 *      starting smoothly at `req_max_tokens - reserve_output_tokens - ramp_tokens`). */
inline float cast_think_exit_boost(const CastThinkExitConfig& cfg, bool in_think, int64_t t_think,
                                   float pid_u, float pid_u_max = 1.0f,
                                   int64_t t_generated = -1, int64_t req_max_tokens = 0) {
    if (!cfg.enabled || !in_think || t_think < (int64_t) cfg.min_think_tokens ||
        cfg.bias_max <= 0.0f)
        return 0.0f;
    bool triggered = false;
    float progress = 0.0f;
    const float ramp_denom = (float) std::max<int32_t>(1, cfg.ramp_tokens);
    if (cfg.pid_gate_index >= 0 && std::isfinite(pid_u) && pid_u >= cfg.pid_threshold) {
        triggered = true;
        const float hi = (cfg.pid_full > cfg.pid_threshold)
                             ? cfg.pid_full
                             : std::max(pid_u_max, cfg.pid_threshold + 1.0f);
        const float denom = std::max(1e-6f, hi - cfg.pid_threshold);
        const float p_pid = std::clamp((pid_u - cfg.pid_threshold) / denom, 0.0f, 1.0f);
        if (p_pid > progress) progress = p_pid;
    }
    if (cfg.max_think_tokens > 0 && t_think >= (int64_t) cfg.max_think_tokens) {
        triggered = true;
        const float p_tok =
            std::clamp((float) (t_think - (int64_t) cfg.max_think_tokens) / ramp_denom, 0.0f, 1.0f);
        if (p_tok > progress) progress = p_tok;
    }
    if (cfg.reserve_output_tokens > 0 && req_max_tokens > (int64_t) cfg.reserve_output_tokens) {
        const int64_t gen = (t_generated >= 0) ? t_generated : t_think;
        const int64_t rstart = std::max<int64_t>(
            0, req_max_tokens - (int64_t) cfg.reserve_output_tokens -
                   (int64_t) std::max<int32_t>(1, cfg.ramp_tokens));
        if (gen >= rstart) {
            triggered = true;
            const float p_res = std::clamp((float) (gen - rstart) / ramp_denom, 0.0f, 1.0f);
            if (p_res > progress) progress = p_res;
        }
    }
    if (!triggered) return 0.0f;
    return cfg.bias_start + progress * (cfg.bias_max - cfg.bias_start);
}

/* Grammar-safe logit nudge: adds `boost` to `think_close_tok` ONLY when finite (`-inf` / `NaN`
 * masks are NEVER overridden) and within this rank's vocabulary shard `[vocab_off, vocab_off+n)`. */
inline bool cast_think_exit_apply_logit(float* row_logits, int64_t n_vocab_local,
                                        int64_t vocab_off, int32_t think_close_tok, float boost) {
    if (!row_logits || boost <= 0.0f || !std::isfinite(boost) || n_vocab_local <= 0) return false;
    if ((int64_t) think_close_tok < vocab_off ||
        (int64_t) think_close_tok >= vocab_off + n_vocab_local)
        return false;
    const int64_t loc = (int64_t) think_close_tok - vocab_off;
    if (!std::isfinite(row_logits[loc])) return false;
    row_logits[loc] += boost;
    return true;
}

/* One rank's contiguous GPU allocation for CAST tables:
 * [dir | router | rmap | seq_route | (optional ood_dist) | (optional gate_state, gate_scores, gate_u, gate_tbl)]. */
struct CastDevice {
    void*          base = nullptr;
    const float*   dir = nullptr;
    const float*   router = nullptr;
    const int32_t* rmap = nullptr;
    int32_t*       seq_route = nullptr;
    float*         ood_dist = nullptr;
    float*         gate_state = nullptr;
    float*         gate_scores = nullptr;
    float*         gate_u = nullptr;
    const float*   gate_tbl = nullptr;
    int64_t        bytes = 0;
};

/* Commit-only Leaky-PID host update: advances committed (I, e_prev) state for sequence slot `card`
 * ONLY across the `n_committed_rows` rows that were actually accepted (`0..so.accepted[i]` on verify).
 * Rows whose raw score is NaN (phase-ineligible) are skipped without mutating state.
 * `row_scores` is [n_committed_rows, stride] f32; `pid_state` is [max_slots, stride, 2] f32;
 * optional `pid_last_u` ([max_slots, stride] f32) records the committed control output `u`. */
int cast_pid_commit_rows(const std::vector<CastTokenGateConfig>& gates,
                         int stride, int card, int max_slots,
                         const float* row_scores, int n_committed_rows,
                         float* pid_state, float* pid_last_u = nullptr);

/* Build the device `gate_tbl` buffer ([80 + (per_gate_mu ? 2*stride : 1+stride) * gw] f32) from
 * host gate configs, mean `mu` ([gw] or [K, gw], optional; null => zeros), and gate weights `w`
 * ([K, gw]). When `full_stream` is true, `gw = hc * n_embd` (otherwise `gw = n_embd`). */
void cast_pack_gate_table(const std::vector<CastTokenGateConfig>& gates,
                          int gate_layer, int64_t n_embd,
                          const float* mu, const float* w,
                          int stride, std::vector<float>* out,
                          bool full_stream = false, bool per_gate_mu = false,
                          int64_t hc = 1);

/* Pack one slot's conditional projection descriptor ([cond_proj_slot_stride(n_embd)] f32).
 * When !cv.has_condition(), writes condition_layer = -1 and zeros the rest. */
void cond_proj_pack_slot(const ControlVector& cv, int64_t n_embd, std::vector<float>* out);

/* Number of hyper-connection residual streams declared in `m`'s KV metadata (1 for standard
 * single-stream models, e.g. 4 for Qwen4-Exp). Single source of truth shared by
 * `Engine::cvec_slots_bringup` and `Scheduler::add` so slot-block offsets always agree. */
inline int64_t model_hc_streams(const RadModelMeta& m) {
    const std::string arch = m.arch_id ? m.arch_id : "";
    auto lookup = [&](const std::string& key) -> int64_t {
        if (!m.kv_key || !m.kv_val) return 0;
        for (int i = 0; i < m.n_kv; ++i) {
            if (m.kv_key[i] && key == m.kv_key[i] && m.kv_val[i]) {
                char* end = nullptr;
                const long long v = std::strtoll(m.kv_val[i], &end, 10);
                if (end && *end == '\0' && v >= 1 && v <= 8) return (int64_t) v;
            }
        }
        return 0;
    };
    if (!arch.empty()) {
        if (int64_t v = lookup(arch + ".hc_count"); v > 0) return v;
        if (int64_t v = lookup(arch + ".hyper_connection.count"); v > 0) return v;
    }
    if (int64_t v = lookup("hc_count"); v > 0) return v;
    if (int64_t v = lookup("hyper_connection.count"); v > 0) return v;
    return 1;
}

/* Read and validate `path` against a model of `n_embd` and `n_model_layers`. `path`'s own
 * `<stem>.json` supplies `layer_range` and `scale`; one that is not JSON or names a mode other than
 * `project` is refused. Without it, every layer the file carries steers at scale 1. */
int control_vector_load(const std::string& path, const std::string& arch, int64_t n_embd,
                        int64_t n_model_layers, ControlVector* out, std::string* err,
                        const CvecTune& tune = {}, int64_t n_hc = 1);

/* The same checks over a file's bytes, which have no JSON beside them: `tune` states the range and
 * strength, else every direction carried at strength 1. This and the path upload below also refuse
 * a tensor name that is not plain decimal, a length f32 cannot normalise and a strength past
 * kCvecMaxStrength. */
int control_vector_load_bytes(std::vector<uint8_t> bytes, const std::string& label,
                              const std::string& arch, int64_t n_embd, int64_t n_model_layers,
                              ControlVector* out, std::string* err, const CvecTune& tune = {},
                              int64_t n_hc = 1);

/* The admin path upload: `path` must be a regular file no larger than kCvecUploadMaxBytes. It is
 * read into memory once, so what is validated is what is installed; its `<stem>.json` applies,
 * under `tune`. */
int control_vector_load_upload(const std::string& path, const std::string& arch, int64_t n_embd,
                               int64_t n_model_layers, ControlVector* out, std::string* err,
                               const CvecTune& tune = {}, int64_t n_hc = 1);

/* Where a vector for `model_path` is looked for:
 * the container's sidecar, then one generic name in the container's directory, then each
 * $RADIANCE_HOME's `vectors/` directory. Mirrors gen_sidecar_path's naming so an operator who
 * already knows the generation-config convention knows this one. */
std::string control_vector_sidecar_path(const std::string& model_path);

/* Sets *found to the first candidate that exists and is non-empty, or to "" when none does. *tried receives the candidates, for the log line that says why the feature is
 * unavailable on this deployment. Discovery is a filesystem test only; whether the file is
 * compatible is control_vector_load's answer. */
int control_vector_discover(const std::string& model_path, const std::string& arch,
                            const std::string& radiance_home, std::string* found,
                            std::string* tried);

/* Build the ABI view for one rank. `dir_device` is that rank's [n_layers, n_embd] f32 copy;
 * `cast_dev`, when non-null and `cv.has_cast()`, attaches the CAST router & expert device pointers. */
RadControlVector control_vector_view(const ControlVector& cv, const float* dir_device,
                                     const CastDevice* cast_dev = nullptr);

/* Upload the host table to a fresh device buffer on rank `rank`, or null on failure. The caller
 * owns the buffer and frees it with rad_dev_free. */
const float* control_vector_upload(const ControlVector& cv, int rank);

/* Upload CAST tables to a single contiguous 64-byte-aligned device allocation on `rank`. */
bool control_vector_upload_cast(const ControlVector& cv, int rank, CastDevice* out);
void control_vector_free_cast(CastDevice* cd);

/* The layer salt a cache uses so that blocks and linear-state snapshots computed with the mode on
 * are never handed to a request with it off (or to another vector's). 0 for "off", which is also
 * the value the engine uses with no vector loaded, so a deployment without the feature hashes
 * exactly as it did before it existed. */
uint64_t control_vector_salt(const ControlVector& cv);

/* Order-sensitive cache salt for a two-slot stack (`first` applied before `second`). */
uint64_t control_vector_combine_salt(uint64_t first, uint64_t second);

/* RAD_E_UNSUPPORTED (*why names the kernel and its library) unless every kernel resolved for
 * every `hc_project` op of `p`, in every band and domain, advertises every capability bit in
 * `required` (default: RAD_KERNEL_CAP_CVEC_ROW_OFFSET). */
int control_vector_check_kernels(const Program& p, std::string* why,
                                 uint64_t required = RAD_KERNEL_CAP_CVEC_ROW_OFFSET);

/* ------------------------------------------------------------------ slots */
/* The scale a slot table declares for each layer (row 0: 0): that of `cv`, the vector found at
 * startup, where it steers, else 1. */
std::vector<float> control_vector_base_scales(const ControlVector& cv);

/* One slot's block of the table as the card holds it, [n_layers, n_embd]: row l is
 * v_l * sqrt(|d_l| * strength / base_l) for l in the range and zero outside it, so that a kernel
 * applying the table's scale base_l (`base`, else 1) removes |d_l| * strength * (h . v_l) v_l, and
 * nothing at all on a layer outside the range. `strength` is cv.user_scale. Folded against its own
 * base scales, a vector's rows in its range are its unit directions bit for bit, so the default
 * slot computes what the single vector computes. RAD_E_INVAL (*err) for a strength that is not a
 * positive number, an empty range or a layer in it with no direction. */
int control_vector_fold(const ControlVector& cv, std::vector<float>* rows, std::string* err,
                        const std::vector<float>* base = nullptr, int64_t target_streams = 0);

/* A slot name: 1..64 of [A-Za-z0-9._-], and none of true, false, on, off (what a client that
 * meant the boolean would send as a string). */
bool control_vector_name_ok(const std::string& name);
inline constexpr const char* kCvecNameRule =
    "a control vector name is 1..64 of [A-Za-z0-9._-], and not true, false, on or off";

/* Which vector each of a deployment's N slots holds, who is using it, and when it may be written.
 * Host bookkeeping only: the caller's Writer copies the bytes to the cards.
 *
 * A request holds its slot from the moment it is resolved until the scheduler closes it, so a
 * waiting, running or preempted request all count, and a slot with a holder is never written,
 * re-tuned or removed (RAD_E_STATE). A slot being written is busy: a request naming it waits for
 * the write, bounded. Both rules are decided under one mutex, so no request can see two versions
 * of a slot. The salt is a hash of the block's bytes, so a prefix cached under one version is
 * never matched under another, and a version loaded again finds its own.
 *
 * A write that fails part way leaves the slot `failed`: named, unusable, until it is uploaded
 * again or removed. Thread-safe; changes are serialised among themselves. */
class CvecSlots {
public:
    /* Copies `rows` (n_layers * n_embd * n_hc f32) into slot `slot` on every rank, at a point where
     * no step is on the card. RAD_OK; RAD_E_STATE when it declined and wrote nothing; any other
     * error means the slot's bytes are unknown. */
    using Writer     = std::function<int(int slot, const std::vector<float>& rows, std::string* err)>;
    using CondWriter = std::function<int(int slot, const std::vector<float>& rows,
                                         const std::vector<float>& cond_rec, std::string* err)>;

    /* A request's claim on a slot. `offset` is the block's first element in the table. */
    struct Lease {
        int                   slot = -1;
        int32_t               offset = 0;
        uint64_t              salt = 0;
        CvecMode              mode = CvecMode::Project;
        int                   condition_layer = -1; /* -1 = unconditional; >=1 = conditional project */
        std::shared_ptr<void> hold;
    };

    /* Whether an [n, n_layers, n_hc * n_embd] table can be addressed by a row's int32 switch. */
    static bool fits(int n, int64_t n_layers, int64_t n_embd, int64_t n_hc = 1);

    /* `base_scales`: the scale per layer the table is declared with; empty means 1.
     * `allow_add`: whether the resolved `hc_project` kernels advertise RAD_KERNEL_CAP_CVEC_ADD.
     * `n_hc`: residual stream count (>1 allocates [n_layers, n_hc * n_embd] per slot so both
     * legacy [n_embd] broadcast and native [n_hc * n_embd] per-stream GGUFs coexist). */
    CvecSlots(int n, const std::string& arch, int64_t n_embd, int64_t n_layers,
              std::vector<float> base_scales = {}, bool allow_add = true, int64_t n_hc = 1);

    int     size() const;
    int64_t block_elems() const;
    int64_t n_embd() const;
    int64_t n_layers() const;
    int64_t n_hc() const;
    const std::string& arch() const;
    void    set_allow_add(bool ok);
    bool    allow_add() const;

    /* Fill slot 0 before anything is served, the card already holding `rows`. */
    int seed(const std::string& name, const ControlVector& cv, std::string* err);

    /* RAD_OK; RAD_E_NOTFOUND, no vector of that name; RAD_E_STATE, its last upload failed, it is
     * still being written after `wait`, or the table is closed. */
    int acquire(const std::string& name, Lease* out, std::string* err,
                std::chrono::milliseconds wait = kCvecBusyWait);

    /* Upload `cv` as `name`, replacing that name's vector or taking a free slot. RAD_E_INVAL
     * (nothing touched), RAD_E_STATE (in use), RAD_E_FULL (no free slot), else the writer's. */
    int install(const std::string& name, const ControlVector& cv, const Writer& write,
                std::string* err);
    int install_cond(const std::string& name, const ControlVector& cv, const CondWriter& write,
                     std::string* err);
    /* Change a loaded vector's range, strength, or condition settings from its kept directions.
     * RAD_E_NOTFOUND, and otherwise as install. */
    int retune(const std::string& name, const CvecTune& tune, const Writer& write,
               std::string* err);
    int retune_cond(const std::string& name, const CvecTune& tune, const CondWriter& write,
                    std::string* err);
    /* Lookup conditional metadata by numeric slot index (for RADIANCE_CAST_TRACE=1). */
    bool slot_cond_meta(int slot, std::string* name, int* layer, float* tau, bool* invert) const;
    /* Free the slot. The card is not written: no request can name the block, and the next upload
     * overwrites it. RAD_E_NOTFOUND or RAD_E_STATE, the latter also for the default slot while
     * *default_on, the runtime default, is set. */
    int remove(const std::string& name, std::string* err,
               const std::atomic<bool>* default_on = nullptr);
    /* Set *flag, the runtime default, if the default slot is ready: neither empty, being written
     * nor failed. Otherwise RAD_E_STATE and *flag as it was. */
    int enable_default(std::atomic<bool>* flag, std::string* err);

    /* Whether `name` names a usable or loading vector. */
    bool has(const std::string& name) const;
    int  in_use(const std::string& name) const;
    /* The range, strength, source and optional mode of a ready vector; false for none of that
     * name. */
    bool info(const std::string& name, int* first, int* last, float* strength,
              std::string* source, CvecMode* mode = nullptr) const;
    /* The listing GET /admin/control-vectors returns. */
    std::string json() const;
    /* Wake and refuse every waiter, and refuse what follows: the engine is stopping. */
    void close();

private:
    struct State;
    /* Held by the leases too, so one that outlives the engine releases into live memory. */
    std::shared_ptr<State> s_;
};

}  /* namespace rad */
