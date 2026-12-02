/* derive.cpp -- the derivation table, one row per name.
 */
#include "derive.h"

#include "rad_core.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>

namespace rad {

/* ------------------------------------------------------------------ seq_start_index */
/* [n_seq+1] -- where each sequence's tokens begin in this step's flat token array, and the total.
 * A copy of cu_seqlens, so a plugin can name it as an operand instead of reaching into RadBatch. */
static int d_seq_start_index(const DeriveInput& in, int32_t* out, int64_t cap, int64_t* n_out) {
    int64_t n = in.n_seq + 1;
    if (n > cap) return RAD_E_FULL;
    std::memcpy(out, in.cu_seqlens, (size_t)n * sizeof(int32_t));
    *n_out = n;
    return RAD_OK;
}

/* ------------------------------------------------------------------ conv_state_index */
/* [n_seq] -- the conv state cache entry this sequence's update reads from.
 *
 * The conv state is a rolling window of `width-1 + num_spec` entries read at the slot the last
 * accepted token left, so a speculative rejection moves the read offset instead of recomputing
 * (spec §10). Base is the sequence's state slot; offset is the cursor the scheduler advances by
 * 1 + num_accepted per verify. Both live in request bookkeeping, hence a scheduler derivation. */
static int d_conv_state_index(const DeriveInput& in, int32_t* out, int64_t cap, int64_t* n_out) {
    if (in.n_seq > cap) return RAD_E_FULL;
    if (!in.conv_slot) return RAD_E_STATE;
    const int32_t W = in.conv_window > 0 ? in.conv_window : 1;
    for (int64_t i = 0; i < in.n_seq; ++i) {
        const StepEntry& e = in.plan->e[(size_t)i];
        int32_t slot = in.conv_slot[i];
        out[i] = slot < 0 ? -1 : (int32_t)(slot * W + (e.conv_cursor % W));
    }
    *n_out = in.n_seq;
    return RAD_OK;
}

/* ------------------------------------------------------- the linear-state chunk walk */
/* Chunked linear-attention kernels tile each sequence in fixed chunks from the sequence's own
 * origin, not the step's token array. A chunk never crosses a sequence boundary, and interior
 * boundaries land on absolute multiples of the chunk length, or the carried recurrent state would
 * be that of a partial tile. Prefill chunks already end on the quantum (geometry.h); the walk is
 * still needed because a mixed step's decode rows start at arbitrary positions. */
template <bool WantSeq>
static int chunk_walk(const DeriveInput& in, int32_t* out, int64_t cap, int64_t* n_out) {
    const int64_t C = in.state_chunk > 0 ? in.state_chunk : 1;
    int64_t k = 0;

    if (!WantSeq) {
        if (cap < 1) return RAD_E_FULL;
        out[k++] = 0;
    }
    for (int64_t i = 0; i < in.n_seq; ++i) {
        int64_t b = in.cu_seqlens[i], e = in.cu_seqlens[i + 1];
        if (e <= b) continue;
        int64_t p0 = in.positions[b];
        /* First interior boundary: the next absolute multiple of C strictly after p0. */
        int64_t next = ((p0 / C) + 1) * C;
        for (int64_t abs = next; abs < p0 + (e - b); abs += C) {
            if (k >= cap) return RAD_E_FULL;
            out[k++] = WantSeq ? (int32_t)i : (int32_t)(b + (abs - p0));
        }
        if (k >= cap) return RAD_E_FULL;
        out[k++] = WantSeq ? (int32_t)i : (int32_t)e;
    }
    *n_out = k;
    return RAD_OK;
}

/* [n_chunks+1] token indices: chunk c covers [out[c], out[c+1]). out[0] is 0 and the last entry is
 * n_tok, like cu_seqlens. */
static int d_state_chunk_bounds(const DeriveInput& in, int32_t* out, int64_t cap, int64_t* n_out) {
    return chunk_walk<false>(in, out, cap, n_out);
}

/* [n_chunks] -- which sequence each chunk belongs to. Derivable from the bounds, but one shared
 * pass here saves a per-chunk search in every layer. */
static int d_state_chunk_seq(const DeriveInput& in, int32_t* out, int64_t cap, int64_t* n_out) {
    return chunk_walk<true>(in, out, cap, n_out);
}

/* ------------------------------------------------------- projection_on_rows */
/* [n_tok] -- whether each token's residual stream takes the control vector this step.
 *
 * The switch itself is a per-request choice (SamplingParams::use_control_vector) and the step
 * kernel reads one row's flag, so the mask is expanded here once per step from the plan rather
 * than searched per layer: an architecture issues one projection op after every block's write, and
 * a per-layer search over the sequence bounds would repeat on every one of them.
 *
 * All zeros is the ordinary model, byte for byte: the op skips a zero row without writing, so a
 * request that did not ask for the vector computes what it computes with no vector loaded. */
static int d_projection_on_rows(const DeriveInput& in, int32_t* out, int64_t cap, int64_t* n_out) {
    int max_pass = 1;
    for (int64_t i = 0; i < in.n_seq; ++i) {
        const StepEntry& e = in.plan->e[(size_t) i];
        if (e.req && e.req->sp.use_control_vector) {
            if (e.req->cvec_on3) max_pass = 3;
            else if (e.req->cvec_on2 && max_pass < 2) max_pass = 2;
        }
    }
    if (max_pass == 1) {
        if (in.n_tok > cap) return RAD_E_FULL;
        std::memset(out, 0, (size_t) in.n_tok * sizeof(int32_t));
        for (int64_t i = 0; i < in.n_seq; ++i) {
            const StepEntry& e = in.plan->e[(size_t) i];
            /* +(1 + offset) for project, -(1 + offset) for add, 0 for stock. */
            int32_t on = 0;
            if (e.req && e.req->sp.use_control_vector) {
                const int32_t mag = 1 + e.req->cvec_offset;
                on = e.req->cvec_add ? -mag : mag;
            }
            const int64_t b = in.cu_seqlens[i], end = in.cu_seqlens[i + 1];
            for (int64_t k = b; k < end && k < in.n_tok; ++k) out[k] = on;
        }
        *n_out = in.n_tok;
        return RAD_OK;
    }

    /* Multi-pass layout [3, max_tok]: row 0 = pass 1, row 1 = pass 2, row 2 = pass 3. */
    const int64_t stride = cap / 3;
    if (stride < in.n_tok || (cap % 3) != 0) return RAD_E_FULL;
    std::memset(out, 0, (size_t) ((int64_t)(max_pass - 1) * stride + in.n_tok) * sizeof(int32_t));
    for (int64_t i = 0; i < in.n_seq; ++i) {
        const StepEntry& e = in.plan->e[(size_t) i];
        int32_t on1 = 0, on2 = 0, on3 = 0;
        if (e.req && e.req->sp.use_control_vector) {
            const int32_t mag1 = 1 + e.req->cvec_offset;
            on1 = e.req->cvec_add ? -mag1 : mag1;
            if (e.req->cvec_on2) {
                const int32_t mag2 = 1 + e.req->cvec_offset2;
                on2 = e.req->cvec_add2 ? -mag2 : mag2;
            }
            if (e.req->cvec_on3) {
                const int32_t mag3 = 1 + e.req->cvec_offset3;
                on3 = e.req->cvec_add3 ? -mag3 : mag3;
            }
        }
        const int64_t b = in.cu_seqlens[i], end = in.cu_seqlens[i + 1];
        for (int64_t k = b; k < end && k < in.n_tok; ++k) {
            out[k] = on1;
            if (max_pass >= 2) out[stride + k] = on2;
            if (max_pass >= 3) out[2 * stride + k] = on3;
        }
    }
    *n_out = (int64_t)(max_pass - 1) * stride + in.n_tok;
    return RAD_OK;
}

/* [6, max_tok] -- extended layout when conditional projection is available on the model:
 *   rows 0..2: identical to projection_on_rows (pass 1..3 offset/mode switch)
 *   rows 3..5: optional per-pass conditional flag `((slot & 0xFF) << 16) | ((card & 0xFF) << 8) | phase`
 *     0 = unconditional (fast path)
 *     phase 1 = early prefill token (pos < prompt_len - 1 -> skip, 0.0 perturbation)
 *     phase 2 = last prompt token   (pos == prompt_len - 1 -> probe at condition_layer, then project if active)
 *     phase 3 = decode / verify     (pos >= prompt_len -> project if latched active) */
static int d_projection_on_rows_cond(const DeriveInput& in, int32_t* out, int64_t cap, int64_t* n_out) {
    const int64_t stride = cap / 6;
    if (stride < in.n_tok || (cap % 6) != 0) return RAD_E_FULL;
    static const bool trace = []() {
        const char* e = std::getenv("RADIANCE_CAST_TRACE");
        return e && *e && std::strcmp(e, "0") != 0;
    }();
    int max_pass = 1;
    bool any_cond = false;
    for (int64_t i = 0; i < in.n_seq; ++i) {
        const StepEntry& e = in.plan->e[(size_t) i];
        if (e.req && e.req->sp.use_control_vector) {
            if (e.req->cvec_on3) max_pass = 3;
            else if (e.req->cvec_on2 && max_pass < 2) max_pass = 2;
            if (e.req->cvec_cond_slot >= 0 ||
                (e.req->cvec_on2 && e.req->cvec_cond_slot2 >= 0) ||
                (e.req->cvec_on3 && e.req->cvec_cond_slot3 >= 0))
                any_cond = true;
        }
    }
    const int total_rows = any_cond ? (3 + max_pass) : max_pass;
    std::memset(out, 0, (size_t) ((int64_t)(total_rows - 1) * stride + in.n_tok) * sizeof(int32_t));
    for (int64_t i = 0; i < in.n_seq; ++i) {
        const StepEntry& e = in.plan->e[(size_t) i];
        const Request* r = e.req;
        if (!r || !r->sp.use_control_vector) continue;
        const int32_t mag1 = 1 + r->cvec_offset;
        const int32_t on1 = r->cvec_add ? -mag1 : mag1;
        const int32_t on2 = r->cvec_on2 ? (r->cvec_add2 ? -(1 + r->cvec_offset2) : (1 + r->cvec_offset2)) : 0;
        const int32_t on3 = r->cvec_on3 ? (r->cvec_add3 ? -(1 + r->cvec_offset3) : (1 + r->cvec_offset3)) : 0;
        const int32_t cs[3] = {
            r->cvec_cond_slot,
            r->cvec_on2 ? r->cvec_cond_slot2 : -1,
            r->cvec_on3 ? r->cvec_cond_slot3 : -1
        };
        const int64_t prompt_len = (int64_t) r->prompt.size();
        const int64_t b = in.cu_seqlens[i], end = in.cu_seqlens[i + 1];
        for (int64_t k = b; k < end && k < in.n_tok; ++k) {
            out[k] = on1;
            if (max_pass >= 2) out[stride + k] = on2;
            if (max_pass >= 3) out[2 * stride + k] = on3;
            if (!any_cond || e.card < 0 || e.card >= 256 || !in.positions) continue;
            const int64_t pos = in.positions[k];
            const int32_t ph = (prompt_len <= 0)
                ? 3
                : (pos < prompt_len - 1 ? 1 : (pos == prompt_len - 1 ? 2 : 3));
            for (int p = 0; p < max_pass; ++p) {
                if (cs[p] < 0) continue;
                out[(int64_t)(3 + p) * stride + k] =
                    ((cs[p] & 0xFF) << 16) | ((e.card & 0xFF) << 8) | ph;
                if (trace && ph == 2 && in.cond_proj_trace)
                    in.cond_proj_trace->push_back(((cs[p] & 0xFF) << 16) | (e.card & 0xFF));
            }
        }
    }
    *n_out = (int64_t)(total_rows - 1) * stride + in.n_tok;
    return RAD_OK;
}

/* ------------------------------------------------------- cast_on_rows */
static bool prompt_closed_think(const Request* r) {
    if (!r || !r->sp.reasoning.known() || r->sp.reasoning.starts_open) return false;
    const int32_t close_tok = r->sp.reasoning.close;
    const size_t n = r->prompt.size();
    const size_t start = n > 6 ? n - 6 : 0;
    for (size_t i = start; i < n; ++i)
        if (r->prompt[i] == close_tok) return true;
    return false;
}

/* [n_tok] -- per-token CAST routing/phase code: 0 for non-CAST or unsteered early prefill tokens;
 * `(scale_q8 << 20) | (card << 8) | post_tool_bit | pt_bit | phase` where scale_q8 (0 = 1.0f, else scale_q8/128.0f),
 * bit 4 (`0x10`) = per_token_route, bit 5 (`0x20`) = post_tool turn, and phase is:
 *   1 = ROUTE_PREFILL_LAST     (Thinking ON prefill-last -> latch route on GPU at router_layer)
 *   2 = THINK_EARLY            (inside <think>, body <= think_ramp_start or < think_after)
 *   3 = THINK_LATE             (inside <think>, ramping or >= think_ramp_end / think_after)
 *   4 = OUTPUT                 (after </think>, or thinking disabled)
 *   5 = ROUTE_PREFILL_LAST_OUT (Thinking OFF prefill-last -> latch route AND steer OUTPUT post-router)
 *   6 = REROUTE_THINK_CLOSE    (</think> token when reroute_on_think_close -> re-latch route AND steer OUTPUT post-router)
 *   8 = PREFILL_SUFFIX_OUT     (Thinking OFF prefill suffix `pos >= prompt_len - prefill_suffix_k` -> steer OUTPUT post-router without routing race)
 *   9 = PREFILL_SUFFIX_THINK   (Thinking ON  prefill suffix `pos >= prompt_len - prefill_suffix_k` -> steer THINK_EARLY post-router without routing race) */
static int d_cast_on_rows(const DeriveInput& in, int32_t* out, int64_t cap, int64_t* n_out) {
    if (in.n_tok > cap) return RAD_E_FULL;
    std::memset(out, 0, (size_t) in.n_tok * sizeof(int32_t));
    static const bool trace = []() {
        const char* e = std::getenv("RADIANCE_CAST_TRACE");
        return e && *e && std::strcmp(e, "0") != 0;
    }();
    CastRuntimeConfig cfg = in.cast_cfg ? *in.cast_cfg : CastRuntimeConfig{};
    cfg.sanitize();
    for (int64_t i = 0; i < in.n_seq; ++i) {
        const StepEntry& e = in.plan->e[(size_t) i];
        const Request* r = e.req;
        if (!r || !r->use_cast || e.card < 0 || e.card >= 256) continue;
        const int64_t prompt_len = (int64_t) r->prompt.size();
        if (prompt_len <= 0) continue;

        bool is_post_tool = false;
        if (cfg.post_tool_token >= 0) {
            const size_t scan_start = r->prompt.size() > 256 ? r->prompt.size() - 256 : 0;
            for (size_t pi = scan_start; pi < r->prompt.size(); ++pi) {
                if (r->prompt[pi] == cfg.post_tool_token) { is_post_tool = true; break; }
            }
        }
        const int32_t post_tool_bit = is_post_tool ? 0x20 : 0;

        int32_t dec_base_phase = 4;  /* OUTPUT default */
        int64_t think_body = 0;
        bool in_think = false;
        bool just_closed_think = false;
        if (r->sp.reasoning.known() && !prompt_closed_think(r)) {
            ReasoningCount rc;
            rc.start(r->sp.reasoning);
            for (size_t oi = 0; oi < r->output.size(); ++oi) {
                const auto prev_st = rc.st;
                rc.push(r->sp.reasoning, r->output[oi]);
                if (rc.st == ReasoningCount::Done) {
                    if (prev_st != ReasoningCount::Done && oi + 1 == r->output.size())
                        just_closed_think = true;
                    break;
                }
            }
            if (rc.st == ReasoningCount::Think) {
                in_think = true;
                think_body = rc.body;
            } else if (rc.st == ReasoningCount::Lead && r->output.empty() && r->sp.reasoning.starts_open) {
                in_think = true;
                think_body = 0;
            }
        }
        const int64_t committed_last = prompt_len + (int64_t) r->output.size() - 1;
        const int64_t b = in.cu_seqlens[i], end = in.cu_seqlens[i + 1];
        const int64_t suffix_start = (cfg.prefill_suffix_k > 0)
            ? std::max<int64_t>(0, prompt_len - (int64_t) cfg.prefill_suffix_k)
            : prompt_len;
        bool step_has_prefill_last = false;
        if (cfg.prefill_suffix_k > 0) {
            for (int64_t k = b; k < end && k < in.n_tok; ++k) {
                if (in.positions[k] == prompt_len - 1) { step_has_prefill_last = true; break; }
            }
        }
        for (int64_t k = b; k < end && k < in.n_tok; ++k) {
            const int64_t pos = in.positions[k];
            int32_t phase = 0;
            int32_t scale_q8 = 0;  /* 0 => 1.0f (v1 compatible) */
            if (pos < prompt_len - 1) {
                if (cfg.prefill_suffix_k <= 0 || !step_has_prefill_last || pos < suffix_start)
                    continue;
                /* Uncached prefill suffix token in the chunk that routes at `prompt_len - 1`:
                 * steered ONLY post-router (layers >= router_layer) via phase 8 (OUTPUT) or
                 * phase 9 (THINK_EARLY), skipping shared prefix tokens `< prompt_len - K`. */
                phase = in_think ? 9 : 8;
                if (!in_think && std::fabs(cfg.prefill_out_boost - 1.0f) > 1e-4f) {
                    scale_q8 = (int32_t) std::clamp<long long>(
                        std::llround((double) cfg.prefill_out_boost * 128.0), 1, 1023);
                }
            } else if (pos == prompt_len - 1) {
                /* When thinking is OFF (!in_think), this prefill-last token predicts decode token 0
                 * (OUTPUT), so use phase 5 to route at router_layer AND steer OUTPUT on layers >= router_layer. */
                phase = in_think ? 1 : 5;
                if (!in_think && std::fabs(cfg.prefill_out_boost - 1.0f) > 1e-4f) {
                    scale_q8 = (int32_t) std::clamp<long long>(
                        std::llround((double) cfg.prefill_out_boost * 128.0), 1, 1023);
                }
                if ((trace || cfg.report_route_to_sink) && in.cast_trace_slots) {
                    in.cast_trace_slots->push_back(e.card);
                    if (in.cast_trace_sinks) in.cast_trace_sinks->push_back(r->sink);
                }
            } else if (!in_think) {
                if (cfg.reroute_on_think_close && just_closed_think && pos == committed_last) {
                    phase = 6;
                    if (trace && in.cast_trace_slots) {
                        in.cast_trace_slots->push_back(e.card);
                        if (in.cast_trace_sinks) in.cast_trace_sinks->push_back(nullptr);
                    }
                } else {
                    phase = dec_base_phase;  /* 4 = OUTPUT */
                }
            } else {
                const int64_t extra = std::max<int64_t>(0, pos - committed_last);
                const int64_t tb = think_body + extra;
                if (cfg.think_ramp_end > cfg.think_ramp_start) {
                    if (tb <= cfg.think_ramp_start) {
                        phase = 2;
                    } else if (tb >= cfg.think_ramp_end) {
                        phase = 3;
                    } else {
                        phase = 3;
                        const double frac = (double)(tb - cfg.think_ramp_start) /
                                            (double)(cfg.think_ramp_end - cfg.think_ramp_start);
                        scale_q8 = (int32_t) std::clamp<long long>(std::llround(frac * 128.0), 1, 128);
                    }
                } else {
                    phase = (tb < cfg.think_after) ? 2 : 3;
                }
            }
            const int32_t pt_bit = (cfg.per_token_route && phase != 0) ? 0x10 : 0;
            const int32_t tl_bit = (phase != 0) ? post_tool_bit : 0;
            out[k] = ((scale_q8 & 0x3FF) << 20) | ((e.card & 0xFFF) << 8) | tl_bit | pt_bit | (phase & 0xF);
        }
    }
    *n_out = in.n_tok;
    return RAD_OK;
}

/* ------------------------------------------------------------------ the table */
static const DeriveRow g_rows[] = {
    { "seq_start_index",  d_seq_start_index,
      "[n_seq+1] first token index of each sequence in this step, and the total" },
    { "conv_state_index", d_conv_state_index,
      "[n_seq] conv rolling-window entry to read, base slot * window + accepted cursor" },
    { "state_chunk_bounds", d_state_chunk_bounds,
      "[n_chunks+1] token indices bounding each linear-state chunk; never crosses a sequence" },
    { "state_chunk_seq",    d_state_chunk_seq,
      "[n_chunks] the sequence each chunk belongs to" },
    { "projection_on_rows", d_projection_on_rows,
      "[n_tok] or [3, max_tok] 0 for stock; +(1 + offset) for project, -(1 + offset) for add "
      "(rows 1..2 are optional stacked slots)" },
    { "projection_on_rows_cond", d_projection_on_rows_cond,
      "[6, max_tok] rows 0..2 = projection_on_rows; rows 3..5 = conditional projection (slot<<16)|(card<<8)|phase" },
    { "cast_on_rows", d_cast_on_rows,
      "[n_tok] 0 for non-CAST or early prefill; (card<<8)|phase for sequence-latched CAST" },
};

int derive_index(const char* name) {
    if (!name) return -1;
    for (int i = 0; i < (int)(sizeof g_rows / sizeof g_rows[0]); ++i)
        if (std::strcmp(g_rows[i].name, name) == 0) return i;
    return -1;
}

const DeriveRow* derive_row(int i) {
    return (i >= 0 && i < (int)(sizeof g_rows / sizeof g_rows[0])) ? &g_rows[i] : nullptr;
}

int derive_count() { return (int)(sizeof g_rows / sizeof g_rows[0]); }

}  /* namespace rad */
