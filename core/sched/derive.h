/* derive.h -- per-step metadata the core computes once, by name, into the arena.
 *
 * A plugin that needs linear-state chunk boundaries or conv-state indices declares a
 * RAD_BUF_DERIVED buffer naming the derivation. The core fills it once per step, not per layer,
 * and layers that share a geometry share the buffer. The step batch is the natural owner of
 * "once per step"; vLLM has no such object and keys it off a module-level counter.
 *
 * Adding a derivation is a row in the table in derive.cpp.
 */
#pragma once
#include "batch.h"

namespace rad {

/* Per-engine / per-derive-context CAST state (no process-global statics, so independent
 * engines in a multi-model Fleet never clobber each other). */
struct CvecCastState {
    struct RouteSlotEntry { int32_t step; int32_t slot; };
    bool                        enabled     = false;
    int64_t                     think_after = 24;
    bool                        has_router  = true;
    std::vector<RouteSlotEntry> route_slots;
};

/* Everything a derivation may read. All host memory, already staged for this step, so no
 * derivation adds a device sync to the step path. */
struct DeriveInput {
    const StepPlan* plan = nullptr;
    const int32_t*  cu_seqlens = nullptr;   /* [n_seq+1] */
    const int32_t*  positions = nullptr;    /* [n_tok] absolute position per token */
    const int32_t*  conv_slot = nullptr;    /* [n_seq] the conv group's state slot, -1 if none */
    int64_t         n_tok = 0;
    int64_t         n_seq = 0;
    int64_t         state_chunk = 1;        /* the resolved linear-state chunk length */
    int32_t         conv_window = 1;        /* conv_width - 1 + max_spec */
    CvecCastState*  cvec_cast = nullptr;    /* per-engine CAST routing state, or nullptr */
    int32_t         step = 0;               /* step sequence number (for trace sync under issue_ahead) */
};

/* Writes at most `cap` int32 elements to `out` and reports how many. Returns RAD_OK or negative;
 * negative aborts the step rather than let an op read a half-filled buffer. */
typedef int (*DeriveFn)(const DeriveInput& in, int32_t* out, int64_t cap, int64_t* n_out);

struct DeriveRow {
    const char* name;
    DeriveFn    fn;
    const char* doc;
};

/* -1 for an unknown name. Reported at declare with the known list, like a misspelled op
 * (spec §2.3). */
int              derive_index(const char* name);
const DeriveRow* derive_row(int index);
int              derive_count();

/* CAST / phase-gated control-vector helpers. */
struct CvecGate {
    bool    think_only        = false;
    bool    output_only       = false;
    bool    prefill_last_only = false;
    int64_t think_after       = 0;
    int64_t think_ramp        = 0;
    bool    cast_mode         = false;
    int64_t cast_think_after  = 24;
    bool    cast_has_router   = true;
};
void                 cvec_set_cast_mode(CvecCastState* st, bool enabled, int64_t think_after = 24,
                                        bool has_router = true);
std::vector<int32_t> cvec_take_cast_route_slots(CvecCastState* st, int32_t step = -1);
CvecGate             cvec_gate_from_env(const CvecCastState* st = nullptr);
bool     cvec_req_active(const Request* r, const CvecGate& g);
bool     cvec_token_active(const Request* r, int64_t pos, const CvecGate& g);
int32_t  cvec_row_flag(const Request* r, int64_t pos, const CvecGate& g);
bool     cvec_entry_has_active_rows(const StepEntry& e, const CvecGate& g);
void     cvec_fill_init(const StepEntry& e, const CvecGate& g, AdvCvecInit* out);

}  /* namespace rad */
