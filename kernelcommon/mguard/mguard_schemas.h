/* mguard_schemas.h -- Optional multilingual vocab guard op schemas shared across kernel libraries.
 *
 * Keeps abi/rad_op_schemas.h and RAD_ABI_VERSION (48u) completely untouched while guaranteeing
 * 0 schema disagreements across libref, libavx, libr4d, libgeneric, and docs/OPS.md.
 */
#pragma once

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "rad_op_schemas.h"

static const RadParamSpec kMguardSp_mguard_gate[] = {
    { "M",        RAD_P_INT, RAD_REQUIRED, 0 },
    { "d_model",  RAD_P_INT, RAD_REQUIRED, 0 },
    { "n_groups", RAD_P_INT, RAD_REQUIRED, 0 },
};
static const RadOperandSpec kMguardSo_mguard_gate[] = {
    { "hidden",        RAD_OPD_IN,    0 },
    { "a_proj",        RAD_OPD_IN,    0 },
    { "cfg",           RAD_OPD_IN,    0 },
    { "row_desc",      RAD_OPD_IN,    0 },
    { "seq_state",     RAD_OPD_INOUT, 0 },
    { "row_state",     RAD_OPD_INOUT, 0 },
    { "row_gate",      RAD_OPD_OUT,   0 },
    { "sample_params", RAD_OPD_OUT,   0 },
    { "commit",        RAD_OPD_IN,    1 },
};

static const RadParamSpec kMguardSp_mguard_apply[] = {
    { "M",         RAD_P_INT, RAD_REQUIRED, 0 },
    { "n_vocab",   RAD_P_INT, RAD_REQUIRED, 0 },
    { "n_cand",    RAD_P_INT, RAD_REQUIRED, 0 },
    { "vocab_off", RAD_P_INT, RAD_OPTIONAL, 0 },
};
static const RadOperandSpec kMguardSo_mguard_apply[] = {
    { "logits",          RAD_OPD_INOUT, 0 },
    { "cand_idx",        RAD_OPD_IN,    0 },
    { "cand_val",        RAD_OPD_IN,    0 },
    { "row_gate",        RAD_OPD_IN,    0 },
    { "row_desc",        RAD_OPD_IN,    0 },
    { "cfg",             RAD_OPD_IN,    0 },
    { "token_class",     RAD_OPD_IN,    0 },
    { "class_lut",       RAD_OPD_IN,    0 },
    { "class_is_script", RAD_OPD_IN,    0 },
};

static const RadOpSchema kMguardExtraSchemas[] = {
    {
        "sample_mguard_apply",
        kMguardSp_mguard_apply,
        (int)(sizeof(kMguardSp_mguard_apply) / sizeof(kMguardSp_mguard_apply[0])),
        kMguardSo_mguard_apply,
        (int)(sizeof(kMguardSo_mguard_apply) / sizeof(kMguardSo_mguard_apply[0])),
        "Zero-sync GPU Multilingual Vocab Guard Stage 2: Rank-2 True-Native-Script Competitive "
        "Margin tie-breaker over top-K global candidates, applying strictly non-positive finite "
        "penalties in place to this rank's logits shard. Precondition: cand_idx/cand_val hold "
        "top-K descending candidates (as emitted by sample_topk/sample_merge_topk); only the "
        "first min(n_cand, clamp(row_desc.top_k, 1, 256)) unique entries are evaluated."
    },
    {
        "sample_mguard_gate",
        kMguardSp_mguard_gate,
        (int)(sizeof(kMguardSp_mguard_gate) / sizeof(kMguardSp_mguard_gate[0])),
        kMguardSo_mguard_gate,
        (int)(sizeof(kMguardSo_mguard_gate) / sizeof(kMguardSo_mguard_gate[0])),
        "Zero-sync GPU Multilingual Vocab Guard Stage 1: optional previous-step speculative state "
        "commit, hidden-state projection against A_proj, EMA + winner-take-all hysteresis gating "
        "(with speculative tree chaining), and per-row RadSampleParams emission."
    },
};

enum { MGUARD_EXTRA_SCHEMA_COUNT = (int)(sizeof(kMguardExtraSchemas) / sizeof(kMguardExtraSchemas[0])) };

static inline const RadOpSchema* mguard_extra_schema_find(const char* op) {
    if (!op) return NULL;
    for (int i = 0; i < MGUARD_EXTRA_SCHEMA_COUNT; ++i) {
        if (strcmp(kMguardExtraSchemas[i].op, op) == 0) return &kMguardExtraSchemas[i];
    }
    return NULL;
}

#ifdef __cplusplus
struct MguardKernelSchemaSubset {
    const RadOpSchema* items[(int)RAD_OP_SCHEMA_COUNT + (int)MGUARD_EXTRA_SCHEMA_COUNT];
    int count;
};

static inline MguardKernelSchemaSubset mguard_build_kernel_schema_subset(
    const RadKernelInfo* kernels, int n_kernels) {
    bool seen_base[RAD_OP_SCHEMA_COUNT] = {};
    bool seen_extra[MGUARD_EXTRA_SCHEMA_COUNT] = {};
    for (int i = 0; i < n_kernels; ++i) {
        const RadOpSchema* sc = rad_op_schema_find(kernels[i].op);
        if (sc) {
            seen_base[(int)(sc - kRadOpSchemas)] = true;
            continue;
        }
        const RadOpSchema* ex = mguard_extra_schema_find(kernels[i].op);
        if (ex) {
            seen_extra[(int)(ex - kMguardExtraSchemas)] = true;
            continue;
        }
        fprintf(stderr, "radiance: kernel '%s' names op '%s' missing from schemas\n",
                kernels[i].name ? kernels[i].name : "?",
                kernels[i].op ? kernels[i].op : "?");
        abort();
    }
    MguardKernelSchemaSubset sub{};
    sub.count = 0;
    for (int i = 0; i < RAD_OP_SCHEMA_COUNT; ++i)
        if (seen_base[i]) sub.items[sub.count++] = &kRadOpSchemas[i];
    for (int i = 0; i < MGUARD_EXTRA_SCHEMA_COUNT; ++i)
        if (seen_extra[i]) sub.items[sub.count++] = &kMguardExtraSchemas[i];
    return sub;
}
#endif
