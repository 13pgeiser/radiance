/* exl3i_abi.h -- the interface of EXL3-V3's dense linear, `exl3i_dense`: its schema, its operand positions, the
 * weight planes it reads (include/exl3i_encoding.h), and one parse of its geometry. Header-only C.
 *
 * THE OP. exl3_dense's arithmetic (include/exl3_abi.h) over an exl3i weight: per row m, a[m] scaled by suh (suh.1 for
 * the second half when the optional suh.1 operand is present) and rotated, times W_hat (the trellis decoded at rate
 * m / 16 in the codebook `codebook`), rotated back and scaled by svh; bf16 / f16 / f32 out. A separate op, not new
 * dtypes of exl3_dense: the V1 / V2 rows (exl3r4d, exl3dense) and their schema stay as they are.
 *
 * Parameters: M (rows), N, K, rate (exl3i_rate_str's canonical text: "2.25", "0.5", "4"), codebook ("mul1" |
 * "mul1i8" | "mul1i4"), act (include/exl3_act.h; absent = "f16"). Operands: a, record, suh, svh, suh1 (optional, last),
 * y. Version 2: codebook mul1i4 and the a4g<N> act modes.
 *
 * Both sides check EXL3I_IFACE_VERSION; bump it on any change below. */
#ifndef EXL3I_ABI_H
#define EXL3I_ABI_H

#include "rad_abi.h"
#include "rad_plugin.h"
#include "exl3i_encoding.h"
#include "exl3_act.h"

#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

#ifndef EXL3I_IFACE_VERSION
#define EXL3I_IFACE_VERSION 2
#endif

#define EXL3I_OP_NT "exl3i_dense"

/* operand positions */
enum { EXL3I_OPD_A = 0, EXL3I_OPD_RECORD = 1, EXL3I_OPD_SUH = 2, EXL3I_OPD_SVH = 3, EXL3I_OPD_SUH1 = 4,
       EXL3I_OPD_Y = 5, EXL3I_N_OPD = 6 };

static inline int exl3i_schema_count(void) { return 1; }

static inline const RadOpSchema* exl3i_schema_at(int i) {
    static const RadParamSpec p_nt[] = {
        { "M",        RAD_P_INT, RAD_REQUIRED, RAD_PROLE_NONE },
        { "N",        RAD_P_INT, RAD_REQUIRED, RAD_PROLE_NONE },
        { "K",        RAD_P_INT, RAD_REQUIRED, RAD_PROLE_NONE },
        { "rate",     RAD_P_STR, RAD_REQUIRED, RAD_PROLE_NONE },
        { "codebook", RAD_P_STR, RAD_REQUIRED, RAD_PROLE_NONE },
        { "act",      RAD_P_STR, RAD_OPTIONAL, RAD_PROLE_NONE },
    };
    static const RadOperandSpec nt_opd[EXL3I_N_OPD] = {
        { "a",      RAD_OPD_IN,     0 },
        { "record", RAD_OPD_WEIGHT, 0 },
        { "suh",    RAD_OPD_WEIGHT, 0 },
        { "svh",    RAD_OPD_WEIGHT, 0 },
        { "suh1",   RAD_OPD_WEIGHT, 1 },
        { "y",      RAD_OPD_OUT,    0 },
    };
    static const RadOpSchema s[1] = {
        { EXL3I_OP_NT, p_nt, (int)(sizeof p_nt / sizeof p_nt[0]), nt_opd, EXL3I_N_OPD,
          "EXL3-V3 dense linears (exl3i weights: any rate in 1/8 steps, mul1 / mul1i8 / mul1i4): per row, a[m] scaled by suh "
          "(suh.1 for the second half when present) and rotated, times W_hat, rotated back and scaled by svh -- "
          "exl3_dense's arithmetic. include/exl3i_abi.h." },
    };
    return i == 0 ? &s[0] : 0;
}

typedef struct Exl3iGeom {
    int64_t M, N, K;
    int     m, cb;     /* rate m / 16, EXL3I_CB_* */
    Exl3Act act;
} Exl3iGeom;

/* RAD_OK, or: RAD_E_SCHEMA a required parameter absent; RAD_E_DTYPE a rate, codebook or act this interface has no
 * name for; RAD_E_SHAPE K or N not a positive multiple of 128, or M < 1. Every implementation parses through this. */
static inline int exl3i_geom_parse(const RadParam* p, int n_p, Exl3iGeom* g) {
    static const char* const req[] = { "M", "N", "K", "rate", "codebook" };
    const char* rt = rad_param_gets(p, n_p, "rate", 0);
    const char* cb = rad_param_gets(p, n_p, "codebook", 0);
    const char* ac = rad_param_gets(p, n_p, "act", 0);
    int c;
    memset(g, 0, sizeof *g);
    for (c = 0; c < (int)(sizeof req / sizeof req[0]); ++c)
        if (!rad_param_find(p, n_p, req[c])) return RAD_E_SCHEMA;
    if (!rt || !cb) return RAD_E_SCHEMA;
    g->m = exl3i_rate_parse(rt);
    g->cb = exl3i_codebook_from_name(cb);
    if (g->m < 0 || g->cb < 0) return RAD_E_DTYPE;
    if (exl3_act_parse(ac ? ac : "f16", &g->act) != 0) return RAD_E_DTYPE;
    g->N = rad_param_geti(p, n_p, "N", 0);
    g->K = rad_param_geti(p, n_p, "K", 0);
    if (g->K < 1 || g->K % 128 || g->N < 1 || g->N % 128) return RAD_E_SHAPE;
    g->M = rad_param_getdim(p, n_p, "M", 0);
    if (g->M < 1) return RAD_E_SHAPE;
    return RAD_OK;
}

#ifdef __cplusplus
}  /* extern "C" */
#endif

#endif  /* EXL3I_ABI_H */
