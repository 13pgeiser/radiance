/* exl3_abi.h -- the interface of the dense EXL3 linear, `exl3_dense` (gemm_exl3_nt): its schema, its operand
 * positions, the weight planes it reads, and one parse of its geometry. Header-only C. The encoding itself is
 * include/exl3_encoding.h.
 *
 * Every library that implements `exl3_dense` must declare the same schema (the loader refuses a second plugin
 * declaring it differently); exl3r4d exports exl3_schema_at(), exl3dense declares the same one.
 *
 * THE OP. Per row m: a[m] scaled by suh (suh.1 for the weight's second half when the optional `suh.1` operand is
 * present: a stacked gate_up's halves, rows [0, N/2) with suh, rows [N/2, N) with suh.1) and rotated (128-point
 * Hadamard blocks), times W_hat (the trellis-decoded weight), rotated back and scaled by svh; bf16 / f16 / f32 out.
 * M rows are the tokens. `suh.1` is the last weight operand and OPTIONAL (a null RadTensor.data when the weight has
 * no plane 3), so a 3-weight declaration (codes, suh, svh) and a 4-weight one (codes, suh, svh, suh.1) both serve.
 *
 * Both sides check EXL3_IFACE_VERSION; bump it on any change below. Versions 1-7 were the routed-expert (MoE) ops
 * of the library this was cut from; 8 added this dense op, which is all that remains; 9 added the parameter "act",
 * the weight's activation mode (include/exl3_act.h: "f16", "a8t", "a8g<N>"), which the architecture passes on every
 * declaration and a kernel row constrains to the modes it computes.
 */
#ifndef EXL3_ABI_H
#define EXL3_ABI_H

#include "rad_abi.h"
#include "rad_plugin.h"
#include "exl3_encoding.h"
#include "exl3_act.h"

#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

#ifndef EXL3_IFACE_VERSION
#define EXL3_IFACE_VERSION 9
#endif

enum { EXL3_NT = 8 };   /* the op id exl3_positions() / exl3_geom_parse() take (8: its number in the old list) */

/* The planes. EXL3_P_DN_* are the old fused ops' slots, never present here (kept so the arrays keep their shape). */
enum { EXL3_P_CODES = 0, EXL3_P_SUH = 1, EXL3_P_SUH1 = 2, EXL3_P_SVH = 3, EXL3_P_DN_SUH = 4,
       EXL3_P_DN_CODES = 5, EXL3_P_DN_SVH = 6, EXL3_N_P = 7 };
enum { EXL3_MAX_CLS = 4 };

/* Where each operand sits: plane[0][p] is plane p's operand (-1: absent); classes past n_cls are -1. */
typedef struct Exl3Positions {
    int x, sorted, offset, y, n_opd, n_cls;
    int plane[EXL3_MAX_CLS][EXL3_N_P];
    int ids;
} Exl3Positions;

static inline const Exl3Positions* exl3_positions(int op) {
#define EXL3_NO_CLASS { -1, -1, -1, -1, -1, -1, -1 }
    static const Exl3Positions nt = { 0, -1, -1, 5, 6, 1, { { 1, 2, 4, 3, -1, -1, -1 },
                                                            EXL3_NO_CLASS, EXL3_NO_CLASS, EXL3_NO_CLASS }, -1 };
#undef EXL3_NO_CLASS
    (void)op;
    return &nt;
}

#define EXL3_OP_NT "exl3_dense"

/* The schema; a plugin's rad_kernel_schema_count / rad_kernel_schema_at answer with it. */
static inline int exl3_schema_count(void) { return 1; }

static inline const RadOpSchema* exl3_schema_at(int i) {
    static const RadParamSpec p_nt[] = {
        { "M",        RAD_P_INT, RAD_REQUIRED, RAD_PROLE_NONE },
        { "N",        RAD_P_INT, RAD_REQUIRED, RAD_PROLE_NONE },
        { "K",        RAD_P_INT, RAD_REQUIRED, RAD_PROLE_NONE },
        { "dtype",    RAD_P_STR, RAD_REQUIRED, RAD_PROLE_NONE },
        { "codebook", RAD_P_STR, RAD_REQUIRED, RAD_PROLE_NONE },
        { "act",      RAD_P_STR, RAD_OPTIONAL, RAD_PROLE_NONE },   /* v9: exl3_act.h; absent = "f16" */
    };
    static const RadOperandSpec nt_opd[6] = {
        { "a",     RAD_OPD_IN,     0 },
        { "codes", RAD_OPD_WEIGHT, 0 },
        { "suh",   RAD_OPD_WEIGHT, 0 },
        { "svh",   RAD_OPD_WEIGHT, 0 },
        { "suh1",  RAD_OPD_WEIGHT, 1 },
        { "y",     RAD_OPD_OUT,    0 },
    };
    static const RadOpSchema s[1] = {
        { EXL3_OP_NT, p_nt, (int)(sizeof p_nt / sizeof p_nt[0]), nt_opd, 6,
          "EXL3 dense linears: per row, a[m] scaled by suh (suh.1 for the second half when the optional "
          "suh.1 operand is present: a stacked weight's rows [0, N/2) with suh, [N/2, N) with suh.1) and "
          "rotated, times W_hat, rotated back and scaled by svh, bf16 -- moe_exl3_down's arithmetic over one "
          "weight, no routing. docs/OPS-exl3.md." },
    };
    return i == 0 ? &s[0] : 0;
}

/* THE PLANES, as the container holds them (the canonical `exl3` encoding), [rows, cols] = the weight's [N, K]:
 *   codes  uK  [N, K]   element (i, j) = the K-bit trellis symbol of W_hat[i][j], LSB-first rows
 *   suh    f16 [1, K]   input scales (suh.1 likewise, the second half's)
 *   svh    f16 [N, 1]   output scales
 * A reader takes the scales by element count. What a device row stores is its own business (its layout hook). */
static inline void exl3_plane_extents(int64_t rows, int64_t cols, int p, int64_t* r, int64_t* c) {
    *r = p == EXL3_P_SUH || p == EXL3_P_SUH1 ? 1 : rows;
    *c = p == EXL3_P_SVH ? 1 : cols;
}

typedef struct Exl3Geom {
    int     op;             /* the two-class op: EXL3_DOWN, EXL3_GATE_UP, EXL3_PREP_GU, EXL3_GU_DN (a _mod4 op's base) */
    int     gate_up;        /* 1 for gate_up AND prep_gu (stacked: suh and suh.1), 0 for down */
    int64_t M;              /* tokens (a shape hook reads a range's high bound) */
    int64_t n_expert, top_k;
    int     bits, codebook; /* K and EXL3_CB_* */
    int     n_class;        /* 2 with the odd tables, 1 without; 4 for a _mod4 op */
    int     h_rot;          /* 1: h crosses rotated (gate_up writes, down reads, down's step 1) */
    int     a_rot;          /* gate_up: 1 when `a` is prep_gu's xr */
    int64_t rows[EXL3_MAX_CLS], cols[EXL3_MAX_CLS];   /* class c's weight [rows, cols], c < n_class (prep_gu: rows 0,
                                                       * it has no N); past n_class, class 0's */
    int64_t x_cols;         /* max(cols): the token input's width (gate_up a_rot = 1: xr is 2 * x_cols) */
    int64_t y_cols;         /* the output's width: max(rows)/2 gate_up, max(rows) down, 2 * x_cols prep_gu */
} Exl3Geom;

/* RAD_OK, or: RAD_E_SCHEMA a required parameter absent; RAD_E_DTYPE a dtype or codebook this interface has no
 * name for; RAD_E_SHAPE K or N not a positive multiple of 128, or M < 1. Every implementation parses through this,
 * so a device row can never accept a geometry its reference refuses. */
static inline int exl3_geom_parse(const RadParam* p, int n_p, int op, int two_classes, Exl3Geom* g) {
    static const char* const req[] = { "M", "N", "K", "dtype", "codebook" };
    const char* dt = rad_param_gets(p, n_p, "dtype", 0);
    const char* cb = rad_param_gets(p, n_p, "codebook", 0);
    const int64_t N = rad_param_geti(p, n_p, "N", 0), K = rad_param_geti(p, n_p, "K", 0);
    int c;
    (void)two_classes;
    memset(g, 0, sizeof *g);
    for (c = 0; c < (int)(sizeof req / sizeof req[0]); ++c)
        if (!rad_param_find(p, n_p, req[c])) return RAD_E_SCHEMA;
    if (!dt || !cb) return RAD_E_SCHEMA;   /* present, but not as strings */
    g->bits = exl3_gemm_bits(dt);
    g->codebook = exl3_codebook_from_name(cb);
    if (g->bits < 0 || g->codebook < 0) return RAD_E_DTYPE;
    if (K < 1 || K % EXL3_HAD) return RAD_E_SHAPE;
    if (N < 1 || N % EXL3_HAD) return RAD_E_SHAPE;
    g->op = op; g->M = rad_param_getdim(p, n_p, "M", 0);
    if (g->M < 1) return RAD_E_SHAPE;
    g->n_expert = 1; g->top_k = 1; g->n_class = 1;
    for (c = 0; c < EXL3_MAX_CLS; ++c) { g->rows[c] = N; g->cols[c] = K; }
    g->x_cols = K; g->y_cols = N;
    return RAD_OK;
}

#ifdef __cplusplus
}  /* extern "C" */
#endif

#endif  /* EXL3_ABI_H */
