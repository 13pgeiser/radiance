/* rows.c -- exl3i, the gfx1201 kernel library for EXL3-V3's dense linear (exl3i_dense): its identity, its row, the
 * shape hook.
 *
 * Refused at selection, by constraint: a codebook other than mul1 / mul1i8, act other than f16, K or N not a multiple
 * of 128; by the shape hook and at launch: a rate exl3i_rate_parse refuses (1/8 steps, 0.125 .. 8); at declare, by the
 * layout hook: an encoding whose rate, codebook or shape is not the op's; at launch (nt.c): the same again plus N % 256
 * with suh.1 and the alignments. */
#include "exl3i.h"
#include "rad_abi_layout.h"

#include <string.h>

static void desc(RadOpdDesc* d, uint32_t dt, uint32_t rank, const int64_t* shape, uint32_t fill) {
    memset(d, 0, sizeof *d);
    d->dtype = dt;
    d->rank = rank;
    for (uint32_t r = 0; r < rank; ++r) d->shape[r] = shape[r];
    d->fill = fill;
    d->idx_const = -1;
}

/* The operands as a tool synthesises them: a [M, K], the record as the container's plane (u32 [N/16, (K/16) m/2]: any
 * words are a valid trellis), suh / suh.1 [K], svh [N], y [M, N] f16. */
static int nt_shape(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    Exl3iGeom g;
    if (exl3i_geom_parse(p, n_p, &g) != RAD_OK) return RAD_E_UNSUPPORTED;
    if (operand < 0 || operand >= EXL3I_N_OPD || !out) return RAD_E_SHAPE;
    RadOpdDesc v[EXL3I_N_OPD];
    desc(&v[EXL3I_OPD_A], RAD_F16, 2, (int64_t[]){ g.M, g.K }, RAD_FILL_NORMAL);
    desc(&v[EXL3I_OPD_RECORD], RAD_U32, 2, (int64_t[]){ g.N / 16, exl3i_row_words(g.K, g.m) }, RAD_FILL_INDEX);
    v[EXL3I_OPD_RECORD].idx_max = (int64_t)1 << 32;
    desc(&v[EXL3I_OPD_SUH], RAD_F16, 1, (int64_t[]){ g.K }, RAD_FILL_NORMAL);
    desc(&v[EXL3I_OPD_SVH], RAD_F16, 1, (int64_t[]){ g.N }, RAD_FILL_NORMAL);
    desc(&v[EXL3I_OPD_SUH1], RAD_F16, 1, (int64_t[]){ g.K }, RAD_FILL_NORMAL);
    desc(&v[EXL3I_OPD_Y], RAD_F16, 2, (int64_t[]){ g.M, g.N }, RAD_FILL_NORMAL);
    *out = v[operand];
    return RAD_OK;
}
static int nt_launch(const RadArgs* a, RadStream s) { return exl3i_nt_launch(a, s); }
static int64_t nt_scratch(const RadArgs* a) { return exl3i_nt_scratch(a); }

static const RadConstraint c_nt[] = {
    RAD_CGE("M", 1),
    RAD_CIN("codebook", "mul1 mul1i8"),
    RAD_CIN("act", "f16"),      /* the f16 WMMA row; the int8 activation modes are other rows' */
    RAD_CDIV("K", 128),
    RAD_CDIV("N", 128),
};
#define N_NT (int)(sizeof c_nt / sizeof c_nt[0])

static const RadKernelInfo k_rows[] = {
    {
        .name = "exl3i_gemm_nt", .op = EXL3I_OP_NT, .family = "gemm",
        .computes = "EXL3-V3 dense linear: exl3r4d_gemm_nt's arithmetic (a x suh / suh.1 rotated, trellis decode in "
                    "registers, f16 WMMA, output rotation, x svh, bf16 / f16 / f32 y; T2 two-pass prefill) with the "
                    "decode at any rate m / 16 (integer K exl3r4d's plan, fractional and sub-1 a run-time plan) in "
                    "mul1 or its int8-rounded form mul1i8",
        .shape = "any M; K % 128, N % 128 (N % 256 with suh.1); rates 0.125 .. 8 in 1/8 steps",
        .dtypes = "exl3i (rate=, codebook= mul1 | mul1i8); a f16 or bf16; y bf16, f16 or f32",
        .domain = RAD_DOMAIN_DEVICE, .priority = 100,
        .constraints = c_nt, .n_constraints = N_NT,
        .launch = nt_launch, .scratch = nt_scratch,
        .layout = exl3i_nt_layout, .relayout = exl3i_nt_relayout, .opd_shape = nt_shape,
        .unrelayout = exl3i_nt_unrelayout,
    },
};

#ifndef EXL3I_BUILD_TARGET
#define EXL3I_BUILD_TARGET "gfx1201"
#endif
#ifndef EXL3I_BUILD_ID
#define EXL3I_BUILD_ID "unknown"
#endif

static const RadPluginInfo k_info = {
    RAD_PLUGIN_KERNEL, "exl3i", "0.1.0",
    "EXL3-V3's dense linear (exl3i_dense) on gfx1201: any rate in 1/8 steps, mul1 / mul1i8, f16 WMMA (build "
    EXL3I_BUILD_ID ")",
    EXL3I_BUILD_TARGET,
};

uint32_t             rad_plugin_abi_version(void) { return RAD_ABI_VERSION; }
RAD_PLUGIN_ABI_LAYOUT_EXPORT
const RadPluginInfo* rad_plugin_info(void) { return &k_info; }

int                rad_kernel_schema_count(void) { return exl3i_schema_count(); }
const RadOpSchema* rad_kernel_schema_at(int i) { return exl3i_schema_at(i); }
int                rad_kernel_count(void) { return (int)(sizeof k_rows / sizeof k_rows[0]); }
const RadKernelInfo* rad_kernel_at(int i) { return i >= 0 && i < rad_kernel_count() ? &k_rows[i] : 0; }

/* as exl3r4d's row: reads its operands and its scratch slice, keeps nothing between launches */
int rad_kernel_concurrent(int i) { return i >= 0 && i < rad_kernel_count(); }
