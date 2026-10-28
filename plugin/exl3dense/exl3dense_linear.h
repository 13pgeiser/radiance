/* exl3dense_linear.h -- the public contract of the fused dense EXL3 linear, `exl3_dense`.
 *
 * `exl3_dequant_bf16` answers "what is this weight", and its bf16 output carries the weight's own
 * rounding (measured 1.6e-3 relative L2 on random inputs, logs/night/ws-B-exllamav3-gemm.log). A
 * GEMM served from that output cannot meet a 1e-3 bound against exllamav3's operator. This op
 * decodes the trellis INSIDE the GEMM instead and reproduces exllamav3's rounding order, which is
 * what radiance's own EXL3 routed-expert ops do (vendor/radiance-exl3 docs/OPS-exl3.md
 * "moe_exl3_gate_up", kernels/exl3ref/ref.c), without their routing:
 *
 *   params   M, N, K, dtype ("exl3k2".."exl3k8" or "u2".."u8"), codebook ("mul1"|"mcg"|"3inst")
 *   operands a(in bf16|f16 [M,K]), codes(w uK [N,K]), suh(w f16 [1,K]), svh(w f16 [N,1]),
 *            y(out bf16 [M,N] at y[m * y_pitch + n])
 *
 * Per output row m and column n (n = b0 + r, b0 a block of 128, r < 128):
 *
 *   1. x[m][k] = f16_rne(a[m][k] * suh[k]), then x = f16_rne(had128(x))     -- one rounding each
 *   2. acc[r] = sum over k ascending of f32(x[m][k]) * What[b0 + r][k]      -- fp32, no FMA
 *   3. y[m][n] = bf16_rne(had128(acc)[r] * svh[n])                          -- f32 until then
 *
 * What is the trellis-decoded weight in the rotated basis, an exact fp16 value held as f32
 * (exl3_decode_what_rows); the rotation and the scales are the container's f16 arithmetic, and only
 * the store's rounding is bf16 -- the dtype of every other activation in the graph, which is why the
 * op takes and produces bf16. This mirrors kernels/exl3ref's `down` prologue/GEMM/epilogue (and
 * gate_up's step 1) but writes the f16 result the projection itself produces: the silu gate_up
 * product, the h_rot hand-off and the MoE routing operands are not part of a dense linear.
 *
 * ============================================================ THE WEIGHT OPERANDS
 *
 * Three weight operands, one plane each. The layout hook (`exl3dense_linear_layout`) answers
 * RAD_E_DTYPE for anything that is not an `exl3` encoding or is not the role, dtype and block this
 * operand reads, and then, for the planes a TENSOR-PARALLEL DECLARATION can cut:
 *
 *   codes, svh  RAD_OK with the tag "exl3dense.slice" and a layout describing THIS RANK's rows of
 *               the plane: dense rows of the codes' core dtype (or f16), shape [rank_rows,
 *               cols], bytes = rank_rows * row_bytes, align 64. relayout copies those rows out of
 *               the plane bytes the loader staged (it stages this rank's share, as PlaneShare's
 *               rectangles) and unrelayout is its inverse. A sharded weight is a stored form that
 *               is not the container's, so the loader has to materialise it; saying "stored as is"
 *               for a slice is a lie the mapped tier then trips over.
 *   suh         RAD_E_UNSUPPORTED -- one f16 a column, one row: never cut by a row or column
 *               shard, so the plane is stored as it lies and the mapped tier stays legal.
 *
 * Nothing is rearranged: the bytes relayout writes are this rank's rows of the plane, unchanged.
 *
 * A STACKED gate_up's `suh.1` is not this op's input scale and there is no operand for it, so a
 * stacked weight's second half cannot be decoded correctly; the hook refuses a `suh.1` plane. No
 * EXL3 linear of the current model is stacked.
 *
 * N and K are this rank's slice and multiples of 128 (the two rotation blocks); the op refuses what
 * it cannot cut. A codebook or bits value it does not name is refused, never defaulted. The
 * arithmetic is the contract that a faster path must reproduce: -ffp-contract=off is a correctness
 * flag here, as everywhere in radiance.
 */
#ifndef EXL3DENSE_LINEAR_H
#define EXL3DENSE_LINEAR_H

#include "rad_abi.h"
#include "exl3_decode.h"
#include "exl3dense.h"

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define EXL3DENSE_LINEAR_OP "exl3_dense"

/* The stored form of the codes operand: this rank's canonical rows, dense, declared with a
 * PLUGIN-PRIVATE dtype. The dtype is the point, not the bytes (they are the container's, row for
 * row): a weight whose stored dtype the core cannot interpret is one it cannot read where it lies,
 * so the loader materialises it instead of mapping the container -- and the placement planner then
 * keeps it resident and the op resolves to a device row. That is how the engine's EXL3 library
 * serves on the card (vendor/radiance-exl3 kernels/exl3r4d: EXL3R4D_DT_TRELLIS = RAD_DT_PLUGIN_BASE
 * + 0 with its record relayout). Without it the weights stay in the mapped tier and the op is
 * placed on the host, whose reference is far too slow to serve.
 *
 * The kernel and the host reference only ever see bytes plus `ceil(K*bits/8)` from the parameters, so
 * the dtype is a storage declaration and nothing else. A caller that holds the canonical core `uK`
 * plane (a test, a tool) may pass that instead: the bytes are identical. */
enum { EXL3DENSE_DT_TRELLIS = RAD_DT_PLUGIN_BASE + 0 };

enum {
    EXL3DENSE_L_A = 0, EXL3DENSE_L_CODES, EXL3DENSE_L_SUH, EXL3DENSE_L_SVH,
    EXL3DENSE_L_Y, EXL3DENSE_L_N_OPD
};

/* The decode band's widest row tile and the prefill band's. The prefill kernel is the decode one
 * with a 32-row tile; both accumulate k ascending, so both give the same bits. */
enum { EXL3DENSE_LINEAR_DECODE_M = 16, EXL3DENSE_LINEAR_PREFILL_M = 32 };

/* One launch's operands. `a` is the activation's first element (f16 or bf16 by `a_dtype`), rows
 * `a_pitch` elements apart; `y` is f16 [M][N] at y[m * y_pitch + n], a view may be wider than N;
 * the rest are the canonical planes' first byte, read where they lie. */
typedef struct Exl3LinearCall {
    const void*     a;
    uint32_t        a_dtype;        /* RAD_F16 or RAD_BF16 */
    int64_t         a_pitch;        /* elements between activation rows */
    const uint8_t*  codes;
    int64_t         codes_row_bytes;/* ceil(K * bits / 8) */
    const uint16_t* suh;            /* [K] */
    const uint16_t* svh;            /* [N] */
    uint16_t*       y;              /* bf16 bits, or the low half of an f32 array when y_f32 */
    int             y_f32;          /* 1: the destination is f32 (the logits buffer) */
    int64_t         y_pitch;        /* row pitch of the y operand, >= N */
    int64_t         M, N, K;
    int             bits;
    int             codebook;
} Exl3LinearCall;

/* Read and validate the call from RadArgs. RAD_OK, or a negative RAD_E_* naming the refusal:
 * parameters, operand dtypes/ranks/shapes/strides, the 128-alignment rule, and the grid extents the
 * device rows can reach. */
int exl3dense_linear_args(const RadArgs* a, Exl3LinearCall* out);

/* The host reference: steps 1-3 above, one 128-row output block at a time, in exl3_decode.c's
 * operation order. `wblk` is scratch of at least 128*K floats (What), `xr` at least K floats, `col`
 * at least 128 floats. Pure; no allocation. */
int exl3dense_linear_host(const Exl3LinearCall* c, float* wblk, float* xr, float* col);

/* The schema and the three rows (decode band, prefill band, host reference). */
int                exl3dense_linear_schema_count(void);
const RadOpSchema* exl3dense_linear_schema_at(int i);
int                exl3dense_linear_shape(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
/* The layout hook: each weight operand takes ONE plane -- codes TILED [1x1] uK, suh TILED f16
 * [*x1], svh TILED f16 [1x*] -- of an exl3 encoding whose rotation and codebook are the geometry's;
 * anything else, including a declaration that takes several planes as one operand, is refused with
 * RAD_E_DTYPE at declare. codes and svh answer RAD_OK with this rank's dense rows as the stored form
 * (a tensor-parallel shard is such a slice), suh answers RAD_E_UNSUPPORTED (stored as it lies).
 * The two relayout hooks produce that form from the planes and are each other's inverse. */
int                exl3dense_linear_layout(const RadParam* p, int n_p, int operand,
                                           const RadEncoding* enc, const int* sel,
                                           const RadTensor* planes, int n_planes,
                                           RadLayout* out);
int                exl3dense_linear_relayout(const RadParam* p, int n_p, int operand,
                                             const RadEncoding* enc, const int* sel,
                                             const RadTensor* planes, int n_planes, void* dst,
                                             int64_t dst_bytes);
int                exl3dense_linear_unrelayout(const RadParam* p, int n_p, int operand,
                                               const RadEncoding* enc, const int* sel,
                                               const void* src, int64_t src_bytes,
                                               const RadTensor* planes, int n_planes);
int                exl3dense_linear_ref_launch(const RadArgs* a, RadStream stream);
int                exl3dense_linear_decode_launch(const RadArgs* a, RadStream stream);
int                exl3dense_linear_prefill_launch(const RadArgs* a, RadStream stream);

/* Per-instance host scratch (What 128*K + xr K + col 128 f32). init/fini are the host row's. */
int  exl3dense_linear_ref_init(const RadParam* p, int n_p, int rank, int world_size, void** out);
void exl3dense_linear_ref_fini(void* instance);

#ifdef __cplusplus
}
#endif

#endif  /* EXL3DENSE_LINEAR_H */
