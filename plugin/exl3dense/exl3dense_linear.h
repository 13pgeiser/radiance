/* exl3dense_linear.h -- the second public contract of the exl3dense kernel library: the FUSED dense
 * EXL3 linear, `exl3_linear`.
 *
 * `exl3_dequant_bf16` answers "what is this weight", and its bf16 output carries the weight's own
 * rounding (measured 1.6e-3 relative L2 on random inputs, logs/night/ws-B-exllamav3-gemm.log). A
 * GEMM served from that output cannot meet a 1e-3 bound against exllamav3's operator. This op
 * decodes the trellis INSIDE the GEMM instead and reproduces exllamav3's rounding order, which is
 * what radiance's own EXL3 routed-expert ops do (vendor/radiance-exl3 docs/OPS-exl3.md
 * "moe_exl3_gate_up", kernels/exl3ref/ref.c), without their routing:
 *
 *   params   M, N, K, dtype ("exl3k2".."exl3k8"), codebook ("mul1"|"mcg"|"3inst")
 *   operands a(in f16|bf16 [M,K]), codes(w uK[N,K]), suh(w f16[1,K]), svh(w f16[N,1]),
 *            suh1(w f16[1,K] optional), y(out f16 [M,N])
 *
 * Per output row m and column n (n = b0 + r, b0 a block of 128, r < 128):
 *
 *   1. x[m][k] = f16(a[m][k] * s[k]), then x = f16(had128(x))          -- ONE rounding each step
 *   2. acc[r] = sum over k ascending of f32(x[m][k]) * What[b0 + r][k]  -- fp32, no FMA
 *   3. y[m][n] = f16(had128(acc)[r] * svh[n])                          -- f32 until this rounding
 *
 * What is the trellis-decoded weight in the rotated basis, an exact fp16 value held as f32
 * (exl3_decode_what_rows). s is suh, or suh1 for output rows in the upper half of a stacked
 * gate_up weight (as in exl3_dequant_bf16: rows [N/2, N) read suh1). Every output row of a 128-block
 * has the same s because N % 256 when suh1 is present, so N/2 falls on a block boundary.
 *
 * The op is named `exl3_dense`; the projection is a dense linear, which the file names are spelled
 * after. This mirrors kernels/exl3ref's `down` prologue/GEMM/epilogue (and gate_up's step 1) but writes
 * the f16 result the projection itself produces: the silu gate_up product, the h_rot hand-off and
 * the MoE routing operands are not part of a dense linear.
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

enum {
    EXL3DENSE_L_A = 0, EXL3DENSE_L_CODES, EXL3DENSE_L_SUH, EXL3DENSE_L_SVH,
    EXL3DENSE_L_SUH1, EXL3DENSE_L_Y, EXL3DENSE_L_N_OPD
};

/* The decode band's widest row tile and the prefill band's. The prefill kernel is the decode one
 * with a 32-row tile; both accumulate k ascending, so both give the same bits. */
enum { EXL3DENSE_LINEAR_DECODE_M = 16, EXL3DENSE_LINEAR_PREFILL_M = 32 };

/* One launch's operands. `a` is the activation's first element (f16 or bf16 by `a_dtype`), rows
 * `a_pitch` elements apart; `y` is f16 [M][N] dense. The rest are the canonical planes' first
 * byte, exactly as exl3_dequant_bf16 reads them. */
typedef struct Exl3LinearCall {
    const void*     a;
    uint32_t        a_dtype;        /* RAD_F16 or RAD_BF16 */
    int64_t         a_pitch;        /* elements between activation rows */
    const uint8_t*  codes;
    int64_t         codes_row_bytes;/* ceil(K * bits / 8) */
    const uint16_t* suh;
    const uint16_t* svh;
    const uint16_t* suh1;           /* [K] or null: the stacked gate_up's up-half input scales */
    uint16_t*       y;
    uint32_t        y_dtype;        /* RAD_F16, RAD_BF16 or RAD_F32 (a logits buffer) */
    int64_t         M, N, K;
    int             bits;
    int             codebook;
} Exl3LinearCall;

/* Read and validate the call from RadArgs. RAD_OK, or a negative RAD_E_* naming the refusal:
 * parameters, operand dtypes/ranks/shapes/strides, the 128-alignment rule, the suh1/N rule, and
 * the grid extents the device rows can reach. */
int exl3dense_linear_args(const RadArgs* a, Exl3LinearCall* out);

/* The host reference: steps 1-3 above, one 128-row output block at a time, in exl3_decode.c's
 * operation order. `wblk` is scratch of at least 128*K floats (What), `xr` at least K floats, `col`
 * at least 128 floats. Pure; no allocation. */
int exl3dense_linear_host(const Exl3LinearCall* c, float* wblk, float* xr, float* col);

/* The schema and the three rows (decode band, prefill band, host reference). */
int                exl3dense_linear_schema_count(void);
const RadOpSchema* exl3dense_linear_schema_at(int i);
int                exl3dense_linear_shape(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
/* The layout hook: the rows read the canonical EXL3 encoding as stored (RAD_E_UNSUPPORTED), and
 * refuse any other encoding by name at declare (RAD_E_DTYPE) -- the one weight form a dense EXL3
 * GEMM can read. Also checks that the plane an operand takes is the plane the op reads. */
int                exl3dense_linear_layout(const RadParam* p, int n_p, int operand,
                                           const RadEncoding* enc, const int* sel,
                                           const RadTensor* planes, int n_planes,
                                           RadLayout* out);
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
