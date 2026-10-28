/* exl3dense.h -- the exl3_dequant_bf16 contract of the exl3dense kernel library.
 *
 * The library's serving op is exl3dense_linear.h's `exl3_dense` (the trellis decoded inside the GEMM);
 * this header is the weight-as-bf16 op it grew out of, kept unchanged.
 *
 * The op is the dense counterpart of the EXL3 routed-expert kernels: one canonical EXL3 linear
 * weight, decoded in full (both normalised 128-block Hadamards and both per-channel scale
 * vectors, in exl3_decode.c's order), rounded once to bf16 [N, K]. The canonical planes are read
 * as stored; the library has no private weight layout.
 *
 * The schema is frozen with the serving architecture (WS-C):
 *
 *   params   N, K, dtype ("exl3k2".."exl3k8"), codebook ("mul1"|"mcg"|"3inst")
 *   operands codes(w uK[N,K]), suh(w f16[1,K]), svh(w f16[N,1]), suh1(w f16[1,K] optional),
 *            y(out bf16[N,K])
 *
 * suh1 is the STACKED gate_up's up-half input scales: rows [N/2, N) read it, rows [0, N/2) read
 * suh. Its presence requires N a multiple of 256. The current importer has no stacked EXL3
 * linear, so a caller normally passes it absent (a null RadTensor.data).
 *
 * N and K are this rank's slice and must be multiples of 128: every cut preserves complete
 * Hadamard blocks on both axes. A codebook or bits value the op does not name is refused, never
 * defaulted; `mul1` is the 0x83DCD12D codebook marker, not a multiplicative scalar.
 */
#ifndef EXL3DENSE_H
#define EXL3DENSE_H

#include "rad_abi.h"
#include "exl3_decode.h"

#include <stdint.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

#define EXL3DENSE_OP "exl3_dequant_bf16"

enum { EXL3DENSE_P_CODES = 0, EXL3DENSE_P_SUH, EXL3DENSE_P_SVH, EXL3DENSE_P_SUH1,
       EXL3DENSE_P_Y, EXL3DENSE_N_OPD };

/* K a dtype string names, or -1. "exl3k2".."exl3k8" are the encoding's (exl3_encoding.h) GEMM
 * dtype strings; K=1 has no string and no kernel. */
static inline int exl3dense_bits_from_dtype(const char* dtype) {
    const char* s;
    if (!dtype || strncmp(dtype, "exl3k", 5) != 0) return -1;
    s = dtype + 5;
    return s[0] >= '2' && s[0] <= '8' && s[1] == 0 ? s[0] - '0' : -1;
}

/* The dtype of a K-bit canonical codes plane: RAD_U2..RAD_U8, RAD_DT_INVALID outside 2..8. */
static inline uint32_t exl3dense_codes_dtype(int bits) {
    static const uint32_t dt[9] = { RAD_DT_INVALID, RAD_DT_INVALID, RAD_U2, RAD_U3, RAD_U4,
                                    RAD_U5, RAD_U6, RAD_U7, RAD_U8 };
    return bits >= 2 && bits <= 8 ? dt[bits] : (uint32_t)RAD_DT_INVALID;
}

/* The K bits a `dtype` parameter names: its own strings ("exl3k2".."exl3k8") or the core dtype
 * the codes plane is stored as ("u2".."u8"); -1 for anything else. The architecture may pass
 * either, and the joined weight's codes plane decides: the launch reads its dtype there. */
static inline int exl3dense_bits_from_param(const char* dtype) {
    const int k = exl3dense_bits_from_dtype(dtype);
    if (k >= 0) return k;
    const uint32_t dt = rad_dtype_parse(dtype);
    if (dt == RAD_DT_INVALID) return -1;
    for (int b = 2; b <= 8; ++b)
        if (exl3dense_codes_dtype(b) == dt) return b;
    return -1;
}

/* One launch's operands, packed once for the host reference and the device launch. All pointers
 * are the canonical planes' first byte; `codes_row_bytes` is ceil(K * bits / 8). */
typedef struct Exl3DenseCall {
    const uint8_t*  codes;
    int64_t         codes_row_bytes;
    const uint16_t* suh;      /* [K] */
    const uint16_t* svh;      /* [N] */
    const uint16_t* suh1;     /* [K] or null */
    uint16_t*       y;        /* [N][K] bf16 */
    int64_t         N, K;
    int             bits;     /* 2..8 */
    int             codebook; /* EXL3_CB_* */
} Exl3DenseCall;

/* Read and validate the call from RadArgs: parameter strings, operand dtypes/shapes/strides, the
 * 128-alignment rules and the suh1/N rule. RAD_OK, or a negative RAD_E_* naming the refusal. */
int exl3dense_args(const RadArgs* a, Exl3DenseCall* out);

/* The host oracle: the full decode of `c` into bf16, one 128-row block at a time, in
 * exl3_decode_rows' order. `blk` is scratch of at least 128*K floats. Pure; no allocation. */
int exl3dense_decode_host(const Exl3DenseCall* c, float* blk);

/* The schema table and the two launches. */
int                exl3dense_schema_count(void);
const RadOpSchema* exl3dense_schema_at(int i);
int                exl3dense_shape(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int                exl3dense_ref_launch(const RadArgs* a, RadStream stream);
int                exl3dense_device_launch(const RadArgs* a, RadStream stream);

/* Per-instance host scratch (the 128*K f32 block). init/fini are the host row's; the device row
 * has none. */
int  exl3dense_ref_init(const RadParam* p, int n_p, int rank, int world_size, void** out);
void exl3dense_ref_fini(void* instance);

#ifdef __cplusplus
}
#endif

#endif  /* EXL3DENSE_H */
