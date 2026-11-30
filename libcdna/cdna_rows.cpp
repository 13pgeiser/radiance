/* cdna_rows.cpp -- the libcdna row table: op schemas, kernel rows, tuning axes, and plugin entry
 * points for AMD CDNA1 (gfx908, Instinct MI100, Wave64).
 *
 * Pure host C++ (no HIP).
 */

#include "cdna_plugin.h"
#include "rad_abi_layout.h"

#ifndef CDNA_BUILD_TARGET
#define CDNA_BUILD_TARGET "gfx908"
#endif

#include <dirent.h>

#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#define ROW(a)   (a), (int)(sizeof(a) / sizeof((a)[0]))
#define NELEM(a) ((int)(sizeof(a) / sizeof((a)[0])))

#define P_INT(k)   { (k), RAD_P_INT, RAD_REQUIRED }
#define P_INTO(k)  { (k), RAD_P_INT, RAD_OPTIONAL }
#define P_INTD(k)  { (k), RAD_P_INT, RAD_DERIVED }
#define P_CHUNK(k) { (k), RAD_P_INT, RAD_DERIVED, RAD_PROLE_SEQ_CHUNK }
#define P_STR(k)   { (k), RAD_P_STR, RAD_REQUIRED }
#define P_STRO(k)  { (k), RAD_P_STR, RAD_OPTIONAL }
#define P_F64(k)   { (k), RAD_P_F64, RAD_REQUIRED }
#define P_F64O(k)  { (k), RAD_P_F64, RAD_OPTIONAL }

#define C_EQ(k, v)  { (k), RAD_C_EQ,  (long long)(v), nullptr }
#define C_LE(k, v)  { (k), RAD_C_LE,  (long long)(v), nullptr }
#define C_GE(k, v)  { (k), RAD_C_GE,  (long long)(v), nullptr }
#define C_DIV(k, v) { (k), RAD_C_DIV, (long long)(v), nullptr }
#define C_IN(k, s)  { (k), RAD_C_IN,  0, (s) }

#define NOTUNE nullptr, 0, nullptr
#define SCHEMA(op, p, o, doc) { (op), ROW(p), ROW(o), (doc) }

/* ================================================================== schemas
 *
 * Every schema matches libref's positional parameter and operand specification slot for slot.
 */

/* --- norms and elementwise --- */
static const RadParamSpec pRmsNorm[] = {
    P_INT("M"), P_INT("n"), P_F64("eps"), P_STR("dtype"), P_F64O("wadd"), P_F64O("mult")
};
static const RadOperandSpec oRmsNorm[] = {
    { "x", RAD_OPD_IN, 0 }, { "w", RAD_OPD_WEIGHT, 1 }, { "y", RAD_OPD_OUT, 0 }
};

static const RadParamSpec pLayernorm[] = {
    P_INT("M"), P_INT("n"), P_F64("eps"), P_STR("dtype")
};
static const RadOperandSpec oLayernorm[] = {
    { "x", RAD_OPD_IN, 0 }, { "w", RAD_OPD_WEIGHT, 0 },
    { "b", RAD_OPD_WEIGHT, 1 }, { "y", RAD_OPD_OUT, 0 }
};

static const RadParamSpec pAdd[] = {
    P_INT("M"), P_INT("n"), P_STR("dtype"), P_F64O("div")
};
static const RadParamSpec pMnDtype[] = {
    P_INT("M"), P_INT("n"), P_STR("dtype")
};
static const RadParamSpec pMnCap[] = {
    P_INT("M"), P_INT("n"), P_F64("cap"), P_STR("dtype")
};
static const RadOperandSpec oBinary[] = {
    { "a", RAD_OPD_IN, 0 }, { "b", RAD_OPD_IN, 0 }, { "y", RAD_OPD_OUT, 0 }
};
static const RadOperandSpec oUnary[] = {
    { "x", RAD_OPD_IN, 0 }, { "y", RAD_OPD_OUT, 0 }
};
static const RadOperandSpec oGateUp[] = {
    { "gate_up", RAD_OPD_IN, 0 }, { "y", RAD_OPD_OUT, 0 }
};

static const RadParamSpec pActMul[] = {
    P_INT("M"), P_INT("n"), P_STR("act"), P_STR("dtype")
};

static const RadParamSpec pCast[] = {
    P_INT("M"), P_INT("n"), P_STR("from"), P_STR("to")
};

static const RadParamSpec pScale[] = {
    P_INT("M"), P_INT("n"), P_STR("dtype")
};
static const RadOperandSpec oScale[] = {
    { "x", RAD_OPD_IN, 0 }, { "s", RAD_OPD_WEIGHT, 0 }, { "y", RAD_OPD_OUT, 0 }
};

static const RadParamSpec pFill[] = {
    P_INT("M"), P_INT("n"), P_STR("dtype"), P_F64O("value")
};
static const RadOperandSpec oFill[] = {
    { "y", RAD_OPD_OUT, 0 }
};

/* --- rotary, KV cache, embedding, gather/scatter --- */
/* rotary_offset and inverse (a rotated tail and its inverse rotation) are mirrored from libref;
 * only their defaults, 0 and 0, are served, as in libr3d. */
static const RadParamSpec pRope[] = {
    P_INT("M"), P_INT("head_dim"), P_INT("n_head"), P_INT("n_head_kv"),
    P_F64("theta"), P_F64("scale"), P_STR("mode"), P_INTO("rotary_dim"),
    P_STRO("sections"), P_F64O("yarn_factor"), P_F64O("yarn_low"),
    P_F64O("yarn_high"), P_F64O("yarn_magnitude"), P_STRO("ladder"),
    P_F64O("llama3_factor"), P_F64O("llama3_low"), P_F64O("llama3_high"),
    P_F64O("llama3_orig"), P_INTO("rotary_offset"), P_INTO("inverse")
};
static const RadOperandSpec oRope[] = {
    { "qkv", RAD_OPD_INOUT, 0 }, { "positions", RAD_OPD_IN, 0 }
};

static const RadParamSpec pGridEmbed[] = { P_INT("M"), P_INT("n"), P_INT("side"), P_STR("dtype") };
static const RadOperandSpec oGridEmbed[] = {
    { "x", RAD_OPD_INOUT, 0 }, { "table", RAD_OPD_WEIGHT, 0 }, { "coord", RAD_OPD_IN, 0 }
};
static const RadParamSpec pRopeTable[] = {
    P_INT("M"), P_INT("rot"), P_F64("theta"), P_F64("scale"), P_STR("dtype"),
    P_F64O("yarn_factor"), P_F64O("yarn_low"), P_F64O("yarn_high"), P_F64O("yarn_magnitude"),
    P_INTO("head_dim"), P_STRO("ladder")
};
static const RadOperandSpec oRopeTable[] = {
    { "positions", RAD_OPD_IN, 0 }, { "cos_sin", RAD_OPD_OUT, 0 }
};

/* --- gated delta net (Qwen 3.x linear attention); slot for slot libref's --- */
static const RadParamSpec pGdnConvPrep[] = {
    P_INT("M"), P_INT("head_k"), P_INT("head_v"), P_CHUNK("chunk"), P_INT("conv_width"),
    P_F64O("l2_eps"), P_F64O("softplus_thr")
};
static const RadOperandSpec oGdnConvPrep[] = {
    { "x", RAD_OPD_IN, 0 }, { "w", RAD_OPD_WEIGHT, 0 }, { "b", RAD_OPD_WEIGHT, 1 },
    { "A_log", RAD_OPD_WEIGHT, 0 }, { "dt_bias", RAD_OPD_WEIGHT, 0 },
    { "conv_state", RAD_OPD_INOUT, 0 }, { "cu", RAD_OPD_IN, 0 },
    { "a", RAD_OPD_IN, 1 }, { "b_gate", RAD_OPD_IN, 1 },
    { "cache_idx", RAD_OPD_IN, 1 }, { "has_init", RAD_OPD_IN, 1 },
    { "q", RAD_OPD_OUT, 0 }, { "k", RAD_OPD_OUT, 0 }, { "v", RAD_OPD_OUT, 0 },
    { "g", RAD_OPD_OUT, 0 }, { "beta", RAD_OPD_OUT, 0 }
};
static const RadParamSpec pGdnConvUpdate[] = {
    P_INT("q_len"), P_INT("head_k"), P_INT("head_v"), P_INT("conv_width"), P_INTO("max_query_len")
};
static const RadOperandSpec oGdnConvUpdate[] = {
    { "x", RAD_OPD_IN, 0 }, { "w", RAD_OPD_WEIGHT, 0 }, { "b", RAD_OPD_WEIGHT, 1 },
    { "conv_state", RAD_OPD_INOUT, 0 }, { "state_idx", RAD_OPD_IN, 0 },
    { "num_accepted", RAD_OPD_IN, 0 }, { "cu", RAD_OPD_IN, 0 },
    { "q", RAD_OPD_OUT, 0 }, { "k", RAD_OPD_OUT, 0 }, { "v", RAD_OPD_OUT, 0 }
};
static const RadParamSpec pGdnGatedRmsNorm[] = {
    P_INT("M"), P_INT("channels"), P_F64("eps"), P_STR("act")
};
static const RadOperandSpec oGdnGatedRmsNorm[] = {
    { "x", RAD_OPD_IN, 0 }, { "z", RAD_OPD_IN, 0 }, { "w", RAD_OPD_WEIGHT, 0 }, { "o", RAD_OPD_OUT, 0 }
};
static const RadParamSpec pGdnKktSolve[] = {
    P_INT("M"), P_INT("head_k"), P_CHUNK("chunk")
};
static const RadOperandSpec oGdnKktSolve[] = {
    { "k", RAD_OPD_IN, 0 }, { "beta", RAD_OPD_IN, 0 }, { "g", RAD_OPD_IN, 0 },
    { "cu", RAD_OPD_IN, 0 }, { "A", RAD_OPD_OUT, 0 }
};
static const RadParamSpec pGdnChunkScan[] = {
    P_INT("M"), P_INT("head_k"), P_INT("head_v"), P_CHUNK("chunk"), P_F64O("scale"),
    P_INTO("state_fp16")
};
static const RadOperandSpec oGdnChunkScan[] = {
    { "q", RAD_OPD_IN, 0 }, { "k", RAD_OPD_IN, 0 }, { "v", RAD_OPD_IN, 0 },
    { "A", RAD_OPD_IN, 0 }, { "g", RAD_OPD_IN, 0 }, { "beta", RAD_OPD_IN, 0 },
    { "h0", RAD_OPD_IN, 1 }, { "cu", RAD_OPD_IN, 0 },
    { "o", RAD_OPD_OUT, 0 }, { "ht", RAD_OPD_OUT, 1 },
    { "state_idx", RAD_OPD_IN, 1 }
};
static const RadParamSpec pGdnConvRecurrent[] = {
    P_INT("q_len"), P_INT("head_k"), P_INT("head_v"), P_INT("conv_width"), P_INTO("n_head_v"),
    P_F64O("scale"), P_F64O("eps"), P_F64O("l2_eps"), P_F64O("softplus_thr"), P_STRO("act"),
    P_INTO("state_fp16"), P_STRO("state_form")
};
static const RadOperandSpec oGdnConvRecurrent[] = {
    { "x", RAD_OPD_IN, 0 }, { "conv_w", RAD_OPD_WEIGHT, 0 }, { "conv_b", RAD_OPD_WEIGHT, 1 },
    { "conv_state", RAD_OPD_INOUT, 0 }, { "conv_idx", RAD_OPD_IN, 0 },
    { "a", RAD_OPD_IN, 0 }, { "b", RAD_OPD_IN, 0 },
    { "A_log", RAD_OPD_WEIGHT, 0 }, { "dt_bias", RAD_OPD_WEIGHT, 0 },
    { "state", RAD_OPD_INOUT, 0 }, { "state_idx", RAD_OPD_IN, 0 },
    { "num_accepted", RAD_OPD_IN, 0 }, { "cu", RAD_OPD_IN, 0 },
    { "z", RAD_OPD_IN, 0 }, { "norm_w", RAD_OPD_WEIGHT, 0 },
    { "o", RAD_OPD_OUT, 0 }, { "o_q", RAD_OPD_OUT, 1 }, { "o_scale", RAD_OPD_OUT, 1 }
};
static const RadParamSpec pGdnRecurrent[] = {
    P_INT("q_len"), P_INT("head_k"), P_INT("head_v"), P_INTO("n_head_v"), P_F64O("scale"),
    P_F64O("eps"), P_F64O("l2_eps"), P_F64O("softplus_thr"), P_STRO("act"), P_INTO("state_fp16"),
    P_STRO("state_form")
};
static const RadOperandSpec oGdnRecurrent[] = {
    { "q", RAD_OPD_IN, 0 }, { "k", RAD_OPD_IN, 0 }, { "v", RAD_OPD_IN, 0 },
    { "a", RAD_OPD_IN, 0 }, { "b", RAD_OPD_IN, 0 },
    { "A_log", RAD_OPD_WEIGHT, 0 }, { "dt_bias", RAD_OPD_WEIGHT, 0 },
    { "state", RAD_OPD_INOUT, 0 }, { "state_idx", RAD_OPD_IN, 0 },
    { "num_accepted", RAD_OPD_IN, 0 }, { "cu", RAD_OPD_IN, 0 },
    { "z", RAD_OPD_IN, 1 }, { "norm_w", RAD_OPD_WEIGHT, 1 },
    { "o", RAD_OPD_OUT, 0 },
    { "o_q", RAD_OPD_OUT, 1 }, { "o_scale", RAD_OPD_OUT, 1 },
};

static const RadParamSpec pKvStore[] = {
    P_INT("M"), P_INT("head_dim"), P_INT("n_head_kv"), P_INT("block_size"),
    P_STR("kv_dtype"), P_F64O("k_scale"), P_F64O("v_scale")
};
static const RadOperandSpec oKvStore[] = {
    { "k", RAD_OPD_IN, 0 }, { "v", RAD_OPD_IN, 0 },
    { "slot_mapping", RAD_OPD_IN, 0 }, { "kv_cache", RAD_OPD_INOUT, 0 }
};

static const RadParamSpec pEmbed[] = {
    P_INT("M"), P_INT("n_embd"), P_INT("n_vocab"), P_STR("dtype"),
    P_INTO("vocab_offset"), P_F64O("wscale"), P_F64O("mult")
};
static const RadOperandSpec oEmbed[] = {
    { "tokens", RAD_OPD_IN, 0 }, { "wte", RAD_OPD_WEIGHT, 0 }, { "x", RAD_OPD_OUT, 0 }
};

static const RadOperandSpec oGather[] = {
    { "x", RAD_OPD_IN, 0 }, { "idx", RAD_OPD_IN, 0 }, { "y", RAD_OPD_OUT, 0 }
};
static const RadOperandSpec oScatter[] = {
    { "v", RAD_OPD_IN, 0 }, { "idx", RAD_OPD_IN, 0 }, { "x", RAD_OPD_INOUT, 0 }
};

static const RadParamSpec pKvLenTrim[] = {
    P_INT("trim"), P_INT("max_seqs")
};
static const RadOperandSpec oKvLenTrim[] = {
    { "seqused", RAD_OPD_IN, 0 }, { "tail", RAD_OPD_IN, 0 }, { "out", RAD_OPD_OUT, 0 }
};

static const RadParamSpec pMulWeight[] = {
    P_INT("M"), P_INT("n"), P_STR("dtype"), P_INTO("scalar")
};
static const RadOperandSpec oMulWeight[] = {
    { "x", RAD_OPD_IN, 0 }, { "w", RAD_OPD_WEIGHT, 0 }, { "y", RAD_OPD_OUT, 0 }
};

static const RadParamSpec pPoolRows[] = {
    P_INT("M"), P_INT("n"), P_INT("k"), P_F64O("mult"), P_STR("dtype")
};

static const RadParamSpec pQkNormRope[] = {
    P_INT("M"), P_INT("head_dim"), P_INT("n_head"), P_INT("n_head_kv"),
    P_F64("theta"), P_F64("eps"), P_F64O("scale"), P_STRO("mode"),
    P_INTO("rotary_dim"), P_F64O("wadd"), P_INTO("v_norm"),
    P_STRO("sections"), P_STRO("comps")
};
static const RadOperandSpec oQkNormRope[] = {
    { "qkv",       RAD_OPD_INOUT,  0 },
    { "positions", RAD_OPD_IN,     1 },
    { "q_w",       RAD_OPD_WEIGHT, 1 },
    { "k_w",       RAD_OPD_WEIGHT, 1 }
};

static const RadParamSpec pQkvNormRope[] = {
    P_INT("M"), P_INT("head_dim"), P_INT("n_head"), P_INT("n_head_kv"),
    P_F64("theta"), P_F64("eps"), P_F64O("scale"), P_STRO("mode"),
    P_INTO("rotary_dim"), P_STRO("ladder"), P_F64O("wadd"),
    P_INTO("v_from_k"), P_INTO("v_norm"), P_STR("dtype")
};
static const RadOperandSpec oQkvNormRope[] = {
    { "q",         RAD_OPD_INOUT,  0 },
    { "k",         RAD_OPD_INOUT,  0 },
    { "v",         RAD_OPD_INOUT,  0 },
    { "positions", RAD_OPD_IN,     0 },
    { "q_w",       RAD_OPD_WEIGHT, 0 },
    { "k_w",       RAD_OPD_WEIGHT, 0 }
};

static const RadParamSpec pQkvNormRopeKv[] = {
    P_INT("M"), P_INT("head_dim"), P_INT("n_head"), P_INT("n_head_kv"),
    P_F64("theta"), P_F64("eps"), P_F64O("scale"), P_STRO("mode"),
    P_INTO("rotary_dim"), P_STRO("ladder"), P_F64O("wadd"),
    P_INTO("v_from_k"), P_STR("dtype"), P_INTO("v_norm"),
    P_INT("block_size"), P_STR("kv_dtype"), P_F64O("k_scale"), P_F64O("v_scale")
};
static const RadOperandSpec oQkvNormRopeKv[] = {
    { "q",            RAD_OPD_INOUT,  0 },
    { "k",            RAD_OPD_INOUT,  0 },
    { "v",            RAD_OPD_INOUT,  0 },
    { "positions",    RAD_OPD_IN,     0 },
    { "q_w",          RAD_OPD_WEIGHT, 0 },
    { "k_w",          RAD_OPD_WEIGHT, 0 },
    { "slot_mapping", RAD_OPD_IN,     0 },
    { "kv_cache",     RAD_OPD_INOUT,  0 }
};

static const RadParamSpec pRmsNormQuantI8[] = {
    P_INT("M"), P_INT("n"), P_F64("eps"), P_STR("dtype"), P_F64O("wadd")
};
static const RadOperandSpec oRmsNormQuantI8[] = {
    { "x",        RAD_OPD_IN,     0 },
    { "residual", RAD_OPD_INOUT,  1 },
    { "w",        RAD_OPD_WEIGHT, 0 },
    { "q",        RAD_OPD_OUT,    0 },
    { "scale",    RAD_OPD_OUT,    0 },
    { "out_bf16", RAD_OPD_OUT,    1 },
    { "w_post",   RAD_OPD_WEIGHT, 1 },
    { "scalar",   RAD_OPD_WEIGHT, 1 }
};

static const RadParamSpec pGeluMulQuantI8[] = {
    P_INT("M"), P_INT("n"), P_STR("dtype")
};
static const RadOperandSpec oGeluMulQuantI8[] = {
    { "gate_up",  RAD_OPD_IN,  0 },
    { "q",        RAD_OPD_OUT, 0 },
    { "scale",    RAD_OPD_OUT, 0 },
    { "out_bf16", RAD_OPD_OUT, 1 }
};

/* --- quantisation --- */
static const RadParamSpec pQuant[] = {
    P_INT("M"), P_INT("n"), P_INT("group"), P_STR("dtype")
};
/* quant_act_fp8's: libref's pQuantFp8, with the optional `ue8m0` (power-of-two scales). */
static const RadParamSpec pQuantFp8[] = {
    P_INT("M"), P_INT("n"), P_INT("group"), P_STR("dtype"), P_INTO("ue8m0")
};
/* gemm_nt_f32's: libref's pGemmNtF32, the weight f32 (the default) or bf16 by `w_dtype`. */
static const RadParamSpec pGemmNtF32[] = {
    P_INT("M"), P_INT("N"), P_INT("K"), P_STR("dtype"), P_STRO("w_dtype")
};
static const RadOperandSpec oQuantFp8[] = {
    { "x", RAD_OPD_IN, 0 }, { "q", RAD_OPD_OUT, 0 }, { "scale", RAD_OPD_OUT, 0 }
};
static const RadOperandSpec oQuantI8[] = {
    { "x", RAD_OPD_IN, 0 }, { "q", RAD_OPD_OUT, 0 },
    { "scale", RAD_OPD_OUT, 0 }, { "asum", RAD_OPD_OUT, 1 }
};

static const RadParamSpec pGatedQuant[] = {
    P_INT("M"), P_INT("n"), P_INT("group"), P_STR("dtype"), P_STRO("act")
};
static const RadOperandSpec oGatedQuant[] = {
    { "gate_up", RAD_OPD_IN, 0 }, { "q", RAD_OPD_OUT, 0 },
    { "scale", RAD_OPD_OUT, 0 }, { "out_bf16", RAD_OPD_OUT, 1 }
};

static const RadParamSpec pRmsQuantFp8[] = {
    P_INT("M"), P_INT("n"), P_F64("eps"), P_INT("group"), P_STR("dtype"), P_F64O("wadd")
};
static const RadOperandSpec oRmsQuantFp8[] = {
    { "x", RAD_OPD_IN, 0 }, { "residual", RAD_OPD_INOUT, 1 }, { "w", RAD_OPD_WEIGHT, 0 },
    { "q", RAD_OPD_OUT, 0 }, { "scale", RAD_OPD_OUT, 0 }, { "out_bf16", RAD_OPD_OUT, 1 }
};

static const RadOperandSpec oDequant[] = {
    { "q", RAD_OPD_IN, 0 }, { "scale", RAD_OPD_IN, 0 }, { "y", RAD_OPD_OUT, 0 }
};

/* --- gemm and vocab --- */
static const RadParamSpec pGemm[] = {
    P_INT("M"), P_INT("N"), P_INT("K"), P_STR("dtype")
};
static const RadOperandSpec oGemm[] = {
    { "a", RAD_OPD_IN, 0 }, { "b", RAD_OPD_WEIGHT, 0 }, { "y", RAD_OPD_OUT, 0 }
};

static const RadParamSpec pGemmBias[] = {
    P_INT("M"), P_INT("N"), P_INT("K"), P_STR("dtype"), P_STRO("act")
};
static const RadOperandSpec oGemmBias[] = {
    { "a",    RAD_OPD_IN,     0 },
    { "b",    RAD_OPD_WEIGHT, 0 },
    { "bias", RAD_OPD_WEIGHT, 0 },
    { "res",  RAD_OPD_IN,     1 },
    { "y",    RAD_OPD_OUT,    0 }
};

static const RadParamSpec pGemmQ[] = {
    P_INT("M"), P_INT("N"), P_INT("K"), P_INT("group"), P_STR("dtype"),
    P_INTO("pb1"), P_INTO("pb2"), P_INTO("split_n"), P_INTO("w_rb")
};
static const RadOperandSpec oGemmQ[] = {
    { "a", RAD_OPD_IN, 0 }, { "a_scale", RAD_OPD_IN, 1 },
    { "b", RAD_OPD_WEIGHT, 0 }, { "b_scale", RAD_OPD_WEIGHT, 0 },
    { "y", RAD_OPD_OUT, 0 }, { "a_sum", RAD_OPD_IN, 1 }, { "b_ref", RAD_OPD_WEIGHT, 1 }
};

static const RadParamSpec pGemmQGated[] = {
    P_INT("M"), P_INT("N"), P_INT("K"), P_INT("group"), P_STR("dtype"), P_STR("act")
};
static const RadOperandSpec oGemmQGated[] = {
    { "a", RAD_OPD_IN, 0 }, { "a_scale", RAD_OPD_IN, 0 }, { "b", RAD_OPD_WEIGHT, 0 },
    { "b_scale", RAD_OPD_WEIGHT, 0 }, { "q", RAD_OPD_OUT, 0 }, { "scale", RAD_OPD_OUT, 0 },
    { "out_bf16", RAD_OPD_OUT, 1 }
};

static const RadParamSpec pDflashConv[] = {
    P_INT("T"), P_INT("hidden_size"), P_INT("taps"), P_INT("group_size"), P_INT("NG"),
    P_INT("block_size"), P_STR("dtype")
};
static const RadOperandSpec oDflashConv[] = {
    { "x", RAD_OPD_IN, 0 }, { "delta", RAD_OPD_IN, 0 }, { "base", RAD_OPD_WEIGHT, 0 },
    { "out", RAD_OPD_OUT, 0 }
};

static const RadParamSpec pConvNhwc[] = {
    P_INT("M"), P_INT("cin"), P_INT("cout"), P_INT("k"), P_INT("stride"), P_STR("pad"),
    P_INT("up"), P_STR("dtype")
};
static const RadOperandSpec oConvNhwc[] = {
    { "x", RAD_OPD_IN, 0 }, { "w", RAD_OPD_WEIGHT, 0 }, { "b", RAD_OPD_WEIGHT, 0 },
    { "y", RAD_OPD_OUT, 0 }
};
static const RadParamSpec pSpaceDepth[] = {
    P_INT("M"), P_INT("cin"), P_INT("cout"), P_INT("ft"), P_STR("dtype")
};
static const RadOperandSpec oSpaceDepth[] = {
    { "x", RAD_OPD_IN, 0 }, { "y", RAD_OPD_INOUT, 0 }
};
static const RadParamSpec pGroupNorm[] = {
    P_INT("M"), P_INT("n"), P_INT("groups"), P_F64("eps"), P_STR("act"), P_STR("dtype")
};
static const RadOperandSpec oGroupNorm[] = {
    { "x", RAD_OPD_IN, 0 }, { "w", RAD_OPD_WEIGHT, 0 }, { "b", RAD_OPD_WEIGHT, 0 },
    { "mod", RAD_OPD_IN, 1 }, { "stats", RAD_OPD_INOUT, 0 }, { "y", RAD_OPD_OUT, 0 }
};

static const RadParamSpec pAttnCross[] = {
    P_INT("M"), P_INT("head_dim"), P_INT("gqa"), P_INT("causal"), P_STR("dtype"), P_F64O("scale")
};
static const RadOperandSpec oAttnCross[] = {
    { "q",          RAD_OPD_IN,  0 },
    { "k",          RAD_OPD_IN,  0 },
    { "v",          RAD_OPD_IN,  0 },
    { "cu_seqlens", RAD_OPD_IN,  0 },
    { "cu_k",       RAD_OPD_IN,  0 },
    { "out",        RAD_OPD_OUT, 0 }
};


/* --- image generation (Anima): libref/ref_registry.cpp's specs, slot for slot --- */
static const RadParamSpec pTimestep[] = {
    P_INT("M"), P_INT("n"), P_F64("scale"), P_F64("max_period"), P_INTO("round"),
    P_F64O("clamp_min"), P_INTO("curve"), P_STR("dtype")
};
static const RadOperandSpec oTimestep[] = {
    { "t", RAD_OPD_IN, 0 }, { "y", RAD_OPD_OUT, 0 }, { "table", RAD_OPD_WEIGHT, 1 }
};
static const RadParamSpec pRmsMod[] = {
    P_INT("M"), P_INT("n"), P_F64("eps"), P_INTO("gated"), P_STR("dtype"), P_F64O("wadd"),
    P_INTO("norm_once"), P_STRO("norm")
};
static const RadOperandSpec oRmsMod[] = {
    { "y", RAD_OPD_IN, 1 }, { "g", RAD_OPD_IN, 1 }, { "s", RAD_OPD_IN, 0 },
    { "w", RAD_OPD_WEIGHT, 1 }, { "cu_seqlens", RAD_OPD_IN, 0 }, { "x", RAD_OPD_INOUT, 0 },
    { "z", RAD_OPD_OUT, 0 }, { "colmap", RAD_OPD_IN, 1 }
};
static const RadParamSpec pGateAdd[] = {
    P_INT("M"), P_INT("n"), P_STR("dtype"), P_STRO("act")
};
static const RadOperandSpec oGateAdd[] = {
    { "y", RAD_OPD_IN, 0 }, { "g", RAD_OPD_IN, 0 }, { "cu_seqlens", RAD_OPD_IN, 0 },
    { "x", RAD_OPD_INOUT, 0 }
};
static const RadParamSpec pChanAffine[] = {
    P_INT("M"), P_INT("n"), P_STR("mul"), P_STR("add"), P_STR("mode"), P_STR("dtype"),
    P_INTO("round")
};
static const RadParamSpec pL2Norm[] = {
    P_INT("M"), P_INT("n"), P_STR("act"), P_STR("dtype"), P_INTO("round_length")
};
static const RadOperandSpec oL2Norm[] = {
    { "x", RAD_OPD_IN, 0 }, { "gamma", RAD_OPD_WEIGHT, 0 }, { "y", RAD_OPD_OUT, 0 }
};
static const RadParamSpec pLane[] = {
    P_INT("M"), P_INT("n"), P_INT("stride"), P_STR("dtype")
};
static const RadOperandSpec oLaneGather[] = {
    { "src", RAD_OPD_IN, 0 }, { "lane", RAD_OPD_IN, 0 }, { "cu_seqlens", RAD_OPD_IN, 0 },
    { "y", RAD_OPD_OUT, 0 }
};
static const RadOperandSpec oLaneStore[] = {
    { "src", RAD_OPD_IN, 0 }, { "lane", RAD_OPD_IN, 0 }, { "dst", RAD_OPD_INOUT, 0 }
};
static const RadOperandSpec oRandnLanes[] = {
    { "flags", RAD_OPD_IN, 0 }, { "seed", RAD_OPD_IN, 0 }, { "lane", RAD_OPD_IN, 0 },
    { "cu_seqlens", RAD_OPD_IN, 0 }, { "dst", RAD_OPD_INOUT, 0 }
};
static const RadOperandSpec oFlowEuler[] = {
    { "v", RAD_OPD_IN, 0 }, { "sigma", RAD_OPD_IN, 0 }, { "sigma_next", RAD_OPD_IN, 0 },
    { "cfg", RAD_OPD_IN, 0 }, { "pair", RAD_OPD_IN, 0 }, { "lane", RAD_OPD_IN, 0 },
    { "flags", RAD_OPD_IN, 0 }, { "seed", RAD_OPD_IN, 0 }, { "cu_seqlens", RAD_OPD_IN, 0 },
    { "inp_lat", RAD_OPD_IN, 1 }, { "inp_mask", RAD_OPD_IN, 1 }, { "state", RAD_OPD_INOUT, 0 },
    { "preview", RAD_OPD_INOUT, 1 }
};
static const RadParamSpec pIota[] = {
    P_INT("M"), P_INT("start"), P_INT("step"), P_INTO("period")
};
static const RadOperandSpec oIota[] = { { "y", RAD_OPD_OUT, 0 } };
static const RadParamSpec pCuRepeat[] = { P_INT("M"), P_INT("mult") };
static const RadOperandSpec oCuRepeat[] = { { "len", RAD_OPD_IN, 0 }, { "y", RAD_OPD_OUT, 0 } };

static const RadOperandSpec oGather2[] = {
    { "a", RAD_OPD_IN, 0 }, { "b", RAD_OPD_IN, 0 }, { "idx", RAD_OPD_IN, 0 }, { "y", RAD_OPD_OUT, 0 }
};

static const RadParamSpec pLogitsVocab[] = {
    P_INT("M"), P_INT("n_vocab"), P_INT("n_embd"), P_STR("dtype"), P_INT("vocab_offset"),
    P_INT("rows0"), P_INTO("rows1"), P_INTO("rows2"), P_INTO("rows3")
};
static const RadOperandSpec oLogitsVocab[] = {
    { "x", RAD_OPD_IN, 0 },
    { "w0", RAD_OPD_WEIGHT, 0 }, { "s0", RAD_OPD_WEIGHT, 0 }, { "ids0", RAD_OPD_WEIGHT, 0 },
    { "w1", RAD_OPD_WEIGHT, 1 }, { "s1", RAD_OPD_WEIGHT, 1 }, { "ids1", RAD_OPD_WEIGHT, 1 },
    { "w2", RAD_OPD_WEIGHT, 1 }, { "s2", RAD_OPD_WEIGHT, 1 }, { "ids2", RAD_OPD_WEIGHT, 1 },
    { "w3", RAD_OPD_WEIGHT, 1 }, { "s3", RAD_OPD_WEIGHT, 1 }, { "ids3", RAD_OPD_WEIGHT, 1 },
    { "vrow", RAD_OPD_WEIGHT, 0 }, { "logits", RAD_OPD_OUT, 0 }
};

static const RadParamSpec pLogits[] = {
    P_INT("M"), P_INT("n_vocab"), P_INT("n_embd"), P_STR("dtype")
};
static const RadOperandSpec oLogits[] = {
    { "x", RAD_OPD_IN, 0 }, { "lm_head", RAD_OPD_WEIGHT, 0 }, { "logits", RAD_OPD_OUT, 0 }
};

/* --- attention --- */
static const RadParamSpec pAttnPaged[] = {
    P_INT("q_len"), P_INT("head_dim"), P_INT("gqa"), P_INTD("block_size"), P_INT("causal"),
    P_INT("window"), P_STR("q_dtype"), P_STR("kv_dtype"), P_F64O("scale"), P_INTO("max_ctx"),
    P_INTO("n_head"), P_INTO("max_seqs"), P_INTO("prefill_fp8")
};
static const RadOperandSpec oAttnPaged[] = {
    { "q", RAD_OPD_IN, 0 }, { "kv_cache", RAD_OPD_IN, 0 }, { "block_table", RAD_OPD_IN, 0 },
    { "seqused", RAD_OPD_IN, 0 }, { "k_descale", RAD_OPD_IN, 1 }, { "v_descale", RAD_OPD_IN, 1 },
    { "cu_seqlens", RAD_OPD_IN, 1 }, { "out", RAD_OPD_OUT, 0 }
};

static const RadParamSpec pAttnDense[] = {
    P_INT("M"), P_INT("head_dim"), P_INT("gqa"), P_INT("causal"), P_STR("dtype"),
    P_F64O("scale"), P_INTO("max_seqlen"), P_INTO("window"), P_INTO("cu_div"),
    P_INTO("block"), P_INTO("window_right")
};
static const RadOperandSpec oAttnDense[] = {
    { "q",          RAD_OPD_IN,  0 },
    { "k",          RAD_OPD_IN,  0 },
    { "v",          RAD_OPD_IN,  0 },
    { "cu_seqlens", RAD_OPD_IN,  0 },
    { "out",        RAD_OPD_OUT, 0 }
};

/* --- sampler & DFlash --- */
static const RadParamSpec pRowTopk[] = {
    P_INT("M"), P_INT("N"), P_INT("R"), P_INTO("vocab_off"), P_STR("dtype")
};
static const RadOperandSpec oRowTopk[] = {
    { "x", RAD_OPD_IN, 0 }, { "idx", RAD_OPD_OUT, 0 },
    { "val", RAD_OPD_OUT, 0 }, { "pairs", RAD_OPD_OUT, 1 }
};

static const RadParamSpec pRowTopkMerge[] = {
    P_INT("M"), P_INT("R"), P_INT("world_size"), P_STR("dtype")
};
static const RadOperandSpec oRowTopkMerge[] = {
    { "gathered", RAD_OPD_IN, 0 }, { "idx", RAD_OPD_OUT, 0 }, { "val", RAD_OPD_OUT, 0 }
};

static const RadParamSpec pDflashSelect[] = {
    P_INT("M"), P_INT("steps"), P_INT("top_k"), P_INT("rank"), P_INT("n_vocab"),
    P_INTO("anchor_stride"), P_STR("dtype")
};
static const RadOperandSpec oDflashSelect[] = {
    { "cand", RAD_OPD_IN, 0 }, { "unary", RAD_OPD_IN, 0 }, { "hp", RAD_OPD_IN, 1 },
    { "anchor", RAD_OPD_IN, 0 }, { "pred", RAD_OPD_WEIGHT, 0 }, { "succ", RAD_OPD_WEIGHT, 0 },
    { "tokens", RAD_OPD_OUT, 0 }
};

static const RadParamSpec pMVocab[]  = { P_INT("M"), P_INT("n_vocab") };
static const RadParamSpec pMCand[]   = { P_INT("M"), P_INT("n_cand") };
static const RadParamSpec pPenal[]   = { P_INT("M"), P_INT("n_vocab"), P_INTO("vocab_off") };
static const RadParamSpec pTopk[]    = { P_INT("M"), P_INT("n_vocab"), P_INTO("vocab_off") };
static const RadParamSpec pLogprobs[] = {
    P_INT("M"), P_INT("n_vocab"), P_INT("k"), P_INTO("vocab_off")
};

static const RadOperandSpec oTemp[] = {
    { "logits", RAD_OPD_INOUT, 0 }, { "params", RAD_OPD_IN, 0 }
};
static const RadOperandSpec oMask[] = {
    { "logits", RAD_OPD_INOUT, 0 }, { "params", RAD_OPD_IN, 0 }, { "bitmask", RAD_OPD_IN, 0 }
};
static const RadOperandSpec oPenalties[] = {
    { "logits", RAD_OPD_INOUT, 0 }, { "params", RAD_OPD_IN, 0 }, { "history", RAD_OPD_IN, 0 }
};
static const RadOperandSpec oDry[] = {
    { "logits", RAD_OPD_INOUT, 0 }, { "params", RAD_OPD_IN, 0 },
    { "history", RAD_OPD_IN, 0 }, { "breakers", RAD_OPD_IN, 1 }
};
static const RadOperandSpec oNgramBan[] = {
    { "logits", RAD_OPD_INOUT, 0 }, { "params", RAD_OPD_IN, 0 },
    { "history", RAD_OPD_IN, 0 }, { "ngram", RAD_OPD_IN, 0 }, { "whitelist", RAD_OPD_IN, 1 }
};
static const RadOperandSpec oTopk[] = {
    { "logits", RAD_OPD_IN, 0 }, { "params", RAD_OPD_IN, 0 },
    { "cand_idx", RAD_OPD_OUT, 0 }, { "cand_val", RAD_OPD_OUT, 0 }, { "pairs", RAD_OPD_OUT, 1 }
};
static const RadOperandSpec oArgmax[] = {
    { "logits", RAD_OPD_IN, 0 }, { "params", RAD_OPD_IN, 0 }, { "token", RAD_OPD_OUT, 0 }
};
static const RadOperandSpec oLogprobs[] = {
    { "logits", RAD_OPD_IN, 0 }, { "params", RAD_OPD_IN, 1 }, { "stats", RAD_OPD_OUT, 0 }
};
static const RadOperandSpec oNarrow[] = {
    { "cand_idx", RAD_OPD_INOUT, 0 }, { "cand_val", RAD_OPD_INOUT, 0 }, { "params", RAD_OPD_IN, 0 }
};
static const RadOperandSpec oPick[] = {
    { "cand_idx", RAD_OPD_IN, 0 }, { "cand_val", RAD_OPD_IN, 0 },
    { "params", RAD_OPD_IN, 0 }, { "token", RAD_OPD_OUT, 0 }
};
static const RadOperandSpec oMergeTopk[] = {
    { "gathered", RAD_OPD_IN, 0 }, { "params", RAD_OPD_IN, 0 },
    { "cand_idx", RAD_OPD_OUT, 0 }, { "cand_val", RAD_OPD_OUT, 0 }
};

static const RadOpSchema kSchemas[] = {
    SCHEMA("rmsnorm", pRmsNorm, oRmsNorm,
           "y = x * rsqrt(mean(x^2) + eps) * (w + wadd) * mult."),
    SCHEMA("rmsnorm_rows", pRmsNorm, oRmsNorm,
           "rmsnorm under its short-row name (per-head q/k norms)."),
    SCHEMA("rmsnorm_p", pLayernorm, oUnary,
           "y = x * rsqrt(mean(x^2) + eps), weightless RMS norm (Gemma value norm)."),
    SCHEMA("rmsnorm_quant_fp8", pRmsQuantFp8, oRmsQuantFp8,
           "RMS norm with optional residual add and E4M3 activation quantiser in one pass."),
    SCHEMA("rmsnorm_quant_i8g", pRmsNormQuantI8, oRmsNormQuantI8,
           "RMS norm (with optional post-norm, residual add, and layer scalar) and per-(row, 128) int8 quantiser."),
    SCHEMA("rmsnorm_had_quant_i8g", pRmsQuantFp8, oRmsQuantFp8,
           "RMS norm with optional residual add, 128-wide Walsh-Hadamard, and per-group int8 quantiser."),
    SCHEMA("layernorm", pLayernorm, oLayernorm,
           "y = (x - mean) * rsqrt(var + eps) * w + b."),
    SCHEMA("add", pAdd, oBinary,
           "y = a + b, with row broadcast on b and optional div."),
    SCHEMA("mul", pMnDtype, oBinary,
           "y = a * b, with row broadcast on b."),
    SCHEMA("act_mul", pActMul, oBinary,
           "y = act(a) * b over two [M, n] operands."),
    SCHEMA("silu_mul", pMnDtype, oGateUp,
           "y[i] = silu(gate_up[i]) * gate_up[n + i] over a fused [M, 2n] plane."),
    SCHEMA("gelu_mul", pMnDtype, oGateUp,
           "y[i] = gelu_tanh(gate_up[i]) * gate_up[n + i] over a fused [M, 2n] plane."),
    SCHEMA("silu", pMnDtype, oUnary, "y = x * sigmoid(x)."),
    SCHEMA("gelu", pMnDtype, oUnary, "y = 0.5 * x * (1 + erf(x / sqrt(2)))."),
    SCHEMA("sigmoid", pMnDtype, oUnary, "y = 1 / (1 + exp(-x))."),
    SCHEMA("logit_softcap", pMnCap, oUnary, "y = cap * tanh(x / cap)."),
    SCHEMA("softmax", pMnDtype, oUnary, "Row-wise softmax in f32."),
    SCHEMA("cast", pCast, oUnary, "y = x converted from `from` to `to`."),
    SCHEMA("scale", pScale, oScale, "y = x * s, `s` a single broadcast weight element."),
    SCHEMA("fill", pFill, oFill, "y = value over [M, n]."),
    SCHEMA("rope", pRope, oRope,
           "Rotary embedding in place over Q and K heads of a fused QKV projection."),
    SCHEMA("rope_rows", pRope, oRope,
           "Rotary embedding under its row-form name."),
    SCHEMA("gdn_conv_prep", pGdnConvPrep, oGdnConvPrep,
           "Gated-delta-net prefill preamble: causal conv + silu + state cache, q/k/v split, q/k l2 "
           "norm, gate with its per-chunk cumsum, beta."),
    SCHEMA("gdn_conv_update", pGdnConvUpdate, oGdnConvUpdate,
           "The same convolution for a decode step over the rolling window at num_accepted-1."),
    SCHEMA("gdn_gated_rmsnorm", pGdnGatedRmsNorm, oGdnGatedRmsNorm,
           "o = x * rsqrt(mean_channels(x^2) + eps) * w * act(z), one row per (token, head)."),
    SCHEMA("gdn_kkt_solve", pGdnKktSolve, oGdnKktSolve,
           "A = (I + strict_lower(diag(beta) K K^T e^dg))^-1 per chunk."),
    SCHEMA("gdn_chunk_scan", pGdnChunkScan, oGdnChunkScan,
           "gated delta net chunked scan: WY recompute, state recurrence and output."),
    SCHEMA("gdn_conv_recurrent_update", pGdnConvRecurrent, oGdnConvRecurrent,
           "gdn_conv_update followed by gdn_recurrent_update, q, k and v never handed out."),
    SCHEMA("gdn_recurrent_update", pGdnRecurrent, oGdnRecurrent,
           "gdn decode recurrence against the paged state cache, per-candidate or anchor state, "
           "with the gated RMS norm folded in."),
    SCHEMA("grid_embed", pGridEmbed, oGridEmbed,
           "x += a learned side x side position table resampled bilinearly (corners aligned) to each "
           "row's grid; coord is [4, M] (row, column, grid height, grid width)."),
    SCHEMA("rope_table", pRopeTable, oRopeTable,
           "cos/sin for the positions a step names, at each position's own row of a [max_ctx, rot] "
           "plane: rot values a row, cos for the first half and sin for the second."),
    SCHEMA("kv_store", pKvStore, oKvStore,
           "Scatter K and V into a paged KV cache at slot_mapping."),
    SCHEMA("embed_lookup", pEmbed, oEmbed,
           "x[r] = wte[tokens[r] - vocab_offset] * wscale * mult."),
    SCHEMA("gather_rows", pMnDtype, oGather, "y[r] = x[idx[r]]."),
    SCHEMA("scatter_rows", pMnDtype, oScatter, "x[idx[r]] = v[r]."),
    SCHEMA("kv_len_trim", pKvLenTrim, oKvLenTrim,
           "out[s] = max(seqused[s] - trim, 0)."),
    SCHEMA("mul_weight", pMulWeight, oMulWeight,
           "y = x * w, `w` a WEIGHT of one element or one row."),
    SCHEMA("pool_rows", pPoolRows, oUnary,
           "Row r of y is the mean of x's rows [r*k, r*k + k), rounded, then times mult."),
    SCHEMA("qk_norm_rope", pQkNormRope, oQkNormRope,
           "Per-head RMS norm of q and k against their gains (and optional v_norm), then rotary embedding."),
    SCHEMA("qkv_norm_rope", pQkvNormRope, oQkvNormRope,
           "Per-head q and k RMS norms, weightless v norm, and rotary of q and k over separate projections."),
    SCHEMA("qkv_norm_rope_kv_store", pQkvNormRopeKv, oQkvNormRopeKv,
           "qkv_norm_rope followed by kv_store of the finished k and v heads into the paged cache in one launch."),
    SCHEMA("gelu_mul_quant_i8g", pGeluMulQuantI8, oGeluMulQuantI8,
           "gelu_tanh(gate) * up and per-(row, 128) int8 quantiser in one pass."),
    SCHEMA("gemm_nt_bias", pGemmBias, oGemmBias,
           "y = res + act(a @ b^T + bias), rounded to bf16 after each stage."),
    SCHEMA("attn_dense", pAttnDense, oAttnDense,
           "Dense varlen attention over cu_seqlens segments."),
    SCHEMA("quant_act_fp8", pQuantFp8, oQuantFp8,
           "Symmetric per-(row, group) E4M3 activation quantisation."),
    SCHEMA("quant_act_i8", pQuant, oQuantI8,
           "Symmetric per-row int8 activation quantisation in step order with optional asum."),
    SCHEMA("quant_act_i8g", pQuant, oQuantFp8,
           "Symmetric per-(row, group) int8 activation quantisation, row-major."),
    SCHEMA("gated_quant_fp8", pGatedQuant, oGatedQuant,
           "act(gate) * up over a fused [M, 2n] plane, quantised to E4M3."),
    SCHEMA("had_quant_act_i8g", pQuant, oQuantFp8,
           "Block Walsh-Hadamard (width 128) then per-(row, group) int8 quantisation."),
    SCHEMA("gated_had_quant_i8g", pGatedQuant, oGatedQuant,
           "act(gate) * up, block Walsh-Hadamard (width 128), then per-(row, group) int8."),
    SCHEMA("dequant", pQuant, oDequant, "y = q * scale."),
    SCHEMA("gemm_nt", pGemm, oGemm, "y[M,N] = a[M,K] @ b[N,K]^T, f32 accumulate."),
    SCHEMA("gemm_nt_f32", pGemmNtF32, oGemm,
           "BF16 activations times F32 weights, F32 accumulation and output."),
    SCHEMA("gemm_nt_q", pGemmQ, oGemmQ,
           "y[M,N] = a[M,K] @ dequant(b[N,K])^T across quantised schemes."),
    /* Declared so an architecture's optional fold can name it; no row serves it yet, so the
     * caller's unfused pair runs. */
    SCHEMA("gemm_nt_q_gated", pGemmQGated, oGemmQGated,
           "gemm_nt_q over a [N, K] gate_up plane with gated_quant_fp8's pass in the epilogue, so "
           "the [M, N] bf16 tensor between them is never written. `N` is the WEIGHT's rows, twice "
           "the fused width; the output is [M, N/2]."),
    SCHEMA("dflash_conv", pDflashConv, oDflashConv,
           "DFlash2's grouped dynamic depthwise convolution: out[t][h] = sum over taps j, j == 0 or "
           "t % block_size >= j, of (base[j][h] + delta[t][j][h / group_size]) * x[t - j][h]."),
    SCHEMA("conv2d_nhwc", pConvNhwc, oConvNhwc,
           "an image convolution, channels innermost: x [Hin, Win * cin] and y [Hout, Wout * cout], "
           "PyTorch's [cout, cin, k, k] weight and a bias; `up` 2 reads the input upsampled "
           "nearest-neighbour; `pad` same, down or causal."),
    SCHEMA("d2s_add", pSpaceDepth, oSpaceDepth,
           "y [2H, 2W * cout] += x [H, W * cin] repeated and dealt into 2x2 blocks."),
    SCHEMA("s2d_avg_add", pSpaceDepth, oSpaceDepth,
           "y [H, W * cout] += the 2x2 blocks of x dealt into channels and averaged in groups."),
    SCHEMA("group_norm", pGroupNorm, oGroupNorm,   
           "PyTorch's GroupNorm over all M rows, f32 statistics, optional mod and silu."),
    SCHEMA("attn_cross", pAttnCross, oAttnCross,
           "attn_dense with each entry's keys a run of their own (cu_k), causal counted from each run's start."),

    /* --- image generation (Anima) --- */
    SCHEMA("timestep_embed", pTimestep, oTimestep,
           "the sinusoidal timestep embedding, [cos | sin] of t' * exp(-ln(max_period) * i / (n/2)) with "
           "t' = scale * t; `round` 1 takes t through bf16 at scale and back first, as diffusers' "
           "pipeline hands it to its transformer. With `curve` > 0 and a `table` [curve, n] f32 operand: "
           "y[m] = table sampled at clamp01(max(t[m], clamp_min)) * (curve - 1), lerped between the two "
           "rows around that position -- a precomputed adaln time-embedding curve."),
    SCHEMA("rms_mod", pRmsMod, oRmsMod,
           "a DiT's adaptive RMS norm with a shift: with `gated` 1 first x = bf16(x + bf16(g[seq] * y)) "
           "(no tanh), stored; then n1 = bf16(x * rsqrt(mean(x^2) + eps)), n2 = bf16(n1 * w), "
           "m = bf16(n2 * bf16(1 + scale[seq])), z = bf16(m + shift[seq]), `s` [n_seq, >= 2n] holding "
           "[shift | scale] at its own pitch."),
    SCHEMA("gate_add", pGateAdd, oGateAdd,
           "x = bf16(x + bf16(bf16(tanh(g[seq])) * y)): a residual added through its sequence's gate row; "
           "with `act` none the gate is g itself, x = bf16(x + bf16(g[seq] * y))."),
    SCHEMA("lane_gather", pLane, oLaneGather,
           "y[cu[e] + k] = src[lane[e] * stride + k]: each entry's rows out of its lane of a per-image "
           "state."),
    SCHEMA("lane_store", pLane, oLaneStore,
           "dst[l * stride + k] = src[k] for every lane l listed: one source's rows into several lanes."),
    SCHEMA("randn_lanes", pLane, oRandnLanes,
           "an image's first step: its lane's rows become its seed's standard-normal stream "
           "(abi/rad_philox.h), element (k, c) the stream's k * n + c; entries without flag 1 are left."),
    SCHEMA("flow_euler", pLane, oFlowEuler,
           "one Euler step of a flow-matching sampler per entry that moves a lane: guidance against the "
           "paired entry, x' = bf16(x + bf16(bf16(sigma_next - sigma) * v)), a preview of the clean "
           "latent with flag 4, the kept region of a repaint restored with flag 2 (docs/OPS.md)."),
    SCHEMA("chan_affine", pChanAffine, oUnary,
           "a per-channel affine from two parameter lists of n values (rounded to bf16): `fma` is "
           "bf16(bf16(x * mul) + add), `inv` bf16(bf16(x - add) / mul). `round` 0 keeps the lists and "
           "the arithmetic in f32, rounded once into y: rd(f32(x * mul) + add), rd(f32(x - add) / mul)."),
    SCHEMA("l2norm_chan", pL2Norm, oL2Norm,
           "each row normalised to unit L2 (eps 1e-12), times sqrt(n), times gamma -- three bf16 roundings "
           "-- then `act` none or silu: an image decoder's channel norm."),
    SCHEMA("to_rgba8", pMnDtype, oUnary,
           "decoded pixels in [-1, 1] to bytes as diffusers' postprocess makes them: "
           "round(clamp(bf16(bf16(clamp(x) / 2) + 0.5), 0, 1) * 255), u8 out."),
    SCHEMA("iota", pIota, oIota,
           "y[i] = start + i * step over y's elements, or start + (i % period) * step with `period`."),
    SCHEMA("cu_repeat", pCuRepeat, oCuRepeat,
           "bounds of equal sequences, y[j] = j * len[0] * mult over y's elements."),
    SCHEMA("gather_rows2", pMnDtype, oGather2,
           "y[i] = idx[i] >= 0 ? a[idx[i]] : b[-1 - idx[i]]: a sequence assembled from two sources."),
    SCHEMA("logits_gemm_vocab", pLogitsVocab, oLogitsVocab,
           "logits[M, n_vocab] = x[M, n_embd] @ lm_head^T over a head stored as width classes of "
           "the vocabulary's rows: class i is a weight of rows<i> rows on this rank (w<i> its "
           "codes, s<i> its scales) and ids<i> the global vocabulary id of each, whose logit it "
           "writes; ids outside [vocab_offset, vocab_offset + n_vocab) are dropped. vrow[n_vocab] "
           "is the inverse (each id's class width and row)."),
    SCHEMA("logits_gemm", pLogits, oLogits,
           "logits[M, n_vocab] = x[M, n_embd] @ lm_head[n_vocab, n_embd]^T in f32."),
    SCHEMA("attn_paged", pAttnPaged, oAttnPaged,
           "Paged attention over kv_cache[blocks, kv_heads, block_size, 2*head_dim]."),
    SCHEMA("attn_paged_qrow", pAttnPaged, oAttnPaged,
           "attn_paged with q read at its own row pitch."),
    SCHEMA("attn_paged_ahead", pAttnPaged, oAttnPaged,
           "attn_paged non-causal with window bounding keys behind a row only."),
    SCHEMA("attn_paged_qrow_ahead", pAttnPaged, oAttnPaged,
           "attn_paged_ahead with q read at its own row pitch."),
    SCHEMA("row_topk", pRowTopk, oRowTopk,
           "Exact per-row top-R, descending, ties to lower column."),
    SCHEMA("row_topk_merge", pRowTopkMerge, oRowTopkMerge,
           "Top-R of gathered per-rank candidate sets."),
    SCHEMA("dflash_select", pDflashSelect, oDflashSelect,
           "DFlash2 greedy candidate walk over a draft block."),
    SCHEMA("sample_argmax", pMVocab, oArgmax, "Greedy argmax, ties to lower token id."),
    SCHEMA("sample_temp", pMVocab, oTemp, "Per-row temperature scaling in place."),
    SCHEMA("sample_topk", pTopk, oTopk, "Per-row top-k candidate selection."),
    SCHEMA("sample_topp", pMCand, oNarrow, "Nucleus (top-p) candidate narrowing."),
    SCHEMA("sample_minp", pMCand, oNarrow, "Min-p candidate narrowing."),
    SCHEMA("sample_typical", pMCand, oNarrow, "Locally typical candidate narrowing."),
    SCHEMA("sample_xtc", pMCand, oNarrow, "Exclude-top-choices (XTC) candidate narrowing."),
    SCHEMA("sample_pick", pMCand, oPick, "Seeded inverse-CDF draw over the candidate set."),
    SCHEMA("sample_merge_topk", pMCand, oMergeTopk, "Vocab-parallel top-k candidate merge."),
    SCHEMA("sample_penalties", pPenal, oPenalties,
           "Presence, frequency, and repetition penalties over token history."),
    SCHEMA("sample_dry", pPenal, oDry, "DRY repetition penalty over token history."),
    SCHEMA("sample_ngram_ban", pPenal, oNgramBan, "Windowed no-repeat-ngram ban."),
    SCHEMA("sample_mask", pMVocab, oMask, "Grammar/tool bitmask filter."),
    SCHEMA("sample_logprobs", pLogprobs, oLogprobs, "Per-row log-softmax statistics and top-k."),
};

extern "C" int rad_kernel_schema_count(void)
{
    return (int)(sizeof(kSchemas) / sizeof(kSchemas[0]));
}

extern "C" const RadOpSchema* rad_kernel_schema_at(int i)
{
    if (i < 0 || i >= rad_kernel_schema_count()) return nullptr;
    return &kSchemas[i];
}

/* ================================================================== tuning & config helpers */

static const int64_t kNt[]    = { 0, 1 };
static const int64_t kImpl2[] = { 0, 1 };

static const RadTunable tImpl2[] = {
    { "impl", kImpl2, NELEM(kImpl2), 0,
      "0 = LDS table E4M3 decode, 1 = per-byte ALU E4M3 decode" }
};

static const RadTunable tGemmM16[] = {
    { "nt", kNt, NELEM(kNt), 1, "non-temporal weight streaming" }
};

static int impl_tune_valid(const RadParam* p, int n_p, const RadParam* c, int n_c)
{
    (void)p; (void)n_p;
    const long long impl = rad_param_geti(c, n_c, "impl", 0);
    return impl >= 0 && impl <= 1;
}

static long long tune_i(const RadArgs* a, const RadTunable* t, int n, const char* key)
{
    if (a && a->p)
        for (int i = 0; i < a->n_p; ++i)
            if (a->p[i].key && !std::strcmp(a->p[i].key, key) && a->p[i].kind == RAD_P_INT)
                return a->p[i].ival;
    for (int i = 0; i < n; ++i)
        if (!std::strcmp(t[i].key, key)) return t[i].deflt;
    return 0;
}

extern "C" void cdna_cfg_gemm(const RadArgs* a, CdnaGemmCfg* out)
{
    out->sk   = 1;
    out->kb   = 128;
    out->nt   = (int)tune_i(a, tGemmM16, NELEM(tGemmM16), "nt");
    out->impl = (int)tune_i(a, tImpl2, NELEM(tImpl2), "impl");
}

extern "C" void cdna_cfg_split(const RadArgs* a, CdnaSplitCfg* out)
{
    long long s = 0;
    if (a && rad_args_geti(a, "splits", &s) && s > 0) out->splits = (int)s;
    else out->splits = 0;
}

extern "C" void cdna_cfg_mv(const RadArgs* a, CdnaMvCfg* out)
{
    (void)a;
    out->rb = 4;
}

/* ================================================================== constraints */

static const RadConstraint cBf16Row[]  = { C_IN("dtype", "bf16"), C_GE("n", 1) };
static const RadConstraint cF16Row[]   = { C_IN("dtype", "f16"),  C_GE("n", 1) };
static const RadConstraint cF32Row[]   = { C_IN("dtype", "f32"),  C_GE("n", 1) };
static const RadConstraint cNormBf16[] = { C_IN("dtype", "bf16"), C_GE("n", 1) };
static const RadConstraint cNormF16[]  = { C_IN("dtype", "f16"),  C_GE("n", 1) };
static const RadConstraint cSoftmax[]  = { C_IN("dtype", "f32"),  C_GE("n", 1) };

static const RadConstraint cSoftcapBf16[] = { C_IN("dtype", "bf16"), C_GE("n", 1) };
static const RadConstraint cSoftcapF32[]  = { C_IN("dtype", "f32"),  C_GE("n", 1) };

static const RadConstraint cActSilu[]      = { C_IN("act", "silu"),       C_IN("dtype", "bf16"), C_GE("n", 1) };
static const RadConstraint cActGelu[]      = { C_IN("act", "gelu"),       C_IN("dtype", "bf16"), C_GE("n", 1) };
static const RadConstraint cActGeluTanh[]  = { C_IN("act", "gelu_tanh"),  C_IN("dtype", "bf16"), C_GE("n", 1) };
static const RadConstraint cActSigmoid[]   = { C_IN("act", "sigmoid"),    C_IN("dtype", "bf16"), C_GE("n", 1) };
static const RadConstraint cActQuickGelu[] = { C_IN("act", "quick_gelu"), C_IN("dtype", "bf16"), C_GE("n", 1) };

static const RadConstraint cCastBf16F32[] = { C_IN("from", "bf16"), C_IN("to", "f32"),  C_GE("n", 1) };
static const RadConstraint cCastF32Bf16[] = { C_IN("from", "f32"),  C_IN("to", "bf16"), C_GE("n", 1) };
static const RadConstraint cCastBf16[]    = { C_IN("from", "bf16"), C_IN("to", "bf16"), C_GE("n", 1) };
static const RadConstraint cCastF32[]     = { C_IN("from", "f32"),  C_IN("to", "f32"),  C_GE("n", 1) };
static const RadConstraint cCastF16F32[]  = { C_IN("from", "f16"),  C_IN("to", "f32"),  C_GE("n", 1) };
static const RadConstraint cCastF32F16[]  = { C_IN("from", "f32"),  C_IN("to", "f16"),  C_GE("n", 1) };
static const RadConstraint cCastBf16F16[] = { C_IN("from", "bf16"), C_IN("to", "f16"),  C_GE("n", 1) };
static const RadConstraint cCastF16Bf16[] = { C_IN("from", "f16"),  C_IN("to", "bf16"), C_GE("n", 1) };
static const RadConstraint cCastI64F32[]  = { C_IN("from", "i64"),  C_IN("to", "f32"),  C_GE("n", 1) };
static const RadConstraint cCastI32I64[]  = { C_IN("from", "i32"),  C_IN("to", "i64"),  C_GE("n", 1) };
static const RadConstraint cCastI64I32[]  = { C_IN("from", "i64"),  C_IN("to", "i32"),  C_GE("n", 1) };

static const RadConstraint cFillBf16[] = { C_IN("dtype", "bf16") };
static const RadConstraint cFillF16[]  = { C_IN("dtype", "f16") };
static const RadConstraint cFillF32[]  = { C_IN("dtype", "f32") };
static const RadConstraint cFillI32[]  = { C_IN("dtype", "i32") };
static const RadConstraint cFillI64[]  = { C_IN("dtype", "i64") };

/* gated delta net: `chunk` is RAD_DERIVED, so its C_EQ is how the resolver learns 64. */
static const RadConstraint cGdnConvPrep[] = {
    C_EQ("conv_width", 4), C_EQ("head_k", 128), C_EQ("head_v", 128), C_EQ("chunk", 64)
};
static const RadConstraint cGdnConvUpdate[] = {
    C_EQ("conv_width", 4), C_EQ("head_k", 128), C_EQ("head_v", 128), C_GE("q_len", 1)
};
/* The kernel serves 64/128/256/512; Qwen 3.x needs 128, and 192/320/448 would be over-claimed. */
static const RadConstraint cGdnGatedRmsNorm[] = { C_IN("act", "silu sigmoid"), C_EQ("channels", 128) };
static const RadConstraint cGdnKktSolve[]  = { C_EQ("head_k", 128), C_EQ("chunk", 64) };
static const RadConstraint cGdnChunkScan[] = { C_EQ("head_k", 128), C_EQ("head_v", 128), C_EQ("chunk", 64) };
static const RadConstraint cGdnConvRecurrent[] = {
    C_EQ("conv_width", 4), C_EQ("head_k", 128), C_EQ("head_v", 128), C_GE("q_len", 1)
};
static const RadConstraint cGdnRecurrent[] = { C_EQ("head_k", 128), C_EQ("head_v", 128) };
static const RadConstraint cGridEmbed[] = { C_IN("dtype", "bf16 f16"), C_GE("n", 1), C_GE("side", 1) };
static const RadConstraint cRopeTable[] = { C_GE("rot", 2), C_DIV("rot", 2) };
static const RadConstraint cRope[] = {
    C_IN("mode", "neox gptj mrope imrope axial"), C_DIV("head_dim", 2)
};

static const RadConstraint cKvBf16[] = {
    C_IN("kv_dtype", "bf16"), C_DIV("head_dim", 2), C_GE("block_size", 1)
};
static const RadConstraint cKvF16[] = {
    C_IN("kv_dtype", "f16"), C_DIV("head_dim", 2), C_GE("block_size", 1)
};
static const RadConstraint cKvFp8[] = {
    C_IN("kv_dtype", "fp8_e4m3"), C_DIV("head_dim", 2), C_GE("block_size", 1)
};
static const RadConstraint cKvI8[] = {
    C_IN("kv_dtype", "i8"), C_DIV("head_dim", 2), C_GE("block_size", 1)
};

static const RadConstraint cEmbed[]       = { C_IN("dtype", "bf16"), C_GE("n_embd", 1) };
static const RadConstraint cGatherBf16[]  = { C_IN("dtype", "bf16"), C_GE("n", 1) };
static const RadConstraint cGatherF32[]   = { C_IN("dtype", "f32"),  C_GE("n", 1) };
static const RadConstraint cScatterBf16[] = { C_IN("dtype", "bf16"), C_GE("n", 1) };
static const RadConstraint cScatterF32[]  = { C_IN("dtype", "f32"),  C_GE("n", 1) };
static const RadConstraint cKvLenTrim[]   = { C_GE("max_seqs", 1), C_LE("max_seqs", 64) };
static const RadConstraint cMulWeightBf16[] = { C_IN("dtype", "bf16"), C_GE("n", 1) };
static const RadConstraint cMulWeightF32[]  = { C_IN("dtype", "f32"),  C_GE("n", 1) };
static const RadConstraint cPoolRowsBf16[]  = { C_IN("dtype", "bf16"), C_GE("n", 1), C_GE("k", 1) };
static const RadConstraint cQkNormRope[]    = { C_GE("head_dim", 2), C_LE("head_dim", 1024), C_DIV("head_dim", 2) };
static const RadConstraint cGemmNtBias[]    = { C_IN("dtype", "bf16"), C_GE("M", 1), C_GE("N", 1), C_GE("K", 1) };
static const RadConstraint cAttnDenseBf16[] = {
    C_IN("dtype", "bf16"), C_GE("head_dim", 2), C_LE("head_dim", 512), C_GE("gqa", 1)
};

/* --- quantisation constraints --- */
static const RadConstraint cQuantFp8[] = {
    C_IN("dtype", "bf16"), C_EQ("group", CDNA_FP8_BLOCK), C_DIV("n", 4)
};
static const RadConstraint cQuantI8[] = {
    C_IN("dtype", "bf16"), C_EQ("group", 128), C_DIV("n", 16)
};
static const RadConstraint cQuantI8g[] = {
    C_IN("dtype", "bf16"), C_EQ("group", 128), C_DIV("n", 4)
};
static const RadConstraint cQuantI8g256[] = {
    C_IN("dtype", "bf16"), C_EQ("group", 256), C_DIV("n", 4)
};
static const RadConstraint cGateQuantFp8[] = {
    C_IN("dtype", "bf16"), C_EQ("group", CDNA_FP8_BLOCK), C_DIV("n", 128)
};
static const RadConstraint cRmsQuantFp8[] = {
    C_IN("dtype", "bf16"), C_EQ("group", CDNA_FP8_BLOCK), C_DIV("n", 4)
};
static const RadConstraint cRmsNormQuantI8g[] = {
    C_IN("dtype", "bf16"), C_DIV("n", 128), C_LE("n", 30720)
};
static const RadConstraint cGeluMulQuantI8g[] = {
    C_IN("dtype", "bf16"), C_DIV("n", 128), C_LE("n", 30720)
};
static const RadConstraint cQkvNormRope[] = {
    C_GE("head_dim", 128), C_LE("head_dim", 512), C_DIV("head_dim", 128), C_IN("dtype", "bf16")
};
static const RadConstraint cQkvNormRopeKvBf16[] = {
    C_GE("head_dim", 128), C_LE("head_dim", 512), C_DIV("head_dim", 128), C_IN("dtype", "bf16"),
    C_GE("block_size", 1), C_IN("kv_dtype", "bf16")
};
static const RadConstraint cQkvNormRopeKvI8[] = {
    C_GE("head_dim", 128), C_LE("head_dim", 512), C_DIV("head_dim", 128), C_IN("dtype", "bf16"),
    C_GE("block_size", 1), C_IN("kv_dtype", "i8")
};
static const RadConstraint cHadQuantI8g[] = {
    C_IN("dtype", "bf16"), C_EQ("group", 128), C_DIV("n", 128)
};
static const RadConstraint cHadQuantIq8r[] = {
    C_IN("dtype", "bf16"), C_EQ("group", 256), C_DIV("n", 256)
};
static const RadConstraint cGatedHadQuantI8g[] = {
    C_IN("dtype", "bf16"), C_EQ("group", 128), C_DIV("n", 128)
};
static const RadConstraint cGatedHadQuantIq8r[] = {
    C_IN("dtype", "bf16"), C_EQ("group", 256), C_DIV("n", 256)
};
static const RadConstraint cDequantFp8[] = {
    C_IN("dtype", "fp8_e4m3"), C_GE("group", 1), C_GE("n", 1)
};
static const RadConstraint cDequantI8[] = {
    C_IN("dtype", "i8"), C_GE("group", 1), C_GE("n", 1)
};

/* --- GEMM constraints --- */
static const RadConstraint cGemmM16[] = {
    C_IN("dtype", "bf16"), C_GE("M", 1), C_LE("M", 16), C_DIV("K", 8), C_GE("N", 1)
};
static const RadConstraint cGemmM16F16[] = {
    C_IN("dtype", "f16"), C_GE("M", 1), C_LE("M", 16), C_DIV("K", 8), C_GE("N", 1)
};
static const RadConstraint cGemmNTTiled[] = {
    C_IN("dtype", "bf16"), C_GE("M", 17), C_DIV("K", 8), C_GE("N", 8)
};
static const RadConstraint cGemmNtF32[] = {
    C_GE("M", 1), C_LE("M", 65535), C_GE("N", 1), C_GE("K", 1), C_IN("dtype", "bf16")
};
static const RadConstraint cLogitsGemm[] = {
    C_GE("M", 1), C_GE("n_vocab", 4), C_DIV("n_embd", 32)
};

/* Quantised GEMMs:
 *   - i8a8 / i8a8h (group 128 and group 256 for IQ8R)
 *   - w4a16_asym (M <= 64) and w4a8i8_asym (all M >= 1, tiled 64x64 MFMA)
 *   - fp8a16 (M <= 8) and fp8a8 (M <= 16 and M >= 17)
 */
static const RadConstraint cGemmQI8a8M16[] = {
    C_IN("dtype", "i8a8 i8a8h"), C_EQ("group", 128),
    C_GE("M", 1), C_LE("M", 64), C_DIV("K", 128), C_GE("N", 1)
};
static const RadConstraint cGemmQI8a8Tiled[] = {
    C_IN("dtype", "i8a8 i8a8h"), C_EQ("group", 128),
    C_GE("M", 65), C_DIV("K", 128), C_GE("N", 1)
};
static const RadConstraint cGemmQIq8rM16[] = {
    C_IN("dtype", "i8a8 i8a8h"), C_EQ("group", 256),
    C_GE("M", 1), C_LE("M", 64), C_DIV("K", 256), C_GE("N", 1)
};
static const RadConstraint cGemmQIq8rTiled[] = {
    C_IN("dtype", "i8a8 i8a8h"), C_EQ("group", 256),
    C_GE("M", 65), C_DIV("K", 256), C_GE("N", 1)
};
static const RadConstraint cGemmQIqr[] = {
    C_IN("dtype", "i8a8h"), C_EQ("group", 128),
    C_GE("M", 1), C_DIV("K", 128), C_DIV("N", 16)
};
static const RadConstraint cEmbedIqr[] = { C_IN("dtype", "bf16"), C_DIV("n_embd", 128) };
static const RadConstraint cLogitsVocabIqr[] = { C_IN("dtype", "bf16"), C_DIV("n_embd", 128) };
static const RadConstraint cGemmQGatedIqr[] = {
    C_IN("dtype", "i8a8h"), C_EQ("group", 128), C_IN("act", "silu sigmoid"),
    C_GE("M", 1), C_DIV("K", 128), C_DIV("N", 256)
};
static const RadConstraint cGemmQMxfp4a8[] = {
    C_IN("dtype", "mxfp4a8"), C_EQ("group", 32), C_GE("M", 1), C_DIV("K", 128), C_GE("N", 1)
};
static const RadConstraint cDflashConv[] = {
    C_IN("dtype", "bf16 f16"), C_GE("T", 1), C_GE("taps", 1), C_GE("group_size", 1)
};
static const RadConstraint cConvNhwc[]  = { C_IN("dtype", "bf16") };
static const RadConstraint cSpaceDepth[] = { C_IN("dtype", "bf16") };
static const RadConstraint cGroupNorm[] = { C_IN("dtype", "bf16 f32"), C_LE("groups", 256) };
/* head_dim 64, 128, 192 or 256 (the kernel's templates); anything else is rejected at launch. */
static const RadConstraint cAttnCrossBf16[] = {
    C_IN("dtype", "bf16"), C_GE("head_dim", 64), C_LE("head_dim", 256), C_DIV("head_dim", 64),
    C_GE("gqa", 1), C_LE("causal", 1)
};

/* Anima's small ops (cdna_anima_ops.hip). */
static const RadConstraint cGenBf16[]     = { C_IN("dtype", "bf16"), C_GE("n", 1) };
static const RadConstraint cGenBf16F32[]  = { C_IN("dtype", "bf16 f32"), C_GE("n", 1) };
/* rms_mod holds the row in LDS as f32: n <= 8192. */
static const RadConstraint cGenRmsMod[]   = { C_IN("dtype", "bf16"), C_GE("n", 1), C_LE("n", 8192) };
/* chan_affine's two lists travel by value (radiance's 768-byte argument slot): 64 floats each. */
static const RadConstraint cGenAffine[]   = { C_IN("dtype", "bf16 f32"), C_GE("n", 1), C_LE("n", 64) };
static const RadConstraint cGenLaneAny[]  = { C_GE("n", 1), C_GE("stride", 1) };
static const RadConstraint cGenLaneFlt[]  = { C_IN("dtype", "bf16 f32"), C_GE("n", 1), C_GE("stride", 1) };
static const RadConstraint cGenLaneAny2[] = { C_GE("n", 1) };
static const RadConstraint cGemmQW4a16M64[] = {
    C_IN("dtype", "w4a16_asym"), C_EQ("group", 128),
    C_GE("M", 1), C_LE("M", 64), C_DIV("K", 128), C_GE("N", 1)
};
static const RadConstraint cGemmQW4a8i8[] = {
    C_IN("dtype", "w4a8i8_asym"), C_EQ("group", 128),
    C_GE("M", 1), C_DIV("K", 128), C_GE("N", 1)
};
static const RadConstraint cGemmQW2a8[] = {
    C_IN("dtype", "w2a8"), C_EQ("group", 128),
    C_GE("M", 1), C_DIV("K", 128), C_GE("N", 1)
};
static const RadConstraint cGemmQFp8a16[] = {
    C_IN("dtype", "fp8a16"), C_EQ("group", CDNA_FP8_BLOCK),
    C_GE("M", 1), C_LE("M", 8), C_DIV("K", 128), C_GE("N", 1)
};
static const RadConstraint cGemmQFp8a8M16[] = {
    C_IN("dtype", "fp8a8 fp8a8f32"), C_EQ("group", CDNA_FP8_BLOCK),
    C_GE("M", 1), C_LE("M", 16), C_DIV("K", 128), C_GE("N", 1)
};
static const RadConstraint cGemmQFp8a8Tiled[] = {
    C_IN("dtype", "fp8a8 fp8a8f32"), C_EQ("group", CDNA_FP8_BLOCK),
    C_GE("M", 17), C_DIV("K", 128), C_GE("N", 1)
};

/* --- Sampler & DFlash constraints --- */
static const RadConstraint cRowTopkBf16[]   = { C_IN("dtype", "bf16"), C_GE("N", 1), C_GE("R", 1), C_LE("R", 64) };
static const RadConstraint cRowTopkF16[]    = { C_IN("dtype", "f16"),  C_GE("N", 1), C_GE("R", 1), C_LE("R", 64) };
static const RadConstraint cRowTopkF32[]    = { C_IN("dtype", "f32"),  C_GE("N", 1), C_GE("R", 1), C_LE("R", 64) };
static const RadConstraint cRowTopkMerge[]  = { C_GE("R", 1), C_LE("R", 64), C_IN("dtype", "f32") };
static const RadConstraint cDflashSelect[]  = {
    C_IN("dtype", "bf16"), C_GE("M", 1), C_GE("steps", 1),
    C_GE("top_k", 1), C_LE("top_k", 256), C_GE("rank", 1), C_GE("n_vocab", 1)
};
static const RadConstraint cSampleF32[]      = { C_GE("n_vocab", 1) };
static const RadConstraint cSampleLogprobs[] = { C_GE("n_vocab", 1), C_GE("k", 1), C_LE("k", 64) };
static const RadConstraint cSampleCand[]     = { C_GE("n_cand", 1), C_LE("n_cand", 1024) };

/* --- Paged Attention constraints across (head_dim, gqa) x (bf16, fp8_e4m3, i8) --- */
#define CDNA_ATTN_CONSTRAINTS(hd, gqa)                                                         \
    static const RadConstraint cAttnBf16_h##hd##_gqa##gqa[] = {                                \
        C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),                                     \
        C_EQ("head_dim", hd), C_EQ("gqa", gqa), C_EQ("block_size", 16), C_GE("q_len", 1)       \
    };                                                                                         \
    static const RadConstraint cAttnFp8_h##hd##_gqa##gqa[] = {                                 \
        C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "fp8_e4m3"),                                 \
        C_EQ("head_dim", hd), C_EQ("gqa", gqa), C_EQ("block_size", 16), C_GE("q_len", 1)       \
    };                                                                                         \
    static const RadConstraint cAttnI8_h##hd##_gqa##gqa[] = {                                  \
        C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),                                       \
        C_EQ("head_dim", hd), C_EQ("gqa", gqa), C_EQ("block_size", 16), C_GE("q_len", 1)       \
    };

CDNA_ATTN_CONSTRAINTS(128, 1)
CDNA_ATTN_CONSTRAINTS(128, 2)
CDNA_ATTN_CONSTRAINTS(128, 4)
CDNA_ATTN_CONSTRAINTS(128, 8)
CDNA_ATTN_CONSTRAINTS(128, 6)
CDNA_ATTN_CONSTRAINTS(128, 12)
CDNA_ATTN_CONSTRAINTS(128, 16)
CDNA_ATTN_CONSTRAINTS(256, 1)
CDNA_ATTN_CONSTRAINTS(256, 2)
CDNA_ATTN_CONSTRAINTS(256, 4)
CDNA_ATTN_CONSTRAINTS(256, 8)
CDNA_ATTN_CONSTRAINTS(256, 6)
CDNA_ATTN_CONSTRAINTS(256, 12)
CDNA_ATTN_CONSTRAINTS(256, 16)
CDNA_ATTN_CONSTRAINTS(512, 1)
CDNA_ATTN_CONSTRAINTS(512, 2)
CDNA_ATTN_CONSTRAINTS(512, 4)
CDNA_ATTN_CONSTRAINTS(512, 8)
CDNA_ATTN_CONSTRAINTS(512, 16)

#undef CDNA_ATTN_CONSTRAINTS

#define CDNA_ATTN_ROWS(hd, gqa)                                                                \
    { "attn_paged_bf16_h" #hd "_gqa" #gqa, "attn_paged", "attn",                               \
      "Wave64 paged attention over a bf16 KV cache, causal/non-causal and sliding window",     \
      "head_dim " #hd ", gqa " #gqa ", block_size 16; split-KV at decode",                     \
      "bf16 q, kv_cache and out, i32 block_table and seqused, fp32 softmax",                   \
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ATTN_DECODE,                                                \
      ROW(cAttnBf16_h##hd##_gqa##gqa), NOTUNE,                                                 \
      nullptr, nullptr, cdna_rad_attn_win_h##hd##_gqa##gqa,                                    \
      cdna_rad_attn_win_h##hd##_gqa##gqa##_scratch, nullptr, nullptr, cdna_shape_attn_paged }, \
    { "attn_paged_fp8_h" #hd "_gqa" #gqa, "attn_paged", "attn",                                \
      "Wave64 paged attention over an E4M3 KV cache, causal/non-causal and sliding window",    \
      "head_dim " #hd ", gqa " #gqa ", block_size 16; split-KV at decode",                     \
      "bf16 q and out, fp8_e4m3 kv_cache, optional f32 descales, fp32 softmax",                \
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ATTN_DECODE,                                                \
      ROW(cAttnFp8_h##hd##_gqa##gqa), NOTUNE,                                                  \
      nullptr, nullptr, cdna_rad_attn_win_h##hd##_gqa##gqa,                                    \
      cdna_rad_attn_win_h##hd##_gqa##gqa##_scratch, nullptr, nullptr, cdna_shape_attn_paged }, \
    { "attn_paged_qrow_bf16_h" #hd "_gqa" #gqa, "attn_paged_qrow", "attn",                     \
      "Wave64 paged attention with q read at its own row pitch (bf16 cache)",                  \
      "head_dim " #hd ", gqa " #gqa ", block_size 16; split-KV at decode",                     \
      "bf16 q, kv_cache and out, i32 block_table and seqused, fp32 softmax",                   \
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ATTN_DECODE,                                                \
      ROW(cAttnBf16_h##hd##_gqa##gqa), NOTUNE,                                                 \
      nullptr, nullptr, cdna_rad_attn_qrow_h##hd##_gqa##gqa,                                   \
      cdna_rad_attn_win_h##hd##_gqa##gqa##_scratch, nullptr, nullptr, cdna_shape_attn_paged }, \
    { "attn_paged_qrow_fp8_h" #hd "_gqa" #gqa, "attn_paged_qrow", "attn",                      \
      "Wave64 paged attention with q read at its own row pitch (E4M3 cache)",                  \
      "head_dim " #hd ", gqa " #gqa ", block_size 16; split-KV at decode",                     \
      "bf16 q and out, fp8_e4m3 kv_cache, optional f32 descales, fp32 softmax",                \
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ATTN_DECODE,                                                \
      ROW(cAttnFp8_h##hd##_gqa##gqa), NOTUNE,                                                  \
      nullptr, nullptr, cdna_rad_attn_qrow_h##hd##_gqa##gqa,                                   \
      cdna_rad_attn_win_h##hd##_gqa##gqa##_scratch, nullptr, nullptr, cdna_shape_attn_paged }, \
    { "attn_paged_ahead_bf16_h" #hd "_gqa" #gqa, "attn_paged_ahead", "attn",                   \
      "Wave64 non-causal paged attention with sliding window behind query (bf16 cache)",       \
      "head_dim " #hd ", gqa " #gqa ", block_size 16; split-KV at decode",                     \
      "bf16 q, kv_cache and out, i32 block_table and seqused, fp32 softmax",                   \
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ATTN_DECODE,                                                \
      ROW(cAttnBf16_h##hd##_gqa##gqa), NOTUNE,                                                 \
      nullptr, nullptr, cdna_rad_attn_ahead_h##hd##_gqa##gqa,                                  \
      cdna_rad_attn_win_h##hd##_gqa##gqa##_scratch, nullptr, nullptr, cdna_shape_attn_paged }, \
    { "attn_paged_ahead_fp8_h" #hd "_gqa" #gqa, "attn_paged_ahead", "attn",                    \
      "Wave64 non-causal paged attention with sliding window behind query (E4M3 cache)",       \
      "head_dim " #hd ", gqa " #gqa ", block_size 16; split-KV at decode",                     \
      "bf16 q and out, fp8_e4m3 kv_cache, optional f32 descales, fp32 softmax",                \
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ATTN_DECODE,                                                \
      ROW(cAttnFp8_h##hd##_gqa##gqa), NOTUNE,                                                  \
      nullptr, nullptr, cdna_rad_attn_ahead_h##hd##_gqa##gqa,                                  \
      cdna_rad_attn_win_h##hd##_gqa##gqa##_scratch, nullptr, nullptr, cdna_shape_attn_paged }, \
    { "attn_paged_qrow_ahead_bf16_h" #hd "_gqa" #gqa, "attn_paged_qrow_ahead", "attn",         \
      "Wave64 non-causal pitched-q paged attention with sliding window behind query (bf16)",   \
      "head_dim " #hd ", gqa " #gqa ", block_size 16; split-KV at decode",                     \
      "bf16 q, kv_cache and out, i32 block_table and seqused, fp32 softmax",                   \
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ATTN_DECODE,                                                \
      ROW(cAttnBf16_h##hd##_gqa##gqa), NOTUNE,                                                 \
      nullptr, nullptr, cdna_rad_attn_qrow_ahead_h##hd##_gqa##gqa,                             \
      cdna_rad_attn_win_h##hd##_gqa##gqa##_scratch, nullptr, nullptr, cdna_shape_attn_paged }, \
    { "attn_paged_qrow_ahead_fp8_h" #hd "_gqa" #gqa, "attn_paged_qrow_ahead", "attn",          \
      "Wave64 non-causal pitched-q paged attention with sliding window behind query (E4M3)",   \
      "head_dim " #hd ", gqa " #gqa ", block_size 16; split-KV at decode",                     \
      "bf16 q and out, fp8_e4m3 kv_cache, optional f32 descales, fp32 softmax",                \
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ATTN_DECODE,                                                \
      ROW(cAttnFp8_h##hd##_gqa##gqa), NOTUNE,                                                  \
      nullptr, nullptr, cdna_rad_attn_qrow_ahead_h##hd##_gqa##gqa,                             \
      cdna_rad_attn_win_h##hd##_gqa##gqa##_scratch, nullptr, nullptr, cdna_shape_attn_paged }, \
    { "attn_paged_i8_h" #hd "_gqa" #gqa, "attn_paged", "attn",                                 \
      "Wave64 paged attention over an int8 KV cache with per-token-head f16 scales",           \
      "head_dim " #hd ", gqa " #gqa ", block_size 16; split-KV at decode",                     \
      "bf16 q and out, i8 kv_cache [blocks, kv_heads, 16, 2*hd+4], fp32 softmax",              \
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ATTN_DECODE,                                                \
      ROW(cAttnI8_h##hd##_gqa##gqa), NOTUNE,                                                   \
      nullptr, nullptr, cdna_rad_attn_win_h##hd##_gqa##gqa,                                    \
      cdna_rad_attn_win_h##hd##_gqa##gqa##_scratch, nullptr, nullptr, cdna_shape_attn_paged }, \
    { "attn_paged_qrow_i8_h" #hd "_gqa" #gqa, "attn_paged_qrow", "attn",                       \
      "Wave64 paged attention with q read at its own row pitch (int8 cache)",                  \
      "head_dim " #hd ", gqa " #gqa ", block_size 16; split-KV at decode",                     \
      "bf16 q and out, i8 kv_cache [blocks, kv_heads, 16, 2*hd+4], fp32 softmax",              \
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ATTN_DECODE,                                                \
      ROW(cAttnI8_h##hd##_gqa##gqa), NOTUNE,                                                   \
      nullptr, nullptr, cdna_rad_attn_qrow_h##hd##_gqa##gqa,                                   \
      cdna_rad_attn_win_h##hd##_gqa##gqa##_scratch, nullptr, nullptr, cdna_shape_attn_paged }, \
    { "attn_paged_ahead_i8_h" #hd "_gqa" #gqa, "attn_paged_ahead", "attn",                     \
      "Wave64 non-causal paged attention with sliding window behind query (int8 cache)",       \
      "head_dim " #hd ", gqa " #gqa ", block_size 16; split-KV at decode",                     \
      "bf16 q and out, i8 kv_cache [blocks, kv_heads, 16, 2*hd+4], fp32 softmax",              \
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ATTN_DECODE,                                                \
      ROW(cAttnI8_h##hd##_gqa##gqa), NOTUNE,                                                   \
      nullptr, nullptr, cdna_rad_attn_ahead_h##hd##_gqa##gqa,                                  \
      cdna_rad_attn_win_h##hd##_gqa##gqa##_scratch, nullptr, nullptr, cdna_shape_attn_paged }, \
    { "attn_paged_qrow_ahead_i8_h" #hd "_gqa" #gqa, "attn_paged_qrow_ahead", "attn",           \
      "Wave64 non-causal pitched-q paged attention with sliding window behind query (int8)",   \
      "head_dim " #hd ", gqa " #gqa ", block_size 16; split-KV at decode",                     \
      "bf16 q and out, i8 kv_cache [blocks, kv_heads, 16, 2*hd+4], fp32 softmax",              \
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ATTN_DECODE,                                                \
      ROW(cAttnI8_h##hd##_gqa##gqa), NOTUNE,                                                   \
      nullptr, nullptr, cdna_rad_attn_qrow_ahead_h##hd##_gqa##gqa,                             \
      cdna_rad_attn_win_h##hd##_gqa##gqa##_scratch, nullptr, nullptr, cdna_shape_attn_paged },

/* ================================================================== the rows */

static const RadKernelInfo kKernels[] = {
    /* ---- cdna_model_bf16.hip ---- */
    { "rmsnorm_bf16", "rmsnorm", "norm",
      "root-mean-square norm with optional gain, wadd and mult",
      "any n; one 256-thread (4-wave64) workgroup per row",
      "bf16 x and y, bf16/f16/f32 gain, fp32 reduction",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY,
      ROW(cNormBf16), NOTUNE,
      nullptr, nullptr, cdna_rad_rmsnorm, nullptr, nullptr, nullptr, cdna_shape_rmsnorm },

    { "rmsnorm_f16", "rmsnorm", "norm",
      "root-mean-square norm with optional gain, wadd and mult",
      "any n; one 256-thread (4-wave64) workgroup per row",
      "f16 x and y, f16/bf16/f32 gain, fp32 reduction",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY,
      ROW(cNormF16), NOTUNE,
      nullptr, nullptr, cdna_rad_rmsnorm, nullptr, nullptr, nullptr, cdna_shape_rmsnorm },

    { "rmsnorm_rows_bf16", "rmsnorm_rows", "norm",
      "root-mean-square norm under its short-row name",
      "any n; one workgroup per row; byte-identical to rmsnorm",
      "bf16 x and y, bf16/f16/f32 gain, fp32 reduction",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY,
      ROW(cNormBf16), NOTUNE,
      nullptr, nullptr, cdna_rad_rmsnorm, nullptr, nullptr, nullptr, cdna_shape_rmsnorm },

    { "rmsnorm_p_bf16", "rmsnorm_p", "norm",
      "weightless root-mean-square norm (Gemma value norm)",
      "any n; one workgroup per row",
      "bf16 x and y, fp32 reduction",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY,
      ROW(cNormBf16), NOTUNE,
      nullptr, nullptr, cdna_rad_rmsnorm_p, nullptr, nullptr, nullptr, cdna_shape_rmsnorm_p },

    { "rmsnorm_quant_fp8_bf16", "rmsnorm_quant_fp8", "quant",
      "optional residual add, RMS norm and per-group E4M3 quantiser in one pass",
      "group 128, n a multiple of 4; one workgroup per row",
      "bf16 x, optional residual, gain and optional out_bf16, fp8_e4m3 q, f32 scale",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY,
      ROW(cRmsQuantFp8), NOTUNE,
      nullptr, nullptr, cdna_rad_rmsnorm_quant_fp8, nullptr, nullptr, nullptr,
      cdna_shape_rmsnorm_quant_fp8 },

    { "rmsnorm_quant_i8g", "rmsnorm_quant_i8g", "quant",
      "RMS norm and quant_act_i8g quantiser in one pass, with optional post-norm, residual add, and scalar",
      "n a multiple of 128; one 256-thread Wave64 workgroup per row; out_bf16 may alias x",
      "bf16 in, int8 out row-major with f32 scale per (row, 128 columns), optional bf16 out",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY,
      ROW(cRmsNormQuantI8g), NOTUNE,
      nullptr, nullptr, cdna_rad_rmsnorm_quant_i8g, nullptr, nullptr, nullptr,
      cdna_shape_rmsnorm_quant_i8g },

    { "qkv_norm_rope_bf16", "qkv_norm_rope", "attn",
      "per-head RMS norms of q and k projections, weightless norm of v (or raw k), and rotary of q and k in one dispatch",
      "head_dim 128, 256 or 512; neox, rotary or head ladder; one workgroup per (token, head)",
      "bf16 q/k/v and gains (or f32 gains), i32 positions",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY,
      ROW(cQkvNormRope), NOTUNE,
      nullptr, nullptr, cdna_rad_qkv_norm_rope, nullptr, nullptr, nullptr,
      cdna_shape_qkv_norm_rope },

    { "qkv_norm_rope_kv_store_bf16", "qkv_norm_rope_kv_store", "attn",
      "qkv_norm_rope and kv_store into a bf16 paged cache from the same launch",
      "head_dim 128, 256 or 512; cache [n_blocks, n_head_kv, block_size, 2*head_dim]",
      "bf16 q/k/v, gains, cache; i32 positions and slots",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY,
      ROW(cQkvNormRopeKvBf16), NOTUNE,
      nullptr, nullptr, cdna_rad_qkv_norm_rope_kv_store, nullptr, nullptr, nullptr,
      cdna_shape_qkv_norm_rope_kv_store },

    { "qkv_norm_rope_kv_store_i8", "qkv_norm_rope_kv_store", "attn",
      "qkv_norm_rope and kv_store into an int8 paged cache from the same launch",
      "head_dim 128, 256 or 512; cache [n_blocks, n_head_kv, block_size, 2*head_dim+4]",
      "bf16 q/k/v and gains, i32 positions and slots, int8 K/V with per-(token, head) f16 scales",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY,
      ROW(cQkvNormRopeKvI8), NOTUNE,
      nullptr, nullptr, cdna_rad_qkv_norm_rope_kv_store, nullptr, nullptr, nullptr,
      cdna_shape_qkv_norm_rope_kv_store },

    { "gelu_mul_quant_i8g", "gelu_mul_quant_i8g", "quant",
      "gelu_tanh(gate) * up and quant_act_i8g quantiser in one pass over the row",
      "n a multiple of 128; Wave64 half-wave group reduction",
      "bf16 gate_up in, int8 out row-major with f32 scale per (row, 128 columns), optional bf16 out",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY,
      ROW(cGeluMulQuantI8g), NOTUNE,
      nullptr, nullptr, cdna_rad_gelu_mul_quant_i8g, nullptr, nullptr, nullptr,
      cdna_shape_gelu_mul_quant_i8g },

    { "rmsnorm_had_quant_i8g_bf16", "rmsnorm_had_quant_i8g", "quant",
      "optional residual add, RMS norm, 128-wide Walsh-Hadamard, and per-(row, 128) int8 quantiser",
      "group 128, n a multiple of 128; one workgroup per row",
      "bf16 x, optional residual, gain and optional unrotated out_bf16, i8 q, f32 scale",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY,
      ROW(cHadQuantI8g), NOTUNE,
      nullptr, nullptr, cdna_rad_rmsnorm_had_quant_i8g, nullptr, nullptr, nullptr,
      cdna_shape_rmsnorm_had_quant_i8g },

    { "rmsnorm_had_quant_iq8r_bf16", "rmsnorm_had_quant_i8g", "quant",
      "optional residual add, RMS norm, 128-wide Walsh-Hadamard, and per-(row, 256) int8 quantiser (IQ8R)",
      "group 256, n a multiple of 256; one workgroup per row",
      "bf16 x, optional residual, gain and optional unrotated out_bf16, i8 q, f32 scale",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY,
      ROW(cHadQuantIq8r), NOTUNE,
      nullptr, nullptr, cdna_rad_rmsnorm_had_quant_i8g, nullptr, nullptr, nullptr,
      cdna_shape_rmsnorm_had_quant_i8g },

    { "layernorm_bf16", "layernorm", "norm",
      "layer norm with gain and optional bias in two passes",
      "any n; one workgroup per row",
      "bf16 x and y, bf16/f16/f32 gain and bias, fp32 reduction",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY,
      ROW(cNormBf16), NOTUNE,
      nullptr, nullptr, cdna_rad_layernorm, nullptr, nullptr, nullptr, cdna_shape_layernorm },

    { "add_bf16", "add", "elem",
      "a + b with row broadcast on b and optional div",
      "any n; fp32 sum rounded once",
      "bf16 in and out",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY,
      ROW(cBf16Row), NOTUNE,
      nullptr, nullptr, cdna_rad_add, nullptr, nullptr, nullptr, cdna_shape_binary },

    { "add_f16", "add", "elem",
      "a + b with row broadcast on b and optional div",
      "any n; fp32 sum rounded once",
      "f16 in and out",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY,
      ROW(cF16Row), NOTUNE,
      nullptr, nullptr, cdna_rad_add, nullptr, nullptr, nullptr, cdna_shape_binary },

    { "add_f32", "add", "elem",
      "a + b with row broadcast on b and optional div",
      "any n; fp32 arithmetic",
      "f32 in and out",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY,
      ROW(cF32Row), NOTUNE,
      nullptr, nullptr, cdna_rad_add, nullptr, nullptr, nullptr, cdna_shape_binary },

    { "mul_bf16", "mul", "elem",
      "a * b with row broadcast on b",
      "any n; fp32 product rounded once",
      "bf16 in and out",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY,
      ROW(cBf16Row), NOTUNE,
      nullptr, nullptr, cdna_rad_mul, nullptr, nullptr, nullptr, cdna_shape_binary },

    { "mul_f16", "mul", "elem",
      "a * b with row broadcast on b",
      "any n; fp32 product rounded once",
      "f16 in and out",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY,
      ROW(cF16Row), NOTUNE,
      nullptr, nullptr, cdna_rad_mul, nullptr, nullptr, nullptr, cdna_shape_binary },

    { "mul_f32", "mul", "elem",
      "a * b with row broadcast on b",
      "any n; fp32 product",
      "f32 in and out",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY,
      ROW(cF32Row), NOTUNE,
      nullptr, nullptr, cdna_rad_mul, nullptr, nullptr, nullptr, cdna_shape_binary },

    { "scale_bf16", "scale", "elem",
      "x * s with a single scalar weight s broadcast over [M, n]",
      "any n; fp32 product rounded once",
      "bf16 in and out",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY,
      ROW(cBf16Row), NOTUNE,
      nullptr, nullptr, cdna_rad_scale, nullptr, nullptr, nullptr, cdna_shape_scale },

    { "scale_f32", "scale", "elem",
      "x * s with a single scalar weight s broadcast over [M, n]",
      "any n; fp32 product",
      "f32 in and out",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY,
      ROW(cF32Row), NOTUNE,
      nullptr, nullptr, cdna_rad_scale, nullptr, nullptr, nullptr, cdna_shape_scale },

    { "fill_bf16", "fill", "elem", "fill [M, n] with constant value", "any n", "bf16 out",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cFillBf16), NOTUNE,
      nullptr, nullptr, cdna_rad_fill, nullptr, nullptr, nullptr, cdna_shape_fill },
    { "fill_f16", "fill", "elem", "fill [M, n] with constant value", "any n", "f16 out",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cFillF16), NOTUNE,
      nullptr, nullptr, cdna_rad_fill, nullptr, nullptr, nullptr, cdna_shape_fill },
    { "fill_f32", "fill", "elem", "fill [M, n] with constant value", "any n", "f32 out",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cFillF32), NOTUNE,
      nullptr, nullptr, cdna_rad_fill, nullptr, nullptr, nullptr, cdna_shape_fill },
    { "fill_i32", "fill", "elem", "fill [M, n] with integer constant value", "any n", "i32 out",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cFillI32), NOTUNE,
      nullptr, nullptr, cdna_rad_fill, nullptr, nullptr, nullptr, cdna_shape_fill },
    { "fill_i64", "fill", "elem", "fill [M, n] with integer constant value", "any n", "i64 out",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cFillI64), NOTUNE,
      nullptr, nullptr, cdna_rad_fill, nullptr, nullptr, nullptr, cdna_shape_fill },

    { "cast_bf16_f32", "cast", "elem", "bf16 to f32", "any n", "bf16 in, f32 out",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cCastBf16F32), NOTUNE,
      nullptr, nullptr, cdna_rad_cast, nullptr, nullptr, nullptr, cdna_shape_cast },
    { "cast_f32_bf16", "cast", "elem", "f32 to bf16", "any n", "f32 in, bf16 out",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cCastF32Bf16), NOTUNE,
      nullptr, nullptr, cdna_rad_cast, nullptr, nullptr, nullptr, cdna_shape_cast },
    { "cast_bf16_bf16", "cast", "elem", "bf16 copy", "any n", "bf16 in and out",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cCastBf16), NOTUNE,
      nullptr, nullptr, cdna_rad_cast, nullptr, nullptr, nullptr, cdna_shape_cast },
    { "cast_f32_f32", "cast", "elem", "f32 copy", "any n", "f32 in and out",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cCastF32), NOTUNE,
      nullptr, nullptr, cdna_rad_cast, nullptr, nullptr, nullptr, cdna_shape_cast },
    { "cast_f16_f32", "cast", "elem", "f16 to f32", "any n", "f16 in, f32 out",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cCastF16F32), NOTUNE,
      nullptr, nullptr, cdna_rad_cast, nullptr, nullptr, nullptr, cdna_shape_cast },
    { "cast_f32_f16", "cast", "elem", "f32 to f16", "any n", "f32 in, f16 out",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cCastF32F16), NOTUNE,
      nullptr, nullptr, cdna_rad_cast, nullptr, nullptr, nullptr, cdna_shape_cast },
    { "cast_bf16_f16", "cast", "elem", "bf16 to f16", "any n", "bf16 in, f16 out",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cCastBf16F16), NOTUNE,
      nullptr, nullptr, cdna_rad_cast, nullptr, nullptr, nullptr, cdna_shape_cast },
    { "cast_f16_bf16", "cast", "elem", "f16 to bf16", "any n", "f16 in, bf16 out",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cCastF16Bf16), NOTUNE,
      nullptr, nullptr, cdna_rad_cast, nullptr, nullptr, nullptr, cdna_shape_cast },
    { "cast_i64_f32", "cast", "elem", "i64 to f32", "any n", "i64 in, f32 out",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cCastI64F32), NOTUNE,
      nullptr, nullptr, cdna_rad_cast, nullptr, nullptr, nullptr, cdna_shape_cast },
    { "cast_i32_i64", "cast", "elem", "i32 to i64", "any n", "i32 in, i64 out",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cCastI32I64), NOTUNE,
      nullptr, nullptr, cdna_rad_cast, nullptr, nullptr, nullptr, cdna_shape_cast },
    { "cast_i64_i32", "cast", "elem", "i64 to i32", "any n", "i64 in, i32 out",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cCastI64I32), NOTUNE,
      nullptr, nullptr, cdna_rad_cast, nullptr, nullptr, nullptr, cdna_shape_cast },

    { "silu_bf16", "silu", "elem", "x * sigmoid(x)", "any n", "bf16 in and out, fp32 arithmetic",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cBf16Row), NOTUNE,
      nullptr, nullptr, cdna_rad_silu, nullptr, nullptr, nullptr, cdna_shape_unary },
    { "silu_f32", "silu", "elem", "x * sigmoid(x)", "any n", "f32 in and out",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cF32Row), NOTUNE,
      nullptr, nullptr, cdna_rad_silu, nullptr, nullptr, nullptr, cdna_shape_unary },
    { "gelu_bf16", "gelu", "elem", "exact erf GELU", "any n", "bf16 in and out, fp32 arithmetic",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cBf16Row), NOTUNE,
      nullptr, nullptr, cdna_rad_gelu, nullptr, nullptr, nullptr, cdna_shape_unary },
    { "sigmoid_bf16", "sigmoid", "elem", "1 / (1 + exp(-x))", "any n", "bf16 in and out, fp32 arithmetic",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cBf16Row), NOTUNE,
      nullptr, nullptr, cdna_rad_sigmoid, nullptr, nullptr, nullptr, cdna_shape_unary },

    { "logit_softcap_bf16", "logit_softcap", "elem", "cap * tanh(x / cap)", "any n",
      "bf16 in and out, fp32 arithmetic",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cSoftcapBf16), NOTUNE,
      nullptr, nullptr, cdna_rad_logit_softcap, nullptr, nullptr, nullptr, cdna_shape_unary },
    { "logit_softcap_f32", "logit_softcap", "elem", "cap * tanh(x / cap)", "any n",
      "f32 in and out",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cSoftcapF32), NOTUNE,
      nullptr, nullptr, cdna_rad_logit_softcap, nullptr, nullptr, nullptr, cdna_shape_unary },

    { "act_mul_silu_bf16", "act_mul", "elem", "silu(a) * b, rounded after act", "any n",
      "bf16 in and out, fp32 arithmetic",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cActSilu), NOTUNE,
      nullptr, nullptr, cdna_rad_act_mul, nullptr, nullptr, nullptr, cdna_shape_binary },
    { "act_mul_gelu_bf16", "act_mul", "elem", "gelu(a) * b, exact erf, rounded after act", "any n",
      "bf16 in and out, fp32 arithmetic",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cActGelu), NOTUNE,
      nullptr, nullptr, cdna_rad_act_mul, nullptr, nullptr, nullptr, cdna_shape_binary },
    { "act_mul_gelu_tanh_bf16", "act_mul", "elem", "gelu_tanh(a) * b, rounded after act", "any n",
      "bf16 in and out, fp32 arithmetic",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cActGeluTanh), NOTUNE,
      nullptr, nullptr, cdna_rad_act_mul, nullptr, nullptr, nullptr, cdna_shape_binary },
    { "act_mul_sigmoid_bf16", "act_mul", "elem", "sigmoid(a) * b, rounded after act", "any n",
      "bf16 in and out, fp32 arithmetic",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cActSigmoid), NOTUNE,
      nullptr, nullptr, cdna_rad_act_mul, nullptr, nullptr, nullptr, cdna_shape_binary },
    { "act_mul_quick_gelu_bf16", "act_mul", "elem", "quick_gelu(a) * b, rounded after act", "any n",
      "bf16 in and out, fp32 arithmetic",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cActQuickGelu), NOTUNE,
      nullptr, nullptr, cdna_rad_act_mul, nullptr, nullptr, nullptr, cdna_shape_binary },

    { "silu_mul_bf16", "silu_mul", "elem",
      "silu(gate) * up over a fused [M, 2n] plane, gate first",
      "any n; unnarrowed product rounded once",
      "bf16 in and out, fp32 arithmetic",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cBf16Row), NOTUNE,
      nullptr, nullptr, cdna_rad_silu_mul, nullptr, nullptr, nullptr, cdna_shape_gate_up },

    { "gelu_mul_bf16", "gelu_mul", "elem",
      "gelu_tanh(gate) * up over a fused [M, 2n] plane, gate first (Gemma feed-forward)",
      "any n; unnarrowed product rounded once",
      "bf16 in and out, fp32 arithmetic",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cBf16Row), NOTUNE,
      nullptr, nullptr, cdna_rad_gelu_mul, nullptr, nullptr, nullptr, cdna_shape_gate_up },

    { "softmax_f32", "softmax", "elem",
      "row softmax with maximum subtracted",
      "any n; one 256-thread workgroup per row",
      "f32 in and out",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cSoftmax), NOTUNE,
      nullptr, nullptr, cdna_rad_softmax, nullptr, nullptr, nullptr, cdna_shape_unary },

    { "rope_bf16", "rope", "attn",
      "in-place rotary embedding over Q and K heads (neox, gptj, mrope, imrope, axial; YaRN; head ladder)",
      "head_dim even; rotary_dim optional and even",
      "bf16 qkv in place, i32/f32 positions, fp32 angles",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cRope), NOTUNE,
      nullptr, nullptr, cdna_rad_rope, nullptr, nullptr, nullptr, cdna_shape_rope },

    /* ---- gated delta net (cdna_gdn_conv.hip, cdna_gdn_norm.hip, cdna_gdn_chunk.hip,
     * cdna_gdn_recurrent.hip); no shape hooks where the head counts are not parameters ---- */
    { "gdn_conv_prep_w4_h128_bf16", "gdn_conv_prep", "gdn",
      "gdn prefill preamble: causal conv + silu + qkv split + q/k l2 norm + gate cumsum + beta",
      "conv width 4, head_k = head_v = 128, chunk 64, varlen cu",
      "bf16 x/state/q/k/v, bf16 or f32 conv weight and bias, f32 g/beta",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cGdnConvPrep), NOTUNE,
      nullptr, nullptr, cdna_rad_gdn_conv_prep, nullptr, nullptr, nullptr, nullptr },
    { "gdn_conv_update_w4_h128_bf16", "gdn_conv_update", "gdn",
      "gdn decode conv: rolling speculative window over the conv state cache",
      "conv width 4, head_k = head_v = 128, any q_len; out-of-window or negative-slot sequences "
      "skipped on the device",
      "bf16 x/state/q/k/v, bf16 or f32 conv weight and bias, i32 state_idx/num_accepted/cu",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cGdnConvUpdate), NOTUNE,
      nullptr, nullptr, cdna_rad_gdn_conv_update, nullptr, nullptr, nullptr, nullptr },
    { "gdn_gated_rmsnorm_bf16", "gdn_gated_rmsnorm", "gdn",
      "gated rms norm over a (token, head) row: o = rms(x) . w . act(z)",
      "channels 128, silu or sigmoid; z may be a column slice; o may alias x",
      "bf16 x/z/o, f32 or bf16 weight, fp32 reduction",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cGdnGatedRmsNorm), NOTUNE,
      nullptr, nullptr, cdna_rad_gdn_gated_rmsnorm, nullptr, nullptr, nullptr, cdna_shape_gdn_gated_rmsnorm },
    { "gdn_kkt_solve_k128_c64", "gdn_kkt_solve", "gdn",
      "gdn chunk preamble: blocked 16->32->64 inverse with split-f16 MFMA merges",
      "head_k 128, chunk 64, varlen via cu, any H/Hg ratio",
      "bf16 k, f32 beta/gate, bf16 or f32 A",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cGdnKktSolve), NOTUNE,
      nullptr, nullptr, cdna_rad_gdn_kkt_solve, nullptr, nullptr, nullptr, nullptr },
    { "gdn_chunk_scan_k128_v128_c64", "gdn_chunk_scan", "gdn",
      "gated delta net chunked scan, state resident in MFMA accumulators",
      "head_k 128, head_v 128, chunk 64, varlen via cu, optional h0/ht/state_idx",
      "bf16 q/k/v/o, bf16 or f32 A, f32 gate/beta, f32 or f16 state",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cGdnChunkScan), NOTUNE,
      nullptr, nullptr, cdna_rad_gdn_chunk_scan, nullptr, nullptr, nullptr, nullptr },
    { "gdn_conv_recurrent_update_k128_v128_bf16", "gdn_conv_recurrent_update", "gdn",
      "gdn decode conv then recurrence, q/k/v staged in scratch (byte-identical to the pair)",
      "conv width 4, head_k/head_v 128; the two rows' own limits",
      "as gdn_conv_update_w4_h128_bf16 and gdn_recurrent_update_k128_v128_bf16",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cGdnConvRecurrent), NOTUNE,
      nullptr, nullptr, cdna_rad_gdn_conv_recurrent_update, cdna_rad_gdn_conv_recurrent_update_scratch,
      nullptr, nullptr, nullptr },
    { "gdn_recurrent_update_k128_v128_bf16", "gdn_recurrent_update", "gdn",
      "gdn decode recurrence with the folded gated RMS norm; per_candidate and anchor state forms",
      "head_k/head_v 128, any value/key head ratio, padded paged state; anchor windows past 16 "
      "skipped on the device",
      "bf16 q/k/v/z/o, bf16 or f32 a/b, f32 A_log/dt_bias, f32 or f16 state, optional e4m3 o_q",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cGdnRecurrent), NOTUNE,
      nullptr, nullptr, cdna_rad_gdn_recurrent_update, nullptr, nullptr, nullptr, nullptr },

    { "grid_embed_bf16", "grid_embed", "elem",
      "x += bilinear (align_corners) resample of a side x side position table at each row's grid",
      "any n and side; edge taps clamped",
      "bf16/f16 x in place, bf16/f16/f32 table, i32 [4, M] coordinates, f32 taps",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cGridEmbed), NOTUNE,
      nullptr, nullptr, cdna_rad_grid_embed, nullptr, nullptr, nullptr, cdna_shape_grid_embed },

    { "rope_table_f32", "rope_table", "attn",
      "cos/sin table at each position's own row (rope's angles; YaRN; head ladder)",
      "rot even",
      "i32/i64 positions, f32/bf16/f16 table",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cRopeTable), NOTUNE,
      nullptr, nullptr, cdna_rad_rope_table, nullptr, nullptr, nullptr, cdna_shape_rope_table },

    { "rope_rows_bf16", "rope_rows", "attn",
      "in-place rotary embedding under its row-form name",
      "head_dim even; rotary_dim optional and even; byte-identical to rope",
      "bf16 qkv in place, i32/f32 positions, fp32 angles",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cRope), NOTUNE,
      nullptr, nullptr, cdna_rad_rope, nullptr, nullptr, nullptr, cdna_shape_rope },

    { "kv_store_bf16", "kv_store", "attn",
      "scatter K and V into a paged bf16 cache at slot_mapping",
      "any head_dim and block_size; negative slot skipped",
      "bf16 k and v, i32 slot_mapping, bf16 cache",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cKvBf16), NOTUNE,
      nullptr, nullptr, cdna_rad_kv_store, nullptr, nullptr, nullptr, cdna_shape_kv_store },

    { "kv_store_f16", "kv_store", "attn",
      "scatter K and V into a paged f16 cache at slot_mapping",
      "any head_dim and block_size; negative slot skipped",
      "bf16 k and v, i32 slot_mapping, f16 cache",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cKvF16), NOTUNE,
      nullptr, nullptr, cdna_rad_kv_store, nullptr, nullptr, nullptr, cdna_shape_kv_store },

    { "kv_store_fp8", "kv_store", "attn",
      "scatter K and V into a paged E4M3 cache at slot_mapping with inverse scale",
      "any head_dim and block_size; negative slot skipped",
      "bf16 k and v, i32 slot_mapping, fp8_e4m3 cache",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cKvFp8), NOTUNE,
      nullptr, nullptr, cdna_rad_kv_store, nullptr, nullptr, nullptr, cdna_shape_kv_store },

    { "kv_store_i8", "kv_store", "attn",
      "scatter K and V into a paged int8 cache at slot_mapping with per-(token, head) f16 scales",
      "any head_dim and block_size; negative slot skipped",
      "bf16 k and v, i32 slot_mapping, i8 cache [blocks, kv_heads, block_size, 2*head_dim+4]",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cKvI8), NOTUNE,
      nullptr, nullptr, cdna_rad_kv_store, nullptr, nullptr, nullptr, cdna_shape_kv_store },

    { "embed_lookup_iqr", "embed_lookup", "gemm",
      "embedding gather from a trellis table (IQR), each step's rows decoded from their run's "
      "codes, then each 128 rotated back by the unnormalised Hadamard; out-of-shard ids yield zero",
      "n_embd a multiple of 128",
      "i32 tokens, trellis wte (table or computed, bf16 or E4M3-under-f32 scales), bf16 x",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cEmbedIqr), NOTUNE,
      nullptr, nullptr, cdna_rad_embed_lookup_iqr, nullptr,
      cdna_layout_embed_iqr, cdna_relayout_embed_iqr, cdna_shape_embed_lookup,
      cdna_unrelayout_embed_iqr },

    { "embed_lookup_bf16", "embed_lookup", "gemm",
      "embedding gather with optional wscale and mult, out-of-shard ids yielding a zero row",
      "any n_embd",
      "i32 tokens, bf16 wte and x",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cEmbed), NOTUNE,
      nullptr, nullptr, cdna_rad_embed_lookup, nullptr, nullptr, nullptr, cdna_shape_embed_lookup },

    { "gather_rows_bf16", "gather_rows", "elem", "y[r] = x[idx[r]]", "any n", "bf16 rows, i32 idx",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cGatherBf16), NOTUNE,
      nullptr, nullptr, cdna_rad_gather_rows, nullptr, nullptr, nullptr, cdna_shape_gather_rows },
    { "gather_rows_f32", "gather_rows", "elem", "y[r] = x[idx[r]]", "any n", "f32 rows, i32 idx",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cGatherF32), NOTUNE,
      nullptr, nullptr, cdna_rad_gather_rows, nullptr, nullptr, nullptr, cdna_shape_gather_rows },

    { "scatter_rows_bf16", "scatter_rows", "elem", "x[idx[r]] = v[r]", "any n; distinct indices",
      "bf16 rows, i32 idx",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cScatterBf16), NOTUNE,
      nullptr, nullptr, cdna_rad_scatter_rows, nullptr, nullptr, nullptr, cdna_shape_scatter_rows },
    { "scatter_rows_f32", "scatter_rows", "elem", "x[idx[r]] = v[r]", "any n; distinct indices",
      "f32 rows, i32 idx",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cScatterF32), NOTUNE,
      nullptr, nullptr, cdna_rad_scatter_rows, nullptr, nullptr, nullptr, cdna_shape_scatter_rows },

    { "kv_len_trim_i32", "kv_len_trim", "kv",
      "per-sequence context lengths less trim, floored at zero",
      "max_seqs <= 64; one wave64 workgroup",
      "i32 seqused, tail and out",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cKvLenTrim), NOTUNE,
      nullptr, nullptr, cdna_rad_kv_len_trim, nullptr, nullptr, nullptr, cdna_shape_kv_len_trim },

    { "mul_weight_bf16", "mul_weight", "elem",
      "y = x * w, `w` a scalar or one-row weight",
      "any n; scalar or row broadcast",
      "bf16 x and y, bf16 or f32 w",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cMulWeightBf16), NOTUNE,
      nullptr, nullptr, cdna_rad_mul_weight, nullptr, nullptr, nullptr, cdna_shape_mul_weight },

    { "mul_weight_f32", "mul_weight", "elem",
      "y = x * w into f32 output, `w` a scalar or one-row weight",
      "any n; scalar or row broadcast",
      "bf16 or f32 x and w, f32 y",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cMulWeightF32), NOTUNE,
      nullptr, nullptr, cdna_rad_mul_weight, nullptr, nullptr, nullptr, cdna_shape_mul_weight },

    { "pool_rows_bf16", "pool_rows", "elem",
      "mean of each k consecutive rows, rounded to bf16, then scaled by mult",
      "any n and k; M a multiple of k",
      "bf16 in and out, fp32 sum",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cPoolRowsBf16), NOTUNE,
      nullptr, nullptr, cdna_rad_pool_rows, nullptr, nullptr, nullptr, cdna_shape_pool_rows },

    { "qk_norm_rope_bf16", "qk_norm_rope", "attn",
      "per-head Q/K RMS norm (and optional weightless V norm) then rotary embedding (neox, gptj, blocks, gptj_blocks, imrope, axial)",
      "even head_dim <= 1024; one Wave64 per head",
      "bf16 qkv in place, bf16/f32 gains, i32/f32 positions",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cQkNormRope), NOTUNE,
      nullptr, nullptr, cdna_rad_qk_norm_rope, nullptr, nullptr, nullptr, cdna_shape_qk_norm_rope },

    /* ---- cdna_quant.hip ---- */
    { "quant_act_fp8_bf16", "quant_act_fp8", "quant",
      "symmetric per-(row, group) E4M3 activation quantiser: scale = amax / 448, 1 for all-zero",
      "group 128, n a multiple of 4; Wave64 butterfly reduction",
      "bf16 x, fp8_e4m3 q, f32 scale",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cQuantFp8), NOTUNE,
      nullptr, nullptr, cdna_rad_quant_act_fp8, nullptr, nullptr, nullptr, cdna_shape_quant_act_fp8 },

    { "quant_act_i8_bf16", "quant_act_i8", "quant",
      "symmetric per-row int8 activation quantiser in step order with group-major asum",
      "group 128, n a multiple of 16",
      "bf16 x, i8 q, f32 scale [M], optional f32 asum [n/group, Mpad]",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cQuantI8), NOTUNE,
      nullptr, nullptr, cdna_rad_quant_act_i8, nullptr, nullptr, nullptr, cdna_shape_quant_act_i8 },

    { "quant_act_i8g_bf16", "quant_act_i8g", "quant",
      "symmetric per-(row, group) int8 activation quantiser: scale = amax / 127, 1 for all-zero",
      "group 128, n a multiple of 4; row-major codes",
      "bf16 x, i8 q, f32 scale",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cQuantI8g), NOTUNE,
      nullptr, nullptr, cdna_rad_quant_act_i8g, nullptr, nullptr, nullptr, cdna_shape_quant_act_i8g },

    { "quant_act_i8g256_bf16", "quant_act_i8g", "quant",
      "symmetric per-(row, 256) int8 activation quantiser: scale = amax / 127, 1 for all-zero",
      "group 256, n a multiple of 4; row-major codes",
      "bf16 x, i8 q, f32 scale",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cQuantI8g256), NOTUNE,
      nullptr, nullptr, cdna_rad_quant_act_i8g, nullptr, nullptr, nullptr, cdna_shape_quant_act_i8g },

    { "gated_quant_fp8_bf16", "gated_quant_fp8", "quant",
      "act(gate) * up over a fused [M, 2n] projection, then per-group E4M3 quantiser",
      "group 128, n a multiple of 128",
      "bf16 gate_up, fp8_e4m3 q, f32 scale, optional bf16 out_bf16",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cGateQuantFp8), NOTUNE,
      nullptr, nullptr, cdna_rad_gated_quant_fp8, nullptr, nullptr, nullptr,
      cdna_shape_gated_quant_fp8 },

    { "had_quant_act_i8g_bf16", "had_quant_act_i8g", "quant",
      "128-wide Walsh-Hadamard rotation on Wave64, then per-(row, 128) symmetric int8",
      "group 128, n a multiple of 128; row-major codes",
      "bf16 x, i8 q, f32 scale",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cHadQuantI8g), NOTUNE,
      nullptr, nullptr, cdna_rad_had_quant_act_i8g, nullptr, nullptr, nullptr,
      cdna_shape_quant_act_i8g },

    { "had_quant_act_iq8r_bf16", "had_quant_act_i8g", "quant",
      "128-wide Walsh-Hadamard rotation on Wave64, then per-(row, 256) symmetric int8 (IQ8R)",
      "group 256, n a multiple of 256; two 128-wide FWHT blocks per scale",
      "bf16 x, i8 q, f32 scale",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cHadQuantIq8r), NOTUNE,
      nullptr, nullptr, cdna_rad_had_quant_act_i8g, nullptr, nullptr, nullptr,
      cdna_shape_quant_act_i8g },

    { "gated_had_quant_i8g_bf16", "gated_had_quant_i8g", "quant",
      "act(gate) * up, 128-wide Walsh-Hadamard rotation, then per-(row, 128) symmetric int8",
      "group 128, n a multiple of 128; row-major codes",
      "bf16 gate_up, i8 q, f32 scale, optional bf16 out_bf16",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cGatedHadQuantI8g), NOTUNE,
      nullptr, nullptr, cdna_rad_gated_had_quant_i8g, nullptr, nullptr, nullptr,
      cdna_shape_gated_had_quant_i8g },

    { "gated_had_quant_iq8r_bf16", "gated_had_quant_i8g", "quant",
      "act(gate) * up, 128-wide Walsh-Hadamard rotation, then per-(row, 256) symmetric int8 (IQ8R)",
      "group 256, n a multiple of 256; two 128-wide FWHT blocks per scale",
      "bf16 gate_up, i8 q, f32 scale, optional bf16 out_bf16",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cGatedHadQuantIq8r), NOTUNE,
      nullptr, nullptr, cdna_rad_gated_had_quant_i8g, nullptr, nullptr, nullptr,
      cdna_shape_gated_had_quant_i8g },

    { "dequant_fp8_bf16", "dequant", "quant",
      "y = q * scale from E4M3 codes and f32 group scales",
      "any n and group",
      "fp8_e4m3 q, f32 scale, bf16 y",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cDequantFp8), NOTUNE,
      nullptr, nullptr, cdna_rad_dequant, nullptr, nullptr, nullptr, cdna_shape_dequant },

    { "dequant_i8_bf16", "dequant", "quant",
      "y = q * scale from int8 codes and f32 group scales",
      "any n and group",
      "i8 q, f32 scale, bf16 y",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cDequantI8), NOTUNE,
      nullptr, nullptr, cdna_rad_dequant, nullptr, nullptr, nullptr, cdna_shape_dequant },

    /* ---- cdna_gemm_bf16.hip & cdna_vocab_bf16.hip ---- */
    { "gemm_nt_bf16_m16", "gemm_nt", "gemm",
      "a[M,K] @ b[N,K]^T at decode/verify heights (M <= 16) via Wave64 dot2_f32_f16",
      "M <= 16, K a multiple of 8; activations staged in LDS, weights streamed",
      "bf16 a, b and y, fp32 accumulation",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_GEMM_M16,
      ROW(cGemmM16), tGemmM16, NELEM(tGemmM16), nullptr,
      nullptr, nullptr, cdna_rad_gemm_nt_bf16_m16, nullptr, nullptr, nullptr, cdna_shape_gemm_nt },

    { "gemm_nt_f16_m16", "gemm_nt", "gemm",
      "a[M,K] @ b[N,K]^T at decode/verify heights (M <= 16) via Wave64 dot2_f32_f16",
      "M <= 16, K a multiple of 8; activations staged in LDS, weights streamed",
      "f16 a, b and y, fp32 accumulation",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_GEMM_M16,
      ROW(cGemmM16F16), tGemmM16, NELEM(tGemmM16), nullptr,
      nullptr, nullptr, cdna_rad_gemm_nt_bf16_m16, nullptr, nullptr, nullptr, cdna_shape_gemm_nt },

    { "gemm_nt_bf16_tiled", "gemm_nt", "gemm",
      "a[M,K] @ b[N,K]^T at prefill heights (M >= 17), 128x128 LDS tiles",
      "M >= 17, K a multiple of 32, N >= 8; 8x8 f32 accumulators per lane",
      "bf16 a, b and y, fp32 accumulation",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_GEMM_TILED,
      ROW(cGemmNTTiled), NOTUNE,
      nullptr, nullptr, cdna_rad_gemm_nt_bf16_tiled, nullptr, nullptr, nullptr, cdna_shape_gemm_nt },

    { "gemm_nt_f32_bf16", "gemm_nt_f32", "gemm",
      "bf16 activations times f32 or bf16 weights with f32 accumulation and output",
      "one wave per (m, n) output element",
      "bf16 a, f32 (w_dtype f32, the default) or bf16 b, f32 y",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY,
      ROW(cGemmNtF32), NOTUNE,
      nullptr, nullptr, cdna_rad_gemm_nt_f32, nullptr, nullptr, nullptr, cdna_shape_gemm_nt_f32 },

    { "gemm_nt_bias_bf16", "gemm_nt_bias", "gemm",
      "y = res + act(a @ b^T + bias) via CDNA1 MFMA 16x16x16bf16_1k 64x64 tiled GEMM",
      "any M, N, K; optional gelu/gelu_tanh and residual add",
      "bf16 a, b, res and y, bf16 or f32 bias, fp32 accumulation",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY,
      ROW(cGemmNtBias), NOTUNE,
      nullptr, nullptr, cdna_rad_gemm_nt_bias, nullptr, nullptr, nullptr, cdna_shape_gemm_nt_bias },

    { "attn_dense_bf16", "attn_dense", "attn",
      "unpaged varlen attention over cu_seqlens segments (vision and encoder towers)",
      "head_dim <= 512, any gqa, causal or non-causal, optional window and block",
      "bf16 q, k, v and out, i32 cu_seqlens, fp32 softmax",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY,
      ROW(cAttnDenseBf16), NOTUNE,
      nullptr, nullptr, cdna_rad_attn_dense, nullptr, nullptr, nullptr, cdna_shape_attn_dense },

    { "logits_gemm_bf16", "logits_gemm", "vocab",
      "logits[M, n_vocab] = x[M, n_embd] @ lm_head[n_vocab, n_embd]^T in f32",
      "M <= 16 skinny Wave64 dot2, M > 16 128x128 LDS tiled; supports plain bf16 and block/row-scaled E4M3 or int8 heads",
      "bf16 x, bf16 or joined E4M3/int8 lm_head, f32 logits",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY,
      ROW(cLogitsGemm), tImpl2, NELEM(tImpl2), impl_tune_valid,
      nullptr, nullptr, cdna_rad_logits_gemm_bf16, nullptr,
      cdna_layout_logits_head, cdna_relayout_logits_head, cdna_shape_logits_gemm },

    { "logits_gemm_vocab_iqr", "logits_gemm_vocab", "vocab",
      "the vocabulary-weighted IQR head: the input rotated by fwht128 and held at sixteen bits "
      "(hi and lo int8 planes a (token, 128)), each class's computed-trellis rows decoded where "
      "they are read (the gemm_nt_q_iqr kernels), f32 logits written at each row's id",
      "any M; n_embd a multiple of 128; each class a multiple of its trellis run",
      "bf16 x, classes of tcq_code=mad codes under one f32 scale a row, f32 logits",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cLogitsVocabIqr), NOTUNE,
      nullptr, nullptr, cdna_rad_logits_gemm_vocab_iqr, cdna_rad_logits_gemm_vocab_iqr_scratch,
      cdna_layout_vocab_iqr, cdna_relayout_vocab_iqr, nullptr, cdna_unrelayout_vocab_iqr },

    /* ---- cdna_anima_ops.hip ---- */

    /* --- image generation (Anima), cdna_anima_ops.hip --- */
    { "timestep_embed", "timestep_embed", "elem",
      "sinusoidal timestep embedding (double transcendentals rounded once), or the curve table form",
      "any M, row pitch honoured", "f32 t, bf16 or f32 y",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cGenBf16F32), NOTUNE,
      nullptr, nullptr, cdna_rad_timestep_embed, nullptr, nullptr, nullptr, nullptr },
    { "rms_mod_bf16", "rms_mod", "norm",
      "gated residual then modulated rms / layer / no norm with shift and scale rows: a workgroup a row",
      "n <= 8192, any n; s and g column slices at their own pitch; optional colmap",
      "bf16 rows, gain and table, fp32 sums",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cGenRmsMod), NOTUNE,
      nullptr, nullptr, cdna_rad_rms_mod, nullptr, nullptr, nullptr, nullptr },
    { "gate_add_bf16", "gate_add", "elem",
      "x += act(gate row) * y, the reference's roundings, act tanh or none",
      "any M and n, row pitches honoured", "bf16",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cGenBf16), NOTUNE,
      nullptr, nullptr, cdna_rad_gate_add, nullptr, nullptr, nullptr, nullptr },
    { "chan_affine", "chan_affine", "elem",
      "a per-channel affine from parameter lists; `round` 0 keeps the lists and arithmetic f32",
      "n <= 128, row pitches honoured", "bf16 or f32 x and y",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cGenAffine), NOTUNE,
      nullptr, nullptr, cdna_rad_chan_affine, nullptr, nullptr, nullptr, nullptr },
    { "l2norm_chan_bf16", "l2norm_chan", "norm",
      "unit-L2 channel norm, scaled, optional silu: a wave a pixel",
      "any n, row pitches honoured", "bf16 x and y, bf16 or f32 gamma",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cGenBf16), NOTUNE,
      nullptr, nullptr, cdna_rad_l2norm_chan, nullptr, nullptr, nullptr, nullptr },
    { "to_rgba8_bf16", "to_rgba8", "elem", "decoded pixels to bytes",
      "any M and n, row pitches honoured", "bf16 in, u8 out",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cGenBf16), NOTUNE,
      nullptr, nullptr, cdna_rad_to_rgba8, nullptr, nullptr, nullptr, nullptr },
    { "lane_gather", "lane_gather", "elem", "each entry's rows out of its lane",
      "any n, row pitches honoured; 16/8/4/2/1-byte copies", "any dtype, src and y alike",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cGenLaneAny), NOTUNE,
      nullptr, nullptr, cdna_rad_lane_gather, nullptr, nullptr, nullptr, nullptr },
    { "lane_store", "lane_store", "elem", "one source's rows into several lanes",
      "any n, row pitches honoured; 16/8/4/2/1-byte copies", "any dtype, src and dst alike",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cGenLaneAny), NOTUNE,
      nullptr, nullptr, cdna_rad_lane_store, nullptr, nullptr, nullptr, nullptr },
    { "randn_lanes", "randn_lanes", "elem",
      "a lane's rows from its seed's Philox normal stream, bit-identical to libref's",
      "any n, row pitch honoured", "bf16 or f32 lanes; i32 flags/lane/cu, u32 seed",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cGenLaneFlt), NOTUNE,
      nullptr, nullptr, cdna_rad_randn_lanes, nullptr, nullptr, nullptr, nullptr },
    { "flow_euler", "flow_euler", "elem",
      "a flow-matching Euler step with guidance, preview and repaint",
      "any n, row pitches honoured", "bf16 or f32 v/state/preview/inp alike; f32 scalars and mask",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cGenLaneFlt), NOTUNE,
      nullptr, nullptr, cdna_rad_flow_euler, nullptr, nullptr, nullptr, nullptr },
    { "iota", "iota", "elem", "an arithmetic index sequence", "contiguous", "i32 or i64",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, nullptr, 0, NOTUNE,
      nullptr, nullptr, cdna_rad_iota, nullptr, nullptr, nullptr, nullptr },
    { "cu_repeat", "cu_repeat", "elem", "bounds of equal sequences from a device length",
      "contiguous", "i32 or i64",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, nullptr, 0, NOTUNE,
      nullptr, nullptr, cdna_rad_cu_repeat, nullptr, nullptr, nullptr, nullptr },

    { "gather_rows2", "gather_rows2", "elem", "rows from two sources by a signed index",
      "any M and n; one block a row, or one block in order when b is y",
      "2- or 4-byte rows, i32 or i64 idx",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cGenLaneAny2), NOTUNE,
      nullptr, nullptr, cdna_rad_gather_rows2, nullptr, nullptr, nullptr, nullptr },

    /* ---- cdna_attn_cross.hip ---- */
    { "attn_cross_bf16", "attn_cross", "attn",
      "unpaged varlen cross attention, keys a run of their own per entry (cu_k), MFMA flash attention",
      "head_dim 64/128/192/256, any gqa, causal or non-causal (from each run's start)",
      "bf16 q, k, v and out, i32 cu_seqlens and cu_k, f16 MFMA products, fp32 softmax",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY,
      ROW(cAttnCrossBf16), NOTUNE,
      nullptr, nullptr, cdna_rad_attn_cross, nullptr, nullptr, nullptr, cdna_shape_attn_cross },

    /* Optional, ahead of attn_dense_bf16 (higher priority wins): the same constraints as the scalar
     * row; the launcher itself hands window / window_right / block / cu_div != 1 / head_dim not in
     * {64,128,192,256} / non-bf16 to cdna_rad_attn_dense, so it is a strict superset. */
    { "attn_dense_mfma_bf16", "attn_dense", "attn",
      "unpaged varlen attention over cu_seqlens segments, MFMA flash attention (scalar fallback)",
      "head_dim 64/128/192/256 MFMA without window/block/cu_div; else the scalar kernel (head_dim <= 512)",
      "bf16 q, k, v and out, i32 cu_seqlens, f16 MFMA products, fp32 softmax",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ATTN_DECODE,
      ROW(cAttnDenseBf16), NOTUNE,
      nullptr, nullptr, cdna_rad_attn_dense_mfma, nullptr, nullptr, nullptr, cdna_shape_attn_dense },

    /* ---- cdna_vae2d.hip ---- */
    { "conv2d_nhwc_bf16", "conv2d_nhwc", "conv",
      "an image convolution as an implicit GEMM on the bf16 MFMA over (tap, cin), the weight read as "
      "stored ([cout][cin][k][k]); nearest-2x upsampling, same/down/causal padding and stride folded "
      "into per-thread receptive-field offsets",
      "k 1 or 3 with cin % 8 == 0: 128 or 256 pixels x 192/128/96/64/16 output channels a block, "
      "8 (k 3) or 32 (k 1) input channels a K stage; anything else a direct kernel; x and y row "
      "pitches honoured (y may be a column slice)",
      "bf16 image, weight and bias, fp32 accumulate, bias after the product, one RTNE rounding",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY,
      ROW(cConvNhwc), NOTUNE,
      nullptr, nullptr, cdna_rad_conv2d_nhwc, nullptr, nullptr, nullptr, cdna_shape_conv2d_nhwc },

    { "d2s_add_bf16", "d2s_add", "elem",
      "an upsampling shortcut added in (Wan's DupUp3D on one frame)",
      "any M, row pitches honoured; a thread an output element",
      "bf16, the add f32 rounded once",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY,
      ROW(cSpaceDepth), NOTUNE,
      nullptr, nullptr, cdna_rad_d2s_add, nullptr, nullptr, nullptr, cdna_shape_d2s_add },

    { "s2d_avg_add_bf16", "s2d_avg_add", "elem",
      "a downsampling shortcut added in (Wan's AvgDown3D on one frame)",
      "any M, row pitches honoured; a thread an output element",
      "bf16, the group sum f32, libref's two roundings",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY,
      ROW(cSpaceDepth), NOTUNE,
      nullptr, nullptr, cdna_rad_s2d_avg_add, nullptr, nullptr, nullptr, cdna_shape_s2d_avg_add },

    { "group_norm_bf16", "group_norm", "norm",
      "GroupNorm over all rows in three launches: per-part (count, mean, M2), their merge to mean "
      "and rstd, then the affine, modulation and SiLU",
      "n % groups == 0, groups <= 256, M n / groups < 2^31; row pitches honoured, y may alias x",
      "bf16 or f32 rows, bf16 or f32 gain, bias and modulation, f32 statistics",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY,
      ROW(cGroupNorm), NOTUNE,
      nullptr, nullptr, cdna_rad_group_norm, nullptr, nullptr, nullptr, cdna_shape_group_norm },

    /* ---- cdna_gemm_q.hip ---- */
    { "gemm_nt_q_i8a8_m16", "gemm_nt_q", "gemm",
      "CDNA1 MFMA 16x16x16i8 GEMM for i8a8 and i8a8h at M <= 64 (group 128)",
      "M <= 64, group 128, K a multiple of 128; 4 waves per block (16x64 output tile)",
      "i8 a with f32 a_scale [M, K/128], i8 b with bf16/f16/f32 b_scale [N, K/128], bf16 y",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_GEMM_M16,
      ROW(cGemmQI8a8M16), NOTUNE,
      nullptr, nullptr, cdna_rad_gemm_nt_q_i8a8_m16, nullptr,
      cdna_layout_gemm_nt_q_i8_rowmajor, cdna_relayout_gemm_nt_q_i8_rowmajor, cdna_shape_gemm_nt_q_i8a8 },

    { "gemm_nt_q_i8a8_tiled", "gemm_nt_q", "gemm",
      "CDNA1 MFMA 16x16x16i8 64x64 tiled GEMM for i8a8 and i8a8h at M >= 65 (group 128)",
      "M >= 65, group 128, K a multiple of 128; 64x64 block tile",
      "i8 a with f32 a_scale [M, K/128], i8 b with bf16/f16/f32 b_scale [N, K/128], bf16 y",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_GEMM_TILED,
      ROW(cGemmQI8a8Tiled), NOTUNE,
      nullptr, nullptr, cdna_rad_gemm_nt_q_i8a8_tiled, nullptr,
      cdna_layout_gemm_nt_q_i8_rowmajor, cdna_relayout_gemm_nt_q_i8_rowmajor, cdna_shape_gemm_nt_q_i8a8 },

    { "gemm_nt_q_iq8r_m16", "gemm_nt_q", "gemm",
      "CDNA1 MFMA 16x16x16i8 GEMM for i8a8 and i8a8h at M <= 64 (group 256, IQ8R)",
      "M <= 64, group 256, K a multiple of 256; 4 waves per block (16x64 output tile)",
      "i8 a with f32 a_scale [M, K/256], i8 b with plain or two-level b_scale, bf16 y",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_GEMM_M16,
      ROW(cGemmQIq8rM16), NOTUNE,
      nullptr, nullptr, cdna_rad_gemm_nt_q_i8a8_m16, nullptr,
      cdna_layout_gemm_nt_q_i8_rowmajor, cdna_relayout_gemm_nt_q_i8_rowmajor, cdna_shape_gemm_nt_q_i8a8 },

    { "gemm_nt_q_iq8r_tiled", "gemm_nt_q", "gemm",
      "CDNA1 MFMA 16x16x16i8 64x64 tiled GEMM for i8a8 and i8a8h at M >= 65 (group 256, IQ8R)",
      "M >= 65, group 256, K a multiple of 256; 64x64 block tile",
      "i8 a with f32 a_scale [M, K/256], i8 b with plain or two-level b_scale, bf16 y",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_GEMM_TILED,
      ROW(cGemmQIq8rTiled), NOTUNE,
      nullptr, nullptr, cdna_rad_gemm_nt_q_i8a8_tiled, nullptr,
      cdna_layout_gemm_nt_q_i8_rowmajor, cdna_relayout_gemm_nt_q_i8_rowmajor, cdna_shape_gemm_nt_q_i8a8 },

    { "gemm_nt_q_iqr", "gemm_nt_q", "gemm",
      "IQR-V3/V4 computed-trellis weight (tcq_code=mad) decoded where it is read, against the "
      "rotated int8 activation: M <= 4 a decode-and-dot GEMV, M >= 5 a 128-row MFMA 16x16x16i8 "
      "tile over weights decoded into LDS",
      "any M, group 128, K a multiple of 128, N a multiple of 16 and of the trellis run",
      "i8 a with f32 a_scale [M, K/128], trellis codes (2 to 7 bits, L 16) under one f32 scale a "
      "row and a factor a 128-K block or a bf16 scale a (row, 128), bf16 y",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_GEMM_M16,
      ROW(cGemmQIqr), NOTUNE,
      nullptr, nullptr, cdna_rad_gemm_nt_q_iqr, cdna_rad_gemm_nt_q_iqr_scratch,
      cdna_layout_gemm_nt_q_iqr, cdna_relayout_gemm_nt_q_iqr, cdna_shape_gemm_nt_q_i8a8,
      cdna_unrelayout_gemm_nt_q_iqr },

    { "gemm_nt_q_gated_iqr", "gemm_nt_q_gated", "gemm",
      "gemm_nt_q_iqr over the [2n, K] gate_up weight into scratch, then gated_had_quant_i8g "
      "over it (the pair it replaces, back to back)",
      "any M, group 128, K a multiple of 128, N a multiple of 256",
      "i8 a with f32 a_scale, IQR trellis b and b_scale, i8 q with f32 scale [M, n/128], "
      "optional bf16 out",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_GEMM_M16,
      ROW(cGemmQGatedIqr), NOTUNE,
      nullptr, nullptr, cdna_rad_gemm_nt_q_gated_iqr, cdna_rad_gemm_nt_q_gated_iqr_scratch,
      cdna_layout_gemm_nt_q_iqr, cdna_relayout_gemm_nt_q_iqr, nullptr,
      cdna_unrelayout_gemm_nt_q_iqr },

    { "gemm_nt_q_mxfp4a8", "gemm_nt_q", "gemm",
      "OCP-MXFP4 weight against quant_act_fp8's E4M3 activation: both decoded to f16, two "
      "16x16x16 f16 MFMAs a 32-K group folded in f32 at the group's E8M0 and the activation's scale",
      "any M, group 32, K a multiple of 128; 16x64 output tile",
      "fp8_e4m3 a with f32 a_scale [M, K/128], fp4_e2m1 b with e8m0 b_scale [N, K/32], bf16 y",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_GEMM_M16,
      ROW(cGemmQMxfp4a8), NOTUNE,
      nullptr, nullptr, cdna_rad_gemm_nt_q_mxfp4a8, nullptr,
      cdna_layout_gemm_nt_q_mxfp4, nullptr, nullptr },

    { "dflash_conv", "dflash_conv", "draft",
      "DFlash2 grouped dynamic depthwise convolution, f32 in tap order",
      "any T, hidden_size = NG * group_size",
      "bf16/f16 x, delta, base and out",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY,
      ROW(cDflashConv), NOTUNE,
      nullptr, nullptr, cdna_rad_dflash_conv, nullptr, nullptr, nullptr, nullptr },

    { "gemm_nt_q_w4a16asym_m64", "gemm_nt_q", "gemm",
      "asymmetric 4-bit weight against bf16 activation (M <= 4 fast vector dot, M <= 64 MFMA 16x16x16f16)",
      "M <= 64, group 128, K a multiple of 128",
      "bf16 a, u4 b, joined (scale, zero) b_scale, bf16 y",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_GEMM_M16,
      ROW(cGemmQW4a16M64), NOTUNE,
      nullptr, nullptr, cdna_rad_gemm_nt_q_w4a16_m64, nullptr,
      cdna_layout_gemm_nt_q_w4, cdna_relayout_gemm_nt_q_w4, nullptr },

    { "gemm_nt_q_w4a8i8_tiled", "gemm_nt_q", "gemm",
      "CDNA1 MFMA 16x16x16i8 64x64 tiled GEMM for asymmetric 4-bit weight against per-group i8 activation",
      "M >= 1, group 128, K a multiple of 128",
      "i8 a with f32 a_scale [M, K/128], u4 b, joined (scale, zero) b_scale, bf16 y",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_GEMM_TILED,
      ROW(cGemmQW4a8i8), NOTUNE,
      nullptr, nullptr, cdna_rad_gemm_nt_q_w4a8i8, nullptr,
      cdna_layout_gemm_nt_q_w4, cdna_relayout_gemm_nt_q_w4, nullptr },

    { "gemm_nt_q_w2a8_mfma", "gemm_nt_q", "gemm",
      "CDNA1 MFMA 16x16x16i8 GEMM for 2-bit asymmetric draft head against quant_act_i8 activation",
      "M >= 1, group 128, K a multiple of 128",
      "step-ordered i8 a with f32 a_scale [M] and a_sum [K/128, Mpad], u2 b, joined (scale, zero) b_scale, bf16 y",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_GEMM_M16,
      ROW(cGemmQW2a8), NOTUNE,
      nullptr, nullptr, cdna_rad_gemm_nt_q_w2a8, nullptr,
      cdna_layout_gemm_nt_q_w4, cdna_relayout_gemm_nt_q_w4, nullptr },

    { "gemm_nt_q_fp8a16_m16", "gemm_nt_q", "gemm",
      "bf16 activation against block-scaled E4M3 weight at decode heights (M <= 8)",
      "M <= 8, group 128, K a multiple of 128",
      "bf16 a, fp8_e4m3 b, bf16/f16/f32 b_scale, bf16 y",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_GEMM_FP8_M16,
      ROW(cGemmQFp8a16), NOTUNE,
      nullptr, nullptr, cdna_rad_gemm_nt_q_fp8a16_m1, nullptr,
      cdna_layout_gemm_nt_q_fp8_rowmajor, nullptr, cdna_shape_gemm_nt_q_fp8 },

    { "gemm_nt_q_fp8a8_m16", "gemm_nt_q", "gemm",
      "CDNA1 MFMA 16x16x16f16 GEMM for E4M3 activation and weight at M <= 16",
      "M <= 16, group 128, K a multiple of 128",
      "fp8_e4m3 a and b, f32 a_scale, bf16/f16/f32 b_scale, bf16 y",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_GEMM_FP8_M16,
      ROW(cGemmQFp8a8M16), NOTUNE,
      nullptr, nullptr, cdna_rad_gemm_nt_q_fp8a8_m16, nullptr,
      cdna_layout_gemm_nt_q_fp8_rowmajor, nullptr, cdna_shape_gemm_nt_q_fp8 },

    { "gemm_nt_q_fp8a8_tiled", "gemm_nt_q", "gemm",
      "CDNA1 MFMA 16x16x16f16 GEMM for E4M3 activation and weight at M >= 17",
      "M >= 17, group 128, K a multiple of 128",
      "fp8_e4m3 a and b, f32 a_scale, bf16/f16/f32 b_scale, bf16 y",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_GEMM_FP8_TILED,
      ROW(cGemmQFp8a8Tiled), NOTUNE,
      nullptr, nullptr, cdna_rad_gemm_nt_q_fp8a8_tiled, nullptr,
      cdna_layout_gemm_nt_q_fp8_rowmajor, nullptr, cdna_shape_gemm_nt_q_fp8 },

    /* ---- cdna_attn_paged.hip ---- */
    CDNA_ATTN_ROWS(128, 1)
    CDNA_ATTN_ROWS(128, 2)
    CDNA_ATTN_ROWS(128, 4)
    CDNA_ATTN_ROWS(128, 8)
    CDNA_ATTN_ROWS(128, 6)
    CDNA_ATTN_ROWS(128, 12)
    CDNA_ATTN_ROWS(128, 16)
    CDNA_ATTN_ROWS(256, 1)
    CDNA_ATTN_ROWS(256, 2)
    CDNA_ATTN_ROWS(256, 4)
    CDNA_ATTN_ROWS(256, 8)
    CDNA_ATTN_ROWS(256, 6)
    CDNA_ATTN_ROWS(256, 12)
    CDNA_ATTN_ROWS(256, 16)
    CDNA_ATTN_ROWS(512, 1)
    CDNA_ATTN_ROWS(512, 2)
    CDNA_ATTN_ROWS(512, 4)
    CDNA_ATTN_ROWS(512, 8)
    CDNA_ATTN_ROWS(512, 16)

    /* ---- cdna_dflash_f32.hip, cdna_sample_f32.hip & cdna_sample_pre_f32.hip ---- */
    { "row_topk_bf16", "row_topk", "moe",
      "exact per-row top-R over bf16 rows, ties to lower column",
      "R <= 64; one 256-thread workgroup per row",
      "bf16 x, i32 idx [M, R], f32 val [M, R], optional f32 pairs [M, R, 2]",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cRowTopkBf16), NOTUNE,
      nullptr, nullptr, cdna_rad_row_topk, nullptr, nullptr, nullptr, cdna_shape_row_topk },

    { "row_topk_f16", "row_topk", "moe",
      "exact per-row top-R over f16 rows, ties to lower column",
      "R <= 64; one 256-thread workgroup per row",
      "f16 x, i32 idx [M, R], f32 val [M, R], optional f32 pairs [M, R, 2]",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cRowTopkF16), NOTUNE,
      nullptr, nullptr, cdna_rad_row_topk, nullptr, nullptr, nullptr, cdna_shape_row_topk },

    { "row_topk_f32", "row_topk", "moe",
      "exact per-row top-R over f32 rows, ties to lower column",
      "R <= 64; one 256-thread workgroup per row",
      "f32 x, i32 idx [M, R], f32 val [M, R], optional f32 pairs [M, R, 2]",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cRowTopkF32), NOTUNE,
      nullptr, nullptr, cdna_rad_row_topk, nullptr, nullptr, nullptr, cdna_shape_row_topk },

    { "row_topk_merge_f32", "row_topk_merge", "select",
      "top-R of all-gathered per-rank candidate sets, one Wave64 per row",
      "R <= 64, world_size <= 8",
      "f32 gathered [M, world_size * R, 2], i32 idx [M, R], f32 val [M, R]",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cRowTopkMerge), NOTUNE,
      nullptr, nullptr, cdna_rad_row_topk_merge, nullptr, nullptr, nullptr, nullptr },

    { "dflash_select_bf16", "dflash_select", "draft",
      "DFlash2 greedy candidate walk over a draft block",
      "top_k <= 256; one Wave64 per sequence",
      "i32 cand, anchor and tokens, f32 unary, bf16 pred, succ and optional hp",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cDflashSelect), NOTUNE,
      nullptr, nullptr, cdna_rad_dflash_select, nullptr, nullptr, nullptr,
      cdna_shape_dflash_select },

    { "sample_penalties_f32", "sample_penalties", "sample",
      "presence, frequency and repetition penalties over token history",
      "one workgroup per row",
      "f32 logits INOUT, f32 params, i32 history",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cSampleF32), NOTUNE,
      nullptr, nullptr, cdna_rad_sample_penalties, nullptr, nullptr, nullptr,
      cdna_shape_sample_penalties },

    { "sample_dry_f32", "sample_dry", "sample",
      "DRY repetition penalty over token history",
      "one workgroup per row",
      "f32 logits INOUT, f32 params, i32 history, optional u8 breakers",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cSampleF32), NOTUNE,
      nullptr, nullptr, cdna_rad_sample_dry, nullptr, nullptr, nullptr,
      cdna_shape_sample_dry },

    { "sample_ngram_ban_f32", "sample_ngram_ban", "sample",
      "windowed no-repeat-ngram ban over token history",
      "one workgroup per row",
      "f32 logits INOUT, f32 params, i32 history, i32 ngram, optional i32 whitelist",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cSampleF32), NOTUNE,
      nullptr, nullptr, cdna_rad_sample_ngram_ban, nullptr, nullptr, nullptr,
      cdna_shape_sample_ngram_ban },

    { "sample_temp_f32", "sample_temp", "sample",
      "per-row temperature scaling in place",
      "one workgroup per row",
      "f32 logits INOUT, f32 params",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cSampleF32), NOTUNE,
      nullptr, nullptr, cdna_rad_sample_temp, nullptr, nullptr, nullptr,
      cdna_shape_sample_temp },

    { "sample_mask_f32", "sample_mask", "sample",
      "bitmask filter in place",
      "one workgroup per row",
      "f32 logits INOUT, f32 params, i32 bitmask",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cSampleF32), NOTUNE,
      nullptr, nullptr, cdna_rad_sample_mask, nullptr, nullptr, nullptr,
      cdna_shape_sample_mask },

    { "sample_argmax_f32", "sample_argmax", "sample",
      "greedy argmax, ties to lower token id",
      "one workgroup per row",
      "f32 logits, f32 params, i32 token",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cSampleF32), NOTUNE,
      nullptr, nullptr, cdna_rad_sample_argmax, nullptr, nullptr, nullptr,
      cdna_shape_sample_argmax },

    { "sample_topk_f32", "sample_topk", "sample",
      "per-row top-k candidate selection",
      "n_cand <= 1024; one workgroup per row",
      "f32 logits, f32 params, i32 cand_idx, f32 cand_val, optional i32 pairs",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cSampleF32), NOTUNE,
      nullptr, nullptr, cdna_rad_sample_topk, nullptr, nullptr, nullptr,
      cdna_shape_sample_topk },

    { "sample_logprobs_f32", "sample_logprobs", "sample",
      "per-row log-softmax statistics and top-k pairs",
      "k <= 64; one workgroup per row",
      "f32 logits, optional f32 params, f32 stats [M, 2+2k]",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cSampleLogprobs), NOTUNE,
      nullptr, nullptr, cdna_rad_sample_logprobs, nullptr, nullptr, nullptr,
      cdna_shape_sample_logprobs },

    { "sample_topp_f32", "sample_topp", "sample",
      "nucleus top-p candidate narrowing",
      "n_cand <= 1024; one Wave64 per row",
      "i32 cand_idx INOUT, f32 cand_val INOUT, f32 params",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cSampleCand), NOTUNE,
      nullptr, nullptr, cdna_rad_sample_topp, nullptr, nullptr, nullptr,
      cdna_shape_sample_narrow },

    { "sample_minp_f32", "sample_minp", "sample",
      "min-p candidate narrowing",
      "n_cand <= 1024; one Wave64 per row",
      "i32 cand_idx INOUT, f32 cand_val INOUT, f32 params",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cSampleCand), NOTUNE,
      nullptr, nullptr, cdna_rad_sample_minp, nullptr, nullptr, nullptr,
      cdna_shape_sample_narrow },

    { "sample_typical_f32", "sample_typical", "sample",
      "locally typical candidate narrowing",
      "n_cand <= 1024; one Wave64 per row",
      "i32 cand_idx INOUT, f32 cand_val INOUT, f32 params",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cSampleCand), NOTUNE,
      nullptr, nullptr, cdna_rad_sample_typical, nullptr, nullptr, nullptr,
      cdna_shape_sample_narrow },

    { "sample_xtc_f32", "sample_xtc", "sample",
      "exclude-top-choices (XTC) candidate narrowing",
      "n_cand <= 1024; one Wave64 per row",
      "i32 cand_idx INOUT, f32 cand_val INOUT, f32 params",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cSampleCand), NOTUNE,
      nullptr, nullptr, cdna_rad_sample_xtc, nullptr, nullptr, nullptr,
      cdna_shape_sample_narrow },

    { "sample_pick_f32", "sample_pick", "sample",
      "seeded inverse-CDF draw over the candidate set",
      "n_cand <= 1024; one Wave64 per row",
      "i32 cand_idx, f32 cand_val, f32 params, i32 token",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cSampleCand), NOTUNE,
      nullptr, nullptr, cdna_rad_sample_pick, nullptr, nullptr, nullptr,
      cdna_shape_sample_pick },

    { "sample_merge_topk_f32", "sample_merge_topk", "sample",
      "vocab-parallel top-k candidate merge",
      "n_cand <= 1024; one Wave64 per row",
      "i32 gathered, f32 params, i32 cand_idx, f32 cand_val",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cSampleCand), NOTUNE,
      nullptr, nullptr, cdna_rad_sample_merge_topk, nullptr, nullptr, nullptr, nullptr },
};

#undef CDNA_ATTN_ROWS

/* ================================================================== plugin exports */

extern "C" int rad_kernel_count(void)
{
    return (int)(sizeof(kKernels) / sizeof(kKernels[0]));
}

extern "C" const RadKernelInfo* rad_kernel_at(int i)
{
    if (i < 0 || i >= rad_kernel_count()) return nullptr;
    return &kKernels[i];
}

extern "C" int rad_kernel_concurrent(int i)
{
    const RadKernelInfo* k = rad_kernel_at(i);
    if (!k) return 0;
    return k->scratch == nullptr;
}

static const RadPluginInfo kInfo = {
    RAD_PLUGIN_KERNEL,
    "libcdna",
    "0.1.0",
    "the AMD CDNA (gfx908, Instinct MI100) Wave64 kernel library: elementwise, norm, rotary, "
    "paged KV cache and split-KV attention, fp8 and int8 activation quantisation with Wave64 "
    "Walsh-Hadamard rotation, and CDNA1 MFMA 16x16x16 / dot2 GEMMs across bf16, fp8, i8a8/i8a8h "
    "and w4a16/w4a8i8",
    CDNA_BUILD_TARGET,
};

extern "C" uint32_t rad_plugin_abi_version(void) { return RAD_ABI_VERSION; }
RAD_PLUGIN_ABI_LAYOUT_EXPORT
extern "C" const RadPluginInfo* rad_plugin_info(void) { return &kInfo; }

extern "C" int rad_plugin_open(void)
{
    const char* root = "/sys/class/kfd/kfd/topology/nodes";
    DIR* d = opendir(root);
    if (!d) return RAD_E_UNSUPPORTED;
    /* Only a gfx908 card (gfx_target_version 90008): the code objects are built for it alone, and
     * gfx906 (MI50/60) has no matrix cores, gfx90a (MI200) a different MFMA set. */
    bool gfx908 = false;
    while (const dirent* e = readdir(d)) {
        if (e->d_name[0] == '.') continue;
        const std::string path = std::string(root) + "/" + e->d_name + "/properties";
        FILE* f = std::fopen(path.c_str(), "r");
        if (!f) continue;
        char key[64];
        unsigned long long v = 0;
        while (std::fscanf(f, "%63s %llu", key, &v) == 2)
            if (!std::strcmp(key, "gfx_target_version") && v == 90008ull)
                gfx908 = true;
        std::fclose(f);
    }
    closedir(d);
    return gfx908 ? RAD_OK : RAD_E_UNSUPPORTED;
}
