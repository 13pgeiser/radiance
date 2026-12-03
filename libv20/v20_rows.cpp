/* v20_rows.cpp -- libv20 (Vega 20 / MI60, gfx906, wave64) kernel row table & plugin exports.
 *
 * Pure host C++ (no HIP headers). Declares schemas matching libref slot-for-slot and registers
 * MI60 (gfx906) wave64 kernels for disaggregated decode (Gemma 4 31B w4a8 + MTP, shared KV
 * handoff tiers, TP2 exact collectives, and full 14-op sampler).
 */

#include "v20_args.h"
#include "v20_plugin.h"
#include "rad_abi_layout.h"

#ifndef V20_BUILD_TARGET
#define V20_BUILD_TARGET "gfx906"
#endif

#include <dirent.h>

#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>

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

/* ================================================================== schemas (libref-exact) */

static const RadParamSpec pRmsNorm[] = { P_INT("M"), P_INT("n"), P_F64("eps"), P_STR("dtype"),
                                         P_F64O("wadd"), P_F64O("mult") };
static const RadOperandSpec oRmsNorm[] = { { "x", RAD_OPD_IN, 0 },
                                           { "w", RAD_OPD_WEIGHT, 1 },
                                           { "y", RAD_OPD_OUT, 0 } };

static const RadParamSpec pRmsNormP[] = { P_INT("M"), P_INT("n"), P_F64("eps"), P_STR("dtype") };

static const RadParamSpec pAdd[] = { P_INT("M"), P_INT("n"), P_STR("dtype"), P_F64O("div") };
static const RadParamSpec pMnDtype[] = { P_INT("M"), P_INT("n"), P_STR("dtype") };
static const RadParamSpec pMnCap[] = { P_INT("M"), P_INT("n"), P_F64("cap"), P_STR("dtype") };
static const RadOperandSpec oBinary[] = { { "a", RAD_OPD_IN, 0 }, { "b", RAD_OPD_IN, 0 },
                                          { "y", RAD_OPD_OUT, 0 } };
static const RadOperandSpec oUnary[] = { { "x", RAD_OPD_IN, 0 }, { "y", RAD_OPD_OUT, 0 } };
static const RadOperandSpec oGateUp[] = { { "gate_up", RAD_OPD_IN, 0 }, { "y", RAD_OPD_OUT, 0 } };
static const RadParamSpec pCast[] = { P_INT("M"), P_INT("n"), P_STR("from"), P_STR("to") };
static const RadOperandSpec oScale[] = { { "x", RAD_OPD_IN, 0 }, { "s", RAD_OPD_WEIGHT, 0 },
                                         { "y", RAD_OPD_OUT, 0 } };

static const RadParamSpec pRope[] = { P_INT("M"), P_INT("head_dim"), P_INT("n_head"),
                                      P_INT("n_head_kv"), P_F64("theta"), P_F64("scale"),
                                      P_STR("mode"), P_INTO("rotary_dim"), P_STRO("sections"),
                                      P_F64O("yarn_factor"), P_F64O("yarn_low"),
                                      P_F64O("yarn_high"), P_F64O("yarn_magnitude"),
                                      P_STRO("ladder"), P_F64O("llama3_factor"),
                                      P_F64O("llama3_low"), P_F64O("llama3_high"),
                                      P_F64O("llama3_orig"), P_INTO("rotary_offset"),
                                      P_INTO("inverse") };
static const RadOperandSpec oRope[] = { { "qkv", RAD_OPD_INOUT, 0 },
                                        { "positions", RAD_OPD_IN, 0 } };

static const RadParamSpec pRopeTable[] = {
    P_INT("M"), P_INT("rot"), P_F64("theta"), P_F64("scale"), P_STR("dtype"),
    P_F64O("yarn_factor"), P_F64O("yarn_low"), P_F64O("yarn_high"), P_F64O("yarn_magnitude"),
    P_INTO("head_dim"), P_STRO("ladder"),
};
static const RadOperandSpec oRopeTable[] = {
    { "positions", RAD_OPD_IN, 0 },
    { "cos_sin",   RAD_OPD_OUT, 0 },
};

static const RadParamSpec pKvStore[] = { P_INT("M"), P_INT("head_dim"), P_INT("n_head_kv"),
                                         P_INT("block_size"), P_STR("kv_dtype"),
                                         P_F64O("k_scale"), P_F64O("v_scale") };
static const RadOperandSpec oKvStore[] = { { "k", RAD_OPD_IN, 0 }, { "v", RAD_OPD_IN, 0 },
                                           { "slot_mapping", RAD_OPD_IN, 0 },
                                           { "kv_cache", RAD_OPD_INOUT, 0 } };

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
static const RadOperandSpec oAttnPagedTree[] = {
    { "q", RAD_OPD_IN, 0 }, { "kv_cache", RAD_OPD_IN, 0 }, { "block_table", RAD_OPD_IN, 0 },
    { "seqused", RAD_OPD_IN, 0 }, { "k_descale", RAD_OPD_IN, 1 }, { "v_descale", RAD_OPD_IN, 1 },
    { "cu_seqlens", RAD_OPD_IN, 1 }, { "out", RAD_OPD_OUT, 0 }, { "spec_parent", RAD_OPD_IN, 0 }
};

static const RadParamSpec pFill[] = { P_INT("M"), P_INT("n"), P_STR("dtype"), P_F64O("value") };
static const RadOperandSpec oFill[] = { { "y", RAD_OPD_OUT, 0 } };

static const RadParamSpec pDflashConv[] = {
    P_INT("T"), P_INT("hidden_size"), P_INT("taps"), P_INT("group_size"), P_INT("NG"),
    P_INT("block_size"), P_STR("dtype")
};
static const RadOperandSpec oDflashConv[] = {
    { "x", RAD_OPD_IN, 0 }, { "delta", RAD_OPD_IN, 0 },
    { "base", RAD_OPD_WEIGHT, 0 }, { "out", RAD_OPD_OUT, 0 }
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

static const RadParamSpec pDflashTree[] = {
    P_INT("M"), P_INT("steps"), P_INT("top_k"), P_INT("rank"), P_INT("n_vocab"),
    P_INTO("anchor_stride"), P_INT("nodes"), P_F64O("temp"), P_STR("dtype")
};
static const RadOperandSpec oDflashTree[] = {
    { "cand", RAD_OPD_IN, 0 }, { "unary", RAD_OPD_IN, 0 }, { "hp", RAD_OPD_IN, 1 },
    { "anchor", RAD_OPD_IN, 0 }, { "pred", RAD_OPD_WEIGHT, 0 }, { "succ", RAD_OPD_WEIGHT, 0 },
    { "tokens", RAD_OPD_OUT, 0 }, { "parents", RAD_OPD_OUT, 0 }
};

static const RadParamSpec pRowTopkMerge[] = {
    P_INT("M"), P_INT("R"), P_INT("world_size"), P_STR("dtype")
};
static const RadParamSpec pLogitRerank[] = { P_INT("M"), P_INT("R"), P_INT("n_vocab"),
                                             P_INT("n_embd"), P_INTO("vocab_off"), P_STR("dtype") };
static const RadOperandSpec oLogitRerank[] = {
    { "x", RAD_OPD_IN, 0 }, { "head", RAD_OPD_WEIGHT, 0 }, { "idx_in", RAD_OPD_IN, 0 },
    { "idx", RAD_OPD_OUT, 0 }, { "val", RAD_OPD_OUT, 0 }, { "pairs", RAD_OPD_OUT, 1 }
};
static const RadOperandSpec oRowTopkMerge[] = {
    { "gathered", RAD_OPD_IN, 0 }, { "idx", RAD_OPD_OUT, 0 }, { "val", RAD_OPD_OUT, 0 }
};

static const RadParamSpec pEmbed[] = { P_INT("M"), P_INT("n_embd"), P_INT("n_vocab"),
                                       P_STR("dtype"), P_INTO("vocab_offset"), P_F64O("wscale"),
                                       P_F64O("mult") };
static const RadOperandSpec oEmbed[] = { { "tokens", RAD_OPD_IN, 0 },
                                         { "wte", RAD_OPD_WEIGHT, 0 },
                                         { "x", RAD_OPD_OUT, 0 } };

static const RadOperandSpec oGather[] = { { "x", RAD_OPD_IN, 0 }, { "idx", RAD_OPD_IN, 0 },
                                          { "y", RAD_OPD_OUT, 0 } };
static const RadOperandSpec oScatter[] = { { "v", RAD_OPD_IN, 0 }, { "idx", RAD_OPD_IN, 0 },
                                           { "x", RAD_OPD_INOUT, 0 } };

static const RadParamSpec pQuant[] = { P_INT("M"), P_INT("n"), P_INT("group"), P_STR("dtype") };
static const RadOperandSpec oQuant[] = { { "x", RAD_OPD_IN, 0 }, { "q", RAD_OPD_OUT, 0 },
                                         { "scale", RAD_OPD_OUT, 0 },
                                         { "asum", RAD_OPD_OUT, 1 } };

static const RadParamSpec pGemm[] = { P_INT("M"), P_INT("N"), P_INT("K"), P_STR("dtype") };
static const RadOperandSpec oGemm[] = { { "a", RAD_OPD_IN, 0 }, { "b", RAD_OPD_WEIGHT, 0 },
                                        { "y", RAD_OPD_OUT, 0 } };

static const RadParamSpec pGemmQ[] = { P_INT("M"), P_INT("N"), P_INT("K"), P_INT("group"),
                                       P_STR("dtype"), P_INTO("pb1"), P_INTO("pb2"),
                                       P_INTO("split_n"), P_INTO("w_rb") };
static const RadOperandSpec oGemmQ[] = { { "a", RAD_OPD_IN, 0 }, { "a_scale", RAD_OPD_IN, 1 },
                                         { "b", RAD_OPD_WEIGHT, 0 }, { "b_scale", RAD_OPD_WEIGHT, 0 },
                                         { "y", RAD_OPD_OUT, 0 }, { "a_sum", RAD_OPD_IN, 1 },
                                         { "b_ref", RAD_OPD_WEIGHT, 1 } };

static const RadParamSpec pLogits[] = { P_INT("M"), P_INT("n_vocab"), P_INT("n_embd"),
                                        P_STR("dtype") };
static const RadOperandSpec oLogits[] = { { "x", RAD_OPD_IN, 0 }, { "lm_head", RAD_OPD_WEIGHT, 0 },
                                          { "logits", RAD_OPD_OUT, 0 } };

static const RadParamSpec pAllReduce[] = { P_INT("world_size"), P_INT("numel"), P_STR("dtype"),
                                           P_INT("exact"), P_INTO("min_bytes"),
                                           P_INTO("hops"), P_INTO("overlap") };
static const RadOperandSpec oAllReduce[] = { { "x", RAD_OPD_INOUT, 0 }, { "y", RAD_OPD_OUT, 1 } };

static const RadParamSpec pAllGather[] = { P_INT("world_size"), P_INT("numel"), P_STR("dtype"),
                                           P_INTO("row") };
static const RadOperandSpec oAllGather[] = { { "x", RAD_OPD_IN, 0 }, { "y", RAD_OPD_OUT, 0 } };

/* Fused Gemma 4 decode op schemas (must match libr4d/r4d_rows.cpp identically!) */
static const RadParamSpec pRmsNormQuantI8[] = {
    P_INT("M"), P_INT("n"), P_F64("eps"), P_STR("dtype"), P_F64O("wadd"),
};
static const RadOperandSpec oRmsNormQuantI8[] = {
    { "x", RAD_OPD_IN, 0 },        { "residual", RAD_OPD_INOUT, 1 },
    { "w", RAD_OPD_WEIGHT, 0 },    { "q", RAD_OPD_OUT, 0 },
    { "scale", RAD_OPD_OUT, 0 },   { "out_bf16", RAD_OPD_OUT, 1 },
    { "w_post", RAD_OPD_WEIGHT, 1 }, { "scalar", RAD_OPD_WEIGHT, 1 },
};

static const RadParamSpec pQkvNormRope[] = {
    P_INT("M"), P_INT("head_dim"), P_INT("n_head"), P_INT("n_head_kv"),
    P_F64("theta"), P_F64("eps"), P_F64O("scale"), P_STRO("mode"),
    P_INTO("rotary_dim"), P_STRO("ladder"), P_F64O("wadd"), P_INTO("v_from_k"),
    P_INTO("v_norm"), P_STR("dtype"),
};
static const RadOperandSpec oQkvNormRope[] = {
    { "q", RAD_OPD_INOUT, 0 },     { "k", RAD_OPD_INOUT, 0 },
    { "v", RAD_OPD_INOUT, 0 },     { "positions", RAD_OPD_IN, 0 },
    { "q_w", RAD_OPD_WEIGHT, 0 },  { "k_w", RAD_OPD_WEIGHT, 0 },
};

static const RadParamSpec pQkvNormRopeKv[] = {
    P_INT("M"), P_INT("head_dim"), P_INT("n_head"), P_INT("n_head_kv"),
    P_F64("theta"), P_F64("eps"), P_F64O("scale"), P_STRO("mode"),
    P_INTO("rotary_dim"), P_STRO("ladder"), P_F64O("wadd"), P_INTO("v_from_k"),
    P_STR("dtype"), P_INTO("v_norm"), P_INT("block_size"), P_STR("kv_dtype"),
    P_F64O("k_scale"), P_F64O("v_scale"),
};
static const RadOperandSpec oQkvNormRopeKv[] = {
    { "q", RAD_OPD_INOUT, 0 },        { "k", RAD_OPD_INOUT, 0 },
    { "v", RAD_OPD_INOUT, 0 },        { "positions", RAD_OPD_IN, 0 },
    { "q_w", RAD_OPD_WEIGHT, 0 },     { "k_w", RAD_OPD_WEIGHT, 0 },
    { "slot_mapping", RAD_OPD_IN, 0 }, { "kv_cache", RAD_OPD_INOUT, 0 },
};

static const RadParamSpec pGeluMulQuantI8[] = { P_INT("M"), P_INT("n"), P_STR("dtype") };
static const RadOperandSpec oGeluMulQuantI8[] = {
    { "gate_up", RAD_OPD_IN, 0 }, { "q", RAD_OPD_OUT, 0 },
    { "scale", RAD_OPD_OUT, 0 },  { "out_bf16", RAD_OPD_OUT, 1 },
};

static const RadParamSpec pArRmsNormQuantI8[] = {
    P_INT("M"), P_INT("n"), P_F64("eps"), P_INT("world_size"),
    P_STR("dtype"), P_F64O("wadd"), P_INTO("sp"),
};
static const RadOperandSpec oArRmsNormQuantI8[] = {
    { "x", RAD_OPD_INOUT, 0 },       { "residual", RAD_OPD_INOUT, 1 },
    { "w", RAD_OPD_WEIGHT, 0 },      { "q", RAD_OPD_OUT, 0 },
    { "scale", RAD_OPD_OUT, 0 },     { "out_bf16", RAD_OPD_OUT, 1 },
    { "w_post", RAD_OPD_WEIGHT, 1 }, { "scalar", RAD_OPD_WEIGHT, 1 },
};

static const RadParamSpec pArRmsNorm[] = {
    P_INT("M"), P_INT("n"), P_F64("eps"), P_INT("world_size"),
    P_STR("dtype"), P_F64O("wadd"),
};
static const RadOperandSpec oArRmsNorm[] = {
    { "x", RAD_OPD_INOUT, 0 },       { "residual", RAD_OPD_INOUT, 1 },
    { "w", RAD_OPD_WEIGHT, 0 },      { "y", RAD_OPD_OUT, 0 },
};
static const RadOperandSpec oArSandwichRmsNorm[] = {
    { "x", RAD_OPD_INOUT, 0 },       { "residual", RAD_OPD_INOUT, 1 },
    { "w", RAD_OPD_WEIGHT, 0 },      { "y", RAD_OPD_OUT, 0 },
    { "w_post", RAD_OPD_WEIGHT, 1 }, { "scalar", RAD_OPD_WEIGHT, 1 },
};

static const RadParamSpec pQNormRope[] = {
    P_INT("M"), P_INT("head_dim"), P_INT("n_head"),
    P_F64("theta"), P_F64("eps"), P_F64O("scale"), P_STRO("mode"),
    P_INTO("rotary_dim"), P_STRO("ladder"), P_F64O("wadd"), P_STR("dtype"),
};
static const RadOperandSpec oQNormRope[] = {
    { "q", RAD_OPD_INOUT, 0 }, { "positions", RAD_OPD_IN, 0 }, { "q_w", RAD_OPD_WEIGHT, 0 },
};

static const RadParamSpec pQkNormRopeGate[] = {
    P_INT("M"), P_INT("head_dim"), P_INT("n_head"), P_INT("n_head_kv"), P_INT("rot"),
    P_STR("q_dtype"), P_F64O("eps"), P_F64O("wadd"), P_INTO("cs_f32"), P_INTO("pos_i64"),
};
static const RadOperandSpec oQkNormRopeGate[] = {
    { "q_gate",    RAD_OPD_IN,     1 },
    { "k",         RAD_OPD_IN,     0 },
    { "cos_sin",   RAD_OPD_IN,     0 },
    { "positions", RAD_OPD_IN,     0 },
    { "q_w",       RAD_OPD_WEIGHT, 1 },
    { "k_w",       RAD_OPD_WEIGHT, 0 },
    { "q_out",     RAD_OPD_OUT,    1 },
    { "k_out",     RAD_OPD_OUT,    0 },
    { "gate_out",  RAD_OPD_OUT,    1 },
};

static const RadParamSpec pQkNormRopeGateKv[] = {
    P_INT("M"), P_INT("head_dim"), P_INT("n_head"), P_INT("n_head_kv"), P_INT("rot"),
    P_STR("q_dtype"), P_F64O("eps"), P_F64O("wadd"), P_INTO("cs_f32"), P_INTO("pos_i64"),
    P_INT("block_size"), P_STR("kv_dtype"), P_F64O("k_scale"), P_F64O("v_scale"),
};
static const RadOperandSpec oQkNormRopeGateKv[] = {
    { "q_gate",       RAD_OPD_IN,     1 },
    { "k",            RAD_OPD_IN,     0 },
    { "cos_sin",      RAD_OPD_IN,     0 },
    { "positions",    RAD_OPD_IN,     0 },
    { "q_w",          RAD_OPD_WEIGHT, 1 },
    { "k_w",          RAD_OPD_WEIGHT, 0 },
    { "q_out",        RAD_OPD_OUT,    1 },
    { "k_out",        RAD_OPD_OUT,    0 },
    { "gate_out",     RAD_OPD_OUT,    1 },
    { "v",            RAD_OPD_IN,     0 },
    { "slot_mapping", RAD_OPD_IN,     0 },
    { "kv_cache",     RAD_OPD_INOUT,  0 },
};

static const RadParamSpec pAttnPagedGq[] = {
    P_INT("q_len"), P_INT("head_dim"), P_INT("gqa"), P_INT("block_size"),
    P_INT("causal"), P_INT("window"), P_STR("q_dtype"), P_STR("kv_dtype"),
    P_F64O("scale"), P_INTO("max_ctx"), P_INTO("n_head"),
    { "max_seqs", RAD_P_INT, RAD_OPTIONAL, RAD_PROLE_CAPACITY },
    P_INT("group"), P_STR("act"),
};
static const RadOperandSpec oAttnPagedGq[] = {
    { "q",           RAD_OPD_IN,  0 }, { "kv_cache",    RAD_OPD_IN,  0 },
    { "block_table", RAD_OPD_IN,  0 }, { "seqused",     RAD_OPD_IN,  0 },
    { "k_descale",   RAD_OPD_IN,  1 }, { "v_descale",   RAD_OPD_IN,  1 },
    { "cu_seqlens",  RAD_OPD_IN,  1 }, { "out",         RAD_OPD_OUT, 0 },
    { "gate",        RAD_OPD_IN,  0 }, { "q8",          RAD_OPD_OUT, 0 },
    { "q8_scale",    RAD_OPD_OUT, 0 },
};

static const RadOperandSpec oAttnPagedQ8[] = {
    { "q",           RAD_OPD_IN,  0 }, { "kv_cache",    RAD_OPD_IN,  0 },
    { "block_table", RAD_OPD_IN,  0 }, { "seqused",     RAD_OPD_IN,  0 },
    { "k_descale",   RAD_OPD_IN,  1 }, { "v_descale",   RAD_OPD_IN,  1 },
    { "cu_seqlens",  RAD_OPD_IN,  1 }, { "out",         RAD_OPD_OUT, 0 },
    { "q8",          RAD_OPD_OUT, 0 }, { "q8_scale",    RAD_OPD_OUT, 0 },
};

/* Milestone 2 schemas: FWHT-128 i8g, IQR vocab head, row_topk, GDN (exact match to libr4d/libref) */
static const RadParamSpec pQuantActI8g[] = {
    P_INT("M"), P_INT("n"), P_INT("group"), P_STR("dtype"),
};
static const RadOperandSpec oQuantActI8g[] = {
    { "x", RAD_OPD_IN, 0 }, { "q", RAD_OPD_OUT, 0 }, { "scale", RAD_OPD_OUT, 0 },
};

static const RadParamSpec pRmsNormHadI8g[] = {
    P_INT("M"), P_INT("n"), P_F64("eps"), P_INT("group"), P_STR("dtype"), P_F64O("wadd"),
};
static const RadOperandSpec oRmsNormHadI8g[] = {
    { "x", RAD_OPD_IN, 0 },     { "residual", RAD_OPD_INOUT, 1 },
    { "w", RAD_OPD_WEIGHT, 0 }, { "q", RAD_OPD_OUT, 0 },
    { "scale", RAD_OPD_OUT, 0 }, { "out_bf16", RAD_OPD_OUT, 1 },
};

static const RadParamSpec pArRmsNormHadI8g[] = {
    P_INT("M"), P_INT("n"), P_F64("eps"), P_INT("group"), P_INT("world_size"),
    P_STR("dtype"), P_F64O("wadd"), P_INTO("wire"),
};
static const RadOperandSpec oArRmsNormHadI8g[] = {
    { "x", RAD_OPD_INOUT, 0 },  { "residual", RAD_OPD_INOUT, 1 },
    { "w", RAD_OPD_WEIGHT, 0 }, { "q", RAD_OPD_OUT, 0 },
    { "scale", RAD_OPD_OUT, 0 }, { "out_bf16", RAD_OPD_OUT, 1 },
};

static const RadParamSpec pGatedHadI8g[] = {
    P_INT("M"), P_INT("n"), P_INT("group"), P_STR("dtype"), P_STRO("act"),
};
static const RadOperandSpec oGatedHadI8g[] = {
    { "gate_up", RAD_OPD_IN, 0 }, { "q", RAD_OPD_OUT, 0 },
    { "scale", RAD_OPD_OUT, 0 },  { "out_bf16", RAD_OPD_OUT, 1 },
};

static const RadParamSpec pGateHadI8g[] = {
    P_INT("M"), P_INT("n"), P_INT("group"), P_STR("dtype"), P_STRO("act"),
};
static const RadOperandSpec oGateHadI8g[] = {
    { "gate", RAD_OPD_IN, 0 },   { "x", RAD_OPD_IN, 0 },
    { "q", RAD_OPD_OUT, 0 },     { "scale", RAD_OPD_OUT, 0 },
    { "out_bf16", RAD_OPD_OUT, 1 },
};

static const RadParamSpec pLogitsVocab[] = {
    P_INT("M"), P_INT("n_vocab"), P_INT("n_embd"), P_STR("dtype"), P_INT("vocab_offset"),
    P_INT("rows0"), P_INTO("rows1"), P_INTO("rows2"), P_INTO("rows3"),
};
static const RadOperandSpec oLogitsVocab[] = {
    { "x", RAD_OPD_IN, 0 },
    { "w0", RAD_OPD_WEIGHT, 0 }, { "s0", RAD_OPD_WEIGHT, 0 }, { "ids0", RAD_OPD_WEIGHT, 0 },
    { "w1", RAD_OPD_WEIGHT, 1 }, { "s1", RAD_OPD_WEIGHT, 1 }, { "ids1", RAD_OPD_WEIGHT, 1 },
    { "w2", RAD_OPD_WEIGHT, 1 }, { "s2", RAD_OPD_WEIGHT, 1 }, { "ids2", RAD_OPD_WEIGHT, 1 },
    { "w3", RAD_OPD_WEIGHT, 1 }, { "s3", RAD_OPD_WEIGHT, 1 }, { "ids3", RAD_OPD_WEIGHT, 1 },
    { "vrow", RAD_OPD_WEIGHT, 0 }, { "logits", RAD_OPD_OUT, 0 },
};

static const RadParamSpec pGemmNtQGated[] = {
    P_INT("M"), P_INT("N"), P_INT("K"), P_INT("group"), P_STR("dtype"), P_STR("act"),
};
static const RadOperandSpec oGemmNtQGated[] = {
    { "a",        RAD_OPD_IN,     0 },
    { "a_scale",  RAD_OPD_IN,     0 },
    { "b",        RAD_OPD_WEIGHT, 0 },
    { "b_scale",  RAD_OPD_WEIGHT, 0 },
    { "q",        RAD_OPD_OUT,    0 },
    { "scale",    RAD_OPD_OUT,    0 },
    { "out_bf16", RAD_OPD_OUT,    1 },
};

static const RadParamSpec pRowTopk[] = {
    P_INT("M"), P_INT("N"), P_INT("R"), P_INTO("vocab_off"), P_STR("dtype"),
};
static const RadOperandSpec oRowTopk[] = {
    { "x", RAD_OPD_IN, 0 }, { "idx", RAD_OPD_OUT, 0 },
    { "val", RAD_OPD_OUT, 0 }, { "pairs", RAD_OPD_OUT, 1 },
};

static const RadParamSpec pGdnConvPrep[] = {
    P_INT("M"), P_INT("head_k"), P_INT("head_v"), P_CHUNK("chunk"), P_INT("conv_width"),
    P_F64O("l2_eps"), P_F64O("softplus_thr"),
};
static const RadOperandSpec oGdnConvPrep[] = {
    { "x", RAD_OPD_IN, 0 },          { "w", RAD_OPD_WEIGHT, 0 },
    { "b", RAD_OPD_WEIGHT, 1 },      { "A_log", RAD_OPD_WEIGHT, 0 },
    { "dt_bias", RAD_OPD_WEIGHT, 0 },{ "conv_state", RAD_OPD_INOUT, 0 },
    { "cu", RAD_OPD_IN, 0 },         { "a", RAD_OPD_IN, 1 },
    { "b_gate", RAD_OPD_IN, 1 },     { "cache_idx", RAD_OPD_IN, 1 },
    { "has_init", RAD_OPD_IN, 1 },   { "q", RAD_OPD_OUT, 0 },
    { "k", RAD_OPD_OUT, 0 },         { "v", RAD_OPD_OUT, 0 },
    { "g", RAD_OPD_OUT, 0 },         { "beta", RAD_OPD_OUT, 0 },
};

static const RadParamSpec pGdnConvUpdate[] = {
    P_INT("q_len"), P_INT("head_k"), P_INT("head_v"), P_INT("conv_width"),
    P_INTO("max_query_len"),
};
static const RadOperandSpec oGdnConvUpdate[] = {
    { "x", RAD_OPD_IN, 0 },           { "w", RAD_OPD_WEIGHT, 0 },
    { "b", RAD_OPD_WEIGHT, 1 },       { "conv_state", RAD_OPD_INOUT, 0 },
    { "state_idx", RAD_OPD_IN, 0 },   { "num_accepted", RAD_OPD_IN, 0 },
    { "cu", RAD_OPD_IN, 0 },          { "q", RAD_OPD_OUT, 0 },
    { "k", RAD_OPD_OUT, 0 },          { "v", RAD_OPD_OUT, 0 },
};

static const RadParamSpec pGdnKktSolve[] = {
    P_INT("M"), P_INT("head_k"), P_CHUNK("chunk"),
};
static const RadOperandSpec oGdnKktSolve[] = {
    { "k", RAD_OPD_IN, 0 }, { "beta", RAD_OPD_IN, 0 }, { "g", RAD_OPD_IN, 0 },
    { "cu", RAD_OPD_IN, 0 }, { "A", RAD_OPD_OUT, 0 },
};

static const RadParamSpec pGdnChunkScan[] = {
    P_INT("M"), P_INT("head_k"), P_INT("head_v"), P_CHUNK("chunk"),
    P_F64O("scale"), P_INTO("state_fp16"),
};
static const RadOperandSpec oGdnChunkScan[] = {
    { "q", RAD_OPD_IN, 0 },   { "k", RAD_OPD_IN, 0 },  { "v", RAD_OPD_IN, 0 },
    { "A", RAD_OPD_IN, 0 },   { "g", RAD_OPD_IN, 0 },  { "beta", RAD_OPD_IN, 0 },
    { "h0", RAD_OPD_IN, 1 },  { "cu", RAD_OPD_IN, 0 }, { "o", RAD_OPD_OUT, 0 },
    { "ht", RAD_OPD_OUT, 1 }, { "state_idx", RAD_OPD_IN, 1 },
};

static const RadParamSpec pGdnRecurrentUpdate[] = {
    P_INT("q_len"), P_INT("head_k"), P_INT("head_v"), P_INTO("n_head_v"),
    P_F64O("scale"), P_F64O("eps"), P_F64O("l2_eps"), P_F64O("softplus_thr"),
    P_STRO("act"), P_INTO("state_fp16"), P_STRO("state_form"),
};
static const RadOperandSpec oGdnRecurrentUpdate[] = {
    { "q", RAD_OPD_IN, 0 },         { "k", RAD_OPD_IN, 0 },
    { "v", RAD_OPD_IN, 0 },         { "a", RAD_OPD_IN, 0 },
    { "b", RAD_OPD_IN, 0 },         { "A_log", RAD_OPD_WEIGHT, 0 },
    { "dt_bias", RAD_OPD_WEIGHT, 0 },{ "state", RAD_OPD_INOUT, 0 },
    { "state_idx", RAD_OPD_IN, 0 }, { "num_accepted", RAD_OPD_IN, 0 },
    { "cu", RAD_OPD_IN, 0 },        { "z", RAD_OPD_IN, 1 },
    { "norm_w", RAD_OPD_WEIGHT, 1 },{ "o", RAD_OPD_OUT, 0 },
    { "o_q", RAD_OPD_OUT, 1 },      { "o_scale", RAD_OPD_OUT, 1 },
};

static const RadParamSpec pGdnConvRecurrentUpdate[] = {
    P_INT("q_len"), P_INT("head_k"), P_INT("head_v"), P_INT("conv_width"),
    P_INTO("n_head_v"), P_F64O("scale"), P_F64O("eps"), P_F64O("l2_eps"),
    P_F64O("softplus_thr"), P_STRO("act"), P_INTO("state_fp16"), P_STRO("state_form"),
};
static const RadOperandSpec oGdnConvRecurrentUpdate[] = {
    { "x", RAD_OPD_IN, 0 },          { "conv_w", RAD_OPD_WEIGHT, 0 },
    { "conv_b", RAD_OPD_WEIGHT, 1 }, { "conv_state", RAD_OPD_INOUT, 0 },
    { "conv_idx", RAD_OPD_IN, 0 },   { "a", RAD_OPD_IN, 0 },
    { "b", RAD_OPD_IN, 0 },          { "A_log", RAD_OPD_WEIGHT, 0 },
    { "dt_bias", RAD_OPD_WEIGHT, 0 },{ "state", RAD_OPD_INOUT, 0 },
    { "state_idx", RAD_OPD_IN, 0 },  { "num_accepted", RAD_OPD_IN, 0 },
    { "cu", RAD_OPD_IN, 0 },         { "z", RAD_OPD_IN, 0 },
    { "norm_w", RAD_OPD_WEIGHT, 0 }, { "o", RAD_OPD_OUT, 0 },
    { "o_q", RAD_OPD_OUT, 1 },       { "o_scale", RAD_OPD_OUT, 1 },
};

static const RadParamSpec pGdnConvRecurrentUpdateHad[] = {
    P_INT("q_len"), P_INT("head_k"), P_INT("head_v"), P_INT("conv_width"),
    P_INTO("n_head_v"), P_F64O("scale"), P_F64O("eps"), P_F64O("l2_eps"),
    P_F64O("softplus_thr"), P_STRO("act"), P_INTO("state_fp16"), P_STRO("state_form"),
    P_INTO("group"),
};
static const RadOperandSpec oGdnConvRecurrentUpdateHad[] = {
    { "x", RAD_OPD_IN, 0 },          { "conv_w", RAD_OPD_WEIGHT, 0 },
    { "conv_b", RAD_OPD_WEIGHT, 1 }, { "conv_state", RAD_OPD_INOUT, 0 },
    { "conv_idx", RAD_OPD_IN, 0 },   { "a", RAD_OPD_IN, 0 },
    { "b", RAD_OPD_IN, 0 },          { "A_log", RAD_OPD_WEIGHT, 0 },
    { "dt_bias", RAD_OPD_WEIGHT, 0 },{ "state", RAD_OPD_INOUT, 0 },
    { "state_idx", RAD_OPD_IN, 0 },  { "num_accepted", RAD_OPD_IN, 0 },
    { "cu", RAD_OPD_IN, 0 },         { "z", RAD_OPD_IN, 0 },
    { "norm_w", RAD_OPD_WEIGHT, 0 }, { "o", RAD_OPD_OUT, 0 },
    { "o_q", RAD_OPD_OUT, 0 },       { "o_scale", RAD_OPD_OUT, 0 },
};

static const RadOperandSpec oGdnConvRecurrentUpdateTree[] = {
    { "x", RAD_OPD_IN, 0 },          { "conv_w", RAD_OPD_WEIGHT, 0 },
    { "conv_b", RAD_OPD_WEIGHT, 1 }, { "conv_state", RAD_OPD_INOUT, 0 },
    { "conv_idx", RAD_OPD_IN, 0 },   { "a", RAD_OPD_IN, 0 },
    { "b", RAD_OPD_IN, 0 },          { "A_log", RAD_OPD_WEIGHT, 0 },
    { "dt_bias", RAD_OPD_WEIGHT, 0 },{ "state", RAD_OPD_INOUT, 0 },
    { "state_idx", RAD_OPD_IN, 0 },  { "num_accepted", RAD_OPD_IN, 0 },
    { "cu", RAD_OPD_IN, 0 },         { "z", RAD_OPD_IN, 0 },
    { "norm_w", RAD_OPD_WEIGHT, 0 }, { "o", RAD_OPD_OUT, 0 },
    { "o_q", RAD_OPD_OUT, 1 },       { "o_scale", RAD_OPD_OUT, 1 },
    { "spec_parent", RAD_OPD_IN, 0 },
};

static const RadOperandSpec oGdnConvRecurrentUpdateHadTree[] = {
    { "x", RAD_OPD_IN, 0 },          { "conv_w", RAD_OPD_WEIGHT, 0 },
    { "conv_b", RAD_OPD_WEIGHT, 1 }, { "conv_state", RAD_OPD_INOUT, 0 },
    { "conv_idx", RAD_OPD_IN, 0 },   { "a", RAD_OPD_IN, 0 },
    { "b", RAD_OPD_IN, 0 },          { "A_log", RAD_OPD_WEIGHT, 0 },
    { "dt_bias", RAD_OPD_WEIGHT, 0 },{ "state", RAD_OPD_INOUT, 0 },
    { "state_idx", RAD_OPD_IN, 0 },  { "num_accepted", RAD_OPD_IN, 0 },
    { "cu", RAD_OPD_IN, 0 },         { "z", RAD_OPD_IN, 0 },
    { "norm_w", RAD_OPD_WEIGHT, 0 }, { "o", RAD_OPD_OUT, 0 },
    { "o_q", RAD_OPD_OUT, 0 },       { "o_scale", RAD_OPD_OUT, 0 },
    { "spec_parent", RAD_OPD_IN, 0 },
};

static const RadParamSpec pGdnGatedRmsNorm[] = {
    P_INT("M"), P_INT("channels"), P_F64("eps"), P_STR("act"),
};
static const RadOperandSpec oGdnGatedRmsNorm[] = {
    { "x", RAD_OPD_IN, 0 }, { "z", RAD_OPD_IN, 0 },
    { "w", RAD_OPD_WEIGHT, 0 }, { "o", RAD_OPD_OUT, 0 },
};

/* Sampler schemas (libref-exact) */
static const RadParamSpec pMVocab[]   = { P_INT("M"), P_INT("n_vocab") };
static const RadParamSpec pMCand[]    = { P_INT("M"), P_INT("n_cand") };
static const RadParamSpec pPenal[]    = { P_INT("M"), P_INT("n_vocab"), P_INTO("vocab_off") };
static const RadParamSpec pTopk[]     = { P_INT("M"), P_INT("n_vocab"), P_INTO("vocab_off") };
static const RadParamSpec pLogprobs[] = { P_INT("M"), P_INT("n_vocab"), P_INT("k"),
                                          P_INTO("vocab_off") };
static const RadOperandSpec oTemp[]      = { { "logits", RAD_OPD_INOUT, 0 }, { "params", RAD_OPD_IN, 0 } };
static const RadOperandSpec oMask[]      = { { "logits", RAD_OPD_INOUT, 0 }, { "params", RAD_OPD_IN, 0 },
                                             { "bitmask", RAD_OPD_IN, 0 } };
static const RadOperandSpec oPenalties[] = { { "logits", RAD_OPD_INOUT, 0 }, { "params", RAD_OPD_IN, 0 },
                                             { "history", RAD_OPD_IN, 0 } };
static const RadOperandSpec oDry[]       = { { "logits", RAD_OPD_INOUT, 0 }, { "params", RAD_OPD_IN, 0 },
                                             { "history", RAD_OPD_IN, 0 }, { "breakers", RAD_OPD_IN, 1 } };
static const RadOperandSpec oNgramBan[]  = { { "logits", RAD_OPD_INOUT, 0 }, { "params", RAD_OPD_IN, 0 },
                                             { "history", RAD_OPD_IN, 0 }, { "ngram", RAD_OPD_IN, 0 },
                                             { "whitelist", RAD_OPD_IN, 1 } };
static const RadOperandSpec oTopk[]      = { { "logits", RAD_OPD_IN, 0 }, { "params", RAD_OPD_IN, 0 },
                                             { "cand_idx", RAD_OPD_OUT, 0 }, { "cand_val", RAD_OPD_OUT, 0 },
                                             { "pairs", RAD_OPD_OUT, 1 } };
static const RadOperandSpec oMerge[]     = { { "gathered", RAD_OPD_IN, 0 }, { "params", RAD_OPD_IN, 0 },
                                             { "cand_idx", RAD_OPD_OUT, 0 }, { "cand_val", RAD_OPD_OUT, 0 } };
static const RadOperandSpec oArgmax[]    = { { "logits", RAD_OPD_IN, 0 }, { "params", RAD_OPD_IN, 0 },
                                             { "token", RAD_OPD_OUT, 0 } };
static const RadOperandSpec oLogprobs[]  = { { "logits", RAD_OPD_IN, 0 }, { "params", RAD_OPD_IN, 1 },
                                             { "stats", RAD_OPD_OUT, 0 } };
static const RadOperandSpec oNarrow[]    = { { "cand_idx", RAD_OPD_INOUT, 0 }, { "cand_val", RAD_OPD_INOUT, 0 },
                                             { "params", RAD_OPD_IN, 0 } };
static const RadOperandSpec oPick[]      = { { "cand_idx", RAD_OPD_IN, 0 }, { "cand_val", RAD_OPD_IN, 0 },
                                             { "params", RAD_OPD_IN, 0 }, { "token", RAD_OPD_OUT, 0 } };

static const RadOpSchema kSchemas[] = {
    SCHEMA("rmsnorm", pRmsNorm, oRmsNorm, "y = x * rsqrt(mean(x^2) + eps) * (w + wadd) * mult."),
    SCHEMA("rmsnorm_p", pRmsNormP, oUnary, "y = x * rsqrt(mean(x^2) + eps), gainless."),
    SCHEMA("gelu_mul", pMnDtype, oGateUp, "y[i] = gelu_tanh(gate_up[i]) * gate_up[n + i]."),
    SCHEMA("silu_mul", pMnDtype, oGateUp, "y[i] = silu(gate_up[i]) * gate_up[n + i]."),
    SCHEMA("add", pAdd, oBinary, "y = a + b (optional row broadcast and div)."),
    SCHEMA("scale", pMnDtype, oScale, "y = x * s (scalar weight)."),
    SCHEMA("cast", pCast, oUnary, "y = x, dtype conversion / pitched copy."),
    SCHEMA("fill", pFill, oFill, "Fill [M, n] pitched output with constant value."),
    SCHEMA("logit_softcap", pMnCap, oUnary, "y = cap * tanh(x / cap)."),
    SCHEMA("embed_lookup", pEmbed, oEmbed, "x[r] = wte[tokens[r] - vocab_offset] * wscale * mult."),
    SCHEMA("gather_rows", pMnDtype, oGather, "y[r] = x[idx[r]], negative idx -> zero row."),
    SCHEMA("scatter_rows", pMnDtype, oScatter, "x[idx[r]] = v[r], negative idx -> skip."),
    SCHEMA("rope", pRope, oRope, "Rotary embeddings in place (neox, rotary/head ladders)."),
    SCHEMA("rope_table", pRopeTable, oRopeTable, "Precompute cos/sin rotary table rows for positions."),
    SCHEMA("kv_store", pKvStore, oKvStore, "Store K and V into paged KV cache (bf16 or i8)."),
    SCHEMA("attn_paged", pAttnPaged, oAttnPaged, "Paged causal/non-causal windowed attention (bf16/i8 KV)."),
    SCHEMA("attn_paged_qrow", pAttnPaged, oAttnPaged, "Paged attention with pitched q (bf16/i8 KV)."),
    SCHEMA("attn_paged_tree", pAttnPaged, oAttnPagedTree, "Paged tree-verify attention (spec_parent mask, bf16/i8 KV)."),
    SCHEMA("attn_paged_qrow_tree", pAttnPaged, oAttnPagedTree, "Paged tree-verify attention with pitched q (spec_parent mask, bf16/i8 KV)."),
    SCHEMA("attn_paged_gate_had_quant", pAttnPagedGq, oAttnPagedGq,
           "Paged attention fused with sigmoid output gate + FWHT-128 per-128-group i8 quant."),
    SCHEMA("attn_paged_quant_i8", pAttnPaged, oAttnPagedQ8,
           "Paged attention fused with per-row symmetric step-order i8 activation quantisation."),
    SCHEMA("qk_norm_rope_gate", pQkNormRopeGate, oQkNormRopeGate,
           "Split [q|gate] per head, Q/K RMSNorm, partial NeoX RoPE via cos_sin table, optional gate copy."),
    SCHEMA("qk_norm_rope_gate_kv_store", pQkNormRopeGateKv, oQkNormRopeGateKv,
           "qk_norm_rope_gate fused with paged bf16/i8 KV cache store."),
    SCHEMA("q_norm_rope", pQNormRope, oQNormRope,
           "Fused per-head Q RMSNorm + NeoX RoPE in place (bf16)."),
    SCHEMA("ar_rmsnorm", pArRmsNorm, oArRmsNorm,
           "Fused TP2 exact all-reduce + [residual add +] RMSNorm into bf16 output."),
    SCHEMA("ar_sandwich_rmsnorm", pArRmsNorm, oArSandwichRmsNorm,
           "Fused TP2 exact all-reduce + [post-norm + residual add + scalar] + RMSNorm into bf16 output."),
    SCHEMA("dflash_conv", pDflashConv, oDflashConv, "DFlash2 grouped dynamic depthwise convolution."),
    SCHEMA("dflash_select", pDflashSelect, oDflashSelect, "DFlash2 greedy candidate lattice chain selector."),
    SCHEMA("dflash_tree", pDflashTree, oDflashTree, "DFlash2 best-first candidate lattice tree builder."),
    SCHEMA("quant_act_i8", pQuant, oQuant, "Per-row symmetric int8 activation quantiser (step order)."),
    SCHEMA("gemm_nt_q", pGemmQ, oGemmQ, "Quantised GEMM (w4a8 via gfx906 v_dot4_i32_i8)."),
    SCHEMA("gemm_nt_q_gated", pGemmNtQGated, oGemmNtQGated,
           "Fused gate_up quantised GEMM + SiLU + FWHT-128 + per-group int8 quantisation."),
    SCHEMA("gemm_nt", pGemm, oGemm, "y[M,N] = a[M,K] @ b[N,K]^T (bf16)."),
    SCHEMA("logits_gemm", pLogits, oLogits, "logits[M,n_vocab] = x[M,n_embd] @ lm_head^T (bf16 -> f32)."),
    SCHEMA("all_reduce", pAllReduce, oAllReduce, "Exact TP2 bf16 all-reduce in f32 ascending rank order."),
    SCHEMA("all_gather", pAllGather, oAllGather, "TP2 f32 all-gather (flat or row-interleaved)."),
    SCHEMA("rmsnorm_quant_i8", pRmsNormQuantI8, oRmsNormQuantI8,
           "Fused [post-norm + residual add + scalar +] RMSNorm + step-order per-row i8 quant."),
    SCHEMA("qkv_norm_rope", pQkvNormRope, oQkvNormRope,
           "Fused per-head Q/K RMSNorm + V rmsnorm_p + Q/K NeoX RoPE."),
    SCHEMA("qkv_norm_rope_kv_store", pQkvNormRopeKv, oQkvNormRopeKv,
           "Fused qkv_norm_rope + paged bf16/i8 KV cache store."),
    SCHEMA("gelu_mul_quant_i8", pGeluMulQuantI8, oGeluMulQuantI8,
           "Fused tanh-GELU gate*up + step-order per-row i8 quant."),
    SCHEMA("ar_rmsnorm_quant_i8", pArRmsNormQuantI8, oArRmsNormQuantI8,
           "Fused TP2 exact all-reduce + [post-norm + residual add + scalar] + RMSNorm + i8 quant."),
    SCHEMA("had_quant_act_i8g", pQuantActI8g, oQuantActI8g,
           "FWHT-128 rotated per-128-group symmetric int8 quantisation (row-major)."),
    SCHEMA("rmsnorm_had_quant_i8g", pRmsNormHadI8g, oRmsNormHadI8g,
           "Fused [residual add +] RMSNorm + FWHT-128 per-group int8 quantisation."),
    SCHEMA("ar_rmsnorm_had_quant_i8g", pArRmsNormHadI8g, oArRmsNormHadI8g,
           "Fused TP2 exact all-reduce + [residual add +] RMSNorm + FWHT-128 i8g quant."),
    SCHEMA("gated_had_quant_i8g", pGatedHadI8g, oGatedHadI8g,
           "Fused silu/sigmoid gate*up + FWHT-128 per-group int8 quantisation."),
    SCHEMA("gate_had_quant_i8g", pGateHadI8g, oGateHadI8g,
           "Fused act(gate)*x + FWHT-128 per-group int8 quantisation."),
    SCHEMA("logits_gemm_vocab", pLogitsVocab, oLogitsVocab,
           "Vocabulary-weighted multi-class IQR-V4 logits GEMM."),
    SCHEMA("row_topk", pRowTopk, oRowTopk,
           "Per-row top-R selection over bf16 matrix (descending, lower-col tie-break)."),
    SCHEMA("logit_rerank", pLogitRerank, oLogitRerank,
           "Rescore R candidate global ids per row against the int8 lm_head and re-sort."),
    SCHEMA("row_topk_merge", pRowTopkMerge, oRowTopkMerge,
           "Merge world_size all-gathered per-rank top-R candidate pair sets."),
    SCHEMA("gdn_conv_prep", pGdnConvPrep, oGdnConvPrep,
           "GDN prefill causal depthwise conv1d + SiLU + Q/K L2 norm + chunk gate cumsum."),
    SCHEMA("gdn_conv_update", pGdnConvUpdate, oGdnConvUpdate,
           "GDN rolling speculative conv1d update + SiLU."),
    SCHEMA("gdn_kkt_solve", pGdnKktSolve, oGdnKktSolve,
           "GDN WY chunked lower-triangular KKT inverse (I + L)^-1."),
    SCHEMA("gdn_chunk_scan", pGdnChunkScan, oGdnChunkScan,
           "GDN chunked delta-rule state scan (f32/f16 state)."),
    SCHEMA("gdn_recurrent_update", pGdnRecurrentUpdate, oGdnRecurrentUpdate,
           "GDN recurrent delta-rule update (per_candidate/anchor, f32/f16 state)."),
    SCHEMA("gdn_conv_recurrent_update", pGdnConvRecurrentUpdate, oGdnConvRecurrentUpdate,
           "Fused GDN conv + recurrent delta-rule update + gated RMSNorm."),
    SCHEMA("gdn_conv_recurrent_update_had", pGdnConvRecurrentUpdateHad, oGdnConvRecurrentUpdateHad,
           "Fused GDN conv + recurrent update + gated RMSNorm + FWHT-128 i8g quant."),
    SCHEMA("gdn_conv_recurrent_update_tree", pGdnConvRecurrentUpdate, oGdnConvRecurrentUpdateTree,
           "Fused GDN conv + recurrent update over tree verify (anchor state, low-rank Gram)."),
    SCHEMA("gdn_conv_recurrent_update_had_tree", pGdnConvRecurrentUpdateHad, oGdnConvRecurrentUpdateHadTree,
           "Fused GDN conv + recurrent update over tree verify + FWHT-128 i8g quant."),
    SCHEMA("gdn_gated_rmsnorm", pGdnGatedRmsNorm, oGdnGatedRmsNorm,
           "GDN per-head gated RMSNorm (plain gain w, silu/sigmoid gate)."),
    SCHEMA("sample_argmax", pMVocab, oArgmax, "Greedy argmax per row."),
    SCHEMA("sample_topk", pTopk, oTopk, "Top-k candidates per row (and vocab-parallel pairs)."),
    SCHEMA("sample_merge_topk", pMCand, oMerge, "Merge vocab-parallel top-k candidate pairs."),
    SCHEMA("sample_pick", pMCand, oPick, "Seeded inverse-CDF draw over candidate set."),
    SCHEMA("sample_temp", pMVocab, oTemp, "In-place temperature scaling."),
    SCHEMA("sample_topp", pMCand, oNarrow, "Nucleus (top-p) narrowing."),
    SCHEMA("sample_minp", pMCand, oNarrow, "Min-p narrowing."),
    SCHEMA("sample_typical", pMCand, oNarrow, "Locally typical narrowing."),
    SCHEMA("sample_xtc", pMCand, oNarrow, "XTC narrowing."),
    SCHEMA("sample_penalties", pPenal, oPenalties, "Repetition / frequency / presence penalties."),
    SCHEMA("sample_mask", pMVocab, oMask, "Grammar bitmask filter."),
    SCHEMA("sample_logprobs", pLogprobs, oLogprobs, "Log-softmax stats and top-k logprobs."),
    SCHEMA("sample_dry", pPenal, oDry, "DRY repetition penalty."),
    SCHEMA("sample_ngram_ban", pPenal, oNgramBan, "Windowed no-repeat n-gram ban."),
};

/* ================================================================== constraints */

static const RadConstraint cBf16[]      = { C_IN("dtype", "bf16"), C_GE("M", 1), C_GE("n", 1) };
static const RadConstraint cCastBf16[]  = { C_IN("from", "bf16"), C_IN("to", "bf16"),
                                            C_GE("M", 1), C_GE("n", 1) };
static const RadConstraint cSoftcap[]   = { C_IN("dtype", "f32"), C_GE("M", 1), C_GE("n", 1) };
static const RadConstraint cEmbedBf16[] = { C_IN("dtype", "bf16"), C_GE("M", 1), C_GE("n_embd", 1),
                                            C_GE("n_vocab", 1) };
static const RadConstraint cGatherU8[]  = { C_IN("dtype", "u8"), C_GE("M", 1), C_GE("n", 1) };
static const RadConstraint cGatherBf[]  = { C_IN("dtype", "bf16"), C_GE("M", 1), C_GE("n", 1) };
static const RadConstraint cScatterU8[] = { C_IN("dtype", "u8"), C_GE("M", 1), C_GE("n", 1) };
static const RadConstraint cRope[]      = { C_IN("mode", "neox gptj mrope imrope axial"),
                                            C_GE("M", 1), C_GE("head_dim", 64),
                                            C_DIV("head_dim", 2) };
static const RadConstraint cRopeTable[] = { C_IN("dtype", "f32 bf16"), C_GE("M", 1),
                                            C_GE("rot", 2), C_DIV("rot", 2) };
static const RadConstraint cKvStore[]   = { C_IN("kv_dtype", "bf16 i8"), C_EQ("block_size", 16),
                                            C_GE("M", 1), C_GE("head_dim", 64), C_DIV("head_dim", 16) };
static const RadConstraint cAttnPaged[] = { C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16 i8"),
                                            C_EQ("block_size", 16), C_GE("causal", 0),
                                            C_GE("q_len", 1), C_GE("head_dim", 64),
                                            C_LE("head_dim", 512), C_DIV("head_dim", 64),
                                            C_GE("gqa", 1) };
static const RadConstraint cAttnPagedTree[] = { C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16 i8"),
                                                C_EQ("block_size", 16), C_EQ("causal", 1),
                                                C_GE("q_len", 1), C_LE("q_len", 64),
                                                C_GE("head_dim", 64), C_LE("head_dim", 512),
                                                C_DIV("head_dim", 64), C_GE("gqa", 1) };
static const RadConstraint cFill[]      = { C_IN("dtype", "bf16 f32"), C_GE("M", 1), C_GE("n", 1) };
static const RadConstraint cDflashConv[] = { C_EQ("taps", 2), C_EQ("group_size", 16),
                                             C_DIV("hidden_size", 128), C_IN("dtype", "bf16"),
                                             C_GE("T", 1), C_GE("block_size", 1) };
static const RadConstraint cDflashSelect[] = { C_GE("M", 1), C_GE("steps", 1),
                                               C_GE("top_k", 1), C_LE("top_k", 32),
                                               C_GE("rank", 1), C_LE("rank", 512),
                                               C_GE("n_vocab", 1), C_IN("dtype", "bf16") };
static const RadConstraint cDflashTree[] = { C_GE("M", 1), C_GE("steps", 1), C_LE("steps", 63),
                                             C_GE("nodes", 1), C_LE("nodes", 63),
                                             C_GE("top_k", 1), C_LE("top_k", 32),
                                             C_GE("rank", 1), C_LE("rank", 512),
                                             C_GE("n_vocab", 1), C_IN("dtype", "bf16") };
static const RadConstraint cRowTopkMerge[] = { C_GE("M", 1), C_GE("R", 1), C_LE("R", 32),
                                               C_GE("world_size", 1), C_IN("dtype", "bf16 f32") };
static const RadConstraint cQuantI8[]   = { C_IN("dtype", "bf16"), C_GE("M", 1), C_GE("n", 16),
                                            C_DIV("n", 16) };
static const RadConstraint cGemmW4A8[]  = { C_IN("dtype", "w4a8"), C_EQ("group", 128),
                                            C_GE("M", 1), C_GE("N", 1), C_GE("K", 128),
                                            C_DIV("K", 128) };
static const RadConstraint cGemmW8A8[]  = { C_IN("dtype", "w8a8"), C_EQ("group", 128),
                                            C_GE("M", 1), C_GE("N", 1), C_GE("K", 128),
                                            C_DIV("K", 128) };
static const RadConstraint cGemmBf16[]  = { C_IN("dtype", "bf16"), C_GE("M", 1), C_GE("N", 1),
                                            C_GE("K", 1) };
static const RadConstraint cLogitsBf[]  = { C_IN("dtype", "bf16"), C_GE("M", 1), C_GE("n_vocab", 1),
                                            C_GE("n_embd", 1) };
static const RadConstraint cLogitRerankI8[] = { C_IN("dtype", "bf16"), C_GE("M", 1),
                                                C_GE("R", 1), C_LE("R", 64), C_GE("n_vocab", 1),
                                                C_GE("n_embd", 128), C_DIV("n_embd", 128) };
static const RadConstraint cLogitsI8[]  = { C_IN("dtype", "bf16"), C_GE("M", 1), C_GE("n_vocab", 1),
                                            C_GE("n_embd", 128), C_DIV("n_embd", 128) };
static const RadConstraint cArBf16P2p[] = { C_IN("dtype", "bf16"), C_EQ("world_size", 2),
                                            C_EQ("exact", 1), C_EQ("device.p2p", 1), C_GE("numel", 1) };
static const RadConstraint cArBf16Host[]= { C_IN("dtype", "bf16"), C_EQ("world_size", 2),
                                            C_EQ("exact", 1), C_GE("numel", 1) };
static const RadConstraint cArBf16Wht6P2p[]  = { C_IN("dtype", "bf16"), C_EQ("world_size", 2),
                                                 C_EQ("exact", 0), C_EQ("device.p2p", 1), C_GE("numel", 1) };
static const RadConstraint cArBf16Wht6Host[] = { C_IN("dtype", "bf16"), C_EQ("world_size", 2),
                                                 C_EQ("exact", 0), C_GE("numel", 1) };
static const RadConstraint cAgP2p[]     = { C_IN("dtype", "f32 u32 i32"), C_EQ("world_size", 2),
                                            C_EQ("device.p2p", 1), C_GE("numel", 1) };
static const RadConstraint cAgHost[]    = { C_IN("dtype", "f32 u32 i32"), C_EQ("world_size", 2),
                                            C_GE("numel", 1) };
static const RadConstraint cSampVocab[] = { C_GE("M", 1), C_GE("n_vocab", 1) };
static const RadConstraint cSampCand[]  = { C_GE("M", 1), C_GE("n_cand", 1) };
static const RadConstraint cRmsNormQuantI8[] = {
    C_DIV("n", 16), C_GE("n", 16), C_LE("n", 30720), C_IN("dtype", "bf16"), C_GE("M", 1)
};
static const RadConstraint cGeluMulQuantI8[] = {
    C_DIV("n", 16), C_GE("n", 16), C_LE("n", 30720), C_IN("dtype", "bf16"), C_GE("M", 1)
};
static const RadConstraint cQkvNormRope[] = {
    C_GE("head_dim", 256), C_LE("head_dim", 512), C_DIV("head_dim", 256), C_IN("dtype", "bf16")
};
static const RadConstraint cQkvNormRopeH128[] = {
    C_EQ("head_dim", 128), C_IN("dtype", "bf16")
};
static const RadConstraint cQkvNormRopeKv[] = {
    C_GE("head_dim", 256), C_LE("head_dim", 512), C_DIV("head_dim", 256), C_IN("dtype", "bf16"),
    C_GE("block_size", 1), C_IN("kv_dtype", "bf16 i8")
};
static const RadConstraint cQkvNormRopeKvH128[] = {
    C_EQ("head_dim", 128), C_IN("dtype", "bf16"),
    C_GE("block_size", 1), C_IN("kv_dtype", "bf16 i8")
};
static const RadConstraint cHadQuantI8g[] = {
    C_DIV("n", 128), C_GE("n", 128), C_EQ("group", 128), C_IN("dtype", "bf16"), C_GE("M", 1)
};
static const RadConstraint cArHadQuantI8gP2p[] = {
    C_DIV("n", 128), C_GE("n", 128), C_EQ("group", 128), C_IN("dtype", "bf16"),
    C_EQ("world_size", 2), C_EQ("device.p2p", 1), C_GE("M", 1)
};
static const RadConstraint cArHadQuantI8gHost[] = {
    C_DIV("n", 128), C_GE("n", 128), C_EQ("group", 128), C_IN("dtype", "bf16"),
    C_EQ("world_size", 2), C_GE("M", 1)
};
static const RadConstraint cArRmsNormQuantI8P2p[] = {
    C_DIV("n", 16), C_GE("n", 16), C_LE("n", 30720), C_IN("dtype", "bf16"),
    C_EQ("world_size", 2), C_EQ("device.p2p", 1), C_GE("M", 1)
};
static const RadConstraint cArRmsNormQuantI8Host[] = {
    C_DIV("n", 16), C_GE("n", 16), C_LE("n", 30720), C_IN("dtype", "bf16"),
    C_EQ("world_size", 2), C_GE("M", 1)
};
static const RadConstraint cArRmsNormP2p[] = {
    C_DIV("n", 8), C_GE("n", 8), C_LE("n", 30720), C_IN("dtype", "bf16"),
    C_EQ("world_size", 2), C_EQ("device.p2p", 1), C_GE("M", 1)
};
static const RadConstraint cArRmsNormHost[] = {
    C_DIV("n", 8), C_GE("n", 8), C_LE("n", 30720), C_IN("dtype", "bf16"),
    C_EQ("world_size", 2), C_GE("M", 1)
};
static const RadConstraint cQkNormRopeGate[] = {
    C_IN("q_dtype", "bf16"), C_GE("head_dim", 64), C_LE("head_dim", 256), C_DIV("head_dim", 64),
    C_GE("M", 1), C_GE("n_head_kv", 1), C_GE("rot", 2), C_DIV("rot", 2)
};
static const RadConstraint cQkNormRopeGateKv[] = {
    C_IN("q_dtype", "bf16"), C_GE("head_dim", 64), C_LE("head_dim", 256), C_DIV("head_dim", 64),
    C_GE("M", 1), C_GE("n_head_kv", 1), C_GE("rot", 2), C_DIV("rot", 2),
    C_GE("block_size", 1), C_IN("kv_dtype", "bf16 i8")
};
static const RadConstraint cAttnPagedGq[] = {
    C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16 i8"),
    C_EQ("block_size", 16), C_GE("causal", 0), C_GE("q_len", 1),
    C_GE("head_dim", 128), C_LE("head_dim", 256), C_DIV("head_dim", 128),
    C_GE("gqa", 1), C_EQ("group", 128), C_IN("act", "sigmoid")
};
static const RadConstraint cEmbedIqr[] = {
    C_IN("dtype", "bf16"), C_DIV("n_embd", 128), C_GE("M", 1), C_GE("n_vocab", 1)
};
static const RadConstraint cGemmIqr[] = {
    C_IN("dtype", "i8a8h i8a8"), C_EQ("group", 128), C_DIV("K", 128), C_DIV("N", 16),
    C_GE("M", 1), C_GE("N", 16), C_GE("K", 128)
};
static const RadConstraint cGemmIqrGated[] = {
    C_LE("M", 64), C_DIV("K", 256), C_DIV("N", 256), C_EQ("group", 128),
    C_IN("dtype", "i8a8h"), C_IN("act", "silu")
};
static const RadConstraint cGemmW2A8[] = {
    C_IN("dtype", "w2a8"), C_EQ("group", 128), C_DIV("K", 128), C_DIV("N", 16),
    C_GE("M", 1), C_GE("N", 16), C_GE("K", 128)
};
static const RadConstraint cLogitsVocab[] = {
    C_DIV("n_embd", 256), C_IN("dtype", "bf16"), C_GE("M", 1), C_GE("n_vocab", 1)
};
static const RadConstraint cRowTopk[] = {
    C_IN("dtype", "bf16"), C_DIV("N", 8), C_GE("M", 1), C_GE("R", 1), C_LE("R", 32)
};
static const RadConstraint cGdnConvPrep[] = {
    C_EQ("conv_width", 4), C_EQ("head_k", 128), C_EQ("head_v", 128), C_EQ("chunk", 64)
};
static const RadConstraint cGdnConvUpdate[] = {
    C_EQ("conv_width", 4), C_EQ("head_k", 128), C_EQ("head_v", 128)
};
static const RadConstraint cGdnKktSolve[] = {
    C_EQ("head_k", 128), C_EQ("chunk", 64)
};
static const RadConstraint cGdnChunkScan[] = {
    C_EQ("head_k", 128), C_EQ("head_v", 128), C_EQ("chunk", 64)
};
static const RadConstraint cGdnRecurrent[] = {
    C_EQ("head_k", 128), C_EQ("head_v", 128)
};
static const RadConstraint cGdnConvRecurrent[] = {
    C_EQ("head_k", 128), C_EQ("head_v", 128), C_EQ("conv_width", 4),
    C_GE("q_len", 1), C_LE("q_len", 8)
};
static const RadConstraint cGdnConvRecurrentTree[] = {
    C_EQ("head_k", 128), C_EQ("head_v", 128), C_EQ("conv_width", 4),
    C_GE("q_len", 1), C_LE("q_len", 16), C_IN("state_form", "anchor")
};
static const RadConstraint cGdnGatedNorm[] = {
    C_EQ("channels", 128)
};

/* ================================================================== kernel rows */

enum { V20_PRIO = 100 };

static const RadKernelInfo kKernels[] = {
    /* --- Core non-GEMM ops --- */
    { "v20_embed_lookup_bf16", "embed_lookup", "vocab",
      "wave64 bf16 embedding lookup with vocab_offset and mult",
      "any M, n_embd, n_vocab", "bf16 wte and output",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cEmbedBf16), NOTUNE,
      nullptr, nullptr, v20_rad_embed_lookup, nullptr, v20_rad_layout_embed_bf16,
      nullptr, v20_shape_embed_lookup },

    { "v20_embed_lookup_iqr", "embed_lookup", "vocab",
      "wave64 IQR trellis-LUT rotated embedding lookup (u4/u5 L=12 fwht128)",
      "n_embd%128==0, any M", "quantised trellis wte -> bf16 x",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cEmbedIqr), NOTUNE,
      nullptr, nullptr, v20_rad_embed_lookup_iqr, nullptr,
      v20_rad_layout_iqr_embed, v20_rad_relayout_iqr_embed, nullptr },

    { "v20_rmsnorm_bf16", "rmsnorm", "norm",
      "wave64 RMSNorm (bf16/f32 gain, wadd, mult, pitched rows)",
      "any M, n", "bf16 x/y, bf16 or f32 w",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cBf16), NOTUNE,
      nullptr, nullptr, v20_rad_rmsnorm, nullptr, nullptr, nullptr, v20_shape_rmsnorm },

    { "v20_rmsnorm_p_bf16", "rmsnorm_p", "norm",
      "wave64 gainless RMSNorm (Gemma4 value norm, pitched rows)",
      "any M, n", "bf16 x/y",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cBf16), NOTUNE,
      nullptr, nullptr, v20_rad_rmsnorm_p, nullptr, nullptr, nullptr, v20_shape_rmsnorm_p },

    { "v20_gelu_mul_bf16", "gelu_mul", "elem",
      "wave64 tanh-GELU gated product over fused [M, 2n] gate_up",
      "any M, n", "bf16 gate_up and y",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cBf16), NOTUNE,
      nullptr, nullptr, v20_rad_gelu_mul, nullptr, nullptr, nullptr, v20_shape_gelu_mul },

    { "v20_silu_mul_bf16", "silu_mul", "elem",
      "wave64 SiLU gated product over fused [M, 2n] gate_up",
      "any M, n", "bf16 gate_up and y",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cBf16), NOTUNE,
      nullptr, nullptr, v20_rad_silu_mul, nullptr, nullptr, nullptr, v20_shape_gelu_mul },

    { "v20_add_bf16", "add", "elem",
      "wave64 bf16 add with optional broadcast and div",
      "any M, n", "bf16 a, b, y",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cBf16), NOTUNE,
      nullptr, nullptr, v20_rad_add, nullptr, nullptr, nullptr, v20_shape_add },

    { "v20_scale_bf16", "scale", "elem",
      "wave64 bf16 per-tensor scalar scale",
      "any M, n", "bf16 x, s[1], y",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cBf16), NOTUNE,
      nullptr, nullptr, v20_rad_scale, nullptr, nullptr, nullptr, v20_shape_scale },

    { "v20_cast_bf16", "cast", "elem",
      "wave64 bf16 -> bf16 pitched 2D copy",
      "any M, n", "bf16 x and y (pitched views allowed)",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cCastBf16), NOTUNE,
      nullptr, nullptr, v20_rad_cast, nullptr, nullptr, nullptr, v20_shape_cast },

    { "v20_fill", "fill", "elem",
      "wave64 bf16/f32 pitched constant fill",
      "any M, n, dtype in bf16/f32", "bf16 or f32 y (pitched views allowed)",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cFill), NOTUNE,
      nullptr, nullptr, v20_fill, nullptr, nullptr, nullptr, nullptr },

    { "v20_logit_softcap_f32", "logit_softcap", "elem",
      "wave64 f32 final-logit softcap: cap * tanh(x / cap)",
      "any M, n", "f32 x and y",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cSoftcap), NOTUNE,
      nullptr, nullptr, v20_rad_logit_softcap, nullptr, nullptr, nullptr, v20_shape_logit_softcap },

    { "v20_gather_rows_u8", "gather_rows", "mem",
      "wave64 u8 row gather for KV tier export/eviction",
      "any M, n bytes", "u8 x/y, i32 idx",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cGatherU8), NOTUNE,
      nullptr, nullptr, v20_rad_gather_rows_u8, nullptr, nullptr, nullptr, v20_shape_gather_rows },

    { "v20_scatter_rows_u8", "scatter_rows", "mem",
      "wave64 u8 row scatter for KV tier/handoff import",
      "any M, n bytes", "u8 v/x, i32 idx (negative skipped)",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cScatterU8), NOTUNE,
      nullptr, nullptr, v20_rad_scatter_rows_u8, nullptr, nullptr, nullptr, v20_shape_scatter_rows },

    { "v20_gather_rows_bf16", "gather_rows", "mem",
      "wave64 bf16 row gather (pitched dst supported)",
      "any M, n", "bf16 x/y, i32 idx (negative -> zero)",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cGatherBf), NOTUNE,
      nullptr, nullptr, v20_rad_gather_rows_bf16, nullptr, nullptr, nullptr, v20_shape_gather_rows },

    { "v20_rope_bf16", "rope", "rope",
      "wave64 NeoX RoPE with rotary and proportional head ladders",
      "mode=neox, even head_dim >= 64", "bf16 qkv inout, i32 positions",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cRope), NOTUNE,
      nullptr, nullptr, v20_rad_rope, nullptr, nullptr, nullptr, v20_shape_rope },

    { "v20_rope_table", "rope_table", "rope",
      "wave64 cos/sin rotary table generator (f32/bf16, rotary/head ladder, YaRN)",
      "even rot >= 2, any M >= 1", "i32/i64 positions -> f32/bf16 cos_sin",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cRopeTable), NOTUNE,
      nullptr, nullptr, v20_rad_rope_table, nullptr, nullptr, nullptr, nullptr },

    { "v20_kv_store", "kv_store", "attn",
      "wave64 paged KV store (block_size=16, bf16 or i8 matching libr4d)",
      "block_size=16, head_dim%16==0", "bf16 k/v -> bf16 or i8 KV cache",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cKvStore), NOTUNE,
      nullptr, nullptr, v20_rad_kv_store, nullptr, nullptr, nullptr, nullptr },

    { "v20_attn_paged", "attn_paged", "attn",
      "wave64 FlashDecoding/FlashAttention paged attention (hd=64..512, bf16/i8 KV, split-KV)",
      "block_size=16, causal in {0,1}, hd in {64..512}, any gqa, window >= 0",
      "bf16 q/out, bf16 or i8 KV cache (libr4d-compatible)",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cAttnPaged), NOTUNE,
      nullptr, nullptr, v20_rad_attn_paged, v20_attn_scratch, nullptr, nullptr, nullptr, nullptr, nullptr, RAD_KERNEL_CAP_DYNAMIC_PREFILL_SPLIT },

    { "v20_attn_paged_qrow", "attn_paged_qrow", "attn",
      "wave64 FlashDecoding/FlashAttention paged attention with pitched q (hd=64..512, bf16/i8 KV)",
      "block_size=16, causal in {0,1}, hd in {64..512}, any gqa, window >= 0",
      "pitched bf16 q, bf16 out, bf16 or i8 KV cache",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cAttnPaged), NOTUNE,
      nullptr, nullptr, v20_rad_attn_paged, v20_attn_scratch, nullptr, nullptr, nullptr, nullptr, nullptr, RAD_KERNEL_CAP_DYNAMIC_PREFILL_SPLIT },

    { "v20_attn_paged_gate_had_quant", "attn_paged_gate_had_quant", "attn",
      "wave64 paged attention fused with sigmoid output gate + FWHT-128 i8g quant (splits=1 and split-KV)",
      "block_size=16, hd in {128,256}, any gqa, group=128, act=sigmoid, bf16/i8 KV",
      "bf16 q/gate -> bf16 out + row-major i8 q8 + f32 scale",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cAttnPagedGq), NOTUNE,
      nullptr, nullptr, v20_attn_paged_gate_had_quant, v20_attn_scratch, nullptr, nullptr, nullptr, nullptr, nullptr, RAD_KERNEL_CAP_DYNAMIC_PREFILL_SPLIT },

    { "v20_attn_paged_quant_i8", "attn_paged_quant_i8", "attn",
      "wave64 paged attention fused with per-row step-order i8 quant (fused split-KV combine+quant)",
      "block_size=16, causal in {0,1}, hd in {64..512}, any gqa, bf16/i8 KV",
      "bf16 q -> bf16 out + step-order i8 q8 + f32 scale",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cAttnPaged), NOTUNE,
      nullptr, nullptr, v20_attn_paged_quant_i8, v20_attn_scratch, nullptr, nullptr, nullptr, nullptr, nullptr, RAD_KERNEL_CAP_DYNAMIC_PREFILL_SPLIT },

    { "v20_qk_norm_rope_gate", "qk_norm_rope_gate", "attn",
      "wave64 fused [q|gate] split + Q/K RMSNorm + partial NeoX RoPE via cos_sin table",
      "head_dim in {64,128,256}, rot even <= head_dim, bf16",
      "bf16 q_gate/k -> bf16 q_out/k_out (+ opt gate_out)",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cQkNormRopeGate), NOTUNE,
      nullptr, nullptr, v20_rad_qk_norm_rope_gate, nullptr, nullptr, nullptr, nullptr },

    { "v20_qk_norm_rope_gate_kv_store", "qk_norm_rope_gate_kv_store", "attn",
      "wave64 fused qk_norm_rope_gate + paged bf16/i8 KV cache store in one launch",
      "head_dim in {64,128,256}, rot even <= head_dim, bf16/i8 KV",
      "bf16 q_gate/k/v -> bf16 q_out/k_out + paged bf16/i8 KV",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cQkNormRopeGateKv), NOTUNE,
      nullptr, nullptr, v20_rad_qk_norm_rope_gate_kv_store, nullptr, nullptr, nullptr, nullptr },

    { "v20_q_norm_rope_bf16", "q_norm_rope", "attn",
      "wave64 fused per-head Q RMSNorm + NeoX RoPE in place (hd=256/512)",
      "head_dim in {256, 512}, neox, rotary/head ladder", "bf16 q inout, bf16/f32 q_w",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cQkvNormRope), NOTUNE,
      nullptr, nullptr, v20_rad_q_norm_rope, nullptr, nullptr, nullptr, nullptr },

    { "v20_q_norm_rope_h128_bf16", "q_norm_rope", "attn",
      "wave64 fused per-head Q RMSNorm + NeoX RoPE in place (hd=128)",
      "head_dim=128, neox, rotary/head ladder", "bf16 q inout, bf16/f32 q_w",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cQkvNormRopeH128), NOTUNE,
      nullptr, nullptr, v20_rad_q_norm_rope, nullptr, nullptr, nullptr, nullptr },

    { "v20_attn_paged_tree", "attn_paged_tree", "attn",
      "wave64 tree-verify paged attention (spec_parent mask, hd=64..512, bf16/i8 KV, split-KV)",
      "block_size=16, causal=1, q_len<=64, hd in {64..512}, any gqa, window >= 0",
      "bf16 q/out, bf16 or i8 KV cache, i32 spec_parent",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cAttnPagedTree), NOTUNE,
      nullptr, nullptr, v20_attn_paged_tree, v20_attn_scratch, nullptr, nullptr, nullptr, nullptr, nullptr, RAD_KERNEL_CAP_DYNAMIC_PREFILL_SPLIT },

    { "v20_attn_paged_qrow_tree", "attn_paged_qrow_tree", "attn",
      "wave64 tree-verify paged attention with pitched q (spec_parent mask, hd=64..512, bf16/i8 KV)",
      "block_size=16, causal=1, q_len<=64, hd in {64..512}, any gqa, window >= 0",
      "pitched bf16 q, bf16 out, bf16 or i8 KV cache, i32 spec_parent",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cAttnPagedTree), NOTUNE,
      nullptr, nullptr, v20_attn_paged_tree, v20_attn_scratch, nullptr, nullptr, nullptr, nullptr, nullptr, RAD_KERNEL_CAP_DYNAMIC_PREFILL_SPLIT },

    /* --- DFlash2 conv, chain selector, and tree builder --- */
    { "v20_dflash_conv", "dflash_conv", "draft",
      "wave64 DFlash2 grouped dynamic depthwise conv (taps=2, group=16)",
      "taps=2, group_size=16, hidden_size%128==0, bf16", "bf16 x, pitched delta, base -> out",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cDflashConv), NOTUNE,
      nullptr, nullptr, v20_rad_dflash_conv, nullptr, nullptr, nullptr, nullptr },

    { "v20_dflash_select", "dflash_select", "draft",
      "wave64 DFlash2 greedy candidate lattice chain selector",
      "top_k<=32, rank<=512, bf16", "i32 cand, f32 unary, opt bf16 hp -> i32 tokens",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cDflashSelect), NOTUNE,
      nullptr, nullptr, v20_rad_dflash_select, nullptr, nullptr, nullptr, nullptr },

    { "v20_dflash_tree", "dflash_tree", "draft",
      "wave64 DFlash2 best-first candidate lattice tree builder",
      "steps<=63, nodes<=63, top_k<=32, rank<=512, bf16",
      "i32 cand, f32 unary, opt bf16 hp -> i32 tokens, parents",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cDflashTree), NOTUNE,
      nullptr, nullptr, v20_rad_dflash_tree, nullptr, nullptr, nullptr, nullptr },

    /* --- Gemma 4 decode fusions --- */
    { "v20_rmsnorm_quant_i8", "rmsnorm_quant_i8", "quant",
      "wave64 fused [post-norm + residual add + scalar] + RMSNorm + step-order i8 quant",
      "bf16, n%16==0, n<=30720", "bf16 in -> i8 step-order q + f32 scale",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cRmsNormQuantI8), NOTUNE,
      nullptr, nullptr, v20_rad_rmsnorm_quant_i8, nullptr, nullptr, nullptr, nullptr },

    { "v20_ar_rmsnorm_quant_i8", "ar_rmsnorm_quant_i8", "ar",
      "TP2 exact P2P all-reduce + [post-norm + residual add + scalar] + RMSNorm + step-order i8 quant",
      "world_size=2, device.p2p=1, n%16==0, n<=30720", "bf16 x inout -> i8 step-order q + f32 scale",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cArRmsNormQuantI8P2p), NOTUNE,
      v20_ar_ln_init, v20_ar_fini, v20_rad_ar_rmsnorm_quant_i8, nullptr, nullptr, nullptr, nullptr },

    { "v20_ar_rmsnorm_quant_i8_host", "ar_rmsnorm_quant_i8", "ar",
      "TP2 exact host-mailbox all-reduce + [post-norm + residual add + scalar] + RMSNorm + i8 quant",
      "world_size=2, n%16==0, n<=30720", "bf16 x inout -> i8 step-order q + f32 scale",
      RAD_DOMAIN_DEVICE, V20_PRIO - 1, ROW(cArRmsNormQuantI8Host), NOTUNE,
      v20_ar_ln_host_init, v20_ar_fini, v20_rad_ar_rmsnorm_quant_i8, nullptr, nullptr, nullptr, nullptr },

    { "v20_ar_rmsnorm_bf16", "ar_rmsnorm", "ar",
      "TP2 exact P2P all-reduce + [residual add +] RMSNorm into bf16 output",
      "world_size=2, device.p2p=1, n%8==0, n<=30720", "bf16 x inout -> bf16 y",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cArRmsNormP2p), NOTUNE,
      v20_ar_ln_init, v20_ar_fini, v20_rad_ar_rmsnorm, nullptr, nullptr, nullptr, nullptr },

    { "v20_ar_rmsnorm_bf16_host", "ar_rmsnorm", "ar",
      "TP2 exact host-mailbox all-reduce + [residual add +] RMSNorm into bf16 output",
      "world_size=2, n%8==0, n<=30720", "bf16 x inout -> bf16 y",
      RAD_DOMAIN_DEVICE, V20_PRIO - 1, ROW(cArRmsNormHost), NOTUNE,
      v20_ar_ln_host_init, v20_ar_fini, v20_rad_ar_rmsnorm, nullptr, nullptr, nullptr, nullptr },

    { "v20_ar_sandwich_rmsnorm_bf16", "ar_sandwich_rmsnorm", "ar",
      "TP2 exact P2P all-reduce + [post-norm + residual add + scalar] + RMSNorm into bf16 output",
      "world_size=2, device.p2p=1, n%8==0, n<=30720", "bf16 x inout -> bf16 y",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cArRmsNormP2p), NOTUNE,
      v20_ar_ln_init, v20_ar_fini, v20_rad_ar_sandwich_rmsnorm, nullptr, nullptr, nullptr, nullptr },

    { "v20_ar_sandwich_rmsnorm_bf16_host", "ar_sandwich_rmsnorm", "ar",
      "TP2 exact host-mailbox all-reduce + [post-norm + residual add + scalar] + RMSNorm into bf16 output",
      "world_size=2, n%8==0, n<=30720", "bf16 x inout -> bf16 y",
      RAD_DOMAIN_DEVICE, V20_PRIO - 1, ROW(cArRmsNormHost), NOTUNE,
      v20_ar_ln_host_init, v20_ar_fini, v20_rad_ar_sandwich_rmsnorm, nullptr, nullptr, nullptr, nullptr },

    { "v20_gelu_mul_quant_i8", "gelu_mul_quant_i8", "quant",
      "wave64 fused tanh-GELU gate*up + step-order per-row i8 quant",
      "bf16, n%16==0, n<=30720", "bf16 gate_up -> i8 step-order q + f32 scale",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cGeluMulQuantI8), NOTUNE,
      nullptr, nullptr, v20_rad_gelu_mul_quant_i8, nullptr, nullptr, nullptr, nullptr },

    { "v20_qkv_norm_rope_bf16", "qkv_norm_rope", "attn",
      "wave64 fused per-head Q/K RMSNorm + V rmsnorm_p + Q/K NeoX RoPE (hd=256/512)",
      "head_dim in {256, 512}, neox, rotary/head ladder", "bf16 q/k/v, bf16/f32 gains",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cQkvNormRope), NOTUNE,
      nullptr, nullptr, v20_rad_qkv_norm_rope, nullptr, nullptr, nullptr, nullptr },

    { "v20_qkv_norm_rope_h128_bf16", "qkv_norm_rope", "attn",
      "wave64 fused per-head Q/K RMSNorm + V rmsnorm_p + Q/K NeoX RoPE (hd=128)",
      "head_dim=128, neox, rotary/head ladder", "bf16 q/k/v, bf16/f32 gains",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cQkvNormRopeH128), NOTUNE,
      nullptr, nullptr, v20_rad_qkv_norm_rope, nullptr, nullptr, nullptr, nullptr },

    { "v20_qkv_norm_rope_kv_store", "qkv_norm_rope_kv_store", "attn",
      "wave64 fused qkv_norm_rope + paged bf16/i8 KV store (hd=256/512)",
      "head_dim in {256, 512}, kv_dtype in {bf16, i8}", "bf16 q/k/v -> paged KV",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cQkvNormRopeKv), NOTUNE,
      nullptr, nullptr, v20_rad_qkv_norm_rope_kv_store, nullptr, nullptr, nullptr, nullptr },

    { "v20_qkv_norm_rope_kv_store_h128", "qkv_norm_rope_kv_store", "attn",
      "wave64 fused qkv_norm_rope + paged bf16/i8 KV store (hd=128)",
      "head_dim=128, kv_dtype in {bf16, i8}", "bf16 q/k/v -> paged KV",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cQkvNormRopeKvH128), NOTUNE,
      nullptr, nullptr, v20_rad_qkv_norm_rope_kv_store, nullptr, nullptr, nullptr, nullptr },

    /* --- Quant & GEMM --- */
    { "v20_quant_act_i8", "quant_act_i8", "quant",
      "wave64 per-row symmetric int8 activation quantiser (step order)",
      "bf16, n%16==0", "bf16 x -> i8 q (step order), f32 scale[M,1], opt asum",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cQuantI8), NOTUNE,
      nullptr, nullptr, v20_rad_quant_act_i8, nullptr, nullptr, nullptr, v20_shape_quant_act_i8 },

    { "v20_gemm_w4a8", "gemm_nt_q", "gemm",
      "gfx906 v_dot4_i32_i8 (sdot4) w4a8 GEMM (decode + tiled)",
      "dtype=w4a8, group=128, K%128==0, any M >= 1",
      "i8 step-order a, f32 a_scale, canonical i4 b, f16 b_scale -> bf16 y",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cGemmW4A8), NOTUNE,
      nullptr, nullptr, v20_rad_gemm_w4a8, nullptr, nullptr, nullptr, v20_shape_gemm_w4a8 },

    { "v20_gemm_w8a8", "gemm_nt_q", "gemm",
      "gfx906 v_dot4_i32_i8 (sdot4) symmetric w8a8 GEMM (DFlash2 8-bit draft head + decode/tiled)",
      "dtype=w8a8, group=128, K%128==0, any M >= 1",
      "i8 step-order a, f32 per-row a_scale, canonical i8 b, f16 b_scale -> bf16 y",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cGemmW8A8), NOTUNE,
      nullptr, nullptr, v20_rad_gemm_w8a8, nullptr,
      v20_rad_layout_w8a8_rowmajor, nullptr, nullptr, nullptr },

    { "v20_gemm_iqr", "gemm_nt_q", "gemm",
      "gfx906 wave64 MAD trellis IQR-V4 & signed i2/i3/i4 GEMM (sdot4 decode + tiled prefill)",
      "dtype=i8a8h/i8a8, group=128, K%128==0, N%16==0",
      "i8 row-major rotated a, f32 a_scale, IQR trellis or signed i2/i3/i4 b -> bf16 y",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cGemmIqr), NOTUNE,
      nullptr, nullptr, v20_rad_gemm_iqr, nullptr,
      v20_rad_layout_iqr, v20_rad_relayout_iqr, nullptr, v20_rad_unrelayout_iqr },

    { "v20_gemm_iqr_gated", "gemm_nt_q_gated", "gemm",
      "gfx906 wave64 fused IQR-V4 & signed i2/i3/i4 gate_up GEMM + SiLU + FWHT-128 + i8g quant (M<=16)",
      "M<=16, dtype=i8a8h, act=silu, group=128, K%256==0, N%256==0",
      "i8 row-major rotated a, f32 a_scale, IQR/signed gate_up -> i8 q, f32 scale, opt out_bf16",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cGemmIqrGated), NOTUNE,
      nullptr, nullptr, v20_rad_gemm_iqr_gated, v20_rad_gemm_iqr_gated_scratch,
      v20_rad_layout_iqr, v20_rad_relayout_iqr, nullptr, v20_rad_unrelayout_iqr },

    { "v20_gemm_i8a8", "gemm_nt_q", "gemm",
      "gfx906 wave64 plain row-major i8 GEMM (MTP rotated blk.64 layers)",
      "dtype=i8a8h/i8a8, group=128, K%128==0, N%16==0",
      "i8 row-major a, f32 a_scale, plain i8 b, bf16 b_scale -> bf16 y",
      RAD_DOMAIN_DEVICE, V20_PRIO - 1, ROW(cGemmIqr), NOTUNE,
      nullptr, nullptr, v20_rad_gemm_i8a8, nullptr,
      v20_rad_layout_i8_rowmajor, nullptr, nullptr, nullptr },

    { "v20_gemm_w2a8", "gemm_nt_q", "gemm",
      "gfx906 wave64 asymmetric u2 w2a8 GEMM (MTP U2 draft head)",
      "dtype=w2a8, group=128, K%128==0, N%16==0",
      "i8 step-order a, f32 a_scale+a_sum, packed u2 b + f16/u8 sz -> bf16 y",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cGemmW2A8), NOTUNE,
      nullptr, nullptr, v20_rad_gemm_w2a8, nullptr,
      v20_rad_layout_w2a8, v20_rad_relayout_w2a8, nullptr, v20_rad_unrelayout_w2a8 },

    { "v20_logits_gemm_vocab_iqr", "logits_gemm_vocab", "vocab",
      "gfx906 wave64 multi-class MAD trellis IQR-V4 vocab-weighted logits GEMM",
      "n_embd%256==0, dtype=bf16, up to 4 bitwidth classes",
      "bf16 x -> FWHT128 split-i8 -> f32 logits",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cLogitsVocab), NOTUNE,
      nullptr, nullptr, v20_rad_logits_gemm_vocab_iqr, v20_rad_logits_gemm_vocab_scratch,
      v20_rad_layout_iqr_vocab, v20_rad_relayout_iqr_vocab, nullptr, v20_rad_unrelayout_iqr_vocab },

    { "v20_rowtopk_bf16", "row_topk", "sample",
      "gfx906 wave64 two-stage bf16 per-row top-R selection (MTP U2 / DFlash2 draft head)",
      "dtype=bf16, N%8==0, R in 1..32", "bf16 x -> i32 idx, f32 val, opt pairs",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cRowTopk), NOTUNE,
      nullptr, nullptr, v20_rad_rowtopk_bf16, v20_rad_rowtopk_scratch,
      nullptr, nullptr, nullptr },

    { "v20_row_topk_merge", "row_topk_merge", "sample",
      "gfx906 wave64 merge of world_size all-gathered top-R candidate pair sets",
      "dtype in bf16/f32, R in 1..32, world_size >= 1", "f32 gathered -> i32 idx, f32 val",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cRowTopkMerge), NOTUNE,
      nullptr, nullptr, v20_row_topk_merge, nullptr,
      nullptr, nullptr, nullptr },

    /* --- FWHT-128 rotated i8g quant & fusions --- */
    { "v20_had_quant_act_i8g", "had_quant_act_i8g", "quant",
      "wave64 FWHT-128 rotated per-128-group symmetric i8 quantiser",
      "bf16, group=128, n%128==0", "bf16 x -> i8 row-major q + f32 scale",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cHadQuantI8g), NOTUNE,
      nullptr, nullptr, v20_rad_had_quant_act_i8g, nullptr, nullptr, nullptr, nullptr },

    { "v20_rmsnorm_had_quant_i8g", "rmsnorm_had_quant_i8g", "quant",
      "wave64 fused [residual add +] RMSNorm + FWHT-128 per-group i8 quant",
      "bf16, group=128, n%128==0", "bf16 in -> i8 row-major q + f32 scale + opt out_bf16",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cHadQuantI8g), NOTUNE,
      nullptr, nullptr, v20_rad_rmsnorm_had_quant_i8g, nullptr, nullptr, nullptr, nullptr },

    { "v20_gated_had_quant_i8g", "gated_had_quant_i8g", "quant",
      "wave64 fused silu/sigmoid gate*up + FWHT-128 per-group i8 quant",
      "bf16, group=128, n%128==0", "bf16 gate_up -> i8 row-major q + f32 scale",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cHadQuantI8g), NOTUNE,
      nullptr, nullptr, v20_rad_gated_had_quant_i8g, nullptr, nullptr, nullptr, nullptr },

    { "v20_gate_had_quant_i8g", "gate_had_quant_i8g", "quant",
      "wave64 fused act(gate)*x + FWHT-128 per-group i8 quant (in-place safe)",
      "bf16, group=128, n%128==0", "bf16 gate, x -> i8 row-major q + f32 scale",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cHadQuantI8g), NOTUNE,
      nullptr, nullptr, v20_rad_gate_had_quant_i8g, nullptr, nullptr, nullptr, nullptr },

    { "v20_ar_rmsnorm_had_quant_i8g", "ar_rmsnorm_had_quant_i8g", "ar",
      "TP2 exact P2P all-reduce + [residual add +] RMSNorm + FWHT-128 i8g quant",
      "world_size=2, device.p2p=1, group=128, n%128==0", "bf16 x inout -> i8 q + f32 scale",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cArHadQuantI8gP2p), NOTUNE,
      v20_ar_ln_init, v20_ar_fini, v20_rad_ar_rmsnorm_had_quant_i8g,
      nullptr, nullptr, nullptr, nullptr },

    { "v20_ar_rmsnorm_had_quant_i8g_host", "ar_rmsnorm_had_quant_i8g", "ar",
      "TP2 exact host-mailbox all-reduce + [residual add +] RMSNorm + FWHT-128 i8g quant",
      "world_size=2, group=128, n%128==0", "bf16 x inout -> i8 q + f32 scale",
      RAD_DOMAIN_DEVICE, V20_PRIO - 1, ROW(cArHadQuantI8gHost), NOTUNE,
      v20_ar_ln_host_init, v20_ar_fini, v20_rad_ar_rmsnorm_had_quant_i8g,
      nullptr, nullptr, nullptr, nullptr },

    /* --- Gated DeltaNet (GDN) --- */
    { "v20_gdn_conv_prep", "gdn_conv_prep", "gdn",
      "wave64 GDN prefill conv1d(w=4) + SiLU + Q/K L2 norm + chunk64 gate cumsum",
      "conv_width=4, head_k=128, head_v=128, chunk=64", "bf16 -> bf16 qkv + f32 g/beta",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cGdnConvPrep), NOTUNE,
      nullptr, nullptr, v20_rad_gdn_conv_prep, nullptr, nullptr, nullptr, nullptr },

    { "v20_gdn_kkt_solve", "gdn_kkt_solve", "gdn",
      "wave64 GDN WY chunk64 lower-triangular KKT inverse (I + L)^-1",
      "head_k=128, chunk=64", "bf16 k + f32 beta/g -> bf16 A",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cGdnKktSolve), NOTUNE,
      nullptr, nullptr, v20_rad_gdn_kkt_solve, nullptr, nullptr, nullptr, nullptr },

    { "v20_gdn_chunk_scan", "gdn_chunk_scan", "gdn",
      "wave64 GDN chunked delta-rule scan (f32 or f16 state)",
      "head_k=128, head_v=128, chunk=64", "bf16 qkvA + f32/f16 state -> bf16 o + state",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cGdnChunkScan), NOTUNE,
      nullptr, nullptr, v20_rad_gdn_chunk_scan, nullptr, nullptr, nullptr, nullptr },

    { "v20_gdn_gated_rmsnorm", "gdn_gated_rmsnorm", "gdn",
      "wave64 GDN per-head gated RMSNorm (plain gain w, silu/sigmoid)",
      "channels=128", "bf16 x/z + f32 w -> bf16 o",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cGdnGatedNorm), NOTUNE,
      nullptr, nullptr, v20_rad_gdn_gated_rmsnorm, nullptr, nullptr, nullptr, nullptr },

    { "v20_gdn_conv_update", "gdn_conv_update", "gdn",
      "wave64 GDN rolling speculative conv1d update + SiLU",
      "conv_width=4, head_k=128, head_v=128", "bf16 x + conv_state -> bf16 qkv",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cGdnConvUpdate), NOTUNE,
      nullptr, nullptr, v20_rad_gdn_conv_update, nullptr, nullptr, nullptr, nullptr },

    { "v20_gdn_recurrent_update", "gdn_recurrent_update", "gdn",
      "wave64 GDN recurrent delta-rule update (per_candidate/anchor, f32/f16 state)",
      "head_k=128, head_v=128", "bf16 qkv + f32/f16 state -> bf16 o",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cGdnRecurrent), NOTUNE,
      nullptr, nullptr, v20_rad_gdn_recurrent_update, nullptr, nullptr, nullptr, nullptr },

    { "v20_gdn_conv_recurrent_update", "gdn_conv_recurrent_update", "gdn",
      "wave64 fused GDN conv + recurrent delta-rule update + gated RMSNorm",
      "conv_width=4, head_k=128, head_v=128, q_len in 1..8", "bf16 x + states -> bf16 o",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cGdnConvRecurrent), NOTUNE,
      nullptr, nullptr, v20_rad_gdn_conv_recurrent_update, nullptr, nullptr, nullptr, nullptr },

    { "v20_gdn_conv_recurrent_update_had", "gdn_conv_recurrent_update_had", "gdn",
      "wave64 fused GDN conv + recurrent update + gated RMSNorm + FWHT-128 i8g quant",
      "conv_width=4, head_k=128, head_v=128, q_len in 1..8", "bf16 x + states -> bf16 o + i8 o_q + f32 o_scale",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cGdnConvRecurrent), NOTUNE,
      nullptr, nullptr, v20_rad_gdn_conv_recurrent_update_had, nullptr, nullptr, nullptr, nullptr },

    { "v20_gdn_conv_recurrent_update_tree", "gdn_conv_recurrent_update_tree", "gdn",
      "wave64 fused GDN conv + tree-verify low-rank recurrent update + gated RMSNorm",
      "conv_width=4, head_k=128, head_v=128, q_len in 1..16, anchor", "bf16 x + states + i32 spec_parent -> bf16 o",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cGdnConvRecurrentTree), NOTUNE,
      nullptr, nullptr, v20_rad_gdn_conv_recurrent_update_tree, nullptr, nullptr, nullptr, nullptr },

    { "v20_gdn_conv_recurrent_update_had_tree", "gdn_conv_recurrent_update_had_tree", "gdn",
      "wave64 fused GDN conv + tree-verify low-rank recurrent update + gated RMSNorm + FWHT-128 i8g quant",
      "conv_width=4, head_k=128, head_v=128, q_len in 1..16, anchor", "bf16 x + states + i32 spec_parent -> bf16 o + i8 o_q + f32 o_scale",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cGdnConvRecurrentTree), NOTUNE,
      nullptr, nullptr, v20_rad_gdn_conv_recurrent_update_had_tree, nullptr, nullptr, nullptr, nullptr },

    { "v20_gemm_bf16", "gemm_nt", "gemm",
      "wave64 bf16 GEMM (f32 accumulate, decode + tiled)",
      "dtype=bf16, any M, N, K", "bf16 a, b -> bf16 y",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cGemmBf16), NOTUNE,
      nullptr, nullptr, v20_rad_gemm_bf16, nullptr, nullptr, nullptr, v20_shape_gemm_bf16 },

    { "v20_logits_gemm_i8", "logits_gemm", "vocab",
      "wave64 per-128-group i8 vocabulary projection to f32 logits (decode + tree + tiled)",
      "dtype=bf16, n_embd%128==0, any M, n_vocab", "bf16 x, i8+bf16-scale lm_head -> f32 logits",
      RAD_DOMAIN_DEVICE, V20_PRIO + 1, ROW(cLogitsI8), NOTUNE,
      nullptr, nullptr, v20_rad_logits_gemm_i8, nullptr,
      v20_rad_layout_logits_i8, v20_rad_relayout_logits_i8, nullptr,
      v20_rad_unrelayout_logits_i8 },

    { "v20_logit_rerank_i8", "logit_rerank", "vocab",
      "wave64 per-128-group i8 candidate logit rescoring + descending sort (ties to lower id)",
      "dtype=bf16, R <= 64, n_embd%128==0, any M, n_vocab", "bf16 x, i8+bf16-scale lm_head, i32 idx_in -> i32 idx, f32 val[, pairs]",
      RAD_DOMAIN_DEVICE, V20_PRIO + 1, ROW(cLogitRerankI8), NOTUNE,
      nullptr, nullptr, v20_rad_logit_rerank_i8, nullptr,
      v20_rad_layout_logits_i8, v20_rad_relayout_logits_i8, nullptr,
      v20_rad_unrelayout_logits_i8 },

    { "v20_logits_gemm_bf16", "logits_gemm", "vocab",
      "wave64 bf16 vocabulary projection to f32 logits (decode + tiled)",
      "dtype=bf16, any M, n_vocab, n_embd", "bf16 x, lm_head -> f32 logits",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cLogitsBf), NOTUNE,
      nullptr, nullptr, v20_rad_logits_gemm_bf16, nullptr, nullptr, nullptr, v20_shape_logits_gemm },

    /* --- TP2 Collectives (P2P preferred, host-mailbox fallback when --p2p off) --- */
    { "v20_all_reduce_bf16", "all_reduce", "ar",
      "TP2 exact bf16 all-reduce over P2P (f32 ascending rank order)",
      "world_size=2, dtype=bf16, exact=1, device.p2p=1", "bf16 x inout (optional y)",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cArBf16P2p), NOTUNE,
      v20_ar_init, v20_ar_fini, v20_rad_all_reduce_bf16, nullptr, nullptr, nullptr, nullptr },

    { "v20_all_reduce_bf16_host", "all_reduce", "ar",
      "TP2 exact bf16 all-reduce over pinned host mailbox (f32 ascending rank order)",
      "world_size=2, dtype=bf16, exact=1", "bf16 x inout (optional y)",
      RAD_DOMAIN_DEVICE, V20_PRIO - 1, ROW(cArBf16Host), NOTUNE,
      v20_ar_host_init, v20_ar_fini, v20_rad_all_reduce_bf16, nullptr, nullptr, nullptr, nullptr },

    { "v20_all_reduce_bf16_wht6", "all_reduce", "ar",
      "TP2 WHT-64 6-bit compressed bf16 all-reduce over P2P (falls back to exact below min_bytes)",
      "world_size=2, dtype=bf16, exact=0, device.p2p=1", "bf16 x inout (optional y)",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cArBf16Wht6P2p), NOTUNE,
      v20_ar_init, v20_ar_fini, v20_rad_all_reduce_bf16, nullptr, nullptr, nullptr, nullptr },

    { "v20_all_reduce_bf16_wht6_host", "all_reduce", "ar",
      "TP2 WHT-64 6-bit compressed bf16 all-reduce over host mailbox",
      "world_size=2, dtype=bf16, exact=0", "bf16 x inout (optional y)",
      RAD_DOMAIN_DEVICE, V20_PRIO - 1, ROW(cArBf16Wht6Host), NOTUNE,
      v20_ar_host_init, v20_ar_fini, v20_rad_all_reduce_bf16, nullptr, nullptr, nullptr, nullptr },

    { "v20_all_gather_f32", "all_gather", "ar",
      "TP2 32-bit all-gather over P2P (flat or row-interleaved)",
      "world_size=2, dtype in f32/u32/i32, device.p2p=1", "32-bit x -> y",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cAgP2p), NOTUNE,
      v20_ar_init, v20_ar_fini, v20_rad_all_gather_f32, nullptr, nullptr, nullptr, nullptr },

    { "v20_all_gather_f32_host", "all_gather", "ar",
      "TP2 32-bit all-gather over pinned host mailbox (flat or row-interleaved)",
      "world_size=2, dtype in f32/u32/i32", "32-bit x -> y",
      RAD_DOMAIN_DEVICE, V20_PRIO - 1, ROW(cAgHost), NOTUNE,
      v20_ar_host_init, v20_ar_fini, v20_rad_all_gather_f32, nullptr, nullptr, nullptr, nullptr },

    /* --- Sampler (all 14 ops, wave64 pure f32) --- */
    { "v20_sample_argmax", "sample_argmax", "sample", "wave64 argmax", "any M, n_vocab", "f32 -> i32",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cSampVocab), NOTUNE,
      nullptr, nullptr, v20_rad_sample_argmax, nullptr, nullptr, nullptr, nullptr },
    { "v20_sample_topk", "sample_topk", "sample", "wave64 top-k", "any M, n_vocab", "f32 -> cand",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cSampVocab), NOTUNE,
      nullptr, nullptr, v20_rad_sample_topk, nullptr, nullptr, nullptr, nullptr },
    { "v20_sample_merge_topk", "sample_merge_topk", "sample", "wave64 vocab-parallel top-k merge",
      "any M, n_cand", "u32 pairs -> cand",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cSampCand), NOTUNE,
      nullptr, nullptr, v20_rad_sample_merge_topk, nullptr, nullptr, nullptr, nullptr },
    { "v20_sample_pick", "sample_pick", "sample", "wave64 inverse-CDF pick", "any M, n_cand", "cand -> i32",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cSampCand), NOTUNE,
      nullptr, nullptr, v20_rad_sample_pick, nullptr, nullptr, nullptr, nullptr },
    { "v20_sample_temp", "sample_temp", "sample", "wave64 temperature scale", "any M, n_vocab", "f32 inout",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cSampVocab), NOTUNE,
      nullptr, nullptr, v20_rad_sample_temp, nullptr, nullptr, nullptr, nullptr },
    { "v20_sample_topp", "sample_topp", "sample", "wave64 top-p narrowing", "any M, n_cand", "cand inout",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cSampCand), NOTUNE,
      nullptr, nullptr, v20_rad_sample_topp, nullptr, nullptr, nullptr, nullptr },
    { "v20_sample_minp", "sample_minp", "sample", "wave64 min-p narrowing", "any M, n_cand", "cand inout",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cSampCand), NOTUNE,
      nullptr, nullptr, v20_rad_sample_minp, nullptr, nullptr, nullptr, nullptr },
    { "v20_sample_typical", "sample_typical", "sample", "wave64 typical narrowing", "any M, n_cand", "cand inout",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cSampCand), NOTUNE,
      nullptr, nullptr, v20_rad_sample_typical, nullptr, nullptr, nullptr, nullptr },
    { "v20_sample_xtc", "sample_xtc", "sample", "wave64 XTC narrowing", "any M, n_cand", "cand inout",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cSampCand), NOTUNE,
      nullptr, nullptr, v20_rad_sample_xtc, nullptr, nullptr, nullptr, nullptr },
    { "v20_sample_penalties", "sample_penalties", "sample", "wave64 penalties", "any M, n_vocab", "f32 inout",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cSampVocab), NOTUNE,
      nullptr, nullptr, v20_rad_sample_penalties, nullptr, nullptr, nullptr, nullptr },
    { "v20_sample_mask", "sample_mask", "sample", "wave64 grammar bitmask", "any M, n_vocab", "f32 inout",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cSampVocab), NOTUNE,
      nullptr, nullptr, v20_rad_sample_mask, nullptr, nullptr, nullptr, nullptr },
    { "v20_sample_logprobs", "sample_logprobs", "sample", "wave64 logprobs stats", "any M, n_vocab", "f32 -> stats",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cSampVocab), NOTUNE,
      nullptr, nullptr, v20_rad_sample_logprobs, nullptr, nullptr, nullptr, nullptr },
    { "v20_sample_dry", "sample_dry", "sample", "wave64 DRY penalty", "any M, n_vocab", "f32 inout",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cSampVocab), NOTUNE,
      nullptr, nullptr, v20_rad_sample_dry, nullptr, nullptr, nullptr, nullptr },
    { "v20_sample_ngram_ban", "sample_ngram_ban", "sample", "wave64 n-gram ban", "any M, n_vocab", "f32 inout",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cSampVocab), NOTUNE,
      nullptr, nullptr, v20_rad_sample_ngram_ban, nullptr, nullptr, nullptr, nullptr },
};

/* ================================================================== plugin exports */

static const RadPluginInfo kInfo = {
    RAD_PLUGIN_KERNEL,
    "libv20",
    "0.1.0",
    "Vega 20 (MI60, gfx906, wave64) kernel library for disaggregated decode",
    V20_BUILD_TARGET,
};

extern "C" uint32_t rad_plugin_abi_version(void) { return RAD_ABI_VERSION; }
RAD_PLUGIN_ABI_LAYOUT_EXPORT
extern "C" const RadPluginInfo* rad_plugin_info(void) { return &kInfo; }

extern "C" int rad_kernel_schema_count(void) { return NELEM(kSchemas); }
extern "C" const RadOpSchema* rad_kernel_schema_at(int i) {
    return (i >= 0 && i < NELEM(kSchemas)) ? &kSchemas[i] : nullptr;
}

extern "C" int rad_kernel_count(void) { return NELEM(kKernels); }
extern "C" const RadKernelInfo* rad_kernel_at(int i) {
    return (i >= 0 && i < NELEM(kKernels)) ? &kKernels[i] : nullptr;
}

/* Open iff KFD reports at least one gfx906 (Vega 20 / MI60, gfx_target_version == 90006) card. */
extern "C" int rad_plugin_open(void) {
    DIR* d = opendir("/sys/class/kfd/kfd/topology/nodes");
    if (!d) return RAD_E_UNSUPPORTED;
    bool found = false;
    while (struct dirent* e = readdir(d)) {
        if (e->d_name[0] == '.') continue;
        char path[512];
        std::snprintf(path, sizeof(path), "/sys/class/kfd/kfd/topology/nodes/%s/properties",
                      e->d_name);
        FILE* f = std::fopen(path, "r");
        if (!f) continue;
        char line[128];
        while (std::fgets(line, sizeof(line), f)) {
            unsigned long long v = 0;
            if (std::sscanf(line, "gfx_target_version %llu", &v) == 1) {
                if (v == 90006ull) found = true;
                break;
            }
        }
        std::fclose(f);
        if (found) break;
    }
    closedir(d);
    return found ? RAD_OK : RAD_E_UNSUPPORTED;
}

extern "C" void rad_plugin_close(void) { v20_collectives_close(); }

extern "C" int rad_kernel_concurrent(int i) {
    const RadKernelInfo* k = rad_kernel_at(i);
    if (!k) return 0;
    if (k->family && std::strcmp(k->family, "ar") == 0) return 0;
    return k->scratch == nullptr ? 1 : 0;
}

extern "C" int rad_kernel_collective(int i) {
    const RadKernelInfo* k = rad_kernel_at(i);
    return (k && (k->init == v20_ar_init || k->init == v20_ar_host_init ||
                  k->init == v20_ar_ln_init || k->init == v20_ar_ln_host_init)) ? 1 : 0;
}
