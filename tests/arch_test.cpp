/* arch_test.cpp -- the declared graph of the qwen35 architecture plugin, asserted statically.
 *
 * No GPU, no model file, no core. That is the point of two-phase construction (spec §3): between
 * declare and plan the whole model is known, so "does this plugin declare a Qwen3.5 layer" is a
 * question a unit test can answer. The builder below is a fake that records every decl_weight,
 * decl_buffer, decl_op, buffer use and name-map call, and a fake RadCtx that records every issue --
 * so the test also checks the run phase's ORDER and its OPERANDS, which is the other half of what a
 * plugin is.
 *
 * The fake is deliberately not core/build/'s RadBuilder: this test must not go red because of a
 * defect in that builder, and a plugin that only works against one builder is a plugin with an
 * undeclared dependency.
 */
#define RAD_ARCH_NO_EXPORTS 1

#include "rad_test.h"

#include "rad_builder.h"
#include "rad_runtime.h"

#include <cstdarg>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <map>
#include <set>
#include <string>
#include <vector>

/* ==================================================================== the recording builder */
namespace {

struct RecParam {
    std::string key;
    int         kind = 0;
    long long   ival = 0, ihi = 0;
    double      dval = 0.0;
    std::string sval;
};

struct RecWeight {
    std::string     name;
    RadWeightDecl   d{};
    /* The uneven slice this weight was handed, in the CONTAINER's unsharded units
     * (rad_weight_shard_span). Recorded rather than dropped: "which rows of the checkpoint's k/v
     * projection does rank 3 read" is a declare-time fact and this file is where declare is
     * checked. A weight with no span -- every even shard -- has `span_set` false. */
    bool            span_set = false;
    int64_t         span_lo = 0, span_hi = 0;
    /* rad_weight_shard_span_parts, recorded the same way. */
    int             n_part_spans = 0;
    int64_t         part_lo[RAD_MAX_ROW_PARTS] = {0}, part_hi[RAD_MAX_ROW_PARTS] = {0};
    int64_t         part_total[RAD_MAX_ROW_PARTS] = {0};
};
struct RecBuf    { std::string name; RadBufDecl    d{}; };
struct RecOp {
    std::string             op;
    std::vector<RecParam>   p;
    std::vector<rad_weight> w;
    std::vector<rad_buf>    reads, writes;
    bool                    resolved = true;
    bool                    uses_declared = false;   /* rad_op_reads/writes were called */
};
struct RecMap {
    std::string              declared;
    int                      mode = 0;
    std::vector<std::string> src;
    int                      concat_dim = 0;
};
struct RecKV    { std::string name; RadKVGroupDecl d{}; bool zero = false; };
struct RecIssue {
    rad_op                  op = 0;
    std::vector<RadOperand> opd;
    int64_t                 n = 0;
    int                     lane = 0;   /* the lane it was issued on (rad_lane) */
};
/* A rad_lane_join: `to` behind everything `from` issued before issue number `at`. */
struct RecJoin  { size_t at = 0; int from = 0, to = 0; };

}  /* namespace */

struct RadBuilder {
    std::vector<RecWeight> weights;
    std::vector<RecBuf>    bufs;
    std::vector<RecOp>     ops;
    std::vector<RecMap>    maps;
    std::vector<RecKV>     kv_groups;
    std::vector<std::pair<int, rad_kvgroup>> binds;
    std::vector<std::string> notes;

    /* Ops the fake kernel hierarchy refuses, so the fused-op fallback can be driven; and ops no
     * loaded library declares at all (rad_op_declared), as without an optional library. */
    std::set<std::string> refuse;
    std::set<std::string> undeclared;
    std::vector<std::string> asked_undeclared;   /* what a real engine would have refused */
    int64_t kv_block = 16;

    /* The buffer the plugin named as this step's logits (rad_declare_logits). */
    rad_buf logits = 0;

    /* The draft head's declaration (rad_declare_drafter), and whether it said it keeps no cache
     * of its own (rad_drafter_shared_kv) and at which rotary offset. */
    RadDrafterDecl drafter{};
    std::string    drafter_name;
    bool           drafter_shared = false;
    int            drafter_pos = -1;

    /* The buffers named to rad_buf_concurrent: the ones a second lane touches. */
    std::vector<rad_buf> concurrent;

    /* The vision tower's declaration (rad_declare_encoder), when the plugin made one, and the
     * audio encoder's. */
    RadEncoderDecl encoder{};
    std::string    encoder_name;
    RadEncoderDecl audio_encoder{};
    std::string    audio_encoder_name;

    /* What rad_weight_encoding answers: the first entry whose key the source name contains. Empty
     * is a builder with no model behind it, where every weight is plain in its declared dtype. */
    std::vector<std::pair<std::string, RadEncoding>> encs;

    const RecOp* op_of(rad_op h) const { return h ? &ops[h - 1] : nullptr; }
};

struct RadCtx {
    RadBuilder*     b     = nullptr;
    const RadBatch* batch = nullptr;
    int             rank  = 0;
    int             world = 1;
    std::vector<RecIssue> issues;
    std::vector<int>      routed_layers;
    std::string           step_fail;
    int                   lane = 0;     /* where the next issue goes */
    std::vector<RecJoin>  joins;
};

/* -------------------------------------------------------------------- the declare-side ABI */
extern "C" rad_weight rad_decl_weight(RadBuilder* b, const char* name, const RadWeightDecl* d) {
    b->weights.push_back({name, *d});
    return (rad_weight)b->weights.size();
}

extern "C" int rad_weight_encoding(RadBuilder* b, const char* source, RadEncoding* out, int64_t*,
                                   uint32_t*) {
    for (const auto& [key, e] : b->encs)
        if (source && std::strstr(source, key.c_str())) { *out = e; return RAD_OK; }
    return RAD_E_NOTFOUND;
}
extern "C" rad_buf rad_decl_buffer(RadBuilder* b, const char* name, const RadBufDecl* d) {
    b->bufs.push_back({name, *d});
    return (rad_buf)b->bufs.size();
}

extern "C" rad_op rad_decl_op(RadBuilder* b, const char* op, const RadParam* params, int n_params,
                              const rad_weight* weights, int n_weights) {
    if (b->undeclared.count(op)) {
        b->asked_undeclared.push_back(op);
        return RAD_NULL_HANDLE;
    }
    RecOp r;
    r.op = op;
    for (int i = 0; i < n_params; ++i) {
        RecParam p;
        p.key  = params[i].key ? params[i].key : "";
        p.kind = params[i].kind;
        p.ival = params[i].ival;
        p.ihi  = params[i].ihi;
        p.dval = params[i].dval;
        p.sval = params[i].sval ? params[i].sval : "";
        r.p.push_back(p);
    }
    for (int i = 0; i < n_weights; ++i) r.w.push_back(weights[i]);
    r.resolved = b->refuse.count(r.op) == 0;
    b->ops.push_back(r);
    /* Declare always completes. An op that resolved to nothing is RAD_NULL_HANDLE and is not an
     * error yet -- it becomes one only if the plugin issues it (rad_builder.h). */
    return r.resolved ? (rad_op)b->ops.size() : RAD_NULL_HANDLE;
}

extern "C" int rad_op_reads(RadBuilder* b, rad_op h, const rad_buf* bufs, int n) {
    if (!h) return RAD_E_INVAL;
    RecOp& r = b->ops[h - 1];
    r.uses_declared = true;
    for (int i = 0; i < n; ++i) r.reads.push_back(bufs[i]);
    return RAD_OK;
}

extern "C" int rad_op_writes(RadBuilder* b, rad_op h, const rad_buf* bufs, int n) {
    if (!h) return RAD_E_INVAL;
    RecOp& r = b->ops[h - 1];
    r.uses_declared = true;
    for (int i = 0; i < n; ++i) r.writes.push_back(bufs[i]);
    return RAD_OK;
}

extern "C" int rad_op_resolved(RadBuilder* b, rad_op h) {
    return h != RAD_NULL_HANDLE && b->ops[h - 1].resolved;
}

extern "C" int rad_op_declared(RadBuilder* b, const char* op) {
    return op && b->undeclared.count(op) == 0;
}

extern "C" rad_kvgroup rad_decl_kv_group(RadBuilder* b, const char* name,
                                         const RadKVGroupDecl* d) {
    b->kv_groups.push_back({name, *d, false});
    return (rad_kvgroup)b->kv_groups.size();
}

extern "C" int64_t rad_kv_block_size(RadBuilder* b, rad_kvgroup g) { (void)g; return b->kv_block; }

extern "C" int rad_bind_layer_kv(RadBuilder* b, int layer, rad_kvgroup g) {
    b->binds.push_back({layer, g});
    return RAD_OK;
}

extern "C" int rad_decl_name_map(RadBuilder* b, const RadNameMap* m) {
    RecMap r;
    r.declared   = m->declared;
    r.mode       = m->mode;
    r.concat_dim = m->concat_dim;
    for (int i = 0; i < m->n_src; ++i) r.src.push_back(m->src[i]);
    b->maps.push_back(r);
    return RAD_OK;
}

extern "C" void rad_note(RadBuilder* b, const char* fmt, ...) {
    char buf[512];
    va_list ap; va_start(ap, fmt); vsnprintf(buf, sizeof buf, fmt, ap); va_end(ap);
    b->notes.push_back(buf);
}

/* Which buffer the core samples from. Recorded rather than ignored, because "the plugin named a
 * logits buffer, and it is the narrow one" is exactly the kind of thing this test exists to
 * assert: declaring it [max_tok, n_vocab] is legal and, at this vocabulary, 8 GiB. */
extern "C" int rad_declare_logits(RadBuilder* b, rad_buf logits) {
    if (!b || !logits) return RAD_E_INVAL;
    b->logits = logits;
    return RAD_OK;
}

/* Recorded: the gemma4 prefill overlap names the buffers its second lane reduces in place. */
extern "C" int rad_buf_concurrent(RadBuilder* b, rad_buf buf) {
    if (!b || !buf) return RAD_E_INVAL;
    b->concurrent.push_back(buf);
    return RAD_OK;
}
extern "C" int rad_weight_shard_span(RadBuilder* b, rad_weight w, int64_t lo, int64_t hi) {
    if (!b || w == 0 || w > b->weights.size()) return RAD_E_INVAL;
    if (lo < 0 || hi <= lo) return RAD_E_INVAL;
    /* The real Builder also checks the declared extent against hi-lo (core/build/rad_builder.cpp);
     * the fake checks what it always did and records the answer so a test can read it back. */
    RecWeight& rw = b->weights[w - 1];
    rw.span_set = true;
    rw.span_lo  = lo;
    rw.span_hi  = hi;
    return RAD_OK;
}
extern "C" int rad_weight_shard_span_parts(RadBuilder* b, rad_weight w, const int64_t* lo,
                                           const int64_t* hi, const int64_t* total, int n) {
    if (!b || w == 0 || w > b->weights.size() || !lo || !hi || !total) return RAD_E_INVAL;
    if (n < 2 || n > RAD_MAX_ROW_PARTS) return RAD_E_INVAL;
    RecWeight& rw = b->weights[w - 1];
    if (rw.d.n_row_parts != n) return RAD_E_INVAL;
    for (int g = 0; g < n; ++g) {
        if (lo[g] < 0 || hi[g] <= lo[g] || hi[g] > total[g]) return RAD_E_INVAL;
        if (rw.d.row_parts[g] != hi[g] - lo[g]) return RAD_E_SHAPE;
        rw.part_lo[g] = lo[g];
        rw.part_hi[g] = hi[g];
        rw.part_total[g] = total[g];
    }
    rw.n_part_spans = n;
    return RAD_OK;
}
extern "C" int rad_kv_group_zero(RadBuilder* b, rad_kvgroup g) {
    if (!b || g == 0 || g > b->kv_groups.size()) return RAD_E_INVAL;
    b->kv_groups[g - 1].zero = true;
    return RAD_OK;
}
extern "C" int rad_declare_drafter(RadBuilder* b, const RadDrafterDecl* d) {
    if (!b || !d) return RAD_E_INVAL;
    b->drafter = *d;
    b->drafter_name = d->name ? d->name : "";
    return RAD_OK;
}
extern "C" int rad_drafter_shared_kv(RadBuilder* b, int pos_offset) {
    if (!b || b->drafter.kind != RAD_DRAFT_SERIAL || (pos_offset != 0 && pos_offset != 1))
        return RAD_E_STATE;
    b->drafter_shared = true;
    b->drafter_pos = pos_offset;
    return RAD_OK;
}
extern "C" int rad_declare_encoder(RadBuilder* b, const RadEncoderDecl* d) {
    if (!b || !d || !d->name || !d->modalities) return RAD_E_INVAL;
    if (d->modalities == RAD_MM_AUDIO) {
        b->audio_encoder = *d;
        b->audio_encoder_name = d->name;
        return RAD_OK;
    }
    b->encoder = *d;
    b->encoder_name = d->name;
    return RAD_OK;
}

/* -------------------------------------------------------------------- model metadata */
extern "C" long long rad_meta_geti(const RadModelMeta* m, const char* key, long long dflt) {
    for (int i = 0; i < m->n_kv; ++i)
        if (std::strcmp(m->kv_key[i], key) == 0) return atoll(m->kv_val[i]);
    return dflt;
}
extern "C" double rad_meta_getf(const RadModelMeta* m, const char* key, double dflt) {
    for (int i = 0; i < m->n_kv; ++i)
        if (std::strcmp(m->kv_key[i], key) == 0) return atof(m->kv_val[i]);
    return dflt;
}
extern "C" const char* rad_meta_gets(const RadModelMeta* m, const char* key, const char* dflt) {
    for (int i = 0; i < m->n_kv; ++i)
        if (std::strcmp(m->kv_key[i], key) == 0) return m->kv_val[i];
    return dflt;
}

/* -------------------------------------------------------------------- the run-phase ABI */
extern "C" int rad_issue(RadCtx* c, rad_op op, const RadOperand* opd, int n_opd, int64_t n) {
    RecIssue r;
    r.op = op;
    r.n  = n;
    for (int i = 0; i < n_opd; ++i) r.opd.push_back(opd[i]);
    r.lane = c->lane;
    c->issues.push_back(r);
    return RAD_OK;
}
/* The second lane, recorded: the lane each issue went to, and where each join sits among them. */
extern "C" int rad_lane(RadCtx* c, int lane) {
    if (lane != 0 && lane != 1) return RAD_E_INVAL;
    c->lane = lane;
    return RAD_OK;
}
extern "C" int rad_lane_join(RadCtx* c, int from, int to) {
    if (from < 0 || from > 1 || to < 0 || to > 1) return RAD_E_INVAL;
    c->joins.push_back({ c->issues.size(), from, to });
    return RAD_OK;
}
/* A block that refuses the batch records the reason; the recorder is what the tests read. */
extern "C" int rad_step_fail(RadCtx* c, const char* what) {
    c->step_fail = what ? what : "";
    return RAD_E_SHAPE;
}
extern "C" const RadBatch* rad_batch(RadCtx* c)      { return c->batch; }
extern "C" int             rad_rank(RadCtx* c)       { return c->rank; }
extern "C" int             rad_world_size(RadCtx* c) { return c->world; }
extern "C" RadStream       rad_stream(RadCtx* c)     { (void)c; return nullptr; }
extern "C" int             rad_stream_sync(RadStream s) { (void)s; return RAD_OK; }
extern "C" int rad_route_report(RadCtx* c, int layer, const RadRouting* r) {
    (void)r;
    c->routed_layers.push_back(layer);
    return RAD_OK;
}
/* No card-side histogram here, so a router writes its own buffer and reports that. */
extern "C" int32_t* rad_route_counts(RadCtx* c, int layer, int64_t n_expert) {
    (void)c; (void)layer; (void)n_expert;
    return nullptr;
}
/* No prefetch here: the three calls are the no-ops a core without one makes them. */
extern "C" int rad_expert_prefetch(RadCtx* c, const RadPrefetchNext* next, rad_buf h, int64_t r0,
                                   int64_t rows, int64_t n_embd) {
    (void)c; (void)next; (void)h; (void)r0; (void)rows; (void)n_embd;
    return RAD_OK;
}
extern "C" int rad_expert_prefetch_mark(RadCtx* c) { (void)c; return RAD_OK; }
extern "C" int rad_expert_prefetch_step(RadCtx* c, int layer) { (void)c; (void)layer; return RAD_OK; }
/* Non-null and distinct per handle: a plugin only passes these through to rad_route_report. */
extern "C" void* rad_weight_ptr(RadCtx* c, rad_weight w) { (void)c; return (void*)(uintptr_t)(w * 64 + 8); }
extern "C" void* rad_buf_ptr   (RadCtx* c, rad_buf    b) { (void)c; return (void*)(uintptr_t)(b * 64 + 16); }

/* ==================================================================== the plugin under test */
#include "../arch/qwen35_bf16/qwen35_bf16.cpp"
/* And the production architecture, for its sizing declare (RadBuildCtx::shape_probe). */
#include "../arch/qwen4exp_fp8/qwen4exp_fp8.cpp"
/* And the LLaMA family, for how it reads its rotary scaling. */
#include "../arch/llama_fp8/llama_fp8.cpp"
/* And LFM2, whose layer schedule and short convolution are its own. */
#include "../arch/lfm2_bf16/lfm2_bf16.cpp"
/* Gemma 4 dense: two attention classes (sliding-window + proportional-RoPE global) on one stream. */
#include "../arch/gemma4_bf16/gemma4_bf16.cpp"
/* And the bf16 / fp8-expert Gemma 4 plugin: the 26B-A4B's dense and routed arms side by side. */
#include "../arch/gemma4/gemma4.cpp"
/* The PLE block on its own: no architecture in this file declares it, and what its step() hands
 * the two windowed ops is a contract of its own (rad_block_ple.h). */
#include <arch/rad_block_ple.h>

/* ==================================================================== fixtures and helpers */
namespace {

/* Qwen3.8-27B's shape, cut to EIGHT layers so an assertion failure prints something a human can
 * read. Eight is the smallest count that exercises the alternation twice: with
 * full_attention_interval 4 the full-attention layers are 3 and 7 and the other six are gated
 * delta net, which is the same 1:3 ratio the 64-layer model has.
 *
 * head_dim is 256 while n_embd / n_head is 213. Taking the second would be wrong, and this fixture
 * is chosen so the test notices. */
const char* k_keys[] = {
    "qwen35.full_attention_interval",
    "qwen35.rope.dimension_count",
    "qwen35.ssm.state_size",
    "qwen35.ssm.group_count",
    "qwen35.ssm.time_step_rank",
    "qwen35.ssm.inner_size",
    "qwen35.ssm.conv_kernel",
};
const char* k_vals[] = { "4", "64", "128", "16", "48", "6144", "4" };

RadModelMeta qwen35_meta() {
    RadModelMeta m{};
    m.arch_id     = "qwen35";
    m.name        = "test-qwen35-27b";
    m.quant       = "bf16";
    m.n_layers    = 8;
    m.n_embd      = 5120;
    m.n_head      = 24;
    m.n_head_kv   = 4;
    m.head_dim    = 256;
    m.n_ff        = 17408;
    m.n_vocab     = 248320;
    m.n_ctx_train = 262144;
    m.rms_eps     = 1e-6f;
    m.rope_theta  = 1e7f;
    m.rope_scale  = 1.0f;
    m.n_kv        = (int)(sizeof(k_keys) / sizeof(k_keys[0]));
    m.kv_key      = k_keys;
    m.kv_val      = k_vals;
    return m;
}

/* Gemma 4 31B's text geometry, cut to TWELVE layers so a failure names a real shape. Twelve is the
 * smallest count that lands two global layers at (l + 1) % 6 == 0 -- layers 5 and 11 -- over the ten
 * sliding ones, the 5:1 ratio the model card carries. head_dim 256 here is the SLIDING width; the
 * global class' 512 width and 4 heads are free-form header keys the plugin must read, not fields on
 * RadModelMeta. */
const char* k_gem4_keys[] = {
    "sliding_window",
    "global_head_dim",
    "num_global_key_value_heads",
    "rope_parameters.sliding_attention.rope_theta",
    "rope_parameters.full_attention.rope_theta",
    "rope_parameters.full_attention.partial_rotary_factor",
    "num_kv_shared_layers",
    "final_logit_softcapping",
    "full_attention_interval",
    "attention_k_eq_v",
};
const char* k_gem4_vals[] = { "1024", "512", "4", "10000", "1000000", "0.25", "0", "30", "6", "1" };

RadModelMeta gemma4_meta() {
    RadModelMeta m{};
    m.arch_id     = "gemma4";
    m.name        = "test-gemma4-31b";
    m.quant       = "bf16";
    m.n_layers    = 12;
    m.n_embd      = 5376;
    m.n_head      = 32;
    m.n_head_kv   = 16;
    m.head_dim    = 256;
    m.n_ff        = 21504;
    m.n_vocab     = 262144;
    m.n_ctx_train = 262144;
    m.rms_eps     = 1e-6f;
    m.rope_theta  = 1e6f;
    m.rope_scale  = 1.0f;
    m.n_kv        = (int)(sizeof(k_gem4_keys) / sizeof(k_gem4_keys[0]));
    m.kv_key      = k_gem4_keys;
    m.kv_val      = k_gem4_vals;
    return m;
}

/* The same twelve layers with Gemma's assistant head merged under `draft.`, the way
 * `rad-convert --draft-model` writes it: the head's own config flattened, its text config nested
 * under `draft.text_config.`. The 31B's head: width 1024, four layers (three sliding, one full),
 * the trunk's head geometry and window, its own 262144-row tied table. */
const char* k_gem4d_keys[] = {
    "sliding_window", "global_head_dim", "num_global_key_value_heads",
    "rope_parameters.sliding_attention.rope_theta", "rope_parameters.full_attention.rope_theta",
    "rope_parameters.full_attention.partial_rotary_factor", "num_kv_shared_layers",
    "final_logit_softcapping", "full_attention_interval", "attention_k_eq_v",
    "draft.architectures", "draft.backbone_hidden_size", "draft.use_ordered_embeddings",
    "draft.text_config.hidden_size", "draft.text_config.num_hidden_layers",
    "draft.text_config.layer_types", "draft.text_config.num_attention_heads",
    "draft.text_config.num_key_value_heads", "draft.text_config.num_global_key_value_heads",
    "draft.text_config.head_dim", "draft.text_config.global_head_dim",
    "draft.text_config.intermediate_size", "draft.text_config.sliding_window",
    "draft.text_config.vocab_size", "draft.text_config.rms_norm_eps",
    "draft.text_config.rope_parameters.sliding_attention.rope_theta",
    "draft.text_config.rope_parameters.full_attention.rope_theta",
    "draft.text_config.rope_parameters.full_attention.partial_rotary_factor",
};
const char* k_gem4d_vals[] = {
    "1024", "512", "4", "10000", "1000000", "0.25", "0", "30", "6", "1",
    "Gemma4AssistantForCausalLM", "5376", "0",
    "1024", "4",
    "sliding_attention sliding_attention sliding_attention full_attention", "32",
    "16", "4",
    "256", "512",
    "8192", "1024",
    "262144", "1e-06",
    "10000", "1000000", "0.25",
};

RadModelMeta gemma4_draft_meta() {
    RadModelMeta m = gemma4_meta();
    m.n_kv   = (int)(sizeof(k_gem4d_keys) / sizeof(k_gem4d_keys[0]));
    m.kv_key = k_gem4d_keys;
    m.kv_val = k_gem4d_vals;
    return m;
}

RadBuildCtx build_ctx(int rank = 0, int world = 1) {
    RadBuildCtx c{};
    c.rank       = rank;
    c.world_size = world;
    c.max_tok    = 256;
    c.max_seqs   = 8;
    c.max_ctx    = 32768;
    c.scope      = "";
    return c;
}

/* The sampled rows. A real batch carries them (RadBatch::out_ids) and the plugin branches on
 * n_out -- a chunk that finishes no sequence sets it to zero and does not touch the lm_head at
 * all -- so a fake batch that left them at zero would silently test the no-logits path. */
static const int32_t kDecodeOut[]  = { 0, 1, 2, 3 };
static const int32_t kPrefillOut[] = { 31, 63 };   /* the last token of each 32-token sequence */

RadBatch decode_batch() {
    RadBatch b{};
    b.phase       = RAD_PHASE_DECODE;
    b.n_tok       = 4;
    b.n_seq       = 4;
    b.max_q_len   = 1;
    b.max_ctx_len = 100;
    b.n_out       = 4;
    b.out_ids     = kDecodeOut;
    return b;
}

RadBatch prefill_batch() {
    RadBatch b{};
    b.phase       = RAD_PHASE_PREFILL;
    b.n_tok       = 64;
    b.n_seq       = 2;
    b.max_q_len   = 32;
    b.max_ctx_len = 32;
    b.n_out       = 2;
    b.out_ids     = kPrefillOut;
    return b;
}

/* --- small queries over the recorded graph --- */
std::vector<std::string> op_names(const RadBuilder& b) {
    std::vector<std::string> v;
    for (const auto& o : b.ops) v.push_back(o.op);
    return v;
}

const RecOp* find_op(const RadBuilder& b, const std::string& name, int nth = 0) {
    for (const auto& o : b.ops)
        if (o.op == name && nth-- == 0) return &o;
    return nullptr;
}

int count_op(const RadBuilder& b, const std::string& name) {
    int n = 0;
    for (const auto& o : b.ops) if (o.op == name) ++n;
    return n;
}

const RecParam* param(const RecOp* o, const char* key) {
    if (!o) return nullptr;
    for (const auto& p : o->p) if (p.key == key) return &p;
    return nullptr;
}

long long pint(const RecOp* o, const char* key) {
    const RecParam* p = param(o, key);
    return p ? p->ival : -12345;
}

double pflt(const RecOp* o, const char* key) {
    const RecParam* p = param(o, key);
    return p ? p->dval : -12345.0;
}

std::string pstr(const RecOp* o, const char* key) {
    const RecParam* p = param(o, key);
    return p ? p->sval : std::string("<absent>");
}

const RecWeight* find_w(const RadBuilder& b, const std::string& name) {
    for (const auto& w : b.weights) if (w.name == name) return &w;
    return nullptr;
}

const RecBuf* find_b(const RadBuilder& b, const std::string& name) {
    for (const auto& x : b.bufs) if (x.name == name) return &x;
    return nullptr;
}

const RecMap* find_map(const RadBuilder& b, const std::string& declared) {
    for (const auto& m : b.maps) if (m.declared == declared) return &m;
    return nullptr;
}
/* The gated attention layer, spelled out once so every test reads against the same list.
 *
 * The fused qk_norm_rope_gate is NOT here and is not declared: its schema takes a precomputed
 * cos/sin table as a required operand rather than a theta, and this plugin has no table to give
 * it (see rad_block_attn_gated.h). Declaring an op with parameters its schema does not have is a
 * structural error, not a miss, so such a probe fails declare outright instead of falling through
 * to the four ops it stands for. */
std::vector<std::string> attn_layer_ops(bool tp) {
    std::vector<std::string> v = { "rmsnorm", "gemm_nt", "gemm_nt", "gemm_nt" };
    v.push_back("rmsnorm"); v.push_back("rmsnorm");
    v.push_back("rope");    v.push_back("rope");
    v.push_back("attn_paged");
    v.push_back("kv_store");
    v.push_back("sigmoid");
    v.push_back("mul");
    v.push_back("gemm_nt");
    if (tp) v.push_back("all_reduce");
    v.push_back("add");
    return v;
}

std::vector<std::string> gdn_layer_ops(bool tp) {
    std::vector<std::string> v = { "rmsnorm", "gemm_nt", "gemm_nt",
                                   "gdn_conv_prep", "gdn_kkt_solve", "gdn_chunk_scan",
                                   "gdn_gated_rmsnorm",
                                   "gdn_conv_update", "gdn_recurrent_update",
                                   "gemm_nt" };
    if (tp) v.push_back("all_reduce");
    v.push_back("add");
    return v;
}

std::vector<std::string> mlp_ops(bool tp) {
    std::vector<std::string> v = { "rmsnorm", "gemm_nt", "silu_mul", "gemm_nt" };
    if (tp) v.push_back("all_reduce");
    v.push_back("add");
    return v;
}

void append(std::vector<std::string>& v, const std::vector<std::string>& t) {
    v.insert(v.end(), t.begin(), t.end());
}

/* The whole declared program for the 8-layer fixture: layers 3 and 7 are full attention. */
std::vector<std::string> program_ops(bool tp) {
    std::vector<std::string> v = { "embed_lookup" };
    /* The embedding table is VOCAB-SHARDED, so a rank gathers only the ids in its own slice and
     * zero-fills the rest; this collective sums the ranks back into x. It is the reason the
     * all_reduce count is 2 per layer PLUS ONE rather than 2 per layer. */
    if (tp) v.push_back("all_reduce");
    for (int l = 0; l < 8; ++l) {
        if ((l + 1) % 4 == 0) append(v, attn_layer_ops(tp));
        else                  append(v, gdn_layer_ops(tp));
        append(v, mlp_ops(tp));
    }
    v.push_back("rmsnorm");
    /* gather_rows before the lm_head, not after: the sampler wants one row per sequence,
     * and running the widest GEMM in the model over every token of a prefill chunk is
     * n_tok/n_seq times the work for an 8 GiB logits buffer (docs/OPS.md). */
    v.push_back("gather_rows");
    v.push_back("logits_gemm");
    return v;
}

std::string join(const std::vector<std::string>& v) {
    std::string s;
    for (size_t i = 0; i < v.size(); ++i) { if (i) s += " "; s += v[i]; }
    return s;
}

std::vector<std::string> issued_ops(const RadBuilder& b, const RadCtx& c) {
    std::vector<std::string> got;
    for (const auto& i : c.issues) {
        const RecOp* o = b.op_of(i.op);
        got.push_back(o ? o->op : "<null>");
    }
    return got;
}

}  /* namespace */

/* ==================================================================== tests */

TEST(declare_is_a_qwen35_trunk) {
    RadBuilder b;
    RadModelMeta meta = qwen35_meta();
    RadBuildCtx  ctx  = build_ctx();
    CHECK_OK(qwen35_bf16::declare(&b, &meta, &ctx));

    CHECK_EQ(join(op_names(b)), join(program_ops(/*tp=*/false)));

    /* Six gated delta net layers to two full attention ones -- the 1:3 ratio the interval sets. */
    CHECK_EQ(count_op(b, "gdn_chunk_scan"), 6);
    CHECK_EQ(count_op(b, "attn_paged"), 2);
    /* The fused gate op is not declared (see attn_layer_ops), so the two attention layers run the
     * four ops it stands for: two per-head rmsnorms and two ropes each. */
    CHECK_EQ(count_op(b, "qk_norm_rope_gate"), 0);
    CHECK_EQ(count_op(b, "rope"), 4);
    /* One MLP per layer, and the MLP is the same block on both kinds. */
    CHECK_EQ(count_op(b, "silu_mul"), 8);
}

TEST(qwen35_bf16_yarn_reaches_every_text_rotary_op) {
    RadModelMeta meta = qwen35_meta();
    std::vector<const char*> keys(meta.kv_key, meta.kv_key + meta.n_kv);
    std::vector<const char*> vals(meta.kv_val, meta.kv_val + meta.n_kv);
    keys.insert(keys.end(), {"rope_parameters.rope_type", "rope_parameters.factor",
                            "rope_parameters.original_max_position_embeddings"});
    vals.insert(vals.end(), {"yarn", "2", "262144"});
    meta.n_kv = (int)keys.size(); meta.kv_key = keys.data(); meta.kv_val = vals.data();
    RadBuildCtx ctx = build_ctx();
    RadBuilder b;
    CHECK_OK(qwen35_bf16::declare(&b, &meta, &ctx));
    int rotary = 0;
    for (const auto& op : b.ops) if (op.op == "rope") {
        ++rotary;
        int found = 0;
        for (const auto& p : op.p) {
            if (p.key == "yarn_factor") { CHECK_EQ(p.dval, 2.0); ++found; }
            if (p.key == "yarn_magnitude") { CHECK_NEAR(p.dval, 1.069314718, 1e-7); ++found; }
            if (p.key == "scale") CHECK_EQ(p.dval, 1.0);
        }
        CHECK_EQ(found, 2);
    }
    CHECK_EQ(rotary, 4);
    vals[vals.size()-2] = "nan";
    RadBuilder invalid;
    CHECK_EQ(qwen35_bf16::declare(&invalid, &meta, &ctx), RAD_E_INVAL);
}

/* THE LLAMA FAMILY READS ITS ROTARY SCALING THROUGH THE SAME READER. A Llama 3.1 checkpoint says
 * `rope_type: llama3` with a factor of 8; read as a bare factor that is a linear position divide
 * by 8 and fluent nonsense, so it is refused by name at declare. Linear stays linear and YaRN
 * reaches the rope op. */
TEST(llama_reads_its_rotary_scaling_by_type) {
    (void)&llama_fp8::step;        /* included for its declare; nothing here runs a step */
    (void)&llama_fp8::probe;
    auto declare = [](const char* type, const char* factor, RadBuilder* b) {
        const char* keys[] = {"rope_scaling.rope_type", "rope_scaling.factor",
                              "rope_scaling.original_max_position_embeddings"};
        const char* vals[] = {type, factor, "8192"};
        RadModelMeta m{};
        m.arch_id = "llama"; m.name = "test-llama"; m.quant = "fp8_e4m3";
        m.n_layers = 2; m.n_embd = 1024; m.n_head = 8; m.n_head_kv = 2; m.head_dim = 128;
        m.n_ff = 2048; m.n_vocab = 32000; m.n_ctx_train = 8192;
        m.rms_eps = 1e-5f; m.rope_theta = 5e5f; m.rope_scale = 1.0f;
        m.n_kv = type ? 3 : 0; m.kv_key = keys; m.kv_val = vals;
        RadBuildCtx c = build_ctx();
        return llama_fp8::declare(b, &m, &c);
    };
    for (const char* refused : {"llama3", "longrope", "dynamic"}) {
        RadBuilder b;
        CHECK_EQ(declare(refused, "8", &b), RAD_E_UNSUPPORTED);
    }
    {
        RadBuilder b;
        CHECK_OK(declare("linear", "2", &b));
        CHECK(count_op(b, "rope") > 0);
        for (const auto& op : b.ops) if (op.op == "rope") {
            CHECK_EQ(pflt(&op, "scale"), 2.0);
            CHECK(!param(&op, "yarn_factor"));
        }
    }
    {
        RadBuilder b;
        CHECK_OK(declare("yarn", "4", &b));
        CHECK(count_op(b, "rope") > 0);
        for (const auto& op : b.ops) if (op.op == "rope") {
            CHECK_EQ(pflt(&op, "scale"), 1.0);
            CHECK_EQ(pflt(&op, "yarn_factor"), 4.0);
        }
    }
    {
        RadBuilder b;
        CHECK_OK(declare(nullptr, "", &b));
        for (const auto& op : b.ops) if (op.op == "rope") {
            CHECK_EQ(pflt(&op, "scale"), 1.0);
            CHECK(!param(&op, "yarn_factor"));
        }
    }
}

TEST(the_alternation_puts_full_attention_at_3_and_7) {
    RadBuilder b;
    RadModelMeta meta = qwen35_meta();
    RadBuildCtx  ctx  = build_ctx();
    CHECK_OK(qwen35_bf16::declare(&b, &meta, &ctx));

    /* The weight manifest is where a layer's kind is visible from outside: a full-attention layer
     * has a q|gate projection and a linear one has an in-projection, and never both. */
    for (int l = 0; l < 8; ++l) {
        const bool full = ((l + 1) % 4 == 0);
        const std::string qg  = "blk." + std::to_string(l) + ".attn_qg.weight";
        const std::string in  = "blk." + std::to_string(l) + ".ssm_in.weight";
        CHECK_EQ(find_w(b, qg) != nullptr, full);
        CHECK_EQ(find_w(b, in) != nullptr, !full);
        /* Both kinds carry the same pre-norm name and the same feed-forward. */
        CHECK(find_w(b, "blk." + std::to_string(l) + ".attn_norm.weight") != nullptr);
        CHECK(find_w(b, "blk." + std::to_string(l) + ".ffn_gate_up.weight") != nullptr);
    }
}

TEST(attention_shapes_at_the_27b_dimensions) {
    RadBuilder b;
    RadModelMeta meta = qwen35_meta();
    RadBuildCtx  ctx  = build_ctx();
    CHECK_OK(qwen35_bf16::declare(&b, &meta, &ctx));

    /* q_dim = 24 * 256 = 6144, and the projection is TWICE that: query and gate, interleaved. */
    const RecWeight* qg = find_w(b, "blk.3.attn_qg.weight");
    CHECK(qg != nullptr);
    CHECK_EQ(qg->d.rank, 2u);
    CHECK_EQ(qg->d.shape[0], 12288);
    CHECK_EQ(qg->d.shape[1], 5120);
    CHECK_EQ(qg->d.dtype, (uint32_t)RAD_BF16);
    CHECK_EQ(qg->d.shard, RAD_SHARD_ROW);
    CHECK_EQ(qg->d.access, RAD_ACCESS_PER_TOKEN);

    /* k and v are separate projections, 4 kv heads of 256. */
    const RecWeight* kw = find_w(b, "blk.3.attn_k.weight");
    const RecWeight* vw = find_w(b, "blk.3.attn_v.weight");
    CHECK(kw != nullptr && vw != nullptr);
    CHECK_EQ(kw->d.shape[0], 1024);
    CHECK_EQ(vw->d.shape[0], 1024);
    CHECK_EQ(kw->d.shard, RAD_SHARD_ROW);

    const RecWeight* o = find_w(b, "blk.3.attn_output.weight");
    CHECK(o != nullptr);
    CHECK_EQ(o->d.shape[0], 5120);
    CHECK_EQ(o->d.shape[1], 6144);
    CHECK_EQ(o->d.shard, RAD_SHARD_COL);

    /* Per-head gains are head_dim wide and replicated: one vector shared by every head. */
    const RecWeight* qn = find_w(b, "blk.3.attn_q_norm.weight");
    CHECK(qn != nullptr);
    CHECK_EQ(qn->d.shape[0], 256);
    CHECK_EQ(qn->d.shard, RAD_SHARD_NONE);
    CHECK_EQ(qn->d.dtype, (uint32_t)RAD_F32);

    /* The interleaved projection buffer is rank 3 -- [tokens, heads, 2*head_dim] -- because that
     * is what makes the query and the gate addressable as column slices. */
    const RecBuf* qgb = find_b(b, "attn_qg");
    CHECK(qgb != nullptr);
    CHECK_EQ(qgb->d.rank, 3u);
    CHECK_EQ(qgb->d.shape[0], 256);
    CHECK_EQ(qgb->d.shape[1], 24);
    CHECK_EQ(qgb->d.shape[2], 512);

    /* The fused qk_norm_rope_gate is NOT declared, and asserting its absence is the point:
     * its schema in libr4d takes a precomputed cos/sin table rather than theta, and this
     * plugin has no table to give it. Declaring it anyway is a structural error that fails
     * declare, not a miss that falls through -- so it stays undeclared until something builds
     * the table. The four ops it stands for carry the same numbers. */
    CHECK(find_op(b, "qk_norm_rope_gate") == nullptr);

    const RecOp* qn2 = find_op(b, "rope");
    CHECK(qn2 != nullptr);
    if (qn2) {
        CHECK_EQ(pint(qn2, "head_dim"), 256);
        CHECK_EQ(pint(qn2, "rotary_dim"), 64);   /* partial_rotary_factor 0.25 of 256 */
        CHECK_EQ(pstr(qn2, "mode"), std::string("mrope"));
        CHECK_NEAR(pflt(qn2, "theta"), 1e7, 1.0);
    }
    const RecOp* at = find_op(b, "attn_paged");
    CHECK_EQ(pint(at, "head_dim"), 256);
    CHECK_EQ(pint(at, "gqa"), 6);
    CHECK_EQ(pint(at, "causal"), 1);
    CHECK_EQ(pint(at, "window"), 0);
    /* block_size IS declared here, deliberately. It is RAD_DERIVED -- a value the kernel supplies
     * -- and every libr4d attention row carries C_EQ("block_size", 16), so declaring 16 changes no
     * resolution on the accelerated path. But derived only works when something derives it: a
     * geometry no accelerated row serves (head_dim 256 at gqa 4, say, where libr4d has 256/6 and
     * 128/4) resolves attn_paged to libref, which serves any block size and therefore names none,
     * and the KV group cannot be sized at all. The block size is a property of the CACHE the model
     * is asking for, so the model is where it belongs. */
    CHECK_EQ(pint(at, "block_size"), 16);

    /* ...and it reaches kv_store, which does need it as a parameter. */
    const RecOp* ks = find_op(b, "kv_store");
    CHECK_EQ(pint(ks, "block_size"), 16);
    CHECK_EQ(pint(ks, "n_head_kv"), 4);

    /* The gate is a per-head sigmoid over head_dim and an elementwise multiply over the whole
     * attention output: `out = attn * sigmoid(gate)`. */
    const RecOp* sg = find_op(b, "sigmoid");
    CHECK_EQ(pint(sg, "n"), 256);
    CHECK_EQ(param(sg, "M")->ihi, 256LL * 24);
    const RecOp* mu = find_op(b, "mul");
    CHECK_EQ(pint(mu, "n"), 6144);
}

TEST(gdn_shapes_and_both_paths) {
    RadBuilder b;
    RadModelMeta meta = qwen35_meta();
    RadBuildCtx  ctx  = build_ctx();
    CHECK_OK(qwen35_bf16::declare(&b, &meta, &ctx));

    /* conv_dim = 2*16*128 + 48*128 = 10240, and the projection row carries one `a` and one `b`
     * per value head after it: 10240 + 96 = 10336. That fusion is why gdn_conv_prep can read the
     * decay and beta inputs out of `x`. */
    const RecWeight* in = find_w(b, "blk.0.ssm_in.weight");
    CHECK(in != nullptr);
    CHECK_EQ(in->d.shape[0], 10336);
    CHECK_EQ(in->d.shape[1], 5120);
    CHECK_EQ(in->d.shard, RAD_SHARD_ROW);

    const RecWeight* z = find_w(b, "blk.0.ssm_z.weight");
    CHECK(z != nullptr);
    CHECK_EQ(z->d.shape[0], 6144);            /* 48 value heads of 128 */

    const RecWeight* cv = find_w(b, "blk.0.ssm_conv1d.weight");
    CHECK(cv != nullptr);
    CHECK_EQ(cv->d.rank, 2u);
    CHECK_EQ(cv->d.shape[0], 10240);          /* depthwise: one filter per convolved channel */
    CHECK_EQ(cv->d.shape[1], 4);
    CHECK_EQ(cv->d.shard, RAD_SHARD_ROW);
    /* BF16, and asserted because nothing else states it. libr4d's conv takes this pointer as
     * `const unsigned short*` and reads it through bf2f, so an f32 plane feeds it two bf16
     * elements out of every float -- on every gated-delta-net layer, on the device path only,
     * while libref stays correct because it reads the operand's own dtype. */
    CHECK_EQ(cv->d.dtype, (uint32_t)RAD_BF16);
    /* Qwen3.5's conv1d has no bias, so none is declared -- the operand is passed absent rather
     * than as a zero vector nobody loads. */
    CHECK(find_w(b, "blk.0.ssm_conv1d.bias") == nullptr);

    /* The decay weight is named for its convention: it is a LOG and the kernels take exp(). */
    const RecWeight* al = find_w(b, "blk.0.ssm_a_log");
    CHECK(al != nullptr);
    CHECK_EQ(al->d.shape[0], 48);
    CHECK_EQ(al->d.dtype, (uint32_t)RAD_F32);
    CHECK(find_w(b, "blk.0.ssm_a") == nullptr);

    const RecWeight* on = find_w(b, "blk.0.ssm_norm.weight");
    CHECK(on != nullptr);
    CHECK_EQ(on->d.shape[0], 128);            /* over head_v, shared by every head */
    CHECK_EQ(on->d.shard, RAD_SHARD_NONE);

    const RecWeight* ow = find_w(b, "blk.0.ssm_out.weight");
    CHECK(ow != nullptr);
    CHECK_EQ(ow->d.shape[0], 5120);
    CHECK_EQ(ow->d.shape[1], 6144);
    CHECK_EQ(ow->d.shard, RAD_SHARD_COL);

    /* Both paths are declared. A branch on phase is not a branch on quant: both sequences are in
     * the graph dump and both are resolved at declare. */
    CHECK_EQ(count_op(b, "gdn_conv_prep"), 6);
    CHECK_EQ(count_op(b, "gdn_kkt_solve"), 6);
    CHECK_EQ(count_op(b, "gdn_chunk_scan"), 6);
    CHECK_EQ(count_op(b, "gdn_gated_rmsnorm"), 6);
    CHECK_EQ(count_op(b, "gdn_conv_update"), 6);
    CHECK_EQ(count_op(b, "gdn_recurrent_update"), 6);

    const RecOp* cp = find_op(b, "gdn_conv_prep");
    CHECK_EQ(pint(cp, "head_k"), 128);
    CHECK_EQ(pint(cp, "head_v"), 128);
    CHECK_EQ(pint(cp, "conv_width"), 4);
    CHECK_EQ(pint(cp, "chunk"), 64);
    CHECK_EQ(param(cp, "M")->kind, RAD_P_RANGE);
    /* The conv weight and the two per-head vectors are its weight operands; no bias. */
    CHECK_EQ((int)cp->w.size(), 3);

    /* chunk is RAD_DERIVED on the two ops that tile on it -- it belongs to the kernel. */
    CHECK(param(find_op(b, "gdn_kkt_solve"), "chunk") == nullptr);
    CHECK(param(find_op(b, "gdn_chunk_scan"), "chunk") == nullptr);

    /* The recurrent path is ranged on q_len, because a speculative verify carries n_spec+1 rows
     * per sequence, and it states n_head_v: 48 value heads against 16 key heads is the geometry
     * where guessing from a flattened view gives a plausible wrong answer. */
    const RecOp* ru = find_op(b, "gdn_recurrent_update");
    CHECK_EQ(param(ru, "q_len")->kind, RAD_P_RANGE);
    CHECK_EQ(pint(ru, "n_head_v"), 48);
    CHECK_EQ(pstr(ru, "act"), std::string("silu"));
    CHECK_EQ(pint(find_op(b, "gdn_conv_update"), "conv_width"), 4);

    /* q and k carry 16 heads and v carries 48: the 3:1 sharing is in the buffer shapes. */
    const RecBuf* gq = find_b(b, "gdn_q");
    const RecBuf* gv = find_b(b, "gdn_v");
    CHECK(gq != nullptr && gv != nullptr);
    CHECK_EQ(gq->d.shape[1], 16);
    CHECK_EQ(gq->d.shape[2], 128);
    CHECK_EQ(gv->d.shape[1], 48);
    CHECK_EQ(gv->d.shape[2], 128);
    /* The decay and beta are f32: the gate is a cumulative sum whose span reaches hundreds of nats,
     * and every decay factor is an exponent of it.
     *
     * THE CHUNK INVERSE IS BF16, and that is not a relaxation. gdn_kkt_solve writes this plane as
     * `unsigned short*` and gdn_chunk_scan reads it back the same way -- both libr4d rows say so
     * in their own dtype line -- so declaring it f32 sizes it at twice the bytes and makes the two
     * kernels disagree about every element of it. libref reads each operand through its own dtype
     * and stays correct either way, so the host path does not show it; the r4d shim refuses a
     * dtype the kernel would silently reinterpret. */
    CHECK_EQ(find_b(b, "gdn_g")->d.dtype, (uint32_t)RAD_F32);
    CHECK_EQ(find_b(b, "gdn_beta")->d.dtype, (uint32_t)RAD_F32);
    CHECK_EQ(find_b(b, "gdn_kkt")->d.dtype, (uint32_t)RAD_BF16);
    CHECK_EQ(find_b(b, "gdn_kkt")->d.shape[2], 64);
}

TEST(three_kv_groups_with_every_layer_bound) {
    RadBuilder b;
    RadModelMeta meta = qwen35_meta();
    RadBuildCtx  ctx  = build_ctx();
    CHECK_OK(qwen35_bf16::declare(&b, &meta, &ctx));

    CHECK_EQ((int)b.kv_groups.size(), 3);
    CHECK_EQ(b.kv_groups[0].name, std::string("kv_attn"));
    CHECK_EQ(b.kv_groups[1].name, std::string("kv_gdn_state"));
    CHECK_EQ(b.kv_groups[2].name, std::string("kv_gdn_conv"));

    const RadKVGroupDecl& f = b.kv_groups[0].d;
    CHECK_EQ(f.kind, RAD_KV_FULL);
    CHECK_EQ(f.n_head_kv, 4);
    CHECK_EQ(f.head_dim, 256);
    CHECK_EQ(f.dtype, (uint32_t)RAD_BF16);

    /* 48 heads of 128x128, fp32: 3 MiB a layer and 144 MiB across the 48 linear layers of the
     * real model, per sequence. It is fp32 because that is the state width libr4d has a kernel
     * for. */
    const RadKVGroupDecl& s = b.kv_groups[1].d;
    CHECK_EQ(s.kind, RAD_KV_LINEAR);
    CHECK_EQ(s.n_head_kv, 48);
    CHECK_EQ(s.state_dim[0], 128);
    CHECK_EQ(s.state_dim[1], 128);
    CHECK_EQ(s.dtype, (uint32_t)RAD_F32);

    /* The conv window is counted in HEADS -- 2*16 + 48 of width 128 is the 10240-channel row --
     * so the channel split never straddles a q/k/v boundary at any tensor-parallel width. */
    const RadKVGroupDecl& c = b.kv_groups[2].d;
    CHECK_EQ(c.kind, RAD_KV_CONV);
    CHECK_EQ(c.n_head_kv, 80);
    CHECK_EQ(c.head_dim, 128);
    CHECK_EQ(c.conv_width, 4);

    /* Every layer is bound to the group it owns state in, and a linear layer owns two. A group
     * with no bound layers is a declare error, because the page size would otherwise be a guess. */
    std::map<rad_kvgroup, std::set<int>> bound;
    for (const auto& p : b.binds) bound[p.second].insert(p.first);
    CHECK_EQ((int)bound[1].size(), 2);          /* full attention: layers 3 and 7 */
    CHECK_EQ((int)bound[2].size(), 6);
    CHECK_EQ((int)bound[3].size(), 6);
    CHECK(bound[1].count(3) && bound[1].count(7));
    CHECK(bound[2].count(0) && bound[2].count(6));
    CHECK(bound[2] == bound[3]);                /* the two GDN groups cover the same layers */
    for (int l = 0; l < 8; ++l)
        CHECK_EQ(bound[1].count(l) + bound[2].count(l), (size_t)1);
}

TEST(the_name_map_owns_both_sides) {
    RadBuilder b;
    RadModelMeta meta = qwen35_meta();
    RadBuildCtx  ctx  = build_ctx();
    CHECK_OK(qwen35_bf16::declare(&b, &meta, &ctx));

    /* The interleaved query-and-gate projection is ONE checkpoint tensor and one declared weight:
     * there is nothing to fuse and nothing to split. */
    const RecMap* qg = find_map(b, "blk.3.attn_qg.weight");
    CHECK(qg != nullptr);
    CHECK_EQ(qg->mode, RAD_MAP_COPY);
    CHECK_EQ((int)qg->src.size(), 1);
    CHECK_EQ(qg->src[0],
             std::string("model.language_model.layers.3.self_attn.q_proj.weight"));

    /* The GDN in-projection IS a convert-time fusion: qkv, a and b in the row order
     * gdn_conv_prep reads. */
    const RecMap* in = find_map(b, "blk.0.ssm_in.weight");
    CHECK(in != nullptr);
    CHECK_EQ(in->mode, RAD_MAP_CONCAT);
    CHECK_EQ((int)in->src.size(), 3);
    CHECK_EQ(in->src[0],
             std::string("model.language_model.layers.0.linear_attn.in_proj_qkv.weight"));
    CHECK_EQ(in->src[1],
             std::string("model.language_model.layers.0.linear_attn.in_proj_a.weight"));
    CHECK_EQ(in->src[2],
             std::string("model.language_model.layers.0.linear_attn.in_proj_b.weight"));
    CHECK_EQ(in->concat_dim, 0);

    /* A_log is mapped straight through from the tensor that is a log. */
    const RecMap* al = find_map(b, "blk.0.ssm_a_log");
    CHECK(al != nullptr);
    CHECK_EQ(al->src[0], std::string("model.language_model.layers.0.linear_attn.A_log"));

    /* gate and up are one weight and one GEMM. */
    const RecMap* gu = find_map(b, "blk.1.ffn_gate_up.weight");
    CHECK(gu != nullptr);
    CHECK_EQ(gu->mode, RAD_MAP_CONCAT);
    CHECK_EQ((int)gu->src.size(), 2);
    CHECK_EQ(gu->src[0], std::string("model.language_model.layers.1.mlp.gate_proj.weight"));
    CHECK_EQ(gu->src[1], std::string("model.language_model.layers.1.mlp.up_proj.weight"));

    /* The feed-forward's norm is the POST-ATTENTION norm, not a second copy of the input one. */
    const RecMap* fn = find_map(b, "blk.1.ffn_norm.weight");
    CHECK(fn != nullptr);
    CHECK_EQ(fn->src[0],
             std::string("model.language_model.layers.1.post_attention_layernorm.weight"));

    /* This model does not tie its lm_head; the second source is for the members that do. */
    const RecMap* lm = find_map(b, "output.weight");
    CHECK(lm != nullptr);
    CHECK_EQ(lm->mode, RAD_MAP_COPY);
    CHECK_EQ((int)lm->src.size(), 2);
    CHECK_EQ(lm->src[0], std::string("lm_head.weight"));
    CHECK_EQ(lm->src[1], std::string("model.language_model.embed_tokens.weight"));

    /* Every declared weight has a map entry: rad-convert has to be able to fill all of them. */
    for (const auto& w : b.weights)
        CHECK(find_map(b, w.name) != nullptr);
}

TEST(every_op_declares_the_buffers_it_touches) {
    RadBuilder b;
    RadModelMeta meta = qwen35_meta();
    RadBuildCtx  ctx  = build_ctx();
    CHECK_OK(qwen35_bf16::declare(&b, &meta, &ctx));

    /* Without a declared use a transient has no liveness and the planner must assume it live for
     * the whole program -- sound, and as wasteful as it sounds. A GDN layer has eleven
     * intermediates, so this is where an arena is won or lost. */
    for (const auto& o : b.ops)
        if (o.resolved) CHECK(o.uses_declared);

    const RecOp* cp = find_op(b, "gdn_conv_prep");
    CHECK_EQ((int)cp->reads.size(), 1);      /* the fused projection row */
    CHECK_EQ((int)cp->writes.size(), 5);     /* q, k, v, g, beta */

    /* kv_store writes the group's pool, which is not a declared buffer, so its write set is empty
     * and its read set is the two projections it stores. That is a declaration, not an omission. */
    const RecOp* ks = find_op(b, "kv_store");
    CHECK_EQ((int)ks->reads.size(), 2);
    CHECK_EQ((int)ks->writes.size(), 0);

    /* The residual add reads the stream and the block output and writes the stream. */
    const RecOp* ad = find_op(b, "add");
    CHECK_EQ((int)ad->reads.size(), 2);
    CHECK_EQ((int)ad->writes.size(), 1);
    CHECK_EQ(ad->writes[0], ad->reads[0]);
}

/* The gated attention layer runs the four ops the undeclared fused op stands for. Since the plugin
 * does not declare qk_norm_rope_gate at all, the unfused sequence is simply what a gated layer is,
 * and no refusal in the fake hierarchy is needed to reach it. */
TEST(the_gated_attention_layer_runs_the_unfused_sequence) {
    RadBuilder b;
    RadModelMeta meta = qwen35_meta();
    RadBuildCtx  ctx  = build_ctx();
    CHECK_OK(qwen35_bf16::declare(&b, &meta, &ctx));

    CHECK_EQ(join(op_names(b)), join(program_ops(/*tp=*/false)));

    /* The per-head norms are rmsnorm over head_dim, with M ranged over tokens x heads. The q
     * one reads the strided view of the interleaved projection and writes the contiguous q
     * buffer, so it de-interleaves and normalises in one pass. */
    const RecOp* an = nullptr;      /* the first attention layer's q norm */
    for (size_t i = 0; i + 1 < b.ops.size(); ++i)
        if (b.ops[i].op == "rope") { an = &b.ops[i - 2]; break; }
    CHECK(an != nullptr);
    if (!an) return;
    CHECK_EQ(an->op, std::string("rmsnorm"));
    CHECK_EQ(pint(an, "n"), 256);
    CHECK_EQ(param(an, "M")->ihi, 256LL * 24);
    CHECK_EQ((an + 1)->op, std::string("rmsnorm"));
    CHECK_EQ(param(an + 1, "M")->ihi, 256LL * 4);

    const RecOp* rq = an + 2;
    CHECK_EQ(rq->op, std::string("rope"));
    CHECK_EQ(pint(rq, "head_dim"), 256);
    CHECK_EQ(pint(rq, "n_head"), 24);
    CHECK_EQ(pint(rq, "n_head_kv"), 0);      /* a q-only row: no k heads and no v heads */
    CHECK_EQ(pint(rq, "rotary_dim"), 64);
    CHECK_EQ(pstr(rq, "mode"), std::string("mrope"));
    CHECK_NEAR(pflt(rq, "theta"), 1e7, 1.0);

    const RecOp* rk = an + 3;
    CHECK_EQ(rk->op, std::string("rope"));
    CHECK_EQ(pint(rk, "n_head"), 4);         /* the k row, which has 4 heads */
    CHECK_EQ(pint(rk, "n_head_kv"), 0);

    /* And the step issues them: four ops in place of the one fused op, twice -- once per
     * full-attention layer. */
    RadCtx c; c.b = &b; c.rank = 0; c.world = 1;
    RadBatch batch = decode_batch();
    c.batch = &batch;
    qwen35_bf16::step(&c, &batch);
    int n_rope = 0;
    for (const auto& i : c.issues)
        if (b.op_of(i.op) && b.op_of(i.op)->op == "rope") ++n_rope;
    CHECK_EQ(n_rope, 4);                     /* two per attention layer, two layers */

    /* The sigmoid reads the INTERLEAVED projection: a column slice at head_dim, width head_dim, of
     * the buffer whose declared width is the pitch. */
    for (const auto& i : c.issues) {
        const RecOp* o = b.op_of(i.op);
        if (!o || o->op != "sigmoid") continue;
        CHECK_EQ(i.opd[0].kind, (uint8_t)RAD_OPK_BUF);
        CHECK_EQ(i.opd[0].offset, 256);      /* the gate half of the head's pair */
        CHECK_EQ(i.opd[0].cols, 256);
        CHECK_EQ(i.opd[0].rows, batch.n_tok);
    }
}

TEST(tensor_parallel_divides_dimensions_and_places_the_collectives) {
    RadBuilder b0, b1;
    RadModelMeta meta = qwen35_meta();
    RadBuildCtx  c0 = build_ctx(0, 2), c1 = build_ctx(1, 2);
    CHECK_OK(qwen35_bf16::declare(&b0, &meta, &c0));
    CHECK_OK(qwen35_bf16::declare(&b1, &meta, &c1));

    /* Declare runs once per rank and the plugin declares ALREADY DIVIDED dimensions. */
    const RecWeight* qg = find_w(b0, "blk.3.attn_qg.weight");
    CHECK_EQ(qg->d.shape[0], 6144);           /* 12 heads x 256 x 2 */
    CHECK_EQ(qg->d.shape[1], 5120);           /* the residual stream is not sharded */
    CHECK_EQ(find_w(b0, "blk.3.attn_k.weight")->d.shape[0], 512);      /* 2 kv heads */
    const RecWeight* o = find_w(b0, "blk.3.attn_output.weight");
    CHECK_EQ(o->d.shape[0], 5120);
    CHECK_EQ(o->d.shape[1], 3072);
    CHECK_EQ(o->d.shard, RAD_SHARD_COL);

    /* The GDN row halves by HEAD: 8 key heads and 24 value heads, so 2*8*128 + 24*128 = 5120
     * convolved channels and 48 more for a and b. */
    const RecWeight* in = find_w(b0, "blk.0.ssm_in.weight");
    CHECK_EQ(in->d.shape[0], 5168);
    CHECK_EQ(find_w(b0, "blk.0.ssm_z.weight")->d.shape[0], 3072);
    CHECK_EQ(find_w(b0, "blk.0.ssm_conv1d.weight")->d.shape[0], 5120);
    CHECK_EQ(find_w(b0, "blk.0.ssm_a_log")->d.shape[0], 24);
    CHECK_EQ(find_w(b0, "blk.0.ssm_out.weight")->d.shape[1], 3072);
    /* The gain vectors are per-head-width and stay whole. */
    CHECK_EQ(find_w(b0, "blk.0.ssm_norm.weight")->d.shape[0], 128);
    CHECK_EQ(find_w(b0, "blk.3.attn_q_norm.weight")->d.shape[0], 256);

    const RecWeight* gu = find_w(b0, "blk.0.ffn_gate_up.weight");
    CHECK_EQ(gu->d.shape[0], 17408);          /* 2 * (17408 / 2) */
    CHECK_EQ(find_w(b0, "blk.0.ffn_down.weight")->d.shape[1], 8704);

    /* gqa is rank-invariant, and so is the head width. */
    CHECK_EQ(pint(find_op(b0, "attn_paged"), "gqa"), 6);
    CHECK_EQ(pint(find_op(b0, "gdn_conv_prep"), "head_k"), 128);
    CHECK_EQ(pint(find_op(b0, "gdn_recurrent_update"), "n_head_v"), 24);

    /* The KV groups halve with the heads they hold. */
    CHECK_EQ(b0.kv_groups[0].d.n_head_kv, 2);
    CHECK_EQ(b0.kv_groups[1].d.n_head_kv, 24);
    CHECK_EQ(b0.kv_groups[2].d.n_head_kv, 40);   /* 2*8 + 24 */

    /* Two collectives per layer -- one for the block's column-parallel projection, one for the
     * feed-forward's -- plus ONE for the vocab-sharded embedding, and nowhere else. */
    CHECK_EQ(count_op(b0, "all_reduce"), 17);
    CHECK_EQ(join(op_names(b0)), join(program_ops(/*tp=*/true)));

    const RecOp* ar = find_op(b0, "all_reduce");
    CHECK_EQ(pint(ar, "world_size"), 2);
    CHECK_EQ(pint(ar, "exact"), 1);           /* a caller that does not say gets no kernel */
    CHECK_EQ(param(ar, "numel")->kind, RAD_P_RANGE);
    CHECK_EQ(param(ar, "numel")->ihi, 256LL * 5120);

    /* THE VOCABULARY IS SPLIT and the split is RAGGED BY CONSTRUCTION: ceil(total/world) rows on
     * every rank but the last, which takes what is left. 248320 happens to divide by two, so this
     * asserts the sum and the shard rather than a number that would still hold if the rule were
     * "floor" -- the case that matters is a vocabulary that does not divide, and the rule has to
     * be the one core/engine.cpp restates and checks. */
    const RecWeight* lm0 = find_w(b0, "output.weight");
    const RecWeight* lm1 = find_w(b1, "output.weight");
    CHECK_EQ(lm0->d.shape[0] + lm1->d.shape[0], 248320);
    CHECK_EQ(lm0->d.shape[0], (248320 + 1) / 2);
    CHECK_EQ(lm0->d.shard, RAD_SHARD_ROW);
    CHECK_EQ(lm1->d.shard, RAD_SHARD_ROW);
    CHECK_EQ(pint(find_op(b0, "logits_gemm"), "n_vocab"), lm0->d.shape[0]);
    /* The DRAFT head is the exception and stays whole on both ranks: its argmax is a row_topk
     * over one rank's plane and never passes through the sampler's merge, so a sharded plane
     * would have each rank propose only tokens from its own half. */
    if (const RecWeight* dh = find_w(b0, "mtp.draft_head.weight")) {
        CHECK_EQ(dh->d.shape[0], 248320);
        CHECK_EQ(dh->d.shard, RAD_SHARD_NONE);
    }
    /* THE EMBEDDING IS SHARDED TOO, and it is the same ragged split as the lm_head. Left whole it
     * is gigabytes of replicated bf16 on every card; embed_lookup carries a vocab_offset so both
     * ends of one vocabulary split the same way, and THAT is what is asserted: the two shards sum
     * to the whole and each rank's embed_lookup is told where its slice begins. */
    const RecWeight* te0 = find_w(b0, "token_embd.weight");
    const RecWeight* te1 = find_w(b1, "token_embd.weight");
    CHECK_EQ(te0->d.shape[0] + te1->d.shape[0], 248320);
    CHECK_EQ(te0->d.shape[0], (248320 + 1) / 2);
    CHECK_EQ(te0->d.shard, RAD_SHARD_ROW);
    CHECK_EQ(te1->d.shard, RAD_SHARD_ROW);
    CHECK_EQ(te0->d.access, RAD_ACCESS_VOCAB);
    CHECK_EQ(pint(find_op(b0, "embed_lookup"), "n_vocab"), te0->d.shape[0]);
    CHECK_EQ(pint(find_op(b0, "embed_lookup"), "vocab_offset"), 0);
    CHECK_EQ(pint(find_op(b1, "embed_lookup"), "vocab_offset"), te0->d.shape[0]);

    /* A rank count that does not divide the heads is refused, not rounded. */
    RadBuilder b5;
    RadBuildCtx c5 = build_ctx(0, 5);
    CHECK_EQ(qwen35_bf16::declare(&b5, &meta, &c5), RAD_E_INVAL);

    /* And with one rank there are no collectives at all. */
    RadBuilder bs;
    RadBuildCtx cs = build_ctx(0, 1);
    CHECK_OK(qwen35_bf16::declare(&bs, &meta, &cs));
    CHECK_EQ(count_op(bs, "all_reduce"), 0);
}

TEST(a_decode_step_issues_both_layer_types_in_order) {
    RadBuilder b;
    RadModelMeta meta = qwen35_meta();
    RadBuildCtx  ctx  = build_ctx();
    CHECK_OK(qwen35_bf16::declare(&b, &meta, &ctx));

    RadCtx c; c.b = &b; c.rank = 0; c.world = 1;
    RadBatch batch = decode_batch();
    c.batch = &batch;
    qwen35_bf16::step(&c, &batch);

    std::vector<std::string> want = { "embed_lookup" };
    for (int l = 0; l < 8; ++l) {
        if ((l + 1) % 4 == 0) {
            /* Issue order differs from declare order at exactly one place: kv_store writes the
             * cache before attn_paged reads it. */
            const char* seq[] = { "rmsnorm", "gemm_nt", "gemm_nt", "gemm_nt",
                                  "rmsnorm", "rmsnorm", "rope", "rope",
                                  "kv_store", "attn_paged",
                                  "sigmoid", "mul", "gemm_nt", "add" };
            for (const char* s : seq) want.push_back(s);
        } else {
            /* Decode takes the recurrent path, which folds the gated norm. */
            const char* seq[] = { "rmsnorm", "gemm_nt", "gemm_nt",
                                  "gdn_conv_update", "gdn_recurrent_update", "gemm_nt", "add" };
            for (const char* s : seq) want.push_back(s);
        }
        for (const char* s : { "rmsnorm", "gemm_nt", "silu_mul", "gemm_nt", "add" })
            want.push_back(s);
    }
    want.push_back("rmsnorm");
    want.push_back("gather_rows");
    want.push_back("logits_gemm");
    CHECK_EQ(join(issued_ops(b, c)), join(want));

    /* The ranged value: RAD_N_BATCH for token-count-ranged ops, the actual query length for the
     * two ops whose band is q_len, an explicit row count where the rows are tokens x heads, and
     * n_out for the two vocabulary ops -- their band is the number of SAMPLED rows, which is not
     * n_tok and in a prefill chunk is not even close to it. */
    for (const auto& i : c.issues) {
        const RecOp* o = b.op_of(i.op);
        if (!o) continue;
        if (o->op == "attn_paged" || o->op == "gdn_conv_update" ||
            o->op == "gdn_recurrent_update")
            CHECK_EQ(i.n, (int64_t)batch.max_q_len);
        else if (o->op == "sigmoid")
            CHECK_EQ(i.n, batch.n_tok * 24);
        else if (o->op == "rmsnorm")
            /* Three kinds of rmsnorm in one model and they do NOT share a row count: a
             * layer pre-norm is ranged over tokens (RAD_N_BATCH), while the unfused
             * per-head q and k norms run at tokens x n_head and tokens x n_head_kv. */
            CHECK(i.n == RAD_N_BATCH || i.n == batch.n_tok * 24 || i.n == batch.n_tok * 4);
        else if (o->op == "gather_rows" || o->op == "logits_gemm")
            CHECK_EQ(i.n, batch.n_out);
        else
            CHECK_EQ(i.n, RAD_N_BATCH);
    }

    /* Every operand is a declared handle or a batch pointer -- nothing invented at issue -- and
     * every buffer operand carries the STEP's row count, not the buffer's declared extent. A
     * kernel reads its extents off the operands, so an un-narrowed operand is a one-row decode
     * computed over the whole arena. */
    for (const auto& i : c.issues)
        for (const auto& od : i.opd) {
            if (od.kind == RAD_OPK_BUF) {
                CHECK(od.handle >= 1 && od.handle <= b.bufs.size());
                CHECK_EQ(od.rows, batch.n_tok);
            }
            if (od.kind == RAD_OPK_WEIGHT) CHECK(od.handle >= 1 && od.handle <= b.weights.size());
        }
}

TEST(a_prefill_step_takes_the_chunked_gdn_path) {
    RadBuilder b;
    RadModelMeta meta = qwen35_meta();
    RadBuildCtx  ctx  = build_ctx();
    CHECK_OK(qwen35_bf16::declare(&b, &meta, &ctx));

    RadCtx c; c.b = &b; c.rank = 0; c.world = 1;
    RadBatch batch = prefill_batch();
    c.batch = &batch;
    qwen35_bf16::step(&c, &batch);

    std::vector<std::string> got = issued_ops(b, c);
    int n_prep = 0, n_scan = 0, n_recur = 0, n_gnorm = 0;
    for (const auto& s : got) {
        if (s == "gdn_conv_prep")        ++n_prep;
        if (s == "gdn_chunk_scan")       ++n_scan;
        if (s == "gdn_recurrent_update") ++n_recur;
        if (s == "gdn_gated_rmsnorm")    ++n_gnorm;
    }
    CHECK_EQ(n_prep, 6);
    CHECK_EQ(n_scan, 6);
    CHECK_EQ(n_gnorm, 6);
    CHECK_EQ(n_recur, 0);      /* the recurrent path is declared but not issued here */

    /* The decay and beta inputs are the last 2*n_head_v columns of the projection row. The
     * chunked path reads them inside gdn_conv_prep; the recurrent path takes them as strided
     * views, which is what the fused in-projection buys. */
    const RecOp* cp = nullptr;
    for (const auto& i : c.issues) {
        const RecOp* o = b.op_of(i.op);
        if (o && o->op == "gdn_conv_prep") {
            cp = o;
            /* Sixteen operands, inputs before outputs (docs/OPS.md, "The authoritative schemas").
             * `a` and `b_gate` are the same strided views the recurrent path takes, and they are
             * passed even though the schema marks them optional: libr4d dereferences them and
             * `cache_idx` unconditionally, so omitting them drops the layer to libref
             * without saying so. */
            CHECK_EQ((int)i.opd.size(), 16);
            CHECK_EQ(i.opd[2].kind, (uint8_t)RAD_OPK_NONE);   /* no conv bias on this model */
            CHECK_EQ(i.opd[5].kind, (uint8_t)RAD_OPK_KV);     /* the conv state */
            CHECK_EQ(i.opd[6].rows, batch.n_seq + 1);         /* cu_seqlens */
            CHECK_EQ(i.opd[7].offset, 10240);                 /* a */
            CHECK_EQ(i.opd[7].cols, 48);
            CHECK_EQ(i.opd[8].offset, 10288);                 /* b_gate */
            CHECK_EQ(i.opd[10].rows, batch.n_seq);            /* has_init == ctx_lens */
            break;
        }
    }
    CHECK(cp != nullptr);

    /* The scan reads and writes the recurrent state group, as h0 and ht. */
    for (const auto& i : c.issues) {
        const RecOp* o = b.op_of(i.op);
        if (o && o->op == "gdn_chunk_scan") {
            /* Eleven: the state index follows the two KV operands, and it is what makes the scan
             * write the slot the manager gave the sequence rather than the row it occupies in
             * this batch. */
            CHECK_EQ((int)i.opd.size(), 11);
            CHECK_EQ(i.opd[6].kind, (uint8_t)RAD_OPK_KV);
            CHECK_EQ(i.opd[9].kind, (uint8_t)RAD_OPK_KV);
            CHECK_EQ(i.opd[10].rows, batch.n_seq);
            break;
        }
    }
}

TEST(the_recurrent_path_slices_a_and_b_out_of_the_projection_row) {
    RadBuilder b;
    RadModelMeta meta = qwen35_meta();
    RadBuildCtx  ctx  = build_ctx();
    CHECK_OK(qwen35_bf16::declare(&b, &meta, &ctx));

    RadCtx c; c.b = &b; c.rank = 0; c.world = 1;
    RadBatch batch = decode_batch();
    c.batch = &batch;
    qwen35_bf16::step(&c, &batch);

    bool seen = false;
    for (const auto& i : c.issues) {
        const RecOp* o = b.op_of(i.op);
        if (!o || o->op != "gdn_recurrent_update") continue;
        seen = true;
        /* SIXTEEN, which is what both kernel registries declare for gdn_recurrent_update, and the
         * count core/runtime/issue.cpp demands exactly. The number has to come from the SCHEMA and
         * not from the code under test: this harness stubs rad_issue, so it records the operand
         * list instead of checking it, and an assertion that pins whatever the plugin emitted
         * would certify a miscount rather than catch it. The last two are the folded
         * out-projection quantiser, which the bf16 block does not want -- and an absent optional
         * operand is a NULL OPERAND, not a shorter list, because operands are positional. That
         * is the rule worth pinning here, so the tail is checked rather than just counted. */
        CHECK_EQ((int)i.opd.size(), 16);
        CHECK_EQ(i.opd[14].kind, (uint8_t)RAD_OPK_NONE);
        CHECK_EQ(i.opd[15].kind, (uint8_t)RAD_OPK_NONE);
        CHECK_EQ(i.opd[3].offset, 10240);      /* a: the first column after the conv row */
        CHECK_EQ(i.opd[3].cols, 48);
        CHECK_EQ(i.opd[4].offset, 10288);      /* b: one per value head after a */
        CHECK_EQ(i.opd[4].cols, 48);
        CHECK_EQ(i.opd[7].kind, (uint8_t)RAD_OPK_KV);
        break;
    }
    CHECK(seen);
}

TEST(what_the_plugin_refuses) {
    RadModelMeta meta = qwen35_meta();

    /* A drafter would need a second set of per-rank handles and a second name-map namespace.
     * Nothing unimplemented returns success (spec §17). */
    RadBuilder bd;
    RadBuildCtx cd = build_ctx();
    cd.is_draft = 1;
    CHECK_EQ(qwen35_bf16::declare(&bd, &meta, &cd), RAD_E_UNSUPPORTED);

    /* A routed checkpoint is a different graph, not a flag on this one. */
    RadBuilder bm;
    RadModelMeta moe = meta;
    moe.n_expert = 128;
    moe.n_expert_used = 8;
    RadBuildCtx cm = build_ctx();
    CHECK_EQ(qwen35_bf16::declare(&bm, &moe, &cm), RAD_E_UNSUPPORTED);

    /* A container that does not describe the linear layers is refused rather than defaulted: a
     * guessed head count is a model that loads and produces fluent wrong text. */
    RadBuilder bn;
    RadModelMeta bare = meta;
    bare.n_kv = 2;                 /* interval and rope width only; no ssm keys */
    RadBuildCtx cn = build_ctx();
    CHECK_EQ(qwen35_bf16::declare(&bn, &bare, &cn), RAD_E_INVAL);

    /* ...and so is one that does not say how much of the head to rotate. */
    RadBuilder br;
    RadModelMeta norot = meta;
    static const char* rk[] = { "qwen35.full_attention_interval", "qwen35.ssm.state_size",
                                "qwen35.ssm.group_count", "qwen35.ssm.time_step_rank",
                                "qwen35.ssm.inner_size", "qwen35.ssm.conv_kernel" };
    static const char* rv[] = { "4", "128", "16", "48", "6144", "4" };
    norot.n_kv = 6; norot.kv_key = rk; norot.kv_val = rv;
    RadBuildCtx cr = build_ctx();
    CHECK_EQ(qwen35_bf16::declare(&br, &norot, &cr), RAD_E_INVAL);
}

TEST(the_mtp_layer_sits_beside_the_trunk_and_not_inside_it) {
    /* `nextn_predict_layers` IS NOT PART OF THE LAYER COUNT in this family, and the checkpoint is
     * what says so: Qwen3.8-27B-FP8 sets num_hidden_layers = 64, lists 64 entries in layer_types,
     * ships layers-0..63 under `model.language_model.layers`, and puts its one MTP block in a file
     * of its own under an `mtp.` prefix. Subtracting it drops the last trunk layer -- a
     * full-attention one -- and the model then runs one layer short: still a distribution, still
     * self-consistent op by op, and wrong.
     *
     * So what is pinned is that every declared layer is a trunk layer and `nextn` changes nothing
     * about the graph. */
    RadBuilder b;
    RadModelMeta meta = qwen35_meta();
    static const char* mk[] = { "qwen35.full_attention_interval", "qwen35.rope.dimension_count",
                                "qwen35.ssm.state_size", "qwen35.ssm.group_count",
                                "qwen35.ssm.time_step_rank", "qwen35.ssm.inner_size",
                                "qwen35.ssm.conv_kernel", "qwen35.nextn_predict_layers" };
    static const char* mv[] = { "4", "64", "128", "16", "48", "6144", "4", "1" };
    meta.n_kv = 8; meta.kv_key = mk; meta.kv_val = mv;
    RadBuildCtx ctx = build_ctx();
    CHECK_OK(qwen35_bf16::declare(&b, &meta, &ctx));

    /* The same graph the no-nextn container produces: declaring one MTP layer changes nothing. */
    CHECK_EQ(join(op_names(b)), join(program_ops(/*tp=*/false)));
    /* And the last trunk layer IS declared. qwen35_meta() is 8 layers, so blk.7 is the last, and
     * (7 + 1) % 4 == 0 makes it a full-attention layer -- the kind a subtraction would eat. */
    CHECK(find_w(b, "blk.7.attn_norm.weight") != nullptr);
    CHECK(find_w(b, "blk.8.attn_norm.weight") == nullptr);
}

/* THE PLE WINDOWS ARE ISSUED ONCE PER HALF OF THE STEP, and what distinguishes the halves is the
 * operand the windowed ops read to pick their write-back layout. A decode row may have its drafts
 * rejected, so `ngram_ids` and `ple_conv` must see `num_accepted` for those rows; a prefill chunk
 * commits everything, so they must NOT see it for those -- the op then leaves the chunk's tail at
 * offset zero, where the scheduler's `num_accepted` of 1 reads it next step. One issue over a mixed
 * step cannot say both, and a pure step issues exactly one half. */
TEST(the_ple_windows_are_issued_once_per_half_of_a_step) {
    using namespace rad::arch;
    RadBuilder b;
    Names nm("");
    Geom g{};
    g.n_layer = 1; g.n_embd = 64; g.max_tok = 64; g.max_seqs = 4; g.max_spec = 3;
    RadBufDecl hd{};
    hd.dtype = RAD_BF16; hd.rank = 2; hd.shape[0] = g.max_tok; hd.shape[1] = 4 * g.n_embd;
    PleLayer::Wire w{};
    w.h = rad_decl_buffer(&b, "h", &hd);
    PleLayer::Config pc{};
    pc.hc = 4; pc.embed_dim = 32; pc.heads = 4; pc.ngram = 3; pc.eos = 7; pc.rows = 1000;
    pc.shards = 2; pc.conv_width = 4; pc.dilation = 3;
    PleLayer::Src src{};
    src.shard_prefix = "ple.shard_"; src.shard_suffix = ".weight"; src.mult = "ple.mult";
    src.vocab_sizes = "ple.vsz"; src.offsets = "ple.off"; src.key_proj = "ple.k";
    src.value_proj = "ple.v"; src.norm_key = "ple.nk"; src.norm_query = "ple.nq";
    src.norm_conv = "ple.nc"; src.conv1d = "ple.conv";
    PleLayer ple;
    CHECK_OK(ple.declare(&b, nm, g, pc, 0, w, src));

    /* Two decode rows (a verify of 4 and a plain decode of 1) and one prefill chunk of 6. */
    static const int32_t tok[11] = { 1, 2, 3, 4, 5, 10, 11, 12, 13, 14, 15 };
    static const int32_t cu[4]   = { 0, 4, 5, 11 };
    static const int32_t ctxl[3] = { 40, 30, 12 };
    static const int32_t nacc[3] = { 2, 1, 1 };
    static int32_t tk_idx[3] = { 5, 6, 7 }, cv_idx[3] = { 1, 2, 3 };
    RadKVGroupBatch kv[2]{};
    kv[0].group = ple.kv_tok;  kv[0].state_index = tk_idx;
    kv[1].group = ple.kv_conv; kv[1].state_index = cv_idx;

    RadBatch mixed{};
    mixed.phase = RAD_PHASE_MIXED;
    mixed.n_tok = 11; mixed.n_seq = 3;
    mixed.n_seq_decode = 2; mixed.n_tok_decode = 5;
    mixed.token_ids = tok; mixed.cu_seqlens = cu; mixed.ctx_lens = ctxl;
    mixed.num_accepted = nacc;
    mixed.n_kv_groups = 2; mixed.kv = kv;

    RadCtx c; c.b = &b; c.batch = &mixed;
    /* The hash is issued at the top of the step and the rest at the layer; together they are the
     * layer's issue sequence. */
    ple.ids(&c, &mixed);
    ple.step(&c, &mixed);

    const char* want[] = { "ngram_ids", "ngram_ids", "embed_lookup_q", "cast", "gemm_nt",
                           "gemm_nt", "ple_gate", "ple_conv", "ple_conv", "add" };
    std::vector<std::string> wv(want, want + 10);
    CHECK_EQ(join(issued_ops(b, c)), join(wv));
    REQUIRE(c.issues.size() == 10);

    /* The projections read the gather's rows from the card: the copy takes the gather's output
     * and both GEMMs take the copy's, never the host buffer. */
    {
        const RecIssue& gth = c.issues[2];
        const RecIssue& cp  = c.issues[3];
        REQUIRE(gth.opd.size() == 5 && cp.opd.size() == 2);
        CHECK_EQ(cp.opd[0].handle, gth.opd[3].handle);
        CHECK_EQ(cp.opd[0].rows, (int64_t)11);
        CHECK(cp.opd[1].handle != gth.opd[3].handle);
        CHECK_EQ(c.issues[4].opd[0].handle, cp.opd[1].handle);
        CHECK_EQ(c.issues[5].opd[0].handle, cp.opd[1].handle);
    }

    /* ngram_ids: tok, state, cu, 3 weights, cache_idx, has_init, num_accepted, ids, ahead_ids. */
    {
        const RecIssue& d = c.issues[0];
        const RecIssue& p = c.issues[1];
        REQUIRE(d.opd.size() == 11 && p.opd.size() == 11);
        /* No prompt follows this step (n_ahead 0), and a decode half never has one. */
        CHECK_EQ(d.opd[10].kind, (uint8_t)RAD_OPK_NONE);
        CHECK_EQ(p.opd[10].kind, (uint8_t)RAD_OPK_NONE);
        CHECK_EQ(d.n, (int64_t)5);
        CHECK_EQ(d.opd[0].rows, (int64_t)5);
        CHECK(d.opd[2].raw == (void*)cu);             CHECK_EQ(d.opd[2].rows, (int64_t)3);
        CHECK(d.opd[6].raw == (void*)tk_idx);         CHECK_EQ(d.opd[6].rows, (int64_t)2);
        CHECK(d.opd[7].raw == (void*)ctxl);
        CHECK_EQ(d.opd[8].kind, (uint8_t)RAD_OPK_RAW);
        CHECK(d.opd[8].raw == (void*)nacc);           CHECK_EQ(d.opd[8].rows, (int64_t)2);
        CHECK_EQ(d.opd[9].rows, (int64_t)5);

        CHECK_EQ(p.n, (int64_t)11);
        CHECK_EQ(p.opd[0].rows, (int64_t)11);         /* token operands stay at their base */
        CHECK(p.opd[2].raw == (void*)(cu + 2));       CHECK_EQ(p.opd[2].rows, (int64_t)2);
        CHECK(p.opd[6].raw == (void*)(tk_idx + 2));   CHECK_EQ(p.opd[6].rows, (int64_t)1);
        CHECK(p.opd[7].raw == (void*)(ctxl + 2));
        CHECK_EQ(p.opd[8].kind, (uint8_t)RAD_OPK_NONE);
        CHECK_EQ(p.opd[9].rows, (int64_t)11);
    }
    /* ple_conv: x, w, state, cu, resid, cache_idx, has_init, num_accepted, y. */
    {
        const RecIssue& d = c.issues[7];
        const RecIssue& p = c.issues[8];
        REQUIRE(d.opd.size() == 9 && p.opd.size() == 9);
        CHECK_EQ(d.n, (int64_t)5);
        CHECK_EQ(d.opd[0].rows, (int64_t)5);
        CHECK(d.opd[3].raw == (void*)cu);
        CHECK(d.opd[5].raw == (void*)cv_idx);
        CHECK(d.opd[7].raw == (void*)nacc);
        CHECK_EQ(d.opd[8].rows, (int64_t)5);

        CHECK_EQ(p.n, (int64_t)11);
        CHECK_EQ(p.opd[0].rows, (int64_t)11);
        CHECK(p.opd[3].raw == (void*)(cu + 2));
        CHECK(p.opd[5].raw == (void*)(cv_idx + 2));
        CHECK(p.opd[6].raw == (void*)(ctxl + 2));
        CHECK_EQ(p.opd[7].kind, (uint8_t)RAD_OPK_NONE);
        CHECK_EQ(p.opd[8].rows, (int64_t)11);
    }

    /* A pure step issues one half: a decode step passes `num_accepted`, a prefill step does not. */
    for (int phase : { (int)RAD_PHASE_DECODE, (int)RAD_PHASE_PREFILL }) {
        RadBatch pure = mixed;
        pure.phase = phase;
        pure.n_seq_decode = 0; pure.n_tok_decode = 0;   /* the phase decides, not these */
        RadCtx cp; cp.b = &b; cp.batch = &pure;
        ple.ids(&cp, &pure);
        ple.step(&cp, &pure);
        int n_ids = 0, n_conv = 0;
        for (const auto& i : cp.issues) {
            const RecOp* o = b.op_of(i.op);
            if (!o) continue;
            const bool ids = o->op == "ngram_ids", conv = o->op == "ple_conv";
            if (!ids && !conv) continue;
            n_ids += ids; n_conv += conv;
            CHECK_EQ(i.n, (int64_t)11);
            const RadOperand& na = i.opd[ids ? 8 : 7];
            if (phase == RAD_PHASE_DECODE) CHECK(na.kind == RAD_OPK_RAW && na.raw == (void*)nacc);
            else                           CHECK_EQ(na.kind, (uint8_t)RAD_OPK_NONE);
        }
        CHECK_EQ(n_ids, 1);
        CHECK_EQ(n_conv, 1);
    }

    /* THE PROMPT THAT FOLLOWS rides the prefill half only: its ngram_ids reads `tok` that many
     * tokens further and writes their ids into the rows of `ple_ids` after the step's, and the
     * gather is handed those same rows. The decode half never sees them. */
    {
        RadBatch ahead = mixed;
        ahead.n_ahead = 7;
        RadCtx ca; ca.b = &b; ca.batch = &ahead;
        ple.ids(&ca, &ahead);
        ple.step(&ca, &ahead);
        REQUIRE(ca.issues.size() == 10);
        const RecIssue& d = ca.issues[0];
        const RecIssue& p = ca.issues[1];
        const RecIssue& gth = ca.issues[2];
        CHECK_EQ(d.opd[0].rows, (int64_t)5);
        CHECK_EQ(d.opd[10].kind, (uint8_t)RAD_OPK_NONE);
        CHECK_EQ(p.n, (int64_t)11);
        CHECK_EQ(p.opd[0].rows, (int64_t)(11 + 7));
        CHECK_EQ(p.opd[9].rows, (int64_t)11);
        CHECK_EQ(p.opd[10].kind, (uint8_t)RAD_OPK_BUF);
        CHECK_EQ(p.opd[10].rows, (int64_t)7);
        CHECK_EQ(p.opd[10].offset, (int64_t)(11 * pc.heads));
        REQUIRE(gth.opd.size() == 5);
        CHECK_EQ(gth.opd[4].kind, (uint8_t)RAD_OPK_BUF);
        CHECK_EQ(gth.opd[4].handle, p.opd[10].handle);
        CHECK_EQ(gth.opd[4].rows, (int64_t)7);
        CHECK_EQ(gth.opd[4].offset, (int64_t)(11 * pc.heads));
    }
}

RAD_TEST_MAIN()

/* ==================================================================== the sizing declare
 *
 * The activation arena is lent out by level, and a level is the plugin declaring again at a
 * smaller max_tok. Two things have to hold for that to be safe, and both are the PLUGIN's: the
 * sizing declare must not replace the state its step reads -- that was written at the real size,
 * and a step run against the smaller configuration would size its work to it -- and it must
 * describe the same buffers with only their rows smaller, because every other extent is a stride
 * the real declare's kernels were chosen against.
 *
 * Qwen3.8-Flash-Next's metadata, cut to eight layers. */
namespace {
const char* q4_keys[] = {
    "full_attention_interval", "hc_count", "hc_lowrank", "heads_per_ngram",
    "hidden_act", "indexer_budget", "indexer_compress_ratio", "indexer_head_dim",
    "indexer_n_heads", "layer_types", "linear_conv_kernel_dim", "linear_key_head_dim",
    "linear_num_key_heads", "linear_num_value_heads", "linear_value_head_dim",
    "make_ngram_vocab_size_divisible_by",
    "moe_intermediate_size", "mtp_num_hidden_layers", "ngram_size", "ngram_vocab_size_base",
    "num_experts", "num_experts_per_tok", "output_gate_type", "partial_rotary_factor",
    "ple_conv_kernel_size", "ple_embed_dim", "ple_layer_ids", "shared_expert_intermediate_size",
    "split_ngram_parts", "rope_parameters.partial_rotary_factor", "eos_token_id",
};
const char* q4_vals[] = {
    "4", "4", "320", "8",
    "silu", "2048", "4", "128",
    "4",
    "linear_attention linear_attention linear_attention full_attention "
    "linear_attention linear_attention linear_attention full_attention",
    "4", "128",
    "16", "48", "128", "128",
    "640", "1", "3", "20000000",
    "512", "10", "sigmoid", "0.25",
    "4", "2560", "2", "640",
    "128", "0.25", "248044",
};

RadModelMeta qwen4exp_meta() {
    RadModelMeta m{};
    m.arch_id     = "qwen4exp";
    m.name        = "test-q38-flashnext";
    m.quant       = "";
    m.n_layers    = 8;
    m.n_embd      = 2560;
    m.n_head      = 24;
    m.n_head_kv   = 2;
    m.head_dim    = 256;
    m.n_ff        = 640;
    m.n_vocab     = 248320;
    m.n_ctx_train = 262144;
    m.rms_eps     = 1e-6f;
    m.rope_theta  = 1e7f;
    m.rope_scale  = 1.0f;
    m.n_kv        = (int)(sizeof(q4_keys) / sizeof(q4_keys[0]));
    m.kv_key      = q4_keys;
    m.kv_val      = q4_vals;
    return m;
}
}  /* namespace */

/* THE MODEL SAYS WHAT EACH WEIGHT IS, AND THE PLUGIN DECLARES BY IT. Flash-Next's experts, its
 * gated residual's mixing matrices, its MTP head's fc and its 2-bit draft head each have a stored
 * format a recipe chooses, and the plugin learns it from rad_weight_encoding -- the same question at
 * convert and at load. Asked about a model whose recipe made them int4-rotated, E4M3 rows and u2,
 * it declares the rotated expert kernels, the E4M3 mix and the 2-bit head; asked about one with
 * nothing behind it, the fp8 experts and the bf16 mix. */
TEST(qwen4exp_yarn_reaches_attention_indexer_and_compressed_keys) {
    RadModelMeta meta = qwen4exp_meta();
    std::vector<const char*> keys(meta.kv_key, meta.kv_key + meta.n_kv);
    std::vector<const char*> vals(meta.kv_val, meta.kv_val + meta.n_kv);
    keys.insert(keys.end(), {"text_config.rope_parameters.rope_type", "text_config.rope_parameters.factor",
                            "text_config.rope_parameters.original_max_position_embeddings"});
    vals.insert(vals.end(), {"yarn", "2", "262144"});
    meta.n_kv = (int)keys.size(); meta.kv_key = keys.data(); meta.kv_val = vals.data();
    RadBuildCtx c = build_ctx(0, 1);
    c.max_tok = 2048; c.max_seqs = 8; c.max_spec = 3; c.max_ctx = 524288;
    RadBuilder b;
    REQUIRE_EQ(qwen4exp_fp8::declare(&b, &meta, &c), RAD_OK);
    int direct = 0, table = 0, compressed = 0;
    for (const auto& op : b.ops) {
        if (op.op == "rope") ++direct;
        else if (op.op == "rope_table") ++table;
        else if (op.op == "qsa_block_key") ++compressed;
        else continue;
        int found = 0;
        for (const auto& p : op.p) {
            if (p.key == "yarn_factor") { CHECK_EQ(p.dval, 2.0); ++found; }
            if (p.key == "yarn_magnitude") { CHECK_NEAR(p.dval, 1.069314718, 1e-7); ++found; }
            if (p.key == "scale") CHECK_EQ(p.dval, 1.0);
        }
        CHECK_EQ(found, 2);
    }
    CHECK(direct > 0); CHECK(table > 0); CHECK(compressed > 0);
}

TEST(the_encodings_the_model_holds_choose_the_flash_next_kernels) {
    RadModelMeta meta = qwen4exp_meta();
    RadEncoding w4 = rad_enc_affine(RAD_I4, RAD_BF16, 1, 128);
    rad_enc_copy_str(w4.transform, "fwht128");
    const RadEncoding row8 = rad_enc_affine(RAD_F8E4M3, RAD_F32, 1, 128);
    RadEncoding u2 = rad_enc_affine(RAD_U2, RAD_F16, 1, 128);
    rad_enc_add_plane(&u2, "zero", RAD_U8, 1, 128);
    REQUIRE(rad_enc_valid(&w4) && rad_enc_valid(&row8) && rad_enc_valid(&u2));

    RadBuildCtx c = build_ctx(0, 1);
    c.max_tok = 2048; c.max_seqs = 8; c.max_spec = 3; c.max_ctx = 200000;
    RadBuilder b;
    b.encs = { { "ffn_gate_up_exps", w4 }, { "ffn_down_exps", w4 },
               { "_hc_down.weight", row8 }, { "_hc_up.weight", row8 },
               { "fc_hidden", row8 }, { "fc_embedding", row8 }, { "draft_head", u2 } };
    REQUIRE_EQ(qwen4exp_fp8::declare(&b, &meta, &c), RAD_OK);
    const qwen4exp_fp8::Model& m = qwen4exp_fp8::g_model[0];
    CHECK_EQ(m.moecfg.expert_w4, 1);
    CHECK_EQ(m.moecfg.expert_rot, 1);
    CHECK(m.layers[0].hc_mix.mix_e4m3);
    int rotated = 0, fp8_experts = 0, head_views = 0, scale_views = 0;
    for (const RecOp& o : b.ops)
        if (o.op.rfind("moe_gemm", 0) == 0)
            for (const auto& p : o.p) {
                if (p.key == "dtype" && p.sval == "w4a8h") ++rotated;
                if (p.key == "dtype" && p.sval == "fp8a8") ++fp8_experts;
            }
    for (const RecWeight& w : b.weights) {
        if (w.d.planes && std::string(w.d.planes) == "scale,zero") ++head_views;
        /* every expert's scale is a view of its own logical weight, not a weight of its own */
        if (w.name.find("_exps.") != std::string::npos &&
            w.name.size() > 6 && w.name.compare(w.name.size() - 6, 6, ".scale") == 0) {
            ++scale_views;
            CHECK(w.d.source != nullptr && w.d.planes && std::string(w.d.planes) == "scale");
        }
    }
    CHECK(rotated > 0);
    CHECK_EQ(fp8_experts, 0);
    CHECK_EQ(head_views, 1);
    CHECK(scale_views > 0);

    RadBuilder plain;
    REQUIRE_EQ(qwen4exp_fp8::declare(&plain, &meta, &c), RAD_OK);
    const qwen4exp_fp8::Model& p = qwen4exp_fp8::g_model[0];
    CHECK_EQ(p.moecfg.expert_w4, 0);
    CHECK(!p.layers[0].hc_mix.mix_e4m3);
}

/* A QUANTISED CONTAINER MAY KEEP ONE LINEAR AS THE CHECKPOINT HOLDS IT. Flash-Next's recipe leaves
 * the QSA indexer's projection plain bf16 -- its top-k is a hard choice between blocks -- so in a
 * four-bit model with fp8 linears that one weight must be declared bf16 and read by `gemm_nt` over
 * the bf16 plane of its input, while the attention's own projections beside it stay block fp8. */
TEST(a_quantised_flash_next_reads_its_plain_indexer_as_bf16) {
    RadModelMeta meta = qwen4exp_meta();
    RadEncoding w4 = rad_enc_affine(RAD_I4, RAD_BF16, 1, 128);
    rad_enc_copy_str(w4.transform, "fwht128");
    const RadEncoding plain = rad_enc_plain(RAD_BF16);
    REQUIRE(rad_enc_valid(&w4) && rad_enc_valid(&plain));

    RadBuildCtx c = build_ctx(0, 1);
    c.max_tok = 2048; c.max_seqs = 8; c.max_spec = 3; c.max_ctx = 200000;
    RadBuilder b;
    b.encs = { { "ffn_gate_up_exps", w4 }, { "ffn_down_exps", w4 }, { "qsa_qk", plain } };
    REQUIRE_EQ(qwen4exp_fp8::declare(&b, &meta, &c), RAD_OK);
    int qk = 0, qk_bf16 = 0, attn_k_fp8 = 0;
    for (const RecWeight& w : b.weights) {
        if (w.name.find(".qsa_qk.weight") != std::string::npos) {
            ++qk;
            qk_bf16 += w.d.dtype == RAD_BF16 && !w.d.planes;
        }
        if (w.name.find(".attn_k.weight") != std::string::npos) attn_k_fp8 += w.d.dtype == RAD_F8E4M3;
    }
    CHECK(qk > 0);
    CHECK_EQ(qk_bf16, qk);
    CHECK(attn_k_fp8 > 0);
    /* every op that reads an indexer weight is the plain GEMM */
    int qk_ops = 0, qk_plain_ops = 0;
    for (const RecOp& o : b.ops)
        for (rad_weight wh : o.w)
            if (wh && b.weights[wh - 1].name.find(".qsa_qk.weight") != std::string::npos) {
                ++qk_ops;
                qk_plain_ops += o.op == "gemm_nt";
            }
    CHECK(qk_ops > 0);
    CHECK_EQ(qk_plain_ops, qk_ops);
}

/* A QUANTISED LAYER MAY KEEP A FEW WHOLE EXPERTS PLAIN bf16. Layer 1 of a four-bit Flash-Next keeps
 * experts 3 and 10: that layer's sort must be told to place them last, its four-bit GEMMs must
 * serve the other experts in slots 0..n-3 with no gap (a container's experts in a layer are
 * consecutive fixed-size units, and the routing counts are in sort order), and the two must be
 * static bf16 weights behind a bf16 grouped GEMM pair -- one of which writes the routed output the
 * four-bit down GEMM writes. Every other layer declares the ordinary four-bit graph. */
TEST(a_four_bit_layer_serves_its_plain_experts_beside_the_rest) {
    RadModelMeta meta = qwen4exp_meta();
    RadEncoding w4 = rad_enc_affine(RAD_I4, RAD_BF16, 1, 128);
    rad_enc_copy_str(w4.transform, "fwht128");
    const RadEncoding plain = rad_enc_plain(RAD_BF16);
    REQUIRE(rad_enc_valid(&w4) && rad_enc_valid(&plain));

    RadBuildCtx c = build_ctx(0, 1);
    c.max_tok = 2048; c.max_seqs = 8; c.max_spec = 3; c.max_ctx = 200000;
    RadBuilder b;
    b.encs = { { "blk.1.ffn_gate_up_exps.3.weight", plain }, { "blk.1.ffn_down_exps.3.weight", plain },
               { "blk.1.ffn_gate_up_exps.10.weight", plain }, { "blk.1.ffn_down_exps.10.weight", plain },
               { "ffn_gate_up_exps", w4 }, { "ffn_down_exps", w4 } };
    REQUIRE_EQ(qwen4exp_fp8::declare(&b, &meta, &c), RAD_OK);
    const qwen4exp_fp8::Model& m = qwen4exp_fp8::g_model[0];
    CHECK_EQ(m.moecfg.expert_w4, 1);
    const int64_t ne = m.moecfg.n_expert;

    auto param = [](const RecOp& o, const char* k) -> const RecParam* {
        for (const RecParam& p : o.p) if (p.key == k) return &p;
        return nullptr;
    };
    auto layer_of = [&](const RecOp& o) -> int {
        for (rad_weight wh : o.w)
            if (wh) {
                const std::string& n = b.weights[wh - 1].name;
                if (n.rfind("blk.", 0) == 0) return std::atoi(n.c_str() + 4);
            }
        return -1;
    };
    /* the sorts: exactly one names the two experts, and it is layer 1's */
    int prot_sorts = 0, plain_sorts = 0;
    for (const RecOp& o : b.ops)
        if (o.op == "moe_scatter" || o.op == "router_topk_scatter") {
            const RecParam* p = param(o, "protect");
            if (p) { ++prot_sorts; CHECK_EQ(p->sval, std::string("3,10")); }
            else ++plain_sorts;
        }
    CHECK(prot_sorts >= 1);
    CHECK(plain_sorts > 0);
    /* the grouped GEMMs of layer 1 */
    int q_ops = 0, bf_ops = 0;
    for (const RecOp& o : b.ops) {
        if (layer_of(o) != 1) continue;
        if (o.op == "moe_gemm_q") {
            ++q_ops;
            CHECK_EQ(param(o, "n_expert")->ival, ne - 2);
            for (rad_weight wh : o.w) {
                const std::string& n = b.weights[wh - 1].name;
                CHECK(n.find("exps.3.") == std::string::npos && n.find("exps.10.") == std::string::npos);
            }
        }
        if (o.op == "moe_gemm") {
            ++bf_ops;
            CHECK_EQ(param(o, "n_expert")->ival, 2);
            CHECK_EQ(param(o, "dtype")->sval, std::string("bf16"));
            REQUIRE_EQ(o.w.size(), (size_t)2);
            const std::string& n0 = b.weights[o.w[0] - 1].name;
            const std::string& n1 = b.weights[o.w[1] - 1].name;
            CHECK(n0.find("exps.3.weight") != std::string::npos);
            CHECK(n1.find("exps.10.weight") != std::string::npos);
        }
    }
    CHECK_EQ(q_ops, 2);
    CHECK_EQ(bf_ops, 2);
    /* the weights: layer 1's four-bit experts fill slots 0..ne-3 with none missing, and the plain
     * ones are the layer's static weights in bf16 */
    std::vector<int> slot_seen((size_t)ne, 0);
    int plain_w = 0;
    for (const RecWeight& w : b.weights) {
        if (w.name.rfind("blk.1.ffn_", 0) != 0 || w.name.find("_exps.") == std::string::npos) continue;
        const bool prot_name = w.name.find("exps.3.") != std::string::npos ||
                               w.name.find("exps.10.") != std::string::npos;
        if (prot_name) {
            ++plain_w;
            CHECK_EQ(w.d.dtype, (uint32_t)RAD_BF16);
            CHECK_EQ(w.d.group.expert, -1);
            CHECK_EQ(w.d.access, RAD_ACCESS_PER_TOKEN);
        } else if (w.d.group.expert >= 0 && w.d.group.expert < ne) {
            slot_seen[(size_t)w.d.group.expert] = 1;
        }
    }
    CHECK_EQ(plain_w, 4);
    int filled = 0;
    for (int64_t s = 0; s < ne; ++s) filled += slot_seen[(size_t)s];
    CHECK_EQ(filled, (int)(ne - 2));
    CHECK_EQ(slot_seen[(size_t)(ne - 1)] + slot_seen[(size_t)(ne - 2)], 0);

    /* An odd count on a rank cannot split the rest into two equal tables by parity: refused. */
    RadBuilder odd;
    odd.encs = { { "blk.1.ffn_gate_up_exps.3.weight", plain }, { "blk.1.ffn_down_exps.3.weight", plain },
                 { "ffn_gate_up_exps", w4 }, { "ffn_down_exps", w4 } };
    CHECK(qwen4exp_fp8::declare(&odd, &meta, &c) != RAD_OK);

    /* Two ranks, each holding a slice of every expert: a plain expert is sliced too, evenly --
     * gate_up 2 x 320 rows (gate's and up's), down 320 columns -- and its GEMMs are that wide. */
    {
        RadBuildCtx c2 = build_ctx(0, 2);
        c2.max_tok = 2048; c2.max_seqs = 8; c2.max_spec = 3; c2.max_ctx = 200000;
        RadBuilder sb;
        sb.encs = b.encs;
        REQUIRE_EQ(qwen4exp_fp8::declare(&sb, &meta, &c2), RAD_OK);
        int sliced = 0;
        for (const RecWeight& w : sb.weights) {
            if (w.name != "blk.1.ffn_gate_up_exps.3.weight" && w.name != "blk.1.ffn_down_exps.3.weight")
                continue;
            ++sliced;
            if (w.name.find("gate_up") != std::string::npos) {
                CHECK_EQ(w.d.shape[0], 640);
                CHECK_EQ(w.d.shard, RAD_SHARD_ROW);
                CHECK_EQ(w.d.n_row_parts, 2);
            } else {
                CHECK_EQ(w.d.shape[1], 320);
                CHECK_EQ(w.d.shard, RAD_SHARD_COL);
            }
        }
        CHECK_EQ(sliced, 2);
        int widths_ok = 0;
        for (const RecOp& o : sb.ops)
            if (o.op == "moe_gemm" && param(o, "n_expert")->ival == 2)
                widths_ok += (param(o, "N")->ival == 640 && param(o, "K")->ival == 2560) ||
                             (param(o, "N")->ival == 2560 && param(o, "K")->ival == 320);
        CHECK_EQ(widths_ok, 2);
    }

    /* The expert the format is probed from may itself be one kept plain: the probe reads on to the
     * first four-bit expert, and the model is four-bit, not bf16. */
    RadBuilder first;
    first.encs = { { "blk.0.ffn_gate_up_exps.0.weight", plain }, { "blk.0.ffn_down_exps.0.weight", plain },
                   { "blk.0.ffn_gate_up_exps.1.weight", plain }, { "blk.0.ffn_down_exps.1.weight", plain },
                   { "ffn_gate_up_exps", w4 }, { "ffn_down_exps", w4 } };
    REQUIRE_EQ(qwen4exp_fp8::declare(&first, &meta, &c), RAD_OK);
    CHECK_EQ(qwen4exp_fp8::g_model[0].moecfg.expert_w4, 1);
    CHECK_EQ(qwen4exp_fp8::g_model[0].moecfg.expert_bf16, 0);
}

TEST(a_sizing_declare_leaves_the_step_state_alone_and_shrinks_only_rows) {
    (void)&qwen4exp_fp8::step;     /* included for its declare; the step is another test's */
    RadModelMeta meta = qwen4exp_meta();
    RadArchProbe pb{};
    CHECK_OK(qwen4exp_fp8::probe(&meta, &pb));
    CHECK(pb.shape_probe_ok);

    /* 4096 at two ranks is a deployment that pipelines its prefill (step_pipelined): the real
     * declare adds a capped all-reduce a block, and the sizing declare, at a max_tok no wider than
     * a MoE pass, has to add the same ones. */
    /* ...and with the engine saying that a step wider than 2048 is one sequence
     * (RadBuildCtx::max_mixed_tok), where the indexer's score plane is a pass tall. */
    struct Shape { int64_t tok, mixed; };
    for (const Shape sh : { Shape{ 2048, 0 }, Shape{ 4096, 0 }, Shape{ 4096, 2048 } })
    for (int world : { 1, 2 }) {
        for (int rank = 0; rank < world; ++rank) {
            const int64_t real_tok = sh.tok;
            const bool mixed = sh.mixed > 0;
            RadBuildCtx c = build_ctx(rank, world);
            c.max_tok  = real_tok;
            c.max_mixed_tok = sh.mixed;
            c.max_seqs = 8;
            c.max_spec = 3;
            c.max_ctx  = 200000;
            RadBuilder full;
            REQUIRE_EQ(qwen4exp_fp8::declare(&full, &meta, &c), RAD_OK);
            const qwen4exp_fp8::Model& m = qwen4exp_fp8::g_model[rank];
            const int64_t max_tok = m.g.max_tok;
            const int64_t max_work = m.qsacfg.max_work;
            /* The score plane: a pass tall only where a wider step is one sequence AND the step
             * can be pipelined (two ranks), max_tok rows otherwise. */
            if (const RecBuf* sc = find_b(full, "qsa_score")) {
                const int64_t want = (mixed && world > 1) ? 2048 : c.max_tok;
                CHECK_EQ(sc->d.shape[0], want);
                CHECK_EQ(m.qsacfg.plane_rows, want < c.max_tok ? want : 0);
            }
            /* And every connection read is declared no wider than a pass where a step can be
             * pipelined: a wider step reads in pieces, and the read's scratch follows its band. */
            {
                const int64_t want = (world > 1 && c.max_tok > 2048) ? 2048 : c.max_tok;
                int reads = 0, wide = 0;
                for (const auto& o : full.ops) {
                    if (o.op != "hc_read") continue;
                    ++reads;
                    const RecParam* pm = param(&o, "M");
                    if (!pm || pm->ihi != want) ++wide;
                }
                CHECK(reads > 0);
                CHECK_EQ(wide, 0);
            }
            const rad_op last_op = (rad_op)full.ops.size();
            CHECK_EQ(max_tok, real_tok);

            RadBuildCtx p = c;
            p.max_tok = 256;
            p.shape_probe = 1;
            RadBuilder small;
            REQUIRE_EQ(qwen4exp_fp8::declare(&small, &meta, &p), RAD_OK);

            /* THE STEP'S STATE IS THE REAL DECLARE'S. */
            CHECK_EQ(m.g.max_tok, max_tok);
            CHECK_EQ(m.qsacfg.max_work, max_work);
            CHECK_EQ((rad_op)full.ops.size(), last_op);

            /* THE SAME GRAPH, and the same buffers with only their rows smaller. */
            REQUIRE_EQ(small.ops.size(), full.ops.size());
            int fixed_differ = 0;
            for (size_t i = 0; i < full.ops.size(); ++i) {
                CHECK_EQ(small.ops[i].op, full.ops[i].op);
                /* A FIXED PARAMETER THAT FOLLOWS max_tok is a kernel run at the real size against
                 * a level's buffers; only the ranged one may differ. */
                REQUIRE_EQ(small.ops[i].p.size(), full.ops[i].p.size());
                for (size_t k = 0; k < full.ops[i].p.size(); ++k) {
                    const RecParam& a = full.ops[i].p[k];
                    const RecParam& q = small.ops[i].p[k];
                    if (a.kind == RAD_P_RANGE) continue;
                    /* The capacities libr4d's schema names (RAD_PROLE_CAPACITY): qsa_work
                     * launches as wide as its `page` operand, whatever `work` says, and
                     * attn_paged_gate_quant by its block table's rows, whatever `max_seqs` says. */
                    const bool cap = (full.ops[i].op == "qsa_work" && a.key == "work") ||
                                     (full.ops[i].op == "attn_paged_gate_quant" &&
                                      a.key == "max_seqs");
                    if (cap && q.ival <= a.ival) continue;
                    if (a.ival != q.ival || a.sval != q.sval || a.dval != q.dval) {
                        fprintf(stderr, "    op %zu '%s' param '%s': %lld at 2048, %lld at 256\n",
                                i, full.ops[i].op.c_str(), a.key.c_str(), a.ival, q.ival);
                        ++fixed_differ;
                    }
                }
            }
            CHECK_EQ(fixed_differ, 0);
            REQUIRE_EQ(small.bufs.size(), full.bufs.size());
            int shrank = 0;
            for (size_t i = 0; i < full.bufs.size(); ++i) {
                const RadBufDecl& f = full.bufs[i].d;
                const RadBufDecl& q = small.bufs[i].d;
                CHECK_EQ(small.bufs[i].name, full.bufs[i].name);
                CHECK_EQ(q.rank, f.rank);
                CHECK_EQ(q.kind, f.kind);
                for (uint32_t d = 1; d < f.rank; ++d) {
                    if (q.shape[d] != f.shape[d])
                        fprintf(stderr, "    '%s' extent %u: %lld at 2048, %lld at 256\n",
                                full.bufs[i].name.c_str(), d, (long long)f.shape[d],
                                (long long)q.shape[d]);
                    CHECK_EQ(q.shape[d], f.shape[d]);
                }
                CHECK(q.shape[0] <= f.shape[0]);
                shrank += q.shape[0] < f.shape[0];
            }
            CHECK(shrank > 10);
        }
    }
}


/* FOUR RANKS: THE KV HEADS REPLICATE, THE EXPERT WIDTHS SPLIT, THE FUSED COLLECTIVES STOP.
 *
 * This is the tensor-parallel test above's sibling for the other model in the tree, and it exists
 * because world 4 was not declarable at all: `geom_from` refused any world larger than the KV head
 * count, and qwen4exp's parity split of a 640-column expert "serves two ranks" by name. Both are
 * now answered by a DIFFERENT declaration rather than a rounding rule, and the point of this test
 * is to pin which one:
 *
 *   - the KV heads cannot be cut four ways, so they are REPLICATED in pairs: one KV head a rank,
 *     ranks {0,1} reading rows [0,256) of the checkpoint's k/v projection and {2,3} reading
 *     [256,512). That is a span, not a shard index, and it is the only place in the engine where a
 *     rank names the container rows it wants -- so it is asserted here as a pair of agreeing spans
 *     whose union is the whole projection.
 *   - an expert of this model is 640 columns = five 128-column scale blocks, which four ranks
 *     cannot cut evenly, so the split is UNEVEN BY CLASS and it is the width that divides, not the
 *     expert set: every rank routes every one of the 512 experts and computes [lo, hi) of each, the
 *     rank taking the odd block going round with the expert's number mod 4 -- five blocks of every
 *     four experts on every rank, whatever count of quantised experts (four or more) a layer
 *     keeps. Sharding the experts instead was tried and is wrong here -- protection is per-rank,
 *     so a rank can end up owning one plain bf16 expert, leaving an odd count of quantised ones,
 *     and the grouped GEMM takes its experts as two EQUAL tables by parity. The recipe protects
 *     experts in pairs for exactly that reason.
 *   - the FUSED all-reduces are world-2 kernels (`ar_wire_is_exact` and `ar_fused_ok` both return
 *     false off two), with one exception: the gated residual's write. `ar_hc_write` and
 *     `ar_gather_hc_write` also exist at four, on the exact wire only (`wire` 0, never the rotated
 *     form) and over the rows of a decode or verify step, max_seqs * (1 + max_spec). Every block
 *     still declares its standalone `all_reduce`, and every MoE block its `moe_gather`, which
 *     serve the steps the fused write declines. The contrast with world 2 in the same test is the
 *     contract -- it fails loudly if a fused declare is ever gated on the wrong condition.
 *
 * Every expected number is derived from the meta this file builds (n_head 24, n_head_kv 2, head_dim
 * 256, num_experts 512), so the fixture and the assertions cannot drift apart. Where a number is
 * really the PRODUCTION container's -- the unsharded k_proj entry's 512 rows -- the relation is
 * asserted instead of the literal. */
TEST(flashnext_tp4_replicates_kv_heads_and_splits_expert_widths) {
    RadModelMeta meta = qwen4exp_meta();
    const int      world    = 4;
    const int64_t  n_head   = meta.n_head;        /* 24 query heads */
    const int64_t  n_head_kv = meta.n_head_kv;    /* 2 KV heads -- fewer than the ranks */
    const int64_t  head_dim = meta.head_dim;      /* 256 */
    const int64_t  ne_all   = atoll(rad_meta_gets(&meta, "num_experts", "0"));
    REQUIRE(n_head % world == 0);
    REQUIRE_EQ(world % n_head_kv, (int64_t)0);   /* replication needs the multiple */
    REQUIRE(ne_all % world == 0);

    /* Full-attention layers of the eight-layer fixture: 3 and 7 (interval 4). */
    const int lfull = 3;
    const std::string kq = "blk." + std::to_string(lfull) + ".attn_k.weight";
    const std::string kv = "blk." + std::to_string(lfull) + ".attn_v.weight";

    RadBuilder b[world];
    RadBuildCtx  c[world];
    for (int r = 0; r < world; ++r) {
        c[r] = build_ctx(r, world);
        c[r].max_tok  = 2048;
        c[r].max_seqs = 8;
        c[r].max_spec = 3;
        c[r].max_ctx  = 200000;
        /* THE DISCRIMINATOR: on the unpatched tree this returns RAD_E_INVAL from geom_from's
         * divide_or_fail(n_head_kv, 4) and nothing below it runs. */
        REQUIRE_EQ(qwen4exp_fp8::declare(&b[r], &meta, &c[r]), RAD_OK);
    }

    for (int r = 0; r < world; ++r) {
        /* (1) ONE QUARTER OF THE QUERY HEADS, ONE KV HEAD, so gqa is 6 and the page is the QSA
         * compress block of 4 (qwen4exp_fp8.cpp sets lay.attn.kv_block = 4, and the row's
         * C_EQ("block_size", 4) has to agree with it or nothing resolves). */
        const RecOp* at = find_op(b[r], "attn_paged");
        REQUIRE(at != nullptr);
        CHECK_EQ(pint(at, "n_head"), n_head / world);
        CHECK_EQ(pint(at, "gqa"), n_head / world);   /* n_head_kv is 1, so gqa == the rank's heads */
        CHECK_EQ(pint(at, "block_size"), 4);
        /* The full-attention KV group holds the one head this rank serves. Group 0 is kv_attn --
         * the first declared (qwen4exp_fp8.cpp's three groups, RAD_KV_FULL first). */
        REQUIRE(b[r].kv_groups.size() > 0);
        CHECK_EQ(b[r].kv_groups[0].name, std::string("kv_attn"));
        CHECK_EQ(b[r].kv_groups[0].d.n_head_kv, 1);
        CHECK_EQ(b[r].kv_groups[0].d.head_dim, head_dim);

        /* (2) ONE KV HEAD'S ROWS, and the SPAN that locates them in the entry. shape[0] is
         * n_head_kv * head_dim = 256 per rank; the pair of ranks reading it declares the SAME span,
         * and the two spans together are the checkpoint's whole k_proj -- n_head_kv_all * head_dim
         * = 512 rows, which is a CONTAINER fact this file cannot read, so it is asserted as the
         * relation below rather than as a literal. */
        for (const std::string& wn : {kq, kv}) {
            const RecWeight* w = find_w(b[r], wn);
            REQUIRE(w != nullptr);
            CHECK_EQ(w->d.shape[0], head_dim);          /* one head */
            CHECK_EQ(w->d.shape[1], meta.n_embd);       /* the projection's K is not sharded */
            CHECK_EQ(w->d.shard, RAD_SHARD_ROW);
            CHECK(w->span_set);
            CHECK_EQ(w->span_hi - w->span_lo, w->d.shape[0]);
            CHECK_EQ(w->span_lo, (int64_t)(r / (world / n_head_kv)) * head_dim);
            CHECK_EQ(w->span_hi, w->span_lo + head_dim);
        }
        /* (3) EVERY RANK ROUTES EVERY EXPERT, and computes a SLICE of each one. The router is
         * replicated and so is the expert SET -- n_expert stays the model's 512 with base 0 --
         * because what the ranks divide is each expert's WIDTH, in whole 128-column scale blocks,
         * one block class per parity. A rank that disagreed with the router about the expert count
         * would route to a different model. */
        const RecOp* sc = find_op(b[r], "moe_scatter");
        REQUIRE(sc != nullptr);
        CHECK_EQ(pint(sc, "n_expert"), ne_all);
        CHECK_EQ(pint(sc, "expert_base"), (int64_t)0);
        const RecOp* tk = find_op(b[r], "router_topk");
        REQUIRE(tk != nullptr);
        CHECK_EQ(pint(tk, "n_expert"), ne_all);         /* replicated: one routing per token */
        if (const RecOp* ts = find_op(b[r], "router_topk_scatter")) {
            CHECK_EQ(pint(ts, "n_expert"), ne_all);
            CHECK_EQ(pint(ts, "expert_base"), (int64_t)0);
        }
        /* THE WIDTH EACH RANK TAKES OF EACH CLASS, as a span on every expert's down projection --
         * the fixture protects no expert, so an expert's class is its own number mod 4. These
         * eight numbers per rank are the whole TP4 MoE contract: five blocks of 128, four ranks,
         * and the rank taking the odd block going round with the class. They are LITERAL here on
         * purpose -- recomputing them from the plugin's formula would only prove the test agrees
         * with the code, not that either agrees with the model. */
        const int64_t blk = 128;                    /* RAD_FP8_BLOCK, the scale block's width */
        const int64_t nblk = meta.n_ff / blk;        /* five, at the fixture's 640 */
        const int64_t cls_lo[4][4] = { { 0, 512, 384, 256 }, { 256, 0, 512, 384 },
                                       { 384, 256, 0, 512 }, { 512, 384, 256, 0 } };
        const int64_t cls_hi[4][4] = { { 256, 640, 512, 384 }, { 384, 256, 640, 512 },
                                       { 512, 384, 256, 640 }, { 640, 512, 384, 256 } };
        REQUIRE_EQ(nblk, (int64_t)5);
        int spanned[4] = { 0, 0, 0, 0 };
        for (const RecWeight& w : b[r].weights) {
            if (w.name.rfind("blk.0.ffn_down_exps.", 0) != 0) continue;
            if (w.name.compare(w.name.size() - 7, 7, ".weight") != 0) continue;
            const int q = atoi(w.name.c_str() + 20) % 4;      /* the expert's class */
            CHECK(w.span_set);
            CHECK_EQ(w.span_lo, cls_lo[r][q]);
            CHECK_EQ(w.span_hi, cls_hi[r][q]);
            ++spanned[q];
        }
        for (int q = 0; q < 4; ++q)
            CHECK_EQ(spanned[q], ne_all / 4);            /* every expert of each class is declared */
        /* AND THE FOUR RANKS' SLICES OF ONE CLASS TILE ITS WIDTH EXACTLY: no block unserved (a
         * rank silently dropping a fifth of every expert's output), none claimed twice (the
         * all-reduce then sums that block twice and the number is wrong by its own size). Read off
         * the declared spans, not off the formula that produced them. */
        for (int q = 0; q < 4; ++q) {
            int64_t covered = 0;
            for (int r2 = 0; r2 < world; ++r2)
                for (int64_t i = 0; i < nblk; ++i) {
                    const int64_t lo = cls_lo[r2][q], hi = cls_hi[r2][q];
                    if (lo <= i * blk && i * blk < hi) ++covered;
                }
            CHECK_EQ(covered, nblk);   /* per class, exactly once each */
        }
        /* AND EVERY RANK TAKES THE SAME WIDTH: five blocks of every four experts -- the point of
         * four classes. Two would leave ranks 0 and 1 three blocks of every pair and 2 and 3 two. */
        {
            int64_t sum = 0;
            for (int q = 0; q < 4; ++q) sum += cls_hi[r][q] - cls_lo[r][q];
            CHECK_EQ(sum, nblk * blk);
        }
        /* The gate/up GEMM's four classes follow the same split, doubled because the operand
         * stacks gate and up, and the op's buffers take the WIDEST class. No parity op is left. */
        const RecOp* gu = find_op(b[r], "moe_gemm_q_mod4");
        REQUIRE(gu != nullptr);
        CHECK_EQ(pint(gu, "N"), 2 * (cls_hi[r][0] - cls_lo[r][0]));
        CHECK_EQ(pint(gu, "N_1"), 2 * (cls_hi[r][1] - cls_lo[r][1]));
        CHECK_EQ(pint(gu, "N_2"), 2 * (cls_hi[r][2] - cls_lo[r][2]));
        CHECK_EQ(pint(gu, "N_3"), 2 * (cls_hi[r][3] - cls_lo[r][3]));
        CHECK_EQ(pint(gu, "n_expert"), ne_all);
        CHECK_EQ(gu->w.size(), (size_t)(2 * ne_all));   /* codes and scales, every expert once */
        CHECK_EQ(count_op(b[r], "moe_gemm_q"), 0);

        /* (4) A standalone collective per reduction, the exact four-rank ar_hc_write and
         * ar_gather_hc_write beside it -- the gather form on every MoE connection, so one a layer
         * plus the MTP head's if there is one -- and not the fused norm. Both fused forms state
         * the exact wire and are declared over a decode or verify step's rows, 8 * (1 + 3): the
         * architecture's own bound, not a message size a kernel library chose. */
        CHECK(count_op(b[r], "all_reduce") > 0);
        CHECK_EQ(pint(find_op(b[r], "all_reduce"), "world_size"), world);
        CHECK(count_op(b[r], "ar_hc_write") > 0);
        CHECK(count_op(b[r], "moe_gather") > 0);
        CHECK(count_op(b[r], "ar_gather_hc_write") > 0);
        CHECK(count_op(b[r], "ar_gather_hc_write") <= count_op(b[r], "moe_gather"));
        for (const RecOp& o : b[r].ops) {
            if (o.op != "ar_hc_write" && o.op != "ar_gather_hc_write") continue;
            /* The two-shot's prefill-band declare is over the rows the one-shot's band leaves, so
             * the decode/verify bound below holds only for the declares that omit `ts`. */
            if (param(&o, "ts") != nullptr) continue;
            CHECK_EQ(pint(&o, "world_size"), world);
            CHECK_EQ(pint(&o, "wire"), 0);                 /* exact only, and stated */
            const RecParam* m = param(&o, "M");
            REQUIRE(m != nullptr);
            CHECK_EQ(m->kind, (int)RAD_P_RANGE);
            CHECK_EQ(m->ihi, c[r].max_seqs * (1 + c[r].max_spec));
        }
        CHECK_EQ(count_op(b[r], "ar_rmsnorm_quant_fp8"), 0);
    }

    /* THE PAIRS AGREE AND THEIR UNION IS THE WHOLE PROJECTION. 2 * head_dim is the container's
     * k_proj entry height (n_head_kv_all rows of head_dim each) -- the relation, not the literal,
     * because the rows belong to the model file and not to this fixture. */
    for (const std::string& wn : {kq, kv}) {
        CHECK_EQ(find_w(b[0], wn)->span_hi, find_w(b[1], wn)->span_hi);
        CHECK_EQ(find_w(b[2], wn)->span_lo, find_w(b[3], wn)->span_lo);
        CHECK_EQ(find_w(b[0], wn)->span_lo, find_w(b[2], wn)->span_hi - n_head_kv * head_dim);
        const int64_t lo = find_w(b[0], wn)->span_lo;
        const int64_t hi = find_w(b[2], wn)->span_hi;
        CHECK_EQ(hi - lo, n_head_kv * head_dim);
        CHECK_EQ(hi - lo, world * find_w(b[0], wn)->d.shape[0] / (world / n_head_kv));
    }

    /* (5) THE FOUR GRAPHS ARE THE SAME GRAPH. A rank's shard differs in a parameter or a weight's
     * span, never in which ops it declares -- a graph that varied by rank would be a plan that
     * varied by rank. */
    for (int r = 1; r < world; ++r) {
        if (op_names(b[r]) != op_names(b[0])) {
            fprintf(stderr, "    rank %d differs from rank 0 in its op list (%zu vs %zu)\n", r,
                    b[r].ops.size(), b[0].ops.size());
            for (size_t i = 0; i < b[0].ops.size() && i < b[r].ops.size(); ++i)
                if (b[0].ops[i].op != b[r].ops[i].op) {
                    fprintf(stderr, "    first at %zu: '%s' vs '%s'\n", i,
                            b[0].ops[i].op.c_str(), b[r].ops[i].op.c_str());
                    break;
                }
        }
        CHECK_EQ(join(op_names(b[r])), join(op_names(b[0])));
    }

    /* THE SHARED ARM IS SPLIT BY WHOLE BLOCKS AND IS UNEVEN AT FOUR: 640 is five blocks of 128, and
     * the rank taking the extra block is rank 2, the first rank after the plain experts' extra
     * tiles on ranks 0 and 1 (qwen4exp_fp8.cpp's shared_place) -- ranks 2, 3, 0, 1 cut [0,256)
     * [256,384) [384,512) [512,640) in the model's column numbering. At two ranks rank 0 still takes three of five.
     * This is the one world-4 span that is NOT a KV head. */
    const int64_t sh_lo[] = { 384, 512, 0,   256 };
    const int64_t sh_hi[] = { 512, 640, 256, 384 };
    for (int r = 0; r < world; ++r) {
        const RecWeight* sg = find_w(b[r], "blk.0.ffn_gate_up_shexp.weight");
        REQUIRE(sg != nullptr);
        CHECK(sg->span_set);
        CHECK_EQ(sg->span_lo, sh_lo[r]);
        CHECK_EQ(sg->span_hi, sh_hi[r]);
        CHECK_EQ(sg->d.shape[0], 2 * (sh_hi[r] - sh_lo[r]));   /* gate's rows and up's */
    }
    /* Every block of the shared expert has exactly one owner, read off the declared spans. */
    for (int64_t i = 0; i < 640; i += 128) {
        int owners = 0;
        for (int r = 0; r < world; ++r) {
            const RecWeight* sg = find_w(b[r], "blk.0.ffn_gate_up_shexp.weight");
            owners += sg->span_lo <= i && i < sg->span_hi;
        }
        CHECK_EQ(owners, 1);
    }

    /* AT TWO, THE OLD DECLARATION: the KV heads split, so the even shard already selects the right
     * rows and NO SPAN is declared at all -- TP2 declares as it did before replication existed.
     * The fused forms are the tell that world 2 is a different deployment and not the same
     * one stretched: they resolve there and nowhere else. */
    {
        RadBuilder h[2];
        for (int r = 0; r < 2; ++r) {
            RadBuildCtx c2 = build_ctx(r, 2);
            c2.max_tok  = 2048;
            c2.max_seqs = 8;
            c2.max_spec = 3;
            c2.max_ctx  = 200000;
            REQUIRE_EQ(qwen4exp_fp8::declare(&h[r], &meta, &c2), RAD_OK);
            const RecWeight* w = find_w(h[r], kq);
            REQUIRE(w != nullptr);
            CHECK_EQ(w->d.shape[0], n_head_kv / 2 * head_dim);   /* one of two heads */
            CHECK(!w->span_set);
            CHECK_EQ(h[r].kv_groups[0].d.n_head_kv, n_head_kv / 2);
            CHECK_EQ(pint(find_op(h[r], "attn_paged"), "gqa"), (n_head / 2) / (n_head_kv / 2));
            CHECK_EQ(pint(find_op(h[r], "moe_scatter"), "n_expert"), ne_all);
            CHECK_EQ(pint(find_op(h[r], "moe_scatter"), "expert_base"), 0);
            CHECK(count_op(h[r], "ar_hc_write") > 0);
            CHECK(count_op(h[r], "ar_gather_hc_write") > 0);
            /* Two ranks keep the exact write over every step, prefill chunks included. */
            for (const RecOp& o : h[r].ops) {
                if (o.op != "ar_hc_write") continue;
                CHECK_EQ(pint(&o, "wire"), 0);
                const RecParam* m = param(&o, "M");
                REQUIRE(m != nullptr);
                CHECK_EQ(m->ihi, c2.max_tok);
            }
            /* Not ar_rmsnorm_quant_fp8: qwen4exp hands every block's norm `kArNone`, because here
             * the reduction rides in the gated residual's WRITE rather than in the norm that
             * follows it (qwen4exp_fp8.cpp's block declares). So this one is absent at BOTH world
             * sizes -- asserted so, rather than claimed as part of the contrast. */
            CHECK_EQ(count_op(h[r], "ar_rmsnorm_quant_fp8"), 0);
        }
    }

    /* THE FOUR-RANK FUSED WRITE'S STEPS: every step of at most max_tok rows whose message goes out
     * exact -- on the lossy wire that means under its floor or off its 128-element tile. At or
     * below ar_wide_write_rows (the decode and verify steps: max_seqs * (1 + max_spec), capped by
     * max_tok) the fused write is the one-shot; above it a prefill chunk rides the TWO-SHOT's
     * fused write (ar_twoshot_hc_write_4rank, `ts` 1) up to max_tok, where the message shards in
     * whole 16B words over the ranks -- always true at these dims. Only a chunk beyond max_tok, or
     * one the two-shot cannot shard, keeps the unfused pair. The rows bound is the architecture's
     * own and not a message size: 64 sequences at depth 3 are 256 rows, 1.25 MiB, and the one-shot
     * takes it. The block in front and the write ask the same predicate. At two ranks it is
     * ar_wire_is_exact unchanged, and ar_wire_is_exact itself stays false at four. */
    {
        rad::arch::Geom g4{};
        g4.world = 4; g4.n_embd = 2560; g4.wire_exact = 1; g4.wire_min_bytes = 128 * 1024;
        g4.max_tok = 2048; g4.max_seqs = 8; g4.max_spec = 3;
        CHECK_EQ(rad::arch::ar_wide_write_rows(g4), (int64_t)32);
        CHECK_EQ(rad::arch::ar_exact_write_rows(g4), (int64_t)32);
        CHECK(!rad::arch::ar_exact_write_takes(g4, 0));
        CHECK(rad::arch::ar_exact_write_takes(g4, 1));
        CHECK(rad::arch::ar_exact_write_takes(g4, 8));      /* a decode step */
        CHECK(rad::arch::ar_exact_write_takes(g4, 32));     /* every sequence verifying 1 + 3 */
        CHECK(rad::arch::ar_exact_write_takes(g4, 33));     /* a prefill chunk: the two-shot's */
        CHECK(rad::arch::ar_exact_write_takes(g4, 2048));   /* the two-shot rides to max_tok */
        CHECK(!rad::arch::ar_wire_is_exact(g4, 8));
        g4.wire_exact = 0;
        CHECK(rad::arch::ar_exact_write_takes(g4, 25));     /* 125 KiB, under the floor */
        CHECK(!rad::arch::ar_exact_write_takes(g4, 26));    /* 130 KiB, the ti8 wire's */
        CHECK(!rad::arch::ar_exact_write_takes(g4, 32));
        /* THE TI8 FUSED WRITE takes exactly those declined steps, within the same decode/verify
         * band: the 26-row/130 KiB edge is the wire's crossover at n=2560, the band ends at
         * ar_wide_write_rows, and an exact install takes none of it. */
        CHECK(!rad::arch::ar_wide_write_ti8(g4, 0));
        CHECK(!rad::arch::ar_wide_write_ti8(g4, 25));   /* 125 KiB: the exact fused one-shot's */
        CHECK(rad::arch::ar_wide_write_ti8(g4, 26));    /* 130 KiB, the ti8 wire's */
        CHECK(rad::arch::ar_wide_write_ti8(g4, 32));    /* the band's last row */
        CHECK(!rad::arch::ar_wide_write_ti8(g4, 33));   /* a chunk: the lane-1 pair keeps it */
        /* ar_taken with kArOutTi8 is the mirror the block in front asks: every step either fused
         * write takes, and no prefill chunk. */
        for (int64_t T : { 1, 8, 25, 26, 32, 33, 2048 })
            CHECK(rad::arch::ar_taken(g4, T, true, rad::arch::kArOutTi8) ==
                  (rad::arch::ar_exact_write_takes(g4, T) ||
                   rad::arch::ar_wide_write_ti8(g4, T)));
        CHECK(!rad::arch::ar_taken(g4, 26, true, rad::arch::kArOutExact));
        CHECK(!rad::arch::ar_taken(g4, 26, false, rad::arch::kArOutTi8));  /* not a consumer */
        g4.wire_exact = 1;
        for (int64_t T : { 8, 26, 32 })
            CHECK(!rad::arch::ar_wide_write_ti8(g4, T));  /* an exact install takes none */
        g4.wire_exact = 1;
        g4.max_spec = 0;                                    /* one row a sequence */
        CHECK_EQ(rad::arch::ar_wide_write_rows(g4), (int64_t)8);
        CHECK(rad::arch::ar_exact_write_takes(g4, 8));
        CHECK(rad::arch::ar_exact_write_takes(g4, 9));      /* above the one-shot: the two-shot's */
        g4.max_seqs = 64; g4.max_spec = 3;
        CHECK(rad::arch::ar_exact_write_takes(g4, 256));    /* 1.25 MiB */
        CHECK(rad::arch::ar_exact_write_takes(g4, 257));    /* and past this band the two-shot's */
        g4.max_tok = 128;                                   /* a step holds no more than this */
        CHECK_EQ(rad::arch::ar_wide_write_rows(g4), (int64_t)128);
        CHECK(rad::arch::ar_exact_write_takes(g4, 128));
        CHECK(!rad::arch::ar_exact_write_takes(g4, 129));
        rad::arch::Geom g8 = g4;
        g8.world = 8;
        CHECK_EQ(rad::arch::ar_exact_write_rows(g8), (int64_t)0);
        CHECK(!rad::arch::ar_exact_write_takes(g8, 8));
        rad::arch::Geom g2 = g4;
        g2.world = 2; g2.max_tok = 4096; g2.max_seqs = 8;
        CHECK_EQ(rad::arch::ar_exact_write_rows(g2), g2.max_tok);
        for (int exact : { 0, 1 }) {
            g2.wire_exact = exact;
            for (int64_t T : { 1, 8, 25, 26, 33, 205, 4096 })
                CHECK(rad::arch::ar_exact_write_takes(g2, T) == rad::arch::ar_wire_is_exact(g2, T));
        }
    }
    /* THE FOUR-RANK GATHER'S STEPS: the fused write's, and within one MoE pass. The exact bound
     * is the only one at four (the rotated form is never declared there, so `rows6` is 0), and the
     * exact bound is what the predicate picks wherever the write takes the step -- the two-shot's
     * prefill band included. declare_gather clamps that bound to the ONE-SHOT's rows
     * (ar_exact_write_rows, unchanged by the two-shot), so no gather is ever offered for a prefill
     * chunk. At two ranks the bound is still picked by ar_wire_is_exact. */
    {
        rad::arch::Geom g4{};
        g4.world = 4; g4.n_embd = 2560; g4.wire_exact = 1; g4.wire_min_bytes = 128 * 1024;
        g4.max_tok = 2048; g4.max_seqs = 8; g4.max_spec = 3;
        CHECK(rad::arch::gather_taken(g4, 8, 32, 0));        /* a decode step */
        CHECK(rad::arch::gather_taken(g4, 32, 32, 0));       /* a verify step, one pass */
        CHECK(rad::arch::gather_taken(g4, 33, 2048, 0));     /* the two-shot takes this write; a
                                                              * real declare never offers 2048 */
        CHECK(!rad::arch::gather_taken(g4, 33, 32, 0));      /* and it caps rows at 32, so a real
                                                              * prefill chunk keeps its gather */
        CHECK(!rad::arch::gather_taken(g4, 8, 0, 0));        /* not declared */
        CHECK(!rad::arch::gather_taken(g4, 20, 16, 0));      /* two passes */
        g4.wire_exact = 0;
        CHECK(rad::arch::gather_taken(g4, 25, 32, 0));       /* under the floor */
        CHECK(!rad::arch::gather_taken(g4, 26, 32, 0));      /* the ti8 wire's */
        rad::arch::Geom g2 = g4;
        g2.world = 2;
        for (int64_t T : { 1, 8, 25, 26, 205, 4096 })
            for (int64_t r6 : { 0, 2048 }) {
                const int64_t r = rad::arch::ar_wire_is_exact(g2, T) ? 2048 : r6;
                CHECK(rad::arch::gather_taken(g2, T, 2048, r6) == (r > 0 && T <= r));
            }
    }
    /* ...and the lossy wire at four declares no rotated write and no rotated gather form: the
     * exact ones stating `wire` 0 for the steps under the floor, and the tiered-int8 fused write
     * -- keyed on `ti8` 1, stating NO wire, over the decode and verify band -- for the steps that
     * wire carries. */
    {
        RadBuilder b4;
        RadBuildCtx c4 = build_ctx(0, world);
        c4.max_tok = 2048; c4.max_seqs = 8; c4.max_spec = 3; c4.max_ctx = 200000;
        c4.tp_wire_lossy = 1;
        c4.tp_wire_min_bytes = 128 * 1024;
        REQUIRE_EQ(qwen4exp_fp8::declare(&b4, &meta, &c4), RAD_OK);
        CHECK(count_op(b4, "ar_hc_write") > 0);
        CHECK(count_op(b4, "ar_gather_hc_write") > 0);
        int ti8_writes = 0;
        for (const RecOp& o : b4.ops) {
            if (o.op != "ar_hc_write" && o.op != "ar_gather_hc_write") continue;
            if (param(&o, "ts") != nullptr) continue;      /* the two-shot's prefill band, above */
            if (param(&o, "ti8") != nullptr) {
                /* The fused ti8 write: one per gated residual, keyed on `ti8` 1 with NO `wire`
                 * (the exact rows constrain `wire` 0 and cannot take it), banded to the decode
                 * and verify rows, stating the wire's floor so the entry mirrors the predicate. */
                REQUIRE(o.op == "ar_hc_write");
                ++ti8_writes;
                CHECK_EQ(pint(&o, "ti8"), 1);
                CHECK(param(&o, "wire") == nullptr);
                CHECK_EQ(pint(&o, "min_bytes"), c4.tp_wire_min_bytes);
                const RecParam* m = param(&o, "M");
                REQUIRE(m != nullptr);
                CHECK_EQ(m->ihi, c4.max_seqs * (1 + c4.max_spec));
                continue;
            }
            CHECK_EQ(pint(&o, "wire"), 0);
            const RecParam* m = param(&o, "M");
            REQUIRE(m != nullptr);
            CHECK_EQ(m->ihi, c4.max_seqs * (1 + c4.max_spec));
        }
        /* Both gated residuals of every layer take the fused ti8 write (mixer and MoE) -- AND
         * THE MTP HEAD HAS TWO OF ITS OWN. It declares the trunk's HyperConn::Config unchanged
         * (rad_block_mtp_hc.h's hc_attn/hc_mlp, `reduce` 1 as here), and a draft round is one row a
         * sequence, inside the ti8 band, so the same declare fires there. The head is declared
         * when the checkpoint carries one AND the deployment speculates (qwen4exp_fp8.cpp's
         * `nextn > 0 && g.max_spec > 0`), which is the case in this fixture. */
        const int mtp_layers = c4.max_spec > 0
                                   ? (int)atoll(rad_meta_gets(&meta, "mtp_num_hidden_layers", "0"))
                                   : 0;
        CHECK_EQ(ti8_writes, 2 * ((int)meta.n_layers + mtp_layers));
    }

    /* A WORLD THAT CANNOT REPLICATE -- not a multiple of the KV head count -- declares: qwen4exp
     * asks for the attention world (geom_from's `attn_world_ok`), so attention is served on the
     * largest multiple under it and the rest of the ranks compute none (the tp3 case below holds
     * the shapes). Nothing is rounded into a half head: the replication rule refuses an attention
     * world that is not a multiple, which geom_from's construction cannot produce. A plugin that
     * does not ask is refused at this world, by geom_from itself. */
    {
        RadBuilder b3;
        RadBuildCtx c3 = build_ctx(0, 3);
        c3.max_tok = 2048; c3.max_seqs = 8; c3.max_spec = 3; c3.max_ctx = 200000;
        CHECK_EQ(qwen4exp_fp8::declare(&b3, &meta, &c3), RAD_OK);
    }
    {
        rad::arch::Geom g3{};
        RadBuildCtx c3 = build_ctx(0, 3);
        c3.max_tok = 2048; c3.max_seqs = 8; c3.max_spec = 3; c3.max_ctx = 200000;
        CHECK_EQ(rad::arch::geom_from(g3, &meta, &c3, "bf16", RAD_BF16, /*arch_splits_ff=*/true), RAD_E_INVAL);
        CHECK_EQ(rad::arch::geom_from(g3, &meta, &c3, "bf16", RAD_BF16, /*arch_splits_ff=*/true,
                           /*attn_world_ok=*/true), RAD_OK);
        CHECK(g3.attn_zero == false);
        CHECK_EQ(g3.attn_world, 2);
    }

    /* ---- A LAYER THAT KEEPS EXPERTS PLAIN STAYS AT FOUR CLASSES. Two plain experts leave 510
     * quantised ones, four leave 508; either way the layer is served by `moe_gemm_q_mod4`, the
     * class being the expert's PLACE in the sort mod 4 (the plain ones sorted last), and at 510
     * classes 0 and 1 hold 128 experts and 2 and 3 hold 127 -- the declaration hands a table op's
     * first tables the remainder. The plain experts' extra tiles go to ranks 0 and 1: every rank
     * holds the same routed width, and the shared expert's extra block is rank 2's. */
    {
        const RadEncoding w4p = [] { RadEncoding e = rad_enc_affine(RAD_I4, RAD_BF16, 1, 128);
                                     rad_enc_copy_str(e.transform, "fwht128"); return e; }();
        const RadEncoding plain = rad_enc_plain(RAD_BF16);
        /* The four-class slices, [lo, hi) by rank and place mod 4. */
        const int64_t c4_lo[4][4] = { { 0, 512, 384, 256 }, { 256, 0, 512, 384 },
                                      { 384, 256, 0, 512 }, { 512, 384, 256, 0 } };
        const int64_t c4_hi[4][4] = { { 256, 640, 512, 384 }, { 384, 256, 640, 512 },
                                      { 512, 384, 256, 640 }, { 640, 512, 384, 256 } };
        for (int nprot : { 2, 4 }) {
            const std::vector<int> pe = nprot == 2 ? std::vector<int>{ 3, 10 }
                                                   : std::vector<int>{ 3, 10, 21, 40 };
            for (int r = 0; r < world; ++r) {
                RadBuilder bp;
                for (int e : pe) {
                    bp.encs.push_back({ "blk.1.ffn_gate_up_exps." + std::to_string(e) + ".weight",
                                        plain });
                    bp.encs.push_back({ "blk.1.ffn_down_exps." + std::to_string(e) + ".weight",
                                        plain });
                }
                bp.encs.push_back({ "ffn_gate_up_exps", w4p });
                bp.encs.push_back({ "ffn_down_exps", w4p });
                RadBuildCtx cp = build_ctx(r, world);
                cp.max_tok = 2048; cp.max_seqs = 8; cp.max_spec = 3; cp.max_ctx = 200000;
                REQUIRE_EQ(qwen4exp_fp8::declare(&bp, &meta, &cp), RAD_OK);
                const int64_t n_reg = ne_all - nprot;
                /* layer 1's quantised GEMMs, and nobody else's */
                int l1_ops = 0, other_ops = 0;
                for (const RecOp& o : bp.ops) {
                    if (o.op != "moe_gemm_q" && o.op != "moe_gemm_q_mod4") continue;
                    bool l1 = false;
                    for (rad_weight wh : o.w)
                        l1 = l1 || bp.weights[wh - 1].name.rfind("blk.1.", 0) == 0;
                    if (!l1) { CHECK_EQ(o.op, std::string("moe_gemm_q_mod4")); ++other_ops; continue; }
                    ++l1_ops;
                    CHECK_EQ(o.op, std::string("moe_gemm_q_mod4"));
                    CHECK_EQ(pint(&o, "n_expert"), n_reg);
                    CHECK_EQ(o.w.size(), (size_t)(2 * n_reg));
                    /* the four runs, read off the declaration: codes then scales, class by class,
                     * each class the places q, q + 4, ... -- 128, 128, 127, 127 at 510 */
                    size_t at = 0;
                    for (int q = 0; q < 4; ++q) {
                        const int64_t nq = (n_reg + 3 - q) / 4;
                        for (int half = 0; half < 2; ++half)
                            for (int64_t j = 0; j < nq && at < o.w.size(); ++j, ++at) {
                                const std::string& wn = bp.weights[o.w[at] - 1].name;
                                const int e = atoi(wn.c_str() + wn.find("_exps.") + 6);
                                int place = e;
                                for (int x : pe) place -= x < e ? 1 : 0;
                                CHECK_EQ(place, (int)(q + 4 * j));
                                CHECK((wn.find(".scale") != std::string::npos) == (half == 1));
                            }
                    }
                    CHECK_EQ(at, o.w.size());
                }
                CHECK_EQ(l1_ops, 2);
                CHECK(other_ops > 0);
                /* every quantised expert of layer 1 by its place: the class's slice */
                int seen = 0;
                for (const RecWeight& w : bp.weights) {
                    if (w.name.rfind("blk.1.ffn_down_exps.", 0) != 0) continue;
                    if (w.name.compare(w.name.size() - 7, 7, ".weight") != 0) continue;
                    if (w.d.dtype == RAD_BF16) continue;          /* the plain ones, below */
                    const int e = atoi(w.name.c_str() + 20);
                    int place = e;
                    for (int x : pe) place -= x < e ? 1 : 0;
                    CHECK(w.span_set);
                    CHECK_EQ(w.span_lo, c4_lo[r][place % 4]);
                    CHECK_EQ(w.span_hi, c4_hi[r][place % 4]);
                    ++seen;
                }
                CHECK_EQ(seen, (int)n_reg);
                /* the plain experts' tiles, by rank: 3, 3, 2, 2 */
                const int64_t p4_lo[4] = { 0, 192, 384, 512 },   p4_hi[4] = { 192, 384, 512, 640 };
                int pseen = 0;
                for (const RecWeight& w : bp.weights) {
                    if (w.name.rfind("blk.1.ffn_", 0) != 0 || w.d.dtype != RAD_BF16) continue;
                    if (w.name.find("_exps.") == std::string::npos) continue;
                    if (w.name.compare(w.name.size() - 7, 7, ".weight") != 0) continue;
                    CHECK(w.span_set);
                    CHECK_EQ(w.span_lo, p4_lo[r]);
                    CHECK_EQ(w.span_hi, p4_hi[r]);
                    ++pseen;
                }
                CHECK_EQ(pseen, 2 * nprot);
            }
        }
    }

    /* ---- THE PLAIN bf16 EXPERTS AT FOUR RANKS.
     *
     * They are declared beside the quantised ones by a SECOND grouped GEMM, over their own slice of
     * the same width, and that slice has its own rule: whole 64-wide output tiles, one range a rank,
     * uniform across the protected experts of a layer (their GEMM takes ONE table, so every entry
     * must have one geometry -- unlike the quantised experts, they do not alternate by parity).
     * The width was read off this rank's parity slices, which at two ranks is the model's width and
     * at four is not, so the rank took a number that was not its expert's width, and the check on
     * it refused the model on the ranks where that number was wrong -- two of four, which then
     * never arrived at the all-reduce's rendezvous and took the whole launch down with it.
     *
     * Ten tiles over four ranks is 3, 3, 2, 2: an UNEVEN share, still whole tiles, every tile owned
     * once. Ranks 0 and 1 compute 192 columns of every protected expert and ranks 2 and 3 compute
     * 128: the routed experts are split in four classes, so every rank holds the same routed
     * width, and rank 2 holds the shared expert's extra block (shared_place). Two protected
     * experts, as the production recipe's pairs have it. */
    {
        const RadEncoding w4p = [] { RadEncoding e = rad_enc_affine(RAD_I4, RAD_BF16, 1, 128);
                                     rad_enc_copy_str(e.transform, "fwht128"); return e; }();
        const RadEncoding plain = rad_enc_plain(RAD_BF16);
        /* [lo, hi) of the plain expert's columns, per rank -- literal, for the reason given above.
         * The layer is served at four classes, so the extra tiles are cut by rank: 3, 3, 2, 2. */
        const int64_t p_lo[4] = { 0,   192, 384, 512 };
        const int64_t p_hi[4] = { 192, 384, 512, 640 };
        for (int r = 0; r < world; ++r) {
            RadBuilder bp;
            bp.encs = { { "blk.1.ffn_gate_up_exps.3.weight", plain },
                        { "blk.1.ffn_down_exps.3.weight", plain },
                        { "blk.1.ffn_gate_up_exps.10.weight", plain },
                        { "blk.1.ffn_down_exps.10.weight", plain },
                        { "ffn_gate_up_exps", w4p }, { "ffn_down_exps", w4p } };
            RadBuildCtx cp = build_ctx(r, world);
            cp.max_tok = 2048; cp.max_seqs = 8; cp.max_spec = 3; cp.max_ctx = 200000;
            REQUIRE_EQ(qwen4exp_fp8::declare(&bp, &meta, &cp), RAD_OK);
            const int64_t wp = p_hi[r] - p_lo[r];
            int seen = 0;
            for (const RecWeight& w : bp.weights) {
                if (w.name.rfind("blk.1.ffn_gate_up_exps.", 0) != 0 &&
                    w.name.rfind("blk.1.ffn_down_exps.", 0) != 0) continue;
                if (w.d.dtype != RAD_BF16) continue;      /* only the plain ones are in scope */
                if (w.name.compare(w.name.size() - 7, 7, ".weight") != 0) continue;
                CHECK(w.span_set);
                CHECK_EQ(w.span_lo, p_lo[r]);
                CHECK_EQ(w.span_hi, p_hi[r]);
                ++seen;
            }
            /* Both projections of both protected experts. */
            CHECK_EQ(seen, 4);
            /* The gate/up GEMM is as wide as this rank's share, doubled for the stacked pair, and
             * the down GEMM's K is that share: the partial this rank contributes. */
            int gu_ok = 0, dn_ok = 0;
            for (const RecOp& o : bp.ops) {
                if (o.op != "moe_gemm") continue;
                if (pint(&o, "N") == 2 * wp && pint(&o, "n_expert") == 2) ++gu_ok;
                if (pint(&o, "K") == wp && pint(&o, "n_expert") == 2) ++dn_ok;
            }
            CHECK_EQ(gu_ok, 1);
            CHECK_EQ(dn_ok, 1);
        }
    }
}

/* ==================================================================== media */
namespace {

/* The fixture above, with what a Qwen3.8 container adds for pictures: the interleaved M-RoPE of
 * its text config and a vision tower cut to TWO blocks at the real widths, which is enough to see
 * a block repeat and short enough to read. */
const char* k_vl_keys[] = {
    "qwen35.full_attention_interval",
    "qwen35.rope.dimension_count",
    "qwen35.ssm.state_size",
    "qwen35.ssm.group_count",
    "qwen35.ssm.time_step_rank",
    "qwen35.ssm.inner_size",
    "qwen35.ssm.conv_kernel",
    "rope_parameters.mrope_section",
    "rope_parameters.mrope_interleaved",
    "vision_config.depth",
    "vision_config.hidden_size",
    "vision_config.num_heads",
    "vision_config.intermediate_size",
    "vision_config.patch_size",
    "vision_config.temporal_patch_size",
    "vision_config.in_channels",
    "vision_config.spatial_merge_size",
    "vision_config.out_hidden_size",
    "vision_config.num_position_embeddings",
    "vision_config.deepstack_visual_indexes",
    "vision_config.hidden_act",
};
const char* k_vl_vals[] = { "4", "64", "128", "16", "48", "6144", "4",
                            "11 11 10", "1",
                            "2", "1152", "16", "4304", "16", "2", "3", "2", "5120", "2304", "",
                            "gelu_pytorch_tanh" };

RadModelMeta qwen35_vl_meta() {
    RadModelMeta m = qwen35_meta();
    m.n_kv   = (int)(sizeof(k_vl_keys) / sizeof(k_vl_keys[0]));
    m.kv_key = k_vl_keys;
    m.kv_val = k_vl_vals;
    return m;
}

RadBuildCtx vl_ctx(int64_t patches) {
    RadBuildCtx c = build_ctx();
    c.max_enc_patches = patches;
    return c;
}

const RecOp* issued_op(const RadBuilder& b, const RadCtx& c, const std::string& name, int nth = 0) {
    for (const auto& i : c.issues) {
        const RecOp* o = b.op_of(i.op);
        if (o && o->op == name && nth-- == 0) return o;
    }
    return nullptr;
}
const RecIssue* issue_of(const RadBuilder& b, const RadCtx& c, const std::string& name,
                         int nth = 0) {
    for (const auto& i : c.issues) {
        const RecOp* o = b.op_of(i.op);
        if (o && o->op == name && nth-- == 0) return &i;
    }
    return nullptr;
}

}  /* namespace */

/* THREE RANKS OVER TWO KV HEADS: the attention world is 2 (rad_arch.h), rank 2 computes no
 * attention -- a `fill` of its output wire and a zero KV group -- and the delta net's 16 K heads
 * go 5, 5, 6 with the V heads at the same multiple, the extra head on the rank without attention
 * -- declared as spans of the container, nothing padded. */
TEST(flashnext_tp3_zeroes_the_third_ranks_attention_and_splits_gdn_heads_unevenly) {
    RadModelMeta meta = qwen4exp_meta();
    const int      world     = 3;
    const int64_t  n_head    = meta.n_head;       /* 24 */
    const int64_t  n_head_kv = meta.n_head_kv;    /* 2: neither divides 3 nor divides into it */
    const int64_t  head_dim  = meta.head_dim;     /* 256 */
    const int64_t  nk = atoll(rad_meta_gets(&meta, "linear_num_key_heads", "0"));     /* 16 */
    const int64_t  nv = atoll(rad_meta_gets(&meta, "linear_num_value_heads", "0"));   /* 48 */
    const int64_t  hk = atoll(rad_meta_gets(&meta, "linear_key_head_dim", "0"));      /* 128 */
    const int64_t  hv = atoll(rad_meta_gets(&meta, "linear_value_head_dim", "0"));    /* 128 */
    REQUIRE(n_head_kv < world && world % n_head_kv != 0);
    REQUIRE(nk % world != 0);
    const int attn_world = (int)(n_head_kv * (world / n_head_kv));   /* 2 */

    const int lfull = 3;
    const std::string kq = "blk." + std::to_string(lfull) + ".attn_k.weight";
    const std::string kv = "blk." + std::to_string(lfull) + ".attn_v.weight";
    const std::string qg = "blk." + std::to_string(lfull) + ".attn_qg.weight";
    const std::string oo = "blk." + std::to_string(lfull) + ".attn_output.weight";

    RadBuilder b[world];
    RadBuildCtx  c[world];
    for (int r = 0; r < world; ++r) {
        c[r] = build_ctx(r, world);
        c[r].max_tok  = 2048;
        c[r].max_seqs = 8;
        c[r].max_spec = 3;
        c[r].max_ctx  = 200000;
        REQUIRE_EQ(qwen4exp_fp8::declare(&b[r], &meta, &c[r]), RAD_OK);
    }

    /* EVERY RANK DECLARES THE SAME KV GROUPS IN THE SAME ORDER: the scheduler indexes groups by
     * position and one block table serves every rank. The OPS are each rank's own -- issue walks
     * a rank's program -- and the attention ranks declare the same ops as each other. */
    for (int r = 1; r < world; ++r) {
        REQUIRE_EQ(b[r].kv_groups.size(), b[0].kv_groups.size());
        for (size_t g = 0; g < b[0].kv_groups.size(); ++g) {
            CHECK_EQ(b[r].kv_groups[g].name, b[0].kv_groups[g].name);
            CHECK_EQ(b[r].kv_groups[g].d.kind, b[0].kv_groups[g].d.kind);
        }
        if (r < attn_world) {
            REQUIRE_EQ(b[r].ops.size(), b[0].ops.size());
            for (size_t i = 0; i < b[0].ops.size(); ++i) CHECK_EQ(b[r].ops[i].op, b[0].ops[i].op);
        }
    }

    std::vector<std::pair<int64_t, int64_t>> k_span((size_t)world);   /* each rank's K heads, [lo, hi) */
    for (int r = 0; r < world; ++r) {
        const bool zero = r >= attn_world;
        CHECK_EQ(b[r].kv_groups[0].d.n_head_kv, 1);
        /* THE ATTENTION-ZERO RANK COMPUTES NO ATTENTION: no attention op, no projection weight,
         * a `fill` of its output wire, and no cache carved for the attention group. */
        if (zero) {
            CHECK(find_op(b[r], "attn_paged") == nullptr);
            CHECK(find_op(b[r], "kv_store") == nullptr);
            CHECK(find_op(b[r], "fill") != nullptr);
            CHECK(find_w(b[r], kq) == nullptr);
            CHECK(find_w(b[r], qg) == nullptr);
            CHECK(find_w(b[r], oo) == nullptr);
            CHECK(b[r].kv_groups[0].zero);
            /* The all-reduce it still joins, and the indexer it still runs. */
            CHECK(find_op(b[r], "qsa_select") != nullptr);
        } else {
            CHECK(!b[r].kv_groups[0].zero);
            CHECK(find_op(b[r], "fill") == nullptr);
        }
        /* (1) ATTENTION: every attention rank the two-rank geometry -- 12 heads, one KV head,
         * gqa 12. */
        const RecOp* at = find_op(b[r], "attn_paged");
        if (!zero) {
            REQUIRE(at != nullptr);
            CHECK_EQ(pint(at, "n_head"), n_head / attn_world);
            CHECK_EQ(pint(at, "gqa"), n_head / attn_world);
        }
        /* (2) THE PROJECTIONS: the span of this rank's heads in the container. */
        for (const std::string& wn : {kq, kv}) {
            if (zero) break;
            const RecWeight* w = find_w(b[r], wn);
            REQUIRE(w != nullptr);
            CHECK_EQ(w->d.shape[0], head_dim);
            CHECK(w->span_set);
            const int ar = zero ? attn_world - 1 : r;
            CHECK_EQ(w->span_lo, (int64_t)ar * head_dim);
            CHECK_EQ(w->span_hi, w->span_lo + head_dim);
        }
        if (!zero) {
            const RecWeight* w = find_w(b[r], qg);
            REQUIRE(w != nullptr);
            const int ar = zero ? attn_world - 1 : r;
            const int64_t qg_rows = 2 * (n_head / attn_world) * head_dim;
            CHECK_EQ(w->d.shape[0], qg_rows);
            CHECK(w->span_set);
            CHECK_EQ(w->span_lo, (int64_t)ar * qg_rows);
            const RecWeight* o = find_w(b[r], oo);
            REQUIRE(o != nullptr);
            CHECK_EQ(o->d.shard, RAD_SHARD_COL);
            CHECK(o->span_set);
            CHECK_EQ(o->span_lo, (int64_t)ar * (n_head / attn_world) * head_dim);
        }
        /* (3) THE DELTA NET: 5, 5, 6 K heads and 15, 15, 18 V heads, real on every rank, as
         * per-part spans of [q|k|v|z] and of the conv channels, a one-span of A_log. */
        const int64_t base = nk / world, rem = nk % world;
        /* The extra head goes to the rank without attention first (rad_arch.h remainder_place):
         * rank 2 takes 6, ranks 0 and 1 take 5 each. */
        const int64_t pl   = r >= attn_world ? r - attn_world : (world - attn_world) + r % attn_world;
        const int64_t my_k = base + (pl < rem ? 1 : 0);
        const int64_t k0   = pl * base + (pl < rem ? pl : rem);
        const int64_t my_v = (nv / nk) * my_k, v0 = (nv / nk) * k0;
        const RecWeight* in = find_w(b[r], "blk.0.ssm_inz.weight");
        REQUIRE(in != nullptr);
        REQUIRE_EQ(in->d.n_row_parts, 4);
        CHECK_EQ(in->d.row_parts[0], my_k * hk);
        CHECK_EQ(in->d.row_parts[2], my_v * hv);
        REQUIRE_EQ(in->n_part_spans, 4);
        CHECK_EQ(in->part_lo[0], k0 * hk);
        CHECK_EQ(in->part_lo[1], k0 * hk);
        CHECK_EQ(in->part_lo[2], v0 * hv);
        CHECK_EQ(in->part_lo[3], v0 * hv);
        CHECK_EQ(in->part_total[0], nk * hk);
        CHECK_EQ(in->part_total[2], nv * hv);
        k_span[(size_t)r] = { in->part_lo[0] / hk, in->part_hi[0] / hk };
        const RecWeight* cv = find_w(b[r], "blk.0.ssm_conv1d.weight");
        REQUIRE(cv != nullptr);
        REQUIRE_EQ(cv->n_part_spans, 3);
        CHECK_EQ(cv->part_lo[2], v0 * hv);
        CHECK_EQ(cv->part_hi[2], (v0 + my_v) * hv);
        const RecWeight* al = find_w(b[r], "blk.0.ssm_a_log");
        REQUIRE(al != nullptr);
        CHECK_EQ(al->d.shape[0], my_v);
        CHECK(al->span_set);
        CHECK_EQ(al->span_lo, v0);
        CHECK_EQ(al->span_hi, v0 + my_v);
        const RecWeight* ow = find_w(b[r], "blk.0.ssm_out.weight");
        REQUIRE(ow != nullptr);
        CHECK_EQ(ow->d.shard, RAD_SHARD_COL);
        CHECK(ow->span_set);
        CHECK_EQ(ow->span_lo, v0 * hv);
        CHECK_EQ(ow->span_hi, (v0 + my_v) * hv);
        /* The GDN state group holds this rank's V heads, uneven across ranks. */
        bool seen = false;
        for (const auto& g : b[r].kv_groups)
            if (g.name == "kv_gdn_state") { seen = true; CHECK_EQ(g.d.n_head_kv, (int)my_v); }
        CHECK(seen);
    }
    /* The three ranks' K heads, read back from the declared spans, are the container's 16, each
     * exactly once. */
    {
        std::vector<int> owner((size_t)nk, -1);
        for (int r = 0; r < world; ++r)
            for (int64_t h = k_span[(size_t)r].first; h < k_span[(size_t)r].second; ++h) {
                REQUIRE(h >= 0 && h < nk);
                CHECK_EQ(owner[(size_t)h], -1);
                owner[(size_t)h] = r;
            }
        for (int64_t h = 0; h < nk; ++h) CHECK(owner[(size_t)h] >= 0);
    }
}

TEST(a_vision_container_declares_the_tower_when_the_engine_asks_for_it) {
    /* No encoder budget: the tower is not declared, whatever the container carries. */
    {
        RadBuilder b;
        RadModelMeta meta = qwen35_vl_meta();
        RadBuildCtx  ctx  = vl_ctx(0);
        CHECK_OK(qwen35_bf16::declare(&b, &meta, &ctx));
        CHECK(b.encoder_name.empty());
        CHECK(find_w(b, "v.patch.weight") == nullptr);
        CHECK_EQ(count_op(b, "scatter_rows"), 0);
    }
    RadBuilder b;
    RadModelMeta meta = qwen35_vl_meta();
    RadBuildCtx  ctx  = vl_ctx(1024);
    CHECK_OK(qwen35_bf16::declare(&b, &meta, &ctx));

    CHECK_EQ(b.encoder_name, std::string("vision"));
    CHECK_EQ(b.encoder.modalities, (uint32_t)(RAD_MM_IMAGE | RAD_MM_VIDEO));
    CHECK_EQ(b.encoder.patch_dim, 3 * 2 * 16 * 16);
    CHECK_EQ(b.encoder.merge, 4);
    CHECK_EQ(b.encoder.max_patches, 1024);
    CHECK_EQ(b.encoder.n_embd, 5120);
    const RecBuf* out = find_b(b, "v.out");
    REQUIRE(out != nullptr);
    CHECK_EQ(out->d.shape[0], 256);
    CHECK_EQ(out->d.shape[1], 5120);

    /* 3 stem + 12 a block + 6 merger, every one mapped from the checkpoint's model.visual.*. */
    int nv = 0;
    for (const auto& w : b.weights)
        if (w.name.rfind("v.", 0) == 0) {
            ++nv;
            CHECK(find_map(b, w.name) != nullptr);
            CHECK_EQ(w.d.shard, (int)RAD_SHARD_NONE);
        }
    CHECK_EQ(nv, 3 + 12 * 2 + 6);
    const RecMap* qkv = find_map(b, "v.blk.1.qkv.weight");
    REQUIRE(qkv != nullptr);
    REQUIRE_EQ(qkv->src.size(), (size_t)1);
    CHECK_EQ(qkv->src[0], std::string("model.visual.blocks.1.attn.qkv.weight"));

    /* The tower's rotary is the 2-D one, half the 72-wide head a side. */
    int axial = 0;
    for (const auto& o : b.ops)
        if (o.op == "rope" && pstr(&o, "mode") == "axial") {
            ++axial;
            CHECK_EQ(pstr(&o, "sections"), std::string("18 18"));
            CHECK_EQ(pint(&o, "head_dim"), 72);
        }
    CHECK_EQ(axial, 2);
    /* And the language model's is the interleaved M-RoPE, with the checkpoint's sections. */
    int im = 0;
    for (const auto& o : b.ops)
        if (o.op == "rope" && pstr(&o, "mode") == "imrope") {
            ++im;
            CHECK_EQ(pstr(&o, "sections"), std::string("11 11 10"));
            CHECK_EQ(pint(&o, "rotary_dim"), 64);
        }
    CHECK_EQ(im, 4);
    CHECK_EQ(count_op(b, "scatter_rows"), 1);

    /* A sizing declare sizes the tower and does not declare it to the core. */
    RadBuilder bp;
    RadBuildCtx cp = ctx;
    cp.shape_probe = 1;
    CHECK_OK(qwen35_bf16::declare(&bp, &meta, &cp));
    CHECK(bp.encoder_name.empty());
    CHECK(find_w(bp, "v.patch.weight") != nullptr);
}

TEST(an_encoder_pass_issues_the_tower_and_nothing_else) {
    RadBuilder b;
    RadModelMeta meta = qwen35_vl_meta();
    RadBuildCtx  ctx  = vl_ctx(1024);
    CHECK_OK(qwen35_bf16::declare(&b, &meta, &ctx));

    /* Two segments of 8 x 8 patches: two pictures, or two temporal groups of one video. */
    static uint16_t pix[128 * 1536];
    static int32_t  coord[4 * 128];
    static const int32_t cu[] = { 0, 64, 128 };
    RadBatch batch{};
    batch.enc         = 1;
    batch.enc_n_patch = 128;
    batch.enc_pixels  = pix;
    batch.enc_coord   = coord;
    batch.enc_n_seg   = 2;
    batch.enc_cu      = cu;
    batch.enc_max_seg = 64;
    RadCtx c; c.b = &b; c.rank = 0; c.world = 1; c.batch = &batch;
    qwen35_bf16::step(&c, &batch);
    CHECK(c.step_fail.empty());

    std::vector<std::string> want = { "gemm_nt_bias", "grid_embed" };
    for (int l = 0; l < 2; ++l)
        for (const char* s : { "layernorm", "gemm_nt_bias", "rope", "attn_dense", "gemm_nt_bias",
                               "layernorm", "gemm_nt_bias", "gemm_nt_bias" })
            want.push_back(s);
    for (const char* s : { "layernorm", "gemm_nt_bias", "gemm_nt_bias" }) want.push_back(s);
    CHECK_EQ(join(issued_ops(b, c)), join(want));

    /* The merger runs over merged rows: a quarter of the patches. */
    const RecIssue* last = &c.issues.back();
    CHECK_EQ(last->n, 32);
    /* The attention reads the pass's segment boundaries, and q, k, v as column slices. */
    const RecIssue* at = issue_of(b, c, "attn_dense");
    REQUIRE(at != nullptr);
    REQUIRE_EQ(at->opd.size(), (size_t)5);
    CHECK_EQ(at->opd[0].cols, 1152);
    CHECK_EQ(at->opd[1].offset, 1152);
    CHECK_EQ(at->opd[2].offset, 2304);
    CHECK(at->opd[3].raw == cu);
    CHECK_EQ(at->opd[3].rows, 3);
    /* The rotary reads the row and column planes, the grid embedding all four. */
    const RecIssue* ro = issue_of(b, c, "rope");
    REQUIRE(ro != nullptr);
    CHECK(ro->opd[1].raw == coord);
    CHECK_EQ(ro->opd[1].rows, 2);
    CHECK_EQ(ro->opd[1].cols, 128);
    const RecIssue* ge = issue_of(b, c, "grid_embed");
    REQUIRE(ge != nullptr);
    CHECK_EQ(ge->opd[2].rows, 4);

    /* A pass larger than the tower was declared for fails the step rather than overrunning. */
    RadCtx c2; c2.b = &b; c2.rank = 0; c2.world = 1;
    RadBatch big = batch;
    big.enc_n_patch = 2048;
    c2.batch = &big;
    qwen35_bf16::step(&c2, &big);
    CHECK(!c2.step_fail.empty());
    CHECK(c2.issues.empty());
}

TEST(a_step_with_pictures_scatters_their_rows_and_rotates_by_three_components) {
    RadBuilder b;
    RadModelMeta meta = qwen35_vl_meta();
    RadBuildCtx  ctx  = vl_ctx(1024);
    CHECK_OK(qwen35_bf16::declare(&b, &meta, &ctx));

    /* A prefill chunk whose tokens 4..11 are one picture's rows. */
    static int32_t rope[3 * 64];
    static const int32_t rows[] = { 4, 5, 6, 7, 8, 9, 10, 11 };
    static uint16_t embd[8 * 5120];
    RadBatch batch = prefill_batch();
    batch.rope_pos   = rope;
    batch.rope_mixed = 1;
    batch.n_mm_rows  = 8;
    batch.mm_rows    = rows;
    batch.mm_embd    = embd;
    RadCtx c; c.b = &b; c.rank = 0; c.world = 1; c.batch = &batch;
    qwen35_bf16::step(&c, &batch);
    CHECK(c.step_fail.empty());

    const std::vector<std::string> ops = issued_ops(b, c);
    REQUIRE(ops.size() > 2);
    CHECK_EQ(ops[0], std::string("embed_lookup"));
    CHECK_EQ(ops[1], std::string("scatter_rows"));
    const RecIssue* sc = issue_of(b, c, "scatter_rows");
    REQUIRE(sc != nullptr);
    CHECK_EQ(sc->n, 8);
    CHECK(sc->opd[0].raw == embd);
    CHECK_EQ(sc->opd[0].rows, 8);
    CHECK_EQ(sc->opd[0].cols, 5120);
    CHECK(sc->opd[1].raw == rows);
    CHECK_EQ(sc->opd[2].rows, 64);

    /* Every language-model rotary takes the [3, T] planes. */
    int n = 0;
    for (const auto& i : c.issues) {
        const RecOp* o = b.op_of(i.op);
        if (!o || o->op != "rope" || pstr(o, "mode") != "imrope") continue;
        ++n;
        CHECK(i.opd[1].raw == rope);
        CHECK_EQ(i.opd[1].rows, 3);
        CHECK_EQ(i.opd[1].cols, 64);
    }
    CHECK_EQ(n, 4);

    /* A text-only step on the same program: no scatter, and one position a token. */
    RadCtx ct; ct.b = &b; ct.rank = 0; ct.world = 1;
    static const int32_t pos[] = { 90, 91, 92, 93 };
    RadBatch text = decode_batch();
    text.positions = pos;
    ct.batch = &text;
    qwen35_bf16::step(&ct, &text);
    CHECK(ct.step_fail.empty());
    CHECK(issued_op(b, ct, "scatter_rows") == nullptr);
    for (const auto& i : ct.issues) {
        const RecOp* o = b.op_of(i.op);
        if (!o || o->op != "rope") continue;
        CHECK(i.opd[1].raw == pos);
        CHECK_EQ(i.opd[1].cols, 0);
    }
}

namespace {
/* The Flash-Next fixture with its vision tower and its interleaved M-RoPE. */
std::vector<const char*> q4vl_keys, q4vl_vals;
RadModelMeta qwen4exp_vl_meta() {
    RadModelMeta m = qwen4exp_meta();
    if (q4vl_keys.empty()) {
        q4vl_keys.assign(m.kv_key, m.kv_key + m.n_kv);
        q4vl_vals.assign(m.kv_val, m.kv_val + m.n_kv);
        for (int i = 7; i < (int)(sizeof(k_vl_keys) / sizeof(k_vl_keys[0])); ++i) {
            q4vl_keys.push_back(k_vl_keys[i]);
            /* Flash-Next's tower emits rows at its own 2560, not the 27B's 5120. */
            q4vl_vals.push_back(std::strcmp(k_vl_keys[i], "vision_config.out_hidden_size") ? k_vl_vals[i]
                                                                                           : "2560");
        }
    }
    m.n_kv   = (int)q4vl_keys.size();
    m.kv_key = q4vl_keys.data();
    m.kv_val = q4vl_vals.data();
    return m;
}
}  /* namespace */

TEST(a_sizing_declare_with_a_vision_tower_is_the_same_graph) {
    RadModelMeta meta = qwen4exp_vl_meta();
    /* A serving configuration: fp8 cache, the lossy wire, three MTP rounds -- and every level the
     * engine sizes below a 2048-token chunk. */
    for (int world : { 1, 2 }) for (int lossy : { 0, 1 }) for (int64_t R : { 256, 1024 }) {
        for (int rank = 0; rank < world; ++rank) {
            RadBuildCtx c = build_ctx(rank, world);
            c.max_tok  = 2048;
            c.max_seqs = 8;
            c.max_spec = 3;
            c.max_ctx  = 200000;
            c.max_enc_patches = 16384;
            c.kv_dtype = RAD_F8E4M3;
            c.tp_wire_lossy = lossy;
            c.tp_wire_min_bytes = 64 * 1024;
            RadBuilder full;
            REQUIRE_EQ(qwen4exp_fp8::declare(&full, &meta, &c), RAD_OK);
            CHECK_EQ(full.encoder_name, std::string("vision"));
            RadBuildCtx p = c;
            p.max_tok = R;
            p.shape_probe = 1;
            RadBuilder small;
            REQUIRE_EQ(qwen4exp_fp8::declare(&small, &meta, &p), RAD_OK);
            CHECK(small.encoder_name.empty());
            size_t first = 0;
            while (first < full.ops.size() && first < small.ops.size() &&
                   full.ops[first].op == small.ops[first].op)
                ++first;
            if (first < full.ops.size() || first < small.ops.size())
                fprintf(stderr, "    world %d rank %d lossy %d R %lld: %zu ops vs %zu, first "
                                "difference at %zu ('%s' vs '%s')\n", world, rank, lossy,
                        (long long)R, full.ops.size(), small.ops.size(),
                        first, first < full.ops.size() ? full.ops[first].op.c_str() : "-",
                        first < small.ops.size() ? small.ops[first].op.c_str() : "-");
            REQUIRE_EQ(small.ops.size(), full.ops.size());
            CHECK_EQ(first, full.ops.size());
            /* And every FIXED parameter the real declare's, the tower's included: the engine runs
             * the real declare's kernels at a level, and only the ranged row counts may differ. */
            int fixed_differ = 0;
            for (size_t i = 0; i < full.ops.size(); ++i) {
                REQUIRE_EQ(small.ops[i].p.size(), full.ops[i].p.size());
                for (size_t k = 0; k < full.ops[i].p.size(); ++k) {
                    const RecParam& a = full.ops[i].p[k];
                    const RecParam& q = small.ops[i].p[k];
                    if (a.kind == RAD_P_RANGE) continue;
                    const bool cap = (full.ops[i].op == "qsa_work" && a.key == "work") ||
                                     (full.ops[i].op == "attn_paged_gate_quant" &&
                                      a.key == "max_seqs");
                    if (cap && q.ival <= a.ival) continue;
                    if (a.ival != q.ival || a.sval != q.sval || a.dval != q.dval) {
                        fprintf(stderr, "    op %zu '%s' param '%s': %lld real, %lld at %lld\n", i,
                                full.ops[i].op.c_str(), a.key.c_str(), a.ival, q.ival,
                                (long long)R);
                        ++fixed_differ;
                    }
                }
            }
            CHECK_EQ(fixed_differ, 0);
            /* A level shrinks a buffer's ROWS and nothing else: its other extents are the real
             * declare's, or the level's layout is not the real one's with fewer rows. */
            REQUIRE_EQ(small.bufs.size(), full.bufs.size());
            for (size_t i = 0; i < full.bufs.size(); ++i) {
                const RadBufDecl& f = full.bufs[i].d;
                const RadBufDecl& q = small.bufs[i].d;
                CHECK_EQ(q.rank, f.rank);
                for (uint32_t d = 1; d < f.rank && d < q.rank; ++d) {
                    if (q.shape[d] != f.shape[d])
                        fprintf(stderr, "    '%s' extent %u: %lld real, %lld at %lld\n",
                                full.bufs[i].name.c_str(), d, (long long)f.shape[d],
                                (long long)q.shape[d], (long long)R);
                    CHECK_EQ(q.shape[d], f.shape[d]);
                }
                CHECK(q.shape[0] <= f.shape[0]);
            }
        }
    }
}

/* THE PER-EXPERT TAP KEEPS EACH EXPERT'S GRAM WHOLE. CalibExperts stores only the upper triangle
 * of each expert's Gram, packed, and a slip in the packing would put one expert's entries into
 * another's or transpose a row into a column -- every file would still be k x k and symmetric. So
 * two passes of distinct symmetric Grams go in, and each expert must come back as the sum of its
 * own two, entry for entry, at a width that is not a multiple of anything. */
TEST(the_per_expert_tap_keeps_each_experts_gram_whole) {
    const int64_t ne = 5, k = 7;
    rad::arch::CalibExperts ce;
    ce.init(ne, k);
    std::vector<float> want((size_t)(ne * k * k), 0.0f);
    for (int pass = 0; pass < 2; ++pass) {
        std::vector<float> full((size_t)(ne * k * k));
        for (int64_t e = 0; e < ne; ++e)
            for (int64_t i = 0; i < k; ++i)
                for (int64_t j = 0; j < k; ++j) {
                    const int64_t lo = std::min(i, j), hi = std::max(i, j);
                    const float v = (float)(1000 * e + 31 * lo + hi + 7 * pass);
                    full[(size_t)((e * k + i) * k + j)] = v;
                    want[(size_t)((e * k + i) * k + j)] += v;
                }
        ce.add(full.data());
    }
    std::vector<float> got((size_t)(k * k));
    int bad = 0;
    for (int64_t e = 0; e < ne; ++e) {
        ce.unpack(e, got.data());
        for (int64_t x = 0; x < k * k; ++x) bad += got[(size_t)x] != want[(size_t)(e * k * k + x)];
    }
    CHECK_EQ(bad, 0);
}

/* ==================================================================== LFM2 */
namespace {

/* d1-3B's graph cut to four layers: conv, conv, attention, conv -- an irregular schedule the
 * plugin must read, not derive. A VL checkpoint (it has a text_config), tied head. */
const char* k_lfm2_keys[] = { "text_config.num_hidden_layers", "layer_types", "conv_L_cache",
                              "tie_word_embeddings" };
const char* k_lfm2_vals[] = { "4", "conv conv full_attention conv", "3", "true" };

RadModelMeta lfm2_meta(int n_kv = 4) {
    RadModelMeta m{};
    m.arch_id = "lfm2"; m.name = "test-lfm2"; m.quant = "";
    m.n_layers = 4; m.n_embd = 64; m.n_head = 4; m.n_head_kv = 1; m.head_dim = 16;
    m.n_ff = 128; m.n_vocab = 512; m.n_ctx_train = 32768;
    m.rms_eps = 1e-5f; m.rope_theta = 1e6f; m.rope_scale = 1.0f;
    m.n_kv = n_kv; m.kv_key = k_lfm2_keys; m.kv_val = k_lfm2_vals;
    return m;
}

std::vector<std::string> lfm2_layer_ops(bool attention) {
    std::vector<std::string> v = { "rmsnorm" };
    if (attention) {
        for (const char* s : { "gemm_nt", "gemm_nt", "gemm_nt", "rmsnorm", "rmsnorm", "rope",
                               "rope", "attn_paged", "kv_store", "gemm_nt" })
            v.push_back(s);
    } else {
        for (const char* s : { "gemm_nt", "mul", "causal_conv1d", "mul", "gemm_nt" })
            v.push_back(s);
    }
    v.push_back("add");
    append(v, mlp_ops(false));
    return v;
}

}  /* namespace */

TEST(lfm2_declares_the_checkpoints_own_schedule) {
    RadBuilder b;
    RadModelMeta meta = lfm2_meta();
    RadBuildCtx ctx = build_ctx();
    CHECK_OK(lfm2_bf16::declare(&b, &meta, &ctx));

    std::vector<std::string> want = { "embed_lookup" };
    for (bool att : { false, false, true, false }) append(want, lfm2_layer_ops(att));
    for (const char* s : { "gather_rows", "rmsnorm", "logits_gemm" }) want.push_back(s);
    CHECK_EQ(join(op_names(b)), join(want));

    /* Two state groups: paged KV bound to the one attention layer, and a conv window of
     * n_embd channels and the checkpoint's width bound to the other three. */
    REQUIRE(b.kv_groups.size() == 2);
    CHECK_EQ(b.kv_groups[0].d.kind, (int)RAD_KV_FULL);
    CHECK_EQ(b.kv_groups[1].d.kind, (int)RAD_KV_CONV);
    CHECK_EQ(b.kv_groups[1].d.conv_width, (int64_t)3);
    CHECK_EQ(b.kv_groups[1].d.n_head_kv * b.kv_groups[1].d.head_dim, (int64_t)64);
    REQUIRE(b.binds.size() == 4);
    for (const auto& bd : b.binds)
        CHECK_EQ(bd.second, bd.first == 2 ? (rad_kvgroup)1 : (rad_kvgroup)2);

    /* A plain RMSNorm at the checkpoint's epsilon, NeoX over the whole head. */
    const RecOp* norm = find_op(b, "rmsnorm");
    CHECK_NEAR(pflt(norm, "eps"), 1e-5, 1e-9);
    CHECK_EQ(param(norm, "wadd") ? pflt(norm, "wadd") : 0.0, 0.0);
    CHECK_EQ(pstr(find_op(b, "rope"), "mode"), "neox");
    CHECK_EQ(pint(find_op(b, "rope"), "rotary_dim"), 16);
    CHECK_EQ(pint(find_op(b, "attn_paged"), "gqa"), 4);
    CHECK_EQ(pint(find_op(b, "causal_conv1d"), "width"), 3);

    /* The VL checkpoint's names, and a tied head read from the embedding when there is no
     * lm_head of its own. */
    const RecMap* in = find_map(b, "blk.0.conv_in.weight");
    REQUIRE(in != nullptr);
    CHECK_EQ(in->src[0], "model.language_model.layers.0.conv.in_proj.weight");
    const RecMap* head = find_map(b, "output.weight");
    REQUIRE(head != nullptr && head->src.size() == 2);
    CHECK_EQ(head->src[0], "lm_head.weight");
    CHECK_EQ(head->src[1], "model.language_model.embed_tokens.weight");
}

TEST(lfm2_text_checkpoint_keeps_its_names_under_model) {
    /* No text_config: a text-only LFM2, whose layers sit under `model.` */
    static const char* keys[] = { "layer_types", "conv_L_cache" };
    static const char* vals[] = { "conv conv full_attention conv", "3" };
    RadBuilder b;
    RadModelMeta meta = lfm2_meta();
    meta.n_kv = 2; meta.kv_key = keys; meta.kv_val = vals;
    RadBuildCtx ctx = build_ctx();
    CHECK_OK(lfm2_bf16::declare(&b, &meta, &ctx));
    const RecMap* q = find_map(b, "blk.2.attn_q.weight");
    REQUIRE(q != nullptr);
    CHECK_EQ(q->src[0], "model.layers.2.self_attn.q_proj.weight");
}

TEST(lfm2_refuses_what_it_does_not_serve) {
    {
        RadBuilder b;
        RadModelMeta meta = lfm2_meta(1);   /* no layer_types */
        RadBuildCtx ctx = build_ctx();
        CHECK(lfm2_bf16::declare(&b, &meta, &ctx) < 0);
    }
    {
        RadBuilder b;
        RadModelMeta meta = lfm2_meta();
        RadBuildCtx ctx = build_ctx(0, 2);
        CHECK_EQ(lfm2_bf16::declare(&b, &meta, &ctx), RAD_E_UNSUPPORTED);
    }
    {
        static const char* keys[] = { "layer_types", "conv_L_cache" };
        static const char* vals[] = { "conv sliding_attention conv conv", "3" };
        RadBuilder b;
        RadModelMeta meta = lfm2_meta();
        meta.n_kv = 2; meta.kv_key = keys; meta.kv_val = vals;
        RadBuildCtx ctx = build_ctx();
        CHECK_EQ(lfm2_bf16::declare(&b, &meta, &ctx), RAD_E_UNSUPPORTED);
    }
}

TEST(lfm2_issues_the_convolution_once_per_half_of_a_mixed_step) {
    RadBuilder b;
    RadModelMeta meta = lfm2_meta();
    RadBuildCtx ctx = build_ctx();
    CHECK_OK(lfm2_bf16::declare(&b, &meta, &ctx));

    /* Two decode rows (a verify of 3 and a plain decode) and one prefill chunk of 5. */
    static const int32_t tok[9]  = { 1, 2, 3, 4, 5, 6, 7, 8, 9 };
    static const int32_t pos[9]  = { 40, 41, 42, 30, 0, 1, 2, 3, 4 };
    static const int32_t cu[4]   = { 0, 3, 4, 9 };
    static const int32_t ctxl[3] = { 40, 30, 0 };
    static const int32_t nacc[3] = { 2, 1, 1 };
    static const int32_t out[3]  = { 2, 3, 8 };
    static int32_t cv_idx[3] = { 4, 5, 6 };
    RadKVGroupBatch kv[2]{};
    kv[0].group = lfm2_bf16::g_model[0].kv_attn;
    kv[1].group = lfm2_bf16::g_model[0].kv_conv; kv[1].state_index = cv_idx;
    RadBatch mixed{};
    mixed.phase = RAD_PHASE_MIXED;
    mixed.n_tok = 9; mixed.n_seq = 3; mixed.max_q_len = 5;
    mixed.n_seq_decode = 2; mixed.n_tok_decode = 4;
    mixed.token_ids = tok; mixed.positions = pos; mixed.cu_seqlens = cu; mixed.ctx_lens = ctxl;
    mixed.num_accepted = nacc; mixed.n_out = 3; mixed.out_ids = out;
    mixed.n_kv_groups = 2; mixed.kv = kv;

    RadCtx c; c.b = &b; c.rank = 0; c.world = 1; c.batch = &mixed;
    lfm2_bf16::step(&c, &mixed);
    CHECK(c.step_fail.empty());

    int convs = 0;
    for (const auto& i : c.issues) {
        const RecOp* o = b.op_of(i.op);
        if (!o) continue;
        if (o->op == "mul" && i.opd.size() == 3 && i.opd[0].cols > 0) {
            /* conv(B * x): the B and x thirds of the [B | C | x] row, as column slices. */
            if (i.opd[1].cols > 0) {
                CHECK_EQ(i.opd[0].offset, (int64_t)0);
                CHECK_EQ(i.opd[1].offset, (int64_t)128);
            } else {
                CHECK_EQ(i.opd[0].offset, (int64_t)64);    /* C * conv(...) */
            }
            CHECK_EQ(i.opd[0].cols, (int64_t)64);
        }
        if (o->op != "causal_conv1d") continue;
        REQUIRE(i.opd.size() == 8);
        if (convs++ % 2 == 0) {      /* the decode half */
            CHECK_EQ(i.n, (int64_t)4);
            CHECK_EQ(i.opd[0].rows, (int64_t)4);
            CHECK(i.opd[3].raw == (void*)cu);         CHECK_EQ(i.opd[3].rows, (int64_t)3);
            CHECK(i.opd[4].raw == (void*)cv_idx);
            CHECK(i.opd[6].raw == (void*)nacc);
        } else {                     /* the prefill half: arrays from D, rows from the base */
            CHECK_EQ(i.n, (int64_t)9);
            CHECK_EQ(i.opd[0].rows, (int64_t)9);
            CHECK(i.opd[3].raw == (void*)(cu + 2));   CHECK_EQ(i.opd[3].rows, (int64_t)2);
            CHECK(i.opd[4].raw == (void*)(cv_idx + 2));
            CHECK(i.opd[5].raw == (void*)(ctxl + 2));
            CHECK_EQ(i.opd[6].kind, (uint8_t)RAD_OPK_NONE);
        }
    }
    CHECK_EQ(convs, 6);   /* three conv layers, two halves each */
}

/* ==================================================================== LFM2-VL's tower */
namespace {

/* lfm2_meta's text model under a SigLIP2 tower cut to two layers of 64 (four heads of 16), d1's
 * patch, position table and unshuffle, a 96-wide projector. */
const char* k_lfm2vl_keys[] = { "text_config.num_hidden_layers", "layer_types", "conv_L_cache",
                                "tie_word_embeddings", "vision_config.model_type",
                                "vision_config.num_hidden_layers", "vision_config.hidden_size",
                                "vision_config.num_attention_heads", "vision_config.intermediate_size",
                                "vision_config.patch_size", "vision_config.num_patches",
                                "vision_config.hidden_act", "vision_config.vision_use_head",
                                "downsample_factor", "projector_hidden_size",
                                "projector_hidden_act", "projector_bias",
                                "projector_use_layernorm", "max_num_patches" };
const char* k_lfm2vl_vals[] = { "4", "conv conv full_attention conv", "3", "true",
                                "siglip2_vision_model", "2", "64", "4", "128", "16", "256",
                                "gelu_pytorch_tanh", "false", "2", "96", "gelu", "true", "false",
                                "1024" };
const char* k_lfm2vl_norm_vals[] = { "4", "conv conv full_attention conv", "3", "true",
                                     "siglip2_vision_model", "2", "64", "4", "128", "16", "256",
                                     "gelu_pytorch_tanh", "false", "2", "96", "gelu", "true", "true",
                                     "1024" };

RadModelMeta lfm2vl_meta(bool proj_norm = false) {
    RadModelMeta m = lfm2_meta();
    m.n_kv = (int)(sizeof(k_lfm2vl_keys) / sizeof(k_lfm2vl_keys[0]));
    m.kv_key = k_lfm2vl_keys;
    m.kv_val = proj_norm ? k_lfm2vl_norm_vals : k_lfm2vl_vals;
    return m;
}

}  /* namespace */

TEST(lfm2_vl_declares_the_siglip2_tower_and_its_projector) {
    {   /* No encoder budget: text only, whatever the container carries. */
        RadBuilder b;
        RadModelMeta meta = lfm2vl_meta();
        RadBuildCtx ctx = vl_ctx(0);
        CHECK_OK(lfm2_bf16::declare(&b, &meta, &ctx));
        CHECK(b.encoder_name.empty());
        CHECK_EQ(count_op(b, "scatter_rows"), 0);
    }
    RadBuilder b;
    RadModelMeta meta = lfm2vl_meta();
    RadBuildCtx ctx = vl_ctx(1024);
    CHECK_OK(lfm2_bf16::declare(&b, &meta, &ctx));
    CHECK_EQ(b.encoder_name, std::string("vision"));
    CHECK_EQ(b.encoder.modalities, (uint32_t)RAD_MM_IMAGE);
    CHECK_EQ(b.encoder.patch_dim, 3 * 16 * 16);
    CHECK_EQ(b.encoder.merge, 4);
    CHECK_EQ(b.encoder.max_patches, 1024);
    CHECK_EQ(b.encoder.n_embd, 64);
    CHECK_EQ(count_op(b, "scatter_rows"), 1);

    /* 3 stem + 12 a layer + 2 post-norm + 4 projector, each mapped from the checkpoint. */
    int nv = 0;
    for (const auto& w : b.weights)
        if (w.name.rfind("v.", 0) == 0) {
            ++nv;
            CHECK(find_map(b, w.name) != nullptr);
        }
    CHECK_EQ(nv, 3 + 2 * 12 + 2 + 4);
    /* q, k and v are concatenated at convert into one QKV weight and one bias. */
    const RecMap* qkv = find_map(b, "v.blk.1.qkv.weight");
    REQUIRE(qkv != nullptr);
    REQUIRE_EQ(qkv->src.size(), (size_t)3);
    CHECK_EQ(qkv->src[0],
             std::string("model.vision_tower.vision_model.encoder.layers.1.self_attn.q_proj.weight"));
    CHECK_EQ(qkv->src[2],
             std::string("model.vision_tower.vision_model.encoder.layers.1.self_attn.v_proj.weight"));
    const RecMap* l1 = find_map(b, "v.proj.fc1.weight");
    REQUIRE(l1 != nullptr);
    CHECK_EQ(l1->src[0], std::string("model.multi_modal_projector.linear_1.weight"));
    /* The projector reads four patches as one row; its first layer is erf GELU, the tower's tanh. */
    const RecWeight* w1 = find_w(b, "v.proj.fc1.weight");
    REQUIRE(w1 != nullptr);
    CHECK_EQ(w1->d.shape[0], 96);
    CHECK_EQ(w1->d.shape[1], 4 * 64);
    int tanh = 0, erf = 0;
    for (const auto& o : b.ops)
        if (o.op == "gemm_nt_bias") {
            tanh += pstr(&o, "act") == "gelu_tanh";
            erf += pstr(&o, "act") == "gelu";
        }
    CHECK_EQ(tanh, 2);
    CHECK_EQ(erf, 1);
    /* No rotary in the tower, the position table resampled as torch's antialiased bilinear, and
     * the attention's block height bounded by the longest segment the processor makes. */
    CHECK_EQ(count_op(b, "grid_embed_aa"), 1);
    CHECK_EQ(count_op(b, "grid_embed"), 0);
    CHECK_EQ(pint(find_op(b, "attn_dense"), "max_seqlen"), 1024);
    CHECK_EQ(pint(find_op(b, "attn_dense"), "head_dim"), 16);

    /* A projector with its layer norm declares one over the merged rows. */
    RadBuilder bn;
    RadModelMeta mn = lfm2vl_meta(true);
    CHECK_OK(lfm2_bf16::declare(&bn, &mn, &ctx));
    CHECK(find_w(bn, "v.proj.norm.weight") != nullptr);
    CHECK_EQ(count_op(bn, "layernorm"), count_op(b, "layernorm") + 1);
}

TEST(lfm2_vl_encoder_pass_and_the_rows_it_scatters) {
    RadBuilder b;
    RadModelMeta meta = lfm2vl_meta();
    RadBuildCtx ctx = vl_ctx(1024);
    CHECK_OK(lfm2_bf16::declare(&b, &meta, &ctx));

    /* A tile of 8 x 8 patches and a thumbnail of 4 x 8. */
    static uint16_t pix[96 * 768];
    static int32_t  coord[4 * 96];
    static const int32_t cu[] = { 0, 64, 96 };
    RadBatch batch{};
    batch.enc         = RAD_MM_IMAGE;
    batch.enc_n_patch = 96;
    batch.enc_pixels  = pix;
    batch.enc_coord   = coord;
    batch.enc_n_seg   = 2;
    batch.enc_cu      = cu;
    batch.enc_max_seg = 64;
    RadCtx c; c.b = &b; c.rank = 0; c.world = 1; c.batch = &batch;
    lfm2_bf16::step(&c, &batch);
    CHECK(c.step_fail.empty());
    std::vector<std::string> want = { "gemm_nt_bias", "grid_embed_aa" };
    for (int l = 0; l < 2; ++l)
        for (const char* s : { "layernorm", "gemm_nt_bias", "attn_dense", "gemm_nt_bias",
                               "layernorm", "gemm_nt_bias", "gemm_nt_bias" })
            want.push_back(s);
    for (const char* s : { "layernorm", "gemm_nt_bias", "gemm_nt_bias" }) want.push_back(s);
    CHECK_EQ(join(issued_ops(b, c)), join(want));
    /* The position resample reads all four coordinate planes; the projector runs on merged rows. */
    const RecIssue* ge = issue_of(b, c, "grid_embed_aa");
    REQUIRE(ge != nullptr);
    CHECK(ge->opd[2].raw == coord);
    CHECK_EQ(ge->opd[2].rows, 4);
    CHECK_EQ(c.issues.back().n, 24);
    const RecIssue* at = issue_of(b, c, "attn_dense");
    REQUIRE(at != nullptr);
    CHECK_EQ(at->opd[1].offset, 64);
    CHECK_EQ(at->opd[2].offset, 128);
    CHECK(at->opd[3].raw == cu);

    /* A text step with media rows puts them over the lookup, before the first layer. */
    static const int32_t tok[4] = { 1, 2, 3, 4 }, pos[4] = { 0, 1, 2, 3 }, cus[2] = { 0, 4 };
    static const int32_t ctxl[1] = { 0 }, out[1] = { 3 }, rows[2] = { 1, 2 };
    static uint16_t embd[2 * 64];
    static int32_t cv_idx[1] = { 0 };
    RadKVGroupBatch kv[2]{};
    kv[0].group = lfm2_bf16::g_model[0].kv_attn;
    kv[1].group = lfm2_bf16::g_model[0].kv_conv; kv[1].state_index = cv_idx;
    RadBatch tb{};
    tb.phase = RAD_PHASE_PREFILL;
    tb.n_tok = 4; tb.n_seq = 1; tb.max_q_len = 4;
    tb.token_ids = tok; tb.positions = pos; tb.cu_seqlens = cus; tb.ctx_lens = ctxl;
    tb.n_out = 1; tb.out_ids = out; tb.n_kv_groups = 2; tb.kv = kv;
    tb.n_mm_rows = 2; tb.mm_rows = rows; tb.mm_embd = embd;
    RadCtx ct; ct.b = &b; ct.rank = 0; ct.world = 1; ct.batch = &tb;
    lfm2_bf16::step(&ct, &tb);
    CHECK(ct.step_fail.empty());
    const std::vector<std::string> ops = issued_ops(b, ct);
    REQUIRE(ops.size() > 2);
    CHECK_EQ(ops[0], std::string("embed_lookup"));
    CHECK_EQ(ops[1], std::string("scatter_rows"));
}

/* =============================== gemma4 dense: two attention classes =========================== */

TEST(declare_is_a_gemma4_trunk) {
    RadBuilder b;
    RadModelMeta meta = gemma4_meta();
    RadBuildCtx  ctx  = build_ctx();
    CHECK_OK(gemma4_bf16::declare(&b, &meta, &ctx));

    /* 12 layers: 10 sliding + 2 global (layers 5 and 11). */
    CHECK_EQ(count_op(b, "attn_paged"),  12);
    CHECK_EQ(count_op(b, "kv_store"),    12);
    CHECK_EQ(count_op(b, "rmsnorm_p"),   12);   /* the weightless value normalisation, one per layer */
    CHECK_EQ(count_op(b, "rope"),        24);   /* q + k */
    CHECK_EQ(count_op(b, "gelu_mul"),    12);   /* Gemma's FFN activation, not SwiGLU */
    CHECK_EQ(count_op(b, "silu_mul"),     0);
    CHECK_EQ(count_op(b, "gemm_nt"),     70);   /* 10x6 sliding (q,k,v,o,gu,down) + 2x5 global (no v) */
    CHECK_EQ(count_op(b, "rmsnorm"),     73);   /* 4 attn + 2 ffn per layer, plus the final norm */
    CHECK_EQ(count_op(b, "add"),         24);   /* the two GemmaRMSNorm residuals per layer */
    CHECK_EQ(count_op(b, "embed_lookup"),  1);
    CHECK_EQ(count_op(b, "gather_rows"),   1);
    CHECK_EQ(count_op(b, "logits_gemm"),   1);
    CHECK_EQ(count_op(b, "logit_softcap"), 1);
    CHECK_EQ(count_op(b, "all_reduce"),    0);  /* world 1 */
}

/* The reply format is the plugin's to state: Gemma 4's template is one the template analysis
 * cannot read. Its calls are the object family -- a name and one object in Gemma's dialect --
 * and its thought channel may open again after the answer. The parser's reading of it is
 * chatparse_gemma4_test's; this holds the export to what the header declares. */
TEST(gemma4_declares_its_reply_format) {
    RadModelMeta meta = gemma4_meta();
    const RadChatFormat* f = gemma4_bf16::chat_format(&meta);
    REQUIRE(f != nullptr);
    CHECK_EQ(f->struct_size, (uint32_t)sizeof(RadChatFormat));
    CHECK_EQ(f->args_form, (uint32_t)RAD_CHAT_ARGS_OBJECT);
    CHECK_EQ(std::string(f->call_open), std::string("<|tool_call>"));
    CHECK_EQ(std::string(f->call_close), std::string("<tool_call|>"));
    CHECK_EQ(std::string(f->name_prefix), std::string("call:"));
    CHECK_EQ(std::string(f->name_suffix), std::string(""));
    CHECK_EQ(std::string(f->object_string_open), std::string("<|\"|>"));
    CHECK_EQ(std::string(f->object_string_close), std::string("<|\"|>"));
    CHECK(f->object_bare_keys != 0);
    CHECK_EQ(std::string(f->reasoning_open), std::string("<|channel>thought\n"));
    CHECK_EQ(std::string(f->reasoning_close), std::string("<channel|>"));
    CHECK(f->reasoning_anywhere != 0);
    REQUIRE(f->n_triggers == 1);
    CHECK_EQ(std::string(f->triggers[0]), std::string("<|tool_call>"));
    CHECK(f->arg_prefix == nullptr && f->arg_value_suffix == nullptr);
}

TEST(gemma4_declares_two_kv_groups_and_binds_the_schedule) {
    RadBuilder b;
    RadModelMeta meta = gemma4_meta();
    RadBuildCtx  ctx  = build_ctx();
    CHECK_OK(gemma4_bf16::declare(&b, &meta, &ctx));

    CHECK_EQ((int)b.kv_groups.size(), 2);
    CHECK_EQ((int)b.kv_groups[0].d.kind, RAD_KV_WINDOW);   /* sliding, declared first */
    CHECK_EQ(b.kv_groups[0].d.window,    1024);
    CHECK_EQ(b.kv_groups[0].d.n_head_kv, 16);
    CHECK_EQ(b.kv_groups[0].d.head_dim,  256);
    CHECK_EQ((int)b.kv_groups[1].d.kind, RAD_KV_FULL);     /* global */
    CHECK_EQ(b.kv_groups[1].d.window,    0);
    CHECK_EQ(b.kv_groups[1].d.n_head_kv, 4);
    CHECK_EQ(b.kv_groups[1].d.head_dim,  512);

    /* (l + 1) % 6 == 0 -> global layers 5 and 11; the fake hands group #1 to sliding (declared
     * first) and #2 to global. */
    CHECK_EQ((int)b.binds.size(), 12);
    for (int l = 0; l < 12; ++l) {
        const bool want_global = ((l + 1) % 6 == 0);
        CHECK_EQ((int)b.binds[(size_t)l].first, l);
        CHECK_EQ((int)b.binds[(size_t)l].second, want_global ? 2 : 1);
    }
}

TEST(gemma4_attention_shapes_for_both_classes) {
    RadBuilder b;
    RadModelMeta meta = gemma4_meta();
    RadBuildCtx  ctx  = build_ctx();
    CHECK_OK(gemma4_bf16::declare(&b, &meta, &ctx));

    /* layer 0 (sliding): q 32x256, k/v 16x256, windowed. */
    {
        const RecOp* at = find_op(b, "attn_paged", 0);
        CHECK(at != nullptr);
        CHECK_EQ(pint(at, "head_dim"), 256);
        CHECK_EQ(pint(at, "gqa"),      2);
        CHECK_EQ(pint(at, "window"),   1024);
        CHECK_EQ(pint(at, "n_head"),   32);
        CHECK_EQ(pint(at, "block_size"), 16);
        CHECK_EQ(pstr(at, "q_dtype"), std::string("bf16"));
    }
    /* layer 5 (the first global, (5+1)%6==0): q 32x512, k 4x512, windowless. */
    {
        const RecOp* at = find_op(b, "attn_paged", 5);
        CHECK(at != nullptr);
        CHECK_EQ(pint(at, "head_dim"), 512);
        CHECK_EQ(pint(at, "gqa"),      8);
        CHECK_EQ(pint(at, "window"),   0);
        CHECK_EQ(pint(at, "n_head"),   32);
    }

    /* rope: the sliding call is standard over the full 256 (theta 1e4); the global call is
     * proportional over 128 of 512 (the "head" ladder, theta 1e6). rope ops are declared q, k per
     * layer, so global index = 2*layer + (q ? 0 : 1). */
    {
        const RecOp* r  = find_op(b, "rope", 0);   /* layer 0, q */
        CHECK(r != nullptr);
        CHECK_EQ(pint(r, "head_dim"),   256);
        CHECK_EQ(pint(r, "rotary_dim"), 256);
        CHECK_NEAR(pflt(r, "theta"),    1e4, 1.0);
        CHECK_EQ(pstr(r, "ladder"), std::string("rotary"));
        CHECK_EQ(pint(r, "n_head"),    32);

        const RecOp* rg = find_op(b, "rope", 10);  /* layer 5, q */
        CHECK(rg != nullptr);
        CHECK_EQ(pint(rg, "head_dim"),   512);
        CHECK_EQ(pint(rg, "rotary_dim"), 128);
        CHECK_NEAR(pflt(rg, "theta"),    1e6, 1.0);
        CHECK_EQ(pstr(rg, "ladder"), std::string("head"));
        CHECK_EQ(pint(rg, "n_head"),    32);

        /* the k rope is a separate buffer, served by the fused-row kernel as a q-only form over
         * the k heads: n_head is the head count to rotate (here n_head_kv = 4) and n_head_kv is 0. */
        const RecOp* rkg = find_op(b, "rope", 11); /* layer 5, k */
        CHECK(rkg != nullptr);
        CHECK_EQ(pint(rkg, "n_head"),    4);
        CHECK_EQ(pint(rkg, "n_head_kv"), 0);
    }

    /* the weightless value normalisation reads 256 dims on a sliding layer, 512 on a global one;
     * and the global layer has no v_proj weight at all -- v is k. */
    {
        const RecOp* vn  = find_op(b, "rmsnorm_p", 0);   /* layer 0 */
        CHECK(vn != nullptr);
        CHECK_EQ(pint(vn, "n"), 256);
        const RecOp* vng = find_op(b, "rmsnorm_p", 5);   /* layer 5 */
        CHECK(vng != nullptr);
        CHECK_EQ(pint(vng, "n"), 512);
    }
    CHECK(find_w(b, "blk.0.attn_v.weight") != nullptr);  /* sliding has a v projection */
    CHECK(find_w(b, "blk.5.attn_v.weight") == nullptr);  /* global: k == v */
    CHECK(find_w(b, "blk.5.attn_q.weight") != nullptr);
    CHECK(find_w(b, "blk.5.attn_o.weight") != nullptr);
}

TEST(gemma4_final_norm_softcap_and_vocab) {
    RadBuilder b;
    RadModelMeta meta = gemma4_meta();
    RadBuildCtx  ctx  = build_ctx();
    CHECK_OK(gemma4_bf16::declare(&b, &meta, &ctx));

    const RecOp* cap = find_op(b, "logit_softcap", 0);
    CHECK(cap != nullptr);
    CHECK_EQ(pint(cap, "n"), 262144);
    CHECK_NEAR(pflt(cap, "cap"), 30.0, 1e-9);
    CHECK_EQ(pstr(cap, "dtype"), std::string("f32"));

    const RecOp* lg = find_op(b, "logits_gemm", 0);
    CHECK(lg != nullptr);
    CHECK_EQ(pint(lg, "n_vocab"), 262144);
    CHECK_EQ(pint(lg, "n_embd"),  5376);

    const RecWeight* emb = find_w(b, "token_embd.weight");
    CHECK(emb != nullptr);
    CHECK_EQ(emb->d.shape[0], 262144);
    CHECK_EQ(emb->d.shape[1], 5376);
    CHECK_EQ(emb->d.shard, RAD_SHARD_ROW);

    /* lm_head is tied to the embedding. */
    CHECK(find_map(b, "output.weight") != nullptr);

    /* The embedding is scaled by sqrt(n_embd) at the LOOKUP, not baked into the table (the
     * reference's build_inp_embd and HF's ScaledWordEmbedding both do it there), so the table
     * stays tied to the head's. The scale rides the op. */
    const RecOp* el = find_op(b, "embed_lookup", 0);
    CHECK(el != nullptr);
    CHECK_NEAR(pflt(el, "mult"), std::sqrt(5376.0), 1e-9);
}

TEST(gemma4_every_op_declares_the_buffers_it_touches) {
    RadBuilder b;
    RadModelMeta meta = gemma4_meta();
    RadBuildCtx  ctx  = build_ctx();
    CHECK_OK(gemma4_bf16::declare(&b, &meta, &ctx));
    for (const auto& o : b.ops)
        if (o.resolved) CHECK(o.uses_declared);
}

/* attention_k_eq_v decides whether the global layers have a v_proj: 31B's read V from K and have
 * none, a checkpoint that says 0 declares one, and one that says nothing is refused. */
TEST(gemma4_global_v_follows_attention_k_eq_v) {
    for (const char* v : { "1", "0", "" }) {
        std::vector<const char*> keys(std::begin(k_gem4_keys), std::end(k_gem4_keys));
        std::vector<const char*> vals(std::begin(k_gem4_vals), std::end(k_gem4_vals));
        if (*v) vals.back() = v;
        else { keys.pop_back(); vals.pop_back(); }
        RadModelMeta meta = gemma4_meta();
        meta.n_kv = (int)keys.size(); meta.kv_key = keys.data(); meta.kv_val = vals.data();
        RadBuilder b;
        RadBuildCtx ctx = build_ctx();
        const int rc = gemma4_bf16::declare(&b, &meta, &ctx);
        if (!*v) { CHECK(rc != RAD_OK); continue; }
        CHECK_OK(rc);
        CHECK(find_w(b, "blk.0.attn_v.weight") != nullptr);              /* sliding: always */
        CHECK_EQ(find_w(b, "blk.5.attn_v.weight") != nullptr, *v == '0');  /* global */
    }
}

TEST(gemma4_every_weight_has_a_name_map) {
    RadBuilder b;
    RadModelMeta meta = gemma4_meta();
    RadBuildCtx  ctx  = build_ctx();
    CHECK_OK(gemma4_bf16::declare(&b, &meta, &ctx));
    for (const auto& w : b.weights)
        CHECK(find_map(b, w.name) != nullptr);
}

TEST(a_gemma4_decode_step_runs_both_classes_in_order) {
    RadBuilder b;
    b.refuse.insert("qkv_norm_rope");   /* the unfused prologue; the fused one is checked below */
    RadModelMeta meta = gemma4_meta();
    RadBuildCtx  ctx  = build_ctx();
    CHECK_OK(gemma4_bf16::declare(&b, &meta, &ctx));

    RadCtx c; c.b = &b; c.rank = 0; c.world = 1;
    RadBatch batch = decode_batch();
    c.batch = &batch;
    gemma4_bf16::step(&c, &batch);

    std::vector<std::string> want = { "embed_lookup" };
    for (int l = 0; l < 12; ++l) {
        if ((l + 1) % 6 == 0) {
            /* global: k == v, so no v gemm -- the weightless v norm derives from k instead. */
            for (const char* s : { "rmsnorm", "gemm_nt", "gemm_nt",
                                   "rmsnorm_p", "rmsnorm", "rmsnorm", "rope", "rope",
                                   "kv_store", "attn_paged", "gemm_nt", "rmsnorm", "add" })
                want.push_back(s);
        } else {
            /* sliding: a v gemm feeds the weightless v norm. */
            for (const char* s : { "rmsnorm", "gemm_nt", "gemm_nt", "gemm_nt",
                                   "rmsnorm_p", "rmsnorm", "rmsnorm", "rope", "rope",
                                   "kv_store", "attn_paged", "gemm_nt", "rmsnorm", "add" })
                want.push_back(s);
        }
        for (const char* s : { "rmsnorm", "gemm_nt", "gelu_mul", "gemm_nt", "rmsnorm", "add" })
            want.push_back(s);
        want.push_back("scale");   /* the per-layer scalar over the residual stream */
    }
    for (const char* s : { "rmsnorm", "gather_rows", "logits_gemm", "logit_softcap" })
        want.push_back(s);
    CHECK_EQ(join(issued_ops(b, c)), join(want));

    /* The sampled-row ops band on n_out; the attention bands on q_len. */
    for (const auto& i : c.issues) {
        const RecOp* o = b.op_of(i.op);
        if (!o) continue;
        if (o->op == "attn_paged")
            CHECK_EQ(i.n, (int64_t)batch.max_q_len);
        else if (o->op == "gather_rows" || o->op == "logits_gemm" || o->op == "logit_softcap")
            CHECK_EQ(i.n, (int64_t)batch.n_out);
    }
}

/* THE w4a8 TRUNK FUSES ITS RESIDUAL JUNCTIONS: the first block's entry, every attention -> feed-forward
 * and every feed-forward -> next attention is one `rmsnorm_quant_i8` (post-norm, add, layer scalar,
 * norm and quantiser), and q, k and v read one quantised pair. The last layer's stream goes to the
 * final norm unfused, and a kernel set that does not resolve the op keeps the whole unfused chain
 * -- with the shared q/k/v pair, which needs nothing new. */
static std::vector<std::string> gemma4_w4_step(const std::set<std::string>& refuse, int world = 1) {
    RadBuilder b;
    const RadEncoding w4 = rad_enc_affine(RAD_I4, RAD_F16, 1, 128);
    b.encs = { { "attn_q.", w4 }, { "attn_k.", w4 }, { "attn_v.", w4 }, { "attn_o.", w4 },
               { "ffn_gate_up.", w4 }, { "ffn_down.", w4 } };
    for (const auto& r : refuse) b.refuse.insert(r);
    RadModelMeta meta = gemma4_meta();
    RadBuildCtx  ctx  = build_ctx(0, world);
    CHECK_OK(gemma4_bf16::declare(&b, &meta, &ctx));
    RadCtx c; c.b = &b; c.rank = 0; c.world = world;
    RadBatch batch = decode_batch();
    c.batch = &batch;
    gemma4_bf16::step(&c, &batch);
    return issued_ops(b, c);
}

/* At two ranks the all-reduce in front of every junction is folded into it: the only standalone
 * collectives left are the embedding's and the last layer's feed-forward, whose stream goes to the
 * final norm rather than a quantiser. Without the fused collective the junctions keep their
 * all-reduces in front of them. */
TEST(a_gemma4_w4a8_step_at_two_ranks_folds_the_all_reduce_into_the_junction) {
    std::vector<std::string> want = { "embed_lookup", "all_reduce", "rmsnorm_quant_i8" };
    for (int l = 0; l < 12; ++l) {
        const bool global = (l + 1) % 6 == 0;
        for (int i = 0; i < (global ? 2 : 3); ++i) want.push_back("gemm_nt_q");
        for (const char* s : { "qkv_norm_rope", "kv_store", "attn_paged", "quant_act_i8", "gemm_nt_q",
                               "ar_rmsnorm_quant_i8", "gemm_nt_q", "gelu_mul_quant_i8", "gemm_nt_q" })
            want.push_back(s);
        if (l < 11) want.push_back("ar_rmsnorm_quant_i8");
        else for (const char* s : { "all_reduce", "rmsnorm", "add", "scale" }) want.push_back(s);
    }
    for (const char* s : { "rmsnorm", "gather_rows", "logits_gemm", "logit_softcap" })
        want.push_back(s);
    CHECK_EQ(join(gemma4_w4_step({}, 2)), join(want));

    std::vector<std::string> plain = { "embed_lookup", "all_reduce", "rmsnorm_quant_i8" };
    for (int l = 0; l < 12; ++l) {
        const bool global = (l + 1) % 6 == 0;
        for (int i = 0; i < (global ? 2 : 3); ++i) plain.push_back("gemm_nt_q");
        for (const char* s : { "qkv_norm_rope", "kv_store", "attn_paged", "quant_act_i8", "gemm_nt_q",
                               "all_reduce", "rmsnorm_quant_i8", "gemm_nt_q", "gelu_mul_quant_i8",
                               "gemm_nt_q", "all_reduce" })
            plain.push_back(s);
        if (l < 11) plain.push_back("rmsnorm_quant_i8");
        else for (const char* s : { "rmsnorm", "add", "scale" }) plain.push_back(s);
    }
    for (const char* s : { "rmsnorm", "gather_rows", "logits_gemm", "logit_softcap" })
        plain.push_back(s);
    CHECK_EQ(join(gemma4_w4_step({ "ar_rmsnorm_quant_i8" }, 2)), join(plain));
}

TEST(a_gemma4_w4a8_step_fuses_its_residual_junctions) {
    std::vector<std::string> want = { "embed_lookup", "rmsnorm_quant_i8" };
    for (int l = 0; l < 12; ++l) {
        const bool global = (l + 1) % 6 == 0;
        for (int i = 0; i < (global ? 2 : 3); ++i) want.push_back("gemm_nt_q");
        for (const char* s : { "qkv_norm_rope", "kv_store",
                               "attn_paged", "quant_act_i8", "gemm_nt_q", "rmsnorm_quant_i8",
                               "gemm_nt_q", "gelu_mul_quant_i8", "gemm_nt_q" })
            want.push_back(s);
        if (l < 11) want.push_back("rmsnorm_quant_i8");
        else for (const char* s : { "rmsnorm", "add", "scale" }) want.push_back(s);
    }
    for (const char* s : { "rmsnorm", "gather_rows", "logits_gemm", "logit_softcap" })
        want.push_back(s);
    CHECK_EQ(join(gemma4_w4_step({})), join(want));
}

TEST(a_gemma4_w4a8_step_without_the_fused_ops_keeps_the_chain_and_one_qkv_quantiser) {
    std::vector<std::string> want = { "embed_lookup" };
    for (int l = 0; l < 12; ++l) {
        const bool global = (l + 1) % 6 == 0;
        want.push_back("rmsnorm");
        want.push_back("quant_act_i8");
        for (int i = 0; i < (global ? 2 : 3); ++i) want.push_back("gemm_nt_q");
        for (const char* s : { "rmsnorm_p", "rmsnorm", "rmsnorm", "rope", "rope", "kv_store",
                               "attn_paged", "quant_act_i8", "gemm_nt_q", "rmsnorm", "add",
                               "rmsnorm", "quant_act_i8", "gemm_nt_q", "gelu_mul", "quant_act_i8",
                               "gemm_nt_q", "rmsnorm", "add", "scale" })
            want.push_back(s);
    }
    for (const char* s : { "rmsnorm", "gather_rows", "logits_gemm", "logit_softcap" })
        want.push_back(s);
    CHECK_EQ(join(gemma4_w4_step({ "rmsnorm_quant_i8", "qkv_norm_rope", "gelu_mul_quant_i8" })), join(want));
}

/* =============================== gemma4: the assistant (MTP) head =============================== */

namespace {
/* The draft passes the core stages for a head with no cache of its own: one row a drafting
 * sequence. Four sequences; the history pass names every row as a draft row. */
static const int32_t kHeadRows[] = { 0, 1, 2, 3 };
RadBatch head_batch(int pass) {
    RadBatch b{};
    b.phase         = RAD_PHASE_DECODE;
    b.n_tok         = 4;
    b.n_seq         = 4;
    b.max_q_len     = 1;
    b.max_ctx_len   = 100;
    b.draft_pass    = pass;
    if (pass < 0) {
        b.n_out         = 4;
        b.out_ids       = kHeadRows;
        b.n_draft_out   = 4;
        b.draft_out_ids = kHeadRows;
    }
    return b;
}
}  /* namespace */

TEST(gemma4_declares_no_head_without_one_or_without_speculation) {
    {
        RadBuilder b;
        RadModelMeta meta = gemma4_meta();
        RadBuildCtx  ctx  = build_ctx();
        ctx.max_spec = 3;
        CHECK_OK(gemma4_bf16::declare(&b, &meta, &ctx));
        CHECK_EQ((int)b.drafter.kind, (int)RAD_DRAFT_NONE);
        CHECK(find_w(b, "mtp.pre_proj.weight") == nullptr);
    }
    {
        RadBuilder b;
        RadModelMeta meta = gemma4_draft_meta();
        RadBuildCtx  ctx  = build_ctx();      /* max_spec 0 */
        CHECK_OK(gemma4_bf16::declare(&b, &meta, &ctx));
        CHECK_EQ((int)b.drafter.kind, (int)RAD_DRAFT_NONE);
        CHECK(find_w(b, "mtp.pre_proj.weight") == nullptr);
        CHECK_EQ(count_op(b, "attn_paged"), 12);
    }
}

TEST(gemma4_assistant_is_a_serial_head_with_no_cache_of_its_own) {
    RadBuilder b;
    RadModelMeta meta = gemma4_draft_meta();
    RadBuildCtx  ctx  = build_ctx();
    ctx.max_spec = 3;
    CHECK_OK(gemma4_bf16::declare(&b, &meta, &ctx));

    CHECK_EQ((int)b.drafter.kind, (int)RAD_DRAFT_SERIAL);
    CHECK_EQ(b.drafter.depth, 3);
    CHECK_EQ(b.drafter_name, std::string("mtp"));
    CHECK_EQ((int)b.drafter.proposal, 0);         /* through the sampler chain */
    CHECK(b.drafter_shared);
    CHECK_EQ(b.drafter_pos, gemma4_bf16::kHeadPosOffset);

    /* It binds no layer: it writes no K and V. The trunk's twelve bindings are all there are. */
    CHECK_EQ((int)b.binds.size(), 12);
    CHECK_EQ((int)b.kv_groups.size(), 2);

    /* Four head layers' worth of attention beside the trunk's twelve, none of them storing. */
    CHECK_EQ(count_op(b, "attn_paged"), 16);
    CHECK_EQ(count_op(b, "kv_store"), 12);
    CHECK_EQ(count_op(b, "logit_softcap"), 1);    /* the trunk's; the head's logits are not capped */
    CHECK_EQ(count_op(b, "logits_gemm"), 2);

    for (int l = 0; l < 4; ++l) {
        const RecOp* at = find_op(b, "attn_paged", 12 + l);
        REQUIRE(at != nullptr);
        const bool full = (l == 3);
        CHECK_EQ(pint(at, "head_dim"), full ? 512 : 256);
        CHECK_EQ(pint(at, "gqa"), full ? 8 : 2);
        CHECK_EQ(pint(at, "window"), full ? 0 : 1024);
        CHECK_EQ(pint(at, "causal"), 1);
        CHECK_NEAR(pflt(at, "scale"), 1.0, 1e-12);
        const RecParam* ql = param(at, "q_len");
        REQUIRE(ql != nullptr);
        CHECK_EQ(ql->ival, 1);                        /* one row a sequence, the decode band only */
        CHECK_EQ(ql->ihi, 1);
    }

    /* The weights: q-only attention, the two projections and the head's own tied table. */
    const RecWeight* wq0 = find_w(b, "mtp.blk.0.attn_q.weight");
    const RecWeight* wq3 = find_w(b, "mtp.blk.3.attn_q.weight");
    REQUIRE(wq0 != nullptr); REQUIRE(wq3 != nullptr);
    CHECK_EQ(wq0->d.shape[0], 32 * 256); CHECK_EQ(wq0->d.shape[1], 1024);
    CHECK_EQ(wq3->d.shape[0], 32 * 512); CHECK_EQ(wq3->d.shape[1], 1024);
    const RecWeight* wo3 = find_w(b, "mtp.blk.3.attn_o.weight");
    REQUIRE(wo3 != nullptr);
    CHECK_EQ(wo3->d.shape[0], 1024); CHECK_EQ(wo3->d.shape[1], 32 * 512);
    CHECK(find_w(b, "mtp.blk.0.attn_k.weight") == nullptr);
    CHECK(find_w(b, "mtp.blk.0.attn_v.weight") == nullptr);
    const RecWeight* gu = find_w(b, "mtp.blk.1.ffn_gate_up.weight");
    REQUIRE(gu != nullptr);
    CHECK_EQ(gu->d.shape[0], 2 * 8192); CHECK_EQ(gu->d.shape[1], 1024);
    const RecWeight* pre  = find_w(b, "mtp.pre_proj.weight");
    const RecWeight* post = find_w(b, "mtp.post_proj.weight");
    REQUIRE(pre != nullptr); REQUIRE(post != nullptr);
    CHECK_EQ(pre->d.shape[0], 1024);  CHECK_EQ(pre->d.shape[1], 2 * 5376);
    CHECK_EQ(post->d.shape[0], 5376); CHECK_EQ(post->d.shape[1], 1024);
    CHECK_EQ(pre->d.shard, RAD_SHARD_NONE);
    const RecWeight* lm = find_w(b, "mtp.output.weight");
    REQUIRE(lm != nullptr);
    CHECK_EQ(lm->d.shape[0], 262144); CHECK_EQ(lm->d.shape[1], 1024);
    CHECK_EQ(lm->d.shard, RAD_SHARD_ROW);
    CHECK_EQ(lm->d.access, RAD_ACCESS_VOCAB);

    /* The checkpoint's names, merged under `draft.`: the head's table is its lm_head and nothing
     * else, and gate and up are fused like the trunk's. */
    const RecMap* mlm = find_map(b, "mtp.output.weight");
    REQUIRE(mlm != nullptr);
    CHECK_EQ(mlm->src[0], std::string("draft.model.embed_tokens.weight"));
    const RecMap* mgu = find_map(b, "mtp.blk.1.ffn_gate_up.weight");
    REQUIRE(mgu != nullptr);
    CHECK_EQ(mgu->mode, RAD_MAP_CONCAT);
    CHECK_EQ(mgu->src[0], std::string("draft.model.layers.1.mlp.gate_proj.weight"));
    CHECK_EQ(mgu->src[1], std::string("draft.model.layers.1.mlp.up_proj.weight"));
    const RecMap* mpre = find_map(b, "mtp.pre_proj.weight");
    REQUIRE(mpre != nullptr);
    CHECK_EQ(mpre->src[0], std::string("draft.pre_projection.weight"));

    /* The entry embeds through the TRUNK's table, scaled as the trunk scales it. */
    const RecOp* el = find_op(b, "embed_lookup", 1);
    REQUIRE(el != nullptr);
    CHECK_EQ(pint(el, "n_embd"), 5376);
    CHECK_NEAR(pflt(el, "mult"), std::sqrt(5376.0), 1e-9);
    CHECK(el->w.size() == 1 && find_op(b, "embed_lookup", 0)->w == el->w);

    for (const auto& o : b.ops)
        if (o.resolved) CHECK(o.uses_declared);
    for (const auto& w : b.weights)
        CHECK(find_map(b, w.name) != nullptr);
}

TEST(gemma4_head_passes_read_the_last_trunk_layer_of_their_class) {
    RadBuilder b;
    RadModelMeta meta = gemma4_draft_meta();
    RadBuildCtx  ctx  = build_ctx();
    ctx.max_spec = 3;
    CHECK_OK(gemma4_bf16::declare(&b, &meta, &ctx));

    for (int pass : { -1, 2 }) {
        RadCtx c; c.b = &b; c.rank = 0; c.world = 1;
        RadBatch batch = head_batch(pass);
        c.batch = &batch;
        gemma4_bf16::step(&c, &batch);
        CHECK(c.step_fail.empty());

        std::vector<std::string> want;
        want.push_back(pass < 0 ? "gather_rows" : "cast");   /* the trunk's h, or the head's h' */
        for (const char* s : { "embed_lookup", "cast", "gemm_nt" }) want.push_back(s);
        for (int l = 0; l < 4; ++l)
            for (const char* s : { "rmsnorm", "gemm_nt", "rmsnorm", "rope", "attn_paged", "gemm_nt",
                                   "rmsnorm", "add", "rmsnorm", "gemm_nt", "gelu_mul", "gemm_nt",
                                   "rmsnorm", "add", "scale" })
                want.push_back(s);
        for (const char* s : { "rmsnorm", "logits_gemm", "gemm_nt" }) want.push_back(s);
        CHECK_EQ(join(issued_ops(b, c)), join(want));

        /* The attention reads the trunk's cache: layers 0..2 the last sliding trunk layer (10 of
         * the twelve), layer 3 the last full one (11). Groups by declaration: 1 sliding, 2 full. */
        int seen = 0;
        for (const auto& i : c.issues) {
            const RecOp* o = b.op_of(i.op);
            if (!o || o->op != "attn_paged") continue;
            REQUIRE(i.opd.size() > 1);
            CHECK_EQ((int)i.opd[1].kind, (int)RAD_OPK_KV);
            CHECK_EQ((int)i.opd[1].handle, seen < 3 ? 1 : 2);
            CHECK_EQ((long long)i.opd[1].offset, seen < 3 ? 10LL : 11LL);
            CHECK_EQ(i.n, 1);
            ++seen;
        }
        CHECK_EQ(seen, 4);
    }
}

TEST(gemma4_head_at_two_ranks_reduces_before_each_post_norm) {
    RadBuilder b;
    RadModelMeta meta = gemma4_draft_meta();
    RadBuildCtx  ctx  = build_ctx(0, 2);
    ctx.max_spec = 3;
    CHECK_OK(gemma4_bf16::declare(&b, &meta, &ctx));

    const RecWeight* wq0 = find_w(b, "mtp.blk.0.attn_q.weight");
    REQUIRE(wq0 != nullptr);
    CHECK_EQ(wq0->d.shape[0], 16 * 256);
    const RecWeight* lm = find_w(b, "mtp.output.weight");
    REQUIRE(lm != nullptr);
    CHECK_EQ(lm->d.shape[0], 131072);

    RadCtx c; c.b = &b; c.rank = 0; c.world = 2;
    RadBatch batch = head_batch(-1);
    c.batch = &batch;
    gemma4_bf16::step(&c, &batch);
    CHECK(c.step_fail.empty());
    const std::vector<std::string> got = issued_ops(b, c);
    std::vector<std::string> want = { "gather_rows", "embed_lookup", "all_reduce", "cast", "gemm_nt" };
    for (int l = 0; l < 4; ++l)
        for (const char* s : { "rmsnorm", "gemm_nt", "rmsnorm", "rope", "attn_paged", "gemm_nt",
                               "all_reduce", "rmsnorm", "add", "rmsnorm", "gemm_nt", "gelu_mul",
                               "gemm_nt", "all_reduce", "rmsnorm", "add", "scale" })
            want.push_back(s);
    for (const char* s : { "rmsnorm", "logits_gemm", "gemm_nt" }) want.push_back(s);
    CHECK_EQ(join(got), join(want));
}

TEST(gemma4_head_refuses_a_history_pass_shaped_for_a_cache_of_its_own) {
    RadBuilder b;
    RadModelMeta meta = gemma4_draft_meta();
    RadBuildCtx  ctx  = build_ctx();
    ctx.max_spec = 3;
    CHECK_OK(gemma4_bf16::declare(&b, &meta, &ctx));
    RadCtx c; c.b = &b; c.rank = 0; c.world = 1;
    RadBatch batch = head_batch(-1);
    batch.n_draft_out = 1;                 /* a history run with rows that do not draft */
    c.batch = &batch;
    gemma4_bf16::step(&c, &batch);
    CHECK(!c.step_fail.empty());
    CHECK(c.issues.empty());
}

TEST(gemma4_probe_names_the_heads_operating_depth) {
    RadArchProbe p{};
    RadModelMeta with = gemma4_draft_meta();
    CHECK_OK(gemma4_bf16::probe(&with, &p));
    CHECK_EQ(p.draft_depth, gemma4_bf16::kHeadDepth);
    CHECK_EQ(p.draft_depth_fixed, 0);
    RadArchProbe q{};
    RadModelMeta without = gemma4_meta();
    CHECK_OK(gemma4_bf16::probe(&without, &q));
    CHECK_EQ(q.draft_depth, 0);
}

/* ===================== gemma4: the 26B-A4B, a dense and a routed arm side by side ===================== */

namespace {

/* gemma-4-26B-A4B-it's text geometry cut to SIX layers -- five sliding then one full, the model's
 * own 5:1 -- with the routed arm on. The keys are the checkpoint's (text_config flattened), which
 * is what arch/gemma4 reads, and quant is empty: the container this plugin claims. */
const char* k_g4moe_keys[] = {
    "hidden_size", "num_attention_heads", "num_key_value_heads", "head_dim", "global_head_dim",
    "num_global_key_value_heads", "attention_k_eq_v", "vocab_size", "intermediate_size",
    "rms_norm_eps", "sliding_window", "final_logit_softcapping", "hidden_activation", "layer_types",
    "rope_parameters.sliding_attention.rope_theta", "rope_parameters.sliding_attention.rope_type",
    "rope_parameters.full_attention.rope_theta", "rope_parameters.full_attention.rope_type",
    "rope_parameters.full_attention.partial_rotary_factor", "enable_moe_block", "num_experts",
    "top_k_experts", "moe_intermediate_size",
};
const char* k_g4moe_vals[] = {
    "2816", "16", "8", "256", "512",
    "2", "true", "262144", "2112",
    "1e-06", "1024", "30.0", "gelu_pytorch_tanh",
    "[\"sliding_attention\", \"sliding_attention\", \"sliding_attention\", \"sliding_attention\", "
    "\"sliding_attention\", \"full_attention\"]",
    "10000.0", "default",
    "1000000.0", "proportional",
    "0.25", "true", "128",
    "8", "704",
};
static_assert(sizeof(k_g4moe_keys) == sizeof(k_g4moe_vals), "one value a key");

RadModelMeta gemma4_moe_meta() {
    RadModelMeta m{};
    m.arch_id     = "gemma4";
    m.name        = "test-gemma4-26b-a4b";
    m.quant       = "";
    m.n_layers    = 6;
    m.n_embd      = 2816;
    m.n_head      = 16;
    m.n_head_kv   = 8;
    m.head_dim    = 256;
    m.n_ff        = 2112;
    m.n_vocab     = 262144;
    m.n_ctx_train = 262144;
    m.rms_eps     = 1e-6f;
    m.n_kv        = (int)(sizeof(k_g4moe_keys) / sizeof(k_g4moe_keys[0]));
    m.kv_key      = k_g4moe_keys;
    m.kv_val      = k_g4moe_vals;
    return m;
}

int count_resolved(const RadBuilder& b, const std::string& name) {
    int n = 0;
    for (const auto& o : b.ops) if (o.op == name && o.resolved) ++n;
    return n;
}

int count_issued(const std::vector<std::string>& v, const std::string& name) {
    return (int)std::count(v.begin(), v.end(), name);
}

}  /* namespace */

TEST(a_gemma4_moe_trunk_declares_both_arms_and_the_joins) {
    RadBuilder b;
    RadModelMeta meta = gemma4_moe_meta();
    RadBuildCtx  ctx  = build_ctx();
    CHECK_OK(gemma4::declare(&b, &meta, &ctx));

    /* five sliding layers read q in the fused row (attn_paged_qrow), the full one attn_paged */
    CHECK_EQ(count_op(b, "attn_paged_qrow"), 5);
    CHECK_EQ(count_op(b, "attn_paged"),      1);
    CHECK_EQ(count_op(b, "kv_store"),   6);
    /* One join after attention and one after the two feed-forward arms, a layer. */
    CHECK_EQ(count_resolved(b, "norm_add_norm"),  6);
    CHECK_EQ(count_resolved(b, "join_add_scale"), 6);
    /* The routed arm: experts served bf16 where the container holds no encoding for them. */
    CHECK(count_op(b, "moe_gemm") > 0);
    CHECK_EQ(count_op(b, "moe_gemm_q"), 0);
    CHECK_EQ(count_op(b, "logit_softcap"), 1);
    CHECK_EQ(count_op(b, "all_reduce"),    0);   /* world 1 */

    for (const auto& o : b.ops)
        if (o.resolved) CHECK(o.uses_declared);
    for (const auto& w : b.weights)
        CHECK(find_map(b, w.name) != nullptr);
}

/* THE SLIDING GROUP IS FULL, with the window on the attention op: a WINDOW group is not
 * prefix-cached, and FULL keeps a hit (arch/gemma4/gemma4.cpp, the KV groups). */
TEST(gemma4_moe_kv_groups_are_both_full_and_the_window_rides_the_op) {
    RadBuilder b;
    RadModelMeta meta = gemma4_moe_meta();
    RadBuildCtx  ctx  = build_ctx();
    CHECK_OK(gemma4::declare(&b, &meta, &ctx));

    REQUIRE((int)b.kv_groups.size() == 2);
    for (const auto& g : b.kv_groups) {
        CHECK_EQ((int)g.d.kind, RAD_KV_FULL);
        CHECK_EQ(g.d.window, 0);
    }
    const RecOp* sl = find_op(b, "attn_paged_qrow", 0);
    REQUIRE(sl != nullptr);
    CHECK_EQ(pint(sl, "head_dim"), 256);
    CHECK_EQ(pint(sl, "window"),   1024);
    const RecOp* fu = find_op(b, "attn_paged", 0);
    REQUIRE(fu != nullptr);
    CHECK_EQ(pint(fu, "head_dim"), 512);
    CHECK_EQ(pint(fu, "gqa"),      8);
    CHECK_EQ(pint(fu, "window"),   0);
}

/* PROPORTIONAL ROPE IS NOT A PARTIAL ROTARY: the full layers rotate the whole 512-wide head as a
 * NeoX pair (j, j + 256), with every frequency past pair 63 divided away by the YaRN ramp. A
 * rotary_dim of 128 would pair (j, j + 64) -- fluent, and wrong. */
TEST(gemma4_full_rope_is_the_whole_head_with_the_frequencies_past_64_pairs_cut) {
    RadBuilder b;
    RadModelMeta meta = gemma4_moe_meta();
    RadBuildCtx  ctx  = build_ctx();
    CHECK_OK(gemma4::declare(&b, &meta, &ctx));

    int full = 0;
    for (const auto& o : b.ops) {
        if (o.op != "rope" || pint(&o, "head_dim") != 512) continue;
        ++full;
        CHECK_EQ(pint(&o, "rotary_dim"), 512);
        CHECK_EQ(pstr(&o, "mode"), std::string("neox"));
        CHECK_NEAR(pflt(&o, "theta"),     1e6, 1.0);
        CHECK_NEAR(pflt(&o, "yarn_low"),  63.5, 1e-9);
        CHECK_NEAR(pflt(&o, "yarn_high"), 64.0, 1e-9);
        CHECK(pflt(&o, "yarn_factor") >= 1e30);
    }
    CHECK(full > 0);
}

/* Where no kernel library serves a join, the plugin declares the rmsnorm / add chain instead and
 * issues that -- and libref has no row for the joins precisely so that this path stays reachable
 * (docs/OPS.md). */
TEST(gemma4_falls_back_to_the_chain_where_no_join_resolves) {
    std::vector<std::string> fused, chain;
    for (int refuse = 0; refuse < 2; ++refuse) {
        RadBuilder b;
        if (refuse) { b.refuse.insert("norm_add_norm"); b.refuse.insert("join_add_scale"); }
        RadModelMeta meta = gemma4_moe_meta();
        RadBuildCtx  ctx  = build_ctx();
        CHECK_OK(gemma4::declare(&b, &meta, &ctx));

        RadCtx c; c.b = &b; c.rank = 0; c.world = 1;
        RadBatch batch = decode_batch();
        c.batch = &batch;
        gemma4::step(&c, &batch);
        CHECK(c.step_fail.empty());
        (refuse ? chain : fused) = issued_ops(b, c);
    }
    CHECK_EQ(count_issued(fused, "norm_add_norm"),  6);
    CHECK_EQ(count_issued(fused, "join_add_scale"), 6);
    CHECK_EQ(count_issued(chain, "norm_add_norm"),  0);
    CHECK_EQ(count_issued(chain, "join_add_scale"), 0);
    for (const auto* v : { &fused, &chain }) {
        CHECK_EQ(count_issued(*v, "attn_paged_qrow"), 5);
        CHECK_EQ(count_issued(*v, "attn_paged"),      1);
    }
    /* The chain is longer, by the norms and adds the joins fold in. */
    CHECK(count_issued(chain, "rmsnorm") > count_issued(fused, "rmsnorm"));
    CHECK(count_issued(chain, "add") > count_issued(fused, "add"));
}

/* Both Gemma 4 plugins state the model's reply format, and it is one declaration. */
TEST(both_gemma4_plugins_export_one_reply_format) {
    RadModelMeta moe = gemma4_moe_meta(), dense = gemma4_meta();
    CHECK(gemma4::chat_format(&moe) == rad::arch::gemma4_chat_format());
    CHECK(gemma4_bf16::chat_format(&dense) == rad::arch::gemma4_chat_format());
}

/* ================== gemma4 + DFlash: the drafter's taps, live where they are written ================== */

namespace {

/* The MoE trunk above with z-lab's DFlash drafter merged: five layers, four sliding and one full,
 * reading the trunk at layers 1, 3 and 5. */
std::vector<const char*> g4df_keys() {
    std::vector<const char*> k(std::begin(k_g4moe_keys), std::end(k_g4moe_keys));
    for (const char* s : { "draft.architectures", "draft.num_hidden_layers", "draft.head_dim",
                           "draft.num_attention_heads", "draft.num_key_value_heads",
                           "draft.intermediate_size", "draft.rms_norm_eps", "draft.rope_theta",
                           "draft.hidden_size", "draft.vocab_size", "draft.block_size",
                           "draft.dflash_config.target_layer_ids",
                           "draft.dflash_config.mask_token_id", "draft.layer_types",
                           "draft.sliding_window" })
        k.push_back(s);
    return k;
}
std::vector<const char*> g4df_vals() {
    std::vector<const char*> v(std::begin(k_g4moe_vals), std::end(k_g4moe_vals));
    for (const char* s : { "[\"DFlashDraftModel\"]", "5", "128", "32", "8", "5632", "1e-06",
                           "1000000.0", "2816", "262144", "16", "[1, 3, 5]", "4",
                           "[\"sliding_attention\", \"sliding_attention\", \"sliding_attention\", "
                           "\"sliding_attention\", \"full_attention\"]",
                           "2048" })
        v.push_back(s);
    return v;
}

int buf_named(const RadBuilder& b, const char* name) {
    for (size_t i = 0; i < b.bufs.size(); ++i)
        if (b.bufs[i].name == name) return (int)i + 1;
    return 0;
}

}  /* namespace */

/* DFlash proposes its block in one pass, so the depth the probe names is the block it was trained
 * at less the anchor, and fixed; a container without the drafter, or with a DFlash2 one, which
 * this plugin does not serve, names none. */
TEST(gemma4_probe_names_the_dflash_blocks_depth) {
    std::vector<const char*> keys = g4df_keys(), vals = g4df_vals();
    RadModelMeta meta = gemma4_moe_meta();
    meta.n_kv   = (int)keys.size();
    meta.kv_key = keys.data();
    meta.kv_val = vals.data();
    RadArchProbe p{};
    CHECK_OK(gemma4::probe(&meta, &p));
    CHECK_EQ(p.draft_depth, 15);
    CHECK_EQ(p.draft_depth_fixed, 1);

    for (size_t i = 0; i < keys.size(); ++i)
        if (!std::strcmp(keys[i], "draft.architectures")) vals[i] = "[\"DFlash2DraftModel\"]";
    meta.kv_val = vals.data();
    RadArchProbe q{};
    CHECK_OK(gemma4::probe(&meta, &q));
    CHECK_EQ(q.draft_depth, 0);

    RadModelMeta plain = gemma4_moe_meta();
    RadArchProbe r{};
    CHECK_OK(gemma4::probe(&plain, &r));
    CHECK_EQ(r.draft_depth, 0);
}

/* THE TAP IS DECLARED WHERE IT IS ISSUED. The buffer planner takes liveness from declaration order,
 * so `dflash_src` is live from its first DECLARED write. A tap op declared once after the whole
 * trunk -- and issued inside it, at each tap layer -- made the buffer look born at the end, and the
 * plan was free to put it on top of `moe_edn`, which every MoE layer writes. At --max-num-seqs 16
 * it did: every layer after a tap overwrote what the drafter reads, and acceptance fell to 2% with
 * the reply still fluent. The two ranges must overlap, so no plan can share them. */
TEST(gemma4_dflash_taps_are_live_from_the_layer_that_writes_them) {
    const std::vector<const char*> keys = g4df_keys(), vals = g4df_vals();
    RadModelMeta meta = gemma4_moe_meta();
    meta.n_kv   = (int)keys.size();
    meta.kv_key = keys.data();
    meta.kv_val = vals.data();
    RadBuilder b;
    RadBuildCtx ctx = build_ctx();
    ctx.max_spec = 15;
    CHECK_OK(gemma4::declare(&b, &meta, &ctx));

    const int src = buf_named(b, "dflash_src"), edn = buf_named(b, "moe_edn");
    REQUIRE(src > 0 && edn > 0);
    int first_src = -1, last_edn = -1;
    for (size_t i = 0; i < b.ops.size(); ++i)
        for (rad_buf w : b.ops[i].writes) {
            if ((int)w == src && first_src < 0) first_src = (int)i;
            if ((int)w == edn) last_edn = (int)i;
        }
    REQUIRE(first_src >= 0 && last_edn >= 0);
    CHECK(first_src < last_edn);

    /* And a trunk step writes each tap once: three taps, three copies into `dflash_src`. */
    RadCtx c; c.b = &b; c.rank = 0; c.world = 1;
    RadBatch batch = decode_batch();
    c.batch = &batch;
    gemma4::step(&c, &batch);
    CHECK(c.step_fail.empty());
    int taps = 0;
    for (const auto& i : c.issues) {
        const RecOp* o = b.op_of(i.op);
        if (o && std::find(o->writes.begin(), o->writes.end(), (rad_buf)src) != o->writes.end())
            ++taps;
    }
    CHECK_EQ(taps, 3);
}

/* The sliding layers' attention reads q where the fused projection left it -- no copy between the
 * qkv projection and the attention -- where attn_paged_qrow is served, and lifts q for attn_paged
 * where it is not. */
TEST(gemma4_sliding_attention_reads_q_in_the_fused_row) {
    /* Served, attn_paged_qrow reads the slice and nothing is lifted; refused -- a hierarchy where
     * nothing serves it -- q is lifted into q_s for attn_paged, and the slice reaches no attn_paged
     * either way, since that op may resolve to a kernel that reads q only dense. */
    for (int refuse = 0; refuse < 2; ++refuse) {
        RadBuilder b;
        if (refuse) b.refuse.insert("attn_paged_qrow");
        RadModelMeta meta = gemma4_moe_meta();
        RadBuildCtx  ctx  = build_ctx();
        CHECK_OK(gemma4::declare(&b, &meta, &ctx));
        const int qkv = buf_named(b, "qkv_s"), qs = buf_named(b, "q_s");
        REQUIRE(qkv > 0);
        CHECK_EQ(qs > 0, refuse == 1);
        auto reads = [](const RecOp& o, int buf) {
            return buf > 0 && std::find(o.reads.begin(), o.reads.end(), (rad_buf)buf) != o.reads.end();
        };
        int qrow = 0, paged_slice = 0, paged_lifted = 0;
        for (const auto& o : b.ops) {
            if (!o.resolved) continue;
            if (o.op == "attn_paged_qrow" && reads(o, qkv)) ++qrow;
            if (o.op == "attn_paged" && reads(o, qkv)) ++paged_slice;
            if (o.op == "attn_paged" && reads(o, qs)) ++paged_lifted;
        }
        const int sliding = refuse ? paged_lifted : qrow;
        CHECK(sliding > 0);
        CHECK_EQ(refuse ? qrow : paged_lifted, 0);
        CHECK_EQ(paged_slice, 0);
        CHECK_EQ(count_op(b, "cast"), refuse ? sliding : 0);   /* the lifts; no drafter, no taps */

        RadCtx c; c.b = &b; c.rank = 0; c.world = 1;
        RadBatch batch = decode_batch();
        c.batch = &batch;
        gemma4::step(&c, &batch);
        CHECK(c.step_fail.empty());
        const std::vector<std::string> issued = issued_ops(b, c);
        CHECK_EQ(count_issued(issued, "attn_paged_qrow"), refuse ? 0 : sliding);
        CHECK_EQ(count_issued(issued, "cast"), refuse ? sliding : 0);
        for (const auto& o : b.ops)
            if (o.resolved) CHECK(o.uses_declared);
    }
}

/* The feed-forward join writes the next layer's input norm: with the joins served, the only
 * rmsnorm from the residual `x` into `h` is layer 0's (nothing precedes it), the final norm is the
 * last join's, and every join writes `h`. Refused, the chain declares all of them again. */
TEST(gemma4_feed_forward_join_writes_the_next_input_norm) {
    for (int refuse = 0; refuse < 2; ++refuse) {
        RadBuilder b;
        if (refuse) { b.refuse.insert("norm_add_norm"); b.refuse.insert("join_add_scale"); }
        RadModelMeta meta = gemma4_moe_meta();
        RadBuildCtx  ctx  = build_ctx();
        CHECK_OK(gemma4::declare(&b, &meta, &ctx));
        const int x = buf_named(b, "x"), h = buf_named(b, "h");
        REQUIRE(x > 0 && h > 0);
        int x_to_h = 0, joins_to_h = 0;
        for (const auto& o : b.ops) {
            if (!o.resolved) continue;
            const bool rx = std::find(o.reads.begin(), o.reads.end(), (rad_buf)x) != o.reads.end();
            const bool wh = std::find(o.writes.begin(), o.writes.end(), (rad_buf)h) != o.writes.end();
            if (o.op == "rmsnorm" && rx && wh) ++x_to_h;
            if (o.op == "join_add_scale" && wh) ++joins_to_h;
        }
        /* fused: layer 0's input norm. Chained: six input norms, six pre-feedforward norms, the
         * final norm. */
        CHECK_EQ(x_to_h, refuse ? 13 : 1);
        CHECK_EQ(joins_to_h, refuse ? 0 : 6);

        RadCtx c; c.b = &b; c.rank = 0; c.world = 1;
        RadBatch batch = decode_batch();
        c.batch = &batch;
        gemma4::step(&c, &batch);
        CHECK(c.step_fail.empty());
        const std::vector<std::string> issued = issued_ops(b, c);
        CHECK_EQ(count_issued(issued, "join_add_scale"), refuse ? 0 : 6);
        CHECK_EQ(count_issued(issued, "logits_gemm"), 1);
    }
}

/* At decode heights the router, its top-k and the sort are one launch (libr4d's
 * router_gemm_topk_scatter); refused, the pair (router_topk_scatter) behind the router GEMM; both
 * refused, the three separate ops as before. The routing's buffers are the same either way. */
TEST(gemma4_routes_a_decode_step_in_one_launch) {
    for (int refuse = 0; refuse < 3; ++refuse) {
        RadBuilder b;
        if (refuse >= 1) b.refuse.insert("router_gemm_topk_scatter");
        if (refuse >= 2) b.refuse.insert("router_topk_scatter");
        RadModelMeta meta = gemma4_moe_meta();
        RadBuildCtx  ctx  = build_ctx();
        CHECK_OK(gemma4::declare(&b, &meta, &ctx));
        RadCtx c; c.b = &b; c.rank = 0; c.world = 1;
        RadBatch batch = decode_batch();
        c.batch = &batch;
        gemma4::step(&c, &batch);
        CHECK(c.step_fail.empty());
        const std::vector<std::string> issued = issued_ops(b, c);
        CHECK_EQ(count_issued(issued, "router_gemm_topk_scatter"), refuse == 0 ? 6 : 0);
        CHECK_EQ(count_issued(issued, "router_topk_scatter"), refuse == 1 ? 6 : 0);
        CHECK_EQ(count_issued(issued, "router_topk"), refuse == 2 ? 6 : 0);
        CHECK_EQ(count_issued(issued, "moe_scatter"), refuse == 2 ? 6 : 0);
        /* the per-expert scale and the experts' gather run whichever form routed */
        CHECK_EQ(count_issued(issued, "expert_scale"), 6);
        CHECK_EQ(count_issued(issued, "moe_gather"), 6);
    }
}

/* The per-expert scale is one launch where `expert_scale` is served, and the table lookup and the
 * multiply where it is not -- the same buffers read and written either way. */
TEST(gemma4_scales_the_routing_weights_in_one_launch) {
    for (int refuse = 0; refuse < 2; ++refuse) {
        RadBuilder b;
        if (refuse) b.refuse.insert("expert_scale");
        RadModelMeta meta = gemma4_moe_meta();
        RadBuildCtx  ctx  = build_ctx();
        CHECK_OK(gemma4::declare(&b, &meta, &ctx));
        RadCtx c; c.b = &b; c.rank = 0; c.world = 1;
        RadBatch batch = decode_batch();
        c.batch = &batch;
        gemma4::step(&c, &batch);
        CHECK(c.step_fail.empty());
        const std::vector<std::string> issued = issued_ops(b, c);
        CHECK_EQ(count_issued(issued, "expert_scale"), refuse ? 0 : 6);
        CHECK_EQ(count_issued(issued, "embed_lookup"), refuse ? 1 + 6 : 1);   /* + the token embedding */
        CHECK_EQ(count_issued(issued, "mul"), refuse ? 6 : 0);
        for (const auto& o : b.ops)
            if (o.resolved) CHECK(o.uses_declared);
    }
}

/* The drafter's head reads the container's block-fp8 copy of the target's table where it holds one
 * -- `dflash.draft_head.weight` -- through quant_act_fp8 and gemm_nt_q, and the bf16 table through
 * gemm_nt where it does not. The copy is declared only in the first case, so a container converted
 * without the recipe line is served exactly as before. */
TEST(gemma4_dflash_head_reads_the_fp8_copy_where_the_container_holds_one) {
    const std::vector<const char*> keys = g4df_keys(), vals = g4df_vals();
    for (int fp8 = 0; fp8 < 2; ++fp8) {
        RadModelMeta meta = gemma4_moe_meta();
        meta.n_kv   = (int)keys.size();
        meta.kv_key = keys.data();
        meta.kv_val = vals.data();
        RadBuilder b;
        if (fp8)
            b.encs = { { "dflash.draft_head", rad_enc_affine(RAD_F8E4M3, RAD_BF16, 128, 128) } };
        RadBuildCtx ctx = build_ctx();
        ctx.max_spec = 15;
        CHECK_OK(gemma4::declare(&b, &meta, &ctx));
        CHECK_EQ(find_w(b, "dflash.draft_head.weight") != nullptr, fp8 == 1);

        const int dlog = buf_named(b, "df_dlog"), selh = buf_named(b, "df_selh");
        REQUIRE(dlog > 0 && selh > 0);
        const RecOp* head = nullptr;
        for (const auto& o : b.ops)
            if (o.resolved &&
                std::find(o.writes.begin(), o.writes.end(), (rad_buf)dlog) != o.writes.end())
                head = &o;
        REQUIRE(head != nullptr);
        CHECK_EQ(head->op, std::string(fp8 ? "gemm_nt_q" : "gemm_nt"));
        const bool reads_selh =
            std::find(head->reads.begin(), head->reads.end(), (rad_buf)selh) != head->reads.end();
        CHECK_EQ(reads_selh, fp8 == 0);

        /* and a draft pass issues it */
        RadCtx c; c.b = &b; c.rank = 0; c.world = 1;
        RadBatch batch = decode_batch();
        batch.draft_pass = 1;
        c.batch = &batch;
        gemma4::step(&c, &batch);
        CHECK(c.step_fail.empty());
        int head_issues = 0;
        for (const auto& i : c.issues)
            if (b.op_of(i.op) == head) ++head_issues;
        CHECK_EQ(head_issues, 1);
    }
}

/* THE DRAFTER'S RESIDUAL ADD, NORM AND QUANTISER IN ONE LAUNCH (`rmsnorm_quant_fp8`): ten a draft
 * pass over five layers, each layer's two inputs, layer 0's attention input taking x as the
 * embedding left it -- and one `add` left, the last layer's, ahead of the final norm. Refused, the
 * chain: two adds and two quantisers of x a layer. */
TEST(gemma4_dflash_folds_the_residual_add_norm_and_quantiser_into_one_launch) {
    const std::vector<const char*> keys = g4df_keys(), vals = g4df_vals();
    for (int refuse = 0; refuse < 2; ++refuse) {
        RadModelMeta meta = gemma4_moe_meta();
        meta.n_kv   = (int)keys.size();
        meta.kv_key = keys.data();
        meta.kv_val = vals.data();
        RadBuilder b;
        if (refuse) b.refuse.insert("rmsnorm_quant_fp8");
        RadBuildCtx ctx = build_ctx();
        ctx.max_spec = 15;
        CHECK_OK(gemma4::declare(&b, &meta, &ctx));

        RadCtx c; c.b = &b; c.rank = 0; c.world = 1;
        RadBatch batch = decode_batch();
        batch.draft_pass = 1;
        c.batch = &batch;
        gemma4::step(&c, &batch);
        CHECK(c.step_fail.empty());
        const std::vector<std::string> ops = issued_ops(b, c);
        CHECK_EQ(count_issued(ops, "rmsnorm_quant_fp8"), refuse ? 0 : 10);
        CHECK_EQ(count_issued(ops, "add"), refuse ? 10 : 1);
        /* x's quantiser twice a layer in the chain; the attention output's once a layer always */
        CHECK_EQ(count_issued(ops, "quant_act_fp8"), refuse ? 15 : 5);
        if (refuse) continue;

        /* the delta then the residual x past layer 0; layer 0 reads x and adds nothing */
        const uint32_t x = (uint32_t)buf_named(b, "df_x"), h = (uint32_t)buf_named(b, "df_h");
        int k = 0;
        for (const auto& i : c.issues) {
            const RecOp* o = b.op_of(i.op);
            if (!o || o->op != "rmsnorm_quant_fp8") continue;
            REQUIRE(i.opd.size() == 6);
            if (k++ == 0) {
                CHECK_EQ(i.opd[0].handle, x);
                CHECK_EQ((int)i.opd[1].kind, (int)RAD_OPK_NONE);
            } else {
                CHECK_EQ(i.opd[0].handle, h);
                CHECK_EQ(i.opd[1].handle, x);
            }
        }
    }
}

/* ============ gemma4: the prefill overlap -- two slices, the reductions on lane 1 ============ */

namespace {

/* The elements [lo, hi) of its buffer an operand can reach, whole rows at the declared width. False
 * for an operand that is not a buffer. */
bool reach(const RadBuilder& b, const RadOperand& o, rad_buf* buf, int64_t* lo, int64_t* hi) {
    if (o.kind != RAD_OPK_BUF || o.handle == 0 || o.handle > b.bufs.size()) return false;
    const RadBufDecl& d = b.bufs[o.handle - 1].d;
    int64_t pitch = 1;
    for (uint32_t i = 1; i < d.rank; ++i) pitch *= d.shape[i];
    *buf = o.handle;
    *lo  = o.offset - o.offset % pitch;
    *hi  = *lo + (o.rows > 0 ? o.rows : d.shape[0]) * pitch;
    return true;
}

/* Whether issue a runs before issue b (a < b): on one lane by issue order, across the two only
 * through a join from a's lane to b's issued between them. */
bool ordered(const RadCtx& c, size_t a, size_t b) {
    const int la = c.issues[a].lane, lb = c.issues[b].lane;
    if (la == lb) return true;
    for (const RecJoin& j : c.joins)
        if (j.from == la && j.to == lb && j.at > a && j.at <= b) return true;
    return false;
}

/* Pairs of issues on different lanes that reach a common element with nothing ordering them.
 * Every operand is taken as read and written, which can only over-count. */
int races(const RadBuilder& b, const RadCtx& c) {
    int n = 0;
    for (size_t i = 0; i < c.issues.size(); ++i)
        for (size_t j = i + 1; j < c.issues.size(); ++j) {
            if (ordered(c, i, j)) continue;
            bool meet = false;
            for (const RadOperand& p : c.issues[i].opd)
                for (const RadOperand& q : c.issues[j].opd) {
                    rad_buf bp = 0, bq = 0;
                    int64_t pl = 0, ph = 0, ql = 0, qh = 0;
                    if (reach(b, p, &bp, &pl, &ph) && reach(b, q, &bq, &ql, &qh) && bp == bq &&
                        pl < qh && ql < ph)
                        meet = true;
                }
            n += meet ? 1 : 0;
        }
    return n;
}

/* One prompt of T tokens, its last sampled. */
RadBatch one_prompt(int64_t T, const int32_t* out) {
    RadBatch b{};
    b.phase       = RAD_PHASE_PREFILL;
    b.n_tok       = T;
    b.n_seq       = 1;
    b.max_q_len   = T;
    b.max_ctx_len = T;
    b.n_out       = 1;
    b.out_ids     = out;
    return b;
}

/* Rows issued, summed by op: a slice's n is its rows, a whole step's RAD_N_BATCH is T. */
std::map<std::string, int64_t> rows_by_op(const RadBuilder& b, const RadCtx& c, int64_t T) {
    std::map<std::string, int64_t> w;
    for (const auto& i : c.issues) {
        const RecOp* o = b.op_of(i.op);
        w[o ? o->op : "<null>"] += i.n < 0 ? T : i.n;
    }
    return w;
}

/* The n of each issue of one op, in issue order. */
std::vector<int64_t> ns_of(const RadBuilder& b, const RadCtx& c, const char* op) {
    std::vector<int64_t> v;
    for (const auto& i : c.issues) {
        const RecOp* o = b.op_of(i.op);
        if (o && o->op == op) v.push_back(i.n);
    }
    return v;
}

bool noted(const RadBuilder& b, const char* text) {
    for (const auto& n : b.notes)
        if (n.find(text) != std::string::npos) return true;
    return false;
}

}  /* namespace */

/* A PREFILL CHUNK IN TWO SLICES (arch/gemma4, trunk_overlap). What a recorder can check is the
 * order and the work: every reduction rides lane 1 behind its producer and ahead of its consumer,
 * nothing else does, the cut is a whole number of routed passes, and the slices issue exactly the
 * rows the whole step issues -- the same routed passes, the drafter's taps -- which is what makes
 * the output the whole step's. A chunk under two passes, and a decode step, run whole: their
 * reductions on lane 0 and the dense arm on lane 1 beside the routed arm (trunk), with nothing
 * unordered either. */
TEST(a_gemma4_prefill_chunk_runs_as_two_slices_with_its_reductions_on_the_second_lane) {
    const std::vector<const char*> keys = g4df_keys(), vals = g4df_vals();
    const int64_t E = 2816, L = 6;
    auto model = [&](RadBuilder& b, bool whole) {
        RadModelMeta meta = gemma4_moe_meta();
        meta.n_kv   = (int)keys.size();
        meta.kv_key = keys.data();
        meta.kv_val = vals.data();
        RadBuildCtx ctx = build_ctx(0, 4);
        ctx.max_tok  = 8192;
        ctx.max_spec = 15;
        /* The lossy wire runs every chunk whole: nothing shows a slice gets the bits the whole
         * step gets on it. */
        if (whole) ctx.tp_wire_lossy = 1;
        return gemma4::declare(&b, &meta, &ctx);
    };
    auto run = [&](RadBuilder& b, RadCtx& c, RadBatch& batch) {
        c.b = &b; c.rank = 0; c.world = 4; c.batch = &batch;
        gemma4::step(&c, &batch);
    };

    struct Case { int64_t T, cut; };
    for (const Case k : { Case{8192, 4096}, Case{6144, 4096}, Case{6143, 2048}, Case{4096, 2048},
                          Case{4095, 0} }) {
        const int32_t out[1] = { (int32_t)(k.T - 1) };
        RadBuilder b;
        CHECK_OK(model(b, false));
        CHECK(noted(b, "prefill overlap: a chunk of two routed passes"));
        CHECK_EQ((int)b.concurrent.size(), 5);
        for (const char* name : { "o", "ff2", "h", "gate_up", "ffn" })
            CHECK(std::count(b.concurrent.begin(), b.concurrent.end(),
                             (rad_buf)buf_named(b, name)) == 1);
        RadBatch batch = one_prompt(k.T, out);
        RadCtx c;
        run(b, c, batch);
        CHECK(c.step_fail.empty());
        CHECK_EQ(c.lane, 0);
        CHECK_EQ(races(b, c), 0);

        std::vector<int64_t> lane1;   /* the reductions on lane 1 */
        int dense1 = 0;               /* and the dense arm's launches */
        for (const auto& i : c.issues) {
            if (i.lane != 1) continue;
            const RecOp* o = b.op_of(i.op);
            REQUIRE(o != nullptr);
            if (o->op == "all_reduce") lane1.push_back(i.n);
            else ++dense1;
        }
        if (k.cut == 0) {
            CHECK(lane1.empty());
            CHECK_EQ(dense1, 3 * (int)L);    /* gate_up, act_mul, down: beside the routed arm */
        } else {
            CHECK_EQ(dense1, 0);
            REQUIRE(lane1.size() == (size_t)(4 * L));
            for (int64_t l = 0; l < L; ++l) {
                CHECK_EQ(lane1[4 * l + 0], k.cut * E);               /* attention, slice A */
                CHECK_EQ(lane1[4 * l + 1], (k.T - k.cut) * E);       /* attention, slice B */
                CHECK_EQ(lane1[4 * l + 2], 2 * k.cut * E);           /* both arms, slice A */
                CHECK_EQ(lane1[4 * l + 3], 2 * (k.T - k.cut) * E);   /* both arms, slice B */
            }
        }

        /* The whole step, on the lossy wire: the same rows by op, the same routed passes. Its
         * reductions stay on lane 0 and only the dense arm takes the second. */
        RadBuilder w;
        CHECK_OK(model(w, true));
        CHECK(noted(w, "prefill overlap: off (the lossy all-reduce wire)"));
        CHECK(std::count(w.concurrent.begin(), w.concurrent.end(), (rad_buf)buf_named(w, "o")) == 0);
        RadBatch wbatch = one_prompt(k.T, out);
        RadCtx wc;
        run(w, wc, wbatch);
        CHECK(wc.step_fail.empty());
        CHECK_EQ(races(w, wc), 0);
        for (const auto& i : wc.issues) {
            const RecOp* o = w.op_of(i.op);
            if (i.lane == 1) CHECK(o == nullptr || o->op != "all_reduce");
        }
        CHECK(rows_by_op(b, c, k.T) == rows_by_op(w, wc, k.T));
        CHECK(ns_of(b, c, "moe_gather") == ns_of(w, wc, "moe_gather"));
        CHECK_EQ((int)ns_of(b, c, "cast").size(), k.cut ? 6 : 3);   /* three taps, a slice each */
    }

    /* A decode step: the reductions on lane 0, the dense arm on lane 1 joined in before the
     * feed-forward's, nothing unordered. */
    RadBuilder b;
    CHECK_OK(model(b, false));
    CHECK(noted(b, "the two arms: in a step that runs whole"));
    RadBatch d = decode_batch();
    RadCtx c;
    run(b, c, d);
    CHECK(c.step_fail.empty());
    CHECK_EQ(c.lane, 0);
    CHECK_EQ(races(b, c), 0);
    int dense1 = 0;
    for (const auto& i : c.issues) {
        const RecOp* o = b.op_of(i.op);
        REQUIRE(o != nullptr);
        if (o->op == "all_reduce") CHECK_EQ(i.lane, 0);
        if (i.lane == 1) {
            ++dense1;
            CHECK(o->op == "gemm_nt" || o->op == "act_mul");
        }
    }
    CHECK_EQ(dense1, 3 * (int)L);
    CHECK_EQ((int)c.joins.size(), 2 * (int)L);
}

/* WHERE NO LOADED LIBRARY DECLARES THE FUSED OPS -- a CPU-only build, a hierarchy without libr4d --
 * asking for one would stop the engine, so the plugin asks first (rad_op_declared) and declares
 * the chains: the rmsnorm / add joins, embed_lookup and mul for the expert scale, and q lifted for
 * attn_paged. It never asks for an undeclared op. */
TEST(gemma4_without_the_fused_ops_declares_the_chains_and_asks_for_no_undeclared_op) {
    const RadEncoding fp8 = rad_enc_affine(RAD_F8E4M3, RAD_BF16, 128, 128);
    RadBuilder b;
    b.encs = { { "ffn_gate_up_exps", fp8 } };
    for (const char* op : { "norm_add_norm", "norm_add_norm_route", "join_add_scale",
                            "expert_scale", "attn_paged_qrow" })
        b.undeclared.insert(op);
    RadModelMeta meta = gemma4_moe_meta();
    RadBuildCtx  ctx  = build_ctx();
    CHECK_OK(gemma4::declare(&b, &meta, &ctx));
    CHECK(b.asked_undeclared.empty());
    CHECK(noted(b, "sandwich joins: 0 of 12 fused"));
    CHECK(noted(b, "routed inputs: 0 of 6"));
    CHECK(noted(b, "sliding attention: q lifted"));

    RadCtx c; c.b = &b; c.rank = 0; c.world = 1;
    RadBatch batch = decode_batch();
    c.batch = &batch;
    gemma4::step(&c, &batch);
    CHECK(c.step_fail.empty());
    const std::vector<std::string> ops = issued_ops(b, c);
    CHECK_EQ(count_issued(ops, "rmsnorm_quant_fp8"), 6);
    CHECK_EQ(count_issued(ops, "cast"), 5);
    CHECK(count_issued(ops, "add") > 0);
}

/* THE ATTENTION JOIN WRITES THE ROUTED ARM'S INPUTS on a layer whose gate_up is block fp8
 * (norm_add_norm_route): the router's norm into moe_rn and the experts' codes into
 * moe_hq / moe_hqs, so a step issues neither the router's rmsnorm nor rmsnorm_quant_fp8. Refused,
 * norm_add_norm and the two launches. A tp-4 prefill through the overlap keeps every reduction
 * ordered with the route form too. */
TEST(gemma4_attention_join_writes_the_routed_inputs_on_fp8_experts) {
    const RadEncoding fp8 = rad_enc_affine(RAD_F8E4M3, RAD_BF16, 128, 128);
    std::map<std::string, int> issued[2];
    for (int refuse = 0; refuse < 2; ++refuse) {
        RadBuilder b;
        b.encs = { { "ffn_gate_up_exps", fp8 } };
        if (refuse) b.refuse.insert("norm_add_norm_route");
        RadModelMeta meta = gemma4_moe_meta();
        RadBuildCtx  ctx  = build_ctx();
        CHECK_OK(gemma4::declare(&b, &meta, &ctx));
        CHECK_EQ(count_resolved(b, "norm_add_norm_route"), refuse ? 0 : 6);
        CHECK_EQ(count_resolved(b, "norm_add_norm"), refuse ? 6 : 0);
        CHECK(noted(b, refuse ? "routed inputs: 0 of 6" : "routed inputs: 6 of 6"));
        if (!refuse) {
            const RecOp* r = find_op(b, "norm_add_norm_route");
            REQUIRE(r != nullptr);
            for (const char* name : { "moe_rn", "moe_hq", "moe_hqs", "x", "h" })
                CHECK(std::count(r->writes.begin(), r->writes.end(),
                                 (rad_buf)buf_named(b, name)) == 1);
        }

        RadCtx c; c.b = &b; c.rank = 0; c.world = 1;
        RadBatch batch = decode_batch();
        c.batch = &batch;
        gemma4::step(&c, &batch);
        CHECK(c.step_fail.empty());
        for (const auto& n : issued_ops(b, c)) ++issued[refuse][n];
    }
    CHECK_EQ(issued[0]["norm_add_norm_route"], 6);
    CHECK_EQ(issued[0]["norm_add_norm"], 0);
    CHECK_EQ(issued[0]["rmsnorm_quant_fp8"], 0);
    CHECK_EQ(issued[1]["norm_add_norm_route"], 0);
    CHECK_EQ(issued[1]["norm_add_norm"], 6);
    CHECK_EQ(issued[1]["rmsnorm_quant_fp8"], 6);
    CHECK_EQ(issued[1]["rmsnorm"] - issued[0]["rmsnorm"], 6);   /* the router's input norm */
    CHECK_EQ(issued[0]["moe_gemm_q"], 6);

    /* tp 4, an 8192-token chunk in two slices */
    RadBuilder b;
    b.encs = { { "ffn_gate_up_exps", fp8 } };
    RadModelMeta meta = gemma4_moe_meta();
    RadBuildCtx  ctx  = build_ctx(0, 4);
    ctx.max_tok = 8192;
    CHECK_OK(gemma4::declare(&b, &meta, &ctx));
    CHECK(noted(b, "prefill overlap: a chunk of two routed passes"));
    const int32_t out[1] = { 8191 };
    RadBatch batch = one_prompt(8192, out);
    RadCtx c; c.b = &b; c.rank = 0; c.world = 4; c.batch = &batch;
    gemma4::step(&c, &batch);
    CHECK(c.step_fail.empty());
    CHECK_EQ(races(b, c), 0);
    CHECK_EQ(count_issued(issued_ops(b, c), "norm_add_norm_route"), 12);
    CHECK_EQ(count_issued(issued_ops(b, c), "rmsnorm_quant_fp8"), 0);
}
