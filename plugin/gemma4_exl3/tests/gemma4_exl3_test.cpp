/* gemma4_exl3_test.cpp -- the declared graph of the gemma4_exl3 architecture plugin, with the fakes of
 * tests/arch_fakes.h (no GPU, no model file): an EXL3-V3 container's trunk linears become exl3i_dense ops,
 * the residual junctions write the bf16 norm row they read, tensor parallelism above 1 is refused, and a step
 * issues them.
 */

#define RAD_ARCH_NO_EXPORTS 1
#undef NDEBUG   /* the checks below are assert()s: keep them in a Release build */

#include "arch_fakes.h"
#include "exl3i_encoding.h"

/* The container: these weights answer exl3i encodings, every other weight the fakes' (plain bf16). */
struct V3Weight { std::string name; int m, cb, stacked; int64_t rows, cols; };
static std::vector<V3Weight> g_v3;
static int test_weight_encoding(RadBuilder* b, const char* source, RadEncoding* out, int64_t* shape, uint32_t* rank) {
    for (const auto& w : g_v3)
        if (source && w.name == source)
            return exl3i_encoding_make(w.m, w.cb, w.stacked, w.rows, w.cols, out);
    return rad_weight_encoding(b, source, out, shape, rank);
}
#define rad_weight_encoding test_weight_encoding
#include "../gemma4_exl3.cpp"
#undef rad_weight_encoding

#include <cassert>
#include <cstdio>
#include <cstring>
#include <set>
#include <string>
#include <vector>

namespace {

/* Gemma 4 31B's text geometry cut to twelve layers: global layers at (l + 1) % 6 == 0 (5 and 11), ten sliding. */
const char* k_keys[] = {
    "sliding_window", "global_head_dim", "num_global_key_value_heads",
    "rope_parameters.sliding_attention.rope_theta", "rope_parameters.full_attention.rope_theta",
    "rope_parameters.full_attention.partial_rotary_factor", "num_kv_shared_layers",
    "final_logit_softcapping", "full_attention_interval", "attention_k_eq_v",
};
const char* k_vals[] = { "1024", "512", "4", "10000", "1000000", "0.25", "0", "30", "6", "1" };

constexpr int64_t kEmbd = 5376, kFf = 21504, kHeads = 32, kKvS = 16, kKvG = 4, kHdS = 256, kHdG = 512;

RadModelMeta make_meta(const std::vector<const char*>& keys, const std::vector<const char*>& vals) {
    RadModelMeta m{};
    m.arch_id     = "gemma4";
    m.name        = "test-gemma4-31b-exl3";
    m.quant       = "exl3";
    m.n_layers    = 12;
    m.n_embd      = kEmbd;
    m.n_head      = kHeads;
    m.n_head_kv   = kKvS;
    m.head_dim    = kHdS;
    m.n_ff        = kFf;
    m.n_vocab     = 262144;
    m.n_ctx_train = 262144;
    m.rms_eps     = 1e-6f;
    m.rope_theta  = 1e6f;
    m.rope_scale  = 1.0f;
    m.n_kv        = (int)keys.size();
    m.kv_key      = keys.data();
    m.kv_val      = vals.data();
    return m;
}

RadModelMeta base_meta() {
    static std::vector<const char*> keys(std::begin(k_keys), std::end(k_keys));
    static std::vector<const char*> vals(std::begin(k_vals), std::end(k_vals));
    return make_meta(keys, vals);
}

/* The trunk's container weights for layers [l0, l1): attn_q / attn_k / attn_v (none on a global layer) / attn_o,
 * the stacked ffn_gate_up and ffn_down, each at the rate m (16 K, exl3i_encoding.h) and codebook mad. */
void fill_container(int l0, int l1, int m) {
    g_v3.clear();
    for (int l = l0; l < l1; ++l) {
        const bool global = (l + 1) % 6 == 0;
        const int64_t qd = kHeads * (global ? kHdG : kHdS), kvd = (global ? kKvG * kHdG : kKvS * kHdS);
        auto add = [&](const char* n, int stacked, int64_t rows, int64_t cols) {
            g_v3.push_back({ "blk." + std::to_string(l) + "." + n + ".weight", m, EXL3I_CB_MAD, stacked, rows, cols });
        };
        add("attn_q", 0, qd, kEmbd);
        add("attn_k", 0, kvd, kEmbd);
        if (!global) add("attn_v", 0, kvd, kEmbd);
        add("attn_o", 0, kEmbd, qd);
        add("ffn_gate_up", 1, 2 * kFf, kEmbd);
        add("ffn_down", 0, kEmbd, kFf);
    }
}

int count_prefix(const RadBuilder& b, const char* prefix) {
    int n = 0;
    for (const auto& op : b.ops)
        if (op.op.rfind(prefix, 0) == 0) ++n;
    return n;
}

std::string param_s(const RecOp& op, const char* key) {
    for (const auto& p : op.p)
        if (p.key == key) return p.sval;
    return "";
}

void test_container_declares_exl3i_ops() {
    printf("[TEST] every trunk linear of an EXL3-V3 container is an exl3i_dense op, fed by the junctions...\n");
    fill_container(0, 12, 40);   /* K2.5 */
    RadBuilder b;
    RadModelMeta meta = base_meta();
    RadBuildCtx ctx = build_ctx();
    assert(gemma4_exl3::declare(&b, &meta, &ctx) == RAD_OK);

    /* 10 sliding x 6 (q, k, v, o, gate_up, down) + 2 global x 5 (no v) */
    assert(count_op(b, "exl3i_dense") == 70);
    assert(count_op(b, "gemm_nt") == 0);
    assert(count_op(b, "exl3_dense") == 0);
    /* nothing quantises an activation for an exl3 linear: they read bf16. The residual junctions fuse
     * the norms: the entry, then attention -> feed-forward in 12 layers and feed-forward -> attention in 11,
     * each writing the bf16 norm row (out_bf16) the next block's linears read. */
    assert(count_prefix(b, "quant_act") == 0);
    assert(count_op(b, "rmsnorm_quant_i8g") == 24);
    assert(count_op(b, "rmsnorm_quant_i8") == 0);
    assert(count_prefix(b, "ar_rmsnorm_quant") == 0);
    assert(count_prefix(b, "gelu_mul_quant") == 0);
    assert(count_op(b, "gelu_mul") == 12);
    assert(count_op(b, "logits_gemm") == 1);   /* the head stays stock */

    std::set<std::string> seen;
    for (const auto& op : b.ops) {
        if (op.op != "exl3i_dense") continue;
        assert(param_s(op, "act") == "f16");   /* no exl3.act.* key: f16 */
        for (const auto& p : op.p) assert(p.key != "aq_planes" || p.ival == 0);
        const auto& rec = b.weights[op.w[0] - 1];
        seen.insert(rec.name);
        const V3Weight* w = nullptr;
        for (const auto& v : g_v3) if (rec.name == v.name + ".record") w = &v;
        assert(w);
        long long N = 0, K = 0;
        for (const auto& p : op.p) { if (p.key == "N") N = p.ival; if (p.key == "K") K = p.ival; }
        assert(N == w->rows && K == w->cols && N % 128 == 0 && K % 128 == 0);
        assert(op.w.size() == (size_t)(w->stacked ? 4 : 3));
        char want[16];
        assert(param_s(op, "rate") == exl3i_rate_str(w->m, want));
        assert(param_s(op, "codebook") == "mad");
    }
    assert(seen.size() == 70);
    printf("  -> OK (70 exl3i_dense ops, record planes of the 70 container weights)\n");
}

void test_tp_above_one_is_refused() {
    printf("[TEST] tensor parallelism above 1 over exl3i weights is refused...\n");
    fill_container(0, 12, 40);
    for (int world : { 2, 4 }) {
        RadBuilder b;
        RadModelMeta meta = base_meta();
        RadBuildCtx ctx = build_ctx(0, world);
        assert(gemma4_exl3::declare(&b, &meta, &ctx) != RAD_OK);
    }
    printf("  -> OK\n");
}

void test_act_modes_reach_the_op() {
    printf("[TEST] exl3.act.* keys reach the op as act...\n");
    fill_container(0, 12, 40);
    std::vector<const char*> keys(std::begin(k_keys), std::end(k_keys));
    std::vector<const char*> vals(std::begin(k_vals), std::end(k_vals));
    keys.push_back("exl3.act.blk.0.attn_q.weight");   vals.push_back("a8g128");
    keys.push_back("exl3.act.blk.3.ffn_down.weight"); vals.push_back("a8t");
    RadBuilder b;
    RadModelMeta meta = make_meta(keys, vals);
    RadBuildCtx ctx = build_ctx();
    assert(gemma4_exl3::declare(&b, &meta, &ctx) == RAD_OK);
    int a8g = 0, a8t = 0, f16 = 0;
    for (const auto& op : b.ops) {
        if (op.op != "exl3i_dense") continue;
        const std::string act = param_s(op, "act");
        const std::string rec = b.weights[op.w[0] - 1].name;
        if (act == "a8g128") { ++a8g; assert(rec == "blk.0.attn_q.weight.record"); }
        else if (act == "a8t") { ++a8t; assert(rec == "blk.3.ffn_down.weight.record"); }
        else ++f16;
    }
    assert(a8g == 1 && a8t == 1 && f16 == 68);

    /* a value that is not a mode refuses the declaration */
    keys.push_back("exl3.act.blk.1.attn_o.weight"); vals.push_back("a7x");
    RadBuilder b2;
    RadModelMeta meta2 = make_meta(keys, vals);
    assert(gemma4_exl3::declare(&b2, &meta2, &ctx) != RAD_OK);
    printf("  -> OK\n");
}

/* One step over every shape: the declared ops are issued, the lint (operand order, buffer liveness) is clean. */
void run_step(const RadBuilder& b, RadBatch batch, int want_exl3i) {
    RadCtx c; c.b = const_cast<RadBuilder*>(&b); c.rank = 0; c.world = 1; c.batch = &batch;
    gemma4_exl3::step(&c, &batch);
    assert(c.step_fail.empty());
    assert(report_lint(lint_step(b, { &c })) == 0);
    int n = 0;
    for (const std::string& o : issued_ops(b, c)) if (o == "exl3i_dense") ++n;
    assert(n == want_exl3i);
}

void test_step_issues_the_exl3_ops() {
    printf("[TEST] a step issues the exl3i_dense ops in the layers' order...\n");
    fill_container(0, 12, 40);
    RadBuilder b;
    RadModelMeta meta = base_meta();
    RadBuildCtx ctx = build_ctx();
    assert(gemma4_exl3::declare(&b, &meta, &ctx) == RAD_OK);
    run_step(b, prefill_batch(), 70);
    run_step(b, decode_batch(), 70);
    /* the junctions are issued, and nothing of the chains they replace: no add into the residual
     * stream and no layer scalar between blocks */
    for (RadBatch batch : { prefill_batch(), decode_batch() }) {
        RadCtx c; c.b = &b; c.rank = 0; c.world = 1; c.batch = &batch;
        gemma4_exl3::step(&c, &batch);
        int junc = 0, add = 0, scale = 0;
        for (const std::string& o : issued_ops(b, c)) {
            junc  += o == "rmsnorm_quant_i8g";
            add   += o == "add";
            scale += o == "scale";
        }
        assert(junc == 24);
        assert(add == 1 && scale == 1);   /* the last layer closes on its own: one add, one scalar */
    }
    printf("  -> OK (prefill and decode steps, 24 junctions)\n");
}

void test_mixed_container() {
    printf("[TEST] a container with exl3i in layer 0 only: the other layers stay plain bf16...\n");
    fill_container(0, 1, 40);
    RadBuilder b;
    RadModelMeta meta = base_meta();
    RadBuildCtx ctx = build_ctx();
    assert(gemma4_exl3::declare(&b, &meta, &ctx) == RAD_OK);
    assert(count_op(b, "exl3i_dense") == 6);
    assert(count_op(b, "gemm_nt") == 64);
    /* a bf16 linear reads neither a pair nor a junction's row: no junction anywhere, every block
     * keeps its own norm, post-norm and add */
    assert(count_prefix(b, "rmsnorm_quant") == 0);
    run_step(b, prefill_batch(), 6);
    printf("  -> OK (6 exl3i_dense, 64 gemm_nt, no junction)\n");
}

} /* namespace */

int main() {
    test_container_declares_exl3i_ops();
    test_tp_above_one_is_refused();
    test_act_modes_reach_the_op();
    test_step_issues_the_exl3_ops();
    test_mixed_container();
    printf("ALL TESTS PASSED.\n");
    return 0;
}
