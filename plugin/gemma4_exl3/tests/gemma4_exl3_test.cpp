/* gemma4_exl3_test.cpp -- the declared graph of the gemma4_exl3 architecture plugin, with the fakes of
 * tests/arch_fakes.h (no GPU, no model file): an EXL3-V3 container's trunk linears become exl3i_dense ops,
 * the residual junctions write the bf16 norm row they read, at tensor parallelism 2 and 4 each rank declares its
 * share (a KV head shared by some ranks is refused), a step
 * issues them, and two engines in one process keep
 * their own g_model slots.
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

/* A model's text geometry: Gemma 4 31B (the constants above) and Gemma 4 12B, whose global layers have one KV head. */
struct Geo { int64_t embd, ff, heads, kv_s, hd_s, hd_g; };
constexpr Geo k31{ kEmbd, kFf, kHeads, kKvS, kHdS, kHdG };
constexpr Geo k12{ 3840, 15360, 16, 8, 256, 512 };

RadModelMeta make_meta(const std::vector<const char*>& keys, const std::vector<const char*>& vals,
                       const Geo& geo = k31) {
    RadModelMeta m{};
    m.arch_id     = "gemma4";
    m.name        = "test-gemma4-exl3";
    m.quant       = "exl3";
    m.n_layers    = 12;
    m.n_embd      = geo.embd;
    m.n_head      = geo.heads;
    m.n_head_kv   = geo.kv_s;
    m.head_dim    = geo.hd_s;
    m.n_ff        = geo.ff;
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
void fill_container(int l0, int l1, int m, int64_t kv_g = kKvG, const Geo& geo = k31) {
    g_v3.clear();
    for (int l = l0; l < l1; ++l) {
        const bool global = (l + 1) % 6 == 0;
        const int64_t qd = geo.heads * (global ? geo.hd_g : geo.hd_s);
        const int64_t kvd = global ? kv_g * geo.hd_g : geo.kv_s * geo.hd_s;
        auto add = [&](const char* n, int stacked, int64_t rows, int64_t cols) {
            g_v3.push_back({ "blk." + std::to_string(l) + "." + n + ".weight", m, EXL3I_CB_MAD, stacked, rows, cols });
        };
        add("attn_q", 0, qd, geo.embd);
        add("attn_k", 0, kvd, geo.embd);
        if (!global) add("attn_v", 0, kvd, geo.embd);
        add("attn_o", 0, geo.embd, qd);
        add("ffn_gate_up", 1, 2 * geo.ff, geo.embd);
        add("ffn_down", 0, geo.embd, geo.ff);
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

/* Tensor parallelism 2 and 4 over an EXL3-V3 container: every trunk linear is still one exl3i_dense op a rank,
 * declared at this rank's extents (exl3_dense_op.h: the loader cuts each plane). q, k, v and the stacked ffn_gate_up
 * split their rows, attn_o and ffn_down their columns. A row split cuts the record by 16-row groups and svh with it
 * (gate_up's record and svh with their two parts) and reads suh whole; a column split cuts the record's K and suh and
 * reads svh whole. */
void test_tp_two_and_four_declare_each_rank_s_share() {
    printf("[TEST] at tensor parallelism 2 and 4 each rank declares its share of every exl3i weight...\n");
    fill_container(0, 12, 40);
    for (int world : { 2, 4 }) {
        for (int rank : { 0, world - 1 }) {
            RadBuilder b;
            RadModelMeta meta = base_meta();
            RadBuildCtx ctx = build_ctx(rank, world);
            assert(gemma4_exl3::declare(&b, &meta, &ctx) == RAD_OK);
            assert(count_op(b, "exl3i_dense") == 70);
            int n_row = 0, n_col = 0;
            for (const auto& op : b.ops) {
                if (op.op != "exl3i_dense") continue;
                const auto& rec = b.weights[op.w[0] - 1];
                const V3Weight* w = nullptr;
                for (const auto& v : g_v3) if (rec.name == v.name + ".record") w = &v;
                assert(w);
                long long N = 0, K = 0;
                for (const auto& p : op.p) {
                    if (p.key == "N") N = p.ival;
                    if (p.key == "K") K = p.ival;
                }
                const bool by_cols = rec.d.shard == RAD_SHARD_COL;
                assert(by_cols || rec.d.shard == RAD_SHARD_ROW);
                const bool o_or_down = w->name.find(".attn_o.") != std::string::npos ||
                                       w->name.find(".ffn_down.") != std::string::npos;
                assert(by_cols == o_or_down);
                assert(by_cols ? (N == w->rows && K * world == w->cols) : (N * world == w->rows && K == w->cols));
                assert(rec.d.shape[0] == N / 16 && rec.d.shape[1] == exl3i_row_words(K, w->m));
                assert(rec.d.n_row_parts == (w->stacked ? 2 : 0));
                if (w->stacked) assert(rec.d.row_parts[0] == kFf / world / 16);
                const auto& suh = b.weights[op.w[1] - 1];
                const auto& svh = b.weights[op.w[2] - 1];
                assert(svh.d.shard == (by_cols ? RAD_SHARD_NONE : RAD_SHARD_ROW));
                assert(suh.d.shard == (by_cols ? RAD_SHARD_COL : RAD_SHARD_NONE));
                if (w->stacked) assert(svh.d.n_row_parts == 2 && svh.d.row_parts[0] == kFf / world);
                if (by_cols) ++n_col; else ++n_row;
            }
            /* 12 layers: o and down by columns (24); q, k, v (no v on the 2 global layers) and gate_up by rows (46) */
            assert(n_col == 24 && n_row == 46);
        }
    }
    printf("  -> OK (TP2 and TP4, first and last rank: 70 exl3i_dense ops, 46 row shares, 24 column shares)\n");
}

/* A KV head shared by some ranks but not all (two global KV heads at four ranks) gives a rank rows that are neither
 * the whole k weight nor an even share of it, which an exl3i record cannot be cut to: refused at declare. The same
 * container at two ranks (one head a rank, an even share) declares. */
void test_a_kv_head_shared_by_some_ranks_is_refused() {
    printf("[TEST] a KV head shared by some ranks over exl3i weights is refused, an even share is not...\n");
    fill_container(0, 12, 40, 2);
    std::vector<const char*> keys(std::begin(k_keys), std::end(k_keys));
    std::vector<const char*> vals(std::begin(k_vals), std::end(k_vals));
    vals[2] = "2";   /* num_global_key_value_heads */
    for (int world : { 2, 4 }) {
        RadBuilder b;
        RadModelMeta meta = make_meta(keys, vals);
        RadBuildCtx ctx = build_ctx(0, world);
        const int rc = gemma4_exl3::declare(&b, &meta, &ctx);
        assert(world == 2 ? rc == RAD_OK : rc != RAD_OK);
    }
    printf("  -> OK (two ranks declare, four refused)\n");
}

/* The prefill overlap (two ranks, a step past two slices) issues the junctions as row slices. An EXL3 linear reads
 * the bf16 norm row on every row, so each slice writes that row (the junction's out_bf16): without it the EXL3
 * linears of a tensor-parallel prefill read a stale row. The test fails if no slice is issued at all. */
void test_overlap_slices_write_the_bf16_row() {
    printf("[TEST] the tensor-parallel prefill overlap's junction slices write the bf16 row the exl3i linears read...\n");
    fill_container(0, 12, 40);
    RadBuilder b;
    RadModelMeta meta = base_meta();
    RadBuildCtx ctx = build_ctx(0, 2);
    ctx.max_tok = 4096;   /* past two slices of the overlap */
    assert(gemma4_exl3::declare(&b, &meta, &ctx) == RAD_OK);
    const int64_t T = 2048;
    const int32_t out[1] = { (int32_t)(T - 1) };
    RadBatch batch{};
    batch.phase = RAD_PHASE_PREFILL; batch.n_tok = T; batch.n_seq = 1; batch.max_q_len = T;
    batch.max_ctx_len = T; batch.n_out = 1; batch.out_ids = out;
    RadCtx c; c.b = &b; c.rank = 0; c.world = 2; c.batch = &batch;
    gemma4_exl3::step(&c, &batch);
    int slices = 0, without = 0;
    for (const auto& i : c.issues) {
        const RecOp* o = b.op_of(i.op);
        if (!o || o->op != "rmsnorm_quant_i8g" || i.n < 0 || i.n >= T) continue;
        ++slices;
        if (i.opd.size() < 6 || i.opd[5].kind != RAD_OPK_BUF || i.opd[5].handle == 0) ++without;
    }
    printf("  junction slices %d, without the bf16 row %d\n", slices, without);
    assert(slices > 0);
    assert(without == 0);
    printf("  -> OK\n");
}

/* Gemma 4 12B's geometry (hidden 3840, ffn 15360, 16 q heads, 8 sliding KV heads of 256, one global KV head of 512).
 * At one rank every trunk linear is an exl3i_dense op at its container's extents. At two and four ranks each rank
 * holds the one global KV head whole: its k weight serves whole on every rank (no row share), and the other linears
 * split as at 31B. */
void test_the_12b_s_one_global_kv_head_serves_whole_on_every_rank() {
    printf("[TEST] Gemma 4 12B's geometry: exl3i_dense ops at tp 1, the one global KV head whole on every rank...\n");
    fill_container(0, 12, 40, 1, k12);
    std::vector<const char*> keys(std::begin(k_keys), std::end(k_keys));
    std::vector<const char*> vals(std::begin(k_vals), std::end(k_vals));
    vals[2] = "1";   /* num_global_key_value_heads */
    for (int world : { 1, 2, 4 }) {
        for (int rank : { 0, world - 1 }) {
            RadBuilder b;
            RadModelMeta meta = make_meta(keys, vals, k12);
            RadBuildCtx ctx = build_ctx(rank, world);
            const int rc = gemma4_exl3::declare(&b, &meta, &ctx);
            printf("  tp %d rank %d: declare rc %d\n", world, rank, rc);
            assert(rc == RAD_OK);
            assert(count_op(b, "exl3i_dense") == 70);
            int whole = 0;
            for (const auto& op : b.ops) {
                if (op.op != "exl3i_dense") continue;
                const auto& rec = b.weights[op.w[0] - 1];
                const V3Weight* w = nullptr;
                for (const auto& v : g_v3) if (rec.name == v.name + ".record") w = &v;
                assert(w);
                long long N = 0, K = 0;
                for (const auto& p : op.p) {
                    if (p.key == "N") N = p.ival;
                    if (p.key == "K") K = p.ival;
                }
                assert(N % 128 == 0 && K % 128 == 0);
                if (rec.d.shard == RAD_SHARD_NONE) {
                    assert(N == w->rows && K == w->cols);
                    if (world > 1) {
                        /* only a global layer's k: 2 of the 12 layers */
                        assert(w->name.find(".attn_k.") != std::string::npos && w->rows == k12.hd_g);
                        ++whole;
                    }
                } else if (rec.d.shard == RAD_SHARD_COL) {
                    assert(N == w->rows && K * world == w->cols);
                } else {
                    assert(rec.d.shard == RAD_SHARD_ROW && N * world == w->rows && K == w->cols);
                }
            }
            assert(whole == (world > 1 ? 2 : 0));
        }
    }
    printf("  -> OK (70 exl3i_dense ops at tp 1, 2 and 4; at tp 2 and 4 the two global k weights whole)\n");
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

/* Two engines in one process (rad_arch_multi_instance): each declare writes its own slot of g_model
 * (RadBuildCtx::slot_base), and each step reads its own, so a second engine neither clobbers the first's
 * state nor serves it. Engine A holds a full EXL3-V3 container (70 exl3i ops), engine B a layer-0-only one
 * (6): one shared slot would fail the counts. The fakes' rad_slot honours slot_base (arch_fakes.h); at
 * slot_base zero, every other test, the slot stays the rank. */
void test_two_engines_in_one_process() {
    printf("[TEST] two engines in one process keep their own g_model slots...\n");
    fill_container(0, 12, 40);
    RadBuilder b0;
    RadModelMeta meta = base_meta();
    RadBuildCtx ctx0 = build_ctx();                     /* slot 0 */
    assert(gemma4_exl3::declare(&b0, &meta, &ctx0) == RAD_OK);
    assert(count_op(b0, "exl3i_dense") == 70);

    fill_container(0, 1, 40);
    RadBuilder b1;
    RadBuildCtx ctx1 = build_ctx();
    ctx1.slot_base = 1;                                 /* slot 1: the second engine's */
    assert(gemma4_exl3::declare(&b1, &meta, &ctx1) == RAD_OK);
    assert(count_op(b1, "exl3i_dense") == 6);

    for (int round = 0; round < 2; ++round) {           /* twice, in either order */
        RadBatch p0 = prefill_batch(), p1 = prefill_batch();
        RadCtx c0; c0.b = &b0; c0.rank = 0; c0.world = 1; c0.slot_base = 0; c0.batch = &p0;
        RadCtx c1; c1.b = &b1; c1.rank = 0; c1.world = 1; c1.slot_base = 1; c1.batch = &p1;
        gemma4_exl3::step(&c0, &p0);
        gemma4_exl3::step(&c1, &p1);
        assert(c0.step_fail.empty() && c1.step_fail.empty());
        assert(report_lint(lint_step(b0, { &c0 })) == 0);
        assert(report_lint(lint_step(b1, { &c1 })) == 0);
        int n0 = 0, n1 = 0;
        for (const std::string& o : issued_ops(b0, c0)) n0 += o == "exl3i_dense";
        for (const std::string& o : issued_ops(b1, c1)) n1 += o == "exl3i_dense";
        assert(n0 == 70 && n1 == 6);
    }
    printf("  -> OK (70 and 6 exl3i ops a step, from each engine's own slot, twice)\n");
}

} /* namespace */

int main() {
    test_container_declares_exl3i_ops();
    test_tp_two_and_four_declare_each_rank_s_share();
    test_a_kv_head_shared_by_some_ranks_is_refused();
    test_the_12b_s_one_global_kv_head_serves_whole_on_every_rank();
    test_overlap_slices_write_the_bf16_row();
    test_act_modes_reach_the_op();
    test_step_issues_the_exl3_ops();
    test_mixed_container();
    test_two_engines_in_one_process();
    printf("ALL TESTS PASSED.\n");
    return 0;
}
