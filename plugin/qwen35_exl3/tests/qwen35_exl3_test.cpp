/* qwen35_exl3_test.cpp -- Integration test proving EXL3 linears,
 * TP2 alignment, Radiance block code structure (GDN, AttnGated, MLP),
 * and step execution.
 */

#define RAD_ARCH_NO_EXPORTS 1
#undef NDEBUG   /* the checks below are assert()s: keep them in a Release build (CMAKE_BUILD_TYPE=Release sets NDEBUG) */

#include "arch_fakes.h"
#include "exl3i_encoding.h"

/* The fakes' rad_weight_encoding answers an encoding by name but no checkpoint shape, and declare reads the GDN's
 * plain a/b extents from it (48 rows of n_embd at 27B): the plugin's calls go through this wrapper, which answers
 * a/b as plain bf16 [48, 5120] and everything else as the fakes do. */
/* A mixed container (test_exl3i): these weights answer exl3i encodings, every other the fakes' exl3 one. */
struct V3Weight { const char* name; int m, cb, stacked; int64_t rows, cols; };
static const V3Weight* V3_WEIGHTS = nullptr;
static int N_V3 = 0;
static int test_weight_encoding(RadBuilder* b, const char* source, RadEncoding* out, int64_t* shape, uint32_t* rank) {
    for (int i = 0; source && i < N_V3; ++i)
        if (!std::strcmp(source, V3_WEIGHTS[i].name))
            return exl3i_encoding_make(V3_WEIGHTS[i].m, V3_WEIGHTS[i].cb, V3_WEIGHTS[i].stacked, V3_WEIGHTS[i].rows,
                                       V3_WEIGHTS[i].cols, out);
    if (source && (std::strstr(source, ".ssm_a.") || std::strstr(source, ".ssm_b."))) {
        *out = rad_enc_plain(RAD_BF16);
        if (shape) { shape[0] = 48; shape[1] = 5120; }
        if (rank) *rank = 2;
        return RAD_OK;
    }
    return rad_weight_encoding(b, source, out, shape, rank);
}
#define rad_weight_encoding test_weight_encoding
#include "../qwen35_exl3.cpp"
#undef rad_weight_encoding

#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

RadModelMeta make_qwen35_meta(int64_t n_layers = 64) {
    RadModelMeta m{};
    m.arch_id = "qwen35";
    m.name = "test-qwen35-27b";
    m.quant = "exl3";
    m.n_layers = n_layers;
    m.n_embd = 5120;
    m.n_ff = 17408;
    m.n_head = 24;
    m.n_head_kv = 4;
    m.head_dim = 256;
    m.n_vocab = 248320;
    m.rms_eps = 1e-6f;
    m.rope_theta = 1e7f;
    m.rope_scale = 1.0f;
    return m;
}

RadBuildCtx make_ctx(int rank = 0, int world = 2, int64_t max_tok = 128, int64_t max_ctx = 262144) {
    RadBuildCtx c{};
    c.rank = rank;
    c.world_size = world;
    c.max_tok = max_tok;
    c.max_seqs = 1;
    c.max_ctx = max_ctx;
    return c;
}

void test_64_layers_declare_and_blocks() {
    printf("[TEST] Checking full 64-layer declaration with derived Radiance blocks and EXL3 op...\n");
    RadBuilder b{};
    RadModelMeta m = make_qwen35_meta(64);
    RadBuildCtx ctx = make_ctx(0, 2, 128, 262144);

    /* Register synthetic EXL3 encoding for weights */
    RadEncoding enc4{};
    exl3_encoding_make(4, EXL3_CB_MUL1, 0, &enc4);
    b.encs.push_back({"", enc4});

    int res = qwen35_exl3::declare(&b, &m, &ctx);
    assert(res == RAD_OK);

    /* Verify Radiance blocks declared their intrinsic ops:
     * - GDN: gdn_conv_prep, gdn_kkt_solve, gdn_chunk_scan, gdn_gated_rmsnorm, gdn_conv_update, gdn_recurrent_update
     * - AttnGated: attn_paged, kv_store, sigmoid, mul, rmsnorm
     * - Projections: exl3_dense
     */
    int exl3_op_count = 0;
    int gdn_prep_count = 0;
    int gdn_scan_count = 0;
    int gdn_recur_count = 0;
    int attn_paged_count = 0;
    int sigmoid_count = 0;

    for (const auto& op : b.ops) {
        if (op.op == qwen35_exl3::kExl3DenseOp) {
            exl3_op_count++;
            long long N = 0, K = 0;
            for (const auto& p : op.p) {
                if (p.key == "N") N = p.ival;
                if (p.key == "K") K = p.ival;
            }
            /* 128-alignment assertion */
            assert(N % 128 == 0);
            assert(K % 128 == 0);
        } else if (op.op == "gdn_conv_prep") {
            gdn_prep_count++;
        } else if (op.op == "gdn_chunk_scan") {
            gdn_scan_count++;
        } else if (op.op == "gdn_recurrent_update") {
            gdn_recur_count++;
        } else if (op.op == "attn_paged") {
            attn_paged_count++;
        } else if (op.op == "sigmoid") {
            sigmoid_count++;
        }
    }

    /* 48 GDN layers and 16 Full Attn layers */
    assert(gdn_prep_count == 48);
    assert(gdn_scan_count == 48);
    assert(gdn_recur_count == 48);
    assert(attn_paged_count == 16);
    assert(sigmoid_count == 16);

    /*
     * Projections declared via exl3_dense:
     * - 16 Attn layers * 4 linears (qg, k, v, o) = 64
     * - 48 GDN layers * 3 linears (in, z, out) = 144
     * - 64 MLP layers * 2 linears (gate_up stacked, down) = 128
     * - 1 LM Head linear = 1
     * Total = 64 + 144 + 128 + 1 = 337 exl3_dense ops (the model's 337 linears).
     */
    if (exl3_op_count != 337) fprintf(stderr, "exl3_dense ops: %d\n", exl3_op_count);
    assert(exl3_op_count == 337);
    printf("  -> OK (Verified 48 GDN blocks with conv/recurrence, 16 AttnGated blocks with RoPE/sigmoid, 337 %s ops)\n",
           qwen35_exl3::kExl3DenseOp);
}

void test_step_execution_and_ordering() {
    printf("[TEST] Checking step execution across GDN and AttnGated blocks...\n");
    RadBuilder b{};
    RadModelMeta m = make_qwen35_meta(4);
    RadBuildCtx ctx = make_ctx(0, 2, 128, 262144);

    RadEncoding enc4{};
    exl3_encoding_make(4, EXL3_CB_MUL1, 0, &enc4);
    b.encs.push_back({"", enc4});

    int res = qwen35_exl3::declare(&b, &m, &ctx);
    assert(res == RAD_OK);

    RadCtx c{};
    c.rank = 0;
    int32_t fake_toks[16] = {0};
    int32_t fake_out[1] = {0};
    int32_t fake_cu[3] = {0, 16, 16};
    RadBatch batch{};
    batch.n_tok = 16;
    batch.n_seq = 1;
    batch.n_out = 1;
    batch.token_ids = fake_toks;
    batch.out_ids = fake_out;
    batch.cu_seqlens = fake_cu;

    qwen35_exl3::step(&c, &batch);
    assert(c.issues.size() > 0);

    /* Verify op issues: GDN chunk scan & recurrent update, attn_paged, and exl3_dense */
    bool saw_gdn = false;
    bool saw_attn = false;
    bool saw_exl3 = false;

    for (const auto& issue : c.issues) {
        const auto* op_desc = b.op_of(issue.op);
        if (!op_desc) continue;
        if (op_desc->op == "gdn_chunk_scan" || op_desc->op == "gdn_conv_prep") saw_gdn = true;
        if (op_desc->op == "attn_paged") saw_attn = true;
        if (op_desc->op == qwen35_exl3::kExl3DenseOp) saw_exl3 = true;
    }
    assert(saw_gdn);
    assert(saw_attn);
    assert(saw_exl3);
    printf("  -> OK (Verified execution of block ops and %s projections in step)\n", qwen35_exl3::kExl3DenseOp);
}

} /* namespace */

/* The weights' activation modes: exl3.act.<weight> metadata keys reach the op as "act" (f16 where absent), and a
 * value that is not a mode refuses the declaration, as does a shared-input group (ssm qkv / z here) given two modes. */
void test_act_modes() {
    printf("[TEST] Checking per-weight activation modes (exl3.act.* metadata -> op parameter act)...\n");
    RadModelMeta m = make_qwen35_meta(4);
    const char* keys[] = { "exl3.act.blk.3.ffn_down.weight", "exl3.act.blk.0.ssm_qkv.weight", "exl3.act.blk.0.ssm_z.weight" };
    const char* vals[] = { "a8g128", "a8t", "a8t" };
    m.n_kv = 3; m.kv_key = keys; m.kv_val = vals;
    RadBuildCtx ctx = make_ctx(0, 1, 128, 262144);
    RadEncoding enc4{};
    exl3_encoding_make(4, EXL3_CB_MUL1, 0, &enc4);
    {
        RadBuilder b{};
        b.encs.push_back({"", enc4});
        assert(qwen35_exl3::declare(&b, &m, &ctx) == RAD_OK);
        int n = 0, n_a8g = 0, n_a8t = 0, n_f16 = 0;
        for (const auto& op : b.ops) {
            if (op.op != qwen35_exl3::kExl3DenseOp) continue;
            ++n;
            std::string act;
            for (const auto& p : op.p) if (p.key == "act") act = p.sval;
            const std::string w = b.weights[op.w[0] - 1].name;   /* the codes plane: "<weight>.codes" */
            if (w == "blk.3.ffn_down.weight.codes") { assert(act == "a8g128"); ++n_a8g; }
            else if (w == "blk.0.ssm_qkv.weight.codes" || w == "blk.0.ssm_z.weight.codes") { assert(act == "a8t"); ++n_a8t; }
            else { assert(act == "f16"); ++n_f16; }
        }
        assert(n_a8g == 1 && n_a8t == 2 && n_f16 == n - 3);
        printf("  -> OK (%d exl3_dense ops: 1 a8g128, 2 a8t, %d f16)\n", n, n_f16);
    }
    {
        const char* mixed[] = { "a8g128", "a8t", "a4g64" };   /* ssm qkv a8t, ssm z a4g64: one group, two modes */
        m.kv_val = mixed;
        RadBuilder b{};
        b.encs.push_back({"", enc4});
        assert(qwen35_exl3::declare(&b, &m, &ctx) != RAD_OK);
        printf("  -> OK (a shared-input group with two modes refused)\n");
    }
    {
        const char* bad[] = { "a8g100", "a8t", "a8t" };
        m.kv_val = bad;
        RadBuilder b{};
        b.encs.push_back({"", enc4});
        assert(qwen35_exl3::declare(&b, &m, &ctx) != RAD_OK);
        printf("  -> OK (a8g100 refused)\n");
    }
}

/* EXL3-V3 weights beside exl3 ones: an exl3i weight declares its record plane (u32 [rows/16, (cols/16) m/2], a stacked
 * weight's row parts in 16-row groups) and an exl3i_dense op with rate / codebook / act and no dtype; every other weight
 * stays on exl3_dense; a tensor-parallel split of an exl3i weight is refused. */
void test_exl3i() {
    printf("[TEST] Checking exl3i (EXL3-V3) weights beside exl3 ones...\n");
    static const V3Weight v3[] = {
        { "blk.0.ffn_down.weight", 40, EXL3I_CB_MUL1I8, 0, 5120, 17408 },          /* K2.5 */
        { "blk.0.ffn_gate_up.weight", 36, EXL3I_CB_MUL1I8, 1, 34816, 5120 },      /* K2.25, stacked */
        { "blk.3.attn_qg.weight", 8, EXL3I_CB_MUL1I8, 0, 12288, 5120 },          /* K0.5 */
        { "blk.1.ssm_out.weight", 100, EXL3I_CB_MUL1, 0, 5120, 6144 },           /* K6.25, plain mul1 */
    };
    V3_WEIGHTS = v3; N_V3 = 4;
    RadModelMeta m = make_qwen35_meta(4);
    RadEncoding enc4{};
    exl3_encoding_make(4, EXL3_CB_MUL1, 0, &enc4);
    {
        RadBuildCtx ctx = make_ctx(0, 1, 128, 262144);
        RadBuilder b{};
        b.encs.push_back({"", enc4});
        assert(qwen35_exl3::declare(&b, &m, &ctx) == RAD_OK);
        int n3 = 0, ni = 0, seen = 0;
        for (const auto& op : b.ops) {
            if (op.op == qwen35_exl3::kExl3DenseOp) { ++n3; continue; }
            if (op.op != qwen35_exl3::kExl3iDenseOp) continue;
            ++ni;
            std::string rate, cb, act;
            bool dtype = false;
            for (const auto& p : op.p) {
                if (p.key == "rate") rate = p.sval;
                if (p.key == "codebook") cb = p.sval;
                if (p.key == "act") act = p.sval;
                if (p.key == "dtype") dtype = true;
            }
            assert(!dtype && act == "f16");
            const auto& rec = b.weights[op.w[0] - 1];
            for (int i = 0; i < 4; ++i) {
                if (rec.name != std::string(v3[i].name) + ".record") continue;
                ++seen;
                char want[16];
                assert(rate == exl3i_rate_str(v3[i].m, want) && cb == exl3i_codebook_name(v3[i].cb));
                assert(rec.d.dtype == RAD_U32 && rec.d.rank == 2 && rec.d.shape[0] == v3[i].rows / 16 &&
                       rec.d.shape[1] == exl3i_row_words(v3[i].cols, v3[i].m));
                assert(rec.d.planes && !std::strcmp(rec.d.planes, "record"));
                for (int j = 0; j < (int)rec.d.n_row_parts; ++j) assert(rec.d.row_parts[j] * 16 == m.n_ff);
                assert(op.w.size() == (size_t)(v3[i].stacked ? 4 : 3));
            }
        }
        assert(ni == 4 && seen == 4);
        printf("  -> OK (4 exl3i_dense ops with rate / codebook and their record planes, %d exl3_dense ops)\n", n3);
    }
    {
        RadBuildCtx ctx = make_ctx(0, 2, 128, 262144);
        RadBuilder b{};
        b.encs.push_back({"", enc4});
        assert(qwen35_exl3::declare(&b, &m, &ctx) != RAD_OK);
        printf("  -> OK (TP2 over exl3i weights refused)\n");
    }
    V3_WEIGHTS = nullptr; N_V3 = 0;
}

int main() {
    test_64_layers_declare_and_blocks();
    test_step_execution_and_ordering();
    test_act_modes();
    test_exl3i();
    printf("ALL TESTS PASSED.\n");
    return 0;
}
