/* qwen35_exl3_test.cpp -- Integration test proving EXL3 linears,
 * TP2 alignment, Radiance block code structure (GDN, AttnGated, MLP),
 * and step execution.
 */

#define RAD_ARCH_NO_EXPORTS 1

#include "arch_fakes.h"
#include "../qwen35_exl3.cpp"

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

void test_metadata() {
    printf("[TEST] Checking architecture plugin metadata...\n");
    assert(rad_plugin_abi_version() == RAD_ABI_VERSION);
    assert(strcmp(rad_arch_id(), "qwen35") == 0);
    assert(strcmp(rad_arch_quant(), "exl3") == 0);
    printf("  -> OK\n");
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
     * - 64 MLP layers * 3 linears (gate, up, down) = 192
     * - 1 LM Head linear = 1
     * Total = 64 + 144 + 192 + 1 = 401 exl3_dense ops.
     */
    assert(exl3_op_count == 401);
    printf("  -> OK (Verified 48 GDN blocks with conv/recurrence, 16 AttnGated blocks with RoPE/sigmoid, 401 %s ops)\n",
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

int main() {
    test_metadata();
    test_64_layers_declare_and_blocks();
    test_step_execution_and_ordering();
    printf("ALL TESTS PASSED.\n");
    return 0;
}
