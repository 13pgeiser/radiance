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

/* AQ (exl3i_abi.h version 3): every trunk weight exl3i a8g128 mul1i8 (layer 1's gate_up mul1, which AQ does not serve).
 * Declared: one exl3i_actq a producer site (GDN norm -> qkv / z with h; attention norm -> qg / k / v; gate mul -> o; MLP
 * norm -> gate_up; silu_mul -> down), each consumer's aq_plane / aq_planes, the shared buffer once at the widest row.
 * A step of 16 rows issues as before; one of 1024 rows issues the sites in place of their producers and the consumers
 * with the aq operand. The step lint is clean over both. QWEN35_EXL3_AQ=0 declares none. */
void test_aq() {
    printf("[TEST] Checking AQ: producer sites, consumers' planes, steps at 16 and 1024 rows...\n");
    static std::vector<V3Weight> v3;
    static std::vector<std::string> names, keys_s;
    static std::vector<const char*> keys, vals;
    v3.clear(); names.clear(); keys_s.clear(); keys.clear(); vals.clear();
    names.reserve(64);
    auto add = [&](const char* fmt, int l) {
        char nm[96];
        std::snprintf(nm, sizeof nm, fmt, l);
        names.push_back(nm);
        keys_s.push_back(std::string("exl3.act.") + nm);
    };
    struct Sh { const char* fmt; int64_t rows, cols; int stacked; };
    const Sh gdn[] = { { "blk.%d.ssm_qkv.weight", 10240, 5120, 0 }, { "blk.%d.ssm_z.weight", 6144, 5120, 0 },
                       { "blk.%d.ssm_out.weight", 5120, 6144, 0 } };
    const Sh att[] = { { "blk.%d.attn_qg.weight", 12288, 5120, 0 }, { "blk.%d.attn_k.weight", 1024, 5120, 0 },
                       { "blk.%d.attn_v.weight", 1024, 5120, 0 }, { "blk.%d.attn_output.weight", 5120, 6144, 0 } };
    const Sh mlp[] = { { "blk.%d.ffn_gate_up.weight", 34816, 5120, 1 }, { "blk.%d.ffn_down.weight", 5120, 17408, 0 } };
    std::vector<std::pair<const Sh*, int>> all;
    for (int l = 0; l < 4; ++l) {
        if (l == 3) for (const Sh& x : att) all.push_back({ &x, l });
        else for (const Sh& x : gdn) all.push_back({ &x, l });
        for (const Sh& x : mlp) all.push_back({ &x, l });
    }
    for (auto& e : all) add(e.first->fmt, e.second);
    for (size_t i = 0; i < all.size(); ++i) {
        const Sh& x = *all[i].first;
        const bool mul1 = all[i].second == 1 && x.stacked;   /* layer 1's gate_up: codebook mul1 */
        v3.push_back({ names[i].c_str(), 64, mul1 ? EXL3I_CB_MUL1 : EXL3I_CB_MUL1I8, x.stacked, x.rows, x.cols });
        keys.push_back(keys_s[i].c_str());
        vals.push_back("a8g128");
    }
    V3_WEIGHTS = v3.data(); N_V3 = (int)v3.size();
    RadModelMeta m = make_qwen35_meta(4);
    m.n_kv = (int)keys.size(); m.kv_key = keys.data(); m.kv_val = vals.data();
    RadEncoding enc4{};
    exl3_encoding_make(4, EXL3_CB_MUL1, 0, &enc4);
    RadBuildCtx ctx = make_ctx(0, 1, 4096, 262144);
    RadBuilder b{};
    b.encs.push_back({"", enc4});
    assert(qwen35_exl3::declare(&b, &m, &ctx) == RAD_OK);

    auto pint = [](const RecOp& op, const char* k, long long dflt) {
        for (const auto& p : op.p) if (p.key == k) return (long long)p.ival;
        return dflt;
    };
    auto pstr = [](const RecOp& op, const char* k) {
        for (const auto& p : op.p) if (p.key == k) return p.sval;
        return std::string();
    };
    /* the sites: 3 GDN layers x (norm, silu_mul) + layers 0 and 2's gate_up norm, layer 3: norm, mul, gate_up norm, silu */
    int n_site = 0, n_rms = 0, n_silu = 0, n_mul = 0;
    for (const auto& op : b.ops) {
        if (op.op != EXL3I_OP_ACTQ) continue;
        ++n_site;
        const std::string pre = pstr(op, "pre");
        const long long pl = pint(op, "planes", 0);
        assert(op.w.size() == (size_t)(pre == "rmsnorm" ? 5 : 4));
        if (pre == "rmsnorm") { ++n_rms; assert(pl == 2 || pl == 3); assert(pint(op, "K", 0) == 5120); }
        else if (pre == "silu_mul") { ++n_silu; assert(pl == 1 && pint(op, "K", 0) == 17408); }
        else if (pre == "mul") { ++n_mul; assert(pl == 1 && pint(op, "K", 0) == 6144); }
        else assert(0);
        for (size_t i = (size_t)pl; i < 4; ++i) assert(op.w[i] == op.w[0]);   /* s0 stands in for the absent planes */
    }
    assert(n_rms == 3 + 1 + 2 + 1 && n_silu == 4 && n_mul == 1 && n_site == 12);
    /* the consumers' planes */
    int n_aq = 0, n_plain = 0;
    for (const auto& op : b.ops) {
        if (op.op != qwen35_exl3::kExl3iDenseOp) continue;
        const std::string w = b.weights[op.w[0] - 1].name;
        const long long p0 = pint(op, "aq_plane", -1), np = pint(op, "aq_planes", 0);
        if (np == 0) { ++n_plain; continue; }
        ++n_aq;
        if (w.find("attn_qg") != std::string::npos) assert(p0 == 0 && np == 3);
        else if (w.find("attn_k.") != std::string::npos) assert(p0 == 1 && np == 3);
        else if (w.find("attn_v.") != std::string::npos) assert(p0 == 2 && np == 3);
        else if (w.find("ssm_qkv") != std::string::npos) assert(p0 == 0 && np == 2);
        else if (w.find("ssm_z") != std::string::npos) assert(p0 == 1 && np == 2);
        else if (w.find("gate_up") != std::string::npos) assert(p0 == 0 && np == 2 && w.find("blk.1.") == std::string::npos);
        else assert(p0 == 0 && np == 1);   /* down, o */
    }
    assert(n_aq == 3 * 2 + 4 + 3 + 4 && n_plain == 3 + 1);   /* ssm_out x 3 and layer 1's gate_up */
    int n_aqbuf = 0;
    for (const auto& bf : b.bufs)
        if (bf.name == "aq") {
            ++n_aqbuf;
            assert(bf.d.dtype == RAD_U8 && bf.d.shape[0] == 4096 && bf.d.shape[1] == exl3i_aq_row_bytes(17408, 1));
        }
    assert(n_aqbuf == 1);

    auto run = [&](int64_t T, RadCtx& c) {
        static std::vector<int32_t> toks;
        toks.assign((size_t)T, 0);
        static int32_t out1[1] = { 0 };
        static int32_t cu[3];
        cu[0] = 0; cu[1] = (int32_t)T; cu[2] = (int32_t)T;
        c.rank = 0;
        RadBatch batch{};
        batch.n_tok = T; batch.n_seq = 1; batch.n_out = 1;
        batch.token_ids = toks.data(); batch.out_ids = out1; batch.cu_seqlens = cu;
        qwen35_exl3::step(&c, &batch);
    };
    auto count = [&](const RadCtx& c, const char* opn, int* with_aq) {
        int n = 0;
        if (with_aq) *with_aq = 0;
        for (const auto& is : c.issues) {
            const auto* d = b.op_of(is.op);
            if (!d || d->op != opn) continue;
            ++n;
            if (with_aq && is.opd.size() > 6 && is.opd[6].kind == RAD_OPK_BUF) ++*with_aq;
        }
        return n;
    };
    {
        RadCtx c{};
        run(16, c);
        int wa = 0;
        assert(count(c, EXL3I_OP_ACTQ, nullptr) == 0);
        assert(count(c, qwen35_exl3::kExl3iDenseOp, &wa) == 21 && wa == 0);
        assert(count(c, "silu_mul", nullptr) == 4);
        const auto lint = lint_step(b, { &c });
        assert(report_lint(lint) == 0);
        printf("  -> OK (16 rows: no exl3i_actq, 21 exl3i_dense without aq, lint clean)\n");
    }
    {
        RadCtx c{};
        run(1024, c);
        int wa = 0;
        assert(count(c, EXL3I_OP_ACTQ, nullptr) == 12);
        assert(count(c, qwen35_exl3::kExl3iDenseOp, &wa) == 21 && wa == 17);
        assert(count(c, "silu_mul", nullptr) == 0 && count(c, "mul", nullptr) == 0);
        const int n_norm = count(c, "rmsnorm", nullptr);
        RadCtx c16{};
        run(16, c16);
        assert(n_norm == count(c16, "rmsnorm", nullptr) - 7);   /* layer 1's gate_up norm stays */
        const auto lint = lint_step(b, { &c });
        assert(report_lint(lint) == 0);
        printf("  -> OK (1024 rows: 12 exl3i_actq in place of 7 norms, 4 silu_mul, 1 mul; 17 of 21 exl3i_dense on aq; lint "
               "clean)\n");
    }
    {
        setenv("QWEN35_EXL3_AQ", "0", 1);
        RadBuilder b0{};
        b0.encs.push_back({"", enc4});
        assert(qwen35_exl3::declare(&b0, &m, &ctx) == RAD_OK);
        unsetenv("QWEN35_EXL3_AQ");
        for (const auto& op : b0.ops) assert(op.op != EXL3I_OP_ACTQ && pint(op, "aq_planes", 0) == 0);
        for (const auto& bf : b0.bufs) assert(bf.name != "aq");
        printf("  -> OK (QWEN35_EXL3_AQ=0: no site, no aq buffer)\n");
    }
    {
        RadBuilder b1{};
        b1.encs.push_back({"", enc4});
        b1.undeclared.insert(EXL3I_OP_ACTQ);   /* an exl3i from before version 3 */
        assert(qwen35_exl3::declare(&b1, &m, &ctx) == RAD_OK);
        for (const auto& op : b1.ops) assert(op.op != EXL3I_OP_ACTQ && pint(op, "aq_planes", 0) == 0);
        printf("  -> OK (no exl3i_actq in the vocabulary: the producers as before)\n");
    }
    V3_WEIGHTS = nullptr; N_V3 = 0;
}

int main() {
    test_64_layers_declare_and_blocks();
    test_step_execution_and_ordering();
    test_act_modes();
    test_exl3i();
    test_aq();
    printf("ALL TESTS PASSED.\n");
    return 0;
}
