/* ernie55_test.cpp -- static declare/step/schema tests for ERNIE-5.5-Flash (ernie55, IQ8R trunk). */
#define RAD_ARCH_NO_EXPORTS 1

#include "arch_fakes.h"

#include "../arch/ernie55/ernie55.cpp"

#include <dlfcn.h>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace {

RadEncoding rad_enc_iq8r() {
    RadEncoding e{};
    rad_enc_copy_str(e.scheme, "affine");
    rad_enc_copy_str(e.transform, "fwht128");
    e.n_planes = 3;
    rad_enc_copy_str(e.plane[0].role, "codes");
    e.plane[0].kind = RAD_PLANE_TILED;
    e.plane[0].dtype = RAD_I8;
    e.plane[0].block[0] = 1;
    e.plane[0].block[1] = 1;
    rad_enc_copy_str(e.plane[1].role, "scale");
    e.plane[1].kind = RAD_PLANE_TILED;
    e.plane[1].dtype = RAD_U8;
    e.plane[1].block[0] = 1;
    e.plane[1].block[1] = rad::arch::RAD_I8_GROUP_WIDE;
    rad_enc_copy_str(e.plane[2].role, "scale.1");
    e.plane[2].kind = RAD_PLANE_TILED;
    e.plane[2].dtype = RAD_BF16;
    e.plane[2].block[0] = 1;
    e.plane[2].block[1] = 0;
    return e;
}

MetaKV ernie55_meta() {
    RadModelMeta m{};
    m.n_embd = 4096;
    m.n_layers = 43;
    m.n_vocab = 201216;
    m.rms_eps = 1e-6f;
    MetaKV kv(m);
    kv.set("hc_mult", "4");
    kv.set("n_routed_experts", "512");
    kv.set("num_experts_per_tok", "10");
    kv.set("moe_latent_size", "2048");
    kv.set("first_k_dense_replace", "1");
    kv.set("index_topk", "2048");
    kv.set("sliding_window", "128");
    return kv;
}

RadBuildCtx ernie55_ctx(int rank = 0, int world = 1, int64_t max_tok = 256, int64_t max_ctx = 4096) {
    RadBuildCtx c{};
    c.rank = rank;
    c.world_size = world;
    c.max_tok = max_tok;
    c.max_seqs = 8;
    c.max_ctx = max_ctx;
    c.kv_dtype = RAD_BF16;
    return c;
}

void ernie55_encs(RadBuilder& b, bool block_fp8_trunk = false) {
    const auto trunk = block_fp8_trunk ? rad_enc_affine(RAD_F8E4M3, RAD_BF16, 128, 128) : rad_enc_iq8r();
    const auto mx = rad_enc_affine(RAD_FP4E2M1, RAD_E8M0, 1, 32);
    const auto bf16 = rad_enc_plain(RAD_BF16);
    b.encs = {
        { "ffn_gate_up_exps", mx },
        { "ffn_down_exps", mx },
        { "attn_kv_a_rope", bf16 },
        { "attn_comp_proj", bf16 },
        { "attn_idx_wk", bf16 },
        { "ffn_", trunk },
        { "attn_q_a", trunk },
        { "attn_q_up", trunk },
        { "attn_q_b", trunk },
        { "attn_kv", trunk },
        { "attn_wo_a", trunk },
        { "attn_gate", trunk },
        { "attn_output", trunk },
        { "attn_idx_wq_b", trunk },
    };
}

struct OpSpec {
    int n_operands = 0, n_req_operands = 0, w_req = 0, w_max = 0, n_tab = 0;
};
struct LoadedSchemas {
    std::map<std::string, OpSpec> ops;
    bool r4d = false;
};
const LoadedSchemas& loaded_schemas() {
    static LoadedSchemas s;
    static bool tried = false;
    if (tried) return s;
    tried = true;
    const char* home = std::getenv("RADIANCE_HOME");
    if (!home) return s;
    for (const char* lib : { "libr4d.so", "libref.so" }) {
        const std::string path = std::string(home) + "/kernels/" + lib;
        void* h = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (!h) continue;
        auto count = (int (*)(void))dlsym(h, "rad_kernel_schema_count");
        auto at = (const RadOpSchema* (*)(int))dlsym(h, "rad_kernel_schema_at");
        if (!count || !at) continue;
        for (int i = 0; i < count(); ++i) {
            const RadOpSchema* sc = at(i);
            if (!sc || !sc->op || s.ops.count(sc->op)) continue;
            OpSpec spec;
            spec.n_operands = sc->n_operands;
            for (int k = 0; sc->operands && k < sc->n_operands; ++k) {
                if (!sc->operands[k].optional) spec.n_req_operands = k + 1;
                if (sc->operands[k].role == RAD_OPD_WTAB) {
                    ++spec.n_tab;
                } else if (sc->operands[k].role == RAD_OPD_WEIGHT) {
                    ++spec.w_max;
                    if (!sc->operands[k].optional) ++spec.w_req;
                }
            }
            s.ops[sc->op] = spec;
        }
        if (!std::strcmp(lib, "libr4d.so")) s.r4d = true;
    }
    return s;
}

} // namespace

TEST(ernie55_declares_43_layers_iq8r_trunk_mxfp4_experts_replicated_kv_and_head_contract) {
    MetaKV mk = ernie55_meta();
    for (int world : { 1, 2, 4, 8 }) {
        const int rank = world > 1 ? 1 : 0;
        RadBuilder b;
        ernie55_encs(b);
        RadBuildCtx ctx = ernie55_ctx(rank, world);
        REQUIRE_EQ(ernie55::declare(&b, mk.meta(), &ctx), RAD_OK);

        /* 37 HCA + 6 DSA + 1 dense FFN + 42 MoE layers = 43 layers. */
        CHECK_EQ(count_op(b, "hca_attn"), 37);
        CHECK_EQ(count_op(b, "hca_compress"), 37);
        CHECK_EQ(count_op(b, "mla_attn_sparse"), 6);
        CHECK_EQ(count_op(b, "dsa_token_score"), 6);
        CHECK_EQ(count_op(b, "dsa_token_select"), 6);
        CHECK_EQ(count_op(b, "situ_mul"), 85); /* 1 dense + 42 * (routed + shared) */
        CHECK_EQ(count_op(b, "router_ernie_topk"), 42);
        CHECK_EQ(count_op(b, "multimax"), 1);

        /* Every trunk GEMM is i8a8h at group 256; zero fp8a8 GEMMs anywhere. */
        int n_i8a8h = 0, n_fp8a8 = 0;
        for (const RecOp& o : b.ops) {
            if (o.op == "gemm_nt_q") {
                const std::string dt = pstr(&o, "dtype");
                if (dt == "i8a8h") {
                    CHECK_EQ(pint(&o, "group"), 256);
                    ++n_i8a8h;
                } else if (dt == "fp8a8") {
                    ++n_fp8a8;
                }
            }
        }
        CHECK(n_i8a8h > 500);
        CHECK_EQ(n_fp8a8, 0);

        /* Trunk quantisers are had_quant_act_i8g (256); quant_act_fp8 is ONLY per-32 ue8m0 MXFP8
         * for routed experts (2 per MoE layer = 84). */
        CHECK(count_op(b, "had_quant_act_i8g") > 200);
        CHECK_EQ(count_op(b, "quant_act_fp8"), 84);
        for (const RecOp& o : b.ops) {
            if (o.op == "quant_act_fp8") {
                CHECK_EQ(pint(&o, "group"), 32);
                CHECK_EQ(pint(&o, "ue8m0"), 1);
            }
        }

        /* P1 TP collectives: 0 at TP1; at TP>1, 1 embed all_reduce + 42 MoE latent all_reduce. */
        CHECK_EQ(count_op(b, "all_reduce"), world > 1 ? 43 : 0);
        CHECK_EQ(count_op(b, "all_gather"), 0);

        /* Check routed expert EP slice and base in layer 1. */
        const RecOp* moe = find_op(b, "moe_scatter");
        REQUIRE(moe);
        CHECK_EQ(pint(moe, "n_expert"), 512 / world);
        CHECK_EQ(pint(moe, "expert_base"), rank * (512 / world));

        /* Check output_hc.scale 4-element concat + {kStreams}. */
        const RecWeight* hc_sc = find_w(b, "output_hc.scale");
        REQUIRE(hc_sc);
        CHECK_EQ(hc_sc->d.shape[0], 4);
        const RecMap* m_sc = find_map(b, "output_hc.scale");
        REQUIRE(m_sc);
        CHECK_EQ(m_sc->mode, RAD_MAP_CONCAT);
        CHECK_EQ(m_sc->src.size(), (size_t)4);

        /* Check all 5 KV groups and bindings (37 raw/state/comp + 6 latent/index). */
        REQUIRE_EQ(b.kv_groups.size(), (size_t)5);
        for (int g = 0; g < 5; ++g) {
            const RecKV& kv = b.kv_groups[(size_t)g];
            if (kv.d.kind == RAD_KV_FULL || kv.d.kind == RAD_KV_WINDOW)
                CHECK(kv.replicated);
        }
        int binds[6] = { 0 };
        for (const auto& bd : b.binds) {
            REQUIRE(bd.second >= 1 && bd.second <= 5);
            ++binds[bd.second];
        }
        int hca_binds = 0, dsa_binds = 0;
        for (size_t g = 0; g < b.kv_groups.size(); ++g) {
            if (b.kv_groups[g].name.find("hca") != std::string::npos) {
                CHECK_EQ(binds[g + 1], 37);
                ++hca_binds;
            }
            if (b.kv_groups[g].name.find("dsa") != std::string::npos) {
                CHECK_EQ(binds[g + 1], 6);
                ++dsa_binds;
            }
        }
        CHECK_EQ(hca_binds, 3);
        CHECK_EQ(dsa_binds, 2);

        /* Run decode, prefill, mixed passes & check step lint and schemas. */
        auto dec = kit(b, { 1, 1 }, {});
        auto pre = kit(b, {}, { 32, 32 });
        auto mix = kit(b, { 1 }, { 17 });
        std::vector<const Kit*> passes = { dec.get(), pre.get(), mix.get() };
        auto ctxs = run_passes(b, ernie55::step, passes, rank, world);
        CHECK_PASSES(b, ctxs);

        const LoadedSchemas& lib = loaded_schemas();
        if (!lib.ops.empty()) {
            for (const RecOp& r : b.ops) {
                auto it = lib.ops.find(r.op);
                if (lib.r4d) REQUIRE(it != lib.ops.end());
                if (it == lib.ops.end()) continue;
                const int nw = (int)r.w.size();
                if (it->second.n_tab > 0) CHECK(nw - it->second.w_max >= it->second.n_tab);
                else { CHECK(nw >= it->second.w_req); CHECK(nw <= it->second.w_max); }
            }
            for (const auto& c : ctxs) {
                for (const RecIssue& is : c->issues) {
                    const RecOp* op = b.op_of(is.op);
                    REQUIRE(op);
                    auto it = lib.ops.find(op->op);
                    if (it != lib.ops.end()) {
                        CHECK((int)is.opd.size() >= it->second.n_req_operands);
                        CHECK((int)is.opd.size() <= it->second.n_operands);
                    }
                }
            }
        }
    }
}

TEST(ernie55_refuses_block_fp8_trunk_naming_iq8r_recipe) {
    MetaKV base = ernie55_meta();
    RadBuilder b;
    ernie55_encs(b, /*block_fp8_trunk=*/true);
    RadBuildCtx ctx = ernie55_ctx(0, 1);
    int rc = RAD_OK;
    const std::string err = stderr_of([&] { rc = ernie55::declare(&b, base.meta(), &ctx); });
    CHECK_EQ(rc, RAD_E_UNSUPPORTED);
    CHECK(err.find("ernie55-iq8r.recipe") != std::string::npos);
    CHECK(err.find("block fp8") != std::string::npos);
}

TEST(ernie55_calib_dir_declares_trunk_gram_accum_sites) {
    MetaKV base = ernie55_meta();
    RadBuilder b;
    ernie55_encs(b);
    RadBuildCtx ctx = ernie55_ctx(0, 1);
    ctx.calib_dir = "/tmp/ernie55-calib-test";
    ctx.calib_tokens = 1024;
    ctx.calib_layer_lo = 0;
    ctx.calib_layer_hi = 2;
    REQUIRE_EQ(ernie55::declare(&b, base.meta(), &ctx), RAD_OK);
    /* Layer 0 (HCA + dense): in, cq, 8 wo_a, gated, dff, ffn = 13 sites.
     * Layer 1 (HCA + MoE):   in, cq, 8 wo_a, gated, ffn, sff, ln = 14 sites. Total 27. */
    CHECK_EQ(count_op(b, "gram_accum"), 27);
    CHECK(find_b(b, "calib.stage") != nullptr);
}

TEST(ernie55_refuses_unsupported_tp_worlds_draft_mode_and_geometry_mismatches) {
    MetaKV base = ernie55_meta();
    for (int bad_world : { 3, 5, 6, 16 }) {
        RadBuilder b;
        ernie55_encs(b);
        RadBuildCtx ctx = ernie55_ctx(0, bad_world);
        CHECK_EQ(stderr_of_rc([&] { return ernie55::declare(&b, base.meta(), &ctx); }),
                 RAD_E_UNSUPPORTED);
    }
    {
        RadBuilder b;
        RadBuildCtx ctx = ernie55_ctx(0, 1);
        ctx.is_draft = 1;
        CHECK_EQ(stderr_of_rc([&] { return ernie55::declare(&b, base.meta(), &ctx); }),
                 RAD_E_INVAL);
    }
    const char* kv_keys[] = {
        "hc_mult", "n_routed_experts", "num_experts_per_tok", "moe_latent_size",
        "first_k_dense_replace", "index_topk", "sliding_window",
    };
    for (const char* k : kv_keys) {
        MetaKV bad = ernie55_meta();
        bad.set(k, "99");
        RadBuilder b;
        RadBuildCtx ctx = ernie55_ctx(0, 1);
        CHECK_EQ(stderr_of_rc([&] { return ernie55::declare(&b, bad.meta(), &ctx); }),
                 RAD_E_UNSUPPORTED);
    }
    {
        MetaKV bad = ernie55_meta();
        bad.m.n_embd = 2048;
        RadBuilder b;
        RadBuildCtx ctx = ernie55_ctx(0, 1);
        CHECK_EQ(stderr_of_rc([&] { return ernie55::declare(&b, bad.meta(), &ctx); }),
                 RAD_E_UNSUPPORTED);
    }
    RadArchProbe p{};
    CHECK_EQ(ernie55::probe(base.meta(), &p), RAD_OK);
    CHECK_EQ(p.shape_probe_ok, 1);
}

TEST(ernie55_chunks_moe_passes_at_256_rows_when_max_tok_is_larger) {
    MetaKV mk = ernie55_meta();
    RadBuilder b;
    ernie55_encs(b);
    RadBuildCtx ctx = ernie55_ctx(0, 2, 1024, 4096);
    REQUIRE_EQ(ernie55::declare(&b, mk.meta(), &ctx), RAD_OK);

    auto pre = kit(b, {}, { 600 });
    auto ctxs = run_passes(b, ernie55::step, { pre.get() }, 0, 2);
    CHECK_PASSES(b, ctxs);

    int scatters = 0;
    for (const RecIssue& is : ctxs[0]->issues) {
        const RecOp* op = b.op_of(is.op);
        REQUIRE(op);
        if (op->op == "moe_scatter") {
            ++scatters;
            CHECK(is.opd[0].rows <= 256);
        }
    }
    /* 42 MoE layers * ceil(600 / 256) = 42 * 3 = 126 scatter passes. */
    CHECK_EQ(scatters, 42 * 3);
}

RAD_TEST_MAIN()
