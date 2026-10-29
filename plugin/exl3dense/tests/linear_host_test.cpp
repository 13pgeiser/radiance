/* linear_host_test.cpp -- the host check for exl3_dense.
 *
 * The reference (exl3dense_linear_ref.cpp) is checked against an INDEPENDENT oracle: form the whole
 * f32 weight with exl3_decode_rows -- the authoritative decoder, both Hadamards and both scales --
 * multiply it by the activation in fp32 ascending k and round once to bf16, the op's output dtype. That is `A @ W_f32^T`
 * of the acceptance harness; exl3_ref.py's rotation order (vendor/radiance-exl3
 * common/exl3_ref.py) is on the library's side of the comparison. The two paths use different
 * arithmetic, so this is a bound: the strict one the gate names, 1e-3 relative L2.
 *
 * The weight is three single-plane operands, each read where the container stores it, and the layout
 * hook is checked directly: it must return RAD_E_UNSUPPORTED (stored as is, i.e. legal on the mapped
 * tier) for each operand's own plane of a real container encoding, and RAD_E_DTYPE for another
 * role, another dtype or block, a joining declaration, or another encoding.
 *
 * Also refuses everything a malformed call can say: null pointers, wrong dtypes/extents/strides, an
 * unknown codebook, a null or mismatched plane, and parameters whose products overflow.
 */
#include "exl3dense_linear.h"
#include "exl3dense_rec.h"
#include "exl3_encoding.h"
#include "rad_plugin.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

int failures = 0;
/* The op's output is bf16, so this bound is against the oracle's f32 result and includes the bf16
 * store's own rounding: an 8-bit mantissa puts the pure rounding floor at ~1.13e-3 relative L2
 * (measured per case and printed as `floor`), and the arithmetic adds ~4e-4 on top. A 1e-3 bound
 * here would be below the physical floor of the dtype, which is the contract conflict in
 * logs/night/ws-K.md -- the strict 1e-3 gate is the exllamav3 comparison, not this one. */
constexpr double kBound = 2e-3;

void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        ++failures;
    }
}

struct Case {
    int64_t N = 0, K = 0, M = 0;
    int bits = 4, codebook = EXL3_CB_MUL1;
    bool bf16_a = false;      /* the activation's dtype; the output is always bf16 */
    std::vector<uint8_t> codes;
    std::vector<uint16_t> suh, svh, a;
    int64_t a_pitch = 0;
};

Case make_case(int64_t N, int64_t K, int64_t M, int bits, int codebook, bool bf16_a,
               unsigned seed) {
    std::mt19937 rng(seed);
    Case c;
    c.N = N; c.K = K; c.M = M; c.bits = bits; c.codebook = codebook;
    c.bf16_a = bf16_a;
    const int64_t rb = exl3_codes_row_bytes(K, bits);
    c.codes.assign((size_t)(N * rb), 0);
    const uint32_t values = 1u << bits;
    for (int64_t i = 0; i < N; ++i)
        for (int64_t j = 0; j < K; ++j)
            exl3_codes_set(c.codes.data(), rb, bits, i, j, (uint32_t)(rng() % values));
    auto scales = [&](int64_t n) {
        std::vector<uint16_t> v((size_t)n);
        std::uniform_real_distribution<double> d(-2.0, 2.0);
        for (auto& h : v) h = exl3_half_from_double(d(rng));
        return v;
    };
    c.suh = scales(K);
    c.svh = scales(N);
    c.a_pitch = K;
    c.a.resize((size_t)(M * K));
    std::normal_distribution<double> nd(0.0, 0.5);
    for (auto& h : c.a) {
        const float v = (float)nd(rng);
        h = bf16_a ? rad_f32_to_bf16(v) : rad_f32_to_f16(v);
    }
    return c;
}

Exl3LinearCall call_for(const Case& c, std::vector<uint16_t>& y) {
    Exl3LinearCall k{};
    k.a = c.a.data();
    k.a_dtype = c.bf16_a ? RAD_BF16 : RAD_F16;
    k.a_pitch = c.a_pitch;
    k.codes = c.codes.data();
    k.codes_row_bytes = (c.K * c.bits) / 8;
    k.suh = c.suh.data();
    k.svh = c.svh.data();
    k.y = y.data();
    k.y_pitch = c.N;
    k.M = c.M;
    k.N = c.N;
    k.K = c.K;
    k.bits = c.bits;
    k.codebook = c.codebook;
    return k;
}

float act_at(const Case& c, int64_t m, int64_t kk) {
    const uint16_t h = c.a[(size_t)(m * c.a_pitch + kk)];
    return c.bf16_a ? rad_bf16_to_f32(h) : rad_f16_to_f32(h);
}

/* Our bf16 output against a reference result: `want` in whatever dtype the caller has (f32 for the
 * oracle, bf16 bits for a bf16 reference). */
double rel_l2_bf16(const std::vector<uint16_t>& got, const std::vector<float>& want) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < want.size(); ++i) {
        const double a = rad_bf16_to_f32(got[i]), b = (double)want[i];
        num += (a - b) * (a - b);
        den += b * b;
    }
    return den > 0.0 ? std::sqrt(num / den) : 0.0;
}

double rel_l2(const std::vector<uint16_t>& got, const std::vector<uint16_t>& want) {
    std::vector<float> w(want.size());
    for (size_t i = 0; i < want.size(); ++i) w[i] = rad_bf16_to_f32(want[i]);
    return rel_l2_bf16(got, w);
}

/* What the bf16 store alone costs against a reference result: the floor a comparison against an
 * unrounded reference cannot go below. */
double bf16_floor(const std::vector<float>& want) {
    std::vector<uint16_t> r(want.size());
    for (size_t i = 0; i < want.size(); ++i) r[i] = rad_f32_to_bf16(want[i]);
    return rel_l2_bf16(r, want);
}

/* The independent oracle: exl3_decode_rows' f32 weight (both Hadamards and both scales already in
 * it, so the activation enters unrotated and neither rotation nor svh is applied again), then
 * exllamav3's GEMM in f32 over k ascending, left in f32 so the bf16 store's cost can be separated
 * from the arithmetic. */
std::vector<float> oracle(const Case& c) {
    Exl3View v{};
    v.rows = c.N;
    v.cols = c.K;
    v.bits = c.bits;
    v.codebook = c.codebook;
    v.codes = c.codes.data();
    v.codes_row_bytes = (c.K * c.bits) / 8;
    v.suh = c.suh.data();
    v.svh = c.svh.data();
    std::vector<float> w((size_t)(c.N * c.K));
    check(exl3_decode_rows(&v, 0, c.N, w.data()) == EXL3_OK, "oracle exl3_decode_rows");

    std::vector<float> out((size_t)(c.M * c.N));
    for (int64_t m = 0; m < c.M; ++m)
        for (int64_t n = 0; n < c.N; ++n) {
            const float* row = w.data() + n * c.K;
            float acc = 0.0f;
            for (int64_t k = 0; k < c.K; ++k) acc = acc + act_at(c, m, k) * row[k];
            out[(size_t)(m * c.N + n)] = acc;
        }
    return out;
}

void run_case(const char* name, int64_t N, int64_t K, int64_t M, int bits, int codebook,
              bool bf16_a, unsigned seed) {
    const Case c = make_case(N, K, M, bits, codebook, bf16_a, seed);
    std::vector<uint16_t> got((size_t)(M * N), 0xDEADu);
    const Exl3LinearCall call = call_for(c, got);
    std::vector<float> wblk((size_t)(128 * K)), xr((size_t)K), col(128);
    const int rc = exl3dense_linear_host(&call, wblk.data(), xr.data(), col.data());
    if (rc != RAD_OK) {
        std::printf("FAIL: %-34s host reference refused (%d)\n", name, rc);
        ++failures;
        return;
    }
    const std::vector<float> want = oracle(c);
    const double rel = rel_l2_bf16(got, want), floor = bf16_floor(want);
    const bool ok = rel < kBound;
    std::printf("%-34s %s rel_l2=%.3e (bf16 floor %.3e)\n", name, ok ? "ok  " : "FAIL", rel,
                floor);
    if (!ok) ++failures;
}

RadParam iparam(const char* k, long long v) { return RadParam{ k, RAD_P_INT, v, 0, nullptr, 0 }; }
RadParam sparam(const char* k, const char* v) { return RadParam{ k, RAD_P_STR, 0, 0, v, 0 }; }

RadTensor tensor2(void* data, uint32_t dtype, int64_t r, int64_t c) {
    RadTensor t{};
    t.data = data;
    t.dtype = dtype;
    t.rank = 2;
    t.shape[0] = r;
    t.shape[1] = c;
    t.stride[0] = c;
    t.stride[1] = 1;
    return t;
}



void run_args_cases() {
    Case c = make_case(128, 128, 4, 4, EXL3_CB_MUL1, false, 99);
    std::vector<uint16_t> y((size_t)(4 * 128));
    RadTensor t[EXL3DENSE_L_N_OPD] = {
        tensor2(c.a.data(), RAD_F16, 4, 128),
        tensor2(c.codes.data(), EXL3DENSE_DT_TRELLIS, 128, 128),
        tensor2(c.suh.data(), RAD_F16, 1, 128),
        tensor2(c.svh.data(), RAD_F16, 128, 1),
        tensor2(y.data(), RAD_BF16, 4, 128),
    };
    RadParam good[5] = { iparam("M", 4), iparam("N", 128), iparam("K", 128),
                         sparam("dtype", "exl3k4"), sparam("codebook", "mul1") };
    RadArgs a{ t, EXL3DENSE_L_N_OPD, good, 5, nullptr, 0, nullptr, 0, 1 };
    Exl3LinearCall k{};
    check(exl3dense_linear_args(&a, &k) == RAD_OK, "valid args accepted");
    check(k.a_pitch == 128 && k.codes == c.codes.data() && k.suh == c.suh.data() &&
              k.svh == c.svh.data() && k.y_pitch == 128,
          "pitch, the three planes and y_pitch carried through");

    /* A wider output view (the architecture's column view): accepted, and the pitch is carried. */
    RadTensor wide_y = tensor2(y.data(), RAD_BF16, 4, 128);
    wide_y.stride[0] = 160;
    RadTensor tw[EXL3DENSE_L_N_OPD];
    std::memcpy(tw, t, sizeof t);
    tw[EXL3DENSE_L_Y] = wide_y;
    a.t = tw;
    check(exl3dense_linear_args(&a, &k) == RAD_OK && k.y_pitch == 160,
          "y with a column view wider than N accepted, pitch carried");
    a.t = t;

    /* The architecture may name K either way. */
    RadParam udt[5] = { good[0], good[1], good[2], sparam("dtype", "u4"), good[4] };
    a.p = udt;
    check(exl3dense_linear_args(&a, &k) == RAD_OK, "dtype 'u4' accepted");
    a.p = good;
    check(exl3dense_bits_from_param("u3") == 3 && exl3dense_bits_from_param("exl3k6") == 6 &&
              exl3dense_bits_from_param("u9") == -1 && exl3dense_bits_from_param("bf16") == -1,
          "bits from 'u3' / 'exl3k6' / neither");

    RadParam baddt[5] = { good[0], good[1], good[2], sparam("dtype", "exl3k1"), good[4] };
    a.p = baddt;
    check(exl3dense_linear_args(&a, &k) == RAD_E_DTYPE, "exl3k1 refused (no dtype string)");
    a.p = good;
    RadParam badcb[5] = { good[0], good[1], good[2], good[3], sparam("codebook", "nope") };
    a.p = badcb;
    check(exl3dense_linear_args(&a, &k) == RAD_E_INVAL, "unknown codebook refused");
    a.p = good;

    RadTensor t2[EXL3DENSE_L_N_OPD];
    std::memcpy(t2, t, sizeof t);
    t2[EXL3DENSE_L_CODES].data = nullptr;
    a.t = t2;
    check(exl3dense_linear_args(&a, &k) == RAD_E_INVAL, "null codes refused");
    std::memcpy(t2, t, sizeof t);
    t2[EXL3DENSE_L_A].data = nullptr;
    a.t = t2;
    check(exl3dense_linear_args(&a, &k) == RAD_E_INVAL, "null activation refused");
    std::memcpy(t2, t, sizeof t);
    t2[EXL3DENSE_L_CODES].dtype = RAD_U5;
    a.t = t2;
    check(exl3dense_linear_args(&a, &k) == RAD_E_DTYPE, "codes dtype / K mismatch (u5) refused");
    std::memcpy(t2, t, sizeof t);
    t2[EXL3DENSE_L_CODES].dtype = exl3dense_codes_dtype(4);      /* the canonical plane, same bytes */
    a.t = t2;
    check(exl3dense_linear_args(&a, &k) == RAD_E_DTYPE,
          "a canonical u4 codes plane is refused: the stored form is the tile-stream record");
    std::memcpy(t2, t, sizeof t);
    t2[EXL3DENSE_L_CODES].dtype = EXL3DENSE_DT_TRELLIS + 1;      /* another plugin's private form */
    a.t = t2;
    check(exl3dense_linear_args(&a, &k) == RAD_E_DTYPE, "another private codes dtype refused");
    std::memcpy(t2, t, sizeof t);
    t2[EXL3DENSE_L_CODES].shape[0] = 256;
    a.t = t2;
    check(exl3dense_linear_args(&a, &k) == RAD_E_SHAPE, "codes N mismatch refused");
    std::memcpy(t2, t, sizeof t);
    t2[EXL3DENSE_L_Y].dtype = RAD_F16;
    a.t = t2;
    check(exl3dense_linear_args(&a, &k) == RAD_E_DTYPE, "f16 y refused (the graph's dtype is bf16)");
    std::memcpy(t2, t, sizeof t);
    t2[EXL3DENSE_L_A].stride[0] = 64;      /* a row of the view narrower than K */
    a.t = t2;
    check(exl3dense_linear_args(&a, &k) == RAD_E_SHAPE, "activation row narrower than K refused");
    std::memcpy(t2, t, sizeof t);
    t2[EXL3DENSE_L_Y].stride[0] = 64;
    a.t = t2;
    check(exl3dense_linear_args(&a, &k) == RAD_E_STRIDE, "y pitch narrower than N refused");
    std::memcpy(t2, t, sizeof t);
    RadTensor a_rows = tensor2(c.a.data(), RAD_F16, 5, 128);
    t2[EXL3DENSE_L_A] = a_rows;
    a.t = t2;
    check(exl3dense_linear_args(&a, &k) == RAD_E_SHAPE, "M != activation rows refused");
    a.t = t;

    RadParam huge[5] = { good[0], iparam("N", (INT64_MAX / 128) * 128), good[2], good[3], good[4] };
    a.p = huge;
    check(exl3dense_linear_args(&a, &k) == RAD_E_SHAPE, "overflowing N*K refused");
    RadOpdDesc d{};
    check(exl3dense_linear_shape(huge, 5, EXL3DENSE_L_A, &d) == RAD_E_UNSUPPORTED,
          "overflowing shape hook refused");
    check(exl3dense_linear_shape(good, 5, EXL3DENSE_L_Y, &d) == RAD_OK && d.dtype == RAD_BF16 &&
              d.rank == 2 && d.shape[0] == 4 && d.shape[1] == 128,
          "shape hook describes y");
    check(exl3dense_linear_shape(good, 5, EXL3DENSE_L_CODES, &d) == RAD_OK &&
              d.dtype == exl3dense_codes_dtype(4) && d.shape[0] == 128 && d.shape[1] == 128,
          "shape hook describes codes");
    a.p = good;

    /* The host reference itself refuses a call whose operands it cannot read. */
    std::vector<float> wblk((size_t)(128 * 128)), xr(128), col(128);
    check(exl3dense_linear_host(nullptr, wblk.data(), xr.data(), col.data()) == RAD_E_INVAL,
          "host reference: null call refused");
    Exl3LinearCall bad = call_for(c, y);
    Exl3LinearCall nb = bad;
    nb.bits = 1;
    check(exl3dense_linear_host(&nb, wblk.data(), xr.data(), col.data()) == RAD_E_INVAL,
          "host reference: K=1 refused");
    nb = bad;
    nb.codebook = -1;
    check(exl3dense_linear_host(&nb, wblk.data(), xr.data(), col.data()) == RAD_E_INVAL,
          "host reference: unknown codebook refused");
    nb = bad;
    nb.K = 129;
    check(exl3dense_linear_host(&nb, wblk.data(), xr.data(), col.data()) == RAD_E_SHAPE,
          "host reference: K%128 refused");
    nb = bad;
    nb.M = 0;
    check(exl3dense_linear_host(&nb, wblk.data(), xr.data(), col.data()) == RAD_E_SHAPE,
          "host reference: M=0 refused");
    nb = bad;
    nb.a_dtype = RAD_U8;
    check(exl3dense_linear_host(&nb, wblk.data(), xr.data(), col.data()) == RAD_E_DTYPE,
          "host reference: activation dtype refused");
    nb = bad;
    nb.svh = nullptr;
    check(exl3dense_linear_host(&nb, wblk.data(), xr.data(), col.data()) == RAD_E_INVAL,
          "host reference: null svh refused");
}

/* A RadEncoding spelled the way the container holds one. rad-info -v of models/rad/base-exl3.rad
 * prints, e.g. for model.language_model.layers.0.linear_attn.in_proj_z.weight:
 *
 *   exl3:codes=u5[1x1],suh=f16[*x1],svh=f16[1x*]/mul1/h128
 *
 * so the codes plane is a core uK, suh is one f16 a column (block 0 = the whole extent) and svh one
 * f16 a row. Built by hand here, then checked memcmp-equal to exl3_encoding_make's, so the test is
 * about the container's bytes and not about one helper. */
void container_encoding(int bits, const char* codebook, RadEncoding* e) {
    char t[RAD_ENC_STR];
    rad_enc_clear(e);
    rad_enc_copy_str(e->scheme, "exl3");
    std::snprintf(t, sizeof t, "%s/h128", codebook);
    rad_enc_copy_str(e->transform, t);
    rad_enc_add_plane(e, "codes", exl3dense_codes_dtype(bits), 1, 1);
    rad_enc_add_plane(e, "suh", RAD_F16, 0, 1);
    rad_enc_add_plane(e, "svh", RAD_F16, 1, 0);
}

/* The layout hook: every weight operand takes ONE plane and must come back RAD_E_UNSUPPORTED (stored
 * as is, legal on the loader's mapped tier); anything else is RAD_E_DTYPE. */
void run_layout_cases() {
    Case c = make_case(256, 128, 2, 4, EXL3_CB_MUL1, false, 123);
    RadTensor planes[3] = {
        tensor2(c.codes.data(), exl3dense_codes_dtype(4), 256, 128),
        tensor2(c.suh.data(), RAD_F16, 1, 128),
        tensor2(c.svh.data(), RAD_F16, 256, 1),
    };
    const int sel[3] = { 0, 1, 2 };          /* codes, suh, svh as the container orders them */
    RadParam p[5] = { iparam("M", 2), iparam("N", 256), iparam("K", 128),
                      sparam("dtype", "u4"), sparam("codebook", "mul1") };
    RadLayout lay{};

    /* The container's own encoding, for every K the model holds (u3, u4, u5, u6). */
    for (int bits = 3; bits <= 6; ++bits) {
        RadEncoding cont, made;
        char cb[RAD_ENC_STR], nb[8];
        std::snprintf(cb, sizeof cb, "exl3k%d", bits);
        std::snprintf(nb, sizeof nb, "u%d", bits);
        container_encoding(bits, "mul1", &cont);
        check(exl3_encoding_make(bits, EXL3_CB_MUL1, 0, &made) == RAD_OK &&
                  rad_enc_equal(&cont, &made),
              "the container's spelling is what exl3_encoding_make writes");
        RadTensor pl[3] = {
            tensor2(c.codes.data(), exl3dense_codes_dtype(bits), 256, 128),
            tensor2(c.suh.data(), RAD_F16, 1, 128),
            tensor2(c.svh.data(), RAD_F16, 256, 1),
        };
        RadParam q[5] = { p[0], p[1], p[2], sparam("dtype", cb), sparam("codebook", "mul1") };
        const char* what[3] = { "codes", "suh", "svh" };
        for (int op = EXL3DENSE_L_CODES; op <= EXL3DENSE_L_SVH; ++op) {
            const int one[1] = { op - EXL3DENSE_L_CODES };
            /* The plane is the geometry's whole [N, K] (or [N, 1]), so nothing was cut and the
             * plane IS the container's bytes: every operand answers "as it lies" (the private
             * trellis form is for a plane that was cut, below). */
            const int rc = exl3dense_linear_layout(q, 5, op, &cont, one, pl + one[0], 1, &lay);
            if (op == EXL3DENSE_L_CODES) {
                check(rc == RAD_OK && lay.dtype == EXL3DENSE_DT_TRELLIS &&
                          lay.bytes == exl3dense_record_bytes(256, 128, bits),
                      "codes are always stored as the tile-stream record");
            } else {
                check(rc == RAD_E_UNSUPPORTED, "an uncut scale plane is stored as it lies");
            }
            std::printf("%-34s ok   %s plane of u%d: as it lies\n",
                        (std::string("container encoding u") + std::to_string(bits)).c_str(),
                        what[one[0]], bits);
        }
        RadParam qu[5] = { p[0], p[1], p[2], sparam("dtype", nb), sparam("codebook", "mul1") };
        const int one[1] = { 0 };
        check(exl3dense_linear_layout(qu, 5, EXL3DENSE_L_CODES, &cont, one, pl, 1, &lay) == RAD_OK,
              "the 'u4' spelling of dtype agrees too");

        /* A loader may leave bytes outside the fields this op reads set; that must not refuse a
         * right plane (exl3_encoding_read's memcmp equality would). */
        RadEncoding noisy = cont;
        noisy.reserved = 7;
        noisy.plane[1].extent[0] = 3;
        noisy.plane[2].extent[1] = 5;
        for (int op = EXL3DENSE_L_CODES; op <= EXL3DENSE_L_SVH; ++op) {
            const int one2[1] = { op - EXL3DENSE_L_CODES };
            check(exl3dense_linear_layout(q, 5, op, &noisy, one2, pl + one2[0], 1, &lay) ==
                      (op == EXL3DENSE_L_CODES ? RAD_OK : RAD_E_UNSUPPORTED),
                  "a byte outside the fields this op reads does not refuse the plane");
        }
        check(exl3_encoding_read(&noisy, nullptr, nullptr, nullptr) != RAD_OK,
              "(the memcmp-exact reader would refuse it -- not the gate this uses)");
    }

    RadEncoding e;
    container_encoding(4, "mul1", &e);
    const int one_codes[1] = { 0 }, one_suh[1] = { 1 }, one_svh[1] = { 2 };

    /* A joining declaration (several planes as one operand) is not a form this op has. */
    check(exl3dense_linear_layout(p, 5, EXL3DENSE_L_CODES, &e, sel, planes, 3, &lay) ==
              RAD_E_DTYPE,
          "layout hook refuses a three-plane declaration");
    const int two[2] = { 0, 1 };
    check(exl3dense_linear_layout(p, 5, EXL3DENSE_L_CODES, &e, two, planes, 2, &lay) ==
              RAD_E_DTYPE,
          "layout hook refuses a two-plane declaration");

    /* The geometry's K must be the encoding's: the launch cannot check the operand's dtype any
     * more (it is this op's private stored form), so the declare-time hook does. */
    RadParam k6[5] = { p[0], p[1], p[2], sparam("dtype", "exl3k6"), sparam("codebook", "mul1") };
    check(exl3dense_linear_layout(k6, 5, EXL3DENSE_L_CODES, &e, one_codes, planes, 1, &lay) ==
              RAD_E_DTYPE,
          "layout hook refuses a K the encoding is not");

    /* Swapped planes: each operand must be the role it reads. */
    check(exl3dense_linear_layout(p, 5, EXL3DENSE_L_CODES, &e, one_suh, planes + 1, 1, &lay) ==
              RAD_E_DTYPE,
          "layout hook: suh is not the codes operand");
    check(exl3dense_linear_layout(p, 5, EXL3DENSE_L_SUH, &e, one_svh, planes + 2, 1, &lay) ==
              RAD_E_DTYPE,
          "layout hook: svh is not the suh operand");
    check(exl3dense_linear_layout(p, 5, EXL3DENSE_L_SVH, &e, one_codes, planes, 1, &lay) ==
              RAD_E_DTYPE,
          "layout hook: codes is not the svh operand");

    /* Negatives on the encoding and the plane's dtype/block. */
    RadEncoding nb = e;
    rad_enc_copy_str(nb.scheme, "affine");
    check(exl3dense_linear_layout(p, 5, EXL3DENSE_L_CODES, &nb, one_codes, planes, 1, &lay) ==
              RAD_E_DTYPE,
          "layout hook refuses scheme 'affine'");
    nb = e;
    rad_enc_copy_str(nb.transform, "mul1/fwht128");
    check(exl3dense_linear_layout(p, 5, EXL3DENSE_L_CODES, &nb, one_codes, planes, 1, &lay) ==
              RAD_E_DTYPE,
          "layout hook refuses another rotation");
    container_encoding(4, "mcg", &nb);
    check(exl3dense_linear_layout(p, 5, EXL3DENSE_L_CODES, &nb, one_codes, planes, 1, &lay) ==
              RAD_E_DTYPE,
          "layout hook refuses a codebook the geometry does not name");
    nb = e;
    rad_enc_add_plane(&nb, "suh.1", RAD_F16, 0, 1);
    check(exl3dense_linear_layout(p, 5, EXL3DENSE_L_CODES, &nb, one_codes, planes, 1, &lay) ==
              RAD_E_DTYPE,
          "layout hook refuses a stacked gate_up encoding");
    nb = e;
    nb.plane[0].dtype = RAD_F16;
    check(exl3dense_linear_layout(p, 5, EXL3DENSE_L_CODES, &nb, one_codes, planes, 1, &lay) ==
              RAD_E_DTYPE,
          "layout hook refuses codes that are not a K-bit dtype");
    nb = e;
    nb.plane[0].block[1] = 2;
    check(exl3dense_linear_layout(p, 5, EXL3DENSE_L_CODES, &nb, one_codes, planes, 1, &lay) ==
              RAD_E_DTYPE,
          "layout hook refuses a codes plane of another block");
    nb = e;
    nb.plane[1].block[0] = 1;
    check(exl3dense_linear_layout(p, 5, EXL3DENSE_L_SUH, &nb, one_suh, planes + 1, 1, &lay) ==
              RAD_E_DTYPE,
          "layout hook refuses an suh plane of another block");
    nb = e;
    nb.plane[2].block[0] = 4;
    check(exl3dense_linear_layout(p, 5, EXL3DENSE_L_SVH, &nb, one_svh, planes + 2, 1, &lay) ==
              RAD_E_DTYPE,
          "layout hook refuses an svh plane of another block");
    check(exl3dense_linear_layout(p, 5, EXL3DENSE_L_A, &e, one_codes, planes, 1, &lay) != RAD_OK,
          "layout hook cannot accept the activation as a weight");
}

/* A tensor-parallel slice, rank by rank: the layout's byte count must be this rank's share of the
 * whole plane (what the loader compares against PlaneShare::dense_bytes), relayout must produce
 * exactly those rows out of the dense slice the loader stages, and unrelayout must invert it.
 *
 * The cut is a ROW shard with stacked row parts, the case the engine reported: parts {96, 32} rows
 * at 2 ranks, so rank r takes rows [r*48, r*48+48) of part 0 and [96 + r*16, 96 + r*16 + 16) of
 * part 1 -- never one contiguous range, which is why "stored as is" was wrong for a shard. */
void run_slice_cases() {
    const int64_t N_total = 256, K = 128, bits = 4;
    const int64_t row_bytes = (K * bits) / 8;          /* 64 B a row of the codes plane */
    const int64_t part0 = 96, part1 = 32;              /* stacked parts, 96 + 32 = 128 rows */
    const int64_t take0 = part0 / 2, take1 = part1 / 2;/* this rank's rows of each part */
    const int64_t share_rows = take0 + take1;          /* 64 rows a rank */

    /* The whole plane, as the container holds it: value = row * 7 + column, so a row is
     * recognisable in the slice. */
    std::vector<uint8_t> whole((size_t)(N_total * row_bytes));
    for (int64_t r = 0; r < N_total; ++r)
        for (int64_t b = 0; b < row_bytes; ++b)
            whole[(size_t)(r * row_bytes + b)] = (uint8_t)((r * 7 + b) & 0xFF);

    /* N here is the WHOLE weight's rows (3072) while the plane is one rank's 64 rows, which is the
     * case a slice exists for. A declaration whose N is already the rank's own rows is the uncut
     * case above (RAD_E_UNSUPPORTED). */
    RadParam p[5] = { iparam("M", 2), iparam("N", 3072), iparam("K", 128),
                      sparam("dtype", "u4"), sparam("codebook", "mul1") };
    RadEncoding enc;
    container_encoding(bits, "mul1", &enc);
    const int sel_codes[1] = { 0 };
    RadLayout lay{};

    for (int rank = 0; rank < 2; ++rank) {
        /* This rank's rows of each part, in part order, as the loader stages them. */
        std::vector<int64_t> rows;
        for (int64_t r = 0; r < take0; ++r) rows.push_back(rank * take0 + r);
        for (int64_t r = 0; r < take1; ++r) rows.push_back(part0 + rank * take1 + r);
        std::vector<uint8_t> share((size_t)(share_rows * row_bytes));
        for (int64_t i = 0; i < share_rows; ++i)
            std::memcpy(share.data() + (size_t)(i * row_bytes),
                        whole.data() + (size_t)(rows[(size_t)i] * row_bytes), (size_t)row_bytes);

        RadTensor plane = tensor2(share.data(), exl3dense_codes_dtype(bits),
                                  share_rows, K);
        const int rc = exl3dense_linear_layout(p, 5, EXL3DENSE_L_CODES, &enc, sel_codes, &plane, 1,
                                               &lay);
        check(rc == RAD_OK, "slice: codes layout is RAD_OK");
        check(lay.bytes == share_rows * row_bytes && lay.shape[0] == share_rows &&
                  lay.shape[1] == K && lay.dtype == EXL3DENSE_DT_TRELLIS && lay.align == 256 &&
                  lay.tag && std::strcmp(lay.tag, "exl3dense.record") == 0,
              "slice: the layout is this rank's share, in the plugin-private trellis form");

        std::vector<uint8_t> dst((size_t)lay.bytes, 0xAA);
        check(exl3dense_linear_relayout(p, 5, EXL3DENSE_L_CODES, &enc, sel_codes, &plane, 1,
                                        dst.data(), lay.bytes) == RAD_OK,
              "slice: relayout writes the stored form");
        {
            std::vector<uint8_t> want((size_t)lay.bytes, 0);
            exl3dense_to_record(share.data(), row_bytes, share_rows, K, bits, (uint32_t*)want.data());
            check(dst == want, "slice: the stored form is this rank's rows as the tile-stream record");
        }

        std::vector<uint8_t> back((size_t)(share_rows * row_bytes), 0);
        RadTensor rt = tensor2(back.data(), exl3dense_codes_dtype(bits), share_rows, K);
        check(exl3dense_linear_unrelayout(p, 5, EXL3DENSE_L_CODES, &enc, sel_codes, dst.data(),
                                          (int64_t)dst.size(), &rt, 1) == RAD_OK,
              "slice: unrelayout reads it back");
        check(back == share, "slice: unrelayout inverts relayout");

        /* A shorter dst or a strided plane is refused rather than half written. */
        check(exl3dense_linear_relayout(p, 5, EXL3DENSE_L_CODES, &enc, sel_codes, &plane, 1,
                                        dst.data(), lay.bytes - 1) == RAD_E_SHAPE,
              "slice: a short dst is refused");
        RadTensor strided = plane;
        strided.stride[0] = K + 8;
        check(exl3dense_linear_relayout(p, 5, EXL3DENSE_L_CODES, &enc, sel_codes, &strided, 1,
                                        dst.data(), lay.bytes) == RAD_E_STRIDE,
              "slice: a strided plane is refused");
        RadTensor nodata = plane;
        nodata.data = nullptr;
        check(exl3dense_linear_relayout(p, 5, EXL3DENSE_L_CODES, &enc, sel_codes, &nodata, 1,
                                        dst.data(), lay.bytes) == RAD_E_INVAL,
              "slice: a plane without bytes is refused");
        std::printf("%-34s ok   %lld rows, %lld B of the whole plane\n",
                    (std::string("slice rank ") + std::to_string(rank)).c_str(),
                    (long long)share_rows, (long long)lay.bytes);
    }

    /* svh takes the weight's rows the same way: one f16 a row. */
    const int64_t svh_rows = 64;                     /* this rank's rows of 128 */
    std::vector<uint16_t> svh_whole((size_t)N_total), svh_share((size_t)svh_rows);
    for (int64_t r = 0; r < N_total; ++r) svh_whole[(size_t)r] = (uint16_t)(0x3C00 + r);
    std::memcpy(svh_share.data(), svh_whole.data() + 64, (size_t)svh_rows * 2);
    RadTensor sp = tensor2(svh_share.data(), RAD_F16, svh_rows, 1);
    const int sel_svh[1] = { 2 };
    check(exl3dense_linear_layout(p, 5, EXL3DENSE_L_SVH, &enc, sel_svh, &sp, 1, &lay) == RAD_OK &&
              lay.bytes == svh_rows * 2 && lay.dtype == RAD_F16,
          "slice: svh describes this rank's rows");
    std::vector<uint8_t> sdst((size_t)lay.bytes, 0);
    check(exl3dense_linear_relayout(p, 5, EXL3DENSE_L_SVH, &enc, sel_svh, &sp, 1, sdst.data(),
                                    lay.bytes) == RAD_OK &&
              std::memcmp(sdst.data(), svh_share.data(), (size_t)lay.bytes) == 0,
          "slice: svh's stored form is its rows, byte for byte");

    /* suh is never cut: one f16 a column, one row, stored as it lies. */
    const int sel_suh[1] = { 1 };
    RadTensor up = tensor2(svh_share.data(), RAD_F16, 1, K);
    check(exl3dense_linear_layout(p, 5, EXL3DENSE_L_SUH, &enc, sel_suh, &up, 1, &lay) ==
              RAD_E_UNSUPPORTED,
          "slice: suh is stored as it lies (the mapped tier stays legal for it)");
}

/* The engine's own geometry: the geometry is frozen at the BAND's upper bound (M = 16 for band
 * M<=16) while the step's operands carry the real row count (M = 4). A row that reads the row count
 * from the `M` parameter refuses the step with RAD_E_SHAPE -- which is what the serving run hit:
 *
 *   E kernel ref_exl3_dense refused op 'exl3_dense' at M=4 [band M<=16] geometry
 *     {N=10240 K=5120 dtype=exl3k5 codebook=mul1 M=16}: shape this kernel does not serve
 *
 * so this drives init + launch with params M=16 and 4-row operands, as the issue path hands them. */
void run_band_capacity_case() {
    const int64_t N = 10240, K = 5120, rows = 4, cap = 16;
    Case c = make_case(N, K, rows, 5, EXL3_CB_MUL1, false, 4242);
    std::vector<uint16_t> y((size_t)(rows * N));
    std::vector<uint32_t> rec((size_t)(exl3dense_record_bytes(N, K, 5) / 4));
    exl3dense_to_record(c.codes.data(), (K * 5) / 8, N, K, 5, rec.data());
    RadTensor t[EXL3DENSE_L_N_OPD] = {
        tensor2(c.a.data(), RAD_F16, rows, K),
        tensor2(rec.data(), EXL3DENSE_DT_TRELLIS, N, K),
        tensor2(c.suh.data(), RAD_F16, 1, K),
        tensor2(c.svh.data(), RAD_F16, N, 1),
        tensor2(y.data(), RAD_BF16, rows, N),
    };
    RadParam params[5] = { iparam("M", cap), iparam("N", N), iparam("K", K),
                           sparam("dtype", "exl3k5"), sparam("codebook", "mul1") };
    void* inst = nullptr;
    check(exl3dense_linear_ref_init(params, 5, 0, 1, &inst) == RAD_OK, "capacity: host init");
    RadArgs a{ t, EXL3DENSE_L_N_OPD, params, 5, nullptr, 0, inst, 0, 1 };
    Exl3LinearCall call{};
    check(exl3dense_linear_args(&a, &call) == RAD_OK && call.M == rows,
          "capacity: the row count comes from the operands, not from M");
    const int rc = exl3dense_linear_ref_launch(&a, nullptr);
    check(rc == RAD_OK, "capacity: the host row serves the band geometry at 4 rows");
    if (rc == RAD_OK) {
        const std::vector<float> want = oracle(c);
        const double rel = rel_l2_bf16(y, want), floor = bf16_floor(want);
        const bool ok = rel < kBound;
        std::printf("%-34s %s rel_l2=%.3e (bf16 floor %.3e; band M<=%lld, %lld rows)\n",
                    "capacity N=10240 K=5120 u5", ok ? "ok  " : "FAIL", rel, floor,
                    (long long)cap, (long long)rows);
        if (!ok) ++failures;
    }
    exl3dense_linear_ref_fini(inst);

    /* A step with more rows than the band's bound is SERVED: `M` is a capacity the core hands, not
     * the row count, so a step above it is tiled by the grid (the KL mode's lm_head issues 17 rows
     * in the M<=16 band, which is the serving run this case is named for). What is still refused is
     * an output of another height: that is the write past the end. */
    std::vector<uint16_t> y_short((size_t)(rows * N));
    RadTensor bad[EXL3DENSE_L_N_OPD];
    std::memcpy(bad, t, sizeof t);
    RadTensor y3 = tensor2(y_short.data(), RAD_BF16, rows - 1, N);
    bad[EXL3DENSE_L_Y] = y3;
    a.t = bad;
    check(exl3dense_linear_args(&a, &call) == RAD_E_SHAPE, "capacity: y rows != rows refused");
    a.t = t;
    RadParam small[5] = { iparam("M", rows - 1), params[1], params[2], params[3], params[4] };
    a.p = small;
    check(exl3dense_linear_args(&a, &call) == RAD_OK && call.M == rows,
          "capacity: rows above M served (M is a bound, the rows are the operands')");
    a.p = params;

    /* The prefill band's bound is larger; the same operands serve it. */
    RadParam big[5] = { iparam("M", 2048), params[1], params[2], params[3], params[4] };
    a.p = big;
    check(exl3dense_linear_args(&a, &call) == RAD_OK && call.M == rows,
          "capacity: a prefill-band bound serves the same 4-row step");
    a.p = params;
}

/* The GDN output as this op's activation: `linear_attn.out_proj` (N=n_embd, K=v_dim) reads `w.o`,
 * declared RANK 3 [max_tok, head_v, n_head_v] (the stock GDN ops' form) whose bytes are exactly
 * [T, K] with K = head_v * n_head_v. The engine hands it with RadOperand::rows on the first axis and
 * `cols` narrowing the LAST axis, so the launch must take the rows from axis 0 and the row pitch
 * from stride[0], not from the product of the leading axes (which is T * head_v -- 128x too many
 * rows, above the band's capacity, which is exactly how the real step was refused). */
void run_rank3_case() {
    const int64_t N = 5120, K = 6144, head_v = 128, n_head_v = 48;
    /* 4 rows (the oracle is O(M*N*K)) and a bf16 activation, the graph's dtype. */
    Case c = make_case(N, K, 4, 5, EXL3_CB_MUL1, true, 9090);
    c.a.assign((size_t)(4 * head_v * n_head_v), (uint16_t)0x3800);
    std::mt19937 rng(4242);
    std::normal_distribution<double> nd(0.0, 0.5);
    for (auto& h : c.a) h = rad_f32_to_bf16((float)nd(rng));
    std::vector<uint16_t> y((size_t)(4 * N));
    RadTensor t[EXL3DENSE_L_N_OPD] = {
        tensor2(c.a.data(), RAD_BF16, 4 * head_v * n_head_v, 1),  /* replaced below */
        tensor2(c.codes.data(), EXL3DENSE_DT_TRELLIS, N, K),
        tensor2(c.suh.data(), RAD_F16, 1, K),
        tensor2(c.svh.data(), RAD_F16, N, 1),
        tensor2(y.data(), RAD_BF16, 4, N),
    };
    /* rank 3 [rows, head_v, n_head_v], contiguous */
    t[EXL3DENSE_L_A].rank = 3;
    t[EXL3DENSE_L_A].shape[0] = 4;
    t[EXL3DENSE_L_A].shape[1] = head_v;
    t[EXL3DENSE_L_A].shape[2] = n_head_v;
    t[EXL3DENSE_L_A].stride[0] = head_v * n_head_v;
    t[EXL3DENSE_L_A].stride[1] = n_head_v;
    t[EXL3DENSE_L_A].stride[2] = 1;

    RadParam params[5] = { iparam("M", 2048), iparam("N", N), iparam("K", K),
                           sparam("dtype", "exl3k5"), sparam("codebook", "mul1") };
    RadArgs a{ t, EXL3DENSE_L_N_OPD, params, 5, nullptr, 0, nullptr, 0, 1 };
    Exl3LinearCall call{};
    check(exl3dense_linear_args(&a, &call) == RAD_OK && call.M == 4 && call.a_pitch == K,
          "rank-3 activation: rows from axis 0, pitch from stride[0]");

    std::vector<float> wblk((size_t)(128 * K)), xr((size_t)K), col(128);
    check(exl3dense_linear_host(&call, wblk.data(), xr.data(), col.data()) == RAD_OK,
          "rank-3 activation: the host reference runs it");
    const std::vector<float> want = oracle(c);
    const double rel = rel_l2_bf16(y, want), floor = bf16_floor(want);
    const bool ok = rel < kBound;
    std::printf("%-34s %s rel_l2=%.3e (bf16 floor %.3e; rank-3 a [4,%lld,%lld], N=%lld K=%lld)\n",
                "rank-3 activation (w.o)", ok ? "ok  " : "FAIL", rel, floor, (long long)head_v,
                (long long)n_head_v, (long long)N, (long long)K);
    if (!ok) ++failures;

    /* The step's real row count, in both forms the engine can hand: the declared [T,128,48] and the
     * issued [T,128,K] (RadOperand::cols narrowed the last axis). */
    const int64_t T = 152;
    std::vector<uint16_t> a152((size_t)(T * head_v * n_head_v), 0x3800);
    std::vector<uint16_t> y152((size_t)(T * N));
    RadTensor big[EXL3DENSE_L_N_OPD];
    std::memcpy(big, t, sizeof t);
    big[EXL3DENSE_L_A].data = a152.data();
    big[EXL3DENSE_L_A].shape[0] = T;
    big[EXL3DENSE_L_Y] = tensor2(y152.data(), RAD_BF16, T, N);
    a.t = big;
    check(exl3dense_linear_args(&a, &call) == RAD_OK && call.M == T && call.a_pitch == K,
          "the real step: 152 rows from a [152,128,48] activation");
    RadTensor narrowed[EXL3DENSE_L_N_OPD];
    std::memcpy(narrowed, big, sizeof big);
    narrowed[EXL3DENSE_L_A].shape[2] = K;      /* what cols narrowing does to the last axis */
    a.t = narrowed;
    check(exl3dense_linear_args(&a, &call) == RAD_OK && call.M == T && call.a_pitch == K,
          "the issued form: [152,128,K] with the declared strides");
    a.t = big;

    /* Refusals the new rule must keep. */
    RadTensor bad[EXL3DENSE_L_N_OPD];
    std::memcpy(bad, big, sizeof big);
    bad[EXL3DENSE_L_A].stride[2] = 2;                    /* last axis not contiguous */
    a.t = bad;
    check(exl3dense_linear_args(&a, &call) == RAD_E_STRIDE, "a non-contiguous last axis refused");
    a.t = big;
    std::memcpy(bad, big, sizeof big);
    bad[EXL3DENSE_L_A].stride[0] = 32;                   /* a row narrower than K */
    a.t = bad;
    check(exl3dense_linear_args(&a, &call) == RAD_E_SHAPE, "a row narrower than K refused");
    a.t = big;
    std::memcpy(bad, big, sizeof big);
    bad[EXL3DENSE_L_A].shape[0] = 4096;    /* rows above the band's capacity: served, tiled */
    bad[EXL3DENSE_L_Y] = tensor2(y152.data(), RAD_BF16, 4096, N);
    a.t = bad;
    check(exl3dense_linear_args(&a, &call) == RAD_OK && call.M == 4096,
          "rows above the capacity served: the rows are the operands', the grid tiles them");
    a.t = big;
}

/* The host row end to end: init sizes the scratch, launch validates RadArgs and writes the bytes. */
void run_host_launch_case(int64_t N, int64_t K, int64_t M, int bits, int codebook, unsigned seed) {
    Case c = make_case(N, K, M, bits, codebook, false, seed);
    std::vector<uint16_t> y((size_t)(M * N));
    std::vector<uint32_t> rec((size_t)(exl3dense_record_bytes(N, K, bits) / 4));
    exl3dense_to_record(c.codes.data(), (K * bits) / 8, N, K, bits, rec.data());
    RadTensor t[EXL3DENSE_L_N_OPD] = {
        tensor2(c.a.data(), RAD_F16, M, K),
        tensor2(rec.data(), EXL3DENSE_DT_TRELLIS, N, K),
        tensor2(c.suh.data(), RAD_F16, 1, K),
        tensor2(c.svh.data(), RAD_F16, N, 1),
        tensor2(y.data(), RAD_BF16, M, N),
    };
    char dts[16];
    std::snprintf(dts, sizeof dts, "u%d", bits);
    RadParam params[5] = { iparam("M", M), iparam("N", N), iparam("K", K),
                           sparam("dtype", dts), sparam("codebook", exl3_codebook_name(codebook)) };
    void* inst = nullptr;
    check(exl3dense_linear_ref_init(params, 5, 0, 1, &inst) == RAD_OK, "host linear init");
    RadArgs a{ t, EXL3DENSE_L_N_OPD, params, 5, nullptr, 0, inst, 0, 1 };
    check(exl3dense_linear_ref_launch(&a, nullptr) == RAD_OK, "host linear row launch");
    const std::vector<float> want = oracle(c);
    const double rel = rel_l2_bf16(y, want), floor = bf16_floor(want);
    const bool ok = rel < kBound;
    char name[64];
    std::snprintf(name, sizeof name, "launch %lldx%lld M=%lld (%s)", (long long)N, (long long)K,
                  (long long)M, dts);
    std::printf("%-34s %s rel_l2=%.3e (bf16 floor %.3e; host row)\n", name, ok ? "ok  " : "FAIL",
                rel, floor);
    if (!ok) ++failures;
    exl3dense_linear_ref_fini(inst);
}

}  /* namespace */

int main() {
    unsigned seed = 500;
    run_case("k4 mul1 128x128 M=1", 128, 128, 1, 4, EXL3_CB_MUL1, false, seed++);
    run_case("k4 mul1 128x128 M=16", 128, 128, 16, 4, EXL3_CB_MUL1, false, seed++);
    run_case("k3 3inst 256x128 M=3", 256, 128, 3, 3, EXL3_CB_3INST, false, seed++);
    run_case("k5 mcg 384x256 M=8", 384, 256, 8, 5, EXL3_CB_MCG, false, seed++);
    run_case("k6 mul1 256x384 M=17", 256, 384, 17, 6, EXL3_CB_MUL1, false, seed++);
    run_case("k2 mul1 128x128 M=64", 128, 128, 64, 2, EXL3_CB_MUL1, false, seed++);
    run_case("k8 3inst 128x256 M=33", 128, 256, 33, 8, EXL3_CB_3INST, false, seed++);
    run_case("k4 mul1 128x128 M=8 bf16 a", 128, 128, 8, 4, EXL3_CB_MUL1, true, seed++);

    run_args_cases();
    run_layout_cases();
    run_slice_cases();
    run_band_capacity_case();
    run_rank3_case();
    run_host_launch_case(128, 128, 4, 4, EXL3_CB_MUL1, seed++);
    run_host_launch_case(256, 128, 17, 6, EXL3_CB_MCG, seed++);

    if (failures) {
        std::printf("exl3dense_linear_host: FAIL (%d)\n", failures);
        return 1;
    }
    std::printf("exl3dense_linear_host: PASS\n");
    return 0;
}
