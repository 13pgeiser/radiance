/* quant_nvfp4_test.cpp -- the gemm_nt_q row at dtype nvfp4a16: native NVFP4 (e2m1 codes,
 * e4m3 scale per 16 of K, one f32 global per tensor), ModelOpt's W4A16_NVFP4.
 *
 * The cases hand the three release planes to libref's gemm_nt_q row (ref_nvfp4.cpp) and hold
 * its product to a hand decode written out here by hand: the even/odd nibbles of the codes,
 * the e4m3 scale bytes and the f32 global are each unpacked independently, summed in double
 * against the bf16 activation as stored. The product is held to the bf16 output rounding
 * (the reference accumulates in f32 and stores bf16), and the layout/relayout/unrelayout
 * hooks are held to the stored bytes. The shape case holds the row's operand description to
 * the same planes: a bf16 activation with no scale, the e2m1 codes, the e4m3 scale and the
 * f32 global.
 */
#include "quant_fixture.h"
#include <dlfcn.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>
#include <vector>
using namespace rad;
using namespace qfix;
namespace {

/* M = 13 is not a multiple of anything; K = 64 is four scale groups; N = 40 is not. */
constexpr int64_t kM = 13, kN = 40, kK = 64;

/* The e2m1 grid, code 0..15: the eight magnitudes then their negatives. */
constexpr float kE2m1[16] = { 0.f,  0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f,
                              -0.f, -0.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f };

/* e4m3 -> f32, by hand: sign, a 4-bit exponent (bias 7) and a 3-bit mantissa; 0x7F is the
 * format's NaN and the release never stores it, so it is read as zero. */
float e4m3_f32(uint8_t b) {
    const int s = (b >> 7) & 1, e = (b >> 3) & 15, m = b & 7;
    if (e == 15) return 0.f;  /* the format's NaN; the release never stores it */
    if (e == 0) return (s ? -1.f : 1.f) * (m / 512.f);
    return (s ? -1.f : 1.f) * (1.f + m / 8.f) * std::ldexp(1.f, e - 7);
}

/* The hand decode of the three planes: w[n,k] = e2m1(code) * (e4m3(scale[n,k/16]) * global),
 * the even k in the low nibble of its byte. */
std::vector<double> ref_decode(const std::vector<uint8_t>& codes,
                               const std::vector<uint8_t>& scale, float global, int64_t N,
                               int64_t K) {
    std::vector<double> w((size_t)(N * K));
    for (int64_t n = 0; n < N; ++n)
        for (int64_t k = 0; k < K; ++k)
            w[(size_t)(n * K + k)] = (double)kE2m1[codes[(size_t)(n * (K / 2) + k / 2)] >> (4 * (k & 1)) & 15] *
                                     (double)e4m3_f32(scale[(size_t)(n * (K / 16) + k / 16)]) *
                                     (double)global;
    return w;
}

void load_ref_gemm(const RadKernelInfo** k) {
    const std::string lib = home() + "/kernels/libref.so";
    void* so = dlopen(lib.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!so) ARTIFACT_MISSING(lib + " (does not load: " + std::string(dlerror()) + ")");
    const auto count = (int (*)(void))dlsym(so, "rad_kernel_count");
    const auto at = (const RadKernelInfo* (*)(int))dlsym(so, "rad_kernel_at");
    REQUIRE(count && at);
    for (int i = 0; i < count(); ++i)
        if (std::strcmp(at(i)->name, "ref_gemm_nt_q") == 0) *k = at(i);
    REQUIRE(*k && (*k)->layout && (*k)->relayout && (*k)->unrelayout && (*k)->launch &&
            (*k)->opd_shape);
}

RadTensor tensor(void* d, uint32_t dt, std::initializer_list<int64_t> s) {
    RadTensor t{};
    t.data = d;
    t.dtype = dt;
    for (int64_t e : s) t.shape[t.rank++] = e;
    int64_t st = 1;
    for (int i = (int)t.rank - 1; i >= 0; --i) {
        t.stride[i] = st;
        st *= t.shape[i];
    }
    return t;
}

/* The draws: every e2m1 code, the e4m3-exact scales, a non-unit global, integer activations
 * exact in bf16. */
void draw_planes(std::vector<uint8_t>& codes, std::vector<uint8_t>& scale, float& global,
                 std::vector<uint8_t>& a) {
    static const float kScaleDraw[8] = { 1.f, 2.f, 3.f, 4.f, 0.5f, 1.5f, 2.5f, 3.5f };
    global = 1.25f;
    codes.assign((size_t)(kN * kK / 2), 0);
    scale.assign((size_t)(kN * kK / 16), 0);
    for (int64_t n = 0; n < kN; ++n) {
        for (int64_t k = 0; k < kK / 2; ++k)
            codes[(size_t)(n * (kK / 2) + k)] = (uint8_t)((n * 31 + k * 13) % 16);
        for (int64_t k = 0; k < kK / 16; ++k)
            scale[(size_t)(n * (kK / 16) + k)] =
                (uint8_t)rad_f32_to_fp8e4m3(kScaleDraw[(n + k) % 8]);
    }
    a.assign((size_t)(kM * kK * 2), 0);
    for (int64_t i = 0; i < kM * kK; ++i)
        rad_store_f32(a.data(), RAD_BF16, i, (float)((i * 5) % 9) - 4);
}

RadEncoding nv_enc() {
    RadEncoding e{};
    rad_enc_copy_str(e.scheme, "affine");
    rad_enc_add_plane(&e, "codes", RAD_FP4E2M1, 1, 1);
    rad_enc_add_plane(&e, "scale", RAD_F8E4M3, 1, 16);
    rad_enc_add_plane(&e, "scale.1", RAD_F32, 0, 0);
    return e;
}

void planes_tensors(const std::vector<uint8_t>& codes, const std::vector<uint8_t>& scale,
                    float global, RadTensor pl[3]) {
    /* The storage is function-static so the tensors it addresses outlive the call; the tensor
     * values are rebuilt on every call against the current pointers. */
    static std::vector<uint8_t> cc, ss;
    static float gg = 0.f;
    cc.assign(codes.begin(), codes.end());
    ss.assign(scale.begin(), scale.end());
    gg = global;
    pl[0] = tensor(cc.data(), RAD_FP4E2M1, { kN, kK });
    pl[1] = tensor(ss.data(), RAD_F8E4M3, { kN, kK / 16 });
    pl[2] = tensor(&gg, RAD_F32, { 1 });
}

/* The shape: a bf16 activation with no scale (the fp8a16 side), the e2m1 codes as a byte row,
 * the e4m3 scale as it is stored, a bf16 output, the f32 global in the b_ref slot, a_sum absent. */
TEST(nvfp4a16_shape_describes_the_planes_and_the_bf16_activation) {
    const RadKernelInfo* k = nullptr;
    load_ref_gemm(&k);
    Opts g;
    g.i("M", kM).i("N", kN).i("K", kK).i("group", 16).s("dtype", "nvfp4a16");
    RadOpdDesc d{};
    CHECK_EQ(k->opd_shape(g.data(), g.n(), 0, &d), (int)RAD_OK);
    CHECK_EQ(d.dtype, (uint32_t)RAD_BF16);
    CHECK(d.rank == 2 && d.shape[0] == kM && d.shape[1] == kK);
    CHECK_EQ(k->opd_shape(g.data(), g.n(), 1, &d), (int)RAD_OK);
    CHECK(d.flags & (uint32_t)RAD_OPD_F_ABSENT);
    CHECK_EQ(k->opd_shape(g.data(), g.n(), 2, &d), (int)RAD_OK);
    CHECK_EQ(d.dtype, (uint32_t)RAD_U8);
    CHECK(d.rank == 1 && d.shape[0] == kN * kK / 2);
    CHECK_EQ(k->opd_shape(g.data(), g.n(), 3, &d), (int)RAD_OK);
    CHECK_EQ(d.dtype, (uint32_t)RAD_F8E4M3);
    CHECK(d.rank == 2 && d.shape[0] == kN && d.shape[1] == kK / 16);
    CHECK_EQ(k->opd_shape(g.data(), g.n(), 4, &d), (int)RAD_OK);
    CHECK_EQ(d.dtype, (uint32_t)RAD_BF16);
    CHECK(d.rank == 2 && d.shape[0] == kM && d.shape[1] == kN);
    CHECK_EQ(k->opd_shape(g.data(), g.n(), 5, &d), (int)RAD_OK);
    CHECK(d.flags & (uint32_t)RAD_OPD_F_ABSENT);
    CHECK_EQ(k->opd_shape(g.data(), g.n(), 6, &d), (int)RAD_OK);
    CHECK_EQ(d.dtype, (uint32_t)RAD_F32);
    CHECK(d.rank == 1 && d.shape[0] == 1);
}

/* libref's gemm_nt_q row at nvfp4a16 over the three release planes: its layout takes the codes
 * plane for the weight, refuses to move the e4m3 scale (stored as it is) and the f32 global, and
 * the product is the hand decode's against the bf16 activation, held to the bf16 output
 * rounding. The unrelayout round-trips the stored codes byte for byte. */
void libref_nvfp4_gemm(int64_t M) {
    const RadKernelInfo* k = nullptr;
    load_ref_gemm(&k);
    RadEncoding enc = nv_enc();
    std::vector<uint8_t> codes, scale, a;
    float global = 0.f;
    draw_planes(codes, scale, global, a);
    RadTensor pl[3];
    planes_tensors(codes, scale, global, pl);
    Opts g;
    g.i("M", M).i("N", kN).i("K", kK).i("group", 16).s("dtype", "nvfp4a16");

    const int sel_c[1] = { 0 }, sel_s[1] = { 1 }, sel_g[1] = { 2 };
    /* The layout / relayout / unrelayout hooks take the selected planes, index i = sel[i]
     * (abi/rad_planes.h): one tensor per selected plane, in sel order. */
    const RadTensor pc[1] = { pl[0] }, pg[1] = { pl[2] };
    RadLayout lay{};
    REQUIRE_EQ(k->layout(g.data(), g.n(), 2, &enc, sel_c, pc, 1, &lay), (int)RAD_OK);
    REQUIRE(lay.bytes == kN * kK / 2);
    std::vector<uint8_t> b((size_t)lay.bytes, 0xAB);
    REQUIRE_EQ(k->relayout(g.data(), g.n(), 2, &enc, sel_c, pc, 1, b.data(), lay.bytes),
               (int)RAD_OK);
    CHECK(std::memcmp(b.data(), codes.data(), b.size()) == 0);
    REQUIRE_EQ(k->unrelayout(g.data(), g.n(), 2, &enc, sel_c, b.data(), lay.bytes, pc, 1),
               (int)RAD_OK);
    CHECK(std::memcmp(pc[0].data, codes.data(), codes.size()) == 0);
    RadLayout lay3{};
    CHECK_EQ(k->layout(g.data(), g.n(), 3, &enc, sel_s, pl, 1, &lay3), (int)RAD_E_UNSUPPORTED);
    RadLayout layg{};
    REQUIRE_EQ(k->layout(g.data(), g.n(), 6, &enc, sel_g, pg, 1, &layg), (int)RAD_OK);
    REQUIRE(layg.bytes == 4);
    std::vector<uint8_t> bg(4, 0);
    REQUIRE_EQ(k->relayout(g.data(), g.n(), 6, &enc, sel_g, pg, 1, bg.data(), layg.bytes),
               (int)RAD_OK);
    float g6 = 0.f;
    std::memcpy(&g6, bg.data(), 4);
    CHECK_EQ(g6, global);

    std::vector<double> wd = ref_decode(codes, scale, global, kN, kK);
    std::vector<uint8_t> y((size_t)(M * kN * 2), 0);
    for (int64_t i = 0; i < M * kN; ++i) rad_store_f32(y.data(), RAD_BF16, i, NAN);
    RadTensor t[7] = { tensor(a.data(), RAD_BF16, { M, kK }), RadTensor{},
                       tensor(b.data(), RAD_U8, { (int64_t)b.size() }),
                       tensor(scale.data(), RAD_F8E4M3, { kN, kK / 16 }),
                       tensor(y.data(), RAD_BF16, { M, kN }), RadTensor{},
                       tensor(bg.data(), RAD_F32, { 1 }) };
    RadArgs args{};
    args.t = t;
    args.n_t = 7;
    args.p = g.data();
    args.n_p = g.n();
    REQUIRE_EQ(k->launch(&args, nullptr), (int)RAD_OK);
    double err = 0, mag = 0, smag = 0;
    for (int64_t m = 0; m < M; ++m)
        for (int64_t n = 0; n < kN; ++n) {
            double r = 0, s = 0;
            for (int64_t c = 0; c < kK; ++c) {
                const double t =
                    rad_load_f32(a.data(), RAD_BF16, m * kK + c) * wd[(size_t)(n * kK + c)];
                r += t;
                s += std::fabs(t);
            }
            const double got = rad_load_f32(y.data(), RAD_BF16, m * kN + n);
            CHECK(std::isfinite(got));
            err = std::max(err, std::fabs(got - r));
            mag = std::max(mag, std::fabs(r));
            smag = std::max(smag, s);
        }
    CHECK(mag > 0);
    /* The output is bf16 (the model runs bf16): half a ulp is 2^-9 of the result, and the f32
     * accumulate over K terms adds at most K*2^-23 of the term magnitudes. A decode bug is
     * O(mag), two orders of magnitude above that bound. */
    CHECK(err <= (0x1p-9 + (double)kK * 0x1p-23) * smag);
    std::fprintf(stderr, "    nvfp4a16 M=%lld: max abs err %.3g (mag %.3g)\n", (long long)M, err,
                 mag);
}
TEST(nvfp4a16_libref_gemm_reads_the_planes_as_the_decode_does) {
    libref_nvfp4_gemm(13);
}
TEST(nvfp4a16_libref_gemm_at_one_row) {
    libref_nvfp4_gemm(1);
}

}  /* namespace */
RAD_TEST_MAIN()
