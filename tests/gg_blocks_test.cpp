/* gg_blocks_test.cpp -- the GGUF block types as planes and as stored blocks, byte for byte.
 *
 * For every type the GGUF MoE family reads (q8_0, q5_K, q6_K, iq4_nl, iq2_xxs, iq1_s, iq3_xxs):
 * random legal blocks (with block scales at their edges: 0, -0, a subnormal, the largest F16) are
 * unpacked into libquant's canonical planes, laid out by libr4d's GGUF layout hooks, and compared
 * byte for byte with the blocks they came from; both sides are also decoded by libquant's
 * dequantize_row_<type> and the floats are compared bit for bit. Pure host: no card, no container.
 *
 * The test also pins the type registry: a type the family advertises must be in libquant's
 * PlaneKind table with the block values/bytes the family's table says.
 */
#include "r4d_plugin.h"

#include "lq_ggml_dequant.h"
#include "lq_ggml_planes.h"
#include "lq_ggml_port.h"
#include "gg_independent_decode.h"

#include "rad_encoding.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

using namespace lq::ggml;

/* Round to bf16 the way the engine's activation path does (nearest even), so the dot below reads
 * the values the kernels would. */
uint16_t f2bf(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x40u);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
float bf2f(uint16_t b) {
    const uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

struct TypeCase {
    const char* name;
    uint32_t type;
    int qk;
    int bb;
};

const TypeCase kCases[] = {
    { "q8_0", GGML_TYPE_Q8_0, 32, 34 },
    { "q5_K", GGML_TYPE_Q5_K, 256, 176 },
    { "q6_K", GGML_TYPE_Q6_K, 256, 210 },
    { "iq4_nl", GGML_TYPE_IQ4_NL, 32, 18 },
    { "iq2_xxs", GGML_TYPE_IQ2_XXS, 256, 66 },
    { "iq1_s", GGML_TYPE_IQ1_S, 256, 50 },
    { "iq3_xxs", GGML_TYPE_IQ3_XXS, 256, 98 },
};

/* Block scales at the edges: +0, -0, a subnormal, the largest finite F16. */
const uint16_t kEdgeScales[] = { 0x0000, 0x8000, 0x0001, 0x7bff };

/* The scale a block type carries, set to `v`. The block layouts are lq_ggml_port.h's. */
void set_scale(uint32_t type, uint8_t* blk, uint16_t v) {
    switch (type) {
    case GGML_TYPE_Q8_0: ((block_q8_0*)blk)->d = v; break;
    case GGML_TYPE_Q5_K:
        ((block_q5_K*)blk)->d = v;
        ((block_q5_K*)blk)->dmin = v;
        break;
    case GGML_TYPE_Q6_K: ((block_q6_K*)blk)->d = v; break;
    case GGML_TYPE_IQ4_NL: ((block_iq4_nl*)blk)->d = v; break;
    case GGML_TYPE_IQ2_XXS: ((block_iq2_xxs*)blk)->d = v; break;
    case GGML_TYPE_IQ1_S: ((block_iq1_s*)blk)->d = v; break;
    case GGML_TYPE_IQ3_XXS: ((block_iq3_xxs*)blk)->d = v; break;
    default: break;
    }
}

bool one_case(const TypeCase& c, int rows, int cols, std::mt19937& rng) {
    using namespace lq::ggml;

    const PlaneKind* k = plane_kind(c.type);
    if (!k || k->block != c.qk || k->block_bytes != (size_t)c.bb) {
        std::printf("  %-8s registry: plane_kind %s (block %lld, bytes %zu)\n", c.name,
                    k ? k->name : "missing", k ? (long long)k->block : 0, k ? k->block_bytes : 0);
        return false;
    }

    const int nb = cols / c.qk;
    const size_t rowb = (size_t)nb * c.bb;
    std::vector<uint8_t> blocks((size_t)rows * rowb);
    for (size_t i = 0; i < blocks.size(); ++i) blocks[i] = (uint8_t)rng();
    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < nb; ++b) {
            uint8_t* blk = blocks.data() + (size_t)r * rowb + (size_t)b * c.bb;
            set_scale(c.type, blk, kEdgeScales[((size_t)r * (size_t)nb + (size_t)b) % 4]);
        }
    }

    RadEncoding enc = encoding_of((ggml_type)c.type);
    std::vector<std::vector<uint8_t>> bufs((size_t)enc.n_planes);
    std::vector<RadTensor> planes((size_t)enc.n_planes);
    std::vector<int> sel((size_t)enc.n_planes);
    void* tables[RAD_ENC_MAX_PLANES] = {};
    for (int i = 0; i < enc.n_planes; ++i) {
        int64_t pr = 0, pc = 0;
        rad_enc_plane_dims(&enc.plane[i], rows, cols, &pr, &pc);
        bufs[(size_t)i].assign((size_t)rad_enc_plane_bytes(&enc.plane[i], rows, cols), 0);
        RadTensor t{};
        t.data = bufs[(size_t)i].data();
        t.dtype = enc.plane[i].dtype;
        t.rank = 2;
        t.shape[0] = pr;
        t.shape[1] = pc;
        t.stride[0] = pc;
        t.stride[1] = 1;
        planes[(size_t)i] = t;
        sel[(size_t)i] = i;
        if (enc.plane[i].kind == RAD_PLANE_TABLE) tables[i] = bufs[(size_t)i].data();
    }
    write_shared((ggml_type)c.type, enc, tables);

    for (int r = 0; r < rows; ++r) {
        uint8_t* rowp[RAD_ENC_MAX_PLANES] = {};
        for (int i = 0; i < enc.n_planes; ++i) {
            if (enc.plane[i].kind == RAD_PLANE_TABLE) continue;
            const int64_t prow = planes[(size_t)i].shape[1];
            rowp[i] = bufs[(size_t)i].data() + (size_t)r * (size_t)rad_enc_row_bytes(enc.plane[i].dtype, prow);
        }
        k->unpack(blocks.data() + (size_t)r * rowb, nb, rowp);
    }

    RadParam ps[4] = { RAD_STR("type", c.name), RAD_STR("dtype", "bf16"), RAD_INT("N", rows),
                       RAD_INT("K", cols) };
    RadLayout lay{};
    const int rc = r4d_moe_ggml_layout(ps, 4, 1, &enc, sel.data(), planes.data(), enc.n_planes, &lay);
    if (rc != RAD_OK || lay.bytes != (int64_t)((size_t)rows * rowb)) {
        std::printf("  %-8s layout: rc %d, bytes %lld (want %zu)\n", c.name, rc,
                    (long long)lay.bytes, (size_t)rows * rowb);
        return false;
    }
    std::vector<uint8_t> dst((size_t)lay.bytes);
    const int rr = r4d_moe_ggml_relayout(ps, 4, 1, &enc, sel.data(), planes.data(), enc.n_planes,
                                          dst.data(), (int64_t)dst.size());
    if (rr != RAD_OK) {
        std::printf("  %-8s relayout: rc %d\n", c.name, rr);
        return false;
    }
    if (std::memcmp(dst.data(), blocks.data(), (size_t)rows * rowb) != 0) {
        std::printf("  %-8s relayout: bytes differ\n", c.name);
        return false;
    }

    const DequantFn fn = dequant_of(c.type);
    if (!fn) {
        std::printf("  %-8s dequant: no reader\n", c.name);
        return false;
    }
    std::vector<float> a((size_t)rows * cols), b((size_t)rows * cols);
    for (int r = 0; r < rows; ++r) {
        fn(blocks.data() + (size_t)r * rowb, a.data() + (size_t)r * cols, cols);
        fn(dst.data() + (size_t)r * rowb, b.data() + (size_t)r * cols, cols);
    }
    if (std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) != 0) {
        std::printf("  %-8s dequant: floats differ\n", c.name);
        return false;
    }

    /* A second decoder, independent of libquant's reader, over the same blocks. It has to agree
     * with the reader (and with the relayout's bytes) before the double dot below can call itself
     * an oracle. */
    std::vector<double> ind((size_t)rows * cols);
    for (int r = 0; r < rows; ++r) {
        ggind::decode(c.type, blocks.data() + (size_t)r * rowb,
                      ind.data() + (size_t)r * (size_t)cols, cols);
    }
    double ind_rel = 0.0;
    for (int r = 0; r < rows; ++r) {
        for (int k = 0; k < cols; ++k) {
            const double want = ind[(size_t)r * (size_t)cols + (size_t)k];
            const double got = (double)a[(size_t)r * (size_t)cols + (size_t)k];
            const double scale = std::fabs(want) + 1e-9;
            const double rel = std::fabs(want - got) / scale;
            if (rel > ind_rel) ind_rel = rel;
        }
    }
    if (ind_rel > 1e-6) {
        std::printf("  %-8s independent decode: max rel %.3e vs reader\n", c.name, ind_rel);
        return false;
    }

    /* The independently decoded row dotted against a bf16-rounded activation, in f32 and in
     * double: the double sum is the CPU oracle for the accumulation the matrix kernel must
     * reproduce; it is host-only and does not open a device. */
    std::vector<float> x((size_t)cols);
    for (int k = 0; k < cols; ++k) {
        const float v = (float)((int)(rng() % 2001) - 1000) / 1000.0f;
        x[(size_t)k] = bf2f(f2bf(v));
    }
    double max_rel = 0.0;
    for (int r = 0; r < rows; ++r) {
        const double* wr = ind.data() + (size_t)r * (size_t)cols;
        const float* wf = a.data() + (size_t)r * (size_t)cols;
        double want = 0.0;
        float got = 0.0f;
        for (int k = 0; k < cols; ++k) {
            want += wr[k] * (double)x[(size_t)k];
            got += wf[k] * x[(size_t)k];
        }
        if (std::isfinite(want) && std::isfinite(got) && want != 0.0) {
            const double rel = std::fabs(want - (double)got) / std::fabs(want);
            if (rel > max_rel) max_rel = rel;
        }
    }
    if (max_rel > 1e-4) {
        std::printf("  %-8s dot: f32 vs double rel %.3e\n", c.name, max_rel);
        return false;
    }

    std::printf("  %-8s PASS (rows %d, K %d, blocks %zu, dot %.1e)\n", c.name, rows, cols,
                (size_t)rows * rowb >> 6, max_rel);
    return true;
}

}  // namespace

int main() {
    std::mt19937 rng(1234);
    int fail = 0;
    for (const TypeCase& c : kCases) {
        for (int mult : { 1, 4, 10 }) {
            const int cols = c.qk * mult;
            for (int rows : { 1, 7 }) {
                if (!one_case(c, rows, cols, rng)) ++fail;
            }
        }
    }
    std::printf("gg_blocks_test: %d case(s) failed\n", fail);
    return fail == 0 ? 0 : 1;
}
