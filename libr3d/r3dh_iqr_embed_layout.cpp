/* Ported from libhalo/halo_iqr_layout.cpp: the shared helpers (lines 33-162, 183-215, 513-526) and
 * embed_lookup's table hooks (693-807), verbatim but for the halo_ -> r3dh_ rename and the tags. The helpers
 * stay in an anonymous namespace so this file links beside #710's r3dh_iqr_layout.cpp. */
#include "r3dh_args.h"
#include "rad_encoding.h"
#include "r3dh_iqr.h"
#include "r3dh_fp8_frag.h"
#include "r3dh_enc.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

using namespace r3dh_iqr;

namespace {

int log2_exact(int64_t v) {
    if (v <= 0 || (v & (v - 1))) return -1;
    int l = 0;
    while (((int64_t)1 << l) < v) ++l;
    return l;
}

int unsigned_bits(uint32_t dt) {
    static const uint32_t kU[] = { RAD_U1, RAD_U2, RAD_U3, RAD_U4, RAD_U5, RAD_U6, RAD_U7, RAD_U8 };
    for (int i = 0; i < 8; ++i)
        if (dt == kU[i]) return i + 1;
    return 0;
}
int signed_bits(uint32_t dt) {
    static const uint32_t kS[] = { RAD_I2, RAD_I3, RAD_I4, RAD_I5, RAD_I6, RAD_I7 };
    for (int i = 0; i < 6; ++i)
        if (dt == kS[i]) return i + 2;
    return 0;
}

/* The scale plane a form reads: one bf16 per [1 x 128], or E4M3 per [1 x 128] under an f32 or bf16
 * second level for the tensor or the row. */
bool scale_form(const RadEncoding* enc, int want_planes, uint32_t* out) {
    const RadEncPlane* sc = rad_enc_plane(enc, "scale");
    const RadEncPlane* s2 = rad_enc_plane(enc, "scale.1");
    /* one f32 a row (block [1 x whole]), with a "scale.col" f32 a [whole x 128] or none */
    if (sc && sc->kind == RAD_PLANE_TILED && sc->block[0] == 1 && sc->block[1] == 0 &&
        sc->dtype == RAD_F32 && !s2) {
        const RadEncPlane* cf = rad_enc_plane(enc, "scale.col");
        if (cf && (cf->kind != RAD_PLANE_TILED || cf->dtype != RAD_F32 || cf->block[0] != 0 ||
                   cf->block[1] != 128))
            return false;
        if (enc->n_planes != want_planes + (cf ? 1 : 0)) return false;
        *out = kRowF32;
        return true;
    }
    if (!sc || sc->kind != RAD_PLANE_TILED || sc->block[0] != 1 || sc->block[1] != 128) return false;
    if (!s2) {
        if (sc->dtype != RAD_BF16 || enc->n_planes != want_planes) return false;
        *out = kBf16;
        return true;
    }
    if (sc->dtype != RAD_F8E4M3 || enc->n_planes != want_planes + 1) return false;
    if (s2->kind != RAD_PLANE_TILED || (s2->dtype != RAD_F32 && s2->dtype != RAD_BF16) ||
        s2->block[1] != 0 || (s2->block[0] != 0 && s2->block[0] != 1))
        return false;
    *out = s2->block[0] == 0 ? kE4m3Tensor : kE4m3Row;
    return true;
}

/* Which IQR form `enc` is at transform `tr`, and the entries its table holds. Int8 codes are not
 * one: the int8 GEMMs read them as they are. */
bool classify(const RadEncoding* enc, const char* tr, Form* f, int64_t* entries) {
    *f = Form{};
    *entries = 0;
    if (!enc || std::strncmp(enc->transform, tr, RAD_ENC_STR) != 0) return false;
    const RadEncPlane& cp = enc->plane[0];
    if (std::strncmp(cp.role, "codes", RAD_ENC_STR) != 0) return false;
    if (rad_enc_is(enc, "trellis")) {
        const RadEncPlane* tp = rad_enc_plane(enc, "trellis");
        /* tcq_code=mad: A and B beside the table, the values computed where they are read */
        const RadEncPlane* mp = rad_enc_plane(enc, "trellis.mad");
        const int b = unsigned_bits(cp.dtype);
        uint32_t sc = 0;
        if (!tp || !b || cp.block[0] != 1 || cp.block[1] != 1 || !scale_form(enc, mp ? 4 : 3, &sc))
            return false;
        if (mp && (mp->kind != RAD_PLANE_TABLE || mp->dtype != RAD_U32 || mp->extent[0] != 2 ||
                   mp->extent[1] != 1))
            return false;
        const int L = log2_exact(tp->extent[0]);
        const int lrun = log2_exact(tp->block[0]);
        const int lrb = tp->block[1] > 1 ? log2_exact(tp->block[1]) : 0;
        /* A table's values are read from LDS (16 KiB at L = 14), a computed code's from none; a run
         * is whole 16-row tiles. */
        if (tp->kind != RAD_PLANE_TABLE || tp->dtype != RAD_I8 || tp->extent[1] != 1 || L <= b ||
            L > (mp ? 16 : 14) || lrun < 4 || lrb < 0 || lrb > lrun)
            return false;
        f->kind = mp ? kTrellisMad : kTrellis; f->bits = (uint32_t)b; f->L = (uint32_t)L; f->lrun = (uint32_t)lrun;
        f->lrb = (uint32_t)lrb; f->scale = sc;
        *entries = tp->extent[0];
        return span(*f) <= 16;
    }
    if (!rad_enc_is(enc, "affine")) return false;
    uint32_t sc = 0;
    if (cp.block[0] != 1) return false;
    /* A vector grid: one code a V-vector (V 2 or 4: a lane's four columns hold whole vectors), an i8
     * table of V-vectors. */
    if (cp.block[1] > 1) {
        const RadEncPlane* gr = rad_enc_plane(enc, "grid");
        const int b = unsigned_bits(cp.dtype) ? unsigned_bits(cp.dtype)
                    : cp.dtype == RAD_U9 ? 9 : cp.dtype == RAD_U10 ? 10 : cp.dtype == RAD_U11 ? 11
                    : cp.dtype == RAD_U12 ? 12 : 0;
        const int lv = log2_exact(cp.block[1]);
        if (!gr || !b || lv < 1 || lv > 2 || !scale_form(enc, 3, &sc) || sc != kBf16 ||
            gr->kind != RAD_PLANE_TABLE || gr->dtype != RAD_I8 || gr->extent[1] != cp.block[1] ||
            gr->extent[0] < 1 || gr->extent[0] > ((int64_t)1 << b) ||
            ((int64_t)1 << b) * cp.block[1] > 16384)
            return false;
        f->kind = kGrid; f->bits = (uint32_t)b; f->lv = (uint32_t)lv; f->scale = kBf16;
        *entries = gr->extent[0];
        return true;
    }
    if (const int b = signed_bits(cp.dtype)) {
        if (!scale_form(enc, 2, &sc) || sc != kBf16) return false;
        f->kind = kSigned; f->bits = (uint32_t)b;
        return true;
    }
    const int b = unsigned_bits(cp.dtype);
    /* eight bits only under a zero: the embedding's u8 table (no GEMM form takes it) */
    if (!b || b > 8 || (b == 8 && !rad_enc_plane(enc, "zero"))) return false;
    if (const RadEncPlane* zp = rad_enc_plane(enc, "zero")) {
        if (!scale_form(enc, 3, &sc) || sc != kBf16 || !unsigned_bits(zp->dtype) ||
            zp->block[0] != 1 || zp->block[1] != 128)
            return false;
        f->kind = kZero; f->bits = (uint32_t)b;
        return true;
    }
    if (const RadEncPlane* tp = rad_enc_plane(enc, "table")) {
        if (!scale_form(enc, 3, &sc) || sc != kBf16 || tp->kind != RAD_PLANE_TABLE ||
            tp->dtype != RAD_I8 || tp->extent[0] != 1 || tp->extent[1] < 2 ||
            tp->extent[1] > ((int64_t)1 << b))
            return false;
        f->kind = kTable; f->bits = (uint32_t)b;
        *entries = tp->extent[1];
        return true;
    }
    return false;
}
void lfill(RadLayout* out, const char* tag, uint32_t dt, long long d0, long long d1,
           long long bytes) {
    std::memset(out, 0, sizeof(*out));
    out->tag = tag;
    out->dtype = dt;
    out->rank = 2;
    out->shape[0] = d0;
    out->shape[1] = d1;
    out->align = 256;
    out->bytes = bytes;
}

/* The selected planes by role. */
struct Planes {
    const RadTensor *codes = nullptr, *aux = nullptr, *scale = nullptr, *scale2 = nullptr,
                    *mad = nullptr, *colf = nullptr;
};
bool planes_of(const RadEncoding* enc, const int* sel, const RadTensor* pl, int n, Planes* o) {
    if (!sel || !pl) return false;
    for (int i = 0; i < n; ++i) {
        const char* r = r3dh_enc::role(enc, sel, i);
        if (!std::strncmp(r, "codes", RAD_ENC_STR)) o->codes = &pl[i];
        else if (!std::strncmp(r, "scale", RAD_ENC_STR)) o->scale = &pl[i];
        else if (!std::strncmp(r, "scale.1", RAD_ENC_STR)) o->scale2 = &pl[i];
        else if (!std::strncmp(r, "trellis.mad", RAD_ENC_STR)) o->mad = &pl[i];
        else if (!std::strncmp(r, "scale.col", RAD_ENC_STR)) o->colf = &pl[i];
        else if (!std::strncmp(r, "zero", RAD_ENC_STR) || !std::strncmp(r, "table", RAD_ENC_STR) ||
                 !std::strncmp(r, "grid", RAD_ENC_STR) || !std::strncmp(r, "trellis", RAD_ENC_STR))
            o->aux = &pl[i];
        else return false;
    }
    return true;
}
/* ---- scales --------------------------------------------------------------------------------- */

/* The bf16 bits of a row's scale for block kb: the plane's own, or the E4M3 times its second level
 * rounded to nearest even (libquant's grid_tcq_settle). */
uint16_t own_scale(const Form& f, const Planes& v, long long r, long long kb) {
    if (f.scale == kBf16) return ((const uint16_t*)r3dh_enc::row(*v.scale, r))[kb];
    const uint8_t e = r3dh_enc::row(*v.scale, r)[kb];
    const float s2 = rad_load_f32(v.scale2->data, v.scale2->dtype, f.scale == kE4m3Row ? r : 0);
    const float x = s2 * rad_fp8e4m3_to_f32(e);
    uint32_t u;
    std::memcpy(&u, &x, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}
}  /* namespace */
/* ==================================================================== embed_lookup's table
 *
 * The rows as the container stores them (r3dh_iqr.h's embed_off): only the gather's handful of rows
 * a step are decoded, so nothing is reordered, and nothing is widened. A plain bf16 table is the
 * bf16 gather's. */
namespace {
enum { EL_WTE = 1 };

int embed_view(const RadParam* p, int n_p, int operand, const RadEncoding* enc, const int* sel,
               const RadTensor* pl, int n, Form* f, int64_t* entries, Planes* v, long long* rows,
               long long* dim) {
    if (operand != EL_WTE) return RAD_E_UNSUPPORTED;
    *rows = r3dh_pgeti_or(p, n_p, "n_vocab", 0);
    *dim = r3dh_pgeti_or(p, n_p, "n_embd", 0);
    if (*rows <= 0 || *dim <= 0 || *dim % 128) return RAD_E_SHAPE;
    if (!enc || rad_enc_is(enc, "plain")) return RAD_E_DTYPE;
    const bool rot = !std::strncmp(enc->transform, "fwht128", RAD_ENC_STR);
    /* The int8 grid (int8 codes under a bf16 scale per row and 128 columns) is the signed form at
     * eight bits here. classify() leaves int8 codes to the GEMMs' own int8 forms, so the table's
     * form is named before it. */
    const RadEncPlane& cp = enc->plane[0];
    uint32_t sc = 0;
    if (!std::strncmp(cp.role, "codes", RAD_ENC_STR) && cp.dtype == RAD_I8 &&
        rad_enc_is(enc, "affine") && (rot || enc->transform[0] == '\0') &&
        cp.block[0] == 1 && cp.block[1] == 1 &&
        scale_form(enc, 2, &sc) && sc == kBf16) {
        *f = Form{};
        *entries = 0;
        f->kind = kSigned;
        f->bits = 8;
    } else if (!classify(enc, rot ? "fwht128" : "", f, entries)) {
        return RAD_E_DTYPE;
    }
    f->rot = rot ? 1u : 0u;
    if (!embed_built(word(*f))) return RAD_E_DTYPE;
    if (!planes_of(enc, sel, pl, n, v) || !v->codes || !v->scale) return RAD_E_SHAPE;
    if ((f->kind != kSigned) != (v->aux != nullptr)) return RAD_E_SHAPE;
    if ((f->scale != kBf16) != (v->scale2 != nullptr)) return RAD_E_SHAPE;
    const long long nkb = *dim / 128;
    if (!r3dh_enc::dims(*v->codes, *rows, code_cols(*f, *dim)) ||
        !r3dh_enc::dims(*v->scale, *rows, nkb))
        return RAD_E_SHAPE;
    if (f->kind == kTrellis && *rows % (1ll << f->lrun)) return RAD_E_SHAPE;
    if (f->kind == kZero && !r3dh_enc::dims(*v->aux, *rows, nkb)) return RAD_E_SHAPE;
    return RAD_OK;
}
}  /* namespace */

extern "C" int r3dh_rad_layout_iqr_embed(const RadParam* p, int n_p, int operand,
                                        const RadEncoding* enc, const int* sel, const RadTensor* pl,
                                        int n, RadLayout* out) {
    if (!out) return RAD_E_INVAL;
    Form f;
    int64_t entries = 0;
    Planes v;
    long long rows = 0, dim = 0;
    const int rc = embed_view(p, n_p, operand, enc, sel, pl, n, &f, &entries, &v, &rows, &dim);
    if (rc != RAD_OK) return rc;
    lfill(out, "r3dh.iqr.embed", R3DH_DT_IQR_W | word(f), rows, dim, embed_off(f, rows, dim).bytes);
    return RAD_OK;
}

extern "C" int r3dh_rad_relayout_iqr_embed(const RadParam* p, int n_p, int operand,
                                          const RadEncoding* enc, const int* sel,
                                          const RadTensor* pl, int n, void* dst,
                                          int64_t dst_bytes) {
    Form f;
    int64_t entries = 0;
    Planes v;
    long long rows = 0, dim = 0;
    const int rc = embed_view(p, n_p, operand, enc, sel, pl, n, &f, &entries, &v, &rows, &dim);
    if (rc != RAD_OK) return rc;
    const EmbedOff o = embed_off(f, rows, dim);
    if (dst_bytes != o.bytes || !v.codes->data || !v.scale->data || (v.aux && !v.aux->data) ||
        (v.scale2 && !v.scale2->data))
        return RAD_E_SHAPE;
    uint8_t* d = (uint8_t*)dst;
    const long long nkb = dim / 128, crow = rad_dtype_bytes(v.codes->dtype, v.codes->shape[1]);
    if (crow != o.codes_row) return RAD_E_SHAPE;
    /* The codes are copied whole; only what follows them is cleared first. */
    std::memcpy(d, v.codes->data, (size_t)(rows * crow));
    if (dst_bytes > rows * crow) std::memset(d + rows * crow, 0, (size_t)(dst_bytes - rows * crow));
    uint8_t* aux = d + o.aux;
    if (f.kind == kTable || f.kind == kGrid || f.kind == kTrellis) {
        const long long na = f.kind == kGrid ? entries << f.lv : entries;
        const int8_t* t = (const int8_t*)v.aux->data;
        for (long long i = 0; i < na; ++i)
            if (t[i] < -127) return RAD_E_FORMAT;
        std::memcpy(aux, t, (size_t)na);
    } else if (f.kind == kZero) {
        const int zb = unsigned_bits(v.aux->dtype);
        for (long long r = 0; r < rows; ++r)
            for (long long kb = 0; kb < nkb; ++kb)
                aux[r * nkb + kb] = (uint8_t)rad_load_bits(r3dh_enc::row(*v.aux, r), zb, kb);
    }
    const long long sb = f.scale == kBf16 ? 2 : 1;
    for (long long r = 0; r < rows; ++r)
        std::memcpy(d + o.sc + r * nkb * sb, r3dh_enc::row(*v.scale, r), (size_t)(nkb * sb));
    if (f.scale != kBf16) {
        float* s2 = (float*)(d + o.s2);
        for (long long r = 0; r < (f.scale == kE4m3Row ? rows : 1); ++r)
            s2[r] = rad_load_f32(v.scale2->data, v.scale2->dtype, r);
    }
    if (f.lrb) {
        uint16_t* bp = (uint16_t*)(d + o.blk);
        const long long rb = 1ll << f.lrb;
        for (long long b = 0; b < rows / rb; ++b)
            for (long long kb = 0; kb < nkb; ++kb) {
                uint16_t m = 0;
                for (long long r = b * rb; r < b * rb + rb; ++r) m = std::max(m, own_scale(f, v, r, kb));
                bp[b * nkb + kb] = m;
            }
    }
    return RAD_OK;
}
