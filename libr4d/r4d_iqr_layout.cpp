/* r4d_iqr_layout.cpp -- the IQR weights' stored form (r4d_iqr.h) from a container's planes, and
 * back. Pure host C++, as r4d_fp8_layout.cpp.
 *
 * The weight buffer is the codes reordered into lane segments plus the form's table or zero plane;
 * the scale buffer is the scale plane in tile-major order, with its second level and, on a tcq_rb
 * trellis, the block scale B each block of rows is read at. Every bit of the codes is kept and
 * nothing is widened: VRAM holds a B-bit weight in B bits. The relayout refuses (RAD_E_FORMAT) a
 * code no entry answers and a value outside the int8 grid's -127..127, which no kernel could
 * read. */

#include "r4d_plugin.h"
#include "r4d_iqr.h"
#include "r4d_fp8_frag.h"
#include "r4d_enc.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>

using namespace r4d_iqr;

/* Operand indices of `gemm_nt_q` (r4d_rows.cpp). */
enum { IL_B = 2, IL_BSCALE = 3, IL_BREF = 6 };

/* `b_ref` (IL_BREF): a row-slab linear's gather index (int16 [N] read as uint16: the column of the
 * slabs' concatenation each output column takes, gather_cols3's), stored inverted -- int32 [N], the
 * output column of each concatenated row -- so each slab's GEMM writes its rows into the linear's
 * output in place, from its `slab_off`, with no gather after it. Every slab reads the same bytes. */
static int slab_map_planes(const RadTensor* pl, int n, int64_t* nf) {
    if (!pl || n != 1 || pl[0].dtype != RAD_I16) return RAD_E_DTYPE;
    *nf = r4d_numel(&pl[0]);
    return *nf > 0 && *nf <= 65536 ? RAD_OK : RAD_E_SHAPE;
}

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
 * second level for the tensor or the row. `rs16` (a trellis's caller) takes whether a row-scaled
 * form's rows are halves; without it such a plane is no form. */
bool scale_form(const RadEncoding* enc, int want_planes, uint32_t* out, uint32_t* rs16 = nullptr) {
    const RadEncPlane* sc = rad_enc_plane(enc, "scale");
    const RadEncPlane* s2 = rad_enc_plane(enc, "scale.1");
    if (rs16) *rs16 = 0;
    /* one f32 a row (block [1 x whole]), with a "scale.col" f32 a [whole x 128] or none; or one
     * half a row beside its "scale.col", which holds the power of two a writer took out of the
     * rows' scales to keep them where a half is exact to eleven bits */
    if (sc && sc->kind == RAD_PLANE_TILED && sc->block[0] == 1 && sc->block[1] == 0 &&
        (sc->dtype == RAD_F32 || sc->dtype == RAD_F16) && !s2) {
        const RadEncPlane* cf = rad_enc_plane(enc, "scale.col");
        if (cf && (cf->kind != RAD_PLANE_TILED || cf->dtype != RAD_F32 || cf->block[0] != 0 ||
                   cf->block[1] != 128))
            return false;
        if (sc->dtype == RAD_F16 && (!rs16 || !cf)) return false;
        if (enc->n_planes != want_planes + (cf ? 1 : 0)) return false;
        *out = kRowF32;
        if (rs16) *rs16 = sc->dtype == RAD_F16 ? 1u : 0u;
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
        /* tcq_x: four rows' top bits, one u<X> element a column */
        const RadEncPlane* xp = rad_enc_plane(enc, "codes.x");
        const int b = unsigned_bits(cp.dtype), X = xp ? unsigned_bits(xp->dtype) : 0;
        if (xp && (X < 1 || X > 3 || xp->kind != RAD_PLANE_TILED || xp->block[0] != 4 ||
                   xp->block[1] != 1 || b + 1 > 8))
            return false;
        uint32_t sc = 0, rs16 = 0;
        if (!tp || !b || cp.block[0] != 1 || cp.block[1] != 1 ||
            !scale_form(enc, (mp ? 4 : 3) + (xp ? 1 : 0), &sc, &rs16))
            return false;
        if (mp && (mp->kind != RAD_PLANE_TABLE || mp->dtype != RAD_U32 || mp->extent[0] != 2 ||
                   mp->extent[1] != 1))
            return false;
        /* a computed code's table plane may be the marker [1, L] (libquant from 2026-11-03): its state bits,
         * the values computed from A and B; otherwise the 2^L values themselves */
        const bool marker = mp && tp && tp->extent[0] == 1 && tp->extent[1] > 1;
        const int L = !tp ? -1 : marker ? (int)tp->extent[1] : log2_exact(tp->extent[0]);
        const int lrun = log2_exact(tp->block[0]);
        const int lrb = tp->block[1] > 1 ? log2_exact(tp->block[1]) : 0;
        /* A table's values are read from LDS (16 KiB at L = 14), a computed code's from none; a run
         * is whole 16-row tiles. */
        if (tp->kind != RAD_PLANE_TABLE || tp->dtype != RAD_I8 || (!marker && tp->extent[1] != 1) || L <= b ||
            L > (mp ? 20 : 14) || lrun < 4 || lrb < 0 || lrb > lrun)
            return false;
        f->kind = mp ? kTrellisMad : kTrellis; f->bits = (uint32_t)b; f->L = (uint32_t)L; f->lrun = (uint32_t)lrun;
        f->lrb = (uint32_t)lrb; f->scale = sc; f->lv = (uint32_t)X; f->rs16 = rs16;
        *entries = marker ? 0 : tp->extent[0];      /* the table's values a plane holds: none for the marker */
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
    if (!b || b > 7) return false;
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

struct Geom { long long N, K, nkb; };

int geom(const RadParam* p, int n_p, Geom* g) {
    g->N = r4d_pgeti_or(p, n_p, "N", 0);
    g->K = r4d_pgeti_or(p, n_p, "K", 0);
    if (g->N <= 0 || g->K <= 0) return RAD_E_SHAPE;
    if (r4d_pgeti_or(p, n_p, "group", 128) != 128) return RAD_E_SHAPE;
    if (g->N % 16 || g->K % 128) return RAD_E_SHAPE;
    g->nkb = g->K / 128;
    return RAD_OK;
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
                    *mad = nullptr, *colf = nullptr, *xcodes = nullptr;
};
bool planes_of(const RadEncoding* enc, const int* sel, const RadTensor* pl, int n, Planes* o) {
    if (!sel || !pl) return false;
    for (int i = 0; i < n; ++i) {
        const char* r = r4d_enc::role(enc, sel, i);
        if (!std::strncmp(r, "codes", RAD_ENC_STR)) o->codes = &pl[i];
        else if (!std::strncmp(r, "scale", RAD_ENC_STR)) o->scale = &pl[i];
        else if (!std::strncmp(r, "scale.1", RAD_ENC_STR)) o->scale2 = &pl[i];
        else if (!std::strncmp(r, "trellis.mad", RAD_ENC_STR)) o->mad = &pl[i];
        else if (!std::strncmp(r, "scale.col", RAD_ENC_STR)) o->colf = &pl[i];
        else if (!std::strncmp(r, "codes.x", RAD_ENC_STR)) o->xcodes = &pl[i];
        else if (!std::strncmp(r, "zero", RAD_ENC_STR) || !std::strncmp(r, "table", RAD_ENC_STR) ||
                 !std::strncmp(r, "grid", RAD_ENC_STR) || !std::strncmp(r, "trellis", RAD_ENC_STR))
            o->aux = &pl[i];
        else return false;
    }
    return true;
}

/* The weight's form and planes, checked against its geometry. */
int weight_view(const RadParam* p, int n_p, const RadEncoding* enc, const int* sel,
                const RadTensor* pl, int n, Geom* g, Form* f, int64_t* entries, Planes* v) {
    int rc = geom(p, n_p, g);
    if (rc != RAD_OK) return rc;
    const char* d = r4d_pgets(p, n_p, "dtype");
    /* i8a8h, i8a8h32 (the activation's scale per 32 columns), i8a8h32x2 / i8a8hx2 (the two-pass codes at a scale
     * per 32 / 128) and i8a8h32r4 / i8a8hr4 (the four-bit residual): the same rotated weight */
    const bool rot = d && (std::strcmp(d, "i8a8h") == 0 || std::strcmp(d, "i8a8h32") == 0 ||
                           std::strcmp(d, "i8a8h32x2") == 0 || std::strcmp(d, "i8a8hx2") == 0 ||
                           std::strcmp(d, "i8a8h32r4") == 0 || std::strcmp(d, "i8a8hr4") == 0);
    if (!classify(enc, rot ? "fwht128" : "", f, entries) || !built(word(*f))) return RAD_E_DTYPE;
    if (!planes_of(enc, sel, pl, n, v) || !v->codes) return RAD_E_SHAPE;
    const bool aux = f->kind != kSigned;
    if (aux != (v->aux != nullptr) || (f->kind == kTrellisMad) != (v->mad != nullptr))
        return RAD_E_SHAPE;
    if ((is_trellis(f->kind) && f->lv) != (v->xcodes != nullptr) ||
        (v->xcodes && !r4d_enc::dims(*v->xcodes, g->N / 4, g->K)))
        return RAD_E_SHAPE;
    const long long kc = f->kind == kGrid ? g->K >> f->lv : g->K;
    if (!r4d_enc::dims(*v->codes, g->N, kc)) return RAD_E_SHAPE;
    if (is_trellis(f->kind) && g->N % ((long long)1 << f->lrun)) return RAD_E_SHAPE;
    if (f->kind == kZero && !r4d_enc::dims(*v->aux, g->N, g->nkb)) return RAD_E_SHAPE;
    return RAD_OK;
}

/* ---- bits ----------------------------------------------------------------------------------- */

/* `n` <= 57 bits of a plane row from bit `o`. */
inline uint64_t get_bits(const uint8_t* row, long long o, int n) {
    const uint8_t* b = row + (o >> 3);
    const int sh = (int)(o & 7);
    const int bytes = (sh + n + 7) >> 3;
    uint64_t w = 0;
    for (int i = 0; i < bytes; ++i) w |= (uint64_t)b[i] << (8 * i);
    return (w >> sh) & (n == 64 ? ~0ull : ((1ull << n) - 1ull));
}
/* OR `n` <= 57 bits into a zeroed buffer at bit `o`. */
inline void put_bits(uint8_t* dst, long long o, uint64_t v, int n) {
    uint8_t* b = dst + (o >> 3);
    const int sh = (int)(o & 7);
    const int bytes = (sh + n + 7) >> 3;
    v <<= sh;
    for (int i = 0; i < bytes; ++i) b[i] |= (uint8_t)(v >> (8 * i));
}

/* Runs f(lo, hi) over [0, n) in parallel chunks. A model's weights relayout at load, gigabytes of
 * them, so the walk is split over the host's cores. */
template <typename F>
void par_for(long long n, F f) {
    const unsigned hc = std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
    const long long per = std::max(1ll, (n + hc - 1) / hc);
    std::vector<std::thread> th;
    for (long long lo = 0; lo < n; lo += per) th.emplace_back(f, lo, std::min(n, lo + per));
    for (std::thread& t : th) t.join();
}

/* Visits each code of the weight with its row-major position (row r, code column c in the codes
 * plane) and its bit in the stored codes plane: the one definition of r4d_iqr.h's order, walked
 * forwards by the relayout and backwards by the unrelayout. `per_tile(rt, visit)` gives a worker a
 * whole 16-row tile so it can read its rows once. */
template <typename V>
void walk_tile(const Form& f, long long K, long long rt, V visit) {
    const long long nkb = K / 128;
    const long long ub = unit_bytes(f) * 8;
    const int B = (int)f.bits;
    for (long long kb = 0; kb < nkb; ++kb) {
        const long long u0 = (rt * nkb + kb) * ub;
        for (int lane = 0; lane < 32; ++lane) {
            const long long l0 = u0 + (long long)lane * lane_bits(f), k0 = kb * 128 + 4 * lane;
            if (is_trellis(f.kind)) {
                /* stream code q is tile row 15 - q, B or B + 1 bits (tcq_x) */
                const long long cb = col_bits(f);
                for (int e = 0; e < 4; ++e) {
                    long long p = l0 + e * cb;
                    for (int q = 0; q < 16; ++q) {
                        const int w = B + (int)xtra(f.lv, (uint32_t)(15 - q));
                        visit(rt * 16 + 15 - q, k0 + e, p, w);
                        p += w;
                    }
                }
                continue;
            }
            const int per = f.kind == kGrid ? 4 >> f.lv : 4;   /* codes a row */
            for (int r = 0; r < 16; ++r)
                for (int e = 0; e < per; ++e)
                    visit(rt * 16 + r, f.kind == kGrid ? (k0 >> f.lv) + e : k0 + e,
                          l0 + (r * per + e) * B, B);
        }
    }
}

/* The value a decoded code stands for, or a code no entry answers (-1000). */
int scalar_value(const Form& f, const Planes& v, int64_t entries, long long r, long long c,
                 uint32_t code) {
    if (f.kind == kSigned) return (int)(code << (32 - f.bits)) >> (32 - f.bits);
    if (f.kind == kTable)
        return (int64_t)code < entries ? ((const int8_t*)v.aux->data)[code] : -1000;
    if (f.kind == kZero) {
        const int zb = unsigned_bits(v.aux->dtype);
        return (int)code - (int)rad_load_bits(r4d_enc::row(*v.aux, r), zb, c / 128);
    }
    return 0;
}

int weight_relayout(const Form& f, const Geom& g, int64_t entries, const Planes& v, uint8_t* d,
                    int64_t bytes) {
    if (bytes != weight_bytes(f, g.N, g.K) || !v.codes->data) return RAD_E_SHAPE;
    std::memset(d, 0, (size_t)bytes);
    std::atomic<int> bad{ RAD_OK };
    const int B = (int)f.bits;
    const int X = is_trellis(f.kind) ? (int)f.lv : 0;
    par_for(g.N / 16, [&](long long lo, long long hi) {
        for (long long rt = lo; rt < hi; ++rt)
            walk_tile(f, g.K, rt, [&](long long r, long long c, long long bit, int w) {
                uint32_t code = (uint32_t)get_bits(r4d_enc::row(*v.codes, r), c * B, B);
                if (w > B) {        /* tcq_x: its top bit from the four rows' u<X> */
                    const uint32_t x = (uint32_t)get_bits(r4d_enc::row(*v.xcodes, r / 4), c * X, X);
                    code |= ((x >> ((r & 3) * X / 4)) & 1u) << B;
                }
                if (f.kind == kSigned || f.kind == kTable || f.kind == kZero) {
                    const int val = scalar_value(f, v, entries, r, c, code);
                    if (val < -127 || val > 127) bad = RAD_E_FORMAT;
                } else if (f.kind == kGrid && (int64_t)code >= entries) {
                    bad = RAD_E_FORMAT;
                }
                put_bits(d, bit, code, w);
            });
    });
    if (bad != RAD_OK) return bad;
    uint8_t* aux = d + aux_off(f, g.N, g.K);
    if (f.kind == kTrellisMad) {
        /* The kernels compute the values from A and B, so VRAM keeps those alone; a container's full table (an
         * older one) must be that code. */
        if (!v.mad || !v.mad->data) return RAD_E_SHAPE;
        const uint32_t a = ((const uint32_t*)v.mad->data)[0], b = ((const uint32_t*)v.mad->data)[1];
        const int8_t* t = (const int8_t*)v.aux->data;
        for (long long st = 0; st < entries; ++st) {
            const uint32_t h = (((uint32_t)st & 0xFFFFFFu) * (a & 0xFFFFFFu) + b) & 0x3F3F3F3Fu;
            const int q = (int)((h & 0xFFu) + ((h >> 8) & 0xFFu) + ((h >> 16) & 0xFFu) + (h >> 24)) - 126;
            if (q != t[st]) return RAD_E_FORMAT;
        }
        std::memcpy(aux, v.mad->data, 8);
    } else if (f.kind == kTable || f.kind == kGrid || is_trellis(f.kind)) {
        const long long n = f.kind == kTable ? entries
                          : f.kind == kGrid ? entries << f.lv : entries;
        const int8_t* t = (const int8_t*)v.aux->data;
        for (long long i = 0; i < n; ++i)
            if (t[i] < -127 && f.kind != kTable) return RAD_E_FORMAT;
        std::memcpy(aux, t, (size_t)n);
        if (f.kind == kTrellisMad) {
            /* The kernels compute the values from A and B: the stored table must be that code. */
            if (!v.mad || !v.mad->data) return RAD_E_SHAPE;
            const uint32_t a = ((const uint32_t*)v.mad->data)[0], b = ((const uint32_t*)v.mad->data)[1];
            for (long long st = 0; st < n; ++st) {
                const uint32_t h = (((uint32_t)st & 0xFFFFFFu) * (a & 0xFFFFFFu) + b) & 0x3F3F3F3Fu;
                const int q = (int)((h & 0xFFu) + ((h >> 8) & 0xFFu) + ((h >> 16) & 0xFFu) + (h >> 24)) - 126;
                if (q != t[st]) return RAD_E_FORMAT;
            }
            std::memcpy(aux + n, v.mad->data, 8);
        }
    } else if (f.kind == kZero) {
        const int zb = unsigned_bits(v.aux->dtype);
        for (long long r = 0; r < g.N; ++r)
            for (long long kb = 0; kb < g.nkb; ++kb)
                aux[tile_major(r, kb, g.nkb)] = (uint8_t)rad_load_bits(r4d_enc::row(*v.aux, r), zb, kb);
    }
    return RAD_OK;
}

int weight_unrelayout(const Form& f, const Geom& g, int64_t entries, const Planes& v,
                      const uint8_t* s, int64_t bytes) {
    if (bytes != weight_bytes(f, g.N, g.K) || !v.codes->data) return RAD_E_SHAPE;
    const int B = (int)f.bits;
    const long long rb = rad_dtype_bytes(v.codes->dtype, v.codes->shape[1]);
    std::memset(v.codes->data, 0, (size_t)(rb * g.N));
    const int X = is_trellis(f.kind) ? (int)f.lv : 0;
    const long long xb = v.xcodes ? rad_dtype_bytes(v.xcodes->dtype, v.xcodes->shape[1]) : 0;
    if (v.xcodes) std::memset(v.xcodes->data, 0, (size_t)(xb * (g.N / 4)));
    /* a tile's four-row groups are its own: workers on different tiles never share an x byte */
    par_for(g.N / 16, [&](long long lo, long long hi) {
        for (long long rt = lo; rt < hi; ++rt)
            walk_tile(f, g.K, rt, [&](long long r, long long c, long long bit, int w) {
                const uint64_t code = get_bits(s, bit, w);
                put_bits((uint8_t*)v.codes->data + r * rb, c * B, code & ((1ull << B) - 1ull), B);
                if (w > B)
                    put_bits((uint8_t*)v.xcodes->data + (r / 4) * xb, c * X + (r & 3) * X / 4,
                             code >> B, 1);
            });
    });
    const uint8_t* aux = s + aux_off(f, g.N, g.K);
    if (f.kind == kTrellisMad) {
        /* VRAM holds A and B: the container's table plane is rebuilt -- the hash's 2^L values (an older
         * container's full table), or the marker's L zero bytes */
        if (!v.mad || !v.mad->data) return RAD_E_SHAPE;
        std::memcpy(v.mad->data, aux, 8);
        const uint32_t a = ((const uint32_t*)v.mad->data)[0], b = ((const uint32_t*)v.mad->data)[1];
        int8_t* t = (int8_t*)v.aux->data;
        if (entries) {
            for (long long st = 0; st < entries; ++st) {
                const uint32_t h = (((uint32_t)st & 0xFFFFFFu) * (a & 0xFFFFFFu) + b) & 0x3F3F3F3Fu;
                t[st] = (int8_t)((int)((h & 0xFFu) + ((h >> 8) & 0xFFu) + ((h >> 16) & 0xFFu) + (h >> 24)) - 126);
            }
        } else {
            std::memset(t, 0, (size_t)(v.aux->shape[0] * v.aux->shape[1]));
        }
    } else if (f.kind == kTable || f.kind == kGrid || is_trellis(f.kind)) {
        const long long n = f.kind == kGrid ? entries << f.lv : entries;
        std::memcpy(v.aux->data, aux, (size_t)n);
    } else if (f.kind == kZero) {
        const int zb = unsigned_bits(v.aux->dtype);
        const long long zr = rad_dtype_bytes(v.aux->dtype, v.aux->shape[1]);
        std::memset(v.aux->data, 0, (size_t)(zr * g.N));
        for (long long r = 0; r < g.N; ++r)
            for (long long kb = 0; kb < g.nkb; ++kb)
                rad_store_bits((uint8_t*)v.aux->data + r * zr, zb, kb, aux[tile_major(r, kb, g.nkb)]);
    }
    return RAD_OK;
}

/* ---- scales --------------------------------------------------------------------------------- */

/* The bf16 bits of a row's scale for block kb: the plane's own, or the E4M3 times its second level
 * rounded to nearest even (libquant's grid_tcq_settle). */
uint16_t own_scale(const Form& f, const Planes& v, long long r, long long kb) {
    if (f.scale == kBf16) return ((const uint16_t*)r4d_enc::row(*v.scale, r))[kb];
    const uint8_t e = r4d_enc::row(*v.scale, r)[kb];
    const float s2 = rad_load_f32(v.scale2->data, v.scale2->dtype, f.scale == kE4m3Row ? r : 0);
    const float x = s2 * rad_fp8e4m3_to_f32(e);
    uint32_t u;
    std::memcpy(&u, &x, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

int scale_view(const RadParam* p, int n_p, const RadEncoding* enc, const int* sel,
               const RadTensor* pl, int n, Geom* g, Form* f, Planes* v) {
    int rc = geom(p, n_p, g);
    if (rc != RAD_OK) return rc;
    const char* d = r4d_pgets(p, n_p, "dtype");
    const bool rot = d && (std::strcmp(d, "i8a8h") == 0 || std::strcmp(d, "i8a8h32") == 0 ||
                           std::strcmp(d, "i8a8h32x2") == 0 || std::strcmp(d, "i8a8hx2") == 0 ||
                           std::strcmp(d, "i8a8h32r4") == 0 || std::strcmp(d, "i8a8hr4") == 0);
    int64_t entries = 0;
    if (!classify(enc, rot ? "fwht128" : "", f, &entries) || !built(word(*f))) return RAD_E_DTYPE;
    if (!planes_of(enc, sel, pl, n, v) || !v->scale || v->codes || v->aux) return RAD_E_SHAPE;
    if (f->scale == kRowF32) {
        if (v->scale2 || !r4d_enc::dims(*v->scale, g->N, 1)) return RAD_E_SHAPE;
        if (v->colf && !r4d_enc::dims(*v->colf, 1, g->nkb)) return RAD_E_SHAPE;
        if ((rad_enc_plane(enc, "scale.col") != nullptr) != (v->colf != nullptr)) return RAD_E_SHAPE;
        return RAD_OK;
    }
    if ((f->scale != kBf16) != (v->scale2 != nullptr)) return RAD_E_SHAPE;
    if (!r4d_enc::dims(*v->scale, g->N, g->nkb)) return RAD_E_SHAPE;
    if (v->scale2 && (v->scale2->rank != 2 || v->scale2->shape[1] != 1 ||
                      v->scale2->shape[0] != (f->scale == kE4m3Row ? g->N : 1)))
        return RAD_E_SHAPE;
    return RAD_OK;
}

int scale_relayout(const Form& f, const Geom& g, const Planes& v, uint8_t* d, int64_t bytes) {
    if (bytes != scale_bytes(f, g.N, g.K) || !v.scale->data) return RAD_E_SHAPE;
    std::memset(d, 0, (size_t)bytes);
    if (f.scale == kRowF32) {
        float* cf = (float*)(d + cf_off(f, g.N, g.K));
        if (f.rs16) {   /* halves, kept as they are stored */
            if (v.scale->dtype != RAD_F16) return RAD_E_DTYPE;
            uint16_t* rh = (uint16_t*)d;
            for (long long r = 0; r < g.N; ++r) rh[r] = *(const uint16_t*)r4d_enc::row(*v.scale, r);
        } else {
            float* rs = (float*)d;
            for (long long r = 0; r < g.N; ++r) rs[r] = *(const float*)r4d_enc::row(*v.scale, r);
        }
        for (long long kb = 0; kb < g.nkb; ++kb)
            cf[kb] = v.colf ? ((const float*)v.colf->data)[kb] : 1.0f;
        return RAD_OK;
    }
    for (long long r = 0; r < g.N; ++r)
        for (long long kb = 0; kb < g.nkb; ++kb) {
            const long long i = tile_major(r, kb, g.nkb);
            if (f.scale == kBf16) ((uint16_t*)d)[i] = ((const uint16_t*)r4d_enc::row(*v.scale, r))[kb];
            else d[i] = r4d_enc::row(*v.scale, r)[kb];
        }
    if (f.scale != kBf16) {
        float* s2 = (float*)(d + s2_off(f, g.N, g.K));
        const long long n2 = f.scale == kE4m3Row ? g.N : 1;
        for (long long r = 0; r < n2; ++r) s2[r] = rad_load_f32(v.scale2->data, v.scale2->dtype, r);
    }
    if (f.lrb) {
        /* Scales are positive, so their bf16 bits order as the values do. */
        uint16_t* bp = (uint16_t*)(d + blk_off(f, g.N, g.K));
        const long long rb = 1ll << f.lrb;
        for (long long b = 0; b < g.N / rb; ++b)
            for (long long kb = 0; kb < g.nkb; ++kb) {
                uint16_t m = 0;
                for (long long r = b * rb; r < b * rb + rb; ++r) m = std::max(m, own_scale(f, v, r, kb));
                bp[b * g.nkb + kb] = m;
            }
    }
    return RAD_OK;
}

int scale_unrelayout(const Form& f, const Geom& g, const Planes& v, const uint8_t* s,
                     int64_t bytes) {
    if (bytes != scale_bytes(f, g.N, g.K) || !v.scale->data) return RAD_E_SHAPE;
    if (f.scale == kRowF32) {
        const float* rs = (const float*)s;
        const float* cf = (const float*)(s + cf_off(f, g.N, g.K));
        if (f.rs16) {
            const uint16_t* rh = (const uint16_t*)s;
            for (long long r = 0; r < g.N; ++r) *(uint16_t*)((uint8_t*)v.scale->data + r * 2) = rh[r];
        } else
        for (long long r = 0; r < g.N; ++r) *(float*)((uint8_t*)v.scale->data + r * 4) = rs[r];
        if (v.colf)
            for (long long kb = 0; kb < g.nkb; ++kb) ((float*)v.colf->data)[kb] = cf[kb];
        return RAD_OK;
    }
    for (long long r = 0; r < g.N; ++r)
        for (long long kb = 0; kb < g.nkb; ++kb) {
            const long long i = tile_major(r, kb, g.nkb);
            uint8_t* row = (uint8_t*)v.scale->data + r * rad_dtype_bytes(v.scale->dtype, g.nkb);
            if (f.scale == kBf16) ((uint16_t*)row)[kb] = ((const uint16_t*)s)[i];
            else row[kb] = s[i];
        }
    /* The second level is f32 here and may be bf16 in the container; a bf16 one round-trips
     * through f32 exactly. */
    if (f.scale != kBf16) {
        const float* s2 = (const float*)(s + s2_off(f, g.N, g.K));
        const long long n2 = f.scale == kE4m3Row ? g.N : 1;
        for (long long r = 0; r < n2; ++r) {
            if (v.scale2->dtype == RAD_F32) {
                ((float*)v.scale2->data)[r] = s2[r];
            } else {
                uint32_t u;
                std::memcpy(&u, &s2[r], 4);
                ((uint16_t*)v.scale2->data)[r] = (uint16_t)(u >> 16);
            }
        }
    }
    return RAD_OK;
}

}  /* namespace */

/* ==================================================================== the hooks */

extern "C" int r4d_rad_layout_iqr(const RadParam* p, int n_p, int operand, const RadEncoding* enc,
                                  const int* sel, const RadTensor* pl, int n, RadLayout* out) {
    if (!out) return RAD_E_INVAL;
    Geom g;
    Form f;
    Planes v;
    if (operand == IL_B) {
        int64_t entries = 0;
        const int rc = weight_view(p, n_p, enc, sel, pl, n, &g, &f, &entries, &v);
        if (rc != RAD_OK) return rc;
        lfill(out, "r4d.iqr.w", R4D_DT_IQR_W | word(f), g.N, g.K, weight_bytes(f, g.N, g.K));
        return RAD_OK;
    }
    if (operand == IL_BSCALE) {
        const int rc = scale_view(p, n_p, enc, sel, pl, n, &g, &f, &v);
        if (rc != RAD_OK) return rc;
        lfill(out, "r4d.iqr.s", R4D_DT_IQR_S | word(f), g.N, g.nkb, scale_bytes(f, g.N, g.K));
        return RAD_OK;
    }
    if (operand == IL_BREF) {
        int64_t nf = 0;
        const int rc = slab_map_planes(pl, n, &nf);
        if (rc != RAD_OK) return rc;
        lfill(out, "r4d.iqr.slabinv", RAD_I32, nf, 1, nf * 4);
        return RAD_OK;
    }
    return RAD_E_UNSUPPORTED;
}

extern "C" int r4d_rad_relayout_iqr(const RadParam* p, int n_p, int operand,
                                    const RadEncoding* enc, const int* sel, const RadTensor* pl,
                                    int n, void* dst, int64_t dst_bytes) {
    Geom g;
    Form f;
    Planes v;
    if (operand == IL_B) {
        int64_t entries = 0;
        const int rc = weight_view(p, n_p, enc, sel, pl, n, &g, &f, &entries, &v);
        if (rc != RAD_OK) return rc;
        if (v.aux && !v.aux->data) return RAD_E_SHAPE;
        return weight_relayout(f, g, entries, v, (uint8_t*)dst, dst_bytes);
    }
    if (operand == IL_BSCALE) {
        const int rc = scale_view(p, n_p, enc, sel, pl, n, &g, &f, &v);
        if (rc != RAD_OK) return rc;
        if (v.scale2 && !v.scale2->data) return RAD_E_SHAPE;
        return scale_relayout(f, g, v, (uint8_t*)dst, dst_bytes);
    }
    if (operand == IL_BREF) {   /* the gather index inverted; a column named twice or never refuses */
        int64_t nf = 0;
        const int rc = slab_map_planes(pl, n, &nf);
        if (rc != RAD_OK) return rc;
        if (dst_bytes != nf * 4 || !pl[0].data) return RAD_E_SHAPE;
        const uint16_t* src = (const uint16_t*)pl[0].data;
        int32_t* d = (int32_t*)dst;
        for (int64_t q = 0; q < nf; ++q) d[q] = -1;
        for (int64_t j = 0; j < nf; ++j) {
            const int64_t q = src[j];
            if (q >= nf || d[q] != -1) return RAD_E_SHAPE;
            d[q] = (int32_t)j;
        }
        return RAD_OK;
    }
    return RAD_E_UNSUPPORTED;
}

extern "C" int r4d_rad_unrelayout_iqr(const RadParam* p, int n_p, int operand,
                                      const RadEncoding* enc, const int* sel, const void* src,
                                      int64_t src_bytes, const RadTensor* pl, int n) {
    Geom g;
    Form f;
    Planes v;
    if (operand == IL_B) {
        int64_t entries = 0;
        const int rc = weight_view(p, n_p, enc, sel, pl, n, &g, &f, &entries, &v);
        if (rc != RAD_OK) return rc;
        if (v.aux && !v.aux->data) return RAD_E_SHAPE;
        return weight_unrelayout(f, g, entries, v, (const uint8_t*)src, src_bytes);
    }
    if (operand == IL_BSCALE) {
        const int rc = scale_view(p, n_p, enc, sel, pl, n, &g, &f, &v);
        if (rc != RAD_OK) return rc;
        if (v.scale2 && !v.scale2->data) return RAD_E_SHAPE;
        return scale_unrelayout(f, g, v, (const uint8_t*)src, src_bytes);
    }
    return RAD_E_UNSUPPORTED;
}

/* ==================================================================== embed_lookup's table
 *
 * The rows as the container stores them (r4d_iqr.h's embed_off): only the gather's handful of rows
 * a step are decoded, so nothing is reordered, and nothing is widened. A plain bf16 table is the
 * bf16 gather's. */
namespace {
enum { EL_WTE = 1 };

int embed_view(const RadParam* p, int n_p, int operand, const RadEncoding* enc, const int* sel,
               const RadTensor* pl, int n, Form* f, int64_t* entries, Planes* v, long long* rows,
               long long* dim) {
    if (operand != EL_WTE) return RAD_E_UNSUPPORTED;
    *rows = r4d_pgeti_or(p, n_p, "n_vocab", 0);
    *dim = r4d_pgeti_or(p, n_p, "n_embd", 0);
    if (*rows <= 0 || *dim <= 0 || *dim % 128) return RAD_E_SHAPE;
    if (rad_enc_is(enc, "plain")) return RAD_E_DTYPE;
    const bool rot = !std::strncmp(enc->transform, "fwht128", RAD_ENC_STR);
    if (!classify(enc, rot ? "fwht128" : "", f, entries)) return RAD_E_DTYPE;
    f->rot = rot ? 1u : 0u;
    if (!embed_built(word(*f))) return RAD_E_DTYPE;
    if (!planes_of(enc, sel, pl, n, v) || !v->codes || !v->scale) return RAD_E_SHAPE;
    if ((f->kind != kSigned) != (v->aux != nullptr)) return RAD_E_SHAPE;
    if ((f->scale != kBf16) != (v->scale2 != nullptr)) return RAD_E_SHAPE;
    const long long nkb = *dim / 128;
    if (!r4d_enc::dims(*v->codes, *rows, code_cols(*f, *dim)) ||
        !r4d_enc::dims(*v->scale, *rows, nkb))
        return RAD_E_SHAPE;
    if (f->kind == kTrellis && *rows % (1ll << f->lrun)) return RAD_E_SHAPE;
    if (f->kind == kZero && !r4d_enc::dims(*v->aux, *rows, nkb)) return RAD_E_SHAPE;
    return RAD_OK;
}
}  /* namespace */

extern "C" int r4d_rad_layout_iqr_embed(const RadParam* p, int n_p, int operand,
                                        const RadEncoding* enc, const int* sel, const RadTensor* pl,
                                        int n, RadLayout* out) {
    if (!out) return RAD_E_INVAL;
    Form f;
    int64_t entries = 0;
    Planes v;
    long long rows = 0, dim = 0;
    const int rc = embed_view(p, n_p, operand, enc, sel, pl, n, &f, &entries, &v, &rows, &dim);
    if (rc != RAD_OK) return rc;
    lfill(out, "r4d.iqr.embed", R4D_DT_IQR_W | word(f), rows, dim, embed_off(f, rows, dim).bytes);
    return RAD_OK;
}

extern "C" int r4d_rad_relayout_iqr_embed(const RadParam* p, int n_p, int operand,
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
    std::memset(d, 0, (size_t)dst_bytes);
    const long long nkb = dim / 128, crow = rad_dtype_bytes(v.codes->dtype, v.codes->shape[1]);
    if (crow != o.codes_row) return RAD_E_SHAPE;
    std::memcpy(d, v.codes->data, (size_t)(rows * crow));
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
                aux[r * nkb + kb] = (uint8_t)rad_load_bits(r4d_enc::row(*v.aux, r), zb, kb);
    }
    const long long sb = f.scale == kBf16 ? 2 : 1;
    for (long long r = 0; r < rows; ++r)
        std::memcpy(d + o.sc + r * nkb * sb, r4d_enc::row(*v.scale, r), (size_t)(nkb * sb));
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

/* ==================================================================== embed_lookup_vocab's classes
 *
 * Each width class of the table (operand 1 + i) is an embed_lookup_iqr table of its own rows,
 * `rows<i>` with n_embd, stored as that row stores it. The map `vrow` is read as stored: plain
 * i32, refused in any other form. */
namespace {
enum { EV_W0 = 1, EV_MAP = 5 };

void embed_vocab_geom(const RadParam* p, int n_p, int operand, RadParam (&q)[2]) {
    static const char* kRows[] = { "rows0", "rows1", "rows2", "rows3" };
    std::memset(q, 0, sizeof q);
    q[0].key = "n_vocab";
    q[0].kind = RAD_P_INT;
    q[0].ival = r4d_pgeti_or(p, n_p, kRows[operand - EV_W0], 0);
    q[1].key = "n_embd";
    q[1].kind = RAD_P_INT;
    q[1].ival = r4d_pgeti_or(p, n_p, "n_embd", 0);
}
}  /* namespace */

extern "C" int r4d_rad_layout_iqr_embed_vocab(const RadParam* p, int n_p, int operand,
                                              const RadEncoding* enc, const int* sel,
                                              const RadTensor* pl, int n, RadLayout* out) {
    if (operand == EV_MAP)
        return rad_enc_is(enc, "plain") && enc->n_planes == 1 && enc->plane[0].dtype == RAD_I32
                   ? RAD_E_UNSUPPORTED
                   : RAD_E_DTYPE;
    if (operand < EV_W0 || operand >= EV_MAP) return RAD_E_UNSUPPORTED;
    RadParam q[2];
    embed_vocab_geom(p, n_p, operand, q);
    return r4d_rad_layout_iqr_embed(q, 2, EL_WTE, enc, sel, pl, n, out);
}

extern "C" int r4d_rad_relayout_iqr_embed_vocab(const RadParam* p, int n_p, int operand,
                                                const RadEncoding* enc, const int* sel,
                                                const RadTensor* pl, int n, void* dst,
                                                int64_t dst_bytes) {
    if (operand < EV_W0 || operand >= EV_MAP) return RAD_E_UNSUPPORTED;
    RadParam q[2];
    embed_vocab_geom(p, n_p, operand, q);
    return r4d_rad_relayout_iqr_embed(q, 2, EL_WTE, enc, sel, pl, n, dst, dst_bytes);
}

/* ==================================================================== logits_gemm's head
 *
 * The rows of r4d_iqr.h's lm form: the container's packed codes and the row's scales, the table
 * after the last row. A reorder of the stored bytes, so it inverts. */
namespace {
enum { LG_W = 1 };

int lm_view(const RadParam* p, int n_p, int operand, const RadEncoding* enc, const int* sel,
            const RadTensor* pl, int n, Form* f, int64_t* entries, Planes* v, long long* rows,
            long long* dim) {
    if (operand != LG_W) return RAD_E_UNSUPPORTED;
    *rows = r4d_pgeti_or(p, n_p, "n_vocab", 0);
    *dim = r4d_pgeti_or(p, n_p, "n_embd", 0);
    if (*rows <= 0 || *dim <= 0 || *dim % 128) return RAD_E_SHAPE;
    if (!classify(enc, "", f, entries) || !lm_built(word(*f))) return RAD_E_DTYPE;
    if (!planes_of(enc, sel, pl, n, v) || !v->codes || !v->scale || !v->aux) return RAD_E_SHAPE;
    if (!r4d_enc::dims(*v->codes, *rows, *dim) || !r4d_enc::dims(*v->scale, *rows, *dim / 128))
        return RAD_E_SHAPE;
    return RAD_OK;
}
}  /* namespace */

extern "C" int r4d_rad_layout_iqr_logits(const RadParam* p, int n_p, int operand,
                                         const RadEncoding* enc, const int* sel,
                                         const RadTensor* pl, int n, RadLayout* out) {
    if (!out) return RAD_E_INVAL;
    Form f;
    int64_t entries = 0;
    Planes v;
    long long rows = 0, dim = 0;
    const int rc = lm_view(p, n_p, operand, enc, sel, pl, n, &f, &entries, &v, &rows, &dim);
    if (rc != RAD_OK) return rc;
    lfill(out, "r4d.iqr.lm", R4D_DT_IQR_W | word(f), rows, lm_row(f, dim), lm_bytes(f, rows, dim));
    return RAD_OK;
}

extern "C" int r4d_rad_relayout_iqr_logits(const RadParam* p, int n_p, int operand,
                                           const RadEncoding* enc, const int* sel,
                                           const RadTensor* pl, int n, void* dst,
                                           int64_t dst_bytes) {
    Form f;
    int64_t entries = 0;
    Planes v;
    long long rows = 0, dim = 0;
    const int rc = lm_view(p, n_p, operand, enc, sel, pl, n, &f, &entries, &v, &rows, &dim);
    if (rc != RAD_OK) return rc;
    if (dst_bytes != lm_bytes(f, rows, dim) || !v.codes->data || !v.scale->data || !v.aux->data)
        return RAD_E_SHAPE;
    uint8_t* d = (uint8_t*)dst;
    std::memset(d, 0, (size_t)dst_bytes);
    const long long stride = lm_row(f, dim), cb = dim / 8 * f.bits, nkb = dim / 128;
    for (long long r = 0; r < rows; ++r) {
        uint8_t* row = d + r * stride;
        std::memcpy(row, r4d_enc::row(*v.codes, r), (size_t)cb);
        std::memcpy(row + cb, r4d_enc::row(*v.scale, r), (size_t)(2 * nkb));
    }
    const int8_t* t = (const int8_t*)v.aux->data;
    for (int64_t i = 0; i < entries; ++i)
        if (t[i] < -127) return RAD_E_FORMAT;
    std::memcpy(d + lm_tab(f, rows, dim), t, (size_t)entries);
    return RAD_OK;
}

extern "C" int r4d_rad_unrelayout_iqr_logits(const RadParam* p, int n_p, int operand,
                                             const RadEncoding* enc, const int* sel,
                                             const void* src, int64_t src_bytes,
                                             const RadTensor* pl, int n) {
    Form f;
    int64_t entries = 0;
    Planes v;
    long long rows = 0, dim = 0;
    const int rc = lm_view(p, n_p, operand, enc, sel, pl, n, &f, &entries, &v, &rows, &dim);
    if (rc != RAD_OK) return rc;
    if (src_bytes != lm_bytes(f, rows, dim) || !v.codes->data || !v.scale->data || !v.aux->data)
        return RAD_E_SHAPE;
    const uint8_t* s = (const uint8_t*)src;
    const long long stride = lm_row(f, dim), cb = dim / 8 * f.bits, nkb = dim / 128;
    for (long long r = 0; r < rows; ++r) {
        std::memcpy((uint8_t*)v.codes->data + r * cb, s + r * stride, (size_t)cb);
        std::memcpy((uint8_t*)v.scale->data + r * nkb * 2, s + r * stride + cb, (size_t)(2 * nkb));
    }
    std::memcpy(v.aux->data, s + lm_tab(f, rows, dim), (size_t)entries);
    return RAD_OK;
}

/* ==================================================================== logits_gemm_vocab's classes
 *
 * Each width class of the head is a gemm_nt_q weight of its own rows (operands 1 + 3i its codes,
 * 2 + 3i its scales), stored as that row stores it, with the class's rows (`rows<i>`) and n_embd
 * as its geometry and the rotated forms (the classes are fwht128). A class's vocabulary ids
 * (3 + 3i) are read as stored. */
namespace {
int vocab_geom(const RadParam* p, int n_p, int operand, RadParam (&q)[4], int* il) {
    if (operand < 1 || operand > 12 || (operand - 1) % 3 == 2) return RAD_E_UNSUPPORTED;
    static const char* kRows[] = { "rows0", "rows1", "rows2", "rows3" };
    const int i = (operand - 1) / 3;
    std::memset(q, 0, sizeof q);
    q[0].key = "N";
    q[0].kind = RAD_P_INT;
    q[0].ival = r4d_pgeti_or(p, n_p, kRows[i], 0);
    q[1].key = "K";
    q[1].kind = RAD_P_INT;
    q[1].ival = r4d_pgeti_or(p, n_p, "n_embd", 0);
    q[2].key = "group";
    q[2].kind = RAD_P_INT;
    q[2].ival = 128;
    q[3].key = "dtype";
    q[3].kind = RAD_P_STR;
    q[3].sval = "i8a8h";
    *il = (operand - 1) % 3 == 0 ? IL_B : IL_BSCALE;
    return RAD_OK;
}
}  /* namespace */

extern "C" int r4d_rad_layout_iqr_vocab(const RadParam* p, int n_p, int operand,
                                        const RadEncoding* enc, const int* sel, const RadTensor* pl,
                                        int n, RadLayout* out) {
    RadParam q[4];
    int il = 0;
    const int rc = vocab_geom(p, n_p, operand, q, &il);
    if (rc != RAD_OK) return rc;
    Form f;
    int64_t entries = 0;
    if (!classify(enc, "fwht128", &f, &entries) || f.kind != kTrellisMad || f.scale != kRowF32 ||
        f.rs16 || f.lrb != 0 || f.lrun != 8)
        return RAD_E_DTYPE;
    return r4d_rad_layout_iqr(q, 4, il, enc, sel, pl, n, out);
}

extern "C" int r4d_rad_relayout_iqr_vocab(const RadParam* p, int n_p, int operand,
                                          const RadEncoding* enc, const int* sel,
                                          const RadTensor* pl, int n, void* dst,
                                          int64_t dst_bytes) {
    RadParam q[4];
    int il = 0;
    const int rc = vocab_geom(p, n_p, operand, q, &il);
    if (rc != RAD_OK) return rc;
    return r4d_rad_relayout_iqr(q, 4, il, enc, sel, pl, n, dst, dst_bytes);
}

extern "C" int r4d_rad_unrelayout_iqr_vocab(const RadParam* p, int n_p, int operand,
                                            const RadEncoding* enc, const int* sel,
                                            const void* src, int64_t src_bytes,
                                            const RadTensor* pl, int n) {
    RadParam q[4];
    int il = 0;
    const int rc = vocab_geom(p, n_p, operand, q, &il);
    if (rc != RAD_OK) return rc;
    return r4d_rad_unrelayout_iqr(q, 4, il, enc, sel, src, src_bytes, pl, n);
}
