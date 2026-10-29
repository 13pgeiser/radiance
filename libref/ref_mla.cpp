/* Absorbed MLA: one latent vector is both the attention key and value. The
 * per-query table already contains the selected complete pages plus its tail.
 * `scale` comes from the original query/key head width, NOT the latent width. */
#include "ref_common.h"
#include "ref_ops.h"
#include <algorithm>
#include <cmath>
using namespace ref;

/* Both projections share the checkpoint's absorbed matrices.
 * Absorb: q @ Wk. Expand: attention_latent @ Wv^T. No per-head KV cache.
 *
 * Three weight forms. The shared matrix, [head,(K|V),latent] with the K and V halves back to
 * back (one weight operand). The split stacks, where the K and V blocks are separate [head,latent]
 * stacks (two operands; the first the K, the second the V). And the split 3-D, where each stack
 * is the checkpoint tensor as released, one block per head: the K blocks [head_dim,latent,head]
 * (rows the head's output, columns the latent) and the V blocks [latent,head_dim,head] (rows the
 * latent, columns the head's output) -- Ling-3.0's k_b and v_b, which the two projections read in
 * opposite orientations. `pitch` lets the head rows of x and y sit at a stride wider than their
 * width, as the nope half of a fused [nope|rot] query. */
int ref_mla_project(const RadArgs* a, RadStream) {
    if (!have(a, 3)) return RAD_E_INVAL;
    RadTensor x = a->t[0], y = a->t[2];
    const auto &w = a->t[1], &wv = a->n_t > 3 ? a->t[3] : a->t[1];
    const int64_t h = p_int(a, "heads", 0), d = p_int(a, "head_dim", 0),
                  l = p_int(a, "latent_dim", 0), pitch = p_int(a, "pitch", 0);
    const char* mode = p_str(a, "mode", "");
    const bool absorb = !std::strcmp(mode, "absorb"), expand = !std::strcmp(mode, "expand");
    /* The split form carries a fourth operand; a description-built call pads the optional slot
     * with an empty tensor, which is the one-weight form. */
    const bool split = a->n_t > 3 && a->t[3].rank > 0 && a->t[3].data != nullptr;
    /* The split 3-D: the released tensors, head-major in their last dimension. */
    const bool cubic = split && w.rank == 3 && wv.rank == 3;
    const int64_t block = split ? d : 2 * d;
    auto heads_view = [&](RadTensor& t, int64_t width, int64_t stride) {
        if (h > 0 && width > 0 && stride > 0 && t.rank == 2 && t.shape[1] == h * stride) {
            t.rank = 3;
            t.shape[1] = h;
            t.shape[2] = width;
            t.stride[2] = 1;
            t.stride[1] = stride;
        }
    };
    heads_view(x, absorb ? d : l, absorb ? (pitch > 0 ? pitch : d) : l);
    heads_view(y, absorb ? l : d, absorb ? l : (pitch > 0 ? pitch : d));
    if ((!absorb && !expand) || h < 1 || d < 1 || l < 1 || x.rank != 3 || y.rank != 3 ||
        x.shape[0] < 1 || x.shape[1] != h || x.shape[2] != (absorb ? d : l) ||
        y.shape[0] != x.shape[0] || y.shape[1] != h || y.shape[2] != (absorb ? l : d))
        return RAD_E_SHAPE;
    if (!cubic && (w.rank != 2 || (split && wv.rank != 2) ||
                   w.shape[0] != h * block || w.shape[1] != l ||
                   (split && (wv.shape[0] != h * d || wv.shape[1] != l))))
        return RAD_E_SHAPE;
    if (cubic &&
        ((absorb ? w : wv).shape[0] != (absorb ? d : l) ||
         (absorb ? w : wv).shape[1] != (absorb ? l : d) || (absorb ? w : wv).shape[2] != h))
        return RAD_E_SHAPE;
    if (x.dtype != RAD_BF16 || w.dtype != RAD_BF16 || y.dtype != RAD_BF16) return RAD_E_DTYPE;
    if (!x.data || !w.data || !y.data) return RAD_E_INVAL;
#pragma omp parallel for schedule(static)
    for (int64_t r = 0; r < x.shape[0]; ++r)
        for (int64_t head = 0; head < h; ++head)
            for (int64_t col = 0; col < (absorb ? l : d); ++col) {
                float sum = 0;
                for (int64_t j = 0; j < (absorb ? d : l); ++j) {
                    const int64_t wr =
                        absorb ? (split ? (cubic ? j : head * d + j) : head * block + j)
                               : (split ? (cubic ? j : head * d + col) : head * block + d + col);
                    const int64_t wc = absorb ? col : (split && cubic ? col : j);
                    const RadTensor& ww = absorb ? w : wv;
                    const int64_t off = cubic ? (ww.stride[0] * wr + ww.stride[1] * wc +
                                                 ww.stride[2] * head)
                                              : (ww.stride[0] * wr + ww.stride[1] * wc);
                    sum += ldt(&x, r * x.stride[0] + head * x.stride[1] + j * x.stride[2]) *
                           ldt(&ww, off);
                }
                stt(&y, r * y.stride[0] + head * y.stride[1] + col * y.stride[2], sum);
            }
    return RAD_OK;
}

/* One run of columns out of each head of a pitched projection: x [M, heads*pitch] compacted to
 * y [M, heads*width], head h's columns [off, off+width). The nope and rope halves of an MLA query
 * are two such slices of one q_b output. */
int ref_head_slice(const RadArgs* a, RadStream) {
    if (!have(a, 2)) return RAD_E_INVAL;
    const auto &x = a->t[0], &y = a->t[1];
    const int64_t h = p_int(a, "heads", 0), pitch = p_int(a, "pitch", 0),
                  off = p_int(a, "offset", 0), width = p_int(a, "width", 0);
    if (h < 1 || pitch < 1 || off < 0 || width < 1 || off + width > pitch || x.rank != 2 ||
        x.shape[0] < 1 || x.shape[1] != h * pitch || y.rank != 2 || y.shape[0] != x.shape[0] ||
        y.shape[1] != h * width)
        return RAD_E_SHAPE;
#pragma omp parallel for schedule(static)
    for (int64_t r = 0; r < x.shape[0]; ++r)
        for (int64_t head = 0; head < h; ++head)
            for (int64_t c = 0; c < width; ++c)
                stt(&y, r * y.stride[0] + head * width + c,
                    ldt(&x, r * x.stride[0] + head * pitch + off + c));
    return RAD_OK;
}

/* The head-wise attention gate: y = x * sigmoid(g), g one scalar per head broadcast across the
 * head's columns. In place as well as out. (LTX-2's `head_gate` is 2 x sigmoid.) */
int ref_attn_gate(const RadArgs* a, RadStream) {
    if (!have(a, 3)) return RAD_E_INVAL;
    const auto &x = a->t[0], &g = a->t[1], &y = a->t[2];
    const int64_t h = p_int(a, "heads", 0), width = p_int(a, "width", 0);
    if (h < 1 || width < 1 || x.rank != 2 || x.shape[0] < 1 || x.shape[1] != h * width ||
        g.rank != 2 || g.shape[0] != x.shape[0] || g.shape[1] != h ||
        y.rank != 2 || y.shape[0] != x.shape[0] || y.shape[1] != h * width)
        return RAD_E_SHAPE;
#pragma omp parallel for schedule(static)
    for (int64_t r = 0; r < x.shape[0]; ++r)
        for (int64_t head = 0; head < h; ++head) {
            const float s = act_sigmoid(ldt(&g, r * g.stride[0] + head * g.stride[1]));
            for (int64_t c = 0; c < width; ++c)
                stt(&y, r * y.stride[0] + head * width + c,
                    ldt(&x, r * x.stride[0] + head * width + c) * s);
        }
    return RAD_OK;
}

/* The unselected paged latent attention: every visible token of the row's own sequence, in order,
 * with the RoPE term as a second dot. The table is the sequence's page table (one row per
 * sequence, pitched); cu and ctx map the row to its sequence and its context before the step, so
 * a row sees ctx + its in-step position + 1 tokens. The cache packs the latent and the rotated
 * key part back to back in one vector. */
int ref_mla_full_attn(const RadArgs* a, RadStream) {
    if (!have(a, 7)) return RAD_E_INVAL;
    const auto &ql = a->t[0], &qr = a->t[1], &kv = a->t[2], &table = a->t[3], &cu = a->t[4],
              &ctx = a->t[5], &out = a->t[6];
    const int64_t h = p_int(a, "heads", 0), l = p_int(a, "latent_dim", 0),
                  r = p_int(a, "rope_dim", 0), bs = p_int(a, "block_size", 0);
    const float scale = p_f32(a, "scale", 0);
    if (h < 1 || l < 1 || l > 2048 || r < 1 || r > 256 || bs < 1 || !std::isfinite(scale) ||
        scale <= 0 || ql.rank != 3 || ql.shape[0] < 1 || ql.shape[1] != h || ql.shape[2] != l ||
        qr.rank != 3 || qr.shape[0] != ql.shape[0] || qr.shape[1] != h || qr.shape[2] != r ||
        kv.rank != 4 || kv.shape[1] != 1 || kv.shape[2] != bs || kv.shape[3] != l + r ||
        table.rank != 2 || cu.rank != 1 || ctx.rank != 1 || cu.shape[0] < 2 ||
        ctx.shape[0] != cu.shape[0] - 1 || out.rank != 3 || out.shape[0] != ql.shape[0] ||
        out.shape[1] != h || out.shape[2] != l || table.dtype != RAD_I32 || cu.dtype != RAD_I32 ||
        ctx.dtype != RAD_I32)
        return RAD_E_SHAPE;
    for (int i = 0; i < 7; ++i)
        if (!a->t[i].data) return RAD_E_INVAL;
#pragma omp parallel for schedule(static)
    for (int64_t job = 0; job < ql.shape[0] * h; ++job) {
        const int64_t m = job / h, head = job % h;
        int64_t s = 0;
        while (s + 1 < (int64_t)cu.shape[0] && m >= ld_int(cu.dtype, cu.data, (s + 1) * cu.stride[0]))
            ++s;
        const int64_t p = m - ld_int(cu.dtype, cu.data, s * cu.stride[0]);
        const int64_t visible =
            std::clamp(ld_int(ctx.dtype, ctx.data, s * ctx.stride[0]) + p + 1, (int64_t)0,
                       table.shape[1] * bs);
        float max = -INFINITY;
        for (int64_t j = 0; j < visible; ++j) {
            const int64_t page =
                ld_int(table.dtype, table.data, s * table.stride[0] + (j / bs) * table.stride[1]);
            if (page < 0 || page >= kv.shape[0]) continue;
            const int64_t at = page * kv.stride[0] + (j % bs) * kv.stride[2];
            float v = 0;
            for (int64_t c = 0; c < l; ++c)
                v += ldt(&ql, m * ql.stride[0] + head * ql.stride[1] + c * ql.stride[2]) *
                     ldt(&kv, at + c * kv.stride[3]);
            for (int64_t c = 0; c < r; ++c)
                v += ldt(&qr, m * qr.stride[0] + head * qr.stride[1] + c * qr.stride[2]) *
                     ldt(&kv, at + (l + c) * kv.stride[3]);
            max = std::max(max, v * scale);
        }
        float val[2048] = {}, den = 0;
        for (int64_t j = 0; j < visible; ++j) {
            const int64_t page =
                ld_int(table.dtype, table.data, s * table.stride[0] + (j / bs) * table.stride[1]);
            if (page < 0 || page >= kv.shape[0]) continue;
            const int64_t at = page * kv.stride[0] + (j % bs) * kv.stride[2];
            float v = 0;
            for (int64_t c = 0; c < l; ++c)
                v += ldt(&ql, m * ql.stride[0] + head * ql.stride[1] + c * ql.stride[2]) *
                     ldt(&kv, at + c * kv.stride[3]);
            for (int64_t c = 0; c < r; ++c)
                v += ldt(&qr, m * qr.stride[0] + head * qr.stride[1] + c * qr.stride[2]) *
                     ldt(&kv, at + (l + c) * kv.stride[3]);
            const float w = std::exp(v * scale - max);
            den += w;
            for (int64_t c = 0; c < l; ++c) val[c] += w * ldt(&kv, at + c * kv.stride[3]);
        }
        for (int64_t c = 0; c < l; ++c)
            stt(&out, m * out.stride[0] + head * out.stride[1] + c * out.stride[2],
                den > 0 ? val[c] / den : 0);
    }
    return RAD_OK;
}

int ref_mla_attn(const RadArgs* a, RadStream) {
    if (!have(a, 5)) return RAD_E_INVAL;
    const auto &q = a->t[0], &kv = a->t[1], &bt = a->t[2], &len = a->t[3], &out = a->t[4];
    const int64_t d = p_int(a, "latent_dim", 0), h = p_int(a, "heads", 0),
                  bs = p_int(a, "block_size", 0);
    const float scale = p_f32(a, "scale", 0);
    if (d < 1 || d > 2048 || h < 1 || bs < 1 || !std::isfinite(scale) || scale <= 0 ||
        q.rank != 3 || q.shape[0] < 1 || q.shape[1] != h || q.shape[2] != d || kv.rank != 4 ||
        kv.shape[1] != 1 || kv.shape[2] != bs || kv.shape[3] != d || bt.rank != 2 ||
        bt.shape[0] != q.shape[0] || len.rank != 1 || len.shape[0] != q.shape[0] || out.rank != 3 ||
        out.shape[0] != q.shape[0] || out.shape[1] != h || out.shape[2] != d ||
        bt.dtype != RAD_I32 || len.dtype != RAD_I32)
        return RAD_E_SHAPE;
    for (int i = 0; i < 5; ++i)
        if (!a->t[i].data) return RAD_E_INVAL;
#pragma omp parallel for schedule(static)
    for (int64_t job = 0; job < q.shape[0] * h; ++job) {
        const int64_t r = job / h, head = job % h;
        const int64_t live = std::clamp(ld_int(len.dtype, len.data, r * len.stride[0]), (int64_t)0,
                                        bt.shape[1] * bs);
        auto key_offset = [&](int64_t token) -> int64_t {
            const int64_t page =
                ld_int(bt.dtype, bt.data, r * bt.stride[0] + (token / bs) * bt.stride[1]);
            return page < 0 || page >= kv.shape[0]
                       ? -1
                       : page * kv.stride[0] + (token % bs) * kv.stride[2];
        };
        auto dot = [&](int64_t base) -> float {
            float v = 0;
            for (int64_t c = 0; c < d; ++c)
                v += ldt(&q, r * q.stride[0] + head * q.stride[1] + c * q.stride[2]) *
                     ldt(&kv, base + c * kv.stride[3]);
            return v * scale;
        };
        float max = -INFINITY;
        for (int64_t j = 0; j < live; ++j) {
            const auto base = key_offset(j);
            if (base >= 0) max = std::max(max, dot(base));
        }
        float val[2048] = {}, den = 0;
        for (int64_t j = 0; j < live; ++j) {
            const auto base = key_offset(j);
            if (base < 0) continue;
            const float w = std::exp(dot(base) - max);
            den += w;
            for (int64_t c = 0; c < d; ++c) val[c] += w * ldt(&kv, base + c * kv.stride[3]);
        }
        for (int64_t c = 0; c < d; ++c)
            stt(&out, r * out.stride[0] + head * out.stride[1] + c * out.stride[2],
                den > 0 ? val[c] / den : 0);
    }
    return RAD_OK;
}
