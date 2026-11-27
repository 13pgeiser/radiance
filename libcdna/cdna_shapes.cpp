/* cdna_shapes.cpp -- the extent and content domain of each operand of an op at a geometry.
 *
 * libcdna's side of the `RadShapeFn` hook. Pure host C++ (no HIP).
 */

#include <cstdlib>
#include <cstdint>
#include <cstring>

#include "cdna_plugin.h"

namespace {

enum { kGemmQNoperands = 7, kHist = 64, kCand = 64 };

RadOpdDesc opd(uint32_t dt, int64_t d0, int64_t d1 = 0, int64_t d2 = 0, int64_t d3 = 0)
{
    RadOpdDesc d{};
    d.dtype     = dt;
    d.fill      = RAD_FILL_NORMAL;
    d.idx_const = -1;
    const int64_t e[4] = { d0, d1, d2, d3 };
    for (int i = 0; i < 4 && e[i] != 0; ++i) d.shape[d.rank++] = e[i];
    return d;
}

RadOpdDesc opd_idx(int64_t d0, int64_t idx_max, int64_t konst = -1, uint32_t flags = 0,
                   int64_t d1 = 0)
{
    RadOpdDesc d = opd((uint32_t)RAD_I32, d0, d1);
    d.fill      = RAD_FILL_INDEX;
    d.idx_max   = idx_max;
    d.idx_const = konst;
    d.flags     = flags;
    return d;
}

RadOpdDesc opd_none()
{
    RadOpdDesc d{};
    d.idx_const = -1;
    d.flags     = RAD_OPD_F_ABSENT;
    return d;
}

RadOpdDesc in_unit(RadOpdDesc d) { d.fill = RAD_FILL_SIGMOID; return d; }

RadOpdDesc opd_params(int64_t M, int64_t hist, int64_t mask_rows)
{
    RadOpdDesc d = opd((uint32_t)RAD_F32, M, 24);
    d.fill       = (uint32_t)RAD_FILL_SAMPLE_PARAMS;
    d.fill_chunk = hist;
    d.idx_max    = mask_rows;
    return d;
}

int pick(RadOpdDesc* out, int operand, const RadOpdDesc* list, int n)
{
    if (!out || !list || n <= 0) return RAD_E_INVAL;
    for (int i = 0; i < n; ++i) {
        if (list[i].flags & RAD_OPD_F_ABSENT) continue;
        if (list[i].rank == 0 || list[i].rank > RAD_MAX_RANK) return RAD_E_UNSUPPORTED;
        for (uint32_t d = 0; d < list[i].rank; ++d)
            if (list[i].shape[d] <= 0) return RAD_E_UNSUPPORTED;
    }
    if (operand < 0 || operand >= n) return RAD_E_SHAPE;
    *out = list[operand];
    return RAD_OK;
}

#define CDNA_PICK(list) return pick(out, operand, (list), (int)(sizeof(list) / sizeof((list)[0])))

int64_t gi(const RadParam* p, int n_p, const char* k, int64_t dflt)
{
    return rad_param_getdim(p, n_p, k, dflt);
}

const char* gs(const RadParam* p, int n_p, const char* k)
{
    return rad_param_gets(p, n_p, k, nullptr);
}

uint32_t act_dt(const RadParam* p, int n_p)
{
    const char* s = gs(p, n_p, "dtype");
    if (!s) s = gs(p, n_p, "q_dtype");
    const uint32_t dt = rad_dtype_parse(s);
    return dt == (uint32_t)RAD_DT_INVALID ? (uint32_t)RAD_BF16 : dt;
}

int64_t scale_groups(int64_t n, int64_t group)
{
    int64_t g = group;
    if (g <= 0 || g > n) g = n;
    return g > 0 ? (n + g - 1) / g : 0;
}

int sample_vocab(const RadParam* p, int n_p, int64_t* M, int64_t* nv)
{
    *M  = gi(p, n_p, "M", 0);
    *nv = gi(p, n_p, "n_vocab", 0);
    return (*M > 0 && *nv > 0) ? RAD_OK : RAD_E_UNSUPPORTED;
}

}  /* namespace */

extern "C" {

int cdna_shape_rmsnorm(const RadParam* p, int n_p, int operand, RadOpdDesc* out)
{
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0);
    const RadOpdDesc list[] = { opd(D, M, n), opd(D, n), opd(D, M, n) };
    CDNA_PICK(list);
}

int cdna_shape_rmsnorm_p(const RadParam* p, int n_p, int operand, RadOpdDesc* out)
{
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0);
    const RadOpdDesc list[] = { opd(D, M, n), opd(D, M, n) };
    CDNA_PICK(list);
}

int cdna_shape_rmsnorm_quant_fp8(const RadParam* p, int n_p, int operand, RadOpdDesc* out)
{
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0);
    const int64_t ng = scale_groups(n, gi(p, n_p, "group", 0));
    const RadOpdDesc list[] = {
        opd(D, M, n), opd(D, M, n), opd(D, n),
        opd((uint32_t)RAD_F8E4M3, M, n), opd((uint32_t)RAD_F32, M, ng),
        opd((uint32_t)RAD_BF16, M, n)
    };
    CDNA_PICK(list);
}

int cdna_shape_rmsnorm_quant_i8g(const RadParam* p, int n_p, int operand, RadOpdDesc* out)
{
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0);
    if (M <= 0 || n <= 0 || (n % 128) != 0) return RAD_E_UNSUPPORTED;
    const int64_t ng = n / 128;
    const RadOpdDesc list[] = {
        opd(D, M, n), opd(D, M, n), opd(D, n),
        opd((uint32_t)RAD_I8, M, n), opd((uint32_t)RAD_F32, M, ng),
        opd(D, M, n), opd(D, n), opd(D, 1)
    };
    CDNA_PICK(list);
}

int cdna_shape_gelu_mul_quant_i8g(const RadParam* p, int n_p, int operand, RadOpdDesc* out)
{
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0);
    if (M <= 0 || n <= 0 || (n % 128) != 0) return RAD_E_UNSUPPORTED;
    const int64_t ng = n / 128;
    const RadOpdDesc list[] = {
        opd(D, M, 2 * n),
        opd((uint32_t)RAD_I8, M, n),
        opd((uint32_t)RAD_F32, M, ng),
        opd(D, M, n)
    };
    CDNA_PICK(list);
}

int cdna_shape_qkv_norm_rope(const RadParam* p, int n_p, int operand, RadOpdDesc* out)
{
    const int64_t M   = gi(p, n_p, "M", 0);
    const int64_t hd  = gi(p, n_p, "head_dim", 0);
    const int64_t nq  = gi(p, n_p, "n_head", 0);
    const int64_t nkv = gi(p, n_p, "n_head_kv", 0);
    if (M <= 0 || hd <= 0 || nkv <= 0) return RAD_E_UNSUPPORTED;
    const RadOpdDesc list[] = {
        opd((uint32_t)RAD_BF16, M, (nq ? nq : nkv) * hd),
        opd((uint32_t)RAD_BF16, M, nkv * hd),
        opd((uint32_t)RAD_BF16, M, nkv * hd),
        opd_idx(M, 32768),
        opd((uint32_t)RAD_F32, hd),
        opd((uint32_t)RAD_F32, hd)
    };
    CDNA_PICK(list);
}

int cdna_shape_qkv_norm_rope_kv_store(const RadParam* p, int n_p, int operand, RadOpdDesc* out)
{
    if (operand < 6) return cdna_shape_qkv_norm_rope(p, n_p, operand, out);
    const int64_t M   = gi(p, n_p, "M", 0);
    const int64_t hd  = gi(p, n_p, "head_dim", 0);
    const int64_t kvh = gi(p, n_p, "n_head_kv", 0);
    const int64_t bs  = gi(p, n_p, "block_size", 0);
    if (M <= 0 || hd <= 0 || kvh <= 0 || bs <= 0) return RAD_E_UNSUPPORTED;
    const int64_t nb = (M + bs - 1) / bs + 2;
    const uint32_t kv = rad_dtype_parse(gs(p, n_p, "kv_dtype"));
    const uint32_t KV = kv == (uint32_t)RAD_DT_INVALID ? (uint32_t)RAD_BF16 : kv;
    const int64_t rowe = (KV == (uint32_t)RAD_I8) ? (2 * hd + 4) : (2 * hd);
    const RadOpdDesc list[] = {
        opd_none(), opd_none(), opd_none(), opd_none(), opd_none(), opd_none(),
        opd_idx(M, nb * bs, -1, RAD_OPD_F_IDX_UNIQUE),
        opd(KV, nb, kvh, bs, rowe)
    };
    CDNA_PICK(list);
}

int cdna_shape_rmsnorm_had_quant_i8g(const RadParam* p, int n_p, int operand, RadOpdDesc* out)
{
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0);
    const int64_t g = gi(p, n_p, "group", CDNA_FP8_BLOCK);
    if (g != CDNA_FP8_BLOCK && g != CDNA_I8_GROUP_WIDE) return RAD_E_UNSUPPORTED;
    const int64_t ng = scale_groups(n, g);
    const RadOpdDesc list[] = {
        opd(D, M, n), opd(D, M, n), opd((uint32_t)RAD_F32, n),
        opd((uint32_t)RAD_I8, M, n), opd((uint32_t)RAD_F32, M, ng),
        opd(D, M, n)
    };
    CDNA_PICK(list);
}

int cdna_shape_layernorm(const RadParam* p, int n_p, int operand, RadOpdDesc* out)
{
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0);
    const RadOpdDesc list[] = { opd(D, M, n), opd(D, n), opd(D, n), opd(D, M, n) };
    CDNA_PICK(list);
}

int cdna_shape_binary(const RadParam* p, int n_p, int operand, RadOpdDesc* out)
{
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0);
    const RadOpdDesc list[] = { opd(D, M, n), opd(D, M, n), opd(D, M, n) };
    CDNA_PICK(list);
}

int cdna_shape_scale(const RadParam* p, int n_p, int operand, RadOpdDesc* out)
{
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0);
    const RadOpdDesc list[] = { opd(D, M, n), opd(D, 1), opd(D, M, n) };
    CDNA_PICK(list);
}

int cdna_shape_fill(const RadParam* p, int n_p, int operand, RadOpdDesc* out)
{
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0);
    const RadOpdDesc list[] = { opd(D, M, n) };
    CDNA_PICK(list);
}

int cdna_shape_unary(const RadParam* p, int n_p, int operand, RadOpdDesc* out)
{
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0);
    const RadOpdDesc list[] = { opd(D, M, n), opd(D, M, n) };
    CDNA_PICK(list);
}

int cdna_shape_cast(const RadParam* p, int n_p, int operand, RadOpdDesc* out)
{
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0);
    uint32_t from = rad_dtype_parse(gs(p, n_p, "from"));
    uint32_t to   = rad_dtype_parse(gs(p, n_p, "to"));
    if (from == (uint32_t)RAD_DT_INVALID) from = (uint32_t)RAD_F32;
    if (to   == (uint32_t)RAD_DT_INVALID) to   = (uint32_t)RAD_F32;
    const RadOpdDesc list[] = { opd(from, M, n), opd(to, M, n) };
    CDNA_PICK(list);
}

int cdna_shape_gate_up(const RadParam* p, int n_p, int operand, RadOpdDesc* out)
{
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0);
    const RadOpdDesc list[] = { opd(D, M, 2 * n), opd(D, M, n) };
    CDNA_PICK(list);
}

int cdna_shape_rope(const RadParam* p, int n_p, int operand, RadOpdDesc* out)
{
    const char* secs = gs(p, n_p, "sections");
    if (secs && *secs) return RAD_E_UNSUPPORTED;
    const int64_t M   = gi(p, n_p, "M", 0);
    const int64_t hd  = gi(p, n_p, "head_dim", 0);
    const int64_t nh  = gi(p, n_p, "n_head", 0);
    const int64_t nkv = gi(p, n_p, "n_head_kv", nh);
    if (M <= 0 || hd <= 0 || nh <= 0) return RAD_E_UNSUPPORTED;
    const RadOpdDesc list[] = {
        opd((uint32_t)RAD_BF16, M, (nh + 2 * nkv) * hd),
        opd_idx(M, 0)
    };
    CDNA_PICK(list);
}

int cdna_shape_grid_embed(const RadParam* p, int n_p, int operand, RadOpdDesc* out)
{
    /* As libref's: coordinates drawn over the table's side, so some rows take clamped taps. */
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0), side = gi(p, n_p, "side", 0);
    if (M <= 0 || n <= 0 || side <= 0) return RAD_E_UNSUPPORTED;
    const RadOpdDesc list[] = { opd(D, M, n), opd(D, side * side, n), opd_idx(4, side, -1, 0, M) };
    CDNA_PICK(list);
}

int cdna_shape_rope_table(const RadParam* p, int n_p, int operand, RadOpdDesc* out)
{
    /* As libref's: an M-row plane with positions drawn from [0, M). */
    const int64_t M = gi(p, n_p, "M", 0), rot = gi(p, n_p, "rot", 0);
    if (M <= 0 || rot < 2 || (rot & 1)) return RAD_E_UNSUPPORTED;
    const RadOpdDesc list[] = { opd_idx(M, M), opd(act_dt(p, n_p), M, rot) };
    CDNA_PICK(list);
}

int cdna_shape_gdn_gated_rmsnorm(const RadParam* p, int n_p, int operand, RadOpdDesc* out)
{
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), ch = gi(p, n_p, "channels", 0);
    if (M <= 0 || ch <= 0) return RAD_E_UNSUPPORTED;
    const RadOpdDesc list[] = { opd(D, M, ch), opd(D, M, ch), opd((uint32_t)RAD_F32, ch), opd(D, M, ch) };
    CDNA_PICK(list);
}

int cdna_shape_kv_store(const RadParam* p, int n_p, int operand, RadOpdDesc* out)
{
    const int64_t M   = gi(p, n_p, "M", 0);
    const int64_t hd  = gi(p, n_p, "head_dim", 0);
    const int64_t kvh = gi(p, n_p, "n_head_kv", 0);
    const int64_t bs  = gi(p, n_p, "block_size", 0);
    if (M <= 0 || hd <= 0 || kvh <= 0 || bs <= 0) return RAD_E_UNSUPPORTED;
    const int64_t nb = (M + bs - 1) / bs + 2;
    const uint32_t kv = rad_dtype_parse(gs(p, n_p, "kv_dtype"));
    const uint32_t KV = kv == (uint32_t)RAD_DT_INVALID ? (uint32_t)RAD_BF16 : kv;
    const int64_t rowe = (KV == (uint32_t)RAD_I8) ? (2 * hd + 4) : (2 * hd);
    const RadOpdDesc list[] = {
        opd((uint32_t)RAD_BF16, M, kvh, hd),
        opd((uint32_t)RAD_BF16, M, kvh, hd),
        opd_idx(M, nb * bs, -1, RAD_OPD_F_IDX_UNIQUE),
        opd(KV, nb, kvh, bs, rowe)
    };
    CDNA_PICK(list);
}

int cdna_shape_embed_lookup(const RadParam* p, int n_p, int operand, RadOpdDesc* out)
{
    const int64_t M  = gi(p, n_p, "M", 0);
    const int64_t ne = gi(p, n_p, "n_embd", 0);
    const int64_t nv = gi(p, n_p, "n_vocab", 0);
    const int64_t vo = gi(p, n_p, "vocab_offset", 0);
    if (M <= 0 || ne <= 0 || nv <= 0 || vo < 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    const RadOpdDesc list[] = {
        opd_idx(M, vo + nv),
        opd(D, nv, ne),
        opd(D, M, ne)
    };
    CDNA_PICK(list);
}

int cdna_shape_gather_rows(const RadParam* p, int n_p, int operand, RadOpdDesc* out)
{
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0);
    const RadOpdDesc list[] = { opd(D, 4 * M, n), opd_idx(M, 0), opd(D, M, n) };
    CDNA_PICK(list);
}

int cdna_shape_scatter_rows(const RadParam* p, int n_p, int operand, RadOpdDesc* out)
{
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0);
    const RadOpdDesc list[] = {
        opd(D, M, n), opd_idx(M, 4 * M, -1, RAD_OPD_F_IDX_UNIQUE), opd(D, 4 * M, n)
    };
    CDNA_PICK(list);
}

int cdna_shape_kv_len_trim(const RadParam* p, int n_p, int operand, RadOpdDesc* out)
{
    const int64_t n = gi(p, n_p, "max_seqs", 0), trim = gi(p, n_p, "trim", 0);
    const RadOpdDesc list[] = {
        opd((uint32_t)RAD_I32, n, 1),
        opd((uint32_t)RAD_I32, trim, 1),
        opd((uint32_t)RAD_I32, n, 1)
    };
    CDNA_PICK(list);
}

int cdna_shape_mul_weight(const RadParam* p, int n_p, int operand, RadOpdDesc* out)
{
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0);
    const int64_t wn = gi(p, n_p, "scalar", 0) ? 1 : n;
    const RadOpdDesc list[] = { opd(D, M, n), opd(D, 1, wn), opd(D, M, n) };
    CDNA_PICK(list);
}

int cdna_shape_pool_rows(const RadParam* p, int n_p, int operand, RadOpdDesc* out)
{
    const uint32_t D = act_dt(p, n_p);
    const int64_t n = gi(p, n_p, "n", 0), k = gi(p, n_p, "k", 0);
    int64_t M = gi(p, n_p, "M", 0);
    if (k > 0) M -= M % k;
    if (M <= 0 || n <= 0 || k <= 0) return RAD_E_UNSUPPORTED;
    const RadOpdDesc list[] = { opd(D, M, n), opd(D, M / k, n) };
    CDNA_PICK(list);
}

int cdna_shape_qk_norm_rope(const RadParam* p, int n_p, int operand, RadOpdDesc* out)
{
    const int64_t M   = gi(p, n_p, "M", 0);
    const int64_t hd  = gi(p, n_p, "head_dim", 0);
    const int64_t nh  = gi(p, n_p, "n_head", 0);
    const int64_t nkv = gi(p, n_p, "n_head_kv", nh);
    if (M <= 0 || hd <= 0 || nh <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);

    const char* mode = gs(p, n_p, "mode");
    const bool blocks = mode && !std::strcmp(mode, "blocks");
    const bool axial  = mode && !std::strcmp(mode, "axial");
    RadOpdDesc pos_opd;
    if (gi(p, n_p, "rotary_dim", hd) == 0) {
        pos_opd = opd_none();
    } else if (blocks || axial) {
        int64_t nc = 0;
        for (const char* q = gs(p, n_p, "sections"); q && *q; ) {
            char* e = nullptr;
            (void)std::strtoll(q, &e, 10);
            if (e == q) break;
            ++nc;
            q = e;
        }
        if (const char* cs = blocks ? gs(p, n_p, "comps") : nullptr) {
            int64_t mx = -1;
            for (const char* q = cs; *q; ) {
                char* e = nullptr;
                const long long x = std::strtoll(q, &e, 10);
                if (e == q) break;
                mx = x > mx ? x : mx;
                q = e;
            }
            nc = mx + 1;
        }
        if (nc <= 0) return RAD_E_UNSUPPORTED;
        pos_opd = opd_idx(nc, M, -1, 0, M);
    } else {
        pos_opd = opd_idx(M, 0);
    }

    const RadOpdDesc list[] = {
        opd(D, M, (nh + 2 * nkv) * hd),
        pos_opd,
        opd(D, hd),
        opd(D, hd)
    };
    CDNA_PICK(list);
}

int cdna_shape_gemm_nt_bias(const RadParam* p, int n_p, int operand, RadOpdDesc* out)
{
    const int64_t M = gi(p, n_p, "M", 0), N = gi(p, n_p, "N", 0), K = gi(p, n_p, "K", 0);
    const uint32_t D = act_dt(p, n_p);
    const RadOpdDesc list[] = { opd(D, M, K), opd(D, N, K), opd(D, N), opd(D, M, N), opd(D, M, N) };
    CDNA_PICK(list);
}

int cdna_shape_attn_dense(const RadParam* p, int n_p, int operand, RadOpdDesc* out)
{
    const int64_t M   = gi(p, n_p, "M", 0);
    const int64_t hd  = gi(p, n_p, "head_dim", 0);
    const int64_t gqa = gi(p, n_p, "gqa", 1);
    if (M <= 0 || hd <= 0 || gqa <= 0) return RAD_E_UNSUPPORTED;
    if (gi(p, n_p, "cu_div", 1) != 1) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    const int64_t S = 1;
    const RadOpdDesc list[] = {
        opd(D, M, gqa, hd),
        opd(D, M, 1, hd),
        opd(D, M, 1, hd),
        opd_idx(S + 1, 0, -1, (uint32_t)RAD_OPD_F_IDX_CU),
        opd(D, M, gqa, hd)
    };
    CDNA_PICK(list);
}

int cdna_shape_attn_cross(const RadParam* p, int n_p, int operand, RadOpdDesc* out)
{
    const int64_t M   = gi(p, n_p, "M", 0);
    const int64_t hd  = gi(p, n_p, "head_dim", 0);
    const int64_t gqa = gi(p, n_p, "gqa", 1);
    if (M <= 0 || hd <= 0 || gqa <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    const int64_t S = 1;
    const RadOpdDesc list[] = {
        opd(D, M, gqa, hd),
        opd(D, M, 1, hd),
        opd(D, M, 1, hd),
        opd_idx(S + 1, 0, -1, (uint32_t)RAD_OPD_F_IDX_CU),
        opd_idx(S + 1, 0, -1, (uint32_t)RAD_OPD_F_IDX_CU),
        opd(D, M, gqa, hd)
    };
    CDNA_PICK(list);
}

int cdna_shape_quant_act_fp8(const RadParam* p, int n_p, int operand, RadOpdDesc* out)
{
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0);
    const int64_t ng = scale_groups(n, gi(p, n_p, "group", 0));
    const RadOpdDesc list[] = {
        opd(D, M, n), opd((uint32_t)RAD_F8E4M3, M, n), opd((uint32_t)RAD_F32, M, ng)
    };
    CDNA_PICK(list);
}

int cdna_shape_quant_act_i8(const RadParam* p, int n_p, int operand, RadOpdDesc* out)
{
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0), g = gi(p, n_p, "group", 0);
    const RadOpdDesc list[] = {
        opd(D, M, n),
        opd((uint32_t)RAD_I8, M, n),
        opd((uint32_t)RAD_F32, M, 1),
        (g > 0 && n % g == 0) ? opd((uint32_t)RAD_F32, n / g, (M + 15) / 16 * 16) : opd_none()
    };
    CDNA_PICK(list);
}

int cdna_shape_quant_act_i8g(const RadParam* p, int n_p, int operand, RadOpdDesc* out)
{
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0);
    const int64_t ng = scale_groups(n, gi(p, n_p, "group", 0));
    const RadOpdDesc list[] = {
        opd(D, M, n), opd((uint32_t)RAD_I8, M, n), opd((uint32_t)RAD_F32, M, ng)
    };
    CDNA_PICK(list);
}

int cdna_shape_gated_quant_fp8(const RadParam* p, int n_p, int operand, RadOpdDesc* out)
{
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0);
    const int64_t ng = scale_groups(n, gi(p, n_p, "group", 0));
    const RadOpdDesc list[] = {
        opd(D, M, 2 * n),
        opd((uint32_t)RAD_F8E4M3, M, n),
        opd((uint32_t)RAD_F32, M, ng),
        opd((uint32_t)RAD_BF16, M, n)
    };
    CDNA_PICK(list);
}

int cdna_shape_gated_had_quant_i8g(const RadParam* p, int n_p, int operand, RadOpdDesc* out)
{
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0);
    const int64_t ng = scale_groups(n, gi(p, n_p, "group", 0));
    const RadOpdDesc list[] = {
        opd(D, M, 2 * n),
        opd((uint32_t)RAD_I8, M, n),
        opd((uint32_t)RAD_F32, M, ng),
        opd(D, M, n)
    };
    CDNA_PICK(list);
}

int cdna_shape_dequant(const RadParam* p, int n_p, int operand, RadOpdDesc* out)
{
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0);
    const int64_t g = gi(p, n_p, "group", 0);
    const uint32_t qd = rad_dtype_parse(gs(p, n_p, "dtype"));
    const uint32_t Q  = qd == (uint32_t)RAD_DT_INVALID ? (uint32_t)RAD_I8 : qd;
    const RadOpdDesc list[] = {
        opd(Q, M, n),
        in_unit(opd((uint32_t)RAD_F32, M, scale_groups(n, g))),
        opd((uint32_t)RAD_BF16, M, n)
    };
    CDNA_PICK(list);
}

int cdna_shape_gemm_nt(const RadParam* p, int n_p, int operand, RadOpdDesc* out)
{
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), N = gi(p, n_p, "N", 0), K = gi(p, n_p, "K", 0);
    const RadOpdDesc list[] = { opd(D, M, K), opd(D, N, K), opd(D, M, N) };
    CDNA_PICK(list);
}

int cdna_shape_gemm_nt_f32(const RadParam* p, int n_p, int operand, RadOpdDesc* out)
{
    const int64_t M = gi(p, n_p, "M", 0), N = gi(p, n_p, "N", 0), K = gi(p, n_p, "K", 0);
    const char* wd = gs(p, n_p, "w_dtype");
    uint32_t wdt = RAD_F32;
    if (wd && *wd) {
        if (!std::strcmp(wd, "bf16")) wdt = RAD_BF16;
        else if (std::strcmp(wd, "f32")) return RAD_E_UNSUPPORTED;
    }
    const RadOpdDesc list[] = {
        opd((uint32_t)RAD_BF16, M, K), opd(wdt, N, K), opd((uint32_t)RAD_F32, M, N)
    };
    CDNA_PICK(list);
}

int cdna_shape_logits_gemm(const RadParam* p, int n_p, int operand, RadOpdDesc* out)
{
    const int64_t M = gi(p, n_p, "M", 0), nv = gi(p, n_p, "n_vocab", 0), ne = gi(p, n_p, "n_embd", 0);
    if (M <= 0 || nv <= 0 || ne <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    const RadOpdDesc list[] = { opd(D, M, ne), opd(D, nv, ne), opd(RAD_F32, M, nv) };
    CDNA_PICK(list);
}

int cdna_shape_gemm_nt_q_fp8(const RadParam* p, int n_p, int operand, RadOpdDesc* out)
{
    const int64_t M = gi(p, n_p, "M", 0), N = gi(p, n_p, "N", 0), K = gi(p, n_p, "K", 0);
    if (M <= 0 || N <= 0 || K <= 0) return RAD_E_UNSUPPORTED;
    int64_t group = gi(p, n_p, "group", 0);
    if (group <= 0) group = CDNA_FP8_BLOCK;
    const int64_t kb = (K + group - 1) / group, nb = (N + group - 1) / group;
    const char* q = gs(p, n_p, "dtype");
    const bool i8a8 = q && !std::strcmp(q, "i8a8");
    const bool a8   = q && (!std::strcmp(q, "fp8a8") || !std::strcmp(q, "fp8a8f32") || i8a8);

    RadOpdDesc list[kGemmQNoperands];
    list[0] = opd(i8a8 ? (uint32_t)RAD_I8 : (a8 ? (uint32_t)RAD_F8E4M3 : (uint32_t)RAD_BF16), M, K);
    list[1] = a8 ? in_unit(opd((uint32_t)RAD_F32, M, kb)) : opd_none();
    list[2] = opd(i8a8 ? (uint32_t)RAD_I8 : (uint32_t)RAD_F8E4M3, N, K);
    list[3] = in_unit(opd((uint32_t)RAD_F32, i8a8 ? N : nb, kb));
    list[4] = opd((uint32_t)RAD_BF16, M, N);
    list[5] = opd_none();
    list[6] = opd_none();
    return pick(out, operand, list, kGemmQNoperands);
}

int cdna_shape_gemm_nt_q_i8a8(const RadParam* p, int n_p, int operand, RadOpdDesc* out)
{
    const int64_t M = gi(p, n_p, "M", 0), N = gi(p, n_p, "N", 0), K = gi(p, n_p, "K", 0);
    if (M <= 0 || N <= 0 || K <= 0) return RAD_E_UNSUPPORTED;
    int64_t group = gi(p, n_p, "group", 0);
    if (group <= 0) group = 128;
    if (K % group) return RAD_E_UNSUPPORTED;
    const int64_t kb = K / group;
    RadOpdDesc list[kGemmQNoperands];
    list[0] = opd((uint32_t)RAD_I8, M, K);
    list[1] = in_unit(opd((uint32_t)RAD_F32, M, kb));
    list[2] = opd((uint32_t)RAD_I8, N, K);
    list[3] = in_unit(opd((uint32_t)RAD_BF16, N, kb));
    list[4] = opd((uint32_t)RAD_BF16, M, N);
    list[5] = opd_none();
    list[6] = opd_none();
    return pick(out, operand, list, kGemmQNoperands);
}

int cdna_shape_attn_paged(const RadParam* p, int n_p, int operand, RadOpdDesc* out)
{
    const int64_t M   = gi(p, n_p, "q_len", 0);
    const int64_t hd  = gi(p, n_p, "head_dim", 0);
    const int64_t bs  = gi(p, n_p, "block_size", 16);
    const int64_t gqa = gi(p, n_p, "gqa", 1);
    const int64_t nh  = gi(p, n_p, "n_head", gqa);
    if (M <= 0 || hd <= 0 || bs <= 0 || gqa <= 0 || nh <= 0 || nh % gqa) return RAD_E_UNSUPPORTED;
    const int64_t kvh = nh / gqa;
    const int64_t S   = 1;
    int64_t ctx = gi(p, n_p, "ctx", 0);
    if (ctx < M) ctx = M;
    const int64_t max_blocks = (ctx + bs - 1) / bs;

    const uint32_t Q  = act_dt(p, n_p);
    const uint32_t kv = rad_dtype_parse(gs(p, n_p, "kv_dtype"));
    const uint32_t KV = kv == (uint32_t)RAD_DT_INVALID ? Q : kv;
    if (KV == (uint32_t)RAD_I8) return RAD_E_UNSUPPORTED;

    const RadOpdDesc list[] = {
        opd(Q,  S * M, nh, hd),
        opd(KV, max_blocks, kvh, bs, 2 * hd),
        opd_idx(S, max_blocks, -1, 0, max_blocks),
        opd_idx(S, 0, ctx),
        opd_none(),
        opd_none(),
        opd_none(),
        opd(Q,  S * M, nh, hd)
    };
    CDNA_PICK(list);
}

int cdna_shape_row_topk(const RadParam* p, int n_p, int operand, RadOpdDesc* out)
{
    const int64_t M = gi(p, n_p, "M", 0), N = gi(p, n_p, "N", 0), R = gi(p, n_p, "R", 0);
    if (M <= 0 || N <= 0 || R <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    const RadOpdDesc list[] = {
        opd(D, M, N), opd((uint32_t)RAD_I32, M, R), opd((uint32_t)RAD_F32, M, R),
        opd((uint32_t)RAD_F32, M, R, 2)
    };
    CDNA_PICK(list);
}

int cdna_shape_dflash_select(const RadParam* p, int n_p, int operand, RadOpdDesc* out)
{
    const int64_t M     = gi(p, n_p, "M", 0);
    const int64_t steps = gi(p, n_p, "steps", 0);
    const int64_t K     = gi(p, n_p, "top_k", 0);
    const int64_t R     = gi(p, n_p, "rank", 0);
    const int64_t nv    = gi(p, n_p, "n_vocab", 0);
    const int64_t astr  = gi(p, n_p, "anchor_stride", 1);
    if (M <= 0 || steps <= 0 || K <= 0 || R <= 0 || nv <= 0 || astr <= 0) return RAD_E_UNSUPPORTED;
    const int64_t rows = M * steps;
    const RadOpdDesc list[] = {
        opd_idx(rows, nv, -1, 0, K),
        opd((uint32_t)RAD_F32, rows, K),
        opd((uint32_t)RAD_BF16, rows, R),
        opd_idx(M * astr, nv),
        opd((uint32_t)RAD_BF16, nv, R),
        opd((uint32_t)RAD_BF16, nv, R),
        opd_idx(M, nv, -1, 0, steps)
    };
    CDNA_PICK(list);
}

int cdna_shape_sample_argmax(const RadParam* p, int n_p, int operand, RadOpdDesc* out)
{
    int64_t M = 0, nv = 0;
    if (sample_vocab(p, n_p, &M, &nv) < 0) return RAD_E_UNSUPPORTED;
    const RadOpdDesc list[] = {
        opd((uint32_t)RAD_F32, M, nv), opd_params(M, 0, 0), opd((uint32_t)RAD_I32, M)
    };
    CDNA_PICK(list);
}

int cdna_shape_sample_temp(const RadParam* p, int n_p, int operand, RadOpdDesc* out)
{
    int64_t M = 0, nv = 0;
    if (sample_vocab(p, n_p, &M, &nv) < 0) return RAD_E_UNSUPPORTED;
    const RadOpdDesc list[] = { opd((uint32_t)RAD_F32, M, nv), opd_params(M, 0, 0) };
    CDNA_PICK(list);
}

int cdna_shape_sample_mask(const RadParam* p, int n_p, int operand, RadOpdDesc* out)
{
    int64_t M = 0, nv = 0;
    if (sample_vocab(p, n_p, &M, &nv) < 0) return RAD_E_UNSUPPORTED;
    const RadOpdDesc list[] = {
        opd((uint32_t)RAD_F32, M, nv), opd_params(M, 0, M),
        opd((uint32_t)RAD_I32, M, (nv + 31) / 32)
    };
    CDNA_PICK(list);
}

int cdna_shape_sample_logprobs(const RadParam* p, int n_p, int operand, RadOpdDesc* out)
{
    int64_t M = 0, nv = 0;
    if (sample_vocab(p, n_p, &M, &nv) < 0) return RAD_E_UNSUPPORTED;
    const int64_t k = gi(p, n_p, "k", 0);
    if (k <= 0) return RAD_E_UNSUPPORTED;
    const RadOpdDesc list[] = {
        opd((uint32_t)RAD_F32, M, nv), opd_params(M, 0, 0),
        opd((uint32_t)RAD_F32, M, 2 + 2 * k)
    };
    CDNA_PICK(list);
}

int cdna_shape_sample_topk(const RadParam* p, int n_p, int operand, RadOpdDesc* out)
{
    int64_t M = 0, nv = 0;
    if (sample_vocab(p, n_p, &M, &nv) < 0) return RAD_E_UNSUPPORTED;
    const int64_t nc = nv < (int64_t)kCand ? nv : (int64_t)kCand;
    const RadOpdDesc list[] = {
        opd((uint32_t)RAD_F32, M, nv), opd_params(M, 0, 0),
        opd((uint32_t)RAD_I32, M, nc), opd((uint32_t)RAD_F32, M, nc),
        opd((uint32_t)RAD_I32, M, 2 * nc)
    };
    CDNA_PICK(list);
}

int cdna_shape_sample_narrow(const RadParam* p, int n_p, int operand, RadOpdDesc* out)
{
    const int64_t M  = gi(p, n_p, "M", 0);
    const int64_t nc = gi(p, n_p, "n_cand", 0);
    if (M <= 0 || nc <= 0) return RAD_E_UNSUPPORTED;
    const RadOpdDesc list[] = {
        opd_idx(M, nc, -1, 0, nc), opd((uint32_t)RAD_F32, M, nc), opd_params(M, 0, 0)
    };
    CDNA_PICK(list);
}

int cdna_shape_sample_pick(const RadParam* p, int n_p, int operand, RadOpdDesc* out)
{
    const int64_t M  = gi(p, n_p, "M", 0);
    const int64_t nc = gi(p, n_p, "n_cand", 0);
    if (M <= 0 || nc <= 0) return RAD_E_UNSUPPORTED;
    const RadOpdDesc list[] = {
        opd_idx(M, nc, -1, 0, nc), opd((uint32_t)RAD_F32, M, nc),
        opd_params(M, 0, 0), opd((uint32_t)RAD_I32, M)
    };
    CDNA_PICK(list);
}

int cdna_shape_sample_penalties(const RadParam* p, int n_p, int operand, RadOpdDesc* out)
{
    int64_t M = 0, nv = 0;
    if (sample_vocab(p, n_p, &M, &nv) < 0) return RAD_E_UNSUPPORTED;
    const RadOpdDesc list[] = {
        opd((uint32_t)RAD_F32, M, nv), opd_params(M, kHist, 0),
        opd_idx(M, nv, -1, RAD_OPD_F_IDX_HISTORY, kHist)
    };
    CDNA_PICK(list);
}

int cdna_shape_sample_dry(const RadParam* p, int n_p, int operand, RadOpdDesc* out)
{
    int64_t M = 0, nv = 0;
    if (sample_vocab(p, n_p, &M, &nv) < 0) return RAD_E_UNSUPPORTED;
    RadOpdDesc brk = opd_idx(M, 2, -1, 0, kHist);
    brk.dtype = (uint32_t)RAD_U8;
    const RadOpdDesc list[] = {
        opd((uint32_t)RAD_F32, M, nv), opd_params(M, kHist, 0),
        opd_idx(M, nv, -1, RAD_OPD_F_IDX_HISTORY, kHist), brk
    };
    CDNA_PICK(list);
}

int cdna_shape_sample_ngram_ban(const RadParam* p, int n_p, int operand, RadOpdDesc* out)
{
    int64_t M = 0, nv = 0;
    if (sample_vocab(p, n_p, &M, &nv) < 0) return RAD_E_UNSUPPORTED;
    const RadOpdDesc list[] = {
        opd((uint32_t)RAD_F32, M, nv), opd_params(M, kHist, 0),
        opd_idx(M, nv, -1, RAD_OPD_F_IDX_HISTORY, kHist),
        opd_idx(M, 64, -1, 0, 2),
        opd((uint32_t)RAD_I32, M, (nv + 31) / 32)
    };
    CDNA_PICK(list);
}

}  /* extern "C" */
