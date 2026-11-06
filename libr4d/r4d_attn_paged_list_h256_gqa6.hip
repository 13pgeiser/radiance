// R4D paged attention over a selected key list (attn_paged_list): head_dim 256, 6 queries per KV
// head, paged block 16, decode and verify rows. The split-KV decode kernel of
// r4d_attn_decode_h256_gqa6.hip with its O_LIST bit, and that file's merge, unchanged.
//
// What the op is (docs/OPS.md): attn_paged's operands plus `sel_slots` [rows, sel_max] int32 and
// `sel_count` [rows] int32. Query row r attends to exactly the keys at token positions
// sel_slots[r, 0 .. sel_count[r]) of its sequence, mapped to (page, row) through the sequence's
// block table; entries past the count are not read (a selector pads them with -1). The list is the
// whole mask: no causal bound, no window, no sink of the kernel's own. One list a (row, layer) is
// shared by every KV head, which is the shape a latent sparse-attention selector produces (D-LSA,
// arXiv 2610.42147: sink + top-k + window, ~4.6k keys of a 512k context). Entries must be valid
// positions below the sequence's length; ascending order is what a selector gives and keeps
// neighbouring keys on one page, but the result does not depend on it beyond rounding.
//
// The launch takes each query row as a sequence of its own (R4DArgs::list): num_seqs = rows,
// q_len 1, seqused_k = sel_count, and the kernel walks list indices where the dense kernel walks
// positions. Everything downstream of the key address is the dense decode's: the tile loop, the
// lazy-max softmax, the f16 partials, the split law over sel_max instead of max_ctx, and the merge
// (whose segment count it reads from seqused_k, here the count). So with a list of every position,
// one row a sequence and the same split count, the output is attn_paged's bit for bit; a different
// split count (attn_paged splits its law over max_ctx) differs by merge rounding only.
//
// Cost model. A row is one wave of 6 live query rows (the gqa group), as in the dense decode of one
// sequence; what changes is the key address. Lane l resolves key l of a 16-key tile through the
// list (loaded a tile ahead) and the block table, so a tile costs one dependent table read before
// its K and V loads instead of none. A key's K and V rows are each 256 contiguous elements, so the
// gather reads whole 256-byte (fp8) or 512-byte (bf16) runs: sparse at page grain, dense at the
// DRAM-burst grain.
//
// Measured (R9700, one decode row, one layer, r4d_attn_list_test --bench, calls rotating over
// up to 16 layers' caches): 4612 keys take 31-32 us over fp8 and 53-57 us over bf16 at any context,
// where attn_paged takes 136 / 465 / 2048 us (fp8) and 245 / 900 / 3762 us (bf16) at 32k / 128k /
// 512k. Against the list length (fp8, --sizes): 12 us at 16 keys (the two launches and one tile's
// latency), 16 at 1024, 31 at 4612, 70 at 16384, i.e. ~3.3 ns a key past the floor, about the
// dense decode's bandwidth.
//
// Design credit: the slot-list key source of saber-engine's split-KV decode
// (crates/saber-kernels/hip/sattn_decode.h, KeyMap::List; Apache-2.0, GGZ14/saber-engine) is the
// same idea over a pre-resolved physical slot list. No code is taken from it; the kernel here is
// radiance's own decode body.
//
// Caches: bf16, fp8 (e4m3 with per-(sequence, kv head) descales), fp8_v4 and k6_v4, the four the
// dense decode serves; the address change is the same for all of them.
#include "r4d.h"
#include "r4d_attn_args.h"
#include "r4d_common.h"
#include <climits>
#include <cmath>
#include <cstring>
#include <algorithm>
using std::max;
// The decode kernel uses helpers from the prefill unit, so prefill is included first.
// Nothing here instantiates r4d_attn_prefill_kernel.
#include "r4d_attn_prefill_h256_gqa6.hip"
#include "r4d_attn_decode_h256_gqa6.hip"

#define CHK() do { hipError_t e_ = hipGetLastError(); if (e_ != hipSuccess) return -100 - (int)e_; } while (0)

#define L_HEAD_DIM 256
#define L_GQA        6
#define L_TILE      16
// The dense h256/gqa6 decode's option set (D_OPT in r4d_attn_paged_h256_gqa6.hip) plus O_LIST.
// O_LIST turns off BTS (a list tile has no table entries to stage); GPREV is off at one wave.
#define L_OPT (3429947 | O_LIST)
// Over the fp8 cache also O_KRAW: an m-tile's sixteen K fragment loads in one round, which pays
// here where a segment is four or five tiles and every tile's K is a fresh gather. One row, 4612
// keys, us a call (R9700, 128k context): fp8 35.4 -> 32.3 (16384 keys 77.5 -> 69.9); over bf16 it
// loses (57.6 -> 61.5; the raw round holds 64 more VGPRs and spills 59 against 43). Not tried on
// fp8_v4; k6_v4 refuses it. Loading the page a tile earlier still (the list entry two tiles ahead)
// gained 1-2 % and is not taken.
// The merge constants of the dense decode (D_JPB, D_VECMIN there).
#define L_JPB 2
#define L_VECMIN 256

extern "C" long r4d_attn_list_h256_gqa6_scratch_bytes(const R4DArgs* a) {
    return r4d_decode_scratch(a, r4d_decode_splits(a, L_TILE), L_OPT);
}

// a->num_seqs is the row count; see the header. Returns 0, -1 head_dim or block size, -2 gqa,
// -4 not a list launch (q_len != 1 or cu_q set), or -100 - hipError_t.
template <int KVP, int XOPT = 0>
static int list_launch(const R4DArgs* a, hipStream_t s) {
    if (a->head_dim != L_HEAD_DIM || a->block_size != 16) return -1;
    if (a->q_heads / a->kv_heads != L_GQA) return -2;
    if (a->q_len != 1 || a->cu_q || !a->list) return -4;
    const int splits = r4d_decode_splits(a, L_TILE);
    constexpr int OPT = L_OPT | XOPT | ((KVP == 0 && XOPT == 0) ? O_KRAW : 0);
    hipLaunchKernelGGL((r4d_attn_decode_kernel<1, L_TILE, L_HEAD_DIM, L_GQA, 16, KVP, OPT>),
                       dim3(splits, a->kv_heads, a->num_seqs), dim3(32), 0, s, *a, splits);
    CHK();
    // As the dense decode: the wave merge while the segments fit a wave and the rows fill the card.
    const int jobs3 = r4d_q_total(*a) * a->q_heads;
    if (splits <= 64 && jobs3 >= L_VECMIN)
        hipLaunchKernelGGL((r4d_attn_splitkv_combine_vec_kernel<L_HEAD_DIM, 4, 1, L_JPB>),
                           dim3((jobs3 + L_JPB - 1) / L_JPB), dim3(32 * L_JPB), 0, s, *a, splits,
                           L_TILE);
    else
        hipLaunchKernelGGL((r4d_attn_splitkv_combine_kernel<L_HEAD_DIM, 4, 1>), dim3(jobs3),
                           dim3(256), splits * sizeof(float), s, *a, splits, L_TILE);
    CHK();
    return 0;
}

extern "C" int r4d_attn_list_h256_gqa6_bf16kv(const R4DArgs* a, hipStream_t s) {
    return list_launch<1>(a, s);
}
extern "C" int r4d_attn_list_h256_gqa6_fp8kv(const R4DArgs* a, hipStream_t s) {
    return list_launch<0>(a, s);
}
extern "C" int r4d_attn_list_h256_gqa6_fp8v4kv(const R4DArgs* a, hipStream_t s) {
    return list_launch<0, O_V4>(a, s);
}
extern "C" int r4d_attn_list_h256_gqa6_k6v4kv(const R4DArgs* a, hipStream_t s) {
    return list_launch<0, O_V4 | O_K6>(a, s);
}

// ============================================================== the plugin ABI entry points
//
// Operands: attn_paged's eight (r4d_attn_args.h, AP_*), then the list.
enum { AL_SLOTS = AP_OUT + 1, AL_COUNT };

/* The launch's view (see the header): the step's rows become the launch's sequences. `row` is a
 * token's bytes in a (block, head) page, as fill_paged_row takes it. */
static int list_fill(const RadArgs* a, R4DArgs* r, long long row) {
    const int sp = split_of(a);
    if (sp < 0) return R4D_NO(RAD_E_INVAL);
    int rc = fill_paged_row(a, r, L_HEAD_DIM, row);
    if (rc != RAD_OK) return rc;
    const RadTensor* sl = r4d_opt(a, AL_SLOTS);
    const RadTensor* sc = r4d_opt(a, AL_COUNT);
    if (!sl || !sc) return R4D_NO(RAD_E_INVAL);
    if (sl->dtype != RAD_I32 || sc->dtype != RAD_I32) return R4D_NO(RAD_E_DTYPE);
    const long long rows = r->total_q;
    /* sel_slots may be a row slice of a wider plane (its pitch is read); sel_count is dense. */
    if (sl->rank != 2 || sl->shape[0] != rows || sl->shape[1] < 1) return R4D_NO(RAD_E_SHAPE);
    if (sl->stride[1] != 1 || sl->stride[0] < sl->shape[1]) return R4D_NO(RAD_E_STRIDE);
    if (r4d_numel(sc) != rows) return R4D_NO(RAD_E_SHAPE);
    if (!r4d_contig(sc)) return R4D_NO(RAD_E_STRIDE);
    if (rows > INT_MAX) return R4D_NO(RAD_E_SHAPE);

    /* row -> sequence, as the step has it: cu_seqlens when ragged, else a uniform q_len */
    r->list      = (const int*)sl->data;
    r->list_ld   = (long)sl->stride[0];
    r->list_cu   = r->cu_q;
    r->list_seqs = r->num_seqs;
    r->list_qlen = r->cu_q ? 1 : (int)(rows / r->num_seqs);

    r->num_seqs  = (int)rows;
    r->q_len     = 1;
    r->cu_q      = nullptr;
    r->total_q   = (int)rows;
    r->seqused_k = (const int*)sc->data;
    r->causal    = 1;           /* key j <= count - 1: the list's own length */
    r->window    = 0;
    /* The split law's span is the list width (sel_max, else the operand's), not the context. */
    long long w = r4d_geti_or(a, "sel_max", 0);
    if (w <= 0 || w > sl->shape[1]) w = sl->shape[1];
    r->max_ctx   = (int)w;
    r->splits    = sp;
    return RAD_OK;
}

/* Split-KV partials. At declare there are parameters and no tensors: rows up to max_seqs * q_len
 * (every verify row has a list of its own), each a sequence of one row over sel_max keys; the size
 * is the maximum over every row count, since S * splits(S) is not monotone in S (see
 * decode_scratch in r4d_attn_paged_h256_gqa6.hip). */
extern "C" int64_t r4d_rad_attn_list_h256_scratch(const RadArgs* a) {
    const int sp = split_of(a);
    if (sp < 0) return R4D_NO(RAD_E_INVAL);
    const long long n_head   = r4d_geti_or(a, "n_head", 0);
    const long long max_seqs = r4d_geti_or(a, "max_seqs", 0);
    if (n_head > 0 && max_seqs > 0) {
        R4DArgs r;
        std::memset(&r, 0, sizeof(r));
        r.head_dim   = L_HEAD_DIM;
        r.q_heads    = (int)n_head;
        const long long gqa = r4d_geti_or(a, "gqa", 1);
        r.kv_heads   = (int)(gqa > 0 ? n_head / gqa : n_head);
        r.q_len      = 1;
        r.block_size = 16;
        r.splits     = sp;
        r.max_ctx    = (int)r4d_geti_or(a, "sel_max", 0);
        if (r.max_ctx <= 0 || r.kv_heads <= 0) return R4D_NO(RAD_E_INVAL);
        const long long rows = max_seqs * std::max(1LL, r4d_geti_or(a, "q_len", 1));
        int64_t worst = 0;
        for (long long n = 1; n <= rows; ++n) {
            r.num_seqs = (int)n;
            const int64_t need = (int64_t)r4d_attn_list_h256_gqa6_scratch_bytes(&r);
            if (need > worst) worst = need;
        }
        return worst;
    }
    R4DArgs r;
    const RadTensor* kv = r4d_opt(a, AP_KV);
    const long long row = kv && kv->rank == 4 ? kv->shape[3] : 512;
    int rc = list_fill(a, &r, row);
    if (rc != RAD_OK) return rc;
    return (int64_t)r4d_attn_list_h256_gqa6_scratch_bytes(&r);
}

template <int KVP, int XOPT = 0>
static int list_entry(const RadArgs* a, RadStream s, long long row) {
    if (check_dims_once() != RAD_OK) return R4D_NO(RAD_E_SHAPE);
    R4DArgs r;
    int rc = list_fill(a, &r, row);
    if (rc != RAD_OK) return rc;
    if (!a->scratch || a->scratch_bytes < (int64_t)r4d_attn_list_h256_gqa6_scratch_bytes(&r))
        return R4D_NO(RAD_E_SCRATCH);
    return list_launch<KVP, XOPT>(&r, (hipStream_t)s);
}

/* A token's row in a (block, head) page: 512 elements (bf16) or bytes (fp8), 400 bytes for fp8_v4,
 * 352 for k6_v4. Absent descales mean 1.0, as for attn_paged. */
extern "C" int r4d_rad_attn_list_h256_bf16(const RadArgs* a, RadStream s) {
    return list_entry<1>(a, s, 512);
}
extern "C" int r4d_rad_attn_list_h256_fp8(const RadArgs* a, RadStream s) {
    return list_entry<0>(a, s, 512);
}
extern "C" int r4d_rad_attn_list_h256_fp8v4(const RadArgs* a, RadStream s) {
    return list_entry<0, O_V4>(a, s, 400);
}
extern "C" int r4d_rad_attn_list_h256_k6v4(const RadArgs* a, RadStream s) {
    return list_entry<0, O_V4 | O_K6>(a, s, 352);
}
