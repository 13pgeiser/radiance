/* cdna_sample_pre_f32.hip -- sample_penalties, sample_dry, sample_ngram_ban for AMD CDNA (Wave64).
 *
 * Matches libref/ref_sample.cpp's exact operand layout and RadSampleParams semantics.
 */

#include <hip/hip_runtime.h>
#include <cfloat>
#include <math.h>
#include <stdint.h>

#include "cdna_plugin.h"
#include "cdna_common.h"
#include "cdna_args.h"
#include "cdna_launch.h"
#include "rad_sample.h"

namespace {

enum : int { kBlock = 256 };

__device__ __forceinline__ bool hist_window_dev(const RadSampleParams& sp, int32_t last_n,
                                                int hmax, int* ho_out, int* hl_out)
{
    if (last_n == 0) return false;
    int hl = sp.hist_len;
    int ho = sp.hist_off < 0 ? 0 : sp.hist_off;
    if (ho > hmax) ho = hmax;
    if (hl > hmax - ho) hl = hmax - ho;
    if (last_n > 0 && hl > last_n) {
        ho += hl - last_n;
        hl = last_n;
    }
    *ho_out = ho;
    *hl_out = hl;
    return hl > 0;
}

/* ---- sample_penalties: logits, params, history --------------------------------------------- */
__global__ void __launch_bounds__(kBlock)
sample_penalties_kernel(float* __restrict__ logits, const RadSampleParams* __restrict__ params,
                        const int32_t* __restrict__ hist, int n_vocab, int hmax, int vocab_off,
                        long long l_ld, long long h_ld)
{
    const int m = (int)blockIdx.x;
    const RadSampleParams sp = params[m];
    if (!(sp.flags & RAD_SP_PENALTY)) return;
    const float rep = sp.rep_penalty, freq = sp.freq_penalty, pres = sp.pres_penalty;
    if (rep == 1.0f && freq == 0.0f && pres == 0.0f) return;

    int ho = 0, hl = 0;
    if (!hist_window_dev(sp, sp.penalty_last_n, hmax, &ho, &hl)) return;

    const int32_t* hrow = hist   + (long long)m * h_ld + ho;
    float*         lrow = logits + (long long)m * l_ld;

    for (int i = (int)threadIdx.x; i < hl; i += kBlock) {
        const int32_t tok = hrow[i];
        const int col = tok - vocab_off;
        if (tok < 0 || col < 0 || col >= n_vocab) continue;

        bool first = true;
        int count = 0;
        for (int j = 0; j < hl; ++j) {
            if (hrow[j] != tok) continue;
            if (j < i) { first = false; break; }
            ++count;
        }
        if (!first) continue;

        float v = lrow[col];
        v = (v > 0.0f) ? (v / rep) : (v * rep);
        v -= (float)count * freq;
        v -= pres;
        lrow[col] = v;
    }
}

__device__ __forceinline__ float dry_penalty_dev(float multiplier, float base, int e)
{
    float pen = multiplier;
    if (base == 1.0f) return pen;
    const float lim = FLT_MAX / base;
    for (int i = 0; i < e; ++i) {
        if (pen > lim) break;
        pen *= base;
    }
    return pen;
}

/* ---- sample_dry: logits, params, history, [breakers (u8 per history position)] ------------- */
__global__ void __launch_bounds__(kBlock)
sample_dry_kernel(float* __restrict__ logits, const RadSampleParams* __restrict__ params,
                  const int32_t* __restrict__ hist, const uint8_t* __restrict__ brk,
                  int n_vocab, int hmax, int vocab_off,
                  long long l_ld, long long h_ld, long long b_ld)
{
    const int m = (int)blockIdx.x;
    const RadSampleParams sp = params[m];
    if (!(sp.flags & RAD_SP_DRY) || !(sp.dry_multiplier > 0.0f)) return;
    const int allowed = sp.dry_allowed_length > 0 ? sp.dry_allowed_length : 2;

    int ho = 0, hl = 0;
    if (!hist_window_dev(sp, sp.dry_penalty_last_n, hmax, &ho, &hl)) return;
    if (hl <= allowed) return;
    const int cap = (sp.dry_rep_limit > 0 && sp.dry_rep_limit < hl) ? sp.dry_rep_limit : hl;
    if (cap < allowed) return;

    const int32_t* hrow = hist + (long long)m * h_ld + ho;
    const uint8_t* brow = brk ? (brk + (long long)m * b_ld + ho) : nullptr;
    float*         lrow = logits + (long long)m * l_ld;
    const float    base = sp.dry_base > 0.0f ? sp.dry_base : 1.75f;

    /* For each position j in [0, hl - 1), check if it is the FIRST non-exempt occurrence of
     * `next = hrow[j + 1]` that has a match >= allowed, and if so scan all j' with
     * `hrow[j' + 1] == next` to find the longest match length L. */
    for (int j = (int)threadIdx.x; j + 1 < hl; j += kBlock) {
        if (brow && brow[j + 1] != 0) continue;
        const int32_t next = hrow[j + 1];
        const int col = next - vocab_off;
        if (next < 0 || col < 0 || col >= n_vocab) continue;

        /* Check if an earlier position j0 < j already handles `next`. */
        bool earlier = false;
        for (int j0 = 0; j0 < j; ++j0) {
            if (hrow[j0 + 1] != next) continue;
            if (brow && brow[j0 + 1] != 0) continue;
            const int lim0 = (j0 + 1 < cap) ? (j0 + 1) : cap;
            int n0 = 0;
            while (n0 < lim0 && hrow[j0 - n0] == hrow[hl - 1 - n0]) ++n0;
            if (n0 >= allowed) { earlier = true; break; }
        }
        if (earlier) continue;

        int best_L = 0;
        for (int j1 = j; j1 + 1 < hl; ++j1) {
            if (hrow[j1 + 1] != next) continue;
            if (brow && brow[j1 + 1] != 0) continue;
            const int lim1 = (j1 + 1 < cap) ? (j1 + 1) : cap;
            int n1 = 0;
            while (n1 < lim1 && hrow[j1 - n1] == hrow[hl - 1 - n1]) ++n1;
            if (n1 >= allowed && n1 > best_L) best_L = n1;
        }
        if (best_L >= allowed) {
            lrow[col] -= dry_penalty_dev(sp.dry_multiplier, base, best_L - allowed);
        }
    }
}

/* ---- sample_ngram_ban: logits, params, history, ngram [M, 2], [whitelist] ------------------ */
__global__ void __launch_bounds__(kBlock)
sample_ngram_ban_kernel(float* __restrict__ logits, const RadSampleParams* __restrict__ params,
                        const int32_t* __restrict__ hist, const int32_t* __restrict__ ngram,
                        const uint32_t* __restrict__ whitelist,
                        int n_vocab, int hmax, int vocab_off,
                        long long l_ld, long long h_ld, long long ng_ld, long long wl_ld)
{
    const int m = (int)blockIdx.x;
    const int n       = ngram[(long long)m * ng_ld + 0];
    const int win_req = ngram[(long long)m * ng_ld + 1];
    if (n <= 0) return;

    int ho = 0, hl = 0;
    if (!hist_window_dev(params[m], -1, hmax, &ho, &hl)) return;
    if (hl < n) return;
    const int win = (win_req > 0 && win_req < hl) ? win_req : hl;
    const int search_start = hl - win;
    const int search_end   = hl - n + 1;
    if (search_end <= search_start) return;

    const int32_t*  hrow = hist + (long long)m * h_ld + ho;
    const uint32_t* wrow = whitelist ? (whitelist + (long long)m * wl_ld) : nullptr;
    float*          lrow = logits + (long long)m * l_ld;
    const int plen = n - 1;
    const int p0   = hl - plen;

    for (int idx = search_start + (int)threadIdx.x; idx < search_end; idx += kBlock) {
        bool match = true;
        for (int j = 0; j < plen; ++j) {
            if (hrow[idx + j] != hrow[p0 + j]) { match = false; break; }
        }
        if (!match) continue;
        const int32_t tok = hrow[idx + plen];
        const int col = tok - vocab_off;
        if (tok < 0 || col < 0 || col >= n_vocab) continue;
        if (wrow && ((wrow[col >> 5] >> (col & 31)) & 1u)) continue;
        lrow[col] = -INFINITY;
    }
}

bool check_params_tensor(const RadTensor* pr, long long M)
{
    if (!pr || !pr->data) return false;
    if (pr->dtype != RAD_U32 && pr->dtype != RAD_I32 && pr->dtype != RAD_F32) return false;
    return cdna_numel(pr) * 4 >= M * (long long)sizeof(RadSampleParams);
}

}  // namespace

extern "C" int cdna_rad_sample_penalties(const RadArgs* a, RadStream stream)
{
    const RadTensor* L  = cdna_opt(a, 0);
    const RadTensor* Pr = cdna_opt(a, 1);
    const RadTensor* H  = cdna_opt(a, 2);
    if (!L || !Pr || !H) return CDNA_NO(RAD_E_INVAL);
    if (L->dtype != RAD_F32 || H->dtype != RAD_I32) return CDNA_NO(RAD_E_DTYPE);

    const long long n_vocab   = cdna_geti_or(a, "n_vocab", cdna_dim(L, (int)L->rank - 1));
    const long long vocab_off = cdna_geti_or(a, "vocab_off", 0);
    if (n_vocab <= 0) return CDNA_NO(RAD_E_SHAPE);
    long long M = 0, mh = 0;
    const long long l_ld = cdna_rows_pitch(L, n_vocab, &M);
    if (l_ld < 0 || M <= 0 || !check_params_tensor(Pr, M)) return CDNA_NO(RAD_E_SHAPE);
    const long long hmax = cdna_numel(H) / M;
    if (hmax <= 0) return CDNA_NO(RAD_E_SHAPE);
    const long long h_ld = cdna_rows_pitch(H, hmax, &mh);
    if (h_ld < 0 || mh != M) return CDNA_NO(RAD_E_SHAPE);

    CDNA_KLAUNCH(sample_penalties_kernel, dim3((unsigned)M), dim3(kBlock), (hipStream_t)(uintptr_t)stream,
                 (float*)cdna_p(L), (const RadSampleParams*)cdna_p(Pr), (const int32_t*)cdna_p(H),
                 (int)n_vocab, (int)hmax, (int)vocab_off, l_ld, h_ld);
    return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
}

extern "C" int cdna_rad_sample_dry(const RadArgs* a, RadStream stream)
{
    const RadTensor* L   = cdna_opt(a, 0);
    const RadTensor* Pr  = cdna_opt(a, 1);
    const RadTensor* H   = cdna_opt(a, 2);
    const RadTensor* Brk = cdna_opt(a, 3);
    if (!L || !Pr || !H) return CDNA_NO(RAD_E_INVAL);
    if (L->dtype != RAD_F32 || H->dtype != RAD_I32) return CDNA_NO(RAD_E_DTYPE);
    if (Brk && Brk->dtype != RAD_U8 && Brk->dtype != RAD_I8 && Brk->dtype != RAD_BOOL)
        return CDNA_NO(RAD_E_DTYPE);

    const long long n_vocab   = cdna_geti_or(a, "n_vocab", cdna_dim(L, (int)L->rank - 1));
    const long long vocab_off = cdna_geti_or(a, "vocab_off", 0);
    if (n_vocab <= 0) return CDNA_NO(RAD_E_SHAPE);
    long long M = 0, mh = 0, mb = 0;
    const long long l_ld = cdna_rows_pitch(L, n_vocab, &M);
    if (l_ld < 0 || M <= 0 || !check_params_tensor(Pr, M)) return CDNA_NO(RAD_E_SHAPE);
    const long long hmax = cdna_numel(H) / M;
    if (hmax <= 0) return CDNA_NO(RAD_E_SHAPE);
    const long long h_ld = cdna_rows_pitch(H, hmax, &mh);
    const long long b_ld = Brk ? cdna_rows_pitch(Brk, hmax, &mb) : hmax;
    if (h_ld < 0 || b_ld < 0 || mh != M || (Brk && mb != M)) return CDNA_NO(RAD_E_SHAPE);

    CDNA_KLAUNCH(sample_dry_kernel, dim3((unsigned)M), dim3(kBlock), (hipStream_t)(uintptr_t)stream,
                 (float*)cdna_p(L), (const RadSampleParams*)cdna_p(Pr), (const int32_t*)cdna_p(H),
                 Brk ? (const uint8_t*)cdna_p(Brk) : nullptr,
                 (int)n_vocab, (int)hmax, (int)vocab_off, l_ld, h_ld, b_ld);
    return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
}

extern "C" int cdna_rad_sample_ngram_ban(const RadArgs* a, RadStream stream)
{
    const RadTensor* L  = cdna_opt(a, 0);
    const RadTensor* Pr = cdna_opt(a, 1);
    const RadTensor* H  = cdna_opt(a, 2);
    const RadTensor* NG = cdna_opt(a, 3);
    const RadTensor* WL = cdna_opt(a, 4);
    if (!L || !Pr || !H || !NG) return CDNA_NO(RAD_E_INVAL);
    if (L->dtype != RAD_F32 || H->dtype != RAD_I32 || NG->dtype != RAD_I32)
        return CDNA_NO(RAD_E_DTYPE);
    if (WL && WL->dtype != RAD_U32 && WL->dtype != RAD_I32) return CDNA_NO(RAD_E_DTYPE);

    const long long n_vocab   = cdna_geti_or(a, "n_vocab", cdna_dim(L, (int)L->rank - 1));
    const long long vocab_off = cdna_geti_or(a, "vocab_off", 0);
    if (n_vocab <= 0) return CDNA_NO(RAD_E_SHAPE);
    long long M = 0, mh = 0, mng = 0, mwl = 0;
    const long long l_ld = cdna_rows_pitch(L, n_vocab, &M);
    if (l_ld < 0 || M <= 0 || !check_params_tensor(Pr, M)) return CDNA_NO(RAD_E_SHAPE);
    const long long hmax   = cdna_numel(H) / M;
    const long long wwords = (n_vocab + 31) / 32;
    if (hmax <= 0) return CDNA_NO(RAD_E_SHAPE);
    const long long h_ld  = cdna_rows_pitch(H, hmax, &mh);
    const long long ng_ld = cdna_rows_pitch(NG, 2, &mng);
    const long long wl_ld = WL ? cdna_rows_pitch(WL, wwords, &mwl) : wwords;
    if (h_ld < 0 || ng_ld < 0 || wl_ld < 0 || mh != M || mng < M || (WL && mwl < M))
        return CDNA_NO(RAD_E_SHAPE);

    CDNA_KLAUNCH(sample_ngram_ban_kernel, dim3((unsigned)M), dim3(kBlock), (hipStream_t)(uintptr_t)stream,
                 (float*)cdna_p(L), (const RadSampleParams*)cdna_p(Pr), (const int32_t*)cdna_p(H),
                 (const int32_t*)cdna_p(NG), WL ? (const uint32_t*)cdna_p(WL) : nullptr,
                 (int)n_vocab, (int)hmax, (int)vocab_off, l_ld, h_ld, ng_ld, wl_ld);
    return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
}
