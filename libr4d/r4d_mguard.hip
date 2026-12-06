// r4d_mguard.hip -- Zero-Sync GPU Multilingual Vocab Guard kernels for RDNA4 (gfx1201, wave32).
//
// Two ops, chained-safe (r4d_chain_wait / r4d_chain_done, 0 s_dcache_inv violations, 0 VGPR spills):
//   1. sample_mguard_gate:
//        - Optional deferred speculative commit: row_state[src_row] -> seq_state[dst_slot].
//        - Projects pre-lm_head hidden state `hidden[r]` (BF16/F16/F32) against `a_proj[K, D]`
//          (BF16/F32) via 4 KiB LDS tile + wave32 shuffle reduction.
//        - Advances per-sequence EMA + winner-take-all hysteresis across full speculative chains
//          and trees (`n_pos >= 1` contiguous rows handled chronologically by root block).
//        - Writes `row_state`, optional in-place `seq_state`, `row_gate (k_act, g)`, and
//          `sample_params` (setting `RAD_SP_GREEDY` for inactive rows so downstream `sample_topk`
//          and `sample_merge_topk` take their ~1 us zero-logits-read fast exit!).
//   2. sample_mguard_apply:
//        - Evaluates Rank-2 True-Native-Script Competitive Margin tie-breaker over global top-K
//          candidates `(cand_idx, cand_val)` and applies strictly non-positive finite additive
//          penalties in place to this rank's `logits` shard (`[vocab_off, vocab_off + n_vocab)`).
//
// Credit: Guard model derived from `LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA` (Apache 2.0).

#include "r4d.h"
#include "r4d_args.h"
#include "r4d_chain.h"
#include "r4d_common.h"
#include "r4d_emit.h"
#include "r4d_plugin.h"
#include "rad_sample.h"
#include "mguard_wire.h"

#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace {

static constexpr uint32_t kCommitThreads = 64u;
static constexpr uint32_t kGateThreads   = 256u;
static constexpr uint32_t kApplyThreads  = 64u;
static constexpr uint32_t kGateTileD     = 1024u;
static constexpr uint32_t kWave32        = 32u;

static constexpr uint32_t kSpWords     = (uint32_t)(sizeof(RadSampleParams) / 4u);
static constexpr uint32_t kSpFlagsWord = (uint32_t)(offsetof(RadSampleParams, flags) / 4u);
static constexpr uint32_t kSpTopKWord  = (uint32_t)(offsetof(RadSampleParams, top_k) / 4u);
static_assert(sizeof(RadSampleParams) % 4u == 0u, "RadSampleParams size must be 4-byte multiple");
static_assert(offsetof(RadSampleParams, flags) % 4u == 0u, "flags must be 4-byte aligned");
static_assert(offsetof(RadSampleParams, top_k) % 4u == 0u, "top_k must be 4-byte aligned");

static inline bool mg_chain(const RadArgs* a, long rows) {
    return r4d_geti_or(a, "chain", 0) != 0 && r4d_chain_rows_ok(rows);
}

static inline int mg_rc(int rc) { return rc == RAD_OK ? RAD_OK : R4D_NO(RAD_E_DEVICE); }

static inline bool mg_u32_ok(long long v) {
    return v >= 0 && v <= (long long)UINT32_MAX;
}

__device__ __forceinline__ bool mg_cfg_valid_gate(const RadMguardCfg& c, uint32_t K) {
    if (!isfinite(c.tau_on) || !isfinite(c.tau_off) ||
        !isfinite(c.scale_width) || !isfinite(c.ema_alpha) ||
        !isfinite(c.switch_hysteresis))
        return false;
    if (c.tau_off < 0.0f || c.tau_on < c.tau_off) return false;
    if (!(c.scale_width > 0.0f)) return false;
    if (!(c.ema_alpha > 0.0f) || c.ema_alpha > 1.0f) return false;
    if (c.switch_hysteresis < 0.0f) return false;
    if (c.n_groups != K || K == 0u || K > (uint32_t)kRadMguardMaxGroups) return false;
    return true;
}

__device__ __forceinline__ bool mg_cfg_valid_apply(const RadMguardCfg& c) {
    if (!isfinite(c.margin_lo) || !isfinite(c.margin_hi) ||
        !isfinite(c.native_prob_min) || !isfinite(c.logit_scale))
        return false;
    if (c.margin_lo < 0.0f || c.margin_hi < c.margin_lo) return false;
    if (c.native_prob_min < 0.0f || c.native_prob_min > 1.0f) return false;
    if (!(c.logit_scale > 0.0f)) return false;
    if (c.n_groups == 0u || c.n_groups > (uint32_t)kRadMguardMaxGroups) return false;
    if (c.n_classes == 0u || c.n_classes > (uint32_t)kRadMguardMaxClasses) return false;
    if (c.n_vocab == 0u || c.n_vocab > (uint32_t)INT32_MAX) return false;
    return true;
}

/* ================================================================== Stage 0: deferred commit */

__device__ __forceinline__ void r4d_mguard_commit_run(
    const int32_t* __restrict__ commit, uint32_t commit_ld, uint32_t n_commit,
    const uint32_t* __restrict__ row_state, uint32_t max_rows,
    uint32_t* __restrict__ seq_state, uint32_t max_seqs) {
    const uint32_t idx = blockIdx.x;
    if (idx >= n_commit) return;
    const int32_t dst = commit[(size_t)idx * commit_ld + 0u];
    const int32_t src = commit[(size_t)idx * commit_ld + 1u];
    if (dst < 0 || (uint32_t)dst >= max_seqs || src < 0 || (uint32_t)src >= max_rows) return;
    /* Last-write-wins deduplication if duplicate dst slots appear (race-free, matches CPU).
     * Only let a later valid commit (src in range) supersede this entry. */
    for (uint32_t k = idx + 1u; k < n_commit; ++k) {
        const int32_t ks = commit[(size_t)k * commit_ld + 1u];
        if (commit[(size_t)k * commit_ld + 0u] == dst &&
            ks >= 0 && (uint32_t)ks < max_rows) return;
    }
    const uint32_t* __restrict__ sp = row_state + (size_t)(uint32_t)src * (uint32_t)kRadMguardStateWords;
    uint32_t*       __restrict__ dp = seq_state + (size_t)(uint32_t)dst * (uint32_t)kRadMguardStateWords;
    for (uint32_t w = threadIdx.x; w < (uint32_t)kRadMguardStateWords; w += kCommitThreads) {
        dp[w] = sp[w];
    }
}

template <class CH = R4dUnchained>
__global__ __launch_bounds__(kCommitThreads) void r4d_mguard_commit_kernel(
    const int32_t* __restrict__ commit, uint32_t commit_ld, uint32_t n_commit,
    const uint32_t* __restrict__ row_state, uint32_t max_rows,
    uint32_t* __restrict__ seq_state, uint32_t max_seqs) {
    if constexpr (CH::on) r4d_chain_wait();
    r4d_mguard_commit_run(commit, commit_ld, n_commit, row_state, max_rows, seq_state, max_seqs);
    if constexpr (CH::on) r4d_chain_done();
}

/* ================================================================== Stage 1: project + gate */

__device__ __forceinline__ void r4d_mguard_gate_run(
    const void* __restrict__ hidden, uint32_t h_dtype, uint32_t h_ld,
    const void* __restrict__ a_proj, uint32_t a_dtype, uint32_t a_ld,
    const uint32_t* __restrict__ cfg_u32,
    const RadMguardRowDesc* __restrict__ row_desc,
    uint32_t* __restrict__ seq_state, uint32_t max_seqs,
    uint32_t* __restrict__ row_state, uint32_t max_rows,
    RadMguardGate* __restrict__ row_gate,
    uint32_t* __restrict__ sample_params_u32,
    uint32_t M, uint32_t D, uint32_t K) {
    __shared__ float    s_h[kGateTileD];
    __shared__ float    s_scores[kRadMguardMaxGroups];
    __shared__ float    s_ema[kRadMguardMaxGroups];
    __shared__ uint32_t s_ema_init;
    __shared__ int32_t  s_act_grp;
    __shared__ int32_t  s_k_act;
    __shared__ float    s_g_out;
    __shared__ uint32_t s_cfg_raw[kRadMguardCfgWords];

    const uint32_t tid  = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t m    = blockIdx.x;
    if (m >= M) return;

    const RadMguardRowDesc& d0 = row_desc[m];
    if (d0.parent_row >= 0) {
        /* Check whether any preceding root row covers `m` without crossing another root.
         * If covered, that root block owns `m`; if orphan, zero `row_gate[m]` & `sample_params[m]`
         * so stale RAD_BUF_PERSIST values never leak. */
        bool covered = false;
        for (int32_t p = (int32_t)m - 1; p >= 0; --p) {
            if (row_desc[p].parent_row < 0) {
                const uint32_t pn = (row_desc[p].n_pos > 1) ? (uint32_t)row_desc[p].n_pos : 1u;
                covered = ((uint32_t)p + pn > m);
                break;
            }
        }
        if (covered) return;
        if (tid == 0u) {
            row_gate[m].k_act = -1;
            row_gate[m].g     = 0.0f;
        }
        uint32_t* sp_row = sample_params_u32 + (size_t)m * kSpWords;
        for (uint32_t w = tid; w < kSpWords; w += kGateThreads) sp_row[w] = 0u;
        __syncthreads();
        if (tid == 0u) {
            sp_row[kSpFlagsWord] = RAD_SP_GREEDY;
            sp_row[kSpTopKWord]  = 0u;
        }
        return;
    }

    /* Unguarded row fast path: emit inactive gate + RAD_SP_GREEDY params across owned span. */
    if (d0.seq_slot < 0 || (uint32_t)d0.seq_slot >= max_seqs) {
        uint32_t n_un = (d0.n_pos > 1) ? (uint32_t)d0.n_pos : 1u;
        if (m + n_un > M) n_un = M - m;
        for (uint32_t j = 0u; j < n_un; ++j) {
            const uint32_t r = m + j;
            if (j > 0u && row_desc[r].parent_row < 0) break;
            if (tid == 0u) {
                row_gate[r].k_act = -1;
                row_gate[r].g     = 0.0f;
            }
            uint32_t* sp_row = sample_params_u32 + (size_t)r * kSpWords;
            for (uint32_t w = tid; w < kSpWords; w += kGateThreads) sp_row[w] = 0u;
            __syncthreads();
            if (tid == 0u) {
                sp_row[kSpFlagsWord] = RAD_SP_GREEDY;
                sp_row[kSpTopKWord]  = 0u;
            }
            __syncthreads();
        }
        return;
    }

    if (tid < (uint32_t)kRadMguardCfgWords) s_cfg_raw[tid] = cfg_u32[tid];
    __syncthreads();
    const RadMguardCfg& cfg = *reinterpret_cast<const RadMguardCfg*>(s_cfg_raw);
    const bool cfg_ok = mg_cfg_valid_gate(cfg, K);

    uint32_t n_pos = (d0.n_pos > 1) ? (uint32_t)d0.n_pos : 1u;
    if (m + n_pos > M) n_pos = M - m;
    const uint32_t seq_slot = (uint32_t)d0.seq_slot;

    for (uint32_t j = 0u; j < n_pos; ++j) {
        const uint32_t r = m + j;
        const RadMguardRowDesc& dr = row_desc[r];
        if (j > 0u && dr.parent_row < 0) break;

        if (tid < (uint32_t)kRadMguardMaxGroups) s_scores[tid] = 0.0f;
        __syncthreads();

        /* Tiled dot product: scores[k] = dot(A_proj[k, 0..D), hidden[r, 0..D)). */
        for (uint32_t base = 0u; base < D; base += kGateTileD) {
            const uint32_t tile_n = (D - base < kGateTileD) ? (D - base) : kGateTileD;
            if (h_dtype == 0u) {
                const uint16_t* hr = static_cast<const uint16_t*>(hidden) + (size_t)r * h_ld + base;
                for (uint32_t i = tid; i < tile_n; i += kGateThreads)
                    s_h[i] = rad_mg_bf16_to_f32(hr[i]);
            } else if (h_dtype == 1u) {
                const uint16_t* hr = static_cast<const uint16_t*>(hidden) + (size_t)r * h_ld + base;
                for (uint32_t i = tid; i < tile_n; i += kGateThreads)
                    s_h[i] = rad_mg_f16_to_f32(hr[i]);
            } else {
                const float* hr = static_cast<const float*>(hidden) + (size_t)r * h_ld + base;
                for (uint32_t i = tid; i < tile_n; i += kGateThreads)
                    s_h[i] = hr[i];
            }
            __syncthreads();

            for (uint32_t k = wave; k < K; k += (kGateThreads / kWave32)) {
                float acc = 0.0f;
                if (a_dtype == 0u) {
                    const uint16_t* ar = static_cast<const uint16_t*>(a_proj) + (size_t)k * a_ld + base;
                    for (uint32_t i = lane; i < tile_n; i += kWave32)
                        acc += rad_mg_bf16_to_f32(ar[i]) * s_h[i];
                } else {
                    const float* ar = static_cast<const float*>(a_proj) + (size_t)k * a_ld + base;
                    for (uint32_t i = lane; i < tile_n; i += kWave32)
                        acc += ar[i] * s_h[i];
                }
                acc = r4d_wave_sum(acc);
                if (lane == 0u) s_scores[k] += acc;
            }
            __syncthreads();
        }

        /* Load parent state into shared memory (honor ResetState on any row, e.g. </think> exit). */
        if ((dr.flags & kRadMguardFlagResetState) != 0u) {
            if (tid < (uint32_t)kRadMguardMaxGroups) s_ema[tid] = 0.0f;
            if (tid == 0u) { s_ema_init = 0u; s_act_grp = -1; }
        } else {
            const uint32_t* st_src = nullptr;
            if (j == 0u) {
                st_src = seq_state + (size_t)seq_slot * (uint32_t)kRadMguardStateWords;
            } else {
                const uint32_t p = (dr.parent_row >= (int32_t)m && dr.parent_row < (int32_t)r)
                                       ? (uint32_t)dr.parent_row : m;
                st_src = row_state + (size_t)p * (uint32_t)kRadMguardStateWords;
            }
            if (tid < (uint32_t)kRadMguardMaxGroups)
                s_ema[tid] = (tid < K) ? rad_mg_u32_to_f32(st_src[tid]) : 0.0f;
            if (tid == 0u) {
                s_ema_init = st_src[kRadMguardStateInitOff];
                s_act_grp  = (int32_t)st_src[kRadMguardStateGroupOff];
            }
        }
        __syncthreads();

        /* Thread 0 runs exact EMA + winner-take-all hysteresis over K <= 64 groups in LDS. */
        if (tid == 0u) {
            bool all_finite = true;
            for (uint32_t k = 0u; k < K; ++k) {
                if (!isfinite(s_scores[k])) { all_finite = false; break; }
            }
            int32_t k_act = -1;
            float   g_out = 0.0f;
            if (cfg_ok && all_finite) {
                float alpha = cfg.ema_alpha;
                if (alpha < 1e-6f) alpha = 1e-6f;
                if (alpha > 1.0f)  alpha = 1.0f;
                if (s_ema_init == 0u) {
                    for (uint32_t k = 0u; k < K; ++k) s_ema[k] = s_scores[k];
                    s_ema_init = 1u;
                    s_act_grp  = -1;
                } else {
                    const float keep = 1.0f - alpha;
                    for (uint32_t k = 0u; k < K; ++k)
                        s_ema[k] = keep * s_ema[k] + alpha * s_scores[k];
                }

                if ((dr.flags & kRadMguardFlagSuspended) == 0u) {
                    int32_t k_best = 0;
                    float   v_best = s_ema[0];
                    for (uint32_t k = 1u; k < K; ++k) {
                        if (s_ema[k] > v_best) {
                            v_best = s_ema[k];
                            k_best = (int32_t)k;
                        }
                    }
                    int32_t act = s_act_grp;
                    if (act >= (int32_t)K) act = -1;
                    if (act >= 0) {
                        const float v_cur = s_ema[act];
                        const bool dead = (cfg.tau_on == cfg.tau_off)
                                              ? (v_cur <= cfg.tau_off) : (v_cur < cfg.tau_off);
                        if (dead) {
                            act = -1;
                        } else if (k_best != act &&
                                   v_best >= cfg.tau_on &&
                                   v_best > v_cur + cfg.switch_hysteresis) {
                            act = k_best;
                        }
                    }
                    if (act < 0) {
                        if (v_best >= cfg.tau_on && v_best > cfg.tau_off) act = k_best;
                    }
                    s_act_grp = act;
                    if (act >= 0) {
                        const float sw = (cfg.scale_width > 1e-6f) ? cfg.scale_width : 1e-6f;
                        float g = (s_ema[act] - cfg.tau_off) / sw;
                        if (g < 0.0f) g = 0.0f;
                        if (g > 1.0f) g = 1.0f;
                        if (g > 0.0f) {
                            k_act = act;
                            g_out = g;
                        }
                    }
                }
            }
            s_k_act = k_act;
            s_g_out = g_out;
        }
        __syncthreads();

        /* Coalesced store of row_state (and seq_state when COMMIT_INPLACE on n_pos == 1). */
        const bool commit_inplace = (j == 0u) && (n_pos == 1u) &&
                                    ((dr.flags & kRadMguardFlagCommitInplace) != 0u);
        uint32_t* dst_r = row_state + (size_t)r * (uint32_t)kRadMguardStateWords;
        uint32_t* dst_s = commit_inplace
                              ? (seq_state + (size_t)seq_slot * (uint32_t)kRadMguardStateWords)
                              : nullptr;
        if (tid < (uint32_t)kRadMguardStateWords) {
            uint32_t word = 0u;
            if (tid < K) word = rad_mg_f32_to_u32(s_ema[tid]);
            else if (tid == (uint32_t)kRadMguardStateInitOff)  word = s_ema_init;
            else if (tid == (uint32_t)kRadMguardStateGroupOff) word = (uint32_t)s_act_grp;
            dst_r[tid] = word;
            if (dst_s) dst_s[tid] = word;
        }

        uint32_t* sp_row = sample_params_u32 + (size_t)r * kSpWords;
        for (uint32_t w = tid; w < kSpWords; w += kGateThreads) sp_row[w] = 0u;
        __syncthreads();

        if (tid == 0u) {
            row_gate[r].k_act = s_k_act;
            row_gate[r].g     = s_g_out;
            if (s_k_act >= 0 && s_g_out > 0.0f) {
                int32_t tk = dr.top_k;
                if (tk < 1) tk = 1;
                if (tk > kRadMguardMaxTopK) tk = kRadMguardMaxTopK;
                sp_row[kSpFlagsWord] = 0u;
                sp_row[kSpTopKWord]  = (uint32_t)tk;
            } else {
                sp_row[kSpFlagsWord] = RAD_SP_GREEDY;
                sp_row[kSpTopKWord]  = 0u;
            }
        }
        __syncthreads();
    }
    (void)max_rows;
}

template <class CH = R4dUnchained>
__global__ __launch_bounds__(kGateThreads) void r4d_mguard_gate_kernel(
    const void* __restrict__ hidden, uint32_t h_dtype, uint32_t h_ld,
    const void* __restrict__ a_proj, uint32_t a_dtype, uint32_t a_ld,
    const uint32_t* __restrict__ cfg_u32,
    const RadMguardRowDesc* __restrict__ row_desc,
    uint32_t* __restrict__ seq_state, uint32_t max_seqs,
    uint32_t* __restrict__ row_state, uint32_t max_rows,
    RadMguardGate* __restrict__ row_gate,
    uint32_t* __restrict__ sample_params_u32,
    uint32_t M, uint32_t D, uint32_t K) {
    if constexpr (CH::on) r4d_chain_wait();
    r4d_mguard_gate_run(hidden, h_dtype, h_ld, a_proj, a_dtype, a_ld, cfg_u32, row_desc,
                        seq_state, max_seqs, row_state, max_rows, row_gate, sample_params_u32,
                        M, D, K);
    if constexpr (CH::on) r4d_chain_done();
}

/* ================================================================== Stage 2: margin apply */

__device__ __forceinline__ void r4d_mguard_apply_run(
    float* __restrict__ logits, uint32_t lg_ld,
    const int32_t* __restrict__ cand_idx, uint32_t ci_ld,
    const float* __restrict__ cand_val, uint32_t cv_ld,
    const RadMguardGate* __restrict__ row_gate,
    const RadMguardRowDesc* __restrict__ row_desc,
    const uint32_t* __restrict__ cfg_u32,
    const uint8_t* __restrict__ token_class, uint32_t tc_cap,
    const float* __restrict__ class_lut, uint32_t lut_ld, uint32_t lut_rows, uint32_t lut_cols,
    const uint8_t* __restrict__ class_is_script,
    uint32_t M, uint32_t n_vocab, uint32_t n_cand, int64_t vocab_off) {
    __shared__ int32_t  s_id[kRadMguardMaxTopK];
    __shared__ float    s_rz[kRadMguardMaxTopK];
    __shared__ float    s_pen[kRadMguardMaxTopK];
    __shared__ uint8_t  s_nat[kRadMguardMaxTopK];
    __shared__ uint32_t s_cfg_raw[kRadMguardCfgWords];
    __shared__ float    s_w_margin;
    __shared__ int32_t  s_bad;

    const uint32_t m   = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    if (m >= M) return;

    /* Fast exit for inactive rows (~1 us, zero reads of token_class / logits). */
    const RadMguardGate gt = row_gate[m];
    if (gt.k_act < 0 || !(gt.g > 0.0f) || !isfinite(gt.g)) return;

    if (tid < (uint32_t)kRadMguardCfgWords) s_cfg_raw[tid] = cfg_u32[tid];
    if (tid == 0u) { s_w_margin = 0.0f; s_bad = 0; }
    __syncthreads();

    const RadMguardCfg& cfg = *reinterpret_cast<const RadMguardCfg*>(s_cfg_raw);
    if (!mg_cfg_valid_apply(cfg)) return;

    const uint32_t K = cfg.n_groups;
    const uint32_t U = cfg.n_classes;
    const uint32_t V = cfg.n_vocab;
    if (K > lut_cols || U > lut_rows || V > tc_cap) return;
    if ((uint32_t)gt.k_act >= K) return;

    const RadMguardRowDesc& dr = row_desc[m];
    const bool prelax = (dr.flags & kRadMguardFlagPromptRelax) != 0u;
    int32_t tk = dr.top_k;
    if (tk < 1) tk = 1;
    if (tk > kRadMguardMaxTopK) tk = kRadMguardMaxTopK;
    const uint32_t k_lim  = (uint32_t)tk;
    const uint32_t scan_n = (n_cand < k_lim) ? n_cand : k_lim;

    const int32_t* ci_row = cand_idx + (size_t)m * ci_ld;
    const float*   cv_row = cand_val + (size_t)m * cv_ld;

    for (uint32_t j = tid; j < scan_n; j += kApplyThreads) {
        const int32_t id = ci_row[j];
        const float   v  = cv_row[j];
        if (id < 0 || (uint32_t)id >= V || !isfinite(v)) {
            s_id[j]  = -1;
            s_rz[j]  = -INFINITY;
            s_pen[j] = 0.0f;
            s_nat[j] = 0u;
            continue;
        }
        const float rz = v * cfg.logit_scale;
        if (!isfinite(rz)) {
            atomicExch(&s_bad, 1);
            s_id[j]  = -1;
            s_rz[j]  = -INFINITY;
            s_pen[j] = 0.0f;
            s_nat[j] = 0u;
            continue;
        }
        const uint8_t cls = token_class[id];
        const bool relaxed = prelax && rad_mg_is_prompt_relaxed(dr.prompt_relaxed_mask, cls);
        float pen = 0.0f;
        if (!relaxed && (uint32_t)cls < U) {
            const float raw_p = class_lut[(size_t)cls * lut_ld + (uint32_t)gt.k_act];
            if (raw_p < 0.0f && isfinite(raw_p)) pen = raw_p;
        }
        const bool nat = (pen == 0.0f) && ((uint32_t)cls < U) &&
                         (class_is_script[cls] != 0u) && !relaxed;
        s_id[j]  = id;
        s_rz[j]  = rz;
        s_pen[j] = pen;
        s_nat[j] = nat ? 1u : 0u;
    }
    __syncthreads();

    if (tid == 0u && s_bad == 0) {
        /* First-occurrence deduplication of s_id[0..scan_n): prevents 2x penalty and guarantees
         * zero parallel write races on lg_row[lcol] in the apply loop below. */
        for (uint32_t j = 1u; j < scan_n; ++j) {
            const int32_t id = s_id[j];
            if (id < 0) continue;
            for (uint32_t p = 0u; p < j; ++p) {
                if (s_id[p] == id) { s_id[j] = -1; break; }
            }
        }
        int32_t top1_j = -1;
        float   z_top  = -INFINITY;
        for (uint32_t j = 0u; j < scan_n; ++j) {
            const int32_t id = s_id[j];
            if (id < 0) continue;
            const float rz = s_rz[j];
            if (top1_j < 0 || rz > z_top || (rz == z_top && id < s_id[top1_j])) {
                z_top  = rz;
                top1_j = (int32_t)j;
            }
        }
        if (top1_j >= 0) {
            float w_margin = 1.0f;
            if (s_pen[top1_j] < 0.0f) {
                bool  has_nat  = false;
                float z_native = -INFINITY;
                for (uint32_t j = 0u; j < scan_n; ++j) {
                    if (s_id[j] >= 0 && s_nat[j] != 0u && (!has_nat || s_rz[j] > z_native)) {
                        has_nat  = true;
                        z_native = s_rz[j];
                    }
                }
                if (!has_nat) {
                    w_margin = 0.0f;
                } else {
                    float gap = z_top - z_native;
                    if (gap < 0.0f) gap = 0.0f;
                    float p_native = 0.0f;
                    if (cfg.native_prob_min > 0.0f) {
                        double z_sum = 0.0, nat_sum = 0.0;
                        for (uint32_t j = 0u; j < scan_n; ++j) {
                            if (s_id[j] < 0) continue;
                            const double w = ::exp((double)s_rz[j] - (double)z_top);
                            z_sum += w;
                            if (s_nat[j] != 0u) nat_sum += w;
                        }
                        p_native = (z_sum > 0.0) ? (float)(nat_sum / z_sum) : 0.0f;
                    }
                    if (gap <= cfg.margin_lo ||
                        (cfg.native_prob_min > 0.0f && p_native >= cfg.native_prob_min)) {
                        w_margin = 1.0f;
                    } else if (gap < cfg.margin_hi) {
                        const float span = (cfg.margin_hi - cfg.margin_lo > 1e-6f)
                                               ? (cfg.margin_hi - cfg.margin_lo) : 1e-6f;
                        w_margin = (cfg.margin_hi - gap) / span;
                        if (w_margin < 0.0f) w_margin = 0.0f;
                        if (w_margin > 1.0f) w_margin = 1.0f;
                    } else {
                        w_margin = 0.0f;
                    }
                }
            }
            s_w_margin = w_margin;
        }
    }
    __syncthreads();

    const float w_margin = s_w_margin;
    if (!(w_margin > 0.0f)) return;

    const float eff_scale = (gt.g * w_margin) / cfg.logit_scale;
    float* lg_row = logits + (size_t)m * lg_ld;
    for (uint32_t j = tid; j < scan_n; j += kApplyThreads) {
        const int32_t id = s_id[j];
        if (id < 0 || !(s_pen[j] < 0.0f)) continue;
        const float delta = eff_scale * s_pen[j];
        if (!(delta < 0.0f) || !isfinite(delta)) continue;
        const int64_t lcol = (int64_t)id - vocab_off;
        if (lcol < 0 || lcol >= (int64_t)n_vocab) continue;
        const float cur = lg_row[lcol];
        if (!isfinite(cur)) continue;
        lg_row[lcol] = cur + delta;
    }
}

template <class CH = R4dUnchained>
__global__ __launch_bounds__(kApplyThreads) void r4d_mguard_apply_kernel(
    float* __restrict__ logits, uint32_t lg_ld,
    const int32_t* __restrict__ cand_idx, uint32_t ci_ld,
    const float* __restrict__ cand_val, uint32_t cv_ld,
    const RadMguardGate* __restrict__ row_gate,
    const RadMguardRowDesc* __restrict__ row_desc,
    const uint32_t* __restrict__ cfg_u32,
    const uint8_t* __restrict__ token_class, uint32_t tc_cap,
    const float* __restrict__ class_lut, uint32_t lut_ld, uint32_t lut_rows, uint32_t lut_cols,
    const uint8_t* __restrict__ class_is_script,
    uint32_t M, uint32_t n_vocab, uint32_t n_cand, int64_t vocab_off) {
    if constexpr (CH::on) r4d_chain_wait();
    r4d_mguard_apply_run(logits, lg_ld, cand_idx, ci_ld, cand_val, cv_ld, row_gate, row_desc,
                         cfg_u32, token_class, tc_cap, class_lut, lut_ld, lut_rows, lut_cols,
                         class_is_script, M, n_vocab, n_cand, vocab_off);
    if constexpr (CH::on) r4d_chain_done();
}

}  // namespace

/* ================================================================== C entry points */

extern "C" int r4d_rad_sample_mguard_gate(const RadArgs* a, RadStream s) {
    const RadTensor* hid   = r4d_opt(a, 0);
    const RadTensor* aproj = r4d_opt(a, 1);
    const RadTensor* tcfg  = r4d_opt(a, 2);
    const RadTensor* rdesc = r4d_opt(a, 3);
    const RadTensor* sstat = r4d_opt(a, 4);
    const RadTensor* rstat = r4d_opt(a, 5);
    const RadTensor* rgate = r4d_opt(a, 6);
    const RadTensor* sprm  = r4d_opt(a, 7);
    const RadTensor* comm  = r4d_opt(a, 8);
    if (!hid || !aproj || !tcfg || !rdesc || !sstat || !rstat || !rgate || !sprm)
        return R4D_NO(RAD_E_INVAL);

    uint32_t h_dtype = 0u;
    if (hid->dtype == RAD_BF16) h_dtype = 0u;
    else if (hid->dtype == RAD_F16) h_dtype = 1u;
    else if (hid->dtype == RAD_F32) h_dtype = 2u;
    else return R4D_NO(RAD_E_DTYPE);

    uint32_t a_dtype = 0u;
    if (aproj->dtype == RAD_BF16) a_dtype = 0u;
    else if (aproj->dtype == RAD_F32) a_dtype = 1u;
    else return R4D_NO(RAD_E_DTYPE);

    if ((tcfg->dtype != RAD_U32 && tcfg->dtype != RAD_I32) ||
        (rdesc->dtype != RAD_U32 && rdesc->dtype != RAD_I32) ||
        (sstat->dtype != RAD_U32 && sstat->dtype != RAD_I32) ||
        (rstat->dtype != RAD_U32 && rstat->dtype != RAD_I32) ||
        (rgate->dtype != RAD_U32 && rgate->dtype != RAD_I32) ||
        (sprm->dtype != RAD_U32 && sprm->dtype != RAD_I32))
        return R4D_NO(RAD_E_DTYPE);
    if (comm && comm->dtype != RAD_I32) return R4D_NO(RAD_E_DTYPE);
    if (!r4d_contig(tcfg) || !r4d_contig(rdesc) || !r4d_contig(sstat) ||
        !r4d_contig(rstat) || !r4d_contig(rgate) || !r4d_contig(sprm))
        return R4D_NO(RAD_E_STRIDE);

    const long long D = r4d_geti_or(a, "d_model", hid->rank >= 2 ? hid->shape[hid->rank - 1] : 0);
    const long long K = r4d_geti_or(a, "n_groups", aproj->rank >= 2 ? aproj->shape[0] : 0);
    if (D <= 0 || K <= 0 || K > kRadMguardMaxGroups || !mg_u32_ok(D)) return R4D_NO(RAD_E_SHAPE);
    if (hid->rank < 2 || hid->shape[hid->rank - 1] != D) return R4D_NO(RAD_E_SHAPE);
    if (aproj->rank < 2 || aproj->shape[aproj->rank - 1] != D) return R4D_NO(RAD_E_SHAPE);

    long long M = 0, Ka = 0;
    const long long h_ld = r4d_rows_pitch(hid, D, &M);
    const long long a_ld = r4d_rows_pitch(aproj, D, &Ka);
    if (h_ld < 0 || a_ld < 0 || (M > 1 && h_ld < D) || (Ka > 1 && a_ld < D))
        return R4D_NO(RAD_E_STRIDE);
    if (M <= 0 || Ka < K || M > (long long)INT32_MAX || !mg_u32_ok(h_ld) || !mg_u32_ok(a_ld))
        return R4D_NO(RAD_E_SHAPE);
    if (r4d_numel(tcfg) < kRadMguardCfgWords ||
        r4d_numel(rdesc) < M * kRadMguardRowDescWords ||
        r4d_numel(rgate) < M * kRadMguardGateWords ||
        r4d_numel(sprm) < M * (long long)kSpWords)
        return R4D_NO(RAD_E_SHAPE);

    const long long max_seqs = r4d_numel(sstat) / kRadMguardStateWords;
    const long long max_rows = r4d_numel(rstat) / kRadMguardStateWords;
    if (max_seqs <= 0 || max_rows < M || !mg_u32_ok(max_seqs) || !mg_u32_ok(max_rows))
        return R4D_NO(RAD_E_SHAPE);

    const bool ch = mg_chain(a, (long)M);

    if (comm) {
        if (comm->rank != 2 || comm->shape[1] != 2) return R4D_NO(RAD_E_SHAPE);
        long long C = 0;
        const long long c_ld = r4d_rows_pitch(comm, 2, &C);
        if (c_ld < 0 || (C > 1 && c_ld < 2)) return R4D_NO(RAD_E_STRIDE);
        if (C > (long long)INT32_MAX || !mg_u32_ok(c_ld)) return R4D_NO(RAD_E_SHAPE);
        if (C > 0) {
            const bool ch_c = ch && r4d_chain_rows_ok(C);
            const int rc = r4d_emit(
                s, ch_c ? r4d_mguard_commit_kernel<r4dchain> : r4d_mguard_commit_kernel<R4dUnchained>,
                dim3((uint32_t)C), dim3(kCommitThreads), 0u,
                static_cast<const int32_t*>(comm->data), (uint32_t)c_ld, (uint32_t)C,
                static_cast<const uint32_t*>(rstat->data), (uint32_t)max_rows,
                static_cast<uint32_t*>(sstat->data), (uint32_t)max_seqs);
            if (rc != RAD_OK) return mg_rc(rc);
        }
    }

    return mg_rc(r4d_emit(
        s, ch ? r4d_mguard_gate_kernel<r4dchain> : r4d_mguard_gate_kernel<R4dUnchained>,
        dim3((uint32_t)M), dim3(kGateThreads), 0u,
        hid->data, h_dtype, (uint32_t)h_ld,
        aproj->data, a_dtype, (uint32_t)a_ld,
        static_cast<const uint32_t*>(tcfg->data),
        static_cast<const RadMguardRowDesc*>(rdesc->data),
        static_cast<uint32_t*>(sstat->data), (uint32_t)max_seqs,
        static_cast<uint32_t*>(rstat->data), (uint32_t)max_rows,
        static_cast<RadMguardGate*>(rgate->data),
        static_cast<uint32_t*>(sprm->data),
        (uint32_t)M, (uint32_t)D, (uint32_t)K));
}

extern "C" int r4d_rad_sample_mguard_apply(const RadArgs* a, RadStream s) {
    const RadTensor* lg    = r4d_opt(a, 0);
    const RadTensor* ci    = r4d_opt(a, 1);
    const RadTensor* cv    = r4d_opt(a, 2);
    const RadTensor* rgate = r4d_opt(a, 3);
    const RadTensor* rdesc = r4d_opt(a, 4);
    const RadTensor* tcfg  = r4d_opt(a, 5);
    const RadTensor* tcls  = r4d_opt(a, 6);
    const RadTensor* clut  = r4d_opt(a, 7);
    const RadTensor* cscr  = r4d_opt(a, 8);
    if (!lg || !ci || !cv || !rgate || !rdesc || !tcfg || !tcls || !clut || !cscr)
        return R4D_NO(RAD_E_INVAL);

    if (lg->dtype != RAD_F32 || cv->dtype != RAD_F32 || clut->dtype != RAD_F32)
        return R4D_NO(RAD_E_DTYPE);
    if (ci->dtype != RAD_I32) return R4D_NO(RAD_E_DTYPE);
    if ((rgate->dtype != RAD_U32 && rgate->dtype != RAD_I32) ||
        (rdesc->dtype != RAD_U32 && rdesc->dtype != RAD_I32) ||
        (tcfg->dtype != RAD_U32 && tcfg->dtype != RAD_I32))
        return R4D_NO(RAD_E_DTYPE);
    if (tcls->dtype != RAD_U8 || cscr->dtype != RAD_U8) return R4D_NO(RAD_E_DTYPE);
    if (!r4d_contig(rgate) || !r4d_contig(rdesc) || !r4d_contig(tcfg) ||
        !r4d_contig(tcls) || !r4d_contig(cscr))
        return R4D_NO(RAD_E_STRIDE);

    const long long n_vocab = r4d_geti_or(a, "n_vocab", lg->rank >= 2 ? lg->shape[lg->rank - 1] : 0);
    const long long n_cand  = r4d_geti_or(a, "n_cand", ci->rank >= 2 ? ci->shape[ci->rank - 1] : 0);
    const long long voff    = r4d_geti_or(a, "vocab_off", 0);
    if (n_vocab <= 0 || n_cand <= 0 || voff < 0 || !mg_u32_ok(n_vocab) || !mg_u32_ok(n_cand))
        return R4D_NO(RAD_E_SHAPE);
    if (lg->rank < 2 || lg->shape[lg->rank - 1] != n_vocab) return R4D_NO(RAD_E_SHAPE);
    if (ci->rank < 2 || ci->shape[ci->rank - 1] != n_cand) return R4D_NO(RAD_E_SHAPE);
    if (cv->rank < 2 || cv->shape[cv->rank - 1] != n_cand) return R4D_NO(RAD_E_SHAPE);

    long long M = 0, Mi = 0, Mv = 0, U_rows = 0;
    const long long lg_ld = r4d_rows_pitch(lg, n_vocab, &M);
    const long long ci_ld = r4d_rows_pitch(ci, n_cand, &Mi);
    const long long cv_ld = r4d_rows_pitch(cv, n_cand, &Mv);
    if (lg_ld < 0 || ci_ld < 0 || cv_ld < 0 ||
        (M > 1 && lg_ld < n_vocab) || (Mi > 1 && ci_ld < n_cand) || (Mv > 1 && cv_ld < n_cand))
        return R4D_NO(RAD_E_STRIDE);
    if (M <= 0 || Mi < M || Mv < M || M > (long long)INT32_MAX ||
        !mg_u32_ok(lg_ld) || !mg_u32_ok(ci_ld) || !mg_u32_ok(cv_ld))
        return R4D_NO(RAD_E_SHAPE);

    const long long lut_cols = (clut->rank >= 2) ? clut->shape[clut->rank - 1] : 0;
    const long long lut_ld   = (lut_cols > 0) ? r4d_rows_pitch(clut, lut_cols, &U_rows) : -1;
    if (lut_ld < 0 || U_rows <= 0 || (U_rows > 1 && lut_ld < lut_cols))
        return R4D_NO(RAD_E_STRIDE);
    if (!mg_u32_ok(lut_ld) || !mg_u32_ok(U_rows) || !mg_u32_ok(lut_cols))
        return R4D_NO(RAD_E_SHAPE);
    if (r4d_numel(rgate) < M * kRadMguardGateWords ||
        r4d_numel(rdesc) < M * kRadMguardRowDescWords ||
        r4d_numel(tcfg) < kRadMguardCfgWords ||
        r4d_numel(cscr) < kRadMguardMaxClasses)
        return R4D_NO(RAD_E_SHAPE);

    const long long tc_cap = r4d_numel(tcls);
    if (tc_cap <= 0 || !mg_u32_ok(tc_cap)) return R4D_NO(RAD_E_SHAPE);

    const bool ch = mg_chain(a, (long)M);
    return mg_rc(r4d_emit(
        s, ch ? r4d_mguard_apply_kernel<r4dchain> : r4d_mguard_apply_kernel<R4dUnchained>,
        dim3((uint32_t)M), dim3(kApplyThreads), 0u,
        static_cast<float*>(lg->data), (uint32_t)lg_ld,
        static_cast<const int32_t*>(ci->data), (uint32_t)ci_ld,
        static_cast<const float*>(cv->data), (uint32_t)cv_ld,
        static_cast<const RadMguardGate*>(rgate->data),
        static_cast<const RadMguardRowDesc*>(rdesc->data),
        static_cast<const uint32_t*>(tcfg->data),
        static_cast<const uint8_t*>(tcls->data), (uint32_t)tc_cap,
        static_cast<const float*>(clut->data), (uint32_t)lut_ld,
        (uint32_t)U_rows, (uint32_t)lut_cols,
        static_cast<const uint8_t*>(cscr->data),
        (uint32_t)M, (uint32_t)n_vocab, (uint32_t)n_cand, (int64_t)voff));
}
