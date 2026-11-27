# Qwen3.8 Flash Next on RDNA3 (gfx1100)

[Draft #563](https://codeberg.org/StillDeadcode/radiance/pulls/563) tracks the integrated
model and measurements. The baseline [dense IQR #620](https://codeberg.org/StillDeadcode/radiance/pulls/620)
and [routed expert IQR gate/up #622](https://codeberg.org/StillDeadcode/radiance/pulls/622)
are already on `main`. This integration adds optimized decode/prefill and mapped expert rows
alongside the upstream rows; W4NL down and mixed/protected experts were not part of #622.

For W7900D serving performance, see the [TP1/TP2 by input length](#context-matrix)
table (MTP0 and MTP3) and the [per-cell timing data](RDNA3_QWEN38_FLASH_CONTEXT.csv).

libr3d runs the Qwen3.8 Flash Next IQR-V4 container (`qwen4exp_fp8`) on one or two Radeon PRO
W7900D cards (gfx1100, 48 GiB per card). Other gfx1100 cards were not tested here. The
`r3dh_ple_host` plugin keeps the FP8 PLE table (47.7 GiB) in host memory and gathers the rows
each step needs.

## Build

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DRAD_GPU_TARGETS=gfx1100
cmake --build build
```

## Serve (one GPU)

```yaml
server:
  kernels: libr3d:r3dh_ple_host
models:
  flashnext:
    model: /models/qwen3.8-next-flash-iqr-v4.rad
    tp: 1
    num-speculative-tokens: 0
    max-num-seqs: 1
    max-model-len: 4096
    max-num-batched-tokens: 64
    kv-cache-dtype: i8
    placement: expert_tiered
    host-pool-mib: 16384
    prefix-cache-mib: 0
    mm-max-patches: 0
```

`placement: expert_tiered` keeps the experts that do not fit in VRAM in pinned host memory. On a
48 GiB card the weights take 45.1 GiB of VRAM plus 16.6 GiB of host pool. Cards with less VRAM
need a larger `host-pool-mib`; that setup has not been measured.

For the tested two-card configuration, set `tp: 2` and `tp-wire: exact` in the model section,
expose both peer-accessible cards to the server, and leave the other settings above unchanged.
`tp-wire` selects communication, independently of the arithmetic policy below.

For single-card MTP3, keep `tp: 1` and set `num-speculative-tokens: 3`. No
experimental environment variables are required. For the 32K sweep below we used
`host-pool-mib: 20480`, `max-model-len: 33792`, `max-num-batched-tokens: 512`,
and `no-prefix-cache: true`. The QSA radix settings below are optional for speed.

## Fast paths

Most kernel variants that give bit-identical output to the reference kernels are on by default;
the QSA radix selectors described below are opt-in. Setting an exact-path variable in
`libr3d/r3d_flags.h` to `0` disables that path.
`RAD_PRECISION=exact` disables floating-point reorderings even when an individual tolerance flag
is set to `1`. The default is tolerance: eligible `RAD_LOGITS_WAVE`, `RAD_HC_FUSED`,
`RAD_HC_DOWN_SPLIT`, `RAD_HC_UP_SPLIT`, and `RAD_ROUTER_REDUCE` paths are enabled unless set
to `0`. Other optional tolerance paths remain opt-in. See `libr3d/r3d_flags.h` for the policy.

| variable | effect |
|---|---|
| `RAD_LOGITS_WAVE` | LM head with one wave per vocabulary row and FMA partials |
| `RAD_HC_DOWN_SPLIT`, `RAD_HC_UPMIX_FUSED` | hyper-connection down projection reduced in parallel over K |
| `RAD_HC_NORM_INJECT_FUSED`, `RAD_HC_MATRIX_DOWN`, `RAD_HC_WMMA` | hyper-connection inject and down projection on WMMA |
| `RAD_ATTN_SPLIT` | split-KV attention |

For long-context QSA Top-512 page selection on gfx1100, set `RAD_QSA_SELECT_RADIX=1`
for one query row. Also set `RAD_QSA_SELECT_RADIX4=1` to enable four independent rows
(including four-row MTP verification). Both switches default to off; the four-row switch
alone has no effect. The radix kernel requires wave32, one sequence, the parallel selector
enabled, and a candidate width of 513 through 9216 columns. Other shapes retain the
existing selector. Page IDs, tie order and counts are unchanged in both precision modes.

<a id="context-matrix"></a>

## Decode throughput by actual input length (2026-11-27)

This sweep tests runtime code `b6ac15e`, with both opt-in QSA
radix switches enabled and no development-branch MTP operator switches. TP1 used one
48 GiB W7900D; TP2 used that card and a PCIe peer. Both used the same model, default
tolerance arithmetic, i8 KV, one sequence, a 33,792-token limit, 512-token prefill
chunks, and a 20 GiB host expert pool. TP2 used exact wire transport. The fixed
context limit is not the input length: the rows below use actual server token counts.

Server decode throughput (tokens/s):

| Actual input tokens | TP1 MTP0 | TP1 MTP3 | TP2 MTP0 | TP2 MTP3 | TP1 MTP3 accepted/proposed | TP2 MTP3 accepted/proposed |
|---:|---:|---:|---:|---:|---:|---:|
| 55 | 40.21 | 21.57 | 61.53 | 31.13 | 161/282 | 164/279 |
| 71 | 39.14 | 27.56 | 61.30 | 38.94 | 183/219 | 184/222 |
| 1024 | 39.06 | 28.21 | 58.76 | 40.50 | 188/210 | 184/213 |
| 2016 | 38.30 | 27.99 | 56.22 | 40.62 | 185/210 | 185/210 |
| 2064 | 38.17 | 29.23 | 56.05 | 41.77 | 189/201 | 188/204 |
| 8192 | 36.53 | 21.84 | 56.37 | 32.58 | 165/270 | 167/264 |
| 32768 | 35.65 | 20.52 | 54.89 | 40.00 | 162/282 | 186/213 |

TP2 MTP0 had the highest decode throughput on all seven prompts. The
[CSV](RDNA3_QWEN38_FLASH_CONTEXT.csv) includes both decode samples, prefill
tokens/s, time to first token, total request time, draft counts, and hashes.

The two short prompts are different chat tasks (55-token essay, 71-token code). The
longer prompts are text completions. Every request generated 256 tokens, with zero
prefix hits, temperature 0 and the same seed. Decode tokens/s excludes prefill (255
post-first-token intervals). Each cell is the median of two requests after warming
on that prompt. This is a small workload-specific comparison; speculative acceptance
and decode speed depend on the text as well as its length. Repeats within each cell
matched, but default tolerance arithmetic did not give identical text across TP1 and
TP2 on six of the seven MTP0 prompts. Cross-topology rates compare equal input and
output lengths, not necessarily identical output text.

TP1 MTP3 rescores the eight draft candidates against the full 248320-row output
head at offset zero. TP2 retains its two 124160-row shards. The single-card draft
layer also uses the full N=1280 routed W4NL gate/up and shared gated IQR projection.
With both QSA switches unset, a separate TP1 MTP3 smoke completed five requests,
including a 128-token decode with 77 of 150 proposed tokens accepted.
TP1 MTP3 was slower than TP1 MTP0 on all seven prompts in this sweep; support for
speculative decoding does not make it the recommended single-card throughput setting.

## Historical TP1 measurements (original PR, not the current defaults)

| configuration | tok/s |
|---|---|
| reference kernels (all variables in `r3d_flags.h` set to `0`) | 5.9 |
| default | 24.3 |
| default + `RAD_LOGITS_WAVE=1` | 31.2 |

## Rebased measurements (2026-11-24)

Tested source `26c1a1d`, base `f1113ee`, Qwen3.8 Flash Next IQR-V4, one sequence and no
drafting. TP1 default: 35.01 tok/s (one smoke run). TP2 numbers are median session medians;
each precision mode used six counterbalanced dev/candidate pairs, two warm-up and five measured
128-token requests per fresh server. The percentage is the median of within-pair changes.

| TP2 mode | `0405f35` (tok/s) | `26c1a1d` (tok/s) | Paired change |
|---|---:|---:|---:|
| Tolerance default | 61.51 | 61.54 | -0.012% |
| Exact | 45.28 | 45.32 | +0.101% |

Strata's earlier zero-draft TP2 result on these cards was 65.75 tok/s; its weights use a different
format, so it is not a same-code comparison. These are whole-model numbers, not component gains.

## 32K QSA selector comparison (2026-11-27)

This separate off/on test used a 16 GiB host expert pool; the topology and context sweep
above used 20 GiB for both TP1 and TP2. Source `bd2ef7e`, two peer-connected W7900D
cards, one sequence, i8 KV, exact TP wire, default arithmetic, 512-token prefill chunks.
Each arm used a fresh server, the same binary,
32,768 input tokens, 256 generated tokens, no prefix hits, one warm-up and two measured
requests. Values are server medians; decode excludes prefill. At MTP0 only the single-row
switch changed. At MTP3 single-row radix stayed on and only the four-row switch changed.
The separate development-branch MTP operator optimizations are not included.

| TP2 depth | Changed selector | Decode off / on (tok/s) | Decode speedup | First token off / on (s) | Total off / on (s) |
|---|---|---:|---:|---:|---:|
| MTP0 | Single-row | 15.24 / 54.93 | 3.60x | 102.98 / 103.04 | 119.71 / 107.68 |
| MTP3 | Four-row | 24.55 / 39.99 | 1.63x | 148.22 / 148.33 | 158.61 / 154.71 |

Output text hashes matched within each pair. Both MTP3 arms accepted 186 of 213 proposed
tokens per request. First-token latency did not improve; on this workload MTP0 remained
faster than MTP3 with radix enabled. This small comparison is not a general MTP benchmark.

## Limits

- Serving measurements cover the listed single-sequence TP1 and TP2 workloads at MTP0
  and MTP3 on W7900D. They do not qualify larger batches, untested context lengths,
  or other gfx1100 cards.
