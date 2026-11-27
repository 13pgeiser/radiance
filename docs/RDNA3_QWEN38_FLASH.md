# Qwen3.8 Flash Next on RDNA3 (gfx1100)

[Draft #563](https://codeberg.org/StillDeadcode/radiance/pulls/563) tracks the integrated
model and measurements. The baseline [dense IQR #620](https://codeberg.org/StillDeadcode/radiance/pulls/620)
and [routed expert IQR gate/up #622](https://codeberg.org/StillDeadcode/radiance/pulls/622)
are already on `main`. This integration adds optimized decode/prefill and mapped expert rows
alongside the upstream rows; W4NL down and mixed/protected experts were not part of #622.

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

## Fast paths

Kernel variants that give bit-identical output to the reference kernels are on by default;
setting one of the variables in `libr3d/r3d_flags.h` to `0` selects the reference kernel.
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

## Limits

- Serving qualification covers TP1 and TP2 without speculative decoding. Declaration tests for
  larger batches and MTP do not establish serving correctness or throughput for those modes.
