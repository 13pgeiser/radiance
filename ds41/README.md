# DeepSeek-V4.1-Flash on R9700s

This fork runs
[bakon3/DeepSeek-V4.1-Flash-1017-uncensored-rad](https://huggingface.co/bakon3/DeepSeek-V4.1-Flash-1017-uncensored-rad)
(`deepseek-v4.1-flash-1017-uncensored.rad`, 251 GiB) on Radeon AI PRO R9700s. It is
[upstream PR #266](https://codeberg.org/StillDeadcode/radiance/pulls/266) (the `deepseek41` plugin)
plus tuning, and it does not track upstream `main`.

## Which branch

| Radiance core | branch | configured by | DeepSeek launcher |
|---|---|---|---|
| 2.0.x | `main-2.0` (this one, the default) | one YAML file: `radiance --config FILE` | `ds41/ds41-tp2.yaml`, `ds41/ds41-tp4.yaml` |
| 1.17.x | `main` | command-line flags | `ds41/serve-ds41.sh` |

Radiance 2.0 takes its settings from YAML only, so the 1.17 flag launcher and the tools that restart
it (`ds41/serve-ds41.sh`, `ds41/tune/tune.py`) are kept here for reference but serve only on `main`.
Use `main` if you need block-FP8 or MXFP4 linear weights from another model, which 2.0 retired.

## Requirements

- **Cards:** AMD RDNA4 (`gfx1201`: Radeon AI PRO R9700, RX 9070 family), 32 GB each, two or four
  of them. The `deepseek41` kernels use RDNA4 WMMA and FP8 and are built for gfx12 only; no other
  family has been tried. 16 GB cards are untested and would hold far fewer experts.
- **RAM:** the configs pin a host pool for the experts that do not fit in VRAM: 72 GiB at TP2,
  32 GiB at TP4. Measured on 121 GiB; lower `host-pool-mib` on a smaller machine (more experts are
  then read from the model file per step, which is slower).
- **Disk:** the 251 GiB model is read in place from its file, so it should sit on a fast NVMe drive.
- **Software:** ROCm 10.1, gcc 14, CMake and Ninja, Linux. Started from a plain shell with default
  limits (memlock 8 MB) and no extra environment, both configs serve.

## Get the model

    pip install -U huggingface_hub
    hf download bakon3/DeepSeek-V4.1-Flash-1017-uncensored-rad --local-dir /path/to/models/DeepSeek-V4.1-Flash-1017-uncensored-rad

## Build and serve

    ROCM=/opt/rocm/core-10.1
    export ROCM_PATH=$ROCM HIP_PATH=$ROCM PATH=$ROCM/bin:$PATH CC=gcc-14 CXX=g++-14
    cmake -S . -B build -G Ninja -DRAD_WITH_HIP=ON -DRAD_WITH_FFMPEG=ON -DRAD_GPU_TARGETS=gfx1201 \
        -DCMAKE_PREFIX_PATH=$ROCM -DCMAKE_HIP_COMPILER=$ROCM/lib/llvm/bin/clang++ \
        -DCMAKE_HIP_COMPILER_ROCM_ROOT=$ROCM -DCMAKE_HIP_FLAGS=--rocm-path=$ROCM
    cmake --build build
    build/bin/radiance --config ds41/ds41-tp2.yaml --check   # parse, validate and plan; serves nothing
    RADIANCE_HOME=build/radiance_home build/bin/radiance --config ds41/ds41-tp2.yaml   # http://127.0.0.1:8010

Edit `model:` in the YAML to your download path and `cards:` to your GPU indices. The configs carry
this machine's choices: two 32 GB cards per pair at a 240 W cap, the model on a separate NVMe drive,
121 GiB of RAM. `host-pool-mib` is the model's total host pool in 2.0 (1.17 took it per card).
Leave `deterministic` unset: this model does not fit in VRAM, and pinning the placement stops the
engine promoting the hot experts.

### Two cards (`ds41-tp2.yaml`)

    cards: [0,2]                   # both x8 slots on this board
    models:
      deepseek-v4.1-flash-uncensored:
        model: "/path/to/deepseek-v4.1-flash-1017-uncensored.rad"
        tp: 2
        tp-wire: "exact"
        max-num-seqs: 4
        max-model-len: 262144
        placement: "expert_tiered"
        host-pool-mib: 73728
        kv-cache-dtype: "fp8"      # exact here, half the cache of bf16 (see below)
        prefix-resume: "nearest"
        spec-ngram: 16
        draft-window: "adaptive"
        expert-profile: "ds41/expert-train.json"
        chat-template-kwargs: {"enable_thinking":false}

### Four cards (`ds41-tp4.yaml` + `ds41-tp4.env`)

Cards in slot order `[0,1,2,3]` (x8, x4 riser, x8, x4 riser), `host-pool-mib: 32768`, `tp-wire:
"wht6"`, `kv-cache-dtype: "fp8"`, and the two link settings in `ds41-tp4.env`, which must be in the
environment:

    set -a; . ds41/ds41-tp4.env; set +a      # RADIANCE_EXPERT_SPLIT=104,88,104,88  R4D_AR4_SHARD_WEIGHTS=1,0,1,0

The split gives each x4 card only as many experts as fit in its VRAM, so no expert is ever copied
over a riser link; the x8 cards hold the rest and stream their overflow from RAM. With the fp8 cache a
card holds 3,573 expert units, so the riser cards take 88 experts a layer (1.17's bf16 cache: 84).
    RADIANCE_HOME=build/radiance_home build/bin/radiance --config ds41/ds41-tp4.yaml

## What this fork changes

On 2.0 (`main-2.0`):

- **Multi-row decode GEMV** for the GGUF k-quant dense weights (q5_K, q6_K, q8_0), ported from
  [mikoskinen/r9700-exact-serving](https://github.com/mikoskinen/r9700-exact-serving) (Apache-2.0).
  One block computes several output rows, so a small decode batch reads each weight row once. The
  output is bit-identical. A generated table (`tools/gg_mr_forms.py`) picks the form for each TP2 and
  TP4 shape. It is on by default; `RADIANCE_DS41_GG_GEMV=0` restores the stock kernel.
- **`kv-cache-dtype: fp8`**: the compressed latent and indexer-key caches store block-scaled E4M3
  entries (`abi/rad_kv_fp8.h`). The model writes those values already rounded to fp8, so the cache
  holds the same numbers as bf16 and the answers are byte-identical. The sliding-window cache stays
  bf16. At TP2 the KV cache drops from 37.1 KB to 20.0 KB per token per card.
- The DSpark drafter's MXFP4 experts load (a GGUF import is checked before MXFP4). DSpark is
  not enabled in these configs: on this machine it measured 38 tok/s against 49 without it.

Carried from the 1.17 work (both branches):

- `--spec-ngram` works on this container.
- Two kernel grids in `libr4d/r4d_ds41_ggml.hip`: `gg_gemm` runs one block per row group, and the
  MoE dot path runs one block a CU on single-token steps.
- `prefix-resume: nearest`: follow-ups start much faster, but their wording can differ from exact
  resume. Cold prompts are unaffected.
- Four cards on unequal links:
  - **`RADIANCE_EXPERT_SPLIT=108,84,108,84`**: the experts per layer each rank holds.
    - A rank given 84 holds all of them in VRAM, so nothing is streamed to it.
    - A split that does not fit is refused at startup.
    - Answers differ in wording from the even split's (mean KL 0.052).
  - **`R4D_AR4_SHARD_WEIGHTS=1,0,1,0`**: the four-rank exact all-reduce's shard weights.
    - A rank weighted 0 owns no shard and receives each message once instead of 1.5 times.
    - Results are the same as the even shards (mean KL 2e-7, top-1 identical).
  - **`tp-wire: wht6`** is honoured: lossy int8 for messages from 128 KiB up. It is off in these configs.
  - **`/stats` reports `link.ranks`**: all-reduce payload, promotion, demotion and streamed bytes, rank by rank.

## Measured

Ryzen 9 9950X3D, 121 GiB RAM, R9700 32 GiB cards at 240 W, ROCm 10.1. BetterBench compact
(`ds41-compact.json`, 6 passes; too few to publish as a ranking). Two cards, both x8 (cards 0 and 2):

| | 1.17 (`main`) | 2.0 port | 2.0 + multi-row GEMV + fp8 KV |
|---|---|---|---|
| Combined decode | 53.9 tok/s | 53.4 | 52.5 |
| Update p99 | 54.1 ms | 54.3 | 56.6 |
| First token, median | 428 ms | 439 | 396 |
| Aggregate at 1 / 2 / 3 streams | 48.8 / 63.3 / 69.9 | 48.2 / 64.4 / 71.8 | 48.4 / 67.8 / 74.9 |
| Prefill at 1.5K / 5.9K / 23.5K | 1,240 / 1,873 / 2,101 | 1,201 / 1,519 / 1,978 | 1,231 / 1,865 / 2,056 |
| KV cache per token per card | 37.1 KB | 37.1 KB | 20.0 KB |

1.17 measured 2026-11-11; 2.0 measured 2026-11-14. Single-stream decode differs by less than the spread
between runs. The multi-row GEMV pays off when several requests decode together: 2.0 serves 2 and 3
streams 7% faster than 1.17.

Four cards (link-safe profile), standard BetterBench at concurrency 1 and 4 (`ds41-std14`), M2B link
at Gen4 throughout, 2026-11-14:

| split (2.0, wht6, fp8 KV) | decode | 1 / 4 streams | prefill 1.5K / 5.9K / 23.5K / 94K | first token | experts into each x8 card | into x4 cards |
|---|---|---|---|---|---|---|
| 108,84,108,84 | 77.5 | 73.3 / 154.3 | 2,342 / 2,361 / 2,393 / 2,159 | 92 ms | 359 / 337 GB | 0 |
| 104,88,104,88 | 78.0 | 73.7 / 158.9 | 2,351 / 2,377 / 2,399 / 2,156 | 91 ms | 266 / 246 GB | 0 |

Four cards on 1.17 (compact BetterBench, every link at Gen5): 80.7 tok/s decode, aggregate 77.0 /
110.7 / 134.2 at 1 / 2 / 3 streams, prefill 2,579 / 2,697 / 2,726 with wht6, first token about 100 ms.
The two benchmarks differ in corpus passes and concurrency, and M2B was at Gen4 for the 2.0 runs.

## What has and has not been tested

Tested on one machine (Ryzen 9 9950X3D, 4x R9700, ROCm 10.1), 2026-11-14:

- TP2 and TP4 start from the README commands as written and answer correctly.
- BetterBench runs above: up to 4 concurrent sequences, prompts up to 94K tokens, thinking off.
- `kv-cache-dtype: fp8` returns byte-identical text to `bf16` (four prompts, greedy).
- The multi-row GEMV returns bit-identical results to the stock kernel (`r4d_selftest --mrcheck`).

Not tested: thinking mode, contexts near the 262K limit, more than 4 sequences, tool calls, images,
other card families, other machines. The TP4 split and shard weights assume this slot layout
(x8, x4, x8, x4); on four equal links use an even split (leave `RADIANCE_EXPERT_SPLIT` and
`R4D_AR4_SHARD_WEIGHTS` unset).

## Known problems

- Some launches run new prompts at 37-39 tok/s instead of about 52 for that server's whole life,
  with repeat prompts unaffected; a restart has appeared to clear it. Cause unknown. Seen on 1.17.
- At startup on 2.0 the all-reduce link copy can stall for 5 s ("no queue advance for 5 s",
  `aql_copy_link`) on both cards. It has recovered each time before the first request.

## Files

- `ds41-tp2.yaml`, `ds41-tp4.yaml`, `ds41-tp4.env`: the 2.0 configs.
- `expert-train.json`: the warm-start expert ranking the configs load.
- `bench-ds41.sh`, `ds41-compact.json`: one compact BetterBench run against a server on port 8010.
- `compact_report.py`: trims a BetterBench `results.html` to a short header and uniform result cards.
- `serve-ds41.sh`, `tune/`: the 1.17 flag launcher and tuning tools (serve on `main` only).
  - `tune/tune.py` restarts the server and runs a fixed workload.
  - `blind.py` covers long context, follow-ups and edits.
  - `train.py` drives the expert ranking.
  - `stamp_*.py` read `RADIANCE_AQL_STAMP` traces.
