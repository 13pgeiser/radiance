# DeepSeek-V4.1-Flash on R9700s

Radiance-DS4.1 v1.1 runs DeepSeek-V4.1-Flash-1017 on Radeon AI PRO R9700s, in either of two files:

| model id | file | experts | LiveBench (100 q) |
|---|---|---|---|
| `deepseek-v4.1-flash` (alias `default`) | [bakon3/DeepSeek-V4.1-Flash-1017-uncensored-rad](https://huggingface.co/bakon3/DeepSeek-V4.1-Flash-1017-uncensored-rad), `deepseek-v4.1-flash-1017-uncensored.rad`, 251 GiB | GGUF, 2.83 bpw | 86.2 |
| `deepseek-v4.1-flash-exl3` | [mikoskinen/DeepSeek-V4.1-Flash-1017-exl3-2.25bpw-rad](https://huggingface.co/mikoskinen/DeepSeek-V4.1-Flash-1017-exl3-2.25bpw-rad), `deepseek-v4.1-flash-1017-exl3-2.25bpw.rad` | EXL3, 2.25 bpw | 86.5 |

The scores tie within noise (difference +0.2, 95% range -4.0 to +4.8); on this fork the GGUF file is the
faster one, so it is the default. It is [upstream PR #266](https://codeberg.org/StillDeadcode/radiance/pulls/266)
(the `deepseek41` plugin) plus tuning, the EXL3 expert kernels ported from mikoskinen's radiance-exl3 and
r9700-exact-serving (Apache-2.0), on Radiance 2.0: one YAML file configures a server
(`radiance --config FILE`), and every other model and feature behaves as upstream 2.0.

## Requirements

- **Cards:** AMD RDNA4 (`gfx1201`: Radeon AI PRO R9700, RX 9070 family), 32 GB each, two or four
  of them. The `deepseek41` kernels use RDNA4 WMMA and FP8 and are built for gfx12 only; no other
  family has been tried. 16 GB cards are untested and would hold far fewer experts.
- **RAM:** the experts that do not fit in VRAM must fit in a pinned host pool. At TP2 that is about
  60 GiB (the config pins 72 GiB; measured on a 121 GiB machine, so plan on 96-128 GB). At TP4 with
  an even split it is about 8 GiB (the config pins 16 GiB). A smaller machine needs
  `weights-disk-tier` (see Configuration).
- **Disk:** the 251 GiB model is read in place from its file, so it should sit on a fast NVMe drive.
- **Software:** Linux, ROCm (measured with 10.1), gcc 14, CMake and Ninja. Started from a plain shell with default
  limits (memlock 8 MB) and no extra environment, both configs serve.

## Quickstart

Five steps from nothing to a running server on two cards. Run them from the repo root.

1. Get the code:

       git clone https://codeberg.org/Dad_Vibes/radiance-ds4.1-vibes.git
       cd radiance-ds4.1-vibes

2. Build. Set `ROCM` to your ROCm install:

       ROCM=/opt/rocm
       export ROCM_PATH=$ROCM HIP_PATH=$ROCM PATH=$ROCM/bin:$PATH CC=gcc-14 CXX=g++-14
       cmake -S . -B build -G Ninja -DRAD_WITH_HIP=ON -DRAD_GPU_TARGETS=gfx1201 \
           -DCMAKE_PREFIX_PATH=$ROCM -DCMAKE_HIP_COMPILER=$ROCM/lib/llvm/bin/clang++ \
           -DCMAKE_HIP_COMPILER_ROCM_ROOT=$ROCM -DCMAKE_HIP_FLAGS=--rocm-path=$ROCM
       cmake --build build

3. Download the model (251 GiB) into `models/`, where the configs look for it:

       pip install -U huggingface_hub
       hf download bakon3/DeepSeek-V4.1-Flash-1017-uncensored-rad --local-dir models

   To keep it elsewhere, change `model:` in the config instead.

4. Check the config. It parses, validates and plans, but serves nothing:

       build/bin/radiance --config ds41/tp2.yaml --check

   Edit `ds41/tp2.yaml` first if your cards are not HIP devices 0 and 1. TP2 pins 72 GiB of RAM
   (see Requirements); with less, see `host-pool-mib` under Configuration.

5. Serve and ask:

       RADIANCE_HOME=build/radiance_home build/bin/radiance --config ds41/tp2.yaml
       curl -s http://127.0.0.1:8010/v1/chat/completions -H 'Content-Type: application/json' \
         -d '{"model":"deepseek-v4.1-flash","messages":[{"role":"user","content":"Name three primes."}],"max_tokens":40}'

   The first start reads the model file, so it takes longer than later ones.

For four cards, use `ds41/tp4.yaml` in steps 4 and 5.

## Configuration

| file | for |
|---|---|
| `ds41/tp2.yaml` | two cards, generic: `cards: [0,1]`, both models (72 GiB host pool for the GGUF file, 80 GiB for EXL3) |
| `ds41/tp4.yaml` | four cards, generic: `cards: [0,1,2,3]`, even expert split, both models (16 / 48 GiB host pool) |
| `ds41/this-machine/` | `tp2.yaml`, `tp4.yaml` (GGUF), `tp2-exl3.yaml`, `tp4-exl3.yaml`, `tp4-x8x4.env`: one model a file, since the split and sidecar switches are process-wide; the author's tuned configs for the machine measured below (two x8 and two x4 slots, 121 GiB RAM); its paths and slots will not match yours |

What to change, and why:

- **`host-pool-mib`** is the pinned RAM, for the whole model, that holds the experts VRAM cannot fit.
  It is split evenly across the cards. Every expert must sit in VRAM or in
  this pool: at TP2 about 60 GiB overflow VRAM, so below about `61440` startup stops with "out of
  memory" and names the shortfall. On a machine without that much RAM, `weights-disk-tier: true`
  reads the experts that fit neither from the model file instead; each step then waits on the drive
  (untested here). At TP4 with an even split about 8 GiB overflow.
- **`cards`**: at TP2 use the two slots with the widest PCIe link. Experts move over it every step.
- **`kv-cache-dtype: fp8`** gives the same answers as `bf16` with half the cache (see below).
- **`tp-wire`**: `exact` is bit-exact. `wht6` sends the large prefill all-reduce messages as int8:
  5-10% faster prefill on four cards, with slightly different wording.
- Leave **`deterministic`** unset. This model does not fit in VRAM, and pinning the placement stops
  the engine from promoting the hot experts.

### Four cards on unequal links

On a board where some cards sit on narrower links (here two x8 slots and two x4 M.2 risers), two
environment settings keep the slow links nearly idle. `ds41/this-machine/tp4-x8x4.env` holds
them for slots in the order x8, x4, x8, x4:

    set -a; . ds41/this-machine/tp4-x8x4.env; set +a
    RADIANCE_HOME=build/radiance_home build/bin/radiance --config ds41/this-machine/tp4.yaml

- `RADIANCE_EXPERT_SPLIT=104,88,104,88` sets how many experts per layer each card holds, in card
  order. A card given 88 holds all of its experts in VRAM, so none are ever copied over its link.
  With the fp8 cache a 32 GB card holds 3,573 expert units, enough for 89 a layer, rounded down to an
  even 88. The x8 cards take the rest and stream their overflow from RAM. A split that does not fit
  is refused at startup.
- `R4D_AR4_SHARD_WEIGHTS=1,0,1,0`: the x4 cards own no all-reduce shard, so each large message
  reaches them once instead of 1.5 times.

On four equal links, leave both unset.

## What this fork changes

- **Multi-row decode GEMV** for the GGUF k-quant dense weights (q5_K, q6_K, q8_0), ported from
  [mikoskinen/r9700-exact-serving](https://github.com/mikoskinen/r9700-exact-serving) (Apache-2.0).
  One block computes several output rows, so a small decode batch reads each weight row once. The
  output is bit-identical. A generated table (`tools/gg_mr_forms.py`) picks the form for each TP2 and
  TP4 shape. It is on by default; `RADIANCE_DS41_GG_GEMV=0` restores the stock kernel.
- **`kv-cache-dtype: fp8`**: the compressed latent and indexer-key caches store block-scaled E4M3
  entries (`abi/rad_kv_fp8.h`). The model writes those values already rounded to fp8, so the cache
  holds the same numbers as bf16 and the answers are byte-identical. The sliding-window cache stays
  bf16. At TP2 the KV cache drops from 37.1 KB to 20.0 KB per token per card.
- The DSpark drafter's MXFP4 experts load (a GGUF import is checked before MXFP4). DSpark is off in
  the default configs and on in `this-machine/tp4-dspark.yaml` (+ `tp4-dspark.env`): with drafter_mx and
  the q8_0 sidecar it is faster for one user and slower for four (Measured). Without drafter_mx it
  measured 38 tok/s against 49. Make the GGUF file's sidecar once with
  `rad-info --recipe <exl3 dir>/dspark-dlw-q8_0.rad > dlw.recipe` and
  `rad-sidecar <uncensored .rad> -o dspark-dlw-q8_0.rad --recipe dlw.recipe --home build/radiance_home`
  (the EXL3 repo ships its own). W1 (`DSPARK_WALK`) and D7 (`DRAFT_DEPTH0`, `DRAFT_HYBRID`) below are
  experimental: answers byte-identical, no one-user gain measured, their four-user effect not yet measured.
  - **`RADIANCE_DS41_DRAFTER_MX=1`** (lever drafter_mx, port of mikoskinen 61815e67, Apache-2.0):
    the drafter's MXFP4 grouped GEMM in multi-row forms that launch only live experts' work and
    dequantise each block once for all of an expert's rows, in the stock kernels' summation order,
    so the bytes are the same. Off by default. `r4d_selftest --mxcheck` byte-compares it on a card;
    `tests/r4d_emu ds41mx` on the host.
  - **`RADIANCE_WEIGHT_SIDECAR=FILE`** (lever DLW, port of mikoskinen df860485): a small `.rad`
    whose entries stand in for the container's of the same name and shape. The EXL3 container's
    `dspark-dlw-q8_0.rad` serves the drafter's bf16 linears as q8_0 (572 MiB instead of about 1.05 GiB of bf16).
    Lossy for the drafter only; the trunk verifies, so answers stay the same. `rad-sidecar` writes
    one (`rad-info --recipe` prints the recipe a sidecar was made with); a sidecar is tied to the
    container size it was read from.
  - **`RADIANCE_DS41_DSPARK_WALK=1`** or **`=2`** (lever W1 / W1b, port of mikoskinen f28b8139,
    be5bf4c3, 0281f7cc, eecd93af, Apache-2.0): the DSpark Markov walk over the whole vocabulary,
    as the reference does, instead of re-ranking only the head's top `markov_top_k`. Each rank
    scores its vocabulary shard and the ranks agree on each step's token through one all-gather
    of a 16-byte key a sequence (`dspark_walk_step`, libr4d). `2` reads the succ rows through LDS
    as whole lines; same bits as `1`. Unset or `0`: today's walk. The drafter only proposes, so
    answers are unchanged; it raises acceptance (their record: +30 % tokens a step at a fixed
    window, essay +11.9 % tok/s). `r4d_selftest --case dspark_walk_step_f32` checks it on a card
    (its gather part needs four), `tests/r4d_emu ds41walk` on the host.
  - **`RADIANCE_DRAFT_DEPTH0=1`** (lever D7, port of mikoskinen 4675795f, 1b8848a2, Apache-2.0;
    needs `draft-window: adaptive`): the adaptive window may also choose depth 0 -- no query pass,
    no verify row, a plain step (the DSpark context pass still runs) -- where a measured plain step
    emits more tokens a millisecond than the drafting depth's measured yield. Probes at the drafting
    depth every `RADIANCE_DRAFT_PROBE` cycles at 0 (default 16, 2..4096) keep the estimates
    measured. **`RADIANCE_DRAFT_PROBE_BACKOFF=N`** (port of 6e02708b's back-off, 0..8): each probe
    that leaves 0 in place doubles the interval, up to 16 << N. Their record: c8 +4.1 %, back-off
    c4 +2.9 %; one sequence always drafts.
  - **`RADIANCE_DRAFT_HYBRID=1`** (port of 4675795f): beside DSpark, a sequence whose prompt lookup
    matches at least `RADIANCE_DRAFT_HYBRID_MATCH` tokens back (default 8, 1..256) verifies the
    lookup's 5 drafts instead of DSpark's; the next step is then planned after the commit rather
    than issued ahead. The lookup is the built-in index (`spec-ngram-min` / `-max` set its
    patterns); do not set `spec-ngram`, which turns DSpark off. Their record: one-user edit
    +12.3 %. Both levers only choose which drafts are verified and every emitted token is the
    trunk's (their record: byte-identical; here as exact as `draft-window: adaptive` itself).
    Unset: today's scheduler. `/metrics` shows `radiance:draft_zero_cycles_total`,
    `radiance:draft_probe_cycles_total`, `radiance:draft_hybrid_lookup_total` and
    `radiance:draft_hybrid_unahead_total` once either acts.
  - To run DSpark: `num-speculative-tokens: 5` (the container's `dspark.block_size`; any other
    value is refused), no `spec-ngram` (prompt lookup turns the draft head off), `draft-window:
    adaptive` optional.

- **EXL3 routed experts** (port of mikoskinen's radiance-exl3, Apache-2.0, in `exl3/`): the
  [EXL3 2.25 bpw container](https://huggingface.co/mikoskinen/DeepSeek-V4.1-Flash-1017-exl3-2.25bpw-rad)
  loads, its experts served by `exl3r4d`'s `moe_exl3_gate_up` / `moe_exl3_down`, whole on their card.
  Its experts are 136.0 GiB against 133.5 for the uncensored container, and its K 2.5 layers' experts
  are larger, so the uncensored split above does not carry over: `ds41/this-machine/tp4-exl3.yaml`
  starts from the even split. Not yet measured on this machine.
- `--spec-ngram` works on this container.
- Two kernel grids in `libr4d/r4d_ds41_ggml.hip`: `gg_gemm` runs one block per row group, and the
  MoE dot path runs one block a CU on single-token steps.
- `prefix-resume: nearest`: follow-ups start much faster, but their wording can differ from exact
  resume. Cold prompts are unaffected.
- Four cards on unequal links:
  - **`RADIANCE_EXPERT_SPLIT`** (here `104,88,104,88`): the experts per layer each rank holds.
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

| | 2.0 port | + multi-row GEMV + fp8 KV |
|---|---|---|
| Combined decode | 53.4 tok/s | 52.5 |
| Update p99 | 54.3 ms | 56.6 |
| First token, median | 439 ms | 396 |
| Aggregate at 1 / 2 / 3 streams | 48.2 / 64.4 / 71.8 | 48.4 / 67.8 / 74.9 |
| Prefill at 1.5K / 5.9K / 23.5K | 1,201 / 1,519 / 1,978 | 1,231 / 1,865 / 2,056 |
| KV cache per token per card | 37.1 KB | 20.0 KB |

Measured 2026-11-14. Single-stream decode differs by less than the spread between runs; the
multi-row GEMV pays off when several requests decode together (2 and 3 streams 4-5% faster).

Four cards (link-safe profile), standard BetterBench at concurrency 1 and 4 (`ds41-std14`), M2B link
at Gen4 throughout, 2026-11-14:

| split (2.0, wht6, fp8 KV) | decode | 1 / 4 streams | prefill 1.5K / 5.9K / 23.5K / 94K | first token | experts into each x8 card | into x4 cards |
|---|---|---|---|---|---|---|
| 108,84,108,84 | 77.5 | 73.3 / 154.3 | 2,342 / 2,361 / 2,393 / 2,159 | 92 ms | 359 / 337 GB | 0 |
| 104,88,104,88 | 78.0 | 73.7 / 158.9 | 2,351 / 2,377 / 2,399 / 2,156 | 91 ms | 266 / 246 GB | 0 |

v1.1, four cards (x8/x4 split 104,88,104,88, wht6, fp8 KV), `ds41-std14`, 2026-11-15, one run each:

| bakon3 GGUF | decode | 1 / 4 streams | prefill 2K / 32K / 128K | code | file edit | prose |
|---|---|---|---|---|---|---|
| `tp4.yaml` (prompt lookup) | 76.0 | 74.5 / 158.1 | 2,360 / 2,392 / 2,153 | 74 | 89 | 72 |
| `tp4-dspark.yaml` (DSpark + drafter_mx + sidecar) | 91.1 | 82.2 / 125.4 | 2,114 / 2,375 / 2,143 | 111 | 135 | 65 |

EXL3 at TP4 (`tp4-exl3.yaml`, split 106,86,106,86, 48 GiB pool): 57 tok/s on five greedy prompts against
70 for the GGUF file; the x4 cards hold only about 72 of their experts a layer and stream the rest. For
reference, mikoskinen's own engine (Docker image, their 70 switches, ETP) runs the same EXL3 file here at
125.6 decode, 108.9 / 172.6 at 1 / 4 streams on the same benchmark. Its remaining levers (P, ETP, the
VRAM set) are not in v1.1.

## What has and has not been tested

Tested on one machine (Ryzen 9 9950X3D, 4x R9700, ROCm 10.1), 2026-11-14 and 2026-11-15:

- v1.1: both files load and answer at TP4; the two-model `tp4.yaml` swaps between them on request
  (79 s first load, 58 s to EXL3, 25 s back). LiveBench, 100 questions, thinking on: 86.2 (GGUF, our
  engine), 86.5 (EXL3, mikoskinen's engine). drafter_mx: `r4d_selftest --mxcheck` 260 cases, 0 differ;
  DSpark, drafter_mx, sidecar, W1 and D7 all return the same greedy answers as prompt lookup.
- Not run for v1.1: TP2 with the EXL3 file (`tp2-exl3.yaml`, 80 GiB pool, untested), LiveBench on this
  engine's EXL3 path, more than one benchmark run per row.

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
  with repeat prompts unaffected; a restart has appeared to clear it. Cause unknown. Seen since the first port.
- At startup on 2.0 the all-reduce link copy can stall for 5 s ("no queue advance for 5 s",
  `aql_copy_link`) on both cards. It has recovered each time before the first request.

## Files

- `tp2.yaml`, `tp4.yaml`: the generic 2.0 configs (Quickstart).
- `this-machine/`: the author's tuned 2.0 configs and `tp4-x8x4.env` for x8/x4/x8/x4 slots.
- `expert-train.json`: the warm-start expert ranking the configs load.
- `bench-ds41.sh`, `ds41-compact.json`: one compact BetterBench run against a server on port 8010.
- `compact_report.py`: trims a BetterBench `results.html` to a short header and uniform result cards.
- `tune/`: checks and tracing tools that run against a server on port 8010.
  - `blind.py` covers long context, follow-ups and edits.
  - `gap.py` shows where a long cold prefill's time goes; `thread_flt.py` which threads fault.
  - `train.py` drives the expert ranking.
  - `stamp_*.py` read `RADIANCE_AQL_STAMP` traces.
