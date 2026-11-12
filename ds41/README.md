# DeepSeek-V4.1-Flash on two R9700s

Launch, benchmark and tuning scripts for this fork, as run on Linux. The model is
[bakon3/DeepSeek-V4.1-Flash-1017-uncensored-rad](https://huggingface.co/bakon3/DeepSeek-V4.1-Flash-1017-uncensored-rad)
(`deepseek-v4.1-flash-1017-uncensored.rad`, 251 GiB).

The scripts carry this machine's paths and settings: the model under `/run/media/adam-zhang/SERVE`,
ROCm 10.1 in `/opt/rocm/core-10.1`, `gfx1201` kernels, TP2 on two 32 GB cards at a 240 W cap. Set
`MODEL` for another model path; `bench-ds41.sh` also expects BetterBench and writes results on that
drive.

## Build and serve

    ROCM=/opt/rocm/core-10.1
    export ROCM_PATH=$ROCM HIP_PATH=$ROCM PATH=$ROCM/bin:$PATH CC=gcc-14 CXX=g++-14
    cmake -S . -B build -G Ninja -DRAD_WITH_HIP=ON -DRAD_WITH_FFMPEG=ON -DRAD_GPU_TARGETS=gfx1201 \
        -DCMAKE_PREFIX_PATH=$ROCM -DCMAKE_HIP_COMPILER=$ROCM/lib/llvm/bin/clang++ \
        -DCMAKE_HIP_COMPILER_ROCM_ROOT=$ROCM -DCMAKE_HIP_FLAGS=--rocm-path=$ROCM
    cmake --build build
    ds41/serve-ds41.sh          # http://127.0.0.1:8010, flags explained at the top of the script

## What this fork changes

- `--spec-ngram` works on this container (`core/engine_bringup.cpp`, one line).
- Two kernel grids in `libr4d/r4d_ds41_ggml.hip`: `gg_gemm` runs one block per row group, and the MoE
  dot path runs one block a CU on single-token steps.
- `--prefix-resume nearest` in the serve script: follow-ups start much faster, but their wording can
  differ from exact resume. Delete that line to go back. Cold prompts are unaffected.

## Measured, 2026-11-06

Ryzen 9 9950X3D, 121 GiB RAM, 2x Radeon AI PRO R9700 32 GiB, ROCm 10.1, 240 W cap. BetterBench compact
(`ds41-compact.json`, 6 passes, too thin to publish as a ranking):

| | |
|---|---|
| Combined decode | 53.6 tok/s |
| Update p99 | 57.5 ms |
| First token, median | 430 ms |
| Aggregate at 1 / 2 / 3 streams | 48.3 / 63.6 / 70.0 tok/s |
| Prefill at 1.5K / 5.9K / 23.6K tokens | 1,226 / 1,891 / 2,109 tok/s |

Tuning workload (`tune/tune.py`) on the final build with `nearest`: new prompts 52.64 tok/s, repeat
56.40, copy-heavy code edit 89.52, copy-heavy config edit 100.55. Follow-up decode: 53.4 tok/s at 8K
context, 51.6 at 32K, 48.3 at 130K.

## Four cards on unequal links

At `--tp 4` each rank owns a quarter of the routed experts, and on this box (two cards at x8, two at
x4 on M.2 risers) about 12% of every rank's experts do not fit in VRAM beside a 4 x 262K context
cache, so every card streams and promotes experts over its own link. These additions let the slow
or weak links carry less:

- `RADIANCE_DS41_EXPERT_SPLIT=108,84,108,84` (the plugin): the experts a layer each rank holds, in
  rank order, even counts summing to the model's 384. A rank given 84 holds all 3,360 of its units in
  VRAM, so nothing is streamed or promoted to it; the others take more and stream the overflow. A
  list that does not fit is refused at startup by name. Answers differ in wording from the even
  split's, as two ranks' do from four's (mean KL 0.052 over 24 documents either way); a split is
  deterministic.
- `R4D_AR4_SHARD_WEIGHTS=1,0,1,0` (libr4d): the four-rank exact two-shot all-reduce's shard weights,
  the table the eight-rank two-shot already had. A rank weighted 0 owns no shard and receives each
  two-shot message once instead of 1.5 times; the weighted ranks receive 1 + 2 x their share. Same
  results (mean KL 2e-7, top-1 identical; `r4d_selftest`'s nine four-rank rows pass bit for bit under
  1,0,1,0, 2,1,2,0 and 0,0,0,1, except the case that expects a 5-word message refused).
  `R4D_AR4_SHARD_WEIGHTS_MIN` keeps messages under that many elements even; `R4D_AR4_TS_MIN` replaces
  the one-shot row's `ts_min`, so smaller messages go two-shot too (1024: about 3% of decode speed).
- `--tp-wire wht6` is honoured (the branch pinned the wire exact): all-reduce messages from 128 KiB
  up, the prefill chunks, go as tiered int8 with even shards. Lossy, off by default.
- `/stats` gives `link.ranks`: all-reduce payload, promotion, demotion and streamed bytes and the
  expert units by tier, rank by rank. The all-reduce figure is the payload: a rank receives three
  times it for a one-shot message and 1.5 times for an even two-shot.

Compact BetterBench at four ranks, 240 W, every link at Gen5 (combined decode; prefill at 1.5K / 5.9K
/ 23.5K tokens): `108,84,108,84` with even shards 80.3 tok/s and 2,449 / 2,459 / 2,538; with
`1,0,1,0` 80.7 and 2,448 / 2,453 / 2,477; with `wht6` 80.7 and 2,579 / 2,697 / 2,726. The even expert
split measured 79.5 and 1,521 / 1,976 / 2,111 with one x4 link at Gen4, where it sent that card 120 GB
of experts in the run; the uneven split sends it none.

## Known problem

Some launches run new prompts at 37-39 tok/s instead of about 52 (about 25 ms a step instead of 19)
for that server's whole life, with repeat prompts unaffected. It hit 3 of the last 15 or so test runs,
and a restart has appeared to clear it. The cause is unknown: free memory, cached files and CPU
pinning did not explain it.

## Files

- `serve-ds41.sh`, `expert-train.json`: launch, and the warm-start expert ranking it loads.
- `bench-ds41.sh`, `ds41-compact.json`: one compact BetterBench run.
- `compact_report.py`: trims a BetterBench `results.html` to the short header and uniform result cards.
- `tune/`: `tune.py` restarts the server and runs the fixed workload, `show.py` prints its ledger,
  `blind.py` covers long context, follow-ups and edits, `train.py` drives the expert ranking, `gap.py`
  and `thread_flt.py` measure prefill and page faults, and `stamp_*.py` read `RADIANCE_AQL_STAMP` traces.
