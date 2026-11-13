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
