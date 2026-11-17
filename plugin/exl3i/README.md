# exl3i -- EXL3-V3 linears and token embeddings on gfx1201

The radiance kernel plugin for EXL3-V3 weights: a trellis-coded weight at any rate in 1/8 steps (K = m/16, from 0.125
to 8 bits a weight), decoded on the GPU in the GEMM itself. Radiance 2.1.0, plugin ABI 40, interface version 5
(`include/exl3i_abi.h`). Device code is gfx1201 only; the host parts build and test without a GPU.

## What it serves

Rows of the op `exl3i_dense` (radiance picks the path by the launch's real rows and the act mode):

| row | act | what it does |
|-----|-----|--------------|
| `exl3i_gemm_nt` | f16 / bf16 | the f16 WMMA kernel. Below 512 rows it is the whole linear; from 512 rows a two-pass prefill (T2: the decoded plane once per launch). |
| `exl3i_gemm_nt_a8` | `a8t`, `a8g128`, `a8g256`, `a8g512`, `a8g1024` | the A8 path from 512 real rows: rows rotated and quantised to int8 once (actq), the trellis decoded once per column chunk into an int8 plane (wdec8), then radiance's i8a8 GEMM. Below 512 rows it falls back to the f16 row. mad at `a8g128` with 1 to 8 rows takes the byte-sum GEMV (`exl3i_mad.hip.h`). |
| `exl3i_actq` | (producer side) | the A8 quantiser for up to four consumers of one x (AQ, interface version 5): optional pre stage (rmsnorm, silu_mul, mul), residual add, packed rows. |
| `exl3i_rerank` | (head) | logit rerank against an exl3i head for the drafter's candidates (up to 256 a row). |
| `embed_exl3i_gather` / `ref_embed_exl3i` | (token table) | the token embedding gathered from an exl3i trellis table: device row and host row (the reference). |
| `embed_tq_gather` / `ref_embed_tq` | (token table) | the token embedding from a table-quantised fwht128 table: device and host rows. |

Codebooks: **mul1** (the plain fp16 value: the f16 path only, A8 is refused on it; the 6.0-7.0 bpw picks' heads and some
embeddings), **mul1i8** (mul1's value rounded to the int8 grid; the served linears and the token table, `token_embd`)
and **mad** (IQR's computed code on the same int8 grid, byte-sum form; the served linears). Any other codebook name
(mul1i4) is refused by name (`RAD_E_DTYPE`, at the encoding read as `RAD_E_FORMAT`).

Per-weight activation modes come from the container's `exl3.act.<weight>` key (`include/exl3_act.h`): `f16`, `a8t`,
`a8g<N>` (N a multiple of 128). A value the parser does not know is refused, never read as f16.

Not in this plugin: the A4 path (W4A4, int4 activations on mul1i4) lives on branch `feat/exl3i-a4`; the V1 / V2 f16
kernels (exl3r4d) are on `qc-exl3-ladder`.

## Files

- `rows.c`: the rows, their constraints (codebook, act, K and N in 128s), and the shape hook.
- `nt.c`: the host side of `exl3i_gemm_nt` and `_a8`: operands, dispatch, the scratch arenas, the record's layout hooks.
- `exl3i_nt.hip.h`, `exl3i_nt_cb1.hip`, `exl3i_nt_cb3.hip`: the f16 kernel per codebook. `exl3i_rate.hip.h`: the decode
  policies (integer and fractional rates, the lane plans in `exl3i_plan*.h`).
- `exl3i_a8*.hip`, `exl3i_8a8.hip.h`, `exl3i_a8.h`, `exl3i_a8_dev.h`: the A8 path. `exl3i_mad.hip.h`: the mad GEMV.
- `exl3i_rerank.hip`, `rerank.c`, `rerank_ref.c`: the rerank row and its host reference.
- `embed_exl3i.*`, `embed_tq.*`: the two token-embedding gathers.
- The oracle (every decoder is checked against it) is `../exl3import/common/exl3i_decode.c`; the record's encoding is
  `../exl3import/include/exl3i_encoding.h` (transform `<codebook>/h128/k<rate>`, `/r16` for the head's row order).

## Build

```
cmake -S plugin/exl3i -B build-exl3i -G Ninja -DCMAKE_PREFIX_PATH=<radiance 2.1.0 install>
cmake --build build-exl3i -j
```

With HIP and `RAD_GPU_TARGETS` including gfx1201 the library and the device tests build; without it the library is
left out and the host tests still build. `EXL3I_BUILD_ID` sets the build id the plugin reports.

## Test

- Host (no device): `ctest --test-dir build-exl3i -L host` -- `exl3i_plan_test`, `exl3i_plan_tab_test`,
  `exl3i_twopass_host_test` (the A8 arithmetic, the arena, dispatch and refusals with the launchers stubbed),
  `exl3i_rerank_host_test`, `embed_exl3i_test` (the embedding host rows against the oracle, bit for bit, mul1, mul1i8 and mad).
- Device (gfx1201): `ctest --test-dir build-exl3i -L gpu` -- `exl3i_gpu_test`, `test_twopass` (with and without the
  fused GEMM), `test_ks`, `test_r16`, `test_aq`, `test_rerank`, `embed_exl3i_gpu_test`.
- Timing: `bench_twopass EXL3I.so --rate 4 --codebook mul1i8 --modes f16,a8,a8x,phases` (a driver, not a test).

Knobs that change the path, read from the environment at launch (the defaults are the shipped ones; the tests and
benches set them to compare paths): `EXL3I_A8_MIN_ROWS` (the A8 threshold, default 512), `EXL3I_A8_CHUNK_MB` (the int8
plane's chunk), `EXL3I_A8_FUSE` (0 turns the fused GEMM off), `EXL3I_MAD_GEMV` (0 turns the mad GEMV off), `EXL3I_T2_OFF`
(1 forces the plain f16 kernel below and above 512 rows).

## Numbers

The full records (kernel tables, the decode and prefill measurements, the A8 design) are not in this tree: they are in
rad-exl3-mix under `docs/plugins/exl3i/` (PERF.md, TWOPASS.md; A4.md for the W4A4 path).
