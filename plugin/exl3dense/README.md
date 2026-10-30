# exl3dense — canonical EXL3 dense linears (radiance 1.12.0 / plugin ABI 27)

Two ops over the same canonical planes:

- **`exl3_dense`** — the fused dense EXL3 projection. The trellis is decoded *inside* the GEMM and
  the result follows exllamav3's own rounding order, so a GEMM served from this op carries no
  weight round-trip. This is the op a dense architecture should issue.
- **`exl3_dequant_bf16`** — one weight decoded in full and written as BF16 `[N,K]`. It is the
  "what is this weight" op; its BF16 output carries the weight's own rounding (~1.6e-3 relative
  L2 on random inputs), so a GEMM built on it cannot meet a 1e-3 bound against exllamav3. Kept
  unchanged for callers that want the weight, and no longer the serving path (WS-K).

The canonical planes are read as stored. There is no private weight layout: a serving architecture
declares the three (or four) planes of `<X>.weight` as separate single-plane weight views
(`RadWeightDecl::source` = `<X>.weight`, `::planes` = `codes` / `suh` / `svh` / `suh.1`), so this
library is a kernel implementation only.

## Schemas

| op | params | operands |
|---|---|---|
| `exl3_dense` | `M` `N` `K` `dtype` `codebook` | `a`in, `codes`w, `suh`w, `svh`w, `suh1`w?, `y`out |
| `exl3_dequant_bf16` | `N` `K` `dtype` `codebook` | `codes`w, `suh`w, `svh`w, `suh1`w?, `y`out |

### `exl3_dense` (the fused projection)

Semantics per output row `m`, output column `n = b0 + r` (`b0` a block of 128, `r < 128`):

```
1.  x[m][k] = f16_rne( a[m][k] * s[k] );  x = f16_rne( had128_over_k(x) )
2.  acc[r]  = sum over k ascending of float(x[m][k]) * What[b0+r][k]     -- fp32, no FMA
3.  y[m][n] = f16_rne( had128_over_n(acc)[r] * svh[n] )
```

`s` is `suh`, or `suh1` for output rows `[N/2, N)` of a stacked gate_up weight (`N % 256 == 0`
then, so every 128-block lies in one half). This is exllamav3's rounding order for the same
weights — radiance's own `moe_exl3_gate_up` step 1 and `moe_exl3_down` steps 1-3
(`vendor/radiance-exl3` docs/OPS-exl3.md, kernels/exl3ref/ref.c) — with the routing, the expert
tables and the silu gate_up product left out: one projection.

- `a`: IN, `f16` or `bf16` `[M,K]` (rows may carry a wider pitch; the last axis is contiguous).
- `y`: OUT, `f16 [M,N]` row-major contiguous. `f16`, not `bf16`: it is the dtype exllamav3's own
  operator produces and the one the 1e-3 gate is measured against. A bf16 store of the same f32
  result is itself ~1.1e-3 relative L2 against the native f16 output — the same trap
  `exl3_dequant_bf16`'s BF16 weight fell into.
- `M`: the pass's row count. Two device rows, disjoint bands: `exl3_dense_gemv` (`M <= 16`) and
  `exl3_dense_tiled` (`M >= 17`). They give the same bits for the same operands; the test checks
  that at M = 16.
- Every other operand, and the `dtype`/`codebook` rules, as `exl3_dequant_bf16` below.
- The layout hook reads the encoding (`exl3_encoding.h`): an `exl3` encoding and nothing else, at
  the plane each operand names (`codes` / `suh` / `svh` / `suh.1`), stored as is
  (`RAD_E_UNSUPPORTED`); any other encoding is refused with `RAD_E_DTYPE` at declare.

### `exl3_dequant_bf16` (the weight as bf16, unchanged from WS-B)

- `N`, `K`: this rank's `[rows = out features, cols = in features]` slice; both multiples of 128
  (complete h128 blocks on both axes). `suh1` present requires `N % 256 == 0`.
- `dtype`: `exl3k1` … `exl3k8`, the codes' K in bits. It must agree with the `codes` operand's
  `uK` dtype.
- `codebook`: `mul1`, `mcg` or `3inst`. The encoding's transform names it (`mul1/h128` etc.);
  `mul1` is the `0x83DCD12D` codebook marker, not a multiplicative scalar. An unknown name is
  refused (`RAD_E_INVAL`), never defaulted.
- `codes`: WEIGHT, `uK [N,K]`, row-major, LSB-first along the row, the canonical plane.
- `suh`: WEIGHT, `f16 [1,K]` (or rank 1 `[K]`), the input scales.
- `svh`: WEIGHT, `f16 [N,1]` (or rank 1 `[N]`), the output scales.
- `suh1`: WEIGHT optional, `f16 [1,K]`; the up half of a stacked gate_up. Rows `[N/2,N)` read it,
  rows `[0,N/2)` read `suh`. The `exl3quant` importer serves the stacked gate_up (the checkpoint's
  gate and up, the gate half on `suh`, the up half on `suh.1`), and so does `qwen35_exl3`'s
  `ffn_gate_up` GEMM.
- `y`: OUT, `f16` / `bf16` / `f32`, 2-D `[M,N]` or 3-D `[tok, ..., ...]` with flat rows
  (row pitch = the trailing product). `f32` is a logits buffer (stored unrounded); `bf16` and
  `f16` round once (IEEE RNE), the model's wire dtype.

Semantics, exactly `exl3_decode_rows`' order:

```
y[n,k] = bf16_rne(
    ( had128_over_k( What[n,:] ) * suh[:]  had over n  ) * svh[n] )
```

`What` is the trellis decode (16x16 tiles, MSB-first state windows, codebook value one fp16
rounding); `had128` is the normalised natural-order Sylvester Hadamard over each block of 128,
butterflies in f32 then one multiply by `(float)(1/sqrt(128))`. `bf16_rne` is one IEEE
round-to-nearest-even conversion. `What` alone, or one Hadamard, is not the op.

## Implementation: `exl3_dense`

- `exl3dense_linear.h`: the op's contract (op string `exl3_dense`, the call struct, the host entry).
- `exl3dense_linear.cpp`: schema, shape hook, operand reader, layout hook, host-row scratch.
- `exl3dense_linear_ref.cpp`: host reference — the prologue, the fp32 GEMM and the epilogue above,
  one 128-row block at a time (`kernels/exl3ref/ref.c`'s shape, no allocation in the launch).
- `exl3dense_linear_kernel.hip.h`: one templated device kernel; `MT` = the band's activation row
  tile. Per 128-column k-block it decodes the 64 trellis tiles into fp16 `What` in LDS, rotates the
  rows, accumulates each thread's output column over k ascending in f32, and after the k loop does
  the n-Hadamard, svh and one f16 store. Static LDS 37 KiB at MT = 16, 41 KiB at MT = 32.
- `exl3dense_linear.hip`: the two band launches (MT = 1/2/4/8/16 buckets for the decode band,
  MT = 32 with `grid.y` over the rows for prefill).
- `exl3dense_device.hip.h`: the codebook, tile, rotation and rounding helpers both kernel families
  use. `f32_to_f16` is the integer RNE algorithm, not `__float2half_rn`: the compiler fuses a
  multiply feeding a conversion into one mixed-precision FMA (`v_fma_mixlo_f16`), which rounds the
  exact product once where the contract rounds the f32 product and then the f16 value. One element
  in 8448 differed from the host reference by 1 ulp before this was integer arithmetic.

## Implementation: `exl3_dequant_bf16`

- `exl3dense.h`: the frozen schema constants, the packed `Exl3DenseCall`, and the host decode entry.
- `exl3dense.cpp`: schema, shape hook, operand validation, host-row scratch.
- `exl3dense_ref.cpp`: host oracle; runs `exl3_decode.c`'s operations with init-allocated scratch
  (a launch may not allocate).
- `exl3dense_kernel.hip.h`: the device kernel; one workgroup per 128x128 output tile, trellis
  decode to fp16 `What` in LDS, then the two Hadamards/scales per row and one bf16 store.
- `exl3dense.hip`: the plugin launch adapter.

The host and device rows share one schema. The host row is a per-row reference
(`rad_kernel_reference`), the device row is not; `rad_plugin_reference` is 0 because the library is
mixed (the same pattern as `spechub`).

## Build

```sh
cmake -S plugin/exl3dense -B build-exl3dense -G Ninja \
      -DCMAKE_PREFIX_PATH=<radiance install prefix> \
      -DCMAKE_HIP_COMPILER=/opt/rocm/lib/llvm/bin/amdclang++ \
      -DRAD_GPU_TARGETS=gfx1201
cmake --build build-exl3dense -j4
ctest --test-dir build-exl3dense -L host --output-on-failure
```

The plugin is gated to plugin ABI 27 and records `RADIANCE_VERSION` (1.12.0 `5a9ce4912bb4`).

## Tests

- `exl3dense_linear_host` (host): the reference against an independent oracle — the full f32 weight
  from `exl3_decode_rows`, then `A @ W^T` in f32 ascending k and one f16 rounding — over every K,
  every codebook, stacked `suh1`, a bf16 activation, M = 1..64. Bound 1e-3 relative L2
  (measured 3.6e-4 … 4.2e-4). Every malformed call is refused: null pointers, wrong
  dtypes/ranks/extents/strides, an unknown codebook, `suh1` on a non-256 N, overflowing products.
- Device rows: checked against these host references bit for bit during development (the GPU tests and
  the exllamav3 comparisons were development harnesses, not part of the plugin); the served path is
  exl3r4d's, which is checked end to end (calib KLD byte-identical across its kernel forms).

- `exl3dense_synthetic`: every `K=1..8` × `{3inst,mcg,mul1}` and stacked `suh1` cases, compared bit
  for bit with `exl3_decode_rows` + one RNE bf16; malformed args refuse.

## What is not implemented, and why

- **No `gemm_nt` row.** A row answering the stock `gemm_nt` op name cannot work with this ABI's
  weight model: `gemm_nt`'s schema is `a, b(one weight), y` with `dtype` from the model config, so
  it has one weight operand for one plane, and an EXL3 weight is 3-4 planes that this op takes as
  separate operands (`codes`/`suh`/`svh`/`suh1`). Re-declaring the schema is refused at load (the
  first plugin to declare an op fixes it). The explicit-name route (`exl3_dense`) is the one the
  architecture targets.
- **No N/K tail (`N_odd`/`K_odd`).** Every EXL3 linear of the current model has `N % 128 == 0` and
  `K % 128 == 0` (`models/rad/base-exl3.rad.inventory.json`, 401 linears), so a tail path would be
  dead code. The op refuses an odd extent by name (`RAD_E_SHAPE`); adding a tail later means one
  more row, not a contract change.
