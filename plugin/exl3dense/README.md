# exl3dense — canonical EXL3 dense linears (radiance 1.12.0 / plugin ABI 27)

Five ops. Two are over the same canonical planes:

- **`exl3_dense`** — the fused dense EXL3 projection. The trellis is decoded *inside* the GEMM and
  the result follows exllamav3's own rounding order, so a GEMM served from this op carries no
  weight round-trip. This is the op a dense architecture should issue.
- **`exl3dense_copy_cols`** — one contiguous bf16 block into a column window of a wider buffer. No
  arithmetic: it is the scatter a `gemm_nt` cannot do (the engine's `gemm_nt` refuses a strided
  output), used to land the GDN block's `a`/`b` projections in the tail of the fused `[q|k|v|a|b]`
  buffer. Deliberately outside the accuracy discussion — it moves bytes and rounds nothing.
- **`exl3dense_gemm_f16`** — one plain F16 weight `[N,K]` times a bf16 activation, fp32 sums over
  k ascending, one RNE store. The GDN block's `in_proj_a`/`in_proj_b` are plain F16 tensors in the
  container, which the engine's `gemm_nt` cannot be handed beside a bf16 activation. Two tensors,
  48x5120 each.
- **`exl3dense_dump`** — a debugging tap: on each issue, append one activation's values to the file
  `EXL3DENSE_DUMP` names (a header line, then raw little-endian f32). Inert when the variable is
  unset. No output operand and no weights, so it cannot change the graph.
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
| `exl3_dense` | `M` `N` `K` `dtype` `codebook` | `a`in, `codes`w, `suh`w, `svh`w, `y`out |
| `exl3dense_copy_cols` | `M` `N` `dst_pitch` `dst_col` | `src`in, `y`out |
| `exl3dense_gemm_f16` | `M` `N` `K` | `a`in, `w`w, `y`out |
| `exl3dense_dump` | `M` `n` `tag`? | `x`in |
| `exl3_dequant_bf16` | `N` `K` `dtype` `codebook` | `codes`w, `suh`w, `svh`w, `suh1`w?, `y`out |

### `exl3_dense` (the fused projection)

Semantics per output row `m`, output column `n = b0 + r` (`b0` a block of 128, `r < 128`):

```
1.  x[m][k] = f16_rne( a[m][k] * suh[k] );  x = f16_rne( had128_over_k(x) )
2.  acc[r]  = sum over k ascending of float(x[m][k]) * What[b0+r][k]     -- fp32, no FMA
3.  y[m][n] = bf16_rne( had128_over_n(acc)[r] * svh[n] )
```

`s` is `suh`, or `suh1` for output rows `[N/2, N)` of a stacked gate_up weight (`N % 256 == 0`
then, so every 128-block lies in one half). This is exllamav3's rounding order for the same
weights — radiance's own `moe_exl3_gate_up` step 1 and `moe_exl3_down` steps 1-3
(`vendor/radiance-exl3` docs/OPS-exl3.md, kernels/exl3ref/ref.c) — with the routing, the expert
tables and the silu gate_up product left out: one projection.

- `a`: IN, `bf16` (or `f16`), read as a **matrix view**: `rows` rows of `K` contiguous elements,
  `rows` elements apart by `stride[0]`. The declared rank may be more than 2 — the GDN output feeds
  `linear_attn.out_proj` as `[T, head_v, n_head_v]` (rank 3, contiguous), whose bytes are exactly
  `[T, K]` with `K = head_v * n_head_v` — so the launch takes the rows from **axis 0** and the row
  pitch from **`stride[0]`**, and requires the last axis contiguous and the pitch at least `K`. A
  rank-2 `[M,K]` view is the same rule. (The shape hook still describes the logical matrix, rank 2
  `[M,K]`: a descriptor has no column offset and the engine does not compare ranks at issue.)
- `codes`, `suh`, `svh`: IN, the weight as THREE single-plane weights — one canonical plane each,
  each declared against the container tensor (`RadWeightDecl::source`). The layout hook answers per
  plane: `codes` → `RAD_OK`, tag **`exl3dense.trellis`**, dtype **`EXL3DENSE_DT_TRELLIS`**
  (`RAD_DT_PLUGIN_BASE + 0`), shape `[rank_rows, K]`, `bytes = rank_rows * ceil(K*bits/8)`,
  `align 64`; `svh` → the same rows form while a shard cuts it, else `RAD_E_UNSUPPORTED`; `suh` →
  `RAD_E_UNSUPPORTED` (one f16 a column, one row: no shard cuts it). `relayout` copies this rank's
  rows (the loader staged exactly those) and `unrelayout` is its inverse. The private dtype is the
  point: the core cannot size it, so the weight is materialised instead of mapped, which is what
  keeps these weights resident and lets the op resolve to a device row (the mapped tier forces the
  host domain, whose reference cannot serve). The launch accepts the private dtype or the canonical
  core `uK` plane (same bytes). `RAD_E_DTYPE` for anything else: a non-`exl3` scheme, a rotation that is not `h128`,
  another codebook, a `suh.1` plane (a stacked `gate_up` uses another input scale and has no
  operand here), a declaration that takes several planes as one operand, a swapped role, or a plane
  of another dtype or block. `RadLayoutFn` is not told the shard, so the split is by plane kind.
- `dtype`: `exl3k2` … `exl3k8` **or** `u2` … `u8` (the core dtype the codes plane is stored as),
  mapping to the same K; it must agree with the `codes` operand's dtype.
- `y`: OUT, **bf16** `[M,N]`, last axis contiguous; a column view may carry a row pitch wider than
  `N` (`y[m * y_pitch + n]`), and every row is written up to `N` with the gap left alone. bf16
  because that is the dtype of every other activation in the graph (an f16 activation buffer made
  340 other ops refuse). The store is one RNE bf16 rounding, written as the integer rule so the
  compiler cannot fuse the `col * svh` multiply into it (ISA: `v_mul_f32` then
  `v_add3_u32 ..., 0x7fff` with the `v_bfe` tie bit and a high-half store; no `v_fma_mixlo_f16`, no
  `v_cvt_pk_bf16_f32`; unit-proved against `rad_f32_to_bf16` on 296,620 values with 0 mismatches).
  Cost, measured and stated: an 8-bit mantissa puts the store's own rounding floor at ~1.6e-3
  relative L2 against an unrounded reference, so no bf16-output kernel can meet a 1e-3 gate -- see
  `logs/night/ws-K.md`, "bf16 output: the numbers, and the contract conflict".
- `M`: the BAND's capacity, `RAD_PROLE_CAPACITY` -- the geometry is frozen at the band's upper
  bound and the launch takes the row count from the operands (`rad_tensor_rows(a)`), refusing a step
  with more rows than the bound. Two device rows, disjoint bands: `exl3_dense_gemv` (`M <= 16`) and
  `exl3_dense_tiled` (`M >= 17`), chosen by the band (hence by the step's rows); they give the same
  bits for the same operands, which the test checks at M = 16.
- The shape hook describes every operand (codes uK `[N,K]`, suh f16 `[1,K]`, svh f16 `[N,1]`).
- The layout hook reads the encoding **semantically**: scheme `exl3`, rotation `h128`, the codebook
  out of `transform` (`"<codebook>/h128"`) and K out of the codes plane's core dtype (`u3`..`u8`);
  then the one selected plane must be the role/dtype/block that operand reads — and the answer is
  `RAD_E_UNSUPPORTED`, so nothing is materialised. Deliberately not `exl3_encoding_read()`: that
  answers `rad_enc_equal`, a `memcmp` against `exl3_encoding_make`'s bytes, so an unrelated byte a
  reader leaves set would refuse a right weight.
- Each weight must be declared with `source` = the container tensor's name (what `rad-info -v`
  lists); with no resolvable source the builder hands a plain single-plane encoding, which this
  hook refuses by name at declare.

### `exl3dense_copy_cols`

`y[m * dst_pitch + dst_col + n] = src[m * N + n]` for `m < rows`, `n < N`; every column outside the
window is left exactly as it was.

- `M`: the band's capacity, `RAD_PROLE_CAPACITY` — the rows come from `src`.
- `N`: the block's width. `dst_pitch`: the destination's row pitch. `dst_col`: the window's first
  column. `dst_col + N <= dst_pitch` is required, and a negative or absent pitch/column is refused.
- `src`: IN, bf16 `[rows, N]`, rows contiguous (`stride[1] == 1`, `stride[0] == N`).
- `y`: OUT, bf16, the column view: its last axis contiguous and **its row pitch read from the
  operand** (which must equal the declared `dst_pitch`). `y->shape[1]` is not assumed to be `N`; it
  only has to cover `dst_col + N`, and its row count only has to cover the source's.
- One gfx1201 workgroup a row (128 threads sweeping the row) and a host reference that is a plain
  row copy; the two are byte-identical. No rounding, so no accuracy question.

### `exl3dense_gemm_f16` (a plain F16 weight)

`y[m,n] = bf16_rne(sum over k ascending of float(a[m,k]) * float(w[n,k]))` -- fp32 accumulation, no
fused multiply-add, exactly `exl3_dense`'s GEMM without the trellis; the exact f32 value when `y` is
f32.

- `M`: the band's capacity, `RAD_PROLE_CAPACITY` — the rows come from `a`. `N`, `K`: this rank's
  slice, no alignment needed (each thread walks one output column's whole `K`).
- `a`: IN, bf16, a **matrix view** like `exl3_dense`'s (`rows` from axis 0, row pitch `stride[0] >=
  K`, trailing axes contiguous).
- `w`: WEIGHT, f16 `[N, K]`, dense rows (`stride[0] == K`), read as f16 by its bytes whatever the
  engine would assume from the graph. No layout hook: the container's tensor is read where it lies.
- `y`: OUT, bf16 or f32, a matrix view with its row pitch (`>= N`).
- One gfx1201 workgroup a row (128 threads over the columns) and a host reference; the two agree bit
  for bit at `[4 rows, 48, 5120]` for both destination dtypes
  (`tests/gemm_f16_gpu_test.hip`), and the host row is within 8.2e-7 relative L2 of an f64
  reference on the container's real `in_proj_a.weight` and the engine's own activation rows
  (`tests/diag/diag_gemm_f16_real.py`).

### `exl3dense_dump` (debugging)

On every issue, appends one activation to the file `EXL3DENSE_DUMP` names:

```
exl3dense_dump tag=11 rows=2 n=3<newline>
<rows*n f32, little-endian, row-major>
```

- params `M` (a capacity), `n` (the row width), `tag` (optional int; absent is 0, so a reader can
  tell several dumps apart). One operand `x`, IN, bf16 or f32, a **matrix view** like the other ops
  (rows from axis 0, rows `stride[0]` apart, last axis contiguous, `pitch >= n`, `rows` within `M`).
  **No output operand and no weights**, so the graph's liveness, plan and placement are untouched.
- Enabled by the environment variable, read on every issue. `EXL3DENSE_DUMP=/path/file` appends
  (creating on first use); unset or empty and the row returns `RAD_OK` immediately — no file, no copy,
  no sync.
- Two rows, one writer: the host row converts in place and appends; the device row copies the
  operand's rows off the stream (a 2-D host copy of the native dtype) and appends through the same
  writer, so both produce byte-identical files. The device row **synchronises the stream** when the
  variable is set — a launch may not do that (`rad_abi.h`), and this is the deliberate, documented
  exception for a debug row that is inert otherwise.
- The host row reads host memory; a device-domain operand needs the device row (the engine picks the
  device row by default, and an architecture issuing the op on the device domain gets it).

### `exl3_dequant_bf16` (the weight as bf16, unchanged from WS-B)

- `N`, `K`: this rank's `[rows = out features, cols = in features]` slice; both multiples of 128
  (complete h128 blocks on both axes). `suh1` present requires `N % 256 == 0`.
- `dtype`: `exl3k2` … `exl3k8`, the codes' K in bits. It must agree with the `codes` operand's
  `uK` dtype; `exl3k1` has no string and is refused.
- `codebook`: `mul1`, `mcg` or `3inst`. The encoding's transform names it (`mul1/h128` etc.);
  `mul1` is the `0x83DCD12D` codebook marker, not a multiplicative scalar. An unknown name is
  refused (`RAD_E_INVAL`), never defaulted.
- `codes`: WEIGHT, `uK [N,K]`, row-major, LSB-first along the row, the canonical plane.
- `suh`: WEIGHT, `f16 [1,K]` (or rank 1 `[K]`), the input scales.
- `svh`: WEIGHT, `f16 [N,1]` (or rank 1 `[N]`), the output scales.
- `suh1`: WEIGHT optional, `f16 [1,K]`; the up half of a stacked gate_up. Rows `[N/2,N)` read it,
  rows `[0,N/2)` read `suh`. The current importer has no stacked EXL3 linear, so callers normally
  pass it absent.
- `y`: OUT, `bf16 [N,K]` row-major contiguous.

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

- `exl3dense_linear.h`: the op's contract (op string `exl3_dense`, params, the call struct, the
  host entry).
- `exl3dense_linear.cpp`: schema, shape hook, the layout hook (three single planes, stored as is),
  operand reader, host-row scratch.
- `exl3dense_linear_ref.cpp`: host reference — the three plane operands, then the prologue, the fp32
  GEMM and the epilogue above, one 128-row block at a time (`kernels/exl3ref/ref.c`'s shape, no
  allocation in the launch).
- `exl3dense_linear_kernel.hip.h`: one templated device kernel; `MT` = the band's activation row
  tile. It reads the three plane pointers directly, then per 128-column k-block decodes the 64
  trellis tiles into fp16 `What` in LDS, rotates the rows, accumulates each thread's output column
  over k ascending in f32, and after the k loop does the n-Hadamard, svh and one f16 store at
  `y[m * y_pitch + n]`. Static LDS 37 KiB at MT = 16, 41 KiB at MT = 32.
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
      -DCMAKE_PREFIX_PATH=/home/orca/Projects/Quant/vendor/radiance-1.12.0 \
      -DCMAKE_HIP_COMPILER=/opt/rocm/lib/llvm/bin/amdclang++ \
      -DRAD_GPU_TARGETS=gfx1201 \
      -DEXL3DENSE_VECTOR_DIR=/home/orca/Projects/Quant/night-ws-A/tests/night/vectors
cmake --build build-exl3dense -j4
ctest --test-dir build-exl3dense -L host --output-on-failure
```

The plugin is gated to plugin ABI 27 and records `RADIANCE_VERSION` (1.12.0 `5a9ce4912bb4`).

## Tests

- `exl3dense_linear_host` (host): the reference against an independent oracle — the full f32 weight
  from `exl3_decode_rows`, then `A @ W^T` in f32 ascending k, left in f32 — over every K, every
  codebook, both activation dtypes, M = 1..64. The op's bf16 store is then the dominant term, so the
  case line prints both `rel_l2` and the pure bf16 store `floor` (measured 1.60e-3 … 1.94e-3 against
  a floor of 1.58e-3 … 1.91e-3, bound 2e-3 = floor + arithmetic).
  The layout hook is checked on the container's own encoding built by hand for u3/u4/u5/u6 (and
  asserted memcmp-equal to `exl3_encoding_make`'s): each of the three planes comes back
  `RAD_E_UNSUPPORTED` (stored as is, mapped tier legal), including with `reserved`/`extent[]` bytes
  a loader may leave set; and `RAD_E_DTYPE` for a multi-plane declaration, a swapped role, scheme
  `affine`, another rotation, another codebook, a `suh.1` plane, non-K-bit codes and a plane of
  another block. Every malformed call is refused: null pointers, wrong dtypes/ranks/extents/strides,
  an unknown codebook, a null plane, overflowing products.
- `exl3dense_linear_gpu_test` (GPU): the plugin's own two launch rows against the host reference,
  bit for bit — WS-A's real 128x128 blocks at M = 1/8/16/17, every K × codebook at M = 16 and 33,
  a 512x512 M=1024 prefill, the bands against each other at M = 16, the launch-row refusals, a
  `y` row pitch wider than `N` (each row written up to `N`, the gap untouched), the band-capacity
  geometry (params `M=16`/`2048` with 4-row operands on both bands), and the device store's bf16
  rounding (`f32_to_bf16` vs `rad_f32_to_bf16` on 296,620 values: exact bf16 ties both parities,
  subnormals, the overflow edge, inf/NaN and random f32 -- 0 mismatches).
  `--case DIR` runs one pass's operands through the band its M selects and writes `y.bin`; that is
  the hook `exllamav3_linear_compare.py` drives.
- `tests/exllamav3_linear_compare.py`: the strict gate. It runs the real device kernel and
  exllamav3's own `exl3_gemv` on the same operands — WS-A's real blocks, non-square and TP-sliced
  shapes, and the model's real shapes (lm_head 248320x5120 k3, an MLP down 5120x17408 k4,
  12288x6144) — and reports `||ours - native||_2 / ||native||_2`. Bound 1e-3, 38 cases, worst
  2.303e-4 against the native f32 output and 4.552e-4 against its f16 output
  (`logs/night/ws-K-exllamav3-linear-gemm.log`). exllamav3's GEMV refuses M > 16, so the prefill
  band's accuracy is covered by the two checks above: device == host reference bit for bit, and the
  host reference within 1e-3 of the f32-weight oracle.

- `exl3dense_synthetic`: every `K=2..8` × `{3inst,mcg,mul1}` and stacked `suh1` cases, compared bit
  for bit with `exl3_decode_rows` + one RNE bf16; malformed args refuse.
- `exl3dense_vectors`: WS-A's four real 128x128 blocks (`night-ws-A/tests/night/vectors/k3..k6`),
  compared bit for bit with `oracle_bf16.bin`.
- `exl3dense_gpu_test` (`-DEXL3DENSE_GPU_TESTS=ON`, label `gpu`): the same real blocks plus all
  synthetic cases on the card; every output must be ≤1 bf16 ulp from the f32 oracle. GPU runs need
  the orchestrator's permit and the `gpu0` flock; no model runs.
- `tests/exllamav3_gemm_compare.py`: the WS-B check of `exl3_dequant_bf16`'s BF16 weight against
  the same native operator. It measures the weight-round-trip cost (worst 1.842e-3) that
  `exl3_dense` removes; kept as the record of why the second op exists.

## What is not implemented, and why

- **No `gemm_nt` row.** A second row answering the stock `gemm_nt` name is pointless: that op's
  schema (`a, b, y` with `dtype` from the model config) belongs to libr4d, the first plugin to
  declare an op fixes it, and a row must implement its op's schema and operand order. An EXL3
  projection is reached by its own name, `exl3_dense`.
- **No joined-planes operand and no relayout.** A weight the loader must materialise into another
  form cannot be read where it lies, and the mapped tier refuses it (`rad_abi.h`, RadLayoutFn).
- **No N/K tail (`N_odd`/`K_odd`).** Every EXL3 linear of the current model has `N % 128 == 0` and
  `K % 128 == 0` (`models/rad/base-exl3.rad.inventory.json`, 401 linears), so a tail path would be
  dead code. The op refuses an odd extent by name (`RAD_E_SHAPE`); adding a tail later means one
  more row, not a contract change.
