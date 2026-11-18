# qwen35_exl3 -- the Qwen3.5 / 3.6 / 3.8 dense architecture with EXL3-V3 weights

One codebook for the exl3i weights: **mad** (mul1 and mul1i8 are retired; a container that names one is refused at load).

The radiance architecture plugin for the dense text models of the Qwen3.5 / 3.6 / 3.8 family whose linear layers are
EXL3-V3 weights (plugin `exl3i`). Radiance 2.1.0, plugin ABI 40. It declares the model's graph (the names map, the
blocks, the ops) and does not run kernels itself; the linears are `exl3i_dense` and the token table is `embed_exl3i`.

## What it serves

- **The trunk**: the decoder layers of the family: gated attention layers, gated delta-net (GDN, linear-attention)
  layers, the gated MLP, rmsnorm, rope. The blocks are `rad_block_attn_gated_exl3.h`, `rad_block_gdn_exl3.h`,
  `rad_block_mlp_exl3.h`.
- **The linears**: each EXL3-V3 weight is served through `exl3i_dense` at the rate its container carries (any rate in
  1/8 steps), with codebook mad (the one codebook; mul1 and mul1i8 are retired and refused at load), and the activation mode of its `exl3.act.<weight>` key (f16, a8t, a8g<N>).
  `exl3_dense_op.h` checks each weight's encoding and picks its mode; a mode no kernel serves fails the load by name.
- **The token embedding**: `token_embd.weight` as an exl3i trellis table (`embed_exl3i`, codebook mad, rows
  natural or R16), as a table-quantised fwht128 table (`embed_tq`), or as a plain bf16 table.
- **The head**: `output.weight` as an exl3i head in R16 row order (the rows of the head are stored permuted), and the
  drafter's candidates rescored against it by `exl3i_rerank` (on one rank only; `QWEN35_EXL3_RERANK=0` turns it off).
- **The drafter**: DFlash2 when the container carries a `draft.` block (`arch/common/rad_block_dflash2.h`), fed by the
  trunk's taps. Its logits are rescored against the trunk's head, or against the recipe's `dflash.rerank_head`.
- **The decode step**: small ops fused where a kernel serves them (`exl3_fuse.h`; `QWEN35_EXL3_FUSE=0` turns the
  fusions off, a comma list of `addnorm`, `gdn`, `qk`, `gate` selects which). The A8 activation quantiser (AQ) feeds the linears its rows directly
  (`QWEN35_EXL3_AQ=0` and `QWEN35_EXL3_AQ_XB=0` turn it off, the second for the decode band's mad GEMV).

Not served on this branch: the V1 / V2 `exl3` containers (their op `exl3_dense` has no provider here: they stay on
`qc-exl3-ladder`). Tensor parallel: the exl3i weights serve at one rank; the rerank and the embedding gather need the
whole row on every rank.

## Files

- `qwen35_exl3.cpp`: the architecture: the names map, the declaration of the graph, the step's ops.
- `exl3_dense_op.h`: the per-linear op (the encoding check, the act modes, the shared row buffers for AQ).
- `exl3_fuse.h`: the step fusions and their switch.
- `rad_block_*_exl3.h`: the attention, GDN and MLP blocks.
- `qwen35_exl3.h`: the plugin's declarations and static structures. `RADIANCE_VERSION`: the radiance version it targets (2.1.0).

## Build and test

```
cmake -S plugin/qwen35_exl3 -B build-qwen35 -G Ninja -DCMAKE_PREFIX_PATH=<radiance 2.1.0 install>
cmake --build build-qwen35 -j
ctest --test-dir build-qwen35 -R qwen35_exl3_test --output-on-failure
```

The test (`tests/qwen35_exl3_test.cpp`) is host-only: it declares the architecture on fake containers (a mixed
container whose weights answer exl3i encodings) and checks the refusals: an unknown act value, a shared-input group
given two act modes, a tensor-parallel split of an exl3i weight. It needs no GPU; the device rows are checked by the
exl3i tests.

## Numbers and history

The step-pass measurements (what was fused, the decode step by family) are in rad-exl3-mix under
`docs/plugins/qwen35_exl3/PERF.md`. The entry notes for the V1 / V2 base quant (`QC-ENTRY.md`) are kept there too, for
the record: they describe containers this branch does not serve.
