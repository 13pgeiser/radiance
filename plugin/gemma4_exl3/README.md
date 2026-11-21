# gemma4_exl3 -- Gemma 4 dense with EXL3-V3 trunk linears

One codebook for the exl3i weights: **mad**.

The radiance architecture plugin for the dense models of the Gemma 4 family (31B, 12B) whose trunk
linears are EXL3-V3 trellis weights (plugin `exl3i`). Radiance 2.2.0, plugin ABI 43. It declares
the model's graph and does not run kernels itself: a container's EXL3-V3 trunk linear is the
`exl3i_dense` op through `plugin/qwen35_exl3/exl3_dense_op.h`, and everything else is
`gemma4_bf16`'s path. It registers as `(gemma4, exl3)`; a checkpoint with experts
(Gemma 4 26B-A4B) is refused by its expert count. `rad-convert` packs a Gemma 4 checkpoint into the
container the way `plugin/exl3quant/README.md`'s Gemma 4 rows map its names (`self_attn.q_proj`,
`self_attn.o_proj`).

## What it serves

- **The trunk linears**: each EXL3-V3 weight serves through `exl3i_dense` at the rate its container
  carries (any rate in 1/8 steps), codebook mad (the one codebook), and the activation mode of its
  `exl3.act.<weight>` key (f16, a8t, a8g<N>); `exl3_dense_op.h` checks each weight's encoding and
  picks its mode, and a mode no kernel serves fails the load by name. A weight the container holds
  plain serves the stock path: a mixed container (exl3i in some layers, bf16 in the rest) declares
  and serves.
- **The junctions**: the residual junctions stay, writing beside their int8 pair the bf16 norm row
  the EXL3 linears read (`into.in`). The pair is one scratch, `junction.q8` / `junction.s8`, shared
  by every EXL3 junction: its codes are written and never read, so the fused junction costs a row of
  bytes a token against the unfused chain's five dispatches between two blocks. The prefill
  overlap's slices write the bf16 row too: at tensor parallelism above 1, a slice without it would
  serve a stale row.
- **Tensor parallelism 2 and 4**: q, k, v and `ffn_gate_up` split their rows, `attn_o` and
  `ffn_down` their columns, as in `gemma4_bf16`, each plane declared at the rank's extents. A KV
  head replicated on every rank (Gemma 4 12B's one global KV head) serves whole on every rank; rows
  that are not an even share are refused at declare, by name.
- **The stock rest**: the vision tower, the E2B/E4B audio encoder, the 12B's embedders and the
  three drafters (the assistant head, DFlash, DFlash2) are `gemma4_bf16`'s, unchanged and bf16; a
  step's decode rows chain as there, the EXL3 linears keeping the barrier (plugin/exl3i has no
  chained forms).
- **Multi-instance**: `RAD_ARCH_MULTI_INSTANCE`, as `gemma4_bf16`: every per-instance state is
  indexed by slot, so two engines in one process serve their own.

## The copy

`gemma4_exl3.cpp` is a copy of `arch/gemma4_bf16/gemma4_bf16.cpp` (its content at ddcb9c69,
"radiance 2.0.0", unchanged since). A plugin compiles against the installed `abi/` headers alone
and cannot include the engine's sources: the copy is the one way the trunk serves EXL3. The file's
header names the location; the difference against the stock file is the G4Linear branch, the
junction path and the registration --

```
diff -u arch/gemma4_bf16/gemma4_bf16.cpp plugin/gemma4_exl3/gemma4_exl3.cpp
```

is the porting surface: a fix that lands in the stock file is ported here (the diff then shows it
beside the hunks this branch owns), and nothing else of the copy should differ from the stock
file.

## Build and test

```
cmake -S plugin/gemma4_exl3 -B build-gemma4-exl3 -G Ninja -DCMAKE_PREFIX_PATH=<radiance 2.2.0 install>
cmake --build build-gemma4-exl3 -j
ctest --test-dir build-gemma4-exl3 -R gemma4_exl3_test --output-on-failure
```

The test (`tests/gemma4_exl3_test.cpp`) is host-only: it declares the architecture on fake
containers -- an EXL3-V3 container, where the fakes of `tests/arch_fakes.h` answer exl3i encodings
for the weights the container carries -- and checks the declared graph without a card: every trunk
linear an `exl3i_dense` op fed by the junctions, each rank's shares at tp 2 and 4, a KV head no
rank can hold refused, the 12B's whole global KV head, the overlap slices' bf16 row, the act modes,
the step order, a mixed container, and two engines in one process on their own slots.
