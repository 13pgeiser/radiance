# GGUF block-quant family

`libr4d` serves llama.cpp's GGUF block encodings natively, through `gemm_nt_ggml`, `moe_gemm_ggml`,
`logits_gemm_ggml` and `embed_lookup_ggml`. The weight is stored in the type's native blocks; the
float logical form is also accepted. The layout hooks are host code (`r4d_moe_ggml_layout.cpp`,
built with `R4D_HAVE_GGML`); the kernels are device code (`r4d_moe_ggml.hip`).

## Types this build serves

These are the types the engine's own table (`r4d_moe_ggml.hip`) advertises. `--ggtypes` prints them;
it never guesses from a row description.

| type | values/block | bytes/block | shared table bytes | 32-value units | row family | roles |
|---|---|---|---|---|---|---|
| `q8_0` | 32 | 34 | 0 | 1 | qk32 | gate_up + down |
| `q5_K` | 256 | 176 | 0 | 8 | qk256 | gate_up + down |
| `q6_K` | 256 | 210 | 0 | 8 | qk256 | gate_up + down |
| `iq4_nl` | 32 | 18 | 64 | 1 | qk32 | gate_up + down |
| `iq2_xxs` | 256 | 66 | 2048 | 8 | qk256 | gate_up + down |
| `iq1_s` | 256 | 50 | 16384 | 8 | qk256 | gate_up + down |
| `iq3_xxs` | 256 | 98 | 1024 | 8 | qk256 | gate_up + down |

The 32-value types form the qk32 rows; the 256-value types form the qk256 rows. The family's row
names are:

- qk32: `gemm_nt_ggml_qk32_gemv`, `gemm_nt_ggml_qk32_tiled`, `moe_gemm_ggml_qk32_gemv`,
  `moe_gemm_ggml_qk32_tiled`, `logits_gemm_ggml_qk32_gemv`, `logits_gemm_ggml_qk32_tiled`,
  `embed_lookup_ggml_qk32`
- qk256: the same names with `qk256` in place of `qk32`.

`_gemv` is the weight-streaming decode band (M <= 16, or M tokens for the grouped GEMM);
`_tiled` serves any M. The decode band's multi-row `md`/`mdd` forms are internal paths, not
registered rows; they do not appear in `docs/KERNELS.md`'s row list.

## Role support and mixed formats

The MoE block resolves its two expert projections separately: `MoeFP8::fmt[0]` is gate_up and
`MoeFP8::fmt[1]` is down (`arch/common/rad_block_moe_fp8.h`), with the GGUF type names in
`ggml_ty[2]`. A layer can therefore use a different type on each projection, for example gate_up
`iq2_xxs` and down `iq3_xxs`; each projection's `moe_gemm_ggml` call carries its own `type`. The
GPU matrix must cover this mixed-role case before it is claimed as served.

## The capability report

```sh
ROCR_VISIBLE_DEVICES= build/bin/r4d_selftest build/radiance_home/kernels/libr4d.so --ggtypes
```

The report prints name, block values, block bytes, shared-table bytes, the number of 32-value
units in a block, the roles and the row family. It also checks every family row exists and that
the row's `type` constraint contains the type. A missing row or type is a nonzero exit, so a
registry/row mismatch cannot pass silently. The command opens no device.

## Converter recipe

The `ggml` quantiser writes llama.cpp's native blocks. The engine serves the seven types above;
other `ggml` types in the converter are not served by this build. A per-role recipe uses the
checkpoint's logical expert names:

```
# PATTERN                          QUANTISER  OPTIONS
blk.*.ffn_gate_up_exps.*.weight    ggml       type=iq2_xxs
blk.*.ffn_down_exps.*.weight       ggml       type=iq3_xxs
```

`iq2_xxs` and `iq1_s` need `--imatrix`; `iq3_xxs` uses it when supplied. A ready template is
`data/recipes/deepseek41-ggml.recipe`; the checkpoint's other tensors keep their own encoding, so
add rules (or reuse an existing recipe) for them. Pass the checkpoint and the imatrix to
`rad-convert`:

```sh
rad-convert SRC -o out.rad --recipe ggml.recipe --imatrix imatrix.dat
```

Per-layer mixing and extending an existing container use the converter's normal reuse path:
`--reuse old.rad` copies the weights whose encoding and options did not change; `--in-place
--replace GLOB` rewrites the matching weights past the container's end. A recipe with a rule for
one layer's experts and no rule for the others keeps the trunk the old container holds while
changing that layer's experts. Per-role rules (`ffn_gate_up_exps` vs `ffn_down_exps`) are separate
weights and can use different `type=` values.

## Adding a block type

1. Add the type to the engine table in `r4d_moe_ggml.hip` (name, enum, block values/bytes, table
   bytes, 32-value units, row family, roles).
2. Add its decode/layout specialisation (`Gg<T>`) and, where the WMMA path serves it, `Wq<T>`.
3. Add its row constraints in `r4d_moe_ggml.inc` and a `gg_blocks_test` case with the host
   double oracle; the GPU matrix adds the per-shape case.
4. Add the converter's native packing and a recipe example; then `--ggtypes` must show it with
   every advertised row.

`--ggtypes` is the gate: a type in the table but absent from a row's `type` constraint, or a row
that does not exist, fails the report.
