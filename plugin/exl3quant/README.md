# exl3quant -- the `exl3` quantiser plugin (radiance 1.12.0, plugin ABI 27)

The quantiser the `qwen35_exl3` architecture's recipes call. It does not quantise: it IMPORTS.
An EXL3 weight's trellis is the checkpoint's own -- made by exllamav3's CUDA converter and
published (turboderp's Qwen3.8-27B size ladder, one branch per size point) -- and this plugin
reads it from `src=DIR` into the canonical EXL3 encoding (`../exl3import/include/exl3_encoding.h`),
bit for bit. What it adds over the source is the container: the name map, the per-weight K,
the planes, the stacked gate_up's suh.1, and the decode hook the oracle (and rad-kbench) uses.

## options

| option     | meaning |
|------------|---------|
| `src`      | the EXL3 checkpoint directory (exllamav3's layout: `config.json` with `quantization_config.quant_method` `exl3`, `model.safetensors` or its index). Required. |
| `bits`     | K, 1..8. Every imported trellis must be K (its last dimension 16*K). **Absent, K is the source's, per weight** -- the size ladder: one recipe serves every point, each weight at its own K. |
| `codebook` | `mul1` (default), `mcg`, `3inst`. A projection's codebook is its marker file (`.mul1` / `.mcg` / neither) and must agree. |

## the second quantiser, `exl3i` (EXL3-V3)

`rad_quant_at(1)` imports our quantizer's levels (rad-exl3-mix `quantize/ourq.py`: any rate in 1/8 steps, sub-1
included) into the `exl3i` encoding (`../exl3import/include/exl3i_encoding.h`), same names as above:
`blk.*.ffn_down.weight exl3i src=$LEVEL codebook=mul1i4 [rate=2]`. The rate is the trellis' own (`rate=` checks it).
`codebook` is required -- `mul1`, `mul1i8` (int8-rounded) or `mul1i4` (the i4 ladder's int4 grid): all three leave
the same `.mul1` marker, so the trellis cannot say. When the level has ourq's `stamp.json`, its last run's
`args.codebook` must agree (`mul1` = mul1, `i8` = mul1i8, `i4` = mul1i4; any other, e.g. `i8c`, has no exl3i codebook
and is refused with `RAD_E_DTYPE`).

## which names

The `qwen35_exl3` architecture's (this tree) container names, mapped to the checkpoint's:

| container | source |
|-----------|--------|
| `blk.<L>.attn_qg.weight` | `self_attn.q_proj` (query and gate, one tensor) |
| `blk.<L>.attn_k.weight` / `attn_v` / `attn_output` | `self_attn.k_proj` / `v_proj` / `o_proj` |
| `blk.<L>.ffn_gate.weight` / `ffn_up` / `ffn_down` | `mlp.gate_proj` / `up_proj` / `down_proj` |
| `blk.<L>.ssm_qkv.weight` / `ssm_z` / `ssm_out` | `linear_attn.in_proj_qkv` / `in_proj_z` / `out_proj` |
| `blk.<L>.ssm_ab.weight` | `linear_attn.in_proj_ab`: the GDN's a \| b \| padding to 128 rows as one trellis (the quantizer's fused key; `qwen35_exl3` serves it in the qkv / z group, #178-02) |
| `output.weight` | `lm_head` (the embed fallback stays plain) |

`blk.<L>.ssm_in.weight` is REFUSED by name: this model's fused q\|k\|v\|a\|b is 10416 rows, not
in 128s, so the architecture serves `ssm_qkv` (exl3) beside plain bf16 `ssm_a` / `ssm_b` -- the
GDN ops' separate optional gate and beta operands. A layer may hold its a / b as one trellis instead (`ssm_ab`,
recipe `blk.*.ssm_ab.weight exl3i src=$AB codebook=mul1i8 rate=4`): rows a, b, then a's first rows again up to 128
(#178-02). The MoE forms (`ffn_*_exps`) are kept for the `qwen4exp` architecture. A name that maps to nothing declines with `RAD_E_UNSUPPORTED` and the
next recipe rule decides it.

## what it checks, and what it refuses

The import is exact, and everything that is not an EXL3 projection is said so: a half-integer K
(exllamav3 1.5.2's 16*K+8 windows, `RAD_E_UNSUPPORTED`), a K outside 1..8, a codebook the marker
does not name, a `.bias` any projection carries, a trellis whose tile count is not the weight's,
a `bits=` that disagrees with the source, a stacked weight whose two halves are not one K.
Decode (the oracle path) is the canonical decoder's, `exl3_decode_rows`.

## build

```
cmake -S plugin/exl3quant -B build -G Ninja -DCMAKE_PREFIX_PATH=/path/to/radiance-1.12.0
cmake --build build -j4 && ctest --test-dir build --output-on-failure
```

The test is self-contained: it builds a three-layer EXL3 export in a temp directory (a K per
tensor, 1/2/3/4/5/8, one 3inst tensor, one `.bias` defect) and drives the plugin through its
ABI the way rad-convert does -- `encoding` / `row_block` / `quantize` / `decode` -- holding it to
the exact import (the codes plane is the source trellis through the layout, suh/svh verbatim,
the decode equal to the substrate's on the same planes) and to every refusal's status and words.

`exl3_decode.c`'s orderings are bit-exact: the build compiles it (and the test links it) with
`-ffp-contract=off`, or an FMA that fused a multiply into a Hadamard sum would move the oracle
off exllamav3's own decode.
