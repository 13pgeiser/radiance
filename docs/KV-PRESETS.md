# KV presets for Qwen3.8-Flash-Next

The four recipes in `data/kv-recipes/` are ready-made answers from `rad-autoquant` for
Qwen3.8-Flash-Next served at `--tp 2` on two R9700s. They trade mean KL for KV memory. The two
presets with V prediction (`near-lossless`, `compact`) need a calibration file you make once (below). The layouts
themselves are [GUIDE.md §4.4](GUIDE.md); the flags are [TOOLS.md](TOOLS.md).

| preset | use | bits/element | KiB/token (fp8 6.75, bf16 12.75) | mean KL | above floor | ΔNLL | top-1 | MTP acceptance |
|---|---|--:|--:|--:|--:|--:|--:|--:|
| `qwen3.8-flash-next-near-lossless.kvrecipe` | default: within a quarter of the noise floor | 12.25 | **9.56** (+42%) | **0.0065** | n/m | +0.0004 | **97.25%** | **0.636** |
| `qwen3.8-flash-next-fp8-equivalent.kvrecipe` | fp8 quality, 22% less memory | 6.78 | 5.28 (−22%) | 0.0257 | +0.0019 | −0.0016 | 94.57% | 0.626 |
| `qwen3.8-flash-next-floor-0.005.kvrecipe` | within the noise floor + 0.005 | 6.13 | 4.79 (−29%) | 0.0281 | +0.0061 | +0.0022 | 94.10% | 0.626 |
| `qwen3.8-flash-next-compact.kvrecipe` | memory is tight | 4.75 | **3.76** (−44%) | 0.0335 | +0.0099 | +0.0008 | 93.53% | 0.581 |

The noise floor is the KL of recomputing the unquantised model in another order (0.0243 here), the
scale a recipe's KL is read against, not a bound. "above floor" is the paired per-position KL above
it at prefill chunk 64. Numbers are Qwen3.8-Flash-Next at `--tp 2` against a bf16-cache run of the
same model (long corpus, 16 380 scored positions); MTP acceptance is 16 tasks, 3 drafts a step. `near-lossless` has no chunk-64 run.

## Serving

```
# near-lossless (no int8 block keys; needs the vmean and vpred files below)
radiance --model M.rad --tp 2 --kv-cache-dtype fp8 \
    --kv-recipe data/kv-recipes/qwen3.8-flash-next-near-lossless.kvrecipe --qsa-bkey-split on

# fp8-equivalent and floor 0.005 (need the vmean file)
radiance --model M.rad --tp 2 --kv-cache-dtype fp8 \
    --kv-recipe data/kv-recipes/qwen3.8-flash-next-fp8-equivalent.kvrecipe \
    --qsa-bkey-dtype i8 --qsa-bkey-split on
radiance --model M.rad --tp 2 --kv-cache-dtype fp8 \
    --kv-recipe data/kv-recipes/qwen3.8-flash-next-floor-0.005.kvrecipe \
    --qsa-bkey-dtype i8 --qsa-bkey-split on

# compact (needs the vmean and vpred files, and the f16 recurrent state)
radiance --model M.rad --tp 2 --kv-cache-dtype fp8 \
    --kv-recipe data/kv-recipes/qwen3.8-flash-next-compact.kvrecipe \
    --qsa-bkey-dtype i8 --state-cache-dtype f16 --qsa-bkey-split on
```

The recipes name their calibration files beside themselves, so copying a preset means copying its
`.kv_vmean.txt` (and, for the two that need it, the `.kv_vpred.txt` you make) next to it.

## They are calibrated for this model only

A recipe names a layout per attention layer; the layouts and the two calibration files are fitted
to Qwen3.8-Flash-Next's trunk. The vmean and vpred files are refused at startup if their head_dim or
KV-head count is not the model's, and a layer the recipe names that the architecture does not have
is refused by name — but a recipe from one model served on another is still the wrong recipe. For a
different model, run rad-autoquant ("Making a recipe with rad-autoquant" below).

## Making the calibration files

The V mean file ships (`data/kv-recipes/qwen3.8-flash-next.kv_vmean.txt`); the K-to-V map file does
not, because it is 22 MiB, so make it once. Both come from one engine run over a long, in-domain
corpus (a JSONL of `{"prompt": ...}`, hundreds of thousands of tokens, the same kind the KL mode
scores) with a bf16 cache, on documents the KL or conversion does not then use:

```
# the V means: DIR/kv_vmean.txt (ships here; Qwen3.8-Flash-Next at --tp 2)
radiance --model M.rad --tp 2 --max-num-seqs 2 --max-model-len 36864 \
    --kv-cache-dtype bf16 --calib-corpus LONG.jsonl --calib-dir DIR

# the K-to-V maps: DIR/kv_vpred.txt (opt-in: the sums cost head_dim^2 a token and head)
RADIANCE_CALIB_VPRED=1 radiance --model M.rad --tp 2 --max-num-seqs 2 --max-model-len 36864 \
    --kv-cache-dtype bf16 --calib-corpus LONG.jsonl --calib-dir DIR
```

The formats are in [GUIDE.md §4.4](GUIDE.md) and [TOOLS.md](TOOLS.md) ("the calibration mode"). Move
`DIR/kv_vmean.txt` and `DIR/kv_vpred.txt` to
`data/kv-recipes/qwen3.8-flash-next.kv_vmean.txt` and
`data/kv-recipes/qwen3.8-flash-next.kv_vpred.txt`. A copy made this way is only yours if the corpus
is the one below; compare it against the sha256s:

| file | sha256 |
|---|---|
| `qwen3.8-flash-next.kv_vmean.txt` | `2896320f63d0324574418befc9f833cd1ca7430d1ff5d9ed1369287b109b2c4e` |
| `qwen3.8-flash-next.kv_vpred.txt` | `bad7832247283dee8c99720d881f27741a1c089a8b87b1cb7fd4669bcb0144fe` |

## The MTP drafter

The MTP head is not a recipe layer: it shares the last attention layer's cache, its layout, its
rotation and its vmean/vpred maps. On Flash-Next that is layer 47, so give it at least six bits or
bf16 — the `near-lossless` preset keeps it bf16. With layer 47 in `k4h_v2h` the drafter's acceptance
fell from 0.63 to 0.41, losing the speculation gain without moving the trunk's KL.

## Making a recipe with rad-autoquant

`rad-autoquant` measures uniform layouts and per-layer narrowing against a bf16 reference and
answers the fewest bits within a limit. It needs a bf16 KL reference (`radiance --kld-record`), the
model's attention layer list, and the calibration files:

```
rad-autoquant --kld-ref REF-bf16 --layers 3,7,11,15,19,23,27,31,35,39,43,47 \
    --max-kl 0.0262 --vmean DIR/kv_vmean.txt --vpred DIR/kv_vpred.txt \
    --reuse --work WORK -o out.kvrecipe \
    -- --model M.rad --tp 2 --max-num-seqs 2 --max-model-len 36864
```

`--max-kl N` keeps the mean KL under N; `--max-dkl N` keeps it under the noise floor + N (the two
limits the compact presets come from). Its flags and the KL mode are in [TOOLS.md](TOOLS.md).
