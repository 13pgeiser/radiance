# Flint on radiance

Recursive Flint (39.8B total / ~2.5B active): a 49-layer decoder with 2 dense layers followed by
47 sigmoid-routed MoE layers. The architecture plugin is `arch/flint`; the containers are built
from the BF16 checkpoint with `rad-convert`.

## Status

- **Q4: correct and fast.** `flint-q4.rad`, 19.72 GiB, fits one card. It decodes at
  161.4 / 154.5 / 136.6 tok/s at 1.3K / 9K / 26K on two cards (TP2), and prefills at
  14,488 / 14,019 / 11,850 tok/s.
- **Q8: correct and device-served.** `flint-q8.rad`, 38.22 GiB. INT8 attention, dense, shared,
  experts and head. The grouped i8 x i8 kernel (`moe_gemm_i8a8`) matches libref on the model's
  real operands. It decodes at 112.5 / 109.8 / 100.4 tok/s and prefills at 8,036 / 8,232 /
  7,621 tok/s at 1.3K / 9K / 26K (TP2).

Both containers beat llama-server at the measured points; see [Measured](#measured).

## Geometry

| | |
|---|---|
| layers | 49: 2 dense, 47 MoE |
| attention | 32 query / 4 KV heads, head_dim 128, QK RMSNorm per head |
| sink | learned per-head `softmax_offset` on every layer (`attn_paged_sink`) |
| position | RoPE on the 35 sliding layers; NoPE on the 14 full layers |
| window | 513 on the sliding layers |
| FFN | dense `n_ff` 6144; MoE 256 experts, top-6, expert width 512, shared 1024, sigmoid routing, `norm_topk_prob` |
| vocab | 150144, untied head |
| KV | two groups: full (14 layers) and window 513 (35 layers) |

The full layers are `0, 1, 5, 9, ..., 45, 48`; the rest are sliding and carry RoPE.

## Containers and recipes

| file | contents | size |
|---|---|---|
| `flint-q4.rad` | U4 attention, I4 experts, INT8 dense/shared/head, BF16 router/norms/embed | 19.72 GiB |
| `flint-q8.rad` | INT8 attention/dense/shared/experts/head | 38.22 GiB |

Recipes: `data/recipes/flint-bf16-q4.recipe` and `data/recipes/flint-bf16-q8.recipe`.

Two non-obvious inputs:

- `data/flint-zero-bias.safetensors`: Flint has no router correction bias. The sigmoid router's
  bias is selection-only, so the converter merges 47 x `[256]` zero tensors under
  `model.layers.N.mlp.expert_bias`.
- `data/flint-chat-template.jinja`: the checkpoint's template contains `\x00`, which the Jinja
  parser rejects. This is the same template without that replace; pass it with `--chat-template`,
  or `/v1/chat/completions` answers 501 for want of a template.

## Convert

```bash
export RADIANCE_HOME=$PWD/build/radiance_home

# Q4
./build/bin/rad-convert "$HOME/models/flint" \
  --add data/flint-zero-bias.safetensors \
  --recipe data/recipes/flint-bf16-q4.recipe \
  --chat-template data/flint-chat-template.jinja \
  --report 20 --gpus 0,1 -o "$HOME/models/rad/flint-q4.rad"

# Q8
./build/bin/rad-convert "$HOME/models/flint" \
  --add data/flint-zero-bias.safetensors \
  --recipe data/recipes/flint-bf16-q8.recipe \
  --chat-template data/flint-chat-template.jinja \
  --report 20 --gpus 0,1 -o "$HOME/models/rad/flint-q8.rad"
```

`--plan-only` is the cheap pre-flight: it runs declare and resolves every op against the loaded
kernels before reading the 75 GiB checkpoint.

## Serve

```bash
# Q4, one card
./build/bin/radiance --model "$HOME/models/rad/flint-q4.rad" \
  --radiance-home build/radiance_home --max-model-len 262144 --port 8090

# Q4, two cards (long context, expert parallel)
./build/bin/radiance --model "$HOME/models/rad/flint-q4.rad" --tp 2 \
  --radiance-home build/radiance_home --max-model-len 262144 --port 8090

# Q4 with an E4M3 KV cache (half the cache memory; the 32K needle still passes)
./build/bin/radiance --model "$HOME/models/rad/flint-q4.rad" \
  --radiance-home build/radiance_home --max-model-len 262144 \
  --kv-cache-dtype fp8 --port 8090

# Q8 needs both cards: 38.22 GiB of weights
./build/bin/radiance --model "$HOME/models/rad/flint-q8.rad" --tp 2 \
  --radiance-home build/radiance_home --max-model-len 131072 --port 8090
```

## Measured

Two R9700s, greedy, warm, prefix cache disabled. Q4 and Q8 both at TP2. The payloads are
1,325 / 8,928 / 26,073 tokens. Tokenizers differ at 26K, so the payload is not the same token
count on both sides.

| context | Q4 prefill | Q4 decode | Q8 prefill | Q8 decode |
|---|---|---|---|---|
| 1.3K | 14,488 | 161.4 | 8,036 | 112.5 |
| 9K | 14,019 | 154.5 | 8,232 | 109.8 |
| 26K | 11,850 | 136.6 | 7,621 | 100.4 |

Reference on the same box, llama-server Q8 (fresh server, `-ngl 999 --jinja`) and Q4 (the
release's GGUF): about 2,364 / 5,359 / ~5,028 tok/s prefill for Q8 at 1.3K / 9K / 26K, ~65-70
tok/s decode, and 2,197 / 5,400 / ~3,290 tok/s prefill for Q4 with 77.7 tok/s decode at 1.3K.
llama.cpp's numbers move with its build and flags; re-measure beside the run being reported.

## Kernels

- **Int8 experts.** `MoeFP8` reads `i8*bf16[1x128]` experts and asks `moe_gemm_q` for dtype
  `i8a8`. `moe_gemm_i8a8` serves a scalar block per sorted row at decode and a WMMA block per
  expert run at prefill. The prefill form stages canonical int8 rows in LDS and issues one
  `v_wmma_i32_16x16x16_iu8` per 128-K step over int8 activations; 256 output columns a block.
  An expert still fed E4M3 takes the hi/lo form: each int8 weight split exactly into `16*hi + lo`
  and two FP8 WMMAs per K step. `RADIANCE_OP_ORACLE=moe_gemm_q` reports `device moe_gemm_i8a8
  agrees` for both the gate_up (`N=1024 K=2048 a_order=token parts=2`) and down
  (`N=2048 K=512 a_order=sorted parts=1`) shapes. The Q4 w4a8 oracle reports the rows past
  `off[n_expert]` as a mismatch (the kernel zeros the dropped tail, the reference computes it);
  every live row agrees, and the first bad offset is `live * N`.
- **Sink attention.** Prefill uses the WMMA path with per-head sinks: the sink seeds the running
  max and one lane's denominator, and `RADIANCE_OP_ORACLE=attn_paged_sink` agrees with libref.
  Decode uses the scalar sink kernel with split-KV.
- **Residual and all-reduce.** `NormQuantFP8` folds the previous block's delta and its two-rank
  all-reduce into the norm (`fuse_ar`), so only the embedding's reduce and the last block's
  remain. Flint also sets `shared_fp32_combine` 0: the gather adds the local routed and shared
  partials and one collective covers both, which is the TP1 arithmetic. The exact cross-rank
  wire is the default. `--tp-wire wht6` is correct too: the plain int8 norm has no 6-bit fused
  form, so its fold travels exact while the E4M3 junctions take the 6-bit payload.
- **NoPE prologue.** The 14 full layers use `qkv_norm_rope_kv_store` with `rotary_dim` 0; the
  kernel copies the normed head through the rotary stage. It is numerically identical to the
  unfused three-op path.

## Correctness

- Needle retrieval at 8K and 32K returns `ZX-417-QQ` exactly, with BF16 and E4M3 KV, including
  after the sink-aware WMMA prefill.
- A `get_weather` tool call parses as `tool_calls` with `{"city":"Paris"}`; reasoning uses
  `<think>...</think>`.
- A 250,696-token prompt completes on two cards. On one card, Q4 at 262K fits with
  `--kv-cache-dtype fp8`: 19.37 GiB of weights plus an 11.45 GiB cache.

## Known limitations

- **Decode attention.** The scalar sink kernel is the short-context ceiling: ~184 us for a
  513-window layer at 1.3K, against ~15 us of KV traffic. A flash-decoding decode form is the
  follow-up.
- **E4M3 KV scales.** Flint ships no per-tensor KV scales, so the E4M3 cache uses 1.0 and rounds
  directly. It passes the retrieval checks, but a calibrated scale would be safer for extreme
  activations.
- **No draft head.** Flint has no MTP head. Prompt-lookup speculation is available at serve time
  and is workload-dependent.
