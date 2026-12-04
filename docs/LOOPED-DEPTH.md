# Looped depth for DeepSeek-V4.1-Flash

Looped (recurrent) depth runs a band of middle layers twice a token, the second time through a small trained adapter, and reads out through the last layers as usual. The base weights stay as they are; the adapter is a weight sidecar of about 67 MB. Off by default: with `RADIANCE_DS41_LOOP_DEPTH` unset (or 1) the plugin declares and issues the stock program, op for op.

Why: to get the intelligence of DeepSeek's official FP4 weights from a 2-bit container. That release is the model's full precision: DeepSeek publishes no higher-precision version (its routed experts, most of the model, are FP4). On three 32 GB cards with 256 GB of RAM, an IQ2_XXS container (277 GB) fits and a 4-bit one (435 GB as IQ4_NL) does not. The loop costs the 67 MB sidecar and some speed, not memory for bigger weights.

The technique and the adapter come from the adapter's release, not from this port; its authors ran it on vLLM.

Sources (read as data, math reimplemented here, nothing copied):
- The reference vLLM plugin `jasontitus/mlx-stq-trainer/vllm_loop` (DESIGN.md, `dsv41_loop/math_ops.py`, `plugin.py`).
- The adapter `sliderforthewin/Looped-DeepSeek-V4.1-Flash` (MIT). Its root is the R5-A step-300 checkpoint; `checkpoints/r5a-000250` is its authors' pick for 1.75-bit weights with LoopCD. They report LiveCodeBench v6 (33 problems, 32K cap) stock 25 of 33 against looped 28 of 33 on the official FP4 weights, in 27% fewer tokens.

The Qwen3.8-Flash-Next port reuses the Entry prep op, the LoRA kernels and MoeQ's shared-expert hook: [LOOPED-QWEN4EXP.md](LOOPED-QWEN4EXP.md).

## 1. What runs, per token

```
L0..L23   prelude, once, stock                       -> anchor h_a = h0 [T, 4*5120] bf16, anchor pre = pre_f [T,4] f32
pass 0:   L24..L35 stock, input h_a, pre = anchor pre -> s0 (h0 after L35's post_f), s_pre0 (pre_f)
pass 1:   x1 = Entry_p1(h_a, s0)
          L24..L35 with core LoRA, own window cache,
          input x1, pre = anchor pre                 -> s1, s_pre1
LoopCD:   c = LoopCD(s1, ref = s0, omega)             (skipped when omega == 0)
L36..L39  coda, once, coda LoRA on (T>1), input c, pre = s_pre1
final norm, logits
```
T = loop depth. The adapter was trained for three passes, with entries for p1 and p2; only T = 1 and T = 2 are supported, and T ≥ 3 is refused at load (a third pass would need one more window group and an Entry reading the previous pass's output, not the anchor's first pass). T = 1 is the stock model.

## 2. Exact math (fp32 inside, round once to bf16 at the end)

rms(x) = sqrt(mean(x², last dim) + 1e-6), per (token, stream), D = 5120.

**Entry_p** (per hc stream, a = anchor, s = previous pass output):
```
na = a/rms(a);  ns = s/rms(s)
s_hat = ns * (rms(a) / rms(ns))
delta = concat[ns, na] (10240) @ A_p [10240,128] @ B_p [128,5120]
out   = a + tanh(gs_p) * (s_hat - a) + gm_p * delta          gs,gm: [4,5120]
```
If gs == gm == 0 everywhere, out = a bit for bit. Pass slot = min(p, passes-1). (`delta_rms_match` is false for R5-A.)

**LoopCD** (per token, stream): `pushed = s + ω(s - ref);  out = pushed * rms(s)/rms(pushed)`; ref = the previous pass (`prev`, default) or pass 0 (`first`). ω = 0 is the identity. The adapter's authors use ω = 0.3 to rescue a 1.75-bit quant.

**LoRA** (rank 16, scale alpha/r = 2.0, A [in,16], B [16,out], fp32 in the adapter): `y += (2.0 * ((x_f32 @ A) @ B)).to(bf16)`. Core layers 24-35: active on passes ≥ 1 only. Coda layers 36-39: active iff T > 1. Eight sites per layer:

| Site | Radiance op / tensor | x (LoRA input) | add delta to | TP |
|---|---|---|---|---|
| wq_a | `blk.L.attn_q_a` [1280,5120] | xn | qr, before q norm | replicated |
| wkv | `blk.L.attn_kv` [512,5120] | xn | kv, before kv norm | replicated |
| wq_b | `blk.L.attn_q_b` [32768,1280] SHARD_ROW | qrn (bf16) | q, before rope_rows | B sliced by the rank's head rows |
| wo_a g0..7 | 8 GEMMs `attn_output_a.g{j}` [1024,4096] | bcol(m.o, j*4096) after inverse rope | bcol(m.oa, j*1024) | per group; groups follow attention ranks |
| wo_b | `attn_output_b` [5120,8192] SHARD_COL | m.oa (local cols) | attn_out **before** ar_attn | A sliced by the rank's input cols; no extra all-reduce |
| shexp w1, w3 | fused `ffn_gate_up_shexp` [2*2304,5120] SHARD_ROW | act.x | sgu halves, before SwiGLU | B sliced to the rank's width split (256-blocks, uneven at TP4) |
| shexp w2 | `ffn_down_shexp` [5120,2304] COL | sff (local) | sout, before the MoE all-reduce | A sliced like the base weight |

The wo_a site reads the input the base GEMM sees, after `rope_rows_roundtrip`'s fp8_e4m3 roundtrip; the reference vLLM plugin feeds it the bf16 value. The adapter was trained with fp8/fp4 activation roundtrips (adapter_config), so the post-roundtrip input is the closer match.

Rounding differs from the reference in two places: the LoRA factors are stored as bf16 (the reference keeps fp32), and `lora_expand` adds scale·(t·B^T) to y in f32 and rounds once, one rounding fewer than the reference's `y + bf16(delta)`.

## 3. How it maps onto Radiance

`arch/deepseek41/deepseek41.cpp`, "looped depth" (`Loop`, `read_loop`, `loop_adapter_declare`), and `arch/deepseek41/ds41_loop_adapter.h`.

**Caches.** Layers 21-39 only write their own 128-token window slot (`kv_window`, one group). They read layer 20's compressed and index caches and the transient `m.score`/`m.sel`; layer 20 is never re-run, so those stay valid. The core declares a second window group of the same geometry (window 128 + max_spec, bf16), bound to layers 24..35 next to the first; pass 1 issues `kv_st` and `attn` against it. Each extra group gets a never-issued `kv_store` declared after it to fix its block size. Extra memory ≈ 12 layers × 133 × 512 × 2 B ≈ 1.6 MB a sequence. The core may not contain a kv source (a pass would store compressed entries and advance the compressor ring again) and, if it contains an index source, every sparse core layer must read a top-k selected inside the core; L24 is an index source, so no top-k save and restore is needed.

**mHC boundaries.** The 4-stream state between layers is h0, the pending pre is pre_f. Stock fuses L23's post with L24's collapse+norm (`pcn_a` / `ar_pcn_a`), and L35's with L36's. With depth 2, L24 and L36 declare the plain `cn_a` collapse+norm, so L23 and L35 end in a plain `post_f` and each pass can enter L24 from an explicit h0 + pre. `anchor_h` (h0) and `anchor_pre` (pre_f) are copied after L23 and loaded back before each pass; `s0`, pass 0's output, is kept for Entry and LoopCD. The anchor copies are declared right after L23 (saves) and after the last layer (loads), so declaration-order liveness keeps the anchor live across the core and coda.

**TP all-reduce at the boundaries.** At world 4 a layer's MoE skips its own all-reduce when the next layer declares the fused `ar_pcn_a`, which does it instead. Unfusing L23→L24 and L35→L36 leaves `ar_out` false on L23 and L35, so they (in every pass) keep their own MoE all-reduce of the routed and shared expert output before the plain `post_f`, as the stock last layer does (deepseek41_test `ds41_loop_boundary_layers_keep_their_moe_all_reduce_at_tp4`). TP2 and TP3 reduce per layer anyway; `ar_attn` is unchanged.

**Layer loop.** `step()` runs the prelude, the core once a pass, then the coda, with per-pass flags (window group, LoRA on or off). Decode recording records the new sequence as it does any other.

**Entry and LoopCD: three new ops**, each a libref row (`ref_mhc.cpp`), a libavx host row (`avx_glm.cpp`, libref's loops, which avx_check's coverage rule requires) and a libr4d gfx12 row (`r4d_ds41_loop.hip`, constraints in `r4d_ds41_elem.inc`); [OPS.md](OPS.md) has the rows. A row is one (token t, stream j), r = t·hc + j; `a`, `s`, `ref`, `out` are [M, hc·n] bf16 (stream j = columns [j·n, (j+1)·n)), the per-row operands [M·hc, …]. Pass `n` 5120, `hc` 4, `eps` 1e-6, `dtype` bf16.
- `ds41_loop_entry_prep` params `M`(range) `n` `hc` `eps`:f64 `dtype`; operands `a`, `s` → `pair` [M·hc, 2n] bf16 (= [ns ‖ na], the GEMM input), `stats` [M·hc, 3] f32 (= rms(a), rms(s), rms(ns), ns in f32).
- `ds41_loop_entry_mix` params `M`(range) `n` `hc` `dtype`; operands `a`, `s`, `delta` [M·hc, n] bf16 (= pair @ A_p @ B_p), `tanh_gs` (weight, f32 [hc, n], tanh already applied), `gm` (weight, f32 [hc, n]), `stats` (prep's) → `out` [M, hc·n] bf16; `out` may alias `a`. Where tanh_gs·(s_hat − a) + gm·delta is 0 the op stores a's bits, so zero gates give a bit for bit (−0 included).
- `ds41_loop_cd` params `M`(range) `n` `hc` `eps`:f64 `omega`:f64 `dtype`; operands `s`, `ref` → `out`; `out` may alias `s`; ω = 0 is a copy (bit for bit).

Entry_p1's two rank-128 matmuls are `lora_shrink_w` / `fill` / `lora_expand_w` over T·hc rows. They and `save_s0` are declared after L23, where pass 1 issues them, so their scratch shares no bytes with anything live across that point.

**LoRA.** The core runtime LoRA (`core/lora`) does not fit: it attaches only to gemm_nt / gemm_nt_q (not gemm_nt_ggml, which GGUF-type containers use), and it is chosen per request, not per pass. The plugin issues its own LoRA behind each target GEMM instead, on two new ops, `lora_shrink_w` / `lora_expand_w`: the kernels of `lora_shrink` / `lora_expand` with A and B as weight operands, since the builder checks weight operands against the schema's roles. Each site is one `lora_shrink_w` (S = 1) into a shared f32 `loop_lora_t` [T, 16], then one `lora_expand_w` adding scale·t·B^T into the GEMM's output, with an all-zero i32 slot row (`iota` step 0) and a constant 2.0 scale row (`fill`) set once a step. Both ops take the 2-D weight as the dense S = 1 pool (libref `pool3`, libr4d rank-3-or-dense).
- Attention sites (deepseek41.cpp): `wq_a` (xn→qr), `wkv` (xn→kv), `wq_b` (qrn→q, B row-split like `attn_q_b`), each of the rank's `wo_a` groups (o→oa) and `wo_b` (oa→attn_out, A column-split like `attn_output_b`, so the rank's partial sum is reduced by the existing `ar_attn`).
- Shared-expert sites: an optional hook in `MoeQ` (`arch/common/rad_block_moe_q.h`, `MoeQ::SharedLora sh_lora`, comment above the struct), shared with other architectures. `a1 == 0` (the default) leaves the block as it was: the qwen4exp and qwen35moe pinned hashes are unchanged, and deepseek41's graph and issue hashes are equal before and after at TP1/3/4. Declared, w1/w3 read `act.x` and land on the gate / up column halves of `sgu` right after the shared gate_up; w2 reads `sff.x` and lands on `sout` right after the shared down, before the gather and every all-reduce (per-rank partials, summed by the existing one). `mutable bool sh_lora_on` gates the issues, so the caller flips it between the two runs of a looped layer's MoE. The hook needs the external-input form and `Wire::sff.x` (then always written); the IQR gated fold is not used with it.

### Adapter weights

The adapter is a small `.rad` served next to the base container with `weight-sidecar:`. The plugin declares the loop tensors by name like any weight, so the loader reads them from the sidecar and RAD_SHARD_ROW/COL spans cut each rank's slice. Two changes outside the plugin make that work:
- `rad-sidecar --add FILE.safetensors` writes every tensor of FILE as stored under its own name (plain bf16/f16/f32, a name the base does not hold; layer N for `blk.N.`) and records `sidecar.added_entries` ([TOOLS.md](TOOLS.md)).
- `Engine::open_weight_sidecar` serves entries the base lacks as additions, and a sidecar that replaces nothing is not bound to the base's byte size (the arch must still match).

So one adapter file serves every DeepSeek-V4.1 container, whatever its quant, and the zeroed adapter is a second small file rather than a second container. Rewriting the base container's tables with `rad-convert --reuse C --in-place` would need one base per adapter variant and the full release checkpoint as input; plugins see weights only through the name map, so they cannot read safetensors themselves.

Produce it (the base container is only read, for its arch and to refuse a name clash; any deepseek41 `.rad` works):
```
python3 tools/ds41_loop_adapter.py <adapter dir> -o ds41-loop.safetensors            # or <adapter dir>/checkpoints/r5a-000250
python3 tools/ds41_loop_adapter.py <adapter dir> --zero -o ds41-loop-zero.safetensors
rad-sidecar <deepseek41.rad> -o ds41-loop.rad --add ds41-loop.safetensors
rad-sidecar <deepseek41.rad> -o ds41-loop-zero.rad --add ds41-loop-zero.safetensors
```

The contract (`tools/ds41_loop_adapter.py` writes, `arch/deepseek41/ds41_loop_adapter.h` declares; `deepseek41::loop_adapter_declare` fills `Model::loop_w`, a `LoopWeights`: `layer[L].site[kLoopWqA|kLoopWkv|kLoopWqB|kLoopWoB|kLoopShW1|kLoopShW2|kLoopShW3]` and `layer[L].wo_a[j]` (this rank's group `ar*gr + j`) as `LoopLora{a, b}` rad_weight handles, plus `entry_a/entry_b/entry_tanh_gs/entry_gm`), for L in 24..39, stored unsharded:

| Name | Stored | Source | Declared slice (TP) |
|---|---|---|---|
| `blk.L.loop.<s>.lora_a` | A^T [16, in] bf16 | `...<s>.lora_a` [in,16] f32, transposed, rounded once (RNE) | wo_b, shexp_w2: SHARD_COL span like `attn_output_b` / `ffn_down_shexp`; else replicated |
| `blk.L.loop.<s>.lora_b` | B^T [out, 16] bf16 | `...<s>.lora_b` [16,out] f32 | wq_b: rows `[ar*HD, (ar+1)*HD)` like `attn_q_b`; shexp_w1/w3: rows `[sh_lo, sh_hi)` (even split, or 512/256/... blocks); else replicated |
| `blk.L.loop.wo_a.g<i>.lora_{a,b}` | [16,4096] / [1024,16] | i = the model's group | each rank declares its own groups `ar*gr .. ar*gr+gr-1` |
| `loop.entry.p1.a` / `.b` | A^T [128, 10240] / B^T [5120, 128] bf16 | `entry.p1.a/b` | replicated |
| `loop.entry.p1.tanh_gs` / `.gm` | [4, 5120] f32 | tanh(`entry.p1.gs`), `entry.p1.gm` | replicated |

Sites s: wq_a, wkv, wq_b, wo_b (from `blocks.L.attn.linears.*`), shexp_w1/w2/w3 (from `blocks.L.ffn.shared_experts.w1/w2/w3`). The LoRA scale 2.0 is not folded in (`kLoopLoraScale`, applied in the graph as lora_expand_w's scale). An attention-zero rank declares no attention site; a rank with no shared width no shexp site. Only pass slot p1 is written (depth ≤ 2). The bf16 dtype is one constant, `kLoopDtype`. `--zero` writes the same names with every B (LoRA and Entry) and both gates 0, so Entry_p1 returns the anchor and every LoRA adds zero: depth 2 then equals depth 1 token for token.

## 4. Running it

```
RADIANCE_DS41_LOOP_DEPTH=2 RADIANCE_DS41_LOOP_ADAPTER=ds41-loop.rad  <the server>
# radiance.yaml, the model's entry:  weight-sidecar: ds41-loop.rad   (CLI --weight-sidecar)
```
Knobs, read from the environment at declare (the ABI has no per-model plugin options yet; a RadBuildCtx field and CLI flags are the proper home):
- `RADIANCE_DS41_LOOP_DEPTH` 1 | 2. 1 or unset is stock.
- `RADIANCE_DS41_LOOP_ADAPTER` turns the adapter's declaration on; its value is only logged, the weights come from the `weight-sidecar:`. Set with no loop weight served, declare is refused by name. Unset at depth 2, Entry is the identity and no LoRA runs.
- `RADIANCE_DS41_LOOP_CD_OMEGA` LoopCD's ω, default 0 (off).
- `RADIANCE_DS41_LOOP_CD_REF` `prev` (default) | `first`.
- `RADIANCE_DS41_LOOP_CORE` `lo:hi`, the core's layers, default 24:36 (the published adapter's).

One sidecar a model: to combine the adapter with an `rad-sidecar --recipe` re-encoding, write both into one file (`--recipe ... --add ...`).

**DSpark.** The drafter's taps are on layers 37, 38 and 39 (the coda), so they fire once, after the loop, on looped states. Drafts are verified by the looped trunk, so output stays correct; acceptance may drop, since the drafter was trained on the stock trunk.

## 5. Checks

On CPU, no model needed:
- `ref_test ds41_loop_*`: libref against the §2 formulas in double, n up to 5120, and the zero-gate and ω = 0 identities.
- `r4d_emu_ds41loop`: the HIP source on the SIMT emulator, the same checks plus pitched rows and in-place forms.
- `deepseek41_test` on a synthetic model: the loop's declare and step (the extra window bindings, the boundary all-reduces at TP4), the shared-expert LoRA's declare and issue (`ds41_shexp_lora_*`), and `ds41_loop_adapter_weights_are_declared_at_the_ranks_slices` (names, shapes and spans at TP1 and TP4).
- `engine_e2e_test`: an added sidecar entry is served.
- `ds41_loop_adapter_test` (`slow`): the generated sidecars against numpy sums of the original safetensors. It reads the two sidecars from outside the tree and skips where they are absent.

On three R9700 cards at TP3, an IQ2_XXS container of DeepSeek-V4.1-Flash-1017:
- Depth 1, and depth 2 with the `--zero` adapter, reproduce stock token for token.
- LiveCodeBench v6, the release's 33 problems (Medium and Hard), 32K-token cap, temperature 1.0, one request at a time, one run an arm:

| Arm | Passed | Hit the 32K cap | Mean tokens | Wall time |
|---|---|---|---|---|
| stock | 21 of 33 | 10 | 20,369 | 20.7 h |
| depth 2, step-300 adapter | 25 of 33 | 6 | 17,244 (−15%) | 23.0 h |
| depth 2, step-250 adapter + LoopCD ω 0.3 | 18 of 33 | 13 | 19,829 (−3%) | 25.5 h |

- Shorter thinking: where stock and depth 2 both finish inside the cap (20 problems), depth 2 uses 28% fewer tokens, and 32% fewer on the 17 both solve.
- That is where the gain comes from. Depth 2 solves 8 problems stock does not, and stock ran out of budget on 7 of them. Stock solves 4 that depth 2 does not, and depth 2 ran out on 3 of those.
- Each token costs more (the core runs twice), so the 33 problems took 11% longer end to end despite the fewer tokens.
- Against the official weights: looped IQ2_XXS passes 25 of 33. That is what the release reports for stock on the official FP4 weights, and stock IQ2_XXS passes 21. The runs used different harnesses (the release's stock ran on a hosted provider), so this says the loop closes most or all of the 2-bit gap on this benchmark, not that the two are equal.
- 33 problems and one run an arm make this a sanity check, not a measurement.

## 6. Limits and open points

- Rollback of the second window group under speculative decoding has no test of its own.
- The Entry matmuls run in bf16 with f32 accumulation; the reference keeps fp32 there.
- The uneven shared-expert width split at TP4 (768/512/512/512) is mirrored when slicing w1/w3's B and w2's A; the reference pads to 2560 at TP4 (vLLM's layout differs).
- No reference implementation runs on AMD cards, so correctness rests on the zero-adapter identity, the per-op tests and the benchmark outcome.
- The adapter comes from one release with a small evaluation.
