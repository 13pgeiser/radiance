# Looped depth for Qwen3.8-Flash-Next (qwen4exp) in Radiance

Status: implemented, CPU-tested (libref formulas, the arch declare and step lint at 1 to 4 ranks, the converter's self-check) and run on two cards (section 5: depth 1 and depth 2 without the adapter reproduce stock token for token; with the adapter, the release's paired evaluation at the 24K budget reproduces: the same answers where both arms finish, in 27 to 48% fewer thinking tokens, so more items finish inside the budget). Off by default: with `RADIANCE_Q4X_LOOP_DEPTH` unset the plugin declares and issues the stock program.

Sources (read as data, math reimplemented here, nothing copied):
- Reference `looped_qwen38_flash.py` (HCWorkspaceEntry, HCCrossPassMixer, LoRAPair, `forward`) from the adapter's release (alesha-pro/Strata, branch `feat/looped-qwen4exp`).
- Adapter `alesha-pro/Looped-Qwen3.8-Flash-Next`, `ckpt_final.safetensors` (268 MB fp32, 863 tensors) and `ckpt_final.json`. The quality claims are the release authors'; section 5 reproduces their 24K-budget table on this build.
- The DeepSeek V4.1 looped depth of this tree ([LOOPED-DEPTH.md](LOOPED-DEPTH.md)): the Entry prep op, the LoRA kernels and MoeQ's shared-expert hook are reused.

## 1. What runs, per token

```
L0..L15    prelude, once, stock (the n-gram embedding's layer is in it)   -> anchor a = h [T, 4*2560] bf16
pass 0:    L16..L31 stock, input a                                         -> s0
Entry:     x = Entry(a, s0)
pass 1:    for i in 0..15:  x = mixer_i(x, s0);  x = L(16+i)(x)  with the core LoRA, on KV layers of its own
L32..L47   coda, once; the coda LoRA on its first eight layers, L32..L39
hyper-connection read-out, logits
```
Two passes only (`RADIANCE_Q4X_LOOP_DEPTH=2`, the release's evaluated profile: T = 2, omega 0; the checkpoint was trained to more, with per-pass gate tables: p_idx 0, rem_idx 0 are the ones two passes use). Depth 3 and up is refused: every further pass needs KV planes of its own and an Entry reading the previous pass.

## 2. Exact math (f32 inside, one rounding to bf16)

rms(x) = sqrt(mean(x^2) + 1e-6) per (token, stream), n = 2560, hc = 4. ns = s0 / rms(s0), na = a / rms(a).

**Entry** (reference: `out = a + tanh(gs) (s_hat - a) + gm * delta`, `s_hat = norm_s(s0) * rms(a)`, `delta = [norm_s(s0) | norm_a(a)] @ entry_a^T @ entry_b^T`, gs and gm the base gates plus their pass and rem rows):
```
pair  = [ns | na] a stream                                       ds41_loop_entry_prep
tall  = pair (as [T, 2 hc n]) @ loop.a^T        [T, 128 * 17]    one lora_shrink_w for Entry and all 16 mixers
delta = tall[:, 0:128] @ loop.entry.b^T                          fill 0, lora_expand_w
h     = a + (cx a + cd delta + cs ns rms(a))                     loop_mix
        cx = -tanh(gs), cd = gm, cs = tanh(gs) * norm_s.weight
```
**Mixer i**, in front of core layer 16 + i in pass 1 (reference: `x + dk x + g * (norm_i(s0) @ mix_a^T @ mix_b^T)`):
```
delta = tall[:, 128 (i + 1) : 128 (i + 2)] @ loop.mix.i.b^T
h     = h + (cx h + cd delta)                                    loop_mix without s;  cx = dk, cd = g
```
The RMS norms' weights are folded into `loop.a`'s columns by the converter, so one normalised pair serves Entry and every mixer. With every gate zero `loop_mix` returns its input bit for bit.

**LoRA** (rank 16, alpha 32): `y += (x @ A^T) @ B_eff^T`, `B_eff = B * 2 * (1 + pass_delta[0] + rem_delta[0])` on the core (pass 1 only), `B * 2` on the coda's first eight layers, folded by the converter. Sites: linear attention `in_proj_qkv, z, a, b` and `out_proj`; full attention `q, k, v, o`; the MoE router (`mlp.gate`, before the top-k) and the shared expert's gate, up and down.

Not implemented: LoopCD (the checkpoint's `loop_cd_omega` is 0; the converter refuses another value) and the `dflash_bridges` (they feed an external drafter's taps, not the forward).

## 3. How it maps onto Radiance

- `loop_mix` is the one new op (libref, libavx, libr4d; [OPS.md](OPS.md)). Everything else is existing kernels.
- `arch/common/rad_lora_hook.h`: a LoRA site behind a block's projection (`lora_shrink_w` + `lora_expand_w` on one slot). GdnQ, AttnGatedQ and MoeQ take a `LoraHook`; with its prefix empty they declare and issue what they did. On a layer that carries the adapter the piece (pipelined) forms, the fused router and the IQR shared fold are not taken, since the delta must land between the projection and its consumer.
- Pass 1 reads and writes KV under layer ids of its own, `n_layer + 1 + (l - 16)` (49..64; 48 is the MTP head's), bound to the layer's groups: 4 attention layers and 12 delta-net states more per sequence.
- Looped depth runs the trunk serially: a long prefill does not take the two-lane pipeline.
- The adapter is a weight sidecar: `blk.L.loop.<site>.lora_{a,b}`, `loop.a`, `loop.entry.{b,cx,cd,cs}`, `loop.mix.<i>.{b,cx,cd}` (tools/q4x_loop_adapter.py), about 171 MB, replicated on every rank.

## 4. Running it

```
python3 tools/q4x_loop_adapter.py <adapter dir> -o q4x-loop.safetensors          # --zero: the zero adapter
rad-sidecar <qwen4exp.rad> -o q4x-loop.rad --add q4x-loop.safetensors
# radiance.yaml:  weight-sidecar: q4x-loop.rad
RADIANCE_Q4X_LOOP_DEPTH=2 RADIANCE_Q4X_LOOP_ADAPTER=1  <the server>
```
`RADIANCE_Q4X_LOOP_DEPTH=2` alone runs the two passes with no adapter (Entry is then the anchor); `RADIANCE_Q4X_LOOP_ADAPTER` set without the sidecar is refused at load. Calibration runs are refused at depth 2.

## 5. Checks

Done on CPU: `ref_test loop_mix*` (the formula in double, zero gates the identity), `r4d_emu_ds41loop` (the libr4d kernel against libref), `arch_test flashnext_looped*` (depth 1 declares the stock graph; depth 2 issues the stock step with the core twice on KV layers 49..64; with the adapter every engine step lints clean at 1 to 4 ranks) and the pinned graph and step fingerprints of every architecture, unchanged.

First GPU run (2026-12-04, two cards at tp 2, the IQR v4 container, i8 KV, three MTP draft tokens, 2 sequences of 65536 tokens; 11 fixed greedy prompts, one of 17.5K tokens, two sent together; every case loaded two or three times):

| case | single-request prompts against stock | decode | long prefill | KV a card |
|---|---|---|---|---|
| switch unset | reference | 209 to 333 tok/s | 7308 tok/s | 1.14 GiB |
| depth 1 | 9 of 9 identical | 1.00x | 1.00x | 1.14 GiB |
| depth 2, no adapter | 9 of 9 identical | 0.79x | 0.75x | 1.49 GiB |
| depth 2, `--zero` adapter | 9 of 9 identical | 0.63x | 0.66x | 1.49 GiB |
| depth 2, the adapter | differs as it should; identical between its own two loads | 0.63x | 0.66x | 1.49 GiB |

- The identical rows hold on the lossy wire (`tp-wire: wht6`) and on the exact one. The zero adapter, through the unfused router and shared-expert forms, is identical too.
- The run sized a prefill staging ring (about 92 MiB a rank), so the 17.5K-token prompt at depth 2 went through the stager's looped order (section 6) and reproduced stock.
- The two prompts sent together do not reproduce between loads of stock itself (their steps batch by arrival), and on the exact wire one of three stock loads departed from the other two on two single prompts; depth 2 matched the majority. Neither is the loop's.
- With the adapter the answers are sane (arithmetic, code, a summary of the long prompt, two thinking prompts), a little differently worded than stock's.

The release's paired evaluation, rerun here (2026-12-04; the same container and cards, 8 sequences of 32768 tokens, 8 requests at a time). Their smaller table: `max_tokens` 24576, thinking suites sampled at temperature 1.0, top_p 0.95, top_k 20, HumanEval+ direct greedy without thinking; GPQA-Diamond and LiveCodeBench v6 on 50 and 40 items drawn once, the same for both arms. Graders written for this evaluation and checked against the pass flags the release publishes with its outputs (AIME 60 of 60, GPQA 395 of 396, LiveCodeBench 347 of 350, HumanEval+ 652 of 656); generated code runs in a bubblewrap jail. "Release" is the release's own FP8 run on the same items, cut at the same budget.

| suite | items | stock | depth 2 + adapter | won / lost | mean tokens | cut by the budget | release (FP8), same items |
|---|---|---|---|---|---|---|---|
| LiveCodeBench v6 | 40 | 24 (60.0%) | 29 (72.5%) | 6 / 1 | 13079 to 9169 (-29.9%) | 15 to 9 | 22 to 28, -31.5% |
| AIME 2025 | 30 | 23 (76.7%) | 26 (86.7%) | 5 / 2 | 12816 to 10091 (-21.3%) | 7 to 3 | 19 to 24, -26.3% |
| GPQA-Diamond | 50 | 41 (82.0%) | 45 (90.0%) | 4 / 0 | 7698 to 4938 (-35.8%) | 9 to 4 | 42 to 43, -24.4% |
| HumanEval+ direct | 164 | 136 (82.9%) | 135 (82.3%) | 3 / 4 | 243 to 214 (-11.7%) | 0 to 0 | 138 to 131, -12.0% |

- What reproduces is the shorter thinking. Where both arms finish inside the budget the answers are as good (AIME 22 and 21 of 22, GPQA 41 and 41 of 41, LiveCodeBench 24 and 23 of 25) in 26.6%, 48.5% and 48.2% fewer tokens. All 15 items the looped arm won on the three thinking suites are ones stock was still thinking on at 24576 tokens; an output cut inside its thinking counts as failed in both arms.
- So at a fixed budget the looped model passes more (15 won, 3 lost of 120; exact sign test p = 0.0075), and at a budget neither arm reaches the two should score alike, which is what the release's own 65536-token table shows (GPQA level, AIME down one item, LiveCodeBench up).
- All tokens generated: 1.33M to 0.95M (-28.6%). The shorter thinking pays for the slower step: the three thinking suites took 2466 s stock and 2320 s looped at 8 requests at a time.
- HumanEval+ direct has no thinking to shorten and is level. Its counts follow the release's grader, which fails the 20 tasks whose test file is 128 KiB or more; graded in full it is 155 and 154 of 164.
- Small samples at temperature 1.0, one run an arm: a suite alone settles nothing (each suite's own sign test is at p = 0.125 or more). This build is the 4-bit container, the release's is FP8; stock's scores sit within an item or two of theirs.

Open:
- The full suites at the release's 65536 budget (their headline table), HumanEval+ with thinking, and a second run an arm for the spread.
- Speed: the second core pass alone costs 0.79x; the adapter's kernels (17 mixes, the LoRA sites of 24 layers) and the unfused forms they force take it to 0.63x, which is where to look first.
- MTP draft acceptance with the adapter (section 6) is not measured apart from the step time.

## 6. Costs and limits

- KV per sequence grows by the core's planes (4 of 12 attention layers, 12 of 36 delta-net states: a third more, 36% with the head's layer counted): less context fits in the same memory, and a `max-model-len` sized for stock may not fit.
- Prefill staging (core/place/stager.cpp) is written for one ascending pass. Pass 1 of the core reads pooled experts unstaged (slower long prefills). The stager asks for a table resync when a layer starts again after a later one, so pass 1 reads the pool and not ring places a later copy may lap (`place_test`); the first GPU run sized a ring and reproduced stock on a 17.5K-token prompt (section 5).
- With the adapter loaded, the core's pass 0 also issues the unfused shared-expert form (byte-identical by the kernels' contract, one more launch a layer). The KV streaming stage and the tp 1 expert prefetch look one layer ahead by number, so they waste a copy at each pass boundary.
- Expert usage statistics keep pass 1's mix for the core's layers, counted twice.
- libhalo's `lora_shrink` still zeroes its split's counter block with a memset on the launch's stream the first time it runs for an output address. The adapter's LoRA outputs are transients at a new address on each arena level, so that memset can land inside a decode pass being recorded, which the core then refuses (`issued differently from its recording`). libr4d's kernel now zeroes the block before it returns; libhalo's is unchanged and untested here.
- MTP draft acceptance may change: the head was trained against the stock trunk.
- The core range 16:32, the eight adapted coda layers and the ranks are compiled in (`Loop`, `kLoopSteps`, `kLoopRank`, `kLoopMixRank`); the converter refuses a checkpoint with others.
