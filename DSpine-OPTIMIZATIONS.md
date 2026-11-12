# Findings worth shipping apart from DSpine

Machine-drafted (the LLM wrote this file on 2026-11-12, from one session's measurements on one
machine). Every number carries its grade: **measured** means a command in this file or in the
session log produced it, **inferred** means reasoning over a measured fact, **open** means nobody
has tested it. Nothing here is published or merged upstream; the branch is
`tencent-dspine` on `git@codeberg.org:1beb/radiance.git`, pull request
https://codeberg.org/StillDeadcode/radiance/pulls/434.

The point of this file: DSpine is the reason the work happened, but four of the five findings below
stand on their own. Each one names what it costs, what it changes, and how far the testing got.

| # | Finding | Needs DSpine? | Grade | Status |
| --- | --- | --- | --- | --- |
| 1 | `--draft-coupling` is worth +11.2% on DFlash2 and costs −20.9% on DSpine; the flag is not the cost, the coupled walk is | no | measured | open, cause narrowed to scattered table reads |
| 2 | A block-fp8 scale plane declared at its weight's row count is refused at declare | no | measured | shipped here, `77f755f` |
| 3 | `df_ck` is declared at `max_tok` and the context pass overruns it | no | measured | open, no fix proposed yet |
| 4 | The shape hook is never checked at runtime, so its tests prove nothing about the card | no | measured | open, test pattern proposed |
| 5 | Narrowing a wide candidate set against the target's head, in fp8 | DSpine's block | measured | shipped here |

Hardware for every number: one AMD Radeon AI PRO R9700 (gfx1201), the third card on `threadripper`,
107.89 GiB RAM, `radiance:90e0315`. The other two cards run `radiance-flashnext` and were never
touched. Workloads are BetterBench's own (160 runs a category set, temperature 1.0, top_p 0.95,
top_k 20, drafter depth 7) unless a line says "probe", which means the greedy 400-token
prime-counting prompt in `/home/b/rad/split-cost.sh` — a ceiling, never a benchmark.

## The whole comparison, so each claim can be checked

Single stream, medians of BetterBench's `total_tps` over `single_stream[<category>]`, 160 runs.

| arm | drafter | container | `--draft-coupling` | tok/s | tok/update | ms/update | TTFT p50 ms | prefill pp_tps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| df2 | DFlash2 | `qwen3.8-27b-mxfp4.rad` | off | 122.2 | 3.92 | 31.54 | 58.1 | 2072.2 |
| dspine-fp8 | DSpine fp8 head + rescore | `...-dspine-fp8head.rad` | off | 101.7 | 3.48 | 33.18 | 58.2 | 2039.5 |
| dspine-base | same container | same | off | 96.8 | 3.28 | 33.18 | 58.0 | 2041.9 |
| dspine-coup | same container | same | **on** | 76.7 | 2.89 | 36.46 | 100.6 | 1178.3 |

Aggregate at concurrency, `concurrency[].aggregate_tps`: df2 105.0 / 184.4 at level 1 / 2;
dspine-base 85.7 / 161.9; dspine-coup 70.6 at level 1. Two arms stopped after level 2 and their
higher levels read 0.0, so only level 1 is comparable across all four.

Per category, tok/s, DFlash2 then DSpine uncoupled then DSpine coupled: json 162.3 / 132.6 / 107.3,
math 151.9 / 118.6 / 100.4, summarization 144.4 / 105.2 / 77.9, file_edit 128.5 / 120.2 / 89.4,
code 108.6 / 90.6 / 70.8, prose 85.2 / 71.1 / 55.9, reasoning 84.6 / 68.9 / 55.5, chat 77.9 / 66.8 /
51.1. DFlash2 leads in all eight.

One more number that settles a suspicion: the trunk (speculation off) runs 25.96 ms a step in both
containers, so the two drafters cost nearly the same per step (DFlash2 about 33.2 ms, DSpine 32.87
ms measured). DSpine's loss is acceptance, not step cost (measured).

The same table with DFlash2's coupled arm added, which is the result that matters most here:
DFlash2 coupled 135.9 tok/s / 4.36 tok-per-update / 31.49 ms / TTFT 56.2 ms / 2111.7 pp_tps. See
finding 1.

## 1. `--draft-coupling` is worth +11.2% on DFlash2 and costs −20.9% on DSpine

**What it is.** The engine's speculative coupling flag makes the drafter sample its proposal from its
own distribution and the verifier accept it by maximal coupling, instead of the drafter taking an
argmax and the verifier accepting on agreement. One flag, one container each, one card, depth 7,
temperature 1.0.

| arm | drafter | coupling | tok/s | tok/update | ms/update | TTFT p50 ms | prefill pp_tps | aggregate at 1/2/4/8 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| df2 | DFlash2 | off | 122.2 | 3.92 | 31.54 | 57.9 | 2072.2 | 105.0 / 184.4 / 295.7 / 432.2 |
| df2-coup | DFlash2 | **on** | **135.9** | 4.36 | 31.49 | 56.2 | 2111.7 | **120.9 / 216.0 / 363.5 / 497.8** |
| dspine-base | DSpine | off | 96.8 | 3.28 | 33.18 | 58.1 | 2044.7 | 85.7 / 161.9 / stopped / stopped |
| dspine-coup | DSpine | **on** | 76.7 | 2.89 | 36.46 | 100.6 | 1171.3 | 70.6 / stopped / stopped / stopped |

DFlash2 gains 11.2% single stream and 15.2% at concurrency 8 from the same flag (measured). DSpine
loses 20.9% (measured). The fastest number in this whole file is `df2-coup`, and it is a flag away.

**The flag is not the cost.** The image differs between the `df2` arm and the `df2-coup` arm, so the
gap was checked: every commit between them touches DSpine, the spechub plugin, libref or tests, and
nothing in DFlash2's block or `core/` (measured with `git diff --name-only`). DFlash2's per-update
interval is flat at 31.54 ms against 31.49 ms, so its coupled walk is free: the gain is entirely
emission, 3.92 to 4.36 tokens an update (measured).

**So the cost is DSpine's coupled walk, and the cause is scattered reads.** The coupled walk reads
two per-vocabulary tables: `tg` at `[248320, 512]` bf16 and `tsv` at `[248320, 1024]` bf16, 240 MiB
between them, gathered by candidate id. Per step that is 16 candidates × 7 steps × 512 elements × 2 B,
about 115 KiB of scattered reads a sequence, 918 KiB at 8 sequences, against a measured +3.28 ms an
update (measured, and the byte count is arithmetic). DFlash2's coupled walk reads only its candidate
head logits — 8 candidates a step, no per-vocabulary gather — and pays nothing (measured).

**Second symptom, still unexplained.** DSpine coupled also doubles TTFT (58.1 to 100.6 ms) and drops
prefill from 2044.7 to 1171.3 pp_tps, 43% (measured). DFlash2 coupled shows neither (56.2 ms and
2111.7). A decode-time walk cannot slow a prefill, so the coupled DSpine block must be issuing work
on the context pass that the uncoupled one does not (inferred). Nobody has traced it.

**What a fix looks like, and its cost.** Keep the coupling decision where it is; stop gathering 240
MiB of tables per step. `tg` and `tsv` are the target's head projected into the drafter's rank: if
the block kept the candidate rows it needs (16 per step, not the vocabulary) in a narrow plane, the
coupled walk reads kilobytes. That is convert-time work in `scripts/dspine_tables.py`, not an engine
change, and it is untested (open).

**Ship-on-its-own candidate.** DFlash2 with `--draft-coupling on` is +11.2% single stream and +15.2%
at concurrency 8 over the same container without it. That result does not mention DSpine and needs
one flag. It is the cleanest thing in this file for a separate radiance change (opinion, the agent's).

Two checks are owed before it is called a win, and neither has been done. First, the arm measured a
request shape at `--max-num-seqs 8` on one card; the shipped `radiance-flashnext` deployment runs
`--tp-wire exact --kv-cache-dtype k6_v4` across two cards, and a coupling gain measured on a
different geometry does not transfer until it is re-measured there (inferred). Second, the engine
prints `fixed-seed tokens are NOT preserved` when the flag is on: sampling stops being reproducible
from a seed, and acceptance stops being bit-determined by the target's argmax (measured from the
note; the consequence for anyone replaying a seed is inferred). A reviewer will ask for both.

## 2. A block-fp8 scale plane must be declared at its own grid

**What it is.** Any architecture that hands a block-fp8 plane to an op without a layout hook reads
the container's joined weight and must declare the scale view at the scale's own extents. The bug
stops the container at declare, before any request.

The container stores `output.weight` as codes plus a `ceil(N/128) × ceil(K/128)` scale grid inside one
joined tensor. The head's scale view was declared at the weight's row count:

```
E declare: weight 'output.head_scale' is declared [248320, 40], and scale of 'output.weight' is [1940, 40]
E qwen35_fp8: rad_arch_declare returned invalid argument
```

1940 = 248320 / 128 and 40 = 5120 / 128. The container was right; the declare was wrong. `gemm_nt_q`
never showed this because it reaches the scale through its layout hook and never names the shape.

**The patch**, shipped as `77f755f Declare the head's scale plane at its own block grid`, in
`arch/qwen35_fp8/qwen35_fp8.cpp`:

```diff
             dsp_hscale = decl_view(b, nm.f("output.head_scale"), nm.f("output.weight"), "scale",
-                                   RAD_BF16, { dg.n_vocab, dg.n_embd / RAD_FP8_BLOCK },
+                                   RAD_BF16,
+                                   { (dg.n_vocab + RAD_FP8_BLOCK - 1) / RAD_FP8_BLOCK,
+                                     dg.n_embd / RAD_FP8_BLOCK },
                                    RAD_ACCESS_VOCAB, RAD_SHARD_ROW, grp_model());
```

The reference shape hook had the same mistake and was fixed in the same commit,
`libref/ref_shapes.cpp`:

```diff
-        o.t(RAD_BF16, { nv, (H + 127) / 128 });
+        o.t(RAD_BF16, { (nv + 127) / 128, (H + 127) / 128 });
```

**Cost of the bug:** the container cannot serve at all. **Cost of the fix:** nothing, it is two
divisions. **Testing:** unit suite 109 of 109, engine end-to-end 1 of 1, one live serve on the card
(measured). **Portability:** any non-gemm reader of a block-fp8 or int8 plane in any architecture —
a vision head, an audio head, a draft head (inferred from the shape of the code).

## 3. `df_ck` is declared at `max_tok` and the context pass overruns it

**What it is.** A concurrency refusal that both drafters hit, upstream of DSpine. The drafter's key
cache is declared at `dg.max_tok`, and `dg.max_tok` is `cfg_.max_tok`, which is
`max_num_batched_tokens` (`core/engine.cpp:2395` writes it out under that name). At concurrency 8 the
context pass issues more rows than that and the operand check stops the step:

```
E op 'rmsnorm' {n=128 eps=1e-06 wadd=0 dtype=bf16}: operand 0 reaches past buffer 'df_ck':
  [4344,1024]/[1024,1] at offset 0, declared [2048,1024]/[1024,1]
```

(measured; reproduced with DFlash2's container, so it is not DSpine's doing).

**Where it is declared.** Both drafters, identically, at `arch/qwen35_fp8/qwen35_fp8.cpp:398` and
`:608`:

```cpp
    dw.ck      = decl_b(b, nm.f("df_ck"),   dg.act_dtype, {dg.max_tok, kvd});
```

**Analysis, and its limit.** The overflow appeared at `max_num_batched_tokens` 2048 with 4344 rows
issued. The agent did not trace why the context pass issues 4344 rows against a 2048-token chunk
cap, so this file proposes no patch on purpose: sizing `df_ck` to `max_model_len` instead would cost
`kv_rows × kvd` of VRAM, and on a card holding 18.94 GiB of weights out of 31.86 that is the wrong
trade (inferred). The right owner of this is whoever wrote the context pass, because the honest fix
may be to stop issuing the rows rather than to widen the buffer (inferred).

**Workaround tested and rejected:** raising `--max-num-batched-tokens` to 8192 makes the buffer fit,
but the drafter buffers then need over 15 GiB on a card with 12.92 GiB of KV cache already promised.
It trades a clean stop for an out-of-memory (measured on the sizing report).

## 4. The shape hook is decoration: nothing checks it against the card

**What it is.** `RadKernelRow::opd_shape` describes an op's operand shapes. It is read in two places
only: `core/runtime/oracle.cpp:349-369` (the host oracle) and `core/build/rad_graph.cpp:421-430` (a
skip list for rad-check). At runtime the engine never calls it. The operand order and dtype a kernel
gets come from the plugin's operand table and the engine's own slot table, and `RadOperandSpec`
carries no dtype field at all (`abi/rad_abi.h:355-359`).

**Why that cost four hours.** A coupled DSpine op was refused on the card for four commits while its
own tests passed. Three "fixes" were each verified by a CPU test that built its tensors from the same
table the parser reads, so each test agreed with the bug. What finally settled it was a print of the
live `RadArgs` inside the arg parser, one incremental plugin build, and one request:

```
[raddbg] t0  dt=11 rank=2 shape={7,16}      cand
[raddbg] t1  dt=1  rank=2 shape={7,16}      unary
[raddbg] t2  dt=3  rank=2 shape={7,1536}    pack
[raddbg] t3  dt=1  rank=1 shape={7}         rms
[raddbg] t4  dt=11 rank=1 shape={1}         <-- live count, not the geometry's M
...
```

Two rules came out of it, and both are general: the engine narrows a per-batch plane's dim 0 to the
live row count through `brows()`, so a parser must read the live count off a plane and never demand
the arena's ceiling; and the delivery order is the block's **issue** order with the weights after the
reads and the in-outs last, not the order the table happens to list.

**The durable guard, which the branch now has.** One test parses the operand table and the
architecture's `RAD_ISSUE_N` site as text and refuses a disagreement
(`the_dspine_coupled_issue_matches_its_row` in `tests/spechub_dspine_couple_test.cpp`). It is
mutation-verified: swapping two names prints `slot 4: the row reads tg, the block passes anchor`.
That test still cannot catch a table that agrees with the issue site and disagrees with the engine,
so the test that is owed is an **engine-shaped fixture**: build the operand tensors at the live
geometry the engine delivers (live 1 and live 8), call the row's `launch`, require `RAD_OK`, and
require refusal for one deliberately broken slot.

**Cheaper still, and the reason to write this up:** `opd_shape` could be called once at startup in
debug builds, against the buffers the arena already has. That turns a four-hour card hunt into a
startup line, for every plugin in the tree (inferred, untested).

## 5. Narrowing a wide candidate set against the target's head, in fp8

**What it is, and why it is last.** This one is DSpine's, but the mechanism is a pattern: the drafter
proposes from a small folded head, then the candidate set is re-scored against the target's real head
before the walk, and the re-score reads the target's head in the container's own fp8 so it costs
traffic rather than a projection.

Measured effect on DSpine, greedy probe, same prompt and same image, only the container's head format
different: step time 38.28 ms to 32.87 ms (measured, −14%), tokens accepted unchanged at 333 of 511
(measured). The gain is the dropped coarse candidate GEMM, not better acceptance.

The gate that turns it on, `arch/qwen35_fp8/qwen35_fp8.cpp:650-674`, needs the head stored as
`RAD_F8E4M3` or `RAD_I8`, a single rank or a vocab-sharded head, and a candidate width that divides
`kRerankR` (32). A recipe line is all it takes to reach it:

```
output.weight rtn codes=fp8_e4m3 block=128x128 scale=bf16
```

**What is not proven:** the rescore changed nothing on the greedy probe's acceptance, and on
BetterBench DSpine with it enabled (101.7 tok/s) still trails DFlash2 (122.2). Treat it as a way to
make a small draft head affordable, not as a win by itself (measured).

## What this branch still owes

1. The DFlash2 coupled arm's number, which decides whether finding 1 is the machinery or the walk.
2. The engine-shaped fixture from finding 4.
3. A decision on DSpine itself: it is not faster than DFlash2 on this card at any depth tested
   (measured: depth 7 is its best, 15 is worse), so it is not published to Hugging Face, and this
   file records why.
4. `docs/OPS.md` carries the `dspine_couple_propose` row; `DSpine.md` and `DSpine-STATUS.md` are
   still untracked working notes and will drift unless they are deleted or committed.
