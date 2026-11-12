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
| 1 | `--draft-coupling` costs about 3.3 ms a step, whatever the drafter | no | measured | open, cause inferred |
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

## 1. `--draft-coupling` costs about 3.3 ms a step, whatever the drafter

**What it is.** The engine's speculative coupling flag makes the drafter sample its proposal from
its own distribution and the verifier accept it by maximal coupling. Measured on DSpine at depth 7:
single stream falls from 96.8 to 76.7 tok/s (measured, −20.9%), aggregate at level 1 falls from 85.7
to 70.6 (measured, −17.6%), and the per-update interval rises from 33.18 ms to 36.46 ms (measured,
+3.28 ms).

**The cost is constant, not per sequence.** 36.46 − 33.18 = 3.28 ms at level 1, and the level-1 to
level-8 aggregate ratio barely moves (85.7 to 70.6 is 17.6%, the same as single stream). A cost that
does not grow with the batch is per step (inferred).

**It is not the kernel.** The engine's own gauge `radiance:decode_step_seconds_recent` reads 32.97 ms
coupled against 32.87 ms uncoupled on the same greedy probe (measured) — 0.1 ms. The step timer does
not see the 3.3 ms, so the money is spent between steps (measured, and the inference that follows).

**Where between steps.** Coupling makes acceptance depend on the card's draft result, so the host
must read the draft state back before it commits, and the draft pass can no longer overlap the next
step's launch. `core/engine_draft.cpp:604-614` shows the shape of it — the block driver's tail,
coupled or not:

```cpp
    RAD_TRY(advance_all(ADV_BTAKE, steps, true, n));
    Rank& r0 = *ranks_[0];
    if (mtp_couple_) {
        /* Positions 1..steps of the drafting rows, on the stream of the slots below. */
        const void* state = r0.ctx.buf_ptr(couple_state_buf_);
        ...
        RAD_TRY(rad_memcpy_2d_async(couple_readback_, pitch, state, pitch,
                                    (int64_t)n * (int64_t)sizeof(RadMtpCoupleState), steps,
                                    r0.ctx.stream()));
    }
    RAD_TRY(rad_memcpy_async(slots_host_, r0.step_slots,
                             (int64_t)cfg_.max_seqs * (int64_t)sizeof(StepSlot), r0.ctx.stream()));
```

The bytes are trivial (n × steps × 152 B, about 8.5 KiB at 8 sequences and 7 steps), so the price is
the synchronisation the host then waits on, not the bandwidth (inferred). `Engine::stage_couple_draws`
at `core/engine_draft.cpp:467-484` stages each step's draws from pinned host memory before the draft
pass, so the round trip is host → device → host every step (measured in the code, not profiled).

**The check that will settle it.** A DFlash2 arm with `--draft-coupling on` on the same container it
scored 122.2 with. It was running when this file was written, so the row is empty on purpose.

| arm | coupling | tok/s | verdict |
| --- | --- | --- | --- |
| df2 | off | 122.2 | reference |
| df2 | on | open | if it lands near 97, the tax is the machinery and fixing it lifts both drafters; if it lands near 120, the tax is DSpine's coupled walk |

**What a fix looks like.** Keep the coupling decision on the card. The host already publishes the
target's pick; if the accept-or-resample choice is made device-side from the state plane, the host
never waits on the draft pass and the overlap comes back. That is a design note, not a tested patch
(open).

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
