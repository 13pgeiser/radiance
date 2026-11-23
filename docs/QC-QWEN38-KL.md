# Qwen3.8-27B: KL-guided IQR quants (quant challenge entry)

The Nano, Tiny and Small entries are ready to score. Each is one container just under its class's limit. V2 replaces
V1 in all three classes:

| Class | Label | Bits a weight | Checkpoint | Recipe |
|---|---|---|---|---|
| Nano | KL-IQR-V2-3.00 | 2.9989 | [Ashlyn4202025/qwen3.8-27b-kl-iqr-v2](https://huggingface.co/Ashlyn4202025/qwen3.8-27b-kl-iqr-v2), `qwen3.8-27b-kl-v2-nano.rad` | `data/recipes/q38-27b-kl-v2-nano.recipe` |
| Tiny | KL-IQR-V2-4.00 | 3.9991 | [Ashlyn4202025/qwen3.8-27b-kl-iqr-v2](https://huggingface.co/Ashlyn4202025/qwen3.8-27b-kl-iqr-v2), `qwen3.8-27b-kl-v2-tiny.rad` | `data/recipes/q38-27b-kl-v2-tiny.recipe` |
| Small | KL-IQR-V2-5.50 | 5.4988 | [Ashlyn4202025/qwen3.8-27b-kl-iqr-v2](https://huggingface.co/Ashlyn4202025/qwen3.8-27b-kl-iqr-v2), `qwen3.8-27b-kl-v2-small.rad` | `data/recipes/q38-27b-kl-v2-small.recipe` |

The V2 Nano and Tiny containers hold row scales and norm weights trained against the bf16 model on the calibration
split, with every code frozen. Item 7 of "What V2 adds" says exactly what was trained. Small holds no trained
value. The repository also holds the engine image the three were scored on.

The V1 entries, for reference:

| Class | Label | Bits a weight | Checkpoint | Recipe |
|---|---|---|---|---|
| Nano | KL-IQR-V1-3.00 | 2.9980 | [Ashlyn4202025/qwen3.8-27b-kl-iqr-nano](https://huggingface.co/Ashlyn4202025/qwen3.8-27b-kl-iqr-nano) | `data/recipes/q38-27b-kl-nano.recipe` |
| Tiny | KL-IQR-V1-4.00 | 3.9980 | [Ashlyn4202025/qwen3.8-27b-kl-iqr-tiny](https://huggingface.co/Ashlyn4202025/qwen3.8-27b-kl-iqr-tiny) | `data/recipes/q38-27b-kl-tiny.recipe` |
| Small | KL-IQR-V1-5.50 | 5.4988 | [Ashlyn4202025/qwen3.8-27b-kl-iqr-small](https://huggingface.co/Ashlyn4202025/qwen3.8-27b-kl-iqr-small) | `data/recipes/q38-27b-kl-small.recipe` |

Bits are counted over the text plane. The model plugin is `qwen35_w8a8`, extended on this branch. The Medium and
Large classes are not entered.

## Building and scoring them

Build this branch as usual for gfx1201. We scored each container with the challenge's command plus
`--max-num-seqs 16`:

    radiance --model qwen3.8-27b-kl-v2-small.rad --tp 2 --kv-cache-dtype bf16 --tp-wire exact \
             --max-model-len 262144 --max-num-seqs 16 --kld-ref golden/public --kld-out report.json

At the default 256 sequences, the delta-net state (72 MiB a sequence) leaves the attention cache 163K tokens, under
the 245K traces. The flag is not specific to these entries. Each container states what it needs (`act_group`,
`act_two` and at Small its sites' `act_two_<site>`, row slabs, the head's and the embedding's classes). Nano and
Tiny also carry `gate_up_f32=0`; Small leaves that default on. The GEMM to time is `gemm_iqr_tiled`: at `i8a8hx2`
for Tiny and at `i8a8h32x2` for Nano. Small runs it at `i8a8h` on `ffn_gate_up` (its f32-output twin,
`gemm_iqr_tiled_f32`, the op `gemm_nt_q_f32`), on the delta net's in-projection and on the attention projections,
and at `i8a8hr4` on `ffn_down` and `ssm_out` (item 10 below).

The branch sits on main at cfa6a668, just after 1.15.1, and has not been rebased onto 1.17.0. A stock 1.17.0 build
will not read these containers: it has no 2^20-state forms, `tcq_x`, row slabs, `act_group` or `act_two`. The V2
Nano and Tiny containers need the branch as it stands now: V1's build of it reads neither the gate projections as
trellis lines, nor row scales as halves, nor the embedding's classes. V2 Small needs it too: an earlier build
knows no activation mode a site and would run every projection at the container's `act_two`.
`--gpu-headroom-mib` defaults to 192 MiB here (96 before).

## What is in the containers

The trunk is radiance's IQR computed trellis with its rotation, GPTQ and tail-biting runs. The entries change how the
bits are spent and how the codes are searched. V1's eight changes come first. All of them are in V2 as well,
but for Small's activation passes (item 10 of the next list).

1. **KL-weighted calibration.** GPTQ's Hessians mix the challenge's Gram with a Gram weighted by the KL's gradient at
   each linear's output, both from the calibration split.
2. **Widths by predicted KL, in quarter steps.** Each linear's KL is predicted at every width, and widths are chosen
   by a greedy knapsack. Quarter steps (`tcq_x`) store one to three rows of every four a bit wider, so a linear can
   sit between whole widths.
3. **A 2^20-state trellis on most lines,** at every width from two bits up. The codes are searched by a beam
   (`tcq_beam`, the M-algorithm; host and card give the same bytes) in place of the full Viterbi over 2^16 states.
   The computed code needs no table, so the extra states cost no bytes. Nano and Tiny search 8192 paths and run the
   trellis over up to 1024 rows, as their rows' cuts allow; Small searches 4096 paths over 256 rows.
4. **Row slabs on `ffn_gate_up` and `ssm_inz`.** Rows are sorted by their output weight into three slabs about one
   width apart, as many up as down. At decode each slab writes its rows in place; prefill gathers them.
5. **A row-weighted trellis search** (`tcq_hrow`). The search weights each row's error by its output weight.
6. **A vocabulary-weighted head.** This is 1.17.0's `logits_gemm_vocab`, ported to this base, with the class files in
   `data/vhead/` (in V1 a 4-bit mean for Nano and Tiny, 5-bit for Small; V2's classes for Nano and Tiny are item 3
   below). The bits it frees over an int8 head are spent on the trunk. Its input is held at 16 bits as two int8
   planes, as in IQR-V4.
7. **A bf16 scale a (row, 128) on Small's `blk.0.ssm_out`.** Measured on all 64 `ssm_out` and `attn_output`
   projections, this was the one weight where that scale beat a quarter step for the same bits.
8. **Two-pass int8 activations.** Each activation value is coded twice, as its int8 code and as its residual at a
   254th of the scale (`act_two=1`, about 16 bits in effect), at a scale per 128 columns for Tiny and Small
   (`act_group=128`) and per 32 for Nano (`act_group=32`). Both pass through the int8 matrix cores into one f32 sum.
   Trunk weights are decoded to int8.

In V1 the embeddings are IQR-V3's table trellis, at 2 bits for Nano, 3 for Tiny and 5 for Small. Each new form has
cases in `r4d_selftest`, `quant_test` or `quant_tcq_gpu_test`.

## What V2 adds

Small's weights change least. It is V1's container with 63 lines rounded again (item 8), on an engine that keeps
more of the arithmetic in f32 (item 1), with its activation passes chosen a site (item 10). Nano and Tiny take the
other items as each one says.

1. **An f32 residual stream and an f32 `gate_up` product.** The engine adds each block's output to the stream
   unrounded and takes the norms' codes of the f32 value. V1's engine rounded the stream to bf16 at every add. The
   feed-forward's `gate_up` product also stays f32 up to its quantiser. Every GEMM still reads int8 activations,
   and weights in their stored form. Both are the engine's defaults. The f32 product costs about 3% of a long
   prompt's prefill, so Nano and Tiny turn it off (`gate_up_f32=0`); Small keeps it.
2. **A vocabulary-weighted token embedding (Nano, Tiny).** The embedding's rows sit in four classes of the table
   trellis, at 2, 3, 4 and 5 bits, with the tokens read most often on the wider codes (`data/vemb/`,
   `tools/vembclass.py`, `tools/vembed.py`; the lookup is `embed_lookup_vocab`). Tiny's mean stays at 3 bits.
   Nano's is 2.15 bits where V1 had 2, which costs 0.007 bits a weight. Nano first paid for that with narrower
   `attn_qg` lines; after item 5, five of them (blocks 11, 15, 19, 23, 27) are still half a bit narrower than in V1.
3. **The head's classes cut again, and each class searched with a weight a row (Nano, Tiny).** The classes come from
   the tokens' probabilities on the calibration split's model-written rows (`data/vhead/`). The search weights a
   row by its token's probability plus a floor, so that the rare tokens tool calls use are not given up. At Nano
   the 5-bit class moves to 4 bits, and the trunk takes its bits.
4. **The delta net's gate projections as trellis lines (Nano, Tiny).** The 48 `blk.N.ssm_ab` weights (the decay and
   write gates, 96 rows each) were bf16 in V1. They are 6-bit trellis lines now, which frees 0.0087 bits a weight.
5. **Bits moved by measured cost (Nano, Tiny).** V1 predicted each line's cost. V2 measures it: a line's rounding
   error is scaled up and down inside the model, and the change in KL is read on held-out calibration documents. A
   solver spends the bits that items 4 and 9 free, and at Nano item 3's, on the lines that cost most a bit. Against
   V1's recipes 58 lines are wider at Nano and 48 at Tiny. The solver lowers no line.
6. **Local refits on frozen codes (Nano, Tiny).** First, for each channel of a feed-forward's hidden layer, a gate
   scale and an up scale are chosen to minimise the error of the container's `silu(gate) * up` product against the
   bf16 model's on calibration documents (the gate scale from a grid, the up scale by least squares). A layer keeps
   them only if its output error also falls on documents held out of the fit. Then each row scale of `ssm_out`,
   `attn_output`, `ffn_down`, `attn_v` and `ssm_inz` is multiplied by c = sqrt(w H w^T / q H q^T), with w the
   original row, q the stored one and H the calibration Gram, clamped to [0.9, 1.2]. No code changes.
7. **Row scales and norm weights trained against the bf16 model (Nano, Tiny). It is the only step that trains
   against the model's outputs.** With every code frozen, the values named here were trained by gradient descent to lower the KL
   between the container's and the bf16 model's next-token distributions, which is the quantity the challenge
   scores. The training read calibration-split documents only, the first 1024 tokens of each.
   - Trained at Tiny: one scale a row of `attn_qg`, `attn_k`, `attn_v`, `attn_output` and `ssm_out`. At Nano: those
     and `ssm_inz`, `ffn_gate_up`, `ffn_down`. At both: the 209 RMSNorm weight vectors.
   - That is about 1.2 million numbers at Tiny and 4.6 million at Nano, in a model of 26.9 billion weights. No
     code and no column factor was trained, and nothing in the gate projections, the embedding or the head.
   - Tiny's values are the mean of three runs of 2 million tokens with different data orders. Nano's are the mean
     of nine such runs, then of three more started from that mean, then of two runs of 1 million tokens after the
     first lines of item 5 were raised.
   - A line rounded again after its training (items 5 and 8) carries each row's trained scale over without further
     training, and item 9 then rounds the scales to halves.
   - We chose between variants on documents no fit or training had read: in the first steps on the public split,
     later on held-out calibration documents with the public split as the last check before entry. No value was
     fitted or trained on the public split.

   Small has no trained value.
8. **`tcq_fit` on the `ssm_out` and `attn_output` lines (Tiny, Small).** A few rows of these lines hold one weight
   far above the row's rms. The row's one scale then leaves that weight past the code table's reach, and the
   rounding clips it. With `tcq_fit=1` such a row takes the scale of least estimated error, and a row inside the
   table's reach keeps its scale. It is in the converter only. Tiny has it on all 64 lines. Small has it on 63:
   all but `blk.0.ssm_out`, which keeps its (row, 128) scale. V1 Small raised the whole line's gain for those rows;
   V2 Small puts the gain back at its width's rule.
9. **Row scales as halves (Nano, Tiny).** Each trunk line's row scales (444 lines at Nano, 494 at Tiny) are stored
   as IEEE halves (`scale=f16`), after one power of two a line moves into the line's 128-column factors. The
   kernels read them as stored. The head's classes keep f32 rows. It gives back 0.0023 bits a weight.

10. **An activation mode a site (Small).** V1 coded every activation twice (item 8 of the first list). V2 Small
    names a mode for each kind of projection (`quantization_config.act_two_<site>`): one pass on `ffn_gate_up`, on
    the delta net's in-projection and on the attention projections, and the int8 code with a four-bit residual
    (`act_two=2`) on `ffn_down` and `ssm_out`. It is a deliberate trade of accuracy for speed: a 2048-token prefill
    chunk takes about a third less time than with two passes everywhere, and the container gives up part of what
    the second pass bought. Nano and Tiny keep two passes on every projection.

V2's kernel forms have cases in `r4d_selftest` and `arch_test`. `tcq_fit` has no test of its own yet.

## Speed

The IQR GEMMs are tuned for these entries: the two passes at a scale per 128 run on the one-pass tile over twice the
columns, the prefill tile's folds are scheduled apart from the matrix steps, the 17-64 row tile no longer spills, and
row slabs write their output in place at decode. None of this changes the KL beyond the f32 rounding of the sums.

In V2 the gate projections as trellis lines add about 9% to the time to first token of a 1.6K-token prompt at Nano
and Tiny (two cards). The halves cost nothing we could measure. Small's activation modes (item 10) take about a
third off its prefill, at the accuracy cost that item states.

## Tools

`tools/vhead.py` builds the head's checkpoint, and now also takes a tied head. `tools/vhclass.py` makes a class file
for a model without a measured one, from a reference's token probabilities and the head's input Gram.
`tools/vembclass.py` makes the embedding's class file and `tools/vembed.py` its checkpoint. The rest of the pipeline
that makes these entries (calibration, V1's allocation and slabs, the V2 head classes and their row weights, the cost
measurement and its solver, the refits, the scale training, the chained convert) is not in this branch yet.
