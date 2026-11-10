# Qwen3.8-27B: KL-guided IQR quants (quant challenge entry)

The Nano, Tiny and Small entries are ready to score. Each is one container just under its class's limit:

| Class | Label | Bits a weight | Checkpoint | Recipe |
|---|---|---|---|---|
| Nano | KL-IQR-V1-3.00 | 2.9980 | [Ashlyn4202025/qwen3.8-27b-kl-iqr-nano](https://huggingface.co/Ashlyn4202025/qwen3.8-27b-kl-iqr-nano) | `data/recipes/q38-27b-kl-nano.recipe` |
| Tiny | KL-IQR-V1-4.00 | 3.9980 | [Ashlyn4202025/qwen3.8-27b-kl-iqr-tiny](https://huggingface.co/Ashlyn4202025/qwen3.8-27b-kl-iqr-tiny) | `data/recipes/q38-27b-kl-tiny.recipe` |
| Small | KL-IQR-V1-5.50 | 5.4988 | [Ashlyn4202025/qwen3.8-27b-kl-iqr-small](https://huggingface.co/Ashlyn4202025/qwen3.8-27b-kl-iqr-small) | `data/recipes/q38-27b-kl-small.recipe` |

Bits are counted over the text plane. The model plugin is `qwen35_w8a8`, extended on this branch. The Medium and
Large classes are not entered yet.

## Building and scoring them

Build this branch as usual for gfx1201. We scored each container with the challenge's command plus
`--max-num-seqs 16`:

    radiance --model qwen3.8-27b-kl-small.rad --tp 2 --kv-cache-dtype bf16 --tp-wire exact \
             --max-model-len 262144 --max-num-seqs 16 --kld-ref golden/public --kld-out report.json

At the default 256 sequences, the delta-net state (72 MiB a sequence) leaves the attention cache 163K tokens, under
the 245K traces. The flag is not specific to these entries. Each container states what it needs (`act_group`,
`act_two`, row slabs, the head's classes). The GEMM to time is `gemm_iqr_tiled`, at `i8a8hx2` for Tiny and Small and at
`i8a8h32x2` for Nano.

The branch sits on main at cfa6a668, just after 1.15.1, and has not been rebased onto 1.17.0. A stock 1.17.0 build
will not read these containers: it has no 2^20-state forms, `tcq_x`, row slabs, `act_group` or `act_two`.

## What is in the containers

The trunk is radiance's IQR computed trellis with its rotation, GPTQ and tail-biting runs. The entries change how the
bits are spent and how the codes are searched:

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
   `data/vhead/` (a 4-bit mean for Nano and Tiny, 5-bit for Small). The bits it frees over an int8 head are spent on
   the trunk. Its input is held at 16 bits as two int8 planes, as in IQR-V4.
7. **A bf16 scale a (row, 128) on Small's `blk.0.ssm_out`.** Measured on all 64 `ssm_out` and `attn_output`
   projections, this was the one weight where that scale beat a quarter step for the same bits.
8. **Two-pass int8 activations.** Each activation value is coded twice, as its int8 code and as its residual at a
   254th of the scale (`act_two=1`, about 16 bits in effect), at a scale per 128 columns for Tiny and Small
   (`act_group=128`) and per 32 for Nano (`act_group=32`). Both pass through the int8 matrix cores into one f32 sum.
   Trunk weights are decoded to int8.

The embeddings are IQR-V3's table trellis, at 2 bits for Nano, 3 for Tiny and 5 for Small. Each new form has cases in
`r4d_selftest`, `quant_test` or `quant_tcq_gpu_test`.

## Speed

The IQR GEMMs are tuned for these entries: the two passes at a scale per 128 run on the one-pass tile over twice the
columns, the prefill tile's folds are scheduled apart from the matrix steps, the 17-64 row tile no longer spills, and
row slabs write their output in place at decode. None of this changes the KL beyond the f32 rounding of the sums.

## Tools

`tools/vhead.py` builds the head's checkpoint, and now also takes a tied head. `tools/vhclass.py` makes a class file
for a model without a measured one, from a reference's token probabilities and the head's input Gram. The rest of the
pipeline that makes these entries (calibration, allocation, slabs, the chained convert) is not in this branch yet.
