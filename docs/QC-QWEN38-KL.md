# Qwen3.8-27B: KL-guided IQR quants (quant challenge entry)

The Small entry is ready to score. It is one container just under the Small class's 5.5-bit limit, at 5.4988 bits a
weight over the text plane:

- Checkpoint: [Ashlyn4202025/qwen3.8-27b-kl-iqr-small](https://huggingface.co/Ashlyn4202025/qwen3.8-27b-kl-iqr-small)
- Recipe: `data/recipes/q38-27b-kl-small.recipe`
- Model plugin: `qwen35_w8a8`, extended on this branch

The other size classes are not entered yet.

## Building and scoring it

Build this branch as usual for gfx1201. We scored the container with the challenge's command plus
`--max-num-seqs 16`:

    radiance --model qwen3.8-27b-kl-small.rad --tp 2 --kv-cache-dtype bf16 --tp-wire exact \
             --max-model-len 262144 --max-num-seqs 16 --kld-ref golden/public --kld-out report.json

We score every entry with `--max-num-seqs 16` on top of the challenge's command: at the default 256 the delta-net state (72 MiB a sequence) leaves the attention cache 163K tokens, under the 245K traces.
That flag is not specific to this entry: the container states what it needs (`act_group=32`, `act_two=1`, row slabs,
the head's classes). The GEMM to time is `gemm_iqr_tiled` at `i8a8h32x2`.

The branch sits on main at cfa6a668, just after 1.15.1, and has not been rebased onto 1.17.0. A stock 1.17.0 build
will not read this container: it has no 2^20-state forms, `tcq_x`, row slabs, `act_group` or `act_two`.

## What is in the container

The trunk is radiance's IQR computed trellis with its rotation, GPTQ and tail-biting runs. The entry changes how the
bits are spent and how the codes are searched:

1. **KL-weighted calibration.** GPTQ's Hessians mix the challenge's Gram with a Gram weighted by the KL's gradient at
   each linear's output, both from the calibration split.
2. **Widths by predicted KL, in quarter steps.** Each linear's KL is predicted at every width, and widths are chosen
   by a greedy knapsack. Quarter steps (`tcq_x`) store one to three rows of every four
   a bit wider, so a linear can sit between whole widths.
3. **A 2^20-state trellis on most lines.** The codes are searched by a beam (`tcq_beam=4096`, the M-algorithm, host and
   card give the same bytes) in place of the full Viterbi over 2^16 states. The computed code needs no table, so
   the extra states cost no bytes.
4. **Row slabs on `ffn_gate_up` and `ssm_inz`.** Rows are sorted by their output weight into three slabs about one
   width apart, as many up as down, and a gather restores the order (`radiance_slabs`).
5. **A row-weighted trellis search** (`tcq_hrow`). The search weights each row's error by its output weight.
6. **A vocabulary-weighted head.** This is 1.17.0's `logits_gemm_vocab`, ported to this base, with
   `data/vhead/q38-27b-vhead-5.0.cls`. The bits it frees over an int8 head are spent on the trunk. Its input is held
   at 16 bits as two int8 planes, as in IQR-V4.
7. **A bf16 scale a (row, 128) on `blk.0.ssm_out`.** Measured on all 64 `ssm_out` and `attn_output` projections, this was the
   one weight where that scale beat a quarter step for the same bits. The form is new at 2^20 states, and the
   32-column activation tile reads it.
8. **Finer int8 activations.** A scale per 32 columns (`act_group=32`) and a two-pass activation (`act_two=1`: hi and
   lo int8 codes through the int8 matrix cores, about 16 bits in effect). Trunk weights are decoded to int8.

The embedding is IQR-V3's table trellis at 5 bits. Each new form has cases in `r4d_selftest`, `quant_test` or
`quant_tcq_gpu_test`.

## Tools

`tools/vhead.py` builds the head's checkpoint, and now also takes a tied head. `tools/vhclass.py` makes a class file
for a model without a measured one, from a reference's token probabilities and the head's input Gram. The rest of the
pipeline that makes these entries (calibration, allocation, slabs, the chained convert) is not in this branch yet.
