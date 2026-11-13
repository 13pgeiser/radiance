# exl3i perf pass (w124, #164, 2026-11-12)

What the pass changed on `qc-exl3-v3-perf` (off `qc-exl3-v3` 42960d5), with the same stored bytes; how each change
is tested; what it measured on the RX 9070 XT (gfx1201, dad1: the R9700's chip and bus); what was tried and refuted;
what is left. Data and bench scripts: rad-exl3-mix `v3/bench/data/w124/` (README there has the per-shape tables).

## Commits

| commit | change | bit-exact? | test |
|---|---|---|---|
| 1406d75 | fractional / sub-1 lane plans from a compile-time table (`exl3i_plan_tab.h`) instead of `exl3i_plan()` per wave | yes | `exl3i_plan_tab_test` (host, every rate and lane) |
| 20740e4 | KS: the decode form (T ≤ 16) splits K across workgroups (~512), the last arriver of a 128-column block sums the slices in slice order and runs the epilogue | no (f32 order) | `test_ks` |
| ea3a9ea | DQ: the decode form on mul1i8 multiplies the grid index q, the step once after the sums | no (q·step exactly, not fp16(q·step)) | `exl3i_gpu_test` B |
| 3494a31 | DOT: T = 1 by `v_dot2_f32_f16` instead of a 16-row WMMA | no (f32 order) | `test_ks` DOT, `exl3i_gpu_test` B |
| 8d3f594 | R16 head row order: encoding version 3 (`/r16`), importer `rows=r16`, record dtype `EXL3I_DT_TILES_R16`, the epilogue stores output s at `exl3i_r16_row(s, N)` | yes (a store address) | `test_r16`, host H, `exl3quant_test` r16 |
| a7d1cf2 | A8 FUSE: the A8 GEMM's blocks decode their own weight tiles (claim / decode / wait counters) instead of a wdec8 pass (mul1i8); two passes for K > 8192 at M ≤ 512 (down at 512 rows: ×1.05 fused, from 768 ×0.92) | yes | `test_twopass` (planes and y byte for byte) |

Knobs (environment, benches only): `EXL3I_KSPLIT=<n>` (1: KS off), `EXL3I_KS_WG` (KS's workgroup target, 512),
`EXL3I_DEC_DOT=0` (WMMA at T 1), `EXL3I_A8_FUSE=0` (two passes); build: `EXL3I_DEC_Q=0` (no DQ), `EXL3I_DEC_PF`
(the decode form's load stages), `EXL3I_PLAN_RUNTIME=1` (the old plan).

## What decode was bound by

At T = 1 the old decode was flat in K: gate_up took ~300 µs at every rate from K0.5 to K4 (30–290 GB/s of codes on a
640 GB/s card). With the decode replaced by the raw words (`EXL3I_ABLATE_DECODE`) the same kernel is bandwidth-bound
at K4 (gate_up 555 GB/s): the time was the trellis decode's ALU (54 VALU a 16×16 tile at K4: hash 16, byte sums 8,
the int8-grid finish 24, extraction 6) plus a grid of N/128 workgroups (40 on down, 8 on attn_k / v). A deeper load
pipeline (PF 4 / 8) and VOPD pairing did nothing. The decode's ALU per value does not shrink with K, so below K4 the
GEMV cannot get faster with bytes on this codebook: after KS + DQ + DOT, integer K1–K3 run at 0.84–1.02 of K4's time
per shape, fractional rates at 1.03–1.12 (their bit-offset state extraction: ~9 VALU a tile more than K4's
byte-aligned perm) and sub-1 at 0.94–1.17 (the salts). An extraction-free hash (states hashed from the shifted word)
gave nothing.

## Results (9070 XT, interleaved A/B, 48 GDN : 16 attention layer mean)

- Decode (nt_pass), T 1, base → HEAD: K0.5 681 → 433, K1 607 → 372, K2 632 → 382, K2.5 671 → 431, K3 658 → 390,
  K4 628 → 397, K6.5 1013 → 630, K7 812 → 635 µs; T 4 K4 641 → 409, T 8 704 → 431. Per shape: down ×0.46–0.50,
  attn_k / v ×0.30, attn_o / ssm_out ×0.51–0.64, gate_up ×0.73–0.86 (K7 ×1.05: KS's 2-way split on the widest weight).
- Prefill (the A8 path: actq + decode + GEMM), M 2048: K0.5 ×0.889, K1 ×0.969, K1.5 ×0.896, K2 ×0.968, K2.5 ×0.899,
  K3 ×0.964, K4 ×0.949, K6.5 ×0.892, K7 ×0.927; M 512 ×0.70–0.90. From the plan table (fractional wdec8 ×0.45) and
  FUSE (×0.94–0.97 at M 2048).

## Whole model and e2e (R9700, box2, same engine build)

- Prefill KLD (golden-search27c-c, 67,932 positions, bf16 KV) equal to today's build to 10 digits at K0.125, K2.625,
  K3, K4.125, K6.25: the prefill changes (plan table, FUSE) are bit-exact.
- R16 heads: whole-model KLD with the R16 K4 i8 / K7 mul1 head 0.65177 / 0.65232 vs 0.65231 with the bf16 head (K2.625
  trunk); the donors' logits vs their dequantized weight at every vocabulary id rel rms 5e-4, argmax equal.
- Decode numerics (radiance's KLD needs 64-token chunks on this model, so through the server: greedy, top-20 logprobs,
  today vs dev): per-step KL median ~5e-6, tails from state drift; KS + DOT alone (an f32 reorder) and DQ alone give the
  same signature.
- Decode step, batch 1: K4.125 + K7 mul1 R16 head 32.4 ms (today's kernels with a bf16 head: 49.0; dev with it 34.3),
  K2.625 + K7 31.6, K6.25 + K7 46.7; IQR-V4 S (4.14 bpw, its drafter off) 25.7 ms on the same card. Breakdown of the
  K4.125 step (--profile-ops): trunk GEMVs 26.8 ms (~485 GB/s of codes; the 640 GB/s floor is ~20), head 2.8, GDN 1.1,
  attention 1.4, norms 0.6, other 1.8, gaps 4.0. Prefill e2e at 8k tokens 1390 → 1566 tok/s (IQR 2461).

## Refuted

- wdec8 / GEMM overlap on a second stream (the chunk cut in sub-chunks, events between): ×1.03–1.40 slower — the
  sub-chunk GEMMs lose efficiency and the waits cost more than the hidden decode while the GEMM fills the card.
- Decode prefetch depth 4 / 8 (no gain / slower: registers), VOPD on (no gain), the extraction-free hash (no gain).

## Left (proposals, not done)

- **Decode GEMV efficiency at K4** (the gap to IQR-V4: ~6 ms of trunk GEMV a step): the small weights (gdn_z, attn_o,
  ssm_out, attn_k / v) run at 140–385 GB/s against gate_up's 540: per-launch fixed costs (KS's last-arriver reduce, the
  epilogue's Hadamard, the GSCR rotation) and launch gaps; a layer-level fused decode (one launch for a layer's GEMVs)
  or a GEMV whose decode needs fewer VALU per value (int8 activations: a precision trade, judged relative).

- **Activation quantisation in the producer** (w112 P3 / P4, ~7% of the A8 path at M 2048): the norm / gated / attention
  producers write each consumer's rotated int8 plane (one per distinct `suh`), so the op skips actq. Needs an arch
  change in qwen35_exl3 and an exl3i interface change (pre-quantised activation operands). No format change.
- **Vision / DFlash2 in qwen35_exl3**: not ported, so the brief's e2e tests have nothing to run on (TODO items).
