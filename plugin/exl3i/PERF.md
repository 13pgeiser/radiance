# exl3i perf pass (w124, #164, 2026-11-12 / 13)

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
| d517103 | FUSE opt-in (`EXL3I_A8_FUSE=1`): built with ROCm 7.14 / AMD clang 23 it hangs the R9700 on its first launch (below) | — | `test_twopass_fuse` (CMake, FUSE on) |
| 128d363 | AQ, interface version 3: `exl3i_actq` (the A8 quantiser for up to four consumers of one x, packed rows `[planes][K]` int8 + `[planes][K/128]` f32) and the dense op's optional `aq` operand (`aq_plane` / `aq_planes`): the A8 GEMM reads the producer's planes and runs no actq | yes (the planes are the op's own) | `test_aq` (planes vs the host reference; y with aq vs quantising itself), host L |
| 8c3ba37 | AQ producer stages: `exl3i_actq` `pre` = rmsnorm / silu_mul / mul (+ optional `h`), the value quantised being libr4d's unfused op's bf16 output (its arithmetic copied); a launch given aq below the A8 threshold is refused | yes | `test_aq` against libr4d's own `rmsnorm_bf16` / `silu_mul_bf16` / `mul_bf16` + actq: 0 bytes differ |
| e12c2bf | `exl3i_actq` layout hooks: its s0..s3 stored as exl3i_dense stores suh (`exl3i.f16.vec`) — a weight is stored once | — | host L |
| 1aa18de | qwen35_exl3 AQ: GDN norm → qkv / z (+ h for a / b), attention norm → qg / k / v, gate mul → o, MLP norm → gate_up, silu_mul → down, from 512 rows (`QWEN35_EXL3_AQ=0` off) | yes | `qwen35_exl3_test` test_aq (sites, planes, steps at 16 / 1024 rows, lint) |
| 8afc1fc, a3799b5, ae909bf | qwen35_exl3: the vision tower and the DFlash2 drafter (stock radiance's blocks; below); media only when the container carries the tower's weights; the probe maps nothing | — | `qwen35_exl3_test` test_media_and_dflash2 |

Knobs (environment, benches only): `EXL3I_KSPLIT=<n>` (1: KS off), `EXL3I_KS_WG` (KS's workgroup target, 512),
`EXL3I_DEC_DOT=0` (WMMA at T 1), `EXL3I_A8_FUSE=1` (FUSE on; off by default since d517103), `QWEN35_EXL3_AQ=0` (the
arch's AQ off); build: `EXL3I_DEC_Q=0` (no DQ), `EXL3I_DEC_PF`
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

## AQ: the producer writes its consumers' int8 planes (#164 scope 2)

The A8 path quantised each consumer's input itself (`actq`: rotate with the weight's suh, absmax per 128, int8), reading
the producer's bf16 output once per consumer. `exl3i_actq` with `pre` folds the producer in: one launch computes the
norm / silu_mul / gate product exactly as libr4d does (byte-identical bf16 values), rotates them with each consumer's
suh and writes every consumer's plane; the dense ops read their planes (`aq`) and skip actq. Prefill only (≥ 512 rows);
decode issues as before. Planes byte for byte the unfused path's, so the outputs do not change at all.

- Kernel (9070 XT, K4 mul1i8, T 2048, producer + consumers, unfused → fused, round robin): attn norm→qg/k/v −6.7%,
  GDN norm→qkv/z −5.0%, MLP norm→gate_up −2.8%, silu_mul→down −11.5%, gate mul→o −12.9% (T 512: −1 to −13%; T 4096
  −2 to −14%). A shared quantiser alone (no producer folded in) saved 0–5%: the fold is what pays.
- Whole model (R9700, golden cut13, bf16 KV, act a8g128 on all 336 trunk weights): KLD rows byte-identical between today's
  kernels, dev with AQ off and dev with AQ on at K2.625 (0.291513), K4.125 (0.079819) and K6.25 (0.028256).
- e2e prefill (K4.125 A8, tok/s, two interleaved rounds): 8k today 2215 / 2181, dev AQ off 2282 / 2280, AQ on 2299 /
  2295; 32k today 2047 / 2037, off 2119 / 2116, on 2130 / 2128 — AQ +0.7% e2e, well under the kernel-level savings (the
  rest of a prefill step was not broken down). Decode C 1: today 47.5, dev 34.6 ms with or without AQ.
- The act f16 containers (every earlier e2e number here) never take the A8 path; with a8g128 on the trunk prefill is
  2290 tok/s at 8k against the f16 path's 1566 (IQR-V4 S 2461).

## Vision and DFlash2 in qwen35_exl3 (#164 scope 3)

Stock radiance's blocks, unchanged, over the exl3 trunk: the vision tower (`rad_block_vit.h`, bf16; declared through its
own weight gate, so a text-only container keeps serving text) and DFlash2 (`rad_block_dflash2.h`: qwen35_fp8's
declare_dflash2, the trunk's taps at layers 5 19 33 47 61, the drafter passes, `rad_arch_probe` for its fixed depth 7).
No core change. Packed on box2: K4.125 trunk (act a8g128) + the tower + incoai/Qwen3.8-27B-DFlash2 (rev 015e795) with
IQR-V4 S's drafter encodings (MXFP4 linears, u2 head); served by radiance 1.17.0 (the frozen source) built with
FFmpeg 7.1.1 (box2's install has no media decoder and refuses every image).

- **Trunk untouched:** text KLD of that container with today's kernels and with dev (AQ on, tower + drafter declared):
  rows byte-identical (0.077012).
- **Images (9 prompts: photos, a dashboard screenshot, synthetic colour fields; greedy, 64 tokens):** answers correct
  (portrait in U.S. Navy uniform, herring gull, stone cottage, the dashboard's panels, the 2 × 2 red / green / blue /
  white grid, a wide red strip) and the same prompt token counts as IQR-V4 S (stock path). Against IQR (top-20 logprobs,
  steps before the first different token): per-step KL median 1.0e-3 on images vs 5.8e-4 on text (means 0.020 / 0.016):
  the two trunks' difference, no extra from the image path. The stock bf16 reference (layer_offload on one card)
  segfaulted on its first image request, so the KLD against bf16 is not measured.
- **DFlash2 (spec on vs off, same server build):** temp-0 output identical to the end on 8 / 8 text prompts (512 / 512
  tokens); on images 6 / 9 (per-step KL median 6.6e-6: near-tie flips, verify steps run 8 rows through other kernels
  than T 1 — stock IQR's own drafter: 7 / 8 text, 7 / 9 images). Acceptance 34.8% of drafted tokens (IQR's drafter on
  its trunk 38.8%), ~3.4 tokens a step at C 1 (IQR ~3.9). Step time with speculation: pending (600-token requests ended
  inside dstep's window; the 2400-token rerun was stopped for the report).
- **VRAM (static weights, per card):** text container 14.11 GiB; + the tower 0.86 GiB (879 MiB); + the drafter 1.55 GiB
  (IQR's the same 1.55 GiB).

## FUSE hangs the R9700 when built with ROCm 7.14 (open)

The first whole-model A8 run (box2, K4.125 a8g128) hung the card in `exl3i_a8_gemmd_kernel` on the first prefill launch;
today's kernels (no FUSE) scored the same container. Reproduced outside the engine with box2's toolchain (ROCm 7.14.1
pip SDK, AMD clang 23): `test_twopass` and `bench_aq2` at qg's shape (M 512, N 12288, K 5120, grid 4 × 96), K4 and
K4.125 alike. Instrumented (each block's stage in host-mapped memory): all 96 resident blocks claim and decode their
strip; then in some blocks two of the eight waves never pass the fence after the decode (a release-only agent fence the
same), so the barrier and the tile's counters never complete. The source built with dad1's ROCm core-10.1 / clang 24
passes every test. The kernel spills 3 VGPRs under clang 23 (16 B / lane; the two-pass GEMM spills 12 B and runs).
FUSE is opt-in until understood: a GPU hang outweighs ×0.94–0.97.

## Refuted

- wdec8 / GEMM overlap on a second stream (the chunk cut in sub-chunks, events between): ×1.03–1.40 slower — the
  sub-chunk GEMMs lose efficiency and the waits cost more than the hidden decode while the GEMM fills the card.
- Decode prefetch depth 4 / 8 (no gain / slower: registers), VOPD on (no gain), the extraction-free hash (no gain).

## Left (proposals, not done)

- **Decode GEMV efficiency at K4** (the gap to IQR-V4: ~6 ms of trunk GEMV a step): the small weights (gdn_z, attn_o,
  ssm_out, attn_k / v) run at 140–385 GB/s against gate_up's 540: per-launch fixed costs (KS's last-arriver reduce, the
  epilogue's Hadamard, the GSCR rotation) and launch gaps; a layer-level fused decode (one launch for a layer's GEMVs)
  or a GEMV whose decode needs fewer VALU per value (int8 activations: a precision trade, judged relative).

- **AQ for ssm_out** (behind the GDN gated norm, a core op) and the head: still quantise for themselves.
- **FUSE under ROCm 7.14**: find the hang (above) before turning it back on.
