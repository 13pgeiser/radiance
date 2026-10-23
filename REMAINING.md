# M2XFP ("MXFP4v2") on radiance — work record + resume runbook

_Updated: 2026-10-23 00:25 — ALL THREE FINE-TUNES COMPLETE (400/400). Eval chain in flight; safe to power off anytime — resume below._

## STATE (2026-10-23 00:25) — training DONE, evaluation in flight
| Run | Train | Convert (HF ckpt at ~/models) | Pack+KL |
|---|---|---|---|
| MAIN | ✅ 400/400 | ✅ Qwen3.8-27B-PARO-M2XFP4-FT | in flight / redo if power lost |
| EXACT (FOLD=exact) | ✅ 400/400 | ✅/finishing …-FT-EXACT | pending |
| SEED1 | ✅ 400/400 | ✅/finishing …-FT-SEED1 | pending |
Night scripts persisted at `scripts/night/` (chain2.sh, lanes.tsv, gsm8k1.py, conc.py, ft-live.sh). /tmp copies die on reboot — use the persisted ones.

## RESUME TOMORROW (after boot, in order)
```bash
cd /home/zee/code/llm && task stop-llama-swap
# packs + KL for all three (idempotent; skips nothing, ~25 min/lane; one GPU each — hip2/4/0 are fine, hip3=W6600 never):
R=/home/zee/orca/workspaces/radiance/m2xfp
setsid nohup $R/scripts/night/chain2.sh MAIN 2 skip > /tmp/chain-M.log 2>&1 &      # convert already done -> skip
setsid nohup $R/scripts/night/chain2.sh EXACT 4 skip > /tmp/chain-E.log 2>&1 &     # skip IF its convert finished, else drop 'skip'
setsid nohup $R/scripts/night/chain2.sh SEED1 0 skip > /tmp/chain-S.log 2>&1 &
```
NOTE: chain2.sh's pack step needs `--draft /home/zee/models/hf/Qwen3.8-27B-DFlash2` added (edit the persisted copy first — the DF2 recipe's blk.64 = drafter needs it; discovered 00:20). Then read the three `/home/zee/models/rad/kld-{MAIN,EXACT,SEED1}-vs-bf16.json`, pick the lowest mean KL (baselines: RTN 0.0348, AWQ 0.0599), and for the winner run: df2 acceptance test, 30–60 min abort soak, GSM8K (scripts/night/gsm8k1.py against a serve of the winner container, port 39476, host binary pinned hip2). RTN GSM8K 200 = 92.5 %, conc 16× = 608 tok/s (the bars to beat/confirm).

## RESUME AFTER BOOT (in order) — v2, crash-aware
```bash
cd /home/zee/code/llm && task stop-llama-swap                    # cold-starts vLLM onto GPUs at boot
docker rm -f paro_s2_MAIN paro_s2_EXACT paro_s2_SEED1 2>/dev/null
mkdir -p /tmp/night   # /tmp is tmpfs — tooling must be recreated after every boot
cd /home/zee/code/vllm/ggz14/paroquant
# launch STAGGERED (90s apart — simultaneous 52G mmaps storm amdgpu SVM):
**hip2 = 0000:2c:00.0 is the newest R9700 — prefer it for the heaviest training/compute lanes. AMENDED 2026-10-23 00:40 (user): 0000:03:00.0 (trx pcie 1, hip0) is the LAST to use.** Order: hip2 → hip4 → hip1 → hip0. hip3 = W6600, never.
# (+90s)  same + PARO_HIP_VISIBLE=1 M2XFP4_FOLD=exact PARO_NAME=paro_s2_EXACT FT_RESULTS=/media/zee/ai/paro-out-ft-m2xfp4-exact OUT=Qwen3.8-27B-PARO-M2XFP4-FT-EXACT  > /tmp/ft-EXACT.log
# (+180s) same + PARO_HIP_VISIBLE=2 PARO_SEED=1    PARO_NAME=paro_s2_SEED1 FT_RESULTS=/media/zee/ai/paro-out-ft-m2xfp4-seed1 OUT=Qwen3.8-27B-PARO-M2XFP4-FT-SEED1 > /tmp/ft-SEED1.log
# watchdogs: recreate /tmp/night/watch-lane.sh (frozen-progress, phase-aware) + lanes.tsv; run one per lane
```
Watch: `watch -n 10 -c /tmp/ft-live.sh` (files %, bar, ETA, tripwire count, RAM).

## CRASH 2026-10-22 14:24 — amdgpu SVM workqueue lockup
Hard freeze, no OOM (0 hits), no GPU reset, no clean shutdown. Last kernel line: `workqueue: svm_range_restore_work [amdgpu] hogged CPU for >10000us 19 times`. Trigger: 3 concurrent torch FT processes (52 G mmap each) on the now-5-GPU box + a 4th radiance process probing devices. Mitigations in force: staggered lane starts; NO host radiance serve while lanes run (converts/serves go through docker with an explicit HIP pin); no 52 G pre-fault `cat`; kernel tripwire armed on `svm_range_restore_work|soft lockup`. If it recurs: drop to 2 lanes (SEED1 is the sacrificial one — MAIN + EXACT carry the quality story).

## GPU PREFERENCE (user, 2026-10-22 20:55)
**hip2 = 0000:2c:00.0 is the newest R9700 — prefer it for the heaviest training/compute lanes** on any future cold start or lane restart (current run keeps its placement mid-flight; a move re-pays ~1 h capture+replay). Order for new lanes: hip2 first, then hip4, hip1, hip0. hip3 = W6600, never.

## ROOT CAUSES FOUND TODAY (all evidence-backed — do not re-litigate)
1. **GPU wedges → driver resets** = LACT **−100 mV undervolt** under sustained load. Fixed by user at 11:00 (all R9700s 0 offset / 0 clock offset / 250 W). Zero resets since, across 3 concurrent FTs. **Do not re-undervolt while training.**
2. Rotation kernel is innocent: 2,597,710 isolated calls / 45 min / zero wedges (donor tensors, real shapes).
3. Fixed red herrings (real bugs, not the wedge): stale root-owned JIT cache (`docker run --rm -v /home/zee/.cache/paroquant:/c alpine rm -rf /c/torch_extensions`); `PARO_ROT_KERNEL`/`PARO_SEED` env now passed into docker (stage2.sh); container name parameterised (`PARO_NAME`); my leftover `attn_implementation: eager` in the staged config reverted to SDPA (it was a 2–5× brake); `rocm-smi` absent post-reboot → amd-smi fallback in gpu_guard.

## HARDWARE RULES
HIP devices **0, 1, 3 = R9700; 2 = W6600 (gfx1032, desktop) — never use**. amd-smi: same indices. LACT currently 0/0/250 W.

## COMPLETED AND VERIFIED (committed 12:46)
- m2xfp4 end-to-end: libquant quantiser (adaptive Sg-EM; `wide` is a no-op on real weights), gfx1201 WMMA kernels + host rows, arch wiring (`rad_block_dflash2.h:560`), spec/docs.
- RTN quality vs bf16 (32,367 pos): **KL 0.0348 / median 0.0121 / top-1 92.39 % / PPL 7.6976**; AWQ-MXFP4 0.0599/89.78 %; MXFP4-RTN excluded (kept).
- Stability: counters-in-scratch (m2/mx/fp8a8) + aql fences → 9,457-request soak, 0 faults.
- DFlash2 drafter m2xfp4: acceptance 62 % @2k → 52 % @32k; decode 156–160 tok/s; prefill ~2.5k tok/s.
- ParoQuant m2xfp4 grid (parity vs libquant), torch fallback rotation (≤1.6 ULP, never hangs), packer `tools/rad_pack_m2xfp4.py` + `Import::ParoM2`.
- Repos committed: radiance (codeberg hugypufy), vllm fork (github zedbytes), paroquant-src (local only — origin is upstream z-lab, no push rights).

## REMAINING
1. Finish the three FTs (MAIN ~5 h of layers left at ~5.8 min/layer after resume overhead; variants ~6.5 h).
2. Convert each at 400 files → pack (`tools/rad_pack_m2xfp4.py SRC --recipe data/recipes/q38-27b-paro-m2xfp4-df2.recipe --draft /home/zee/models/hf/Qwen3.8-27B-DFlash2 -o ...rad`) → serve → KL vs `kld-bf16` → pick winner (expect mean 0.030–0.032).
3. df2 re-bake with winner trunk; acceptance + 30–60 min abort soak; GSM8K 200 + concurrency sweep.
4. Long soak; MoE m2xfp4 (Flash-Next); activation Elem-EM (W4A4); block-parallel FT tooling (next FT ~2.5–3× faster).

## KEY PATHS
fp16 base /media/zee/ai/paro-stage/Qwen3.8-27B-fp16 (52 G, SDPA) · donor /home/zee/models/Qwen3.8-27B-PARO/model.safetensors · KL ref /home/zee/models/rad/kld-bf16 · containers /media/zee/ai · py-spy /src/.pyspy/bin/py-spy in-container
