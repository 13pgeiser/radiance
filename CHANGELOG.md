# Changelog

Releases of Radiance-DS4.1, the DeepSeek-V4.1-Flash fork of Radiance. Upstream Radiance's own changes
are in its repository.

## v1.1 (2026-11-15)

The first release under this name. It replaces `ds41-v2.0.0`. Published first on Radiance 2.0.0, then
rebased onto Radiance 2.1.0 the same day; the tag points at the 2.1.0 build. Both files give byte-identical
answers on the two builds at two and four cards; the speed numbers are from the 2.0.0 build.

- **Base:** Radiance 2.1.0 with the `deepseek41` plugin (upstream PR #266). Radiance 1.17 support has
  been removed from this repository.
- **What Radiance 2.1.0 brings:** new models (Recursive Flint, Meta Muse Glimmer 30B, Ling-3.0-tiny on
  `bailing_hybrid`), Breeze-TTS-2 voice cloning, `diagnose:` reports, the scheduler's
  `mixed-step-target-ms` and `scheduler.stuck-exit`, fixes (draft trees with the int8 KV cache, the
  expert loan, the mapped tier's page cache) and plugin ABI 40.
- **Two model files**, each served under its own id:
  - `deepseek-v4.1-flash` (alias `default`): `bakon3/DeepSeek-V4.1-Flash-1017-uncensored-rad` (GGUF, 2.83 bpw, uncensored).
  - `deepseek-v4.1-flash-exl3`: `mikoskinen/DeepSeek-V4.1-Flash-1017-exl3-2.25bpw-rad` (EXL3, 2.25 bpw). This needs the EXL3 expert kernels,
    ported from radiance-exl3 / r9700-exact-serving into `exl3/`.
  - LiveBench (100 questions): 86.2 and 86.5, a tie.
- **New configs:**
  - `ds41/tp2.yaml` and `ds41/tp4.yaml` list both models; a request that names the other one swaps it in.
  - `ds41/this-machine/` has the author's tuned files, one model a file, plus the opt-in
    `tp4-dspark.yaml`.
- **The DSpark drafter is usable.**
  - drafter_mx (`RADIANCE_DS41_DRAFTER_MX=1`) cuts its step from 35 to 20 ms with byte-identical
    output.
  - A q8_0 weight sidecar (`RADIANCE_WEIGHT_SIDECAR`, made with the new `rad-sidecar` tool) shrinks the
    drafter's dense weights.
  - Four-card GGUF on std14: decode 91.1 against 76.0, one user 82.2 against 74.5, four users 125.4
    against 158.1. It is opt-in for that reason.
- **Experimental and off by default:**
  - the W1 vocabulary walk (`RADIANCE_DS41_DSPARK_WALK`);
  - D7 depth-0 drafting, probe back-off and the lookup/drafter hybrid (`RADIANCE_DRAFT_*`);
  - the EXL3 decode forms (`RADIANCE_EXL3_*`);
  - the turnover-slot control (`RADIANCE_PLACE_TURNOVER`).
- **Carried over from ds41-v2.0.0:** the multi-row decode GEMV, the fp8 KV cache, the uneven expert split
  (`RADIANCE_EXPERT_SPLIT`) and the weighted all-reduce shards (`R4D_AR4_*`) for cards on unequal links.
- **Documentation:**
  - A new top-level README covers installation, models, configs, support, and every flag and feature
    added on top of Radiance 2.1.
  - Upstream's README is kept as `docs/RADIANCE.md`.
  - The tuning detail stays in `ds41/README.md`.
- **Model ids changed:** the GGUF model's id changed from `deepseek-v4.1-flash-uncensored` to
  `deepseek-v4.1-flash`. Clients that named the old id must use the new one or `default`.
- **Not tested:** LiveBench for the EXL3 file on this engine, and D7 with
  several users.

## ds41-v2.0.0 (2026-11-14)

The DS4.1 port moved to Radiance 2.0 (YAML configs), with the multi-row GEMV, the fp8 KV cache and the
four-card link-safe profile. It is superseded by v1.1.
