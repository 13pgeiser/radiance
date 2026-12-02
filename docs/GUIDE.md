# User & Operator Guide

This guide covers installing, configuring, tuning, querying and operating Radiance. For multi-model fleet scheduling see [`docs/MULTIMODEL.md`](MULTIMODEL.md); for CLI tools see [`docs/TOOLS.md`](TOOLS.md); for Docker see [`docs/DOCKER.md`](DOCKER.md).

---

## 1. Install & Build

### Docker (Recommended)

```sh
docker pull stilldeadcode/radiance
git clone https://codeberg.org/StillDeadcode/radiance.git
cp -r radiance/deploy/compose ~/radiance-compose && cd ~/radiance-compose
cp .env.example .env
docker compose -f tp2.yaml up -d
```

See [`docs/DOCKER.md`](DOCKER.md) for standalone `docker run` flags, seccomp profiles and custom `GPU_TARGETS`.

### From Source

Requires Linux, git, CMake 3.21+, Ninja, C++20 (tested with ROCm 10.1's `clang`), and ROCm 10.1 or 7.2 for GPU kernels.

```sh
./build.sh                                                # attached GPUs + fast tests
./build.sh --no-hip                                       # CPU host backend only (libavx)
cmake -S . -B build -G Ninja -DRAD_GPU_TARGETS='gfx1201'  # cross-compile
```

To install into a prefix (which bakes in the default plugin search path):

```sh
cmake -S . -B build -G Ninja -DCMAKE_INSTALL_PREFIX=/opt/radiance
cmake --build build && cmake --install build
```

When running directly from a build directory, point `RADIANCE_HOME` at the plugins:

```sh
export RADIANCE_HOME=$PWD/build/radiance_home
```

> **ROCm 10.1 note:** LLVM 24's VOPD pairing is disabled by default for build determinism; the Docker image patches LLVM and enables `-DRAD_HIP_VOPD_REPEATABLE=ON`.

---

## 2. Configuration (`radiance.yaml`)

Radiance takes a single YAML file:

```sh
radiance --config radiance.yaml --check   # validate and print resolved config
radiance --config radiance.yaml           # serve
```

Pre-2.0 CLI flags are rejected with their YAML equivalent; use `rad-yaml <flags> > radiance.yaml` to convert them.

### Minimal Single-Model Config

```yaml
server:
  host: 0.0.0.0
  port: 8000
  api-key-env: RADIANCE_API_KEY

memory:
  gpu-headroom-mib: 96

models:
  qwen3.8-27b:
    model: /srv/models/rad/qwen3.8-27b-iq8r-dflash.rad   # or HF repo id: StillDeadcode/...
    tp: 2
    max-num-seqs: 32
    max-model-len: 200000
    kv-cache-dtype: i8
```

`model` accepts a local `.rad` container, an unquantised Hugging Face checkpoint directory, or a Hugging Face repo ID (fetched via `scripts/hfget.sh` into `server.download-dir`, defaulting to `~/.cache/radiance/hf`).

### Key Reference

Run `radiance --help` for the complete schema. Most commonly used keys:

#### `server:`
| Key | Default | Purpose |
|---|---|---|
| `host`, `port` | `127.0.0.1`, `8000` | Listen address and port |
| `api-key` / `api-key-env` | none | Require `Authorization: Bearer` or `X-Api-Key` (except `/health`, `/ping`, `/`) |
| `radiance-home` | install prefix | Colon-separated plugin search paths (`kernels/`, `architectures/`, `quantizers/`) |
| `kernels` | all found | Comma/colon-separated kernel library load order (first wins) |
| `download-dir` | `~/.cache/radiance/hf` | Cache directory for Hugging Face repo IDs |
| `log` | `info` | `info`, `debug` or `trace` |
| `max-body-mib` | `512` | Max HTTP request body (base64 images/video) |
| `allow-host`, `trusted-proxy` | — | Loopback Host allowlist and proxy CIDR list for `X-Forwarded-For` |
| `no-cors` | `false` | Disable CORS headers |
| `live` | `false` | Live terminal status view |

#### `memory:` and `cards:`
| Key | Default | Purpose |
|---|---|---|
| `cards` | `all` | `all` or card index list `[0, 1]` |
| `gpu-headroom-mib` | `96` | VRAM left free per card (mutually exclusive with `gpu-memory-mib`) |
| `gpu-memory-mib` | auto | Fixed VRAM budget per card |
| `host-mib` / `host-headroom-mib` | auto / `4096` | Pinned host RAM cap or reserve left for OS |
| `disk-tier` | none | Directory for prefix-cache disk tier and parked models |
| `queue-reserve` | `8` | Hardware queues reserved per card (`1..24`, ~41 MiB each) |
| `pinned-numa-node` | nearest card | NUMA node preference for pinned host pools |

#### `scheduler:` (fleet & concurrency)
| Key | Default | Purpose |
|---|---|---|
| `max-in-flight` | `0` (unlimited) | Live global cap on concurrent in-flight requests (also per-model & `POST /admin/max-in-flight`) |
| `swap-hold` | `0s` | Hold a busy model resident for at least this duration before swapping |
| `load-timeout`, `drain-timeout` | `300s`, `30s` | Worker load and drain timeouts |
| `warm-up` | `true` | Warm models at load |

#### `models.<id>:` (per-model keys)
| Key | Default | Purpose |
|---|---|---|
| `model` | required | Path to `.rad` container, HF checkpoint dir, or HF repo ID |
| `tp` | `1` | Tensor-parallel world size (`1`, `2`, `3`, `4`, `8`) |
| `tp-wire` | `exact` | `exact` or `wht6` (lossy int8/WHT6 all-reduce above `tp-wire-min-kb`) |
| `max-model-len` | model max | Maximum context length in tokens |
| `max-num-seqs` | `32` | Maximum concurrent sequences (reduce to `4`–`8` on large hybrid/MoE models) |
| `max-num-batched-tokens` | `8192` | Prefill chunk budget per step (`2048`–`4096` typical for large models) |
| `kv-cache-dtype` | `bf16` | `bf16`, `i8`, `i6r` (rotated 6-bit), `i4r` (rotated 4-bit), or `fp8` |
| `state-cache-dtype` | `f32` | `f32` or `f16` for linear-attention / delta-net recurrent state |
| `placement` | `auto` | `auto`, `vram`, or `expert_tiered` (heat-driven MoE expert offload) |
| `host-pool-mib` | auto | Total pinned host RAM for tiered weights (split evenly across ranks) |
| `weights-disk-tier` | `false` | Stream cold weights from disk (for models larger than VRAM + RAM) |
| `vision-tower-placement` | `auto` | Set `ram` to keep vision/audio encoders in host RAM and free VRAM for KV |
| `num-speculative-tokens` | `auto` | Draft depth (`0` disables drafter; `auto` uses container's drafter) |
| `draft-window` | `fixed` | `fixed` or `adaptive` speculative window |
| `draft-coupling` | `false` | Enable `plugin/spechub` maximal-coupling verification |
| `spec-ngram` / `spec-ngram-max` | `0` | Prompt-lookup n-gram drafting |
| `prefix-cache-mib` | auto | Host RAM budget for evicted prefix-cache blocks & checkpoints |
| `checkpoint-interval` | `2048` | Token interval between linear-attention state checkpoints |
| `kv-resident` / `kv-host-tokens` | off | Host-authoritative KV streaming bounds ([`docs/KV-STREAMING.md`](KV-STREAMING.md)) |
| `rope-scaling` | container | Runtime YaRN override: `yarn:FACTOR[:ORIG]` ([`docs/YARN.md`](YARN.md)) |
| `override-chat-template` | container | Path to a custom `.jinja` chat template |
| `chat-template-kwargs` | `{}` | Default template kwargs (e.g. `{"enable_thinking": false}`) |
| `lora` / `max-loras` / `max-lora-rank` | off | Runtime PEFT LoRA adapter slots ([`docs/LORA-ROTATED.md`](LORA-ROTATED.md)) |
| `control-vector` | off | Steering vector file(s) (`project`, `add`, or `cast` auto-router); up to 3 stacked manual slots |
| `weight-sidecar` | none | Sidecar `.rad` overriding selected weights (`rad-sidecar`) |
| `expert-profile` / `expert-pin-top` | none | Pin hottest decode experts resident in VRAM |
| `expert-split` | even | Uneven per-rank expert counts for asymmetric PCIe links |
| `temp`, `top-p`, `top-k`, `min-p` | model | Default sampler parameters |
| `debug-graph`, `debug-selection`, `debug-placement` | `false` | Print resolved graph/kernels/placement and exit |

---

## 3. Tuning Essentials

- **KV Cache Compression:** `kv-cache-dtype: i8` halves KV VRAM with negligible quality loss; `i6r` and `i4r` (rotated 6-bit/4-bit) compress further for very long contexts. On hybrid models (Qwen3.5/3.8, GLM, Nemotron), lowering `max-num-seqs` (e.g., `8` instead of `32`) frees substantial VRAM held by per-sequence recurrent state.
- **Large MoE Models (`placement: expert_tiered`):** Routed experts spill into `host-pool-mib` (pinned RAM) and hot experts migrate into VRAM dynamically. Note that the `amdgpu` driver limits total pinned memory to roughly `RAM - RAM/64 - 1.5 GiB`. Use `expert-profile` + `expert-pin-top` to keep decode-hot experts resident.
- **Long Context & Prefix Caching:** Full-attention blocks are content-hashed for prefix reuse; linear-attention states are checkpointed every `checkpoint-interval` tokens. For contexts exceeding VRAM KV capacity, configure `kv-resident` / `kv-host-tokens` ([`docs/KV-STREAMING.md`](KV-STREAMING.md)).
- **Prefill Chunking:** `max-num-batched-tokens` caps tokens per step. Larger chunks (`2048`–`4096`) amortize host-tiered expert transfers during prefill; smaller chunks reduce inter-token latency for concurrent decode streams.
- **Speculative Decoding:** Containers with bundled DFlash2, MTP, DSpark or LiliCorr drafters activate automatically (`num-speculative-tokens: auto`). Set `num-speculative-tokens: 0` to disable, or `draft-window: adaptive` for workloads with variable acceptance rates.
- **Multi-Card TP:** `tp: 2`, `3`, `4` and `8` are supported (see [`docs/TP3.md`](TP3.md) for arbitrary world sizes). `tp-wire: wht6` reduces all-reduce traffic on PCIe links.
- **Runtime LoRAs & Control Vectors:** Load LoRAs via `lora:` in YAML or `POST /v1/load_lora_adapter`, then address them as `"model": "<base>:<adapter>"`. On rotated W8A8 trunks, see [`docs/LORA-ROTATED.md`](LORA-ROTATED.md). Control vectors support live updates via `/admin/control-vectors`, up to 3 ordered manual slots per request (`"control_vector": ["slot1", "slot2", "slot3"]`), and native GPU **CAST v2 auto-routing** (`mode: "cast"`).
  - *Per-request selection with CAST & conditional projection:* When a CAST package is loaded, omitting `control_vector` (with `control-vector: on`), `true`, `"auto"`, or `"default"` activates CAST; `false` runs pure stock; naming manual slots runs only those slots; and `["auto", "auto-refusal"]` composes CAST with one or more manual or conditional `project` slots in the same pass with independent per-sequence latched state. Clients that cannot add custom JSON body fields (e.g., Pi / Copilot / IDE proxies) may send the optional HTTP header **`X-Control-Vector`** (allowed by CORS on `/v1/chat/completions`, `/v1/completions`, `/v1/responses`, and `/v1/messages`): `"true"`/`"1"`/`"on"`, `"false"`/`"0"`/`"off"`, a single slot name (`"auto"`, `"refusal"`), or a comma-separated stack of up to 3 slot names (`"auto, auto-refusal"`). An explicit non-null `"control_vector"` in the JSON body always takes precedence over the header.
  - *Unconditional vs. conditional `project` slots (Lee et al. 2024 CAST-style gating):* Any `mode: "project"` control vector (via sidecar `<stem>.json`, `POST /admin/control-vectors`, or `POST /admin/control-vectors/:name`) defaults to unconditional directional ablation (`condition_layer: -1`, zero overhead). Setting optional `"condition_layer"` (`1..n_layers-1`), `"condition_threshold"` (`tau` in `[-1.0, 1.0]`), and optional `"condition_invert"` (`false` ⇒ activate when `cos >= tau`; `true` ⇒ activate when `cos <= tau`) gates projection per sequence on the last prompt token at `condition_layer`: it computes `cos(h_avg - mu, c_hat)` against optional GGUF tensors `condition.w` (`[n_embd]` or `[hc * n_embd]`) and `condition.mu` (`[n_embd]`) — defaulting cleanly to the slot's own `direction.<condition_layer>` when `condition.w` is omitted — latches `proj_active[slot]`, leaves inactive sequences bit-identical (`0.0` perturbation), and logs `cond_proj slot=... score=... tau=... active=0|1` under `RADIANCE_CAST_TRACE=1`.
  - *CAST v2 package format (`<stem>.gguf` + `<stem>.json`, up to 32 MiB):* GGUF tensors `router.mu [n_embd]`, `router.w [n_embd, n_routes]`, and per-layer pre-scaled `direction.<l> [n_embd, n_experts]` (broadcast to all streams) or `[hc * n_embd, n_experts]` (native per-stream steering on `hc > 1` multi-stream architectures such as Qwen4-Exp `hc=4`; standalone manual `project`/`add` GGUFs likewise accept `[n_embd]` or `[hc * n_embd]`). JSON `"mode": "cast"` with a `"cast"` object:
    - Core routing: `router_layer`, `n_routes` (`1..16`), `n_experts` (`1..16`), `router_bias`, `route_map` (`[think_early, think_late, output]` expert indices per route, `-1` = stock), `route_names`, `expert_names`, `min_margin`.
    - Phase & timing: `think_after` (early→late split), `think_ramp_start` / `think_ramp_end` (delayed linear steering ramp over reasoning tokens), `prefill_out_boost` (scale multiplier for Thinking-OFF decode token 0 on post-router layers), `prefill_suffix_k` (`0..4096`, default `0`; when `> 0`, steers the final `K` uncached prefill tokens `pos >= prompt_len - K` on post-router layers using the freshly-latched route while leaving shared prefix tokens `< prompt_len - K` bit-exact unmodified for prefix-cache sharing), `reroute_on_think_close` (re-latch route when `</think>` closes before answer generation).
    - Continuous / dynamic routing: `soft_margin` (linear confidence scaling `clamp((score - min_margin) / soft_margin, 0, 1)`), `per_token_route` (unthrottled race-free per-token routing on every decode step), `top2_min_score` + `top2_compat` (optional dynamic top-2 route blending gated by a precomputed pairwise compatibility bitmask of route indices or names).
    - CAST v3+ runtime upgrades (zero ABI break, 100% backward compatible with v1/v2 GGUFs):
      - Per-stream steering geometry: `inject_mode` / `expert_inject_mode` (`"additive"` | `"norm_preserving"` | `"clamped_norm_preserving"`) and `target_proj` (scalar, per-expert array, or per-layer `target_proj.<l>` GGUF tensor).
      - Rank-R subspace OOD router abstention: optional `router.ood_basis [n_embd, R]` (`F32`/`F16`, `R <= 128`) + `ood_max_dist` (abstains cleanly to stock when residual distance $d_{\text{OOD}}(z) > \tau_{\text{OOD}}$; logged with `ood_dist` & `abstained` under `RADIANCE_CAST_TRACE=1`).
      - Commit-only speculative-rollback-exact Leaky-PID multi-gate: optional `gate.w [n_embd, K]`, `gate.b [K]`, `gate.dir.<l>` (or `expert_idx`), and `token_gates` (`K <= 4`: `kp`, `ki`, `kd`, `gamma`, `i_max`, `u_max`, `threshold`, `phase_mask`, `expert_idx`, `inject_mode`, `target_proj`). `hc_token_gate_eval` keeps committed state strictly read-only during speculative verify; only `Engine` commits accepted rows (`0..so.accepted[i]`) after `sched_.commit(res)`.
      - Opt-in Stage-2 zero-KV `</think>` sampler logit-bias exit (`"cast": { "think_exit": { ... } }`, default `enabled: false` = zero overhead & zero prefix-cache salt change): supports `think_close_token` (auto-inferred from the model's `</think>` token when `< 0`), `min_think_tokens` hard floor (never fires below it), optional Leaky-PID trigger (`pid_gate_index`, `pid_threshold`, `pid_full`; `-1` disables PID coupling), optional absolute ceiling (`max_think_tokens`), optional adaptive per-request reserve (`reserve_output_tokens`, smoothly ramping at `max_tokens - reserve_output_tokens - ramp_tokens`), `ramp_tokens`, `bias_start`, and `bias_max`. Auto-disables immediately once `</think>` is committed, never mutates residual hidden states or KV cache, never overrides `-inf` grammar masks, and stays rollback-exact under speculative decoding.
      - Per-effort Stage-2 override (`"cast": { "think_exit_by_effort": { "low": {...}, "medium": {...}, "high": {...}, "xhigh": {...} } }`): each effort level inherits omitted fields from base `think_exit` and applies per-request based on the resolved `reasoning_effort` (falling back to base `think_exit` when omitted or unmapped), with zero KV prefix-cache salt change.
  - **Native C++ KV-Shared Parallel Test-Time Compute (TTC):** Strictly opt-in (`off` / `N=1` by default, zero Python proxy, zero `exec()`). Configure via CLI or `fleet.yaml` model flags:
    - `max-ttc-seqs` (default `0` = auto `2 * max-num-seqs` when TTC is enabled, else `max-num-seqs`): expands only the lightweight decode slot pool (`Scheduler`/`BatchBuilder`/`Sampler`) for shared-prefix TTC branches without multiplying prompt KV cache reservations.
    - `ttc-default-mode` (`off` | `auto` | `math` | `general`), `ttc-max-n` (`1..16`, default `1`), `ttc-elastic` (default `true`), `ttc-early-cancel` (default `true`), and `ttc-route-n` (`N0,N1,...` or YAML list `[1, 3, 1, ...]`, overriding `.control-vector.json` `cast.ttc_route_n` so TTC branch count is driven directly by the CAST prefill router rather than thinking level).
    - Per-request overrides via JSON `"ttc": { "n": 3, "mode": "auto", "elastic": true, "early_cancel": true }` or CORS-allowed HTTP headers `X-TTC-N`, `X-TTC-Mode`, `X-TTC-Elastic`, `X-TTC-Early-Cancel` (JSON takes precedence; auto-bypasses to `N=1` on tool-calling requests, non-chat endpoints, multi-choice `n>1`, or internal judge calls).
    - Elastic `N` admission smoothly steps `N` down under live scheduler concurrency and KV free-page pressure; `math` mode triggers instant early cancellation of still-running sibling branches as soon as a strict majority (`>= N/2 + 1`) agrees on the normalized `\boxed{...}` / `FINAL ANSWER:` result, falling back to a 1-shot non-recursive internal Verification Judge (math ties) or Listwise Critic (`general`/`code`). Telemetry is returned in `X-TTC-Effective-N`, `X-TTC-Strategy`, `X-TTC-Cancelled`, `X-TTC-Winner`, and `X-TTC-Judge-Calls` (or `: ttc-meta` SSE comments when `stream: true`).
  - *Published packages:* Verified CAST packages and specialist vectors (Apache-2.0) are published at [rkcth/Radiance-Control-Vectors](https://huggingface.co/rkcth/Radiance-Control-Vectors).

---

## 4. HTTP & WebSocket API

### Endpoints Overview

| Category | Endpoints |
|---|---|
| **Chat & Completions** | `POST /v1/chat/completions` (+ `/input_tokens`), `POST /v1/completions`, `POST /v1/responses` (+ `/input_tokens`), `GET /v1/models`, `GET /v1/models/*id` |
| **Anthropic Messages** | `POST /v1/messages`, `POST /v1/messages/count_tokens` |
| **llama-server Compat** | `POST /completion`, `POST /completions`, `POST /infill`, `POST /apply-template`, `GET /props` |
| **Embeddings & Rerank** | `POST /v1/embeddings`, `POST /v1/rerank` |
| **Decision Models** | `POST /v1/systemone`, `POST /v1/decisions` |
| **Images** | `POST /v1/images/generations`, `POST /v1/images/edits` |
| **Audio (TTS, ASR, Live)** | `POST /v1/audio/speech`, `WS /v1/audio/speech/stream`, `POST /v1/audio/transcriptions`, `WS /v1/realtime` |
| **Video** | `POST /v1/videos`, `GET /v1/videos`, `GET /v1/videos/:id`, `DELETE /v1/videos/:id`, `GET /v1/videos/:id/content` |
| **3D Shapes** | `POST /generate`, `POST /send`, `GET /status/:uid` |
| **Tokenizer & LoRA** | `POST /tokenize`, `POST /detokenize`, `GET /get_tokenizer_info`, `GET /v1/loras`, `POST /v1/load_lora_adapter`, `POST /v1/unload_lora_adapter`, `POST /v1/loras/validate` |
| **Health & Metrics** | `GET /health`, `GET\|POST /ping`, `GET /load`, `GET /version`, `GET /server_info`, `GET /metrics` (Prometheus), `GET /` (`/dashboard`), `GET /stats`, `GET /graph`, `GET /sessions`, `GET /history` |
| **Admin & Fleet** | `GET /diagnostics`, `POST /reset_prefix_cache`, `POST /admin/max-in-flight`, `GET\|POST /admin/control-vector[s]`, `DELETE /sessions[/:label]`, `GET /admin/fleet`, `POST /admin/reload`, `POST /admin/models/:name/:action` |

*(Chat, embeddings, images, models, rerank, audio and responses routes are also available without the `/v1` prefix.)*

### Quick Examples

**Chat with thinking toggle and tool calls:**
```sh
curl -s localhost:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "qwen3.8-27b",
  "messages": [{"role": "user", "content": "Explain ReBAR in two sentences."}],
  "chat_template_kwargs": {"enable_thinking": false},
  "max_tokens": 128
}'
```

**Multimodal input** (images/video/audio must be `data:` URLs — remote URLs are refused to prevent SSRF):
```json
{"role": "user", "content": [
  {"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}},
  {"type": "text", "text": "Describe this image."}
]}
```

**Image generation:**
```sh
curl -s localhost:8000/v1/images/generations -H 'Content-Type: application/json' \
  -d '{"model":"qwen-image","prompt":"a lighthouse at sunset","size":"1024x1024"}' \
  | python3 -c 'import sys,json,base64; open("out.png","wb").write(base64.b64decode(json.load(sys.stdin)["data"][0]["b64_json"]))'
```

**Video generation (async job):**
```sh
ID=$(curl -s localhost:8000/v1/videos -H 'Content-Type: application/json' \
  -d '{"model":"minimax-h3","prompt":"waves on a rocky coast","seconds":5,"size":"1344x768"}' | jq -r .id)
curl -s localhost:8000/v1/videos/$ID
curl -s localhost:8000/v1/videos/$ID/content -o out.mp4
```

**Speech / Music (`/v1/audio/speech`) & ASR (`/v1/audio/transcriptions`):**
```sh
curl -s localhost:8000/v1/audio/speech -H 'Content-Type: application/json' \
  -d '{"model":"breeze-tts2","input":"Hello from Radiance."}' -o speech.wav

curl -s localhost:8000/v1/audio/transcriptions \
  -F model=qwen3-asr -F file=@speech.wav
```

**Live concurrency tuning:**
```sh
# Global cap (0 = unlimited)
curl -s -X POST localhost:8000/admin/max-in-flight -H 'Content-Type: application/json' -d '{"max_in_flight": 4}'
# Per-model fleet cap
curl -s -X POST localhost:8000/admin/models/qwen3.8-27b/max-in-flight -H 'Content-Type: application/json' -d '{"max_in_flight": 2}'
```

---

## 5. Operations, Security & Troubleshooting

- **Dashboard & Monitoring:** Open `http://localhost:8000/` for live VRAM, throughput, draft acceptance, queue depth and fleet state. Scrape `/metrics` with Prometheus (a Grafana dashboard is in `deploy/grafana/`).
- **Security:** Set `server.api-key-env` before exposing the server beyond localhost. Admin routes (`/diagnostics`, `/admin/*`, LoRA load/unload, session delete) require loopback or an authenticated API key.
- **Environment Variables:**
  - `RADIANCE_HOME`: colon-separated plugin search directories.
  - `RADIANCE_KERNELS`: comma/colon-separated kernel library precedence (overridden by `server.kernels`).
  - `RADIANCE_API_KEY` (or whatever `server.api-key-env` names): server auth token.
  - `RADIANCE_REL_COMPACT_MIN`: minimum sequence length for Inkling 2 relative-attention compaction.
  - `HF_TOKEN`: Hugging Face token used by `scripts/hfget.sh` for gated repos.
- **Troubleshooting:**
  - *Unresolved ops at startup:* Check `RADIANCE_HOME`, run `rad-info --plugins`, and verify your GPU target matches a built kernel library (`libr4d` for `gfx12`, `libhalo`/`libr3d` for `gfx11`).
  - *OOM / host pin failure:* Check the startup memory ledger, lower `max-num-seqs`, `max-model-len`, `host-pool-mib` or `prefix-cache-mib`, or switch `kv-cache-dtype` to `i8`/`i6r`/`i4r`.
  - *Refused legacy container:* Block-FP8, MXFP4 trunk, M2XFP4 and ParoQuant 1.x containers are refused by name; use IQ8R, IQR-V4, EXL3-V3, BF16 or GGUF containers.
  - *Self-measurement:* Set `diagnose: /tmp/diag` under a model entry to run the built-in benchmark/parity suite ([`docs/DIAGNOSE.md`](DIAGNOSE.md)).
