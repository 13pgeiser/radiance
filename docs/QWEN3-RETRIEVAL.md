# Qwen3 embeddings and reranking

`arch/qwen3_embed` serves Qwen3-Embedding-0.6B and Qwen3-Reranker-0.6B at BF16,
on one device (`tp: 1`). Both use causal Qwen3 attention, per-head Q/K RMS norms,
NeoX rotary positions and SwiGLU. This is separate from Qwen3.5's hybrid graph.
The host backend uses `libavx`; conversion and serving require no Python.

## Convert

Build Radiance in Linux/WSL (`RAD_WITH_HIP=OFF` for CPU). From the repository root:

```sh
export RADIANCE_HOME="$PWD/build/radiance_home"
build/bin/rad-convert /mnt/z/Repos/huggingface/Qwen3-Embedding-0.6B \
  -o qwen3-embedding-0.6b-bf16.rad --max-ctx 4096
build/bin/rad-convert /mnt/z/Repos/huggingface/Qwen3-Reranker-0.6B \
  -o qwen3-reranker-0.6b-bf16.rad --max-ctx 4096
```

No quantising recipe is needed. Native checkpoint directories can also be served.
`1_Pooling/config.json` selects embeddings; `1_LogitScore/config.json` selects
reranking and supplies the yes/no token IDs. These settings, the tokenizer and
named embedding prompts survive conversion. Both releases report
`Qwen3ForCausalLM`, so that string alone does not select a task. A bare generative
Qwen3 checkpoint is refused.

If module configs are missing, conversion accepts `--set retrieval.type=embedding`,
or `--set retrieval.type=rerank --set logit_score.true_token_id=9693
--set logit_score.false_token_id=2152`. These IDs apply to the named release.
Embedding tensors use unprefixed names; reranker tensors use `model.*`.
The reranker requires tied weights. The default conversion keeps the linears in BF16.

## Serve

```yaml
server:
  kernels: libavx
models:
  qwen3-embedding:
    model: /models/qwen3-embedding-0.6b-bf16.rad
    tp: 1
    max-model-len: 4096
    max-num-batched-tokens: 4096
    max-num-seqs: 4
  qwen3-reranker:
    model: /models/qwen3-reranker-0.6b-bf16.rad
    tp: 1
    max-model-len: 4096
    max-num-batched-tokens: 4096
    max-num-seqs: 4
```

Run `build/bin/radiance --config radiance.yaml`. For AMD devices, select the
installed kernel libraries listed below, or let Radiance select them.

| GPU | `server.kernels` |
| --- | --- |
| RDNA4 | `libr4d` |
| RDNA3 | `libr3d` |
| Strix Halo (`gfx1151`) | `libhalo,libr3d` |

On Strix Halo, `libr3d` supplies the BF16 rotary operation. The default Docker
build includes both libraries.

Each input must fit wholly in a step. Configure `max-num-batched-tokens` at least
as high as the longest permitted input. Native context limits are 32768 for
embeddings and 40960 for reranking. Overlong requests are rejected, not truncated.
This implementation is text-only, without tensor parallelism, drafting or scaled rotary.

## Build and run on a Linux AMD GPU server

From the local checkout on the server, build the runtime image from the working
tree. `docker/build.sh` builds from a Git commit, so it picks up these changes
once they are committed and present in the server checkout. The default Docker
targets cover `gfx1201`, `gfx11-generic` and `gfx1151`. See [Docker](DOCKER.md)
for the host driver requirement and the `GPU_TARGETS` build argument.

```sh
docker buildx build --load --build-arg JOBS=4 -t radiance:qwen3-local .
```

Save the YAML above as `qwen3.radiance.yaml` in the checkout. Replace
`kernels: libavx` with `host: 0.0.0.0` under `server` to bind inside the
container and let Radiance select its installed GPU kernels. Put both `.rad`
files in `/srv/models/rad` or set `MODELS` to their directory on the server.
The files already contain the tokenizer and retrieval settings.

To regenerate the files with the converter from this image, mount the original
checkpoints and an empty output directory. The conversion works without GPU
device passthrough.

```sh
mkdir -p "$PWD/qwen3-rad"
for task in Embedding Reranker; do
  docker run --rm --user "$(id -u):$(id -g)" --entrypoint rad-convert \
    -v /srv/models/huggingface:/checkpoints:ro -v "$PWD/qwen3-rad:/out" \
    radiance:qwen3-local "/checkpoints/Qwen3-${task}-0.6B" \
    -o "/out/qwen3-$(printf '%s' "$task" | tr '[:upper:]' '[:lower:]')-0.6b-bf16.rad" \
    --max-ctx 4096 || break
done
```

```sh
MODELS=/srv/models/rad
docker run --rm --init --name radiance-qwen3 \
  --device /dev/kfd --device /dev/dri --security-opt seccomp=unconfined \
  --ulimit memlock=-1 -e ROCR_VISIBLE_DEVICES=0 -p 127.0.0.1:8000:8000 \
  -v "$MODELS:/models:ro" \
  -v "$PWD/qwen3.radiance.yaml:/etc/radiance/radiance.yaml:ro" \
  radiance:qwen3-local --config /etc/radiance/radiance.yaml
```

Run the requests below from another shell on the server. Check the container log
for the expected GPU and kernel library. The library document should rank above
the football document. If you generated the files above, set `MODELS="$PWD/qwen3-rad"`
in the serving command. For Compose, use the same local image tag and model YAML
with the one-card setup in [Docker](DOCKER.md#compose).

## Requests and outputs

```sh
curl http://localhost:8000/v1/embeddings -H 'Content-Type: application/json' \
  -d '{"model":"qwen3-embedding","input":"Where can I borrow books?","prompt_name":"query"}'
curl http://localhost:8000/v1/embeddings -H 'Content-Type: application/json' \
  -d '{"model":"qwen3-embedding","input":["A library lends books.","A football match."],"prompt_name":"document"}'
curl http://localhost:8000/v1/rerank -H 'Content-Type: application/json' \
  -d '{"model":"qwen3-reranker","query":"Where can I borrow books?","documents":["A library lends books.","A football match."],"top_n":2}'
```

Embeddings select the last valid token after the final norm and return a
normalised 1024-dimensional vector. `dimensions` truncates and renormalises it.
The encoded text ends with the tokenizer's post-processor token, `<|endoftext|>`.
The config names `<|im_end|>` as EOS, but the post-processor's token is the one
HuggingFace appends and the embedding model pools over.
`prompt_name: query` uses the checkpoint's instruction prefix; `document` adds
nothing. Raw token arrays are already formatted and receive no prefix.

Reranking uses the native system/user/assistant prompt, including the empty
thinking block. Optional `instruction` replaces the default retrieval instruction.
Documents must be strings. The last hidden state is projected against tied
embedding rows for `no` and `yes`; a stable FP32 softmax returns the `yes`
probability. Scores are in [0,1], sorted descending with original indices preserved.
No embedding normalisation applies. `top_n` and `return_documents` follow the
existing rerank API. `use_activation: true` and template overrides are refused.

## Validation

`tests/mkqwen3retrievalgolden.py` is an offline Transformers oracle; the stored
fixture records dependency versions. C++ end-to-end tests exercise native loading
and conversion, causal mixed-length batches, last-token pooling, named prompts,
dimension truncation, scores, sorting, token usage and context rejection on
`libref` and `libavx`.

```sh
ctest --test-dir build -R checkpoint_test --output-on-failure
RADIANCE_HOME="$PWD/build/radiance_home" build/tests/engine_e2e_test qwen3
```

On a GPU build, run the mixed-length parity test with the kernel list for that
card. It compares native host inference with converted weights on the GPU.
Set `ROCR_VISIBLE_DEVICES` to select a card when needed.

```sh
RAD_QWEN3_GPU_KERNELS=libr4d build/tests/engine_e2e_test qwen3_retrieval_gpu_matches_host
```

Against the released checkpoints, `tests/qwen3_retrieval_reference.py` generates
a Transformers reference (BF16, SDPA) and compares it with a running server.
It checks exact prompt token counts, absolute rerank score error below 0.015,
and embedding cosine similarity above 0.999.

```sh
CHECKPOINT=/srv/models/Qwen3-Embedding-0.6B
python3 tests/qwen3_retrieval_reference.py "$CHECKPOINT" /tmp/emb-reference.json
python3 tests/qwen3_retrieval_reference.py \
  "$CHECKPOINT" /tmp/emb-reference.json \
  --url http://127.0.0.1:8000 --model qwen3-embedding
```

## Experimental IQ8R comparison

The IQ8R recipe rounds the four fused or individual linear projections in each
layer to INT8 after a 128-wide Hadamard transform. It uses one BF16 scale per
128 input columns and requires no calibration data. The token table and rerank
head stay BF16, and the norms keep the same precision as the BF16 variant.
Use `libr4d` for the GPU comparison.

```bash
cmake --build build-gpu --parallel 4 --target qwen3_embed qwen3_embed_iq8r rad-convert engine_e2e_test
export RADIANCE_HOME="$PWD/build-gpu/radiance_home"
CKPT=/home/models/Qwen
OUT="$PWD/build-gpu/qwen3-models"
mkdir -p "$OUT"
for task in Embedding Reranker; do
  build-gpu/bin/rad-convert "$CKPT/Qwen3-${task}-0.6B" \
    --recipe data/recipes/qwen3-retrieval-iq8r-rtn.recipe \
    --set quantization_config.quant_method=w8a8 \
    --set quantization_config.fmt=fwht128 \
    --max-ctx 4096 -o "$OUT/${task,,}-iq8r.rad" || break
done
```

In a copy of the BF16 server config, point the two models at the new IQ8R
files. Keep the same model names, context and batch limits, GPU and kernel
list. Run one server at a time and use the same saved Transformers reference
JSON for both runs. The script prints all scores and returns a failure status
if any case exceeds the BF16 parity thresholds.

```bash
for task in Embedding Reranker; do
  name="${task,,}"
  python tests/qwen3_retrieval_reference.py "$CKPT/Qwen3-${task}-0.6B" \
    "/tmp/qwen3-${name}-reference.json" \
    --url http://127.0.0.1:8001 --model "qwen3-$name"
done
```

For performance, compare file size and startup load time separately from warm
request latency and input throughput. Warm input tokens per second is the sum
of `usage.prompt_tokens` divided by the total elapsed request time. Use the same
requests, batch sizes and warm-up for both runs.

```sh
ROCR_VISIBLE_DEVICES=0 RAD_QWEN3_GPU_KERNELS=libr4d RAD_QWEN3_GPU_IQ8R=1 \
  build-gpu/tests/engine_e2e_test qwen3_retrieval_gpu_matches_host
```
