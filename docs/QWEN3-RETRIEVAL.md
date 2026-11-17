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
Untied reranking heads and quantised weights are not supported.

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
installed device kernel library described in GUIDE.md. GPU execution needs
separate validation on the target device.

Each input must fit wholly in a step. Configure `max-num-batched-tokens` at least
as high as the longest permitted input. Native context limits are 32768 for
embeddings and 40960 for reranking. Overlong requests are rejected, not truncated.
This implementation is text-only, without tensor parallelism, drafting or scaled rotary.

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
