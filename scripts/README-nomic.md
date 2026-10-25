# nomic-embed-text-v2-moe reference

`nomic_ref.py` is a pure-torch CPU reference for the encoder behind
`nomic-embed-text-v2-moe`. It loads the HF checkpoint once, runs the encoder in
float32 (or float64), mean-pools the final hidden state, L2-normalises it, and
returns one vector per input text.

`check_nomic_golden.py` recomputes the vectors in `tests/data/nomic/golden.json`
and prints, per text, the cosine against the stored reference vector and against
the production llama.cpp Q6_K server vector.

The winning variant against the server is:

```
norm=post,bias=none,rot=neox,qkv=chunk,specials=bos_eos,pool=mean,w2=inout
```

## Requirements

Python 3.11 with `torch` (CPU), `numpy`, `tokenizers`, and `safetensors`.
The checkpoint directory defaults to `/data` and can be changed with
`--model-dir` or `NOMIC_MODEL_DIR`.

## Usage

```bash
# One text per line, JSONL, or a JSON array of strings / {"text": ...} records.
python scripts/nomic_ref.py --texts texts.txt --out vectors.json

# Explicit variant flags.
python scripts/nomic_ref.py --texts texts.txt \
    --norm post --bias none --rot neox --qkv chunk \
    --specials bos_eos --pool mean --w2 inout \
    --out vectors.json

# The same variant in one argument.
python scripts/nomic_ref.py --texts texts.txt \
    --variant norm=post,bias=none,rot=neox,qkv=chunk,specials=bos_eos,pool=mean,w2=inout \
    --out vectors.json

# Use the ids returned by the llama.cpp /tokenize endpoint instead of the local
# tokenizer. The two agree on every text in the golden set.
python scripts/nomic_ref.py --texts texts.txt --ids-from-server --out vectors.json

# Save the hidden state after the embedding layer and after every encoder layer.
python scripts/nomic_ref.py --texts texts.txt --dump states --out vectors.json

# Optional float64 pass.
python scripts/nomic_ref.py --texts texts.txt --dtype float64 --out vectors64.json

# Self-test on small random weights; does not need the checkpoint or the server.
python scripts/nomic_ref.py --self-test
```

## Output

`--out` writes:

```json
{
  "model": "nomic-embed-text-v2-moe",
  "model_dir": "/data",
  "dtype": "float32",
  "variant": {"norm": "post", "bias": "none", "...": "..."},
  "count": 1,
  "dim": 768,
  "elapsed_seconds": 0.5,
  "texts": [
    {"text": "hello world", "ids": [0, 33600, 31, 8999, 2],
     "embedding": [0.011695, "..."]}
  ]
}
```

Add `--round N` to round the vector components. The embeddings are already
L2-normalised; `--round` only changes the JSON representation.

`--dump DIR` writes `textNNN_layer00.npy` through `textNNN_layer12.npy` for each
text (`layer00` is the output of `emb_ln`), plus `meta.json` with the ids and the
variant. Hidden states are `[tokens, 768]` in the selected dtype.

## Variant flags

| flag | values | meaning |
|---|---|---|
| `--norm` | `post`, `pre` | `post`: `h = LN1(h + attn(h))`, then `h = LN2(h + mlp(h))`. `pre`: normalise before each sublayer and add the sublayer output to the unnormalised stream. |
| `--bias` | `none`, `input`, `slot`, `after` | Where `mlp.experts.bias` enters a MoE layer: not at all, added to the expert input before `w1`, added to every selected expert output before the gate weight, or added once after the weighted sum. |
| `--rot` | `neox`, `interleaved` | NeoX rotate-half pairs `(i, i+32)`, or interleaved pairs `(2i, 2i+1)`. Base 10000 over all 64 head dimensions. |
| `--qkv` | `chunk`, `interleave` | `chunk`: `[q(768), k(768), v(768)]`. `interleave`: per head `[q(64), k(64), v(64)]`. |
| `--specials` | `bos_eos`, `bos`, `eos`, `none` | Special tokens around the local tokenizer ids. `bos_eos` uses the tokenizer's post-processor, which is the HF default and produces `<s> ... </s>`. |
| `--pool` | `mean`, `mean_nospecial` | Mean over every token, or mean over tokens whose id is not a special id. |
| `--w2` | `inout`, `outin` | `inout`: `w2` is `[8, 3072, 768]` as `[in, out]`, down is `x @ w2_e`. `outin`: the same bytes are read as `[8, 768, 3072]` as `[out, in]`, down is `x @ w2_e.T`. |
| `--ids-from-server` | flag | Tokenize through `POST /tokenize` with `add_special=true` and use those ids. |

The default template reading is `post`, `after`, `neox`, `chunk`, `bos_eos`,
`mean`, `inout`. Against the Q6_K server the best match is `bias=none`; see
`/work/NOMIC_REF.md` for the search and the quantisation caveat.

## Golden set

```bash
python scripts/check_nomic_golden.py
python scripts/check_nomic_golden.py --dtype float64
```

The check does not need the network. Each golden record stores the server
`add_special=true` ids, the server Q6_K vector rounded to 6 decimals, and the
float32 reference vector for the winning variant, also rounded to 6 decimals.
The script prints two cosines per text: `ref` (recomputed reference versus the
stored reference, expected to be 1.000000 up to rounding) and `srv` (recomputed
reference versus the server vector).

The server is Q6_K and the reference is float32. On the golden set the reference
versus server cosine has mean about 0.9944 and min about 0.9897. This is not an
architecture difference: the wrong architecture flags collapse to 0.86 or below,
while a float32 model run against a reference Q6_K quantisation of the same
weights gives about 0.997, and adding an approximation of llama.cpp's Q8_K
activation quantisation moves it to about 0.9967 on a six-text subset. The
remaining gap is the server's quantised arithmetic, not the block layout.
