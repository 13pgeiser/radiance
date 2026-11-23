# Vocabulary-weighted lm_head classes

The width classes of Qwen3.8-27B's vocabulary-weighted lm_head, used by the IQR-V4 recipes
(`data/recipes/q38-27b-*-v4.recipe`) from IQ2R-V4 to IQ6R-V4. `tools/vhead.py` turns the bf16
checkpoint and one of these files into the checkpoint those recipes convert:

| file | mean width | widths (rows) |
|---|---|---|
| `q38-27b-vhead-4.0.cls` | 4.0 b | 3 (130560), 4 (31744), 5 (41472), 6 (44544) |
| `q38-27b-vhead-4.5.cls` | 4.5 b | 4 (171008), 5 (43008), 6 (22016), 7 (12288) |
| `q38-27b-vhead-5.0.cls` | 5.0 b | 4 (130560), 5 (33280), 6 (38400), 7 (46080) |

Each 256-row run of the vocabulary was given the width that minimises its rows' output error
(dW H dW^T against the head's input Hessian) weighted by their tokens' mean probability on
calibration text, at the file's mean width. The format is in `tools/vhead.py`.

## The KL-IQR-V2 entries' classes

The Nano and Tiny entries of `docs/QC-QWEN38-KL.md` (V2) cut the classes again, from the tokens' probabilities on
the calibration split's model-written rows:

| file | mean width | widths (rows) |
|---|---|---|
| `q38-27b-kl-v2-nano.cls` | 3.81 b | 3 (114688), 4 (99328), 5 (512), 6 (33792) |
| `q38-27b-kl-v2-tiny.cls` | 4.0 b | 3 (114688), 4 (52736), 5 (47104), 6 (33792) |

Nano's has the 5-bit class at 4 bits, but for 512 rows that keep the class present. The Small entry uses
`q38-27b-vhead-5.0.cls`.
