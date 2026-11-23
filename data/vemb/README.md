# Vocabulary-weighted token embedding classes

The width classes of Qwen3.8-27B's token embedding in the KL-IQR-V2 Nano and Tiny entries
(`docs/QC-QWEN38-KL.md`). `tools/vembed.py` turns a checkpoint and one of these files into the checkpoint those
recipes convert, and `tools/vembclass.py` makes such a file. The format is `tools/vhead.py`'s.

| file | mean width | widths (rows) |
|---|---|---|
| `q38-27b-kl-v2-nano.cls` | 2.15 b | 2 (222208), 3 (17920), 4 (6144), 5 (2048) |
| `q38-27b-kl-v2-tiny.cls` | 3.0 b | 2 (116224), 3 (51200), 4 (45568), 5 (35328) |

Each half of the vocabulary was sorted by a token's count as an input token on the calibration split times its
row's energy, and cut into 256-row runs. A run took the width that minimises count x energy x 4^-width at the
file's mean width, the same width in both halves.
