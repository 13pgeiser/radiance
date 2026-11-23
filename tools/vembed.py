#!/usr/bin/env python3
"""vembed.py -- a vocabulary-weighted token embedding checkpoint, as the qwen35 plugins read it.

    vembed.py SRC DST CLASSES

SRC is a Hugging Face checkpoint directory (it may already hold a vocabulary-weighted head, vhead.py's), CLASSES a
width-class file in vhead.py's format (vembclass.py makes one). DST becomes SRC with the embedding replaced by its width
classes; every other file of SRC is hard-linked (copied across disks). Pass DST to rad-convert in place of SRC.

A vocabulary-weighted embedding stores each vocabulary row on one of four widths, the tokens read most often on the
widest. DST/vembed.safetensors holds, for each width B:

  <emb>.k<B>.weight  [rows, n_embd] bf16  the class's rows of the embedding
  <emb>.vrow         [n_vocab, 1] i32     an id's width in the top four bits and its row in the class tensor below

(<emb> = model.language_model.embed_tokens, or model.embed_tokens), rows in ascending id within each half of the
vocabulary, the halves' rows in turn: every TP2 rank's half holds the same number of rows of each class, so the class
tensors shard by rows with the vocabulary (the class file must pair its runs across the halves, as vembclass.py and
vhclass.py do). rad-convert names the classes token_embd.k<B> and the map token_embd.vrow; a recipe quantises each class
on its own width (any form embed_lookup_iqr reads; libr4d's embed_lookup_vocab gathers through the map).

A tied model (no lm_head.weight and no vocabulary-weighted head) reads its head from the embedding, which this replaces:
refused."""
import json
import os
import shutil
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vhead import read_classes, st_tensor, st_write


def main():
    if len(sys.argv) != 4:
        raise SystemExit(__doc__.split("\n\n")[1])
    src, dst, cpath = sys.argv[1:4]
    cls, widths = read_classes(cpath)
    idx = json.load(open(os.path.join(src, "model.safetensors.index.json")))
    wm0 = idx["weight_map"]
    emb = next((n for n in ("model.language_model.embed_tokens.weight", "model.embed_tokens.weight") if n in wm0), None)
    if emb is None:
        raise SystemExit("vembed.py: SRC has no embedding")
    if "lm_head.weight" not in wm0 and not any(k.startswith("lm_head.k") for k in wm0):
        raise SystemExit("vembed.py: SRC's head is tied to its embedding, which this replaces")
    stem = emb[:-len(".weight")]
    W, dt = st_tensor(os.path.join(src, wm0[emb]), emb)
    V = W.shape[0]
    if cls.size != V or V % 2:
        raise SystemExit(f"vembed.py: the class file covers {cls.size} ids, the embedding has {V} rows")
    if len(set(widths)) != len(widths):
        raise SystemExit(f"vembed.py: the widths {widths} repeat (the map tells classes apart by width)")
    half = V // 2
    ids = np.arange(V, dtype=np.int64)
    vrow = np.full((V, 1), -1, dtype=np.int32)
    out_w = []
    for i, k in enumerate(widths):
        h0, h1 = ids[:half][cls[:half] == i], ids[half:][cls[half:] == i]
        if h0.size != h1.size or h0.size % 256:
            raise SystemExit(f"vembed.py: width {k} holds {h0.size} + {h1.size} rows in the two halves; a TP2 rank's "
                             f"share must be equal and whole 256-row runs (pair the runs across the halves)")
        if not h0.size:
            continue
        rows = np.concatenate([h0, h1])
        vrow[rows, 0] = (k << 28) | np.arange(rows.size, dtype=np.int32)
        out_w.append((f"{stem}.k{k}.weight", W[rows], dt))
    assert (vrow >= 0).all()
    os.makedirs(dst, exist_ok=True)
    st_write(os.path.join(dst, "vembed.safetensors"), [(f"{stem}.vrow", vrow, "I32")] + out_w)
    wm = dict(wm0)
    wm.pop(emb)
    for name, _, _ in out_w + [(f"{stem}.vrow", None, None)]:
        wm[name] = "vembed.safetensors"
    with open(os.path.join(dst, "model.safetensors.index.json"), "w") as f:
        json.dump({"metadata": idx.get("metadata", {}), "weight_map": wm}, f)
    # every other file of SRC, and every shard (the embedding's own shard still holds other tensors)
    keep = set(wm0.values())
    for f in os.listdir(src):
        if f == "model.safetensors.index.json" or f == "vembed.safetensors" or (f.endswith(".safetensors") and f not in keep):
            continue
        s_, d_ = os.path.realpath(os.path.join(src, f)), os.path.join(dst, f)
        if os.path.lexists(d_) or not os.path.isfile(s_):
            continue
        try:
            os.link(s_, d_)          # a hard link, a copy across disks (a symlink dangles in a container's mount)
        except OSError:
            shutil.copy2(s_, d_)
    print(f"vembed.py: {dst}: " + " ".join(f"k{k}:{int((cls == i).sum())}" for i, k in enumerate(widths))
          + f", mean {sum(widths[i] * int((cls == i).sum()) for i in range(len(widths))) / V:.3f} b")


if __name__ == "__main__":
    main()
