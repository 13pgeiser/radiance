#!/usr/bin/env python3
"""Recompute the nomic-embed-text-v2-moe golden set and print cosine per text.

The golden file stores, for every text, the llama.cpp server token ids, the
server (Q6_K) vector, and the pure-torch reference vector for the winning
variant.  This script loads the reference, recomputes every vector from the
stored ids, and reports two cosines:

    ref    recomputed reference versus the reference vector stored in the file
           (a self-consistency check, should be 1.000000 up to rounding)
    srv    recomputed reference versus the production server vector

The second value is the useful one: the server is Q6_K and the reference is
float32, so a few parts in a thousand of difference are expected from
quantisation alone.

Usage:

    python scripts/check_nomic_golden.py
    python scripts/check_nomic_golden.py --golden tests/data/nomic/golden.json
    python scripts/check_nomic_golden.py --dtype float64
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from nomic_ref import (  # noqa: E402
    DEFAULT_MODEL_DIR,
    NomicRef,
    resolve_variant,
    variant_tag,
)


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def main(argv=None) -> int:
    here = os.path.dirname(os.path.abspath(__file__))
    default_golden = os.path.join(
        os.path.dirname(here), "tests", "data", "nomic", "golden.json"
    )
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--golden", default=default_golden)
    p.add_argument("--model-dir", default=DEFAULT_MODEL_DIR)
    p.add_argument("--dtype", choices=("float32", "float64"), default="float32")
    p.add_argument(
        "--no-id-check",
        action="store_true",
        help="skip comparing the stored ids with the local tokenizer",
    )
    args = p.parse_args(argv)

    with open(args.golden, "r", encoding="utf-8") as f:
        golden = json.load(f)
    variant = resolve_variant(**golden.get("variant", {}))
    records = golden["texts"]

    import torch

    dtype = torch.float64 if args.dtype == "float64" else torch.float32
    model = NomicRef(args.model_dir, dtype=dtype)
    ids_list = [r["ids"] for r in records]
    vectors = model.embed_ids(ids_list, **variant)

    print(f"golden: {args.golden}")
    print(f"variant: {variant_tag(variant)}  dtype={args.dtype}")
    print(f"texts: {len(records)}  dim: {golden.get('dim', vectors.shape[1])}")
    print()
    print(f"{'idx':>3}  {'ref':>10}  {'srv':>10}  text")
    cos_ref: list[float] = []
    cos_srv: list[float] = []
    id_mismatch = 0
    for i, (rec, vec) in enumerate(zip(records, vectors)):
        ref = np.asarray(rec["reference_vector"], dtype=np.float64)
        srv = np.asarray(rec["server_vector"], dtype=np.float64)
        cr = cosine(vec.astype(np.float64), ref)
        cs = cosine(vec.astype(np.float64), srv)
        cos_ref.append(cr)
        cos_srv.append(cs)
        text = rec["text"].replace("\n", "\\n")
        if len(text) > 50:
            text = text[:47] + "..."
        print(f"{i:3d}  {cr:10.6f}  {cs:10.6f}  {text}")
        if not args.no_id_check and model.tokenizer is not None:
            local_ids = model.tokenize(rec["text"], variant["specials"])
            if local_ids != rec["ids"]:
                id_mismatch += 1
                print(
                    f"     id mismatch: local={local_ids} golden={rec['ids']}",
                    file=sys.stderr,
                )

    cr = np.asarray(cos_ref)
    cs = np.asarray(cos_srv)
    print()
    print(
        f"reference recompute: mean={cr.mean():.6f} min={cr.min():.6f} "
        f"max={cr.max():.6f}"
    )
    print(
        f"reference vs server: mean={cs.mean():.6f} min={cs.min():.6f} "
        f"max={cs.max():.6f}"
    )
    if id_mismatch:
        print(f"token id mismatches: {id_mismatch}", file=sys.stderr)
        return 1
    if cr.min() < 0.999:
        print(
            "reference recompute is not self-consistent; check the variant or model",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
