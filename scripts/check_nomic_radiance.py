#!/usr/bin/env python3
"""Check a served radiance nomic-embed-text-v2-moe against the golden set.

For every text in tests/data/nomic/golden.json this posts one request to the running
radiance /v1/embeddings endpoint and prints the cosine of the returned vector against

    ref   the float32 pure-torch reference vector stored in the golden file
    srv   the production llama.cpp Q6_K server vector stored in the golden file

plus the wall time of the request. The summary reports mean and minimum for both
cosines and the total and mean request time.

Expected numbers: the container is bf16, so the reference cosine is about 0.9999
(a bf16 forward cannot be expected to reproduce the f32 reference exactly), and the
server cosine is about 0.994 because the server is Q6_K and about 0.006 off the true
model. The default pass bound is therefore 0.999 for ref; lower it with
--min-cos-ref if a deliberately coarser container is being checked.

Usage:

    python scripts/check_nomic_radiance.py
    python scripts/check_nomic_radiance.py --url http://127.0.0.1:8100
    python scripts/check_nomic_radiance.py --min-cos-ref 0.9999
    python scripts/check_nomic_radiance.py --skip-long 512   # short texts only

--skip-long N leaves out every text whose golden id list is longer than N tokens, and
says how many were left out.
"""

from __future__ import annotations

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request

import numpy as np


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def post_json(url: str, payload: dict, timeout: float) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}, method="POST"
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def embed(url: str, text: str, model: str | None, timeout: float) -> np.ndarray:
    payload: dict = {"input": text}
    if model:
        payload["model"] = model
    out = post_json(url.rstrip("/") + "/v1/embeddings", payload, timeout)
    data = out.get("data", out)
    if not isinstance(data, list) or not data:
        raise RuntimeError(f"unexpected /v1/embeddings response: {out!r}")
    return np.asarray([float(x) for x in data[0]["embedding"]], dtype=np.float64)


def main(argv=None) -> int:
    here = os.path.dirname(os.path.abspath(__file__))
    default_golden = os.path.join(
        os.path.dirname(here), "tests", "data", "nomic", "golden.json"
    )
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--golden", default=default_golden)
    p.add_argument("--url", default="http://127.0.0.1:8100")
    p.add_argument("--model", default=None,
                   help="the model id to send; omitted, the server's only model is used")
    p.add_argument("--timeout", type=float, default=600.0, help="seconds per request")
    p.add_argument("--min-cos-ref", type=float, default=0.999,
                   help="the smallest reference cosine that passes (default 0.999, bf16)")
    p.add_argument("--skip-long", type=int, default=0,
                   help="leave out texts with more than this many tokens; 0 keeps all")
    args = p.parse_args(argv)

    with open(args.golden, "r", encoding="utf-8") as f:
        golden = json.load(f)
    records = golden["texts"]

    print(f"golden: {args.golden}")
    print(f"url:    {args.url}")
    print(f"texts:  {len(records)}  dim: {golden.get('dim', 768)}")
    skipped = 0
    if args.skip_long > 0:
        skipped = sum(1 for r in records if len(r["ids"]) > args.skip_long)
    print()

    cos_ref: list[float] = []
    cos_srv: list[float] = []
    times: list[float] = []
    failed = 0
    print(f"{'idx':>3}  {'ref':>10}  {'srv':>10}  {'ms':>9}  text")
    for i, rec in enumerate(records):
        text = rec["text"]
        label = text.replace("\n", "\\n")
        if len(label) > 48:
            label = label[:45] + "..."
        if args.skip_long > 0 and len(rec["ids"]) > args.skip_long:
            print(f"{i:3d}  {'skip':>10}  {'skip':>10}  {'-':>9}  {label}")
            continue
        t0 = time.perf_counter()
        try:
            vec = embed(args.url, text, args.model, args.timeout)
        except (urllib.error.URLError, RuntimeError, ValueError) as exc:
            print(f"{i:3d}  {'ERROR':>10}  {'ERROR':>10}  {'-':>9}  {label}")
            print(f"     {exc}", file=sys.stderr)
            failed += 1
            continue
        dt = time.perf_counter() - t0
        ref = np.asarray(rec["reference_vector"], dtype=np.float64)
        srv = np.asarray(rec["server_vector"], dtype=np.float64)
        cr = cosine(vec, ref)
        cs = cosine(vec, srv)
        cos_ref.append(cr)
        cos_srv.append(cs)
        times.append(dt)
        print(f"{i:3d}  {cr:10.6f}  {cs:10.6f}  {dt * 1000:9.1f}  {label}")

    print()
    if cos_ref:
        cr = np.asarray(cos_ref)
        cs = np.asarray(cos_srv)
        tt = np.asarray(times)
        print(
            f"reference: mean={cr.mean():.6f} min={cr.min():.6f} max={cr.max():.6f}"
        )
        print(
            f"server:    mean={cs.mean():.6f} min={cs.min():.6f} max={cs.max():.6f}"
        )
        print(
            f"time:      total={tt.sum():.2f}s mean={tt.mean():.3f}s "
            f"max={tt.max():.3f}s"
        )
        if skipped:
            print(f"skipped {skipped} text(s) longer than {args.skip_long} tokens")
        ok = bool(cr.min() >= args.min_cos_ref) and failed == 0
        print(
            f"PASS: min reference cosine {cr.min():.6f} >= {args.min_cos_ref:.6f}"
            if ok else
            f"FAIL: min reference cosine {cr.min():.6f} < {args.min_cos_ref:.6f} "
            f"or {failed} request(s) failed"
        )
        return 0 if ok else 1
    print("no text was checked", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
