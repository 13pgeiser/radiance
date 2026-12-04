#!/usr/bin/env python3
"""ds41_loop_adapter.py -- the looped-depth adapter (sushi-dsv41-loop-v1: loop.json, entry.safetensors,
core/ and coda/adapter.safetensors) as one .safetensors under the names deepseek41 declares
(arch/deepseek41/ds41_loop_adapter.h), for `rad-sidecar <ds41.rad> -o adapter.rad --add OUT`.

  blocks.L.attn.linears.<s>.lora_a [in, r]          -> blk.L.loop.<s>.lora_a  A^T [r, in]   bf16
  blocks.L.attn.linears.<s>.lora_b [r, out]         -> blk.L.loop.<s>.lora_b  B^T [out, r]  bf16
      s = wq_a, wkv, wq_b, wo_a.g0..g7, wo_b
  blocks.L.ffn.shared_experts.w{1,2,3}.lora_{a,b}   -> blk.L.loop.shexp_w{1,2,3}.lora_{a,b}  (same rule)
  entry.p1.a [2D, E], entry.p1.b [E, D]             -> loop.entry.p1.a [E, 2D], loop.entry.p1.b [D, E]  bf16
  entry.p1.gs, entry.p1.gm [hc, D]                  -> loop.entry.p1.tanh_gs = tanh(gs), loop.entry.p1.gm  f32

Unsharded (the plugin cuts each rank's span), unscaled (lora_scale is applied in the graph), rounded
once to bf16 (nearest even). Only pass slot p1 is written: depth <= 2 uses no other.
--zero writes the same tensors with every B (LoRA and Entry) and both gates 0: the zero adapter, under
which depth 2 must reproduce stock.
"""
import argparse
import json
import os
import struct
import sys

import numpy as np

RANK, ENTRY_RANK, SCALE = 16, 128, 2.0   # ds41_loop_adapter.h kLoopRank, kLoopEntryRank, kLoopLoraScale
ATTN = ["wq_a", "wkv", "wq_b", "wo_b"] + ["wo_a.g%d" % j for j in range(8)]
SHEXP = {"shexp_w1": "w1", "shexp_w2": "w2", "shexp_w3": "w3"}
DT = {"F32": np.float32, "F16": np.float16, "BF16": np.uint16}


def read_st(path):
    """name -> array (f32 as float32), memory-mapped."""
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
    out = {}
    for k, v in hdr.items():
        if k == "__metadata__":
            continue
        if v["dtype"] != "F32":
            sys.exit("%s: %s is %s, expected F32" % (path, k, v["dtype"]))
        a, b = v["data_offsets"]
        out[k] = np.memmap(path, dtype="<f4", mode="r", offset=8 + n + a, shape=tuple(v["shape"]))
    return out


def bf16(x):
    """float32 -> bf16 bits, round to nearest even (no NaN in the adapter)."""
    u = np.ascontiguousarray(x, dtype="<f4").view("<u4").astype(np.uint64)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype("<u2")


def write_st(path, tensors):
    """tensors: list of (name, array of <u2 (bf16) or <f4)."""
    hdr, off = {}, 0
    for name, a in tensors:
        n = a.nbytes
        hdr[name] = {"dtype": "BF16" if a.dtype == np.dtype("<u2") else "F32", "shape": list(a.shape),
                     "data_offsets": [off, off + n]}
        off += n
    h = json.dumps(hdr, separators=(",", ":")).encode()
    h += b" " * (-len(h) % 8)
    tmp = path + ".part"
    with open(tmp, "wb") as f:
        f.write(struct.pack("<Q", len(h)))
        f.write(h)
        for _, a in tensors:
            f.write(np.ascontiguousarray(a).tobytes())
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("adapter", help="the adapter directory (loop.json, entry.safetensors, core/, coda/)")
    ap.add_argument("-o", "--out", required=True, help="the .safetensors to write")
    ap.add_argument("--zero", action="store_true", help="every B and both gates 0 (depth 2 then reproduces stock)")
    a = ap.parse_args()

    cfg = json.load(open(os.path.join(a.adapter, "loop.json")))
    if cfg.get("format") != "sushi-dsv41-loop-v1":
        sys.exit("loop.json: format %r, expected sushi-dsv41-loop-v1" % cfg.get("format"))
    if (cfg["lora_rank"], cfg["entry_rank"], float(cfg["lora_scale"])) != (RANK, ENTRY_RANK, SCALE):
        sys.exit("loop.json: lora_rank %s entry_rank %s lora_scale %s; ds41_loop_adapter.h is built for %d, %d, %g"
                 % (cfg["lora_rank"], cfg["entry_rank"], cfg["lora_scale"], RANK, ENTRY_RANK, SCALE))
    D, hc = cfg["hidden"], cfg["hc_mult"]
    core = list(range(cfg["core"][0], cfg["core"][1]))
    coda = list(cfg["coda"])
    if core[-1] + 1 != coda[0]:
        sys.exit("loop.json: the coda %s does not follow the core %s" % (coda, cfg["core"]))
    if core != cfg["adapters"]["core"]["layers"] or coda != cfg["adapters"]["coda"]["layers"]:
        sys.exit("loop.json: the adapters' layers differ from core / coda")

    out = []
    for part, layers in (("core", core), ("coda", coda)):
        src = read_st(os.path.join(a.adapter, part, "adapter.safetensors"))
        used = set()
        for L in layers:
            sites = [(s, "blocks.%d.attn.linears.%s" % (L, s)) for s in ATTN]
            sites += [(s, "blocks.%d.ffn.shared_experts.%s" % (L, w)) for s, w in SHEXP.items()]
            for s, k in sites:
                A, B = src[k + ".lora_a"], src[k + ".lora_b"]
                if A.ndim != 2 or B.ndim != 2 or A.shape[1] != RANK or B.shape[0] != RANK:
                    sys.exit("%s: lora_a %s, lora_b %s; expected [in, %d], [%d, out]" % (k, A.shape, B.shape, RANK, RANK))
                used |= {k + ".lora_a", k + ".lora_b"}
                bt = np.zeros((B.shape[1], RANK), "<u2") if a.zero else bf16(B.T)
                out.append(("blk.%d.loop.%s.lora_a" % (L, s), bf16(A.T)))
                out.append(("blk.%d.loop.%s.lora_b" % (L, s), bt))
        left = sorted(set(src) - used)
        if left:
            sys.exit("%s/adapter.safetensors: %d tensors not mapped, e.g. %s" % (part, len(left), left[0]))

    e = read_st(os.path.join(a.adapter, "entry.safetensors"))
    ea, eb, gs, gm = e["entry.p1.a"], e["entry.p1.b"], e["entry.p1.gs"], e["entry.p1.gm"]
    if ea.shape != (2 * D, ENTRY_RANK) or eb.shape != (ENTRY_RANK, D) or gs.shape != (hc, D) or gm.shape != (hc, D):
        sys.exit("entry.safetensors: p1 shapes %s %s %s %s" % (ea.shape, eb.shape, gs.shape, gm.shape))
    out.append(("loop.entry.p1.a", bf16(ea.T)))
    out.append(("loop.entry.p1.b", np.zeros((D, ENTRY_RANK), "<u2") if a.zero else bf16(eb.T)))
    out.append(("loop.entry.p1.tanh_gs", np.zeros((hc, D), "<f4") if a.zero else np.tanh(gs).astype("<f4")))
    out.append(("loop.entry.p1.gm", np.zeros((hc, D), "<f4") if a.zero else np.asarray(gm, "<f4")))

    write_st(a.out, out)
    print("%s: %d tensors, %.1f MB%s" % (a.out, len(out), sum(t.nbytes for _, t in out) / 1e6,
                                          " (zeroed: B and gates 0)" if a.zero else ""))


if __name__ == "__main__":
    main()
