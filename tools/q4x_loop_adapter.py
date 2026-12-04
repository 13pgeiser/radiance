#!/usr/bin/env python3
"""q4x_loop_adapter.py -- the looped Qwen3.8-Flash-Next adapter (alesha-pro/Looped-Qwen3.8-Flash-Next:
ckpt_final.safetensors beside ckpt_final.json) as one .safetensors under the names qwen4exp declares
(docs/LOOPED-QWEN4EXP.md), for `rad-sidecar <q4x.rad> -o adapter.rad --add OUT`. Two passes only
(RADIANCE_Q4X_LOOP_DEPTH=2): pass slot p_idx 0, rem_idx 0.

  core_steps.I.layer.<m>.lora_{a,b}, pass_delta, rem_delta   (layer 16 + I, on pass 1)
  coda.I.<m>.lora_{a,b}                                      (layer 32 + I)
      -> blk.L.loop.<site>.lora_a  A^T [r, in]                                           bf16
         blk.L.loop.<site>.lora_b  B^T [out, r] * (alpha / r) * (1 + pass_delta[0] + rem_delta[0])  bf16
      <m> -> <site>: linear_attn.in_proj_{qkv,z,a,b} -> qkv z a b, linear_attn.out_proj -> out,
      self_attn.{q,k,v,o}_proj -> q k v o, mlp.gate -> router,
      mlp.shared_expert.{gate,up,down}_proj -> shexp_w1 shexp_w3 shexp_w2
  workspace_entry.*, core_steps.I.mixer.*  ->
      loop.a  [128 * 17, 2 * hc * n] bf16: rows 0..127 Entry's entry_a, rows 128 (I + 1).. mixer I's
              mix_a. Columns are the engine's pair, stream j at [2 n j, 2 n (j + 1)) as [ns_j | na_j],
              with the RMS norms' weights folded in (norm_s and norm_a for Entry, the mixer's norm on
              the ns half and zeros on the na half for a mixer).
      loop.entry.b [hc n, 128] bf16 = entry_b;  loop.mix.I.b = mix_b
      loop.entry.cx = -tanh(gs), loop.entry.cd = gm, loop.entry.cs = tanh(gs) * norm_s.weight   f32 [hc, n]
      loop.mix.I.cx = delta_kappa (+ pass, rem), loop.mix.I.cd = gamma (+ pass, rem)             f32 [hc, n]
  dflash_bridges.* are not used (they feed an external drafter's taps, not the forward).

Unsharded (the plugin cuts each rank's span), rounded once to bf16 (nearest even). Before writing,
the folded tensors are checked against the reference formulas on random rows (in f32).
--zero writes the same tensors with every B and every gate 0: the zero adapter, under which depth 2
must reproduce stock.
"""
import argparse
import json
import os
import struct
import sys

import numpy as np

RANK, MIX_RANK, STEPS = 16, 128, 16      # qwen4exp_fp8.cpp kLoopRank, kLoopMixRank, kLoopSteps
CORE, CODA = (16, 32), 8
SITES = [("linear_attn.in_proj_qkv", "qkv"), ("linear_attn.in_proj_z", "z"), ("linear_attn.in_proj_a", "a"),
         ("linear_attn.in_proj_b", "b"), ("linear_attn.out_proj", "out"),
         ("self_attn.q_proj", "q"), ("self_attn.k_proj", "k"), ("self_attn.v_proj", "v"),
         ("self_attn.o_proj", "o"), ("mlp.gate", "router"),
         ("mlp.shared_expert.gate_proj", "shexp_w1"), ("mlp.shared_expert.up_proj", "shexp_w3"),
         ("mlp.shared_expert.down_proj", "shexp_w2")]
EPS = 1e-6


def read_st(path):
    """name -> float32 array, memory-mapped."""
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
    out = {}
    for k, v in hdr.items():
        if k == "__metadata__":
            continue
        if v["dtype"] != "F32":
            sys.exit("%s: %s is %s, expected F32" % (path, k, v["dtype"]))
        out[k] = np.memmap(path, dtype="<f4", mode="r", offset=8 + n + v["data_offsets"][0],
                           shape=tuple(v["shape"]))
    return out


def bf16(x):
    """float32 -> bf16 bits, round to nearest even (no NaN in the adapter)."""
    u = np.ascontiguousarray(x, dtype="<f4").view("<u4").astype(np.uint64)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype("<u2")


def write_st(path, tensors):
    """tensors: list of (name, array of <u2 (bf16) or <f4)."""
    hdr, off = {}, 0
    for name, a in tensors:
        hdr[name] = {"dtype": "BF16" if a.dtype == np.dtype("<u2") else "F32", "shape": list(a.shape),
                     "data_offsets": [off, off + a.nbytes]}
        off += a.nbytes
    h = json.dumps(hdr, separators=(",", ":")).encode()
    h += b" " * (-len(h) % 8)
    tmp = path + ".part"
    with open(tmp, "wb") as f:
        f.write(struct.pack("<Q", len(h)))
        f.write(h)
        for _, a in tensors:
            f.write(np.ascontiguousarray(a).tobytes())
    os.replace(tmp, path)


def pair_cols(w_s, w_a, hc, n):
    """[R, hc n] over ns and over na -> [R, 2 hc n] in the pair's order, stream j as [ns_j | na_j]."""
    R = w_s.shape[0]
    return np.concatenate([w_s.reshape(R, hc, n), w_a.reshape(R, hc, n)], axis=2).reshape(R, 2 * hc * n)


def convert(src, cfg, hc, n):
    """name -> (float32 array, 'bf16' | 'f32'), and the names of `src` it read."""
    HN, scale = hc * n, cfg["lora_alpha"] / RANK
    out, used = {}, set()

    def get(k):
        used.add(k)
        return np.asarray(src[k], np.float32)

    def gate(base, k_pass, k_rem):      # p_idx 0, rem_idx 0
        return (get(base) + get(k_pass)[0] + get(k_rem)[0]).reshape(hc, n)

    layers = [("core_steps.%d.layer." % i, CORE[0] + i, True) for i in range(STEPS)]
    layers += [("coda.%d." % i, CORE[1] + i, False) for i in range(CODA)]
    for pre, L, gated in layers:
        for m, site in SITES:
            k = pre + m
            if k + ".lora_a" not in src:
                continue                # the other kind of layer's sites
            A, B = get(k + ".lora_a"), get(k + ".lora_b")
            if A.shape[0] != RANK or B.shape[1] != RANK:
                sys.exit("%s: lora_a %s, lora_b %s; expected rank %d" % (k, A.shape, B.shape, RANK))
            g = 1.0 + get(k + ".pass_delta")[0] + get(k + ".rem_delta")[0] if gated else 1.0
            out["blk.%d.loop.%s.lora_a" % (L, site)] = (A, "bf16")
            out["blk.%d.loop.%s.lora_b" % (L, site)] = (B * (scale * g), "bf16")

    E = "workspace_entry."
    ws, wa = get(E + "norm_s.weight"), get(E + "norm_a.weight")
    ea = get(E + "entry_a")
    if ea.shape != (MIX_RANK, 2 * HN):
        sys.exit("workspace_entry.entry_a is %s, expected [%d, %d]" % (ea.shape, MIX_RANK, 2 * HN))
    rows = [pair_cols(ea[:, :HN] * ws, ea[:, HN:] * wa, hc, n)]
    tgs = np.tanh(gate(E + "g_state_base", E + "g_state_pass", E + "g_state_rem"))
    out["loop.entry.b"] = (get(E + "entry_b"), "bf16")
    out["loop.entry.cx"] = (-tgs, "f32")
    out["loop.entry.cd"] = (gate(E + "g_mix_base", E + "g_mix_pass", E + "g_mix_rem"), "f32")
    out["loop.entry.cs"] = (tgs * ws.reshape(hc, n), "f32")
    for i in range(STEPS):
        M = "core_steps.%d.mixer." % i
        ma = get(M + "mix_a") * get(M + "norm.weight")
        rows.append(pair_cols(ma, np.zeros_like(ma), hc, n))
        out["loop.mix.%d.b" % i] = (get(M + "mix_b"), "bf16")
        out["loop.mix.%d.cx" % i] = (gate(M + "delta_kappa", M + "dkappa_pass", M + "dkappa_rem"), "f32")
        out["loop.mix.%d.cd" % i] = (gate(M + "gamma", M + "gamma_pass", M + "gamma_rem"), "f32")
    out["loop.a"] = (np.concatenate(rows, axis=0), "bf16")
    return out, used


def selftest(src, out, cfg, hc, n):
    """The folded tensors, used as the engine uses them, against the reference's formulas
    (looped_qwen38_flash.py HCWorkspaceEntry, HCCrossPassMixer, LoRAPair) on two random rows."""
    HN, T = hc * n, 2
    rng = np.random.default_rng(7)
    f = lambda k: np.asarray(src[k], np.float64)
    rms = lambda x: np.sqrt((x.reshape(T, hc, n) ** 2).mean(-1, keepdims=True) + EPS).repeat(n, -1).reshape(T, HN)
    anchor, s0, x = (rng.standard_normal((T, HN)) * c for c in (1.0, 3.0, 2.0))
    o = lambda k: out[k][0].astype(np.float64)
    pair = np.concatenate([(s0 / rms(s0)).reshape(T, hc, n), (anchor / rms(anchor)).reshape(T, hc, n)],
                          axis=2).reshape(T, 2 * HN)
    tall = (out["loop.a"][0] @ pair.astype(np.float32).T).T.astype(np.float64)
    flat = lambda k: o(k).reshape(HN)
    worst = 0.0

    def close(name, got, want):
        nonlocal worst
        err = np.abs(got - want).max() / max(np.abs(want).max(), 1e-30)
        worst = max(worst, err)
        if err > 1e-4:
            sys.exit("self-check: %s differs from the reference formula (relative %.3g)" % (name, err))

    E = "workspace_entry."
    ns, na = s0 / rms(s0) * f(E + "norm_s.weight"), anchor / rms(anchor) * f(E + "norm_a.weight")
    gs = f(E + "g_state_base") + f(E + "g_state_pass")[0] + f(E + "g_state_rem")[0]
    gm = f(E + "g_mix_base") + f(E + "g_mix_pass")[0] + f(E + "g_mix_rem")[0]
    want = anchor + np.tanh(gs) * (ns * rms(anchor) - anchor) + \
        gm * (np.concatenate([ns, na], 1) @ f(E + "entry_a").T @ f(E + "entry_b").T)
    got = anchor + flat("loop.entry.cx") * anchor + flat("loop.entry.cd") * (tall[:, :MIX_RANK] @ o("loop.entry.b").T) + \
        flat("loop.entry.cs") * (s0 / rms(s0)) * rms(anchor)
    close("Entry", got, want)
    for i in (0, STEPS - 1):
        M = "core_steps.%d.mixer." % i
        u = s0 / rms(s0) * f(M + "norm.weight")
        g = f(M + "gamma") + f(M + "gamma_pass")[0] + f(M + "gamma_rem")[0]
        dk = f(M + "delta_kappa") + f(M + "dkappa_pass")[0] + f(M + "dkappa_rem")[0]
        want = x + dk * x + g * (u @ f(M + "mix_a").T @ f(M + "mix_b").T)
        cols = slice(MIX_RANK * (i + 1), MIX_RANK * (i + 2))
        got = x + flat("loop.mix.%d.cx" % i) * x + flat("loop.mix.%d.cd" % i) * (tall[:, cols] @ o("loop.mix.%d.b" % i).T)
        close("mixer %d" % i, got, want)
    k = "core_steps.0.layer.mlp.gate"
    h = rng.standard_normal((T, n))
    want = ((h @ f(k + ".lora_a").T) * (1.0 + f(k + ".pass_delta")[0] + f(k + ".rem_delta")[0])) @ \
        (f(k + ".lora_b") * (cfg["lora_alpha"] / RANK)).T
    close("LoRA", (h @ o("blk.16.loop.router.lora_a").T) @ o("blk.16.loop.router.lora_b").T, want)
    return worst


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("adapter", help="the adapter directory (ckpt_final.safetensors, ckpt_final.json)")
    ap.add_argument("-o", "--out", required=True, help="the .safetensors to write")
    ap.add_argument("--zero", action="store_true", help="every B and every gate 0 (depth 2 then reproduces stock)")
    a = ap.parse_args()

    cfg = json.load(open(os.path.join(a.adapter, "ckpt_final.json")))["loop_config"]
    want = {"core_start": CORE[0], "core_end": CORE[1], "mode": "gated_workspace", "mixer_rank": MIX_RANK,
            "entry_rank": MIX_RANK, "lora_rank": RANK, "router_lora_rank": RANK, "coda_lora_rank": RANK,
            "coda_lora_layers": CODA, "per_pass_conditioning": True, "loop_cd_omega": 0.0}
    for k, v in want.items():
        if cfg.get(k) != v:
            sys.exit("ckpt_final.json: %s is %r; qwen4exp's looped depth is built for %r" % (k, cfg.get(k), v))
    if not cfg.get("lora_alpha", 0) > 0:
        sys.exit("ckpt_final.json: lora_alpha %r" % cfg.get("lora_alpha"))
    src = read_st(os.path.join(a.adapter, "ckpt_final.safetensors"))
    HN = src["workspace_entry.entry_b"].shape[0]
    n = src["core_steps.0.layer.mlp.gate.lora_a"].shape[1]
    hc = HN // n
    if hc * n != HN:
        sys.exit("entry_b has %d rows, not a multiple of the hidden size %d" % (HN, n))

    out, used = convert(src, cfg, hc, n)
    left = sorted(k for k in set(src) - used if not k.startswith("dflash_bridges."))
    # The other pass slots' rows of the gate tables are read with the tensor; nothing else may be left.
    if left:
        sys.exit("%d tensors not mapped, e.g. %s" % (len(left), left[0]))
    worst = selftest(src, out, cfg, hc, n)

    tensors = []
    for name, (x, dt) in out.items():
        zero = a.zero and (name.endswith((".lora_b", ".b", ".cx", ".cd", ".cs")))
        if zero:
            x = np.zeros_like(x)
        tensors.append((name, bf16(x) if dt == "bf16" else np.ascontiguousarray(x, "<f4")))
    write_st(a.out, tensors)
    print("%s: %d tensors, %.1f MB, self-check worst relative %.2g%s"
          % (a.out, len(tensors), sum(t.nbytes for _, t in tensors) / 1e6, worst,
             " (zeroed: every B and gate 0)" if a.zero else ""))


if __name__ == "__main__":
    main()
