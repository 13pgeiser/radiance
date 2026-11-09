#!/usr/bin/env python3
# dspine_tables.py -- build the two vocabulary-wide tables a DSpine drafter proposes from, and the
# one constant vector its code bridge needs, as a safetensors file for `rad-convert --add`.
#
#   uv run --with torch --with safetensors scripts/dspine_tables.py \
#       --drafter ~/.cache/huggingface/hub/.../snapshots/<rev> \
#       --base ~/.cache/huggingface/hub/.../amd__Qwen3.8-27B-Quark-AWQ-MXFP4/model.safetensors \
#       --out draft.dspine.safetensors
#   scripts/dspine_tables.py --self-test
#
# DSpine's proposal tail never runs the drafter's 5 layers K times. The reference (dspine_mlx's
# build_serial_tables, mirroring sglang_dspine/kernels.py) folds three matrices into two lookups:
#
#   tg[v,:]  = (lm_head[v,:] * norm_w).bf16 @ write_last.bf16          [V,R]   the candidate's own row
#   tsv[v,:] = (sqrt(C) * codebook[v]).bf16 @ packed[R:].T              [V,2R]  the PREDECESSOR's row:
#              the first R columns carry the gate weight, the last R the value weight
#
# so one greedy step reads two rows per candidate instead of rebuilding them, and the sampled step's
# code is scaled once.
#
# The bridge's L2 gain -- unit-normalise the projected vector, then multiply by sqrt(C) -- is NOT
# shipped here either. The served block writes the constant with `fill` into the fp32 scalar operand
# `scale_rows` takes, so no weight plane is spent on it and the value is whatever the config says
# even for a code_size whose square root bf16 would round.
#
# The bf16 casts and the fp32 multiply sit where the reference puts them, so the tables are the
# reference's numbers. Everything is chunked over the vocabulary: 248320 rows at Qwen3.8's width is
# 0.62 GiB of output, and the base checkpoint's head is read a slice at a time (19.8 GiB of bf16).
#
# tg and tsv cost 240 MiB and 480 MiB at Qwen3.8's vocabulary. The drafter's own codebook stays in
# the container as shipped: the bridge reads a code row by token for the block's anchor, which tg and
# tsv cannot answer (they are keyed by candidate, and the anchor's row is the gate/value the NEXT row
# consumes, not this row's).
import argparse, math, os, sys


def _keys(drafter_dir):
    """The drafter's tensor names, with the bridge's prefix found by looking for its codebook."""
    from safetensors import safe_open

    shard = os.path.join(drafter_dir, "model.safetensors")
    if not os.path.isfile(shard):
        raise SystemExit(f"dspine_tables: no {shard}; point --drafter at the snapshot directory")
    with safe_open(shard, framework="pt") as f:
        names = list(f.keys())
    code = [n for n in names if n.endswith("codebook") or n.endswith("codebook.weight")]
    if len(code) != 1:
        raise SystemExit(f"dspine_tables: expected one codebook tensor, found {code}")
    cut = code[0].rfind("codebook")
    return shard, code[0], code[0][:cut]


def build(drafter_dir, base, out, chunk=8192):
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    shard, code_key, pre = _keys(drafter_dir)
    with safe_open(shard, framework="pt") as f:
        g = lambda k: f.get_tensor(pre + k)
        codebook = g("codebook")
        write_w = g("feature_write_weights")[-1]          # [H,R] the last layer's write matrix
        packed_w = torch.cat([g("predecessor_gate.weight"), g("prev.weight")], 0)  # [2R,C]
        norm_w = f.get_tensor("norm.weight")               # the drafter's final norm, un-prefixed
    if codebook.dtype is not torch.bfloat16 or write_w.dtype is not torch.bfloat16:
        raise SystemExit("dspine_tables: this path assumes the drafter shipped bf16")
    V, C = codebook.shape
    H, R = write_w.shape
    if packed_w.shape != (2 * R, C) or norm_w.shape != (H,):
        raise SystemExit(f"dspine_tables: shape contract violated: codebook {tuple(codebook.shape)} "
                         f"write {tuple(write_w.shape)} packed {tuple(packed_w.shape)} norm {tuple(norm_w.shape)}")

    with safe_open(base, framework="pt") as f:
        if "lm_head.weight" not in f.keys():
            raise SystemExit(f"dspine_tables: {base} carries no lm_head.weight")
        head = f.get_slice("lm_head.weight")
        if head.get_shape()[0] != V:
            raise SystemExit(f"dspine_tables: head vocab {head.get_shape()[0]} != codebook vocab {V}")
        nwf = norm_w.to(torch.float32)
        wb = write_w.to(torch.bfloat16)
        pvb = packed_w.to(torch.bfloat16)
        sqrt_c = math.sqrt(C)
        tg, tsv = [], []
        for s in range(0, V, chunk):                       # the reference's chunking, same shapes
            e = min(s + chunk, V)
            rows = head[s:e]
            tg.append((rows.to(torch.float32) * nwf).to(torch.bfloat16) @ wb)
            tsv.append((sqrt_c * codebook[s:e].to(torch.float32)).to(torch.bfloat16) @ pvb.T)
            print(f"  {e}/{V}", end="\r", file=sys.stderr, flush=True)
        print(file=sys.stderr)
    tg = torch.cat(tg, 0).contiguous()
    tsv = torch.cat(tsv, 0).contiguous()
    save_file({"dspine.tg.weight": tg, "dspine.tsv.weight": tsv}, out)
    sz = lambda t: t.numel() * t.element_size() / 2**20
    print(f"{out}: dspine.tg.weight {tuple(tg.shape)} {sz(tg):.0f} MiB, "
          f"dspine.tsv.weight {tuple(tsv.shape)} {sz(tsv):.0f} MiB")
    return 0


def self_test():
    """The two tables, rebuilt row by row in fp32, against what build() emits for tiny tensors."""
    import torch
    from safetensors.torch import save_file
    import tempfile

    torch.manual_seed(0)
    V, H, R, C = 37, 16, 4, 8
    with tempfile.TemporaryDirectory() as d:
        codebook = torch.randn(V, C, dtype=torch.bfloat16)
        dr = os.path.join(d, "dr")
        os.makedirs(dr)
        save_file({"selected_prefix_bridge.codebook": codebook,
                   "selected_prefix_bridge.feature_write_weights":
                       torch.randn(3, H, R, dtype=torch.bfloat16),
                   "selected_prefix_bridge.predecessor_gate.weight":
                       torch.randn(R, C, dtype=torch.bfloat16),
                   "selected_prefix_bridge.prev.weight": torch.randn(R, C, dtype=torch.bfloat16),
                   "norm.weight": torch.randn(H, dtype=torch.bfloat16)},
                  os.path.join(dr, "model.safetensors"))
        head = torch.randn(V, H, dtype=torch.bfloat16)
        save_file({"lm_head.weight": head}, os.path.join(d, "base.safetensors"))
        out = os.path.join(d, "add.safetensors")
        build(dr, os.path.join(d, "base.safetensors"), out, chunk=8)   # 5 chunks over 37 rows

        from safetensors import safe_open
        with safe_open(out, framework="pt") as f:
            tg = f.get_tensor("dspine.tg.weight")
            tsv = f.get_tensor("dspine.tsv.weight")
        with safe_open(os.path.join(dr, "model.safetensors"), framework="pt") as f:
            w = f.get_tensor("selected_prefix_bridge.feature_write_weights")[-1].to(torch.float32)
            pv = torch.cat([f.get_tensor("selected_prefix_bridge.predecessor_gate.weight"),
                            f.get_tensor("selected_prefix_bridge.prev.weight")], 0).to(torch.float32)
            nw = f.get_tensor("norm.weight").to(torch.float32)
        for v in range(V):
            want = ((head[v].to(torch.float32) * nw).to(torch.bfloat16).to(torch.float32)
                    @ w).to(torch.bfloat16).to(torch.float32)
            got = tg[v].to(torch.float32)
            assert torch.allclose(got, want, rtol=2e-2, atol=2e-2), (v, (got - want).abs().max())
            want = (math.sqrt(C) * codebook[v].to(torch.float32) @ pv.T).to(torch.bfloat16).to(torch.float32)
            got = tsv[v].to(torch.float32)
            assert torch.allclose(got, want, rtol=2e-2, atol=2e-2), (v, (got - want).abs().max())
        assert tg.shape == (V, R) and tsv.shape == (V, 2 * R)
    print("self-test passed: 37 rows, 5 chunks, both tables within bf16 rounding of an fp32 rebuild")
    return 0


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="build a DSpine drafter's tg/tsv proposal tables")
    p.add_argument("--drafter", help="directory holding the DSpine drafter's model.safetensors")
    p.add_argument("--base", help="the target's safetensors checkpoint, for lm_head.weight")
    p.add_argument("--out", default="draft.dspine.safetensors")
    p.add_argument("--chunk", type=int, default=8192)
    p.add_argument("--self-test", action="store_true")
    a = p.parse_args()
    if a.self_test:
        sys.exit(self_test())
    if not a.drafter or not a.base:
        p.error("--drafter and --base are required unless --self-test")
    sys.exit(build(a.drafter, a.base, a.out, a.chunk))
