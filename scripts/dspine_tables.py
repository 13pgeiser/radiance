#!/usr/bin/env python3
# dspine_tables.py -- turn a DSpine drafter checkpoint into the planes radiance declares from it:
# the two vocabulary-wide proposal tables, the code bridge's matrices split one plane per layer, and
# the packed selector weight. One safetensors file for `rad-convert --add`.
#
#   uv run --with torch --with safetensors scripts/dspine_tables.py \
#       --drafter ~/.cache/huggingface/hub/.../snapshots/<rev> \
#       --base ~/.cache/huggingface/hub/.../amd__Qwen3.8-27B-Quark-AWQ-MXFP4/model.safetensors \
#       --out draft.dspine.safetensors
#   scripts/dspine_tables.py --self-test
#
# WHY A SCRIPT AND NOT A RECIPE. A recipe rule maps a name to a quantiser; it cannot build a tensor
# out of two others. Four of these planes are products or splits, so they are built here and merged
# into the checkpoint with rad-convert's --add, which runs before --draft-model.
#
# THE TWO TABLES. DSpine's proposal tail never runs the drafter's 5 layers once per draft. The
# reference folds three matrices into two lookups (dspine_mlx's build_serial_tables, mirroring
# sglang_dspine/kernels.py), and this reproduces its bf16 casts and fp32 multiplies in the same
# order so the numbers are the reference's:
#
#   tg[v,:]  = (lm_head[v,:] * norm_w).bf16 @ write_last.bf16          [V,R]   a candidate's own row
#   tsv[v,:] = (sqrt(C) * codebook[v]).bf16 @ packed[R:].T              [V,2R]  the PREDECESSOR's
#              row: the first R columns carry the gate weight, the last R the value weight
#
# At Qwen3.8's vocabulary those are 240 MiB and 480 MiB, chunked 8192 rows at a time, and the base
# checkpoint's head is read a slice at a time rather than loaded (19.8 GiB of bf16).
#
# THE SPLITS. The checkpoint stacks the bridge's per-layer matrices: `early_read_weights`
# [L-1,C,H], `read_weight` [C,H] for the last layer, `feature_write_weights` [L,H,R]. libr4d declares
# one 2-D plane per layer, so each is split. `packed_w` concatenates the three [R,C] selector
# weights into [3R,C], which turns the bridge's three gate/value projections into one GEMM.
#
# NOT SHIPPED. The codebook and `gate.bias` come straight from the drafter checkpoint, so they get
# no plane here. The bridge's L2 gain -- unit-normalise, then multiply by sqrt(C) -- is written by
# the served block with `fill` into the fp32 scalar operand `scale_rows` takes, so no weight is spent
# on a constant.
import argparse, math, os, sys

PREFIX = "draft.dspine."


def _open(drafter_dir):
    shard = os.path.join(drafter_dir, "model.safetensors")
    if not os.path.isfile(shard):
        raise SystemExit(f"dspine_tables: no {shard}; point --drafter at the snapshot directory")
    return shard


def _prefix(names):
    """The bridge's key prefix, found by looking for its codebook."""
    code = [n for n in names if n.endswith("codebook") or n.endswith("codebook.weight")]
    if len(code) != 1:
        raise SystemExit(f"dspine_tables: expected one codebook tensor, found {code}")
    return code[0][: code[0].rfind("codebook")]


def build(drafter_dir, base, out, chunk=8192):
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    shard = _open(drafter_dir)
    with safe_open(shard, framework="pt") as f:
        pre = _prefix(list(f.keys()))
        g = lambda k: f.get_tensor(pre + k)
        codebook = g("codebook")
        write_all = g("feature_write_weights")          # [L,H,R]
        read_early = g("early_read_weights") if pre + "early_read_weights" in f.keys() else None
        read_last = g("read_weight")                    # [C,H]
        packed_w = torch.cat([g("gate.weight"), g("predecessor_gate.weight"), g("prev.weight")], 0)
        norm_w = f.get_tensor("norm.weight")            # the drafter's final norm, un-prefixed
    if codebook.dtype is not torch.bfloat16 or write_all.dtype is not torch.bfloat16:
        raise SystemExit("dspine_tables: this path assumes the drafter shipped bf16")
    V, C = codebook.shape
    L, H, R = write_all.shape
    if packed_w.shape != (3 * R, C) or norm_w.shape != (H,) or read_last.shape != (C, H):
        raise SystemExit(f"dspine_tables: shape contract violated: codebook {tuple(codebook.shape)} "
                         f"write {tuple(write_all.shape)} packed {tuple(packed_w.shape)} "
                         f"norm {tuple(norm_w.shape)} read_last {tuple(read_last.shape)}")
    if read_early is not None and read_early.shape != (L - 1, C, H):
        raise SystemExit(f"dspine_tables: early_read_weights {tuple(read_early.shape)}, "
                         f"expected {tuple((L - 1, C, H))}")

    planes = {}
    for i in range(L - 1):
        planes[f"{PREFIX}read_w.{i}"] = (read_early[i] if read_early is not None
                                         else read_last).contiguous()
    planes[f"{PREFIX}read_last"] = read_last.contiguous()
    for i in range(L):
        planes[f"{PREFIX}write_w.{i}"] = write_all[i].contiguous()
    planes[f"{PREFIX}packed_w"] = packed_w.contiguous()

    with safe_open(base, framework="pt") as f:
        if "lm_head.weight" not in f.keys():
            raise SystemExit(f"dspine_tables: {base} carries no lm_head.weight")
        head = f.get_slice("lm_head.weight")
        if head.get_shape()[0] != V:
            raise SystemExit(f"dspine_tables: head vocab {head.get_shape()[0]} != codebook vocab {V}")
        nwf = norm_w.to(torch.float32)
        wb = write_all[-1].to(torch.bfloat16)
        pvb = packed_w[R:].to(torch.bfloat16)          # packed rows R: are [predecessor; prev]
        sqrt_c = math.sqrt(C)
        tg, tsv = [], []
        for s in range(0, V, chunk):                    # the reference's chunking, same shapes
            e = min(s + chunk, V)
            tg.append((head[s:e].to(torch.float32) * nwf).to(torch.bfloat16) @ wb)
            tsv.append((sqrt_c * codebook[s:e].to(torch.float32)).to(torch.bfloat16) @ pvb.T)
            print(f"  {e}/{V}", end="\r", file=sys.stderr, flush=True)
        print(file=sys.stderr)
    planes[f"{PREFIX}tg"] = torch.cat(tg, 0).contiguous()
    planes[f"{PREFIX}tsv"] = torch.cat(tsv, 0).contiguous()

    save_file(planes, out)
    tot = sum(t.numel() * t.element_size() for t in planes.values()) / 2**20
    print(f"{out}: {len(planes)} planes, {tot:.0f} MiB -- "
          f"tg {tuple(planes[f'{PREFIX}tg'].shape)}, tsv {tuple(planes[f'{PREFIX}tsv'].shape)}, "
          f"{L} write planes, {L} read planes, packed_w {tuple(packed_w.shape)}")
    return 0


def self_test():
    """Tiny tensors, then every emitted plane against a row-by-row fp32 rebuild."""
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file
    import tempfile

    torch.manual_seed(0)
    V, H, R, C, L = 37, 16, 4, 8, 3
    with tempfile.TemporaryDirectory() as d:
        dr = os.path.join(d, "dr"); os.makedirs(dr)
        codebook = torch.randn(V, C, dtype=torch.bfloat16)
        write_all = torch.randn(L, H, R, dtype=torch.bfloat16)
        early = torch.randn(L - 1, C, H, dtype=torch.bfloat16)
        read_last = torch.randn(C, H, dtype=torch.bfloat16)
        gate, pgate, prev = (torch.randn(R, C, dtype=torch.bfloat16) for _ in range(3))
        norm_w = torch.randn(H, dtype=torch.bfloat16)
        save_file({"selected_prefix_bridge.codebook": codebook,
                   "selected_prefix_bridge.feature_write_weights": write_all,
                   "selected_prefix_bridge.early_read_weights": early,
                   "selected_prefix_bridge.read_weight": read_last,
                   "selected_prefix_bridge.gate.weight": gate,
                   "selected_prefix_bridge.predecessor_gate.weight": pgate,
                   "selected_prefix_bridge.prev.weight": prev,
                   "selected_prefix_bridge.gate.bias": torch.randn(R, dtype=torch.bfloat16),
                   "norm.weight": norm_w}, os.path.join(dr, "model.safetensors"))
        head = torch.randn(V, H, dtype=torch.bfloat16)
        save_file({"lm_head.weight": head}, os.path.join(d, "base.safetensors"))
        out = os.path.join(d, "add.safetensors")
        build(dr, os.path.join(d, "base.safetensors"), out, chunk=8)   # 5 chunks over 37 rows

        with safe_open(out, framework="pt") as f:
            got = {k: f.get_tensor(k) for k in f.keys()}
        assert set(got) == {f"{PREFIX}tg", f"{PREFIX}tsv", f"{PREFIX}packed_w",
                            f"{PREFIX}read_last"} | {f"{PREFIX}read_w.{i}" for i in range(L - 1)} \
                                                  | {f"{PREFIX}write_w.{i}" for i in range(L)}, \
               sorted(got)
        assert torch.equal(got[f"{PREFIX}packed_w"], torch.cat([gate, pgate, prev], 0))
        for i in range(L - 1):
            assert torch.equal(got[f"{PREFIX}read_w.{i}"], early[i])
            assert torch.equal(got[f"{PREFIX}write_w.{i}"], write_all[i])
        assert torch.equal(got[f"{PREFIX}read_last"], read_last)
        assert got[f"{PREFIX}tg"].shape == (V, R) and got[f"{PREFIX}tsv"].shape == (V, 2 * R)

        w, nw = write_all[-1].to(torch.float32), norm_w.to(torch.float32)
        pv = torch.cat([pgate, prev], 0).to(torch.float32)
        for v in range(V):
            want = ((head[v].to(torch.float32) * nw).to(torch.bfloat16).to(torch.float32)
                    @ w).to(torch.bfloat16).to(torch.float32)
            got_v = got[f"{PREFIX}tg"][v].to(torch.float32)
            assert torch.allclose(got_v, want, rtol=2e-2, atol=2e-2), (v, (got_v - want).abs().max())
            want = (math.sqrt(C) * codebook[v].to(torch.float32) @ pv.T).to(torch.bfloat16) \
                   .to(torch.float32)
            got_v = got[f"{PREFIX}tsv"][v].to(torch.float32)
            assert torch.allclose(got_v, want, rtol=2e-2, atol=2e-2), (v, (got_v - want).abs().max())
    print(f"self-test passed: {V} rows over 5 chunks, {L} layers; the two tables land within bf16 "
          "rounding of an fp32 rebuild and the splits equal the checkpoint's slices")
    return 0


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="build a DSpine drafter's planes for rad-convert --add")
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
