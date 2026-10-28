#!/usr/bin/env python3
"""few_layers_27b.py -- the no-card gate model: layers 0-3 of the REAL Qwen3.8-27B (three
gated-delta-net layers and one full-attention layer, the embed, the final norm and the head)
sliced out of the real bf16 checkpoint AND the real published EXL3 export, into two small
checkpoint directories the rad-convert of this tree can serve on the host (the 1.12.0 host
backend caps one "card" near 11 GiB, which a 4-layer slice fits).

    few_layers_27b.py <bf16-src-dir> <exl3-src-dir> <out-dir> [layers ...]

writes
    <out>/bf16/    config.json (num_hidden_layers = len(layers)) + model.safetensors (those
                   layers + embed + final norm + head, verbatim bf16 bytes)
    <out>/exl3/    config.json (quantization_config from the export) + model.safetensors
                   (every tensor of those layers the export holds: the trellis/suh/svh/marker
                   planes, the plain a|b, convs and norms; plus the head's)

The rad-convert arms (both with --tokenizer):
    rad-convert <out>/bf16 -o test-bf16.rad
    EXL3_SRC=<out>/exl3 rad-convert <out>/bf16 --recipe q38-27b-exl3-ladder.recipe \
        --set quantization_config.quant_method=exl3 -o test-exl3-rad
then tools/host_kld_gate.sh test-bf16.rad test-exl3.rad
"""
import json
import struct
import sys
from pathlib import Path

NAMES = [
    "model.language_model.embed_tokens.weight",
    "model.language_model.norm.weight",
    "lm_head.weight",
]


def read_header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n))


def build(src: Path, index_name: str, want, out: Path, cfg: dict):
    wm = json.loads((src / index_name).read_text())["weight_map"]
    hdrs = {}

    def hdr_of(f):
        if f not in hdrs:
            hdrs[f] = read_header(src / f)
        return hdrs[f]

    data = bytearray()
    members = []
    off = 0
    for name in want:
        if name not in wm:
            continue
        t = hdr_of(wm[name])[name]
        f = open(src / wm[name], "rb")
        n = struct.unpack("<Q", f.read(8))[0]
        lo, hi = t["data_offsets"]
        f.seek(8 + n + lo)   # the file's data_offsets are relative to the end of the header
        payload = f.read(hi - lo)
        f.close()
        data += payload
        members.append((name, t, off))
        off += len(payload)

    header = {"__metadata__": {"format": "pt"}}
    for name, t, o in members:
        header[name] = {"dtype": t["dtype"], "shape": t["shape"],
                       "data_offsets": [o, o + (t["data_offsets"][1] - t["data_offsets"][0])]}
    hb = json.dumps(header).encode()
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        f.write(bytes(data))
    (out.parent / "config.json").write_text(json.dumps(cfg))
    print(f"  {out}: {len(members)} tensors, {len(data)/1e6:.0f} MB")


def layer_tensors(wm, layers):
    return [n for n in wm if any(n.startswith(f"model.language_model.layers.{l}.") for l in layers)]


def main():
    src_bf16 = Path(sys.argv[1])
    src_exl3 = Path(sys.argv[2])
    out = Path(sys.argv[3])
    layers = [int(x) for x in sys.argv[4:]] or [0, 1, 2, 3]

    cfg_bf16 = json.loads((src_bf16 / "config.json").read_text())
    cfg_ex = json.loads((src_exl3 / "config.json").read_text())
    for cfg in (cfg_bf16, cfg_ex):
        tc = cfg.get("text_config", cfg)
        tc["num_hidden_layers"] = len(layers)
        for key in ("vision_config",):
            if key in cfg:
                del cfg[key]
            elif key in tc:
                del tc[key]

    wm_b = json.loads((src_bf16 / "model.safetensors.index.json").read_text())["weight_map"]
    wm_e = json.loads((src_exl3 / "model.safetensors.index.json").read_text())["weight_map"]

    build(src_bf16, "model.safetensors.index.json",
          NAMES + layer_tensors(wm_b, layers), out / "bf16" / "model.safetensors", cfg_bf16)
    want_ex = [n for n in NAMES if n in wm_e]
    want_ex += [n for n in wm_e if n.startswith("lm_head.")]
    want_ex += layer_tensors(wm_e, layers)
    build(src_exl3, "model.safetensors.index.json", want_ex,
          out / "exl3" / "model.safetensors", cfg_ex)
    print(f"layers {layers} ready under {out}")


if __name__ == "__main__":
    main()
