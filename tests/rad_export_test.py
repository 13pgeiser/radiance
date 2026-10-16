#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""tools/rad-export without a GPU, a docker or a network: the LoRA merge against W + scale*B@A,
the refusals, and recipe selection over the recipes in data/recipes.

    python3 tests/rad_export_test.py          # needs torch + safetensors (CPU only)
"""
import importlib.machinery, importlib.util, json, os, sys, tempfile, types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("HIP_VISIBLE_DEVICES", "")
import torch
from safetensors.torch import load_file, save_file

ROOT = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
loader = importlib.machinery.SourceFileLoader("rad_export", os.path.join(ROOT, "tools", "rad-export"))
rx = importlib.util.module_from_spec(importlib.util.spec_from_loader("rad_export", loader))
loader.exec_module(rx)

failures = []


def check(name, ok, detail=""):
    print(("ok   " if ok else "FAIL ") + name + (f"  {detail}" if detail and not ok else ""))
    if not ok:
        failures.append(name)


def refused(fn):
    try:
        fn()
    except SystemExit as e:
        return e.code not in (0, None)
    return False


def make_base(d, prefix="model."):
    torch.manual_seed(0)
    w = {f"{prefix}layers.0.self_attn.q_proj.weight": torch.randn(64, 32, dtype=torch.bfloat16),
         f"{prefix}layers.0.mlp.down_proj.weight": torch.randn(32, 48, dtype=torch.bfloat16),
         f"{prefix}norm.weight": torch.ones(32, dtype=torch.bfloat16)}
    os.makedirs(d)
    save_file(dict(list(w.items())[:2]), os.path.join(d, "a.safetensors"))
    save_file(dict(list(w.items())[2:]), os.path.join(d, "b.safetensors"))
    json.dump({"_name_or_path": "org/Tiny"}, open(os.path.join(d, "config.json"), "w"))
    open(os.path.join(d, "tokenizer.json"), "w").write("{}")
    return w


def make_adapter(d, cfg, extra=None):
    torch.manual_seed(1)
    t = {"base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": torch.randn(4, 32),
         "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": torch.randn(64, 4),
         "base_model.model.model.layers.0.mlp.down_proj.lora_A.weight": torch.randn(8, 48),
         "base_model.model.model.layers.0.mlp.down_proj.lora_B.weight": torch.randn(32, 8)}
    t.update(extra or {})
    os.makedirs(d)
    save_file(t, os.path.join(d, "adapter_model.safetensors"))
    json.dump({"peft_type": "LORA", "r": 4, "lora_alpha": 8, "base_model_name_or_path": "org/Tiny", **cfg},
              open(os.path.join(d, "adapter_config.json"), "w"))
    return t


def merged(out):
    m = {}
    idx = json.load(open(os.path.join(out, "model.safetensors.index.json")))["weight_map"]
    for f in set(idx.values()):
        m.update(load_file(os.path.join(out, f)))
    return m, idx


def expect(base, ad, scales, prefix="model."):
    e = {}
    for k, w in base.items():
        mod = k[len(prefix):-len(".weight")]
        a = ad.get(f"base_model.model.model.{mod}.lora_A.weight")
        e[k] = (w.float() + (ad[f"base_model.model.model.{mod}.lora_B.weight"].float() @ a.float()) * scales[mod]).to(w.dtype) if a is not None else w
    return e


with tempfile.TemporaryDirectory() as tmp:
    # 1. plain LoRA with a per-module rank and alpha
    base = make_base(f"{tmp}/base")
    ad = make_adapter(f"{tmp}/ad", {"rank_pattern": {"down_proj": 8}, "alpha_pattern": {"down_proj": 4}})
    rx.merge_lora(f"{tmp}/ad", f"{tmp}/base", f"{tmp}/out")
    got, idx = merged(f"{tmp}/out")
    want = expect(base, ad, {"layers.0.self_attn.q_proj": 8 / 4, "layers.0.mlp.down_proj": 4 / 8, "norm": 0})
    check("merge: W + alpha/r * B@A, rank_pattern/alpha_pattern", all(torch.equal(got[k], want[k]) for k in want))
    check("merge: index names every tensor once", sorted(idx) == sorted(base))
    check("merge: tokenizer and config copied", os.path.exists(f"{tmp}/out/tokenizer.json") and os.path.exists(f"{tmp}/out/config.json"))

    # 2. rsLoRA scale alpha/sqrt(r)
    make_adapter(f"{tmp}/ad2", {"use_rslora": True})
    rx.merge_lora(f"{tmp}/ad2", f"{tmp}/base", f"{tmp}/out2")
    got2, _ = merged(f"{tmp}/out2")
    want2 = expect(base, ad, {"layers.0.self_attn.q_proj": 8 / 4 ** 0.5, "layers.0.mlp.down_proj": 8 / 4 ** 0.5, "norm": 0})  # config r, not the tensor's
    check("merge: rsLoRA alpha/sqrt(r)", all(torch.equal(got2[k], want2[k]) for k in want2))

    # 3. a VLM checkpoint keeps the text model under model.language_model.
    vbase = make_base(f"{tmp}/vbase", prefix="model.language_model.")
    rx.merge_lora(f"{tmp}/ad", f"{tmp}/vbase", f"{tmp}/vout")
    gotv, _ = merged(f"{tmp}/vout")
    wantv = expect(vbase, ad, {"layers.0.self_attn.q_proj": 2, "layers.0.mlp.down_proj": 0.5, "norm": 0}, prefix="model.language_model.")
    check("merge: model.language_model. prefix", all(torch.equal(gotv[k], wantv[k]) for k in wantv))

    # 4. what it must refuse rather than merge wrong
    make_adapter(f"{tmp}/ad3", {}, {"base_model.model.model.embed_tokens.lora_embedding_A": torch.randn(4, 10)})
    check("refuse: embedding LoRA", refused(lambda: rx.merge_lora(f"{tmp}/ad3", f"{tmp}/base", f"{tmp}/o3")))
    make_adapter(f"{tmp}/ad4", {"use_dora": True})
    check("refuse: DoRA", refused(lambda: rx.merge_lora(f"{tmp}/ad4", f"{tmp}/base", f"{tmp}/o4")))
    make_adapter(f"{tmp}/ad5", {}, {"base_model.model.model.layers.0.self_attn.k_proj.lora_A.weight": torch.randn(4, 32),
                                    "base_model.model.model.layers.0.self_attn.k_proj.lora_B.weight": torch.randn(64, 4)})
    check("refuse: a target the base lacks", refused(lambda: rx.merge_lora(f"{tmp}/ad5", f"{tmp}/base", f"{tmp}/o5")))

    # 5. Hub cache: a snapshot whose weights are still downloading is not a checkpoint yet
    snap = f"{tmp}/hub/models--org--Tiny/snapshots/abc"
    os.makedirs(snap)
    json.dump({}, open(f"{snap}/config.json", "w"))
    json.dump({"weight_map": {"x": "model-00001-of-00001.safetensors"}}, open(f"{snap}/model.safetensors.index.json", "w"))
    check("hub cache: partial snapshot skipped", rx.hub_snapshot("org/Tiny", [f"{tmp}/hub"]) is None)
    open(f"{snap}/model-00001-of-00001.safetensors", "w").write("x")
    check("hub cache: complete snapshot found", rx.hub_snapshot("org/Tiny", [f"{tmp}/hub"]) == snap)

# 6. every shipped recipe parses; auto picks the stock model's bf16 recipe or asks
recipes = [rx.read_recipe(os.path.join(ROOT, "data", "recipes", f)) for f in sorted(os.listdir(os.path.join(ROOT, "data", "recipes"))) if f.endswith(".recipe")]
check(f"recipes: {len(recipes)} parse", len(recipes) > 0 and all(r["name"] for r in recipes))
by = {r["name"]: r for r in recipes}
if "minicpm5-2b-bf16-dspark" in by:
    r = by["minicpm5-2b-bf16-dspark"]
    check("recipe: minicpm5 dspark names its drafter", bool(r["draft"]), r)
    pick, _ = rx.pick_recipe(types.SimpleNamespace(recipe="auto"), {}, recipes, ["openbmb/MiniCPM5-2B", "MiniCPM5-2B"])
    check("auto: MiniCPM5-2B -> minicpm5-2b-bf16-dspark", pick["name"] == "minicpm5-2b-bf16-dspark", pick["name"])
check("auto: an unknown model asks for --recipe",
      refused(lambda: rx.pick_recipe(types.SimpleNamespace(recipe="auto"), {}, recipes, ["org/NoSuchModel-9B", "NoSuchModel-9B"])))
pin, _ = rx.pick_recipe(types.SimpleNamespace(recipe="auto"), {"recipes": {"NoSuchModel": recipes[0]["name"]}}, recipes, ["org/NoSuchModel-9B"])
check("auto: the config pins a recipe", pin["name"] == recipes[0]["name"])
check("recipes needing calibration are never auto-picked", not any(r["calib"] for r in recipes if r["name"] == "minicpm5-2b-bf16-dspark"))

print(f"\n{'FAILED: ' + ', '.join(failures) if failures else 'all passed'}")
sys.exit(1 if failures else 0)
