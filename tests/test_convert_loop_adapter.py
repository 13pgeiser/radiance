#!/usr/bin/env python3
"""Unit tests for tools/convert_loop_adapter.py (synthetic full adapter + roundtrip)."""

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import convert_loop_adapter as conv


def make_synthetic_hf_adapter(core_start: int = 16, core_end: int = 32, n_coda: int = 8) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(1234)
    d = 16
    hn = 4 * d
    k_dim = 8
    v_dim = 12
    n_hv = 4
    q_dim = 8
    kv_dim = 4
    n_exp = 8
    n_sh = 8
    erank = 8
    mrank = 8
    lrank = 4

    t: dict[str, np.ndarray] = {
        "workspace_entry.norm_a.weight": rng.normal(1.0, 0.1, (hn,)).astype(np.float32),
        "workspace_entry.norm_s.weight": rng.normal(1.0, 0.1, (hn,)).astype(np.float32),
        "workspace_entry.g_state_base": rng.normal(0.0, 0.2, (hn,)).astype(np.float32),
        "workspace_entry.g_state_pass": rng.normal(0.0, 0.1, (7, hn)).astype(np.float32),
        "workspace_entry.g_state_rem": rng.normal(0.0, 0.1, (7, hn)).astype(np.float32),
        "workspace_entry.g_mix_base": rng.normal(0.1, 0.1, (hn,)).astype(np.float32),
        "workspace_entry.g_mix_pass": rng.normal(0.0, 0.1, (7, hn)).astype(np.float32),
        "workspace_entry.g_mix_rem": rng.normal(0.0, 0.1, (7, hn)).astype(np.float32),
        "workspace_entry.entry_a": rng.normal(0.0, 0.1, (erank, 2 * hn)).astype(np.float32),
        "workspace_entry.entry_b": rng.normal(0.0, 0.1, (hn, erank)).astype(np.float32),
    }

    def add_lora(pfx: str, out_dim: int, in_dim: int, cond: bool) -> None:
        t[f"{pfx}.lora_a"] = rng.normal(0.0, 0.1, (lrank, in_dim)).astype(np.float32)
        t[f"{pfx}.lora_b"] = rng.normal(0.0, 0.1, (out_dim, lrank)).astype(np.float32)
        if cond:
            t[f"{pfx}.pass_delta"] = rng.normal(0.0, 0.1, (7, lrank)).astype(np.float32)
            t[f"{pfx}.rem_delta"] = rng.normal(0.0, 0.1, (7, lrank)).astype(np.float32)

    def add_layer(lid: int, pfx: str, cond: bool) -> None:
        if (lid + 1) % 4 == 0:
            add_lora(f"{pfx}.self_attn.q_proj", 2 * q_dim, d, cond)
            add_lora(f"{pfx}.self_attn.k_proj", kv_dim, d, cond)
            add_lora(f"{pfx}.self_attn.v_proj", kv_dim, d, cond)
            add_lora(f"{pfx}.self_attn.o_proj", d, q_dim, cond)
        else:
            add_lora(f"{pfx}.linear_attn.in_proj_qkv", 2 * k_dim + v_dim, d, cond)
            add_lora(f"{pfx}.linear_attn.in_proj_z", v_dim, d, cond)
            add_lora(f"{pfx}.linear_attn.in_proj_a", n_hv, d, cond)
            add_lora(f"{pfx}.linear_attn.in_proj_b", n_hv, d, cond)
            add_lora(f"{pfx}.linear_attn.out_proj", d, v_dim, cond)
        add_lora(f"{pfx}.mlp.gate", n_exp, d, cond)
        add_lora(f"{pfx}.mlp.shared_expert.gate_proj", n_sh, d, cond)
        add_lora(f"{pfx}.mlp.shared_expert.up_proj", n_sh, d, cond)
        add_lora(f"{pfx}.mlp.shared_expert.down_proj", d, n_sh, cond)

    for i in range(core_end - core_start):
        lid = core_start + i
        mp = f"core_steps.{i}.mixer."
        t[f"{mp}norm.weight"] = rng.normal(1.0, 0.1, (hn,)).astype(np.float32)
        t[f"{mp}gamma"] = rng.normal(0.2, 0.1, (hn,)).astype(np.float32)
        t[f"{mp}gamma_pass"] = rng.normal(0.0, 0.1, (7, hn)).astype(np.float32)
        t[f"{mp}gamma_rem"] = rng.normal(0.0, 0.1, (7, hn)).astype(np.float32)
        t[f"{mp}delta_kappa"] = rng.normal(0.0, 0.1, (hn,)).astype(np.float32)
        t[f"{mp}dkappa_pass"] = rng.normal(0.0, 0.05, (7, hn)).astype(np.float32)
        t[f"{mp}dkappa_rem"] = rng.normal(0.0, 0.05, (7, hn)).astype(np.float32)
        t[f"{mp}mix_a"] = rng.normal(0.0, 0.1, (mrank, hn)).astype(np.float32)
        t[f"{mp}mix_b"] = rng.normal(0.0, 0.1, (hn, mrank)).astype(np.float32)
        add_layer(lid, f"core_steps.{i}.layer", True)

    for j in range(n_coda):
        add_layer(core_end + j, f"coda.{j}", False)

    return t


class ConvertLoopAdapterTest(unittest.TestCase):
    def test_synthetic_roundtrip_and_parity(self) -> None:
        src = make_synthetic_hf_adapter()
        cfg = conv.infer_config(src, {"core_start": 16, "core_end": 32, "coda_lora_layers": 8, "lora_alpha": 32.0})
        out, meta = conv.convert_tensors(src, cfg)
        err = conv.verify_conversion(src, out, cfg)
        self.assertLess(err, 1.5e-2)
        self.assertEqual(meta["loop.core_start"], "16")
        self.assertEqual(meta["loop.core_end"], "32")
        self.assertEqual(meta["loop.mixer_mode"], "mprev")
        self.assertEqual(meta["loop.rms_match_ns"], "0")
        self.assertIn("loop.pass1.16.ssm_inz.lora_b", out)
        self.assertIn("loop.pass1.19.attn_qg.lora_b", out)
        self.assertIn("loop.coda.32.sh_gu.lora_b", out)

        with tempfile.TemporaryDirectory() as td:
            in_path = Path(td) / "ckpt.safetensors"
            out_path = Path(td) / "radiance_loop.safetensors"
            conv.save_safetensors(in_path, {k: ("F32", v) for k, v in src.items()}, {})
            rc = conv.main(["--input", str(in_path), "--output", str(out_path), "--verify"])
            self.assertEqual(rc, 0)
            re_meta, re_t = conv.load_safetensors(out_path)
            self.assertEqual(re_meta["format"], "radiance.qwen4_loop.v1")
            self.assertEqual(len(re_t), len(out))

    def test_verify_rejects_short_norm_nan_and_corrupted_router_preserving_output(self) -> None:
        src = make_synthetic_hf_adapter()
        cfg = conv.infer_config(src, {"core_start": 16, "core_end": 32, "coda_lora_layers": 8, "lora_alpha": 32.0})

        bad_norm = dict(src)
        bad_norm["core_steps.0.mixer.norm.weight"] = np.ones((1,), dtype=np.float32)
        with self.assertRaises(ValueError):
            conv.convert_tensors(bad_norm, cfg)

        out_nan, _ = conv.convert_tensors(src, cfg)
        arr_nan = out_nan["loop.mixer.16.mix_b_eff.weight"][1].copy()
        arr_nan[0, 0] = np.nan
        out_nan["loop.mixer.16.mix_b_eff.weight"] = ("BF16", arr_nan)
        with self.assertRaises(RuntimeError):
            conv.verify_conversion(src, out_nan, cfg)

        out_clean, _ = conv.convert_tensors(src, cfg)
        out_zero, _ = conv.convert_tensors(src, cfg)
        dt, arr_r = out_zero["loop.pass1.16.router.lora_b"]
        out_zero["loop.pass1.16.router.lora_b"] = (dt, np.zeros_like(arr_r))
        err_clean = conv.verify_conversion(src, out_clean, cfg)
        err_zero = conv.verify_conversion(src, out_zero, cfg)
        self.assertGreater(err_zero, max(0.05, err_clean * 5.0))

        with tempfile.TemporaryDirectory() as td:
            bad_in = Path(td) / "bad.safetensors"
            out_path = Path(td) / "existing.safetensors"
            out_path.write_bytes(b"KEEP_EXISTING")
            bad_src = dict(src)
            bad_src["core_steps.0.mixer.mix_b"] = np.full_like(src["core_steps.0.mixer.mix_b"], np.nan)
            conv.save_safetensors(bad_in, {k: ("F32", v) for k, v in bad_src.items()}, {})
            with self.assertRaises(RuntimeError):
                conv.main(["--input", str(bad_in), "--output", str(out_path), "--verify"])
            self.assertEqual(out_path.read_bytes(), b"KEEP_EXISTING")


if __name__ == "__main__":
    unittest.main()
