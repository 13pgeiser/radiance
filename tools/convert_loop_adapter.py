#!/usr/bin/env python3
"""Convert a Hugging Face / Strata Looped-Qwen3.8-Flash-Next checkpoint into a
pre-folded Radiance loop sidecar (.safetensors) for T=2 execution.

All per-pass/per-remaining-step conditioning gates (p_idx=0, rem_idx=0 for T=2),
workspace_entry.g_mix, mixer.gamma, 1 + mixer.delta_kappa, and LoRA alpha/rank
scaling are folded at conversion time so inference runs zero dynamic gate math.
Stacked projection LoRAs (ssm_inz, ssm_ab, sh_gu) are packed into block-diagonal
Radiance layout so TP=1..3 row/part sharding slices each branch cleanly.
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np


_DTYPE_FROM_ST = {
    "F32": np.dtype("<f4"),
    "F16": np.dtype("<f2"),
    "I64": np.dtype("<i8"),
    "I32": np.dtype("<i4"),
    "U8": np.dtype("u1"),
}

_ST_DTYPE_BYTES = {
    "F32": 4,
    "BF16": 2,
    "F16": 2,
    "I64": 8,
    "I32": 4,
    "U8": 1,
}


def bf16_to_f32(raw: bytes, shape: Tuple[int, ...]) -> np.ndarray:
    u16 = np.frombuffer(raw, dtype="<u2").reshape(shape)
    u32 = u16.astype(np.uint32) << 16
    return u32.view(np.float32)


def f32_to_bf16_bytes(arr: np.ndarray) -> bytes:
    """Round-to-nearest-even FP32 -> IEEE BF16 bytes (pure NumPy, no torch needed)."""
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    u32 = f32.view(np.uint32)
    # Handle NaN by preserving quiet NaN payload; round-to-nearest-even otherwise.
    rounding_bias = 0x7FFF + ((u32 >> 16) & 1)
    is_nan = np.isnan(f32)
    rounded = np.where(is_nan, u32 | 0x00400000, u32 + rounding_bias)
    bf16 = (rounded >> 16).astype("<u2")
    return bf16.tobytes()


def load_safetensors(path: Path) -> Tuple[Dict[str, str], Dict[str, np.ndarray]]:
    with path.open("rb") as f:
        hdr_len_bytes = f.read(8)
        if len(hdr_len_bytes) != 8:
            raise ValueError(f"{path}: truncated safetensors header length")
        (hdr_len,) = struct.unpack("<Q", hdr_len_bytes)
        hdr = json.loads(f.read(hdr_len).decode("utf-8"))
        data_base = 8 + hdr_len
        meta = hdr.pop("__metadata__", {}) or {}
        tensors: Dict[str, np.ndarray] = {}
        for name, info in hdr.items():
            dtype_str = info["dtype"]
            shape = tuple(int(d) for d in info["shape"])
            start, end = int(info["data_offsets"][0]), int(info["data_offsets"][1])
            f.seek(data_base + start)
            raw = f.read(end - start)
            expected_bytes = int(np.prod(shape, dtype=np.int64)) * _ST_DTYPE_BYTES[dtype_str]
            if len(raw) != expected_bytes:
                raise ValueError(f"{path}: {name} expected {expected_bytes}B, got {len(raw)}B")
            if dtype_str == "BF16":
                arr = bf16_to_f32(raw, shape)
            elif dtype_str in _DTYPE_FROM_ST:
                arr = np.frombuffer(raw, dtype=_DTYPE_FROM_ST[dtype_str]).reshape(shape).astype(np.float32)
            else:
                raise ValueError(f"{path}: unsupported safetensors dtype {dtype_str} for {name}")
            tensors[name] = np.ascontiguousarray(arr)
    return meta, tensors


def save_safetensors(
    path: Path,
    tensors: Dict[str, Tuple[str, np.ndarray]],
    metadata: Dict[str, str],
) -> None:
    header: Dict[str, object] = {"__metadata__": {str(k): str(v) for k, v in metadata.items()}}
    blobs: List[bytes] = []
    offset = 0
    for name in sorted(tensors.keys()):
        st_dtype, arr = tensors[name]
        if st_dtype == "F32":
            arr_c = np.ascontiguousarray(arr, dtype="<f4")
            raw = arr_c.tobytes()
        elif st_dtype == "BF16":
            raw = f32_to_bf16_bytes(arr)
        else:
            raise ValueError(f"Unsupported output dtype {st_dtype} for {name}")
        end = offset + len(raw)
        header[name] = {
            "dtype": st_dtype,
            "shape": [int(d) for d in arr.shape],
            "data_offsets": [offset, end],
        }
        blobs.append(raw)
        offset = end

    hdr_bytes = json.dumps(header, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    pad = (8 - (len(hdr_bytes) % 8)) % 8
    if pad:
        hdr_bytes += b" " * pad

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for blob in blobs:
            f.write(blob)
    os.replace(tmp_path, path)


def _clamp_slot(idx: int, n_slots: int, max_slot: Optional[int]) -> int:
    limit = n_slots - 1 if max_slot is None else min(n_slots - 1, max_slot)
    return max(0, min(idx, limit))


def fold_lora_pair(
    tensors: Dict[str, np.ndarray],
    key_prefix: str,
    *,
    lora_alpha: float,
    p_idx: Optional[int],
    rem_idx: Optional[int],
    per_pass: bool,
    max_slot: Optional[int],
) -> Tuple[np.ndarray, np.ndarray]:
    a = np.asarray(tensors[f"{key_prefix}.lora_a"], dtype=np.float32)
    b = np.asarray(tensors[f"{key_prefix}.lora_b"], dtype=np.float32)
    rank = int(a.shape[0])
    scale = float(lora_alpha) / float(rank)
    if (
        per_pass
        and p_idx is not None
        and rem_idx is not None
        and f"{key_prefix}.pass_delta" in tensors
    ):
        pd = np.asarray(tensors[f"{key_prefix}.pass_delta"], dtype=np.float32)
        rd = np.asarray(tensors[f"{key_prefix}.rem_delta"], dtype=np.float32)
        pi = _clamp_slot(p_idx, pd.shape[0], max_slot)
        ri = _clamp_slot(rem_idx, rd.shape[0], max_slot)
        gate = 1.0 + pd[pi] + rd[ri]
    else:
        gate = np.ones((rank,), dtype=np.float32)
    b_eff = b * (gate * scale)[None, :]
    return np.ascontiguousarray(a), np.ascontiguousarray(b_eff)


def pack_block_diag_lora(
    parts: List[Tuple[np.ndarray, np.ndarray]]
) -> Tuple[np.ndarray, np.ndarray]:
    """Stack [(A_i, B_i)] into (cat(A_i, axis=0), block_diag(B_i))."""
    a_cat = np.concatenate([a for a, _ in parts], axis=0)
    tot_n = sum(int(b.shape[0]) for _, b in parts)
    tot_r = sum(int(b.shape[1]) for _, b in parts)
    b_bd = np.zeros((tot_n, tot_r), dtype=np.float32)
    r_off = 0
    c_off = 0
    for _, b in parts:
        nr, nc = int(b.shape[0]), int(b.shape[1])
        b_bd[r_off : r_off + nr, c_off : c_off + nc] = b
        r_off += nr
        c_off += nc
    return np.ascontiguousarray(a_cat), np.ascontiguousarray(b_bd)


def infer_config(
    tensors: Dict[str, np.ndarray],
    ckpt_json: Optional[dict],
) -> dict:
    core_indices = sorted(
        {
            int(k.split(".")[1])
            for k in tensors
            if k.startswith("core_steps.") and k.split(".")[1].isdigit()
        }
    )
    coda_indices = sorted(
        {
            int(k.split(".")[1])
            for k in tensors
            if k.startswith("coda.") and k.split(".")[1].isdigit()
        }
    )
    if not core_indices or core_indices != list(range(len(core_indices))):
        raise ValueError(f"Expected contiguous core_steps indices 0..K-1, got {core_indices}")

    n_core = len(core_indices)
    n_coda = len(coda_indices)
    if coda_indices and coda_indices != list(range(n_coda)):
        raise ValueError(f"Expected contiguous coda indices 0..C-1, got {coda_indices}")

    # Auto-detect full attention interval alignment so physical layer IDs match qwen4exp (4,8,...,48 -> 3,7,...,47).
    full_attn_offsets = {
        i
        for i in core_indices
        if f"core_steps.{i}.layer.self_attn.q_proj.lora_a" in tensors
    }
    inferred_cs = 16 if n_core == 16 and 3 in full_attn_offsets else 12
    cfg = {
        "core_start": int(ckpt_json.get("core_start", inferred_cs)) if ckpt_json else inferred_cs,
        "core_end": int(ckpt_json.get("core_end", inferred_cs + n_core)) if ckpt_json else (inferred_cs + n_core),
        "coda_lora_layers": int(ckpt_json.get("coda_lora_layers", n_coda)) if ckpt_json else n_coda,
        "lora_alpha": float(ckpt_json.get("lora_alpha", 32.0)) if ckpt_json else 32.0,
        "per_pass_conditioning": bool(ckpt_json.get("per_pass_conditioning", True)) if ckpt_json else True,
        "full_attn_interval": int(ckpt_json.get("full_attn_interval", 4)) if ckpt_json else 4,
        "rms_match_ns": int(ckpt_json.get("rms_match_ns", 0)) if ckpt_json else 0,
    }
    if cfg["core_end"] - cfg["core_start"] != n_core:
        raise ValueError(
            f"Config core span [{cfg['core_start']}, {cfg['core_end']}) != {n_core} core_steps"
        )
    if cfg["coda_lora_layers"] != n_coda:
        raise ValueError(f"Config coda_lora_layers={cfg['coda_lora_layers']} != {n_coda}")
    return cfg


def convert_tensors(
    tensors: Dict[str, np.ndarray],
    cfg: dict,
    *,
    num_passes: int = 2,
    p_idx: int = 0,
    rem_idx: int = 0,
) -> Tuple[Dict[str, Tuple[str, np.ndarray]], Dict[str, str]]:
    if num_passes != 2:
        raise ValueError("This converter targets T=2 Radiance sidecars (num_passes=2)")

    cs = int(cfg["core_start"])
    ce = int(cfg["core_end"])
    n_core = ce - cs
    n_coda = int(cfg["coda_lora_layers"])
    alpha = float(cfg["lora_alpha"])
    per_pass = bool(cfg["per_pass_conditioning"])
    interval = int(cfg["full_attn_interval"])
    rms_match_ns = int(cfg["rms_match_ns"])
    max_slot = None  # ckpt_final matches _clamp_slot(..., max_slot=None) for T=2 (slots 0, 0).

    out: Dict[str, Tuple[str, np.ndarray]] = {}

    # 1. Workspace entry
    norm_a = tensors["workspace_entry.norm_a.weight"]
    norm_s = tensors["workspace_entry.norm_s.weight"]
    if norm_a.ndim != 1:
        raise ValueError(f"norm_a shape mismatch: {norm_a.shape}")
    hn = int(norm_a.shape[0])
    if norm_s.shape != (hn,):
        raise ValueError(f"norm_s shape mismatch: {norm_s.shape} vs {(hn,)}")

    gs = tensors["workspace_entry.g_state_base"].copy()
    gm = tensors["workspace_entry.g_mix_base"].copy()
    if gs.shape != (hn,):
        raise ValueError(f"g_state_base shape mismatch: {gs.shape} vs {(hn,)}")
    if gm.shape != (hn,):
        raise ValueError(f"g_mix_base shape mismatch: {gm.shape} vs {(hn,)}")
    if per_pass and "workspace_entry.g_state_pass" in tensors:
        ns = tensors["workspace_entry.g_state_pass"].shape[0]
        pi = _clamp_slot(p_idx, ns, max_slot)
        ri = _clamp_slot(rem_idx, ns, max_slot)
        gs_p = tensors["workspace_entry.g_state_pass"][pi]
        gs_r = tensors["workspace_entry.g_state_rem"][ri]
        gm_p = tensors["workspace_entry.g_mix_pass"][pi]
        gm_r = tensors["workspace_entry.g_mix_rem"][ri]
        for nm, arr in (("g_state_pass", gs_p), ("g_state_rem", gs_r), ("g_mix_pass", gm_p), ("g_mix_rem", gm_r)):
            if arr.shape != (hn,):
                raise ValueError(f"{nm} shape mismatch: {arr.shape} vs {(hn,)}")
        gs = gs + gs_p + gs_r
        gm = gm + gm_p + gm_r

    tanh_gs = np.tanh(gs).astype(np.float32)
    entry_a = tensors["workspace_entry.entry_a"]
    entry_b = tensors["workspace_entry.entry_b"]
    if entry_a.ndim != 2 or entry_a.shape[1] != 2 * hn:
        raise ValueError(f"workspace_entry.entry_a unexpected shape {entry_a.shape}")
    entry_rank = int(entry_a.shape[0])
    if entry_b.shape != (hn, entry_rank):
        raise ValueError(f"workspace_entry.entry_b unexpected shape {entry_b.shape}")

    # HF concatenates [ns, na] along the input dim: [:hn] acts on ns, [hn:] acts on na.
    a_s = np.ascontiguousarray(entry_a[:, :hn])
    a_a = np.ascontiguousarray(entry_a[:, hn:])
    b_eff = np.ascontiguousarray(entry_b * gm[:, None])

    out["loop.entry.norm_a.weight"] = ("F32", norm_a)
    out["loop.entry.norm_s.weight"] = ("F32", norm_s)
    out["loop.entry.tanh_gs.weight"] = ("F32", tanh_gs)
    out["loop.entry.a_s.weight"] = ("BF16", a_s)
    out["loop.entry.a_a.weight"] = ("BF16", a_a)
    out["loop.entry.b_eff.weight"] = ("BF16", b_eff)

    # 2. Mixers (one per core layer L_cs .. L_{ce-1} in alesha-pro m_prev mode)
    mixer_layers: List[int] = []
    mixer_rank: Optional[int] = None
    for i in range(n_core):
        lid = cs + i
        mixer_layers.append(lid)
        pfx = f"core_steps.{i}.mixer."
        m_norm = tensors[f"{pfx}norm.weight"]
        g = tensors[f"{pfx}gamma"].copy()
        dk = tensors[f"{pfx}delta_kappa"].copy()
        if m_norm.shape != (hn,):
            raise ValueError(f"{pfx}norm.weight shape mismatch: {m_norm.shape} vs {(hn,)}")
        if g.shape != (hn,):
            raise ValueError(f"{pfx}gamma shape mismatch: {g.shape} vs {(hn,)}")
        if dk.shape != (hn,):
            raise ValueError(f"{pfx}delta_kappa shape mismatch: {dk.shape} vs {(hn,)}")
        if per_pass and f"{pfx}gamma_pass" in tensors:
            ns = tensors[f"{pfx}gamma_pass"].shape[0]
            pi = _clamp_slot(p_idx, ns, max_slot)
            ri = _clamp_slot(rem_idx, ns, max_slot)
            gp = tensors[f"{pfx}gamma_pass"][pi]
            gr = tensors[f"{pfx}gamma_rem"][ri]
            dp = tensors[f"{pfx}dkappa_pass"][pi]
            dr = tensors[f"{pfx}dkappa_rem"][ri]
            for nm, arr in (("gamma_pass", gp), ("gamma_rem", gr), ("dkappa_pass", dp), ("dkappa_rem", dr)):
                if arr.shape != (hn,):
                    raise ValueError(f"{pfx}{nm} shape mismatch: {arr.shape} vs {(hn,)}")
            g = g + gp + gr
            dk = dk + dp + dr
        mix_a = tensors[f"{pfx}mix_a"]
        mix_b = tensors[f"{pfx}mix_b"]
        if mixer_rank is None:
            mixer_rank = int(mix_a.shape[0])
        elif int(mix_a.shape[0]) != mixer_rank:
            raise ValueError(f"Inconsistent mixer rank at step {i}: {mix_a.shape[0]} vs {mixer_rank}")
        mix_b_eff = np.ascontiguousarray(mix_b * g[:, None])
        one_plus_dk = np.ascontiguousarray((1.0 + dk).astype(np.float32))

        out[f"loop.mixer.{lid}.norm.weight"] = ("F32", m_norm)
        out[f"loop.mixer.{lid}.one_plus_dk.weight"] = ("F32", one_plus_dk)
        out[f"loop.mixer.{lid}.mix_a.weight"] = ("BF16", mix_a)
        out[f"loop.mixer.{lid}.mix_b_eff.weight"] = ("BF16", mix_b_eff)

    # 3. Stage LoRA emitter helper
    pass1_rank: Optional[int] = None
    coda_rank: Optional[int] = None

    def emit_layer_loras(lid: int, stage: str, src_prefix: str, cond_p: Optional[int], cond_r: Optional[int]) -> int:
        full = ((lid + 1) % interval) == 0
        layer_rank: Optional[int] = None

        def emit_single(rad_name: str, hf_sub: str) -> None:
            nonlocal layer_rank
            a_arr, b_arr = fold_lora_pair(
                tensors,
                f"{src_prefix}.{hf_sub}",
                lora_alpha=alpha,
                p_idx=cond_p,
                rem_idx=cond_r,
                per_pass=per_pass,
                max_slot=max_slot,
            )
            r = int(a_arr.shape[0])
            if layer_rank is None:
                layer_rank = r
            elif r != layer_rank:
                raise ValueError(f"Rank mismatch in layer {lid} ({rad_name}): {r} vs {layer_rank}")
            out[f"loop.{stage}.{lid}.{rad_name}.lora_a"] = ("BF16", a_arr)
            out[f"loop.{stage}.{lid}.{rad_name}.lora_b"] = ("BF16", b_arr)

        def emit_packed(rad_name: str, hf_subs: List[str]) -> None:
            nonlocal layer_rank
            pairs = []
            for sub in hf_subs:
                a_arr, b_arr = fold_lora_pair(
                    tensors,
                    f"{src_prefix}.{sub}",
                    lora_alpha=alpha,
                    p_idx=cond_p,
                    rem_idx=cond_r,
                    per_pass=per_pass,
                    max_slot=max_slot,
                )
                r = int(a_arr.shape[0])
                if layer_rank is None:
                    layer_rank = r
                elif r != layer_rank:
                    raise ValueError(f"Rank mismatch in layer {lid} ({rad_name}:{sub}): {r} vs {layer_rank}")
                pairs.append((a_arr, b_arr))
            a_cat, b_bd = pack_block_diag_lora(pairs)
            out[f"loop.{stage}.{lid}.{rad_name}.lora_a"] = ("BF16", a_cat)
            out[f"loop.{stage}.{lid}.{rad_name}.lora_b"] = ("BF16", b_bd)

        if full:
            if f"{src_prefix}.self_attn.q_proj.lora_a" not in tensors:
                raise ValueError(f"Layer {lid} is full-attention but misses self_attn LoRAs")
            emit_single("attn_qg", "self_attn.q_proj")
            emit_single("attn_k", "self_attn.k_proj")
            emit_single("attn_v", "self_attn.v_proj")
            emit_single("attn_o", "self_attn.o_proj")
        else:
            if f"{src_prefix}.linear_attn.in_proj_qkv.lora_a" not in tensors:
                raise ValueError(f"Layer {lid} is GDN but misses linear_attn LoRAs")
            emit_packed("ssm_inz", ["linear_attn.in_proj_qkv", "linear_attn.in_proj_z"])
            emit_packed("ssm_ab", ["linear_attn.in_proj_a", "linear_attn.in_proj_b"])
            emit_single("ssm_out", "linear_attn.out_proj")

        emit_single("router", "mlp.gate")
        emit_packed("sh_gu", ["mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj"])
        emit_single("sh_dn", "mlp.shared_expert.down_proj")
        assert layer_rank is not None
        return layer_rank

    for i in range(n_core):
        r = emit_layer_loras(cs + i, "pass1", f"core_steps.{i}.layer", p_idx, rem_idx)
        if pass1_rank is None:
            pass1_rank = r
        elif r != pass1_rank:
            raise ValueError(f"Inconsistent pass1 LoRA rank: {r} vs {pass1_rank}")

    for j in range(n_coda):
        r = emit_layer_loras(ce + j, "coda", f"coda.{j}", None, None)
        if coda_rank is None:
            coda_rank = r
        elif r != coda_rank:
            raise ValueError(f"Inconsistent coda LoRA rank: {r} vs {coda_rank}")

    meta = {
        "format": "radiance.qwen4_loop.v1",
        "loop.arch": "qwen4exp",
        "loop.core_start": str(cs),
        "loop.core_end": str(ce),
        "loop.coda_layers": str(n_coda),
        "loop.num_passes": str(num_passes),
        "loop.mixer_mode": "mprev",
        "loop.mixer_layers": ",".join(str(x) for x in mixer_layers),
        "loop.entry_rank": str(entry_rank),
        "loop.mixer_rank": str(mixer_rank if mixer_rank is not None else 0),
        "loop.lora_rank": str(pass1_rank if pass1_rank is not None else 0),
        "loop.coda_lora_rank": str(coda_rank if coda_rank is not None else 0),
        "loop.rms_match_ns": str(rms_match_ns),
    }
    return out, meta


def verify_conversion(
    src_tensors: Dict[str, np.ndarray],
    out_tensors: Dict[str, Tuple[str, np.ndarray]],
    cfg: dict,
    *,
    p_idx: int = 0,
    rem_idx: int = 0,
) -> float:
    """Verify numerical equivalence on synthetic activations (Entry, Mixer, LoRAs)."""
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        return _verify_conversion_impl(src_tensors, out_tensors, cfg, p_idx=p_idx, rem_idx=rem_idx)


def _verify_conversion_impl(
    src_tensors: Dict[str, np.ndarray],
    out_tensors: Dict[str, Tuple[str, np.ndarray]],
    cfg: dict,
    *,
    p_idx: int = 0,
    rem_idx: int = 0,
) -> float:
    rng = np.random.default_rng(42)
    cs = int(cfg["core_start"])
    ce = int(cfg["core_end"])
    n_coda = int(cfg["coda_lora_layers"])
    alpha = float(cfg["lora_alpha"])
    per_pass = bool(cfg["per_pass_conditioning"])
    interval = int(cfg["full_attn_interval"])

    hn = int(src_tensors["workspace_entry.norm_a.weight"].shape[0])
    d = hn // 4
    hc = 4
    M = 3
    eps = 1e-6

    # 1. Verify WorkspaceEntry forward parity
    anchor = rng.standard_normal((M, hn), dtype=np.float32) * 0.5
    s_prev = rng.standard_normal((M, hn), dtype=np.float32) * 0.5

    def g_rmsnorm(x: np.ndarray, w: np.ndarray) -> np.ndarray:
        g = x.reshape(M, hc, d)
        inv = 1.0 / np.sqrt(np.mean(g * g, axis=-1, keepdims=True) + eps)
        return (g * inv).reshape(M, hn) * w[None, :]

    # Reference HF forward
    ns_ref = g_rmsnorm(s_prev, src_tensors["workspace_entry.norm_s.weight"])
    na_ref = g_rmsnorm(anchor, src_tensors["workspace_entry.norm_a.weight"])
    af_g = anchor.reshape(M, hc, d)
    rms_a = np.repeat(np.sqrt(np.mean(af_g * af_g, axis=-1, keepdims=True) + eps), d, axis=-1).reshape(M, hn)
    s_hat_ref = ns_ref * rms_a
    gs_ref = np.tanh(
        src_tensors["workspace_entry.g_state_base"]
        + src_tensors["workspace_entry.g_state_pass"][p_idx]
        + src_tensors["workspace_entry.g_state_rem"][rem_idx]
    )
    gm_ref = (
        src_tensors["workspace_entry.g_mix_base"]
        + src_tensors["workspace_entry.g_mix_pass"][p_idx]
        + src_tensors["workspace_entry.g_mix_rem"][rem_idx]
    )
    cat_ref = np.concatenate([ns_ref, na_ref], axis=-1)
    delta_ref = (cat_ref @ src_tensors["workspace_entry.entry_a"].T) @ src_tensors["workspace_entry.entry_b"].T
    entry_ref = anchor + gs_ref[None, :] * (s_hat_ref - anchor) + gm_ref[None, :] * delta_ref

    # Converted Radiance forward (quantizing BF16 weights to BF16 precision)
    def quant_bf16(a: np.ndarray) -> np.ndarray:
        return bf16_to_f32(f32_to_bf16_bytes(a), a.shape)

    ns_f32 = g_rmsnorm(s_prev, out_tensors["loop.entry.norm_s.weight"][1])
    ns_rad = quant_bf16(ns_f32)
    na_rad = quant_bf16(g_rmsnorm(anchor, out_tensors["loop.entry.norm_a.weight"][1]))
    base_rad = quant_bf16(anchor + out_tensors["loop.entry.tanh_gs.weight"][1][None, :] * (ns_f32 * rms_a - anchor))
    def check_finite_diff(label: str, ref_arr: np.ndarray, rad_arr: np.ndarray) -> float:
        if not (np.all(np.isfinite(ref_arr)) and np.all(np.isfinite(rad_arr))):
            raise RuntimeError(f"Non-finite value in {label}")
        return float(np.max(np.abs(ref_arr - rad_arr)))

    mid_rad = quant_bf16(ns_rad @ quant_bf16(out_tensors["loop.entry.a_s.weight"][1]).T + na_rad @ quant_bf16(
        out_tensors["loop.entry.a_a.weight"][1]
    ).T)
    entry_rad = quant_bf16(base_rad + quant_bf16(mid_rad @ quant_bf16(out_tensors["loop.entry.b_eff.weight"][1]).T))
    max_err = check_finite_diff("entry verification", entry_ref, entry_rad)

    # 2. Verify all Mixers
    for i in range(ce - cs):
        lid = cs + i
        pfx = f"core_steps.{i}.mixer."
        x_m = rng.standard_normal((M, hn), dtype=np.float32) * 0.5
        m_prev = rng.standard_normal((M, hn), dtype=np.float32) * 0.5
        u_ref = g_rmsnorm(m_prev, src_tensors[f"{pfx}norm.weight"])
        g_m = src_tensors[f"{pfx}gamma"] + src_tensors[f"{pfx}gamma_pass"][p_idx] + src_tensors[f"{pfx}gamma_rem"][rem_idx]
        dk_m = (
            src_tensors[f"{pfx}delta_kappa"]
            + src_tensors[f"{pfx}dkappa_pass"][p_idx]
            + src_tensors[f"{pfx}dkappa_rem"][rem_idx]
        )
        ref_m = x_m + dk_m[None, :] * x_m + g_m[None, :] * ((u_ref @ src_tensors[f"{pfx}mix_a"].T) @ src_tensors[f"{pfx}mix_b"].T)

        u_rad = quant_bf16(g_rmsnorm(m_prev, out_tensors[f"loop.mixer.{lid}.norm.weight"][1]))
        mid_m = quant_bf16(u_rad @ quant_bf16(out_tensors[f"loop.mixer.{lid}.mix_a.weight"][1]).T)
        rad_m = quant_bf16(
            out_tensors[f"loop.mixer.{lid}.one_plus_dk.weight"][1][None, :] * x_m
            + quant_bf16(mid_m @ quant_bf16(out_tensors[f"loop.mixer.{lid}.mix_b_eff.weight"][1]).T)
        )
        max_err = max(max_err, check_finite_diff(f"mixer {lid}", ref_m, rad_m))

    # 3. Verify stacked + single LoRA parity across core & coda layers
    def check_stage(lid: int, stage: str, pfx: str, cp: Optional[int], cr: Optional[int]) -> float:
        err = 0.0
        full = ((lid + 1) % interval) == 0
        x_tok = rng.standard_normal((M, d), dtype=np.float32) * 0.5

        def hf_branch(sub: str, x_in: np.ndarray) -> np.ndarray:
            a_f, b_f = fold_lora_pair(
                src_tensors, f"{pfx}.{sub}", lora_alpha=alpha, p_idx=cp, rem_idx=cr, per_pass=per_pass, max_slot=None
            )
            return (x_in @ a_f.T) @ b_f.T

        def rad_branch(rad_name: str, x_in: np.ndarray) -> np.ndarray:
            a_rad = quant_bf16(out_tensors[f"loop.{stage}.{lid}.{rad_name}.lora_a"][1])
            b_rad = quant_bf16(out_tensors[f"loop.{stage}.{lid}.{rad_name}.lora_b"][1])
            mid = quant_bf16(x_in @ a_rad.T)
            return quant_bf16(mid @ b_rad.T)

        if full:
            for rad_name, hf_sub in (
                ("attn_qg", "self_attn.q_proj"),
                ("attn_k", "self_attn.k_proj"),
                ("attn_v", "self_attn.v_proj"),
            ):
                err = max(err, check_finite_diff(f"{stage}.{lid}.{rad_name}", hf_branch(hf_sub, x_tok), rad_branch(rad_name, x_tok)))
            q_in_dim = int(out_tensors[f"loop.{stage}.{lid}.attn_o.lora_a"][1].shape[1])
            x_o = rng.standard_normal((M, q_in_dim), dtype=np.float32) * 0.5
            err = max(err, check_finite_diff(f"{stage}.{lid}.attn_o", hf_branch("self_attn.o_proj", x_o), rad_branch("attn_o", x_o)))
        else:
            qkv_ref = hf_branch("linear_attn.in_proj_qkv", x_tok)
            z_ref = hf_branch("linear_attn.in_proj_z", x_tok)
            inz_ref = np.concatenate([qkv_ref, z_ref], axis=-1)
            err = max(err, check_finite_diff(f"{stage}.{lid}.ssm_inz", inz_ref, rad_branch("ssm_inz", x_tok)))

            ab_ref = np.concatenate(
                [hf_branch("linear_attn.in_proj_a", x_tok), hf_branch("linear_attn.in_proj_b", x_tok)], axis=-1
            )
            err = max(err, check_finite_diff(f"{stage}.{lid}.ssm_ab", ab_ref, rad_branch("ssm_ab", x_tok)))

            v_dim = int(out_tensors[f"loop.{stage}.{lid}.ssm_out.lora_a"][1].shape[1])
            x_v = rng.standard_normal((M, v_dim), dtype=np.float32) * 0.5
            err = max(err, check_finite_diff(f"{stage}.{lid}.ssm_out", hf_branch("linear_attn.out_proj", x_v), rad_branch("ssm_out", x_v)))

        err = max(err, check_finite_diff(f"{stage}.{lid}.router", hf_branch("mlp.gate", x_tok), rad_branch("router", x_tok)))

        sgu_ref = np.concatenate(
            [
                hf_branch("mlp.shared_expert.gate_proj", x_tok),
                hf_branch("mlp.shared_expert.up_proj", x_tok),
            ],
            axis=-1,
        )
        err = max(err, check_finite_diff(f"{stage}.{lid}.sh_gu", sgu_ref, rad_branch("sh_gu", x_tok)))

        sh_in_dim = int(out_tensors[f"loop.{stage}.{lid}.sh_dn.lora_a"][1].shape[1])
        x_sh = rng.standard_normal((M, sh_in_dim), dtype=np.float32) * 0.5
        err = max(err, check_finite_diff(f"{stage}.{lid}.sh_dn", hf_branch("mlp.shared_expert.down_proj", x_sh), rad_branch("sh_dn", x_sh)))
        return err

    for i in range(ce - cs):
        max_err = max(max_err, check_stage(cs + i, "pass1", f"core_steps.{i}.layer", p_idx, rem_idx))
    for j in range(n_coda):
        max_err = max(max_err, check_stage(ce + j, "coda", f"coda.{j}", None, None))
    return max_err


def main(argv: Optional[Iterable[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", required=True, type=Path, help="Input HF loop adapter .safetensors")
    ap.add_argument("--output", required=True, type=Path, help="Output pre-folded Radiance .safetensors")
    ap.add_argument("--ckpt-json", type=Path, default=None, help="Optional checkpoint JSON metadata file")
    ap.add_argument("--verify", action="store_true", help="Verify numerical parity after conversion")
    args = ap.parse_args(list(argv) if argv is not None else None)

    ckpt_json_path = args.ckpt_json
    if ckpt_json_path is None:
        sibling = args.input.with_suffix(".json")
        if sibling.is_file():
            ckpt_json_path = sibling
    ckpt_json = json.loads(ckpt_json_path.read_text("utf-8")) if ckpt_json_path else None

    _, src_tensors = load_safetensors(args.input)
    cfg = infer_config(src_tensors, ckpt_json)
    out_tensors, meta = convert_tensors(src_tensors, cfg)

    msg = (
        f"Converted {len(src_tensors)} -> {len(out_tensors)} tensors "
        f"(core={meta['loop.core_start']}..{meta['loop.core_end']}, "
        f"coda={meta['loop.coda_layers']}, mixer_mode={meta['loop.mixer_mode']})"
    )
    if args.verify:
        max_err = verify_conversion(src_tensors, out_tensors, cfg)
        msg += f", max_bf16_err={max_err:.6g}"
        if max_err > 5e-2:
            raise RuntimeError(f"Verification max_err {max_err} exceeded threshold 0.05")

    save_safetensors(args.output, out_tensors, meta)

    reloaded_meta, reloaded_tensors = load_safetensors(args.output)
    if reloaded_meta.get("format") != "radiance.qwen4_loop.v1":
        raise RuntimeError(f"Output verification failed: unexpected metadata {reloaded_meta}")
    if len(reloaded_tensors) != len(out_tensors):
        raise RuntimeError(
            f"Output verification failed: tensor count {len(reloaded_tensors)} != {len(out_tensors)}"
        )

    print(msg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
