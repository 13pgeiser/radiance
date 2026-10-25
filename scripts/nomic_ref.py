#!/usr/bin/env python3
"""Pure-torch reference for nomic-embed-text-v2-moe.

This is a CPU side reference implementation used to settle the open points of the
nomic-bert architecture against the production llama.cpp embedder.  It loads the
HF checkpoint once, runs the encoder in float32 (or optionally float64), applies
mean pooling and L2 normalisation, and exposes every architectural variant that
the design left open as a keyword argument.

The default variant is the primary reading:

    norm=post, bias=after, rot=neox, qkv=chunk, specials=bos_eos,
    pool=mean, w2=inout

Against the production Q6_K llama.cpp server the empirical best is the same
variant with ``bias=none``; see scripts/README-nomic.md and /work/NOMIC_REF.md
for the search and the quantisation caveat.  The default above stays the primary
reading of the checkpoint, so the bias placement is explicit in every run.

Usage examples:

    python scripts/nomic_ref.py --texts texts.txt --out out.json
    python scripts/nomic_ref.py --texts texts.txt --variant norm=pre,bias=input \
        --out out.json
    python scripts/nomic_ref.py --texts texts.txt --norm pre --bias input \
        --rot interleaved --qkv interleave --specials bos --pool mean_nospecial \
        --w2 outin --out out.json
    python scripts/nomic_ref.py --texts texts.txt --dump states --out out.json
    python scripts/nomic_ref.py --self-test

The tensor names and shapes follow the HF checkpoint:

    embeddings.word_embeddings.weight           [vocab, 768]
    embeddings.token_type_embeddings.weight     [1, 768]
    emb_ln.{weight,bias}
    encoder.layers.l.attn.Wqkv.{weight [2304, 768], bias [2304]}
    encoder.layers.l.attn.out_proj.{weight [768, 768], bias [768]}
    encoder.layers.l.norm1.{weight,bias}
    encoder.layers.l.norm2.{weight,bias}
    even l: mlp.fc1.{weight [3072, 768], bias}, mlp.fc2.{weight [768, 3072], bias}
    odd  l: mlp.router.layer.weight [8, 768]
            mlp.experts.mlp.w1 [8 * 3072, 768]
            mlp.experts.mlp.w2 [8 * 3072, 768]
            mlp.experts.bias [768]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F

try:
    from tokenizers import Tokenizer
except ImportError:  # pragma: no cover
    Tokenizer = None  # type: ignore

try:
    from safetensors import safe_open
except ImportError:  # pragma: no cover
    safe_open = None  # type: ignore


DEFAULT_MODEL_DIR = os.environ.get("NOMIC_MODEL_DIR", "/data")
DEFAULT_SERVER_URL = os.environ.get("NOMIC_SERVER_URL", "http://127.0.0.1:8001")

# Special token ids from tokenizer.json / tokenizer_config.json.
BOS_ID = 0
EOS_ID = 2
SPECIAL_IDS = frozenset({0, 1, 2, 3, 250001})

VARIANT_DEFAULTS: Dict[str, Any] = {
    "norm": "post",
    "bias": "after",
    "rot": "neox",
    "qkv": "chunk",
    "specials": "bos_eos",
    "pool": "mean",
    "w2": "inout",
    "ids_from_server": False,
}

VARIANT_CHOICES: Dict[str, Sequence[Any]] = {
    "norm": ("post", "pre"),
    "bias": ("none", "input", "slot", "after"),
    "rot": ("neox", "interleaved"),
    "qkv": ("chunk", "interleave"),
    "specials": ("bos_eos", "bos", "eos", "none"),
    "pool": ("mean", "mean_nospecial"),
    "w2": ("inout", "outin"),
    "ids_from_server": (False, True),
}


# ---------------------------------------------------------------------------
# small helpers


def parse_variant(spec: Optional[str]) -> Dict[str, Any]:
    """Parse ``norm=pre,bias=input`` into a variant dict."""
    out: Dict[str, Any] = {}
    if not spec:
        return out
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "=" not in part:
            raise ValueError(f"variant entry {part!r} is not key=value")
        key, value = part.split("=", 1)
        key = key.strip()
        value = value.strip()
        if key not in VARIANT_DEFAULTS:
            raise ValueError(f"unknown variant key {key!r}")
        if key == "ids_from_server":
            out[key] = value.lower() in ("1", "true", "yes", "on")
        else:
            if value not in VARIANT_CHOICES[key]:
                raise ValueError(
                    f"bad value {value!r} for {key}; choices {VARIANT_CHOICES[key]}"
                )
            out[key] = value
    return out


def resolve_variant(**kwargs: Any) -> Dict[str, Any]:
    variant = dict(VARIANT_DEFAULTS)
    for key, value in kwargs.items():
        if value is None:
            continue
        if key not in VARIANT_DEFAULTS:
            raise ValueError(f"unknown variant key {key!r}")
        if key == "ids_from_server":
            variant[key] = bool(value)
            continue
        if value not in VARIANT_CHOICES[key]:
            raise ValueError(f"bad value {value!r} for {key}")
        variant[key] = value
    return variant


def variant_tag(variant: Dict[str, Any]) -> str:
    return ",".join(
        f"{k}={int(v) if k == 'ids_from_server' else v}"
        for k, v in variant.items()
        if k != "ids_from_server" or v
    )


def _as_list_of_texts(obj: Any) -> List[str]:
    if isinstance(obj, list):
        texts: List[str] = []
        for item in obj:
            if isinstance(item, str):
                texts.append(item)
            elif isinstance(item, dict):
                if "text" not in item:
                    raise ValueError("JSON record has no 'text' field")
                texts.append(str(item["text"]))
            else:
                raise ValueError(f"unsupported text record {type(item)}")
        return texts
    if isinstance(obj, dict) and "texts" in obj:
        return _as_list_of_texts(obj["texts"])
    raise ValueError("JSON input must be a list of strings/objects or {'texts': [...]}")


def read_texts(path: str) -> List[str]:
    """Read jsonl, a JSON array, or a plain line-per-text file."""
    with open(path, "r", encoding="utf-8") as f:
        raw = f.read()
    stripped = raw.lstrip()
    if stripped.startswith("["):
        return _as_list_of_texts(json.loads(raw))
    if stripped.startswith("{"):
        try:
            return _as_list_of_texts(json.loads(raw))
        except json.JSONDecodeError:
            pass
    texts: List[str] = []
    for line in raw.splitlines():
        line = line.rstrip("\n")
        if not line:
            continue
        if line.lstrip().startswith("{"):
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                texts.append(line)
                continue
            if isinstance(obj, dict) and "text" in obj:
                texts.append(str(obj["text"]))
            elif isinstance(obj, str):
                texts.append(obj)
            else:
                texts.append(line)
        else:
            texts.append(line)
    return texts


def _http_post_json(url: str, payload: Dict[str, Any], timeout: float = 120.0) -> Any:
    import urllib.request

    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}, method="POST"
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def server_tokenize(
    text: str,
    add_special: bool = True,
    server_url: str = DEFAULT_SERVER_URL,
    timeout: float = 120.0,
) -> List[int]:
    """Tokenise with the llama.cpp server and return its ids."""
    out = _http_post_json(
        server_url.rstrip("/") + "/tokenize",
        {"content": text, "add_special": bool(add_special)},
        timeout=timeout,
    )
    if isinstance(out, dict) and "tokens" in out:
        return [int(t) for t in out["tokens"]]
    if isinstance(out, dict) and "ids" in out:
        return [int(t) for t in out["ids"]]
    raise RuntimeError(f"unexpected /tokenize response: {out!r}")


def server_embed(
    texts: Sequence[str],
    server_url: str = DEFAULT_SERVER_URL,
    model: str = "nomic-embed-text-v2-moe",
    timeout: float = 300.0,
) -> List[List[float]]:
    """Ask the server for embeddings, one request per text to keep alignment."""
    vectors: List[List[float]] = []
    for text in texts:
        out = _http_post_json(
            server_url.rstrip("/") + "/v1/embeddings",
            {"model": model, "input": text},
            timeout=timeout,
        )
        data = out.get("data", out)
        if not isinstance(data, list) or not data:
            raise RuntimeError(f"unexpected /v1/embeddings response: {out!r}")
        vectors.append([float(x) for x in data[0]["embedding"]])
    return vectors


def l2_normalize(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(norm, eps)


# ---------------------------------------------------------------------------
# model


class NomicRef:
    """Reference encoder for nomic-embed-text-v2-moe.

    The checkpoint is loaded once in ``__init__``.  ``embed`` and ``embed_ids``
    then run the encoder for a variant dict and return float32/float64 numpy
    vectors (L2 normalised).
    """

    def __init__(
        self,
        model_dir: str = DEFAULT_MODEL_DIR,
        dtype: torch.dtype = torch.float32,
        verbose: bool = False,
        weights: Optional[Dict[str, torch.Tensor]] = None,
        config: Optional[Dict[str, Any]] = None,
        tokenizer: Optional[Any] = None,
        server_url: str = DEFAULT_SERVER_URL,
    ) -> None:
        self.model_dir = model_dir
        self.dtype = dtype
        self.verbose = verbose
        self.server_url = server_url
        self.weights: Dict[str, torch.Tensor] = {}
        self.config: Dict[str, Any] = {}
        self.tokenizer = tokenizer

        if weights is None:
            self._load(model_dir)
        else:
            self.weights = {k: v.to(dtype=dtype) for k, v in weights.items()}
            if config is None:
                raise ValueError("config is required with explicit weights")
            self.config = dict(config)

        if self.tokenizer is None and Tokenizer is not None:
            tok_path = os.path.join(model_dir, "tokenizer.json")
            if os.path.exists(tok_path):
                self.tokenizer = Tokenizer.from_file(tok_path)

        self._finalize_config()

    # -- loading ---------------------------------------------------------

    def _load(self, model_dir: str) -> None:
        if safe_open is None:
            raise RuntimeError("safetensors is required to load the checkpoint")
        cfg_path = os.path.join(model_dir, "config.json")
        with open(cfg_path, "r", encoding="utf-8") as f:
            self.config = json.load(f)
        st_path = os.path.join(model_dir, "model.safetensors")
        t0 = time.time()
        with safe_open(st_path, framework="pt", device="cpu") as f:
            for key in f.keys():
                self.weights[key] = f.get_tensor(key).to(dtype=self.dtype)
        if self.verbose:
            print(
                f"[nomic_ref] loaded {len(self.weights)} tensors from {st_path} "
                f"in {time.time() - t0:.2f}s dtype={self.dtype}",
                file=sys.stderr,
            )

    def _finalize_config(self) -> None:
        w = self.weights
        cfg = self.config
        vocab, n_embd = w["embeddings.word_embeddings.weight"].shape
        layers = sorted(
            {
                int(k.split(".")[2])
                for k in w
                if k.startswith("encoder.layers.") and k.split(".")[2].isdigit()
            }
        )
        self.n_layer = len(layers)
        self.n_embd = int(n_embd)
        self.vocab_size = int(vocab)
        self.n_head = int(cfg.get("n_head", cfg.get("n_heads", 12)))
        self.head_dim = self.n_embd // self.n_head
        self.n_inner = int(cfg.get("n_inner", 4 * self.n_embd))
        self.n_expert = int(cfg.get("num_experts", 8))
        self.top_k = int(cfg.get("moe_top_k", 2))
        self.moe_every = int(cfg.get("moe_every_n_layers", 2))
        self.eps = float(cfg.get("layer_norm_epsilon", 1e-5))
        self.rope_base = float(cfg.get("rotary_emb_base", 10000.0))
        self.rope_fraction = float(cfg.get("rotary_emb_fraction", 1.0))
        self.norm_eps = self.eps
        self.is_moe = [
            self.moe_every > 0 and (l + 1) % self.moe_every == 0
            for l in range(self.n_layer)
        ]
        # Positional information is applied to q and k only.  The fraction is
        # 1.0 for this checkpoint, so every head dimension is rotated.
        self.rot_dim = int(round(self.head_dim * self.rope_fraction))
        if self.rot_dim % 2:
            self.rot_dim -= 1

    # -- tokenisation ----------------------------------------------------

    def tokenize(self, text: str, specials: str = "bos_eos") -> List[int]:
        if self.tokenizer is None:
            raise RuntimeError("no tokenizer.json available")
        noval = self.tokenizer.encode(text, add_special_tokens=False).ids
        if specials == "none":
            return list(noval)
        if specials == "bos_eos":
            return list(self.tokenizer.encode(text, add_special_tokens=True).ids)
        if specials == "bos":
            return [BOS_ID] + list(noval)
        if specials == "eos":
            return list(noval) + [EOS_ID]
        raise ValueError(f"bad specials mode {specials!r}")

    # -- forward ---------------------------------------------------------

    def _w(self, name: str) -> torch.Tensor:
        try:
            return self.weights[name]
        except KeyError as exc:
            raise KeyError(f"checkpoint is missing tensor {name!r}") from exc

    def _layer_norm(self, x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor):
        return F.layer_norm(x, (self.n_embd,), weight, bias, self.norm_eps)

    def _rope(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
        mode: str,
    ) -> torch.Tensor:
        # x: [L, heads, head_dim]
        n = self.rot_dim
        half = n // 2
        if half == 0:
            return x
        # Standard inverse frequencies for full rotary dimensions.
        inv_freq = 1.0 / (
            self.rope_base
            ** (torch.arange(0, half, dtype=torch.float32, device=x.device) / half)
        )
        freqs = positions.to(torch.float32)[:, None] * inv_freq[None, :]
        cos = freqs.cos().to(x.dtype)[:, None, :]
        sin = freqs.sin().to(x.dtype)[:, None, :]
        xrot = x[..., :n]
        xpass = x[..., n:]
        if mode == "neox":
            x1 = xrot[..., :half]
            x2 = xrot[..., half:]
            out = torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1)
        elif mode == "interleaved":
            x1 = xrot[..., 0::2]
            x2 = xrot[..., 1::2]
            even = x1 * cos - x2 * sin
            odd = x2 * cos + x1 * sin
            out = torch.stack((even, odd), dim=-1).reshape(*xrot.shape[:-1], n)
        else:
            raise ValueError(f"bad rotary mode {mode!r}")
        if xpass.numel():
            out = torch.cat((out, xpass), dim=-1)
        return out

    def _moe(
        self,
        h: torch.Tensor,
        layer: int,
        bias_mode: str,
        w2_mode: str,
    ) -> torch.Tensor:
        p = f"encoder.layers.{layer}.mlp"
        router_w = self._w(p + ".router.layer.weight")
        w1 = self._w(p + ".experts.mlp.w1")
        w2 = self._w(p + ".experts.mlp.w2")
        exp_bias = self._w(p + ".experts.bias")

        # router logits [L, n_expert], softmax over all experts, top-k weights
        # are used as-is (moe_normalize_expert_weights is false in config.json).
        logits = h @ router_w.to(h.dtype).T
        probs = torch.softmax(logits, dim=-1)
        top_w, top_i = torch.topk(probs, self.top_k, dim=-1)

        # w1 is [n_expert * n_inner, n_embd] as [out, in].
        w1_e = w1.reshape(self.n_expert, self.n_inner, self.n_embd)
        if w2_mode == "inout":
            # w2 is [n_expert * n_inner, n_embd] as [in, out] per expert, so
            # the down projection is x @ w2_e with w2_e [n_inner, n_embd].
            w2_e = w2.reshape(self.n_expert, self.n_inner, self.n_embd)
        elif w2_mode == "outin":
            # Alternative reading: the same bytes are [out, in] per expert,
            # i.e. w2_e [n_embd, n_inner] and the down projection is
            # x @ w2_e.T.
            w2_e = w2.reshape(self.n_expert, self.n_embd, self.n_inner)
        else:
            raise ValueError(f"bad w2 mode {w2_mode!r}")

        out = torch.zeros_like(h)
        for rank in range(self.top_k):
            idx = top_i[:, rank]  # [L]
            weight = top_w[:, rank : rank + 1]  # [L, 1]
            # Gather per token.  A python loop over the few experts is faster
            # than a scatter for these sequence lengths and keeps the code
            # obvious.
            for e in torch.unique(idx).tolist():
                rows = idx == e
                x_e = h[rows]
                if bias_mode == "input":
                    x_e = x_e + exp_bias.to(x_e.dtype)
                up = x_e @ w1_e[e].to(x_e.dtype).T
                act = F.gelu(up, approximate="none")
                if w2_mode == "inout":
                    down = act @ w2_e[e].to(act.dtype)
                else:
                    down = act @ w2_e[e].to(act.dtype).T
                if bias_mode == "slot":
                    down = down + exp_bias.to(down.dtype)
                out[rows] += weight[rows] * down
        if bias_mode == "after":
            out = out + exp_bias.to(out.dtype)
        elif bias_mode not in ("none", "input", "slot"):
            raise ValueError(f"bad moe bias mode {bias_mode!r}")
        return out

    def _dense_mlp(self, h: torch.Tensor, layer: int) -> torch.Tensor:
        p = f"encoder.layers.{layer}.mlp"
        w1 = self._w(p + ".fc1.weight")
        b1 = self._w(p + ".fc1.bias")
        w2 = self._w(p + ".fc2.weight")
        b2 = self._w(p + ".fc2.bias")
        x = h @ w1.to(h.dtype).T + b1.to(h.dtype)
        x = F.gelu(x, approximate="none")
        return x @ w2.to(x.dtype).T + b2.to(x.dtype)

    def forward(
        self,
        ids: Sequence[int],
        norm: str = "post",
        bias: str = "after",
        rot: str = "neox",
        qkv: str = "chunk",
        w2: str = "inout",
        collect_layers: bool = False,
        **_: Any,
    ):
        if norm not in ("post", "pre"):
            raise ValueError(f"bad norm mode {norm!r}")
        if qkv not in ("chunk", "interleave"):
            raise ValueError(f"bad qkv mode {qkv!r}")
        if rot not in ("neox", "interleaved"):
            raise ValueError(f"bad rot mode {rot!r}")

        device = self.weights["embeddings.word_embeddings.weight"].device
        ids_t = torch.tensor(list(ids), dtype=torch.long, device=device)
        word = self._w("embeddings.word_embeddings.weight")[ids_t]
        ttype = self._w("embeddings.token_type_embeddings.weight")[0].expand_as(word)
        h = self._layer_norm(
            word + ttype, self._w("emb_ln.weight"), self._w("emb_ln.bias")
        )
        layer_states: List[torch.Tensor] = [h.detach()]

        positions = torch.arange(len(ids), dtype=torch.float32, device=device)
        for l in range(self.n_layer):
            p = f"encoder.layers.{l}"
            if norm == "post":
                h_attn = h
            else:
                h_attn = self._layer_norm(
                    h, self._w(p + ".norm1.weight"), self._w(p + ".norm1.bias")
                )

            wqkv = self._w(p + ".attn.Wqkv.weight")
            bqkv = self._w(p + ".attn.Wqkv.bias")
            qkv_all = h_attn @ wqkv.to(h_attn.dtype).T + bqkv.to(h_attn.dtype)
            # [L, 3 * n_embd]
            if qkv == "chunk":
                # [q(768) | k(768) | v(768)]
                q, k, v = qkv_all.split(self.n_embd, dim=-1)
            else:
                # per head [q(64) | k(64) | v(64)]
                qkv_all = qkv_all.reshape(
                    len(ids), self.n_head, 3, self.head_dim
                )
                q = qkv_all[:, :, 0, :].reshape(len(ids), self.n_embd)
                k = qkv_all[:, :, 1, :].reshape(len(ids), self.n_embd)
                v = qkv_all[:, :, 2, :].reshape(len(ids), self.n_embd)
            q = q.reshape(len(ids), self.n_head, self.head_dim)
            k = k.reshape(len(ids), self.n_head, self.head_dim)
            v = v.reshape(len(ids), self.n_head, self.head_dim)
            q = self._rope(q, positions, rot)
            k = self._rope(k, positions, rot)

            scale = 1.0 / math.sqrt(self.head_dim)
            scores = torch.einsum("lhd,mhd->hlm", q, k) * scale
            att = torch.softmax(scores, dim=-1)
            ctx = torch.einsum("hlm,mhd->lhd", att, v).reshape(len(ids), self.n_embd)

            out_w = self._w(p + ".attn.out_proj.weight")
            out_b = self._w(p + ".attn.out_proj.bias")
            a = ctx @ out_w.to(ctx.dtype).T + out_b.to(ctx.dtype)
            if norm == "post":
                h = self._layer_norm(
                    h + a, self._w(p + ".norm1.weight"), self._w(p + ".norm1.bias")
                )
                h_mlp = h
            else:
                h = h + a
                h_mlp = self._layer_norm(
                    h, self._w(p + ".norm2.weight"), self._w(p + ".norm2.bias")
                )

            if self.is_moe[l]:
                m = self._moe(h_mlp, l, bias, w2)
            else:
                m = self._dense_mlp(h_mlp, l)
            if norm == "post":
                h = self._layer_norm(
                    h + m, self._w(p + ".norm2.weight"), self._w(p + ".norm2.bias")
                )
            else:
                h = h + m
            if collect_layers:
                layer_states.append(h.detach())

        if collect_layers:
            return h, layer_states
        return h

    def _pool(self, h: torch.Tensor, ids: Sequence[int], pool: str) -> torch.Tensor:
        if pool == "mean":
            return h.mean(dim=0)
        if pool == "mean_nospecial":
            keep = [i for i, t in enumerate(ids) if int(t) not in SPECIAL_IDS]
            if not keep:
                return h.mean(dim=0)
            return h[torch.tensor(keep, dtype=torch.long, device=h.device)].mean(dim=0)
        raise ValueError(f"bad pool mode {pool!r}")

    def embed_ids(
        self,
        ids_list: Sequence[Sequence[int]],
        dump_dir: Optional[str] = None,
        dump: Optional[str] = None,
        **variant: Any,
    ) -> np.ndarray:
        if dump_dir is None:
            dump_dir = dump
        var = resolve_variant(**variant)
        out: List[np.ndarray] = []
        if dump_dir:
            os.makedirs(dump_dir, exist_ok=True)
            meta: List[Dict[str, Any]] = []
        for i, ids in enumerate(ids_list):
            ids = [int(t) for t in ids]
            with torch.no_grad():
                h, states = self.forward(ids, collect_layers=True, **var)
                pooled = self._pool(h, ids, var["pool"])
                pooled = pooled / pooled.norm(p=2, dim=-1).clamp_min(1e-12)
            out.append(pooled.detach().cpu().numpy())
            if dump_dir:
                for li, state in enumerate(states):
                    arr = state.detach().cpu().numpy()
                    np.save(
                        os.path.join(dump_dir, f"text{i:03d}_layer{li:02d}.npy"),
                        arr,
                    )
                meta.append({"index": i, "ids": ids, "variant": var})
        if dump_dir:
            with open(os.path.join(dump_dir, "meta.json"), "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "model_dir": self.model_dir,
                        "dtype": str(self.dtype),
                        "layers": self.n_layer,
                        "hidden": self.n_embd,
                        "texts": meta,
                    },
                    f,
                    indent=2,
                )
        return np.stack(out, axis=0).astype(np.float64 if self.dtype == torch.float64 else np.float32)

    def embed(
        self,
        texts: Sequence[str],
        dump_dir: Optional[str] = None,
        dump: Optional[str] = None,
        **variant: Any,
    ) -> np.ndarray:
        if dump_dir is None:
            dump_dir = dump
        var = resolve_variant(**variant)
        ids_list: List[List[int]] = []
        for text in texts:
            if var["ids_from_server"]:
                ids_list.append(server_tokenize(text, True, self.server_url))
            else:
                ids_list.append(self.tokenize(text, var["specials"]))
        return self.embed_ids(ids_list, dump_dir=dump_dir, **var)

    def embed_with_ids(
        self,
        texts: Sequence[str],
        dump_dir: Optional[str] = None,
        dump: Optional[str] = None,
        **variant: Any,
    ):
        """Like embed(), but also return the ids that were actually used."""
        if dump_dir is None:
            dump_dir = dump
        var = resolve_variant(**variant)
        ids_list: List[List[int]] = []
        for text in texts:
            if var["ids_from_server"]:
                ids_list.append(server_tokenize(text, True, self.server_url))
            else:
                ids_list.append(self.tokenize(text, var["specials"]))
        vecs = self.embed_ids(ids_list, dump_dir=dump_dir, **var)
        return vecs, ids_list, var


# ---------------------------------------------------------------------------
# self test with random weights


def _tiny_config() -> Dict[str, Any]:
    return {
        "n_layer": 4,
        "n_embd": 16,
        "n_head": 2,
        "n_inner": 32,
        "num_experts": 2,
        "moe_top_k": 2,
        "moe_every_n_layers": 2,
        "layer_norm_epsilon": 1e-5,
        "rotary_emb_base": 10000,
        "rotary_emb_fraction": 1.0,
        "pad_vocab_size_multiple": 1,
    }


def _tiny_weights(cfg: Dict[str, Any], seed: int = 0) -> Dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    n_layer = cfg["n_layer"]
    n_embd = cfg["n_embd"]
    n_inner = cfg["n_inner"]
    n_expert = cfg["num_experts"]
    vocab = 101

    def rand(*shape):
        return torch.randn(*shape, generator=g) * 0.05

    w: Dict[str, torch.Tensor] = {
        "embeddings.word_embeddings.weight": rand(vocab, n_embd),
        "embeddings.token_type_embeddings.weight": rand(1, n_embd),
        "emb_ln.weight": torch.ones(n_embd),
        "emb_ln.bias": torch.zeros(n_embd),
    }
    for l in range(n_layer):
        p = f"encoder.layers.{l}"
        w[p + ".attn.Wqkv.weight"] = rand(3 * n_embd, n_embd)
        w[p + ".attn.Wqkv.bias"] = rand(3 * n_embd)
        w[p + ".attn.out_proj.weight"] = rand(n_embd, n_embd)
        w[p + ".attn.out_proj.bias"] = rand(n_embd)
        w[p + ".norm1.weight"] = torch.ones(n_embd) + rand(n_embd) * 0.1
        w[p + ".norm1.bias"] = rand(n_embd)
        w[p + ".norm2.weight"] = torch.ones(n_embd) + rand(n_embd) * 0.1
        w[p + ".norm2.bias"] = rand(n_embd)
        if cfg["moe_every_n_layers"] > 0 and (l + 1) % cfg["moe_every_n_layers"] == 0:
            w[p + ".mlp.router.layer.weight"] = rand(n_expert, n_embd)
            w[p + ".mlp.experts.mlp.w1"] = rand(n_expert * n_inner, n_embd)
            w[p + ".mlp.experts.mlp.w2"] = rand(n_expert * n_inner, n_embd)
            w[p + ".mlp.experts.bias"] = rand(n_embd)
        else:
            w[p + ".mlp.fc1.weight"] = rand(n_inner, n_embd)
            w[p + ".mlp.fc1.bias"] = rand(n_inner)
            w[p + ".mlp.fc2.weight"] = rand(n_embd, n_inner)
            w[p + ".mlp.fc2.bias"] = rand(n_embd)
    return w


def self_test(verbose: bool = True) -> bool:
    cfg = _tiny_config()
    model = NomicRef(
        model_dir="/nonexistent",
        dtype=torch.float32,
        weights=_tiny_weights(cfg),
        config=cfg,
    )
    ids = [0, 5, 7, 9, 11, 2]
    ok = True
    vecs = []
    for var in [
        {},
        {"norm": "pre"},
        {"bias": "none"},
        {"bias": "input"},
        {"bias": "slot"},
        {"rot": "interleaved"},
        {"qkv": "interleave"},
        {"w2": "outin"},
        {"pool": "mean_nospecial"},
    ]:
        v = model.embed_ids([ids], **var)[0]
        finite = np.isfinite(v).all()
        norm = float(np.linalg.norm(v))
        if not finite or abs(norm - 1.0) > 1e-5:
            ok = False
        vecs.append(v)
        if verbose:
            print(
                f"[self-test] {variant_tag(resolve_variant(**var)):60s} "
                f"norm={norm:.8f} finite={finite}"
            )
    # Determinism.
    v1 = model.embed_ids([ids], norm="post")[0]
    v2 = model.embed_ids([ids], norm="post")[0]
    if not np.array_equal(v1, v2):
        ok = False
        print("[self-test] determinism FAILED")
    # Different variants should not be accidentally identical.
    if np.allclose(vecs[0], vecs[5], atol=1e-8):
        ok = False
        print("[self-test] interleaved rotary equals neox, unexpected")
    # float64 path.
    model64 = NomicRef(
        model_dir="/nonexistent",
        dtype=torch.float64,
        weights=_tiny_weights(cfg),
        config=cfg,
    )
    v64 = model64.embed_ids([ids])[0]
    if not np.isfinite(v64).all() or abs(float(np.linalg.norm(v64)) - 1.0) > 1e-9:
        ok = False
        print("[self-test] float64 FAILED")
    if verbose:
        print("[self-test] PASS" if ok else "[self-test] FAIL")
    return ok


# ---------------------------------------------------------------------------
# CLI


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--texts", help="input file: jsonl, JSON array, or one text per line")
    p.add_argument("--out", help="output JSON file")
    p.add_argument("--model-dir", default=DEFAULT_MODEL_DIR)
    p.add_argument("--server-url", default=DEFAULT_SERVER_URL)
    p.add_argument(
        "--variant",
        default="",
        help="comma separated key=value variant, e.g. norm=pre,bias=input",
    )
    for key, choices in VARIANT_CHOICES.items():
        if key == "ids_from_server":
            p.add_argument("--ids-from-server", action="store_true")
        else:
            p.add_argument(f"--{key.replace('_', '-')}", choices=list(choices))
    p.add_argument(
        "--dtype", choices=("float32", "float64"), default="float32"
    )
    p.add_argument("--dump", help="directory for per-layer .npy hidden states")
    p.add_argument("--round", type=int, default=None, help="round vectors to N decimals")
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--quiet", action="store_true")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.self_test:
        return 0 if self_test(verbose=not args.quiet) else 1
    if not args.texts:
        print("error: --texts is required (or use --self-test)", file=sys.stderr)
        return 2

    variant = parse_variant(args.variant)
    for key in VARIANT_CHOICES:
        if key == "ids_from_server":
            if args.ids_from_server:
                variant[key] = True
        else:
            value = getattr(args, key)
            if value is not None:
                variant[key] = value

    texts = read_texts(args.texts)
    dtype = torch.float64 if args.dtype == "float64" else torch.float32
    t0 = time.time()
    model = NomicRef(
        args.model_dir,
        dtype=dtype,
        verbose=not args.quiet,
        server_url=args.server_url,
    )
    vecs, ids_list, var = model.embed_with_ids(
        texts, dump_dir=args.dump, **variant
    )
    elapsed = time.time() - t0

    records = []
    for text, ids, vec in zip(texts, ids_list, vecs):
        values = vec.tolist()
        if args.round is not None:
            values = [round(float(x), args.round) for x in values]
        records.append({"text": text, "ids": ids, "embedding": values})
    payload = {
        "model": "nomic-embed-text-v2-moe",
        "model_dir": args.model_dir,
        "dtype": args.dtype,
        "variant": var,
        "count": len(records),
        "dim": int(vecs.shape[1]),
        "elapsed_seconds": round(elapsed, 3),
        "texts": records,
    }
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        if not args.quiet:
            print(f"wrote {args.out} ({len(records)} vectors)", file=sys.stderr)
    else:
        json.dump(payload, sys.stdout, ensure_ascii=False)
        sys.stdout.write("\n")
    if not args.quiet:
        print(
            f"[nomic_ref] {len(texts)} texts in {elapsed:.2f}s "
            f"({variant_tag(var)})",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
