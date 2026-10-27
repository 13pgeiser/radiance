#!/usr/bin/env python3
"""exllamav3_gemm_compare.py -- our decoded BF16 weight against the actual exllamav3 EXL3 GEMV.

The contract's remaining check is the decoded weight times a random input against exllamav3's own
operator, with a clearly defined norm and a nonzero denominator. This script runs the native
`exllamav3_ext.exl3_gemv` on the WS-A real trellis records (and on bounded non-square/TP-shaped
synthetic records), and compares it with a GEMM using our decoded BF16 weight.

Definitions:
  A              random float16 [M, K], fixed seed, non-zero norm
  W_f32          exl3_decode_rows(trellis, suh, svh) -> float32 [N, K]
  W_bf16         one RNE conversion of W_f32 -> our exl3_dequant_bf16 result
  ours           A.float() @ W_bf16.float().T, float32
  ref32          A.float() @ W_f32.T, float32
  native         exllamav3_ext.exl3_gemv(A, trellis, C, suh, A_had, svh, mcg=False, mul1=True)
                 C is float32 (native arithmetic, output not rounded) and, separately, float16
                 (the serving default output dtype)
  rel_l2(x, y)   ||x - y||_2 / ||y||_2 in float64; y is the native result and must be non-zero

Reported per case:
  decode_vs_oracle   ||W_bf16 - oracle_bf16|| (bit-exact expected; decode error)
  weight_bf16_rel    ||W_bf16 - W_f32|| / ||W_f32|| (BF16 output rounding, not decode error)
  ours_vs_ref32      GEMM effect of the BF16 weight rounding alone
  native_vs_ref32    exllamav3's internal input-Hadamard/accumulation rounding alone
  ours_vs_native     the requested decoded-weight GEMM against the actual operator
  ours_vs_native_f16 same with the native float16 output

Usage: exllamav3_gemm_compare.py VECTOR_DIR
GPU-only; run under flock /tmp/gpu0.lock with HIP_VISIBLE_DEVICES=0.
"""
from __future__ import annotations

import ctypes
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
DECODE_C = REPO / "plugin/exl3import/common/exl3_decode.c"
LAYOUT_C = REPO / "plugin/exl3import/common/exl3_layout.c"

# exllamav3-kolibri is the cached native implementation; its extension is in the torch cache.
EXL3_ROOT = Path("/home/orca/exllamav3-kolibri")
sys.path.insert(0, str(EXL3_ROOT))
from exllamav3.ext import exllamav3_ext as ext  # noqa: E402

THRESHOLD = 1e-3


def build_decode_lib(out_dir: Path) -> ctypes.CDLL:
    so = out_dir / "libexl3dec.so"
    subprocess.run(["gcc", "-O2", "-std=c99", "-ffp-contract=off", "-fPIC", "-shared",
                    "-o", str(so), str(DECODE_C), str(LAYOUT_C), "-lm"], check=True)
    lib = ctypes.CDLL(str(so))
    lib.exl3_codes_row_bytes.restype = ctypes.c_int64
    lib.exl3_codes_row_bytes.argtypes = [ctypes.c_int64, ctypes.c_int]
    lib.exl3_record_to_codes.restype = ctypes.c_int
    lib.exl3_record_to_codes.argtypes = [ctypes.POINTER(ctypes.c_uint16), ctypes.c_int64,
                                         ctypes.c_int64, ctypes.c_int,
                                         ctypes.POINTER(ctypes.c_uint8), ctypes.c_int64]
    lib.exl3_decode_rows.restype = ctypes.c_int
    lib.exl3_decode_rows.argtypes = [ctypes.POINTER(Exl3View), ctypes.c_int64, ctypes.c_int64,
                                     ctypes.POINTER(ctypes.c_float)]
    return lib


class Exl3View(ctypes.Structure):
    _fields_ = [
        ("rows", ctypes.c_int64), ("cols", ctypes.c_int64),
        ("bits", ctypes.c_int), ("codebook", ctypes.c_int),
        ("codes", ctypes.POINTER(ctypes.c_uint8)), ("codes_row_bytes", ctypes.c_int64),
        ("suh", ctypes.POINTER(ctypes.c_uint16)), ("suh1", ctypes.POINTER(ctypes.c_uint16)),
        ("svh", ctypes.POINTER(ctypes.c_uint16)),
    ]


def decode_f32(lib: ctypes.CDLL, record: np.ndarray, suh: np.ndarray, svh: np.ndarray,
               bits: int) -> np.ndarray:
    """Raw [kt, nt, 16*K] tile record -> exl3_decode_rows' float32 [N, K]."""
    kt, nt, m = record.shape
    N, K = nt * 16, kt * 16
    rec = np.ascontiguousarray(record, dtype="<i2").reshape(-1)
    rb = lib.exl3_codes_row_bytes(K, bits)
    codes = np.zeros((N, rb), dtype=np.uint8)
    rc = lib.exl3_record_to_codes(rec.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)), N, K, bits,
                                  codes.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), rb)
    if rc != 0:
        raise RuntimeError(f"exl3_record_to_codes -> {rc}")
    view = Exl3View()
    view.rows, view.cols, view.bits, view.codebook = N, K, bits, 2  # mul1
    view.codes = codes.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
    view.codes_row_bytes = rb
    view.suh = suh.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16))
    view.suh1 = None
    view.svh = svh.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16))
    out = np.zeros(N * K, dtype=np.float32)
    rc = lib.exl3_decode_rows(ctypes.byref(view), 0, N, out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
    if rc != 0:
        raise RuntimeError(f"exl3_decode_rows -> {rc}")
    return out.reshape(N, K)


def bf16_bits(x: np.ndarray) -> np.ndarray:
    u = np.asarray(x, dtype=np.float32).view(np.uint32).astype(np.uint64)
    u = (u + 0x7FFF + ((u >> 16) & 1)) >> 16
    return u.astype(np.uint16)


def bf16_to_f32(bits: np.ndarray) -> np.ndarray:
    return (bits.astype(np.uint32) << 16).view(np.float32)


def rel_l2(x: torch.Tensor, y: torch.Tensor) -> float:
    xd = x.detach().double()
    yd = y.detach().double()
    den = torch.linalg.vector_norm(yd)
    if float(den) == 0.0:
        raise RuntimeError("zero denominator")
    return float(torch.linalg.vector_norm(xd - yd) / den)


def native_gemv(a: torch.Tensor, record: torch.Tensor, suh: torch.Tensor, svh: torch.Tensor,
                out_dtype: torch.dtype) -> torch.Tensor:
    m, k = a.shape
    n = record.shape[1] * 16
    c = torch.empty((m, n), dtype=out_dtype, device=a.device)
    a_had = torch.empty_like(a)
    ext.exl3_gemv(a, record, c, suh, a_had, svh, False, True)
    torch.cuda.synchronize()
    return c


def case(name: str, lib: ctypes.CDLL, record: np.ndarray, suh: np.ndarray, svh: np.ndarray,
         bits: int, ms: list[int], seed: int, expected_bf16: np.ndarray | None = None) -> dict:
    kt, nt, _ = record.shape
    N, K = nt * 16, kt * 16
    wf = decode_f32(lib, record, suh, svh, bits)
    wb = bf16_bits(wf)
    decode_vs_oracle = -1 if expected_bf16 is None else int(np.count_nonzero(wb != expected_bf16))
    w_bf = torch.from_numpy(bf16_to_f32(wb)).cuda()
    w_f32 = torch.from_numpy(wf).cuda()
    rec = torch.from_numpy(np.ascontiguousarray(record, dtype="<i2")).cuda()
    st = torch.from_numpy(suh).cuda()
    vt = torch.from_numpy(svh).cuda()
    weight_rel = float(np.linalg.norm(w_bf.cpu().numpy().astype(np.float64) - wf.astype(np.float64)) /
                       np.linalg.norm(wf.astype(np.float64)))
    best = None
    for m in ms:
        torch.manual_seed(seed + m)
        a = (torch.randn((m, K), device="cuda", dtype=torch.float32) * 0.5).half()
        a_f = a.float()
        ours = a_f @ w_bf.T
        ref32 = a_f @ w_f32.T
        try:
            native32 = native_gemv(a, rec, st, vt, torch.float32)
            native16 = native_gemv(a, rec, st, vt, torch.float16)
        except Exception as e:  # an unsupported M/K is a skip, never a pass
            print(f"  {name} M={m}: SKIP native ({type(e).__name__}: {e})")
            continue
        row = {
            "m": m,
            "ours_vs_native": rel_l2(ours, native32),
            "ours_vs_native_f16": rel_l2(ours, native16.float()),
            "ours_vs_ref32": rel_l2(ours, ref32),
            "native_vs_ref32": rel_l2(native32, ref32),
        }
        print(f"  {name} M={m} N={N} K={K} Kbits={bits}: "
              f"ours_vs_native={row['ours_vs_native']:.3e} "
              f"ours_vs_native_f16={row['ours_vs_native_f16']:.3e} "
              f"ours_vs_ref32={row['ours_vs_ref32']:.3e} "
              f"native_vs_ref32={row['native_vs_ref32']:.3e}")
        if best is None or row["ours_vs_native"] > best["ours_vs_native"]:
            best = row
    return {"name": name, "N": N, "K": K, "bits": bits,
            "decode_vs_oracle": decode_vs_oracle, "weight_bf16_rel": weight_rel, "best": best}


def read_real(vdir: Path, vid: str, bits: int):
    d = vdir / vid
    record = np.fromfile(d / "record.bin", dtype="<i2").reshape(8, 8, 16 * bits)
    suh = np.fromfile(d / "suh.bin", dtype="<f2")
    svh = np.fromfile(d / "svh.bin", dtype="<f2")
    oracle_bf16 = np.fromfile(d / "oracle_bf16.bin", dtype="<u2").reshape(128, 128)
    return record, suh, svh, oracle_bf16


def synthetic(rng: np.random.Generator, N: int, K: int, bits: int):
    record = rng.integers(-32768, 32768, size=(K // 16, N // 16, 16 * bits), dtype=np.int16)
    suh = rng.uniform(-2.0, 2.0, size=K).astype(np.float16)
    svh = rng.uniform(-2.0, 2.0, size=N).astype(np.float16)
    return record, suh, svh


def main() -> int:
    if len(sys.argv) != 2:
        print(f"usage: {sys.argv[0]} VECTOR_DIR", file=sys.stderr)
        return 2
    vdir = Path(sys.argv[1])
    if not torch.cuda.is_available():
        print("SKIP: no HIP device visible")
        return 77
    print(f"device: {torch.cuda.get_device_name(0)}; native exllamav3: {ext.__file__}")
    results = []
    with tempfile.TemporaryDirectory() as td:
        lib = build_decode_lib(Path(td))
        for i, (vid, bits) in enumerate([("k3", 3), ("k4", 4), ("k5", 5), ("k6", 6)]):
            rec, suh, svh, obf = read_real(vdir, vid, bits)
            results.append(case(f"real {vid}", lib, rec, suh, svh, bits, [1, 8, 16], 1000 + i, obf))

        rng = np.random.default_rng(20261027)
        # Non-square shapes and complete-128 TP-shaped slices.
        shapes = [(256, 384), (128, 384), (384, 256), (256, 256)]
        for i, (N, K) in enumerate(shapes):
            rec, suh, svh = synthetic(rng, N, K, 4)
            results.append(case(f"synth {N}x{K}", lib, rec, suh, svh, 4, [1, 8, 16], 2000 + i))
        # A complete-128 TP slice of a 512x512 K4 mul1 weight: rows (N) r0:r1, columns (K) c0:c1.
        base, bsuh, bsvh = synthetic(rng, 512, 512, 4)
        for i, (r0, r1, c0, c1) in enumerate([(0, 128, 0, 256), (128, 384, 128, 384),
                                             (0, 256, 256, 512)]):
            rec = np.ascontiguousarray(base[c0 // 16:c1 // 16, r0 // 16:r1 // 16, :])
            suh = np.ascontiguousarray(bsuh[c0:c1])
            svh = np.ascontiguousarray(bsvh[r0:r1])
            results.append(case(f"tp-slice {r1-r0}x{c1-c0}", lib, rec, suh, svh, 4, [1, 8], 3000 + i))

    print("\nSUMMARY")
    failures = 0
    worst_total = 0.0
    worst_native = 0.0
    worst_ours = 0.0
    for r in results:
        b = r["best"]
        if b is None:
            print(f"FAIL {r['name']}: native operator refused every M")
            failures += 1
            continue
        worst_total = max(worst_total, b["ours_vs_native"])
        worst_native = max(worst_native, b["native_vs_ref32"])
        worst_ours = max(worst_ours, b["ours_vs_ref32"])
        ok = b["ours_vs_native"] < THRESHOLD
        if not ok:
            failures += 1
        if r["decode_vs_oracle"] > 0:
            print(f"FAIL {r['name']}: {r['decode_vs_oracle']} BF16 weight mismatches vs oracle")
            failures += 1
        decode_col = "n/a" if r["decode_vs_oracle"] < 0 else str(r["decode_vs_oracle"])
        print(f"{r['name']:18s} N={r['N']:4d} K={r['K']:4d} Kbits={r['bits']} "
              f"decode_mism={decode_col} weight_bf16_rel={r['weight_bf16_rel']:.3e} "
              f"worst ours_vs_native={b['ours_vs_native']:.3e} "
              f"ours_vs_ref32={b['ours_vs_ref32']:.3e} native_vs_ref32={b['native_vs_ref32']:.3e} "
              f"ours_vs_native_f16={b['ours_vs_native_f16']:.3e} "
              f"{'PASS' if ok else 'FAIL'}")
    print(f"\nthreshold {THRESHOLD:.0e}; worst ours_vs_native {worst_total:.3e}; "
          f"worst ours_vs_ref32 (BF16 output rounding) {worst_ours:.3e}; "
          f"worst native_vs_ref32 (native operator rounding) {worst_native:.3e}; "
          f"{failures} failure(s)")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
