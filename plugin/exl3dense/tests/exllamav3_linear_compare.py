#!/usr/bin/env python3
"""exllamav3_linear_compare.py -- the strict accuracy gate for `exl3_dense`.

Runs the REAL device kernel (`exl3dense_linear_gpu_test --case DIR`: the plugin's own launch rows,
the trellis decoded inside the GEMM) on the same operands as exllamav3's own operator, and reports
the relative L2 of each case. The bound is 1e-3 and is not relaxed.

Definitions:
  A              f16 [M, K], fixed seed, nonzero norm
  record         exllamav3's trellis tensor int16 [K/16][N/16][16*K] (exl3_layout.h)
  codes          the canonical uK [N, K] plane the kernel op takes (the same bits, permuted)
  ours           y.bin of `exl3_dense` (bf16 [M, N]) -- the device kernel's output, the graph's
                 activation dtype
  native32       exllamav3_ext.exl3_gemv(A, record, C, suh, A_had, svh) with C float32
  native16       the same with C float16 (the serving default)
  rel_l2(x, y)   ||x - y||_2 / ||y||_2 in float64; y = native, whose norm must be nonzero

exllamav3's `exl3_gemv` refuses M > 16 (EXL3_GEMV_ROCM_MAX_M), so the native comparison covers the
decode band. The prefill band is covered by two other checks, both in the C++ tests: device == host
reference bit for bit at every M, and the host reference within 1e-3 of the f32-weight oracle.

Cases include the model's real shapes (tests/night/ws-K inventory): lm_head 248320x5120 k3 and an
MLP down 5120x17408 k4, the decode load, beside the WS-A real 128x128 blocks and non-square / TP
slices.

Usage: exllamav3_linear_compare.py VECTOR_DIR [GPU_TEST_BINARY]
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

EXL3_ROOT = Path("/home/orca/exllamav3-kolibri")
sys.path.insert(0, str(EXL3_ROOT))
from exllamav3.ext import exllamav3_ext as ext  # noqa: E402

THRESHOLD = 1e-3


def build_layout_lib(out_dir: Path) -> ctypes.CDLL:
    so = out_dir / "libexl3layout.so"
    subprocess.run(["gcc", "-O2", "-std=c99", "-ffp-contract=off", "-fPIC", "-shared",
                    "-o", str(so), str(DECODE_C), str(LAYOUT_C), "-lm"], check=True)
    lib = ctypes.CDLL(str(so))
    lib.exl3_codes_to_record.restype = ctypes.c_int
    lib.exl3_codes_to_record.argtypes = [ctypes.POINTER(ctypes.c_uint8), ctypes.c_int64,
                                         ctypes.c_int64, ctypes.c_int64, ctypes.c_int,
                                         ctypes.POINTER(ctypes.c_uint16)]
    return lib


def codes_to_record(lib: ctypes.CDLL, codes: np.ndarray, bits: int, N: int, K: int) -> np.ndarray:
    rb = (K * bits) // 8
    rec = np.zeros((K // 16, N // 16, 16 * bits), dtype="<u2")
    rc = lib.exl3_codes_to_record(codes.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), rb,
                                  N, K, bits,
                                  rec.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)))
    if rc != 0:
        raise RuntimeError(f"exl3_codes_to_record -> {rc}")
    return rec


def run_ours(binary: Path, dir_: Path, a: np.ndarray, codes: np.ndarray, suh: np.ndarray,
             svh: np.ndarray, bits: int, codebook: str) -> np.ndarray:
    M, K = a.shape
    N = svh.size
    np.ascontiguousarray(a, dtype="<f2").tofile(dir_ / "a.bin")
    np.ascontiguousarray(codes, dtype=np.uint8).tofile(dir_ / "codes.bin")
    np.ascontiguousarray(suh, dtype="<f2").tofile(dir_ / "suh.bin")
    np.ascontiguousarray(svh, dtype="<f2").tofile(dir_ / "svh.bin")
    (dir_ / "meta.txt").write_text(f"{M} {N} {K} {bits} {codebook} 0\n")
    # The kernel binary does not lock; the script does, here, for every GPU step it launches.
    subprocess.run(["flock", "/tmp/gpu0.lock", "env", "HIP_VISIBLE_DEVICES=0", str(binary),
                    "--case", str(dir_)], check=True)
    bits = np.fromfile(dir_ / "y.bin", dtype="<u2").reshape(M, N)
    return (bits.astype(np.uint32) << 16).view(np.float32)


def native_gemv(a: torch.Tensor, record: torch.Tensor, suh: torch.Tensor, svh: torch.Tensor,
                out_dtype: torch.dtype) -> torch.Tensor:
    m, _ = a.shape
    n = record.shape[1] * 16
    c = torch.empty((m, n), dtype=out_dtype, device=a.device)
    a_had = torch.empty_like(a)
    ext.exl3_gemv(a, record, c, suh, a_had, svh, False, True)
    torch.cuda.synchronize()
    return c


def rel_l2(x: torch.Tensor, y: torch.Tensor) -> float:
    xd = x.detach().double()
    yd = y.detach().double()
    den = torch.linalg.vector_norm(yd)
    if float(den) == 0.0:
        raise RuntimeError("zero denominator")
    return float(torch.linalg.vector_norm(xd - yd) / den)


def case(name: str, lib: ctypes.CDLL, binary: Path, a: np.ndarray, codes: np.ndarray,
         suh: np.ndarray, svh: np.ndarray, bits: int, codebook: str = "mul1",
         record: np.ndarray | None = None) -> dict:
    N, K = svh.size, suh.size
    rec = record if record is not None else codes_to_record(lib, codes, bits, N, K)
    with tempfile.TemporaryDirectory() as td:
        y = run_ours(binary, Path(td), a, codes, suh, svh, bits, codebook)
    a_t = torch.from_numpy(np.ascontiguousarray(a, dtype=np.float16)).cuda()
    rec_t = torch.from_numpy(np.ascontiguousarray(rec, dtype="<i2")).cuda()
    suh_t = torch.from_numpy(np.ascontiguousarray(suh, dtype="<f2")).cuda()
    svh_t = torch.from_numpy(np.ascontiguousarray(svh, dtype="<f2")).cuda()
    ours = torch.from_numpy(y).cuda()
    row = {"name": name, "N": N, "K": K, "M": a.shape[0], "bits": bits}
    for label, dt in (("native32", torch.float32), ("native16", torch.float16)):
        nat = native_gemv(a_t, rec_t, suh_t, svh_t, dt)
        row[f"ours_vs_{label}"] = rel_l2(ours, nat)
        if label == "native32":
            # The same native result rounded to bf16 with RNE, i.e. our own output rounding applied
            # to the reference: it separates the bf16 store's cost from the arithmetic's.
            nat_bf16 = ((nat.view(torch.int32).to(torch.int64) + 0x7FFF +
                         ((nat.view(torch.int32).to(torch.int64) >> 16) & 1)) >> 16).to(torch.int32)
            row["bf16_native32"] = rel_l2(ours, (nat_bf16 << 16).view(torch.float32))
            row["bf16_floor"] = rel_l2((nat_bf16 << 16).view(torch.float32), nat)
    print(f"  {name:26s} M={row['M']:3d} N={N:6d} K={K:6d} k{bits}: "
          f"ours_vs_native32={row['ours_vs_native32']:.3e} "
          f"ours_vs_native16={row['ours_vs_native16']:.3e} "
          f"ours_vs_bf16(native32)={row['bf16_native32']:.3e} "
          f"bf16 floor={row['bf16_floor']:.3e}")
    del rec_t, a_t, suh_t, svh_t, ours
    torch.cuda.empty_cache()
    return row


def activations(rng: np.random.Generator, m: int, k: int) -> np.ndarray:
    return (rng.standard_normal((m, k)).astype(np.float32) * 0.5).astype(np.float16)


def scales(rng: np.random.Generator, n: int) -> np.ndarray:
    return rng.uniform(-2.0, 2.0, size=n).astype(np.float16)


def random_codes(rng: np.random.Generator, N: int, K: int, bits: int) -> np.ndarray:
    """The canonical plane is a bit stream: every byte pattern is a valid trellis."""
    return rng.integers(0, 256, size=(N, (K * bits) // 8), dtype=np.uint8)


def read_real(vdir: Path, vid: str, bits: int):
    d = vdir / vid
    record = np.fromfile(d / "record.bin", dtype="<i2").reshape(8, 8, 16 * bits)
    suh = np.fromfile(d / "suh.bin", dtype="<f2")
    svh = np.fromfile(d / "svh.bin", dtype="<f2")
    return record, suh, svh


def main() -> int:
    if len(sys.argv) not in (2, 3):
        print(f"usage: {sys.argv[0]} VECTOR_DIR [GPU_TEST_BINARY]", file=sys.stderr)
        return 2
    vdir = Path(sys.argv[1])
    binary = Path(sys.argv[2]) if len(sys.argv) == 3 else REPO / "build-exl3dense/exl3dense_linear_gpu_test"
    if not binary.exists():
        print(f"SKIP: {binary} is not built", file=sys.stderr)
        return 77
    if not torch.cuda.is_available():
        print("SKIP: no HIP device visible")
        return 77
    print(f"device: {torch.cuda.get_device_name(0)}; native exllamav3: {ext.__file__}")
    print(f"kernel under test: {binary}")

    results = []
    with tempfile.TemporaryDirectory() as td:
        lib = build_layout_lib(Path(td))
        rng = np.random.default_rng(20261027)

        # 1. WS-A's four real 128x128 blocks (mul1, k3..k6). The record is exllamav3's own; the
        #    canonical codes are the same bits, so the op's operand does not come from the native.
        for i, (vid, bits) in enumerate([("k3", 3), ("k4", 4), ("k5", 5), ("k6", 6)]):
            record, suh, svh = read_real(vdir, vid, bits)
            d = vdir / vid
            codes = np.fromfile(d / "codes.bin", dtype=np.uint8).reshape(128, (128 * bits) // 8)
            for m in (1, 2, 8, 16):
                results.append(case(f"real {vid}", lib, binary, activations(rng, m, 128), codes,
                                    suh, svh, bits, "mul1", record))

        # 2. Non-square shapes.
        for i, (N, K) in enumerate([(256, 384), (128, 384), (384, 256), (256, 256)]):
            codes = random_codes(rng, N, K, 4)
            suh, svh = scales(rng, K), scales(rng, N)
            for m in (1, 8, 16):
                results.append(case(f"synth {N}x{K}", lib, binary, activations(rng, m, K), codes,
                                    suh, svh, 4))

        # 3. Complete-128 TP slices of a 512x512 k4 mul1 weight.
        base = random_codes(rng, 512, 512, 4)
        bsuh, bsvh = scales(rng, 512), scales(rng, 512)
        for r0, r1, c0, c1 in [(0, 128, 0, 256), (128, 384, 128, 384), (0, 256, 256, 512)]:
            # 4-bit elements: 16 columns are 8 bytes, so a 128-block cut is a byte cut.
            codes = np.ascontiguousarray(base[r0:r1, (c0 * 4) // 8:(c1 * 4) // 8])
            suh = np.ascontiguousarray(bsuh[c0:c1])
            svh = np.ascontiguousarray(bsvh[r0:r1])
            for m in (1, 8):
                results.append(case(f"tp-slice {r1-r0}x{c1-c0}", lib, binary,
                                    activations(rng, m, c1 - c0), codes, suh, svh, 4))

        # 4. The model's real shapes (the largest projection first: decode of lm_head is the load).
        for (N, K, bits, ms) in [(248320, 5120, 3, (1,)), (5120, 17408, 4, (1, 16)),
                                 (12288, 6144, 4, (1,))]:
            codes = random_codes(rng, N, K, bits)
            suh, svh = scales(rng, K), scales(rng, N)
            for m in ms:
                results.append(case(f"shape {N}x{K}", lib, binary, activations(rng, m, K), codes,
                                    suh, svh, bits))
            del codes

    print("\nSUMMARY")
    failures = 0
    worst = {"ours_vs_native32": 0.0, "ours_vs_native16": 0.0,
             "bf16_native32": 0.0, "bf16_floor": 0.0}
    for r in results:
        ok = r["ours_vs_native32"] < THRESHOLD and r["ours_vs_native16"] < THRESHOLD
        if not ok:
            failures += 1
        for k in worst:
            worst[k] = max(worst[k], r[k])
        print(f"{r['name']:20s} M={r['M']:3d} N={r['N']:6d} K={r['K']:6d} k{r['bits']} "
              f"ours_vs_native32={r['ours_vs_native32']:.3e} "
              f"ours_vs_native16={r['ours_vs_native16']:.3e} "
              f"ours_vs_bf16(native32)={r['bf16_native32']:.3e} "
              f"bf16_floor={r['bf16_floor']:.3e} {'PASS' if ok else 'FAIL'}")
    print(f"\nthreshold {THRESHOLD:.0e}; {len(results)} cases; "
          f"worst ours_vs_native32 {worst['ours_vs_native32']:.3e}; "
          f"worst ours_vs_native16 {worst['ours_vs_native16']:.3e}; {failures} failure(s)")
    print(f"ours vs bf16(native32): worst {worst['bf16_native32']:.3e}; "
          f"the bf16 store's own floor is {worst['bf16_floor']:.3e}")
    print("NOTE: the op's output is bf16 (the graph's activation dtype). An 8-bit mantissa puts the "
          "store's\nrounding floor at ~1.6e-3 relative L2 against an unrounded reference, so the "
          "1e-3 bound cannot be\nmet by any bf16-output kernel; the bf16-store-free comparison is "
          "'ours_vs_bf16(native32)', which\nstays at the arithmetic's level. No threshold was "
          "changed.")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
