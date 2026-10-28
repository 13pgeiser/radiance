#!/usr/bin/env python3
"""diag_gemm_f16_real.py -- exl3dense_gemm_f16 on the container's real GDN weights.

The GDN block's `in_proj_a` / `in_proj_b` are plain F16 tensors in the container, and the engine's
`gemm_nt` cannot be handed them beside the graph's bf16 activation (declared F16 it refuses, declared
F32 it zeroes the result, and either way the op lands on the host). The plugin does those two
projections itself; this script checks that its row produces the projection's values on real data.

Build the library first:  ./build_diag_libs.sh
Then:                     EXL3DENSE_DIAG_DUMP=/tmp/rad_states14.bin ./diag_gemm_f16_real.py

Inputs, both from the real run: `models/base-exl3`'s
`model.language_model.layers.0.linear_attn.in_proj_a.weight` (F16 [48, 5120]) and the first 8 rows of
the engine's tag-4 tap in /tmp/rad_states14.bin (206 x 5120 f32, after a text header). The reference
is numpy over the same bytes: the activation rounded to bf16 (what the operand holds), widened
exactly, multiplied against the f16 weight in f64.
"""
import ctypes
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exl3_oracle_diag as D  # noqa: E402

PROJ = 'model.language_model.layers.0.linear_attn.in_proj_a.weight'
ROWS = 8


class Exl3GemmF16Call(ctypes.Structure):
    _fields_ = [
        ('a', ctypes.c_void_p), ('a_pitch', ctypes.c_int64),
        ('w', ctypes.c_void_p),
        ('y', ctypes.c_void_p), ('y_f32', ctypes.c_int), ('y_pitch', ctypes.c_int64),
        ('rows', ctypes.c_int64), ('N', ctypes.c_int64), ('K', ctypes.c_int64),
    ]


def op(a_bits, w_bits, y, y_f32, N, K):
    """The library's host row on bf16 activation bits [rows, K] and f16 weight bits [N, K]."""
    lib = ctypes.CDLL(str(D.LIBS / 'libgemmf16.so'))
    lib.exl3dense_gemm_f16_host.restype = ctypes.c_int
    lib.exl3dense_gemm_f16_host.argtypes = [ctypes.POINTER(Exl3GemmF16Call)]
    c = Exl3GemmF16Call()
    c.a = a_bits.ctypes.data
    c.a_pitch = K
    c.w = w_bits.ctypes.data
    c.y = y.ctypes.data
    c.y_f32 = 1 if y_f32 else 0
    c.y_pitch = N
    c.rows, c.N, c.K = a_bits.shape[0], N, K
    rc = lib.exl3dense_gemm_f16_host(ctypes.byref(c))
    if rc != 0:
        raise RuntimeError(f'exl3dense_gemm_f16_host -> {rc}')
    return y


def metrics(got, want):
    got = np.asarray(got, dtype=np.float64).reshape(-1)
    want = np.asarray(want, dtype=np.float64).reshape(-1)
    den = np.linalg.norm(want)
    return float(np.linalg.norm(got - want) / den), float(np.max(np.abs(got - want)))


def main():
    w = D.load_tensor(PROJ)                       # f16 [48, 5120]
    w_bits = np.ascontiguousarray(w).astype(np.float16).view(np.uint16)
    N, K = w.shape
    assert (N, K) == (48, 5120), w.shape

    tag4 = D.load_first(D.DUMP, {4})[4]            # the engine's tag-4 tap, f32 [206, 5120]
    x = tag4[:ROWS]
    a_bits = np.ascontiguousarray(D.bf16_round(x))  # what the op's `a` operand holds

    y16 = np.zeros((ROWS, N), dtype=np.uint16)
    y32 = np.zeros((ROWS, N), dtype=np.float32)
    op(a_bits, w_bits, y16, 0, N, K)
    op(a_bits, w_bits, y32, 1, N, K)

    # The reference from the same bytes: the bf16 activation widened exactly, the f16 weight exactly,
    # the products summed in f64.
    ref = D.bf16_to_f32(a_bits).astype(np.float64) @ w.astype(np.float64).T
    ref16 = D.bf16_to_f32(D.bf16_round(ref))       # the reference after the bf16 store
    floor, floor_max = metrics(ref16, ref)
    store_mismatch = int(np.count_nonzero(y16 != D.bf16_round(y32)))

    print(f'weight {PROJ.rsplit(".", 2)[-2]}: f16 [{N}, {K}] from {D.index_of(PROJ)}')
    print(f'activation: tag 4, {ROWS} of {tag4.shape[0]} rows, f32 -> bf16')
    print(f'reference: float64 over the same bytes')
    print()
    r32, m32 = metrics(y32, ref)
    r16, m16 = metrics(D.bf16_to_f32(y16), ref)
    print(f'  f32 output  rel_L2={r32:.3e}  max_abs={m32:.3e}')
    print(f'  bf16 output rel_L2={r16:.3e}  max_abs={m16:.3e}   (bf16 store floor '
          f'{floor:.3e} / {floor_max:.3e})')
    print(f'  bf16 output == bf16(f32 output): {"yes" if store_mismatch == 0 else "NO "} '
          f'({store_mismatch} of {y16.size} differ)')
    print()
    print(f'  ||y32||={np.linalg.norm(y32):.4f} min={y32.min():.4f} max={y32.max():.4f} '
          f'zeros={int(np.count_nonzero(y32 == 0))}/{y32.size}')
    print(f'  reference ||ref||={np.linalg.norm(ref):.4f}')

    ok = r32 < 1e-5 and store_mismatch == 0 and np.all(np.isfinite(y32)) and np.any(y32 != 0)
    print()
    print('  -> the plugin row produces the projection: '
          f'{"yes" if ok else "NO"} (f32 within 1e-5 of the f64 reference, bf16 within its store '
          'floor, nothing zeroed)')
    if not ok:
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
