#!/usr/bin/env python3
"""exl3_oracle_diag.py -- the shared machinery of the offline diagnosis (see diag_op_vs_native.py).

Takes the engine's own dumps (`exl3dense_dump` format, EXL3DENSE_DIAG_DUMP), the checkpoint's own
exllamav3 trellis + suh/svh (`models/base-exl3`), and drives the library's HOST reference through
ctypes: one function to run a projection on given activation rows, plus the dump reader and the
rel/cos helpers. The two C libraries it loads are built by build_diag_libs.sh next to this file (or
set EXL3_DIAG_LIBS).
"""
import ctypes
import json
import os
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent          # .../plugin/exl3dense/tests/diag
REPO = HERE.parents[4]
CKPT = REPO / 'models/base-exl3'
# The engine's dump file (EXL3DENSE_DUMP of the run being diagnosed) and the two taps:
DUMP = Path(os.environ.get('EXL3DENSE_DIAG_DUMP', '/tmp/rad_states14.bin'))
TAG_INPUT = 4
TAG_GATE_UP = 3
ROWS = 8


# ----------------------------------------------------------------------------- the engine's dumps
def load_first(path, tags):
    """First record of each tag: {tag: f32 [rows, n]}."""
    out = {}
    pos = 0
    with open(path, 'rb') as f:
        while True:
            line = f.readline()
            if not line:
                break
            m = re.match(rb'exl3dense_dump tag=(-?\d+) rows=(\d+) n=(\d+)\n$', line)
            if not m:
                raise SystemExit(f'unexpected header at {pos}: {line[:80]!r}')
            tag, rows, n = int(m.group(1)), int(m.group(2)), int(m.group(3))
            count = rows * n * 4
            if tag in tags and tag not in out:
                out[tag] = np.frombuffer(f.read(count), dtype='<f4').reshape(rows, n).copy()
            else:
                f.seek(count, 1)
            pos = f.tell()
            if len(out) == len(tags):
                # keep going only a little: the first record of each tag is layer 0's
                pass
    return out


# ----------------------------------------------------------------------------- the checkpoint weights
def index_of(name):
    idx = json.load(open(CKPT / 'model.safetensors.index.json'))['weight_map']
    return idx[name]


def load_tensor(name):
    """A checkpoint tensor as numpy; bf16 comes through torch, converted to f32 exactly."""
    from safetensors import safe_open
    shard = index_of(name)
    try:
        with safe_open(str(CKPT / shard), framework='numpy') as f:
            return f.get_tensor(name)
    except TypeError:
        import torch
        with safe_open(str(CKPT / shard), framework='pt') as f:
            return f.get_tensor(name).float().numpy()


def weights(name):
    """(bits, codebook, trellis int16 [kt, nt, 16*bits], suh f16 [K], svh f16 [N])."""
    trellis = load_tensor(name + '.trellis')
    suh = load_tensor(name + '.suh')
    svh = load_tensor(name + '.svh')
    mul1 = name + '.mul1'
    mcg = name + '.mcg'
    try:
        load_tensor(mul1)
        codebook = 2                     # EXL3_CB_MUL1
    except Exception:
        try:
            load_tensor(mcg)
            codebook = 1                 # EXL3_CB_MCG
        except Exception:
            codebook = 0                 # EXL3_CB_3INST
    kt, nt, _ = trellis.shape
    bits = trellis.shape[2] // 16
    return bits, codebook, np.ascontiguousarray(trellis, dtype='<i2'), \
        np.ascontiguousarray(suh, dtype='<f2').reshape(-1), \
        np.ascontiguousarray(svh, dtype='<f2').reshape(-1)


# ----------------------------------------------------------------------------- the library's oracle
class Exl3LinearCall(ctypes.Structure):
    _fields_ = [
        ('a', ctypes.c_void_p), ('a_dtype', ctypes.c_uint32), ('a_pitch', ctypes.c_int64),
        ('codes', ctypes.c_void_p), ('codes_row_bytes', ctypes.c_int64),
        ('suh', ctypes.c_void_p), ('svh', ctypes.c_void_p),
        ('y', ctypes.c_void_p), ('y_f32', ctypes.c_int), ('y_pitch', ctypes.c_int64),
        ('M', ctypes.c_int64), ('N', ctypes.c_int64), ('K', ctypes.c_int64),
        ('bits', ctypes.c_int), ('codebook', ctypes.c_int),
    ]


RAD_F16, RAD_BF16 = 2, 3


LIBS = Path(os.environ.get('EXL3_DIAG_LIBS', HERE))


class Library:
    def __init__(self):
        self.layout = ctypes.CDLL(str(LIBS / 'libexl3lin.so'))
        self.layout.exl3_codes_row_bytes.restype = ctypes.c_int64
        self.layout.exl3_codes_row_bytes.argtypes = [ctypes.c_int64, ctypes.c_int]
        self.layout.exl3_record_to_codes.restype = ctypes.c_int
        self.layout.exl3_record_to_codes.argtypes = [
            ctypes.POINTER(ctypes.c_uint16), ctypes.c_int64, ctypes.c_int64, ctypes.c_int,
            ctypes.POINTER(ctypes.c_uint8), ctypes.c_int64]
        self.lib = ctypes.CDLL(str(LIBS / 'libexl3dense.so'))
        self.lib.exl3dense_linear_host.restype = ctypes.c_int
        self.lib.exl3dense_linear_host.argtypes = [
            ctypes.POINTER(Exl3LinearCall), ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float)]

    def canonical_codes(self, trellis, bits, N, K):
        rb = self.layout.exl3_codes_row_bytes(K, bits)
        codes = np.zeros((N, rb), dtype=np.uint8)
        rec = trellis.reshape(-1).view(np.uint16)
        rc = self.layout.exl3_record_to_codes(
            rec.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)), N, K, bits,
            codes.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), rb)
        if rc != 0:
            raise RuntimeError(f'exl3_record_to_codes -> {rc}')
        return codes, rb

    def run(self, a_bf16, weights_name):
        """The library's host reference for `a_bf16` ([rows, K] bf16 bits) on one projection, with an
        f32 destination so the pre-store values are visible: returns (f32 [rows, N], bits, cb)."""
        bits, cb, trellis, suh, svh = weights(weights_name)
        kt, nt, _ = trellis.shape
        N, K = nt * 16, kt * 16
        assert a_bf16.shape == (ROWS, K), (a_bf16.shape, (ROWS, K))
        codes, rb = self.canonical_codes(trellis, bits, N, K)
        y = np.zeros((ROWS, N), dtype=np.float32)
        c = Exl3LinearCall()
        c.a = a_bf16.ctypes.data
        c.a_dtype = RAD_BF16
        c.a_pitch = K
        c.codes = codes.ctypes.data
        c.codes_row_bytes = rb
        c.suh = suh.ctypes.data
        c.svh = svh.ctypes.data
        c.y = y.ctypes.data
        c.y_f32 = 1
        c.y_pitch = N
        c.M, c.N, c.K = ROWS, N, K
        c.bits, c.codebook = bits, cb
        wblk = np.zeros(128 * K, dtype=np.float32)
        xr = np.zeros(K, dtype=np.float32)
        col = np.zeros(128, dtype=np.float32)
        rc = self.lib.exl3dense_linear_host(ctypes.byref(c),
                                            wblk.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                                            xr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                                            col.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
        if rc != 0:
            raise RuntimeError(f'exl3dense_linear_host -> {rc} for {weights_name}')
        return y, bits, cb


def bf16_round(x):
    u = np.asarray(x, dtype=np.float32).view(np.uint32).astype(np.uint64)
    u = (u + 0x7FFF + ((u >> 16) & 1)) >> 16
    return u.astype(np.uint16)          # bf16 BITS, two bytes each: what the op's operand holds


def bf16_to_f32(bits):
    return (bits.astype(np.uint32) << 16).view(np.float32)


def rel_l2(a, b):
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    den = np.linalg.norm(b)
    return float(np.linalg.norm(a - b) / den) if den else float('nan'), \
        float(np.max(np.abs(a - b))), \
        float(np.dot(a.reshape(-1), b.reshape(-1)) / (np.linalg.norm(a) * den))


if __name__ == '__main__':
    print('diag_layer0 is a library for diag_mlp.py; run that (or -h) instead.')
    raise SystemExit(2)
