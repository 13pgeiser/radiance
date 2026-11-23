#!/usr/bin/env python3
"""vembclass.py CKPT COUNTS OUT [--widths 2,3,4,5] (--extra-bpw X | --mean M) [--params P]: a vocabulary-weighted
embedding's width classes, in vhead.py's class-file format (data/vhead/README.md), for vembed.py.

  c_v   each id's count as an INPUT token: COUNTS is a .npy of n_vocab counts, or a corpus (.jsonl, one document a line
        with its token "ids") counted here
  E_v   its embedding row's energy |e_v|^2

An embedding row's error reaches the model each time its token is read, so a row at width B costs about c_v E_v 4^-B (a
trellis row keeps a fraction ~4^-B of its energy as error; measured on Qwen3.8-27B at 2..5 bits: 0.070, 0.018, 0.0048,
0.0013). Each half of the vocabulary (a TP2 rank's share) is sorted by c_v E_v and cut into 256-row runs; the k-th run of
both halves takes one width, the one minimising S 4^-B + lambda B over WIDTHS, lambda bisected to the mean width (or to
the bits EXTRA_BPW buys over all rows at the narrowest width: P text-plane parameters, default the checkpoint's), so the
halves hold the same rows of each class (vembed.py's and vhead.py's rule).

On Qwen3.8-27B Nano (2-bit embedding) the quant challenge entry's file spends +0.007 bpw on widths 2,3,4,5 (mean 2.15
bits), where all rows at 3 bits would take +0.047 bpw."""
import argparse, json, os, struct

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('ckpt'); ap.add_argument('counts'); ap.add_argument('out')
ap.add_argument('--widths', default='2,3,4,5')
g = ap.add_mutually_exclusive_group(required=True)
g.add_argument('--extra-bpw', type=float)
g.add_argument('--mean', type=float)
ap.add_argument('--params', type=float, help='text-plane parameters, the bpw denominator (default: counted from CKPT)')
ap.add_argument('--run', type=int, default=256)
a = ap.parse_args()
widths = [int(w) for w in a.widths.split(',')]
assert len(widths) == 4 and widths == sorted(widths) and len(set(widths)) == 4, 'four distinct widths, ascending'

idx = json.load(open(os.path.join(a.ckpt, 'model.safetensors.index.json')))
EMB = next((n for n in ('model.language_model.embed_tokens.weight', 'model.embed_tokens.weight') if n in idx['weight_map']), None)
assert EMB, 'no embedding in the checkpoint'


def header(path):
    with open(path, 'rb') as f:
        n = struct.unpack('<Q', f.read(8))[0]
        return json.loads(f.read(n)), 8 + n


hdr, base = header(os.path.join(a.ckpt, idx['weight_map'][EMB]))
m = hdr[EMB]
assert m['dtype'] == 'BF16', m['dtype']
V, D = m['shape']
o0, o1 = m['data_offsets']
W = np.memmap(os.path.join(a.ckpt, idx['weight_map'][EMB]), dtype=np.uint16, mode='r', offset=base + o0, shape=(V, D))
E = np.empty(V, dtype=np.float64)
for r0 in range(0, V, 8192):
    w = (np.asarray(W[r0:r0 + 8192]).astype(np.uint32) << 16).view(np.float32).astype(np.float64)
    E[r0:r0 + 8192] = (w * w).sum(1)

if a.counts.endswith('.npy'):
    C = np.load(a.counts).astype(np.float64)
else:
    C = np.zeros(V, dtype=np.float64)
    for line in open(a.counts):
        ids = np.asarray(json.loads(line)['ids'], dtype=np.int64)
        ids = ids[(ids >= 0) & (ids < V)]
        C += np.bincount(ids, minlength=V)[:V]
assert C.size == V, (C.size, V)
print(f'vembclass: {V} x {D}; {C.sum():.0f} tokens counted, 90% on {int((np.cumsum(np.sort(C)[::-1]) < 0.9 * C.sum()).sum()) + 1} ids', flush=True)

if a.mean is not None:
    target = a.mean
else:
    P = a.params
    if not P:                                    # every tensor of the checkpoint (the text plane where it is all text)
        P = 0
        for shard in set(idx['weight_map'].values()):
            h, _ = header(os.path.join(a.ckpt, shard))
            P += sum(int(np.prod(v['shape'])) for k, v in h.items() if k != '__metadata__')
    target = widths[0] + a.extra_bpw * P / (V * D)

half = V // 2
R = a.run
assert half % R == 0, f'a half of {half} rows is not whole {R}-row runs'
imp = C * E
order = [np.argsort(-imp[:half], kind='stable'), half + np.argsort(-imp[half:], kind='stable')]
nr = half // R
S = np.array([[imp[order[h][j * R:(j + 1) * R]].sum() for j in range(nr)] for h in range(2)]).sum(0)   # paired runs
Wd = np.array(widths, dtype=np.float64)


def pick(lam):
    return np.argmin(S[:, None] * np.exp2(-2 * Wd)[None, :] + lam * Wd[None, :], 1)


lo, hi = 0.0, float(S.max()) + 1.0
for _ in range(200):
    lam = (lo + hi) / 2
    if Wd[pick(lam)].mean() > target:
        lo = lam
    else:
        hi = lam
ci = pick(hi)                                    # at or under the target
cls = np.zeros(V, dtype=np.uint8)
for h in range(2):
    for j in range(nr):
        cls[order[h][j * R:(j + 1) * R]] = ci[j]
mean = Wd[cls].mean()
cnt = {widths[i]: int((cls == i).sum()) for i in range(4)}
pred = float((S * np.exp2(-2 * Wd[ci])).sum() / (S.sum() * 2.0 ** (-2 * widths[0])))
print(f'vembclass: mean {mean:.4f} b (target {target:.4f}), ' + ' '.join(f'k{w}:{c}' for w, c in cnt.items())
      + f'; predicted count-weighted error x{pred:.3f} of all rows at {widths[0]} b', flush=True)

packed = np.zeros((V + 3) // 4, dtype=np.uint8)
for j in range(4):
    sel = cls[j::4]
    packed[:sel.size] |= (sel & 3) << (2 * j)
with open(a.out, 'wb') as f:
    f.write(f'radiance-vhead-1 n_vocab={V} widths={a.widths}\n'.encode())
    f.write(packed.tobytes())
print(f'vembclass: wrote {a.out}', flush=True)
