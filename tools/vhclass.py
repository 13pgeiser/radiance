#!/usr/bin/env python3
"""vhclass.py CKPT GOLDEN GRAM OUT [--widths 4,5,6,7] [--mean 5.0]: a vocabulary-weighted head's width classes for any
model, in vhead.py's class-file format (data/vhead/README.md), for a model without a measured one.

  p_v   each id's mean probability over GOLDEN's rows (top.bin: [rows, 512] {int32 id, float32 log p})
  E_v   its lm_head row's output energy w_v H w_v^T under GRAM, the head's input Gram (RADGRAM2; a rotated
        domain's Gram is met by rotating the rows the same way)
The KL a head row costs is second order in its logit error and weighted by its token's probability, and a trellis
row's error at B bits is ~ E_v 2^-2B, so a run of rows at width B costs S 2^-2B with S = sum p_v E_v. Each half of
the vocabulary (a TP2 rank's share) is sorted by p_v E_v and cut into 256-row runs; the k-th run of both halves takes
one width, the one minimising S 2^-2B + lambda B over WIDTHS, lambda bisected to the mean width, so the halves hold
the same rows of each class (vhead.py's rule)."""
import argparse, json, os, struct, sys

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('ckpt'); ap.add_argument('golden'); ap.add_argument('gram'); ap.add_argument('out')
ap.add_argument('--widths', default='4,5,6,7')
ap.add_argument('--mean', type=float, default=5.0)
ap.add_argument('--run', type=int, default=256)
ap.add_argument('--chunk', type=int, default=65536, help='golden rows a read')
ap.add_argument('--compare', help='a class file to report agreement with')
a = ap.parse_args()
widths = [int(w) for w in a.widths.split(',')]
assert len(widths) == 4 and widths == sorted(widths), 'four widths, ascending'

# the head
idx = json.load(open(os.path.join(a.ckpt, 'model.safetensors.index.json')))
HEAD = next((n for n in ('lm_head.weight', 'model.language_model.embed_tokens.weight', 'model.embed_tokens.weight')
             if n in idx['weight_map']), None)          # a tied head's rows are the embedding's
assert HEAD, 'no lm_head.weight or embedding in the checkpoint'
shard = os.path.join(a.ckpt, idx['weight_map'][HEAD])
with open(shard, 'rb') as f:
    n = struct.unpack('<Q', f.read(8))[0]
    hdr = json.loads(f.read(n))
m = hdr[HEAD]
assert m['dtype'] == 'BF16', m['dtype']
V, D = m['shape']
o0, o1 = m['data_offsets']
W = np.memmap(shard, dtype=np.uint16, mode='r', offset=8 + n + o0, shape=(V, D))
print(f'vhclass: lm_head {V} x {D}', flush=True)

# the Gram: "RADGRAM2", k, rank, rows, domain, pad, then k*k f32
with open(a.gram, 'rb') as f:
    h = f.read(32)
    assert h[:8] == b'RADGRAM2', 'not a RADGRAM2 file'
    k, _rank = struct.unpack('<II', h[8:16])
    dom = struct.unpack('<I', h[24:28])[0]
    H = np.fromfile(f, dtype=np.float32, count=k * k).reshape(k, k).astype(np.float64)
assert k == D, (k, D)
H = (H + H.T) / 2


def fwht(x, n):                                  # unnormalised Hadamard over each n of the last axis (libquant's order)
    sh = x.shape
    x = x.reshape(-1, n).copy()
    h_ = 1
    while h_ < n:
        x = x.reshape(-1, n // (2 * h_), 2, h_)
        a0, a1 = x[:, :, 0, :].copy(), x[:, :, 1, :].copy()
        x[:, :, 0, :], x[:, :, 1, :] = a0 + a1, a0 - a1
        x = x.reshape(-1, n)
        h_ *= 2
    return x.reshape(sh)


E = np.empty(V, dtype=np.float64)
step = 8192
for r0 in range(0, V, step):
    w = (W[r0:r0 + step].astype(np.uint32) << 16).view(np.float32).astype(np.float64)
    if dom:
        w = fwht(w, dom) / dom                   # the Gram's domain: x rotated by F, so w F^-1 = w F / n
    E[r0:r0 + step] = np.einsum('ij,ij->i', w @ H, w)
print(f'vhclass: row energies {E.min():.3g} .. {E.max():.3g} (median {np.median(E):.3g}), Gram domain {dom}', flush=True)

# token probabilities
top = os.path.join(a.golden, 'top.bin')
rows = os.path.getsize(top) // (512 * 8)
T = np.memmap(top, dtype=np.int32, mode='r', shape=(rows, 512, 2))
P = np.zeros(V, dtype=np.float64)
for r0 in range(0, rows, a.chunk):
    blk = np.asarray(T[r0:r0 + a.chunk])
    ids = blk[:, :, 0].reshape(-1)
    pr = np.exp(blk[:, :, 1].reshape(-1).view(np.float32).astype(np.float64))
    ok = (ids >= 0) & (ids < V)
    P += np.bincount(ids[ok], weights=pr[ok], minlength=V)[:V]
P /= rows
print(f'vhclass: {rows} golden rows; probability mass covered {P.sum():.4f}; 90% on {int((np.cumsum(np.sort(P)[::-1]) < 0.9 * P.sum()).sum()) + 1} ids', flush=True)

# runs and widths
half = V // 2
R = a.run
assert half % R == 0, f'a half of {half} rows is not whole {R}-row runs'
imp = P * E
order = [np.argsort(-imp[:half], kind='stable'), half + np.argsort(-imp[half:], kind='stable')]
nr = half // R
S = np.array([[imp[order[h][j * R:(j + 1) * R]].sum() for j in range(nr)] for h in range(2)]).sum(0)   # paired runs
Wd = np.array(widths, dtype=np.float64)


def pick(lam):
    c = S[:, None] * np.exp2(-2 * Wd)[None, :] + lam * Wd[None, :]
    return np.argmin(c, 1)


lo, hi = 0.0, float(S.max()) + 1.0
for _ in range(200):
    lam = (lo + hi) / 2
    if Wd[pick(lam)].mean() > a.mean:
        lo = lam
    else:
        hi = lam
ci = pick(hi)                                    # at or under the mean
cls = np.zeros(V, dtype=np.uint8)
for h in range(2):
    for j in range(nr):
        cls[order[h][j * R:(j + 1) * R]] = ci[j]
mean = Wd[cls].mean()
cnt = {widths[i]: int((cls == i).sum()) for i in range(4)}
pred = float((S * np.exp2(-2 * Wd[ci])).sum())
print(f'vhclass: mean {mean:.3f} b, ' + ' '.join(f'k{w}:{c}' for w, c in cnt.items()) + f'; predicted head cost {pred:.4g}', flush=True)

packed = np.zeros((V + 3) // 4, dtype=np.uint8)
for j in range(4):
    sel = cls[j::4]
    packed[:sel.size] |= (sel & 3) << (2 * j)
with open(a.out, 'wb') as f:
    f.write(f'radiance-vhead-1 n_vocab={V} widths={a.widths}\n'.encode())
    f.write(packed.tobytes())
print(f'vhclass: wrote {a.out}', flush=True)

if a.compare:
    with open(a.compare, 'rb') as f:
        hd = f.readline().decode().split()
        kv = dict(t.split('=', 1) for t in hd[1:])
        pk = np.frombuffer(f.read(), dtype=np.uint8)
    w2 = [int(x) for x in kv['widths'].split(',')]
    c2 = np.stack([(pk >> (2 * j)) & 3 for j in range(4)], 1).reshape(-1)[:V]
    b1, b2 = Wd[cls], np.array(w2, dtype=np.float64)[c2]
    pm = P / P.sum()
    print(f'vhclass: vs {a.compare}: same width on {100 * (b1 == b2).mean():.1f}% of ids, '
          f'{100 * pm[b1 == b2].sum():.1f}% of the probability; its mean {b2.mean():.3f} b; '
          f'predicted cost of its classes {float((imp * np.exp2(-2 * b2)).sum()):.4g} vs ours {float((imp * np.exp2(-2 * b1)).sum()):.4g}')
