#!/usr/bin/env python3
"""diag_op_vs_native.py -- is exl3_dense wrong on REAL activations, or is the architecture feeding
it something else? (offline; the only GPU use is the tiny native operator call)

Build the two libraries first:  ./build_diag_libs.sh
Then:                          EXL3DENSE_DIAG_DUMP=/tmp/rad_states14.bin ./diag_op_vs_native.py

(1) THE DECISIVE TEST. Run the library's host reference and exllamav3's own `exl3_gemv` on the SAME
    real activation rows (the engine's tag-4 tap) with the same real weights
    (`models/base-exl3`), for mlp.gate_proj, mlp.up_proj (N=17408, K=5120, k3) and
    linear_attn.in_proj_qkv (N=10240, K=5120, k5). Both sides see identical inputs, so this
    separates "the op is wrong" from "the architecture feeds it the wrong thing".

(2) THE TAP MAP. Which engine tap is which harness state, and where the first divergence is.

(3) WHAT THE ENGINE FED THE MLP. tag 4 is the *layer input* norm, not the MLP's input (the MLP's is
    post_attention_layernorm(GDN state)); the candidate reconstructions from the available taps are
    tried against the engine's fused gate|up dump (tag 3).

(4) in_proj_qkv's reference output norm, and the taps that would close the question.
"""
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exl3_oracle_diag as D  # noqa: E402

R = D.ROWS
P = 'model.language_model.layers.0.'
CKPT = D.CKPT


def cos(a, b):
    a = a.reshape(-1).astype(np.float64)
    b = b.reshape(-1).astype(np.float64)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def rel(a, b):
    a = a.reshape(-1).astype(np.float64)
    b = b.reshape(-1).astype(np.float64)
    den = np.linalg.norm(b)
    return (float(np.linalg.norm(a - b) / den) if den else float('nan'),
            float(np.max(np.abs(a - b))))


def native(name, a_bf16):
    """exllamav3's operator on the same trellis/scales and the same activation (as f16, exact for
    these bf16 values)."""
    import torch
    sys.path.insert(0, '/home/orca/exllamav3-kolibri')
    from exllamav3.ext import exllamav3_ext as ext

    bits, cb, trellis, suh, svh = D.weights(name)
    kt, nt, _ = trellis.shape
    N, K = nt * 16, kt * 16
    a = torch.from_numpy(np.ascontiguousarray(D.bf16_to_f32(a_bf16), dtype=np.float16)).cuda()
    rec = torch.from_numpy(np.ascontiguousarray(trellis, dtype='<i2')).cuda()
    st = torch.from_numpy(np.ascontiguousarray(suh, dtype='<f2')).cuda()
    vt = torch.from_numpy(np.ascontiguousarray(svh, dtype='<f2')).cuda()
    out = {}
    for label, dt in (('native32', torch.float32), ('native16', torch.float16)):
        c = torch.empty((a.shape[0], N), dtype=dt, device='cuda')
        ext.exl3_gemv(a, rec, c, st, torch.empty_like(a), vt, False, cb == 2)
        torch.cuda.synchronize()
        out[label] = c.float().cpu().numpy()
    return out, N


def norm_t(x):
    return D.bf16_to_f32(D.bf16_round(x))


def rmsnorm(x, w, eps=1e-6):
    x = np.asarray(x, dtype=np.float32)
    return norm_t(x * (1.0 / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + np.float32(eps))) * w)


def main():
    dumps = D.load_first(D.DUMP, {0, 1, 2, 3, 4})
    x = dumps[4][:R]                     # the engine's normed LAYER input
    x_bf16 = D.bf16_round(x)
    lib = D.Library()

    print('=== (1) the op vs exllamav3 on the same REAL activation rows (tag 4) ===')
    for proj, short in ((P + 'mlp.gate_proj', 'gate_proj'),
                        (P + 'mlp.up_proj', 'up_proj'),
                        (P + 'linear_attn.in_proj_qkv', 'in_proj_qkv')):
        y_f32, bits, cb = lib.run(x_bf16, proj)
        ours = norm_t(y_f32)                     # the op's bf16 store
        nat, N = native(proj, x_bf16)
        r32, m32 = rel(ours, nat['native32'])
        r16, m16 = rel(ours, nat['native16'])
        floor, _ = rel(norm_t(nat['native32']), nat['native32'])
        print(f'  {short:12s} N={N:5d} K=5120 k{bits}: ours_vs_native32={r32:.3e} (max {m32:.3e}) '
              f'ours_vs_native16={r16:.3e} (max {m16:.3e})  bf16-store floor={floor:.3e}')

    print('\n=== (2) the tap map (engine vs the harness\'s per-block states) ===')
    z = np.load(os.environ.get('EXL3_DIAG_HARNESS', '/tmp/harness_states14.npz'))
    h = {}
    for k in z.files:
        a = z[k]
        if a.size % 5120:
            continue                      # a non-state plane (positions, ids, ...)
        h[k] = a.reshape(-1, 5120)[:R]
    taps = {'tag0': dumps[0][:R], 'tag1': dumps[1][:R], 'tag2': dumps[2][:R], 'tag4': dumps[4][:R],
            'tag0+tag2': dumps[0][:R] + dumps[2][:R]}
    for want in ('embed', 'norm0', 'attn0', 'block0', 'mlp0'):
        if want not in h:
            continue
        best = sorted(((cos(t, h[want]), n) for n, t in taps.items()), reverse=True)[:2]
        r, m = rel(taps[best[0][1]], h[want])
        print(f'  harness {want:6s} (||{np.linalg.norm(h[want]):8.3f}||): best tap {best[0][1]:9s} '
              f'cos={best[0][0]:.6f} rel_l2={r:.3e} max_abs={m:.3e}')

    print('\n=== (3) what the engine fed the gate|up (tag 3) ===')
    state = dumps[0][:R] + dumps[2][:R]
    w_post = D.load_tensor(P + 'post_attention_layernorm.weight').astype(np.float32).reshape(-1)
    w_in = D.load_tensor(P + 'input_layernorm.weight').astype(np.float32).reshape(-1)
    h_state = h['block0'] - h['mlp0'] if 'block0' in h and 'mlp0' in h else None
    cands = {
        'post_norm(tag0+tag2)': rmsnorm(state, w_post),
        'post_norm(tag2)': rmsnorm(dumps[2][:R], w_post),
        'post_norm(tag0)': rmsnorm(dumps[0][:R], w_post),
        'input_norm(tag0+tag2)': rmsnorm(state, w_in),
        'tag0+tag2 raw': state,
        'tag4 (the layer norm)': x,
    }
    if h_state is not None:
        cands["post_norm(harness state)"] = rmsnorm(h_state, w_post)
        print(f'  state: engine (tag0+tag2) ||{np.linalg.norm(state):.3f}|| vs harness '
              f'(block0-mlp0) ||{np.linalg.norm(h_state):.3f}||: rel_l2={rel(state, h_state)[0]:.3e} '
              f'cos={cos(state, h_state):.8f}')
    eng_gate = dumps[3][:R, :17408]
    print(f'  engine gate half: ||{np.linalg.norm(eng_gate):.3f}||')
    for name, inp in cands.items():
        g = norm_t(lib.run(D.bf16_round(inp), P + 'mlp.gate_proj')[0])
        print(f'  {name:26s} ||gate||={np.linalg.norm(g):8.3f} cos={cos(g, eng_gate): .6f} '
              f'rel_l2={rel(g, eng_gate)[0]:.3e}')

    print('\n=== (4) in_proj_qkv: the reference output on the same rows ===')
    q, bits, cb = lib.run(x_bf16, P + 'linear_attn.in_proj_qkv')
    q = norm_t(q)
    print(f'  N=10240 K=5120 k{bits}: ||ours(8 rows)||={np.linalg.norm(q):.4f} '
          f'mean={q.mean():.6f} min={q.min():.4f} max={q.max():.4f}')
    print('  to check the GDN end of the wire, dump: (i) the fused gdn_in buffer (the in_proj_qkv '
          'output) and (ii) the MLP input (the post-attention norm). Then (i) is checked directly '
          'against this run on tag 4, and (ii) against the gate|up of tag 3.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
