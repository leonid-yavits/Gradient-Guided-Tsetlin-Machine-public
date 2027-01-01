"""Checks of the gradient-trained clause layer (ggth/gradclause.py, study A17).

  python tests/check_gradclause.py

1. The C activation functions against NumPy. 2. The gradient of every learner against a plain implementation with loops, and for
log and nlaf against finite differences of the continuous conjunction. 3. Three training steps of the C kernel against NumPy.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from ggth.fast import Split, _load, _p                    # noqa: E402
from ggth.gradclause import ALPHA, CAP, GradClauseBank, activation      # noqa: E402
from ggth.tm import Adam                                 # noqa: E402

rng = np.random.default_rng(0)
B, o, n = 16, 37, 23
X = (rng.random((B, o)) < 0.3).astype(np.uint8)
dc = rng.standard_normal((B, n)).astype(np.float32)
V = np.concatenate([1.0 - X, X], 1)
rel = lambda a, b: np.abs(a - b).max() / np.abs(b).max()
w = np.linspace(0, 0.999, 4001, dtype=np.float32)
for kind in ('log', 'nlaf'):
    h, dh = np.empty_like(w), np.empty_like(w)
    _load().gc_act(_p(w), _p(h), _p(dh), w.size, int(kind == 'nlaf'), ALPHA)
    H, DH = activation(w.astype(np.float64), kind)
    e = [np.max(np.abs(a - b) / (np.abs(b) + 1e-6)) for a, b in ((h, H), (dh, DH))]
    print(kind, 'activation, largest relative error', e)
    assert max(e) < 1e-3
for kind in ('log', 'nlaf', 'ste'):
    bank = GradClauseBank(n, o, rng, kind=kind)
    if kind == 'ste':                                     # short clauses, so that all cases occur
        bank.w = np.where(rng.random(bank.w.shape) < 0.04, 0.7, 0.2).astype(np.float32); bank._mask()
    c = bank.evaluate_split(Split(X), np.arange(B))
    M = (bank.w > 0.5).astype(float)
    viol = V @ M.T
    assert np.array_equal(c, (viol == 0).astype(np.float32)) and np.array_equal(bank.len, M.sum(1).astype(int))
    g = bank.gradient(X, c, dc)
    if kind == 'ste':
        ref = np.zeros_like(g, np.float64)
        for b in range(B):
            for j in range(n):
                for i in np.flatnonzero(V[b]):            # derivative of prod_i (1 - M_i V_i) with respect to M_i
                    ref[j, i] -= dc[b, j] * (viol[b, j] - M[j, i] == 0)
        print('ste: firing pairs', int((viol == 0).sum()), 'pairs with one false included literal', int((viol == 1).sum()), 'error', rel(g, ref))
        assert rel(g, ref) < 1e-6
        continue
    W = bank.w.astype(np.float64)
    soft = lambda W: 1.0 / (1.0 + V @ activation(W, kind)[0].T)
    num = np.zeros_like(W)
    for j in range(0, n, 5):
        for i in range(2 * o):
            d = np.zeros_like(W); d[j, i] = 1e-6
            num[j, i] = ((soft(W + d) - soft(W - d))[:, j] * dc[:, j]).sum() / 2e-6
    e = rel(g[::5], num[::5])
    print(kind, 'gradient against finite differences', e)
    assert e < 1e-3
for kind in ('log', 'nlaf', 'ste'):                       # C kernel, with a last block of literals that is not full
    a, b = (GradClauseBank(n, o, np.random.default_rng(5), kind=kind, lr=0.03) for _ in range(2))
    if kind == 'ste':
        a.w *= 0.9; a.w[:, ::9] += 0.2; b.w[:] = a.w; a._mask(); b._mask()
    sp, opt = Split(np.concatenate([X, X])), Adam([b.w], lr=0.03)
    for t in range(3):
        idx = rng.permutation(2 * B)[:B - 3]
        d = rng.standard_normal((B - 3, n)).astype(np.float32)
        a.step(sp, idx, d)
        opt.step([b.gradient(sp.X[idx], None, d)])
        np.clip(b.w, 0, CAP if kind == 'log' else 1.0, out=b.w); b._mask()
    e = np.abs(a.w - b.w).max()
    print(kind, 'three steps, largest difference of a latent weight', e, 'literals', a.mean_literals())
    assert e < 1e-3 and np.array_equal(a.len, b.len)
print('OK')
