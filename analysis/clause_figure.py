"""Clauses of GG-TL on the two image tasks (descriptive figure of study A16): fig_clauses.pdf and its macros, clause_macros.json.

  GGTH_DATA=... python analysis/clause_figure.py <out_dir>          (called by image_tables.py)
Model: final run with 500 clauses and seed 2, repeated with train.py --dump (results_rev1/a16_dump/<task>_500_seed2.npz, bit-identical to the log).
Classes: the six with the most test images. Clause of a class: vote +1 for the class and highest F1 score as a detector of the class on the
validation set. Image: the first test image of the class on which this clause fires.
"""
import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
from ggth.data import load_prepared                       # noqa: E402

plt.rcParams.update({'font.size': 8, 'pdf.fonttype': 42})
K, M = 6, {}
fig, ax = plt.subplots(2, 2 * K, figsize=(6.6, 1.13))
for row, (ds, name, p) in enumerate((('k49', 'K49', 'i'), ('gtsrb', 'GTSRB', 'j'))):
    d = load_prepared(ds)
    z = np.load(os.path.join(HERE, '..', 'results_rev1', 'a16_dump', f'{ds}_500_seed2.npz'))
    (Xv, yv), (Xt, yt), D = d['val'], d['test'], d['val'][0].shape[1]
    I = np.unpackbits(z['include'], axis=1)[:, :2 * D].astype(np.int32)
    W, side = np.sign(np.where(np.abs(z['W']) > 1e-9, z['W'], 0)), int(round(D ** 0.5))
    fire = lambda X, j: (np.concatenate([X, 1 - X], 1).astype(np.int32) @ I[j].T) == I[j].sum(-1)
    cv, R = fire(Xv, slice(None)), []
    for i, k in enumerate(np.argsort(-np.bincount(yt, minlength=d['m']), kind='stable')[:K]):
        J = np.flatnonzero((W[k] > 0) & (I.sum(1) > 0))
        tp = cv[yv == k][:, J].sum(0)
        f1 = 2 * tp / (cv[:, J].sum(0) + (yv == k).sum())
        j = J[np.argmax(f1)]
        t = np.flatnonzero(yt == k)
        t = t[fire(Xt[t], j)][0]
        a, b = ax[row, 2 * i], ax[row, 2 * i + 1]
        a.imshow(Xt[t].reshape(side, side), cmap='gray', vmin=0, vmax=1, interpolation='nearest')
        m = np.full(D, 0.5)
        m[I[j, :D] > 0], m[I[j, D:] > 0] = 1.0, 0.0
        b.imshow(m.reshape(side, side), cmap='gray', vmin=0, vmax=1, interpolation='nearest')
        R.append((I[j].sum(), 100 * f1.max(), 100 * fire(Xt[yt == k], j).mean()))
        print(name, 'class', k, 'clause', j, 'literals %d, validation F1 %.0f %%, fires on %.0f %% of the class in the test set' % R[-1])
    for i, k in enumerate(('lit', 'fone', 'fire')):
        v = [r[i] for r in R]
        M[f'{p}xfig{k}min'], M[f'{p}xfig{k}max'] = f'{min(v):.0f}', f'{max(v):.0f}'
    ax[row, 0].set_ylabel(name, labelpad=2)
for a in ax.ravel():
    a.set_xticks([]), a.set_yticks([])
    for s in a.spines.values():
        s.set_linewidth(0.5)
fig.subplots_adjust(left=0.04, right=0.998, top=0.995, bottom=0.005, wspace=0.08, hspace=0.08)
fig.savefig(os.path.join(sys.argv[1], 'fig_clauses.pdf'), dpi=1200)
json.dump(M, open(os.path.join(sys.argv[1], 'clause_macros.json'), 'w'), indent=0)
