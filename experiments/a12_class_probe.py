"""Exploratory check of study A12: the CoTM with the update of all classes against the sampled negative class for a growing
number of classes. Subsets of 20NG with the first m classes, 200 clauses, seed 1, 30 epochs, validation macro F1 only.
With m = 2, both updates have one negative class and the factor 1 / (m - 1) is 1.

  python experiments/a12_class_probe.py <work_dir>
"""
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
W = os.path.abspath(sys.argv[1])
P = np.load(os.path.join(os.environ['GGTH_DATA'], 'news20', 'prepared.npz'))
for m in (2, 3, 5, 10, 20):
    d = os.path.join(W, f'ng{m}')
    os.makedirs(d, exist_ok=True)
    out = {}
    for a, b in (('Btr', 'ytr'), ('Bva', 'yva'), ('Bte', 'yte')):
        k = P[b] < m
        out[a], out[b] = P[a][k], P[b][k]
    np.savez(os.path.join(d, 'prepared.npz'), **out)
    json.dump({'leaves': [str(i) for i in range(m)]}, open(os.path.join(d, 'meta.json'), 'w'))
J = [(m, neg, s, t) for m in (2, 3, 5, 10, 20) for neg in ('uniform', 'all') for s in (1.5, 2, 5) for t in (0.1, 1.0, 5.0, 20.0)]


def one(j):
    m, neg, s, t = j
    o = os.path.join(W, f'{m}_{neg}_{s}_{t}.json')
    subprocess.run([sys.executable, os.path.join(ROOT, 'train.py'), '--fast', '--no_test', '--data', W, '--dataset', f'ng{m}', '--readout', 'cotm',
                    '--neg', neg, '--T', str(200 * t), '--clauses', '200', '--s', str(s), '--P', '700', '--epochs', '30', '--seed', '1', '--out', o],
                   check=True, stdout=subprocess.DEVNULL)
    return 100 * max(e['val_f1'] for e in json.load(open(o))['epochs'])


with ThreadPoolExecutor(24) as ex:
    V = dict(zip(J, ex.map(one, J)))
for m in (2, 3, 5, 10, 20):
    b = {neg: max((V[j], j[2:]) for j in J if j[:2] == (m, neg)) for neg in ('uniform', 'all')}
    print(f'm = {m:2d}: one sampled negative class {b["uniform"][0]:.1f} (s, T/n = {b["uniform"][1]}), all classes {b["all"][0]:.1f} {b["all"][1]}')
