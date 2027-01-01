"""Second part of study A12, run after experiments/a10.py.

  python experiments/a12.py exact|edges [--workers 72] [--dry]

exact : SGD rule with the exact loss change in place of the gradient, same stages, budgets and seeds as sgd in A10.
edges : steps beyond every grid edge on which a selected setting of A10 lies, until the optimum is inside the grid (at most
        three steps per axis), then final runs of every setting that changed.
"""
import argparse
import sys

import a10 as A
import config as C

A.AMOUNT['exact'] = A.MODELS['exact'] = ('gg_lintern', ['--prob_rule', 'exact'], ('lam', A.LAM))
A.ALL_BUDGETS += ('exact',)
STEP = {'lr': ([1e-5, 3e-6, 1e-6], [1e-1, 3e-1, 1.0]), 'Tm': ([0.01, 0.003, 0.001], [40.0, 80.0, 160.0]),
        'lam': ([0.3, 0.1, 0.03], [1e4, 3e4, 1e5]), 's': ([], [40, 80, 160])}
STEP_KAPPA = ([0.001, 0.0003, 0.0001], [])                    # constant probability, at most 1
STEP_ETA = ([0.01, 0.003, 0.001], [30.0, 100.0, 300.0])       # gradient step of the loss-guided TM


def steps(model, ax):
    return STEP_KAPPA if (model, ax) == ('sign', 'lam') else STEP_ETA if (model, ax) == ('lgtm', 'lr') else STEP[ax]


def edge_cands(model, ds, a):
    """(A10 settings and extension settings known so far, True if complete)"""
    base, done = A.cands(model, ds, a)
    assert done, (model, ds, a)
    ax = [k for k in ('s', 'clr', 'lr', 'Tm', 'lam') if k in base[0]]
    lo, hi = {k: min(c[k] for c in base) for k in ax}, {k: max(c[k] for c in base) for k in ax}
    c = list(base)
    while True:
        b = A.pick(model, ds, a, c)
        if b is None:
            return c, False
        new = []
        for k in ax:
            down, up = steps(model, k)
            for ref, seq, side in ((lo[k], down, -1), (hi[k], up, 1)):
                tried = [v for v in seq if any(x[k] == v for x in c)]
                at = b[k] == ref if not tried else b[k] == tried[-1]
                if at and len(tried) < len(seq):
                    new.append(dict(b, **{k: seq[len(tried)]}))
        new = [x for x in new if x not in c]
        if not new:
            return c, True
        c += new


def edge_best(model, ds, n):
    c, done = edge_cands(model, ds, C.anchor(n))
    return A.pick(model, ds, C.anchor(n), c) if done else None


def edge_ready(submitted):
    J = []
    for m in A.MODELS:
        for ds in C.DS_ES:
            for a in C.ANCHORS:
                for c in edge_cands(m, ds, a)[0]:
                    p = A.path(m, 'tune', ds, a, c, 1)
                    if p not in submitted and not A.finished(p):
                        J.append((0, -A.COST[ds] * a, A.cmd(m, 'tune', ds, a, c, 1)))
            for n in A.budgets(m):
                b = edge_best(m, ds, n)
                if b is None or b == A.best(m, ds, n):
                    continue
                for s in A.SEEDS:
                    p = A.path(m, 'final', ds, n, b, s)
                    if p not in submitted and not A.finished(p):
                        J.append((1, -A.COST[ds] * n, A.cmd(m, 'final', ds, n, b, s)))
    return [j[2] for j in sorted(J, key=lambda j: j[:2])]


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('part', choices=['exact', 'edges'])
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--dry', action='store_true')
    a = ap.parse_args()
    ready = A.ready if a.part == 'exact' else edge_ready
    if a.dry:
        J = ready(set())
        print(len(J), 'runs can start now')
        for x, _ in J[:3]:
            print(' '.join(x[2:]))
        sys.exit()
    A.schedule(ready, a.workers)
