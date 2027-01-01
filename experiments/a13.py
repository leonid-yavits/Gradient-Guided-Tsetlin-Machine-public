"""Image tasks, studies A13, A14 and A16: the long-training study of A10 and A12. CPU only.
IMG_TASK=k49 (default): Kuzushiji-49, A13 and A14. IMG_TASK=gtsrb: traffic signs, A16. The comparison models are in a15.py.

  python experiments/a13.py study|edges|linear|linedges|long [--workers 72] [--dry]

study  : all 14 models with the stages, grids, budgets, seeds and epochs of A10 and A12 (exact).
edges  : steps beyond the grid edges, as in A12, after study.
linear : logistic regression and linear support vector machine with the grid of study F.
linedges : smaller C for both linear models, because the selected C is the smallest of the grid.
long   : final runs of gg_tl and cotm with 400 epochs, as in A11, stored in results_rev1/a14 (k49) or a16_400 (gtsrb).
Finished runs are skipped and interrupted runs resume from their checkpoint.
"""
import argparse
import itertools
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import a12 as A12
import config as C
import es
import rev1 as R

A = A12.A
DS = os.environ.get('IMG_TASK', 'k49')
C.DS_ES = (DS,)                                   # this study only
C.M[DS], C.O[DS], C.PCLS[DS], A.COST[DS], PART, PART400 = {
    'k49': (49, 784, 1000, 3.2, 'a13', 'a14'), 'gtsrb': (43, 1024, 800, 2.3, 'a16', 'a16_400')}[DS]
if DS == 'gtsrb':
    A.ALL_BUDGETS += ('cotm_gg', 'lgtm')              # all six budgets in A16, two of them in A13
A.PACK = os.path.join(C.ROOT, 'results_rev1', PART + '_logs')
A.path = lambda model, phase, ds, n, c, seed: R.rfile(PART, model, phase, ds, n, c, seed)
LIN = os.path.join(C.ROOT, 'results_rev1', 'linear')


def fit(job):
    """One linear model: validation metrics, and test metrics for the final seeds only."""
    import numpy as np
    import linear_baselines as L
    model, Cv, cw, seed, part = job                # part: file for the result of a tuning run, None for a final run
    d, t0 = L.load_prepared(DS), time.time()
    clf = L.make(model, Cv, cw, seed).fit(d['train'][0].astype(np.float32), d['train'][1])
    r = dict(C=Cv, class_weight=cw, val=L.evaluate(clf, d['val'][0].astype(np.float32), d['val'][1]), sec=time.time() - t0)
    r['n_iter'] = int(np.max(clf.n_iter_))
    if part is None:
        r.update(seed=seed, test=L.evaluate(clf, d['test'][0].astype(np.float32), d['test'][1]))
    else:
        json.dump(r, open(part + '.tmp', 'w'))
        os.replace(part + '.tmp', part)
    return r


def linear(workers):
    import linear_baselines as L
    os.makedirs(LIN, exist_ok=True)
    models = [m for m in ('logreg', 'linsvm') if not os.path.exists(f'{LIN}/{m}_{DS}.json')]
    with ProcessPoolExecutor(workers) as ex:
        T = {}
        for m, (Cv, cw) in itertools.product(models, L.GRID):
            part = f'{LIN}/{m}_{DS}_C{Cv}_{cw}.part'
            T[m, Cv, cw] = (part, None if os.path.exists(part) else ex.submit(fit, (m, Cv, cw, 1, part)))
        for m in models:
            tune = []
            for Cv, cw in L.GRID:
                part, f = T[m, Cv, cw]
                if f is not None:
                    f.result()
                    print('done', os.path.basename(part), flush=True)
                tune.append(json.load(open(part)))
            b = max(tune, key=lambda r: r['val']['f1'])
            final = list(ex.map(fit, [(m, b['C'], b['class_weight'], s, None) for s in C.SEEDS]))
            json.dump(dict(model=m, ds=DS, tune=tune, best=dict(C=b['C'], class_weight=b['class_weight']), final=final, done=True),
                      open(f'{LIN}/{m}_{DS}.json', 'w'), indent=1)
            for Cv, cw in L.GRID:
                os.remove(T[m, Cv, cw][0])
            print('done', m, flush=True)
    print('LINEAR_DONE', flush=True)


def linear_edges(workers):
    """Smaller C for both linear models. The better one by validation macro F1 is evaluated on the test set if it beats the grid."""
    P, cw = (1e-3, 1e-4, 1e-5), (None, 'balanced')
    J = [(m, Cv, w, 1, f'{LIN}/{m}_{DS}_C{Cv}_{w}.edge') for m in ('linsvm', 'logreg') for Cv in P for w in cw]
    res = {}
    with ProcessPoolExecutor(workers) as ex:
        for j, r in zip(J, ex.map(fit, J)):
            res.setdefault(j[0], dict(tune=[]))['tune'].append(r)
            print('done', j[:3], flush=True)
        for m, r in res.items():
            b, g = max(r['tune'], key=lambda t: t['val']['f1']), json.load(open(f'{LIN}/{m}_{DS}.json'))
            r['changed'] = b['val']['f1'] > max(t['val']['f1'] for t in g['tune'])
            if r['changed']:
                r['best'] = dict(C=b['C'], class_weight=b['class_weight'])
                r['final'] = list(ex.map(fit, [(m, b['C'], b['class_weight'], s, None) for s in C.SEEDS]))
    json.dump(res, open(f'{LIN}/edges_{DS}.json', 'w'), indent=1)
    for j in J:
        os.remove(j[4])
    print('LINEDGES_DONE', flush=True)


def long_jobs():
    """Final runs of gg_tl and cotm with 400 epochs at the settings of the study."""
    J = []
    for m, n, s in itertools.product(('gg_tl', 'cotm'), C.BUDGETS, A.SEEDS):
        x, src = A.cmd(m, 'final', DS, n, A.best(m, DS, n), s)
        out = A.path(m, 'final', DS, n, A.best(m, DS, n), s).replace(os.sep + PART + os.sep, os.sep + PART400 + os.sep)
        x[x.index('--epochs') + 1] = '400'
        x[x.index('--out') + 1] = os.path.relpath(out, C.ROOT)
        if not es.finished(out):
            J.append((-n, m, s, (x, out)))
    return [j[3] for j in sorted(J, key=lambda j: j[:3])]


def long(workers):
    J, bad, t0 = long_jobs(), 0, time.time()
    print(len(J), 'runs', flush=True)
    with ThreadPoolExecutor(workers) as ex:
        for out, rc in ex.map(A.one, J):
            bad += rc != 0
            print(f'{time.time() - t0:.0f}s', 'done' if rc == 0 else f'FAILED ({rc})', os.path.relpath(out, C.ROOT), flush=True)
    print('LONG_DONE' if not bad else 'STOPPED_WITH_FAILURES', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('part', choices=['study', 'edges', 'linear', 'linedges', 'long'])
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--dry', action='store_true')
    a = ap.parse_args()
    if a.part == 'linear':
        linear(a.workers)
        sys.exit()
    if a.part == 'linedges':
        linear_edges(a.workers)
        sys.exit()
    if a.part == 'long':
        if a.dry:
            J = long_jobs()
            print(len(J), 'runs', ' '.join(J[0][0][2:]))
        else:
            long(a.workers)
        sys.exit()
    ready = A.ready if a.part == 'study' else A12.edge_ready
    if a.dry:
        J = ready(set())
        print(len(J), 'runs can start now')
        for x, _ in J[:2] + J[-2:]:
            print(' '.join(x[2:]))
        sys.exit()
    A.schedule(ready, a.workers)
