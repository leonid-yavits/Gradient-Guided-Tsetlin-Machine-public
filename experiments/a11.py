"""Convergence check, study A11: final runs of gg_tl and cotm of A10 with 400 epochs.

  python experiments/a11.py [--workers 72] [--dry]
"""
import argparse
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(__file__))
import a10 as A
import config as C
import es

EPOCHS, MODELS = 400, ('gg_tl', 'cotm')


def path(model, ds, n, seed):
    return A.path(model, 'final', ds, n, A.best(model, ds, n), seed).replace(os.sep + 'a10' + os.sep, os.sep + 'a11' + os.sep)


def jobs():
    J = []
    for m in MODELS:
        for ds in C.DS_ES:
            for n in C.BUDGETS:
                for s in A.SEEDS:
                    x, _ = A.cmd(m, 'final', ds, n, A.best(m, ds, n), s)
                    out = path(m, ds, n, s)
                    x[x.index('--epochs') + 1] = str(EPOCHS)
                    x[x.index('--out') + 1] = os.path.relpath(out, C.ROOT)
                    if not es.finished(out):
                        J.append((-A.COST[ds] * n, (x, out)))
    return [j[1] for j in sorted(J, key=lambda j: j[0])]


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--dry', action='store_true')
    a = ap.parse_args()
    J, bad, t0 = jobs(), 0, time.time()
    print(len(J), 'runs', flush=True)
    if a.dry:
        print(' '.join(J[0][0][2:]))
        sys.exit()
    with ThreadPoolExecutor(a.workers) as ex:
        for out, rc in ex.map(A.one, J):
            bad += rc != 0
            print(f'{time.time() - t0:.0f}s', 'done' if rc == 0 else f'FAILED ({rc})', os.path.relpath(out, C.ROOT), flush=True)
    print('ALL_DONE' if not bad else 'STOPPED_WITH_FAILURES', flush=True)
