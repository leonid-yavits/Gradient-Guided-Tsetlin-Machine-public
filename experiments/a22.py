"""Study A22: checks of the CoTM with separate draws (cotm_sep, A21). CPU only, one core per run.

  [IMG_TASK=k49|gtsrb] python experiments/a22.py study|long|edges|time [--workers 48] [--dry]
  python experiments/a22.py batch1 [--workers 9] [--dry]

study  : cotm_sep_fns, cotm_sep with focused sampling of the negative class. 48 settings at 200 and 1000 clauses with seed 1, final runs at
         all six budgets with seeds 2 to 8.
edges  : steps beyond the grid edges for cotm_sep, cotm_sep_fns and cotm_cotype, as in A12, after study.
long   : final runs of cotm_sep with 400 epochs at the settings of A21, as in A11 and A14.
batch1 : cotm_sep with a mini-batch of one sample at 200 clauses, early stopping, at the settings of the same check of the earlier CoTM.
time   : final runs of cotm, cotm_sep and cotm_gg with seed 2 at 200 and 1000 clauses again, side by side, for the time per epoch.
Raw logs: results_rev1/a22, a22_k49 and a22_gtsrb. Packed logs: the same names with _logs. Finished runs are skipped, interrupted runs resume.
"""
import argparse
import itertools
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import a21 as A21                                         # noqa: E402  (first, sets the task)
import a17                                                # noqa: E402

A, C, es, R, TASK = A21.A, A21.C, A21.es, A21.R, A21.TASK
PART = 'a22_' + TASK if TASK else 'a22'
A.FREE['cotm_sep_fns'] = A.MODELS['cotm_sep_fns'] = ('cotm', ['--fb', 'cotm_sep', '--neg', 'focused'], ('Tm', A.TM))
A.ALL_BUDGETS += ('cotm_sep', 'cotm_sep_fns')
_path = A.path


def path(model, phase, ds, n, c, seed):
    return R.rfile(PART, model, phase, ds, n, c, seed) if model == 'cotm_sep_fns' else _path(model, phase, ds, n, c, seed)


A.path = path
A.packed = A21.add_logs(PART, A.packed)


def study_ready(submitted):
    for m in list(A.MODELS):
        if m != 'cotm_sep_fns':
            del A.MODELS[m]
    return A.ready(submitted)


def edge_ready(submitted):
    for m in list(A.MODELS):
        if m not in ('cotm_sep', 'cotm_sep_fns', 'cotm_cotype'):
            del A.MODELS[m]
    return A21.A12.edge_ready(submitted)


def long_path(ds, n, seed):
    return R.rfile(PART, 'cotm_sep_400', 'final', ds, n, A.best('cotm_sep', ds, n), seed)


def long_jobs():
    J = []
    for ds, n, s in itertools.product(C.DS_ES, C.BUDGETS, A.SEEDS):
        x, _ = A.cmd('cotm_sep', 'final', ds, n, A.best('cotm_sep', ds, n), s)
        out = long_path(ds, n, s)
        x[x.index('--epochs') + 1], x[x.index('--out') + 1] = '400', os.path.relpath(out, C.ROOT)
        J.append((-A.COST[ds] * n, s, (x, out)))
    return [j[2] for j in sorted(J, key=lambda j: j[:2])]


def batch1_path(ds, seed):
    return R.rfile(PART, 'cotm_sep_batch1', 'final', ds, 200, es.best_cfg('cotm', ds, 200), seed)


def batch1_jobs():
    J = []
    for ds, s in itertools.product(R.BATCH_DS, C.SEEDS):
        J.append(R.our_cmd('cotm', ds, 200, es.best_cfg('cotm', ds, 200), s, batch1_path(ds, s), es.FINAL,
                           ['--batch', '1', '--fast', '--fb', 'cotm_sep']))
    return [j[:2] for j in J if j]                        # None: finished


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('part', choices=['study', 'long', 'edges', 'batch1', 'time'])
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--dry', action='store_true')
    a = ap.parse_args()
    if a.part == 'time':
        a17.PART = 'a17_' + TASK if TASK else 'a17'
        a17.timing(a.workers, ('cotm', 'cotm_sep', 'cotm_gg'), 'a22_time', dump=True)
        sys.exit()
    if a.part in ('study', 'edges'):
        ready = study_ready if a.part == 'study' else edge_ready
    else:
        assert a.part != 'batch1' or not TASK
        L = long_jobs() if a.part == 'long' else batch1_jobs()
        ready = lambda sub: [j for j in L if j[1] not in sub and not es.finished(j[1])]          # noqa: E731
    if a.dry:
        J = ready(set())
        print(len(J), 'runs can start now')
        for x, _ in J[:1] + J[-1:]:
            print(' '.join(map(str, x[2:])))
        sys.exit()
    A.schedule(ready, a.workers)
