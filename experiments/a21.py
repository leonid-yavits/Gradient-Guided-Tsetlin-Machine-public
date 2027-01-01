"""Study A21: controls for the gain of GG feedback in the CoTM. CPU only, one core per run.

  [IMG_TASK=k49|gtsrb] python experiments/a21.py study|cross|budgets [--workers 48] [--dry]

study : cotm_sep, the CoTM rule with the clause feedback drawn separately from the weight update and without priority of Type I
        feedback, and cotm_cotype, the selection probability of GG with the type of the CoTM rule. 48 settings at 200 and 1000
        clauses with seed 1, final runs with seeds 2 to 8, as cotm in A10, A13 and A16.
cross : cotm and cotm_gg with 500 clauses at the setting selected at 1000, and with 1000 clauses at the setting selected at 200,
        seeds 2 to 8, no tuning. The six text and tabular tasks only.
budgets : cotm_sep with 50, 100, 500 and 2000 clauses at the selected settings, seeds 2 to 8, no tuning. The protocol requires these runs because
        cotm_sep is more than 0.5 % better than cotm.
Raw logs: results_rev1/a21, a21_k49 and a21_gtsrb. Packed logs: the same names with _logs. Finished runs are skipped, interrupted runs resume.
"""
import argparse
import gzip
import itertools
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
TASK = os.environ.get('IMG_TASK', '')
if TASK:
    import a13                                            # noqa: F401  (sets the image task)
import a12 as A12                                         # noqa: E402
import config as C                                        # noqa: E402
import es                                                 # noqa: E402
import rev1 as R                                          # noqa: E402

A = A12.A
PART = 'a21_' + TASK if TASK else 'a21'
NEW = {'cotm_sep': '--fb cotm_sep', 'cotm_cotype': '--fb cotype_int'}
CROSS = ((500, 1000), (1000, 200))                        # (clauses, budget at which the setting was selected)
A.COST.update(k49=3.2, gtsrb=2.3)
for _m, _f in NEW.items():
    A.FREE[_m] = A.MODELS[_m] = ('cotm', _f.split(), ('Tm', A.TM))
_path = A.path


def path(model, phase, ds, n, c, seed):
    return (R.rfile(PART, model, phase, ds, n, c, seed) if model in NEW else _path(model, phase, ds, n, c, seed))


A.path = path


def add_logs(part, prev):
    """A.packed with the packed logs of another study, results_rev1/<part>_logs."""
    mine = {}

    def packed():
        P = prev()
        if not mine:
            d = os.path.join(C.ROOT, 'results_rev1', part + '_logs')
            for f in sorted(os.listdir(d)) if os.path.isdir(d) else ():
                with gzip.open(os.path.join(d, f), 'rt') as h:
                    for r in map(json.loads, h):
                        P[f.split('.')[0], r['run']] = mine[f.split('.')[0], r['run']] = r
            mine[None] = None
        return P
    return packed


A.packed = add_logs(PART, A.packed)


def study_ready(submitted):
    """Jobs of the two new models only. The runs of the earlier studies are finished."""
    for m in list(A.MODELS):
        if m not in NEW:
            del A.MODELS[m]
    return A.ready(submitted)


def cross_jobs():
    J = []
    for m, ds, (n, a), s in itertools.product(('cotm', 'cotm_gg'), C.DS_ES, CROSS, A.SEEDS):
        c = A.best(m, ds, a)
        if c == A.best(m, ds, n):                         # the same setting at both budgets: the stored runs count
            continue
        x, _ = A.cmd(m, 'final', ds, n, c, s)
        out = R.rfile(PART, 'cross_' + m, 'final', ds, n, c, s)
        x[x.index('--out') + 1] = os.path.relpath(out, C.ROOT)
        J.append((-A.COST[ds] * n, m, s, (x, out)))
    return [j[3] for j in sorted(J, key=lambda j: j[:3])]


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('part', choices=['study', 'cross', 'budgets'])
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--dry', action='store_true')
    a = ap.parse_args()
    if a.part == 'cross':
        assert not TASK, 'text and tabular tasks only'
        J = cross_jobs()
        ready = lambda sub: [j for j in J if j[1] not in sub and not es.finished(j[1])]
    else:
        if a.part == 'budgets':
            A.ALL_BUDGETS += ('cotm_sep',)
        ready = study_ready
    if a.dry:
        J = ready(set())
        print(len(J), 'runs can start now')
        for x, _ in J[:2] + J[-2:]:
            print(' '.join(map(str, x[2:])))
        sys.exit()
    A.schedule(ready, a.workers)
