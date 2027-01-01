"""Study A23: GG feedback with focused sampling of the negative class in the vote update. CPU only, one core per run.

  [IMG_TASK=k49|gtsrb] python experiments/a23.py study [--workers 48] [--dry]

study : cotm_gg_fns, cotm_gg with focused sampling of the negative class. 48 settings at 200 and 1000 clauses with seed 1, final runs at all
        six budgets with seeds 2 to 8, as cotm_sep_fns in A22.
Raw logs: results_rev1/a23, a23_k49 and a23_gtsrb. Packed logs: the same names with _logs. Finished runs are skipped, interrupted runs resume.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import a22 as A22                                         # noqa: E402  (first, sets the task)

A, A21, R, TASK = A22.A, A22.A21, A22.R, A22.TASK
PART = 'a23_' + TASK if TASK else 'a23'
A.FREE['cotm_gg_fns'] = A.MODELS['cotm_gg_fns'] = ('cotm', ['--fb', 'gg_int', '--neg', 'focused'], ('Tm', A.TM))
A.ALL_BUDGETS += ('cotm_gg_fns',)
_path = A.path


def path(model, phase, ds, n, c, seed):
    return R.rfile(PART, model, phase, ds, n, c, seed) if model == 'cotm_gg_fns' else _path(model, phase, ds, n, c, seed)


A.path = path
A.packed = A21.add_logs(PART, A.packed)


def study_ready(submitted):
    for m in list(A.MODELS):
        if m != 'cotm_gg_fns':
            del A.MODELS[m]
    return A.ready(submitted)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('part', choices=['study'])
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--dry', action='store_true')
    a = ap.parse_args()
    if a.dry:
        J = study_ready(set())
        print(len(J), 'runs can start now')
        for x, _ in J[:1] + J[-1:]:
            print(' '.join(map(str, x[2:])))
        sys.exit()
    A.schedule(study_ready, a.workers)
