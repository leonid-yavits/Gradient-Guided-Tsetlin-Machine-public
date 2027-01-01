"""Reference check of the CoTM on the image tasks, studies A18 to A20. CPU only.

  IMG_TASK=k49|gtsrb python experiments/a18.py run  [--workers 3] [--dry]
  IMG_TASK=k49|gtsrb python experiments/a18.py tune [--workers 32] [--dry]
  IMG_TASK=gtsrb     python experiments/a18.py more [--workers 4] [--dry]
  IMG_TASK=k49|gtsrb python experiments/a18.py report <out_dir>          writes <out_dir>/<task>_tmucotm.json

run    : coalesced classifier of the TMU library with 200 clauses at the setting selected for our CoTM on this task, 150 epochs without
         early stopping, seeds 2 to 4. TMU_PYTHON is used as in tmu_check.py. Raw logs: results_rev1/a18, packed logs: results_rev1/a18_logs.
tune   : A19, the same classifier tuned over the grid of our CoTM, 48 settings, seed 1, without the test set, then seeds 2 to 4 at the selected
         setting. If this is the setting of A18, its runs count. Raw logs: results_rev1/a19, packed logs: results_rev1/a19_logs.
more   : A20, seeds 5 to 8 on GTSRB at the setting of A18. Raw logs: results_rev1/a20, packed logs: results_rev1/a20_logs.
report : test macro F1 against the stored final runs of cotm, cotm_sep and cotm_gg with 200 clauses (seeds 2 to 8), Welch's test, uncorrected,
         with A20 also for all seven seeds (tmu_cotm_all) and for the four seeds of A20 only (tmu_cotm_new).
"""
import argparse
import gzip
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import a13                                                # noqa: E402  (first, sets the task)
import config as C                                        # noqa: E402
import es                                                 # noqa: E402
import rev1 as R                                          # noqa: E402
import tmu_check as TC                                    # noqa: E402
import a21                                                # noqa: E402,F401  (adds cotm_sep)

A, DS = a13.A, a13.DS
N, SEEDS, MORE = 200, (2, 3, 4), (5, 6, 7, 8)


def path(seed):
    return R.rfile('a18', 'tmu_cotm', 'final', DS, N, A.best('cotm', DS, N), seed)


def job(c, seed, out, phase='final'):                    # patience above the number of epochs: no early stopping
    return ['env', 'NO_TEST=' + ('1' if phase == 'tune' else '0'), TC.PY, os.path.join('experiments', 'tmu_check.py'), 'one', 'tmu_cotm', DS, str(N),
            str(c['s']), str(c['Tm']), str(seed), str(A.EPOCHS), str(A.EPOCHS + 1), os.path.relpath(out, C.ROOT)], out


def jobs():
    return [job(A.best('cotm', DS, N), s, path(s)) for s in SEEDS if not es.finished(path(s))]


# ------------------------------------------------------------------ A20: four more seeds on GTSRB
def mpath(seed):
    return R.rfile('a20', 'tmu_cotm', 'final', DS, N, A.best('cotm', DS, N), seed)


def more():
    assert DS == 'gtsrb', 'A20 is defined for GTSRB only'
    return [job(A.best('cotm', DS, N), s, mpath(s)) for s in MORE if not es.finished(mpath(s))]


# ------------------------------------------------------------------ A19: tuned for TMU
GRID = A.cands('cotm', DS, N)[0]


def tpath(phase, c, seed):
    return R.rfile('a19', 'tmu_cotm', phase, DS, N, c, seed)


def tuned():
    """Setting with the best validation macro F1 (the first one on a tie), None while tuning runs are missing."""
    P = [tpath('tune', c, 1) for c in GRID]
    if not all(p in packed() or es.finished(p) for p in P):
        return None
    v = [max(series(p)['val_f1']) for p in P]
    return GRID[max(range(len(GRID)), key=lambda i: (v[i], -i))]


def tuned_paths():
    b = tuned()
    return None if b is None else [path(s) if b == A.best('cotm', DS, N) else tpath('final', b, s) for s in SEEDS]


def ready(submitted):
    J = [job(c, 1, tpath('tune', c, 1), 'tune') for c in GRID]
    b = tuned()
    if b is not None and b != A.best('cotm', DS, N):
        J += [job(b, s, tpath('final', b, s)) for s in SEEDS]
    return [j for j in J if j[1] not in submitted and not es.finished(j[1])]


_packed = {}


def packed():
    """Packed runs of A18 to A20 by the path of the raw log."""
    if not _packed:
        for part in ('a18', 'a19', 'a20'):
            f = os.path.join(C.ROOT, 'results_rev1', part + '_logs', 'tmu_cotm.jsonl.gz')
            if os.path.exists(f):
                with gzip.open(f, 'rt') as h:
                    _packed.update({os.path.join(R.RES, part, 'tmu_cotm', r['run'] + '.json'): r for r in map(json.loads, h)})
        _packed.setdefault(None, None)
    return _packed


def series(p):
    """Logged series of a TMU run, from the packed log or the raw log."""
    if p in packed():
        return packed()[p]
    E = json.load(open(p))['epochs']
    return {k: [e[k] for e in E] for k in E[0]}


def final(r):
    """Test metrics in % at the epoch with the best validation macro F1, the last one on a tie."""
    import numpy as np
    v = np.array(r['val_f1'])
    assert len(v) == A.EPOCHS
    e = len(v) - 1 - int(np.argmax(v[::-1]))
    return dict(f1=100 * r['test_f1'][e], bacc=100 * r['test_bacc'][e], acc=100 * r['test_acc'][e], epoch=e + 1)


def report(out):
    import numpy as np
    from scipy import stats
    stored = lambda m, s: A.packed()[A.key(A.path(m, 'final', DS, N, A.best(m, DS, N), s))]          # noqa: E731
    D = {'tmu_cotm': [final(series(path(s))) for s in SEEDS]}
    if tuned_paths():
        D['tmu_cotm_tuned'] = [final(series(p)) for p in tuned_paths()]
    if DS == 'gtsrb' and all(mpath(s) in packed() or es.finished(mpath(s)) for s in MORE):
        D['tmu_cotm_new'] = [final(series(mpath(s))) for s in MORE]
        D['tmu_cotm_all'] = D['tmu_cotm'] + D['tmu_cotm_new']
    D.update({m: [final(stored(m, s)) for s in A.SEEDS] for m in ('cotm', 'cotm_sep', 'cotm_gg')})
    r = dict(ds=DS, n=N, setting=A.best('cotm', DS, N), tuned=tuned(), seeds=SEEDS, runs=D, mean={}, sd={}, tests={})
    for m, q in D.items():
        x = [t['f1'] for t in q]
        r['mean'][m], r['sd'][m] = float(np.mean(x)), float(np.std(x, ddof=1))
    for m, t_ in ((m, t) for t in ('tmu_cotm', 'tmu_cotm_tuned', 'tmu_cotm_new', 'tmu_cotm_all') if t in D for m in ('cotm', 'cotm_sep', 'cotm_gg')):
        a, b = ([t['f1'] for t in D[k]] for k in (m, t_))
        w = stats.ttest_ind(a, b, equal_var=False)
        r['tests'][f'{m} - {t_}'] = dict(diff=float(np.mean(a) - np.mean(b)), p=float(w.pvalue), ci95=[float(x) for x in w.confidence_interval(0.95)])
    json.dump(r, open(os.path.join(out, DS + '_tmucotm.json'), 'w'), indent=1)
    print(json.dumps({k: r[k] for k in ('ds', 'setting', 'tuned', 'mean', 'sd', 'tests')}, indent=1))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('part', choices=['run', 'tune', 'more', 'report'])
    ap.add_argument('out', nargs='?', default='.')
    ap.add_argument('--workers', type=int, default=3)
    ap.add_argument('--dry', action='store_true')
    a = ap.parse_args()
    if a.part == 'report':
        report(a.out)
        sys.exit()
    if a.part == 'tune' and not a.dry:
        A.schedule(ready, a.workers)
        sys.exit()
    J, bad, t0 = {'run': jobs, 'more': more}.get(a.part, lambda: ready(set()))(), 0, time.time()
    print(len(J), 'runs', flush=True)
    if a.dry:
        for x, _ in J:
            print(' '.join(x[2:]))
        sys.exit()
    with ThreadPoolExecutor(a.workers) as ex:
        for out, rc in ex.map(A.one, J):
            bad += rc != 0
            print(f'{time.time() - t0:.0f}s', 'done' if rc == 0 else f'FAILED ({rc})', os.path.relpath(out, C.ROOT), flush=True)
    print({'more': 'A20_DONE'}.get(a.part, 'A18_DONE') if not bad else 'STOPPED_WITH_FAILURES', flush=True)
