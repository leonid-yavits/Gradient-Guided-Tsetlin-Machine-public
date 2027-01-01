"""Comparison models on the image tasks, studies A15 (Kuzushiji-49) and A16 (traffic signs). CPU only.

  IMG_TASK=k49|gtsrb python experiments/a15.py study [--workers 90] [--dry]
  IMG_TASK=k49|gtsrb python experiments/a15.py knn   [--workers 16]

study : gg_th (GG-TH), tnn, tmu_tm (multiclass TM of TMU) and fptm with their grids of the early-stopping study and the training of A10,
        i.e., 150 epochs without early stopping, tuning with seed 1 without the test set, final runs with seeds 2 to 8. gg_th, tnn and
        tmu_tm are tuned at 200 and 1000 clauses, fptm at every distinct size with one step beyond the grid as in es.py.
        On k49, also the final runs of cotm_gg at the four budgets that A13 leaves out, at the settings of A13.
knn   : k nearest neighbors on the same bits, k and the vote selected on the validation macro F1.
TMU_PYTHON, JULIA, FPTM_SRC and GGTH_BIN are used as in es.py and tmu_check.py. Raw logs: results_rev1/a15 (k49), a16_cmp (gtsrb).
"""
import argparse
import gzip
import itertools
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import a13                                                # noqa: E402  (first, sets the task)
import config as C                                        # noqa: E402
import es                                                 # noqa: E402
import rev1 as R                                          # noqa: E402
import tmu_check as TC                                    # noqa: E402

A, DS = a13.A, a13.DS
PART = {'k49': 'a15', 'gtsrb': 'a16_cmp'}[DS]
GRID = {'gg_th': es.GRIDS['gg_hidtern'], 'tnn': es.GRIDS['tnn'], 'tmu_tm': TC.GRID}
MODELS = ('gg_th', 'tnn', 'tmu_tm', 'fptm')
COST = {'gg_th': 1.1, 'tnn': 2.5, 'tmu_tm': 12, 'fptm': 6}
KNN = dict(k=(1, 2, 3, 4, 5, 7, 9, 15), weights=('uniform', 'distance'))


def path(model, phase, n, c, seed):
    return R.rfile(PART, model, phase, DS, n, c, seed)


_packed = {}


def log(p):
    """Series of a finished run from the packed logs (results_rev1/<part>_logs) or the raw log, None if there is none."""
    if not _packed:
        d = os.path.join(C.ROOT, 'results_rev1', PART + '_logs')
        for f in os.listdir(d) if os.path.isdir(d) else ():
            with gzip.open(os.path.join(d, f), 'rt') as h:
                _packed.update({(f.split('.')[0], r['run']): r for r in map(json.loads, h)})
        _packed.setdefault(None, None)
    r = _packed.get(A.key(p))
    if r is None and es.finished(p):
        E = json.load(open(p))['epochs']
        r = {k: [e[k] for e in E] for k in E[0]}
    return r


def sizes(model):
    """Budgets with a run of its own. Budgets with the same number of clauses per class are one model."""
    return C.fptm_sizes(DS) if model in ('fptm', 'tmu_tm') else C.BUDGETS


def pick(model, n, cands):
    L = [log(path(model, 'tune', n, c, 1)) for c in cands]
    if not all(L):
        return None
    return cands[max(range(len(cands)), key=lambda i: (max(L[i]['val_f1']), -i))]


def cands(model, n):
    """(settings to tune as far as known, True if complete) at an anchor, or at a size for fptm"""
    if model != 'fptm':
        return GRID[model], True
    c = C.cpc(DS, n)
    base = C.fptm_grid(c)
    b = pick(model, n, base)
    if b is None:
        return base, False
    tm = next(t for t in (1, 2) if es.fptm_T(c, b['LF'], t) == b['T'])
    ext = []
    if tm in es.FPTM_EXT['tm']:
        ext.append(dict(b, T=es.fptm_T(c, b['LF'], es.FPTM_EXT['tm'][tm])))
    if b['S'] in es.FPTM_EXT['S']:
        ext.append(dict(b, S=es.FPTM_EXT['S'][b['S']]))
    if (b['L'], b['LF']) in es.FPTM_EXT['L']:
        L, LF = es.FPTM_EXT['L'][(b['L'], b['LF'])]
        ext.append(dict(b, L=L, LF=LF, T=es.fptm_T(c, LF, tm)))
    return base + [e for e in ext if e not in base], True


def anchors(model):
    return sizes(model) if model == 'fptm' else C.ANCHORS


def best(model, n):
    a = n if model == 'fptm' else C.anchor(n)
    c, done = cands(model, a)
    return pick(model, a, c) if done else None


def cmd(model, phase, n, c, seed):
    out = path(model, phase, n, c, seed)
    rel, E, P = os.path.relpath(out, C.ROOT), str(A.EPOCHS), str(C.PCLS[DS])
    env = ['env', 'NO_TEST=' + ('1' if phase == 'tune' else '0')]
    if model == 'fptm':
        return env + [os.environ.get('JULIA', 'julia'), '-t', '1', os.path.join('fptm', 'fptm_run.jl'), DS, str(C.cpc(DS, n)), str(c['T']), str(c['S']),
                      str(c['L']), str(c['LF']), E, P, str(seed), rel, '0'], out
    if model == 'tmu_tm':                                  # patience above the number of epochs: no early stopping
        return env + [TC.PY, os.path.join('experiments', 'tmu_check.py'), 'one', 'tmu_tm', DS, str(n), str(c['s']), str(c['Tm']), str(seed), E,
                      str(A.EPOCHS + 1), rel], out
    x = [sys.executable, 'train.py', '--dataset', DS, '--readout', dict(gg_th='gg_hidtern').get(model, model), '--clauses', str(n), '--lr', str(c['lr']),
         '--H', str(c['H']), '--P', P, '--epochs', E, '--seed', str(seed), '--out', rel, '--resume']
    if model == 'gg_th':
        x += ['--fast', '--s', str(c['s'])]
    return x + (['--no_test'] if phase == 'tune' else []), out


def ready(submitted):
    J = []

    def add(rank, cost, job):
        if job[1] not in submitted and not log(job[1]):
            J.append((rank, -cost, job))
    for m in MODELS:
        for a in anchors(m):
            for c in cands(m, a)[0]:
                add(0, COST[m] * a, cmd(m, 'tune', a, c, 1))
        for n in sizes(m):
            b = best(m, n)
            for s in A.SEEDS if b else ():
                add(1, COST[m] * n, cmd(m, 'final', n, b, s))
    if DS == 'k49':
        for n in C.BUDGETS:
            for s in A.SEEDS if n not in C.ANCHORS else ():
                x, out = A.cmd('cotm_gg', 'final', DS, n, A.best('cotm_gg', DS, n), s)
                new = out.replace(os.sep + 'a13' + os.sep, os.sep + PART + os.sep)
                x[x.index('--out') + 1] = os.path.relpath(new, C.ROOT)
                add(0, n, (x, new))
    return [j[2] for j in sorted(J, key=lambda j: j[:2])]


def knn(workers):
    import numpy as np
    from sklearn.neighbors import KNeighborsClassifier
    from ggth.data import load_prepared, metrics
    d = load_prepared(DS)
    X = {k: d[k][0].astype(np.float32) for k in ('train', 'val', 'test')}
    clf = KNeighborsClassifier(algorithm='brute', n_jobs=workers).fit(X['train'], d['train'][1])      # Euclidean, the order of the Hamming distance
    tune, kmax = [], max(KNN['k'])
    D = {s: clf.kneighbors(X[s], n_neighbors=kmax) for s in ('val', 'test')}
    ytr = d['train'][1]

    def vote(split, k, w):
        dist, idx = D[split][0][:, :k], D[split][1][:, :k]
        V = np.zeros((len(dist), d['m']))
        with np.errstate(divide='ignore'):
            W = np.ones_like(dist) if w == 'uniform' else 1 / dist
        z = np.isinf(W).any(1)
        W[z] = np.isinf(W[z])                             # as scikit-learn: neighbors at distance 0 decide alone
        np.add.at(V, (np.arange(len(dist))[:, None], ytr[idx]), W)
        return dict(zip(('acc', 'bacc', 'f1'), map(float, metrics(d[split][1], V.argmax(1)))))
    for k, w in itertools.product(KNN['k'], KNN['weights']):
        tune.append(dict(k=k, weights=w, val=vote('val', k, w)))
    b = max(tune, key=lambda t: t['val']['f1'])
    r = dict(ds=DS, tune=tune, best=dict(k=b['k'], weights=b['weights']), test=vote('test', b['k'], b['weights']),
             test_k4_distance=vote('test', 4, 'distance'), done=True)          # k = 4 with distance weights: baseline of the K49 repository
    json.dump(r, open(os.path.join(a13.LIN, f'knn_{DS}.json'), 'w'), indent=1)
    print('KNN_DONE', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('part', choices=['study', 'knn'])
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--dry', action='store_true')
    a = ap.parse_args()
    if a.part == 'knn':
        knn(a.workers)
        sys.exit()
    if a.dry:
        J = ready(set())
        print(len(J), 'runs can start now')
        for m in MODELS + ('cotm_gg',):
            x = [j for j in J if f'{os.sep}{m}{os.sep}' in j[1]]
            print(m, len(x), ' '.join(map(str, x[0][0])) if x else '')
        sys.exit()
    A.schedule(ready, a.workers)
