"""Study A17: three additions to the 150-epoch study, on the six text and tabular tasks and on
the two image tasks. CPU only, one core per run.

  python experiments/a17.py pilot [--workers 48] [--dry]                         learner of the gradient-trained clauses
  [IMG_TASK=k49|gtsrb] python experiments/a17.py study|edges|time|time2 [--workers 48] [--dry]

study : 1. cotm_gg (CoTM with GG feedback) at 50, 100, 500 and 2000 clauses on the six tasks, at the settings selected in A10.
        2. gg_pair and cotm_gg_pair, GG feedback for the softmax over the target and one sampled class, at 200 and 1000 clauses.
        3. grad, clauses with latent weights trained by gradients (ggth/gradclause.py) under the readout of GG-TL, all budgets.
edges : steps beyond the grid edges for the new models, as in A12.
time  : the final runs of gg_tl and grad with seed 2 at 200 and 1000 clauses again, all at the same time on the same machine, for the time per epoch,
        because the stored runs saw different loads. Checks that the metrics repeat. Result: results_rev1/a17_time[_<task>].json.
time2 : the same for cotm and cotm_gg, with the largest integer vote and the quantiles of R_j at the best epoch. Result: results_rev1/a17_time2[_<task>].json.
Stages, seeds, epochs, budgets and selection are those of A10 and A13. Raw logs: results_rev1/a17, a17_k49 and a17_gtsrb, pilot:
results_rev1/a17_pilot, packed logs: results_rev1/a17*_logs. Finished runs are skipped, interrupted runs resume.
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
PART = 'a17_' + TASK if TASK else 'a17'
PILOT_TASKS, PILOT_EPOCHS = ('r52', 'news20', 'alerce', 'gtsrb'), 40
LEARNERS, DECAY = ('log', 'nlaf', 'ste'), (1.0, 0.75)
CLR = (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2)               # Adam learning rate of the latent clause weights
PILOT_CLR = (1e-3, 3e-3, 1e-2, 3e-2)
NEW = ('gg_pair', 'cotm_gg_pair', 'grad')
A.COST.update(k49=3.2, gtsrb=2.3)
A.FREE['gg_pair'] = A.MODELS['gg_pair'] = ('gg_lintern', ['--fb', 'gg_pair'], ('lr', A.LR))
A.FREE['cotm_gg_pair'] = A.MODELS['cotm_gg_pair'] = ('cotm', ['--fb', 'gg_int_pair'], ('Tm', A.TM))
A.FREE['grad'] = A.MODELS['grad'] = ('gg_lintern', ['--fb', 'grad'], ('lr', A.LR))
A.ALL_BUDGETS += ('grad',) + (() if TASK else ('cotm_gg',))
A12.STEP['clr'] = ([3e-5, 1e-5, 3e-6], [1e-1, 3e-1, 1.0])

_path, _cands, _cmd, _packed0 = A.path, A.cands, A.cmd, A.packed


def path(model, phase, ds, n, c, seed):
    if model in NEW or (not TASK and model == 'cotm_gg' and n not in C.ANCHORS):
        return R.rfile(PART, model, phase, ds, n, c, seed)
    return _path(model, phase, ds, n, c, seed)


_mine = {}


def packed():
    """Packed runs of the study, with those of A17."""
    P = _packed0()
    if not _mine:
        d = os.path.join(C.ROOT, 'results_rev1', PART + '_logs')
        for f in sorted(os.listdir(d)) if os.path.isdir(d) else ():
            with gzip.open(os.path.join(d, f), 'rt') as h:
                for r in map(json.loads, h):
                    P[f.split('.')[0], r['run']] = _mine[f.split('.')[0], r['run']] = r
        _mine[None] = None
    return P


def cands(model, ds, a):
    if model == 'grad':
        return [dict(clr=q, lr=lr) for q, lr in itertools.product(CLR, A.LR)], True
    return _cands(model, ds, a)


def learner():
    """Learner and decay with the highest mean validation macro F1 in the pilot, best learning rate per task."""
    f = os.path.join(C.ROOT, 'results_rev1', 'a17_pilot.json')
    return json.load(open(f))['selected'] if os.path.exists(f) else None


def cmd(model, phase, ds, n, c, seed):
    if model != 'grad':
        return _cmd(model, phase, ds, n, c, seed)
    L = learner()
    x, _ = _cmd(model, phase, ds, n, dict(c, s=1), seed)         # there is no specificity, --s is not used
    out = path(model, phase, ds, n, c, seed)
    x[x.index('--out') + 1] = os.path.relpath(out, C.ROOT)
    x[x.index('--resume') + 1:x.index('--resume') + 1] = ['--clr', str(c['clr']), '--learner', L['learner'], '--clr_decay', str(L['decay'])]
    return x, out


A.path, A.packed, A.cands, A.cmd = path, packed, cands, cmd


def only_new(fn):
    """Jobs of this study only. The runs of the earlier studies are finished."""
    def ready(submitted):
        J = fn(submitted)
        assert all(os.sep + PART + os.sep in j[1] for j in J), 'a run of an earlier study is missing'
        return J
    return ready


def pilot_jobs():
    J = []
    for ds, ln, dc, q in itertools.product(PILOT_TASKS, LEARNERS, DECAY, PILOT_CLR):
        lr = pilot_lr(ds)
        out = R.rfile('a17_pilot', f'{ln}_{dc:g}', 'tune', ds, 200, dict(clr=q, lr=lr), 1)
        x = [sys.executable, os.path.join(C.ROOT, 'train.py'), '--fast', '--dataset', ds, '--readout', 'gg_lintern', '--clauses', '200', '--s', '1',
             '--P', str(C.PCLS[ds]), '--epochs', str(PILOT_EPOCHS), '--seed', '1', '--out', os.path.relpath(out, C.ROOT), '--resume', '--fb', 'grad',
             '--clr', str(q), '--learner', ln, '--clr_decay', str(dc), '--lr', str(lr), '--no_test']
        J.append((ds, ln, dc, q, (x, out)))
    return J


def pilot_lr(ds):
    """Learning rate of the readout in the pilot: the one selected for gg_tl at 200 clauses (A10, A16)."""
    d = 'a16_logs' if ds == 'gtsrb' else 'a10_logs'
    b = None
    with gzip.open(os.path.join(C.ROOT, 'results_rev1', d, 'gg_tl.jsonl.gz'), 'rt') as h:
        for r in map(json.loads, h):
            if r['run'].startswith(f'final_{ds}_200_'):
                b = r['args']['lr']
    return b


def pilot(workers):
    J = pilot_jobs()
    todo = [j[4] for j in J if not es.finished(j[4][1])]
    A.schedule(lambda sub: [j for j in todo if j[1] not in sub], workers)
    T = {}
    for ds, ln, dc, q, (_, out) in J:
        E = json.load(open(out))['epochs']
        assert len(E) == PILOT_EPOCHS
        T.setdefault((ln, dc), {}).setdefault(ds, {})[q] = max(e['val_f1'] for e in E)
    M = {k: sum(max(v.values()) for v in t.values()) / len(t) for k, t in T.items()}
    b = max(M, key=M.get)
    json.dump(dict(selected=dict(learner=b[0], decay=b[1]), mean={f'{k[0]}, decay {k[1]:g}': v for k, v in M.items()},
                   val_f1={f'{k[0]}, decay {k[1]:g}': t for k, t in T.items()}),
              open(os.path.join(C.ROOT, 'results_rev1', 'a17_pilot.json'), 'w'), indent=1)
    for k in sorted(M, key=M.get, reverse=True):
        print(k, '%.4f' % M[k], {ds: (max(v, key=v.get), round(max(v.values()), 4)) for ds, v in T[k].items()})
    print('PILOT_DONE', flush=True)


def timing(workers, models=('gg_tl', 'grad'), name='a17_time', dump=False):
    """Repeats the final runs of the models with seed 2 at the tuned budgets, side by side. With dump, the ranges of the integer votes are stored too."""
    J, src = [], {}
    for m, ds, n in itertools.product(models, C.DS_ES, C.ANCHORS):
        x, p = A.cmd(m, 'final', ds, n, A.best(m, ds, n), 2)
        out = os.path.join(C.ROOT, 'results_rev1', name, f'{m}_{ds}_{n}.json')
        x[x.index('--out') + 1] = os.path.relpath(out, C.ROOT)
        if dump:
            x += ['--dump', os.path.relpath(out[:-5] + '.npz', C.ROOT)]
        J.append((x, out))
        src[out] = (m, ds, n, A.packed()[A.key(p)])
    A.schedule(lambda sub: [j for j in J if j[1] not in sub and not es.finished(j[1])], workers)
    T = {}
    for out, (m, ds, n, old) in src.items():
        E = json.load(open(out))['epochs']
        assert all([e[k] for e in E] == old[k] for k in ('val_f1', 'test_f1', 'mean_literals')), out
        T[f'{m} {ds} {n}'] = sorted(e['sec'] for e in E)[len(E) // 2]
        if dump:                                          # best epoch: largest vote, and quantiles of R_j = 2 (max_k W_kj - min_k W_kj) / T over the clauses
            import numpy as np
            W = np.load(out[:-5] + '.npz')['W']
            R = 2 * (W.max(0) - W.min(0)) / (A.best(m, ds, n)['Tm'] * n)
            T[f'{m} {ds} {n} R'] = [float(q) for q in np.quantile(R, (0, 0.05, 0.5, 0.95, 1))] + [float((R >= 8).mean())]
            T[f'{m} {ds} {n} W'] = float(np.abs(W).max())
    json.dump(T, open(os.path.join(C.ROOT, 'results_rev1', PART.replace('a17', name) + '.json'), 'w'), indent=1)
    print('TIME_DONE', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('part', choices=['pilot', 'study', 'edges', 'time', 'time2'])
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--dry', action='store_true')
    a = ap.parse_args()
    if a.part == 'pilot':
        if a.dry:
            J = pilot_jobs()
            print(len(J), 'runs', ' '.join(J[0][4][0][2:]))
        else:
            pilot(a.workers)
        sys.exit()
    assert learner(), 'run the pilot first'
    if a.part == 'time':
        timing(a.workers)
        sys.exit()
    if a.part == 'time2':
        timing(a.workers, ('cotm', 'cotm_gg'), 'a17_time2', dump=True)
        sys.exit()
    if a.part == 'edges':
        for m in list(A.MODELS):                          # the other models were extended in A12, A13 and A16
            if m not in NEW:
                del A.MODELS[m]
    ready = only_new(A.ready if a.part == 'study' else A12.edge_ready)
    if a.dry:
        J = ready(set())
        print(len(J), 'runs can start now')
        for m in NEW + ('cotm_gg',):
            x = [j for j in J if f'{os.sep}{m}{os.sep}' in j[1]]
            print(m, len(x), ' '.join(map(str, x[0][0][2:])) if x else '')
        sys.exit()
    A.schedule(ready, a.workers)
