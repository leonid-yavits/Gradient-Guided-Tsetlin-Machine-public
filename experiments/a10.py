"""Long-training study, studies A10 and A12. CPU only, one core per run.

  python experiments/a10.py [--workers 90] [--dry]

Every model is trained for EPOCHS epochs without early stopping, in tuning (seed 1, clause budgets 200 and 1000) and in the
final runs (seeds 2 to 8). The scheduler starts a stage of a model as soon as the runs it depends on are finished. Finished
runs are skipped and interrupted runs resume from their checkpoint, so the script can be restarted at any time.
"""
import argparse
import gzip
import itertools
import json
import os
import subprocess
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

sys.path.insert(0, os.path.dirname(__file__))
import config as C
import es
import rev1 as R

EPOCHS = 150
SEEDS = (2, 3, 4, 5, 6, 7, 8)
S = (1, 1.5, 2, 5, 10, 20)
LR = (3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2)
TM = (0.03, 0.1, 0.3, 1.0, 2.5, 5.0, 10.0, 20.0)
LAM = (1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0)
KAPPA = (0.003, 0.01, 0.03, 0.1, 0.3, 1.0)
ETA = (0.03, 0.1, 0.3, 1.0, 3.0, 10.0)

# model: readout of train.py, flags, tuned axes besides s, budgets of the final runs
FREE = {                                          # one full grid
    'gg_tl':    ('gg_lintern', [], ('lr', LR)),
    'cotm':     ('cotm', [], ('Tm', TM)),
    'cotm_fns': ('cotm', ['--neg', 'focused'], ('Tm', TM)),
    'cotm_all': ('cotm', ['--neg', 'all'], ('Tm', TM)),                 # study A12
    'cotm_gg':  ('cotm', ['--fb', 'gg_int'], ('Tm', TM)),
    'cotype':   ('gg_lintern', ['--fb', 'cotype'], ('lr', LR)),
    'cotype0':  ('gg_lintern', ['--fb', 'cotype0'], ('lr', LR)),
}
AMOUNT = {                                        # s x amount at the learning rate of gg_tl, then the other learning rates
    'sgd':      ('gg_lintern', ['--prob_rule', 'sgd'], ('lam', LAM)),
    'lg':       ('gg_lintern', ['--prob_rule', 'lg'], ('lam', LAM)),
    'sign':     ('gg_lintern', ['--prob_rule', 'const'], ('lam', KAPPA)),
    'fb_cotm':  ('gg_lintern', ['--fb', 'cotm'], ('Tm', TM)),
    'fb_cotm0': ('gg_lintern', ['--fb', 'cotm0'], ('Tm', TM)),
}
OTHER = {'lgtm': ('lgtm', [], ('lam', LAM))}      # eta x lam at the s of gg_tl, then the other s
MODELS = {**FREE, **AMOUNT, **OTHER}
ALL_BUDGETS = ('gg_tl', 'cotm', 'cotm_fns', 'cotm_all', 'sgd', 'lg')
COST = {'wos': 5.8, 'alerce': 4.7, 'rcv1': 1.9, 'news20': 1.7, 'sector': 0.8, 'r52': 0.6}      # s per epoch at n = 1000
PACK = os.path.join(C.ROOT, 'results_rev1', 'a10_logs')      # packed logs, one line per run (analysis/pack_a10.py)
_done, _packed = {}, {}


def packed():
    """All packed runs, {(model, name of the raw log): record}."""
    if not _packed:
        for f in sorted(os.listdir(PACK)) if os.path.isdir(PACK) else ():
            with gzip.open(os.path.join(PACK, f), 'rt') as h:
                for line in h:
                    r = json.loads(line)
                    _packed[(f.split('.')[0], r['run'])] = r
        _packed.setdefault(None, None)
    return _packed


def key(p):
    return os.path.basename(os.path.dirname(p)), os.path.basename(p)[:-5]


def path(model, phase, ds, n, c, seed):
    return R.rfile('a10', model, phase, ds, n, c, seed)


def finished(p):
    if not _done.get(p):
        _done[p] = key(p) in packed() or es.finished(p)
    return _done[p]


def pick(model, ds, a, cands):
    """Best validation macro F1 over the tuning runs of cands (first one on a tie), None while runs are missing."""
    ps = [path(model, 'tune', ds, a, c, 1) for c in cands]
    if not all(finished(p) for p in ps):
        return None
    return cands[max(range(len(cands)), key=lambda i: (_best(ps[i]), -i))]


_val = {}


def _best(p):
    if p not in _val:
        r = packed().get(key(p))
        _val[p] = max(r['val_f1']) if r else es.best_val(p)
    return _val[p]


def cands(model, ds, a):
    """(settings to tune as far as they are known, True if the list is complete)"""
    ax, vals = MODELS[model][2]
    if model in FREE:
        return [{'s': s, ax: v} for s, v in itertools.product(S, vals)], True
    g = pick('gg_tl', ds, a, cands('gg_tl', ds, a)[0])
    if g is None:
        return [], False
    if model == 'lgtm':
        base = [dict(s=g['s'], lr=e, lam=l) for e, l in itertools.product(ETA, vals)]
        b = pick(model, ds, a, base)
        return (base, False) if b is None else (base + [dict(b, s=s) for s in S if s != b['s']], True)
    base = [{'s': s, 'lr': g['lr'], ax: v} for s, v in itertools.product(S, vals)]
    b = pick(model, ds, a, base)
    return (base, False) if b is None else (base + [dict(b, lr=lr) for lr in LR if lr != b['lr']], True)


def best(model, ds, n):
    """Selected setting at the anchor of budget n, None while tuning runs are missing."""
    c, complete = cands(model, ds, C.anchor(n))
    return pick(model, ds, C.anchor(n), c) if complete else None


def budgets(model):
    return C.BUDGETS if model in ALL_BUDGETS else C.ANCHORS


def cmd(model, phase, ds, n, c, seed):
    ro, flags, _ = MODELS[model]
    out = path(model, phase, ds, n, c, seed)
    x = [sys.executable, os.path.join(C.ROOT, 'train.py'), '--fast', '--dataset', ds, '--readout', ro, '--clauses', str(n),
         '--s', str(c['s']), '--P', str(C.PCLS[ds]), '--epochs', str(EPOCHS), '--seed', str(seed),
         '--out', os.path.relpath(out, C.ROOT), '--resume', *flags]
    if 'lr' in c:
        x += ['--lr', str(c['lr'])]
    if 'lam' in c:
        x += ['--lam', str(c['lam'])]
    if 'Tm' in c:
        x += ['--T', str(c['Tm'] * n)]
    if phase == 'tune':                           # the test set is not evaluated during tuning
        x.append('--no_test')
    return x, out


def ready(submitted):
    """Runs that can start now: gg_tl tuning first, then both CoTM models, then the others. Long runs first."""
    jobs = []
    rank = lambda model, phase: (0 if model == 'gg_tl' else 1 if model in ('cotm', 'cotm_fns') else 3) if phase == 'tune' \
        else (2 if model in ('gg_tl', 'cotm', 'cotm_fns') else 4)
    for model in MODELS:
        for ds in C.DS_ES:
            for a in C.ANCHORS:
                for c in cands(model, ds, a)[0]:
                    p = path(model, 'tune', ds, a, c, 1)
                    if p not in submitted and not finished(p):
                        jobs.append((rank(model, 'tune'), -COST[ds] * a, cmd(model, 'tune', ds, a, c, 1)))
            for n in budgets(model):
                b = best(model, ds, n)
                for s in SEEDS if b else ():
                    p = path(model, 'final', ds, n, b, s)
                    if p not in submitted and not finished(p):
                        jobs.append((rank(model, 'final'), -COST[ds] * n, cmd(model, 'final', ds, n, b, s)))
    return [j[2] for j in sorted(jobs, key=lambda j: j[:2])]


def one(job):
    x, out = job
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out.replace('.json', '.log'), 'a') as f:
        return out, subprocess.run(x, stdout=f, stderr=subprocess.STDOUT, cwd=C.ROOT).returncode


def schedule(ready_fn, workers):
    """Run everything that ready_fn(submitted) returns, now and after every finished run."""
    submitted, running, bad, ok, t0 = set(), set(), 0, 0, time.time()
    with ThreadPoolExecutor(workers) as ex:
        while True:
            for job in ready_fn(submitted)[:workers - len(running)]:
                submitted.add(job[1])
                running.add(ex.submit(one, job))
            if not running:
                break
            fin, running = wait(running, return_when=FIRST_COMPLETED)
            for f in fin:
                out, rc = f.result()
                ok, bad = ok + (rc == 0), bad + (rc != 0)
                print(f'{time.time() - t0:.0f}s', 'done' if rc == 0 else f'FAILED ({rc})', os.path.relpath(out, C.ROOT), flush=True)
    print(f'{ok} runs finished, {bad} failed', flush=True)
    print('ALL_DONE' if not bad else 'STOPPED_WITH_FAILURES', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--dry', action='store_true')
    A = ap.parse_args()
    if A.dry:
        J = ready(set())
        print(len(J), 'runs can start now')
        for x, _ in J[:3] + J[-3:]:
            print(' '.join(x[2:]))
        sys.exit()
    schedule(ready, A.workers)
