"""Results of the comparison models on one image task (studies A15 and A16) as JSON for image_tables.py.

  [IMG_TASK=gtsrb] python analysis/a15_tables.py <out_dir>      writes <out_dir>/<task>_cmp.json
Test metrics are read at the epoch with the best validation macro F1, the last one on a tie, as in the other studies.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'experiments'))
import a15                                                # noqa: E402

A, C, DS = a15.A, a15.C, a15.DS
B = {n: str(n) for n in C.BUDGETS}


def final(p):
    r = a15.log(p)
    if r is None:
        return None
    v = np.array(r['val_f1'])
    assert len(v) == A.EPOCHS, p
    e = len(v) - 1 - int(np.argmax(v[::-1]))
    return dict(f1=100 * r['test_f1'][e], bacc=100 * r['test_bacc'][e], acc=100 * r['test_acc'][e], lit=r['mean_literals'][e], epoch=e + 1)


D, miss = {}, []
for m in a15.MODELS:
    D[m] = {}
    for n in a15.sizes(m):
        b = a15.best(m, n)
        q = [final(a15.path(m, 'final', n, b, s)) if b else None for s in A.SEEDS]
        if None in q:
            miss.append((m, n))
            continue
        # TM and FPTM: at the budget nearest to the clause total
        tot = C.cpc(DS, n) * C.M[DS]
        k = min(C.BUDGETS, key=lambda x: abs(x - tot)) if m in ('tmu_tm', 'fptm') else n
        D[m][k] = {x: [r[x] for r in q] for x in q[0]}
        D[m][k].update(setting=b, clauses=tot if m in ('tmu_tm', 'fptm') else n)
if DS == 'k49':                                           # the budgets of the CoTM with GG feedback that A13 leaves out
    D['cotm_gg'] = {}
    for n in C.BUDGETS:
        if n not in C.ANCHORS:
            b = A.best('cotm_gg', DS, n)
            q = [final(a15.path('cotm_gg', 'final', n, b, s)) for s in A.SEEDS]
            if None in q:
                miss.append(('cotm_gg', n))
            else:
                D['cotm_gg'][n] = {x: [r[x] for r in q] for x in q[0]}
D['tuning_runs'] = sum(len(a15.cands(m, a)[0]) for m in a15.MODELS for a in a15.anchors(m))
D['final_runs'] = sum(len(v) for m in a15.MODELS + ('cotm_gg',) for v in [D.get(m, {})]) * len(A.SEEDS)
D['knn'] = json.load(open(os.path.join(a15.a13.LIN, f'knn_{DS}.json')))
print(f'{a15.PART}: incomplete {miss}' if miss else f'{a15.PART}: complete, {D["tuning_runs"]} tuning runs, {D["final_runs"]} final runs')
if not miss:
    json.dump(D, open(os.path.join(sys.argv[1], DS + '_cmp.json'), 'w'))
