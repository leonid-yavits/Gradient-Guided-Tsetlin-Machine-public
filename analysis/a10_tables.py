"""Tables and macros of the long-training study (studies A10 to A12, A17 and A21 to A23), called by paper_tables.py.

Reads the packed logs of results_rev1/a10_logs, a17_logs and a21_logs to a23_logs. The CoTM of the paper draws the clause feedback and the weight update separately
(cotm_sep, A21). The earlier version cotm shares one draw. The sampler of the negative class, uniform or focused, is a hyperparameter of the CoTM and of the CoTM with GG
feedback (A23). The names co and ct stand for both models with the sampler that has the higher validation macro F1 in the tuning runs. Test metrics are read at the
epoch with the best validation macro F1, the last one on a tie, as in train.py. Every macro starts with \\rl.
"""
import gzip
import json
import os
import sys

import numpy as np
from scipy import stats as ST

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'experiments'))
import a17                                                # noqa: E402  (adds the models of A12 and A17)
import a22                                                # noqa: E402,F401  (adds the models of A21 and A22)
import a23                                                # noqa: E402,F401  (adds the model of A23)
import config as C                                        # noqa: E402

A, A12 = a17.A, a17.A12
HAVE_400 = any(k and k[0] == 'cotm_sep_400' for k in A.packed())                                    # A22, 400 epochs
CU, CF, GU, GF = 'cotm_sep', 'cotm_sep_fns', 'cotm_gg', 'cotm_gg_fns'          # CoTM and CoTM with GG feedback, uniform and focused sampling
CO, GG = 'co', 'ct'                                       # the same two with the selected sampler
SEL = {CO: (CU, CF), GG: (GU, GF)}
NEWM = (CU, CF, GF, 'cotm_cotype')                        # models of A21 to A23
MN = {CO: 'cotm', GG: 'cotmgg', CU: 'cotmuni', CF: 'cotmfns', GU: 'cotmgguni', GF: 'cotmggfns', 'cotm': 'cotmone', 'cotm_fns': 'cotmfnsone'}
_sel = {}


def res(m, ds, n):
    """Model behind co and ct on a task: the sampler with the higher validation macro F1 in the tuning runs at the tuned budget, uniform sampling on a tie."""
    if m not in SEL:
        return m
    k = m, ds, C.anchor(n)
    if k not in _sel:
        v = [max(A._best(A.path(x, 'tune', ds, k[2], c, 1)) for c in A.cands(x, ds, k[2])[0]) for x in SEL[m]]
        _sel[k] = SEL[m][int(v[1] > v[0])]
    return _sel[k]


def mn(m):
    """Name of a model in the macros."""
    return MN.get(m, m.replace('_', '').replace('0', 'z'))


BN = dict(zip(C.BUDGETS, ('fifty', 'hundred', 'twohundred', 'fivehundred', 'thousand', 'twothousand')))
ANCH = (200, 1000)
LABEL = {'gg_tl': 'GG-TL', CO: 'CoTM', GG: 'CoTM with GG feedback', CU: 'CoTM, uniform', CF: 'CoTM, focused', GU: 'CoTM with GG, uniform', GF: 'CoTM with GG, focused', 'cotm': 'CoTM, one draw',
         'cotm_fns': 'CoTM, one draw, focused', 'cotm_cotype': 'CoTM with the probability of GG', 'cotm_all': 'CoTM, all classes', 'exact': 'Exact-effect rule', 'fb_cotm': 'Ternary CoTM rule',
         'fb_cotm0': 'Ternary CoTM rule, zeros skipped', 'cotype': 'CoTM type', 'cotype0': 'CoTM type, zeros skipped', 'sign': 'Sign only',
         'sgd': 'GG-TL$_\\lambda$', 'lg': 'Loss-guided rule', 'lgtm': 'Loss-guided TM', 'gg_pair': 'GG-TL (one negative class)', 'cotm_gg_pair': 'CoTM with GG (one negative class)',
         'grad': 'Gradient-trained clauses'}
PAIRS = (('ggco', 'gg_tl', CO), ('gglg', 'gg_tl', 'lg'), ('sdlg', 'sgd', 'lg'), ('sdgg', 'sgd', 'gg_tl'), ('ggal', 'gg_tl', 'cotm_all'), ('alco', 'cotm_all', CU),
         ('sdex', 'sgd', 'exact'), ('exlg', 'exact', 'lg'), ('ggex', 'gg_tl', 'exact'), ('lggg', 'lg', 'gg_tl'), ('sdco', 'sgd', CO),
         ('ctco', GG, CO), ('ctcu', GU, CU), ('ctcf', GF, CF), ('fnco', CF, CU), ('ctgf', GF, GU), ('ctfn', GU, CF), ('ggct', 'gg_tl', GG),
         ('grgg', 'grad', 'gg_tl'), ('grco', 'grad', CO), ('grct', 'grad', GG), ('grsd', 'grad', 'sgd'), ('odco', CU, 'cotm'), ('ctod', GU, 'cotm'))
MAIN = ('ctco', 'ctcu', 'ctcf', 'fnco', 'ctgf', 'odco', 'ggco', 'ggct', 'sdco', 'sdgg', 'lggg', 'sdlg', 'sdex', 'grgg', 'grco', 'grct')          # supplement
MAINS = (('ctco', 'ctcu', 'ctcf', 'odco'), ('ggco', 'ggct'), ('sdex',), ('grct',))          # main paper, the full table is in the supplement
MAINC = (('ctco', 'ctcu', 'ctcf') + (('CAP',) if HAVE_400 else ()) + ('odco',), ('ggco', 'ggct', 'sdco'), ('lggg', 'sdlg', 'sdex'), ('grgg', 'grct'))          # supplement, CAP: 400 epochs
CI = ('ctco', 'ctcu', 'ctcf', 'ctfn', 'CAP', 'fnco', 'odco', 'ggco', 'ggct', 'sdco', 'sdgg', 'lggg', 'sdlg', 'sdex', 'grgg', 'grct', 'grco')          # supplement, intervals per budget
ABL = ((CU, CF, 'cotm', 'cotm_fns', 'cotm_all', GU, GF, 'cotm_gg_pair', 'cotm_cotype'),
       ('fb_cotm', 'fb_cotm0', 'cotype', 'cotype0', 'gg_pair', 'sign', 'sgd', 'exact', 'lg'), ('lgtm', 'grad'))          # supplement
ABLC = ((CU, (CF, GU, GF, 'cotm_gg_pair', 'cotm_cotype')), ('gg_tl', ('fb_cotm', 'cotype', 'gg_pair', 'sign', 'sgd', 'lgtm', 'grad')))          # main paper: (reference, variants)
LB400 = 'CoTM, uniform, 400 epochs' if HAVE_400 else 'CoTM, one draw, 400 epochs'


def stack(s):
    """Column head in several short lines."""
    return r'\shortstack[r]{' + s.replace(' ', r' \\ ') + '}'


sgn = lambda x: f'{x:+.1f}'.replace('-', '$-$').replace('$-$0.0', '0.0').replace('+0.0', '0.0')
WORD = ('no', 'one', 'two', 'three', 'four', 'five', 'six')
_cache = {}


def rec(model, ds, n, seed):
    """Metrics (in %) of one final run at its best validation epoch."""
    model = res(model, ds, n)
    k = (model, ds, n, seed)
    if k not in _cache:
        r = A.packed()[A.key(A.path(model, 'final', ds, n, A.best(model, ds, n), seed))]
        v = np.array(r['val_f1'])
        assert len(v) == A.EPOCHS, k
        e = len(v) - 1 - int(np.argmax(v[::-1]))
        _cache[k] = {'f1': 100 * r['test_f1'][e], 'bacc': 100 * r['test_bacc'][e], 'acc': 100 * r['test_acc'][e], 'epoch': e + 1,
                     'lit': r['mean_literals'][e], 'pi': 100 * np.mean(r['fb_rate']) if 'fb_rate' in r else float('nan')}
    return _cache[k]


def X(model, ds, n, key='f1'):
    return np.array([rec(model, ds, n, s)[key] for s in A.SEEDS])


def welch(a, b):
    return ST.ttest_ind(a, b, equal_var=False).pvalue


def holm(P):
    o, adj, run = np.argsort(P), np.empty(len(P)), 0.0
    for i, j in enumerate(o):
        run = max(run, (len(P) - i) * P[j])
        adj[j] = min(1.0, run)
    return adj


def mark(a, b):
    return '' if not welch(a, b) < 0.05 else '+' if a.mean() > b.mean() else '-'


def ci6(d):
    """Mean and 95% t interval over the six task means."""
    h = ST.t.ppf(0.975, 5) * np.std(d, ddof=1) / 6 ** 0.5
    return np.mean(d), np.mean(d) - h, np.mean(d) + h


def complete():
    miss = []
    for m in A.MODELS:
        for ds in C.DS_ES:
            for n in A.budgets(m):
                c = A.best(m, ds, n)
                miss += [(m, ds, n)] if c is None or any(A.key(A.path(m, 'final', ds, n, c, s)) not in A.packed() for s in A.SEEDS) else []
    return miss


def build(w, mac, DSN):
    miss = complete()
    if miss:
        print(f'a10: {len(miss)} model, task and budget combinations incomplete, no tables written')
        return False
    CELLS = [(ds, n) for ds in C.DS_ES for n in C.BUDGETS]
    wf = lambda name, L: w(name, '\n'.join(L + [r'\bottomrule', r'\end{tabular}']) + '\n')
    rng = lambda lo, hi: f'{lo:.1f}\\% to {hi:.1f}\\%'.replace('-', '$-$')

    # ---- comparisons over all 36 combinations
    rows = {}
    for key, met in (('f1', ''), ('bacc', 'bacc'), ('acc', 'acc')):
        for nm, a, b in PAIRS:
            D = np.array([[X(a, ds, n, key).mean() - X(b, ds, n, key).mean() for n in C.BUDGETS] for ds in C.DS_ES])
            P = np.array([welch(X(a, ds, n, key), X(b, ds, n, key)) for ds, n in CELLS])
            H, d = holm(P) <= 0.05, D.ravel()
            m, lo, hi = ci6(D.mean(1))
            q = dict(D=D, P=P, H=H, m=m, lo=lo, hi=hi, hw=int((H & (d > 0)).sum()), hl=int((H & (d < 0)).sum()), pos=int((d > 0).sum()),
                     rw=int(((P < 0.05) & (d > 0)).sum()), rl=int(((P < 0.05) & (d < 0)).sum()))
            rows[(nm, key)] = q
            k = 'l' + nm + met
            mac(k, sgn(m)); mac(k + 'abs', f'{abs(m):.1f}'); mac(k + 'ci', rng(lo, hi)); mac(k + 'pos', str(q['pos']))
            mac(k + 'neg', str(int((d < 0).sum())))
            mac(k + 'hw', str(q['hw'])); mac(k + 'hl', str(q['hl'])); mac(k + 'hlw', WORD[q['hl']] if q['hl'] < len(WORD) else str(q['hl'])); mac(k + 'rw', str(q['rw'])); mac(k + 'rl', str(q['rl']))
            if key == 'f1':
                mac(k + 'min', sgn(d.min())); mac(k + 'max', sgn(d.max()))
                for j, n in enumerate(C.BUDGETS):
                    mac(k + BN[n], sgn(D[:, j].mean())); mac(k + BN[n] + 'abs', f'{abs(D[:, j].mean()):.1f}')
                    mac(k + BN[n] + 'ci', rng(*ci6(D[:, j])[1:]))
                for i, ds in enumerate(C.DS_ES):
                    mac(k + ds, sgn(D[i].mean())); h_ = H.reshape(D.shape)[i]
                    mac(k + ds + 'hw', str(int((h_ & (D[i] > 0)).sum()))); mac(k + ds + 'hl', str(int((h_ & (D[i] < 0)).sum()))); mac(k + ds + 'pos', str(int((D[i] > 0).sum()))); mac(k + ds + 'hlw', WORD[int((h_ & (D[i] < 0)).sum())])
                    mac(k + ds + 'min', sgn(D[i].min())); mac(k + ds + 'max', sgn(D[i].max()))
                    mac(k + ds + 'minabs', f'{abs(D[i]).min():.1f}'); mac(k + ds + 'maxabs', f'{abs(D[i]).max():.1f}')
                neg = [f'{DSN[ds]} at {n} clauses' for (ds, n), x in zip(CELLS, d) if x <= 0]
                mac(k + 'neglist', '; '.join(neg) if neg else 'none')
                mac(k + 'hlmax', str(max([n for (ds, n), x, h in zip(CELLS, d, H) if h and x < 0], default=0)))    # largest budget with a significant loss
    lab = {nm: (LABEL[a], LABEL[b]) for nm, a, b in PAIRS}
    # GG-TL against the CoTM per task and budget
    q = rows[('ggco', 'f1')]
    for j, n in enumerate(C.BUDGETS):
        mac('lggco' + BN[n] + 'sigw', WORD[int(q['H'].reshape(q['D'].shape)[:, j].sum())])
    j = [C.BUDGETS.index(a) for a in ANCH]
    for nm in ('ctco', 'ggco', 'sdco'):                         # mean over the two tuned budgets
        m, lo, hi = ci6(rows[(nm, 'f1')]['D'][:, j].mean(1))
        mac('l' + nm + 'tunedpos', str(int((rows[(nm, 'f1')]['D'][:, j] > 0).sum())))
        mac('l' + nm + 'tunedabs', f'{abs(m):.1f}'); mac('l' + nm + 'tunedci', rng(lo, hi))
    q = rows[('ctco', 'f1')]                                    # the largest loss of GG feedback in the CoTM
    i = int(np.argmin(q['D'].ravel()))
    mac('lctcoworst', f'{DSN[CELLS[i][0]]} at {CELLS[i][1]} clauses'); mac('lctcoworstabs', f'{-q["D"].ravel()[i]:.1f}'); mac('lctcoworstp', f'{q["P"][i]:.2f}')
    print('largest loss of the CoTM with GG feedback', CELLS[i], q['D'].ravel()[i], 'p', q['P'][i], 'Holm', holm(q['P'])[i])
    cap = a11(w, mac)
    rows[('CAP', 'f1')] = cap
    m, lo, hi = ci6(cap['D'].mean(1))                            # CoTM with GG, uniform, 150 epochs, minus the CoTM with 400 epochs
    mac('lggfbcap', sgn(m)); mac('lggfbcapabs', f'{abs(m):.1f}'); mac('lggfbcapci', rng(lo, hi)); mac('lggfbcappos', str(cap['pos'])); mac('lggfbcaphw', str(cap['hw'])); mac('lggfbcaphl', str(cap['hl']))
    print('CoTM with GG, uniform - CoTM, 400 epochs', m, lo, hi, cap['pos'], cap['hw'], cap['hl'])
    # main comparison on the four tasks that were not used to develop the grids
    q = rows[('ctco', 'f1')]['D'][[i for i, ds in enumerate(C.DS_ES) if ds not in ('wos', 'alerce')]]
    v = q.mean(1); h = ST.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / len(v) ** 0.5
    mac('lctcofourabs', f'{abs(v.mean()):.1f}'); mac('lctcofourci', rng(v.mean() - h, v.mean() + h)); mac('lctcofourpos', str(int((q > 0).sum()))); mac('lctcofourn', str(q.size))
    print('CoTM with GG feedback - CoTM, four tasks', v.mean(), v.mean() - h, v.mean() + h, (q > 0).sum(), q.size)
    v = np.delete(rows[('ctco', 'f1')]['D'].mean(1), list(C.DS_ES).index('sector')); h = ST.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / len(v) ** 0.5          # without the task with the largest gain
    assert int(np.argmax(rows[('ctco', 'f1')]['D'].mean(1))) == list(C.DS_ES).index('sector')
    mac('lctcosectortop', f"{rows[('ctco', 'f1')]['D'].mean(1).max():.1f}"); mac('lctconosector', f'{v.mean():.1f}'); mac('lctconosectorci', rng(v.mean() - h, v.mean() + h))
    # main comparison: tasks in which GG feedback is significantly better at every budget
    q = rows[('ctco', 'f1')]
    assert [ds for ds, h, d in zip(C.DS_ES, q['H'].reshape(q['D'].shape), q['D']) if h.all() and (d > 0).all()] == ['wos', 'news20']
    for k_, x in (('bacc', rows[('ctco', 'bacc')]['D'][2]), ('acc', rows[('ctco', 'acc')]['D'][2])):          # R52: balanced accuracy and accuracy
        mac('lctcoreuters' + k_ + 'min', sgn(x.min())); mac('lctcoreuters' + k_ + 'max', sgn(x.max())); mac('lctcoreuters' + k_ + 'neg', str(int((x < 0).sum()))); mac('lctcoreuters' + k_ + 'minabs', f'{abs(x).min():.1f}'); mac('lctcoreuters' + k_ + 'maxabs', f'{abs(x).max():.1f}')
        print('R52, CoTM with GG feedback - CoTM,', k_, x.round(1))
    # main comparison with two other rules for the epoch: best validation balanced accuracy, validation macro F1 averaged over three epochs
    def other_epoch(model, ds, n, seed, rule):
        model = res(model, ds, n)
        r = A.packed()[A.key(A.path(model, 'final', ds, n, A.best(model, ds, n), seed))]
        v = np.array(r['val_bacc']) if rule == 'bacc' else np.convolve(np.pad(np.array(r['val_f1']), 1, mode='edge'), np.ones(3) / 3, 'valid')
        return 100 * r['test_f1'][len(v) - 1 - int(np.argmax(v[::-1]))]
    for rule in ('bacc', 'smooth'):
        Q = [[np.array([other_epoch(m, ds, n, s, rule) for s in A.SEEDS]) for m in (GG, CO)] for ds, n in CELLS]
        d, h = np.array([u.mean() - v.mean() for u, v in Q]), holm(np.array([welch(u, v) for u, v in Q])) <= 0.05
        mac(f'lctcoep{rule}abs', f'{abs(d.mean()):.1f}'); mac(f'lctcoep{rule}pos', str(int((d > 0).sum())))
        mac(f'lctcoep{rule}hw', str(int((h & (d > 0)).sum()))); mac(f'lctcoep{rule}hl', str(int((h & (d < 0)).sum())))
        print('CoTM with GG feedback - CoTM, epoch by', rule, d.mean(), (d > 0).sum(), (h & (d > 0)).sum(), (h & (d < 0)).sum())
    # the same differences per task and budget
    ALLD = MAIN + ('CAP',)
    choice(mac)
    exchanged(mac)
    L = [r'\begin{tabular}{ll' + 'r' * len(ALLD) + '}', r'\toprule',
         r'Dataset & $n$ & ' + ' & '.join(r'\rotatebox{90}{%s $-$ %s}' % (lab[nm] if nm != 'CAP' else (LABEL[GU], LB400)) for nm in ALLD) + r' \\', r'\midrule']
    for i, (ds, n) in enumerate(CELLS):
        L.append((DSN[ds] if n == 50 else '') + f' & {n} & ' + ' & '.join(
            sgn(rows[(nm, 'f1')]['D'].ravel()[i]) + ('' if rows[(nm, 'f1')]['H'][i] else r'$^{\circ}$') for nm in ALLD) + r' \\')
        if n == 2000 and ds != C.DS_ES[-1]:
            L.append(r'\midrule')
    wf('tab_longdiff.tex', L)
    # secondary metrics
    L = [r'\begin{tabular}{lrrrrrr}', r'\toprule', r' & \multicolumn{3}{c}{Balanced accuracy} & \multicolumn{3}{c}{Accuracy} \\',
         r'\cmidrule(lr){2-4}\cmidrule(lr){5-7}', r'Difference & Mean & Pos.\ & Sig.\ & Mean & Pos.\ & Sig.\ \\', r'\midrule']
    for nm in MAIN:
        q = [rows[(nm, k)] for k in ('bacc', 'acc')]
        L.append(f'{lab[nm][0]} $-$ {lab[nm][1]} & ' + ' & '.join(f'{sgn(z["m"])} & {z["pos"]} & {z["hw"]} / {z["hl"]}' for z in q) + r' \\')
    wf('tab_longmet.tex', L)
    # secondary metrics of the CoTM with GG feedback and of GG-TL against the CoTM per task and budget
    L = [r'\begin{tabular}{l' + 'r' * 6 + 'r' * 6 + '}', r'\toprule', r' & \multicolumn{6}{c}{Balanced accuracy} & \multicolumn{6}{c}{Accuracy} \\', r'\cmidrule(lr){2-7}\cmidrule(lr){8-13}',
         'Dataset & ' + ' & '.join(str(n) for _ in (0, 1) for n in C.BUDGETS) + r' \\', r'\midrule']
    for nm in ('ctco', 'ggco'):
        L.append(r'\multicolumn{13}{@{}l}{\emph{%s $-$ %s}} \\' % lab[nm])
        for i, ds in enumerate(C.DS_ES):
            L.append(DSN[ds] + ' & ' + ' & '.join(sgn(rows[(nm, k)]['D'][i, j]) + ('' if rows[(nm, k)]['H'].reshape(6, 6)[i, j] else r'$^{\circ}$') for k in ('bacc', 'acc') for j in range(6)) + r' \\')
        if nm == 'ctco':
            L.append(r'\midrule')
    wf('tab_longsec.tex', L)
    # means and standard deviations
    CO_ = ('gg_tl', CU, CF, 'cotm', 'cotm_fns', 'cotm_all', GU, GF, 'sgd', 'exact', 'lg', 'grad')
    pm = lambda v: f'{v.mean():.1f} $\\pm$ {v.std(ddof=1):.1f}'
    L = [r'\begin{tabular}{ll' + 'r' * len(CO_) + '}', r'\toprule', r'Dataset & $n$ & ' + ' & '.join(stack(LABEL[m]) for m in CO_) + r' \\', r'\midrule']
    for ds, n in CELLS:
        L.append((DSN[ds] if n == 50 else '') + f' & {n} & ' + ' & '.join(pm(X(m, ds, n)) for m in CO_) + r' \\')
        if n == 2000 and ds != C.DS_ES[-1]:
            L.append(r'\midrule')
    wf('tab_longcells.tex', L)

    # ---- ablations at 200 and 1000 clauses
    order = [m for g in ABL for m in g]
    for sd in (False, True):
        L = [r'\begin{tabular}{lr' + 'r' * 6 + 'rr}', r'\toprule', r'Variant & $n$ & ' + ' & '.join(DSN[d] for d in C.DS_ES) + r' & Mean & Sig.\ \\', r'\midrule']
        if sd:
            for a in ANCH:
                L.append(('GG-TL' if a == 200 else '') + f' & {a} & ' + ' & '.join(pm(X('gg_tl', ds, a)) for ds in C.DS_ES) + r' & -- & -- \\')
            L.append(r'\midrule')
        for ref, g in [('gg_tl', g) for g in ABL] if sd else ABLC:
            if not sd:
                L.append(r'\multicolumn{10}{@{}l}{\emph{Reference: ' + ('CoTM, uniform (integer votes)' if ref == CU else 'GG-TL (ternary votes)') + r'}} \\')
            for m in g:
                for a in ANCH:
                    s = [mark(X(m, ds, a), X(ref, ds, a)) for ds in C.DS_ES]
                    d = [X(m, ds, a).mean() - X(ref, ds, a).mean() for ds in C.DS_ES]
                    body = [(pm(X(m, ds, a)) if sd else sgn(x)) + (f'$^{{{z}}}$' if z else '') for ds, x, z in zip(C.DS_ES, d, s)]
                    L.append((LABEL[m] if a == 200 else '') + f' & {a} & ' + ' & '.join(body) + f' & {sgn(np.mean(d))} & {s.count("+")} / {s.count("-")}' + r' \\')
            if g is not (ABL[-1] if sd else ABLC[-1][1]):
                L.append(r'\midrule')
        wf('tab_longablsd.tex' if sd else 'tab_longabl.tex', L)
    refs = [(m, 'gg_tl') for m in order] + [(GG, CO), (GU, CU), (GF, CF), (GU, CF), (CF, CU), (GF, GU), ('fb_cotm', CU), ('sgd', 'fb_cotm'), ('sgd', 'fb_cotm0'),
                                            ('cotype', 'fb_cotm'), ('sign', 'fb_cotm'), ('sign', 'cotype'), ('sgd', 'cotype'), ('sgd', 'sign'), ('lgtm', CO),
                                            ('lgtm', 'lg'), ('lgtm', 'sgd'), ('sgd', 'exact'), ('exact', 'lg'), ('sgd', 'lg'), ('cotype0', 'cotype'), ('fb_cotm0', 'fb_cotm'), ('gg_tl', GG), ('gg_tl', CO), ('gg_tl', CU), ('gg_tl', 'fb_cotm'), ('gg_tl', 'cotype'),
                                            ('cotm_gg_pair', GU), ('cotm_gg_pair', CU), ('gg_pair', 'fb_cotm'), ('grad', CO), ('grad', GG), ('lgtm', GG), ('grad', 'lgtm'), ('grad', 'sgd'), ('grad', 'fb_cotm'),
                                            (CU, 'cotm'), (GU, 'cotm'), (GU, 'cotm_cotype'), ('cotm_cotype', CU)]
    for a_, b_ in refs:
        for n in ANCH:
            d = np.array([X(a_, ds, n).mean() - X(b_, ds, n).mean() for ds in C.DS_ES])
            s = [mark(X(a_, ds, n), X(b_, ds, n)) for ds in C.DS_ES]
            k = 'la' + mn(a_) + ('vs' + mn(b_) if b_ != 'gg_tl' else '') + BN[n]
            m, lo, hi = ci6(d)
            mac(k, sgn(m)); mac(k + 'abs', f'{abs(m):.1f}'); mac(k + 'ci', rng(lo, hi)); mac(k + 'win', str(s.count('+'))); mac(k + 'loss', str(s.count('-')))
            mac(k + 'winw', WORD[s.count('+')]); mac(k + 'lossw', WORD[s.count('-')])
            mac(k + 'pos', str(int((d > 0).sum())))

    CTR = ((GG, CO), (GU, CU), (GF, CF), (CF, CU), (GF, GU), (CU, 'cotm'), (GU, 'cotm_cotype'), ('cotm_cotype', CU), ('cotm_gg_pair', GU), ('cotm_gg_pair', CU),
           ('gg_tl', CO), ('gg_tl', GG), ('gg_tl', CU), ('fb_cotm', CU), ('gg_tl', 'fb_cotm'), ('gg_tl', 'cotm_all'),
           ('cotype', 'fb_cotm'), ('gg_tl', 'cotype'), ('gg_tl', 'sign'), ('sgd', 'gg_tl'), ('sgd', 'sign'), ('sgd', 'fb_cotm'), ('sgd', 'exact'), ('exact', 'lg'),
           ('sgd', 'lg'), ('lg', 'gg_tl'), ('lgtm', 'gg_tl'), ('lgtm', GG), ('lgtm', 'sgd'), ('lgtm', 'lg'),
           ('gg_pair', 'gg_tl'), ('gg_pair', 'fb_cotm'), ('grad', 'gg_tl'), ('grad', GG), ('grad', 'lgtm'))
    L = [r'\begin{tabular}{lrrlrrrlr}', r'\toprule', r' & \multicolumn{4}{c}{200 clauses} & \multicolumn{4}{c}{1000 clauses} \\', r'\cmidrule(lr){2-5}\cmidrule(lr){6-9}',
         r'Difference & Mean & \multicolumn{2}{c}{95\% interval} & Sig.\ & Mean & \multicolumn{2}{c}{95\% interval} & Sig.\ \\', r'\midrule']
    for a_, b_ in CTR:
        c = []
        for n in ANCH:
            d = np.array([X(a_, ds, n).mean() - X(b_, ds, n).mean() for ds in C.DS_ES])
            H = holm([welch(X(a_, ds, n), X(b_, ds, n)) for ds in C.DS_ES]) <= 0.05
            m, lo, hi = ci6(d)
            c.append(f'{sgn(m)} & \\multicolumn{{2}}{{r}}{{{sgn(lo)} to {sgn(hi)}}} & {int((H & (d > 0)).sum())} / {int((H & (d < 0)).sum())}')
        L.append(f'{LABEL[a_]} $-$ {LABEL[b_]} & ' + ' & '.join(c) + r' \\')
    wf('tab_longcontr.tex', L)

    # ---- settings, grid edges, epochs, amount of feedback
    e10 = lambda x: f'{x:g}' if x >= 0.001 else f'${x * 10 ** 4:g}\\cdot10^{{-4}}$' if x >= 1e-4 else f'${x * 10 ** 5:g}\\cdot10^{{-5}}$'
    SY = {'clr': r'$\eta_c$', 'lr': r'$\eta$', 'Tm': '$T/n$', 'lam': r'$\lambda$'}
    L = [r'\begin{tabular}{lll' + 'l' * 6 + '}', r'\toprule', r'Model & Setting & $n$ & ' + ' & '.join(DSN[d] for d in C.DS_ES) + r' \\', r'\midrule']
    nset, edge = {}, {}
    for m in ('gg_tl',) + tuple(order):
        ax = [k for k in ('s', 'clr', 'lr', 'Tm', 'lam') if k in A.best(m, 'wos', 200)]
        nm = ', '.join('$s$' if k == 's' else (r'$\kappa$' if m == 'sign' and k == 'lam' else SY[k]) for k in ax)
        for a in ANCH:
            cc = [A.best(m, ds, a) for ds in C.DS_ES]
            L.append((f'{LABEL[m]} & {nm}' if a == 200 else ' & ') + f' & {a} & ' + ' & '.join(', '.join(f'{c[k]:g}' if k not in ('lr', 'clr') else e10(c[k]) for k in ax) for c in cc) + r' \\')
            for ds, c in zip(C.DS_ES, cc):
                g = A.cands(m, ds, a)[0]
                nset[m] = len(g)
                lim = {('s', 1), ('lam', 1.0)} if m == 'sign' else {('s', 1)}          # limits of the parameters, not of the grid
                edge[m] = edge.get(m, 0) + any(c[k] in (min(x[k] for x in g), max(x[k] for x in g)) and (k, c[k]) not in lim for k in ax)
    for m in (CO, GG):                                      # selected sampler of the negative class
        L += ([r'\midrule'] if m == CO else []) + [(f'{LABEL[m]} & sampler' if a == 200 else ' & ') + f' & {a} & ' + ' & '.join('focused' if res(m, ds, a) == SEL[m][1] else 'uniform' for ds in C.DS_ES) + r' \\' for a in ANCH]
    wf('tab_longset.tex', L)
    L = [r'\begin{tabular}{lrrrrrr}', r'\toprule', r' & Settings & Selected & \multicolumn{2}{c}{Best epoch} & \multicolumn{2}{c}{$\bar\pi$ (\%)} \\',
         r'\cmidrule(lr){4-5}\cmidrule(lr){6-7}', r'Model & tuned & at edge & Mean & Last 10 (\%) & 200 & 1000 \\', r'\midrule']
    allm = ('gg_tl',) + tuple(order)
    for m in allm:
        ep = np.array([rec(m, ds, n, s)['epoch'] for ds in C.DS_ES for n in A.budgets(m) for s in A.SEEDS])
        pi = [np.mean([rec(m, ds, a, s)['pi'] for ds in C.DS_ES for s in A.SEEDS]) for a in ANCH]
        L.append(f'{LABEL[m]} & {nset[m]} & {edge.get(m, 0)} / 12 & {ep.mean():.0f} & {100 * np.mean(ep > A.EPOCHS - 10):.0f} & ' +
                 ' & '.join('--' if np.isnan(x) else f'{x:.0f}' for x in pi) + r' \\')
        z = 'lb' + mn(m)
        mac(z + 'ep', f'{ep.mean():.0f}'); mac(z + 'last', f'{100 * np.mean(ep > A.EPOCHS - 10):.0f}')
        for a, x in zip(ANCH, pi):
            if not np.isnan(x):
                mac(z + 'pi' + BN[a], f'{x:.0f}')
    wf('tab_longinfo.tex', L)
    mac('lcoedge', WORD[edge.get(CU, 0)]); mac('lcfedge', WORD[edge.get(CF, 0)]); mac('lgfedge', WORD[edge.get(GF, 0)])
    print('selected settings on an edge', edge)
    sec = lambda m: np.mean([[np.median(A.packed()[A.key(A.path(m, 'final', ds, a, A.best(m, ds, a), s))]['sec']) for s in A.SEEDS] for ds in C.DS_ES for a in ANCH], 1)
    for m in ('lg', 'lgtm', CU, 'exact'):                             # training time per epoch over that of GG-TL, 12 pairs of task and anchor
        q = sec(m) / sec('gg_tl')
        m = mn(m)
        mac('lt' + m, f'{np.exp(np.mean(np.log(q))):.1f}'); mac('lt' + m + 'min', f'{q.min():.1f}'); mac('lt' + m + 'max', f'{q.max():.1f}')
    mac('lepochs', str(A.EPOCHS)); mac('lseeds', str(len(A.SEEDS)))
    mac('ltuneruns', f'{sum(nset[m] for m in allm) * 12:,}'.replace(',', '{,}'))
    mac('lfinalruns', f'{sum(len(A.budgets(m)) * 6 * len(A.SEEDS) for m in allm):,}'.replace(',', '{,}'))
    maintable(wf, rows, cap, lab)
    edges(w, mac, DSN)
    trainmem(mac)
    gradclauses(w, mac, DSN)
    return True


def choice(mac):
    """Feedback rule of the CoTM as a further hyperparameter: at each tuned budget, the rule whose best tuning run (seed 1) has the higher validation macro F1.
    Analysis made after the results."""
    val = lambda m, ds, a: max(A._best(A.path(x, 'tune', ds, a, c, 1)) for x in SEL[m] for c in A.cands(x, ds, a)[0])          # noqa: E731
    sel = {(ds, a): GG if val(GG, ds, a) > val(CO, ds, a) else CO for ds in C.DS_ES for a in ANCH}
    test = {k: X(GG, *k).mean() - X(CO, *k).mean() for k in sel}
    ok = sum((test[k] > 0) == (sel[k] == GG) for k in sel)
    D = np.array([[X(sel[ds, C.anchor(n)], ds, n).mean() - X(CO, ds, n).mean() for n in C.BUDGETS] for ds in C.DS_ES])
    P = np.array([welch(X(GG, ds, n), X(CO, ds, n)) for ds in C.DS_ES for n in C.BUDGETS])                                # the tests of the main comparison
    H, d, (m, lo, hi) = (holm(P) <= 0.05) & [sel[ds, C.anchor(n)] == GG for ds in C.DS_ES for n in C.BUDGETS], D.ravel(), ci6(D.mean(1))
    f = lambda x: f'{x:.1f}'.replace('-', '$-$')                                                                          # noqa: E731
    mac('lchoiceok', str(ok)); mac('lchoice', f'{m:.1f}'); mac('lchoiceci', f'{f(lo)}\\% to {f(hi)}\\%'); mac('lchoicegg', str(sum(v == GG for v in sel.values())))
    mac('lchoicehw', str(int((H & (d > 0)).sum()))); mac('lchoicehl', str(int((H & (d < 0)).sum()))); mac('lchoicehlw', WORD[int((H & (d < 0)).sum())])
    print('choice of the rule on the validation set:', ok, 'of 12 agree with the test, mean gain', m, lo, hi, 'significant', (H & (d > 0)).sum(), (H & (d < 0)).sum(),
          [k for k in sel if (test[k] > 0) != (sel[k] == GG)], [k for k in sel if sel[k] == CO])


def exchanged(mac):
    """Study A21, part 3: gain of GG feedback over the CoTM with one draw at 500 and 1000 clauses with the setting selected at the other tuned budget."""
    def Y(m, ds, n, a):
        c = A.best(m, ds, a)
        if c == A.best(m, ds, n):
            return X(m, ds, n)
        v = []
        for s in A.SEEDS:
            r = A.packed()['cross_' + m, A.key(A.path(m, 'final', ds, n, c, s))[1]]
            f = np.array(r['val_f1'])
            v.append(100 * r['test_f1'][len(f) - 1 - int(np.argmax(f[::-1]))])
        return np.array(v)
    for n, a in ((500, 1000), (1000, 200)):
        m, lo, hi = ci6(np.array([Y('cotm_gg', ds, n, a).mean() - Y('cotm', ds, n, a).mean() for ds in C.DS_ES]))
        mac('lcross' + BN[n], f'{m:.1f}'); mac('lcross' + BN[n] + 'ci', f'{lo:.1f}\\% to {hi:.1f}\\%'.replace('-', '$-$'))
        print('setting of the other budget,', n, 'clauses', m, lo, hi)


def maintable(wf, rows, cap, lab):
    """Main table, and the intervals of every budget for the supplement. cap: CoTM with GG feedback (150 epochs) minus CoTM (400 epochs)."""
    q_ = lambda nm: cap if nm == 'CAP' else rows[(nm, 'f1')]
    n_ = lambda nm: LABEL[GU] + ' $-$ ' + LB400 if nm == 'CAP' else f'{lab[nm][0]} $-$ {lab[nm][1]}'
    for f_, G_ in (('tab_long.tex', MAINC), ('tab_longc.tex', MAINS)):
        L = [r'\begin{tabular}{l' + 'r' * 7 + 'crr}', r'\toprule',
             r'Difference & ' + ' & '.join(str(n) for n in C.BUDGETS) + r' & Mean & 95\% interval & Pos.\ & Sig.\ \\', r'\midrule']
        for g in G_:
            for nm in g:
                q = q_(nm)
                L.append(n_(nm) + ' & ' + ' & '.join(sgn(x) for x in q['D'].mean(0)) + f' & {sgn(q["m"])} & {sgn(ci6(q["D"].mean(1))[1])} to {sgn(ci6(q["D"].mean(1))[2])} & {q["pos"]} & {q["hw"]} / {q["hl"]}' + r' \\')
                if nm == 'ctco':                                # intervals of the main result for every budget
                    L.append(r'\quad 95\% interval, lower end & ' + ' & '.join(sgn(ci6(q['D'][:, j])[1]) for j in range(len(C.BUDGETS))) + r' & & & & \\')
                    L.append(r'\quad 95\% interval, upper end & ' + ' & '.join(sgn(ci6(q['D'][:, j])[2]) for j in range(len(C.BUDGETS))) + r' & & & & \\')
            if g is not G_[-1]:
                L.append(r'\midrule')
        wf(f_, L)
    L = [r'\begin{tabular}{l' + 'r' * 7 + '}', r'\toprule', r'Difference & ' + ' & '.join(str(n) for n in C.BUDGETS) + r' & Mean \\', r'\midrule']
    for nm in CI:
        D = q_(nm)['D']
        v = [ci6(D[:, j]) for j in range(len(C.BUDGETS))] + [ci6(D.mean(1))]
        L.append(n_(nm) + ' & ' + ' & '.join(sgn(m) for m, _, _ in v) + r' \\')
        L.append(' & ' + ' & '.join(f'({sgn(lo)}, {sgn(hi)})' for _, lo, hi in v) + r' \\')
    wf('tab_longci.tex', L)


def trainmem(mac):
    """Memory in training: one byte per TA state, 12 bytes per latent weight with two Adam moments (32 bits each), two bytes per integer weight of the CoTM."""
    T = [(C.O[ds], C.M[ds]) for ds in C.DS_ES] + [(784, 49), (1024, 43)]
    a = [(24 * D + 12 * m) / (2 * D + 12 * m) for D, m in T]                       # gradient-trained clauses over GG-TL
    b = [100 * ((2 * D + 12 * m) / (2 * D + 2 * m) - 1) for D, m in T]             # GG-TL over the CoTM
    print('training memory', [round(x, 1) for x in a], [round(x, 1) for x in b])
    mac('ltrmemgradmin', f'{min(a):.0f}'); mac('ltrmemgradmax', f'{max(a):.0f}'); mac('ltrmemggmin', f'{min(b):.0f}'); mac('ltrmemggmax', f'{max(b):.0f}')


def gradclauses(w, mac, DSN):
    """Study A17, gradient-trained clauses: pilot, clause length, and training time of both learners in runs side by side."""
    d = os.path.join(C.ROOT, 'results_rev1')
    q = json.load(open(os.path.join(d, 'a17_pilot.json')))
    ds_ = ('r52', 'news20', 'alerce', 'gtsrb')
    L = [r'\begin{tabular}{llrrrrr}', r'\toprule', r'Learner & Schedule & ' + ' & '.join(DSN.get(x, 'GTSRB') for x in ds_) + r' & Mean \\', r'\midrule']
    for ln in ('log', 'nlaf', 'ste'):
        for dc in ('1', '0.75'):
            k = f'{ln}, decay {dc}'
            v = [100 * max(q['val_f1'][k][x].values()) for x in ds_]
            assert abs(np.mean(v) - 100 * q['mean'][k]) < 1e-9
            L.append(({'log': 'Logarithmic', 'nlaf': 'Power', 'ste': 'Straight-through'}[ln] if dc == '1' else '') + f' & {"none" if dc == "1" else "decay"} & ' +
                     ' & '.join(f'{x:.1f}' for x in v) + f' & {np.mean(v):.1f}' + r' \\')
    w('tab_gradpilot.tex', '\n'.join(L + [r'\bottomrule', r'\end{tabular}']) + '\n')
    L = [r'\begin{tabular}{ll' + 'r' * 6 + '}', r'\toprule', 'Dataset & Model & ' + ' & '.join(str(n) for n in C.BUDGETS) + r' \\', r'\midrule']
    LT = {m: np.array([[X(m, ds, n, 'lit').mean() for n in C.BUDGETS] for ds in C.DS_ES]) for m in (CO, GG, 'gg_tl', 'grad')}
    for i, ds in enumerate(C.DS_ES):
        for m in LT:
            L.append((DSN[ds] if m == CO else '') + f' & {LABEL[m]} & ' + ' & '.join(f'{x:.0f}' for x in LT[m][i]) + r' \\')
        if ds != C.DS_ES[-1]:
            L.append(r'\midrule')
    w('tab_gradlit.tex', '\n'.join(L + [r'\bottomrule', r'\end{tabular}']) + '\n')
    mac('lgradlitfewer', str(int((LT['grad'] < LT['gg_tl']).sum())))
    _l = (LT[GG] < LT[CO]).reshape(len(C.DS_ES), -1)                       # up to 500 clauses, and at 1000 and 2000
    mac('lctlitsmall', str(int(_l[:, :4].sum()))); mac('lctlitlarge', str(int((~_l[:, 4:]).sum())))
    mac('lctlitfewer', str(int((LT[GG] < LT[CO]).sum()))); mac('lgglitfewer', str(int((LT['gg_tl'] < LT[CO]).sum())))
    v = np.concatenate([LT[m][[i for i, d_ in enumerate(C.DS_ES) if d_ not in ('wos', 'alerce')]].ravel() for m in (GG, 'gg_tl')])
    mac('llitmin', f'{v.min():.0f}'); mac('llitmax', f'{v.max():.0f}')
    print('literals', {m: LT[m].round(0).tolist() for m in LT})
    f = [os.path.join(d, x) for x in ('a17_time.json', 'a17_time_k49.json', 'a17_time_gtsrb.json')]
    if not all(map(os.path.exists, f)):
        print('a17: no timing, no table written')
        return
    sec = {k: v for x in f for k, v in json.load(open(x)).items()}
    ds_ = tuple(C.DS_ES) + ('k49', 'gtsrb')
    nm = lambda x: DSN.get(x, x.upper())
    f2 = [x.replace('a17_time', 'a22_time') for x in f]
    TC = 'cotm_sep' if all(map(os.path.exists, f2)) else 'cotm'                       # A22: the CoTM with separate draws next to GG feedback
    f2 = f2 if TC == 'cotm_sep' else [x.replace('a17_time', 'a17_time2') for x in f]
    if not all(map(os.path.exists, f2)):
        print('a17: no timing of the CoTM with GG feedback, no table written')
        return
    sec2 = {k: v for x in f2 for k, v in json.load(open(x)).items()}
    L = [r'\begin{tabular}{ll' + 'r' * 6 + '}', r'\toprule', r' & & \multicolumn{3}{c}{Integer votes} & \multicolumn{3}{c}{Ternary votes} \\', r'\cmidrule(lr){3-5}\cmidrule(lr){6-8}',
         r'Task & $n$ & ' + LABEL[TC] + r' & CoTM with GG, uniform & Ratio & GG-TL & Gradient-trained & Ratio \\', r'\midrule']
    R, R2 = {}, {}
    for ds in ds_:
        for a in ANCH:
            g, q = sec[f'gg_tl {ds} {a}'], sec[f'grad {ds} {a}']
            c, d2 = sec2[f'{TC} {ds} {a}'], sec2[f'cotm_gg {ds} {a}']
            R[ds, a], R2[ds, a] = q / g, d2 / c
            L.append((nm(ds) if a == ANCH[0] else '') + f' & {a} & {c:.2f} & {d2:.2f} & {d2 / c:.1f} & {g:.2f} & {q:.2f} & {q / g:.1f}' + r' \\')
    w('tab_gradtime.tex', '\n'.join(L + [r'\bottomrule', r'\end{tabular}']) + '\n')
    v = np.array(list(R2.values()))
    mac('lcttime', f'{np.exp(np.log(v).mean()):.1f}'); mac('lcttimemin', f'{v.min():.1f}'); mac('lcttimemax', f'{v.max():.1f}')
    print('time per epoch, CoTM with GG feedback over CoTM', {k: round(x, 2) for k, x in R2.items()})
    Q = {k: v for k, v in sec2.items() if k.endswith(' R')}                       # ranges R_j of the integer votes, scaled by 2 / T
    med = {k[:-2]: v[2] for k, v in Q.items() if k.startswith('cotm_gg ')}
    big = {k[:-2]: 100 * v[5] for k, v in Q.items() if k.startswith('cotm_gg ')}
    mac('lctrmedmin', f'{min(med.values()):.2f}'); mac('lctrmedmax', f'{max(med.values()):.1f}'); mac('lctrbigmax', f'{max(big.values()):.0f}')
    mac('lctwmax', f'{max(v for k, v in sec2.items() if k.startswith("cotm_gg ") and k.endswith(" W")):.0f}')
    mac('lcowmax', f'{max(v for k, v in sec2.items() if k.startswith(TC + " ") and k.endswith(" W")):.0f}')
    print('R_j, quantiles 0, 5, 50, 95, 100 % and share >= 8', {k: [round(x, 3) for x in v] for k, v in Q.items() if k.startswith('cotm_gg')})
    print('largest integer votes', {k: v for k, v in sec2.items() if k.endswith(' W')})
    v = np.array(list(R.values()))
    mac('lgradtime', f'{np.exp(np.log(v).mean()):.1f}'); mac('lgradtimemin', f'{v.min():.1f}'); mac('lgradtimemax', f'{v.max():.1f}')
    print('time per epoch, gradient-trained over automata', {k: round(x, 1) for k, x in R.items()})


def a11(w, mac):
    """Studies A11 and A22: GG-TL against the CoTM with 400 epochs, for several caps on the number of epochs."""
    CO = CU if HAVE_400 else 'cotm'
    R = {}
    for m in ('gg_tl', CO):
        f = os.path.join(C.ROOT, 'results_rev1', *(('a22_logs', 'cotm_sep_400.jsonl.gz') if m == 'cotm_sep' else ('a11_logs', m + '.jsonl.gz')))
        if os.path.exists(f):
            with gzip.open(f, 'rt') as h:
                for line in h:
                    r = json.loads(line)
                    R[(m, r['run'])] = r
    if len(R) != 504:
        print(f'a11: {len(R)} of 504 runs, no table written')
        return
    caps, NM = (60, 100, 150, 200, 300, 400), ('sixty', 'hundred', 'hundredfifty', 'twohundred', 'threehundred', 'fourhundred')
    G = {}
    for m in ('gg_tl', CO):
        for ds in C.DS_ES:
            for n in C.BUDGETS:
                for s in A.SEEDS:
                    p = A.path(m, 'final', ds, n, A.best(m, ds, n), s)
                    r, old = R[(m, A.key(p)[1])], A.packed()[A.key(p)]
                    assert len(r['val_f1']) == 400 and r['val_f1'][:150] == old['val_f1'] and r['test_f1'][:150] == old['test_f1'], p
                    v = np.array(r['val_f1'])
                    for c in caps:
                        e = c - 1 - int(np.argmax(v[:c][::-1]))
                        G[(m, ds, n, s, c)] = (100 * r['test_f1'][e], e + 1)
    Y = lambda m, ds, n, c, j=0: np.array([G[(m, ds, n, s, c)][j] for s in A.SEEDS])
    L = [r'\begin{tabular}{rrrrrrrrrrrrr}', r'\toprule', r' & \multicolumn{2}{c}{Mean} & \multicolumn{7}{c}{GG-TL $-$ CoTM at $n$ clauses} & & & \\',
         r'\cmidrule(lr){2-3}\cmidrule(lr){4-10}', 'Epochs & GG-TL & CoTM & ' + ' & '.join(str(n) for n in C.BUDGETS) + r' & Mean & 95\% interval & Pos.\ & Sig.\ \\', r'\midrule']
    for c, nm in zip(caps, NM):
        D = np.array([[Y('gg_tl', ds, n, c).mean() - Y(CO, ds, n, c).mean() for n in C.BUDGETS] for ds in C.DS_ES])
        H = holm([welch(Y('gg_tl', ds, n, c), Y(CO, ds, n, c)) for ds in C.DS_ES for n in C.BUDGETS]) <= 0.05
        f, (m_, lo, hi) = D.ravel(), ci6(D.mean(1))
        M = [np.mean([Y(m, ds, n, c, j).mean() for ds in C.DS_ES for n in C.BUDGETS]) for j in (0, 1) for m in ('gg_tl', CO)]
        L.append(f'{c} & {M[0]:.1f} & {M[1]:.1f} & ' + ' & '.join(sgn(x) for x in D.mean(0)) + f' & {sgn(m_)} & {sgn(lo)} to {sgn(hi)} & {int((f > 0).sum())} & {int((H & (f > 0)).sum())} / {int((H & (f < 0)).sum())}' + r' \\')
        k = 'lcap' + nm
        mac(k, f'{m_:.1f}'); mac(k + 'pos', str(int((f > 0).sum()))); mac(k + 'hw', str(int((H & (f > 0)).sum()))); mac(k + 'hl', str(int((H & (f < 0)).sum())))
        mac(k + 'ci', f'{lo:.1f}\\% to {hi:.1f}\\%'.replace('-', '$-$')); mac(k + 'gg', f'{M[0]:.1f}'); mac(k + 'co', f'{M[1]:.1f}')
        for j, n in enumerate(C.BUDGETS):
            mac(k + 'b' + BN[n], sgn(D[:, j].mean())); mac(k + 'b' + BN[n] + 'abs', f'{abs(D[:, j].mean()):.1f}')
    w('tab_longcap.tex', '\n'.join(L + [r'\bottomrule', r'\end{tabular}']) + '\n')
    D = np.array([[X(GU, ds, n).mean() - Y(CO, ds, n, 400).mean() for n in C.BUDGETS] for ds in C.DS_ES])
    P = np.array([welch(X(GU, ds, n), Y(CO, ds, n, 400)) for ds in C.DS_ES for n in C.BUDGETS])
    H, d, (m_, lo, hi) = holm(P) <= 0.05, D.ravel(), ci6(D.mean(1))
    q = dict(D=D, P=P, H=H, m=m_, lo=lo, hi=hi, pos=int((d > 0).sum()), hw=int((H & (d > 0)).sum()), hl=int((H & (d < 0)).sum()))
    mac('lctcap', f'{m_:.1f}'); mac('lctcapci', f'{lo:.1f}\\% to {hi:.1f}\\%'.replace('-', '$-$')); mac('lctcappos', str(q['pos'])); mac('lctcaphw', str(q['hw'])); mac('lctcaphl', str(q['hl']))
    for j, n in enumerate(C.BUDGETS):
        mac('lctcap' + BN[n], f'{D[:, j].mean():.1f}')
    return q


def edges(w, mac, DSN):
    """Study A12, second part: effect of further steps beyond the grid edges."""
    ext_ = {m: m not in NEWM or all(A12.edge_best(m, ds, a) is not None for ds in C.DS_ES for a in ANCH) for m in A.MODELS}          # A22, part 5
    print('steps beyond the grid edges, models without them:', [m for m in ext_ if not ext_[m]])
    miss = [(m, ds, a) for m in A.MODELS if ext_[m] for ds in C.DS_ES for a in ANCH if A12.edge_best(m, ds, a) is None]
    if miss:
        print(f'a12 edges: {len(miss)} pairs of model, task and anchor incomplete, no table written')
        return

    def Z(m, ds, n):
        m = res(m, ds, n)
        b = A12.edge_best(m, ds, n) if ext_[m] else A.best(m, ds, n)
        v = []
        for s in A.SEEDS:
            r = A.packed()[A.key(A.path(m, 'final', ds, n, b, s))]
            f = np.array(r['val_f1'])
            v.append(100 * r['test_f1'][len(f) - 1 - int(np.argmax(f[::-1]))])
        return np.array(v)
    L = [r'\begin{tabular}{lrrrr}', r'\toprule', r'Model & Extended & Changed & Combinations & Mean change \\', r'\midrule']
    tot = 0
    for m in [m for m in ('gg_tl',) + tuple(x for g in ABL for x in g) if ext_[m]]:
        ext = sum(len(A12.edge_cands(m, ds, a)[0]) > len(A.cands(m, ds, a)[0]) for ds in C.DS_ES for a in ANCH)
        chg = [(ds, a) for ds in C.DS_ES for a in ANCH if A12.edge_best(m, ds, a) != A.best(m, ds, a)]
        cell = [(ds, n) for ds in C.DS_ES for n in A.budgets(m) if (ds, C.anchor(n)) in chg]
        d = [Z(m, *k).mean() - X(m, *k).mean() for k in cell]
        tot += len(chg)
        L.append(f'{LABEL[m]} & {ext} & {len(chg)} & {len(cell)} & ' + (sgn(np.mean(d)) if d else '--') + r' \\')
    w('tab_longedge.tex', '\n'.join(L + [r'\bottomrule', r'\end{tabular}']) + '\n')
    mac('ledgechg', str(tot)); mac('ledgen', str(12 * sum(ext_.values())))
    for nm, a_, b_ in PAIRS:                              # comparisons over the 36 combinations with the extended grids
        D = np.array([[Z(a_, ds, n).mean() - Z(b_, ds, n).mean() for n in C.BUDGETS] for ds in C.DS_ES])
        H = holm([welch(Z(a_, ds, n), Z(b_, ds, n)) for ds in C.DS_ES for n in C.BUDGETS]) <= 0.05
        m, lo, hi = ci6(D.mean(1))
        k = 'le' + nm
        mac(k, sgn(m)); mac(k + 'abs', f'{abs(m):.1f}'); mac(k + 'ci', f'{lo:.1f}\\% to {hi:.1f}\\%'.replace('-', '$-$')); mac(k + 'pos', str(int((D > 0).sum())))
        mac(k + 'hw', str(int((H & (D.ravel() > 0)).sum()))); mac(k + 'hl', str(int((H & (D.ravel() < 0)).sum())))
    for a_, b_ in ((GG, CO), ('fb_cotm', CU), ('gg_tl', 'fb_cotm'), ('cotype', 'fb_cotm'), ('gg_tl', 'cotype'), ('gg_tl', 'sign'), ('sgd', 'fb_cotm'), ('lgtm', 'gg_tl')):
        for n in ANCH:
            m, lo, hi = ci6(np.array([Z(a_, ds, n).mean() - Z(b_, ds, n).mean() for ds in C.DS_ES]))
            k = 'lf' + mn(a_) + 'vs' + mn(b_) + BN[n]
            mac(k, sgn(m)); mac(k + 'ci', f'{lo:.1f}\\% to {hi:.1f}\\%'.replace('-', '$-$'))
