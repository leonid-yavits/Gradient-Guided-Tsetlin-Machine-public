"""Tables and macros of the image tasks (Kuzushiji-49, studies A13 and A14, and with IMG_TASK=gtsrb GTSRB, study A16, both with A21 and A22), from the packed logs.

  [IMG_TASK=gtsrb] python analysis/a13_tables.py <out_dir>
Called by paper_tables.py as a separate process, because experiments/a13.py redirects the paths of the A10 study. Writes
tab_imgabl.tex, tab_imgcap.tex (tab_gts*.tex for GTSRB), <task>_macros.json and <task>_study.json for image_tables.py.
Tests: Welch's test with the Holm correction over the six budgets of each comparison, uncorrected at 200 and 1000
clauses for the variants. Test metrics are read at the epoch with the best validation macro F1.
"""
import gzip
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'experiments'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault('IMG_TASK', 'k49')
import a13                                                # noqa: E402  (first, sets the paths of this study)
import a10_tables as T                                    # noqa: E402

A, A12, C, DS = a13.A, a13.A12, a13.C, a13.DS
X, sgn, welch, holm, BN, LABEL, ANCH, mn = T.X, T.sgn, T.welch, T.holm, T.BN, T.LABEL, T.ANCH, T.mn
CO, GG, CU, CF, GU, GF = T.CO, T.GG, T.CU, T.CF, T.GU, T.GF
ALL = ('gg_tl', CO, GG, CU, CF, GF, 'cotm', 'cotm_fns', 'cotm_all', 'sgd', 'exact', 'lg', 'grad')
PAIRS = (('ggco', 'gg_tl', CO), ('odco', CU, 'cotm'), ('ggal', 'gg_tl', 'cotm_all'), ('sdgg', 'sgd', 'gg_tl'),
         ('lggg', 'lg', 'gg_tl'), ('sdlg', 'sgd', 'lg'), ('sdex', 'sgd', 'exact'), ('sdco', 'sgd', CO))
OUT = sys.argv[1]
TAB, NAME, PFX = {'k49': ('img', 'K49', 'i'), 'gtsrb': ('gts', 'GTSRB', 'j')}[DS]          # file names, name of the task, first letter of its macros
M = {}


def w(name, L):
    open(os.path.join(OUT, name), 'w').write('\n'.join(L + [r'\bottomrule', r'\end{tabular}']) + '\n')


def pm(v):
    return f'{v.mean():.1f} $\\pm$ {v.std(ddof=1):.1f}'


def caps():
    """Studies A14, A16 and A22: GG-TL against the CoTM with 400 epochs, for several caps on the number of epochs."""
    R, CO = {}, CU if T.HAVE_400 else 'cotm'
    for m in ('gg_tl', CO):
        f = os.path.join(C.ROOT, 'results_rev1', *(('a22_' + DS + '_logs', 'cotm_sep_400.jsonl.gz') if m == 'cotm_sep' else (a13.PART400 + '_logs', m + '.jsonl.gz')))
        if os.path.exists(f):
            R.update({(m, r['run']): r for r in map(json.loads, gzip.open(f, 'rt'))})
    if len(R) != 84:
        print(f'{a13.PART400}: {len(R)} of 84 runs, no table written')
        return
    G = {}
    NM = {60: 'sixty', 100: 'hundred', 150: 'hundredfifty', 200: 'twohundred', 300: 'threehundred', 400: 'fourhundred'}
    for m in ('gg_tl', CO):
        for n in C.BUDGETS:
            for s in A.SEEDS:
                p = A.path(m, 'final', DS, n, A.best(m, DS, n), s)
                r, old = R[m, A.key(p)[1]], A.packed()[A.key(p)]
                assert len(r['val_f1']) == 400 and r['val_f1'][:150] == old['val_f1'] and r['test_f1'][:150] == old['test_f1'], p
                v = np.array(r['val_f1'])
                for c in NM:
                    e = c - 1 - int(np.argmax(v[:c][::-1]))
                    G.setdefault((m, n, c), []).append((100 * r['test_f1'][e], e + 1))
    Y = lambda m, n, c, j=0: np.array(G[m, n, c])[:, j]
    L = [r'\begin{tabular}{r' + 'r' * 9 + '}', r'\toprule', r' & \multicolumn{2}{c}{Mean} & \multicolumn{6}{c}{GG-TL $-$ CoTM at $n$ clauses} & \\',
         r'\cmidrule(lr){2-3}\cmidrule(lr){4-9}', 'Epochs & GG-TL & CoTM & ' + ' & '.join(str(n) for n in C.BUDGETS) + r' & Mean \\', r'\midrule']
    for c, nm in NM.items():
        d = np.array([Y('gg_tl', n, c).mean() - Y(CO, n, c).mean() for n in C.BUDGETS])
        h = holm([welch(Y('gg_tl', n, c), Y(CO, n, c)) for n in C.BUDGETS]) <= 0.05
        gm = [np.mean([Y(m, n, c).mean() for n in C.BUDGETS]) for m in ('gg_tl', CO)]
        L.append(f'{c} & {gm[0]:.1f} & {gm[1]:.1f} & ' + ' & '.join(sgn(x) + ('' if q else r'$^{\circ}$') for x, q in zip(d, h)) + f' & {sgn(d.mean())} ' + r'\\')
        k = 'icap' + nm
        M[k] = sgn(d.mean()); M[k + 'abs'] = f'{abs(d.mean()):.1f}'; M[k + 'hw'] = str(int((h & (d > 0)).sum())); M[k + 'hl'] = str(int((h & (d < 0)).sum()))
        M[k + 'minabs'], M[k + 'maxabs'] = f'{abs(d).min():.1f}', f'{abs(d).max():.1f}'
        for n, x in zip(C.BUDGETS, d):
            M[k + 'b' + BN[n]] = sgn(x); M[k + 'b' + BN[n] + 'abs'] = f'{abs(x):.1f}'
            for m in ('gg_tl', CO):
                M[k + mn(m) + BN[n]] = f'{Y(m, n, c).mean():.1f}'
    for m in ('gg_tl', CO):
        M['icapep' + mn(m)] = f'{np.mean([Y(m, n, 400, 1).mean() for n in C.BUDGETS]):.0f}'
    w(f'tab_{TAB}cap.tex', L)
    return {n: list(Y(CO, n, 400)) for n in C.BUDGETS}


def main():
    miss = T.complete()
    lin = {m: os.path.join(a13.LIN, f'{m}_{DS}.json') for m in ('logreg', 'linsvm')}
    if miss or not all(map(os.path.exists, lin.values())):
        print(f'{a13.PART}: {len(miss)} model and budget combinations incomplete, no tables written')
        return
    # ---- comparisons over the budgets
    Q = {}
    for met in ('f1', 'bacc', 'acc'):
        for nm, a, b in PAIRS + tuple(('v' + mn(m), m, 'gg_tl') for m in ALL[1:]):
            d = np.array([X(a, DS, n, met).mean() - X(b, DS, n, met).mean() for n in C.BUDGETS])
            h = holm([welch(X(a, DS, n, met), X(b, DS, n, met)) for n in C.BUDGETS]) <= 0.05
            Q[nm, met] = d, h
            k = 'i' + nm + ('' if met == 'f1' else met)
            M[k] = sgn(d.mean()); M[k + 'abs'] = f'{abs(d.mean()):.1f}'; M[k + 'pos'] = str(int((d > 0).sum()))
            M[k + 'hw'] = str(int((h & (d > 0)).sum())); M[k + 'hl'] = str(int((h & (d < 0)).sum()))
            M[k + 'min'], M[k + 'max'] = sgn(d.min()), sgn(d.max())
            M[k + 'minabs'], M[k + 'maxabs'] = f'{abs(d).min():.1f}', f'{abs(d).max():.1f}'
            for n, x in zip(C.BUDGETS, d):
                M[k + BN[n]] = sgn(x); M[k + BN[n] + 'abs'] = f'{abs(x):.1f}'
    for m in ALL:
        for n in C.BUDGETS:
            M['i' + mn(m) + BN[n] + 'mean'] = f'{X(m, DS, n).mean():.1f}'
    for m in ('gg_tl', 'sgd', CO):
        for n in C.BUDGETS:
            M['i' + mn(m) + 'bacc' + BN[n]] = f'{X(m, DS, n, "bacc").mean():.1f}'
    # ---- variants at 200 and 1000 clauses, settings
    order = [m for g in T.ABL for m in g]
    L = [r'\begin{tabular}{lrrrrll}', r'\toprule', r' & \multicolumn{2}{c}{Macro F1} & \multicolumn{2}{c}{Minus GG-TL} & \multicolumn{2}{c}{Setting} \\',
         r'\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}', r'Variant & 200 & 1000 & 200 & 1000 & 200 & 1000 \\', r'\midrule']
    e = lambda x: f'{x:g}' if x >= 1e-3 else f'${x * 10 ** 4:g}\\cdot10^{{-4}}$' if x >= 1e-4 else f'${x * 10 ** 5:g}\\cdot10^{{-5}}$'
    for m in ['gg_tl'] + order:
        c = [A.best(m, DS, a) for a in ANCH]
        ax = [k for k in ('s', 'clr', 'lr', 'Tm', 'lam') if k in c[0]]
        d = [X(m, DS, a).mean() - X('gg_tl', DS, a).mean() for a in ANCH]
        s = [T.mark(X(m, DS, a), X('gg_tl', DS, a)) for a in ANCH]
        L.append(LABEL[m] + ' & ' + ' & '.join(pm(X(m, DS, a)) for a in ANCH) + ' & ' + ' & '.join('--' if m == 'gg_tl' else sgn(x) + (f'$^{{{z}}}$' if z else '') for x, z in zip(d, s))
                 + ' & ' + ' & '.join(', '.join(e(q[k]) for k in ax) for q in c) + r' \\')
        if m in ('gg_tl', 'cotm_cotype', 'lg'):
            L.append(r'\midrule')
    w(f'tab_{TAB}abl.tex', L)
    for a_, b_ in [(m, 'gg_tl') for m in order] + [(GG, CO), (GU, CU), (GF, CF), (GU, 'cotm'), (CU, 'cotm'), (GU, 'cotm_cotype'), ('cotm_cotype', CU), ('fb_cotm', CU), ('fb_cotm0', CU), ('sgd', 'fb_cotm0'),
                                                 ('sgd', 'fb_cotm'), ('lgtm', CO), ('cotm_gg_pair', GU), ('cotm_gg_pair', CU), ('gg_pair', 'fb_cotm'), ('gg_pair', 'fb_cotm0'), ('gg_tl', 'fb_cotm0'), ('lgtm', GG)]:
        for n in ANCH:
            k = 'ia' + mn(a_) + ('vs' + mn(b_) if b_ != 'gg_tl' else '') + BN[n]
            d = X(a_, DS, n).mean() - X(b_, DS, n).mean()
            M[k], M[k + 'abs'], M[k + 'sig'] = sgn(d), f'{abs(d):.1f}', T.mark(X(a_, DS, n), X(b_, DS, n)) or 'n.s.'
    # ---- linear models
    R = {m: json.load(open(p)) for m, p in lin.items()}
    for m, r in R.items():
        for met in ('f1', 'bacc', 'acc'):
            M['i' + m + met.replace('1', 'one')] = f'{100 * np.mean([f["test"][met] for f in r["final"]]):.1f}'
        M['i' + m + 'C'], M['i' + m + 'cw'] = f'{r["best"]["C"]:g}', str(r['best']['class_weight'])
    for m, r in json.load(open(os.path.join(a13.LIN, f'edges_{DS}.json'))).items():          # smaller C than the grid
        if r['changed']:
            M['i' + m + 'edgeC'], M['i' + m + 'edgefone'] = f'{r["best"]["C"]:g}', f'{100 * np.mean([f["test"]["f1"] for f in r["final"]]):.1f}'
    bl = max(R, key=lambda m: float(M['i' + m + 'fone']))
    M['ilinbest'] = {'logreg': 'logistic regression', 'linsvm': 'the support vector machine'}[bl]
    bf = 100 * np.mean([f['test']['f1'] for f in R[bl]['final']])
    for m in ALL:
        for n in C.BUDGETS:
            M['i' + mn(m) + 'lin' + BN[n]] = sgn(X(m, DS, n).mean() - bf)
            M['i' + mn(m) + 'lin' + BN[n] + 'abs'] = f'{abs(X(m, DS, n).mean() - bf):.1f}'
    # ---- epochs, grid edges
    for m in ['gg_tl'] + order:
        ep = np.array([T.rec(m, DS, n, s)['epoch'] for n in A.budgets(m) for s in A.SEEDS])
        M['i' + mn(m) + 'ep'] = f'{ep.mean():.0f}'
    M['inrunstune'] = str(sum(len(A.cands(m, DS, a)[0]) for m in ['gg_tl'] + order for a in ANCH))
    M['inrunsfinal'] = str(sum(len(A.budgets(m)) * len(A.SEEDS) for m in ['gg_tl'] + order))
    EXT = [m for m in ['gg_tl'] + order if m not in T.NEWM or all(A12.edge_best(m, DS, a) is not None for a in ANCH)]          # models with steps beyond the edges
    print('models without steps beyond the grid edges:', [m for m in order if m not in EXT])
    if all(A12.edge_best(m, DS, a) is not None for m in EXT for a in ANCH):
        chg, dm = [], []
        for m in EXT:
            for a in ANCH:
                b = A12.edge_best(m, DS, a)
                if b == A.best(m, DS, a):
                    continue
                for n in [n for n in A.budgets(m) if C.anchor(n) == a]:
                    v = []
                    for s in A.SEEDS:
                        r = A.packed()[A.key(A.path(m, 'final', DS, n, b, s))]
                        f = np.array(r['val_f1'])
                        v.append(100 * r['test_f1'][len(f) - 1 - int(np.argmax(f[::-1]))])
                    dm.append((m, n, np.mean(v) - X(m, DS, n).mean()))
                chg.append((m, a, b))
        M['iedgechg'] = str(len(chg))
        M['iedgemax'] = f'{max([abs(x[2]) for x in dm], default=0):.1f}'
        for m, n, x in dm:                                     # changed combinations
            M['iedge' + mn(m) + BN[n]] = f'{X(m, DS, n).mean() + x:.1f}'
            M['iedge' + mn(m) + BN[n] + 'old'] = f'{X(m, DS, n).mean():.1f}'
        print('a13 edges, changed:', chg, [(m, n, round(x, 2)) for m, n, x in dm])
    else:
        print('a13: edge runs incomplete')
    # ---- data, literals
    meta = json.load(open(os.path.join(os.environ['GGTH_DATA'], DS, 'meta.json')))
    z = meta['sizes']
    M['_datarow'] = (f"{NAME} & {meta['features']:,} & {C.M[DS]} & {z['tr']:,} & {z['va']:,} & {z['te']:,} & {meta['train_class_min']:,} / {meta['train_class_max']:,}"
                     f" & {meta['active_per_sample']:.1f} \\\\").replace(',', '{,}')
    for m in ('gg_tl', CO):
        for n in C.BUDGETS:
            M['ilit' + mn(m) + BN[n]] = f'{X(m, DS, n, "lit").mean():.0f}'
    lit = [X('gg_tl', DS, n, 'lit').mean() for n in C.BUDGETS]
    lco = [X(CO, DS, n, 'lit').mean() for n in C.BUDGETS]
    M['ilitcomin'], M['ilitcomax'] = f'{min(lco):.0f}', f'{max(lco):.0f}'
    M['ilitmin'], M['ilitmax'] = f'{min(lit):.0f}', f'{max(lit):.0f}'
    M['ivalgg'], M['ivalco'] = (f'{np.mean([100 * max(A.packed()[A.key(A.path(T.res(m, DS, 2000), "final", DS, 2000, A.best(T.res(m, DS, 2000), DS, 2000), s))]["val_f1"]) for s in A.SEEDS]):.1f}' for m in ('gg_tl', CO))
    for m, r in R.items():
        M['ival' + m] = f'{100 * max(t["val"]["f1"] for t in r["tune"]):.1f}'
    co400 = caps()
    json.dump({PFX + k[1:] if k[0] == 'i' else k: v for k, v in M.items()}, open(os.path.join(OUT, DS + '_macros.json'), 'w'), indent=0)
    D = {m: {n: {k: list(X(m, DS, n, k)) for k in ('f1', 'bacc', 'acc', 'lit')} for n in A.budgets(m)} for m in ['gg_tl'] + order}
    D.update({m: {n: {k: list(X(m, DS, n, k)) for k in ('f1', 'bacc', 'acc', 'lit')} for n in C.BUDGETS} for m in (CO, GG)})
    D['sampler'] = {m: [T.res(m, DS, a) for a in ANCH] for m in (CO, GG)}
    D['cotm400'] = {n: {'f1': v} for n, v in co400.items()}                # CoTM with 400 epochs, study A22
    D['linear'] = {m: {k: 100 * float(np.mean([f['test'][k] for f in r['final']])) for k in ('f1', 'bacc', 'acc')} for m, r in R.items()}
    json.dump(D, open(os.path.join(OUT, DS + '_study.json'), 'w'))


main()
