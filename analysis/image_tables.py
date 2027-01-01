"""Joint tables of the two image tasks: tab_img.tex (main paper), tab_imgcells.tex, tab_gtscells.tex, tab_imgcmp.tex and tab_tmuimg.tex (supplement), and the macros of the comparison models.

  python analysis/image_tables.py <out_dir>
Called by paper_tables.py. Runs a13_tables.py and a15_tables.py once per task, because experiments/a13.py is bound to one task per process.
Tests: Welch's test with the Holm correction over the budgets of each model. The marks of tab_img.tex compare every model with the CoTM with GG feedback and focused sampling, the
selected sampler on both tasks. The tests
against GG-TL, fixed in the studies, are in tab_imgggfb.tex.
"""
import json
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from a10_tables import BN, CF, CO, CU, GF, GG, GU, LABEL, LB400, holm, mn, sgn, welch          # noqa: E402
import main_figure                                        # noqa: E402

OUT = sys.argv[1]
TASK = (('k49', 'K49', 'i'), ('gtsrb', 'GTSRB', 'j'))
BUD = (50, 100, 200, 500, 1000, 2000)
LABEL = dict(LABEL, gg_th='GG-TH', tmu_tm='TM', fptm='FPTM', tnn='TNN')
ROWS = ((CU, CF, GU, GF), ('gg_tl', 'gg_th', 'grad'), ('tmu_tm', 'fptm', 'tnn'))          # main paper
M = {}

for ds, _, _ in TASK:
    for f in ('a13_tables.py', 'a15_tables.py'):
        subprocess.run([sys.executable, os.path.join(HERE, f), OUT], check=True, env=dict(os.environ, IMG_TASK=ds))
if not all(os.path.exists(os.path.join(OUT, f'{ds}_{k}.json')) for ds, _, _ in TASK for k in ('study', 'cmp')):
    sys.exit('image tasks incomplete, no joint tables')
D = {}
for ds, _, _ in TASK:
    a, b = (json.load(open(os.path.join(OUT, f'{ds}_{k}.json'))) for k in ('study', 'cmp'))
    for m, v in b.items():
        a[m] = {**a.get(m, {}), **v} if isinstance(v, dict) and m != 'knn' else v
    D[ds] = a


def X(ds, m, n, k='f1'):
    q = D[ds].get(m, {}).get(str(n))
    return None if q is None else np.array(q[k])


def against(ds, a, b, k='f1'):
    """{budget: (difference, significant after Holm over the common budgets)}"""
    N = [n for n in BUD if X(ds, a, n) is not None and X(ds, b, n) is not None]
    h = holm([welch(X(ds, a, n, k), X(ds, b, n, k)) for n in N]) <= 0.05
    return {n: (X(ds, a, n, k).mean() - X(ds, b, n, k).mean(), bool(q)) for n, q in zip(N, h)}


def w(name, L):
    open(os.path.join(OUT, name), 'w').write('\n'.join(L + [r'\bottomrule', r'\end{tabular}']) + '\n')


pm = lambda v: f'{v.mean():.1f} $\\pm$ {v.std(ddof=1):.1f}'
sup = lambda d, s: ('$^{+}$' if d > 0 else '$^{-}$') if s else ''

# ---- main paper
L = [r'\begin{tabular}{l' + 'r' * 12 + '}', r'\toprule', ' & ' + ' & '.join(rf'\multicolumn{{6}}{{c}}{{{nm}}}' for _, nm, _ in TASK) + r' \\',
     r'\cmidrule(lr){2-7}\cmidrule(lr){8-13}', 'Model & ' + ' & '.join(str(n) for _ in TASK for n in BUD) + r' \\', r'\midrule']
TOP = {(ds, n): max((m for g in ROWS for m in g if X(ds, m, n) is not None), key=lambda m: X(ds, m, n).mean()) for ds, _, _ in TASK for n in BUD}          # highest mean of a column
for g in ROWS:
    for m in g:
        c = []
        for ds, _, _ in TASK:
            assert D[ds]['sampler'] == {CO: [CF, CF], GG: [GF, GF]}
            t = against(ds, m, GF) if m != GF else {}                                          # marks against the main model
            c += [(r'$^{\dagger}$' if m in ('tmu_tm', 'fptm') else '--') if X(ds, m, n) is None else (r'\textbf{%.1f}' if m == TOP[ds, n] else '%.1f') % X(ds, m, n).mean() + (sup(*t[n]) if n in t else '') for n in BUD]
        L.append(f'{LABEL[m]} & ' + ' & '.join(c) + r' \\')
    L.append(r'\midrule')
for nm, v in (('Logistic regression', [D[ds]['linear']['logreg']['f1'] for ds, _, _ in TASK]), ('Linear SVM', [D[ds]['linear']['linsvm']['f1'] for ds, _, _ in TASK]),
              ('Nearest neighbors', [100 * D[ds]['knn']['test']['f1'] for ds, _, _ in TASK])):
    L.append(nm + ' & ' + ' & '.join(rf'\multicolumn{{6}}{{c}}{{{x:.1f}}}' for x in v) + r' \\')
w('tab_img.tex', L)

# ---- supplement: all metrics with standard deviations
ALL = ('gg_tl', CU, CF, 'cotm', 'cotm_fns', 'cotm_all', GU, GF, 'sgd', 'exact', 'lg', 'lgtm', 'grad')
for ds, _, p in TASK:
    L = [r'\begin{tabular}{ll' + 'r' * 6 + '}', r'\toprule', r'Metric & Model & ' + ' & '.join(str(n) for n in BUD) + r' \\', r'\midrule']
    for met, t in (('f1', 'Macro F1'), ('bacc', 'Balanced acc.'), ('acc', 'Accuracy')):
        for m in ALL:
            L.append((t if m == 'gg_tl' else '') + f' & {LABEL[m]} & ' + ' & '.join('--' if X(ds, m, n) is None else pm(X(ds, m, n, met)) for n in BUD) + r' \\')
        L.append(r'\midrule')
    for m in ('gg_tl', CO, 'grad'):
        L.append(('Literals' if m == 'gg_tl' else '') + f' & {LABEL[m]} & ' + ' & '.join(f'{X(ds, m, n, "lit").mean():.0f}' for n in BUD) + r' \\')
    w({'i': 'tab_imgcells.tex', 'j': 'tab_gtscells.tex'}[p], L)

# ---- supplement: tests of every comparison of the main paper over the six budgets
CMP = ((GF, CF), (GU, CU), (GU, CF), (GU, 'cotm400'), (CF, CU), (GF, GU), (CU, 'cotm'), ('gg_tl', CO), ('gg_tl', GG), ('lg', 'gg_tl'), ('sgd', 'lg'), ('sgd', 'exact'),
       ('lgtm', GG), ('grad', 'gg_tl'), ('grad', GG), ('grad', CO), ('grad', 'gg_th'),
       ('gg_th', 'gg_tl'), ('tmu_tm', 'gg_tl'), ('fptm', 'gg_tl'), ('tnn', 'gg_tl'))
LB = dict(LABEL, cotm400=LB400)
L = [r'\begin{tabular}{lrrrrrrrrrrrr}', r'\toprule', ' & ' + ' & '.join(rf'\multicolumn{{6}}{{c}}{{{nm}}}' for _, nm, _ in TASK) + r' \\',
     r'\cmidrule(lr){2-7}\cmidrule(lr){8-13}', 'Difference & ' + ' & '.join(str(n) for _ in TASK for n in BUD) + r' \\', r'\midrule']
for a_, b_ in CMP:
    t = {ds: against(ds, a_, b_) for ds, _, _ in TASK}
    L.append(f'{LB[a_]} $-$ {LB[b_]} & ' + ' & '.join('--' if n not in t[ds] else sgn(t[ds][n][0]) + ('' if t[ds][n][1] else r'$^{\circ}$') for ds, _, _ in TASK for n in BUD) + r' \\')
    if (a_, b_) in ((CU, 'cotm'), ('gg_tl', GG), ('sgd', 'exact'), ('grad', 'gg_th')) or a_ == 'lgtm':
        L.append(r'\midrule')
w('tab_imgggfb.tex', L)

# ---- supplement: variants at the two tuned budgets, uncorrected tests
L = [r'\begin{tabular}{lrrrr}', r'\toprule', r' & \multicolumn{2}{c}{K49} & \multicolumn{2}{c}{GTSRB} \\', r'\cmidrule(lr){2-3}\cmidrule(lr){4-5}', r'Difference & 200 & 1000 & 200 & 1000 \\', r'\midrule']
for g in (((GU, 'cotm_cotype'), ('cotm_cotype', CU), ('cotm_gg_pair', GU), ('cotm_gg_pair', CU)), (('gg_pair', 'gg_tl'), ('gg_pair', 'fb_cotm'), ('gg_pair', 'fb_cotm0'), ('gg_tl', 'fb_cotm'), ('gg_tl', 'fb_cotm0'))):
    for a_, b_ in g:
        c = [(X(ds, a_, n), X(ds, b_, n)) for ds, _, _ in TASK for n in (200, 1000)]
        L.append(f'{LABEL[a_]} $-$ {LABEL[b_]} & ' + ' & '.join(sgn(a.mean() - b.mean()) + ('' if welch(a, b) < 0.05 else r'$^{\circ}$') for a, b in c) + r' \\')
    if g[0][0] != 'gg_pair':
        L.append(r'\midrule')
w('tab_imgone.tex', L)

# ---- supplement: comparison models with standard deviations, balanced accuracy and settings
SET = {'gg_th': ('s', 'lr', 'H'), 'tnn': ('lr', 'H'), 'tmu_tm': ('s', 'Tm'), 'fptm': ('T', 'S', 'L', 'LF')}
L = [r'\begin{tabular}{lllrrrrr}', r'\toprule', r'Task & Model & $n$ & Clauses & Macro F1 & Balanced acc. & Accuracy & Setting \\', r'\midrule']
for i, (ds, nm, _) in enumerate(TASK):
    for j, m in enumerate(SET):
        N = [n for n in BUD if X(ds, m, n) is not None]
        for n in N:
            q = D[ds][m][str(n)]
            L.append(' & '.join([nm if j == 0 and n == N[0] else '', LABEL[m] if n == N[0] else '', str(n), str(q['clauses']) if m != 'tnn' else '--',
                                 *(pm(X(ds, m, n, k)) for k in ('f1', 'bacc', 'acc')), ', '.join(f'{q["setting"][k]:g}' for k in SET[m])]) + r' \\')
        if (i, m) != (1, 'fptm'):
            L.append(r'\midrule' if m == 'fptm' else r'\cmidrule(l){2-8}')
w('tab_imgcmp.tex', L)

# ---- macros
for ds, _, p in TASK:
    for k in ('f1', 'bacc'):
        for a, b in [('gg_tl', m) for m in ('gg_th', 'tnn', 'tmu_tm', 'fptm', GG, CO, 'lgtm')] + [(GG, CO), (GU, CU), (GU, CF), (GU, 'cotm'), (CU, 'cotm'), (CF, CU), (GF, GU), ('lgtm', CO), ('lgtm', GG), (GG, 'fptm'), (GG, 'tnn')] + [('grad', m) for m in ('gg_tl', CO, GG, 'sgd', 'gg_th', 'lgtm', 'tnn', 'fptm')]:
            t = against(ds, a, b, k)
            q = p + 'x' + mn(a) + 'vs' + mn(b) + ('' if k == 'f1' else k)
            M[q + 'win'], M[q + 'loss'], M[q + 'cells'] = (str(sum(s and d > 0 for d, s in t.values())), str(sum(s and d < 0 for d, s in t.values())), str(len(t)))
            v = [d for d, _ in t.values()]
            M[q + 'mean'] = f'{np.mean(v):.1f}'
            M[q + 'minabs'], M[q + 'maxabs'] = f'{min(map(abs, v)):.1f}', f'{max(map(abs, v)):.1f}'
            hi = [abs(d) for n, (d, _) in t.items() if n >= 200]
            M[q + 'himin'], M[q + 'himax'] = f'{min(hi):.1f}', f'{max(hi):.1f}'                  # from 200 clauses
            for n, (d, s) in t.items():
                M[q + BN[n]], M[q + BN[n] + 'abs'], M[q + BN[n] + 'sig'] = sgn(d), f'{abs(d):.1f}', 'yes' if s else 'no'
    for m in ('gg_th', 'tnn', 'tmu_tm', 'fptm', GG, CO, 'lgtm'):
        for n in BUD:
            if X(ds, m, n) is not None:
                M[f'{p}x{mn(m)}{BN[n]}mean'] = f'{X(ds, m, n).mean():.1f}'
                M[f'{p}x{mn(m)}{BN[n]}bacc'] = f'{X(ds, m, n, "bacc").mean():.1f}'
    # memory of GG-TH over that of GG-TL: include masks and ternary weights, offsets neglected
    d_, m_ = {'k49': (784, 49), 'gtsrb': (1024, 43)}[ds]
    q = [(2 * d_ * n + 2 * n * D[ds]['gg_th'][str(n)]['setting']['H'] + 2 * D[ds]['gg_th'][str(n)]['setting']['H'] * m_) / (2 * d_ * n + 2 * n * m_) for n in BUD]
    print(ds, 'memory GG-TH / GG-TL', [round(x, 2) for x in q]); MEM = globals().setdefault('MEM', []); MEM += q
    kn = D[ds]['knn']
    for k in ('f1', 'bacc', 'acc'):
        M[p + 'xknn' + k.replace('1', 'one')] = f'{100 * kn["test"][k]:.1f}'
        for m in ('gg_tl', CO):
            M[p + 'x' + mn(m) + 'knn' + k.replace('1', 'one')] = f'{abs(X(ds, m, 2000, k).mean() - 100 * kn["test"][k]):.1f}'
    M[p + 'xknnk'], M[p + 'xknnw'] = str(kn['best']['k']), kn['best']['weights']
    M[p + 'xtune'], M[p + 'xfinal'] = (f'{D[ds][k]:,}'.replace(',', '{,}') for k in ('tuning_runs', 'final_runs'))
    for m in ('gg_tl', CO, GG, 'sgd'):
        for n in BUD:
            M[f'{p}x{mn(m)}{BN[n]}acc'] = f'{X(ds, m, n, "acc").mean():.1f}'
    M.update(json.load(open(os.path.join(OUT, ds + '_macros.json'))) if ds == 'k49' else
             {k if k != '_datarow' else '_datarow2': v for k, v in json.load(open(os.path.join(OUT, ds + '_macros.json'))).items()})
    # CoTM with GG feedback and 150 epochs against the CoTM with 400 epochs, and against the CoTM with focused sampling
    for nm, b in (('ggfbcap', 'cotm400'),):
        t = against(ds, GU, b)
        v = [d for d, _ in t.values()]
        M[p + 'x' + nm + 'min'], M[p + 'x' + nm + 'max'], M[p + 'x' + nm + 'hw'] = f'{min(v):.1f}', f'{max(v):.1f}', str(sum(s and d > 0 for d, s in t.values()))
        print(ds, nm, {n: (round(d, 2), s) for n, (d, s) in t.items()})
for ds, _, p in TASK:                                                                        # CoTM with GG feedback minus the better linear model, from 500 clauses
    _b = max(D[ds]['linear'][k]['f1'] for k in ('logreg', 'linsvm'))
    _v = {m: [X(ds, m, n).mean() - _b for n in BUD if n >= 500] for m in (GG, CO, 'gg_tl')}
    assert min(min(v) for v in _v.values()) > 0
    M[p + 'xcotmgglinmin'], M[p + 'xcotmgglinmax'] = f"{min(_v[GG]):.1f}", f"{max(_v[GG]):.1f}"
v = [x for ds, _, _ in TASK for x in against(ds, 'gg_tl', GG).values()]          # GG-TL against the CoTM with GG feedback, both tasks
M['xggctwin'], M['xggctloss'], M['xggctneg'] = str(sum(s and d > 0 for d, s in v)), str(sum(s and d < 0 for d, s in v)), str(sum(d < 0 for d, s in v))
W_ = {}                                                                                      # main comparison, selected sampler
for ds, _, p in TASK:
    f = against(ds, GG, CO)
    W_[p] = [d for d, s in f.values() if s and d > 0]
    M[p + 'xwinn'], M[p + 'xwinmin'], M[p + 'xwinmax'], M[p + 'xlossn'] = str(len(W_[p])), f'{min(W_[p]):.1f}', f'{max(W_[p]):.1f}', str(sum(s and d < 0 for d, s in f.values()))
    print(ds, 'main comparison', {n: (round(d, 2), s) for n, (d, s) in f.items()})
M['xwinn'], M['xwinmin'], M['xwinmax'], M['xlossn'] = str(sum(map(len, W_.values()))), f'{min(map(min, W_.values())):.1f}', f'{max(map(max, W_.values())):.1f}', str(sum(int(M[p + 'xlossn']) for p in W_))
v = [x for ds, _, _ in TASK for x in against(ds, 'grad', 'gg_th').values()]
M['xgrthneg'], M['xgrthloss'] = str(sum(d < 0 for d, s in v)), str(sum(s and d < 0 for d, s in v))
print('GG-TL - CoTM with GG', M['xggctwin'], M['xggctloss'], M['xggctneg'], 'grad - GG-TH', M['xgrthneg'], M['xgrthloss'])
M['xthmemmin'], M['xthmemmax'] = f'{min(MEM):.1f}', f'{max(MEM):.1f}'
M['xggthbest'] = str(sum(X(ds, 'gg_th', n).mean() > max(X(ds, m, n).mean() for m in (GG, 'gg_tl')) for ds, _, _ in TASK for n in BUD))        # combinations in which GG-TH is the best GG model of tab_img
_w = sorted(d for v in W_.values() for d in v)
M['xwinsecond'] = f'{_w[-2]:.1f}'                                                            # second largest significant gain
M['jxggunififty'] = f"{X('gtsrb', GG, 50).mean() - X('gtsrb', CU, 50).mean():.1f}"          # GTSRB, 50 clauses, against uniform sampling
# half the clauses: CoTM with GG feedback with n clauses minus CoTM with 2n, all four doublings of the budgets, eight tasks, interval over the tasks
import a10_tables                                                                            # noqa: E402
HB = [(50, 100), (100, 200), (500, 1000), (1000, 2000)]
H = [[X(ds, GG, a).mean() - X(ds, CO, b).mean() for a, b in HB] for ds, _, _ in TASK]
H = [[a10_tables.X(GG, ds, a).mean() - a10_tables.X(CO, ds, b).mean() for a, b in HB] for ds in a10_tables.C.DS_ES] + H
_m = np.mean(H, 1); _h = a10_tables.ST.t.ppf(0.975, len(_m) - 1) * _m.std(ddof=1) / len(_m) ** 0.5
M['xhalfmean'], M['xhalfpos'], M['xhalfn'] = f'{_m.mean():.1f}', str(int(np.sum(np.array(H) > 0))), str(np.size(H))
M['xhalfci'] = ' to '.join((f'{x:.1f}' if x >= 0 else f'$-${abs(x):.1f}') + r'\%' for x in (_m.mean() - _h, _m.mean() + _h))
print('half the clauses', M['xhalfmean'], M['xhalfci'], M['xhalfpos'], M['xhalfn'])
_h = np.array(H); _nm = [nm for _, nm in main_figure.TEXT] + [nm for _, nm, _ in TASK]
for k, (i, j) in (('lo', np.unravel_index(_h.argmin(), _h.shape)), ('hi', np.unravel_index(_h.argmax(), _h.shape))):
    M['xhalf' + k], M['xhalf' + k + 'at'] = sgn(_h[i, j]), f'{_nm[i]}, {HB[j][0]} against {HB[j][1]} clauses'
# ranges over both tasks: GG feedback in the CoTM (six budgets), variants (200 and 1000 clauses)
for nm, a, b in (('ggfb', GU, CU), ('ggfbcap', GU, 'cotm400'), ('icotype', GU, 'cotm_cotype'), ('cotype', 'gg_tl', 'cotype'), ('sign', 'gg_tl', 'sign'), ('imgpair', GU, 'cotm_gg_pair'), ('imgggpair', 'gg_tl', 'gg_pair')):
    v = [d for ds, _, _ in TASK for d, _ in against(ds, a, b).values()]
    assert len(v) == (12 if nm in ('ggfb', 'ggfbcap') else 4), (nm, v)
    if min(v) <= 0:
        print('warning: a difference has the opposite sign to the paper', nm, v)
    M[f'x{nm}min'], M[f'x{nm}max'] = f'{min(v):.1f}', f'{max(v):.1f}'
subprocess.run([sys.executable, os.path.join(HERE, 'clause_figure.py'), OUT], check=True)
main_figure.draw(OUT, [(ds, nm) for ds, nm, _ in TASK], X)
M.update(json.load(open(os.path.join(OUT, 'clause_macros.json'))))


def tmu_check():
    """A18 to A20: classifier of the TMU library with 200 clauses, at the setting selected for the CoTM with one draw and tuned separately, on GTSRB with seeds
    2 to 4, 5 to 8 and 2 to 8, against the CoTM with separate draws (A21). Welch's test, uncorrected."""
    root = os.path.dirname(HERE)
    if not all(os.path.exists(os.path.join(root, 'results_rev1', f'{q}_logs', 'tmu_cotm.jsonl.gz')) for q in ('a18', 'a19', 'a20')):
        print('A18 to A20: packed logs missing, no table of the TMU check')
        return
    fp = lambda p: r'$<$0.001' if p < 0.001 else f'{p:.3f}'                              # noqa: E731
    L = [r'\begin{tabular}{lllrrrrr}', r'\toprule', r'Dataset & Setting ($s$, $T/n$) & Seeds & TMU CoTM & CoTM, uniform & $p$ & CoTM with GG, uniform & $p$ \\', r'\midrule']
    for ds, nm, px in TASK:
        subprocess.run([sys.executable, os.path.join(root, 'experiments', 'a18.py'), 'report', OUT], check=True, env=dict(os.environ, IMG_TASK=ds))
        r = json.load(open(os.path.join(OUT, f'{ds}_tmucotm.json')))
        ms = lambda m: '%.1f $\\pm$ %.1f' % (r['mean'][m], r['sd'][m])                       # noqa: E731
        same = r['setting'] == r['tuned']                                                    # one row, the runs count for both
        V = [('setting', 'tuned' if same else 'CoTM, one draw', 'tmu_cotm', 'own', '2--4'), ('tuned', 'tuned', 'tmu_cotm_tuned', 'tuned', '2--4')]
        if 'tmu_cotm_all' in r['mean']:                                                      # A20, at the same setting
            V += [('setting', 'tuned', 'tmu_cotm_new', 'new', '5--8'), ('setting', 'tuned', 'tmu_cotm_all', 'all', '2--8')]
        for k, lab, tag, sfx, sd_ in V:
            t, g = r['tests'][f'cotm_sep - {tag}'], r['tests'][f'cotm_gg - {tag}']
            if k == 'setting' or not same:
                L.append(f"{nm} & {lab}, {r[k]['s']:g}, {r[k]['Tm']:g} & {sd_} & {ms(tag)} & {ms('cotm_sep')} & {fp(t['p'])} & {ms('cotm_gg')} & {fp(g['p'])}" + r' \\')
            q = f'{px}xlib{sfx}'
            M[q], M[q + 'p'], M[q + 'ggp'] = f"{r['mean'][tag]:.1f}", fp(t['p']), fp(g['p'])
            M[q + 'diffabs'], M[q + 'gg'] = f"{abs(t['diff']):.1f}", f"{g['diff']:.1f}"
            M[q + 'sdiff'] = sgn(t['diff'])
            M[q + 'gglo'], M[q + 'gghi'] = (f'{x:.1f}' for x in g['ci95'])
        b = max(('tmu_cotm', 'tmu_cotm_tuned'), key=lambda m: r['mean'][m])              # the setting with the higher test mean
        if 'tmu_cotm_all' in r['mean']:                                                      # A20: the result with all seven seeds counts
            b = 'tmu_cotm_all'
        M[f'{px}xlibbest'], M[f'{px}xlibbestgg'] = f"{r['mean'][b]:.1f}", f"{r['tests']['cotm_gg - ' + b]['diff']:.1f}"
        _t = r['tests']['cotm_sep - ' + ('tmu_cotm_all' if 'tmu_cotm_all' in r['mean'] else 'tmu_cotm_tuned')]
        M.setdefault('_lib', []).append([-_t['diff'], bool(_t['p'] < 0.05)])             # tuned library minus our CoTM
        os.remove(os.path.join(OUT, f'{ds}_tmucotm.json'))
    w('tab_tmuimg.tex', L)


tmu_check()
json.dump(M, open(os.path.join(OUT, 'image_macros.json'), 'w'), indent=0)
