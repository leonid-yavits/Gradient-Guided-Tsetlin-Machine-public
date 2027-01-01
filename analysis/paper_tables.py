"""LaTeX tables, number macros and the budget figure of the paper, generated from the run logs.

  python analysis/paper_tables.py <out_dir>

Reads the logs of all studies (results_es, results_tmu and results_rev1).
Writes <out_dir>/tab_data.tex, tab_f1.tex, tab_pairs.tex, tab_round.tex, tab_tmu.tex, tab_sparsity.tex,
results_macros.tex and fig_budget.{pdf,png}. Every number in these files is computed here; none is typed by hand.
"""
import io
import contextlib
import glob
import json
import os
import sys

import numpy as np

OUT = os.path.abspath(next(a for a in sys.argv[1:] if not a.startswith('--')))
HERE = os.path.dirname(os.path.abspath(__file__))
sys.argv = [sys.argv[0]]                                  # report_es parses its own arguments
with contextlib.redirect_stdout(io.StringIO()):
    sys.path.insert(0, HERE)
    import report_es as R                                 # noqa: E402  (also refreshes summary.md)
import config as C                                        # noqa: E402
import es                                                 # noqa: E402
sys.path.insert(0, os.path.join(HERE, '..', 'experiments'))
import tmu_check as TC                                    # noqa: E402

import matplotlib                                         # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt                           # noqa: E402
import matplotlib.ticker as tk                            # noqa: E402
from matplotlib.gridspec import GridSpec                  # noqa: E402
from matplotlib.lines import Line2D                       # noqa: E402

DSN = {'wos': 'WOS', 'alerce': 'ALeRCE', 'r52': 'R52', 'sector': 'Sector', 'rcv1': 'RCV1', 'news20': '20NG'}
NAME = {'gg_lintern': 'GG-TL', 'gg_linr': 'GG-TL$_\\mathrm{R}$', 'gg_hidtern': 'GG-TH', 'cotm': 'CoTM, one draw', 'tmu_tm': 'TM', 'fptm': 'FPTM', 'tnn': 'TNN'}
COLS = ('gg_lintern', 'gg_linr', 'gg_hidtern', 'cotm', 'tmu_tm', 'fptm', 'tnn')
MAC = {}
ALIAS = {'wos': 'wos', 'alerce': 'alerce', 'r52': 'reuters', 'sector': 'sector', 'rcv1': 'rcv', 'news20': 'news'}


def mac(name, val):
    """LaTeX macro \\r<name>. Command names must consist of letters only."""
    for k, v in ALIAS.items():
        name = name.replace(k, v) if k != v else name
    assert name.isalpha() and (name not in MAC or MAC[name] == (val.replace('-', '$-$') if val.startswith('-') else val)), name
    MAC[name] = val.replace('-', '$-$') if val.startswith('-') else val


# ------------------------------------------------------------------ TMU runs
def tmu_runs(phase, model, ds, n, cfg):
    r = []
    for s in C.SEEDS:
        x = R.at_best(TC.ofile(phase, model, ds, n, cfg, s))
        if x:
            r.append(x)
    return r if len(r) == len(C.SEEDS) else []


TM_DUP = []                                               # (ds, n) cells that repeat an earlier TM experiment
for ds in C.DS_ES:
    seen = set()
    for n in C.BUDGETS:
        try:
            cfg = TC.best_cfg('tmu_tm', ds, n)
        except Exception:
            continue
        key = (C.cpc(ds, n), tuple(sorted(cfg.items())))
        if key in seen:                                   # same clauses per class and setting as a smaller budget:
            TM_DUP.append((ds, n))                        # the same experiment, listed once (as for FPTM)
            continue
        seen.add(key)
        r = tmu_runs('final', 'tmu_tm', ds, n, cfg)
        if r:
            cl = C.cpc(ds, n) * C.M[ds]
            R.rows.setdefault((ds, 'tmu_tm'), []).append(dict(n=n, clauses=cl, cfg=cfg, r=r, bits=2 * C.O[ds] * cl,
                                                             lit=np.mean([q['mean_literals'] for q in r]),
                                                             ep=np.mean([q['best_epoch'] for q in r]),
                                                             f1=R.ms(r, 'test_f1')))


def near(ds, n):
    """Budget nearest, on a logarithmic scale, to the actual clause count m * n_c of the TM and FPTM at nominal budget n."""
    return min(C.BUDGETS, key=lambda b: abs(np.log(b / (C.cpc(ds, n) * C.M[ds]))))


for ds in C.DS_ES:
    for m_ in ('fptm', 'tmu_tm'):
        for x_ in R.rows.get((ds, m_), []):
            x_['n'] = near(ds, x_['n'])
        assert len({x_['n'] for x_ in R.rows.get((ds, m_), [])}) == len(R.rows.get((ds, m_), []))


def f1(ds, m, n, key='test_f1'):
    x = R.get(ds, m, n)
    return None if x is None else R.ms(x['r'], key)


def pval(ds, a, b, n, key='test_f1'):
    xa, xb = R.get(ds, a, n), R.get(ds, b, n)
    if xa is None or xb is None:
        return float('nan')
    return R.welch(R.ms(xa['r'], key)[2], R.ms(xb['r'], key)[2])


def w(name, text):
    open(os.path.join(OUT, name), 'w').write(text)


# ------------------------------------------------------------------ Table: datasets
L = [r'\begin{tabular}{lrrrrrrr}', r'\toprule',
     r'Dataset & Bits $D$ & Classes $m$ & Train & Val. & Test & Smallest / largest class & Active bits \\', r'\midrule']
for ds in C.DS_ES:
    from ggth.data import load_prepared
    D = load_prepared(ds)
    (Xtr, ytr), (Xva, yva), (Xte, yte) = D['train'], D['val'], D['test']
    cnt = np.bincount(ytr, minlength=D['m'])
    L.append(f'{DSN[ds]} & {Xtr.shape[1]:,} & {D["m"]} & {len(ytr):,} & {len(yva):,} & {len(yte):,} & '
             f'{cnt.min():,} / {cnt.max():,} & {Xtr.sum(1).mean():.1f} \\\\'.replace(',', '{,}'))
L += [r'\bottomrule', r'\end{tabular}']
w('tab_data.tex', '\n'.join(L) + '\n')
_c = '\n'.join(L).replace('Bits $D$ & Classes $m$', '$D$ & $m$').replace('Smallest / largest class', 'Class size').replace('Active bits', 'Active')
w('tab_datac.tex', _c + '\n')


# ------------------------------------------------------------------ Table: macro F1 for all models
def fmt_cell(ds, m, n, ref='gg_lintern'):
    v = f1(ds, m, n)
    if v is None:
        return '--'
    s = f'{v[0]:.1f}'
    if m != ref:
        p = pval(ds, m, ref, n)
        if p < 0.05:
            s += r'$^{+}$' if v[0] > f1(ds, ref, n)[0] else r'$^{-}$'
    return s


L = [r'\begin{tabular}{ll' + 'r' * len(COLS) + '}', r'\toprule',
     r'Dataset & $n$ & ' + ' & '.join(NAME[m] for m in COLS) + r' \\', r'\midrule']
for i, ds in enumerate(C.DS_ES):
    for j, n in enumerate(C.BUDGETS):
        vals = {m: f1(ds, m, n) for m in COLS}
        best = max(v[0] for v in vals.values() if v is not None)
        cells = []
        for m in COLS:
            c = fmt_cell(ds, m, n)
            if vals[m] is not None and abs(vals[m][0] - best) < 1e-9:
                c = r'\textbf{' + c.split('$')[0] + '}' + c[len(c.split('$')[0]):]
            cells.append(c)
        L.append((DSN[ds] if j == 0 else '') + f' & {n} & ' + ' & '.join(cells) + r' \\')
    if i < len(C.DS_ES) - 1:
        L.append(r'\midrule')
L += [r'\bottomrule', r'\end{tabular}']
w('tab_f1.tex', '\n'.join(L) + '\n')


# ------------------------------------------------------------------ Table: pairwise summary per dataset
def pair(a, b, ds):
    d, win, loss = [], 0, 0
    for n in C.BUDGETS:
        va, vb = f1(ds, a, n), f1(ds, b, n)
        if va is None or vb is None:
            continue
        d.append(va[0] - vb[0])
        p = R.welch(va[2], vb[2])
        win += int(p < 0.05 and va[0] > vb[0])
        loss += int(p < 0.05 and va[0] < vb[0])
    return d, win, loss


PAIRS = [('gg_lintern', 'cotm'), ('gg_hidtern', 'cotm'), ('gg_lintern', 'tmu_tm'), ('cotm', 'tmu_tm'), ('gg_hidtern', 'gg_lintern'),
         ('gg_lintern', 'fptm'), ('gg_lintern', 'tnn'), ('gg_hidtern', 'tmu_tm'), ('gg_hidtern', 'fptm'), ('gg_hidtern', 'tnn'),
         ('gg_linr', 'gg_lintern'), ('gg_linr', 'gg_hidtern'), ('gg_linr', 'cotm'), ('gg_linr', 'tmu_tm'), ('gg_linr', 'fptm'), ('gg_linr', 'tnn')]
L = [r'\begin{tabular}{l' + 'r' * len(C.DS_ES) + 'r}', r'\toprule',
     r'Comparison & ' + ' & '.join(DSN[d] for d in C.DS_ES) + r' & Sig.\ \\', r'\midrule']
for a, b in PAIRS:
    cells, W, Lo, N = [], 0, 0, 0
    for ds in C.DS_ES:
        d, win, loss = pair(a, b, ds)
        if not d:
            cells.append('--')
            continue
        cells.append(f'{np.mean(d):+.1f} ({win}/{loss})'.replace('-', '$-$'))
        W, Lo, N = W + win, Lo + loss, N + len(d)
        mac(f'pair{a}{b}{ds}'.replace('_', ''), f'{np.mean(d):+.1f}'.replace('-', '$-$'))
    L.append(f'{NAME[a]} $-$ {NAME[b]} & ' + ' & '.join(cells) + f' & {W}/{Lo} of {N}' + r' \\')
    mac(f'pair{a}{b}win'.replace('_', ''), str(W))
    mac(f'pair{a}{b}loss'.replace('_', ''), str(Lo))
    mac(f'pair{a}{b}cells'.replace('_', ''), str(N))
L += [r'\bottomrule', r'\end{tabular}']
w('tab_pairs.tex', '\n'.join(L) + '\n')

# Range of the GG-TL gain over CoTM, over all cells
g = [f1(ds, 'gg_lintern', n)[0] - f1(ds, 'cotm', n)[0] for ds in C.DS_ES for n in C.BUDGETS
     if f1(ds, 'gg_lintern', n) and f1(ds, 'cotm', n)]
mac('tlcotmmin', f'{min(g):.1f}')
mac('tlcotmmax', f'{max(g):.1f}')
mac('tlcotmmean', f'{np.mean(g):.1f}')
mac('tlcotmpos', str(sum(x > 0 for x in g)))


# GG-TL_R against GG-TL, split by budget
for lo, hi, tag in ((0, 200, 'small'), (500, 10 ** 9, 'large')):
    W = Lo = N = 0
    for ds in C.DS_ES:
        for n in C.BUDGETS:
            if not lo <= n <= hi:
                continue
            va, vb = f1(ds, 'gg_linr', n), f1(ds, 'gg_lintern', n)
            if va is None or vb is None:
                continue
            p = R.welch(va[2], vb[2])
            W, Lo, N = W + int(p < 0.05 and va[0] > vb[0]), Lo + int(p < 0.05 and va[0] < vb[0]), N + 1
    mac(f'rnd{tag}win', str(W))
    mac(f'rnd{tag}loss', str(Lo))
    mac(f'rnd{tag}cells', str(N))

# Multi-class TM: settings selected on the lower or upper edge of the grid
sa = sorted({c['s'] for c in TC.GRID})
ta = sorted({c['Tm'] for c in TC.GRID})
bs = bt = na = 0
for ds in C.DS_ES:
    for a in (200, 1000):
        c = TC.best_cfg('tmu_tm', ds, a)
        na += 1
        bs += int(c['s'] in (sa[0], sa[-1]))
        bt += int(c['Tm'] in (ta[0], ta[-1]))
mac('tmedges', str(bs))
mac('tmedget', str(bt))
mac('tmanchors', str(na))

# ------------------------------------------------------------------ Table: post-hoc rounding at n = 1000
L = [r'\begin{tabular}{lrrrr}', r'\toprule',
     r'Dataset & GG-linear, real & GG-linear, rounded & GG-TL & GG-TH \\', r'\midrule']
for ds in C.DS_ES:
    x = R.get(ds, 'gg_lin', 1000)
    if x is None:
        continue
    rk = next(k for k in x['r'][0] if k.startswith('test_f1') and 'round' in k)
    a, b = R.ms(x['r'], 'test_f1'), R.ms(x['r'], rk)
    t, h = f1(ds, 'gg_lintern', 1000), f1(ds, 'gg_hidtern', 1000)
    pm = lambda v: f'{v[0]:.1f} $\\pm$ {v[1]:.1f}'
    L.append(f'{DSN[ds]} & {pm(a)} & {pm(b)} & {pm(t)} & {pm(h)} \\\\')
    mac(f'round{ds}', f'{a[0] - b[0]:.1f}')
    mac(f'roundtl{ds}', f'{t[0] - b[0]:+.1f}'.replace('-', '$-$'))
L += [r'\bottomrule', r'\end{tabular}']
w('tab_round.tex', '\n'.join(L) + '\n')

# ------------------------------------------------------------------ Table: CoTM implementation check
L = [r'\begin{tabular}{lrlrrr}', r'\toprule',
     r'Dataset & $n$ & Setting ($s$, $T/n$) & CoTM, one draw & CoTM, TMU & $p$ \\', r'\midrule']
nchk, nsig, nbet = 0, 0, 0
for ds in C.DS_ES:
    for n in TC.CHECK[ds]:
        cfg = TC.ours_cotm_cfg(ds, n)
        r = tmu_runs('check', 'tmu_cotm', ds, n, cfg)
        o = f1(ds, 'cotm', n)
        if not r or o is None:
            L.append(f'{DSN[ds]} & {n} & {cfg["s"]}, {cfg["Tm"]} & {o[0]:.1f} $\\pm$ {o[1]:.1f} & running & \\\\')
            continue
        t = R.ms(r, 'test_f1')
        p = R.welch(o[2], t[2])
        nchk += 1
        nsig += int(p < 0.05 and o[0] < t[0])
        nbet += int(p < 0.05 and o[0] > t[0])
        L.append(f'{DSN[ds]} & {n} & {cfg["s"]}, {cfg["Tm"]} & {o[0]:.1f} $\\pm$ {o[1]:.1f} & '
                 f'{t[0]:.1f} $\\pm$ {t[1]:.1f} & ' + ('$<$0.001' if p < 0.001 else f'{p:.3f}') + ' \\\\')
L += [r'\bottomrule', r'\end{tabular}']
w('tab_tmu.tex', '\n'.join(L) + '\n')
mac('tmuchecked', str(nchk))
mac('tmuoursworse', str(nsig))
mac('tmuoursbetter', str(nbet))
# TMU runs resumed from a checkpoint after an interruption
_tj = [os.path.join(dp, f) for dp, _, fs in os.walk(TC.RES) for f in fs if f.endswith('.json')]
_tj += [f for f in glob.glob(os.path.join(C.ROOT, 'results_rev1', '**', '*.json'), recursive=True)
        if not os.path.relpath(f, C.ROOT).split(os.sep)[1].startswith(('a15', 'a16', 'a17', 'a18', 'a19', 'a20'))          # image tasks: raw logs
        and str(json.load(open(f)).get('model', '')).startswith('tmu_') and json.load(open(f)).get('done')]
mac('tmuruns', str(len(_tj)))
mac('tmuresumed', str(sum(bool(json.load(open(f)).get('resumed_after')) for f in _tj)))


# ------------------------------------------------------------------ Table: clause length and memory
SP = ('gg_lintern', 'gg_linr', 'gg_hidtern', 'cotm', 'tmu_tm', 'fptm')
L = [r'\begin{tabular}{lr' + 'r' * len(SP) + r'r}', r'\toprule',
     r'Dataset & $n$ & ' + ' & '.join(NAME[m] for m in SP) + r' & Literals $2D$ \\', r'\midrule']
for ds in C.DS_ES:
    for n in (200, 1000):
        cells = []
        for m in SP:
            x = R.get(ds, m, n)
            cells.append('--' if x is None else f'{x["lit"]:.0f}')
        L.append(f'{DSN[ds]} & {n} & ' + ' & '.join(cells) + f' & {2 * C.O[ds]:,}'.replace(',', '{,}') + r' \\')
L += [r'\bottomrule', r'\end{tabular}']
w('tab_sparsity.tex', '\n'.join(L) + '\n')

# Clause length: GG-TL against CoTM at the same budget
fewer = [(R.get(ds, 'gg_lintern', n)['lit'], R.get(ds, 'cotm', n)['lit']) for ds in C.DS_ES for n in C.BUDGETS
         if R.get(ds, 'gg_lintern', n) and R.get(ds, 'cotm', n)]
mac('litfewer', str(sum(a < b for a, b in fewer)))
mac('litcells', str(len(fewer)))


# Cells where GG-TL clauses are not shorter than CoTM clauses
exc = [(ds, n) for ds in C.DS_ES for n in C.BUDGETS if R.get(ds, 'gg_lintern', n) and R.get(ds, 'cotm', n)
       and R.get(ds, 'gg_lintern', n)['lit'] >= R.get(ds, 'cotm', n)['lit']]
mac('litexc', '; '.join(f'{DSN[d]}, $n={n}$' for d, n in exc) if exc else 'none')
mac('tmdup', str(len(TM_DUP)))


# ------------------------------------------------------------------ Tables: other metrics (appendix)
def metric_table(key, fname):
    L = [r'\begin{tabular}{ll' + 'r' * len(COLS) + '}', r'\toprule',
         r'Dataset & $n$ & ' + ' & '.join(NAME[m] for m in COLS) + r' \\', r'\midrule']
    for i, ds in enumerate(C.DS_ES):
        for j, n in enumerate(C.BUDGETS):
            vals = {m: f1(ds, m, n, key) for m in COLS}
            best = max(v[0] for v in vals.values() if v is not None)
            cells = []
            for m in COLS:
                v = vals[m]
                if v is None:
                    cells.append('--')
                    continue
                c = f'{v[0]:.1f}'
                if m != 'gg_lintern':
                    ref = vals['gg_lintern']
                    if R.welch(v[2], ref[2]) < 0.05:
                        c += r'$^{+}$' if v[0] > ref[0] else r'$^{-}$'
                if abs(v[0] - best) < 1e-9:
                    c = r'\textbf{' + c.split('$')[0] + '}' + c[len(c.split('$')[0]):]
                cells.append(c)
            L.append((DSN[ds] if j == 0 else '') + f' & {n} & ' + ' & '.join(cells) + r' \\')
        if i < len(C.DS_ES) - 1:
            L.append(r'\midrule')
    L += [r'\bottomrule', r'\end{tabular}']
    w(fname, '\n'.join(L) + '\n')


metric_table('test_bacc', 'tab_bacc.tex')
metric_table('test_acc', 'tab_acc.tex')

# GG-TL against CoTM and TM under the three metrics
MET = (('test_f1', 'Macro F1'), ('test_bacc', 'Balanced accuracy'), ('test_acc', 'Accuracy'))
L = [r'\begin{tabular}{ll' + 'r' * len(C.DS_ES) + 'r}', r'\toprule',
     r'Comparison & Metric & ' + ' & '.join(DSN[d] for d in C.DS_ES) + r' & Sig.\ \\', r'\midrule']
for a, b in (('gg_lintern', 'cotm'), ('gg_lintern', 'tmu_tm')):
    for k, (key, lab) in enumerate(MET):
        cells, W, Lo, N, pos = [], 0, 0, 0, 0
        for ds in C.DS_ES:
            d, win, loss = [], 0, 0
            for n in C.BUDGETS:
                va, vb = f1(ds, a, n, key), f1(ds, b, n, key)
                if va is None or vb is None:
                    continue
                d.append(va[0] - vb[0])
                p = R.welch(va[2], vb[2])
                win += int(p < 0.05 and va[0] > vb[0])
                loss += int(p < 0.05 and va[0] < vb[0])
            cells.append(f'{np.mean(d):+.1f} ({win}/{loss})'.replace('-', '$-$'))
            W, Lo, N, pos = W + win, Lo + loss, N + len(d), pos + sum(x > 0 for x in d)
        mk = {'test_f1': 'mf', 'test_bacc': 'bacc', 'test_acc': 'acc'}[key]
        mac(f'met{a}{b}{mk}'.replace('_', '') + 'pos', str(pos))
        mac(f'met{a}{b}{mk}'.replace('_', '') + 'win', str(W))
        mac(f'met{a}{b}{mk}'.replace('_', '') + 'loss', str(Lo))
        L.append((f'{NAME[a]} $-$ {NAME[b]}' if k == 0 else '') + f' & {lab} & ' + ' & '.join(cells) +
                 f' & {W}/{Lo} of {N}' + r' \\')
    L.append(r'\midrule')
L = L[:-1] + [r'\bottomrule', r'\end{tabular}']
w('tab_metrics.tex', '\n'.join(L) + '\n')


# ------------------------------------------------------------------ Table: selected settings on a grid edge
def edges(grid, cfg):
    out = []
    for ax in ('s', 'lr', 'Tm', 'H'):
        vals = sorted({g[ax] for g in grid if ax in g and g[ax]})
        if len(vals) < 3 or not cfg.get(ax):
            continue
        nm = {'s': '$s', 'lr': '$\\eta', 'Tm': '$T/n', 'H': '$H'}[ax]
        if cfg[ax] == vals[0]:
            out.append(nm + '{\\downarrow}$')
        elif cfg[ax] == vals[-1]:
            out.append(nm + '{\\uparrow}$')
    return out


AXN = {'s': '$s$', 'lr': 'lr', 'Tm': '$T/n$'}
L = [r'\begin{tabular}{l' + 'l' * len(C.DS_ES) + '}', r'\toprule',
     r'Model & ' + ' & '.join(DSN[d] for d in C.DS_ES) + r' \\', r'\midrule']
nedge = {}
for m in ('gg_lintern', 'gg_linr', 'gg_hidtern', 'cotm', 'tnn', 'tmu_tm'):
    cells = []
    for ds in C.DS_ES:
        parts = []
        for a in (200, 1000):
            if m == 'tmu_tm':
                e = edges(TC.GRID, TC.best_cfg('tmu_tm', ds, a))
            else:
                e = edges(es.GRIDS[m], es.best_cfg(m, ds, a))
            nedge[m] = nedge.get(m, 0) + int(bool(e))
            if e:
                parts.append(f'{a}: ' + ', '.join(e))
        cells.append('; '.join(parts) if parts else '--')
    L.append(NAME[m] + ' & ' + ' & '.join(cells) + r' \\')
L += [r'\bottomrule', r'\end{tabular}']
w('tab_edges.tex', '\n'.join(L).replace('lr$', 'lr$') + '\n')
for m, k in nedge.items():
    mac(f'edge{m}'.replace('_', ''), str(k))


# ------------------------------------------------------------------ Table: training time per epoch at the anchors
def sec_per_epoch(paths, key):
    v = []
    for p in paths:
        try:
            v += [e[key] for e in json.load(open(p))['epochs']]
        except Exception:
            return None
    return np.mean(v) if v else None


def time_paths(m, ds, n):
    if m in ('gg_lintern', 'cotm', 'gg_hidtern', 'tnn'):
        c = es.best_cfg(m, ds, n)
        return [es.ofile('final', m, ds, n, c, s) for s in C.SEEDS], 'sec'
    if m == 'fptm':
        nf = next(b for b in C.fptm_sizes(ds) if C.cpc(ds, b) == C.cpc(ds, n))   # budget at which this size was run
        c = es.fptm_best(ds, nf)
        return [es.ffile('final', ds, nf, c, s) for s in C.SEEDS], 'sec'
    c = TC.best_cfg('tmu_tm', ds, n)
    return [TC.ofile('final', 'tmu_tm', ds, n, c, s) for s in C.SEEDS], 'train_s'


TM_ = ('gg_lintern', 'cotm', 'gg_hidtern', 'tnn', 'tmu_tm', 'fptm')
L = [r'\begin{tabular}{lr' + 'r' * len(TM_) + '}', r'\toprule',
     r'Dataset & $n$ & ' + ' & '.join(NAME[m] for m in TM_) + r' \\', r'\midrule']
for ds in C.DS_ES:
    for n in (200, 1000):
        cells = []
        for m in TM_:
            ps, key = time_paths(m, ds, n)
            v = sec_per_epoch(ps, key) if ps else None
            cells.append('--' if v is None else (f'{v:.1f}' if v < 100 else f'{v:.0f}'))
        L.append(f'{DSN[ds]} & {n} & ' + ' & '.join(cells) + r' \\')
L += [r'\bottomrule', r'\end{tabular}']
w('tab_time.tex', '\n'.join(L) + '\n')

# ================================================================== studies A to G and A2 to A6
# Each analysis is written only when all its runs are finished; otherwise it is skipped with a note.
sys.path.insert(0, os.path.join(HERE, '..', 'experiments'))
import rev1 as RV                                         # noqa: E402
from scipy import stats as ST                             # noqa: E402

REV = os.path.join(C.ROOT, 'results_rev1')
ANCH = (200, 1000)


def runs(paths):
    r = [R.at_best(p) for p in paths]
    return r if r and all(r) else None


def mv(r, key='test_f1'):
    return np.array([q[key] for q in r], dtype=float) * 100


def sig(a, b):
    """'+' or '-' if a differs from b at p < 0.05 (Welch), else ''."""
    p = R.welch(a, b)
    return '' if not p < 0.05 else ('+' if a.mean() > b.mean() else '-')


def pm(v):
    return f'{v.mean():.1f} $\\pm$ {v.std(ddof=1):.1f}'


def fmt(v, mark=''):
    s = f'{v.mean():.1f}'
    return s + (f'$^{{{mark}}}$' if mark else '')


def final_files(model, ds, n, seeds=C.SEEDS):
    """Logs of the final runs. The rerun with a cap of 120 epochs replaces the 60-epoch runs, as in report_es.py."""
    c = es.best_cfg(model, ds, n)
    e = [es.ofile('ext', model, ds, n, c, s) for s in seeds]
    return e if all(os.path.exists(q) for q in e) else [es.ofile('final', model, ds, n, c, s) for s in seeds]


def final_runs(model, ds, n, seeds=C.SEEDS):
    return runs(final_files(model, ds, n, seeds))


def note(x):
    print('rev1:', x)


# ---- F. linear reference models
LIN = {}
for ds in C.DS_ES:
    for mdl in ('logreg', 'linsvm'):
        try:
            d = json.load(open(os.path.join(REV, 'linear', f'{mdl}_{ds}.json')))
            LIN[(ds, mdl)] = (np.array([r['test']['f1'] for r in d['final']]) * 100,
                              np.array([r['test']['bacc'] for r in d['final']]) * 100, d['best'])
        except Exception:
            pass
if len(LIN) == 2 * len(C.DS_ES):
    L = [r'\begin{tabular}{lrrrrl}', r'\toprule',
         r'Dataset & LogReg & Lin.\ SVM & GG-TL & CoTM & Best clause model \\', r'\midrule']
    above, gap = 0, []
    for ds in C.DS_ES:
        best = max(((m, x) for m in ('gg_lintern', 'gg_linr', 'gg_hidtern', 'cotm', 'tmu_tm', 'fptm')
                    for x in R.rows.get((ds, m), [])), key=lambda t: t[1]['f1'][0])
        lin = max(LIN[(ds, 'logreg')][0].mean(), LIN[(ds, 'linsvm')][0].mean())
        above += int(lin > best[1]['f1'][0])
        gap.append(LIN[(ds, 'linsvm')][0].mean() - f1(ds, 'gg_lintern', 2000)[0])
        L.append(f'{DSN[ds]} & {LIN[(ds, "logreg")][0].mean():.1f} & {LIN[(ds, "linsvm")][0].mean():.1f} & '
                 f'{f1(ds, "gg_lintern", 2000)[0]:.1f} & {f1(ds, "cotm", 2000)[0]:.1f} & '
                 f'{best[1]["f1"][0]:.1f} ({NAME[best[0]]}, $n={best[1]["n"]}$)' + r' \\')
    L += [r'\bottomrule', r'\end{tabular}']
    w('tab_linear.tex', '\n'.join(L) + '\n')
    mac('linabove', str(above))
    mac('linggmin', f'{min(gap):.1f}')
    mac('linggmax', f'{max(gap):.1f}'); mac('linggsecond', f'{sorted(gap)[1]:.1f}')
    mac('linggmindata', DSN[C.DS_ES[int(np.argmin(gap))]])
    mac('linlogregpos', str(sum(LIN[(ds, 'logreg')][0].mean() > f1(ds, 'gg_lintern', 2000)[0] for ds in C.DS_ES)))
else:
    note(f'linear baselines incomplete ({len(LIN)} of {2 * len(C.DS_ES)})')

# ---- A. ablations of GG-TL at the anchors (60-epoch FINAL runs of GG-TL as reference)
ABLN = (('fb_cotm', 'Ternary CoTM rule'), ('fb_cotm_s', r'Ternary CoTM rule, $s\ge1$'),
        ('fb_cotm_z', 'Ternary CoTM rule, zeros skipped'), ('no_pfac', r'No factor $1-p_y$'),
        ('no_mag', r'No magnitude $|g|$'), ('no_bias', 'No class offsets'))


def abl_runs(name, ds, a):
    if name in ('fb_cotm_s', 'fb_cotm_z'):   # study A3: s = 1 added (fb_cotm), zero weights skipped (fb_cotm0)
        try:
            c = RV.fbcotm3_best(ds, a) if name == 'fb_cotm_s' else RV.fbcotm0_best(ds, a)
        except Exception:
            return None
        return runs([RV.rfile('abl', 'fb_cotm' if name == 'fb_cotm_s' else 'fb_cotm0', 'final', ds, a, c, s)
                     for s in C.SEEDS])
    if name in ('fb_cotm', 'fb_cotm_a'):     # fb_cotm: selected over studies A and A2; fb_cotm_a: study A only
        try:
            c = RV.fbcotm2_best(ds, a) if name == 'fb_cotm' else RV.fbcotm_best(ds, a)
        except Exception:
            return None
        return runs([RV.rfile('abl', 'fb_cotm', 'final', ds, a, c, s) for s in C.SEEDS])
    else:
        c = es.best_cfg('gg_lintern', ds, a)
    return runs([RV.rfile('abl', name, 'final', ds, a, c, s) for s in C.SEEDS])


ABL_OK = all(abl_runs(nm, ds, a) for nm, _ in ABLN for ds in C.DS_ES for a in ANCH)
if ABL_OK:
    L = [r'\begin{tabular}{l' + 'r' * len(C.DS_ES) + 'r}', r'\toprule',
         r'Variant & ' + ' & '.join(DSN[d] for d in C.DS_ES) + r' & Sig.\ \\', r'\midrule']
    rows_ = [(nm, lab, lambda ds, a, nm=nm: abl_runs(nm, ds, a)) for nm, lab in ABLN]
    rows_.append(('cotm', 'CoTM, one draw (reference)', lambda ds, a: final_runs('cotm', ds, a)))
    for nm, lab, get in rows_:
        cells, W, Lo, N, D = [], 0, 0, 0, []
        for ds in C.DS_ES:
            d, wi, lo = [], 0, 0
            for a in ANCH:
                x, g = mv(get(ds, a)), mv(final_runs('gg_lintern', ds, a))
                d.append(x.mean() - g.mean())
                s = sig(x, g)
                wi, lo = wi + (s == '+'), lo + (s == '-')
            cells.append(f'{np.mean(d):+.1f} ({wi}/{lo})'.replace('-', '$-$'))
            W, Lo, N, D = W + wi, Lo + lo, N + len(d), D + d
        mac(f'abl{nm}'.replace('_', '') + 'win', str(W))
        mac(f'abl{nm}'.replace('_', '') + 'loss', str(Lo))
        mac(f'abl{nm}'.replace('_', '') + 'mean', f'{np.mean(D):+.1f}'.replace('-', '$-$'))  # signed, variant - GG-TL
        mac(f'abl{nm}'.replace('_', '') + 'abs', f'{abs(np.mean(D)):.1f}')
        L.append(f'{lab} & ' + ' & '.join(cells) + f' & {W}/{Lo} of {N}' + r' \\')
        if nm == 'no_bias':
            L.append(r'\midrule')
    # study A only (Tm taken from the CoTM, before study A2)
    D = [mv(abl_runs('fb_cotm_a', ds, a)).mean() - mv(final_runs('gg_lintern', ds, a)).mean() for ds in C.DS_ES
         for a in ANCH]
    mac('ablfbcotmAmean', f'{np.mean(D):+.1f}'.replace('-', '$-$'))
    # Tm of the selected fb_cotm setting relative to the Tm of the CoTM
    tms = [(RV.fbcotm2_best(ds, a)['Tm'], es.best_cfg('cotm', ds, a)['Tm']) for ds in C.DS_ES for a in ANCH]
    mac('ablfbcotmTmsmaller', str(sum(x < y for x, y in tms)))
    # CoTM clause feedback with the GG readout against our CoTM, and the share of the GG-TL - CoTM difference removed
    DG = np.mean([mv(final_runs('gg_lintern', ds, a)).mean() - mv(final_runs('cotm', ds, a)).mean()
                  for ds in C.DS_ES for a in ANCH])
    for nm in ('fb_cotm', 'fb_cotm_s', 'fb_cotm_z'):
        k = nm.replace('_', '')
        W = Lo = 0
        D, DV = [], []
        for ds in C.DS_ES:
            for a in ANCH:
                x, c = mv(abl_runs(nm, ds, a)), mv(final_runs('cotm', ds, a))
                D.append(x.mean() - c.mean())
                DV.append(x.mean() - mv(final_runs('gg_lintern', ds, a)).mean())
                s = sig(x, c)
                W, Lo = W + (s == '+'), Lo + (s == '-')
        mac(f'{k}vscotmwin', str(W))
        mac(f'{k}vscotmloss', str(Lo))
        mac(f'{k}vscotmmean', f'{np.mean(D):+.1f}'.replace('-', '$-$'))  # signed, variant - CoTM
        mac(f'{k}vscotmpos', str(sum(d > 0 for d in D)))
        mac(f'{k}vscotmabs', f'{abs(np.mean(D)):.1f}')
        mac(f'{k}share', f'{100 * -np.mean(DV) / DG:.0f}')                # % of the GG-TL - CoTM difference removed
    mac('ablfbcotmzsone', str(sum(RV.fbcotm0_best(ds, a)['s'] == 1 for ds in C.DS_ES for a in ANCH)))
    mac('ablfbcotmzsedge', str(sum(RV.fbcotm0_best(ds, a)['s'] in (1, 20) for ds in C.DS_ES for a in ANCH)))
    mac('ablfbcotmschg', str(sum(RV.fbcotm3_best(ds, a) != RV.fbcotm2_best(ds, a) for ds in C.DS_ES for a in ANCH)))
    mac('ablfbcotmsone', str(sum(RV.fbcotm2_best(ds, a)['s'] == 1.5 for ds in C.DS_ES for a in ANCH)))
    L += [r'\bottomrule', r'\end{tabular}']
    w('tab_abl.tex', '\n'.join(L) + '\n')
else:
    note('ablations incomplete')

# ---- C and G. CoTM checks at n = 200
B1 = {ds: runs([RV.rfile('batch1', 'cotm', 'final', ds, 200, es.best_cfg('cotm', ds, 200), s) for s in C.SEEDS])
      for ds in RV.BATCH_DS}
TCO = {}
for ds in C.DS_ES:
    try:
        TCO[ds] = runs([RV.tfile('tmucotm', 'tmu_cotm', 'final', ds, 200, RV.tmucotm_best(ds), s) for s in C.SEEDS])
    except Exception:
        TCO[ds] = None
if all(B1.values()):
    for ds in RV.BATCH_DS:
        x, c = mv(B1[ds]), mv(final_runs('cotm', ds, 200))
        mac(f'bone{ds}', f'{x.mean():.1f}')
        mac(f'bsixtyfour{ds}', f'{c.mean():.1f}')
        pv = R.welch(x, c); mac(f'bonep{ds}', '$<$0.01' if pv < 0.01 else f'{pv:.2f}')
        mac(f'boneepoch{ds}', f'{np.mean([q["sec"] for q in B1[ds]]):.0f}' if 'sec' in B1[ds][0] else '--')
    mac('bonesig', str(sum(sig(mv(B1[ds]), mv(final_runs('cotm', ds, 200))) != '' for ds in RV.BATCH_DS)))
    _d = [mv(tmu_runs('check', 'tmu_cotm', ds, 200, TC.ours_cotm_cfg(ds, 200))).mean() - mv(B1[ds]).mean() for ds in RV.BATCH_DS]      # TMU classifier minus our CoTM, both with updates per sample
    assert min(_d) > 0 and len(_d) == 3
    mac('bonetmumin', f'{min(_d):.1f}')
    mac('bonetmumax', f'{max(_d):.1f}')
    _f = os.path.join(C.ROOT, 'results_rev1', 'a22_logs', 'cotm_sep_batch1.jsonl.gz')          # A22, the same with separate draws for the feedback and the votes
    if os.path.exists(_f):
        import gzip
        _s = {}
        with gzip.open(_f, 'rt') as _h:
            for _r in map(json.loads, _h):
                _v = _r['val_f1']
                _s.setdefault(_r['run'].split('_')[1], []).append(100 * _r['test_f1'][len(_v) - 1 - int(np.argmax(_v[::-1]))])
        for ds in RV.BATCH_DS:
            _t = mv(tmu_runs('check', 'tmu_cotm', ds, 200, TC.ours_cotm_cfg(ds, 200)))
            assert len(_s[ds]) == 3
            mac(f'bonesep{ds}', f'{np.mean(_s[ds]):.1f}'); mac(f'bonetmu{ds}', f'{_t.mean():.1f}'); mac(f'bonesepp{ds}', f'{R.welch(np.array(_s[ds]), _t):.2f}')
            print('updates per sample', ds, 'CoTM %.1f, TMU %.1f, p %.3f' % (np.mean(_s[ds]), _t.mean(), R.welch(np.array(_s[ds]), _t)))
else:
    note('batch-1 runs incomplete')
if all(TCO.values()):
    L = [r'\begin{tabular}{lrrrrl}', r'\toprule',
         r'Dataset & GG-TL & CoTM, one draw & TMU CoTM, tuned & TMU CoTM, our setting & Tuned setting \\',
         r'\midrule']
    W = Lo = 0
    for ds in C.DS_ES:
        g, c, t = mv(final_runs('gg_lintern', ds, 200)), mv(final_runs('cotm', ds, 200)), mv(TCO[ds])
        st = sig(t, c)
        W, Lo = W + (st == '+'), Lo + (st == '-')
        bc = RV.tmucotm_best(ds)
        _o = tmu_runs('check', 'tmu_cotm', ds, 200, TC.ours_cotm_cfg(ds, 200))
        old = pm(mv(_o)) if _o else '--'
        L.append(f'{DSN[ds]} & {pm(g)} & {pm(c)} & {pm(t)}' + (f'$^{{{st}}}$' if st else '') + f' & {old} & '
                 f'$s={bc["s"]:g}$, $T/n={bc["Tm"]:g}$' + r' \\')
    L += [r'\bottomrule', r'\end{tabular}']
    w('tab_tmucotm.tex', '\n'.join(L) + '\n')
    mac('tcowin', str(W))
    mac('tcoloss', str(Lo))
    mac('tcoggwin', str(sum(sig(mv(final_runs('gg_lintern', ds, 200)), mv(TCO[ds])) == '+' for ds in C.DS_ES)))
    mac('tcoggloss', str(sum(sig(mv(final_runs('gg_lintern', ds, 200)), mv(TCO[ds])) == '-' for ds in C.DS_ES)))
else:
    note('tuned TMU CoTM incomplete')

# ---- D. one step beyond boundary optima
EXT_OK = True
chg, ext_rows = {}, []
for m in RV.EXT_MODELS + ('tmu_tm',):
    chg[m] = 0
    for ds in C.DS_ES:
        for a in ANCH:
            b = RV.tm_ext_best(ds, a) if m == 'tmu_tm' else RV.ext_best(m, ds, a)
            if b is None:
                EXT_OK = False
                continue
            base = TC.best_cfg('tmu_tm', ds, a) if m == 'tmu_tm' else es.best_cfg(m, ds, a)
            chg[m] += int(b != base)
if EXT_OK:
    for m, k in chg.items():
        mac(f'extchg{m}'.replace('_', ''), str(k))
    # final runs of changed settings: difference to the pre-registered setting, per budget
    for m in RV.EXT_MODELS + ('tmu_tm',):
        for ds in C.DS_ES:
            for n in C.BUDGETS:
                if m == 'tmu_tm':
                    b, base = RV.tm_ext_best(ds, C.anchor(n)), TC.best_cfg('tmu_tm', ds, n)
                    if b == base or (ds, n) in TM_DUP:
                        continue
                    x = runs([RV.tfile('ext', 'tmu_tm', 'final', ds, n, b, s) for s in C.SEEDS])
                    y = tmu_runs('final', 'tmu_tm', ds, n, base)
                else:
                    b, base = RV.ext_best(m, ds, C.anchor(n)), es.best_cfg(m, ds, n)
                    if b == base:
                        continue
                    x = runs([RV.rfile('ext', m, 'final', ds, n, b, s) for s in C.SEEDS])
                    y = final_runs(m, ds, n)
                if x is None or not y:
                    EXT_OK = False
                    continue
                ext_rows.append((m, ds, near(ds, n) if m == 'tmu_tm' else n, mv(x), mv(y)))
if EXT_OK:
    for m in RV.EXT_MODELS + ('tmu_tm',):
        e = [r for r in ext_rows if r[0] == m]
        mac(f'extcells{m}'.replace('_', ''), str(len(e)))
        mac(f'extmean{m}'.replace('_', ''), f'{np.mean([r[3].mean() - r[4].mean() for r in e]):+.1f}' if e else '0')
        mac(f'extup{m}'.replace('_', ''), str(sum(sig(r[3], r[4]) == '+' for r in e)))
        mac(f'extdown{m}'.replace('_', ''), str(sum(sig(r[3], r[4]) == '-' for r in e)))
        mac(f'extmax{m}'.replace('_', ''), f'{max([r[3].mean() - r[4].mean() for r in e], default=0):.1f}')

    # GG-TL against CoTM and TM with the extended settings wherever they changed
    def ext_or_base(m, ds, n):
        r = next((q for q in ext_rows if q[:3] == (m, ds, n)), None)
        if r is not None:
            return r[3]
        if m == 'tmu_tm':
            x = R.get(ds, 'tmu_tm', n)
            return None if x is None else R.ms(x['r'], 'test_f1')[2]
        return mv(final_runs(m, ds, n))
    for b in ('cotm', 'tmu_tm'):
        W = Lo = N = 0
        for ds in C.DS_ES:
            for n in C.BUDGETS:
                if b == 'tmu_tm' and R.get(ds, 'tmu_tm', n) is None:
                    continue
                x, y = ext_or_base('gg_lintern', ds, n), ext_or_base(b, ds, n)
                s = sig(x, y)
                W, Lo, N = W + (s == '+'), Lo + (s == '-'), N + 1
        mac(f'extgg{b}win'.replace('_', ''), str(W))
        mac(f'extgg{b}loss'.replace('_', ''), str(Lo))
        mac(f'extgg{b}n'.replace('_', ''), str(N))
else:
    note('grid extension incomplete')

# ---- E. seeds 2 to 8
SEED_EVAL = (2, 3) + RV.NEW_SEEDS


def seed_runs(model, ds, n):
    c = es.best_cfg(model, ds, n)
    ext = RV.has_ext(model, ds, n, c)
    ph = 'ext' if ext else 'final'
    old = [es.ofile(ph, model, ds, n, c, s) for s in (2, 3)]
    new = [RV.rfile('seeds', model, ph, ds, n, c, s) for s in RV.NEW_SEEDS]
    return runs(old + new)


SR = {(m, ds, n): seed_runs(m, ds, n) for m in ('gg_lintern', 'cotm') for ds in C.DS_ES for n in C.BUDGETS}
if all(SR.values()):
    L = [r'\begin{tabular}{l' + 'r' * len(C.DS_ES) + 'rr}', r'\toprule',
         r'Metric & ' + ' & '.join(DSN[d] for d in C.DS_ES) +
         r' & Holm & $p_\mathrm{W}$ \\', r'\midrule']
    for key, lab in MET:
        mk = {'test_f1': 'mf', 'test_bacc': 'bacc', 'test_acc': 'acc'}[key]
        P, D, cellsd = [], [], {}
        for ds in C.DS_ES:
            for n in C.BUDGETS:
                a, b = mv(SR[('gg_lintern', ds, n)], key), mv(SR[('cotm', ds, n)], key)
                P.append(R.welch(a, b))
                D.append(a.mean() - b.mean())
                cellsd.setdefault(ds, []).append(len(P) - 1)
        P, D = np.array(P), np.array(D)
        order = np.argsort(P)                             # Holm step-down over the 36 cells
        rej = np.zeros(len(P), bool)
        for i, j in enumerate(order):
            if P[j] <= 0.05 / (len(P) - i):
                rej[j] = True
            else:
                break
        W, Lo = int(np.sum(rej & (D > 0))), int(np.sum(rej & (D < 0)))
        dsm = [D[cellsd[ds]].mean() for ds in C.DS_ES]
        pw_c = ST.wilcoxon(D).pvalue
        pw_d = ST.wilcoxon(dsm).pvalue
        cells = [f'{D[cellsd[ds]].mean():+.1f} ({int(np.sum(rej[cellsd[ds]] & (D[cellsd[ds]] > 0)))}/'
                 f'{int(np.sum(rej[cellsd[ds]] & (D[cellsd[ds]] < 0)))})'.replace('-', '$-$') for ds in C.DS_ES]
        L.append(f'{lab} & ' + ' & '.join(cells) + f' & {W}/{Lo} & {pw_d:.2f}'
                 + r' \\')
        mac(f'seed{mk}holmwin', str(W))
        mac(f'seed{mk}holmloss', str(Lo))
        mac(f'seed{mk}pos', str(int(np.sum(D > 0))))
        mac(f'seed{mk}rawwin', str(int(np.sum((P < 0.05) & (D > 0)))))
        mac(f'seed{mk}rawloss', str(int(np.sum((P < 0.05) & (D < 0)))))
        e = f'{pw_c:.1e}'.split('e')
        mac(f'seed{mk}pwcells', f'{float(e[0]):.1f}\\times 10^{{{int(e[1])}}}')
        mac(f'seed{mk}pwds', f'{pw_d:.3f}')
        mac(f'seed{mk}meandiff', f'{D.mean():.1f}')
        if key == 'test_f1':
            # 95% confidence interval of the mean difference per cell (Welch); smallest lower bound reported
            lo = []
            for ds in C.DS_ES:
                for n in C.BUDGETS:
                    a, b = mv(SR[('gg_lintern', ds, n)]), mv(SR[('cotm', ds, n)])
                    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
                    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
                    lo.append(a.mean() - b.mean() - ST.t.ppf(0.975, df) * np.sqrt(va + vb))
            mac('seedcipos', str(int(np.sum(np.array(lo) > 0))))
    L += [r'\bottomrule', r'\end{tabular}']
    w('tab_seeds.tex', '\n'.join(L) + '\n')
else:
    note(f'seeds incomplete ({sum(bool(v) for v in SR.values())} of {len(SR)} cells)')

# ---- B. clause dumps: plain and negated literals, nonzero votes, CoTM weight range
DUMP = {}
for m in ('gg_lintern', 'cotm', 'gg_hidtern'):
    for ds in C.DS_ES:
        for a in ANCH:
            p = RV.rfile('dump', m, 'final', ds, a, es.best_cfg(m, ds, a), 1).replace('.json', '.npz')
            if os.path.exists(p) and R.at_best(p.replace('.npz', '.json')):
                DUMP[(m, ds, a)] = np.load(p)
if len(DUMP) == 3 * len(C.DS_ES) * len(ANCH):
    L = [r'\begin{tabular}{lr' + 'r' * len(C.DS_ES) + '}', r'\toprule',
         r'Quantity & $n$ & ' + ' & '.join(DSN[d] for d in C.DS_ES) + r' \\', r'\midrule']
    negfrac = {}
    for m in ('gg_lintern', 'cotm'):
        for a in ANCH:
            cells = []
            for ds in C.DS_ES:
                z = DUMP[(m, ds, a)]
                inc = np.unpackbits(z['include'], axis=1)[:, :int(z['n_lit'])]
                o = inc.shape[1] // 2
                pl, ng = inc[:, :o].sum(1), inc[:, o:].sum(1)
                negfrac[(m, ds, a)] = ng.sum() / max(1, (pl + ng).sum())
                cells.append(f'{pl.mean():.1f} / {ng.mean():.1f}')
            L.append((f'{NAME[m]}: plain / negated literals' if a == ANCH[0] else '') + f' & {a} & ' +
                     ' & '.join(cells) + r' \\')
    votefrac = []
    for a in ANCH:
        cells = []
        for ds in C.DS_ES:
            Wt = DUMP[('gg_lintern', ds, a)]['W']
            votefrac.append((Wt != 0).sum(0).mean() / Wt.shape[0])
            cells.append(f'{(Wt != 0).sum(0).mean():.1f} / {Wt.shape[0]}')
        L.append(('GG-TL: nonzero votes / $m$' if a == ANCH[0] else '') + f' & {a} & ' + ' & '.join(cells) +
                 r' \\')
    for a in ANCH:
        cells = []
        for ds in C.DS_ES:
            Wc = DUMP[('cotm', ds, a)]['W']
            r_ = int(np.abs(Wc).max())
            cells.append(f'{r_} ({int(np.ceil(np.log2(2 * r_ + 1)))})')
        L.append(('CoTM, one draw: largest $|w|$ (bits)' if a == ANCH[0] else '') + f' & {a} & ' + ' & '.join(cells) + r' \\')
    L += [r'\bottomrule', r'\end{tabular}']
    w('tab_dump.tex', '\n'.join(L) + '\n')
    gneg = [negfrac[('gg_lintern', ds, a)] for ds in C.DS_ES for a in ANCH]
    cneg = [negfrac[('cotm', ds, a)] for ds in C.DS_ES for a in ANCH]
    mac('dumpggnegmin', f'{100 * min(gneg):.0f}')
    mac('dumpggnegmax', f'{100 * max(gneg):.0f}')
    mac('dumpcotmnegmin', f'{100 * min(cneg):.0f}')
    mac('dumpcotmnegmax', f'{100 * max(cneg):.0f}')
    for _m, _k in (('gg_lintern', 'gg'), ('cotm', 'cotm')):
        _v = [negfrac[(_m, 'alerce', a)] for a in ANCH]
        mac(f'dump{_k}negalcmin', f'{100 * min(_v):.0f}')
        mac(f'dump{_k}negalcmax', f'{100 * max(_v):.0f}')
    mac('dumpggzeromin', f'{100 * (1 - max(votefrac)):.0f}')
    mac('dumpggzeromax', f'{100 * (1 - min(votefrac)):.0f}')
    bits = [int(np.ceil(np.log2(2 * int(np.abs(DUMP[('cotm', ds, a)]['W']).max()) + 1))) for ds in C.DS_ES
            for a in ANCH]
    mac('dumpggvotemin', f'{100 * min(votefrac):.0f}')
    mac('dumpggvotemax', f'{100 * max(votefrac):.0f}')
    mac('dumpcotmbitsmin', str(min(bits)))
    mac('dumpcotmbitsmax', str(max(bits)))
    # the dump runs repeat the seed-1 FINAL runs: largest deviation of the best validation F1 from the originals
    dev = []
    for (m, ds, a) in DUMP:
        x = R.at_best(RV.rfile('dump', m, 'final', ds, a, es.best_cfg(m, ds, a), 1))
        y = R.at_best(es.ofile('final', m, ds, a, es.best_cfg(m, ds, a), 1))
        if x and y:
            dev.append(abs(x['val_f1'] - y['val_f1']) * 100)
    mac('dumpdev', f'{max(dev):.2f}' if dev else '--')
else:
    note(f'dumps incomplete ({len(DUMP)} of {3 * len(C.DS_ES) * len(ANCH)})')

# ---- H. SGD-like feedback probability pi_j = min(1, lam |g_j|) (Studies A5 and A6)
def sgd_runs(ds, n):
    g, l = es.best_cfg('gg_lintern', ds, n), RV.sgd2_best(ds, C.anchor(n))
    return runs([RV.rfile('sgd', RV._lamname(l), 'final', ds, n, g, s) for s in C.SEEDS])


try:
    SGD = {(ds, n): sgd_runs(ds, n) for ds in C.DS_ES for n in C.BUDGETS}
    SGD_OK = all(SGD.values())
except Exception as e:                                    # tuning runs missing
    SGD_OK = False
if SGD_OK:
    L = [r'\begin{tabular}{lrrrrrr}', r'\toprule',
         r'Dataset & $\lambda$, 200 / 1000 & GG-TL & GG-TL$_\lambda$ & vs.\ GG-TL & vs.\ CoTM, one draw & GG-TL vs.\ CoTM, one draw \\',
         r'\midrule']
    T = dict(w=0, l=0, cw=0, cl=0, gw=0, gl=0, d=[])
    for ds in C.DS_ES:
        r = dict(w=0, l=0, cw=0, cl=0, gw=0, gl=0)
        gm, sm = [], []
        for n in C.BUDGETS:
            x, g, c = mv(SGD[(ds, n)]), mv(final_runs('gg_lintern', ds, n)), mv(final_runs('cotm', ds, n))
            s1, s2, s3 = sig(x, g), sig(x, c), sig(g, c)
            r['w'] += s1 == '+'; r['l'] += s1 == '-'
            r['cw'] += s2 == '+'; r['cl'] += s2 == '-'
            r['gw'] += s3 == '+'; r['gl'] += s3 == '-'
            gm.append(g.mean()); sm.append(x.mean()); T['d'].append(x.mean() - g.mean())
            if n >= 200:
                T['lw'] = T.get('lw', 0) + (s1 == '+'); T['ll'] = T.get('ll', 0) + (s1 == '-')
                T['lc'] = T.get('lc', 0) + 1
            if n == min(C.BUDGETS):
                T['sb'] = T.get('sb', 0) + (x.mean() < g.mean())
        for k in r:
            T[k] += r[k]
        lam =' / '.join(f'{RV.sgd2_best(ds, a):g}' for a in ANCH)
        L.append(f'{DSN[ds]} & {lam} & {np.mean(gm):.1f} & {np.mean(sm):.1f} & {r["w"]} / {r["l"]} & '
                 f'{r["cw"]} / {r["cl"]} & {r["gw"]} / {r["gl"]}' + r' \\')
    L += [r'\midrule', f'All & -- & {np.mean([mv(final_runs("gg_lintern", d, n)).mean() for d in C.DS_ES for n in C.BUDGETS]):.1f} & '
          f'{np.mean([mv(SGD[(d, n)]).mean() for d in C.DS_ES for n in C.BUDGETS]):.1f} & {T["w"]} / {T["l"]} & '
          f'{T["cw"]} / {T["cl"]} & {T["gw"]} / {T["gl"]}' + r' \\']
    L += [r'\bottomrule', r'\end{tabular}']
    w('tab_sgd.tex', '\n'.join(L) + '\n')
    mac('sgdwin', str(T['w'])); mac('sgdloss', str(T['l']))
    mac('sgdcotmwin', str(T['cw'])); mac('sgdcotmloss', str(T['cl']))
    mac('sgdggcotmwin', str(T['gw'])); mac('sgdggcotmloss', str(T['gl']))
    mac('sgdlargewin', str(T['lw'])); mac('sgdlargeloss', str(T['ll'])); mac('sgdlargecells', str(T['lc']))
    mac('sgdsmallbelow', str(T['sb']))
    mac('sgdmean', f'{np.mean(T["d"]):+.1f}'.replace('-', '$-$'))
    mac('sgdabs', f'{abs(np.mean(T["d"])):.1f}')
    mac('sgdmax', f'{max(T["d"]):.1f}')
    mac('sgdabsmin', f'{abs(min(T["d"])):.1f}')
    mac('sgdmin', f'{min(T["d"]):.1f}'.replace('-', '$-$'))
    lams = [RV.sgd2_best(ds, a) for ds in C.DS_ES for a in ANCH]
    mac('sgdlammin', f'{min(lams):g}'); mac('sgdlammax', f'{max(lams):g}')
    mac('sgdlamedge', str(sum(l in (min(RV.LAM_GRID_EXT), RV.LAM_EDGE_STEP) or
                              (l == max(RV.LAM_GRID_EXT) and RV.LAM_EDGE_STEP not in RV._sgd2_grid(ds, a))
                              for l, (ds, a) in zip(lams, [(d, a) for d in C.DS_ES for a in ANCH]))))
else:
    note('SGD-like rule incomplete')
# A5: at n = 200, the lam whose mean feedback rate matches that of no_mag, against no_mag (same amount of feedback)
try:
    D, Wm, Lm = [], 0, 0
    for ds in C.DS_ES:
        g, l = es.best_cfg('gg_lintern', ds, RV.SGD_N), RV.sgd_match(ds)
        x = mv(runs([RV.rfile('sgd', RV._lamname(l), 'final', ds, RV.SGD_N, g, s) for s in C.SEEDS]))
        y = mv(runs([RV.rfile('abl', 'no_mag', 'final', ds, RV.SGD_N, g, s) for s in C.SEEDS]))
        D.append(x.mean() - y.mean()); Wm += sig(x, y) == '+'; Lm += sig(x, y) == '-'
    mac('sgdmatchmean', f'{np.mean(D):+.1f}'.replace('-', '$-$'))
    mac('sgdmatchwin', str(Wm)); mac('sgdmatchloss', str(Lm))
except Exception as e:
    note(f'SGD rate-matched comparison incomplete ({e})')
# A5/A6: amount of feedback at n = 200 (mean selection probability over the clauses with g != 0, seed-1 tuning runs)
try:
    import math
    RS, RN, DV = [], [], []
    for ds in C.DS_ES:
        ref = RV.sgd_ref_files(ds); rg = RV._rate(ref['gg_ref'])
        RN.append(RV._rate(ref['nomag_ref']) / rg)
        RS.append(RV._rate(RV._sgd_tune_file(ds, 200, RV.sgd2_best(ds, 200))) / rg)
        lm = min(RV._sgd2_grid(ds, 200), key=lambda x: abs(math.log(RV._rate(RV._sgd_tune_file(ds, 200, x)) / rg)))
        DV.append(100 * (es.best_val(RV._sgd_tune_file(ds, 200, lm)) - es.best_val(ref['gg_ref'])))
    mac('sgdratemin', f'{min(RS):.1f}'); mac('sgdratemax', f'{max(RS):.1f}')
    mac('nomagratemin', f'{min(RN):.1f}'); mac('nomagratemax', f'{max(RN):.1f}')
    mac('sgdeqdval', f'{np.mean(DV):+.1f}'.replace('-', '$-$'))
except Exception as e:
    note(f'SGD feedback amount incomplete ({e})')


# ================================================================== studies A7 and A8, compact tables of the main paper
LGN = 'LG'


def lg_runs(model, ds, n):
    try:
        c = RV.lg_best(model, ds, C.anchor(n))
    except AssertionError:
        return None
    return runs([RV.lgfile(model, 'final', ds, n, c, s) for s in C.SEEDS])


LG = {(ds, n): lg_runs('lg_tl', ds, n) for ds in C.DS_ES for n in C.BUDGETS}
LGTM = {(ds, a): lg_runs('lgtm', ds, a) for ds in C.DS_ES for a in ANCH}


def wl(get_a, get_b, cells):
    """Differences a - b and counts of significantly higher and lower cells."""
    D, W, Lo = [], 0, 0
    for k in cells:
        a, b = get_a(*k), get_b(*k)
        s = sig(a, b)
        D.append(a.mean() - b.mean()); W += s == '+'; Lo += s == '-'
    return np.array(D), W, Lo


def macd(name, D, W, Lo):
    mac(name + 'mean', f'{np.mean(D):+.1f}'.replace('-', '$-$')); mac(name + 'abs', f'{abs(np.mean(D)):.1f}')
    mac(name + 'win', str(W)); mac(name + 'loss', str(Lo)); mac(name + 'pos', str(int(np.sum(D > 0)))); mac(name + 'cells', str(len(D)))
    mac(name + 'min', f'{np.min(D):+.1f}'.replace('-', '$-$')); mac(name + 'max', f'{np.max(D):+.1f}'.replace('-', '$-$'))


G_ = lambda ds, n: mv(final_runs('gg_lintern', ds, n))
K_ = lambda ds, n: mv(final_runs('cotm', ds, n))
ALLC = [(ds, n) for ds in C.DS_ES for n in C.BUDGETS]
ANC = [(ds, a) for ds in C.DS_ES for a in ANCH]
if all(LG.values()):
    X_ = lambda ds, n: mv(LG[(ds, n)])
    macd('gglg', *wl(G_, X_, ALLC))
    macd('lgcotm', *wl(X_, K_, ALLC))
    macd('gglgsmall', *wl(G_, X_, [k for k in ALLC if k[1] <= 100]))
    macd('gglglarge', *wl(G_, X_, [k for k in ALLC if k[1] >= 200]))
    if SGD_OK:
        S_ = lambda ds, n: mv(SGD[(ds, n)])
        macd('sgdlg', *wl(S_, X_, ALLC))
        macd('sgdlglarge', *wl(S_, X_, [k for k in ALLC if k[1] >= 200]))
        macd('sgdlgsmall', *wl(S_, X_, [k for k in ALLC if k[1] <= 100]))
else:
    note(f'loss-guided feedback incomplete ({sum(bool(v) for v in LG.values())} of {len(LG)} cells)')
if all(LGTM.values()):
    T_ = lambda ds, n: mv(LGTM[(ds, n)])
    macd('gglgtm', *wl(G_, T_, ANC))
    macd('lgtmcotm', *wl(T_, K_, ANC))
    if all(LG.values()):
        macd('lglgtm', *wl(X_, T_, ANC))
else:
    note('loss-guided TM incomplete')
if all(LG.values()) and all(LGTM.values()) and SGD_OK:
    L = [r'\begin{tabular}{lrrrrrrr}', r'\toprule',
         r' & \multicolumn{4}{c}{All six budgets} & \multicolumn{3}{c}{200 and 1000 clauses} \\',
         r'\cmidrule(lr){2-5}\cmidrule(lr){6-8}',
         r'Dataset & GG-TL & LG & GG-TL & GG-TL$_\lambda$ & GG-TL & LG-TM & GG-TL \\',
         r' & & & vs.\ LG & vs.\ LG & & & vs.\ LG-TM \\', r'\midrule']
    tot = np.zeros(6, int)
    for ds in C.DS_ES:
        kb, ka = [(ds, n) for n in C.BUDGETS], [(ds, a) for a in ANCH]
        r1, r2, r3 = wl(G_, X_, kb), wl(S_, X_, kb), wl(G_, T_, ka)
        tot += np.array([r1[1], r1[2], r2[1], r2[2], r3[1], r3[2]])
        L.append(f'{DSN[ds]} & {np.mean([G_(*k).mean() for k in kb]):.1f} & {np.mean([X_(*k).mean() for k in kb]):.1f} & {r1[1]} / {r1[2]} & '
                 f'{r2[1]} / {r2[2]} & {np.mean([G_(*k).mean() for k in ka]):.1f} & {np.mean([T_(*k).mean() for k in ka]):.1f} & {r3[1]} / {r3[2]}' + r' \\')
    L += [r'\midrule', f'All & {np.mean([G_(*k).mean() for k in ALLC]):.1f} & {np.mean([X_(*k).mean() for k in ALLC]):.1f} & {tot[0]} / {tot[1]} & '
          f'{tot[2]} / {tot[3]} & {np.mean([G_(*k).mean() for k in ANC]):.1f} & {np.mean([T_(*k).mean() for k in ANC]):.1f} & {tot[4]} / {tot[5]}' + r' \\',
          r'\bottomrule', r'\end{tabular}']
    w('tab_lg.tex', '\n'.join(L) + '\n')
    # all cells and the selected settings (supplement)
    L = [r'\begin{tabular}{llrrrrll}', r'\toprule',
         r'Dataset & $n$ & GG-TL & GG-TL$_\lambda$ & LG & LG-TM & LG: $s$, $\eta$, $\lambda$ & LG-TM: $s$, $\eta$, $\lambda$ \\', r'\midrule']
    st_ = lambda c: f'{c["s"]:g}, {c["lr"]:g}, {c["lam"]:g}'
    for i, ds in enumerate(C.DS_ES):
        for n in C.BUDGETS:
            q = lambda v: fmt(v, sig(v, G_(ds, n)))
            a = n in ANCH
            L.append((DSN[ds] if n == 50 else '') + f' & {n} & {G_(ds, n).mean():.1f} & {q(S_(ds, n))} & {q(X_(ds, n))} & ' +
                     (q(T_(ds, n)) if a else '--') + ' & ' + (st_(RV.lg_best('lg_tl', ds, n)) if a else '--') + ' & ' +
                     (st_(RV.lg_best('lgtm', ds, n)) if a else '--') + r' \\')
        if i < len(C.DS_ES) - 1:
            L.append(r'\midrule')
    L += [r'\bottomrule', r'\end{tabular}']
    w('tab_lgall.tex', '\n'.join(L) + '\n')
    sp = lambda f: np.mean([e['sec'] for e in json.load(open(f))['epochs']])
    for nm, Q_, ks in (('lg', X_, ALLC), ('lgtm', T_, ANC)):              # both loss-guided models against the CoTM, planned in A7
        z = wl(Q_, K_, ks)
        mac('es' + nm + 'co', f'{np.mean([Q_(*k).mean() - K_(*k).mean() for k in ks]):.1f}'.replace('-', '$-$')); mac('es' + nm + 'cowin', str(z[1])); mac('es' + nm + 'coloss', str(z[2])); mac('es' + nm + 'cocells', str(len(ks)))

# ---- main table without GG-TL_R (tab_f1.tex lists it), and the same table with loss-guided feedback
NAME['lg'] = LGN


def main_table(cols, fname):
    L = [r'\begin{tabular}{ll' + 'r' * len(cols) + '}', r'\toprule',
         r'Dataset & $n$ & ' + ' & '.join(NAME[m] for m in cols) + r' \\', r'\midrule']
    for i, ds in enumerate(C.DS_ES):
        for j, n in enumerate(C.BUDGETS):
            V = {m: (mv(LG[(ds, n)]) if m == 'lg' else (None if f1(ds, m, n) is None else f1(ds, m, n)[2])) for m in cols}
            best = max(np.mean(v) for v in V.values() if v is not None)
            cells = []
            for m in cols:
                if V[m] is None:
                    cells.append('--')
                    continue
                a, g = np.asarray(V[m]), np.asarray(V['gg_lintern'])
                s = '' if m == 'gg_lintern' else sig(a, g)
                c = f'{a.mean():.1f}'
                c = r'\textbf{' + c + '}' if abs(a.mean() - best) < 1e-9 else c
                cells.append(c + (f'$^{{{s}}}$' if s else ''))
            L.append((DSN[ds] if j == 0 else '') + f' & {n} & ' + ' & '.join(cells) + r' \\')
        if i < len(C.DS_ES) - 1:
            L.append(r'\midrule')
    L += [r'\bottomrule', r'\end{tabular}']
    w(fname, '\n'.join(L) + '\n')


main_table(('gg_lintern', 'gg_hidtern', 'cotm', 'tmu_tm', 'fptm', 'tnn'), 'tab_main.tex')

# ---- compact tables
sgn = lambda x: f'{x:+.1f}'.replace('-', '$-$')
if ABL_OK and SGD_OK:
    LAB = (('cotm', 'CoTM, one draw'), ('fb_cotm', 'Ternary CoTM rule'), ('fb_cotm_s', r'Ternary CoTM rule, $s\ge1$'), ('fb_cotm_z', 'Ternary CoTM rule, zeros skipped'),
           ('sgd', r'GG-TL$_\lambda$'), ('no_pfac', r'No factor $1-p_y$'), ('no_mag', 'No magnitude'), ('no_bias', 'No class offsets'))

    def variant(nm, ds, a):
        return K_(ds, a) if nm == 'cotm' else mv(SGD[(ds, a)]) if nm == 'sgd' else mv(abl_runs(nm, ds, a))
    NMA = {200: 'twohundred', 1000: 'thousand'}
    for sd in (False, True):
        L = [r'\begin{tabular}{lr' + 'r' * len(C.DS_ES) + 'rr}', r'\toprule',
             r'Variant & $n$ & ' + ' & '.join(DSN[d] for d in C.DS_ES) + r' & Mean & Sig.\ \\', r'\midrule']
        for i_, (nm, lab) in enumerate(LAB):
            for a in ANCH:
                D, W, Lo, cells = [], 0, 0, []
                for ds in C.DS_ES:
                    v, g_ = variant(nm, ds, a), G_(ds, a)
                    s = sig(v, g_)
                    D.append(v.mean() - g_.mean()); W += s == '+'; Lo += s == '-'
                    c = sgn(D[-1]).replace('$-$0.0', '0.0').replace('+0.0', '0.0')
                    cells.append((c + (f'$^{{{s}}}$' if s else '')) if not sd else f'{pm(v)}' + (f'$^{{{s}}}$' if s else ''))
                L.append((lab if a == ANCH[0] else '') + f' & {a} & ' + ' & '.join(cells) + f' & {sgn(np.mean(D))} & {W} / {Lo}' + r' \\')
                k = 'ab' + nm.replace('_', '') + NMA[a]
                mac(k, f'{abs(np.mean(D)):.1f}'); mac(k + 'win', str(W)); mac(k + 'loss', str(Lo))
            if nm in ('cotm', 'fb_cotm_z', 'sgd'):
                L.append(r'\midrule')
        L += [r'\bottomrule', r'\end{tabular}']
        w('tab_ablsd.tex' if sd else 'tab_ablc.tex', '\n'.join(L) + '\n')
    # SGD rule against the CoTM rule on the ternary readout: both have one tuned parameter for the amount of feedback
    for nm in ('fb_cotm', 'fb_cotm_s', 'fb_cotm_z'):
        for a in ANCH:
            q = [(mv(SGD[(ds, a)]), mv(abl_runs(nm, ds, a))) for ds in C.DS_ES]
            k = 'sgdvs' + nm.replace('_', '') + NMA[a]
            mac(k, f'{np.mean([x.mean() - y.mean() for x, y in q]):.1f}'); mac(k + 'win', str(sum(sig(x, y) == '+' for x, y in q)))
            mac(k + 'loss', str(sum(sig(x, y) == '-' for x, y in q)))
    # 95% t intervals over the six task means of the ablation differences
    for k, fx, fy in (('cicotm', lambda ds, a: G_(ds, a), lambda ds, a: K_(ds, a)),
                      ('cifb', lambda ds, a: G_(ds, a), lambda ds, a: mv(abl_runs('fb_cotm', ds, a))),
                      ('cisgdfb', lambda ds, a: mv(SGD[(ds, a)]), lambda ds, a: mv(abl_runs('fb_cotm', ds, a))),
                      ('cisgd', lambda ds, a: mv(SGD[(ds, a)]), lambda ds, a: G_(ds, a))):
        for a in ANCH:
            d_ = np.array([fx(ds, a).mean() - fy(ds, a).mean() for ds in C.DS_ES])
            h_ = ST.t.ppf(0.975, 5) * d_.std(ddof=1) / 6 ** 0.5
            mac(k + NMA[a], f'{d_.mean() - h_:.1f}\\% to {d_.mean() + h_:.1f}\\%'.replace('-', '$-$'))
    # GG-TL with s = 1 allowed as the reference of the variant with s >= 1
    e_ = {(ds, n): x for m, ds, n, x, y in ext_rows if m == 'gg_lintern'}
    for a in ANCH:
        mac('abfbcotmsext' + NMA[a], f'{abs(np.mean([mv(abl_runs("fb_cotm_s", ds, a)).mean() - e_.get((ds, a), G_(ds, a)).mean() for ds in C.DS_ES])):.1f}')
L = [r'\begin{tabular}{l' + 'r' * len(C.DS_ES) + 'rr}', r'\toprule',
     r'Difference & ' + ' & '.join(DSN[d] for d in C.DS_ES) + r' & Mean & Sig.\ \\', r'\midrule']
for a, b in (('gg_lintern', 'tmu_tm'), ('gg_hidtern', 'gg_lintern'), ('gg_hidtern', 'cotm'), ('gg_lintern', 'fptm'), ('gg_lintern', 'tnn'),
             ('gg_hidtern', 'tnn')):
    P = [pair(a, b, ds) for ds in C.DS_ES]
    L.append(f'{NAME[a]} $-$ {NAME[b]} & ' + ' & '.join(sgn(np.mean(q[0])) for q in P) + f' & {sgn(np.mean([np.mean(q[0]) for q in P]))}' +
             f' & {sum(q[1] for q in P)} / {sum(q[2] for q in P)} of {sum(len(q[0]) for q in P)}' + r' \\')
L += [r'\bottomrule', r'\end{tabular}']
w('tab_pairsc.tex', '\n'.join(L) + '\n')
mac('fptmmeanabs', f'{abs(np.mean([x for ds in C.DS_ES for x in pair("gg_lintern", "fptm", ds)[0]])):.1f}')
mac('tnnmeanabs', f'{abs(np.mean([np.mean(pair("gg_lintern", "tnn", ds)[0]) for ds in C.DS_ES])):.1f}')
if all(SR.values()):
    L = [r'\begin{tabular}{l' + 'r' * len(C.DS_ES) + 'rr}', r'\toprule',
         r'Metric & ' + ' & '.join(DSN[d] for d in C.DS_ES) + r' & Mean & Holm \\', r'\midrule']
    for key, lab in MET:
        mk = {'test_f1': 'mf', 'test_bacc': 'bacc', 'test_acc': 'acc'}[key]
        D = np.array([mv(SR[('gg_lintern', ds, n)], key).mean() - mv(SR[('cotm', ds, n)], key).mean() for ds, n in ALLC])
        L.append(lab + ' & ' + ' & '.join(sgn(D[6 * i:6 * i + 6].mean()) for i in range(len(C.DS_ES))) + f' & {sgn(D.mean())} & '
                 f'{MAC[f"seed{mk}holmwin"]} / {MAC[f"seed{mk}holmloss"]}' + r' \\')
    L += [r'\bottomrule', r'\end{tabular}']
    w('tab_seedsc.tex', '\n'.join(L) + '\n')
if len(DUMP) == 3 * len(C.DS_ES) * len(ANCH):
    L = [r'\begin{tabular}{lr' + 'r' * len(C.DS_ES) + '}', r'\toprule',
         r'Quantity & $n$ & ' + ' & '.join(DSN[d] for d in C.DS_ES) + r' \\', r'\midrule']

    rowsd = [('Literals, GG-TL', lambda ds, a: f'{R.get(ds, "gg_lintern", a)["lit"]:.0f}'),       # means over 3 seeds
             ('Literals, CoTM, one draw', lambda ds, a: f'{R.get(ds, "cotm", a)["lit"]:.0f}'),
             (r'Nonzero votes (\%), GG-TL', lambda ds, a: f'{100 * (DUMP[("gg_lintern", ds, a)]["W"] != 0).mean():.0f}'),
             ('Bits per weight, CoTM, one draw', lambda ds, a: str(int(np.ceil(np.log2(2 * int(np.abs(DUMP[('cotm', ds, a)]['W']).max()) + 1)))))]
    sp4 = [R.get(ds, m, a)['lit'] for ds in ('r52', 'sector', 'rcv1', 'news20') for m in ('gg_lintern', 'cotm') for a in ANCH]
    mac('litmin', f'{min(sp4):.0f}'); mac('litmax', f'{max(sp4):.0f}')
    for lab, fn in rowsd:
        for a in ANCH:
            L.append((lab if a == ANCH[0] else '') + f' & {a} & ' + ' & '.join(fn(ds, a) for ds in C.DS_ES) + r' \\')
    L += [r'\bottomrule', r'\end{tabular}']
    w('tab_dumpc.tex', '\n'.join(L) + '\n')
if len(LIN) == 2 * len(C.DS_ES):
    L = [r'\begin{tabular}{lrrrrl}', r'\toprule', r'Dataset & LogReg & SVM & GG-TL & CoTM & Best clause model \\', r'\midrule']
    above = 0
    for ds in C.DS_ES:
        cand = [(NAME[m], x['n'], x['f1'][0]) for m in ('gg_lintern', 'gg_hidtern', 'cotm', 'tmu_tm', 'fptm') for x in R.rows.get((ds, m), [])]
        if all(LG.values()):
            cand += [(LGN, n, mv(LG[(ds, n)]).mean()) for n in C.BUDGETS]
        b = max(cand, key=lambda t: t[2])
        a1, a2 = LIN[(ds, 'logreg')][0].mean(), LIN[(ds, 'linsvm')][0].mean()
        above += max(a1, a2) > b[2]
        L.append(f'{DSN[ds]} & {a1:.1f} & {a2:.1f} & {f1(ds, "gg_lintern", 2000)[0]:.1f} & {f1(ds, "cotm", 2000)[0]:.1f} & '
                 f'{b[2]:.1f} ({b[0]}, $n={b[1]}$)' + r' \\')
    L += [r'\bottomrule', r'\end{tabular}']
    w('tab_linearc.tex', '\n'.join(L) + '\n')
    mac('linabovec', str(above))
# ---- A8: agreement of the gradient sign with the exact flip effect
FD = [json.load(open(p)) for p in (os.path.join(REV, 'flip', f'{ds}_{a}.json') for ds, a in ANC) if os.path.exists(p)]
if len(FD) == len(ANC):
    assert all(x['identical'] and x['opposite'] == 0 and x['bound_violations'] == 0 for x in FD)
    dv, dw = [100 * x['differ'] for x in FD], [100 * x['differ_weighted'] for x in FD]
    for k, v in (('flipdiff', dv), ('flipdiffw', dw)):
        mac(k + 'min', f'{min(v):.1f}'); mac(k + 'max', f'{max(v):.1f}'); mac(k + 'mean', f'{np.mean(v):.1f}')
    L = [r'\begin{tabular}{lrrrrr}', r'\toprule',
         r'Dataset & $n$ & Pairs ($10^6$) & Differ (\%) & Weighted (\%) & $\alpha$, first / last batch \\', r'\midrule']
    for x in FD:
        L.append(f'{DSN[x["dataset"]]} & {x["n"]} & {x["pairs"] / 1e6:.1f} & {100 * x["differ"]:.1f} & {100 * x["differ_weighted"]:.2f} & '
                 f'{x["alpha_first"]:.2f} / {x["alpha_last"]:.2f}' + r' \\')
    L += [r'\bottomrule', r'\end{tabular}']
    w('tab_flip.tex', '\n'.join(L) + '\n')
else:
    note(f'flip agreement incomplete ({len(FD)} of {len(ANC)})')

# ================================================================== second set of supplementary tables, from the same logs
def rows36(fn):
    """One row per combination, with a rule between the datasets."""
    L = []
    for i, ds in enumerate(C.DS_ES):
        for j, n in enumerate(C.BUDGETS):
            L.append((DSN[ds] if j == 0 else '') + f' & {n} & ' + fn(ds, n) + r' \\')
        if i < len(C.DS_ES) - 1:
            L.append(r'\midrule')
    return L


def holm_adj(P):
    P = np.asarray(P)
    o, adj, run = np.argsort(P), np.empty(len(P)), 0.0
    for i, j in enumerate(o):
        run = max(run, (len(P) - i) * P[j])
        adj[j] = min(1.0, run)
    return adj


# standard deviations of the macro F1 of all models (3 seeds)
L = [r'\begin{tabular}{ll' + 'r' * len(COLS) + '}', r'\toprule', r'Dataset & $n$ & ' + ' & '.join(NAME[m] for m in COLS) + r' \\', r'\midrule']
L += rows36(lambda ds, n: ' & '.join('--' if f1(ds, m, n) is None else f'{f1(ds, m, n)[1]:.1f}' for m in COLS)) + [r'\bottomrule', r'\end{tabular}']
w('tab_sd.tex', '\n'.join(L) + '\n')

if all(SR.values()):
    # all 36 combinations over seeds 2 to 8
    P = holm_adj([R.welch(mv(SR[('gg_lintern', *k)]), mv(SR[('cotm', *k)])) for k in ALLC])
    pa = dict(zip(ALLC, P))
    L = [r'\begin{tabular}{llrrrr}', r'\toprule', r'Dataset & $n$ & GG-TL & CoTM, one draw & Difference & $p$, Holm \\', r'\midrule']

    def cell(ds, n):
        a, b = mv(SR[('gg_lintern', ds, n)]), mv(SR[('cotm', ds, n)])
        q = pa[(ds, n)]
        return f'{pm(a)} & {pm(b)} & {sgn(a.mean() - b.mean())} & ' + ('$<$0.001' if q < 0.001 else f'{q:.3f}')
    w('tab_seedcells.tex', '\n'.join(L + rows36(cell) + [r'\bottomrule', r'\end{tabular}']) + '\n')
    D7 = np.array([[mv(SR[('gg_lintern', ds, n)]).mean() - mv(SR[('cotm', ds, n)]).mean() for n in C.BUDGETS] for ds in C.DS_ES])
    L = [r'\begin{tabular}{l' + 'r' * len(C.BUDGETS) + 'r}', r'\toprule', r'Dataset & ' + ' & '.join(str(n) for n in C.BUDGETS) + r' & Mean \\', r'\midrule']
    for i, ds in enumerate(C.DS_ES):
        L.append(DSN[ds] + ' & ' + ' & '.join(sgn(D7[i, j]) + (r'$^{\circ}$' if pa[(ds, n)] > 0.05 else '') for j, n in enumerate(C.BUDGETS)) + f' & {sgn(D7[i].mean())}' + r' \\')
    L += [r'\midrule', 'Mean & ' + ' & '.join(sgn(x) for x in D7.mean(0)) + f' & {sgn(D7.mean())}' + r' \\', r'\bottomrule', r'\end{tabular}']
    w('tab_seedgrid.tex', '\n'.join(L) + '\n')
    ci = ST.t.ppf(0.975, 5) * D7.mean(1).std(ddof=1) / 6 ** 0.5       # over the six dataset means
    mac('seedcilo', f'{D7.mean() - ci:.1f}'); mac('seedcihi', f'{D7.mean() + ci:.1f}')
    for n, nm in zip(C.BUDGETS, ('fifty', 'hundred', 'twohundred', 'fivehundred', 'thousand', 'twothousand')):
        mac('seedgain' + nm, f'{D7[:, C.BUDGETS.index(n)].mean():.1f}')
    neg = [(k, D7[C.DS_ES.index(k[0]), C.BUDGETS.index(k[1])]) for k in ALLC if D7[C.DS_ES.index(k[0]), C.BUDGETS.index(k[1])] <= 0]
    mac('seedneg', '; '.join(f'{DSN[k[0]]} at {k[1]} clauses' for k, _ in neg)); mac('seednegval', f'{abs(neg[0][1]):.1f}' if neg else '0.0')
    # seeds 4 to 8 only (runs made after the choice of the main model)
    X5 = {k: (mv(SR[('gg_lintern', *k)])[2:], mv(SR[('cotm', *k)])[2:]) for k in ALLC}
    P5, D5 = holm_adj([R.welch(*X5[k]) for k in ALLC]), np.array([X5[k][0].mean() - X5[k][1].mean() for k in ALLC])
    mac('freshpos', str(int((D5 > 0).sum()))); mac('freshmean', f'{D5.mean():.1f}')
    mac('freshwin', str(int(((P5 <= 0.05) & (D5 > 0)).sum()))); mac('freshloss', str(int(((P5 <= 0.05) & (D5 < 0)).sum())))

# SGD rule and clause length in every combination
if SGD_OK:
    L = [r'\begin{tabular}{llrrrr}', r'\toprule', r' & & \multicolumn{2}{c}{Macro F1 (\%)} & \multicolumn{2}{c}{Literals per clause} \\',
         r'\cmidrule(lr){3-4}\cmidrule(lr){5-6}', r'Dataset & $n$ & GG-TL & GG-TL$_\lambda$ & GG-TL & CoTM \\', r'\midrule']
    L += rows36(lambda ds, n: f'{G_(ds, n).mean():.1f} & {pm(mv(SGD[(ds, n)]))}' + (lambda q: f'$^{{{q}}}$' if q else '')(sig(mv(SGD[(ds, n)]), G_(ds, n))) + ' & '
                              f'{R.get(ds, "gg_lintern", n)["lit"]:.0f} & {R.get(ds, "cotm", n)["lit"]:.0f}')
    w('tab_cells.tex', '\n'.join(L + [r'\bottomrule', r'\end{tabular}']) + '\n')

# selected settings at both anchors
e10 = lambda x: f'{x:g}' if x >= 0.001 else f'${x * 10 ** 4:g}\\cdot10^{{-4}}$'
SETT = (('GG-TL', '$s$, $\\eta$', lambda ds, a: (lambda c: f'{c["s"]:g}, {e10(c["lr"])}')(es.best_cfg('gg_lintern', ds, a))),
        ('GG-TL$_\\mathrm{R}$', '$s$, $\\eta$', lambda ds, a: (lambda c: f'{c["s"]:g}, {e10(c["lr"])}')(es.best_cfg('gg_linr', ds, a))),
        ('GG-TH', '$s$, $\\eta$, $H$', lambda ds, a: (lambda c: f'{c["s"]:g}, {e10(c["lr"])}, {c["H"]}')(es.best_cfg('gg_hidtern', ds, a))),
        ('CoTM, one draw', '$s$, $T/n$', lambda ds, a: (lambda c: f'{c["s"]:g}, {c["Tm"]:g}')(es.best_cfg('cotm', ds, a))),
        ('Ternary CoTM rule', '$s$, $T/n$', lambda ds, a: (lambda c: f'{c["s"]:g}, {c["Tm"]:g}')(RV.fbcotm2_best(ds, a))),
        ('TNN', '$\\eta$, $H$', lambda ds, a: (lambda c: f'{e10(c["lr"])}, {c["H"]}')(es.best_cfg('tnn', ds, a))),
        ('TM', '$s$, $\\tau$', lambda ds, a: (lambda c: f'{c["s"]:g}, {c["Tm"]:g}')(TC.best_cfg('tmu_tm', ds, a))))
L = [r'\begin{tabular}{lll' + 'l' * len(C.DS_ES) + '}', r'\toprule', r'Model & Setting & $n$ & ' + ' & '.join(DSN[d] for d in C.DS_ES) + r' \\', r'\midrule']
for nm, lab, fn in SETT:
    for a in ANCH:
        L.append((f'{nm} & {lab}' if a == ANCH[0] else ' & ') + f' & {a} & ' + ' & '.join(fn(ds, a) for ds in C.DS_ES) + r' \\')
if len(LIN) == 2 * len(C.DS_ES):
    L.append(r'\midrule')
    for nm, k in (('Logistic regression', 'logreg'), ('Linear SVM', 'linsvm')):
        L.append(f'{nm} & $C$, weights & -- & ' + ' & '.join(f'{LIN[(ds, k)][2]["C"]:g}, {"balanced" if LIN[(ds, k)][2]["class_weight"] else "uniform"}' for ds in C.DS_ES) + r' \\')
    assert max(LIN[(ds, k)][0].std() for ds in C.DS_ES for k in ('logreg', 'linsvm')) < 0.005      # the seeds give the same result
w('tab_settings.tex', '\n'.join(L + [r'\bottomrule', r'\end{tabular}']) + '\n')
EDG = [es.best_cfg('gg_lintern', ds, a)['s'] == 1.5 for ds, a in ANC]
mac('edgeslow', str(sum(EDG)))

# selected settings of FPTM at every distinct size
L = [r'\begin{tabular}{llllll}', r'\toprule', r'Dataset & \multicolumn{5}{l}{$n_c$: $T$, $S$, $L/L_F$} \\', r'\midrule']
for ds in C.DS_ES:
    q = [(C.cpc(ds, n), es.fptm_best(ds, n)) for n in C.fptm_sizes(ds)]
    q = [f'{k}: {c["T"]}, {c["S"]}, {c["L"]}/{c["LF"]}' for k, c in q]
    for i in range(0, len(q), 5):
        L.append((DSN[ds] if i == 0 else '') + ' & ' + ' & '.join(q[i:i + 5] + [''] * (5 - len(q[i:i + 5]))) + r' \\')
w('tab_fptmset.tex', '\n'.join(L + [r'\bottomrule', r'\end{tabular}']) + '\n')
mac('fptmtop', str(sum(es.fptm_best(ds, n)['L'] == 200 for ds in C.DS_ES for n in C.fptm_sizes(ds))))
def fptm_edge(ds, n):
    c = es.fptm_best(ds, n)
    k = C.cpc(ds, n)
    return dict(L=c['L'] in (4, 200), S=c['S'] in (50, 2000), T=c['T'] == es.fptm_T(k, c['LF'], 3) != es.fptm_T(k, c['LF'], 2))


FE = [fptm_edge(ds, n) for ds in C.DS_ES for n in C.fptm_sizes(ds)]
mac('fptmedge', str(sum(any(e.values()) for e in FE)))
mac('fptmedges', str(sum(e['S'] for e in FE)))
mac('fptmedget', str(sum(e['T'] for e in FE)))
mac('fptmsame', str(sum(es.fptm_best('alerce', n)['S'] == 1000 and not any(fptm_edge('alerce', n).values()) for n in C.fptm_sizes('alerce'))))
mac('fptmsizes', str(sum(len(C.fptm_sizes(ds)) for ds in C.DS_ES)))

# clause totals of the TM and FPTM
L = [r'\begin{tabular}{l' + 'r' * len(C.BUDGETS) + '}', r'\toprule', r'Budget $n$ & ' + ' & '.join(str(n) for n in C.BUDGETS) + r' \\', r'\midrule']
L += [DSN[ds] + ' & ' + ' & '.join(f'{C.cpc(ds, n) * C.M[ds]} ({C.cpc(ds, n)})' for n in C.BUDGETS) + r' \\' for ds in C.DS_ES]
w('tab_totals.tex', '\n'.join(L + [r'\bottomrule', r'\end{tabular}']) + '\n')

# memory of the linear models (32-bit weights) and of GG-TL at 2000 clauses, include masks and votes only
mlin = {ds: 32 * C.O[ds] * C.M[ds] / 1e6 for ds in C.DS_ES}
mgg = {ds: (2 * C.O[ds] + 2 * C.M[ds]) * 2000 / 1e6 for ds in C.DS_ES}
if len(LIN) == 2 * len(C.DS_ES):
    L = [r'\begin{tabular}{lrrrrlrr}', r'\toprule', r' & \multicolumn{5}{c}{Macro F1 (\%)} & \multicolumn{2}{c}{Memory (Mbit)} \\',
         r'\cmidrule(lr){2-6}\cmidrule(lr){7-8}', r'Dataset & LogReg & Lin.\ SVM & GG-TL & CoTM & Best clause model & Linear & GG-TL \\', r'\midrule']
    for ds in C.DS_ES:
        b = max(((NAME[m], x['n'], x['f1'][0]) for m in ('gg_lintern', 'gg_linr', 'gg_hidtern', 'cotm', 'tmu_tm', 'fptm') for x in R.rows.get((ds, m), [])),
                key=lambda q: q[2])
        L.append(f'{DSN[ds]} & {LIN[(ds, "logreg")][0].mean():.1f} & {LIN[(ds, "linsvm")][0].mean():.1f} & {f1(ds, "gg_lintern", 2000)[0]:.1f} & '
                 f'{f1(ds, "cotm", 2000)[0]:.1f} & {b[2]:.1f} ({b[0]}, $n={b[1]}$) & {mlin[ds]:.1f} & {mgg[ds]:.1f}' + r' \\')
    w('tab_linearm.tex', '\n'.join(L + [r'\bottomrule', r'\end{tabular}']) + '\n')

    # all models at 2000 clauses (main paper)
    T2 = [(NAME[m], [f1(ds, m, 2000)[0] for ds in C.DS_ES]) for m in ('gg_lintern', 'gg_hidtern', 'cotm', 'tmu_tm', 'fptm', 'tnn')]
    T2 += [('Logistic regression', [LIN[(ds, 'logreg')][0].mean() for ds in C.DS_ES]), ('Linear SVM', [LIN[(ds, 'linsvm')][0].mean() for ds in C.DS_ES])]

if len(DUMP) == 3 * len(C.DS_ES) * len(ANCH):
    sv = []
    for ds in C.DS_ES:
        for a in ANCH:
            bw = int(np.ceil(np.log2(2 * int(np.abs(DUMP[('cotm', ds, a)]['W']).max()) + 1)))
            sv.append(100 * (1 - (2 * C.O[ds] + 2 * C.M[ds]) / (2 * C.O[ds] + bw * C.M[ds])))
    mac('memsavemin', f'{min(sv):.0f}'); mac('memsavemax', f'{max(sv):.0f}')

# attribution shares per dataset and without R52
if ABL_OK:
    gap = {ds: np.mean([G_(ds, a).mean() - K_(ds, a).mean() for a in ANCH]) for ds in C.DS_ES}
    no52 = [d for d in C.DS_ES if d != 'r52']
    for nm in ('fb_cotm', 'fb_cotm_s', 'fb_cotm_z'):
        dv = {ds: np.mean([G_(ds, a).mean() - mv(abl_runs(nm, ds, a)).mean() for a in ANCH]) for ds in C.DS_ES}
        k = nm.replace('_', '')
        mac(f'{k}sharexr', f'{100 * sum(dv[d] for d in no52) / sum(gap[d] for d in no52):.0f}')
        if nm == 'fb_cotm':
            q = [100 * dv[d] / gap[d] for d in no52]
            mac('fbcotmsharemin', f'{min(q):.0f}'); mac('fbcotmsharemax', f'{max(q):.0f}')
            mac('fbcotmsharerf', f'{100 * dv["r52"] / gap["r52"]:.0f}')

# epochs and total training time of the final runs, GG-TL against the CoTM
EP = {m: [json.load(open(q))['epochs'] for ds, n in ALLC for q in final_files(m, ds, n)]
      for m in ('gg_lintern', 'cotm')}
for m, k in (('gg_lintern', 'gg'), ('cotm', 'co')):
    mac(f'epochs{k}', f'{np.mean([len(e) for e in EP[m]]):.0f}')

tn = lambda n: [np.mean(f1(ds, 'tnn', n)[2]) - np.mean(f1(ds, 'gg_lintern', n)[2]) for ds in C.DS_ES]
mac('tnnfiftymin', f'{min(tn(50)):.1f}'); mac('tnnfiftymax', f'{max(tn(50)):.1f}'); mac('tnnfiftypos', str(sum(x > 0 for x in tn(50))))
mac('tnnfiftysig', str(sum(sig(np.asarray(f1(ds, 'tnn', 50)[2]), np.asarray(f1(ds, 'gg_lintern', 50)[2])) == '+' for ds in C.DS_ES)))
mac('tnntopos', str(sum(x > 0 for x in tn(2000))))
hd = np.array([np.mean(f1(ds, 'gg_hidtern', n)[2]) - np.mean(f1(ds, 'cotm', n)[2]) for ds, n in ALLC])
mac('thcotmmean', f'{hd.mean():.1f}')

# ---- A9: disagreement among requested flips and for the CoTM rule, seed-1 final runs at all budgets
FF = {(ds, n): os.path.join(REV, 'flip_final', f'{ds}_{n}.json') for ds, n in ALLC}
if all(os.path.exists(p) for p in FF.values()):
    FF = {k: json.load(open(p)) for k, p in FF.items()}
    assert all(x['identical'] and x['opp'] == 0 for x in FF.values())
    MZ = dict(req=lambda x: x['req'] / x['nz'], dis=lambda x: x['dis'] / x['req'], wall=lambda x: x['pi_dis'] / x['pi'],
              wupd=lambda x: x['pi_dis'] / x['pi_upd'], co=lambda x: x['co_dis'] / x['co_upd'], cz=lambda x: x['cz_dis'] / x['cz_upd'])
    V = {k: np.array([[100 * fn(FF[(ds, n)]) for n in C.BUDGETS] for ds in C.DS_ES]) for k, fn in MZ.items()}
    L = [r'\begin{tabular}{llrrrrrr}', r'\toprule', r' & & \multicolumn{4}{c}{GG} & \multicolumn{2}{c}{CoTM rule} \\',
         r'\cmidrule(lr){3-6}\cmidrule(lr){7-8}',
         r'Dataset & $n$ & Flips & Opp., flips & Opp., selected & Opp., updates & All votes & Zeros skipped \\', r'\midrule']
    L += rows36(lambda ds, n: ' & '.join(f'{V[k][C.DS_ES.index(ds), C.BUDGETS.index(n)]:.1f}' for k in ('req', 'dis', 'wall', 'wupd', 'co', 'cz')))
    w('tab_flipall.tex', '\n'.join(L + [r'\bottomrule', r'\end{tabular}']) + '\n')
    L = [r'\begin{tabular}{rrrr}', r'\toprule', r'Budget $n$ & GG & CoTM rule & CoTM rule, zeros skipped \\', r'\midrule']
    for j, n in enumerate(C.BUDGETS):
        L.append(f'{n} & ' + ' & '.join(f'{V[k][:, j].mean():.1f} ({V[k][:, j].min():.1f} to {V[k][:, j].max():.1f})' for k in ('wupd', 'co', 'cz')) + r' \\')
    w('tab_flipc.tex', '\n'.join(L + [r'\bottomrule', r'\end{tabular}']) + '\n')
    amt = lambda key, n: np.mean([FF[(ds, n)][key] / FF[(ds, n)]['nz'] for ds in C.DS_ES])
    for n, nm in ((200, 'twohundred'), (1000, 'thousand')):
        mac('ffamt' + nm, f'{amt("co_upd", n) / amt("pi_upd", n):.1f}')
    sp_ = lambda n: 100 * np.mean([FF[(ds, n)]['pi'] / FF[(ds, n)]['nz'] for ds in C.DS_ES])
    mac('ffpifirst', f'{sp_(50):.0f}'); mac('ffpilast', f'{sp_(2000):.0f}')
    pr = np.array([100 * x['dis'] / x['nz'] for x in FF.values()])
    rt = lambda n: [FF[(ds, n)]['co_upd'] / FF[(ds, n)]['pi_upd'] for ds in C.DS_ES]
    for n, nm in ((200, 'twohundred'), (1000, 'thousand')):
        mac('ffamt' + nm + 'min', f'{min(rt(n)):.1f}'); mac('ffamt' + nm + 'max', f'{max(rt(n)):.1f}')
    # one table with the remaining numbers of the comparison of GG-TL with the CoTM and the TM, per combination
    if all(SR.values()) and EXT_OK:
        hol = {k: dict(zip(ALLC, holm_adj([R.welch(mv(SR[('gg_lintern', *q)], k), mv(SR[('cotm', *q)], k)) for q in ALLC]))) for k in ('test_bacc', 'test_acc')}
        p5 = dict(zip(ALLC, P5))
        mk_ = lambda d, q: sgn(d) + ('' if q <= 0.05 else r'$^{\circ}$')

        def more(ds, n):
            c = [mk_(X5[(ds, n)][0].mean() - X5[(ds, n)][1].mean(), p5[(ds, n)])]
            for k in ('test_bacc', 'test_acc'):
                c.append(mk_(mv(SR[('gg_lintern', ds, n)], k).mean() - mv(SR[('cotm', ds, n)], k).mean(), hol[k][(ds, n)]))
            x = ext_or_base('gg_lintern', ds, n)
            for b in ('cotm', 'tmu_tm'):
                if b == 'tmu_tm' and R.get(ds, b, n) is None:
                    c.append('--')
                    continue
                y = np.asarray(ext_or_base(b, ds, n))
                c.append(mk_(x.mean() - y.mean(), R.welch(x, y)))
            i = 3 * ALLC.index((ds, n))
            c += [f'{np.mean([len(e) for e in EP[m][i:i + 3]]):.0f}' for m in ('gg_lintern', 'cotm')]
            return ' & '.join(c + [f'{100 * FF[(ds, n)]["pi"] / FF[(ds, n)]["nz"]:.0f}', f'{FF[(ds, n)]["co_upd"] / FF[(ds, n)]["pi_upd"]:.1f}'])
        L = [r'\begin{tabular}{llrrrrrrrrr}', r'\toprule', r' & & Seeds 4 to 8 & \multicolumn{2}{c}{Seeds 2 to 8} & \multicolumn{2}{c}{Extended grids} & \multicolumn{2}{c}{Epochs} & \multicolumn{2}{c}{Feedback} \\',
             r'\cmidrule(lr){3-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}\cmidrule(lr){10-11}',
             r'Dataset & $n$ & Macro F1 & Bal.\ acc. & Accuracy & CoTM & TM & GG-TL & CoTM & $\pi$ (\%) & Ratio \\', r'\midrule']
        w('tab_more.tex', '\n'.join(L + rows36(more) + [r'\bottomrule', r'\end{tabular}']) + '\n')
    mac('ffpairmin', f'{pr.min():.1f}'); mac('ffpairmax', f'{pr.max():.1f}')
    al = [x['alpha_last'] for x in FF.values()]
    mac('ffalphamin', f'{min(al):.1f}'); mac('ffalphamax', f'{max(al):.1f}')
    mac('ffflipmax', f'{V["dis"].max():.1f}')                              # share of the requested flips, without weights
    mac('ffcothousand', f'{V["co"][:, 4].mean():.0f}')
    for k in MZ:
        mac(f'ff{k}min', f'{V[k].min():.1f}'); mac(f'ff{k}max', f'{V[k].max():.1f}'); mac(f'ff{k}mean', f'{V[k].mean():.1f}')
        if k == 'wupd':
            mac('ffagree', f'{np.floor(100 - V[k].max()):.0f}')
        mac(f'ff{k}largemax', f'{V[k][:, 2:].max():.1f}')                # 200 clauses or more
else:
    note(f'final-run flip diagnostic incomplete ({sum(os.path.exists(p) for p in FF.values())} of 36)')

# ---- A10: long-training study
import a10_tables                                         # noqa: E402
a10_tables.build(w, mac, DSN)
# models at 2000 clauses under both protocols (main paper), T2 from above
T1 = [(a10_tables.LABEL[m], [a10_tables.X(m, ds, 2000).mean() for ds in C.DS_ES]) for m in ('co', 'ct', 'gg_tl', 'grad')]
L = [r'\begin{tabular}{l' + 'r' * 7 + '}', r'\toprule', 'Model & ' + ' & '.join(DSN[ds] for ds in C.DS_ES) + r' & Mean \\', r'\midrule']
for hd, T_ in (('150-epoch protocol, seeds 2 to 8', T1), ('Early-stopping protocol, seeds 1 to 3', [q for q in T2[:-2] if q[0] != NAME['cotm']]), ('Linear models on the same input bits, seeds 1 to 3', T2[-2:])):
    L += ([r'\midrule'] if T_ is not T1 else []) + ([r'\multicolumn{8}{@{}l}{\emph{' + hd + r'}} \\'] if hd else [])
    L += [nm + ' & ' + ' & '.join(f'{x:.1f}' for x in v) + f' & {np.mean(v):.1f}' + r' \\' for nm, v in T_]
w('tab_all2000.tex', '\n'.join(L + [r'\bottomrule', r'\end{tabular}']) + '\n')
_sv = [LIN[(ds, 'linsvm')][0].mean() - a10_tables.X('ct', ds, 2000).mean() for ds in C.DS_ES]        # linear SVM minus CoTM with GG feedback
# means over the six tasks at 200 clauses: 150 epochs for the CoTM with GG feedback, early stopping for the others
for _m in ('cotm_gg', 'fptm', 'gg_hidtern', 'tnn'):
    _v = [a10_tables.X('ct', ds, 200).mean() if _m == 'cotm_gg' else f1(ds, _m, 200)[0] for ds in C.DS_ES]
    mac('meantwo' + _m.replace('_', ''), f'{np.mean(_v):.1f}')
mac('linctmin', f'{min(_sv):.1f}'); mac('linctmax', f'{max(_sv):.1f}'); mac('linctpos', str(sum(x > 0 for x in _sv)))
if all(SR.values()):
    # GG-TL at the tuned budgets in the two protocols, same seeds
    TN = [a10_tables.X('gg_tl', ds, n).mean() - mv(SR[('gg_lintern', ds, n)]).mean() for ds in C.DS_ES for n in (200, 1000)]
    mac('protdiffmean', f'{np.mean(np.abs(TN)):.1f}'); mac('protdiffmax', f'{np.max(np.abs(TN)):.1f}')
    mac('protdiffmaxat', '%s at %d clauses' % [(DSN[ds], n) for ds in C.DS_ES for n in (200, 1000)][int(np.argmax(np.abs(TN)))])

# ---- A13 to A16: image tasks, separate processes because experiments/a13.py is bound to one task
import subprocess                                         # noqa: E402
subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'image_tables.py'), OUT], check=True)
IM = json.load(open(os.path.join(OUT, 'image_macros.json')))
_lib = IM.pop('_lib', [])
if all(TCO.values()) and _lib:                            # tuned TMU classifier with 200 clauses: against the CoTM on the image tasks, and with early stopping against the CoTM with one draw
    assert len(_lib) == 2 and all(d < 0 for d, _ in _lib)
    _t = [[mv(TCO[ds]).mean() - mv(final_runs('cotm', ds, 200)).mean(), sig(mv(TCO[ds]), mv(final_runs('cotm', ds, 200))) != ''] for ds in C.DS_ES]
    assert len(_t) == 6 and not any(d > 0 and s for d, s in _t)
    mac('libmaxlead', f'{max(d for d, _ in _t):.1f}'); mac('libsigbelow', a10_tables.WORD[sum(d < 0 and s for d, s in _t)])
    print('tuned TMU classifier minus the CoTM on the image tasks', _lib, 'minus the CoTM with one draw', [(round(d, 2), s) for d, s in _t])
w('tab_datac.tex', _c.replace(r'\bottomrule', '\\midrule\n' + IM.pop('_datarow') + '\n' + IM.pop('_datarow2') + '\n\\bottomrule') + '\n')
for k, v in IM.items():
    mac(k, v)
for f in ('image_macros', 'clause_macros', 'k49_macros', 'k49_study', 'k49_cmp', 'gtsrb_macros', 'gtsrb_study', 'gtsrb_cmp'):
    os.remove(os.path.join(OUT, f + '.json'))

# ------------------------------------------------------------------ macros
w('results_macros.tex', '%% Generated by gg-th/analysis/paper_tables.py. Do not edit by hand.\n' +
  '\n'.join(f'\\newcommand{{\\r{k}}}{{{v}}}' for k, v in sorted(MAC.items())) + '\n')

# ------------------------------------------------------------------ figure
plt.rcParams.update({'font.size': 11.5, 'axes.titlesize': 12, 'xtick.labelsize': 10.5, 'ytick.labelsize': 10.5,
                     'pdf.fonttype': 42})
# black only: models differ by marker, marker fill and line style
STY = {'gg_lintern': ('black', 's', '--', 'white'), 'gg_linr': ('black', 'X', '-', 'black'),
       'gg_hidtern': ('black', 'P', '-', 'black'), 'cotm': ('black', 'v', ':', 'black'),
       'tmu_tm': ('black', 'p', (0, (1, 3)), 'white'), 'fptm': ('black', 'X', (0, (3, 1, 1, 1, 1, 1)), 'white'),
       'tnn': ('black', '^', (0, (8, 3)), 'white')}
SVM = ('black', '-', 1.1)                    # linear support vector machine, no clause budget: horizontal line
fig = plt.figure(figsize=(8.8, 5.7))
LW = {'cotm': 2.4}
gs = GridSpec(3, 3, height_ratios=[0.12, 1, 1], hspace=0.58, wspace=0.24, figure=fig)
lax = fig.add_subplot(gs[0, :])
lax.axis('off')
present = [m for m in COLS if m not in ('gg_linr', 'tmu_tm') and any(k[1] == m for k in R.rows)]
lax.legend([Line2D([], [], color=STY[m][0], marker=STY[m][1], ls=STY[m][2], mfc=STY[m][3], lw=LW.get(m, 1.1), ms=5.5) for m in present] +
           [Line2D([], [], color=SVM[0], ls=SVM[1], lw=SVM[2])],
           [NAME[m] for m in present] + ['Linear SVM'], loc='center', ncol=len(present) + 1, frameon=False, fontsize=11,
           handlelength=3.0, columnspacing=0.9)
for i, ds in enumerate(C.DS_ES):
    ax = fig.add_subplot(gs[1 + i // 3, i % 3])
    for m in present:
        v = R.rows.get((ds, m), [])
        if not v:
            continue
        col, mk, ls, mf = STY[m]
        ax.errorbar([q['clauses'] for q in v], [q['f1'][0] for q in v],
                    yerr=[0 if np.isnan(q['f1'][1]) else q['f1'][1] for q in v],
                    color=col, marker=mk, ls=ls, mfc=mf, ms=5, lw=LW.get(m, 1.1), capsize=2)
    ax.axhline(LIN[(ds, 'linsvm')][0].mean(), color=SVM[0], ls=SVM[1], lw=SVM[2], zorder=1)
    ax.set_ylim(top=max(ax.get_ylim()[1], LIN[(ds, 'linsvm')][0].mean() + 2))
    ax.set_xscale('log')
    ax.set_xlim(35, 2700)
    ax.set_xticks([50, 100, 200, 500, 1000, 2000], ['50', '100', '200', '500', '1k', '2k'])
    ax.xaxis.set_minor_formatter(tk.NullFormatter())
    ax.set_title(f'({chr(97 + i)}) {DSN[ds]}, {C.M[ds]} classes')
    if i >= 3:
        ax.set_xlabel('Total clauses')
    if i % 3 == 0:
        ax.set_ylabel('Test macro F1 (%)')
    ax.grid(alpha=0.3)
fig.savefig(os.path.join(OUT, 'fig_budget.pdf'), bbox_inches='tight')
fig.savefig(os.path.join(OUT, 'fig_budget.png'), dpi=200, bbox_inches='tight')
print('wrote tables, macros and figure to', OUT)
