"""Agreement of the GG feedback type with the exact effect of a clause flip (study A8, descriptive, seed 1).

Repeats the seed-1 tuning run of GG-TL at the selected setting of both anchors and compares, for every sample and every
clause with g_j != 0, the direction requested by the gradient (flip if d_j g_j > 0, d_j = 1 - 2 c_j) with the sign of the
exact change u_j of log p_y when c_j is flipped. The statistics use no random numbers, so training is bit-identical.
  python experiments/flip_diag.py         (WORKERS=<processes>) writes results_rev1/flip/<dataset>_<n>.json
  python experiments/flip_diag.py final   study A9: seed-1 FINAL runs at all six budgets, with the share among requested
                                          flips and the same measure for the CoTM rule; writes results_rev1/flip_final/
"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import config as C                                                    # noqa: E402
import es                                                             # noqa: E402
import ggth.tm as tm                                                  # noqa: E402
import train                                                          # noqa: E402

OUT = os.path.join(C.ROOT, 'results_rev1', 'flip')


class Probe(tm.GGReadout):
    def train_step(self, c, y):
        z, (Wt, _) = self.forward(c)
        p = tm.softmax(z)
        a = float(self.a[0])
        dg = (1 - 2 * c) * a * (Wt[y] - p @ Wt)                       # d_j g_j
        u = tm.flip_loss_change(p, y, c, Wt, a)                          # L - L(flipped) = log p_y(flipped) - log p_y
        nz = np.abs(dg) > 1e-9
        d = 1.0 - p[np.arange(len(y)), y]
        mag = np.abs(dg)
        pi = d[:, None] * np.minimum(1.0, mag / (mag.mean(1, keepdims=True) + 1e-12))
        dis = nz & (dg > 0) & (u <= 0)
        s = self.__dict__.setdefault('st', dict(n=0, dis=0, pi=0.0, pidis=0.0, opp=0, viol=0, a=[]))
        s['n'] += int(nz.sum()); s['dis'] += int(dis.sum())
        s['pi'] += float(pi[nz].sum()); s['pidis'] += float(pi[dis].sum())
        s['opp'] += int((nz & (dg < 0) & (u > 1e-5)).sum())           # excluded by Proposition 1
        s['viol'] += int(((u > dg + 1e-4) | (u < dg - a * a / 2 - 1e-4)).sum())
        s['a'].append(a)
        return super().train_step(c, y)


class ProbeFinal(tm.GGReadout):
    """Study A9. GG and the CoTM rule on the same batches and ternary votes, against the exact effect u_j."""
    Tm = None                                                         # margin T/n of the CoTM rule, set per run

    def train_step(self, c, y):
        s = self.__dict__.setdefault('st', dict.fromkeys(('nz', 'req', 'dis', 'pi', 'pi_upd', 'pi_dis', 'opp', 'co_upd', 'co_dis',
                                                          'co_flip', 'co_flipdis', 'cz_upd', 'cz_dis', 'cz_flip', 'cz_flipdis'), 0.0))
        r2 = self.__dict__.setdefault('rng2', np.random.default_rng(20261223))
        z, (Wt, v) = self.forward(c)
        p, B, ar = tm.softmax(z), len(y), np.arange(len(y))
        a = float(self.a[0])
        dg = (1 - 2 * c) * a * (Wt[y] - p @ Wt)
        u = tm.flip_loss_change(p, y, c, Wt, a)
        nz, mag, on = np.abs(dg) > 1e-9, np.abs(dg), c > 0.5
        pi = (1.0 - p[ar, y])[:, None] * np.minimum(1.0, mag / (mag.mean(1, keepdims=True) + 1e-12))
        req = nz & (dg > 0)
        dis = req & (u <= 0)
        upd = nz & (req | on)                                         # Type II on a silent clause (kept silent) changes nothing
        for k, x in (('nz', nz), ('req', req), ('dis', dis), ('opp', nz & (dg < 0) & (u > 1e-5))):
            s[k] += int(x.sum())
        s['pi'] += float(pi[nz].sum()); s['pi_upd'] += float(pi[upd].sum()); s['pi_dis'] += float(pi[dis].sum())
        # CoTM rule (GGReadout.cotm_feedback) in expectation over its selection
        T = self.Tm * self.n
        vc = np.clip(v, -T, T)
        q = (y + r2.integers(1, self.m, size=B)) % self.m
        dy, dq = ((T - vc[ar, y]) / (2 * T))[:, None], ((T + vc[ar, q]) / (2 * T))[:, None]
        for k, py, ny, pq, nq in (('co', Wt[y] >= 0, Wt[y] < 0, Wt[q] >= 0, Wt[q] < 0),       # variant fb_cotm
                                  ('cz', Wt[y] > 0, Wt[y] < 0, Wt[q] > 0, Wt[q] < 0)):          # variant fb_cotm0, zero votes skipped
            p1 = 1 - (1 - dy * py) * (1 - dq * nq)
            p2 = (1 - (1 - dy * ny) * (1 - dq * pq)) * (1 - p1)
            flip = nz * (p1 * ~on + p2 * on)                          # Type I on a silent clause, Type II on a firing clause
            keep = nz * (p1 * on)                                     # Type I on a firing clause
            s[k + '_flip'] += float(flip.sum()); s[k + '_flipdis'] += float(flip[u <= 0].sum())
            s[k + '_upd'] += float(flip.sum() + keep.sum()); s[k + '_dis'] += float(flip[u <= 0].sum() + keep[u > 0].sum())
        return super().train_step(c, y)


def one_final(job):
    import rev1
    ds, n = job
    g = es.best_cfg('gg_lintern', ds, n)
    keep = {}
    ProbeFinal.Tm = rev1.fbcotm2_best(ds, C.anchor(n))['Tm']

    def make(kind, n_, m, rng, T=None, H=256, lr=2e-3, **abl):
        keep['ro'] = ProbeFinal(kind, n_, m, rng, H=H, lr=lr, T=T, **abl)
        return keep['ro']
    train.make_readout = make
    a = train.parser().parse_args(['--dataset', ds, '--readout', 'gg_lintern', '--clauses', str(n), '--s', str(g['s']),
                                   '--lr', str(g['lr']), '--P', str(C.PCLS[ds]), '--epochs', str(es.FINAL['epochs']),
                                   '--patience', str(es.FINAL['patience']), '--seed', '1'])
    log = train.run(a)
    s = keep['ro'].st
    ref = json.load(open(es.ofile('final', 'gg_lintern', ds, n, g, 1)))['epochs']
    out = dict(dataset=ds, n=n, cfg=g, Tm=ProbeFinal.Tm, epochs=len(log['epochs']), **s, alpha_last=float(keep['ro'].a[0]),
               identical=len(ref) == len(log['epochs']) and all(x['val_f1'] == y['val_f1'] for x, y in zip(log['epochs'], ref)))
    os.makedirs(OUT + '_final', exist_ok=True)
    json.dump(out, open(f'{OUT}_final/{ds}_{n}.json', 'w'), indent=1)
    return out


def one(job):
    ds, n = job
    g = es.best_cfg('gg_lintern', ds, n)
    keep = {}

    def make(kind, n_, m, rng, T=None, H=256, lr=2e-3, **abl):
        keep['ro'] = Probe(kind, n_, m, rng, H=H, lr=lr, T=T, **abl)
        return keep['ro']
    train.make_readout = make
    a = train.parser().parse_args(['--dataset', ds, '--readout', 'gg_lintern', '--clauses', str(n), '--s', str(g['s']),
                                   '--lr', str(g['lr']), '--P', str(C.PCLS[ds]), '--epochs', str(es.TUNE['epochs']),
                                   '--patience', str(es.TUNE['patience']), '--seed', '1'])
    log = train.run(a)
    s = keep['ro'].st
    ref = json.load(open(es.ofile('tune', 'gg_lintern', ds, n, g, 1)))['epochs']
    out = dict(dataset=ds, n=n, cfg=g, pairs=s['n'], differ=s['dis'] / s['n'], differ_weighted=s['pidis'] / s['pi'],
               opposite=s['opp'], bound_violations=s['viol'], alpha_first=s['a'][0], alpha_last=s['a'][-1],
               identical=all(x['val_f1'] == y['val_f1'] for x, y in zip(log['epochs'], ref)))
    os.makedirs(OUT, exist_ok=True)
    json.dump(out, open(f'{OUT}/{ds}_{n}.json', 'w'), indent=1)
    return out


if __name__ == '__main__':
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    fin = sys.argv[1:] == ['final']
    todo = [(ds, n) for n in (C.BUDGETS[::-1] if fin else (200, 1000)) for ds in C.DS_ES
            if not os.path.exists(f'{OUT}{"_final" if fin else ""}/{ds}_{n}.json')]
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", 2))) as ex:
        for r in ex.map(one_final if fin else one, todo):
            print(r, flush=True)
