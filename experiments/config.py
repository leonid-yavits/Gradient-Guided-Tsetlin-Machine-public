"""Shared experiment configuration: datasets, budgets, sample counts and the FPTM grid."""
import itertools
import math
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))

DS_ES = ('wos', 'alerce', 'r52', 'sector', 'rcv1', 'news20')   # text and tabular tasks
M = {'wos': 133, 'alerce': 15, 'r52': 52, 'sector': 105, 'rcv1': 51, 'news20': 20}            # classes
O = {'wos': 2000, 'alerce': 1172, 'r52': 2000, 'sector': 2000, 'rcv1': 2000, 'news20': 2000}  # Boolean features
PCLS = {'wos': 300, 'alerce': 4000, 'r52': 100, 'sector': 50, 'rcv1': 300, 'news20': 700}     # samples per class per epoch
for _ds, _v in dict(k49=(49, 784, 1000), gtsrb=(43, 1024, 800)).items():      # image tasks, experiments/a13.py and a15.py; not in DS_ES
    M[_ds], O[_ds], PCLS[_ds] = _v
BUDGETS = (50, 100, 200, 500, 1000, 2000)  # total clauses
SEEDS = (1, 2, 3)
ANCHORS = (200, 1000)       # tuned budgets


def anchor(n):
    return 200 if n <= 500 else 1000


# FPTM: clauses per class matched to the total budget, at least 2 (one positive, one negative)
def cpc(ds, n):
    return max(2, 2 * round(n / M[ds] / 2))


def fptm_grid(c):
    out = []
    for (L, LF), S, tm in itertools.product(((8, 4), (16, 8), (64, 32), (200, 200)), (100, 200, 1000), (1, 2)):
        out.append(dict(T=max(2, round(tm * math.sqrt(c / 2 * LF))), S=S, L=L, LF=LF))
    return out


def fptm_sizes(ds):
    """Budgets that map to distinct FPTM sizes (the first budget of each size is the one that is run)."""
    seen, out = set(), []
    for n in BUDGETS:
        if cpc(ds, n) not in seen:
            seen.add(cpc(ds, n))
            out.append(n)
    return out
