"""Check that the C kernel (train.py --fast) gives the same logs as the NumPy clause layer, bit for bit.

  GGTH_DATA=/path/to/TreeTM_datasets python tests/check_fast.py [--datasets r52,alerce] [--epochs 2]

Every readout and feedback option is trained with both. Exit code 0 if every logged value except the time matches.
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
OPTS = {
    'gg_tl': ['--readout', 'gg_lintern', '--lr', '0.001'],
    'sign_only': ['--readout', 'gg_lintern', '--lr', '0.001', '--prob_rule', 'const', '--lam', '0.1'],
    'sgd': ['--readout', 'gg_lintern', '--lr', '0.001', '--prob_rule', 'sgd', '--lam', '30'],
    'lg_tl': ['--readout', 'gg_lintern', '--lr', '0.001', '--prob_rule', 'lg', '--lam', '30'],
    'exact': ['--readout', 'gg_lintern', '--lr', '0.001', '--prob_rule', 'exact', '--lam', '30'],
    'fb_cotm': ['--readout', 'gg_lintern', '--lr', '0.001', '--fb', 'cotm', '--T', '20'],
    'fb_cotm0': ['--readout', 'gg_lintern', '--lr', '0.001', '--fb', 'cotm0', '--T', '20'],
    'no_pfac': ['--readout', 'gg_lintern', '--lr', '0.001', '--no_pfac'],
    'no_mag': ['--readout', 'gg_lintern', '--lr', '0.001', '--no_mag'],
    'no_bias': ['--readout', 'gg_lintern', '--lr', '0.001', '--no_bias'],
    'cotype': ['--readout', 'gg_lintern', '--lr', '0.001', '--fb', 'cotype'],
    'cotype0': ['--readout', 'gg_lintern', '--lr', '0.001', '--fb', 'cotype0'],
    'gg_th': ['--readout', 'gg_hidtern', '--lr', '0.001'],
    'gg_lin': ['--readout', 'gg_lin', '--lr', '0.001'],
    'lgtm': ['--readout', 'lgtm', '--lr', '0.1', '--lam', '100'],
    'cotm': ['--readout', 'cotm', '--T', '200'],
    'cotm_fns': ['--readout', 'cotm', '--T', '200', '--neg', 'focused'],
    'cotm_all': ['--readout', 'cotm', '--T', '200', '--neg', 'all'],
    'cotm_gg': ['--readout', 'cotm', '--T', '200', '--fb', 'gg_int'],
    'gg_pair': ['--readout', 'gg_lintern', '--lr', '0.001', '--fb', 'gg_pair'],
    'cotm_gg_pair': ['--readout', 'cotm', '--T', '200', '--fb', 'gg_int_pair'],
    'cotm_sep': ['--readout', 'cotm', '--T', '200', '--fb', 'cotm_sep'],
    'cotm_cotype': ['--readout', 'cotm', '--T', '200', '--fb', 'cotype_int'],
    'cotm_sep_fns': ['--readout', 'cotm', '--T', '200', '--fb', 'cotm_sep', '--neg', 'focused'],
    'cotm_gg_fns': ['--readout', 'cotm', '--T', '200', '--fb', 'gg_int', '--neg', 'focused'],
}

ap = argparse.ArgumentParser()
ap.add_argument('--datasets', default='r52,alerce')
ap.add_argument('--epochs', default='2')
ap.add_argument('--clauses', default='101')
ap.add_argument('--P', default='50')
A = ap.parse_args()
env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')


def one(job):
    ds, name, tmp = job
    logs = []
    for flag in ([], ['--fast']):
        out = os.path.join(tmp, f'{ds}_{name}_{len(flag)}.json')
        subprocess.run([sys.executable, os.path.join(ROOT, 'train.py'), '--dataset', ds, *OPTS[name], '--clauses', A.clauses,
                        '--s', '1.5', '--P', A.P, '--epochs', A.epochs, '--seed', '3', '--out', out, *flag],
                       check=True, stdout=subprocess.DEVNULL, env=env)
        logs.append(json.load(open(out))['epochs'])
    return ds, name, all(a[k] == b[k] for a, b in zip(*logs) for k in a if k != 'sec') and len(logs[0]) == len(logs[1]), logs[1][-1]


with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(13) as ex:
    ok = True
    for ds, name, same, last in ex.map(one, [(d, o, tmp) for d in A.datasets.split(',') for o in OPTS]):
        ok &= same
        print('MATCH   ' if same else 'MISMATCH', ds, name, 'val macro F1 %.4f' % last['val_f1'], 'fb %.3f' % last.get('fb_rate', float('nan')), flush=True)
sys.exit(0 if ok else 1)
