"""Pack the raw logs of studies A10, A11 and A13 to A23 (results_rev1/a10, a11, a13, a14, a15, a16, a16_cmp, a16_400, a17*, a18 to a23*, one file per run, not in the
repository) into results_rev1/<part>_logs/<model>.jsonl.gz, one line per finished run with all logged series in full precision.

  python analysis/pack_a10.py [a10|a11|a13|a14|a15|a16|a16_cmp|a16_400|a17|a17_k49|a17_gtsrb|a17_pilot|a18|a19|a20|a21|a21_k49|a21_gtsrb|a22|a22_k49|a22_gtsrb|a23|a23_k49|a23_gtsrb]
"""
import glob
import gzip
import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
PART = sys.argv[1] if len(sys.argv) > 1 else 'a10'
SRC, DST = os.path.join(ROOT, 'results_rev1', PART), os.path.join(ROOT, 'results_rev1', PART + '_logs')
SKIP = ('data', 'out', 'dump', 'resume', 'H', 'N')
os.makedirs(DST, exist_ok=True)
for d in sorted(glob.glob(os.path.join(SRC, '*'))):
    model, lines, open_ = os.path.basename(d), [], 0
    for f in sorted(glob.glob(os.path.join(d, '*.json'))):
        try:
            r = json.load(open(f))
        except Exception:                                  # written at this moment
            r = {}
        if not r.get('done'):
            open_ += 1
            continue
        keys = [k for k, v in r['epochs'][0].items() if k != 'epoch' and v is not None]
        a = r.get('args') or {k: v for k, v in r.items() if k not in ('epochs', 'done', 'best_epoch')}          # tmu_check.py has no args
        rec = {'run': os.path.basename(f)[:-5], 'args': {k: v for k, v in a.items() if k not in SKIP or (k == 'H' and model in ('gg_th', 'tnn'))}}
        rec.update({k: [e[k] for e in r['epochs']] for k in keys})
        rec['sec'] = [round(x, 2) for x in rec.pop('train_s', None) or rec['sec']]
        lines.append(json.dumps(rec))
    out = os.path.join(DST, model + '.jsonl.gz')
    with open(out, 'wb') as h, gzip.GzipFile(filename='', mode='wb', fileobj=h, mtime=0) as g:
        g.write(('\n'.join(lines) + '\n').encode() if lines else b'')
    print(f'{model}: {len(lines)} runs, {open_} unfinished, {os.path.getsize(out) / 1e6:.1f} MB', file=sys.stderr)
