"""Boolean encodings of WOS-46985 and of the ALeRCE labeled set.

  wos     WOS-46985 (Mendeley Data, doi:10.17632/9rw3vkcfy4.6). The classes are the distinct pairs of the two label files.
          Binary bag of words: presence of the 2000 words with the highest document frequency in the training part.
          Lowercase alphabetic tokens of length >= 2, scikit-learn English stop words removed.
  alerce  labeled set of the ALeRCE light curve classifier (Zenodo, doi:10.5281/zenodo.4279623), 152 features.
          Thermometer code: one bit per distinct octile of a feature, 1 if the value is at least the octile, and one bit for
          missing values if the training part has any. The octiles are computed on the training part.
  Both:   stratified split, 20 % for the test, then 10 % of the rest for validation (seed 0).

Writes <GGTH_DATA>/<name>/prepared.npz (Btr, ytr, Bva, yva, Bte, yte) and meta.json, the format of ggth.data, and compares
the SHA-256 of the arrays with the value of the data used in the paper.

  python data_prep/prep_wos_alerce.py wos <dir>       <dir> holds X.txt, YL1.txt and YL2.txt of the folder WOS46985
  python data_prep/prep_wos_alerce.py alerce <dir>    <dir> holds features_for_lc_classifier_20200609.csv and
                                                      labeled_set_lc_classifier_SanchezSaez_2020.csv
"""
import csv
import hashlib
import json
import os
import sys
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split

OUT = os.environ.get('GGTH_DATA', os.path.join(os.path.dirname(__file__), '..', 'data', 'TreeTM_datasets'))
PARTS = ('Btr', 'ytr', 'Bva', 'yva', 'Bte', 'yte')
SHA = dict(wos='876046e2a18ad2af6ac2ce7880d95511fbca94530977101af2b9beeaa7245b6c',
           alerce='a1bc080295719046b8d978a019fcb2d179023871016cb9fc9294d4e194f910d8')
ALERCE_CLASSES = ['SNIa', 'SNIbc', 'SNII', 'SLSN', 'QSO', 'AGN', 'Blazar', 'YSO', 'CV/Nova', 'LPV', 'E', 'DSCT', 'RRL', 'CEP',
                  'Periodic-Other']
# columns of the feature table that are not used
ALERCE_DROP = ['oid', 'MHAOV_Period_1', 'MHAOV_Period_2', 'MHPS_PN_flag_1', 'MHPS_PN_flag_2', 'MHPS_non_zero_1',
               'MHPS_non_zero_2', 'Mean_1', 'Mean_2', 'delta_mjd_fid_1', 'delta_mjd_fid_2', 'first_mag_1', 'first_mag_2',
               'iqr_1', 'iqr_2', 'last_mjd_before_fid_1', 'last_mjd_before_fid_2', 'mean_mag_1', 'mean_mag_2', 'min_mag_1',
               'min_mag_2', 'n_det_1', 'n_det_2', 'n_neg_1', 'n_neg_2', 'n_pos_1', 'n_pos_2', 'W1', 'W2', 'W3', 'W4',
               'g-r_ml']


def split(strata):
    """Row indices of the training, validation and test parts."""
    rest, te = train_test_split(np.arange(len(strata)), test_size=0.2, random_state=0, stratify=strata)
    tr, va = train_test_split(rest, test_size=0.1, random_state=0, stratify=strata[rest])
    return tr, va, te


def save(name, B, y, parts, leaves, bit_names, source):
    o = {}
    for k, ix in zip(('tr', 'va', 'te'), parts):
        o['B' + k], o['y' + k] = B[ix].astype(np.uint8), y[ix].astype(np.int64)
    os.makedirs(os.path.join(OUT, name), exist_ok=True)
    np.savez(os.path.join(OUT, name, 'prepared.npz'), **o)
    json.dump(dict(name=name, leaves=leaves, n_bits=len(bit_names), sizes={k: len(o['y' + k]) for k in ('tr', 'va', 'te')},
                   bit_names=bit_names, source=source), open(os.path.join(OUT, name, 'meta.json'), 'w'), indent=1)
    h = hashlib.sha256(b''.join(np.ascontiguousarray(o[k]).tobytes() for k in PARTS)).hexdigest()
    print(name, {k: o[k].shape for k in PARTS}, 'classes', len(leaves))
    print('SHA-256', h, 'same data as in the paper' if h == SHA[name] else 'DIFFERENT from the data of the paper')


def wos(d):
    text = open(os.path.join(d, 'X.txt'), encoding='utf-8').read().split('\n')
    lab = [[int(v) for v in open(os.path.join(d, f)).read().split()] for f in ('YL1.txt', 'YL2.txt')]
    pairs = list(zip(*lab))
    text = text[:len(pairs)]
    leaves = sorted(set(pairs))
    y = np.array([leaves.index(p) for p in pairs])
    parts = split(y)
    cv = CountVectorizer(stop_words='english', max_features=2000, binary=True, token_pattern=r'(?u)\b[a-zA-Z]{2,}\b',
                         dtype=np.uint8)
    cv.fit([text[i] for i in parts[0]])
    save('wos', cv.transform(text).toarray(), y, parts, [f'D{a}A{b}' for a, b in leaves],
         [f'contains "{w}"' for w in cv.get_feature_names_out()], 'WOS-46985, doi:10.17632/9rw3vkcfy4.6, CC BY 4.0')


def alerce(d):
    with open(os.path.join(d, 'labeled_set_lc_classifier_SanchezSaez_2020.csv')) as f:
        label = {r['oid']: r['classALeRCE'] for r in csv.DictReader(f)}
    X, cls = [], []
    with open(os.path.join(d, 'features_for_lc_classifier_20200609.csv')) as f:
        rows = csv.reader(f)
        head = next(rows)
        use = [i for i, h in enumerate(head) if h not in ALERCE_DROP]
        for r in rows:                                     # the order of the feature table fixes the split
            if r[0] in label:
                X.append([float(r[i]) if r[i] else np.nan for i in use])
                cls.append(label[r[0]])
    X, cls = np.array(X), np.array(cls)
    X[(X == -999) | np.isinf(X)] = np.nan
    parts = split(cls)
    bits, names = [], []
    for j, i in enumerate(use):
        v = X[parts[0], j]
        miss = np.isnan(v)
        for t in np.unique(np.quantile(v[~miss], np.arange(1, 8) / 8)):
            bits.append(X[:, j] >= t)                      # False for a missing value
            names.append(f'{head[i]} >= {t:g}')
        if miss.any():
            bits.append(np.isnan(X[:, j]))
            names.append(f'{head[i]} missing')
    y = np.array([ALERCE_CLASSES.index(c) for c in cls])
    save('alerce', np.stack(bits, 1), y, parts, ALERCE_CLASSES, names,
         'ALeRCE labeled set, doi:10.5281/zenodo.4279623, CC BY 4.0')


if __name__ == '__main__':
    dict(wos=wos, alerce=alerce)[sys.argv[1]](sys.argv[2])
