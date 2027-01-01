"""Boolean encoding of the German Traffic Sign Recognition Benchmark (study A16).

GTSRB (Stallkamp et al., Neural Networks 32 (2012) 323-332, doi:10.1016/j.neunet.2012.02.016): photographs of single traffic signs, 43
classes, official training and test sets. Every image is cropped to its annotated region of interest, converted to gray (ITU-R 601-2),
scaled to 32 x 32 pixels (bilinear with antialiasing, Pillow) and encoded as in prep_image.py: one bit per pixel, adaptive Gaussian
thresholding with window size 11 and constant 2. This gives 1024 bits.
Validation: the training images come in tracks, i.e., about 30 images of one physical sign. In every class, 10 % of the tracks (rounded, at
least one) are drawn with seed 0 and held out, so no sign occurs in both parts.

  python data_prep/prep_gtsrb.py <dl_dir>
dl_dir holds GTSRB_Final_Training_Images.zip, GTSRB_Final_Test_Images.zip and GTSRB_Final_Test_GT.zip from
https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370/published-archive.html (linked by https://benchmark.ini.rub.de/).
Writes <GGTH_DATA>/gtsrb/prepared.npz and meta.json, the format of ggth.data.
"""
import csv
import hashlib
import io
import json
import os
import sys
import zipfile

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prep_image import threshold  # noqa: E402
from prep_text import OUT  # noqa: E402

SIZE, CLASSES, FRAC = 32, 43, 0.10
FILES = ('GTSRB_Final_Training_Images.zip', 'GTSRB_Final_Test_Images.zip', 'GTSRB_Final_Test_GT.zip')


def rows(z, name):
    return list(csv.DictReader(io.StringIO(z.read(name).decode()), delimiter=';'))


def image(z, name, r):
    x = Image.open(io.BytesIO(z.read(name))).convert('RGB')
    assert x.size == (int(r['Width']), int(r['Height'])), name
    x = x.crop((int(r['Roi.X1']), int(r['Roi.Y1']), int(r['Roi.X2']) + 1, int(r['Roi.Y2']) + 1))
    return np.asarray(x.convert('L').resize((SIZE, SIZE), Image.Resampling.BILINEAR), np.uint8)


def main(dl):
    tr, te, gt = (zipfile.ZipFile(os.path.join(dl, f)) for f in FILES)
    X, y, track = [], [], []
    for k in range(CLASSES):
        d = f'GTSRB/Final_Training/Images/{k:05d}'
        for r in rows(tr, f'{d}/GT-{k:05d}.csv'):
            assert int(r['ClassId']) == k
            X.append(image(tr, f'{d}/{r["Filename"]}', r)); y.append(k); track.append(int(r['Filename'].split('_')[0]))
    R = rows(gt, 'GT-final_test.csv')
    Xt = np.stack([image(te, f'GTSRB/Final_Test/Images/{r["Filename"]}', r) for r in R])
    yt = np.array([int(r['ClassId']) for r in R], np.int64)
    X, y, track = np.stack(X), np.array(y, np.int64), np.array(track)
    rng, va, nt = np.random.default_rng(0), np.zeros(len(y), bool), []
    for k in range(CLASSES):
        t = np.unique(track[y == k])
        h = rng.choice(t, max(1, round(FRAC * len(t))), replace=False)
        va |= (y == k) & np.isin(track, h)
        nt.append((len(t), len(h)))
    B, Bt = threshold(X), threshold(Xt)
    o = dict(Btr=B[~va], ytr=y[~va], Bva=B[va], yva=y[va], Bte=Bt, yte=yt)
    os.makedirs(os.path.join(OUT, 'gtsrb'), exist_ok=True)
    np.savez(os.path.join(OUT, 'gtsrb', 'prepared.npz'), **o)
    c = np.bincount(o['ytr'], minlength=CLASSES)
    raw = {x.tobytes() for x in X}
    meta = dict(name='gtsrb', leaves=[str(k) for k in range(CLASSES)], features=B.shape[1], source='GTSRB, https://benchmark.ini.rub.de/',
                sizes={k: int(len(o['y' + k])) for k in ('tr', 'va', 'te')}, density=float(o['Btr'].mean()),
                active_per_sample=float(o['Btr'].sum(1).mean()), train_class_min=int(c.min()), train_class_max=int(c.max()),
                tracks=int(sum(a for a, _ in nt)), tracks_validation=int(sum(b for _, b in nt)), tracks_class_min=int(min(a for a, _ in nt)),
                test_images_also_in_training=int(sum(x.tobytes() in raw for x in Xt)),
                sha256={f: hashlib.sha256(open(os.path.join(dl, f), 'rb').read()).hexdigest() for f in FILES})
    json.dump(meta, open(os.path.join(OUT, 'gtsrb', 'meta.json'), 'w'), indent=1)
    print({k: v for k, v in meta.items() if k != 'leaves'})
    print('mean class size of the training part', len(o['ytr']) / CLASSES)


if __name__ == '__main__':
    main(sys.argv[1])
