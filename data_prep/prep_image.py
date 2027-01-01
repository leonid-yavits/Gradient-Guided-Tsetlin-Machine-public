"""Boolean encoding of Kuzushiji-49 (study A13).

Kuzushiji-49 (Clanuwat et al., arXiv:1812.01718, https://github.com/rois-codh/kmnist, CC BY-SA 4.0): 28 x 28 gray images, 49 classes,
official split of 232,365 training and 38,547 test images. One bit per pixel, adaptive Gaussian thresholding with window size 11
and constant 2, as for Kuzushiji-MNIST in the convolutional TM (arXiv:1905.09688). A bit is 1 if the pixel exceeds the Gaussian
mean of its window minus 2. The result equals cv2.adaptiveThreshold(x, 1, ADAPTIVE_THRESH_GAUSSIAN_C, THRESH_BINARY, 11, 2).
Validation: stratified 10 % of the training images (seed 0), as for the text tasks. No feature selection.

  python data_prep/prep_image.py <dl_dir>
dl_dir holds k49-{train,test}-{imgs,labels}.npz from https://codh.rois.ac.jp/kmnist/dataset/k49/.
Writes <GGTH_DATA>/k49/prepared.npz and meta.json, the format of ggth.data.
"""
import hashlib
import json
import os
import sys

import numpy as np
from scipy.ndimage import correlate1d

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prep_text import OUT, split_val  # noqa: E402

WINDOW, CONST = 11, 2


def threshold(X):
    sigma = 0.3 * ((WINDOW - 1) * 0.5 - 1) + 0.8                       # OpenCV rule for the window size
    k = np.exp(-(np.arange(WINDOW) - WINDOW // 2) ** 2 / (2 * sigma ** 2))
    k /= k.sum()
    out = np.empty((len(X), X.shape[1] * X.shape[2]), np.uint8)
    for i in range(0, len(X), 20000):
        a = X[i:i + 20000].astype(np.float64)
        m = correlate1d(correlate1d(a, k, axis=1, mode='nearest'), k, axis=2, mode='nearest')
        out[i:i + 20000] = (a > np.rint(m) - CONST).reshape(len(a), -1)
    return out


def main(dl):
    f = {k: os.path.join(dl, f'k49-{k}.npz') for k in ('train-imgs', 'train-labels', 'test-imgs', 'test-labels')}
    D = {k: np.load(p, allow_pickle=False)['arr_0'] for k, p in f.items()}
    y, yt = D['train-labels'].astype(np.int64), D['test-labels'].astype(np.int64)
    B, Bt = threshold(D['train-imgs']), threshold(D['test-imgs'])
    a, b = split_val(y, 0.10)
    o = dict(Btr=B[a], ytr=y[a], Bva=B[b], yva=y[b], Bte=Bt, yte=yt)
    os.makedirs(os.path.join(OUT, 'k49'), exist_ok=True)
    np.savez(os.path.join(OUT, 'k49', 'prepared.npz'), **o)
    raw = {x.tobytes() for x in D['train-imgs']}
    c = np.bincount(o['ytr'], minlength=49)
    meta = dict(name='k49', leaves=[str(k) for k in range(49)], features=B.shape[1], source='Kuzushiji-49, https://github.com/rois-codh/kmnist',
                sizes={k: int(len(o['y' + k])) for k in ('tr', 'va', 'te')}, density=float(o['Btr'].mean()),
                active_per_sample=float(o['Btr'].sum(1).mean()), train_class_min=int(c.min()), train_class_max=int(c.max()),
                test_images_also_in_training=int(sum(x.tobytes() in raw for x in D['test-imgs'])),
                sha256={k: hashlib.sha256(open(p, 'rb').read()).hexdigest() for k, p in f.items()})
    json.dump(meta, open(os.path.join(OUT, 'k49', 'meta.json'), 'w'), indent=1)
    print({k: v for k, v in meta.items() if k != 'leaves'})


if __name__ == '__main__':
    main(sys.argv[1])
