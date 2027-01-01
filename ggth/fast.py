"""Fast clause bank (C kernel of ggth/fast.c), bit-identical to ClauseBank and used with train.py --fast."""
import ctypes
import os
import subprocess
import tempfile
import numpy as np
import ggth.tm as tm
from ggth.tm import ClauseBank

_HERE = os.path.dirname(os.path.abspath(__file__))
_lib = None


def _load():
    """Compile the kernel into a private temporary folder of this process and load it."""
    global _lib
    if _lib is None:
        with tempfile.TemporaryDirectory() as tmp:
            so = os.path.join(tmp, 'fast.so')
            subprocess.run([os.environ.get('CC', 'gcc'), '-O3', '-march=native', '-ffp-contract=off', '-fno-math-errno', '-shared', '-fPIC', '-w',
                            os.path.join(_HERE, 'fast.c'), '-o', so], check=True)
            _lib = ctypes.CDLL(so)
        i64, vp = ctypes.c_int64, ctypes.c_void_p
        _lib.pack_samples.argtypes = [vp, i64, i64, i64, vp]
        _lib.eval.argtypes = [vp, vp, i64, vp, vp, i64, i64, ctypes.c_int, vp]
        _lib.feedback.argtypes = [vp, vp, vp, i64, i64, i64, ctypes.c_float, vp, vp, i64, vp, vp, vp, vp]
        _lib.feedback_counts.argtypes = _lib.feedback.argtypes
        _lib.all_classes.argtypes = [vp, i64, i64, vp, vp, i64, vp, vp, vp, vp, vp, vp, vp]
        _lib.adam.argtypes = [vp, vp, vp, vp, i64, vp]
        _lib.absolute.argtypes = [vp, vp, i64]
        _lib.ternary.argtypes = [vp, vp, i64, ctypes.c_float]
        _lib.gc_mask.argtypes = [vp, i64, i64, i64, vp, vp]
        _lib.gc_act.argtypes = [vp, vp, vp, i64, ctypes.c_int, ctypes.c_double]
        _lib.gc_step.argtypes = [vp, vp, vp, i64, i64, i64, vp, vp, i64, vp, vp, ctypes.c_int, ctypes.c_double, ctypes.c_float, vp]
        _lib.gc_step.restype = ctypes.c_int
        for f in (_lib.pack_samples, _lib.eval, _lib.adam, _lib.absolute, _lib.ternary, _lib.gc_mask, _lib.gc_act):
            f.restype = None
        _lib.feedback.restype = ctypes.c_int
    return _lib


def _p(a):
    return a.ctypes.data


def _words(o):
    return 8 * ((2 * o + 511) // 512)


def _get_rng(rng):
    """State of a PCG64 generator as six 64-bit words for the C code."""
    st = rng.bit_generator.state
    assert st['bit_generator'] == 'PCG64'
    M = (1 << 64) - 1
    a, b = st['state']['state'], st['state']['inc']
    return np.array([a >> 64, a & M, b >> 64, b & M, st['has_uint32'], st['uinteger']], np.uint64)


def _set_rng(rng, r):
    st = rng.bit_generator.state
    st['state']['state'] = (int(r[0]) << 64) | int(r[1])
    st['has_uint32'], st['uinteger'] = int(r[4]), int(r[5])
    rng.bit_generator.state = st


class Split:
    """Boolean inputs of one data split with the packed bits of their negated literals."""

    def __init__(self, X):
        self.X = np.ascontiguousarray((np.asarray(X) != 0).astype(np.uint8))
        B, o = self.X.shape
        self.P = np.empty((B, _words(o)), np.uint64)
        _load().pack_samples(_p(self.X), B, o, _words(o), _p(self.P))

    def __len__(self):
        return len(self.X)


class FastClauseBank(ClauseBank):
    """Automaton states in one byte (state - 1) with the include masks kept as bits. Needs N = 128."""

    def __init__(self, n_clauses, n_feat, N=128, s=10.0, rng=None):
        assert N == 128, 'the C kernel supports 256 automaton states only'
        self.n, self.o, self.N, self.s, self.rng = n_clauses, n_feat, N, s, rng
        self.A = np.full((n_clauses, 2 * n_feat), N - 1, np.uint8)
        self.I = np.zeros((n_clauses, _words(n_feat)), np.uint64)
        self.len = np.zeros(n_clauses, np.int32)

    @property
    def C(self):
        return self.A.astype(np.int16) + 1

    def mean_literals(self):
        return float(self.len.mean())

    def evaluate_split(self, split, idx=None, train=True):
        n, W = self.I.shape
        if idx is not None:
            idx = np.ascontiguousarray(idx, dtype=np.int64)
        B = len(split) if idx is None else len(idx)
        c = np.empty((B, n), np.float32)
        _load().eval(_p(split.P), None if idx is None else _p(idx), B, _p(self.I), _p(self.len), n, W, int(train), _p(c))
        return c

    def feedback_split(self, split, idx, c, SI, SII, counts=False):
        r = _get_rng(self.rng)
        idx = np.ascontiguousarray(idx, dtype=np.int64)
        c, SI, SII = (np.ascontiguousarray(z, dtype=np.float32) for z in (c, SI, SII))
        f = _load().feedback_counts if counts else _load().feedback
        rc = f(_p(self.A), _p(self.I), _p(self.len), self.n, self.o, self.I.shape[1], self.s, _p(split.X), _p(idx), len(idx),
               _p(c), _p(SI), _p(SII), _p(r))
        assert rc == 0, 'batch size above 255 or more than 8192 features'
        _set_rng(self.rng, r)


def _adam_step(self, grads):
    """Adam.step on float32 arrays without temporary arrays."""
    self.t += 1
    k = np.array([self.b1, 1 - self.b1, self.b2, 1 - self.b2, 1 - self.b1 ** self.t, 1 - self.b2 ** self.t, self.lr, self.eps],
                 np.float32)
    for p, m, v, g in zip(self.p, self.m, self.v, grads):
        g = np.ascontiguousarray(g)
        assert p.dtype == m.dtype == v.dtype == g.dtype == np.float32 and p.flags.c_contiguous
        _load().adam(_p(p), _p(m), _p(v), _p(g), p.size, _p(k))


def _ternarize(Wr, frac=0.7):
    y = np.empty_like(Wr)
    _load().absolute(_p(Wr), _p(y), Wr.size)
    _load().ternary(_p(Wr), _p(y), Wr.size, frac * np.mean(y))
    return y


def _all_class_update(W, v, c, y, T, rng):
    B, n = c.shape
    m = len(W)
    v = v.astype(np.float64)
    d = (T + v) / (2 * T)
    d[np.arange(B), y] = (T - v[np.arange(B), y]) / (2 * T)
    d1, d2 = d.astype(np.float32), (d / (m - 1)).astype(np.float32)
    SI, SII, dW = np.empty((B, n), np.float32), np.empty((B, n), np.float32), np.empty((m, n), np.float32)
    W, c, y, r = np.ascontiguousarray(W), np.ascontiguousarray(c), np.ascontiguousarray(y, dtype=np.int64), _get_rng(rng)
    assert W.dtype == c.dtype == np.float32
    work = np.empty(2 * m * n + 2 * n, np.uint8)
    assert _load().all_classes(_p(W), m, n, _p(c), _p(y), B, _p(d1), _p(d2), _p(SI), _p(SII), _p(dW), _p(r), _p(work)) == 0
    _set_rng(rng, r)
    return SI, SII, dW


def enable():
    """Use the C kernels for the optimizer and the ternary quantizer of ggth/tm.py."""
    _load()
    tm.Adam.step = _adam_step
    tm.ternarize = _ternarize
    tm.all_class_update = _all_class_update
