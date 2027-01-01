"""Boolean clauses trained by gradients, the baseline of study A17.

A clause layer with the inference of ClauseBank, but without automata. Every pair of clause j and literal i has a latent
weight w_ji in [0, 1] and the literal is included if w_ji > 0.5, as in the conjunction layer of the rule-based
representation learner (RRL, Wang et al., NeurIPS 2021, reference code https://github.com/12wang3/rrl). The forward pass is
Boolean. The readout gives dL/dc at the Boolean outputs, and three learners turn it into a gradient of w:

  log   gradient grafting: dL/dc times the derivative of the continuous conjunction 1 / (1 + sum_i h(w_ji)) over the false
        literals i, with h(w) = -log(1 - w), the logical activation function of the paper (class OriginalConjunctionLayer)
  nlaf  the same with h(w) = K a / (1 - a), a = (alpha w)^beta, K = alpha^beta / (1 - alpha^beta), alpha = 0.999, beta = 8,
        the later activation function of the reference code (class ConjunctionLayer, gamma = 1)
  ste   straight-through estimator: derivative of the Boolean conjunction with respect to the include mask, passed to w

Latent weights start uniformly in [0, 0.5], follow Adam and are clipped to [0, 1] (log: to [0, 0.999], so that h is finite).
"""
import numpy as np

from ggth.fast import FastClauseBank, _load, _p, _words

ALPHA, BETA = 0.999, 8
CAP = 0.999                                              # largest latent weight of the learner log


def activation(w, kind):
    """h(w) and h'(w), plain NumPy version of the C function gc_act."""
    if kind == 'log':
        return -np.log1p(-w), 1.0 / (1.0 - w)
    K = ALPHA ** BETA / (1.0 - ALPHA ** BETA)
    a = (ALPHA * w) ** BETA
    return K * a / (1.0 - a), K * BETA * ALPHA * (ALPHA * w) ** (BETA - 1) / (1.0 - a) ** 2


class GradClauseBank(FastClauseBank):
    def __init__(self, n_clauses, n_feat, rng, lr=1e-2, kind='log', decay=1.0, decay_epochs=10):
        assert kind in ('log', 'nlaf', 'ste'), kind
        self.n, self.o, self.kind, self.lr0, self.lr, self.decay, self.decay_epochs = n_clauses, n_feat, kind, lr, lr, decay, decay_epochs
        self.w = (0.5 * rng.random((n_clauses, 2 * n_feat), dtype=np.float32))
        self.m, self.v, self.t = np.zeros_like(self.w), np.zeros_like(self.w), 0
        self.I = np.zeros((n_clauses, _words(n_feat)), np.uint64)
        self.len = np.zeros(n_clauses, np.int32)
        self._mask()

    C = property(lambda self: self.w)

    def include(self):
        return self.w > 0.5

    def _mask(self):
        _load().gc_mask(_p(self.w), self.n, 2 * self.o, self.I.shape[1], _p(self.I), _p(self.len))

    def epoch(self, e):
        """Learning rate of epoch e = 0, 1, ...: lr * decay^(e // decay_epochs)."""
        self.lr = self.lr0 * self.decay ** (e // self.decay_epochs)

    def gradient(self, X, c, dc):
        """Plain NumPy version for the tests. dL/dw for a batch of Boolean inputs X (B, o), clause outputs c and dc = dL/dc, both (B, n)."""
        V = np.concatenate([1.0 - X.astype(np.float32), X.astype(np.float32)], axis=1)     # 1: false literal
        if self.kind == 'ste':
            viol = V @ self.include().astype(np.float32).T                                 # false included literals
            g = -(np.ascontiguousarray(dc * (viol < 0.5)).T @ V)                           # firing: each false literal would switch it off
            one = np.ascontiguousarray(dc * ((viol > 0.5) & (viol < 1.5)), dtype=np.float32)      # one false included literal: only this one counts
            return g - (one.T @ V) * self.include()
        h, dh = np.empty_like(self.w), np.empty_like(self.w)
        _load().gc_act(_p(self.w), _p(h), _p(dh), self.w.size, int(self.kind == 'nlaf'), ALPHA)
        soft = 1.0 / (1.0 + V @ h.T)
        G = np.ascontiguousarray(-dc * soft * soft, dtype=np.float32)
        g = G.T @ V
        g *= dh
        return g

    def step(self, split, idx, dc):
        """Adam step on the samples idx of a Split, the C version of gradient() followed by Adam and clipping."""
        self.t += 1
        k = np.array([0.9, 1 - 0.9, 0.999, 1 - 0.999, 1 - 0.9 ** self.t, 1 - 0.999 ** self.t, self.lr, 1e-8], np.float32)
        idx, dc = np.ascontiguousarray(idx, dtype=np.int64), np.ascontiguousarray(dc, dtype=np.float32)
        rc = _load().gc_step(_p(self.w), _p(self.m), _p(self.v), self.n, 2 * self.o, self.I.shape[1], _p(split.P), _p(idx), len(idx), _p(dc),
                             _p(self.I), ('log', 'nlaf', 'ste').index(self.kind), ALPHA, CAP if self.kind == 'log' else 1.0, _p(k))
        assert rc == 0
        self._mask()
