"""The LSTM corrector must have a correct gradient, or its training is a fake."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.lstm import LSTMCorrector, make_sequences


def _loss(model, X, central, y):
    deltas, _ = model.forward(X)
    logits = central + deltas
    logits = logits - logits.max(2, keepdims=True)
    p = np.exp(logits)
    p /= p.sum(2, keepdims=True)
    T, B, _ = X.shape
    rows = np.arange(B)
    return float(-np.log(np.maximum(p[:, rows, y], 1e-9)).mean())


def test_lstm_gradient_matches_finite_differences():
    rng = np.random.default_rng(0)
    model = LSTMCorrector(input_dim=6, hidden=4, out_dim=5, seed=1)
    X = rng.standard_normal((3, 2, 6)).astype(np.float32)
    central = rng.standard_normal((3, 2, 5)).astype(np.float32)
    y = np.array([1, 3])
    deltas, cache = model.forward(X)
    logits = central + deltas
    logits = logits - logits.max(2, keepdims=True)
    p = np.exp(logits)
    p /= p.sum(2, keepdims=True)
    d = p.copy()
    for t in range(3):
        d[t, np.arange(2), y] -= 1.0
    d /= (3 * 2)
    grads = model.backward(d.astype(np.float32), cache)
    eps = 1e-3
    for name, idx in (("wx", (0, 0)), ("wh", (1, 1)), ("wo", (0, 0)), ("b", (2,))):
        arr = getattr(model, name)
        old = float(arr[idx])
        arr[idx] = old + eps
        lp = _loss(model, X, central, y)
        arr[idx] = old - eps
        lm = _loss(model, X, central, y)
        arr[idx] = old
        num = (lp - lm) / (2 * eps)
        ana = float(grads[name][idx])
        assert abs(num - ana) < 2e-2 * max(1.0, abs(num)), (name, num, ana)


def test_sequences_are_aligned_with_central_logits():
    rng = np.random.default_rng(2)
    p = rng.random((300, 44)).astype(np.float32)
    p /= p.sum(1, keepdims=True)
    y = rng.integers(0, 44, size=300)
    logits = np.log(p + 1e-9).astype(np.float32)
    X, Y, L = make_sequences(p, y, logits, 0, n_seq=5)
    assert X.shape[0] == Y.shape[0] == L.shape[0] == 12
    assert X.shape[2] == 44 + 3
    # the central logits of a step must match the probabilities of that step
    assert np.allclose(np.exp(L[0, 0]) / np.exp(L[0, 0]).sum(), X[0, 0, :44], atol=1e-5)


def test_corrector_training_reduces_loss():
    rng = np.random.default_rng(3)
    model = LSTMCorrector(input_dim=6, hidden=6, out_dim=5, seed=2)
    X = rng.standard_normal((4, 8, 6)).astype(np.float32)
    central = rng.standard_normal((4, 8, 5)).astype(np.float32)
    y = rng.integers(0, 5, size=8)
    first = None
    for _ in range(40):
        m = model.step(X, central, y, lr=0.1)
        if first is None:
            first = m["loss"]
    assert m["loss"] < first
