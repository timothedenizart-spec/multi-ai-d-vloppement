"""Independent LSTM corrector (spec section 13).

It reads the central output, detects errors, keeps the correct parts, produces a correction
and evaluates the quality of its own changes. It has its own training cycle and its own
reward, and uses the task identity to adapt its treatment.
"""
import numpy as np

from . import config as C


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


class LSTMCorrector:
    def __init__(self, input_dim: int = C.LSTM_INPUT, hidden: int = C.LSTM_HIDDEN,
                 out_dim: int = C.K_JOINT, seed: int = C.SEED + 5):
        rng = np.random.default_rng(seed)
        s = C.LSTM_INIT
        self.wx = rng.standard_normal((4 * hidden, input_dim), dtype=np.float32) * s / np.sqrt(input_dim)
        self.wh = rng.standard_normal((4 * hidden, hidden), dtype=np.float32) * s / np.sqrt(hidden)
        self.b = np.zeros(4 * hidden, dtype=np.float32)
        self.b[hidden:2 * hidden] = 1.0          # forget gate starts open
        self.wo = rng.standard_normal((out_dim, hidden), dtype=np.float32) * s / np.sqrt(hidden)
        self.bo = np.zeros(out_dim, dtype=np.float32)
        self.hidden = hidden
        # input normalisation: the raw features are probabilities in [0,1] plus a constant
        # task indicator, so their scale is small and uneven. The normaliser is fitted on the
        # training sequences only and saved with the weights.
        self.mu = np.zeros(input_dim, dtype=np.float32)
        self.sd = np.ones(input_dim, dtype=np.float32)
        # strength of the correction, chosen on an internal validation by the guard
        self.alpha = 1.0
        self.m = {k: np.zeros_like(getattr(self, k)) for k in ("wx", "wh", "b", "wo", "bo")}

    # ---------- normalisation ----------
    def set_normalizer(self, X: np.ndarray) -> dict:
        flat = X.reshape(-1, X.shape[-1])
        self.mu = flat.mean(0).astype(np.float32)
        self.sd = (flat.std(0) + 1e-6).astype(np.float32)
        return {"input_mean": float(flat.mean()), "input_std": float(flat.std()),
                "feature_mu_absmean": float(np.abs(self.mu).mean()),
                "feature_sd_range": [float(self.sd.min()), float(self.sd.max())]}

    def _prep(self, X: np.ndarray) -> np.ndarray:
        return ((X - self.mu) / self.sd).astype(np.float32)

    # ---------- forward ----------
    def forward(self, X: np.ndarray):
        """X: (T, B, D) -> delta logits (T, B, K) and cache."""
        X = self._prep(X)
        T, B, _ = X.shape
        H = self.hidden
        h = np.zeros((B, H), dtype=np.float32)
        c = np.zeros((B, H), dtype=np.float32)
        cache = []
        deltas = np.empty((T, B, self.wo.shape[0]), dtype=np.float32)
        for t in range(T):
            z = X[t] @ self.wx.T + h @ self.wh.T + self.b
            i = sigmoid(z[:, :H])
            f = sigmoid(z[:, H:2 * H])
            o = sigmoid(z[:, 2 * H:3 * H])
            g = np.tanh(z[:, 3 * H:])
            c_prev = c
            c = f * c_prev + i * g
            tc = np.tanh(c)
            h_new = o * tc
            deltas[t] = h_new @ self.wo.T + self.bo
            cache.append((X[t], h, c_prev, i, f, o, g, tc, h_new))
            h = h_new
        return deltas, cache

    # ---------- backward ----------
    def backward(self, ddelta: np.ndarray, cache: list):
        T = len(cache)
        H = self.hidden
        gwx = np.zeros_like(self.wx)
        gwh = np.zeros_like(self.wh)
        gb = np.zeros_like(self.b)
        gwo = np.zeros_like(self.wo)
        gbo = np.zeros_like(self.bo)
        dh_next = np.zeros((ddelta.shape[1], H), dtype=np.float32)
        dc_next = np.zeros((ddelta.shape[1], H), dtype=np.float32)
        for t in range(T - 1, -1, -1):
            X_t, h_prev, c_prev, i, f, o, g, tc, h = cache[t]
            gwo += ddelta[t].T @ h
            gbo += ddelta[t].sum(0)
            dh = ddelta[t] @ self.wo + dh_next
            dc = dc_next + dh * o * (1 - tc ** 2)
            do = dh * tc
            di = dc * g
            df = dc * c_prev
            dg = dc * i
            dz = np.concatenate([di * i * (1 - i), df * f * (1 - f),
                                 do * o * (1 - o), dg * (1 - g ** 2)], axis=1)
            gwx += dz.T @ X_t
            gwh += dz.T @ h_prev
            gb += dz.sum(0)
            dh_next = dz @ self.wh
            dc_next = dc * f
        return {"wx": gwx, "wh": gwh, "b": gb, "wo": gwo, "bo": gbo}

    def step(self, X, central_logits, y, lr: float = C.LSTM_LR, momentum: float = 0.9) -> dict:
        """One training step. y may be (B,) for a single label or (T,B) for one label per step."""
        T, B, _ = X.shape
        y_last = np.asarray(y)[-1] if np.ndim(y) == 2 else np.asarray(y)
        ystep = np.asarray(y) if np.ndim(y) == 2 else np.broadcast_to(np.asarray(y), (T, B))
        deltas, cache = self.forward(X)
        logits = central_logits + deltas
        logits = logits - logits.max(2, keepdims=True)
        p = np.exp(logits)
        p /= p.sum(2, keepdims=True)
        rows = np.arange(B)
        loss = float(-np.log(np.maximum(p[:, rows, ystep], 1e-9)).mean())
        acc_after = float((p[-1].argmax(1) == y_last).mean())
        acc_before = float((central_logits[-1].argmax(1) == y_last).mean())
        d = p.copy()
        for t in range(T):
            d[t, rows, ystep[t]] -= 1.0
        d /= (T * B)
        grads = self.backward(d.astype(np.float32), cache)
        for k, g in grads.items():
            self.m[k] = momentum * self.m[k] - lr * g
            getattr(self, k)[...] += self.m[k]
        reward = 0.5 * acc_after + 0.5 * max(0.0, acc_after - acc_before + 0.5)
        return {"loss": loss, "acc_before": acc_before, "acc_after": acc_after,
                "reward": round(float(reward), 4)}

    def correct(self, X: np.ndarray, central_logits: np.ndarray) -> np.ndarray:
        """Apply the correction only with the strength the guard accepted on validation."""
        if self.alpha <= 0.0:
            return central_logits
        deltas, _ = self.forward(X)
        return central_logits + self.alpha * deltas

    def calibrate(self, X: np.ndarray, central_logits: np.ndarray, y: np.ndarray) -> dict:
        """Guard: keep the correction only if it improves held-out examples.
        X is (T,B,D); the accuracy is read on the last step, against central_logits (B,K)."""
        deltas, _ = self.forward(X)
        last = deltas[-1]
        table = []
        for a in C.LSTM_ALPHAS:
            acc = float(((central_logits + a * last).argmax(1) == y).mean())
            table.append({"alpha": float(a), "val_acc": round(acc, 4)})
        before = table[0]["val_acc"]
        best = max(table, key=lambda r: (r["val_acc"], -r["alpha"]))
        self.alpha = float(best["alpha"]) if best["val_acc"] > before else 0.0
        return {"before": before, "after": best["val_acc"], "alpha": self.alpha,
                "table": table, "applied": bool(self.alpha > 0.0)}

    def save(self, path: str) -> None:
        np.savez(path, wx=self.wx, wh=self.wh, b=self.b, wo=self.wo, bo=self.bo,
                 mu=self.mu, sd=self.sd, alpha=np.asarray(self.alpha, dtype=np.float32))

    @classmethod
    def load(cls, path: str) -> "LSTMCorrector":
        m = cls()
        with np.load(path) as z:
            m.wx, m.wh, m.b, m.wo, m.bo = z["wx"], z["wh"], z["b"], z["wo"], z["bo"]
            if "mu" in z.files:
                m.mu, m.sd = z["mu"], z["sd"]
            if "alpha" in z.files:
                m.alpha = float(z["alpha"])
        return m


def make_sequences(p: np.ndarray, y: np.ndarray, logits: np.ndarray, task: int,
                   seq_len: int = C.LSTM_SEQ_LEN, n_seq: int | None = None, seed: int = 0):
    """Turn per-example central probabilities into time series for the corrector.
    Returns X (T,B,D), Y (T,B) and the matching central logits (T,B,K).

    n_seq=None covers every example once, in non-overlapping sequences. The first pass drew
    96 sequences with replacement, so 96 x 12 = 1 152 examples carried the whole training
    while the test used 1 200 different ones.
    """
    rng = np.random.default_rng(C.SEED + 11 + task + seed)
    onehot = np.zeros((p.shape[0], len(C.TASKS)), dtype=np.float32)
    onehot[:, C.TASKS.index(task)] = 1.0
    feats = np.concatenate([p, onehot], axis=1)
    n_total = p.shape[0] // seq_len
    if n_seq is None:
        starts = np.arange(n_total) * seq_len
    else:
        starts = rng.integers(0, max(1, p.shape[0] - seq_len), size=n_seq)
    xs, ys, ls = [], [], []
    for start in starts:
        sl = slice(int(start), int(start) + seq_len)
        xs.append(feats[sl])
        ys.append(y[sl])
        ls.append(logits[sl])
    X = np.stack(xs).transpose(1, 0, 2)          # (T, n_seq, D)
    Y = np.stack(ys).transpose(1, 0)             # (T, n_seq)
    L = np.stack(ls).transpose(1, 0, 2)          # (T, n_seq, K)
    return X.astype(np.float32), Y.astype(np.int64), L.astype(np.float32)
