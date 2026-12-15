"""Independent router network (spec section 9).

It learns the correspondence task -> symbolic identity, has its own training cycle and its
own reward, and signals when no identity matches well enough.
"""
import json
import os

import numpy as np

from . import config as C


def fingerprint(x: np.ndarray) -> np.ndarray:
    """Task fingerprint from a batch of encoded examples: mean and spread of the 350 dims."""
    return np.concatenate([x.mean(0), x.std(0)]).astype(np.float32)


class Router:
    def __init__(self, dim: int = 2 * C.DIM_INTERNAL, hidden: int = C.ROUTER_HIDDEN,
                 n_classes: int = len(C.TASKS), seed: int = C.SEED):
        rng = np.random.default_rng(seed)
        self.w1 = rng.standard_normal((dim, hidden), dtype=np.float32) / np.sqrt(dim)
        self.b1 = np.zeros(hidden, dtype=np.float32)
        self.w2 = rng.standard_normal((hidden, n_classes), dtype=np.float32) / np.sqrt(hidden)
        self.b2 = np.zeros(n_classes, dtype=np.float32)
        self.m = {k: np.zeros_like(v) for k, v in
                  (("w1", self.w1), ("b1", self.b1), ("w2", self.w2), ("b2", self.b2))}

    def forward(self, x: np.ndarray):
        h = np.tanh(x @ self.w1 + self.b1)
        z = h @ self.w2 + self.b2
        z = z - z.max(1, keepdims=True)
        p = np.exp(z)
        p /= p.sum(1, keepdims=True)
        return h, p

    def fit(self, x: np.ndarray, y: np.ndarray, epochs: int = C.ROUTER_EPOCHS,
            lr: float = C.ROUTER_LR, momentum: float = 0.9,
            calib_x: np.ndarray | None = None,
            percentile: float = C.ROUTER_REJECT_PERCENTILE) -> dict:
        """Own training cycle and own reward: reward = 1 when the task is identified.

        The rejection threshold is a percentile of the distance on `calib_x`, which must be
        the validation split: the test split never sets the threshold it is measured on.
        """
        n = x.shape[0]
        history = []
        for ep in range(epochs):
            h, p = self.forward(x)
            correct = p.argmax(1) == y
            reward = float(correct.mean())
            d = p.copy()
            d[np.arange(n), y] -= 1.0
            d /= n
            gw2 = h.T @ d
            gb2 = d.sum(0)
            dh = (d @ self.w2.T) * (1 - h ** 2)
            gw1 = x.T @ dh
            gb1 = dh.sum(0)
            for key, g in (("w1", gw1), ("b1", gb1), ("w2", gw2), ("b2", gb2)):
                self.m[key] = momentum * self.m[key] - lr * g
                getattr(self, key)[...] += self.m[key]
            if ep % 20 == 0 or ep == epochs - 1:
                history.append({"epoch": ep, "reward": round(reward, 4),
                                "loss": round(float(-np.log(np.maximum(p[np.arange(n), y], 1e-9)).mean()), 4)})
        # rejection rule: distance to the closest known task centroid, calibrated on validation
        self.centroids = np.stack([x[y == c].mean(0) for c in range(self.w2.shape[1])])
        calib = x if calib_x is None else np.asarray(calib_x, dtype=np.float32)
        d = np.linalg.norm(calib[:, None, :] - self.centroids[None, :, :], axis=2).min(1)
        self.dist_threshold = float(np.percentile(d, percentile))
        self.calib = {"source": "train" if calib_x is None else "validation",
                      "percentile": float(percentile), "n": int(d.size),
                      "distance_median": float(np.median(d))}
        return {"history": history, "final_reward": history[-1]["reward"],
                "distance_threshold": round(self.dist_threshold, 4), "calibration": self.calib}

    def route(self, fp: np.ndarray) -> dict:
        _, p = self.forward(fp[None, :])
        prob = float(p.max())
        cls = int(p.argmax())
        task = C.TASKS[cls]
        dist = float(np.linalg.norm(self.centroids - fp[None, :], axis=1).min())
        matched = bool(prob >= C.ROUTER_THRESHOLD and dist <= self.dist_threshold)
        return {"task": task, "task_name": C.TASK_NAMES[task], "symbol": C.TASK_SYMBOL[task],
                "confidence": round(prob, 4), "distance": round(dist, 4),
                "distance_threshold": round(self.dist_threshold, 4),
                "matched": matched, "probs": [round(float(v), 4) for v in p[0]]}

    def save(self, path: str) -> None:
        np.savez(path, w1=self.w1, b1=self.b1, w2=self.w2, b2=self.b2,
                 centroids=self.centroids, dist_threshold=np.asarray(self.dist_threshold))

    @classmethod
    def load(cls, path: str) -> "Router":
        r = cls()
        with np.load(path) as z:
            r.w1, r.b1, r.w2, r.b2 = z["w1"], z["b1"], z["w2"], z["b2"]
            r.centroids = z["centroids"]
            r.dist_threshold = float(z["dist_threshold"])
        return r


def identity_templates(net, memory: dict) -> dict:
    """One template per task: mean representation of the neurons that carry its identities.
    The templates come from the updated memory, so the router reads the current identities."""
    rows = {task: [] for task in C.TASKS}
    for rec in memory.values():
        task = int(rec["task"])
        rows.setdefault(task, [])
        for l, slot in rec["neurons"]:
            rows[task].append(np.asarray(net.reps[int(l), int(slot)], dtype=np.float32))
    out = {}
    for task, rs in rows.items():
        if rs:
            t = np.asarray(rs, dtype=np.float32).mean(0)
            out[task] = t / (np.linalg.norm(t) + 1e-9)
    return out


def identity_fingerprint(x: np.ndarray, templates: dict) -> np.ndarray:
    """Fingerprint of 700 dims plus the similarity with each task identity template."""
    base = fingerprint(x)
    m = x.mean(0)
    m = m / (np.linalg.norm(m) + 1e-9)
    sims = [float(m @ templates[t]) if t in templates else 0.0 for t in C.TASKS]
    return np.concatenate([base, np.asarray(sims, dtype=np.float32)]).astype(np.float32)


def build_identity_fingerprints(data: dict, split: str, templates: dict,
                                per_task: int = 240, seed: int = 0):
    xs, ys = [], []
    for task in C.TASKS:
        name = C.TASK_NAMES[task]
        x = data[f"{name}_{split}_x"]
        rng = np.random.default_rng(C.SEED + seed + task)
        for _ in range(per_task):
            idx = rng.choice(x.shape[0], size=8, replace=False)
            xs.append(identity_fingerprint(x[idx], templates))
            ys.append(C.TASKS.index(task))
    return np.stack(xs), np.asarray(ys, dtype=np.int64)


def build_fingerprints(data: dict, split: str, per_task: int = 240, seed: int = 0):
    xs, ys = [], []
    for task in C.TASKS:
        name = C.TASK_NAMES[task]
        x = data[f"{name}_{split}_x"]
        rng = np.random.default_rng(C.SEED + seed + task)
        for _ in range(per_task):
            idx = rng.choice(x.shape[0], size=8, replace=False)
            xs.append(fingerprint(x[idx]))
            ys.append(C.TASKS.index(task))
    return np.stack(xs), np.asarray(ys, dtype=np.int64)
