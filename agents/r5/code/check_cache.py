#!/usr/bin/env python3
"""Controle : le cache vectorise doit redonner exactement le calcul naif."""
import pathlib

import numpy as np

import common as C

ROOT = pathlib.Path(__file__).resolve().parent


def load(name):
    return np.frombuffer((ROOT / f"splits/{name}.txt").read_bytes(), dtype=np.uint8)


def naive_logp(train, v, order, alpha=1.0):
    counts = {}
    for k in range(1, order + 1):
        d = {}
        for s in range(len(train) - k + 1):
            key = bytes(train[s:s + k])
            d[key] = d.get(key, 0) + 1
        counts[k] = d
    total = len(train)
    p1 = {b: (counts[1].get(bytes([b]), 0) + 0.5) / (total + 128.0) for b in range(256)}
    out = np.zeros(len(v))
    for i in range(len(v)):
        p = p1[int(v[i])]
        for k in range(2, min(order, i) + 1):
            ctx = bytes(v[i - k + 1:i])
            joint = ctx + bytes([int(v[i])])
            n_j = counts[k].get(joint, 0)
            n_c = counts[k - 1].get(ctx, 0)
            p = (n_j + alpha * p) / (n_c + alpha)
        out[i] = np.log(p + 1e-12)
    return out


if __name__ == "__main__":
    train = load("train")
    v = load("val")[:3000]
    cache = C.NGramCache(train, max_order=5)
    for order in (2, 3, 5):
        fast = cache.logp_targets(v, order)
        slow = naive_logp(train, v, order)
        d = np.abs(fast - slow)
        print(f"ordre {order}: ecart max={d.max():.6f} moyen={d.mean():.8f} "
              f"bpc vectorise={-fast.mean()/np.log(2):.4f} naif={-slow.mean()/np.log(2):.4f}")
