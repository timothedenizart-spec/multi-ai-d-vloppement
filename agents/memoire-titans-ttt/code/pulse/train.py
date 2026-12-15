"""Utilitaires d'entraînement et de mesure (graines, horloge, RSS)."""
from __future__ import annotations

import os
import random
import resource
import time

import numpy as np
import torch


def set_seed(seed: int = 1337) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(False)


def rss_mb() -> float:
    """Pic RSS du processus en Mo (ru_maxrss = Ko sous Linux)."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def batch_from(arr: np.ndarray, batch: int, T: int, gen: np.random.Generator):
    """Tire des fenêtres aléatoires contiguës ; cible = décalage d'un token."""
    ix = gen.integers(0, len(arr) - T - 1, size=batch)
    x = np.stack([arr[i: i + T] for i in ix])
    y = np.stack([arr[i + 1: i + T + 1] for i in ix])
    return torch.from_numpy(x.astype(np.int64)), torch.from_numpy(y.astype(np.int64))


def time_steps(fn, n_warm: int = 5, n: int = 30):
    """Médiane des secondes par pas (entraînement complet d'un pas)."""
    for _ in range(n_warm):
        fn()
    ds = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        ds.append(time.perf_counter() - t0)
    ds.sort()
    return ds[len(ds) // 2]


def ensure_dir(p: str) -> None:
    os.makedirs(os.path.dirname(p) or ".", exist_ok=True)
