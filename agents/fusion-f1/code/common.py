"""Shared LM/task training helpers."""
import numpy as np
import torch
from pulse import train as T


def lm_step_fn(data, bs, seq_len, seed):
    rng = np.random.default_rng(seed)
    ids = data["train"]

    def fn(i):
        s = rng.integers(0, len(ids) - seq_len - 2, size=bs)
        X = np.stack([ids[k:k + seq_len] for k in s])
        Y = np.stack([ids[k + 1:k + seq_len + 1] for k in s])
        return torch.as_tensor(X, dtype=torch.long), torch.as_tensor(Y, dtype=torch.long)
    return fn


def task_step_fn(suite, name, bs, seed, rep=None):
    rng = np.random.default_rng(seed)

    def fn(i):
        X, Y = suite.batch(name, bs, rng)
        if rep is not None and rep.store:
            r = rep.sample(bs, rng, T=X.shape[1])
            if r is not None:
                X = np.concatenate([X, r[0]], 0)
                Y = np.concatenate([Y, np.where(r[1] < 0, -100, r[1])], 0)
        return torch.as_tensor(X, dtype=torch.long), torch.as_tensor(Y, dtype=torch.long)
    return fn
