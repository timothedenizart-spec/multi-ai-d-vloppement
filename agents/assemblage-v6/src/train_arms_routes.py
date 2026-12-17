"""Fonctions partagées v4 : calibration compteurs, sélection, jeu de validation fixe."""
from __future__ import annotations

import numpy as np
import torch

from pulse.tokenizer import token_batch
from swarm_v2 import ACTIVE_LAYERS, ACTIVE_N, NEIGHBORS, WIDTH


def make_fixed_val_set(data, n_windows: int = 32, seq_len: int = 128):
    ids = data.val_ids
    nw = ids.numel() // (seq_len + 1)
    starts = [int(i * nw / n_windows) * (seq_len + 1) for i in range(n_windows)]
    xs = torch.stack([ids[s : s + seq_len] for s in starts])
    ys = torch.stack([ids[s + 1 : s + seq_len + 1] for s in starts])
    return xs, ys


def route_numpy(h: np.ndarray, proj: np.ndarray, static):
    q = h.astype(np.float32) @ proj.astype(np.float32, copy=False)
    q = q / (np.linalg.norm(q, axis=1, keepdims=True) + 1e-8)
    signs = q > 0
    bits = (1 << np.arange(8, dtype=np.int64))
    code_hi = (signs[:, :8] * bits).sum(axis=1)
    code_lo = (signs[:, 8:16] * bits).sum(axis=1)
    bucket = ((code_hi * 256 + code_lo) * ACTIVE_LAYERS) >> 16
    cand = static.tables[bucket.astype(np.int64), code_lo.astype(np.int64)].astype(np.int64)
    g50 = bucket[:, None].astype(np.int64) * WIDTH + cand
    proto = static.proto[g50]
    prox = np.einsum("ni,nki->nk", q, proto)
    return cand, g50, prox


@torch.no_grad()
def collect_base_hidden(base, data, seed: int, n_batches: int = 32):
    base.eval()
    hs, ys = [], []
    for b in range(n_batches):
        x, y, _ = token_batch(data, 8, 128, 500_000 + b, seed=seed + 777)
        h = base.emb(x)
        h = h + base.memory(h)
        hs.append(h.reshape(-1, base.d_model).numpy().copy())
        ys.append(y.reshape(-1).numpy().copy())
    return np.concatenate(hs, axis=0), np.concatenate(ys, axis=0)


def calibrate_counters(base, spec, static, data, seed: int, task_labels: torch.Tensor,
                       exploration: float = 0.1):
    h, targets = collect_base_hidden(base, data, seed)
    proj = spec.q.weight.detach().numpy().T.copy()
    cand, g50, prox = route_numpy(h, proj, static)
    n_count = np.zeros(ACTIVE_N, dtype=np.uint16)
    s_count = np.zeros(ACTIVE_N, dtype=np.uint16)
    rng = np.random.default_rng(seed + 31337)
    tgt_tasks = task_labels[torch.from_numpy(targets)].numpy().astype(np.uint8)
    total = rewards = 0
    for i in range(len(h)):
        if rng.random() < exploration:
            pick = int(rng.integers(0, NEIGHBORS))
        else:
            gg = g50[i]
            p = (s_count[gg].astype(np.float32) + 1.0) / (n_count[gg].astype(np.float32) + 2.0)
            p = p + 1e-4 * prox[i]
            pick = int(np.argmax(p))
        gid = int(g50[i, pick])
        ok = int((gid % 10) == int(tgt_tasks[i]))
        n_count[gid] = min(int(n_count[gid]) + 1, 65535)
        s_count[gid] = min(int(s_count[gid]) + ok, 65535)
        total += 1
        rewards += ok
    return n_count, s_count, {
        "signals": total, "train_reward_rate": rewards / max(total, 1),
        "visited_neurons": int((n_count > 0).sum()),
        "n_bytes": int(n_count.nbytes), "s_bytes": int(s_count.nbytes),
    }


@torch.no_grad()
def eval_selection(model, xsel, ysel, task_labels, mode: str = "learned") -> dict:
    model.eval()
    if not hasattr(model, "spec") or model.spec is None:
        return {}
    h = model.base.emb(xsel)
    h = h + model.base.memory(h)
    h, tp, _ = model.bridge_forward(h)
    stats = model.spec.selection_stats(h, tp, task_labels[ysel], mode=mode)
    stats["signals"] = int(ysel.numel())
    model.train()
    return stats
