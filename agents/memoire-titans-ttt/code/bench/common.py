"""Outils partagés des benchmarks : entraînement, bpc, rappel par distance."""
from __future__ import annotations

import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pulse.data import load_tensors  # noqa: E402
from pulse.model import build, count_params  # noqa: E402
from pulse.train import batch_from, set_seed  # noqa: E402

LN2 = math.log(2.0)


def data(root="."):
    tr, va, te, nch = load_tensors(root)
    return tr, va, te, nch


def make_opt(model, lr=3e-3):
    return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01, betas=(0.9, 0.95))


def train_lm(arm, tr, steps=400, T=128, B=16, lr=3e-3, seed=1337, log_every=100,
             titans_variant="momentum", vocab=None, **kw):
    set_seed(seed)
    gen = np.random.default_rng(seed)
    model = build(arm, vocab, titans_variant=titans_variant, **kw)
    opt = make_opt(model, lr)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
    hist = []
    t0 = time.time()
    for step in range(1, steps + 1):
        x, y = batch_from(tr, B, T, gen)
        logits, _ = model(x)
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % log_every == 0:
            hist.append((step, float(loss)))
    return model, hist, time.time() - t0


@torch.no_grad()
def eval_bpc(model, tokens, n_chars, n_batches=20, T=128, B=16, seed=7):
    """Bits par caractère : nats/token divisés par les caractères par token."""
    gen = np.random.default_rng(seed)
    model.eval()
    tot_nll, tot_chars, tot_tok = 0.0, 0.0, 0
    for _ in range(n_batches):
        x, y = batch_from(tokens, B, T, gen)
        logits, _ = model(x)
        nll = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1),
                              reduction="none")
        tot_nll += float(nll.sum())
        tot_chars += float(n_chars[y.reshape(-1).numpy()].sum())
        tot_tok += y.numel()
    return (tot_nll / tot_chars) / LN2, tot_nll / tot_tok


@torch.no_grad()
def recall_report(model, tokens, n_batches=16, T=128, B=16, seed=11,
                  buckets=((1, 16), (17, 49), (50, 120), (121, 10 ** 9)), min_dist=9):
    """Exactitude sur les tokens déjà vus, par distance depuis l'occurrence précédente."""
    gen = np.random.default_rng(seed)
    model.eval()
    hit = {b: 0 for b in buckets}
    cnt = {b: 0 for b in buckets}
    for _ in range(n_batches):
        x, y = batch_from(tokens, B, T, gen)
        logits, _ = model(x)
        pred = logits.argmax(-1).numpy()
        xs, ys = x.numpy(), y.numpy()
        for i in range(xs.shape[0]):
            last = {}
            for t in range(T):
                tid = int(xs[i, t])
                if tid in last:
                    d = t - last[tid]
                    if d >= min_dist:
                        for b in buckets:
                            if b[0] <= d <= b[1]:
                                cnt[b] += 1
                                hit[b] += int(pred[i, t] == ys[i, t])
                                break
                last[tid] = t
    return {b: (hit[b] / cnt[b] if cnt[b] else float("nan"), cnt[b]) for b in buckets}


def write_csv(path, header, rows):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(header) + "\n")
        for r in rows:
            f.write(",".join(str(v) for v in r) + "\n")
    print(f"écrit {path} ({len(rows)} lignes)")
