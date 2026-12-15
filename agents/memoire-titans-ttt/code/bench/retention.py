"""Famille c) : rétention. Tâche A (langue) puis tâche B (rappel associatif).

Mesure : bpc(A) après A, bpc(A) après B (chute), exactitude sur B.
Usage : python -m bench.retention [--steps 250]
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bench.common import data, eval_bpc, write_csv  # noqa: E402
from pulse.assoc_data import VOCAB, make_batch, make_eval  # noqa: E402
from pulse.model import build, count_params  # noqa: E402
from pulse.train import batch_from, set_seed  # noqa: E402

ARMS = ["base", "titans", "ttt", "both"]


def train_A(model, tr, steps, T=128, B=16, lr=3e-3):
    gen = np.random.default_rng(1337)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01, betas=(0.9, 0.95))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
    for _ in range(steps):
        x, y = batch_from(tr, B, T, gen)
        logits, _ = model(x)
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()


def train_B(model, steps, batch=32, lr=5e-3):
    gen = np.random.default_rng(4242)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
    for _ in range(steps):
        x, y, m, _ = make_batch(gen, batch, 8, 40)
        xb, yb, mb = torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(m)
        logits, _ = model(xb)
        loss = F.cross_entropy(logits[mb], yb[mb])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()


def train_A_synth(model, steps, batch=32, lr=3e-3):
    """Tâche A alternative : langue synthétique (mélange de tokens sans grammaire)."""
    gen = np.random.default_rng(777)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01, betas=(0.9, 0.95))
    for _ in range(steps):
        x = gen.integers(0, VOCAB, size=(batch, 64))
        xb = torch.from_numpy(x.astype(np.int64))
        logits, _ = model(xb[:, :-1])
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), xb[:, 1:].reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()


@torch.no_grad()
def acc_B(model, d=10, batch=32, seed=5):
    gen = np.random.default_rng(seed)
    model.eval()
    x, y, m, _ = make_eval(gen, d, batch)
    logits, _ = model(torch.from_numpy(x))
    pred = logits.argmax(-1).numpy()
    return float((pred[m] == y[m]).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=250)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--out", default="results/retention.csv")
    a = ap.parse_args()
    tr, va, te, nch = data(".")
    vocab_lm = int(max(tr.max(), va.max(), te.max())) + 1
    vocab_max = max(vocab_lm, VOCAB)
    rows = []
    for arm in ARMS:
        set_seed(a.seed)
        t0 = time.time()
        model = build(arm, vocab_max)
        train_A(model, tr, a.steps)
        bpc_A0, _ = eval_bpc(model, va, nch)
        train_B(model, a.steps)
        bpc_A1, _ = eval_bpc(model, va, nch)
        ab = acc_B(model)
        rows.append([arm, count_params(model), a.steps, a.seed,
                     round(bpc_A0, 4), round(bpc_A1, 4), round(bpc_A1 - bpc_A0, 4),
                     round(ab, 4), round(time.time() - t0, 1)])
        print(f"{arm:8s} bpcA_avant={bpc_A0:.4f} bpcA_apres={bpc_A1:.4f} "
              f"chute={bpc_A1 - bpc_A0:+.4f} accB={ab:.3f} "
              f"({time.time() - t0:.0f}s)", flush=True)
    write_csv(a.out, ["bras", "params", "pas_par_tache", "graine", "bpc_A_avant",
                      "bpc_A_apres", "chute_A", "acc_B", "secondes"], rows)


if __name__ == "__main__":
    main()
