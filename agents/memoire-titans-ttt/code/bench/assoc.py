"""Famille a) : rappel associatif synthétique, distances 10 / 100 / 1000 pas.

Bras : base, titans (3 variantes), ttt, both. Même budget de pas.
Usage : python -m bench.assoc [--steps 400] [--out results/assoc.csv]
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bench.common import write_csv  # noqa: E402
from pulse.assoc_data import VOCAB, make_batch, make_eval  # noqa: E402
from pulse.model import GRULM, count_params  # noqa: E402
from pulse.train import set_seed  # noqa: E402

ARMS = [("base", "none"), ("titans-none", "none"), ("titans-momentum", "momentum"),
        ("titans-gate", "gate"), ("ttt", "none"), ("both", "momentum")]


def build_arm(name: str):
    v = name.split("-")[1] if name.startswith("titans-") else "momentum"
    return GRULM(VOCAB, emb=64, hidden=128,
                 use_titans=name.startswith("titans") or name == "both",
                 titans_variant=v,
                 use_ttt=name == "ttt" or name == "both")


@torch.no_grad()
def evaluate(model, d: int, batch=32, n_batches=2, seed=99):
    gen = np.random.default_rng(seed + d)
    model.eval()
    hit, tot = 0, 0
    for _ in range(n_batches):
        x, y, m, _ = make_eval(gen, d, batch)
        logits, _ = model(torch.from_numpy(x))
        pred = logits.argmax(-1).numpy()
        hit += int((pred[m] == y[m]).sum())
        tot += int(m.sum())
    return hit / max(tot, 1)


def train_arm(name: str, steps: int, seed: int = 1337, batch=32, d_lo=8, d_hi=40,
              lr=5e-3):
    set_seed(seed)
    gen = np.random.default_rng(seed)
    import math
    model = build_arm(name)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
    t0 = time.time()
    for step in range(1, steps + 1):
        x, y, m, _ = make_batch(gen, batch, d_lo, d_hi)
        xb, yb = torch.from_numpy(x), torch.from_numpy(y)
        mb = torch.from_numpy(m)
        logits, _ = model(xb)
        loss = F.cross_entropy(logits[mb], yb[mb])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
    acc_train = float((logits[mb].argmax(-1) == yb[mb]).float().mean())
    return model, time.time() - t0, acc_train


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--out", default="results/assoc.csv")
    a = ap.parse_args()
    rows = []
    for name, _ in ARMS:
        t0 = time.time()
        model, secs, acc_tr = train_arm(name, a.steps, seed=a.seed)
        acc = {d: evaluate(model, d) for d in (10, 100, 1000)}
        rows.append([name, count_params(model), a.steps, a.seed,
                     round(acc_tr, 4), round(acc[10], 4), round(acc[100], 4),
                     round(acc[1000], 4), round(secs, 1)])
        print(f"{name:16s} params={count_params(model):7d} d10={acc[10]:.3f} "
              f"d100={acc[100]:.3f} d1000={acc[1000]:.3f} train_acc={acc_tr:.3f} "
              f"({secs:.0f}s)", flush=True)
    write_csv(a.out, ["bras", "params", "pas", "graine", "acc_train",
                      "acc_d10", "acc_d100", "acc_d1000", "secondes_train"], rows)


if __name__ == "__main__":
    main()
