"""Étape 3 : un seul essai de correction de l'interférence Titans + TTT.

Correction testée : la mémoire est lue sur l'état GRU brut, et le TTT travaille
aussi sur cet état brut. Les deux lectures sont faites sur la même entrée, donc
la lecture mémoire est figée pour le pas et le TTT ne peut plus la déplacer.

Comparaison : Titans seul (0,996 à d=1000), les deux sans correction (0,340).
Usage : python -m bench.interference   -> results/interference.csv
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bench.assoc import evaluate  # noqa: E402
from bench.common import write_csv  # noqa: E402
from pulse.assoc_data import VOCAB, make_batch  # noqa: E402
from pulse.model import build, count_params  # noqa: E402
from pulse.train import set_seed  # noqa: E402


def train(name: str, steps: int, seed: int = 1337, batch=32, lr=5e-3):
    set_seed(seed)
    gen = np.random.default_rng(seed)
    model = build(name, VOCAB)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    import math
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
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--out", default="results/interference.csv")
    a = ap.parse_args()
    rows = []
    for name in ("both", "both_fixed"):
        model = train(name, a.steps, seed=a.seed)
        acc = {d: evaluate(model, d) for d in (10, 100, 1000)}
        rows.append([name, count_params(model), a.steps, a.seed,
                     round(acc[10], 4), round(acc[100], 4), round(acc[1000], 4)])
        print(f"{name:12s} d10={acc[10]:.3f} d100={acc[100]:.3f} "
              f"d1000={acc[1000]:.3f}", flush=True)
    write_csv(a.out, ["bras", "params", "pas", "graine", "acc_d10", "acc_d100",
                      "acc_d1000"], rows)


if __name__ == "__main__":
    main()
