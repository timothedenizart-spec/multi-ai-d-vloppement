"""Coût : secondes par pas d'entraînement, pic RSS, paramètres, temps d'évaluation.

Chaque bras tourne dans son propre processus : le pic RSS n'est donc pas
contaminé par les bras précédents.

Usage : python -m bench.cost [--out results/cout.csv]
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bench.common import data, write_csv  # noqa: E402
from pulse.model import build, count_params  # noqa: E402
from pulse.train import batch_from, rss_mb, set_seed, time_steps  # noqa: E402

ARMS = ["base", "titans", "ttt", "both"]


def measure(arm: str, T: int, B: int):
    tr, va, te, nch = data(".")
    vocab = int(max(tr.max(), va.max(), te.max())) + 1
    set_seed(1337)
    model = build(arm, vocab)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    gen = __import__("numpy").random.default_rng(0)
    xb, yb = batch_from(tr, B, T, gen)

    def step():
        logits, _ = model(xb)
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), yb.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    s = time_steps(step, 3, 15)
    peak = rss_mb()
    with torch.no_grad():
        s_eval = time_steps(lambda: model(xb), 1, 5)
    return [arm, count_params(model), round(s, 4), round(s_eval, 4), round(peak, 1), T, B]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/cout.csv")
    ap.add_argument("--arm", default=None)
    ap.add_argument("--T", type=int, default=128)
    ap.add_argument("--B", type=int, default=16)
    a = ap.parse_args()
    if a.arm:
        r = measure(a.arm, a.T, a.B)
        print(",".join(str(v) for v in r), flush=True)
        return
    rows = []
    for arm in ARMS:
        out = subprocess.run([sys.executable, "-m", "bench.cost", "--arm", arm,
                              "--T", str(a.T), "--B", str(a.B)],
                             capture_output=True, text=True, check=True).stdout.strip()
        r = out.splitlines()[-1].split(",")
        rows.append(r)
        print(f"{arm:8s} params={r[1]:>7s} {float(r[2]) * 1000:.1f} ms/pas "
              f"(éval {float(r[3]) * 1000:.1f} ms) pix_rss={r[4]} Mo", flush=True)
    write_csv(a.out, ["bras", "params", "s_par_pas", "s_par_pas_eval", "pic_rss_Mo", "T", "B"],
              rows)


if __name__ == "__main__":
    main()
