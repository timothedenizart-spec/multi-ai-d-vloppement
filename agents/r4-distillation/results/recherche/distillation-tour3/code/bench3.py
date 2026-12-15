#!/usr/bin/env python3
"""Throughput bench: characters/s and steps/s of the training loop, right now.

Run it before every pair of compared arms, so a slow or busy machine is recorded
next to the result instead of being hidden inside a bpc difference.
"""
import argparse
import json
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "results/recherche/distillation-tour3/code")
import lab3 as L  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--ctx", type=int, default=64)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--tag", default="pair")
    ap.add_argument("--out", default="results/recherche/distillation-tour3/bench.csv")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(0)
    vocab = json.load(open("data/vocab.json"))
    stoi = {c: i for i, c in enumerate(vocab)}
    arr = L.load_ids("data/train.txt", stoi)
    rng = np.random.default_rng(0)
    cfg = {"d": a.d, "layers": a.layers, "heads": a.heads, "ctx": a.ctx}
    m = L.build(cfg, len(vocab))
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    for _ in range(5):  # warm up the threads
        xb, yb, _ = L.sample(arr, a.ctx, a.batch, rng)
        loss = F.cross_entropy(m(xb).reshape(-1, len(vocab)), yb.reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
    t0 = time.time()
    for _ in range(a.steps):
        xb, yb, _ = L.sample(arr, a.ctx, a.batch, rng)
        loss = F.cross_entropy(m(xb).reshape(-1, len(vocab)), yb.reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
    dt = time.time() - t0
    row = {"tag": a.tag, "ts": time.strftime("%H:%M:%S"), "threads": a.threads,
           "cfg": f"d{a.d}L{a.layers}c{a.ctx}b{a.batch}", "steps_per_s": round(a.steps / dt, 2),
           "chars_per_s": round(a.steps * a.batch * a.ctx / dt, 0)}
    with open(a.out, "a") as f:
        f.write(",".join(str(v) for v in row.values()) + "\n")
    print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
