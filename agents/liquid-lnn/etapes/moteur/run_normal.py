"""Exécution normale (mono-processus) du bras liquide read4, référence d'invariance.

Même flux que experiments/train_lm.py : mêmes tirages, même graine, même optimiseur,
même planificateur. Sert à comparer les poids et le BPC avec l'exécution par étapes.

Usage :
  .venv/bin/python agents/liquid-lnn/etapes/moteur/run_normal.py \
      --out .work_etapes/normal_read4 --steps 120 --blocks-meta 12 10
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from liq_stages import (ARMS, PROJECT_ROOT, batch_from, evaluate, load_data,  # noqa: E402
                        weight_hash)
from pulse_lnn.model import ModelConfig, TinyLM, lm_loss  # noqa: E402
from pulse_lnn.utils import PeakRSS, set_seed  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(PROJECT_ROOT, ".work_etapes", "normal_read4"))
    ap.add_argument("--steps", type=int, default=120)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seqlen", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--arm", default="read4")
    ap.add_argument("--d-emb", type=int, default=64)
    ap.add_argument("--d-hidden", type=int, default=96)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--blocks", type=int, default=12)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    torch.set_num_threads(a.threads)
    t0 = time.perf_counter()
    set_seed(a.seed)
    data = load_data()
    V = data["tok"].vocab_size
    mode, units = ARMS[a.arm]
    model = TinyLM(ModelConfig(vocab_size=V, mode=mode, liquid_units=units,
                               d_emb=a.d_emb, d_hidden=a.d_hidden))
    initial_hash = weight_hash(model)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=a.lr, total_steps=a.steps, pct_start=0.1)
    gen = torch.Generator().manual_seed(a.seed)
    ids = data["ids"]["train"]
    step_times, losses = [], []
    grad_max, unstable = 0.0, False
    block_times, block_hashes = [], []
    tb = time.perf_counter()
    for step in range(1, a.steps + 1):
        ts = time.perf_counter()
        x = batch_from(ids, a.batch, a.seqlen, gen)
        loss = lm_loss(model(x), x)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
        grad_max = max(grad_max, gn)
        if not math.isfinite(float(loss.detach())) or not math.isfinite(gn):
            unstable = True
            break
        opt.step()
        sched.step()
        step_times.append(time.perf_counter() - ts)
        losses.append(float(loss.detach()))
        if step % (a.steps // a.blocks) == 0:
            block_times.append(round(time.perf_counter() - tb, 4))
            block_hashes.append(weight_hash(model))
            tb = time.perf_counter()
    train_wall = time.perf_counter() - t0
    t1 = time.perf_counter()
    bpc_val = evaluate(model, data["ids"]["val"], data["tpc"]["val"], n_batches=30)
    bpc_test = evaluate(model, data["ids"]["test"], data["tpc"]["test"], n_batches=30)
    eval_wall = time.perf_counter() - t1
    peak = PeakRSS().read()
    wall = time.perf_counter() - t0
    out_pt = os.path.join(a.out, "model_state.pt")
    torch.save({"model": model.state_dict(), "cfg": model.cfg.__dict__, "step": a.steps}, out_pt)
    res = {
        "mode": "normal", "arm": a.arm, "params": model.n_params(),
        "liquid_params": model.liquid_params(), "seed": a.seed, "steps": a.steps,
        "batch": a.batch, "seqlen": a.seqlen, "lr": a.lr, "threads": a.threads,
        "initial_weight_hash": initial_hash, "weight_hash": weight_hash(model),
        "block_times_s": block_times, "block_hashes": block_hashes,
        "loss_first": losses[0], "loss_last": losses[-1],
        "grad_norm_max": grad_max, "unstable": unstable,
        "s_per_step_median": sorted(step_times)[len(step_times) // 2],
        "s_per_step_mean": sum(step_times) / len(step_times),
        "compute_train_s": sum(step_times),
        "train_wall_s": train_wall, "eval_wall_s": eval_wall, "wall_s": wall,
        "peak_rss_mb": peak, "bpc_val": round(bpc_val, 4), "bpc_test": round(bpc_test, 4),
        "bpc_val_full": bpc_val, "bpc_test_full": bpc_test,
    }
    with open(os.path.join(a.out, "normal_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    print(json.dumps({k: res[k] for k in ("weight_hash", "bpc_val", "bpc_test",
                                          "s_per_step_mean", "peak_rss_mb", "wall_s")}, indent=1))


if __name__ == "__main__":
    main()
