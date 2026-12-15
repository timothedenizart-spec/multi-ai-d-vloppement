"""Contrôle v3 : socle seul, mêmes 600 pas, mêmes batches (3601..4200), même lr 1.5e-3, sans aucun pont."""
from __future__ import annotations

import argparse
import multiprocessing as mp
import time

import numpy as np
import torch
import torch.nn.functional as F

from common import (
    ROOT, MemoryGuard, evaluate_phrases_batched, evaluate_val_batched, load_inputs,
    load_task_labels, load_test_large_rows, load_test_rows, make_cfg, peak_rss_gib, save_json,
)
from pulse.langue import build_model
from pulse.tokenizer import token_batch


def run_seed(seed: int, args, tok, data, rows40, rows_large):
    torch.set_num_threads(args.threads)
    guard = MemoryGuard(f"control_v3_s{seed}").start()
    t0 = time.time()
    payload = torch.load(ROOT / "work" / "base" / f"base_s{seed}.pt", map_location="cpu", weights_only=False)
    cfg = make_cfg(seed, max_steps=2800)
    model = build_model(cfg)
    model.load_state_dict(payload["model"], strict=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    model.train()
    for step in range(1, args.steps + 1):
        x, y, _ = token_batch(data, 8, 128, 3600 + step, seed=seed)
        opt.zero_grad(set_to_none=True)
        logits = model(x)["logits"]
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    val_sub = evaluate_val_batched(model, data, 128, max_windows=256, batch_size=8)
    val_full = evaluate_val_batched(model, data, 128, max_windows=None, batch_size=32)
    test40 = evaluate_phrases_batched(model, tok, rows40, batch_size=16)
    test_large = evaluate_phrases_batched(model, tok, rows_large, batch_size=16)
    out = {
        "seed": seed, "steps": args.steps, "lr": args.lr,
        "batches": [3601, 3600 + args.steps],
        "val_bpc_sub256": val_sub["val_bpc"],
        "val_bpc_full": val_full["val_bpc"],
        "test_bpc_e10": test40["test_bpc"],
        "test_bpc_large": test_large["test_bpc"],
        "seconds": time.time() - t0,
        "peak_rss_gib": guard.stop(),
    }
    save_json(ROOT / "mesures" / f"controle_v3_s{seed}.json", out)
    print(f"[controle_v3 s{seed}] val_full {out['val_bpc_full']:.6f} test40 {out['test_bpc_e10']:.6f} "
          f"test_large {out['test_bpc_large']:.6f} {out['seconds']:.1f}s", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--threads", type=int, default=1)
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    torch.set_num_threads(1)
    tok, data = load_inputs()
    rows40 = load_test_rows()
    rows_large = load_test_large_rows()
    _ = load_task_labels()
    ctx = mp.get_context("fork")
    procs = []
    for s in seeds:
        p = ctx.Process(target=run_seed, args=(s, args, tok, data, rows40, rows_large))
        p.start()
        procs.append((s, p))
    for s, p in procs:
        p.join()
        print(f"[controle_v3] graine {s} code {p.exitcode}", flush=True)
    per = []
    for s in seeds:
        path = ROOT / "mesures" / f"controle_v3_s{s}.json"
        if path.exists():
            import json
            per.append(json.loads(path.read_text(encoding="utf-8")))
    agg = {}
    for k in ("val_bpc_sub256", "val_bpc_full", "test_bpc_e10", "test_bpc_large", "seconds", "peak_rss_gib"):
        xs = [d[k] for d in per]
        agg[k] = {"mean": float(np.mean(xs)), "std": float(np.std(xs))} if xs else None
    save_json(ROOT / "mesures" / "controle_v3.json", {
        "seeds": seeds, "steps": args.steps, "lr": args.lr,
        "batches": [3601, 3600 + args.steps],
        "per_seed": per, "aggregate": agg,
    })
    print(f"[controle_v3] agrégat {agg}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
