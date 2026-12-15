"""Contrôle : socle PULSE seul réentraîné 600 pas de plus (mêmes pas/lr que le joint),
sans aucun pont, pour distinguer le gain dû aux liaisons du gain dû aux pas supplémentaires."""
from __future__ import annotations

import argparse
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from common import (
    ROOT, MemoryGuard, evaluate_test_phrases, evaluate_val_batched, load_inputs,
    load_test_rows, make_cfg, peak_rss_gib, save_json,
)
from pulse.langue import build_model
from pulse.tokenizer import token_batch


def run_seed(seed: int, steps: int, lr: float, tok, data, rows):
    torch.set_num_threads(1)
    guard = MemoryGuard(f"control_s{seed}").start()
    t0 = time.time()
    payload = torch.load(ROOT / "work/base" / f"base_s{seed}.pt", map_location="cpu", weights_only=False)
    cfg = make_cfg(seed, max_steps=2800)
    model = build_model(cfg)
    model.load_state_dict(payload["model"], strict=True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    model.train()
    for step in range(1, steps + 1):
        x, y, _ = token_batch(data, 8, 128, 3200 + step, seed=seed)
        opt.zero_grad(set_to_none=True)
        logits = model(x)["logits"]
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    val_sub = evaluate_val_batched(model, data, 128, max_windows=256, batch_size=8)
    val_full = evaluate_val_batched(model, data, 128, max_windows=None, batch_size=32)
    test = evaluate_test_phrases(model, tok, rows)
    out = {
        "seed": seed, "steps": steps, "lr": lr,
        "val_bpc_sub256": val_sub["val_bpc"],
        "val_bpc_full": val_full["val_bpc"],
        "test_bpc": test["test_bpc"],
        "seconds": time.time() - t0,
        "peak_rss_gib": guard.stop(),
    }
    save_json(ROOT / "mesures" / f"controle_socle_s{seed}.json", out)
    print(f"[controle s{seed}] val_sub {out['val_bpc_sub256']:.6f} val_full {out['val_bpc_full']:.6f} "
          f"test {out['test_bpc']:.6f} {out['seconds']:.1f}s", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    tok, data = load_inputs()
    rows = load_test_rows()
    ctx = mp.get_context("fork")
    procs = []
    for s in seeds:
        p = ctx.Process(target=run_seed, args=(s, args.steps, args.lr, tok, data, rows))
        p.start(); procs.append((s, p))
    for s, p in procs:
        p.join()
        print(f"[controle] graine {s} code {p.exitcode}", flush=True)
    # agrégat
    per = []
    for s in seeds:
        p = ROOT / "mesures" / f"controle_socle_s{s}.json"
        if p.exists():
            import json
            per.append(json.loads(p.read_text(encoding="utf-8")))
    agg = {}
    for k in ("val_bpc_sub256", "val_bpc_full", "test_bpc", "seconds", "peak_rss_gib"):
        xs = [d[k] for d in per if d.get(k) is not None]
        agg[k] = {"mean": float(np.mean(xs)), "std": float(np.std(xs))} if xs else None
    save_json(ROOT / "mesures" / "controle_socle.json", {"seeds": seeds, "steps": args.steps, "lr": args.lr,
                                                        "per_seed": per, "aggregate": agg})
    print(f"[controle] agrégat {agg}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
