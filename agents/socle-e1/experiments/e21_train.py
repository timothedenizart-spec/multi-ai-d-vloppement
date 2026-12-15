"""E21 — four-arm layer ablation at the E17 budget.

A control: E17 d48 checkpoint (existing).
B: d48 + self-refinement (K=2).
C: d48 + improved LSTM (two shared cells).
D: both layers.

All trained runs use BPE 1024, current corpus, batch 8, seq 128, AdamW 3e-3,
2 800 steps, one thread.  No corpus or budget change.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import resource
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from experiments.e11_ablation import load_inputs, make_cfg, test_metrics
from pulse.e21_layers import build_e21_model
from pulse.langue import evaluate_tokens
from pulse.tokenizer import token_batch

ROOT = Path("data/corpus2")
RESULTS = Path("results")
RUNS = RESULTS / "e21_runs"
SHA = "1153f2ff98ed8f64e2b2c0ebefd2359f1995375073cc822156272049315b5c30"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=2800)
    parser.add_argument("--minutes", type=float, default=20.0)
    parser.add_argument("--self-refine", action="store_true")
    parser.add_argument("--improved-lstm", action="store_true")
    parser.add_argument("--unshared-cycle", action="store_true")
    parser.add_argument("--cells", type=int, default=2,
                        help="number of chained LSTM cells (default 2)")
    args = parser.parse_args()
    if hashlib.sha256((ROOT / "e10_test_phrases.csv").read_bytes()).hexdigest() != SHA:
        raise SystemExit("frozen test changed")

    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    cfg = make_cfg("bpe1024", "adamw", args.seed, args.minutes,
                   d_model=48, adapter_hidden=4842)
    cfg.max_steps = args.steps
    cfg.max_seconds = args.minutes * 60.0
    tok, data = load_inputs("bpe1024")
    model = build_e21_model(cfg, self_refine=args.self_refine,
                            improved_lstm=args.improved_lstm,
                            shared_cycle=not args.unshared_cycle,
                            passes=2, n_cells=args.cells)
    params = int(model.num_parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr,
                                  weight_decay=cfg.weight_decay)
    run_dir = RUNS / args.run
    run_dir.mkdir(parents=True, exist_ok=True)
    step = 0
    tokens_seen = chars_seen = 0
    pending: list[float] = []
    started = time.time()
    last_val = float("nan")
    last_train = float("nan")
    stop_reason = "steps"
    with (run_dir / "steps.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=[
            "step", "train_loss", "val_bpc", "lr", "grad_norm", "elapsed_s",
            "tokens_seen", "chars_seen"])
        writer.writeheader()
        model.train()
        while step < cfg.max_steps:
            if time.time() - started >= cfg.max_seconds:
                stop_reason = "time"
                break
            step += 1
            x, y, yl = token_batch(data, cfg.batch_size, cfg.seq_len, step,
                                   seed=args.seed)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)["logits"]
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
            loss.backward()
            grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
            optimizer.step()
            tokens_seen += int(y.numel())
            chars_seen += int(yl.sum())
            pending.append(float(loss.detach()))
            if step % 500 == 0:
                metrics = evaluate_tokens(model, data, cfg, max_batches=64)
                last_val = metrics["val_bpc"]
                last_train = sum(pending) / len(pending)
                writer.writerow({"step": step, "train_loss": last_train,
                                 "val_bpc": last_val, "lr": cfg.lr,
                                 "grad_norm": grad_norm,
                                 "elapsed_s": time.time() - started,
                                 "tokens_seen": tokens_seen,
                                 "chars_seen": chars_seen})
                fh.flush()
                pending.clear()
                print(f"step {step:>5} | train {last_train:.3f} | "
                      f"val_bpc {last_val:.6f} | {time.time()-started:6.1f}s",
                      flush=True)
                model.train()
    elapsed = time.time() - started
    full = evaluate_tokens(model, data, cfg, max_batches=10**9)
    test, _ = test_metrics(model, tok, args.minutes, args.seed)
    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    row = {
        "run": args.run, "seed": args.seed, "d_model": 48, "params": params,
        "param_mb": round(params * 4 / (1024 * 1024), 3),
        "max_rss_mb": round(rss_mb, 1),
        "step": step, "planned_steps": args.steps, "stop_reason": stop_reason,
        "elapsed_s": round(elapsed, 1),
        "seconds_per_step": round(elapsed / max(1, step), 6),
        "self_refine": bool(args.self_refine),
        "improved_lstm": bool(args.improved_lstm),
        "shared_cycle": not bool(args.unshared_cycle),
        "n_cells": args.cells,
        "passes": 2,
        "tokens_seen": tokens_seen, "chars_seen": chars_seen,
        "val_bpc": round(full["val_bpc"], 6), "test_bpc": round(test["bpc"], 6),
        "train_loss": round(last_train, 6), "last_eval_bpc": round(last_val, 6),
        "checkpoint": str(run_dir / "checkpoint.pt"),
    }
    torch.save({"model": model.state_dict(), "cfg": cfg.to_dict(),
                "step": step, "elapsed": elapsed, "row": row,
                "arch": {"self_refine": bool(args.self_refine),
                         "improved_lstm": bool(args.improved_lstm),
                         "shared_cycle": not bool(args.unshared_cycle),
                         "n_cells": args.cells,
                         "passes": 2}},
               run_dir / "checkpoint.pt")
    (run_dir / "summary.json").write_text(json.dumps(row, indent=2), encoding="utf-8")
    print(json.dumps(row, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
