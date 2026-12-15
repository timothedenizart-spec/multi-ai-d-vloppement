"""E20 — same next-token recipe for a data arm or a capacity arm.

A: d48 BPE 1024 on the long full-sentence corpus (2 800 steps).
B: d64 BPE 1024 on the current corpus (2 800 steps).

The recipe is copied from E17 baseline: AdamW lr 3e-3, weight decay 0.01,
batch 8, seq_len 128, clip 1.0, one thread, no schedule.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from experiments.e11_ablation import load_inputs, make_cfg, test_metrics
from pulse.langue import build_model, evaluate_tokens
from pulse.tokenizer import TokenizedCorpus, token_batch

ROOT = Path("data/corpus2")
RESULTS = Path("results")
RUNS = RESULTS / "e20_runs"
SHA = "1153f2ff98ed8f64e2b2c0ebefd2359f1995375073cc822156272049315b5c30"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--d-model", type=int, default=48)
    parser.add_argument("--steps", type=int, default=2800)
    parser.add_argument("--data", choices=["current", "long"], required=True)
    parser.add_argument("--minutes", type=float, default=20.0)
    args = parser.parse_args()

    if hashlib.sha256((ROOT / "e10_test_phrases.csv").read_bytes()).hexdigest() != SHA:
        raise SystemExit("frozen test changed")

    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    cfg = make_cfg("bpe1024", "adamw", args.seed, args.minutes,
                   d_model=args.d_model, adapter_hidden=4842)
    cfg.max_steps = args.steps
    cfg.max_seconds = args.minutes * 60.0
    tok, current = load_inputs("bpe1024")
    data = TokenizedCorpus.load(ROOT / "e20_long_tok.pt") if args.data == "long" else current
    run_dir = RUNS / args.run
    run_dir.mkdir(parents=True, exist_ok=True)
    model = build_model(cfg)
    params = int(sum(p.numel() for p in model.parameters()))
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr,
                                  weight_decay=cfg.weight_decay)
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
    row = {
        "run": args.run, "seed": args.seed, "d_model": cfg.d_model,
        "params": params, "step": step, "planned_steps": args.steps,
        "stop_reason": stop_reason, "elapsed_s": round(elapsed, 1),
        "data": args.data, "data_path": str(ROOT / ("e20_long_tok.pt" if args.data == "long" else "e10_tok.pt")),
        "tokens_seen": tokens_seen, "chars_seen": chars_seen,
        "val_bpc": round(full["val_bpc"], 6), "test_bpc": round(test["bpc"], 6),
        "train_loss": round(last_train, 6), "last_eval_bpc": round(last_val, 6),
        "lr": cfg.lr, "weight_decay": cfg.weight_decay,
        "batch_size": cfg.batch_size, "seq_len": cfg.seq_len,
        "tokenizer": "bpe1024", "optimizer": "adamw",
        "checkpoint": str(run_dir / "checkpoint.pt"),
    }
    torch.save({"model": model.state_dict(), "cfg": cfg.to_dict(),
                "step": step, "elapsed": elapsed, "row": row},
               run_dir / "checkpoint.pt")
    (run_dir / "summary.json").write_text(json.dumps(row, indent=2), encoding="utf-8")
    print(json.dumps(row, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
