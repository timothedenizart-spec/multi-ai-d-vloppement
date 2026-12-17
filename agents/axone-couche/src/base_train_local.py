"""Entraînement local du socle P.U.L.S.E. (605 538 p, 2800 pas, 3 graines) pour le banc AXONE.

Même protocole que agents/assemblage-v6/src/base_train.py : lots 1..2800, lr 2e-3,
AdamW wd 0.01, grad_clip 1.0, évaluation val_sub256 toutes les 500 pas.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from common import (
    WORK, MemoryGuard, evaluate_phrases_batched, evaluate_val_batched, load_inputs,
    load_test_rows, make_cfg, peak_rss_gib, save_json,
)
from pulse.langue import build_model
from pulse.tokenizer import token_batch


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--steps", type=int, default=2800)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--out", default=str(WORK / "base"))
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_dir = WORK / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"base_s{args.seed}.jsonl"
    tok, data = load_inputs()
    cfg = make_cfg(args.seed, max_steps=args.steps)
    model = build_model(cfg)
    params = int(sum(p.numel() for p in model.parameters()))
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    started = time.time()
    model.train()
    with MemoryGuard(f"base_s{args.seed}") as guard:
        with log_path.open("w", encoding="utf-8") as fh:
            for step in range(1, args.steps + 1):
                x, y, yl = token_batch(data, cfg.batch_size, cfg.seq_len, step, seed=args.seed)
                opt.zero_grad(set_to_none=True)
                logits = model(x)["logits"]
                loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
                loss.backward()
                gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip))
                opt.step()
                if step % 500 == 0 or step == args.steps:
                    sub = evaluate_val_batched(model, data, cfg.val_seq_len, max_windows=256, batch_size=8)
                    row = {
                        "step": step, "train_loss": float(loss.detach()), "grad_norm": gnorm,
                        "val_bpc_sub256": sub["val_bpc"], "elapsed_s": time.time() - started,
                        "rss_gib": guard.peak,
                    }
                    fh.write(json.dumps(row) + "\n")
                    fh.flush()
                    print(f"[base s{args.seed}] step {step} train {row['train_loss']:.4f} "
                          f"val_sub {sub['val_bpc']:.4f} {row['elapsed_s']:.1f}s", flush=True)
        model.eval()
        val_full = evaluate_val_batched(model, data, cfg.val_seq_len, max_windows=None, batch_size=32)
        test = evaluate_phrases_batched(model, tok, load_test_rows(), batch_size=16)
        peak = guard.stop()
    payload = {
        "model": model.state_dict(), "cfg": cfg.to_dict(), "step": args.steps,
        "params": params, "seed": args.seed, "val_bpc_full": val_full["val_bpc"],
        "val_top1_full": val_full["val_top1"], "test_bpc_e10": test["test_bpc"],
        "test_top1_e10": test["test_top1"], "elapsed_s": time.time() - started,
        "peak_rss_gib": max(peak, peak_rss_gib()), "threads": args.threads,
    }
    torch.save(payload, out_dir / f"base_s{args.seed}.pt")
    save_json(out_dir / f"base_s{args.seed}_metrics.json",
              {k: v for k, v in payload.items() if k != "model"})
    print(f"[base s{args.seed}] DONE val_full {val_full['val_bpc']:.6f} test40 "
          f"{test['test_bpc']:.6f} params {params} peak {payload['peak_rss_gib']:.3f} GiB "
          f"{payload['elapsed_s']:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
