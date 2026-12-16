"""Entraînement du socle P.U.L.S.E. réel (socle-e1, 605 538 paramètres) par graine."""
from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from common import (
    ROOT, MemoryGuard, evaluate_test_phrases, evaluate_val_batched, load_inputs,
    load_test_rows, make_cfg, peak_rss_gib, save_json,
)
from pulse.langue import build_model
from pulse.tokenizer import token_batch


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--steps", type=int, default=2800)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--out", default=str(ROOT / "work" / "base"))
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = out_dir / f"base_s{args.seed}.pt"
    log_path = out_dir / f"base_s{args.seed}.jsonl"
    tok, data = load_inputs()
    cfg = make_cfg(args.seed, max_steps=args.steps)
    model = build_model(cfg)
    params = int(sum(p.numel() for p in model.parameters()))
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    started = time.time()
    rows = []
    model.train()
    with MemoryGuard(f"base_s{args.seed}") as guard:
        with log_path.open("w", encoding="utf-8") as fh:
            for step in range(1, args.steps + 1):
                x, y, yl = token_batch(data, cfg.batch_size, cfg.seq_len, step, seed=args.seed)
                optimizer.zero_grad(set_to_none=True)
                logits = model(x)["logits"]
                loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
                loss.backward()
                gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip))
                optimizer.step()
                if step % 500 == 0 or step == args.steps:
                    sub = evaluate_val_batched(model, data, cfg.val_seq_len, max_windows=256, batch_size=8)
                    row = {
                        "step": step, "train_loss": float(loss.detach()), "grad_norm": gnorm,
                        "val_bpc_sub256": sub["val_bpc"], "elapsed_s": time.time() - started,
                        "rss_gib": guard.peak,
                    }
                    rows.append(row)
                    fh.write(__import__("json").dumps(row) + "\n"); fh.flush()
                    print(f"[base s{args.seed}] step {step} train {float(loss.detach()):.4f} "
                          f"val_sub {sub['val_bpc']:.4f} {time.time()-started:.1f}s", flush=True)
        model.eval()
        val_full = evaluate_val_batched(model, data, cfg.val_seq_len, max_windows=None, batch_size=32)
        test = evaluate_test_phrases(model, tok, load_test_rows())
        peak = guard.stop()
    payload = {
        "model": model.state_dict(),
        "cfg": cfg.to_dict(),
        "step": args.steps,
        "params": params,
        "seed": args.seed,
        "val_bpc_full": val_full["val_bpc"],
        "val_bpc_sub256": rows[-1]["val_bpc_sub256"] if rows else None,
        "test_bpc": test["test_bpc"],
        "val_seconds": val_full["seconds"],
        "elapsed_s": time.time() - started,
        "peak_rss_gib": max(peak, peak_rss_gib()),
        "threads": args.threads,
    }
    torch.save(payload, ckpt)
    save_json(out_dir / f"base_s{args.seed}_metrics.json", {
        k: v for k, v in payload.items() if k != "model"
    })
    print(f"[base s{args.seed}] DONE val_full {val_full['val_bpc']:.6f} test {test['test_bpc']:.6f} "
          f"params {params} peak {payload['peak_rss_gib']:.3f} GiB {payload['elapsed_s']:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
