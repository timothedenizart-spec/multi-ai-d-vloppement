"""Entraîneur du sprint ponts : 400 pas gelés (socle figé, ponts seuls), 1 thread, garde mémoire.

Protocole apparié : même socle base_s{seed}.pt, mêmes graines, mêmes lots (batchs 2801..3200),
mêmes pas (400), même lr ponts 3e-3, même optimiseur AdamW wd 0.01, clip 1.0.
Évaluations : banc propre large/externe (critère propre), ancien banc large/externe (comparaison
v7), val_sub256. Aucun poids n'est commité (work/ ignoré).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from common import (
    ROOT, MemoryGuard, evaluate_phrases_batched, evaluate_val_batched, load_inputs,
    make_cfg, peak_rss_gib, save_json,
)
from pulse.langue import build_model
from pulse.tokenizer import token_batch
from sprint_model import PulseSprint

LR_BRIDGE = 3e-3
FROZEN_STEPS = 400
START_BATCH = 2800  # lots 2801..3200, identiques au volet gelé de v7


def load_rows(path: Path) -> list[dict]:
    return list(csv.DictReader(path.open(encoding="utf-8")))


def run_one(arm: str, seed: int, args) -> int:
    torch.set_num_threads(1)
    tag = f"{arm}_s{seed}"
    guard = MemoryGuard(f"sprint_{tag}").start()
    t0 = time.time()
    payload = torch.load(ROOT / "work" / "base" / f"base_s{seed}.pt", map_location="cpu",
                         weights_only=False)
    cfg = make_cfg(seed, max_steps=2800)
    base = build_model(cfg)
    base.load_state_dict(payload["model"], strict=True)
    base.eval()
    for p in base.parameters():
        p.requires_grad = False
    model = PulseSprint(base, variant=arm, hidden=args.hidden)
    model.eval()
    for p in model.base.parameters():
        p.requires_grad = False
    for p in model.bridge_params():
        p.requires_grad = True

    tok, data = load_inputs()
    steps = args.steps
    lr = args.lr
    opt = torch.optim.AdamW([{"params": model.bridge_params(), "lr": lr}], weight_decay=0.01)
    log_path = ROOT / "work" / "logs"
    log_path.mkdir(parents=True, exist_ok=True)
    log_fh = (log_path / f"sprint_{tag}.jsonl").open("w", encoding="utf-8")
    curve = {}
    model.train()
    train_t0 = time.time()
    for step in range(1, steps + 1):
        x, y, _ = token_batch(data, 8, 128, START_BATCH + step, seed=seed)
        opt.zero_grad(set_to_none=True)
        logits = model(x)["logits"]
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
        loss.backward()
        gnorm = float(torch.nn.utils.clip_grad_norm_(model.bridge_params(), 1.0))
        opt.step()
        if step <= 2 or step % 50 == 0 or step == steps:
            row = {"tag": tag, "step": step, "batch": START_BATCH + step,
                   "lm_loss": float(loss.detach()), "grad_norm": gnorm,
                   "elapsed_s": time.time() - train_t0, "rss_gib": guard.peak}
            log_fh.write(json.dumps(row) + "\n")
            log_fh.flush()
            print(f"[sprint {tag}] {step}/{steps} lm {row['lm_loss']:.4f} g {gnorm:.3f} "
                  f"{row['elapsed_s']:.1f}s rss {guard.peak:.3f}", flush=True)
    train_seconds = time.time() - train_t0

    eval_t0 = time.time()
    metrics = {
        "arm": arm, "seed": seed, "variant": arm, "hidden": args.hidden,
        "protocol": {
            "base": f"base_s{seed}.pt (2800 pas)", "phase": "frozen bridge only",
            "start_batch": START_BATCH, "steps": steps, "lr_bridge": lr,
            "weight_decay": 0.01, "clip": 1.0, "batch_size": 8, "seq_len": 128,
            "threads": 1, "criterion": "banc propre externe (232 phrases, 10 818 jetons)",
        },
        "params": model.param_counts(),
        "train_seconds": train_seconds,
    }
    model.eval()
    val_sub = evaluate_val_batched(model, data, 128, max_windows=256, batch_size=8)
    metrics["val_sub256_bpc"] = val_sub["val_bpc"]

    rows_clean_large = load_rows(ROOT / "work" / "clean" / "test_large_v3_clean.csv")
    rows_clean_ext = load_rows(ROOT / "work" / "clean" / "test_ext_v6_clean.csv")
    rows_old_large = load_rows(ROOT / "assets" / "test_large_v3.csv")
    rows_old_ext = load_rows(ROOT / "work" / "test_ext_v6.csv")

    ev = {}
    for name, rows in (("clean_large", rows_clean_large), ("clean_ext", rows_clean_ext),
                       ("old_large", rows_old_large), ("old_ext", rows_old_ext)):
        r = evaluate_phrases_batched(model, tok, rows, batch_size=16)
        ev[name] = {"bpc": r["test_bpc"], "tokens": r["test_tokens"],
                    "phrases": r["test_phrases"]}
    metrics["eval"] = ev
    metrics["gates"] = model.gates_info()
    metrics["eval_seconds"] = time.time() - eval_t0
    metrics["totals"] = {"seconds": time.time() - t0, "peak_rss_gib": guard.stop(),
                         "peak_rss_gib_proc": peak_rss_gib()}
    out_path = ROOT / "mesures" / f"arm_{arm}_s{seed}.json"
    save_json(out_path, metrics)
    torch.save({"model": model.state_dict(), "seed": seed, "variant": arm},
               ROOT / "work" / "full" / f"sprint_{arm}_s{seed}.pt")
    log_fh.close()
    print(f"[sprint {tag}] FINAL val_sub256 {metrics['val_sub256_bpc']:.6f} "
          f"clean_large {ev['clean_large']['bpc']:.6f} clean_ext {ev['clean_ext']['bpc']:.6f} "
          f"old_large {ev['old_large']['bpc']:.6f} old_ext {ev['old_ext']['bpc']:.6f} "
          f"train {train_seconds:.1f}s eval {metrics['eval_seconds']:.1f}s "
          f"total {metrics['totals']['seconds']:.1f}s rss {metrics['totals']['peak_rss_gib']:.3f}",
          flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--steps", type=int, default=FROZEN_STEPS)
    ap.add_argument("--lr", type=float, default=LR_BRIDGE)
    ap.add_argument("--hidden", type=int, default=384)
    args = ap.parse_args()
    (ROOT / "work" / "full").mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    return run_one(args.arm, args.seed, args)


if __name__ == "__main__":
    raise SystemExit(main())
