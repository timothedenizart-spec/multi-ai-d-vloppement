"""Audit E10: compare current weights and EMA weights on the same checkpoint."""

from __future__ import annotations

import csv
from pathlib import Path

import torch

from experiments.e10_langue import ema_metrics, make_cfg
from pulse.langue import build_model, evaluate_tokens
from pulse.tokenizer import TokenizedCorpus

ROOT = Path("data/corpus2")
RESULTS = Path("results")


def main() -> int:
    data = TokenizedCorpus.load(ROOT / "e10_tok.pt")
    rows = []
    for seed in (0, 1):
        cfg = make_cfg(seed)
        ck = torch.load(RESULTS / f"e10_runs/s{seed}/checkpoint.pt",
                        map_location="cpu", weights_only=False)
        model = build_model(cfg)
        model.load_state_dict(ck["model"])
        raw = evaluate_tokens(model, data, cfg, max_batches=10**9)
        ema = ema_metrics(model, ck["ema"], data, cfg, max_batches=10**9)
        rows.append({"seed": seed, "minutes": 120, "weights": "current",
                     "val_bpc": round(raw["val_bpc"], 6),
                     "val_loss_nats_per_token": round(raw["val_loss"], 6),
                     "tokens": raw["val_tokens"], "chars": raw["val_chars"],
                     "bits_per_token": round(raw["val_loss"] / 0.6931471805599453, 6)})
        rows.append({"seed": seed, "minutes": 120, "weights": "ema_0.999",
                     "val_bpc": round(ema["val_bpc"], 6),
                     "val_loss_nats_per_token": round(ema["val_loss"], 6),
                     "tokens": ema["val_tokens"], "chars": ema["val_chars"],
                     "bits_per_token": round(ema["val_loss"] / 0.6931471805599453, 6)})
    with (RESULTS / "e11_e10_ema_audit.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    print(rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
