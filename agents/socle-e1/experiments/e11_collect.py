"""Join E11 run summaries into one CSV and a 2x2 matrix."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from statistics import mean

RESULTS = Path("results")
RUNS = RESULTS / "e11_runs"
CELLS = [("bpe4000", "adamw"), ("bpe4000", "sgd"),
         ("bpe1024", "adamw"), ("bpe1024", "sgd")]


def main() -> int:
    rows = []
    for path in sorted(RUNS.glob("*/summary.json")):
        row = json.loads(path.read_text(encoding="utf-8"))
        if row.get("minutes") != 15.0:
            continue
        rows.append(row)
    rows.sort(key=lambda r: (r["tokenizer"], r["optimizer"], r["seed"]))
    fields = ["run", "tokenizer", "optimizer", "seed", "minutes", "step",
              "elapsed_s", "params", "lr", "weight_decay", "momentum",
              "nesterov", "batch_size", "seq_len", "warmup", "cosine", "ema",
              "tokens_seen", "chars_seen", "val_nll_nats", "val_tokens",
              "val_chars", "val_bpc", "val_bits_per_token",
              "val_chars_per_token", "test_bpc", "test_ppl_char", "test_chars",
              "test_tokens", "checkpoint"]
    with (RESULTS / "e11_runs.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader(); w.writerows(rows)
    matrix = []
    for tokenizer, optimizer in CELLS:
        # Capacity runs share the tokenizer/optimizer label; keep the 2x2 clean.
        sub = [r for r in rows if r["tokenizer"] == tokenizer
               and r["optimizer"] == optimizer
               and not r["run"].startswith("e11_arch")]
        if not sub:
            continue
        matrix.append({
            "tokenizer": tokenizer, "optimizer": optimizer, "seeds": len(sub),
            "params": sub[0]["params"],
            "val_bpc_mean": round(mean(float(r["val_bpc"]) for r in sub), 6),
            "val_bpc_min": round(min(float(r["val_bpc"]) for r in sub), 6),
            "val_bpc_max": round(max(float(r["val_bpc"]) for r in sub), 6),
            "test_bpc_mean": round(mean(float(r["test_bpc"]) for r in sub), 6),
            "test_bpc_min": round(min(float(r["test_bpc"]) for r in sub), 6),
            "test_bpc_max": round(max(float(r["test_bpc"]) for r in sub), 6),
        })
    base = next((m for m in matrix
                 if m["tokenizer"] == "bpe4000" and m["optimizer"] == "adamw"), None)
    for m in matrix:
        m["delta_val_vs_bpe4000_adamw"] = (
            round(m["val_bpc_mean"] - base["val_bpc_mean"], 6) if base else "")
    with (RESULTS / "e11_matrix.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(matrix[0]))
        w.writeheader(); w.writerows(matrix)
    print(json.dumps({"runs": len(rows), "matrix": matrix}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
