"""Join the two solo replays and compare them with the four-way E11 cells."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from statistics import mean

RESULTS = Path("results")
RUNS = RESULTS / "e11_runs"
PAIRS = [("bpe4000", "adamw", "e11_bpe4000_adamw_s0", "e11_bpe4000_adamw_s1"),
         ("bpe1024", "sgd", "e11_bpe1024_sgd_s0", "e11_bpe1024_sgd_s1")]
OLD = {("bpe4000", "adamw"): 2.134126, ("bpe1024", "sgd"): 2.382644}


def main() -> int:
    rows = []
    for tok, opt, _s0, _s1 in PAIRS:
        for seed in (0, 1):
            run = f"e12_{tok}_{opt}_s{seed}"
            path = RUNS / run / "summary.json"
            if path.exists():
                rows.append(json.loads(path.read_text(encoding="utf-8")))
    rows.sort(key=lambda r: (r["tokenizer"], r["optimizer"], r["seed"]))
    fields = ["run", "tokenizer", "optimizer", "seed", "minutes", "step",
              "elapsed_s", "params", "val_bpc", "test_bpc", "test_ppl_char",
              "test_chars", "test_tokens", "lr", "weight_decay", "momentum",
              "batch_size", "seq_len", "warmup", "cosine", "ema"]
    with (RESULTS / "e12_runs.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader(); w.writerows(rows)
    matrix = []
    for tok, opt, _s0, _s1 in PAIRS:
        sub = [r for r in rows if r["tokenizer"] == tok and r["optimizer"] == opt]
        if not sub:
            continue
        matrix.append({
            "tokenizer": tok, "optimizer": opt, "seeds": len(sub),
            "params": sub[0]["params"], "steps_min": min(int(r["step"]) for r in sub),
            "steps_max": max(int(r["step"]) for r in sub),
            "val_bpc_mean": round(mean(float(r["val_bpc"]) for r in sub), 6),
            "val_bpc_min": min(float(r["val_bpc"]) for r in sub),
            "val_bpc_max": max(float(r["val_bpc"]) for r in sub),
            "test_bpc_mean": round(mean(float(r["test_bpc"]) for r in sub), 6),
            "e11_parallel_val_bpc": OLD[(tok, opt)],
            "solo_minus_parallel": round(mean(float(r["val_bpc"]) for r in sub) - OLD[(tok, opt)], 6),
        })
    with (RESULTS / "e12_matrix.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(matrix[0]))
        w.writeheader(); w.writerows(matrix)
    print(json.dumps({"runs": len(rows), "matrix": matrix}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
