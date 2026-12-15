"""E20 — E19 autopsy on the four control and arm checkpoints.

The evaluation segments, filter and per-position code are imported from E19.
Only the output files and the n-gram training stream are new: the long arm
gets a 4-gram reference built on its own training text, while the control and
capacity arms use the current training stream.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import torch

from experiments.e11_ablation import load_inputs
from experiments.e19_autopsy import (build_segments, evaluate_model,
                                     ngram_counts, ngram_stats)
from experiments.e20_summarize import write_outputs
from pulse.corpus import load_corpus

ROOT = Path("data/corpus2")
RESULTS = Path("results")
N_PREFIXES = 200


def make_ngram_rows(tables, segments, label: str) -> list[dict]:
    rows = []
    for order in range(1, 5):
        for k in range(4):
            vals = []
            for seg in segments:
                context = seg["prompt_ids"] + seg["target"][:k]
                vals.append(ngram_stats(tables, context, seg["target"][k], 1024, order))
            n = len(vals)
            rows.append({"reference": label, "order": order, "position": k + 1, "n": n,
                         "top1": sum(v["top1"] for v in vals) / n,
                         "top5": sum(v["top5"] for v in vals) / n,
                         "top50": sum(v["top50"] for v in vals) / n,
                         "entropy_bits": sum(v["entropy_bits"] for v in vals) / n,
                         "mean_rank": sum(v["rank"] for v in vals) / n})
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", action="append", required=True,
                        help="name=path")
    args = parser.parse_args()
    tok, data = load_inputs("bpe1024")
    corpus = load_corpus(ROOT)
    segments = build_segments(tok, corpus, N_PREFIXES)
    RESULTS.mkdir(exist_ok=True)
    all_positions: list[dict] = []
    all_joint: list[dict] = []
    for spec in args.checkpoint:
        name, path = spec.split("=", 1)
        positions, joint = evaluate_model(name, path, tok, corpus, segments)
        all_positions.extend(positions)
        all_joint.append(joint)
        print(json.dumps(joint, indent=2), flush=True)

    control_tables = [ngram_counts(data.train_ids, order) for order in range(1, 5)]
    control_rows = make_ngram_rows(control_tables, segments, "current")
    long_data = torch.load(ROOT / "e20_long_tok.pt", map_location="cpu", weights_only=False)
    long_ids = long_data["train_ids"]
    long_tables = [ngram_counts(long_ids, order) for order in range(1, 5)]
    long_rows = make_ngram_rows(long_tables, segments, "long")
    for name, rows in [("e20_ngram_current.csv", control_rows),
                       ("e20_ngram_long.csv", long_rows)]:
        with (RESULTS / name).open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    with (RESULTS / "e20_positions.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(all_positions[0]))
        w.writeheader()
        w.writerows(all_positions)
    with (RESULTS / "e20_joint.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(all_joint[0]))
        w.writeheader()
        w.writerows(all_joint)
    write_outputs()
    print(json.dumps({"positions": all_positions, "joint": all_joint,
                      "ngram_current": control_rows, "ngram_long": long_rows}, indent=2),
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
