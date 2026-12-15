"""E22 — confirm C over seeds, and evaluate the cycle depth.

A: existing E17 control seeds 0 and 1.
C: existing shared-LSTM seed 0 plus two new seeds 1 and 2.
Cycle ablation (optional): C with 1, 2 and 3 shared cells, one seed each.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

from experiments.e11_ablation import load_inputs
from experiments.e19_autopsy import build_segments, evaluate_model
from experiments.e21_autopsy import load_any, ngram_rows
from experiments.e19_autopsy import ngram_counts
from pulse.corpus import load_corpus

ROOT = Path("data/corpus2")
RESULTS = Path("results")
N_PREFIXES = 200
RUNS = {
    "a_s0": RESULTS / "e17_runs/e17_next2800_d48_s0/checkpoint.pt",
    "a_s1": RESULTS / "e17_runs/e17_next2800_d48_s1/checkpoint.pt",
    "a_s2": RESULTS / "e17_runs/e22_ctrl_s2/checkpoint.pt",
    "a_s3": RESULTS / "e17_runs/e22_ctrl_s3/checkpoint.pt",
    "c_s0": RESULTS / "e21_runs/e21_lstm/checkpoint.pt",
    "c_s1": RESULTS / "e21_runs/e22_lstm_s1/checkpoint.pt",
    "c_s2": RESULTS / "e21_runs/e22_lstm_s2/checkpoint.pt",
    "c_1cell": RESULTS / "e21_runs/e22_lstm_1cell/checkpoint.pt",
    "c_3cell": RESULTS / "e21_runs/e22_lstm_3cell/checkpoint.pt",
}


def summary(name: str) -> dict:
    mapping = {
        "a_s0": RESULTS / "e17_runs/e17_next2800_d48_s0/summary.json",
        "a_s1": RESULTS / "e17_runs/e17_next2800_d48_s1/summary.json",
        "a_s2": RESULTS / "e17_runs/e22_ctrl_s2/summary.json",
        "a_s3": RESULTS / "e17_runs/e22_ctrl_s3/summary.json",
        "c_s0": RESULTS / "e21_runs/e21_lstm/summary.json",
        "c_s1": RESULTS / "e21_runs/e22_lstm_s1/summary.json",
        "c_s2": RESULTS / "e21_runs/e22_lstm_s2/summary.json",
        "c_1cell": RESULTS / "e21_runs/e22_lstm_1cell/summary.json",
        "c_3cell": RESULTS / "e21_runs/e22_lstm_3cell/summary.json",
    }
    return json.loads(mapping[name].read_text())


def main() -> int:
    tok, data = load_inputs("bpe1024")
    corpus = load_corpus(ROOT)
    segments = build_segments(tok, corpus, N_PREFIXES)
    names = [n for n in ("a_s0", "a_s1", "a_s2", "a_s3", "c_s0") if RUNS[n].exists()]
    for n in ("c_s1", "c_s2", "c_1cell", "c_3cell"):
        if RUNS[n].exists() and n not in names:
            names.append(n)
    positions, joint = [], []
    for name in names:
        p, j = evaluate_model(name, str(RUNS[name]), tok, corpus, segments,
                              model_loader=load_any)
        positions.extend(p)
        joint.append(j)
        print(json.dumps(j, indent=2), flush=True)
    rows = []
    for name in names:
        s = summary(name)
        rows.append({"run": name, "seed": s.get("seed", ""), "params": s["params"],
                     "val_bpc": s["val_bpc"], "test_bpc": s["test_bpc"],
                     "elapsed_s": s["elapsed_s"],
                     "n_cells": s.get("n_cells", 2),
                     "shared_cycle": s.get("shared_cycle", True)})
    with (RESULTS / "e22_confirm_runs.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    with (RESULTS / "e22_confirm_positions.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(positions[0])); w.writeheader(); w.writerows(positions)
    with (RESULTS / "e22_confirm_joint.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(joint[0])); w.writeheader(); w.writerows(joint)
    tables = [ngram_counts(data.train_ids, order) for order in range(1, 5)]
    nrows = ngram_rows(tables, segments)
    with (RESULTS / "e22_confirm_ngram.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(nrows[0])); w.writeheader(); w.writerows(nrows)
    # seed-level acceptance for C
    a = [s for n in ("a_s0", "a_s1", "a_s2", "a_s3")
         if RUNS[n].exists() for s in [summary(n)] if s.get("test_bpc") is not None]
    c = [summary(n) for n in ("c_s0", "c_s1", "c_s2") if summary(n).get("test_bpc") is not None]
    a_test = [float(x["test_bpc"]) for x in a]
    c_test = [float(x["test_bpc"]) for x in c]
    a_mean = sum(a_test) / len(a_test)
    c_mean = sum(c_test) / len(c_test)
    gain = a_mean - c_mean
    c_spread = max(c_test) - min(c_test) if len(c_test) > 1 else float("nan")
    a_spread = max(a_test) - min(a_test) if len(a_test) > 1 else float("nan")
    accepted = bool(gain >= 0.05 and c_spread < gain)
    decision = {
        "a_seeds": len(a_test), "c_seeds": len(c_test),
        "a_test_mean": round(a_mean, 6), "c_test_mean": round(c_mean, 6),
        "gain_test": round(gain, 6), "c_test_spread": round(c_spread, 6),
        "a_test_spread": round(a_spread, 6),
        "threshold_gain": 0.05, "spread_smaller_than_gain": int(c_spread < gain),
        "c_retained": int(accepted),
        "note": ("retained" if accepted else
                 "rejected: test gain < 0.05" if gain < 0.05 else
                 "rejected: seed spread >= gain"),
    }
    (RESULTS / "e22_confirm.json").write_text(json.dumps(decision, indent=2), encoding="utf-8")
    print(json.dumps(decision, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
