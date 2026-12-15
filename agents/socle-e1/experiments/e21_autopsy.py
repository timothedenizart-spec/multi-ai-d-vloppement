"""E21 — same E19 autopsy on control, B, C and D, plus the written decision."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import torch

from experiments.e11_ablation import load_inputs
from experiments.e19_autopsy import (build_segments, evaluate_model, load_model,
                                     ngram_counts, ngram_stats)
from pulse.corpus import load_corpus
from pulse.e21_layers import build_e21_model
from pulse.langue import LangueConfig, build_model

ROOT = Path("data/corpus2")
RESULTS = Path("results")
N_PREFIXES = 200
CONTROL = "p13_s0"
SUMMARY_PATHS = {
    "p13_s0": RESULTS / "e17_runs/e17_next2800_d48_s0/summary.json",
    "b_self": RESULTS / "e21_runs/e21_self/summary.json",
    "c_lstm": RESULTS / "e21_runs/e21_lstm/summary.json",
    "c_lstm_unshared": RESULTS / "e21_runs/e21_lstm_unshared/summary.json",
    "d_both": RESULTS / "e21_runs/e21_both/summary.json",
}


def load_any(path: str):
    saved = torch.load(path, map_location="cpu", weights_only=False)
    arch = saved.get("arch")
    if not arch:
        return load_model(path)
    cfg = LangueConfig.from_dict(saved["cfg"])
    base = build_model(cfg)
    model = build_e21_model(
        cfg, self_refine=arch["self_refine"], improved_lstm=arch["improved_lstm"],
        shared_cycle=arch.get("shared_cycle", True), passes=arch.get("passes", 2),
        n_cells=arch.get("n_cells", 2))
    model.load_state_dict(saved["model"], strict=True)
    model.eval()
    return model, cfg, saved


def ngram_rows(tables, segments) -> list[dict]:
    rows = []
    for order in range(1, 5):
        for k in range(4):
            vals = []
            for seg in segments:
                context = seg["prompt_ids"] + seg["target"][:k]
                vals.append(ngram_stats(tables, context, seg["target"][k], 1024, order))
            n = len(vals)
            rows.append({"reference": "current", "order": order, "position": k + 1,
                         "n": n, "top1": sum(v["top1"] for v in vals) / n,
                         "top5": sum(v["top5"] for v in vals) / n,
                         "top50": sum(v["top50"] for v in vals) / n,
                         "entropy_bits": sum(v["entropy_bits"] for v in vals) / n,
                         "mean_rank": sum(v["rank"] for v in vals) / n})
    return rows


def decisions(positions, joint) -> tuple[list[dict], list[dict]]:
    by_run = {r: {int(x["position"]): float(x["top1"]) for x in positions if x["run"] == r}
              for r in SUMMARY_PATHS}
    arms = []
    decision = []
    control_summary = json.loads(SUMMARY_PATHS[CONTROL].read_text())
    control_bpc = control_summary["val_bpc"]
    control_top1 = by_run[CONTROL][1]
    arms.append({
        "run": "p13_s0", "params": control_summary["params"],
        "param_mb": round(control_summary["params"] * 4 / (1024 * 1024), 3),
        "max_rss_mb": "", "seconds_per_step": round(
            control_summary["elapsed_s"] / max(1, control_summary["step"]), 6),
        "elapsed_s": control_summary["elapsed_s"], "step": control_summary["step"],
        "val_bpc": control_summary["val_bpc"], "test_bpc": control_summary["test_bpc"],
        "top1_p1": control_top1, "teacher_exact": joint[CONTROL]["teacher_exact"],
        "teacher_exact_30": joint[CONTROL]["teacher_exact_30"],
        "free_exact_30": joint[CONTROL]["free_exact_30"],
    })
    for name in ["b_self", "c_lstm", "c_lstm_unshared", "d_both"]:
        summary = json.loads(SUMMARY_PATHS[name].read_text())
        p1 = by_run[name][1]
        delta = p1 - control_top1
        teacher30 = int(joint[name]["teacher_exact_30"])
        bpc_delta = float(summary["val_bpc"]) - control_bpc
        test_delta = float(summary["test_bpc"]) - control_summary["test_bpc"]
        gain_top1 = delta >= 0.05
        gain_exact = teacher30 >= 1
        gain_bpc = bpc_delta <= -0.05 and delta >= 0.0
        test_bpc_pass = test_delta <= -0.05 and delta >= 0.0
        retained = gain_top1 or gain_exact or gain_bpc
        arms.append({
            "run": name, "params": summary["params"],
            "param_mb": summary.get("param_mb", ""),
            "max_rss_mb": summary.get("max_rss_mb", ""),
            "seconds_per_step": summary.get("seconds_per_step", ""),
            "elapsed_s": summary["elapsed_s"], "step": summary["step"],
            "val_bpc": summary["val_bpc"], "test_bpc": summary["test_bpc"],
            "top1_p1": p1, "teacher_exact": joint[name]["teacher_exact"],
            "teacher_exact_30": teacher30, "free_exact_30": joint[name]["free_exact_30"],
        })
        decision.append({
            "run": name, "control_top1_p1": control_top1, "top1_p1": p1,
            "delta_top1_points": round(100 * delta, 3),
            "control_bpc": control_bpc, "val_bpc": summary["val_bpc"],
            "delta_bpc": round(bpc_delta, 6),
            "control_test_bpc": control_summary["test_bpc"],
            "test_bpc": summary["test_bpc"], "delta_test_bpc": round(test_delta, 6),
            "test_bpc_pass": int(test_bpc_pass),
            "teacher_exact_30": teacher30,
            "criterion_top1": int(gain_top1), "criterion_teacher": int(gain_exact),
            "criterion_bpc": int(gain_bpc), "retained": int(retained),
            "reasons": ";".join(r for r, ok in [("top1+5", gain_top1),
                                                ("teacher>=1/30", gain_exact),
                                                ("bpc-0.05-val", gain_bpc)] if ok) or "none",
            "note": ("validation_rejected;test_bpc_pass" if test_bpc_pass and not retained
                     else "test_bpc_pass" if test_bpc_pass
                     else "rejected"),
        })
    return arms, decision


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", action="append", required=True)
    args = parser.parse_args()
    tok, data = load_inputs("bpe1024")
    corpus = load_corpus(ROOT)
    segments = build_segments(tok, corpus, N_PREFIXES)
    all_positions, all_joint = [], []
    for spec in args.checkpoint:
        name, path = spec.split("=", 1)
        positions, joint = evaluate_model(name, path, tok, corpus, segments,
                                          model_loader=load_any)
        all_positions.extend(positions)
        all_joint.append(joint)
        print(json.dumps(joint, indent=2), flush=True)
    tables = [ngram_counts(data.train_ids, order) for order in range(1, 5)]
    nrows = ngram_rows(tables, segments)
    for filename, rows in [("e21_positions.csv", all_positions),
                           ("e21_joint.csv", all_joint),
                           ("e21_ngram.csv", nrows)]:
        with (RESULTS / filename).open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    joint_by_run = {r["run"]: r for r in all_joint}
    arms, dec = decisions(all_positions, joint_by_run)
    with (RESULTS / "e21_arms.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(arms[0]))
        w.writeheader()
        w.writerows(arms)
    with (RESULTS / "e21_decision.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(dec[0]))
        w.writeheader()
        w.writerows(dec)
    print(json.dumps({"arms": arms, "decision": dec}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
