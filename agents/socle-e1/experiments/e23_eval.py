"""E23 — same 200-segment autopsy, plus four-at-once predictions and baselines."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import torch

from experiments.e11_ablation import load_inputs
from experiments.e19_autopsy import (build_segments, evaluate_model, load_model,
                                     ngram_counts, ngram_stats)
from experiments.e22_memorize import choose_phrases, prompt_metrics, token_accuracy
from pulse.corpus import load_corpus
from pulse.e23_objectif import E23PULSE
from pulse.langue import LangueConfig, build_model

ROOT = Path("data/corpus2")
RESULTS = Path("results")
RUNS = {
    "multi_s0": RESULTS / "e23_runs/e23_multi_s0/checkpoint.pt",
    "multi_s1": RESULTS / "e23_runs/e23_multi_s1/checkpoint.pt",
    "multi_s2": RESULTS / "e23_runs/e23_multi_s2/checkpoint.pt",
    "next_s0": RESULTS / "e23_runs/e23_next_control_s0/checkpoint.pt",
}


def load_e23(path: str):
    saved = torch.load(path, map_location="cpu", weights_only=False)
    cfg = LangueConfig.from_dict(saved["cfg"])
    model = E23PULSE(build_model(cfg), horizons=4)
    model.load_state_dict(saved["model"], strict=True)
    model.eval()
    return model, cfg, saved


def four_at_once(model, segments) -> tuple[list[dict], dict]:
    positions = [{"n": 0, "top1": 0} for _ in range(4)]
    exact = 0
    for seg in segments:
        x = torch.tensor([seg["prompt_ids"]], dtype=torch.long)
        with torch.no_grad():
            logits = model(x)["logits4"][:, 0, -1]  # (4, V), one state
            pred = logits.argmax(-1)
        ok = [int(pred[k]) == seg["target"][k] for k in range(4)]
        exact += int(all(ok))
        for k in range(4):
            positions[k]["n"] += 1
            positions[k]["top1"] += ok[k]
    rows = [{"position": k + 1, "n": p["n"], "top1": p["top1"] / p["n"]}
            for k, p in enumerate(positions)]
    return rows, {"four_exact": exact, "n": len(segments)}


def main() -> int:
    tok, data = load_inputs("bpe1024")
    corpus = load_corpus(ROOT)
    segments = build_segments(tok, corpus, 200)
    ngram_tables = [ngram_counts(data.train_ids, order) for order in range(1, 5)]
    # Four-gram reference and naive copy use the same 200 segments.
    ngram_exact = sum(
        all(ngram_stats(ngram_tables, seg["prompt_ids"] + seg["target"][:k],
                        seg["target"][k], 1024, 4)["top1"] for k in range(4))
        for seg in segments)
    copy_top1 = [0, 0, 0, 0]
    copy_exact = 0
    for seg in segments:
        pred = seg["prompt_ids"][-4:]
        ok = [int(pred[k]) == seg["target"][k] for k in range(4)]
        copy_exact += int(all(ok))
        for k in range(4):
            copy_top1[k] += ok[k]

    arms, positions, joints, multis, memos = [], [], [], [], []
    for name, path in RUNS.items():
        if not path.exists():
            continue
        p, j = evaluate_model(name, str(path), tok, corpus, segments,
                              model_loader=load_e23)
        positions.extend(p)
        joints.append(j)
        model, cfg, saved = load_e23(str(path))
        four, four_joint = four_at_once(model, segments)
        for row in four:
            row["run"] = name
            row["teacher_top1"] = next(x["top1"] for x in p if x["position"] == row["position"])
        # n-gram top1 per position
        for k in range(4):
            four[k]["ngram_top1"] = sum(
                ngram_stats(ngram_tables, seg["prompt_ids"] + seg["target"][:k],
                            seg["target"][k], 1024, 4)["top1"] for seg in segments) / len(segments)
            four[k]["copy_top1"] = copy_top1[k] / len(segments)
            four[k]["run"] = name
            multis.append({**four[k], "four_exact": four_joint["four_exact"],
                           "ngram_exact": ngram_exact, "copy_exact": copy_exact,
                           "n": len(segments)})
        s = saved["row"]
        arms.append({"run": name, "params": s["params"],
                     "head_params": 192, "boundary_params": 48,
                     "elapsed_s": s["elapsed_s"],
                     "seconds_per_step": s["seconds_per_step"],
                     "max_rss_mb": s.get("max_rss_mb", ""),
                     "val_bpc_within": s["val_bpc_within"], "test_bpc": s["test_bpc"],
                     "top1_p1": p[0]["top1"], "teacher_exact": j["teacher_exact"],
                     "teacher_exact_30": j["teacher_exact_30"],
                     "free_exact_30": j["free_exact_30"]})
        phrase_rows = choose_phrases(tok)
        correct, total = token_accuracy(model, phrase_rows)
        pm = prompt_metrics(model, phrase_rows)
        memos.append({"run": name, "predictions_correct": correct,
                      "predictions": total, "token_accuracy": correct / total,
                      **pm})
    # P16 regular control on the same 20 phrases: baseline for memorization.
    p16, _, _ = load_model(str(RESULTS / "e17_runs/e17_next2800_d48_s0/checkpoint.pt"))
    phrase_rows = choose_phrases(tok)
    correct, total = token_accuracy(p16, phrase_rows)
    pm = prompt_metrics(p16, phrase_rows)
    memos.append({"run": "p16_a_s0", "predictions_correct": correct,
                  "predictions": total, "token_accuracy": correct / total, **pm})
    # n-gram/copy top1 rows are attached to every run; keep one canonical copy.
    with (RESULTS / "e23_positions.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(positions[0])); w.writeheader(); w.writerows(positions)
    with (RESULTS / "e23_joint.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(joints[0])); w.writeheader(); w.writerows(joints)
    with (RESULTS / "e23_arms.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(arms[0])); w.writeheader(); w.writerows(arms)
    with (RESULTS / "e23_ngram.csv").open("w", newline="", encoding="utf-8") as fh:
        ref = []
        for k in range(4):
            vals = [ngram_stats(ngram_tables, s["prompt_ids"] + s["target"][:k],
                                s["target"][k], 1024, 4) for s in segments]
            ref.append({"reference": "4gram", "position": k + 1, "n": len(vals),
                        "top1": sum(v["top1"] for v in vals) / len(vals)})
        w = csv.DictWriter(fh, fieldnames=list(ref[0])); w.writeheader(); w.writerows(ref)
    with (RESULTS / "e23_multi4.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(multis[0])); w.writeheader(); w.writerows(multis)
    with (RESULTS / "e23_memo.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(memos[0])); w.writeheader(); w.writerows(memos)
    # Decision: p16 best p1 is 6.0% from e22_confirm_positions.csv.
    p16_rows = list(csv.DictReader((RESULTS / "e22_confirm_positions.csv").open(encoding="utf-8")))
    p16_best = max(float(r["top1"]) for r in p16_rows if int(r["position"]) == 1) * 100
    p16_teacher = 0
    decisions = []
    for arm, joint in zip(arms, joints):
        gain = 100 * arm["top1_p1"] - p16_best
        decisions.append({"run": arm["run"], "p16_best_p1": p16_best,
                          "top1_p1": arm["top1_p1"], "gain_points": gain,
                          "teacher_exact": arm["teacher_exact"],
                          "teacher_ge_1": int(arm["teacher_exact"] >= 1),
                          "gain_ge_3": int(gain >= 3.0),
                          "p16_teacher_exact": p16_teacher})
    by_seed = {d["run"]: d for d in decisions}
    multi = [by_seed[f"multi_s{i}"] for i in range(3) if f"multi_s{i}" in by_seed]
    retained = bool(multi and (any(d["teacher_ge_1"] for d in multi) or
                               sum(d["gain_ge_3"] for d in multi) >= 2))
    summary = {"p16_best_p1": p16_best, "multi_seeds": len(multi),
               "teacher_hits": sum(d["teacher_ge_1"] for d in multi),
               "top1_gain_seeds": sum(d["gain_ge_3"] for d in multi),
               "retained": int(retained),
               "criterion": "teacher_exact>=1/200 OR top-1 p1 >= p16_best+3 on >=2/3 seeds"}
    with (RESULTS / "e23_decision.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(decisions[0])); w.writeheader(); w.writerows(decisions)
    (RESULTS / "e23_decision.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({"arms": arms, "decision": summary}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
