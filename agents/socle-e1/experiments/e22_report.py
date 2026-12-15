"""Rebuild the E22 memorization CSV and error list from the checkpoint.

The 20 phrases contain 900 BPE tokens.  Teacher forcing predicts 880 of them:
the first token of each phrase is the given context.  This script makes the
denominators explicit so no report can confuse them again.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import torch

from experiments.e11_ablation import load_inputs
from experiments.e21_autopsy import load_any
from experiments.e22_memorize import choose_phrases

RESULTS = Path("results")
RUN = RESULTS / "e22_memo"


def main() -> int:
    tok, _ = load_inputs("bpe1024")
    rows = choose_phrases(tok)
    model, _, _ = load_any(str(RUN / "checkpoint.pt"))
    summary = json.loads((RUN / "summary.json").read_text())
    errors = []
    correct = total = 0
    correct_from_third = total_from_third = 0
    for i, row in enumerate(rows, 1):
        ids = row["ids"]
        logits = model(torch.tensor([ids[:-1]], dtype=torch.long))["logits"][0]
        pred = logits.argmax(-1)
        target = torch.tensor(ids[1:])
        for k in range(1, len(ids)):
            ok = int(pred[k - 1]) == int(ids[k])
            correct += int(ok)
            total += 1
            if k >= 2:
                correct_from_third += int(ok)
                total_from_third += 1
            if not ok:
                errors.append({
                    "phrase_id": i, "prediction_position": k,
                    "context_length": k,
                    "context_token": ids[k - 1],
                    "predicted": int(pred[k - 1]), "target": ids[k],
                    "sentence": row["sentence"],
                })
    all_tokens = sum(len(r["ids"]) for r in rows)
    canonical = {
        "seed": 16, "phrases": len(rows), "tokens_all": all_tokens,
        "predictions": total, "predictions_correct": correct,
        "prediction_accuracy": round(correct / total, 6),
        "all_token_accuracy_with_given_starts": round(correct / all_tokens, 6),
        "accuracy_from_third_token": round(correct_from_third / total_from_third, 6),
        "errors": len(errors), "errors_at_second_prediction": sum(
            1 for e in errors if e["prediction_position"] == 1),
        "prompt_exact4": summary["prompt_exact4"],
        "free_exact4": summary["free_exact4"],
        "sliding_exact4": summary["sliding_exact4"],
        "sliding_total": summary["sliding_total"],
        "params": summary["params"], "step": summary["step"],
        "seconds": summary["seconds"], "max_rss_mb": summary["max_rss_mb"],
        "selection": "seed 16; 10-60 words; 20-100 BPE; prompt is exact prefix",
        "checkpoint": summary["checkpoint"],
    }
    (RUN / "summary.json").write_text(json.dumps(canonical, indent=2), encoding="utf-8")
    with (RUN / "errors.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(errors[0])); w.writeheader(); w.writerows(errors)
    with (RESULTS / "e22_memo.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(canonical)); w.writeheader(); w.writerow(canonical)
    print(json.dumps(canonical, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
