"""Diagnostic etape 1 : portail d'ignorance sur le modele v6 frais (avant tout apprentissage)."""
from __future__ import annotations

import csv
import json
import sys

import torch

from common import WORK, load_tokenizer, load_v6_model, normaliser_texte
from loop import greedy_generate


def main() -> int:
    torch.set_num_threads(1)
    tok = load_tokenizer()
    model = load_v6_model(seed=0, weights="ref_v6")
    rows = list(csv.DictReader((WORK / "questions.csv").open(encoding="utf-8")))
    out = []
    for i, r in enumerate(rows):
        qn = normaliser_texte(r["question"])
        g = greedy_generate(model, tok, qn, max_new_tokens=32)
        nll = g["mean_neg_logprob"]
        out.append({"q": i + 1, "question": r["question"], "mean_neg_logprob": nll,
                    "decision_1.5": "search" if nll > 1.5 else "answer",
                    "text": g["text"]})
        print(f"q{i+1:03d} nll={nll:.3f} {'search' if nll > 1.5 else 'answer'} | {r['question'][:55]} | {g['text'][:40]!r}", flush=True)
    n_search = sum(1 for x in out if x["decision_1.5"] == "search")
    print(f"FRESH MODEL : {n_search}/{len(out)} search a seuil 1.5")
    (WORK / "diag_gate_fresh.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
