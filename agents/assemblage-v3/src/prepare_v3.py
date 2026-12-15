"""Prépare les artefacts v3 : tâches cibles (déciles de fréquence) et test élargi.

- La cible de tâche n'est plus y%10 : c'est la classe de fréquence (10 déciles de masse
  égale sur les tokens d'entraînement) du jeton cible. Les classes sont calculées une fois
  sur train_ids et écrites dans assets/task_labels_v3.json + work/task_labels.npy.
- Le test élargi est un échantillon déterministe (1 ligne non vide sur 20) de val.txt,
  jamais utilisé pour l'entraînement (ni train.txt, ni batchs de base). Le test E10 de
  40 phrases reste le test de comparaison directe avec v2.
"""
from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from common import ROOT, load_inputs, save_json


def main() -> int:
    torch.set_num_threads(1)
    tok, data = load_inputs()
    counts = torch.bincount(data.train_ids, minlength=1024).numpy().astype(np.int64)
    total = int(counts.sum())
    # Déciles de masse : chaque classe reçoit ~10 % des occurrences d'entraînement.
    order = np.argsort(-counts, kind="stable")
    csum = np.cumsum(counts[order])
    labels = np.zeros(1024, dtype=np.int64)
    for k in range(10):
        lo = 0 if k == 0 else int(np.searchsorted(csum, total * k / 10.0, side="right"))
        hi = 1024 if k == 9 else int(np.searchsorted(csum, total * (k + 1) / 10.0, side="right"))
        for tid in order[lo:hi]:
            labels[int(tid)] = k
    # tokens de fréquence nulle (ne devraient pas exister) : dernière classe
    labels[counts == 0] = 9
    np.save(ROOT / "work" / "task_labels.npy", labels)
    train_mass = np.bincount(labels[data.train_ids.numpy()], minlength=10)
    val_mass = np.bincount(labels[data.val_ids.numpy()], minlength=10)
    meta = {
        "definition": "10 déciles de fréquence des jetons cibles (masse égale sur train_ids), pas y%10",
        "labels": [int(x) for x in labels],
        "train_mass": [int(x) for x in train_mass],
        "val_mass": [int(x) for x in val_mass],
        "train_total": int(train_mass.sum()),
        "val_total": int(val_mass.sum()),
        "val_majority_baseline": float(val_mass.max() / val_mass.sum()),
        "train_majority_baseline": float(train_mass.max() / train_mass.sum()),
        "vocab_per_class": [int((labels == k).sum()) for k in range(10)],
        "top_tokens_per_class": [[int(x) for x in order[labels[order] == k][:8]] for k in range(10)],
    }
    save_json(ROOT / "assets" / "task_labels_v3.json", meta)

    # Test élargi : 1 ligne sur 20 de val.txt (non vide), sans recouvrement avec train
    val_lines = [ln.strip() for ln in (ROOT / "work" / "val.txt").read_text(encoding="utf-8").splitlines()]
    val_lines = [ln for ln in val_lines if len(ln) >= 20]
    picked = [ln for i, ln in enumerate(val_lines) if i % 20 == 7]
    rows = [{"id": i + 1, "text": tx} for i, tx in enumerate(picked)]
    out_csv = ROOT / "assets" / "test_large_v3.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=["id", "text"])
        wr.writeheader()
        wr.writerows(rows)
    n_tokens = n_chars = 0
    for r in rows:
        ids, lens = tok.encode_with_lengths(r["text"])
        n_tokens += len(ids) - 1
        n_chars += int(sum(lens[1:]))
    print(json.dumps({
        "task_labels": {k: v for k, v in meta.items() if k != "labels"},
        "test_large": {"source_lines": len(val_lines), "phrases": len(rows),
                       "tokens": n_tokens, "chars": n_chars},
    }, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
