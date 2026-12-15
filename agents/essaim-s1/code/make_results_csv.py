#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""S1 - regroupe les JSON de runs en un CSV de resultats lisible.

Usage : python3 scripts/make_results_csv.py
Sortie : results/s1_results.csv
"""

from __future__ import annotations

import csv
import glob
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")

FIELDS = [
    "tag", "corpus", "seed", "params", "vocab", "batch", "seq", "steps_done",
    "train_seconds", "epochs_equivalent", "final_train_loss",
    "chars_train", "lines_train", "chars_val", "chars_test", "lines_test",
    "bpc_val", "bpc_test", "top1_val", "top1_test", "top5_val", "top5_test",
    "exact4_rate_test", "fourgram_samples_with_run", "fourgram_samples_start4",
    "grid_b_corrects", "grid_b_samples", "generated_word_in_vocab",
    "generated_words", "run_json",
]


def main() -> None:
    rows = []
    for path in sorted(glob.glob(os.path.join(RES, "s1_run_*.json"))):
        if ".fourgram" in path:
            continue
        with open(path, encoding="utf-8") as f:
            m = json.load(f)
        if "steps_done" not in m or "val" not in m:
            continue
        rows.append({
            "tag": m["tag"], "corpus": m["corpus"], "seed": m["seed"],
            "params": m["params"], "vocab": m["vocab"], "batch": m["batch"],
            "seq": m["seq"], "steps_done": m["steps_done"],
            "train_seconds": m["train_seconds"],
            "epochs_equivalent": m["epochs_equivalent"],
            "final_train_loss": m["final_train_loss"],
            "chars_train": m["chars_train"], "lines_train": m["lines_train"],
            "chars_val": m["chars_val"], "chars_test": m["chars_test"],
            "lines_test": m["lines_test"],
            "bpc_val": m["val"]["bpc"], "bpc_test": m["test"]["bpc"],
            "top1_val": m["val"]["top1"], "top1_test": m["test"]["top1"],
            "top5_val": m["val"]["top5"], "top5_test": m["test"]["top5"],
            "exact4_rate_test": m["test"]["exact4_rate"],
            "fourgram_samples_with_run": m["four_gram_30"]["avec_au_moins_une_suite4"],
            "fourgram_samples_start4": m["four_gram_30"]["avec_4_exacts_au_debut"],
            "grid_b_corrects": m["grid_b"]["corrects"],
            "grid_b_samples": m["grid_b"]["echantillons"],
            "generated_word_in_vocab": m["generated_word_in_vocab"],
            "generated_words": m["generated_words"],
            "run_json": os.path.relpath(path, ROOT),
        })
    out = os.path.join(RES, "s1_results.csv")
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, restval="")
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} runs -> {os.path.relpath(out, ROOT)}")
    for r in rows:
        print(f"{r['tag']:18s} top1={r['top1_test']:.4f} top5={r['top5_test']:.4f} "
              f"bpc={r['bpc_test']:.3f} exact4={r['exact4_rate_test']:.5f} "
              f"4g_echant={r['fourgram_samples_with_run']}/{r['grid_b_samples']} "
              f"B={r['grid_b_corrects']}/{r['grid_b_samples']} "
              f"t={r['train_seconds']}s")


if __name__ == "__main__":
    main()
