#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Plan et execution de la construction du corpus S1 long par ETAPES.

Une etape par livre Gutenberg (nettoyage + decoupage en phrases), puis une
etape de fusion (dedoublonnage dans l'ordre exact des livres, corpus long et
court temoin, statistiques). Chaque etape est un processus separe ; ses
sorties sont des checkpoints disque ; une entree consommee est liberee.

Usage :
  .venv/bin/python run_corpus.py [--data-root /chemin/vers/racine] [--resume]
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from pulse_essaim import s1_corpus  # noqa: E402
from pulse_essaim.engine import run_plan  # noqa: E402

DEFAULT_DATA_ROOT = os.path.abspath(os.path.join(ROOT, "..", "..", ".."))
GUARD_BYTES = 5_800_000_000  # 5,80 Go (OOM noyau observe vers 6,04 Go)


def build_plan(run_dir: str, data_root: str) -> dict:
    raw_dir = os.path.join(os.path.abspath(data_root), "data", "raw")
    stages = []
    for idx, (bid, author, work, part) in enumerate(s1_corpus.BOOKS):
        stages.append({
            "id": f"book_{idx:02d}",
            "label": f"livre {bid} {work[:36]}",
            "module": "pulse_essaim.s1_stages",
            "func": "process_book_stage",
            "args": {
                "raw_path": os.path.join(raw_dir, f"pg{bid}.txt"),
                "gutenberg_id": bid, "auteur": author, "oeuvre": work,
                "partie": part,
            },
            "inputs": {}, "outputs": ["book.json"], "free_inputs": False,
        })
    outputs = ["s1_long/train.txt", "s1_long/val.txt", "s1_long/test.txt",
               "s1_short/train.txt", "s1_short/val.txt", "s1_short/test.txt",
               "s1_corpus_stats.csv", "s1_corpus_stats.json"]
    inputs = {f"book_{idx:02d}": f"ckpt/book_{idx:02d}/book.json"
              for idx in range(len(s1_corpus.BOOKS))}
    stages.append({
        "id": "merge_corpus",
        "label": "dedoublonnage + corpus long/court + statistiques",
        "module": "pulse_essaim.s1_stages",
        "func": "merge_corpus_stage",
        "args": {},
        "inputs": inputs, "outputs": outputs, "free_inputs": True,
    })
    return {
        "name": "s1_corpus_long",
        "run_dir": os.path.abspath(run_dir),
        "guard_bytes": GUARD_BYTES,
        "stages": stages,
        "meta": {"data_root": os.path.abspath(data_root), "livres": len(s1_corpus.BOOKS)},
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default=os.path.join(ROOT, "runs", "corpus"))
    ap.add_argument("--data-root", default=os.environ.get("S1_DATA_ROOT", DEFAULT_DATA_ROOT))
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    if not args.resume and os.path.isdir(args.run_dir):
        shutil.rmtree(args.run_dir)
    plan = build_plan(args.run_dir, args.data_root)
    summary = run_plan(plan)
    print(summary)


if __name__ == "__main__":
    main()
