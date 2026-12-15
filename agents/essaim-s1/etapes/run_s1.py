#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Plan et execution de la brique S1 (donnees longues) par ETAPES + PAQUETS.

Chaine complete :
  1. encodage BPE des splits long par PAQUETS (PacketEngine, gros paquets,
     ordre exact des lignes, garde-fou disque) -> train/val/test_ids.bin ;
  2. init du modele GRULM (etat complet sur disque) ;
  3. N blocs d'entrainement de M pas chacun (AdamW, scheduler, RNG etat
     checkpointes ; chaque bloc est un processus separe ; le checkpoint
     precedent est libere apres succes) ;
  4. evaluation val/test par PAQUETS avec reduction ordonnee exacte ;
  5. grille B (30 echantillons), test des 4 jetons exacts, export du modele.

Usage :
  .venv/bin/python run_s1.py [--steps 2800 --blocks 14 --batch 64 --seq 128]
      [--seed 1234 --d 160 --lr 0.003 --threads 4]
      [--data-root ...] [--corpus-dir ...] [--tok-path ...]
      [--run-dir runs/train] [--resume]
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from pulse_essaim.engine import run_plan  # noqa: E402

DEFAULT_DATA_ROOT = os.path.abspath(os.path.join(ROOT, "..", "..", ".."))
GUARD_BYTES = 5_800_000_000


def build_plan(run_dir: str, corpus_dir: str, tok_path: str,
               steps: int = 2800, blocks: int = 14, batch: int = 64,
               seq: int = 128, d: int = 160, lr: float = 3e-3,
               seed: int = 1234, threads: int = 4, vocab: int = 1024) -> dict:
    if blocks <= 0 or steps % blocks != 0:
        raise ValueError("steps doit etre divisible par blocks")
    per_block = steps // blocks
    run_dir = os.path.abspath(run_dir)
    corpus_dir = os.path.abspath(corpus_dir)
    tok_path = os.path.abspath(tok_path)
    cfg = {
        "vocab": vocab, "d": d, "batch": batch, "seq": seq,
        "lr": lr, "steps": steps, "seed": seed, "threads": threads,
    }
    stages = []
    ids_paths = {}
    for split in ("train", "val", "test"):
        corpus_path = os.path.join(corpus_dir, f"{split}.txt")
        stages.append({
            "id": f"encode_{split}",
            "label": f"encodage BPE par paquets : {split}",
            "module": "pulse_essaim.s1_stages",
            "func": "encode_split_packets_stage",
            "args": {"split": split, "tok_path": tok_path},
            "inputs": {"corpus": corpus_path},
            "outputs": [f"{split}_ids.bin"],
            "free_inputs": False,
        })
        ids_paths[split] = os.path.join(run_dir, "ckpt", f"encode_{split}",
                                        f"{split}_ids.bin")

    stages.append({
        "id": "init_model",
        "label": "initialisation du modele (318 400 parametres)",
        "module": "pulse_essaim.s1_stages",
        "func": "init_model_stage",
        "args": {"config": cfg, "threads": threads},
        "inputs": {}, "outputs": ["state.pt"], "free_inputs": False,
    })
    prev = "ckpt/init_model/state.pt"
    for b in range(blocks):
        sid = f"train_{b:02d}"
        stages.append({
            "id": sid,
            "label": f"entrainement pas {b*per_block}..{(b+1)*per_block}",
            "module": "pulse_essaim.s1_stages",
            "func": "train_block_stage",
            "args": {"steps": per_block, "train_ids": ids_paths["train"],
                     "threads": threads},
            "inputs": {"state": prev},
            "outputs": ["state.pt"],
            "free_inputs": True,
        })
        prev = f"ckpt/{sid}/state.pt"

    final_state = prev
    for split in ("val", "test"):
        stages.append({
            "id": f"eval_{split}",
            "label": f"evaluation {split} par paquets (somme ordonnee exacte)",
            "module": "pulse_essaim.s1_stages",
            "func": "eval_split_stage",
            "args": {"split": split, "ids": ids_paths[split], "threads": threads},
            "inputs": {"state": final_state},
            "outputs": [f"eval_{split}.json"],
            "free_inputs": False,
        })
    stages.append({
        "id": "grid_b",
        "label": "30 echantillons + grille B",
        "module": "pulse_essaim.s1_stages",
        "func": "grid_b_stage",
        "args": {"tok_path": tok_path, "threads": threads},
        "inputs": {"state": final_state,
                   "train_corpus": os.path.join(corpus_dir, "train.txt")},
        "outputs": ["grid_b.json"], "free_inputs": False,
    })
    stages.append({
        "id": "fourgram",
        "label": "test 4 jetons exacts sur 30 phrases",
        "module": "pulse_essaim.s1_stages",
        "func": "fourgram_stage",
        "args": {"tok_path": tok_path, "threads": threads},
        "inputs": {"state": final_state,
                   "test_corpus": os.path.join(corpus_dir, "test.txt")},
        "outputs": ["fourgram.json"], "free_inputs": False,
    })
    stages.append({
        "id": "export_model",
        "label": "export du modele final (poids seuls)",
        "module": "pulse_essaim.s1_stages",
        "func": "export_model_stage",
        "args": {"threads": threads},
        "inputs": {"state": final_state},
        "outputs": ["model.pt"], "free_inputs": False,
    })
    return {
        "name": "s1_train_long",
        "run_dir": run_dir,
        "guard_bytes": GUARD_BYTES,
        "stages": stages,
        "meta": {
            "config": cfg, "blocks": blocks, "steps_per_block": per_block,
            "corpus_dir": corpus_dir, "tok_path": tok_path,
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default=os.path.join(ROOT, "runs", "train"))
    ap.add_argument("--data-root", default=os.environ.get("S1_DATA_ROOT", DEFAULT_DATA_ROOT))
    ap.add_argument("--corpus-dir", default=None)
    ap.add_argument("--tok-path", default=None)
    ap.add_argument("--steps", type=int, default=2800)
    ap.add_argument("--blocks", type=int, default=14)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--seq", type=int, default=128)
    ap.add_argument("--d", type=int, default=160)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--vocab", type=int, default=1024)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    data_root = os.path.abspath(args.data_root)
    corpus_dir = args.corpus_dir or os.path.join(data_root, "data", "corpus", "s1_long")
    tok_path = args.tok_path or os.path.join(data_root, "data", "tok", "bpe1024_s1_long.json")
    if not args.resume and os.path.isdir(args.run_dir):
        shutil.rmtree(args.run_dir)
    plan = build_plan(
        args.run_dir, corpus_dir, tok_path,
        steps=args.steps, blocks=args.blocks, batch=args.batch, seq=args.seq,
        d=args.d, lr=args.lr, seed=args.seed, threads=args.threads,
        vocab=args.vocab,
    )
    summary = run_plan(plan)
    print(summary)


if __name__ == "__main__":
    main()
