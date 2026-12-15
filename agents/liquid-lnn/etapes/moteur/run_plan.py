"""Construit et exécute le plan par étapes pour la brique liquide (bras read4).

Usage :
  .venv/bin/python agents/liquid-lnn/etapes/moteur/run_plan.py \
      --run-dir .work_etapes/read4 --blocks 12 --steps-per-block 10 --resume
"""
from __future__ import annotations

import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from pulse_essaim.engine import run_plan  # noqa: E402
from liq_stages import PROJECT_ROOT  # noqa: E402

GUARD_BYTES = 5_800_000_000  # seuil d'arrêt ; OOM noyau observé à ~6,04 Go


def build_plan(run_dir: str, blocks: int, steps_per_block: int, batch: int = 16,
               seqlen: int = 128, lr: float = 2e-3, seed: int = 1234,
               arm: str = "read4", d_emb: int = 64, d_hidden: int = 96,
               threads: int = 2, vocab_size: int = 512, eval_every_block: bool = False):
    prep = "ckpt/prepare_data"
    sp = {
        "train_ids": os.path.join(run_dir, prep, "train_ids.npy"),
        "val_ids": os.path.join(run_dir, prep, "val_ids.npy"),
        "test_ids": os.path.join(run_dir, prep, "test_ids.npy"),
        "meta": os.path.join(run_dir, prep, "meta.json"),
    }
    total_steps = blocks * steps_per_block
    stages = [
        {"id": "prepare_data", "label": "encodage BPE du corpus vers .npy",
         "module": "liq_stages", "func": "prepare_data",
         "args": {}, "inputs": {}, "outputs": ["train_ids.npy", "val_ids.npy", "test_ids.npy", "meta.json"],
         "free_inputs": False},
        {"id": "init_model", "label": f"initialisation read4 ({d_emb}/{d_hidden}), seed {seed}",
         "module": "liq_stages", "func": "init_model",
         "args": {"seed": seed, "arm": arm, "d_emb": d_emb, "d_hidden": d_hidden,
                  "lr": lr, "total_steps": total_steps, "threads": threads,
                  "vocab_size": vocab_size},
         "inputs": {}, "outputs": ["state.pt"], "free_inputs": False},
    ]
    prev = "ckpt/init_model/state.pt"
    for b in range(blocks):
        sid = f"train_{b:02d}"
        stages.append({
            "id": sid, "label": f"entraînement pas {b * steps_per_block}..{(b + 1) * steps_per_block}",
            "module": "liq_stages", "func": "train_block",
            "args": {"steps": steps_per_block, "batch": batch, "seqlen": seqlen,
                     "train_ids": sp["train_ids"], "threads": threads},
            "inputs": {"state": prev}, "outputs": ["state.pt"], "free_inputs": True,
        })
        prev = f"ckpt/{sid}/state.pt"
        if eval_every_block:
            stages.append({
                "id": f"val_{b:02d}", "label": f"bpc validation après bloc {b + 1}",
                "module": "liq_stages", "func": "eval_split",
                "args": {"split": "val", "ids": sp["val_ids"], "tpc": None,
                         "meta": sp["meta"], "n_batches": 12, "threads": threads},
                "inputs": {"state": prev}, "outputs": [], "free_inputs": False,
            })
    stages.append({
        "id": "val_final", "label": "bpc validation final (30 lots)",
        "module": "liq_stages", "func": "eval_split",
        "args": {"split": "val", "ids": sp["val_ids"], "tpc": None,
                 "meta": sp["meta"], "n_batches": 30, "threads": threads},
        "inputs": {"state": prev}, "outputs": [], "free_inputs": False,
    })
    stages.append({
        "id": "test_final", "label": "bpc test final (30 lots)",
        "module": "liq_stages", "func": "eval_split",
        "args": {"split": "test", "ids": sp["test_ids"], "tpc": None,
                 "meta": sp["meta"], "n_batches": 30, "threads": threads},
        "inputs": {"state": prev}, "outputs": [], "free_inputs": False,
    })
    stages.append({
        "id": "export_model", "label": "export des poids finaux",
        "module": "liq_stages", "func": "export_model",
        "args": {"threads": threads},
        "inputs": {"state": prev}, "outputs": ["model_state.pt"], "free_inputs": False,
    })
    return {
        "name": f"liquid_{arm}_etapes",
        "run_dir": run_dir,
        "guard_bytes": GUARD_BYTES,
        "stages": stages,
        "meta": {"arm": arm, "blocks": blocks, "steps_per_block": steps_per_block,
                 "total_steps": total_steps, "batch": batch, "seqlen": seqlen,
                 "lr": lr, "seed": seed, "d_emb": d_emb, "d_hidden": d_hidden,
                 "threads": threads, "vocab_size": vocab_size},
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default=os.path.join(PROJECT_ROOT, ".work_etapes", "read4"))
    ap.add_argument("--blocks", type=int, default=12)
    ap.add_argument("--steps-per-block", type=int, default=10)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seqlen", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--arm", default="read4")
    ap.add_argument("--d-emb", type=int, default=64)
    ap.add_argument("--d-hidden", type=int, default=96)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--resume", action="store_true",
                    help="reprise (comportement par defaut ; option acceptee pour lisibilite)")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()
    plan = build_plan(os.path.abspath(a.run_dir), a.blocks, a.steps_per_block,
                      batch=a.batch, seqlen=a.seqlen, lr=a.lr, seed=a.seed,
                      arm=a.arm, d_emb=a.d_emb, d_hidden=a.d_hidden, threads=a.threads)
    s = run_plan(plan, resume=True, force=a.force, quiet=a.quiet)
    print(s)
