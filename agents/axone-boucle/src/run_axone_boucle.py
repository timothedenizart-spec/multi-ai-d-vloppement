"""Point d'entree de la boucle AXONE (a lancer quand plus aucun autre calcul lourd ne tourne).

Preflight bloquant : banque de reponses predefinies construite (etanche,
8-grammes partages = 0), poids v6 presents, aucun autre entrainement lourd actif.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

from boucle import run_boucle
from common import (AXONE_WORK, WORK, ensure_dirs, load_boucle_model, load_tokenizer, save_json)
from feedback import VersionStore
from predifinies import build_bank
from verification import Verifier

HEAVY_MARKERS = ("run_palier2.py", "supervise_palier2.py", "chain_axone_ablations.py",
                 "train_arms.py", "run_wiki.py", "train_sgjepa.py")


def heavy_active() -> list[dict]:
    import os
    import psutil
    me = os.getpid()
    out = []
    for p in psutil.process_iter(["pid", "name", "cmdline"]):
        try:
            if p.info["pid"] == me:
                continue
            name = (p.info.get("name") or "").lower()
            cmd = " ".join(p.info.get("cmdline") or [])
            if "python" not in name and "python" not in cmd.lower():
                continue
            if any(m in cmd for m in HEAVY_MARKERS):
                out.append(p.info["pid"])
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=5)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--steps", type=int, default=1)
    ap.add_argument("--run-id", default=None)
    args = ap.parse_args()
    ensure_dirs()
    torch.set_num_threads(1)
    reasons = []
    bank_path = WORK / "predefinies_bank.json"
    bank = json.loads(bank_path.read_text(encoding="utf-8")) if bank_path.exists() else build_bank()
    if bank["leak"]["shared"] != 0:
        reasons.append(f"banque non etanche : {bank['leak']['shared']} 8-grammes partages")
    w = AXONE_WORK / "full" / f"ref_v6_s{args.seed}.pt"
    if not w.exists():
        reasons.append(f"poids v6 absents : {w}")
    if heavy_active():
        reasons.append(f"autre entrainement lourd actif : {heavy_active()}")
    if reasons:
        print("[axone-boucle] BLOQUE :", reasons, flush=True)
        return 3
    save_json(bank_path, bank)
    run_id = args.run_id or time.strftime("run_%Y%m%d_%H%M%S")
    run_dir = WORK / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    tok = load_tokenizer()
    model = load_boucle_model(args.seed)
    store = VersionStore(WORK / "versions" / run_id)
    verifier = Verifier()
    rows = bank["test"][:args.limit]
    out = []
    for i, r in enumerate(rows):
        fb = "like" if i % 2 == 0 else "dislike"
        rec = run_boucle(model, tok, store, r["question"], expected=r["answer"],
                         feedback=fb, verifier=verifier, lr=args.lr, steps=args.steps,
                         max_new_tokens=16, eval_rows=rows,
                         journal_path=run_dir / "journal.jsonl")
        print(f"[axone-boucle] {i + 1}/{len(rows)} {fb} ok={rec['feedback'].get('effect_ok')} "
              f"delta={rec.get('eval_delta')}", flush=True)
        out.append({"question": r["question"], "feedback": fb,
                    "effect_ok": rec["feedback"].get("effect_ok"),
                    "delta_prob": rec["feedback"].get("delta_prob"),
                    "eval_delta": rec.get("eval_delta")})
    save_json(run_dir / "summary.json", {"run_id": run_id, "seed": args.seed, "rows": out})
    print(f"[axone-boucle] resume : {run_dir / 'summary.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
