"""Réévalue un checkpoint v6 sur le banc propre v2 (et sur les bancs publiés pour contrôle).

Usage : python eval_clean.py --arm d_nokey --seed 0 [--ckpt path]
Écrit mesures/clean_eval/clean_eval_{arm}_s{seed}.json dans agents/verif-v2.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[3]
V6 = REPO / "agents" / "assemblage-v6"
HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(V6 / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent / "shims"))
os.chdir(V6)

from common import (  # noqa: E402
    evaluate_phrases_batched, load_inputs, make_cfg,
)
from pulse.langue import build_model  # noqa: E402
from v6_model import PulseV6  # noqa: E402


def load_rows(path: Path):
    return list(csv.DictReader(path.open(encoding="utf-8")))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--out-dir", default=str(HERE / "mesures" / "clean_eval"))
    args = ap.parse_args()
    torch.set_num_threads(1)
    arm, seed = args.arm, args.seed
    ckpt_path = Path(args.ckpt) if args.ckpt else V6 / "work" / "full" / f"v6_{arm}_s{seed}.pt"
    if not ckpt_path.exists():
        print(f"[eval] missing checkpoint {ckpt_path}", flush=True)
        return 2
    t0 = time.time()
    tok, data = load_inputs()
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = make_cfg(seed, max_steps=2800)
    # construire le modèle puis charger l'état complet (le socle est dans le state_dict)
    base = build_model(cfg)
    model = PulseV6(base, seed=seed, variant=arm)
    model.load_state_dict(ck["model"], strict=True)
    model.eval()
    n_params = int(sum(p.numel() for p in model.parameters()))
    rows_old_large = load_rows(V6 / "assets" / "test_large_v3.csv")
    rows_old_ext = load_rows(V6 / "work" / "test_ext_v6.csv")
    rows_clean_large = load_rows(V6 / "work" / "clean" / "test_large_v3_clean.csv")
    rows_clean_ext = load_rows(V6 / "work" / "clean" / "test_ext_v6_clean.csv")
    res = {
        "arm": arm, "seed": seed, "checkpoint": str(ckpt_path),
        "checkpoint_stage": ck.get("stage"), "params": n_params,
        "old_test_large": evaluate_phrases_batched(model, tok, rows_old_large, batch_size=16),
        "old_test_ext": evaluate_phrases_batched(model, tok, rows_old_ext, batch_size=16),
        "clean_test_large": evaluate_phrases_batched(model, tok, rows_clean_large, batch_size=16),
        "clean_test_ext": evaluate_phrases_batched(model, tok, rows_clean_ext, batch_size=16),
    }
    res["seconds"] = time.time() - t0
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"clean_eval_{arm}_s{seed}.json"
    out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[eval] {arm} s{seed} old large {res['old_test_large']['test_bpc']:.6f} "
          f"ext {res['old_test_ext']['test_bpc']:.6f} | clean large "
          f"{res['clean_test_large']['test_bpc']:.6f} ({res['clean_test_large']['test_phrases']}p/"
          f"{res['clean_test_large']['test_tokens']}t) ext {res['clean_test_ext']['test_bpc']:.6f} "
          f"({res['clean_test_ext']['test_phrases']}p/{res['clean_test_ext']['test_tokens']}t) "
          f"{res['seconds']:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
