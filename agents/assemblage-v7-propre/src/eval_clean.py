"""Réévalue un checkpoint v7 ou v6 déjà entraîné sur le banc propre (règle verif-v2).

Sans réentraînement : charge le checkpoint, reconstruit le modèle (PulseV7 ou PulseV6),
évalue sur les CSV propres 8-grammes de tokens (test_large_v3 116 ph. / 4 207 tok. ;
test_ext_v6 232 ph. / 10 818 tok.) et, en option (--old), sur les anciens bancs publiés
pour contrôle de reproduction.

Usage :
  python src/eval_clean.py --family v7 --variant d_mlp384 --seed 0 [--step 3200] [--old]
  python src/eval_clean.py --family v6 --variant d_mlp --seed 0 --ckpt PATH [--old]
Écrit mesures/clean_eval/clean_eval_{tag}_s{seed}.json.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parents[1]          # agents/assemblage-v7-propre
AGENTS = HERE.parent                                 # agents
REPO = AGENTS.parent                                 # repo
V7 = AGENTS / "assemblage-v7"
V6 = AGENTS / "assemblage-v6"
WORKSPACE = REPO.parent
V6_FRESH_FULL = WORKSPACE / "fresh" / "agents" / "assemblage-v6" / "work" / "full"

# Le chemin v7 fournit common.py (évaluation identique), v7_model.py et vendor/socle_e1.
sys.path.insert(0, str(V7 / "src"))
import common  # noqa: E402
from common import (  # noqa: E402
    MemoryGuard, evaluate_phrases_batched, load_inputs, make_cfg, peak_rss_gib,
)
from pulse.langue import build_model  # noqa: E402
from v7_model import PulseV7  # noqa: E402

# v6_model importe v3_model (fichier identique, sha 670b908a… dans les deux dossiers).
sys.path.insert(0, str(V6 / "src"))
from v6_model import PulseV6  # noqa: E402

CLEAN_SHA = {
    "test_large_v3": "db24705829b619412f713804117ae9138e104362aa92f1c323857bf25cd432dd",
    "test_ext_v6": "c56cb312385b208fed10873f75f9ff4b1c33c1d85ca733526ddf6a530248bf26",
}
OLD_SHA = {
    "test_large_v3": "40f0f59d56fb66413596b01c0a18d40aec5fa5942ad0c8401f0b5111a5282330",
    "test_ext_v6": "1ee1481996335e327ba8a84088218603fc75c02f763a1427f05c20d96c6fe4c8",
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_rows(path: Path) -> list[dict]:
    return list(csv.DictReader(path.open(encoding="utf-8")))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", choices=("v7", "v6"), required=True)
    ap.add_argument("--variant", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--step", type=int, default=None,
                    help="snapshot de prolongation gelée (3200 ou 4000) pour v7")
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--old", action="store_true",
                    help="évalue aussi les anciens bancs (contrôle de reproduction)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    torch.set_num_threads(1)
    seed, variant = args.seed, args.variant
    if args.ckpt:
        ckpt_path = Path(args.ckpt)
    elif args.family == "v7":
        if args.step is not None:
            name = f"v7ext{args.step}_{variant}_s{seed}.pt"
        else:
            name = f"v7_{variant}_s{seed}.pt"
        ckpt_path = V7 / "work" / "full" / name
    else:
        ckpt_path = V6_FRESH_FULL / f"v6_{variant}_s{seed}.pt"
    if not ckpt_path.exists():
        print(f"[eval] MISSING checkpoint {ckpt_path}", flush=True)
        return 2

    if args.family == "v7":
        tag = f"v7ext{args.step}_{variant}" if args.step is not None else f"v7_{variant}"
    else:
        tag = f"v6_{variant}"

    clean_large_path = HERE / "work" / "clean" / "test_large_v3_clean.csv"
    clean_ext_path = HERE / "work" / "clean" / "test_ext_v6_clean.csv"
    for name, path in (("test_large_v3", clean_large_path), ("test_ext_v6", clean_ext_path)):
        got = sha256(path)
        if got != CLEAN_SHA[name]:
            print(f"[eval] BAD SHA {path}: {got} != {CLEAN_SHA[name]}", flush=True)
            return 3
    rows_clean_large = load_rows(clean_large_path)
    rows_clean_ext = load_rows(clean_ext_path)

    old_large_path = V7 / "assets" / "test_large_v3.csv"
    old_ext_path = V7 / "work" / "test_ext_v6.csv"
    rows_old_large = rows_old_ext = None
    if args.old:
        for name, path in (("test_large_v3", old_large_path), ("test_ext_v6", old_ext_path)):
            got = sha256(path)
            if got != OLD_SHA[name]:
                print(f"[eval] BAD SHA {path}: {got} != {OLD_SHA[name]}", flush=True)
                return 3
        rows_old_large = load_rows(old_large_path)
        rows_old_ext = load_rows(old_ext_path)

    t0 = time.time()
    guard = MemoryGuard(f"eval_clean_{tag}_s{seed}").start()
    tok, _data = load_inputs()
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    ck_seed = int(ck.get("seed", seed))
    if ck_seed != seed:
        print(f"[eval] seed mismatch {ckpt_path}: {ck_seed} != {seed}", flush=True)
        return 4
    cfg = make_cfg(seed, max_steps=2800)
    base = build_model(cfg)
    if args.family == "v7":
        if ck.get("variant") != variant:
            print(f"[eval] variant mismatch {ckpt_path}: {ck.get('variant')} != {variant}",
                  flush=True)
            return 4
        model = PulseV7(base, seed=seed, variant=variant)
    else:
        if ck.get("variant") != variant:
            print(f"[eval] variant mismatch {ckpt_path}: {ck.get('variant')} != {variant}",
                  flush=True)
            return 4
        model = PulseV6(base, seed=seed, variant=variant)
    model.load_state_dict(ck["model"], strict=True)
    model.eval()
    n_params = int(sum(p.numel() for p in model.parameters()))

    res = {
        "family": args.family, "tag": tag, "arm": variant, "seed": seed,
        "checkpoint": str(ckpt_path), "stage": ck.get("stage"),
        "variant_in_ckpt": ck.get("variant"), "params": n_params,
        "clean_bench": {
            "rule": "verif-v2 : 8-grammes de tokens BPE exclus contre train.txt et val_sub256",
            "test_large_v3_sha256": CLEAN_SHA["test_large_v3"],
            "test_ext_v6_sha256": CLEAN_SHA["test_ext_v6"],
        },
        "clean_test_large": evaluate_phrases_batched(model, tok, rows_clean_large,
                                                     batch_size=16),
        "clean_test_ext": evaluate_phrases_batched(model, tok, rows_clean_ext,
                                                   batch_size=16),
    }
    if args.old:
        res["old_test_large"] = evaluate_phrases_batched(model, tok, rows_old_large,
                                                         batch_size=16)
        res["old_test_ext"] = evaluate_phrases_batched(model, tok, rows_old_ext,
                                                       batch_size=16)
    res["seconds"] = time.time() - t0
    res["peak_rss_gib"] = guard.stop()
    res["peak_rss_gib_proc"] = peak_rss_gib()
    res["torch_threads"] = torch.get_num_threads()

    out = Path(args.out) if args.out else (
        HERE / "mesures" / "clean_eval" / f"clean_eval_{tag}_s{seed}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    cl = res["clean_test_large"]
    ce = res["clean_test_ext"]
    msg = (f"[eval] {tag} s{seed} clean large {cl['test_bpc']:.6f} "
           f"({cl['test_phrases']}p/{cl['test_tokens']}t) ext {ce['test_bpc']:.6f} "
           f"({ce['test_phrases']}p/{ce['test_tokens']}t)")
    if args.old:
        msg += (f" | old large {res['old_test_large']['test_bpc']:.6f} "
                f"ext {res['old_test_ext']['test_bpc']:.6f}")
    msg += f" | {res['seconds']:.1f}s rss {res['peak_rss_gib']:.3f}"
    print(msg, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
