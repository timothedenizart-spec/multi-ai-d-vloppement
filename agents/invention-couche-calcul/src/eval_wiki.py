"""Evalue des checkpoints sur le banc independant Wikipedia et sur l'ancien banc.

Bras :
  - base384  : checkpoints 400 pas de sprint-ponts work/full/sprint_base384_s*.pt
  - dense771 : checkpoints produit ici (work/ckpt/dense771_s*.pt)
  - nab      : checkpoints produit ici (work/ckpt/nab_s*.pt)

Memes evaluateurs que les rapports : evaluate_phrases_batched (batch 16),
evaluate_val_batched (256 fenetres), model.eval(), no_grad, 1 thread.
Aucun chiffre de temps machine n'est ecrit.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import torch

from common import (
    AGENT_DIR, ROOT, evaluate_phrases_batched, evaluate_val_batched,
    load_clean_rows, load_inputs, load_wiki_rows, make_cfg, resolve_work_root, save_json,
)
from model_nab import PulseBridge
from pulse.langue import build_model

BENCHES_OLD = ("clean_large", "clean_ext")
BENCHES_WIKI = ("wiki_ext", "wiki_large")


def load_base(work_root: Path, seed: int):
    payload = torch.load(work_root / "base" / f"base_s{seed}.pt", map_location="cpu",
                         weights_only=False)
    cfg = make_cfg(seed, max_steps=2800)
    base = build_model(cfg)
    base.load_state_dict(payload["model"], strict=True)
    base.eval()
    for p in base.parameters():
        p.requires_grad = False
    return base


def build_arm(arm: str, seed: int, work_root: Path, ckpt_dir: Path):
    base = load_base(work_root, seed)
    if arm == "base384":
        model = PulseBridge(base, variant="dense", hidden=384)
        ckpt = work_root / "full" / f"sprint_base384_s{seed}.pt"
    elif arm == "dense771":
        model = PulseBridge(base, variant="dense", hidden=771)
        ckpt = ckpt_dir / f"dense771_s{seed}.pt"
    elif arm == "nab":
        model = PulseBridge(base, variant="nab", n_neurons=512, top_k=128, aux_weight=0.01)
        ckpt = ckpt_dir / f"nab_s{seed}.pt"
    else:
        raise SystemExit(f"bras inconnu: {arm}")
    if not ckpt.exists():
        raise SystemExit(f"checkpoint manquant: {ckpt}")
    payload = torch.load(ckpt, map_location="cpu", weights_only=False)
    state = payload["model"] if isinstance(payload, dict) and "model" in payload else payload
    model.load_state_dict(state, strict=True)
    model.eval()
    for p in model.base.parameters():
        p.requires_grad = False
    sha = hashlib.sha256(ckpt.read_bytes()).hexdigest()
    return model, ckpt, sha


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="base384,nab,dense771")
    ap.add_argument("--seeds", default="0,1,2,3,4,5")
    ap.add_argument("--work-root", default=None)
    ap.add_argument("--ckpt-dir", default=str(AGENT_DIR / "work" / "ckpt"))
    ap.add_argument("--out-dir", default=str(AGENT_DIR / "mesures"))
    args = ap.parse_args()
    torch.set_num_threads(1)
    work_root = resolve_work_root(args.work_root)
    ckpt_dir = Path(args.ckpt_dir)
    out_dir = Path(args.out_dir)
    tok, data = load_inputs(work_root)

    rows_wiki = {
        "wiki_ext": load_wiki_rows("wiki_ext.csv"),
        "wiki_large": load_wiki_rows("wiki_large.csv"),
    }
    rows_old = {
        "clean_large": load_clean_rows("test_large_v3_clean.csv"),
        "clean_ext": load_clean_rows("test_ext_v6_clean.csv"),
    }
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]

    for arm in arms:
        for seed in seeds:
            model, ckpt, ckpt_sha = build_arm(arm, seed, work_root, ckpt_dir)
            ev = {}
            with torch.no_grad():
                for name in BENCHES_WIKI:
                    r = evaluate_phrases_batched(model, tok, rows_wiki[name], batch_size=16)
                    ev[name] = {"bpc": r["test_bpc"], "tokens": r["test_tokens"],
                                "phrases": r["test_phrases"]}
                for name in BENCHES_OLD:
                    r = evaluate_phrases_batched(model, tok, rows_old[name], batch_size=16)
                    ev[name] = {"bpc": r["test_bpc"], "tokens": r["test_tokens"],
                                "phrases": r["test_phrases"]}
                val = evaluate_val_batched(model, data, 128, max_windows=256, batch_size=8)
            try:
                rel = str(ckpt.resolve().relative_to(ROOT.parent.parent)).replace("\\", "/")
            except ValueError:
                rel = str(ckpt)
            rec = {
                "arm": arm, "seed": seed,
                "params": model.param_counts(),
                "eval": ev,
                "val_sub256_bpc": val["val_bpc"],
                "protocol": {
                    "base": f"base_s{seed}.pt (2800 pas, gelé)",
                    "steps": 400, "start_batch": 2800, "lr_bridge": 0.003,
                    "weight_decay": 0.01, "clip": 1.0,
                    "batch_size": 8, "seq_len": 128, "threads": 1,
                    "eval_batch_size": 16,
                    "wiki_bench": "assets/bench/wiki_ext.csv (232 phrases, 10 800 jetons), "
                                  "wiki_large.csv (116 phrases, 4 611 jetons)",
                    "old_bench": "assets/clean/ (banc non indépendant : phrases dans val.txt)",
                    "machine_time_figures": "aucun chiffre de temps dans ce JSON ; chrono mural dans mesures/chrono_pas.json",
                },
                "checkpoint": {"path": rel, "sha256": ckpt_sha},
            }
            p = out_dir / f"wiki_bench_{arm}_s{seed}.json"
            save_json(p, rec)
            print(f"[{arm} s{seed}] wiki_ext {ev['wiki_ext']['bpc']:.6f} "
                  f"wiki_large {ev['wiki_large']['bpc']:.6f} "
                  f"clean_ext {ev['clean_ext']['bpc']:.6f} "
                  f"val_sub {val['val_bpc']:.6f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
