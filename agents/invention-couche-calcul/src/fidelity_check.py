"""Controle de fidelite : retrouver exactement des valeurs deja mesurees.

1. base384 (checkpoints 400 pas de sprint-ponts) re-evalue sur l'ancien banc :
   comparaison exacte avec controles/arm_base384_s*.json.
2. base384 re-evalue sur le banc Wikipedia : comparaison avec les JSON publies
   par la branche freebuff/verification-sprint (--verif-dir).
3. NAB et dense771 re-entraines (graines 0-2 deja mesurees) : comparaison avec les
   anciens JSON sauvegardes (--old-dir).
4. Coherence interne : evaluation du checkpoint (wiki_bench_*.json) contre le JSON
   d'entrainement (proto_*.json) pour les metriques de l'ancien banc.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from common import AGENT_DIR, save_json

OLD_METRICS = ("clean_large", "clean_ext", "val_sub256")
WIKI_METRICS = ("wiki_ext", "wiki_large")


def get_metric(d: dict, name: str) -> float:
    if name == "val_sub256":
        return float(d["val_sub256_bpc"])
    return float(d["eval"][name]["bpc"])


def compare(a: float, b: float) -> dict:
    return {"observed": a, "reference": b, "abs_diff": abs(a - b), "exact": a == b}


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mesures-dir", default=str(AGENT_DIR / "mesures"))
    ap.add_argument("--controles-dir", default=str(AGENT_DIR / "controles"))
    ap.add_argument("--old-dir", default=str(AGENT_DIR / "work" / "old_results"))
    ap.add_argument("--verif-dir", default=None)
    ap.add_argument("--out", default=str(AGENT_DIR / "mesures" / "fidelity_check.json"))
    args = ap.parse_args()
    mes = Path(args.mesures_dir)
    ctrl = Path(args.controles_dir)
    old = Path(args.old_dir)
    seeds = [0, 1, 2, 3, 4, 5]
    out: dict = {}

    # 1. base384 : ancien banc, controle commite.
    per = {}
    all_exact = True
    max_diff = 0.0
    for s in seeds:
        m = load(mes / f"wiki_bench_base384_s{s}.json")
        c = load(ctrl / f"arm_base384_s{s}.json")
        rec = {}
        for metric in OLD_METRICS:
            cmp = compare(get_metric(m, metric), get_metric(c, metric))
            rec[metric] = cmp
            all_exact &= cmp["exact"]
            max_diff = max(max_diff, cmp["abs_diff"])
        per[str(s)] = rec
    out["base384_old_bench_vs_controles"] = {
        "all_exact": all_exact, "max_abs_diff": max_diff, "per_seed": per,
        "s0_clean_ext_observed": per["0"]["clean_ext"]["observed"],
        "s0_clean_ext_reference": per["0"]["clean_ext"]["reference"],
    }

    # 2. base384 : banc wiki, JSON de verification-sprint.
    if args.verif_dir:
        vd = Path(args.verif_dir)
        if not vd.is_absolute():
            vd = AGENT_DIR.parents[2] / vd
        per = {}
        all_exact = True
        max_diff = 0.0
        for s in seeds:
            m = load(mes / f"wiki_bench_base384_s{s}.json")
            v = load(vd / f"wiki_bench_base384_s{s}.json")
            rec = {}
            for metric in WIKI_METRICS:
                cmp = compare(get_metric(m, metric), get_metric(v, metric))
                rec[metric] = cmp
                all_exact &= cmp["exact"]
                max_diff = max(max_diff, cmp["abs_diff"])
            per[str(s)] = rec
        out["base384_wiki_vs_verification_sprint"] = {
            "all_exact": all_exact, "max_abs_diff": max_diff, "per_seed": per,
        }

    # 3. NAB et dense771 re-entraines contre les anciens JSON (graines 0-2).
    for arm in ("nab", "dense771"):
        per = {}
        all_exact = True
        max_diff = 0.0
        for s in (0, 1, 2):
            of = old / f"proto_{arm}_s{s}.json"
            if not of.exists():
                continue
            new = load(mes / f"proto_{arm}_s{s}.json")
            ref = load(of)
            rec = {}
            for metric in OLD_METRICS:
                cmp = compare(get_metric(new, metric), get_metric(ref, metric))
                rec[metric] = cmp
                all_exact &= cmp["exact"]
                max_diff = max(max_diff, cmp["abs_diff"])
            per[str(s)] = rec
        out[f"{arm}_retrain_vs_old_results_s0_2"] = {
            "all_exact": all_exact, "max_abs_diff": max_diff, "per_seed": per,
        }

    # 4. Coherence interne : evaluation du checkpoint vs JSON d'entrainement.
    for arm in ("nab", "dense771"):
        per = {}
        all_exact = True
        max_diff = 0.0
        for s in seeds:
            m = load(mes / f"wiki_bench_{arm}_s{s}.json")
            p = load(mes / f"proto_{arm}_s{s}.json")
            rec = {}
            for metric in OLD_METRICS:
                cmp = compare(get_metric(m, metric), get_metric(p, metric))
                rec[metric] = cmp
                all_exact &= cmp["exact"]
                max_diff = max(max_diff, cmp["abs_diff"])
            per[str(s)] = rec
        out[f"{arm}_checkpoint_eval_vs_training_json"] = {
            "all_exact": all_exact, "max_abs_diff": max_diff, "per_seed": per,
        }

    save_json(Path(args.out), out)
    for key, val in out.items():
        if isinstance(val, dict) and "all_exact" in val:
            print(f"{key}: all_exact={val['all_exact']} max_abs_diff={val['max_abs_diff']:.3e}")
    print("base384 s0 clean_ext: observé", out["base384_old_bench_vs_controles"]["s0_clean_ext_observed"],
          "contrôle", out["base384_old_bench_vs_controles"]["s0_clean_ext_reference"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
