"""Agrégats v3 : 5 graines, 2 ordres, contrôle, ablations et référence v2."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from common import ROOT, save_json, load_json


def ms(vals):
    vals = [float(v) for v in vals if v is not None]
    if not vals:
        return None
    return {"mean": float(np.mean(vals)), "std": float(np.std(vals)), "n": len(vals)}


V2_REF = {
    "source": "agents/assemblage-v2/mesures/resume.json (3 graines, sélection = y%10)",
    "base": {"val_bpc_full": 1.9704238770604707, "test_bpc": 2.1853448958363497, "selection_acc": 0.11271158854166667},
    "frozen": {"val_bpc_full": 1.9562628216305649, "test_bpc": 2.176206083716495, "selection_acc": 0.17431640625},
    "joint": {"val_bpc_full": 1.9224733704738934, "test_bpc": 2.156033515845014, "selection_acc": 0.18017578125},
    "controle": {"val_bpc_full": 1.9232485362901006, "test_bpc": 2.157507356488185},
}


def main() -> int:
    seeds = [0, 1, 2, 3, 4]
    per = []
    for s in seeds:
        p = ROOT / "mesures" / f"v3_seed{s}.json"
        if not p.exists():
            print(f"[aggregate_v3] missing {p}")
            continue
        per.append(load_json(p))
    stages = {}
    field_map = {
        "val_sub": "val_bpc_sub256", "val_full": "val_bpc_full",
        "test40": "test_bpc_e10", "test_large": "test_bpc_large",
    }
    def add_stage(name, getter):
        d = {}
        for key, f in field_map.items():
            vals = []
            for m in per:
                x = getter(m)
                if x is not None:
                    vals.append(x.get(f))
            d[key] = ms(vals)
        for sk in ("selection_acc", "key_task_acc", "route_task_acc", "proximity25_acc", "oracle50_acc"):
            vals = []
            for m in per:
                x = getter(m)
                if x is not None and x.get("selection"):
                    vals.append(x["selection"].get(sk))
            d[sk] = ms(vals)
        stages[name] = d
    add_stage("base", lambda m: m["base"])
    for order, st in (("A", ("frozen", "joint")), ("B", ("joint", "frozen"))):
        for phase in st:
            add_stage(f"{order}_{phase}", lambda m, o=order, p=phase: m["orders"].get(o, {}).get(f"{o}_{p}"))
    cpath = ROOT / "mesures" / "controle_v3.json"
    ctrl = load_json(cpath) if cpath.exists() else None
    comparisons = {}
    if ctrl:
        ca = ctrl["aggregate"]
        stages["controle"] = {
            "val_sub": {"mean": ca["val_bpc_sub256"]["mean"], "std": ca["val_bpc_sub256"]["std"], "n": len(ctrl["per_seed"])},
            "val_full": {"mean": ca["val_bpc_full"]["mean"], "std": ca["val_bpc_full"]["std"], "n": len(ctrl["per_seed"])},
            "test40": {"mean": ca["test_bpc_e10"]["mean"], "std": ca["test_bpc_e10"]["std"], "n": len(ctrl["per_seed"])},
            "test_large": {"mean": ca["test_bpc_large"]["mean"], "std": ca["test_bpc_large"]["std"], "n": len(ctrl["per_seed"])},
        }
        ref = stages["base"]
        for key, f in field_map.items():
            for name in list(stages):
                if stages[name].get(key) is None:
                    continue
                if name in ("base", "controle"):
                    continue
                d = stages[name][key]["mean"] - ref[key]["mean"]
                comparisons[f"{name}_minus_base_{key}"] = {"bpc": d, "points": d * 100.0}
            for name in ("A_frozen", "A_joint", "B_joint", "B_frozen"):
                if stages[name].get(key) is None:
                    continue
                d = stages[name][key]["mean"] - stages["controle"][key]["mean"]
                comparisons[f"{name}_minus_controle_{key}"] = {"bpc": d, "points": d * 100.0}
            d = stages["controle"][key]["mean"] - ref[key]["mean"]
            comparisons[f"controle_minus_base_{key}"] = {"bpc": d, "points": d * 100.0}
        # deltas appariés par graine (même seed)
        ctrl_by = {d["seed"]: d for d in ctrl["per_seed"]}
        paired = {}
        for key, f in field_map.items():
            for name, getter in (
                ("A_frozen", lambda m: m["orders"]["A"]["A_frozen"]),
                ("A_joint", lambda m: m["orders"]["A"]["A_joint"]),
                ("B_joint", lambda m: m["orders"]["B"]["B_joint"]),
                ("B_frozen", lambda m: m["orders"]["B"]["B_frozen"]),
            ):
                arr = []
                for m in per:
                    s = m["seed"]
                    if s in ctrl_by:
                        arr.append(getter(m)[f] - ctrl_by[s][f])
                paired[f"{name}_minus_controle_{key}"] = ms(arr)
            arr = []
            for m in per:
                arr.append(m["orders"]["A"]["A_joint"][f] - m["orders"]["B"]["B_frozen"].get(f, float("nan")))
            paired[f"A_joint_minus_B_frozen_{key}"] = ms(arr)
            arr = []
            for m in per:
                arr.append(m["orders"]["A"]["A_joint"][f] - m["base"][f])
            paired[f"A_joint_minus_base_{key}"] = ms(arr)
            arr = []
            for m in per:
                arr.append(m["orders"]["B"]["B_frozen"][f] - m["base"][f])
            paired[f"B_frozen_minus_base_{key}"] = ms(arr)
        comparisons["paired"] = paired
    # courbes val_full toutes les 100 pas : moyenne ± écart-type par phase
    curves = {}
    for name, getter in (("A_frozen", lambda m: m["orders"]["A"]["A_frozen"]),
                         ("A_joint", lambda m: m["orders"]["A"]["A_joint"]),
                         ("B_joint", lambda m: m["orders"]["B"]["B_joint"]),
                         ("B_frozen", lambda m: m["orders"]["B"]["B_frozen"])):
        points = {}
        for m in per:
            for e in getter(m).get("val_full_curve", []):
                points.setdefault(e["step"], []).append(e["val_bpc_full"])
        curves[name] = {str(k): ms(v) for k, v in sorted(points.items())}
    params = per[0]["params"] if per else None
    summary = {
        "n_seeds": len(per), "seeds": [m["seed"] for m in per],
        "target_task": "décile de fréquence du jeton cible (pas y%10)",
        "params": params, "stage_means": stages, "comparisons": comparisons,
        "val_full_curves": curves, "v2_reference": V2_REF,
        "peak_rss_gib": max(m["totals"]["peak_rss_gib"] for m in per) if per else None,
        "total_seconds_sum": sum(m["totals"]["seconds"] for m in per),
    }
    apath = ROOT / "mesures" / "ablations_v3.json"
    if apath.exists():
        summary["ablations"] = load_json(apath)["aggregate"]
    save_json(ROOT / "mesures" / "resume_v3.json", summary)
    print(json.dumps({"stages": {k: {kk: (round(vv["mean"], 6) if vv else None) for kk, vv in v.items() if kk in ("val_full", "test40", "test_large", "selection_acc")} for k, v in stages.items()}, "comparisons_test40": {k: round(v["points"], 3) for k, v in comparisons.items() if isinstance(v, dict) and "points" in v and "test40" in k}}, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
