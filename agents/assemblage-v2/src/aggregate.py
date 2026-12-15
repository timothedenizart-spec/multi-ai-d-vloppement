"""Agrège les mesures v2 : base / figé / conjoint (3 graines) et ablations."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from common import ROOT, load_json, save_json


def ms(xs):
    xs = [float(x) for x in xs if x is not None]
    if not xs:
        return {"mean": None, "std": None, "n": 0}
    return {"mean": float(np.mean(xs)), "std": float(np.std(xs)), "n": len(xs)}


def get_path(d: dict, path: str):
    cur = d
    for p in path.split("."):
        if cur is None:
            return None
        cur = cur.get(p) if isinstance(cur, dict) else None
    return cur


def main() -> int:
    seeds = [0, 1, 2]
    per = {}
    for s in seeds:
        p = ROOT / "mesures" / f"seed{s}.json"
        if not p.exists():
            print(f"manque {p}")
            return 1
        per[s] = load_json(p)
    stages = ["base", "frozen", "joint"]
    summary = {"seeds": seeds, "stages": {}, "comparisons": {}}
    fields = [
        ("val_bpc_sub256", "stages.{stage}.val_bpc_sub256"),
        ("val_bpc_full", "stages.{stage}.val_bpc_full"),
        ("test_bpc", "stages.{stage}.test_bpc"),
        ("selection_acc", "stages.{stage}.selection.selection_acc"),
        ("proximity25_acc", "stages.{stage}.selection.proximity25_acc"),
        ("oracle50_acc", "stages.{stage}.selection.oracle50_acc"),
        ("aux_task_acc", "stages.{stage}.selection.aux_task_acc"),
    ]
    for st in stages:
        entry = {}
        for name, tmpl in fields:
            path = tmpl.format(stage=st)
            entry[name] = ms(get_path(per[s], path) for s in seeds)
        summary["stages"][st] = entry
    base = summary["stages"]["base"]
    frozen = summary["stages"]["frozen"]
    joint = summary["stages"]["joint"]

    def delta(a, b, field):
        if a[field]["mean"] is None or b[field]["mean"] is None:
            return None
        d = b[field]["mean"] - a[field]["mean"]
        return {"bpc": d, "points": d * 100.0}

    summary["comparisons"] = {
        "frozen_minus_base_test_bpc": delta(base, frozen, "test_bpc"),
        "frozen_minus_base_val_full_bpc": delta(base, frozen, "val_bpc_full"),
        "joint_minus_base_test_bpc": delta(base, joint, "test_bpc"),
        "joint_minus_base_val_full_bpc": delta(base, joint, "val_bpc_full"),
        "joint_minus_frozen_test_bpc": delta(frozen, joint, "test_bpc"),
        "joint_minus_frozen_val_full_bpc": delta(frozen, joint, "val_bpc_full"),
        "frozen_minus_base_selection_pts": {
            "points": (frozen["selection_acc"]["mean"] - base["selection_acc"]["mean"]) * 100.0},
        "joint_minus_frozen_selection_pts": {
            "points": (joint["selection_acc"]["mean"] - frozen["selection_acc"]["mean"]) * 100.0},
    }
    params = {
        "base": per[0]["stages"]["base"].get("params"),
        "full": per[0]["params"],
        "calibration_batches_note": "32 lots B8 = 32768 signaux par graine",
    }

    ctrl_path = ROOT / "mesures" / "controle_socle.json"
    ctrl = load_json(ctrl_path) if ctrl_path.exists() else None
    if ctrl is not None:
        ca = ctrl["aggregate"]
        summary["controle_socle"] = ca
        for field, key in (("val_bpc_full", "val_bpc_full"), ("test_bpc", "test_bpc"),
                           ("val_bpc_sub256", "val_bpc_sub256")):
            dm = joint[field]["mean"] - ca[key]["mean"]
            summary["comparisons"][f"joint_minus_controle_{key}"] = {"bpc": dm, "points": dm * 100.0}
            dc = ca[key]["mean"] - base[field]["mean"]
            summary["comparisons"][f"controle_minus_base_{key}"] = {"bpc": dc, "points": dc * 100.0}
    # Deltas appariés par graine (base -> frozen -> joint)
    paired = {"frozen_minus_base_test": [], "joint_minus_base_test": [],
              "joint_minus_frozen_test": [], "joint_minus_base_val_full": [],
              "joint_minus_frozen_val_full": [], "frozen_minus_base_val_full": [],
              "joint_minus_base_sel_pts": [], "frozen_minus_base_sel_pts": []}
    for s in seeds:
        b, f, j = per[s]["stages"]["base"], per[s]["stages"]["frozen"], per[s]["stages"]["joint"]
        paired["frozen_minus_base_test"].append(f["test_bpc"] - b["test_bpc"])
        paired["joint_minus_base_test"].append(j["test_bpc"] - b["test_bpc"])
        paired["joint_minus_frozen_test"].append(j["test_bpc"] - f["test_bpc"])
        paired["frozen_minus_base_val_full"].append(f["val_bpc_full"] - b["val_bpc_full"])
        paired["joint_minus_base_val_full"].append(j["val_bpc_full"] - b["val_bpc_full"])
        paired["joint_minus_frozen_val_full"].append(j["val_bpc_full"] - f["val_bpc_full"])
        paired["frozen_minus_base_sel_pts"].append((f["selection"]["selection_acc"] - b["selection"]["selection_acc"]) * 100.0)
        paired["joint_minus_base_sel_pts"].append((j["selection"]["selection_acc"] - b["selection"]["selection_acc"]) * 100.0)
    summary["paired_deltas"] = {k: ms(v) for k, v in paired.items()}
    summary["params"] = params
    summary["static"] = per[0]["static"]
    summary["peak_rss_gib_max"] = max(
        float(per[s].get("totals", {}).get("peak_rss_gib_proc", 0.0)) for s in seeds
    )
    summary["seconds_total_sum"] = float(sum(
        float(per[s].get("totals", {}).get("seconds", 0.0)) for s in seeds
    ))

    abl_path = ROOT / "mesures" / "ablations.json"
    if abl_path.exists():
        abl = load_json(abl_path)
        summary["ablations"] = abl.get("aggregate")
        summary["ablations_peak_rss_gib"] = abl.get("peak_rss_gib")
    save_json(ROOT / "mesures" / "resume.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
