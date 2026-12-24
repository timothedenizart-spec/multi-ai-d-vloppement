"""Agrégation appariée du protocole complet v7 : bras - contrôle, par graine.

Lit les JSON du bras dans mesures/v7full_{label}_s{seed}.json et le contrôle apparié
dans confirmation-v7/mesures/v7_ls005_s{seed}.json (mêmes socles, mêmes lots, mêmes pas,
même lr, même lissage 0,05, même évaluation non lissée).
Delta = bpc(bras) - bpc(contrôle) ; négatif = meilleur.
SE appariée (ddof=1)/sqrt(n) ; t ; p bilatéral Student df = n-1 ; gagnantes = delta < 0.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

from common import AGENT_DIR, load_json, save_json

METRICS = ("wiki_ext", "wiki_large")
DEFAULT_CTRL_DIR = AGENT_DIR.parents[1] / "confirmation-v7" / "mesures"


def paired(deltas: list[float], base_mean: float) -> dict:
    from scipy import stats
    n = len(deltas)
    mean = sum(deltas) / n
    sd = statistics.stdev(deltas) if n > 1 else 0.0
    se = sd / math.sqrt(n) if n > 1 else 0.0
    if se == 0.0:
        t = float("inf") if mean != 0 else 0.0
        p = 0.0 if mean != 0 else 1.0
    else:
        t = mean / se
        p = float(2.0 * stats.t.sf(abs(t), df=n - 1))
    return {
        "n": n, "mean_delta": mean, "se": se, "t": t, "p": p,
        "wins": sum(1 for d in deltas if d < 0), "deltas": deltas,
        "rel_pct": 100.0 * mean / base_mean if base_mean else float("nan"),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="anti")
    ap.add_argument("--seeds", default="0,1,2,3,4,5")
    ap.add_argument("--mes-dir", default=str(AGENT_DIR / "mesures"))
    ap.add_argument("--ctrl-dir", default=str(DEFAULT_CTRL_DIR))
    ap.add_argument("--arm-pattern", default=None,
                    help="défaut: v7full_{label}_s{seed}.json")
    ap.add_argument("--ctrl-pattern", default="v7_ls005_s{seed}.json")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",") if s.strip() != ""]
    arm_pat = args.arm_pattern or f"v7full_{args.label}_s{{seed}}.json"
    mes_dir = Path(args.mes_dir)
    ctrl_dir = Path(args.ctrl_dir)
    arm, ctrl = {}, {}
    times = []
    for s in seeds:
        pa = mes_dir / arm_pat.format(seed=s)
        pc = ctrl_dir / args.ctrl_pattern.format(seed=s)
        if not pa.exists():
            raise SystemExit(f"JSON bras manquant: {pa}")
        if not pc.exists():
            raise SystemExit(f"JSON contrôle manquant: {pc}")
        da, dc = load_json(pa), load_json(pc)
        arm[s] = da
        ctrl[s] = dc
        tr_a = sum(v["train_seconds"] for v in da.get("stages", {}).values()) \
            if isinstance(da.get("stages"), dict) else None
        tr_c = sum(v["train_seconds"] for v in dc.get("stages", {}).values()) \
            if isinstance(dc.get("stages"), dict) and all(
                isinstance(v, dict) and "train_seconds" in v for v in dc["stages"].values()) else None
        times.append({
            "seed": s,
            "arm_train_seconds": tr_a,
            "arm_seconds_per_step_joint": da.get("stages", {}).get("joint", {}).get("seconds_per_step"),
            "arm_seconds_per_step_frozen": da.get("stages", {}).get("frozen", {}).get("seconds_per_step"),
            "arm_eval_seconds": da.get("eval_seconds"),
            "arm_peak_rss_gib": da.get("totals", {}).get("peak_rss_gib"),
            "ctrl_train_seconds": tr_c,
            "ctrl_total_seconds": dc.get("totals", {}).get("seconds") or dc.get("train_seconds"),
            "ctrl_peak_rss_gib": dc.get("totals", {}).get("peak_rss_gib"),
        })
    res = {
        "label": args.label, "seeds": seeds,
        "arm_params": arm[seeds[0]].get("params"),
        "ctrl_params": ctrl[seeds[0]].get("params"),
        "arm_macs": arm[seeds[0]].get("macs_per_token"),
        "ctrl_macs": ctrl[seeds[0]].get("macs_per_token"),
        "arm_hyper": arm[seeds[0]].get("hyper"),
        "times": times,
        "by_metric": {},
    }
    for m in METRICS:
        cbm = [ctrl[s]["eval"][m]["bpc"] for s in seeds]
        abm = [arm[s]["eval"][m]["bpc"] for s in seeds]
        deltas = [a - c for a, c in zip(abm, cbm)]
        base_mean = sum(cbm) / len(cbm)
        arm_mean = sum(abm) / len(abm)
        res["by_metric"][m] = {
            "control_mean": base_mean, "arm_mean": arm_mean,
            "control_by_seed": {str(s): v for s, v in zip(seeds, cbm)},
            "arm_by_seed": {str(s): v for s, v in zip(seeds, abm)},
            **paired(deltas, base_mean),
        }
    out = Path(args.out) if args.out else \
        mes_dir / f"synthese_v7full_{args.label}_vs_ctrl.json"
    save_json(out, res)
    print(f"=== {args.label} - ctrl ls005 (protocole complet v7, n={len(seeds)}) ===")
    print("params bras", res["arm_params"], "ctrl", res["ctrl_params"])
    print("macs bras", res["arm_macs"], "ctrl", res["ctrl_macs"])
    for m in METRICS:
        r = res["by_metric"][m]
        print(f"{m:10s} ctrl {r['control_mean']:.6f} bras {r['arm_mean']:.6f} "
              f"delta {r['mean_delta']:+.6f} SE {r['se']:.6f} "
              f"gagnantes {r['wins']}/{r['n']} t {r['t']:+.2f} p {r['p']:.4g} "
              f"rel {r['rel_pct']:+.3f}%")
        print("  deltas", [f"{d:+.6f}" for d in r["deltas"]])
    print("temps:", json.dumps(times, ensure_ascii=False))
    print(f"écrit: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
