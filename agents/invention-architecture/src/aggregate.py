"""Agrégation appariée : bras - contrôle, même graine, mêmes lots, mêmes pas, même lr.

Delta = bpc(bras) - bpc(contrôle) ; négatif = le bras est meilleur.
SE = écart-type apparié (ddof=1) / sqrt(n) ; t ; p bilatéral Student df = n-1 ;
graines gagnantes = delta < 0.
"""
from __future__ import annotations

import argparse
import math
import statistics
from pathlib import Path

from common import AGENT_DIR, load_json, save_json

METRICS = ("wiki_ext", "wiki_large")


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


def aggregate(arm: str, seeds: list[int], mes_dir: Path) -> dict:
    ctrl, a = {}, {}
    for s in seeds:
        pc = mes_dir / f"ctrl_s{s}.json"
        pa = mes_dir / f"{arm}_s{s}.json"
        if not pc.exists() or not pa.exists():
            raise SystemExit(f"JSON manquant pour {arm} graine {s}: {pc.name} / {pa.name}")
        ctrl[s] = load_json(pc)["eval"]
        a[s] = load_json(pa)["eval"]
    res = {"arm": arm, "control": "ctrl", "seeds": seeds, "by_metric": {}}
    for m in METRICS:
        cb = [ctrl[s][m]["bpc"] for s in seeds]
        ab = [a[s][m]["bpc"] for s in seeds]
        deltas = [x - y for x, y in zip(ab, cb)]
        base_mean = sum(cb) / len(cb)
        arm_mean = sum(ab) / len(ab)
        res["by_metric"][m] = {
            "control_mean": base_mean, "arm_mean": arm_mean,
            "control_by_seed": {str(s): v for s, v in zip(seeds, cb)},
            "arm_by_seed": {str(s): v for s, v in zip(seeds, ab)},
            **paired(deltas, base_mean),
        }
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--mes-dir", default=str(AGENT_DIR / "mesures"))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",") if s.strip() != ""]
    res = aggregate(args.arm, seeds, Path(args.mes_dir))
    out = Path(args.out) if args.out else Path(args.mes_dir) / f"synthese_{args.arm}_vs_ctrl.json"
    save_json(out, res)
    print(f"=== {args.arm} - ctrl (n={len(seeds)}) ===")
    for m in METRICS:
        r = res["by_metric"][m]
        print(f"{m:10s} ctrl {r['control_mean']:.6f} bras {r['arm_mean']:.6f} "
              f"delta {r['mean_delta']:+.6f} SE {r['se']:.6f} "
              f"gagnantes {r['wins']}/{r['n']} t {r['t']:+.2f} p {r['p']:.4f} "
              f"rel {r['rel_pct']:+.3f}%")
        print("  deltas", [f"{d:+.6f}" for d in r["deltas"]])
    print(f"écrit: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
