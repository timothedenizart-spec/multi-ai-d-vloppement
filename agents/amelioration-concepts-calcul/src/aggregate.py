"""Agrégat apparié par graine entre un bras et un contrôle (bpc, plus bas = mieux)."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def student_p(mean: float, se: float, df: int) -> float:
    if se <= 0 or df <= 0 or not math.isfinite(mean):
        return float("nan")
    t = abs(mean) / se
    try:
        from scipy import stats
        return float(2 * stats.t.sf(t, df))
    except Exception:
        return float(math.erfc(t / math.sqrt(2)))


def get_metric(d: dict, name: str) -> float:
    return float(d["eval"][name]["bpc"])


def paired_stats(arm_dir: Path, arm_pattern: str, ctrl_dir: Path, ctrl_pattern: str,
                 seeds: list[int], metrics: list[str], comparison: str,
                 protocol: str = "", caveat: str | None = None) -> dict:
    rows = []
    for s in seeds:
        af = arm_dir / arm_pattern.format(seed=s)
        cf = ctrl_dir / ctrl_pattern.format(seed=s)
        if not af.exists():
            raise SystemExit(f"fichier bras manquant: {af}")
        if not cf.exists():
            raise SystemExit(f"fichier contrôle manquant: {cf}")
        a = json.loads(af.read_text(encoding="utf-8"))
        c = json.loads(cf.read_text(encoding="utf-8"))
        row = {
            "seed": s,
            "ctrl": {m: get_metric(c, m) for m in metrics},
            "arm": {m: get_metric(a, m) for m in metrics},
            "delta": {m: get_metric(a, m) - get_metric(c, m) for m in metrics},
            "params_total_arm": a["params"]["total"],
            "params_total_ctrl": c["params"]["total"],
        }
        if "router" in a:
            row["router"] = {k: a["router"][k] for k in
                             ("dead_fraction", "load_entropy_norm", "aux_mean",
                              "load_min", "load_max") if k in a["router"]}
        if "gates" in a:
            row["gates"] = a["gates"]
        if "diagnostics" in a:
            row["diagnostics"] = a["diagnostics"]
        rows.append(row)
    agg = {}
    for m in metrics:
        deltas = [r["delta"][m] for r in rows]
        n = len(deltas)
        mean = sum(deltas) / n
        sd = (sum((d - mean) ** 2 for d in deltas) / (n - 1)) ** 0.5 if n > 1 else float("nan")
        se = sd / math.sqrt(n) if n > 1 else float("nan")
        agg[m] = {
            "n": n, "delta_mean": mean, "sd": sd, "se": se,
            "wins": int(sum(1 for d in deltas if d < 0)),
            "losses": int(sum(1 for d in deltas if d >= 0)),
            "t": (mean / se) if n > 1 and se > 0 else float("nan"),
            "p": student_p(mean, se, n - 1) if n > 1 else float("nan"),
            "ctrl_mean": sum(r["ctrl"][m] for r in rows) / n,
            "arm_mean": sum(r["arm"][m] for r in rows) / n,
        }
    return {
        "comparison": comparison,
        "protocol": protocol,
        "seeds": seeds,
        "rows": rows,
        "aggregate": agg,
        "caveat": caveat or "runs 400 pas gelés, un seul lr ; signal préliminaire, pas une preuve.",
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm-dir", required=True)
    ap.add_argument("--arm-pattern", required=True)
    ap.add_argument("--ctrl-dir", required=True)
    ap.add_argument("--ctrl-pattern", required=True)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--out", required=True)
    ap.add_argument("--comparison", required=True)
    ap.add_argument("--protocol", default="")
    ap.add_argument("--metrics", default="wiki_ext,wiki_large")
    ap.add_argument("--caveat", default=None)
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    metrics = [m.strip() for m in args.metrics.split(",") if m.strip()]
    summary = paired_stats(Path(args.arm_dir), args.arm_pattern, Path(args.ctrl_dir),
                           args.ctrl_pattern, seeds, metrics, args.comparison,
                           args.protocol, args.caveat)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"comparison": args.comparison, "seeds": seeds,
                      "aggregate": summary["aggregate"]}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
