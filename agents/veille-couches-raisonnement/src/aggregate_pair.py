"""Agrégat apparié générique : bras − contrôle, par graine (bpc, plus bas = mieux)."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
AGENT_DIR = HERE.parent
from aggregate_proto import resolve_sprint_root, student_p  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm-pattern", required=True, help="ex. proto_moe_s{seed}.json")
    ap.add_argument("--ctrl-pattern", required=True, help="ex. proto_attn_base384_s{seed}.json")
    ap.add_argument("--ctrl-dir", default=None,
                    help="répertoire du contrôle (défaut : sprint mesures ; 'same' = mesures du dossier)")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--out", required=True)
    ap.add_argument("--comparison", required=True)
    ap.add_argument("--protocol", default="")
    args = ap.parse_args()
    sprint_root = resolve_sprint_root()
    arm_dir = AGENT_DIR / "mesures"
    if args.ctrl_dir == "same":
        ctrl_dir = arm_dir
    elif args.ctrl_dir:
        ctrl_dir = Path(args.ctrl_dir)
    else:
        ctrl_dir = sprint_root / "mesures"
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    rows = []
    for s in seeds:
        af = arm_dir / args.arm_pattern.format(seed=s)
        cf = ctrl_dir / args.ctrl_pattern.format(seed=s)
        if not (af.exists() and cf.exists()):
            continue
        a = json.loads(af.read_text(encoding="utf-8"))
        c = json.loads(cf.read_text(encoding="utf-8"))
        get = lambda d, m: d["eval"][m]["bpc"] if m != "val_sub256" else d["val_sub256_bpc"]
        row = {"seed": s,
               "ctrl": {m: get(c, m) for m in ("clean_large", "clean_ext", "val_sub256")},
               "arm": {m: get(a, m) for m in ("clean_large", "clean_ext", "val_sub256")},
               "delta": {m: get(a, m) - get(c, m) for m in ("clean_large", "clean_ext", "val_sub256")},
               "params_total_arm": a["params"]["total"],
               "params_total_ctrl": c["params"]["total"]}
        rows.append(row)
    metrics = ["clean_large", "clean_ext", "val_sub256"]
    agg = {}
    for m in metrics:
        deltas = [r["delta"][m] for r in rows]
        n = len(deltas)
        mean = sum(deltas) / n if n else float("nan")
        sd = (sum((d - mean) ** 2 for d in deltas) / (n - 1)) ** 0.5 if n > 1 else float("nan")
        se = sd / math.sqrt(n) if n > 1 else float("nan")
        agg[m] = {
            "n": n, "delta_mean": mean, "sd": sd, "se": se,
            "wins": int(sum(1 for d in deltas if d < 0)),
            "t": (mean / se) if n > 1 and se > 0 else float("nan"),
            "p": student_p(mean, se, n - 1) if n > 1 else float("nan"),
            "ctrl_mean": sum(r["ctrl"][m] for r in rows) / n if n else float("nan"),
            "arm_mean": sum(r["arm"][m] for r in rows) / n if n else float("nan"),
        }
    summary = {"comparison": args.comparison, "protocol": args.protocol, "seeds": seeds,
               "rows": rows, "aggregate": agg,
               "caveat": "n=2 ou 3 graines, banc propre large de 116 phrases ; signal préliminaire, pas une preuve."}
    out = arm_dir / args.out
    out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"comparison": args.comparison, "seeds": [r["seed"] for r in rows],
                      "aggregate": agg}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
