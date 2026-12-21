"""Agrégat apparié du prototype d'attention causale contre le contrôle base384.

Contrôle : sprint-ponts/agents/sprint-ponts/mesures/arm_base384_s{0,1,2}.json
          (mêmes socles base_s{seed}.pt, mêmes lots 2801..3200, 400 pas, lr 3e-3,
           même évaluation clean_large / clean_ext / val_sub256).
Bras     : mesures/proto_attn_attn_s{seed}.json
Delta    = attn − base384 (bpc, plus bas = mieux ; négatif = attn meilleur).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
AGENT_DIR = HERE.parent


def resolve_sprint_root() -> Path:
    for base in HERE.parents:
        cand = base / "sprint-ponts" / "agents" / "sprint-ponts"
        if (cand / "mesures").exists():
            return cand.resolve()
    raise SystemExit("sprint-ponts introuvable")


def student_p(delta_mean: float, se: float, df: int) -> float:
    """p bilatéral Student à df degrés de liberté (sans scipy)."""
    if se <= 0 or df <= 0:
        return float("nan")
    t = abs(delta_mean) / se
    try:
        from scipy import stats
        return float(2 * stats.t.sf(t, df))
    except Exception:
        # approximation normale si scipy absent
        return float(math.erfc(t / math.sqrt(2)))


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="attn")
    args = ap.parse_args()
    variant = args.variant
    sprint_root = resolve_sprint_root()
    ctrl_dir = sprint_root / "mesures"
    arm_dir = AGENT_DIR / "mesures"
    def arm_file(s: int) -> Path | None:
        # noms historiques puis noms renommés avec le nombre de pas (MàJ 2)
        for name in (f"proto_attn_{variant}_s{s}.json",
                     f"proto_attn400_{variant}_s{s}.json",
                     f"proto_base384_500_s{s}.json"):
            p = arm_dir / name
            if p.exists():
                return p
        return None

    seeds = [s for s in (0, 1, 2) if arm_file(s) is not None]
    rows = []
    for s in seeds:
        c = json.loads((ctrl_dir / f"arm_base384_s{s}.json").read_text(encoding="utf-8"))
        a = json.loads(arm_file(s).read_text(encoding="utf-8"))
        rows.append({
            "seed": s,
            "ctrl": {"clean_large": c["eval"]["clean_large"]["bpc"],
                     "clean_ext": c["eval"]["clean_ext"]["bpc"],
                     "val_sub256": c["val_sub256_bpc"]},
            "attn": {"clean_large": a["eval"]["clean_large"]["bpc"],
                     "clean_ext": a["eval"]["clean_ext"]["bpc"],
                     "val_sub256": a["val_sub256_bpc"]},
            "delta": {"clean_large": a["eval"]["clean_large"]["bpc"] - c["eval"]["clean_large"]["bpc"],
                      "clean_ext": a["eval"]["clean_ext"]["bpc"] - c["eval"]["clean_ext"]["bpc"],
                      "val_sub256": a["val_sub256_bpc"] - c["val_sub256_bpc"]},
            "params_total_attn": a["params"]["total"],
            "params_attn_module": a["params"].get("attn", 0),
            "train_seconds_attn": a["train_seconds"],
            "train_seconds_ctrl": c["train_seconds"],
        })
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
            "ctrl_mean": sum(r["ctrl"][m] for r in rows) / n,
            "attn_mean": sum(r["attn"][m] for r in rows) / n,
        }
    summary = {
        "comparison": f"proto_attn_{variant} − base384 (DenseBridgeMLP 384 seul)",
        "protocol": "socle gelé base_s{seed}.pt, 400 pas, lots 2801..3200, batch 8, seq 128, "
                    "lr 3e-3, AdamW wd 0.01, clip 1.0, 1 thread, bancs propres",
        "seeds": seeds,
        "rows": rows,
        "aggregate": agg,
        "caveat": "n=2 ou 3 graines, un seul banc propre large de 116 phrases ; "
                  "signal préliminaire, pas une preuve.",
    }
    out = arm_dir / f"synthese_proto_{variant}.json"
    out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
