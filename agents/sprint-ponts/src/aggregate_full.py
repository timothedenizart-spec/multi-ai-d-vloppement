"""Agrégat de la validation protocole complet v7 : variante sprint vs d_mlp384 v7 (graines appariées 0-2).

Références (checkpoints/protocole identiques, même branche) :
- mesures/arm_d_mlp384_s{seed}.json de agents/assemblage-v7 (val_full, val_sub256, test40, old large/ext)
- mesures/clean_eval/clean_eval_v7_d_mlp384_s{seed}.json de agents/assemblage-v7-propre (banc propre)
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
V7 = ROOT.parent / "assemblage-v7"
V7P = ROOT.parent / "assemblage-v7-propre"
SEEDS = (0, 1, 2)
METRICS = ("clean_ext", "clean_large", "old_ext", "old_large", "val_full", "val_sub256", "test40")
LABELS = {
    "clean_ext": "banc propre externe (critère)",
    "clean_large": "banc propre large",
    "old_ext": "ancien externe v6",
    "old_large": "ancien élargi v3",
    "val_full": "val_full",
    "val_sub256": "val_sub256",
    "test40": "test40 (e10)",
}


def _betacf(a, b, x):
    maxit, eps, fpmin = 200, 3e-14, 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, maxit + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _betainc(a, b, x):
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lbeta = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
    bt = math.exp(lbeta + a * math.log(x) + b * math.log(1.0 - x))
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def t_two_sided_p(t: float, df: int) -> float:
    return float(_betainc(df / 2.0, 0.5, df / (df + t * t)))


def paired_stats(deltas, seeds):
    a = np.asarray(deltas, dtype=np.float64)
    n = len(a)
    sd1 = float(a.std(ddof=1)) if n > 1 else 0.0
    se = sd1 / math.sqrt(n) if n > 1 else 0.0
    t = float(a.mean() / se) if se > 0 else None
    p = t_two_sided_p(t, n - 1) if t is not None else None
    return {"per_seed": [{"seed": s, "delta": float(d)} for s, d in zip(seeds, deltas)],
            "mean": float(a.mean()), "std": float(a.std()), "std_ddof1": sd1,
            "se": se, "n": n, "wins": int((a < 0).sum()), "t_stat": t,
            "p_value_two_sided": p}


def load_ref(seed: int) -> dict:
    v7 = json.loads((V7 / "mesures" / f"arm_d_mlp384_s{seed}.json").read_text(encoding="utf-8"))
    clean = json.loads((V7P / "mesures" / "clean_eval" /
                        f"clean_eval_v7_d_mlp384_s{seed}.json").read_text(encoding="utf-8"))
    f = v7["final"]
    return {
        "seed": seed,
        "clean_ext": clean["clean_test_ext"]["test_bpc"],
        "clean_large": clean["clean_test_large"]["test_bpc"],
        "old_ext": clean.get("old_test_ext", f) and (clean["old_test_ext"]["test_bpc"] if "old_test_ext" in clean else f["test_bpc_ext"]),
        "old_large": clean["old_test_large"]["test_bpc"] if "old_test_large" in clean else f["test_bpc_large"],
        "val_full": f["val_bpc_full"],
        "val_sub256": f["val_bpc_sub256"],
        "test40": f["test_bpc_e10"],
        "params": v7["params"]["total"],
    }


def load_var(arm: str, seed: int):
    p = ROOT / "mesures" / f"full_{arm}_s{seed}.json"
    if not p.exists():
        return None
    d = json.loads(p.read_text(encoding="utf-8"))
    f = d["final"]
    return {
        "seed": seed, "arm": arm, "params": d["params"]["total"], "mlp": d["params"]["mlp"],
        "clean_ext": f["clean_bpc_ext"], "clean_large": f["clean_bpc_large"],
        "old_ext": f["test_bpc_ext"], "old_large": f["test_bpc_large"],
        "val_full": f["val_bpc_full"], "val_sub256": f["val_bpc_sub256"],
        "test40": f["test_bpc_e10"], "gates": f.get("gates"),
        "seconds": d["totals"]["seconds"], "rss": d["totals"]["peak_rss_gib"],
    }


def main() -> int:
    refs = {s: load_ref(s) for s in SEEDS}
    res = {"protocol": "ordre B v7 complet : joint 600 puis gelé 800 ; contrôle d_mlp384 v7/v7-propre "
                       "(mêmes socles, mêmes graines 0-2, mêmes lots, mêmes pas, même lr)",
           "reference": refs, "arms": {}}
    for arm in ("dual_postnorm", "dual", "postnorm"):
        rows = [load_var(arm, s) for s in SEEDS]
        if any(r is None for r in rows):
            continue
        comp = {}
        for m in METRICS:
            ds = [r[m] - refs[r["seed"]][m] for r in rows]
            comp[m] = paired_stats(ds, [r["seed"] for r in rows])
        res["arms"][arm] = {
            "params": rows[0]["params"], "mlp_params": rows[0]["mlp"],
            "rows": rows, "means": {m: float(np.mean([r[m] for r in rows])) for m in METRICS},
            "ref_means": {m: float(np.mean([refs[s][m] for s in SEEDS])) for m in METRICS},
            "comparisons": comp,
            "max_seconds": max(r["seconds"] for r in rows),
            "max_rss": max(r["rss"] for r in rows),
        }
    out = ROOT / "mesures" / "resume_full.json"
    out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    for arm, a in res["arms"].items():
        print(f"=== {arm} (n=3) params {a['params']} ===")
        for m in METRICS:
            v = a["comparisons"][m]
            ts = "n/a" if v["t_stat"] is None else f"{v['t_stat']:.2f}"
            ps = "n/a" if v["p_value_two_sided"] is None else f"{v['p_value_two_sided']:.4f}"
            per = " ".join(f"s{p['seed']}:{p['delta']:+.6f}" for p in v["per_seed"])
            print(f"  {LABELS[m]:30s} var {a['means'][m]:.6f} | ref {a['ref_means'][m]:.6f} | "
                  f"delta {v['mean']:+.6f} | SE {v['se']:.6f} | {v['wins']}/{v['n']} | "
                  f"t={ts} p={ps} | {per}")
        print(f"  max_seconds {a['max_seconds']:.1f}s max_rss {a['max_rss']:.3f} GiB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
