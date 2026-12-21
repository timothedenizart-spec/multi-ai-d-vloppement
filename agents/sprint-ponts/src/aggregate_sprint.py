"""Agrégats du sprint ponts : comparaisons appariées de chaque variante contre base384 (mêmes graines)."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ARMS = ("base384", "dynamic_gate", "postnorm", "silu", "dual", "dual_postnorm", "mlp480")
SEEDS = (0, 1, 2, 3, 4, 5)
METRICS = ("clean_ext", "clean_large", "old_ext", "old_large", "val_sub256")
LABELS = {
    "clean_ext": "banc propre externe (critère)",
    "clean_large": "banc propre large",
    "old_ext": "ancien banc externe v6",
    "old_large": "ancien banc élargi v3",
    "val_sub256": "val_sub256",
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
    x = df / (df + t * t)
    return float(_betainc(df / 2.0, 0.5, x))


def get_metric(row: dict, key: str) -> float:
    if key == "val_sub256":
        return row["val_sub256_bpc"]
    return row["eval"][key]["bpc"]


def paired_stats(deltas, seeds):
    a = np.asarray(deltas, dtype=np.float64)
    n = len(a)
    sd1 = float(a.std(ddof=1)) if n > 1 else 0.0
    se = sd1 / math.sqrt(n) if n > 1 else 0.0
    t = float(a.mean() / se) if se > 0 else None
    p = t_two_sided_p(t, n - 1) if t is not None else None
    return {
        "per_seed": [{"seed": s, "delta": float(d)} for s, d in zip(seeds, deltas)],
        "mean": float(a.mean()), "std": float(a.std()),
        "std_ddof1": sd1, "se": se, "n": n, "wins": int((a < 0).sum()),
        "t_stat": t, "p_value_two_sided": p,
    }


def load_arm(arm: str, seed: int):
    p = ROOT / "mesures" / f"arm_{arm}_s{seed}.json"
    if not p.exists():
        return None
    d = json.loads(p.read_text(encoding="utf-8"))
    if d.get("protocol", {}).get("steps") != 400:
        return None
    return d


def mean_std(vals):
    a = np.asarray(vals, dtype=np.float64)
    return {"mean": float(a.mean()), "std": float(a.std()),
            "std_ddof1": float(a.std(ddof=1)) if len(a) > 1 else 0.0, "n": int(len(a))}


def main() -> int:
    rows = {}
    for arm in ARMS:
        for s in SEEDS:
            r = load_arm(arm, s)
            if r is not None:
                rows[(arm, s)] = r
    res = {
        "protocol": {
            "base": "base_s0..5.pt (socles 2800 pas ; 3 graines pour dynamic_gate/silu, 6 pour base384/postnorm/dual)",
            "phase": "400 pas ponts seuls, socle figé, lots 2801..3200, lr 3e-3, AdamW wd 0.01, clip 1.0",
            "seeds": list(SEEDS), "threads": 1,
            "stats": "delta = variante - base384, apparié par graine ; SE = ecart-type(ddof=1)/sqrt(n) ; "
                     "t = moyenne/SE ; p bilatéral Student df=n-1 ; gagnante = delta < 0",
            "criterion": "banc propre externe (232 phrases, 10 818 jetons, sha256 c56cb312...)",
        },
        "arms": {},         "comparisons": {}, "additivity": {},
    }
    for arm in ARMS:
        arm_rows = [rows[(arm, s)] for s in SEEDS if (arm, s) in rows]
        if not arm_rows:
            continue
        res["arms"][arm] = {
            "n": len(arm_rows), "params": arm_rows[0]["params"],
            "metrics": {m: mean_std([get_metric(r, m) for r in arm_rows]) for m in METRICS},
            "train_seconds": mean_std([r["train_seconds"] for r in arm_rows]),
            "eval_seconds": mean_std([r["eval_seconds"] for r in arm_rows]),
            "total_seconds": mean_std([r["totals"]["seconds"] for r in arm_rows]),
            "peak_rss_gib": mean_std([r["totals"]["peak_rss_gib"] for r in arm_rows]),
            "gates_last_seed": arm_rows[-1].get("gates"),
            "per_seed": {str(s): {m: get_metric(rows[(arm, s)], m) for m in METRICS}
                         for s in SEEDS if (arm, s) in rows},
        }
    for arm in ARMS:
        if arm == "base384":
            continue
        comp = {}
        for m in METRICS:
            ds, ss = [], []
            for s in SEEDS:
                if (arm, s) in rows and ("base384", s) in rows:
                    ds.append(get_metric(rows[(arm, s)], m) - get_metric(rows[("base384", s)], m))
                    ss.append(s)
            if ds:
                comp[m] = paired_stats(ds, ss)
        res["comparisons"][f"{arm}_minus_base384"] = comp
    # Additivite dual_postnorm : delta(combo) - (delta(dual) + delta(postnorm))
    add = {}
    for m in METRICS:
        terms = {}
        ok = True
        for s in SEEDS:
            if not all((a, s) in rows for a in ("dual_postnorm", "dual", "postnorm", "base384")):
                ok = False
                break
            d_combo = get_metric(rows[("dual_postnorm", s)], m) - get_metric(rows[("base384", s)], m)
            d_dual = get_metric(rows[("dual", s)], m) - get_metric(rows[("base384", s)], m)
            d_post = get_metric(rows[("postnorm", s)], m) - get_metric(rows[("base384", s)], m)
            terms[s] = {"combo": d_combo, "dual": d_dual, "postnorm": d_post,
                        "interaction": d_combo - (d_dual + d_post)}
        if ok:
            seeds_ok = [s for s in SEEDS if s in terms]
            add[m] = {
                "per_seed": [{"seed": s, **terms[s]} for s in seeds_ok],
                "expected_sum": float(np.mean([terms[s]["dual"] + terms[s]["postnorm"] for s in seeds_ok])),
                "observed_combo": float(np.mean([terms[s]["combo"] for s in seeds_ok])),
                "interaction": paired_stats([terms[s]["interaction"] for s in seeds_ok], seeds_ok),
            }
    res["additivity"] = add
    # Comparaison directe capacite vs double pont : dual - mlp480
    if any(("mlp480", s) in rows for s in SEEDS):
        comp = {}
        for m in METRICS:
            ds, ss = [], []
            for s in SEEDS:
                if ("dual", s) in rows and ("mlp480", s) in rows:
                    ds.append(get_metric(rows[("dual", s)], m) - get_metric(rows[("mlp480", s)], m))
                    ss.append(s)
            if ds:
                comp[m] = paired_stats(ds, ss)
        res["comparisons"]["dual_minus_mlp480"] = comp
    if any(("mlp480", s) in rows for s in SEEDS):
        comp = {}
        for m in METRICS:
            ds, ss = [], []
            for s in SEEDS:
                if ("mlp480", s) in rows and ("base384", s) in rows:
                    ds.append(get_metric(rows[("mlp480", s)], m) - get_metric(rows[("base384", s)], m))
                    ss.append(s)
            if ds:
                comp[m] = paired_stats(ds, ss)
        res["comparisons"]["mlp480_minus_base384"] = comp
    out = ROOT / "mesures" / "resume_sprint.json"
    out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")

    print("=== MOYENNES (3 graines, bpc, plus bas = mieux) ===")
    for arm in ARMS:
        if arm not in res["arms"]:
            continue
        a = res["arms"][arm]
        def f(m):
            return f"{a['metrics'][m]['mean']:.6f} ± {a['metrics'][m]['std']:.6f}"
        print(f"{arm:13s} n={a['n']} params {a['params']['total']} ({a['params']['mlp']} pont) | "
              f"propre_ext {f('clean_ext')} | propre_large {f('clean_large')} | "
              f"old_ext {f('old_ext')} | old_large {f('old_large')} | val_sub {f('val_sub256')} | "
              f"train {a['train_seconds']['mean']:.1f}s total {a['total_seconds']['mean']:.1f}s")
    print("\n=== ECARTS APPARIES vs base384 ===")
    for name, comp in res["comparisons"].items():
        print(f"{name}:")
        for m in METRICS:
            v = comp.get(m)
            if not v:
                continue
            ts = "n/a" if v["t_stat"] is None else f"{v['t_stat']:.2f}"
            ps = "n/a" if v["p_value_two_sided"] is None else f"{v['p_value_two_sided']:.4f}"
            per = " ".join(f"s{p['seed']}:{p['delta']:+.6f}" for p in v["per_seed"])
            print(f"  {LABELS[m]:30s} {v['mean']:+.6f} | SE {v['se']:.6f} | {v['wins']}/{v['n']} | "
                  f"t={ts} p={ps} | {per}")
    if res.get("additivity"):
        print("\n=== ADDITIVITE dual_postnorm (observe - attendu = interaction) ===")
        for m in METRICS:
            a = res["additivity"].get(m)
            if not a:
                continue
            it = a["interaction"]
            ps = "n/a" if it["p_value_two_sided"] is None else f"{it['p_value_two_sided']:.4f}"
            print(f"  {LABELS[m]:30s} attendu {a['expected_sum']:+.6f} | observe {a['observed_combo']:+.6f} | "
                  f"interaction {it['mean']:+.6f} (SE {it['se']:.6f}, {it['wins']}/{it['n']}, p={ps})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
