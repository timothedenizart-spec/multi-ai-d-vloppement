"""Agrege les evaluations du banc Wikipedia independant (delta apparies, SE, p)."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
AGENT = HERE.parent
MES = AGENT / "mesures"
SEEDS = [0, 1, 2, 3, 4, 5]
COMPARISONS = [("moe", "base384"), ("moe", "dense964"), ("mlp480", "base384")]
METRICS = ["wiki_ext", "wiki_large"]


def _betacf(a, b, x):
    maxit, eps, fpmin = 200, 3e-14, 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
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


def p_two_sided(t, df):
    return float(_betainc(df / 2.0, 0.5, df / (df + t * t)))


def load(arm, seed, metric):
    p = MES / f"wiki_bench_{arm}_s{seed}.json"
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))["eval"][metric]["bpc"]


def stats(deltas):
    a = np.asarray(deltas, dtype=np.float64)
    n = len(a)
    mean = float(a.mean())
    sd = float(a.std(ddof=1)) if n > 1 else 0.0
    se = sd / math.sqrt(n) if n > 1 else 0.0
    t = mean / se if se > 0 else 0.0
    p = p_two_sided(t, n - 1) if n > 1 and se > 0 else 1.0
    return {"n": n, "mean": mean, "sd": sd, "se": se, "t": t, "p": p,
            "wins": int((a < 0).sum()), "deltas": [float(x) for x in a]}


def main() -> int:
    out = {"seeds": SEEDS, "comparisons": {}}
    for arm_a, arm_b in COMPARISONS:
        comp = {}
        for metric in METRICS:
            ds, used = [], []
            for s in SEEDS:
                va, vb = load(arm_a, s, metric), load(arm_b, s, metric)
                if va is None or vb is None:
                    continue
                ds.append(va - vb)
                used.append(s)
            if not ds:
                continue
            st = stats(ds)
            st["seeds"] = used
            # moyennes des bras
            st["mean_a"] = float(np.mean([load(arm_a, s, metric) for s in used]))
            st["mean_b"] = float(np.mean([load(arm_b, s, metric) for s in used]))
            # stats directes des bras
            comp[metric] = st
        out["comparisons"][f"{arm_a}_minus_{arm_b}"] = comp
    # moyennes par bras
    arms = {}
    for arm in ("base384", "mlp480", "moe", "dense964"):
        for metric in METRICS:
            vals = [load(arm, s, metric) for s in SEEDS]
            vals = [v for v in vals if v is not None]
            if vals:
                arms.setdefault(arm, {})[metric] = {
                    "n": len(vals), "mean": float(np.mean(vals)),
                    "std": float(np.std(vals)),
                }
    out["arms"] = arms
    (MES / "wiki_bench_resume.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    for name, comp in out["comparisons"].items():
        print(name)
        for m in METRICS:
            if m not in comp:
                continue
            s = comp[m]
            print(f"  {m:10s} delta {s['mean']:+.6f} | SE {s['se']:.6f} | "
                  f"{s['wins']}/{s['n']} | t={s['t']:.2f} p={s['p']:.4f} | "
                  f"deltas {[round(x,6) for x in s['deltas']]}")
    print("moyennes par bras:")
    for arm, d in arms.items():
        print(" ", arm, {m: round(v["mean"], 6) for m, v in d.items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
