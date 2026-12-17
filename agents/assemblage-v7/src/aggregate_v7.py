"""Agrégats v7 : d_mlp384 vs ctrl (10 graines), factoriel clé x CE_key, gel prolongé 800->4000, largeur 512."""
from __future__ import annotations

import json
import math

import numpy as np

from common import ROOT, save_json

KEYS = ("test_bpc_large", "test_bpc_e10", "val_bpc_full", "val_bpc_sub256", "test_bpc_ext")
KEY_LABELS = {
    "test_bpc_large": "test élargi",
    "test_bpc_e10": "test40",
    "val_bpc_full": "val_full",
    "val_bpc_sub256": "val_sub256",
    "test_bpc_ext": "test externe",
}


def mean_std(vals):
    a = np.asarray(vals, dtype=np.float64)
    return {
        "mean": float(a.mean()), "std": float(a.std()),
        "std_ddof1": float(a.std(ddof=1)) if len(a) > 1 else 0.0,
        "n": int(len(a)),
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


def paired_stats(x_rows, y_rows, key):
    xs = [r for r in x_rows if r.get(key) is not None]
    ys = [r for r in y_rows if r.get(key) is not None]
    if len(xs) != len(ys) or not xs:
        return None
    deltas = [x[key] - y[key] for x, y in zip(xs, ys)]
    a = np.asarray(deltas, dtype=np.float64)
    n = len(a)
    sd1 = float(a.std(ddof=1)) if n > 1 else 0.0
    se = sd1 / math.sqrt(n) if n > 1 else 0.0
    t = float(a.mean() / se) if se > 0 else None
    p = t_two_sided_p(t, n - 1) if t is not None else None
    return {
        "per_seed": [{"seed": x["seed"], "delta": d} for x, d in zip(xs, deltas)],
        "mean": float(a.mean()), "std": float(a.std()), "std_ddof1": sd1,
        "se": se, "n": n, "wins": int((a < 0).sum()),
        "t_stat": t, "p_value_two_sided": p,
        "min": float(a.min()), "max": float(a.max()),
    }


def paired_delta_lists(deltas, seeds):
    a = np.asarray(deltas, dtype=np.float64)
    n = len(a)
    sd1 = float(a.std(ddof=1)) if n > 1 else 0.0
    se = sd1 / math.sqrt(n) if n > 1 else 0.0
    t = float(a.mean() / se) if se > 0 else None
    p = t_two_sided_p(t, n - 1) if t is not None else None
    return {
        "per_seed": [{"seed": s, "delta": d} for s, d in zip(seeds, deltas)],
        "mean": float(a.mean()), "std": float(a.std()), "std_ddof1": sd1,
        "se": se, "n": n, "wins": int((a < 0).sum()),
        "t_stat": t, "p_value_two_sided": p,
        "min": float(a.min()), "max": float(a.max()),
    }


def load_arm(arm, seed):
    p = ROOT / "mesures" / f"arm_{arm}_s{seed}.json"
    if not p.exists():
        return None
    d = json.load(open(p, encoding="utf-8"))
    f = d["final"]
    return {
        "arm": arm, "seed": seed,
        "val_bpc_full": f["val_bpc_full"], "val_bpc_sub256": f["val_bpc_sub256"],
        "test_bpc_e10": f["test_bpc_e10"], "test_bpc_large": f["test_bpc_large"],
        "test_bpc_ext": f["test_bpc_ext"],
        "test_large_tokens": f.get("test_large_tokens"),
        "test_ext_tokens": f.get("test_ext_tokens"),
        "params": d["params"], "peak_rss_gib": d["totals"]["peak_rss_gib"],
        "seconds": d["totals"]["seconds"], "val_curve": d.get("val_curve", {}),
        "gates": f.get("gates"), "loss": d.get("loss"),
    }


def summary_rows(rows):
    out = {}
    for k in KEYS:
        vals = [r[k] for r in rows if r.get(k) is not None]
        if vals:
            out[k] = mean_std(vals)
    if rows:
        out["params"] = rows[0]["params"]
        out["params_total"] = int(rows[0]["params"].get("total", 0))
        out["peak_rss_gib"] = mean_std([r["peak_rss_gib"] for r in rows])
        secs = [r["seconds"] for r in rows if r.get("seconds") is not None]
        if secs:
            out["seconds"] = mean_std(secs)
        out["n"] = len(rows)
    return out


def fmt_delta(v):
    if not v:
        return "n/a"
    ps = "n/a" if v["p_value_two_sided"] is None else f"{v['p_value_two_sided']:.4f}"
    ts = "n/a" if v["t_stat"] is None else f"{v['t_stat']:.2f}"
    return (f"{v['mean']:+.6f} | SE {v['se']:.6f} | {v['wins']}/{v['n']} | "
            f"t={ts} p={ps}")


def main():
    res = {"notes": {}, "task1": {}, "task2": {}, "task3": {}, "task4": {}}
    res["notes"] = {
        "protocol": "ordre B : conjoint 600 (batchs 3601..4200, lr socle 1.5e-3, ponts 3e-3) "
                    "puis gelé 800 (batchs 2801..3600, socle figé, lr ponts 3e-3)",
        "control": "ctrl = socle seul, 600 pas (batchs 3601..4200, lr 1.5e-3, CE_LM) ; même "
                   "budget de pas du socle (600), mêmes graines, mêmes lots et même lr que "
                   "le volet conjoint de chaque bras",
        "socles": "base_s0..9 entraînés 2800 pas par src/base_train.py (même code que v5/v6)",
        "selection_metric": "test élargi v3 (275 phrases, 24 827 tokens), plus bas = mieux",
        "stats": "delta = X - Y ; std ddof=0 ; SE = std(ddof=1)/sqrt(n) ; t = moyenne/SE ; "
                 "p bilatéral Student df=n-1 ; gagnantes = delta < 0",
        "params_total": 605538,
    }
    t1_arms = {}
    for arm in ("ctrl", "d_mlp384"):
        rows = [r for r in (load_arm(arm, s) for s in range(10)) if r]
        t1_arms[arm] = rows
    res["task1"] = {
        "arms": {a: {"rows": rows, "summary": summary_rows(rows)} for a, rows in t1_arms.items()},
        "d_mlp384_minus_ctrl": {k: paired_stats(t1_arms["d_mlp384"], t1_arms["ctrl"], k)
                                for k in KEYS},
    }

    seeds3 = (0, 1, 2)
    ref = {a: [r for r in (load_arm(a, s) for s in seeds3) if r]
           for a in ("ctrl", "d_mlp384", "k_ce", "k_noce", "ce_nokey", "d_mlp512")}
    t2 = {"arms": {}, "comparisons": {}}
    for arm in ("ctrl", "d_mlp384", "k_ce", "k_noce", "ce_nokey", "d_mlp512"):
        t2["arms"][arm] = {"rows": ref[arm], "summary": summary_rows(ref[arm])}
    for arm in ("k_ce", "k_noce", "ce_nokey", "d_mlp384", "d_mlp512"):
        t2["comparisons"][f"{arm}_minus_ctrl"] = {
            k: paired_stats(ref[arm], ref["ctrl"], k) for k in KEYS}
    for arm in ("k_ce", "k_noce", "ce_nokey", "d_mlp512"):
        t2["comparisons"][f"{arm}_minus_d_mlp384"] = {
            k: paired_stats(ref[arm], ref["d_mlp384"], k) for k in KEYS}
    # Effets principaux du factoriel 2x2 (clé x CE_key), par graine appariée.
    factorial = {}
    for label, x_arm, y_arm in (
        ("effet_CE_key_avec_module_cle = k_ce - k_noce", "k_ce", "k_noce"),
        ("effet_CE_key_sans_module_cle = ce_nokey - d_mlp384", "ce_nokey", "d_mlp384"),
        ("effet_module_cle_avec_CE_key = k_ce - ce_nokey", "k_ce", "ce_nokey"),
        ("effet_module_cle_sans_CE_key = k_noce - d_mlp384", "k_noce", "d_mlp384"),
    ):
        factorial[label] = {k: paired_stats(ref[x_arm], ref[y_arm], k) for k in KEYS}
    # interaction = (k_ce - k_noce) - (ce_nokey - d_mlp384)
    inter = {}
    for k in KEYS:
        xs = [r for r in ref["k_ce"] if r.get(k) is not None]
        ys = [r for r in ref["k_noce"] if r.get(k) is not None]
        zs = [r for r in ref["ce_nokey"] if r.get(k) is not None]
        ws = [r for r in ref["d_mlp384"] if r.get(k) is not None]
        if len(xs) == len(ys) == len(zs) == len(ws) == 3:
            d = [(a[k] - b[k]) - (c[k] - e[k]) for a, b, c, e in zip(xs, ys, zs, ws)]
            inter[k] = paired_delta_lists(d, [0, 1, 2])
    factorial["interaction = (k_ce - k_noce) - (ce_nokey - d_mlp384)"] = inter
    t2["factorial"] = factorial
    res["task2"] = t2

    # Tâche 3 : prolongation gelée d_mlp384 seeds 0-2
    t3 = {"per_seed": {}, "snapshots": {}}
    ctrl3 = {r["seed"]: r for r in ref["ctrl"]}
    for s in seeds3:
        p = ROOT / "mesures" / f"ext_d_mlp384_s{s}.json"
        arm_row = load_arm("d_mlp384", s)
        if not p.exists() or arm_row is None:
            continue
        e = json.load(open(p, encoding="utf-8"))
        t3["per_seed"][str(s)] = {
            "curve_800": arm_row["val_bpc_full"],
            "curve": {k: v["val_bpc"] for k, v in e["extension_curve"].items()},
            "snapshots": e["snapshots"], "params": e["params"],
            "totals": e["totals"], "arm_row": arm_row, "ctrl_row": ctrl3[s],
        }
    if t3["per_seed"]:
        steps = sorted({int(k) for r in t3["per_seed"].values() for k in r["curve"]})
        curve_mean = {"800": mean_std([r["curve_800"] for r in t3["per_seed"].values()])}
        for st in steps:
            vals = [r["curve"][str(st)] for r in t3["per_seed"].values()
                    if str(st) in r["curve"]]
            if vals:
                curve_mean[str(st)] = mean_std(vals)
        delta_800 = {}
        for st in steps:
            vals = [r["curve"][str(st)] - r["curve_800"]
                    for r in t3["per_seed"].values() if str(st) in r["curve"]]
            if vals:
                delta_800[str(st)] = mean_std(vals)
        t3["curve_mean"] = curve_mean
        t3["delta_vs_800"] = delta_800
        snaps = {}
        for point in ("3200", "4000"):
            rows = [r["snapshots"][point] for r in t3["per_seed"].values()
                    if point in r["snapshots"]]
            if not rows:
                continue
            rows2 = [{"seed": int(s), **r["snapshots"][point]}
                     for s, r in t3["per_seed"].items() if point in r["snapshots"]]
            entry = {"summary": summary_rows([
                {"seed": r["seed"], **r, "params": t3["per_seed"][str(r["seed"])]["params"],
                 "peak_rss_gib": t3["per_seed"][str(r["seed"])]["totals"]["peak_rss_gib"],
                 "seconds": t3["per_seed"][str(r["seed"])]["totals"]["seconds"]}
                for r in rows2])}
            entry["vs_ctrl"] = {k: paired_stats(rows2, [ctrl3[r["seed"]] for r in rows2], k)
                                for k in KEYS}
            entry["vs_800"] = {}
            for k in KEYS:
                ds = []
                for r in rows2:
                    base_val = t3["per_seed"][str(r["seed"])]["arm_row"][k]
                    if r.get(k) is not None and base_val is not None:
                        ds.append(r[k] - base_val)
                if ds:
                    entry["vs_800"][k] = paired_delta_lists(
                        ds, [r["seed"] for r in rows2 if r.get(k) is not None
                             and t3["per_seed"][str(r["seed"])]["arm_row"][k] is not None])
            snaps[point] = entry
        t3["snapshots"] = snaps
        if "3200" in snaps and "4000" in snaps:
            rows3200 = [{"seed": int(s), **r["snapshots"]["3200"]}
                        for s, r in t3["per_seed"].items() if "3200" in r["snapshots"]]
            rows4000 = [{"seed": int(s), **r["snapshots"]["4000"]}
                        for s, r in t3["per_seed"].items() if "4000" in r["snapshots"]]
            t3["4000_minus_3200"] = {k: paired_stats(rows4000, rows3200, k) for k in KEYS}
    res["task3"] = t3

    # Tâche 4 : largeur 512 vs 384 vs ctrl (3 graines)
    res["task4"] = {
        "d_mlp512_minus_ctrl": {k: paired_stats(ref["d_mlp512"], ref["ctrl"], k) for k in KEYS},
        "d_mlp512_minus_d_mlp384": {k: paired_stats(ref["d_mlp512"], ref["d_mlp384"], k)
                                    for k in KEYS},
        "summary": {a: summary_rows(ref[a]) for a in ("ctrl", "d_mlp384", "d_mlp512")},
    }

    save_json(ROOT / "mesures" / "resume_v7.json", res)

    def print_summary(arm, rows):
        s = summary_rows(rows)
        def f(k):
            v = s.get(k)
            return "n/a" if not v else f"{v['mean']:.6f} ± {v['std']:.6f}"
        print(f"{arm:10s} n={s.get('n',0):2d} params {s.get('params_total',0):6d} | "
              f"val_full {f('val_bpc_full')} | test40 {f('test_bpc_e10')} | "
              f"large {f('test_bpc_large')} | ext {f('test_bpc_ext')} | "
              f"RSS {s['peak_rss_gib']['mean']:.3f} GiB | temps {s['seconds']['mean']:.1f}s")

    print("=== TACHE 1 : d_mlp384 vs ctrl (10 graines) ===")
    for a in ("ctrl", "d_mlp384"):
        print_summary(a, t1_arms[a])
    for k in KEYS:
        v = res["task1"]["d_mlp384_minus_ctrl"].get(k)
        if v:
            print(f"  d_mlp384 - ctrl | {KEY_LABELS[k]:12s} {fmt_delta(v)}")
    print("  par graine (test élargi):",
          [(p["seed"], round(p["delta"], 6))
           for p in res["task1"]["d_mlp384_minus_ctrl"]["test_bpc_large"]["per_seed"]])

    print("=== TACHE 2 + 4 : FACTORIEL CLE x CE_KEY et LARGEUR 512 (3 graines) ===")
    for a in ("ctrl", "d_mlp384", "k_ce", "k_noce", "ce_nokey", "d_mlp512"):
        print_summary(a, ref[a])
    for name, d in t2["comparisons"].items():
        print(f"  {name}")
        for k in ("test_bpc_large", "test_bpc_ext", "val_bpc_full", "test_bpc_e10"):
            if d.get(k):
                print(f"    {KEY_LABELS[k]:12s} {fmt_delta(d[k])}")
    for name, d in factorial.items():
        print(f"  {name}")
        for k in ("test_bpc_large", "test_bpc_ext", "val_bpc_full"):
            if d.get(k):
                print(f"    {KEY_LABELS[k]:12s} {fmt_delta(d[k])}")

    print("=== TACHE 3 : GEL PROLONGE d_mlp384 800 -> 4000 (3 graines) ===")
    if "curve_mean" in t3:
        print("  courbe val_full:", " ".join(
            f"{st}:{v['mean']:.6f}" for st, v in sorted(t3["curve_mean"].items(), key=lambda kv: int(kv[0]))))
        print("  delta vs 800:", " ".join(
            f"{st}:{v['mean']:+.6f}±{v['std']:.6f}"
            for st, v in sorted(t3["delta_vs_800"].items(), key=lambda kv: int(kv[0]))))
        for point, entry in t3["snapshots"].items():
            print(f"  snapshot gelé {point}:")
            for k in KEYS:
                v = entry["summary"].get(k)
                if v:
                    print(f"    {KEY_LABELS[k]:12s} {v['mean']:.6f} ± {v['std']:.6f}")
            print(f"    vs ctrl (test élargi)   {fmt_delta(entry['vs_ctrl']['test_bpc_large'])}")
            print(f"    vs ctrl (test externe)  {fmt_delta(entry['vs_ctrl']['test_bpc_ext'])}")
            print(f"    vs 800 (test élargi)    {fmt_delta(entry['vs_800']['test_bpc_large'])}")
            print(f"    vs 800 (test externe)   {fmt_delta(entry['vs_800']['test_bpc_ext'])}")
        if "4000_minus_3200" in t3:
            print("  4000 - 3200:", {KEY_LABELS[k]: fmt_delta(t3["4000_minus_3200"].get(k))
                                      for k in ("test_bpc_large", "test_bpc_ext", "val_bpc_full")})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
