"""Agrégats v6 : 10 graines b vs d, ablations clé/mémoire, balayage MLP, courbe gelée prolongée."""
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


def load_v5_row(arm, seed):
    p = ROOT.parent / "assemblage-v5" / "mesures" / f"arm_{arm}_s{seed}.json"
    if not p.exists():
        return None
    d = json.load(open(p, encoding="utf-8"))
    f = d["final"]
    ext_p = ROOT / "mesures" / f"testext_v5_{arm}_s{seed}.json"
    ext = json.load(open(ext_p, encoding="utf-8")) if ext_p.exists() else {}
    return {
        "arm": arm, "seed": seed, "source": "v5",
        "val_bpc_full": f["val_bpc_full"], "val_bpc_sub256": f["val_bpc_sub256"],
        "test_bpc_e10": f["test_bpc_e10"], "test_bpc_large": f["test_bpc_large"],
        "test_bpc_ext": ext.get("test_bpc_ext"),
        "params": d["params"], "peak_rss_gib": d["totals"]["peak_rss_gib"],
        "seconds": d["totals"]["seconds"], "val_curve": d.get("val_curve", {}),
        "gates": f.get("gates"),
    }


def load_v6_row(arm, seed):
    p = ROOT / "mesures" / f"arm_{arm}_s{seed}.json"
    if not p.exists():
        return None
    d = json.load(open(p, encoding="utf-8"))
    f = d["final"]
    return {
        "arm": arm, "seed": seed, "source": "v6",
        "val_bpc_full": f["val_bpc_full"], "val_bpc_sub256": f["val_bpc_sub256"],
        "test_bpc_e10": f["test_bpc_e10"], "test_bpc_large": f["test_bpc_large"],
        "test_bpc_ext": f.get("test_bpc_ext"),
        "params": d["params"], "peak_rss_gib": d["totals"]["peak_rss_gib"],
        "seconds": d["totals"]["seconds"], "val_curve": d.get("val_curve", {}),
        "gates": f.get("gates"),
    }


def load_ten(arm):
    rows = []
    for s in range(5):
        r = load_v5_row(arm, s)
        if r:
            rows.append(r)
    for s in range(5, 10):
        r = load_v6_row(arm, s)
        if r:
            rows.append(r)
    return rows


def load_arm3(arm):
    rows = []
    for s in (0, 1, 2):
        r = load_v6_row(arm, s)
        if r:
            rows.append(r)
    return rows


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
    return out


def fmt_delta(v):
    if not v:
        return "n/a"
    ps = "n/a" if v["p_value_two_sided"] is None else f"{v['p_value_two_sided']:.4f}"
    ts = "n/a" if v["t_stat"] is None else f"{v['t_stat']:.2f}"
    return (f"{v['mean']:+.6f} ± {v['std']:.6f} | SE {v['se']:.6f} | "
            f"{v['wins']}/{v['n']} | t={ts} p={ps}")


def main():
    res = {"arms10": {}, "summary10": {}, "comparisons10": {}, "task2": {}, "task3": {},
           "notes": {}}
    arms10 = {a: load_ten(a) for a in ("ctrl", "b", "d")}
    res["arms10"] = arms10
    for a, rows in arms10.items():
        res["summary10"][a] = summary_rows(rows)
    for name, x, y in (("b_minus_ctrl", "b", "ctrl"), ("d_minus_ctrl", "d", "ctrl"),
                       ("d_minus_b", "d", "b")):
        if len(arms10[x]) == len(arms10[y]) == 10:
            res["comparisons10"][name] = {k: paired_stats(arms10[x], arms10[y], k) for k in KEYS}
    # split 0-4 / 5-9 pour d - b
    split = {}
    for label, lo, hi in (("seeds_0_4", 0, 5), ("seeds_5_9", 5, 10)):
        x = [r for r in arms10["d"] if lo <= r["seed"] < hi]
        y = [r for r in arms10["b"] if lo <= r["seed"] < hi]
        if len(x) == len(y) == 5:
            split[label] = {k: paired_stats(x, y, k) for k in KEYS}
    res["comparisons10"]["d_minus_b_split"] = split

    # Task 2 : ablations et balayage (3 graines 0-2)
    ref = {
        "ctrl": [r for r in arms10["ctrl"] if r["seed"] in (0, 1, 2)],
        "b": [r for r in arms10["b"] if r["seed"] in (0, 1, 2)],
        "d": [r for r in arms10["d"] if r["seed"] in (0, 1, 2)],
    }
    task2_arms = ["d_nokey", "d_nomem", "d_mlp", "w8", "w96", "w384"]
    t2 = {"reference": {k: summary_rows(v) for k, v in ref.items()}, "arms": {}}
    for arm in task2_arms:
        rows = load_arm3(arm)
        if len(rows) != 3:
            t2["arms"][arm] = {"incomplete": len(rows)}
            continue
        entry = {"summary": summary_rows(rows), "rows": rows}
        entry["vs_d"] = {k: paired_stats(rows, ref["d"], k) for k in KEYS}
        entry["vs_ctrl"] = {k: paired_stats(rows, ref["ctrl"], k) for k in KEYS}
        t2["arms"][arm] = entry
    # comparaison porte scalaire (b, 96) vs porte vectorielle (w96, 96)
    if "w96" in t2["arms"] and "summary" in t2["arms"]["w96"]:
        t2["w96_vs_b"] = {k: paired_stats(t2["arms"]["w96"]["rows"], ref["b"], k) for k in KEYS}
    res["task2"] = t2

    # Task 3 : courbe gelée prolongée (b, d ; graines 0-2)
    t3 = {}
    for arm in ("b", "d"):
        per_seed = {}
        for s in (0, 1, 2):
            p = ROOT / "mesures" / f"ext_{arm}_s{s}.json"
            if not p.exists():
                continue
            ext = json.load(open(p, encoding="utf-8"))
            v5p = ROOT.parent / "assemblage-v5" / "mesures" / f"arm_{arm}_s{s}.json"
            v5 = json.load(open(v5p, encoding="utf-8"))
            curve = {}
            for st in (100, 200, 300, 400, 500, 600, 700, 800):
                k = f"frozen_step_{st}"
                if k in v5.get("val_curve", {}):
                    curve[str(st)] = v5["val_curve"][k]["val_bpc"]
            for k, v in ext.get("extension_curve", {}).items():
                curve[str(v["frozen_total_step"])] = v["val_bpc"]
            per_seed[str(s)] = {
                "curve": curve, "final": ext["final"], "params": ext["params"],
                "totals": ext["totals"], "grad_events": ext.get("grad_events"),
                "v5_final": v5["final"],
            }
        if not per_seed:
            t3[arm] = {"incomplete": True}
            continue
        steps = sorted({int(k) for r in per_seed.values() for k in r["curve"]})
        curve_mean = {}
        for st in steps:
            vals = [r["curve"][str(st)] for r in per_seed.values() if str(st) in r["curve"]]
            if vals:
                curve_mean[str(st)] = mean_std(vals)
        # delta vs pas 800 (fin v5) par graine
        deltas_vs_800 = {}
        for st in steps:
            if st <= 800:
                continue
            vals = [r["curve"][str(st)] - r["curve"]["800"] for r in per_seed.values()
                    if str(st) in r["curve"] and "800" in r["curve"]]
            if vals:
                deltas_vs_800[str(st)] = mean_std(vals)
        # final 2000 (gelé) vs final 800 (v5) sur les métriques de test
        final_vs_800 = {}
        for k in ("test_bpc_large", "test_bpc_e10", "val_bpc_full", "val_bpc_sub256", "test_bpc_ext"):
            vals = [r["final"][k] - r["v5_final"][k] for r in per_seed.values()
                    if r["final"].get(k) is not None and r["v5_final"].get(k) is not None]
            if vals:
                final_vs_800[k] = mean_std(vals)
        t3[arm] = {
            "per_seed": per_seed, "curve_mean": curve_mean,
            "delta_vs_step800": deltas_vs_800, "final_2000_vs_800": final_vs_800,
            "summary_final": summary_rows([
                {"seed": int(s), **r["final"], "params": r["params"],
                 "peak_rss_gib": r["totals"]["peak_rss_gib"],
                 "seconds": r["totals"]["seconds"]}
                for s, r in per_seed.items()
            ]),
        }
    # d - b à 2000 (mêmes graines)
    if "b" in t3 and "d" in t3 and "per_seed" in t3["b"] and "per_seed" in t3["d"]:
        rows_b = [{"seed": int(s), **r["final"]} for s, r in t3["b"]["per_seed"].items()]
        rows_d = [{"seed": int(s), **r["final"]} for s, r in t3["d"]["per_seed"].items()]
        t3["d_minus_b_2000"] = {k: paired_stats(rows_d, rows_b, k) for k in KEYS}
    res["task3"] = t3

    stats_path = ROOT / "mesures" / "test_ext_stats.json"
    if stats_path.exists():
        res["test_ext_stats"] = json.load(open(stats_path, encoding="utf-8"))
    res["notes"] = {
        "protocol": "ordre B : conjoint 600 (3601..4200) puis gelé 800 (2801..3600), lr socle 1.5e-3, ponts 3e-3",
        "seeds_0_4": "repris de v5 (mêmes checkpoints, mêmes métriques ; test externe évalué sur les checkpoints v5)",
        "seeds_5_9": "nouveaux socles base_s5..9 (2800 pas) puis bras ctrl/b/d v6 ; évaluations finales seulement (pas de courbe intermédiaire)",
        "task2": "ablations clé/mémoire et balayage MLP sur graines 0-2 (3 graines), même ordre B ; références d et ctrl v5 graines 0-2",
        "task3": "prolongation de la phase gelée depuis les checkpoints v5 b/d graines 0-2, +1200 pas (batchs frais 8001..9200), val_full à +200/+400/+800/+1200",
        "stats": "delta = X - Y ; std ddof=0 ; SE = std(ddof=1)/sqrt(n) ; t = moyenne/SE ; p bilatéral Student df=n-1",
    }
    save_json(ROOT / "mesures" / "resume_v6.json", res)

    print("=== 10 GRAINES : TABLEAU (moyenne ± sigma) ===")
    for arm in ("ctrl", "b", "d"):
        s = res["summary10"][arm]
        if not s.get("test_bpc_large"):
            print(arm, "incomplet")
            continue
        def f(k):
            v = s[k]
            return f"{v['mean']:.6f} ± {v['std']:.6f}"
        print(f"{arm}: large {f('test_bpc_large')} | test40 {f('test_bpc_e10')} | "
              f"val_full {f('val_bpc_full')} | val_sub {f('val_bpc_sub256')} | "
              f"ext {f('test_bpc_ext')} | params {s['params_total']} | RSS {s['peak_rss_gib']['mean']:.3f}")
    print("=== 10 GRAINES : DELTAS APPARIÉS (X - Y) ===")
    for name in ("b_minus_ctrl", "d_minus_ctrl", "d_minus_b"):
        d = res["comparisons10"].get(name, {})
        print(name)
        for k in KEYS:
            if d.get(k):
                print(f"  {KEY_LABELS[k]:12s} {fmt_delta(d[k])}")
    print("=== d - b par moitié de graines ===")
    for label, d in res["comparisons10"].get("d_minus_b_split", {}).items():
        print(label, {KEY_LABELS[k]: fmt_delta(d.get(k)) for k in ("test_bpc_large", "test_bpc_ext", "val_bpc_full")})
    print("=== TASK 2 : ABLATIONS / BALAYAGE (3 graines 0-2) ===")
    for arm in ("ctrl", "b", "d", "d_nokey", "d_nomem", "d_mlp", "w8", "w96", "w384"):
        if arm in ref:
            s = summary_rows(ref[arm])
            rows = ref[arm]
        else:
            e = t2["arms"].get(arm, {})
            if "summary" not in e:
                print(arm, "incomplet"); continue
            s = e["summary"]; rows = e["rows"]
        def g(k):
            v = s.get(k)
            return "n/a" if not v else f"{v['mean']:.6f}±{v['std']:.6f}"
        print(f"{arm:8s} params {s['params_total']:6d} | large {g('test_bpc_large')} | "
              f"test40 {g('test_bpc_e10')} | val_full {g('val_bpc_full')} | "
              f"val_sub {g('val_bpc_sub256')} | ext {g('test_bpc_ext')}")
    print("=== TASK 2 : DELTAS vs d (graines 0-2) ===")
    for arm in task2_arms:
        e = t2["arms"].get(arm, {})
        if "vs_d" not in e:
            continue
        print(arm, {KEY_LABELS[k]: fmt_delta(e["vs_d"].get(k)) for k in ("test_bpc_large", "test_bpc_ext", "val_bpc_full")})
    if "w96_vs_b" in t2:
        print("w96 (porte vectorielle, 96) - b (porte scalaire, 96):",
              {KEY_LABELS[k]: fmt_delta(t2["w96_vs_b"].get(k)) for k in ("test_bpc_large", "test_bpc_ext", "val_bpc_full")})
    print("=== TASK 3 : COURBE GELÉE PROLONGÉE (val_full, moyenne 3 graines) ===")
    for arm in ("b", "d"):
        if "curve_mean" not in t3.get(arm, {}):
            print(arm, "incomplet"); continue
        cm = t3[arm]["curve_mean"]
        print(arm, " ".join(f"{st}:{cm[st]['mean']:.6f}" for st in sorted(cm, key=int)))
        dv = t3[arm]["delta_vs_step800"]
        print(f"  {arm} delta vs 800:", " ".join(f"{st}:{dv[st]['mean']:+.6f}±{dv[st]['std']:.6f}" for st in sorted(dv, key=int)))
        fv = t3[arm]["final_2000_vs_800"]
        print(f"  {arm} final 2000 - 800:", {KEY_LABELS[k]: f"{v['mean']:+.6f}±{v['std']:.6f}" for k, v in fv.items()})
    if "d_minus_b_2000" in t3:
        print("d - b à 2000:", {KEY_LABELS[k]: fmt_delta(t3["d_minus_b_2000"].get(k)) for k in ("test_bpc_large", "test_bpc_ext", "val_bpc_full")})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
