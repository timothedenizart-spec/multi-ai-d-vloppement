"""Agrégats v5 : 5 graines, contrôle socle seul, bras b et d, référence a (v3 B_frozen).

Calcule moyennes ± écarts-types, deltas appariés (moyenne, σ ddof 0 et 1, graines gagnantes,
t apparié et p bilatéral), courbes val_full/100 pas, ratios de normes de gradient,
et contrôles de reproductibilité (ctrl v5 vs contrôle v3 ; b v5 vs b v4).
"""
from __future__ import annotations

import json
import math

import numpy as np

from common import ROOT, save_json

SEEDS = (0, 1, 2, 3, 4)
KEYS = ("test_bpc_large", "test_bpc_e10", "val_bpc_full", "val_bpc_sub256")
KEY_LABELS = {
    "test_bpc_large": "test élargi",
    "test_bpc_e10": "test40",
    "val_bpc_full": "val_full",
    "val_bpc_sub256": "val_sub256",
}


def mean_std(vals):
    a = np.asarray(vals, dtype=np.float64)
    return {
        "mean": float(a.mean()),
        "std": float(a.std()),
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


def paired_stats(x_rows, y_rows, key, lower_is_better=True):
    xs = [r for r in x_rows if r.get(key) is not None]
    ys = [r for r in y_rows if r.get(key) is not None]
    if len(xs) != len(ys) or not xs:
        return None
    seeds = [r["seed"] for r in xs]
    deltas = [x[key] - y[key] for x, y in zip(xs, ys)]
    a = np.asarray(deltas, dtype=np.float64)
    n = len(a)
    sd1 = float(a.std(ddof=1)) if n > 1 else 0.0
    t = float(a.mean() / (sd1 / math.sqrt(n))) if sd1 > 0 and n > 1 else None
    p = t_two_sided_p(t, n - 1) if t is not None else None
    wins = int((a < 0).sum()) if lower_is_better else int((a > 0).sum())
    return {
        "per_seed": [{"seed": s, "delta": d} for s, d in zip(seeds, deltas)],
        "mean": float(a.mean()), "std": float(a.std()), "std_ddof1": sd1,
        "n": n, "wins": wins, "wins_lower": int((a < 0).sum()),
        "t_stat": t, "p_value_two_sided": p,
        "min": float(a.min()), "max": float(a.max()),
    }


def load_arm(arm):
    rows = []
    for s in SEEDS:
        p = ROOT / "mesures" / f"arm_{arm}_s{s}.json"
        if not p.exists():
            continue
        d = json.load(open(p, encoding="utf-8"))
        f = d["final"]
        rows.append({
            "seed": s,
            "val_bpc_full": f["val_bpc_full"],
            "val_bpc_sub256": f["val_bpc_sub256"],
            "test_bpc_e10": f["test_bpc_e10"],
            "test_bpc_large": f["test_bpc_large"],
            "params": d["params"],
            "peak_rss_gib": d["totals"]["peak_rss_gib"],
            "peak_rss_gib_proc": d["totals"].get("peak_rss_gib_proc"),
            "seconds": d["totals"]["seconds"],
            "gates": f.get("gates"),
            "val_curve": d.get("val_curve", {}),
            "stages": d.get("stages", {}),
        })
    return rows


def load_a_ref():
    rows = []
    for s in SEEDS:
        p = ROOT.parent / "assemblage-v3" / "mesures" / f"v3_seed{s}.json"
        if not p.exists():
            continue
        d = json.load(open(p, encoding="utf-8"))
        bf = d["orders"]["B"]["B_frozen"]
        rows.append({
            "seed": s,
            "val_bpc_full": bf["val_bpc_full"],
            "val_bpc_sub256": bf["val_bpc_sub256"],
            "test_bpc_e10": bf["test_bpc_e10"],
            "test_bpc_large": bf["test_bpc_large"],
            "params": d["params"],
            "peak_rss_gib": d["totals"]["peak_rss_gib"],
            "seconds": bf.get("train_seconds"),
            "gates": bf.get("gates"),
        })
    return rows


def curve_mean(rows, phase, steps):
    out = {}
    for st in steps:
        k = f"{phase}_step_{st}"
        vals = [r["val_curve"][k]["val_bpc"] for r in rows if k in r.get("val_curve", {})]
        if vals:
            out[str(st)] = mean_std(vals)
    return out


def curve_delta(x_rows, y_rows, phase, steps):
    out = {}
    for st in steps:
        k = f"{phase}_step_{st}"
        pairs = [(x["val_curve"][k]["val_bpc"], y["val_curve"][k]["val_bpc"])
                 for x, y in zip(x_rows, y_rows) if k in x.get("val_curve", {}) and k in y.get("val_curve", {})]
        if pairs:
            a = np.asarray([p[0] - p[1] for p in pairs], dtype=np.float64)
            out[str(st)] = {"mean": float(a.mean()), "std": float(a.std()),
                            "wins": int((a < 0).sum()), "n": int(len(a))}
    return out


def grad_ratios(rows):
    out = {}
    steps = ("step_10", "step_100", "step_300", "step_600")
    for r in rows:
        evs = r.get("stages", {}).get("joint", {}).get("grad_events", {})
        picks = {}
        for st in steps:
            e = evs.get(st)
            if not e:
                continue
            soc = e["socle"]["grad_norm"]
            mlp = e.get("mlp", {}).get("grad_norm", 0.0)
            key = e.get("key", {}).get("grad_norm", 0.0)
            mem = e.get("memory", {}).get("grad_norm", 0.0)
            bridges = math.sqrt(key * key + mem * mem + mlp * mlp)
            picks[st] = {
                "socle": soc, "key": key, "memory": mem, "mlp": mlp,
                "bridge_total": bridges,
                "socle_over_mlp": soc / mlp if mlp > 0 else None,
                "socle_over_bridge_total": soc / bridges if bridges > 0 else None,
                "mlp_over_socle": mlp / soc if soc > 0 else None,
            }
        out[str(r["seed"])] = picks
    return out


def grad_ratio_summary(grad):
    agg = {}
    for st in ("step_10", "step_100", "step_300", "step_600"):
        vals = [g[st]["socle_over_mlp"] for g in grad.values() if st in g and g[st]["socle_over_mlp"]]
        vals_b = [g[st]["socle_over_bridge_total"] for g in grad.values()
                  if st in g and g[st]["socle_over_bridge_total"]]
        if vals:
            agg[st] = {
                "socle_over_mlp": mean_std(vals),
                "socle_over_bridge_total": mean_std(vals_b) if vals_b else None,
            }
    return agg


def main():
    arms = {name: load_arm(name) for name in ("ctrl", "b", "d")}
    arms["a"] = load_a_ref()
    res = {"arms": arms, "summary": {}, "comparisons": {}, "grad_ratios": {}, "notes": {}}
    for arm, rows in arms.items():
        s = {}
        for k in KEYS:
            vals = [r[k] for r in rows if r.get(k) is not None]
            if vals:
                s[k] = mean_std(vals)
        if rows:
            s["params"] = rows[0]["params"]
            s["params_total"] = int(rows[0]["params"].get("total", 0))
            s["peak_rss_gib"] = mean_std([r["peak_rss_gib"] for r in rows])
            secs = [r["seconds"] for r in rows if r.get("seconds") is not None]
            if secs:
                s["seconds"] = mean_std(secs)
        res["summary"][arm] = s
    comps = [
        ("b_minus_ctrl", "b", "ctrl"),
        ("d_minus_ctrl", "d", "ctrl"),
        ("d_minus_b", "d", "b"),
        ("a_minus_ctrl", "a", "ctrl"),
        ("b_minus_a", "b", "a"),
        ("d_minus_a", "d", "a"),
    ]
    for name, x, y in comps:
        if len(arms[x]) == len(arms[y]) == 5:
            res["comparisons"][name] = {k: paired_stats(arms[x], arms[y], k) for k in KEYS}
    # courbes val_full (moyenne 5 graines) et deltas appariés
    joint_steps = (100, 200, 300, 400, 500, 600)
    frozen_steps = (100, 200, 300, 400, 500, 600, 700, 800)
    curves = {}
    for arm in ("ctrl", "b", "d"):
        curves[arm] = {
            "joint": curve_mean(arms[arm], "joint", joint_steps),
            "frozen": curve_mean(arms[arm], "frozen", frozen_steps),
        }
    curves["delta_b_minus_ctrl_joint"] = curve_delta(arms["b"], arms["ctrl"], "joint", joint_steps)
    curves["delta_d_minus_ctrl_joint"] = curve_delta(arms["d"], arms["ctrl"], "joint", joint_steps)
    curves["delta_b_minus_ctrl_frozen"] = curve_delta(arms["b"], arms["ctrl"], "frozen", frozen_steps)
    curves["delta_d_minus_b_frozen"] = curve_delta(arms["d"], arms["b"], "frozen", frozen_steps)
    res["val_curves"] = curves
    # gradients
    for arm in ("b", "d"):
        gr = grad_ratios(arms[arm])
        res["grad_ratios"][arm] = {"per_seed": gr, "summary": grad_ratio_summary(gr)}
    # contrôles de reproductibilité
    repro = {}
    try:
        control_v3 = {s: json.load(open(ROOT.parent / "assemblage-v3" / "mesures" /
                                        f"controle_v3_s{s}.json", encoding="utf-8"))
                      for s in SEEDS}
        diffs = {}
        for k in ("val_bpc_full", "test_bpc_e10", "test_bpc_large", "val_bpc_sub256"):
            dv = [abs(r[k] - control_v3[r["seed"]][k]) for r in arms["ctrl"]]
            diffs[k] = {"max_abs_diff": float(max(dv)), "per_seed": dv}
        repro["ctrl_v5_vs_controle_v3"] = diffs
    except FileNotFoundError as exc:
        repro["ctrl_v5_vs_controle_v3"] = {"error": str(exc)}
    try:
        diffs = {}
        for s in (0, 1, 2):
            p = ROOT.parent / "assemblage-v4" / "mesures" / f"arm_b_s{s}.json"
            d = json.load(open(p, encoding="utf-8"))["final"]
            row = next(r for r in arms["b"] if r["seed"] == s)
            for k in ("val_bpc_full", "test_bpc_e10", "test_bpc_large", "val_bpc_sub256"):
                diffs.setdefault(k, []).append(abs(row[k] - d[k]))
        repro["b_v5_vs_b_v4"] = {k: {"max_abs_diff": float(max(v)), "per_seed_0_2": v}
                                 for k, v in diffs.items()}
    except FileNotFoundError as exc:
        repro["b_v5_vs_b_v4"] = {"error": str(exc)}
    res["repro_checks"] = repro
    res["notes"] = {
        "ctrl": "socle seul, 600 pas (batches 3601..4200), lr 1.5e-3, perte CE_LM, aucun pont",
        "b": "KeyBridge + MemoryBridge + BridgeMLP 48->96->48 (9457 params), 0 spécialiste, 0 banque, 0 routeur",
        "d": "KeyBridge + MemoryBridge + DenseBridgeMLP 48->192->48 à porte vectorielle 48 (18816 params), 0 spécialiste",
        "a": "référence v3 B_frozen (checkpoints existants seeds 0..4), lue dans assemblage-v3/mesures",
        "order_B": "joint 600 (3601..4200) puis gel 800 (2801..3600), lr socle 1.5e-3, ponts 3e-3",
        "val_full": "toutes les 100 pas dans chaque phase (courbe dans val_curve)",
        "primary_criterion": "test élargi (24 827 tokens)",
        "stats": "delta = X - Y ; std = écart-type ddof=0 (comme v3/v4) ; std_ddof1 pour le t apparié ; p bilatéral Student df=4",
    }
    save_json(ROOT / "mesures" / "resume_v5.json", res)

    print("=== TABLEAU BRAS v5 (moyenne ± sigma, 5 graines) ===")
    for arm in ("ctrl", "b", "d", "a"):
        s = res["summary"][arm]
        if not s.get("val_bpc_full"):
            print(arm, "incomplet")
            continue
        def fmt(k):
            v = s[k]
            return f"{v['mean']:.6f} ± {v['std']:.6f}"
        print(f"{arm}: test_large {fmt('test_bpc_large')} | test40 {fmt('test_bpc_e10')} | "
              f"val_full {fmt('val_bpc_full')} | val_sub {fmt('val_bpc_sub256')} | "
              f"params {s['params_total']} | RSS {s['peak_rss_gib']['mean']:.3f} GiB")
    print("=== DELTAS APPARIÉS (X - Y, bpc plus bas = mieux ; 5 graines) ===")
    for name, d in res["comparisons"].items():
        print(name)
        for k in KEYS:
            v = d.get(k)
            if v:
                ts = "n/a" if v["t_stat"] is None else f"{v['t_stat']:.2f}"
                ps = "n/a" if v["p_value_two_sided"] is None else f"{v['p_value_two_sided']:.4f}"
                print(f"  {KEY_LABELS[k]:12s} {v['mean']:+.6f} ± {v['std']:.6f} (ddof1 {v['std_ddof1']:.6f}) "
                      f"gagnées {v['wins']}/{v['n']} t={ts} p={ps} | "
                      + " ".join(f"{p['seed']}:{p['delta']:+.6f}" for p in v["per_seed"]))
    print("=== COURBES val_full (moyenne 5 graines) ===")
    for arm in ("ctrl", "b", "d"):
        j = curves[arm]["joint"]
        f = curves[arm]["frozen"]
        print(f"{arm} joint  " + " ".join(f"{st}:{j[st]['mean']:.6f}" for st in j))
        if f:
            print(f"{arm} frozen " + " ".join(f"{st}:{f[st]['mean']:.6f}" for st in f))
    print("=== DELTAS COURBE val_full ===")
    for name in ("delta_b_minus_ctrl_joint", "delta_d_minus_ctrl_joint", "delta_d_minus_b_frozen",
                 "delta_b_minus_ctrl_frozen"):
        print(name, {st: f"{v['mean']:+.6f}±{v['std']:.6f} ({v['wins']}/{v['n']})"
                     for st, v in curves[name].items()})
    print("=== RATIOS GRADIENT socle / MLP au pas conjoint (moyenne 5 graines) ===")
    for arm in ("b", "d"):
        for st, v in res["grad_ratios"][arm]["summary"].items():
            print(f"{arm} {st}: socle/mlp {v['socle_over_mlp']['mean']:.1f}× ± "
                  f"{v['socle_over_mlp']['std']:.1f} | socle/(key+mem+mlp) "
                  f"{v['socle_over_bridge_total']['mean']:.1f}×")
    print("=== REPRO ===")
    print(json.dumps(repro, indent=1)[:1800])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
