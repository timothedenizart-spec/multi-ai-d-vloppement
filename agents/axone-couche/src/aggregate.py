"""Agrégats de la couche AXONE : moyennes ± σ, comparaisons appariées, test de Student."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from common import ROOT, load_json, save_json

KEYS = ("test_bpc_large", "test_bpc_ext", "val_bpc_full", "val_bpc_sub256", "test_bpc_e10")
TOP1_KEYS = ("val_top1_full", "test_top1_large", "test_top1_ext", "test_top1_e10")
LABELS = {
    "test_bpc_large": "test élargi (24 827 tok)",
    "test_bpc_ext": "test externe (40 620 tok)",
    "val_bpc_full": "val_full",
    "val_bpc_sub256": "val_sub256",
    "test_bpc_e10": "test40",
    "val_top1_full": "top1 val_full",
    "test_top1_large": "top1 test élargi",
    "test_top1_ext": "top1 test externe",
    "test_top1_e10": "top1 test40",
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


def t_two_sided_p(t, df):
    if t is None:
        return None
    x = df / (df + t * t)
    return float(_betainc(df / 2.0, 0.5, x))


def mean_std(vals):
    a = np.asarray(vals, dtype=np.float64)
    return {"mean": float(a.mean()), "std": float(a.std()),
            "std_ddof1": float(a.std(ddof=1)) if len(a) > 1 else 0.0, "n": int(len(a))}


def paired(x_rows, y_rows, key):
    xs = [r for r in x_rows if r.get(key) is not None]
    ys = [r for r in y_rows if r.get(key) is not None]
    if len(xs) != len(ys) or not xs:
        return None
    deltas = np.asarray([a[key] - b[key] for a, b in zip(xs, ys)], dtype=np.float64)
    n = len(deltas)
    sd1 = float(deltas.std(ddof=1)) if n > 1 else 0.0
    se = sd1 / math.sqrt(n) if n > 1 else 0.0
    t = float(deltas.mean() / se) if se > 0 else None
    p = t_two_sided_p(t, n - 1) if t is not None else None
    return {"mean": float(deltas.mean()), "std": float(deltas.std()), "std_ddof1": sd1,
            "se": se, "n": n, "wins": int((deltas < 0).sum()) if key not in TOP1_KEYS else int((deltas > 0).sum()),
            "t_stat": t, "p_value_two_sided": p,
            "per_seed": [{"seed": r["seed"], "delta": float(d)} for r, d in zip(xs, deltas)]}


def load_rows(arm):
    rows = []
    for s in (0, 1, 2):
        p = ROOT / "mesures" / f"arm_{arm}_s{s}.json"
        if p.exists():
            d = load_json(p)
            f = d["final"]
            row = {"seed": s, "arm": arm}
            for k in KEYS + TOP1_KEYS:
                row[k] = f.get(k)
            # clé test_top1_e10 stockée sous test_top1_e10
            if k == "test_top1_e10":
                row[k] = f.get("test_top1_e10")
            row["params"] = d["params"]
            row["seconds"] = d["totals"]["seconds"]
            row["eval_seconds"] = d["totals"]["eval_seconds"]
            row["peak_rss_gib"] = d["totals"]["peak_rss_gib"]
            row["gates"] = f.get("gates", {})
            row["routing"] = f.get("routing", {})
            rows.append(row)
    return rows


def summarize(rows):
    out = {}
    for k in KEYS + TOP1_KEYS:
        vals = [r[k] for r in rows if r.get(k) is not None]
        if vals:
            out[k] = mean_std(vals)
    if rows:
        out["params_total"] = int(rows[0]["params"].get("total", 0))
        tot = [r["params"].get("total", 0) for r in rows]
        out["params_total_mean"] = mean_std(tot)
        out["params_total_range"] = [int(min(tot)), int(max(tot))]
        out["params"] = rows[0]["params"]
        out["peak_rss_gib"] = mean_std([r["peak_rss_gib"] for r in rows])
        out["seconds"] = mean_std([r["seconds"] for r in rows])
        out["eval_seconds"] = mean_std([r["eval_seconds"] for r in rows])
        # routing moyen
        if rows[0].get("routing"):
            rout = {}
            for k in ("cos_top", "base_top", "fallback_rate", "uncertain_rate", "n_active_experts",
                      "experts_used_top1", "top1_expert_entropy"):
                vals = [r["routing"].get(k) for r in rows if r["routing"].get(k) is not None]
                if vals:
                    rout[k] = mean_std(vals)
            fam = [r["routing"].get("family_share") for r in rows if r["routing"].get("family_share")]
            if fam:
                rout["family_share"] = [float(np.mean([f[i] for f in fam])) for i in range(5)]
            out["routing"] = rout
    return out


def fmt(v):
    if not v:
        return "n/a"
    p = "n/a" if v["p_value_two_sided"] is None else f"{v['p_value_two_sided']:.4f}"
    t = "n/a" if v["t_stat"] is None else f"{v['t_stat']:.2f}"
    return f"{v['mean']:+.6f} ± {v['std']:.6f} | SE {v['se']:.6f} | {v['wins']}/{v['n']} | t={t} p={p}"


def main() -> int:
    arms = []
    for name in ("ctrl", "ref_v6", "axone", "axone_noaux", "axone_noroute", "axone_noexp",
                 "axone_nomain", "axone_ng2", "axone_noroutenoexp"):
        dirs = [ROOT / "mesures" / f"arm_{name}_s{s}.json" for s in (0, 1, 2)]
        if any(p.exists() for p in dirs):
            arms.append(name)
    res = {"arms": {}, "summary": {}, "comparisons": {}, "published_v6": {}}
    rows_by_arm = {}
    for arm in arms:
        rows = load_rows(arm)
        rows_by_arm[arm] = rows
        res["arms"][arm] = [{k: v for k, v in r.items() if k not in ("routing", "gates")} for r in rows]
        res["summary"][arm] = summarize(rows)
    pairs = [("ref_v6_minus_ctrl", "ref_v6", "ctrl"), ("axone_minus_ctrl", "axone", "ctrl"),
             ("axone_minus_ref_v6", "axone", "ref_v6")]
    for arm in ("axone_noaux", "axone_noroute", "axone_noexp", "axone_nomain", "axone_ng2",
                "axone_noroutenoexp"):
        if arm in rows_by_arm:
            pairs.append((f"{arm}_minus_axone", arm, "axone"))
            pairs.append((f"{arm}_minus_ref_v6", arm, "ref_v6"))
            pairs.append((f"{arm}_minus_ctrl", arm, "ctrl"))
    for name, xa, ya in pairs:
        if xa in rows_by_arm and ya in rows_by_arm and len(rows_by_arm[xa]) == len(rows_by_arm[ya]) >= 1:
            res["comparisons"][name] = {k: paired(rows_by_arm[xa], rows_by_arm[ya], k)
                                        for k in KEYS + TOP1_KEYS}

    # références publiées v6 (pour contexte uniquement, pas nos mesures)
    pub = ROOT.parent / "assemblage-v6" / "mesures" / "resume_v6.json"
    if pub.exists():
        d = load_json(pub)
        for arm in ("ctrl", "b", "d"):
            s = d.get("summary10", {}).get(arm, {})
            res["published_v6"][arm] = {k: s.get(k) for k in KEYS if k in s}
        for arm in ("d_mlp", "w384"):
            e = d.get("task2", {}).get("arms", {}).get(arm, {})
            if "summary" in e:
                res["published_v6"][arm] = {k: e["summary"].get(k) for k in KEYS if k in e["summary"]}
        res["published_v6"]["note"] = ("chiffres du dépôt (assemblage-v6, mesures/resume_v6.json), "
                                       "pas mesurés dans ce run ; contexte seulement")
    res["published_v6"]["note"] = ("chiffres du dépôt (assemblage-v6, mesures/resume_v6.json), "
                                     "pas mesurés dans ce run ; contexte seulement")
    save_json(ROOT / "mesures" / "resume_axone.json", res)

    print("=== TABLEAU (moyenne ± σ, 3 graines si présentes) ===")
    for arm in arms:
        s = res["summary"][arm]
        def g(k):
            v = s.get(k)
            return "n/a" if not v else f"{v['mean']:.6f}±{v['std']:.6f}"
        pr = s.get("params_total_range", [s.get('params_total', 0), s.get('params_total', 0)])
        print(f"{arm:18s} params {pr[0]}..{pr[1]} | large {g('test_bpc_large')} | "
              f"ext {g('test_bpc_ext')} | val_full {g('val_bpc_full')} | test40 {g('test_bpc_e10')} | "
              f"RSS {s['peak_rss_gib']['mean']:.3f} | {s['seconds']['mean']:.0f}s")
    print("\n=== COMPARAISONS APPARIÉES (X - Y) ===")
    for name, comp in res["comparisons"].items():
        print(name)
        for k in KEYS:
            if comp.get(k):
                print(f"  {LABELS[k]:28s} {fmt(comp[k])}")
    print("\n=== SELECTION top1 jeton (moyenne / 3 graines) ===")
    for arm in arms:
        s = res["summary"][arm]
        print(f"{arm:18s} " + " | ".join(f"{k} {s[k]['mean']:.5f}±{s[k]['std']:.5f}" for k in TOP1_KEYS if k in s))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
