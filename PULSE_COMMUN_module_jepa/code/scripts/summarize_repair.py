"""Pass 2: rank curve, three-arm tables, multi-horizon targeting, written criterion."""

import csv
import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np

ROOT = os.path.join(os.path.dirname(__file__), "..")
RES = os.path.join(ROOT, "results")


def read(name):
    path = os.path.join(RES, name)
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def mean(vals):
    vals = [v for v in vals if v == v]
    return float(np.mean(vals)) if vals else float("nan")


def sd(vals):
    vals = [v for v in vals if v == v]
    return float(np.std(vals)) if len(vals) > 1 else 0.0


def md(headers, rows):
    out = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    for r in rows:
        out.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(out)


def chart(points, width=40):
    """ASCII curve: step -> rank ratio."""
    if not points:
        return ""
    steps = [p[0] for p in points]
    vals = [p[1] for p in points]
    lines = []
    for s, v in zip(steps, vals):
        bar = "#" * max(0, int(round(v * width)))
        lines.append(f"{s:>5} | {bar:<{width}} {v:.3f}")
    return "\n".join(lines)


def main():
    lang = [r for r in read("language.csv") if r["tag"] == "repair"]
    rep = [r for r in read("representation.csv") if r["tag"] == "repair"]
    rank = [r for r in read("rank_curve.csv") if r["tag"] == "repair"]
    hor = [r for r in read("horizon.csv") if r["tag"] == "repair"]
    cost = [r for r in read("cost.csv") if r["tag"] == "repair"]

    arms = ["base_wide", "aux_sh", "inject"]
    by_arm = defaultdict(list)
    for r in lang:
        by_arm[r["arm"]].append(r)

    L = []
    L.append("## (1) Courbe du rang effectif (rang / dimension latente = 48)\n")
    for arm in ("aux_sh", "inject"):
        for seed in sorted({r["seed"] for r in rank if r["arm"] == arm}):
            pts = sorted(
                [(int(r["step"]), f(r["eff_rank_ratio_target"])) for r in rank
                 if r["arm"] == arm and r["seed"] == seed],
                key=lambda x: x[0],
            )
            L.append(f"\n`{arm}` graine {seed} — rang effectif / 48 :\n")
            L.append("```\n" + chart(pts) + "\n```")

    L.append("\n## (2) Langue — bits par caractère, 2 graines\n")
    rows, stats = [], {}
    for arm in arms:
        rs = by_arm.get(arm, [])
        if not rs:
            continue
        tv = [f(r["test_bpc"]) for r in rs]
        vv = [f(r["val_bpc"]) for r in rs]
        stats[arm] = {
            "test": mean(tv), "test_sd": sd(tv), "test_spread": max(tv) - min(tv),
            "val": mean(vv), "params": int(float(rs[0]["params_total"])),
            "lam": rs[0]["lam"], "n": len(rs),
        }
        rows.append([arm, stats[arm]["params"], f"{stats[arm]['val']:.4f}",
                     f"{stats[arm]['test']:.4f} ± {stats[arm]['test_sd']:.4f}",
                     f"{stats[arm]['test_spread']:.4f}", stats[arm]["lam"], stats[arm]["n"]])
    L.append(md(["bras", "params total", "val bpc", "test bpc", "étendue graines", "λ", "graines"], rows))

    L.append("\n## (3) Visée à plusieurs horizons (segments de 8 tokens)\n")
    rows = []
    for arm in ("aux_sh", "inject"):
        for hz in (1, 4, 8):
            rs = [r for r in hor if r["arm"] == arm and int(r["horizon"]) == hz]
            if not rs:
                continue
            cp = mean([f(r["cos_pred"]) for r in rs])
            cc = mean([f(r["cos_copy"]) for r in rs])
            rows.append([arm, hz, f"{cp:.4f}", f"{cc:.4f}", f"{cp - cc:+.4f}"])
    L.append(md(["bras", "horizon", "cos(prédiction, cible)", "cos(copie naïve, cible)", "écart"], rows))

    L.append("\n## (4) Coût\n")
    rows = []
    for arm in arms:
        rs = [r for r in cost if r["arm"] == arm]
        if not rs:
            continue
        rows.append([arm, int(float(rs[0]["params_total"])),
                     f"{mean([f(r['sec_per_step']) for r in rs]):.3f}",
                     f"{mean([f(r['total_sec']) for r in rs]) / 60:.1f}",
                     f"{mean([f(r['max_rss_mb']) for r in rs]):.0f}"])
    L.append(md(["bras", "params total", "s/pas", "min/run", "RSS max (MB)"], rows))

    # ---------- written criterion ----------
    L.append("\n## (5) Critère écrit d'avance\n")
    base = stats.get("base_wide", {})
    rows = []
    verdicts = {}
    for arm in ("aux_sh", "inject"):
        s = stats.get(arm)
        if not s or not base:
            continue
        gain = base["test"] - s["test"]
        rk = mean([f(r["eff_rank_ratio_target"]) for r in rank
                   if r["arm"] == arm and int(r["step"]) == max(
                       int(x["step"]) for x in rank if x["arm"] == arm)])
        h4 = [r for r in hor if r["arm"] == arm and int(r["horizon"]) == 4]
        h4_delta = mean([f(r["cos_pred"]) - f(r["cos_copy"]) for r in h4])
        c1 = gain >= 0.05
        c2 = rk >= 0.25
        c3 = h4_delta > 0
        c4 = s["test_spread"] < gain
        ok = c1 and c2 and c3 and c4
        verdicts[arm] = ok
        rows.append([
            arm, f"{gain:+.4f}", "OK" if c1 else "NON", f"{rk:.3f}", "OK" if c2 else "NON",
            f"{h4_delta:+.4f}", "OK" if c3 else "NON", f"{s['test_spread']:.4f}",
            "OK" if c4 else "NON", "RETENUE" if ok else "REJETÉE",
        ])
    L.append(md(["bras", "gain vs base_wide", "≥0,05", "rang final", "≥0,25",
                 "visée h4 − copie", ">0", "étendue graines", "< gain", "verdict"], rows))
    final = "RETENUE" if any(verdicts.values()) else "REJETÉE"
    L.append(f"\n**Verdict de la piste : {final}.**")

    text = "\n".join(L)
    with open(os.path.join(RES, "summary_pass2.md"), "w", encoding="utf-8") as fh:
        fh.write(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
