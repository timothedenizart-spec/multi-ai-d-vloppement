"""Independent re-check of assemblage-v6 published statistics from JSON files.

Recomputes means/std, paired t-tests with scipy, task2 ablations, task3 curves
and peak RSS from the committed JSON files. Writes mesures/stats_recompute.json.
"""
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

REPO = Path(__file__).resolve().parents[3]
V6 = REPO / "agents" / "assemblage-v6"
V5 = REPO / "agents" / "assemblage-v5"
OUT = Path(__file__).resolve().parents[1] / "mesures" / "stats_recompute.json"
KEYS = ("test_bpc_large", "test_bpc_ext", "val_bpc_full", "val_bpc_sub256", "test_bpc_e10")


def row_v5(arm, seed):
    d = json.load(open(V5 / "mesures" / f"arm_{arm}_s{seed}.json", encoding="utf-8"))
    f = d["final"]
    ext = json.load(open(V6 / "mesures" / f"testext_v5_{arm}_s{seed}.json", encoding="utf-8"))
    return {"seed": seed, **{k: f.get(k) for k in KEYS}, "test_bpc_ext": ext["test_bpc_ext"],
            "params": d["params"], "totals": d["totals"]}


def row_v6(arm, seed, prefix="arm"):
    d = json.load(open(V6 / "mesures" / f"{prefix}_{arm}_s{seed}.json", encoding="utf-8"))
    f = d["final"]
    return {"seed": seed, **{k: f.get(k) for k in KEYS}, "params": d["params"], "totals": d["totals"]}


def paired(xs, ys):
    a = np.array(xs, dtype=float)
    b = np.array(ys, dtype=float)
    d = a - b
    n = len(d)
    mean = float(d.mean())
    sd0 = float(d.std(ddof=0))
    sd1 = float(d.std(ddof=1))
    se = sd1 / math.sqrt(n)
    t = mean / se
    p = float(2 * stats.t.sf(abs(t), n - 1))
    p_scipy = float(stats.ttest_rel(a, b).pvalue)
    return mean, sd0, sd1, se, int((d < 0).sum()), t, p, p_scipy


def get_ten(arm):
    return [row_v5(arm, s) for s in range(5)] + [row_v6(arm, s) for s in range(5, 10)]


def main():
    res = json.load(open(V6 / "mesures" / "resume_v6.json", encoding="utf-8"))
    out = {"summary10": {}, "comparisons10": {}, "task2": {}, "task3": {}, "checks": {}}
    arms = {a: get_ten(a) for a in ("ctrl", "b", "d")}
    for a, rows in arms.items():
        for k in KEYS:
            vals = np.array([r[k] for r in rows])
            out["summary10"].setdefault(a, {})[k] = {
                "mean": float(vals.mean()), "std0": float(vals.std(ddof=0)),
                "std1": float(vals.std(ddof=1)),
                "resume_mean": res["summary10"][a][k]["mean"],
                "resume_std": res["summary10"][a][k]["std"],
            }
    for name, x, y in (("b_minus_ctrl", "b", "ctrl"), ("d_minus_ctrl", "d", "ctrl"),
                       ("d_minus_b", "d", "b")):
        for k in KEYS:
            vals = paired([r[k] for r in arms[x]], [r[k] for r in arms[y]])
            out["comparisons10"].setdefault(name, {})[k] = {
                "mean": vals[0], "std0": vals[1], "std1": vals[2], "se": vals[3],
                "wins": vals[4], "t": vals[5], "p": vals[6], "p_scipy": vals[7],
                "resume_mean": res["comparisons10"][name][k]["mean"],
                "resume_se": res["comparisons10"][name][k]["se"],
                "resume_p": res["comparisons10"][name][k]["p_value_two_sided"],
                "per_seed": [{"seed": rx["seed"], "delta": rx[k] - ry[k]}
                             for rx, ry in zip(arms[x], arms[y])],
            }
    out["split"] = {}
    for label, lo, hi in (("seeds_0_4", 0, 5), ("seeds_5_9", 5, 10)):
        out["split"][label] = {}
        for k in ("test_bpc_large", "test_bpc_ext", "val_bpc_full"):
            dx = [r[k] for r in arms["d"] if lo <= r["seed"] < hi]
            bx = [r[k] for r in arms["b"] if lo <= r["seed"] < hi]
            vals = paired(dx, bx)
            out["split"][label][k] = {"mean": vals[0], "se": vals[3], "wins": vals[4],
                                      "p": vals[6], "p_scipy": vals[7]}
    ref3 = {a: [r for r in arms[a] if r["seed"] in (0, 1, 2)] for a in ("ctrl", "b", "d")}
    out["task2"]["reference"] = {a: {k: float(np.mean([r[k] for r in rows])) for k in KEYS}
                                for a, rows in ref3.items()}
    for arm in ("d_nokey", "d_nomem", "d_mlp", "w8", "w96", "w384"):
        rows = [row_v6(arm, s) for s in (0, 1, 2)]
        out["task2"][arm] = {"means": {k: float(np.mean([r[k] for r in rows])) for k in KEYS},
                             "params": rows[0]["params"]}
        for k in ("test_bpc_large", "test_bpc_ext", "val_bpc_full"):
            vals = paired([r[k] for r in rows], [r[k] for r in ref3["d"]])
            out["task2"][arm][f"vs_d_{k}"] = {
                "mean": vals[0], "se": vals[3], "wins": vals[4], "t": vals[5],
                "p": vals[6], "p_scipy": vals[7]}
    w96 = [row_v6("w96", s) for s in (0, 1, 2)]
    out["task2"]["w96_vs_b"] = {}
    for k in ("test_bpc_large", "test_bpc_ext", "val_bpc_full"):
        vals = paired([r[k] for r in w96], [r[k] for r in ref3["b"]])
        out["task2"]["w96_vs_b"][k] = {"mean": vals[0], "se": vals[3], "wins": vals[4],
                                      "p": vals[6], "p_scipy": vals[7]}
    t3 = {}
    for arm in ("b", "d"):
        rows = [row_v6(arm, s, prefix="ext") for s in (0, 1, 2)]
        t3[arm] = {"means": {k: float(np.mean([r[k] for r in rows])) for k in KEYS},
                   "val_full_each": [r["val_bpc_full"] for r in rows]}
        v5rows = [row_v5(arm, s) for s in (0, 1, 2)]
        t3[arm]["delta_vs_800_large"] = [r["test_bpc_large"] - q["test_bpc_large"]
                                          for r, q in zip(rows, v5rows)]
    for k in KEYS:
        vals = paired([row_v6("d", s, prefix="ext")[k] for s in (0, 1, 2)],
                      [row_v6("b", s, prefix="ext")[k] for s in (0, 1, 2)])
        t3.setdefault("d_minus_b_2000", {})[k] = {
            "mean": vals[0], "se": vals[3], "wins": vals[4], "t": vals[5],
            "p": vals[6], "p_scipy": vals[7]}
    out["task3"] = t3

    max_diff = 0.0
    for a in out["comparisons10"]:
        for v in out["comparisons10"][a].values():
            max_diff = max(max_diff, abs(v["mean"] - v["resume_mean"]),
                           abs(v["se"] - v["resume_se"]), abs(v["p"] - v["resume_p"]))
    for s in out["summary10"].values():
        for v in s.values():
            max_diff = max(max_diff, abs(v["mean"] - v["resume_mean"]),
                           abs(v["std0"] - v["resume_std"]))
    out["checks"]["max_abs_diff_vs_resume_v6"] = max_diff
    out["checks"]["all_p_match_scipy"] = all(
        abs(v["p"] - v["p_scipy"]) < 1e-12
        for a in out["comparisons10"].values() for v in a.values())
    peaks, peaks_proc = [], []
    for p in sorted((V6 / "mesures").glob("*.json")):
        tot = (json.load(open(p, encoding="utf-8")).get("totals") or {})
        if "peak_rss_gib" in tot:
            peaks.append((float(tot["peak_rss_gib"]), p.name))
        if "peak_rss_gib_proc" in tot:
            peaks_proc.append((float(tot["peak_rss_gib_proc"]), p.name))
    out["checks"]["max_peak_rss_gib_guard"] = max(peaks) if peaks else None
    out["checks"]["max_peak_rss_gib_proc"] = max(peaks_proc) if peaks_proc else None
    # d_nokey vs d_mlp direct paired comparison (best-arm wording check)
    out["task2"]["d_nokey_vs_d_mlp"] = {}
    for k in ("test_bpc_large", "test_bpc_ext", "val_bpc_full"):
        x = [row_v6("d_nokey", s)[k] for s in (0, 1, 2)]
        y = [row_v6("d_mlp", s)[k] for s in (0, 1, 2)]
        vals = paired(x, y)
        out["task2"]["d_nokey_vs_d_mlp"][k] = {"mean": vals[0], "se": vals[3],
                                                "wins": vals[4], "p": vals[6]}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out["checks"], ensure_ascii=False, indent=2))
    for name in ("b_minus_ctrl", "d_minus_ctrl", "d_minus_b"):
        for k in ("test_bpc_large", "test_bpc_ext"):
            v = out["comparisons10"][name][k]
            print(f"{name:14s} {k:15s} mean {v['mean']:+.6f} se {v['se']:.6f} "
                  f"{v['wins']}/10 t {v['t']:.2f} p {v['p']:.6g}")
    for arm in ("d_nokey", "d_nomem", "d_mlp", "w8", "w96", "w384"):
        e = out["task2"][arm]
        vl, ve = e["vs_d_test_bpc_large"], e["vs_d_test_bpc_ext"]
        print(f"{arm:8s} large {vl['mean']:+.6f} se {vl['se']:.6f} {vl['wins']}/3 p {vl['p']:.4f} | "
              f"ext {ve['mean']:+.6f} se {ve['se']:.6f} {ve['wins']}/3 p {ve['p']:.4f} | "
              f"total {e['params']['total']}")
    print("d_nokey-d_mlp", {k: round(v["mean"], 6) for k, v in
                            out["task2"]["d_nokey_vs_d_mlp"].items()},
          {k: round(v["p"], 4) for k, v in out["task2"]["d_nokey_vs_d_mlp"].items()})
    print("task3 d-b 2000", {k: {kk: round(vv, 6) if isinstance(vv, float) else vv
                                 for kk, vv in v.items()}
                             for k, v in out["task3"]["d_minus_b_2000"].items()
                             if k in ("test_bpc_large", "test_bpc_ext", "val_bpc_full")})


if __name__ == "__main__":
    main()
