"""Phase 4 aggregation: paired bpc differences on the real PULSE socle (val, test40, large, ext).

Reads ../mesures/socle_adapter_eval_s*.json (3 seeds, 4 arms, 400 steps, frozen base).
Reference = ref4842 (48->4842->48, retrained 400 steps like other arms).
Writes ../mesures/synthese_socle.json. No machine-time fields.
"""
from __future__ import annotations

import glob
import json
import math
import os
import statistics

HERE = os.path.dirname(os.path.abspath(__file__))
MES = os.path.abspath(os.path.join(HERE, "..", "mesures"))
ARMS = ["ref4842", "dense134", "dense460", "moe6"]
BENCHES = ["val_full", "test40", "test_large", "test_ext"]


def main():
    files = sorted(glob.glob(os.path.join(MES, "socle_adapter_eval_s*.json")))
    evals = []
    for f in files:
        with open(f, encoding="utf-8") as fh:
            d = json.load(fh)
        if "benches" in d and all(b in d["benches"] for b in BENCHES):
            evals.append(d)
    evals.sort(key=lambda d: d["seed"])
    seeds = [d["seed"] for d in evals]
    print(f"seeds={seeds}")
    if not seeds:
        raise SystemExit("no complete eval files")

    # per-arm per-bench values and paired diffs (arm - ref4842, negative = arm better / lower bpc)
    summary = dict(phase="phase 4 - adaptateur etroit sur le vrai socle P.U.L.S.E.",
                   seeds=seeds, arms={a: {} for a in ARMS},
                   benches={b: {} for b in BENCHES}, paired={})
    for a in ARMS:
        for b in BENCHES:
            vals = [d["benches"][b][a] for d in evals]
            summary["arms"][a][b] = dict(mean=statistics.mean(vals),
                                         sd=statistics.stdev(vals) if len(vals) > 1 else 0.0,
                                         per_seed=vals)
    for a in ARMS:
        summary["arms"][a]["params"] = evals[0]["arms"][a]["params"]
        summary["arms"][a]["adapter_macs_per_token"] = evals[0]["arms"][a]["adapter_macs_per_token"]

    for a in ARMS:
        if a == "ref4842":
            continue
        for b in BENCHES:
            diffs = [d["benches"][b][a] - d["benches"][b]["ref4842"] for d in evals]
            n = len(diffs)
            mean = statistics.mean(diffs)
            sd = statistics.stdev(diffs) if n > 1 else 0.0
            se = sd / math.sqrt(n) if n > 0 else float("nan")
            wins = sum(x < -1e-12 for x in diffs)   # lower bpc is better
            ties = sum(abs(x) <= 1e-12 for x in diffs)
            summary["paired"][f"{a} - ref4842|{b}"] = dict(
                mean=mean, se=se, sd=sd, n=n, wins=wins, losses=n - wins - ties, ties=ties,
                per_seed=diffs)
    # criterion on test_ext
    crit = summary["paired"]["dense134 - ref4842|test_ext"]
    summary["criterion_dense134"] = dict(
        rule="dense134 ne perd pas plus de 0,005 bpc sur test_ext contre ref4842",
        diff_mean=crit["mean"], threshold=0.005, holds=bool(crit["mean"] <= 0.005),
        wins=crit["wins"], n=crit["n"], se=crit["se"],
    )
    summary["checkpoint_checks"] = [d.get("checkpoint_checks") for d in evals]
    # context: base_orig not present in summary arms; read from eval directly
    for b in BENCHES:
        bo = [d["benches"][b]["base_orig"] for d in evals]
        summary["benches"][b]["base_orig_mean"] = statistics.mean(bo)
        summary["benches"][b]["base_orig_per_seed"] = bo

    with open(os.path.join(MES, "synthese_socle.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    print("=== bpc (moy. +- sd ; plus bas = mieux) ===")
    for b in BENCHES:
        print(f"-- {b} (base_orig 2800 pas = {summary['benches'][b]['base_orig_mean']:.6f})")
        for a in ARMS:
            v = summary["arms"][a][b]
            print(f"   {a:9s} {v['mean']:.6f} +- {v['sd']:.6f}  per_seed={[round(x,6) for x in v['per_seed']]}")
    print("=== ecarts apparies (bras - ref4842 ; negatif = mieux) ===")
    for a in ARMS:
        if a == "ref4842":
            continue
        for b in BENCHES:
            v = summary["paired"][f"{a} - ref4842|{b}"]
            print(f"  {a:9s} {b:10s} {v['mean']:+.6f}  SE={v['se']:.6f}  "
                  f"gagne {v['wins']}/{v['n']}  per_seed={[round(x,6) for x in v['per_seed']]}")
    c = summary["criterion_dense134"]
    print(f"=== critere dense134 test_ext : ecart {c['diff_mean']:+.6f} "
          f"(<= +0,005 ? {c['holds']}) ; SE {c['se']:.6f} ; {c['wins']}/{c['n']} ===")
    print("-> synthese_socle.json")


if __name__ == "__main__":
    main()
