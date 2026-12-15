#!/usr/bin/env python3
"""Aggregate tour-2 run JSONs into markdown tables (mean +- sd over seeds)."""
import glob
import json
import statistics as st

rows = [json.load(open(f)) for f in sorted(glob.glob("results/recherche/distillation-tour2/*.json"))]
groups = {}
for r in rows:
    groups.setdefault(r["name"].rsplit("_s", 1)[0], []).append(r)


def fmt(vals):
    if not vals:
        return "-"
    if len(vals) == 1:
        return f"{vals[0]:.4g}"
    return f"{st.mean(vals):.4f} +-{st.stdev(vals):.4f}"


print("| arm | params | seeds | steps | car/s | bpc | bpc@1min | bpc@3min | mots reels |")
print("|---|---|---|---|---|---|---|---|---|")


def val(rs, k):
    return [r[k] for r in rs if r.get(k) is not None]


for k, rs in groups.items():
    print(f"| {k} | {rs[0]['params']} | {len(rs)} | {fmt([float(r['steps']) for r in rs])} | "
          f"{fmt(val(rs, 'chars_per_s'))} | {fmt(val(rs, 'bpc_final'))} | "
          f"{fmt(val(rs, 'bpc_at_60s'))} | {fmt(val(rs, 'bpc_at_180s'))} | "
          f"{fmt(val(rs, 'word_realness'))} |")

core_min = sum(r["elapsed_s"] for r in rows) / 60
print(f"\nruns={len(rows)}  total run time summed = {core_min:.1f} core-min "
      f"(each run is 1 thread, so this is also machine-minutes)")
