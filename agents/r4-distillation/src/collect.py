#!/usr/bin/env python3
"""Aggregate the run JSONs into a markdown table (mean +- sd over seeds)."""
import glob
import json
import statistics as st

rows = []
for f in sorted(glob.glob("results/recherche/distillation/*.json")):
    r = json.load(open(f))
    rows.append(r)

groups = {}
for r in rows:
    key = r["name"].rsplit("_s", 1)[0] if "_s" in r["name"] else r["name"]
    groups.setdefault(key, []).append(r)

print("| arm | params | seeds | budget (min) | steps | chars/s | bpc final | bpc @1min | bpc @3min | bpc @10min |")
print("|---|---|---|---|---|---|---|---|---|---|")
for k, rs in groups.items():
    def m(f):
        v = [r[f] for r in rs if r.get(f) is not None]
        return f"{st.mean(v):.3f}" + (f" +-{st.stdev(v):.3f}" if len(v) > 1 else "") if v else "-"
    print(f"| {k} | {rs[0]['params']} | {len(rs)} | {rs[0]['budget_min']} | "
          f"{int(st.mean([r['steps'] for r in rs]))} | {m('chars_per_s')} | {m('bpc_final')} | "
          f"{m('bpc_at_60s')} | {m('bpc_at_180s')} | {m('bpc_at_600s')} |")
