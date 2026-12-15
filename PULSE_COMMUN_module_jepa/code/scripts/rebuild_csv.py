"""Rebuild results/*.csv from results/runs/*.json (single source of truth per run)."""

import csv
import glob
import json
import os

ROOT = os.path.join(os.path.dirname(__file__), "..")
RES = os.path.join(ROOT, "results")
RUNS = os.path.join(RES, "runs")

FAMILIES = {
    "language": "language.csv",
    "representation": "representation.csv",
    "cost": "cost.csv",
    "rank_curve": "rank_curve.csv",
    "horizon": "horizon.csv",
}


def main():
    runs = []
    for path in sorted(glob.glob(os.path.join(RUNS, "*.json"))):
        with open(path, encoding="utf-8") as f:
            runs.append(json.load(f))
    for key, name in FAMILIES.items():
        rows = []
        for r in runs:
            val = r.get(key)
            if isinstance(val, list):
                rows.extend(val)
            elif isinstance(val, dict):
                rows.append(val)
        if not rows:
            continue
        fields = []
        for r in rows:
            for k in r:
                if k not in fields:
                    fields.append(k)
        with open(os.path.join(RES, name), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields, restval="", extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
        print(f"{name}: {len(rows)} rows")
    coll = []
    for r in runs:
        coll.extend(r.get("collapse", []))
    if coll:
        fields = []
        for r in coll:
            for k in r:
                if k not in fields:
                    fields.append(k)
        with open(os.path.join(RES, "collapse.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields, restval="", extrasaction="ignore")
            w.writeheader()
            w.writerows(coll)
        print(f"collapse.csv: {len(coll)} rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
