"""Aggregate the tour-3 eval CSVs: mean, sd, 95% CI per (model, split, lr, weights) at each
eval time. 95% CI uses the two-sided t value for n-1 degrees of freedom (hardcoded small table,
scipy is not installed)."""
import collections
import glob
import json
import math
import os
import re
import statistics as st

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
CSVD = os.path.join(ROOT, "csv")
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}


def rows():
    out = []
    for f in glob.glob(os.path.join(CSVD, "eval_*_T3.csv")):
        m = re.search(r"lr([0-9.]+)_s(\d+)", os.path.basename(f))
        for r in __import__("csv").DictReader(open(f)):
            if r.get("tag") != "T3":
                continue
            r["lr"], r["seed"] = m.group(1), m.group(2)
            out.append(r)
    return out


def ci(vals):
    n = len(vals)
    m = st.mean(vals)
    if n < 2:
        return m, 0.0, 0.0, n
    sd = st.stdev(vals)
    h = T95.get(n - 1, 1.96) * sd / math.sqrt(n)
    return m, sd, h, n


def main():
    g = collections.defaultdict(list)
    for r in rows():
        key = (r["model"], r["params"], r["split"], "lr"+r["lr"], r["weights"])
        t = int(float(r["eval_at_s"]))
        t = min((60, 120, 240, 600), key=lambda x: abs(x - t))   # fold the duplicate final eval
        g[key].append((t, float(r["val_bpc"]), r["seed"]))
    table = {}
    for key, v in sorted(g.items()):
        per = collections.defaultdict(list)
        seen = {}
        for t, bpc, seed in v:                 # last eval wins for a given seed
            seen[(t, seed)] = bpc
        for (t, _), bpc in sorted(seen.items()):
            per[t].append(bpc)
        table["|".join(map(str, key))] = {str(t): dict(zip(("mean", "sd", "ci95", "n"), ci(b)))
                                          for t, b in sorted(per.items())}
    json.dump(table, open(os.path.join(CSVD, "summary_T3.json"), "w"), indent=1)

    hdr = f"{'model':6s} {'params':>8s} {'split':5s} {'lr':4s} {'w':3s} " + \
          " ".join(f"{str(t)+'s':>22s}" for t in (60, 120, 240, 600))
    print(hdr)
    for key, per in table.items():
        model, params, split, lr, w = key.split("|")
        cells = []
        for t in ("60", "120", "240", "600"):
            c = per.get(t)
            cells.append(f"{c['mean']:.3f}±{c['ci95']:.3f}(n{c['n']})" if c else " " * 18)
        print(f"{model:6s} {params:>8s} {split:5s} {lr:4s} {w:3s} " + " ".join(f"{c:>22s}" for c in cells))


if __name__ == "__main__":
    main()
