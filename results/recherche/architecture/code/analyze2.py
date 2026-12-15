"""Round-2 analysis: 3-seed means with intervals, per task.

Reads csv/eval_*.csv (tags A10, B3, C10 for the byte corpus; X10 for the BPE cross-test;
D10 for the size sweep). With n=3 the interval is the min-max range, halved.
"""
import csv
import glob
import os
import statistics as st

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
CSVD = os.path.join(ROOT, "csv")


def by_model(tag, model_filter=None):
    """{(model, seed): [rows]}"""
    out = {}
    for f in glob.glob(os.path.join(CSVD, f"eval_*_{tag}.csv")):
        rows = list(csv.DictReader(open(f)))
        if not rows:
            continue
        m = rows[0]["model"]
        if model_filter and m not in model_filter:
            continue
        key = (m, int(rows[0]["params"]), int(rows[0]["seed"]))
        out.setdefault(key, []).extend(rows)
    return out


def bpc_at(rows, t):
    best = min(rows, key=lambda r: abs(float(r["eval_at_s"]) - t))
    if abs(float(best["eval_at_s"]) - t) > 12:
        return None
    return float(best["val_bpc"])


def agg(per_seed, t):
    v = [b for b in (bpc_at(rows, t) for rows in per_seed) if b is not None]
    if not v:
        return None
    if len(v) == 1:
        return dict(mean=v[0], half=0.0, n=1, vals=v)
    return dict(mean=st.mean(v), half=(max(v) - min(v)) / 2, n=len(v), vals=v)


def line(name, per_seed, npar, cps, times=(60, 180, 600)):
    cells = []
    for t in times:
        a = agg(per_seed, t)
        cells.append("--" if a is None else f"{a['mean']:.3f} +- {a['half']:.3f} (n={a['n']})")
    return f"| {name} | {npar} | " + " | ".join(cells) + f" | {cps} |"


def table(title, groups, times=(60, 180, 600)):
    hdr = " | ".join(f"bpc@{t//60}min" for t in times)
    print(f"\n{title}\n")
    print(f"| variante | params | {hdr} | octets/s |")
    print("|---" * (len(times) + 3) + "|")
    for name, per_seed, npar, cps in groups:
        print(line(name, per_seed, npar, cps))


def seeds_for(model, tags, params=None):
    rows = []
    for tag in tags:
        for (m, pp, s), r in by_model(tag).items():
            if (params and pp == params) or (m == model and params is None):
                rows.append(r)
    return rows


def cps_for(model, tag):
    best = None
    for f in glob.glob(os.path.join(CSVD, f"eval_*_{tag}.csv")):
        rows = list(csv.DictReader(open(f)))
        if rows and rows[0]["model"] == model:
            v = float(rows[-1]["chars_per_s"])
            best = v if best is None else min(best, v)
    return f"{best:.0f}" if best else "-"


if __name__ == "__main__":
    task = os.sys.argv[1] if len(os.sys.argv) > 1 else "1"

    if task == "1":
        g = []
        for m, p in (("conv", 101752), ("gru124", 124868), ("ssm", 101200), ("mix_cd", 108152)):
            per = seeds_for(m, ["A10", "C10"], p)
            g.append((m, per, p, cps_for(m, "C10")))
        table("Tache 1 — conv vs GRU vs ssm vs mix_cd, 1 M octets, AdamW, 3 graines", g)

    if task == "2":
        g = []
        for m, p in (("conv", 99448), ("gru", 99705)):
            per = seeds_for(m, ["X10"])
            g.append((m + " (BPE)", per, p, cps_for(m, "X10")))
        table("Tache 2 — cross-test 3 M chars + BPE 1024 + SGD 1,0/nesterov/cosinus/EMA", g)

    if task == "3":
        g = []
        for m, p in (("conv200", 204272), ("conv400", 400232), ("gru200", 202283), ("attn200", 196992)):
            per = [r for (mm, pp, s), r in by_model("R10").items() if mm == m]
            g.append((f"{m}", per, p, cps_for(m, "R10")))
        table("Tache 3 — conv 200k et 400k, GRU 200k, attention 200k, 3 graines (tag R10)", g)
