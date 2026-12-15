"""Turn the run CSVs into the comparison table and the two curves (SVG, no deps)."""
import csv
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
CSVD = os.path.join(ROOT, "csv")

COLORS = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#8c564b", "#e377c2",
          "#17becf", "#bcbd22", "#7f7f7f", "#aec7e8", "#98df8a"]


def load(tag):
    runs = {}
    for f in sorted(glob.glob(os.path.join(CSVD, f"eval_*_{tag}.csv"))):
        rows = list(csv.DictReader(open(f)))
        if not rows:
            continue
        key = rows[0]["model"] + ("_s" + rows[0]["seed"] if len({r["seed"] for r in rows}) else "")
        pts = []
        for r in rows:
            pts.append((float(r["cpu_s"]), float(r["cum_flops"]), float(r["val_bpc"])))
        runs[key] = dict(model=rows[0]["model"], seed=int(rows[0]["seed"]), params=int(rows[0]["params"]),
                         chars_per_s=float(rows[-1]["chars_per_s"]), pts=pts,
                         steps=int(rows[-1]["step"]))
    return runs


def at(pts, t, key=0):
    """bpc at the eval closest to t seconds."""
    best = min(pts, key=lambda p: abs(p[key] - t))
    return best[2]


def table_md(runs, npts):
    head = ["modele"] + [f"bpc@{t//60}min" for t in npts] + ["car/s", "chars vus", "pas"]
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    order = sorted(runs.values(), key=lambda r: at(r["pts"], npts[-1]))
    for r in order:
        row = [r["model"]] + [f"{at(r['pts'], t):.3f}" for t in npts] + [
            f"{r['chars_per_s']:.0f}", str(r["steps"] * 16384), str(r["steps"])]
        out.append("| " + " | ".join(row) + " |")
    return "\n".join(out)


def svg(runs, xkey, fname, xlabel, xlog=True, order=None):
    pts_all = [p for r in runs.values() for p in r["pts"]]
    xs = [p[xkey] for p in pts_all]
    ys = [p[2] for p in pts_all]
    x0, x1 = min(xs), max(xs)
    y0, y1 = min(ys) - 0.1, max(ys) + 0.1
    import math

    def sx(v):
        if xlog:
            return 70 + (math.log(max(v, 1e-9)) - math.log(x0)) / (math.log(x1) - math.log(x0)) * 620
        return 70 + (v - x0) / (x1 - x0) * 620

    def sy(v):
        return 420 - (v - y0) / (y1 - y0) * 340

    W, H = 760, 480
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" font-family="monospace" font-size="11">',
         f'<rect width="{W}" height="{H}" fill="white"/>',
         f'<line x1="70" y1="420" x2="700" y2="420" stroke="#333"/>',
         f'<line x1="70" y1="70" x2="70" y2="420" stroke="#333"/>',
         f'<text x="70" y="{H-12}">{xlabel}</text>',
         f'<text x="8" y="80" transform="rotate(-90 8,80)">bpc validation</text>']
    for i in range(6):
        yy = y0 + (y1 - y0) * i / 5
        s.append(f'<line x1="70" y1="{sy(yy):.1f}" x2="700" y2="{sy(yy):.1f}" stroke="#eee"/>')
        s.append(f'<text x="30" y="{sy(yy)+4:.1f}">{yy:.2f}</text>')
    for i in range(5):
        xx = math.exp(math.log(x0) + (math.log(x1) - math.log(x0)) * i / 4) if xlog else x0 + (x1 - x0) * i / 4
        s.append(f'<text x="{sx(xx)-10:.1f}" y="436">{xx:.0f}</text>')
        s.append(f'<line x1="{sx(xx):.1f}" y1="70" x2="{sx(xx):.1f}" y2="420" stroke="#eee"/>')
    names = order or sorted(runs)
    for i, name in enumerate(names):
        r = runs[name]
        if not r["pts"]:
            continue
        pts = sorted(r["pts"], key=lambda p: p[xkey])
        d = " ".join(f"{sx(p[xkey]):.1f},{sy(p[2]):.1f}" for p in pts)
        c = COLORS[i % len(COLORS)]
        s.append(f'<polyline points="{d}" fill="none" stroke="{c}" stroke-width="2"/>')
        for p in pts:
            s.append(f'<circle cx="{sx(p[xkey]):.1f}" cy="{sy(p[2]):.1f}" r="2.5" fill="{c}"/>')
        s.append(f'<text x="710" y="{84+i*16}" fill="{c}">{r["model"]}</text>')
    s.append("</svg>")
    open(fname, "w").write("\n".join(s))


if __name__ == "__main__":
    tag = sys.argv[1] if len(sys.argv) > 1 else "A10"
    runs = load(tag)
    if not runs:
        print("no runs for tag", tag, "->", sorted(glob.glob(os.path.join(CSVD, "eval_*.csv")))[:5])
        sys.exit(1)
    for k, r in runs.items():
        r["flops_per_token"] = r["pts"][-1][1] / max(r["steps"] * 16384 * 3, 1)
    npts = [int(x) for x in (sys.argv[2].split(",") if len(sys.argv) > 2 else [60, 180, 600])]
    print(table_md(runs, npts))
    print()
    for r in runs.values():
        print(f"{r['model']:10s} flops/token={r['flops_per_token']:.0f}")
    order = sorted(runs, key=lambda k: at(runs[k]["pts"], npts[-1]))
    os.makedirs(os.path.join(ROOT, "figs"), exist_ok=True)
    svg(runs, 0, os.path.join(ROOT, "figs", "bpc_vs_cpu.svg"), "temps CPU (s)", True, order)
    svg(runs, 1, os.path.join(ROOT, "figs", "bpc_vs_flops.svg"), "FLOPs cumules estimes", True, order)
    with open(os.path.join(ROOT, "csv", f"table_{tag}.json"), "w") as f:
        json.dump({k: {kk: vv for kk, vv in v.items() if kk != "pts"} | {"bpc@60": at(v["pts"], 60),
                   "bpc@180": at(v["pts"], 180), "bpc@600": at(v["pts"], 600)} for k, v in runs.items()}, f, indent=1)
