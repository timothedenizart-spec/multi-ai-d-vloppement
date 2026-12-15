#!/usr/bin/env python3
"""Time-to-target and per-group means from runs/*/eval.csv + summary."""
import csv, glob, json, os, statistics, sys


def series(d):
    s = json.load(open(f"{d}/summary.json"))
    pts = []
    for row in csv.DictReader(open(f"{d}/eval.csv")):
        t = float(row["t_s"])
        pts.append((t, int(row["chars"]), float(row["bpc"]),
                    float(row["bpc_ema"]) if row["bpc_ema"] else None))
    pts.sort()
    return s, pts


def time_to(pts, target, ema=False):
    """Linear interpolation of the first crossing of target bpc."""
    idx = 3 if ema else 2
    prev = None
    for p in pts:
        v = p[idx]
        if v is None:
            continue
        if v <= target:
            if prev is None:
                return p[0]
            t0, v0 = prev[0], prev[idx]
            return t0 + (v0 - target) * (p[0] - t0) / (v0 - v)
        prev = p
    return None


def main(prefixes):
    rows = []
    for d in sorted(glob.glob("runs/*/")):
        if not os.path.exists(d + "summary.json"):
            continue
        s, pts = series(d[:-1])
        rows.append(dict(name=s["name"], steps=s["steps"], chars=s["chars"],
                         cps=s["chars_per_s"], bpc=s["bpc_end"], bpc_ema=s["bpc_ema_end"],
                         t250=time_to(pts, 2.50), t230=time_to(pts, 2.30),
                         t250e=time_to(pts, 2.50, True), t230e=time_to(pts, 2.30, True)))
    for pre in prefixes:
        sel = [r for r in rows if r["name"].startswith(pre)]
        if not sel:
            continue
        print(f"\n== {pre}  (n={len(sel)})")
        print(f"{'name':24s} {'chars':>9s} {'c/s':>7s} {'bpc':>7s} {'ema':>7s} "
              f"{'t->2.50':>8s} {'t->2.30':>8s} {'tE->2.50':>9s} {'tE->2.30':>9s}")
        for r in sorted(sel, key=lambda r: r["name"]):
            f = lambda x: "-" if x is None else f"{x:.0f}"
            print(f"{r['name']:24s} {r['chars']:9d} {r['cps']:7.0f} {r['bpc']:7.4f} "
                  f"{(r['bpc_ema'] or 0):7.4f} {f(r['t250']):>8s} {f(r['t230']):>8s} "
                  f"{f(r['t250e']):>9s} {f(r['t230e']):>9s}")
        g = lambda k: [r[k] for r in sel if r[k] is not None]
        for k in ("bpc", "bpc_ema"):
            v = g(k)
            print(f"  mean {k}={statistics.mean(v):.4f} sd={statistics.pstdev(v):.4f} min={min(v):.4f}")


if __name__ == "__main__":
    main(sys.argv[1:] or ["f1_"])
