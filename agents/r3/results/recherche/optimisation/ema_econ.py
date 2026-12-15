#!/usr/bin/env python3
"""EMA economics: how much training time the averaged weights are worth.

For each run: find the time t' where the *raw* weights have the same bpc as the
*EMA* weights at the end of the run. Delta = t_end - t' is the time EMA saves.
"""
import csv, glob, json, sys


def load(d):
    s = json.load(open(f"{d}/summary.json"))
    pts = []
    for r in csv.DictReader(open(f"{d}/eval.csv")):
        pts.append(dict(t=float(r["t_s"]), bpc=float(r["bpc"]),
                        ema=float(r["bpc_ema"]) if r["bpc_ema"] else None,
                        step=int(r["step"]), chars=int(r["chars"])))
    pts = [p for p in pts if p["t"] > 0]
    pts.sort(key=lambda p: p["t"])
    return s, pts


def cross(pts, target, key="bpc"):
    prev = None
    for p in pts:
        v = p[key]
        if v is None:
            continue
        if v <= target:
            if prev is None:
                return p["t"]
            return prev["t"] + (prev[key] - target) * (p["t"] - prev["t"]) / (prev[key] - v)
        prev = p
    return None


def main(prefix):
    print(f"{'run':22s} {'steps':>6s} {'raw_end':>8s} {'ema_end':>8s} {'gain':>7s} "
          f"{'t_raw_to_ema_end':>17s} {'saved_s':>8s}")
    rows = []
    for d in sorted(glob.glob(f"runs/{prefix}*/")):
        try:
            s, pts = load(d[:-1])
        except FileNotFoundError:
            continue
        if not pts or pts[-1]["ema"] is None:
            continue
        tgt = pts[-1]["ema"]
        t = cross(pts, tgt)
        saved = None if t is None else pts[-1]["t"] - t
        rows.append(dict(name=s["name"], steps=s["steps"], raw=s["bpc_end"],
                         ema=s["bpc_ema_end"], t_raw=t, saved=saved))
        print(f"{s['name']:22s} {s['steps']:6d} {s['bpc_end']:8.4f} {s['bpc_ema_end']:8.4f} "
              f"{s['bpc_end']-s['bpc_ema_end']:+7.4f} "
              f"{('-' if t is None else f'{t:.0f}'):>17s} "
              f"{('-' if saved is None else f'{saved:.0f}'):>8s}")
    return rows


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "t3_")
