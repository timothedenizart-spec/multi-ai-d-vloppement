#!/usr/bin/env python3
"""Summarise runs/*/summary.json into a printable table."""
import glob, json, os, sys

def load():
    rows = []
    for p in sorted(glob.glob("runs/*/summary.json")):
        with open(p) as f:
            r = json.load(f)
        rows.append(r)
    return rows

def main(prefix=""):
    rows = [r for r in load() if r["name"].startswith(prefix)]
    if not rows:
        print("no runs for prefix", prefix); return
    print(f"{'name':26s} {'step':>6s} {'chars/s':>8s} {'bpc60':>7s} {'ema60':>7s} "
          f"{'bpc180':>7s} {'ema180':>7s} {'bpc600':>7s} {'ema600':>7s}")
    for r in sorted(rows, key=lambda r: (r.get("opt", ""), r.get("lr", 0), r["name"])):
        c = {e["t_s"]: e for e in r["bpc_curve"]}
        def g(t, k):
            e = c.get(t)
            if not e: return "   -   "
            v = e.get(k)
            return f"{v:7.4f}" if v is not None else "   -   "
        print(f"{r['name']:26s} {r['steps']:6d} {r['chars_per_s']:8.0f} "
              f"{g(60,'bpc')} {g(60,'bpc_ema')} {g(180,'bpc')} {g(180,'bpc_ema')} "
              f"{g(600,'bpc')} {g(600,'bpc_ema')}  end={r['bpc_end']:.4f}/{r['bpc_ema_end']}")

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "")
