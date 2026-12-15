#!/usr/bin/env python3
"""Run a list of configs (one JSON object per line) on one worker.

Usage: run_grid.py <configs.jsonl> <totals.csv> [--skip-existing]
"""
import json, os, sys, traceback
from bench_lib import run

OUT = os.environ.get("RUNS_DIR", "runs")

def main():
    cfgs_path, totals = sys.argv[1], sys.argv[2]
    cfgs = [json.loads(l) for l in open(cfgs_path) if l.strip() and not l.startswith("#")]
    for c in cfgs:
        d = os.path.join(OUT, c["name"])
        if os.path.exists(os.path.join(d, "summary.json")):
            print("skip", c["name"], flush=True)
            continue
        try:
            r = run(c, OUT)
        except Exception:
            traceback.print_exc()
            continue
        with open(totals, "a") as f:
            f.write(json.dumps({k: r.get(k) for k in
                                ("name", "opt", "lr", "sched", "batch", "seq", "hid",
                                 "bf16", "compile", "threads", "ema", "wd", "params",
                                 "steps", "chars", "wall_s", "cpu_s", "chars_per_s",
                                 "bpc_end", "bpc_ema_end", "bpc_curve")}) + "\n")

if __name__ == "__main__":
    main()
