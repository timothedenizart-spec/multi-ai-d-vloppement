"""Rebuild the task-3 eval table from the per-job logs.

train.py names its CSV by model+seed+tag, so conv200 and conv400 (both "conv") overwrote each
other. The logs are named by job (D_conv200_s0.log ...), so they are unambiguous: rebuild from
them. Emits csv/eval_<job>_R10.csv with model = job prefix (conv200, conv400, gru200, attn200).
"""
import csv
import glob
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
LOGS = os.path.join(ROOT, "logs")
CSVD = os.path.join(ROOT, "csv")

EVAL = re.compile(r"^\s+(\d+)s eval: bpc=([0-9.]+)")
PARAMS = re.compile(r"params=(\d+)")


def main():
    jobs = {}
    for f in sorted(glob.glob(os.path.join(LOGS, "D_*_s*.log"))):
        name = os.path.basename(f)[:-4]                      # D_conv200_s0
        model, seed = name[2:].rsplit("_s", 1)
        rows, params, cps, flops_tok, steps = [], None, None, None, None
        for line in open(f, errors="replace"):
            m = EVAL.match(line)
            if m:
                rows.append((int(m.group(1)), float(m.group(2))))
            if params is None and (m2 := PARAMS.search(line)):
                params = int(m2.group(1))
            if line.startswith("{"):
                try:
                    s = json.loads(line)
                    params = s.get("params", params)
                    cps = s.get("chars_per_s")
                    flops_tok = s.get("flops_per_token")
                    steps = s.get("steps")
                except json.JSONDecodeError:
                    pass
        if not rows:
            print("skip (no eval)", name)
            continue
        jobs.setdefault(model, []).append((int(seed), rows, params, cps, flops_tok, steps))

    for model, runs in jobs.items():
        for seed, rows, params, cps, flops_tok, steps in runs:
            out = os.path.join(CSVD, f"eval_{model}_s{seed}_R10.csv")
            with open(out, "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=["model", "seed", "tag", "params", "budget_min",
                                                   "eval_at_s", "cpu_s", "val_bpc", "chars_per_s",
                                                   "cum_flops", "step"])
                w.writeheader()
                for t, b in rows:
                    flops = (flops_tok or 0) * 3 * 16384 * ((steps or 1) * t / max(rows[-1][0], 1))
                    w.writerow(dict(model=model, seed=seed, tag="R10", params=params, budget_min=10.0,
                                    eval_at_s=t, cpu_s=t, val_bpc=b, chars_per_s=cps or 0,
                                    cum_flops=f"{flops:.4e}",
                                    step=int((steps or 0) * t / max(rows[-1][0], 1))))
            print(f"{model} s{seed}: params={params} cps={cps} evals={rows}")


if __name__ == "__main__":
    main()
