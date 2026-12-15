"""Run the comparison plan, one heavy run at a time, appending rows to results/*.csv."""

import argparse
import csv
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from pulse.train import Config, run

ROOT = os.path.join(os.path.dirname(__file__), "..")
PREP = os.path.join(ROOT, "data", "prepared")
RES = os.path.join(ROOT, "results")
RUNS = os.path.join(RES, "runs")


def append_rows(path, rows):
    if not rows:
        return
    exists = os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        if not exists:
            w.writeheader()
        for r in rows:
            w.writerow(r)


def done_keys(path):
    if not os.path.exists(path):
        return set()
    with open(path, encoding="utf-8") as f:
        return {
            (r["tag"], r["arm"], r["seed"], r.get("lam", "0"))
            for r in csv.DictReader(f)
        }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", default="all",
                    choices=["main", "shared", "lambda", "repair", "all"])
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--max-seconds", type=float, default=1150.0)
    ap.add_argument("--suite-deadline-min", type=float, default=95.0)
    ap.add_argument("--lam", type=float, default=0.5)
    ap.add_argument("--lambdas", type=float, nargs="+", default=[0.1, 1.0, 2.0])
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    os.makedirs(RUNS, exist_ok=True)
    plan = []
    if args.plan in ("main", "all"):
        for arm in ("base", "base_wide", "aux", "inject"):
            for seed in args.seeds:
                plan.append(Config(arm=arm, seed=seed, steps=args.steps,
                                   lam=args.lam, tag="main",
                                   max_seconds=args.max_seconds))
    if args.plan in ("shared", "all"):
        # `aux_sh`: the JEPA encoder reads the LM hidden states, so the latent loss
        # really backpropagates into the language model (`aux` does not: it is decoupled).
        for seed in args.seeds:
            plan.append(Config(arm="aux_sh", seed=seed, steps=args.steps,
                               lam=args.lam, tag="main", max_seconds=args.max_seconds))
    if args.plan in ("repair", "all"):
        # pass 2: collapse repair, three arms only, lambda = 0.1
        for arm in ("base_wide", "aux_sh", "inject"):
            for seed in args.seeds:
                plan.append(Config(arm=arm, seed=seed, steps=args.steps, lam=0.1,
                                   tag="repair", max_seconds=args.max_seconds))
    if args.plan in ("lambda", "all"):
        for lam in args.lambdas:
            plan.append(Config(arm="aux_sh", seed=0, steps=args.steps, lam=lam,
                               tag="lambda", max_seconds=args.max_seconds))

    lang_csv = os.path.join(RES, "language.csv")
    done = set() if args.force else done_keys(lang_csv)
    t0 = time.time()
    skipped = []
    for cfg in plan:
        key = (cfg.tag, cfg.arm, cfg.seed, str(cfg.lam))
        if key in done:
            print(f"skip {key} (already in language.csv)")
            continue
        elapsed_min = (time.time() - t0) / 60.0
        if elapsed_min > args.suite_deadline_min:
            skipped.append(key)
            continue
        out = run(cfg, PREP, RUNS)
        append_rows(lang_csv, [out["language"]])
        append_rows(os.path.join(RES, "representation.csv"), [out["representation"]])
        append_rows(os.path.join(RES, "cost.csv"), [out["cost"]])
        append_rows(os.path.join(RES, "collapse.csv"), out["collapse"])
        append_rows(os.path.join(RES, "rank_curve.csv"), out["rank_curve"])
        append_rows(os.path.join(RES, "horizon.csv"), out["horizon"])
        with open(os.path.join(RES, "suite_log.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps({"run_id": out["run_id"],
                                "elapsed_min": round((time.time() - t0) / 60, 2)}) + "\n")

    print(f"suite finished in {(time.time()-t0)/60:.1f} min; skipped: {skipped}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
