"""Run the six phase-2 selection arms and write one CSV per metric family."""
import argparse
import csv
import json
import os

import torch

from pulse.phase2 import ARMS2, run_arm2

FIELDS = {
    "summary_v2": ["run_id", "arm", "seed", "h_final", "params", "wall_s",
                   "phase2_acc", "phase1_retention", "router_acc",
                   "ms_per_step", "frac_params", "frac_neurons", "grown_p2",
                   "rss_mb"],
    "phase2_tasks": ["run_id", "arm", "seed", "task", "name", "train_acc", "test_acc",
                     "steps", "attempts", "grown", "neurons", "trainable",
                     "frac_neurons", "frac_params", "sec_per_step"],
    "retention_v2": ["run_id", "arm", "seed", "task", "name", "phase", "acc"],
    "router_v2": ["run_id", "arm", "seed", "router_acc", "pair", "pair_acc"],
    "costs_v2": ["run_id", "arm", "seed", "params", "ms_per_step", "rss_mb", "wall_s",
                 "h_final"],
    "curves_v2": ["run_id", "arm", "seed", "task", "step", "acc"],
}


def main():
    torch.set_num_threads(1)
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--arms", nargs="+", default=[a.name for a in ARMS2])
    ap.add_argument("--out", default="results_v2")
    ap.add_argument("--tag", default="v2")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    writers = {}
    for k, fields in FIELDS.items():
        fh = open(os.path.join(args.out, f"{k}.csv"), "w", newline="")
        writers[k] = (fh, csv.DictWriter(fh, fields))
        writers[k][1].writeheader()

    by_name = {a.name: a for a in ARMS2}
    summary = []
    for seed in args.seeds:
        for name in args.arms:
            arm = by_name[name]
            print(f"[{args.tag}] arm={name} seed={seed}", flush=True)
            r = run_arm2(arm, seed, verbose=True)
            rid = r["run_id"]
            for row in r["rows1"] + r["rows2"]:
                writers["phase2_tasks"][1].writerow(dict(
                    run_id=rid, arm=name, seed=seed,
                    **{k: row[k] for k in FIELDS["phase2_tasks"] if k in row}))
            for row in r["retention"]:
                writers["retention_v2"][1].writerow(dict(run_id=rid, arm=name, seed=seed, **row))
            writers["router_v2"][1].writerow(dict(run_id=rid, arm=name, seed=seed,
                                                  router_acc=r["router_acc"],
                                                  pair="all", pair_acc=r["router_acc"]))
            for pair, v in r["pair_acc"].items():
                writers["router_v2"][1].writerow(dict(run_id=rid, arm=name, seed=seed,
                                                      router_acc=r["router_acc"],
                                                      pair=pair, pair_acc=v))
            ms = sum(x["sec_per_step"] * x["steps"] for x in r["rows2"]) / \
                sum(x["steps"] for x in r["rows2"]) * 1000
            writers["costs_v2"][1].writerow(dict(run_id=rid, arm=name, seed=seed,
                                                 params=r["params"], ms_per_step=round(ms, 4),
                                                 rss_mb=round(r["rss"], 1),
                                                 wall_s=round(r["wall"], 2),
                                                 h_final=r["h_final"]))
            for tid, curve in r["curves"].items():
                for step, a in curve:
                    writers["curves_v2"][1].writerow(dict(run_id=rid, arm=name, seed=seed,
                                                          task=tid, step=step, acc=a))
            p2 = sum(x["test_acc"] for x in r["rows2"]) / len(r["rows2"])
            p1ret = sum(x["acc"] for x in r["retention"] if x["phase"] == 1) / 8
            frac_params = sum(x["frac_params"] * x["steps"] for x in r["rows2"]) / \
                sum(x["steps"] for x in r["rows2"])
            frac_neurons = sum(x["frac_neurons"] * x["steps"] for x in r["rows2"]) / \
                sum(x["steps"] for x in r["rows2"])
            row = dict(run_id=rid, arm=name, seed=seed, h_final=r["h_final"],
                       params=r["params"], wall_s=round(r["wall"], 2),
                       phase2_acc=round(p2, 4), phase1_retention=round(p1ret, 4),
                       router_acc=round(r["router_acc"], 4), ms_per_step=round(ms, 4),
                       frac_params=round(frac_params, 4),
                       frac_neurons=round(frac_neurons, 4),
                       grown_p2=sum(x["grown"] for x in r["rows2"]),
                       rss_mb=round(r["rss"], 1))
            writers["summary_v2"][1].writerow(row)
            summary.append(row)
            print(f"  -> P2 acc={p2:.3f} P1 ret={p1ret:.3f} ms/pas={ms:.2f} "
                  f"params={frac_params:.2f} H={r['h_final']}", flush=True)

    for fh, _ in writers.values():
        fh.close()
    with open(os.path.join(args.out, "summary_v2.json"), "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
