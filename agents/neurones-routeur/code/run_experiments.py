"""Run the P.U.L.S.E. arms and write one CSV per metric family."""
import argparse
import csv
import json
import os

import torch

from pulse.harness import ArmCfg, run_arm
from pulse.tasks import build_tasks

ARMS = {
    "full":     ArmCfg("full"),
    "no_halo":  ArmCfg("no_halo", halo=0.0, attempts=6),
    "halo50":   ArmCfg("halo50", halo=0.5),
    "no_growth": ArmCfg("no_growth", growth=False, h_fixed=160, attempts=6),
    "no_comm":  ArmCfg("no_comm", comm=False),
    "mono":     ArmCfg("mono", growth=False, masked=False, comm=False, tag=False,
                       attempts=3, h_fixed=96),
}

FIELDS = {
    "learning": ["run_id", "arm", "seed", "task", "name", "train_acc", "test_acc",
                 "steps", "attempts", "neurons", "grown", "active", "active_frac",
                 "n_tags"],
    "retention": ["run_id", "arm", "seed", "task", "name", "acc_after", "acc_final", "drop"],
    "routing": ["run_id", "arm", "seed", "router_acc", "task", "name", "selected",
                "correct", "pipeline_acc", "n_tags"],
    "geometry": ["run_id", "arm", "seed", "task", "name", "mean_dist", "mean_p",
                 "active", "neurons"],
    "costs": ["run_id", "arm", "seed", "params", "sec_per_step", "peak_rss_mb",
              "wall_s", "h_final", "total_steps"],
}


class CSV:
    def __init__(self, path, fields):
        self.path = path
        self.fields = fields
        self.rows = []
        if not os.path.exists(path):
            with open(path, "w", newline="") as f:
                csv.DictWriter(f, fields).writeheader()

    def add(self, **kw):
        self.rows.append({k: kw.get(k) for k in self.fields})

    def flush(self):
        with open(self.path, "a", newline="") as f:
            w = csv.DictWriter(f, self.fields)
            w.writerows(self.rows)
        self.rows = []


def main():
    torch.set_num_threads(1)  # stable per-step timing on a shared VM
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1])
    ap.add_argument("--arms", nargs="+", default=list(ARMS))
    ap.add_argument("--out", default="results")
    ap.add_argument("--h-ref", type=int, default=None,
                    help="hidden size for mono (default: full's final size, per seed)")
    ap.add_argument("--tag", default="main")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    csvs = {k: CSV(os.path.join(args.out, f"{k}.csv"), v) for k, v in FIELDS.items()}
    summary = []
    h_refs = {}

    order = ["full", "no_comm", "no_halo", "halo50", "no_growth", "mono"]
    arms = [a for a in order if a in args.arms]

    for seed in args.seeds:
        tasks = build_tasks(seed)
        for arm in arms:
            cfg = ARMS[arm]
            if arm == "mono":
                cfg.h_fixed = args.h_ref or h_refs.get(seed, 96)
            print(f"[{args.tag}] arm={arm} seed={seed} H0={cfg.h_fixed or 16}", flush=True)
            r = run_arm(cfg, tasks, seed)
            h_refs.setdefault(seed, r["h_final"]) if arm == "full" else None
            rid = r["run_id"]
            for row in r["learning"]:
                csvs["learning"].add(run_id=rid, arm=arm, seed=seed, **row)
            for row in r["retention"]:
                csvs["retention"].add(run_id=rid, arm=arm, seed=seed, **row)
            for row in r["routing"]:
                csvs["routing"].add(run_id=rid, arm=arm, seed=seed,
                                    router_acc=r["router_acc"], **row)
            for row in r["geo"]:
                csvs["geometry"].add(run_id=rid, arm=arm, seed=seed, **row)
            csvs["costs"].add(run_id=rid, arm=arm, seed=seed, params=r["params"],
                              sec_per_step=r["sec_per_step"], peak_rss_mb=r["peak_rss"],
                              wall_s=r["wall"], h_final=r["h_final"],
                              total_steps=r["steps"])
            for c in csvs.values():
                c.flush()
            first3 = [x for x in r["retention"] if x["task"] <= 3]
            loss = sum(x["drop"] for x in first3) / 3
            loss_all = sum(x["drop"] for x in r["retention"]) / len(r["retention"])
            final3 = sum(x["acc_final"] for x in first3) / 3
            worst = min(x["acc_final"] for x in r["retention"])
            summary.append(dict(
                run_id=rid, arm=arm, seed=seed, h_final=r["h_final"],
                params=r["params"], wall_s=round(r["wall"], 2),
                sec_per_step=round(r["sec_per_step"], 6),
                peak_rss_mb=round(r["peak_rss"], 1),
                router_acc=round(r["router_acc"], 4),
                loss_first3=round(loss, 4), loss_all=round(loss_all, 4),
                final_first3=round(final3, 4),
                worst_final=round(worst, 4),
                mean_grown=round(sum(x["grown"] for x in r["learning"]) / 8, 2),
                grown_first=sum(x["grown"] for x in r["learning"][:1]),
                grown_last=sum(x["grown"] for x in r["learning"][-1:]),
                mean_active_frac=round(sum(x["active_frac"] for x in r["learning"]) / 8, 4),
                min_task_acc=round(min(x["test_acc"] for x in r["learning"]), 4),
            ))
            print(f"  -> router={r['router_acc']:.3f} loss3={loss:.3f} "
                  f"final3={final3:.3f} H={r['h_final']} wall={r['wall']:.1f}s", flush=True)

    with open(os.path.join(args.out, "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
