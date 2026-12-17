"""Orchestrateur v7 multiplateforme : lance les jobs Python en parallèle (4 max), avec dépendances."""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOGDIR = ROOT / "work" / "logs"


def add_job(jobs, name, args, out, deps=()):
    jobs.append({"name": name, "args": args, "out": ROOT / out, "deps": [ROOT / d for d in deps]})


def build_jobs(phases):
    jobs = []
    seeds10 = list(range(10))
    if "bases" in phases:
        for s in seeds10:
            add_job(jobs, f"base_s{s}", ["src/base_train.py", "--seed", str(s), "--threads", "1"],
                    f"work/base/base_s{s}.pt")
    arms = []
    if "task1" in phases:
        for s in seeds10:
            arms.append(("ctrl", s))
            arms.append(("d_mlp384", s))
    if "task2" in phases:
        for arm in ("k_ce", "k_noce", "ce_nokey"):
            for s in (0, 1, 2):
                arms.append((arm, s))
    if "task4" in phases:
        for s in (0, 1, 2):
            arms.append(("d_mlp512", s))
    seen = set()
    for arm, s in arms:
        if (arm, s) in seen:
            continue
        seen.add((arm, s))
        add_job(jobs, f"{arm}_s{s}",
                ["src/train_v7.py", "--arm", arm, "--seed", str(s)],
                f"mesures/arm_{arm}_s{s}.json",
                deps=[f"work/base/base_s{s}.pt"])
    if "ext" in phases:
        for s in (0, 1, 2):
            add_job(jobs, f"ext_d_mlp384_s{s}",
                    ["src/extend_v7.py", "--arm", "d_mlp384", "--seed", str(s)],
                    f"mesures/ext_d_mlp384_s{s}.json",
                    deps=[f"mesures/arm_d_mlp384_s{s}.json",
                          f"work/full/v7_d_mlp384_s{s}.pt"])
    return jobs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phases", default="bases,task1,task2,task4,ext")
    ap.add_argument("--max-procs", type=int, default=4)
    args = ap.parse_args()
    phases = set(args.phases.split(","))
    LOGDIR.mkdir(parents=True, exist_ok=True)
    pending = build_jobs(phases)
    running = []
    failures = []
    done = 0
    while pending or running:
        started_any = False
        for job in list(pending):
            if len(running) >= args.max_procs:
                break
            if job["out"].exists():
                pending.remove(job)
                print(f"[orch] skip {job['name']} (existe)", flush=True)
                continue
            if not all(d.exists() for d in job["deps"]):
                continue
            log = (LOGDIR / f"{job['name']}.log").open("w", encoding="utf-8")
            p = subprocess.Popen([sys.executable, "-u"] + job["args"], cwd=ROOT,
                                 stdout=log, stderr=subprocess.STDOUT)
            running.append((job, p, log))
            pending.remove(job)
            started_any = True
            print(f"[orch] start {job['name']} ({len(running)} actifs, {len(pending)} en attente)",
                  flush=True)
        time.sleep(1.0)
        for item in list(running):
            job, p, log = item
            rc = p.poll()
            if rc is not None:
                log.close()
                running.remove(item)
                done += 1
                print(f"[orch] fin {job['name']} code={rc} ({done} finis)", flush=True)
                if rc != 0:
                    failures.append((job["name"], rc))
        if not started_any and not running and pending:
            # dépendances cassées
            print(f"[orch] BLOQUE: {[j['name'] for j in pending]}", flush=True)
            failures.append(("blocked", 1))
            break
    print(f"[orch] TERMINE finis={done} echecs={failures}", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
