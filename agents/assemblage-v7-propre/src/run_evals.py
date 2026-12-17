"""File d'évaluation séquentielle (un seul processus, 1 thread) des checkpoints v7 et v6.

Saute les sorties déjà présentes. Les anciens bancs (--old) ne sont réévalués que pour
la graine 0 de chaque bras (contrôle de reproduction), pas pour toutes les graines.

Usage : python -u src/run_evals.py [--max-jobs N]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
AGENTS = HERE.parent
REPO = AGENTS.parent
V7 = AGENTS / "assemblage-v7"
WORKSPACE = REPO.parent
V6_FULL = WORKSPACE / "fresh" / "agents" / "assemblage-v6" / "work" / "full"
OUT_DIR = HERE / "mesures" / "clean_eval"
LOG = HERE / "work" / "logs" / "eval_all.log"
SCRIPT = Path(__file__).resolve().parent / "eval_clean.py"


def jobs() -> list[dict]:
    out = []
    v7_arms = [
        ("ctrl", range(10)),
        ("d_mlp384", range(10)),
        ("d_mlp512", range(3)),
        ("k_ce", range(3)),
        ("k_noce", range(3)),
        ("ce_nokey", range(3)),
    ]
    for arm, seeds in v7_arms:
        for s in seeds:
            tag = f"v7_{arm}"
            out.append({
                "family": "v7", "variant": arm, "seed": s, "step": None,
                "tag": tag,
                "ckpt": str(V7 / "work" / "full" / f"v7_{arm}_s{s}.pt"),
                "old": s == 0,
            })
    for step in (3200, 4000):
        for s in range(3):
            tag = f"v7ext{step}_d_mlp384"
            out.append({
                "family": "v7", "variant": "d_mlp384", "seed": s, "step": step,
                "tag": tag,
                "ckpt": str(V7 / "work" / "full" / f"v7ext{step}_d_mlp384_s{s}.pt"),
                "old": s == 0,
            })
    v6_arms = [
        ("ctrl", range(3)),
        ("b", range(3)),
        ("d", range(3)),
        ("d_mlp", range(5)),
        ("d_nokey", range(5)),
    ]
    for arm, seeds in v6_arms:
        for s in seeds:
            tag = f"v6_{arm}"
            out.append({
                "family": "v6", "variant": arm, "seed": s, "step": None,
                "tag": tag,
                "ckpt": str(V6_FULL / f"v6_{arm}_s{s}.pt"),
                "old": s == 0,
            })
    return out


def out_path(job: dict) -> Path:
    return OUT_DIR / f"clean_eval_{job['tag']}_s{job['seed']}.json"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-jobs", type=int, default=0,
                    help="0 = tous ; sinon s'arrête après N jobs lancés dans cet appel")
    args = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    todo = [j for j in jobs() if not out_path(j).exists()]
    print(f"[run] {len(jobs())} jobs, {len(todo)} à faire", flush=True)
    done = failed = 0
    t_all = time.time()
    with LOG.open("a", encoding="utf-8") as log:
        for job in todo:
            out = out_path(job)
            if out.exists():
                continue
            if args.max_jobs and done + failed >= args.max_jobs:
                break
            if not Path(job["ckpt"]).exists():
                msg = f"[run] MISSING {job['ckpt']}"
                print(msg, flush=True)
                log.write(msg + "\n")
                log.flush()
                failed += 1
                continue
            cmd = [sys.executable, "-u", str(SCRIPT),
                   "--family", job["family"], "--variant", job["variant"],
                   "--seed", str(job["seed"]), "--ckpt", job["ckpt"],
                   "--out", str(out)]
            if job["step"] is not None:
                cmd += ["--step", str(job["step"])]
            if job["old"]:
                cmd += ["--old"]
            t0 = time.time()
            p = subprocess.run(cmd, capture_output=True, text=True)
            txt = (p.stdout or "") + (p.stderr or "")
            log.write(txt)
            log.flush()
            print(txt.rstrip(), flush=True)
            if p.returncode == 0 and out.exists():
                done += 1
            else:
                failed += 1
                msg = f"[run] FAIL rc={p.returncode} {job['ckpt']}"
                print(msg, flush=True)
                log.write(msg + "\n")
                log.flush()
                break
    print(f"[run] fini : {done} ok, {failed} échec(s), "
          f"{time.time() - t_all:.1f}s", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
