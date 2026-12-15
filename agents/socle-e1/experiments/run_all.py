"""Run every P.U.L.S.E. experiment and collect ``results/summary.csv``.

Each experiment runs in its own process with a 9 minute limit. The harness never
invents a number: it reads the CSV files the experiments wrote. A missing or
failed CSV becomes ``status = failed`` and the exit code is non-zero.

Usage::

    python experiments/run_all.py --dry-run
    python experiments/run_all.py
"""

from __future__ import annotations

import argparse
import csv
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIELDS = ["experiment", "seed", "metric", "value", "status"]
TIMEOUT_SECONDS = 540

EXPERIMENTS: dict[str, list[str]] = {
    "E1": ["experiments/e1_generation.py", "--seeds", "0", "--steps", "600"],
    "E2": ["experiments/e2_continual.py", "--seeds", "0", "1", "--steps", "200"],
    "E4": ["experiments/e5_self_improve.py", "--seeds", "0", "--steps", "600"],
    "E3": ["experiments/e3_flops.py", "--seeds", "0", "--ablate", "--steps", "300"],
}


def read_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def summarise(name: str, out: Path) -> list[tuple[int, str, float]]:
    """Return (seed, metric, value) triples read from the produced CSVs."""
    if name == "E1":
        rows = read_rows(out / "e1_generation.csv")
        if not rows:
            return []
        last_step = max(int(r["step"]) for r in rows)
        last = [r for r in rows if int(r["step"]) == last_step]
        return [
            (int(r["seed"]), "free_acc", float(r["free_acc"])) for r in last
        ] + [
            (int(r["seed"]), "teacher_acc", float(r["teacher_acc"])) for r in last
        ] + [
            (int(r["seed"]), "gap", float(r["gap"])) for r in last
        ]
    if name == "E2":
        return [
            (int(r["seed"]), f"retention_{r['method']}", float(r["retention"]))
            for r in read_rows(out / "e2_summary.csv")
        ]
    if name == "E4":
        rows = read_rows(out / "e5_self_improve.csv")
        triples = []
        for r in rows:
            if r["stage"] == "trained":
                triples.append((int(r["seed"]), f"teacher_depth{r['n_steps']}", float(r["teacher_acc"])))
            elif r["stage"] == "grown":
                triples.append((int(r["seed"]), "logit_diff_after_grow", float(r["logit_diff"])))
        return triples
    if name == "E3":
        triples = [
            (int(r["seed"]), "flops_ratio_patch_vs_byte", float(r["ratio"]))
            for r in read_rows(out / "e3_flops.csv")
        ]
        for r in read_rows(out / "e5_ablation.csv"):
            triples.append(
                (int(r["seed"]), f"acc_ticks{r['n_ticks']}_sync{r['sync']}", float(r["teacher_acc"]))
            )
        return triples
    return []


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="run every experiment, build summary.csv")
    parser.add_argument("--out", default="results")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--only", nargs="+", choices=sorted(EXPERIMENTS))
    args = parser.parse_args(argv)
    out = ROOT / args.out

    names = args.only or list(EXPERIMENTS)
    if args.dry_run:
        for name in names:
            print(f"{name}: python {' '.join(EXPERIMENTS[name])}")
        print(f"{len(names)} experiments, timeout {TIMEOUT_SECONDS}s each")
        return 0

    started = time.time()
    summary: list[dict] = []
    failed = 0
    for name in names:
        cmd = [sys.executable, *EXPERIMENTS[name], "--out", str(out)]
        print(f"\n=== {name}: {' '.join(cmd[1:])}", flush=True)
        t0 = time.time()
        try:
            proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True,
                                  timeout=TIMEOUT_SECONDS)
            code = proc.returncode
            tail = (proc.stdout or "").strip().splitlines()[-6:]
        except subprocess.TimeoutExpired:
            code = -1
            tail = [f"timeout after {TIMEOUT_SECONDS}s"]
        for line in tail:
            print("  " + line)
        triples = summarise(name, out) if code == 0 else []
        if code != 0 or not triples:
            failed += 1
            summary.append({"experiment": name, "seed": "", "metric": "run",
                            "value": "", "status": "failed"})
        else:
            for seed, metric, value in triples:
                summary.append({"experiment": name, "seed": seed, "metric": metric,
                                "value": f"{value:.6f}", "status": "ok"})
        print(f"  -> exit {code}, {len(triples)} metric(s), {time.time() - t0:.1f}s", flush=True)

    out.mkdir(parents=True, exist_ok=True)
    path = out / "summary.csv"
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(summary)
    print(f"\n{len(summary)} ligne(s) -> {path} | {failed} experiment(s) en échec | "
          f"total {time.time() - started:.1f}s")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
