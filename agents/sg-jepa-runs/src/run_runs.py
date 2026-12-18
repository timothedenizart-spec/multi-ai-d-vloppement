"""Orchestrateur local : 9 runs apparies (ctrl, d_mlp384, sgjepa_gru x graines 0,1,2)
puis evaluation de chaque checkpoint. Au plus 2 workers, 1 thread chacun.
Reprise sur checkpoint si interrompu. Ne touche pas au palier 2."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from common import ROOT

SRC = ROOT / "src"
PY = sys.executable
ARMS = ["sgjepa_gru", "d_mlp384", "ctrl"]
SEEDS = [0, 1, 2]


def output_ok(path: Path) -> bool:
    if not path.exists():
        return False
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
        return bool(d.get("total_seconds")) and (path.parent.name == "runs" or "bpc" in d)
    except Exception:
        return False


def train_cmd(arm: str, seed: int) -> list[str]:
    ckpt = ROOT / "work" / "checkpoints" / f"{arm}_s{seed}.pt"
    out = ROOT / "mesures" / "runs" / f"{arm}_s{seed}.json"
    log = ROOT / "work" / "logs" / f"{arm}_s{seed}.jsonl"
    cmd = [PY, "-u", str(SRC / "train_sgjepa.py"), "--arm", arm, "--seed", str(seed),
           "--joint-steps", "600", "--frozen-steps", "800", "--threads", "1",
           "--ckpt-every", "50", "--log-every", "50",
           "--ckpt", str(ckpt), "--log", str(log), "--out", str(out), "--accel"]
    if ckpt.exists():
        cmd += ["--resume", str(ckpt)]
    return cmd


def eval_cmd(arm: str, seed: int) -> list[str]:
    ckpt = ROOT / "work" / "checkpoints" / f"{arm}_s{seed}.pt"
    out = ROOT / "mesures" / "runs" / f"eval_{arm}_s{seed}.json"
    return [PY, "-u", str(SRC / "eval_sgjepa.py"), "--variant", arm, "--seed", str(seed),
            "--checkpoint", str(ckpt), "--threads", "1", "--out", str(out)]


def run_pool(jobs: list[tuple[str, list[str], Path]], max_workers: int) -> None:
    running = []
    pending = list(jobs)
    while pending or running:
        while pending and len(running) < max_workers:
            name, cmd, out = pending.pop(0)
            if output_ok(out):
                print(f"[orchestrateur] {name} deja fait -> skip", flush=True)
                continue
            logf = ROOT / "work" / "logs" / f"orchestrateur_{name}.out"
            fh = logf.open("a", encoding="utf-8")
            t0 = time.time()
            p = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, cwd=str(ROOT))
            running.append((name, p, out, fh, t0))
            print(f"[orchestrateur] START {name} pid={p.pid}", flush=True)
        time.sleep(3.0)
        still = []
        for name, p, out, fh, t0 in running:
            rc = p.poll()
            if rc is None:
                still.append((name, p, out, fh, t0))
                continue
            fh.close()
            dt = time.time() - t0
            ok = rc == 0 and out.exists()
            print(f"[orchestrateur] END {name} rc={rc} {dt:.1f}s ok={ok}", flush=True)
            if rc != 0 or not out.exists():
                raise SystemExit(f"[orchestrateur] echec {name} rc={rc}")
        running = still


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-workers", type=int, default=2)
    ap.add_argument("--phase", choices=["all", "train", "eval"], default="all")
    args = ap.parse_args()
    (ROOT / "mesures" / "runs").mkdir(parents=True, exist_ok=True)
    # ordre : long SG-JEPA d'abord en parallele avec les bras courts
    order = [("sgjepa_gru", 0), ("d_mlp384", 0), ("sgjepa_gru", 1), ("ctrl", 0),
             ("sgjepa_gru", 2), ("d_mlp384", 1), ("ctrl", 1), ("d_mlp384", 2), ("ctrl", 2)]
    if args.phase in ("all", "train"):
        jobs = []
        for arm, s in order:
            out = ROOT / "mesures" / "runs" / f"{arm}_s{s}.json"
            jobs.append((f"train_{arm}_s{s}", train_cmd(arm, s), out))
        run_pool(jobs, args.max_workers)
    if args.phase in ("all", "eval"):
        jobs = []
        for arm, s in order:
            out = ROOT / "mesures" / "runs" / f"eval_{arm}_s{s}.json"
            jobs.append((f"eval_{arm}_s{s}", eval_cmd(arm, s), out))
        run_pool(jobs, args.max_workers)
    print("[orchestrateur] TERMINE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
