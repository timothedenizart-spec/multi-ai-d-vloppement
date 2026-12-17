"""Lance le palier 10.1 : socle -> contrôle -> pont, graines en parallèle (1 thread/processus).

Usage :
  python src/run_palier101.py --phases socle,control,bridge --seeds 0,1,2 --max-procs 3
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve()
ROOT = HERE.parents[1]
SRC = ROOT / "src" / "palier101.py"
LOGS = ROOT / "work" / "logs"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phases", default="socle,control,bridge")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--max-procs", type=int, default=3)
    args = ap.parse_args()
    LOGS.mkdir(parents=True, exist_ok=True)
    phases = [p.strip() for p in args.phases.split(",") if p.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    pending = [(ph, s) for ph in phases for s in seeds]
    running = []
    rc = 0
    t0 = time.time()
    while pending or running:
        while pending and len(running) < max(1, args.max_procs):
            ph, s = pending.pop(0)
            log_path = LOGS / f"{ph}_s{s}.log"
            fh = log_path.open("w", encoding="utf-8")
            cmd = [sys.executable, "-u", str(SRC), "--mode", ph, "--seed", str(s)]
            proc = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, cwd=str(ROOT))
            running.append((ph, s, proc, fh))
            print(f"[run] start {ph} s{s} pid={proc.pid} (running {len(running)}, "
                  f"pending {len(pending)})", flush=True)
        time.sleep(1.0)
        for item in list(running):
            ph, s, proc, fh = item
            if proc.poll() is not None:
                fh.close()
                print(f"[run] end {ph} s{s} rc={proc.returncode} "
                      f"({time.time() - t0:.0f}s elapsed)", flush=True)
                if proc.returncode != 0:
                    rc = max(rc, proc.returncode or 1)
                running.remove(item)
    print(f"[run] DONE rc={rc} total {time.time() - t0:.1f}s", flush=True)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
