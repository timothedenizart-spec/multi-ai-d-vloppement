"""Superviseur du palier 2 par 2 : relance run_palier2.py tant que le plan
n'est pas termine (reprise disque via trace.jsonl et state_internal.pt).

Lance une seule commande bloquante ; chaque sortie non nulle est suivie d'une
reprise apres 15 s. Ecrit un etat lisible dans work/logs/supervisor_status.json.
"""
from __future__ import annotations

import datetime
import json
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.join(ROOT, "work")
RUN = os.path.join(WORK, "run_palier2")
LOGS = os.path.join(WORK, "logs")
STATUS = os.path.join(LOGS, "supervisor_status.json")


def log(msg: str) -> None:
    ts = datetime.datetime.now().isoformat(timespec="seconds")
    print(f"[superviseur {ts}] {msg}", flush=True)


def write_status(**kw) -> None:
    os.makedirs(LOGS, exist_ok=True)
    obj = {"updated": datetime.datetime.now().isoformat(timespec="seconds"), **kw}
    tmp = STATUS + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)
    os.replace(tmp, STATUS)


def trace_done_count() -> int:
    tp = os.path.join(RUN, "trace.jsonl")
    done = set()
    if os.path.exists(tp):
        try:
            with open(tp, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        r = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if r.get("status") == "ok":
                        done.add(r.get("stage_id"))
        except OSError:
            pass
    return len(done)


def main() -> int:
    os.makedirs(LOGS, exist_ok=True)
    args = [
        sys.executable, "-u", os.path.join(ROOT, "run_palier2.py"),
        "--run-dir", RUN,
        "--palier1-dir", os.path.join(WORK, "palier1"),
        "--tok-pt", os.path.join(WORK, "e10_tok.pt"),
        "--test-ext", os.path.join(WORK, "test_ext_v6.csv"),
        "--allow-init-missing",
        "--threads", "1", "--batch", "64", "--micro-batch", "8", "--accum", "8",
        "--frozen-steps", "400", "--joint-steps", "600",
    ]
    total_stages = 69
    write_status(state="starting", done_stages=trace_done_count(), total_stages=total_stages)
    attempt = 0
    while True:
        attempt += 1
        log(f"lancement tentative {attempt} (etapes ok deja sur disque: {trace_done_count()}/{total_stages})")
        started = time.time()
        rc = subprocess.call(args, cwd=ROOT)
        elapsed = time.time() - started
        done = trace_done_count()
        log(f"run_palier2 rc={rc} en {elapsed:.0f}s ; etapes ok={done}/{total_stages}")
        write_status(state="run_returned", attempt=attempt, rc=rc,
                     run_seconds=round(elapsed, 1), done_stages=done, total_stages=total_stages)
        if rc == 0:
            log("plan complet (rc=0) : arret du superviseur")
            write_status(state="complete", attempt=attempt, rc=0,
                         done_stages=done, total_stages=total_stages)
            return 0
        time.sleep(15)


if __name__ == "__main__":
    raise SystemExit(main())
