"""Test de reprise apres arret reel : on tue le groupe de processus du runner
pendant un entrainement en cours, puis on relance avec reprise (meme trace)."""
import json
import os
import shutil
import signal
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from pulse_essaim.engine import run_plan, _load_trace
from run_b1_lm import build_plan


def main():
    run_dir = os.path.join(ROOT, "runs", "b8_resume")
    if os.path.exists(run_dir):
        shutil.rmtree(run_dir)
    plan = build_plan(run_dir, n_blocks=6, steps_per_block=25, eval_every=100)
    p = os.path.join(run_dir, "plan.json")
    os.makedirs(run_dir, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(plan, f)
    trace = os.path.join(run_dir, "trace.jsonl")
    log = open(os.path.join(run_dir, "first_run.log"), "w")
    proc = subprocess.Popen([sys.executable, "-m", "pulse_essaim.engine",
                             "--plan", p], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                            start_new_session=True)
    # attendre 2 etapes completees puis tuer pendant la 3e
    t0 = time.time()
    killed = False
    while time.time() - t0 < 120:
        rows = _load_trace(trace)
        if len(rows) >= 2:
            # laisser la 3e etape demarrer puis tuer tout le groupe
            time.sleep(2.0)
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            killed = True
            break
        time.sleep(0.3)
    try:
        proc.wait(timeout=5)
    except Exception:
        pass
    log.close()
    rows_before = _load_trace(trace)
    print("ARRET: killed=", killed, "etapes ok avant arret=", sum(1 for r in rows_before if r.get("status") == "ok"))
    time.sleep(1.0)
    summary = run_plan(plan, resume=True)
    rows_after = _load_trace(trace)
    resumed = [r["stage_id"] for r in rows_after if r.get("resumed")]
    print("REPRISE:", summary["failed_stage"], "etapes sautees=", resumed,
          "etapes ok=", sum(1 for r in rows_after if r.get("status") == "ok"))
    out = {"rows_before": [r["stage_id"] for r in rows_before if r.get("status") == "ok"],
           "resumed": resumed, "failed_after": summary["failed_stage"],
           "ok_after": sum(1 for r in rows_after if r.get("status") == "ok")}
    with open(os.path.join(run_dir, "resume_report.json"), "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
