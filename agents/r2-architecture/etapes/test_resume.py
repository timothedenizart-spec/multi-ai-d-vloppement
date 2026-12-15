"""Test de reprise apres un vrai SIGKILL du groupe du runner (modele b8_resume)."""
import argparse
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
from run_r2 import make_train_plan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-bin", required=True)
    ap.add_argument("--runs-dir", required=True)
    ap.add_argument("--steps", type=int, default=3)
    a = ap.parse_args()
    clean = os.path.join(a.runs_dir, "resume_clean")
    if os.path.exists(clean):
        shutil.rmtree(clean)
    p_clean = make_train_plan(clean, a.train_bin, steps=a.steps, effective_batch=64,
                              micro_batch=64, parts_per_step=1)
    s_clean = run_plan(p_clean, force=True, quiet=True)

    run_dir = os.path.join(a.runs_dir, "resume_killed")
    if os.path.exists(run_dir):
        shutil.rmtree(run_dir)
    os.makedirs(run_dir, exist_ok=True)
    plan = make_train_plan(run_dir, a.train_bin, steps=a.steps, effective_batch=64,
                           micro_batch=64, parts_per_step=1)
    pp = os.path.join(run_dir, "plan.json")
    with open(pp, "w", encoding="utf-8") as f:
        json.dump(plan, f)
    trace = os.path.join(run_dir, "trace.jsonl")
    log = open(os.path.join(run_dir, "first_run.log"), "w")
    proc = subprocess.Popen([sys.executable, "-m", "pulse_essaim.engine", "--plan", pp],
                            cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                            start_new_session=True)
    killed = False
    t0 = time.time()
    while time.time() - t0 < 120:
        rows = _load_trace(trace)
        if len(rows) >= 2:
            time.sleep(0.3)
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            killed = True
            break
        time.sleep(0.1)
    try:
        proc.wait(timeout=5)
    except Exception:
        pass
    log.close()
    before = _load_trace(trace)
    summary = run_plan(plan, resume=True, quiet=True)
    after = _load_trace(trace)
    resumed = [r["stage_id"] for r in after if r.get("resumed")]
    m_clean = json.load(open(os.path.join(clean, "ckpt", "export", "metrics.json")))
    m_kill = json.load(open(os.path.join(run_dir, "ckpt", "export", "metrics.json")))
    out = {
        "killed": killed,
        "ok_before_kill": [r["stage_id"] for r in before if r.get("status") == "ok"],
        "resumed_skipped": resumed,
        "failed_after": summary["failed_stage"],
        "ok_after": sum(1 for r in after if r.get("status") == "ok" and not r.get("resumed")),
        "model_sha_equal": m_clean["model_sha256"] == m_kill["model_sha256"],
        "ema_sha_equal": m_clean["ema_sha256"] == m_kill["ema_sha256"],
        "losses_max_abs_diff": max(abs(x["loss"] - y["loss"])
                                   for x, y in zip(m_clean["losses"], m_kill["losses"])),
        "losses": m_kill["losses"],
    }
    with open(os.path.join(a.runs_dir, "resume_report.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
