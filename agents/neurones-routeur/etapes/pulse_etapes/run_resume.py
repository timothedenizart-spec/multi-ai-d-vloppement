"""Test de reprise : tuer le groupe du runner pendant un stage, relancer --resume."""
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from pulse_essaim.engine import _load_trace, run_plan  # noqa: E402
from pulse_etapes.common import load_json, save_json  # noqa: E402
from pulse_etapes.plan import build_plan  # noqa: E402


def main():
    run_dir = ROOT / "mesures" / "runs" / "reprise_s0"
    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True)
    plan = build_plan(str(run_dir), seed=0)
    plan_path = run_dir / "plan.json"
    with open(plan_path, "w") as f:
        json.dump(plan, f)
    trace_path = run_dir / "trace.jsonl"
    log = open(run_dir / "first_run.log", "w")
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    proc = subprocess.Popen(
        [sys.executable, "-m", "pulse_essaim.engine", "--plan", str(plan_path)],
        cwd=str(ROOT), env=env, stdout=log, stderr=subprocess.STDOUT,
        start_new_session=True)
    killed = False
    t0 = time.time()
    while time.time() - t0 < 90:
        rows = _load_trace(str(trace_path))
        if sum(1 for r in rows if r.get("status") == "ok") >= 3:
            time.sleep(0.4)
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            killed = True
            break
        time.sleep(0.1)
    try:
        proc.wait(timeout=5)
    except Exception:
        pass
    log.close()
    time.sleep(0.5)
    rows_before = _load_trace(str(trace_path))
    ok_before = [r["stage_id"] for r in rows_before if r.get("status") == "ok"]
    summary = run_plan(plan, resume=True, quiet=True)
    rows_after = _load_trace(str(trace_path))
    resumed = [r["stage_id"] for r in rows_after
               if r.get("resumed") and r.get("status") == "ok"]
    statuses = {r["stage_id"]: r["status"] for r in rows_after if not r.get("resumed")}
    result = load_json(run_dir / "ckpt" / "finalize" / "result.json")
    ref_path = ROOT / "mesures" / "runs" / "stages_s0" / "ckpt" / "finalize" / "result.json"
    ref = load_json(ref_path) if ref_path.exists() else None
    same = None
    if ref is not None:
        same = (result["labels_sha"] == ref["labels_sha"]
                and result["prediction_shas"] == ref["prediction_shas"]
                and result["weight_shas"] == ref["weight_shas"])
    out = {
        "killed_during_run": killed,
        "ok_before_kill": ok_before,
        "resumed_skipped": resumed,
        "failed_stage_after_resume": summary["failed_stage"],
        "stages_statuses_new": statuses,
        "final_same_as_reference": same,
        "ok": bool(killed and len(resumed) >= 3 and summary["failed_stage"] is None
                   and same is True),
        "total_wall_s": summary["wall_total_s"],
    }
    save_json(ROOT / "mesures" / "reprise.json", out)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
