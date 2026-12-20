"""Moteur d'execution par etapes, portable Windows/Linux.

  - une etape = un processus worker separe ; le parent ne garde aucun tenseur ;
  - le parent et le worker appliquent la garde 5,80 Go (SIGKILL / os._exit(42)) ;
  - checkpoints disque atomiques, garde-fou disque marge 2 Go ;
  - reprise : etape deja ok dans trace.jsonl et sorties presentes -> sautee ;
  - reprise interne : un worker d'entrainement recharge son dernier
    checkpoint interne (state_internal.pt) s'il a ete interrompu.
"""
import argparse
import importlib
import json
import os
import subprocess
import sys
import time

from palier2 import AGENT_ROOT, VENDOR
for _p in (AGENT_ROOT, VENDOR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from palier2 import ckpt
from palier2.measure import (CEILING_BYTES, DISK_RESERVE_BYTES,
                             FALLBACK_CEILING_BYTES, GUARD_BYTES,
                             OOM_OBSERVED_BYTES, disk_free_bytes,
                             dynamic_guard_bytes, free_mem_bytes,
                             peak_rss_bytes, peak_rss_of_pid,
                             resolve_guard_bytes, rss_bytes,
                             rss_of_pid, total_mem_bytes)


def worker_main(stage_index, plan_path):
    from palier2.measure import GuardThread

    t0 = time.time()
    with open(plan_path, "r", encoding="utf-8") as f:
        plan = json.load(f)
    spec = plan["stages"][stage_index]
    run_dir = plan["run_dir"]
    stage_dir = os.path.join(run_dir, "ckpt", spec["id"])
    os.makedirs(stage_dir, exist_ok=True)
    inputs = {}
    for k, p in spec.get("inputs", {}).items():
        if not os.path.isabs(p):
            p = os.path.join(run_dir, p)
        inputs[k] = p
    rss_start = rss_bytes()
    plan_guard = plan.get("guard_bytes")
    if plan_guard is None:
        plan_guard = dynamic_guard_bytes()
    guard_limit = min(int(plan_guard), FALLBACK_CEILING_BYTES)
    guard = GuardThread(limit_bytes=guard_limit, interval=0.005, exit_code=42).start()
    error = None
    res = {}
    try:
        mod = importlib.import_module(spec["module"])
        fn = getattr(mod, spec["func"])
        ctx = {
            "spec": spec,
            "args": spec.get("args", {}),
            "inputs": inputs,
            "out_dir": stage_dir,
            "run_dir": run_dir,
        }
        res = fn(ctx) or {}
    except Exception as e:  # noqa: BLE001
        import traceback
        error = f"{type(e).__name__}: {e}\n{traceback.format_exc()}"
    compute_s = time.time() - t0
    guard.stop()
    rss_end = rss_bytes()
    out = {
        "ok": error is None,
        "error": error,
        "rss_start": rss_start,
        "rss_end": rss_end,
        "peak_rss": peak_rss_bytes(),
        "guard_tripped": guard.tripped,
        "guard_peak_seen": guard.peak_seen,
        "guard_limit_bytes": guard_limit,
        "worker_wall_s": compute_s,
        "metrics": res.get("metrics", {}),
        "alloc_bytes": res.get("alloc_bytes", 0),
        "outputs": res.get("outputs", []),
        "note": res.get("note", ""),
    }
    with open(os.path.join(stage_dir, "worker.json"), "w", encoding="utf-8") as f:
        json.dump(out, f)
    return 0 if error is None else 1


def _read_worker_json(stage_dir):
    p = os.path.join(stage_dir, "worker.json")
    if not os.path.exists(p):
        return None
    try:
        with open(p, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def _load_trace(trace_path):
    rows = []
    if os.path.exists(trace_path):
        with open(trace_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return rows


def _append_trace(trace_path, row):
    os.makedirs(os.path.dirname(trace_path), exist_ok=True)
    with open(trace_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def run_stage_subprocess(stage_index, plan_path, guard_bytes, stage_id, log_dir):
    os.makedirs(log_dir, exist_ok=True)
    out_log = os.path.join(log_dir, f"{stage_id}.out")
    err_log = os.path.join(log_dir, f"{stage_id}.err")
    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = str(plan_threads(os.path.join(AGENT_ROOT)))
    env["OPENBLAS_NUM_THREADS"] = env["OMP_NUM_THREADS"]
    env["MKL_NUM_THREADS"] = env["OMP_NUM_THREADS"]
    env.setdefault("PYTHONUNBUFFERED", "1")
    env.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    env["PYTHONPATH"] = os.pathsep.join([AGENT_ROOT, VENDOR])
    cmd = [sys.executable, "-m", "palier2.engine", "--worker",
           str(stage_index), "--plan", plan_path]
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
    t0 = time.time()
    with open(out_log, "wb") as fo, open(err_log, "wb") as fe:
        proc = subprocess.Popen(cmd, stdout=fo, stderr=fe, env=env,
                                cwd=AGENT_ROOT, creationflags=flags)
        pid = proc.pid
        live_peak = 0
        killed = False
        while True:
            r = rss_of_pid(pid)
            if r > live_peak:
                live_peak = r
            pk = peak_rss_of_pid(pid)
            if pk > live_peak:
                live_peak = pk
            if live_peak > guard_bytes and not killed and proc.poll() is None:
                killed = True
                try:
                    proc.kill()
                except Exception:
                    pass
            if proc.poll() is not None:
                break
            time.sleep(0.004)
    wall = time.time() - t0
    exitcode = proc.returncode if proc.returncode is not None else -9
    try:
        with open(err_log, "r", encoding="utf-8", errors="replace") as f:
            err_tail = f.read()[-3000:]
        with open(out_log, "r", encoding="utf-8", errors="replace") as f:
            out_tail = f.read()[-1000:]
    except OSError:
        err_tail = out_tail = ""
    if killed:
        status_str = "guard_killed"
    elif exitcode == 42:
        status_str = "guard_killed"
    elif exitcode == 0:
        status_str = "ok"
    else:
        status_str = "error"
    return {
        "status": status_str,
        "exitcode": exitcode,
        "wall_s": wall,
        "child_peak_rss": max(live_peak, 0),
        "live_peak_rss": live_peak,
        "killed_by_guard": killed,
        "stdout_tail": out_tail,
        "stderr_tail": err_tail,
    }


def plan_threads(_root):
    try:
        return os.environ.get("PALIER2_THREADS", "1")
    except Exception:
        return "1"


def run_plan(plan, trace_path=None, resume=True, force=False, quiet=False):
    run_dir = plan["run_dir"]
    os.makedirs(run_dir, exist_ok=True)
    plan_path = os.path.join(run_dir, "plan.json")
    guard_info = resolve_guard_bytes(plan.get("guard_bytes"))
    guard_bytes = guard_info["effective_bytes"]
    plan = dict(plan)
    plan["guard_bytes"] = guard_bytes
    with open(plan_path, "w", encoding="utf-8") as f:
        json.dump(plan, f, ensure_ascii=False, indent=1)
    if trace_path is None:
        trace_path = os.path.join(run_dir, "trace.jsonl")
    disk_reserve = int(plan.get("disk_reserve_bytes", DISK_RESERVE_BYTES))
    stages = plan["stages"]
    prev_rows = _load_trace(trace_path) if resume else []
    done = {}
    for row in prev_rows:
        if row.get("status") == "ok" and row.get("outputs_exist", True):
            done[row["stage_id"]] = row
    if force:
        done = {}
    new_rows = []
    failed_stage = None
    run_t0 = time.time()
    for idx, spec in enumerate(stages):
        sid = spec["id"]
        stage_dir = os.path.join(run_dir, "ckpt", sid)
        if sid in done and not force:
            ok = True
            for fn in spec.get("outputs", []):
                if not os.path.exists(os.path.join(stage_dir, fn)):
                    ok = False
                    break
            if ok:
                row = dict(done[sid])
                row["resumed"] = True
                _append_trace(trace_path, row)
                new_rows.append(row)
                if not quiet:
                    print(f"[resume] {sid} (deja fait)", flush=True)
                continue
        missing = [p for p in spec.get("inputs", {}).values()
                   if not os.path.exists(p if os.path.isabs(p) else os.path.join(run_dir, p))]
        if missing:
            row = {"stage_id": sid, "index": idx, "status": "missing_input",
                   "missing": missing, "timestamp": time.time()}
            _append_trace(trace_path, row)
            new_rows.append(row)
            failed_stage = sid
            if not quiet:
                print(f"[ERREUR] {sid}: entrees manquantes {missing}", flush=True)
            break
        disk_before = disk_free_bytes(run_dir)
        if disk_before - disk_reserve < 0:
            row = {"stage_id": sid, "index": idx, "status": "disk_guard",
                   "disk_free_before": disk_before, "disk_reserve_bytes": disk_reserve,
                   "timestamp": time.time()}
            _append_trace(trace_path, row)
            new_rows.append(row)
            failed_stage = sid
            if not quiet:
                print(f"[disque] {sid}: libre={disk_before} < reserve={disk_reserve}", flush=True)
            break
        wj = os.path.join(stage_dir, "worker.json")
        if os.path.exists(wj):
            os.remove(wj)
        before_free = free_mem_bytes()
        r = run_stage_subprocess(idx, plan_path, guard_bytes, sid,
                                 os.path.join(run_dir, "logs"))
        wj_data = _read_worker_json(stage_dir) or {}
        outputs = []
        outputs_exist = True
        for fn in spec.get("outputs", []):
            p = os.path.join(stage_dir, fn)
            exists = os.path.exists(p)
            outputs.append({"name": fn, "path": os.path.relpath(p, run_dir),
                            "exists": exists, "bytes": os.path.getsize(p) if exists else 0})
            outputs_exist = outputs_exist and exists
        rj = r["status"]
        if r["exitcode"] == 42 or wj_data.get("guard_tripped"):
            rj = "guard_killed"
        ok = (rj == "ok" and wj_data.get("ok", False) and outputs_exist)
        disk_after = disk_free_bytes(run_dir)
        if ok and disk_after < disk_reserve:
            ok = False
            rj = "disk_guard"
        freed = []
        if ok and spec.get("free_inputs", False):
            keep = set(spec.get("keep_inputs", []))
            ckpt_root = os.path.abspath(os.path.join(run_dir, "ckpt"))
            for k, p in spec.get("inputs", {}).items():
                if k in keep:
                    continue
                ap = p if os.path.isabs(p) else os.path.join(run_dir, p)
                if os.path.exists(ap) and os.path.abspath(ap).startswith(ckpt_root):
                    try:
                        sz = os.path.getsize(ap)
                        os.remove(ap)
                        freed.append({"name": k, "path": os.path.relpath(ap, run_dir), "bytes": sz})
                    except OSError:
                        pass
        input_bytes = 0
        for p in spec.get("inputs", {}).values():
            ap = p if os.path.isabs(p) else os.path.join(run_dir, p)
            try:
                input_bytes += os.path.getsize(ap)
            except OSError:
                pass
        row = {
            "stage_id": sid,
            "index": idx,
            "label": spec.get("label", ""),
            "status": rj if ok else ("error" if rj == "ok" else rj),
            "timestamp": time.time(),
            "wall_s": r["wall_s"],
            "compute_s": wj_data.get("worker_wall_s"),
            "peak_rss": wj_data.get("peak_rss"),
            "rss_start": wj_data.get("rss_start"),
            "rss_end": wj_data.get("rss_end"),
            "child_peak_rss": r["child_peak_rss"],
            "live_peak_rss": r["live_peak_rss"],
            "alloc_bytes": wj_data.get("alloc_bytes", 0),
            "input_bytes": input_bytes,
            "outputs": outputs,
            "outputs_exist": outputs_exist,
            "freed_inputs": freed,
            "freed_bytes": sum(x["bytes"] for x in freed),
            "free_mem_before": before_free,
            "disk_free_before": disk_before,
            "disk_free_after": disk_after,
            "disk_reserve_bytes": disk_reserve,
            "guard_bytes": guard_bytes,
            "guard_dynamic_bytes": guard_info["dynamic_bytes"],
            "guard_source": guard_info["source"],
            "guard_system_available_bytes": guard_info["system_available_bytes"],
            "exitcode": r["exitcode"],
            "killed_by_guard": r["killed_by_guard"],
            "metrics": wj_data.get("metrics", {}),
            "guard_tripped": wj_data.get("guard_tripped", False),
            "note": wj_data.get("note", ""),
            "resumed": False,
            "error": wj_data.get("error"),
            "stderr_tail": r["stderr_tail"] if not ok else "",
        }
        _append_trace(trace_path, row)
        new_rows.append(row)
        if not quiet:
            peak = row["child_peak_rss"] or 0
            print(f"[{sid}] {row['status']} rss_pic={peak/1e6:.1f} MB wall={row['wall_s']:.3f}s", flush=True)
        if not ok:
            failed_stage = sid
            if not quiet:
                print(f"[echec] {sid}: {row.get('error') or r.get('stderr_tail','')[-500:]}", flush=True)
            break
    all_rows = _load_trace(trace_path)
    summary = {
        "plan": plan.get("name"),
        "run_dir": run_dir,
        "trace": trace_path,
        "stages_total": len(stages),
        "stages_ok": sum(1 for x in all_rows if x.get("status") == "ok" and not x.get("resumed")),
        "stages_resumed": sum(1 for x in all_rows if x.get("status") == "ok" and x.get("resumed")),
        "failed_stage": failed_stage,
        "wall_total_s": time.time() - run_t0,
        "guard_bytes": guard_bytes,
        "guard_info": guard_info,
        "fallback_ceiling_bytes": FALLBACK_CEILING_BYTES,
        "ceiling_bytes": CEILING_BYTES,
        "oom_observed_bytes": OOM_OBSERVED_BYTES,
        "disk_reserve_bytes": disk_reserve,
        "system_total_bytes": total_mem_bytes(),
        "new_rows": len(new_rows),
    }
    with open(os.path.join(run_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", type=int, default=None)
    ap.add_argument("--plan", required=True)
    ap.add_argument("--trace", default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()
    if a.worker is not None:
        sys.exit(worker_main(a.worker, a.plan))
    with open(a.plan, "r", encoding="utf-8") as f:
        plan = json.load(f)
    s = run_plan(plan, trace_path=a.trace, resume=True, force=a.force, quiet=a.quiet)
    print(json.dumps(s, ensure_ascii=False, indent=1))
    sys.exit(0 if s["failed_stage"] is None else 1)


if __name__ == "__main__":
    main()
