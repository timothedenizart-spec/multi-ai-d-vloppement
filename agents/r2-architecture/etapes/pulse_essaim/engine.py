"""Moteur d'execution par etapes.

Principe :
  - chaque etape est un processus separe (worker). Le processus charge ses entrees
    depuis les checkpoints disque, execute, ecrit ses sorties, puis meurt : toute sa
    RAM est rendue a l'OS avant l'etape suivante.
  - le parent (ce module, mode runner) ne garde aucun tenseur. Il lance les workers
    un a un, surveille leur RSS en direct, applique la garde (kill avant l'OOM),
    supprime les checkpoints ephemeres, et journalise chaque etape dans un JSONL.
  - reprise : si une etape a deja une entree de trace valide et que ses sorties
    existent sur disque, elle est sautee (sauf --force).

Usage :
  python -m pulse_essaim.engine run --plan PLAN.json --trace TRACE.jsonl [--resume] [--force]
  python -m pulse_essaim.engine --worker STAGE_INDEX --plan PLAN.json
"""
import argparse
import importlib
import json
import os
import signal
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from pulse_essaim import ckpt
from pulse_essaim.measure import (CEILING_BYTES, DISK_GUARD_BYTES, GUARD_BYTES,
                                  disk_free_bytes, free_mem_bytes, rss_bytes,
                                  rss_of_pid, total_mem_bytes, vmhwm_bytes)

ckpt.set_disk_guard(DISK_GUARD_BYTES)


# --------------------------------------------------------------------------- #
# Worker : execute UNE etape dans son propre processus.
# --------------------------------------------------------------------------- #
def worker_main(stage_index, plan_path):
    from pulse_essaim.measure import GuardThread

    t0 = time.time()
    with open(plan_path, "r", encoding="utf-8") as f:
        plan = json.load(f)
    ckpt.set_disk_guard(plan.get("disk_guard_bytes", DISK_GUARD_BYTES))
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
    # Garde interne de secours (le parent surveille aussi). Marge sous 6,21 Go.
    guard_limit = min(plan.get("guard_bytes", GUARD_BYTES), GUARD_BYTES)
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
        "vmhwm": vmhwm_bytes(),
        "guard_tripped": guard.tripped,
        "guard_peak_seen": guard.peak_seen,
        "worker_wall_s": compute_s,
        "metrics": res.get("metrics", {}),
        "alloc_bytes": res.get("alloc_bytes", 0),
        "outputs": res.get("outputs", []),
        "free_inputs": spec.get("free_inputs", True),
        "note": res.get("note", ""),
    }
    with open(os.path.join(stage_dir, "worker.json"), "w", encoding="utf-8") as f:
        json.dump(out, f)
    return 0 if error is None else 1


# --------------------------------------------------------------------------- #
# Runner : orchestre les etapes, mesure, garde, checkpoint, trace.
# --------------------------------------------------------------------------- #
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


def _kill(pid):
    try:
        os.kill(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def run_stage_subprocess(stage_index, plan_path, run_dir, guard_bytes, stage_id, log_dir):
    """Lance un worker, surveille son RSS, renvoie (status, ru_maxrss, live_peak, exitcode)."""
    os.makedirs(log_dir, exist_ok=True)
    out_log = os.path.join(log_dir, f"{stage_id}.out")
    err_log = os.path.join(log_dir, f"{stage_id}.err")
    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = env.get("OMP_NUM_THREADS", "4")
    env["OPENBLAS_NUM_THREADS"] = env.get("OPENBLAS_NUM_THREADS", "4")
    env["MKL_NUM_THREADS"] = env.get("MKL_NUM_THREADS", "4")
    env.setdefault("PYTHONUNBUFFERED", "1")
    cmd = [sys.executable, "-m", "pulse_essaim.engine", "--worker",
           str(stage_index), "--plan", plan_path]
    t0 = time.time()
    with open(out_log, "wb") as fo, open(err_log, "wb") as fe:
        proc = subprocess.Popen(cmd, stdout=fo, stderr=fe, env=env, cwd=ROOT)
        pid = proc.pid
        live_peak = 0
        killed = False
        reaped_status = None
        ru_maxrss = 0
        while True:
            # lecture RSS en direct
            r = rss_of_pid(pid)
            if r > live_peak:
                live_peak = r
            if r > guard_bytes and not killed:
                killed = True
                _kill(pid)
            wpid, status, rusage = os.wait4(pid, os.WNOHANG)
            if wpid == pid:
                reaped_status = status
                ru_maxrss = rusage.ru_maxrss * 1024
                break
            time.sleep(0.004)
    wall = time.time() - t0
    # Popen ne doit pas re-waiter
    proc.returncode = 0
    try:
        with open(err_log, "r", encoding="utf-8", errors="replace") as f:
            err_tail = f.read()[-2000:]
        with open(out_log, "r", encoding="utf-8", errors="replace") as f:
            out_tail = f.read()[-1000:]
    except OSError:
        err_tail = out_tail = ""
    if killed:
        status_str = "guard_killed"
        exitcode = -9
    elif os.WIFSIGNALED(reaped_status):
        status_str = f"signal_{os.WTERMSIG(reaped_status)}"
        exitcode = -os.WTERMSIG(reaped_status)
    else:
        exitcode = os.WEXITSTATUS(reaped_status)
        status_str = "ok" if exitcode == 0 else "error"
    return {
        "status": status_str,
        "exitcode": exitcode,
        "wall_s": wall,
        "child_peak_rss": max(ru_maxrss, live_peak),
        "live_peak_rss": live_peak,
        "ru_maxrss": ru_maxrss,
        "killed_by_guard": killed,
        "stdout_tail": out_tail,
        "stderr_tail": err_tail,
    }


def run_plan(plan, trace_path=None, resume=True, force=False, quiet=False):
    """Execute un plan (dict) etage par etage. Ecrit la trace JSONL."""
    plan_path = os.path.join(plan["run_dir"], "plan.json")
    os.makedirs(plan["run_dir"], exist_ok=True)
    # chemins des entrees relatifs au run_dir
    with open(plan_path, "w", encoding="utf-8") as f:
        json.dump(plan, f, ensure_ascii=False, indent=1)
    if trace_path is None:
        trace_path = os.path.join(plan["run_dir"], "trace.jsonl")
    guard_bytes = plan.get("guard_bytes", GUARD_BYTES)
    disk_guard_bytes = plan.get("disk_guard_bytes", DISK_GUARD_BYTES)
    ckpt.set_disk_guard(disk_guard_bytes)
    stages = plan["stages"]
    prev_rows = _load_trace(trace_path)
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
        run_dir = plan["run_dir"]
        stage_dir = os.path.join(run_dir, "ckpt", sid)
        # Reprise : l'etape a deja reussi et ses sorties sont sur disque ?
        if sid in done and not force:
            ok = True
            for fn in spec.get("outputs", []):
                p = os.path.join(stage_dir, fn)
                if not os.path.exists(p):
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
        # Verification des entrees
        missing = [p for p in spec.get("inputs", {}).values()
                   if not os.path.exists(p if os.path.isabs(p) else os.path.join(run_dir, p))]
        if missing:
            row = {
                "stage_id": sid, "index": idx, "status": "missing_input",
                "missing": missing, "timestamp": time.time(),
            }
            _append_trace(trace_path, row)
            new_rows.append(row)
            failed_stage = sid
            if not quiet:
                print(f"[ERREUR] {sid}: entrees manquantes {missing}", flush=True)
            break
        # Nettoyage du worker.json precedent et des .tmp orphelins
        wj = os.path.join(stage_dir, "worker.json")
        if os.path.exists(wj):
            os.remove(wj)
        if os.path.isdir(stage_dir):
            for fn in os.listdir(stage_dir):
                if fn.endswith(".tmp"):
                    try:
                        os.remove(os.path.join(stage_dir, fn))
                    except OSError:
                        pass
        # Garde-fou disque : verifier avant de lancer l'etape
        free_disk = disk_free_bytes(run_dir)
        if free_disk < disk_guard_bytes:
            row = {"stage_id": sid, "index": idx, "label": spec.get("label", ""),
                   "status": "disk_guard", "timestamp": time.time(),
                   "disk_free_before": free_disk, "disk_guard_bytes": disk_guard_bytes,
                   "error": f"DiskGuardError: disque libre {free_disk} < reserve {disk_guard_bytes}",
                   "outputs_exist": False}
            _append_trace(trace_path, row)
            new_rows.append(row)
            failed_stage = sid
            if not quiet:
                print(f"[disque] {sid} refuse : libre {free_disk/1e9:.2f} Go < {disk_guard_bytes/1e9:.2f} Go", flush=True)
            break
        before_free = free_mem_bytes()
        r = run_stage_subprocess(idx, plan_path, run_dir, guard_bytes, sid,
                                 os.path.join(run_dir, "logs"))
        wj_data = _read_worker_json(stage_dir) or {}
        outputs = []
        outputs_exist = True
        for fn in spec.get("outputs", []):
            p = os.path.join(stage_dir, fn)
            exists = os.path.exists(p)
            outputs.append({
                "name": fn, "path": os.path.relpath(p, run_dir),
                "exists": exists, "bytes": os.path.getsize(p) if exists else 0,
            })
            outputs_exist = outputs_exist and exists
        rj = r["status"]
        if r["exitcode"] == 42 or wj_data.get("guard_tripped"):
            rj = "guard_killed"
        if "DiskGuardError" in (wj_data.get("error") or ""):
            rj = "disk_guard"
        ok = (rj == "ok" and wj_data.get("ok", False) and outputs_exist)
        # Liberation des entrees ephemeres (checkpoints des etapes precedentes)
        freed = []
        if ok and spec.get("free_inputs", True):
            keep = set(spec.get("keep_inputs", []))
            for k, p in spec.get("inputs", {}).items():
                if k in keep:
                    continue
                ap = p if os.path.isabs(p) else os.path.join(run_dir, p)
                # ne jamais supprimer un fichier partage (hors run_dir/ckpt)
                if os.path.exists(ap) and os.path.abspath(ap).startswith(os.path.abspath(os.path.join(run_dir, "ckpt"))):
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
            "vmhwm": wj_data.get("vmhwm"),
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
            "disk_free_after": disk_free_bytes(run_dir),
            "disk_guard_bytes": disk_guard_bytes,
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
            if row["status"] == "guard_killed":
                if not quiet:
                    print(f"[garde] {sid} tue a RSS={row['child_peak_rss']/1e9:.3f} Go (seuil {guard_bytes/1e9:.2f} Go)", flush=True)
            break
    summary = {
        "plan": plan.get("name"),
        "run_dir": plan["run_dir"],
        "trace": trace_path,
        "stages_total": len(stages),
        "stages_ok": sum(1 for x in _load_trace(trace_path) if x.get("status") == "ok" and not x.get("resumed")),
        "failed_stage": failed_stage,
        "wall_total_s": time.time() - run_t0,
        "guard_bytes": guard_bytes,
        "ceiling_bytes": CEILING_BYTES,
        "system_total_bytes": total_mem_bytes(),
        "new_rows": len(new_rows),
    }
    with open(os.path.join(plan["run_dir"], "summary.json"), "w", encoding="utf-8") as f:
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
