"""Mesure reelle de la marge de la garde dynamique sur ce PC (Windows).

1) Monte la RAM d'un enfant jusqu'a (garde dynamique - 512 Mo) sans OOM.
2) Laisse un enfant monter avec la garde dynamique : la garde coupe proprement.
3) Verifie le kill au niveau du moteur par etapes avec un plan qui bride la garde.
"""
import json
import os
import shutil
import subprocess
import sys
import time

import psutil

ROOT = r"C:\Users\Camille\.config\freebuff-desktop\local-projects\434ac42d-4e9e-44b4-bd3d-5d35b5ceee3f"
TOOLS = os.path.join(ROOT, "moteur-ram", "agents", "moteur-ram", "tools")
PALIER2 = os.path.join(ROOT, "work10", "agents", "etape10-palier2")
sys.path.insert(0, PALIER2)

from palier2 import engine  # noqa: E402
from palier2.measure import resolve_guard_bytes  # noqa: E402

out_json = sys.argv[1]
CHILD = os.path.join(TOOLS, "guard_child.py")


def machine():
    vm = psutil.virtual_memory()
    pythons = []
    for p in psutil.process_iter(["pid", "name", "cmdline", "memory_info"]):
        try:
            if "python" in (p.info["name"] or "").lower():
                pythons.append({"pid": p.info["pid"],
                                "rss": int(p.info["memory_info"].rss),
                                "cmdline": " ".join(p.info["cmdline"] or [])[:200]})
        except Exception:
            pass
    return {"total": int(vm.total), "available": int(vm.available),
            "used": int(vm.used), "percent": float(vm.percent), "pythons": pythons}


def run_monitored(cmd, timeout_s=180):
    t0 = time.time()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    peak = 0
    while proc.poll() is None:
        try:
            peak = max(peak, int(psutil.Process(proc.pid).memory_info().rss))
        except Exception:
            pass
        if time.time() - t0 > timeout_s:
            proc.kill()
            break
        time.sleep(0.002)
    out, err = proc.communicate(timeout=5)
    return {"exitcode": proc.returncode, "peak_rss_bytes": peak,
            "wall_s": time.time() - t0,
            "stdout_tail": out[-500:], "stderr_tail": err[-500:]}


before = machine()
if len([p for p in before["pythons"] if "measure_guard_margin" not in p["cmdline"]
        and "guard_child" not in p["cmdline"]]) > 0:
    print("ATTENTION: autres processus Python:", before["pythons"], flush=True)

ginfo = resolve_guard_bytes(None)
guard = ginfo["effective_bytes"]
safe_target = max(256 * 1024 * 1024, guard - 512 * 1024 * 1024)

# 1) Montee sans OOM sous la garde
alloc = run_monitored([sys.executable, CHILD, "alloc", str(safe_target)], timeout_s=180)
after_alloc = machine()

# 2) La garde coupe proprement
cut = run_monitored([sys.executable, CHILD, "guard", str(guard), "0.005"], timeout_s=180)
after_cut = machine()

# 3) Kill au niveau du moteur par etapes, plan qui bride la garde a 1,5 Go
shutil.copy(os.path.join(TOOLS, "_ram_hog_stage.py"),
            os.path.join(PALIER2, "_ram_hog_stage.py"))
run_dir = r"C:\Users\Camille\AppData\Local\Temp\ram_hog_run"
if os.path.exists(run_dir):
    shutil.rmtree(run_dir)
plan = {
    "name": "test_garde_plan",
    "run_dir": run_dir,
    "guard_bytes": 1_500_000_000,
    "disk_reserve_bytes": 128_000_000,
    "stages": [{
        "id": "hog", "label": "allocation jusqu'a garde", "module": "_ram_hog_stage",
        "func": "compute", "inputs": {}, "outputs": [], "free_inputs": False, "args": {},
    }],
}
summary = engine.run_plan(plan, resume=False, force=True, quiet=True)
row = engine._load_trace(os.path.join(run_dir, "trace.jsonl"))[-1]
after_engine = machine()

out = {
    "timestamp": time.time(),
    "machine_before": before,
    "guard_info": ginfo,
    "dynamic_guard_bytes": guard,
    "dynamic_guard_Go": round(guard / 1e9, 3),
    "alloc_below_guard": {"target_bytes": safe_target,
                          "target_Go": round(safe_target / 1e9, 3),
                          **alloc, "machine_after": after_alloc},
    "guard_cut_dynamic": {"limit_bytes": guard,
                          "overshoot_bytes": max(0, cut["peak_rss_bytes"] - guard),
                          "overshoot_Mo": round(max(0, cut["peak_rss_bytes"] - guard) / 1e6, 1),
                          **cut, "machine_after": after_cut},
    "engine_guard_cut_plan_bridged": {
        "summary": summary, "trace_row": row, "machine_after": after_engine,
    },
    "checks": {
        "alloc_ok_no_oom": alloc["exitcode"] == 0,
        "guard_cut_exit_42": cut["exitcode"] == 42,
        "guard_cut_peak_near_limit": abs(cut["peak_rss_bytes"] - guard) < 300_000_000,
        "engine_guard_killed": row["status"] == "guard_killed",
        "engine_guard_logged_plan_value": row["guard_bytes"] == 1_500_000_000,
        "engine_guard_source_plan": row["guard_source"] == "plan",
        "system_kept_margin_after_cut": after_cut["available"] > 500_000_000,
    },
}
with open(out_json, "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=1)
print(json.dumps(out, ensure_ascii=False, indent=1))
