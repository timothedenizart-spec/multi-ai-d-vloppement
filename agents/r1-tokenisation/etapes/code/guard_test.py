"""Tests courts des deux gardes : memoire (OOM) et disque."""
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from pulse_essaim.engine import run_plan
from pulse_essaim.measure import GUARD_BYTES


def run_guard_tests(base_dir, out_json):
    os.makedirs(base_dir, exist_ok=True)
    # 1) garde memoire : seuil de test 80 Mo, allocation progressive 200 Mo.
    mem_dir = os.path.join(base_dir, "guard_mem")
    shutil.rmtree(mem_dir, ignore_errors=True)
    plan_mem = {
        "name": "test_garde_memoire", "run_dir": mem_dir,
        "guard_bytes": 80_000_000,
        "stages": [{
            "id": "alloc", "label": "allocation 200 Mo sous garde 80 Mo",
            "module": "pulse_essaim.r1_stages", "func": "alloc_stage",
            "args": {"bytes": 200_000_000, "step_bytes": 4_000_000},
            "inputs": {}, "outputs": [], "free_inputs": False,
        }],
    }
    s_mem = run_plan(plan_mem, quiet=True)
    rows_mem = [json.loads(l) for l in open(os.path.join(mem_dir, "trace.jsonl"))]
    row_mem = rows_mem[-1]
    # 2) garde disque : marge exigee 10^15 octets -> refus attendu.
    disk_dir = os.path.join(base_dir, "guard_disk")
    shutil.rmtree(disk_dir, ignore_errors=True)
    plan_disk = {
        "name": "test_garde_disque", "run_dir": disk_dir,
        "guard_bytes": GUARD_BYTES,
        "stages": [{
            "id": "probe", "label": "sonde disque avec marge impossible",
            "module": "pulse_essaim.r1_stages", "func": "disk_probe",
            "args": {"bytes": 1024, "need_bytes": 1_000_000,
                     "min_free_bytes": 10 ** 15},
            "inputs": {}, "outputs": ["probe.npy"], "free_inputs": False,
        }],
    }
    s_disk = run_plan(plan_disk, quiet=True)
    rows_disk = [json.loads(l) for l in open(os.path.join(disk_dir, "trace.jsonl"))]
    row_disk = rows_disk[-1]
    res = {
        "memory_guard": {
            "test_guard_bytes": plan_mem["guard_bytes"],
            "production_guard_bytes": GUARD_BYTES,
            "status": row_mem["status"],
            "killed_by_guard": row_mem["killed_by_guard"],
            "exitcode": row_mem["exitcode"],
            "child_peak_rss": row_mem["child_peak_rss"],
            "wall_s": row_mem["wall_s"],
            "summary_failed_stage": s_mem["failed_stage"],
        },
        "disk_guard": {
            "status": row_disk["status"],
            "failed_stage": s_disk["failed_stage"],
            "error_head": (row_disk.get("error") or "")[:300],
            "outputs_exist": row_disk.get("outputs_exist"),
        },
        "production_margin": {
            "ceiling_bytes": 6_210_000_000,
            "guard_bytes": GUARD_BYTES,
            "observed_oom_bytes": 6_040_000_000,
            "margin_under_ceiling_bytes": 6_210_000_000 - GUARD_BYTES,
            "margin_under_oom_bytes": 6_040_000_000 - GUARD_BYTES,
        },
    }
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    base = sys.argv[1]
    out = sys.argv[2]
    run_guard_tests(base, out)
