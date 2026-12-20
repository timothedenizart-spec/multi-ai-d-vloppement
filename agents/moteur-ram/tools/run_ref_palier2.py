"""Lance l'etape de reference via le moteur par etapes (palier2) et ecrit le resultat."""
import json
import os
import shutil
import sys
import time

ROOT = r"C:\Users\Camille\.config\freebuff-desktop\local-projects\434ac42d-4e9e-44b4-bd3d-5d35b5ceee3f"
PALIER2 = os.path.join(ROOT, "work10", "agents", "etape10-palier2")
sys.path.insert(0, PALIER2)

from palier2 import engine  # noqa: E402

out_json = sys.argv[1]
run_dir = sys.argv[2]
plan_guard = sys.argv[3] if len(sys.argv) > 3 else None  # "none" = pas de cle
if os.path.exists(run_dir):
    shutil.rmtree(run_dir)
plan = {
    "name": "ref_ram_moteur",
    "run_dir": run_dir,
    "disk_reserve_bytes": 256_000_000,
    "stages": [{
        "id": "ref_stage",
        "label": "reference deterministe",
        "module": "_ram_ref_stage",
        "func": "compute",
        "inputs": {},
        "outputs": ["ref.bin"],
        "free_inputs": False,
        "args": {},
    }],
}
if plan_guard and plan_guard != "none":
    plan["guard_bytes"] = int(plan_guard)
t0 = time.time()
summary = engine.run_plan(plan, resume=False, force=True, quiet=True)
row = engine._load_trace(os.path.join(run_dir, "trace.jsonl"))[-1]
out = {"guard_plan_arg": plan_guard, "wall_s": time.time() - t0,
       "summary": summary, "trace_row": row,
       "output_sha256_file": __import__("hashlib").sha256(
           open(os.path.join(run_dir, "ckpt", "ref_stage", "ref.bin"), "rb").read()
       ).hexdigest()}
with open(out_json, "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=1)
print(json.dumps(out, ensure_ascii=False, indent=1))
