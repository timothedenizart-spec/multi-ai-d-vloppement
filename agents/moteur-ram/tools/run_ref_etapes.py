"""Lance l'etape de reference via le moteur par etapes pulse_essaim."""
import hashlib
import json
import os
import shutil
import sys

ROOT = r"C:\Users\Camille\.config\freebuff-desktop\local-projects\434ac42d-4e9e-44b4-bd3d-5d35b5ceee3f"
ETAPES = os.path.join(ROOT, "etapes", "agents", "etapes")
sys.path.insert(0, ETAPES)

from pulse_essaim import engine  # noqa: E402

out_json = sys.argv[1]
run_dir = sys.argv[2]
if os.path.exists(run_dir):
    shutil.rmtree(run_dir)
plan = {
    "name": "ref_ram_etapes",
    "run_dir": run_dir,
    "stages": [{
        "id": "ref_stage", "label": "reference deterministe",
        "module": "_ram_ref_stage", "func": "compute",
        "inputs": {}, "outputs": ["ref.bin"], "free_inputs": False, "args": {},
    }],
}
summary = engine.run_plan(plan, resume=False, force=True, quiet=True)
row = engine._load_trace(os.path.join(run_dir, "trace.jsonl"))[-1]
out = {"summary": summary, "trace_row": row,
       "output_sha256_file": hashlib.sha256(
           open(os.path.join(run_dir, "ckpt", "ref_stage", "ref.bin"), "rb").read()
       ).hexdigest()}
with open(out_json, "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=1)
print(json.dumps(out, ensure_ascii=False, indent=1))
