"""Lance un petit calcul de reference via le moteur de paquets et ecrit le resultat."""
import hashlib
import json
import os
import shutil
import sys
import time

ROOT = r"C:\Users\Camille\.config\freebuff-desktop\local-projects\434ac42d-4e9e-44b4-bd3d-5d35b5ceee3f"
PAQUETS = os.path.join(ROOT, "paquets-calcul", "agents", "paquets-calcul")
sys.path.insert(0, PAQUETS)

import engine  # noqa: E402
import resources as res  # noqa: E402

out_json = sys.argv[1]
workdir = sys.argv[2]
if os.path.exists(workdir):
    shutil.rmtree(workdir)
os.makedirs(workdir, exist_ok=True)


def compute(units):
    # Calcul deterministe simple, ordre strict des unites.
    h = hashlib.sha256()
    for u in units:
        h.update(int(u).to_bytes(4, "little"))
        h.update(b"ref")
    return h.digest()


cfg = engine.EngineConfig(max_packet_units=37, sampler_interval_s=0.002)
t0 = time.time()
eng = engine.PacketEngine(workdir, cfg)
r = eng.run(name="ref_paquets", units=range(0, 500), compute=compute,
            bytes_per_unit=40, destination=os.path.join(workdir, "out.bin"),
            keep_parts=False)
eng.close()
wall = time.time() - t0
out = {
    "wall_s": wall,
    "output_sha256": r.output_sha256,
    "packets": r.packets,
    "units_total": r.units_total,
    "vmhwm": r.vmhwm,
    "config": r.config,
    "result_fields": {k: getattr(r, k) for k in (
        "measured_cap_bytes_effective", "cap_ceiling_bytes",
        "mem_total_start", "mem_available_start", "guard_basis")
        if hasattr(r, k)},
}
with open(out_json, "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=1)
print(json.dumps(out, ensure_ascii=False, indent=1))
