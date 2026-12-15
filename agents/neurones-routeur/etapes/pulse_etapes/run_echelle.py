"""Plan d'echelle : un stage par taille H, garde 5,80 Go, gouverneur 80 % de 6,21 Go."""
import argparse
import csv
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from pulse_essaim.engine import run_plan  # noqa: E402
from pulse_etapes.common import GUARD_BYTES, save_json  # noqa: E402


def build_plan(run_dir, neurons_list, seed=0, mode="paquets"):
    stages = []
    func = "stage_echelle_paquets" if mode == "paquets" else "stage_echelle_direct"
    for H in neurons_list:
        sid = f"echelle_{H}"
        stages.append({
            "id": sid, "label": f"banc de {H} neurones tagues ({mode})",
            "module": "pulse_etapes.echelle", "func": func,
            "args": {"neurons": int(H), "seed": int(seed)},
            "inputs": {}, "outputs": ["summary.json", "predictions.npy"],
            "free_inputs": False,
        })
    return {"name": "pulse_echelle", "run_dir": run_dir,
            "guard_bytes": GUARD_BYTES, "stages": stages,
            "meta": {"seed": seed, "neurons": [int(h) for h in neurons_list]}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--neurons", nargs="+", type=int,
                    default=[65536, 262144, 1048576, 2097152, 4194304, 8388608])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(ROOT / "mesures" / "runs" / "echelle"))
    ap.add_argument("--mode", choices=["paquets", "direct"], default="paquets")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    run_dir = Path(a.out)
    if a.force and run_dir.exists():
        import shutil
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    plan = build_plan(str(run_dir), a.neurons, seed=a.seed, mode=a.mode)
    summary = run_plan(plan, resume=not a.force, force=a.force, quiet=False)
    rows = []
    for line in open(run_dir / "trace.jsonl"):
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("resumed"):
            continue
        m = r.get("metrics", {})
        rows.append({
            "neurons": m.get("neurons"), "status": r["status"],
            "packets": m.get("packets"), "max_packet_units": m.get("max_packet_units"),
            "packet_units": json.dumps(m.get("packet_units")),
            "engine_compute_s": round(m.get("engine_compute_s") or 0, 3),
            "stage_s": round(m.get("stage_s") or 0, 3),
            "wall_s": round(r.get("wall_s") or 0, 3),
            "peak_rss_mb": round((r.get("child_peak_rss") or 0) / 1e6, 2),
            "rss_peak_sampled_mb": round((m.get("rss_peak_sampled") or 0) / 1e6, 2),
            "vmhwm_mb": round((m.get("vmhwm") or 0) / 1e6, 2),
            "disk_output_bytes": m.get("disk_output_bytes"),
            "labels_sha": m.get("labels_sha"),
            "predictions_sha": m.get("predictions_sha"),
            "core_ids": json.dumps(m.get("core_ids")),
            "guard_mb": round(GUARD_BYTES / 1e6, 1),
            "mode": a.mode,
        })
    if rows:
        meas = ROOT / "mesures"
        stem = "echelle" if a.mode == "paquets" else "echelle_direct"
        with open(meas / f"{stem}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        save_json(meas / f"{stem}.json", {"summary": summary, "rows": rows})
    print(json.dumps(summary, indent=1))
    print(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
