"""Orchestre les mesures sur les pas réels du socle (sous-processus séparés).

Usage : python run_measure_socle.py [--reps 3] [--out mesures/socle.json]
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODE_SCRIPT = HERE / "accel" / "measure_socle.py"


def run_one(mode: str, engine: str = "accel", psize: int = 1) -> dict:
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".json")
    name = tmp.name
    tmp.close()
    cmd = [sys.executable, str(MODE_SCRIPT), "--mode", mode, "--engine", engine,
           "--packet-size", str(psize), "--out", name]
    env = dict(os.environ)
    env.update({
        "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
        "PYTHONUNBUFFERED": "1",
    })
    proc = subprocess.run(cmd, env=env, cwd=str(HERE), stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          timeout=1800)
    if proc.returncode != 0:
        sys.stderr.write(proc.stderr.decode("utf-8", "replace")[-3000:])
        raise SystemExit(f"échec {mode}/{engine}/ps{psize}: rc={proc.returncode}")
    with open(name, "r", encoding="utf-8") as f:
        row = json.load(f)
    os.unlink(name)
    return row


def med(vals):
    vals = [v for v in vals if v is not None]
    return float(statistics.median(vals)) if vals else 0.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / "mesures" / "socle.json"))
    ap.add_argument("--reps", type=int, default=3)
    args = ap.parse_args()
    jobs = [
        ("direct", "accel", 1),
        ("packet", "baseline", 1),
        ("packet", "baseline", 2),
        ("packet", "accel", 1),
        ("packet", "accel", 2),
    ]
    rows: dict[str, list[dict]] = {}
    for mode, engine, psize in jobs:
        key = "direct" if mode == "direct" else f"{engine}_ps{psize}"
        rows[key] = []
        for rep in range(args.reps):
            print(f"[socle] {key} rep{rep} ...", flush=True)
            row = run_one(mode, engine, psize)
            rows[key].append(row)
            print(
                f"[socle] {key} rep{rep}: wall={row['total_wall_s']:.3f}s "
                f"cpu={row['total_proc_cpu_s']:.3f}s peak={row['peak_rss_bytes_wset']/1e6:.1f}MB "
                f"disk={row.get('disk_workdir_bytes', row.get('disk_dir_bytes', 0))/1e3:.0f}kB",
                flush=True,
            )
    ref = rows["direct"][0]
    invariance_ok = True
    for key, rlist in rows.items():
        for row in rlist:
            same = (
                row["state_sha256"] == ref["state_sha256"]
                and row["snapshots_sha256"] == ref["snapshots_sha256"]
                and row["loss_hex"] == ref["loss_hex"]
            )
            row["bit_identical"] = same
            invariance_ok = invariance_ok and same

    compute_keys = ("forward_s", "loss_s", "backward_s", "clip_s", "opt_s")
    d_per_step = []
    for row in rows["direct"]:
        d_per_step.append({
            "wall": statistics.mean(s["wall_s"] for s in row["per_step"]),
            "cpu": statistics.mean(s["cpu_s"] for s in row["per_step"]),
            "compute": statistics.mean(sum(s[k] for k in compute_keys) for s in row["per_step"]),
            "data": statistics.mean(s["data_s"] for s in row["per_step"]),
            "log": statistics.mean(s["log_wall_s"] for s in row["per_step"]),
            "ckpt": sum(s["checkpoint_wall_s"] for s in row["per_step"]) / max(1, len(row["per_step"])),
            "forward": statistics.mean(s["forward_s"] for s in row["per_step"]),
            "backward": statistics.mean(s["backward_s"] for s in row["per_step"]),
            "loss": statistics.mean(s["loss_s"] for s in row["per_step"]),
            "clip": statistics.mean(s["clip_s"] for s in row["per_step"]),
            "opt": statistics.mean(s["opt_s"] for s in row["per_step"]),
        })
    direct_summary = {
        "reps": args.reps,
        "steps": len(ref["per_step"]),
        "wall_per_step_s": med([x["wall"] for x in d_per_step]),
        "cpu_per_step_s": med([x["cpu"] for x in d_per_step]),
        "compute_wall_per_step_s": med([x["compute"] for x in d_per_step]),
        "data_wall_per_step_s": med([x["data"] for x in d_per_step]),
        "log_wall_per_step_s": med([x["log"] for x in d_per_step]),
        "checkpoint_forced_per_step_s": med([x["ckpt"] for x in d_per_step]),
        "management_per_step_s": med([x["wall"] - x["compute"] for x in d_per_step]),
        "management_fraction": med([
            (x["wall"] - x["compute"]) / x["wall"] if x["wall"] else 0.0 for x in d_per_step
        ]),
        "phases_wall_per_step_s_median": {
            k: med([x[k] for x in d_per_step])
            for k in ("data", "forward", "loss", "backward", "clip", "opt", "log", "ckpt")
        },
        "total_wall_s_median": med([r["total_wall_s"] for r in rows["direct"]]),
        "total_proc_cpu_s_median": med([r["total_proc_cpu_s"] for r in rows["direct"]]),
        "peak_rss_bytes_wset_max": max(r["peak_rss_bytes_wset"] for r in rows["direct"]),
        "peak_rss_bytes_guard_max": max(r["peak_rss_bytes_guard"] for r in rows["direct"]),
        "disk_dir_bytes": max(r["disk_dir_bytes"] for r in rows["direct"]),
        "disk_checkpoint_bytes": ref["disk_checkpoint_bytes"],
        "disk_log_bytes": ref["disk_log_bytes"],
        "checkpoint": next((r["checkpoint"] for r in rows["direct"] if r.get("checkpoint")), None),
        "checkpoint_model_hash": ref.get("checkpoint_model_hash"),
    }
    packet_summary = {}
    for key in ("baseline_ps1", "baseline_ps2", "accel_ps1", "accel_ps2"):
        rlist = rows[key]
        first = rlist[0]
        per_step_wall = [statistics.mean(s["wall_s"] for s in r["step_compute"]) for r in rlist]
        per_step_cpu = [statistics.mean(s["cpu_s"] for s in r["step_compute"]) for r in rlist]
        packet_summary[key] = {
            "reps": args.reps,
            "packet_size": first["packet_size"],
            "packets": first["packets"],
            "part_count": first["part_count"],
            "part_files": first["part_files"],
            "wall_per_step_s_median": med(per_step_wall),
            "cpu_per_step_s_median": med(per_step_cpu),
            "total_wall_s_median": med([r["total_wall_s"] for r in rlist]),
            "total_proc_cpu_s_median": med([r["total_proc_cpu_s"] for r in rlist]),
            "management_wall_s_median": med([r["management_wall_s"] for r in rlist]),
            "management_cpu_s_median": med([r["management_cpu_s"] for r in rlist]),
            "management_wall_per_step_s_median": med([r["management_wall_s"] / 4 for r in rlist]),
            "management_cpu_per_step_s_median": med([r["management_cpu_s"] / 4 for r in rlist]),
            "management_fraction_median": med([
                r["management_cpu_s"] / r["total_proc_cpu_s"] if r["total_proc_cpu_s"] else 0.0
                for r in rlist
            ]),
            "snapshot_cpu_per_step_s_median": med([r.get("snapshot_cpu_per_step_s", 0.0) for r in rlist]),
            "peak_rss_bytes_wset_max": max(r["peak_rss_bytes_wset"] for r in rlist),
            "disk_workdir_bytes": max(r["disk_workdir_bytes"] for r in rlist),
            "disk_output_bytes": max(r["disk_output_bytes"] for r in rlist),
            "disk_queue_bytes": max(r["disk_queue_bytes"] for r in rlist),
            "bit_identical": all(r["bit_identical"] for r in rlist),
            "checkpoint_probe": next((r.get("checkpoint_probe") for r in rlist if r.get("checkpoint_probe")), None),
        }
    for ps in (1, 2):
        b = packet_summary[f"baseline_ps{ps}"]
        a = packet_summary[f"accel_ps{ps}"]
        packet_summary[f"gain_ps{ps}"] = {
            "speedup_total_cpu": b["total_proc_cpu_s_median"] / a["total_proc_cpu_s_median"]
            if a["total_proc_cpu_s_median"] else None,
            "speedup_total_wall": b["total_wall_s_median"] / a["total_wall_s_median"]
            if a["total_wall_s_median"] else None,
            "speedup_management_cpu": b["management_cpu_s_median"] / a["management_cpu_s_median"]
            if a["management_cpu_s_median"] else None,
            "delta_management_cpu_per_step_s": b["management_cpu_per_step_s_median"]
            - a["management_cpu_per_step_s_median"],
        }
    from accel import resources_nt
    out = {
        "steps": ref["steps"],
        "machine": {
            "platform": sys.platform, "cpu_count": os.cpu_count(),
            "total_ram_bytes": resources_nt.mem_total_bytes(),
            "available_ram_end": resources_nt.mem_available_bytes(),
        },
        "invariance": {
            "state_sha256": ref["state_sha256"],
            "snapshots_sha256": ref["snapshots_sha256"],
            "loss_hex": ref["loss_hex"],
            "all_bit_identical": invariance_ok,
        },
        "summary": {"direct": direct_summary, "packet": packet_summary},
        "rows": rows,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    csv_path = out_path.with_suffix(".csv")
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow([
            "config", "paquet_pas", "repetitions", "mural_s_pas", "cpu_s_pas", "mural_total_s",
            "cpu_total_s", "gestion_cpu_s", "gestion_cpu_par_pas_s", "part_gestion",
            "pic_rss_o", "disque_o", "file_o", "paquets", "sha_poids", "identique",
        ])
        wr.writerow([
            "direct", 1, args.reps, round(direct_summary["wall_per_step_s"], 6),
            round(direct_summary["cpu_per_step_s"], 6),
            round(direct_summary["total_wall_s_median"], 6),
            round(direct_summary["total_proc_cpu_s_median"], 6),
            round(direct_summary["management_per_step_s"] * 4, 6),
            round(direct_summary["management_per_step_s"], 6),
            round(direct_summary["management_fraction"], 4),
            direct_summary["peak_rss_bytes_wset_max"], direct_summary["disk_dir_bytes"], 0, 4,
            ref["state_sha256"], True,
        ])
        for key in ("baseline_ps1", "baseline_ps2", "accel_ps1", "accel_ps2"):
            s = packet_summary[key]
            wr.writerow([
                key, s["packet_size"], args.reps, round(s["wall_per_step_s_median"], 6),
                round(s["cpu_per_step_s_median"], 6), round(s["total_wall_s_median"], 6),
                round(s["total_proc_cpu_s_median"], 6), round(s["management_cpu_s_median"], 6),
                round(s["management_cpu_per_step_s_median"], 6), round(s["management_fraction_median"], 4),
                s["peak_rss_bytes_wset_max"], s["disk_workdir_bytes"], s["disk_queue_bytes"],
                s["packets"], ref["state_sha256"], s["bit_identical"],
            ])
    print(json.dumps({
        "out": str(out_path), "csv": str(csv_path),
        "invariance_all_bit_identical": invariance_ok,
        "direct_wall_per_step_s": round(direct_summary["wall_per_step_s"], 4),
        "direct_cpu_per_step_s": round(direct_summary["cpu_per_step_s"], 4),
        "direct_mgmt_fraction": round(direct_summary["management_fraction"], 4),
        "gains": {k: packet_summary[k] for k in ("gain_ps1", "gain_ps2")},
    }, ensure_ascii=False, indent=2), flush=True)
    return 0 if invariance_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
