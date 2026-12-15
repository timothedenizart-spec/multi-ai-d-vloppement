#!/usr/bin/env python3
"""Build and run the R4 plan (teacher generation, cache, distillation, eval, export).

Every stage is a separate worker process launched by pulse_essaim.engine.
Paquet work (cache, eval reduction, export) uses the paquets-calcul PacketEngine
inside the stage worker. The run directory is outside the repo except for the
small trace/results copied by verify.py.
"""
import argparse
import json
import os
import shutil
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from pulse_essaim.engine import run_plan


def _split(total, blocks):
    base, rem = divmod(int(total), int(blocks))
    return [base + (1 if i < rem else 0) for i in range(int(blocks))]


def build_full_plan(a):
    data_dir = os.path.abspath(a.data_dir)
    run_dir = os.path.abspath(a.run_dir)
    with open(os.path.join(data_dir, "vocab.json"), "r", encoding="utf-8") as f:
        vocab_size = len(json.load(f))
    stages = []
    t_steps = _split(a.teacher_steps, a.teacher_blocks)
    s_steps = _split(a.student_steps, a.student_blocks)
    rows = int(a.rows)
    stride, win_batch = 64, 8
    group_rows = stride * win_batch
    if rows % (group_rows * a.cache_chunks) != 0:
        raise SystemExit("rows must be a multiple of stride*win_batch*cache_chunks")
    groups_per_chunk = (rows // group_rows) // a.cache_chunks

    stages.append({
        "id": "teacher_init", "label": "initialisation du professeur",
        "module": "r4_stages", "func": "teacher_init",
        "args": {"data_dir": data_dir, "seed": 0, "lr": 8e-4,
                 "total_steps": sum(t_steps), "threads": a.threads},
        "inputs": {}, "outputs": ["state.pt"], "free_inputs": False,
    })
    prev = "teacher_init"
    for i, n in enumerate(t_steps):
        sid = f"teacher_train_{i:02d}"
        stages.append({
            "id": sid, "label": f"professeur : {n} pas ({i + 1}/{len(t_steps)})",
            "module": "r4_stages", "func": "teacher_train",
            "args": {"data_dir": data_dir, "steps": n, "batch": 32,
                     "threads": a.threads},
            "inputs": {"state": f"ckpt/{prev}/state.pt"},
            "outputs": ["state.pt"], "free_inputs": True,
        })
        prev = sid
    teacher_final = prev

    cache_ids = []
    for ci in range(a.cache_chunks):
        sid = f"cache_{ci:02d}"
        cache_ids.append(sid)
        g_lo = ci * groups_per_chunk
        g_hi = (ci + 1) * groups_per_chunk
        args = {"data_dir": data_dir, "rows": rows, "stride": stride,
                "win_batch": win_batch, "group_lo": g_lo, "group_hi": g_hi,
                "threads": a.threads, "bytes_per_unit": 8_000_000}
        if a.cache_max_packet_units is not None:
            args["packet_max_units"] = int(a.cache_max_packet_units)
        stages.append({
            "id": sid, "label": f"cache professeur : groupes {g_lo}..{g_hi}",
            "module": "r4_stages", "func": "cache_build",
            "args": args,
            "inputs": {"teacher": f"ckpt/{teacher_final}/state.pt"},
            "outputs": ["chunk.raw", "chunk.json"], "free_inputs": False,
        })
    stages.append({
        "id": "cache_merge", "label": "fusion des morceaux de cache (.npy)",
        "module": "r4_stages", "func": "cache_merge",
        "args": {"rows": rows, "vocab_size": vocab_size},
        "inputs": {f"chunk_{i:02d}": f"ckpt/{sid}/chunk.raw"
                   for i, sid in enumerate(cache_ids)},
        "outputs": ["cache.npy", "cache.json"], "free_inputs": True,
    })

    stages.append({
        "id": "student_init", "label": "initialisation de l'eleve",
        "module": "r4_stages", "func": "student_init",
        "args": {"data_dir": data_dir, "seed": 0, "lr": 3e-3,
                 "total_steps": sum(s_steps), "threads": a.threads},
        "inputs": {}, "outputs": ["state.pt"], "free_inputs": False,
    })
    prev = "student_init"
    for i, n in enumerate(s_steps):
        sid = f"student_train_{i:02d}"
        stages.append({
            "id": sid, "label": f"eleve distille : {n} pas ({i + 1}/{len(s_steps)})",
            "module": "r4_stages", "func": "student_train",
            "args": {"data_dir": data_dir, "steps": n, "batch": 32,
                     "temp": 1.0, "lam": 1.0, "threads": a.threads},
            "inputs": {"state": f"ckpt/{prev}/state.pt",
                       "cache": "ckpt/cache_merge/cache.npy"},
            "outputs": ["state.pt"], "free_inputs": True,
            "keep_inputs": ["cache"],
        })
        prev = sid
    student_final = prev
    stages.append({
        "id": "student_eval", "label": "evaluation bpc (reduction ordonnee par paquets)",
        "module": "r4_stages", "func": "student_eval",
        "args": {"data_dir": data_dir, "threads": a.threads, "batch": 64},
        "inputs": {"state": f"ckpt/{student_final}/state.pt"},
        "outputs": ["eval.json"], "free_inputs": False,
    })
    export_args = {"data_dir": data_dir, "threads": a.threads}
    if a.export_max_packet_units is not None:
        export_args["packet_max_units"] = int(a.export_max_packet_units)
    stages.append({
        "id": "student_export", "label": "export des poids par paquets",
        "module": "r4_stages", "func": "student_export",
        "args": export_args,
        "inputs": {"state": f"ckpt/{student_final}/state.pt"},
        "outputs": ["model.bin", "index.json", "export.json"],
        "free_inputs": False,
    })
    return {"name": "r4_full", "run_dir": run_dir,
            "guard_bytes": int(a.guard_bytes), "stages": stages,
            "meta": {"rows": rows, "teacher_steps": sum(t_steps),
                     "student_steps": sum(s_steps), "threads": a.threads}}


def build_guard_plan(a):
    run_dir = os.path.abspath(a.run_dir)
    return {
        "name": "r4_guard", "run_dir": run_dir,
        "guard_bytes": int(a.guard_bytes),
        "stages": [{
            "id": "guard_alloc", "label": "test de la garde memoire",
            "module": "r4_stages", "func": "guard_alloc",
            "args": {"target_bytes": int(a.guard_target_bytes),
                     "chunk_bytes": int(a.guard_chunk_bytes),
                     "sleep_s": float(a.guard_sleep)},
            "inputs": {}, "outputs": [], "free_inputs": False,
        }],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", choices=["full", "guard"], default="full")
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--teacher-steps", type=int, default=12)
    ap.add_argument("--teacher-blocks", type=int, default=3)
    ap.add_argument("--student-steps", type=int, default=120)
    ap.add_argument("--student-blocks", type=int, default=4)
    ap.add_argument("--rows", type=int, default=8192)
    ap.add_argument("--cache-chunks", type=int, default=2)
    ap.add_argument("--cache-max-packet-units", type=int, default=None)
    ap.add_argument("--export-max-packet-units", type=int, default=None)
    ap.add_argument("--guard-bytes", type=int, default=5_800_000_000)
    ap.add_argument("--guard-target-bytes", type=int, default=6_400_000_000)
    ap.add_argument("--guard-chunk-bytes", type=int, default=64 * 1024 * 1024)
    ap.add_argument("--guard-sleep", type=float, default=0.002)
    a = ap.parse_args()
    if a.fresh and os.path.exists(a.run_dir):
        shutil.rmtree(a.run_dir)
    os.makedirs(a.run_dir, exist_ok=True)
    plan = build_guard_plan(a) if a.plan == "guard" else build_full_plan(a)
    summary = run_plan(plan, resume=True, force=a.force, quiet=a.quiet)
    print(json.dumps({k: v for k, v in summary.items() if k != "run_dir"},
                     ensure_ascii=False, indent=1))
    sys.exit(0 if summary["failed_stage"] is None else 1)


if __name__ == "__main__":
    main()
