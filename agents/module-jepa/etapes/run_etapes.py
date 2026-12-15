"""Plan et execution de la brique JEPA par etapes (pulse_essaim.engine).

Usage :
  python run_etapes.py                      # prepare + init + blanchiment + encodage cible
                                            # + prediction latente + 6 pas de cooperation
                                            # + evaluation + mesures
  python run_etapes.py --resume             # reprise depuis la trace JSONL
  python run_etapes.py --force              # tout refaire
"""

import argparse
import csv
import json
import os
import resource
import shutil
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import brick  # noqa: E402
from pulse_essaim.engine import run_plan, _load_trace  # noqa: E402

GUARD_BYTES = 5_800_000_000


def build_plan(run_dir, prepared, cfg, guard_bytes=GUARD_BYTES):
    prep = "ckpt/prepare_data"
    st = "ckpt/whiten_init/state.pt"
    META = f"{prep}/meta.json"
    stages = [
        {
            "id": "prepare_data", "label": "lots fixes d'evaluation, d'entrainement et de blanchiment",
            "module": "jepa_stages", "func": "prepare_data",
            "args": {"prepared": prepared, "config_overrides": {
                "steps": cfg["steps"], "eval_batches": cfg["eval_batches"],
            }},
            "inputs": {}, "outputs": ["eval_batches.npy", "train_batches.npy", "whiten_idx.npy", "meta.json"],
            "free_inputs": False,
        },
        {
            "id": "init", "label": "initialisation LM + JEPA + AdamW",
            "module": "jepa_stages", "func": "init", "args": {},
            "inputs": {"meta": META}, "outputs": ["state.pt"], "free_inputs": False,
        },
        {
            "id": "whiten_init", "label": "blanchiment initial par paquets (256 fenetres)",
            "module": "jepa_stages", "func": "whiten_init", "args": {},
            "inputs": {
                "state": "ckpt/init/state.pt",
                "whiten_idx": f"{prep}/whiten_idx.npy",
                "meta": META,
            },
            "outputs": ["state.pt", "whitening.npy"], "free_inputs": False,
        },
        {
            "id": "encode_targets", "label": "encodage cible des lots d'evaluation par paquets",
            "module": "jepa_stages", "func": "encode_targets", "args": {},
            "inputs": {
                "state": st,
                "eval_batches": f"{prep}/eval_batches.npy",
                "meta": META,
            },
            "outputs": ["targets.npy"], "free_inputs": False,
        },
        {
            "id": "predict_latents", "label": "prediction latente + perte latente par paquets",
            "module": "jepa_stages", "func": "predict_latents", "args": {},
            "inputs": {
                "state": st,
                "eval_batches": f"{prep}/eval_batches.npy",
                "targets": "ckpt/encode_targets/targets.npy",
                "meta": META,
            },
            "outputs": ["z_hats.npy", "z_pool.npy", "latent_loss.json"],
            "free_inputs": False,
        },
    ]
    prev = st
    whiten_every = int(cfg["whiten_every"])
    for step in range(int(cfg["steps"])):
        sid = f"coop_step_{step:02d}"
        stages.append({
            "id": sid, "label": f"cooperation avec le LM : pas {step} (aux_sh, gradients equilibres)",
            "module": "jepa_stages", "func": "coop_step",
            "args": {"step": step},
            "inputs": {
                "state": prev,
                "train_batches": f"{prep}/train_batches.npy",
                "meta": META,
            },
            "outputs": ["state.pt"], "free_inputs": True,
            "keep_inputs": ["train_batches", "meta"],
        })
        prev = f"ckpt/{sid}/state.pt"
        if (step + 1) % whiten_every == 0:
            wid = f"coop_whiten_{step + 1:02d}"
            stages.append({
                "id": wid, "label": f"blanchiment periodique apres le pas {step + 1}",
                "module": "jepa_stages", "func": "coop_whiten", "args": {},
                "inputs": {
                    "state": prev,
                    "whiten_idx": f"{prep}/whiten_idx.npy",
                    "meta": META,
                },
                "outputs": ["state.pt", "whitening.npy"], "free_inputs": True,
                "keep_inputs": ["whiten_idx", "meta"],
            })
            prev = f"ckpt/{wid}/state.pt"
    stages.append({
        "id": "coop_eval", "label": "evaluation conjointe par paquets (somme float64 ordonnee)",
        "module": "jepa_stages", "func": "coop_eval", "args": {},
        "inputs": {
            "state": prev,
            "eval_batches": f"{prep}/eval_batches.npy",
            "meta": META,
        },
        "outputs": ["eval.json"], "free_inputs": False,
    })
    return {
        "name": "jepa_brique_etapes",
        "run_dir": run_dir,
        "guard_bytes": int(guard_bytes),
        "stages": stages,
        "meta": {"config": cfg, "prepared": prepared},
    }


def _stage_packet_info(row):
    m = row.get("metrics") or {}
    p = m.get("packets")
    if isinstance(p, dict):
        return p
    return {}


def export_mesures(run_dir, mesures_dir, plan, summary, parent_peak_rss, wall_total_s):
    os.makedirs(mesures_dir, exist_ok=True)
    rows = _load_trace(os.path.join(run_dir, "trace.jsonl"))
    # garder la derniere ligne par etape (reprise) en privilegians les non-resumed
    last = {}
    for r in rows:
        last[r["stage_id"]] = r
    ordered = [last[s["id"]] for s in plan["stages"] if s["id"] in last]
    fields = [
        "stage_id", "index", "label", "status", "resumed", "wall_s", "compute_s",
        "child_peak_rss", "vmhwm", "rss_start", "rss_end", "input_bytes",
        "output_bytes", "freed_bytes", "alloc_bytes", "packets", "units_total",
        "max_packet_units", "min_packet_units", "part_files", "disk_output_bytes",
        "disk_peak_bytes", "disk_guard_enabled", "oom_retries", "exitcode",
        "guard_tripped",
    ]
    csv_path = os.path.join(mesures_dir, "stages.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in ordered:
            p = _stage_packet_info(r)
            out_b = sum(int(o.get("bytes", 0)) for o in (r.get("outputs") or []))
            w.writerow({
                "stage_id": r["stage_id"],
                "index": r.get("index", ""),
                "label": r.get("label", ""),
                "status": r.get("status", ""),
                "resumed": r.get("resumed", False),
                "wall_s": round(float(r.get("wall_s") or 0.0), 4),
                "compute_s": round(float(r.get("compute_s") or 0.0), 4),
                "child_peak_rss": int(r.get("child_peak_rss") or 0),
                "vmhwm": int(r.get("vmhwm") or 0),
                "rss_start": int(r.get("rss_start") or 0),
                "rss_end": int(r.get("rss_end") or 0),
                "input_bytes": int(r.get("input_bytes") or 0),
                "output_bytes": int(out_b),
                "freed_bytes": int(r.get("freed_bytes") or 0),
                "alloc_bytes": int(r.get("alloc_bytes") or 0),
                "packets": int(p.get("packets", 0) or 0),
                "units_total": int(p.get("units_total", 0) or 0),
                "max_packet_units": int(p.get("max_packet_units", 0) or 0),
                "min_packet_units": int(p.get("min_packet_units", 0) or 0),
                "part_files": int(p.get("part_files", 0) or 0),
                "disk_output_bytes": int(p.get("disk_output_bytes", 0) or 0),
                "disk_peak_bytes": int(p.get("disk_peak_bytes", 0) or 0),
                "disk_guard_enabled": bool(p.get("disk_guard_enabled", False)),
                "oom_retries": int(p.get("oom_retries", 0) or 0),
                "exitcode": int(r.get("exitcode", 0) or 0),
                "guard_tripped": bool(r.get("guard_tripped", False)),
            })
    # trace complete (petite) et index des sorties
    shutil.copyfile(os.path.join(run_dir, "trace.jsonl"),
                    os.path.join(mesures_dir, "trace_etapes.jsonl"))
    stages_ok = [r for r in ordered if r.get("status") == "ok"]
    peaks = [int(r.get("child_peak_rss") or 0) for r in ordered]
    walls = [float(r.get("wall_s") or 0.0) for r in ordered]
    computes = [float(r.get("compute_s") or 0.0) for r in ordered]
    agg = {
        "run_dir": run_dir,
        "guard_bytes": plan["guard_bytes"],
        "plafond_paquets_bytes": int(brick.SAFETY_FRACTION * brick.CAP_BYTES),
        "n_stages": len(plan["stages"]),
        "n_stages_ok": len(stages_ok),
        "failed_stage": summary.get("failed_stage"),
        "wall_total_s": round(float(wall_total_s), 3),
        "somme_wall_stages_s": round(sum(walls), 3),
        "somme_compute_s": round(sum(computes), 3),
        "pic_enfant_max_bytes": max(peaks) if peaks else 0,
        "pic_enfant_max_stage": ordered[peaks.index(max(peaks))]["stage_id"] if peaks else "",
        "pic_parent_bytes": int(parent_peak_rss),
        "pic_global_bytes": int(max([parent_peak_rss] + peaks)) if peaks else int(parent_peak_rss),
        "marge_sous_garde_bytes": int(plan["guard_bytes"] - (max([parent_peak_rss] + peaks) if peaks else 0)),
        "marge_sous_ooms_604go_bytes": int(6_040_000_000 - (max([parent_peak_rss] + peaks) if peaks else 0)),
        "stages": [
            {
                "stage_id": r["stage_id"],
                "status": r.get("status"),
                "wall_s": round(float(r.get("wall_s") or 0.0), 4),
                "compute_s": round(float(r.get("compute_s") or 0.0), 4),
                "child_peak_rss": int(r.get("child_peak_rss") or 0),
            }
            for r in ordered
        ],
    }
    brick.write_json(os.path.join(mesures_dir, "etapes_summary.json"), agg)

    # index des sorties + valeurs scalaires
    last_state = None
    for s in plan["stages"]:
        row = last.get(s["id"])
        if row and row.get("status") == "ok" and s["id"] == "coop_eval":
            last_state = s["inputs"]["state"]
    index = {
        "run_dir": os.path.abspath(run_dir),
        "targets": os.path.join(run_dir, "ckpt/encode_targets/targets.npy"),
        "z_hats": os.path.join(run_dir, "ckpt/predict_latents/z_hats.npy"),
        "z_pool": os.path.join(run_dir, "ckpt/predict_latents/z_pool.npy"),
        "latent_loss": os.path.join(run_dir, "ckpt/predict_latents/latent_loss.json"),
        "whitening": os.path.join(run_dir, "ckpt/whiten_init/whitening.npy"),
        "eval": os.path.join(run_dir, "ckpt/coop_eval/eval.json"),
        "final_state": os.path.join(run_dir, last_state) if last_state else None,
    }
    brick.write_json(os.path.join(mesures_dir, "etapes_index.json"), index)

    def _load(p):
        if p and os.path.exists(p) and p.endswith(".json"):
            with open(p, encoding="utf-8") as f:
                return json.load(f)
        return None

    resultats = {
        "latent_loss": _load(index["latent_loss"]),
        "eval": _load(index["eval"]),
        "etapes_pas": [
            {
                "stage_id": s["id"],
                "metrics": {k: v for k, v in (last[s["id"]].get("metrics") or {}).items()
                            if k not in ("packets", "loss")},
                "packets": _stage_packet_info(last[s["id"]]),
            }
            for s in plan["stages"]
            if s["id"].startswith("coop_step_") and s["id"] in last
        ],
    }
    brick.write_json(os.path.join(mesures_dir, "etapes_resultats.json"), resultats)
    return agg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepared", default=brick.default_prepared())
    ap.add_argument("--run-dir", default=os.path.join(HERE, "runs", "etapes_brique"))
    ap.add_argument("--mesures-dir", default=os.path.join(HERE, "mesures"))
    ap.add_argument("--steps", type=int, default=brick.CONFIG["steps"])
    ap.add_argument("--eval-batches", type=int, default=brick.CONFIG["eval_batches"])
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--guard-bytes", type=int, default=GUARD_BYTES)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--no-export", action="store_true")
    a = ap.parse_args()

    cfg = dict(brick.CONFIG)
    cfg["steps"] = int(a.steps)
    cfg["eval_batches"] = int(a.eval_batches)
    if a.force and os.path.isdir(a.run_dir):
        shutil.rmtree(a.run_dir)
    plan = build_plan(a.run_dir, os.path.abspath(a.prepared), cfg, a.guard_bytes)
    os.makedirs(a.run_dir, exist_ok=True)
    t0 = time.time()
    summary = run_plan(plan, resume=True, force=a.force, quiet=False)
    wall = time.time() - t0
    parent_peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    print(json.dumps(summary, ensure_ascii=False))
    if not a.no_export:
        agg = export_mesures(a.run_dir, a.mesures_dir, plan, summary, parent_peak, wall)
        print("mesures ->", os.path.join(a.mesures_dir, "etapes_summary.json"),
              "pic max", agg["pic_global_bytes"], "wall", agg["wall_total_s"])
    return 0 if summary.get("failed_stage") is None else 1


if __name__ == "__main__":
    sys.exit(main())
