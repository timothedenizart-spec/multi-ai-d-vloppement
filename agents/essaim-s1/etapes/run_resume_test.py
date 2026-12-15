#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Test de reprise reelle sur S1 : plan court (4 blocs x 5 pas = 20 pas).

1. Une execution de reference (sans arret) est terminee.
2. Une execution est lancee puis son groupe de processus est tue par SIGKILL
   juste apres la fin de train_00 (pendant train_01).
3. Relance avec --resume : les etapes deja faites sont sautees, l'etape
   interrompue est refaite, le modele final doit etre identique au bit pres a
   la reference.

Usage : .venv/bin/python run_resume_test.py --train-ids <chemin/train_ids.bin>
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time

import torch

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from pulse_essaim import ckpt  # noqa: E402
from pulse_essaim.engine import run_plan  # noqa: E402

OUT_DIR = os.path.join(ROOT, "mesures")
GUARD_BYTES = 5_800_000_000


def build_plan(run_dir: str, train_ids: str, steps: int = 20,
               blocks: int = 4, batch: int = 64, seq: int = 128,
               d: int = 160, lr: float = 3e-3, seed: int = 1234,
               threads: int = 4, vocab: int = 1024) -> dict:
    per_block = steps // blocks
    cfg = {"vocab": vocab, "d": d, "batch": batch, "seq": seq, "lr": lr,
           "steps": steps, "seed": seed, "threads": threads}
    stages = [{
        "id": "init_model", "label": "init modele",
        "module": "pulse_essaim.s1_stages", "func": "init_model_stage",
        "args": {"config": cfg, "threads": threads},
        "inputs": {}, "outputs": ["state.pt"], "free_inputs": False,
    }]
    prev = "ckpt/init_model/state.pt"
    for b in range(blocks):
        sid = f"train_{b:02d}"
        stages.append({
            "id": sid, "label": f"pas {b*per_block}..{(b+1)*per_block}",
            "module": "pulse_essaim.s1_stages", "func": "train_block_stage",
            "args": {"steps": per_block, "train_ids": os.path.abspath(train_ids),
                     "threads": threads},
            "inputs": {"state": prev}, "outputs": ["state.pt"],
            "free_inputs": True,
        })
        prev = f"ckpt/{sid}/state.pt"
    stages.append({
        "id": "export_model", "label": "export modele",
        "module": "pulse_essaim.s1_stages", "func": "export_model_stage",
        "args": {"threads": threads}, "inputs": {"state": prev},
        "outputs": ["model.pt"], "free_inputs": False,
    })
    return {"name": "s1_resume_test", "run_dir": os.path.abspath(run_dir),
            "guard_bytes": GUARD_BYTES, "stages": stages, "meta": {"config": cfg}}


def read_trace(path: str) -> list[dict]:
    if not os.path.exists(path):
        return []
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def run_killed(plan_path: str, trace_path: str, log_path: str) -> dict:
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    with open(log_path, "wb") as log:
        proc = subprocess.Popen(
            [sys.executable, "-m", "pulse_essaim.engine", "--plan", plan_path],
            cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        t0 = time.time()
        killed_after = None
        while time.time() - t0 < 120:
            rows = read_trace(trace_path)
            ids = [r.get("stage_id") for r in rows if r.get("status") == "ok"]
            if "train_00" in ids and "train_01" not in ids:
                # train_00 vient de finir ; on laisse train_01 demarrer puis on tue.
                time.sleep(0.8)
                rows2 = read_trace(trace_path)
                ids2 = [r.get("stage_id") for r in rows2 if r.get("status") == "ok"]
                if "train_01" not in ids2:
                    try:
                        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    killed_after = "train_00"
                    break
            if proc.poll() is not None:
                break
            time.sleep(0.05)
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            proc.wait(timeout=10)
    return {"killed_after": killed_after, "returncode": proc.returncode}


def run_resumed(plan_path: str, log_path: str) -> int:
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    with open(log_path, "wb") as log:
        proc = subprocess.run(
            [sys.executable, "-m", "pulse_essaim.engine", "--plan", plan_path,
             "--resume"],
            cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=180,
        )
    return proc.returncode


def states_equal(a_path: str, b_path: str) -> dict:
    a = ckpt.load_torch(a_path)
    b = ckpt.load_torch(b_path)
    out = {"model_equal": True, "opt_equal": True, "sched_equal": a["sched"] == b["sched"],
           "rng_equal": a["rng"] == b["rng"], "step_equal": a["step"] == b["step"],
           "max_abs_diff": 0.0}
    for k in a["model"]:
        if not torch.equal(a["model"][k], b["model"][k]):
            out["model_equal"] = False
            d = (a["model"][k].float() - b["model"][k].float()).abs().max().item()
            out["max_abs_diff"] = max(out["max_abs_diff"], float(d))
    for k in a["opt"]["state"]:
        for kk in a["opt"]["state"][k]:
            x, y = a["opt"]["state"][k][kk], b["opt"]["state"][k][kk]
            if torch.is_tensor(x):
                if not torch.equal(x, y):
                    out["opt_equal"] = False
            elif x != y:
                out["opt_equal"] = False
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-ids", required=True)
    ap.add_argument("--run-dir", default=os.path.join(ROOT, "runs", "resume_test"))
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    base = os.path.abspath(args.run_dir)
    shutil.rmtree(base, ignore_errors=True)
    ref_dir = os.path.join(base, "reference")
    kill_dir = os.path.join(base, "tue")
    plan_ref = build_plan(ref_dir, args.train_ids)
    summary_ref = run_plan(plan_ref, quiet=True)

    plan_kill = build_plan(kill_dir, args.train_ids)
    os.makedirs(kill_dir, exist_ok=True)
    plan_path = os.path.join(kill_dir, "plan.json")
    with open(plan_path, "w", encoding="utf-8") as f:
        json.dump(plan_kill, f, ensure_ascii=False, indent=1)
    killed = run_killed(plan_path, os.path.join(kill_dir, "trace.jsonl"),
                        os.path.join(kill_dir, "runner_1.log"))
    rows_before = read_trace(os.path.join(kill_dir, "trace.jsonl"))
    t_resume = time.time()
    rc = run_resumed(plan_path, os.path.join(kill_dir, "runner_2.log"))
    resume_wall = time.time() - t_resume
    rows_after = read_trace(os.path.join(kill_dir, "trace.jsonl"))
    new_rows = rows_after[len(rows_before):]
    statuses = [(r["stage_id"], r["status"], bool(r.get("resumed")))
                for r in rows_after]
    cmp = states_equal(os.path.join(ref_dir, "ckpt", "train_03", "state.pt"),
                       os.path.join(kill_dir, "ckpt", "train_03", "state.pt"))
    report = {
        "config": plan_ref["meta"]["config"],
        "reference_failed_stage": summary_ref["failed_stage"],
        "reference_stages_ok": summary_ref["stages_ok"],
        "reference_wall_s": summary_ref["wall_total_s"],
        "arret_brutal": killed,
        "lignes_avant_reprise": [r["stage_id"] for r in rows_before],
        "reprise_returncode": rc,
        "reprise_wall_s": resume_wall,
        "lignes_nouvelles": [
            {"stage_id": r["stage_id"], "status": r["status"],
             "resumed": bool(r.get("resumed"))} for r in new_rows
        ],
        "trace_finale": statuses,
        "etapes_sautees_reprises": [r["stage_id"] for r in new_rows if r.get("resumed")],
        "comparaison_reference_reprise": cmp,
        "invariance_reprise": (rc == 0 and cmp["model_equal"] and cmp["opt_equal"]
                               and cmp["sched_equal"] and cmp["rng_equal"]),
    }
    out = os.path.join(OUT_DIR, "resume.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    print(json.dumps(report, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
