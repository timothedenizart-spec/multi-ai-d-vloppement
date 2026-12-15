import argparse
import os
import shutil
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from pulse_essaim.engine import run_plan
from run_b1_lm import shared_paths


def naive_plan(run_dir, batch):
    sp = shared_paths()
    return {
        "name": f"b8_naive_b{batch}", "run_dir": run_dir, "guard_bytes": 5_800_000_000,
        "stages": [{
            "id": f"gros_lot_{batch}", "label": f"un pas d'entrainement, lot {batch}",
            "module": "pulse_essaim.b8_stages", "func": "naive_train_step",
            "args": {"batch": batch, "train_ids": sp["train_ids"], "seed": 5},
            "inputs": {}, "outputs": [], "free_inputs": False,
        }],
        "meta": {"batch": batch},
    }


def accum_plan(run_dir, effective_batch, micro_batch=16, stage_micro=16):
    sp = shared_paths()
    stages = [{
        "id": "init_model", "label": "initialisation du modele",
        "module": "pulse_essaim.b1_stages", "func": "init_model",
        "args": {"seed": 5}, "inputs": {}, "outputs": ["state.pt"], "free_inputs": False,
    }]
    prev = "ckpt/init_model/state.pt"
    total_micro = effective_batch // micro_batch
    left = total_micro
    b = 0
    while left > 0:
        k = min(stage_micro, left)
        do_step = (left - k == 0)
        sid = f"accum_{b:02d}"
        stages.append({
            "id": sid, "label": f"micro-lots {total_micro-left}..{total_micro-left+k} (lot effectif {effective_batch})",
            "module": "pulse_essaim.b8_stages", "func": "accum_stage",
            "args": {"micro_batches": k, "micro_batch": micro_batch, "do_step": do_step,
                     "train_ids": sp["train_ids"], "seed": 5},
            "inputs": {"state": prev}, "outputs": ["state.pt"], "free_inputs": True,
        })
        prev = f"ckpt/{sid}/state.pt"
        left -= k
        b += 1
    return {"name": f"b8_accum_b{effective_batch}", "run_dir": run_dir,
            "guard_bytes": 5_800_000_000, "stages": stages,
            "meta": {"effective_batch": effective_batch, "micro_batch": micro_batch,
                     "micro_batches": total_micro, "stage_micro": stage_micro}}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["naive", "accum", "all"], default="all")
    ap.add_argument("--batches", nargs="+", type=int, default=[128, 512, 1024, 2048])
    ap.add_argument("--effs", nargs="+", type=int, default=[128, 512, 2048])
    ap.add_argument("--fresh", action="store_true")
    a = ap.parse_args()
    todo = []
    if a.mode in ("naive", "all"):
        todo += [("naive", b) for b in a.batches]
    if a.mode in ("accum", "all"):
        todo += [("accum", e) for e in a.effs]
    for mode, v in todo:
        run_dir = os.path.join(ROOT, "runs", f"b8_{mode}_b{v}")
        if a.fresh and os.path.exists(run_dir):
            shutil.rmtree(run_dir)
        plan = naive_plan(run_dir, v) if mode == "naive" else accum_plan(run_dir, v)
        summary = run_plan(plan)
        print("RESULT", mode, v, summary["failed_stage"], round(summary["wall_total_s"], 2), flush=True)
