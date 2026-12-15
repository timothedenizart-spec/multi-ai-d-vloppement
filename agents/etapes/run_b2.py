import argparse
import os
import shutil
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from pulse_essaim.engine import run_plan
from run_b1_lm import shared_paths, BPE_RUN


def build_plan(run_dir, base_state, steps=300, batch=16):
    sp = shared_paths()
    stages = [{
        "id": "norm_add", "label": "ajout normalisation avant lecture (+96 param)",
        "module": "pulse_essaim.b1_stages", "func": "add_readout_norm",
        "args": {"train_ids": sp["train_ids"], "test_ids": sp["test_ids"],
                 "tok_chars": sp["tok_chars"], "steps": steps, "batch": batch},
        "inputs": {"state": base_state}, "outputs": ["state_norm.pt"],
        "free_inputs": False,
    }]
    for split in ("val", "test"):
        stages.append({
            "id": f"norm_{split}", "label": f"bpc {split} avec normalisation entrainee",
            "module": "pulse_essaim.b1_stages", "func": "eval_split",
            "args": {"split": split, "ids": sp[f"{split}_ids"], "tok_chars": sp["tok_chars"]},
            "inputs": {"state": "ckpt/norm_add/state_norm.pt"}, "outputs": [],
            "free_inputs": False,
        })
    return {"name": "b2_normalisation", "run_dir": run_dir, "guard_bytes": 5_800_000_000,
            "stages": stages, "meta": {"base_state": base_state, "steps": steps}}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-state", default=os.path.join(ROOT, "runs", "b1_lm", "ckpt", "train_14", "state.pt"))
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--fresh", action="store_true")
    a = ap.parse_args()
    run_dir = os.path.join(ROOT, "runs", "b2_norm")
    if a.fresh and os.path.exists(run_dir):
        shutil.rmtree(run_dir)
    summary = run_plan(build_plan(run_dir, a.base_state, a.steps))
    print(summary)
