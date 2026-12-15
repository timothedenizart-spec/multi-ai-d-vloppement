"""Plan et execution de la brique 1b : entrainement du socle de langue en etapes."""
import argparse
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from pulse_essaim.engine import run_plan
from pulse_essaim import b1_stages

BPE_RUN = os.path.join(ROOT, "runs", "b1_bpe")


def shared_paths():
    return {
        "train_ids": os.path.join(BPE_RUN, "ckpt", "encode_train", "train_ids.npy"),
        "val_ids": os.path.join(BPE_RUN, "ckpt", "encode_val", "val_ids.npy"),
        "test_ids": os.path.join(BPE_RUN, "ckpt", "encode_test", "test_ids.npy"),
        "tok_chars": os.path.join(BPE_RUN, "ckpt", "tok_chars", "tok_chars.npy"),
    }


def build_plan(run_dir, n_blocks=15, steps_per_block=200, batch=16, lr=3e-3,
               eval_every=2, seq_chars_per_token=2.5842155517606598, seed=123):
    sp = shared_paths()
    total_steps = n_blocks * steps_per_block
    stages = [{
        "id": "init_model", "label": "initialisation du modele (605 568 param)",
        "module": "pulse_essaim.b1_stages", "func": "init_model",
        "args": {"seed": seed}, "inputs": {}, "outputs": ["state.pt"],
        "free_inputs": False,
    }]
    prev = "ckpt/init_model/state.pt"
    for b in range(n_blocks):
        sid = f"train_{b:02d}"
        stages.append({
            "id": sid, "label": f"entrainement pas {b*steps_per_block}..{(b+1)*steps_per_block}",
            "module": "pulse_essaim.b1_stages", "func": "train_block",
            "args": {"steps": steps_per_block, "total_steps": total_steps, "batch": batch,
                     "lr": lr, "train_ids": sp["train_ids"],
                     "chars_per_token": seq_chars_per_token},
            "inputs": {"state": prev}, "outputs": ["state.pt"], "free_inputs": True,
        })
        prev = f"ckpt/{sid}/state.pt"
        if (b + 1) % eval_every == 0:
            stages.append({
                "id": f"val_{b:02d}", "label": f"bpc validation apres bloc {b+1}",
                "module": "pulse_essaim.b1_stages", "func": "eval_split",
                "args": {"split": "val", "ids": sp["val_ids"], "tok_chars": sp["tok_chars"]},
                "inputs": {"state": prev}, "outputs": [], "free_inputs": False,
            })
    # evaluations finales
    stages.append({
        "id": "val_final", "label": "bpc validation final",
        "module": "pulse_essaim.b1_stages", "func": "eval_split",
        "args": {"split": "val", "ids": sp["val_ids"], "tok_chars": sp["tok_chars"]},
        "inputs": {"state": prev}, "outputs": [], "free_inputs": False,
    })
    stages.append({
        "id": "test_final", "label": "bpc test final",
        "module": "pulse_essaim.b1_stages", "func": "eval_split",
        "args": {"split": "test", "ids": sp["test_ids"], "tok_chars": sp["tok_chars"]},
        "inputs": {"state": prev}, "outputs": [], "free_inputs": False,
    })
    stages.append({
        "id": "export_model", "label": "export modele final (poids seuls)",
        "module": "pulse_essaim.b1_stages", "func": "merge_into",
        "args": {}, "inputs": {"state": prev}, "outputs": ["model.pt"], "free_inputs": False,
    })
    return {
        "name": "b1b_lm_train", "run_dir": run_dir, "guard_bytes": 5_800_000_000,
        "stages": stages,
        "meta": {"n_blocks": n_blocks, "steps_per_block": steps_per_block, "batch": batch,
                 "total_steps": total_steps, "lr": lr, "train_ids": sp["train_ids"]},
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default=os.path.join(ROOT, "runs", "b1_lm"))
    ap.add_argument("--blocks", type=int, default=15)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    plan = build_plan(a.run_dir, n_blocks=a.blocks, steps_per_block=a.steps, batch=a.batch)
    summary = run_plan(plan, force=a.force)
    print(summary)
