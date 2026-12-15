import argparse
import os
import shutil
import sys

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from pulse_essaim.engine import run_plan
from run_b1_lm import shared_paths, BPE_RUN


def build_plan(run_dir, model_path, seeds=(11, 22, 33), blocks=6, n_new=16, prompt_len=32):
    sp = shared_paths()
    test_ids = np.load(sp["test_ids"])
    bpe_state = os.path.join(BPE_RUN, "ckpt", "merge_14", "bpe_state.pkl")
    stages = []
    for seed in seeds:
        off = 1000 + seed * 137
        prompt = [int(v) for v in test_ids[off:off + prompt_len]]
        prev = None
        for b in range(blocks):
            sid = f"gen_s{seed}_b{b}"
            inputs = {} if b == 0 else {"ids": f"ckpt/{prev}/ids.json", "kv": f"ckpt/{prev}/kv.pt"}
            stages.append({
                "id": sid, "label": f"generation graine {seed}, bloc {b+1}/{blocks}",
                "module": "pulse_essaim.b7_stages", "func": "gen_block",
                "args": {"model_path": model_path, "bpe_state": bpe_state, "seed": seed,
                         "block": b, "n_new": n_new, "prompt": prompt, "temp": 0.8, "top_k": 40},
                "inputs": inputs, "outputs": ["ids.json", "kv.pt", "text.txt"],
                "free_inputs": True,
            })
            prev = sid
        stages.append({
            "id": f"gen_s{seed}_final", "label": f"texte final graine {seed}",
            "module": "pulse_essaim.b7_stages", "func": "final_text",
            "args": {"bpe_state": bpe_state, "seed": seed},
            "inputs": {"ids": f"ckpt/{prev}/ids.json"}, "outputs": ["final.txt"],
            "free_inputs": False,
        })
    stages.append({
        "id": "bpc_3_seeds", "label": "bpc sur 3 graines (sous-echantillons du test)",
        "module": "pulse_essaim.b7_stages", "func": "bpc_seeds",
        "args": {"model_path": model_path, "test_ids": sp["test_ids"],
                 "tok_chars": sp["tok_chars"], "seeds": [1, 2, 3]},
        "inputs": {}, "outputs": [], "free_inputs": False,
    })
    return {"name": "b7_generation", "run_dir": run_dir, "guard_bytes": 5_800_000_000,
            "stages": stages,
            "meta": {"seeds": list(seeds), "blocks": blocks, "n_new": n_new,
                     "prompt_len": prompt_len, "total_new": blocks * n_new}}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.join(ROOT, "runs", "b1_lm", "ckpt", "export_model", "model.pt"))
    ap.add_argument("--fresh", action="store_true")
    a = ap.parse_args()
    run_dir = os.path.join(ROOT, "runs", "b7_gen")
    if a.fresh and os.path.exists(run_dir):
        shutil.rmtree(run_dir)
    plan = build_plan(run_dir, a.model)
    summary = run_plan(plan)
    print(summary)
