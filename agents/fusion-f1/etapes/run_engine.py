"""Execution du moteur par etapes pour la brique fusion P.U.L.S.E."""
import time

T_PROC = time.time()

import argparse  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import sys  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from pulse_essaim.engine import GUARD_BYTES, run_plan  # noqa: E402


def block_sizes(steps, blocks):
    base, rem = divmod(int(steps), int(blocks))
    return [base + (1 if i < rem else 0) for i in range(int(blocks))]


def build_plan(run_dir, arm, data_dir, steps, blocks, seed=0, lr=0.2,
               batch=24, seq_len=128, gen_blocks=2, gen_new=16,
               prompt_start=1000, prompt_len=16, threads=4):
    sizes = block_sizes(steps, blocks)
    stages = [{
        "id": "init_model", "label": f"initialisation {arm}",
        "module": "stages", "func": "init_model",
        "args": {"arm": arm, "data_dir": data_dir, "seed": seed, "lr": lr,
                 "threads": threads},
        "inputs": {}, "outputs": ["state.pt"], "free_inputs": False,
    }]
    prev = "ckpt/init_model/state.pt"
    for b, n in enumerate(sizes):
        sid = f"train_{b:02d}"
        stages.append({
            "id": sid, "label": f"entrainement {b + 1}/{blocks} ({n} pas)",
            "module": "stages", "func": "train_block",
            "args": {"arm": arm, "data_dir": data_dir, "steps": n,
                     "total_steps": steps, "lr": lr, "batch": batch,
                     "seq_len": seq_len, "threads": threads},
            "inputs": {"state": prev}, "outputs": ["state.pt"], "free_inputs": True,
        })
        prev = f"ckpt/{sid}/state.pt"
    for split in ("val", "test"):
        stages.append({
            "id": f"eval_{split}", "label": f"bpc {split}",
            "module": "stages", "func": "eval_split",
            "args": {"arm": arm, "data_dir": data_dir, "split": split,
                     "lr": lr, "threads": threads},
            "inputs": {"state": prev}, "outputs": [], "free_inputs": False,
        })
    prev_ids = None
    for b in range(gen_blocks):
        sid = f"gen_{b:02d}"
        inputs = {"state": prev}
        if b > 0:
            inputs["ids"] = prev_ids
        stages.append({
            "id": sid, "label": f"generation bloc {b + 1}/{gen_blocks}",
            "module": "stages", "func": "gen_block",
            "args": {"arm": arm, "data_dir": data_dir, "block": b, "n_new": gen_new,
                     "prompt_start": prompt_start, "prompt_len": prompt_len,
                     "lr": lr, "threads": threads},
            "inputs": inputs, "outputs": ["ids.json"], "free_inputs": False,
        })
        prev_ids = f"ckpt/{sid}/ids.json"
    return {
        "name": f"fusion_etapes_{arm}", "run_dir": run_dir,
        "guard_bytes": GUARD_BYTES, "stages": stages,
        "meta": {"arm": arm, "steps": steps, "blocks": blocks, "seed": seed,
                 "lr": lr, "batch": batch, "seq_len": seq_len,
                 "gen_blocks": gen_blocks, "gen_new": gen_new},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--blocks", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr", type=float, default=0.2)
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--seq-len", type=int, default=128)
    ap.add_argument("--gen-blocks", type=int, default=2)
    ap.add_argument("--gen-new", type=int, default=16)
    ap.add_argument("--prompt-start", type=int, default=1000)
    ap.add_argument("--prompt-len", type=int, default=16)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--result-json", required=True)
    a = ap.parse_args()
    plan = build_plan(a.run_dir, a.arm, a.data_dir, a.steps, a.blocks, a.seed, a.lr,
                      a.batch, a.seq_len, a.gen_blocks, a.gen_new, a.prompt_start,
                      a.prompt_len, a.threads)
    summary = run_plan(plan, force=True, quiet=True)
    sizes = block_sizes(a.steps, a.blocks)
    final_state = os.path.join(a.run_dir, "ckpt", f"train_{len(sizes) - 1:02d}", "state.pt")
    final_ids = os.path.join(a.run_dir, "ckpt", f"gen_{a.gen_blocks - 1:02d}", "ids.json")
    trace = os.path.join(a.run_dir, "trace.jsonl")
    out = {
        "mode": "engine", "arm": a.arm, "steps": a.steps, "blocks": a.blocks,
        "summary": summary, "wall_s": time.time() - T_PROC,
        "trace_path": trace, "final_state_path": final_state,
        "final_ids_path": final_ids,
    }
    os.makedirs(os.path.dirname(os.path.abspath(a.result_json)), exist_ok=True)
    with open(a.result_json, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(json.dumps({k: summary[k] for k in ("stages_total", "stages_ok",
                                               "failed_stage", "wall_total_s",
                                               "guard_bytes")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
