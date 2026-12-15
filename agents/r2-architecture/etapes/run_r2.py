"""Plans et execution des experiences R2 par etapes / par paquets."""
import argparse
import os
import shutil
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from pulse_essaim.engine import run_plan
from pulse_essaim.measure import GUARD_BYTES, DISK_GUARD_BYTES

DEFAULT_GUARD = int(GUARD_BYTES)
DEFAULT_DISK_GUARD = int(DISK_GUARD_BYTES)


def make_train_plan(run_dir, train_path, steps=5, effective_batch=64, micro_batch=16,
                    parts_per_step=None, model="conv", width=76, lr=0.5, ema=0.998,
                    seed=0, dtype="float32", threads=1, lr_schedule="cosine",
                    guard_bytes=DEFAULT_GUARD, disk_guard_bytes=DEFAULT_DISK_GUARD,
                    do_probe=True, do_export=True):
    n_micro = effective_batch // micro_batch
    if parts_per_step is None:
        parts_per_step = 1
    assert n_micro % parts_per_step == 0
    stages = [{
        "id": "init_model", "label": "initialisation conv/GRU + SGD(Nesterov) + EMA",
        "module": "r2_stages", "func": "init_model",
        "args": {"model": model, "width": width, "seed": seed, "lr": lr, "ema": ema,
                 "total_steps": steps, "dtype": dtype, "threads": threads},
        "inputs": {}, "outputs": ["state.pt"], "free_inputs": False,
    }]
    prev = "ckpt/init_model/state.pt"
    for step in range(steps):
        for part in range(parts_per_step):
            sid = f"train_s{step:03d}_p{part:02d}"
            stages.append({
                "id": sid,
                "label": f"pas {step} partie {part}/{parts_per_step} "
                         f"(lot {effective_batch}, micro {micro_batch})",
                "module": "r2_stages", "func": "train_part",
                "args": {"train_path": train_path, "effective_batch": effective_batch,
                         "micro_batch": micro_batch, "part": part, "n_parts": parts_per_step,
                         "step": step, "lr_schedule": lr_schedule, "threads": threads},
                "inputs": {"state": prev}, "outputs": ["state.pt"], "free_inputs": True,
            })
            prev = f"ckpt/{sid}/state.pt"
    if do_probe:
        stages.append({
            "id": "probe", "label": "logits sur 8 x 32 jetons fixes",
            "module": "r2_stages", "func": "probe",
            "args": {"threads": threads},
            "inputs": {"state": prev}, "outputs": ["probe_logits.npy"],
            "free_inputs": False,
        })
    if do_export:
        stages.append({
            "id": "export", "label": "resume JSON (pertes, hash des poids)",
            "module": "r2_stages", "func": "export",
            "args": {},
            "inputs": {"state": prev}, "outputs": ["metrics.json"],
            "free_inputs": False,
        })
    return {"name": os.path.basename(run_dir), "run_dir": run_dir,
            "guard_bytes": guard_bytes, "disk_guard_bytes": disk_guard_bytes,
            "stages": stages,
            "meta": {"model": model, "width": width, "seed": seed, "steps": steps,
                     "effective_batch": effective_batch, "micro_batch": micro_batch,
                     "parts_per_step": parts_per_step, "lr": lr, "lr_schedule": lr_schedule,
                     "dtype": dtype, "train_path": train_path}}


def make_eval_plan(run_dir, state_path, val_path, chars_per_token, n_chunks=4,
                   step=0, threads=1, guard_bytes=DEFAULT_GUARD,
                   disk_guard_bytes=DEFAULT_DISK_GUARD):
    stages = []
    inputs = {}
    for k in range(n_chunks):
        sid = f"eval_chunk_{k}"
        stages.append({
            "id": sid, "label": f"bpc validation morceau {k}/{n_chunks}",
            "module": "r2_stages", "func": "eval_chunk",
            "args": {"val_path": val_path, "chunk": k, "n_chunks": n_chunks,
                     "threads": threads},
            "inputs": {"state": state_path}, "outputs": ["partial.json"],
            "free_inputs": False,
        })
        inputs[f"part{k}"] = f"ckpt/{sid}/partial.json"
    stages.append({
        "id": "eval_final", "label": "somme ordonnee des morceaux, bpc final",
        "module": "r2_stages", "func": "eval_final",
        "args": {"n_chunks": n_chunks, "chars_per_token": chars_per_token, "step": step},
        "inputs": inputs, "outputs": ["bpc.json"], "free_inputs": False,
    })
    return {"name": os.path.basename(run_dir), "run_dir": run_dir,
            "guard_bytes": guard_bytes, "disk_guard_bytes": disk_guard_bytes,
            "stages": stages,
            "meta": {"val_path": val_path, "chars_per_token": chars_per_token,
                     "n_chunks": n_chunks, "step": step}}


def make_naive_plan(run_dir, train_path, batch, model="conv", width=76, seed=0,
                    guard_bytes=DEFAULT_GUARD, disk_guard_bytes=DEFAULT_DISK_GUARD):
    return {
        "name": os.path.basename(run_dir), "run_dir": run_dir,
        "guard_bytes": guard_bytes, "disk_guard_bytes": disk_guard_bytes,
        "stages": [{
            "id": f"naive_b{batch}", "label": f"un pas naif, lot {batch} en RAM",
            "module": "r2_stages", "func": "naive_step",
            "args": {"train_path": train_path, "batch": batch, "model": model,
                     "width": width, "seed": seed, "threads": 1},
            "inputs": {}, "outputs": [], "free_inputs": False,
        }],
        "meta": {"batch": batch, "mode": "naive"},
    }


def make_guard_plan(run_dir, guard_bytes=DEFAULT_GUARD,
                    disk_guard_bytes=DEFAULT_DISK_GUARD):
    return {
        "name": os.path.basename(run_dir), "run_dir": run_dir,
        "guard_bytes": guard_bytes, "disk_guard_bytes": disk_guard_bytes,
        "stages": [{
            "id": "alloc_until_guard", "label": "allocation de blocs 64 Mo jusqu'a la garde",
            "module": "r2_stages", "func": "alloc_chunks",
            "args": {"chunk_bytes": 64 * 1024 * 1024},
            "inputs": {}, "outputs": [], "free_inputs": False,
        }],
        "meta": {"mode": "guard", "guard_bytes": guard_bytes},
    }


def run_scenario(name, plan, force=True):
    if force and os.path.isdir(plan["run_dir"]):
        shutil.rmtree(plan["run_dir"])
    print(f"=== {name} ({len(plan['stages'])} etapes)", flush=True)
    s = run_plan(plan, force=force)
    print(f"RESULT {name} failed={s['failed_stage']} wall={s['wall_total_s']:.2f}s",
          flush=True)
    return s


def run_all(train_bin, val_bin, runs_dir, chars_per_token):
    os.makedirs(runs_dir, exist_ok=True)
    out = {}
    # 1. invariance: graines egales, lot 64 entier contre 4 micro-lots de 16
    for dtype in ("float32", "float64"):
        tag = "fp32" if dtype == "float32" else "fp64"
        out[f"inv_full_{tag}"] = run_scenario(
            f"inv_full_{tag}",
            make_train_plan(os.path.join(runs_dir, f"inv_full_{tag}"), train_bin,
                            steps=2, effective_batch=64, micro_batch=64, parts_per_step=1,
                            dtype=dtype))["failed_stage"]
        out[f"inv_accum_{tag}"] = run_scenario(
            f"inv_accum_{tag}",
            make_train_plan(os.path.join(runs_dir, f"inv_accum_{tag}"), train_bin,
                            steps=2, effective_batch=64, micro_batch=16, parts_per_step=4,
                            dtype=dtype))["failed_stage"]
    # 2. mesures memoire/temps: accumulation de gros lots
    for eff, parts in ((64, 1), (256, 4), (1024, 8)):
        name = f"accum_bs{eff}"
        out[name] = run_scenario(
            name, make_train_plan(os.path.join(runs_dir, name), train_bin,
                                  steps=1, effective_batch=eff, micro_batch=16,
                                  parts_per_step=parts, do_probe=False))["failed_stage"]
    # 3. lots naifs (un processus, tout en RAM)
    for b in (64, 256, 512, 1024):
        name = f"naive_bs{b}"
        out[name] = run_scenario(
            name, make_naive_plan(os.path.join(runs_dir, name), train_bin, b))["failed_stage"]
    # 4. garde memoire: doit etre tuee vers 5,80 Go
    out["guard_mem"] = run_scenario(
        "guard_mem", make_guard_plan(os.path.join(runs_dir, "guard_mem")))["failed_stage"]
    # 5. garde-fou disque: reserve au-dessus du libre -> refus avant execution
    free = __import__("pulse_essaim.measure", fromlist=["disk_free_bytes"]).disk_free_bytes(runs_dir)
    out["guard_disk"] = run_scenario(
        "guard_disk",
        make_train_plan(os.path.join(runs_dir, "guard_disk"), train_bin, steps=1,
                        effective_batch=64, micro_batch=64,
                        disk_guard_bytes=free + 1_000_000_000))["failed_stage"]
    # 6. donnees reelles: 3 pas full lot 64 + evaluation val en 4 morceaux
    run_dir = os.path.join(runs_dir, "real_train")
    out["real_train"] = run_scenario(
        "real_train",
        make_train_plan(run_dir, train_bin, steps=3, effective_batch=64, micro_batch=64,
                        parts_per_step=1))["failed_stage"]
    state = os.path.join(run_dir, "ckpt", "train_s002_p00", "state.pt")
    out["real_eval"] = run_scenario(
        "real_eval",
        make_eval_plan(os.path.join(runs_dir, "real_eval"), state, val_bin,
                       chars_per_token, n_chunks=4, step=3))["failed_stage"]
    import json
    with open(os.path.join(runs_dir, "run_all.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a1 = sub.add_parser("all")
    a1.add_argument("--train-bin", required=True)
    a1.add_argument("--val-bin", required=True)
    a1.add_argument("--runs-dir", required=True)
    a1.add_argument("--chars-per-token", type=float, default=2.410144588142255)
    a = ap.parse_args()
    if a.cmd == "all":
        print(run_all(a.train_bin, a.val_bin, a.runs_dir, a.chars_per_token))
