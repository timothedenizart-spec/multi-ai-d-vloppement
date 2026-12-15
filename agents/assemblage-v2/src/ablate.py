"""Ablations une par une sur les checkpoints conjoints v2 (3 graines)."""
from __future__ import annotations

import argparse
import time
from copy import deepcopy

import numpy as np
import torch

from common import (
    ROOT, MemoryGuard, evaluate_test_phrases, evaluate_val_batched, load_inputs,
    load_test_rows, make_cfg, save_json,
)
from pulse.langue import build_model
from swarm_v2 import create_dense_bank, ensure_static
from train_v2 import eval_selection, make_fixed_val_set
from v2_model import PulseV2

ABLATIONS = [
    "full_joint",
    "sans_liaisons",
    "sans_pont_cle",
    "sans_residu_cle",
    "sans_condition_tache",
    "sans_compteurs",
    "sans_routeur",
    "sans_specialistes",
    "sans_memoire",
    "sans_melange_mlp",
]


def apply_ablation(model: PulseV2, name: str):
    """Retourne une fonction de restauration."""
    saved = {}
    if name == "full_joint":
        pass
    elif name == "sans_liaisons":
        saved["flags"] = (model.use_key, model.use_memory, model.use_spec, model.use_mlp)
        model.use_key = model.use_memory = model.use_spec = model.use_mlp = False
    elif name == "sans_pont_cle":
        saved["use_key"] = model.use_key
        model.use_key = False
    elif name == "sans_residu_cle":
        saved["key_gate"] = model.key.gate.data.clone()
        model.key.gate.data.zero_()
    elif name == "sans_condition_tache":
        saved["task_scale"] = model.spec.task_scale.data.clone()
        model.spec.task_scale.data.zero_()
    elif name == "sans_compteurs":
        saved["counter_scale"] = model.spec.counter_scale.data.clone()
        model.spec.counter_scale.data.zero_()
    elif name == "sans_routeur":
        saved["router_mode"] = model.router_mode
        model.router_mode = "proximity"
    elif name == "sans_specialistes":
        saved["use_spec"] = model.use_spec
        model.use_spec = False
    elif name == "sans_memoire":
        saved["use_memory"] = model.use_memory
        model.use_memory = False
    elif name == "sans_melange_mlp":
        saved["use_mlp"] = model.use_mlp
        model.use_mlp = False
    else:
        raise ValueError(name)

    def restore():
        if name == "sans_liaisons":
            model.use_key, model.use_memory, model.use_spec, model.use_mlp = saved["flags"]
        elif name == "sans_pont_cle":
            model.use_key = saved["use_key"]
        elif name == "sans_residu_cle":
            model.key.gate.data.copy_(saved["key_gate"])
        elif name == "sans_condition_tache":
            model.spec.task_scale.data.copy_(saved["task_scale"])
        elif name == "sans_compteurs":
            model.spec.counter_scale.data.copy_(saved["counter_scale"])
        elif name == "sans_routeur":
            model.router_mode = saved["router_mode"]
        elif name == "sans_specialistes":
            model.use_spec = saved["use_spec"]
        elif name == "sans_memoire":
            model.use_memory = saved["use_memory"]
        elif name == "sans_melange_mlp":
            model.use_mlp = saved["use_mlp"]

    return restore


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--names", default=",".join(ABLATIONS))
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    names = [n for n in args.names.split(",") if n.strip()]
    tok, data = load_inputs()
    rows = load_test_rows()
    xs_sel, ys_sel = make_fixed_val_set(data, 32)
    static = ensure_static()
    guard = MemoryGuard("ablate")
    guard.start()
    dense = create_dense_bank(seed=0)
    print(f"[ablate] dense prêt RSS {guard.peak:.3f} GiB", flush=True)

    per_seed = []
    for seed in seeds:
        payload = torch.load(ROOT / "work" / "full" / f"joint_s{seed}.pt", map_location="cpu", weights_only=False)
        cfg = make_cfg(seed)
        base = build_model(cfg)
        model = PulseV2(base, static, dense, seed=seed, with_bridges=True)
        model.load_state_dict(payload["model"], strict=True)
        model.eval()
        cnt = np.load(ROOT / "work" / "full" / f"counters_s{seed}.npz")
        model.spec.set_counters(cnt["n"], cnt["s"])
        seed_rows = {"seed": seed, "ablations": {}}
        for name in names:
            restore = apply_ablation(model, name)
            t0 = time.time()
            test = evaluate_test_phrases(model, tok, rows)
            val = evaluate_val_batched(model, data, 128, max_windows=256, batch_size=8)
            sel = None
            if model.with_bridges and model.use_spec and model.spec is not None:
                mode = "proximity" if model.router_mode == "proximity" else "learned"
                if name == "sans_specialistes":
                    sel = None
                else:
                    sel = eval_selection(model, xs_sel, ys_sel, base_hidden=False, mode=mode)
            entry = {
                "test_bpc": test["test_bpc"],
                "val_bpc_sub256": val["val_bpc"],
                "selection": sel,
                "seconds": time.time() - t0,
            }
            seed_rows["ablations"][name] = entry
            print(f"[ablate s{seed}] {name:<20} test {test['test_bpc']:.6f} "
                  f"val_sub {val['val_bpc']:.6f} "
                  f"sel {(sel or {}).get('selection_acc', float('nan')):.4f} "
                  f"prox25 {(sel or {}).get('proximity25_acc', float('nan')):.4f} "
                  f"{time.time()-t0:.1f}s", flush=True)
            restore()
        per_seed.append(seed_rows)
        del model, base
        print(f"[ablate s{seed}] RSS {guard.peak:.3f} GiB", flush=True)

    # Agrégats moyenne ± écart-type par ablation, delta vs full_joint.
    agg = {}
    for name in names:
        test_vals = [s["ablations"][name]["test_bpc"] for s in per_seed]
        val_vals = [s["ablations"][name]["val_bpc_sub256"] for s in per_seed]
        sel_vals = [s["ablations"][name]["selection"]["selection_acc"] for s in per_seed
                    if s["ablations"][name]["selection"] is not None]
        p25_vals = [s["ablations"][name]["selection"]["proximity25_acc"] for s in per_seed
                    if s["ablations"][name]["selection"] is not None]
        agg[name] = {
            "test_bpc_mean": float(np.mean(test_vals)),
            "test_bpc_std": float(np.std(test_vals)),
            "val_sub256_mean": float(np.mean(val_vals)),
            "val_sub256_std": float(np.std(val_vals)),
            "selection_acc_mean": float(np.mean(sel_vals)) if sel_vals else None,
            "selection_acc_std": float(np.std(sel_vals)) if sel_vals else None,
            "proximity25_acc_mean": float(np.mean(p25_vals)) if p25_vals else None,
            "n_seeds": len(test_vals),
        }
    ref = agg["full_joint"]["test_bpc_mean"]
    for name in names:
        agg[name]["delta_test_bpc"] = agg[name]["test_bpc_mean"] - ref
        agg[name]["delta_test_points"] = (agg[name]["test_bpc_mean"] - ref) * 100.0
    out = {
        "ablation_order_definition": "bpc test sur 40 phrases fixes; 1 point = 0,01 bpc; delta = ablation - full_joint",
        "seeds": seeds,
        "per_seed": per_seed,
        "aggregate": agg,
        "peak_rss_gib": guard.peak,
    }
    save_json(ROOT / "mesures" / "ablations.json", out)
    guard.stop()
    print(f"[ablate] FINI peak {guard.peak:.3f} GiB", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
