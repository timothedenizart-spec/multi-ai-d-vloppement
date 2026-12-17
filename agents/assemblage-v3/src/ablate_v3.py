"""Ablations v3 sur les checkpoints finaux (ordres A et B), 5 graines."""
from __future__ import annotations

import argparse
import time

import numpy as np
import torch

from common import (
    ROOT, MemoryGuard, evaluate_phrases_batched, evaluate_val_batched, load_inputs,
    load_task_labels, load_test_large_rows, load_test_rows, make_cfg, save_json,
)
from pulse.langue import build_model
from swarm_v2 import ensure_static
from train_v3 import eval_selection, make_fixed_val_set
from v3_model import PulseV3

ABLATIONS = [
    "full",
    "sans_liaisons",
    "sans_pont_cle",
    "sans_memoire",
    "sans_melange_mlp",
    "sans_specialistes",
    "sans_routeur",
]


def apply_ablation(model: PulseV3, name: str):
    saved = {}
    if name == "full":
        pass
    elif name == "sans_liaisons":
        saved["flags"] = (model.use_key, model.use_memory, model.use_spec, model.use_mlp)
        model.use_key = model.use_memory = model.use_spec = model.use_mlp = False
    elif name == "sans_pont_cle":
        saved["use_key"] = model.use_key
        model.use_key = False
    elif name == "sans_memoire":
        saved["use_memory"] = model.use_memory
        model.use_memory = False
    elif name == "sans_melange_mlp":
        saved["use_mlp"] = model.use_mlp
        model.use_mlp = False
    elif name == "sans_specialistes":
        saved["use_spec"] = model.use_spec
        model.use_spec = False
    elif name == "sans_routeur":
        saved["router_mode"] = model.router_mode
        model.router_mode = "proximity"
    else:
        raise ValueError(name)

    def restore():
        if name == "sans_liaisons":
            model.use_key, model.use_memory, model.use_spec, model.use_mlp = saved["flags"]
        elif name == "sans_pont_cle":
            model.use_key = saved["use_key"]
        elif name == "sans_memoire":
            model.use_memory = saved["use_memory"]
        elif name == "sans_melange_mlp":
            model.use_mlp = saved["use_mlp"]
        elif name == "sans_specialistes":
            model.use_spec = saved["use_spec"]
        elif name == "sans_routeur":
            model.router_mode = saved["router_mode"]

    return restore


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--orders", default="A,B")
    ap.add_argument("--threads", type=int, default=1)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    orders = [o.strip() for o in args.orders.split(",") if o.strip()]
    tok, data = load_inputs()
    rows40 = load_test_rows()
    rows_large = load_test_large_rows()
    task_labels = load_task_labels()
    xs_sel, ys_sel = make_fixed_val_set(data, 32)
    static = ensure_static(verbose=True)
    guard = MemoryGuard("ablate_v3").start()
    out_dir = ROOT / "work" / "full"
    per = []
    for order in orders:
        final_stage = "joint" if order == "A" else "frozen"
        for seed in seeds:
            ckpt = out_dir / f"v3_{order}_{final_stage}_s{seed}.pt"
            payload = torch.load(ckpt, map_location="cpu", weights_only=False)
            base = build_model(make_cfg(seed))
            model = PulseV3(base, static, seed=seed, with_bridges=True)
            model.load_state_dict(payload["model"], strict=True)
            cnt = np.load(out_dir / f"v3_counters_s{seed}.npz")
            model.spec.set_counters(cnt["n"], cnt["s"])
            model.eval()
            row = {"order": order, "seed": seed, "ablations": {}}
            for name in ABLATIONS:
                restore = apply_ablation(model, name)
                t0 = time.time()
                t40 = evaluate_phrases_batched(model, tok, rows40, batch_size=16)
                tl = evaluate_phrases_batched(model, tok, rows_large, batch_size=16)
                vs = evaluate_val_batched(model, data, 128, max_windows=256, batch_size=8)
                sel = None
                if model.with_bridges and model.use_spec and model.spec is not None:
                    mode = model.router_mode
                    sel = eval_selection(model, xs_sel, ys_sel, task_labels, mode=mode)
                row["ablations"][name] = {
                    "test_bpc_e10": t40["test_bpc"],
                    "test_bpc_large": tl["test_bpc"],
                    "val_bpc_sub256": vs["val_bpc"],
                    "selection": sel,
                    "seconds": time.time() - t0,
                }
                print(f"[ablate_v3 {order} s{seed}] {name:<18} test40 {t40['test_bpc']:.6f} "
                      f"large {tl['test_bpc']:.6f} val_sub {vs['val_bpc']:.6f} "
                      f"sel {(sel or {}).get('selection_acc', float('nan')):.4f} "
                      f"{time.time()-t0:.1f}s", flush=True)
                restore()
            per.append(row)
            del model, base
            print(f"[ablate_v3 {order} s{seed}] RSS {guard.peak:.3f} GiB", flush=True)
    agg = {}
    for order in orders:
        for name in ABLATIONS:
            entries = [r["ablations"][name] for r in per if r["order"] == order]
            vals = {}
            for k in ("test_bpc_e10", "test_bpc_large", "val_bpc_sub256"):
                xs = [e[k] for e in entries]
                vals[f"{k}_mean"] = float(np.mean(xs)); vals[f"{k}_std"] = float(np.std(xs))
            sel_xs = [e["selection"]["selection_acc"] for e in entries if e["selection"] is not None]
            vals["selection_acc_mean"] = float(np.mean(sel_xs)) if sel_xs else None
            vals["selection_acc_std"] = float(np.std(sel_xs)) if sel_xs else None
            agg[f"{order}:{name}"] = vals
        ref = agg[f"{order}:full"]
        for name in ABLATIONS:
            d = agg[f"{order}:{name}"]
            d["delta_test40_points"] = (d["test_bpc_e10_mean"] - ref["test_bpc_e10_mean"]) * 100.0
            d["delta_test_large_points"] = (d["test_bpc_large_mean"] - ref["test_bpc_large_mean"]) * 100.0
            d["delta_val_sub_points"] = (d["val_bpc_sub256_mean"] - ref["val_bpc_sub256_mean"]) * 100.0
    save_json(ROOT / "mesures" / "ablations_v3.json", {
        "definition": "delta = ablation - full (points; 1 pt = 0.01 bpc; positif = bpc plus haut = score qui tombe)",
        "seeds": seeds, "orders": orders, "ablations": ABLATIONS,
        "per_seed": per, "aggregate": agg, "peak_rss_gib": guard.peak,
    })
    guard.stop()
    print("[ablate_v3] FINI", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
