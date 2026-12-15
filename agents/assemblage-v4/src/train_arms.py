"""Bras b (sans spécialiste) et c (MLP dense + spécialiste dense), ordre B, 3 graines.

Fork 6 processus (3 graines x 2 bras). Ordre B : conjoint 600 pas (batches 3601..4200)
puis ponts seuls 800 pas (batches 2801..3600, socle figé). lr socle 1.5e-3, ponts 3e-3.
Pas de val_full intermédiaire (gain de temps) : val_full final, test40, test élargi, gradient
par groupe aux paliers, portes, paramètres, RSS.
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common import (
    ROOT, MemoryGuard, evaluate_phrases_batched, evaluate_val_batched, load_inputs,
    load_task_labels, load_test_large_rows, load_test_rows, make_cfg, peak_rss_gib, save_json,
)
from pulse.langue import build_model
from pulse.tokenizer import token_batch
from swarm_v2 import ACTIVE_N, NEIGHBORS, ensure_static
from train_arms_routes import calibrate_counters, eval_selection, make_fixed_val_set
from v4_model import PulseV4

AUX_WEIGHT = 1.0
LR_BASE = 1.5e-3
LR_BRIDGE = 3e-3


def grad_groups(model: PulseV4) -> dict:
    spec = model.spec
    if spec is None:
        return {
            "socle": list(model.base.parameters()), "key": list(model.key.parameters()),
            "memory": list(model.memory.parameters()), "mlp": list(model.mlp.parameters()),
        }
    names = dict(spec.named_parameters())
    gain_params = [p for n, p in names.items() if n in ("gain_table", "out_gain")]
    gate_params = [p for n, p in names.items()
                   if n == "gate_scale" or n.startswith("gate_mlp.")]
    used = {id(p) for p in gain_params + gate_params}
    core = [p for n, p in names.items() if id(p) not in used]
    return {
        "socle": list(model.base.parameters()), "key": list(model.key.parameters()),
        "memory": list(model.memory.parameters()), "mlp": list(model.mlp.parameters()),
        "spec_core": core, "spec_gain": gain_params, "spec_gate": gate_params,
    }


def grad_norm_dict(groups: dict) -> dict:
    out = {}
    for name, params in groups.items():
        sq = 0.0
        nz = 0
        for p in params:
            if p.grad is not None:
                sq += float(p.grad.detach().pow(2).sum())
                nz += int((p.grad.detach() != 0).sum())
        out[name] = {"grad_norm": math.sqrt(sq), "nonzero_grad_elems": nz}
    return out


def train_phase(model, opt, data, seed, task_labels, start_batch, n_steps, phase,
                groups, guard, log_fh, tag, milestones):
    model.train()
    t0 = time.time()
    grad_events = {}
    for step in range(1, n_steps + 1):
        x, y, _ = token_batch(data, 8, 128, start_batch + step, seed=seed)
        tgt = task_labels[y]
        opt.zero_grad(set_to_none=True)
        out = model(x, return_internals=True)
        lm = F.cross_entropy(out["logits"].reshape(-1, out["logits"].shape[-1]), y.reshape(-1))
        key_ce = F.cross_entropy(out["key_task_logits"].reshape(-1, 10), tgt.reshape(-1))
        if out["route_task_logits"] is not None:
            route_ce = F.cross_entropy(out["route_task_logits"].reshape(-1, 10), tgt.reshape(-1))
            aux = key_ce + route_ce
        else:
            route_ce = torch.zeros((), dtype=lm.dtype)
            aux = key_ce
        loss = lm + AUX_WEIGHT * aux
        loss.backward()
        if step in milestones:
            grad_events[f"step_{step}"] = grad_norm_dict(groups)
        trainable = [p for p in model.parameters() if p.requires_grad]
        gnorm = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0))
        opt.step()
        if step <= 2 or step % 100 == 0 or step == n_steps:
            row = {"tag": tag, "phase": phase, "step": step, "batch": start_batch + step,
                   "lm_loss": float(lm.detach()), "key_ce": float(key_ce.detach()),
                   "route_ce": float(route_ce.detach()), "loss": float(loss.detach()),
                   "grad_norm": gnorm, "elapsed_s": time.time() - t0, "rss_gib": guard.peak}
            log_fh.write(json.dumps(row) + "\n"); log_fh.flush()
            print(f"[{tag} {phase} s{seed}] {step}/{n_steps} lm {row['lm_loss']:.4f} "
                  f"key {row['key_ce']:.4f} route {row['route_ce']:.4f} g {gnorm:.3f} "
                  f"{row['elapsed_s']:.1f}s", flush=True)
    return {"seconds": time.time() - t0, "grad_events": grad_events}


def run_one(arm, seed, args, tok, data, rows40, rows_large, task_labels, xs_sel, ys_sel, static):
    torch.set_num_threads(1)
    tag = f"{arm}_s{seed}"
    guard = MemoryGuard(f"arm_{tag}").start()
    out_dir = ROOT / "work" / "full"
    log_fh = (ROOT / "work" / "logs" / f"v4_{tag}.jsonl").open("w", encoding="utf-8")
    t0 = time.time()
    payload = torch.load(ROOT / "work" / "base" / f"base_s{seed}.pt", map_location="cpu", weights_only=False)
    cfg = make_cfg(seed, max_steps=2800)
    base = build_model(cfg)
    base.load_state_dict(payload["model"], strict=True)
    base.eval()
    model = PulseV4(base, static, seed=seed, variant=arm)
    model.eval()
    with torch.no_grad():
        xchk, ychk, _ = token_batch(data, 4, 128, 1, seed=seed)
        init_diff = (model(xchk)["logits"] - base(xchk)["logits"]).abs().max().item()
    if model.spec is not None:
        nc, sc, cal = calibrate_counters(base, model.spec, static, data, seed, task_labels)
        model.spec.set_counters(nc, sc)
        np.savez(out_dir / f"v4_counters_{arm}_s{seed}.npz", n=nc, s=sc)
    else:
        cal = {"note": "sans spécialiste : pas de compteurs"}
    metrics = {
        "arm": arm, "seed": seed, "variant": arm,
        "init_logit_diff": init_diff,
        "params": model.param_groups_counts(),
        "calibration": cal,
        "loss": f"CE_LM + {AUX_WEIGHT} * (CE_key" + ("" if arm == "b" else " + CE_route") + ")",
        "lr": {"socle_joint": LR_BASE, "ponts": LR_BRIDGE},
        "order": "B : joint 600 (3601..4200) puis frozen 800 (2801..3600)",
        "stages": {},
    }
    groups = grad_groups(model)
    for phase, start_batch, n_steps, train_base in (
        ("joint", 3600, 600, True), ("frozen", 2800, 800, False),
    ):
        for p in model.base.parameters():
            p.requires_grad = bool(train_base)
        for p in model.bridge_params():
            p.requires_grad = True
        pg = []
        if train_base:
            pg.append({"params": model.base_params(), "lr": LR_BASE})
        pg.append({"params": model.bridge_params(), "lr": LR_BRIDGE})
        opt = torch.optim.AdamW(pg, weight_decay=0.01)
        milestones = (1, 2, 10, 50, 100, 200, 300, 400, 500, 600) if phase == "joint" else \
                     (1, 2, 10, 50, 100, 200, 300, 400, 500, 600, 700, 800)
        info = train_phase(model, opt, data, seed, task_labels, start_batch, n_steps, phase,
                           groups, guard, log_fh, tag, milestones)
        metrics["stages"][phase] = {
            "train_seconds": info["seconds"], "grad_events": info["grad_events"],
            "gates": model.gates_info(),
        }
    # Évaluation finale (après ordre B complet)
    val_full = evaluate_val_batched(model, data, 128, max_windows=None, batch_size=32)
    val_sub = evaluate_val_batched(model, data, 128, max_windows=256, batch_size=8)
    t40 = evaluate_phrases_batched(model, tok, rows40, batch_size=16)
    tl = evaluate_phrases_batched(model, tok, rows_large, batch_size=16)
    sel = eval_selection(model, xs_sel, ys_sel, task_labels) if model.spec is not None else None
    metrics["final"] = {
        "val_bpc_full": val_full["val_bpc"], "val_bpc_sub256": val_sub["val_bpc"],
        "test_bpc_e10": t40["test_bpc"], "test_bpc_large": tl["test_bpc"],
        "selection": sel, "gates": model.gates_info(),
    }
    metrics["totals"] = {"seconds": time.time() - t0, "peak_rss_gib": guard.stop(),
                         "peak_rss_gib_proc": peak_rss_gib()}
    torch.save({"model": model.state_dict(), "seed": seed, "cfg": cfg.to_dict(),
                "variant": arm, "stage": "B_final"},
               out_dir / f"v4_{arm}_s{seed}.pt")
    save_json(ROOT / "mesures" / f"arm_{arm}_s{seed}.json", metrics)
    log_fh.close()
    print(f"[arm {tag}] FINAL val_full {val_full['val_bpc']:.6f} test40 {t40['test_bpc']:.6f} "
          f"large {tl['test_bpc']:.6f} sel {None if sel is None else round(sel['selection_acc'],4)} "
          f"params {metrics['params']} {metrics['totals']['seconds']:.1f}s", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="b,c")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--threads", type=int, default=1)
    args = ap.parse_args()
    torch.set_num_threads(1)
    tok, data = load_inputs()
    rows40 = load_test_rows()
    rows_large = load_test_large_rows()
    task_labels = load_task_labels()
    xs_sel, ys_sel = make_fixed_val_set(data, 32)
    static = ensure_static(verbose=True)
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    ctx = mp.get_context("fork")
    procs = []
    for arm in arms:
        for seed in seeds:
            p = ctx.Process(target=run_one,
                            args=(arm, seed, args, tok, data, rows40, rows_large,
                                  task_labels, xs_sel, ys_sel, static))
            p.start(); procs.append((arm, seed, p))
    rc = 0
    for arm, seed, p in procs:
        p.join()
        print(f"[train_arms] {arm} s{seed} code={p.exitcode}", flush=True)
        if p.exitcode != 0:
            rc = max(rc, p.exitcode or 1)
    print(f"[train_arms] FINI rc={rc}", flush=True)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
