"""v6 : entraînement des bras (contrôle, b, d, ablations clé/mémoire, balayage MLP), ordre B.

Ordre B : conjoint 600 pas (batches 3601..4200, lr socle 1.5e-3, ponts 3e-3) puis
ponts seuls 800 pas (batches 2801..3600, socle figé, lr ponts 3e-3).
Contrôle : socle seul 600 pas (batches 3601..4200, lr 1.5e-3, CE_LM), aucun pont.
Perte : CE_LM si la clé est absente (ctrl, d_nokey, d_mlp), sinon CE_LM + 1.0 * CE_key.
Évaluations finales : val_full, val_sub256, test40, test élargi 24 827 tokens (principal),
test externe v6 (work/test_ext_v6.csv). val_full intermédiaire optionnel (--val-every).
Garde mémoire 5,80 Gio active dans chaque enfant.
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import time

import torch
import torch.nn.functional as F

from common import (
    ROOT, MemoryGuard, evaluate_phrases_batched, evaluate_val_batched, load_inputs,
    load_task_labels, load_test_ext_rows, load_test_large_rows, load_test_rows, make_cfg,
    peak_rss_gib, save_json,
)
from pulse.langue import build_model
from pulse.tokenizer import token_batch
from v6_model import PulseV6

AUX_WEIGHT = 1.0
LR_BASE = 1.5e-3
LR_BRIDGE = 3e-3
JOINT_STEPS = 600
FROZEN_STEPS = 800


def grad_groups(model: PulseV6) -> dict:
    groups = {"socle": list(model.base.parameters())}
    for name in ("key", "memory", "mlp"):
        mod = getattr(model, name, None)
        if mod is not None:
            groups[name] = list(mod.parameters())
    return groups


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
                groups, guard, log_fh, tag, milestones, val_every, val_windows, val_curve):
    model.train()
    t0 = time.time()
    grad_events = {}
    for step in range(1, n_steps + 1):
        x, y, _ = token_batch(data, 8, 128, start_batch + step, seed=seed)
        opt.zero_grad(set_to_none=True)
        out = model(x, return_internals=True)
        lm = F.cross_entropy(out["logits"].reshape(-1, out["logits"].shape[-1]), y.reshape(-1))
        if model.key is not None:
            tgt = task_labels[y]
            key_ce = F.cross_entropy(out["key_task_logits"].reshape(-1, 10), tgt.reshape(-1))
            loss = lm + AUX_WEIGHT * key_ce
        else:
            key_ce = torch.zeros((), dtype=lm.dtype)
            loss = lm
        loss.backward()
        if step in milestones:
            grad_events[f"step_{step}"] = grad_norm_dict(groups)
        trainable = [p for p in model.parameters() if p.requires_grad]
        gnorm = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0))
        opt.step()
        val_bpc = None
        if val_every > 0 and (step % val_every == 0 or (step == n_steps and n_steps % val_every != 0)):
            tv = time.time()
            val = evaluate_val_batched(model, data, 128, max_windows=val_windows, batch_size=32)
            model.train()
            val_bpc = val["val_bpc"]
            val_curve[f"{phase}_step_{step}"] = {
                "val_bpc": val_bpc, "val_seconds": time.time() - tv,
                "elapsed_s": time.time() - t0,
            }
        if step <= 2 or step % 100 == 0 or step == n_steps:
            row = {"tag": tag, "phase": phase, "step": step, "batch": start_batch + step,
                   "lm_loss": float(lm.detach()), "key_ce": float(key_ce.detach()),
                   "loss": float(loss.detach()), "grad_norm": gnorm,
                   "val_full_bpc": val_bpc, "elapsed_s": time.time() - t0,
                   "rss_gib": guard.peak}
            log_fh.write(json.dumps(row) + "\n")
            log_fh.flush()
            print(f"[{tag} {phase} s{seed}] {step}/{n_steps} lm {row['lm_loss']:.4f} "
                  f"key {row['key_ce']:.4f} g {gnorm:.3f} "
                  f"val {val_bpc if val_bpc is not None else 'nan'} {row['elapsed_s']:.1f}s",
                  flush=True)
    return {"seconds": time.time() - t0, "grad_events": grad_events}


def run_one(arm, seed, args, tok, data, rows40, rows_large, rows_ext, task_labels):
    torch.set_num_threads(1)
    tag = f"{arm}_s{seed}"
    guard = MemoryGuard(f"v6_{tag}").start()
    out_dir = ROOT / "work" / "full"
    log_fh = (ROOT / "work" / "logs" / f"v6_{tag}.jsonl").open("w", encoding="utf-8")
    t0 = time.time()
    payload = torch.load(ROOT / "work" / "base" / f"base_s{seed}.pt", map_location="cpu",
                         weights_only=False)
    cfg = make_cfg(seed, max_steps=2800)
    base = build_model(cfg)
    base.load_state_dict(payload["model"], strict=True)
    base.eval()
    model = PulseV6(base, seed=seed, variant=arm)
    model.eval()
    val_windows = 64 if args.smoke else None
    val_every = 1 if args.smoke else args.val_every
    joint_steps = 2 if args.smoke else JOINT_STEPS
    frozen_steps = 2 if args.smoke else FROZEN_STEPS
    metrics = {
        "arm": arm, "seed": seed, "variant": arm,
        "params": model.param_groups_counts(),
        "loss": "CE_LM" if model.key is None else f"CE_LM + {AUX_WEIGHT} * CE_key",
        "lr": {"socle_joint": LR_BASE, "ponts": LR_BRIDGE},
        "order": "B : joint 600 (3601..4200) puis frozen 800 (2801..3600)",
        "stages": {},
        "val_curve": {},
    }
    if args.smoke:
        metrics["smoke"] = {"joint_steps": 2, "frozen_steps": 2, "val_windows": 64}
    groups_all = grad_groups(model)
    phases = [("joint", 3600, joint_steps, True)]
    if arm != "ctrl":
        phases.append(("frozen", 2800, frozen_steps, False))
    for phase, start_batch, n_steps, train_base in phases:
        for p in model.base.parameters():
            p.requires_grad = bool(train_base)
        for p in model.bridge_params():
            p.requires_grad = True
        pg = []
        if train_base:
            pg.append({"params": model.base_params(), "lr": LR_BASE})
        if model.bridge_params():
            pg.append({"params": model.bridge_params(), "lr": LR_BRIDGE})
        opt = torch.optim.AdamW(pg, weight_decay=0.01)
        if phase == "joint":
            milestones = (1, 2, 10, 50, 100, 200, 300, 400, 500, 600)
        else:
            milestones = (1, 2, 10, 50, 100, 200, 300, 400, 500, 600, 700, 800)
        if args.smoke:
            milestones = (1, 2)
        if train_base:
            groups = groups_all
        else:
            groups = {k: v for k, v in groups_all.items() if k != "socle"}
        info = train_phase(model, opt, data, seed, task_labels, start_batch, n_steps, phase,
                           groups, guard, log_fh, tag, milestones, val_every, val_windows,
                           metrics["val_curve"])
        metrics["stages"][phase] = {
            "train_seconds": info["seconds"], "grad_events": info["grad_events"],
            "gates": model.gates_info(),
        }
    last_phase = "joint" if arm == "ctrl" else "frozen"
    last_step = joint_steps if arm == "ctrl" else frozen_steps
    curve_key = f"{last_phase}_step_{last_step}"
    if curve_key in metrics["val_curve"]:
        val_full_bpc = metrics["val_curve"][curve_key]["val_bpc"]
    else:
        val_full_bpc = evaluate_val_batched(model, data, 128, max_windows=val_windows,
                                            batch_size=32)["val_bpc"]
    val_sub = evaluate_val_batched(model, data, 128, max_windows=256, batch_size=8)
    t40 = evaluate_phrases_batched(model, tok, rows40, batch_size=16)
    tl = evaluate_phrases_batched(model, tok, rows_large, batch_size=16)
    te = evaluate_phrases_batched(model, tok, rows_ext, batch_size=16)
    metrics["final"] = {
        "val_bpc_full": val_full_bpc,
        "val_bpc_sub256": val_sub["val_bpc"],
        "test_bpc_e10": t40["test_bpc"],
        "test_bpc_large": tl["test_bpc"],
        "test_large_tokens": tl["test_tokens"],
        "test_large_phrases": tl["test_phrases"],
        "test_bpc_ext": te["test_bpc"],
        "test_ext_tokens": te["test_tokens"],
        "test_ext_phrases": te["test_phrases"],
        "test_ext_chars": te["test_chars"],
        "gates": model.gates_info(),
    }
    metrics["totals"] = {"seconds": time.time() - t0, "peak_rss_gib": guard.stop(),
                         "peak_rss_gib_proc": peak_rss_gib()}
    torch.save({"model": model.state_dict(), "seed": seed, "cfg": cfg.to_dict(),
                "variant": arm, "stage": "B_final"},
               out_dir / f"v6_{arm}_s{seed}.pt")
    save_json(ROOT / "mesures" / f"arm_{arm}_s{seed}.json", metrics)
    log_fh.close()
    print(f"[v6 arm {tag}] FINAL val_full {val_full_bpc:.6f} test40 {t40['test_bpc']:.6f} "
          f"large {tl['test_bpc']:.6f} ext {te['test_bpc']:.6f} params {metrics['params']} "
          f"{metrics['totals']['seconds']:.1f}s rss {metrics['totals']['peak_rss_gib']:.3f}",
          flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="b,d,ctrl")
    ap.add_argument("--seeds", default="5,6,7,8,9")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--max-procs", type=int, default=5)
    ap.add_argument("--val-every", type=int, default=0)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--skip-existing", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(1)
    tok, data = load_inputs()
    rows40 = load_test_rows()
    rows_large = load_test_large_rows()
    rows_ext = load_test_ext_rows()
    task_labels = load_task_labels()
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    pending = []
    for arm in arms:
        for seed in seeds:
            p = ROOT / "mesures" / f"arm_{arm}_s{seed}.json"
            if args.skip_existing and p.exists():
                print(f"[train_v6] skip existing {arm} s{seed}", flush=True)
                continue
            pending.append((arm, seed))
    ctx = mp.get_context("fork")
    running = []
    rc = 0
    while pending or running:
        while pending and len(running) < max(1, args.max_procs):
            arm, seed = pending.pop(0)
            p = ctx.Process(target=run_one,
                            args=(arm, seed, args, tok, data, rows40, rows_large, rows_ext,
                                  task_labels))
            p.start()
            running.append((arm, seed, p))
            print(f"[train_v6] start {arm} s{seed} (running {len(running)}, pending {len(pending)})",
                  flush=True)
        time.sleep(0.5)
        for item in list(running):
            arm, seed, p = item
            if not p.is_alive():
                p.join()
                print(f"[train_v6] {arm} s{seed} code={p.exitcode}", flush=True)
                if p.exitcode != 0:
                    rc = max(rc, p.exitcode or 1)
                running.remove(item)
    print(f"[train_v6] FINI rc={rc}", flush=True)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
