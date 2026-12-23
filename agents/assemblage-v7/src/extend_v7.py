"""Prolonge la phase gelée (ponts seuls, socle figé) de 800 à 4 000 pas (armes d_mlp384).

Repart du checkpoint v7 (fin des 800 pas gelés), gèle le socle, réentraîne les ponts seuls
(lr 3e-3, AdamW wd 0.01, perte du bras : CE_LM seule pour d_mlp384) sur des batchs frais
8001..11200 (jamais utilisés : base 1..2800, gelé 2801..3600, conjoint 3601..4200).
Points val_full : pas gelés 1000, 1200, 1600, 2000, 2400, 3200, 4000.
Évaluations complètes (test40, test élargi, test externe) aux pas gelés 3200 et 4000.
"""
from __future__ import annotations

import argparse
import json
import math
import time

import torch

from common import (
    ROOT, MemoryGuard, evaluate_phrases_batched, evaluate_val_batched, load_inputs,
    load_task_labels, load_test_ext_rows, load_test_large_rows, load_test_rows, make_cfg,
    peak_rss_gib, save_json,
)
from pulse.langue import build_model
from pulse.tokenizer import token_batch
from train_v7 import compute_losses
from v7_model import PulseV7

LR_BRIDGE = 3e-3
FROZEN_BEFORE = 800
START_BATCH = 8000  # batchs 8001..11200, frais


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


def full_eval(model, tok, data, rows40, rows_large, rows_ext):
    vf = evaluate_val_batched(model, data, 128, max_windows=None, batch_size=32)
    vs = evaluate_val_batched(model, data, 128, max_windows=256, batch_size=8)
    t40 = evaluate_phrases_batched(model, tok, rows40, batch_size=16)
    tl = evaluate_phrases_batched(model, tok, rows_large, batch_size=16)
    te = evaluate_phrases_batched(model, tok, rows_ext, batch_size=16)
    model.train()
    return {
        "val_bpc_full": vf["val_bpc"],
        "val_bpc_sub256": vs["val_bpc"],
        "test_bpc_e10": t40["test_bpc"],
        "test_bpc_large": tl["test_bpc"],
        "test_large_tokens": tl["test_tokens"],
        "test_large_phrases": tl["test_phrases"],
        "test_bpc_ext": te["test_bpc"],
        "test_ext_tokens": te["test_tokens"],
        "test_ext_phrases": te["test_phrases"],
    }


def run_one(arm, seed, extra_steps, points, snapshots_at, args):
    torch.set_num_threads(1)
    tag = f"ext_{arm}_s{seed}"
    guard = MemoryGuard(f"v7_{tag}").start()
    log_fh = (ROOT / "work" / "logs" / f"v7_{tag}.jsonl").open("w", encoding="utf-8")
    t0 = time.time()
    tok, data = load_inputs()
    rows40 = load_test_rows()
    rows_large = load_test_large_rows()
    rows_ext = load_test_ext_rows()
    task_labels = load_task_labels()
    payload = torch.load(ROOT / "work" / "base" / f"base_s{seed}.pt", map_location="cpu",
                         weights_only=False)
    cfg = make_cfg(seed, max_steps=2800)
    base = build_model(cfg)
    base.load_state_dict(payload["model"], strict=True)
    model = PulseV7(base, seed=seed, variant=arm)
    ck = torch.load(ROOT / "work" / "full" / f"v7_{arm}_s{seed}.pt", map_location="cpu",
                    weights_only=False)
    model.load_state_dict(ck["model"], strict=True)
    model.eval()
    for p in model.base.parameters():
        p.requires_grad = False
    for p in model.bridge_params():
        p.requires_grad = True
    opt = torch.optim.AdamW([{"params": model.bridge_params(), "lr": LR_BRIDGE}],
                            weight_decay=0.01)
    groups = {}
    for name in ("key", "key_head", "mlp"):
        mod = getattr(model, name, None)
        if mod is not None:
            groups[name] = list(mod.parameters())
    curve = {}
    grad_events = {}
    snapshots = {}
    model.train()
    for step in range(1, extra_steps + 1):
        total_frozen = FROZEN_BEFORE + step
        x, y, _ = token_batch(data, 8, 128, START_BATCH + step, seed=seed)
        opt.zero_grad(set_to_none=True)
        out = model(x, return_internals=True)
        lm, key_ce, loss = compute_losses(model, out, y, task_labels)
        loss.backward()
        if step in (1, 100, 400, 800, 1200, 1600, 2400, 3200):
            grad_events[f"step_{step}"] = grad_norm_dict(groups)
        gnorm = float(torch.nn.utils.clip_grad_norm_(model.bridge_params(), 1.0))
        opt.step()
        if total_frozen in points:
            tv = time.time()
            val = evaluate_val_batched(model, data, 128, max_windows=None, batch_size=32)
            model.train()
            curve[str(total_frozen)] = {
                "val_bpc": val["val_bpc"], "val_seconds": time.time() - tv,
                "elapsed_s": time.time() - t0,
            }
            print(f"[{tag}] +{step} (gelé {total_frozen}) val_full {val['val_bpc']:.6f} "
                  f"{time.time()-t0:.1f}s", flush=True)
        if total_frozen in snapshots_at:
            snap = full_eval(model, tok, data, rows40, rows_large, rows_ext)
            snap["seconds_eval"] = time.time() - t0
            snapshots[str(total_frozen)] = snap
            torch.save({"model": model.state_dict(), "seed": seed, "cfg": cfg.to_dict(),
                        "variant": arm, "stage": f"B_frozen_{total_frozen}"},
                       ROOT / "work" / "full" / f"v7ext{total_frozen}_{arm}_s{seed}.pt")
            print(f"[{tag}] snapshot gelé {total_frozen}: large {snap['test_bpc_large']:.6f} "
                  f"ext {snap['test_bpc_ext']:.6f}", flush=True)
        if step <= 2 or step % 200 == 0 or step == extra_steps:
            row = {"tag": tag, "step": step, "frozen_total": total_frozen,
                   "batch": START_BATCH + step, "lm_loss": float(lm.detach()),
                   "key_ce": float(key_ce.detach()), "grad_norm": gnorm,
                   "elapsed_s": time.time() - t0, "rss_gib": guard.peak}
            log_fh.write(json.dumps(row) + "\n")
            log_fh.flush()
    metrics = {
        "arm": arm, "seed": seed, "source_checkpoint": f"v7_{arm}_s{seed}.pt",
        "extra_steps": extra_steps, "start_batch": START_BATCH,
        "batches": [START_BATCH + 1, START_BATCH + extra_steps],
        "lr_bridges": LR_BRIDGE,
        "loss": f"CE_LM + 1.0 * CE_key" if model.key_loss else "CE_LM",
        "label_smoothing": model.label_smoothing,
        "extension_curve": curve, "grad_events": grad_events,
        "snapshots": snapshots,
        "final": snapshots.get(str(FROZEN_BEFORE + extra_steps)),
        "params": model.param_groups_counts(),
        "gates": model.gates_info(),
        "totals": {"seconds": time.time() - t0, "peak_rss_gib": guard.stop(),
                   "peak_rss_gib_proc": peak_rss_gib()},
    }
    save_json(ROOT / "mesures" / f"ext_{arm}_s{seed}.json", metrics)
    log_fh.close()
    print(f"[v7 ext {tag}] FINI {metrics['totals']['seconds']:.1f}s", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="d_mlp384")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--extra-steps", type=int, default=3200)
    ap.add_argument("--points", default="1000,1200,1600,2000,2400,2800,3200,3600,4000")
    ap.add_argument("--snapshots-at", default="3200,4000")
    args = ap.parse_args()
    points = [int(x) for x in args.points.split(",") if x.strip()]
    snapshots_at = [int(x) for x in args.snapshots_at.split(",") if x.strip()]
    return run_one(args.arm, args.seed, args.extra_steps, points, snapshots_at, args)


if __name__ == "__main__":
    raise SystemExit(main())
