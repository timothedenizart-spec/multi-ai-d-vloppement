"""Prolonge la phase gelée (ponts seuls, socle figé) au-delà de 800 pas.

Repart des checkpoints v5 finaux (b, d ; graines 0..2), gèle le socle, réentraîne les ponts
seuls (lr 3e-3, AdamW wd 0.01, CE_LM + 1.0 CE_key) sur des batchs frais 8001..9200
(jamais utilisés : base 1..2800, gelé v5 2801..3600, conjoint 3601..4200).
Points val_full intermédiaires : +200, +400, +800, +1200 (soit 1000..2000 pas gelés).
Évaluations finales : val_sub256, test40, test élargi, test externe v6.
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
LR_BRIDGE = 3e-3
EXTRA_STEPS = 1200
START_BATCH = 8000  # batchs 8001..9600, frais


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


def run_one(arm, seed, args, tok, data, rows40, rows_large, rows_ext, task_labels):
    torch.set_num_threads(1)
    tag = f"ext_{arm}_s{seed}"
    guard = MemoryGuard(f"v6_{tag}").start()
    log_fh = (ROOT / "work" / "logs" / f"v6_{tag}.jsonl").open("w", encoding="utf-8")
    t0 = time.time()
    payload = torch.load(ROOT / "work" / "base" / f"base_s{seed}.pt", map_location="cpu",
                         weights_only=False)
    cfg = make_cfg(seed, max_steps=2800)
    base = build_model(cfg)
    base.load_state_dict(payload["model"], strict=True)
    model = PulseV6(base, seed=seed, variant=arm)
    ck = torch.load(ROOT / "work" / "full" / f"v5_{arm}_s{seed}.pt", map_location="cpu",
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
    for name in ("key", "memory", "mlp"):
        mod = getattr(model, name, None)
        if mod is not None:
            groups[name] = list(mod.parameters())
    points = set(args.points)
    curve = {}
    grad_events = {}
    model.train()
    for step in range(1, args.extra_steps + 1):
        x, y, _ = token_batch(data, 8, 128, START_BATCH + step, seed=seed)
        tgt = task_labels[y]
        opt.zero_grad(set_to_none=True)
        out = model(x, return_internals=True)
        lm = F.cross_entropy(out["logits"].reshape(-1, out["logits"].shape[-1]), y.reshape(-1))
        key_ce = F.cross_entropy(out["key_task_logits"].reshape(-1, 10), tgt.reshape(-1))
        loss = lm + AUX_WEIGHT * key_ce
        loss.backward()
        if step in (1, 100, 400, 800, 1200):
            grad_events[f"step_{step}"] = grad_norm_dict(groups)
        gnorm = float(torch.nn.utils.clip_grad_norm_(model.bridge_params(), 1.0))
        opt.step()
        if step in points:
            tv = time.time()
            val = evaluate_val_batched(model, data, 128, max_windows=None, batch_size=32)
            model.train()
            curve[str(step)] = {
                "frozen_total_step": 800 + step, "val_bpc": val["val_bpc"],
                "val_seconds": time.time() - tv, "elapsed_s": time.time() - t0,
            }
            print(f"[{tag}] +{step} (gelé {800+step}) val_full {val['val_bpc']:.6f} "
                  f"{time.time()-t0:.1f}s", flush=True)
        if step <= 2 or step % 200 == 0 or step == args.extra_steps:
            row = {"tag": tag, "step": step, "batch": START_BATCH + step,
                   "lm_loss": float(lm.detach()), "key_ce": float(key_ce.detach()),
                   "grad_norm": gnorm, "elapsed_s": time.time() - t0, "rss_gib": guard.peak}
            log_fh.write(json.dumps(row) + "\n")
            log_fh.flush()
    last_key = str(args.extra_steps)
    if last_key in curve:
        val_full_bpc = curve[last_key]["val_bpc"]
    else:
        val_full_bpc = evaluate_val_batched(model, data, 128, max_windows=None,
                                            batch_size=32)["val_bpc"]
    val_sub = evaluate_val_batched(model, data, 128, max_windows=256, batch_size=8)
    t40 = evaluate_phrases_batched(model, tok, rows40, batch_size=16)
    tl = evaluate_phrases_batched(model, tok, rows_large, batch_size=16)
    te = evaluate_phrases_batched(model, tok, rows_ext, batch_size=16)
    metrics = {
        "arm": arm, "seed": seed, "source_checkpoint": f"v5_{arm}_s{seed}.pt",
        "extra_steps": args.extra_steps, "start_batch": START_BATCH,
        "batches": [START_BATCH + 1, START_BATCH + args.extra_steps],
        "lr_bridges": LR_BRIDGE, "loss": f"CE_LM + {AUX_WEIGHT} * CE_key",
        "extension_curve": curve, "grad_events": grad_events,
        "final": {
            "val_bpc_full": val_full_bpc, "val_bpc_sub256": val_sub["val_bpc"],
            "test_bpc_e10": t40["test_bpc"], "test_bpc_large": tl["test_bpc"],
            "test_bpc_ext": te["test_bpc"], "test_ext_tokens": te["test_tokens"],
            "gates": model.gates_info(),
        },
        "params": model.param_groups_counts(),
        "totals": {"seconds": time.time() - t0, "peak_rss_gib": guard.stop(),
                   "peak_rss_gib_proc": peak_rss_gib()},
    }
    torch.save({"model": model.state_dict(), "seed": seed, "cfg": cfg.to_dict(),
                "variant": arm, "stage": "B_frozen_ext"},
               ROOT / "work" / "full" / f"v6ext_{arm}_s{seed}.pt")
    save_json(ROOT / "mesures" / f"ext_{arm}_s{seed}.json", metrics)
    log_fh.close()
    print(f"[v6 {tag}] FINAL val_full {val_full_bpc:.6f} test40 {t40['test_bpc']:.6f} "
          f"large {tl['test_bpc']:.6f} ext {te['test_bpc']:.6f} "
          f"{metrics['totals']['seconds']:.1f}s", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="b,d")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--extra-steps", type=int, default=EXTRA_STEPS)
    ap.add_argument("--points", default="200,400,800,1200")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--max-procs", type=int, default=6)
    ap.add_argument("--skip-existing", action="store_true")
    args = ap.parse_args()
    args.points = [int(x) for x in args.points.split(",") if x.strip()]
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
            p = ROOT / "mesures" / f"ext_{arm}_s{seed}.json"
            if args.skip_existing and p.exists():
                print(f"[extend_frozen] skip existing {arm} s{seed}", flush=True)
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
            print(f"[extend_frozen] start {arm} s{seed} (running {len(running)}, pending {len(pending)})",
                  flush=True)
        time.sleep(0.5)
        for item in list(running):
            arm, seed, p = item
            if not p.is_alive():
                p.join()
                print(f"[extend_frozen] {arm} s{seed} code={p.exitcode}", flush=True)
                if p.exitcode != 0:
                    rc = max(rc, p.exitcode or 1)
                running.remove(item)
    print(f"[extend_frozen] FINI rc={rc}", flush=True)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
