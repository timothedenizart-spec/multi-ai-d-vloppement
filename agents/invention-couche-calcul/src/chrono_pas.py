"""Chrono mural de 200 pas d'entrainement pour base384, dense771 et NAB.

A n'executer que si aucune tranche lourde ne tourne sur le PC. Meme protocole :
socle base_s0.pt gele, 400->200 pas, lots 2801..3000, batch 8, seq 128, lr 3e-3,
AdamW wd 0.01, clip 1.0, 1 thread. 5 pas d'echauffement non chronometres, puis
200 pas chronometres (token_batch + forward + backward + clip + opt.step).
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from common import (
    AGENT_DIR, MemoryGuard, load_inputs, make_cfg, peak_rss_gib,
    resolve_work_root, save_json,
)
from model_nab import PulseBridge
from pulse.langue import build_model
from pulse.tokenizer import token_batch

START_BATCH = 2800
LR_BRIDGE = 3e-3


def build_arm(arm: str, work_root: Path):
    payload = torch.load(work_root / "base" / "base_s0.pt", map_location="cpu",
                         weights_only=False)
    cfg = make_cfg(0, max_steps=2800)
    base = build_model(cfg)
    base.load_state_dict(payload["model"], strict=True)
    base.eval()
    for p in base.parameters():
        p.requires_grad = False
    if arm == "base384":
        model = PulseBridge(base, variant="dense", hidden=384)
    elif arm == "dense771":
        model = PulseBridge(base, variant="dense", hidden=771)
    elif arm == "nab":
        model = PulseBridge(base, variant="nab", n_neurons=512, top_k=128, aux_weight=0.01)
    else:
        raise SystemExit(f"bras inconnu: {arm}")
    for p in model.base.parameters():
        p.requires_grad = False
    for p in model.bridge_params():
        p.requires_grad = True
    return model


def train_step(model, opt, variant: str, data, step: int) -> float:
    x, y, _ = token_batch(data, 8, 128, START_BATCH + step, seed=0)
    opt.zero_grad(set_to_none=True)
    out = model(x)
    ce = F.cross_entropy(out["logits"].reshape(-1, out["logits"].shape[-1]), y.reshape(-1))
    loss = ce + 0.01 * out["aux"] if variant == "nab" else ce
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.bridge_params(), 1.0)
    opt.step()
    return float(ce.detach())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=("base384", "dense771", "nab"), required=True)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--work-root", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    torch.set_num_threads(1)
    work_root = resolve_work_root(args.work_root)
    variant = "nab" if args.arm == "nab" else "dense"
    guard = MemoryGuard(f"chrono_{args.arm}").start()
    model = build_arm(args.arm, work_root)
    tok, data = load_inputs(work_root)
    opt = torch.optim.AdamW([{"params": model.bridge_params(), "lr": LR_BRIDGE}],
                            weight_decay=0.01)
    model.train()
    for step in range(1, args.warmup + 1):
        train_step(model, opt, variant, data, step)
    times = []
    ce_last = 0.0
    for step in range(1, args.steps + 1):
        t0 = time.perf_counter()
        ce_last = train_step(model, opt, variant, data, step)
        times.append(time.perf_counter() - t0)
    total = sum(times)
    mean_ms = 1000.0 * total / len(times)
    rec = {
        "arm": args.arm,
        "params": model.param_counts(),
        "protocol": {
            "base": "base_s0.pt (2800 pas, gelé)", "start_batch": START_BATCH,
            "steps_timed": args.steps, "warmup_steps": args.warmup,
            "lr_bridge": LR_BRIDGE, "weight_decay": 0.01, "clip": 1.0,
            "batch_size": 8, "seq_len": 128, "threads": 1,
            "timed": "token_batch + forward + backward + clip + opt.step",
            "machine": "machine locale, aucun autre entraînement lourd au moment du chrono",
            "heavy_slice_state": "orchestrateur phase1_100m termine le 2026-12-22T01:16:28 ; aucun python lourd",
        },
        "chrono": {
            "total_s": total,
            "mean_ms_per_step": mean_ms,
            "median_ms_per_step": 1000.0 * statistics.median(times),
            "min_ms_per_step": 1000.0 * min(times),
            "max_ms_per_step": 1000.0 * max(times),
            "p10_ms_per_step": 1000.0 * sorted(times)[max(0, int(0.10 * len(times)) - 1)],
            "p90_ms_per_step": 1000.0 * sorted(times)[min(len(times) - 1, int(0.90 * len(times)))],
            "tokens_per_second": (args.steps * 8 * 128) / total,
            "step_times_s": times,
        },
        "last_ce": ce_last,
        "peak_rss_gib": max(guard.stop(), peak_rss_gib()),
    }
    out = Path(args.out) if args.out else AGENT_DIR / "mesures" / f"chrono_pas_{args.arm}.json"
    save_json(out, rec)
    print(f"[{args.arm}] {args.steps} pas : total {total:.3f} s | "
          f"moyenne {mean_ms:.2f} ms/pas | mediane {rec['chrono']['median_ms_per_step']:.2f} ms/pas | "
          f"{rec['chrono']['tokens_per_second']:.1f} jetons/s | params {rec['params']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
