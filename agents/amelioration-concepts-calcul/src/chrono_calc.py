"""Chrono mural de N pas d'entraînement pour un bras (socle base_s0 gelé, 1 thread).

Même protocole que l'entraînement (lots 2801.., batch 8, seq 128, lr 3e-3, AdamW wd 0.01,
clip 1.0, lissage 0,05) : 5 pas d'échauffement non chronométrés, puis `steps` pas chronométrés
(token_batch + forward + backward + clip + opt.step). Garde mémoire 5,80 Go.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from common import (  # noqa: E402
    AGENT_DIR, MemoryGuard, load_base, load_inputs, peak_rss_gib, resolve_work_root, save_json,
)
from models import PulseBridge  # noqa: E402
from pulse.tokenizer import token_batch  # noqa: E402

START_BATCH = 2800
LR_BRIDGE = 3e-3


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--label-smoothing", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--work-root", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    torch.set_num_threads(1)
    work_root = resolve_work_root(args.work_root)
    guard = MemoryGuard(f"chrono_{args.arm}").start()
    base = load_base(work_root, args.seed)
    model = PulseBridge(base, arm=args.arm)
    model.eval()
    for p in model.base.parameters():
        p.requires_grad = False
    for p in model.bridge_params():
        p.requires_grad = True
    tok, data = load_inputs(work_root)
    opt = torch.optim.AdamW([{"params": model.bridge_params(), "lr": LR_BRIDGE}],
                            weight_decay=0.01)
    model.train()
    is_aux = model.kind in ("nab", "nab_block", "vital", "hybrid", "sursaut")
    times = []
    t_all0 = time.perf_counter()
    total = args.warmup + args.steps
    for step in range(1, total + 1):
        x, y, _ = token_batch(data, 8, 128, START_BATCH + step, seed=args.seed)
        t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        out = model(x)
        logits = out["logits"]
        ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1),
                             label_smoothing=args.label_smoothing)
        if model.kind == "sursaut":
            loss = ce + model.bridge.lambda_pred * out["aux"]
        elif is_aux:
            loss = ce + 0.01 * out["aux"]
        else:
            loss = ce
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.bridge_params(), 1.0)
        opt.step()
        dt = (time.perf_counter() - t0) * 1000.0
        if step > args.warmup:
            times.append(dt)
        if step <= 3 or step % 50 == 0:
            print(f"[chrono {args.arm}] {step}/{total} {dt:.1f} ms", flush=True)
    total_wall = time.perf_counter() - t_all0
    res = {
        "arm": args.arm, "seed": args.seed, "steps_chrono": args.steps,
        "warmup": args.warmup, "label_smoothing": args.label_smoothing,
        "threads": 1,
        "mean_ms": statistics.mean(times),
        "median_ms": statistics.median(times),
        "p90_ms": sorted(times)[int(0.9 * (len(times) - 1))],
        "min_ms": min(times), "max_ms": max(times),
        "total_chrono_s": sum(times) / 1000.0,
        "total_wall_with_warmup_s": total_wall,
        "first50_mean_ms": statistics.mean(times[:50]) if len(times) >= 50 else statistics.mean(times),
        "last50_mean_ms": statistics.mean(times[-50:]) if len(times) >= 50 else statistics.mean(times),
        "peak_rss_gib": max(guard.stop(), peak_rss_gib()),
        "per_step_ms": times,
        "note": "temps muraux sur machine partagée ; comparer dans une même salve.",
    }
    out = Path(args.out) if args.out else AGENT_DIR / "mesures" / f"chrono_{args.arm}.json"
    save_json(out, res)
    print(f"[chrono {args.arm}] mean {res['mean_ms']:.1f} ms median {res['median_ms']:.1f} ms "
          f"total {res['total_chrono_s']:.2f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
