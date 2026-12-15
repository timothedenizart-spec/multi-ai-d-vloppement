"""Experiment E4 — bounded self-improvement (file ``e5_self_improve.py``).

Two mechanisms from the P.U.L.S.E. design, measured on the ``copy`` task:

1. **adaptive thinking depth** — the refinement loop is trained with 8 steps, then
   evaluated with 1, 2, 4 and 8 steps at test time. Same weights, more compute.
   Reference from the design document: HRM 18.6 % -> 35.5 % (+16.9 points).
2. **bounded growth** — ``grow()`` adds a branch with a gate initialised at 0, so
   the logits must not move (max abs difference < 1e-6). The branch is then
   trained briefly and the accuracy is measured again.

Output: ``results/e5_self_improve.csv``
columns ``seed, stage, n_steps, teacher_acc, free_acc, logit_diff, n_params``.

Usage::

    python experiments/e5_self_improve.py --seeds 0
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pulse import tasks  # noqa: E402
from pulse.model import PULSE  # noqa: E402

FIELDS = ["seed", "stage", "n_steps", "teacher_acc", "free_acc", "logit_diff", "n_params"]
THINK_DEPTHS = (1, 2, 4, 8)
REFERENCE_BEFORE = 0.186
REFERENCE_AFTER = 0.355
TRAIN_SEED_BASE = 7_000_000
EVAL_SEED_BASE = 9_000_000
DEFAULT_CFG = {
    "d_model": 64, "n_heads": 4, "n_ticks": 2, "n_steps": 8,
    "batch": 32, "length": 33, "n_eval": 4, "lr": 5e-3,
    "steps": 600, "grow_steps": 200, "grow_lr": 1e-3,
}


def build_model(seed: int, cfg: dict) -> PULSE:
    torch.manual_seed(seed)
    return PULSE(
        vocab_size=tasks.VOCAB_SIZE, d_model=cfg["d_model"], n_heads=cfg["n_heads"],
        n_ticks=cfg["n_ticks"], n_steps=cfg["n_steps"], key_shift=1,
    )


def eval_batches(seed: int, cfg: dict) -> list[tasks.Batch]:
    base = EVAL_SEED_BASE + seed * 10_000
    return [
        tasks.make("copy", seed=base + i, batch_size=16, length=cfg["length"])
        for i in range(cfg["n_eval"])
    ]


def masked_loss(logits: torch.Tensor, batch: tasks.Batch) -> torch.Tensor:
    flat = logits.reshape(-1, logits.shape[-1])
    mask = batch.mask.reshape(-1)
    return F.cross_entropy(flat[mask], batch.y.reshape(-1)[mask])


@torch.no_grad()
def teacher_accuracy(model: PULSE, batches: list[tasks.Batch], n_steps: int) -> float:
    correct = total = 0
    for batch in batches:
        pred = model(batch.x, n_steps=n_steps)["logits"].argmax(-1)
        correct += int(((pred == batch.y) & batch.mask).sum())
        total += int(batch.mask.sum())
    return correct / max(1, total)


@torch.no_grad()
def free_accuracy(model: PULSE, batches: list[tasks.Batch], half: int, n_steps: int) -> float:
    correct = total = 0
    prompt_len = half + 2
    for batch in batches:
        generated = batch.x[:, :prompt_len]
        for _ in range(half):
            logits = model(generated, n_steps=n_steps)["logits"][:, -1]
            generated = torch.cat([generated, logits.argmax(-1, keepdim=True)], dim=1)
        expected = batch.y[:, prompt_len - 1 : prompt_len - 1 + half]
        correct += int((generated[:, prompt_len:] == expected).sum())
        total += expected.numel()
    return correct / max(1, total)


def train(model: PULSE, seed: int, cfg: dict, steps: int, lr: float, prefix: str) -> None:
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)
    for step in range(1, steps + 1):
        # fixed offset per stage: ``hash()`` is randomised per process
        offset = {"base": 0, "grown": 500}[prefix]
        batch = tasks.make(
            "copy", seed=TRAIN_SEED_BASE + seed * 100_000 + offset + step,
            batch_size=cfg["batch"], length=cfg["length"],
        )
        model.train()
        opt.zero_grad()
        loss = masked_loss(model(batch.x)["logits"], batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()


def run_seed(seed: int, cfg: dict) -> list[dict]:
    half = (cfg["length"] - 1) // 2
    model = build_model(seed, cfg)
    evals = eval_batches(seed, cfg)
    rows: list[dict] = []

    def record(stage: str, n_steps: int, logit_diff: str = "") -> None:
        rows.append({
            "seed": seed, "stage": stage, "n_steps": n_steps,
            "teacher_acc": teacher_accuracy(model, evals, n_steps),
            "free_acc": free_accuracy(model, evals, half, n_steps),
            "logit_diff": logit_diff, "n_params": model.num_parameters(),
        })

    train(model, seed, cfg, cfg["steps"], cfg["lr"], "base")
    for depth in THINK_DEPTHS:
        record("trained", depth)

    # bounded growth: the gate is 0, so the function must not change
    probe = evals[0].x
    model.eval()
    with torch.no_grad():
        before = model(probe)["logits"].clone()
        model.grow()
        after = model(probe)["logits"]
    diff = float((after - before).abs().max())
    record("grown", cfg["n_steps"], f"{diff:.3e}")

    train(model, seed, cfg, cfg["grow_steps"], cfg["grow_lr"], "grown")
    for depth in THINK_DEPTHS:
        record("grown_trained", depth)
    return rows


def write_csv(rows: list[dict], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row[k] for k in FIELDS})
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="E4 — bounded self-improvement")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--steps", type=int, default=DEFAULT_CFG["steps"])
    parser.add_argument("--grow-steps", type=int, default=DEFAULT_CFG["grow_steps"])
    parser.add_argument("--d-model", type=int, default=DEFAULT_CFG["d_model"])
    parser.add_argument("--n-steps", type=int, default=DEFAULT_CFG["n_steps"])
    parser.add_argument("--batch", type=int, default=DEFAULT_CFG["batch"])
    parser.add_argument("--length", type=int, default=DEFAULT_CFG["length"])
    parser.add_argument("--n-eval", type=int, default=DEFAULT_CFG["n_eval"])
    parser.add_argument("--out", default="results")
    args = parser.parse_args(argv)
    cfg = dict(DEFAULT_CFG)
    cfg.update({"steps": args.steps, "grow_steps": args.grow_steps,
                "d_model": args.d_model, "n_steps": args.n_steps,
                "batch": args.batch, "length": args.length, "n_eval": args.n_eval})

    started = time.time()
    rows: list[dict] = []
    for seed in args.seeds:
        rows.extend(run_seed(seed, cfg))
    path = write_csv(rows, Path(args.out) / "e5_self_improve.csv")

    print(f"{'stage':>13} {'depth':>6} {'teacher':>8} {'free':>8} {'logit_diff':>11}")
    for row in rows:
        print(f"{row['stage']:>13} {row['n_steps']:>6} {row['teacher_acc']:>8.4f} "
              f"{row['free_acc']:>8.4f} {str(row['logit_diff']):>11}")

    trained = [r for r in rows if r["stage"] == "trained"]
    shallow = next(r for r in trained if r["n_steps"] == 1)
    deep = next(r for r in trained if r["n_steps"] == cfg["n_steps"])
    gains = [r["teacher_acc"] for r in trained]
    growth = [r for r in rows if r["stage"] == "grown"]
    after = [r for r in rows if r["stage"] == "grown_trained" and r["n_steps"] == cfg["n_steps"]]
    print(
        f"\nthinking depth 1 -> {cfg['n_steps']}: teacher {shallow['teacher_acc']:.4f} -> "
        f"{deep['teacher_acc']:.4f} ({deep['teacher_acc'] - shallow['teacher_acc']:+.4f}), "
        f"reference {REFERENCE_BEFORE:.3f} -> {REFERENCE_AFTER:.3f} (+{REFERENCE_AFTER - REFERENCE_BEFORE:.3f})"
    )
    print(f"thinking curve (teacher): {[round(g, 4) for g in gains]}")
    print(f"max logit change after grow(): {max(float(r['logit_diff']) for r in growth):.3e} (target < 1e-6)")
    if after:
        print(f"after growing + {cfg['grow_steps']} steps: teacher {after[0]['teacher_acc']:.4f}")
    print(f"csv: {path} | elapsed {time.time() - started:.1f}s")
    print("config: " + json.dumps(cfg, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
