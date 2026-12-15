"""E6 — does thinking depth ever pay?

E4 and E5 showed no gain from more refinement steps. This script measures the
candidate causes on two versions of the same substitution task:

* ``compose``      — one scored position, the whole chain is visible (E6);
* ``compose_seq``  — the chain is applied one element at a time and every running
  value is scored, but the running value is never written back into the input
  (E6b). A single pass must chain the substitutions itself.

For each task it trains depth 1 and depth 8, probes test-time depth, compares the
one-step gradient with full backprop, and records the cosine between consecutive
refinement states (a collapsing loop shows a cosine close to 1).

Outputs: ``results/e6_depth.csv``, ``results/e6_trajectory.csv``.

Usage::

    python experiments/e6_depth.py --seeds 0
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

FIELDS = ["seed", "task", "config", "depth", "acc", "note"]
TRAJ_FIELDS = ["seed", "task", "gap", "cosine", "rel_change"]
DEPTHS = (1, 2, 4, 8)
DEFAULT_CFG = {
    "d_model": 64, "n_heads": 4, "n_ticks": 2, "batch": 32,
    "steps": 600, "short_steps": 300, "lr": 5e-3, "n_eval": 4,
    "task_depth": {"compose": 3, "compose_seq": 4},
    "refiner": "residual",
}


def _base(task: str) -> str:
    return task.partition(":")[0]


def _parse_spec(spec: str, cfg: dict) -> tuple[str, int]:
    """``compose_seq:6`` -> labelled "compose_seq:6" with task depth 6."""
    name, _, depth = spec.partition(":")
    if name not in cfg["task_depth"]:
        raise KeyError(f"unknown task {name!r}")
    value = int(depth) if depth else cfg["task_depth"][name]
    cfg["task_depth"][spec] = value
    return spec, value


def build(seed: int, cfg: dict, n_steps: int) -> PULSE:
    torch.manual_seed(seed)
    return PULSE(vocab_size=tasks.VOCAB_SIZE, d_model=cfg["d_model"],
                 n_heads=cfg["n_heads"], n_ticks=cfg["n_ticks"], n_steps=n_steps,
                 copy_head=False, refiner=cfg["refiner"])


def batches(task: str, seed: int, cfg: dict, n: int, eval_set: bool = False) -> list[tasks.Batch]:
    base = (9_000_000 if eval_set else 7_000_000) + seed * 100_000
    depth = cfg["task_depth"][task]
    return [tasks.make(_base(task), seed=base + i, batch_size=32, depth=depth) for i in range(n)]


def train(model: PULSE, task: str, seed: int, cfg: dict, steps: int,
          detach_steps: bool = True) -> None:
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    depth = cfg["task_depth"][task]
    for step in range(1, steps + 1):
        batch = tasks.make(_base(task), seed=7_000_000 + seed * 100_000 + step,
                           batch_size=cfg["batch"], depth=depth)
        opt.zero_grad()
        logits = model(batch.x, detach_steps=detach_steps)["logits"]
        flat = logits.reshape(-1, logits.shape[-1])
        mask = batch.mask.reshape(-1)
        loss = F.cross_entropy(flat[mask], batch.y.reshape(-1)[mask])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()


@torch.no_grad()
def accuracy(model: PULSE, evals: list[tasks.Batch], n_steps: int | None = None) -> float:
    correct = total = 0
    for batch in evals:
        pred = model(batch.x, n_steps=n_steps)["logits"].argmax(-1)
        correct += int(((pred == batch.y) & batch.mask).sum())
        total += int(batch.mask.sum())
    return correct / max(1, total)


@torch.no_grad()
def trajectory(model: PULSE, batch: tasks.Batch) -> tuple[list[float], list[float]]:
    """Cosine and relative change between consecutive refinement states."""
    h = model.emb(batch.x)
    h = h + model.memory(h)
    ctm = model.ctm(h)
    h = h + ctm["latents"][:, -1]
    states = model.refine(h, return_trajectory=True)["trajectory"]
    vecs = [state[:, -1] for state in states]  # last position only
    cosines, rel = [], []
    for a, b in zip(vecs, vecs[1:]):
        cosines.append(float(F.cosine_similarity(a, b, dim=-1).mean()))
        rel.append(float(((b - a).norm(dim=-1) / a.norm(dim=-1).clamp(min=1e-6)).mean()))
    return cosines, rel


def run_task(task: str, seed: int, cfg: dict) -> tuple[list[dict], list[dict]]:
    evals = batches(task, seed, cfg, cfg["n_eval"], eval_set=True)
    rows: list[dict] = []

    m1 = build(seed, cfg, 1)
    train(m1, task, seed, cfg, cfg["steps"])
    rows.append({"seed": seed, "task": task, "config": "train_depth1", "depth": 1,
                 "acc": accuracy(m1, evals), "note": ""})

    m8 = build(seed, cfg, 8)
    train(m8, task, seed, cfg, cfg["steps"])
    for depth in DEPTHS:
        rows.append({"seed": seed, "task": task, "config": "train_depth8", "depth": depth,
                     "acc": accuracy(m8, evals, n_steps=depth), "note": "test-time depth"})

    fresh = build(seed + 1, cfg, 8)
    rows.append({"seed": seed, "task": task, "config": "untrained_depth8", "depth": 8,
                 "acc": accuracy(fresh, evals), "note": "no training"})

    mb = build(seed, cfg, 8)
    train(mb, task, seed, cfg, cfg["short_steps"], detach_steps=False)
    rows.append({"seed": seed, "task": task, "config": "bptt_full", "depth": 8,
                 "acc": accuracy(mb, evals), "note": f"{cfg['short_steps']} steps, full BPTT"})
    rows.append({"seed": seed, "task": task, "config": "bptt_full", "depth": 8,
                 "acc": accuracy(m8, evals), "note": f"{cfg['short_steps']} steps, 1-step grad"})

    cosines, rel = trajectory(m8, evals[0])
    traj_rows = [
        {"seed": seed, "task": task, "gap": f"{i + 1}->{i + 2}",
         "cosine": cos, "rel_change": change}
        for i, (cos, change) in enumerate(zip(cosines, rel))
    ]
    return rows, traj_rows


def write_csv(rows: list[dict], fields: list[str], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row[k] for k in fields})
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="E6/E6b — does depth pay?")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--tasks", nargs="+", default=["compose", "compose_seq"])
    parser.add_argument("--steps", type=int, default=DEFAULT_CFG["steps"])
    parser.add_argument("--short-steps", type=int, default=DEFAULT_CFG["short_steps"])
    parser.add_argument("--refiner", default=DEFAULT_CFG["refiner"],
                        choices=["residual", "cross", "gru"])
    parser.add_argument("--out", default="results")
    parser.add_argument("--tag", default="", help="suffix of the CSV names")
    args = parser.parse_args(argv)
    cfg = dict(DEFAULT_CFG)
    cfg.update({"steps": args.steps, "short_steps": args.short_steps,
                "refiner": args.refiner})

    started = time.time()
    rows: list[dict] = []
    traj: list[dict] = []
    specs = [_parse_spec(spec, cfg) for spec in args.tasks]
    args.tasks = [spec for spec, _ in specs]
    for task in args.tasks:
        for seed in args.seeds:
            r, t = run_task(task, seed, cfg)
            rows.extend(r)
            traj.extend(t)
    out = Path(args.out)
    write_csv(rows, FIELDS, out / f"e6_depth{args.tag}.csv")
    write_csv(traj, TRAJ_FIELDS, out / f"e6_trajectory{args.tag}.csv")

    print(f"{'task':>12} {'config':>16} {'depth':>6} {'acc':>7}  note")
    for row in rows:
        print(f"{row['task']:>12} {row['config']:>16} {row['depth']:>6} "
              f"{row['acc']:>7.4f}  {row['note']}")
    if traj:
        print("\nconsecutive refinement states:")
        for row in traj:
            print(f"  {row['task']:>12} {row['gap']:>6} cosine {row['cosine']:+.4f} "
                  f"relative change {row['rel_change']:.4f}")

    print()
    for task in args.tasks:
        d1 = [r["acc"] for r in rows if r["task"] == task and r["config"] == "train_depth1"]
        d8 = [r["acc"] for r in rows if r["task"] == task and r["config"] == "train_depth8"
              and r["depth"] == 8]
        cos = [r["cosine"] for r in traj if r["task"] == task]
        print(f"{task:>12}: depth 1 = {sum(d1)/len(d1):.4f} | depth 8 = {sum(d8)/len(d8):.4f} "
              f"| mean cosine = {sum(cos)/max(1, len(cos)):+.4f} "
              f"| chance = {1/28:.4f}")
    print(f"csv: {out / f'e6_depth{args.tag}.csv'} | elapsed {time.time() - started:.1f}s")
    print("config: " + json.dumps({k: v for k, v in cfg.items()}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
