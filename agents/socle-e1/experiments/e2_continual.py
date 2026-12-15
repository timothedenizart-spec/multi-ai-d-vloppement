"""Experiment E2 — catastrophic forgetting on 6 chained tasks.

Setup (CPU, fast, deterministic):

* frozen random features: ``Embedding(32, 192)`` that never trains, so the only
  learning is a linear read-out ``W: 192 -> 32``;
* 6 tasks = 6 different permutations ``pi_t`` of the 32 symbols: ``y = pi_t(x)``;
* each task owns a block of 32 columns of ``W`` (6 x 32 = 192). At training and
  at evaluation a task reads *and* writes only its own block, so all methods are
  compared under the same rule and the task identity is known;
* 4 methods: ``naive`` (full matrix, no protection), ``replay`` (full matrix +
  stored examples), ``ortho`` (gradient restricted to the task block),
  ``ortho+replay`` (both).

The measured quantity is retro-active accuracy: after training task ``t``, how
well does the model still do on tasks ``1..t``? ``retention`` = mean accuracy on
tasks 1..5 measured after task 6, minus nothing (raw accuracy, chance = 1/32).

Outputs:

* ``results/e2_continual.csv``  (seed, method, after_task, eval_task, acc)
* ``results/e2_summary.csv``    (seed, method, own_acc_mean, retention, final_mean)

Usage::

    python experiments/e2_continual.py --seeds 0 1 2
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pulse.ortho import ReplayBuffer  # noqa: E402

FIELDS = ["seed", "method", "after_task", "eval_task", "acc"]
SUMMARY_FIELDS = ["seed", "method", "own_acc_mean", "retention", "final_mean"]
METHODS = ("naive", "replay", "ortho", "ortho+replay")
VOCAB = 32
DEFAULT_CFG = {
    "d_model": 192,
    "n_tasks": 6,
    "steps": 200,
    "batch": 64,
    "lr": 2e-2,
    "replay_capacity": 512,
    "replay_ratio": 0.5,
}


def build(seed: int, cfg: dict):
    torch.manual_seed(seed)
    features = nn.Embedding(VOCAB, cfg["d_model"])
    for param in features.parameters():
        param.requires_grad_(False)
    head = nn.Linear(cfg["d_model"], VOCAB, bias=False)
    generator = torch.Generator(device="cpu").manual_seed(seed + 7)
    perms = [torch.randperm(VOCAB, generator=generator) for _ in range(cfg["n_tasks"])]
    return features, head, perms


def block_slice(task: int, cfg: dict) -> slice:
    size = cfg["d_model"] // cfg["n_tasks"]
    return slice(task * size, (task + 1) * size)


@torch.no_grad()
def accuracy(head: nn.Linear, features: nn.Embedding, perm: torch.Tensor, task: int, cfg: dict) -> float:
    x = torch.arange(VOCAB)
    y = perm[x]
    sl = block_slice(task, cfg)
    logits = F.linear(features(x)[:, sl], head.weight[:, sl])
    return float((logits.argmax(-1) == y).float().mean())


def train_task(
    head: nn.Linear,
    features: nn.Embedding,
    perm: torch.Tensor,
    task: int,
    method: str,
    cfg: dict,
    buffer: ReplayBuffer | None,
    seed: int,
):
    generator = torch.Generator(device="cpu").manual_seed(seed * 1000 + task)
    opt = torch.optim.Adam(head.parameters(), lr=cfg["lr"])
    sl = block_slice(task, cfg)
    for step in range(cfg["steps"]):
        x = torch.randint(0, VOCAB, (cfg["batch"],), generator=generator)
        y = perm[x]
        f = features(x)
        if buffer is not None and "replay" in method and len(buffer) > 0:
            past = buffer.sample(int(cfg["replay_ratio"] * cfg["batch"]), seed=seed * 10_000 + task * 100 + step)
            f = torch.cat([f, past["x"]], dim=0)
            y = torch.cat([y, past["y"]], dim=0)
        opt.zero_grad()
        loss = F.cross_entropy(head(f), y)
        loss.backward()
        if "ortho" in method:
            # the gradient may only touch the columns of this task
            mask = torch.zeros_like(head.weight)
            mask[:, sl] = 1.0
            head.weight.grad *= mask
        opt.step()
        if buffer is not None and "replay" in method:
            buffer.add(features(x), y[: cfg["batch"]], task_id=task)


def run_seed(seed: int, cfg: dict) -> tuple[list[dict], list[dict]]:
    features, head, perms = build(seed, cfg)
    buffer = ReplayBuffer(capacity=cfg["replay_capacity"], d_model=cfg["d_model"])
    rows: list[dict] = []
    summary: list[dict] = []
    for method in METHODS:
        # every method starts from the same initial head
        torch.manual_seed(seed + 11)
        head = nn.Linear(cfg["d_model"], VOCAB, bias=False)
        own = []
        table = {}
        for task in range(cfg["n_tasks"]):
            train_task(head, features, perms[task], task, method, cfg, buffer, seed)
            own.append(accuracy(head, features, perms[task], task, cfg))
            for j in range(task + 1):
                acc = accuracy(head, features, perms[j], j, cfg)
                table[(task + 1, j + 1)] = acc
                rows.append({"seed": seed, "method": method, "after_task": task + 1,
                             "eval_task": j + 1, "acc": acc})
        final = [table[(cfg["n_tasks"], j)] for j in range(1, cfg["n_tasks"])]
        summary.append({
            "seed": seed,
            "method": method,
            "own_acc_mean": sum(own) / len(own),
            "retention": sum(final) / len(final),
            "final_mean": sum(table[(cfg["n_tasks"], j)] for j in range(1, cfg["n_tasks"] + 1))
            / cfg["n_tasks"],
        })
    return rows, summary


def write_csv(rows: list[dict], fields: list[str], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row[k] for k in fields})
    return path


def print_tables(rows: list[dict], summary: list[dict], cfg: dict) -> None:
    print("retro-active accuracy after each task (mean over seeds)")
    print(f"{'method':>13} " + " ".join(f"T{t:<6}" for t in range(1, cfg["n_tasks"] + 1)))
    for method in METHODS:
        cells = []
        for t in range(1, cfg["n_tasks"] + 1):
            values = [r["acc"] for r in rows if r["method"] == method and r["after_task"] == t and r["eval_task"] == t]
            cells.append(f"{sum(values) / len(values):.3f} "[:6])
        print(f"{method:>13} " + " ".join(f"{c:<6}" for c in cells))
    print(f"\n{'method':>13} {'own_acc':>8} {'retention':>10} {'final':>7}")
    for method in METHODS:
        cells = [s for s in summary if s["method"] == method]
        print(
            f"{method:>13} {sum(c['own_acc_mean'] for c in cells) / len(cells):>8.3f} "
            f"{sum(c['retention'] for c in cells) / len(cells):>10.3f} "
            f"{sum(c['final_mean'] for c in cells) / len(cells):>7.3f}"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="E2 — 6 chained tasks, forgetting")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--steps", type=int, default=DEFAULT_CFG["steps"])
    parser.add_argument("--out", default="results")
    parser.add_argument("--d-model", type=int, default=DEFAULT_CFG["d_model"])
    parser.add_argument("--n-tasks", type=int, default=DEFAULT_CFG["n_tasks"])
    args = parser.parse_args(argv)

    cfg = dict(DEFAULT_CFG)
    cfg["steps"] = args.steps
    cfg["d_model"] = args.d_model
    cfg["n_tasks"] = args.n_tasks
    if cfg["d_model"] % cfg["n_tasks"] != 0:
        raise SystemExit("d_model must be divisible by n_tasks")

    started = time.time()
    rows: list[dict] = []
    summary: list[dict] = []
    for seed in args.seeds:
        r, s = run_seed(seed, cfg)
        rows.extend(r)
        summary.extend(s)
    out = Path(args.out)
    write_csv(rows, FIELDS, out / "e2_continual.csv")
    write_csv(summary, SUMMARY_FIELDS, out / "e2_summary.csv")
    print_tables(rows, summary, cfg)

    best = max(METHODS, key=lambda m: sum(s["retention"] for s in summary if s["method"] == m))
    naive = [s for s in summary if s["method"] == "naive"]
    ortho = [s for s in summary if s["method"] == "ortho"]
    gap = sum(s["retention"] for s in ortho) / len(ortho) - sum(s["retention"] for s in naive) / len(naive)
    print(f"\nbest retention: {best} | ortho - naive = {gap:+.3f} (target >= +0.30)")
    print(f"csv: {out / 'e2_continual.csv'} | summary: {out / 'e2_summary.csv'} | "
          f"elapsed {time.time() - started:.1f}s")
    print("config: " + json.dumps(cfg, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
