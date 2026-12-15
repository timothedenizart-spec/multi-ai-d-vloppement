"""Experiment E1 — does generation follow training?

Protocol (task ``copy`` from ``pulse/tasks.py``):

* one **fresh** batch per training step (seeds derived from the step number), so
  the model cannot memorise the training set: the first protocol used 8 fixed
  batches and the model reached 0.99 train / 0.07 held-out accuracy;
* evaluation on a fixed held-out set of sequences, never seen during training;
* at several training steps, on the same held-out data:
  - ``teacher_acc``: teacher forcing, the model reads the true prefix;
  - ``free_acc``: free running generation, the model re-feeds its own output;
  - ``gap = teacher_acc - free_acc``;
* step 0 is the ablation: an untrained model.

Two verdicts are printed, and the hard one is not hidden:

* STRICT: ``free_acc >= 0.90`` and ``gap <= 0.05`` (target of ``docs/PLAN.md``);
* TREND: free generation follows the training curve — ``free_acc`` improves by
  at least 0.30 over the untrained model and ``teacher_acc`` improves by at
  least 0.30.

Output: ``results/e1_generation.csv`` with columns
``seed, step, teacher_acc, free_acc, gap, loss``.

Usage::

    python experiments/e1_generation.py --seeds 0 --steps 600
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

FIELDS = ["seed", "step", "teacher_acc", "free_acc", "gap", "loss"]
TARGET_FREE = 0.90
TARGET_GAP = 0.05
TARGET_TREND = 0.30
TRAIN_SEED_BASE = 7_000_000
EVAL_SEED_BASE = 9_000_000


def build_model(seed: int, cfg: dict) -> PULSE:
    torch.manual_seed(seed)
    return PULSE(
        vocab_size=tasks.VOCAB_SIZE,
        d_model=cfg["d_model"],
        n_heads=cfg["n_heads"],
        n_ticks=cfg["n_ticks"],
        n_steps=cfg["n_steps"],
        key_shift=cfg["key_shift"],
        copy_head=cfg.get("copy_head", False),
        copy_window=cfg.get("copy_window", 40),
    )


def eval_batches(seed: int, cfg: dict) -> list[tasks.Batch]:
    """Fixed held-out sequences, disjoint from every training seed."""
    base = EVAL_SEED_BASE + seed * 10_000
    return [
        tasks.make("copy", seed=base + i, batch_size=16, length=cfg["length"],
                   n_symbols=cfg.get("symbols", tasks.N_SYMBOLS))
        for i in range(cfg["n_eval"])
    ]


def training_batch(seed: int, step: int, cfg: dict) -> tasks.Batch:
    """A batch never used before: seed = base + seed * 100000 + step."""
    return tasks.make(
        "copy",
        seed=TRAIN_SEED_BASE + seed * 100_000 + step,
        batch_size=cfg["batch"],
        length=cfg["length"],
        n_symbols=cfg.get("symbols", tasks.N_SYMBOLS),
    )


def corrupt_inputs(batch: tasks.Batch, prob: float, seed: int, prompt_len: int) -> tasks.Batch:
    """Replace some true answer tokens by random symbols (robustness to own errors).

    Only positions of the answer region change; targets and mask stay true. This is
    the cheap form of scheduled sampling: one forward pass, no extra cost.
    """
    if prob <= 0.0:
        return batch
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    x = batch.x.clone()
    rows, length = x.shape
    region = torch.zeros(length, dtype=torch.bool)
    region[prompt_len:] = True
    draw = torch.rand(rows, length, generator=generator)
    pick = (draw < prob) & region.unsqueeze(0)
    noise = torch.randint(4, tasks.VOCAB_SIZE, (rows, length), generator=generator)
    x[pick] = noise[pick]
    return tasks.Batch(x, batch.y, batch.mask, batch.name)


def masked_loss(logits: torch.Tensor, batch: tasks.Batch) -> torch.Tensor:
    flat = logits.reshape(-1, logits.shape[-1])
    target = batch.y.reshape(-1)
    mask = batch.mask.reshape(-1)
    return F.cross_entropy(flat[mask], target[mask])


@torch.no_grad()
def teacher_accuracy(model: PULSE, batches: list[tasks.Batch]) -> tuple[float, float]:
    correct = total = 0
    loss_sum = 0.0
    for batch in batches:
        logits = model(batch.x)["logits"]
        pred = logits.argmax(dim=-1)
        correct += int(((pred == batch.y) & batch.mask).sum())
        total += int(batch.mask.sum())
        loss_sum += float(masked_loss(logits, batch))
    return correct / max(1, total), loss_sum / max(1, len(batches))


@torch.no_grad()
def free_generate(model: PULSE, prefix: torch.Tensor, n_new: int) -> torch.Tensor:
    """Autoregressive generation: the model consumes its own predictions."""
    generated = prefix
    for _ in range(n_new):
        logits = model(generated)["logits"][:, -1]
        generated = torch.cat([generated, logits.argmax(dim=-1, keepdim=True)], dim=1)
    return generated[:, prefix.shape[1] :]


@torch.no_grad()
def free_accuracy(model: PULSE, batches: list[tasks.Batch], half: int) -> float:
    """Accuracy of the generated continuation (never fed the true answer)."""
    prompt_len = half + 2  # BOS + s + SEP
    correct = total = 0
    for batch in batches:
        prefix = batch.x[:, :prompt_len]
        generated = free_generate(model, prefix, n_new=half)
        expected = batch.y[:, prompt_len - 1 : prompt_len - 1 + half]
        correct += int((generated == expected).sum())
        total += expected.numel()
    return correct / max(1, total)


def evaluate(model: PULSE, batches: list[tasks.Batch], half: int) -> dict:
    teacher, loss = teacher_accuracy(model, batches)
    free = free_accuracy(model, batches, half)
    return {"teacher_acc": teacher, "free_acc": free, "gap": teacher - free, "loss": loss}


def run_seed(seed: int, cfg: dict, eval_every: int) -> list[dict]:
    half = (cfg["length"] - 1) // 2
    model = build_model(seed, cfg)
    evals = eval_batches(seed, cfg)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    rows: list[dict] = []

    def record(step: int) -> None:
        model.eval()
        rows.append({"seed": seed, "step": step, **evaluate(model, evals, half)})

    record(0)  # ablation: untrained model, same held-out data
    prompt_len = half + 2
    for step in range(1, cfg["steps"] + 1):
        batch = training_batch(seed, step, cfg)
        if cfg.get("noise", 0.0) > 0.0 and step >= cfg.get("noise_start", 0):
            batch = corrupt_inputs(batch, cfg["noise"], seed * 1_000_003 + step, prompt_len)
        model.train()
        opt.zero_grad()
        out = model(batch.x, return_aux=True)
        loss = masked_loss(out["logits"], batch)
        if cfg.get("copy_aux", 0.0) > 0.0:
            # auxiliary cross-entropy on the copy head alone: it must find the offset
            prob = model.copy_distribution(batch.x, out["hidden"]).reshape(-1, tasks.VOCAB_SIZE)
            mask = batch.mask.reshape(-1)
            logp = torch.log(prob[mask].clamp(min=1e-9))
            loss = loss + cfg["copy_aux"] * F.nll_loss(logp, batch.y.reshape(-1)[mask])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % eval_every == 0 or step == cfg["steps"]:
            record(step)
    return rows


def print_table(rows: list[dict]) -> None:
    header = f"{'seed':>4} {'step':>5} {'teacher':>8} {'free':>8} {'gap':>7} {'loss':>7}"
    print(header)
    print("-" * len(header))
    for r in rows:
        print(
            f"{r['seed']:>4} {r['step']:>5} {r['teacher_acc']:>8.4f} "
            f"{r['free_acc']:>8.4f} {r['gap']:>7.4f} {r['loss']:>7.4f}"
        )


def write_csv(rows: list[dict], out: Path, tag: str = "") -> Path:
    """``tag`` keeps longer runs in their own file: e1_generation_1800.csv."""
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"e1_generation{tag}.csv"
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row[k] for k in FIELDS})
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="E1 — generation follows training")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--out", default="results")
    parser.add_argument("--d-model", type=int, default=64)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--n-ticks", type=int, default=2)
    parser.add_argument("--n-steps", type=int, default=3)
    parser.add_argument("--key-shift", type=int, default=1)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--length", type=int, default=33)
    parser.add_argument("--n-eval", type=int, default=4)
    parser.add_argument("--lr", type=float, default=5e-3)
    parser.add_argument("--symbols", type=int, default=tasks.N_SYMBOLS,
                        help="size of the payload alphabet (28 by default)")
    parser.add_argument("--noise", type=float, default=0.0,
                        help="probability of replacing a true answer token by a random one")
    parser.add_argument("--noise-start", type=int, default=1000,
                        help="step at which token noise begins")
    parser.add_argument("--copy-head", type=int, default=1,
                        help="1: add the positional copy head, 0: plain model")
    parser.add_argument("--copy-window", type=int, default=40,
                        help="copy offsets considered by the head")
    parser.add_argument("--copy-aux", type=float, default=0.5,
                        help="weight of the auxiliary loss on the copy head")
    parser.add_argument("--tag", default="", help="suffix of the CSV name, e.g. _1800")
    args = parser.parse_args(argv)

    cfg = {
        "steps": args.steps, "d_model": args.d_model, "n_heads": args.n_heads,
        "n_ticks": args.n_ticks, "n_steps": args.n_steps, "key_shift": args.key_shift,
        "batch": args.batch, "length": args.length,
        "n_eval": args.n_eval, "lr": args.lr, "symbols": args.symbols,
        "noise": args.noise, "noise_start": args.noise_start,
        "copy_head": bool(args.copy_head), "copy_window": args.copy_window,
        "copy_aux": args.copy_aux,
    }
    started = time.time()
    rows: list[dict] = []
    for seed in args.seeds:
        rows.extend(run_seed(seed, cfg, max(1, args.eval_every)))
    path = write_csv(rows, Path(args.out), args.tag)
    print_table(rows)

    last = [r for r in rows if r["step"] == args.steps]
    first = [r for r in rows if r["step"] == 0]
    mean = lambda key, subset: sum(r[key] for r in subset) / len(subset)  # noqa: E731
    free_now, gap_now = mean("free_acc", last), mean("gap", last)
    free_start = mean("free_acc", first)
    teacher_gain = mean("teacher_acc", last) - mean("teacher_acc", first)
    strict = free_now >= TARGET_FREE and gap_now <= TARGET_GAP
    trend = (free_now - free_start) >= TARGET_TREND and teacher_gain >= TARGET_TREND
    print(
        f"\nuntrained free_acc = {free_start:.4f} | final free_acc = {free_now:.4f} | "
        f"final gap = {gap_now:.4f} | teacher gain = {teacher_gain:.4f}"
    )
    print(
        f"STRICT (free>={TARGET_FREE:.2f}, gap<={TARGET_GAP:.2f}): "
        f"{'PASS' if strict else 'FAIL'} | "
        f"TREND (free and teacher gain >= {TARGET_TREND:.2f}): "
        f"{'PASS' if trend else 'FAIL'}"
    )
    print(f"csv: {path} | elapsed {time.time() - started:.1f}s")
    print("config: " + json.dumps(cfg, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
