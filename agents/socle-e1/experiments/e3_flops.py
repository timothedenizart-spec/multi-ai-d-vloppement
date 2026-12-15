"""Experiment E3 — inference FLOPs per byte (BLT patches) + E5 ablation.

E3 counts FLOPs analytically (1 multiply-add = 2 FLOPs):

* byte mode: the trunk runs on every byte;
* patch mode: the trunk runs on the BLT patches only (``pulse/bytes.py``), with a
  cheap encoder on top. Fewer positions means fewer FLOPs per byte.

The counts are formulas, not a hardware profile: they are reproducible, but they
are not a measured speed-up.

E5 is a test-time ablation on one trained model: teacher accuracy as a function
of the number of CTM ticks, with and without the synchronization term.

Outputs: ``results/e3_flops.csv``, ``results/e5_ablation.csv``.

Usage::

    python experiments/e3_flops.py --seeds 0
    python experiments/e3_flops.py --dry-run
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
from pulse.bytes import EntropyPatcher  # noqa: E402
from pulse.model import PULSE  # noqa: E402

FLOP_FIELDS = ["seed", "config", "n_bytes", "n_patches", "flops_per_byte", "ratio"]
ABLATION_FIELDS = ["seed", "n_ticks", "sync", "teacher_acc", "flops_per_position"]
DEFAULT_CFG = {
    "d_model": 64, "n_heads": 4, "n_ticks": 2, "n_steps": 8,
    "vocab": 32, "batch": 16, "length": 33, "lr": 5e-3, "steps": 300,
    "n_seq": 64, "seq_len": 64, "threshold": 0.5, "seed_data": 1234,
}


def flops_per_position(cfg: dict) -> float:
    """Analytic cost of one trunk position (memory + CTM + refinement + head)."""
    d = cfg["d_model"]
    heads = cfg["n_heads"]
    vocab = cfg["vocab"]
    dh = d // heads
    # memory: q,k,v + out projections, delta state (predict + write + read), n-gram
    memory = 2 * (3 * d * d + d * d + 3 * d * dh + 3 * d * d + 2 * d * d)
    # CTM: nlm projection + history + outer product + read-out + gate, per tick
    ctm_per_tick = 2 * (d * d + d + d * d + d * d + 2 * d * d + d * vocab)
    # refinement: GRU cell (3 gates) + input and output projections, per step
    refine_per_step = 2 * (3 * 2 * d * d + d * d + d * d)
    head = 2 * (d * vocab + 4 * d)
    return memory + cfg["n_ticks"] * ctm_per_tick + cfg["n_steps"] * refine_per_step + head


def encoder_flops_per_patch(cfg: dict) -> float:
    """n-gram pooling + projection inside the byte encoder (per patch)."""
    d = cfg["d_model"]
    return 2 * (3 * d * d + d)


def measure_patches(seed: int, cfg: dict) -> tuple[int, int]:
    """Return (n_bytes, n_patches) on deterministic byte sequences."""
    patcher = EntropyPatcher(cfg["threshold"])
    generator = torch.Generator(device="cpu").manual_seed(seed)
    n_bytes = n_patches = 0
    for _ in range(cfg["n_seq"]):
        entropy = torch.rand(cfg["seq_len"], generator=generator)
        n_bytes += cfg["seq_len"]
        n_patches += len(patcher.segment(entropy))
    return n_bytes, n_patches


def flops_report(seed: int, cfg: dict) -> dict:
    n_bytes, n_patches = measure_patches(seed, cfg)
    per_pos = flops_per_position(cfg)
    byte_mode = per_pos * n_bytes
    patch_mode = per_pos * n_patches + encoder_flops_per_patch(cfg) * n_patches
    return {
        "seed": seed,
        "config": "byte_vs_patch",
        "n_bytes": n_bytes,
        "n_patches": n_patches,
        "flops_per_byte": patch_mode / n_bytes,
        "ratio": patch_mode / byte_mode,
    }


def build_model(seed: int, cfg: dict) -> PULSE:
    torch.manual_seed(seed)
    return PULSE(vocab_size=tasks.VOCAB_SIZE, d_model=cfg["d_model"],
                 n_heads=cfg["n_heads"], n_ticks=cfg["n_ticks"],
                 n_steps=cfg["n_steps"], key_shift=1)


def train_model(model: PULSE, seed: int, cfg: dict) -> None:
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    for step in range(1, cfg["steps"] + 1):
        batch = tasks.make("copy", seed=7_000_000 + seed * 100_000 + step,
                           batch_size=cfg["batch"], length=cfg["length"])
        model.train()
        opt.zero_grad()
        flat = model(batch.x)["logits"].reshape(-1, tasks.VOCAB_SIZE)
        mask = batch.mask.reshape(-1)
        loss = F.cross_entropy(flat[mask], batch.y.reshape(-1)[mask])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()


@torch.no_grad()
def accuracy(model: PULSE, batches: list[tasks.Batch], n_ticks: int, use_sync: bool) -> float:
    correct = total = 0
    for batch in batches:
        pred = model(batch.x, n_ticks=n_ticks, use_sync=use_sync)["logits"].argmax(-1)
        correct += int(((pred == batch.y) & batch.mask).sum())
        total += int(batch.mask.sum())
    return correct / max(1, total)


def ablation(seed: int, cfg: dict) -> list[dict]:
    model = build_model(seed, cfg)
    train_model(model, seed, cfg)
    model.eval()
    evals = [tasks.make("copy", seed=9_000_000 + seed * 1000 + i, batch_size=16, length=cfg["length"])
             for i in range(4)]
    rows = []
    for ticks in (1, 2, 4, 8):
        for sync in (True, False):
            local = dict(cfg, n_ticks=ticks)
            rows.append({
                "seed": seed,
                "n_ticks": ticks,
                "sync": int(sync),
                "teacher_acc": accuracy(model, evals, ticks, sync),
                "flops_per_position": flops_per_position(local),
            })
    return rows


def write_csv(rows: list[dict], fields: list[str], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row[k] for k in fields})
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="E3 — FLOPs per byte, and E5 ablation")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--steps", type=int, default=DEFAULT_CFG["steps"])
    parser.add_argument("--threshold", type=float, default=DEFAULT_CFG["threshold"])
    parser.add_argument("--out", default="results")
    parser.add_argument("--ablate", action="store_true", help="also run the E5 ablation (trains one model)")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    cfg = dict(DEFAULT_CFG)
    cfg["steps"] = args.steps
    cfg["threshold"] = args.threshold
    if args.dry_run:
        print("E3 flops: byte mode vs patch mode, per seed", args.seeds)
        print("E5 ablation: n_ticks in (1, 2, 4, 8) x sync in (0, 1), one trained model per seed")
        print("config: " + json.dumps(cfg, sort_keys=True))
        return 0

    started = time.time()
    flops_rows = [flops_report(seed, cfg) for seed in args.seeds]
    out = Path(args.out)
    write_csv(flops_rows, FLOP_FIELDS, out / "e3_flops.csv")

    print(f"{'seed':>4} {'n_bytes':>8} {'n_patches':>10} {'flops/byte':>12} {'ratio':>7}")
    for r in flops_rows:
        print(f"{r['seed']:>4} {r['n_bytes']:>8} {r['n_patches']:>10} "
              f"{r['flops_per_byte']:>12.1f} {r['ratio']:>7.3f}")
    mean_ratio = sum(r["ratio"] for r in flops_rows) / len(flops_rows)
    print(f"mean ratio = {mean_ratio:.3f} (1 - ratio = {1 - mean_ratio:.1%} fewer FLOPs)")

    if args.ablate:
        rows: list[dict] = []
        for seed in args.seeds:
            rows.extend(ablation(seed, cfg))
        write_csv(rows, ABLATION_FIELDS, out / "e5_ablation.csv")
        print(f"\n{'ticks':>6} {'sync':>5} {'teacher':>8} {'flops/pos':>11}")
        for r in rows:
            print(f"{r['n_ticks']:>6} {r['sync']:>5} {r['teacher_acc']:>8.4f} "
                  f"{r['flops_per_position']:>11.0f}")
        with_sync = [r["teacher_acc"] for r in rows if r["sync"] == 1 and r["n_ticks"] == 8]
        without = [r["teacher_acc"] for r in rows if r["sync"] == 0 and r["n_ticks"] == 8]
        one = [r["teacher_acc"] for r in rows if r["sync"] == 1 and r["n_ticks"] == 1]
        print(f"\nticks 8 vs 1 (sync on): {sum(with_sync)/len(with_sync):.4f} vs "
              f"{sum(one)/len(one):.4f} | ticks 8 without sync: {sum(without)/len(without):.4f}")
    print(f"csv: {out / 'e3_flops.csv'} | elapsed {time.time() - started:.1f}s")
    print("config: " + json.dumps(cfg, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
