"""Deterministic toy tasks for P.U.L.S.E. (experiment E1).

No download, no external data: every batch comes from a fixed seed.

Vocabulary (32 symbols, byte-compatible):

===  ====  ==========================================
id   name  role
===  ====  ==========================================
0    PAD   padding
1    BOS   start of sequence
2    SEP   separator between prompt and answer
3    MASK  masked symbol (used by the denoising experiment)
4-31 SIM   payload symbols
===  ====  ==========================================

Tasks:

* ``copy``     — the model reads ``s`` then must repeat ``s`` after ``SEP``.
* ``periodic`` — the model reads a periodic pattern and must continue it.
* ``parity``   — the model must output the running XOR parity of each symbol.

CLI::

    python -m pulse.tasks --out data --seed 0 --batch 4
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import torch

PAD, BOS, SEP, MASK = 0, 1, 2, 3
N_SYMBOLS = 28
VOCAB_SIZE = 32

__all__ = [
    "Batch",
    "PAD",
    "BOS",
    "SEP",
    "MASK",
    "N_SYMBOLS",
    "VOCAB_SIZE",
    "TASKS",
    "make",
    "split",
    "dump_csv",
]


@dataclass(frozen=True)
class Batch:
    """One deterministic batch of a toy task.

    ``x`` and ``y`` have shape ``(B, L)`` and dtype ``int64``.
    ``mask`` has shape ``(B, L)``: ``True`` at the positions the loss scores.
    """

    x: torch.Tensor
    y: torch.Tensor
    mask: torch.Tensor
    name: str = ""

    def __len__(self) -> int:  # number of scored positions
        return int(self.mask.sum())

    def to(self, device: torch.device | str) -> "Batch":
        return Batch(self.x.to(device), self.y.to(device), self.mask.to(device), self.name)

    def accuracy(self, logits: torch.Tensor) -> float:
        """Fraction of correct predictions on the scored positions."""
        pred = logits.argmax(dim=-1)
        correct = (pred == self.y) & self.mask
        return float(correct.sum()) / max(1, int(self.mask.sum()))


def _generator(seed: int) -> torch.Generator:
    g = torch.Generator(device="cpu")
    g.manual_seed(int(seed))
    return g


def _pack(tokens: torch.Tensor, score_from: int, name: str) -> Batch:
    """Cut ``tokens`` (B, L+1) into next-symbol pairs and a scoring mask."""
    x, y = tokens[:, :-1], tokens[:, 1:]
    length = x.shape[1]
    mask = torch.zeros(length, dtype=torch.bool)
    mask[score_from:] = True
    mask = mask.unsqueeze(0).expand_as(x).contiguous()
    return Batch(x.contiguous(), y.contiguous(), mask, name)


def copy_task(seed: int, batch_size: int = 16, length: int = 33,
              n_symbols: int = N_SYMBOLS) -> Batch:
    """Repeat task: ``BOS s SEP s``, scored on the repeated part.

    ``length`` must be odd and >= 7. ``n_symbols`` shrinks the alphabet (E1 uses
    8 symbols, which shortens the free-generation chain and its error compounding).
    """
    if length % 2 == 0 or length < 7:
        raise ValueError("copy: length must be odd and >= 7")
    if not 2 <= int(n_symbols) <= N_SYMBOLS:
        raise ValueError(f"n_symbols must be in [2, {N_SYMBOLS}]")
    half = (length - 1) // 2
    g = _generator(seed)
    s = torch.randint(4, 4 + int(n_symbols), (batch_size, half), generator=g)
    bos = torch.full((batch_size, 1), BOS, dtype=torch.long)
    sep = torch.full((batch_size, 1), SEP, dtype=torch.long)
    tokens = torch.cat([bos, s, sep, s], dim=1)  # length 2*half + 2
    return _pack(tokens, score_from=half + 1, name="copy")


def periodic_task(seed: int, batch_size: int = 16, length: int = 32,
                 n_symbols: int = N_SYMBOLS) -> Batch:
    """Continuation of a periodic pattern of period 2..5, scored on the last half."""
    if length < 8:
        raise ValueError("periodic: length must be >= 8")
    if not 2 <= int(n_symbols) <= N_SYMBOLS:
        raise ValueError(f"n_symbols must be in [2, {N_SYMBOLS}]")
    g = _generator(seed)
    period = 2 + int(torch.randint(0, 4, (1,), generator=g).item())
    pattern = torch.randint(4, 4 + int(n_symbols), (batch_size, period), generator=g)
    reps = (length + period - 1) // period + 1
    body = pattern.repeat(1, reps)[:, : length - 1]
    bos = torch.full((batch_size, 1), BOS, dtype=torch.long)
    tokens = torch.cat([bos, body], dim=1)  # length
    return _pack(tokens, score_from=(length - 1) // 2, name="periodic")


def parity_task(seed: int, batch_size: int = 16, length: int = 32) -> Batch:
    """Running XOR parity: input symbols in {4, 5}, target = parity in {4, 5}.

    Every position is scored. ``x`` and ``y`` are not a shift of one another.
    """
    if length < 4:
        raise ValueError("parity: length must be >= 4")
    g = _generator(seed)
    bits = torch.randint(0, 2, (batch_size, length), generator=g)
    par = torch.cumsum(bits, dim=1) % 2
    x = 4 + bits
    y = 4 + par
    mask = torch.ones_like(x, dtype=torch.bool)
    return Batch(x.contiguous(), y.contiguous(), mask, "parity")


def _chain_permutations(seed: int = 424242) -> torch.Tensor:
    """Three fixed permutations of the symbol indices (part of the task definition)."""
    generator = _generator(seed)
    return torch.stack(
        [torch.randperm(N_SYMBOLS, generator=generator) for _ in range(3)], dim=0
    )


CHAIN_PERMUTATIONS = _chain_permutations()


def compose_task(seed: int, batch_size: int = 16, length: int | None = None,
                 depth: int = 3) -> Batch:
    """k-step substitution: ``BOS c1..ck SEP q ans``, only the answer is scored.

    ``ans`` is the query symbol passed through ``k`` fixed permutations chosen by
    the chain ``c1..ck``. One output position must therefore apply ``k``
    substitutions in a row: a task where thinking depth should pay off.
    """
    k = int(depth)
    if not 1 <= k <= 8:
        raise ValueError("compose: depth must be in [1, 8]")
    g = _generator(seed)
    chain = torch.randint(0, CHAIN_PERMUTATIONS.shape[0], (batch_size, k), generator=g)
    query = torch.randint(0, N_SYMBOLS, (batch_size,), generator=g)
    value = query.clone()
    rows = torch.arange(batch_size)
    for step in range(k):
        perm = CHAIN_PERMUTATIONS[chain[:, step]]  # (B, N_SYMBOLS)
        value = perm[rows, value]
    bos = torch.full((batch_size, 1), BOS, dtype=torch.long)
    sep = torch.full((batch_size, 1), SEP, dtype=torch.long)
    tokens = torch.cat(
        [bos, chain + 4, sep, (query + 4).unsqueeze(1), (value + 4).unsqueeze(1)], dim=1
    )
    x, y = tokens[:, :-1].contiguous(), tokens[:, 1:].contiguous()
    mask = torch.zeros(x.shape, dtype=torch.bool)
    mask[:, -1] = True
    return Batch(x, y, mask, "compose")


def compose_seq_task(seed: int, batch_size: int = 16, length: int | None = None,
                     depth: int = 4) -> Batch:
    """Same chain as ``compose``, applied one element at a time (E6b).

    Input: ``BOS q c1..ck``. The running value is scored after every chain element,
    but it is **never** written back into the input: the model must keep it in its
    own state. A parallel copy of the answer does not exist, so a single pass has
    to chain the substitutions itself.
    """
    k = int(depth)
    if not 1 <= k <= 8:
        raise ValueError("compose_seq: depth must be in [1, 8]")
    g = _generator(seed)
    chain = torch.randint(0, CHAIN_PERMUTATIONS.shape[0], (batch_size, k), generator=g)
    query = torch.randint(0, N_SYMBOLS, (batch_size,), generator=g)
    rows = torch.arange(batch_size)
    bos = torch.full((batch_size, 1), BOS, dtype=torch.long)
    x = torch.cat([bos, (query + 4).unsqueeze(1), chain + 4], dim=1)  # BOS, q, c1..ck
    y = torch.zeros_like(x)
    value = query.clone()
    for step in range(k):
        value = CHAIN_PERMUTATIONS[chain[:, step]][rows, value]
        y[:, 2 + step] = value + 4  # running value, never fed back as input
    mask = torch.zeros_like(x, dtype=torch.bool)
    mask[:, 2:] = True
    return Batch(x, y, mask, "compose_seq")


TASKS = {
    "copy": copy_task,
    "periodic": periodic_task,
    "parity": parity_task,
    "compose": compose_task,
    "compose_seq": compose_seq_task,
}


def make(name: str, seed: int, batch_size: int = 16, length: int | None = None,
         n_symbols: int | None = None, **extra) -> Batch:
    """Build one batch of task ``name``. Same arguments -> identical tensors.

    Extra keyword arguments go to the task itself (e.g. ``depth`` for ``compose``).
    """
    if name not in TASKS:
        raise KeyError(f"unknown task {name!r}; available: {sorted(TASKS)}")
    kwargs: dict = dict(extra)
    if length is not None:
        kwargs["length"] = length
    if n_symbols is not None and name in ("copy", "periodic"):
        kwargs["n_symbols"] = n_symbols
    return TASKS[name](seed=seed, batch_size=batch_size, **kwargs)


def split(
    name: str,
    seed: int,
    n_train: int = 8,
    n_eval: int = 4,
    batch_size: int = 16,
    length: int | None = None,
) -> tuple[list[Batch], list[Batch]]:
    """Deterministic train/eval split: disjoint seeds derived from ``seed``."""
    base = (int(seed) + 1) * 10_000
    train = [make(name, base + i, batch_size, length) for i in range(n_train)]
    evals = [make(name, base + 5_000 + i, batch_size, length) for i in range(n_eval)]
    return train, evals


def dump_csv(batches: list[Batch], path: str | Path) -> Path:
    """Write batches to CSV: one row per position (batch, t, x, y, mask)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["batch", "t", "x", "y", "mask"])
        for b, batch in enumerate(batches):
            for t in range(batch.x.shape[1]):
                writer.writerow(
                    [b, t, int(batch.x[b, t]), int(batch.y[b, t]), int(batch.mask[b, t])]
                )
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate the deterministic toy datasets.")
    parser.add_argument("--out", default="data")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--task", default="", help="only this task (default: all)")
    args = parser.parse_args(argv)

    out = Path(args.out)
    names = [args.task] if args.task else list(TASKS)
    for name in names:
        batches = [make(name, args.seed * 1000 + i, batch_size=args.batch) for i in range(2)]
        # compose is written with its default depth
        path = dump_csv(batches, out / f"{name}_seed{args.seed}.csv")
        print(f"{name}: {path} ({len(batches)} batches x {batches[0].x.shape[1]} positions)")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
