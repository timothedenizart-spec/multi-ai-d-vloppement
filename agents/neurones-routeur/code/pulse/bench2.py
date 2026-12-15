"""Bench for pass 2: the 8 v1 tasks plus 4 phase-2 tasks, two of them close pairs."""
import torch

from .tasks import D_IN, SPECS, Task, build_tasks

EXTRA_SPECS = [
    ("count7", 4, 22),
    ("count8", 4, 26),
    ("shapes3n", 3, 30),
    ("shapes3nn", 3, 33),
]
N_OUT2 = 36
N_PHASE1 = 8


def _count(g, n, bits):
    x = torch.zeros(n, D_IN)
    x[:, :bits] = (torch.rand(n, bits, generator=g) < 0.5).float()
    y = x[:, :bits].sum(1).long().clamp(max=3)
    return x, y


def _shapes(g, n, center, noise):
    y = torch.randint(0, 3, (n,), generator=g)
    x = torch.randn(n, D_IN, generator=g) * noise
    for c in range(3):
        x[y == c, 2 + c] += center
    return x, y


_GENS = [
    lambda g, n: _count(g, n, 7),
    lambda g, n: _count(g, n, 8),
    lambda g, n: _shapes(g, n, 1.0, 0.5),
    lambda g, n: _shapes(g, n, 0.9, 0.5),
]


def build_bench(seed=0):
    tasks = build_tasks(seed)
    for j, (name, ncls, off) in enumerate(EXTRA_SPECS):
        idx = N_PHASE1 + j
        g = torch.Generator().manual_seed(10_000 * (seed + 1) + idx)
        tx, ty = _GENS[j](g, 512)
        vx, vy = _GENS[j](g, 256)
        tasks.append(Task(idx, tx, ty, vx, vy, spec=(name, ncls, off)))
    return tasks


AMBIGUOUS_PAIRS = [(8, 9), (10, 11), (2, 10)]  # (T9,T10), (T11,T12), (T3,T11)
