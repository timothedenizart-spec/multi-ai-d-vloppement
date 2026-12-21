"""Synthetic controlled symbol / sequence tasks for the recognition-layer sprint.

Six tasks, 4 classes each, 16 input dimensions, 24 output logits (6 x 4 slices).
Two tasks (sym4 and sym4_shift) are a close pair that differs only by a small
constant translation, to stress the router.
"""
import torch

D_IN = 16
N_TASKS = 6
N_CLASSES = 4
N_OUT = N_TASKS * N_CLASSES
TRAIN_N = 512
TEST_N = 256

SPECS = [
    ("sym4", 0),
    ("sym4_shift", 4),
    ("parity4", 8),
    ("argmax4", 12),
    ("cycle4", 16),
    ("sum4", 20),
]

_G = torch.Generator().manual_seed(1234)
PROTOS = torch.randint(0, 2, (4, D_IN), generator=_G).float() * 2 - 1
SHIFT = torch.randn(D_IN, generator=_G)
SHIFT = SHIFT / SHIFT.norm() * 0.45


def _sym4(g, n, shift=0.0):
    y = torch.randint(0, 4, (n,), generator=g)
    x = PROTOS[y] + torch.randn(n, D_IN, generator=g) * 0.8
    if shift:
        x = x + SHIFT * shift
    return x, y


def _parity4(g, n):
    x = torch.zeros(n, D_IN)
    bits = (torch.rand(n, 4, generator=g) < 0.5).float()
    x[:, :4] = bits
    p0 = bits[:, :2].sum(1).long() % 2
    p1 = bits[:, 2:].sum(1).long() % 2
    return x, 2 * p0 + p1


def _argmax4(g, n):
    x = torch.zeros(n, D_IN)
    x[:, :4] = torch.randn(n, 4, generator=g)
    return x, x[:, :4].argmax(1)


def _cycle4(g, n):
    x = torch.zeros(n, D_IN)
    y = torch.zeros(n, dtype=torch.long)
    s0 = torch.randint(0, 4, (n,), generator=g)
    for k in range(3):
        x[torch.arange(n), 4 * k + ((s0 + k) % 4)] = 1.0
    y = (s0 + 3) % 4
    return x, y


def _sum4(g, n):
    x = torch.zeros(n, D_IN)
    a = torch.randint(0, 4, (n,), generator=g)
    b = torch.randint(0, 4, (n,), generator=g)
    rows = torch.arange(n)
    x[rows, a] = 1.0
    x[rows, 4 + b] = 1.0
    return x, (a + b) % 4


_GENS = [
    lambda g, n: _sym4(g, n, 0.0),
    lambda g, n: _sym4(g, n, 1.0),
    _parity4,
    _argmax4,
    _cycle4,
    _sum4,
]


class Task:
    def __init__(self, idx, tx, ty, vx, vy, spec=None):
        self.idx = idx
        self.name, self.offset = spec if spec else SPECS[idx]
        self.n_classes = N_CLASSES
        self.train_x, self.train_y = tx, ty
        self.test_x, self.test_y = vx, vy
        self.symbol = f"T{idx + 1}"

    @property
    def slice(self):
        return slice(self.offset, self.offset + self.n_classes)


def shifted_variant(task, seed=77, amount=2.0):
    """A new-version copy of task 0: same symbol, shifted input distribution."""
    g = torch.Generator().manual_seed(seed)
    tx, ty = _sym4(g, TRAIN_N, amount)
    vx, vy = _sym4(g, TEST_N, amount)
    t = Task(task.idx, tx, ty, vx, vy)
    return t


# ---------- harder synthetic bench (same 6 x 4 layout) ----------
def _h_close_sym(g, n):
    y = torch.randint(0, 4, (n,), generator=g)
    x = PROTOS[y] * 0.6 + torch.randn(n, D_IN, generator=g) * 0.8
    return x, y


def _h_parity6(g, n):
    x = torch.zeros(n, D_IN)
    bits = (torch.rand(n, 6, generator=g) < 0.5).float()
    x[:, :6] = bits
    p0 = bits[:, :2].sum(1).long() % 2
    p1 = bits[:, 2:4].sum(1).long() % 2
    p2 = bits[:, 4:].sum(1).long() % 2
    return x, (2 * p0 + p1 + p2) % 4


def _h_cycle8(g, n):
    x = torch.zeros(n, D_IN)
    rows = torch.arange(n)
    s0 = torch.randint(0, 8, (n,), generator=g)
    s1 = (s0 + 1) % 8
    s2 = (s0 + 2) % 8
    x[rows, s0] = 1.0
    x[rows, 8 + s1] = 1.0
    return x, s2 % 4


def _h_sum8(g, n):
    x = torch.zeros(n, D_IN)
    rows = torch.arange(n)
    a = torch.randint(0, 8, (n,), generator=g)
    b = torch.randint(0, 8, (n,), generator=g)
    x[rows, a] = 1.0
    x[rows, 8 + b] = 1.0
    return x, (a + b) % 4


def _h_match8(g, n):
    x = torch.zeros(n, D_IN)
    rows = torch.arange(n)
    a = torch.randint(0, 8, (n,), generator=g)
    b = torch.randint(0, 8, (n,), generator=g)
    x[rows, a] = 1.0
    x[rows, 8 + b] = 1.0
    y = torch.full((n,), 3, dtype=torch.long)
    y[(a % 2) == (b % 2)] = 2
    y[(a // 4) == (b // 4)] = 1
    y[a == b] = 0
    return x, y


_HARD_FNS = [
    _h_close_sym,
    lambda g, n: _sym4(g, n, 0.35),
    _h_parity6,
    _h_cycle8,
    _h_sum8,
    _h_match8,
]
HARD_NAMES = ["h_sym4_close", "h_sym4_shift", "h_parity6", "h_cycle8",
              "h_sum8", "h_match8"]


def build_hard_tasks(seed=0):
    tasks = []
    for i, fn in enumerate(_HARD_FNS):
        g = torch.Generator().manual_seed(50_000 * (seed + 1) + i)
        tx, ty = fn(g, TRAIN_N)
        vx, vy = fn(g, TEST_N)
        off = SPECS[i][1]
        tasks.append(Task(i, tx, ty, vx, vy, spec=(HARD_NAMES[i], off)))
    return tasks


def build_tasks(seed=0):
    tasks = []
    for i, fn in enumerate(_GENS):
        g = torch.Generator().manual_seed(10_000 * (seed + 1) + i)
        tx, ty = fn(g, TRAIN_N)
        vx, vy = fn(g, TEST_N)
        tasks.append(Task(i, tx, ty, vx, vy))
    return tasks
