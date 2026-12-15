"""Eight small tasks. All use 16 input dims; each task owns a slice of shared logits."""
import torch

D_IN = 16
N_OUT = 22
TRAIN_N = 512
TEST_N = 256

# (name, n_classes, offset) -- offsets are disjoint slices of the 22 output logits
SPECS = [
    ("blob2", 2, 0),
    ("words3", 3, 2),
    ("shapes3", 3, 5),
    ("parity4", 2, 8),
    ("count4", 4, 10),
    ("seq3", 3, 14),
    ("mod3", 3, 17),
    ("match4", 2, 20),
]

_PROTOS = None


def _protos(gen):
    global _PROTOS
    if _PROTOS is None:
        _PROTOS = torch.randint(0, 2, (3, D_IN), generator=gen).float() * 2 - 1
    return _PROTOS


def _blob2(g, n):
    y = torch.randint(0, 2, (n,), generator=g)
    x = torch.randn(n, D_IN, generator=g) * 0.7
    x[:, 0] += torch.where(y == 0, 1.0, -1.0)
    return x, y


def _words3(g, n):
    y = torch.randint(0, 3, (n,), generator=g)
    x = _protos(g)[y] + torch.randn(n, D_IN, generator=g) * 0.9
    return x, y


def _shapes3(g, n):
    y = torch.randint(0, 3, (n,), generator=g)
    x = torch.randn(n, D_IN, generator=g) * 0.5
    for c in range(3):
        x[y == c, 2 + c] += 1.2
    return x, y


def _parity4(g, n):
    x = torch.zeros(n, D_IN)
    x[:, :4] = (torch.rand(n, 4, generator=g) < 0.5).float()
    y = (x[:, :4].sum(1).long() % 2)
    return x, y


def _count4(g, n):
    x = torch.zeros(n, D_IN)
    x[:, :6] = (torch.rand(n, 6, generator=g) < 0.5).float()
    y = x[:, :6].sum(1).long().clamp(max=3)
    return x, y


def _seq3(g, n):
    x = torch.zeros(n, D_IN)
    y = torch.zeros(n, dtype=torch.long)
    for i in range(n):
        s = int(torch.randint(0, 3, (1,), generator=g))
        toks = [(s + k) % 3 for k in range(3)]
        for k, t in enumerate(toks):
            x[i, 3 * k + t] = 1.0
        y[i] = (toks[-1] + 1) % 3
    return x, y


def _mod3(g, n):
    x = torch.zeros(n, D_IN)
    a = torch.randint(0, 3, (n,), generator=g)
    b = torch.randint(0, 3, (n,), generator=g)
    x[torch.arange(n), a] = 1.0
    x[torch.arange(n), 3 + b] = 1.0
    return x, (a + b) % 3


def _match4(g, n):
    x = torch.zeros(n, D_IN)
    x[:, 8:] = torch.randn(n, 8, generator=g) * 0.5
    a = torch.randint(0, 4, (n,), generator=g)
    b = torch.randint(0, 4, (n,), generator=g)
    if n >= 4:  # make the positive class common enough to learn
        b[: n // 4] = a[: n // 4]
    x[torch.arange(n), a] = 1.0
    x[torch.arange(n), 4 + b] = 1.0
    return x, (a == b).long()


_GENS = [_blob2, _words3, _shapes3, _parity4, _count4, _seq3, _mod3, _match4]


class Task:
    def __init__(self, idx, train_x, train_y, test_x, test_y, spec=None):
        self.idx = idx
        self.name, self.n_classes, self.offset = spec if spec else SPECS[idx]
        self.train_x, self.train_y = train_x, train_y
        self.test_x, self.test_y = test_x, test_y
        self.symbol = f"T{idx + 1}"

    @property
    def slice(self):
        return slice(self.offset, self.offset + self.n_classes)


def build_tasks(seed=0):
    tasks = []
    for i, fn in enumerate(_GENS):
        g = torch.Generator().manual_seed(10_000 * (seed + 1) + i)
        tx, ty = fn(g, TRAIN_N)
        vx, vy = fn(g, TEST_N)
        tasks.append(Task(i, tx, ty, vx, vy))
    return tasks
