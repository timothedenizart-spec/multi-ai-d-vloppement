"""Symbol router: a small MLP on label-free task descriptors."""
import torch
import torch.nn.functional as F

from .tasks import D_IN

DESC_DIM = 3 * D_IN + 4


def descriptor(x):
    """Label-free descriptor of a task, built from inputs only."""
    mu = x.mean(0)
    sd = x.std(0) if x.shape[0] > 1 else torch.zeros(D_IN)
    ma = x.abs().mean(0)
    extra = torch.tensor([
        float(x.norm(dim=1).mean()),
        float(x.min()),
        float(x.max()),
        float((x.abs() > 0.3).float().mean()),
    ])
    return torch.cat([mu, sd, ma, extra])


class Router(torch.nn.Module):
    def __init__(self, n_tasks=8, hidden=48):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(DESC_DIM, hidden), torch.nn.ReLU(),
            torch.nn.Linear(hidden, n_tasks),
        )

    def forward(self, d):
        return self.net(d)


def make_descriptors(tasks, split="train", subsets=24, batch=64, seed=0):
    """Descriptors from unlabeled inputs only. Returns (desc, task_idx)."""
    g = torch.Generator().manual_seed(seed)
    xs, ys = [], []
    for t in tasks:
        data = t.train_x if split == "train" else t.test_x
        for _ in range(subsets):
            idx = torch.randint(0, data.shape[0], (batch,), generator=g)
            xs.append(descriptor(data[idx]))
            ys.append(t.idx)
    return torch.stack(xs), torch.tensor(ys)


def train_router(tasks, steps=600, seed=0, lr=3e-3):
    torch.manual_seed(seed)
    net = Router(len(tasks))
    d, y = make_descriptors(tasks, "train", seed=seed)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    for _ in range(steps):
        perm = torch.randperm(d.shape[0])
        for s in range(0, d.shape[0], 128):
            b = perm[s:s + 128]
            loss = F.cross_entropy(net(d[b]), y[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net


def eval_router(net, tasks, seed=0, subsets=12):
    d, y = make_descriptors(tasks, "test", subsets=subsets, seed=seed + 999)
    with torch.no_grad():
        pred = net(d).argmax(1)
    return float((pred == y).float().mean()), pred, y
