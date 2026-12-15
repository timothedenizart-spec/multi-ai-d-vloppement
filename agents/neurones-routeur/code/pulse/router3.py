"""Three routing signals: richer descriptor, few labelled examples, contrastive metric."""
import time

import torch
import torch.nn.functional as F

from .bench2 import N_PHASE1, build_bench
from .bench2 import _GENS as P2_GENS
from .tasks import D_IN, _GENS as P1_GENS

N_TASKS = 12
RICH_DIM = 16 * 5 + 1 + 16  # 97


# ---------------- independent task draws ----------------
def regenerate(idx, seed, n):
    """Fresh, independent draw of task idx (inputs and labels)."""
    g = torch.Generator().manual_seed(seed)
    fn = P1_GENS[idx] if idx < N_PHASE1 else P2_GENS[idx - N_PHASE1]
    return fn(g, n)


# ---------------- descriptors ----------------
def fit_pca(seed=0, k=8):
    tasks = build_bench(seed)
    x = torch.cat([t.train_x for t in tasks], 0)
    mu = x.mean(0)
    xc = x - mu
    cov = xc.t() @ xc / xc.shape[0]
    vals, vecs = torch.linalg.eigh(cov)
    basis = vecs[:, torch.argsort(vals, descending=True)[:k]]
    return mu, basis


def rich_descriptor(x, pca_mu, pca_basis):
    mu = x.mean(0)
    sd = x.std(0) if x.shape[0] > 1 else torch.zeros(D_IN)
    ma = x.abs().mean(0)
    hist = torch.histc(x.flatten(), bins=16, min=-2.5, max=2.5) / x.numel()
    tok = torch.bincount(x.argmax(1), minlength=16).float() / x.shape[0]
    norm = x.norm(dim=1).mean().view(1)
    proj = (x - pca_mu) @ pca_basis
    return torch.cat([mu, sd, ma, hist, tok, norm, proj.mean(0), proj.std(0)])


def basic_descriptor(x):
    """The v2 descriptor (52 values), kept as the reference arm."""
    mu = x.mean(0)
    sd = x.std(0) if x.shape[0] > 1 else torch.zeros(D_IN)
    ma = x.abs().mean(0)
    extra = torch.tensor([float(x.norm(dim=1).mean()), float(x.min()),
                          float(x.max()), float((x.abs() > 0.3).float().mean())])
    return torch.cat([mu, sd, ma, extra])


def make_dataset(draws, n, seed, kind, pca, base):
    xs, ys = [], []
    for d in range(draws):
        for t in range(N_TASKS):
            x, _ = regenerate(t, base + seed * 10_000 + d * 100 + t, n)
            xs.append(rich_descriptor(x, pca[0], pca[1]) if kind == "rich"
                      else basic_descriptor(x))
            ys.append(t)
    return torch.stack(xs), torch.tensor(ys)


def standardize(train_d, test_d):
    mu = train_d.mean(0)
    sd = train_d.std(0).clamp(min=1e-6)
    return (train_d - mu) / sd, (test_d - mu) / sd


# ---------------- R0 / R1: MLP on descriptors ----------------
class DescRouter(torch.nn.Module):
    def __init__(self, d_in, n_tasks=N_TASKS, hidden=64):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(d_in, hidden), torch.nn.ReLU(),
            torch.nn.Linear(hidden, n_tasks))

    def forward(self, d):
        return self.net(d)


def train_mlp(train_d, train_y, seed=0, steps=600, hidden=64):
    torch.manual_seed(seed)
    net = DescRouter(train_d.shape[1], N_TASKS, hidden)
    opt = torch.optim.Adam(net.parameters(), lr=3e-3)
    n = train_d.shape[0]
    for _ in range(steps):
        perm = torch.randperm(n)
        for s in range(0, n, 128):
            b = perm[s:s + 128]
            loss = F.cross_entropy(net(train_d[b]), train_y[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net


def eval_mlp(net, d, y):
    with torch.no_grad():
        pred = net(d).argmax(1)
    return float((pred == y).float().mean()), pred


# ---------------- R2: few labelled examples ----------------
def class_means(x, y, n_classes):
    out = torch.full((n_classes, D_IN), float("nan"))
    for c in range(n_classes):
        m = y == c
        if bool(m.any()):
            out[c] = x[m].mean(0)
    return out


def build_task_prototypes(seed=0):
    tasks = build_bench(seed)
    protos = {t.idx: class_means(t.train_x, t.train_y, t.n_classes) for t in tasks}
    return protos


def few_shot_predict(protos, x, y):
    """Nearest class-mean signature to the stored per-task class means."""
    q = {c: x[y == c].mean(0) for c in torch.unique(y).tolist()}
    best, best_d = -1, float("inf")
    for cand, p in protos.items():
        ds = [float((mu - p[c]).norm()) for c, mu in q.items()
              if c < p.shape[0] and bool(torch.isfinite(p[c]).all())]
        if not ds:
            continue
        d = sum(ds) / len(ds)
        if d < best_d:
            best, best_d = cand, d
    return best


# ---------------- R3: contrastive encoder + 1-NN ----------------
class Encoder(torch.nn.Module):
    def __init__(self, d_in, hidden=64, out=16):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(d_in, hidden), torch.nn.ReLU(),
            torch.nn.Linear(hidden, out))

    def forward(self, d):
        return F.normalize(self.net(d), dim=1)


def train_contrastive(train_d, train_y, seed=0, steps=600, temp=0.07):
    torch.manual_seed(seed)
    enc = Encoder(train_d.shape[1])
    opt = torch.optim.Adam(enc.parameters(), lr=3e-3)
    n = train_d.shape[0]
    for _ in range(steps):
        perm = torch.randperm(n)
        for s in range(0, n, 128):
            b = perm[s:s + 128]
            z = enc(train_d[b])
            sim = z @ z.t() / temp
            sim.fill_diagonal_(float("-inf"))
            same = (train_y[b][:, None] == train_y[b][None, :]).float()
            same.fill_diagonal_(0)
            logp = F.log_softmax(sim, dim=1)
            denom = same.sum(1).clamp(min=1)
            loss = -(logp * same).sum(1) / denom
            opt.zero_grad()
            loss.mean().backward()
            opt.step()
    return enc


def eval_knn(enc, train_d, train_y, test_d, test_y):
    with torch.no_grad():
        zt = enc(train_d)
        ze = enc(test_d)
    pred = train_y[(ze @ zt.t()).argmax(1)]
    return float((pred == test_y).float().mean()), pred


# ---------------- timing ----------------
def time_descriptor(kind, n, pca, repeats=20):
    x, _ = regenerate(10, 777, n)
    t0 = time.perf_counter()
    for _ in range(repeats):
        if kind == "rich":
            rich_descriptor(x, pca[0], pca[1])
        else:
            basic_descriptor(x)
    return (time.perf_counter() - t0) / repeats * 1000
