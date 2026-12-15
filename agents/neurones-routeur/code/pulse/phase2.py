"""Two-phase training with a selection of existing neurons in phase 2."""
import time
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from . import router as router_mod
from .bench2 import N_OUT2, N_PHASE1, build_bench
from .model import PulseNet
from .tasks import D_IN

MAIN = dict(h_init=16, h_max=224, grow_k=8, steps=150, lr=3e-3, batch=64,
            threshold=0.90, probe=30, calib=128, curve_every=25, attempts=6,
            workspace=24)


@dataclass
class Arm2:
    name: str
    kind: str  # all | new | score | random | near
    pct: float = 0.0


ARMS2 = [
    Arm2("A_all", "all"),
    Arm2("B_new", "new"),
    Arm2("C_top10", "score", 0.10),
    Arm2("D_top25", "score", 0.25),
    Arm2("E_rand25", "random", 0.25),
    Arm2("F_near25", "near", 0.25),
]


class SparseAdam:
    """Adam that touches only the selected neurons (and unfrozen output rows)."""

    def __init__(self, model, idx, frozen_cols, lr=3e-3, b1=0.9, b2=0.999, eps=1e-8):
        self.model = model
        self.idx = torch.as_tensor(idx, dtype=torch.long)
        self.lr, self.b1, self.b2, self.eps = lr, b1, b2, eps
        k = len(self.idx)
        n = model.n_out
        self.m = [torch.zeros(k, model.d_in), torch.zeros(k),
                  torch.zeros(n, k), torch.zeros(n)]
        self.v = [torch.zeros_like(self.m[0]), torch.zeros_like(self.m[1]),
                  torch.zeros_like(self.m[2]), torch.zeros_like(self.m[3])]
        self.out_mask = (~frozen_cols).float().view(-1, 1)
        self.out_mask1 = (~frozen_cols).float()
        self.t = 0

    def step(self):
        m = self.model
        self.t += 1
        bc1 = 1 - self.b1 ** self.t
        bc2 = 1 - self.b2 ** self.t
        g = [m.W_in.grad[self.idx], m.b_in.grad[self.idx],
             m.W_out.grad[:, self.idx], m.b_out.grad]
        g[2] = g[2] * self.out_mask
        g[3] = g[3] * self.out_mask1
        masks = [None, None, self.out_mask, self.out_mask1]
        with torch.no_grad():
            for i in range(4):
                self.m[i].mul_(self.b1).add_(g[i], alpha=1 - self.b1)
                self.v[i].mul_(self.b2).addcmul_(g[i], g[i], value=1 - self.b2)
                upd = self.lr * (self.m[i] / bc1) / ((self.v[i] / bc2).sqrt() + self.eps)
                if masks[i] is not None:
                    upd = upd * masks[i]
                if i == 0:
                    m.W_in[self.idx] -= upd
                elif i == 1:
                    m.b_in[self.idx] -= upd
                elif i == 2:
                    m.W_out[:, self.idx] -= upd
                else:
                    m.b_out -= upd


def _rss_mb():
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return float(line.split()[1]) / 1024.0
    except OSError:
        pass
    return 0.0


def _batch(task, split, bs, g):
    x, y = (task.train_x, task.train_y) if split == "train" else (task.test_x, task.test_y)
    i = torch.randint(0, x.shape[0], (bs,), generator=g)
    return x[i], y[i]


def acc(model, task, idx, split="test", comm=True):
    x, y = (task.train_x, task.train_y) if split == "train" else (task.test_x, task.test_y)
    with torch.no_grad():
        out = model.forward_subset(x, idx, comm=comm, sample=False)
    return float((out[:, task.slice].argmax(1) == y).float().mean())


def _train(model, task, idx, frozen_cols, steps, gen, comm=True,
           curve=None, step0=0):
    mask = torch.zeros(model.n_neurons(), dtype=torch.bool)
    mask[torch.as_tensor(idx, dtype=torch.long)] = True
    model.set_freeze(mask, frozen_cols)
    opt = SparseAdam(model, idx, frozen_cols, lr=MAIN["lr"])
    spent = 0.0
    for s in range(steps):
        xb, yb = _batch(task, "train", MAIN["batch"], gen)
        t0 = time.perf_counter()
        out = model.forward_subset(xb, idx, comm=comm)
        loss = F.cross_entropy(out[:, task.slice], yb)
        model.zero_grad()
        loss.backward()
        opt.step()
        spent += time.perf_counter() - t0
        if curve is not None and (s + 1) % MAIN["curve_every"] == 0:
            curve.append((step0 + s + 1, acc(model, task, idx, "test", comm)))
    return spent


def phase1(model, tasks, gen, verbose=False):
    """The v1 winning config: growth on failure, hard tags, halo 0."""
    frozen_cols = torch.zeros(N_OUT2, dtype=torch.bool)
    rows = []
    for task in tasks:
        attempts, grown = 0, 0
        while True:
            if attempts > 0:
                if model.n_neurons() + MAIN["grow_k"] > MAIN["h_max"]:
                    break
                model.grow(MAIN["grow_k"], gen)
                grown += MAIN["grow_k"]
            mask = model.active_mask(task.idx, 0.0, MAIN["workspace"])
            idx = torch.nonzero(mask).flatten()
            _train(model, task, idx, frozen_cols, MAIN["steps"], gen)
            attempts += 1
            train_acc = acc(model, task, idx, "train")
            if train_acc >= MAIN["threshold"] or attempts >= MAIN["attempts"]:
                break
        with torch.no_grad():
            h = model.hidden(task.train_x, model.mask)
        model.tag_task(task.idx, h.mean(0), 8)
        eval_idx = torch.nonzero(model.active_mask(task.idx, 0.0, 0)).flatten()
        model.sets[task.idx] = sorted(int(i) for i in eval_idx)
        test_acc = acc(model, task, eval_idx, "test")
        with torch.no_grad():
            hb = (model.hidden(task.train_x, model.mask) > 0).float()
            model.update_positions((hb.T @ hb) / hb.shape[0])
        frozen_cols[task.slice] = True
        rows.append(dict(phase=1, task=task.idx + 1, name=task.name, train_acc=train_acc,
                         test_acc=test_acc, steps=MAIN["steps"] * attempts,
                         attempts=attempts, grown=grown, neurons=model.n_neurons(),
                         trainable=len(idx), frac_neurons=len(idx) / model.n_neurons()))
        if verbose:
            print(f"  P1 T{task.idx+1} {task.name:8s} acc={test_acc:.3f} H={model.n_neurons()}")
    return rows, frozen_cols


def utility_scores(model, task, gen):
    """score_i = mean|dL/dz_i| * mean(h_i) on a fixed calibration batch."""
    x, y = _batch(task, "train", MAIN["calib"], gen)
    model.zero_grad()
    z = x @ model.W_in.T + model.b_in
    z.retain_grad()
    h = F.relu(z)
    out = h @ model.W_out.T + model.b_out
    loss = F.cross_entropy(out[:, task.slice], y)
    loss.backward()
    gz = z.grad.abs().mean(0)
    act = h.detach().mean(0)
    model.zero_grad()
    return (gz * act).detach()


def select_ids(model, scores, new_ids, arm, gen):
    h = model.n_neurons()
    new = {int(i) for i in new_ids}
    existing = [i for i in range(h) if i not in new]
    if arm.kind == "all":
        return list(range(h))
    if arm.kind == "new":
        return sorted(new)
    k = int(round(arm.pct * len(existing)))
    if k <= 0:
        return sorted(new)
    if arm.kind == "score":
        sel = sorted(existing, key=lambda i: (-float(scores[i]), i))[:k]
    elif arm.kind == "random":
        perm = torch.randperm(len(existing), generator=gen)[:k]
        sel = [existing[j] for j in perm.tolist()]
    elif arm.kind == "near":
        d = torch.cdist(model.pos[new_ids], model.pos).min(0).values
        blocked = torch.zeros(h, dtype=torch.bool)
        blocked[torch.as_tensor(sorted(new))] = True
        d = d.masked_fill(blocked, float("inf"))
        sel = torch.topk(d, k, largest=False).indices.tolist()
    else:
        raise ValueError(arm.kind)
    return sorted(new | set(sel))


def phase2_task(model, task, arm, frozen_cols, gen, core_k=8):
    grown = 0
    new_ids = []
    if model.n_neurons() + MAIN["grow_k"] <= MAIN["h_max"]:
        new_ids += model.grow(MAIN["grow_k"], gen)
        grown += MAIN["grow_k"]

    probe = _train(model, task, new_ids, frozen_cols, MAIN["probe"], gen)
    scores = utility_scores(model, task, gen)
    idx = select_ids(model, scores, new_ids, arm, gen)

    curve, spent, attempts = [], 0.0, 0
    while True:
        spent += _train(model, task, idx, frozen_cols, MAIN["steps"], gen,
                        curve=curve, step0=attempts * MAIN["steps"])
        attempts += 1
        train_acc = acc(model, task, idx, "train")
        if train_acc >= MAIN["threshold"] or attempts >= MAIN["attempts"]:
            break
        if model.n_neurons() + MAIN["grow_k"] > MAIN["h_max"]:
            break
        more = model.grow(MAIN["grow_k"], gen)
        new_ids += more
        grown += MAIN["grow_k"]
        idx = sorted(set(idx) | set(more))

    model.set_freeze(model.mask, frozen_cols)  # last mask is the one just trained
    with torch.no_grad():
        h = model.hidden(task.train_x, model.mask)
    model.tag_task(task.idx, h.mean(0), core_k)
    model.sets[task.idx] = sorted({int(i) for i in idx})
    test_acc = acc(model, task, idx, "test")
    total_steps = attempts * MAIN["steps"]
    curve.append((total_steps, test_acc))
    with torch.no_grad():
        hb = (model.hidden(task.train_x, model.mask) > 0).float()
        model.update_positions((hb.T @ hb) / hb.shape[0])
    frozen_cols[task.slice] = True

    n = model.n_neurons()
    total_params = 16 * n + n + N_OUT2 * n + N_OUT2
    train_params = D_IN * len(idx) + len(idx) + N_OUT2 * len(idx) + N_OUT2
    return dict(phase=2, task=task.idx + 1, name=task.name, train_acc=train_acc,
                test_acc=test_acc, steps=total_steps, attempts=attempts, grown=grown,
                neurons=n, trainable=len(idx), frac_neurons=len(idx) / n,
                frac_params=train_params / total_params,
                sec_per_step=spent / total_steps, curve=curve,
                probe_sec=probe)


def run_arm2(arm, seed=0, verbose=False):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed * 1000 + 7)
    tasks = build_bench(seed)
    model = PulseNet(n_out=N_OUT2, h=MAIN["h_init"], seed=seed)
    t_start = time.perf_counter()

    rows1, frozen_cols = phase1(model, tasks[:N_PHASE1], gen, verbose)
    rows2, curves = [], {}
    for task in tasks[N_PHASE1:]:
        r = phase2_task(model, task, arm, frozen_cols, gen)
        curves[task.idx + 1] = r.pop("curve")
        rows2.append(r)
        if verbose:
            print(f"  P2 {arm.name} T{task.idx+1} {task.name:9s} acc={r['test_acc']:.3f} "
                  f"tr={r['trainable']}/{r['neurons']} ms/pas={r['sec_per_step']*1000:.2f}")

    retention = []
    for task in tasks:
        idx = model.sets[task.idx]
        retention.append(dict(task=task.idx + 1, name=task.name, phase=1 if task.idx < N_PHASE1 else 2,
                              acc=acc(model, task, idx, "test")))

    net = router_mod.train_router(tasks, seed=seed)
    r_acc, pred, ytrue = router_mod.eval_router(net, tasks, seed=seed)
    pair_acc = {}
    from .bench2 import AMBIGUOUS_PAIRS
    for k in range(len(tasks)):
        m = ytrue == k
        pair_acc[f"T{k+1}"] = float((pred[m] == ytrue[m]).float().mean())
    for a, b in AMBIGUOUS_PAIRS:
        m = (ytrue == a) | (ytrue == b)
        pair_acc[f"T{a+1}_T{b+1}"] = float((pred[m] == ytrue[m]).float().mean())

    total_params = sum(p.numel() for p in model.parameters())
    return dict(run_id=f"{arm.name}_s{seed}", arm=arm.name, seed=seed, arm_cfg=arm,
                tasks=tasks, model=model, rows1=rows1, rows2=rows2,
                retention=retention, curves=curves, router_acc=r_acc,
                pair_acc=pair_acc, params=total_params,
                wall=time.perf_counter() - t_start, rss=_rss_mb(),
                h_final=model.n_neurons())
