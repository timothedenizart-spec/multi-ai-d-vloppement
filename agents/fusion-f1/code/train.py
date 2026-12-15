"""Training utilities: SGD-Nesterov + cosine, replay buffer, growth trigger, phase 2, router."""
import json, math, os, time
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = os.path.join(HERE, "runs")


def cosine_lr(step, total, lr0, lr_min=0.02):
    return lr_min + 0.5 * (lr0 - lr_min) * (1 + math.cos(math.pi * step / max(1, total)))


def make_opt(model, lr):
    return torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, nesterov=True)


def train_steps(model, opt, step_fn, n_steps, lr0, mask_group=None, only_new=False,
                clip=1.0, log=None, freeze_emb=False):
    """step_fn(i) -> (x, y) tensors. Returns seconds per step and mean loss."""
    t0 = time.time()
    losses = []
    labels_backup = None
    if only_new:
        labels_backup = model.labels.clone()
        model.labels[:] = 1                      # everything looks old -> masked out
        model.labels[labels_backup != 0] = 0     # new units are the only updatable ones
    model.train()
    for i in range(n_steps):
        for g in opt.param_groups:
            g["lr"] = cosine_lr(i, n_steps, lr0)
        x, y = step_fn(i)
        logits, _ = model(x)
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1),
                               ignore_index=-100)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if mask_group is not None:
            model.mask_grads(mask_group)
        if freeze_emb and model.emb.weight.grad is not None:
            model.emb.weight.grad.zero_()
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        opt.step()
        losses.append(loss.item())
    if only_new:
        model.labels[:] = labels_backup
    dt = time.time() - t0
    out = {"sec_per_step": dt / n_steps, "loss_first": float(np.mean(losses[:20])),
           "loss_last": float(np.mean(losses[-20:])), "steps": n_steps, "sec": dt}
    if log:
        print(json.dumps(out))
    return out


class Replay:
    """48 windows of 129 tokens per task seen. 10% of each step's batch comes from here."""
    def __init__(self, n_windows=48, win=129, frac=0.10):
        self.n, self.win, self.frac = n_windows, win, frac
        self.store = []          # list of (task_id, np.array [win])
        self.bytes = 0

    def add_task(self, task_id, ids, rng):
        ids = np.asarray(ids)
        if len(ids) <= self.win + 1:
            return
        starts = rng.integers(0, len(ids) - self.win - 1, size=self.n)
        for s in starts:
            w = ids[s:s + self.win + 1]
            self.store.append((task_id, w))
            self.bytes += w.nbytes

    def sample(self, bs, rng, T=None, pad=-100):
        """Windows are stored at 129 tokens; a step takes a slice of the step's own length."""
        if not self.store:
            return None
        mins = max(1, int(round(bs * self.frac)))
        take = rng.integers(0, len(self.store), size=mins)
        xs, ys = [], []
        for i in take:
            w = self.store[i][1]
            if T is not None and 0 < T < len(w) - 1:
                off = int(rng.integers(0, len(w) - T - 1))
                seg = w[off:off + T + 1]
            else:
                seg = w
            xs.append(seg[:-1])
            ys.append(seg[1:])
        return np.stack(xs), np.stack(ys)

    def task_bytes(self, task_id):
        return sum(w.nbytes for t, w in self.store if t == task_id)


def mix_batch(x, y, rep, rng, pad=-100):
    if rep is None:
        return x, y
    xs, ys = x, y
    if rep is not None:
        xs = np.concatenate([xs, rep[0]], 0)
        ys = np.concatenate([ys, rep[1]], 0)
    return xs, ys


@torch.no_grad()
def score_task(model, suite, name, n=300, seed=1234, seq_len=None):
    model.eval()
    rng = np.random.default_rng(seed)
    X, Y = suite.batch(name, n, rng)
    correct = tot = 0
    for i in range(0, n, 100):
        x = torch.as_tensor(X[i:i + 100], dtype=torch.long)
        y = torch.as_tensor(Y[i:i + 100], dtype=torch.long)
        logits, _ = model(x)
        pred = logits.argmax(-1)
        m = y != -100
        correct += int(((pred == y) & m).sum())
        tot += int(m.sum())
    return correct / max(1, tot)


@torch.no_grad()
def lm_eval(model, data, split, n_windows=40, seq_len=128, seed=7):
    rng = np.random.default_rng(seed)
    ids = data[split]
    starts = rng.integers(0, len(ids) - seq_len - 2, size=n_windows)
    X = np.stack([ids[s:s + seq_len] for s in starts])
    Y = np.stack([ids[s + 1:s + seq_len + 1] for s in starts])
    model.eval()
    nll, chars, top1, tot = 0.0, 0, 0, 0
    for i in range(0, n_windows, 20):
        x = torch.as_tensor(X[i:i + 20], dtype=torch.long)
        y = torch.as_tensor(Y[i:i + 20], dtype=torch.long)
        logits, _ = model(x)
        l = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1),
                            reduction="sum")
        nll += float(l)
        top1 += int((logits.argmax(-1) == y).sum())
        tot += y.numel()
        ch = data["chars"][y.numpy()]
        chars += int(ch.sum())
    return {"bpc": nll / chars / math.log(2), "top1": top1 / tot, "chars": chars}


@torch.no_grad()
def position_top1(model, data, split, seq_len=128, n_windows=40, seed=11):
    rng = np.random.default_rng(seed)
    ids = data[split]
    starts = rng.integers(0, len(ids) - seq_len - 2, size=n_windows)
    X = np.stack([ids[s:s + seq_len] for s in starts])
    Y = np.stack([ids[s + 1:s + seq_len + 1] for s in starts])
    out = []
    for p in range(4):
        x = torch.as_tensor(X[:, p:p + 100], dtype=torch.long)
        y = torch.as_tensor(Y[:, p:p + 100], dtype=torch.long)
        logits, _ = model(x)
        out.append(float((logits.argmax(-1) == y).float().mean()))
    return out


def save_run(name, obj):
    os.makedirs(RUNS, exist_ok=True)
    p = os.path.join(RUNS, name + ".json")
    with open(p, "w") as fh:
        json.dump(obj, fh, indent=1)
    return p
