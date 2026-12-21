"""Lightweight prototype of Timothee's recognition layer and router.

Design implemented (measured, not claimed):
- One hidden layer of H neurons. Neurons get a symbol (task mark) when they
  serve a task, and a digit.
- Recognition key = symbol + digit. Two digit rules are compared:
  * "session": digit = number of neurons modified in the training session
    (shared by every neuron of the session);
  * "cumulative": digit = total number of neuron modifications since the start
    (monotonic, never resets);
  * "neuron": digit = per-neuron modification count.
- The recognition layer is a linear key head trained on hidden activations
  with the key as target.
- Router: per-task score from task-marked neurons (weight 1) plus 25 % nearest
  unmarked neighbours (weight 0.25); all other neurons are blocked.
- Neighbour probability adjustment: a 50-neuron window (here fraction of H)
  around the first neuron updates per-task routing weights after each query.
"""
import math
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

from bench import D_IN, N_OUT, N_TASKS


def rss_mb():
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return float(line.split()[1]) / 1024.0
    except OSError:
        pass
    return 0.0


class ReconNet(torch.nn.Module):
    def __init__(self, h=64, d_in=D_IN, n_out=N_OUT, seed=0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        torch.manual_seed(seed)
        self.h, self.d_in, self.n_out = h, d_in, n_out
        self.W_in = torch.nn.Parameter(torch.randn(h, d_in, generator=g) / math.sqrt(d_in))
        self.b_in = torch.nn.Parameter(torch.zeros(h))
        self.W_out = torch.nn.Parameter(torch.randn(n_out, h, generator=g) * 0.05)
        self.b_out = torch.nn.Parameter(torch.zeros(n_out))
        self.register_buffer("pos", torch.rand(h, 2, generator=g) * 2 - 1)
        self.symbol = [None] * h      # task mark, e.g. "T1"
        self.n_mods = [0] * h         # per-neuron modification count
        self.session_digit = [0] * h  # digit set at the end of the marking session
        self.cum_digit = [0] * h      # total_mods at marking time
        self.total_mods = 0           # cumulative neuron modifications
        self.mask = torch.ones(h, dtype=torch.bool)
        self.frozen_cols = torch.zeros(n_out, dtype=torch.bool)
        self._saved = None

    # ---------- helpers ----------
    def free_ids(self):
        return [i for i in range(self.h) if self.symbol[i] is None]

    def marked_ids(self, task_idx):
        sym = f"T{task_idx + 1}"
        return [i for i in range(self.h) if self.symbol[i] == sym]

    def key(self, i, mode="session"):
        sym = self.symbol[i]
        if sym is None:
            return None
        if mode == "session":
            return f"{sym}-{self.session_digit[i]}"
        if mode == "cumulative":
            return f"{sym}-{self.cum_digit[i]}"
        if mode == "neuron":
            return f"{sym}-{self.n_mods[i]}"
        raise ValueError(mode)

    def keys_snapshot(self, mode="session"):
        return {i: self.key(i, mode) for i in range(self.h) if self.symbol[i] is not None}

    # ---------- freezing ----------
    def set_freeze(self, mask, frozen_cols=None):
        self.mask = mask.bool().clone()
        if frozen_cols is not None:
            self.frozen_cols = frozen_cols.bool().clone()
        self._saved = (self.W_in.detach().clone(), self.b_in.detach().clone(),
                       self.W_out.detach().clone(), self.b_out.detach().clone())

    def post_backward(self):
        with torch.no_grad():
            self.W_in.grad[~self.mask] = 0
            self.b_in.grad[~self.mask] = 0
            self.W_out.grad[:, ~self.mask] = 0
            self.W_out.grad[self.frozen_cols, :] = 0
            self.b_out.grad[self.frozen_cols] = 0

    def post_step(self):
        with torch.no_grad():
            wi, bi, wo, bo = self._saved
            self.W_in[~self.mask] = wi[~self.mask]
            self.b_in[~self.mask] = bi[~self.mask]
            self.W_out[:, ~self.mask] = wo[:, ~self.mask]
            self.W_out[self.frozen_cols, :] = wo[self.frozen_cols, :]
            self.b_out[self.frozen_cols] = bo[self.frozen_cols]

    def hidden(self, x):
        return F.relu(x @ self.W_in.T + self.b_in)

    def forward_out(self, x, cols=None):
        h = self.hidden(x)
        out = h @ self.W_out.T + self.b_out
        return out if cols is None else out[:, cols]

    # ---------- first-neuron selection ----------
    def select_workspace(self, task, rule, workspace, gen):
        free = self.free_ids()
        w = min(workspace, len(free))
        if w == 0:
            return []
        if rule == "id":
            return free[:w]
        if rule == "random":
            perm = torch.randperm(len(free), generator=gen).tolist()
            return [free[j] for j in perm[:w]]
        if rule == "align_mean":
            xbar = task.train_x.mean(0)
            win = self.W_in.detach()
            cos = (win @ xbar) / (win.norm(dim=1) * xbar.norm() + 1e-8)
            idx = torch.tensor(free)
            order = torch.argsort(cos[idx].abs(), descending=True).tolist()
            return [free[j] for j in order[:w]]
        if rule == "align_act":
            with torch.no_grad():
                act = self.hidden(task.train_x).mean(0)
            idx = torch.tensor(free)
            order = torch.argsort(act[idx], descending=True).tolist()
            return [free[j] for j in order[:w]]
        raise ValueError(rule)

    def neighbours(self, anchor, k, exclude):
        if k <= 0 or not anchor:
            return []
        excl = set(anchor) | set(exclude)
        cand = [i for i in range(self.h) if i not in excl]
        if not cand:
            return []
        d = torch.cdist(self.pos[torch.tensor(anchor)],
                        self.pos[torch.tensor(cand)]).min(0).values
        order = torch.argsort(d).tolist()
        return [cand[j] for j in order[:min(k, len(cand))]]

    # ---------- training one task ----------
    def train_task(self, task, rule="id", workspace=8, halo_frac=0.25,
                   steps=150, lr=3e-3, batch=64, seed=0):
        gen = torch.Generator().manual_seed(seed * 1000 + task.idx + 7)
        ws = self.select_workspace(task, rule, workspace, gen)
        halo = self.neighbours(ws, int(round(halo_frac * workspace)), exclude=[])
        active = sorted(set(ws) | set(halo))
        mask = torch.zeros(self.h, dtype=torch.bool)
        mask[torch.tensor(active)] = True
        self.set_freeze(mask, self.frozen_cols)
        opt = torch.optim.Adam(self.parameters(), lr=lr)
        modified = set()
        for _ in range(steps):
            i = torch.randint(0, task.train_x.shape[0], (batch,), generator=gen)
            xb, yb = task.train_x[i], task.train_y[i]
            out = self.forward_out(xb, task.slice)
            loss = F.cross_entropy(out, yb)
            opt.zero_grad()
            loss.backward()
            self.post_backward()
            before = (self.W_in.detach()[active].clone(),
                      self.W_out.detach()[:, active].clone())
            opt.step()
            self.post_step()
            after = (self.W_in.detach()[active], self.W_out.detach()[:, active])
            for j, nid in enumerate(active):
                if (not torch.equal(before[0][j], after[0][j])
                        or not torch.equal(before[1][:, j], after[1][:, j])):
                    self.n_mods[nid] += 1
                    self.total_mods += 1
                    modified.add(nid)
        # mark the workspace neurons with the task symbol
        for nid in ws:
            if self.symbol[nid] is None:
                self.symbol[nid] = task.symbol
                self.cum_digit[nid] = self.total_mods
        # session digit = number of neurons modified in this session
        n_mod_session = len(modified)
        self._last_session_modified = n_mod_session
        self._last_session_active = active
        self.last_modified = modified
        return n_mod_session

    def stamp_session_digit(self, mode="session"):
        """Write the session digit into the marked neurons of the last session."""
        for nid in self._last_session_active:
            if self.symbol[nid] is None:
                continue
            if mode == "session":
                self.session_digit[nid] = self._last_session_modified
            elif mode == "cumulative":
                self.session_digit[nid] = self.total_mods
                self.cum_digit[nid] = self.total_mods
            elif mode == "neuron":
                self.session_digit[nid] = self.n_mods[nid]
            else:
                raise ValueError(mode)

    def train_output_head(self, task, steps=150, lr=3e-3, batch=64, seed=0):
        """Train the task's output rows on its marked neurons + neighbours."""
        gen = torch.Generator().manual_seed(seed * 1000 + task.idx + 31)
        marked = self.marked_ids(task.idx)
        other = [i for i in range(self.h)
                 if self.symbol[i] is not None and i not in marked]
        nbr = self.neighbours(marked, int(round(0.25 * len(marked))), exclude=other)
        active = sorted(set(marked) | set(nbr))
        if not active:
            return 0
        mask = torch.zeros(self.h, dtype=torch.bool)
        mask[torch.tensor(active)] = True
        cols = torch.zeros(self.n_out, dtype=torch.bool)
        cols[task.slice] = True
        self.set_freeze(mask, cols)
        opt = torch.optim.Adam(self.parameters(), lr=lr)
        for _ in range(steps):
            i = torch.randint(0, task.train_x.shape[0], (batch,), generator=gen)
            out = self.forward_out(task.train_x[i], task.slice)
            loss = F.cross_entropy(out, task.train_y[i])
            opt.zero_grad()
            loss.backward()
            self.post_backward()
            opt.step()
            self.post_step()
        return len(active)

    def finetune_marked(self, task, steps=150, lr=3e-3, batch=64, seed=0):
        """Modify an already marked task in a new session (new key must keep its symbol)."""
        gen = torch.Generator().manual_seed(seed * 1000 + task.idx + 91)
        marked = self.marked_ids(task.idx)
        other = [i for i in range(self.h)
                 if self.symbol[i] is not None and i not in marked]
        nbr = self.neighbours(marked, int(round(0.25 * len(marked))), exclude=other)
        active = sorted(set(marked) | set(nbr))
        mask = torch.zeros(self.h, dtype=torch.bool)
        mask[torch.tensor(active)] = True
        self.set_freeze(mask, self.frozen_cols)
        opt = torch.optim.Adam(self.parameters(), lr=lr)
        modified = set()
        for _ in range(steps):
            i = torch.randint(0, task.train_x.shape[0], (batch,), generator=gen)
            out = self.forward_out(task.train_x[i], task.slice)
            loss = F.cross_entropy(out, task.train_y[i])
            opt.zero_grad()
            loss.backward()
            self.post_backward()
            before = (self.W_in.detach()[active].clone(),
                      self.W_out.detach()[:, active].clone())
            opt.step()
            self.post_step()
            after = (self.W_in.detach()[active], self.W_out.detach()[:, active])
            for j, nid in enumerate(active):
                if (not torch.equal(before[0][j], after[0][j])
                        or not torch.equal(before[1][:, j], after[1][:, j])):
                    self.n_mods[nid] += 1
                    self.total_mods += 1
                    modified.add(nid)
        self._last_session_modified = len(modified)
        self._last_session_active = active
        return len(modified)

    # ---------- evaluation ----------
    def task_group(self, task_idx, frac=0.25):
        marked = self.marked_ids(task_idx)
        others = [i for i in range(self.h) if self.symbol[i] is not None and i not in marked]
        nbr = self.neighbours(marked, int(round(frac * len(marked))), exclude=others)
        weights = {i: 1.0 for i in marked}
        for i in nbr:
            weights[i] = frac
        return weights

    def task_accuracy(self, task, split="test"):
        x, y = (task.train_x, task.train_y) if split == "train" else (task.test_x, task.test_y)
        w = self.task_group(task.idx)
        if not w:
            return 0.0
        idx = torch.tensor(sorted(w))
        wt = torch.tensor([w[i] for i in idx.tolist()])
        with torch.no_grad():
            h = self.hidden(x)[:, idx] * wt
            logits = h @ self.W_out[task.slice][:, idx].T + self.b_out[task.slice]
            pred = logits.argmax(1)
        return float((pred == y).float().mean())

    def router_scores(self, x, frac=0.25, scale=3.0):
        """Per-task routing activation scores (marked neurons + 25 % neighbours)."""
        with torch.no_grad():
            h = self.hidden(x)
            scores = torch.zeros(x.shape[0], N_TASKS)
            for k in range(N_TASKS):
                w = self.task_group(k, frac)
                if not w:
                    continue
                idx = torch.tensor(sorted(w))
                wt = torch.tensor([w[i] for i in idx.tolist()])
                scores[:, k] = (h[:, idx] * wt).sum(1)
            return scores * scale


# ---------- recognition key head ----------
class KeyHead(torch.nn.Module):
    def __init__(self, n_keys, h=64, seed=0):
        super().__init__()
        torch.manual_seed(seed)
        self.lin = torch.nn.Linear(h, n_keys)

    def forward(self, h):
        return self.lin(h)


def train_key_head(model, samples, key_labels, n_keys, seed=0, steps=300, lr=1e-2):
    """samples: list of (x, ) tensors; key_labels: matching key index."""
    torch.manual_seed(seed)
    head = KeyHead(n_keys, model.h, seed)
    xs, ys = [], []
    with torch.no_grad():
        for x, yk in zip(samples, key_labels):
            xs.append(model.hidden(x))
            ys.append(torch.full((x.shape[0],), yk, dtype=torch.long))
    X = torch.cat(xs, 0)
    Y = torch.cat(ys, 0)
    opt = torch.optim.Adam(head.parameters(), lr=lr)
    gen = torch.Generator().manual_seed(seed + 5)
    for _ in range(steps):
        idx = torch.randint(0, X.shape[0], (128,), generator=gen)
        loss = F.cross_entropy(head(X[idx]), Y[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
    return head


def tag_purity(model, tasks):
    """For each task, share of test inputs whose top activated marked neuron has the task symbol."""
    out = {}
    with torch.no_grad():
        for task in tasks:
            marked = [i for i in range(model.h) if model.symbol[i] is not None]
            h = model.hidden(task.test_x)
            top = h[:, marked].argmax(1)
            syms = [model.symbol[marked[j]] for j in top.tolist()]
            out[task.symbol] = sum(s == task.symbol for s in syms) / len(syms)
    return out
