"""A single hidden layer whose neurons grow, carry tags, live in 2D and communicate."""
import math

import torch
import torch.nn.functional as F


class PulseNet(torch.nn.Module):
    def __init__(self, d_in=16, n_out=22, h=16, seed=0,
                 gamma=0.5, comm_scale=0.2, sigma=0.7):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.d_in, self.n_out = d_in, n_out
        self.gamma, self.comm_scale, self.sigma = gamma, comm_scale, sigma
        self.W_in = torch.nn.Parameter(torch.randn(h, d_in, generator=g) / math.sqrt(d_in))
        self.b_in = torch.nn.Parameter(torch.zeros(h))
        self.W_out = torch.nn.Parameter(torch.randn(n_out, h, generator=g) * 0.05)
        self.b_out = torch.nn.Parameter(torch.zeros(n_out))
        self.register_buffer("pos", torch.rand(h, 2, generator=g) * 2 - 1)
        self.register_buffer("Cw", self._lateral(h, g))
        self.tags = {}  # task idx -> list of (neuron id, label)
        self.core = {}  # task idx -> K neurons of highest mean activation
        self.sets = {}  # task idx -> neurons activated by the symbol at evaluation
        self.mask = torch.ones(h, dtype=torch.bool)
        self.frozen_cols = torch.zeros(n_out, dtype=torch.bool)
        self._saved = None

    # ---------- geometry / communication ----------
    def _lateral(self, h, g):
        w = (torch.rand(h, h, generator=g) - 0.5) * 2 * self.comm_scale
        w = (w + w.t()) / 2
        w.fill_diagonal_(0.0)
        return w

    def distances(self):
        return torch.cdist(self.pos, self.pos)

    def comm_prob(self):
        d = self.distances()
        p = torch.exp(-(d ** 2) / (self.sigma ** 2))
        p.fill_diagonal_(0.0)
        return p

    # ---------- growth ----------
    def n_neurons(self):
        return self.W_in.shape[0]

    def grow(self, k, gen=None):
        h = self.n_neurons()
        wi = torch.randn(k, self.d_in, generator=gen) / math.sqrt(self.d_in)
        wo = torch.randn(self.n_out, k, generator=gen) * 0.01
        with torch.no_grad():
            self.W_in = torch.nn.Parameter(torch.cat([self.W_in.detach(), wi], 0))
            self.b_in = torch.nn.Parameter(torch.cat([self.b_in.detach(), torch.zeros(k)], 0))
            self.W_out = torch.nn.Parameter(torch.cat([self.W_out.detach(), wo], 1))
            new_pos = torch.rand(k, 2, generator=gen) * 2 - 1
            self.pos = torch.cat([self.pos, new_pos], 0)
            cross = (torch.rand(h, k, generator=gen) - 0.5) * 2 * self.comm_scale
            full = torch.zeros(h + k, h + k)
            full[:h, :h] = self.Cw
            full[:h, h:] = cross
            full[h:, :h] = cross.t()
            self.Cw = full
        self.mask = torch.cat([self.mask, torch.ones(k, dtype=torch.bool)])
        self._saved = None
        return list(range(h, h + k))

    # ---------- masking ----------
    def tagged_ids(self, task_idx=None):
        if task_idx is None:
            return {i for v in self.tags.values() for i, _ in v}
        return {i for i, _ in self.tags.get(task_idx, [])}

    def active_mask(self, task_idx, halo_frac=0.25, workspace=24):
        """Active set = tags of the symbol + a small untagged workspace + halo."""
        h = self.n_neurons()
        used = torch.zeros(h, dtype=torch.bool)
        ids = sorted(self.tagged_ids())
        if ids:
            used[torch.tensor(ids)] = True
        free = ~used
        mask = torch.zeros(h, dtype=torch.bool)
        cur = sorted(self.tagged_ids(task_idx))
        if cur:
            mask[torch.tensor(cur)] = True
        nw = min(workspace, int(free.sum()))
        ws = torch.tensor([], dtype=torch.long)
        if nw > 0:
            if cur:
                score = torch.cdist(self.pos[cur], self.pos).min(0).values
                score = score.masked_fill(~free, float("inf"))
                ws = torch.topk(score, nw, largest=False).indices
            else:
                ws = torch.nonzero(free).flatten()[:nw]
            mask[ws] = True
        # halo is anchored on the task tags, or on its workspace before tagging
        anchor = cur if cur else ws.tolist()
        if halo_frac > 0 and len(anchor):
            free = ~mask
            k = min(int(round(halo_frac * h)), int(free.sum()))
            if k > 0:
                dmin = torch.cdist(self.pos[anchor], self.pos).min(0).values
                score = dmin.masked_fill(~free, float("inf"))
                idx = torch.topk(score, k, largest=False).indices
                mask[idx] = True
        return mask

    def set_freeze(self, mask, frozen_cols=None):
        self.mask = mask.bool().clone()
        if frozen_cols is not None:
            self.frozen_cols = frozen_cols.bool().clone()
        self._saved = (
            self.W_in.detach().clone(), self.b_in.detach().clone(),
            self.W_out.detach().clone(), self.b_out.detach().clone(),
        )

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

    # ---------- forward ----------
    def hidden(self, x, mask=None):
        if mask is None:
            mask = self.mask
        h = F.relu(x @ self.W_in.T + self.b_in) * mask
        return h

    def forward(self, x, mask=None, comm=True, sample=True):
        if mask is None:
            mask = self.mask
        mask = mask.bool()
        h = self.hidden(x, mask)
        if comm and self.gamma > 0:
            p = self.comm_prob()
            a = (torch.rand_like(p) < p).float() if sample else p
            a = a * (mask[:, None] & mask[None, :]).float()
            h = h + self.gamma * (h @ (a * self.Cw).T)
            h = h * mask
        return h @ self.W_out.T + self.b_out

    def forward_subset(self, x, idx, comm=True, sample=True):
        """Real sparse forward: only the listed neurons compute and receive gradients."""
        idx = torch.as_tensor(idx, dtype=torch.long)
        z = x @ self.W_in[idx].T + self.b_in[idx]
        h = F.relu(z)
        if comm and self.gamma > 0:
            pos = self.pos[idx]
            d = torch.cdist(pos, pos)
            p = torch.exp(-(d ** 2) / (self.sigma ** 2))
            p.fill_diagonal_(0.0)
            a = (torch.rand_like(p) < p).float() if sample else p
            cw = self.Cw[idx][:, idx]
            h = h + self.gamma * (h @ (a * cw).T)
        return h @ self.W_out[:, idx].T + self.b_out

    # ---------- tagging / positions ----------
    def tag_task(self, task_idx, mean_act, k=8):
        """Label every active untagged neuron it served with; K core = top mean activation."""
        all_tagged = self.tagged_ids()
        served = [i for i in torch.nonzero(self.mask).flatten().tolist()
                  if i not in all_tagged]
        self.tags[task_idx] = [(i, f"T{task_idx + 1}-{i:03d}") for i in sorted(served)]
        core = sorted(((float(mean_act[i]), i) for i in served), key=lambda t: (-t[0], t[1]))
        self.core[task_idx] = [i for _, i in core[:k]]
        return self.tags[task_idx]

    def update_positions(self, coact, eta=0.2, max_step=0.05):
        w = coact.clone().float()
        w.fill_diagonal_(0)
        rs = w.sum(1, keepdim=True)
        active = rs.squeeze(1) > 1e-6
        if not bool(active.any()):
            return
        target = (w @ self.pos) / rs.clamp(min=1e-9)
        delta = eta * (target - self.pos)
        norm = delta.norm(dim=1, keepdim=True).clamp(min=1e-9)
        delta = delta * (max_step / norm).clamp(max=1.0)
        delta[~active] = 0
        with torch.no_grad():
            self.pos += delta
