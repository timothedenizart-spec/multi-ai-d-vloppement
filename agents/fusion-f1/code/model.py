"""The fused P.U.L.S.E. model: causal recurrent trunk d48 (growable), stateless MLP adapter,
Titans momentum memory, hard per-neuron labels, router. One model, all tasks."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class Adapter(nn.Module):
    """h' = h + MLP([h; e])[:d], 2d -> 56 -> 2d."""
    def __init__(self, d, hidden=56):
        super().__init__()
        self.fc1 = nn.Linear(2 * d, hidden)
        self.fc2 = nn.Linear(hidden, 2 * d)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, h, e):
        if e.shape[-1] < h.shape[-1]:
            e = F.pad(e, (0, h.shape[-1] - e.shape[-1]))
        return h + self.fc2(torch.tanh(self.fc1(torch.cat([h, e], -1))))[:, :h.shape[-1]]

    def grow(self, d0, d1, k):
        old = self.fc1
        new = nn.Linear(2 * d1, old.out_features).to(old.weight.device)
        with torch.no_grad():
            new.weight.zero_()
            new.bias.copy_(old.bias)
            new.weight[:, :2 * d0].copy_(old.weight[:, :2 * d0])
            for i in range(d0):                      # old h dim i -> new index i
                new.weight[:, i].copy_(old.weight[:, i])
            for i in range(d0):                      # old e dim i -> new index d1+i
                new.weight[:, d1 + i].copy_(old.weight[:, d0 + i])
        self.fc1 = new
        old2 = self.fc2
        new2 = nn.Linear(old2.in_features, 2 * d1).to(old2.weight.device)
        with torch.no_grad():
            new2.weight.zero_()
            new2.bias.zero_()
            new2.weight[:2 * d0].copy_(old2.weight[:2 * d0])
            new2.bias[:2 * d0].copy_(old2.bias[:2 * d0])
        self.fc2 = new2


class Pulse(nn.Module):
    def __init__(self, vocab, d=48, adapter=False, mem=False, mem_dim=32, mu=0.9, cap=224,
                 eta0=0.05, norm_out=False):
        super().__init__()
        self.vocab, self.d, self.cap = vocab, d, cap
        self.use_adapter, self.use_mem, self.mem_dim, self.mu = adapter, mem, mem_dim, mu
        self.emb = nn.Embedding(vocab, d)
        nn.init.normal_(self.emb.weight, 0, 0.08)
        self.Wx = nn.Parameter(torch.empty(d, d).uniform_(-1 / math.sqrt(d), 1 / math.sqrt(d)))
        self.Wh = nn.Parameter(torch.empty(d, d).uniform_(-1 / math.sqrt(d), 1 / math.sqrt(d)))
        self.b = nn.Parameter(torch.zeros(d))
        self.W2 = nn.Parameter(torch.empty(d, d).uniform_(-1 / math.sqrt(d), 1 / math.sqrt(d)))  # [out, in]
        self.adapter = Adapter(d) if adapter else None
        self.out_norm = nn.LayerNorm(d) if norm_out else None
        if mem:
            self.Wk = nn.Parameter(torch.empty(mem_dim, d).uniform_(-1 / math.sqrt(d), 1 / math.sqrt(d)))
            self.Wv = nn.Parameter(torch.empty(mem_dim, d).uniform_(-1 / math.sqrt(d), 1 / math.sqrt(d)))
            self.Wo = nn.Parameter(torch.empty(d, mem_dim).uniform_(-1 / math.sqrt(d), 1 / math.sqrt(d)))
            self.eta_p = nn.Parameter(torch.tensor(math.log(eta0)))
        self.register_buffer("labels", torch.zeros(200, dtype=torch.long))
        self.extra = torch.zeros(52)
        self.history = []

    # ---------- sizes ----------
    def n_params(self):
        return sum(p.numel() for p in self.parameters())

    def eta(self):
        return F.softplus(self.eta_p)

    # ---------- state ----------
    def init_mem(self, B, device):
        return (torch.zeros(B, self.mem_dim, self.mem_dim, device=device),
                torch.zeros(B, self.mem_dim, self.mem_dim, device=device))

    def forward(self, x, mem_state=None, keep_h=False):
        B, T = x.shape
        e = self.emb(x)
        d = self.d
        h = torch.zeros(B, d, device=x.device)
        M = mom = None
        if self.use_mem:
            M, mom = self.init_mem(B, x.device) if mem_state is None else mem_state
        outs, hstates = [], []
        for t in range(T):
            et = e[:, t]
            h_raw = torch.tanh(et @ self.Wx.T + h @ self.Wh.T + self.b)
            h_new = self.adapter(h_raw, et) if self.use_adapter else h_raw
            if keep_h:
                hstates.append(h_new)
            if self.use_mem:
                k = torch.tanh(h_new @ self.Wk.T)
                r = torch.einsum("bi,bij->bj", k, M)
                y = h_new + r @ self.Wo.T
                v = torch.tanh(h_new @ self.Wv.T)
                err = (r - v).detach()
                g = torch.einsum("bi,bj->bij", k.detach(), err) / self.mem_dim
                mom = self.mu * mom + g
                M = M - self.eta() * mom
            else:
                y = h_new
            outs.append(y)
            h = h_new
        H = torch.stack(outs, 1)
        Z = self.out_norm(H) if self.out_norm is not None else H
        logits = (Z @ self.W2.T) @ self.emb.weight.T
        aux = {"H": H, "hs": torch.stack(hstates, 1) if keep_h else None,
               "mem": (M, mom) if self.use_mem else None}
        return logits, aux

    # ---------- growth ----------
    def grow(self, k=8, group=0):
        if self.d + k > self.cap:
            return False
        d0, d1 = self.d, self.d + k
        with torch.no_grad():
            Wx = torch.zeros(d1, self.Wx.shape[1]); Wx[:d0] = self.Wx
            Wh = torch.zeros(d1, d1); Wh[:d0, :d0] = self.Wh
            b = torch.zeros(d1); b[:d0] = self.b
            W2 = torch.zeros(self.W2.shape[0], d1); W2[:, :d0] = self.W2
        self.Wx = nn.Parameter(Wx); self.Wh = nn.Parameter(Wh)
        self.b = nn.Parameter(b); self.W2 = nn.Parameter(W2)
        if self.adapter is not None:
            self.adapter.grow(d0, d1, k)
        if self.use_mem:
            with torch.no_grad():
                Wk = torch.zeros(self.mem_dim, d1); Wk[:, :d0] = self.Wk
                Wv = torch.zeros(self.mem_dim, d1); Wv[:, :d0] = self.Wv
                Wo = torch.zeros(d1, self.mem_dim); Wo[:d0] = self.Wo
            self.Wk = nn.Parameter(Wk); self.Wv = nn.Parameter(Wv); self.Wo = nn.Parameter(Wo)
        self.d = d1
        self.labels[d0:d1] = group
        return True

    # ---------- hard labels ----------
    def set_labels(self, group, units):
        self.labels[units] = group

    def mask_grads(self, group):
        m = ((self.labels[:self.d] == 0) | (self.labels[:self.d] == group)).float()
        g = lambda p: (p.grad is not None)
        if g(self.Wx): self.Wx.grad *= m[:, None]
        if g(self.Wh): self.Wh.grad *= m[:, None] * m[None, :]
        if g(self.b): self.b.grad *= m
        if g(self.W2): self.W2.grad *= m[None, :]
        if self.adapter is not None:
            a = self.adapter
            if a.fc2.weight.grad is not None:
                a.fc2.weight.grad[:self.d] *= m[:, None]
            if a.fc1.weight.grad is not None:
                mult = torch.cat([m, m])
                a.fc1.weight.grad *= mult[None, :]

    def new_units_mask(self):
        m = (self.labels[:self.d] != 0).float()
        return m

    # ---------- router ----------
    def task_vector(self, H):
        """52 values from a batch of hidden states, no labels used."""
        mean_h = H.mean(1)                       # [B,d]
        extra = torch.stack([H.abs().mean((1, 2)), H.norm(dim=-1).mean(1),
                             H[:, -1, :].abs().mean(1), H.std(1).mean(-1)], -1)
        v = torch.cat([mean_h[:, :48], extra], -1)   # [B,52]
        return v
