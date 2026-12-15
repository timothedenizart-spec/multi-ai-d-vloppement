"""Seven byte-level mixers at ~100k params, all causal, all CPU-friendly.

Every model: ByteEmbed(256, d) -> [blocks] -> tied output head (embedding^T).
FLOPs per token are estimated analytically (2 FLOP per MAC, fwd+bwd = x3).
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------- helpers
class ByteEmbed(nn.Module):
    def __init__(self, d, n=256):
        super().__init__()
        self.emb = nn.Embedding(n, d)
        nn.init.normal_(self.emb.weight, std=1.0 / math.sqrt(d))  # keeps init logits O(1)

    def forward(self, x):
        return self.emb(x)


def rms_norm(d, eps=1e-6):
    return nn.RMSNorm(d, eps=eps)


class CausalDWConv(nn.Module):
    """Depthwise causal conv: pad left by k-1, no look-ahead."""

    def __init__(self, d, k):
        super().__init__()
        self.k = k
        self.conv = nn.Conv1d(d, d, k, groups=d, bias=True)

    def forward(self, x):  # x: (B, T, d)
        y = x.transpose(1, 2)
        y = F.pad(y, (self.k - 1, 0))
        y = self.conv(y)
        return y.transpose(1, 2)


# ---------------------------------------------------------------- 1. GRU
class GRUModel(nn.Module):
    kind = "gru"

    def __init__(self, d=124, n=256):
        super().__init__()
        self.d = d
        self.emb = ByteEmbed(d, n)
        self.norm = rms_norm(d)
        self.gru = nn.GRU(d, d, num_layers=1, batch_first=True)
        self.head = nn.Linear(d, n, bias=False)
        self.head.weight = self.emb.emb.weight

    def forward(self, x, state=None):
        h = self.emb(x)
        out, st = self.gru(h, state)
        return self.head(self.norm(out)), st

    def flops(self, T):
        return T * (6 * self.d * self.d + 6 * self.d + 2 * 256 * self.d)


# ---------------------------------------------------------------- 2. LFM2-like conv
class ConvBlock(nn.Module):
    def __init__(self, d, k):
        super().__init__()
        self.norm = rms_norm(d)
        self.inp = nn.Linear(d, d, bias=False)
        self.gate = nn.Linear(d, d, bias=False)
        self.conv = CausalDWConv(d, k)
        self.out = nn.Linear(d, d, bias=False)

    def forward(self, x):
        h = self.norm(x)
        u = self.conv(self.inp(h))
        g = self.gate(h)
        return x + self.out(F.silu(u) * g)


class ConvModel(nn.Module):
    kind = "conv"

    def __init__(self, d=92, n_blocks=3, k=5, n=256):
        super().__init__()
        self.d = d
        self.n_blocks = n_blocks
        self.k = k
        self.emb = ByteEmbed(d, n)
        self.blocks = nn.ModuleList([ConvBlock(d, k) for _ in range(n_blocks)])
        self.norm_f = rms_norm(d)
        self.head = nn.Linear(d, n, bias=False)
        self.head.weight = self.emb.emb.weight

    def forward(self, x, state=None):
        h = self.emb(x)
        for b in self.blocks:
            h = b(h)
        return self.head(self.norm_f(h)), None

    def flops(self, T):
        per_tok = self.n_blocks * (6 * self.d * self.d + 2 * self.d * self.k)
        return T * (per_tok + 2 * 256 * self.d)


# ---------------------------------------------------------------- 3. short attention
class AttnBlock(nn.Module):
    def __init__(self, d, heads, window):
        super().__init__()
        self.norm = rms_norm(d)
        self.window = window
        self.heads = heads
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.out = nn.Linear(d, d, bias=False)

    def forward(self, x):
        B, T, D = x.shape
        h = self.norm(x)
        q, k, v = self.qkv(h).split(D, dim=2)
        H = self.heads
        q = q.view(B, T, H, D // H).transpose(1, 2)
        k = k.view(B, T, H, D // H).transpose(1, 2)
        v = v.view(B, T, H, D // H).transpose(1, 2)
        # causal band mask of width window
        idx = torch.arange(T, device=x.device)
        mask = (idx[None, :] <= idx[:, None]) & (idx[None, :] > idx[:, None] - self.window)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask[None, None])
        y = y.transpose(1, 2).reshape(B, T, D)
        return x + self.out(y)


class AttnModel(nn.Module):
    kind = "attn"

    def __init__(self, d=88, n_layers=2, heads=4, window=128, T=256, n=256):
        super().__init__()
        self.d, self.n_layers, self.heads, self.window = d, n_layers, heads, window
        self.emb = ByteEmbed(d, n)
        self.pos = nn.Parameter(torch.zeros(1, T, d))
        self.blocks = nn.ModuleList([AttnBlock(d, heads, window) for _ in range(n_layers)])
        self.norm_f = rms_norm(d)
        self.head = nn.Linear(d, n, bias=False)
        self.head.weight = self.emb.emb.weight

    def forward(self, x, state=None):
        h = self.emb(x) + self.pos[:, : x.shape[1]]
        for b in self.blocks:
            h = b(h)
        return self.head(self.norm_f(h)), None

    def flops(self, T):
        per_tok = self.n_layers * (8 * self.d * self.d + 4 * self.window * self.d)
        return T * (per_tok + 2 * 256 * self.d)


# ---------------------------------------------------------------- 4. DeltaNet (simplified)
class DeltaBlock(nn.Module):
    """Matrix memory with delta rule, written in chunks (state detached per chunk)."""

    def __init__(self, d, heads=4, chunk=32, inv="solve"):
        super().__init__()
        self.inv = inv
        self.norm = rms_norm(d)
        self.heads, self.chunk = heads, chunk
        self.dh = d // heads
        self.qkvg = nn.Linear(d, 4 * d, bias=False)
        self.beta = nn.Linear(d, heads, bias=False)
        self.out = nn.Linear(d, d, bias=False)

    def forward(self, x):
        B, T, D = x.shape
        H, dh = self.heads, self.dh
        h = self.norm(x)
        q, k, v, g = self.qkvg(h).split(D, dim=2)
        q = q.view(B, T, H, dh).transpose(1, 2)
        k = k.view(B, T, H, dh).transpose(1, 2)
        v = v.view(B, T, H, dh).transpose(1, 2)
        g = torch.sigmoid(g.view(B, T, H, dh)).transpose(1, 2)
        beta = torch.sigmoid(self.beta(h)).transpose(1, 2)  # (B,H,T)
        q = F.normalize(q, dim=-1) * (dh ** -0.5) * 1.5
        k = F.normalize(k, dim=-1)
        S = x.new_zeros(B, H, dh, dh)
        outs = []
        for c0 in range(0, T, self.chunk):
            c1 = min(c0 + self.chunk, T)
            C = c1 - c0
            S = S.detach()  # gradient truncation at chunk border
            qq, kk, vv, bb = q[:, :, c0:c1], k[:, :, c0:c1], v[:, :, c0:c1], beta[:, :, c0:c1]
            # UT transform: M = (I + diag(beta) tril(K K^T,-1))^-1 diag(beta)
            Lr = bb.unsqueeze(-1) * torch.tril(kk @ kk.transpose(-1, -2), -1)  # L = diag(beta) tril(KK^T,-1)
            rhs = (vv - kk @ S) * bb.unsqueeze(-1)       # diag(beta) @ (V - K S)
            if self.inv == "solve":
                A = torch.eye(C, dtype=x.dtype) + Lr
                Z = torch.linalg.solve_triangular(A, rhs, upper=False)
            else:  # exact Neumann product for (I+L)^-1, L nilpotent, log2(C) matmuls
                Z = rhs
                Lp = Lr
                nlev = 0
                while (1 << nlev) < C:
                    Z = Z + Lp @ Z
                    Lp = Lp @ Lp
                    nlev += 1
            mask = torch.tril(torch.ones(C, C, dtype=x.dtype))
            O = qq @ S + ((qq @ kk.transpose(-1, -2)) * mask) @ Z
            S = S + kk.transpose(-1, -2) @ Z
            O = O * g[:, :, c0:c1]
            outs.append(O.transpose(1, 2).reshape(B, C, D))
        y = torch.cat(outs, dim=1)
        return x + self.out(y)


class DeltaModel(nn.Module):
    kind = "delta"

    def __init__(self, d=88, n_layers=2, heads=4, chunk=32, inv="solve", n=256):
        super().__init__()
        self.d, self.n_layers, self.heads = d, n_layers, heads
        self.dh = d // heads
        self.emb = ByteEmbed(d, n)
        self.blocks = nn.ModuleList([DeltaBlock(d, heads, chunk, inv) for _ in range(n_layers)])
        self.norm_f = rms_norm(d)
        self.head = nn.Linear(d, n, bias=False)
        self.head.weight = self.emb.emb.weight

    def forward(self, x, state=None):
        h = self.emb(x)
        for b in self.blocks:
            h = b(h)
        return self.head(self.norm_f(h)), None

    def flops(self, T):
        per_tok = self.n_layers * (10 * self.d * self.d + 4 * self.d * self.dh)
        return T * (per_tok + 2 * 256 * self.d)


# ---------------------------------------------------------------- 5. diagonal SSM (S4D-like)
class SSMBlock(nn.Module):
    CHUNK = 8

    def __init__(self, d):
        super().__init__()
        self.norm = rms_norm(d)
        self.inp = nn.Linear(d, 2 * d, bias=False)
        self.log_a = nn.Parameter(torch.zeros(d) - 2.0)  # decay = exp(-exp(log_a))
        self.b = nn.Parameter(torch.ones(d))
        self.c = nn.Parameter(torch.ones(d))
        self.dskip = nn.Parameter(torch.ones(d))
        self.out = nn.Linear(d, d, bias=False)

    def forward(self, x):
        h = self.norm(x)
        u, gate = self.inp(h).chunk(2, dim=-1)
        a = torch.exp(-torch.exp(self.log_a))
        B, T, D = u.shape
        s = x.new_zeros(B, D)
        a3 = a.view(1, 1, D)
        C = self.CHUNK
        ys = []
        for c0 in range(0, T, C):
            c1 = min(c0 + C, T)
            n = c1 - c0
            uu = u[:, c0:c1]
            ti = torch.arange(n, device=u.device, dtype=u.dtype).view(n, 1)
            ji = torch.arange(n, device=u.device, dtype=u.dtype).view(1, n)
            # exact chunk scan: h_t = a^(t+1) s + b sum_j<=t a^(t-j) u_j
            P = (a3 ** (ti - ji).unsqueeze(-1)) * torch.tril(torch.ones(n, n, device=u.device, dtype=u.dtype)).unsqueeze(-1)
            local = torch.einsum("tjd,bjd->btd", P, uu) * self.b
            carry = (a3 ** (ti + 1).unsqueeze(-1)).permute(1, 0, 2) * s.unsqueeze(1)
            ys.append(self.c * (local + carry) + self.dskip * uu)
            end_decay = (a3 ** (n - 1 - ji).unsqueeze(-1)) * uu
            s = (a ** n) * s + self.b * end_decay.sum(1)
        y = torch.cat(ys, dim=1)
        return x + self.out(y * F.silu(gate))


class SSMModel(nn.Module):
    kind = "ssm"

    def __init__(self, d=92, n_blocks=3, n=256):
        super().__init__()
        self.d, self.n_blocks = d, n_blocks
        self.emb = ByteEmbed(d, n)
        self.blocks = nn.ModuleList([SSMBlock(d) for _ in range(n_blocks)])
        self.norm_f = rms_norm(d)
        self.head = nn.Linear(d, n, bias=False)
        self.head.weight = self.emb.emb.weight

    def forward(self, x, state=None):
        h = self.emb(x)
        for b in self.blocks:
            h = b(h)
        return self.head(self.norm_f(h)), None

    def flops(self, T):
        per_tok = self.n_blocks * (8 * self.d * self.d + 6 * self.d)
        return T * (per_tok + 2 * 256 * self.d)


# ---------------------------------------------------------------- 6. iterated shared core (TRM idea)
class SharedBlock(nn.Module):
    def __init__(self, d, heads, window):
        super().__init__()
        self.n1 = rms_norm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.n2 = rms_norm(d)
        self.mlp = nn.Sequential(nn.Linear(d, 2 * d, bias=False), nn.GELU(), nn.Linear(2 * d, d, bias=False))
        self.heads, self.window = heads, window

    def forward(self, x):
        B, T, D = x.shape
        h = self.n1(x)
        q, k, v = self.qkv(h).split(D, dim=2)
        H = self.heads
        q = q.view(B, T, H, D // H).transpose(1, 2)
        k = k.view(B, T, H, D // H).transpose(1, 2)
        v = v.view(B, T, H, D // H).transpose(1, 2)
        idx = torch.arange(T, device=x.device)
        mask = (idx[None, :] <= idx[:, None]) & (idx[None, :] > idx[:, None] - self.window)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask[None, None])
        x = x + self.o(y.transpose(1, 2).reshape(B, T, D))
        return x + self.mlp(self.n2(x))


class IterModel(nn.Module):
    kind = "iter"

    def __init__(self, d=88, K=4, heads=4, window=64, T=256, n=256):
        super().__init__()
        self.d, self.K = d, K
        self.emb = ByteEmbed(d, n)
        self.pos = nn.Parameter(torch.zeros(1, T, d))
        self.block = SharedBlock(d, heads, window)
        self.iter_emb = nn.Parameter(torch.zeros(K, d))
        self.norm_f = rms_norm(d)
        self.head = nn.Linear(d, n, bias=False)
        self.head.weight = self.emb.emb.weight

    def forward(self, x, state=None):
        h = self.emb(x) + self.pos[:, : x.shape[1]]
        for i in range(self.K):
            h = self.block(h + self.iter_emb[i])
        return self.head(self.norm_f(h)), None

    def flops(self, T):
        per_tok = self.K * (10 * self.d * self.d + 4 * 64 * self.d)
        return T * (per_tok + 2 * 256 * self.d)


# ---------------------------------------------------------------- 7. mixtures
class MixModel(nn.Module):
    """conv + delta  or  conv + short attention, one block of each."""

    def __init__(self, kind, d=88, heads=4, window=128, T=256, n=256):
        super().__init__()
        self.kind = kind
        self.d, self.heads, self.window = d, heads, window
        self.emb = ByteEmbed(d, n)
        self.pos = nn.Parameter(torch.zeros(1, T, d))
        self.conv = ConvBlock(d, 5)
        self.second_kind = "delta" if kind == "mix_cd" else "attn"
        self.second = DeltaBlock(d, heads) if self.second_kind == "delta" else AttnBlock(d, heads, window)
        self.norm_f = rms_norm(d)
        self.head = nn.Linear(d, n, bias=False)
        self.head.weight = self.emb.emb.weight

    def forward(self, x, state=None):
        h = self.emb(x) + self.pos[:, : x.shape[1]]
        h = self.conv(h)
        h = self.second(h)
        return self.head(self.norm_f(h)), None

    def flops(self, T):
        conv_part = 6 * self.d * self.d + 2 * self.d * 5
        if self.second_kind == "delta":
            second = 10 * self.d * self.d + 4 * self.d * (self.d // self.heads)
        else:
            second = 8 * self.d * self.d + 4 * self.window * self.d
        return T * (conv_part + second + 2 * 256 * self.d)


# ---------------------------------------------------------------- registry
def _zero_residuals(model):
    """Every residual branch starts at 0 so all variants start near the uniform model."""
    for m in model.modules():
        if isinstance(m, (ConvBlock, AttnBlock, DeltaBlock, SSMBlock)):
            nn.init.zeros_(m.out.weight)
        if isinstance(m, SharedBlock):
            nn.init.zeros_(m.o.weight)
            nn.init.zeros_(m.mlp[2].weight)
    return model


def build(name, **kw):
    return _zero_residuals(_build(name, **kw))


def _build(name, **kw):
    if name == "gru":
        return GRUModel(**kw)
    if name == "conv":
        return ConvModel(**kw)
    if name == "attn":
        return AttnModel(**kw)
    if name == "delta":
        return DeltaModel(**kw)
    if name == "ssm":
        return SSMModel(**kw)
    if name == "iter":
        return IterModel(**kw)
    if name in ("mix_cd", "mix_ca"):
        return MixModel(name, **kw)
    raise ValueError(name)


def n_params(model):
    return sum(p.numel() for p in model.parameters())
