"""Numerical check: chunkwise delta rule == sequential delta rule; SSM chunk scan == loop."""
import torch
import torch.nn.functional as F


def seq_delta(q, k, v, beta, chunk):
    B, H, T, dh = k.shape
    S = torch.zeros(B, H, dh, dh, dtype=q.dtype)
    outs = []
    for t in range(T):
        kt, vt, bt, qt = k[:, :, t], v[:, :, t], beta[:, :, t], q[:, :, t]
        pred = torch.einsum("bhkv,bhk->bhv", S, kt)
        S = S + bt.unsqueeze(-1).unsqueeze(-1) * (vt - pred).unsqueeze(-2) * kt.unsqueeze(-1)
        outs.append(torch.einsum("bhkv,bhk->bhv", S, qt))
    return torch.stack(outs, dim=2)


def chunk_delta(q, k, v, beta, chunk):
    B, H, T, dh = k.shape
    S = torch.zeros(B, H, dh, dh, dtype=q.dtype)
    outs = []
    for c0 in range(0, T, chunk):
        c1 = min(c0 + chunk, T)
        qq, kk, vv, bb = q[:, :, c0:c1], k[:, :, c0:c1], v[:, :, c0:c1], beta[:, :, c0:c1]
        C = c1 - c0
        EEt = kk @ kk.transpose(-1, -2)
        Lr = torch.tril(EEt, -1)
        A = torch.eye(C, dtype=q.dtype) + bb.unsqueeze(-1) * Lr
        M = torch.linalg.solve_triangular(A, torch.diag_embed(bb), upper=False)
        Z = M @ (vv - kk @ S)
        mask = torch.tril(torch.ones(C, C, dtype=q.dtype))
        O = qq @ S + ((qq @ kk.transpose(-1, -2)) * mask) @ Z
        S = S + kk.transpose(-1, -2) @ Z
        outs.append(O)
    return torch.cat(outs, dim=2)


def seq_ssm(u, a, b, c):
    B, T, D = u.shape
    s = torch.zeros(B, D, dtype=u.dtype)
    ys = []
    for t in range(T):
        s = a * s + b * u[:, t]
        ys.append(c * s)
    return torch.stack(ys, dim=1)


def chunk_ssm(u, a, b, c, C=32):
    B, T, D = u.shape
    s = torch.zeros(B, D, dtype=u.dtype)
    ys = []
    a3 = a.view(1, 1, D)
    for c0 in range(0, T, C):
        c1 = min(c0 + C, T)
        n = c1 - c0
        uu = u[:, c0:c1]
        t_idx = torch.arange(n, dtype=u.dtype).view(n, 1)
        j_idx = torch.arange(n, dtype=u.dtype).view(1, n)
        decay = a3 ** (t_idx - j_idx).unsqueeze(-1)                  # (n,n,D)
        P = decay * torch.tril(torch.ones(n, n, dtype=u.dtype)).unsqueeze(-1)
        local = torch.einsum("tjd,bjd->btd", P, uu) * b
        carry = (a3 ** (t_idx + 1).unsqueeze(-1)).permute(1, 0, 2) * s.unsqueeze(1)  # (B,n,D)
        ys.append((local + carry) * c)
        end_decay = (a3 ** (n - 1 - j_idx).unsqueeze(-1)) * uu        # (B,n,D)
        s = (a3.squeeze(0) ** n) * s + b * end_decay.sum(1)
    return torch.cat(ys, dim=1)


torch.manual_seed(0)
B, H, T, dh = 2, 3, 12, 5
q, k, v = torch.randn(B, H, T, dh, dtype=torch.float64), torch.randn(B, H, T, dh, dtype=torch.float64), torch.randn(B, H, T, dh, dtype=torch.float64)
beta = torch.rand(B, H, T, dtype=torch.float64)
for ch in (3, 4, 12):
    a1 = seq_delta(q, k, v, beta, ch)
    a2 = chunk_delta(q, k, v, beta, ch)
    print(f"delta chunk={ch}: max|diff|={ (a1-a2).abs().max().item():.3e}")

u = torch.randn(B, 64, 7, dtype=torch.float64)
aa = torch.rand(7, dtype=torch.float64) * 0.3 + 0.6
bb, cc = torch.randn(7, dtype=torch.float64), torch.randn(7, dtype=torch.float64)
for C in (8, 32, 64):
    s1 = seq_ssm(u, aa, bb, cc)
    s2 = chunk_ssm(u, aa, bb, cc, C)
    print(f"ssm   C={C}: max|diff|={(s1-s2).abs().max().item():.3e}")
