"""JEPA module, pass 2: anti-collapse repair + multi-horizon prediction.

Changes against pass 1 (all retained, see docs/REPORT_PASS2.md):
  (a) hinge variance with target std 1.0 on the predicted latents AND on the context
      latent, decorrelation between dimensions, and periodic whitening of the latents
      (running mean + inverse square root covariance, recomputed every `whiten_every`).
  (b) predictor deeper than the encoder (3 layers, width 4d) and stop-gradient on the
      target (the EMA target encoder never receives a gradient).
  (c) variance / decorrelation coefficients multiplied by 10 (var 10.0, cov 0.4) and
      latents normalized (whitened) before the cosine loss.

The loss stays in latent space only. No token is ever predicted here.
"""

import copy

import torch
import torch.nn as nn
import torch.nn.functional as F

from .model import Block, n_params


class Encoder(nn.Module):
    """Small transformer encoder, bidirectional. Input: token ids or states (d_in)."""

    def __init__(self, vocab_size, d=48, d_ff=96, n_head=4, n_layer=1, ctx=128, d_in=None):
        super().__init__()
        self.ctx = ctx
        self.d = d
        self.d_in = d_in
        if d_in is None:
            self.tok_emb = nn.Embedding(vocab_size, d)
        else:
            self.in_proj = nn.Linear(d_in, d)
        self.pos_emb = nn.Embedding(ctx, d)
        self.blocks = nn.ModuleList([Block(d, n_head, mult=2, causal=False) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(d)
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def forward(self, inp):
        B, L = inp.shape[:-1] if self.d_in is not None else inp.shape
        x = self.in_proj(inp) if self.d_in is not None else self.tok_emb(inp)
        x = x + self.pos_emb.weight[:L].unsqueeze(0)
        for blk in self.blocks:
            x = x + blk.attn(blk.ln1(x))
            x = x + blk.mlp(blk.ln2(x))
        return self.ln_f(x)


class Predictor(nn.Module):
    """Deeper than the encoder: 3 layers, width 4d, one learned query per horizon."""

    def __init__(self, d=48, hidden=192, n_horizons=3):
        super().__init__()
        self.query = nn.Parameter(torch.zeros(n_horizons, d))
        self.fc1 = nn.Linear(d, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.fc3 = nn.Linear(hidden, d)
        self.ln = nn.LayerNorm(d)
        for lin in (self.fc1, self.fc2, self.fc3):
            nn.init.normal_(lin.weight, std=0.02)
            nn.init.zeros_(lin.bias)

    def forward(self, z_pool, horizon_idx):
        x = z_pool + self.query[horizon_idx]
        x = F.gelu(self.fc1(x))
        x = F.gelu(self.fc2(x))
        return self.ln(self.fc3(x))


class JepaModule(nn.Module):
    def __init__(
        self,
        vocab_size,
        d_latent=48,
        d_ff=96,
        n_head=4,
        n_layer=1,
        ctx=128,
        split=64,
        d_in=None,
        horizons=(1, 4, 8),
        seg=8,
        whiten_eps=0.05,
    ):
        super().__init__()
        self.split = split
        self.seg = seg
        self.horizons = tuple(horizons)
        self.d_latent = d_latent
        self.d_in = d_in
        self.whiten_eps = whiten_eps
        self.ctx_encoder = Encoder(vocab_size, d_latent, d_ff, n_head, n_layer, ctx, d_in=d_in)
        self.target_encoder = copy.deepcopy(self.ctx_encoder)
        for p in self.target_encoder.parameters():
            p.requires_grad_(False)
        self.predictor = Predictor(d_latent, hidden=4 * d_latent, n_horizons=len(self.horizons))
        self.register_buffer("lat_mu", torch.zeros(d_latent))
        self.register_buffer("W", torch.eye(d_latent))

    def n_params(self):
        return {
            "ctx_encoder": n_params(self.ctx_encoder),
            "target_encoder": n_params(self.target_encoder),
            "predictor": n_params(self.predictor),
            "total": n_params(self),
        }

    @torch.no_grad()
    def ema_update(self, momentum):
        for pt, ps in zip(self.target_encoder.parameters(), self.ctx_encoder.parameters()):
            pt.mul_(momentum).add_(ps.detach(), alpha=1.0 - momentum)
        for bt, bs in zip(self.target_encoder.buffers(), self.ctx_encoder.buffers()):
            bt.copy_(bs)

    def _targets(self, fut):
        """One target latent per horizon: mean of the target encoder over each segment."""
        out = []
        for i in range(len(self.horizons)):
            seg_in = fut[:, i * self.seg : (i + 1) * self.seg]
            out.append(self.target_encoder(seg_in).mean(dim=1))
        return out

    def _split_src(self, idx, h):
        src = h if h is not None else idx
        return src[:, : self.split], src[:, self.split :]

    def forward(self, idx=None, h=None):
        ctx_in, fut_in = self._split_src(idx, h)
        z_ctx = self.ctx_encoder(ctx_in)
        z_pool = z_ctx.mean(dim=1)
        z_hats = [self.predictor(z_pool, i) for i in range(len(self.horizons))]
        with torch.no_grad():
            z_targets = self._targets(fut_in.detach())
        return z_hats, z_targets, z_pool

    def whiten(self, z):
        return (z - self.lat_mu) @ self.W

    @torch.no_grad()
    def update_whitening(self, idx=None, h=None):
        """Periodic whitening: mu and inverse square root covariance of target latents."""
        _, fut_in = self._split_src(idx, h)
        Z = torch.cat(self._targets(fut_in), dim=0)
        mu = Z.mean(dim=0)
        Zc = Z - mu
        C = (Zc.T @ Zc) / max(1, Z.shape[0] - 1)
        lam, V = torch.linalg.eigh(C)
        lam = lam.clamp(min=self.whiten_eps)
        W = V @ torch.diag(lam.rsqrt()) @ V.T
        self.lat_mu.copy_(mu)
        self.W.copy_(W)
        return float(lam.min()), float(lam.max())

    @torch.no_grad()
    def latents(self, idx=None, split=None, h=None, model=None):
        """Raw (not whitened) latents at horizon 1, used for collapse measurement."""
        if h is None and self.d_in is not None:
            h = model(idx, return_hidden=True)[1]
        ctx_in, fut_in = self._split_src(idx, h)
        z_ctx = self.ctx_encoder(ctx_in)
        z_pool = z_ctx.mean(dim=1)
        z_hat = self.predictor(z_pool, 0)
        z_target = self.target_encoder(fut_in[:, : self.seg]).mean(dim=1)
        return z_hat, z_target, z_pool


def variance_loss(x, gamma=1.0, eps=1e-4):
    """Hinge on the per-dimension standard deviation: push std up to gamma."""
    std = torch.sqrt(x.var(dim=0) + eps)
    return F.relu(gamma - std).mean()


def covariance_loss(x, eps=1e-8):
    n, d = x.shape
    xc = x - x.mean(dim=0)
    cov = (xc.T @ xc) / max(n - 1, 1)
    off = cov - torch.diag(torch.diagonal(cov))
    return (off**2).sum() / d


def jepa_loss(z_hats, z_targets, z_pool=None, var_coef=10.0, cov_coef=0.4, whiten=None,
              reg_pool=True):
    """Latent-space loss: cosine on (whitened) latents + VICReg terms on raw latents.

    reg_pool=False keeps the variance/decorrelation terms off the context latent, which
    is the LM's own representation in the `aux_sh` arm (measured: it costs a lot of bpc).
    """
    cos = 0.0
    for zh, zt in zip(z_hats, z_targets):
        a = whiten(zh) if whiten is not None else zh
        b = whiten(zt) if whiten is not None else zt
        cos = cos + (1.0 - F.cosine_similarity(a, b, dim=-1)).mean()
    cos = cos / len(z_hats)
    all_hat = torch.cat(z_hats, dim=0)
    var = variance_loss(all_hat)
    cov = covariance_loss(all_hat)
    if z_pool is not None and reg_pool:
        var = var + variance_loss(z_pool)
        cov = cov + covariance_loss(z_pool)
    total = cos + var_coef * var + cov_coef * cov
    return total, {"cos": cos.detach(), "var": var.detach(), "cov": cov.detach()}
