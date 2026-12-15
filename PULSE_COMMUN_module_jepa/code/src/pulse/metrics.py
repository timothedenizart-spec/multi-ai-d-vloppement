"""Language and representation metrics. All numbers come from executed code."""

import math

import numpy as np
import torch

import torch.nn.functional as F


def bpc_from_nats(loss_nats, chars_per_token):
    """bits per character from a mean cross-entropy in nats per token."""
    return (loss_nats / math.log(2.0)) / chars_per_token


@torch.no_grad()
def eval_loss(model, batches, device="cpu", inject_proj=None, jepa=None, inject=False):
    """Mean cross-entropy (nats/token) over fixed batches. Optional injection."""
    model.eval()
    tot, n = 0.0, 0
    for idx in batches:
        idx = torch.as_tensor(idx, dtype=torch.long, device=device)
        x, y = idx[:, :-1], idx[:, 1:]
        inject_vec = None
        if inject:
            with torch.no_grad():
                z_hat, _, _ = jepa.latents(x)
                inject_vec = inject_proj(z_hat)
        logits = model(x, inject=inject_vec, inject_from=jepa.split if inject else 0)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
        tot += loss.item() * y.numel()
        n += y.numel()
    model.train()
    return tot / n


def latent_stats(Z):
    """Z: (N, d) numpy. Effective rank, variance, dead dimensions."""
    Z = np.asarray(Z, dtype=np.float64)
    if Z.ndim == 1:
        Z = Z[:, None]
    Zc = Z - Z.mean(axis=0, keepdims=True)
    s = np.linalg.svd(Zc, compute_uv=False)
    s = s[s > 1e-12]
    if s.size == 0:
        return {
            "eff_rank": 0.0,
            "eff_rank_ratio": 0.0,
            "var_mean": 0.0,
            "std_min": 0.0,
            "dead_frac": 1.0,
        }
    p = s / s.sum()
    eff_rank = float(np.exp(-(p * np.log(p)).sum()))
    std = Z.std(axis=0)
    return {
        "eff_rank": eff_rank,
        "eff_rank_ratio": eff_rank / Z.shape[1],
        "var_mean": float(Z.var(axis=0).mean()),
        "std_min": float(std.min()),
        "dead_frac": float((std < 1e-3).mean()),
    }


@torch.no_grad()
def targeting_metrics(jepa, batches, device="cpu", max_batches=8, model=None):
    """cos(z_hat, z_target) vs the naive copy baseline cos(z_context, z_target)."""
    jepa.eval()
    cos_pred, cos_copy = [], []
    for idx in batches[:max_batches]:
        idx = torch.as_tensor(idx, dtype=torch.long, device=device)
        z_hat, z_target, z_pool = jepa.latents(idx[:, :-1], model=model)
        cos_pred.append(F.cosine_similarity(z_hat, z_target, dim=-1))
        cos_copy.append(F.cosine_similarity(z_pool, z_target, dim=-1))
    jepa.train()
    return {
        "target_cos_pred": float(torch.cat(cos_pred).mean()),
        "target_cos_copy": float(torch.cat(cos_copy).mean()),
    }


@torch.no_grad()
def targeting_multi(jepa, batches, device="cpu", max_batches=8, model=None):
    """cos(prediction, target) vs cos(context, target) at every horizon (segments ahead)."""
    jepa.eval()
    acc = {hz: {"pred": [], "copy": []} for hz in jepa.horizons}
    for idx in batches[:max_batches]:
        idx = torch.as_tensor(idx, dtype=torch.long, device=device)
        x = idx[:, :-1]
        h = model(x, return_hidden=True)[1] if jepa.d_in is not None else None
        src = h if h is not None else x
        z_pool = jepa.ctx_encoder(src[:, : jepa.split]).mean(dim=1)
        for i, hz in enumerate(jepa.horizons):
            zh = jepa.predictor(z_pool, i)
            a = jepa.split + i * jepa.seg
            zt = jepa.target_encoder(src[:, a : a + jepa.seg]).mean(dim=1)
            acc[hz]["pred"].append(F.cosine_similarity(zh, zt, dim=-1))
            acc[hz]["copy"].append(F.cosine_similarity(z_pool, zt, dim=-1))
    jepa.train()
    out = {}
    for hz, d in acc.items():
        out[f"cos_pred_h{hz}"] = float(torch.cat(d["pred"]).mean())
        out[f"cos_copy_h{hz}"] = float(torch.cat(d["copy"]).mean())
    return out


@torch.no_grad()
def latent_rank_row(jepa, batches, device="cpu", max_batches=16, model=None):
    """Effective rank + variance + dead dims + multi-horizon targeting, one row."""
    z_hat, z_t, z_p = collect_latents(jepa, batches, device, max_batches, model)
    st, sh, sp = latent_stats(z_t), latent_stats(z_hat), latent_stats(z_p)
    row = {
        "eff_rank_target": st["eff_rank"],
        "eff_rank_ratio_target": st["eff_rank_ratio"],
        "var_target": st["var_mean"],
        "std_min_target": st["std_min"],
        "dead_frac_target": st["dead_frac"],
        "eff_rank_pred": sh["eff_rank"],
        "eff_rank_ctx": sp["eff_rank"],
    }
    row.update(targeting_multi(jepa, batches, device, max_batches=8, model=model))
    return row


@torch.no_grad()
def collect_latents(jepa, batches, device="cpu", max_batches=16, model=None):
    """Stack latents over a fixed batch set for collapse measurement."""
    jepa.eval()
    h, t, p = [], [], []
    for idx in batches[:max_batches]:
        idx = torch.as_tensor(idx, dtype=torch.long, device=device)
        z_hat, z_target, z_pool = jepa.latents(idx[:, :-1], model=model)
        h.append(z_hat.cpu().numpy())
        t.append(z_target.cpu().numpy())
        p.append(z_pool.cpu().numpy())
    jepa.train()
    return np.concatenate(h), np.concatenate(t), np.concatenate(p)
