"""Pertes SG-JEPA : L_rollout, L_comp (composition/inverse/non-commutativite), SIGReg."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def rollout_loss(pred: torch.Tensor, target: torch.Tensor, gamma: float = 0.9) -> torch.Tensor:
    """pred/target : (N, K, D). Somme ponderee gamma^(k-1) des MSE / K."""
    k = pred.shape[1]
    per_step = ((pred - target) ** 2).mean(dim=(0, 2))  # (K,)
    weights = torch.tensor([gamma ** i for i in range(k)], dtype=pred.dtype,
                           device=pred.device)
    return (weights * per_step).sum() / max(k, 1)


def pair_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return ((pred - target) ** 2).mean()


def composition_loss(
    step_fn,
    z: torch.Tensor,
    c1: torch.Tensor,
    c2: torch.Tensor,
    c_comp: torch.Tensor,
    *,
    z_inv_src: torch.Tensor | None = None,
    c_inv: torch.Tensor | None = None,
    c12_nc: torch.Tensor | None = None,
    c21_nc: torch.Tensor | None = None,
    margin: float = 0.1,
) -> tuple[torch.Tensor, dict]:
    """L_comp : composition, inverse et non-commutativite.

    step_fn(z, c) : un pas du predicteur (B,256) x (B,256) -> (B,256).
    c1, c2, c_comp sont deja encodes par l'encodeur action+gravite.
    """
    f1 = step_fn(z, c1)
    f12 = step_fn(f1, c2)
    f_comp = step_fn(z, c_comp)
    l_comp = ((f12 - f_comp) ** 2).mean()

    l_inv = z.new_zeros(())
    if z_inv_src is not None and c_inv is not None:
        fT = step_fn(z_inv_src, c1)
        fback = step_fn(fT, c_inv)
        l_inv = ((fback - z_inv_src) ** 2).mean()

    l_nc = z.new_zeros(())
    diff_nc = z.new_zeros(())
    if c12_nc is not None and c21_nc is not None:
        a = step_fn(z, c12_nc)
        b = step_fn(z, c21_nc)
        diff_nc = ((a - b) ** 2).mean()
        l_nc = F.relu(margin - diff_nc)

    parts = {
        "comp": float(l_comp.detach()),
        "inv": float(l_inv.detach()),
        "noncomm_hinge": float(l_nc.detach()),
        "noncomm_diff": float(diff_nc.detach()),
    }
    return l_comp + l_inv + l_nc, parts


class SIGReg(nn.Module):
    """Sliced-ISotropic Gaussian Regularizer (Epps-Pulley trapezoidal).

    256 projections aleatoires unitaires, 17 noeuds, fonction caracteristique gaussienne.
    """

    def __init__(self, d: int = 256, n_proj: int = 256, n_nodes: int = 17,
                 t_max: float = 5.0):
        super().__init__()
        self.d = int(d)
        self.n_proj = int(n_proj)
        self.n_nodes = int(n_nodes)
        self.t_max = float(t_max)

    def forward(self, z: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
        zf = z.reshape(-1, z.shape[-1])
        if zf.shape[0] < 2:
            return zf.new_zeros(())
        dirs = torch.randn(self.d, self.n_proj, generator=generator, device=zf.device,
                           dtype=zf.dtype)
        dirs = dirs / dirs.norm(dim=0, keepdim=True).clamp(min=1e-8)
        proj = zf @ dirs  # (N, P)
        t = torch.linspace(-self.t_max, self.t_max, self.n_nodes, device=zf.device,
                           dtype=zf.dtype)
        dt = (2.0 * self.t_max) / (self.n_nodes - 1)
        w = torch.full_like(t, dt)
        w[0] = w[-1] = dt / 2.0
        angle = proj.unsqueeze(0) * t.view(-1, 1, 1)  # (T, N, P)
        cos_emp = torch.cos(angle).mean(dim=1)  # (T, P)
        sin_emp = torch.sin(angle).mean(dim=1)
        phi = torch.exp(-0.5 * t * t).view(-1, 1)
        diff = (cos_emp - phi) ** 2 + sin_emp ** 2
        return ((diff * w.view(-1, 1)).sum(dim=0)).mean()
