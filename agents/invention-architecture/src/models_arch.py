"""Ponts de l'étude invention-architecture sur le socle v7 gelé.

- ctrl     : contrôle = pont dense v7 par défaut (48 -> 384 -> 48 GELU + porte 48,
             lissage 0,05). 37 440 p de pont, 642 978 p totales.
- bourgeon : même pont dense, mêmes paramètres, mêmes MACs ; réallocation de capacité
             en cours d'entraînement (élagage des neurones cachés de plus faible
             utilité + repousse alignée sur la direction du gradient résiduel).
- anti     : même pont dense, mêmes paramètres, mêmes MACs ; perte seulement :
             CE lissée + marge contrastive sur la propre erreur top-1 du modèle.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

LABEL_SMOOTHING = 0.05
BASE_PARAMS = 605_538
BRIDGE_PARAMS = 37_440
TOTAL_PARAMS = 642_978
TOTAL_MACS_PER_TOKEN_V7 = 634_819.5
BRIDGE_HIDDEN = 384


class DenseBridge(nn.Module):
    """Pont dense v7 : LayerNorm, 48->384, GELU, 384->48, porte vectorielle 48.

    Ordre de création et initialisation identiques à DenseBridgeMLP de
    confirmation-v7 (v7_model.py) pour que le contrôle soit le réglage ls005.
    """

    def __init__(self, d_model: int = 48, hidden: int = BRIDGE_HIDDEN):
        super().__init__()
        self.d_model = d_model
        self.hidden = hidden
        self.norm = nn.LayerNorm(d_model)
        self.inp = nn.Linear(d_model, hidden)
        self.out = nn.Linear(hidden, d_model)
        with torch.no_grad():
            self.out.weight.mul_(0.5)
            self.out.bias.zero_()
        self.gate = nn.Parameter(torch.full((d_model,), 0.1))
        # Diagnostic d'utilité (non paramétrique, détaché).
        self.register_buffer("utility", torch.zeros(hidden))
        self.register_buffer("utility_steps", torch.tensor(0, dtype=torch.long))
        # CONSOLIDE : méta-plasticité lente par neurone (état, non paramètre).
        self.register_buffer("meta_m", torch.ones(hidden))
        self.register_buffer("prev_out", torch.zeros(d_model, hidden))
        self.use_consolide = False
        # Dernier état normalisé et activations (gardés pour le crédit local éventuel).
        self._last_hn = None
        self._last_act = None
        self.track_grad = False

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        hn = self.norm(h)
        act = F.gelu(self.inp(hn))
        if self.training:
            if self.track_grad:
                hn.retain_grad()
                self._last_hn = hn
            self._last_act = act.detach()
            self._update_utility(act.detach())
        return self.gate * self.out(act)

    @torch.no_grad()
    def _update_utility(self, act: torch.Tensor) -> None:
        # Contribution moyenne par neurone : norme de la colonne de sortie x activation RMS.
        rms = act.float().pow(2).mean(dim=(0, 1)).sqrt()
        wnorm = self.out.weight.detach().norm(dim=0)
        u = wnorm * rms
        if int(self.utility_steps.item()) == 0:
            self.utility.copy_(u)
        else:
            self.utility.mul_(0.99).add_(u, alpha=0.01)
        self.utility_steps += 1

    def param_counts(self) -> dict:
        return {
            "bridge": int(sum(p.numel() for p in self.parameters())),
            "base": BASE_PARAMS,
            "total": int(sum(p.numel() for p in self.parameters())) + BASE_PARAMS,
        }

    def macs_per_token(self) -> dict:
        mat = 2 * self.d_model * self.hidden  # 48*384 + 384*48 = 36 864
        return {
            "bridge_macs": mat,
            "total_macs_per_token": TOTAL_MACS_PER_TOKEN_V7,
            "ratio_vs_v7": 1.0,
        }


class PulseArch(nn.Module):
    """Socle PULSE v7 + pont dense (contrôle ou même architecture pour les bras)."""

    def __init__(self, base: nn.Module, arm: str = "ctrl"):
        super().__init__()
        if arm not in ("ctrl", "bourgeon", "anti", "consolide"):
            raise ValueError(f"bras inconnu: {arm!r}")
        self.arm = arm
        self.base = base
        self.d_model = base.d_model
        self.label_smoothing = LABEL_SMOOTHING
        self.mlp = DenseBridge(self.d_model, BRIDGE_HIDDEN)

    def bridge_params(self) -> list[nn.Parameter]:
        return list(self.mlp.parameters())

    def forward(self, x: torch.Tensor) -> dict:
        h = self.base.emb(x)
        h = h + self.base.memory(h)
        h = h + self.mlp(h)
        ctm = self.base.ctm(h)
        h = h + ctm["latents"][:, -1]
        h = self.base.refine(h, detach_between_steps=True)["out"]
        for k, (branch, gate) in enumerate(zip(self.base.branches, self.base.gates)):
            h = h + gate * branch(self.base.ortho.project_out(h, n_locked=k))
        if self.base.adapter is not None:
            h = h + self.base.adapter(h)
        logits = self.base.head(self.base.norm(h)) + self.base.aux_scale * ctm["logits"].mean(dim=1)
        return {"logits": logits}

    def param_counts(self) -> dict:
        base_n = int(sum(p.numel() for p in self.base.parameters()))
        bridge_n = int(sum(p.numel() for p in self.bridge_params()))
        return {"base": base_n, "bridge": bridge_n, "total": base_n + bridge_n}

    def macs_per_token(self) -> dict:
        return self.mlp.macs_per_token()

    def gates_info(self) -> dict:
        return {
            "mlp_gate_abs_mean": float(self.mlp.gate.detach().abs().mean()),
            "mlp_gate_norm": float(self.mlp.gate.detach().norm()),
        }


def anti_loss(logits: torch.Tensor, y: torch.Tensor, label_smoothing: float,
              margin: float = 0.5, lam: float = 0.1) -> tuple[torch.Tensor, dict]:
    """CE lissée + marge contrastive sur la propre erreur top-1 du modèle.

    Pour chaque jeton t : ŷ_t = argmax_{k != y_t} z_{t,k} (détaché).
    L_anti = moyenne_t relu(z_{t,ŷ_t} - z_{t,y_t} + marge).
    Le gradient pousse z_y vers le haut et z_ŷ vers le bas.
    """
    flat_logits = logits.reshape(-1, logits.shape[-1])
    flat_y = y.reshape(-1)
    ce = F.cross_entropy(flat_logits, flat_y, label_smoothing=label_smoothing)
    with torch.no_grad():
        z = flat_logits.detach()
        z_right = z.gather(-1, flat_y.unsqueeze(-1))
        z_masked = z.clone()
        z_masked.scatter_(-1, flat_y.unsqueeze(-1), float("-inf"))
        z_wrong, wrong_idx = z_masked.max(dim=-1)
        raw_hinge = F.relu(z_wrong - z_right.squeeze(-1) + margin)
    z_r = flat_logits.gather(-1, flat_y.unsqueeze(-1)).squeeze(-1)
    z_w = flat_logits.gather(-1, wrong_idx.unsqueeze(-1)).squeeze(-1)
    hinge = F.relu(z_w - z_r + margin)
    loss_anti = hinge.mean()
    loss = ce + lam * loss_anti
    stats = {
        "ce": float(ce.detach()),
        "hinge_mean": float(loss_anti.detach()),
        "active_fraction": float((raw_hinge > 0).float().mean().detach()),
        "wrong_is_argmax_fraction": float((z_wrong.squeeze(-1) > z_right.squeeze(-1)).float().mean().detach()),
    }
    return loss, stats


def consolide_credit(mlp: DenseBridge, eta_m: float = 0.002, kappa: float = 2.0) -> dict:
    """Met à jour la méta-plasticité lente m_j à partir de la trace éphémère u_j.

    u_j(t) = -<g_j, Δ_j(t-1)> / (||g_j|| ||Δ_j(t-1)|| + eps) ∈ [-1, 1],
    où g_j = ∂L/∂W_out[:,j] et Δ_j(t-1) = dernier pas appliqué à la colonne j.
    m_j ← clamp(m_j + eta_m * tanh(kappa * u_j), 0.5, 1.5).
    Retourne les statistiques du pas (u moyen, écart-type de m).
    """
    g = mlp.out.weight.grad
    if g is None:
        return {"u_mean": 0.0, "m_std": float(mlp.meta_m.std())}
    with torch.no_grad():
        delta = mlp.out.weight.detach() - mlp.prev_out
        gn = g.detach().norm(dim=0)
        dn = delta.norm(dim=0)
        dot = (g.detach() * delta).sum(dim=0)
        u = -dot / (gn * dn + 1e-8)
        u = u.clamp(-1.0, 1.0)
        mlp.meta_m.copy_(torch.clamp(mlp.meta_m + eta_m * torch.tanh(kappa * u), 0.5, 1.5))
        return {
            "u_mean": float(u.mean()), "u_abs_mean": float(u.abs().mean()),
            "m_std": float(mlp.meta_m.std()), "m_min": float(mlp.meta_m.min()),
            "m_max": float(mlp.meta_m.max()),
        }


@torch.no_grad()
def rebirth_neurons(mlp: DenseBridge, opt: torch.optim.Optimizer, k: int,
                    hn_grad: torch.Tensor, noise: float = 0.15) -> dict:
    """Élague les k neurones cachés de plus faible utilité et les renaît alignés gradient.

    - neurones choisis : les k plus faibles U_j (buffer utility).
    - direction de repousse v = -moyenne des gradients de la perte par rapport à LN(h)
      sur le lot courant, normalisée ; v est la direction qui réduit la perte.
    - nouvelle rangée d'entrée w_j alignée sur v (+ petit bruit orthogonal) avec une
      norme égale à la norme moyenne des rangées existantes ; biais 0.
    - colonne de sortie remise à 0 (le neurone renaît silencieux puis est recruté par
      le gradient dès le pas suivant) ; états Adam des lignes/colonnes remis à zéro.
    """
    H = mlp.hidden
    k = int(min(k, H))
    idx = torch.topk(mlp.utility, k, largest=False).indices
    idx_list = [int(i) for i in idx.tolist()]

    if hn_grad is not None:
        g = hn_grad.detach().float().reshape(-1, mlp.d_model).mean(dim=0)
    else:
        g = torch.zeros(mlp.d_model)
    v = -g
    nv = float(v.norm())
    if nv < 1e-12:
        v = torch.randn(mlp.d_model)
    v = v / float(v.norm())

    with torch.no_grad():
        mean_row_norm = mlp.inp.weight.detach().norm(dim=1).mean()
        for j in idx_list:
            r = torch.randn(mlp.d_model)
            r = r - (r @ v) * v
            r = r / (float(r.norm()) + 1e-8)
            w = v + noise * r
            w = w / float(w.norm()) * mean_row_norm
            mlp.inp.weight[j].copy_(w)
            mlp.inp.bias[j].zero_()
            mlp.out.weight[:, j].zero_()
        # Nouvelle utilité : médiane actuelle pour ne pas re-élire aussitôt.
        mlp.utility[idx] = float(mlp.utility.median())

        # Remise à zéro des moments Adam pour les paramètres touchés.
        for p in (mlp.inp.weight, mlp.inp.bias, mlp.out.weight):
            st = opt.state.get(p)
            if st and "exp_avg" in st:
                if p is mlp.inp.weight:
                    st["exp_avg"][idx] = 0
                    st["exp_avg_sq"][idx] = 0
                elif p is mlp.inp.bias:
                    st["exp_avg"][idx] = 0
                    st["exp_avg_sq"][idx] = 0
                elif p is mlp.out.weight:
                    st["exp_avg"][:, idx] = 0
                    st["exp_avg_sq"][:, idx] = 0
    return {"step": int(mlp.utility_steps.item()), "k": k, "indices": idx_list,
            "grad_norm": float(g.norm()), "direction_norm": float(v.norm())}
