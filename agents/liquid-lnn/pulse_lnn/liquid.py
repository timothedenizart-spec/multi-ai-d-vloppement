"""Module liquide à temps continu (LTC simplifié / CfC fermé) — PyTorch CPU.

Idée : un état latent `z` évolue en temps continu. La constante de temps est une
SORTIE APPRISE qui dépend de l'entrée (`tau = softplus(W_tau x + b_tau)`), donc le
module peut intégrer lentement ou vite selon le token courant. L'intégration se fait
sur `n_inner` pas internes par pas de séquence (Euler explicite sur une dynamique
linéairement amortie), ce qui rend le module strictement causal : à l'instant t il ne
voit que `x_{<=t}`.

Dynamique par pas interne :
    tau   = softplus(W_t x + b_t) + tau_min          (constante de temps, secondes logiques)
    gate  = sigmoid(W_g x + U_g z + b_g)             (mélange entrée / état)
    target = tanh(W_h x + U_h z + b_h)               (cible instantanée)
    z <- z + (dt / (tau + dt)) * (gate * target - z)  (pas d'Euler stable, facteur <= 1)

`dt / (tau + dt) < 1` garantit la stabilité : c'est une moyenne convexe entre `z` et
la cible. Testé dans tests/test_lnn.py (intégration interne stable, pas de fuite du futur).
"""

from __future__ import annotations

import torch
import torch.nn as nn


class LiquidCell(nn.Module):
    def __init__(self, in_dim: int, units: int, n_inner: int = 3, dt: float = 1.0,
                 tau_min: float = 0.05):
        super().__init__()
        self.in_dim = in_dim
        self.units = units
        self.n_inner = n_inner
        self.dt = dt
        self.tau_min = tau_min
        # projection fusionnée : tau | gate | cible (même nombre de paramètres, 1 matmul)
        self.proj = nn.Linear(in_dim + units, 3 * units)
        nn.init.constant_(self.proj.weight[:units], 0.1)      # bloc tau
        nn.init.zeros_(self.proj.bias[:units])

    def init_state(self, batch: int, device=None) -> torch.Tensor:
        return torch.zeros(batch, self.units, device=device)

    def forward(self, x: torch.Tensor, state: torch.Tensor | None = None,
                return_internals: bool = False):
        """x: (B, T, in_dim) → (B, T, units), état final."""
        B, T, _ = x.shape
        z = self.init_state(B, x.device) if state is None else state
        outs = []
        taus, gates = [], []
        u = self.units
        for t in range(T):
            xt = x[:, t]
            for _ in range(self.n_inner):
                out = self.proj(torch.cat([xt, z], dim=-1))
                tau = nn.functional.softplus(out[:, :u]) + self.tau_min
                gate = torch.sigmoid(out[:, u:2 * u])
                target = torch.tanh(out[:, 2 * u:])
                alpha = self.dt / (tau + self.dt)
                z = z + alpha * (gate * target - z)
            outs.append(z)
            taus.append(tau)
            gates.append(gate)
        out = torch.stack(outs, dim=1)
        if return_internals:
            return out, z, torch.stack(taus, dim=1), torch.stack(gates, dim=1)
        return out, z
