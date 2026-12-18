"""Reference v6 (d) : socle P.U.L.S.E. + pont MLP dense 384 (copie de axone-couche)."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DenseBridgeMLP(nn.Module):
    """Pont MLP dense 48 -> hidden -> 48, porte vectorielle 0.1 (cf. assemblage-v6)."""

    def __init__(self, d_model: int = 48, hidden: int = 384, seed: int = 0):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.inp = nn.Linear(d_model, hidden)
        self.out = nn.Linear(hidden, d_model)
        with torch.no_grad():
            self.out.weight.mul_(0.5)
            self.out.bias.zero_()
        self.gate = nn.Parameter(torch.full((d_model,), 0.1))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.gate * self.out(F.gelu(self.inp(self.norm(h))))


class PulseRefV6(nn.Module):
    """Reference v6 retenue (etape 10) : pont MLP dense 384 seul, sans cle ni memoire."""

    def __init__(self, base: nn.Module, hidden: int = 384, seed: int = 0):
        super().__init__()
        self.base = base
        self.d_model = base.d_model
        self.mlp = DenseBridgeMLP(self.d_model, hidden=hidden, seed=seed)

    def forward(self, x: torch.Tensor, return_internals: bool = False) -> dict:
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

    def param_groups_counts(self) -> dict:
        nb = int(sum(p.numel() for p in self.base.parameters()))
        nm = int(sum(p.numel() for p in self.mlp.parameters()))
        return {"base": nb, "bridge": nm, "total": nb + nm}
