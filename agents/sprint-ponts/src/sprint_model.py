"""Sprint ponts : variantes légères du pont MLP dense 48 -> 384 -> 48.

Variantes (toutes sans clé ni mémoire, CE_LM seule, même socle que v7) :
- base384      : contrôle, DenseBridgeMLP v7 (LayerNorm avant, GELU, porte statique 48).
- dynamic_gate : même MLP, porte vectorielle dépendante de l'entrée :
                 g(h) = sigmoid(W_g * norm(h) + b_g), b_g initialisé à logit(0.1).
                 Coût ajouté : 48*48 + 48 = 2 352 paramètres.
- postnorm     : même MLP, LayerNorm ajouté sur la sortie du MLP avant la porte
                 (normalisation après le pont). Coût ajouté : 2*48 = 96 paramètres.
- silu         : même MLP, activation SiLU au lieu de GELU (aucun paramètre ajouté).
- dual         : deux ponts MLP en parallèle de tailles différentes (384 puis 96),
                 sorties sommées : gate_l*delta_l + gate_s*delta_s. Coût : +9 504 paramètres.
- dual_postnorm: combinaison dual + postnorm (LayerNorm de sortie sur les deux ponts).
- mlp480       : MLP unique 48->480->48 (contrôle de capacité, 46 752 p de pont vs 46 944
                 pour dual ; -192 p, -0,4 %).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class DenseBridgeMLP(nn.Module):
    """MLP résiduel 48 -> hidden -> 48, porte vectorielle statique 48 (identique v7)."""

    def __init__(self, d_model: int = 48, hidden: int = 384, variant: str = "base384"):
        super().__init__()
        if variant not in ("base384", "dynamic_gate", "postnorm", "silu"):
            raise ValueError(f"unknown mlp variant {variant!r}")
        self.variant = variant
        self.norm = nn.LayerNorm(d_model)
        self.inp = nn.Linear(d_model, hidden)
        self.out = nn.Linear(hidden, d_model)
        with torch.no_grad():
            self.out.weight.mul_(0.5)
            self.out.bias.zero_()
        if variant == "dynamic_gate":
            self.gate_proj = nn.Linear(d_model, d_model)
            with torch.no_grad():
                nn.init.zeros_(self.gate_proj.weight)
                self.gate_proj.bias.fill_(math.log(0.1 / 0.9))
            self.gate = None
        else:
            self.gate = nn.Parameter(torch.full((d_model,), 0.1))
            self.gate_proj = None
        if variant == "postnorm":
            self.out_norm = nn.LayerNorm(d_model)
        else:
            self.out_norm = None

    def act(self, x: torch.Tensor) -> torch.Tensor:
        if self.variant == "silu":
            return F.silu(x)
        return F.gelu(x)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        hn = self.norm(h)
        delta = self.out(self.act(self.inp(hn)))
        if self.out_norm is not None:
            delta = self.out_norm(delta)
        if self.gate_proj is not None:
            gate = torch.sigmoid(self.gate_proj(hn))
        else:
            gate = self.gate
        return gate * delta


class PulseSprint(nn.Module):
    """Socle PULSE figé + un pont MLP dense, même ordre que le bras d_mlp384 de v7."""

    def __init__(self, base: nn.Module, variant: str = "base384", hidden: int = 384):
        super().__init__()
        self.variant = variant
        self.base = base
        self.d_model = base.d_model
        if variant == "mlp480":
            self.mlp = DenseBridgeMLP(self.d_model, hidden=480, variant="base384")
            self.mlp_small = None
        elif variant in ("dual", "dual_postnorm"):
            # grand pont d'abord (init identique à base384), petit pont 96 ensuite
            sub = "postnorm" if variant == "dual_postnorm" else "base384"
            self.mlp = DenseBridgeMLP(self.d_model, hidden=hidden, variant=sub)
            self.mlp_small = DenseBridgeMLP(self.d_model, hidden=96, variant=sub)
        else:
            self.mlp = DenseBridgeMLP(self.d_model, hidden=hidden, variant=variant)
            self.mlp_small = None

    def bridge_params(self) -> list[nn.Parameter]:
        out = list(self.mlp.parameters())
        if self.mlp_small is not None:
            out.extend(self.mlp_small.parameters())
        return out

    def forward(self, x: torch.Tensor) -> dict:
        h = self.base.emb(x)
        h = h + self.base.memory(h)
        h = h + self.mlp(h)
        if self.mlp_small is not None:
            h = h + self.mlp_small(h)
        ctm = self.base.ctm(h)
        h = h + ctm["latents"][:, -1]
        h = self.base.refine(h, detach_between_steps=True)["out"]
        for k, (branch, gate) in enumerate(zip(self.base.branches, self.base.gates)):
            h = h + gate * branch(self.base.ortho.project_out(h, n_locked=k))
        if self.base.adapter is not None:
            h = h + self.base.adapter(h)
        logits = self.base.head(self.base.norm(h)) + self.base.aux_scale * ctm["logits"].mean(dim=1)
        return {"logits": logits}

    def gates_info(self) -> dict:
        info = {"variant": self.variant}
        if self.mlp.gate is not None:
            g = self.mlp.gate.detach()
            info["mlp_gate_abs_mean"] = float(g.abs().mean())
            info["mlp_gate_norm"] = float(g.norm())
        else:
            w = self.mlp.gate_proj.weight.detach()
            b = self.mlp.gate_proj.bias.detach()
            info["gate_proj_weight_norm"] = float(w.norm())
            info["gate_proj_bias_mean"] = float(b.mean())
        return info

    def param_counts(self) -> dict:
        base = int(sum(p.numel() for p in self.base.parameters()))
        mlp = int(sum(p.numel() for p in self.bridge_params()))
        return {"base": base, "mlp": mlp, "total": base + mlp}
