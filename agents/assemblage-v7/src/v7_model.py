"""Modèles v7 : meilleur bras du MLP dense (384/512 sans clé ni mémoire) et factoriel clé × CE_key.

Variantes (toutes sans pont mémoire, qui était neutre en v6) :
- ctrl      : socle seul (aucun pont), contrôle.
- d_mlp384  : DenseBridgeMLP 48->384->48 (porte vectorielle 48) seul, sans clé ni mémoire, CE_LM.
- d_mlp512  : DenseBridgeMLP 48->512->48 seul, sans clé ni mémoire, CE_LM.
- k_ce      : MLP dense 384 + module clé (KeyBridge) + CE_key (poids 1) => clé = 1, perte = 1.
- k_noce    : MLP dense 384 + module clé (KeyBridge), SANS CE_key => clé = 1, perte = 0.
- ce_nokey  : MLP dense 384 + simple tête linéaire 48->10 pour CE_key, SANS module clé
              (aucune clé apprise, aucun résidu clé) => clé = 0, perte = 1.
Le quatrième coin du factoriel (clé = 0, perte = 0) est d_mlp384 (déjà dans la tâche 1).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from v3_model import KeyBridge

# Reglage par defaut adopte apres la confirmation v7 : lissage des etiquettes 0,05 dans
# la CE d'entrainement (2 phases), identique au bras ls005. L'evaluation reste en CE non lissee.
LABEL_SMOOTHING = 0.05


class DenseBridgeMLP(nn.Module):
    """MLP résiduelle : 48 -> hidden -> 48, porte vectorielle par canal (48), identique v6."""

    def __init__(self, d_model: int = 48, hidden: int = 192, seed: int = 0):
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

SPECS = {
    "ctrl":     {"mlp": None, "key": False, "key_loss": False, "key_head": False},
    "d_mlp384": {"mlp": 384,  "key": False, "key_loss": False, "key_head": False},
    "d_mlp512": {"mlp": 512,  "key": False, "key_loss": False, "key_head": False},
    "k_ce":     {"mlp": 384,  "key": True,  "key_loss": True,  "key_head": False},
    "k_noce":   {"mlp": 384,  "key": True,  "key_loss": False, "key_head": False},
    "ce_nokey": {"mlp": 384,  "key": False, "key_loss": True,  "key_head": True},
}


class PulseV7(nn.Module):
    def __init__(self, base: nn.Module, seed: int = 0, variant: str = "d_mlp384",
                 label_smoothing: float = LABEL_SMOOTHING):
        super().__init__()
        if variant not in SPECS:
            raise ValueError(f"unknown arm {variant!r}")
        spec = SPECS[variant]
        self.variant = variant
        self.label_smoothing = float(label_smoothing)
        self.base = base
        self.d_model = base.d_model
        self.key_loss = bool(spec["key_loss"]) and variant != "ctrl"
        self.key = self.mlp = self.key_head = None
        if spec["key"]:
            self.key = KeyBridge(self.d_model, seed=seed)
        if spec["key_head"]:
            self.key_head = nn.Linear(self.d_model, 10)
        if spec["mlp"] is not None:
            self.mlp = DenseBridgeMLP(self.d_model, hidden=int(spec["mlp"]), seed=seed)

    def bridge_params(self) -> list[nn.Parameter]:
        out = []
        for name in ("key", "key_head", "mlp"):
            mod = getattr(self, name, None)
            if mod is not None:
                out.extend(list(mod.parameters()))
        return out

    def base_params(self) -> list[nn.Parameter]:
        return list(self.base.parameters())

    def forward(self, x: torch.Tensor, return_internals: bool = False) -> dict:
        if self.variant == "ctrl":
            return {"logits": self.base(x)["logits"]}
        h = self.base.emb(x)
        h = h + self.base.memory(h)
        task_probs = key_task_logits = None
        if self.key is not None:
            r_key, task_probs, key_task_logits = self.key(h)
            h = h + r_key
        elif self.key_head is not None:
            key_task_logits = self.key_head(h)
        if self.mlp is not None:
            h = h + self.mlp(h)
        ctm = self.base.ctm(h)
        h = h + ctm["latents"][:, -1]
        h = self.base.refine(h, detach_between_steps=True)["out"]
        for k, (branch, gate) in enumerate(zip(self.base.branches, self.base.gates)):
            h = h + gate * branch(self.base.ortho.project_out(h, n_locked=k))
        if self.base.adapter is not None:
            h = h + self.base.adapter(h)
        logits = self.base.head(self.base.norm(h)) + self.base.aux_scale * ctm["logits"].mean(dim=1)
        out = {"logits": logits}
        if return_internals:
            out["task_probs"] = task_probs
            out["key_task_logits"] = key_task_logits
            out["route_task_logits"] = None
        return out

    def gates_info(self) -> dict:
        if self.variant == "ctrl":
            return {}
        info = {}
        if self.key is not None:
            info["key_gate"] = float(self.key.gate.detach())
        if self.mlp is not None:
            info["mlp_gate_abs_mean"] = float(self.mlp.gate.detach().abs().mean())
            info["mlp_gate_norm"] = float(self.mlp.gate.detach().norm())
            info["mlp_gate_numel"] = int(self.mlp.gate.numel())
        return info

    def param_groups_counts(self) -> dict:
        def count(mod):
            return int(sum(p.numel() for p in mod.parameters())) if mod is not None else 0

        return {
            "base": count(self.base),
            "key": count(self.key),
            "key_head": count(self.key_head),
            "memory": 0,
            "mlp": count(self.mlp),
            "spec": 0,
            "total": int(sum(p.numel() for p in self.parameters())),
        }
