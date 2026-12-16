"""Modèles v5 : contrôle socle seul, (b) pont MLP seul, (d) pont MLP dense seul.

- ctrl : socle seul, aucun pont (aucune clé, aucune mémoire, aucun MLP, aucun spécialiste).
- b    : KeyBridge + MemoryBridge + BridgeMLP 48->96->48 (porte scalaire), 0 spécialiste,
         0 banque, 0 routeur (identique au bras b de v4).
- d    : KeyBridge + MemoryBridge + DenseBridgeMLP 48->192->48 (porte vectorielle 48),
         0 spécialiste, 0 banque, 0 routeur (variante c de v4 sans spécialiste).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from v3_model import KeyBridge, MemoryBridge, BridgeMLP


class DenseBridgeMLP(nn.Module):
    """MLP résiduelle plus dense : 48 -> 192 -> 48, porte vectorielle par canal (48)."""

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


class PulseV5(nn.Module):
    def __init__(self, base: nn.Module, seed: int = 0, variant: str = "b"):
        super().__init__()
        assert variant in ("ctrl", "b", "d"), variant
        self.variant = variant
        self.base = base
        self.d_model = base.d_model
        self.key = self.memory = self.mlp = self.spec = None
        if variant != "ctrl":
            self.key = KeyBridge(self.d_model, seed=seed)
            self.memory = MemoryBridge(self.d_model, seed=seed)
            if variant == "d":
                self.mlp = DenseBridgeMLP(self.d_model, hidden=192, seed=seed)
            else:
                self.mlp = BridgeMLP(self.d_model, seed=seed)

    def bridge_params(self) -> list[nn.Parameter]:
        out = []
        for name in ("key", "memory", "mlp"):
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
        r_key, task_probs, key_task_logits = self.key(h)
        h = h + r_key
        h = h + self.memory(h)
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
        return {
            "key_gate": float(self.key.gate.detach()),
            "memory_gate": float(self.memory.gate.detach()),
            "mlp_gate_abs_mean": float(self.mlp.gate.detach().abs().mean()),
            "mlp_gate_norm": float(self.mlp.gate.detach().norm()),
            "mlp_gate_numel": int(self.mlp.gate.numel()),
        }

    def param_groups_counts(self) -> dict:
        def count(mod):
            return int(sum(p.numel() for p in mod.parameters())) if mod is not None else 0

        return {
            "base": count(self.base),
            "key": count(self.key),
            "memory": count(self.memory),
            "mlp": count(self.mlp),
            "spec": count(self.spec),
            "total": int(sum(p.numel() for p in self.parameters())),
        }
