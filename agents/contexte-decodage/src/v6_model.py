"""Modèles v6 : contrôle, ponts MLP (scalaire/vectoriel), ablations clé/mémoire, balayage de taille.

Variantes :
- ctrl      : socle seul (aucun pont).
- b         : clé + mémoire + BridgeMLP 48->96->48 (porte scalaire) — identique au bras b v5.
- d         : clé + mémoire + DenseBridgeMLP 48->192->48 (porte vectorielle 48) — identique au bras d v5.
- d_nokey   : mémoire + DenseBridgeMLP 192, sans clé (donc sans CE_key).
- d_nomem   : clé + DenseBridgeMLP 192, sans mémoire.
- d_mlp     : DenseBridgeMLP 192 seul, sans clé ni mémoire (donc sans CE_key).
- w{h}      : clé + mémoire + DenseBridgeMLP 48->h->48 (porte vectorielle 48), h ∈ {8,16,32,96,384}.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from v3_model import KeyBridge, MemoryBridge, BridgeMLP


class DenseBridgeMLP(nn.Module):
    """MLP résiduelle : 48 -> hidden -> 48, porte vectorielle par canal (48)."""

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


def arm_spec(arm: str) -> dict:
    if arm == "ctrl":
        return {"use_key": False, "use_memory": False, "mlp": None}
    if arm == "b":
        return {"use_key": True, "use_memory": True, "mlp": ("scalar", 96)}
    if arm == "d":
        return {"use_key": True, "use_memory": True, "mlp": ("vector", 192)}
    if arm == "d_nokey":
        return {"use_key": False, "use_memory": True, "mlp": ("vector", 192)}
    if arm == "d_nomem":
        return {"use_key": True, "use_memory": False, "mlp": ("vector", 192)}
    if arm == "d_mlp":
        return {"use_key": False, "use_memory": False, "mlp": ("vector", 192)}
    if arm.startswith("w") and arm[1:].isdigit():
        return {"use_key": True, "use_memory": True, "mlp": ("vector", int(arm[1:]))}
    raise ValueError(f"unknown arm {arm!r}")


class PulseV6(nn.Module):
    def __init__(self, base: nn.Module, seed: int = 0, variant: str = "b"):
        super().__init__()
        spec = arm_spec(variant)
        self.variant = variant
        self.base = base
        self.d_model = base.d_model
        self.key = self.memory = self.mlp = None
        if spec["use_key"]:
            self.key = KeyBridge(self.d_model, seed=seed)
        if spec["use_memory"]:
            self.memory = MemoryBridge(self.d_model, seed=seed)
        if spec["mlp"] is not None:
            kind, hidden = spec["mlp"]
            if kind == "scalar":
                self.mlp = BridgeMLP(self.d_model, hidden=hidden, seed=seed)
            else:
                self.mlp = DenseBridgeMLP(self.d_model, hidden=hidden, seed=seed)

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
        task_probs = key_task_logits = None
        if self.key is not None:
            r_key, task_probs, key_task_logits = self.key(h)
            h = h + r_key
        if self.memory is not None:
            h = h + self.memory(h)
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
        if self.memory is not None:
            info["memory_gate"] = float(self.memory.gate.detach())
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
            "memory": count(self.memory),
            "mlp": count(self.mlp),
            "spec": 0,
            "total": int(sum(p.numel() for p in self.parameters())),
        }
