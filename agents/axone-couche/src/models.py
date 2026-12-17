"""Enveloppes P.U.L.S.E. pour le banc de comparaison : contrôle, référence v6, couche AXONE."""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

SRC = Path(__file__).resolve().parent
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
from axone_layer import AxoneBridge, AxoneConfig  # noqa: E402


class DenseBridgeMLP(nn.Module):
    """Pont MLP dense 48 -> hidden -> 48, porte vectorielle 0.1 (référence v6, torch.full)."""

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


class PulseCtrl(nn.Module):
    def __init__(self, base: nn.Module):
        super().__init__()
        self.base = base

    def forward(self, x: torch.Tensor, return_internals: bool = False) -> dict:
        out = {"logits": self.base(x)["logits"]}
        return out

    def bridge_params(self):
        return []

    def param_groups_counts(self) -> dict:
        n = int(sum(p.numel() for p in self.base.parameters()))
        return {"base": n, "bridge": 0, "total": n}


class PulseRefV6(nn.Module):
    """Référence v6 retenue (étape 10) : pont MLP dense 384 seul, sans clé ni mémoire."""

    def __init__(self, base: nn.Module, hidden: int = 384, seed: int = 0):
        super().__init__()
        self.base = base
        self.d_model = base.d_model
        self.mlp = DenseBridgeMLP(self.d_model, hidden=hidden, seed=seed)

    def bridge_params(self):
        return list(self.mlp.parameters())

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

    def gates_info(self) -> dict:
        return {
            "mlp_gate_abs_mean": float(self.mlp.gate.detach().abs().mean()),
            "mlp_gate_norm": float(self.mlp.gate.detach().norm()),
            "mlp_gate_numel": int(self.mlp.gate.numel()),
        }

    def param_groups_counts(self) -> dict:
        nb = int(sum(p.numel() for p in self.base.parameters()))
        nm = int(sum(p.numel() for p in self.mlp.parameters()))
        return {"base": nb, "bridge": nm, "total": nb + nm}


class PulseAxone(nn.Module):
    """Socle P.U.L.S.E. + couche AXONE dans l'état caché (logits jamais modifiés directement)."""

    def __init__(self, base: nn.Module, seed: int = 0, cfg: AxoneConfig | None = None,
                 main_addrs=None, variant: str = "axone"):
        super().__init__()
        self.base = base
        self.d_model = base.d_model
        self.variant = variant
        cfg = cfg or AxoneConfig()
        if variant == "axone_noroute":
            cfg.use_routing = False
        elif variant == "axone_noexp":
            cfg.use_experts = False
        elif variant == "axone_nomain":
            cfg.use_main = False
        elif variant == "axone_noaux":
            cfg.use_aux = False
            cfg.aux_weight = 0.0
        elif variant == "axone_ng2":
            cfg.max_ngram = 2
        elif variant == "axone_noroutenoexp":
            cfg.use_routing = False
            cfg.use_experts = False
        self.cfg = cfg
        self.bridge = AxoneBridge(d_model=self.d_model, vocab_size=1024, seed=seed,
                                  cfg=cfg, main_addrs=main_addrs)

    def bridge_params(self):
        return list(self.bridge.parameters())

    def sparse_tables(self):
        return [t for t in (self.bridge.main_table, self.bridge.expert_table) if t is not None]

    def dense_bridge_params(self):
        names = {"W_main", "W_exp", "gate", "aux_head"}
        return [p for n, p in self.bridge.named_parameters() if n.split(".")[0] in names]

    def forward(self, x: torch.Tensor, return_internals: bool = False,
                collect_stats: bool = False) -> dict:
        h = self.base.emb(x)
        h = h + self.base.memory(h)
        h, info = self.bridge(x, h, collect_stats=collect_stats)
        ctm = self.base.ctm(h)
        h = h + ctm["latents"][:, -1]
        h = self.base.refine(h, detach_between_steps=True)["out"]
        for k, (branch, gate) in enumerate(zip(self.base.branches, self.base.gates)):
            h = h + gate * branch(self.base.ortho.project_out(h, n_locked=k))
        if self.base.adapter is not None:
            h = h + self.base.adapter(h)
        logits = self.base.head(self.base.norm(h)) + self.base.aux_scale * ctm["logits"].mean(dim=1)
        out = {"logits": logits}
        if return_internals or collect_stats:
            out["aux_logits"] = info.get("aux_logits")
            out["routing"] = info.get("routing", {})
        return out

    def gates_info(self) -> dict:
        return self.bridge.stats()

    def param_groups_counts(self) -> dict:
        nb = int(sum(p.numel() for p in self.base.parameters()))
        sparse = 0
        for t in self.sparse_tables():
            sparse += int(t.numel())
        dense = int(sum(p.numel() for p in self.dense_bridge_params()))
        return {
            "base": nb,
            "bridge_sparse_materialized": sparse,
            "bridge_dense": dense,
            "bridge": sparse + dense,
            "total": nb + sparse + dense,
            "main_rows": int(self.bridge.main_addrs.size),
            "expert_rows": int(self.bridge.expert_touched.numel()),
        }
