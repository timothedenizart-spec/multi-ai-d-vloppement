"""Modèles v4 pour trancher MLP seul vs MLP + spécialiste dense.

- arm b : PulseV4 sans spécialiste (0 paramètre spécialiste, pas de banque, pas de routeur).
- arm c : MLP plus dense (48->192->48, porte vectorielle 48) + spécialiste à porte vectorielle 48,
          gain de sortie dense 48 et gain_table 350x10 ; le spécialiste est amplifié (porte init 0.8,
          sortie gagnée par canal) pour irriguer son gradient.
L'arm a reste le checkpoint v3 B_frozen existant (PulseV3 de v3_model.py).
"""
from __future__ import annotations

import math
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common import ROOT
from v3_model import KeyBridge, MemoryBridge, BridgeMLP, SpecialistBridge
from swarm_v2 import SwarmStatic, WIDTH, ACTIVE_LAYERS, NEIGHBORS


class DenseBridgeMLP(nn.Module):
    """MLP résiduelle plus dense : 48 -> 192 -> 48, porte vectorielle par canal (48)."""

    def __init__(self, d_model: int = 48, hidden: int = 192, seed: int = 0):
        super().__init__()
        g = torch.Generator(device="cpu").manual_seed(3_000_003 + int(seed) * 7919)
        self.norm = nn.LayerNorm(d_model)
        self.inp = nn.Linear(d_model, hidden)
        self.out = nn.Linear(hidden, d_model)
        with torch.no_grad():
            self.out.weight.mul_(0.5)
            self.out.bias.zero_()
        self.gate = nn.Parameter(torch.full((d_model,), 0.1))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.gate * self.out(F.gelu(self.inp(self.norm(h))))


class DenseSpecialistBridge(SpecialistBridge):
    """Spécialiste v3 + porte vectorielle 48 + gain de sortie dense 48 + gain_table 350x10."""

    def __init__(self, static: SwarmStatic, d_model: int = 48, qdim: int = 16,
                 seed: int = 0, fixed_proj=None):
        super().__init__(static, d_model=d_model, qdim=qdim, seed=seed, fixed_proj=fixed_proj)
        self.gate_mlp = nn.Sequential(
            nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, d_model)
        )
        with torch.no_grad():
            self.gate_mlp[-1].weight.zero_()
            self.gate_mlp[-1].bias.zero_()
        self.gate_scale = nn.Parameter(torch.tensor(0.8))
        self.out_gain = nn.Parameter(torch.ones(d_model))

    def forward_residual(self, h: torch.Tensor, task_probs: torch.Tensor,
                         mode: str = "learned", enabled: bool = True):
        if not enabled:
            return torch.zeros_like(h), None
        B, L, D = h.shape
        hf = h.reshape(-1, D)
        tp = task_probs.reshape(-1, 10)
        bucket, cand, g50, prox, score, cand_tasks, route_task_logits = self._route(hf, tp, mode)
        temp = F.softplus(self.log_temp) + 0.05
        weights = torch.softmax(score / temp, dim=-1)
        gsel = bucket[:, None].long() * self.width + cand
        src = self.link_src[gsel].long()
        dst = self.link_dst[gsel].long()
        lw = self.link_w[gsel]
        layer_idx = bucket[:, None].long().expand_as(cand_tasks)
        gain = 1.0 + 0.5 * torch.tanh(self.gain_table[layer_idx, cand_tasks])
        w = lw * gain.unsqueeze(-1)
        h_exp = hf.unsqueeze(1).expand(-1, cand.shape[1], -1)
        vals = torch.gather(h_exp, 2, src)
        contrib = vals * w * weights.unsqueeze(-1)
        delta = hf.new_zeros(hf.shape[0], D)
        delta.scatter_add_(1, dst.reshape(hf.shape[0], -1), contrib.reshape(hf.shape[0], -1))
        delta = self.out_mix(delta) * self.out_gain
        gate = self.gate_scale * torch.sigmoid(self.gate_mlp(hf))  # (N,48) porte dense
        return (delta * gate).reshape(B, L, D), route_task_logits


class PulseV4(nn.Module):
    def __init__(self, base: nn.Module, static: SwarmStatic, seed: int = 0, variant: str = "c"):
        super().__init__()
        assert variant in ("b", "c"), variant
        self.variant = variant
        self.base = base
        self.d_model = base.d_model
        self.with_bridges = True
        self.use_key = True
        self.use_memory = True
        self.use_spec = variant != "b"
        self.use_mlp = True
        self.router_mode = "learned"
        self.key = KeyBridge(self.d_model, seed=seed)
        self.memory = MemoryBridge(self.d_model, seed=seed)
        if variant == "c":
            self.mlp = DenseBridgeMLP(self.d_model, hidden=192, seed=seed)
            self.spec = DenseSpecialistBridge(static, d_model=self.d_model, seed=seed) if self.use_spec else None
        else:
            self.mlp = BridgeMLP(self.d_model, seed=seed)
            self.spec = None

    def bridge_params(self):
        out = []
        for name in ("key", "memory", "mlp", "spec"):
            mod = getattr(self, name, None)
            if mod is not None:
                out.extend(list(mod.parameters()))
        return out

    def base_params(self):
        return list(self.base.parameters())

    def bridge_forward(self, h: torch.Tensor):
        B, L, D = h.shape
        r_key, task_probs, key_logits = self.key(h)
        h = h + r_key
        h = h + self.memory(h)
        return h, task_probs, key_logits

    def forward(self, x: torch.Tensor, return_internals: bool = False) -> dict:
        h = self.base.emb(x)
        h = h + self.base.memory(h)
        h, task_probs, key_task_logits = self.bridge_forward(h)
        h_pre_spec = h
        route_task_logits = None
        if self.spec is not None:
            delta, route_task_logits = self.spec.forward_residual(h, task_probs, mode=self.router_mode)
            h = h + delta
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
            out["route_task_logits"] = route_task_logits
            out["hidden_pre_spec"] = h_pre_spec
        return out

    def gates_info(self) -> dict:
        info = {
            "key_gate": float(self.key.gate.detach()),
            "memory_gate": float(self.memory.gate.detach()),
            "mlp_gate_abs_mean": float(self.mlp.gate.detach().abs().mean()),
            "mlp_gate_norm": float(self.mlp.gate.detach().norm()),
            "mlp_gate_numel": int(self.mlp.gate.numel()),
        }
        if self.spec is not None:
            info.update({
                "spec_gate_abs_mean": float(self.spec.gate_scale.detach() * torch.sigmoid(self.spec.gate_mlp(torch.zeros(1, self.d_model))).detach().abs().mean()) if hasattr(self.spec, "out_gain") else float(self.spec.gate_scale.detach()),
                "spec_gate_scale": float(self.spec.gate_scale.detach()),
                "spec_out_gain_abs_mean": float(self.spec.out_gain.detach().abs().mean()) if hasattr(self.spec, "out_gain") else 1.0,
                "spec_gain_abs_mean": float(self.spec.gain_table.detach().abs().mean()),
                "spec_temp": float((F.softplus(self.spec.log_temp) + 0.05).detach()),
                "spec_prox_scale": float(self.spec.prox_scale.detach()),
                "spec_task_scale": float(self.spec.task_scale.detach()),
                "spec_counter_scale": float(self.spec.counter_scale.detach()),
                "spec_out_mix_diag_mean": float(self.spec.out_mix.weight.detach().diag().mean()),
            })
        return info

    def param_groups_counts(self) -> dict:
        def count(mod):
            return int(sum(p.numel() for p in mod.parameters())) if mod is not None else 0
        return {
            "base": count(self.base), "key": count(self.key), "memory": count(self.memory),
            "mlp": count(self.mlp), "spec": count(self.spec) if self.spec is not None else 0,
            "total": int(sum(p.numel() for p in self.parameters())),
        }
