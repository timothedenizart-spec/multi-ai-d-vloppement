"""Ponts pour l'invention : contrôle dense (identique sprint-ponts/v7) et NAB.

NAB — Neuron-Address Bridge : pool de N neurones (défaut 512), chacun avec une adresse
de routage apprise, des poids d'entrée u_j et de sortie v_j. Chaque jeton sélectionne
top_k=128 neurones et ne calcule que ceux-là (ramassage gather).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class DenseBridgeMLP(nn.Module):
    """MLP résiduel 48 -> hidden -> 48, porte vectorielle statique 48 (identique v7)."""

    def __init__(self, d_model: int = 48, hidden: int = 384):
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

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.gate * self.out(F.gelu(self.inp(self.norm(h))))


class NeuronAddressBridge(nn.Module):
    """Pool de neurones adressés, routage top-k dur, calcul seulement des neurones actifs."""

    def __init__(self, d_model: int = 48, n_neurons: int = 512, top_k: int = 128,
                 aux_weight: float = 0.01):
        super().__init__()
        if top_k < 1 or top_k > n_neurons:
            raise ValueError("top_k must be in [1, n_neurons]")
        self.d_model = d_model
        self.n_neurons = int(n_neurons)
        self.top_k = int(top_k)
        self.aux_weight = float(aux_weight)
        # Ordre d'initialisation : norme, routeur, entrées neurones, sorties neurones, porte.
        self.norm = nn.LayerNorm(d_model)
        self.router = nn.Linear(d_model, self.n_neurons)
        self.u = nn.Linear(d_model, self.n_neurons)
        self.v_weight = nn.Parameter(torch.empty(self.n_neurons, d_model))
        self.v_bias = nn.Parameter(torch.zeros(d_model))
        # Échelle de sortie calée sur un MLP dense de largeur top_k (mêmes poids initiaux
        # que le contrôle 384 × 0,5, ramenés à k unités actives).
        bound = 0.5 / math.sqrt(float(self.top_k))
        with torch.no_grad():
            self.v_weight.uniform_(-bound, bound)
        self.gate = nn.Parameter(torch.full((d_model,), 0.1))
        self.last_idx: torch.Tensor | None = None

    def forward(self, h: torch.Tensor) -> dict:
        b, length, d = h.shape
        z = self.norm(h).reshape(-1, d)                 # (BT, d)
        scores = self.router(z)                          # (BT, N)
        top_s, idx = torch.topk(scores, self.top_k, dim=-1)   # (BT, k)
        w = torch.softmax(top_s, dim=-1) * self.top_k    # (BT, k), moyenne ~1
        u_sel = self.u.weight[idx]                       # (BT, k, d)
        pre = torch.bmm(u_sel, z.unsqueeze(-1)).squeeze(-1) + self.u.bias[idx]
        act = F.gelu(pre) * w                            # (BT, k)
        v_sel = self.v_weight[idx]                       # (BT, k, d)
        out = torch.bmm(act.unsqueeze(1), v_sel).squeeze(1) + self.v_bias
        delta = (self.gate * out).reshape(b, length, d)

        with torch.no_grad():
            sel = torch.bincount(idx.reshape(-1), minlength=self.n_neurons).to(scores.dtype)
            f = sel / sel.sum().clamp_min(1.0)
        p_all = torch.softmax(scores, dim=-1).mean(dim=0)
        aux = self.n_neurons * (f * p_all).sum()
        self.last_idx = idx.detach()
        return {"delta": delta, "aux": aux, "idx": idx}


class PulseBridge(nn.Module):
    """Socle figé + un pont (NAB ou dense), même ordre de forward que PulseSprint/v7."""

    def __init__(self, base: nn.Module, variant: str = "nab", hidden: int = 384,
                 n_neurons: int = 512, top_k: int = 128, aux_weight: float = 0.01):
        super().__init__()
        if variant not in ("nab", "dense"):
            raise ValueError(f"unknown variant {variant!r}")
        self.variant = variant
        self.base = base
        self.d_model = base.d_model
        if variant == "nab":
            self.bridge = NeuronAddressBridge(self.d_model, n_neurons=n_neurons,
                                              top_k=top_k, aux_weight=aux_weight)
            self.mlp = None
        else:
            self.bridge = None
            self.mlp = DenseBridgeMLP(self.d_model, hidden=hidden)

    def bridge_params(self) -> list[nn.Parameter]:
        mod = self.bridge if self.bridge is not None else self.mlp
        return list(mod.parameters())

    def base_params(self) -> list[nn.Parameter]:
        return list(self.base.parameters())

    def forward(self, x: torch.Tensor) -> dict:
        h = self.base.emb(x)
        h = h + self.base.memory(h)
        aux = None
        if self.bridge is not None:
            out = self.bridge(h)
            h = h + out["delta"]
            aux = out["aux"]
        else:
            h = h + self.mlp(h)
        ctm = self.base.ctm(h)
        h = h + ctm["latents"][:, -1]
        h = self.base.refine(h, detach_between_steps=True)["out"]
        for k, (branch, gate) in enumerate(zip(self.base.branches, self.base.gates)):
            h = h + gate * branch(self.base.ortho.project_out(h, n_locked=k))
        if self.base.adapter is not None:
            h = h + self.base.adapter(h)
        logits = self.base.head(self.base.norm(h)) + self.base.aux_scale * ctm["logits"].mean(dim=1)
        res = {"logits": logits}
        if aux is not None:
            res["aux"] = aux
        return res

    def param_counts(self) -> dict:
        base_n = int(sum(p.numel() for p in self.base.parameters()))
        if self.bridge is not None:
            mod_n = int(sum(p.numel() for p in self.bridge.parameters()))
            detail = {"bridge": mod_n}
        else:
            mod_n = int(sum(p.numel() for p in self.mlp.parameters()))
            detail = {"mlp": mod_n}
        return {**{"base": base_n}, **detail, "total": base_n + mod_n}

    def gates_info(self) -> dict:
        if self.bridge is not None:
            return {"variant": self.variant, "nab_gate_abs_mean": float(self.bridge.gate.detach().abs().mean())}
        return {"variant": self.variant, "mlp_gate_abs_mean": float(self.mlp.gate.detach().abs().mean())}
