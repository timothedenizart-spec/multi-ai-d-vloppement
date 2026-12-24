"""Couche expérimentale enfichable sur v7 (ls005) — interface x -> delta.

Principe
--------
- Le modèle v7 reste exactement `PulseConfirm(base, arm="ls005")` (pont dense 48->384->48
  GELU + lisseur 0,05). La couche est un module séparé, à part du pont existant.
- Interface d'un mécanisme : `forward(x) -> {"delta": (B, L, d), "aux": scalaire optionnel}`.
  Le delta est multiplié par une porte vectorielle `gate` initialisée à ZÉRO :
  au départ `delta = 0`, donc les logits de `PulseV7Couche(layer=...)` sont identiques
  au bit près à v7 seul.
- Drapeau : `layer="none"` (défaut) appelle directement le forward v7 inchangé ;
  aucune modification du comportement par défaut de v7.
- Emplacements : un mécanisme à la fois. `nab` est branché (routage top-k de neurones,
  spec CONCEPT_NAB). `sursaut`, `vital`, `head`, `memoire_rapide` sont des emplacements
  déclarés avec le même contrat, pas encore branchés.

Coût (convention identique aux rapports v7) : MACs = multiplications-addition linéaires
du forward par jeton, hors biais / LayerNorm / GELU / softmax / top-k ; backward ~2x.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
AGENT = HERE.parent
VENDOR = AGENT / "vendor" / "socle_e1"
V7_SRC = AGENT.parent / "confirmation-v7" / "src"
for _p in (VENDOR, V7_SRC):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from v7_arms import ARMS, DEFAULT_ARM, PulseConfirm  # noqa: E402

SOCLE_PARAMS = 605_538
SOCLE_MACS = 597_955.5
V7_BRIDGE_MACS = 36_864.0
V7_MACS = SOCLE_MACS + V7_BRIDGE_MACS  # 634 819,5

# Emplacements déclarés : un seul mécanisme activé à la fois.
SLOTS = ("none", "nab", "sursaut", "vital", "head", "memoire_rapide")


class ExperimentalLayer(nn.Module):
    """Contrat d'un mécanisme : entrée x, sortie delta (et aux optionnel)."""

    name = "base"

    def forward(self, x: torch.Tensor) -> dict:  # pragma: no cover - interface
        raise NotImplementedError

    def cost(self) -> dict:
        """Paramètres et MACs linéaires / jeton du mécanisme (forward)."""
        raise NotImplementedError


class NABLayer(ExperimentalLayer):
    """NAB : pool de neurones adressés, routage top-k dur (CONCEPT_NAB), porte init 0.

    Différence assumée avec le prototype NAB d'origine : la porte est initialisée à 0
    (et non 0,1) pour garantir l'identité au bit près avec v7 au départ.
    """

    name = "nab"

    def __init__(self, d_model: int = 48, n_neurons: int = 512, top_k: int = 128,
                 aux_weight: float = 0.01, gate_init: float = 0.0):
        super().__init__()
        if top_k < 1 or top_k > n_neurons:
            raise ValueError("top_k must be in [1, n_neurons]")
        self.d_model = int(d_model)
        self.n_neurons = int(n_neurons)
        self.top_k = int(top_k)
        self.aux_weight = float(aux_weight)
        # Même ordre d'initialisation que le prototype NAB (norm, routeur, entrées, sorties,
        # porte) ; constructeur appelé après le pont v7 pour ne pas décaler son tirage RNG.
        self.norm = nn.LayerNorm(self.d_model)
        self.router = nn.Linear(self.d_model, self.n_neurons)
        self.u = nn.Linear(self.d_model, self.n_neurons)
        self.v_weight = nn.Parameter(torch.empty(self.n_neurons, self.d_model))
        self.v_bias = nn.Parameter(torch.zeros(self.d_model))
        bound = 0.5 / math.sqrt(float(self.top_k))
        with torch.no_grad():
            self.v_weight.uniform_(-bound, bound)
        self.gate = nn.Parameter(torch.full((self.d_model,), float(gate_init)))
        self.last_idx: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> dict:
        b, length, d = x.shape
        z = self.norm(x).reshape(-1, d)
        scores = self.router(z)
        top_s, idx = torch.topk(scores, self.top_k, dim=-1)
        w = torch.softmax(top_s, dim=-1) * self.top_k
        u_sel = self.u.weight[idx]
        pre = torch.bmm(u_sel, z.unsqueeze(-1)).squeeze(-1) + self.u.bias[idx]
        act = F.gelu(pre) * w
        v_sel = self.v_weight[idx]
        out = torch.bmm(act.unsqueeze(1), v_sel).squeeze(1) + self.v_bias
        delta = (self.gate * out).reshape(b, length, d)
        with torch.no_grad():
            sel = torch.bincount(idx.reshape(-1), minlength=self.n_neurons).to(scores.dtype)
            f = sel / sel.sum().clamp_min(1.0)
        p_all = torch.softmax(scores, dim=-1).mean(dim=0)
        aux = self.n_neurons * (f * p_all).sum()
        self.last_idx = idx.detach()
        return {"delta": delta, "aux": aux, "idx": idx}

    def cost(self) -> dict:
        d, n, k = self.d_model, self.n_neurons, self.top_k
        return {
            "name": self.name,
            "params": int(sum(p.numel() for p in self.parameters())),
            "params_detail": {
                "norm": 2 * d,
                "router": d * n + n,
                "u_in": d * n + n,
                "v_out": n * d + d,
                "gate": d,
            },
            "macs_per_token": d * n + 2 * k * d,
            "macs_detail": {
                "router": d * n,
                "selected_input": k * d,
                "selected_output": k * d,
            },
            "state_values_per_token": 0,
        }


class SursautSlot(ExperimentalLayer):
    """Emplacement SURSAUT (prédicteur causal d'un pas + 2e passe conditionnelle top-q)."""

    name = "sursaut"

    def __init__(self, d_model: int = 48, **kwargs):
        super().__init__()
        raise NotImplementedError(
            "emplacement SURSAUT déclaré mais non branché dans cette couche ; "
            "contrat attendu : forward(x) -> {'delta': (B,L,d), 'aux': optionnel}"
        )


class VitalSlot(ExperimentalLayer):
    """Emplacement VITAL (vitalité homéostatique + ré-adressage périodique)."""

    name = "vital"

    def __init__(self, d_model: int = 48, **kwargs):
        super().__init__()
        raise NotImplementedError(
            "emplacement VITAL déclaré mais non branché dans cette couche"
        )


class HeadSlot(ExperimentalLayer):
    """Emplacement petite tête (ex. tête auxiliaire ou de concept)."""

    name = "head"

    def __init__(self, d_model: int = 48, **kwargs):
        super().__init__()
        raise NotImplementedError("emplacement petite tête ('head') non branché")


class FastMemorySlot(ExperimentalLayer):
    """Emplacement mémoire rapide (état par séquence, sans poids supplémentaires lourds)."""

    name = "memoire_rapide"

    def __init__(self, d_model: int = 48, **kwargs):
        super().__init__()
        raise NotImplementedError("emplacement mémoire rapide ('memoire_rapide') non branché")


def build_layer(name: str | None, d_model: int = 48, **kwargs) -> ExperimentalLayer | None:
    """Construit le mécanisme demandé. Un seul à la fois ; 'none' désactive la couche."""
    if name in (None, "none"):
        return None
    if name not in SLOTS:
        raise ValueError(f"couche inconnue {name!r} (choix : {SLOTS})")
    if name == "nab":
        return NABLayer(d_model=d_model, **kwargs)
    if name == "sursaut":
        return SursautSlot(d_model=d_model, **kwargs)
    if name == "vital":
        return VitalSlot(d_model=d_model, **kwargs)
    if name == "head":
        return HeadSlot(d_model=d_model, **kwargs)
    if name == "memoire_rapide":
        return FastMemorySlot(d_model=d_model, **kwargs)
    raise ValueError(name)


class PulseV7Couche(nn.Module):
    """v7 (PulseConfirm arm=ls005) + couche expérimentale optionnelle après le pont.

    Drapeau `layer` :
    - "none" : comportement v7 exact (forward délégué à PulseConfirm, inchangé) ;
    - autre  : même forward que v7, avec `h = h + couche(h)` inséré juste après le pont.
    """

    def __init__(self, base: nn.Module, arm: str = DEFAULT_ARM, layer: str = "none",
                 layer_kwargs: dict | None = None, init_seed: int | None = None):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(f"bras v7 inconnu {arm!r} (choix : {ARMS})")
        self.arm = arm
        self.base = base
        self.d_model = base.d_model
        if init_seed is not None:
            torch.manual_seed(int(init_seed))
        self.v7 = PulseConfirm(base, arm=arm)
        self.label_smoothing = self.v7.label_smoothing
        self.layer_name = layer or "none"
        self.layer = build_layer(self.layer_name, d_model=self.d_model,
                                 **(layer_kwargs or {}))

    @property
    def layer_enabled(self) -> bool:
        return self.layer is not None

    def bridge_params(self) -> list[nn.Parameter]:
        params = list(self.v7.bridge_params())
        if self.layer is not None:
            params += list(self.layer.parameters())
        return params

    def layer_params(self) -> list[nn.Parameter]:
        return list(self.layer.parameters()) if self.layer is not None else []

    def base_params(self) -> list[nn.Parameter]:
        return list(self.v7.base_params())

    def forward(self, x: torch.Tensor) -> dict:
        if self.layer is None:
            # Drapeau désactivé : chemin v7 par défaut, inchangé.
            return self.v7(x)
        v = self.v7
        # Même ordre d'opérations que PulseConfirm.forward (v7), avec la couche après le pont.
        h = v.base.emb(x)
        h = h + v.base.memory(h)
        h = h + v.mlp(h)
        lout = self.layer(h)
        h = h + lout["delta"]
        ctm = v.base.ctm(h)
        h = h + ctm["latents"][:, -1]
        h = v.base.refine(h, detach_between_steps=True)["out"]
        for k, (branch, gate) in enumerate(zip(v.base.branches, v.base.gates)):
            h = h + gate * branch(v.base.ortho.project_out(h, n_locked=k))
        if v.base.adapter is not None:
            h = h + v.base.adapter(h)
        logits = v.base.head(v.base.norm(h)) + v.base.aux_scale * ctm["logits"].mean(dim=1)
        out = {"logits": logits}
        if lout.get("aux") is not None:
            out["aux"] = lout["aux"]
        return out

    def param_counts(self) -> dict:
        base_n = int(sum(p.numel() for p in self.base.parameters()))
        bridge_n = int(sum(p.numel() for p in self.v7.bridge_params()))
        layer_n = int(sum(p.numel() for p in self.layer_params()))
        return {"base": base_n, "bridge": bridge_n, "layer": layer_n,
                "total": base_n + bridge_n + layer_n}

    def macs_per_token(self) -> dict:
        v7_cost = self.v7.macs_per_token()
        bridge_macs = float(v7_cost["bridge_macs"])
        layer_cost = self.layer.cost() if self.layer is not None else {
            "name": "none", "params": 0, "macs_per_token": 0, "macs_detail": {}
        }
        layer_macs = float(layer_cost["macs_per_token"])
        total = SOCLE_MACS + bridge_macs + layer_macs
        return {
            "layer_enabled": self.layer is not None,
            "layer_name": self.layer_name,
            "socle_macs": SOCLE_MACS,
            "bridge_macs": bridge_macs,
            "layer_macs": layer_macs,
            "v7_extra_mults": float(v7_cost.get("total_added_mults", 0)),
            "total_macs_per_token": total,
            "ratio_vs_v7": total / V7_MACS,
            "layer_cost": layer_cost,
            "convention": "MACs linéaires forward / jeton, hors biais/norm/activation/softmax/top-k ; backward ~2x",
        }

    def gates_info(self) -> dict:
        info = {"mlp_gate_abs_mean": float(self.v7.mlp.gate.detach().abs().mean()),
                "mlp_gate_norm": float(self.v7.mlp.gate.detach().norm()),
                "mlp_gate_numel": int(self.v7.mlp.gate.numel())}
        if self.layer is not None and hasattr(self.layer, "gate"):
            info["layer_gate_abs_mean"] = float(self.layer.gate.detach().abs().mean())
            info["layer_gate_is_zero"] = bool(torch.count_nonzero(self.layer.gate) == 0)
            info["layer_gate_norm"] = float(self.layer.gate.detach().norm())
        return info
