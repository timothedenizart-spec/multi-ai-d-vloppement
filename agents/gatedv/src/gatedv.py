"""GatedV : SiLU sur les valeurs V de l'attention, derriere un drapeau.

Concept unique : remplacer V par SiLU(V) avant l'agregation par l'attention, sans rien
ajouter d'autre (aucun parametre, aucune autre modification).

Dans le socle P.U.L.S.E. v7, l'attention active est l'attention lineaire DeltaNet de
`pulse.memory.DeltaNetMemory` (le raffineur construit par `make_cfg` est ResidualRefiner,
sans attention). Le drapeau est pose sur `base.memory.delta.gated_v` et, par surete, sur
`base.refine.gated_v` (CrossAttnRefiner) s'il existe un jour. Drapeau desactive par
defaut : le chemin de calcul reste exactement celui de v7.

Enveloppe : `PulseGatedV` = `PulseV7(variant="d_mlp384", label_smoothing=0.05)` (v7 ls005)
avec le drapeau GatedV.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from v7_model import DenseBridgeMLP, PulseV7  # noqa: E402

VARIANT = "d_mlp384"
LABEL_SMOOTHING = 0.05
BASE_PARAMS = 605_538
BRIDGE_PARAMS = 37_440
TOTAL_PARAMS = BASE_PARAMS + BRIDGE_PARAMS  # 642 978
# Convention v7 : MACs linéaires forward / jeton, hors biais/norm/activation/softmax.
V7_TOTAL_MACS = 634_819.5
V7_SOCLE_MACS = 597_955.5
V7_BRIDGE_MACS = 36_864.0
D_MODEL = 48
# SiLU = exp + add + div + mul : 4 opérations élémentaires par élément de V.
# DeltaNet projette V sur d_model = 48 valeurs par jeton (n_heads * d_head = 48).
SILU_OPS_PER_ELEM = 4


class PulseGatedV(nn.Module):
    """v7 ls005 (d_mlp384) + drapeau GatedV (SiLU sur V avant agrégation attention)."""

    def __init__(self, base: nn.Module, seed: int = 0, gatedv: bool = False,
                 label_smoothing: float = LABEL_SMOOTHING):
        super().__init__()
        self.gatedv = bool(gatedv)
        self.v7 = PulseV7(base, seed=seed, variant=VARIANT,
                          label_smoothing=float(label_smoothing))
        self.label_smoothing = self.v7.label_smoothing
        self.d_model = self.v7.d_model
        # Le drapeau ne consomme aucun tirage RNG : sortie et poids initiaux identiques.
        base.memory.delta.gated_v = self.gatedv
        refine = getattr(base, "refine", None)
        if refine is not None and hasattr(refine, "gated_v"):
            refine.gated_v = self.gatedv

    @property
    def base(self) -> nn.Module:
        return self.v7.base

    @property
    def mlp(self) -> nn.Module:
        return self.v7.mlp

    def bridge_params(self) -> list[nn.Parameter]:
        return self.v7.bridge_params()

    def base_params(self) -> list[nn.Parameter]:
        return self.v7.base_params()

    def forward(self, x: torch.Tensor, return_internals: bool = False) -> dict:
        return self.v7(x, return_internals=return_internals)

    def param_counts(self) -> dict:
        base_n = int(sum(p.numel() for p in self.base.parameters()))
        bridge_n = int(sum(p.numel() for p in self.v7.bridge_params()))
        return {"base": base_n, "bridge": bridge_n, "gatedv": 0,
                "total": base_n + bridge_n}

    def macs_per_token(self) -> dict:
        # GatedV n'ajoute aucune multiplication matricielle. Seul le SiLU sur V
        # (48 valeurs par jeton) ajoute des opérations élémentaires.
        extra_ops = D_MODEL * SILU_OPS_PER_ELEM if self.gatedv else 0
        pct = 100.0 * extra_ops / V7_TOTAL_MACS
        return {
            "gatedv": self.gatedv,
            "socle_macs": V7_SOCLE_MACS,
            "bridge_macs": V7_BRIDGE_MACS,
            "v7_linear_macs": V7_TOTAL_MACS,
            "gatedv_linear_macs": 0,
            "gatedv_elementwise_ops": extra_ops,
            "total_linear_macs": V7_TOTAL_MACS,
            "total_with_elementwise": V7_TOTAL_MACS + extra_ops,
            "pct_extra_ops_vs_v7": pct,
            "ratio_vs_v7_linear": 1.0,
            "convention": "MACs linéaires forward / jeton, hors biais/norm/activation/softmax ; "
                          "SiLU compté à 4 ops élémentaires par élément (exp+add+div+mul)",
        }

    def gates_info(self) -> dict:
        return {"gatedv": self.gatedv,
                "delta_gated_v": bool(self.base.memory.delta.gated_v)}
