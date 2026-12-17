"""E17 — objectif segment court : quatre jetons futurs, tête partagée.

Le modèle est le d48 de E16 (605 538 paramètres).  La seule différence avec la
baseline est la tête : quatre codes d'offset appris, ajoutés à l'état caché,
puis la même tête de sortie.  Une passe avant produit donc quatre distributions
pour t+1, t+2, t+3 et t+4 ; la perte est la somme des quatre entropies croisées.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from pulse.model import PULSE


class SegmentPULSE(nn.Module):
    """Shared trunk and shared output head, four learned offset codes."""

    def __init__(self, base: PULSE, horizons: int = 4):
        super().__init__()
        if horizons < 1:
            raise ValueError("horizons must be positive")
        self.base = base
        self.horizons = int(horizons)
        self.offsets = nn.Parameter(torch.zeros(self.horizons, base.d_model))

    def forward(self, x: torch.Tensor) -> dict:
        out = self.base(x, return_aux=True)
        hidden = out["hidden"]
        logits = []
        for k in range(self.horizons):
            code = self.base.norm(hidden + self.offsets[k])
            logits.append(self.base.head(code) + self.base.aux_scale * out["aux_logits"])
        stacked = torch.stack(logits, dim=0)
        # ``logits`` is horizon 1 only: top-1, top-5, generation and forced
        # evaluation stay exactly the same code as for the baseline.
        return {"logits": stacked[0], "logits4": stacked, "hidden": hidden}

    @torch.no_grad()
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())
