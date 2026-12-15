"""E23 — multi-token objective with a learned sentence-boundary signal.

No new recurrent layer.  The trunk is the same d48 PULSE.  Two small learned
pieces are added:
  * four offset codes (4 x d_model = 192 parameters) applied to the same hidden
    state before the shared output head;
  * one boundary vector (d_model = 48 parameters), added to the input embedding
    at the first token of a sentence.

The boundary targets are masked in training, so the loss never asks the model
to predict the first token of a sentence from the previous sentence.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from pulse.model import PULSE


class E23PULSE(nn.Module):
    def __init__(self, base: PULSE, horizons: int = 4):
        super().__init__()
        if horizons < 1:
            raise ValueError("horizons must be positive")
        self.base = base
        self.horizons = int(horizons)
        self.offsets = nn.Parameter(torch.zeros(self.horizons, base.d_model))
        self.boundary = nn.Parameter(torch.zeros(base.d_model))

    def forward(self, x: torch.Tensor, boundary: torch.Tensor | None = None,
                return_aux: bool = False, **kwargs) -> dict:
        h = self.base.emb(x)
        if boundary is not None:
            if boundary.shape != x.shape:
                raise ValueError("boundary mask must have the shape of x")
            h = h + boundary.to(h.dtype).unsqueeze(-1) * self.boundary
        h, aux_logits = self.base.trunk(h, n_ticks=None, n_steps=None,
                                        detach_steps=True)
        if self.base.adapter is not None:
            h = h + self.base.adapter(h)
        logits = []
        for k in range(self.horizons):
            code = self.base.norm(h + self.offsets[k])
            logits.append(self.base.head(code)
                          + self.base.aux_scale * aux_logits)
        stacked = torch.stack(logits, dim=0)
        out = {"logits": stacked[0], "logits4": stacked, "hidden": h}
        if return_aux:
            out["aux_logits"] = aux_logits
        return out

    @torch.no_grad()
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


def head_parameters(d_model: int, horizons: int = 4) -> int:
    """Offset codes only; the boundary vector is counted separately (d_model)."""
    return horizons * d_model
