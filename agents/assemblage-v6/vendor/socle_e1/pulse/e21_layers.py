"""E21 — self-refinement and improved LSTM layers on top of PULSE.

Both layers keep the language model causal.  The central state is a *causal*
weighted average of the backbone states: position t only sees positions <= t.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from pulse.langue import LangueConfig, build_model


class SelfRefinement(nn.Module):
    """Two-pass self-refinement with a causal central state.

    For each pass k:
        h' = h + sigmoid(gate([h; c; h_prev])) * MLP([h; c; h_prev])

    ``c`` is a causal weighted average of the backbone states, projected into
    the model space.  All weights are dedicated to this layer.
    """

    def __init__(self, d_model: int, passes: int = 2, hidden: int | None = None):
        super().__init__()
        if passes < 1:
            raise ValueError("passes must be >= 1")
        self.d_model = d_model
        self.passes = int(passes)
        hidden = int(hidden or d_model)
        self.central_score = nn.Linear(d_model, 1)
        self.central_proj = nn.Linear(d_model, d_model)
        self.norm_in = nn.LayerNorm(d_model)
        self.norm_between = nn.LayerNorm(d_model)
        self.norm_out = nn.LayerNorm(d_model)
        self.gate = nn.Linear(3 * d_model, d_model)
        self.mlp = nn.Sequential(
            nn.Linear(3 * d_model, hidden),
            nn.GELU(),
            nn.Linear(hidden, d_model),
        )

    def central_state(self, h: torch.Tensor) -> torch.Tensor:
        """Causal weighted average of h, projected to model space."""
        scores = self.central_score(h).squeeze(-1)  # (B, L)
        length = h.shape[1]
        causal = torch.triu(torch.ones(1, length, length, dtype=torch.bool,
                                       device=h.device), diagonal=1)
        # scores: (B, Lq), causal mask: (1, Lq, Lk) -> weights (B, Lq, Lk)
        masked = scores.unsqueeze(1).masked_fill(causal, -1e9)
        weights = torch.softmax(masked, dim=-1)
        weighted = (weights.unsqueeze(-1) * h.unsqueeze(1)).sum(dim=2)
        return self.central_proj(weighted)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        if h.dim() != 3 or h.shape[-1] != self.d_model:
            raise ValueError(f"expected (B, L, {self.d_model}), got {tuple(h.shape)}")
        c = self.central_state(h)
        x = self.norm_in(h)
        previous = x
        for k in range(self.passes):
            if k:
                x = self.norm_between(x)
            inp = torch.cat([x, c, previous], dim=-1)
            gate = torch.sigmoid(self.gate(inp))
            updated = x + gate * self.mlp(inp)
            previous = x
            x = updated
        return self.norm_out(x)


class ImprovedLSTM(nn.Module):
    """LSTM block with input/state layer norms and a residual output.

    ``n_cells`` chained passes share the same weights by default.  With
    ``shared_cycle=False`` each pass gets an independent cell.  The reported
    E21 arm uses two shared passes; E22 varies the pass count up to three.
    """

    def __init__(self, d_model: int, shared_cycle: bool = True, n_cells: int = 2):
        super().__init__()
        if n_cells < 1:
            raise ValueError("n_cells must be >= 1")
        self.d_model = d_model
        self.shared_cycle = bool(shared_cycle)
        self.n_cells = int(n_cells)
        cells = [nn.LSTM(d_model, d_model, batch_first=True)]
        if not self.shared_cycle:
            cells.extend(nn.LSTM(d_model, d_model, batch_first=True)
                         for _ in range(self.n_cells - 1))
        self.cells = nn.ModuleList(cells)
        for cell in self.cells:
            # PyTorch gate order is input, forget, cell, output.  Unidirectional
            # LSTM parameters carry the _l0 suffix.
            cell.bias_ih_l0.data[d_model:2 * d_model].fill_(1.0)
            cell.bias_hh_l0.data[d_model:2 * d_model].fill_(1.0)
        self.norm_in = nn.LayerNorm(d_model)
        self.norm_state = nn.LayerNorm(d_model)

    def _cell(self, x: torch.Tensor, cell: nn.LSTM) -> torch.Tensor:
        out, _ = cell(self.norm_in(x))
        out = self.norm_state(out)
        return x + out  # residual output connection

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        if h.dim() != 3 or h.shape[-1] != self.d_model:
            raise ValueError(f"expected (B, L, {self.d_model}), got {tuple(h.shape)}")
        # Chained cells.  Shared weights use the same module for every pass.
        x = h
        for k in range(self.n_cells):
            x = self._cell(x, self.cells[0] if self.shared_cycle else self.cells[k])
        return x


class E21PULSE(nn.Module):
    """PULSE with an optional self-refinement layer and an LSTM recurrent core."""

    def __init__(self, base: nn.Module, *, self_refine: bool = False,
                 improved_lstm: bool = False, shared_cycle: bool = True,
                 passes: int = 2, n_cells: int = 2):
        super().__init__()
        self.base = base
        self.use_self_refine = bool(self_refine)
        self.use_improved_lstm = bool(improved_lstm)
        self.shared_cycle = bool(shared_cycle)
        self.passes = int(passes)
        if self.use_improved_lstm:
            self.lstm = ImprovedLSTM(base.d_model, shared_cycle=shared_cycle,
                                     n_cells=n_cells)
            # The CTM is replaced, not stacked.  Dropping it from the module
            # tree also removes its parameters from the count and the state dict.
            base.ctm = nn.Identity()
        if self.use_self_refine:
            self.self_refinement = SelfRefinement(base.d_model, passes=passes)

    def forward(self, x: torch.Tensor, return_aux: bool = False, **kwargs) -> dict:
        if self.use_improved_lstm:
            h = self.base.emb(x)
            h = h + self.base.memory(h)
            h = h + self.lstm(h)
            h = self.base.refine(h, n_steps=None, detach_between_steps=True)["out"]
            for k, (branch, gate) in enumerate(zip(self.base.branches, self.base.gates)):
                h = h + gate * branch(self.base.ortho.project_out(h, n_locked=k))
            aux = None
        else:
            h, aux = self.base.trunk(self.base.emb(x), n_steps=None,
                                     detach_steps=True)
        if self.base.adapter is not None:
            h = h + self.base.adapter(h)
        if self.use_self_refine:
            h = self.self_refinement(h)
        logits = self.base.head(self.base.norm(h))
        if aux is not None:
            logits = logits + self.base.aux_scale * aux
        out = {"logits": logits}
        if return_aux:
            out["hidden"] = h
        return out

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


def build_e21_model(cfg: LangueConfig, *, self_refine: bool, improved_lstm: bool,
                    shared_cycle: bool = True, passes: int = 2,
                    n_cells: int = 2) -> E21PULSE:
    base = build_model(cfg)
    return E21PULSE(base, self_refine=self_refine, improved_lstm=improved_lstm,
                    shared_cycle=shared_cycle, passes=passes, n_cells=n_cells)
