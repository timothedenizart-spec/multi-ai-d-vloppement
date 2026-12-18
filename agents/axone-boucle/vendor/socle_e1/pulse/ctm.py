"""Module 1/6 — CTM-style continuous-time core with a temporal synchronization state.

Reference idea (Sakana CTM): neuron-level models read a sliding window of their own
history, and the latent state is a matrix ``S`` of weighted dot products between
pairs of neurons:

    S_t = rho * S_{t-1} + (1 - rho) * z_t z_t^T,   rho = exp(-decay) in (0, 1)

``S_t`` is a symmetric, trace-normalized covariance of the activation history. The
synchronization read-out ``S_t z_t`` gives each neuron a signal proportional to how
much it is correlated with the others. Output is produced every tick, so the same
core can be read at several depths (used by E1 generation).

CPU only, no attention, no O(L^2) term: cost is ``O(B * L * d^2)`` per tick.
"""

from __future__ import annotations

import torch
import torch.nn as nn

__all__ = ["NeuronLevelModel", "SynchronizationState", "CTMCore"]

EPS = 1e-6


class NeuronLevelModel(nn.Module):
    """Per-neuron private weights over a sliding window of its own history.

    Each neuron owns ``window`` scalar weights (shared across batch and positions)
    plus one bias. The history tensor has shape ``(B, L, window, d)``.
    """

    def __init__(self, d_model: int, window: int = 4):
        super().__init__()
        if d_model <= 0 or window <= 0:
            raise ValueError("d_model and window must be positive")
        self.d_model = d_model
        self.window = window
        self.in_proj = nn.Linear(d_model, d_model)
        self.history_weight = nn.Parameter(torch.randn(d_model, window) * 0.5)
        self.bias = nn.Parameter(torch.zeros(d_model))

    def forward(self, x: torch.Tensor, history: torch.Tensor) -> torch.Tensor:
        """x: (B, L, d), history: (B, L, window, d) -> pre-activation (B, L, d)."""
        hist = torch.einsum("blwd,dw->bld", history, self.history_weight) / self.window
        return self.in_proj(x) + hist + self.bias


class SynchronizationState(nn.Module):
    """Exponential relaxation of the pairwise neuron synchronization matrix."""

    def __init__(self, init_decay: float = 0.35):
        super().__init__()
        # decay in log-space, kept positive: rho = exp(-softplus(raw))
        self.raw_decay = nn.Parameter(torch.tensor(float(init_decay)).log())

    def decay(self) -> torch.Tensor:
        return torch.exp(-torch.nn.functional.softplus(self.raw_decay))

    def forward(self, z: torch.Tensor, previous: torch.Tensor | None = None):
        """Update ``S`` with ``z`` (B, L, d). Returns (S, rho).

        ``S`` keeps shape (B, L, d, d) and is symmetric with trace ``d`` (normalized).
        """
        d = z.shape[-1]
        outer = z.unsqueeze(-1) * z.unsqueeze(-2)
        if previous is None:
            state = outer
        else:
            rho = self.decay().to(z.dtype)
            state = rho * previous + (1.0 - rho) * outer
        trace = state.diagonal(dim1=-2, dim2=-1).sum(-1) / d
        state = state / (trace.unsqueeze(-1).unsqueeze(-1) + EPS)
        return state, self.decay()


class CTMCore(nn.Module):
    """Continuous-time recurrent core: NLM + synchronization state + per-tick read-out."""

    def __init__(
        self,
        d_model: int = 32,
        n_ticks: int = 4,
        window: int = 4,
        vocab_size: int = 32,
        init_decay: float = 0.35,
    ):
        super().__init__()
        if n_ticks < 1:
            raise ValueError("n_ticks must be >= 1")
        self.d_model = d_model
        self.n_ticks = n_ticks
        self.window = window
        self.vocab_size = vocab_size
        self.nlm = NeuronLevelModel(d_model, window)
        self.sync = SynchronizationState(init_decay)
        self.sync_proj = nn.Linear(d_model, d_model)
        self.post_gate = nn.Linear(d_model, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.readout = nn.Linear(d_model, vocab_size)

    def synchronization_readout(self, state: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        """q = S z / sqrt(d): how strongly each neuron is synchronized with the others."""
        q = torch.einsum("blij,blj->bli", state, z)
        return q / (self.d_model ** 0.5)

    def forward(
        self,
        x: torch.Tensor,
        return_states: bool = False,
        n_ticks: int | None = None,
        use_sync: bool = True,
    ):
        """x: (B, L, d) -> dict with per-tick logits, synchronization states, latents.

        ``n_ticks`` and ``use_sync`` override the construction defaults, so an
        ablation can run the same trained core with more or fewer ticks.
        """
        if x.dim() != 3 or x.shape[-1] != self.d_model:
            raise ValueError(f"expected (B, L, {self.d_model}), got {tuple(x.shape)}")
        ticks = self.n_ticks if n_ticks is None else int(n_ticks)
        if ticks < 1:
            raise ValueError("n_ticks must be >= 1")
        batch, length, d = x.shape
        # tick 0 reads a zero history: no state leaks in from outside the sequence
        history = x.new_zeros(batch, length, self.window, d)
        state = None
        logits, states, latents, decays = [], [], [], []
        for _ in range(ticks):
            z = torch.tanh(self.nlm(x, history))
            history = torch.cat([z.unsqueeze(2), history[:, :, :-1]], dim=2)
            state, rho = self.sync(z, state)
            if use_sync:
                q = self.synchronization_readout(state, z)
                gated = z + torch.sigmoid(self.post_gate(z)) * self.sync_proj(q)
            else:
                gated = z
            h = self.norm(gated)
            logits.append(self.readout(h))
            states.append(state)
            latents.append(h)
            decays.append(rho)
        out = {
            "logits": torch.stack(logits, dim=1),  # (B, ticks, L, vocab)
            "latents": torch.stack(latents, dim=1),
            "synchronization": torch.stack(states, dim=1),  # (B, ticks, L, d, d)
            "decay": torch.stack([d_.expand(batch) for d_ in decays]),
            "final": logits[-1],
        }
        if not return_states:
            out.pop("synchronization")
        return out

    @torch.no_grad()
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())
