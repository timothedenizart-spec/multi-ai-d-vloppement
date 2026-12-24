"""Module 2/6 — iterative refinement loop in the spirit of TRM / HRM.

Idea: do not stack 100 physical layers. Iterate a small block many times:

    z_{k+1} = (1 - damp) * z_k + damp * step_fn(z_k, ctx)

The gradient is the "one-step approximation": between two iterations the state is
detached, so backpropagation only crosses the last step (memory O(1) in depth).
A single ``GRURefiner`` block therefore reaches an effective depth of ``n_steps``.
"""

from __future__ import annotations

import torch
import torch.nn as nn

__all__ = ["RefinementLoop", "GRURefiner", "ResidualRefiner", "CrossAttnRefiner"]


class RefinementLoop(nn.Module):
    """Damped fixed-point iteration around a small ``step_fn`` block."""

    def __init__(self, step_fn: nn.Module, n_steps: int = 8, damp: float = 0.5):
        super().__init__()
        if n_steps < 1:
            raise ValueError("n_steps must be >= 1")
        if not 0.0 < damp <= 1.0:
            raise ValueError("damp must be in (0, 1]")
        self.step_fn = step_fn
        self.n_steps = n_steps
        self.damp = damp

    def forward(
        self,
        z0: torch.Tensor,
        ctx: torch.Tensor | None = None,
        detach_between_steps: bool = True,
        return_trajectory: bool = False,
        n_steps: int | None = None,
    ) -> dict:
        """Return {'final', 'trajectory'}.

        ``detach_between_steps=True`` cuts the graph between iterations: the
        gradient crosses exactly one step (the last one).
        """
        steps = self.n_steps if n_steps is None else int(n_steps)
        if steps < 1:
            raise ValueError("n_steps must be >= 1")
        z = z0
        trajectory = []
        for k in range(steps):
            last = k == steps - 1
            inp = z if (last or not detach_between_steps) else z.detach()
            z_next = self.step_fn(inp, ctx)
            z = (1.0 - self.damp) * inp + self.damp * z_next
            trajectory.append(z)
        out = {"final": z}
        if return_trajectory:
            out["trajectory"] = trajectory
        return out


class ResidualRefiner(nn.Module):
    """Non-contractive refinement: persistent auxiliary state, normalized residual.

    The GRU version above collapses to a fixed point in two steps (cosine between
    consecutive states 0.998). Here each step adds a vector of constant norm and
    there is no forget gate:

        a_{k+1} = a_k + gain * tanh(W_s z_k + W_a a_k + ctx)
        z_{k+1} = z_k + scale * normalize(W_o tanh(...))

    The auxiliary state ``a`` is never reset, so the steps keep moving instead of
    shrinking to zero.
    """

    def __init__(self, d_model: int = 32, hidden: int | None = None, n_steps: int = 8):
        super().__init__()
        hidden = int(hidden or 2 * d_model)
        self.d_model = d_model
        self.hidden = hidden
        self.blocks = 1
        self.n_steps = int(n_steps)
        self.inp = nn.Linear(d_model, hidden)
        self.state_proj = nn.Linear(d_model, hidden)
        self.aux_proj = nn.Linear(hidden, hidden, bias=False)
        self.out = nn.Linear(hidden, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.step_scale = nn.Parameter(torch.tensor(0.7))
        self.aux_gain = nn.Parameter(torch.tensor(0.3))
        # each step gets its own learned index vector: without it the residual
        # direction freezes and the loop becomes a fixed point again
        self.max_steps = 16
        self.step_bias = nn.Embedding(self.max_steps, hidden)
        nn.init.normal_(self.step_bias.weight, std=0.5)

    @property
    def effective_depth(self) -> int:
        return self.blocks * self.n_steps

    def forward(
        self,
        x: torch.Tensor,
        detach_between_steps: bool = True,
        return_trajectory: bool = False,
        n_steps: int | None = None,
    ) -> dict:
        """x: (B, L, d_model) -> {'out': (B, L, d_model), 'trajectory': [...]}."""
        if x.dim() != 3 or x.shape[-1] != self.d_model:
            raise ValueError(f"expected (B, L, {self.d_model}), got {tuple(x.shape)}")
        steps = self.n_steps if n_steps is None else int(n_steps)
        if steps < 1:
            raise ValueError("n_steps must be >= 1")
        shape = x.shape
        flat = x.reshape(-1, self.d_model)
        ctx = torch.tanh(self.inp(flat))
        state = flat
        aux = torch.zeros_like(ctx)
        trajectory = []
        for k in range(steps):
            last = k == steps - 1
            src = state if (last or not detach_between_steps) else state.detach()
            bias = self.step_bias.weight[k % self.max_steps]
            cand = torch.tanh(self.state_proj(src) + self.aux_proj(aux) + ctx + bias)
            aux = aux + self.aux_gain * cand  # persistent, no gate that erases it
            step = torch.nn.functional.normalize(self.out(cand), dim=-1)
            # normalized residual: the state turns on the unit sphere instead of
            # shrinking into a fixed point; the angle per step stays constant
            state = torch.nn.functional.normalize(state + self.step_scale * step, dim=-1)
            trajectory.append(state)
        # keep the input signal in the output: a pure unit state erases the scale
        result = {"out": self.norm(flat + state).reshape(shape)}
        if return_trajectory:
            result["trajectory"] = [z.reshape(shape) for z in trajectory]
        return result

    @torch.no_grad()
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


class CrossAttnRefiner(nn.Module):
    """Refinement that re-reads the frozen input at every step.

    Each iteration builds the state again from a causal cross-attention over the
    input plus the current step vector. The state is never fed back alone:

        q_k = W_q z_k + e_k
        cand_k = tanh(attn(q_k, K_in, V_in) + W_s z_k + W_a a_k + e_k)
        a_{k+1} = a_k + cand_k                     (no forget gate)
        z_{k+1} = normalize(z_k + scale * normalize(W_o cand_k))

    ``e_k`` is a learned per-step vector, so the steps cannot all become the same
    constant. The causal mask over positions keeps the mechanism usable during
    free generation.
    """

    def __init__(self, d_model: int = 32, hidden: int | None = None, n_steps: int = 8):
        super().__init__()
        hidden = int(hidden or d_model)
        self.d_model = d_model
        self.hidden = hidden
        self.blocks = 1
        self.n_steps = int(n_steps)
        self.q = nn.Linear(d_model, hidden, bias=False)
        self.k = nn.Linear(d_model, hidden, bias=False)
        self.v = nn.Linear(d_model, hidden)
        self.state_proj = nn.Linear(d_model, hidden)
        self.aux_proj = nn.Linear(hidden, hidden, bias=False)
        self.out = nn.Linear(hidden, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.step_scale = nn.Parameter(torch.tensor(0.7))
        self.max_steps = 16
        self.step_emb = nn.Embedding(self.max_steps, hidden)
        nn.init.normal_(self.step_emb.weight, std=0.5)
        self.attn_scale = hidden ** -0.5
        # GatedV (drapeau, desactive par defaut) : SiLU sur les valeurs V de
        # l'attention croisee avant le produit avec les poids d'attention.
        self.gated_v = False

    @property
    def effective_depth(self) -> int:
        return self.blocks * self.n_steps

    def forward(
        self,
        x: torch.Tensor,
        detach_between_steps: bool = True,
        return_trajectory: bool = False,
        n_steps: int | None = None,
    ) -> dict:
        """x: (B, L, d_model) -> {'out': (...), 'trajectory': [...]}."""
        if x.dim() != 3 or x.shape[-1] != self.d_model:
            raise ValueError(f"expected (B, L, {self.d_model}), got {tuple(x.shape)}")
        steps = self.n_steps if n_steps is None else int(n_steps)
        if steps < 1:
            raise ValueError("n_steps must be >= 1")
        b, length, _ = x.shape
        k_ctx, v_ctx = self.k(x), self.v(x)
        if self.gated_v:
            v_ctx = F.silu(v_ctx)
        causal = torch.tril(torch.ones(length, length, dtype=torch.bool, device=x.device))
        z = x
        aux = torch.zeros(b, length, self.hidden, device=x.device, dtype=x.dtype)
        trajectory = []
        for step in range(steps):
            last = step == steps - 1
            src = z if (last or not detach_between_steps) else z.detach()
            emb = self.step_emb.weight[step % self.max_steps]
            query = self.q(src)
            scores = (query @ k_ctx.transpose(1, 2)) * self.attn_scale
            scores = scores.masked_fill(~causal, -1e9)
            attn = torch.softmax(scores, dim=-1) @ v_ctx
            cand = torch.tanh(attn + self.state_proj(src) + self.aux_proj(aux) + emb)
            aux = aux + cand
            z = torch.nn.functional.normalize(
                z + self.step_scale * torch.nn.functional.normalize(self.out(cand), dim=-1),
                dim=-1,
            )
            trajectory.append(z)
        result = {"out": self.norm(x + z)}
        if return_trajectory:
            result["trajectory"] = trajectory
        return result

    @torch.no_grad()
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


class GRURefiner(nn.Module):
    """One GRU block iterated ``n_steps`` times: high effective depth, small size."""

    def __init__(self, d_model: int = 32, hidden: int | None = None, n_steps: int = 8, damp: float = 0.5):
        super().__init__()
        hidden = int(hidden or 2 * d_model)
        self.d_model = d_model
        self.hidden = hidden
        self.blocks = 1  # physical blocks; effective depth = blocks * n_steps
        self.inp = nn.Linear(d_model, hidden)
        self.cell = nn.GRUCell(hidden, hidden)
        self.out = nn.Linear(hidden, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.loop = RefinementLoop(self._step, n_steps=n_steps, damp=damp)

    @property
    def n_steps(self) -> int:
        return self.loop.n_steps

    @property
    def effective_depth(self) -> int:
        return self.blocks * self.loop.n_steps

    def _step(self, h: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        return self.cell(ctx, h)

    def forward(
        self,
        x: torch.Tensor,
        detach_between_steps: bool = True,
        return_trajectory: bool = False,
        n_steps: int | None = None,
    ) -> dict:
        """x: (B, L, d_model) -> {'out': (B, L, d_model), 'trajectory': [...]}

        ``n_steps`` overrides the construction default: test-time thinking depth.
        """
        if x.dim() != 3 or x.shape[-1] != self.d_model:
            raise ValueError(f"expected (B, L, {self.d_model}), got {tuple(x.shape)}")
        # GRUCell works on (N, hidden): fold batch and sequence, positions stay independent
        shape = x.shape
        flat = x.reshape(-1, self.d_model)
        ctx = torch.tanh(self.inp(flat))
        h0 = torch.zeros_like(ctx)
        res = self.loop(
            h0,
            ctx,
            detach_between_steps=detach_between_steps,
            return_trajectory=return_trajectory,
            n_steps=n_steps,
        )
        out = self.norm(flat + self.out(res["final"]))
        result = {"out": out.reshape(shape)}
        if return_trajectory:
            result["trajectory"] = [self.out(h).reshape(shape) for h in res["trajectory"]]
        return result

    @torch.no_grad()
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())
