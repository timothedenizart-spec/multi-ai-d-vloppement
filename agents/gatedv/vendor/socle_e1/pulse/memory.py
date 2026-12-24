"""Module 3/6 — associative memory: DeltaNet delta rule + causal n-gram pooling.

Two memories in one place:

* ``DeltaNetMemory`` — linear attention with a fixed-size matrix state ``S_t`` and
  the delta rule ``S_t = alpha_t S_{t-1} + beta_t (v_t - S_{t-1} k_t) k_t^T``.
  The write is surgical: only the component aligned with ``k_t`` changes, so old
  associations are not overwritten globally. Cost is ``O(1)`` in sequence length
  (no growing KV cache).
* ``NGramMemory`` — multi-scale causal 1D average pooling (n = 2, 3, 5) injected
  through a cosine similarity gate. Almost free, captures local motifs.

``key_shift`` writes the key from ``x_{t-shift}`` (causal by construction). With
``key_shift=1`` the state stores ``previous symbol -> current symbol``, which is
the induction map needed to copy a prompt (experiment E1).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["DeltaNetMemory", "NGramMemory", "AssociativeMemory"]


def _causal_shift(x: torch.Tensor, shift: int) -> torch.Tensor:
    """Shift ``x`` to the right by ``shift`` along time, padding with zeros."""
    if shift <= 0:
        return x
    pad = x.new_zeros(x.shape[0], shift, x.shape[2])
    return torch.cat([pad, x[:, :-shift]], dim=1)


class DeltaNetMemory(nn.Module):
    """Linear attention with the delta rule on a fixed ``(d_head x d_head)`` state."""

    def __init__(self, d_model: int = 32, n_heads: int = 4, key_shift: int = 0):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        if key_shift < 0:
            raise ValueError("key_shift must be >= 0")
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.key_shift = key_shift
        # GatedV (drapeau, desactive par defaut) : SiLU sur les valeurs V avant
        # leur agregation par l'attention lineaire. Desactive : chemin inchange.
        self.gated_v = False
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.alpha_gate = nn.Linear(d_model, n_heads)
        self.beta_gate = nn.Linear(d_model, n_heads)
        self.out_proj = nn.Linear(d_model, d_model)
        with torch.no_grad():
            self.alpha_gate.bias.fill_(2.0)  # keep most of the memory
            self.beta_gate.bias.fill_(0.0)  # write half of the residual

    def forward(self, x: torch.Tensor, return_state: bool = False) -> dict:
        if x.dim() != 3 or x.shape[-1] != self.d_model:
            raise ValueError(f"expected (B, L, {self.d_model}), got {tuple(x.shape)}")
        b, length, d = x.shape
        heads, dh = self.n_heads, self.d_head
        keys_src = _causal_shift(x, self.key_shift)
        q = F.normalize(self.q_proj(x).view(b, length, heads, dh), dim=-1)
        k = F.normalize(self.k_proj(keys_src).view(b, length, heads, dh), dim=-1)
        v = self.v_proj(x)
        if self.gated_v:
            v = F.silu(v)
        v = v.view(b, length, heads, dh)
        alpha = torch.sigmoid(self.alpha_gate(x)).view(b, length, heads, 1, 1)
        beta = torch.sigmoid(self.beta_gate(x)).view(b, length, heads, 1)

        state = x.new_zeros(b, heads, dh, dh)
        outputs = []
        for t in range(length):
            k_t, q_t, v_t = k[:, t], q[:, t], v[:, t]
            # prediction of the current memory for this key
            v_pred = torch.einsum("bhij,bhj->bhi", state, k_t)
            # delta rule: write only the residual, along the key direction
            delta = (v_t - v_pred) * beta[:, t]
            state = alpha[:, t] * state + torch.einsum("bhi,bhj->bhij", delta, k_t)
            # read the memory
            outputs.append(torch.einsum("bhij,bhj->bhi", state, q_t).reshape(b, d))

        out = self.out_proj(torch.stack(outputs, dim=1))
        result = {"out": out}
        if return_state:
            result.update({"state": state, "q": q, "k": k, "v": v, "alpha": alpha, "beta": beta})
        return result

    @torch.no_grad()
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


class NGramMemory(nn.Module):
    """Causal multi-scale pooling (n-grams) injected through a cosine gate."""

    def __init__(self, d_model: int = 32, sizes: tuple[int, ...] = (2, 3, 5)):
        super().__init__()
        if not sizes or any(n < 1 for n in sizes):
            raise ValueError("sizes must contain positive integers")
        self.d_model = d_model
        self.sizes = tuple(int(n) for n in sizes)
        self.proj = nn.Linear(d_model * len(self.sizes), d_model)
        self.gate = nn.Linear(d_model, d_model)

    def pool(self, x: torch.Tensor) -> list[torch.Tensor]:
        """Causal means over the last n symbols, each of shape (B, L, d).

        Left padding uses zeros, so the sum is divided by the number of real
        elements visible at that position (1, 2, ..., n).
        """
        x_t = x.transpose(1, 2)  # (B, d, L)
        length = x.shape[1]
        out = []
        for n in self.sizes:
            padded = F.pad(x_t, (n - 1, 0))
            total = F.avg_pool1d(padded, kernel_size=n, stride=1) * n
            count = torch.arange(1, length + 1, device=x.device).clamp(max=n)
            out.append((total / count.view(1, 1, -1)).transpose(1, 2))
        return out

    def forward(self, x: torch.Tensor, return_gates: bool = False) -> dict:
        if x.dim() != 3 or x.shape[-1] != self.d_model:
            raise ValueError(f"expected (B, L, {self.d_model}), got {tuple(x.shape)}")
        pooled = self.pool(x)
        # cosine similarity between the current state and each n-gram average
        cos = torch.stack(
            [F.cosine_similarity(x, p, dim=-1) for p in pooled], dim=-1
        )  # (B, L, len(sizes))
        feat = self.proj(torch.cat(pooled, dim=-1))
        gate = torch.sigmoid(self.gate(x) + cos.mean(dim=-1, keepdim=True))
        out = x + gate * feat
        result = {"out": out, "cosine": cos}
        if return_gates:
            result["gate"] = gate
        return result

    @torch.no_grad()
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


class AssociativeMemory(nn.Module):
    """DeltaNet memory and n-gram memory, both in residual form."""

    def __init__(
        self,
        d_model: int = 32,
        n_heads: int = 4,
        ngram_sizes: tuple[int, ...] = (2, 3, 5),
        key_shift: int = 0,
    ):
        super().__init__()
        self.delta = DeltaNetMemory(d_model, n_heads, key_shift=key_shift)
        self.ngram = NGramMemory(d_model, sizes=ngram_sizes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.delta(x)["out"] + self.ngram(x)["out"] - x

    @torch.no_grad()
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())
