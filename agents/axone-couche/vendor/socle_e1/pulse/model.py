"""Module 6/6 — P.U.L.S.E. model: assembly of the six modules.

     bytes (BLT) -> memory (DeltaNet + n-gram) -> CTM (synchronization)
                 -> refinement loop (TRM/HRM) -> head

Bounded growth: ``grow()`` appends a lateral branch whose gate is exactly 0, so

    f_new(x) = f_old(x) + 0 * g_new(x) = f_old(x)

The new branch sees only the part of the state that the previous branches do not
own (``OrthoSubspaces.project_out``). Growth therefore cannot degrade the current
function, by construction.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from pulse.bytes import ByteEncoder
from pulse.ctm import CTMCore
from pulse.memory import AssociativeMemory
from pulse.ortho import OrthoSubspaces
from pulse.refine import CrossAttnRefiner, GRURefiner, ResidualRefiner

__all__ = ["PULSE", "ResidualAdapter"]


class ResidualAdapter(nn.Module):
    """Zero-initialised residual MLP used to fill an equal-parameter budget.

    The output layer is zero at initialisation, so adding the adapter does not
    change the initial function.  It is a real trainable block, not a frozen
    placeholder; the experiment reports the parameter count it adds.
    """

    def __init__(self, d_model: int, hidden: int):
        super().__init__()
        if hidden < 1:
            raise ValueError("adapter hidden must be positive")
        self.inp = nn.Linear(d_model, hidden)
        self.out = nn.Linear(hidden, d_model)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out(F.gelu(self.inp(x)))


class PULSE(nn.Module):
    """Small CPU model: under 5 M parameters by default."""

    def __init__(
        self,
        vocab_size: int = 32,
        d_model: int = 64,
        n_heads: int = 4,
        n_ticks: int = 3,
        n_steps: int = 4,
        ngram_sizes: tuple[int, ...] = (2, 3, 5),
        n_subspaces: int = 4,
        key_shift: int = 1,
        threshold: float = 0.5,
        copy_head: bool = False,
        copy_window: int = 40,
        refiner: str = "residual",
        use_byte_encoder: bool = True,
        tie_output: bool = False,
        adapter_hidden: int = 0,
    ):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.vocab_size = vocab_size
        self.d_model = d_model
        # The byte patcher is optional: the language experiment feeds raw bytes
        # through ``emb`` and would otherwise carry ~35 k unused parameters.
        # The default keeps every existing experiment unchanged.
        self.use_byte_encoder = bool(use_byte_encoder)
        self.byte_encoder = (
            ByteEncoder(d_model, threshold=threshold) if self.use_byte_encoder else None
        )
        self.emb = nn.Embedding(vocab_size, d_model)
        self.memory = AssociativeMemory(d_model, n_heads, ngram_sizes, key_shift=key_shift)
        self.ctm = CTMCore(d_model, n_ticks=n_ticks, window=4, vocab_size=vocab_size)
        if refiner == "residual":
            self.refine = ResidualRefiner(d_model, hidden=d_model, n_steps=n_steps)
        elif refiner == "cross":
            self.refine = CrossAttnRefiner(d_model, hidden=d_model, n_steps=n_steps)
        elif refiner == "gru":
            self.refine = GRURefiner(d_model, hidden=d_model, n_steps=n_steps)
        else:
            raise ValueError(f"unknown refiner {refiner!r}; use 'residual', 'cross' or 'gru'")
        self.refiner_kind = refiner
        self.ortho = OrthoSubspaces(d_model, n_subspaces=n_subspaces)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size)
        self.aux_scale = nn.Parameter(torch.tensor(0.5))
        self.tie_output = bool(tie_output)
        if self.tie_output:
            # One output matrix instead of two: the CTM readout and the main
            # head use the same weights.  This is what makes the 8 000-word
            # vocabulary fit the 125 k budget without shrinking below d=5.
            self.ctm.readout.weight = self.head.weight
            self.ctm.readout.bias = self.head.bias
        self.adapter = ResidualAdapter(d_model, adapter_hidden) if adapter_hidden > 0 else None
        self.use_copy_head = copy_head
        if copy_head:
            # induction head: for each output, copy the input at a learned distance back
            self.copy_window = copy_window
            self.copy_pos = nn.Linear(d_model, copy_window)
            self.copy_gate = nn.Linear(d_model, 1)
            nn.init.zeros_(self.copy_pos.weight)
            nn.init.zeros_(self.copy_pos.bias)
            with torch.no_grad():
                self.copy_gate.bias.fill_(-2.0)  # initial mixture weight ~0.12
        self.branches = nn.ModuleList()
        self.gates = nn.ParameterList()

    # -- trunk -------------------------------------------------------------
    def trunk(
        self,
        h: torch.Tensor,
        n_ticks: int | None = None,
        n_steps: int | None = None,
        use_sync: bool = True,
        detach_steps: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """h: (B, L, d) -> (state, auxiliary logits from the CTM ticks)."""
        h = h + self.memory(h)
        ctm = self.ctm(h, n_ticks=n_ticks, use_sync=use_sync)
        h = h + ctm["latents"][:, -1]
        h = self.refine(h, n_steps=n_steps, detach_between_steps=detach_steps)["out"]
        for k, (branch, gate) in enumerate(zip(self.branches, self.gates)):
            h = h + gate * branch(self.ortho.project_out(h, n_locked=k))
        return h, ctm["logits"].mean(dim=1)

    def forward(
        self,
        x: torch.Tensor,
        return_aux: bool = False,
        n_ticks: int | None = None,
        n_steps: int | None = None,
        use_sync: bool = True,
        detach_steps: bool = True,
    ) -> dict:
        """x: (B, L) int64 symbols in [0, vocab_size).

        ``n_ticks``, ``n_steps`` and ``use_sync`` are test-time overrides used by
        the ablations (E4, E5); training uses the construction defaults.
        """
        if x.dim() != 2:
            raise ValueError("expected (B, L) symbol ids")
        if int(x.min()) < 0 or int(x.max()) >= self.vocab_size:
            raise ValueError(f"symbols must be in [0, {self.vocab_size})")
        h, aux_logits = self.trunk(
            self.emb(x), n_ticks=n_ticks, n_steps=n_steps, use_sync=use_sync,
            detach_steps=detach_steps,
        )
        if self.adapter is not None:
            h = h + self.adapter(h)
        logits = self.head(self.norm(h)) + self.aux_scale * aux_logits
        if self.use_copy_head:
            # output becomes log-probabilities of a mixture (cross-entropy still applies)
            logits = self.mix_copy(logits, x, h)
        out = {"logits": logits}
        if return_aux:
            out["aux_logits"] = aux_logits
            out["hidden"] = h
        return out

    def encode_bytes(self, symbols: torch.Tensor, entropy: torch.Tensor) -> torch.Tensor:
        """BLT path: raw bytes + entropy -> one vector per byte (patch mean)."""
        if self.byte_encoder is None:
            raise RuntimeError("this model was built with use_byte_encoder=False")
        patched = self.byte_encoder(symbols, entropy)
        return torch.gather(
            patched["patches"],
            1,
            patched["patch_ids"].unsqueeze(-1).expand(-1, -1, self.d_model),
        )

    # -- induction (copy by content match) ---------------------------------
    def copy_distribution(self, x: torch.Tensor, h: torch.Tensor | None = None) -> torch.Tensor:
        """Distribution obtained by copying the input ``k`` positions back.

        A learned softmax over ``k in [1, copy_window]`` (conditioned on ``h``)
        picks the distance for every output position. Only past positions can be
        read, so the mechanism is strictly causal. Returns a (B, L, vocab)
        normalized tensor.
        """
        b, length = x.shape
        digits = torch.arange(1, self.copy_window + 1, device=x.device)
        t = torch.arange(length, device=x.device).unsqueeze(1) - digits.unsqueeze(0)  # (L, K)
        valid = t >= 0
        src = x[:, t.clamp(min=0)]  # (B, L, K) symbol seen k steps back
        feat = self.norm(h) if h is not None else self.emb(x)
        weights = torch.softmax(self.copy_pos(feat).masked_fill(~valid, -1e9), dim=-1)
        weights = weights * valid.to(weights.dtype)
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        dist = torch.zeros(b, length, self.vocab_size, device=x.device, dtype=weights.dtype)
        dist.scatter_add_(2, src, weights)
        dist = dist + 1e-9
        return dist / dist.sum(dim=-1, keepdim=True)

    def mix_copy(self, logits: torch.Tensor, x: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        """Learned mixture between the model distribution and the copy distribution."""
        mix = torch.sigmoid(self.copy_gate(h))  # (B, L, 1)
        p = (1.0 - mix) * torch.softmax(logits, dim=-1) + mix * self.copy_distribution(x, h)
        return torch.log(p.clamp(min=1e-8))

    # -- bounded growth ----------------------------------------------------
    def grow(self, n_new: int = 1) -> int:
        """Append lateral branches with a gate initialised to exactly 0."""
        for _ in range(n_new):
            self.ortho.acquire()
            branch = nn.Sequential(
                nn.Linear(self.d_model, self.d_model),
                nn.GELU(),
                nn.Linear(self.d_model, self.d_model),
            )
            self.branches.append(branch.to(self.head.weight.device))
            self.gates.append(nn.Parameter(torch.zeros((), device=self.head.weight.device)))
        return len(self.branches)

    @property
    def n_branches(self) -> int:
        return len(self.branches)

    @torch.no_grad()
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())
