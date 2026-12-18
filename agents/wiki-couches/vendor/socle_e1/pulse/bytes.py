"""Module 5/6 — byte-level latent tokenization in the spirit of BLT.

No fixed tokenizer. Raw bytes are grouped into patches of variable size, and a
new patch starts where the next byte becomes hard to predict (high entropy):

    boundary before position t  <=>  entropy[t-1] > threshold     (t >= 1)

The rule only looks at the past, so segmentation is causal. Patches are
contiguous and cover every byte. Fewer patches than bytes means fewer positions
in the trunk, hence fewer FLOPs at inference (experiment E3).
"""

from __future__ import annotations

import torch
import torch.nn as nn

__all__ = ["EntropyPatcher", "ByteEncoder", "VOCAB_BYTES"]

VOCAB_BYTES = 256


class EntropyPatcher:
    """Cut a byte stream into causal patches from the per-byte entropy."""

    def __init__(self, threshold: float = 0.5):
        if not 0.0 <= float(threshold) <= 1.0:
            raise ValueError("threshold must be in [0, 1]")
        self.threshold = float(threshold)

    def starts(self, entropy: torch.Tensor) -> list[int]:
        """First index of each patch, in increasing order, starting with 0."""
        entropy = entropy.reshape(-1)
        out = [0]
        for t in range(1, entropy.shape[0]):
            if float(entropy[t - 1]) > self.threshold:
                out.append(t)
        return out

    def segment(self, entropy: torch.Tensor) -> list[tuple[int, int]]:
        """Patch spans ``[start, end)`` covering the whole stream."""
        length = int(entropy.reshape(-1).shape[0])
        starts = self.starts(entropy)
        ends = starts[1:] + [length]
        return list(zip(starts, ends))

    def patch_ids(self, entropy: torch.Tensor) -> torch.Tensor:
        """Patch index of every position, shape (L,), non-decreasing from 0."""
        length = int(entropy.reshape(-1).shape[0])
        ids = torch.zeros(length, dtype=torch.long)
        for k, (start, end) in enumerate(self.segment(entropy)):
            ids[start:end] = k
        return ids

    def batch_patch_ids(self, entropy: torch.Tensor) -> torch.Tensor:
        """Patch indices for a batch of entropies, shape (B, L)."""
        if entropy.dim() != 2:
            raise ValueError("entropy must be (B, L)")
        return torch.stack([self.patch_ids(row) for row in entropy], dim=0)

    def encode_bytes(self, symbols: torch.Tensor, entropy: torch.Tensor) -> list[list[int]]:
        """Group one byte stream into patches (list of byte lists)."""
        symbols = symbols.reshape(-1)
        if symbols.shape != entropy.reshape(-1).shape:
            raise ValueError("symbols and entropy must have the same length")
        return [[int(v) for v in symbols[s:e]] for s, e in self.segment(entropy)]

    @staticmethod
    def decode_bytes(patches: list[list[int]]) -> list[int]:
        """Flatten patches back to the byte stream."""
        return [int(v) for patch in patches for v in patch]


class ByteEncoder(nn.Module):
    """Embed raw bytes, average inside each patch, add the patch position."""

    def __init__(self, d_model: int = 32, max_patches: int = 256, threshold: float = 0.5):
        super().__init__()
        if d_model < 1 or max_patches < 1:
            raise ValueError("d_model and max_patches must be positive")
        self.d_model = d_model
        self.max_patches = max_patches
        self.patcher = EntropyPatcher(threshold)
        self.byte_embed = nn.Embedding(VOCAB_BYTES, d_model)
        self.pos_embed = nn.Embedding(max_patches, d_model)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, symbols: torch.Tensor, entropy: torch.Tensor) -> dict:
        """symbols (B, L) int64 in [0, 256), entropy (B, L) in [0, 1]."""
        if symbols.dim() != 2 or entropy.shape != symbols.shape:
            raise ValueError("expected symbols and entropy of shape (B, L)")
        if int(symbols.min()) < 0 or int(symbols.max()) >= VOCAB_BYTES:
            raise ValueError("symbols must be byte values in [0, 255]")
        ids = self.patcher.batch_patch_ids(entropy)
        n_patches = int(ids.max()) + 1
        if n_patches > self.max_patches:
            raise ValueError(f"too many patches ({n_patches} > {self.max_patches})")
        b, length = symbols.shape
        emb = self.byte_embed(symbols)
        sums = emb.new_zeros(b, n_patches, self.d_model)
        sums.scatter_add_(1, ids.unsqueeze(-1).expand(-1, -1, self.d_model), emb)
        counts = emb.new_zeros(b, n_patches)
        counts.scatter_add_(1, ids, torch.ones_like(ids, dtype=emb.dtype))
        pooled = sums / counts.clamp(min=1.0).unsqueeze(-1)
        mask = counts > 0
        pos = torch.arange(n_patches, device=symbols.device).unsqueeze(0)
        out = self.norm(pooled + self.pos_embed(pos) * mask.unsqueeze(-1))
        return {"patches": out, "patch_ids": ids, "mask": mask, "n_patches": n_patches}

    @torch.no_grad()
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())
