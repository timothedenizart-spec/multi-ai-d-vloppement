"""Socle de langue : Transformer causal compact (config unique lue par tous)."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class LMConfig:
    vocab_size: int
    dim: int
    seq_len: int
    n_layers: int
    n_heads: int
    ff_dim: int
    dropout: float = 0.0


class CausalBlock(nn.Module):
    def __init__(self, cfg: LMConfig):
        super().__init__()
        self.ln_1 = nn.LayerNorm(cfg.dim)
        self.qkv = nn.Linear(cfg.dim, 3 * cfg.dim, bias=False)
        self.proj = nn.Linear(cfg.dim, cfg.dim, bias=False)
        self.ln_2 = nn.LayerNorm(cfg.dim)
        self.fc_1 = nn.Linear(cfg.dim, cfg.ff_dim, bias=False)
        self.fc_2 = nn.Linear(cfg.ff_dim, cfg.dim, bias=False)
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.dim // cfg.n_heads
        self.dropout = cfg.dropout

    def forward(self, x: torch.Tensor, hook=None, layer_idx: int = 0) -> torch.Tensor:
        b, t, d = x.shape
        h = self.ln_1(x)
        qkv = self.qkv(h).view(b, t, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        att = F.scaled_dot_product_attention(
            q, k, v, dropout_p=self.dropout if self.training else 0.0, is_causal=True
        )
        att = att.transpose(1, 2).contiguous().view(b, t, d)
        x = x + self.proj(att)
        h = self.ln_2(x)
        x = x + self.fc_2(F.gelu(self.fc_1(h)))
        if hook is not None:
            x = hook(layer_idx, x)
        return x


class BaseLM(nn.Module):
    """Transformer causal, budget paramètres 605 538 (dont 2 scalaires appris)."""

    def __init__(self, cfg: LMConfig):
        super().__init__()
        self.cfg = cfg
        self.wte = nn.Embedding(cfg.vocab_size, cfg.dim)
        self.wpe = nn.Embedding(cfg.seq_len, cfg.dim)
        self.blocks = nn.ModuleList([CausalBlock(cfg) for _ in range(cfg.n_layers)])
        self.ln_f = nn.LayerNorm(cfg.dim)
        self.lm_head = nn.Linear(cfg.dim, cfg.vocab_size, bias=True)
        # Deux scalaires appris : échelle d'embedding et échelle de logits.
        # 605 536 + 2 = 605 538 paramètres, conformément à la spécification.
        self.embed_scale = nn.Parameter(torch.ones(1))
        self.logit_scale = nn.Parameter(torch.ones(1))

        self.apply(self._init_weights)
        # Initialisation résiduelle standard.
        for name, p in self.named_parameters():
            if name.endswith("proj.weight") or name.endswith("fc_2.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layers))
        nn.init.zeros_(self.lm_head.bias)

    @staticmethod
    def _init_weights(module: nn.Module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        idx: torch.Tensor,
        hook=None,
        return_hidden: bool = False,
    ):
        b, t = idx.shape
        if t > self.cfg.seq_len:
            raise ValueError(f"sequence {t} > seq_len {self.cfg.seq_len}")
        pos = torch.arange(t, device=idx.device)
        x = self.wte(idx) * self.embed_scale + self.wpe(pos)[None, :, :]
        hidden = []
        for i, block in enumerate(self.blocks):
            x = block(x, hook=hook, layer_idx=i)
            if return_hidden:
                hidden.append(x)
        x = self.ln_f(x)
        logits = self.lm_head(x) * self.logit_scale
        if return_hidden:
            return logits, hidden
        return logits

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())
