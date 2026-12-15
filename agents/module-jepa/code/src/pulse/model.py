"""Small causal language model (pre-LN transformer, tied embeddings)."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class Attention(nn.Module):
    def __init__(self, d_model, n_head, causal=True):
        super().__init__()
        assert d_model % n_head == 0
        self.n_head = n_head
        self.d_head = d_model // n_head
        self.causal = causal
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)

    def forward(self, x):
        B, L, D = x.shape
        q, k, v = self.qkv(x).split(D, dim=2)
        q = q.view(B, L, self.n_head, self.d_head).transpose(1, 2)
        k = k.view(B, L, self.n_head, self.d_head).transpose(1, 2)
        v = v.view(B, L, self.n_head, self.d_head).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=self.causal)
        y = y.transpose(1, 2).reshape(B, L, D)
        return self.proj(y)


class MLP(nn.Module):
    def __init__(self, d_model, mult=2):
        super().__init__()
        self.fc1 = nn.Linear(d_model, mult * d_model)
        self.fc2 = nn.Linear(mult * d_model, d_model)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))


class Block(nn.Module):
    def __init__(self, d_model, n_head, mult=2, causal=True):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = Attention(d_model, n_head, causal=causal)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = MLP(d_model, mult)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        return x + self.mlp(self.ln2(x))


class TinyLM(nn.Module):
    """Causal LM. `inject` adds one vector to the input embeddings at positions >= inject_from."""

    def __init__(self, vocab_size, d_model=88, n_layer=2, n_head=4, ctx=128, mult=2):
        super().__init__()
        self.ctx = ctx
        self.d_model = d_model
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(ctx, d_model)
        self.blocks = nn.ModuleList(
            [Block(d_model, n_head, mult) for _ in range(n_layer)]
        )
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)
        self.head.weight = self.tok_emb.weight
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def forward(self, idx, inject=None, inject_from=0, return_hidden=False):
        B, L = idx.shape
        assert L <= self.ctx, f"sequence {L} > ctx {self.ctx}"
        x = self.tok_emb(idx) + self.pos_emb.weight[:L].unsqueeze(0)
        if inject is not None:
            pos = torch.arange(L, device=idx.device)
            mask = (pos >= inject_from).to(x.dtype).view(1, L, 1)
            x = x + mask * inject.unsqueeze(1)
        for blk in self.blocks:
            x = blk(x)
        h = self.ln_f(x)
        logits = self.head(h)
        if return_hidden:
            return logits, h
        return logits


def lm_loss(logits, targets, reduction="mean"):
    return F.cross_entropy(
        logits.reshape(-1, logits.size(-1)), targets.reshape(-1), reduction=reduction
    )


def n_params(module):
    return sum(p.numel() for p in module.parameters())


def param_groups(module, weight_decay=0.01):
    decay, no_decay = [], []
    for name, p in module.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim >= 2 and "emb" not in name:
            decay.append(p)
        else:
            no_decay.append(p)
    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
