"""Pistes de structure : variantes isolees du pont au-dessus du socle PULSE fige.

Protocole : socle fige base_s{seed}.pt, 400 pas sur le pont seul, memes lots
(2801..3200), lr 3e-3, AdamW wd 0.01, clip 1.0, batch 8, seq 128, 1 thread.
Controle apparie : `base384`.

Variantes (une seule modification par piste, cout quasi constant) :
- base384      : controle, DenseBridgeMLP 48 -> 384 -> 48 (GELU, porte statique 0.1).
                 37 440 p de pont, 36 864 MACs/jeton.
- wide409      : controle de capacite pour `bigram48` : meme MLP, largeur 409.
                 39 865 p de pont (+2 425), 39 264 MACs/jeton (+2 400).
- swiglu256    : MLP SwiGLU 48 -> 256 (deux projections, SiLU*lineaire) -> 48.
                 37 568 p de pont (+128), 36 864 MACs/jeton (egal).
- deep2_150    : profondeur contre largeur a parametres egaux : 48 -> 150 -> 150 -> 48.
                 37 392 p de pont (-48), 36 900 MACs/jeton (+36).
- bigram48     : MLP base + terme local de bigramme causal : delta_b = W_b h_{t-1},
                 ajoute avec une porte 48 init 0.1. 39 840 p de pont (+2 400),
                 39 168 MACs/jeton (+2 304).
- mem4         : MLP base + moyenne glissante causale des 4 jetons precedents,
                 ajoutee a l'entree du MLP avec une porte 48 init 0.1.
                 37 488 p de pont (+48), 36 864 MACs/jeton (+48 mults).
- layerscale   : connexion residuelle apprise par canal sur la sortie du MLP :
                 h <- h + gamma * mlp(h), gamma init 1. 37 488 p de pont (+48),
                 36 864 MACs/jeton (+48 mults).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DenseBridgeMLP(nn.Module):
    """MLP residuel 48 -> hidden -> 48, porte vectorielle statique 48 (identique v7)."""

    def __init__(self, d_model: int = 48, hidden: int = 384, deep: bool = False):
        super().__init__()
        self.deep = bool(deep)
        self.norm = nn.LayerNorm(d_model)
        self.inp = nn.Linear(d_model, hidden)
        if self.deep:
            self.mid = nn.Linear(hidden, hidden)
        else:
            self.mid = None
        self.out = nn.Linear(hidden, d_model)
        with torch.no_grad():
            self.out.weight.mul_(0.5)
            self.out.bias.zero_()
        self.gate = nn.Parameter(torch.full((d_model,), 0.1))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        hn = self.norm(h)
        x = F.gelu(self.inp(hn))
        if self.mid is not None:
            x = F.gelu(self.mid(x))
        delta = self.out(x)
        return self.gate * delta


class SwiGLUBridge(nn.Module):
    """SwiGLU reduit : 48 -> 256 (porte SiLU * valeur) -> 48, meme cout que 48->384->48."""

    def __init__(self, d_model: int = 48, hidden: int = 256):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.wg = nn.Linear(d_model, hidden)
        self.wv = nn.Linear(d_model, hidden)
        self.out = nn.Linear(hidden, d_model)
        with torch.no_grad():
            self.out.weight.mul_(0.5)
            self.out.bias.zero_()
        self.gate = nn.Parameter(torch.full((d_model,), 0.1))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        hn = self.norm(h)
        hidden = F.silu(self.wg(hn)) * self.wv(hn)
        return self.gate * self.out(hidden)


def shift1(h: torch.Tensor) -> torch.Tensor:
    """Decalage causal d'un pas : position t recoit h_{t-1}, zeros a t=0."""
    return torch.cat([torch.zeros_like(h[:, :1]), h[:, :-1]], dim=1)


def causal_mean_prev(h: torch.Tensor, k: int) -> torch.Tensor:
    """Moyenne causale des k jetons precedents (zeros si moins de k disponibles)."""
    acc = torch.zeros_like(h)
    for lag in range(1, k + 1):
        if lag == 1:
            acc = acc + shift1(h)
        else:
            shifted = torch.cat([torch.zeros_like(h[:, :lag]), h[:, :-lag]], dim=1)
            acc = acc + shifted
    return acc / float(k)


class PulseStruct(nn.Module):
    """Socle PULSE fige + pont modifie (une seule modification par variante)."""

    VARIANTS = ("base384", "wide409", "swiglu256", "deep2_150",
                "bigram48", "mem4", "layerscale")

    def __init__(self, base: nn.Module, variant: str = "base384"):
        super().__init__()
        if variant not in self.VARIANTS:
            raise ValueError(f"unknown variant {variant!r}")
        self.variant = variant
        self.base = base
        self.d_model = base.d_model
        self.bigram = None
        self.gate_b = None
        self.gate_mem = None
        self.gamma = None
        if variant == "base384":
            self.mlp = DenseBridgeMLP(self.d_model, hidden=384)
        elif variant == "wide409":
            self.mlp = DenseBridgeMLP(self.d_model, hidden=409)
        elif variant == "swiglu256":
            self.mlp = SwiGLUBridge(self.d_model, hidden=256)
        elif variant == "deep2_150":
            self.mlp = DenseBridgeMLP(self.d_model, hidden=150, deep=True)
        elif variant == "bigram48":
            self.mlp = DenseBridgeMLP(self.d_model, hidden=384)
            self.bigram = nn.Linear(self.d_model, self.d_model)
            with torch.no_grad():
                self.bigram.weight.mul_(0.5)
                self.bigram.bias.zero_()
            self.gate_b = nn.Parameter(torch.full((self.d_model,), 0.1))
        elif variant == "mem4":
            self.mlp = DenseBridgeMLP(self.d_model, hidden=384)
            self.gate_mem = nn.Parameter(torch.full((self.d_model,), 0.1))
        elif variant == "layerscale":
            self.mlp = DenseBridgeMLP(self.d_model, hidden=384)
            self.gamma = nn.Parameter(torch.ones(self.d_model))

    def bridge_params(self) -> list[nn.Parameter]:
        out = list(self.mlp.parameters())
        if self.bigram is not None:
            out.extend(self.bigram.parameters())
            out.append(self.gate_b)
        if self.gate_mem is not None:
            out.append(self.gate_mem)
        if self.gamma is not None:
            out.append(self.gamma)
        return out

    def forward(self, x: torch.Tensor) -> dict:
        h = self.base.emb(x)
        h = h + self.base.memory(h)
        if self.variant == "mem4":
            m = causal_mean_prev(h, 4)
            h = h + self.gate_mem * m
        if self.variant == "bigram48":
            delta_b = self.bigram(shift1(h))
            h = h + self.mlp(h) + self.gate_b * delta_b
        elif self.variant == "layerscale":
            h = h + self.gamma * self.mlp(h)
        else:
            h = h + self.mlp(h)
        ctm = self.base.ctm(h)
        h = h + ctm["latents"][:, -1]
        h = self.base.refine(h, detach_between_steps=True)["out"]
        for k, (branch, gate) in enumerate(zip(self.base.branches, self.base.gates)):
            h = h + gate * branch(self.base.ortho.project_out(h, n_locked=k))
        if self.base.adapter is not None:
            h = h + self.base.adapter(h)
        logits = self.base.head(self.base.norm(h)) + self.base.aux_scale * ctm["logits"].mean(dim=1)
        return {"logits": logits}

    def param_counts(self) -> dict:
        base = int(sum(p.numel() for p in self.base.parameters()))
        bridge = int(sum(p.numel() for p in self.bridge_params()))
        return {"base": base, "bridge": bridge, "total": base + bridge}

    def macs_per_token(self) -> dict:
        """MACs/jeton du chemin du pont seul (multiplications de matrices)."""
        d = self.d_model
        if self.variant == "base384":
            mlp = 2 * d * 384
        elif self.variant == "wide409":
            mlp = 2 * d * 409
        elif self.variant == "swiglu256":
            mlp = 3 * d * 256
        elif self.variant == "deep2_150":
            mlp = d * 150 + 150 * 150 + 150 * d
        elif self.variant == "bigram48":
            mlp = 2 * d * 384
        elif self.variant == "mem4":
            mlp = 2 * d * 384
        elif self.variant == "layerscale":
            mlp = 2 * d * 384
        else:
            raise ValueError(self.variant)
        extra = 0
        if self.variant == "bigram48":
            extra = d * d
        elif self.variant in ("mem4", "layerscale"):
            extra = d
        return {"mlp": mlp, "extra": extra, "total": mlp + extra}
