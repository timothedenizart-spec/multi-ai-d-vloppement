"""Couche Test-Time Training (TTT) : poids rapides appris pendant l'inférence.

Idée : une petite tête linéaire à rang faible ``W = U·V`` (U appris, V = poids rapides)
est ajustée en ligne par SGD sur une tâche auto-supervisée **causale** :
prédire h_{i+1} à partir de h_i. La tête adaptée fournit une caractéristique
supplémentaire pour la prédiction du token suivant.

Causalité : dans un bloc [s, e), V est adapté uniquement avec des paires
(h_i, h_{i+1}) du bloc précédent (i+1 ≤ s−1), puis appliqué au bloc. Aucune
information du futur ne peut donc entrer dans la prédiction d'un token.

V démarre à zéro pour chaque séquence : la tête ne sait rien au départ et
apprend pendant le passage. U et la projection de sortie sont entraînés normalement.
Coût mesuré dans ``bench/cost.py``.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn


class TTTAdapter(nn.Module):
    def __init__(self, d_h: int, rank: int = 16, block: int = 32, n_inner: int = 2,
                 lr: float = 0.05, scale: float = 0.5):
        super().__init__()
        self.rank, self.block, self.n_inner = rank, block, n_inner
        self.lr, self.scale = lr, scale
        self.U = nn.Parameter(torch.randn(d_h, rank) / math.sqrt(d_h))
        self.out = nn.Linear(rank, d_h, bias=False)
        nn.init.normal_(self.out.weight, std=0.02)

    def forward(self, h: torch.Tensor, state: torch.Tensor | None = None):
        """h : (B,T,d_h). state = V (B,rank,d_h) transporté entre blocs ou None."""
        B, T, d_h = h.shape
        V = h.new_zeros(B, self.rank, d_h) if state is None else state
        feats = []
        for s in range(0, T, self.block):
            e = min(s + self.block, T)
            if s > 0:
                lo = max(0, s - self.block - 1)
                hp = h[:, lo:s - 1, :].detach()      # h_i        (B,P,d_h)
                hn = h[:, lo + 1:s, :].detach()     # h_{i+1}    (B,P,d_h)
                P = hp.shape[1]
                if P > 0:
                    for _ in range(self.n_inner):
                        z = torch.einsum("brd,bpd->brp", V, hp)        # V h_i
                        pred = torch.einsum("dr,brp->bdp", self.U, z)  # U V h_i
                        err = (pred - hn.transpose(1, 2)) / P
                        gz = torch.einsum("dr,bdp->brp", self.U, err)  # Uᵀ err
                        gV = torch.einsum("brp,bpd->brd", gz, hp)      # ∇_V
                        V = V - self.lr * gV
            f = torch.einsum("brd,btd->brt", V, h[:, s:e])            # (B,rank,P)
            feats.append(self.out(f.transpose(1, 2)))
        y = torch.cat(feats, dim=1)
        return self.scale * y, V
