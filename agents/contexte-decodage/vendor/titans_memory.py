"""Mémoire neuronale de type Titans : matrice M mise à jour par gradient associatif.

À chaque pas t :
    k_t = normalise(W_k h_t),  v_t = W_v h_t,  q_t = normalise(W_q h_t)
    prédiction (écriture) :  M k_t         -> gradient de la perte ½||M k_t − v_t||²
    gradient              :  (M k_t − v_t) ⊗ k_t
Trois variantes :
    none      : M ← M − η·g                        (pas de momentum)
    momentum  : S ← μS − η·g ; M ← M + S           (mémoire à long terme + surprise)
    gate      : M ← M ⊙ σ(W_f h_t) ; M ← M − η·g   (porte d'oubli apprise)
Lecture : y_t = M q_t (après écriture) → projection de retour dans d_h.

L'état M est renvoyé pour être transporté d'un bloc de contexte au suivant.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

VARIANTS = ("none", "momentum", "gate")


class TitansMemory(nn.Module):
    def __init__(self, d_h: int, d_k: int = 32, d_v: int = 32, variant: str = "momentum",
                 eta: float = 0.05, mu: float = 0.9, gate_init: float = 0.05):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(f"variante inconnue: {variant}")
        self.variant = variant
        self.d_k, self.d_v = d_k, d_v
        self.mu = mu
        self.Wk = nn.Linear(d_h, d_k, bias=False)
        self.Wv = nn.Linear(d_h, d_v, bias=False)
        self.Wq = nn.Linear(d_h, d_k, bias=False)
        self.out = nn.Linear(d_v, d_h, bias=False)
        nn.init.normal_(self.out.weight, std=0.02)
        # η appris (softplus) : le modèle choisit l'amplitude des mises à jour
        self.log_eta = nn.Parameter(torch.tensor(math.log(math.expm1(eta))))
        if variant == "gate":
            self.Wf = nn.Linear(d_h, d_v)
            nn.init.zeros_(self.Wf.weight)
            nn.init.constant_(self.Wf.bias, math.log(gate_init / (1 - gate_init)))

    def eta(self) -> torch.Tensor:
        return F.softplus(self.log_eta)

    def init_state(self, batch: int, device=None, dtype=None) -> dict:
        z = torch.zeros(batch, self.d_k, self.d_v, device=device, dtype=dtype)
        return {"M": z, "S": torch.zeros_like(z)}

    def forward(self, h: torch.Tensor, state: dict | None = None):
        """h : (B, T, d_h) ; state : {'M','S'} ou None. Retourne (y, state)."""
        B, T, _ = h.shape
        st = state if state is not None else self.init_state(B, h.device, h.dtype)
        M, S = st["M"], st["S"]
        k = F.normalize(self.Wk(h), dim=-1)          # (B,T,dk) clés unitaires
        v = self.Wv(h)                               # (B,T,dv)
        q = F.normalize(self.Wq(h), dim=-1)          # (B,T,dk)
        eta = self.eta()
        ys = []
        for t in range(T):
            kt, vt = k[:, t], v[:, t]
            if self.variant == "gate":
                alpha = torch.sigmoid(self.Wf(h[:, t]))       # (B,dv) décroissance
                M = M * alpha.unsqueeze(1)
            pred = torch.einsum("bkv,bk->bv", M, kt)
            err = pred - vt
            g = torch.einsum("bv,bk->bkv", err, kt)           # ∇_M ½||Mk−v||²
            if self.variant == "momentum":
                S = self.mu * S - eta * g
                M = M + S
            else:
                M = M - eta * g
            ys.append(torch.einsum("bkv,bk->bv", M, q[:, t]))
        y = self.out(torch.stack(ys, dim=1))
        return y, {"M": M, "S": S}
